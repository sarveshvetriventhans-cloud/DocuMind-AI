"""Session-isolated FAISS vector store with metadata tracking and safe lifecycle."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import faiss
import numpy as np
from langchain_core.documents import Document


@dataclass(frozen=True)
class VectorRecord:
    """Stored chunk text and provenance metadata paired with a FAISS vector."""

    document_id: str
    document_name: str
    page: int
    chunk_index: int
    text: str


class SessionVectorStore:
    """In-memory per-session FAISS IndexFlatIP store (cosine similarity on normalized vectors)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP | None = None
        self._dimension: int | None = None
        self._records: list[VectorRecord] = []
        self._vectors: np.ndarray | None = None

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = np.ascontiguousarray(arr)
        faiss.normalize_L2(arr)
        return arr

    def _rebuild_index(self) -> None:
        if self._vectors is None or len(self._records) == 0:
            self._index = None
            return
        dim = self._vectors.shape[1]
        self._dimension = dim
        index = faiss.IndexFlatIP(dim)
        index.add(self._vectors)
        self._index = index

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return len(self._records)

    def add_chunks(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
    ) -> int:
        """Add document chunks and their embeddings to the session FAISS index."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch.")
        if not chunks:
            return 0

        matrix = self._normalize(np.array(embeddings, dtype=np.float32))
        dim = matrix.shape[1]

        new_records = [
            VectorRecord(
                document_id=str(chunk.metadata["document_id"]),
                document_name=str(chunk.metadata["document_name"]),
                page=int(chunk.metadata["page"]),
                chunk_index=int(chunk.metadata["chunk_index"]),
                text=chunk.page_content,
            )
            for chunk in chunks
        ]

        with self._lock:
            if self._dimension is not None and self._dimension != dim:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._dimension}, got {dim}."
                )

            if self._vectors is None:
                self._vectors = matrix
                self._dimension = dim
            else:
                self._vectors = np.vstack([self._vectors, matrix])

            self._records.extend(new_records)
            self._rebuild_index()
            return len(new_records)

    def remove_document(self, document_id: str) -> int:
        """Remove all chunks belonging to document_id and rebuild the FAISS index."""
        with self._lock:
            if not self._records or self._vectors is None:
                return 0

            keep_indices = [
                idx
                for idx, rec in enumerate(self._records)
                if rec.document_id != document_id
            ]
            removed_count = len(self._records) - len(keep_indices)
            if removed_count == 0:
                return 0

            if not keep_indices:
                self.clear()
                return removed_count

            self._records = [self._records[i] for i in keep_indices]
            self._vectors = np.ascontiguousarray(self._vectors[keep_indices])
            self._rebuild_index()
            return removed_count

    def clear(self) -> None:
        """Clear all vectors and metadata from this session store."""
        with self._lock:
            self._index = None
            self._dimension = None
            self._records.clear()
            self._vectors = None

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: set[str] | None = None,
    ) -> list[tuple[VectorRecord, float]]:
        """Search FAISS for top_k similar chunks, optionally restricted to document_ids."""
        with self._lock:
            if self._index is None or not self._records or self._vectors is None:
                return []

            query_vec = self._normalize(np.array(query_embedding, dtype=np.float32))
            if self._dimension is not None and query_vec.shape[1] != self._dimension:
                raise ValueError("Query embedding dimension does not match index dimension.")

            total = len(self._records)
            # If filtering to specific documents, scan full candidate pool via FAISS
            # so document-scoped queries never miss relevant chunks.
            search_k = total if document_ids else min(top_k, total)
            scores, indices = self._index.search(query_vec, search_k)

            results: list[tuple[VectorRecord, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= total:
                    continue
                rec = self._records[idx]
                if document_ids is not None and rec.document_id not in document_ids:
                    continue
                results.append((rec, float(score)))
                if len(results) >= top_k:
                    break

            return results
