"""Semantic retrieval layer over a session's FAISS vector store."""

from __future__ import annotations

from dataclasses import dataclass

from core.embeddings import GeminiEmbeddingService
from core.vector_store import SessionVectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved document chunk with similarity score and display snippet."""

    document_id: str
    document_name: str
    page: int
    chunk_index: int
    score: float
    text: str
    snippet: str

    def to_source_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page": self.page,
            "score": round(self.score, 4),
            "snippet": self.snippet,
        }


def _make_snippet(text: str, max_chars: int = 280) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


class DocumentRetriever:
    """Retrieves top-k relevant chunks from a session's isolated FAISS index."""

    def __init__(
        self,
        embedding_service: GeminiEmbeddingService,
        default_top_k: int = 5,
        min_similarity_score: float = 0.25,
    ) -> None:
        self.embedding_service = embedding_service
        self.default_top_k = default_top_k
        self.min_similarity_score = min_similarity_score

    def retrieve(
        self,
        vector_store: SessionVectorStore,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if vector_store.total_vectors == 0:
            return []

        k = top_k if top_k is not None else self.default_top_k
        query_vec = self.embedding_service.embed_query(question)
        doc_filter = set(document_ids) if document_ids else None
        raw_matches = vector_store.search(
            query_embedding=query_vec,
            top_k=k,
            document_ids=doc_filter,
        )

        retrieved: list[RetrievedChunk] = []
        for record, score in raw_matches:
            if score < self.min_similarity_score:
                continue
            retrieved.append(
                RetrievedChunk(
                    document_id=record.document_id,
                    document_name=record.document_name,
                    page=record.page,
                    chunk_index=record.chunk_index,
                    score=score,
                    text=record.text,
                    snippet=_make_snippet(record.text),
                )
            )
        return retrieved
