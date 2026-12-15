"""Metadata-preserving text chunking built on LangChain text splitters."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.pdf_processor import ExtractedDocument


def chunk_extracted_document(
    extracted: ExtractedDocument,
    document_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split each page into overlapping chunks while preserving exact page metadata."""
    safe_overlap = min(max(0, chunk_overlap), max(0, chunk_size - 50))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=safe_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[Document] = []
    global_chunk_index = 0

    for page in extracted.pages:
        page_splits = splitter.split_text(page.text)
        for local_idx, chunk_text in enumerate(page_splits):
            cleaned = chunk_text.strip()
            if not cleaned:
                continue
            chunks.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "document_id": document_id,
                        "document_name": extracted.filename,
                        "page": page.page_number,
                        "chunk_index": global_chunk_index,
                        "page_chunk_index": local_idx,
                    },
                )
            )
            global_chunk_index += 1

    return chunks
