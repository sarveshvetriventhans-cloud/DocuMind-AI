"""Tests for PDF extraction, metadata preservation, and error handling."""

from __future__ import annotations

import pytest

from core.chunking import chunk_extracted_document
from core.pdf_processor import PDFProcessingError, extract_pdf_text
from tests.conftest import (
    build_blank_page_pdf_bytes,
    build_encrypted_pdf_bytes,
    build_pdf_bytes,
)


def test_extract_valid_multipage_pdf_preserves_pages():
    pdf_bytes = build_pdf_bytes(
        [
            "Page one introduces quantum computing concepts and qubits.",
            "Page two covers superposition and entanglement algorithms.",
        ]
    )
    extracted = extract_pdf_text(pdf_bytes, filename="quantum.pdf", max_pages=10)

    assert extracted.filename == "quantum.pdf"
    assert extracted.page_count == 2
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert "quantum computing" in extracted.pages[0].text
    assert extracted.pages[1].page_number == 2
    assert "entanglement" in extracted.pages[1].text


def test_chunking_preserves_page_and_document_metadata():
    long_p1 = "Alpha section sentence about neural networks. " * 30
    long_p2 = "Beta section sentence about transformer attention. " * 30
    pdf_bytes = build_pdf_bytes([long_p1, long_p2])
    extracted = extract_pdf_text(pdf_bytes, filename="ml_notes.pdf", max_pages=10)

    chunks = chunk_extracted_document(
        extracted=extracted,
        document_id="a" * 32,
        chunk_size=300,
        chunk_overlap=50,
    )
    assert len(chunks) > 2
    p1_chunks = [c for c in chunks if c.metadata["page"] == 1]
    p2_chunks = [c for c in chunks if c.metadata["page"] == 2]
    assert p1_chunks and p2_chunks
    assert all(c.metadata["document_name"] == "ml_notes.pdf" for c in chunks)
    assert all(c.metadata["document_id"] == "a" * 32 for c in chunks)


def test_reject_corrupted_pdf():
    with pytest.raises(PDFProcessingError) as exc_info:
        extract_pdf_text(b"%PDF-1.4 corrupted-garbage-bytes", filename="bad.pdf")
    assert exc_info.value.error_code == "corrupted_pdf"


def test_reject_encrypted_pdf():
    encrypted = build_encrypted_pdf_bytes("Confidential financial text")
    with pytest.raises(PDFProcessingError) as exc_info:
        extract_pdf_text(encrypted, filename="locked.pdf")
    assert exc_info.value.error_code == "encrypted_pdf"


def test_reject_scanned_or_blank_pdf_with_ocr_message():
    blank_pdf = build_blank_page_pdf_bytes(page_count=2)
    with pytest.raises(PDFProcessingError) as exc_info:
        extract_pdf_text(blank_pdf, filename="scanned.pdf")
    assert exc_info.value.error_code == "scanned_or_empty_pdf"
    assert exc_info.value.status_code == 422
    assert "ocr" in exc_info.value.message.lower()


def test_reject_exceeding_max_page_limit():
    pdf_bytes = build_pdf_bytes(["Page 1 text", "Page 2 text", "Page 3 text"])
    with pytest.raises(PDFProcessingError) as exc_info:
        extract_pdf_text(pdf_bytes, filename="long.pdf", max_pages=2)
    assert exc_info.value.error_code == "too_many_pages"
