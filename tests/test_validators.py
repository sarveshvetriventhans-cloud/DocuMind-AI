"""Tests for request and file validation rules."""

from __future__ import annotations

import pytest

from utils.validators import (
    ValidationError,
    validate_chat_payload,
    validate_pdf_bytes,
    validate_summarize_payload,
)


def test_validate_pdf_bytes_accepts_valid_header():
    name, data = validate_pdf_bytes("report.pdf", b"%PDF-1.7\n1 0 obj", max_size_bytes=1024)
    assert name == "report.pdf"
    assert data.startswith(b"%PDF-")


def test_validate_pdf_bytes_rejects_non_pdf_extension():
    with pytest.raises(ValidationError) as exc_info:
        validate_pdf_bytes("script.exe", b"%PDF-1.7", max_size_bytes=1024)
    assert exc_info.value.error_code == "invalid_file_type"


def test_validate_pdf_bytes_rejects_spoofed_extension_with_html_bytes():
    with pytest.raises(ValidationError) as exc_info:
        validate_pdf_bytes("fake.pdf", b"<html><script>alert(1)</script></html>", max_size_bytes=1024)
    assert exc_info.value.error_code == "invalid_pdf_signature"


def test_validate_pdf_bytes_rejects_empty_file():
    with pytest.raises(ValidationError) as exc_info:
        validate_pdf_bytes("empty.pdf", b"", max_size_bytes=1024)
    assert exc_info.value.error_code == "empty_file"


def test_validate_pdf_bytes_rejects_oversized_file():
    with pytest.raises(ValidationError) as exc_info:
        validate_pdf_bytes("big.pdf", b"%PDF-1.7" + b"A" * 2048, max_size_bytes=1024)
    assert exc_info.value.status_code == 413
    assert exc_info.value.error_code == "file_too_large"


def test_validate_chat_payload_enforces_limits_and_types():
    q, doc_ids, top_k = validate_chat_payload(
        {"question": "  What is the budget?  ", "document_ids": ["a" * 32], "top_k": 4},
        max_question_length=500,
    )
    assert q == "What is the budget?"
    assert doc_ids == ["a" * 32]
    assert top_k == 4

    with pytest.raises(ValidationError):
        validate_chat_payload({"question": "   "}, max_question_length=500)

    with pytest.raises(ValidationError):
        validate_chat_payload({"question": "x" * 501}, max_question_length=500)

    with pytest.raises(ValidationError):
        validate_chat_payload({"question": "hi", "document_ids": ["../etc/passwd"]}, max_question_length=500)


def test_validate_summarize_payload():
    assert validate_summarize_payload(None) is None
    assert validate_summarize_payload({}) is None
    assert validate_summarize_payload({"document_id": "b" * 32}) == "b" * 32
    with pytest.raises(ValidationError):
        validate_summarize_payload({"document_id": "not-a-valid-id"})
