"""Input and file validation utilities for DocuMind AI."""

from __future__ import annotations

from typing import Any

from utils.security import is_valid_hex_id, sanitize_filename


class ValidationError(Exception):
    """Structured client validation error."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "validation_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


def validate_pdf_bytes(
    filename: str | None,
    raw_bytes: bytes,
    max_size_bytes: int,
) -> tuple[str, bytes]:
    """Validate extension, size, non-emptiness, and PDF magic header."""
    if not filename or not isinstance(filename, str):
        raise ValidationError("A PDF filename is required.", 400, "missing_filename")

    if not filename.strip().lower().endswith(".pdf"):
        raise ValidationError(
            "Only PDF files (.pdf) are supported.", 400, "invalid_file_type"
        )

    if not raw_bytes:
        raise ValidationError("Uploaded PDF file is empty.", 400, "empty_file")

    if len(raw_bytes) > max_size_bytes:
        max_mb = max(1, max_size_bytes // (1024 * 1024))
        raise ValidationError(
            f"File exceeds the maximum allowed size of {max_mb} MB.",
            413,
            "file_too_large",
        )

    # PDF specification allows %PDF- within the first 1024 bytes.
    header_window = raw_bytes[:1024]
    if b"%PDF-" not in header_window:
        raise ValidationError(
            "Invalid file format. File header does not match a valid PDF document.",
            400,
            "invalid_pdf_signature",
        )

    return sanitize_filename(filename), raw_bytes


def validate_file_storage(file_storage: Any, max_size_bytes: int) -> tuple[str, bytes]:
    """Read and validate a Werkzeug FileStorage upload."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise ValidationError("No file provided.", 400, "missing_file")

    stream = file_storage.stream
    stream.seek(0)
    # Read 1 byte past limit to detect oversized payloads deterministically.
    data = stream.read(max_size_bytes + 1)
    return validate_pdf_bytes(file_storage.filename, data, max_size_bytes)


def validate_chat_payload(
    payload: Any,
    max_question_length: int,
) -> tuple[str, list[str] | None, int | None]:
    """Validate POST /api/chat JSON body."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.", 400, "invalid_json")

    question = payload.get("question")
    if not isinstance(question, str):
        raise ValidationError("Field 'question' must be a string.", 400, "invalid_question")

    question_clean = question.strip()
    if not question_clean:
        raise ValidationError("Question cannot be empty.", 400, "empty_question")

    if len(question_clean) > max_question_length:
        raise ValidationError(
            f"Question exceeds maximum length of {max_question_length} characters.",
            400,
            "question_too_long",
        )

    document_ids = payload.get("document_ids")
    validated_doc_ids: list[str] | None = None
    if document_ids is not None:
        if not isinstance(document_ids, list):
            raise ValidationError(
                "Field 'document_ids' must be a list of document IDs.",
                400,
                "invalid_document_ids",
            )
        validated_doc_ids = []
        for doc_id in document_ids:
            if not is_valid_hex_id(doc_id):
                raise ValidationError(
                    "Invalid document ID format.", 400, "invalid_document_id"
                )
            validated_doc_ids.append(doc_id)

    top_k = payload.get("top_k")
    validated_top_k: int | None = None
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 20):
            raise ValidationError(
                "Field 'top_k' must be an integer between 1 and 20.",
                400,
                "invalid_top_k",
            )
        validated_top_k = top_k

    return question_clean, validated_doc_ids, validated_top_k


def validate_summarize_payload(payload: Any) -> str | None:
    """Validate POST /api/documents/summarize JSON body."""
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.", 400, "invalid_json")

    document_id = payload.get("document_id")
    if document_id is not None:
        if not is_valid_hex_id(document_id):
            raise ValidationError(
                "Invalid document ID format.", 400, "invalid_document_id"
            )
        return document_id
    return None
