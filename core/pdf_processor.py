"""PDF text extraction and structural validation using PyPDF."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be safely read or contains no extractable text."""

    def __init__(
        self,
        message: str,
        error_code: str = "pdf_processing_error",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text content for a single 1-indexed PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Full extracted text payload for a validated PDF document."""

    filename: str
    page_count: int
    pages: list[ExtractedPage]
    total_characters: int


def _normalize_page_text(raw_text: str | None) -> str:
    if not raw_text:
        return ""
    # Normalize line endings and collapse excessive blank lines while keeping structure.
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_text(
    raw_bytes: bytes,
    filename: str,
    max_pages: int = 150,
) -> ExtractedDocument:
    """Safely parse PDF bytes and extract text while preserving page numbers."""
    if not raw_bytes:
        raise PDFProcessingError("Uploaded PDF file is empty.", "empty_file", 400)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    except (PdfReadError, Exception) as exc:
        raise PDFProcessingError(
            "The uploaded PDF file appears to be corrupted or unreadable.",
            "corrupted_pdf",
            400,
        ) from exc

    if reader.is_encrypted:
        raise PDFProcessingError(
            "Encrypted or password-protected PDFs are not supported. "
            "Please remove password protection and upload again.",
            "encrypted_pdf",
            400,
        )

    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise PDFProcessingError(
            "Unable to read page structure from the uploaded PDF.",
            "corrupted_pdf",
            400,
        ) from exc

    if page_count == 0:
        raise PDFProcessingError(
            "The uploaded PDF contains zero pages.", "empty_pdf", 400
        )

    if page_count > max_pages:
        raise PDFProcessingError(
            f"PDF has {page_count} pages, exceeding the maximum allowed limit of {max_pages} pages.",
            "too_many_pages",
            400,
        )

    extracted_pages: list[ExtractedPage] = []
    total_chars = 0

    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_page_text = page.extract_text()
        except Exception:
            raw_page_text = ""

        cleaned = _normalize_page_text(raw_page_text)
        if cleaned:
            extracted_pages.append(ExtractedPage(page_number=idx, text=cleaned))
            total_chars += len(cleaned)

    if total_chars < 15 or not extracted_pages:
        raise PDFProcessingError(
            "No extractable text was found in this PDF. It appears to be a scanned "
            "or image-only PDF, and OCR is not currently supported.",
            "scanned_or_empty_pdf",
            422,
        )

    return ExtractedDocument(
        filename=filename,
        page_count=page_count,
        pages=extracted_pages,
        total_characters=total_chars,
    )
