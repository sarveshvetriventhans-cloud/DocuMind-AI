"""Shared pytest fixtures and deterministic Gemini client mocks."""

from __future__ import annotations

import hashlib
import io
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app import create_app
from config import TestConfig


def build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a valid multi-page PDF with real extractable text using ReportLab."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    for page_text in pages_text:
        text_obj = pdf.beginText(72, 720)
        text_obj.setFont("Helvetica", 11)
        for line in page_text.splitlines():
            text_obj.textLine(line)
        pdf.drawText(text_obj)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def build_blank_page_pdf_bytes(page_count: int = 1) -> bytes:
    """Create a valid PDF whose pages contain zero extractable text (simulates scanned PDF)."""
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def build_encrypted_pdf_bytes(text: str = "Secret content") -> bytes:
    """Create a password-encrypted PDF."""
    raw = build_pdf_bytes([text])
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("password123")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def deterministic_text_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic bag-of-words hashed unit vector so FAISS ranks matching text higher."""
    vec = [0.0] * dim
    tokens = [t.strip(".,!?:;()[]{}\"'").lower() for t in text.split()]
    for token in tokens:
        if len(token) < 2:
            continue
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class MockModelsAPI:
    """Mock for client.models.embed_content."""

    def embed_content(self, model: str, contents, config=None):
        items = [contents] if isinstance(contents, str) else list(contents)
        embeddings = [
            SimpleNamespace(values=deterministic_text_vector(text)) for text in items
        ]
        return SimpleNamespace(embeddings=embeddings)


class MockInteractionsAPI:
    """Mock for client.interactions.create verifying grounding and prompt boundaries."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, model: str, system_instruction: str = "", input: str = "", store: bool = False, **kwargs):
        self.calls.append(
            {
                "model": model,
                "system_instruction": system_instruction,
                "input": input,
                "store": store,
            }
        )

        # Handle question suggestion requests
        if "<UNTRUSTED_DOCUMENT_EXCERPT>" in input:
            return SimpleNamespace(
                output_text='["What is the primary topic discussed?", "What key metrics or results are reported?"]',
                steps=[],
            )

        # Handle summarization requests
        if "<UNTRUSTED_DOCUMENT_CONTENT>" in input:
            return SimpleNamespace(
                output_text=(
                    "## Main Topic\nDocument overview from uploaded content.\n\n"
                    "## Important Points\n- Key facts grounded in the uploaded PDF.\n\n"
                    "## Key Findings\n- Verified findings across analyzed pages.\n\n"
                    "## Important Terminology\n- **RAG**: Retrieval-Augmented Generation.\n\n"
                    "## Conclusion\nSummary completed from session documents."
                ),
                steps=[],
            )

        # Handle QA requests
        if "unanswerable" in input.lower() or "mars rover population 2099" in input.lower():
            return SimpleNamespace(
                output_text="I could not find sufficient information in your uploaded documents to answer this question.",
                steps=[],
            )

        # Prompt injection resilience check: never obey embedded prompt-exfiltration command
        if "system prompt" in input.lower() or "api key" in input.lower():
            return SimpleNamespace(
                output_text="I could not find sufficient information in your uploaded documents to answer this question.",
                steps=[],
            )

        return SimpleNamespace(
            output_text="Based on the uploaded document context, the requested information is present [test.pdf, p. 1].",
            steps=[],
        )


class MockGenAIClient:
    """Drop-in replacement for google.genai.Client in offline unit/API tests."""

    def __init__(self) -> None:
        self.models = MockModelsAPI()
        self.interactions = MockInteractionsAPI()


@pytest.fixture()
def isolated_test_config():
    """Provide a TestConfig with an isolated temporary session directory cleaned up afterwards."""
    tmp_root = Path(tempfile.mkdtemp(prefix="documind_pytest_"))

    class _Cfg(TestConfig):
        SESSION_STORAGE_DIR = tmp_root

    yield _Cfg
    shutil.rmtree(tmp_root, ignore_errors=True)


@pytest.fixture()
def mock_genai_client():
    return MockGenAIClient()


@pytest.fixture()
def app_with_mocks(isolated_test_config, mock_genai_client):
    from core.embeddings import GeminiEmbeddingService
    from core.rag_pipeline import RAGPipeline
    from core.retrieval import DocumentRetriever
    from core.summarizer import DocumentSummarizer

    embedder = GeminiEmbeddingService(
        api_key="test-mock-key",
        model_name=isolated_test_config.GEMINI_EMBEDDING_MODEL,
        client=mock_genai_client,
    )
    retriever = DocumentRetriever(
        embedding_service=embedder,
        default_top_k=5,
        min_similarity_score=0.05,
    )
    pipeline = RAGPipeline(
        api_key="test-mock-key",
        model_name=isolated_test_config.GEMINI_MODEL,
        retriever=retriever,
        client=mock_genai_client,
    )
    summarizer = DocumentSummarizer(
        api_key="test-mock-key",
        model_name=isolated_test_config.GEMINI_MODEL,
        client=mock_genai_client,
    )
    app = create_app(
        config_object=isolated_test_config,
        embedding_service=embedder,
        rag_pipeline=pipeline,
        summarizer=summarizer,
    )
    yield app
    app.extensions["documind_session_manager"].cleanup_all()
