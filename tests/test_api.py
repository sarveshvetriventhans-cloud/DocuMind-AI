"""End-to-end Flask REST API tests for upload, RAG QA, citations, summarization, and deletion."""

from __future__ import annotations

import io

from core.rag_pipeline import INSUFFICIENT_INFO_RESPONSE
from tests.conftest import build_blank_page_pdf_bytes, build_pdf_bytes


def test_health_and_frontend_routes(app_with_mocks):
    client = app_with_mocks.test_client()

    home = client.get("/")
    assert home.status_code == 200
    assert b"DocuMind AI" in home.data

    health = client.get("/api/health")
    assert health.status_code == 200
    payload = health.get_json()
    assert payload["status"] == "ok"
    assert payload["gemini_configured"] is True
    assert "GEMINI_API_KEY" not in str(payload)


def test_upload_rag_qa_citations_and_deletion(app_with_mocks):
    client = app_with_mocks.test_client()

    # Chat before upload fails cleanly
    early_chat = client.post("/api/chat", json={"question": "What is inside?"})
    assert early_chat.status_code == 400
    assert early_chat.get_json()["code"] == "no_documents"

    pdf_bytes = build_pdf_bytes(
        [
            "DocuMind Architecture Overview: The ingestion layer validates PDF magic headers.",
            "Vector Indexing: FAISS IndexFlatIP stores normalized Gemini embeddings for page retrieval.",
        ]
    )

    upload_res = client.post(
        "/api/documents/upload",
        data={"files": (io.BytesIO(pdf_bytes), "architecture_guide.pdf")},
        content_type="multipart/form-data",
    )
    assert upload_res.status_code == 201
    upload_data = upload_res.get_json()
    assert len(upload_data["uploaded"]) == 1
    doc = upload_data["uploaded"][0]
    assert doc["filename"] == "architecture_guide.pdf"
    assert doc["page_count"] == 2
    assert len(upload_data["suggested_questions"]) >= 2

    # Duplicate upload detection
    dup_res = client.post(
        "/api/documents/upload",
        data={"files": (io.BytesIO(pdf_bytes), "architecture_guide.pdf")},
        content_type="multipart/form-data",
    )
    assert dup_res.status_code == 200
    assert len(dup_res.get_json()["duplicates"]) == 1

    # Grounded QA with source citations
    qa_res = client.post(
        "/api/chat",
        json={"question": "How does FAISS store Gemini embeddings?"},
    )
    assert qa_res.status_code == 200
    qa_data = qa_res.get_json()
    assert qa_data["grounded"] is True
    assert len(qa_data["sources"]) >= 1
    assert qa_data["sources"][0]["document_name"] == "architecture_guide.pdf"
    assert qa_data["sources"][0]["page"] in {1, 2}
    assert "architecture_guide.pdf" in qa_data["documents_used"]

    # Unanswerable question returns exact fallback without fabricated sources
    unanswerable_res = client.post(
        "/api/chat",
        json={"question": "What was the mars rover population 2099?"},
    )
    assert unanswerable_res.status_code == 200
    unanswerable_data = unanswerable_res.get_json()
    assert unanswerable_data["answer"] == INSUFFICIENT_INFO_RESPONSE
    assert unanswerable_data["sources"] == []
    assert unanswerable_data["grounded"] is False

    # Summarize document
    sum_res = client.post(
        "/api/documents/summarize",
        json={"document_id": doc["document_id"]},
    )
    assert sum_res.status_code == 200
    sum_data = sum_res.get_json()
    for heading in [
        "## Main Topic",
        "## Important Points",
        "## Key Findings",
        "## Important Terminology",
        "## Conclusion",
    ]:
        assert heading in sum_data["summary"]

    # Clear chat history
    clear_chat = client.delete("/api/chat/history")
    assert clear_chat.status_code == 200
    session_data = client.get("/api/session").get_json()
    assert session_data["chat_history"] == []

    # Delete document and verify vectors/metadata are purged
    del_res = client.delete(f"/api/documents/{doc['document_id']}")
    assert del_res.status_code == 200
    assert del_res.get_json()["documents"] == []

    after_del_chat = client.post(
        "/api/chat",
        json={"question": "How does FAISS store Gemini embeddings?"},
    )
    assert after_del_chat.status_code == 400
    assert after_del_chat.get_json()["code"] == "no_documents"


def test_invalid_and_scanned_pdf_uploads_return_clear_errors(app_with_mocks):
    client = app_with_mocks.test_client()

    bad_type = client.post(
        "/api/documents/upload",
        data={"files": (io.BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_type.status_code == 400
    assert bad_type.get_json()["code"] == "invalid_file_type"

    scanned_pdf = build_blank_page_pdf_bytes(1)
    scanned_res = client.post(
        "/api/documents/upload",
        data={"files": (io.BytesIO(scanned_pdf), "scanned.pdf")},
        content_type="multipart/form-data",
    )
    assert scanned_res.status_code == 422
    assert "ocr" in scanned_res.get_json()["error"].lower()
