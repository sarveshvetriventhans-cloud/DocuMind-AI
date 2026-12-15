"""Tests verifying strict multi-session isolation and temporary resource cleanup."""

from __future__ import annotations

import io

from tests.conftest import build_pdf_bytes


def test_sessions_cannot_access_each_others_documents_or_vectors(app_with_mocks):
    client_a = app_with_mocks.test_client()
    client_b = app_with_mocks.test_client()

    pdf_a = build_pdf_bytes(["Session A confidential merger budget is $42 million."])
    res_a = client_a.post(
        "/api/documents/upload",
        data={"files": (io.BytesIO(pdf_a), "session_a_secret.pdf")},
        content_type="multipart/form-data",
    )
    assert res_a.status_code == 201
    doc_a_id = res_a.get_json()["uploaded"][0]["document_id"]

    # Session B sees zero documents
    list_b = client_b.get("/api/documents")
    assert list_b.status_code == 200
    assert list_b.get_json()["documents"] == []

    # Session B cannot delete Session A's document
    del_b = client_b.delete(f"/api/documents/{doc_a_id}")
    assert del_b.status_code == 404

    # Session B cannot summarize Session A's document
    sum_b = client_b.post("/api/documents/summarize", json={"document_id": doc_a_id})
    assert sum_b.status_code == 404

    # Session B cannot query Session A's documents
    chat_b = client_b.post("/api/chat", json={"question": "What is the merger budget?"})
    assert chat_b.status_code == 400
    assert chat_b.get_json()["code"] == "no_documents"

    # Even after Session B uploads its own document, it still cannot target Session A's document
    pdf_b = build_pdf_bytes(["Session B public handbook about onboarding."])
    res_b = client_b.post(
        "/api/documents/upload",
        data={"files": (io.BytesIO(pdf_b), "onboarding.pdf")},
        content_type="multipart/form-data",
    )
    assert res_b.status_code == 201
    scoped_chat_b = client_b.post(
        "/api/chat",
        json={"question": "What is the merger budget?", "document_ids": [doc_a_id]},
    )
    assert scoped_chat_b.status_code == 404

    # Verify Session A still owns its document and can delete it cleanly
    list_a = client_a.get("/api/documents")
    assert len(list_a.get_json()["documents"]) == 1

    # Check temp files exist only in Session A's folder and are cleaned up on delete
    manager = app_with_mocks.extensions["documind_session_manager"]
    with client_a.session_transaction() as sess_a:
        sid_a = sess_a["sid"]
    state_a = manager.get_existing_session(sid_a)
    assert state_a is not None
    assert len(list(state_a.temp_dir.glob("*.pdf"))) == 1

    del_a = client_a.delete(f"/api/documents/{doc_a_id}")
    assert del_a.status_code == 200
    assert len(list(state_a.temp_dir.glob("*.pdf"))) == 0
