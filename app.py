"""DocuMind AI - Flask REST API and Web Application Entrypoint."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory, session
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from config import Config
from core.chunking import chunk_extracted_document
from core.embeddings import EmbeddingError, GeminiEmbeddingService, _is_configured_api_key
from core.pdf_processor import PDFProcessingError, extract_pdf_text
from core.rag_pipeline import RAGGenerationError, RAGPipeline
from core.retrieval import DocumentRetriever
from core.summarizer import DocumentSummarizer
from core.vector_store import SessionVectorStore
from utils.security import (
    SlidingWindowRateLimiter,
    apply_security_headers,
    compute_sha256,
    generate_document_id,
    generate_safe_server_filename,
    is_valid_hex_id,
    safe_join_within,
)
from utils.session_manager import DocumentRecord, SessionManager, SessionState
from utils.validators import (
    ValidationError,
    validate_chat_payload,
    validate_file_storage,
    validate_summarize_payload,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("documind")


def _error_response(message: str, code: str, status_code: int):
    return jsonify({"error": message, "code": code}), status_code


def validate_gemini_startup(api_key: str | None) -> bool:
    """Safely log whether GEMINI_API_KEY is configured without exposing its value."""
    is_ready = _is_configured_api_key(api_key)
    if is_ready:
        logger.info("Startup check: GEMINI_API_KEY is configured (value redacted).")
    else:
        logger.warning(
            "Startup check: GEMINI_API_KEY is NOT configured. "
            "Add your key to .env to enable embeddings, Q&A, and summarization."
        )
    return is_ready


def create_app(
    config_object: type[Config] = Config,
    embedding_service: GeminiEmbeddingService | None = None,
    rag_pipeline: RAGPipeline | None = None,
    summarizer: DocumentSummarizer | None = None,
) -> Flask:
    """Create and configure the Flask application with isolated session services."""
    frontend_dir = str(config_object.FRONTEND_DIR)
    app = Flask(
        __name__,
        static_folder=frontend_dir,
        static_url_path="",
    )

    app.config["SECRET_KEY"] = config_object.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config_object.MAX_CONTENT_LENGTH
    app.config["SESSION_COOKIE_NAME"] = config_object.SESSION_COOKIE_NAME
    app.config["SESSION_COOKIE_HTTPONLY"] = config_object.SESSION_COOKIE_HTTPONLY
    app.config["SESSION_COOKIE_SAMESITE"] = config_object.SESSION_COOKIE_SAMESITE
    app.config["SESSION_COOKIE_SECURE"] = config_object.SESSION_COOKIE_SECURE
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(
        minutes=config_object.SESSION_TTL_MINUTES
    )
    app.config["TESTING"] = getattr(config_object, "TESTING", False)

    gemini_api_key = config_object.resolve_gemini_api_key()
    gemini_configured_at_startup = validate_gemini_startup(gemini_api_key)

    embedder = embedding_service or GeminiEmbeddingService(
        api_key=gemini_api_key,
        model_name=config_object.GEMINI_EMBEDDING_MODEL,
    )
    retriever = DocumentRetriever(
        embedding_service=embedder,
        default_top_k=config_object.TOP_K_RETRIEVAL,
        min_similarity_score=config_object.MIN_SIMILARITY_SCORE,
    )
    pipeline = rag_pipeline or RAGPipeline(
        api_key=gemini_api_key,
        model_name=config_object.GEMINI_MODEL,
        retriever=retriever,
    )
    doc_summarizer = summarizer or DocumentSummarizer(
        api_key=gemini_api_key,
        model_name=config_object.GEMINI_MODEL,
    )
    session_manager = SessionManager(
        storage_root=config_object.SESSION_STORAGE_DIR,
        ttl_minutes=config_object.SESSION_TTL_MINUTES,
        vector_store_factory=SessionVectorStore,
    )
    rate_limiter = SlidingWindowRateLimiter(window_seconds=60)

    # Expose manager for lifecycle cleanup and testing verification.
    app.extensions["documind_session_manager"] = session_manager
    app.extensions["documind_config"] = config_object
    app.extensions["gemini_configured"] = gemini_configured_at_startup

    def _get_session_state(create: bool = True) -> SessionState | None:
        sid = session.get("sid")
        if create:
            state = session_manager.get_or_create_session(sid)
            if session.get("sid") != state.session_id:
                session["sid"] = state.session_id
                session.permanent = True
            return state
        return session_manager.get_existing_session(sid)

    def _check_rate_limit(endpoint_name: str, limit: int):
        sid = session.get("sid") or "anon"
        client_ip = request.remote_addr or "unknown"
        key = f"{endpoint_name}:{sid}:{client_ip}"
        allowed, retry_after = rate_limiter.allow(key, limit)
        if not allowed:
            resp = jsonify(
                {
                    "error": "Rate limit exceeded. Please wait briefly before retrying.",
                    "code": "rate_limit_exceeded",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp
        return None

    @app.after_request
    def _after_request(response):
        is_api = request.path.startswith("/api/")
        apply_security_headers(response, is_api=is_api)

        origin = request.headers.get("Origin")
        if origin and origin in config_object.ALLOWED_ORIGINS:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Vary"] = "Origin"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def _handle_payload_too_large(_exc):
        return _error_response(
            f"Upload payload exceeds maximum allowed request size.",
            "payload_too_large",
            413,
        )

    @app.errorhandler(HTTPException)
    def _handle_http_exception(exc: HTTPException):
        if request.path.startswith("/api/"):
            return _error_response(
                exc.description or "Request error.",
                "http_error",
                exc.code or 400,
            )
        return exc

    @app.errorhandler(Exception)
    def _handle_unexpected_error(exc: Exception):
        logger.error("Unhandled server error (%s).", type(exc).__name__)
        if request.path.startswith("/api/"):
            return _error_response(
                "An unexpected internal error occurred.",
                "internal_error",
                500,
            )
        return "Internal Server Error", 500

    # ------------------------------------------------------------------
    # Frontend Routes
    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        return send_from_directory(frontend_dir, "index.html")

    # ------------------------------------------------------------------
    # REST API Routes
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def api_health():
        gemini_ready = _is_configured_api_key(
            getattr(embedder, "api_key", "") or config_object.resolve_gemini_api_key()
        )
        return jsonify(
            {
                "status": "ok",
                "app": "DocuMind AI",
                "gemini_configured": gemini_ready,
                "models": {
                    "chat": config_object.GEMINI_MODEL,
                    "embedding": config_object.GEMINI_EMBEDDING_MODEL,
                },
                "limits": {
                    "max_file_size_mb": config_object.MAX_FILE_SIZE_MB,
                    "max_files_per_upload": config_object.MAX_FILES_PER_UPLOAD,
                    "max_docs_per_session": config_object.MAX_DOCS_PER_SESSION,
                    "max_pages_per_pdf": config_object.MAX_PAGES_PER_PDF,
                    "max_question_length": config_object.MAX_QUESTION_LENGTH,
                    "default_top_k": config_object.TOP_K_RETRIEVAL,
                },
            }
        )

    @app.get("/api/session")
    def api_session():
        state = _get_session_state(create=True)
        assert state is not None
        with state.lock:
            return jsonify(
                {
                    "documents": state.list_documents_public(),
                    "document_count": len(state.documents),
                    "chat_history": [msg.to_dict() for msg in state.chat_history],
                    "suggested_questions": state.get_all_suggested_questions(),
                }
            )

    @app.get("/api/documents")
    def api_list_documents():
        state = _get_session_state(create=True)
        assert state is not None
        with state.lock:
            docs = state.list_documents_public()
            return jsonify(
                {
                    "documents": docs,
                    "count": len(docs),
                    "suggested_questions": state.get_all_suggested_questions(),
                }
            )

    @app.post("/api/documents/upload")
    def api_upload_documents():
        limited = _check_rate_limit("upload", config_object.RATE_LIMIT_UPLOAD_PER_MIN)
        if limited is not None:
            return limited

        state = _get_session_state(create=True)
        assert state is not None

        files = request.files.getlist("files")
        if not files:
            single = request.files.getlist("file")
            files = single

        files = [f for f in files if f and getattr(f, "filename", "")]
        if not files:
            return _error_response(
                "Please select at least one PDF file to upload.",
                "missing_file",
                400,
            )

        if len(files) > config_object.MAX_FILES_PER_UPLOAD:
            return _error_response(
                f"You can upload at most {config_object.MAX_FILES_PER_UPLOAD} files at once.",
                "too_many_files",
                400,
            )

        uploaded_docs: list[dict[str, Any]] = []
        duplicates: list[dict[str, str]] = []
        errors: list[dict[str, Any]] = []

        for file_storage in files:
            with state.lock:
                if len(state.documents) >= config_object.MAX_DOCS_PER_SESSION:
                    errors.append(
                        {
                            "filename": file_storage.filename or "document.pdf",
                            "error": (
                                f"Session document limit of {config_object.MAX_DOCS_PER_SESSION} "
                                "reached. Remove a document before uploading more."
                            ),
                            "code": "session_doc_limit",
                            "status": 400,
                        }
                    )
                    continue

            try:
                clean_name, raw_bytes = validate_file_storage(
                    file_storage, config_object.MAX_FILE_SIZE_BYTES
                )
            except ValidationError as exc:
                errors.append(
                    {
                        "filename": file_storage.filename or "document.pdf",
                        "error": exc.message,
                        "code": exc.error_code,
                        "status": exc.status_code,
                    }
                )
                continue

            sha256 = compute_sha256(raw_bytes)
            existing = state.find_duplicate_by_hash(sha256)
            if existing is not None:
                duplicates.append(
                    {
                        "filename": clean_name,
                        "existing_document_id": existing.document_id,
                        "message": f"'{clean_name}' is already indexed in this session.",
                    }
                )
                continue

            server_filename = generate_safe_server_filename()
            temp_pdf_path = safe_join_within(state.temp_dir, server_filename)
            try:
                temp_pdf_path.write_bytes(raw_bytes)
                extracted = extract_pdf_text(
                    raw_bytes=raw_bytes,
                    filename=clean_name,
                    max_pages=config_object.MAX_PAGES_PER_PDF,
                )
                doc_id = generate_document_id()
                chunks = chunk_extracted_document(
                    extracted=extracted,
                    document_id=doc_id,
                    chunk_size=config_object.CHUNK_SIZE,
                    chunk_overlap=config_object.CHUNK_OVERLAP,
                )
                if not chunks:
                    raise PDFProcessingError(
                        "Unable to create text chunks from the uploaded PDF.",
                        "empty_chunks",
                        422,
                    )

                embeddings = embedder.embed_documents(
                    [chunk.page_content for chunk in chunks]
                )
                state.vector_store.add_chunks(chunks, embeddings)
                suggestions = pipeline.suggest_questions(extracted)

                record = DocumentRecord(
                    document_id=doc_id,
                    filename=clean_name,
                    server_filename=server_filename,
                    size_bytes=len(raw_bytes),
                    page_count=extracted.page_count,
                    chunk_count=len(chunks),
                    sha256=sha256,
                    uploaded_at=datetime.now(timezone.utc).isoformat(),
                    suggested_questions=suggestions,
                )
                pages_payload = [
                    {"page": p.page_number, "text": p.text} for p in extracted.pages
                ]
                state.add_document(record, pages_payload)
                uploaded_docs.append(record.to_public_dict())

            except PDFProcessingError as exc:
                temp_pdf_path.unlink(missing_ok=True)
                errors.append(
                    {
                        "filename": clean_name,
                        "error": exc.message,
                        "code": exc.error_code,
                        "status": exc.status_code,
                    }
                )
            except EmbeddingError as exc:
                temp_pdf_path.unlink(missing_ok=True)
                errors.append(
                    {
                        "filename": clean_name,
                        "error": exc.message,
                        "code": "embedding_error",
                        "status": exc.status_code,
                    }
                )
            except Exception as exc:
                temp_pdf_path.unlink(missing_ok=True)
                logger.error("Unexpected document processing failure (%s).", type(exc).__name__)
                errors.append(
                    {
                        "filename": clean_name,
                        "error": "Failed to process the uploaded PDF document.",
                        "code": "processing_error",
                        "status": 500,
                    }
                )

        if not uploaded_docs and not duplicates and errors:
            first = errors[0]
            return jsonify(
                {
                    "error": first["error"],
                    "code": first["code"],
                    "errors": errors,
                }
            ), int(first.get("status", 400))

        status_code = 201 if uploaded_docs else 200
        return (
            jsonify(
                {
                    "uploaded": uploaded_docs,
                    "duplicates": duplicates,
                    "errors": errors,
                    "documents": state.list_documents_public(),
                    "suggested_questions": state.get_all_suggested_questions(),
                }
            ),
            status_code,
        )

    @app.delete("/api/documents/<document_id>")
    def api_delete_document(document_id: str):
        if not is_valid_hex_id(document_id):
            return _error_response("Invalid document ID format.", "invalid_document_id", 400)

        state = _get_session_state(create=False)
        if state is None:
            return _error_response("Document not found in current session.", "not_found", 404)

        removed = state.remove_document(document_id)
        if removed is None:
            return _error_response("Document not found in current session.", "not_found", 404)

        return jsonify(
            {
                "deleted_document_id": document_id,
                "filename": removed.filename,
                "documents": state.list_documents_public(),
                "suggested_questions": state.get_all_suggested_questions(),
            }
        )

    @app.delete("/api/documents")
    def api_clear_documents():
        state = _get_session_state(create=False)
        if state is None:
            return jsonify({"cleared": 0, "documents": [], "suggested_questions": []})

        cleared = state.clear_documents()
        return jsonify(
            {
                "cleared": cleared,
                "documents": [],
                "suggested_questions": [],
            }
        )

    @app.post("/api/chat")
    def api_chat():
        limited = _check_rate_limit("chat", config_object.RATE_LIMIT_CHAT_PER_MIN)
        if limited is not None:
            return limited

        state = _get_session_state(create=True)
        assert state is not None

        payload = request.get_json(silent=True)
        try:
            question, document_ids, top_k = validate_chat_payload(
                payload, config_object.MAX_QUESTION_LENGTH
            )
        except ValidationError as exc:
            return _error_response(exc.message, exc.error_code, exc.status_code)

        with state.lock:
            if not state.documents:
                return _error_response(
                    "Please upload at least one PDF document before asking questions.",
                    "no_documents",
                    400,
                )
            if document_ids:
                missing = [doc_id for doc_id in document_ids if doc_id not in state.documents]
                if missing:
                    return _error_response(
                        "One or more requested documents were not found in your session.",
                        "document_not_found",
                        404,
                    )

        try:
            result = pipeline.answer_question(
                session=state,
                question=question,
                document_ids=document_ids,
                top_k=top_k,
            )
        except (EmbeddingError, RAGGenerationError) as exc:
            return _error_response(exc.message, "ai_service_error", exc.status_code)

        state.append_chat_turn(
            user_question=question,
            answer=result.answer,
            sources=result.sources,
        )

        return jsonify(
            {
                "question": question,
                "answer": result.answer,
                "sources": result.sources,
                "documents_used": result.documents_used,
                "grounded": result.grounded,
            }
        )

    @app.post("/api/documents/summarize")
    def api_summarize_documents():
        limited = _check_rate_limit("summarize", config_object.RATE_LIMIT_SUMMARIZE_PER_MIN)
        if limited is not None:
            return limited

        state = _get_session_state(create=True)
        assert state is not None

        payload = request.get_json(silent=True)
        try:
            target_doc_id = validate_summarize_payload(payload)
        except ValidationError as exc:
            return _error_response(exc.message, exc.error_code, exc.status_code)

        with state.lock:
            if target_doc_id is not None:
                if target_doc_id not in state.documents:
                    return _error_response(
                        "Document not found in current session.",
                        "document_not_found",
                        404,
                    )
                docs_pages = {
                    target_doc_id: (
                        state.documents[target_doc_id].filename,
                        state.page_texts.get(target_doc_id, []),
                    )
                }
            else:
                if not state.documents:
                    return _error_response(
                        "Please upload at least one PDF document to summarize.",
                        "no_documents",
                        400,
                    )
                docs_pages = {
                    doc_id: (doc.filename, state.page_texts.get(doc_id, []))
                    for doc_id, doc in state.documents.items()
                }

        try:
            summary_result = doc_summarizer.summarize(docs_pages)
        except RAGGenerationError as exc:
            return _error_response(exc.message, "ai_service_error", exc.status_code)

        return jsonify(summary_result)

    @app.delete("/api/chat/history")
    def api_clear_chat_history():
        state = _get_session_state(create=False)
        if state is not None:
            state.clear_chat_history()
        return jsonify({"status": "cleared"})

    return app


if __name__ == "__main__":
    application = create_app(Config)
    application.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
    )
