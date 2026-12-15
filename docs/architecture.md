# DocuMind AI — System Architecture

## Overview

DocuMind AI follows a modular Retrieval-Augmented Generation (RAG) architecture designed for strict separation of concerns, per-session tenant isolation, and verifiable source attribution.

## System Architecture Diagram

```mermaid
flowchart TB
    User["User Browser (HTML5 / CSS3 / Vanilla JS)"] -->|"HTTPS / Fetch API + XHR"| Flask["Flask REST API (app.py)"]

    subgraph SecurityLayer["Security & Session Layer (utils/)"]
        Val["Input & PDF Validation (validators.py)"]
        Sec["Sanitization, Rate Limiter & Headers (security.py)"]
        Sess["Session Manager & Temp Cleanup (session_manager.py)"]
    end

    Flask --> Val
    Flask --> Sec
    Flask --> Sess

    subgraph RAGPipeline["Modular RAG Pipeline (core/)"]
        PDF["PDF Text Extractor (PyPDF)"]
        Chunk["Page-Aware Chunker (LangChain Text Splitters)"]
        Embed["Embedding Service (gemini-embedding-001)"]
        FAISS["Session FAISS Vector Store (IndexFlatIP)"]
        Ret["Semantic Retriever (Top-K + Score Threshold)"]
        Prompt["Prompt Boundary & Grounding (rag_pipeline.py)"]
        Sum["Structured Summarizer (summarizer.py)"]
    end

    Val --> PDF --> Chunk --> Embed --> FAISS
    Sess -->|"Isolated per session"| FAISS
    Flask --> Ret --> FAISS
    Ret --> Prompt
    Flask --> Sum

    Prompt -->|"google-genai Interactions API (store=False)"| Gemini["Google Gemini (gemini-3.8-flash)"]
    Sum -->|"google-genai Interactions API (store=False)"| Gemini
    Embed -->|"google-genai embed_content"| Gemini
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `app.py` | Flask application factory, REST endpoints, error handlers, rate limiting, security headers |
| `config.py` | Environment variable parsing via `python-dotenv`, runtime limits, cookie & CORS settings |
| `core/pdf_processor.py` | PyPDF text extraction, page preservation, encryption/corruption/scanned-PDF detection |
| `core/chunking.py` | Per-page overlapping text splitting with LangChain preserving `document_id`, `document_name`, and `page` |
| `core/embeddings.py` | Batched `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` embedding generation via `google-genai` |
| `core/vector_store.py` | Thread-safe per-session `faiss.IndexFlatIP` cosine similarity store with clean document deletion |
| `core/retrieval.py` | Query embedding, similarity filtering, and snippet formatting |
| `core/rag_pipeline.py` | Untrusted context delimiter wrapping, prompt-injection instructions, Gemini `interactions.create`, citation deduplication, and question suggestions |
| `core/summarizer.py` | Bounded multi-page sampling and 5-section structured summarization |
| `utils/validators.py` | PDF magic-byte inspection, file size limits, chat/summarize payload validation |
| `utils/security.py` | Filename sanitization, path traversal containment, sliding-window rate limiter, CSP & security headers |
| `utils/session_manager.py` | Isolated `SessionState` containers, SHA-256 duplicate detection, TTL expiration, and temp file purging |
