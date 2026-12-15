# DocuMind AI

> **Understand Your Documents. Ask Anything. Get Answers.**

DocuMind AI is a full-stack, security-conscious Retrieval-Augmented Generation (RAG) web application built with **Flask**, **Google Gemini (`google-genai`)**, **LangChain**, **FAISS**, **PyPDF**, and a modern responsive **HTML5 / CSS3 / Vanilla JS** SaaS interface. Users can upload multiple PDFs, ask natural-language questions across documents, inspect exact page-level source citations, and generate structured document summaries.

---

## 1. Project Overview

DocuMind AI acts as an intelligent personal document assistant for research papers, academic syllabi, corporate financial reports, and technical manuals. Every uploaded PDF is validated, parsed page-by-page, split into metadata-preserving chunks, embedded using Google's `gemini-embedding-001` model, and indexed into a session-isolated FAISS vector store. Questions are answered exclusively from retrieved document context via `gemini-3.8-flash` using the official `google-genai` Interactions API.

## 2. Problem Statement

General-purpose AI chatbots lack access to private user PDFs or hallucinate facts and citations when working with long documents. Reviewing multiple lengthy PDFs manually to cross-reference findings, extract terminology, or verify page-level evidence is slow and error-prone.

## 3. Objectives

- Deliver accurate, document-grounded question answering across one or multiple PDFs.
- Preserve exact document names and page numbers for transparent, inspectable source citations.
- Prevent hallucinations by refusing to answer when uploaded documents lack supporting evidence.
- Enforce real-world application security: strict PDF validation, session isolation, prompt-injection boundaries, rate limiting, and zero hardcoded secrets.

## 4. Features

- **Multi-PDF Drag-and-Drop Upload**: Upload multiple PDFs with real-time progress tracking, duplicate SHA-256 detection, and per-document removal or full session clearing.
- **Strict PDF Validation & Scanned PDF Handling**: Verifies `%PDF-` magic bytes, enforces size/page limits, rejects corrupted or encrypted PDFs, and clearly informs users when a scanned/image-only PDF has no extractable text (OCR not currently supported).
- **Multi-Document RAG Q&A**: Searches across all uploaded PDFs in the current session (or a user-selected subset of documents) with configurable `top_k` retrieval.
- **Verifiable Source Citations**: Displays clickable `[Document Name | p. X]` citation pills under every grounded answer so users can inspect the exact retrieved excerpt and similarity score.
- **Refusal Guardrail**: Replies *"I could not find sufficient information in your uploaded documents to answer this question."* when evidence is insufficient—never fabricating citations.
- **Structured Document Summarization**: Generates a 5-part summary (*Main Topic*, *Important Points*, *Key Findings*, *Important Terminology*, *Conclusion*) for a single PDF or across all session PDFs.
- **Contextual Question Suggestions**: Automatically suggests relevant starter questions after PDF indexing.
- **Modern Responsive SaaS UI**: Dark navy + blue/violet theme with light/dark mode toggle, mobile drawer navigation, Enter-to-send, copyable responses, and toast notifications.

## 5. Technology Stack

- **Frontend**: HTML5, CSS3, Vanilla JavaScript (ES6+), Fetch API, XMLHttpRequest upload progress
- **Backend**: Python 3.13, Flask 3.1.3, REST API architecture
- **AI & Embeddings**: Google GenAI SDK (`google-genai` 3.9.0), `gemini-3.8-flash` (Interactions API), `gemini-embedding-001`
- **Chunking & Vector Store**: `langchain-text-splitters`, `langchain-core`, `faiss-cpu` (`IndexFlatIP` cosine similarity), `numpy`
- **PDF Processing**: `pypdf`
- **Security & Testing**: `python-dotenv`, Flask signed cookies + server-side session isolation, `pytest`, `reportlab`

## 6. System Architecture

```mermaid
flowchart TB
    UI["Frontend UI (HTML5 / CSS3 / Vanilla JS)"] -->|"REST API (JSON / Multipart)"| API["Flask Application (app.py)"]

    subgraph Security["Security & Isolation Layer"]
        VAL["PDF & Payload Validators"]
        SEC["Rate Limiter, Sanitizer & Security Headers"]
        SESS["Per-Session State & Temp Dir Manager"]
    end

    API --> VAL
    API --> SEC
    API --> SESS

    subgraph Core["Modular RAG Core"]
        PDF["PyPDF Extractor"]
        CHUNK["LangChain Page Chunker"]
        EMB["Gemini Embedding Service"]
        FAISS["Session FAISS IndexFlatIP"]
        RET["Top-K Semantic Retriever"]
        GEN["RAG Pipeline & Prompt Guardrails"]
        SUM["Structured Summarizer"]
    end

    VAL --> PDF --> CHUNK --> EMB --> FAISS
    SESS --> FAISS
    API --> RET --> FAISS
    RET --> GEN
    API --> SUM
    EMB -->|"embed_content"| GEM["Google Gemini API"]
    GEN -->|"interactions.create (store=False)"| GEM
    SUM -->|"interactions.create (store=False)"| GEM
```

## 7. RAG Workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as Web UI
    participant API as Flask API
    participant PDF as PyPDF & Chunker
    participant Embed as Gemini Embeddings
    participant FAISS as Session FAISS Store
    participant LLM as Gemini 3.8 Flash

    User->>UI: Upload PDF(s)
    UI->>API: POST /api/documents/upload
    API->>PDF: Validate header, extract pages & split chunks
    PDF->>Embed: Embed chunks (RETRIEVAL_DOCUMENT)
    Embed->>FAISS: Store normalized vectors + page metadata
    API-->>UI: Document metadata + suggested questions

    User->>UI: Ask a question
    UI->>API: POST /api/chat
    API->>Embed: Embed query (RETRIEVAL_QUERY)
    Embed->>FAISS: Similarity search (Top-K, filtered by session)
    FAISS-->>API: Relevant chunks + document/page metadata
    API->>LLM: System prompt + <UNTRUSTED_DOCUMENT_CONTEXT> + question
    LLM-->>API: Grounded answer with inline citations
    API-->>UI: Answer + verifiable source excerpts
```

## 8. Folder Structure

```text
DocuMind-AI/
├── app.py                      # Flask REST API & frontend serving
├── config.py                   # Environment-driven configuration
├── requirements.txt            # Pinned Python dependencies
├── .env.example                # Safe environment variable template
├── .gitignore                  # Secret, upload, index, and cache exclusions
├── README.md
├── frontend/
│   ├── index.html              # Responsive SaaS dashboard & chat workspace
│   ├── css/
│   │   └── style.css           # Dark navy + light theme styling
│   └── js/
│       ├── app.js              # App bootstrap, health check, theme & modals
│       ├── chat.js             # Chat UI, XSS-safe Markdown, citations & summary
│       └── upload.js           # Drag-and-drop upload, progress & doc management
├── core/
│   ├── __init__.py
│   ├── pdf_processor.py        # PyPDF parsing & validation
│   ├── chunking.py             # LangChain metadata-preserving chunking
│   ├── embeddings.py           # Gemini embedding client wrapper
│   ├── vector_store.py         # Per-session FAISS IndexFlatIP store
│   ├── retrieval.py            # Similarity search & threshold filtering
│   ├── rag_pipeline.py         # Prompt-injection-hardened RAG & suggestions
│   └── summarizer.py           # 5-section structured document summarizer
├── utils/
│   ├── __init__.py
│   ├── validators.py           # PDF magic bytes & JSON payload validation
│   ├── security.py             # Sanitization, path containment, rate limiting, CSP
│   └── session_manager.py      # Isolated sessions & TTL temp cleanup
├── tests/
│   ├── conftest.py             # Deterministic offline Gemini mocks & fixtures
│   ├── test_pdf_processor.py
│   ├── test_validators.py
│   ├── test_security.py
│   ├── test_api.py
│   └── test_session_isolation.py
├── assets/
│   └── README.md
└── docs/
    ├── architecture.md
    └── security.md
```

## 9. Installation Guide

1. **Clone the repository**
   ```bash
   git clone <your-repository-url>
   cd DocuMind-AI
   ```

2. **Create and activate a Python virtual environment**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 10. Environment & Gemini API Setup

1. Create a `.env` file from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   *(On Windows PowerShell: `Copy-Item .env.example .env`)*

2. Generate a Gemini API key from [Google AI Studio](https://aistudio.google.com/) and set it in `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.8-flash
   GEMINI_EMBEDDING_MODEL=gemini-embedding-001
   FLASK_SECRET_KEY=replace-with-a-64-char-random-hex-secret
   ```

3. Generate a secure `FLASK_SECRET_KEY`:
   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"
   ```

## 11. Running Locally

```bash
python app.py
```

Open your browser to `http://127.0.0.1:5000`.

For production deployments, run behind a WSGI server such as `gunicorn` or `waitress` over HTTPS with `SESSION_COOKIE_SECURE=true` and `ALLOWED_ORIGINS` set to your exact origin.

## 12. API Endpoint Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service readiness, Gemini key configuration boolean, active model names, and upload/query limits |
| `GET` | `/api/session` | Initializes/fetches current session documents, chat history, and suggested questions |
| `POST` | `/api/documents/upload` | Multipart upload (`files`) validating, extracting, chunking, embedding, and indexing PDFs |
| `GET` | `/api/documents` | Lists documents indexed in the caller's session |
| `DELETE` | `/api/documents/<document_id>` | Removes a single document, its temp file, and its FAISS vectors from the caller's session |
| `DELETE` | `/api/documents` | Clears all documents and vectors from the caller's session |
| `POST` | `/api/chat` | Runs RAG retrieval + Gemini generation for `{ "question": "...", "document_ids": [...], "top_k": 5 }` |
| `POST` | `/api/documents/summarize` | Generates a 5-section summary for `{ "document_id": "..." }` or all session documents |
| `DELETE` | `/api/chat/history` | Clears conversation history for the caller's session |

## 13. Security Implementation

See [docs/security.md](docs/security.md) for full details. Key protections include:
- Environment-only secret loading (`GEMINI_API_KEY` is never exposed to clients or logs).
- Strict `%PDF-` magic-byte verification, file size (`10 MB`) and page count (`150`) limits, and safe server-side UUID filenames.
- Complete per-session isolation of documents, temporary folders, chat history, and FAISS indexes, with automatic TTL cleanup.
- Untrusted document delimiter wrapping (`<UNTRUSTED_DOCUMENT_CONTEXT>`) and system instruction hardening against prompt injection.
- Sliding-window rate limiting on upload, chat, and summarize routes, plus `CSP`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and `Cache-Control: no-store`.
- `store=False` on Gemini Interactions API calls to minimize server-side retention.

## 14. Testing Instructions

Run the automated test suite (uses deterministic offline mocks—no live API key required):

```bash
pytest -v
```

Syntax verification across all Python modules:

```bash
python -m compileall -q app.py config.py core utils tests
```

## 15. Known Limitations

- **Scanned / Image-Only PDFs**: OCR is not currently supported; PDFs without extractable text return an informative `422` error.
- **In-Memory Session Store**: Default session metadata and FAISS indexes live in memory per worker process with temporary files in OS temp storage. Multi-worker production scaling requires external session/vector persistence (e.g., Redis + persistent vector DB).
- **Third-Party Processing**: Relevant retrieved document excerpts and user queries are transmitted to Google's Gemini API for embedding and generation.
- **Prompt Injection Risk**: Delimiters and system guardrails strongly mitigate embedded PDF instructions, though no LLM system can claim 100% immunity against all adversarial prompt injections.

## 16. Future Enhancements

- OCR fallback (e.g., Tesseract / Document AI) for scanned PDFs
- Support for `.docx`, `.txt`, and `.md` documents
- Hybrid retrieval (BM25 lexical + FAISS semantic + cross-encoder reranking)
- Authenticated user accounts with persistent encrypted document workspaces
- Side-by-side document comparison and Markdown/PDF summary export

## 17. Screenshots

See [`assets/README.md`](assets/README.md) for screenshot placement guidelines once captured from your local running instance.
