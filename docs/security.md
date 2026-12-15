# DocuMind AI — Security Architecture & Controls

DocuMind AI treats uploaded PDFs and user prompts as untrusted inputs and enforces defense-in-depth across upload validation, session isolation, prompt construction, API hardening, and secret hygiene.

## 1. API Key & Repository Security
- `GEMINI_API_KEY` and `FLASK_SECRET_KEY` are loaded exclusively from environment variables (`python-dotenv` for local development).
- API keys are never hardcoded, never logged, and never returned in `/api/health` or error payloads.
- `.gitignore` excludes `.env`, `.env.*`, `secrets.toml`, virtual environments, runtime uploads/sessions, FAISS artifacts, and logs.

## 2. PDF Upload & File System Security
- **Magic Byte Inspection**: Every uploaded file is verified to end with `.pdf` AND contain the `%PDF-` signature within the first 1024 bytes.
- **Size & Page Limits**: Enforces configurable `MAX_FILE_SIZE_MB` (default `10 MB`), `MAX_FILES_PER_UPLOAD` (default `5`), `MAX_DOCS_PER_SESSION` (default `10`), and `MAX_PAGES_PER_PDF` (default `150`).
- **Malicious/Unsupported File Rejection**: Rejects empty files, corrupted streams, encrypted/password-protected PDFs, and image-only/scanned PDFs without extractable text.
- **No Active Execution**: Text is extracted purely with `pypdf.PdfReader(...).extract_text()`; embedded scripts, JavaScript actions, and attachments are never executed.
- **Path Traversal Prevention**: Server-side storage uses random UUID hex filenames (`<uuid>.pdf`) inside session-specific temp directories verified with `safe_join_within()`.

## 3. Session Isolation & Data Privacy
- Each user receives a server-generated 32-character hex session ID stored in an `HttpOnly`, `SameSite=Lax` Flask cookie (`SESSION_COOKIE_SECURE=true` recommended in HTTPS production).
- Each session owns an isolated `SessionVectorStore` (FAISS `IndexFlatIP`), document metadata map, chat history, and temporary directory.
- Requests targeting a `document_id` outside the caller's session return `404` without disclosing whether the ID exists in another session.
- Sessions automatically expire after `SESSION_TTL_MINUTES` (default `60`), purging temporary PDF files and in-memory FAISS vectors.
- **Third-Party AI Processing**: Relevant retrieved text excerpts and user questions are sent to the Google Gemini API (`store=False`) to generate embeddings and responses. Users should avoid uploading highly regulated/confidential documents unless permitted by their Gemini API tier and organization policy.

## 4. Prompt Injection Protection
- System instructions explicitly separate trusted behavioral rules from untrusted retrieved text wrapped inside `<UNTRUSTED_DOCUMENT_CONTEXT>...</UNTRUSTED_DOCUMENT_CONTEXT>` (and `<UNTRUSTED_DOCUMENT_CONTENT>` for summaries).
- Instructions embedded inside PDFs attempting to override rules, exfiltrate system prompts, or print environment secrets are ignored.
- When context does not support an answer, the pipeline returns:
  `"I could not find sufficient information in your uploaded documents to answer this question."`
- *Honest limitation*: Prompt injection in LLMs is mitigated through strict delimiters, instruction hierarchy, and grounding checks, but cannot be mathematically guaranteed to 0% risk across all adversarial inputs.

## 5. REST API & Frontend Hardening
- Strict input schema validation on all JSON payloads (`MAX_QUESTION_LENGTH=2000`, `top_k` bounded `1..20`, hex ID validation).
- In-memory sliding-window rate limiting on `/api/chat`, `/api/documents/upload`, and `/api/documents/summarize` returning HTTP `429` with `Retry-After`.
- Security headers on all responses: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Content-Security-Policy` (no inline scripts), and `Cache-Control: no-store` on `/api/*`.
- Restrictive CORS: allows only explicitly configured `ALLOWED_ORIGINS` (never `*`).
- Frontend Markdown rendering builds DOM nodes via `.textContent` rather than injecting raw untrusted HTML.
