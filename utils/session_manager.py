"""Isolated per-session state, document tracking, and temporary resource cleanup."""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils.security import generate_session_id, is_valid_hex_id, safe_join_within


@dataclass
class DocumentRecord:
    """Metadata for an indexed PDF within a user session."""

    document_id: str
    filename: str
    server_filename: str
    size_bytes: int
    page_count: int
    chunk_count: int
    sha256: str
    uploaded_at: str
    suggested_questions: list[str] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public-safe metadata (never expose server_filename or paths)."""
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
            "uploaded_at": self.uploaded_at,
            "suggested_questions": list(self.suggested_questions),
        }


@dataclass
class ChatMessage:
    """Single message turn stored in session conversation history."""

    role: str
    content: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "sources": list(self.sources),
            "timestamp": self.timestamp,
        }


class SessionState:
    """Isolated runtime container for a single user session."""

    def __init__(self, session_id: str, temp_dir: Path, vector_store: Any) -> None:
        self.session_id = session_id
        self.temp_dir = temp_dir
        self.vector_store = vector_store
        self.documents: dict[str, DocumentRecord] = {}
        self.page_texts: dict[str, list[dict[str, Any]]] = {}
        self.chat_history: list[ChatMessage] = []
        now = time.time()
        self.created_at = now
        self.last_accessed = now
        self.lock = threading.RLock()

    def touch(self) -> None:
        self.last_accessed = time.time()

    def find_duplicate_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self.lock:
            for doc in self.documents.values():
                if doc.sha256 == sha256:
                    return doc
            return None

    def add_document(
        self,
        record: DocumentRecord,
        pages: list[dict[str, Any]],
    ) -> None:
        with self.lock:
            self.documents[record.document_id] = record
            self.page_texts[record.document_id] = pages
            self.touch()

    def remove_document(self, document_id: str) -> DocumentRecord | None:
        with self.lock:
            record = self.documents.pop(document_id, None)
            if record is None:
                return None
            self.page_texts.pop(document_id, None)
            self.vector_store.remove_document(document_id)
            if record.server_filename:
                try:
                    file_path = safe_join_within(self.temp_dir, record.server_filename)
                    if file_path.exists():
                        file_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self.touch()
            return record

    def clear_documents(self) -> int:
        with self.lock:
            count = len(self.documents)
            self.documents.clear()
            self.page_texts.clear()
            self.vector_store.clear()
            if self.temp_dir.exists():
                for item in self.temp_dir.iterdir():
                    if item.is_file():
                        item.unlink(missing_ok=True)
            self.touch()
            return count

    def append_chat_turn(
        self,
        user_question: str,
        answer: str,
        sources: list[dict[str, Any]],
    ) -> None:
        with self.lock:
            self.chat_history.append(ChatMessage(role="user", content=user_question))
            self.chat_history.append(
                ChatMessage(role="assistant", content=answer, sources=sources)
            )
            self.touch()

    def clear_chat_history(self) -> None:
        with self.lock:
            self.chat_history.clear()
            self.touch()

    def list_documents_public(self) -> list[dict[str, Any]]:
        with self.lock:
            return [doc.to_public_dict() for doc in self.documents.values()]

    def get_all_suggested_questions(self) -> list[str]:
        with self.lock:
            seen: set[str] = set()
            suggestions: list[str] = []
            for doc in reversed(list(self.documents.values())):
                for q in doc.suggested_questions:
                    if q not in seen:
                        seen.add(q)
                        suggestions.append(q)
                        if len(suggestions) >= 6:
                            return suggestions
            return suggestions


class SessionManager:
    """Manages isolated user sessions with TTL expiration and cleanup."""

    def __init__(
        self,
        storage_root: Path,
        ttl_minutes: int,
        vector_store_factory,
    ) -> None:
        self.storage_root = Path(storage_root)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(60, ttl_minutes * 60)
        self._vector_store_factory = vector_store_factory
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.RLock()

    def get_or_create_session(self, session_id: str | None) -> SessionState:
        with self._lock:
            self.cleanup_expired_sessions()

            if is_valid_hex_id(session_id) and session_id in self._sessions:
                state = self._sessions[session_id]
                state.touch()
                return state

            new_id = generate_session_id()
            session_dir = safe_join_within(self.storage_root, new_id)
            session_dir.mkdir(parents=True, exist_ok=True)
            state = SessionState(
                session_id=new_id,
                temp_dir=session_dir,
                vector_store=self._vector_store_factory(),
            )
            self._sessions[new_id] = state
            return state

    def get_existing_session(self, session_id: str | None) -> SessionState | None:
        with self._lock:
            self.cleanup_expired_sessions()
            if not is_valid_hex_id(session_id):
                return None
            state = self._sessions.get(session_id)
            if state is not None:
                state.touch()
            return state

    def cleanup_expired_sessions(self) -> int:
        now = time.time()
        removed = 0
        with self._lock:
            expired_ids = [
                sid
                for sid, state in self._sessions.items()
                if (now - state.last_accessed) > self.ttl_seconds
            ]
            for sid in expired_ids:
                state = self._sessions.pop(sid, None)
                if state is not None:
                    self._destroy_session_resources(state)
                    removed += 1
        return removed

    def destroy_session(self, session_id: str) -> bool:
        with self._lock:
            state = self._sessions.pop(session_id, None)
            if state is None:
                return False
            self._destroy_session_resources(state)
            return True

    def cleanup_all(self) -> None:
        with self._lock:
            for sid in list(self._sessions.keys()):
                state = self._sessions.pop(sid)
                self._destroy_session_resources(state)

    @staticmethod
    def _destroy_session_resources(state: SessionState) -> None:
        try:
            state.vector_store.clear()
        except Exception:
            pass
        if state.temp_dir.exists():
            shutil.rmtree(state.temp_dir, ignore_errors=True)
