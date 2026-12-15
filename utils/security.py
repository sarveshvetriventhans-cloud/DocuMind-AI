"""Security utilities: sanitization, path containment, rate limiting, and headers."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path


class SecurityError(Exception):
    """Raised when a security boundary check fails."""


_HEX_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def generate_document_id() -> str:
    """Return a cryptographically random 32-char lowercase hex identifier."""
    return uuid.uuid4().hex


def generate_session_id() -> str:
    """Return a cryptographically random 32-char lowercase hex session ID."""
    return uuid.uuid4().hex


def generate_safe_server_filename() -> str:
    """Return a safe server-side PDF filename with no user-controlled text."""
    return f"{uuid.uuid4().hex}.pdf"


def is_valid_hex_id(value: str | None) -> bool:
    """Validate that an identifier is strictly a 32-character lowercase hex string."""
    if not isinstance(value, str):
        return False
    return bool(_HEX_ID_PATTERN.fullmatch(value))


def sanitize_filename(filename: str | None) -> str:
    """Sanitize a user-supplied filename for safe display and logging."""
    if not filename or not isinstance(filename, str):
        return "document.pdf"

    # Strip any directory components (both POSIX and Windows separators)
    basename = filename.replace("\\", "/").split("/")[-1].strip()
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", basename).strip(". ")

    if not cleaned:
        return "document.pdf"

    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"

    if len(cleaned) > 120:
        stem = cleaned[:-4][:116]
        cleaned = f"{stem}.pdf"

    return cleaned


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def safe_join_within(base_dir: Path, *parts: str) -> Path:
    """Resolve a path under base_dir and verify no path traversal occurred."""
    resolved_base = base_dir.resolve()
    candidate = resolved_base.joinpath(*parts).resolve()
    if not candidate.is_relative_to(resolved_base):
        raise SecurityError("Attempted path traversal outside controlled directory.")
    return candidate


def mask_secret(value: str | None) -> str:
    """Mask sensitive tokens before any diagnostic rendering."""
    if not value:
        return "<unset>"
    if len(value) <= 8:
        return "****"
    return f"{value[:3]}...{value[-3:]}"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, max_requests: int) -> tuple[bool, int]:
        """Check whether key may proceed; returns (allowed, retry_after_seconds)."""
        if max_requests <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0


def apply_security_headers(response, is_api: bool = False):
    """Attach hardened HTTP security headers to Flask responses."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self';"
    )
    if is_api:
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response
