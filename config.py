"""Application configuration for DocuMind AI."""

from __future__ import annotations

import os
import secrets
import tempfile
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


class Config:
    """Centralized runtime configuration loaded from environment variables."""

    # Base paths
    BASE_DIR: Path = BASE_DIR
    FRONTEND_DIR: Path = BASE_DIR / "frontend"
    SESSION_STORAGE_DIR: Path = Path(
        os.getenv(
            "SESSION_STORAGE_DIR",
            str(Path(tempfile.gettempdir()) / "documind_ai_sessions"),
        )
    )

    # Flask settings
    SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    ENV: str = os.getenv("FLASK_ENV", "production")
    DEBUG: bool = _parse_bool(os.getenv("FLASK_DEBUG"), False)
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = _parse_int(os.getenv("PORT"), 5000)

    # Session cookie security
    SESSION_COOKIE_NAME: str = "documind_session"
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"
    SESSION_COOKIE_SECURE: bool = _parse_bool(
        os.getenv("SESSION_COOKIE_SECURE"), False
    )
    SESSION_TTL_MINUTES: int = _parse_int(os.getenv("SESSION_TTL_MINUTES"), 60)

    # CORS
    ALLOWED_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS", "http://127.0.0.1:5000,http://localhost:5000"
        ).split(",")
        if origin.strip()
    ]

    # Gemini AI settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    GEMINI_EMBEDDING_MODEL: str = os.getenv(
        "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
    ).strip()

    # Upload & PDF limits
    MAX_FILE_SIZE_MB: int = _parse_int(os.getenv("MAX_FILE_SIZE_MB"), 10)
    MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
    MAX_FILES_PER_UPLOAD: int = _parse_int(os.getenv("MAX_FILES_PER_UPLOAD"), 5)
    MAX_DOCS_PER_SESSION: int = _parse_int(os.getenv("MAX_DOCS_PER_SESSION"), 10)
    MAX_PAGES_PER_PDF: int = _parse_int(os.getenv("MAX_PAGES_PER_PDF"), 150)
    MAX_CONTENT_LENGTH: int = (MAX_FILE_SIZE_MB * MAX_FILES_PER_UPLOAD + 2) * 1024 * 1024

    # RAG & Chunking
    CHUNK_SIZE: int = _parse_int(os.getenv("CHUNK_SIZE"), 1000)
    CHUNK_OVERLAP: int = _parse_int(os.getenv("CHUNK_OVERLAP"), 200)
    TOP_K_RETRIEVAL: int = _parse_int(os.getenv("TOP_K_RETRIEVAL"), 5)
    MIN_SIMILARITY_SCORE: float = _parse_float(
        os.getenv("MIN_SIMILARITY_SCORE"), 0.25
    )
    MAX_QUESTION_LENGTH: int = _parse_int(os.getenv("MAX_QUESTION_LENGTH"), 2000)

    # Rate limits (per minute)
    RATE_LIMIT_CHAT_PER_MIN: int = _parse_int(
        os.getenv("RATE_LIMIT_CHAT_PER_MIN"), 20
    )
    RATE_LIMIT_UPLOAD_PER_MIN: int = _parse_int(
        os.getenv("RATE_LIMIT_UPLOAD_PER_MIN"), 10
    )
    RATE_LIMIT_SUMMARIZE_PER_MIN: int = _parse_int(
        os.getenv("RATE_LIMIT_SUMMARIZE_PER_MIN"), 10
    )

    @classmethod
    def resolve_gemini_api_key(cls) -> str:
        """Load .env if needed and return GEMINI_API_KEY from environment."""
        if cls is Config:
            load_dotenv(BASE_DIR / ".env")
            return os.getenv("GEMINI_API_KEY", "").strip()
        return cls.GEMINI_API_KEY.strip()


class TestConfig(Config):
    """Testing configuration with isolated temporary storage."""

    TESTING: bool = True
    DEBUG: bool = False
    SESSION_COOKIE_SECURE: bool = False
    GEMINI_API_KEY: str = "test-mock-key"
    RATE_LIMIT_CHAT_PER_MIN: int = 1000
    RATE_LIMIT_UPLOAD_PER_MIN: int = 1000
    RATE_LIMIT_SUMMARIZE_PER_MIN: int = 1000
