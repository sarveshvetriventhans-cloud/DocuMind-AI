"""Google Gemini embedding generation service using the google-genai SDK."""

from __future__ import annotations

import logging
from typing import Sequence

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding generation fails or credentials are missing."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _is_configured_api_key(api_key: str | None) -> bool:
    if not api_key:
        return False
    stripped = api_key.strip()
    if not stripped or stripped == "your_gemini_api_key_here":
        return False
    return True


class GeminiEmbeddingService:
    """Generates semantic embeddings with Gemini embedding models."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        client: genai.Client | None = None,
        batch_size: int = 64,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        if not _is_configured_api_key(self.api_key):
            raise EmbeddingError(
                "GEMINI_API_KEY is not configured. Please add your valid Gemini API key in .env.",
                status_code=503,
            )
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks in batches using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []

        client = self._get_client()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            try:
                response = client.models.embed_content(
                    model=self.model_name,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
            except EmbeddingError:
                raise
            except Exception as exc:
                logger.error("Gemini document embedding failed (%s).", type(exc).__name__)
                raise EmbeddingError(
                    "Failed to generate document embeddings from Gemini API. "
                    "Verify your GEMINI_API_KEY and network connectivity.",
                    status_code=502,
                ) from exc

            embeddings = getattr(response, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise EmbeddingError(
                    "Unexpected embedding response count from Gemini API.",
                    status_code=502,
                )
            for item in embeddings:
                values = list(getattr(item, "values", []) or [])
                if not values:
                    raise EmbeddingError(
                        "Received empty embedding vector from Gemini API.",
                        status_code=502,
                    )
                vectors.append(values)

        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question using RETRIEVAL_QUERY task type."""
        if not query or not query.strip():
            raise EmbeddingError("Cannot embed an empty query.", status_code=400)

        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self.model_name,
                contents=query,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.error("Gemini query embedding failed (%s).", type(exc).__name__)
            raise EmbeddingError(
                "Failed to generate query embedding from Gemini API. "
                "Verify your GEMINI_API_KEY and network connectivity.",
                status_code=502,
            ) from exc

        embeddings = getattr(response, "embeddings", None) or []
        if not embeddings or not getattr(embeddings[0], "values", None):
            raise EmbeddingError(
                "Received empty query embedding from Gemini API.",
                status_code=502,
            )
        return list(embeddings[0].values)
