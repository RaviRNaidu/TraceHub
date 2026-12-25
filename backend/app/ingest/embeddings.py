"""Batched Google AI Studio Gemini embedding client with Postgres caching and 429 backoff."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx

if TYPE_CHECKING:
    from psycopg import AsyncConnection

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_PLACEHOLDER_PREFIXES = ("your_", "changeme", "<")


class EmbeddingError(RuntimeError):
    """Raised when the Gemini embedding API fails or returns invalid data."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class EmbeddingConfigError(EmbeddingError):
    """Raised when an uncached embedding call is attempted without a valid API key."""


def make_embedding_cache_key(
    embed_model: str,
    embed_dim: int,
    task_type: TaskType,
    content: str,
) -> str:
    """Build deterministic cache key: sha256(embed_model:embed_dim:task_type:content)."""
    payload = f"{embed_model}:{embed_dim}:{task_type}:{content}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_valid_api_key(api_key: str) -> bool:
    stripped = api_key.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    return max(0.0, seconds)


class EmbeddingCache(Protocol):
    async def get_many(self, keys: list[str]) -> dict[str, list[float]]: ...

    async def put_many(
        self,
        entries: list[tuple[str, str, int, TaskType, list[float]]],
    ) -> None: ...


class PostgresEmbeddingCache:
    """PostgreSQL-backed embedding cache reading/writing the embedding_cache table."""

    def __init__(self, conn: AsyncConnection[Any]) -> None:
        self._conn = conn

    async def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                SELECT cache_key, embedding
                FROM embedding_cache
                WHERE cache_key = ANY(%s);
                """,
                (keys,),
            )
            rows = await cur.fetchall()
        result: dict[str, list[float]] = {}
        for cache_key, embedding in rows:
            raw_vals = embedding.to_list() if hasattr(embedding, "to_list") else embedding
            result[str(cache_key)] = [float(x) for x in raw_vals]
        return result

    async def put_many(
        self,
        entries: list[tuple[str, str, int, TaskType, list[float]]],
    ) -> None:
        if not entries:
            return
        async with self._conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO embedding_cache (
                    cache_key, embed_model, embed_dim, task_type, embedding
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (cache_key) DO NOTHING;
                """,
                entries,
            )


class GeminiEmbeddingClient:
    """Calls Gemini batchEmbedContents with explicit 768d output, task_type, and caching."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dim: int = 768,
        batch_size: int = 32,
        cache: EmbeddingCache | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        timeout_seconds: float = 30.0,
        cache_only: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if output_dim < 1:
            raise ValueError("output_dim must be >= 1")

        self.api_key = api_key
        self.model = model
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.cache = cache
        self._external_client = http_client
        self._sleep = sleep_fn
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.timeout_seconds = timeout_seconds
        self.cache_only = cache_only

    @property
    def endpoint_url(self) -> str:
        return f"{GEMINI_API_BASE}/models/{self.model}:batchEmbedContents"

    async def _post_batch(
        self,
        client: httpx.AsyncClient,
        texts: list[str],
        task_type: TaskType,
    ) -> list[list[float]]:
        if not _is_valid_api_key(self.api_key):
            raise EmbeddingConfigError(
                "GEMINI_API_KEY is not configured; cannot generate uncached embeddings."
            )

        payload = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": self.output_dim,
                }
                for text in texts
            ]
        }
        headers = {
            "x-goog-api-key": self.api_key.strip(),
            "Content-Type": "application/json",
        }

        last_error: EmbeddingError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await client.post(
                    self.endpoint_url,
                    json=payload,
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                last_error = EmbeddingError(f"Gemini embedding request failed: {exc}")
                if attempt < self.max_retries:
                    await self._sleep(self.base_backoff_seconds * (2**attempt))
                    continue
                raise last_error from exc

            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers.get("retry-after"))
                delay = (
                    retry_after
                    if retry_after is not None
                    else self.base_backoff_seconds * (2**attempt)
                )
                last_error = EmbeddingError(
                    "Gemini embedding API returned HTTP 429 (rate limited).",
                    status_code=429,
                    retry_after=retry_after,
                )
                if attempt < self.max_retries:
                    await self._sleep(delay)
                    continue
                raise last_error

            if response.status_code >= 500:
                last_error = EmbeddingError(
                    f"Gemini embedding API returned HTTP {response.status_code}.",
                    status_code=response.status_code,
                )
                if attempt < self.max_retries:
                    await self._sleep(self.base_backoff_seconds * (2**attempt))
                    continue
                raise last_error

            if response.status_code >= 400:
                detail = response.text[:300]
                raise EmbeddingError(
                    f"Gemini embedding API returned HTTP {response.status_code}: {detail}",
                    status_code=response.status_code,
                )

            data = response.json()
            raw_embeddings = data.get("embeddings")
            if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
                raise EmbeddingError(
                    f"Expected {len(texts)} embeddings from Gemini, got "
                    f"{len(raw_embeddings) if isinstance(raw_embeddings, list) else 'invalid'}."
                )

            vectors: list[list[float]] = []
            for item in raw_embeddings:
                values = item.get("values") if isinstance(item, dict) else None
                if not isinstance(values, list) or len(values) != self.output_dim:
                    actual = len(values) if isinstance(values, list) else "invalid"
                    raise EmbeddingError(
                        f"Expected embedding dim {self.output_dim}, got {actual}."
                    )
                vectors.append([float(v) for v in values])
            return vectors

        assert last_error is not None
        raise last_error

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: TaskType = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Embed texts in order using cache lookup, deduplication, and batched API calls."""
        if not texts:
            return []

        keys = [
            make_embedding_cache_key(self.model, self.output_dim, task_type, text)
            for text in texts
        ]

        cached: dict[str, list[float]] = {}
        if self.cache is not None:
            unique_keys = list(dict.fromkeys(keys))
            cached = await self.cache.get_many(unique_keys)

        # Deduplicate uncached texts within this call so identical inputs hit the API once.
        missing_by_key: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in missing_by_key:
                missing_by_key[key] = text

        if missing_by_key:
            if self.cache_only:
                raise EmbeddingConfigError(
                    "Query embedding is not cached; external embeddings are disabled. "
                    "Choose a pre-indexed demo query."
                )
            missing_items = list(missing_by_key.items())
            new_cache_entries: list[tuple[str, str, int, TaskType, list[float]]] = []

            async def _fetch_all(client: httpx.AsyncClient) -> None:
                for start in range(0, len(missing_items), self.batch_size):
                    batch = missing_items[start : start + self.batch_size]
                    batch_keys = [k for k, _ in batch]
                    batch_texts = [t for _, t in batch]
                    vectors = await self._post_batch(client, batch_texts, task_type)
                    for key, vector in zip(batch_keys, vectors, strict=True):
                        cached[key] = vector
                        new_cache_entries.append(
                            (key, self.model, self.output_dim, task_type, vector)
                        )

            if self._external_client is not None:
                await _fetch_all(self._external_client)
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    await _fetch_all(client)

            if self.cache is not None and new_cache_entries:
                await self.cache.put_many(new_cache_entries)

        return [cached[key] for key in keys]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query using RETRIEVAL_QUERY task_type."""
        vectors = await self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]
