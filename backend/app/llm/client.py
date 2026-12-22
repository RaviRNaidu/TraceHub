"""OpenAI-compatible async SSE LLM client with Postgres llm_cache and HTTP 429 backoff."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx

if TYPE_CHECKING:
    from psycopg import AsyncConnection

BANNED_MODELS = frozenset({"llama-3.3-70b-versatile", "llama-3.1-8b-instant"})
_PLACEHOLDER_PREFIXES = ("your_", "changeme", "<")


class LLMError(RuntimeError):
    """Structured error raised on upstream LLM failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_error",
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class LLMConfigError(LLMError):
    """Raised when an uncached generation is requested without a valid LLM_API_KEY."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="llm_not_configured")


@dataclass(frozen=True)
class CachedLLMResponse:
    response_text: str
    model_name: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class LLMTokenEvent:
    delta: str


@dataclass(frozen=True)
class LLMDoneEvent:
    text: str
    cache_hit: bool
    model_name: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


LLMEvent = LLMTokenEvent | LLMDoneEvent


def make_llm_cache_key(
    model_name: str,
    prompt_version: str,
    messages: list[dict[str, str]],
) -> str:
    """Build deterministic cache key: sha256(model_name:prompt_version:messages_json)."""
    messages_json = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    payload = f"{model_name}:{prompt_version}:{messages_json}"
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
        return max(0.0, float(header_value.strip()))
    except ValueError:
        return None


class LLMCache(Protocol):
    async def get(self, cache_key: str) -> CachedLLMResponse | None: ...

    async def put(
        self,
        cache_key: str,
        model_name: str,
        response_text: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None: ...


class PostgresLLMCache:
    """PostgreSQL-backed response cache reading/writing the llm_cache table."""

    def __init__(self, conn: AsyncConnection[Any]) -> None:
        self._conn = conn

    async def get(self, cache_key: str) -> CachedLLMResponse | None:
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                SELECT response_text, model_name, prompt_tokens, completion_tokens
                FROM llm_cache
                WHERE cache_key = %s;
                """,
                (cache_key,),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return CachedLLMResponse(
            response_text=str(row[0]),
            model_name=str(row[1]),
            prompt_tokens=int(row[2]) if row[2] is not None else None,
            completion_tokens=int(row[3]) if row[3] is not None else None,
        )

    async def put(
        self,
        cache_key: str,
        model_name: str,
        response_text: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None:
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO llm_cache (
                    cache_key, model_name, response_text, prompt_tokens, completion_tokens
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (cache_key) DO UPDATE SET
                    model_name = EXCLUDED.model_name,
                    response_text = EXCLUDED.response_text,
                    prompt_tokens = EXCLUDED.prompt_tokens,
                    completion_tokens = EXCLUDED.completion_tokens,
                    created_at = now();
                """,
                (cache_key, model_name, response_text, prompt_tokens, completion_tokens),
            )


class LLMClientProtocol(Protocol):
    model: str

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        bypass_cache: bool = False,
        prompt_version: str = "v1",
    ) -> AsyncIterator[LLMEvent]: ...


class OpenAICompatLLMClient:
    """Async streaming client for Groq / Google AI Studio OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 45.0,
        max_tokens: int = 800,
        cache_enabled: bool = True,
        cache: LLMCache | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
    ) -> None:
        if model.strip() in BANNED_MODELS:
            raise ValueError(
                f"Model {model!r} is deprecated and banned. Use 'openai/gpt-oss-120b', "
                "'openai/gpt-oss-20b', or 'gemini-3.5-flash-lite'."
            )

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.cache_enabled = cache_enabled
        self.cache = cache
        self._external_client = http_client
        self._sleep = sleep_fn
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds

    @property
    def endpoint_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        bypass_cache: bool = False,
        prompt_version: str = "v1",
    ) -> AsyncIterator[LLMEvent]:
        cache_key = make_llm_cache_key(self.model, prompt_version, messages)

        if self.cache_enabled and not bypass_cache and self.cache is not None:
            hit = await self.cache.get(cache_key)
            if hit is not None:
                if hit.response_text:
                    yield LLMTokenEvent(delta=hit.response_text)
                yield LLMDoneEvent(
                    text=hit.response_text,
                    cache_hit=True,
                    model_name=hit.model_name,
                    prompt_tokens=hit.prompt_tokens,
                    completion_tokens=hit.completion_tokens,
                )
                return

        if not _is_valid_api_key(self.api_key):
            raise LLMConfigError("LLM_API_KEY is not configured; cannot call upstream LLM.")

        headers = {
            "Authorization": f"Bearer {self.api_key.strip()}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.1,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        async def _stream_with_client(client: httpx.AsyncClient) -> AsyncIterator[LLMEvent]:
            last_error: LLMError | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    async with client.stream(
                        "POST",
                        self.endpoint_url,
                        headers=headers,
                        json=payload,
                    ) as response:
                        if response.status_code == 429:
                            retry_after = _parse_retry_after(response.headers.get("retry-after"))
                            delay = (
                                retry_after
                                if retry_after is not None
                                else self.base_backoff_seconds * (2**attempt)
                            )
                            last_error = LLMError(
                                "Upstream LLM returned HTTP 429 (rate limited).",
                                code="rate_limited",
                                status_code=429,
                                retry_after_seconds=retry_after,
                            )
                            if attempt < self.max_retries:
                                await self._sleep(delay)
                                continue
                            raise last_error

                        if response.status_code >= 500:
                            last_error = LLMError(
                                f"Upstream LLM returned HTTP {response.status_code}.",
                                code="upstream_error",
                                status_code=response.status_code,
                            )
                            if attempt < self.max_retries:
                                await self._sleep(self.base_backoff_seconds * (2**attempt))
                                continue
                            raise last_error

                        if response.status_code >= 400:
                            body_bytes = await response.aread()
                            detail = body_bytes.decode("utf-8", errors="replace")[:300]
                            raise LLMError(
                                f"Upstream LLM returned HTTP {response.status_code}: {detail}",
                                code="upstream_error",
                                status_code=response.status_code,
                            )

                        parts: list[str] = []
                        prompt_tokens: int | None = None
                        completion_tokens: int | None = None

                        async for line in response.aiter_lines():
                            stripped = line.strip()
                            if not stripped or stripped.startswith(":"):
                                continue
                            if not stripped.startswith("data:"):
                                continue
                            data_str = stripped[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            usage = chunk.get("usage")
                            if isinstance(usage, dict):
                                if usage.get("prompt_tokens") is not None:
                                    prompt_tokens = int(usage["prompt_tokens"])
                                if usage.get("completion_tokens") is not None:
                                    completion_tokens = int(usage["completion_tokens"])

                            choices = chunk.get("choices")
                            if not isinstance(choices, list) or not choices:
                                continue
                            delta_obj = choices[0].get("delta")
                            if isinstance(delta_obj, dict):
                                content = delta_obj.get("content")
                                if isinstance(content, str) and content:
                                    parts.append(content)
                                    yield LLMTokenEvent(delta=content)

                        full_text = "".join(parts)
                        if self.cache_enabled and self.cache is not None and full_text:
                            await self.cache.put(
                                cache_key,
                                self.model,
                                full_text,
                                prompt_tokens,
                                completion_tokens,
                            )

                        yield LLMDoneEvent(
                            text=full_text,
                            cache_hit=False,
                            model_name=self.model,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )
                        return
                except httpx.TimeoutException as exc:
                    last_error = LLMError(
                        f"Upstream LLM request timed out: {exc}",
                        code="timeout",
                    )
                    if attempt < self.max_retries:
                        await self._sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    raise last_error from exc
                except httpx.HTTPError as exc:
                    last_error = LLMError(
                        f"Upstream LLM connection failed: {exc}",
                        code="upstream_error",
                    )
                    if attempt < self.max_retries:
                        await self._sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    raise last_error from exc

            assert last_error is not None
            raise last_error

        if self._external_client is not None:
            async for event in _stream_with_client(self._external_client):
                yield event
        else:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async for event in _stream_with_client(client):
                    yield event
