"""Deterministic unit tests for GeminiEmbeddingClient (mocked HTTP & in-memory cache)."""

from __future__ import annotations

import json

import httpx
import pytest

from app.ingest.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    GeminiEmbeddingClient,
    TaskType,
    make_embedding_cache_key,
)


class InMemoryEmbeddingCache:
    def __init__(self) -> None:
        self.store: dict[str, list[float]] = {}
        self.get_calls = 0
        self.put_calls = 0

    async def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        self.get_calls += 1
        return {k: self.store[k] for k in keys if k in self.store}

    async def put_many(
        self,
        entries: list[tuple[str, str, int, TaskType, list[float]]],
    ) -> None:
        self.put_calls += 1
        for cache_key, _, _, _, embedding in entries:
            self.store[cache_key] = embedding


async def test_cache_only_serves_hits_and_blocks_misses_without_http() -> None:
    def forbidden_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("Cache-only mode must never send an embedding HTTP request")

    cache = InMemoryEmbeddingCache()
    key = make_embedding_cache_key("gemini-embedding-001", 768, "RETRIEVAL_QUERY", "cached")
    cache.store[key] = [0.1] * 768
    async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden_request)) as http:
        client = GeminiEmbeddingClient(
            api_key="test-key", cache=cache, cache_only=True, http_client=http
        )
        assert await client.embed_query("cached") == cache.store[key]
        with pytest.raises(EmbeddingConfigError, match="external embeddings are disabled"):
            await client.embed_query("uncached")
    assert cache.put_calls == 0


def _fake_vector(seed: float, dim: int = 768) -> list[float]:
    return [seed] + [0.0] * (dim - 1)


async def test_request_payload_768d_task_type_and_header_key() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        vectors = [{"values": _fake_vector(float(i + 1))} for i in range(len(body["requests"]))]
        return httpx.Response(200, json={"embeddings": vectors})

    cache = InMemoryEmbeddingCache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            api_key="test-key-123",
            model="gemini-embedding-001",
            output_dim=768,
            batch_size=32,
            cache=cache,
            http_client=http_client,
        )
        doc_vecs = await client.embed_texts(["alpha", "beta"], task_type="RETRIEVAL_DOCUMENT")
        query_vec = await client.embed_query("alpha")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 768
    assert len(query_vec) == 768
    assert len(captured_requests) == 2

    # Key must travel in header, never query string.
    doc_req = captured_requests[0]
    assert "test-key-123" not in str(doc_req.url)
    assert doc_req.headers["x-goog-api-key"] == "test-key-123"
    assert str(doc_req.url).endswith("/models/gemini-embedding-001:batchEmbedContents")

    doc_payload = json.loads(doc_req.content.decode("utf-8"))
    assert len(doc_payload["requests"]) == 2
    assert doc_payload["requests"][0]["outputDimensionality"] == 768
    assert doc_payload["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert doc_payload["requests"][0]["model"] == "models/gemini-embedding-001"

    query_payload = json.loads(captured_requests[1].content.decode("utf-8"))
    assert query_payload["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert query_payload["requests"][0]["outputDimensionality"] == 768


async def test_cache_key_format_and_cache_hit_skips_http() -> None:
    expected_key = make_embedding_cache_key(
        "gemini-embedding-001", 768, "RETRIEVAL_DOCUMENT", "hello world"
    )
    assert len(expected_key) == 64

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        vectors = [{"values": _fake_vector(float(i + 1))} for i in range(len(body["requests"]))]
        return httpx.Response(200, json={"embeddings": vectors})

    cache = InMemoryEmbeddingCache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            api_key="test-key",
            cache=cache,
            http_client=http_client,
        )
        first = await client.embed_texts(["hello world", "second chunk"])
        assert calls == 1
        assert expected_key in cache.store

        # Second call with same texts should hit cache completely (even without API key!).
        keyless_client = GeminiEmbeddingClient(
            api_key="",
            cache=cache,
            http_client=http_client,
        )
        second = await keyless_client.embed_texts(["hello world", "second chunk"])
        assert calls == 1
        assert second == first


async def test_batching_and_in_call_deduplication_preserve_order() -> None:
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        texts = [item["content"]["parts"][0]["text"] for item in body["requests"]]
        batch_sizes.append(len(texts))
        vectors = [{"values": _fake_vector(float(ord(t[0])))} for t in texts]
        return httpx.Response(200, json={"embeddings": vectors})

    cache = InMemoryEmbeddingCache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            api_key="test-key",
            batch_size=2,
            cache=cache,
            http_client=http_client,
        )
        # 5 unique texts + 2 duplicates -> 3 batches (2, 2, 1)
        inputs = ["a", "b", "a", "c", "d", "e", "c"]
        vectors = await client.embed_texts(inputs)

    assert batch_sizes == [2, 2, 1]
    assert [v[0] for v in vectors] == [float(ord(ch)) for ch in inputs]


async def test_http_429_retries_with_retry_after_and_exponential_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "2.5"})
        if attempts == 2:
            return httpx.Response(429)
        return httpx.Response(200, json={"embeddings": [{"values": _fake_vector(7.0)}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            api_key="test-key",
            http_client=http_client,
            sleep_fn=fake_sleep,
            max_retries=3,
            base_backoff_seconds=1.0,
        )
        vectors = await client.embed_texts(["retry me"])

    assert attempts == 3
    assert sleeps == [2.5, 2.0]  # retry-after honored first, then base * 2**1
    assert vectors[0][0] == 7.0


async def test_http_429_exhausted_raises_embedding_error() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "4"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GeminiEmbeddingClient(
            api_key="test-key",
            http_client=http_client,
            sleep_fn=fake_sleep,
            max_retries=2,
        )
        with pytest.raises(EmbeddingError) as exc_info:
            await client.embed_texts(["always limited"])

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 4.0
    assert sleeps == [4.0, 4.0]


async def test_missing_key_and_dimension_mismatch_errors() -> None:
    no_key_client = GeminiEmbeddingClient(api_key="your_google_ai_studio_api_key_here")
    with pytest.raises(EmbeddingConfigError):
        await no_key_client.embed_texts(["needs key"])

    def bad_dim_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_dim_handler)) as http_client:
        client = GeminiEmbeddingClient(
            api_key="test-key",
            output_dim=768,
            http_client=http_client,
        )
        with pytest.raises(EmbeddingError, match="dim 768"):
            await client.embed_texts(["bad dim"])
