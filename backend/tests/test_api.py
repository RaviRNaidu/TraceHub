"""Deterministic API tests using mocked retriever, reranker, LLM, job store, and trace store."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from app.api.ask import AskDependencies, get_ask_deps_factory
from app.api.ingest import get_job_runner, get_job_store
from app.api.traces import get_trace_store_factory
from app.config import get_settings
from app.llm.client import LLMDoneEvent, LLMError, LLMEvent, LLMTokenEvent
from app.main import create_app
from app.schemas import (
    CandidateChunk,
    ChunkStrategy,
    JobStatusResponse,
    RetrievalStrategy,
    SearchFilters,
    TraceDetail,
    TraceSummary,
)


def _candidate(
    cid: str,
    content: str,
    *,
    cosine_sim: float = 0.85,
    rrf_score: float = 0.032,
    rerank_score: float | None = None,
) -> CandidateChunk:
    return CandidateChunk(
        id=cid,
        repo="httpx",
        rel_path="httpx/_exceptions.py",
        source_type="code",
        title="Exceptions",
        symbol_name="ReadTimeout",
        start_line=10,
        end_line=20,
        vector_rank=1,
        lexical_rank=1,
        cosine_sim=cosine_sim,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
        content=content,
    )


class FakeRetriever:
    def __init__(self, vec_rows: list[CandidateChunk], hybrid_rows: list[CandidateChunk]) -> None:
        self._vec_rows = vec_rows
        self._hybrid_rows = hybrid_rows

    async def search_vector(
        self,
        embedding: list[float],
        *,
        chunk_strategy: ChunkStrategy,
        filters: SearchFilters,
        top_n: int,
    ) -> list[CandidateChunk]:
        return self._vec_rows[:top_n]

    async def search_hybrid(
        self,
        query: str,
        embedding: list[float],
        *,
        chunk_strategy: ChunkStrategy,
        filters: SearchFilters,
        top_n: int,
    ) -> list[CandidateChunk]:
        return self._hybrid_rows[:top_n]


class FakeReranker:
    model_name = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def __init__(self, score: float = 2.5) -> None:
        self._score = score

    @property
    def loaded(self) -> bool:
        return True

    async def rerank(
        self,
        query: str,
        candidates: list[CandidateChunk],
        top_k: int,
    ) -> list[CandidateChunk]:
        reversed_rows = list(reversed(candidates))
        scored = [
            c.model_copy(update={"rerank_score": self._score - idx * 0.1})
            for idx, c in enumerate(reversed_rows)
        ]
        return scored[:top_k]


class FakeLLMClient:
    model = "openai/gpt-oss-120b"

    def __init__(
        self,
        *,
        deltas: list[str] | None = None,
        error: LLMError | None = None,
    ) -> None:
        self.calls = 0
        self._deltas = deltas or ["httpx raises ", "ReadTimeout [S1]."]
        self._error = error

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        bypass_cache: bool = False,
        prompt_version: str = "v1",
    ) -> AsyncIterator[LLMEvent]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        for delta in self._deltas:
            yield LLMTokenEvent(delta=delta)
        yield LLMDoneEvent(
            text="".join(self._deltas),
            cache_hit=False,
            model_name=self.model,
            prompt_tokens=120,
            completion_tokens=18,
        )


class InMemoryTraceStore:
    def __init__(self) -> None:
        self.traces: dict[str, TraceDetail] = {}

    async def save_trace(self, **kwargs: Any) -> str:
        trace_id = str(uuid.uuid4())
        self.traces[trace_id] = TraceDetail(
            id=trace_id,
            created_at=datetime.now(UTC),
            **kwargs,
        )
        return trace_id

    async def list_traces(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        abstained: bool | None = None,
        injection_flagged: bool | None = None,
    ) -> tuple[list[TraceSummary], int]:
        rows = list(self.traces.values())
        if abstained is not None:
            rows = [r for r in rows if r.abstained == abstained]
        if injection_flagged is not None:
            rows = [r for r in rows if r.injection_flagged == injection_flagged]
        total = len(rows)
        page = rows[offset : offset + limit]
        summaries = [
            TraceSummary(**r.model_dump(include=set(TraceSummary.model_fields)))
            for r in page
        ]
        return summaries, total

    async def get_trace(self, trace_id: str) -> TraceDetail | None:
        return self.traces.get(trace_id)


class InMemoryJobStore:
    def __init__(self) -> None:
        self.jobs: dict[str, JobStatusResponse] = {}

    async def create_job(self, source_label: str, strategy: ChunkStrategy) -> str:
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = JobStatusResponse(
            id=job_id,
            source_label=source_label,
            strategy=strategy,
            status="queued",
            files_scanned=0,
            files_skipped=0,
            chunks_written=0,
            started_at=datetime.now(UTC),
        )
        return job_id

    async def get_job(self, job_id: str) -> JobStatusResponse | None:
        return self.jobs.get(job_id)


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_raw = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        events.append((event_name, json.loads(data_raw)))
    return events


def _make_test_app(
    *,
    vec_rows: list[CandidateChunk] | None = None,
    hybrid_rows: list[CandidateChunk] | None = None,
    reranker_score: float = 2.5,
    llm_client: FakeLLMClient | None = None,
    trace_store: InMemoryTraceStore | None = None,
) -> tuple[FastAPI, dict[str, Any]]:
    app = create_app()
    c1 = _candidate("c1", "class ReadTimeout(TimeoutException): pass")
    c2 = _candidate("c2", "class ConnectTimeout(TimeoutException): pass", cosine_sim=0.7)
    retriever = FakeRetriever(vec_rows or [c1, c2], hybrid_rows or [c1, c2])
    llm = llm_client or FakeLLMClient()
    traces = trace_store or InMemoryTraceStore()
    reranker = FakeReranker(score=reranker_score)
    embed_calls = {"count": 0}

    async def fake_embed_query(query: str) -> list[float]:
        embed_calls["count"] += 1
        return [0.01] * 768

    @asynccontextmanager
    async def deps_ctx(request: Any, settings: Any) -> AsyncIterator[AskDependencies]:
        yield AskDependencies(
            retriever=retriever,
            embed_query=fake_embed_query,
            llm_client=llm,
            trace_store=traces,
            reranker=reranker,
        )

    @asynccontextmanager
    async def trace_ctx() -> AsyncIterator[InMemoryTraceStore]:
        yield traces

    app.dependency_overrides[get_ask_deps_factory] = lambda: deps_ctx
    app.dependency_overrides[get_trace_store_factory] = lambda: trace_ctx
    return app, {"llm": llm, "traces": traces, "embed_calls": embed_calls}


async def test_health_endpoint_without_db_returns_degraded_contract() -> None:
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.get("/api/health")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded"
    assert data["database"]["connected"] is False
    assert data["embeddings"]["provider"] == "gemini"
    assert data["embeddings"]["dim"] == 768
    assert "api_key_configured" in data["embeddings"]
    assert "model" in data["llm"]


async def test_compare_returns_three_strategies_with_single_embedding_call() -> None:
    app, ctx = _make_test_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post(
            "/api/compare",
            json={"query": "ReadTimeout exception", "top_k": 5, "chunk_strategy": "structured"},
        )

    assert resp.status_code == 200
    payload = resp.json()
    assert ctx["embed_calls"]["count"] == 1
    assert ctx["llm"].calls == 0
    assert set(payload["results"].keys()) == {"vector", "hybrid", "hybrid_rerank"}
    assert payload["results"]["hybrid"]["candidates"][0]["citation_label"] == "S1"
    # FakeReranker reverses candidate order so c2 moves to #1 under hybrid_rerank.
    assert payload["results"]["hybrid_rerank"]["candidates"][0]["id"] == "c2"
    assert payload["results"]["hybrid_rerank"]["candidates"][0]["rerank_score"] is not None


async def test_ask_sse_stream_verifies_citations_and_persists_trace() -> None:
    app, ctx = _make_test_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post(
            "/api/ask",
            json={"query": "What timeout exception does httpx raise?"},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert "token" in names
    assert names[-1] == "done"

    done_payload = events[-1][1]
    assert done_payload["abstained"] is False
    assert done_payload["citation_valid_rate"] == pytest.approx(1.0)
    assert done_payload["invalid_citations"] == []
    assert done_payload["trace_id"] in ctx["traces"].traces
    assert ctx["llm"].calls == 1


async def test_ask_abstains_without_calling_llm() -> None:
    app, ctx = _make_test_app(reranker_score=-2.0)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post(
            "/api/ask",
            json={"query": "Completely unrelated cooking recipe"},
        )

    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    names = [name for name, _ in events]
    assert names == ["sources", "done"]
    assert ctx["llm"].calls == 0

    done_payload = events[-1][1]
    assert done_payload["abstained"] is True
    assert done_payload["citation_valid_rate"] is None
    assert "Insufficient evidence" in done_payload["answer_text"]


async def test_ask_emits_rate_limited_error_event() -> None:
    rate_limit_llm = FakeLLMClient(
        error=LLMError(
            "Upstream LLM returned HTTP 429.",
            code="rate_limited",
            status_code=429,
            retry_after_seconds=12.0,
        )
    )
    app, _ = _make_test_app(llm_client=rate_limit_llm)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post("/api/ask", json={"query": "Explain retries"})

    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["code"] == "rate_limited"
    assert events[-1][1]["retry_after_seconds"] == 12.0


async def test_ask_rejects_punctuation_only_query() -> None:
    app, _ = _make_test_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post("/api/ask", json={"query": "??? --- !!"})
    assert resp.status_code == 422


async def test_traces_list_pagination_filter_and_detail() -> None:
    traces = InMemoryTraceStore()
    strategy: RetrievalStrategy = "hybrid_rerank"
    t1 = await traces.save_trace(
        query_text="q1",
        strategy=strategy,
        chunk_strategy="structured",
        filters={},
        retrieval_ms=10.0,
        rerank_ms=5.0,
        generation_ms=100.0,
        total_ms=115.0,
        abstained=False,
        cache_hit=False,
        injection_flagged=False,
        citation_valid_rate=1.0,
        invalid_citations=[],
        prompt_tokens=100,
        completion_tokens=20,
        model_name="openai/gpt-oss-120b",
        candidates=[],
        answer_text="Answer [S1].",
    )
    await traces.save_trace(
        query_text="q2",
        strategy=strategy,
        chunk_strategy="structured",
        filters={},
        retrieval_ms=8.0,
        rerank_ms=4.0,
        generation_ms=0.0,
        total_ms=12.0,
        abstained=True,
        cache_hit=False,
        injection_flagged=False,
        citation_valid_rate=None,
        invalid_citations=[],
        prompt_tokens=None,
        completion_tokens=None,
        model_name=None,
        candidates=[],
        answer_text="Insufficient evidence.",
    )

    app, _ = _make_test_app(trace_store=traces)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        all_resp = await client.get("/api/traces?limit=1&offset=0")
        assert all_resp.status_code == 200
        assert all_resp.json()["total"] == 2
        assert len(all_resp.json()["items"]) == 1

        abs_resp = await client.get("/api/traces?abstained=true")
        assert abs_resp.status_code == 200
        assert abs_resp.json()["total"] == 1
        assert abs_resp.json()["items"][0]["query_text"] == "q2"

        detail_resp = await client.get(f"/api/traces/{t1}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["answer_text"] == "Answer [S1]."

        missing_resp = await client.get("/api/traces/00000000-0000-0000-0000-000000000000")
        assert missing_resp.status_code == 404


async def test_ingest_security_and_job_status() -> None:
    app = create_app()
    job_store = InMemoryJobStore()
    scheduled: list[tuple[str, str, str, str]] = []

    async def fake_runner(
        source: str,
        repo_name: str,
        strategy: str,
        job_id: str,
        settings: Any,
    ) -> None:
        scheduled.append((source, repo_name, strategy, job_id))

    app.dependency_overrides[get_job_store] = lambda: job_store
    app.dependency_overrides[get_job_runner] = lambda: fake_runner
    settings = get_settings()
    allowed_root = settings.ingest_allowed_roots_list[0]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        # Reject path traversal
        bad_path = await client.post(
            "/api/ingest",
            json={
                "path_or_url": "../outside/secret",
                "repo_name": "evil",
                "strategy": "structured",
            },
        )
        assert bad_path.status_code == 400

        # Reject non-HTTPS Git URL
        bad_url = await client.post(
            "/api/ingest",
            json={
                "path_or_url": "http://github.com/encode/httpx.git",
                "repo_name": "httpx",
                "strategy": "structured",
            },
        )
        assert bad_url.status_code == 400

        # Accept allowlisted local path
        ok_resp = await client.post(
            "/api/ingest",
            json={"path_or_url": allowed_root, "repo_name": "local-test", "strategy": "structured"},
        )
        assert ok_resp.status_code == 202
        job_id = ok_resp.json()["job_id"]
        assert ok_resp.json()["status"] == "queued"

        job_resp = await client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        assert job_resp.json()["id"] == job_id

    assert len(scheduled) == 1


async def test_upload_and_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.ingest.loader import MAX_SINGLE_FILE_BYTES, load_directory_documents

    monkeypatch.setattr("app.ingest.uploads.PROJECT_ROOT", tmp_path)
    app = create_app()
    jobs = InMemoryJobStore()
    runner = AsyncMock()
    app.dependency_overrides[get_job_store] = lambda: jobs
    app.dependency_overrides[get_job_runner] = lambda: runner
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        fields = {"repo_name": "Demo", "strategy": "fixed", "source_type": "postmortem"}
        content = b"a" * MAX_SINGLE_FILE_BYTES
        response = await client.post("/api/ingest/upload", data=fields,
                                     files={"file": ("../folder/report.md", content)})
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        assert (await client.get(f"/api/jobs/{job_id}")).json()["status"] == "queued"
        dest = tmp_path / "corpus" / "uploads" / "demo" / "report.md"
        runner.assert_awaited_once_with(dest.as_posix(), "demo", "fixed", job_id,
                                        get_settings(), "postmortem")
        assert dest.read_bytes() == content
        assert load_directory_documents(dest, "demo")[0].rel_path == "report.md"

        for filename, payload, repo, expected in [
            ("a.exe", b"text", "demo", 400),
            ("a.md", content + b"a", "demo", 413),
            ("a.md", b"text", "../escape", 400),
            ("a.md", b"text", "httpx", 400),
            ("report.md", b"different text", "demo", 409),
        ]:
            result = await client.post("/api/ingest/upload", data={"repo_name": repo},
                                       files={"file": (filename, payload)})
            assert result.status_code == expected
        assert len(jobs.jobs) == 1
        assert dest.read_bytes() == content


def test_relative_ingest_paths_from_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.ingest.loader import prepare_source_path

    backend = tmp_path / "backend"
    backend.mkdir()
    monkeypatch.chdir(backend)
    monkeypatch.setattr("app.ingest.loader.PROJECT_ROOT", tmp_path)
    with prepare_source_path("corpus/demo", ["corpus"]) as (path, _):
        assert path == tmp_path / "corpus" / "demo"
