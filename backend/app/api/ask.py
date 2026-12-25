"""REST and SSE endpoints for POST /api/compare and POST /api/ask."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.db import get_pool
from app.ingest.embeddings import GeminiEmbeddingClient, PostgresEmbeddingCache
from app.llm.client import (
    LLMClientProtocol,
    LLMDoneEvent,
    LLMError,
    LLMTokenEvent,
    OpenAICompatLLMClient,
    PostgresLLMCache,
)
from app.schemas import (
    AskRequest,
    CompareRequest,
    CompareResponse,
    CompareStrategyResult,
)
from app.search.guard import (
    ABSTENTION_MESSAGE,
    PROMPT_VERSION,
    build_messages,
    redact_secrets,
    should_abstain,
    tag_injection_candidates,
)
from app.search.reranker import Reranker
from app.search.retriever import (
    RRF_CANDIDATE_LIMIT,
    PostgresRetriever,
    Retriever,
    assign_citation_labels,
)
from app.trace.store import (
    PostgresTraceStore,
    TraceStore,
    normalize_citation_labels,
    verify_citations,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])


@dataclass
class AskDependencies:
    retriever: Retriever
    embed_query: Callable[[str], Any]
    llm_client: LLMClientProtocol
    trace_store: TraceStore
    reranker: Reranker | None
    commit: Callable[[], Any] | None = None


@asynccontextmanager
async def _default_deps_context(
    request: Request,
    settings: Settings,
) -> AsyncIterator[AskDependencies]:
    pool = get_pool()
    async with pool.connection() as conn:
        embed_cache = PostgresEmbeddingCache(conn)
        embed_client = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key,
            model=settings.embed_model,
            output_dim=settings.embed_dim,
            batch_size=settings.embed_batch_size,
            cache=embed_cache,
            cache_only=settings.embedding_cache_only,
        )
        llm_cache = PostgresLLMCache(conn)
        llm_client = OpenAICompatLLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
            cache_enabled=settings.llm_cache_enabled,
            cache=llm_cache,
        )
        reranker = getattr(request.app.state, "reranker", None)
        yield AskDependencies(
            retriever=PostgresRetriever(conn),
            embed_query=embed_client.embed_query,
            llm_client=llm_client,
            trace_store=PostgresTraceStore(conn),
            reranker=reranker if (reranker is not None and reranker.loaded) else None,
            commit=conn.commit,
        )


def get_ask_deps_factory() -> Callable[[Request, Settings], Any]:
    """Overridable dependency factory for unit tests."""
    return _default_deps_context


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@router.post("/compare", response_model=CompareResponse)
async def compare_strategies(
    body: CompareRequest,
    request: Request,
    deps_factory: Callable[[Request, Settings], Any] = Depends(get_ask_deps_factory),
) -> CompareResponse:
    """Compare vector, hybrid RRF, and hybrid+rerank using a single query embedding."""
    settings = get_settings()
    async with deps_factory(request, settings) as deps:
        t_embed_start = time.perf_counter()
        embedding = await deps.embed_query(body.query)
        embed_ms = (time.perf_counter() - t_embed_start) * 1000.0
        if deps.commit is not None:
            await deps.commit()

        # Vector-only baseline
        t_vec_start = time.perf_counter()
        vec_candidates = await deps.retriever.search_vector(
            embedding,
            chunk_strategy=body.chunk_strategy,
            filters=body.filters,
            top_n=body.top_k,
        )
        vec_ms = (time.perf_counter() - t_vec_start) * 1000.0
        vec_tagged, _ = tag_injection_candidates(vec_candidates)
        vec_labeled = assign_citation_labels(vec_tagged)

        # Hybrid RRF (fetch top 20 pool so reranker can re-score without a second SQL query)
        pool_limit = max(body.top_k, RRF_CANDIDATE_LIMIT)
        t_hyb_start = time.perf_counter()
        hybrid_pool = await deps.retriever.search_hybrid(
            body.query,
            embedding,
            chunk_strategy=body.chunk_strategy,
            filters=body.filters,
            top_n=pool_limit,
        )
        hybrid_ms = (time.perf_counter() - t_hyb_start) * 1000.0
        hybrid_top_tagged, _ = tag_injection_candidates(hybrid_pool[: body.top_k])
        hybrid_labeled = assign_citation_labels(hybrid_top_tagged)

        # Hybrid + Cross-Encoder Rerank
        rerank_ms = 0.0
        if deps.reranker is not None and deps.reranker.loaded:
            t_rerank_start = time.perf_counter()
            reranked = await deps.reranker.rerank(body.query, hybrid_pool, top_k=body.top_k)
            rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
            reranked_tagged, _ = tag_injection_candidates(reranked)
            reranked_labeled = assign_citation_labels(reranked_tagged)
        else:
            reranked_labeled = hybrid_labeled

        return CompareResponse(
            query=body.query,
            chunk_strategy=body.chunk_strategy,
            embed_ms=round(embed_ms, 2),
            results={
                "vector": CompareStrategyResult(
                    latency_ms=round(vec_ms, 2),
                    rerank_ms=0.0,
                    candidates=vec_labeled,
                ),
                "hybrid": CompareStrategyResult(
                    latency_ms=round(hybrid_ms, 2),
                    rerank_ms=0.0,
                    candidates=hybrid_labeled,
                ),
                "hybrid_rerank": CompareStrategyResult(
                    latency_ms=round(hybrid_ms, 2),
                    rerank_ms=round(rerank_ms, 2),
                    candidates=reranked_labeled,
                ),
            },
        )


@router.post("/ask")
async def ask_question(
    body: AskRequest,
    request: Request,
    deps_factory: Callable[[Request, Settings], Any] = Depends(get_ask_deps_factory),
) -> StreamingResponse:
    """Stream cited answers over SSE with abstention gating, guardrails, and trace logging."""
    settings = get_settings()

    async def event_stream() -> AsyncIterator[str]:
        t_total_start = time.perf_counter()
        async with deps_factory(request, settings) as deps:
            t_retrieval_start = time.perf_counter()
            try:
                embedding = await deps.embed_query(body.query)
                if deps.commit is not None:
                    await deps.commit()
            except Exception as exc:
                logger.exception("Query embedding failed")
                yield _format_sse(
                    "error",
                    {
                        "code": "embedding_error",
                        "message": str(exc),
                        "retry_after_seconds": getattr(exc, "retry_after", None),
                    },
                )
                return

            rerank_ms = 0.0
            if body.strategy == "vector":
                candidates = await deps.retriever.search_vector(
                    embedding,
                    chunk_strategy=body.chunk_strategy,
                    filters=body.filters,
                    top_n=body.top_k,
                )
                retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000.0
            elif body.strategy == "hybrid":
                candidates = await deps.retriever.search_hybrid(
                    body.query,
                    embedding,
                    chunk_strategy=body.chunk_strategy,
                    filters=body.filters,
                    top_n=body.top_k,
                )
                retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000.0
            else:
                pool_limit = max(body.top_k, RRF_CANDIDATE_LIMIT)
                pool_candidates = await deps.retriever.search_hybrid(
                    body.query,
                    embedding,
                    chunk_strategy=body.chunk_strategy,
                    filters=body.filters,
                    top_n=pool_limit,
                )
                retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000.0
                if deps.reranker is not None and deps.reranker.loaded:
                    t_rerank_start = time.perf_counter()
                    candidates = await deps.reranker.rerank(
                        body.query,
                        pool_candidates,
                        top_k=body.top_k,
                    )
                    rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
                else:
                    candidates = pool_candidates[: body.top_k]

            tagged, injection_flagged = tag_injection_candidates(candidates)
            labeled = assign_citation_labels(tagged)
            serialized_candidates = [c.model_dump() for c in labeled]

            yield _format_sse(
                "sources",
                {
                    "candidates": serialized_candidates,
                    "retrieval_ms": round(retrieval_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                },
            )

            # Calibrated abstention gate — skips LLM completely when evidence is insufficient.
            abstained = should_abstain(
                labeled,
                body.strategy,
                rerank_threshold=settings.rerank_abstention_threshold,
                vector_threshold=settings.vector_abstention_threshold,
            )
            if abstained:
                total_ms = (time.perf_counter() - t_total_start) * 1000.0
                trace_id = await deps.trace_store.save_trace(
                    query_text=body.query,
                    strategy=body.strategy,
                    chunk_strategy=body.chunk_strategy,
                    filters=body.filters.model_dump(),
                    retrieval_ms=round(retrieval_ms, 2),
                    rerank_ms=round(rerank_ms, 2),
                    generation_ms=0.0,
                    total_ms=round(total_ms, 2),
                    abstained=True,
                    cache_hit=False,
                    injection_flagged=injection_flagged,
                    citation_valid_rate=None,
                    invalid_citations=[],
                    prompt_tokens=None,
                    completion_tokens=None,
                    model_name=None,
                    candidates=serialized_candidates,
                    answer_text=ABSTENTION_MESSAGE,
                )
                yield _format_sse(
                    "done",
                    {
                        "trace_id": trace_id,
                        "abstained": True,
                        "cache_hit": False,
                        "injection_flagged": injection_flagged,
                        "citation_valid_rate": None,
                        "invalid_citations": [],
                        "model_name": None,
                        "retrieval_ms": round(retrieval_ms, 2),
                        "rerank_ms": round(rerank_ms, 2),
                        "generation_ms": 0.0,
                        "total_ms": round(total_ms, 2),
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "answer_text": ABSTENTION_MESSAGE,
                    },
                )
                return

            messages = build_messages(body.query, labeled)
            t_gen_start = time.perf_counter()
            done_event: LLMDoneEvent | None = None
            streamed_parts: list[str] = []

            try:
                async for event in deps.llm_client.stream_chat(
                    messages,
                    bypass_cache=body.bypass_cache,
                    prompt_version=PROMPT_VERSION,
                ):
                    if isinstance(event, LLMTokenEvent):
                        streamed_parts.append(event.delta)
                        yield _format_sse("token", {"delta": event.delta})
                    elif isinstance(event, LLMDoneEvent):
                        done_event = event
                if deps.commit is not None:
                    await deps.commit()
            except LLMError as exc:
                logger.warning("LLM stream failed (%s): %s", exc.code, exc)
                yield _format_sse(
                    "error",
                    {
                        "code": exc.code,
                        "message": str(exc),
                        "retry_after_seconds": exc.retry_after_seconds,
                    },
                )
                return

            generation_ms = (time.perf_counter() - t_gen_start) * 1000.0
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            raw_answer = done_event.text if done_event is not None else "".join(streamed_parts)
            answer_text = redact_secrets(
                raw_answer,
                [settings.gemini_api_key, settings.llm_api_key],
            )
            answer_text = normalize_citation_labels(answer_text)
            citation_valid_rate, invalid_citations = verify_citations(
                answer_text,
                len(labeled),
                abstained=False,
            )

            model_name = done_event.model_name if done_event is not None else deps.llm_client.model
            cache_hit = done_event.cache_hit if done_event is not None else False
            prompt_tokens = done_event.prompt_tokens if done_event is not None else None
            completion_tokens = done_event.completion_tokens if done_event is not None else None

            trace_id = await deps.trace_store.save_trace(
                query_text=body.query,
                strategy=body.strategy,
                chunk_strategy=body.chunk_strategy,
                filters=body.filters.model_dump(),
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
                abstained=False,
                cache_hit=cache_hit,
                injection_flagged=injection_flagged,
                citation_valid_rate=citation_valid_rate,
                invalid_citations=invalid_citations,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model_name=model_name,
                candidates=serialized_candidates,
                answer_text=answer_text,
            )

            yield _format_sse(
                "done",
                {
                    "trace_id": trace_id,
                    "abstained": False,
                    "cache_hit": cache_hit,
                    "injection_flagged": injection_flagged,
                    "citation_valid_rate": citation_valid_rate,
                    "invalid_citations": invalid_citations,
                    "model_name": model_name,
                    "retrieval_ms": round(retrieval_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                    "generation_ms": round(generation_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "answer_text": answer_text,
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
