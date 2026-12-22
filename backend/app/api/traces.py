"""Endpoints for listing and inspecting stored query traces."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.db import get_pool
from app.schemas import TraceDetail, TraceListResponse
from app.trace.store import PostgresTraceStore, TraceStore

router = APIRouter(tags=["traces"])


@asynccontextmanager
async def _default_trace_store_ctx() -> AsyncIterator[TraceStore]:
    pool = get_pool()
    async with pool.connection() as conn:
        yield PostgresTraceStore(conn)


def get_trace_store_factory() -> Callable[[], Any]:
    """Overridable trace store context factory for unit tests."""
    return _default_trace_store_ctx


@router.get("/traces", response_model=TraceListResponse)
async def list_query_traces(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    abstained: bool | None = Query(default=None),
    injection_flagged: bool | None = Query(default=None),
    store_factory: Callable[[], Any] = Depends(get_trace_store_factory),
) -> TraceListResponse:
    """Return paginated query trace summaries with optional status filters."""
    async with store_factory() as store:
        items, total = await store.list_traces(
            limit=limit,
            offset=offset,
            abstained=abstained,
            injection_flagged=injection_flagged,
        )
    return TraceListResponse(items=items, total=total)


@router.get("/traces/{trace_id}", response_model=TraceDetail)
async def get_query_trace(
    trace_id: str,
    store_factory: Callable[[], Any] = Depends(get_trace_store_factory),
) -> TraceDetail:
    """Return full stored trace including candidates, citations, and answer text."""
    async with store_factory() as store:
        trace = await store.get_trace(trace_id)
    if trace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trace {trace_id!r} not found.",
        )
    return trace
