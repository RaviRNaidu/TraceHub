"""Query trace persistence, paginated lookup, and post-generation citation verifier."""

from __future__ import annotations

import json
import re
import uuid
from typing import TYPE_CHECKING, Any, Protocol

from app.schemas import ChunkStrategy, RetrievalStrategy, TraceDetail, TraceSummary

if TYPE_CHECKING:
    from psycopg import AsyncConnection

CITATION_RE = re.compile(r"\[(S\d+)\]")


def normalize_citation_labels(answer_text: str) -> str:
    """Canonicalize citation typography; leave source IDs for strict validation."""
    answer_text = re.sub(r"\[\s*(S\d+)\s*\]", r"[\1]", answer_text)
    return re.sub(r"【\s*(S\d+)\s*】", r"[\1]", answer_text)


def verify_citations(
    answer_text: str,
    num_sources: int,
    *,
    abstained: bool = False,
) -> tuple[float | None, list[str]]:
    """Verify inline [S#] citations against the number of sources sent to the LLM.

    Returns ``(citation_valid_rate, invalid_citations)``.
    - If ``abstained`` is True: returns ``(None, [])``.
    - If non-abstained with zero citations: returns ``(0.0, [])``.
    - Otherwise computes ``len(valid_refs) / len(all_refs)`` and deduplicated invalid refs.
    """
    if abstained:
        return None, []

    all_refs = CITATION_RE.findall(answer_text)
    if not all_refs:
        return 0.0, []

    allowed = {f"S{i}" for i in range(1, max(0, num_sources) + 1)}
    valid_count = sum(1 for ref in all_refs if ref in allowed)
    invalid_refs = list(dict.fromkeys(ref for ref in all_refs if ref not in allowed))
    return valid_count / len(all_refs), invalid_refs


class TraceStore(Protocol):
    async def save_trace(
        self,
        *,
        query_text: str,
        strategy: RetrievalStrategy,
        chunk_strategy: ChunkStrategy,
        filters: dict[str, Any],
        retrieval_ms: float,
        rerank_ms: float,
        generation_ms: float,
        total_ms: float,
        abstained: bool,
        cache_hit: bool,
        injection_flagged: bool,
        citation_valid_rate: float | None,
        invalid_citations: list[str],
        prompt_tokens: int | None,
        completion_tokens: int | None,
        model_name: str | None,
        candidates: list[dict[str, Any]],
        answer_text: str | None,
    ) -> str: ...

    async def list_traces(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        abstained: bool | None = None,
        injection_flagged: bool | None = None,
    ) -> tuple[list[TraceSummary], int]: ...

    async def get_trace(self, trace_id: str) -> TraceDetail | None: ...


class PostgresTraceStore:
    """PostgreSQL implementation backed by the query_traces table."""

    def __init__(self, conn: AsyncConnection[Any]) -> None:
        self._conn = conn

    async def save_trace(
        self,
        *,
        query_text: str,
        strategy: RetrievalStrategy,
        chunk_strategy: ChunkStrategy,
        filters: dict[str, Any],
        retrieval_ms: float,
        rerank_ms: float,
        generation_ms: float,
        total_ms: float,
        abstained: bool,
        cache_hit: bool,
        injection_flagged: bool,
        citation_valid_rate: float | None,
        invalid_citations: list[str],
        prompt_tokens: int | None,
        completion_tokens: int | None,
        model_name: str | None,
        candidates: list[dict[str, Any]],
        answer_text: str | None,
    ) -> str:
        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO query_traces (
                    query_text, strategy, chunk_strategy, filters,
                    retrieval_ms, rerank_ms, generation_ms, total_ms,
                    abstained, cache_hit, injection_flagged,
                    citation_valid_rate, invalid_citations,
                    prompt_tokens, completion_tokens, model_name,
                    candidates, answer_text
                )
                VALUES (
                    %s, %s, %s, %s::jsonb,
                    %s, %s, %s, %s,
                    %s, %s, %s,
                    %s, %s::jsonb,
                    %s, %s, %s,
                    %s::jsonb, %s
                )
                RETURNING id;
                """,
                (
                    query_text,
                    strategy,
                    chunk_strategy,
                    json.dumps(filters),
                    retrieval_ms,
                    rerank_ms,
                    generation_ms,
                    total_ms,
                    abstained,
                    cache_hit,
                    injection_flagged,
                    citation_valid_rate,
                    json.dumps(invalid_citations),
                    prompt_tokens,
                    completion_tokens,
                    model_name,
                    json.dumps(candidates),
                    answer_text,
                ),
            )
            row = await cur.fetchone()
        await self._conn.commit()
        assert row is not None
        return str(row[0])

    async def list_traces(
        self,
        *,
        limit: int = 25,
        offset: int = 0,
        abstained: bool | None = None,
        injection_flagged: bool | None = None,
    ) -> tuple[list[TraceSummary], int]:
        where_clauses: list[str] = []
        params: list[Any] = []
        if abstained is not None:
            where_clauses.append("abstained = %s")
            params.append(abstained)
        if injection_flagged is not None:
            where_clauses.append("injection_flagged = %s")
            params.append(injection_flagged)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        async with self._conn.cursor() as cur:
            await cur.execute(
                f"SELECT COUNT(*)::int FROM query_traces {where_sql};",
                params,
            )
            count_row = await cur.fetchone()
            total = int(count_row[0]) if count_row else 0

            await cur.execute(
                f"""
                SELECT id, query_text, strategy, chunk_strategy,
                       retrieval_ms, rerank_ms, generation_ms, total_ms,
                       abstained, cache_hit, injection_flagged,
                       citation_valid_rate, model_name, created_at
                FROM query_traces
                {where_sql}
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s;
                """,
                [*params, limit, offset],
            )
            rows = await cur.fetchall()

        items = [
            TraceSummary(
                id=str(row[0]),
                query_text=str(row[1]),
                strategy=row[2],
                chunk_strategy=row[3],
                retrieval_ms=float(row[4]),
                rerank_ms=float(row[5]),
                generation_ms=float(row[6]),
                total_ms=float(row[7]),
                abstained=bool(row[8]),
                cache_hit=bool(row[9]),
                injection_flagged=bool(row[10]),
                citation_valid_rate=float(row[11]) if row[11] is not None else None,
                model_name=row[12],
                created_at=row[13],
            )
            for row in rows
        ]
        return items, total

    async def get_trace(self, trace_id: str) -> TraceDetail | None:
        try:
            parsed_id = uuid.UUID(trace_id)
        except ValueError:
            return None

        async with self._conn.cursor() as cur:
            await cur.execute(
                """
                SELECT id, query_text, strategy, chunk_strategy,
                       retrieval_ms, rerank_ms, generation_ms, total_ms,
                       abstained, cache_hit, injection_flagged,
                       citation_valid_rate, model_name, created_at,
                       filters, invalid_citations, prompt_tokens, completion_tokens,
                       candidates, answer_text
                FROM query_traces
                WHERE id = %s;
                """,
                (parsed_id,),
            )
            row = await cur.fetchone()

        if row is None:
            return None

        return TraceDetail(
            id=str(row[0]),
            query_text=str(row[1]),
            strategy=row[2],
            chunk_strategy=row[3],
            retrieval_ms=float(row[4]),
            rerank_ms=float(row[5]),
            generation_ms=float(row[6]),
            total_ms=float(row[7]),
            abstained=bool(row[8]),
            cache_hit=bool(row[9]),
            injection_flagged=bool(row[10]),
            citation_valid_rate=float(row[11]) if row[11] is not None else None,
            model_name=row[12],
            created_at=row[13],
            filters=dict(row[14]) if isinstance(row[14], dict) else {},
            invalid_citations=list(row[15]) if isinstance(row[15], list) else [],
            prompt_tokens=int(row[16]) if row[16] is not None else None,
            completion_tokens=int(row[17]) if row[17] is not None else None,
            candidates=list(row[18]) if isinstance(row[18], list) else [],
            answer_text=row[19],
        )
