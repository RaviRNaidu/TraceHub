"""SQL-native vector-only and hybrid RRF (k=60) retrieval executors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from app.schemas import CandidateChunk, ChunkStrategy, SearchFilters

if TYPE_CHECKING:
    from psycopg import AsyncConnection

RRF_CANDIDATE_LIMIT = 20

HYBRID_RRF_SQL = """
WITH lexical AS (
    SELECT c.id,
           ROW_NUMBER() OVER (
               ORDER BY (
                   ts_rank_cd(c.search_vec_simple, websearch_to_tsquery('simple', %(q)s)) * 1.5
                 + ts_rank_cd(c.search_vec_en,     websearch_to_tsquery('english', %(q)s))
               ) DESC
           ) AS rank_ix
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.chunk_strategy = %(chunk_strategy)s
      AND (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s)
      AND (%(repo)s::text IS NULL OR d.repo = %(repo)s)
      AND (
          c.search_vec_simple @@ websearch_to_tsquery('simple', %(q)s)
          OR c.search_vec_en  @@ websearch_to_tsquery('english', %(q)s)
      )
    LIMIT 20
),
semantic AS (
    SELECT c.id,
           ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(embedding)s::vector) AS rank_ix,
           (1.0 - (c.embedding <=> %(embedding)s::vector))::float8 AS cosine_sim
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.chunk_strategy = %(chunk_strategy)s
      AND (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s)
      AND (%(repo)s::text IS NULL OR d.repo = %(repo)s)
    ORDER BY c.embedding <=> %(embedding)s::vector
    LIMIT 20
),
fused AS (
    SELECT COALESCE(l.id, s.id) AS chunk_id,
           l.rank_ix::int AS lexical_rank,
           s.rank_ix::int AS vector_rank,
           s.cosine_sim,
           (
               COALESCE(1.0::float8 / (60 + l.rank_ix), 0.0::float8)
             + COALESCE(1.0::float8 / (60 + s.rank_ix), 0.0::float8)
           )::float8 AS rrf_score
    FROM lexical l
    FULL OUTER JOIN semantic s ON l.id = s.id
)
SELECT f.chunk_id, f.lexical_rank, f.vector_rank, f.cosine_sim, f.rrf_score,
       c.content, c.heading_path, c.symbol_name, c.start_line, c.end_line,
       c.metadata AS chunk_metadata,
       d.repo, d.rel_path, d.source_type, d.source_url, d.title
FROM fused f
JOIN chunks c ON c.id = f.chunk_id
JOIN documents d ON d.id = c.document_id
ORDER BY f.rrf_score DESC
LIMIT %(top_n)s;
"""

VECTOR_ONLY_SQL = """
SELECT c.id AS chunk_id,
       NULL::int AS lexical_rank,
       ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(embedding)s::vector)::int AS vector_rank,
       (1.0 - (c.embedding <=> %(embedding)s::vector))::float8 AS cosine_sim,
       NULL::float8 AS rrf_score,
       c.content, c.heading_path, c.symbol_name, c.start_line, c.end_line,
       c.metadata AS chunk_metadata,
       d.repo, d.rel_path, d.source_type, d.source_url, d.title
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.chunk_strategy = %(chunk_strategy)s
  AND (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s)
  AND (%(repo)s::text IS NULL OR d.repo = %(repo)s)
ORDER BY c.embedding <=> %(embedding)s::vector
LIMIT %(top_n)s;
"""


class Retriever(Protocol):
    async def search_vector(
        self,
        embedding: list[float],
        *,
        chunk_strategy: ChunkStrategy,
        filters: SearchFilters,
        top_n: int,
    ) -> list[CandidateChunk]: ...

    async def search_hybrid(
        self,
        query: str,
        embedding: list[float],
        *,
        chunk_strategy: ChunkStrategy,
        filters: SearchFilters,
        top_n: int,
    ) -> list[CandidateChunk]: ...


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _row_to_candidate(row: tuple[Any, ...]) -> CandidateChunk:
    (
        chunk_id,
        lexical_rank,
        vector_rank,
        cosine_sim,
        rrf_score,
        content,
        heading_path,
        symbol_name,
        start_line,
        end_line,
        _chunk_metadata,
        repo,
        rel_path,
        source_type,
        _source_url,
        title,
    ) = row

    return CandidateChunk(
        id=str(chunk_id),
        repo=str(repo),
        rel_path=str(rel_path),
        source_type=source_type,
        title=title,
        heading_path=heading_path,
        symbol_name=symbol_name,
        start_line=int(start_line) if start_line is not None else None,
        end_line=int(end_line) if end_line is not None else None,
        lexical_rank=int(lexical_rank) if lexical_rank is not None else None,
        vector_rank=int(vector_rank) if vector_rank is not None else None,
        cosine_sim=_to_float_or_none(cosine_sim),
        rrf_score=_to_float_or_none(rrf_score),
        rerank_score=None,
        injection_flagged=False,
        content=str(content),
    )


def assign_citation_labels(candidates: list[CandidateChunk]) -> list[CandidateChunk]:
    """Return copies labeled S1..Sn in rank order."""
    return [
        candidate.model_copy(update={"citation_label": f"S{idx}"})
        for idx, candidate in enumerate(candidates, start=1)
    ]


class PostgresRetriever:
    """Executes vector-only and hybrid RRF queries directly against PostgreSQL."""

    def __init__(self, conn: AsyncConnection[Any]) -> None:
        self._conn = conn

    async def search_vector(
        self,
        embedding: list[float],
        *,
        chunk_strategy: ChunkStrategy,
        filters: SearchFilters,
        top_n: int,
    ) -> list[CandidateChunk]:
        params = {
            "embedding": embedding,
            "chunk_strategy": chunk_strategy,
            "source_type": filters.source_type,
            "repo": filters.repo,
            "top_n": top_n,
        }
        async with self._conn.cursor() as cur:
            await cur.execute(VECTOR_ONLY_SQL, params)
            rows = await cur.fetchall()
        return [_row_to_candidate(row) for row in rows]

    async def search_hybrid(
        self,
        query: str,
        embedding: list[float],
        *,
        chunk_strategy: ChunkStrategy,
        filters: SearchFilters,
        top_n: int,
    ) -> list[CandidateChunk]:
        params = {
            "q": query,
            "embedding": embedding,
            "chunk_strategy": chunk_strategy,
            "source_type": filters.source_type,
            "repo": filters.repo,
            "top_n": top_n,
        }
        async with self._conn.cursor() as cur:
            await cur.execute(HYBRID_RRF_SQL, params)
            rows = await cur.fetchall()
        return [_row_to_candidate(row) for row in rows]
