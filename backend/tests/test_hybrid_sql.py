"""Integration tests for PostgreSQL 18 + pgvector hybrid RRF SQL query."""

import uuid
from collections.abc import Iterator

import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app.config import get_settings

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

EMBED_DIM = 768


def _basis_vector(index: int, dim: int = EMBED_DIM) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


@pytest.fixture
def seeded_chunks() -> Iterator[tuple[psycopg.Connection, str, dict[str, uuid.UUID]]]:
    settings = get_settings()
    test_repo = f"test-hybrid-{uuid.uuid4().hex[:8]}"

    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        register_vector(conn)

        docs = [
            {
                "key": "exact_error",
                "rel_path": "src/db_pool.py",
                "source_type": "code",
                "title": "Database Pool Retry",
                "content": (
                    "Raised when socket connection fails with ERR_CONN_REFUSED_5432 "
                    "during primary database startup."
                ),
                "heading_path": "Connection Pool",
                "symbol_name": "connect_with_retry",
                "embedding": _basis_vector(0),
            },
            {
                "key": "semantic_onboarding",
                "rel_path": "docs/architecture.md",
                "source_type": "docs",
                "title": "System Architecture",
                "content": (
                    "Regional traffic failover routes packets across standby zones "
                    "after health probe degradation."
                ),
                "heading_path": "Availability > Failover",
                "symbol_name": None,
                "embedding": _basis_vector(1),
            },
            {
                "key": "postmortem_outage",
                "rel_path": "postmortems/2026-01-cache.md",
                "source_type": "postmortem",
                "title": "Cache Saturation Incident",
                "content": (
                    "Redis eviction spikes caused cascading HTTP 500 timeout responses "
                    "across checkout workers."
                ),
                "heading_path": "Root Cause",
                "symbol_name": None,
                "embedding": _basis_vector(2),
            },
            {
                "key": "docs_config",
                "rel_path": "docs/config.md",
                "source_type": "docs",
                "title": "Configuration Reference",
                "content": (
                    "Configure pool size, idle expiry, and structured logging format "
                    "via environment settings."
                ),
                "heading_path": "Settings",
                "symbol_name": None,
                "embedding": _basis_vector(3),
            },
        ]

        doc_ids: list[uuid.UUID] = []
        chunk_ids: dict[str, uuid.UUID] = {}

        try:
            with conn.cursor() as cur:
                for item in docs:
                    cur.execute(
                        """
                        INSERT INTO documents (repo, rel_path, source_type, title, sha256)
                        VALUES (%(repo)s, %(rel_path)s, %(source_type)s, %(title)s, %(sha256)s)
                        RETURNING id;
                        """,
                        {
                            "repo": test_repo,
                            "rel_path": item["rel_path"],
                            "source_type": item["source_type"],
                            "title": item["title"],
                            "sha256": f"sha256-{test_repo}-{item['key']}",
                        },
                    )
                    doc_id = cur.fetchone()["id"]
                    doc_ids.append(doc_id)

                    cur.execute(
                        """
                        INSERT INTO chunks (
                            document_id, chunk_index, chunk_strategy, content,
                            heading_path, symbol_name, start_line, end_line,
                            token_count, embedding
                        )
                        VALUES (
                            %(document_id)s, 0, 'structured', %(content)s,
                            %(heading_path)s, %(symbol_name)s, 1, 20,
                            30, %(embedding)s
                        )
                        RETURNING id;
                        """,
                        {
                            "document_id": doc_id,
                            "content": item["content"],
                            "heading_path": item["heading_path"],
                            "symbol_name": item["symbol_name"],
                            "embedding": item["embedding"],
                        },
                    )
                    chunk_ids[item["key"]] = cur.fetchone()["id"]
            conn.commit()

            yield conn, test_repo, chunk_ids
        finally:
            if doc_ids:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM documents WHERE id = ANY(%s);", (doc_ids,))
                conn.commit()


def test_exact_error_code_ranks_first(
    seeded_chunks: tuple[psycopg.Connection, str, dict[str, uuid.UUID]],
) -> None:
    conn, test_repo, chunk_ids = seeded_chunks
    # Query vector intentionally points to docs_config (index 3) so lexical RRF
    # must lift the exact error code match to rank #1 above a vector-only rank #1 hit.
    query_vec = _basis_vector(3)
    with conn.cursor() as cur:
        cur.execute(
            HYBRID_RRF_SQL,
            {
                "q": "ERR_CONN_REFUSED_5432",
                "embedding": query_vec,
                "chunk_strategy": "structured",
                "source_type": None,
                "repo": test_repo,
                "top_n": 4,
            },
        )
        rows = cur.fetchall()

    assert len(rows) >= 1
    assert rows[0]["chunk_id"] == chunk_ids["exact_error"]
    assert rows[0]["lexical_rank"] == 1
    assert isinstance(rows[0]["rrf_score"], float)
    assert isinstance(rows[0]["cosine_sim"], float)


def test_exact_error_code_with_orthogonal_vector(
    seeded_chunks: tuple[psycopg.Connection, str, dict[str, uuid.UUID]],
) -> None:
    conn, test_repo, chunk_ids = seeded_chunks
    # Vector is orthogonal to all seeded chunks (index 99); lexical match still wins #1.
    orthogonal_query_vec = _basis_vector(99)
    with conn.cursor() as cur:
        cur.execute(
            HYBRID_RRF_SQL,
            {
                "q": "ERR_CONN_REFUSED_5432",
                "embedding": orthogonal_query_vec,
                "chunk_strategy": "structured",
                "source_type": None,
                "repo": test_repo,
                "top_n": 4,
            },
        )
        rows = cur.fetchall()

    assert len(rows) >= 1
    assert rows[0]["chunk_id"] == chunk_ids["exact_error"]
    assert rows[0]["lexical_rank"] == 1
    assert isinstance(rows[0]["rrf_score"], float)


def test_paraphrased_semantic_query_ranks_vector_match_first(
    seeded_chunks: tuple[psycopg.Connection, str, dict[str, uuid.UUID]],
) -> None:
    conn, test_repo, chunk_ids = seeded_chunks
    # Paraphrase has zero lexical overlap with semantic_onboarding text;
    # vector similarity points directly at index 1.
    with conn.cursor() as cur:
        cur.execute(
            HYBRID_RRF_SQL,
            {
                "q": "how does multi region redundancy stay alive",
                "embedding": _basis_vector(1),
                "chunk_strategy": "structured",
                "source_type": None,
                "repo": test_repo,
                "top_n": 4,
            },
        )
        rows = cur.fetchall()

    assert len(rows) >= 1
    assert rows[0]["chunk_id"] == chunk_ids["semantic_onboarding"]
    assert rows[0]["vector_rank"] == 1
    assert rows[0]["cosine_sim"] == pytest.approx(1.0, abs=1e-5)


def test_source_type_filter(
    seeded_chunks: tuple[psycopg.Connection, str, dict[str, uuid.UUID]],
) -> None:
    conn, test_repo, chunk_ids = seeded_chunks
    with conn.cursor() as cur:
        cur.execute(
            HYBRID_RRF_SQL,
            {
                "q": "timeout error",
                "embedding": _basis_vector(0),
                "chunk_strategy": "structured",
                "source_type": "postmortem",
                "repo": test_repo,
                "top_n": 4,
            },
        )
        rows = cur.fetchall()

    assert len(rows) >= 1
    assert all(row["source_type"] == "postmortem" for row in rows)
    assert rows[0]["chunk_id"] == chunk_ids["postmortem_outage"]


def test_punctuation_heavy_query_does_not_fail(
    seeded_chunks: tuple[psycopg.Connection, str, dict[str, uuid.UUID]],
) -> None:
    conn, test_repo, _ = seeded_chunks
    with conn.cursor() as cur:
        cur.execute(
            HYBRID_RRF_SQL,
            {
                "q": "error: [500] - timeout?",
                "embedding": _basis_vector(2),
                "chunk_strategy": "structured",
                "source_type": None,
                "repo": test_repo,
                "top_n": 4,
            },
        )
        rows = cur.fetchall()

    assert len(rows) >= 1
    assert all(isinstance(row["rrf_score"], float) for row in rows)
