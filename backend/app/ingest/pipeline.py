"""CLI and async ingestion job runner: load -> dedup -> chunk -> embed -> atomic upsert."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection

from app.config import Settings, get_settings
from app.ingest.chunker import ChunkDraft, ChunkStrategy, chunk_document
from app.ingest.embeddings import GeminiEmbeddingClient, PostgresEmbeddingCache
from app.ingest.loader import (
    LoadedDocument,
    SourceType,
    load_directory_documents,
    prepare_source_path,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionSummary:
    job_id: uuid.UUID
    source_label: str
    strategy: ChunkStrategy
    status: Literal["completed", "failed"]
    files_scanned: int
    files_skipped: int
    chunks_written: int
    error_message: str | None = None


def _embedding_text_for_chunk(doc: LoadedDocument, chunk: ChunkDraft) -> str:
    """Include structural header context when embedding structured chunks."""
    prefix_parts: list[str] = []
    if chunk.heading_path:
        prefix_parts.append(chunk.heading_path)
    if chunk.symbol_name:
        prefix_parts.append(chunk.symbol_name)
    if prefix_parts:
        return f"{doc.rel_path} | {' > '.join(prefix_parts)}\n{chunk.content}"
    return chunk.content


async def _create_job_row(
    conn: AsyncConnection[Any],
    source_label: str,
    strategy: ChunkStrategy,
) -> uuid.UUID:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO ingestion_jobs (source_label, strategy, status)
            VALUES (%s, %s, 'running')
            RETURNING id;
            """,
            (source_label, strategy),
        )
        row = await cur.fetchone()
    await conn.commit()
    assert row is not None
    return row[0]


async def _finish_job_row(
    conn: AsyncConnection[Any],
    job_id: uuid.UUID,
    *,
    status: Literal["completed", "failed"],
    files_scanned: int,
    files_skipped: int,
    chunks_written: int,
    error_message: str | None = None,
) -> None:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            UPDATE ingestion_jobs
            SET status = %s,
                files_scanned = %s,
                files_skipped = %s,
                chunks_written = %s,
                error_message = %s,
                finished_at = now()
            WHERE id = %s;
            """,
            (status, files_scanned, files_skipped, chunks_written, error_message, job_id),
        )
    await conn.commit()


async def _check_existing_document(
    conn: AsyncConnection[Any],
    repo: str,
    rel_path: str,
    strategy: ChunkStrategy,
) -> tuple[uuid.UUID | None, str | None, bool]:
    """Return (document_id, existing_sha256, has_chunks_for_strategy)."""
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT d.id,
                   d.sha256,
                   EXISTS (
                       SELECT 1 FROM chunks c
                       WHERE c.document_id = d.id AND c.chunk_strategy = %s
                   ) AS has_chunks
            FROM documents d
            WHERE d.repo = %s AND d.rel_path = %s;
            """,
            (strategy, repo, rel_path),
        )
        row = await cur.fetchone()
    if row is None:
        return None, None, False
    return row[0], str(row[1]), bool(row[2])


async def _upsert_document_and_chunks(
    conn: AsyncConnection[Any],
    doc: LoadedDocument,
    strategy: ChunkStrategy,
    chunks: list[ChunkDraft],
    embeddings: list[list[float]],
    *,
    content_changed: bool,
) -> int:
    """Atomically upsert document row and replace chunks in one transaction."""
    async with conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (
                    repo, rel_path, source_type, title, source_url, sha256, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (repo, rel_path) DO UPDATE SET
                    source_type = EXCLUDED.source_type,
                    title = EXCLUDED.title,
                    source_url = EXCLUDED.source_url,
                    sha256 = EXCLUDED.sha256,
                    metadata = EXCLUDED.metadata,
                    ingested_at = now()
                RETURNING id;
                """,
                (
                    doc.repo,
                    doc.rel_path,
                    doc.source_type,
                    doc.title,
                    doc.source_url,
                    doc.sha256,
                    json.dumps(doc.metadata),
                ),
            )
            doc_row = await cur.fetchone()
            assert doc_row is not None
            doc_id = doc_row[0]

            if content_changed:
                await cur.execute("DELETE FROM chunks WHERE document_id = %s;", (doc_id,))
            else:
                await cur.execute(
                    "DELETE FROM chunks WHERE document_id = %s AND chunk_strategy = %s;",
                    (doc_id, strategy),
                )

            rows = [
                (
                    doc_id,
                    chunk.chunk_index,
                    chunk.chunk_strategy,
                    chunk.content,
                    chunk.heading_path,
                    chunk.symbol_name,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.token_count,
                    json.dumps(chunk.metadata),
                    vector,
                )
                for chunk, vector in zip(chunks, embeddings, strict=True)
            ]
            if rows:
                await cur.executemany(
                    """
                    INSERT INTO chunks (
                        document_id, chunk_index, chunk_strategy, content,
                        heading_path, symbol_name, start_line, end_line,
                        token_count, metadata, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s);
                    """,
                    rows,
                )
    return len(rows)


async def run_ingestion_job(
    source: str,
    repo_name: str,
    strategy: ChunkStrategy = "structured",
    *,
    source_type_override: SourceType | None = None,
    settings: Settings | None = None,
    job_id: uuid.UUID | None = None,
) -> IngestionSummary:
    """Execute a full ingestion job against PostgreSQL."""
    cfg = settings or get_settings()
    files_scanned = 0
    files_skipped = 0
    chunks_written = 0

    async with await AsyncConnection.connect(cfg.database_url) as conn:
        await register_vector_async(conn)

        if job_id is None:
            job_id = await _create_job_row(conn, source, strategy)
        else:
            async with conn.cursor() as cur:
                await cur.execute(
                    "UPDATE ingestion_jobs SET status = 'running' WHERE id = %s;",
                    (job_id,),
                )
            await conn.commit()

        cache = PostgresEmbeddingCache(conn)
        embed_client = GeminiEmbeddingClient(
            api_key=cfg.gemini_api_key,
            model=cfg.embed_model,
            output_dim=cfg.embed_dim,
            batch_size=min(cfg.embed_batch_size, 16),
            cache=cache,
            max_retries=5,
            base_backoff_seconds=15.0,
        )

        try:
            def _load() -> list[LoadedDocument]:
                with prepare_source_path(source, cfg.ingest_allowed_roots_list) as (
                    local_path,
                    url_prefix,
                ):
                    return load_directory_documents(
                        local_path,
                        repo_name,
                        source_url_prefix=url_prefix,
                        source_type_override=source_type_override,
                    )

            documents = await asyncio.to_thread(_load)

            for doc in documents:
                files_scanned += 1
                existing_id, existing_sha, has_strategy_chunks = await _check_existing_document(
                    conn,
                    doc.repo,
                    doc.rel_path,
                    strategy,
                )
                if existing_id is not None and existing_sha == doc.sha256 and has_strategy_chunks:
                    files_skipped += 1
                    continue

                content_changed = existing_id is not None and existing_sha != doc.sha256
                chunks = await asyncio.to_thread(chunk_document, doc, strategy)
                if not chunks:
                    files_skipped += 1
                    continue

                texts = [_embedding_text_for_chunk(doc, ch) for ch in chunks]
                embeddings = await embed_client.embed_texts(
                    texts,
                    task_type="RETRIEVAL_DOCUMENT",
                )
                written = await _upsert_document_and_chunks(
                    conn,
                    doc,
                    strategy,
                    chunks,
                    embeddings,
                    content_changed=content_changed,
                )
                await conn.commit()
                chunks_written += written
                logger.info(
                    "[%d/%d] %s (%s) -> +%d chunks (total=%d)",
                    files_scanned,
                    len(documents),
                    doc.rel_path,
                    strategy,
                    written,
                    chunks_written,
                )
                # Pace requests gently to stay within Gemini free-tier per-minute limits.
                await asyncio.sleep(2.25)

            await _finish_job_row(
                conn,
                job_id,
                status="completed",
                files_scanned=files_scanned,
                files_skipped=files_skipped,
                chunks_written=chunks_written,
            )
            return IngestionSummary(
                job_id=job_id,
                source_label=source,
                strategy=strategy,
                status="completed",
                files_scanned=files_scanned,
                files_skipped=files_skipped,
                chunks_written=chunks_written,
            )
        except Exception as exc:
            logger.exception("Ingestion job %s failed", job_id)
            await conn.rollback()
            await _finish_job_row(
                conn,
                job_id,
                status="failed",
                files_scanned=files_scanned,
                files_skipped=files_skipped,
                chunks_written=chunks_written,
                error_message=str(exc),
            )
            return IngestionSummary(
                job_id=job_id,
                source_label=source,
                strategy=strategy,
                status="failed",
                files_scanned=files_scanned,
                files_skipped=files_skipped,
                chunks_written=chunks_written,
                error_message=str(exc),
            )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest docs, code, or postmortems into TraceHub."
    )
    parser.add_argument(
        "--path",
        required=True,
        help="Allowlisted local folder/file path or https:// Git repository URL.",
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Logical repository name stored on documents.repo.",
    )
    parser.add_argument(
        "--strategy",
        choices=("fixed", "structured"),
        default="structured",
        help="Chunking strategy to run (default: structured).",
    )
    parser.add_argument(
        "--source-type",
        choices=("docs", "code", "postmortem"),
        default=None,
        help="Optional override for automatic source_type classification.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    summary = asyncio.run(
        run_ingestion_job(
            # Explicit CLI paths (e.g. ../corpus from backend/) retain shell semantics.
            source=(
                str(Path(args.path).resolve())
                if args.path.startswith(("../", "./", "..\\", ".\\"))
                else args.path
            ),
            repo_name=args.repo,
            strategy=args.strategy,
            source_type_override=args.source_type,
        )
    )
    print(
        f"job_id={summary.job_id} status={summary.status} "
        f"scanned={summary.files_scanned} skipped={summary.files_skipped} "
        f"chunks_written={summary.chunks_written}"
    )
    if summary.error_message:
        print(f"error={summary.error_message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
