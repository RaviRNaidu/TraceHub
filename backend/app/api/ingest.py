"""Endpoints for asynchronous corpus ingestion: POST /api/ingest and GET /api/jobs/{id}."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any, Protocol

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from app.config import Settings, get_settings
from app.db import get_pool
from app.ingest.loader import (
    is_https_git_url,
    resolve_allowed_local_path,
    validate_git_url,
)
from app.schemas import ChunkStrategy, IngestRequest, IngestResponse, JobStatusResponse

router = APIRouter(tags=["ingest"])


class JobStore(Protocol):
    async def create_job(self, source_label: str, strategy: ChunkStrategy) -> str: ...

    async def get_job(self, job_id: str) -> JobStatusResponse | None: ...


class PostgresJobStore:
    async def create_job(self, source_label: str, strategy: ChunkStrategy) -> str:
        pool = get_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO ingestion_jobs (source_label, strategy, status)
                    VALUES (%s, %s, 'queued')
                    RETURNING id;
                    """,
                    (source_label, strategy),
                )
                row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return str(row[0])

    async def get_job(self, job_id: str) -> JobStatusResponse | None:
        try:
            parsed_id = uuid.UUID(job_id)
        except ValueError:
            return None

        pool = get_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, source_label, strategy, status,
                           files_scanned, files_skipped, chunks_written,
                           error_message, started_at, finished_at
                    FROM ingestion_jobs
                    WHERE id = %s;
                    """,
                    (parsed_id,),
                )
                row = await cur.fetchone()

        if row is None:
            return None

        return JobStatusResponse(
            id=str(row[0]),
            source_label=str(row[1]),
            strategy=row[2],
            status=row[3],
            files_scanned=int(row[4]),
            files_skipped=int(row[5]),
            chunks_written=int(row[6]),
            error_message=row[7],
            started_at=row[8],
            finished_at=row[9],
        )


def get_job_store() -> JobStore:
    return PostgresJobStore()


async def _default_run_job(
    source: str,
    repo_name: str,
    strategy: ChunkStrategy,
    job_id: str,
    settings: Settings,
) -> None:
    from app.ingest.pipeline import run_ingestion_job

    await run_ingestion_job(
        source=source,
        repo_name=repo_name,
        strategy=strategy,
        settings=settings,
        job_id=uuid.UUID(job_id),
    )


def get_job_runner() -> Callable[..., Any]:
    return _default_run_job


def _validate_ingest_source(path_or_url: str, settings: Settings) -> None:
    if is_https_git_url(path_or_url):
        validate_git_url(path_or_url)
    else:
        resolve_allowed_local_path(path_or_url, settings.ingest_allowed_roots_list)


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_202_ACCEPTED)
async def enqueue_ingest(
    body: IngestRequest,
    background_tasks: BackgroundTasks,
    job_store: JobStore = Depends(get_job_store),
    job_runner: Callable[..., Any] = Depends(get_job_runner),
) -> IngestResponse:
    """Validate source allowlist / HTTPS URL and enqueue an asynchronous ingestion job."""
    settings = get_settings()
    try:
        _validate_ingest_source(body.path_or_url, settings)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    job_id = await job_store.create_job(body.path_or_url, body.strategy)
    background_tasks.add_task(
        job_runner,
        body.path_or_url,
        body.repo_name,
        body.strategy,
        job_id,
        settings,
    )
    return IngestResponse(job_id=job_id, status="queued")


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_ingest_job(
    job_id: str,
    job_store: JobStore = Depends(get_job_store),
) -> JobStatusResponse:
    """Return status and counters for an ingestion job."""
    job = await job_store.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingestion job {job_id!r} not found.",
        )
    return job
