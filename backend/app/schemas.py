"""Pydantic request, response, and SSE payload models matching Section 11."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

RetrievalStrategy = Literal["vector", "hybrid", "hybrid_rerank"]
ChunkStrategy = Literal["fixed", "structured"]
SourceType = Literal["docs", "code", "postmortem"]


class SearchFilters(BaseModel):
    source_type: SourceType | None = None
    repo: str | None = None


class CandidateChunk(BaseModel):
    id: str
    citation_label: str | None = None
    repo: str
    rel_path: str
    source_type: SourceType
    title: str | None = None
    heading_path: str | None = None
    symbol_name: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    lexical_rank: int | None = None
    vector_rank: int | None = None
    cosine_sim: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    injection_flagged: bool = False
    content: str


def _validate_query_text(value: str) -> str:
    stripped = value.strip()
    if len(stripped) < 2:
        raise ValueError("Query must be at least 2 characters long.")
    if not any(ch.isalnum() for ch in stripped):
        raise ValueError("Query must contain at least one letter or digit.")
    return stripped


class IngestRequest(BaseModel):
    path_or_url: str = Field(..., min_length=1)
    repo_name: str = Field(..., min_length=1, max_length=128)
    strategy: ChunkStrategy = "structured"


class IngestResponse(BaseModel):
    job_id: str
    status: str


class JobStatusResponse(BaseModel):
    id: str
    source_label: str
    strategy: ChunkStrategy
    status: Literal["queued", "running", "completed", "failed"]
    files_scanned: int
    files_skipped: int
    chunks_written: int
    error_message: str | None = None
    started_at: datetime
    finished_at: datetime | None = None


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=2)
    chunk_strategy: ChunkStrategy = "structured"
    top_k: int = Field(default=5, ge=1, le=20)
    filters: SearchFilters = Field(default_factory=SearchFilters)

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        return _validate_query_text(value)


class CompareStrategyResult(BaseModel):
    latency_ms: float
    rerank_ms: float = 0.0
    candidates: list[CandidateChunk]


class CompareResponse(BaseModel):
    query: str
    chunk_strategy: ChunkStrategy
    embed_ms: float
    results: dict[RetrievalStrategy, CompareStrategyResult]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2)
    strategy: RetrievalStrategy = "hybrid_rerank"
    chunk_strategy: ChunkStrategy = "structured"
    top_k: int = Field(default=5, ge=1, le=20)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    bypass_cache: bool = False

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        return _validate_query_text(value)


class TraceSummary(BaseModel):
    id: str
    query_text: str
    strategy: RetrievalStrategy
    chunk_strategy: ChunkStrategy
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float
    abstained: bool
    cache_hit: bool
    injection_flagged: bool
    citation_valid_rate: float | None = None
    model_name: str | None = None
    created_at: datetime


class TraceListResponse(BaseModel):
    items: list[TraceSummary]
    total: int


class TraceDetail(TraceSummary):
    filters: dict[str, Any] = Field(default_factory=dict)
    invalid_citations: list[str] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    answer_text: str | None = None
