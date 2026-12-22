"""CPU cross-encoder reranker loaded once in lifespan and offloaded via asyncio.to_thread."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

from app.schemas import CandidateChunk

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    model_name: str

    @property
    def loaded(self) -> bool: ...

    async def rerank(
        self,
        query: str,
        candidates: list[CandidateChunk],
        top_k: int,
    ) -> list[CandidateChunk]: ...


def _format_candidate_for_rerank(candidate: CandidateChunk) -> str:
    prefix_parts: list[str] = []
    if candidate.heading_path:
        prefix_parts.append(candidate.heading_path)
    if candidate.symbol_name:
        prefix_parts.append(candidate.symbol_name)
    if prefix_parts:
        return f"{candidate.rel_path} | {' > '.join(prefix_parts)}\n{candidate.content}"
    return candidate.content


class CrossEncoderReranker:
    """Wraps sentence-transformers CrossEncoder without blocking FastAPI's event loop."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load_sync(self) -> Any:
        from sentence_transformers import CrossEncoder

        logger.info("Loading cross-encoder reranker: %s", self.model_name)
        return CrossEncoder(self.model_name)

    async def load(self) -> None:
        """Load the model weights off the event loop."""
        if self._model is None:
            self._model = await asyncio.to_thread(self._load_sync)

    def _score_sync(self, query: str, candidates: list[CandidateChunk]) -> list[float]:
        assert self._model is not None
        pairs = [(query, _format_candidate_for_rerank(c)) for c in candidates]
        raw_scores = self._model.predict(pairs)
        return [float(score) for score in raw_scores]

    async def rerank(
        self,
        query: str,
        candidates: list[CandidateChunk],
        top_k: int,
    ) -> list[CandidateChunk]:
        if not candidates:
            return []
        if self._model is None:
            raise RuntimeError("Cross-encoder reranker is not loaded.")

        scores = await asyncio.to_thread(self._score_sync, query, candidates)
        scored = [
            candidate.model_copy(update={"rerank_score": score})
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        scored.sort(
            key=lambda item: item.rerank_score if item.rerank_score is not None else -1e9,
            reverse=True,
        )
        return scored[:top_k]
