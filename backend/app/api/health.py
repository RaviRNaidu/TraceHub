from fastapi import APIRouter, Request

from app.config import get_settings
from app.db import check_database_health

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, object]:
    """Report database connectivity, pgvector version, and local config without external calls."""
    settings = get_settings()
    connected, pgvector_version = await check_database_health()
    reranker_loaded = bool(getattr(request.app.state, "reranker_loaded", False))

    return {
        "status": "ok" if connected else "degraded",
        "database": {
            "connected": connected,
            "pgvector_version": pgvector_version,
        },
        "embeddings": {
            "provider": "gemini",
            "model": settings.embed_model,
            "dim": settings.embed_dim,
            "api_key_configured": settings.gemini_api_key_configured,
        },
        "reranker": {
            "model": settings.rerank_model,
            "loaded": reranker_loaded,
        },
        "llm": {
            "model": settings.llm_model,
            "api_key_configured": settings.llm_api_key_configured,
        },
    }
