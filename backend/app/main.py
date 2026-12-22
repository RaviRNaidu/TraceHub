import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ask import router as ask_router
from app.api.health import router as health_router
from app.api.ingest import router as ingest_router
from app.api.traces import router as traces_router
from app.config import get_settings
from app.db import close_db_pool, init_db_pool
from app.search.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    app.state.reranker = None
    app.state.reranker_loaded = False

    try:
        await init_db_pool(settings.database_url)
        logger.info("Initialized PostgreSQL async connection pool.")
    except Exception as exc:
        logger.warning("Failed to initialize PostgreSQL pool at startup: %s", exc)

    if settings.skip_reranker_load:
        logger.info("SKIP_RERANKER_LOAD=true; skipping cross-encoder initialization.")
    else:
        reranker = CrossEncoderReranker(model_name=settings.rerank_model)
        try:
            await reranker.load()
            app.state.reranker = reranker
            app.state.reranker_loaded = reranker.loaded
            logger.info("Loaded cross-encoder reranker: %s", settings.rerank_model)
        except Exception as exc:
            logger.warning("Failed to load cross-encoder reranker: %s", exc)

    try:
        yield
    finally:
        await close_db_pool()
        logger.info("Closed PostgreSQL async connection pool.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="TraceHub API",
        version="0.1.0",
        description="Evaluation-driven Engineering Intelligence Hub (hybrid RAG API).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router, prefix="/api")
    app.include_router(ingest_router, prefix="/api")
    app.include_router(ask_router, prefix="/api")
    app.include_router(traces_router, prefix="/api")
    return app


app = create_app()
