from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from psycopg import AsyncConnection
    from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool[AsyncConnection[Any]] | None = None


async def _configure_connection(conn: AsyncConnection[Any]) -> None:
    """Register pgvector adapters on each pooled async connection."""
    from pgvector.psycopg import register_vector_async

    await register_vector_async(conn)


async def init_db_pool(database_url: str) -> AsyncConnectionPool[AsyncConnection[Any]]:
    """Initialize and open the global async connection pool."""
    from psycopg_pool import AsyncConnectionPool

    global _pool
    if _pool is not None:
        return _pool

    pool: AsyncConnectionPool[AsyncConnection[Any]] = AsyncConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=10,
        open=False,
        configure=_configure_connection,
    )
    await pool.open(wait=False)
    _pool = pool
    return pool


async def close_db_pool() -> None:
    """Close the global async connection pool if open."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_pool() -> AsyncConnectionPool[AsyncConnection[Any]]:
    """Return the active global connection pool."""
    if _pool is None:
        raise RuntimeError("Database pool has not been initialized.")
    return _pool


async def check_database_health(timeout_seconds: float = 3.0) -> tuple[bool, str | None]:
    """Probe live PostgreSQL connectivity and return (connected, pgvector_version)."""
    if _pool is None:
        return False, None

    try:
        async with _pool.connection(timeout=timeout_seconds) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
                )
                row = await cur.fetchone()
                pgvector_version = str(row[0]) if row else None
                return True, pgvector_version
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False, None
