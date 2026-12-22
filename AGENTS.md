# TraceHub — Agent & Contributor Rules

Authoritative specification: [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) (Master Specification v1.0).  
All agents and contributors must follow the locked stack, invariants, and milestone workflow below.

## Locked Stack Invariants
- **Runtime & Tooling:** Python 3.12 + `uv` (`requires-python = ">=3.12,<3.14"`).
- **Backend API:** FastAPI `0.168.4` + Uvicorn (`uvicorn[standard]`).
- **Database & Hybrid Search:** PostgreSQL 18 via `pgvector/pgvector:1.0.0-pg18`, named volume mounted at **`/var/lib/postgresql`** (NOT `/var/lib/postgresql/data`).
- **DB Driver:** `psycopg[binary,pool]==3.3.10` + `pgvector==0.5.1` (`AsyncConnectionPool` with `register_vector_async`).
- **Embeddings:** Google AI Studio `gemini-embedding-001` with `output_dimensionality=768` and explicit `task_type` (`RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for search). **NO Ollama** anywhere in code, compose, health checks, or docs.
- **Reranker:** `sentence-transformers==6.3.0` with `cross-encoder/ms-marco-MiniLM-L6-v2` loaded once in FastAPI lifespan (guarded by `SKIP_RERANKER_LOAD`) and always offloaded via `asyncio.to_thread()`.
- **Primary LLM:** Groq Cloud OpenAI-compatible client (`https://api.groq.com/openai/v1`) targeting **`openai/gpt-oss-120b`** (fast dev fallback: `openai/gpt-oss-20b`; backup: Google AI Studio `gemini-3.5-flash-lite`). **NEVER use deprecated `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`.**
- **Frontend (M5):** React + TypeScript + Vite + Tailwind CSS v4 (`@tailwindcss/vite` + `@import "tailwindcss";` — no Tailwind v3 config).
- **Eval / Testing / Lint:** `ragas==0.4.4`, `deepeval==4.3.7`, `pytest`, `pytest-asyncio`, `httpx`, `ruff`.

## Hard Engineering & Security Invariants
- **No opaque RAG frameworks:** Do NOT use LangChain or LlamaIndex inside `backend/app/`.
- **Safe full-text search:** Always use `websearch_to_tsquery('simple' | 'english', ...)` — never raw `to_tsquery()`.
- **No `Decimal` JSON crashes:** Cast RRF scores explicitly with `::float8` (e.g., `1.0::float8 / (60 + rank_ix)`).
- **Caching & Rate Limits:** Always check `embedding_cache` and `llm_cache` in Postgres before calling external APIs; handle HTTP 429 with exponential backoff honoring `retry-after`.
- **Ingestion Security:** Allowlist local ingest paths via `INGEST_ALLOWED_ROOTS` and accept `https://` Git URLs only; execute `git clone` with `shell=False`.
- **Prompt-Injection Isolation:** HTML/XML-escape chunk content (`html.escape(..., quote=False)`) before wrapping inside `<source>` XML tags, and flag suspicious instructions in traces.
- **Deterministic Tests:** Unit tests, mocked API tests, and DB SQL tests (`test_hybrid_sql.py`) must never call external APIs (Gemini/Groq).
- **Data Privacy & Secrets:** Never commit `.env` or private/confidential data; keep corpora strictly public and open-source.

## Standard Verification Commands
```bash
# Database
docker compose up -d
make migrate

# Backend (from backend/)
cd backend && uv run pytest
cd backend && uv run ruff check .

# Frontend (from web/, M5+)
cd web && npx tsc --noEmit && npm run build
```

## Milestone Workflow
- Build **one milestone at a time** (M1 → M2 → M3 → M4 → M5 per Section 16 of `docs/PROJECT_SPEC.md`).
- Verify every milestone with real command outputs — never fabricate test or runtime results.
- Stop for user review after completing each milestone before starting the next.
- Do not write stub business logic for future milestones.
