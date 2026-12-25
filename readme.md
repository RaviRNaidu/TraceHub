# TraceHub — Engineering Intelligence Hub

[![TraceHub CI & Evaluation Gate](https://github.com/OWNER/TraceHub/actions/workflows/eval.yml/badge.svg)](https://github.com/OWNER/TraceHub/actions/workflows/eval.yml)

An open-source, evaluation-driven RAG platform for engineering docs, source code, and incident postmortems that replaces brittle vector-only search with **hybrid lexical-semantic retrieval** (`tsvector` + `pgvector` HNSW), **SQL-native Reciprocal Rank Fusion (`k = 60`)**, **cross-encoder reranking**, **verified inline citations (`[S1]`–`[S5]`)**, **calibrated abstention**, and **indirect prompt-injection isolation**.

Full authoritative design specification: [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md).

---

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["Offline / Async Ingestion"]
    Src["Allowlisted Folder / HTTPS Git Repo"] --> Load["loader.py (SHA-256 + classify)"]
    Load --> Chunk["chunker.py (fixed | structured MD/AST)"]
    Chunk --> Embed["embeddings.py (Gemini 768d + DB cache + 429 backoff)"]
    Embed --> DB[("PostgreSQL 18 + pgvector 1.0.0\nHNSW + GIN tsvector + caches + traces")]
  end

  subgraph Query["Online Query & Compare"]
    UI["React + TS + Tailwind v4 UI"] --> API["FastAPI 0.168.4"]
    API --> Ret["retriever.py (vector | hybrid RRF k=60)"]
    DB --> Ret
    Ret --> RR["reranker.py (MiniLM-L6-v2 via to_thread)"]
    RR --> Guard["guard.py (abstention + XML escape + injection flags)"]
    Guard --> LLM["llm/client.py (Groq SSE + llm_cache + 429 backoff)"]
    LLM --> Ver["trace/store.py (citation verifier + query_traces)"]
    Ver --> UI
  end
```

### Stack Highlights
- **Backend:** Python 3.12 (`uv`), FastAPI `0.168.4`, `psycopg[binary,pool]==3.3.10`, `pgvector==0.5.1`
- **Database:** PostgreSQL 18 (`pgvector/pgvector:1.0.0-pg18`, volume mounted at `/var/lib/postgresql`)
- **Embeddings:** Google AI Studio `gemini-embedding-001` (`output_dimensionality=768`, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`, DB-cached) — **zero Ollama**
- **Reranker:** `sentence-transformers==6.3.0` (`cross-encoder/ms-marco-MiniLM-L6-v2`, CPU via `asyncio.to_thread()`)
- **LLM:** Groq Cloud OpenAI-compatible SSE (`openai/gpt-oss-120b`; backup: Google AI Studio `gemini-3.5-flash-lite`)
- **Frontend:** React 19, TypeScript, Vite 6, Tailwind CSS v4 (`@tailwindcss/vite`)
- **Eval & CI:** `ragas==0.4.4`, `deepeval==4.3.7`, `pytest`, `ruff`, GitHub Actions

Zero opaque RAG frameworks (no LangChain/LlamaIndex in `backend/app/`).

---

## Quickstart

### 1. Start PostgreSQL 18 + `pgvector 1.0.0`
```bash
cp .env.example .env
# Add GEMINI_API_KEY and LLM_API_KEY in .env when running live ingestion/generation
docker compose up -d --wait
make migrate
```

### 2. Run the FastAPI Backend
```bash
cd backend
uv sync
uv run python -m app
```
The launcher loads the CPU reranker and uses a psycopg-compatible event loop on Windows.
Backend: http://127.0.0.1:8000, Swagger: http://127.0.0.1:8000/docs.

For the existing indexed demo without Gemini quota, set `EMBEDDING_CACHE_ONLY=true`
before starting the backend (`$env:EMBEDDING_CACHE_ONLY='true'` in PowerShell).
Only questions already present in the embedding cache can run in this mode.
Use structured chunks for cloud postmortems and fixed chunks for httpx on the current
86-document slice. Cached demo questions:

- Structured, repo `cloud-postmortems`: “What triggered the February 28, 2017 AWS S3 outage in US-EAST-1?”
- Fixed, repo `httpx`: “What timeout exception does httpx raise on a read timeout?”
- Structured: “What was TraceHub's Q4 2025 enterprise SaaS ARR and customer churn rate?”

### 3. Run the Frontend UI
```bash
cd web
npm install
npm run dev
# Opens http://localhost:5173 (proxies /api -> http://localhost:8000)
```

### 4. Clone Public Corpus & Ingest
See [`corpus/README.md`](corpus/README.md) for exact public clone commands:
```bash
git clone --depth 1 https://github.com/IntelligentDDS/Post-mortems-Analysis.git corpus/Post-mortems-Analysis
git clone --depth 1 https://github.com/encode/httpx.git corpus/httpx

cd backend
uv run python -m app.ingest.pipeline --path ../corpus/httpx --repo httpx --strategy fixed
uv run python -m app.ingest.pipeline --path ../corpus/httpx --repo httpx --strategy structured
uv run python -m app.ingest.pipeline --path ../eval/fixtures --repo red-team-fixtures --strategy structured
```

---

## Verified Benchmarks & Evaluation (`docs/benchmarks.md`)

All metrics below reflect **real measured runs only** — zero fabricated numbers.

### Deterministic Offline Security & Fixture Checks (Measured `2026-12-23`)
| Metric | Measured Value |
| :--- | :---: |
| `eval/gold_set.jsonl` schema & buckets | `50` items (`15` exact, `15` conceptual, `12` incident, `8` unanswerable/adversarial) |
| Red-team fixtures (`eval/fixtures/*.md`) | `5` poisoned postmortems (`20` structured chunks) |
| `injection_detection_rate` | **`1.0` (5/5 detected)** |
| `xml_escape_pass_rate` | **`1.0` (5/5 fixtures, 20/20 chunks escaped)** |
| Backend unit + mocked API tests | **`38 passed, 1 skipped`** (`test_deepeval.py` skipped without judge key) |
| Backend lint (`ruff check . ../eval`) | **`All checks passed!`** |

### Experiment Matrix (Baselines A/B/C vs. System D)
| System | Chunking | Retrieval | HitRate@5 | MRR@5 | Recall@10 | Abstention Acc | Citation Valid % | p50 Retrieval ms | Context Prec (Ragas) | Context Recall (Ragas) | Faithfulness (Ragas) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | `fixed` | `vector` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **B** | `structured` | `vector` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **C** | `structured` | `hybrid` (RRF) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **D (Final)** | `structured` | `hybrid_rerank` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Run after ingesting the public corpus to populate real numbers:
```bash
cd backend
uv run python ../eval/run_retrieval_metrics.py --sweep-thresholds --output ../eval/results/retrieval.json
uv sync --extra eval
uv run python ../eval/run_ragas.py --system D --limit 15 --sleep-seconds 6.5 --output ../eval/results/ragas_D.json
```

---

## Verification Commands
```bash
cd backend && uv run ruff check . ../eval
cd backend && uv run pytest
cd backend && uv run python ../eval/run_retrieval_metrics.py --verify-fixtures-only
cd web && npx tsc --noEmit && npm run build
```

---

## Demo GIF (Placeholder)
Record a 30–60 s capture showing:
1. **Compare Mode (`/compare`)** highlighting exact error-code rank jumps (`↑ #14 → #1`, `"Lexical-only hit"`).
2. **Search Mode (`/`)** streaming a cited `[S1]`–`[S5]` answer and clicking a citation pill to scroll to its `SourceCard`.
3. **Abstention & Trace Inspection (`/traces`)** confirming out-of-scope queries skip the LLM and injection fixtures stay XML-escaped and flagged.

Save as `docs/demo.gif` and embed here: `![TraceHub Demo](docs/demo.gif)`.
