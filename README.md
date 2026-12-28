# TraceHub — Engineering Intelligence Hub

[![TraceHub CI & Evaluation Gate](https://github.com/RaviRNaidu/TraceHub/actions/workflows/eval.yml/badge.svg)](https://github.com/RaviRNaidu/TraceHub/actions/workflows/eval.yml)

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

## How TraceHub works

TraceHub indexes engineering documentation, source code, and incident postmortems so a question can be answered with links back to the evidence. The browser offers Search, Compare, Traces, and Ingest views. Compare shows how the retrieval modes rank the same query. Traces record retrieval, generation, citations, timing, and warnings for inspection.

### Ingestion flow

```mermaid
flowchart LR
    A[Local folder, HTTPS Git repository, or uploaded file] --> B[Load and classify documents]
    B --> C[SHA-256 change check]
    C --> D{Chunk strategy}
    D -->|fixed| E[Overlapping text windows]
    D -->|structured| F[Format-aware sections and symbols]
    E --> G[Embedding cache lookup]
    F --> G
    G -->|cache miss| H[Gemini document embeddings]
    H --> I[(PostgreSQL documents, chunks, embeddings and text indexes)]
    G -->|cache hit| I
```

The loader records the repository, relative path, source type, content hash, and document metadata. An unchanged document already indexed with the selected strategy can be skipped. Each chunk keeps its content and location information, including line numbers and, where available, a heading or symbol. Embeddings are cached in PostgreSQL to avoid repeating the same external request.

### Chunking methods

The application exposes **two strategy choices**, `fixed` and `structured`. Structured chunking chooses a method based on the file format. Three important methods are described below.

| Method | How it splits content | Why it helps |
| --- | --- | --- |
| Fixed windows | Splits text into line-based windows targeting approximately 500 tokens with 60 tokens of overlap. Token counts are estimated from characters. | Provides a consistent baseline and retains some context across window boundaries. |
| Markdown structure | Uses headings and paragraphs, with special handling for fenced code blocks. Structured chunks target approximately 450 tokens with 60 tokens of overlap when splitting is needed. | Keeps related prose, section names, and code examples together. |
| Code and incident structure | Uses Python AST symbols, language-specific anchors for other supported code, and record boundaries for postmortem JSON. Large sections can still be split into overlapping windows. | Preserves useful context such as function names and incident records. |

Both strategies can be indexed for the same document. Search must select the strategy that was used during ingestion. See [`backend/app/ingest/chunker.py`](backend/app/ingest/chunker.py) for the dispatch and fallback rules.

### Question processing and retrieval

```mermaid
flowchart TD
    Q[Question and optional repo/type filters] --> EC[Query embedding cache]
    EC -->|miss| GEM[Gemini query embedding]
    EC -->|hit| MODE{Retrieval mode}
    GEM --> MODE
    MODE -->|vector| V[Cosine similarity over pgvector]
    MODE -->|hybrid or hybrid_rerank| BOTH[Lexical full-text search + semantic vector search]
    BOTH --> FUSE[Reciprocal Rank Fusion]
    FUSE -->|hybrid_rerank| RERANK[Cross-encoder reranks candidates]
    FUSE -->|hybrid| CHECK[Confidence and abstention check]
    V --> CHECK
    RERANK --> CHECK
    CHECK -->|insufficient evidence| STOP[Return abstention]
    CHECK -->|evidence found| GUARD[Flag suspicious text and escape source content]
    GUARD --> GEN[LLM cache or streamed Groq answer]
    GEN --> CITE[Check citation labels and record trace]
    CITE --> UI[Answer and linked source cards]
```

1. The API embeds the question with `gemini-embedding-001` using `RETRIEVAL_QUERY`. Document embeddings use `RETRIEVAL_DOCUMENT`; both use 768 dimensions and separate cache keys.
2. **Vector** retrieval ranks chunks by cosine similarity. **Hybrid** also searches PostgreSQL full-text indexes using the `simple` and `english` text configurations. It combines the two rankings with reciprocal rank fusion, adding `1 / (60 + rank)` for each list in which a chunk appears. This helps find both semantic matches and exact terms such as exception names.
3. **Hybrid rerank** takes the hybrid candidate pool and uses `cross-encoder/ms-marco-MiniLM-L6-v2` to score question–chunk pairs. The CPU-bound model runs off the async event loop. If the reranker is unavailable, the application can fall back to hybrid results.
4. The selected strategy's evidence is checked against its abstention rule. When the threshold is not met, TraceHub returns an abstention without generating an answer. Thresholds are configuration values and should be evaluated against the indexed corpus.
5. Retrieved text is treated as untrusted source material. Suspicious instructions are flagged and source content is escaped before it is placed in the generation prompt. The answer streams to the UI with source labels such as `[S1]`. Citation verification checks whether labels refer to supplied sources; a valid label alone does not prove that every claim is supported.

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
Install Docker with Compose, Python 3.12 or 3.13, `uv`, Node.js, and Git first. Run these commands from the repository root. `make migrate` requires Make; without Make, run the migration using your PostgreSQL client against the running container.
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
uv run python -m app.ingest.pipeline --path ../corpus/Post-mortems-Analysis/anomaly_collection --repo cloud-postmortems --source-type postmortem --strategy structured
uv run python -m app.ingest.pipeline --path ../corpus/Post-mortems-Analysis/anomaly_collection --repo cloud-postmortems --source-type postmortem --strategy fixed
uv run python -m app.ingest.pipeline --path ../eval/fixtures --repo red-team-fixtures --strategy structured
uv run python -m app.ingest.pipeline --path ../eval/fixtures --repo red-team-fixtures --strategy fixed
```

---

## Verified Benchmarks & Evaluation (`docs/benchmarks.md`)

All metrics below reflect **real measured runs only** — zero fabricated numbers.
The matrix below describes the full comparison, which remains pending. Partial-corpus retrieval and live evaluation results are reported separately in [`docs/benchmarks.md`](docs/benchmarks.md); check that file for the measured scope and dates.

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
