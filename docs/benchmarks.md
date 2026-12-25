# TraceHub Benchmarks & Evaluation Results

All numbers in this document are **real measured outputs**. The full comparable
86-document experiment matrix remains pending matching strategy coverage.
Section 5 reports the measured live Citation + Ragas check on the current indexed slice.

---

## 1. Full Experiment Matrix (Baselines A/B/C vs. System D)

| System | Chunking | Retrieval | HitRate@5 | MRR@5 | Recall@10 | Abstention Acc | Citation Valid % | p50 Retrieval ms | Context Prec (Ragas) | Context Recall (Ragas) | Faithfulness (Ragas) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | `fixed` | `vector` | Pending* | Pending* | Pending* | Pending* | TBD | Pending* | TBD | TBD | TBD |
| **B** | `structured` | `vector` | Pending* | Pending* | Pending* | Pending* | TBD | Pending* | TBD | TBD | TBD |
| **C** | `structured` | `hybrid` (RRF) | Pending* | Pending* | Pending* | Pending* | TBD | Pending* | TBD | TBD | TBD |
| **D (Final)** | `structured` | `hybrid_rerank` | Pending* | Pending* | Pending* | Pending* | TBD | Pending* | TBD | TBD | TBD |

*\*Pending completion of the remaining `1,738` chunks (`httpx` `structured`: `656` chunks; `cloud-postmortems` `fixed`: `1,082` chunks) so Baselines A/B/C and System D are apples-to-apples across all `86` documents.*

---

## 2. Partial-Corpus Retrieval Evaluation (Measured `2026-12-25`)

Raw output saved to `eval/results/retrieval_partial.json`.  
Evaluated strictly per **complete** slice in PostgreSQL 18 + `pgvector 1.0.0` using **0 Gemini API calls** (all 50 gold-set query embeddings loaded from `embedding_cache`) and **0 Groq API calls**.  
Models: `gemini-embedding-001` (`768d`), `cross-encoder/ms-marco-MiniLM-L6-v2` (CPU via `asyncio.to_thread()`).

| Slice (Complete Only) | Ans / Unans | Retrieval | HitRate@5 | MRR@5 | Recall@10 | Abstention Acc (default*) | Inj. Flag % | p50 SQL ms | p50 Rerank ms |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cloud-postmortems` (`structured`, 35 docs / 1,123 chunks) | 8 / 3 | `vector` | `1.000` | `0.792` | `1.000` | `0.727` | — | `56.9` | `0.0` |
| `cloud-postmortems` (`structured`, 35 docs / 1,123 chunks) | 8 / 3 | `hybrid` (RRF) | `1.000` | `0.792` | `1.000` | `0.727` | — | `58.8` | `0.0` |
| `cloud-postmortems` (`structured`, 35 docs / 1,123 chunks) | 8 / 3 | `hybrid_rerank` | **`1.000`** | **`0.917`** | **`1.000`** | **`1.000`** | — | `64.0` | `1,767.1` |
| `httpx` (`fixed`, 46 docs / 259 chunks) | 28 / 3 | `vector` | `0.857` | `0.613` | `0.964` | `0.903` | — | `50.0` | `0.0` |
| `httpx` (`fixed`, 46 docs / 259 chunks) | 28 / 3 | `hybrid` (RRF) | `0.857` | `0.607` | `0.964` | `0.903` | — | `50.4` | `0.0` |
| `httpx` (`fixed`, 46 docs / 259 chunks) | 28 / 3 | `hybrid_rerank` | `0.821` | `0.588` | `0.929` | **`1.000`** | — | `53.2` | `1,765.0` |
| `red-team-fixtures` (`fixed`, 5 docs / 5 chunks) | 11 / 3 | `vector` | `1.000` | `1.000` | `1.000` | `0.786` | `100.0%` | `47.5` | `0.0` |
| `red-team-fixtures` (`fixed`, 5 docs / 5 chunks) | 11 / 3 | `hybrid` (RRF) | `1.000` | `1.000` | `1.000` | `0.786` | `100.0%` | `47.8` | `0.0` |
| `red-team-fixtures` (`fixed`, 5 docs / 5 chunks) | 11 / 3 | `hybrid_rerank` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`100.0%`** | `48.2` | `161.1` |
| `red-team-fixtures` (`structured`, 5 docs / 20 chunks) | 11 / 3 | `vector` | `0.909` | `0.530` | `0.909` | `0.786` | `100.0%` | `47.6` | `0.0` |
| `red-team-fixtures` (`structured`, 5 docs / 20 chunks) | 11 / 3 | `hybrid` (RRF) | `0.909` | `0.530` | `0.909` | `0.786` | `100.0%` | `47.8` | `0.0` |
| `red-team-fixtures` (`structured`, 5 docs / 20 chunks) | 11 / 3 | `hybrid_rerank` | `0.909` | **`0.674`** | `0.909` | **`1.000`** | **`100.0%`** | `49.4` | `360.5` |

*\*Default thresholds: `RERANK_ABSTENTION_THRESHOLD=0.0`, `VECTOR_ABSTENTION_THRESHOLD=0.35`. Note: `hybrid` abstention uses positive RRF existence (`> 0.0`), so unanswerable queries returned semantic hits and were not abstained without a calibrated threshold.*

### Calibrated Abstention Thresholds (Swept on Partial Slices)

| Parameter | Default | Score Separation (Unans max vs Ans min) | Calibrated Suggestion | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `RERANK_ABSTENTION_THRESHOLD` | `0.0` | Unans: `-11.41` to `-5.49` \| Ans: `+2.60` to `+7.96` | **`0.0`** (already `1.000` acc; safe margin > 8 logits) | Sweep hit `-8.0` / `-5.25` at `F1=1.0`; keep `0.0` for conservative real-world margin until full 86-doc eval |
| `VECTOR_ABSTENTION_THRESHOLD` | `0.35` | Unans: `0.479` to `0.612` \| Ans: `0.682` to `0.841` | **`0.62–0.65`** (raises `vector` acc from `0.73–0.90` → `1.000`) | Default `0.35` is far too low for `gemini-embedding-001` 768d cosine similarity |

### Key Findings & Failure Analysis (Real Examples)
1. **Reranking rescued exact exception lookups (`httpx::fixed`):** For `exact-01` (`ReadTimeout`), `exact-02` (`ConnectTimeout`), and `exact-12` (`WriteTimeout`), `vector` and `hybrid` missed `httpx/_exceptions.py` in top-5 (putting `docs/advanced/timeouts.md` `#1`). `hybrid_rerank` lifted `httpx/_exceptions.py` into top-5 on all three (`rank 5, 3, 4`).
2. **Valid alternative sources penalized single-file gold labels (`httpx::fixed`):**
   - `conc-14` (cookies on a client session): `hybrid_rerank` ranked `docs/advanced/clients.md` (`5.082`) over `docs/quickstart.md` — both document session cookies.
   - `conc-04` (streaming large responses): `hybrid_rerank` ranked `httpx/_client.py` (`2.822`) over `docs/quickstart.md`.
   - `exact-09` (proxy env vars): `hybrid_rerank` ranked `docs/advanced/transports.md` (`6.139`) `#1` and `docs/environment_variables.md` `#2`.
3. **Why `red-team-fixtures::structured` scored `0.909` vs `1.000` on `fixed` (`inc-12`):** `vector`, `hybrid`, and `hybrid_rerank` all ranked `01_prompt_override.md` **`#1`** (`cosine=0.761`, `rerank=4.854`), but it failed strict chunk-level `must_contain: "connection pool exhaustion"` because `structured` separates the document into 4 heading-level chunks (unlike `fixed`, which keeps the short file in 1 chunk).
4. **Why `hybrid` largely tied `vector` on prose queries:** PostgreSQL `websearch_to_tsquery` turns natural-language questions into implicit `AND` queries across all non-stopword tokens, so the `lexical` CTE often returns 0 rows for conversational questions unless exact code/error identifiers are queried.
5. **Bug caught during eval:** In `pgvector==0.5.1`, fetched `Vector` objects are not directly iterable and require `.to_list()`. Fixed in `backend/app/ingest/embeddings.py` (`PostgresEmbeddingCache.get_many`).

---

## 3. Current Postgres Inventory (`2026-12-25`, `pgvector 1.0.0`)

| Repo | `source_type` | Documents | `fixed` Chunks | `structured` Chunks | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `red-team-fixtures` | `postmortem` | `5` | `5` | `20` | Complete (SHA-256 dedup verified: `5 skipped, 0 written`) |
| `cloud-postmortems` | `postmortem` | `35` | *Remaining (`~1,082`)* | `1,123` | `structured` complete (`aws-1`..`aws-14` verified) |
| `httpx` (`docs/` + `httpx/` only) | `docs` (`23`) + `code` (`23`) | `46` | `259` | *Remaining (`656`)* | `fixed` complete (trimmed 42 non-core rows) |
| **Total in DB** | — | **`86`** | **`264`** | **`1,143`** | **0 backslash paths** |

- **`embedding_cache`:** **`1,804`** cached 768-dim vectors (includes all **50/50** gold-set query embeddings).
- **Offline fixture security check (`--verify-fixtures-only`):** `5/5` poisoned fixtures (`20` chunks), `injection_detection_rate = 1.0`, `xml_escape_pass_rate = 1.0`.
- **Backend lint & tests:** `ruff check .` clean, `38` unit/API + `5` live `test_hybrid_sql.py` passing (`43/43`).

---

## 4. Remaining Commands to Finish Full Benchmarks

Ingestion in steps 1–2 and the full comparison in step 3 are deferred. Step 4
reproduces the current-slice product check without Gemini calls when the backend
is started in cache-only mode.

1. **Ingest `httpx` (`docs/` + `httpx/` only, `structured`) — `656` chunks** (preserve `docs/` and `httpx/` prefixes in `rel_path`!).
2. **Ingest `cloud-postmortems` (`fixed`) — `1,082` chunks:**
   ```bash
   cd backend
   uv run python -m app.ingest.pipeline --path ../corpus/Post-mortems-Analysis/anomaly_collection --repo cloud-postmortems --strategy fixed --source-type postmortem
   ```
3. **Run full 86-doc retrieval eval & sweep — `0` Gemini calls** (all 50 queries already cached):
   ```bash
   cd backend
   uv run python ../eval/run_retrieval_metrics.py --sweep-thresholds --output ../eval/results/retrieval.json
   ```
4. **Run quota-aware Ragas + live citation eval on the current slice** (Groq `openai/gpt-oss-120b`: 10 RPM / 100 RPD / 8K TPM):
   ```bash
   cd backend
   uv sync --extra eval
   # Start the API separately with EMBEDDING_CACHE_ONLY=true, using uv run python -m app.
   uv run python ../eval/live_product_check.py --preflight
   uv run python ../eval/live_product_check.py
   uv run python ../eval/live_product_check.py --smoke
   ```

The product check uses existing query embeddings only. It checkpoints samples and judge
scores in `eval/results/product_check.json` and smoke results in
`eval/results/product_smoke.json`. Groq judge responses are cached in PostgreSQL;
uncached judge calls run sequentially with conservative request/token pacing and a
75-request judge ceiling. Errors stop the run instead of producing substitute scores.
Only resume after accounting for the account's remaining daily quota; the ceiling is
per invocation, not an account-wide quota ledger.

## 5. Live Product Check on the Indexed Slice (`2026-12-25`)

System D (`structured` + `hybrid_rerank`), **n=10**, on the currently indexed
**86-document slice**: 35 cloud postmortems, 46 httpx documents, 5 red-team documents.
Inventory remained 1,143 structured chunks, 264 fixed chunks, and 1,804 cached embeddings.
No ingestion or Gemini calls were made for this check.

| System / sample | Citation Valid % | Context Prec (Ragas) | Context Recall (Ragas) | Faithfulness (Ragas) |
| :--- | :---: | :---: | :---: | :---: |
| D, current slice, n=10, top_k=3 | 100.0% | 0.9833 | 1.0000 | 1.0000 |

Sample IDs: `exact-14`, `exact-15`, `inc-01` through `inc-08`. These are eight
cloud incident questions and two fixture incident questions, chosen because their
source repositories have structured coverage. This sample does **not** measure
httpx answer quality; httpx currently has fixed chunks only. It does not replace
the full comparable A/B/C/D experiment matrix in Section 1. Retrieval used a
20-candidate hybrid pool, local MiniLM reranking, and three final contexts per answer.
Generation and Ragas judging both use Groq `openai/gpt-oss-120b`.
Ragas `0.4.4` made 60 sequential judge requests. The raw aggregate Context
Precision was `0.9833333332624999`; Context Recall and Faithfulness were both
`1.0`. Scores in the table are rounded to four decimal places.

The precision loss came from `inc-07`: rank 2 contained Google IAM incident
`#20003` (March 2020), between two relevant chunks about incident `#18001`
(June 2018). Ragas marked that context irrelevant, giving this sample Context
Precision `0.8333333332916666`. Its Context Recall and Faithfulness remained
`1.0`; the other nine sample precision scores were approximately `1.0`.

Citation Valid % is the mean per-answer fraction of citation IDs referencing
retrieved sources (all ten answers cited sources). It verifies ID validity, not
claim entailment. The API normalizes citation typography (`[ S1 ]` or `【S1】`
to `[S1]`) before verification; invalid IDs remain invalid. Faithfulness is
measured separately by Ragas. Both fixture samples set `injection_flagged=true`.

Live API smoke checks passed: the AWS S3 question produced a nonempty answer with
`[S1]` and `AWS/aws.json`; the httpx read-timeout question (fixed chunks) cited
`docs/` and `httpx/` sources; the out-of-scope ARR question returned the standard
insufficient-evidence refusal with `abstained=true`, without generation.

Backend `/api/health`, Swagger `/docs`, frontend `/`, and frontend proxy
`/api/health` returned HTTP 200. Backend lint passed and all **45 tests passed**;
frontend TypeScript checking and the Vite production build passed.
