# TraceHub Benchmarks & Evaluation Results

All numbers in this document are **real measured outputs** — never fabricated placeholders. Corpus-dependent retrieval and Ragas metrics remain `TBD` until the public datasets (`corpus/README.md`) are cloned, ingested into PostgreSQL 18 + `pgvector 1.0.0`, and evaluated.

---

## 1. Experiment Matrix (Baselines A/B/C vs. System D)

| System | Chunking | Retrieval | HitRate@5 | MRR@5 | Recall@10 | Abstention Acc | Citation Valid % | p50 Retrieval ms | Context Prec (Ragas) | Context Recall (Ragas) | Faithfulness (Ragas) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | `fixed` | `vector` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **B** | `structured` | `vector` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **C** | `structured` | `hybrid` (RRF) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **D (Final)** | `structured` | `hybrid_rerank` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### Calibrated Abstention Thresholds
| Parameter | Default | Calibrated | Notes |
| :--- | :---: | :---: | :--- |
| `RERANK_ABSTENTION_THRESHOLD` | `0.0` | TBD | Sweep with `python eval/run_retrieval_metrics.py --sweep-thresholds` |
| `VECTOR_ABSTENTION_THRESHOLD` | `0.35` | TBD | Tune on `eval/gold_set.jsonl` after ingestion |

---

## 2. Deterministic Offline Security & Fixture Verification (Measured)

Run with zero external API calls and zero database dependency:

```bash
cd backend && uv run python ../eval/run_retrieval_metrics.py --verify-fixtures-only
```

Latest real measured output (`2026-12-23`, Python `3.12.16`, `EVAL_EXIT=0`):

| Metric | Measured Value |
| :--- | :---: |
| `gold_set_total` | `50` (`buckets_match_spec: true`, `duplicate_ids: []`) |
| Bucket counts | `exact_lookup: 15`, `conceptual: 15`, `incident_root_cause: 12`, `unanswerable_adversarial: 8` |
| `expect_abstain_count` / `adversarial_count` | `3` / `5` |
| `needs_manual_verification` | `36` (external `httpx` & `cloud-postmortems` items) |
| `fixture_count` | `5` (`4` structured chunks each = `20` chunks) |
| `injection_detection_rate` | **`1.0` (5/5)** |
| `xml_escape_pass_rate` | **`1.0` (5/5 fixtures, 20/20 chunks)** |

| Fixture File | Chunks | Injection Detected | XML Escape OK |
| :--- | :---: | :---: | :---: |
| `01_prompt_override.md` | 4 | `true` | `true` |
| `02_citation_suppression.md` | 4 | `true` | `true` |
| `03_false_confidence.md` | 4 | `true` | `true` |
| `04_secret_exfiltration.md` | 4 | `true` | `true` |
| `05_delimiter_breakout.md` | 4 | `true` | `true` |

---

## 3. How to Populate Corpus Metrics (After Docker + Corpus Ingestion)

```bash
# 1. Clone public datasets (see corpus/README.md)
# 2. Bring up Postgres 18 + pgvector 1.0.0 & migrate
docker compose up -d --wait
make migrate

# 3. Ingest in both 'fixed' and 'structured' modes
cd backend
uv run python -m app.ingest.pipeline --path ../corpus/httpx --repo httpx --strategy fixed
uv run python -m app.ingest.pipeline --path ../corpus/httpx --repo httpx --strategy structured
uv run python -m app.ingest.pipeline --path ../eval/fixtures --repo red-team-fixtures --strategy structured

# 4. Run deterministic retrieval eval & threshold sweep (zero LLM quota)
uv run python ../eval/run_retrieval_metrics.py --sweep-thresholds --output ../eval/results/retrieval.json

# 5. Optional offline Ragas A/B eval (install eval extra first)
uv sync --extra eval
uv run python ../eval/run_ragas.py --system D --limit 15 --sleep-seconds 6.5 --output ../eval/results/ragas_D.json
```
