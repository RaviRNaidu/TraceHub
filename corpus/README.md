# TraceHub Public Corpus Directory

This directory stores downloaded **public, open-source** corpora for indexing. Contents (except this `README.md`) are git-ignored.

> **Privacy note:** Never place private, employer-confidential, or personal files in `corpus/`. Free-tier cloud APIs (e.g., Google AI Studio) may use submitted content to improve their services.

Target initial dataset size: **~300–500 files (~3,000–5,000 chunks)** so batched `gemini-embedding-001` ingestion completes cleanly inside free-tier quotas.

## Recommended Public Datasets

### 1. Cloud Incident Postmortems (`postmortem`)
```bash
git clone --depth 1 https://github.com/IntelligentDDS/Post-mortems-Analysis.git corpus/Post-mortems-Analysis
```
Contains 354 AWS, Azure, and GCP incident postmortems (2011–2021) for root-cause queries, service/provider filters, dates, and blast radius.

### 2. Engineering Docs & Source Code (`docs` + `code`)
Pick one focused open-source repository slice (~100–150 `.md` and `.py` files):

```bash
# Option A: encode/httpx (recommended — compact, clean exceptions & docs)
git clone --depth 1 https://github.com/encode/httpx.git corpus/httpx

# Option B: fastapi/fastapi (slice docs/ and core modules when ingesting)
git clone --depth 1 https://github.com/fastapi/fastapi.git corpus/fastapi
```

### 3. Optional Enrichment (`postmortem`)
```bash
git clone --depth 1 https://github.com/danluu/post-mortems.git corpus/danluu-post-mortems
git clone --depth 1 https://github.com/icco/postmortems.git corpus/icco-postmortems
```
Structured metadata index is also available at `https://postmortems.app/output/`.
