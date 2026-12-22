CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    repo            TEXT NOT NULL,
    rel_path        TEXT NOT NULL,
    source_type     TEXT NOT NULL CHECK (source_type IN ('docs', 'code', 'postmortem')),
    title           TEXT,
    source_url      TEXT,
    sha256          TEXT NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo, rel_path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index         INT NOT NULL,
    chunk_strategy      TEXT NOT NULL CHECK (chunk_strategy IN ('fixed', 'structured')),
    content             TEXT NOT NULL,
    heading_path        TEXT,
    symbol_name         TEXT,
    start_line          INT,
    end_line            INT,
    token_count         INT NOT NULL,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding           vector(768) NOT NULL,
    search_vec_simple   tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(heading_path, '') || ' ' || coalesce(symbol_name, '') || ' ' || content)
    ) STORED,
    search_vec_en       tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(heading_path, '') || ' ' || content)
    ) STORED,
    UNIQUE (document_id, chunk_strategy, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_simple ON chunks USING gin (search_vec_simple);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_en     ON chunks USING gin (search_vec_en);
CREATE INDEX IF NOT EXISTS idx_chunks_strategy   ON chunks (chunk_strategy, document_id);
CREATE INDEX IF NOT EXISTS idx_documents_type    ON documents (source_type, repo);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_label    TEXT NOT NULL,
    strategy        TEXT NOT NULL CHECK (strategy IN ('fixed', 'structured')),
    status          TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    files_scanned   INT NOT NULL DEFAULT 0,
    files_skipped   INT NOT NULL DEFAULT 0,
    chunks_written  INT NOT NULL DEFAULT 0,
    error_message   TEXT,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS query_traces (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text          TEXT NOT NULL,
    strategy            TEXT NOT NULL CHECK (strategy IN ('vector', 'hybrid', 'hybrid_rerank')),
    chunk_strategy      TEXT NOT NULL DEFAULT 'structured' CHECK (chunk_strategy IN ('fixed', 'structured')),
    filters             JSONB NOT NULL DEFAULT '{}'::jsonb,
    retrieval_ms        REAL NOT NULL,
    rerank_ms           REAL NOT NULL DEFAULT 0,
    generation_ms       REAL NOT NULL DEFAULT 0,
    total_ms            REAL NOT NULL,
    abstained           BOOLEAN NOT NULL DEFAULT false,
    cache_hit           BOOLEAN NOT NULL DEFAULT false,
    injection_flagged   BOOLEAN NOT NULL DEFAULT false,
    citation_valid_rate REAL,
    invalid_citations   JSONB NOT NULL DEFAULT '[]'::jsonb,
    prompt_tokens       INT,
    completion_tokens   INT,
    model_name          TEXT,
    candidates          JSONB NOT NULL DEFAULT '[]'::jsonb,
    answer_text         TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_traces_created ON query_traces (created_at DESC);

CREATE TABLE IF NOT EXISTS embedding_cache (
    cache_key       TEXT PRIMARY KEY,
    embed_model     TEXT NOT NULL,
    embed_dim       INT NOT NULL,
    task_type       TEXT NOT NULL,
    embedding       vector(768) NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key         TEXT PRIMARY KEY,
    model_name        TEXT NOT NULL,
    response_text     TEXT NOT NULL,
    prompt_tokens     INT,
    completion_tokens INT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
