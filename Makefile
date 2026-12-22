.PHONY: db-up db-down migrate api-dev web-dev ingest test lint eval-retrieval

POSTGRES_USER ?= tracehub
POSTGRES_DB ?= tracehub
INGEST_PATH ?= corpus/httpx
INGEST_REPO ?= httpx
INGEST_STRATEGY ?= structured

db-up:
	docker compose up -d --wait

db-down:
	docker compose down

migrate:
	docker compose exec -T db psql -U $(POSTGRES_USER) -d $(POSTGRES_DB) -v ON_ERROR_STOP=1 < backend/migrations/001_init.sql

api-dev:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

web-dev:
	cd web && npm run dev

ingest:
	cd backend && uv run python -m app.ingest.pipeline --path "$(INGEST_PATH)" --repo "$(INGEST_REPO)" --strategy "$(INGEST_STRATEGY)"

test:
	cd backend && uv run pytest

lint:
	cd backend && uv run ruff check .

eval-retrieval:
	cd backend && uv run python ../eval/run_retrieval_metrics.py
