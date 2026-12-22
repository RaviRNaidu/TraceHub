"""Offline Ragas 0.4.4 A/B evaluation runner (rate-limit paced, cache-aware).

Usage (from backend/ after installing optional eval extra: ``uv sync --extra eval``):
    uv run python ../eval/run_ragas.py --system D --limit 15 --sleep-seconds 6.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

SYSTEM_MAP: dict[str, tuple[str, str]] = {
    "A": ("fixed", "vector"),
    "B": ("structured", "vector"),
    "C": ("structured", "hybrid"),
    "D": ("structured", "hybrid_rerank"),
}


def _load_gold_items(gold_path: Path, *, limit: int | None, include_unverified: bool) -> list[dict]:
    rows: list[dict[str, Any]] = []
    for raw_line in gold_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if item.get("expect_abstain"):
            continue
        if not include_unverified and item.get("needs_verification"):
            continue
        rows.append(item)
    return rows[:limit] if limit is not None else rows


async def _collect_samples(
    items: list[dict[str, Any]],
    chunk_strategy: str,
    retrieval_strategy: str,
    sleep_seconds: float,
) -> list[dict[str, Any]]:
    from pgvector.psycopg import register_vector_async
    from psycopg import AsyncConnection

    from app.config import get_settings
    from app.ingest.embeddings import GeminiEmbeddingClient, PostgresEmbeddingCache
    from app.llm.client import LLMDoneEvent, OpenAICompatLLMClient, PostgresLLMCache
    from app.schemas import SearchFilters
    from app.search.guard import PROMPT_VERSION, build_messages, tag_injection_candidates
    from app.search.reranker import CrossEncoderReranker
    from app.search.retriever import PostgresRetriever, assign_citation_labels

    settings = get_settings()
    reranker = None
    if retrieval_strategy == "hybrid_rerank":
        reranker = CrossEncoderReranker(model_name=settings.rerank_model)
        await reranker.load()

    samples: list[dict[str, Any]] = []
    async with await AsyncConnection.connect(settings.database_url) as conn:
        await register_vector_async(conn)
        embed_client = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key,
            model=settings.embed_model,
            output_dim=settings.embed_dim,
            batch_size=settings.embed_batch_size,
            cache=PostgresEmbeddingCache(conn),
        )
        llm_client = OpenAICompatLLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
            cache_enabled=settings.llm_cache_enabled,
            cache=PostgresLLMCache(conn),
        )
        retriever = PostgresRetriever(conn)
        filters = SearchFilters()

        for idx, item in enumerate(items, start=1):
            query = str(item["query"])
            emb = await embed_client.embed_query(query)
            if retrieval_strategy == "vector":
                candidates = await retriever.search_vector(
                    emb, chunk_strategy=chunk_strategy, filters=filters, top_n=5  # type: ignore[arg-type]
                )
            elif retrieval_strategy == "hybrid":
                candidates = await retriever.search_hybrid(
                    query, emb, chunk_strategy=chunk_strategy, filters=filters, top_n=5  # type: ignore[arg-type]
                )
            else:
                assert reranker is not None
                pool = await retriever.search_hybrid(
                    query, emb, chunk_strategy=chunk_strategy, filters=filters, top_n=20  # type: ignore[arg-type]
                )
                candidates = await reranker.rerank(query, pool, top_k=5)

            tagged, _ = tag_injection_candidates(candidates)
            labeled = assign_citation_labels(tagged)
            messages = build_messages(query, labeled)

            done_event: LLMDoneEvent | None = None
            async for ev in llm_client.stream_chat(messages, prompt_version=PROMPT_VERSION):
                if isinstance(ev, LLMDoneEvent):
                    done_event = ev
            await conn.commit()

            answer = done_event.text if done_event is not None else ""
            cache_hit = done_event.cache_hit if done_event is not None else False
            samples.append(
                {
                    "user_input": query,
                    "retrieved_contexts": [c.content for c in labeled],
                    "response": answer,
                    "reference": str(item["expected_answer"]),
                }
            )
            print(f"[{idx}/{len(items)}] collected id={item['id']} cache_hit={cache_hit}")
            if not cache_hit and sleep_seconds > 0 and idx < len(items):
                await asyncio.sleep(sleep_seconds)

    return samples


def _run_ragas_score(samples: list[dict[str, Any]], *, output_path: Path | None) -> int:
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from ragas import evaluate  # type: ignore[import-not-found]
        from ragas.metrics import (  # type: ignore[import-not-found]
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        print(
            "Ragas eval dependencies are not installed. Run:\n"
            "  cd backend && uv sync --extra eval\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        return 2

    dataset = Dataset.from_list(samples)
    result = evaluate(
        dataset=dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    )
    summary = {k: float(v) for k, v in result.items()} if isinstance(result, dict) else str(result)
    text = json.dumps(summary, indent=2)
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline Ragas 0.4.4 A/B evaluation.")
    parser.add_argument("--system", choices=("A", "B", "C", "D"), default="D")
    parser.add_argument("--gold-set", type=Path, default=REPO_ROOT / "eval" / "gold_set.jsonl")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--sleep-seconds", type=float, default=6.5)
    parser.add_argument("--include-unverified", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    chunk_strategy, retrieval_strategy = SYSTEM_MAP[args.system]
    items = _load_gold_items(
        args.gold_set,
        limit=args.limit,
        include_unverified=args.include_unverified,
    )
    if not items:
        print(
            "No verified answerable items found in gold_set.jsonl. "
            "Verify expected_sources or pass --include-unverified.",
            file=sys.stderr,
        )
        return 1

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    samples = asyncio.run(
        _collect_samples(items, chunk_strategy, retrieval_strategy, args.sleep_seconds)
    )
    return _run_ragas_score(samples, output_path=args.output)


if __name__ == "__main__":
    raise SystemExit(main())
