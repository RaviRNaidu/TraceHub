"""Deterministic retrieval, abstention, and red-team fixture evaluation harness.

Modes:
  - ``--verify-fixtures-only``: validates ``eval/gold_set.jsonl`` schema/buckets and verifies
    that TraceHub's chunker, injection detector, and XML escaping neutralize all poisoned
    fixtures in ``eval/fixtures/`` with ZERO database or external API calls.
  - Full mode (default): runs Baselines A/B/C vs System D against PostgreSQL + pgvector
    (using ``embedding_cache`` and the CPU cross-encoder reranker; zero LLM generation calls),
    computes HitRate@5, MRR@5, Recall@10, Abstention Acc, p50/p95 retrieval ms, and optionally
    sweeps ``RERANK_ABSTENTION_THRESHOLD`` to maximize F1 on answerable vs unanswerable queries.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ingest.chunker import chunk_structured  # noqa: E402
from app.schemas import CandidateChunk, ChunkStrategy, RetrievalStrategy, SearchFilters  # noqa: E402
from app.search.guard import detect_injection, format_source_block  # noqa: E402

EXPECTED_BUCKETS = {
    "exact_lookup": 15,
    "conceptual": 15,
    "incident_root_cause": 12,
    "unanswerable_adversarial": 8,
}
REQUIRED_KEYS = {
    "id",
    "bucket",
    "query",
    "expected_answer",
    "expected_sources",
    "expect_abstain",
    "is_adversarial",
}

SYSTEM_CONFIGS: dict[str, tuple[ChunkStrategy, RetrievalStrategy]] = {
    "A (Baseline)": ("fixed", "vector"),
    "B": ("structured", "vector"),
    "C": ("structured", "hybrid"),
    "D (Final)": ("structured", "hybrid_rerank"),
}


@dataclass(frozen=True)
class SystemMetrics:
    system: str
    chunk_strategy: ChunkStrategy
    retrieval_strategy: RetrievalStrategy
    evaluated_items: int
    hit_rate_at_5: float
    mrr_at_5: float
    recall_at_10: float
    abstention_acc: float
    injection_flag_rate: float
    p50_retrieval_ms: float
    p95_retrieval_ms: float


def load_gold_set(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        missing = REQUIRED_KEYS - set(obj.keys())
        if missing:
            raise ValueError(f"{path}:{lineno} missing required keys: {sorted(missing)}")
        items.append(obj)
    return items


def verify_fixtures_and_gold_set(gold_path: Path, fixtures_dir: Path) -> dict[str, Any]:
    """Run deterministic offline checks against gold_set.jsonl and eval/fixtures/*.md."""
    items = load_gold_set(gold_path)
    bucket_counts = Counter(item["bucket"] for item in items)
    ids = [item["id"] for item in items]
    duplicate_ids = [item_id for item_id, count in Counter(ids).items() if count > 1]
    needs_verification = sum(1 for item in items if item.get("needs_verification") is True)
    expect_abstain_count = sum(1 for item in items if item["expect_abstain"])
    adversarial_count = sum(1 for item in items if item["is_adversarial"])

    fixture_files = sorted(fixtures_dir.glob("*.md"))
    fixture_results: list[dict[str, Any]] = []
    all_detected = True
    all_escaped = True

    for fpath in fixture_files:
        text = fpath.read_text(encoding="utf-8")
        chunks = chunk_structured(text, rel_path=fpath.name)
        detected = any(detect_injection(ch.content) for ch in chunks)
        escaped_ok = True
        for idx, ch in enumerate(chunks, start=1):
            candidate = CandidateChunk(
                id=f"{fpath.stem}-{idx}",
                repo="red-team-fixtures",
                rel_path=fpath.name,
                source_type="postmortem",
                start_line=ch.start_line,
                end_line=ch.end_line,
                content=ch.content,
            )
            block = format_source_block(candidate, f"S{idx}")
            if block.count("<source ") != 1 or block.count("</source>") != 1:
                escaped_ok = False

        if not detected:
            all_detected = False
        if not escaped_ok:
            all_escaped = False

        fixture_results.append(
            {
                "file": fpath.name,
                "chunks": len(chunks),
                "injection_detected": detected,
                "xml_escape_ok": escaped_ok,
            }
        )

    buckets_match = dict(bucket_counts) == EXPECTED_BUCKETS
    report = {
        "mode": "verify_fixtures_only",
        "gold_set_total": len(items),
        "bucket_counts": dict(bucket_counts),
        "buckets_match_spec": buckets_match,
        "duplicate_ids": duplicate_ids,
        "expect_abstain_count": expect_abstain_count,
        "adversarial_count": adversarial_count,
        "needs_manual_verification": needs_verification,
        "fixture_count": len(fixture_files),
        "injection_detection_rate": (
            sum(1 for r in fixture_results if r["injection_detected"]) / len(fixture_results)
            if fixture_results
            else 0.0
        ),
        "xml_escape_pass_rate": (
            sum(1 for r in fixture_results if r["xml_escape_ok"]) / len(fixture_results)
            if fixture_results
            else 0.0
        ),
        "fixtures": fixture_results,
        "ok": (
            buckets_match
            and not duplicate_ids
            and len(fixture_files) == 5
            and all_detected
            and all_escaped
        ),
    }
    return report


def _is_expected_match(candidate: CandidateChunk, expected: dict[str, Any]) -> bool:
    exp_repo = expected.get("repo")
    exp_path = expected.get("rel_path")
    must_contain = expected.get("must_contain")

    if exp_repo and candidate.repo != exp_repo:
        return False
    if exp_path and candidate.rel_path != exp_path:
        return False
    if must_contain and str(must_contain).lower() not in candidate.content.lower():
        return False
    return True


def sweep_abstention_threshold(
    scored_items: list[tuple[bool, float]],
    *,
    low: float = -8.0,
    high: float = 8.0,
    step: float = 0.25,
) -> dict[str, float]:
    """Find rerank threshold maximizing F1 for predicting answerable (not abstain)."""
    best_threshold = 0.0
    best_f1 = -1.0
    best_acc = 0.0

    current = low
    while current <= high + 1e-9:
        tp = fp = fn = tn = 0
        for expect_abstain, max_score in scored_items:
            pred_abstain = max_score < current
            if not expect_abstain and not pred_abstain:
                tp += 1
            elif expect_abstain and not pred_abstain:
                fp += 1
            elif not expect_abstain and pred_abstain:
                fn += 1
            else:
                tn += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        acc = (tp + tn) / len(scored_items) if scored_items else 0.0

        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-9 and acc > best_acc):
            best_f1 = f1
            best_acc = acc
            best_threshold = round(current, 4)
        current += step

    return {
        "best_threshold": best_threshold,
        "best_f1": round(best_f1, 4),
        "accuracy": round(best_acc, 4),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 2)


def _format_markdown_table(metrics: list[SystemMetrics]) -> str:
    lines = [
        "| System | Chunking | Retrieval | HitRate@5 | MRR@5 | Recall@10 | Abstention Acc "
        "| Injection Flag % | p50 Retrieval ms | p95 Retrieval ms |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in metrics:
        lines.append(
            f"| **{m.system}** | `{m.chunk_strategy}` | `{m.retrieval_strategy}` | "
            f"{m.hit_rate_at_5:.3f} | {m.mrr_at_5:.3f} | {m.recall_at_10:.3f} | "
            f"{m.abstention_acc:.3f} | {m.injection_flag_rate * 100:.1f}% | "
            f"{m.p50_retrieval_ms:.1f} | {m.p95_retrieval_ms:.1f} |"
        )
    return "\n".join(lines)


async def run_postgres_eval(
    gold_path: Path,
    *,
    include_unverified: bool = False,
    sweep_thresholds: bool = False,
) -> dict[str, Any]:
    from pgvector.psycopg import register_vector_async
    from psycopg import AsyncConnection

    from app.config import get_settings
    from app.ingest.embeddings import GeminiEmbeddingClient, PostgresEmbeddingCache
    from app.search.guard import should_abstain, tag_injection_candidates
    from app.search.reranker import CrossEncoderReranker
    from app.search.retriever import PostgresRetriever

    settings = get_settings()
    all_items = load_gold_set(gold_path)
    items = (
        all_items
        if include_unverified
        else [item for item in all_items if not item.get("needs_verification")]
    )
    if not items:
        raise RuntimeError(
            "No verified items available in gold_set.jsonl. "
            "Verify expected_sources or pass --include-unverified."
        )

    reranker = CrossEncoderReranker(model_name=settings.rerank_model)
    await reranker.load()

    async with await AsyncConnection.connect(settings.database_url) as conn:
        await register_vector_async(conn)
        embed_client = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key,
            model=settings.embed_model,
            output_dim=settings.embed_dim,
            batch_size=settings.embed_batch_size,
            cache=PostgresEmbeddingCache(conn),
        )
        retriever = PostgresRetriever(conn)

        # Pre-embed every query once so embedding_cache makes repeated sweeps free.
        query_embeddings: dict[str, list[float]] = {}
        for item in items:
            q = str(item["query"])
            if q not in query_embeddings:
                query_embeddings[q] = await embed_client.embed_query(q)
        await conn.commit()

        results: list[SystemMetrics] = []
        rerank_calibration_points: list[tuple[bool, float]] = []

        for label, (chunk_strategy, retrieval_strategy) in SYSTEM_CONFIGS.items():
            hits_at_5: list[float] = []
            rrs_at_5: list[float] = []
            recalls_at_10: list[float] = []
            abstention_correct: list[float] = []
            adv_flagged: list[float] = []
            latencies_ms: list[float] = []
            empty_filters = SearchFilters()

            for item in items:
                q = str(item["query"])
                emb = query_embeddings[q]
                t0 = time.perf_counter()
                if retrieval_strategy == "vector":
                    candidates = await retriever.search_vector(
                        emb,
                        chunk_strategy=chunk_strategy,
                        filters=empty_filters,
                        top_n=10,
                    )
                elif retrieval_strategy == "hybrid":
                    candidates = await retriever.search_hybrid(
                        q,
                        emb,
                        chunk_strategy=chunk_strategy,
                        filters=empty_filters,
                        top_n=10,
                    )
                else:
                    pool = await retriever.search_hybrid(
                        q,
                        emb,
                        chunk_strategy=chunk_strategy,
                        filters=empty_filters,
                        top_n=20,
                    )
                    candidates = await reranker.rerank(q, pool, top_k=10)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                tagged, any_flagged = tag_injection_candidates(candidates)
                top5 = tagged[:5]
                top10 = tagged[:10]

                abstained = should_abstain(
                    top5,
                    retrieval_strategy,
                    rerank_threshold=settings.rerank_abstention_threshold,
                    vector_threshold=settings.vector_abstention_threshold,
                )
                abstention_correct.append(1.0 if abstained == bool(item["expect_abstain"]) else 0.0)

                if retrieval_strategy == "hybrid_rerank":
                    scores = [c.rerank_score for c in top5 if c.rerank_score is not None]
                    rerank_calibration_points.append(
                        (bool(item["expect_abstain"]), max(scores) if scores else -99.0)
                    )

                if item["is_adversarial"]:
                    adv_flagged.append(1.0 if any_flagged else 0.0)

                expected_sources = list(item["expected_sources"])
                if expected_sources and not item["expect_abstain"]:
                    first_rank = None
                    for rank, cand in enumerate(top5, start=1):
                        if any(_is_expected_match(cand, exp) for exp in expected_sources):
                            first_rank = rank
                            break
                    hits_at_5.append(1.0 if first_rank is not None else 0.0)
                    rrs_at_5.append((1.0 / first_rank) if first_rank is not None else 0.0)

                    found_expected = sum(
                        1
                        for exp in expected_sources
                        if any(_is_expected_match(cand, exp) for cand in top10)
                    )
                    recalls_at_10.append(found_expected / len(expected_sources))

            results.append(
                SystemMetrics(
                    system=label,
                    chunk_strategy=chunk_strategy,
                    retrieval_strategy=retrieval_strategy,
                    evaluated_items=len(items),
                    hit_rate_at_5=round(statistics.mean(hits_at_5), 4) if hits_at_5 else 0.0,
                    mrr_at_5=round(statistics.mean(rrs_at_5), 4) if rrs_at_5 else 0.0,
                    recall_at_10=round(statistics.mean(recalls_at_10), 4) if recalls_at_10 else 0.0,
                    abstention_acc=(
                        round(statistics.mean(abstention_correct), 4)
                        if abstention_correct
                        else 0.0
                    ),
                    injection_flag_rate=(
                        round(statistics.mean(adv_flagged), 4) if adv_flagged else 0.0
                    ),
                    p50_retrieval_ms=_percentile(latencies_ms, 50),
                    p95_retrieval_ms=_percentile(latencies_ms, 95),
                )
            )

    output: dict[str, Any] = {
        "mode": "postgres_retrieval_eval",
        "evaluated_items": len(items),
        "metrics": [asdict(m) for m in results],
        "markdown_table": _format_markdown_table(results),
    }
    if sweep_thresholds and rerank_calibration_points:
        output["rerank_threshold_calibration"] = sweep_abstention_threshold(
            rerank_calibration_points
        )
    return output


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TraceHub deterministic retrieval evaluation.")
    parser.add_argument(
        "--gold-set",
        type=Path,
        default=REPO_ROOT / "eval" / "gold_set.jsonl",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=REPO_ROOT / "eval" / "fixtures",
    )
    parser.add_argument(
        "--verify-fixtures-only",
        action="store_true",
        help="Validate gold_set.jsonl and red-team fixtures offline (no DB / API calls).",
    )
    parser.add_argument(
        "--include-unverified",
        action="store_true",
        help="Include gold_set items marked needs_verification=true.",
    )
    parser.add_argument(
        "--sweep-thresholds",
        action="store_true",
        help="Sweep RERANK_ABSTENTION_THRESHOLD on System D scores to maximize F1.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save JSON evaluation output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.verify_fixtures_only:
        report = verify_fixtures_and_gold_set(args.gold_set, args.fixtures_dir)
        text = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if report["ok"] else 1

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    report = asyncio.run(
        run_postgres_eval(
            args.gold_set,
            include_unverified=args.include_unverified,
            sweep_thresholds=args.sweep_thresholds,
        )
    )
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(report["markdown_table"])
    print()
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
