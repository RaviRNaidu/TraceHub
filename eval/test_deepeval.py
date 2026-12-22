"""DeepEval 4.3.7 CI regression gate for faithfulness and citation correctness.

Runs on main / workflow_dispatch only when an LLM evaluator key secret is configured:
    deepeval test run eval/test_deepeval.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.trace.store import verify_citations  # noqa: E402

FAITHFULNESS_THRESHOLD = 0.75
CITATION_VALID_THRESHOLD = 0.90
GOLD_SET_PATH = REPO_ROOT / "eval" / "gold_set.jsonl"
CI_SNAPSHOT_PATH = REPO_ROOT / "eval" / "results" / "deepeval_samples.json"


def _has_eval_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY") or os.getenv("DEEPEVAL_API_KEY"))


@pytest.mark.skipif(
    not _has_eval_key(),
    reason="DeepEval judge API key (OPENAI_API_KEY / DEEPEVAL_API_KEY) not configured.",
)
def test_deepeval_faithfulness_and_citation_gate() -> None:
    deepeval = pytest.importorskip("deepeval")
    metrics_mod = pytest.importorskip("deepeval.metrics")
    test_case_mod = pytest.importorskip("deepeval.test_case")

    if not CI_SNAPSHOT_PATH.exists():
        pytest.skip(
            f"No precomputed RAG output snapshot at {CI_SNAPSHOT_PATH}. "
            "Run eval/run_ragas.py or generate evaluation outputs before gating."
        )

    samples = json.loads(CI_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert samples, "DeepEval snapshot must not be empty."

    faithfulness = metrics_mod.FaithfulnessMetric(threshold=FAITHFULNESS_THRESHOLD)
    test_cases = []
    for sample in samples:
        contexts = list(sample["retrieved_contexts"])
        answer = str(sample["response"])

        # Deterministic citation validity assertion alongside LLM faithfulness judge.
        valid_rate, invalid_refs = verify_citations(answer, len(contexts), abstained=False)
        assert valid_rate is not None and valid_rate >= CITATION_VALID_THRESHOLD, (
            f"Citation validity {valid_rate} below {CITATION_VALID_THRESHOLD} "
            f"(invalid={invalid_refs})"
        )

        test_cases.append(
            test_case_mod.LLMTestCase(
                input=str(sample["user_input"]),
                actual_output=answer,
                retrieval_context=contexts,
                expected_output=sample.get("reference"),
            )
        )

    for tc in test_cases:
        deepeval.assert_test(tc, [faithfulness])
