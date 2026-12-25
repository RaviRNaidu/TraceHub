"""Cache-only product smoke checks and sequential, budgeted Groq Ragas evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import httpx  # noqa: E402
from psycopg import AsyncConnection  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingest.embeddings import make_embedding_cache_key  # noqa: E402
from app.llm.client import (  # noqa: E402
    LLMDoneEvent,
    OpenAICompatLLMClient,
    PostgresLLMCache,
    make_llm_cache_key,
)

OUT = ROOT / "eval/results/product_check.json"


def save(data):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


async def ask(client, item, strategy="structured", repo=None, top_k=3):
    response = await client.post(
        "http://127.0.0.1:8000/api/ask",
        json={
            "query": item["query"],
            "chunk_strategy": strategy,
            "strategy": "hybrid_rerank",
            "top_k": top_k,
            "filters": {"repo": repo} if repo else {},
        },
    )
    response.raise_for_status()
    events = {}
    for block in response.text.split("\n\n"):
        lines = block.splitlines()
        name = next((x[7:] for x in lines if x.startswith("event: ")), None)
        raw = next((x[6:] for x in lines if x.startswith("data: ")), None)
        if name and raw and name != "token":
            events[name] = json.loads(raw)
    if "error" in events or "done" not in events:
        raise RuntimeError(f"API failed for {item['id']}: {events.get('error', {})}")
    return events


async def main(args):
    s = get_settings()
    items = [
        json.loads(x) for x in (ROOT / "eval/gold_set.jsonl").read_text().splitlines() if x.strip()
    ]
    async with await AsyncConnection.connect(s.database_url) as conn:
        cached = []
        for item in items:
            key = make_embedding_cache_key(
                s.embed_model, s.embed_dim, "RETRIEVAL_QUERY", item["query"]
            )
            cur = await conn.execute("SELECT 1 FROM embedding_cache WHERE cache_key=%s", (key,))
            if await cur.fetchone():
                cached.append(item)
        await conn.commit()
        if args.preflight:
            for item in cached:
                print(item["id"], item["query"])
            return
        data = json.loads(OUT.read_text()) if OUT.exists() else {}
        async with httpx.AsyncClient(timeout=180) as client:
            health = await client.get("http://127.0.0.1:8000/api/health")
            health.raise_for_status()
            if not health.json()["database"]["connected"]:
                raise RuntimeError("Backend database health is degraded")
            if not health.json()["reranker"]["loaded"]:
                raise RuntimeError("System D requires loaded reranker")
            data["health"] = health.json()
            if args.smoke:
                specs = [
                    (
                        next(x for x in cached if x["id"] == "inc-01"),
                        "structured",
                        "cloud-postmortems",
                    ),
                    (next(x for x in cached if x["id"] == "exact-01"), "fixed", "httpx"),
                    (next(x for x in cached if x.get("expect_abstain")), "structured", None),
                ]
                data["smoke"] = []
                for item, strategy, repo in specs:
                    events = await ask(client, item, strategy, repo, top_k=5)
                    done = events["done"]
                    if item.get("expect_abstain"):
                        if not done["abstained"] or not done["answer_text"].strip():
                            raise RuntimeError("Unanswerable smoke check did not abstain cleanly")
                    else:
                        if done["abstained"] or "[S1]" not in done["answer_text"]:
                            raise RuntimeError("Answerable smoke check missing a cited answer")
                        if done["citation_valid_rate"] != 1.0:
                            raise RuntimeError("Smoke answer contains invalid citation IDs")
                        sources = events["sources"]["candidates"]
                        if not any(c["repo"] == repo for c in sources):
                            raise RuntimeError("Smoke sources do not match the requested repo")
                        if repo == "httpx" and not any(
                            c["rel_path"].startswith(("docs/", "httpx/")) for c in sources
                        ):
                            raise RuntimeError("httpx smoke sources have unexpected paths")
                    data["smoke"].append(
                        {
                            "id": item["id"],
                            "query": item["query"],
                            "chunk_strategy": strategy,
                            **events,
                        }
                    )
                    save(data)
                    print(item["id"], json.dumps(events["done"]), flush=True)
                    await asyncio.sleep(20)
                return
            selected_ids = {f"inc-{i:02}" for i in range(1, 9)} | {"exact-14", "exact-15"}
            selected = [x for x in cached if x["id"] in selected_ids]
            if len(selected) != 10:
                raise RuntimeError("Need 10 cached answerable queries")
            samples = data.setdefault("samples", [])
            for item in selected:
                if any(x["id"] == item["id"] for x in samples):
                    continue
                events = await ask(client, item)
                samples.append(
                    {
                        "id": item["id"],
                        "user_input": item["query"],
                        "reference": item["expected_answer"],
                        "retrieved_contexts": [
                            c["content"] for c in events["sources"]["candidates"]
                        ],
                        "response": events["done"]["answer_text"],
                        "done": events["done"],
                    }
                )
                save(data)
                print("collected", item["id"], "abstained", events["done"]["abstained"], flush=True)
                await asyncio.sleep(25)

        from langchain_core.outputs import Generation, LLMResult
        from ragas import SingleTurnSample
        from ragas.llms import BaseRagasLLM
        from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness
        from ragas.run_config import RunConfig

        class Judge(BaseRagasLLM):
            def __init__(self):
                super().__init__(run_config=RunConfig(max_retries=1, timeout=600))
                self.calls = 0
                self.last = 0.0
                self.window = []
                self.cache_store = PostgresLLMCache(conn)
                self.client = OpenAICompatLLMClient(
                    base_url=s.llm_base_url,
                    api_key=s.llm_api_key,
                    model=s.llm_model,
                    max_tokens=2200,
                    cache=self.cache_store,
                    max_retries=0,
                    timeout_seconds=90,
                )

            def generate_text(self, *a, **kw):
                raise RuntimeError("Use asynchronous scoring")

            def is_finished(self, response):
                return True

            async def agenerate_text(self, prompt, n=1, **kwargs):
                if n != 1:
                    raise RuntimeError("Multiple completions disabled for quota safety")
                messages = [{"role": "user", "content": prompt.to_string()}]
                key = make_llm_cache_key(s.llm_model, "ragas-0.4.4-product-v1", messages)
                hit = await self.cache_store.get(key)
                if hit:
                    return LLMResult(generations=[[Generation(text=hit.response_text)]])
                if self.calls >= 75:
                    raise RuntimeError("Stopped at 75 judge requests; resume using cache")
                # Serialize uncached requests below both RPM and TPM limits.
                estimated = len(prompt.to_string().encode()) // 3 + 2200
                if estimated > 7500:
                    raise RuntimeError("Judge prompt exceeds conservative 8K TPM budget")
                await asyncio.sleep(max(0, 7 - (time.monotonic() - self.last)))
                while True:
                    now = time.monotonic()
                    self.window = [(t, tokens) for t, tokens in self.window if now - t < 62]
                    if sum(tokens for _, tokens in self.window) + estimated <= 7500:
                        break
                    await asyncio.sleep(max(0.1, 62 - (now - self.window[0][0])))
                self.last = time.monotonic()
                self.calls += 1
                done = None
                async for event in self.client.stream_chat(
                    messages, prompt_version="ragas-0.4.4-product-v1"
                ):
                    if isinstance(event, LLMDoneEvent):
                        done = event
                if done is None or not done.text.strip():
                    raise RuntimeError("Empty judge completion")
                self.window.append(
                    (
                        time.monotonic(),
                        (done.prompt_tokens or estimated) + (done.completion_tokens or 2200),
                    )
                )
                await conn.commit()
                print("judge request", self.calls, flush=True)
                return LLMResult(generations=[[Generation(text=done.text)]])

        judge = Judge()
        metrics = [ContextPrecision(llm=judge), ContextRecall(llm=judge), Faithfulness(llm=judge)]
        for sample in samples:
            scores = sample.setdefault("scores", {})
            row = SingleTurnSample(
                **{
                    k: sample[k]
                    for k in ("user_input", "retrieved_contexts", "response", "reference")
                }
            )
            for metric in metrics:
                if metric.name in scores:
                    continue
                value = await metric.single_turn_ascore(row, timeout=900)
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite score: {sample['id']} {metric.name}")
                scores[metric.name] = value
                save(data)
                print(sample["id"], metric.name, value, flush=True)
        data["summary"] = {
            m.name: sum(x["scores"][m.name] for x in samples) / len(samples) for m in metrics
        }
        rates = [
            x["done"]["citation_valid_rate"]
            for x in samples
            if x["done"]["citation_valid_rate"] is not None
        ]
        data["summary"].update(
            n=len(samples),
            citation_scored_n=len(rates),
            citation_valid_pct=100 * sum(rates) / len(rates) if rates else None,
        )
        save(data)
        print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        OUT = ROOT / "eval/results/product_smoke.json"
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main(args))
