import { SpotlightCard } from "../components/ui/Glass";
import { type FormEvent, useState } from "react";
import {
  type CandidateChunk,
  type ChunkStrategy,
  type CompareResponse,
  type SourceType,
  postCompare,
} from "../api/client";
import { SourceCard } from "../components/SourceCard";

type DeltaBadge = {
  label: string;
  tone: "up" | "down" | "lexical" | "vector" | "neutral";
};

function computeDeltaBadge(
  strategy: "vector" | "hybrid" | "hybrid_rerank",
  candidate: CandidateChunk,
  rank: number,
  vectorRanks: Map<string, number>,
  hybridRanks: Map<string, number>,
): DeltaBadge | null {
  if (strategy === "vector") {
    return null;
  }

  if (strategy === "hybrid") {
    const prevRank = vectorRanks.get(candidate.id);
    if (prevRank === undefined && candidate.lexical_rank !== null) {
      return { label: "Lexical-only hit", tone: "lexical" };
    }
    if (candidate.lexical_rank === null && candidate.vector_rank !== null) {
      return { label: "Vector-only hit", tone: "vector" };
    }
    if (prevRank !== undefined && prevRank !== rank) {
      const movedUp = prevRank > rank;
      return {
        label: `${movedUp ? "↑" : "↓"} #${prevRank} → #${rank}`,
        tone: movedUp ? "up" : "down",
      };
    }
    return { label: "same rank", tone: "neutral" };
  }

  const prevRank = hybridRanks.get(candidate.id);
  if (prevRank !== undefined && prevRank !== rank) {
    const movedUp = prevRank > rank;
    return {
      label: `${movedUp ? "↑" : "↓"} RRF #${prevRank} → #${rank}`,
      tone: movedUp ? "up" : "down",
    };
  }
  return prevRank !== undefined ? { label: "same as RRF", tone: "neutral" } : null;
}

export function ComparePage() {
  const [query, setQuery] = useState("");
  const [chunkStrategy, setChunkStrategy] = useState<ChunkStrategy>("structured");
  const [sourceType, setSourceType] = useState<SourceType | "">("");
  const [topK, setTopK] = useState(5);
  const [data, setData] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setErrorMsg("Enter at least 2 characters.");
      return;
    }

    setLoading(true);
    setErrorMsg(null);
    try {
      const resp = await postCompare({
        query: trimmed,
        chunk_strategy: chunkStrategy,
        top_k: topK,
        filters: {
          source_type: sourceType || null,
          repo: null,
        },
      });
      setData(resp);
    } catch (err) {
      setErrorMsg((err as Error).message || "Comparison failed.");
    } finally {
      setLoading(false);
    }
  };

  const vectorRanks = new Map<string, number>();
  const hybridRanks = new Map<string, number>();
  if (data) {
    data.results.vector.candidates.forEach((c, idx) => vectorRanks.set(c.id, idx + 1));
    data.results.hybrid.candidates.forEach((c, idx) => hybridRanks.set(c.id, idx + 1));
  }

  const columns: Array<{
    key: "vector" | "hybrid" | "hybrid_rerank";
    title: string;
    subtitle: string;
  }> = [
    { key: "vector", title: "Vector-Only", subtitle: "pgvector HNSW cosine" },
    { key: "hybrid", title: "Hybrid RRF (k=60)", subtitle: "tsvector + vector fused" },
    {
      key: "hybrid_rerank",
      title: "Hybrid + Rerank",
      subtitle: "ms-marco-MiniLM-L6-v2",
    },
  ];

  return (
    <div className="space-y-5">
      <form
        onSubmit={handleSubmit}
        className="glass-panel p-4"
      >
        <div className="mb-2 flex items-center justify-between gap-2">
          <p className="text-xs text-slate-400">
            Runs all 3 retrieval stages from a <strong className="text-slate-200">single</strong>{" "}
            query embedding call — <span className="text-emerald-300">zero LLM quota spent</span>.
          </p>
        </div>
        <div className="flex flex-col gap-3 md:flex-row">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Compare retrieval rankings (e.g. ERR_CONN_REFUSED_5432 retry backoff)..."
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
          />
          <button
            type="submit"
            disabled={loading}
            className="rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? "Comparing..." : "Compare Stages"}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-slate-300">
          <label className="flex items-center gap-1.5">
            <span className="text-slate-400">Chunks</span>
            <select
              value={chunkStrategy}
              onChange={(e) => setChunkStrategy(e.target.value as ChunkStrategy)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            >
              <option value="structured">structured</option>
              <option value="fixed">fixed</option>
            </select>
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-slate-400">Type</span>
            <select
              value={sourceType}
              onChange={(e) => setSourceType(e.target.value as SourceType | "")}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            >
              <option value="">all</option>
              <option value="docs">docs</option>
              <option value="code">code</option>
              <option value="postmortem">postmortem</option>
            </select>
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-slate-400">top_k</span>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            >
              {[5, 10, 15].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>

          {data && (
            <span className="ml-auto rounded border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
              embed {data.embed_ms.toFixed(1)} ms
            </span>
          )}
        </div>
      </form>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {!data ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-500">
          Run a query to inspect side-by-side rank deltas across Vector-Only, Hybrid RRF, and Hybrid
          + Cross-Encoder Reranking.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
          {columns.map(({ key, title, subtitle }) => {
            const stage = data.results[key];
            return (
              <SpotlightCard
                key={key}
                className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/40 p-3.5"
              >
                <header className="flex items-start justify-between gap-2 border-b border-slate-800 pb-2.5">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">{title}</h2>
                    <p className="font-mono text-[11px] text-slate-400">{subtitle}</p>
                  </div>
                  <div className="text-right font-mono text-[11px] text-slate-300">
                    <div>sql {stage.latency_ms.toFixed(1)} ms</div>
                    {stage.rerank_ms > 0 && (
                      <div className="text-emerald-300">
                        rerank {stage.rerank_ms.toFixed(1)} ms
                      </div>
                    )}
                  </div>
                </header>

                {stage.candidates.length === 0 ? (
                  <p className="py-6 text-center text-xs text-slate-500">No matching chunks.</p>
                ) : (
                  stage.candidates.map((candidate, idx) => (
                    <SourceCard
                      key={`${key}-${candidate.id}`}
                      candidate={candidate}
                      rankIndex={idx + 1}
                      compact
                      deltaBadge={computeDeltaBadge(
                        key,
                        candidate,
                        idx + 1,
                        vectorRanks,
                        hybridRanks,
                      )}
                    />
                  ))
                )}
              </SpotlightCard>
            );
          })}
        </div>
      )}
    </div>
  );
}
