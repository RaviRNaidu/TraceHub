import { useCallback, useEffect, useState } from "react";
import {
  type TraceDetail,
  type TraceSummary,
  fetchTraceDetail,
  fetchTraces,
} from "../api/client";
import { LatencyBar } from "../components/LatencyBar";
import { SourceCard } from "../components/SourceCard";

type TraceFilter = "all" | "abstained" | "injection";

export function TracesPage() {
  const [filter, setFilter] = useState<TraceFilter>("all");
  const [items, setItems] = useState<TraceSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<TraceDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const loadList = useCallback(async (activeFilter: TraceFilter) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const resp = await fetchTraces({
        limit: 25,
        offset: 0,
        abstained: activeFilter === "abstained" ? true : null,
        injection_flagged: activeFilter === "injection" ? true : null,
      });
      setItems(resp.items);
      setTotal(resp.total);
    } catch (err) {
      setErrorMsg((err as Error).message || "Failed to load traces.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadList(filter);
  }, [filter, loadList]);

  const handleSelectRow = async (traceId: string) => {
    if (selectedId === traceId) {
      setSelectedId(null);
      setDetail(null);
      return;
    }
    setSelectedId(traceId);
    setDetailLoading(true);
    setErrorMsg(null);
    try {
      const fetched = await fetchTraceDetail(traceId);
      setDetail(fetched);
    } catch (err) {
      setErrorMsg((err as Error).message || "Failed to load trace details.");
    } finally {
      setDetailLoading(false);
    }
  };

  const filters: Array<{ key: TraceFilter; label: string }> = [
    { key: "all", label: "All" },
    { key: "abstained", label: "Abstained" },
    { key: "injection", label: "Injection Flagged" },
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {filters.map((item) => (
            <button
              key={item.key}
              type="button"
              onClick={() => {
                setFilter(item.key);
                setSelectedId(null);
                setDetail(null);
              }}
              className={[
                "rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors",
                filter === item.key
                  ? "border-cyan-500/60 bg-cyan-500/15 text-cyan-300"
                  : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200",
              ].join(" ")}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <span className="font-mono text-xs text-slate-400">{total} total</span>
          <button
            type="button"
            onClick={() => void loadList(filter)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:border-slate-500"
          >
            Refresh
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/50">
        <table className="w-full min-w-[780px] text-left text-xs">
          <thead className="border-b border-slate-800 bg-slate-950/70 font-mono text-[11px] uppercase text-slate-400">
            <tr>
              <th className="px-4 py-3">Timestamp</th>
              <th className="px-4 py-3">Query</th>
              <th className="px-4 py-3">Strategy</th>
              <th className="px-4 py-3">Total ms</th>
              <th className="px-4 py-3">Citations</th>
              <th className="px-4 py-3">Flags</th>
              <th className="px-4 py-3">Model</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/80">
            {loading ? (
              <tr>
                <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                  Loading traces...
                </td>
              </tr>
            ) : items.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                  No traces recorded for this filter yet.
                </td>
              </tr>
            ) : (
              items.map((row) => (
                <tr
                  key={row.id}
                  onClick={() => void handleSelectRow(row.id)}
                  className={[
                    "cursor-pointer transition-colors hover:bg-slate-800/50",
                    selectedId === row.id ? "bg-slate-800/70" : "",
                  ].join(" ")}
                >
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-slate-400">
                    {new Date(row.created_at).toLocaleString()}
                  </td>
                  <td className="max-w-xs truncate px-4 py-3 text-slate-200">{row.query_text}</td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-cyan-300">
                    {row.strategy} ({row.chunk_strategy})
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-slate-300">
                    {row.total_ms.toFixed(1)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono">
                    {row.citation_valid_rate === null ? (
                      <span className="text-slate-500">—</span>
                    ) : (
                      <span
                        className={
                          row.citation_valid_rate >= 0.9 ? "text-emerald-300" : "text-amber-300"
                        }
                      >
                        {(row.citation_valid_rate * 100).toFixed(0)}%
                      </span>
                    )}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3">
                    <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                      {row.abstained && (
                        <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-amber-300">
                          abstained
                        </span>
                      )}
                      {row.injection_flagged && (
                        <span className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 text-rose-300">
                          injection
                        </span>
                      )}
                      {row.cache_hit && (
                        <span className="rounded border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">
                          cache
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-slate-400">
                    {row.model_name ?? "skipped"}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {selectedId && (
        <section className="space-y-4 rounded-xl border border-slate-700 bg-slate-900/70 p-4">
          {detailLoading || !detail ? (
            <p className="text-xs text-slate-400">Loading trace {selectedId}...</p>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Trace Detail{" "}
                  <span className="font-mono text-xs text-slate-400">{detail.id}</span>
                </h2>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedId(null);
                    setDetail(null);
                  }}
                  className="text-xs text-slate-400 hover:text-slate-200"
                >
                  Close
                </button>
              </div>

              <LatencyBar
                retrievalMs={detail.retrieval_ms}
                rerankMs={detail.rerank_ms}
                generationMs={detail.generation_ms}
                totalMs={detail.total_ms}
                citationValidRate={detail.citation_valid_rate}
                cacheHit={detail.cache_hit}
                modelName={detail.model_name}
              />

              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3.5 text-xs">
                <div className="mb-1 font-mono text-[11px] uppercase text-slate-500">
                  Answer Text
                </div>
                <p className="whitespace-pre-wrap leading-relaxed text-slate-200">
                  {detail.answer_text ?? "—"}
                </p>
                {detail.invalid_citations.length > 0 && (
                  <p className="mt-2 font-mono text-rose-300">
                    Invalid citations: {detail.invalid_citations.join(", ")}
                  </p>
                )}
              </div>

              <div className="space-y-2.5">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Stored Candidates ({detail.candidates.length})
                </h3>
                <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
                  {detail.candidates.map((cand, idx) => (
                    <SourceCard
                      key={`${detail.id}-${cand.id}-${idx}`}
                      candidate={cand}
                      rankIndex={idx + 1}
                      compact
                    />
                  ))}
                </div>
              </div>
            </>
          )}
        </section>
      )}
    </div>
  );
}
