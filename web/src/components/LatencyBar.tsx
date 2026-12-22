interface LatencyBarProps {
  retrievalMs: number;
  rerankMs: number;
  generationMs: number;
  totalMs?: number;
  citationValidRate?: number | null;
  cacheHit?: boolean;
  modelName?: string | null;
}

export function LatencyBar({
  retrievalMs,
  rerankMs,
  generationMs,
  totalMs,
  citationValidRate,
  cacheHit = false,
  modelName,
}: LatencyBarProps) {
  const sum = retrievalMs + rerankMs + generationMs;
  const computedTotal = totalMs ?? sum;
  const denominator = Math.max(sum, 1);

  const retrievalPct = (retrievalMs / denominator) * 100;
  const rerankPct = (rerankMs / denominator) * 100;
  const genPct = (generationMs / denominator) * 100;

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-3 font-mono text-slate-300">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-sky-400" />
            ret {retrievalMs.toFixed(1)} ms
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            rerank {rerankMs.toFixed(1)} ms
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-violet-400" />
            gen {generationMs.toFixed(1)} ms
          </span>
          <span className="text-slate-400">total {computedTotal.toFixed(1)} ms</span>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          {citationValidRate !== undefined && citationValidRate !== null && (
            <span
              className={[
                "rounded border px-1.5 py-0.5",
                citationValidRate >= 0.9
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-amber-500/40 bg-amber-500/15 text-amber-300",
              ].join(" ")}
            >
              citations {(citationValidRate * 100).toFixed(0)}% valid
            </span>
          )}
          {cacheHit && (
            <span className="rounded border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 text-cyan-300">
              cache hit
            </span>
          )}
          {modelName && (
            <span className="rounded border border-slate-700 bg-slate-800 px-1.5 py-0.5 text-slate-300">
              {modelName}
            </span>
          )}
        </div>
      </div>

      <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
        {retrievalPct > 0 && (
          <div
            className="bg-sky-400 transition-all"
            style={{ width: `${Math.max(retrievalPct, 2)}%` }}
            title={`Retrieval: ${retrievalMs.toFixed(1)} ms`}
          />
        )}
        {rerankPct > 0 && (
          <div
            className="bg-emerald-400 transition-all"
            style={{ width: `${Math.max(rerankPct, 2)}%` }}
            title={`Rerank: ${rerankMs.toFixed(1)} ms`}
          />
        )}
        {genPct > 0 && (
          <div
            className="bg-violet-400 transition-all"
            style={{ width: `${Math.max(genPct, 2)}%` }}
            title={`Generation: ${generationMs.toFixed(1)} ms`}
          />
        )}
      </div>
    </div>
  );
}
