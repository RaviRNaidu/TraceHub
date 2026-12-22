import { type FormEvent, type ReactNode, useRef, useState } from "react";
import {
  type AskDoneEvent,
  type CandidateChunk,
  type ChunkStrategy,
  type RetrievalStrategy,
  type SourceType,
  streamAsk,
} from "../api/client";
import { LatencyBar } from "../components/LatencyBar";
import { SourceCard } from "../components/SourceCard";

const EXAMPLE_QUERIES = [
  "ERR_CONN_REFUSED_5432 retry backoff",
  "What timeout exception does httpx raise on a read timeout?",
  "Summarize the payments-api pool exhaustion postmortem",
];

function renderAnswerWithCitations(
  text: string,
  allowedLabels: Set<string>,
  onCitationClick: (label: string) => void,
): ReactNode[] {
  const parts = text.split(/(\[S\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(S\d+)\]$/);
    if (!match) {
      return <span key={idx}>{part}</span>;
    }
    const label = match[1];
    const isValid = allowedLabels.has(label);
    return (
      <button
        key={idx}
        type="button"
        onClick={() => onCitationClick(label)}
        className={[
          "mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 align-baseline font-mono text-xs font-semibold transition-colors",
          isValid
            ? "cursor-pointer bg-cyan-500/20 text-cyan-300 hover:bg-cyan-500/35"
            : "cursor-not-allowed bg-rose-500/20 text-rose-300",
        ].join(" ")}
        title={isValid ? `Jump to source ${label}` : `Invalid citation ${label}`}
      >
        {part}
      </button>
    );
  });
}

export function SearchPage() {
  const [query, setQuery] = useState("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_rerank");
  const [chunkStrategy, setChunkStrategy] = useState<ChunkStrategy>("structured");
  const [sourceType, setSourceType] = useState<SourceType | "">("");
  const [repo, setRepo] = useState("");
  const [bypassCache, setBypassCache] = useState(false);

  const [candidates, setCandidates] = useState<CandidateChunk[]>([]);
  const [answer, setAnswer] = useState("");
  const [retrievalMs, setRetrievalMs] = useState(0);
  const [rerankMs, setRerankMs] = useState(0);
  const [doneMeta, setDoneMeta] = useState<AskDoneEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [highlightedLabel, setHighlightedLabel] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const allowedLabels = new Set(
    candidates.map((c) => c.citation_label).filter((lbl): lbl is string => Boolean(lbl)),
  );

  const handleCitationClick = (label: string) => {
    setHighlightedLabel(label);
    const el = document.getElementById(`search-source-${label}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    window.setTimeout(() => {
      setHighlightedLabel((current) => (current === label ? null : current));
    }, 1800);
  };

  const runSearch = async (q: string) => {
    const trimmed = q.trim();
    if (trimmed.length < 2) {
      setErrorMsg("Enter at least 2 characters.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setErrorMsg(null);
    setDoneMeta(null);
    setAnswer("");
    setCandidates([]);
    setRetrievalMs(0);
    setRerankMs(0);
    setHighlightedLabel(null);

    try {
      await streamAsk(
        {
          query: trimmed,
          strategy,
          chunk_strategy: chunkStrategy,
          top_k: 5,
          filters: {
            source_type: sourceType || null,
            repo: repo.trim() || null,
          },
          bypass_cache: bypassCache,
        },
        {
          onSources: (payload) => {
            setCandidates(payload.candidates);
            setRetrievalMs(payload.retrieval_ms);
            setRerankMs(payload.rerank_ms);
          },
          onToken: (payload) => {
            setAnswer((prev) => prev + payload.delta);
          },
          onDone: (payload) => {
            setDoneMeta(payload);
            setAnswer(payload.answer_text);
            setRetrievalMs(payload.retrieval_ms);
            setRerankMs(payload.rerank_ms);
          },
          onError: (payload) => {
            const retrySuffix =
              payload.retry_after_seconds !== undefined && payload.retry_after_seconds !== null
                ? ` (retry after ${payload.retry_after_seconds}s)`
                : "";
            setErrorMsg(`[${payload.code}] ${payload.message}${retrySuffix}`);
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setErrorMsg((err as Error).message || "Search failed.");
      }
    } finally {
      setIsStreaming(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runSearch(query);
  };

  const anyInjection =
    doneMeta?.injection_flagged || candidates.some((c) => c.injection_flagged);

  return (
    <div className="space-y-5">
      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 shadow-sm"
      >
        <div className="flex flex-col gap-3 md:flex-row">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask about docs, symbols, error codes (e.g. ERR_CONN_REFUSED_5432), or outages..."
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
          />
          <button
            type="submit"
            disabled={isStreaming}
            className="rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isStreaming ? "Streaming..." : "Ask TraceHub"}
          </button>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-slate-300">
          <label className="flex items-center gap-1.5">
            <span className="text-slate-400">Retrieval</span>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
              className="rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
            >
              <option value="hybrid_rerank">hybrid_rerank</option>
              <option value="hybrid">hybrid (RRF k=60)</option>
              <option value="vector">vector</option>
            </select>
          </label>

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
            <span className="text-slate-400">Repo</span>
            <input
              type="text"
              value={repo}
              onChange={(e) => setRepo(e.target.value)}
              placeholder="any"
              className="w-32 rounded border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-200 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
            />
          </label>

          <label className="ml-auto flex cursor-pointer items-center gap-1.5 text-slate-400">
            <input
              type="checkbox"
              checked={bypassCache}
              onChange={(e) => setBypassCache(e.target.checked)}
              className="rounded border-slate-600 bg-slate-950 accent-cyan-500"
            />
            bypass llm_cache
          </label>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-[11px] uppercase tracking-wider text-slate-500">Examples:</span>
          {EXAMPLE_QUERIES.map((example) => (
            <button
              key={example}
              type="button"
              onClick={() => {
                setQuery(example);
                void runSearch(example);
              }}
              className="rounded border border-slate-800 bg-slate-950/60 px-2 py-0.5 font-mono text-[11px] text-slate-400 transition-colors hover:border-cyan-500/50 hover:text-cyan-300"
            >
              {example}
            </button>
          ))}
        </div>
      </form>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {(doneMeta || isStreaming || candidates.length > 0) && (
        <LatencyBar
          retrievalMs={doneMeta?.retrieval_ms ?? retrievalMs}
          rerankMs={doneMeta?.rerank_ms ?? rerankMs}
          generationMs={doneMeta?.generation_ms ?? 0}
          totalMs={doneMeta?.total_ms}
          citationValidRate={doneMeta?.citation_valid_rate}
          cacheHit={doneMeta?.cache_hit}
          modelName={doneMeta?.model_name}
        />
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <section className="space-y-4 lg:col-span-7">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Grounded Answer
              </h2>
              <div className="flex items-center gap-2">
                {anyInjection && (
                  <span className="rounded border border-amber-500/50 bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                    injection heuristic triggered (XML-escaped)
                  </span>
                )}
                {doneMeta?.trace_id && (
                  <span className="font-mono text-[11px] text-slate-500">
                    trace {doneMeta.trace_id.slice(0, 8)}
                  </span>
                )}
              </div>
            </div>

            {doneMeta?.abstained && (
              <div className="mb-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
                <strong>Insufficient evidence — LLM call skipped.</strong> Retrieval score fell
                below the configured abstention threshold.
              </div>
            )}

            {doneMeta && doneMeta.invalid_citations.length > 0 && (
              <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2 font-mono text-xs text-rose-200">
                Invalid citations detected: {doneMeta.invalid_citations.join(", ")}
              </div>
            )}

            {!answer && !isStreaming ? (
              <p className="text-sm text-slate-500">
                Submit a query to stream a strictly cited answer grounded in{" "}
                <code className="text-slate-400">&lt;source&gt;</code> blocks.
              </p>
            ) : (
              <div className="whitespace-pre-wrap text-sm leading-7 text-slate-100">
                {renderAnswerWithCitations(answer, allowedLabels, handleCitationClick)}
                {isStreaming && (
                  <span className="ml-1 inline-block h-4 w-1.5 animate-pulse bg-cyan-400 align-middle" />
                )}
              </div>
            )}
          </div>
        </section>

        <aside className="space-y-3 lg:col-span-5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Retrieved Sources ({candidates.length})
          </h2>
          {candidates.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-xs text-slate-500">
              Source chunks with exact line numbers and lexical/vector/RRF/rerank scores will appear
              here.
            </div>
          ) : (
            candidates.map((candidate, idx) => (
              <SourceCard
                key={candidate.id}
                candidate={candidate}
                rankIndex={idx + 1}
                domId={
                  candidate.citation_label
                    ? `search-source-${candidate.citation_label}`
                    : undefined
                }
                highlighted={
                  candidate.citation_label !== null &&
                  highlightedLabel === candidate.citation_label
                }
              />
            ))
          )}
        </aside>
      </div>
    </div>
  );
}
