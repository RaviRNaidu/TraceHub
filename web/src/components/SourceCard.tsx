import { motion } from "motion/react";
import { SpotlightCard } from "./ui/Glass";
import type { CandidateChunk } from "../api/client";

interface SourceCardProps {
  candidate: CandidateChunk;
  highlighted?: boolean;
  rankIndex?: number;
  deltaBadge?: {
    label: string;
    tone: "up" | "down" | "lexical" | "vector" | "neutral";
  } | null;
  domId?: string;
  compact?: boolean;
}

const SOURCE_TYPE_STYLES: Record<string, string> = {
  docs: "border-sky-500/40 bg-sky-500/10 text-sky-300",
  code: "border-violet-500/40 bg-violet-500/10 text-violet-300",
  postmortem: "border-rose-500/40 bg-rose-500/10 text-rose-300",
};

const DELTA_STYLES: Record<string, string> = {
  up: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
  down: "border-slate-600 bg-slate-800 text-slate-300",
  lexical: "border-amber-500/40 bg-amber-500/15 text-amber-300",
  vector: "border-cyan-500/40 bg-cyan-500/15 text-cyan-300",
  neutral: "border-slate-700 bg-slate-800/80 text-slate-400",
};

function formatLineRange(start: number | null, end: number | null): string {
  if (start === null && end === null) return "";
  if (start !== null && end !== null) return `:${start}-${end}`;
  return `:${start ?? end}`;
}

export function SourceCard({
  candidate,
  highlighted = false,
  rankIndex,
  deltaBadge = null,
  domId,
  compact = false,
}: SourceCardProps) {
  const typeClass = SOURCE_TYPE_STYLES[candidate.source_type] ?? SOURCE_TYPE_STYLES.docs;
  const lineRange = formatLineRange(candidate.start_line, candidate.end_line);
  const contextLabel = candidate.symbol_name
    ? `fn ${candidate.symbol_name}`
    : candidate.heading_path;

  return (
    <motion.article initial={{opacity: 0, y:12}} animate={{opacity:1,y:0}}
      transition={{type:"spring", stiffness:260, damping:28, delay:Math.min(rankIndex ?? 1, 6)*0.035}}
    ><SpotlightCard
      id={domId}
      className={[
        "rounded-lg border p-3.5 transition-colors",
        highlighted
          ? "source-highlight border-cyan-400 bg-slate-900 ring-1 ring-cyan-400/50"
          : "border-slate-800 bg-slate-900/70 hover:border-slate-700",
      ].join(" ")}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          {candidate.citation_label && (
            <span className="rounded bg-cyan-500/20 px-1.5 py-0.5 font-mono text-xs font-semibold text-cyan-300">
              [{candidate.citation_label}]
            </span>
          )}
          {rankIndex !== undefined && !candidate.citation_label && (
            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs font-semibold text-slate-300">
              #{rankIndex}
            </span>
          )}
          <span className={`rounded border px-1.5 py-0.5 text-[11px] font-medium ${typeClass}`}>
            {candidate.source_type}
          </span>
          {candidate.injection_flagged && (
            <span
              className="rounded border border-amber-500/50 bg-amber-500/15 px-1.5 py-0.5 text-[11px] font-medium text-amber-300"
              title="Prompt-injection heuristic matched inside this retrieved chunk. Content was XML-escaped before prompting."
            >
              injection flagged
            </span>
          )}
          {deltaBadge && (
            <span
              className={`rounded border px-1.5 py-0.5 font-mono text-[11px] ${DELTA_STYLES[deltaBadge.tone]}`}
            >
              {deltaBadge.label}
            </span>
          )}
        </div>
      </div>

      <div className="mt-2 truncate font-mono text-xs text-slate-300" title={`${candidate.repo}/${candidate.rel_path}${lineRange}`}>
        <span className="text-slate-500">{candidate.repo}/</span>
        <span>{candidate.rel_path}</span>
        <span className="text-cyan-400">{lineRange}</span>
      </div>

      {contextLabel && (
        <div className="mt-1 truncate font-mono text-[11px] text-slate-400">{contextLabel}</div>
      )}

      <pre
        className={[
          "mt-2.5 overflow-x-auto whitespace-pre-wrap break-words rounded border border-slate-800/80 bg-slate-950/70 p-2.5 font-mono text-xs leading-relaxed text-slate-200",
          compact ? "max-h-36 overflow-y-auto" : "max-h-56 overflow-y-auto",
        ].join(" ")}
      >
        {candidate.content}
      </pre>

      <div className="mt-2.5 flex flex-wrap gap-1.5 font-mono text-[11px]">
        {candidate.lexical_rank !== null && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-amber-300">
            lex #{candidate.lexical_rank}
          </span>
        )}
        {candidate.vector_rank !== null && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-sky-300">
            vec #{candidate.vector_rank}
          </span>
        )}
        {candidate.cosine_sim !== null && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">
            cos {candidate.cosine_sim.toFixed(3)}
          </span>
        )}
        {candidate.rrf_score !== null && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-indigo-300">
            rrf {candidate.rrf_score.toFixed(4)}
          </span>
        )}
        {candidate.rerank_score !== null && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-emerald-300">
            rerank {candidate.rerank_score.toFixed(3)}
          </span>
        )}
      </div>
    </SpotlightCard></motion.article>
  );
}
