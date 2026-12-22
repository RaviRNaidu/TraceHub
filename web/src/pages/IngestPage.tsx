import { type FormEvent, useEffect, useState } from "react";
import {
  type ChunkStrategy,
  type JobStatusResponse,
  fetchJobStatus,
  postIngest,
} from "../api/client";

const STATUS_STYLES: Record<string, string> = {
  queued: "border-slate-600 bg-slate-800 text-slate-300",
  running: "border-cyan-500/50 bg-cyan-500/15 text-cyan-300",
  completed: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300",
  failed: "border-rose-500/50 bg-rose-500/15 text-rose-300",
};

export function IngestPage() {
  const [pathOrUrl, setPathOrUrl] = useState("eval/fixtures");
  const [repoName, setRepoName] = useState("red-team-fixtures");
  const [strategy, setStrategy] = useState<ChunkStrategy>("structured");

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [job, setJob] = useState<JobStatusResponse | null>(null);

  useEffect(() => {
    if (!activeJobId) return;

    let cancelled = false;
    const poll = async () => {
      try {
        const fetched = await fetchJobStatus(activeJobId);
        if (!cancelled) {
          setJob(fetched);
          if (fetched.status === "completed" || fetched.status === "failed") {
            return;
          }
          window.setTimeout(() => void poll(), 1500);
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg((err as Error).message || "Failed to poll job status.");
        }
      }
    };

    void poll();
    return () => {
      cancelled = true;
    };
  }, [activeJobId]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setErrorMsg(null);
    setJob(null);
    setActiveJobId(null);

    try {
      const resp = await postIngest({
        path_or_url: pathOrUrl.trim(),
        repo_name: repoName.trim(),
        strategy,
      });
      setActiveJobId(resp.job_id);
    } catch (err) {
      setErrorMsg((err as Error).message || "Ingestion request rejected.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-5"
      >
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Enqueue Ingestion Job</h2>
          <p className="mt-1 text-xs text-slate-400">
            Accepts allowlisted local paths (<code className="text-slate-300">corpus</code>,{" "}
            <code className="text-slate-300">eval/fixtures</code>) or public{" "}
            <code className="text-slate-300">https://</code> Git URLs only.
          </p>
        </div>

        <div className="space-y-3">
          <label className="block space-y-1 text-xs">
            <span className="text-slate-300">path_or_url</span>
            <input
              type="text"
              required
              value={pathOrUrl}
              onChange={(e) => setPathOrUrl(e.target.value)}
              placeholder="corpus/httpx or https://github.com/encode/httpx.git"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
            />
          </label>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="block space-y-1 text-xs">
              <span className="text-slate-300">repo_name</span>
              <input
                type="text"
                required
                value={repoName}
                onChange={(e) => setRepoName(e.target.value)}
                placeholder="httpx"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
              />
            </label>

            <label className="block space-y-1 text-xs">
              <span className="text-slate-300">strategy</span>
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as ChunkStrategy)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
              >
                <option value="structured">structured (Markdown / AST / Anchors)</option>
                <option value="fixed">fixed (Baseline 500-token windows)</option>
              </select>
            </label>
          </div>
        </div>

        <button
          type="submit"
          disabled={submitting}
          className="rounded-lg bg-cyan-500 px-5 py-2 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {submitting ? "Submitting..." : "Start Ingestion"}
        </button>
      </form>

      {errorMsg && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {job && (
        <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">Active Job</h3>
              <p className="font-mono text-[11px] text-slate-400">{job.id}</p>
            </div>
            <span
              className={`rounded border px-2.5 py-0.5 font-mono text-xs font-semibold uppercase ${STATUS_STYLES[job.status] ?? STATUS_STYLES.queued}`}
            >
              {job.status}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-3 text-center">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="font-mono text-lg font-semibold text-slate-100">
                {job.files_scanned}
              </div>
              <div className="text-[11px] text-slate-400">files_scanned</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="font-mono text-lg font-semibold text-slate-100">
                {job.files_skipped}
              </div>
              <div className="text-[11px] text-slate-400">files_skipped</div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <div className="font-mono text-lg font-semibold text-cyan-300">
                {job.chunks_written}
              </div>
              <div className="text-[11px] text-slate-400">chunks_written</div>
            </div>
          </div>

          {job.error_message && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-200">
              {job.error_message}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
