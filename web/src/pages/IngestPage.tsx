import { type FormEvent, useEffect, useState } from "react";
import { motion } from "motion/react";
import { UploadCloud } from "lucide-react";
import {
  type ChunkStrategy,
  type JobStatusResponse,
  type SourceType,
  fetchJobStatus,
  postIngest,
  postUpload,
} from "../api/client";

const STATUS_STYLES: Record<string, string> = {
  queued: "border-slate-600 bg-slate-800 text-slate-300",
  running: "border-cyan-500/50 bg-cyan-500/15 text-cyan-300",
  completed: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300",
  failed: "border-rose-500/50 bg-rose-500/15 text-rose-300",
};

export function IngestPage() {
  const [mode, setMode] = useState<"upload" | "path">("upload");
  const [file, setFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [sourceType, setSourceType] = useState<SourceType>("docs");
  const [pathOrUrl, setPathOrUrl] = useState("");
  const [repoName, setRepoName] = useState("");
  const [strategy, setStrategy] = useState<ChunkStrategy>("structured");

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const repo = repoName.trim();
  const validRepo = /^[a-z0-9_-]{1,128}$/.test(repo)
    && !["httpx", "cloud-postmortems", "red-team-fixtures"].includes(repo)
    && !/^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/.test(repo);

  function chooseFile(files: FileList | null) {
    const next = files?.[0];
    if (!next) return;
    let message = null;
    if (files.length !== 1) message = "Select one document per job.";
    else if (!/\.(md|txt|json|py)$/i.test(next.name)) message = "Choose a .md, .txt, .json or .py file.";
    else if (next.size > 2 * 1024 * 1024) message = "File exceeds 2 MB.";
    else if (!next.size) message = "Choose a non-empty document.";
    setErrorMsg(message);
    setFile(message ? null : next);
  }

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
    if (mode === "upload" && (!file || !validRepo)) return;
    setSubmitting(true);
    setErrorMsg(null);
    setJob(null);
    setActiveJobId(null);

    try {
      const resp = mode === "upload" && file ? await postUpload(file, repo, strategy, sourceType) : await postIngest({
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
        className="space-y-4 glass-panel p-5"
      >
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Enqueue Ingestion Job</h2>
          <div className="animated-tabs mt-3" role="group" aria-label="Ingestion source">
            {(["upload", "path"] as const).map(value => <button key={value} type="button"
              aria-pressed={mode === value} disabled={submitting}
              onClick={() => { setMode(value); setErrorMsg(null); }}>
              {mode === value && <motion.span layoutId="ingest-mode" className="tab-pill"
                transition={{type: "spring", stiffness: 440, damping: 36}} />}
              <span>{value === "upload" ? "Upload File" : "Path / Git URL"}</span>
            </button>)}
          </div>
          {mode === "path" && <p className="mt-2 text-xs text-slate-400">
            Accepts allowlisted local paths (<code className="text-slate-300">corpus</code>,{" "}
            <code className="text-slate-300">eval/fixtures</code>) or public{" "}
            <code className="text-slate-300">https://</code> Git URLs only.
          </p>}
        </div>

        <div className="space-y-3">
          {mode === "upload" ? <div>
            <label className={`relative flex cursor-pointer flex-col items-center gap-2 rounded-xl border border-dashed p-6 text-sm focus-within:ring-2 focus-within:ring-cyan-300 ${dragging ? "border-cyan-300 bg-cyan-400/10" : "border-slate-600 bg-white/[0.025]"}`}
              onDragOver={e => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={e => { e.preventDefault(); setDragging(false); chooseFile(e.dataTransfer.files); }}>
              <UploadCloud className="text-cyan-300" aria-hidden />
              <span className="max-w-full break-words">{file ? file.name : "Drop a document or click to browse"}</span>
              <span className="text-xs text-slate-400">{file ? `${(file.size / 1024).toFixed(1)} KB` : ".md, .txt, .json, .py · Up to 2 MB"}</span>
              <input type="file" aria-label="Upload document" accept=".md,.txt,.json,.py"
                className="sr-only" onChange={e => { chooseFile(e.target.files); e.target.value = ""; }} />
            </label>
            {file && <button type="button" onClick={() => {setFile(null); setErrorMsg(null);}}
              className="mt-1 rounded px-2 py-1 text-xs text-cyan-300">Clear file</button>}
          </div> : <label className="block space-y-1 text-xs">
            <span className="text-slate-300">path_or_url</span>
            <input
              type="text"
              required
              value={pathOrUrl}
              onChange={(e) => setPathOrUrl(e.target.value)}
              placeholder="corpus/httpx or https://github.com/encode/httpx.git"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
            />
          </label>}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="block space-y-1 text-xs">
              <span className="text-slate-300">repo_name</span>
              <input
                type="text"
                required
                value={repoName}
                onChange={(e) => setRepoName(e.target.value)}
                placeholder="demo-incidents"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none focus:ring-1 focus:ring-cyan-500"
              />
            </label>
            {mode === "upload" && <label className="block space-y-1 text-xs">
              <span className="text-slate-300">source_type</span>
              <select className="w-full px-3 py-2 font-mono" value={sourceType}
                onChange={e => setSourceType(e.target.value as SourceType)}>
                <option value="docs">docs</option><option value="postmortem">postmortem</option>
                <option value="code">code</option>
              </select>
            </label>}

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
          disabled={submitting || (mode === "upload" && (!file || !validRepo))}
          className="shiny-button disabled:opacity-50"
        >
          {submitting ? "Submitting..." : "Start Ingestion"}
        </button>
        {mode === "upload" && repoName && !validRepo && <p role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
          Use an unreserved repository name with 1–128 lowercase letters, digits, hyphens or underscores.
        </p>}
      </form>

      {errorMsg && (
        <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-200">
          {errorMsg}
        </div>
      )}

      {job && (
        <section className="space-y-4 glass-panel p-5">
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
