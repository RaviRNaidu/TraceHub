import { useEffect, useState } from "react";
import { type HealthResponse, fetchHealth } from "./api/client";
import { ComparePage } from "./pages/ComparePage";
import { IngestPage } from "./pages/IngestPage";
import { SearchPage } from "./pages/SearchPage";
import { TracesPage } from "./pages/TracesPage";

type TabKey = "search" | "compare" | "traces" | "ingest";

const TABS: Array<{ key: TabKey; label: string }> = [
  { key: "search", label: "Search" },
  { key: "compare", label: "Compare" },
  { key: "traces", label: "Traces" },
  { key: "ingest", label: "Ingest" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>("search");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let mounted = true;
    fetchHealth()
      .then((res) => {
        if (mounted) setHealth(res);
      })
      .catch(() => {
        if (mounted) setHealth(null);
      });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 font-mono text-sm font-bold text-cyan-300">
              TH
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-slate-100">TraceHub</h1>
              <p className="font-mono text-[10px] text-slate-500">
                Hybrid RRF · Rerank · Verified Citations
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 p-1">
            {TABS.map((tab) => (
              <button
                key={tab.key}
                type="button"
                onClick={() => setActiveTab(tab.key)}
                className={[
                  "rounded-md px-3.5 py-1.5 text-xs font-medium transition-colors",
                  activeTab === tab.key
                    ? "bg-slate-800 text-cyan-300 shadow-sm"
                    : "text-slate-400 hover:text-slate-200",
                ].join(" ")}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          <div className="hidden items-center gap-2 font-mono text-[11px] sm:flex">
            {health ? (
              <span
                className={[
                  "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5",
                  health.status === "ok"
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/40 bg-amber-500/10 text-amber-300",
                ].join(" ")}
              >
                <span
                  className={[
                    "h-1.5 w-1.5 rounded-full",
                    health.status === "ok" ? "bg-emerald-400" : "bg-amber-400",
                  ].join(" ")}
                />
                db {health.database.connected ? `pgvector ${health.database.pgvector_version ?? "?"}` : "offline"}
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900 px-2.5 py-0.5 text-slate-500">
                api unreachable
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {activeTab === "search" && <SearchPage />}
        {activeTab === "compare" && <ComparePage />}
        {activeTab === "traces" && <TracesPage />}
        {activeTab === "ingest" && <IngestPage />}
      </main>
    </div>
  );
}
