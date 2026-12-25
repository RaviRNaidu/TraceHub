import { useEffect, useState } from "react";
import { type HealthResponse, fetchHealth } from "./api/client";
import { ComparePage } from "./pages/ComparePage";
import { IngestPage } from "./pages/IngestPage";
import { SearchPage } from "./pages/SearchPage";
import { TracesPage } from "./pages/TracesPage";

import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { CircuitBoard, Database } from "lucide-react";
import { AnimatedTabs, type TabKey } from "./components/ui/AnimatedTabs";

const titles = { search: "Search workspace", compare: "Compare retrieval", traces: "Query traces", ingest: "Ingest sources" };
const descriptions = {
  search: "Query indexed sources and follow the evidence behind each answer.",
  compare: "Inspect how each retrieval strategy ranks the same sources.",
  traces: "Review recorded queries, citations, and execution times.",
  ingest: "Index an allowed folder or public repository.",
};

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

  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const update = () => setScrolled(window.scrollY > 8);
    update();
    window.addEventListener("scroll", update, {passive:true});
    return () => window.removeEventListener("scroll", update);
  }, []);
  return <MotionConfig reducedMotion="user">
    <div className="workspace">
      <div className="ambient" aria-hidden="true"><i/><i/><i/></div>
      <header className={`floating-header ${scrolled ? "scrolled" : ""}`}>
        <div className="brand"><span className="brand-icon"><CircuitBoard size={24}/></span>TraceHub</div>
        <AnimatedTabs active={activeTab} select={setActiveTab} />
        <span className="db-pill" data-online={health?.database.connected ?? false}>
          <i/> {health ? (health.database.connected ? `db pgvector ${health.database.pgvector_version ?? "?"}` : "db offline") : "api unreachable"}
        </span>
      </header>
      <main className="workspace-main">
        <AnimatePresence initial={false} mode="wait">
          <motion.div key={activeTab} initial={{opacity:0, y:6}} animate={{opacity:1,y:0}}
            exit={{opacity:0,y:-4}} transition={{duration:0.16}}>
            <div className="view-heading"><div>
              <h1>{titles[activeTab]}</h1><p>{descriptions[activeTab]}</p>
            </div>{activeTab === "search" && <div className="pipeline-mark" aria-label="Retrieval pipeline">
              <Database size={13}/> Retrieve <i/> Rerank <i/> Cite
            </div>}</div>
            {activeTab === "search" && <SearchPage />}
            {activeTab === "compare" && <ComparePage />}
            {activeTab === "traces" && <TracesPage />}
            {activeTab === "ingest" && <IngestPage />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  </MotionConfig>;
}
