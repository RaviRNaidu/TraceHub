import { motion } from "motion/react";
import { Search, Columns3, Activity, Database } from "lucide-react";

const tabs = [
  {key: "search", label: "Search", Icon: Search},
  {key: "compare", label: "Compare", Icon: Columns3},
  {key: "traces", label: "Traces", Icon: Activity},
  {key: "ingest", label: "Ingest", Icon: Database},
] as const;
export type TabKey = typeof tabs[number]["key"];

export function AnimatedTabs({active, select}: {active: TabKey; select: (key: TabKey) => void}) {
  return <nav aria-label="Workspace views" className="animated-tabs">
    {tabs.map(({key, label, Icon}) => <button key={key} type="button"
      aria-current={active === key ? "page" : undefined} onClick={() => select(key)}>
      {active === key && <motion.span layoutId="activeTabPill" className="tab-pill"
        transition={{ type: "spring", stiffness: 440, damping: 36 }} />}
      <span><Icon aria-hidden size={15} />{label}</span>
    </button>)}
  </nav>;
}
