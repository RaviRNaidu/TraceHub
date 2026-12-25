import type { ComponentPropsWithoutRef, MouseEvent } from "react";
import { motion, useReducedMotion } from "motion/react";
import { ArrowUpRight, Layers3, ScanText } from "lucide-react";

type PanelProps = ComponentPropsWithoutRef<"div">;

export function GlassPanel({className = "", ...props}: PanelProps) {
  return <div {...props} className={`glass-panel ${className}`} />;
}

function trackLight(event: MouseEvent<HTMLDivElement>) {
  const card = event.currentTarget;
  const rect = card.getBoundingClientRect();
  card.style.setProperty("--spot-x", `${event.clientX - rect.left}px`);
  card.style.setProperty("--spot-y", `${event.clientY - rect.top}px`);
}

export function SpotlightCard({className = "", ...props}: PanelProps) {
  return <GlassPanel {...props} className={`spotlight ${className}`} onMouseMove={trackLight} />;
}

export function ShinyButton({busy}: {busy: boolean}) {
  const reduced = useReducedMotion();
  return <motion.button className="shiny-button" type="submit" disabled={busy}
    whileTap={reduced ? undefined : {scale: 0.97}} transition={{type: "spring", stiffness: 450, damping: 26}}>
    {busy ? "Streaming…" : "Ask TraceHub"} <ArrowUpRight size={17} aria-hidden />
  </motion.button>;
}

export function EmptyState({sources = false}: {sources?: boolean}) {
  const Icon = sources ? Layers3 : ScanText;
  return <div className={`empty-state ${sources ? "sources-empty" : ""}`}>
    <span className="empty-icon"><Icon size={23} strokeWidth={1.5} /></span>
    <strong>{sources ? "Source explorer" : "Your answer appears here"}</strong>
    <p>{sources ? "Inspect matching passages, line numbers, and retrieval scores." :
      "Ask a question to get a grounded answer with inline citations."}</p>
  </div>;
}

export function ShimmerText({children}: {children: string}) {
  return <span role="status" className="shimmer-text">{children}</span>;
}
