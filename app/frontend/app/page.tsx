"use client";

import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import { BarChart3, Database, MessageSquareText, ShieldCheck } from "lucide-react";
import { health } from "../lib/api";
import { Wordmark } from "../components/brand";
import SearchView from "../components/SearchView";
import TrustView from "../components/TrustView";
import { cn } from "../components/ui";

// The ingestion dashboard pulls in charting and animation libraries: load it only when opened.
const IngestDashboard = dynamic(() => import("../components/IngestDashboard"), {
  ssr: false,
  loading: () => <div className="p-10 text-sm text-zinc-500">Loading dashboard…</div>,
});
const EvalsView = dynamic(() => import("../components/EvalsView"), {
  ssr: false,
  loading: () => <div className="p-10 text-sm text-zinc-500">Loading evaluations…</div>,
});

// "search" stays the id of the first tab so existing links (#search) keep working.
type Tab = "search" | "evals" | "trust" | "ingest";
const TABS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: "search", label: "Ask", icon: <MessageSquareText size={15} /> },
  { id: "evals", label: "Evals", icon: <BarChart3 size={15} /> },
  { id: "trust", label: "Trust", icon: <ShieldCheck size={15} /> },
  { id: "ingest", label: "Ingest", icon: <Database size={15} /> },
];

type Status = { label: string; tone: "good" | "demo" | "bad" | "idle" };

const STATUS_STYLE: Record<Status["tone"], { dot: string; chip: string }> = {
  good: { dot: "bg-emerald-400", chip: "border-emerald-500/25 text-emerald-200" },
  demo: { dot: "bg-amber-400", chip: "border-amber-400/30 text-amber-200" },
  bad: { dot: "bg-rose-500", chip: "border-rose-500/30 text-rose-200" },
  idle: { dot: "bg-zinc-600", chip: "border-zinc-800 text-zinc-400" },
};

export default function App() {
  const [tab, setTab] = useState<Tab>("search");
  const [visited, setVisited] = useState<Set<Tab>>(new Set(["search"]));
  const [status, setStatus] = useState<Status>({ label: "Connecting…", tone: "idle" });
  const [indicator, setIndicator] = useState<{ left: number; width: number } | null>(null);
  const buttons = useRef<Partial<Record<Tab, HTMLButtonElement | null>>>({});

  // The URL hash is the source of truth for the tab (so links and Back/Forward work).
  // We write it with location.replace, not history.replaceState: Next's App Router patches the
  // history API and throws when state is replaced from outside the router.
  const show = useCallback((next: Tab) => {
    setTab(next);
    setVisited((v) => (v.has(next) ? v : new Set(v).add(next)));
  }, []);

  const open = useCallback(
    (next: Tab) => {
      show(next);
      if (window.location.hash !== `#${next}`) window.location.replace(`#${next}`);
    },
    [show],
  );

  useEffect(() => {
    const sync = () => {
      const fromHash = window.location.hash.replace("#", "") as Tab;
      if (TABS.some((t) => t.id === fromHash)) show(fromHash);
    };
    sync();
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, [show]);

  useEffect(() => {
    let cancelled = false;
    health()
      .then((h) => !cancelled && setStatus(h.demo ? { label: "Demo mode", tone: "demo" } : { label: "Connected", tone: "good" }))
      .catch(() => !cancelled && setStatus({ label: "API offline", tone: "bad" }));
    return () => {
      cancelled = true;
    };
  }, []);

  // Slide the highlight under whichever tab is active (measured, so it also follows font and width changes).
  useLayoutEffect(() => {
    const place = () => {
      const el = buttons.current[tab];
      if (el) setIndicator({ left: el.offsetLeft, width: el.offsetWidth });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [tab]);

  const style = STATUS_STYLE[status.tone];

  return (
    <div className="flex h-screen w-full flex-col bg-[#09090b] font-sans text-zinc-200">
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <header className="no-print relative z-40 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-zinc-800/80 bg-[#0b0b0e]/85 px-3 backdrop-blur-xl sm:px-6">
        <button type="button" onClick={() => open("search")} className="rounded-lg outline-offset-4" aria-label="Kairos, go to Ask">
          <Wordmark />
        </button>

        <nav role="tablist" aria-label="Sections" className="relative flex items-center rounded-xl border border-zinc-800 bg-zinc-900/70 p-1">
          {indicator && (
            <span
              aria-hidden="true"
              className="absolute inset-y-1 left-0 rounded-lg bg-zinc-800 shadow-sm ring-1 ring-zinc-700/60 transition-[transform,width] duration-300 ease-out"
              style={{ width: indicator.width, transform: `translateX(${indicator.left}px)` }}
            />
          )}
          {TABS.map((t) => (
            <button
              key={t.id}
              ref={(el) => {
                buttons.current[t.id] = el;
              }}
              type="button"
              role="tab"
              id={`tab-${t.id}`}
              aria-selected={tab === t.id}
              aria-controls={`panel-${t.id}`}
              onClick={() => open(t.id)}
              className={cn(
                "relative z-10 inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors sm:px-3.5",
                tab === t.id ? "text-zinc-50" : "text-zinc-400 hover:text-zinc-100",
              )}
            >
              {t.icon}
              <span className={cn(tab === t.id ? "inline" : "hidden sm:inline")}>{t.label}</span>
            </button>
          ))}
        </nav>

        <div className={cn("flex items-center gap-2 rounded-full border px-2.5 py-1 text-[11px] font-medium", style.chip)} title="Backend status" role="status">
          <span className="relative flex h-2 w-2">
            {status.tone === "good" && <span className={cn("absolute inline-flex h-full w-full animate-ping rounded-full opacity-60", style.dot)} />}
            <span className={cn("relative inline-flex h-2 w-2 rounded-full", style.dot)} />
          </span>
          <span className="hidden sm:inline">{status.label}</span>
        </div>
      </header>

      <main id="main" className="min-h-0 flex-1">
        <div id="panel-search" role="tabpanel" aria-labelledby="tab-search" className={cn("h-full", tab !== "search" && "hidden")}>
          <SearchView active={tab === "search"} onOpenTrust={() => open("trust")} onOpenEvals={() => open("evals")} />
        </div>
        {visited.has("evals") && (
          <div id="panel-evals" role="tabpanel" aria-labelledby="tab-evals" className={cn("scroll-quiet h-full overflow-y-auto", tab !== "evals" && "hidden")}>
            <EvalsView onTry={() => open("search")} />
          </div>
        )}
        {visited.has("trust") && (
          <div id="panel-trust" role="tabpanel" aria-labelledby="tab-trust" className={cn("scroll-quiet h-full overflow-y-auto", tab !== "trust" && "hidden")}>
            <TrustView onTry={() => open("search")} onOpenEvals={() => open("evals")} />
          </div>
        )}
        {visited.has("ingest") && (
          <div id="panel-ingest" role="tabpanel" aria-labelledby="tab-ingest" className={cn("h-full", tab !== "ingest" && "hidden")}>
            <IngestDashboard />
          </div>
        )}
      </main>
    </div>
  );
}
