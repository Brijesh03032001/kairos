"use client";

import React, { useCallback, useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { Database, Search, ShieldCheck } from "lucide-react";
import { health } from "../lib/api";
import SearchView from "../components/SearchView";
import TrustView from "../components/TrustView";
import { cn } from "../components/ui";

// The ingestion dashboard pulls in charting and animation libraries: load it only when opened.
const IngestDashboard = dynamic(() => import("../components/IngestDashboard"), {
  ssr: false,
  loading: () => <div className="p-10 text-sm text-zinc-500">Loading dashboard…</div>,
});

type Tab = "search" | "ingest" | "trust";
const TABS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: "search", label: "Search", icon: <Search size={15} /> },
  { id: "ingest", label: "Ingest", icon: <Database size={15} /> },
  { id: "trust", label: "Trust", icon: <ShieldCheck size={15} /> },
];

function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true">
        <rect x="2" y="4" width="22" height="18" rx="4" stroke="#F5C518" strokeWidth="2" />
        <circle cx="13" cy="13" r="3.2" fill="#F5C518" />
        <path d="M13 4v3M13 19v3M2 13h3M21 13h3" stroke="#F5C518" strokeWidth="2" strokeLinecap="round" />
      </svg>
      <span className="text-[17px] font-semibold tracking-tight text-zinc-50">ShotSpot</span>
    </div>
  );
}

type Status = { label: string; tone: "good" | "demo" | "bad" | "idle" };

export default function App() {
  const [tab, setTab] = useState<Tab>("search");
  const [visited, setVisited] = useState<Set<Tab>>(new Set(["search"]));
  const [status, setStatus] = useState<Status>({ label: "Connecting…", tone: "idle" });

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

  const dot = { good: "bg-emerald-400", demo: "bg-amber-400", bad: "bg-rose-500", idle: "bg-zinc-600" }[status.tone];

  return (
    <div className="flex h-screen w-full flex-col bg-[#09090b] font-sans text-zinc-200">
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-zinc-800/80 bg-[#0c0c0f]/90 px-4 backdrop-blur sm:px-6">
        <Logo />
        <nav role="tablist" aria-label="Sections" className="flex items-center gap-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={tab === t.id}
              onClick={() => open(t.id)}
              className={cn(
                "inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition-colors",
                tab === t.id ? "bg-zinc-800 text-zinc-50" : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100",
              )}
            >
              {t.icon}
              <span className="hidden sm:inline">{t.label}</span>
            </button>
          ))}
        </nav>
        <div className="flex items-center gap-2 text-xs text-zinc-400" title="Backend status">
          <span className={cn("h-2 w-2 rounded-full", dot)} />
          <span className="hidden sm:inline">{status.label}</span>
        </div>
      </header>

      <main className="min-h-0 flex-1">
        <div className={cn("h-full overflow-y-auto", tab !== "search" && "hidden")} role="tabpanel" aria-hidden={tab !== "search"}>
          <SearchView onOpenTrust={() => open("trust")} />
        </div>
        {visited.has("ingest") && (
          <div className={cn("h-full", tab !== "ingest" && "hidden")} role="tabpanel" aria-hidden={tab !== "ingest"}>
            <IngestDashboard />
          </div>
        )}
        {visited.has("trust") && (
          <div className={cn("h-full overflow-y-auto", tab !== "trust" && "hidden")} role="tabpanel" aria-hidden={tab !== "trust"}>
            <TrustView onTry={() => open("search")} />
          </div>
        )}
      </main>
    </div>
  );
}
