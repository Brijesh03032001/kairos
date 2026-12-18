"use client";

import React from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { Brain, Eye, Hash, Mic, ScanLine, Type } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Highlights the query's words inside a snippet. */
export function Highlight({ text, terms }: { text: string; terms: string[] }) {
  if (!text) return null;
  if (!terms.length) return <>{text}</>;
  const pattern = new RegExp(`(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`, "gi");
  return (
    <>
      {text.split(pattern).map((part, i) =>
        terms.includes(part.toLowerCase()) ? (
          <mark key={i} className="rounded-sm bg-amber-400/20 px-0.5 text-amber-200">
            {part}
          </mark>
        ) : (
          <React.Fragment key={i}>{part}</React.Fragment>
        ),
      )}
    </>
  );
}

const SIGNALS: Record<string, { label: string; hint: string; icon: React.ReactNode; tone: string }> = {
  visual: {
    label: "Visual",
    hint: "CLIP image embedding matched what is on screen",
    icon: <Eye size={11} />,
    tone: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  },
  transcript: {
    label: "Speech",
    hint: "CLIP text embedding of the transcript matched",
    icon: <Mic size={11} />,
    tone: "border-violet-500/30 bg-violet-500/10 text-violet-300",
  },
  ocr: {
    label: "On-screen text",
    hint: "CLIP text embedding of OCR text matched",
    icon: <ScanLine size={11} />,
    tone: "border-teal-500/30 bg-teal-500/10 text-teal-300",
  },
  fused: {
    label: "Fused",
    hint: "Combined multimodal CLIP embedding matched",
    icon: <Type size={11} />,
    tone: "border-zinc-500/30 bg-zinc-500/10 text-zinc-300",
  },
  semantic: {
    label: "Semantic",
    hint: "BGE passage-retrieval embedding of the transcript matched",
    icon: <Brain size={11} />,
    tone: "border-fuchsia-500/30 bg-fuchsia-500/10 text-fuchsia-300",
  },
  lexical: {
    label: "Keywords",
    hint: "BM25 keyword match on transcript, on-screen text and title",
    icon: <Hash size={11} />,
    tone: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  },
};

export function SignalBadge({ name }: { name: string }) {
  const meta = SIGNALS[name] ?? { label: name, hint: name, icon: null, tone: "border-zinc-700 text-zinc-400" };
  return (
    <span
      title={meta.hint}
      className={cn("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium", meta.tone)}
    >
      {meta.icon}
      {meta.label}
    </span>
  );
}

export function confidenceTone(value: number): { label: string; bar: string; text: string } {
  if (value >= 0.7) return { label: "High", bar: "bg-emerald-400", text: "text-emerald-300" };
  if (value >= 0.4) return { label: "Medium", bar: "bg-amber-400", text: "text-amber-300" };
  return { label: "Low", bar: "bg-rose-400", text: "text-rose-300" };
}

export function ConfidenceMeter({ value, compact = false }: { value: number; compact?: boolean }) {
  const tone = confidenceTone(value);
  const pct = Math.round(Math.max(0, Math.min(1, value)) * 100);
  return (
    <div
      className="flex items-center gap-2"
      title="Calibrated-style confidence: dense similarity, keyword coverage and agreement between independent signals. A prior, not a probability."
    >
      <div className={cn("h-1.5 overflow-hidden rounded-full bg-zinc-800", compact ? "w-14" : "w-20")}>
        <div className={cn("h-full rounded-full", tone.bar)} style={{ width: `${pct}%` }} />
      </div>
      <span className={cn("text-[11px] font-semibold tabular-nums", tone.text)}>
        {tone.label} · {pct}%
      </span>
    </div>
  );
}

export function Card({ className, children }: { className?: string; children: React.ReactNode }) {
  return <div className={cn("rounded-2xl border border-zinc-800 bg-zinc-900/60", className)}>{children}</div>;
}

export function Pill({
  tone = "neutral",
  children,
  className,
}: {
  tone?: "neutral" | "good" | "warn" | "bad" | "info";
  children: React.ReactNode;
  className?: string;
}) {
  const tones = {
    neutral: "border-zinc-700 bg-zinc-800/60 text-zinc-300",
    good: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    warn: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    bad: "border-rose-500/30 bg-rose-500/10 text-rose-300",
    info: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  };
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium", tones[tone], className)}>
      {children}
    </span>
  );
}
