"use client";

import React from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { Brain, Eye, Hash, Loader2, Mic, ScanLine, Type } from "lucide-react";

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

export function Card({ className, children, ...rest }: { className?: string; children: React.ReactNode } & React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={cn("rounded-2xl border border-zinc-800/90 bg-zinc-900/50 shadow-card", className)} {...rest}>
      {children}
    </div>
  );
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


export function Kbd({ children }: { children: React.ReactNode }) {
  return <kbd className="kbd">{children}</kbd>;
}

export function Spinner({ size = 16, className }: { size?: number; className?: string }) {
  return <Loader2 size={size} className={cn("animate-spin", className)} aria-hidden="true" />;
}

/** A compact radio-style switch between a few options. */
export function Segmented<T extends string>({
  value,
  onChange,
  options,
  label,
  size = "md",
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string; hint?: string; disabled?: boolean }[];
  label: string;
  size?: "sm" | "md";
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg border border-zinc-800 bg-zinc-900/70 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          aria-label={o.label}
          title={o.hint}
          disabled={o.disabled}
          onClick={() => onChange(o.value)}
          className={cn(
            "rounded-md font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40",
            size === "sm" ? "px-2.5 py-1 text-[11px]" : "px-3 py-1.5 text-xs",
            value === o.value ? "bg-amber-400 text-zinc-900 shadow-sm" : "text-zinc-400 hover:text-zinc-100",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A big number with a caption: the unit of a dashboard. */
export function Stat({
  label,
  value,
  sub,
  tone = "neutral",
  className,
}: {
  label: string;
  value: React.ReactNode;
  sub?: React.ReactNode;
  tone?: "neutral" | "good" | "warn" | "bad" | "gold";
  className?: string;
}) {
  const color = { neutral: "text-zinc-50", good: "text-emerald-300", warn: "text-amber-300", bad: "text-rose-300", gold: "text-amber-300" }[tone];
  return (
    <div className={cn("rounded-xl border border-zinc-800/80 bg-zinc-950/40 p-4", className)}>
      <p className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">{label}</p>
      <p className={cn("mt-1.5 text-2xl font-semibold tabular-nums tracking-tight", color)}>{value}</p>
      {sub && <p className="mt-1 text-xs leading-snug text-zinc-500">{sub}</p>}
    </div>
  );
}

export function Eyebrow({ children, className }: { children: React.ReactNode; className?: string }) {
  return <p className={cn("text-[11px] font-semibold uppercase tracking-[0.16em] text-amber-300/80", className)}>{children}</p>;
}

/** 0.923 -> "92%" (or "92.3%" with digits). Null-safe. */
export function pct(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return `${(value * 100).toFixed(digits)}%`;
}

/** The 95% interval of a rate as "[82–97%]". */
export function pctRange(lo: number, hi: number): string {
  return `[${Math.round(lo * 100)}–${Math.round(hi * 100)}%]`;
}

/** Wraps `text` so the first match of `span` is highlighted; whitespace and case are matched loosely. */
export function MarkSpan({ text, spans }: { text: string; spans: string[] }) {
  if (!text) return null;
  const usable = spans.map((x) => x.trim()).filter((x) => x.length >= 8);
  for (const span of usable) {
    const pattern = span
      .split(/\s+/)
      .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
      .join("\\s+");
    const hit = new RegExp(pattern, "i").exec(text);
    if (hit) {
      const start = hit.index;
      const end = start + hit[0].length;
      return (
        <>
          {text.slice(0, start)}
          <mark className="evidence-span">{text.slice(start, end)}</mark>
          {text.slice(end)}
        </>
      );
    }
  }
  return <>{text}</>;
}
