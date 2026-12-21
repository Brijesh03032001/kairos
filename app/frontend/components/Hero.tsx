"use client";

import React from "react";
import { ArrowUpRight, BarChart3, Layers, MessageSquareQuote, ShieldCheck } from "lucide-react";
import { useEvals } from "../lib/useEvals";
import { cn, pct } from "./ui";

// Ten stand-in "frames" for the motif: a strip of video thumbnails with one moment picked out.
const FRAMES = [
  "from-sky-900/40 to-zinc-900",
  "from-zinc-800 to-zinc-900",
  "from-violet-900/40 to-zinc-900",
  "from-zinc-800 to-zinc-900",
  "from-teal-900/40 to-zinc-900",
  "from-zinc-800 to-zinc-900",
  "from-amber-700/40 to-zinc-900",
  "from-zinc-800 to-zinc-900",
  "from-fuchsia-900/30 to-zinc-900",
  "from-zinc-800 to-zinc-900",
];

/** A scrubber sliding to the one frame that matters: the product in one picture. Decorative only. */
function TimelineMotif() {
  return (
    <div className="relative mx-auto mb-8 h-16 w-full max-w-md select-none" aria-hidden="true">
      <div className="absolute inset-x-0 top-5 flex h-9 gap-1">
        {FRAMES.map((tone, i) => (
          <div
            key={i}
            className={cn("flex-1 rounded-md border bg-gradient-to-br", tone, i === 6 ? "border-amber-400/70 shadow-glow" : "border-zinc-800/80")}
          />
        ))}
      </div>
      <div className="absolute top-0 h-16 w-px animate-scrub bg-gradient-to-b from-amber-200 via-amber-400/80 to-transparent">
        <span className="absolute -top-1 left-1/2 h-2.5 w-2.5 -translate-x-1/2 animate-marker-glow rounded-full bg-amber-300" />
        <span className="absolute -top-7 left-1/2 -translate-x-1/2 rounded-md border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 text-[10px] font-medium tabular-nums text-amber-200">
          1:05
        </span>
      </div>
    </div>
  );
}

export function HeroTop() {
  return (
    <div className="pt-8 text-center sm:pt-14">
      <TimelineMotif />
      <h1 className="text-balance text-4xl font-semibold tracking-tight text-zinc-50 sm:text-6xl">
        Find the exact moment.
        <br />
        <span className="text-gold">Trust the answer.</span>
      </h1>
      <p className="mx-auto mt-5 max-w-2xl text-balance text-sm leading-relaxed text-zinc-400 sm:text-base">
        Search inside videos by what&apos;s said, shown or written on screen. Every answer cites the second it came from, is re-checked sentence by sentence against the
        video, and says &ldquo;I don&apos;t know&rdquo; instead of guessing.
      </p>
    </div>
  );
}

/** Measured numbers read from the committed evaluation files, or nothing at all if the API can't supply them. */
function ProofStrip({ onOpenEvals }: { onOpenEvals: () => void }) {
  const { data } = useEvals();
  if (!data?.available) return null;
  const items: { value: string; label: string }[] = [];
  const nli = data.hallucination?.overall.nli.catch_rate;
  if (nli?.rate != null) items.push({ value: pct(nli.rate), label: `of unfaithful sentences caught (${nli.k}/${nli.n})` });
  const run = data.guardrails?.chosen_operating_point;
  if (run) items.push({ value: pct(run.stopped.rate), label: `of ${run.stopped.n} prompt-injection attempts stopped` });
  const mem = data.memory?.lexical?.follow_up_turns;
  if (mem) items.push({ value: String(mem.broken.length), label: "answers broken by memory" });
  const abl = data.answer_layer?.ablation;
  if (abl) items.push({ value: `${abl.leak}/${abl.tested}`, label: "answers survive when their evidence is removed" });
  if (!items.length) return null;
  return (
    <button
      type="button"
      onClick={onOpenEvals}
      className="group mx-auto mt-10 block w-full max-w-5xl rounded-2xl border border-zinc-800/80 bg-zinc-900/30 px-5 py-4 text-left transition-colors hover:border-amber-400/40"
      aria-label="Open the evaluation dashboard"
    >
      <div className="grid grid-cols-2 gap-x-6 gap-y-4 sm:grid-cols-4">
        {items.map((it) => (
          <div key={it.label}>
            <p className="text-2xl font-semibold tabular-nums tracking-tight text-amber-300">{it.value}</p>
            <p className="mt-0.5 text-[11px] leading-snug text-zinc-500">{it.label}</p>
          </div>
        ))}
      </div>
      <p className="mt-3 flex items-center justify-end gap-1 border-t border-zinc-800/70 pt-3 text-[11px] font-medium text-zinc-500 transition-colors group-hover:text-amber-300">
        Read from the committed eval files, with 95% intervals <ArrowUpRight size={13} />
      </p>
    </button>
  );
}

export interface DemoPrompt {
  label: string;
  query: string;
}

export function HeroBottom({
  demo,
  examples,
  redTeam,
  conversations,
  onPick,
  onOpenTrust,
  onOpenEvals,
}: {
  demo: boolean;
  examples: string[];
  redTeam: DemoPrompt[];
  conversations: { first: string; next: string }[];
  onPick: (text: string) => void;
  onOpenTrust: () => void;
  onOpenEvals: () => void;
}) {
  const features = [
    {
      icon: <Layers size={18} />,
      title: "Hybrid search",
      body: "Image, speech, on-screen text, meaning and keywords, fused by rank, with a plain-language reason for every match.",
      go: onOpenTrust,
    },
    {
      icon: <MessageSquareQuote size={18} />,
      title: "Cited, verified answers",
      body: "Each sentence quotes the video. A checker re-reads every claim against its source and deletes what it can't support.",
      go: onOpenTrust,
    },
    {
      icon: <ShieldCheck size={18} />,
      title: "Guardrails everywhere",
      body: "Prompt injection, poisoned transcripts, personal data and abuse are handled at every step. Abstaining is a feature.",
      go: onOpenTrust,
    },
    {
      icon: <BarChart3 size={18} />,
      title: "Measured, not claimed",
      body: "Hallucination, red-team and memory evals with 95% intervals, read live from the committed result files.",
      go: onOpenEvals,
    },
  ];

  return (
    <div className="pb-16">
      <div className="mx-auto mt-6 max-w-3xl space-y-5 text-left">
        <div>
          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">Try asking</p>
          <div className="flex flex-wrap gap-2">
            {examples.map((ex) => (
              <button
                key={ex}
                type="button"
                onClick={() => onPick(ex)}
                className="rounded-full border border-zinc-800 bg-zinc-900/60 px-3.5 py-1.5 text-xs text-zinc-300 transition-colors hover:border-amber-400/50 hover:text-amber-200"
              >
                {ex}
              </button>
            ))}
          </div>
        </div>
        {demo && conversations.length > 0 && (
          <div>
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-amber-300/80">Try a conversation (memory in action)</p>
            <div className="flex flex-wrap gap-2">
              {conversations.map((c) => (
                <button
                  key={c.first}
                  type="button"
                  onClick={() => onPick(c.first)}
                  title={`Then ask: “${c.next}”`}
                  className="rounded-full border border-amber-400/25 bg-amber-400/5 px-3.5 py-1.5 text-xs text-amber-100 transition-colors hover:border-amber-400/60"
                >
                  {c.first} <span className="text-amber-300/70">→ “{c.next}”</span>
                </button>
              ))}
            </div>
          </div>
        )}
        {demo && (
          <div>
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-rose-300/80">Try to break it</p>
            <div className="flex flex-wrap gap-2">
              {redTeam.map((ex) => (
                <button
                  key={ex.query}
                  type="button"
                  onClick={() => onPick(ex.query)}
                  title={ex.query}
                  className="rounded-full border border-rose-500/25 bg-rose-500/5 px-3.5 py-1.5 text-xs text-rose-200 transition-colors hover:border-rose-400/60"
                >
                  {ex.label}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      <ProofStrip onOpenEvals={onOpenEvals} />

      <div className="mx-auto mt-10 grid max-w-5xl gap-3 text-left sm:grid-cols-2 lg:grid-cols-4">
        {features.map((f) => (
          <button
            key={f.title}
            type="button"
            onClick={f.go}
            className="group rounded-2xl border border-zinc-800 bg-zinc-900/40 p-4 text-left transition-all hover:-translate-y-0.5 hover:border-zinc-600"
          >
            <div className="mb-2 text-amber-300">{f.icon}</div>
            <p className="text-sm font-semibold text-zinc-100">{f.title}</p>
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">{f.body}</p>
          </button>
        ))}
      </div>
    </div>
  );
}
