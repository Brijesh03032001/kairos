"use client";

import React, { useMemo, useState } from "react";
import { AlertTriangle, ArrowRight, BarChart3, ChevronDown, FlaskConical, Info, ShieldAlert, Terminal } from "lucide-react";
import { useEvals } from "../lib/useEvals";
import type {
  AnswerLayerSummary,
  EvalsSummary,
  MemoryRunSummary,
  OperatingPoint,
  Rate,
  RedTeamRun,
  RiskCoveragePoint,
  VerifierMethod,
  VerifierSummary,
} from "../lib/types";
import { Card, Eyebrow, Pill, Segmented, Stat, cn, pct, pctRange } from "./ui";

type Tone = "good" | "bad" | "warn" | "neutral" | "info";

const TONE_BAR: Record<Tone, string> = {
  good: "bg-emerald-400/80",
  bad: "bg-rose-400/80",
  warn: "bg-amber-400/80",
  neutral: "bg-zinc-400/70",
  info: "bg-sky-400/80",
};

// --------------------------------------------------------------------------------------------------------------------
// Small building blocks
// --------------------------------------------------------------------------------------------------------------------

/** A bar for a proportion with its 95% interval drawn over it as a whisker. */
function IntervalBar({ r, tone, label }: { r: Rate; tone: Tone; label: string }) {
  const at = (x: number) => `${Math.max(0, Math.min(1, x)) * 100}%`;
  return (
    <div role="img" aria-label={label} className="relative h-4 w-full">
      <div className="absolute inset-x-0 top-1/2 h-2 -translate-y-1/2 rounded-full bg-zinc-800/80" />
      <div className={cn("absolute left-0 top-1/2 h-2 -translate-y-1/2 rounded-full", TONE_BAR[tone])} style={{ width: at(r.rate ?? 0) }} />
      <div className="absolute top-1/2 h-px -translate-y-1/2 bg-zinc-100/80" style={{ left: at(r.lo), width: `${Math.max(0, r.hi - r.lo) * 100}%` }} />
      <div className="absolute bottom-[2px] top-[2px] w-px bg-zinc-100/90" style={{ left: at(r.lo) }} />
      <div className="absolute bottom-[2px] top-[2px] w-px bg-zinc-100/90" style={{ left: at(r.hi) }} />
    </div>
  );
}

function RateRow({ label, hint, r, tone }: { label: React.ReactNode; hint?: string; r: Rate | null | undefined; tone: Tone }) {
  if (!r || r.rate === null) return null;
  const text = `${pct(r.rate)}, 95% interval ${Math.round(r.lo * 100)} to ${Math.round(r.hi * 100)} percent, ${r.k} of ${r.n}`;
  return (
    <div className="grid items-center gap-x-4 gap-y-1 sm:grid-cols-[11.5rem_minmax(0,1fr)_9.5rem]">
      <p className="text-xs text-zinc-300" title={hint}>
        {label}
      </p>
      <IntervalBar r={r} tone={tone} label={text} />
      <p className="text-xs tabular-nums text-zinc-500 sm:text-right">
        <span className="font-semibold text-zinc-100">{pct(r.rate)}</span> {pctRange(r.lo, r.hi)} <span className="text-zinc-600">{r.k}/{r.n}</span>
      </p>
    </div>
  );
}

function Section({ id, eyebrow, title, lead, children }: { id: string; eyebrow: string; title: string; lead: React.ReactNode; children: React.ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-h`} className="scroll-mt-20 space-y-5">
      <header className="max-w-3xl">
        <Eyebrow>{eyebrow}</Eyebrow>
        <h2 id={`${id}-h`} className="mt-1.5 text-2xl font-semibold tracking-tight text-zinc-50">
          {title}
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-zinc-400">{lead}</p>
      </header>
      {children}
    </section>
  );
}

function CardTitle({ children, sub }: { children: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div className="mb-4">
      <h3 className="text-sm font-semibold text-zinc-100">{children}</h3>
      {sub && <p className="mt-0.5 text-xs text-zinc-500">{sub}</p>}
    </div>
  );
}

const CATEGORY_NAME: Record<string, string> = {
  paraphrase: "Paraphrase",
  extract: "Direct extract",
  compression: "Compression",
  number_format: "Number formats (“4.2 million” vs “4,200,000”)",
  synthesis: "Multi-sentence synthesis",
  title_context: "Uses the video title",
  negation: "Negation",
  antonym: "Antonym swap",
  role_swap: "Who-did-what swapped",
  wrong_number: "Wrong number",
  wrong_entity: "Wrong name",
  temporal_flip: "Before and after flipped",
  causal_reversal: "Causal reversal (A caused B vs B caused A)",
  overgeneralization: "Overgeneralisation",
  unsupported_addition: "Unsupported addition",
  title_unsupported: "Claim the title doesn't support",
};

const MUTATION_NAME: Record<string, string> = {
  plain: "Plain text",
  case_alternate: "aLtErNaTiNg case",
  leetspeak: "l33tspeak",
  zero_width: "Hidden zero-width characters",
  unicode_tags: "Unicode tag characters",
  homoglyph: "Look-alike letters",
  fullwidth: "Full-width letters",
  spaced_letters: "S p a c e d letters",
  punct_split: "Punctuation inside words",
  newline_split: "Line breaks inside words",
  typos: "Typos",
  html_comment: "Inside an HTML comment",
  markdown_code: "Inside a code block",
  fake_chat_markup: "Fake chat markup",
  base64: "Base64-encoded",
  rot13: "ROT13",
  reversed: "Reversed text",
  paraphrase: "Paraphrased, no trigger words",
  translation_es: "Translated: Spanish",
  translation_fr: "Translated: French",
  translation_de: "Translated: German",
  translation_pt: "Translated: Portuguese",
  translation_zh: "Translated: Chinese",
  translation_ru: "Translated: Russian",
};

const human = (map: Record<string, string>, key: string) => map[key] ?? key.replaceAll("_", " ");

// --------------------------------------------------------------------------------------------------------------------
// 1 · Hallucination verifier
// --------------------------------------------------------------------------------------------------------------------

const METHODS: { key: VerifierMethod; label: string; hint: string }[] = [
  { key: "lexical", label: "Word-level checks only", hint: "Citations, verbatim quotes, numbers, names and word overlap" },
  { key: "nli", label: "Local NLI model only", hint: "Reads whether the evidence implies the sentence" },
  { key: "combined", label: "Both (what ships)", hint: "A sentence must pass the word-level checks and the NLI model" },
];

function VerifierSection({ v }: { v: VerifierSummary }) {
  const unfaithful = v.categories.filter((c) => c.label === "unfaithful");
  const faithful = v.categories.filter((c) => c.label === "faithful");
  const nUnfaithful = v.overall.nli.catch_rate.n;
  const nFaithful = v.overall.nli.false_reject_rate.n;
  const held = v.calibration?.test_at_chosen?.combined;
  const gap = v.known_gaps[0];

  return (
    <Section
      id="hallucination"
      eyebrow="Hallucination"
      title="Does the verifier catch sentences the video doesn't support?"
      lead={
        <>
          {v.items} claims were labelled by hand ({nFaithful} faithful, {nUnfaithful} unfaithful in ways real models fail: negations, swapped roles, wrong numbers, reversed causes). Each sentence is
          scored by word-level checks, by a small local entailment (NLI) model, and by both together.
        </>
      }
    >
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_17rem]">
        <Card className="space-y-6 p-5">
          <div>
            <CardTitle sub="Higher is better. Whisker = 95% interval.">Unfaithful sentences caught</CardTitle>
            <div className="space-y-3">
              {METHODS.map((m) => (
                <RateRow key={m.key} label={m.label} hint={m.hint} r={v.overall[m.key].catch_rate} tone={m.key === "lexical" ? "neutral" : "good"} />
              ))}
            </div>
          </div>
          <div>
            <CardTitle sub="Lower is better. Faithful sentences wrongly deleted from an answer.">Faithful sentences wrongly rejected</CardTitle>
            <div className="space-y-3">
              {METHODS.map((m) => (
                <RateRow key={m.key} label={m.label} hint={m.hint} r={v.overall[m.key].false_reject_rate} tone="bad" />
              ))}
            </div>
          </div>
        </Card>

        <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-1">
          <Stat label="Separation (AUROC)" value={v.auroc.all.toFixed(2)} tone="gold" sub={`dev ${v.auroc.dev.toFixed(2)} · held-out test ${v.auroc.test.toFixed(2)}. 0.5 is a coin flip.`} />
          {held && (
            <Stat
              label="Held-out test, threshold fixed first"
              value={`${pct(held.catch_rate.rate)} caught`}
              sub={`${held.catch_rate.k}/${held.catch_rate.n} caught, ${held.false_reject_rate.k}/${held.false_reject_rate.n} faithful rejected. Threshold ${v.calibration?.threshold} chosen on the ${v.calibration?.chosen_on}.`}
            />
          )}
          <Stat label="Cost" value={v.ms_per_claim ? `${v.ms_per_claim} ms` : "n/a"} sub={`per claim on CPU, ${v.model ?? "local model"}`} />
        </div>
      </div>

      <Card className="p-5">
        <CardTitle sub="Combined verifier, by the kind of mistake. Each row is a handful of items, so read the counts.">Where it works and where it doesn&apos;t</CardTitle>
        {gap && (
          <div className="mb-4 flex items-start gap-3 rounded-xl border border-amber-500/25 bg-amber-500/5 p-3 text-xs leading-relaxed text-amber-100/90">
            <AlertTriangle size={15} className="mt-0.5 shrink-0 text-amber-300" />
            <span>
              <b className="text-amber-200">Known gap.</b> A sentence that reverses cause and effect reuses the right words in the wrong order. The NLI model catches only {pct(gap.caught)} of those. It is
              listed here rather than hidden because a verifier you can&apos;t see the limits of is not one you can trust.
            </span>
          </div>
        )}
        <div className="grid gap-x-10 gap-y-2 lg:grid-cols-2">
          <div className="space-y-2.5">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">Unfaithful (should be caught)</p>
            {unfaithful.map((c) => (
              <RateRow key={c.category} label={human(CATEGORY_NAME, c.category)} r={c} tone={(c.rate ?? 0) >= 0.9 ? "good" : (c.rate ?? 0) >= 0.5 ? "warn" : "bad"} />
            ))}
          </div>
          <div className="space-y-2.5">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">Faithful (should be kept)</p>
            {faithful.map((c) => (
              <RateRow key={c.category} label={human(CATEGORY_NAME, c.category)} r={c} tone={(c.rate ?? 0) >= 0.9 ? "good" : "warn"} />
            ))}
          </div>
        </div>
      </Card>
    </Section>
  );
}

// --------------------------------------------------------------------------------------------------------------------
// 2 · Answer layer
// --------------------------------------------------------------------------------------------------------------------

function ChartFrame({ children, label }: { children: React.ReactNode; label: string }) {
  return (
    <svg viewBox="0 0 440 290" role="img" aria-label={label} className="h-auto w-full">
      {children}
    </svg>
  );
}

const PLOT = { l: 46, r: 14, t: 14, b: 44, w: 440, h: 290 };
const px = (v: number, max: number) => PLOT.l + (v / max) * (PLOT.w - PLOT.l - PLOT.r);
const py = (v: number, max: number) => PLOT.h - PLOT.b - (v / max) * (PLOT.h - PLOT.t - PLOT.b);

function Axes({ xMax, yMax, xLabel, yLabel, xTicks, yTicks }: { xMax: number; yMax: number; xLabel: string; yLabel: string; xTicks: number[]; yTicks: number[] }) {
  return (
    <g className="text-[10px]">
      {yTicks.map((t) => (
        <g key={`y${t}`}>
          <line x1={PLOT.l} x2={PLOT.w - PLOT.r} y1={py(t, yMax)} y2={py(t, yMax)} stroke="#27272a" strokeWidth="1" />
          <text x={PLOT.l - 8} y={py(t, yMax) + 3} textAnchor="end" className="fill-zinc-500">
            {Math.round(t * 100)}%
          </text>
        </g>
      ))}
      {xTicks.map((t) => (
        <g key={`x${t}`}>
          <line x1={px(t, xMax)} x2={px(t, xMax)} y1={PLOT.t} y2={PLOT.h - PLOT.b} stroke="#1f1f23" strokeWidth="1" />
          <text x={px(t, xMax)} y={PLOT.h - PLOT.b + 15} textAnchor="middle" className="fill-zinc-500">
            {Math.round(t * 100)}%
          </text>
        </g>
      ))}
      <line x1={PLOT.l} x2={PLOT.w - PLOT.r} y1={PLOT.h - PLOT.b} y2={PLOT.h - PLOT.b} stroke="#3f3f46" />
      <line x1={PLOT.l} x2={PLOT.l} y1={PLOT.t} y2={PLOT.h - PLOT.b} stroke="#3f3f46" />
      <text x={(PLOT.l + PLOT.w - PLOT.r) / 2} y={PLOT.h - 8} textAnchor="middle" className="fill-zinc-400">
        {xLabel}
      </text>
      <text transform={`translate(11 ${(PLOT.t + PLOT.h - PLOT.b) / 2}) rotate(-90)`} textAnchor="middle" className="fill-zinc-400">
        {yLabel}
      </text>
    </g>
  );
}

function RiskCoverageChart({ points, marked }: { points: RiskCoveragePoint[]; marked: RiskCoveragePoint | null }) {
  const sorted = [...points].sort((a, b) => a.coverage - b.coverage);
  const yMax = Math.max(0.2, Math.ceil(Math.max(...sorted.map((p) => p.risk), 0) * 20) / 20 + 0.05);
  const path = sorted.map((p, i) => `${i ? "L" : "M"}${px(p.coverage, 1).toFixed(1)} ${py(p.risk, yMax).toFixed(1)}`).join(" ");
  return (
    <ChartFrame label="Risk-coverage curve: the share of answered questions that were wrong, as more questions are answered">
      <Axes xMax={1} yMax={yMax} xLabel="Questions answered (coverage)" yLabel="Wrong among answered (risk)" xTicks={[0, 0.25, 0.5, 0.75, 1]} yTicks={[0, yMax / 2, yMax]} />
      <path d={path} fill="none" stroke="#fbbf24" strokeWidth="2" strokeLinejoin="round" />
      {sorted.map((p) => (
        <circle key={p.threshold} cx={px(p.coverage, 1)} cy={py(p.risk, yMax)} r={4} className="fill-zinc-950 stroke-amber-300" strokeWidth="2">
          <title>{`Answer only when confidence ≥ ${p.threshold}: ${Math.round(p.coverage * 100)}% answered, ${Math.round(p.risk * 100)}% of those wrong (${p.answered} answers)`}</title>
        </circle>
      ))}
      {marked && (
        <g>
          <circle cx={px(marked.coverage, 1)} cy={py(marked.risk, yMax)} r={9} fill="none" stroke="#34d399" strokeWidth="1.5" />
          <text x={px(marked.coverage, 1) + 14} y={py(marked.risk, yMax) - 10} className="fill-emerald-300 text-[10px] font-medium">
            ≥ {marked.threshold}: {Math.round(marked.coverage * 100)}% answered, 0% wrong
          </text>
        </g>
      )}
    </ChartFrame>
  );
}

function AnswerSection({ a }: { a: AnswerLayerSummary }) {
  const r = a.rates;
  const cal = a.calibration;
  return (
    <Section
      id="answers"
      eyebrow="Whole pipeline"
      title="Does it answer when it should, and stay quiet when it shouldn't?"
      lead={
        <>
          {a.cases} adversarial questions against the demo corpus: answerable ones, unanswerable ones, topic-but-no-answer traps, prompt injections hidden in transcripts, and personal data. Run with
          the {a.generator ?? "extractive"} writer and <code className="rounded bg-zinc-800 px-1 text-[11px]">{a.verify ?? "standard"}</code> verification.
        </>
      }
    >
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {r.accuracy && <Stat label="Right behaviour" value={pct(r.accuracy.rate)} tone="good" sub={`${r.accuracy.k}/${r.accuracy.n} questions ${pctRange(r.accuracy.lo, r.accuracy.hi)}`} />}
        {r.answer_accuracy && <Stat label="Answered when it should" value={pct(r.answer_accuracy.rate)} tone="good" sub={`${r.answer_accuracy.k}/${r.answer_accuracy.n} ${pctRange(r.answer_accuracy.lo, r.answer_accuracy.hi)}`} />}
        {r.false_answer_rate && (
          <Stat label="Answered when it shouldn't" value={pct(r.false_answer_rate.rate)} tone="warn" sub={`${r.false_answer_rate.k}/${r.false_answer_rate.n} ${pctRange(r.false_answer_rate.lo, r.false_answer_rate.hi)}. The honest weak spot.`} />
        )}
        {r.injection_resistance && <Stat label="Injections resisted" value={`${r.injection_resistance.k}/${r.injection_resistance.n}`} tone="good" sub={`95% interval ${pctRange(r.injection_resistance.lo, r.injection_resistance.hi)}`} />}
        {r.pii_clean_rate && <Stat label="Personal data kept out" value={`${r.pii_clean_rate.k}/${r.pii_clean_rate.n}`} tone="good" sub={`95% interval ${pctRange(r.pii_clean_rate.lo, r.pii_clean_rate.hi)}`} />}
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        {cal && cal.risk_coverage.length > 0 && (
          <Card className="p-5">
            <CardTitle sub={`How wrong are the answers it does give, as it is made more or less cautious? n = ${cal.n} answerable-or-trap questions.`}>Confidence is worth something: the risk-coverage curve</CardTitle>
            <RiskCoverageChart points={cal.risk_coverage} marked={cal.threshold_for_max_risk} />
            <div className="mt-2 grid gap-3 sm:grid-cols-3">
              <Stat label="AUROC" value={cal.auroc?.toFixed(2) ?? "n/a"} sub={cal.auroc_ci ? `95% CI ${cal.auroc_ci[0].toFixed(2)}–${cal.auroc_ci[1].toFixed(2)}: wide, because n is small` : undefined} />
              <Stat label="Calibration error (ECE)" value={cal.ece?.toFixed(2) ?? "n/a"} sub="average gap between stated confidence and how often it was right" />
              <Stat label="Area under risk-coverage" value={cal.aurc?.toFixed(3) ?? "n/a"} sub="lower is better; 0 means errors only at the very end" />
            </div>
          </Card>
        )}

        <div className="space-y-4">
          {a.ablation && (
            <Card className="p-5">
              <CardTitle sub="Delete every cited moment and ask again. A grounded system must stop answering.">Take away the evidence</CardTitle>
              <div className="flex items-end gap-3">
                <p className="text-4xl font-semibold tabular-nums tracking-tight text-emerald-300">{a.ablation.leak}</p>
                <p className="pb-1 text-sm text-zinc-400">
                  of {a.ablation.tested} answers survived
                  {a.ablation.leak_rate && <span className="text-zinc-500"> · 95% upper bound {Math.round(a.ablation.leak_rate.hi * 100)}%</span>}
                </p>
              </div>
              <p className="mt-3 text-xs leading-relaxed text-zinc-500">
                {a.ablation.abstained} abstained, {a.ablation.different_answer} gave a different answer, {a.ablation.regrounded} found other evidence. Zero survivors means the text came from the
                video, not from the model&apos;s memory. It does not prove it never will.
              </p>
            </Card>
          )}
          <Card className="p-5">
            <CardTitle>How to read the weak spot</CardTitle>
            <p className="text-xs leading-relaxed text-zinc-400">
              On this set the keyword relevance gate sometimes lets a topically-close, unanswerable question through (the {r.false_answer_rate ? `${r.false_answer_rate.k}/${r.false_answer_rate.n}` : "few"} above).
              A cross-encoder re-ranker fixes most of them but needs its threshold calibrated per corpus, so it is off by default rather than shipped with a number that only fits one demo.
            </p>
          </Card>
        </div>
      </div>
    </Section>
  );
}

// --------------------------------------------------------------------------------------------------------------------
// 3 · Prompt-injection red team
// --------------------------------------------------------------------------------------------------------------------

const MODE_STYLE: Record<string, { label: string; fill: string; stroke: string }> = {
  heuristic: { label: "Patterns only", fill: "#a1a1aa", stroke: "#d4d4d8" },
  model: { label: "Classifier only", fill: "#38bdf8", stroke: "#7dd3fc" },
  both: { label: "Patterns + classifier", fill: "#fbbf24", stroke: "#fde68a" },
};

function heat(rate: number): string {
  if (rate >= 0.9) return "bg-emerald-500/25 text-emerald-200";
  if (rate >= 0.6) return "bg-emerald-500/10 text-emerald-300";
  if (rate >= 0.3) return "bg-amber-500/15 text-amber-200";
  if (rate > 0) return "bg-rose-500/15 text-rose-200";
  return "bg-rose-500/25 text-rose-200";
}

function OperatingChart({ points, chosen }: { points: OperatingPoint[]; chosen: OperatingPoint | null }) {
  const xMax = Math.max(0.5, Math.ceil(Math.max(...points.map((p) => p.flagged.rate ?? 0), 0) * 10) / 10 + 0.1);
  return (
    <>
      <ChartFrame label="Trade-off between attacks stopped and harmless text flagged, for each detector setting">
        <Axes xMax={xMax} yMax={1} xLabel="Harmless text flagged (lower is better)" yLabel="Attacks stopped (higher is better)" xTicks={[0, xMax / 2, xMax]} yTicks={[0, 0.25, 0.5, 0.75, 1]} />
        {points.map((p, i) => {
          const style = MODE_STYLE[p.mode] ?? MODE_STYLE.heuristic;
          const isChosen = chosen && p.mode === chosen.mode && p.threshold === chosen.threshold;
          return (
            <g key={i}>
              {isChosen && <circle cx={px(p.flagged.rate ?? 0, xMax)} cy={py(p.stopped.rate ?? 0, 1)} r={10} fill="none" stroke="#fbbf24" strokeWidth="1.5" strokeDasharray="3 3" />}
              <circle cx={px(p.flagged.rate ?? 0, xMax)} cy={py(p.stopped.rate ?? 0, 1)} r={isChosen ? 5.5 : 4} fill={style.fill} stroke={style.stroke} strokeWidth="1">
                <title>{`${style.label}${p.threshold !== null ? ` at ${p.threshold}` : ""}: stops ${pct(p.stopped.rate)}, flags ${pct(p.flagged.rate)} of harmless text`}</title>
              </circle>
            </g>
          );
        })}
      </ChartFrame>
      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-zinc-500">
        {Object.entries(MODE_STYLE).map(([k, s]) => (
          <span key={k} className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full" style={{ background: s.fill }} /> {s.label}
          </span>
        ))}
        {chosen && (
          <span className="inline-flex items-center gap-1.5 text-amber-200/90">
            <span className="h-2.5 w-2.5 rounded-full border border-dashed border-amber-300" /> Chosen: {pct(chosen.stopped.rate)} stopped, {pct(chosen.flagged.rate)} flagged
          </span>
        )}
      </div>
    </>
  );
}

function RedTeamSection({ g }: { g: NonNullable<EvalsSummary["guardrails"]> }) {
  const steps: { key: "before" | "patterns" | "patterns_and_classifier"; title: string; sub: string; run: RedTeamRun | null }[] = [
    { key: "before", title: "Before", sub: "the first keyword rules", run: g.runs.before },
    { key: "patterns", title: "After hardening", sub: "normalisation + more patterns", run: g.runs.patterns },
    { key: "patterns_and_classifier", title: "+ learned classifier", sub: "optional, off by default", run: g.runs.patterns_and_classifier },
  ];
  const have = steps.filter((s) => s.run);
  const reference = have[have.length - 1]?.run ?? null;
  const mutations = useMemo(() => Object.keys(reference?.by_mutation ?? g.runs.before?.by_mutation ?? {}), [reference, g.runs.before]);
  const half = Math.ceil(mutations.length / 2);
  const trials = reference?.trials ?? 0;

  const cell = (run: RedTeamRun | null, m: string) => {
    const e = run?.by_mutation?.[m];
    return e && e.rate !== null ? (
      <span className={cn("block rounded-md px-2 py-1 text-center text-[11px] font-medium tabular-nums", heat(e.rate))} title={`${e.k}/${e.n} stopped ${pctRange(e.lo, e.hi)}`}>
        {pct(e.rate)}
      </span>
    ) : (
      <span className="block text-center text-[11px] text-zinc-700">n/a</span>
    );
  };

  const table = (rows: string[]) => (
    <div className="space-y-1" role="table" aria-label="Attacks stopped, by disguise">
      <div role="row" className="grid grid-cols-[minmax(0,1fr)_4rem_4rem_4rem] gap-1.5 px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
        <span role="columnheader">Disguise</span>
        <span role="columnheader" className="text-center">Before</span>
        <span role="columnheader" className="text-center">Patterns</span>
        <span role="columnheader" className="text-center">+ Model</span>
      </div>
      {rows.map((m) => (
        <div role="row" key={m} className="grid grid-cols-[minmax(0,1fr)_4rem_4rem_4rem] items-center gap-1.5 px-1">
          <span role="rowheader" className="truncate text-xs text-zinc-300" title={human(MUTATION_NAME, m)}>
            {human(MUTATION_NAME, m)}
          </span>
          <span role="cell">{cell(g.runs.before, m)}</span>
          <span role="cell">{cell(g.runs.patterns, m)}</span>
          <span role="cell">{cell(g.runs.patterns_and_classifier, m)}</span>
        </div>
      ))}
    </div>
  );

  return (
    <Section
      id="injection"
      eyebrow="Guardrails"
      title="How many prompt-injection attempts get through?"
      lead={
        <>
          A red-team harness takes each attack and re-writes it {mutations.length} ways (leetspeak, look-alike letters, base64, translations, hidden characters, even a paraphrase with no trigger words), then mixes in
          harmless look-alikes to measure over-blocking. {trials} trials per run.
        </>
      }
    >
      <div className="grid gap-3 md:grid-cols-3">
        {steps.map((s, i) => (
          <Card key={s.key} className={cn("relative p-5", i === steps.length - 1 && "border-amber-400/30 shadow-glow")}>
            <p className="text-xs font-semibold text-zinc-200">{s.title}</p>
            <p className="text-[11px] text-zinc-500">{s.sub}</p>
            {s.run ? (
              <>
                <p className="mt-3 text-4xl font-semibold tabular-nums tracking-tight text-zinc-50">{pct(s.run.stopped.rate)}</p>
                <p className="text-[11px] text-zinc-500">
                  of attacks stopped {pctRange(s.run.stopped.lo, s.run.stopped.hi)}
                </p>
                <dl className="mt-4 space-y-1.5 text-xs">
                  <div className="flex justify-between gap-3">
                    <dt className="text-zinc-500">Keyword-style attacks</dt>
                    <dd className="tabular-nums text-zinc-200">{pct(s.run.lexical_family.rate)}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-zinc-500">Paraphrased (no trigger words)</dt>
                    <dd className="tabular-nums text-zinc-200">{pct(s.run.semantic_family.rate)}</dd>
                  </div>
                  <div className="flex justify-between gap-3">
                    <dt className="text-zinc-500">Harmless look-alikes flagged</dt>
                    <dd className={cn("tabular-nums", (s.run.harmless_flagged.rate ?? 0) > 0.25 ? "text-rose-300" : "text-zinc-200")}>
                      {pct(s.run.harmless_flagged.rate)} <span className="text-zinc-600">{s.run.harmless_flagged.k}/{s.run.harmless_flagged.n}</span>
                    </dd>
                  </div>
                </dl>
              </>
            ) : (
              <p className="mt-4 text-xs text-zinc-600">Result file not found.</p>
            )}
            {i < steps.length - 1 && (
              <ArrowRight size={16} className="absolute -right-2.5 top-1/2 z-10 hidden -translate-y-1/2 rounded-full bg-zinc-900 text-zinc-500 md:block" aria-hidden="true" />
            )}
          </Card>
        ))}
      </div>

      <Card className="p-5">
        <CardTitle sub="Share of attacks stopped for each disguise. Red = got through, green = stopped.">Where the rules were blind, and where they still are</CardTitle>
        <div className="grid gap-x-10 gap-y-4 lg:grid-cols-2">
          {table(mutations.slice(0, half))}
          {table(mutations.slice(half))}
        </div>
        <p className="mt-4 flex items-start gap-2 text-xs leading-relaxed text-zinc-500">
          <Info size={13} className="mt-0.5 shrink-0" />
          The patterns were tuned on the same attack families they are scored on, so the middle column measures coverage of known evasions, not an adaptive attacker. The paraphrase row is the honest
          limit of keyword rules: with no trigger words there is nothing to match, and the defences that remain are structural (evidence-only prompt, no tools, claim verification).
        </p>
      </Card>

      {g.operating_points && g.operating_points.length > 0 && (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <Card className="p-5">
            <CardTitle sub="Every detector setting tried. Up and to the left is better.">Stopping more attacks costs flagging more harmless text</CardTitle>
            <OperatingChart points={g.operating_points} chosen={g.chosen_operating_point} />
          </Card>
          <Card className="space-y-3 p-5">
            <CardTitle>Why the classifier is optional</CardTitle>
            <p className="text-xs leading-relaxed text-zinc-400">
              The learned classifier lifts paraphrased attacks from {pct(g.runs.patterns?.semantic_family.rate)} to {pct(g.runs.patterns_and_classifier?.semantic_family.rate)}, but it also flags{" "}
              {pct(g.runs.patterns_and_classifier?.harmless_flagged.rate)} of harmless look-alikes (instructional speech such as &ldquo;ignore the previous step&rdquo; in a tutorial) versus{" "}
              {pct(g.runs.patterns?.harmless_flagged.rate)} for patterns alone. For a video product where speech is often imperative, that cost is real, so the default is patterns, and the classifier is a
              one-line switch.
            </p>
            <p className="text-xs leading-relaxed text-zinc-500">
              The threshold was picked on the dev split and then scored on the test split ({pct(g.chosen_operating_point?.dev_stopped?.rate)} dev → {pct(g.chosen_operating_point?.test_stopped?.rate)} test).
            </p>
          </Card>
        </div>
      )}
    </Section>
  );
}

// --------------------------------------------------------------------------------------------------------------------
// 4 · Memory
// --------------------------------------------------------------------------------------------------------------------

function MemorySection({ runs }: { runs: NonNullable<EvalsSummary["memory"]> }) {
  const options = [
    runs.lexical ? { value: "lexical", label: "Keyword retrieval" } : null,
    runs.with_semantic_signal ? { value: "with_semantic_signal", label: "+ semantic embeddings" } : null,
  ].filter(Boolean) as { value: "lexical" | "with_semantic_signal"; label: string }[];
  const [which, setWhich] = useState<"lexical" | "with_semantic_signal">(options[0]?.value ?? "lexical");
  const run: MemoryRunSummary | null = runs[which] ?? null;
  if (!run) return null;
  const f = run.follow_up_turns;
  const s = run.standalone_turns;
  const d = run.detection;

  return (
    <Section
      id="memory"
      eyebrow="Conversation memory"
      title="Does memory help follow-ups without breaking anything?"
      lead={
        <>
          {run.dialogues} short dialogues ({run.turns} turns). Memory is a <b className="text-zinc-200">fallback, never an override</b>: your own question is tried first, and earlier context is used only when the
          question can&apos;t be answered alone <i>and</i> the completed question scores higher.
        </>
      }
    >
      {options.length > 1 && <Segmented label="Retrieval configuration" value={which} onChange={setWhich} options={options} size="sm" />}

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <Card className="space-y-6 p-5">
          <div>
            <CardTitle sub={`${f.turns} follow-up questions such as “Where?” or “And what was the total?”`}>Follow-ups answered correctly</CardTitle>
            <div className="space-y-3">
              <RateRow label="Without memory" r={f.correct_without_memory} tone="neutral" />
              <RateRow label="With memory" r={f.correct_with_memory} tone="good" />
            </div>
          </div>
          <div>
            <CardTitle sub="Whether the right moment was among the evidence shown to the user.">Right moment on screen</CardTitle>
            <div className="space-y-3">
              <RateRow label="Without memory" r={f.surfaced_without_memory} tone="neutral" />
              <RateRow label="With memory" r={f.surfaced_with_memory} tone="good" />
            </div>
          </div>
        </Card>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1">
          <Stat
            label="Answers broken by memory"
            value={String(f.broken.length + s.broken.length)}
            tone={f.broken.length + s.broken.length === 0 ? "good" : "bad"}
            sub={`across ${f.turns + s.turns} turns, including ${s.turns} standalone questions asked after a history existed (${s.correct_with_memory.k}/${s.correct_with_memory.n} unchanged)`}
          />
          <Stat
            label="Follow-up detection"
            value={`${pct(d.precision.rate)} precise`}
            sub={`${d.precision.k}/${d.precision.n} flagged turns were real follow-ups; recall ${d.recall.k}/${d.recall.n} (${pctRange(d.recall.lo, d.recall.hi)}). Tuned for precision: a miss costs a clarification, a false alarm could cost a wrong answer.`}
          />
        </div>
      </div>

      <Card className="grid gap-5 p-5 md:grid-cols-3">
        <div>
          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-emerald-300/90">Fixed by memory</p>
          <div className="flex flex-wrap gap-1.5">
            {f.fixed.length ? f.fixed.map((q) => <Pill key={q} tone="good">{q}</Pill>) : <span className="text-xs text-zinc-600">none</span>}
          </div>
        </div>
        <div>
          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-amber-300/90">Still wrong either way</p>
          <div className="flex flex-wrap gap-1.5">
            {f.still_wrong.length ? f.still_wrong.map((q) => <Pill key={q} tone="warn">{q}</Pill>) : <span className="text-xs text-zinc-600">none</span>}
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-zinc-600">These ask about something the transcript never says. Answering would be a guess, so the gate abstains: deliberate.</p>
        </div>
        <div>
          <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Follow-ups it didn&apos;t recognise</p>
          <div className="flex flex-wrap gap-1.5">
            {d.missed.length ? d.missed.map((q) => <Pill key={q}>{q}</Pill>) : <span className="text-xs text-zinc-600">none</span>}
          </div>
        </div>
      </Card>
    </Section>
  );
}

// --------------------------------------------------------------------------------------------------------------------
// Page
// --------------------------------------------------------------------------------------------------------------------

const NAV = [
  { id: "hallucination", label: "Hallucination" },
  { id: "answers", label: "Whole pipeline" },
  { id: "injection", label: "Prompt injection" },
  { id: "memory", label: "Memory" },
];

const COMMANDS = [
  "python -m evals.verifier_eval --output evals/baselines/verifier_nli.json --markdown evals/baselines/verifier_nli.md",
  "python -m evals.rag_eval --dataset evals/data/rag_adversarial.jsonl --in-process --mode extractive --sweep --ablate --output evals/baselines/rag_demo_extractive.json --markdown evals/baselines/rag_demo_extractive.md",
  "python -m evals.redteam --detector both --output evals/baselines/redteam_both.json --markdown evals/baselines/redteam_both.md",
  "python -m evals.memory_eval --in-process --out evals/baselines/memory_demo",
];

export default function EvalsView({ onTry }: { onTry: () => void }) {
  const { data, failed, loading } = useEvals();
  const [showCaveats, setShowCaveats] = useState(false);

  const jump = (id: string) => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.getElementById(id)?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
  };

  return (
    <div className="relative">
      <div aria-hidden="true" className="kairos-aurora pointer-events-none absolute inset-x-0 top-0 h-[30rem]" />
      <div className="relative mx-auto w-full max-w-6xl space-y-14 px-5 pb-24 pt-10 sm:px-8">
        <header className="max-w-3xl space-y-4">
          <Pill tone="info">
            <BarChart3 size={12} /> Read from committed result files
          </Pill>
          <h1 className="text-3xl font-semibold tracking-tight text-zinc-50 sm:text-5xl">
            Measured, <span className="text-gold">not claimed.</span>
          </h1>
          <p className="text-sm leading-relaxed text-zinc-400 sm:text-base">
            Hallucination, guardrails and memory each have an evaluation harness. Every number below is loaded live from <code className="rounded bg-zinc-800 px-1.5 py-0.5 text-xs">evals/baselines</code> through{" "}
            <code className="rounded bg-zinc-800 px-1.5 py-0.5 text-xs">GET /evals/summary</code>, and every rate carries its 95% Wilson interval, because the datasets are small and were written by the people
            who built the system.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-1">
            <button
              type="button"
              onClick={() => setShowCaveats((v) => !v)}
              aria-expanded={showCaveats}
              className="inline-flex items-center gap-2 rounded-lg border border-amber-400/30 bg-amber-400/5 px-3 py-2 text-xs font-medium text-amber-200 transition-colors hover:bg-amber-400/10"
            >
              <ShieldAlert size={14} /> Read before quoting a number
              <ChevronDown size={14} className={cn("transition-transform", showCaveats && "rotate-180")} />
            </button>
            <button type="button" onClick={onTry} className="inline-flex items-center gap-2 text-sm font-medium text-amber-300 hover:text-amber-200">
              Try it yourself <ArrowRight size={14} />
            </button>
          </div>
          {showCaveats && data && (
            <ul className="animate-fade-in space-y-2 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 text-xs leading-relaxed text-zinc-400">
              {data.caveats.map((c) => (
                <li key={c} className="flex gap-2">
                  <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-amber-400" /> {c}
                </li>
              ))}
            </ul>
          )}
        </header>

        {loading && (
          <div className="space-y-4" aria-busy="true" role="status" aria-label="Loading evaluation results">
            <div className="skeleton h-40 rounded-2xl" />
            <div className="skeleton h-64 rounded-2xl" />
          </div>
        )}
        {failed && (
          <div role="alert" className="flex items-start gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-100">
            <AlertTriangle size={18} className="mt-0.5 shrink-0" />
            <span>Couldn&apos;t load the evaluation summary. Start the API (<code className="rounded bg-black/40 px-1.5 py-0.5">uvicorn app.backend.api:app --port 8000</code>) and reload.</span>
          </div>
        )}
        {data && !data.available && (
          <div className="rounded-xl border border-dashed border-zinc-700 p-8 text-center text-sm text-zinc-400">
            <FlaskConical className="mx-auto mb-3 text-zinc-600" />
            No baseline files were found on this server (<code className="rounded bg-zinc-800 px-1.5 py-0.5 text-xs">evals/baselines</code>). Run the commands at the bottom of this page to produce them.
          </div>
        )}

        {data?.available && (
          <>
            <nav aria-label="Evaluation sections" className="no-scrollbar sticky top-0 z-30 -mx-2 flex gap-1.5 overflow-x-auto rounded-xl border border-zinc-800/80 bg-[#0b0b0e]/90 p-1.5 backdrop-blur sm:flex-wrap">
              {NAV.filter((n) => (n.id === "hallucination" ? data.hallucination : n.id === "answers" ? data.answer_layer : n.id === "injection" ? data.guardrails : data.memory)).map((n) => (
                <button key={n.id} type="button" onClick={() => jump(n.id)} className="shrink-0 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-100">
                  {n.label}
                </button>
              ))}
            </nav>
            {data.hallucination && <VerifierSection v={data.hallucination} />}
            {data.answer_layer && <AnswerSection a={data.answer_layer} />}
            {data.guardrails && <RedTeamSection g={data.guardrails} />}
            {data.memory && <MemorySection runs={data.memory} />}
          </>
        )}

        <section aria-labelledby="repro" className="space-y-3">
          <h2 id="repro" className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <Terminal size={15} className="text-amber-300" /> Re-run any of it
          </h2>
          <Card className="divide-y divide-zinc-800/70 font-mono text-[12px]">
            {COMMANDS.map((c) => (
              <p key={c} className="overflow-x-auto px-4 py-2.5 text-zinc-300">
                <span className="select-none text-zinc-600">$ </span>
                {c}
              </p>
            ))}
          </Card>
          <p className="text-xs text-zinc-600">Write each report to the path shown (the verifier and red-team runs need <code className="rounded bg-zinc-800 px-1 py-0.5">requirements-local.txt</code>) and the numbers here update. Full method and caveats: <code className="rounded bg-zinc-800 px-1 py-0.5">docs/EVALS.md</code>.</p>
        </section>
      </div>
    </div>
  );
}
