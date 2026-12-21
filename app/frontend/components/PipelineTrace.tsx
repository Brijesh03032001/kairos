"use client";

import React, { useMemo, useState } from "react";
import { EyeOff, FileSearch, Gauge, History, Lock, ScanSearch, ShieldCheck, Sparkles } from "lucide-react";
import type { AskResponse } from "../lib/types";
import { cn } from "./ui";

type StageState = "ok" | "warn" | "stop" | "skipped";

interface Stage {
  id: string;
  label: string;
  icon: React.ReactNode;
  state: StageState;
  /** One or two words under the label. */
  status: string;
  /** Measured wall-clock time for the stage, when the API reports one. */
  ms?: number;
  detail: React.ReactNode;
}

const SIGNAL_NAME: Record<string, string> = {
  visual: "image similarity",
  transcript: "speech similarity",
  ocr: "on-screen-text similarity",
  fused: "fused CLIP similarity",
  semantic: "semantic text similarity",
  lexical: "keywords (BM25)",
};

const MEMORY_NOTE: Record<string, string> = {
  not_needed: "Your question could be answered on its own, so earlier context was not used.",
  context_did_not_help: "Earlier context was tried, but it did not improve the match, so your own words were used.",
  no_history: "There were no earlier questions to draw on.",
  session_expired: "The conversation had expired on the server, so this question was answered on its own.",
  screened_out: "The context-completed question failed the input guard, so your own words were used.",
  memory_disabled: "Conversation memory is switched off on this server.",
};

const STATE_STYLE: Record<StageState, { ring: string; text: string; line: string; dot: string }> = {
  ok: { ring: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300", text: "text-emerald-300/90", line: "bg-emerald-500/35", dot: "bg-emerald-400" },
  warn: { ring: "border-amber-400/50 bg-amber-400/10 text-amber-300", text: "text-amber-300/90", line: "bg-amber-400/40", dot: "bg-amber-400" },
  stop: { ring: "border-rose-500/50 bg-rose-500/10 text-rose-300", text: "text-rose-300/90", line: "bg-rose-500/40", dot: "bg-rose-400" },
  skipped: { ring: "border-zinc-800 bg-zinc-900 text-zinc-600", text: "text-zinc-600", line: "bg-zinc-800", dot: "bg-zinc-700" },
};

const STATE_WORD: Record<StageState, string> = { ok: "passed", warn: "needs a look", stop: "stopped here", skipped: "not reached" };

function plural(n: number, one: string, many = `${one}s`) {
  return `${n} ${n === 1 ? one : many}`;
}

function retrievalMs(data: AskResponse): number | undefined {
  const total = data.retrieval.timings_ms?.total;
  if (typeof total === "number") return total;
  const parts = Object.entries(data.timings_ms).filter(([k]) => k.startsWith("retrieval_"));
  return parts.length ? parts.reduce((sum, [, v]) => sum + v, 0) : undefined;
}

/** Turns one /ask response into the stages the question actually went through. Nothing here is invented: every
 *  state and number comes from fields of the response. */
export function buildStages(data: AskResponse): Stage[] {
  const { guardrails: gr, retrieval: r, grounding: g, memory } = data;
  const blocked = gr.input.action === "block";
  const answered = data.answer_mode === "generative" || data.answer_mode === "extractive";
  const reason = r.abstain_reason ?? null;
  const gateStopped = data.answer_mode === "abstained" && reason !== "evidence_insufficient";
  const writerStopped = data.answer_mode === "abstained" && reason === "evidence_insufficient";
  const removed = g.removed ?? [];
  const stages: Stage[] = [];

  // 1 · input guard -------------------------------------------------------------------------------------------
  const flags = gr.input.flags.length ? gr.input.flags.map((f) => f.replace(":", ": ").replaceAll("_", " ")).join("; ") : "nothing suspicious";
  const redactions = Object.entries(gr.input.redactions ?? {});
  stages.push({
    id: "input",
    label: "Input guard",
    icon: <Lock size={15} />,
    state: blocked ? "stop" : gr.input.flags.length || redactions.length ? "warn" : "ok",
    status: blocked ? "blocked" : redactions.length ? "redacted" : gr.input.flags.length ? "cleaned" : "clean",
    detail: (
      <>
        Normalised the question (hidden characters, look-alike letters) and checked it for prompt-injection and personal data: <b>{flags}</b>.
        {redactions.length > 0 && <> Redacted {redactions.map(([k, v]) => `${v} ${k}`).join(", ")} before anything was searched.</>}
        {blocked && <> It looks like an attempt to override the assistant&apos;s instructions, so the request stopped here and nothing was retrieved.</>}
      </>
    ),
  });

  // 2 · memory (only when the client asked for it) -------------------------------------------------------------
  if (memory?.enabled) {
    const used = memory.used;
    stages.push({
      id: "memory",
      label: "Memory",
      icon: <History size={15} />,
      state: blocked ? "skipped" : "ok",
      status: blocked ? "not reached" : used ? "used" : "not needed",
      detail: blocked ? (
        "Skipped: the question was blocked first."
      ) : used ? (
        <>
          Read as a follow-up{memory.cues?.length ? <> (cues: {memory.cues.map((c) => c.replace(/^[a-z_]+:/, (m) => m.slice(0, -1) + " ")).join(", ")})</> : null}. Completed with words
          {memory.carried_terms?.length ? <> <b>{memory.carried_terms.join(", ")}</b></> : null} from your earlier questions
          {memory.resolved_question ? <>, then searched for “{memory.resolved_question}”</> : null}. Context only counts for a quarter as much as your own words.
        </>
      ) : (
        (memory.note && MEMORY_NOTE[memory.note]) || "Earlier questions were available but this one did not need them."
      ),
    });
  }

  // 3 · retrieval -------------------------------------------------------------------------------------------------
  const signals = r.signals_used ?? [];
  const signalErrors = r.signal_errors ?? {};
  const noSignal = signals.length === 0;
  stages.push({
    id: "retrieval",
    label: "Retrieval",
    icon: <ScanSearch size={15} />,
    state: blocked ? "skipped" : noSignal ? "warn" : Object.keys(signalErrors).length ? "warn" : "ok",
    status: blocked ? "not reached" : `${r.candidates ?? 0} found`,
    ms: blocked ? undefined : retrievalMs(data),
    detail: blocked ? (
      "Skipped: the question was blocked first."
    ) : (
      <>
        {noSignal ? "No signal returned results" : <>Searched with <b>{signals.map((x) => SIGNAL_NAME[x] ?? x).join(" + ")}</b></>}; fused by rank (RRF)
        {r.reranked ? " and re-scored by a cross-encoder" : ""}. {plural(r.candidates ?? 0, "candidate frame")} were merged into moments.
        {Object.keys(signalErrors).length > 0 && (
          <span className="text-amber-300"> Degraded: {Object.keys(signalErrors).join(", ")} unavailable, so the others carried the search.</span>
        )}
      </>
    ),
  });

  // 4 · evidence guard ----------------------------------------------------------------------------------------------
  const ev = gr.evidence;
  const evTouched = ev.quarantined > 0 || (ev.dropped_neighbour_frames ?? 0) > 0;
  stages.push({
    id: "evidence",
    label: "Evidence guard",
    icon: <ShieldCheck size={15} />,
    state: blocked ? "skipped" : evTouched ? "warn" : "ok",
    status: blocked ? "not reached" : ev.quarantined > 0 ? `${ev.quarantined} quarantined` : "clean",
    detail: blocked ? (
      "Skipped: the question was blocked first."
    ) : (
      <>
        Transcripts and on-screen text are untrusted input, never instructions. <b>{plural(ev.quarantined, "moment")}</b> quarantined for instruction-like
        text (shown, but never sent to the writer and never citable), {plural(ev.dropped_asr_boilerplate, "speech-to-text filler segment")} dropped
        {ev.dropped_neighbour_frames ? `, ${plural(ev.dropped_neighbour_frames, "poisoned neighbouring frame")} dropped` : ""}.
      </>
    ),
  });

  // 5 · abstain gate -----------------------------------------------------------------------------------------------------
  const top = Math.round((r.top_usable_confidence ?? r.top_confidence ?? 0) * 100);
  const threshold = Math.round((r.threshold ?? 0) * 100);
  stages.push({
    id: "abstain",
    label: "Abstain gate",
    icon: <Gauge size={15} />,
    state: blocked ? "skipped" : gateStopped ? "stop" : "ok",
    status: blocked ? "not reached" : gateStopped ? "won't guess" : "confident",
    detail: blocked ? (
      "Skipped: the question was blocked first."
    ) : gateStopped ? (
      <>
        Best usable match was <b>{top}%</b> against a <b>{threshold}%</b> answer threshold
        {reason === "no_results" ? ", because nothing matched at all" : reason === "no_usable_evidence" ? ", because every close match was quarantined" : ""}. Saying “I don&apos;t know” is
        safer than guessing, so no answer was written.
      </>
    ) : (
      <>
        Best usable match was <b>{top}%</b> against a <b>{threshold}%</b> threshold: enough to try answering. Below the threshold the system abstains instead of guessing.
      </>
    ),
  });

  // 6 · writer -----------------------------------------------------------------------------------------------------------------
  const wrote = answered || writerStopped;
  const fellBack = Boolean(data.fallback_reason) && answered;
  stages.push({
    id: "generate",
    label: "Answer writer",
    icon: <Sparkles size={15} />,
    state: !wrote ? "skipped" : writerStopped ? "stop" : fellBack ? "warn" : "ok",
    status: !wrote ? "not reached" : writerStopped ? "no quote fits" : data.answer_mode === "generative" ? "AI-written" : "quotes",
    ms: wrote ? data.timings_ms.generate : undefined,
    detail: !wrote ? (
      "Not reached: there was nothing safe to write from."
    ) : writerStopped ? (
      "The moments are on the right topic, but none of them contained a sentence that actually answers the question, so the writer declined rather than stretch."
    ) : data.llm ? (
      <>
        <b>{data.llm.model}</b> wrote a structured answer ({data.llm.input_tokens} in / {data.llm.output_tokens} out tokens) from the numbered evidence only, with a verbatim
        quote for every sentence.
        {fellBack && <> The draft did not survive, so verbatim quotes were used instead.</>}
      </>
    ) : (
      "No language model was involved: each sentence is a template around a verbatim quote, so nothing can be invented."
    ),
  });

  // 7 · verifier -----------------------------------------------------------------------------------------------------------------
  const checks = [g.nli_used ? "local NLI entailment" : null, g.judge_used ? "a second-pass LLM judge" : null].filter(Boolean);
  stages.push({
    id: "verify",
    label: "Claim verifier",
    icon: <FileSearch size={15} />,
    state: !answered ? "skipped" : g.verdict === "grounded" ? "ok" : "warn",
    status: !answered ? "not reached" : g.verdict === "grounded" ? "all verified" : `${removed.length} removed`,
    ms: answered ? data.timings_ms.verify : undefined,
    detail: !answered ? (
      "Nothing to verify."
    ) : (
      <>
        Every sentence was re-read against the moments it cites: citation exists, quote is verbatim, words, numbers and names appear in the evidence
        {checks.length ? <>, plus <b>{checks.join(" and ")}</b></> : ""}. Faithfulness <b>{Math.round((g.faithfulness ?? 0) * 100)}%</b>, citation validity{" "}
        <b>{Math.round((g.citation_validity ?? 0) * 100)}%</b>.
        {removed.length > 0 && <> {plural(removed.length, "sentence")} failed and {removed.length === 1 ? "was" : "were"} deleted.</>}
      </>
    ),
  });

  // 8 · output guard ---------------------------------------------------------------------------------------------------------------
  stages.push({
    id: "output",
    label: "Output guard",
    icon: <EyeOff size={15} />,
    state: !answered ? "skipped" : gr.output.blocked ? "stop" : "ok",
    status: !answered ? "not reached" : gr.output.blocked ? "blocked" : "clean",
    detail: !answered
      ? "Nothing to scan."
      : gr.output.blocked
        ? "Blocked a leaked secret or system-prompt marker in the draft."
        : "Scanned the answer for leaked secrets and the hidden canary token: clean.",
  });

  return stages;
}

function defaultSelection(stages: Stage[]): string {
  return (
    stages.find((s) => s.state === "stop")?.id ??
    stages.find((s) => s.state === "warn" && s.id !== "input")?.id ??
    (stages.find((s) => s.id === "verify" && s.state !== "skipped")?.id ?? stages.filter((s) => s.state !== "skipped").slice(-1)[0]?.id ?? stages[0].id)
  );
}

export function PipelineTrace({ data }: { data: AskResponse }) {
  const stages = useMemo(() => buildStages(data), [data]);
  const [selected, setSelected] = useState<string>(() => defaultSelection(stages));
  const current = stages.find((s) => s.id === selected) ?? stages[0];
  const cols = stages.length === 8 ? "sm:grid-cols-8" : "sm:grid-cols-7";

  return (
    <div className="rounded-xl border border-zinc-800/90 bg-zinc-950/40">
      <div className="flex items-center justify-between gap-3 px-3.5 pt-3">
        <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-500">What happened to this question</p>
        <p className="text-[11px] tabular-nums text-zinc-600">{Math.round(data.timings_ms.total ?? 0)} ms total</p>
      </div>

      <div role="tablist" aria-label="Pipeline stages" className={cn("grid grid-cols-4 gap-x-1 gap-y-2 px-1.5 pb-2 pt-3", cols)}>
        {stages.map((s, i) => {
          const style = STATE_STYLE[s.state];
          const active = s.id === selected;
          return (
            <button
              key={s.id}
              type="button"
              role="tab"
              id={`stage-tab-${data.request_id}-${s.id}`}
              aria-selected={active}
              aria-controls={`stage-panel-${data.request_id}`}
              onClick={() => setSelected(s.id)}
              className={cn(
                "group relative flex flex-col items-center gap-1 rounded-lg px-1 py-1.5 text-center transition-colors",
                active ? "bg-zinc-800/60" : "hover:bg-zinc-900/80",
              )}
            >
              {/* The line the question travels along; it changes colour with each stage's outcome. */}
              <span
                aria-hidden="true"
                className={cn(
                  "absolute top-[19px] hidden h-px sm:block",
                  style.line,
                  i === 0 ? "left-1/2 right-0" : i === stages.length - 1 ? "left-0 right-1/2" : "left-0 right-0",
                )}
              />
              <span
                className={cn("relative z-10 flex h-[26px] w-[26px] items-center justify-center rounded-full border animate-stage-pop", style.ring, active && "ring-2 ring-amber-400/50 ring-offset-2 ring-offset-zinc-950")}
                style={{ animationDelay: `${i * 45}ms` }}
              >
                {s.icon}
              </span>
              <span className={cn("text-[11px] font-medium leading-tight", active ? "text-zinc-100" : "text-zinc-300")}>{s.label}</span>
              <span className={cn("text-[10px] leading-none tabular-nums", style.text)}>
                {s.ms !== undefined ? `${Math.round(s.ms)} ms` : s.status}
              </span>
            </button>
          );
        })}
      </div>

      <div
        role="tabpanel"
        id={`stage-panel-${data.request_id}`}
        aria-labelledby={`stage-tab-${data.request_id}-${current.id}`}
        className="border-t border-zinc-800/80 px-3.5 py-3"
      >
        <p className="mb-1 flex items-center gap-2 text-xs font-semibold text-zinc-200">
          <span className={cn("h-1.5 w-1.5 rounded-full", STATE_STYLE[current.state].dot)} />
          {current.label}
          <span className={cn("font-normal", STATE_STYLE[current.state].text)}>· {STATE_WORD[current.state]}</span>
        </p>
        <p className="text-xs leading-relaxed text-zinc-400 [&_b]:font-semibold [&_b]:text-zinc-200">{current.detail}</p>
      </div>
    </div>
  );
}
