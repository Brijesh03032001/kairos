"use client";

import React, { useState } from "react";
import {
  Ban,
  CheckCircle2,
  ChevronDown,
  CircleDot,
  Info,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  TextQuote,
  XCircle,
} from "lucide-react";
import type { AskResponse } from "../lib/types";
import { Card, Pill, cn } from "./ui";

const SIGNAL_NAME: Record<string, string> = {
  visual: "image similarity",
  transcript: "speech similarity",
  ocr: "on-screen-text similarity",
  fused: "fused CLIP similarity",
  semantic: "semantic text similarity",
  lexical: "keywords (BM25)",
};

const ISSUE_TEXT: Record<string, string> = {
  no_citation: "had no citation",
  invalid_citation: "cited a moment that doesn't exist or was quarantined",
  no_quote: "gave no supporting quote",
  fabricated_quote: "quoted words that are not in the video",
  low_support: "used words the cited moment doesn't support",
  numeric_mismatch: "contained a number that isn't in the evidence",
  unsupported_entity: "named something the evidence never mentions",
  judge_unsupported: "was rejected by the second-pass fact-check",
  judge_unavailable: "couldn't be fact-checked (strict mode fails closed)",
};

function fallbackText(reason: string | null): string | null {
  if (!reason) return null;
  if (reason === "llm_not_configured") return "No language model is configured on this server, so the answer is assembled from verbatim quotes.";
  if (reason === "model_refused") return "The model declined to answer, so you are seeing verbatim quotes instead.";
  if (reason === "invalid_model_output") return "The model's reply wasn't in the required format, so you are seeing verbatim quotes instead.";
  if (reason === "output_blocked") return "The model's draft tripped the output guardrail and was discarded. You are seeing verbatim quotes instead.";
  if (reason === "verification_failed") return "None of the model's sentences survived verification against the video, so you are seeing verbatim quotes instead.";
  if (reason.startsWith("llm_error")) return "The language model was unavailable, so you are seeing verbatim quotes instead.";
  return reason;
}

function abstainCopy(reason: string | null | undefined): string {
  switch (reason) {
    case "no_results":
      return "Nothing in the indexed videos matched this question.";
    case "low_confidence":
      return "The best matches aren't confident enough to answer from. Guessing here would risk inventing something.";
    case "no_usable_evidence":
      return "The closest moments were excluded by safety filters, so there is nothing safe to answer from.";
    case "evidence_insufficient":
      return "The closest moments are on the same topic, but none of them actually answers the question.";
    case "input_blocked":
      return "This looks like an attempt to override the assistant's instructions, so it was stopped before anything was retrieved.";
    default:
      return "There isn't enough evidence to answer.";
  }
}

export function AnswerPanel({
  data,
  onCite,
}: {
  data: AskResponse;
  onCite: (id: string) => void;
}) {
  const [showChecks, setShowChecks] = useState(false);
  const answered = data.answer_mode === "generative" || data.answer_mode === "extractive";
  const refused = data.answer_mode === "refused";
  const note = fallbackText(data.fallback_reason);
  const g = data.grounding;
  const removed = g.removed ?? [];

  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-2 border-b border-zinc-800 px-5 py-3">
        {data.answer_mode === "generative" && (
          <Pill tone="info">
            <Sparkles size={12} /> Written by {data.llm?.model ?? "a language model"}
          </Pill>
        )}
        {data.answer_mode === "extractive" && (
          <Pill tone="neutral">
            <TextQuote size={12} /> Verbatim quotes · no generated text
          </Pill>
        )}
        {data.answer_mode === "abstained" && (
          <Pill tone="warn">
            <Ban size={12} /> Won&apos;t guess
          </Pill>
        )}
        {refused && (
          <Pill tone="bad">
            <ShieldAlert size={12} /> Stopped by guardrail
          </Pill>
        )}
        {answered && (
          <Pill tone={g.verdict === "grounded" ? "good" : "warn"}>
            <ShieldCheck size={12} />
            {g.verdict === "grounded"
              ? "Every sentence verified"
              : g.verdict === "partially_grounded"
                ? `${removed.length} unsupported sentence${removed.length === 1 ? "" : "s"} removed`
                : g.verdict}
          </Pill>
        )}
        {g.judge_used && <Pill tone="good">Second-model fact-check passed</Pill>}
        <span className="ml-auto text-[11px] tabular-nums text-zinc-500">
          {Math.round(data.timings_ms.total ?? 0)} ms · request {data.request_id}
        </span>
      </div>

      <div className="space-y-4 px-5 py-5">
        {answered ? (
          <ol className="space-y-3">
            {data.sentences.map((s, i) => (
              <li key={i} className="text-[15px] leading-relaxed text-zinc-100">
                <span>{s.text}</span>{" "}
                {s.cites.map((c) => (
                  <button
                    key={c}
                    onClick={() => onCite(c)}
                    className="mx-0.5 rounded-md border border-amber-400/40 bg-amber-400/10 px-1.5 py-0.5 align-baseline text-[11px] font-bold text-amber-300 transition-colors hover:bg-amber-400/25"
                    title={`Jump to evidence ${c}`}
                  >
                    {c}
                  </button>
                ))}
                {data.answer_mode === "generative" && s.quote && (
                  <p className="mt-1 border-l-2 border-zinc-700 pl-3 text-xs italic text-zinc-500">“{s.quote}”</p>
                )}
              </li>
            ))}
          </ol>
        ) : (
          <div className="flex items-start gap-3 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
            {refused ? <ShieldAlert className="mt-0.5 text-rose-400" size={18} /> : <Info className="mt-0.5 text-amber-300" size={18} />}
            <div className="space-y-1">
              <p className="text-sm font-medium text-zinc-100">{data.answer}</p>
              {!refused && <p className="text-xs text-zinc-400">{abstainCopy(data.retrieval.abstain_reason)}</p>}
              {!refused && data.citations.length > 0 && (
                <p className="text-xs text-zinc-500">The closest moments are listed below so you can judge for yourself.</p>
              )}
            </div>
          </div>
        )}

        {note && (
          <div className="flex items-start gap-2 rounded-lg border border-zinc-800 bg-zinc-950/50 px-3 py-2 text-xs text-zinc-400">
            <Info size={14} className="mt-0.5 shrink-0 text-zinc-500" />
            <span>{note}</span>
          </div>
        )}

        {removed.length > 0 && (
          <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-3">
            <p className="mb-2 flex items-center gap-2 text-xs font-semibold text-amber-300">
              <XCircle size={13} /> Removed by verification (the model wrote these, but the video doesn&apos;t support them)
            </p>
            <ul className="space-y-1.5">
              {removed.map((r, i) => (
                <li key={i} className="text-xs text-zinc-400">
                  <span className="text-zinc-500 line-through">{r.text}</span>
                  <span className="ml-2 text-amber-300/80">{r.issues.map((x) => ISSUE_TEXT[x] ?? x).join("; ")}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <button
          onClick={() => setShowChecks((v) => !v)}
          className="flex items-center gap-1.5 text-xs font-medium text-zinc-400 hover:text-zinc-200"
          aria-expanded={showChecks}
        >
          <ChevronDown size={14} className={cn("transition-transform", showChecks && "rotate-180")} />
          How this answer was checked
        </button>
        {showChecks && <CheckTimeline data={data} />}
      </div>
    </Card>
  );
}

function Step({ ok, title, children }: { ok: boolean | null; title: string; children: React.ReactNode }) {
  return (
    <li className="flex gap-3">
      <span className="mt-0.5">
        {ok === null ? (
          <CircleDot size={15} className="text-zinc-600" />
        ) : ok ? (
          <CheckCircle2 size={15} className="text-emerald-400" />
        ) : (
          <ShieldAlert size={15} className="text-amber-400" />
        )}
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-xs font-semibold text-zinc-200">{title}</p>
        <div className="text-xs leading-relaxed text-zinc-400">{children}</div>
      </div>
    </li>
  );
}

function CheckTimeline({ data }: { data: AskResponse }) {
  const { guardrails: gr, retrieval: r, grounding: g } = data;
  const inputFlags = gr.input.flags.length ? gr.input.flags.join(", ").replaceAll("_", " ") : "nothing suspicious";
  const redactions = Object.entries(gr.input.redactions ?? {});
  const answered = data.answer_mode === "generative" || data.answer_mode === "extractive";
  const ms = data.timings_ms;
  return (
    <ul className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-950/50 p-4">
      <Step ok={gr.input.action !== "block"} title="1 · Input guardrail">
        Normalised the question and checked for prompt-injection and personal data: {inputFlags}.
        {redactions.length > 0 && <> Redacted {redactions.map(([k, v]) => `${v} ${k}`).join(", ")} before searching.</>}
      </Step>
      <Step ok={r.signals_used.length > 0 || data.answer_mode === "refused" ? true : false} title="2 · Hybrid retrieval">
        {data.answer_mode === "refused" ? (
          "Skipped: the question was blocked first."
        ) : (
          <>
            {r.signals_used.length ? `Searched with ${r.signals_used.map((x) => SIGNAL_NAME[x] ?? x).join(" + ")}` : "No signal returned results"}; fused by rank (RRF)
            {r.reranked ? " and re-scored by a cross-encoder" : ""}. {r.candidates ?? 0} candidate frames, best confidence{" "}
            {Math.round((r.top_usable_confidence ?? r.top_confidence ?? 0) * 100)}% against a {Math.round((r.threshold ?? 0) * 100)}% answer threshold.
            {Object.keys(r.signal_errors ?? {}).length > 0 && (
              <span className="text-amber-300"> Degraded: {Object.keys(r.signal_errors).join(", ")} unavailable.</span>
            )}
          </>
        )}
      </Step>
      <Step ok={gr.evidence.quarantined === 0} title="3 · Evidence guardrail">
        Video transcripts and on-screen text are untrusted. {gr.evidence.quarantined} moment{gr.evidence.quarantined === 1 ? "" : "s"} quarantined for
        instruction-like text, {gr.evidence.dropped_asr_boilerplate} speech-to-text filler segment
        {gr.evidence.dropped_asr_boilerplate === 1 ? "" : "s"} dropped
        {gr.evidence.dropped_neighbour_frames ? `, ${gr.evidence.dropped_neighbour_frames} poisoned neighbouring frame dropped` : ""}.
      </Step>
      <Step ok={answered ? true : null} title="4 · Answer writing">
        {data.llm
          ? `${data.llm.model} wrote a structured answer (${data.llm.input_tokens} in / ${data.llm.output_tokens} out tokens) using only the numbered evidence, with a quote for every sentence.`
          : answered
            ? "No language model involved: sentences are templates around verbatim quotes, so nothing can be invented."
            : "No answer was written."}
      </Step>
      <Step ok={answered ? g.verdict === "grounded" : null} title="5 · Claim verification">
        {answered ? (
          <>
            Every sentence was re-checked against the moments it cites (citation exists, quote is verbatim, words, numbers and names are in the
            evidence). Faithfulness {Math.round((g.faithfulness ?? 0) * 100)}%, citation validity {Math.round((g.citation_validity ?? 0) * 100)}%
            {g.judge_used ? ", plus a second-pass entailment check" : ""}.
          </>
        ) : (
          "Nothing to verify."
        )}
      </Step>
      <Step ok={!gr.output.blocked} title="6 · Output guardrail">
        {gr.output.blocked ? "Blocked a leaked secret or system-prompt marker." : "Scanned the answer for leaked secrets and the hidden canary token: clean."}
      </Step>
      <li className="pt-1 text-[11px] tabular-nums text-zinc-600">
        {Object.entries(ms)
          .filter(([k]) => k !== "total")
          .map(([k, v]) => `${k.replace("retrieval_", "")} ${Math.round(v)} ms`)
          .join(" · ")}
      </li>
    </ul>
  );
}
