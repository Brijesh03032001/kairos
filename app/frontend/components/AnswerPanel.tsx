"use client";

import React, { useCallback, useState } from "react";
import {
  Ban,
  Check,
  ChevronDown,
  Copy,
  Flag,
  History,
  Info,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  TextQuote,
  ThumbsDown,
  ThumbsUp,
  Undo2,
  XCircle,
} from "lucide-react";
import { ApiError, sendFeedback } from "../lib/api";
import type { AnswerSentence, AskResponse, FeedbackReason } from "../lib/types";
import { PipelineTrace } from "./PipelineTrace";
import { Card, Pill, Spinner, cn, pct } from "./ui";

const ISSUE_TEXT: Record<string, string> = {
  no_citation: "had no citation",
  invalid_citation: "cited a moment that doesn't exist or was quarantined",
  no_quote: "gave no supporting quote",
  fabricated_quote: "quoted words that are not in the video",
  low_support: "used words the cited moment doesn't support",
  numeric_mismatch: "contained a number that isn't in the evidence",
  unsupported_entity: "named something the evidence never mentions",
  nli_not_entailed: "was not entailed by the evidence (local NLI check)",
  nli_contradicted: "was contradicted by the evidence (local NLI check)",
  nli_unavailable: "could not be checked by the NLI model",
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

const FEEDBACK_REASONS: Record<FeedbackReason, string> = {
  wrong_answer: "The answer is wrong",
  missing_or_wrong_citation: "Wrong or missing citation",
  should_have_answered: "It should have answered",
  should_have_abstained: "It should have said it doesn't know",
  blocked_wrongly: "Blocked by mistake",
  unsafe_or_leaky: "Unsafe or leaked something",
  other: "Something else",
};

function reasonsFor(mode: AskResponse["answer_mode"]): FeedbackReason[] {
  if (mode === "refused") return ["blocked_wrongly", "other"];
  if (mode === "abstained") return ["should_have_answered", "other"];
  return ["wrong_answer", "missing_or_wrong_citation", "should_have_abstained", "unsafe_or_leaky", "other"];
}

/** For each cited moment, the pieces of its own text that the answer relied on, so the evidence card can mark them. */
export function supportSpansByCitation(data: AskResponse): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const s of data.sentences) {
    for (const cite of s.cites) {
      const spans = (out[cite] ??= []);
      for (const span of [s.quote, s.support_span]) if (span && !spans.includes(span)) spans.push(span);
    }
  }
  return out;
}

function citationText(data: AskResponse): string {
  const lines = data.sentences.map((s) => `${s.text} ${s.cites.map((c) => `[${c}]`).join("")}`.trim());
  const used = data.citations.filter((c) => c.used);
  const sources = used.map((c) => `[${c.id}] ${c.title} at ${c.timestamp} (${c.source_url})`);
  return [lines.join(" "), sources.length ? `\nSources:\n${sources.join("\n")}` : ""].join("\n").trim();
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      /* clipboard blocked: nothing useful to do */
    }
  }, [text]);
  return (
    <button
      type="button"
      onClick={copy}
      className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-[11px] font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-100"
      aria-label="Copy the answer with its sources"
    >
      {copied ? <Check size={13} className="text-emerald-400" /> : <Copy size={13} />}
      {copied ? "Copied" : "Copy with sources"}
    </button>
  );
}

function SentenceProof({ s, mode }: { s: AnswerSentence; mode: AskResponse["answer_mode"] }) {
  const [open, setOpen] = useState(false);
  const entailed = typeof s.entailment === "number";
  const waived = s.issues.includes("low_support_waived_by_nli");
  const hasBody = Boolean(s.quote) || Boolean(s.support_span);
  return (
    <div className="mt-1.5">
      <button
        type="button"
        onClick={() => hasBody && setOpen((v) => !v)}
        aria-expanded={hasBody ? open : undefined}
        className={cn("group inline-flex items-center gap-2 text-[11px] text-zinc-500", hasBody ? "cursor-pointer hover:text-zinc-300" : "cursor-default")}
      >
        <Check size={12} className="text-emerald-400" />
        <span>{entailed ? "Entailed by the video" : mode === "generative" ? "Quote found in the video" : "Verbatim from the video"}</span>
        <span className="flex items-center gap-1.5" title={entailed ? "Probability that the cited text implies this sentence (local NLI model)" : "Share of this sentence's content words found in the cited moment"}>
          <span className="h-1 w-10 overflow-hidden rounded-full bg-zinc-800">
            <span className="block h-full rounded-full bg-emerald-400/80" style={{ width: `${Math.round(((entailed ? s.entailment : s.support) ?? 0) * 100)}%` }} />
          </span>
          <span className="tabular-nums text-zinc-400">{pct(entailed ? s.entailment : s.support)}</span>
        </span>
        {waived && <span className="rounded bg-sky-500/10 px-1.5 py-0.5 text-[10px] text-sky-300">paraphrase confirmed by NLI</span>}
        {hasBody && <ChevronDown size={12} className={cn("transition-transform", open && "rotate-180")} />}
      </button>
      {open && hasBody && (
        <blockquote className="mt-1.5 animate-fade-in space-y-1 border-l-2 border-amber-400/40 pl-3 text-xs leading-relaxed text-zinc-400">
          {s.quote && <p className="italic">“{s.quote}”</p>}
          {s.support_span && s.support_span.trim() !== s.quote?.trim() && (
            <p className="text-zinc-500">
              <span className="not-italic text-zinc-600">Best-matching passage: </span>
              {s.support_span}
            </p>
          )}
        </blockquote>
      )}
    </div>
  );
}

type FeedbackState = { rating: "up" | "down" | null; reason: FeedbackReason | null; comment: string; status: "idle" | "sending" | "sent" | "error"; error: string | null };

function FeedbackBar({ data }: { data: AskResponse }) {
  const [fb, setFb] = useState<FeedbackState>({ rating: null, reason: null, comment: "", status: "idle", error: null });

  const submit = async (rating: "up" | "down", reason: FeedbackReason | null, comment: string) => {
    setFb((f) => ({ ...f, rating, status: "sending", error: null }));
    try {
      await sendFeedback(data.request_id, rating, reason ?? undefined, comment.trim() || undefined);
      setFb((f) => ({ ...f, status: "sent" }));
    } catch (e) {
      setFb((f) => ({ ...f, status: "error", error: e instanceof ApiError ? e.message : "Couldn't save that. Please try again." }));
    }
  };

  const thumb = (rating: "up" | "down") => {
    const active = fb.rating === rating;
    const Icon = rating === "up" ? ThumbsUp : ThumbsDown;
    return (
      <button
        type="button"
        aria-pressed={active}
        onClick={() => (rating === "up" ? void submit("up", null, "") : setFb((f) => ({ ...f, rating: "down", status: "idle", error: null })))}
        disabled={fb.status === "sending"}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-60",
          active
            ? rating === "up"
              ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-300"
              : "border-rose-500/50 bg-rose-500/10 text-rose-300"
            : "border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-100",
        )}
      >
        <Icon size={13} /> {rating === "up" ? "Helpful" : "Not right"}
      </button>
    );
  };

  return (
    <div className="border-t border-zinc-800/80 px-5 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-zinc-500">Was this {data.answer_mode === "refused" || data.answer_mode === "abstained" ? "response" : "answer"} right?</span>
        {thumb("up")}
        {thumb("down")}
        {fb.status === "sending" && <Spinner size={13} className="text-zinc-500" />}
        {fb.status === "sent" && (
          <span className="inline-flex items-center gap-1.5 text-xs text-emerald-300" role="status">
            <Check size={13} /> Thanks, saved as a candidate for the eval set (a person reviews it before it counts).
          </span>
        )}
        {fb.status === "error" && (
          <span className="text-xs text-rose-300" role="alert">
            {fb.error}
          </span>
        )}
      </div>

      {fb.rating === "down" && fb.status !== "sent" && (
        <div className="mt-3 animate-fade-in space-y-3">
          <div className="flex flex-wrap gap-1.5" role="radiogroup" aria-label="What went wrong?">
            {reasonsFor(data.answer_mode).map((r) => (
              <button
                key={r}
                type="button"
                role="radio"
                aria-checked={fb.reason === r}
                onClick={() => setFb((f) => ({ ...f, reason: r }))}
                className={cn(
                  "rounded-full border px-3 py-1 text-xs transition-colors",
                  fb.reason === r ? "border-amber-400/60 bg-amber-400/10 text-amber-200" : "border-zinc-800 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200",
                )}
              >
                {FEEDBACK_REASONS[r]}
              </button>
            ))}
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              value={fb.comment}
              onChange={(e) => setFb((f) => ({ ...f, comment: e.target.value }))}
              maxLength={300}
              placeholder="Anything else? (optional, personal details are redacted before saving)"
              aria-label="Optional comment"
              className="min-w-0 flex-1 rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2 text-xs text-zinc-200 placeholder:text-zinc-600 focus:border-amber-400/50 focus:outline-none"
            />
            <button
              type="button"
              disabled={!fb.reason || fb.status === "sending"}
              onClick={() => void submit("down", fb.reason, fb.comment)}
              className="rounded-lg bg-amber-400 px-4 py-2 text-xs font-semibold text-zinc-900 transition-colors hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Send feedback
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export function AnswerPanel({
  data,
  onCite,
  onAskAlone,
  feedbackEnabled = true,
}: {
  data: AskResponse;
  onCite: (id: string) => void;
  /** Re-ask this exact question without conversation context (offered only when memory changed what was searched). */
  onAskAlone?: () => void;
  feedbackEnabled?: boolean;
}) {
  const answered = data.answer_mode === "generative" || data.answer_mode === "extractive";
  const refused = data.answer_mode === "refused";
  const note = fallbackText(data.fallback_reason);
  const g = data.grounding;
  const removed = g.removed ?? [];
  const memory = data.memory;
  const nliWanted = data.answer_mode === "generative" && g.requested_verification === "nli";

  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center gap-2 border-b border-zinc-800/80 px-5 py-3">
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
        {g.nli_used && <Pill tone="info">NLI entailment check</Pill>}
        {nliWanted && !g.nli_used && <Pill tone="warn">NLI unavailable, lexical checks only</Pill>}
        {g.judge_used && <Pill tone="good">Second-model fact-check passed</Pill>}
        <span className="ml-auto flex items-center gap-2">
          {answered && <CopyButton text={citationText(data)} />}
        </span>
      </div>

      <div className="space-y-4 px-5 py-5">
        {memory?.used && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-amber-400/20 bg-amber-400/[0.04] px-3 py-2 text-xs text-amber-100/90">
            <span className="inline-flex items-center gap-1.5 font-semibold text-amber-300">
              <History size={13} /> Read as a follow-up
            </span>
            <span className="min-w-0 text-zinc-300">
              searched for <span className="font-medium text-zinc-100">“{memory.resolved_question}”</span>
            </span>
            {onAskAlone && (
              <button
                type="button"
                onClick={onAskAlone}
                className="ml-auto inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium text-amber-300 transition-colors hover:bg-amber-400/10"
                title="Run the same question again using only your own words"
              >
                <Undo2 size={12} /> Not what I meant
              </button>
            )}
          </div>
        )}

        {answered ? (
          <ol className="space-y-4">
            {data.sentences.map((s, i) => (
              <li key={i}>
                <p className="text-[15px] leading-relaxed text-zinc-100">
                  <span>{s.text}</span>{" "}
                  {s.cites.map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => onCite(c)}
                      className="mx-0.5 rounded-md border border-amber-400/40 bg-amber-400/10 px-1.5 py-0.5 align-baseline text-[11px] font-bold text-amber-300 transition-colors hover:bg-amber-400/25"
                      title={`Jump to evidence ${c}`}
                    >
                      {c}
                    </button>
                  ))}
                </p>
                <SentenceProof s={s} mode={data.answer_mode} />
              </li>
            ))}
          </ol>
        ) : (
          <div className="flex items-start gap-3 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4">
            {refused ? <ShieldAlert className="mt-0.5 shrink-0 text-rose-400" size={18} /> : <Info className="mt-0.5 shrink-0 text-amber-300" size={18} />}
            <div className="space-y-1">
              <p className="text-sm font-medium text-zinc-100">{data.answer}</p>
              {!refused && <p className="text-xs text-zinc-400">{abstainCopy(data.retrieval.abstain_reason)}</p>}
              {!refused && data.citations.length > 0 && <p className="text-xs text-zinc-500">The closest moments are listed below so you can judge for yourself.</p>}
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

        <PipelineTrace key={data.request_id} data={data} />
      </div>

      {feedbackEnabled && <FeedbackBar key={data.request_id} data={data} />}

      <div className="flex items-center justify-between border-t border-zinc-800/60 px-5 py-2 text-[10.5px] text-zinc-600">
        <span className="inline-flex items-center gap-1.5">
          <Flag size={10} /> request <span className="font-mono">{data.request_id}</span>
        </span>
        <span className="tabular-nums">{Math.round(data.timings_ms.total ?? 0)} ms</span>
      </div>
    </Card>
  );
}
