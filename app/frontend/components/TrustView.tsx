"use client";

import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  Ban,
  BarChart3,
  Brain,
  EyeOff,
  FileSearch,
  Gauge,
  History,
  Lock,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  TextQuote,
  ThumbsUp,
} from "lucide-react";
import { pipelineInfo } from "../lib/api";
import type { GuardrailPolicyEntry, PipelineInfo } from "../lib/types";
import { Card, Pill, cn } from "./ui";

const LAYER_META: Record<string, { title: string; blurb: string }> = {
  input: { title: "Before retrieval · the question", blurb: "Treat what the user types as potentially hostile and potentially private." },
  url: { title: "Before ingestion · video URLs", blurb: "Decide what the system is allowed to fetch at all." },
  retrieval: { title: "During retrieval · what counts as a match", blurb: "Know when the honest answer is “nothing relevant”." },
  evidence: { title: "Before the model sees it · the videos", blurb: "Transcripts and on-screen text are untrusted input, not instructions." },
  generation: { title: "While answering · the writer", blurb: "Constrain the model so its output can be checked by code." },
  output: { title: "After answering · the checker", blurb: "Never trust the writer: verify every claim against its source." },
  memory: { title: "Across turns · follow-up memory", blurb: "Remember as little as possible, and never let memory override what the user actually asked." },
  feedback: { title: "After the user reacts · feedback", blurb: "Learn from corrections without letting anyone edit the system's behaviour directly." },
};
const LAYER_ORDER = ["input", "url", "memory", "retrieval", "evidence", "generation", "output", "feedback"];

const FLOW = [
  { icon: <Lock size={16} />, title: "Input guard", body: "Normalise look-alike characters, detect injection, redact personal data" },
  { icon: <History size={16} />, title: "Memory (optional)", body: "Only if the question can't stand alone, and only as a fallback" },
  { icon: <ScanSearch size={16} />, title: "Hybrid retrieval", body: "Five signals, rank fusion, a confidence score" },
  { icon: <ShieldCheck size={16} />, title: "Evidence guard", body: "Quarantine transcripts that try to give orders" },
  { icon: <Gauge size={16} />, title: "Abstain gate", body: "Not confident enough? Say so instead of guessing" },
  { icon: <Sparkles size={16} />, title: "Answer writer", body: "Closed-book: only the numbered evidence, a quote per sentence" },
  { icon: <FileSearch size={16} />, title: "Claim verifier", body: "Word-level checks plus a local entailment model; delete what the video doesn't say" },
  { icon: <EyeOff size={16} />, title: "Output guard", body: "No leaked secrets or system-prompt markers" },
];

const LIMITS = [
  "The confidence weights, router weights and the answer threshold are reasoned priors, not values fitted to data, and the demo calibration rests on about a dozen answered questions. Calibrate them with evals/rag_eval.py --sweep on your own videos.",
  "Verification has two layers with different blind spots. Word-level checks catch invented quotes, numbers, names and off-topic sentences. The optional local NLI model reads meaning, so it also catches negations and swapped roles, but a sentence that reverses cause and effect still slips through (it is listed on the Evals tab). Strict mode adds a second LLM as judge. High-stakes use still needs a person.",
  "Whisper-tiny makes transcription mistakes. An answer can be faithful to a wrong transcript. Faithful to the video is not the same as true.",
  "Without a cross-encoder, the keyword-only relevance gate lets a few topically-close unanswerable questions through. A cross-encoder helps, but its default threshold over-abstained on the tiny demo corpus, so it is off by default until calibrated on yours.",
  "Prompt-injection detection cannot be complete. Keyword patterns now survive two dozen common disguises, but a paraphrase with no trigger words is invisible to them. The optional classifier narrows that gap at the price of flagging more harmless speech. The structural defences (no tools, a JSON schema, quarantine, verification) matter more than any pattern list.",
  "Conversation memory is deliberately conservative: it keeps only your own redacted questions, in server memory, for up to an hour; it uses them only when your question can't be answered alone; and it never carries answers or video text between turns. It will miss some follow-ups on purpose, because a wrong guess costs more than asking again.",
  "Rate limits and memory are per server process. Run more than one machine and each enforces its own budget and holds its own conversations (a shared store such as Redis is the next step).",
];

function providerLabel(provider: string): string {
  return provider === "createai" ? "ASU CreateAI" : provider === "anthropic" ? "Anthropic API" : provider;
}

function LayerCard({ layer, items }: { layer: string; items: GuardrailPolicyEntry[] }) {
  const meta = LAYER_META[layer] ?? { title: layer, blurb: "" };
  return (
    <Card className="p-5">
      <h3 className="text-sm font-semibold text-zinc-100">{meta.title}</h3>
      <p className="mb-4 text-xs text-zinc-500">{meta.blurb}</p>
      <ul className="space-y-3">
        {items.map((g) => (
          <li key={g.id} className="rounded-lg border border-zinc-800 bg-zinc-950/50 p-3">
            <p className="text-[13px] font-medium text-zinc-200">{g.title}</p>
            <p className="mt-1 text-xs leading-relaxed text-zinc-400">
              <span className="text-zinc-500">Stops: </span>
              {g.protects_against}
            </p>
            <p className="mt-1.5 truncate font-mono text-[10.5px] text-zinc-600" title={g.impl}>
              {g.impl}
            </p>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function SwitchCard({ icon, title, on, label, body }: { icon: React.ReactNode; title: string; on: boolean; label: string; body: string }) {
  return (
    <Card className="flex flex-col gap-2 p-5">
      <div className="flex items-center justify-between gap-2 text-amber-300">
        {icon}
        <Pill tone={on ? "good" : "neutral"} className="!px-2 !py-0.5 !text-[10px]">
          {label}
        </Pill>
      </div>
      <p className="text-sm font-semibold text-zinc-100">{title}</p>
      <p className="text-xs leading-relaxed text-zinc-400">{body}</p>
    </Card>
  );
}

export default function TrustView({ onTry, onOpenEvals }: { onTry: () => void; onOpenEvals: () => void }) {
  const [info, setInfo] = useState<PipelineInfo | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const c = new AbortController();
    pipelineInfo(c.signal)
      .then(setInfo)
      .catch(() => !c.signal.aborted && setFailed(true));
    return () => c.abort();
  }, []);

  const byLayer = (layer: string) => (info?.guardrails ?? []).filter((g) => g.layer === layer);

  return (
    <div className="mx-auto w-full max-w-6xl space-y-12 px-5 pb-20 pt-10 sm:px-8">
      <header className="max-w-3xl space-y-4">
        <Pill tone="info">
          <Gauge size={12} /> Live from the running API
        </Pill>
        <h1 className="text-3xl font-semibold tracking-tight text-zinc-50 sm:text-4xl">How Kairos avoids making things up</h1>
        <p className="text-sm leading-relaxed text-zinc-400 sm:text-base">
          Kairos is a retrieval-augmented system: it <strong className="text-zinc-200">retrieves</strong> moments from videos, then (optionally)
          has a language model <strong className="text-zinc-200">write</strong> an answer from them. A model can always invent text, so hallucination is
          handled in layers: make invention less likely, make it visible when it happens, and make the safe behaviour (saying &ldquo;I don&apos;t know&rdquo;) the default.
        </p>
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
          <button onClick={onTry} className="inline-flex items-center gap-2 text-sm font-medium text-amber-300 hover:text-amber-200">
            Try to break it <ArrowRight size={14} />
          </button>
          <button onClick={onOpenEvals} className="inline-flex items-center gap-2 text-sm font-medium text-zinc-300 hover:text-zinc-100">
            <BarChart3 size={14} /> See how well it holds up
          </button>
        </div>
      </header>

      <section aria-labelledby="flow">
        <h2 id="flow" className="mb-4 text-sm font-semibold uppercase tracking-wider text-zinc-500">
          The path of one question
        </h2>
        <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {FLOW.map((s, i) => (
            <li key={s.title} className="relative rounded-xl border border-zinc-800 bg-zinc-900/50 p-4">
              <div className="mb-2 flex items-center justify-between text-amber-300">
                {s.icon}
                <span className="text-[11px] font-semibold tabular-nums text-zinc-600">{i + 1}</span>
              </div>
              <p className="text-[13px] font-semibold text-zinc-100">{s.title}</p>
              <p className="mt-1 text-xs text-zinc-500">{s.body}</p>
            </li>
          ))}
        </ol>
        <p className="mt-3 text-xs text-zinc-500">
          The writer is the only part that can invent text, and it is sandwiched between code that can&apos;t: nothing it says reaches you unless the verifier
          finds it in the video. If the writer is unavailable, the answer is assembled from verbatim quotes instead. Steps 1 to 8 run in this order for every question.
        </p>
      </section>

      {failed && <p className="text-sm text-rose-300">Couldn&apos;t load the live pipeline description from the API.</p>}

      {info && (
        <>
          <section aria-labelledby="switches" className="space-y-4">
            <div>
              <h2 id="switches" className="text-xl font-semibold text-zinc-100">
                The optional parts, right now
              </h2>
              <p className="mt-1 max-w-3xl text-sm text-zinc-400">
                Some defences need extra software or settings. This is what this particular server is actually running, not what the docs say it could.
              </p>
            </div>
            <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
              <SwitchCard
                icon={<Lock size={16} />}
                title="Injection detector"
                on={info.injection_detector ? info.injection_detector.mode !== "heuristic" : false}
                label={info.injection_detector?.mode === "heuristic" || !info.injection_detector ? "patterns" : info.injection_detector.mode}
                body={
                  (info.injection_detector?.hint ? info.injection_detector.hint.charAt(0).toUpperCase() + info.injection_detector.hint.slice(1) : undefined) ??
                  (info.injection_detector?.mode === "heuristic"
                    ? "Normalising keyword and regex patterns. A learned classifier can be added; it catches more paraphrases and flags more harmless speech."
                    : `Patterns plus a learned classifier${info.injection_detector?.model ? ` (${info.injection_detector.model})` : ""}.`)
                }
              />
              <SwitchCard
                icon={<FileSearch size={16} />}
                title="NLI entailment verifier"
                on={Boolean(info.verification?.nli.enabled)}
                label={info.verification?.nli.enabled ? (info.verification.nli.loaded ? "loaded" : "ready") : "off"}
                body={
                  info.verification?.nli.enabled
                    ? `A small local model (${info.verification.nli.model}) checks that the cited text implies each sentence. Choose “NLI” under Options when asking.`
                    : (info.verification?.nli.hint ?? "Not available on this server.")
                }
              />
              <SwitchCard
                icon={<History size={16} />}
                title="Conversation memory"
                on={Boolean(info.memory?.enabled)}
                label={info.memory?.enabled ? "on" : "off"}
                body={
                  info.memory?.enabled
                    ? `Keeps ${info.memory.stores}, for up to ${Math.round(info.memory.ttl_seconds / 60)} minutes and ${info.memory.max_turns} turns (${info.memory.scope}).`
                    : "Switched off on this server: every question is answered on its own."
                }
              />
              <SwitchCard
                icon={<ThumbsUp size={16} />}
                title="Feedback capture"
                on={Boolean(info.feedback?.enabled)}
                label={info.feedback?.enabled ? "on" : "off"}
                body={
                  info.feedback?.enabled
                    ? "Thumbs-down reports are saved as eval candidates marked “needs review”. The evaluation loader refuses them until a person has checked them."
                    : "Switched off on this server."
                }
              />
            </div>
          </section>

          <section aria-labelledby="embeddings" className="space-y-4">
            <div>
              <h2 id="embeddings" className="text-xl font-semibold text-zinc-100">
                Embeddings in use
              </h2>
              <p className="mt-1 max-w-3xl text-sm text-zinc-400">
                An embedding turns text or an image into a list of numbers so that things with similar meaning land close together. Search is
                then &ldquo;find the nearest numbers&rdquo;. Kairos keeps several, because each is good at something different.
              </p>
            </div>
            <Card className="overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-xs">
                <thead className="border-b border-zinc-800 text-[11px] uppercase tracking-wider text-zinc-500">
                  <tr>
                    <th className="px-4 py-3 font-semibold">What</th>
                    <th className="px-4 py-3 font-semibold">Model</th>
                    <th className="px-4 py-3 font-semibold">Dims</th>
                    <th className="px-4 py-3 font-semibold">Stored in</th>
                    <th className="px-4 py-3 font-semibold">When</th>
                    <th className="px-4 py-3 font-semibold">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {info.embeddings.map((e) => (
                    <tr key={e.id} className="align-top">
                      <td className="px-4 py-3 font-medium text-zinc-200">
                        {e.kind}
                        {e.optional && <Pill className="ml-2 !px-1.5 !py-0 !text-[10px]">optional</Pill>}
                        <div className="text-[11px] font-normal text-zinc-500">{e.modality}</div>
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-zinc-400">{e.model}</td>
                      <td className="px-4 py-3 tabular-nums text-zinc-300">{e.dimensions ?? "n/a"}</td>
                      <td className="px-4 py-3 font-mono text-[11px] text-zinc-400">{e.field}</td>
                      <td className="px-4 py-3 text-zinc-400">{e.stage}</td>
                      <td className="px-4 py-3 text-zinc-500">{e.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
          </section>

          <section aria-labelledby="retrieval" className="space-y-4">
            <h2 id="retrieval" className="text-xl font-semibold text-zinc-100">
              Hybrid retrieval, right now
            </h2>
            <div className="grid gap-4 md:grid-cols-3">
              <Card className="p-5">
                <ScanSearch size={18} className="mb-2 text-amber-300" />
                <p className="text-sm font-semibold text-zinc-100">Signals</p>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {info.retrieval.signals.map((s) => (
                    <Pill key={s} className="!py-0.5">
                      {s}
                    </Pill>
                  ))}
                </div>
                <p className="mt-3 text-xs text-zinc-500">{info.retrieval.fusion}. Frames within {info.retrieval.merge_window_seconds}s of each other are merged into one moment.</p>
              </Card>
              <Card className="p-5">
                <Brain size={18} className="mb-2 text-amber-300" />
                <p className="text-sm font-semibold text-zinc-100">Semantic text model</p>
                <p className="mt-2 text-xs text-zinc-400">
                  {info.retrieval.semantic.enabled ? (
                    <>
                      <Pill tone="good">on</Pill> <span className="ml-1 font-mono">{info.retrieval.semantic.model}</span>
                    </>
                  ) : (
                    <>
                      <Pill>off</Pill> <span className="ml-1">{info.retrieval.semantic.reason}</span>
                    </>
                  )}
                </p>
                <p className="mt-3 text-xs text-zinc-500">
                  Cross-encoder re-ranker: {info.retrieval.reranker.enabled ? <span className="text-emerald-300">on</span> : "off"}
                </p>
              </Card>
              <Card className="p-5">
                <Gauge size={18} className="mb-2 text-amber-300" />
                <p className="text-sm font-semibold text-zinc-100">Answer threshold</p>
                <p className="mt-2 text-2xl font-semibold tabular-nums text-zinc-50">{Math.round(info.retrieval.abstain_below * 100)}%</p>
                <p className="mt-1 text-xs text-zinc-500">Below this confidence the system abstains. {info.retrieval.note}.</p>
              </Card>
            </div>
          </section>

          <section aria-labelledby="gen" className="space-y-4">
            <h2 id="gen" className="text-xl font-semibold text-zinc-100">
              The answer writer
            </h2>
            <Card className="grid gap-6 p-5 md:grid-cols-2">
              <div className="space-y-2 text-sm text-zinc-400">
                <p className="flex items-center gap-2 text-zinc-200">
                  <Sparkles size={16} className="text-amber-300" />
                  {info.generation.configured ? (
                    <>
                      <span className="font-semibold">{info.generation.model}</span>
                      <Pill tone="good">configured</Pill>
                      {info.generation.provider && <Pill>{providerLabel(info.generation.provider)}</Pill>}
                    </>
                  ) : (
                    <>
                      <span className="font-semibold">No language model configured</span>
                      <Pill>extractive only</Pill>
                    </>
                  )}
                </p>
                <p className="text-xs leading-relaxed">
                  {info.generation.configured
                    ? `${info.generation.effort ? `Reasoning effort: ${info.generation.effort}. ` : ""}JSON output checked against a schema; no tools. Evidence-only, one verbatim quote per sentence.${info.generation.endpoint ? ` Calls ${info.generation.endpoint}.` : ""}`
                    : "Set CREATEAI_API_KEY (ASU CreateAI) or ANTHROPIC_API_KEY to enable AI-written answers. Until then every answer is assembled from verbatim quotes, which cannot hallucinate by construction."}
                </p>
                <p className="flex items-center gap-2 text-xs">
                  <TextQuote size={14} className="text-zinc-500" /> Extractive fallback: {info.generation.extractive_fallback ? "always available" : "off"}
                </p>
              </div>
              <div>
                <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-zinc-500">Every sentence is checked for</p>
                <ul className="grid gap-1.5 text-xs text-zinc-300">
                  {info.generation.verification.map((v) => (
                    <li key={v} className="flex items-center gap-2">
                      <ShieldCheck size={13} className="text-emerald-400" /> {v}
                    </li>
                  ))}
                </ul>
              </div>
            </Card>
          </section>

          <section aria-labelledby="guardrails" className="space-y-4">
            <div>
              <h2 id="guardrails" className="text-xl font-semibold text-zinc-100">
                Guardrails, layer by layer
              </h2>
              <p className="mt-1 max-w-3xl text-sm text-zinc-400">
                A guardrail is a rule enforced by code around the model, not a request to the model. {info.guardrails.length} are active; each one names
                the attack it stops and the function that does it.
              </p>
            </div>
            <div className="grid items-start gap-4 lg:grid-cols-2">
              {LAYER_ORDER.filter((l) => byLayer(l).length).map((layer) => (
                <LayerCard key={layer} layer={layer} items={byLayer(layer)} />
              ))}
            </div>
          </section>
        </>
      )}

      <section aria-labelledby="limits" className="space-y-4">
        <h2 id="limits" className="text-xl font-semibold text-zinc-100">
          What this does not guarantee
        </h2>
        <Card className={cn("divide-y divide-zinc-800")}>
          {LIMITS.map((l) => (
            <p key={l} className="px-5 py-3.5 text-sm leading-relaxed text-zinc-400">
              {l}
            </p>
          ))}
        </Card>
      </section>
    </div>
  );
}
