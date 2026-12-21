"use client";

import React, { useEffect, useState } from "react";
import { ArrowUp, History, Plus, Search, SlidersHorizontal, Square, Trash2 } from "lucide-react";
import type { AskOptions, PipelineInfo } from "../lib/types";
import { Kbd, Pill, Segmented, cn } from "./ui";

export type View = "ask" | "moments";

interface ComposerProps {
  query: string;
  onQuery: (v: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  busy: boolean;
  view: View;
  onView: (v: View) => void;
  options: AskOptions;
  onOptions: (o: AskOptions) => void;
  info: PipelineInfo | null;
  remember: boolean;
  onRemember: (on: boolean) => void;
  memoryCount: number;
  onForget: () => void;
  hasThread: boolean;
  onNewChat: () => void;
  inputRef: React.RefObject<HTMLInputElement>;
}

export function Composer(p: ComposerProps) {
  const [showOptions, setShowOptions] = useState(false);
  const [focused, setFocused] = useState(false);
  const nli = p.info?.verification?.nli;
  const detector = p.info?.injection_detector;
  const memoryAvailable = p.info?.memory?.enabled !== false;
  const canSend = !p.busy && p.query.trim().length > 0;

  // Close the options panel on Escape, like any popover.
  useEffect(() => {
    if (!showOptions) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setShowOptions(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showOptions]);

  const placeholder =
    p.view === "moments"
      ? "Describe a moment: what's said, shown or written…"
      : p.hasThread
        ? p.remember && memoryAvailable
          ? "Ask a follow-up, or something new…"
          : "Ask another question…"
        : "Ask about your videos…";

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (canSend) p.onSubmit();
      }}
      role="search"
      aria-label="Ask Kairos"
      className="mx-auto w-full max-w-3xl"
    >
      <div
        className={cn(
          "relative flex items-center gap-2 rounded-2xl border bg-zinc-900/95 p-2 shadow-[0_10px_40px_-14px_rgba(0,0,0,0.9)] backdrop-blur transition-all",
          focused ? "border-amber-400/60 shadow-glow" : "border-zinc-700/80",
        )}
      >
        <Search className="ml-3 shrink-0 text-zinc-500" size={18} aria-hidden="true" />
        <input
          ref={p.inputRef}
          value={p.query}
          onChange={(e) => p.onQuery(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={(e) => e.key === "Escape" && (e.target as HTMLInputElement).blur()}
          maxLength={500}
          placeholder={placeholder}
          className="min-w-0 flex-1 bg-transparent px-2 py-2.5 text-[15px] text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
          aria-label={p.view === "ask" ? "Your question" : "Describe the moment to find"}
          autoComplete="off"
          enterKeyHint="send"
        />
        {!p.query && !focused && (
          <span className="mr-1 hidden sm:block" aria-hidden="true">
            <Kbd>/</Kbd>
          </span>
        )}
        {p.busy ? (
          <button
            type="button"
            onClick={p.onStop}
            className="inline-flex h-10 items-center gap-2 rounded-xl bg-zinc-800 px-4 text-sm font-semibold text-zinc-100 transition-colors hover:bg-zinc-700"
            aria-label="Stop"
          >
            <Square size={13} fill="currentColor" /> Stop
          </button>
        ) : (
          <button
            type="submit"
            disabled={!canSend}
            className="inline-flex h-10 items-center gap-2 rounded-xl bg-amber-400 px-4 text-sm font-semibold text-zinc-900 transition-all hover:bg-amber-300 disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-500"
          >
            {p.view === "ask" ? "Ask" : "Search"} <ArrowUp size={15} strokeWidth={2.5} />
          </button>
        )}
      </div>

      <div className="mt-2.5 flex flex-nowrap items-center gap-x-2 px-1 sm:flex-wrap sm:gap-x-3 sm:gap-y-2">
        <Segmented
          label="Result style"
          value={p.view}
          onChange={p.onView}
          size="sm"
          options={[
            { value: "ask", label: "Answer", hint: "A cited, verified answer plus the evidence moments" },
            { value: "moments", label: "Moments", hint: "Moments only: ranked moments with match explanations, no written answer" },
          ]}
        />

        {p.view === "ask" && memoryAvailable && (
          <div className="flex shrink-0 items-center gap-1 sm:gap-1.5">
            <button
              type="button"
              role="switch"
              aria-checked={p.remember}
              onClick={() => p.onRemember(!p.remember)}
              title={
                p.remember
                  ? "Follow-ups like “Where?” are understood. The server keeps only your own questions (personal details removed), for up to an hour. Turning this off erases them."
                  : "Memory is off: every question is answered on its own."
              }
              className="inline-flex items-center gap-2 rounded-lg px-2 py-1.5 text-xs text-zinc-400 transition-colors hover:bg-zinc-900 hover:text-zinc-100"
            >
              <span className={cn("relative h-4 w-7 rounded-full transition-colors", p.remember ? "bg-amber-400" : "bg-zinc-700")}>
                <span className={cn("absolute top-0.5 h-3 w-3 rounded-full bg-zinc-950 transition-all", p.remember ? "left-[14px]" : "left-0.5")} />
              </span>
              <History size={13} aria-hidden="true" /> <span className="hidden min-[400px]:inline">Memory</span>
            </button>
            {p.remember && p.memoryCount > 0 && (
              <span className="inline-flex items-center gap-1 text-[11px] text-zinc-500">
                <span className="hidden sm:inline">remembering {p.memoryCount} {p.memoryCount === 1 ? "question" : "questions"}</span>
                <span className="rounded-full bg-zinc-800 px-1.5 py-0.5 tabular-nums text-zinc-300 sm:hidden" aria-label={`${p.memoryCount} remembered`}>
                  {p.memoryCount}
                </span>
                <button
                  type="button"
                  onClick={p.onForget}
                  className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 font-medium text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-rose-300"
                  title="Erase what the server remembers about this conversation"
                  aria-label="Forget this conversation"
                >
                  <Trash2 size={12} /> <span className="hidden sm:inline">Forget</span>
                </button>
              </span>
            )}
          </div>
        )}

        <div className="ml-auto flex shrink-0 items-center gap-0.5 sm:gap-1">
          {p.view === "ask" && (
            <button
              type="button"
              onClick={() => setShowOptions((v) => !v)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs transition-colors",
                showOptions ? "bg-zinc-800 text-zinc-100" : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100",
              )}
              aria-expanded={showOptions}
              aria-controls="composer-options"
              aria-label="Options"
            >
              <SlidersHorizontal size={13} /> <span className="hidden sm:inline">Options</span>
            </button>
          )}
          {p.hasThread && (
            <button
              type="button"
              onClick={p.onNewChat}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-zinc-400 transition-colors hover:bg-zinc-900 hover:text-zinc-100"
              aria-label="New chat"
            >
              <Plus size={13} /> <span className="hidden sm:inline">New chat</span>
            </button>
          )}
        </div>
      </div>

      {p.view === "ask" && showOptions && (
        <div id="composer-options" className="mt-2.5 animate-fade-in space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/90 p-3.5 backdrop-blur">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
            <div className="flex items-center gap-2 text-xs text-zinc-400">
              <span>Answer writer</span>
              <Segmented
                label="Answer writer"
                size="sm"
                value={p.options.mode}
                onChange={(mode) => p.onOptions({ ...p.options, mode })}
                options={[
                  { value: "auto", label: "Auto", hint: "A language model if one is configured, otherwise verbatim quotes" },
                  { value: "extractive", label: "Quotes only", hint: "Never calls an AI model; cannot hallucinate" },
                  { value: "generative", label: "AI-written", hint: "A language model writes it; every sentence is still verified" },
                ]}
              />
            </div>
            <div className="flex items-center gap-2 text-xs text-zinc-400">
              <span>Checking</span>
              <Segmented
                label="Verification strictness"
                size="sm"
                value={p.options.verify}
                onChange={(verify) => p.onOptions({ ...p.options, verify })}
                options={[
                  { value: "standard", label: "Standard", hint: "Deterministic checks: citations, verbatim quotes, numbers, names" },
                  {
                    value: "nli",
                    label: "NLI",
                    disabled: nli ? !nli.enabled : false,
                    hint: nli?.enabled ? "Adds a local entailment model that reads meaning, not just words" : (nli?.hint ?? "Local NLI model unavailable on this server"),
                  },
                  { value: "strict", label: "Strict", hint: "Adds a second-pass LLM fact-check and fails closed if it is unavailable" },
                ]}
              />
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-500">
            {nli && (
              <Pill tone={nli.enabled ? "good" : "neutral"} className="!px-2 !py-0.5 !text-[10px]">
                NLI verifier {nli.enabled ? (nli.loaded ? "loaded" : "ready") : "off"}
              </Pill>
            )}
            {detector && (
              <Pill tone={detector.mode === "heuristic" ? "neutral" : "good"} className="!px-2 !py-0.5 !text-[10px]">
                Injection detector: {detector.mode}
              </Pill>
            )}
            {nli && !nli.enabled && nli.hint && <span>{nli.hint}</span>}
          </div>
        </div>
      )}
    </form>
  );
}
