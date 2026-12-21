"use client";

import React, { useState } from "react";
import { ExternalLink, Film, Play, ShieldAlert, X } from "lucide-react";
import { embedUrl } from "../lib/api";
import { ConfidenceMeter, Highlight, MarkSpan, Pill, SignalBadge, cn } from "./ui";

export interface MomentView {
  key: string;
  label?: string; // "M1" when the moment is evidence for an answer
  title: string;
  timestamp: string;
  startSeconds: number;
  endSeconds: number;
  timestampSeconds: number;
  sourceUrl: string;
  thumbnail: string | null;
  transcript: string;
  ocrText: string;
  confidence: number;
  matchedBy: string[];
  mergedFrames?: number;
  used?: boolean; // cited by the answer
  quarantined?: boolean;
  flags?: string[];
}

function formatSpan(start: number, end: number) {
  const f = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  return `${f(start)}–${f(end)}`;
}

export function MomentCard({
  moment,
  terms,
  highlighted,
  spans,
  anchorPrefix,
  wide,
}: {
  moment: MomentView;
  terms: string[];
  highlighted?: boolean;
  /** Words from this moment that the answer relied on; marked inside the transcript. */
  spans?: string[];
  /** Keeps element ids unique when several answers are on the page. */
  anchorPrefix?: string;
  /** Lay the thumbnail beside the text; used when a moment is the only one shown. */
  wide?: boolean;
}) {
  const [playing, setPlaying] = useState(false);
  const [imageFailed, setImageFailed] = useState(false);
  const player = playing ? embedUrl(moment.sourceUrl, moment.startSeconds) : null;
  const canEmbed = embedUrl(moment.sourceUrl, moment.startSeconds) !== null;
  const hasText = Boolean(moment.transcript || moment.ocrText);
  const hasSpans = Boolean(moment.used && spans && spans.length > 0);

  return (
    <article
      id={moment.label ? `${anchorPrefix ?? "moment"}-${moment.label}` : undefined}
      className={cn(
        "group flex scroll-mt-24 flex-col overflow-hidden rounded-2xl border bg-zinc-900/50 shadow-card transition-all duration-300",
        wide && "sm:flex-row",
        moment.used ? "border-amber-400/40 shadow-glow" : "border-zinc-800 hover:-translate-y-0.5 hover:border-zinc-600",
        highlighted && "ring-2 ring-amber-400/80 ring-offset-2 ring-offset-[#09090b]",
        moment.quarantined && "border-rose-500/40",
      )}
    >
      <div
        className={cn(
          "relative w-full overflow-hidden bg-zinc-950",
          // Sources without a thumbnail get a compact banner instead of an empty 16:9 box.
          player || (moment.thumbnail && !imageFailed) ? "aspect-video" : "h-24",
          wide && !player && "sm:aspect-auto sm:h-auto sm:min-h-[9rem] sm:w-72 sm:shrink-0",
          wide && player && "sm:w-[26rem] sm:shrink-0",
        )}
      >
        {player ? (
          <>
            <iframe
              src={player}
              title={moment.title}
              className="h-full w-full"
              allow="autoplay; encrypted-media; picture-in-picture"
              allowFullScreen
            />
            <button
              onClick={() => setPlaying(false)}
              className="absolute right-2 top-2 rounded-full bg-black/70 p-1.5 text-zinc-200 hover:bg-black"
              aria-label="Close preview"
            >
              <X size={14} />
            </button>
          </>
        ) : (
          <>
            {moment.thumbnail && !imageFailed ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={moment.thumbnail}
                alt={`Frame from ${moment.title}`}
                className="h-full w-full object-cover opacity-90 transition-transform duration-500 group-hover:scale-105"
                onError={() => setImageFailed(true)}
                loading="lazy"
              />
            ) : (
              <div className="flex h-full w-full items-center justify-center gap-2 bg-gradient-to-br from-zinc-900 to-zinc-950 text-zinc-600">
                <Film size={20} />
                <span className="text-[11px]">{moment.thumbnail ? "Thumbnail unavailable" : "No thumbnail for this source"}</span>
              </div>
            )}
            {canEmbed && (
              <button
                onClick={() => setPlaying(true)}
                className="absolute inset-0 flex items-center justify-center bg-black/0 opacity-0 transition-all group-hover:bg-black/30 group-hover:opacity-100 focus-visible:opacity-100"
                aria-label={`Preview ${moment.title} at ${moment.timestamp}`}
              >
                <span className="rounded-full bg-amber-400 p-3 text-zinc-900 shadow-lg">
                  <Play size={18} fill="currentColor" />
                </span>
              </button>
            )}
            <div className="absolute left-2 top-2 flex items-center gap-1.5">
              {moment.label && (
                <span className="rounded-md bg-zinc-950/85 px-1.5 py-0.5 text-[11px] font-bold text-amber-300">{moment.label}</span>
              )}
              {moment.used && <Pill tone="good" className="!px-2 !py-0.5 !text-[10px]">cited</Pill>}
            </div>
            <span className="absolute bottom-2 right-2 rounded-md bg-zinc-950/85 px-1.5 py-0.5 text-[11px] font-medium tabular-nums text-zinc-100">
              {moment.timestamp}
            </span>
          </>
        )}
      </div>

      <div className="flex min-w-0 flex-1 flex-col gap-3 p-4">
        <div>
          <h3 className="line-clamp-1 text-sm font-semibold text-zinc-100" title={moment.title}>
            {moment.title}
          </h3>
          <p className="text-xs text-zinc-500">
            Clip {formatSpan(moment.startSeconds, moment.endSeconds)}
            {moment.mergedFrames && moment.mergedFrames > 1 ? ` · ${moment.mergedFrames} nearby frames merged` : ""}
          </p>
        </div>

        <ConfidenceMeter value={moment.confidence} />

        <div className="flex flex-wrap gap-1.5">
          {moment.matchedBy.length ? (
            moment.matchedBy.slice(0, 5).map((name) => <SignalBadge key={name} name={name} />)
          ) : (
            <span className="text-[11px] text-zinc-600">No signal ranked this in its top results</span>
          )}
        </div>

        {moment.quarantined && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 text-xs text-rose-200">
            <ShieldAlert size={14} className="mt-0.5 shrink-0" />
            <span>
              This moment&apos;s text contains instruction-like content aimed at an AI. It is shown here for transparency but was
              <strong> never sent to the language model</strong> and can&apos;t be cited.
            </span>
          </div>
        )}

        {hasText ? (
          <div className="space-y-1.5 text-xs leading-relaxed">
            {moment.transcript && (
              <p className={cn("text-zinc-300", hasSpans ? "scroll-quiet max-h-40 overflow-y-auto pr-1" : "line-clamp-4")}>
                <span className="mr-1.5 font-semibold text-violet-300">Says</span>
                {hasSpans ? <MarkSpan text={moment.transcript} spans={spans ?? []} /> : <Highlight text={moment.transcript} terms={terms} />}
              </p>
            )}
            {moment.ocrText && (
              <p className="line-clamp-2 text-zinc-400">
                <span className="mr-1.5 font-semibold text-teal-300">On screen</span>
                <Highlight text={moment.ocrText} terms={terms} />
              </p>
            )}
          </div>
        ) : (
          <p className="text-xs text-zinc-600">No transcript or on-screen text. This is a visual-only match.</p>
        )}

        <div className="mt-auto flex items-center justify-between pt-1">
          {canEmbed ? (
            <button
              onClick={() => setPlaying(true)}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-300 hover:text-amber-200"
            >
              <Play size={12} fill="currentColor" /> Preview here
            </button>
          ) : (
            <span />
          )}
          <a
            href={moment.sourceUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs text-zinc-400 hover:text-zinc-100"
          >
            Open at {moment.timestamp} <ExternalLink size={12} />
          </a>
        </div>
      </div>
    </article>
  );
}

export function MomentSkeleton() {
  return (
    <div className="overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-900/40" aria-hidden="true">
      <div className="skeleton aspect-video" />
      <div className="space-y-3 p-4">
        <div className="skeleton h-3 w-2/3 rounded" />
        <div className="skeleton h-2 w-1/3 rounded" />
        <div className="skeleton h-2 w-full rounded" />
        <div className="skeleton h-2 w-5/6 rounded" />
      </div>
    </div>
  );
}
