import type { AskOptions, AskResponse, PipelineInfo, SearchResponse } from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "/api";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public retryAfter?: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError("Can't reach the ShotSpot API. Is the backend running?", 0);
  }
  if (response.status === 429) {
    const retry = Number(response.headers.get("retry-after")) || undefined;
    throw new ApiError(
      `You're going a little fast. Try again${retry ? ` in ${retry}s` : " shortly"}.`,
      429,
      retry,
    );
  }
  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      detail = typeof body?.detail === "string" ? body.detail : "";
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail || `Request failed (${response.status}).`, response.status);
  }
  return (await response.json()) as T;
}

export function ask(question: string, options: AskOptions, signal?: AbortSignal): Promise<AskResponse> {
  return request<AskResponse>("/ask", {
    method: "POST",
    body: JSON.stringify({ question, ...options }),
    signal,
  });
}

export async function searchMoments(query: string, topK = 18, signal?: AbortSignal): Promise<SearchResponse> {
  const body = await request<SearchResponse>("/search", {
    method: "POST",
    body: JSON.stringify({ query, mode: "hybrid", top_k: topK }),
    signal,
  });
  if (!body.ok) throw new ApiError(body.error || "Search failed.", 200);
  return body;
}

export function pipelineInfo(signal?: AbortSignal): Promise<PipelineInfo> {
  return request<PipelineInfo>("/pipeline/info", { signal });
}

export async function health(): Promise<{ status: string; database: string; demo?: boolean }> {
  return request("/health");
}

/** Embed URL that starts a YouTube/Twitch video at a timestamp, or null if the source can't be embedded. */
export function embedUrl(sourceUrl: string, startSeconds: number): string | null {
  const youtube = sourceUrl.match(/(?:youtube\.com\/watch\?v=|youtu\.be\/)([A-Za-z0-9_-]{6,20})/);
  if (youtube) return `https://www.youtube.com/embed/${youtube[1]}?start=${Math.floor(startSeconds)}&autoplay=1`;
  const twitch = sourceUrl.match(/twitch\.tv\/videos\/(\d+)/);
  if (twitch && typeof window !== "undefined") {
    return `https://player.twitch.tv/?video=${twitch[1]}&t=${Math.floor(startSeconds)}s&parent=${window.location.hostname}`;
  }
  return null;
}

const STOP = new Set(
  "a an and are as at be but by can did do does for from had has have how i if in into is it its just of on or that the their there these they this to was we were what when where which who why will with you your".split(" "),
);

/** Words of the query worth highlighting in a snippet. */
export function queryTerms(query: string): string[] {
  return Array.from(
    new Set(
      query
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((w) => w.length >= 3 && !STOP.has(w)),
    ),
  );
}
