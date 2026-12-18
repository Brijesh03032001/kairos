// Response shapes of the ShotSpot API (see app/backend/rag/schemas.py and routes.py).

export type SignalName = "visual" | "transcript" | "ocr" | "semantic" | "lexical" | "fused";
export type AnswerMode = "generative" | "extractive" | "abstained" | "refused";

export interface Citation {
  id: string; // "M1"... what the answer cites
  moment_id: string;
  source_url: string;
  title: string;
  timestamp: string; // "m:ss"
  timestamp_seconds: number;
  start_seconds: number;
  end_seconds: number;
  thumbnail: string | null;
  transcript: string;
  ocr_text: string;
  kind: string;
  confidence: number;
  matched_by: string[];
  used: boolean;
  quarantined: boolean;
  flags: string[];
}

export interface AnswerSentence {
  text: string;
  cites: string[];
  quote: string;
  supported: boolean;
  support: number;
  issues: string[];
}

export interface Grounding {
  verdict: string;
  faithfulness: number | null;
  citation_validity: number | null;
  removed: { text: string; issues: string[] }[];
  judge_used: boolean;
  verification: string | null;
}

export interface RetrievalMeta {
  signals_used: string[];
  signal_errors: Record<string, string>;
  query_type?: string;
  weights?: Record<string, number>;
  candidates?: number;
  top_confidence?: number;
  reranked?: boolean;
  timings_ms?: Record<string, number>;
  threshold?: number;
  top_usable_confidence?: number;
  abstained?: boolean;
  abstain_reason?: string | null;
}

export interface GuardrailReport {
  input: { action: string; flags: string[]; redactions: Record<string, number>; reason: string | null };
  evidence: { quarantined: number; dropped_asr_boilerplate: number; dropped_neighbour_frames?: number; flags: string[] };
  output: { blocked: boolean; flags: string[] };
}

export interface AskResponse {
  ok: boolean;
  request_id: string;
  question: string;
  answer: string;
  answer_mode: AnswerMode;
  fallback_reason: string | null;
  sentences: AnswerSentence[];
  citations: Citation[];
  grounding: Grounding;
  retrieval: RetrievalMeta;
  guardrails: GuardrailReport;
  llm: { provider: string; model: string; input_tokens: number; output_tokens: number; request_id: string | null } | null;
  timings_ms: Record<string, number>;
}

export interface Moment {
  id: string;
  url: string | null; // thumbnail
  timestamp: string; // "1m 5s"
  timestamp_seconds: number;
  start_seconds: number;
  end_seconds: number;
  score: number;
  confidence: number;
  fusion_score: number;
  low_confidence: boolean;
  matched_by: string[];
  signal_scores: Record<string, number>;
  merged_frames: number;
  source_url: string;
  title: string;
  transcript: string;
  ocr_text: string;
}

export interface SearchResponse {
  ok: boolean;
  error?: string;
  mode: string;
  results: Moment[];
  retrieval?: RetrievalMeta;
  guardrails?: { input: GuardrailReport["input"] };
}

export interface EmbeddingEntry {
  id: string;
  model: string;
  kind: string;
  modality: string;
  dimensions: number | null;
  field: string;
  stage: string;
  optional?: boolean;
  notes: string;
}

export interface GuardrailPolicyEntry {
  layer: string;
  id: string;
  title: string;
  protects_against: string;
  impl: string;
}

export interface PipelineInfo {
  demo: boolean;
  corpus: string;
  embeddings: EmbeddingEntry[];
  retrieval: {
    signals: string[];
    clip_query_backend: string;
    semantic: { enabled: boolean; backend: string; model: string | null; reason?: string };
    fusion: string;
    merge_window_seconds: number;
    abstain_below: number;
    reranker: { enabled: boolean; model: string | null };
    note: string;
  };
  generation: {
    configured: boolean;
    provider: string | null;
    model: string | null;
    effort: string | null;
    endpoint?: string | null;
    modes: string[];
    structured_output: boolean;
    verification: string[];
    extractive_fallback: boolean;
  };
  guardrails: GuardrailPolicyEntry[];
}

export interface AskOptions {
  mode: "auto" | "extractive" | "generative";
  verify: "standard" | "strict";
  top_k: number;
}
