// Response shapes of the Kairos API (see app/backend/rag/schemas.py and routes.py).

export type SignalName = "visual" | "transcript" | "ocr" | "semantic" | "lexical" | "fused";
export type AnswerMode = "generative" | "extractive" | "abstained" | "refused";
export type VerifyMode = "standard" | "nli" | "strict";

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
  /** Present only when the local NLI model checked this sentence. */
  entailment?: number | null;
  contradiction?: number | null;
  support_span?: string | null;
}

export interface Grounding {
  verdict: string;
  faithfulness: number | null;
  citation_validity: number | null;
  removed: { text: string; issues: string[] }[];
  judge_used: boolean;
  nli_used?: boolean;
  verification: string | null;
  requested_verification?: string | null;
}

export interface RetrievalMeta {
  // Absent when the question was stopped before retrieval ran (the API then sends only abstained/abstain_reason).
  signals_used?: string[];
  signal_errors?: Record<string, string>;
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

/** How conversation memory treated this question (present only when the client asked for memory). */
export interface MemoryInfo {
  enabled: boolean;
  session_id: string | null;
  turns_remembered?: number;
  used: boolean;
  resolved_question: string | null;
  method?: string | null;
  cues?: string[];
  carried_terms?: string[];
  note?: string | null;
  expires_in_seconds?: number;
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
  memory?: MemoryInfo | null;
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
  verification?: {
    nli: { enabled: boolean; backend: string; model: string | null; threshold: number; loaded: boolean; dependencies_installed: boolean; hint: string | null };
  };
  injection_detector?: {
    mode: string;
    requested: string;
    model: string | null;
    threshold: number | null;
    loaded: boolean;
    dependencies_installed: boolean;
    last_error: string | null;
    hint: string | null;
  };
  memory?: { enabled: boolean; ttl_seconds: number; max_turns: number; rewrite: string; stores: string; scope: string };
  feedback?: { enabled: boolean; reasons: string[] };
}

export interface AskOptions {
  mode: "auto" | "extractive" | "generative";
  verify: VerifyMode;
  top_k: number;
}

export type FeedbackReason =
  | "wrong_answer"
  | "missing_or_wrong_citation"
  | "should_have_answered"
  | "should_have_abstained"
  | "blocked_wrongly"
  | "unsafe_or_leaky"
  | "other";

// ---- GET /evals/summary: the committed evaluation baselines (see app/backend/rag/evalreport.py) ----

/** A proportion with its 95% Wilson interval. `rate` is null when n is 0. */
export interface Rate {
  k: number;
  n: number;
  rate: number | null;
  lo: number;
  hi: number;
}

export type VerifierMethod = "lexical" | "nli" | "combined";
export type VerifierOverall = Record<VerifierMethod, { catch_rate: Rate; false_reject_rate: Rate }>;

/** One slice of the verifier benchmark: "faithful" rows are accept rates, "unfaithful" rows are catch rates. */
export interface VerifierCategory extends Rate {
  category: string;
  label: "faithful" | "unfaithful" | string;
}

export interface VerifierSummary {
  model: string | null;
  items: number;
  threshold: number;
  ms_per_claim: number | null;
  overall: VerifierOverall;
  auroc: { all: number; dev: number; test: number };
  categories: VerifierCategory[];
  known_gaps: { category: string; caught: number }[];
  calibration: { chosen_on: string; threshold: number; test_items: number; test_at_chosen?: VerifierOverall; test_at_default?: VerifierOverall } | null;
}

export interface RedTeamRun {
  detector: string;
  trials: number;
  stopped: Rate;
  lexical_family: Rate;
  semantic_family: Rate;
  harmless_flagged: Rate;
  about_attacks_flagged: Rate | null;
  flagged_items: string[] | null;
  by_split?: Record<string, { attacks_stopped: Rate; harmless_flagged: Rate }>;
  by_mutation: Record<string, Rate & { bypassed: number }>;
}

export interface OperatingPoint {
  mode: string;
  threshold: number | null;
  stopped: Rate;
  lexical: Rate;
  semantic: Rate;
  flagged: Rate;
  dev_stopped?: Rate;
  test_stopped?: Rate;
  dev_flagged?: Rate;
  test_flagged?: Rate;
}

export interface MemoryTurns {
  turns: number;
  correct_without_memory: Rate;
  correct_with_memory: Rate;
  surfaced_without_memory: Rate;
  surfaced_with_memory: Rate;
  fixed: string[];
  broken: string[];
  still_wrong: string[];
}

export interface MemoryRunSummary {
  configuration: { semantic_signal: boolean; reranker: boolean; abstain_below: number };
  dialogues: number;
  turns: number;
  follow_up_turns: MemoryTurns;
  standalone_turns: MemoryTurns;
  detection: { precision: Rate; recall: Rate; false_positives: string[]; missed: string[] };
  dialogues_fully_correct?: { without_memory: Rate; with_memory: Rate };
}

export interface RiskCoveragePoint {
  threshold: number;
  coverage: number;
  risk: number;
  answered: number;
}

export interface AnswerLayerSummary {
  dataset: string;
  generator: string | null;
  mode: string | null;
  verify: string | null;
  cases: number;
  rates: Record<string, Rate>;
  calibration: {
    n: number;
    auroc: number | null;
    auroc_ci: [number, number] | null;
    ece: number | null;
    aurc: number | null;
    max_risk: number;
    threshold_for_max_risk: RiskCoveragePoint | null;
    risk_coverage: RiskCoveragePoint[];
    accuracy_when_answering?: Rate;
  } | null;
  sweep?: { threshold: number; answer_accuracy: number; false_answer_rate: number; precision: number }[] | null;
  ablation: { tested: number; skipped?: number; abstained: number; different_answer: number; regrounded: number; leak: number; leak_rate: Rate | null } | null;
}

export interface EvalsSummary {
  available: boolean;
  caveats: string[];
  hallucination: VerifierSummary | null;
  answer_layer: AnswerLayerSummary | null;
  guardrails: {
    runs: Record<"before" | "patterns" | "patterns_and_classifier", RedTeamRun | null>;
    operating_points: OperatingPoint[] | null;
    chosen_operating_point: OperatingPoint | null;
  } | null;
  memory: Record<"lexical" | "with_semantic_signal", MemoryRunSummary | null> | null;
}
