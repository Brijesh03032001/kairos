"""Public request/response contracts for the RAG endpoints (also drives the OpenAPI docs)."""

from __future__ import annotations

from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field

SignalName = Literal["fused", "visual", "transcript", "ocr", "semantic", "lexical"]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    source_url: Optional[str] = Field(default=None, max_length=2048)
    allowed_sources: Optional[List[str]] = Field(default=None, max_length=50)
    top_k: int = Field(default=5, ge=1, le=10, description="Evidence moments handed to the answer writer")
    mode: Literal["auto", "generative", "extractive"] = Field(
        default="auto",
        description="auto = Claude if configured else extractive; extractive never calls an LLM",
    )
    verify: Literal["standard", "nli", "strict"] = Field(
        default="standard",
        description=(
            "standard = deterministic checks; nli adds a local entailment model and fails closed if it is "
            "unavailable; strict adds a second-pass LLM judge (and the NLI model when available), failing closed"
        ),
    )
    min_confidence: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Override the abstention threshold for this request"
    )
    session_id: Optional[str] = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{16,64}$",
        description="Continue a conversation: the id returned in `memory.session_id` of an earlier answer",
    )
    remember: bool = Field(
        default=False,
        description=(
            "Keep this question (PII-redacted, never the answer) for a short time so follow-ups such as 'and the "
            "second one?' can be understood. Implied by `session_id`. Without either, the request is stateless."
        ),
    )


class Citation(BaseModel):
    id: str
    moment_id: str
    source_url: str
    title: str
    timestamp: str
    timestamp_seconds: int
    start_seconds: int
    end_seconds: int
    thumbnail: Optional[str] = None
    transcript: str = ""
    ocr_text: str = ""
    kind: str
    confidence: float
    matched_by: List[str] = []
    used: bool = False
    quarantined: bool = False
    flags: List[str] = []


class AnswerSentence(BaseModel):
    text: str
    cites: List[str]
    quote: str = ""
    supported: bool = True
    support: float = 1.0
    issues: List[str] = []
    # Present only when the NLI check ran on this sentence.
    entailment: Optional[float] = None
    contradiction: Optional[float] = None
    support_span: Optional[str] = None


class AskResponse(BaseModel):
    ok: bool = True
    request_id: str
    question: str
    answer: str
    answer_mode: Literal["generative", "extractive", "abstained", "refused"]
    fallback_reason: Optional[str] = None
    sentences: List[AnswerSentence] = []
    citations: List[Citation] = []
    grounding: dict[str, Any]
    retrieval: dict[str, Any]
    guardrails: dict[str, Any]
    llm: Optional[dict[str, Any]] = None
    timings_ms: dict[str, float] = {}
    # Present only when the client asked for memory: the session id, and how (if at all) a follow-up was re-read.
    memory: Optional[dict[str, Any]] = None


FeedbackReason = Literal[
    "wrong_answer", "missing_or_wrong_citation", "should_have_answered", "should_have_abstained",
    "blocked_wrongly", "unsafe_or_leaky", "other",
]


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=4, max_length=64, pattern=r"^[A-Za-z0-9_-]+$", description="`request_id` of an answer this server gave")
    rating: Literal["up", "down"]
    reason: Optional[FeedbackReason] = Field(default=None, description="Why the answer was not good (down-votes only)")
    comment: Optional[str] = Field(default=None, max_length=300, description="Optional note; PII is redacted before it is stored")
