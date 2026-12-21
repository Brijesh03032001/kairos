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
