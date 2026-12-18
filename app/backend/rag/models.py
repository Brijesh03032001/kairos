"""Internal dataclasses shared by generation, verification and the service layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .text import format_timestamp


@dataclass
class EvidenceItem:
    """One retrieved moment, after the evidence guardrail, as the generator sees it."""

    id: str  # "M1", "M2", ... (what the model must cite)
    hit_id: str
    source: str
    title: str
    time: float
    start: float
    end: float
    transcript: str = ""  # sanitised
    ocr_text: str = ""  # sanitised
    confidence: float = 0.0
    matched_by: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    quarantined: bool = False  # contained instruction-like text: shown, never sent to the LLM
    # Raw cross-encoder logit for (question, moment) when a reranker ran, else None. Positive means
    # the model itself judged the passage relevant to the question (its natural decision boundary).
    relevance: Optional[float] = None

    @property
    def usable_transcript(self) -> str:
        return "" if self.quarantined else self.transcript

    @property
    def usable_ocr(self) -> str:
        return "" if self.quarantined else self.ocr_text

    @property
    def has_text(self) -> bool:
        return bool(self.usable_transcript or self.usable_ocr)

    @property
    def kind(self) -> str:
        if self.usable_transcript and self.usable_ocr:
            return "transcript+screen_text"
        if self.usable_transcript:
            return "transcript"
        if self.usable_ocr:
            return "screen_text"
        return "visual_only"

    @property
    def support_text(self) -> str:
        """Everything a claim citing this moment may legitimately rely on."""
        return " ".join(p for p in (self.title, self.usable_transcript, self.usable_ocr) if p)

    @property
    def timestamp(self) -> str:
        return format_timestamp(self.time)


@dataclass
class SentenceDraft:
    """A candidate answer sentence, before verification."""

    text: str
    cites: list
    quote: str = ""
    # Template sentences ("At 0:45 the audio says: ...") are assembled by code around a
    # verbatim quote: only the quote is a claim about the evidence.
    template: bool = False
