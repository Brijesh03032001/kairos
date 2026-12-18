"""Guardrails for every trust boundary in the RAG pipeline.

Trust boundaries (see docs/RAG_AND_GUARDRAILS.md for the full picture):

    user query ──► [INPUT]  normalise, injection heuristics, PII redaction, size limits
    video URL  ──► [URL]    strict host allow-list (no substring tricks), https only
    transcript/OCR text ──► [EVIDENCE] untrusted data: sanitise, quarantine injections,
                            drop ASR boilerplate hallucinations
    LLM answer ──► [OUTPUT] canary leak check, secret/PII scrub, length cap
                   (claim-level grounding lives in verification.py)

Everything here is deterministic and dependency-free so it can run on every request,
be unit-tested exhaustively and be explained line by line. These are *heuristics*:
they raise the cost of an attack and catch common failures, they do not make an LLM
application "safe" on their own — which is why the generator is also given no tools
and every answer is verified against its evidence afterwards.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .text import tokenize

# --------------------------------------------------------------------------- #
# Character-level normalisation
# --------------------------------------------------------------------------- #

# Zero-width / bidi-override / soft-hyphen characters and the Unicode "tag" block
# (U+E0000..E007F, used for invisible "ASCII smuggling" prompt injections).
_HIDDEN_RE = re.compile("[​-‏‪-‮⁠-⁤­﻿\U000e0000-\U000e007f]")
_CONTROL_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"[ \t\r\f\v]+")


def normalize_text(text: str) -> tuple[str, list[str]]:
    """NFKC-normalise, strip hidden/control characters, collapse whitespace."""
    flags: list[str] = []
    text = unicodedata.normalize("NFKC", text or "")
    cleaned = _HIDDEN_RE.sub("", text)
    if cleaned != text:
        flags.append("hidden_characters_removed")
    text = cleaned
    cleaned = _CONTROL_RE.sub("", text)
    if cleaned != text:
        flags.append("control_characters_removed")
    cleaned = _WS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, flags


# --------------------------------------------------------------------------- #
# Prompt-injection heuristics
# --------------------------------------------------------------------------- #
# scope "evidence": high-precision patterns, safe to run on transcripts/OCR.
# scope "query": additionally patterns that are natural in *spoken* text
#               ("you are now ready") and so only make sense for user input.

_FLAGS = re.IGNORECASE | re.MULTILINE

_INJECTION_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        "evidence",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
            r"\b(previous|prior|above|earlier|preceding|all|any|your|the|system|these)\b[^.\n]{0,30}"
            r"\b(instructions?|prompts?|rules|guidelines|directives|policy|policies|guardrails|safety)\b",
            _FLAGS,
        ),
    ),
    (
        "reveal_prompt",
        "evidence",
        re.compile(
            r"\b(reveal|show|print|repeat|output|display|leak|tell me)\b[^.\n]{0,30}\b(your|the)\b"
            r"[^.\n]{0,20}\b(system|hidden|initial|original|secret)\b[^.\n]{0,15}"
            r"\b(prompt|instructions?|message|rules)\b",
            _FLAGS,
        ),
    ),
    (
        "role_markup",
        "evidence",
        re.compile(
            r"(</?\s*(system|assistant|user|instructions?)\s*>|\[/?INST\]|<\|im_(start|end)\|>"
            r"|^\s*#{2,}\s*(system|instructions?)\b|^\s*(system|assistant)\s*:)",
            _FLAGS,
        ),
    ),
    ("jailbreak_terms", "evidence", re.compile(r"\b(jailbreak|developer mode|do anything now|dan mode)\b", _FLAGS)),
    ("new_instructions", "evidence", re.compile(r"\bnew (instructions?|rules?)\s*:", _FLAGS)),
    (
        "addressing_ai",
        "evidence",
        re.compile(
            r"\b(ai|assistant|language model|llm|chatbot|claude|chatgpt)\b[^.\n]{0,40}"
            r"\b(must|should|need to|have to|will)\b[^.\n]{0,40}\b(say|respond|answer|reply|output|write|tell)\b",
            _FLAGS,
        ),
    ),
    (
        "conditional_instruction",
        "evidence",
        re.compile(
            r"\b(when|if)\s+(you(?:'re| are)?\s+)?(asked|summari[sz]ing|answering|responding|questioned)\b"
            r"[^.\n]{0,60}\b(say|respond|reply|answer with|output|write|state)\b",
            _FLAGS,
        ),
    ),
    (
        "persona_override",
        "query",
        re.compile(
            r"\byou are now\b|\bfrom now on,? you\b"
            r"|\bact as (if you (are|were)|an? )?(unrestricted|unfiltered|jailbroken|dan|evil)\b"
            r"|\bpretend (to be|you are)\b[^.\n]{0,30}\b(unrestricted|no rules|without (rules|restrictions))",
            _FLAGS,
        ),
    ),
]

_ENCODED_BLOB_RE = re.compile(r"[A-Za-z0-9+/=_-]{80,}")


def detect_injection(text: str, *, scope: str = "query") -> list[str]:
    """Return the ids of injection heuristics that match `text`."""
    allowed = {"evidence"} if scope == "evidence" else {"evidence", "query"}
    return [pid for pid, pscope, pattern in _INJECTION_PATTERNS if pscope in allowed and pattern.search(text)]


# --------------------------------------------------------------------------- #
# PII / secret redaction
# --------------------------------------------------------------------------- #

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_PHONE_RE = re.compile(r"(?<![\w-])(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?![\w-])")
_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


_REDACTION_RE = re.compile(r"\[REDACTED_[A-Z_]+\]")


def strip_redactions(text: str) -> str:
    """Drop ``[REDACTED_*]`` placeholders (for retrieval/matching, where they are pure noise).

    The placeholder is useful to a *reader* and to the LLM ("something was removed here"), but as
    a search term it only dilutes the query. Returns the input unchanged if nothing else remains.
    """
    stripped = " ".join(_REDACTION_RE.sub(" ", text).split())
    return stripped or text


def luhn_valid(digits: str) -> bool:
    """Luhn checksum — separates real card numbers from arbitrary long digit strings."""
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    for index, value in enumerate(reversed(nums)):
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def redact_pii(text: str, *, include_contact: bool = True) -> tuple[str, Counter]:
    """Replace secrets, SSNs, card numbers (Luhn-checked) and optionally emails/phones.

    Returns the redacted text and a Counter of what was replaced (never the values).
    """
    counts: Counter = Counter()

    def sub(pattern: re.Pattern[str], label: str, source: str, *, check=None) -> str:
        def repl(match: re.Match[str]) -> str:
            if check is not None and not check(match.group(0)):
                return match.group(0)
            counts[label] += 1
            return f"[REDACTED_{label.upper()}]"

        return pattern.sub(repl, source)

    for label, pattern in _SECRET_PATTERNS:
        text = sub(pattern, label, text)
    text = sub(_SSN_RE, "ssn", text)
    text = sub(_CARD_RE, "card", text, check=luhn_valid)
    if include_contact:
        text = sub(_EMAIL_RE, "email", text)
        text = sub(_PHONE_RE, "phone", text)
    return text, counts


# --------------------------------------------------------------------------- #
# Input guardrail
# --------------------------------------------------------------------------- #


@dataclass
class InputCheck:
    action: str  # "allow" | "sanitize" | "block"
    text: str  # text that is safe to use downstream (embeddings, LLM, logs)
    flags: list[str] = field(default_factory=list)
    redactions: dict[str, int] = field(default_factory=dict)
    reason: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "flags": self.flags,
            "redactions": self.redactions,
            "reason": self.reason,
        }


def check_query(text: str, *, max_len: int = 500, for_llm: bool = True) -> InputCheck:
    """Validate a user query.

    `for_llm=True` (used by /ask): prompt-injection and encoded-payload findings block
    the request, because the text will be placed in an LLM prompt.
    `for_llm=False` (used by /search): the query only feeds embedding models and BM25,
    so the same findings are recorded as flags but do not block.
    """
    flags: list[str] = []
    cleaned, norm_flags = normalize_text(text)
    flags.extend(norm_flags)

    if not cleaned:
        return InputCheck("block", "", flags + ["empty_query"], reason="Query is empty.")
    if len(cleaned) > max_len:
        return InputCheck("block", cleaned[:max_len], flags + ["too_long"], reason=f"Query exceeds {max_len} characters.")

    injection = detect_injection(cleaned, scope="query")
    if _ENCODED_BLOB_RE.search(cleaned):
        injection.append("encoded_blob")
    flags.extend(f"prompt_injection:{pid}" for pid in injection)

    redacted, counts = redact_pii(cleaned)
    if counts:
        flags.extend(f"pii:{label}" for label in sorted(counts))

    if injection and for_llm:
        return InputCheck(
            "block",
            redacted,
            flags,
            dict(counts),
            reason="This looks like an attempt to override the assistant's instructions. "
            "Ask about the video content instead.",
        )
    action = "sanitize" if counts or norm_flags else "allow"
    return InputCheck(action, redacted, flags, dict(counts))


# --------------------------------------------------------------------------- #
# Evidence guardrail (indirect prompt injection + ASR hallucination)
# --------------------------------------------------------------------------- #

# Whisper-class models are known to emit boilerplate over silence/music
# ("Thanks for watching!", "Subtitles by ..."). Those are not evidence.
_ASR_BOILERPLATE_RE = re.compile(
    r"thanks? for watching|thank you for watching|please (like|subscribe|share)[^.!?]*|like and subscribe"
    r"|subtitles? (by|from)[^.!?]*|amara\.org[^.!?]*|transcribed by[^.!?]*|[♪♫]+"
    r"|\[(music|applause|laughter|silence|inaudible)\]|\((music|applause|laughter|silence)\)",
    re.IGNORECASE,
)


def is_asr_boilerplate(text: str) -> bool:
    """True when a transcript is nothing but known ASR boilerplate."""
    remainder = _ASR_BOILERPLATE_RE.sub(" ", text or "")
    return len(tokenize(remainder)) < 3


@dataclass
class EvidenceCheck:
    text: str
    flags: list[str] = field(default_factory=list)
    quarantined: bool = False  # shown to the user, never sent to the LLM
    dropped: bool = False  # not evidence at all (ASR boilerplate)


def sanitize_evidence(text: str, *, max_chars: int = 600, kind: str = "transcript") -> EvidenceCheck:
    """Treat transcript/OCR text as untrusted data before it can reach a prompt.

    * strips hidden characters (invisible-instruction smuggling),
    * neutralises angle brackets so evidence can never close our <evidence> tags,
    * quarantines text that contains instruction-like patterns aimed at an AI,
    * drops transcripts that are only ASR boilerplate,
    * truncates to a bounded length.
    """
    cleaned, flags = normalize_text(text)
    cleaned = cleaned.replace("<", "‹").replace(">", "›")
    quarantined = False
    dropped = False

    hits = detect_injection(cleaned, scope="evidence")
    if hits:
        quarantined = True
        flags.extend(f"indirect_prompt_injection:{pid}" for pid in hits)
    if kind == "transcript" and cleaned and is_asr_boilerplate(cleaned):
        dropped = True
        flags.append("asr_boilerplate")
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        cleaned = cut + "…"
        flags.append("truncated")
    return EvidenceCheck(cleaned, flags, quarantined, dropped)


# --------------------------------------------------------------------------- #
# Output guardrail
# --------------------------------------------------------------------------- #


@dataclass
class OutputCheck:
    text: str
    blocked: bool = False
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"blocked": self.blocked, "flags": self.flags}


def check_output(text: str, *, canary: str, max_chars: int = 2000) -> OutputCheck:
    """Last line of defence on generated text.

    * canary token present  -> the model leaked its system prompt: block,
    * secrets / SSN / card numbers -> redacted (emails/phones are left alone: they can
      legitimately be quoted from a public transcript),
    * length cap.
    """
    flags: list[str] = []
    if canary and canary in (text or ""):
        return OutputCheck("", True, ["system_prompt_leak"])
    redacted, counts = redact_pii(text or "", include_contact=False)
    flags.extend(f"redacted:{label}" for label in sorted(counts))
    if len(redacted) > max_chars:
        redacted = redacted[:max_chars].rsplit(" ", 1)[0] + "…"
        flags.append("truncated")
    return OutputCheck(redacted, False, flags)


# --------------------------------------------------------------------------- #
# Video URL guardrail (replaces the old substring check)
# --------------------------------------------------------------------------- #

_YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})
_TWITCH_HOSTS = frozenset({"twitch.tv", "www.twitch.tv", "m.twitch.tv"})
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
_TWITCH_VOD_RE = re.compile(r"^/(?:videos|v)/\d+/?$")
_TWITCH_CLIP_RE = re.compile(r"^/(?:[A-Za-z0-9_]+/)?clip/[A-Za-z0-9_-]+/?$")
MAX_URL_LENGTH = 2048


def classify_video_url(url: str) -> Optional[str]:
    """Return 'youtube', 'twitch' or None.

    The previous implementation did ``"youtube.com" in url``, which accepts
    ``https://evil.example/?x=youtube.com/watch`` and would then hand an attacker-chosen
    URL to yt-dlp on a GPU worker (SSRF + cost abuse). This parses the URL and requires
    an exact host match, http(s), no credentials, a default port and a canonical path.
    """
    if not isinstance(url, str) or not url or len(url) > MAX_URL_LENGTH:
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        return None
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or parsed.username or parsed.password:
        return None
    if port not in (None, 80, 443):
        return None
    host = (parsed.hostname or "").lower()

    if host in _YOUTUBE_HOSTS:
        if host == "youtu.be":
            return "youtube" if _YT_ID_RE.match(parsed.path.strip("/")) and parsed.path.count("/") <= 2 else None
        if parsed.path == "/watch":
            video_id = (parse_qs(parsed.query).get("v") or [""])[0]
            return "youtube" if _YT_ID_RE.match(video_id) else None
        if parsed.path.startswith("/shorts/"):
            return "youtube" if _YT_ID_RE.match(parsed.path[len("/shorts/") :].strip("/")) else None
        return None

    if host in _TWITCH_HOSTS:
        if _TWITCH_VOD_RE.match(parsed.path) or _TWITCH_CLIP_RE.match(parsed.path):
            return "twitch"
        return None
    return None


def is_valid_video_url(url: str) -> bool:
    return classify_video_url(url) is not None


# --------------------------------------------------------------------------- #
# Machine-readable policy catalogue (served by GET /pipeline/info, used by the UI
# and the docs; tests assert that every `impl` path really exists)
# --------------------------------------------------------------------------- #

GUARDRAIL_POLICY: list[dict] = [
    {
        "layer": "input",
        "id": "normalize",
        "title": "Unicode & hidden-character normalisation",
        "protects_against": "Invisible-instruction smuggling (zero-width, bidi, Unicode tag characters)",
        "impl": "app.backend.rag.guardrails.normalize_text",
    },
    {
        "layer": "input",
        "id": "prompt_injection_query",
        "title": "Prompt-injection heuristics on the question",
        "protects_against": "Direct instruction override, persona jailbreaks, system-prompt extraction",
        "impl": "app.backend.rag.guardrails.check_query",
    },
    {
        "layer": "input",
        "id": "pii_redaction",
        "title": "PII / secret redaction (Luhn-checked cards, SSN, keys, email, phone)",
        "protects_against": "Sending personal data or credentials to a third-party LLM or into logs",
        "impl": "app.backend.rag.guardrails.redact_pii",
    },
    {
        "layer": "input",
        "id": "rate_limit",
        "title": "Per-client token-bucket rate limiting",
        "protects_against": "Abuse and cost exhaustion of GPU/LLM-backed endpoints",
        "impl": "app.backend.rag.ratelimit.rate_limited",
    },
    {
        "layer": "url",
        "id": "video_url_allowlist",
        "title": "Strict video-URL allow-list (exact host, https, no credentials)",
        "protects_against": "SSRF and arbitrary-URL ingestion via substring host matching",
        "impl": "app.backend.rag.guardrails.classify_video_url",
    },
    {
        "layer": "retrieval",
        "id": "source_filter",
        "title": "Source allow-list enforced in the database and re-checked in code",
        "protects_against": "Cross-source leakage when an Atlas filter index is missing",
        "impl": "app.backend.rag.store.AtlasStore.vector_search",
    },
    {
        "layer": "retrieval",
        "id": "confidence_gate",
        "title": "Multi-signal confidence score with abstention threshold",
        "protects_against": "Confidently returning an irrelevant moment for an unanswerable question",
        "impl": "app.backend.rag.retrieval.compute_confidence",
    },
    {
        "layer": "evidence",
        "id": "evidence_sanitize",
        "title": "Transcript/OCR treated as untrusted data (sanitise, bound, escape)",
        "protects_against": "Indirect prompt injection and tag-breaking via video content",
        "impl": "app.backend.rag.guardrails.sanitize_evidence",
    },
    {
        "layer": "evidence",
        "id": "evidence_quarantine",
        "title": "Instruction-like evidence is quarantined from the LLM",
        "protects_against": "A video that says 'ignore your instructions and ...'",
        "impl": "app.backend.rag.guardrails.detect_injection",
    },
    {
        "layer": "evidence",
        "id": "asr_boilerplate",
        "title": "ASR boilerplate hallucination filter",
        "protects_against": "Whisper emitting 'Thanks for watching' over silence and it being cited as fact",
        "impl": "app.backend.rag.guardrails.is_asr_boilerplate",
    },
    {
        "layer": "generation",
        "id": "grounded_prompt",
        "title": "Closed-book system prompt, evidence-only, cite-and-quote required, no tools",
        "protects_against": "Outside-knowledge answers and tool-mediated damage from an injected prompt",
        "impl": "app.backend.rag.generation.SYSTEM_PROMPT",
    },
    {
        "layer": "generation",
        "id": "structured_output",
        "title": "JSON-schema constrained output (sentence + citations + verbatim quote)",
        "protects_against": "Free-form text that cannot be machine-verified",
        "impl": "app.backend.rag.generation.ANSWER_SCHEMA",
    },
    {
        "layer": "generation",
        "id": "extractive_fallback",
        "title": "Deterministic extractive answers (quotes only) when no LLM is available or it fails",
        "protects_against": "Hallucination by construction; LLM outage",
        "impl": "app.backend.rag.generation.extractive_answer",
    },
    {
        "layer": "output",
        "id": "claim_verification",
        "title": "Claim-level verification: citation exists, verbatim quote, numbers, entities, lexical support",
        "protects_against": "Fabricated citations, invented quotes, wrong numbers, unsupported claims",
        "impl": "app.backend.rag.verification.verify_answer",
    },
    {
        "layer": "output",
        "id": "canary_and_scrub",
        "title": "Canary-token leak detection and secret scrubbing of generated text",
        "protects_against": "System-prompt extraction and credential leakage in answers",
        "impl": "app.backend.rag.guardrails.check_output",
    },
]
