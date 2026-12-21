"""Thumbs up/down on answers, turned into a review queue for the evaluation set.

An evaluation set written by the system's authors measures the cases the authors thought of. Users find the
others. This module closes that loop without letting it become a hole:

* Feedback can only refer to an answer this server actually served (a bounded in-memory log keyed by the server's
  own request id), so a client cannot attach a rating or a question to something that was never answered.
* The record is built from the *server's* copy of the answer, never from client-supplied question text.
* Free text is normalised, PII-redacted and length-capped. Nothing identifying is stored: no IP address, no headers,
  no session id.
* Records are appended to a local JSONL file (``FEEDBACK_PATH``, default ``evals/results/feedback.jsonl``,
  git-ignored). ``python -m scripts.feedback_to_eval`` turns down-votes into *candidate* evaluation cases that are
  marked ``needs_review``; the evaluator refuses to load them until a person has labelled them. Unreviewed user
  feedback is a lead, not ground truth.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .guardrails import normalize_text, redact_pii

logger = logging.getLogger("kairos.feedback")

REASONS = (
    "wrong_answer",
    "missing_or_wrong_citation",
    "should_have_answered",
    "should_have_abstained",
    "blocked_wrongly",
    "unsafe_or_leaky",
    "other",
)
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "evals" / "results" / "feedback.jsonl"
MAX_COMMENT_CHARS = 300
MAX_ANSWER_CHARS = 1200


class UnknownRequest(KeyError):
    """The request id is not one this server answered (or it has aged out)."""


class FeedbackUnavailable(RuntimeError):
    """The record could not be stored."""


def feedback_enabled() -> bool:
    return os.environ.get("FEEDBACK_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def feedback_path() -> Path:
    return Path(os.environ.get("FEEDBACK_PATH") or DEFAULT_PATH)


class AnswerLog:
    """The last N answers (compact, redacted) so feedback can point at them. In process; bounded; expires."""

    def __init__(self, max_entries: int = 500, ttl_seconds: int = 24 * 3600, clock=time.monotonic):
        self.max_entries, self.ttl, self.clock = max_entries, ttl_seconds, clock
        self._items: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
        self._lock = threading.Lock()

    def remember(self, response: dict) -> None:
        request_id = response.get("request_id")
        if not request_id:
            return
        retrieval, grounding = response.get("retrieval") or {}, response.get("grounding") or {}
        record = {
            "request_id": request_id,
            "question": str(response.get("question") or "")[:500],  # already redacted by the input guardrail
            "answer": str(response.get("answer") or "")[:MAX_ANSWER_CHARS],
            "answer_mode": response.get("answer_mode"),
            "verdict": grounding.get("verdict"),
            "abstain_reason": retrieval.get("abstain_reason"),
            "fallback_reason": response.get("fallback_reason"),
            "top_confidence": retrieval.get("top_usable_confidence", retrieval.get("top_confidence")),
            "verification": grounding.get("requested_verification"),
            "cited": [
                {"source_url": c.get("source_url"), "moment_id": c.get("moment_id"), "t": c.get("timestamp_seconds")}
                for c in (response.get("citations") or [])
                if c.get("used")
            ],
        }
        with self._lock:
            now = self.clock()
            self._items[request_id] = (now, record)
            self._items.move_to_end(request_id)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
            while self._items and now - next(iter(self._items.values()))[0] > self.ttl:
                self._items.popitem(last=False)

    def get(self, request_id: str) -> Optional[dict]:
        with self._lock:
            entry = self._items.get(request_id)
            if entry is None or self.clock() - entry[0] > self.ttl:
                return None
            return dict(entry[1])


class FeedbackLog:
    def __init__(self, answers: AnswerLog, path: Optional[Path] = None):
        self.answers = answers
        self.path = Path(path) if path else feedback_path()
        self._lock = threading.Lock()
        self._revisions: dict[str, int] = {}

    def submit(self, request_id: str, rating: str, reason: Optional[str] = None, comment: Optional[str] = None) -> dict:
        record = self.answers.get(request_id)
        if record is None:
            raise UnknownRequest(request_id)
        clean_comment = None
        if comment:
            cleaned, _ = normalize_text(comment)
            clean_comment, _counts = redact_pii(cleaned[:MAX_COMMENT_CHARS])
        entry: dict[str, Any] = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rating": rating,
            "reason": reason if rating == "down" else None,
            "comment": clean_comment or None,
            **record,
        }
        with self._lock:
            entry["revision"] = self._revisions.get(request_id, 0) + 1
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            except OSError as exc:
                logger.warning("feedback not stored: %s", type(exc).__name__)
                raise FeedbackUnavailable("feedback storage unavailable") from exc
            self._revisions[request_id] = entry["revision"]
        return {"recorded": True, "revision": entry["revision"]}
