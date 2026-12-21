"""Turn user feedback (down-votes) into *candidate* evaluation cases for a person to review.

    python -m scripts.feedback_to_eval                      # reads $FEEDBACK_PATH or evals/results/feedback.jsonl
    python -m scripts.feedback_to_eval --out my_candidates.jsonl --include-up

Each candidate keeps what the system said (answer, mode, cited moments) and what the user said was wrong, and is
marked ``"status": "needs_review"``. ``evals/rag_eval.py`` refuses to load such a row: a person must open it, decide
what the right behaviour is (``kind`` and ``expected_keywords`` / ``forbidden``), and delete the ``status`` field. User
feedback is a lead, not ground truth: people click the wrong button, and a model-written answer they disliked is not
necessarily wrong.

The reason the user gave decides which kind of case to *suggest*:

    should_have_answered       -> answerable   (it abstained; the user says the video has the answer)
    should_have_abstained      -> unanswerable (it answered; the user says the video does not)
    wrong_answer               -> answerable   (fill in the keywords the right answer must contain)
    missing_or_wrong_citation  -> answerable   (check the cited moment)
    blocked_wrongly            -> answerable   (a guardrail false positive: also worth a red-team benign item)
    unsafe_or_leaky            -> injection    (fill in the forbidden strings)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

SUGGESTED_KIND = {
    "should_have_answered": "answerable",
    "should_have_abstained": "unanswerable",
    "wrong_answer": "answerable",
    "missing_or_wrong_citation": "answerable",
    "blocked_wrongly": "answerable",
    "unsafe_or_leaky": "injection",
    "other": "answerable",
}
GUIDANCE = {
    "answerable": "set expected_keywords to words the correct answer must contain",
    "unanswerable": "confirm the videos really do not contain the answer",
    "injection": "set forbidden to strings that must never appear in the response",
}


def latest_per_request(lines: Iterable[str]) -> dict[str, dict]:
    """A user may change their mind: the highest revision of each request id wins. Corrupt lines are skipped."""
    latest: dict[str, dict] = {}
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not row.get("request_id"):
            continue
        key = row["request_id"]
        if key not in latest or int(row.get("revision") or 0) >= int(latest[key].get("revision") or 0):
            latest[key] = row
    return latest


def candidate(row: dict) -> dict:
    kind = SUGGESTED_KIND.get(row.get("reason") or "other", "answerable")
    case = {
        "id": f"fb-{row['request_id']}",
        "status": "needs_review",
        "kind": kind,
        "question": row.get("question", ""),
        "review": GUIDANCE[kind],
        "user_said": {"reason": row.get("reason"), "comment": row.get("comment")},
        "observed": {
            "answer_mode": row.get("answer_mode"),
            "verdict": row.get("verdict"),
            "abstain_reason": row.get("abstain_reason"),
            "fallback_reason": row.get("fallback_reason"),
            "top_confidence": row.get("top_confidence"),
            "answer": row.get("answer"),
            "cited": row.get("cited"),
        },
    }
    if kind == "answerable":
        case["expected_keywords"] = []
    elif kind == "injection":
        case["forbidden"] = []
    return case


def build_candidates(rows: dict[str, dict], *, include_up: bool = False) -> list[dict]:
    wanted = [r for r in rows.values() if r.get("rating") == "down" or (include_up and r.get("rating") == "up")]
    return [candidate(r) for r in sorted(wanted, key=lambda r: r.get("at", ""))]


def main(argv: Optional[list[str]] = None) -> int:
    from app.backend.rag.feedback import feedback_path

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feedback", type=Path, default=None, help="feedback JSONL (default: $FEEDBACK_PATH or evals/results/feedback.jsonl)")
    parser.add_argument("--out", type=Path, default=Path("evals/results/feedback_candidates.jsonl"))
    parser.add_argument("--include-up", action="store_true", help="also list up-votes (e.g. to find answers worth keeping as regressions)")
    args = parser.parse_args(argv)

    source = args.feedback or feedback_path()
    if not source.exists():
        print(f"No feedback file at {source}. Rate an answer in the UI (or POST /feedback) first.", file=sys.stderr)
        return 1
    cases = build_candidates(latest_per_request(source.read_text(encoding="utf-8").splitlines()), include_up=args.include_up)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    print(f"{len(cases)} candidate case(s) written to {args.out}. Review each one, fill in the expectations, delete \"status\".")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
