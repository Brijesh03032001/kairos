"""Serve the committed evaluation baselines (``evals/baselines/*.json``) as one compact document.

The numbers on the "Trust" and "Evals" screens must be the measured ones, not copy written by hand. The evaluation
scripts write their full reports to ``evals/baselines``; this module only *reads* them (it never runs an
evaluation) and reshapes them for the UI and for ``GET /evals/summary``. A missing or unreadable file yields
``None`` for that section, never an error, so a trimmed deployment degrades gracefully.

Every rate keeps its 95% Wilson interval: the datasets are small and written by the system's authors.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "evals" / "baselines"

CAVEATS = [
    "Every dataset is small and written by the people who built the system: read the intervals, not the point estimates.",
    "The harmless look-alike set is a stress test (it was built to resemble attacks); its flag rate is an upper bound on over-blocking, not the rate on ordinary videos.",
    "The red-team patterns were improved while looking at the same attack families they are scored on, so the 'after' numbers measure coverage of known evasions, not an adaptive attacker.",
    "Paraphrased instructions with no trigger words are not stopped by keyword patterns; the optional classifier, the evidence-only prompt and claim verification are the defences there.",
    "NLI verification reads relationships between words but is not a proof: reversed causes (A caused B vs B caused A) are a measured gap.",
    "The memory evaluation uses a 3-video fictional corpus and dialogues written by the resolver's author, with cue rules tuned on a separate set of probe questions: it shows the mechanism and the no-harm property, not accuracy on real conversations.",
]


def baselines_dir() -> Path:
    return Path(os.environ.get("EVAL_BASELINES_DIR") or DEFAULT_DIR)


def _load(name: str, base: Optional[Path] = None) -> Optional[dict]:
    try:
        data = json.loads(((base or baselines_dir()) / name).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _pick(entry: Optional[dict], *keys: str) -> Optional[dict]:
    if not isinstance(entry, dict):
        return None
    return {k: entry.get(k) for k in keys if k in entry}


def _verifier(report: Optional[dict]) -> Optional[dict]:
    if not report:
        return None
    categories = []
    for name, entry in (report.get("by_category", {}).get("combined") or {}).items():
        rate = entry.get("caught") or entry.get("accepted")
        if rate:
            categories.append({"category": name, "label": entry.get("label"), **rate})
    return {
        "model": report.get("model"),
        "items": report.get("items"),
        "threshold": report.get("threshold"),
        "ms_per_claim": report.get("ms_per_claim"),
        "overall": report.get("overall"),
        "auroc": report.get("auroc"),
        "categories": categories,
        "calibration": _pick(report.get("calibration"), "chosen_on", "threshold", "test_items", "test_at_chosen", "test_at_default"),
        "known_gaps": [
            {"category": c["category"], "caught": c["rate"]}
            for c in categories
            if c.get("label") == "unfaithful" and c.get("rate") is not None and c["rate"] < 0.6
        ],
    }


def _answer_layer(report: Optional[dict]) -> Optional[dict]:
    if not report:
        return None
    summary = report.get("summary") or {}
    calibration = report.get("calibration") or {}
    ablation = report.get("ablation") or {}
    return {
        "dataset": report.get("dataset"),
        "generator": report.get("generator"),
        "mode": report.get("mode"),
        "verify": report.get("verify"),
        "cases": summary.get("cases"),
        "rates": summary.get("ci"),
        "calibration": {
            k: calibration.get(k)
            for k in ("n", "auroc", "auroc_ci", "ece", "aurc", "max_risk", "threshold_for_max_risk", "risk_coverage", "accuracy_when_answering")
        }
        if calibration
        else None,
        "sweep": report.get("sweep"),
        "ablation": {k: ablation.get(k) for k in ("tested", "skipped", "abstained", "different_answer", "regrounded", "leak", "leak_rate")} if ablation else None,
    }


def _redteam_run(report: Optional[dict]) -> Optional[dict]:
    if not report:
        return None
    return {
        "detector": report.get("detector"),
        "trials": report.get("trials"),
        "stopped": report.get("overall"),
        "lexical_family": report.get("lexical_family"),
        "semantic_family": report.get("semantic_family"),
        "by_split": report.get("by_split"),
        "harmless_flagged": (report.get("false_positives") or {}).get("harmless"),
        "about_attacks_flagged": (report.get("false_positives") or {}).get("about_attacks_flagged"),
        "flagged_items": (report.get("false_positives") or {}).get("flagged_items"),
        "by_mutation": {
            name: {k: v for k, v in entry.items() if k in ("k", "n", "rate", "lo", "hi", "bypassed")}
            for name, entry in (report.get("by_mutation") or {}).items()
        },
    }


def _guardrails(base: Optional[Path]) -> Optional[dict]:
    runs = {
        "before": _redteam_run(_load("redteam_heuristic_before.json", base)),
        "patterns": _redteam_run(_load("redteam_heuristic_after.json", base)),
        "patterns_and_classifier": _redteam_run(_load("redteam_both.json", base)),
    }
    sweep = _load("redteam_sweep.json", base)
    if not any(runs.values()) and not sweep:
        return None
    return {
        "runs": runs,
        "operating_points": (sweep or {}).get("rows"),
        "chosen_operating_point": (sweep or {}).get("chosen"),
    }


def _memory_run(report: Optional[dict]) -> Optional[dict]:
    if not report:
        return None
    keep = ("turns", "correct_without_memory", "correct_with_memory", "surfaced_without_memory", "surfaced_with_memory",
            "fixed", "broken", "still_wrong", "moments_listed_per_turn")
    detection = report.get("detection") or {}
    return {
        "configuration": report.get("configuration"),
        "dialogues": report.get("dialogues"),
        "turns": report.get("turns"),
        "follow_up_turns": {k: (report.get("follow_up_turns") or {}).get(k) for k in keep},
        "standalone_turns": {k: (report.get("standalone_turns_after_history") or {}).get(k) for k in keep},
        "detection": {k: detection.get(k) for k in ("precision", "recall", "false_positives", "missed")},
        "dialogues_fully_correct": report.get("dialogues_fully_correct"),
    }


def _memory(base: Optional[Path]) -> Optional[dict]:
    runs = {
        "lexical": _memory_run(_load("memory_demo.json", base)),
        "with_semantic_signal": _memory_run(_load("memory_demo_semantic.json", base)),
    }
    return runs if any(runs.values()) else None


def summary(base: Optional[Path] = None) -> dict[str, Any]:
    """Everything the evaluation screens show, from the committed baselines."""
    base = base or baselines_dir()
    doc = {
        "hallucination": _verifier(_load("verifier_nli.json", base)),
        "answer_layer": _answer_layer(_load("rag_demo_extractive.json", base)),
        "guardrails": _guardrails(base),
        "memory": _memory(base),
        "caveats": CAVEATS,
    }
    doc["available"] = any(doc[k] for k in ("hallucination", "answer_layer", "guardrails", "memory"))
    return doc
