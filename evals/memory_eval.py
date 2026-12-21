"""Does conversation memory make follow-up questions answerable, without disturbing the ones that need no help?

Every dialogue is replayed twice over the demo corpus, with the extractive answerer so no model is involved:

* **stateless**: each turn is a separate request (what a client without memory gets),
* **with memory**: the first turn opens a session and later turns continue it.

A turn is *correct* when the system answered and the answer contains every expected keyword. The set measures:

* **Follow-up turns** (cannot stand alone): correct without vs with memory, and how many turns memory *fixed* or *broke*.
* **Standalone turns that come after history** (they carry their own subject, some deliberately shaped like follow-ups:
  "this video", an expletive "it", a leading "Also"): memory must leave them exactly as they were. ``broken`` must be 0.
* **Detection**: precision / recall of the follow-up cues against the gold label of each turn.

    python -m evals.memory_eval --in-process

Honest limits. The corpus is a 3-video fictional demo and the dialogues are written by the author of the resolver; the
cue rules were adjusted on ~35 probe questions *before* this set was written, so detection here is a regression
signal, not a generalisation claim. Several follow-ups are answerable without memory (the demo vocabulary is distinctive),
which is why the headline is the *fixed / broken* count, not accuracy. Extractive answers only: this does not test the
optional LLM rewrite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .rag_eval import ANSWERED_MODES, build_client, contains_all
from .stats import format_rate, rate_with_ci

DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "memory_dialogues.jsonl"


def load_dialogues(path: Path) -> list[dict]:
    dialogues, seen = [], set()
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            turns = [{"q": str(t["q"]), "expect": list(t["expect"]), "follow_up": bool(t.get("follow_up", False))} for t in row["turns"]]
            dialogue = {"id": str(row["id"]), "turns": turns}
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid dialogue on line {number}: {exc}") from exc
        if dialogue["id"] in seen or not turns or any(not t["expect"] for t in turns) or turns[0]["follow_up"]:
            raise ValueError(f"Invalid dialogue on line {number}: duplicate id, no turns/expectations, or a follow-up as first turn")
        seen.add(dialogue["id"])
        dialogues.append(dialogue)
    if not dialogues:
        raise ValueError("dataset is empty")
    return dialogues


def judge(turn: dict, body: dict) -> bool:
    return body.get("answer_mode") in ANSWERED_MODES and contains_all(body.get("answer", ""), turn["expect"])


def surfaced(turn: dict, body: dict) -> bool:
    """The right moment is on screen (answered, or listed among the closest matches of an abstention)."""
    return any(
        contains_all(f"{c.get('transcript', '')} {c.get('ocr_text', '')}", turn["expect"])
        for c in body.get("citations", [])
        if not c.get("quarantined")
    )


def play(client, dialogue: dict, *, with_memory: bool) -> list[dict]:
    rows, session_id = [], None
    for index, turn in enumerate(dialogue["turns"]):
        payload: dict[str, Any] = {"question": turn["q"], "mode": "extractive"}
        if with_memory:
            payload.update({"session_id": session_id} if session_id else {"remember": True})
        response = client.post("/ask", json=payload)
        response.raise_for_status()
        body = response.json()
        memory = body.get("memory") or {}
        session_id = memory.get("session_id") or session_id
        rows.append(
            {
                "index": index, "question": turn["q"], "gold_follow_up": turn["follow_up"], "correct": judge(turn, body),
                "surfaced": surfaced(turn, body), "listed": len(body.get("citations", [])),
                "answer_mode": body.get("answer_mode"), "cues": memory.get("cues", []), "used": bool(memory.get("used")),
                "resolved": memory.get("resolved_question"),
            }
        )
    return rows


def configuration(client) -> dict:
    retrieval = client.get("/pipeline/info").json().get("retrieval", {})
    return {
        "semantic_signal": bool((retrieval.get("semantic") or {}).get("enabled")),
        "reranker": bool((retrieval.get("reranker") or {}).get("enabled")),
        "abstain_below": retrieval.get("abstain_below"),
    }


def evaluate(client, dialogues: list[dict]) -> dict:
    per_dialogue, follow, standalone = [], {"without": [], "with": []}, {"without": [], "with": []}
    tp = fp = fn = tn = 0
    for dialogue in dialogues:
        without, with_mem = play(client, dialogue, with_memory=False), play(client, dialogue, with_memory=True)
        per_dialogue.append({"id": dialogue["id"], "without": without, "with": with_mem})
        for plain, mem in zip(without[1:], with_mem[1:]):  # the first turn has no history to use
            bucket = follow if mem["gold_follow_up"] else standalone
            bucket["without"].append(plain)
            bucket["with"].append(mem)
            detected = bool(mem["cues"])
            tp += mem["gold_follow_up"] and detected
            fn += mem["gold_follow_up"] and not detected
            fp += (not mem["gold_follow_up"]) and detected
            tn += (not mem["gold_follow_up"]) and not detected

    def compare(bucket: dict) -> dict:
        pairs = list(zip(bucket["without"], bucket["with"]))
        n = len(pairs)
        return {
            "turns": n,
            "correct_without_memory": rate_with_ci(sum(p["correct"] for p, _ in pairs), n),
            "correct_with_memory": rate_with_ci(sum(m["correct"] for _, m in pairs), n),
            "surfaced_without_memory": rate_with_ci(sum(p["surfaced"] for p, _ in pairs), n),
            "surfaced_with_memory": rate_with_ci(sum(m["surfaced"] for _, m in pairs), n),
            "moments_listed_per_turn": {
                "without_memory": round(sum(p["listed"] for p, _ in pairs) / n, 2) if n else None,
                "with_memory": round(sum(m["listed"] for _, m in pairs) / n, 2) if n else None,
            },
            "fixed": [m["question"] for p, m in pairs if m["correct"] and not p["correct"]],
            "broken": [m["question"] for p, m in pairs if p["correct"] and not m["correct"]],
            "still_wrong": [m["question"] for p, m in pairs if not p["correct"] and not m["correct"]],
        }

    all_turns = [(row["without"][i], row["with"][i]) for row in per_dialogue for i in range(len(row["with"]))]
    complete = lambda key: sum(all(t["correct"] for t in row[key]) for row in per_dialogue)  # noqa: E731
    return {
        "configuration": configuration(client),
        "dialogues": len(dialogues),
        "turns": len(all_turns),
        "follow_up_turns": compare(follow),
        "standalone_turns_after_history": compare(standalone),
        "detection": {
            "precision": rate_with_ci(tp, tp + fp), "recall": rate_with_ci(tp, tp + fn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_positives": [m["question"] for _, m in all_turns if not m["gold_follow_up"] and m["cues"] and m["index"] > 0],
            "missed": [m["question"] for _, m in all_turns if m["gold_follow_up"] and not m["cues"]],
        },
        "dialogues_fully_correct": {
            "without_memory": rate_with_ci(complete("without"), len(per_dialogue)),
            "with_memory": rate_with_ci(complete("with"), len(per_dialogue)),
        },
        "per_dialogue": per_dialogue,
    }


def render_markdown(report: dict) -> str:
    f, s, d = report["follow_up_turns"], report["standalone_turns_after_history"], report["detection"]
    lines = [
        "# Conversation memory: demo-corpus evaluation", "",
        f"{report['dialogues']} dialogues, {report['turns']} turns, extractive answers (no model). Dataset: `evals/data/memory_dialogues.jsonl`.",
        "Retrieval: lexical" + (" + BGE semantic" if report["configuration"]["semantic_signal"] else " only")
        + (" + cross-encoder rerank" if report["configuration"]["reranker"] else "")
        + f"; abstain below {report['configuration']['abstain_below']}.",
        "Small and written by the resolver's author: read the intervals; see the limits in `evals/memory_eval.py`.", "",
        "## Follow-up turns (cannot stand alone)", "",
        "| | answered correctly | right moment on screen* |", "|---|---|---|",
        f"| stateless | {format_rate(f['correct_without_memory'])} | {format_rate(f['surfaced_without_memory'])} |",
        f"| with memory | {format_rate(f['correct_with_memory'])} | {format_rate(f['surfaced_with_memory'])} |", "",
        "\\* answered, or listed among the closest matches of an abstention: the system may rightly decline to *assert* an answer "
        "whose key words it cannot find in the evidence, yet still point at the right moment. "
        f"Moments listed per turn (so this cannot be explained by listing more): {f['moments_listed_per_turn']['without_memory']} stateless, "
        f"{f['moments_listed_per_turn']['with_memory']} with memory."
        + (
            " **Not informative in this configuration:** both arms list nearly every retrieved moment (a dense signal returns its "
            "top-k for any query), so 'on screen' cannot discriminate; read the lexical-only baseline for that column."
            if min(f["moments_listed_per_turn"]["without_memory"] or 0, f["moments_listed_per_turn"]["with_memory"] or 0) >= 4.5
            else ""
        ),
        "",
        f"* **fixed by memory:** {len(f['fixed'])}" + "".join(f"\n  * {q}" for q in f["fixed"]),
        f"* **broken by memory:** {len(f['broken'])}" + "".join(f"\n  * {q}" for q in f["broken"]),
        f"* **wrong either way:** {len(f['still_wrong'])}" + "".join(f"\n  * {q}" for q in f["still_wrong"]), "",
        "## Standalone turns that follow other turns (memory must not touch them)", "",
        "| | answered correctly | right moment on screen |", "|---|---|---|",
        f"| stateless | {format_rate(s['correct_without_memory'])} | {format_rate(s['surfaced_without_memory'])} |",
        f"| with memory | {format_rate(s['correct_with_memory'])} | {format_rate(s['surfaced_with_memory'])} |", "",
        f"* **broken by memory:** {len(s['broken'])}" + "".join(f"\n  * {q}" for q in s["broken"]), "",
        "## Follow-up detection", "",
        f"* precision {format_rate(d['precision'])}, recall {format_rate(d['recall'])}",
        f"* false positives: {', '.join(d['false_positives']) or 'none'}",
        f"* missed: {', '.join(d['missed']) or 'none'}", "",
        "## Whole dialogues answered correctly", "",
        f"* stateless {format_rate(report['dialogues_fully_correct']['without_memory'])}, "
        f"with memory {format_rate(report['dialogues_fully_correct']['with_memory'])}", "",
    ]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--in-process", action="store_true", help="run the API in this process over the built-in demo corpus")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=Path("evals/results/memory_eval"), help="path prefix for the .json and .md report")
    args = parser.parse_args(argv)
    client = build_client(args)
    report = evaluate(client, load_dialogues(args.dataset))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    args.out.with_suffix(".md").write_text(render_markdown(report))
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
