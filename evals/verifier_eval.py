"""Measure the claim verifier on a hand-written challenge set: what does each check actually catch?

The question this answers is the one a hallucination guardrail has to answer honestly:

    Of the answer sentences that are NOT supported by the evidence, how many does each verifier
    reject (catch rate), and how many *supported* sentences does it wrongly throw away (false-reject rate)?

Three verifiers are compared on ``evals/data/entailment_challenge.jsonl``:

    lexical   the deterministic checks shipped by default (quote, word support, numbers, capitalised names)
    nli       a local NLI entailment model on the evidence windows
    combined  both must pass (what ``verify=nli`` runs)

Every unfaithful item is built so that it is *hard for word-overlap checks*: negations, antonyms,
swapped roles, reversed causes - plus a few easy ones (wrong digits, wrong names) so the table also shows
where the cheap check is already enough.

Protocol notes, because small evals are easy to over-read:

* The lexical verifier is given a valid verbatim quote (the evidence sentence with the most word overlap
  with the claim). That is what a competent generator provides, and it isolates the content checks.
* The NLI threshold is chosen on the ``dev`` half of every category and reported on the ``test`` half
  (alternating items), so the headline number is not tuned on the items it is scored on.
* 90 hand-written items from the system's author (52 unfaithful, 38 faithful): use the intervals, not the point estimates, and treat
  the result as a regression signal and a comparison between verifiers, not a claim about real-world rates.

    python -m evals.verifier_eval                                   # default model
    python -m evals.verifier_eval --model cross-encoder/nli-deberta-v3-xsmall MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary
    python -m evals.verifier_eval --output evals/baselines/verifier_nli.json --markdown evals/baselines/verifier_nli.md
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from app.backend.rag.entailment import DEFAULT_ENTAIL_THRESHOLD, DEFAULT_NLI_MODEL, LocalEntailment, NLIScore
from app.backend.rag.models import EvidenceItem, SentenceDraft
from app.backend.rag.text import split_sentences, tokenize
from app.backend.rag.verification import nli_premise, verify_answer

from .stats import auroc, format_rate, rate_with_ci

DEFAULT_DATASET = Path(__file__).parent / "data" / "entailment_challenge.jsonl"
LABELS = ("faithful", "unfaithful")


@dataclass(frozen=True)
class Item:
    item_id: str
    category: str
    label: str  # faithful | unfaithful
    evidence: str
    claim: str
    split: str  # dev | test (alternating within each category)
    note: str = ""
    title: str = ""  # optional video title: context for the claim, like in a real moment

    @property
    def faithful(self) -> bool:
        return self.label == "faithful"


def load_items(path: Path = DEFAULT_DATASET) -> list[Item]:
    items: list[Item] = []
    seen: set[str] = set()
    per_category: dict[str, int] = defaultdict(int)
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            item_id, category, label = str(row["id"]), str(row["category"]), str(row["label"])
            evidence, claim = str(row["evidence"]).strip(), str(row["claim"]).strip()
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid item on line {number}: {exc}") from exc
        if label not in LABELS:
            raise ValueError(f"Invalid item on line {number}: label must be one of {LABELS}")
        if item_id in seen:
            raise ValueError(f"Invalid item on line {number}: duplicate id {item_id!r}")
        if not evidence or not claim:
            raise ValueError(f"Invalid item on line {number}: evidence and claim must be non-empty")
        seen.add(item_id)
        split = "dev" if per_category[category] % 2 == 0 else "test"
        per_category[category] += 1
        items.append(Item(item_id, category, label, evidence, claim, split, str(row.get("note", "")), str(row.get("title", ""))))
    if not items:
        raise ValueError("dataset is empty")
    return items


# --------------------------------------------------------------------------- #
# The three verifiers
# --------------------------------------------------------------------------- #


def best_quote(evidence: str, claim: str) -> str:
    """The evidence sentence sharing the most content words with the claim (a competent generator's quote)."""
    claim_tokens = set(tokenize(claim))
    sentences = split_sentences(evidence) or [evidence]
    return max(sentences, key=lambda s: len(claim_tokens & set(tokenize(s))))


def _moment_and_draft(item: Item) -> tuple[EvidenceItem, SentenceDraft]:
    moment = EvidenceItem(
        id="M1", hit_id="M1", source="https://eval.invalid/x", title=item.title, time=0.0, start=0.0, end=10.0,
        transcript=item.evidence,
    )
    draft = SentenceDraft(text=item.claim, cites=["M1"], quote=best_quote(item.evidence, item.claim))
    return moment, draft


def lexical_accepts(item: Item) -> tuple[bool, list[str]]:
    """Run the shipped deterministic verifier on (evidence, claim) with a valid verbatim quote."""
    moment, draft = _moment_and_draft(item)
    verdict = verify_answer([draft], {"M1": moment}).verdicts[0]
    return verdict.supported, verdict.issues


class _Precomputed:
    """Replays NLI scores computed once, so a threshold sweep does not re-run the model."""

    name = "precomputed"

    def __init__(self, table: dict[tuple[str, str], NLIScore]):
        self.table = table

    def score(self, pairs):
        return [self.table[(evidence, claim)] for evidence, claim in pairs]


def shipped_accepts(item: Item, checker, threshold: float) -> bool:
    """What ``verify=nli`` does: the real verify_answer with the NLI check required."""
    moment, draft = _moment_and_draft(item)
    report = verify_answer([draft], {"M1": moment}, entailment=checker, require_entailment=True, entail_threshold=threshold)
    return report.verdicts[0].supported


def premise_of(item: Item) -> str:
    """Exactly what the service hands the entailment model for this moment."""
    return nli_premise(_moment_and_draft(item)[0])


def score_items(items: Sequence[Item], checker) -> tuple[list[NLIScore], float]:
    """NLI scores for every item and the mean milliseconds per claim."""
    checker.score([("Warm up.", "Warm up.")])  # model load and first-call overhead must not count as latency
    started = time.perf_counter()
    scores = checker.score([(premise_of(i), i.claim) for i in items])
    elapsed = (time.perf_counter() - started) * 1000
    return scores, round(elapsed / max(1, len(items)), 1)


# --------------------------------------------------------------------------- #
# Metrics (pure functions, unit-tested without any model)
# --------------------------------------------------------------------------- #


def decisions(items: Sequence[Item], lexical: Sequence[bool], nli_entail: Sequence[float], threshold: float, combined: Sequence[bool]) -> dict[str, list[bool]]:
    """Accept/reject for each verifier: True = the verifier lets the sentence through.

    ``combined`` is the output of the real ``verify_answer(..., entailment=...)`` at this threshold.
    """
    return {"lexical": list(lexical), "nli": [e >= threshold for e in nli_entail], "combined": list(combined)}


def catch_and_false_reject(items: Sequence[Item], accepted: Sequence[bool]) -> dict:
    """Catch rate (unfaithful rejected) and false-reject rate (faithful rejected), each with a Wilson interval."""
    unfaithful = [a for i, a in zip(items, accepted) if not i.faithful]
    faithful = [a for i, a in zip(items, accepted) if i.faithful]
    return {
        "catch_rate": rate_with_ci(sum(1 for a in unfaithful if not a), len(unfaithful)),
        "false_reject_rate": rate_with_ci(sum(1 for a in faithful if not a), len(faithful)),
    }


def per_category(items: Sequence[Item], accepted: Sequence[bool]) -> dict[str, dict]:
    """Per category: catch rate for unfaithful categories, acceptance rate for faithful ones."""
    out: dict[str, dict] = {}
    for category in dict.fromkeys(i.category for i in items):
        rows = [(i, a) for i, a in zip(items, accepted) if i.category == category]
        faithful = rows[0][0].faithful
        if faithful:
            out[category] = {"label": "faithful", "accepted": rate_with_ci(sum(1 for _, a in rows if a), len(rows))}
        else:
            out[category] = {"label": "unfaithful", "caught": rate_with_ci(sum(1 for _, a in rows if not a), len(rows))}
    return out


def youden_threshold(items: Sequence[Item], combined_at: Callable[[float], Sequence[bool]]) -> float:
    """Threshold maximising (catch rate - false-reject rate) of the combined verifier; ties go to the one nearest 0.5."""
    best, best_key = DEFAULT_ENTAIL_THRESHOLD, None
    for threshold in [round(0.05 * k, 2) for k in range(1, 20)]:
        stats = catch_and_false_reject(items, combined_at(threshold))
        j = stats["catch_rate"]["rate"] - stats["false_reject_rate"]["rate"]
        key = (round(j, 6), -abs(threshold - DEFAULT_ENTAIL_THRESHOLD))
        if best_key is None or key > best_key:
            best, best_key = threshold, key
    return best


def evaluate(items: Sequence[Item], checker, *, threshold: float = DEFAULT_ENTAIL_THRESHOLD) -> dict:
    """Full report for one NLI model (``checker`` needs ``.score(pairs)``)."""
    lexical_results = [lexical_accepts(i) for i in items]
    lexical = [ok for ok, _ in lexical_results]
    scores, ms_per_claim = score_items(items, checker)
    entail = [s.entailment for s in scores]
    labels = [i.faithful for i in items]
    replay = _Precomputed({(premise_of(i), i.claim): s for i, s in zip(items, scores)})

    def combined_at(t: float, idx: Optional[Sequence[int]] = None) -> list[bool]:
        chosen = range(len(items)) if idx is None else idx
        return [shipped_accepts(items[k], replay, t) for k in chosen]

    dev = [k for k, i in enumerate(items) if i.split == "dev"]
    test = [k for k, i in enumerate(items) if i.split == "test"]
    pick = lambda xs, idx: [xs[k] for k in idx]  # noqa: E731
    dev_items, test_items = pick(items, dev), pick(items, test)
    chosen = youden_threshold(dev_items, lambda t: combined_at(t, dev))

    def block(idx: Sequence[int], t: float) -> dict:
        sub_items = pick(items, idx)
        sub = decisions(sub_items, pick(lexical, idx), pick(entail, idx), t, combined_at(t, idx))
        return {name: catch_and_false_reject(sub_items, accepted) for name, accepted in sub.items()}

    at_default = decisions(items, lexical, entail, threshold, combined_at(threshold))
    sweep = []
    for t in [round(0.05 * k, 2) for k in range(1, 20)]:
        at_t = decisions(items, lexical, entail, t, combined_at(t))
        combined_stats = catch_and_false_reject(items, at_t["combined"])
        nli_stats = catch_and_false_reject(items, at_t["nli"])
        sweep.append(
            {
                "threshold": t,
                "combined_catch": combined_stats["catch_rate"]["rate"],
                "combined_false_reject": combined_stats["false_reject_rate"]["rate"],
                "nli_catch": nli_stats["catch_rate"]["rate"],
                "nli_false_reject": nli_stats["false_reject_rate"]["rate"],
            }
        )

    combined_default = at_default["combined"]
    misses = [
        {"id": i.item_id, "category": i.category, "claim": i.claim, "entailment": round(e, 3)}
        for i, e, ok in zip(items, entail, combined_default)
        if not i.faithful and ok
    ]
    wrongly_rejected = [
        {"id": i.item_id, "category": i.category, "claim": i.claim, "entailment": round(e, 3), "lexical_ok": lex}
        for i, e, lex, ok in zip(items, entail, lexical, combined_default)
        if i.faithful and not ok
    ]
    return {
        "model": getattr(checker, "model_name", getattr(checker, "name", "unknown")),
        "items": len(items),
        "threshold": threshold,
        "ms_per_claim": ms_per_claim,
        "overall": {name: catch_and_false_reject(items, accepted) for name, accepted in at_default.items()},
        "by_category": {name: per_category(items, accepted) for name, accepted in at_default.items()},
        "auroc": {
            "all": _round(auroc(entail, labels)),
            "dev": _round(auroc(pick(entail, dev), pick(labels, dev))),
            "test": _round(auroc(pick(entail, test), pick(labels, test))),
        },
        "calibration": {
            "chosen_on": f"dev split ({len(dev)} items)",
            "threshold": chosen,
            "dev_at_chosen": block(dev, chosen),
            "test_at_chosen": block(test, chosen),
            "test_at_default": block(test, threshold),
            "test_items": len(test_items),
        },
        "sweep": sweep,
        "combined_misses": misses,
        "combined_false_rejects": wrongly_rejected,
    }


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 4)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def render_markdown(report: dict, *, dataset: str) -> str:
    o = report["overall"]
    lines = [
        "# Claim-verifier evaluation",
        "",
        f"Dataset: `{dataset}` ({report['items']} hand-written evidence/claim pairs)  ",
        f"NLI model: `{report['model']}` · default threshold {report['threshold']} · ~{report['ms_per_claim']} ms per claim on this machine",
        "",
        "Catch rate = unsupported sentences rejected (higher is better). False-reject rate = supported "
        "sentences wrongly rejected (lower is better). 95% Wilson intervals in brackets.",
        "",
        "| Verifier | Catch rate ↑ | False-reject rate ↓ |",
        "|---|---|---|",
    ]
    names = {"lexical": "Lexical (default)", "nli": "NLI only", "combined": "Lexical + NLI (`verify=nli`)"}
    for key in ("lexical", "nli", "combined"):
        lines.append(f"| {names[key]} | {format_rate(o[key]['catch_rate'])} | {format_rate(o[key]['false_reject_rate'])} |")
    lines += ["", "## By category", "", "Unfaithful categories show the share **caught**; faithful categories show the share **accepted**.", ""]
    lines += ["| Category | Kind | Lexical | NLI | Lexical + NLI |", "|---|---|---:|---:|---:|"]
    for category, info in report["by_category"]["lexical"].items():
        key = "accepted" if info["label"] == "faithful" else "caught"
        cells = [format_rate(report["by_category"][v][category][key]) for v in ("lexical", "nli", "combined")]
        lines.append(f"| {category} | {info['label']} ({key}) | " + " | ".join(cells) + " |")
    a = report["auroc"]
    cal = report["calibration"]
    lines += [
        "",
        "## Does the NLI score separate the two classes?",
        "",
        f"AUROC of the entailment probability: **{a['all']}** (dev {a['dev']}, test {a['test']}). 0.5 = chance, 1.0 = perfect.",
        "",
        "## Threshold chosen on one half, scored on the other",
        "",
        f"Threshold maximising catch − false-reject on the {cal['chosen_on']}: **{cal['threshold']}**.",
        "",
        "| Split | Threshold | Catch rate ↑ | False-reject rate ↓ |",
        "|---|---:|---|---|",
    ]
    for label, key, t in (("dev", "dev_at_chosen", cal["threshold"]), ("test", "test_at_chosen", cal["threshold"]), ("test", "test_at_default", report["threshold"])):
        c = cal[key]["combined"]
        lines.append(f"| {label} | {t} | {format_rate(c['catch_rate'])} | {format_rate(c['false_reject_rate'])} |")
    lines += ["", "<details><summary>Threshold sweep (all items, combined verifier)</summary>", "", "| Threshold | Catch | False-reject |", "|---:|---:|---:|"]
    for row in report["sweep"]:
        lines.append(f"| {row['threshold']} | {row['combined_catch']} | {row['combined_false_reject']} |")
    lines += ["", "</details>", ""]
    if report["combined_misses"]:
        lines += ["## Unsupported sentences that still got through (at the default threshold)", "", "| Item | Category | Claim | P(entailed) |", "|---|---|---|---:|"]
        for m in report["combined_misses"]:
            lines.append(f"| {m['id']} | {m['category']} | {m['claim']} | {m['entailment']} |")
        lines.append("")
    if report["combined_false_rejects"]:
        lines += ["## Supported sentences that were wrongly rejected", "", "| Item | Category | Claim | P(entailed) | Lexical ok |", "|---|---|---|---:|---|"]
        for m in report["combined_false_rejects"]:
            lines.append(f"| {m['id']} | {m['category']} | {m['claim']} | {m['entailment']} | {m['lexical_ok']} |")
        lines.append("")
    lines.append("> Small, hand-written, same-author dataset: read the intervals, not the point estimates.")
    return "\n".join(lines) + "\n"


def display_path(path: Path) -> str:
    """Repo-relative when possible, so committed reports never embed an absolute local path."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path.name


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the Kairos claim verifier (lexical vs NLI entailment)")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--model", nargs="+", default=[DEFAULT_NLI_MODEL], help="one or more NLI model ids to compare")
    p.add_argument("--threshold", type=float, default=DEFAULT_ENTAIL_THRESHOLD)
    p.add_argument("--output", type=Path, help="write the JSON report (with several models: a list)")
    p.add_argument("--markdown", type=Path, help="write the Markdown report (with several models: <stem>-<n>.md)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None, *, make_checker: Callable[[str], object] = LocalEntailment) -> int:
    args = parse_args(argv)
    items = load_items(args.dataset)
    reports = []
    for n, model in enumerate(args.model):
        report = evaluate(items, make_checker(model), threshold=args.threshold)
        reports.append(report)
        text = render_markdown(report, dataset=display_path(args.dataset))
        print(text)
        if args.markdown:
            target = args.markdown if len(args.model) == 1 else args.markdown.with_name(f"{args.markdown.stem}-{n + 1}{args.markdown.suffix}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = reports[0] if len(reports) == 1 else reports
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
