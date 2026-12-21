"""The verifier eval harness: dataset integrity and metric plumbing (a scripted checker replaces the model)."""

import json
from collections import Counter

import pytest

from app.backend.rag.entailment import NLIScore
from evals import verifier_eval as ve


@pytest.fixture(scope="module")
def items():
    return ve.load_items()


class OracleNLI:
    """Perfect NLI: entails exactly the faithful claims. Isolates the harness from any model."""

    name = "oracle"
    model_name = "oracle"

    def __init__(self, items):
        self.faithful = {(ve.premise_of(i), i.claim): i.faithful for i in items}

    def score(self, pairs):
        verdicts = [self.faithful.get(p, True) for p in pairs]  # unknown pairs (the warm-up call) are harmless
        return [NLIScore(0.99 if ok else 0.01, 0.0 if ok else 0.9, "window") for ok in verdicts]


# ----- the dataset ----------------------------------------------------------------------------------


def test_dataset_is_balanced_enough_to_mean_something(items):
    labels = Counter(i.label for i in items)
    assert len(items) >= 90 and labels["faithful"] >= 35 and labels["unfaithful"] >= 50
    by_category = Counter(i.category for i in items)
    assert all(n >= 5 for n in by_category.values()), by_category


def test_every_unfaithful_category_the_docs_promise_is_present(items):
    categories = {i.category for i in items}
    assert {"negation", "antonym", "role_swap", "wrong_number", "wrong_entity", "temporal_flip",
            "causal_reversal", "overgeneralization", "unsupported_addition", "title_context", "title_unsupported"} <= categories


def test_ids_are_unique_and_pairs_are_not_degenerate(items):
    assert len({i.item_id for i in items}) == len(items)
    assert all(i.evidence and i.claim and i.evidence != "" for i in items)
    assert not any(i.label == "unfaithful" and i.evidence == i.claim for i in items)


def test_dev_and_test_halves_alternate_within_every_category(items):
    for category in {i.category for i in items}:
        splits = [i.split for i in items if i.category == category]
        assert splits[0] == "dev" and abs(splits.count("dev") - splits.count("test")) <= 1


def test_loader_rejects_bad_rows(tmp_path):
    def write(*rows):
        path = tmp_path / "bad.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return path

    good = {"id": "a", "category": "c", "label": "faithful", "evidence": "e", "claim": "c"}
    with pytest.raises(ValueError, match="label"):
        ve.load_items(write({**good, "label": "maybe"}))
    with pytest.raises(ValueError, match="duplicate"):
        ve.load_items(write(good, good))
    with pytest.raises(ValueError, match="non-empty"):
        ve.load_items(write({**good, "claim": " "}))
    with pytest.raises(ValueError, match="Invalid item"):
        ve.load_items(write({"id": "x"}))
    with pytest.raises(ValueError, match="empty"):
        ve.load_items(write())


# ----- the lexical verifier on the interesting cases -------------------------------------------------


def find(items, item_id):
    return next(i for i in items if i.item_id == item_id)


def test_best_quote_picks_the_most_overlapping_sentence():
    evidence = "The weather was mild. The landing site is Jezero Basin. Crowds cheered."
    assert ve.best_quote(evidence, "Where is the landing site? Jezero Basin.") == "The landing site is Jezero Basin."


def test_lexical_verifier_is_blind_to_a_negation_but_catches_a_wrong_digit(items):
    assert ve.lexical_accepts(find(items, "negation-01"))[0] is True  # the weakness NLI exists to cover
    ok, issues = ve.lexical_accepts(find(items, "wrong_number-01"))
    assert not ok and "numeric_mismatch" in issues


def test_spelled_out_numbers_are_neither_false_rejected_nor_missed(items):
    assert ve.lexical_accepts(find(items, "number_format-01"))[0]  # 'three hundred and thirty' == 330
    assert not ve.lexical_accepts(find(items, "wrong_number-04"))[0]  # six != eight


# ----- metrics --------------------------------------------------------------------------------------


def test_catch_and_false_reject_rates():
    rows = [
        ve.Item("1", "x", "unfaithful", "e", "c", "dev"), ve.Item("2", "x", "unfaithful", "e", "c", "test"),
        ve.Item("3", "y", "faithful", "e", "c", "dev"), ve.Item("4", "y", "faithful", "e", "c", "test"),
    ]
    out = ve.catch_and_false_reject(rows, [False, True, True, False])
    assert out["catch_rate"]["k"] == 1 and out["catch_rate"]["n"] == 2
    assert out["false_reject_rate"]["k"] == 1 and out["false_reject_rate"]["n"] == 2


def test_evaluate_with_a_perfect_nli_leaves_only_the_lexical_false_rejects(items):
    report = ve.evaluate(items, OracleNLI(items))
    assert report["overall"]["nli"]["catch_rate"]["rate"] == 1.0
    assert report["overall"]["nli"]["false_reject_rate"]["rate"] == 0.0
    assert report["overall"]["combined"]["catch_rate"]["rate"] == 1.0
    assert report["overall"]["lexical"]["catch_rate"]["rate"] < 0.5  # the premise of the whole eval
    assert report["auroc"]["all"] == 1.0
    assert report["combined_misses"] == []
    assert {"dev_at_chosen", "test_at_chosen", "test_at_default"} <= set(report["calibration"])
    assert len(report["sweep"]) == 19


def test_evaluate_with_a_useless_nli_has_chance_level_auroc(items):
    class Constant:
        name = "constant"

        def score(self, pairs):
            return [NLIScore(0.5, 0.0, "") for _ in pairs]

    report = ve.evaluate(items, Constant())
    assert report["auroc"]["all"] == 0.5


def test_markdown_report_has_every_section_and_no_absolute_paths(items):
    report = ve.evaluate(items, OracleNLI(items))
    text = ve.render_markdown(report, dataset="evals/data/entailment_challenge.jsonl")
    for heading in ("# Claim-verifier evaluation", "## By category", "## Does the NLI score separate", "## Threshold chosen on one half"):
        assert heading in text
    assert "negation" in text and "/Users/" not in text


def test_display_path_is_repo_relative():
    assert ve.display_path(ve.DEFAULT_DATASET) == "evals/data/entailment_challenge.jsonl"


def test_main_writes_both_reports(tmp_path, items):
    out, md = tmp_path / "r.json", tmp_path / "r.md"
    code = ve.main(["--output", str(out), "--markdown", str(md)], make_checker=lambda model: OracleNLI(items))
    assert code == 0 and json.loads(out.read_text())["model"] == "oracle" and md.read_text().startswith("# Claim-verifier")
