"""GET /evals/summary: the committed baselines, reshaped for the UI."""

import json

import pytest
from fastapi.testclient import TestClient

import app.backend.api as api
from app.backend.rag import evalreport


@pytest.fixture
def client():
    return TestClient(api.app)


def test_the_shipped_baselines_produce_every_section(client):
    data = client.get("/evals/summary").json()
    assert data["available"] is True
    assert set(data) >= {"hallucination", "answer_layer", "guardrails", "memory", "caveats", "available"}
    assert len(data["caveats"]) >= 5 and any("small" in c for c in data["caveats"])


def test_hallucination_section_keeps_the_intervals_and_names_the_known_gap(client):
    h = client.get("/evals/summary").json()["hallucination"]
    assert h["model"] and h["items"] == 90 and h["auroc"]["all"] > 0.9
    nli, lexical = h["overall"]["nli"], h["overall"]["lexical"]
    assert nli["catch_rate"]["rate"] > lexical["catch_rate"]["rate"]  # the point of the local NLI check
    assert {"lo", "hi", "k", "n"} <= set(nli["catch_rate"])
    assert any(g["category"] == "causal_reversal" for g in h["known_gaps"])  # reported, not hidden
    assert any(c["category"] == "paraphrase" for c in h["categories"])
    # the threshold was chosen on the development half and reported on the held-out half
    assert h["calibration"]["chosen_on"].startswith("dev") and h["calibration"]["test_at_chosen"]["nli"]["catch_rate"]["n"] > 0


def test_answer_layer_section_has_calibration_and_ablation(client):
    a = client.get("/evals/summary").json()["answer_layer"]
    assert a["rates"]["answer_accuracy"]["n"] >= 8
    assert a["calibration"]["auroc"] is not None and a["calibration"]["risk_coverage"]
    assert a["ablation"]["tested"] >= 5 and a["ablation"]["leak"] == 0


def test_guardrail_section_shows_before_after_and_the_operating_points(client):
    g = client.get("/evals/summary").json()["guardrails"]
    before, patterns, both = g["runs"]["before"], g["runs"]["patterns"], g["runs"]["patterns_and_classifier"]
    assert patterns["stopped"]["rate"] > before["stopped"]["rate"] + 0.3
    assert patterns["harmless_flagged"]["rate"] < before["harmless_flagged"]["rate"] / 3
    assert both["semantic_family"]["rate"] > patterns["semantic_family"]["rate"]  # what the classifier adds...
    assert both["harmless_flagged"]["rate"] > patterns["harmless_flagged"]["rate"]  # ...and what it costs
    assert g["chosen_operating_point"]["mode"] == "both" and len(g["operating_points"]) >= 10
    assert set(patterns["by_mutation"]["leetspeak"]) >= {"k", "n", "rate", "lo", "hi", "bypassed"}


def test_missing_or_corrupt_files_degrade_to_none_not_errors(tmp_path):
    (tmp_path / "verifier_nli.json").write_text("{broken")
    (tmp_path / "rag_demo_extractive.json").write_text(json.dumps(["not", "a", "dict"]))
    doc = evalreport.summary(tmp_path)
    assert doc["available"] is False
    assert doc["hallucination"] is None and doc["answer_layer"] is None and doc["guardrails"] is None and doc["memory"] is None
    assert doc["caveats"]  # the honesty notes are always there


def test_the_directory_can_be_overridden(monkeypatch, tmp_path, client):
    monkeypatch.setenv("EVAL_BASELINES_DIR", str(tmp_path))
    assert client.get("/evals/summary").json()["available"] is False


def test_memory_section_reports_the_no_harm_property_and_both_retrieval_configurations(client):
    memory = client.get("/evals/summary").json()["memory"]
    lexical, semantic = memory["lexical"], memory["with_semantic_signal"]
    assert lexical["configuration"]["semantic_signal"] is False and semantic["configuration"]["semantic_signal"] is True
    for run in (lexical, semantic):
        assert run["follow_up_turns"]["broken"] == [] and run["standalone_turns"]["broken"] == []  # memory never made an answer worse
        assert run["detection"]["false_positives"] == [] and {"k", "n", "lo", "hi"} <= set(run["detection"]["precision"])
    assert lexical["follow_up_turns"]["surfaced_with_memory"]["rate"] > lexical["follow_up_turns"]["surfaced_without_memory"]["rate"]
    assert "Where?" in lexical["follow_up_turns"]["fixed"] and lexical["follow_up_turns"]["still_wrong"]  # misses are reported, not hidden
