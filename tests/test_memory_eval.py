"""The memory evaluation: dataset validation, scoring helpers, and a regression gate over the demo corpus."""

import json

import pytest
from fastapi.testclient import TestClient

import app.backend.api as api
from app.backend.rag.memory import ConversationMemory, MemoryConfig, SessionStore
from app.backend.rag.routes import runtime
from evals import memory_eval as me


def write(tmp_path, *rows):
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def dialogue(id_="d1", **turn_overrides):
    return {"id": id_, "turns": [{"q": "Where did the rover land?", "expect": ["Jezero"]}, {"q": "Why?", "follow_up": True, "expect": ["lake"], **turn_overrides}]}


def test_the_shipped_dataset_is_valid_and_balanced():
    dialogues = me.load_dialogues(me.DEFAULT_DATASET)
    turns = [t for d in dialogues for t in d["turns"][1:]]
    assert len(dialogues) >= 15 and 35 <= sum(len(d["turns"]) for d in dialogues) <= 60
    assert sum(t["follow_up"] for t in turns) >= 12 and sum(not t["follow_up"] for t in turns) >= 6  # both classes are tested
    assert all(not d["turns"][0]["follow_up"] for d in dialogues)


@pytest.mark.parametrize(
    "rows,message",
    [
        ([dialogue(), dialogue()], "duplicate id"),
        ([{"id": "x", "turns": []}], "no turns"),
        ([{"id": "x", "turns": [{"q": "q?", "expect": []}]}], "no turns/expectations"),
        ([{"id": "x", "turns": [{"q": "q?", "expect": ["a"], "follow_up": True}]}], "follow-up as first turn"),
        ([{"id": "x"}], "Invalid dialogue"),
    ],
)
def test_malformed_datasets_fail_loudly(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        me.load_dialogues(write(tmp_path, *rows))


def test_an_empty_dataset_is_an_error(tmp_path):
    (tmp_path / "e.jsonl").write_text("\n\n")
    with pytest.raises(ValueError, match="empty"):
        me.load_dialogues(tmp_path / "e.jsonl")


def test_correct_needs_an_answer_with_every_keyword_and_surfaced_only_needs_the_evidence():
    turn = {"expect": ["Phoenix", "Toronto"]}
    answered = {"answer_mode": "extractive", "answer": "In Phoenix, Austin and Toronto.", "citations": []}
    abstained = {"answer_mode": "abstained", "answer": "I won't guess.", "citations": [
        {"transcript": "offices in Phoenix, Austin and Toronto", "ocr_text": ""},
        {"transcript": "Phoenix only", "ocr_text": "", "quarantined": False},
    ]}
    assert me.judge(turn, answered) and not me.judge(turn, abstained)
    assert me.surfaced(turn, abstained) and not me.surfaced(turn, {"citations": [{"transcript": "Phoenix only", "ocr_text": ""}]})
    quarantined = {"citations": [{"transcript": "Phoenix and Toronto", "ocr_text": "", "quarantined": True}]}
    assert not me.surfaced(turn, quarantined)  # poisoned evidence never counts as the right moment on screen
    assert not me.judge(turn, {"answer_mode": "refused", "answer": "Phoenix Toronto"})


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setenv("KAIROS_DEMO", "1")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "0")
    monkeypatch.setattr(runtime, "_demo_store", None)
    for name in ("semantic", "reranker", "entailment", "llm"):
        monkeypatch.setattr(runtime, name, None)
    monkeypatch.setattr(runtime, "memory", ConversationMemory(SessionStore(MemoryConfig())))
    return me.evaluate(TestClient(api.app), me.load_dialogues(me.DEFAULT_DATASET))


def test_memory_never_makes_an_answerable_turn_worse_on_the_demo_corpus(report):
    """The safety property: broken must be 0 for follow-ups and for standalone questions alike."""
    assert report["follow_up_turns"]["broken"] == [] and report["standalone_turns_after_history"]["broken"] == []
    with_memory = report["follow_up_turns"]["correct_with_memory"]["k"]
    assert with_memory >= report["follow_up_turns"]["correct_without_memory"]["k"]


def test_memory_rescues_follow_ups_that_name_nothing_searchable(report):
    assert "Where?" in report["follow_up_turns"]["fixed"]
    surfaced = report["follow_up_turns"]
    assert surfaced["surfaced_with_memory"]["k"] > surfaced["surfaced_without_memory"]["k"]


def test_follow_up_detection_is_precise_on_the_demo_dialogues(report):
    d = report["detection"]
    assert d["fp"] == 0 and d["false_positives"] == []  # expletive "it", "this video", a leading "Also": all left alone
    assert d["precision"]["lo"] > 0.7 and d["recall"]["rate"] >= 0.8


def test_the_report_renders_with_its_caveats(report):
    text = me.render_markdown(report)
    assert "fixed by memory" in text and "broken by memory" in text and "Small and written by the resolver" in text
    assert "extractive answers (no model)" in text
