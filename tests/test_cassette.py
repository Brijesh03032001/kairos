"""Record / replay of LLM calls (app/backend/rag/cassette.py)."""

import json

import pytest

from app.backend.rag.cassette import CassetteLLM, request_key, wrap_from_env
from app.backend.rag.generation import LLMError, LLMResult, get_llm

SCHEMA = {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "integer"}}}


class Counting:
    provider = "fake"
    model = "fake-model-1"
    effort = "low"
    host = "example.test"

    def __init__(self, reply=None):
        self.calls = 0
        self.reply = reply or {"can_answer": True, "sentences": []}

    def complete_json(self, *, system, user, schema, max_tokens=4096):
        self.calls += 1
        return LLMResult(data=dict(self.reply), model=self.model, input_tokens=11, output_tokens=7, request_id=f"req-{self.calls}")


def ask(llm, user="<question>q</question>", system="sys", schema=SCHEMA, max_tokens=4096):
    return llm.complete_json(system=system, user=user, schema=schema, max_tokens=max_tokens)


def test_key_depends_on_every_part_of_the_request_but_not_on_dict_order():
    base = request_key("s", "u", {"a": 1, "b": 2}, 100)
    assert base == request_key("s", "u", {"b": 2, "a": 1}, 100)
    assert len({base, request_key("S", "u", {"a": 1, "b": 2}, 100), request_key("s", "U", {"a": 1, "b": 2}, 100),
                request_key("s", "u", {"a": 1, "b": 3}, 100), request_key("s", "u", {"a": 1, "b": 2}, 101)}) == 5


def test_record_writes_a_tape_and_replay_needs_no_client(tmp_path):
    tape = tmp_path / "tapes" / "run.json"
    inner = Counting({"can_answer": True, "sentences": [{"text": "x"}]})
    recorder = CassetteLLM(inner, tape, "record")
    first = ask(recorder)
    assert first.data["sentences"][0]["text"] == "x" and inner.calls == 1 and len(recorder) == 1

    document = json.loads(tape.read_text())
    assert document["version"] == 1 and document["model"] == "fake-model-1"
    (entry,) = document["entries"].values()
    assert entry["preview"] == "<question>q</question>" and entry["input_tokens"] == 11 and entry["request_id"] == "req-1"

    player = CassetteLLM(None, tape, "replay")
    again = ask(player)
    assert again.data == first.data and again.model == "fake-model-1" and again.input_tokens == 11 and again.request_id == "req-1"
    assert player.hits == 1 and player.model == "fake-model-1" and player.provider == "cassette"


def test_replay_never_calls_the_network_and_a_changed_prompt_is_a_loud_miss(tmp_path):
    tape = tmp_path / "run.json"
    CassetteLLM(Counting(), tape, "record").complete_json(system="s", user="old prompt", schema=SCHEMA)
    inner = Counting()
    player = CassetteLLM(inner, tape, "replay")
    with pytest.raises(LLMError, match="cassette_miss"):
        player.complete_json(system="s", user="new prompt", schema=SCHEMA)
    assert inner.calls == 0 and player.misses == 1


def test_replayed_results_are_copies(tmp_path):
    tape = tmp_path / "run.json"
    CassetteLLM(Counting({"can_answer": True, "sentences": []}), tape, "record")
    llm = CassetteLLM(Counting(), tape, "auto")
    ask(llm)
    first = ask(llm)
    first.data["can_answer"] = "mutated"
    assert ask(llm).data["can_answer"] is True


def test_auto_mode_replays_what_it_has_and_records_what_it_lacks(tmp_path):
    tape = tmp_path / "run.json"
    inner = Counting()
    llm = CassetteLLM(inner, tape, "auto")
    ask(llm, user="one")
    ask(llm, user="one")
    ask(llm, user="two")
    assert inner.calls == 2 and llm.hits == 1 and len(llm) == 2
    assert len(json.loads(tape.read_text())["entries"]) == 2  # persisted as it goes
    assert len(CassetteLLM(None, tape, "replay")) == 2  # and reloadable


def test_record_mode_always_calls_the_model_and_extends_an_existing_tape(tmp_path):
    tape = tmp_path / "run.json"
    inner = Counting()
    CassetteLLM(inner, tape, "record").complete_json(system="s", user="a", schema=SCHEMA)
    CassetteLLM(inner, tape, "record").complete_json(system="s", user="b", schema=SCHEMA)
    CassetteLLM(inner, tape, "record").complete_json(system="s", user="a", schema=SCHEMA)
    assert inner.calls == 3 and len(CassetteLLM(None, tape, "replay")) == 2


def test_failures_are_not_recorded(tmp_path):
    class Failing:
        model = "m"

        def complete_json(self, **kwargs):
            raise LLMError("rate_limited")

    tape = tmp_path / "run.json"
    llm = CassetteLLM(Failing(), tape, "auto")
    with pytest.raises(LLMError, match="rate_limited"):
        ask(llm)
    assert len(llm) == 0 and not tape.exists()


def test_attributes_other_code_reads_pass_through(tmp_path):
    llm = CassetteLLM(Counting(), tmp_path / "t.json", "auto")
    assert (llm.model, llm.provider, llm.effort, llm.host) == ("fake-model-1", "fake+cassette", "low", "example.test")


def test_bad_arguments_and_corrupt_tapes_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        CassetteLLM(Counting(), tmp_path / "t.json", "sometimes")
    with pytest.raises(ValueError):
        CassetteLLM(None, tmp_path / "t.json", "record")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(LLMError, match="cassette_unreadable"):
        CassetteLLM(None, broken, "replay")
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"version": 99, "entries": {}}))
    with pytest.raises(LLMError, match="cassette_format_unsupported"):
        CassetteLLM(None, old, "replay")


# --- environment wiring ---------------------------------------------------------------------------------------------


def test_wrap_from_env_is_a_noop_without_a_cassette(monkeypatch):
    monkeypatch.delenv("LLM_CASSETTE", raising=False)
    client = Counting()
    assert wrap_from_env(client) is client
    assert wrap_from_env(None) is None


def test_replay_works_with_no_credentials_at_all(monkeypatch, tmp_path):
    tape = tmp_path / "demo.json"
    CassetteLLM(Counting({"can_answer": False, "sentences": []}), tape, "record").complete_json(system="s", user="u", schema=SCHEMA)
    for name in ("CREATEAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_CASSETTE", str(tape))
    monkeypatch.setenv("LLM_CASSETTE_MODE", "replay")
    llm = get_llm()
    assert isinstance(llm, CassetteLLM) and llm.model == "fake-model-1"
    assert llm.complete_json(system="s", user="u", schema=SCHEMA, max_tokens=4096).data["can_answer"] is False


def test_record_without_credentials_degrades_to_extractive(monkeypatch, tmp_path):
    for name in ("CREATEAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_CASSETTE", str(tmp_path / "new.json"))
    monkeypatch.setenv("LLM_CASSETTE_MODE", "record")
    assert get_llm() is None
    monkeypatch.setenv("LLM_CASSETTE_MODE", "auto")
    assert get_llm() is None  # nothing to record from and no tape to replay


def test_unknown_mode_falls_back_to_auto(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CASSETTE", str(tmp_path / "t.json"))
    monkeypatch.setenv("LLM_CASSETTE_MODE", "whenever")
    assert wrap_from_env(Counting()).mode == "auto"
