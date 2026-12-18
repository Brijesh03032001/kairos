"""ASU CreateAI (OpenAI-compatible) answer writer: request shape, parsing, errors, provider choice.

No network: a fake session stands in for `requests`. These tests pin down what the client *sends*
(auth header, endpoint, system+user messages, no secrets in errors) and how it degrades; whether a
real CreateAI token and model id accept the request is checked by scripts/createai_check.py.
"""

import json
import re

import pytest
from fastapi.testclient import TestClient

import app.backend.api as api
from app.backend.rag.generation import (
    ANSWER_SCHEMA,
    AnthropicLLM,
    CreateAILLM,
    LLMError,
    LLMRefusal,
    extract_json_object,
    get_llm,
)
from app.backend.rag.routes import runtime

TOKEN = "tok-createai-secret-123"
GOOD = {"can_answer": True, "sentences": [{"text": "A.", "cites": ["M1"], "quote": "a b c"}]}


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def completion(content, *, finish="stop", usage=(120, 33), model="aws/claude4_sonnet", rid="chatcmpl-1"):
    return {
        "id": rid,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
    }


class FakeSession:
    def __init__(self, response=None, exc=None):
        self.response, self.exc = response, exc
        self.calls: list[dict] = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if self.exc:
            raise self.exc
        return self.response


def make(session, **kw):
    return CreateAILLM(api_key=kw.pop("api_key", TOKEN), session=session, **kw)


def call(llm, **kw):
    return llm.complete_json(system="SYS", user="USER", schema=ANSWER_SCHEMA, **kw)


# ----------------------------------------------------------------------- request shape ----------


def test_request_targets_chat_completions_with_bearer_token_and_system_plus_user_messages():
    session = FakeSession(FakeResponse(200, completion(json.dumps(GOOD))))
    result = call(make(session))
    sent = session.calls[0]
    assert sent["url"] == "https://api-main.aiml.asu.edu/v1/chat/completions"
    assert sent["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert sent["json"]["model"] == "aws/claude4_sonnet"
    assert [m["role"] for m in sent["json"]["messages"]] == ["system", "user"]
    assert sent["json"]["messages"][1]["content"] == "USER"
    assert sent["json"]["max_tokens"] == 4096 and sent["json"]["temperature"] == 0.0
    assert sent["timeout"] == 60.0
    assert result.data == GOOD and result.model == "aws/claude4_sonnet" and result.request_id == "chatcmpl-1"
    assert (result.input_tokens, result.output_tokens) == (120, 33)


def test_default_mode_asks_for_json_in_the_prompt_and_sends_no_response_format():
    session = FakeSession(FakeResponse(200, completion(json.dumps(GOOD))))
    call(make(session))
    body = session.calls[0]["json"]
    assert "response_format" not in body
    system = body["messages"][0]["content"]
    assert system.startswith("SYS") and "single JSON object" in system and '"can_answer"' in system


def test_schema_mode_uses_response_format_instead_of_prompt_instructions():
    session = FakeSession(FakeResponse(200, completion(json.dumps(GOOD))))
    call(make(session, json_mode="schema"))
    body = session.calls[0]["json"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
    assert body["messages"][0]["content"] == "SYS"


def test_temperature_can_be_turned_off_for_models_that_reject_it():
    session = FakeSession(FakeResponse(200, completion(json.dumps(GOOD))))
    call(make(session, temperature="off"))
    assert "temperature" not in session.calls[0]["json"]


def test_environment_configures_model_base_url_and_mode(monkeypatch):
    monkeypatch.setenv("CREATEAI_API_KEY", TOKEN)
    monkeypatch.setenv("CREATEAI_MODEL", "openai/gpt4_1")
    monkeypatch.setenv("CREATEAI_BASE_URL", "https://api-main-beta.aiml.asu.edu/v1/")
    session = FakeSession(FakeResponse(200, completion(json.dumps(GOOD))))
    llm = CreateAILLM(session=session)
    call(llm)
    assert session.calls[0]["url"] == "https://api-main-beta.aiml.asu.edu/v1/chat/completions"
    assert session.calls[0]["json"]["model"] == "openai/gpt4_1"
    assert llm.host == "api-main-beta.aiml.asu.edu"


# ------------------------------------------------------------------------ safety of config ------


def test_token_is_never_sent_over_plain_http_but_localhost_is_allowed_for_tests():
    with pytest.raises(ValueError):
        CreateAILLM(api_key=TOKEN, base_url="http://api-main.aiml.asu.edu/v1")
    assert CreateAILLM(api_key=TOKEN, base_url="http://localhost:9000/v1").host == "localhost:9000"


def test_repr_does_not_contain_the_token():
    assert TOKEN not in repr(make(FakeSession()))


def test_missing_token_is_an_llm_error_not_a_crash():
    with pytest.raises(LLMError):
        call(make(FakeSession(), api_key=""))


# ------------------------------------------------------------------------------ parsing --------


@pytest.mark.parametrize(
    "content",
    [
        json.dumps(GOOD),
        "```json\n" + json.dumps(GOOD) + "\n```",
        "```\n" + json.dumps(GOOD) + "\n```",
        "Sure! Here is the answer:\n" + json.dumps(GOOD) + "\nHope that helps.",
    ],
)
def test_json_is_recovered_from_common_framing(content):
    assert extract_json_object(content) == GOOD
    assert call(make(FakeSession(FakeResponse(200, completion(content))))).data == GOOD


@pytest.mark.parametrize("content", ["", "   ", "I cannot answer that.", "[1, 2, 3]", "{not json"])
def test_unparseable_content_raises_llm_error(content):
    with pytest.raises(LLMError):
        extract_json_object(content)


def test_first_valid_object_wins_when_text_contains_braces_earlier():
    text = 'note {not json} then ' + json.dumps(GOOD)
    assert extract_json_object(text) == GOOD


# ------------------------------------------------------------------------------ errors ---------


@pytest.mark.parametrize(
    "status,expected",
    [(429, "rate_limited"), (401, "auth_failed"), (403, "auth_failed"), (500, "http_500"), (400, "http_400")],
)
def test_http_failures_are_classified_and_never_echo_the_body(status, expected):
    leaky = FakeResponse(status, {"error": {"message": f"bad prompt text and {TOKEN}"}}, text=f"bad prompt text and {TOKEN}")
    with pytest.raises(LLMError) as err:
        call(make(FakeSession(leaky)))
    assert str(err.value) == expected and TOKEN not in str(err.value)


def test_network_errors_report_only_the_exception_class():
    class Boom(Exception):
        pass

    with pytest.raises(LLMError) as err:
        call(make(FakeSession(exc=Boom(f"connection to host failed with {TOKEN}"))))
    assert str(err.value) == "Boom"


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": {}}]}, None])
def test_unexpected_response_shapes_are_llm_errors(payload):
    with pytest.raises(LLMError):
        call(make(FakeSession(FakeResponse(200, payload))))


def test_truncated_and_filtered_completions_are_distinguished():
    with pytest.raises(LLMError, match="truncated"):
        call(make(FakeSession(FakeResponse(200, completion(json.dumps(GOOD), finish="length")))))
    with pytest.raises(LLMRefusal):
        call(make(FakeSession(FakeResponse(200, completion("", finish="content_filter")))))


# ------------------------------------------------------------------------ provider choice ------


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("LLM_PROVIDER", "CREATEAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_no_credentials_means_extractive_only(clean_env):
    assert get_llm() is None


def test_createai_key_selects_createai(clean_env):
    clean_env.setenv("CREATEAI_API_KEY", TOKEN)
    llm = get_llm()
    assert isinstance(llm, CreateAILLM) and llm.provider == "createai"


def test_auto_prefers_createai_when_both_are_configured(clean_env):
    clean_env.setenv("CREATEAI_API_KEY", TOKEN)
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert isinstance(get_llm(), CreateAILLM)


def test_explicit_provider_overrides_auto(clean_env):
    clean_env.setenv("CREATEAI_API_KEY", TOKEN)
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    clean_env.setenv("LLM_PROVIDER", "anthropic")
    assert isinstance(get_llm(), AnthropicLLM)
    clean_env.setenv("LLM_PROVIDER", "none")
    assert get_llm() is None


def test_explicit_createai_without_a_key_does_not_fall_back_to_another_vendor(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    clean_env.setenv("LLM_PROVIDER", "createai")
    assert get_llm() is None


def test_insecure_base_url_disables_the_writer_instead_of_crashing(clean_env):
    clean_env.setenv("CREATEAI_API_KEY", TOKEN)
    clean_env.setenv("CREATEAI_BASE_URL", "http://example.com/v1")
    assert get_llm() is None


# --------------------------------------------------------------------- through POST /ask --------

LANDING_Q = "Where did the rover land and why was that site chosen?"
SENTENCE = "The landing site is Jezero Basin, chosen because it once held an ancient lake."


class ScriptedSession(FakeSession):
    """Answers like a CreateAI-hosted model: cites the evidence moment that mentions Jezero."""

    def __init__(self, wrap="plain", invent=False):
        super().__init__()
        self.wrap, self.invent = wrap, invent

    def post(self, url, json=None, headers=None, timeout=None):
        super().post(url, json=json, headers=headers, timeout=timeout)
        user = json["messages"][1]["content"]
        mid = next(
            (m.group(1) for m in re.finditer(r'<moment id="(M\d+)"(.*?)</moment>', user, flags=re.S) if "Jezero" in m.group(2)),
            "M1",
        )
        sentences = [{"text": SENTENCE, "cites": [mid], "quote": SENTENCE}]
        if self.invent:
            sentences.append({"text": "The mission cost 4 billion dollars.", "cites": [mid], "quote": "cost 4 billion dollars"})
        content = _dumps({"can_answer": True, "sentences": sentences})
        if self.wrap == "fence":
            content = "```json\n" + content + "\n```"
        return FakeResponse(200, completion(content, model="aws/claude4_sonnet"))


def _dumps(obj):
    return json.dumps(obj)


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setenv("SHOTSPOT_DEMO", "1")
    monkeypatch.setattr(runtime, "_demo_store", None)
    monkeypatch.setattr(runtime, "semantic", None)
    monkeypatch.setattr(runtime, "reranker", None)
    client = TestClient(api.app)

    def go(llm, **extra):
        monkeypatch.setattr(runtime, "llm", llm)
        response = client.post("/ask", json={"question": LANDING_Q, **extra})
        assert response.status_code == 200, response.text
        return response.json()

    return go


def test_ask_returns_a_verified_generative_answer_from_createai(ask):
    session = ScriptedSession(wrap="fence")
    data = ask(make(session))
    assert data["answer_mode"] == "generative" and data["fallback_reason"] is None
    assert data["llm"]["provider"] == "createai"
    assert data["llm"]["model"] == "aws/claude4_sonnet" and data["llm"]["input_tokens"] == 120
    assert SENTENCE in data["answer"] and data["grounding"]["verdict"] == "grounded"
    # the evidence reached the model inside delimiters, as for any other provider
    assert "<evidence>" in session.calls[0]["json"]["messages"][1]["content"]


def test_ask_deletes_a_fabricated_sentence_from_createai_output(ask):
    data = ask(make(ScriptedSession(invent=True)))
    assert data["answer_mode"] == "generative"
    assert "4 billion" not in data["answer"]
    assert any("4 billion" in r["text"] for r in data["grounding"]["removed"])


@pytest.mark.parametrize(
    "response,reason",
    [
        (FakeResponse(429, {}), "llm_error:rate_limited"),
        (FakeResponse(200, completion("no json here")), "llm_error:invalid JSON"),
        (FakeResponse(200, completion("", finish="content_filter")), "model_refused"),
    ],
)
def test_ask_falls_back_to_extractive_quotes_when_createai_fails(ask, response, reason):
    data = ask(make(FakeSession(response)))
    assert data["answer_mode"] == "extractive" and data["fallback_reason"] == reason
    assert "Jezero Basin" in data["answer"] and data["grounding"]["verdict"] == "grounded"


def test_pipeline_info_reports_the_createai_provider_and_host(monkeypatch):
    monkeypatch.setenv("SHOTSPOT_DEMO", "1")
    monkeypatch.setattr(runtime, "llm", make(FakeSession()))
    info = TestClient(api.app).get("/pipeline/info").json()["generation"]
    assert info["configured"] and info["provider"] == "createai"
    assert info["model"] == "aws/claude4_sonnet" and info["endpoint"] == "api-main.aiml.asu.edu"
    assert TOKEN not in json.dumps(info)
