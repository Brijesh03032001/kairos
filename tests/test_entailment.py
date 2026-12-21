"""NLI entailment: windows, label mapping, pooling, configuration, and how verification uses it.

No model is loaded here: a scripted checker stands in for the network, so these tests run in CI
without torch. The real model is exercised by ``python -m evals.verifier_eval``.
"""

import pytest

from app.backend.rag import entailment as ent
from app.backend.rag.entailment import LocalEntailment, NLIScore, evidence_windows, parse_labels
from app.backend.rag.models import EvidenceItem, SentenceDraft
from app.backend.rag.verification import HARD_ISSUES, WAIVE_LOW_SUPPORT_ABOVE, nli_premise, verify_answer

EVIDENCE = "The heat shield will reach about 1000 degrees Celsius during entry, and the parachute deploys at 11 kilometers altitude."
CLAIM = "The heat shield will reach about 1000 degrees Celsius during entry."


def moment(id="M1", transcript=EVIDENCE, ocr="", title="Mars Rover Landing", quarantined=False):
    return EvidenceItem(
        id=id, hit_id=id, source="https://demo.invalid/mars", title=title, time=20.0, start=15.0, end=30.0,
        transcript=transcript, ocr_text=ocr, quarantined=quarantined,
    )


class ScriptedNLI:
    """Returns a fixed score (or raises) and remembers what it was asked."""

    name = "scripted"

    def __init__(self, entailment=0.99, contradiction=0.0, exc=None, support="the best window"):
        self.score_value = NLIScore(entailment, contradiction, support)
        self.exc, self.calls = exc, []

    def score(self, pairs):
        self.calls.append(list(pairs))
        if self.exc:
            raise self.exc
        return [self.score_value for _ in pairs]


def draft(text=CLAIM, quote=EVIDENCE, template=False):
    return SentenceDraft(text=text, cites=["M1"], quote=quote, template=template)


def run(checker, text=CLAIM, **kwargs):
    report = verify_answer([draft(text)], {"M1": moment()}, entailment=checker, **kwargs)
    return report, report.verdicts[0]


# ----- evidence windows -----------------------------------------------------------------------------


def test_windows_cover_whole_passage_pairs_and_single_sentences_without_duplicates():
    windows = evidence_windows("First fact. Second fact. Third fact.")
    assert windows[0] == "First fact. Second fact. Third fact."
    assert "First fact. Second fact." in windows and "Second fact. Third fact." in windows
    assert {"First fact.", "Second fact.", "Third fact."} <= set(windows)
    assert len(windows) == len(set(windows))


def test_windows_never_straddle_lines_so_title_speech_and_screen_text_stay_apart():
    windows = evidence_windows("Rover Title\nThe rover landed. It was sunny.\nLANDING LIVE")
    assert "Rover Title" in windows and "LANDING LIVE" in windows
    assert not any("Title The" in w or "sunny. LANDING" in w for w in windows)


def test_windows_skip_a_whole_passage_that_is_too_long_and_respect_the_cap():
    long_text = " ".join(f"Sentence number {i} says something quite specific." for i in range(40))
    windows = evidence_windows(long_text, max_words=30, max_windows=5)
    assert len(windows) == 5 and long_text not in windows
    assert all(len(w.split()) <= 30 for w in windows)


def test_windows_of_empty_text_is_empty():
    assert evidence_windows("") == [] and evidence_windows("  \n ") == []


# ----- label mapping --------------------------------------------------------------------------------


def test_cross_encoder_label_order_is_read_from_the_config_not_assumed():
    assert parse_labels({0: "contradiction", 1: "entailment", 2: "neutral"}) == {
        "contradiction": 0, "entailment": 1, "neutral": 2,
    }
    assert parse_labels({"0": "ENTAILMENT", "1": "NEUTRAL", "2": "CONTRADICTION"}) == {
        "entailment": 0, "neutral": 1, "contradiction": 2,
    }


def test_binary_models_map_not_entailment_to_neutral_and_have_no_contradiction_head():
    mapping = parse_labels({0: "entailment", 1: "not_entailment"})
    assert mapping == {"entailment": 0, "neutral": 1}


def test_a_model_without_an_entailment_label_is_rejected():
    with pytest.raises(ValueError):
        parse_labels({0: "positive", 1: "negative"})


# ----- the local checker's pooling (model call replaced) --------------------------------------------


def test_local_checker_takes_the_best_window_for_entailment_and_for_contradiction(monkeypatch):
    checker = LocalEntailment("fake/model")
    checker._labels = {"contradiction": 0, "entailment": 1, "neutral": 2}
    seen = []

    def fake_probabilities(rows):
        seen.extend(rows)
        # window 0 -> neutral-ish, window 1 -> entails, window 2 -> contradicts
        table = [[0.05, 0.05, 0.90], [0.02, 0.93, 0.05], [0.70, 0.10, 0.20]]
        return [table[i % 3] for i in range(len(rows))]

    monkeypatch.setattr(checker, "_probabilities", fake_probabilities)
    [score] = checker.score([("First fact. Second fact.", "A claim.")])
    assert score.entailment == 0.93 and score.contradiction == 0.7
    assert score.support in evidence_windows("First fact. Second fact.")
    assert all(hypothesis == "A claim." for _, hypothesis in seen)


def test_local_checker_scores_empty_evidence_as_unsupported_without_calling_the_model(monkeypatch):
    checker = LocalEntailment("fake/model")
    monkeypatch.setattr(checker, "_probabilities", lambda rows: pytest.fail("must not be called"))
    [score] = checker.score([("", "A claim.")])
    assert score.entailment == 0.0 and score.support == ""


# ----- configuration --------------------------------------------------------------------------------


def test_backend_is_off_by_default_and_never_imports_torch(monkeypatch):
    monkeypatch.delenv("ENTAILMENT_BACKEND", raising=False)
    assert ent.get_entailment_checker() is None


def test_local_backend_needs_the_ml_stack(monkeypatch):
    monkeypatch.setenv("ENTAILMENT_BACKEND", "local")
    monkeypatch.setattr(ent, "torch_stack_available", lambda: False)
    assert ent.get_entailment_checker() is None
    monkeypatch.setattr(ent, "torch_stack_available", lambda: True)
    checker = ent.get_entailment_checker()
    assert isinstance(checker, LocalEntailment) and not checker.loaded  # lazy: nothing downloaded yet


def test_status_reports_without_loading_anything(monkeypatch):
    monkeypatch.delenv("ENTAILMENT_BACKEND", raising=False)
    off = ent.entailment_status(None)
    assert off["enabled"] is False and off["model"] is None and "ENTAILMENT_BACKEND=local" in off["hint"]
    monkeypatch.setenv("ENTAILMENT_BACKEND", "local")
    monkeypatch.setenv("ENTAILMENT_MODEL", "org/some-nli")
    on = ent.entailment_status(LocalEntailment())
    assert on["enabled"] is True and on["model"] == "org/some-nli" and on["loaded"] is False


def test_threshold_env_is_parsed_defensively(monkeypatch):
    monkeypatch.setenv("ENTAILMENT_THRESHOLD", "0.7")
    assert ent.entail_threshold() == 0.7
    monkeypatch.setenv("ENTAILMENT_THRESHOLD", "not-a-number")
    assert ent.entail_threshold() == ent.DEFAULT_ENTAIL_THRESHOLD


# ----- verification with the NLI check ---------------------------------------------------------------


def test_entailed_sentence_is_kept_and_carries_its_scores():
    report, v = run(ScriptedNLI(0.97, 0.01, support="the heat shield window"))
    assert v.supported and report.nli_used
    assert v.entailment == 0.97 and v.support_span == "the heat shield window"
    assert v.as_dict()["entailment"] == 0.97 and v.as_dict()["support_span"] == "the heat shield window"


def test_not_entailed_sentence_is_removed():
    report, v = run(ScriptedNLI(0.12, 0.10))
    assert not v.supported and v.issues == ["nli_not_entailed"] and report.nli_used


def test_contradicted_sentence_is_labelled_as_a_contradiction():
    _, v = run(ScriptedNLI(0.03, 0.95))
    assert not v.supported and v.issues == ["nli_contradicted"]


def test_threshold_is_respected():
    assert run(ScriptedNLI(0.6), entail_threshold=0.5)[1].supported
    assert not run(ScriptedNLI(0.6), entail_threshold=0.7)[1].supported


def test_sentences_without_nli_do_not_report_scores():
    report = verify_answer([draft()], {"M1": moment()})
    assert not report.nli_used and "entailment" not in report.verdicts[0].as_dict()


def test_checker_reads_the_title_as_context_for_the_speech_and_screen_text_on_its_own_line():
    checker = ScriptedNLI()
    verify_answer([draft()], {"M1": moment(ocr="ENTRY T+2:30")}, entailment=checker)
    [(premise, claim)] = checker.calls[0]
    assert premise.split("\n") == [f"Mars Rover Landing. {EVIDENCE}", "ENTRY T+2:30"] and claim == CLAIM


def test_premise_without_a_title_or_screen_text_is_just_the_speech():
    assert nli_premise(moment(title="")) == EVIDENCE
    assert nli_premise(moment(title="A title.", transcript="", ocr="SLIDE")) == "A title\nSLIDE"


def test_multiple_citations_are_joined_into_one_premise():
    checker = ScriptedNLI()
    two = SentenceDraft(CLAIM, ["M1", "M2"], EVIDENCE)
    verify_answer([two], {"M1": moment(), "M2": moment("M2", transcript="Second moment text.")}, entailment=checker)
    premise = checker.calls[0][0][0]
    assert EVIDENCE in premise and "Second moment text." in premise


def test_sentences_that_already_failed_a_hard_check_are_not_sent_to_the_model():
    checker = ScriptedNLI()
    bad = SentenceDraft("The rover cost 5000 dollars.", ["M1"], "The rover cost 5000 dollars.")
    report = verify_answer([bad], {"M1": moment()}, entailment=checker)
    assert checker.calls == [] and not report.nli_used and "numeric_mismatch" in report.verdicts[0].issues


def test_template_sentences_are_not_entailment_checked():
    checker = ScriptedNLI(0.0)
    template = SentenceDraft("At 0:20 the audio says: “%s”" % CLAIM, ["M1"], CLAIM, template=True)
    report = verify_answer([template], {"M1": moment()}, entailment=checker)
    assert report.verdicts[0].supported and checker.calls == [] and not report.nli_used


def test_required_check_fails_closed_without_a_checker():
    report, v = run(None, require_entailment=True)
    assert not v.supported and "nli_unavailable" in v.issues and not report.nli_used


def test_required_check_fails_closed_when_the_checker_crashes():
    _, v = run(ScriptedNLI(exc=RuntimeError("model missing")), require_entailment=True)
    assert not v.supported and "nli_unavailable" in v.issues


def test_optional_check_is_skipped_when_the_checker_crashes():
    report, v = run(ScriptedNLI(exc=RuntimeError("model missing")))
    assert v.supported and not report.nli_used and "nli_unavailable" not in v.issues


def test_new_issue_codes_are_hard_issues():
    assert {"nli_not_entailed", "nli_contradicted", "nli_unavailable"} <= HARD_ISSUES


def test_nli_runs_before_the_judge_so_the_judge_only_sees_survivors():
    asked = []
    run(ScriptedNLI(0.05), strict=True, judge=lambda items: asked.extend(items) or [True] * len(items))
    assert asked == []


def test_strict_with_nli_still_needs_the_judge_to_agree():
    _, v = run(ScriptedNLI(0.99), strict=True, judge=lambda items: [False] * len(items))
    assert not v.supported and v.issues == ["judge_unsupported"]


# ----- a confident NLI verdict may overrule only the word-overlap shortfall -------------------------

PARAPHRASE = "Baking takes about 90 seconds."  # 'baking' and 'bake' stem differently: half the content words "miss"
PARAPHRASE_EVIDENCE = "It takes about ninety seconds to bake."


def paraphrase_report(entailment, claim=PARAPHRASE, evidence=PARAPHRASE_EVIDENCE):
    d = SentenceDraft(claim, ["M1"], evidence)
    return verify_answer([d], {"M1": moment(transcript=evidence, title="")}, entailment=ScriptedNLI(entailment))


def test_the_lexical_failure_this_waiver_exists_for_is_real():
    d = SentenceDraft(PARAPHRASE, ["M1"], PARAPHRASE_EVIDENCE)
    plain = verify_answer([d], {"M1": moment(transcript=PARAPHRASE_EVIDENCE, title="")}).verdicts[0]
    assert "low_support" in plain.issues and not plain.supported


def test_confident_entailment_rescues_a_faithful_paraphrase_that_only_failed_low_support():
    v = paraphrase_report(WAIVE_LOW_SUPPORT_ABOVE + 0.05).verdicts[0]
    assert v.supported and "low_support" not in v.issues and "low_support_waived_by_nli" in v.issues


def test_moderate_entailment_does_not_rescue_it():
    v = paraphrase_report(0.7).verdicts[0]
    assert not v.supported and "low_support" in v.issues


def test_low_entailment_rejection_is_recorded_even_for_a_low_support_sentence():
    v = paraphrase_report(0.1).verdicts[0]
    assert not v.supported and {"low_support", "nli_not_entailed"} <= set(v.issues)


def test_entailment_never_rescues_a_wrong_number_or_a_wrong_name():
    wrong_number = SentenceDraft("Baking takes about 95 seconds.", ["M1"], PARAPHRASE_EVIDENCE)
    report = verify_answer([wrong_number], {"M1": moment(transcript=PARAPHRASE_EVIDENCE, title="")}, entailment=ScriptedNLI(0.99))
    assert not report.verdicts[0].supported and "numeric_mismatch" in report.verdicts[0].issues
