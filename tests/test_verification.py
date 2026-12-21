"""Claim-level verification: what it catches, and what it deliberately cannot."""

from app.backend.rag.models import EvidenceItem, SentenceDraft
from app.backend.rag.verification import make_llm_judge, verify_answer
from app.backend.rag.generation import LLMResult

EVIDENCE_TEXT = "The heat shield will reach about 1000 degrees Celsius during entry, and the parachute deploys at 11 kilometers altitude."


def ev(id="M1", transcript=EVIDENCE_TEXT, ocr="ENTRY T+2:30", quarantined=False, time=20.0):
    return EvidenceItem(
        id=id, hit_id=id, source="https://demo.invalid/mars", title="Mars Rover Landing", time=time,
        start=time - 5, end=time + 10, transcript=transcript, ocr_text=ocr, quarantined=quarantined,
    )


def verify(text, cites=("M1",), quote=None, **kwargs):
    draft = SentenceDraft(text=text, cites=list(cites), quote=EVIDENCE_TEXT if quote is None else quote)
    report = verify_answer([draft], {"M1": ev(), "M2": ev("M2", quarantined=True)}, **kwargs)
    return report, report.verdicts[0]


def test_faithful_sentence_is_supported():
    report, v = verify("The heat shield will reach about 1000 degrees Celsius during entry.")
    assert v.supported and v.issues == []
    assert report.verdict == "grounded" and report.faithfulness == 1.0 and report.citation_validity == 1.0


def test_sentence_without_citation_is_removed():
    _, v = verify("The heat shield gets hot.", cites=())
    assert not v.supported and "no_citation" in v.issues


def test_citation_to_unknown_moment_is_removed():
    _, v = verify("The heat shield gets hot.", cites=("M9",))
    assert not v.supported and "invalid_citation" in v.issues


def test_citation_to_quarantined_moment_is_invalid():
    _, v = verify("The heat shield gets hot.", cites=("M2",))
    assert not v.supported and "invalid_citation" in v.issues


def test_fabricated_quote_is_caught():
    _, v = verify("The heat shield will reach about 1000 degrees.", quote="The shield melts at 5000 degrees Celsius instantly")
    assert not v.supported and "fabricated_quote" in v.issues


def test_missing_quote_is_caught():
    _, v = verify("The heat shield will reach about 1000 degrees.", quote="")
    assert not v.supported and "no_quote" in v.issues


def test_numeric_fabrication_is_caught_even_with_a_real_quote():
    _, v = verify("The heat shield will reach about 2000 degrees Celsius during entry.")
    assert not v.supported and "numeric_mismatch" in v.issues


def test_timestamp_numbers_are_allowed():
    _, v = verify("At 0:20 the heat shield will reach about 1000 degrees Celsius during entry.")
    assert v.supported, v.issues


def test_invented_entity_is_caught():
    _, v = verify("The heat shield will reach about 1000 degrees Celsius according to NASA during entry.")
    assert not v.supported and "unsupported_entity" in v.issues


def test_off_topic_claim_with_valid_quote_has_low_support():
    _, v = verify("Pineapple pizza dominates dessert menus across Italian restaurants worldwide.")
    assert not v.supported and "low_support" in v.issues


def test_template_sentences_only_check_the_quoted_span():
    verdicts = verify_answer(
        [SentenceDraft(text="At 0:20 the audio says: “The heat shield will reach about 1000 degrees Celsius”", cites=["M1"],
                       quote="The heat shield will reach about 1000 degrees Celsius", template=True)],
        {"M1": ev()},
    )
    assert verdicts.verdicts[0].supported


def test_template_visual_only_line_is_supported_by_its_citation_alone():
    d = SentenceDraft(text="At 0:20 this moment matched your query visually.", cites=["M1"], quote="", template=True)
    assert verify_answer([d], {"M1": ev()}).verdicts[0].supported


def test_partial_grounding_is_reported_and_bad_sentences_are_listed():
    good = SentenceDraft("The heat shield will reach about 1000 degrees Celsius during entry.", ["M1"], EVIDENCE_TEXT)
    bad = SentenceDraft("The rover cost 5000 dollars.", ["M1"], "The rover cost 5000 dollars.")
    report = verify_answer([good, bad], {"M1": ev()})
    assert report.verdict == "partially_grounded" and report.faithfulness == 0.5
    assert [v.text for v in report.kept] == [good.text] and [v.text for v in report.removed] == [bad.text]


def test_empty_answer_and_fully_ungrounded_answer_verdicts():
    assert verify_answer([], {"M1": ev()}).verdict == "empty"
    bad = SentenceDraft("Nothing here is grounded.", [], "")
    assert verify_answer([bad], {"M1": ev()}).verdict == "ungrounded"


# ----- the optional second-model judge ------------------------------------------------------------


GOOD = "The heat shield will reach about 1000 degrees Celsius during entry."


def test_strict_mode_fails_closed_without_a_judge():
    _, v = verify(GOOD, strict=True)
    assert not v.supported and "judge_unavailable" in v.issues


def test_strict_mode_judge_can_veto_a_lexically_valid_sentence():
    report, v = verify(GOOD, strict=True, judge=lambda items: [False] * len(items))
    assert not v.supported and "judge_unsupported" in v.issues and report.judge_used


def test_strict_mode_judge_approval_keeps_the_sentence():
    report, v = verify(GOOD, strict=True, judge=lambda items: [True] * len(items))
    assert v.supported and report.judge_used


def test_strict_mode_judge_crash_fails_closed():
    def boom(items):
        raise RuntimeError("judge down")

    _, v = verify(GOOD, strict=True, judge=boom)
    assert not v.supported and "judge_unavailable" in v.issues


def test_judge_is_not_asked_about_sentences_that_already_failed():
    seen = []
    verify("The rover cost 5000 dollars.", quote="The rover cost 5000 dollars.", strict=True,
           judge=lambda items: seen.extend(items) or [True] * len(items))
    assert seen == []


def test_llm_judge_maps_indexed_verdicts_and_treats_missing_as_unknown():
    class Fake:
        model = "fake"

        def __init__(self):
            self.user = None

        def complete_json(self, *, system, user, schema, max_tokens=4096):
            self.user = user
            return LLMResult(data={"verdicts": [{"index": 1, "supported": True}]}, model="fake")

    fake = Fake()
    out = make_llm_judge(fake)([{"claim": "a", "evidence": "x"}, {"claim": "b", "evidence": "y"}, {"claim": "c", "evidence": "z"}])
    assert out == [None, True, None]
    assert '"index": 0' in fake.user and '"claim": "a"' in fake.user


# ----- numbers written as words ------------------------------------------------------------------


def test_a_digit_claim_matches_a_spelled_out_number_in_the_evidence():
    evidence = "It takes about ninety seconds to bake the pizza."
    d = SentenceDraft("It takes about 90 seconds to bake the pizza.", ["M1"], evidence)
    assert verify_answer([d], {"M1": ev(transcript=evidence, ocr="")}).verdicts[0].supported


def test_a_spelled_out_wrong_number_is_caught_like_a_wrong_digit():
    evidence = "The bridge carries six lanes of traffic."
    d = SentenceDraft("The bridge carries eight lanes of traffic.", ["M1"], evidence)
    v = verify_answer([d], {"M1": ev(transcript=evidence, ocr="")}).verdicts[0]
    assert not v.supported and "numeric_mismatch" in v.issues


def test_percent_sign_and_percent_word_are_the_same_number():
    evidence = "Revenue grew 34% over last year."
    d = SentenceDraft("Revenue grew 34 percent over last year.", ["M1"], evidence)
    assert verify_answer([d], {"M1": ev(transcript=evidence, ocr="")}).verdicts[0].supported
