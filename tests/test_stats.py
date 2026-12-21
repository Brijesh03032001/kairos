"""The statistics helpers behind every eval report, checked against hand-computed values."""

import pytest

from evals import stats


def test_wilson_interval_matches_reference_values():
    lo, hi = stats.wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)
    assert stats.wilson_interval(0, 10) == (0.0, pytest.approx(0.2775, abs=1e-4))
    assert stats.wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_wilson_interval_is_uninformative_without_data_and_rejects_nonsense():
    assert stats.wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson_interval(11, 10)


def test_interval_narrows_as_the_sample_grows():
    small = stats.wilson_interval(8, 10)
    large = stats.wilson_interval(800, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0]) / 4


def test_rate_with_ci_and_its_formatting():
    entry = stats.rate_with_ci(8, 10)
    assert entry == {"k": 8, "n": 10, "rate": 0.8, "lo": 0.4902, "hi": 0.9433}
    assert stats.format_rate(entry) == "80% [49-94] (8/10)"
    assert stats.format_rate(stats.rate_with_ci(0, 0)) == "n/a"


def test_bootstrap_interval_is_deterministic_and_brackets_the_mean():
    values = [1, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    lo, hi = stats.bootstrap_ci(values)
    assert (lo, hi) == stats.bootstrap_ci(values)
    assert lo <= 0.7 <= hi and 0.0 <= lo < hi <= 1.0
    assert stats.bootstrap_ci([]) == (0.0, 0.0)


def test_auroc_perfect_reversed_tied_and_undefined():
    assert stats.auroc([0.9, 0.8, 0.7, 0.1], [True, True, False, False]) == 1.0
    assert stats.auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert stats.auroc([0.5, 0.5], [True, False]) == 0.5
    assert stats.auroc([1, 2], [True, True]) is None


def test_auroc_counts_ties_as_half():
    # positives: 0.8, 0.5 ; negatives: 0.5, 0.2 -> pairs: (.8>.5) (.8>.2) (.5=.5 -> .5) (.5>.2) = 3.5 / 4
    assert stats.auroc([0.8, 0.5, 0.5, 0.2], [True, True, False, False]) == pytest.approx(0.875)


def test_ece_zero_when_confident_and_right_and_large_when_overconfident():
    assert stats.ece([1.0, 1.0, 0.0, 0.0], [True, True, False, False]) == 0.0
    assert stats.ece([0.9] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.4)
    assert stats.ece([], []) is None


def test_reliability_bins_put_confidence_one_in_the_last_bin():
    bins = stats.reliability_bins([1.0, 0.05], [True, False], bins=10)
    assert bins[-1]["n"] == 1 and bins[-1]["accuracy"] == 1.0
    assert bins[0]["n"] == 1 and bins[0]["accuracy"] == 0.0


CONF = [0.9, 0.8, 0.7, 0.6, 0.5]
RIGHT = [True, True, False, True, False]


def test_risk_coverage_curve_answers_the_most_confident_first():
    curve = stats.risk_coverage(CONF, RIGHT)
    assert [p["coverage"] for p in curve] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert [p["risk"] for p in curve] == [0.0, 0.0, 0.3333, 0.25, 0.4]


def test_risk_coverage_keeps_ties_together_and_ignores_input_order():
    a = stats.risk_coverage([0.8, 0.8, 0.2], [True, False, False])
    b = stats.risk_coverage([0.2, 0.8, 0.8], [False, False, True])
    assert a == b and [p["answered"] for p in a] == [2, 3]


def test_aurc_is_lower_for_a_better_confidence_signal():
    good = stats.aurc([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    bad = stats.aurc([0.9, 0.8, 0.2, 0.1], [False, False, True, True])
    assert good < bad and stats.aurc([], []) is None


def test_threshold_for_risk_returns_the_loosest_cutoff_under_the_target():
    assert stats.threshold_for_risk(CONF, RIGHT, 0.0)["threshold"] == 0.8
    assert stats.threshold_for_risk(CONF, RIGHT, 0.34)["threshold"] == 0.6
    assert stats.threshold_for_risk(CONF, [False] * 5, 0.0) is None
