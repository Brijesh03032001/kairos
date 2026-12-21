"""Small, dependency-free statistics for evaluating a system that must know when to stay quiet.

Every number an eval prints should come with a sense of how much it can be trusted. With a few
dozen cases a bare "0.93" is mostly noise, so the helpers here make the uncertainty explicit:

    wilson_interval      95% interval for a proportion (right choice for small n and for 0%/100%)
    bootstrap_ci         percentile bootstrap interval for any statistic
    auroc                how well a score separates two classes (rank-based, ties handled)
    ece / reliability    is a stated confidence of 0.8 right ~80% of the time?
    risk_coverage        the selective-prediction curve: answer fewer questions, make fewer errors
    aurc                 area under that curve (lower is better)
    threshold_for_risk   the loosest confidence cut-off that keeps the error rate under a target

Pure Python on purpose: the CI image installs only the API's requirements, and these functions
are cheap enough for the dataset sizes involved.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. (0, 1) when there is no data."""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def rate_with_ci(successes: int, n: int) -> dict:
    """{'k', 'n', 'rate', 'lo', 'hi'} - the shape every report uses for a proportion."""
    lo, hi = wilson_interval(successes, n)
    return {"k": successes, "n": n, "rate": round(successes / n, 4) if n else None, "lo": round(lo, 4), "hi": round(hi, 4)}


def format_rate(entry: dict, digits: int = 0) -> str:
    """'87% [74-94] (k/n)' - compact enough for a table cell."""
    if not entry or not entry.get("n"):
        return "n/a"
    scale = 100
    return (
        f"{entry['rate'] * scale:.{digits}f}% "
        f"[{entry['lo'] * scale:.{digits}f}-{entry['hi'] * scale:.{digits}f}] ({entry['k']}/{entry['n']})"
    )


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = lambda xs: sum(xs) / len(xs),
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval. Deterministic for a given seed."""
    data = list(values)
    if not data:
        return 0.0, 0.0
    rng = random.Random(seed)
    stats = sorted(statistic([data[rng.randrange(len(data))] for _ in data]) for _ in range(n_boot))
    lo = stats[int((alpha / 2) * (n_boot - 1))]
    hi = stats[int((1 - alpha / 2) * (n_boot - 1))]
    return lo, hi


def auroc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """P(score of a random positive > score of a random negative); ties count one half.

    None when one class is missing (the metric is undefined, not zero).
    """
    pairs = sorted(zip(scores, labels))
    positives = sum(1 for _, y in pairs if y)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return None
    # Average ranks (1-based) over tied scores, then use the Mann-Whitney U identity.
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        average_rank = (i + j) / 2 + 1
        rank_sum += average_rank * sum(1 for k in range(i, j + 1) if pairs[k][1])
        i = j + 1
    u = rank_sum - positives * (positives + 1) / 2
    return u / (positives * negatives)


def reliability_bins(confidences: Sequence[float], correct: Sequence[bool], bins: int = 10) -> list[dict]:
    """Per-bin (mean confidence, accuracy, count): the data behind a reliability diagram."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [
            (c, ok)
            for c, ok in zip(confidences, correct)
            if (lo <= c < hi) or (b == bins - 1 and c == 1.0)
        ]
        if not members:
            out.append({"lo": lo, "hi": hi, "n": 0, "confidence": None, "accuracy": None})
            continue
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": len(members),
                "confidence": round(sum(c for c, _ in members) / len(members), 4),
                "accuracy": round(sum(1 for _, ok in members if ok) / len(members), 4),
            }
        )
    return out


def ece(confidences: Sequence[float], correct: Sequence[bool], bins: int = 10) -> Optional[float]:
    """Expected calibration error: mean |confidence - accuracy|, weighted by bin size."""
    total = len(confidences)
    if not total:
        return None
    error = 0.0
    for entry in reliability_bins(confidences, correct, bins):
        if entry["n"]:
            error += entry["n"] / total * abs(entry["confidence"] - entry["accuracy"])
    return round(error, 4)


def risk_coverage(confidences: Sequence[float], correct: Sequence[bool]) -> list[dict]:
    """Selective prediction: answer only the most confident k questions, for every k.

    ``risk`` is the error rate among the answered ones, ``coverage`` the share answered. A good
    confidence signal makes risk fall quickly as coverage shrinks. Ties are kept together so the
    curve does not depend on input order.
    """
    n = len(confidences)
    if not n:
        return []
    order = sorted(range(n), key=lambda i: -confidences[i])
    points: list[dict] = []
    errors = answered = 0
    i = 0
    while i < n:
        j = i
        while j < n and confidences[order[j]] == confidences[order[i]]:
            answered += 1
            errors += 0 if correct[order[j]] else 1
            j += 1
        points.append(
            {
                "threshold": confidences[order[i]],
                "coverage": round(answered / n, 4),
                "risk": round(errors / answered, 4),
                "answered": answered,
            }
        )
        i = j
    return points


def aurc(confidences: Sequence[float], correct: Sequence[bool]) -> Optional[float]:
    """Area under the risk-coverage curve (trapezoid over coverage). Lower is better."""
    curve = risk_coverage(confidences, correct)
    if not curve:
        return None
    area, prev_cov, prev_risk = 0.0, 0.0, curve[0]["risk"]
    for point in curve:
        area += (point["coverage"] - prev_cov) * (point["risk"] + prev_risk) / 2
        prev_cov, prev_risk = point["coverage"], point["risk"]
    return round(area, 4)


def threshold_for_risk(confidences: Sequence[float], correct: Sequence[bool], max_risk: float) -> Optional[dict]:
    """The loosest cut-off (largest coverage) whose empirical risk stays at or under ``max_risk``.

    This is an *empirical* guarantee on the evaluation set only; with a small set the upper
    bound on true risk is wider than ``max_risk`` (see ``rate_with_ci`` on the answered subset).
    """
    best = None
    for point in risk_coverage(confidences, correct):
        if point["risk"] <= max_risk:
            best = point
    return best
