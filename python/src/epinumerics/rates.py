"""Binomial and Poisson probabilities, and confidence limits for proportions."""
from __future__ import annotations

import math
from typing import NamedTuple

from scipy import stats

from ._common import Z95, Estimate, count, inside, positive, real


class CountProbabilities(NamedTuple):
    """Tail probabilities around an observed count. two_tail is twice the smaller of at_most and at_least."""

    below: float
    at_most: float
    exactly: float
    at_least: float
    above: float
    two_tail: float


def _tails(d, x: float) -> CountProbabilities:
    at_most, at_least = float(d.cdf(x)), float(d.sf(x - 1))
    return CountProbabilities(float(d.cdf(x - 1)), at_most, float(d.pmf(x)), at_least, float(d.sf(x)), min(1.0, 2 * min(at_most, at_least)))


def binomial(observed, n, p) -> CountProbabilities:
    """Chance of the observed count out of n when the expected proportion is p."""
    x, n = count(observed, "observed"), count(n, "n")
    p = real(p, "p")
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1.")
    if x > n:
        raise ValueError("observed can't be more than n.")
    return _tails(stats.binom(n, p), x)


def poisson(observed, expected) -> CountProbabilities:
    """Chance of the observed count when the expected count is known."""
    expected = real(expected, "expected")
    if not 0 <= expected < math.inf:
        raise ValueError("expected must be 0 or more.")
    return _tails(stats.poisson(expected), count(observed, "observed"))


def _share(x, n) -> tuple[float, float]:
    x, n = count(x, "count"), positive(count(n, "n"), "n")
    if x > n:
        raise ValueError("The count can't be more than the total.")
    return x, n


def exact_proportion(x, n, *, confidence: float = 0.95) -> Estimate:
    """Exact (Clopper-Pearson) limits."""
    x, n = _share(x, n)
    tail = (1 - inside(confidence, "confidence")) / 2
    return Estimate(x / n, float(stats.beta.ppf(tail, x, n - x + 1)) if x else 0.0, float(stats.beta.isf(tail, x + 1, n - x)) if x < n else 1.0)


def wilson_proportion(x, n) -> Estimate:
    """Wilson limits, with z = 1.96 as Epi Info uses."""
    x, n = _share(x, n)
    p, z2 = x / n, Z95 * Z95
    mid, half, scale = p + z2 / (2 * n), Z95 * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n), 1 + z2 / n
    return Estimate(p, max(0.0, (mid - half) / scale), min(1.0, (mid + half) / scale))


def fleiss_proportion(x, n) -> Estimate:
    """Fleiss quadratic limits, which are Wilson limits with a continuity correction (z = 1.96)."""
    x, n = _share(x, n)
    p, z2 = x / n, Z95 * Z95
    q, mid, scale = 1 - p, 2 * n * p + z2, 2 * (n + z2)
    lower = max(0.0, (mid - 1 - Z95 * math.sqrt(z2 - (2 + 1 / n) + 4 * p * (n * q + 1))) / scale) if x else 0.0
    upper = min(1.0, (mid + 1 + Z95 * math.sqrt(z2 + (2 - 1 / n) + 4 * p * (n * q - 1))) / scale) if x < n else 1.0
    return Estimate(p, lower, upper)


def frequency_limits(x, n) -> Estimate:
    """The limits Epi Info shows for frequencies: exact below a total of 300, Wilson from there up."""
    x, n = _share(x, n)
    return exact_proportion(x, n) if n < 300 or x == n else wilson_proportion(x, n)
