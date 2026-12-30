"""How many people a study needs."""
from __future__ import annotations

import math
from typing import NamedTuple

from scipy import stats

from ._common import count, inside, positive


class GroupSizes(NamedTuple):
    """first is cases or exposed; second is controls or unexposed."""

    first: int
    second: int

    @property
    def total(self) -> int:
        return self.first + self.second


class TwoGroupSampleSize(NamedTuple):
    """Three methods for the same question."""

    kelsey: GroupSizes
    fleiss: GroupSizes
    fleiss_corrected: GroupSizes


def two_groups(first: float, second: float, *, power: float = 0.8, ratio: float = 1, confidence: float = 0.95) -> TwoGroupSampleSize:
    """For unmatched case-control and cohort studies.

    first and second are the proportions to tell apart: exposure in cases and controls, or illness in exposed and
    unexposed. ratio is second-group people per first-group person.
    """
    for value, name in ((first, "first"), (second, "second"), (power, "power"), (confidence, "confidence")):
        inside(value, name)
    positive(ratio, "ratio")
    if first == second:
        raise ValueError("The two proportions must be different.")
    za, zb = stats.norm.isf((1 - confidence) / 2), stats.norm.isf(1 - power)
    p = (first + ratio * second) / (1 + ratio)
    pq, d = p * (1 - p), abs(first - second)
    kelsey = (za + zb) ** 2 * pq * (ratio + 1) / (d * d * ratio)
    root = za * math.sqrt((ratio + 1) * pq) + zb * math.sqrt(ratio * first * (1 - first) + second * (1 - second))
    fleiss = root**2 / (ratio * d * d)
    corrected = fleiss * (1 + math.sqrt(1 + 2 * (ratio + 1) / (fleiss * ratio * d))) ** 2 / 4
    return TwoGroupSampleSize(*(GroupSizes(math.ceil(n), math.ceil(n * ratio)) for n in (kelsey, fleiss, corrected)))


def population_survey(population: float, expected: float, margin: float, *, confidence: float = 0.95, design_effect: float = 1, clusters: int = 1) -> int:
    """People per cluster for a survey estimating a proportion to within margin.

    Multiply by the number of clusters for the total. Follows Epi Info in rounding to the nearest person before
    applying the design effect.
    """
    positive(population, "population"), positive(design_effect, "design_effect")
    for value, name in ((expected, "expected"), (margin, "margin"), (confidence, "confidence")):
        inside(value, name)
    if count(clusters, "clusters") < 1:
        raise ValueError("clusters must be 1 or more.")
    n = stats.norm.isf((1 - confidence) / 2) ** 2 * expected * (1 - expected) / margin**2
    return max(1, math.ceil(design_effect * round(n / (1 + n / population)) / clusters))


def proportion_from_odds_ratio(odds_ratio: float, second: float) -> float:
    """First-group proportion that gives this odds ratio against the second."""
    second, odds_ratio = inside(second, "second"), positive(odds_ratio, "odds_ratio")
    return second * odds_ratio / (1 + second * (odds_ratio - 1))


def odds_ratio_from_proportions(first: float, second: float) -> float:
    first, second = inside(first, "The first proportion"), inside(second, "The second proportion")
    return first * (1 - second) / (second * (1 - first))


def risk_ratio_from_odds_ratio(odds_ratio: float, second: float) -> float:
    return proportion_from_odds_ratio(odds_ratio, second) / second


def odds_ratio_from_risk_ratio(risk_ratio: float, second: float) -> float:
    return odds_ratio_from_proportions(positive(risk_ratio, "risk_ratio") * second, second)
