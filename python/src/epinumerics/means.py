"""Describing and comparing measurements."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import stats

from ._common import Estimate, TestResult, chi_square_result, numbers, t_quantile


class Summary(NamedTuple):
    """Quartiles average the two neighbouring values when a cut falls between them, as Epi Info does. Mode is the smallest of any ties."""

    count: int
    sum: float
    mean: float
    variance: float
    standard_deviation: float
    minimum: float
    q1: float
    median: float
    q3: float
    maximum: float
    mode: float


class MeanDifference(NamedTuple):
    """First mean minus second."""

    difference: Estimate
    t: TestResult


class Anova(NamedTuple):
    between_squares: float
    between_df: float
    within_squares: float
    within_df: float
    f: float
    p_value: float


@dataclass(frozen=True)
class GroupComparison:
    """The two t-tests are None unless there are exactly two groups."""

    groups: tuple[Summary, ...]
    anova: Anova
    bartlett: TestResult
    kruskal_wallis: TestResult
    equal_variance: MeanDifference | None
    unequal_variance: MeanDifference | None


def describe(values) -> Summary:
    v = np.sort(numbers(values, "values"))
    n = len(v)
    if n == 0:
        raise ValueError("There is no data.")
    mean = v.mean()
    mean = v[0] if v[0] == v[-1] else mean + (v - mean).mean()  # identical values must give no spread at all, not a rounding error
    variance = float(((v - mean) ** 2).sum() / (n - 1)) if n > 1 else math.nan
    each, times = np.unique(v, return_counts=True)

    def cut(quarter: int) -> float:
        k = n * quarter
        return float(v[k // 4]) if k % 4 else float((v[k // 4 - 1] + v[k // 4]) / 2)

    return Summary(n, float(v.sum()), float(mean), variance, math.sqrt(variance), float(v[0]), cut(1), cut(2), cut(3), float(v[-1]), float(each[times.argmax()]))


def one_sample_t(values) -> TestResult:
    """Is the mean different from zero?"""
    s = describe(values)
    return _difference(s.mean, math.sqrt(s.variance / s.count), s.count - 1).t


def _difference(d: float, se: float, df: float) -> MeanDifference:
    if not (df > 0 and se > 0):
        return MeanDifference(Estimate(d, math.nan, math.nan), TestResult(math.nan, df, math.nan))
    half = t_quantile(0.025, df) * se
    return MeanDifference(Estimate(d, d - half, d + half), TestResult(d / se, float(df), float(2 * stats.t.sf(abs(d / se), df))))


def compare(groups) -> GroupComparison:
    """ANOVA, Bartlett's test for equal variances and Kruskal-Wallis, with t-tests when there are two groups.

    groups is a list of lists of measurements. The unequal-variance t-test uses the fractional Satterthwaite degrees
    of freedom directly. Epi Info interpolates between whole ones.
    """
    groups = [numbers(x, "groups") for x in groups]
    g = tuple(describe(x) for x in groups)
    k = len(g)
    if k < 2:
        raise ValueError("Needs at least two groups.")
    size, mean, variance = (np.array([getattr(s, f) for s in g], dtype=float) for f in ("count", "mean", "variance"))
    n = size.sum()
    if n <= k:
        raise ValueError("At least one group needs two or more values.")
    grand = float((size * mean).sum() / n) if (mean != mean[0]).any() else float(mean[0])
    between, within = float((size * (mean - grand) ** 2).sum()), float(((size - 1) * np.nan_to_num(variance)).sum())
    df_b, df_w = k - 1, float(n - k)
    pooled = within / df_w
    f = between / df_b / pooled if pooled else (math.inf if between else math.nan)
    bartlett = math.nan
    if (variance > 0).all():
        bartlett = (df_w * math.log(pooled) - ((size - 1) * np.log(variance)).sum()) / (1 + ((1 / (size - 1)).sum() - 1 / df_w) / (3 * (k - 1)))
    equal = unequal = None
    if k == 2:
        v0, v1 = (float(x) for x in variance / size)
        d = float(mean[0] - mean[1])
        equal = _difference(d, math.sqrt(pooled * (1 / size).sum()), df_w)
        spread = v0 * v0 / (size[0] - 1) + v1 * v1 / (size[1] - 1) if min(size) > 1 else 0
        unequal = _difference(d, math.sqrt(v0 + v1), float((v0 + v1) ** 2 / spread) if spread else math.nan)
    return GroupComparison(g, Anova(between, df_b, within, df_w, f, float(stats.f.sf(f, df_b, df_w))), chi_square_result(bartlett, df_b), kruskal_wallis(groups), equal, unequal)


def kruskal_wallis(groups) -> TestResult:
    """Kruskal-Wallis rank test, corrected for ties. With two groups this is the Mann-Whitney/Wilcoxon test."""
    groups = [numbers(g, "groups") for g in groups]
    if len(groups) < 2 or min(map(len, groups)) == 0:
        raise ValueError("Needs at least two groups with data.")
    everything = np.concatenate(groups)
    n = len(everything)
    ranks = stats.rankdata(everything) - (n + 1) / 2
    ties = np.unique(everything, return_counts=True)[1].astype(float)
    h = 12 / (n * (n + 1)) * sum(r.sum() ** 2 / len(r) for r in np.split(ranks, np.cumsum([len(g) for g in groups])[:-1]))
    spread = 1 - (ties**3 - ties).sum() / (float(n) ** 3 - n)
    return chi_square_result(h / spread if spread > 0 else math.nan, len(groups) - 1)
