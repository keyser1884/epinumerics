"""Frequencies, tables and means for stratified, clustered and weighted surveys."""
from __future__ import annotations

import math
import warnings
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from ._common import Estimate, exponential, flags, inside, labels, numbers, ratio, same_length, t_quantile


class SurveyDesign:
    """How a survey was sampled, one entry per record.

    Leave out strata if there was one, clusters if people were sampled singly, and weights if all were equal.
    To analyse a subgroup, don't delete the other records: the standard errors would be wrong. Keep every record in the
    design and give those outside the subgroup a weight of 0, or use the subgroup as rows or groups.
    """

    def __init__(self, records: int, *, strata=None, clusters=None, weights=None):
        if records < 1:
            raise ValueError("There is no data.")
        same_length(records, strata, clusters, weights)
        self.records = records
        self.weights = np.ones(records) if weights is None else numbers(weights, "weights")
        if (self.weights < 0).any():
            raise ValueError("Weights can't be negative.")
        h = np.zeros(records, dtype=int) if strata is None else labels(strata, "strata")[0]
        c = np.arange(records) if clusters is None else labels(clusters, "clusters")[0]
        pairs, self._cluster = np.unique(np.column_stack([h, c]), axis=0, return_inverse=True)
        self._cluster = self._cluster.reshape(-1)
        self._stratum_of, self._clusters_in = pairs[:, 0], np.bincount(pairs[:, 0])
        if self.single_cluster_strata and self.degrees_of_freedom > 0:
            warnings.warn(f"{self.single_cluster_strata} strata have only one cluster. They add nothing to the standard errors, which will be too small. Consider merging strata.", stacklevel=2)

    @property
    def degrees_of_freedom(self) -> int:
        """Clusters minus strata."""
        return len(self._stratum_of) - len(self._clusters_in)

    @property
    def single_cluster_strata(self) -> int:
        """Strata with one cluster. They add nothing to the variance, so if this isn't 0 the standard errors are too small."""
        return int((self._clusters_in == 1).sum())

    def _error(self, influence: np.ndarray) -> float:
        """Standard error from each record's influence on the estimate (Taylor linearisation, clusters sampled with replacement)."""
        q, size = np.bincount(self._cluster, influence), self._clusters_in
        gap = q - (np.bincount(self._stratum_of, q) / size)[self._stratum_of]
        return math.sqrt((np.bincount(self._stratum_of, gap**2) * np.where(size > 1, size / np.maximum(size - 1, 1), 0)).sum())

    def _multiplier(self, confidence: float) -> float:
        inside(confidence, "confidence")
        return t_quantile((1 - confidence) / 2, self.degrees_of_freedom) if self.degrees_of_freedom > 0 else math.nan


class SurveyCell(NamedTuple):
    """One cell. proportion is of its row, column_proportion of its column. design_effect compares the variance with a simple random sample."""

    row: object
    column: object
    count: int
    weighted_count: float
    proportion: Estimate
    standard_error: float
    logit_lower: float
    logit_upper: float
    column_proportion: float
    design_effect: float


class SurveyRatios(NamedTuple):
    """Exposed people compared with unexposed, for being ill. Undefined ratios are NaN and infinite ones are infinity."""

    odds_ratio: Estimate
    risk_ratio: Estimate
    risk_difference: Estimate
    log_odds_ratio_error: float
    log_risk_ratio_error: float
    risk_difference_error: float


class SurveyDifference(NamedTuple):
    """Mean of group minus mean of reference."""

    group: object
    reference: object
    difference: Estimate
    standard_error: float


class SurveyMean(NamedTuple):
    group: object
    count: int
    weighted_count: float
    mean: Estimate
    standard_error: float
    minimum: float
    maximum: float


def survey_frequencies(design: SurveyDesign, outcome, *, confidence: float = 0.95) -> tuple[SurveyCell, ...]:
    return survey_table(design, ["all"] * design.records, outcome, confidence=confidence)


def survey_table(design: SurveyDesign, rows, columns, *, confidence: float = 0.95) -> tuple[SurveyCell, ...]:
    """Cells in order of row then column. Rows with no weight are left out."""
    same_length(design.records, rows, columns)
    (r, row_names), (c, column_names) = labels(rows, "rows"), labels(columns, "columns")
    w, t, cells = design.weights, design._multiplier(confidence), []
    for i, row in enumerate(row_names):
        mine = r == i
        total, n = w[mine].sum(), int(mine.sum())
        if total == 0:
            continue
        for j, column in enumerate(column_names):
            here = mine & (c == j)
            weight, all_rows = float(w[here].sum()), w[c == j].sum()
            p = float(weight / total)
            se = design._error(np.where(mine, w / total * ((c == j) - p), 0))
            v = p * (1 - p)
            low = high = effect = math.nan
            if v > 0:
                logit, half = math.log(p / (1 - p)), t * se / v
                low, high = (float(expit(x)) for x in (logit - half, logit + half))
                effect = se * se / v * (n - 1)
            cells.append(SurveyCell(row, column, int(here.sum()), weight, Estimate(p, p - t * se, p + t * se), se,
                                    low, high, float(weight / all_rows) if all_rows else math.nan, effect))
    return tuple(cells)


def survey_ratios(design: SurveyDesign, exposed, ill, *, confidence: float = 0.95) -> SurveyRatios:
    """Odds ratio, risk ratio and risk difference. exposed and ill are True/False or 1/0 for each record."""
    x, y = flags(exposed, "exposed"), flags(ill, "ill")
    same_length(design.records, x, y)
    w, t, cell = design.weights, design._multiplier(confidence), 2 * ~x + ~y
    a, b, c_, d = (float(x) for x in np.bincount(cell, w, 4))
    n1, n0 = a + b, c_ + d
    if not (n1 and n0):
        raise ValueError("Exposed and unexposed people both need some weight.")
    r1, r0 = a / n1, c_ / n0

    def error(*u) -> float:
        return design._error(w * np.array(u)[cell])

    def limits(v: float, se: float) -> Estimate:
        return Estimate(v, v * exponential(-t * se), v * exponential(t * se)) if not math.isnan(se) else Estimate(v, math.nan, math.nan)

    odds_error = error(1 / a, -1 / b, -1 / c_, 1 / d) if a * b * c_ * d else math.nan
    risk_error = error(1 / a - 1 / n1, -1 / n1, 1 / n0 - 1 / c_, 1 / n0) if a * c_ else math.nan
    diff, se = r1 - r0, error((1 - r1) / n1, -r1 / n1, -(1 - r0) / n0, r0 / n0)
    return SurveyRatios(limits(ratio(a * d, b * c_), odds_error), limits(ratio(r1, r0), risk_error),
                        Estimate(diff, diff - t * se, diff + t * se), odds_error, risk_error, se)


def _means(design, values, groups, confidence):
    v = numbers(values, "values")
    same_length(design.records, v, groups)
    code, names = labels(["all"] * design.records if groups is None else groups, "groups")
    w, t, out, influences = design.weights, design._multiplier(confidence), [], []
    for g, name in enumerate(names):
        mine = code == g
        total = float(w[mine].sum())
        if total == 0:
            raise ValueError(f"Group {name!r} has no weight.")
        m = float(w[mine] @ v[mine] / total)
        influences.append(np.where(mine, w / total * (v - m), 0))
        se = design._error(influences[-1])
        out.append(SurveyMean(name, int(mine.sum()), total, Estimate(m, m - t * se, m + t * se), se, float(v[mine].min()), float(v[mine].max())))
    return tuple(out), influences, t


def survey_means(design: SurveyDesign, values, groups=None, *, confidence: float = 0.95) -> tuple[SurveyMean, ...]:
    """One mean per group, or one overall if there are no groups."""
    return _means(design, values, groups, confidence)[0]


def survey_mean_difference(design: SurveyDesign, values, groups, *, reference=None, confidence: float = 0.95) -> SurveyDifference:
    """The other group's mean minus the reference group's, allowing for both sharing clusters.

    reference is the first group in order unless given.
    """
    m, influence, t = _means(design, values, groups, confidence)
    if len(m) != 2:
        raise ValueError("Needs exactly two groups.")
    if reference is None:
        reference = m[0].group
    if reference not in (m[0].group, m[1].group):
        raise ValueError("No records are in the reference group.")
    base = int(m[1].group == reference)
    d, se = m[1 - base].mean.value - m[base].mean.value, design._error(influence[1 - base] - influence[base])
    return SurveyDifference(m[1 - base].group, m[base].group, Estimate(d, d - t * se, d + t * se), se)
