"""Survival curves, tests between groups, and Cox regression.

Someone censored at the same time as an event still counts as at risk for it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ._common import TestResult, TooLargeError, chi_square_result, flags, frequencies, labels, numbers, same_length
from .regression import RatioModel, _design, _fit, _inverse


class SurvivalPoint(NamedTuple):
    """Survival just after a time at which something happened, with Greenwood's standard error. The error is NaN once survival reaches 0."""

    time: float
    at_risk: float
    events: float
    censored: float
    survival: float
    standard_error: float


class SurvivalCurve(NamedTuple):
    """median is the first time survival is one half or less, or NaN if it never gets there."""

    group: object
    points: tuple[SurvivalPoint, ...]
    median: float


@dataclass(frozen=True)
class SurvivalComparison:
    """wilcoxon is the Gehan-Breslow version, which gives early events more weight."""

    curves: tuple[SurvivalCurve, ...]
    log_rank: TestResult
    wilcoxon: TestResult


def _checked(time, happened, weights):
    t, e = numbers(time, "time"), flags(happened, "happened")
    same_length(len(t), e)
    if len(t) == 0:
        raise ValueError("There is no data.")
    if (t < 0).any():
        raise ValueError("Times can't be negative.")
    return t, e, frequencies(weights, len(t))


def kaplan_meier(time, happened, groups=None, *, weights=None) -> tuple[SurvivalCurve, ...]:
    """One curve per group. happened is True for an event and False for someone censored. Weights are counts of identical records."""
    t, e, w = _checked(time, happened, weights)
    same_length(len(t), groups)
    code, names = labels(["all"] * len(t) if groups is None else groups, "groups")
    curves = []
    for g, name in enumerate(names):
        mine = code == g
        times, at = np.unique(t[mine], return_inverse=True)
        leaving, events = np.bincount(at, w[mine]), np.bincount(at, w[mine] * e[mine])
        risk = leaving[::-1].cumsum()[::-1]
        survival = np.cumprod(1 - events / risk)
        with np.errstate(divide="ignore", invalid="ignore"):
            error = survival * np.sqrt(np.cumsum(events / (risk * (risk - events))))
        half = np.flatnonzero(survival <= 0.5 + 1e-12)
        points = tuple(SurvivalPoint(*map(float, row)) for row in zip(times, risk, events, leaving - events, survival, error))
        curves.append(SurvivalCurve(name, points, float(times[half[0]]) if len(half) else math.nan))
    return tuple(curves)


def compare_survival(time, happened, groups, *, weights=None) -> SurvivalComparison:
    """Do the groups' survival curves differ? Weights are counts of identical records.

    Groups with nobody left by the first event are left out of the tests.
    """
    t, e, w = _checked(time, happened, weights)
    same_length(len(t), groups)
    code, names = labels(groups, "groups")
    k = len(names)
    if k < 2:
        raise ValueError("Needs at least two groups.")
    if not e.any():
        raise ValueError("There are no events.")
    times, at = np.unique(t, return_inverse=True)
    leaving, events = np.zeros((len(times), k)), np.zeros((len(times), k))
    np.add.at(leaving, (at, code), w)
    np.add.at(events, (at, code), w * e)
    risk = leaving[::-1].cumsum(0)[::-1]
    use = events.sum(1) > 0
    risk, events = risk[use], events[use]
    seen = risk.sum(0) > 0  # a group that had all left before the first event can't be compared
    risk, events, k = risk[:, seen], events[:, seen], int(seen.sum())
    if k < 2:
        raise ValueError("Needs at least two groups with people still followed when events happened.")
    n, m = risk.sum(1), events.sum(1)
    dev = (events - risk * (m / n)[:, None])[:, :-1]
    share = risk[:, :-1] / n[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(n > 1, m * (n - m) / (n - 1), 0)

    def test(weight) -> TestResult:
        d, s = weight @ dev, scale * weight**2
        return chi_square_result(d @ _inverse(np.diag(s @ share) - (share.T * s) @ share) @ d, k - 1)

    return SurvivalComparison(kaplan_meier(time, happened, groups, weights=weights), test(np.ones(len(n))), test(n))


def cox(time, happened, terms, *, strata=None, weights=None, start=None, ties: str = "breslow", confidence: float = 0.95) -> RatioModel:
    """Cox regression, giving hazard ratios.

    strata lets groups have their own baseline. For something that changes over time, give each person one record per
    stretch of time, with start saying when it began. ties is "breslow", as in Epi Info, or "efron".
    Weights are counts of identical records. Don't use survey sampling weights: the limits would be far too narrow.
    """
    t, e, w = _checked(time, happened, weights)
    n = len(t)
    if ties not in ("breslow", "efron"):
        raise ValueError('ties must be "breslow" or "efron".')
    if not e.any():
        raise ValueError("There are no events.")
    # Efron's method takes tied events one at a time, so with weights it needs to know how many there were
    people = np.ones(n)
    if ties == "efron":
        people = w
        if (people != np.rint(people)).any():
            raise ValueError('Weights must be whole numbers with ties="efron".')
        if people[e].sum() > 10_000_000:
            raise TooLargeError('There are too many events for ties="efron". Use "breslow".')
    same_length(n, strata, start)
    begin = None if start is None else numbers(start, "start")
    if begin is not None and not (begin < t).all():
        raise ValueError("Every start must be before its end.")
    x, names = _design(terms, n, False)
    x = np.where(x.min(0) == x.max(0), 0, x - x.mean(0))
    code, levels = labels([0] * n if strata is None else strata, "strata")
    p = len(names)

    # For each stratum: who has events, and where each event time falls in the records ordered by end and by start
    plan = []
    for g in range(len(levels)):
        mine = np.flatnonzero(code == g)
        died = mine[e[mine]]
        if not len(died):
            continue
        out = mine[np.argsort(-t[mine], kind="stable")]
        times, at = np.unique(t[died], return_inverse=True)
        def at_risk(when, mine=mine):
            return mine[(t[mine] >= when) & (begin[mine] < when)]

        risk = [(1, out, np.searchsorted(-t[out], -times, side="right"))]  # still followed at that time
        if begin is not None:
            late = mine[np.argsort(-begin[mine], kind="stable")]
            risk.append((-1, late, np.searchsorted(-begin[late], -times, side="right")))  # not started before it
        number = np.bincount(at, people[died]).astype(np.intp)
        which = np.repeat(np.arange(len(times)), number)
        order = np.arange(len(which)) - np.repeat(np.cumsum(number) - number, number)
        fraction = order / number[which] if ties == "efron" else np.zeros(len(which))
        plan.append((died, at, times, at_risk, risk, which, fraction, np.bincount(at, w[died])[which] / number[which]))

    def f(b):
        score = x @ b
        top = score.max()
        r = w * np.exp(score - top)

        weighted = r[:, None] * x
        log, u, info = 0.0, np.zeros(p), np.zeros((p, p))
        for died, at, times, at_risk, risk, which, fraction, share in plan:
            scale, direct = np.zeros(len(times)), {}

            def sums(columns, own):
                """Totals over those at risk at each event, taking away a share of the tied events for Efron's method."""
                total = np.zeros((len(times), columns.shape[1]))
                for sign, order, upto in risk:
                    total += sign * np.vstack([np.zeros(columns.shape[1]), columns[order].cumsum(0)])[upto]
                for i, (who, share_of, dying) in direct.items():
                    total[i] = own(share_of, who).sum(0)
                if ties == "breslow":
                    return total[which]
                tied = np.zeros_like(total)
                np.add.at(tied, at, columns[died])
                for i, (who, share_of, dying) in direct.items():
                    tied[i] = own(share_of, who)[dying].sum(0)
                return total[which] - fraction[:, None] * tied[which]

            if begin is not None:
                # Where nearly everything added was then taken away, rounding swamps what's left, so add up those at risk directly
                added, gone = (np.concatenate([[0.0], r[order].cumsum()])[upto] for _, order, upto in risk)
                for i in np.flatnonzero(~(added - gone > 1e-6 * added)):
                    who = at_risk(times[i])
                    scale[i] = score[who].max() - top
                    direct[i] = who, w[who] * np.exp(score[who] - top - scale[i]), np.isin(who, died[at == i])
            s0 = sums(r[:, None], lambda q, who: q[:, None])
            mean = sums(weighted, lambda q, who: q[:, None] * x[who]) / s0
            log += float(w[died] @ (score[died] - top) - share @ (np.log(s0[:, 0]) + scale[which]))
            u += w[died] @ x[died] - share @ mean
            spread = np.zeros((p, p))
            for j in range(p):  # one variable at a time, so memory grows with the number of variables and not its square
                spread[j, j:] = share @ (sums(weighted[:, j:] * x[:, j:j + 1], lambda q, who, j=j: (q * x[who, j])[:, None] * x[who, j:]) / s0)
            info += np.triu(spread) + np.triu(spread, 1).T - (mean.T * share) @ mean
        return log, u, info

    return _fit(names, np.zeros(p), f, None, confidence)
