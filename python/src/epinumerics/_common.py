from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import stats

Z95 = 1.96
"""Epi Info's rounded value for 95% limits, kept so results match older reports."""


class Estimate(NamedTuple):
    """An estimate with its confidence limits. NaN means undefined; infinity means infinite."""

    value: float
    lower: float
    upper: float


class TestResult(NamedTuple):
    """A test statistic, its degrees of freedom and its p-value."""

    statistic: float
    df: float
    p_value: float


class ModelError(Exception):
    """A model has no usable answer: too much overlap between variables, perfect prediction, or no convergence."""


class TooLargeError(ValueError):
    """A table is too large for an exact method."""


def chi_square_result(x: float, df: float = 1) -> TestResult:
    return TestResult(float(x), float(df), float(stats.chi2.sf(x, df)))


def t_quantile(tail: float, df: float) -> float:
    """The t value with this much probability above it."""
    t = float(stats.t.isf(tail, df))
    # One Newton step, because SciPy before 1.12 is only good to about 9 figures here
    return t + float((stats.t.sf(t, df) - tail) / stats.t.pdf(t, df))


def count(x, name: str = "count") -> float:
    v = float(x)
    if not (0 <= v <= 9e15) or v != math.floor(v):
        raise ValueError(f"{name} must be a whole number, 0 or more.")
    return v


def inside(p, name: str) -> float:
    if not 0 < p < 1:
        raise ValueError(f"{name} must be above 0 and below 1.")
    return float(p)


def positive(x, name: str) -> float:
    if not 0 < x < math.inf:
        raise ValueError(f"{name} must be above 0.")
    return float(x)


def missing(x) -> bool:
    """None, NaN, NaT or pandas' NA."""
    return x is None or type(x).__name__ == "NAType" or bool(x != x)


def numbers(v, name: str) -> np.ndarray:
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must all be numbers. Remove missing values first.") from None
    if a.ndim != 1:
        raise ValueError(f"{name} must be a single list of numbers.")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must all be numbers. Remove missing values first.")
    return a


def flags(v, name: str) -> np.ndarray:
    """Yes/no values, as True/False or 1/0."""
    a = np.asarray(v)
    if a.ndim != 1 or not all(not missing(x) and x in (0, 1) for x in a.tolist()):
        raise ValueError(f"{name} must be True/False or 1/0, with no missing values.")
    return a.astype(bool)


def labels(v, name: str) -> tuple[np.ndarray, list]:
    """Group names as positions in a sorted list of the different names."""
    items = np.asarray(v, dtype=object).tolist()
    if any(map(missing, items)):
        raise ValueError(f"{name} has missing values. Remove those records first.")
    try:
        levels = sorted(set(items))
    except TypeError:
        levels = sorted(set(items), key=str)
    where = {x: i for i, x in enumerate(levels)}
    return np.array([where[x] for x in items], dtype=int), levels


def same_length(n: int, *lists) -> None:
    if any(x is not None and len(x) != n for x in lists):
        raise ValueError("Every list needs one entry per record.")


def frequencies(w, n: int) -> np.ndarray:
    if w is None:
        return np.ones(n)
    w = numbers(w, "weights")
    if len(w) != n or not (w > 0).all():
        raise ValueError("Every record needs a weight above 0.")
    return w


def log_limits(value: float, se: float) -> Estimate:
    if not 0 < value < math.inf:
        return Estimate(value, math.nan, math.nan)
    return Estimate(value, value * math.exp(-Z95 * se), value * math.exp(Z95 * se))


def ratio(top: float, bottom: float) -> float:
    return top / bottom if bottom else (math.inf if top else math.nan)
