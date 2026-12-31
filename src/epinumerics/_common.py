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


class ModelError(ValueError):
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


def real(x, name: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    except OverflowError:
        raise ValueError(f"{name} is too large.") from None


def count(x, name: str = "count") -> float:
    v = real(x, name)
    if v > 9e15:
        raise ValueError(f"{name} is too large.")
    if not v >= 0 or v != math.floor(v):
        raise ValueError(f"{name} must be a whole number, 0 or more.")
    return v


def inside(p, name: str) -> float:
    p = real(p, name)
    if not 0 < p < 1:
        raise ValueError(f"{name} must be above 0 and below 1.")
    return p


def positive(x, name: str) -> float:
    x = real(x, name)
    if not 0 < x < math.inf:
        raise ValueError(f"{name} must be above 0.")
    return x


def missing(x) -> bool:
    """None, NaN, NaT or pandas' NA."""
    return x is None or type(x).__name__ == "NAType" or bool(x != x)


def _sequence(v, name: str):
    if v is None or isinstance(v, (str, bytes, dict)) or not hasattr(v, "__iter__"):
        raise ValueError(f"{name} must be a list or column of values.")
    if np.ma.isMaskedArray(v) and np.ma.getmaskarray(v).any():
        raise ValueError(f"{name} has missing values. Remove those records first.")
    return v if hasattr(v, "__len__") else list(v)


def numbers(v, name: str) -> np.ndarray:
    v = _sequence(v, name)
    if getattr(getattr(v, "dtype", None), "kind", "") in ("m", "M", "c"):
        raise ValueError(f"{name} must be plain numbers. Turn dates and durations into days first, for example with .dt.days.")
    try:
        a = np.array(v, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must all be numbers. Remove missing values first.") from None
    if a.ndim != 1:
        raise ValueError(f"{name} must be a single list of numbers.")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must all be numbers. Remove missing values first.")
    return a


def flags(v, name: str) -> np.ndarray:
    """Yes/no values, as True/False or 1/0."""
    a = np.asarray(_sequence(v, name))
    if a.ndim != 1 or not all(not missing(x) and x in (0, 1) for x in a.tolist()):
        raise ValueError(f"{name} must be True/False or 1/0, with no missing values.")
    return a.astype(bool)


def labels(v, name: str) -> tuple[np.ndarray, list]:
    """Group names as positions in a list of the different names: sorted, or in their own order for ordered categories."""
    if hasattr(v, "dtype"):
        whole = np.asarray(v)
        if whole.ndim == 1 and whole.dtype.kind in "iub" and not hasattr(v, "cat"):  # the same answer as below, but quicker
            levels, code = np.unique(whole, return_inverse=True)
            return code.astype(int), levels.tolist()
    items = list(_sequence(v, name))
    if any(isinstance(x, (list, tuple, set, dict, np.ndarray)) for x in items):
        raise ValueError(f"{name} must be a single list of names.")
    items = [x.item() if isinstance(x, np.generic) else x for x in items]
    if any(map(missing, items)):
        raise ValueError(f"{name} has missing values. Remove those records first.")
    category = getattr(v, "cat", v)
    try:
        if getattr(category, "ordered", False):
            here = set(items)
            levels = [x for x in category.categories.tolist() if x in here]
        else:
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


def exponential(x: float) -> float:
    return math.exp(x) if x < 709 else math.inf


def log_limits(value: float, se: float) -> Estimate:
    if not 0 < value < math.inf:
        return Estimate(value, math.nan, math.nan)
    return Estimate(value, value * math.exp(-Z95 * se), value * math.exp(Z95 * se))


def ratio(top: float, bottom: float) -> float:
    return top / bottom if bottom else (math.inf if top else math.nan)
