"""Linear, logistic, matched logistic and log-binomial regression, and correlation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import stats
from scipy.special import expit

from ._common import Estimate, ModelError, TestResult, TooLargeError, exponential, flags, frequencies, inside, labels, numbers, same_length, t_quantile

CONSTANT = "CONSTANT"


@dataclass(frozen=True, eq=False)
class Term:
    """One variable in a model, as one or more numeric columns. Make one with numeric, categorical or interaction."""

    names: tuple[str, ...]
    columns: np.ndarray


def numeric(name: str, values) -> Term:
    return Term((name,), numbers(values, name)[:, None])


def categorical(name: str, values, reference=None) -> Term:
    """A 0/1 column for each level except the reference, which is the first in order unless given."""
    codes, levels = labels(values, name)
    if len(levels) < 2:
        raise ValueError(f"{name} needs at least two levels.")
    if reference is None:
        reference = levels[0]
    if reference not in levels:
        raise ValueError(f"{name} has no records with the reference level {reference!r}.")
    keep = [i for i, level in enumerate(levels) if level != reference]
    return Term(tuple(f"{name} ({levels[i]}/{reference})" for i in keep), (codes[:, None] == keep).astype(float))


def interaction(a: Term, b: Term) -> Term:
    """Products of every pair of columns."""
    same_length(len(a.columns), b.columns)
    return Term(tuple(f"{x} * {y}" for x in a.names for y in b.names), (a.columns[:, :, None] * b.columns[:, None, :]).reshape(len(a.columns), -1))


class Coefficient(NamedTuple):
    """One line of a fitted model. test is F for linear regression and z for the others."""

    name: str
    value: Estimate
    standard_error: float
    test: TestResult


@dataclass(frozen=True, eq=False)
class LinearModel:
    coefficients: tuple[Coefficient, ...]
    covariance: np.ndarray
    r_squared: float
    residual_df: float
    residual_squares: float
    model_squares: float
    f: TestResult


@dataclass(frozen=True, eq=False)
class RatioModel:
    """A model fitted by maximum likelihood.

    Coefficients are on the log scale; ratios gives odds, risk or hazard ratios. score and likelihood_ratio test all
    the variables together.
    """

    coefficients: tuple[Coefficient, ...]
    covariance: np.ndarray
    log_likelihood: float
    score: TestResult
    likelihood_ratio: TestResult
    iterations: int

    @property
    def ratios(self) -> dict[str, Estimate]:
        """One ratio per variable, leaving out the constant."""
        return {c.name: Estimate(*map(exponential, c.value)) for c in self.coefficients if c.name != CONSTANT}

    def combine(self, weights, *, confidence: float = 0.95) -> Estimate:
        """The ratio for a change across several coefficients at once, one weight for each.

        With an interaction, for example, the ratio for A when B is 10 has weight 1 on A and 10 on A * B.
        """
        w = numbers(weights, "weights")
        if len(w) != len(self.coefficients):
            raise ValueError("Needs one weight per coefficient.")
        b = float(w @ [c.value.value for c in self.coefficients])
        half = float(stats.norm.isf((1 - inside(confidence, "confidence")) / 2)) * math.sqrt(w @ self.covariance @ w)
        return Estimate(exponential(b), exponential(b - half), exponential(b + half))


def _design(terms, n: int, constant: bool) -> tuple[np.ndarray, tuple[str, ...]]:
    """Columns of the model, with the constant last as in Epi Info."""
    terms = [terms] if isinstance(terms, Term) else list(terms)
    if not all(isinstance(t, Term) for t in terms):
        raise ValueError("Make each variable with numeric, categorical or interaction, such as numeric('age', ages).")
    same_length(n, *(t.columns for t in terms))
    names = tuple(name for t in terms for name in t.names) + ((CONSTANT,) if constant else ())
    if not names:
        raise ValueError("The model has no variables.")
    if len(set(names)) < len(names) or CONSTANT in names[:len(names) - constant]:
        raise ValueError(f"Every variable needs a different name, and none can be called {CONSTANT}.")
    return np.column_stack([*(t.columns for t in terms), *([np.ones(n)] if constant else [])]), names


def _centred(x: np.ndarray, w: np.ndarray, constant: bool) -> tuple[np.ndarray, np.ndarray]:
    """Columns measured from their means, and the matrix that turns coefficients fitted to them back to the original origin."""
    back = np.eye(x.shape[1])
    if not constant:
        return x, back
    # A column that never changes must become exactly 0, not a rounding error
    centre = np.where(x[:, :-1].min(0) == x[:, :-1].max(0), x[0, :-1], w @ x[:, :-1] / w.sum())
    back[-1, :-1] = -centre
    return np.column_stack([x[:, :-1] - centre, x[:, -1]]), back


def _inverse(m: np.ndarray) -> np.ndarray:
    """Inverse of a symmetric positive definite matrix, scaled so units of measurement don't matter."""
    d = np.diag(m)
    if not (np.isfinite(m).all() and (d > 0).all()):
        raise ModelError("The model can't be fitted. A variable may never change, or may predict the outcome perfectly.")
    scale = 1 / np.sqrt(d)
    try:
        L = np.linalg.cholesky(m * np.outer(scale, scale))
    except np.linalg.LinAlgError:
        L = np.zeros((1, 1))
    if not (np.diag(L) ** 2 > 1e-11).all():
        raise ModelError("The model can't be fitted because one variable can be worked out from the others.")
    half = np.linalg.solve(L, np.diag(scale))
    return half.T @ half


def linear(outcome, terms, *, weights=None, constant: bool = True, confidence: float = 0.95) -> LinearModel:
    """Least squares. Weights are frequencies: a weight of 3 is the same as three identical records."""
    y = numbers(outcome, "outcome")
    n = len(y)
    x, names = _design(terms, n, constant)
    w = frequencies(weights, n)
    p, total = len(names), w.sum()
    df = float(total - p)
    if not df > 0:
        raise ModelError("There are too few records for this many variables.")
    # Centring first keeps accuracy when values are far from 0
    z, back = _centred(x, w, constant)
    mean = (float(y[0]) if y.min() == y.max() else float(w @ y / total)) if constant else 0.0
    e = y - mean
    inv = _inverse((z.T * w) @ z)
    b = inv @ (z.T @ (w * e))
    sst, sse = float(w @ e**2), float(w @ (e - z @ b) ** 2)
    if constant:  # back to the original origin
        b, inv = back @ b, back @ inv @ back.T
        b[-1] += mean
    mse, df_m = sse / df, p - 1 if constant else p
    cov, t = inv * mse, t_quantile((1 - inside(confidence, "confidence")) / 2, df)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = float(np.float64(sst - sse) / df_m / mse)
        se = np.sqrt(np.diag(cov))
        coefficients = tuple(Coefficient(name, Estimate(float(v), float(v - t * s), float(v + t * s)), float(s), TestResult(float((v / s) ** 2), 1.0, float(2 * stats.t.sf(abs(v / s), df)))) for name, v, s in zip(names, b, se))
        return LinearModel(coefficients, cov, float(1 - np.float64(sse) / sst), df, sse, sst - sse, TestResult(f, float(df_m), float(stats.f.sf(f, df_m, df))))


class Correlation(NamedTuple):
    r: float
    t: TestResult


def pearson(x, y) -> Correlation:
    x, y = numbers(x, "x"), numbers(y, "y")
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("Needs at least three pairs.")
    a, b = (v - (v[0] if v.min() == v.max() else v.mean()) for v in (x, y))
    df = len(x) - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.clip(a @ b / np.sqrt((a @ a) * (b @ b)), -1, 1)
        t = r * np.sqrt(df / ((1 - r) * (1 + r)))
    return Correlation(float(r), TestResult(float(t), float(df), float(2 * stats.t.sf(abs(t), df))))


def spearman(x, y) -> Correlation:
    """Pearson's correlation of the ranks, with ties sharing their average rank."""
    return pearson(stats.rankdata(numbers(x, "x")), stats.rankdata(numbers(y, "y")))


def _fit(names, start, f, empty, confidence: float, back=None, bounded: bool = False) -> RatioModel:
    """Newton's method, halving any step that doesn't improve the fit. f(b) gives log-likelihood, score and information.

    back turns the fitted coefficients into the ones to report. bounded says the best fit can lie on a limit.
    """
    z = float(stats.norm.isf((1 - inside(confidence, "confidence")) / 2))
    p = len(names)
    free = p if empty is None else p - 1
    with np.errstate(all="ignore"):
        null = score = math.nan
        if free:
            null, u, info = f(np.zeros(p) if empty is None else empty)
            score = float(u @ _inverse(info) @ u)
        b = np.array(start, dtype=float)
        log, u, info = f(b)
        if not math.isfinite(log):
            raise ModelError("The model can't be started from this data.")
        cov = _inverse(info)
        first, iteration = np.diag(cov), 0

        def attempt(trial):
            """The fit at trial, or None if it's worse than the present one or can't be worked with."""
            result = f(trial)
            if not result[0] >= log - 1e-13 * abs(log):
                return None
            try:
                return (*result, _inverse(result[2]))
            except ModelError:
                return None

        while True:
            step = cov @ u
            gain = float(step @ u)
            if gain < 1e-18 * (1 + abs(log)):
                # Nothing left to gain, yet still travelling or with no information left: the best answer is infinitely far away
                if (abs(step) > 1e-4 * (1 + abs(b))).any():
                    raise ModelError("A variable predicts the outcome perfectly, so its ratio is infinite or zero.")
                last = attempt(b + step)
                if last is not None:
                    b, (log, u, info, cov) = b + step, last
                break
            iteration += 1
            if iteration > 100:
                raise ModelError("The model didn't settle on an answer. A variable may predict the outcome perfectly.")
            for half in range(50):
                trial = b + step / 2**half
                better = attempt(trial)
                if better is not None:
                    break
            if better is None or (trial == b).all():
                # No step helps. That is the answer if there was nothing but rounding left to gain
                if gain > 1e-8 * (1 + abs(log)):
                    raise ModelError("The best fit has a risk of 100% for someone, so the risk ratios can't be estimated this way." if bounded else
                                     "The model didn't settle on an answer. A variable may predict the outcome perfectly.")
                break
            b, (log, u, info, cov) = trial, better
        if (np.diag(cov) > 1e9 * first).any():
            raise ModelError("A variable predicts the outcome perfectly, so its ratio is infinite or zero.")
        if bounded and u @ cov @ u > 1e-8:
            raise ModelError("The best fit has a risk of 100% for someone, so the risk ratios can't be estimated this way.")
    if back is not None:
        b, cov = back @ b, back @ cov @ back.T
    se = np.sqrt(np.diag(cov))
    coefficients = tuple(Coefficient(name, Estimate(float(v), float(v - z * s), float(v + z * s)), float(s), TestResult(float(v / s), math.nan, float(2 * stats.norm.sf(abs(v / s))))) for name, v, s in zip(names, b, se))

    def overall(x: float) -> TestResult:
        return TestResult(float(x), float(free), float(stats.chi2.sf(max(x, 0), free)) if free else math.nan)

    return RatioModel(coefficients, cov, float(log), overall(score), overall(2 * (log - null)), iteration)


def _cases(outcome) -> np.ndarray:
    y = flags(outcome, "outcome")
    if y.all() or not y.any():
        raise ValueError("Needs records both with and without the outcome.")
    return y


def logistic(outcome, terms, *, weights=None, constant: bool = True, confidence: float = 0.95) -> RatioModel:
    """Unmatched logistic regression, giving odds ratios.

    Weights are counts of identical records. Don't use survey sampling weights: the limits would be far too narrow.
    """
    y = _cases(outcome)
    x, names = _design(terms, len(y), constant)
    w = frequencies(weights, len(y))
    x, back = _centred(x, w, constant)
    start = np.zeros(len(names))
    if constant:
        start[-1] = math.log(w[y].sum() / w[~y].sum())
    sign = np.where(y, 1.0, -1.0)

    def f(b):
        e = x @ b
        miss = expit(-sign * e)
        return -float(w @ np.logaddexp(0, -sign * e)), x.T @ (w * sign * miss), (x.T * (w * expit(e) * expit(-e))) @ x

    return _fit(names, start, f, start if constant else None, confidence, back)


def log_binomial(outcome, terms, *, weights=None, confidence: float = 0.95) -> RatioModel:
    """Log-binomial regression, giving risk ratios.

    Fitted probabilities can't go above 1. Where the best fit lies on that limit there is no usual standard error, and
    this raises ModelError.

    Weights are counts of identical records. Don't use survey sampling weights: the limits would be far too narrow.
    """
    y = _cases(outcome)
    x, names = _design(terms, len(y), True)
    w = frequencies(weights, len(y))
    x, back = _centred(x, w, True)
    start = np.zeros(len(names))
    start[-1] = math.log(w[y].sum() / w.sum())

    def f(b):
        e = x @ b
        if (e >= 0).any():
            return math.nan, None, None
        q = np.exp(e)
        odds = np.where(y, 0, q / -np.expm1(e))
        return float(w @ np.where(y, e, np.log1p(-q))), x.T @ (w * np.where(y, 1, -odds)), (x.T * (w * odds / -np.expm1(e))) @ x

    return _fit(names, start, f, start, confidence, back, bounded=True)


def matched(outcome, terms, sets, *, confidence: float = 0.95) -> RatioModel:
    """Logistic regression for matched sets, conditioning on the number of cases in each.

    Any number of cases and controls per set is handled exactly. Sets that are all cases or all controls say nothing
    about the odds ratios and are left out.
    """
    y = flags(outcome, "outcome")
    codes, _ = labels(sets, "sets")
    same_length(len(y), codes)
    x, names = _design(terms, len(y), False)
    if len(y):
        x = x - x.mean(0)
    p = len(names)
    # Sets of the same size with the same number of cases are worked out together
    order = np.lexsort((~y, codes))  # cases first in each set
    size, cases = np.bincount(codes), np.bincount(codes, y).astype(np.intp)
    first = np.cumsum(size) - size
    says = (cases > 0) & (cases < size)
    if not says.any():
        raise ValueError("No matched set has both a case and a control.")
    if (size[says] * np.minimum(cases, size - cases)[says].astype(float)).sum() * (1 + p + p * p) > 1e9:
        raise TooLargeError("The matched sets are too large. For sets this size, logistic with the set as a categorical variable gives nearly the same answer.")
    batches = []
    for m, d in np.unique(np.column_stack([size, cases])[says], axis=0).tolist():
        starts = first[says & (size == m) & (cases == d)]
        together = max(1, 10_000_000 // (m * (d + 1) * (1 + p) ** 2))
        batches += [(order[starts[i:i + together, None] + np.arange(m)], m, d) for i in range(0, len(starts), together)]

    def f(b):
        log, u, info = 0.0, np.zeros(p), np.zeros((p, p))
        for who, m, d in batches:
            z = x[who]
            e = z @ b
            log += float(e[:, :d].sum())
            u += z[:, :d].sum((0, 1))
            # Choosing the cases is the same as choosing the controls with every sign reversed, so work with whichever are fewer
            if d > m - d:
                log -= float(e.sum())
                u -= z.sum((0, 1))
                z, e, d = -z, -e, m - d
            top = np.partition(e, m - d, axis=1)[:, m - d:].mean(1)
            log -= d * float(top.sum())
            e = np.exp(e - top[:, None])  # so the likeliest way of picking d people has weight 1, however extreme the values
            # s[:, k] sums over every way of picking k people; s1 and s2 are its first and second derivatives
            sets = len(z)
            s, s1, s2 = np.zeros((sets, d + 1)), np.zeros((sets, d + 1, p)), np.zeros((sets, d + 1, p, p))
            s[:, 0] = 1
            for i in range(m):
                low, high = max(0, d - m + i), min(i + 1, d)  # the rest can't affect the answer
                t, v = e[:, i, None], z[:, i, None]
                a, a1, a2 = s[:, low:high], s1[:, low:high], s2[:, low:high]
                cross = a1[..., None] * v[..., None, :]
                s2[:, low + 1:high + 1] += t[..., None, None] * (a2 + cross + cross.swapaxes(2, 3) + a[..., None, None] * (v[..., None] * v[..., None, :]))
                s1[:, low + 1:high + 1] += t[..., None] * (a1 + a[..., None] * v)
                s[:, low + 1:high + 1] += t * a
                big = s.max(1)
                if (big > 1e100).any():
                    big = np.where(big > 1e100, big, 1.0)
                    s, s1, s2 = s / big[:, None], s1 / big[:, None, None], s2 / big[:, None, None, None]
                    log -= float(np.log(big).sum())
            if not (s[:, d] > 0).all():  # too small to hold, so this step is far too long
                return math.nan, None, None
            mean = s1[:, d] / s[:, d, None]
            log -= float(np.log(s[:, d]).sum())
            u -= mean.sum(0)
            info += (s2[:, d] / s[:, d, None, None]).sum(0) - mean.T @ mean
        return log, u, info

    return _fit(names, np.zeros(p), f, None, confidence)
