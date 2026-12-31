"""2x2 tables, stratified tables, trend, matched pairs, Cochran's Q, and tables of any size."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import gammaln

from ._common import Z95, Estimate, TestResult, TooLargeError, chi_square_result, count, labels, log_limits, numbers, ratio
from .rates import exact_proportion

MAX_EXACT = 10_000_000  # possible values of cell a, which is the smallest row or column total


@dataclass(frozen=True)
class TwoByTwo:
    """lowest_expected is the smallest expected count. Below 5, prefer the exact results to the chi-square ones."""

    odds_ratio: Estimate
    risk_ratio: Estimate
    risk_difference: Estimate
    uncorrected: TestResult
    mantel_haenszel: TestResult
    yates: TestResult
    fisher_one_tail: float
    fisher_two_tail: float
    mid_p: float
    exact_odds_ratio: Estimate
    mid_p_odds_ratio: Estimate
    lowest_expected: float


@dataclass(frozen=True)
class Stratified:
    """Several 2x2 tables combined. The last three ask whether the ratios differ between tables."""

    odds_ratio: Estimate
    risk_ratio: Estimate
    exact_odds_ratio: Estimate
    uncorrected: TestResult
    corrected: TestResult
    odds_ratio_homogeneity: TestResult
    risk_ratio_homogeneity: TestResult
    breslow_day_tarone: TestResult


@dataclass(frozen=True)
class Trend:
    """Chi-square for trend, with each level's odds ratio against the first."""

    trend: TestResult
    odds_ratios: tuple[float, ...]


@dataclass(frozen=True)
class MatchedPairs:
    odds_ratio: Estimate
    exact_odds_ratio: Estimate
    mcnemar: TestResult
    mcnemar_corrected: TestResult
    exact_one_tail: float
    exact_two_tail: float


@dataclass(frozen=True)
class ChiSquare:
    test: TestResult
    lowest_expected: float


class _ConditionalOdds:
    """Distribution of the total of cell a, given every table's margins, for any common odds ratio.

    Weights are held as logs, so strong associations in large tables cannot overflow.
    """

    def __init__(self, log_weights: np.ndarray, observed: int):
        self.w, self.k, self.last = log_weights, observed, len(log_weights) - 1
        known = np.flatnonzero(log_weights > -math.inf)
        self.first, self.final = int(known[0]), int(known[-1])

    @classmethod
    def one(cls, a, b, c, d) -> _ConditionalOdds:
        n1, n0, m1 = a + b, c + d, a + c
        low, high = max(0, m1 - n0), min(m1, n1)
        if high - low > MAX_EXACT:
            raise TooLargeError("This is too large. At least one row or column must total 10,000,000 or less.")
        x = np.arange(low + 1, high + 1, dtype=float)
        steps = np.log((n1 - x + 1) / x * ((m1 - x + 1) / (n0 - m1 + x)))
        return cls(np.concatenate([[0.0], np.cumsum(steps)]), int(a - low))

    @classmethod
    def several(cls, tables) -> _ConditionalOdds:
        if sum(min(a + b, c + d, a + c, b + d) for a, b, c, d in tables) > MAX_EXACT:
            raise TooLargeError("These tables are too large. The smallest row or column totals must add up to 10,000,000 or less.")
        parts = [cls.one(*t) for t in tables]
        if not parts:
            return cls(np.zeros(1), 0)
        if len(parts) == 1:
            return parts[0]
        k, last = sum(p.k for p in parts), sum(p.last for p in parts)
        if last == 0:
            return cls(np.zeros(1), 0)
        # Work at the odds ratio where the expected total equals the observed one. Everything the limits need is then near the peak.
        target = min(max(k, 0.5), last - 0.5)
        tilt = _root(lambda t: math.fsum(p.mean(t) for p in parts) - target)
        # Chances below 1e-100 of the largest are left out. They are too far from the peak to affect any result
        def near(chances, start=0):
            keep = np.flatnonzero(chances > 1e-100 * chances.max())
            return chances[keep[0]:keep[-1] + 1], start + keep[0]

        # Combined in pairs, then pairs of pairs, which is far quicker for many tables than adding them one at a time
        sums = [near(*p.chances(tilt)) for p in parts]
        while len(sums) > 1:
            sums = [near(np.convolve(x[0], y[0]), x[1] + y[1]) for x, y in zip(sums[::2], sums[1::2])] + (sums[-1:] if len(sums) % 2 else [])
        total, start = sums[0]
        weights = np.full(last + 1, -math.inf)
        with np.errstate(divide="ignore"):
            weights[start:start + len(total)] = np.log(total) - np.arange(start, start + len(total)) * tilt
        return cls(weights, k)

    def chances(self, t: float) -> tuple[np.ndarray, int]:
        """The chance of each value at log odds ratio t, and the first value. Leaves out those too small for a computer to hold.

        The weights rise to one peak and then fall, so both ends are found by halving. In a large table that skips nearly all of it.
        """
        w = self.w

        def where(low: int, high: int, true) -> int:
            """The first position where true holds, or high."""
            while low < high:
                middle = (low + high) // 2
                low, high = (low, middle) if true(middle) else (middle + 1, high)
            return low

        peak = where(self.first, self.final, lambda i: w[i + 1] - w[i] + t <= 0)
        floor = w[peak] - 750
        low = where(self.first, peak, lambda i: w[i] + (i - peak) * t > floor)
        high = where(peak, self.final, lambda i: w[i + 1] + (i + 1 - peak) * t < floor)
        v = w[low:high + 1] + np.arange(low - peak, high + 1 - peak) * t
        v = np.exp(v - v.max())
        return v / v.sum(), low

    def mean(self, t: float) -> float:
        p, low = self.chances(t)
        return low + float(p @ np.arange(len(p)))

    def estimate(self, share: float) -> Estimate:
        """share is 1 for Fisher limits and 0.5 for mid-P."""
        k = self.k
        if self.last == 0:
            return Estimate(math.nan, 0.0, math.inf)

        def tail(t: float, up: bool) -> float:
            p, low = self.chances(t)
            here = k - low
            return float((p[max(0, here + 1):] if up else p[:max(0, here)]).sum() + (share * p[here] if 0 <= here < len(p) else 0))

        return Estimate(
            0.0 if k == 0 else math.inf if k == self.last else math.exp(_root(lambda t: self.mean(t) - k)),
            0.0 if k == 0 else math.exp(_root(lambda t: tail(t, True) - 0.025)),
            math.inf if k == self.last else math.exp(_root(lambda t: 0.025 - tail(t, False))),
        )

    def against_one(self) -> tuple[float, float, float]:
        """One-tailed and two-tailed Fisher p-values and mid-P."""
        p, low = self.chances(0)
        here = self.k - low
        smaller = min(p[:max(0, here + 1)].sum(), p[max(0, here):].sum())
        same = self.w[low:low + len(p)] <= self.w[self.k] + math.log(1.000001)  # tables this close in probability count as equally likely
        return min(1.0, float(smaller)), min(1.0, float(p[same].sum())), float(smaller - (p[here] if 0 <= here < len(p) else 0) / 2)


def _root(f) -> float:
    """Solves f(log odds ratio) = 0 for an increasing f."""
    low, high = -1.0, 1.0
    while f(low) > 0:
        low *= 2
    while f(high) < 0:
        high *= 2
    return brentq(f, low, high, xtol=1e-13, rtol=1e-14, maxiter=500)


def two_by_two(a, b, c, d) -> TwoByTwo:
    """Everything for one 2x2 table.

    a and b are exposed people who were ill and not ill; c and d are the same for unexposed people.
    """
    a, b, c, d = count(a, "a"), count(b, "b"), count(c, "c"), count(d, "d")
    n1, n0, m1, m0 = a + b, c + d, a + c, b + d
    n = n1 + n0
    if 0 in (n1, n0, m1, m0):
        raise ValueError("Every row and column needs a total above 0.")
    r1, r0 = a / n1, c / n0
    diff, se = r1 - r0, math.sqrt(r1 * (1 - r1) / n1 + r0 * (1 - r0) / n0)
    cross = abs(a * d - b * c)
    pearson, yates = (n * (x / m1 / n1) * (x / m0 / n0) for x in (cross, max(0.0, cross - n / 2)))
    exact = _ConditionalOdds.one(a, b, c, d)
    one, two, mid = exact.against_one()
    odds, risk = ratio(a * d, b * c), ratio(r1, r0)
    if se == 0:
        se = math.nan  # everyone or no one was ill in each group, so there is nothing to base limits on
    return TwoByTwo(
        log_limits(odds, math.sqrt(1 / a + 1 / b + 1 / c + 1 / d) if 0 < odds < math.inf else math.nan),
        log_limits(risk, math.sqrt(d / (c * n0) + b / (a * n1)) if 0 < risk < math.inf else math.nan),
        Estimate(diff, diff - Z95 * se, diff + Z95 * se),
        chi_square_result(pearson), chi_square_result(pearson * (n - 1) / n), chi_square_result(yates),
        one, two, mid, exact.estimate(1), exact.estimate(0.5), min(m1, m0) * min(n1, n0) / n,
    )


def stratified(tables) -> Stratified:
    """Mantel-Haenszel odds and risk ratios, exact conditional odds ratio, and tests of whether the tables agree.

    tables is a list of (a, b, c, d), each laid out as in two_by_two.
    """
    t = [tuple(count(x) for x in row) for row in tables]
    if len(t) < 2 or any(len(row) != 4 for row in t):
        raise ValueError("Needs at least two tables of four counts.")
    a, b, c, d = np.array(t).T
    n1, n0, m1, m0 = a + b, c + d, a + c, b + d
    n = n1 + n0
    if (n == 0).any():
        raise ValueError("A table has no counts in it.")
    P, Q, r, s = (a + d) / n, (b + c) / n, a * d / n, b * c / n
    R, S = r.sum(), s.sum()
    top, bottom = (a * n0 / n).sum(), (c * n1 / n).sum()
    odds, risk = ratio(R, S), ratio(top, bottom)
    odds_se = math.sqrt((P * r).sum() / (2 * R * R) + (P * s + Q * r).sum() / (2 * R * S) + (Q * s).sum() / (2 * S * S)) if R and S else math.nan
    risk_se = math.sqrt(((m1 * n1 * n0 - a * c * n) / n**2).sum() / (top * bottom)) if top and bottom else math.nan
    dev = abs(((a * d - b * c) / n).sum())
    var = (n1 * n0 * m1 * m0 / (np.maximum(n - 1, 1) * n * n)).sum()
    usable = [row for row, ok in zip(t, (n1 > 0) & (n0 > 0) & (m1 > 0) & (m0 > 0)) if ok]
    exact = _ConditionalOdds.several(usable).estimate(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        odds_test = _homogeneity(np.log(a * d / (b * c)), 1 / a + 1 / b + 1 / c + 1 / d)
        risk_test = _homogeneity(np.log(a / n1 / (c / n0)), b / (a * n1) + d / (c * n0))
        x2, corrected = np.float64(dev * dev) / var, np.float64(max(0.0, dev - 0.5) ** 2) / var
    return Stratified(log_limits(float(odds), odds_se), log_limits(float(risk), risk_se), exact, chi_square_result(x2), chi_square_result(corrected),
                      odds_test, risk_test, _breslow_day_tarone(t, exact.value))


def _homogeneity(logs: np.ndarray, variances: np.ndarray) -> TestResult:
    w = 1 / variances
    x2 = float((w * (logs - (w * logs).sum() / w.sum()) ** 2).sum())
    return chi_square_result(x2 if math.isfinite(x2) else math.nan, len(logs) - 1)


def _breslow_day_tarone(tables, odds: float) -> TestResult:
    """Epi Info evaluates this at the conditional maximum likelihood odds ratio."""
    x2 = dev = total = 0.0
    says = 0  # tables whose margins leave only one possible answer say nothing about whether the odds ratios agree
    for a, b, c, d in tables:
        n1, m1, m0 = a + b, a + c, b + d
        low, high = max(0.0, n1 - m0), min(n1, m1)
        if low == high:
            continue
        says += 1
        if not 0 < odds < math.inf:
            continue
        e = brentq(lambda x: x * (m0 - n1 + x) - odds * (m1 - x) * (n1 - x), low, high, xtol=1e-13, rtol=1e-14)
        v = 1 / (1 / e + 1 / (m1 - e) + 1 / (n1 - e) + 1 / (m0 - n1 + e))
        x2, dev, total = x2 + (a - e) ** 2 / v, dev + a - e, total + v
    if says < 2 or not total:
        return chi_square_result(math.nan, max(0, says - 1))
    return chi_square_result(max(0.0, x2 - dev * dev / total), says - 1)


def trend(scores, cases, controls) -> Trend:
    """Extended Mantel-Haenszel chi-square for a linear trend across exposure scores."""
    x = numbers(scores, "scores")
    a, b = (np.array([count(v, name) for v in values]) for values, name in ((cases, "cases"), (controls, "controls")))
    if not len(x) == len(a) == len(b) >= 2:
        raise ValueError("Needs three lists of the same length, with at least two exposure levels.")
    m, n1 = a + b, a.sum()
    n = m.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        x = x - ((m * x).sum() / n if x.max() > x.min() else x)  # from the mean, so large scores (such as years) keep their accuracy
        x2 = (a * x).sum() ** 2 / (n1 * (n - n1) * (m * x * x).sum() / (n * (n - 1)))
    return Trend(chi_square_result(x2), tuple(float(ratio(p * b[0], q * a[0])) for p, q in zip(a, b)))


def matched_pairs(case_only, control_only) -> MatchedPairs:
    """Matched pairs, from the two kinds of discordant pair: only the case exposed, and only the control exposed.

    As in Epi Info, the approximate results add 0.5 to both when either is 0. The exact results never do.
    """
    f, g = count(case_only, "case_only"), count(control_only, "control_only")
    n = f + g
    if n == 0:
        raise ValueError("There are no discordant pairs.")
    x, y = (f, g) if f and g else (f + 0.5, g + 0.5)
    one = float(stats.binom.cdf(min(f, g), n, 0.5))
    p = exact_proportion(f, n)
    lower, upper = (math.inf if q >= 1 else q / (1 - q) for q in p[1:])
    return MatchedPairs(log_limits(x / y, math.sqrt(1 / x + 1 / y)), Estimate(ratio(f, g), lower, upper),
                        chi_square_result((x - y) ** 2 / (x + y)), chi_square_result(max(0.0, abs(x - y) - 1) ** 2 / (x + y)), one, min(1.0, 2 * one))


def cochran_q(rows) -> TestResult:
    """Do several yes/no measurements on the same people have the same proportion of yes? One row per person."""
    try:
        m = np.array(rows, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Needs a table of yes/no values with at least two columns.") from None
    if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 2 or not np.isin(m, (0, 1)).all():
        raise ValueError("Needs a table of yes/no values with at least two columns.")
    k, per_column, per_row = m.shape[1], m.sum(0), m.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return chi_square_result((k - 1) * (k * (per_column**2).sum() - m.sum() ** 2) / (k * m.sum() - (per_row**2).sum()), k - 1)


def cross_tabulate(rows, columns) -> tuple[np.ndarray, list, list]:
    """Counts of each combination, with the row and column names in order."""
    (r, row_names), (c, column_names) = labels(rows, "rows"), labels(columns, "columns")
    if len(r) != len(c):
        raise ValueError("Every list needs one entry per record.")
    out = np.zeros((len(row_names), len(column_names)), dtype=int)
    np.add.at(out, (r, c), 1)
    return out, row_names, column_names


def _margins(counts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        t = np.array(counts, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Every count must be a whole number, 0 or more.") from None
    if t.ndim != 2 or min(t.shape) < 2:
        raise ValueError("Needs at least two rows and two columns.")
    for x in t.flat:
        count(x)
    if (t.sum(0) == 0).any() or (t.sum(1) == 0).any():
        raise ValueError("Every row and column needs a total above 0.")
    return t, t.sum(1), t.sum(0)


def chi_square(counts) -> ChiSquare:
    """Chi-square for a table of any size."""
    t, rows, columns = _margins(counts)
    e = np.outer(rows, columns) / t.sum()
    return ChiSquare(chi_square_result(((t - e) ** 2 / e).sum(), (len(rows) - 1) * (len(columns) - 1)), float(e.min()))


def fisher_exact(counts, *, max_steps: int = 50_000_000) -> float:
    """Fisher's exact test for a table of any size.

    The chance, with these margins, of a table no more likely than the one observed. Raises TooLargeError
    when that needs more than max_steps steps, or has over 100,000 people. Not derived from the FEXACT routine Epi Info uses.

    Columns are filled one at a time. Only what each row has left matters for the rest, so partial tables with the
    same remainders are handled together. When even the likeliest completion is unlikely enough, all completions count
    and their combined probability is known; when even the unlikeliest is too likely, none count.
    """
    t, rows, columns = _margins(counts)
    n = int(t.sum())
    if n > 100_000:
        raise TooLargeError("This table is too large for the exact test.")
    if len(rows) > len(columns):
        rows, columns = columns, rows
    rows, columns = np.sort(rows).astype(np.intp), np.sort(columns)[::-1].astype(np.intp)
    lf = gammaln(np.arange(n + 1) + 1.0)
    constant = lf[rows].sum() + lf[columns].sum() - lf[n]
    limit = constant - lf[t.astype(int)].sum() + 1e-7  # the same allowance for rounding that R uses
    used = 0

    def spend(steps) -> None:
        nonlocal used
        used += int(steps)
        if used > max_steps:
            raise TooLargeError("This table is too large for the exact test.")

    # Every set of remainders that can occur after each column, and the ways from one to the next
    nodes, links = [rows[None, :]], []
    for need_all in columns[:-1]:
        left = nodes[-1]
        parent = np.arange(len(left))
        need, weight = np.full(len(left), need_all), np.zeros(len(left))
        rest = np.empty((len(left), 0), dtype=np.intp)
        room = left[:, ::-1].cumsum(1)[:, ::-1]
        for i in range(left.shape[1]):
            after = room[parent, i + 1] if i + 1 < left.shape[1] else 0
            low, high = np.maximum(0, need - after), np.minimum(left[parent, i], need)
            ways = high - low + 1
            spend(10 * ways.sum(dtype=float))  # these are kept in memory, so they cost more
            pick = np.repeat(np.arange(len(parent)), ways)
            x = low[pick] + np.arange(len(pick)) - np.repeat(np.cumsum(ways) - ways, ways)
            parent, need, weight = parent[pick], need[pick] - x, weight[pick] - lf[x]
            rest = np.column_stack([rest[pick], left[parent, i] - x])
        unique, child = np.unique(np.sort(rest, axis=1), axis=0, return_inverse=True)
        first = np.searchsorted(parent, np.arange(len(left) + 1))
        links.append((first, child.reshape(-1), weight))
        nodes.append(unique)

    # Largest and smallest log weight of any completion
    largest = smallest = -lf[nodes[-1]].sum(1)
    ranges = [(largest, smallest)]
    for first, child, weight in reversed(links):
        largest = np.maximum.reduceat(weight + largest[child], first[:-1])
        smallest = np.minimum.reduceat(weight + smallest[child], first[:-1])
        ranges.append((largest, smallest))
    ranges.reverse()

    everything = [lf[left.sum(1)] - lf[left].sum(1) - lf[columns[j:]].sum() for j, left in enumerate(nodes)]
    p = 0.0

    def settle(j, at, log, times):
        """Adds completions that all count to p, drops those where none do, and returns the rest."""
        nonlocal p
        done = log + ranges[j][0][at] <= limit
        p += float((times[done] * np.exp(log[done] + everything[j][at[done]])).sum())
        still = ~done & (log + ranges[j][1][at] <= limit)
        return at[still], log[still], times[still]

    def merge(at, log, times):
        """Combines partial tables with the same remainders and the same probability."""
        key = np.rint(log * 1e10).astype(np.int64)
        order = np.lexsort((key, at))
        at, log, times, key = at[order], log[order], times[order], key[order]
        new = np.flatnonzero(np.r_[True, (at[1:] != at[:-1]) | (key[1:] != key[:-1])])
        return at[new], log[new], np.add.reduceat(times, new)

    at, log, times = settle(0, np.zeros(1, dtype=np.intp), np.array([constant]), np.ones(1))
    for j, (first, child, weight) in enumerate(links):
        if not len(at):
            break
        ways = first[at + 1] - first[at]
        spend(ways.sum(dtype=float))
        upto = np.cumsum(ways)
        # In blocks of about a million, to limit memory
        cuts = np.unique(np.r_[0, np.searchsorted(upto, np.arange(1_000_000, upto[-1], 1_000_000)), len(at)])
        found = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            size = ways[a:b]
            pick = np.repeat(np.arange(a, b), size)
            link = first[at[pick]] + np.arange(len(pick)) - np.repeat(np.cumsum(size) - size, size)
            block = settle(j + 1, child[link], log[pick] + weight[link], times[pick])
            if len(block[0]):
                found.append(merge(*block))
        if not found:
            break
        at, log, times = merge(*map(np.concatenate, zip(*found)))
    return min(1.0, p)
