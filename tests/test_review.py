"""One test for each fault found in review, so none can come back."""
import datetime
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar

import epinumerics as epi
from epinumerics import growth, sample_size

N = epi.numeric


def value(m, i=0):
    return m.coefficients[i].value.value


# --- ratios the right way round, and infinite when they are

EXPOSED, ILL = [True] * 100 + [False] * 100, [True] * 30 + [False] * 70 + [True] * 10 + [False] * 90


@pytest.mark.parametrize("coding", [lambda v: v, lambda v: [int(x) for x in v], lambda v: pd.Series(v), lambda v: pd.Series(v, dtype="boolean")])
def test_survey_ratios_agree_with_the_2x2_table(coding):
    x, y = coding(EXPOSED), coding(ILL)
    r, t = epi.survey_ratios(epi.SurveyDesign(200), x, y), epi.two_by_two(*epi.count_two_by_two(x, y))
    assert r.risk_ratio.value == pytest.approx(3) and t.risk_ratio.value == pytest.approx(3)
    assert r.odds_ratio.value == pytest.approx(t.odds_ratio.value) and r.risk_difference.value == pytest.approx(0.2)


def test_survey_mean_difference_says_which_way_round():
    d, v = epi.SurveyDesign(200), [15 if x else 5 for x in ILL]
    r = epi.survey_mean_difference(d, v, EXPOSED)
    assert (r.group, r.reference, r.difference.value) == (True, False, pytest.approx(2))
    assert epi.survey_mean_difference(d, v, EXPOSED, reference=True).difference.value == pytest.approx(-2)
    assert epi.to_frame(r).loc[0, "difference"] == r.difference.value


def test_infinite_ratios_are_infinite():
    r = epi.two_by_two(10, 5, 0, 8)
    assert r.odds_ratio.value == r.risk_ratio.value == math.inf and math.isnan(r.odds_ratio.lower)
    r = epi.two_by_two(5, 0, 0, 5)
    assert r.risk_difference.value == 1 and math.isnan(r.risk_difference.lower)
    s = epi.survey_ratios(epi.SurveyDesign(23), [1] * 15 + [0] * 8, [1] * 10 + [0] * 13)
    assert s.odds_ratio.value == s.risk_ratio.value == math.inf


def test_empty_groups_do_not_hide_a_difference():
    two = [(12, 8, 5, 15), (6, 14, 12, 8)]
    assert epi.stratified(two + [(0, 10, 0, 10)] * 5).breslow_day_tarone == epi.stratified(two).breslow_day_tarone
    assert math.isnan(epi.stratified([two[0], (0, 10, 0, 10)]).breslow_day_tarone.p_value)


# --- values that never change

@pytest.mark.parametrize("c", [0.1, 2.58, 1e9 + 0.1, 7])
def test_constant_data_gives_no_result(c):
    n, x = 14, list(range(14))
    m = epi.linear([c] * n, [N("x", x)])
    assert math.isnan(m.f.p_value) and math.isnan(m.r_squared) and value(m) == 0
    assert math.isnan(epi.compare([[c] * n, [c] * n, [c] * 15]).anova.p_value)
    assert math.isnan(epi.trend([c] * 5, [1, 2, 3, 4, 9], [9, 5, 4, 3, 1]).trend.p_value)
    assert math.isnan(epi.pearson([c] * n, x).r) and math.isnan(epi.spearman(x, [c] * n).r)
    for run in (lambda: epi.linear(x, [N("x", [c] * n)]), lambda: epi.logistic([0, 1] * 7, [N("x", [c] * n)]), lambda: epi.cox(range(1, 15), [1] * n, [N("x", [c] * n)])):
        with pytest.raises(epi.ModelError):
            run()


# --- models

def test_dates_and_other_large_values_can_be_fitted():
    y, x = [0, 1, 0, 1, 1, 0, 1, 0], np.array([0, 1, 2, 3, 0, 1, 3, 2])
    near, far = (epi.logistic(y, [N("d", x + shift)]) for shift in (0, 738000))
    assert value(far) == pytest.approx(value(near), rel=1e-9) and far.log_likelihood == pytest.approx(near.log_likelihood)
    assert value(far, 1) == pytest.approx(value(near, 1) - 738000 * value(near), rel=1e-9)
    assert far.coefficients[0].standard_error == pytest.approx(near.coefficients[0].standard_error, rel=1e-9)
    y, x = [1, 0, 0, 1, 0, 1, 1, 0], np.array([0, 0, 0, 1, 1, 1, 2, 2])
    assert value(epi.log_binomial(y, [N("d", x + 738000)])) == pytest.approx(value(epi.log_binomial(y, [N("d", x)])), rel=1e-8)


def test_very_uneven_weights_can_be_fitted():
    rng = np.random.default_rng(1)
    for _ in range(60):
        n = 12
        x, y, w = rng.normal(0, 1, n).round(2), rng.permutation([0, 1] * 6), 10.0 ** rng.integers(0, 6, n)
        if max(x[y == 0]) > min(x[y == 1]) and max(x[y == 1]) > min(x[y == 0]):
            m = epi.logistic(y, [N("x", x)], weights=w)
            p = 1 / (1 + np.exp(-(x * value(m) + value(m, 1))))
            assert abs(w * x @ (y - p)) < 1e-6 * w.sum()


def test_matched_sets_with_extreme_values():
    y, s, x = np.array([1, 1, 1, 1, 0, 0, 1]), np.array([1, 1, 1, 0, 1, 1, 1]), np.array([2, 2, 0, 26, 0, 1, 290.0])
    from itertools import combinations
    keep = s == 1
    z, d, own = x[keep], int(y[keep].sum()), x[keep] @ y[keep]

    def loss(b):
        t = np.array([sum(c) for c in combinations(z, d)]) * b
        return -(own * b - t.max() - math.log(np.exp(t - t.max()).sum()))
    best = minimize_scalar(loss, bounds=(-5, 5), method="bounded", options=dict(xatol=1e-10))
    assert value(epi.matched(y, [N("x", x)], s)) == pytest.approx(best.x, abs=1e-5)


def test_cox_with_start_times_and_extreme_values():
    rng, checked = np.random.default_rng(5), 0
    for _ in range(150):
        n = 40
        z = np.exp(rng.normal(0, 1.3, n)).clip(0, 30)
        start = rng.uniform(0, 3, n)
        end, event = start + rng.exponential(1, n) / np.exp(1.5 * z.clip(0, 20)) + 1e-6, rng.random(n) < 0.8
        try:
            m = epi.cox(end, event, [N("z", z)], start=start)
        except epi.ModelError:
            continue

        def log(b):
            total = 0
            for i in np.flatnonzero(event):
                v = b * z[(start < end[i]) & (end >= end[i])]
                total += b * z[i] - v.max() - math.log(np.exp(v - v.max()).sum())
            return total
        checked += 1
        assert m.log_likelihood == pytest.approx(log(value(m)), abs=1e-7)
        assert all(log(value(m) + h) <= m.log_likelihood + 1e-9 for h in (-1e-3, 1e-3))
    assert checked > 50
    with pytest.raises(epi.ModelError):
        epi.cox([11, 17, 15, 3], [1, 1, 1, 1], [N("x", [0, 2, 1, 1])], start=[10, 14, 13, 2])


def test_variable_names_must_be_different():
    y, x = [0, 1, 0, 1, 1, 0, 1, 0], [1, 2, 3, 4, 1, 2, 4, 3]
    for names in (("x", "x"), ("CONSTANT", "x")):
        with pytest.raises(ValueError, match="different name"):
            epi.logistic(y, [N(names[0], x), N(names[1], x[::-1])])
    with pytest.raises(ValueError, match="numeric"):
        epi.logistic(y, [x])


def test_later_changes_to_the_data_do_not_change_a_term():
    x = np.array([1.0, 2, 3])
    t = N("x", x)
    x[0] = 99
    assert t.columns[0, 0] == 1


@pytest.mark.parametrize("fit", ["logistic", "log_binomial", "matched", "linear", "cox"])
def test_fits_give_no_warnings_and_weights_count_records(fit):
    rng = np.random.default_rng(2)
    n = 60
    x, y, s, t = rng.normal(0, 1, n), rng.random(n) < 0.4, rng.integers(0, 10, n), rng.exponential(5, n).round(1) + 0.1
    w = rng.integers(1, 4, n)
    r = np.repeat(np.arange(n), np.asarray(w, np.intp))
    run = dict(logistic=lambda i, **k: epi.logistic(y[i], [N("x", x[i])], **k), log_binomial=lambda i, **k: epi.log_binomial(y[i], [N("x", x[i] / 10)], **k),
               linear=lambda i, **k: epi.linear(t[i], [N("x", x[i])], **k), cox=lambda i, **k: epi.cox(t[i], y[i], [N("x", x[i])], **k), matched=lambda i, **k: epi.matched(y[i], [N("x", x[i])], s[i], **k))[fit]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = run(np.arange(n))
        narrow = run(np.arange(n), confidence=0.8)
        assert narrow.coefficients[0].value.upper - value(plain) < 0.7 * (plain.coefficients[0].value.upper - value(plain))
        if fit != "matched":
            a, b = run(np.arange(n), weights=w), run(r)
            assert value(a) == pytest.approx(value(b), rel=1e-8) and a.coefficients[0].standard_error == pytest.approx(b.coefficients[0].standard_error, rel=1e-8)


def test_boundary_and_nearly_perfect_predictions_are_refused():
    with pytest.raises(epi.ModelError, match="100%"):
        epi.log_binomial([1, 1, 1, 1, 0, 1, 0, 0], [N("x", [4, 4, 3, 3, 2, 2, 1, 1])])
    with pytest.raises(epi.ModelError):
        epi.logistic([0, 0, 0, 1, 1, 1], [N("x", [1, 2, 3, 3, 4, 5])])


# --- survival

def test_survival_weights_count_records_and_median_is_the_first_time():
    t, e, g, w = np.array([2, 4, 4, 6, 7, 9, 3, 5]), np.array([1, 1, 0, 1, 1, 0, 1, 1]), np.array(list("aabbabab")), np.array([1, 2, 1, 3, 1, 1, 2, 1])
    r = np.repeat(np.arange(8), np.asarray(w, np.intp))
    assert [p.survival for c in epi.kaplan_meier(t, e, g, weights=w) for p in c.points] == pytest.approx([p.survival for c in epi.kaplan_meier(t[r], e[r], g[r]) for p in c.points])
    a, b = epi.compare_survival(t, e, g, weights=w), epi.compare_survival(t[r], e[r], g[r])
    assert a.log_rank == pytest.approx(b.log_rank) and a.wilcoxon == pytest.approx(b.wilcoxon)
    assert epi.kaplan_meier([1, 2, 3, 4, 5, 6], [1] * 6)[0].median == 3
    assert math.isnan(epi.kaplan_meier([1, 2, 3], [1, 0, 0])[0].median)


def test_groups_gone_before_the_first_event():
    t, e = [1, 1, 5, 6, 7, 8, 9], [0, 0, 1, 1, 1, 1, 0]
    r = epi.compare_survival(t, e, list("ccabbaa"))
    assert r.log_rank == pytest.approx(epi.compare_survival(t[2:], e[2:], list("abbaa")).log_rank) and len(r.curves) == 3
    with pytest.raises(ValueError, match="no events"):
        epi.compare_survival(t, [0] * 7, list("ccabbaa"))


# --- surveys

def test_survey_extras():
    with pytest.warns(UserWarning, match="only one cluster"):
        d = epi.SurveyDesign(5, strata=[1, 1, 1, 1, 2], clusters=[1, 1, 2, 2, 3])
    assert d.single_cluster_strata == 1
    d = epi.SurveyDesign(6, clusters=[1, 1, 2, 2, 3, 3], weights=[1, 1, 1, 1, 1, 0])
    cells = epi.survey_frequencies(d, [1, 0, 1, 1, 0, 1])
    assert [c.count for c in cells] == [2, 4] and [c.proportion.value for c in cells] == [pytest.approx(0.4), pytest.approx(0.6)]
    wide, narrow = (epi.survey_means(d, [1, 2, 3, 4, 5, 6], confidence=c)[0].mean for c in (0.99, 0.8))
    assert wide.upper - wide.lower > 3 * (narrow.upper - narrow.lower)
    d = epi.SurveyDesign(8, clusters=[1, 1, 1, 1, 2, 2, 2, 2])
    r = epi.survey_ratios(d, [1, 1, 0, 0] * 2, [1, 0, 1, 0, 1, 1, 0, 1], confidence=0.9999)
    assert r.odds_ratio.value > 0
    epi.survey_table(d, [1, 1, 0, 0] * 2, [1, 0, 1, 0, 1, 1, 0, 1], confidence=0.9999)


# --- input

@pytest.mark.parametrize("run", [
    lambda: epi.describe(pd.Series([pd.Timedelta(days=1), pd.NaT])), lambda: epi.kaplan_meier(pd.Series(pd.to_datetime(["2025-01-05"])) - pd.Timestamp("2025-01-01"), [1]),
    lambda: epi.describe(np.array([1 + 2j])), lambda: epi.describe(np.ma.array([1.0, 2.0], mask=[0, 1])), lambda: epi.describe(None), lambda: epi.describe("12"), lambda: epi.describe([10**400]),
    lambda: epi.two_by_two(None, 1, 2, 3), lambda: epi.two_by_two(pd.NA, 1, 2, 3), lambda: epi.two_by_two(10**400, 1, 2, 3), lambda: epi.binomial(3, 10, None), lambda: epi.poisson(3, "x"),
    lambda: epi.cochran_q([[1, pd.NA], [0, 1]]), lambda: epi.chi_square([[1, pd.NA], [3, 4]]), lambda: epi.compare_survival([1, 2], [1, 1], None), lambda: epi.matched([1, 0], [N("x", [1, 2])], None),
    lambda: epi.cross_tabulate([(1, 2), (3, 4)], [1, 2]), lambda: epi.frequency_limits(5, 3), lambda: sample_size.odds_ratio_from_risk_ratio(3, 0.5), lambda: sample_size.odds_ratio_from_proportions(1, 0.5),
    lambda: sample_size.risk_ratio_from_odds_ratio(2, 0), lambda: sample_size.population_survey(100, 0.5, 0.05, clusters=1.5), lambda: growth.measurement_at(8, -1.6, 16.5, 0.08), lambda: growth.measurement_at(5, -1, 10, 0.2),
    lambda: epi.epi_week("soon"), lambda: epi.epi_week(pd.NaT), lambda: epi.epi_week(np.datetime64("NaT", "D")), lambda: epi.logistic([1, 0, 1], [N("x", [1, 2, 3])], weights=[1, 1]), lambda: epi.logistic([1, 0, 1], [N("x", [1, 2, 3])], weights=[1, 0, 1]),
])
def test_unusable_input_raises_value_error(run):
    with pytest.raises(ValueError):
        run()


def test_generators_and_categories():
    t, rows, columns = epi.cross_tabulate((x for x in "aab"), (x for x in "xyx"))
    assert t.tolist() == [[1, 1], [1, 0]] and (rows, columns) == (["a", "b"], ["x", "y"])
    assert epi.compare(x for x in ([1, 2, 3], [2, 3, 5])).groups[1].maximum == 5
    ages = pd.Categorical(["18-39", "Under 18", "40+", "18-39"], categories=["Under 18", "18-39", "40+", "90+"], ordered=True)
    for v in (ages, pd.Series(ages)):
        assert epi.categorical("age", v).names == ("age (18-39/Under 18)", "age (40+/Under 18)")


def test_dates_for_epi_weeks():
    for d in ("2025-01-01", datetime.datetime(2025, 1, 1, 9), np.datetime64("2025-01-01"), pd.Timestamp("2025-01-01")):
        assert epi.epi_week(d) == (2025, 1)
    assert pd.Series(pd.to_datetime(["2024-12-28", "2024-12-29"])).map(epi.epi_week).tolist() == [(2024, 52), (2025, 1)]


# --- sizes

def test_large_stratified_tables():
    small, big = epi.stratified([(400, 100, 90, 410), (300, 60, 80, 320)]), epi.stratified([(40000, 10000, 9000, 41000), (30000, 6000, 8000, 32000)])
    assert small.exact_odds_ratio.value == pytest.approx(18.871, abs=1e-3)
    assert big.exact_odds_ratio.value == pytest.approx(big.odds_ratio.value, rel=0.01)
    assert big.exact_odds_ratio.lower == pytest.approx(big.odds_ratio.lower, rel=0.01) and big.exact_odds_ratio.upper == pytest.approx(big.odds_ratio.upper, rel=0.01)
    with pytest.raises(epi.TooLargeError):
        epi.stratified([(1e13,) * 4, (1, 2, 3, 4)])


def test_growth_reference_and_conversions():
    ref = growth.GrowthReference([(24, 1, 80, 0.04), (25, 2, 82, 0.05)])
    assert ref.at(24.5) == pytest.approx((1.5, 81, 0.045))
    assert growth.measurement_at(growth.z_score(17, -1.6, 16.5, 0.08), -1.6, 16.5, 0.08) == pytest.approx(17)
    assert sample_size.odds_ratio_from_proportions(0.4, 0.2) == pytest.approx(8 / 3) and sample_size.proportion_from_odds_ratio(8 / 3, 0.2) == pytest.approx(0.4)
    assert sample_size.risk_ratio_from_odds_ratio(8 / 3, 0.2) == pytest.approx(2) and sample_size.odds_ratio_from_risk_ratio(2, 0.2) == pytest.approx(8 / 3)


def test_frames_keep_limits_and_refuse_plain_numbers():
    d = epi.SurveyDesign(6, clusters=[1, 1, 2, 2, 3, 3])
    assert {"proportion", "proportion_lower", "proportion_upper"} <= set(epi.to_frame(epi.survey_frequencies(d, [1, 0, 1, 1, 0, 1])).columns)
    for x in (0.5, (1, 2, 3, 4), {}):
        with pytest.raises(TypeError):
            epi.to_frame(x)


def test_public_names():
    assert all(hasattr(epi, n) for n in epi.__all__) and "RatioModel" in epi.__all__ and "warnings" not in epi.__all__
    for run in (lambda: epi.logistic([0, 1], [], None), lambda: epi.exact_proportion(1, 2, 0.9)):  # options must be named
        with pytest.raises(TypeError):
            run()


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_cox_weights_count_records(ties):
    rng = np.random.default_rng(5)
    t, e, x, w = rng.integers(1, 9, 30), rng.random(30) < 0.7, rng.normal(size=30), rng.integers(1, 5, 30)
    r = np.repeat(np.arange(30), np.asarray(w, np.intp))
    short = epi.cox(t, e, [epi.numeric("x", x)], weights=w, ties=ties)
    long = epi.cox(t[r], e[r], [epi.numeric("x", x[r])], ties=ties)
    assert short.log_likelihood == pytest.approx(long.log_likelihood, rel=1e-9)
    assert tuple(short.coefficients[0].value) == pytest.approx(tuple(long.coefficients[0].value), rel=1e-6)


def test_risk_ratio_model_refuses_a_fit_at_100_percent():
    with pytest.raises(epi.ModelError, match="risk of 100%"):
        epi.log_binomial([1, 1, 1, 1, 0, 1, 0, 1, 0, 1], [epi.numeric("x", [3, 3, 2, 1, 1, 3, 1, 3, 0, 0])])


def test_survey_table_leaves_out_rows_with_no_weight():
    design = epi.SurveyDesign(6, weights=[1, 2, 1, 2, 0, 0])
    assert {c.row for c in epi.survey_table(design, ["a", "a", "b", "b", "c", "c"], ["y", "n"] * 3)} == {"a", "b"}


def test_fisher_does_not_count_a_slightly_more_likely_table():
    from fractions import Fraction
    from math import comb
    # With these margins one table is 1.0005 times as likely as the observed one, so it mustn't be counted
    ways = [comb(14, k) * comb(35, 15 - k) for k in range(15)]
    expected = float(Fraction(sum(v for v in ways if v <= ways[0]), sum(ways)))
    assert any(1 < v / ways[0] < 1.001 for v in ways)
    assert epi.two_by_two(0, 14, 15, 20).fisher_two_tail == pytest.approx(expected, rel=1e-10)


def test_fisher_limit_counts_all_the_work():
    table = [[20, 15, 12], [11, 18, 14], [13, 16, 19]]
    epi.fisher_exact(table, max_steps=2_700_000)
    with pytest.raises(epi.TooLargeError):
        epi.fisher_exact(table, max_steps=2_600_000)


@pytest.mark.parametrize("weight", [0, -1])
def test_count_weights_must_be_above_zero(weight):
    with pytest.raises(ValueError, match="weight above 0"):
        epi.logistic([0, 1, 0, 1], [epi.numeric("x", [1, 2, 3, 2])], weights=[1, 1, 1, weight])


def test_efron_needs_whole_weights():
    with pytest.raises(ValueError, match="whole numbers"):
        epi.cox([1, 2, 3], [1, 1, 0], [N("x", [1, 2, 1])], weights=[1, 1.5, 1], ties="efron")


def test_large_tables():
    r = epi.two_by_two(3000, 297_000, 5000, 329_000_000)
    assert tuple(r.exact_odds_ratio) == pytest.approx(tuple(r.odds_ratio), rel=1e-3)
    # The exact limits are the odds ratios at which the observed count or more, or fewer, has a 2.5% chance
    from scipy.stats import nchypergeom_fisher as chance
    a, b, c, d = 1010, 98_990, 900, 99_100
    e = epi.two_by_two(a, b, c, d).exact_odds_ratio

    def at(odds):
        return chance(a + b + c + d, a + c, a + b, odds)

    assert at(e.lower).sf(a - 1) == pytest.approx(0.025, rel=1e-5) and at(e.upper).cdf(a) == pytest.approx(0.025, rel=1e-5)


def test_many_groups():
    rng = np.random.default_rng(0)
    group, x, y = rng.integers(0, 3000, 60_000), rng.random(60_000) < 0.5, rng.random(60_000) < 0.3
    counts = epi.count_strata(x, y, group)
    assert list(counts) == list(range(3000)) and sum(map(sum, counts.values())) == 60_000
    assert counts[7] == epi.count_two_by_two(x[group == 7], y[group == 7])
    r = epi.stratified(counts.values())
    assert tuple(r.exact_odds_ratio) == pytest.approx(tuple(r.odds_ratio), rel=1e-3)


def test_cox_takes_more_than_a_million_events():
    big = epi.cox([1, 2, 3, 4], [1, 1, 1, 1], [N("x", [1, 3, 2, 1])], weights=[10**6] * 4)
    small = epi.cox([1, 2, 3, 4], [1, 1, 1, 1], [N("x", [1, 3, 2, 1])])
    assert value(big) == pytest.approx(value(small))


def test_huge_matched_sets_are_refused_rather_than_left_running():
    y = np.arange(100_000) % 2
    with pytest.raises(epi.TooLargeError, match="categorical"):
        epi.matched(y, [N("x", np.arange(100_000) % 7)], np.zeros(100_000, int))


def test_breslow_day_tarone_against_epi_info():
    """Epi Info 7.2.7.0 gave 4.2047, and statsmodels 4.20468, for CDC's E. coli example by sex. 0.1.0 gave 4.2054."""
    assert round(epi.stratified([(57, 30, 15, 24), (46, 34, 19, 13)]).breslow_day_tarone.statistic, 5) == 4.20468
