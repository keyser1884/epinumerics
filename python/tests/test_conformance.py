"""Checks the library against ../conformance, which holds inputs and independently calculated answers. The C# version uses the same files."""
import csv
import datetime
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

import openepistats as oes
from openepistats import growth, sample_size

DATA = Path(__file__).parents[2] / "conformance"
CASES, CDC = ([json.loads(line) for line in open(DATA / f, encoding="utf-8")] for f in ("cases.jsonl", "cdc.jsonl"))
FITTED = {"compareMeans", "linear", "pearson", "spearman", "logistic", "logBinomial", "matched", "cox", "survival"}


def terms(columns):
    return [oes.numeric(f"x{j}", c) for j, c in enumerate(columns)]


def fitted(m):
    c = m.coefficients
    return dict(b=[x.value.value for x in c], se=[x.standard_error for x in c], lower=[x.value.lower for x in c], upper=[x.value.upper for x in c],
                p=[x.test.p_value for x in c])


def ratio_model(m):
    return dict(fitted(m), ll=m.log_likelihood, score=m.score, lr=m.likelihood_ratio)


def linear(y, x, w, constant):
    m = oes.linear(y, terms(x), w, constant)
    return dict(fitted(m), r2=m.r_squared, df=m.residual_df, sse=m.residual_squares, f=m.f)


def two_by_two(*t):
    r = oes.two_by_two(*t)
    return dict(x2=r.uncorrected, mh=r.mantel_haenszel, yates=r.yates, odds=r.odds_ratio, risk=r.risk_ratio, fisherLimits=r.exact_odds_ratio[1:], one=r.fisher_one_tail, two=r.fisher_two_tail)


def stratified(t):
    r = oes.stratified(t)
    return dict(odds=r.odds_ratio, risk=r.risk_ratio, exact=r.exact_odds_ratio, x2=r.uncorrected, corrected=r.corrected, oddsAgree=r.odds_ratio_homogeneity,
                riskAgree=r.risk_ratio_homogeneity, breslowDay=r.breslow_day_tarone)


def matched_pairs(f, g):
    r = oes.matched_pairs(f, g)
    return dict(odds=r.odds_ratio, exact=r.exact_odds_ratio, mcnemar=r.mcnemar, corrected=r.mcnemar_corrected, one=r.exact_one_tail, two=r.exact_two_tail)


def rows_by_columns(t):
    r = oes.chi_square(t)
    return dict(x2=r.test, lowest=r.lowest_expected, fisher=oes.fisher_exact(t))


def compare_means(g):
    r = oes.compare(g)
    flat = lambda m: None if m is None else [*m.difference, *m.t]
    return dict(groups=r.groups, anova=r.anova, bartlett=r.bartlett, kruskal=r.kruskal_wallis, equal=flat(r.equal_variance), unequal=flat(r.unequal_variance))


def survey(strata, clusters, w, row, col, y):
    d = oes.SurveyDesign(len(w), strata, clusters, w)
    r, diff = oes.survey_ratios(d, row, col), oes.survey_mean_difference(d, y, row)
    mean = lambda m: [*m.mean, m.standard_error]
    cells = [[c.count, c.weighted_count, *c.percent, c.standard_error, c.logit_lower, c.logit_upper, c.column_percent, c.design_effect] for c in oes.survey_table(d, row, col)]
    return dict(df=d.degrees_of_freedom, single=d.single_cluster_strata, cells=cells, odds=r.odds_ratio, risk=r.risk_ratio, rd=[*r.risk_difference, r.risk_difference_error],
                mean=mean(oes.survey_means(d, y)[0]), means=[mean(m) for m in oes.survey_means(d, y, row)], diff=[*diff[0], diff[1]])


def survival(t, e, g):
    r = oes.compare_survival(t, e, g)
    return dict(logrank=r.log_rank, wilcoxon=r.wilcoxon, curves=[[[p.time, p.survival, p.standard_error] for p in c.points if p.events] for c in r.curves])


RUN = {
    "binomial": lambda *a: dict(p=oes.binomial(*a)), "poisson": lambda *a: dict(p=oes.poisson(*a)),
    "exactProportion": lambda *a: dict(ci=oes.exact_proportion(*a)), "wilson": lambda *a: dict(ci=oes.wilson_proportion(*a)),
    "fleiss": lambda *a: dict(ci=oes.fleiss_proportion(*a)), "frequencyLimits": lambda *a: dict(ci=oes.frequency_limits(*a)),
    "twoByTwo": two_by_two, "stratified": stratified, "trend": lambda *a: (lambda r: dict(x2=r.trend, odds=r.odds_ratios))(oes.trend(*a)), "matchedPairs": matched_pairs,
    "cochranQ": lambda m: dict(q=oes.cochran_q(m)), "rowsByColumns": rows_by_columns,
    "twoGroups": lambda *a: dict(sizes=[n for g in sample_size.two_groups(*a) for n in g]), "populationSurvey": lambda *a: dict(n=sample_size.population_survey(*a)),
    "compareMeans": compare_means, "oneSampleT": lambda v: dict(t=oes.one_sample_t(v)), "survey": survey,
    "epiWeek": lambda d: dict(week=oes.epi_week(datetime.date.fromisoformat(d))),
    "growth": lambda *a: dict(z=growth.z_score(*a), who=growth.z_score_who(*a), percentile=growth.percentile(growth.z_score(*a))),
    "linear": linear, "logistic": lambda y, x, w: ratio_model(oes.logistic(y, terms(x), w)), "logBinomial": lambda y, x, w: ratio_model(oes.log_binomial(y, terms(x), w)),
    "matched": lambda y, s, x: ratio_model(oes.matched(y, s, terms(x))), "cox": lambda t, e, x, s, start, ties: ratio_model(oes.cox(t, e, terms(x), s, start=start, ties=ties)),
    "survival": survival, "pearson": lambda x, y: (lambda r: dict(r=r.r, p=r.t.p_value))(oes.pearson(x, y)), "spearman": lambda x, y: (lambda r: dict(r=r.r, p=r.t.p_value))(oes.spearman(x, y)),
}
# The C# version has its own distribution functions to check. This one uses SciPy's, which is also where these answers came from.
NOT_IN_PYTHON = {"chi2", "t", "f", "normal", "normalQuantile", "tQuantile"}


def differences(got, want, tol, slack, at):
    if isinstance(want, list):
        got = list(got)
        if len(got) != len(want):
            return [f"{at}: {len(got)} values, expected {len(want)}"]
        return [d for i, (g, w) in enumerate(zip(got, want)) for d in differences(g, w, tol, slack, f"{at}[{i}]")]
    if want is None:
        ok = math.isnan(got)
    elif want == "inf":
        ok = got == math.inf
    else:
        ok = abs(got - want) <= max(tol * abs(want), 1e-9 if want == 0 else slack)
    return [] if ok else [f"{at}: got {got!r}, expected {want!r}"]


def check(cases, tolerance):
    bad = []
    for c in cases:
        got = RUN[c["method"]](*c["args"])
        for name, want in c["expect"].items():
            bad += differences(got[name], want, *tolerance(c), f"{str(c['args'])[:80]} {name}")
    assert cases and not bad, f"{len(bad)} wrong in {len(cases)} cases\n" + "\n".join(bad[:12])


def test_every_method_is_covered():
    assert {c["method"] for c in CASES} == set(RUN) - {"twoByTwo"} | NOT_IN_PYTHON


@pytest.mark.parametrize("method", sorted({c["method"] for c in CASES} - NOT_IN_PYTHON))
def test_matches_independent_answers(method):
    # The survey answers come from numerical differentiation, so they are only good to about 7 figures
    check([c for c in CASES if c["method"] == method], lambda c: (1e-7 if method == "survey" else 1e-8, 1e-9 if method in FITTED else 0))


@pytest.mark.parametrize("method", ["twoByTwo", "binomial", "linear", "logistic"])
def test_matches_cdcs_published_answers(method):
    check([c for c in CDC if c["method"] == method], lambda c: (0, c["within"]))


def two_by_two_row(row):
    number = lambda s: math.nan if s == "" else float(s)
    r, want = oes.two_by_two(*map(int, row[:4])), [number(s) for s in row[4:]]
    got = [r.fisher_one_tail, r.fisher_two_tail, r.mid_p, r.exact_odds_ratio.value, r.exact_odds_ratio.lower, r.mid_p_odds_ratio.lower, r.exact_odds_ratio.upper, r.mid_p_odds_ratio.upper,
           r.uncorrected.statistic, r.mantel_haenszel.statistic, r.yates.statistic, r.uncorrected.p_value, r.mantel_haenszel.p_value, r.yates.p_value,
           *r.odds_ratio, *r.risk_ratio, *r.risk_difference, r.lowest_expected]
    assert len(got) == len(want)
    return [f"{row[:4]} #{i}: {g!r} vs {w!r}" for i, (g, w) in enumerate(zip(got, want)) if not (g == w or math.isnan(g) and math.isnan(w) or abs(g - w) <= max(1e-8 * abs(w), 1e-12))]


def test_two_by_two_matches_independent_answers():
    rows = list(csv.reader(open(DATA / "twobytwo.csv")))[1:]
    assert len(rows) > 7000
    with ProcessPoolExecutor(max_workers=8) as pool:
        bad = [b for found in pool.map(two_by_two_row, rows, chunksize=50) for b in found]
    assert not bad, f"{len(bad)} wrong\n" + "\n".join(bad[:12])
