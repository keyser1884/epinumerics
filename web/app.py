"""Runs the page's calculators. It only lays out results: every number comes from epinumerics.

run(id, values) returns tables, a note and the Python that gives the same answer. Cell kinds are n (a number),
p (a p-value), i (a whole number) and pc (a percentage).
"""
import json
import math

import epinumerics as epi
from epinumerics import sample_size

LIMITS = [["Estimate", "n"], ["95% lower", "n"], ["95% upper", "n"]]
CHI = [["Chi-square", "n"], ["p-value", "p"]]


def table(title, columns, rows):
    return dict(title=title, columns=columns, rows=[[name, *cells] for name, *cells in rows])


def chi(name, t):
    return name, t.statistic, t.p_value


def share(v):
    """A percentage as a proportion, without stray digits such as 0.07 becoming 0.07000000000000001."""
    return float(f"{v / 100:.12g}")


def check_percentages(*values):
    if not all(0 < v < 100 for v in values):
        raise ValueError("Percentages must be above 0 and below 100.")


def low_counts(e):
    return f"The lowest expected count is {e:.1f}. Below 5, chi-square may not be reliable, so use the Fisher exact result." if e < 5 else ""


def two_by_two(rows):
    cells = [int(x) for row in rows for x in row]
    r = epi.two_by_two(*cells)
    return [
        table("Odds and risk", LIMITS, [("Odds ratio", *r.odds_ratio), ("Odds ratio, exact (mid-P limits)", *r.mid_p_odds_ratio), ("Odds ratio, exact (Fisher limits)", *r.exact_odds_ratio),
                                        ("Risk ratio", *r.risk_ratio), ("Risk difference (%)", *(100 * v for v in r.risk_difference))]),
        table("Tests", CHI, [chi("Uncorrected", r.uncorrected), chi("Mantel-Haenszel", r.mantel_haenszel), chi("Yates corrected", r.yates), ("Fisher exact, two-tailed", None, r.fisher_two_tail),
                             ("Fisher exact, one-tailed", None, r.fisher_one_tail), ("Mid-P exact, one-tailed", None, r.mid_p)]),
    ], low_counts(r.lowest_expected), f"epi.two_by_two({', '.join(map(str, cells))})"


def stratified(rows):
    t = [tuple(int(x) for x in row) for row in rows]
    r = epi.stratified(t)
    return [
        table("All groups together", LIMITS, [("Odds ratio (Mantel-Haenszel)", *r.odds_ratio), ("Odds ratio, exact", *r.exact_odds_ratio), ("Risk ratio (Mantel-Haenszel)", *r.risk_ratio)]),
        table("Tests", CHI, [chi("Uncorrected", r.uncorrected), chi("Corrected", r.corrected)]),
        table("Do the groups differ?", CHI, [chi("Odds ratios", r.odds_ratio_homogeneity), chi("Odds ratios (Breslow-Day-Tarone)", r.breslow_day_tarone), chi("Risk ratios", r.risk_ratio_homogeneity)]),
    ], "At least one group’s ratios differ from the others, so a single combined ratio may mislead." if r.breslow_day_tarone.p_value < 0.05 else "", f"epi.stratified({t})"


def larger(rows):
    t = [[int(x) for x in row] for row in rows]
    r = epi.chi_square(t)
    note, tests = "", [["Chi-square", r.test.statistic, r.test.df, r.test.p_value]]
    try:
        tests.append(["Fisher exact", None, None, epi.fisher_exact(t)])
        note = low_counts(r.lowest_expected)
    except epi.TooLargeError:
        note = "This table is too large for Fisher’s exact test here."
        if r.lowest_expected < 5:
            note += f" The lowest expected count is {r.lowest_expected:.1f}. Below 5, chi-square may not be reliable."
    return [table("Tests", [["Statistic", "n"], ["Degrees of freedom", "i"], ["p-value", "p"]], tests)], note, f"epi.chi_square({t})\nepi.fisher_exact({t})"


def trend(rows):
    scores, cases, controls = ([row[i] for row in rows] for i in range(3))
    cases, controls = [int(x) for x in cases], [int(x) for x in controls]
    r = epi.trend(scores, cases, controls)
    return [table("Test for trend", CHI, [chi("Trend", r.trend)]), table("Against the first level", [["Odds ratio", "n"]], [(f"Score {s:g}", o) for s, o in zip(scores, r.odds_ratios)])], "", f"epi.trend({scores}, {cases}, {controls})"


def matched_pairs(f, g):
    r = epi.matched_pairs(f, g)
    return [table("Odds ratio", LIMITS, [("Odds ratio", *r.odds_ratio), ("Odds ratio, exact limits", *r.exact_odds_ratio)]),
            table("Tests", CHI, [chi("McNemar", r.mcnemar), chi("McNemar, corrected", r.mcnemar_corrected), ("Exact, two-tailed", None, r.exact_two_tail), ("Exact, one-tailed", None, r.exact_one_tail)])
            ], "One of the counts is 0, so 0.5 was added to both for everything but the exact results." if 0 in (f, g) else "", f"epi.matched_pairs({f}, {g})"


def proportion(x, n):
    methods = [("Exact (Clopper-Pearson)", epi.exact_proportion), ("Wilson", epi.wilson_proportion), ("Fleiss", epi.fleiss_proportion)]
    return [table("Percentage", [[name, "pc"] for name, _ in LIMITS], [(name, *(100 * v for v in f(x, n))) for name, f in methods])], "", "\n".join(f"epi.{f.__name__}({x}, {n})" for _, f in methods)


def tails(r, x):
    return [table("Probability", [["p-value", "p"]], [(f"{x} or more", r.at_least), (f"{x} or fewer", r.at_most), (f"Exactly {x}", r.exactly), ("Two-tailed", r.two_tail)])]


def binomial(x, n, p):
    if p > 100:
        raise ValueError("The expected percentage can't be more than 100.")
    return tails(epi.binomial(x, n, share(p)), x), f"You’d expect about {n * p / 100:.1f}.", f"epi.binomial({x}, {n}, {share(p)})"


def poisson(x, e):
    return tails(epi.poisson(x, e), x), "", f"epi.poisson({x}, {e})"


def two_groups(p1, p2, ratio, power, conf):
    check_percentages(p1, p2, power, conf)
    args = f"{share(p1)}, {share(p2)}, power={share(power)}, ratio={ratio}, confidence={share(conf)}"
    r = sample_size.two_groups(share(p1), share(p2), power=share(power), ratio=ratio, confidence=share(conf))
    names = [("Kelsey", r.kelsey), ("Fleiss", r.fleiss), ("Fleiss, corrected", r.fleiss_corrected)]
    return [table("People needed", [["Cases or exposed", "i"], ["Controls or unexposed", "i"], ["Total", "i"]], [(name, *g, g.total) for name, g in names])], "", f"epi.sample_size.two_groups({args})"


def survey(pop, p, margin, deff, clusters):
    check_percentages(p, margin)
    n = sample_size.population_survey(pop, share(p), share(margin), design_effect=deff, clusters=clusters)
    rows = [("People per cluster", n), ("Total", n * clusters)] if clusters > 1 else [("People", n)]
    return [table("People needed", [["95% confidence", "i"]], rows)], "", f"epi.sample_size.population_survey({pop}, {share(p)}, {share(margin)}, design_effect={deff}, clusters={clusters})"


RUN = {"two-by-two": two_by_two, "stratified": stratified, "larger": larger, "trend": trend, "matched-pairs": matched_pairs, "proportion": proportion, "binomial": binomial, "poisson": poisson,
       "two-groups": two_groups, "survey": survey}


def tidy(v):
    if isinstance(v, float) and not math.isfinite(v):
        return "undefined" if math.isnan(v) else "infinite"
    return v


def run(name: str, values: str) -> str:
    """values is JSON: a list of rows for a grid, or a dictionary of fields. So is what comes back."""
    v = json.loads(values)
    try:
        tables, note, code = RUN[name](**v) if isinstance(v, dict) else RUN[name](v)
    except ValueError as e:
        return json.dumps(dict(error=str(e)))
    for t in tables:
        t["rows"] = [[tidy(float(x) if hasattr(x, "dtype") else x) for x in row] for row in t["rows"]]
    return json.dumps(dict(tables=tables, note=note, code="import epinumerics as epi\n\n" + code), allow_nan=False)
