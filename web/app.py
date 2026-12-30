"""Runs the page's calculators. It only lays out results: every number comes from epinumerics.

run(id, values) returns tables, a note and the Python that gives the same answer. Cell kinds are n (a number),
p (a p-value), i (a whole number) and pc (a percentage).
"""
import json
import math

import epinumerics as epi
from epinumerics import sample_size

VERSION = epi.__version__

LIMITS = [["Estimate", "n"], ["95% lower", "n"], ["95% upper", "n"]]
CHI = [["Chi-square", "n"], ["p-value", "p"]]
ONE_TAIL = "These are in the direction the data points. Use a two-tailed result unless you chose a direction before seeing the data."


def table(title, columns, rows, about=""):
    return dict(title=title, about=about, columns=columns, rows=[[name, *cells] for name, *cells in rows])


def chi(name, t):
    return name, t.statistic, t.p_value


def share(v):
    """A percentage as a proportion, without stray digits such as 0.07 becoming 0.07000000000000001."""
    return float(f"{v / 100:.12g}")


def check_percentages(*values):
    need(all(0 < v < 100 for v in values), "Percentages must be above 0 and below 100.")


def need(ok, message):
    """The library's own messages use its argument names, which the page never shows."""
    if not ok:
        raise ValueError(message)


def lowest(e):
    return f"The lowest expected count is {math.floor(10 * e) / 10:.1f}. Below 5, chi-square may not be reliable"


def zero_counts():
    return "A count is 0, so some ratios are zero, infinite or undefined and have no approximate limits. Use the exact odds ratio and its limits."


def two_by_two(rows):
    cells = [int(x) for row in rows for x in row]
    r = epi.two_by_two(*cells)
    notes = []
    if r.lowest_expected < 5:
        notes.append(lowest(r.lowest_expected) + ", so use the Fisher exact result and the exact odds ratio limits.")
    if 0 in cells:
        notes.append(zero_counts())
    return [
        table("Odds and risk", LIMITS, [("Odds ratio", *r.odds_ratio), ("Odds ratio, exact (mid-P limits)", *r.mid_p_odds_ratio), ("Odds ratio, exact (Fisher limits)", *r.exact_odds_ratio),
                                        ("Risk ratio", *r.risk_ratio), ("Risk difference (%)", *(100 * v for v in r.risk_difference))]),
        table("Two-tailed tests", CHI, [chi("Uncorrected", r.uncorrected), chi("Mantel-Haenszel", r.mantel_haenszel), chi("Yates corrected", r.yates), ("Fisher exact", None, r.fisher_two_tail)]),
        table("One-tailed tests", [["p-value", "p"]], [("Fisher exact", r.fisher_one_tail), ("Mid-P exact", r.mid_p)], ONE_TAIL),
    ], " ".join(notes), f"epi.two_by_two({', '.join(map(str, cells))})"


def stratified(rows):
    t = [tuple(int(x) for x in row) for row in rows]
    for i, group in enumerate(t, 1):
        need(sum(group), f"Group {i} has nobody in it. Remove it or fill it in.")
    r = epi.stratified(t)
    crude = epi.two_by_two(*(sum(x) for x in zip(*t)))

    def one(group):
        try:
            g = epi.two_by_two(*group)
            return (*g.exact_odds_ratio, g.risk_ratio.value)
        except epi.TooLargeError:
            raise
        except ValueError:  # nobody exposed, nobody unexposed, nobody ill or nobody well
            return (math.nan,) * 4

    p = r.breslow_day_tarone.p_value
    if math.isnan(p):
        note = "Whether the groups differ can’t be tested, because of zero counts."
    elif p < 0.05:
        note = "There is evidence that the odds ratio differs between groups (p < 0.05). Report each group separately rather than relying on the combined ratio."
    else:
        note = "There is no clear evidence that the odds ratio differs between groups, but this test often misses real differences when groups are small."
    return [
        table("All groups together", LIMITS, [("Odds ratio, crude", *crude.odds_ratio), ("Odds ratio, adjusted (Mantel-Haenszel)", *r.odds_ratio), ("Odds ratio, adjusted, exact", *r.exact_odds_ratio),
                                              ("Risk ratio, crude", *crude.risk_ratio), ("Risk ratio, adjusted (Mantel-Haenszel)", *r.risk_ratio)],
              "Crude results ignore the groups. If crude and adjusted ratios are clearly different, the difference between groups was distorting the crude one."),
        table("Each group", [["Odds ratio, exact", "n"], ["95% lower", "n"], ["95% upper", "n"], ["Risk ratio", "n"]], [(f"Group {i}", *one(g)) for i, g in enumerate(t, 1)]),
        table("Is there a link, allowing for the groups?", CHI, [chi("Uncorrected", r.uncorrected), chi("Corrected", r.corrected)]),
        table("Do the groups differ?", CHI, [chi("Odds ratios", r.odds_ratio_homogeneity), chi("Odds ratios (Breslow-Day-Tarone)", r.breslow_day_tarone), chi("Risk ratios", r.risk_ratio_homogeneity)]),
    ], note, f"epi.stratified({t})"


def larger(rows):
    t = [[int(x) for x in row] for row in rows]
    r = epi.chi_square(t)
    note, tests, code = "", [["Chi-square", r.test.statistic, r.test.df, r.test.p_value]], f"epi.chi_square({t})"
    try:
        tests.append(["Fisher exact", None, None, epi.fisher_exact(t)])
        code += f"\nepi.fisher_exact({t})"
        if r.lowest_expected < 5:
            note = lowest(r.lowest_expected) + ", so use the Fisher exact result."
    except epi.TooLargeError:
        note = "This table is too large for Fisher’s exact test."
        if r.lowest_expected < 5:
            note += " " + lowest(r.lowest_expected) + "."
    return [table("Tests", [["Statistic", "n"], ["Degrees of freedom", "i"], ["p-value", "p"]], tests)], note, code


def trend(rows):
    scores, cases, controls = ([row[i] for row in rows] for i in range(3))
    cases, controls = [int(x) for x in cases], [int(x) for x in controls]
    r = epi.trend(scores, cases, controls)
    return [table("Test for trend", CHI, [chi("Trend", r.trend)]), table("Against the first level", [["Odds ratio", "n"]], [(f"Score {s:g}", o) for s, o in zip(scores, r.odds_ratios)])], "", f"epi.trend({scores}, {cases}, {controls})"


def matched_pairs(f, g):
    need(f + g, "At least one of the two counts must be above 0.")
    r = epi.matched_pairs(f, g)
    return [table("Odds ratio", LIMITS, [("Odds ratio", *r.odds_ratio), ("Odds ratio, exact limits", *r.exact_odds_ratio)]),
            table("Two-tailed tests", CHI, [chi("McNemar", r.mcnemar), chi("McNemar, corrected", r.mcnemar_corrected), ("Exact", None, r.exact_two_tail)]),
            table("One-tailed test", [["p-value", "p"]], [("Exact", r.exact_one_tail)], ONE_TAIL)
            ], "One of the counts is 0, so 0.5 was added to both for everything but the exact results." if 0 in (f, g) else "", f"epi.matched_pairs({f}, {g})"


def proportion(x, n):
    need(n, "Total people must be above 0.")
    need(x <= n, "The number with the condition can’t be more than total people.")
    methods = [("Exact (Clopper-Pearson)", epi.exact_proportion), ("Wilson", epi.wilson_proportion), ("Fleiss", epi.fleiss_proportion)]
    return [table("Percentage", [[name, "pc"] for name, _ in LIMITS], [(name, *(100 * v for v in f(x, n))) for name, f in methods])], "", "\n".join(f"epi.{f.__name__}({x}, {n})" for _, f in methods)


def tails(r, x):
    return [table("How likely is it?", [["Probability", "p"]], [(f"{x} or more", r.at_least), (f"{x} or fewer", r.at_most), (f"Exactly {x}", r.exactly), ("Two-tailed p-value", r.two_tail)])]


def binomial(x, n, p):
    need(x <= n, "Cases can’t be more than total people.")
    need(p <= 100, "The expected percentage can’t be more than 100.")
    return tails(epi.binomial(x, n, share(p)), x), f"You’d expect about {n * p / 100:.1f}.", f"epi.binomial({x}, {n}, {share(p)})"


def poisson(x, e):
    return tails(epi.poisson(x, e), x), "", f"epi.poisson({x}, {e})"


def two_groups(p1, p2, ratio, power, conf):
    check_percentages(p1, p2, power, conf)
    need(ratio, "Controls per case must be above 0.")
    need(p1 != p2, "The two percentages must be different.")
    args = f"{share(p1)}, {share(p2)}, power={share(power)}, ratio={ratio}, confidence={share(conf)}"
    r = sample_size.two_groups(share(p1), share(p2), power=share(power), ratio=ratio, confidence=share(conf))
    names = [("Kelsey", r.kelsey), ("Fleiss", r.fleiss), ("Fleiss, corrected", r.fleiss_corrected)]
    return [table("People needed", [["Cases or exposed", "i"], ["Controls or unexposed", "i"], ["Total", "i"]], [(name, *g, g.total) for name, g in names])], "", f"epi.sample_size.two_groups({args})"


def survey(pop, p, margin, deff, clusters):
    check_percentages(p, margin)
    need(pop, "Population must be above 0.")
    need(deff, "Design effect must be above 0.")
    need(clusters, "Clusters must be 1 or more.")
    n = sample_size.population_survey(pop, share(p), share(margin), design_effect=deff, clusters=clusters)
    notes = []
    if margin >= min(p, 100 - p):
        notes.append("The margin of error is as large as the percentage itself, so the survey would tell you little. Choose a smaller margin.")
    if clusters > 1 and deff <= 1:
        notes.append("Surveys in clusters usually need a design effect above 1. Use one from a similar survey.")
    if n * clusters >= pop:
        notes.append("This needs everyone in the population.")
        rows = [("People", pop)]
    else:
        rows = [("People per cluster", n), ("Total", n * clusters)] if clusters > 1 else [("People", n)]
    return [table("People needed", [["95% confidence", "i"]], rows)], " ".join(notes), f"epi.sample_size.population_survey({pop}, {share(p)}, {share(margin)}, design_effect={deff}, clusters={clusters})"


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
