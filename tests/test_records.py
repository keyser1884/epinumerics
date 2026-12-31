import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import epinumerics as epi

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "web"))
import app  # noqa: E402

people = pd.DataFrame([dict(exposed=e, ill=i, clinic=c) for c, t in dict(a=(12, 5, 7, 11), b=(4, 9, 8, 6)).items() for (e, i), n in zip([(1, 1), (1, 0), (0, 1), (0, 0)], t) for _ in range(n)])


def test_counts_from_records():
    assert epi.count_two_by_two(people.exposed, people.ill) == (16, 14, 15, 17)
    assert epi.count_two_by_two(people.exposed.astype("boolean"), people.ill == 1) == (16, 14, 15, 17)
    assert epi.count_strata(people.exposed, people.ill, people.clinic) == dict(a=(12, 5, 7, 11), b=(4, 9, 8, 6))


@pytest.mark.parametrize("gap", [None, math.nan, pd.NA])
def test_missing_values_are_refused(gap):
    yes_no, numbers = pd.Series([1, 0, gap], dtype=object), pd.Series([1.5, 2, gap], dtype=object)
    for run in (lambda: epi.count_two_by_two(yes_no, [1, 0, 1]), lambda: epi.categorical("x", yes_no), lambda: epi.numeric("x", numbers), lambda: epi.describe(numbers)):
        with pytest.raises(ValueError):
            run()


def test_results_as_frames():
    f = epi.to_frame(epi.two_by_two(16, 14, 15, 17)).set_index("measure")
    r = epi.two_by_two(16, 14, 15, 17)
    assert f.loc["odds_ratio", ["value", "lower", "upper"]].tolist() == list(r.odds_ratio)
    assert f.loc["yates", "p_value"] == r.yates.p_value and f.loc["fisher_two_tail", "value"] == r.fisher_two_tail
    m = epi.logistic(people.ill, [epi.numeric("exposed", people.exposed), epi.categorical("clinic", people.clinic)])
    f = epi.to_frame(m)
    assert f.term.tolist() == ["exposed", "clinic (b/a)", "CONSTANT"] and f.ratio[0] == m.ratios["exposed"].value and math.isnan(f.ratio[2])


def test_every_kind_of_result_has_a_frame():
    t, e, g = [5, 8, 3, 9, 4, 7], [1, 0, 1, 1, 1, 0], list("aabbab")
    d = epi.SurveyDesign(6, clusters=[1, 1, 2, 2, 3, 3])
    x, y = [1.0, 3, 2, 5, 4, 6], [2.0, 3, 1, 6, 5, 4]
    results = [epi.stratified([(12, 5, 7, 11), (4, 9, 8, 6)]), epi.trend([0, 1, 2], [3, 4, 9], [9, 5, 4]), epi.matched_pairs(5, 2), epi.chi_square([[5, 6], [7, 8]]), epi.binomial(3, 9, 0.2), epi.exact_proportion(3, 9),
               epi.sample_size.two_groups(0.4, 0.2), epi.describe(x), epi.compare([x, y]), epi.one_sample_t(x), epi.linear(y, [epi.numeric("x", x)]), epi.pearson(x, y), epi.kaplan_meier(t, e, g), epi.compare_survival(t, e, g),
               epi.survey_table(d, g, e), epi.survey_ratios(d, [x == 'a' for x in g], e), epi.survey_mean_difference(d, x, g), epi.survey_means(d, x, g), epi.epi_week(pd.Timestamp("2025-01-01"))]
    for r in results:
        assert len(epi.to_frame(r)), r
    assert epi.to_frame(epi.kaplan_meier(t, e, g)).columns[0] == "group"
    with pytest.raises(TypeError):
        epi.to_frame(3)


CALCULATORS = json.loads((ROOT / "web" / "calculators.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("c", CALCULATORS, ids=lambda c: c["id"])
def test_calculator_page(c):
    out = json.loads(app.run(c["id"], json.dumps(c["grid"]["values"] if "grid" in c else {f["id"]: f["value"] for f in c["fields"]})))
    assert "error" not in out and out["tables"]
    for t in out["tables"]:
        assert all(len(row) == len(t["columns"]) + 1 for row in t["rows"])
    exec(out["code"], {})  # the Python it offers must run
    assert set(app.RUN) == {x["id"] for x in CALCULATORS}


def test_calculator_page_numbers():
    out = json.loads(app.run("two-by-two", "[[1280,480],[320,1920]]"))
    assert out["tables"][0]["rows"][2][1:] == pytest.approx([15.985007, 13.617584, 18.803138], rel=1e-6)
    assert json.loads(app.run("two-by-two", "[[5,0],[0,5]]"))["tables"][0]["rows"][1][1] == "infinite"
    assert "above 0" in json.loads(app.run("two-by-two", "[[0,0],[1,5]]"))["error"]


def page(name, values):
    return json.loads(app.run(name, json.dumps(values)))


def test_calculator_page_shows_crude_adjusted_and_each_group():
    out = page("stratified", [[1, 9, 40, 40], [40, 40, 9, 1]])
    rows = {r[0]: r[1] for r in out["tables"][0]["rows"]}
    assert rows["Odds ratio, crude"] == pytest.approx(41 * 41 / 49 / 49) and rows["Odds ratio, adjusted (Mantel-Haenszel)"] == pytest.approx(1 / 9)
    assert len(out["tables"][1]["rows"]) == 2 and "no clear evidence" in out["note"]
    assert "Report each group separately" in page("stratified", [[20, 5, 5, 20], [5, 20, 20, 5], [0, 9, 0, 9]])["note"]
    assert "zero counts" in page("stratified", [[5, 0, 0, 5], [0, 9, 0, 9]])["note"]


def test_calculator_page_warnings():
    survey = dict(pop=100, p=50, margin=5, deff=3, clusters=1)
    out = page("survey", survey)
    assert out["tables"][0]["rows"] == [["People", 100]] and "everyone" in out["note"]
    assert "smaller margin" in page("survey", {**survey, "pop": 5000, "p": 2})["note"] and "design effect above 1" in page("survey", {**survey, "pop": 50000, "deff": 1, "clusters": 30})["note"]
    assert "A count is 0" in page("two-by-two", [[10, 5], [0, 8]])["note"]
    code = page("larger", (np.ones((8, 8), int) * 9).tolist())["code"]
    assert "fisher" not in code
    for name, values, words in [("binomial", dict(x=5, n=4, p=5), "Cases can’t"), ("proportion", dict(x=0, n=0), "Total people"), ("matched-pairs", dict(f=0, g=0), "At least one"), ("survey", {**survey, "deff": 0}, "Design effect"),
                                ("two-groups", dict(p1=30, p2=100, ratio=1, power=80, conf=95), "Percentages"), ("stratified", [[0, 0, 0, 0], [1, 2, 3, 4]], "Group 1")]:
        assert words in page(name, values)["error"]


def test_fabric_notebook_runs():
    cells = json.loads((ROOT / "examples" / "fabric_notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    shown, space = [], dict(display=lambda x: None)
    space["display"] = shown.append
    for c in cells:
        code = "".join(c["source"])
        if c["cell_type"] == "code" and not code.startswith("%"):
            exec(code, space)
    assert len(shown) >= 5 and all(isinstance(x, pd.DataFrame) and len(x) for x in shown)


def test_guide():
    """Runs the guide's Python in order and checks every answer it shows, to the digits it shows."""
    page = (ROOT / "web" / "guide.html").read_text(encoding="utf-8")
    names, checked = {}, 0
    for block in re.findall(r"<pre data-run><code>(.*?)</code></pre>", page, re.S):
        code = html.unescape(block)
        exec(code, names)
        for expression, shown in re.findall(r"^(\S.*?) +# ([\d(].*)$", code, re.M):
            value = eval(expression, names)
            if shown.startswith("("):
                assert value == eval(shown), expression
            else:
                assert f"{value:.{len(shown.partition('.')[2])}f}" == shown, expression
            checked += 1
    assert checked == 14
