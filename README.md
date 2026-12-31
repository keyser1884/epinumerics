# EpiNumerics

A Python library of the statistical methods in Epi Info 7, the epidemiology package that CDC [stopped supporting](https://www.cdc.gov/epiinfo/index.html) in September 2025. It covers 2x2 and stratified tables, sample sizes, regression, survival analysis and complex surveys. There are also [calculators](https://epinumerics.netlify.app) that run in a browser.

It isn't a replacement for Epi Info as a whole. There are no forms, data entry, maps or charts.

## Status

The methods are those of Epi Info, which was developed by epidemiologists at CDC. This project converts them to Python and corrects the errors found along the way. AI tools were used in the conversion and testing.

The library has been thoroughly tested. Its results are checked against more than 8,000 independently calculated cases and CDC's own published test results, and CDC's original code was run for comparison. See [Testing](#testing) and [Differences from Epi Info](#differences-from-epi-info).

It will stay below version 1.0.0 until it has been independently verified by epidemiologists. If you can help with that, or you find a mistake, please [open an issue](https://github.com/keyser1884/epinumerics/issues).

This is an independent project. It has no connection with CDC, and CDC hasn't reviewed it.

## Installation

EpiNumerics is on [PyPI](https://pypi.org/project/epinumerics/). It needs Python 3.10 or later, NumPy and SciPy.

```
pip install epinumerics
```

## Use

The [walkthrough](https://epinumerics.netlify.app/guide/) works through a small outbreak. In brief, from counts:

```python
import epinumerics as epi

r = epi.two_by_two(1280, 480, 320, 1920)
r.exact_odds_ratio   # Estimate(value=15.985, lower=13.618, upper=18.803), rounded
r.fisher_two_tail
```

From a pandas line list with one row per person:

```python
counts = epi.count_two_by_two(people["ate_chicken"], people["ill"])
epi.to_frame(epi.two_by_two(*counts))

model = epi.logistic(people["ill"], [
    epi.numeric("age", people["age"]),
    epi.categorical("site", people["site"]),
])
model.ratios["age"]  # odds ratio per year of age, with 95% limits
```

Lists and NumPy arrays work too. pandas is only needed for `to_frame`.

An undefined result is `nan` and an infinite one is `inf`. Unusable input raises `ValueError`. A model that can't be fitted raises `ModelError`, which is a kind of `ValueError`.

[The example notebook](https://github.com/keyser1884/epinumerics/blob/main/examples/fabric_notebook.ipynb) works through a made-up outbreak. It is written for Microsoft Fabric, but hasn't been run there. The code has been tested outside Fabric, with Spark 3.5 and 4.0.

## Contents

| | |
|---|---|
| Tables | `two_by_two`, `stratified`, `trend`, `matched_pairs`, `cochran_q`, `chi_square`, `fisher_exact`, `cross_tabulate` |
| Rates | `binomial`, `poisson`, `exact_proportion`, `wilson_proportion`, `fleiss_proportion`, `frequency_limits` |
| Sample size | `sample_size.two_groups`, `sample_size.population_survey` |
| Means | `describe`, `compare`, `one_sample_t`, `kruskal_wallis` |
| Regression | `linear`, `logistic`, `matched`, `log_binomial`, `pearson`, `spearman` |
| Survival | `kaplan_meier`, `compare_survival`, `cox` |
| Surveys | `SurveyDesign`, `survey_frequencies`, `survey_table`, `survey_ratios`, `survey_means`, `survey_mean_difference` |
| Line lists | `count_two_by_two`, `count_strata`, `to_frame` |
| Other | `growth`, `epi_week` |

## Things to know

- Missing values aren't accepted. Remove those records first, except in surveys.
- To look at a subgroup of a survey, keep everyone in the design and give people outside the subgroup a weight of 0. Deleting them makes the standard errors wrong.
- Weights in regression and survival analysis are counts of identical records. For sampling weights, use `SurveyDesign`.
- In a case-control study, use the odds ratio. The risk ratio and risk difference don't apply.
- `growth` needs reference tables from you. WHO's aren't included because I couldn't find a licence that allows it.

## Large data

Time and memory grow roughly in line with the number of records. These timings are from a desktop PC with 16 GB of memory:

| | 1 million records | 10 million records |
|---|---|---|
| 2x2 table from a line list | under 1 second | 3 seconds |
| Logistic regression, 3 variables | 2 seconds | 20 seconds |
| Cox regression, 2 variables | 3 seconds | 35 seconds |
| Survey means, 5 groups | 2 seconds | 25 seconds |

The data has to fit in memory. If it doesn't, count identical records first and pass the counts as weights, as the notebook does.

Some exact methods can't be used on large problems, and raise `TooLargeError`. Fisher's test stops somewhere above 300 people in a 3x3 table, or 75 in a 5x5, though `max_steps` raises the limit. Matched regression won't take sets of many thousands.

## Testing

`conformance/` holds inputs and expected answers as plain data files, which could be used to test a version in any language. Most of the answers were worked out separately, using exact arithmetic, SciPy, statsmodels and textbook formulas. The rest are CDC's own, from Epi Info's test files. SciPy is used on both sides in places, so those checks aren't fully independent.

To run the tests from a copy of the repository:

```
pip install -e .[test]
pytest
```

## Differences from Epi Info

Some answers differ from Epi Info's, mostly because of errors in its published code. [DIFFERENCES.md](https://github.com/keyser1884/epinumerics/blob/main/DIFFERENCES.md) lists them, and `evidence/` has what's needed to reproduce the ones confirmed by running that code.

The survival curves Epi Info draws from a Cox model haven't been carried over.

## Website

[epinumerics.netlify.app](https://epinumerics.netlify.app) has ten of the calculators and the walkthrough. Its source is in `web/`. The calculations run in the browser using [Pyodide](https://pyodide.org), so the numbers entered aren't sent anywhere. `python web/build.py` builds the site in `web/dist` for any static host that lets you set headers. It needs the `build` package. The first visit downloads about 30 MB.

## Licence

Apache 2.0. Based on [Epi Info Community Edition](https://github.com/Epi-Info/Epi-Info-Community-Edition), which has the same licence. The calculator page's font, Hanken Grotesk, is under the SIL Open Font License 1.1.
