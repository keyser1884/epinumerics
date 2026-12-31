# EpiNumerics

The statistical methods from CDC's Epi Info 7 as a Python library, with a calculator page that runs in a browser.

CDC stopped developing and supporting Epi Info in September 2025. This is an independent project, built with AI. It isn't connected to CDC, and CDC hasn't reviewed it.

**No epidemiologist has reviewed it yet.** The numbers have been checked against independent calculations, as described [below](#how-its-checked), but the choice of methods, the wording and the warnings need an expert's eye. If you can help, please [open an issue](https://github.com/keyser1884/epinumerics/issues).

```python
import epinumerics as epi

r = epi.two_by_two(1280, 480, 320, 1920)
r.exact_odds_ratio        # Estimate(value=15.985, lower=13.618, upper=18.803)
r.fisher_two_tail

m = epi.logistic(ill, [epi.numeric("age", age), epi.categorical("sex", sex)])
m.ratios["age"]           # odds ratio with its 95% limits
```

It needs Python 3.10 or later, NumPy and SciPy. It isn't on PyPI yet, so install it from a copy of this repository with `pip install .`

Lists, NumPy arrays and pandas columns all work. Undefined results are `nan` and infinite ones are `inf`. Input that can't be used raises `ValueError`, and a model with no answer raises `ModelError`, which is a kind of `ValueError`. Both say why.

## Before you rely on it

- **Missing values** aren't accepted. Remove those records first, except in surveys.
- **Surveys:** don't delete records to look at a subgroup, or the standard errors will be wrong. Keep everyone in the design, and give people outside the subgroup a weight of 0.
- **Weights** in regression and survival are counts of identical records, not survey weights. For survey weights use `SurveyDesign`.
- **Case-control studies:** use the odds ratio. The risk ratio and risk difference don't apply.
- **Fisher's exact test** raises `TooLargeError` when a table has too many possibilities, such as 3x3 with 450 people or 5x5 with 80. `max_steps` raises the limit, up to 100,000 people.
- **Growth z-scores** need reference tables from you. I couldn't find a licence for WHO's that allows including them.

## Ways to use it

- **From records.** `count_two_by_two` and `count_strata` turn a line list into counts, and `to_frame` turns results into pandas DataFrames:

  ```python
  counts = epi.count_two_by_two(people["ate_chicken"], people["ill"])
  epi.to_frame(epi.two_by_two(*counts))
  ```

- **In a Fabric notebook.** [fabric_notebook.ipynb](https://github.com/keyser1884/epinumerics/blob/main/examples/fabric_notebook.ipynb) is a worked outbreak analysis for Python or PySpark notebooks. Its code has been run on the Python and package versions in Fabric Runtime 1.3, and its Spark and Delta steps with Spark 3.5 and 4.0 on a PC. It hasn't been run in Fabric itself.
- **In a browser.** `web/` has ten of the calculators on one page. This library does the calculations in the browser, using [Pyodide](https://pyodide.org), so there's no server and the numbers people type aren't sent anywhere. `python web/build.py` builds it in `web/dist`, about 30 MB, for any static host that lets you set headers.

## What's in it

| | |
|---|---|
| Tables | `two_by_two`, `stratified`, `trend`, `matched_pairs`, `cochran_q`, `chi_square`, `fisher_exact`, `cross_tabulate` |
| Rates | `binomial`, `poisson`, `exact_proportion`, `wilson_proportion`, `fleiss_proportion`, `frequency_limits` |
| Study design | `sample_size.two_groups`, `sample_size.population_survey` |
| Means | `describe`, `compare`, `one_sample_t`, `kruskal_wallis` |
| Regression | `linear`, `logistic`, `matched`, `log_binomial`, `pearson`, `spearman` |
| Survival | `kaplan_meier`, `compare_survival`, `cox` |
| Surveys | `SurveyDesign` with `survey_frequencies`, `survey_table`, `survey_ratios`, `survey_means`, `survey_mean_difference` |
| Records | `count_two_by_two`, `count_strata`, `to_frame` |
| Other | `growth`, `epi_week` |

Not carried over: the survival curves Epi Info draws from a Cox model, and its arm-circumference z-scores, which nothing in Epi Info uses.

## Large data

Time and memory grow in step with the number of records. On a desktop PC with 16 GB of memory, on made-up data:

| | 1 million records | 10 million records |
|---|---|---|
| Count a line list and analyse the 2x2 table | under 1 second | 3 seconds |
| Logistic regression, 3 variables | 2 seconds | 20 seconds |
| Kaplan-Meier by day, 5 groups | under 1 second | 3 seconds |
| Cox regression, 2 variables | 3 seconds | 35 seconds |
| Survey means, 5 groups | 2 seconds | 25 seconds |

The library works in the memory of one computer. For more records than that, count identical ones first, as the Fabric notebook shows, and pass the counts as weights.

Two exact methods have limits, because their work grows faster than the data. Fisher's test for tables larger than 2x2 is described above. Matched regression refuses sets of many thousands, where `logistic` with the set as a categorical variable gives nearly the same answer.

## How it's checked

`conformance/` holds inputs and expected answers as plain data, so a version in any language can be tested against the same files.

- `cases.jsonl` and `twobytwo.csv` are answers worked out separately, with exact whole-number arithmetic, SciPy, statsmodels and textbook formulas. `generate.py` and `twobytwo.py` write them.
- `cdc.jsonl` holds answers CDC published with Epi Info's own tests, at the tolerances CDC used. It and `cdc-tables.csv` come from `Epi.UnitTests/Data` in Epi Info's repository.

This library uses SciPy's probability functions, and SciPy also produced some of the expected answers, so those aren't an independent check. `requirements.txt` beside them lists the versions used.

To run the tests: `pip install -e .[test]`, then `pytest`.

## Differences from Epi Info

Some answers differ because Epi Info's published code is wrong, and a few on purpose. [DIFFERENCES.md](https://github.com/keyser1884/epinumerics/blob/main/DIFFERENCES.md) lists them. `evidence/` has the program and inputs used to run CDC's code.

## Licence

Apache 2.0. Based on [Epi Info Community Edition](https://github.com/Epi-Info/Epi-Info-Community-Edition), also Apache 2.0. The code has been rewritten and some results changed. The page's font, Hanken Grotesk, is under the SIL Open Font License 1.1.
