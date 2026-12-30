# epinumerics

The statistical methods from CDC's Epi Info 7 as a Python library. It needs NumPy and SciPy.

CDC stopped developing and supporting Epi Info in September 2025. This is an independent project, built with AI. It isn't connected to CDC, and CDC hasn't reviewed it.

```python
import epinumerics as epi

r = epi.two_by_two(1280, 480, 320, 1920)
r.exact_odds_ratio        # Estimate(value=15.985, lower=13.618, upper=18.803)
r.fisher_two_tail

m = epi.logistic(ill, [epi.numeric("age", age), epi.categorical("sex", sex)])
m.ratios["age"]           # odds ratio with its 95% limits
```

Lists, NumPy arrays and pandas columns all work. Undefined results are `nan` and infinite ones are `inf`. Input that can't be used raises `ValueError`, and a model with no answer raises `ModelError`; both say why.

Remove records with missing values first.

Fisher's exact test raises `TooLargeError` on large tables with many rows and columns, such as 5x5 with 100 people. `max_steps` raises the limit.

## Ways to use it

- **From Python**, as above.
- **From records.** `count_two_by_two` and `count_strata` turn a line list into counts, and `to_frame` turns any result into a pandas DataFrame:

  ```python
  counts = epi.count_two_by_two(people["ate_chicken"], people["ill"])
  epi.to_frame(epi.two_by_two(*counts))
  ```

- **In a Fabric notebook.** [examples/fabric_notebook.ipynb](examples/fabric_notebook.ipynb) is a worked outbreak analysis for Python or PySpark notebooks. Its code has been run on the Python and package versions in Fabric Runtime 1.3, and with Spark 3.5 and Delta tables on a PC. It hasn't been run in Fabric itself.
- **In a browser.** `web/` has ten of the calculators on one page, with no server behind it. This library does the calculations in the browser, using [Pyodide](https://pyodide.org). `python web/build.py` puts the page in `web/dist`, which can go on any static web host. The first visit downloads about 25 MB of Python from a public CDN; what people type isn't sent anywhere.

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

Apache 2.0.
