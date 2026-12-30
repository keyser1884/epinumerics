# openepistats

The statistical methods from CDC's Epi Info 7 as a Python library. It needs NumPy and SciPy.

CDC stopped developing and supporting Epi Info in September 2025. This is an independent project, built with AI. It isn't connected to CDC, and CDC hasn't reviewed it.

```python
import openepistats as oes

r = oes.two_by_two(1280, 480, 320, 1920)
r.exact_odds_ratio        # Estimate(value=15.985, lower=13.618, upper=18.803)
r.fisher_two_tail

m = oes.logistic(ill, [oes.numeric("age", age), oes.categorical("sex", sex)])
m.ratios["age"]           # odds ratio with its 95% limits
```

Lists, NumPy arrays and pandas columns all work. Undefined results are `nan` and infinite ones are `inf`. Input that can't be used raises `ValueError`, and a model with no answer raises `ModelError`; both say why.

Remove records with missing values first.

Fisher's exact test raises `TooLargeError` on large tables with many rows and columns, such as 5x5 with 100 people. `max_steps` raises the limit.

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
| Other | `growth`, `epi_week` |

Apache 2.0.
