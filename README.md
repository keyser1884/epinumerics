# OpenEpiStats

The statistical methods from CDC's Epi Info 7 as a library, without the screens, database code or HTML they were mixed into. In C# and Python.

CDC stopped developing and supporting Epi Info in September 2025. This is an independent project, built with AI. It isn't connected to CDC, and CDC hasn't reviewed it. It's also separate from OpenEpi and from the R package EpiStats.

## What's in it

These are the C# names. The Python ones are in [python/README.md](python/README.md).

| | |
|---|---|
| `Tables` | 2x2 tables, stratified 2x2 tables, chi-square for trend, matched pairs, Cochran's Q |
| `RowsByColumns` | Chi-square and Fisher's exact test for larger tables |
| `Rates` | Binomial and Poisson probabilities, confidence limits for proportions |
| `SampleSize` | Case-control, cohort and population survey |
| `Means` | Summaries, t-tests, ANOVA, Bartlett, Kruskal-Wallis |
| `Regression` | Linear, logistic, matched logistic, log-binomial, correlation |
| `Survival` | Kaplan-Meier, log-rank, Wilcoxon, Cox regression |
| `ComplexSamples` | Frequencies, tables and means for stratified, clustered and weighted surveys |
| `Growth` | Growth z-scores and percentiles, using reference tables you supply |
| `EpiWeek` | MMWR week numbers |

```csharp
var r = Tables.TwoByTwo(1280, 480, 320, 1920);
// r.ExactOddsRatio is 15.985, limits 13.618 to 18.803
```

Undefined results are `NaN` and infinite ones are `Infinity`. Input that can't be used throws an exception that says why.

## How it's checked

`conformance/` holds inputs and expected answers as plain data, so a port to any language can be tested against the same file.

- `cases.jsonl` and `twobytwo.csv`: answers worked out separately with exact whole-number arithmetic, SciPy, statsmodels and textbook formulas. `generate.py` writes the first.
- `cdc.jsonl`: answers CDC published with Epi Info's own tests, at the tolerances CDC used.

Both versions are tested against these files. Run `dotnet test csharp/tests/OpenEpiStats.Tests`, or `pip install -e .[test]` and `pytest` in `python/`.

The Python version uses SciPy's distribution functions, and SciPy also produced some of the expected answers, so those aren't an independent check on it. The C# version has its own.

Where Epi Info gives a different answer, `DIFFERENCES.md` says so and why.

## Limits

- Fisher's exact test gives up on large tables with many rows and columns, such as 5x5 with 100 people. It says so rather than guessing.
- Remove records with missing values before calling.
- WHO and CDC growth reference tables aren't included. I couldn't find a licence for the WHO tables that allows it.
- Not carried over yet: the survival curves Epi Info draws from a Cox model, and its arm-circumference z-scores, which nothing in Epi Info uses.
- Means don't take weights. For weighted surveys use `ComplexSamples`.

## Licence

Apache 2.0. Based on [Epi Info Community Edition](https://github.com/Epi-Info/Epi-Info-Community-Edition), also Apache 2.0. The code has been rewritten and the results changed where `DIFFERENCES.md` says.
