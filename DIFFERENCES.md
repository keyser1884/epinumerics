# Differences from Epi Info

From the source published on GitHub, downloaded 30 December 2026.

## Confirmed by running Epi Info's code

Inputs and output are in `evidence/`. The 2x2 table faults came from running it on the 7,023 tables in `conformance/twobytwo-inputs.csv`.

| Input | Epi Info's code | Correct | Cause |
|---|---|---|---|
| Stratified exact odds ratio, two strata of 1,000 and 760 people | 0.0000057, limits 1.09 to NaN | 18.87, 14.77 to 24.23 | Numbers too big for the computer to hold (`Strat2X2.vb`). Two strata of 400 were fine and two of 500 were not |
| Exact limits, 2x2 table 1280, 480, 320, 1920 | 9.13 to 9.19 | 13.62 to 18.80 | The same kind of overflow (`SharedResources.cs` `addLogToLog`, `EIExact.vb` `Func`) |
| Matched pairs 10 and 2, two-tailed exact p | 0.0225 | 0.0386 | The equally likely result on the other side is left out (`pmccTable.cs` `twoFish`) |
| Matched pairs 600 and 500, exact p | NaN | 0.0028 | Overflow |
| t-test p-value with 1 degree of freedom, t = 1, one-tailed | 0.091 | 0.25 | A term is added that belongs only from 3 degrees of freedom (`StatLib.vb` `PfromT`) |
| Chi-square p-value, 0.1 with 10 degrees of freedom | 0 | 1.00 | A shortcut meant for large values also catches small ones (`StatLib.vb` `PfromX2`) |
| Poisson, 180 observed and 170 expected | NaN | 0.79 (180 or fewer) | Overflow |
| Binomial, 1,500 of 3,000 | NaN | 0.00000002 (1,500 or more, expecting 45%) | Overflow |
| Infinite odds ratio in a 2x2 table | -1 | Infinity | `INFINITY` is a Boolean, which converts to -1 |
| Small expected count in a 2x2 table | Warning can be missed | Lowest of all four | Compares neighbouring cells, not the lowest so far |
| 2x2 table 20,000, 80,000, 20,447, 79,553 | Fisher, mid-P and exact limits all 0 | Fisher p 0.013, limits 0.95 to 0.99 | Overflow, which the code notices and reports. Half this size was fine (`evidence/Load.cs`) |

## Found by reading the code, not yet run

- **Matched logistic regression:** the formula is right for one case per set, but not for sets with several.
- **Logistic regression:** the score and likelihood ratio tests are wrong when records have weights or missing values. The odds ratios aren't affected.
- **Cox regression:** strata, interactions and time-dependent terms don't work.
- **Kaplan-Meier:** people censored at the same time as an event can be removed too early, depending on how the outcome is coded.
- **Survey tables:** the standard error of the odds ratio is wrong, though its limits are right. With three or more categories, all get the first one's design effect.
- **Growth percentile:** a constant is mistyped, giving 97.4988 where it should be 97.5002.
- **Growth z-scores:** a child outside the reference range gets a score near -1 instead of an error.

## Different on purpose

- The test of whether odds ratios agree (Breslow-Day-Tarone) counts only the groups that can show a difference. Groups where nobody was ill, for example, would otherwise hide a real one. Epi Info always uses the number of groups minus one.
- A 2x2 table where everyone or no one was ill in each group has no limits for the risk difference. The formula would give limits of no width, however few people there were.
- Proportions and risk differences are from 0 to 1, not percentages.
- Fisher's test for larger tables is new code. Epi Info's appears to be a translation of FEXACT, whose terms I couldn't confirm.
- Matched logistic regression handles any number of cases per set exactly.
- Cox regression offers Efron's method for ties as well as Breslow's, which is still the default.
- The unequal-variance t-test uses fractional degrees of freedom directly. Epi Info interpolates between whole numbers.
- Kaplan-Meier adds standard errors and medians.
- Survey strata with one cluster add nothing to the variance, for means as well as tables, and the number of them is reported.
- Sample sizes use exact normal values rather than approximations, which could change a result by one person.

## Kept

- 1.96 for 95% limits on 2x2 tables, stratified tables, matched pairs and Wilson and Fleiss proportions.
- Quartiles average the two neighbouring values when the cut falls between them.
- The matched-pairs odds ratio adds 0.5 to both counts when either is 0, for the approximate results only.
