"""Epidemiological statistics reworked from CDC's Epi Info 7. An independent project, not connected to CDC."""
from . import growth, sample_size
from ._common import Estimate, ModelError, TestResult, TooLargeError
from .epi_week import EpiWeek, epi_week
from .means import Anova, GroupComparison, MeanDifference, Summary, compare, describe, kruskal_wallis, one_sample_t
from .rates import CountProbabilities, binomial, exact_proportion, fleiss_proportion, frequency_limits, poisson, wilson_proportion
from .records import count_strata, count_two_by_two, to_frame
from .regression import (
    Coefficient, Correlation, LinearModel, RatioModel, Term, categorical, interaction, linear, log_binomial, logistic, matched, numeric, pearson, spearman,
)
from .survival import SurvivalComparison, SurvivalCurve, SurvivalPoint, compare_survival, cox, kaplan_meier
from .surveys import (
    SurveyCell, SurveyDesign, SurveyDifference, SurveyMean, SurveyRatios, survey_frequencies, survey_mean_difference, survey_means, survey_ratios, survey_table,
)
from .tables import ChiSquare, MatchedPairs, Stratified, Trend, TwoByTwo, chi_square, cochran_q, cross_tabulate, fisher_exact, matched_pairs, stratified, trend, two_by_two

__version__ = "0.1.0"
__all__ = [name for name in dir() if not name.startswith("_") and name not in ("annotations", "epi_week_module", "means", "rates", "records", "regression", "survival", "surveys", "tables")]
