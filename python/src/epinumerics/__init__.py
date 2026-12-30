"""Epidemiological statistics reworked from CDC's Epi Info 7. An independent project, not connected to CDC."""
from . import growth, sample_size
from ._common import Estimate, ModelError, TestResult, TooLargeError
from .epi_week import EpiWeek, epi_week
from .means import compare, describe, kruskal_wallis, one_sample_t
from .rates import binomial, exact_proportion, fleiss_proportion, frequency_limits, poisson, wilson_proportion
from .records import count_strata, count_two_by_two, to_frame
from .regression import categorical, interaction, linear, log_binomial, logistic, matched, numeric, pearson, spearman
from .survival import compare_survival, cox, kaplan_meier
from .surveys import SurveyDesign, survey_frequencies, survey_mean_difference, survey_means, survey_ratios, survey_table
from .tables import chi_square, cochran_q, cross_tabulate, fisher_exact, matched_pairs, stratified, trend, two_by_two

__version__ = "0.1.0"
__all__ = [
    "Estimate", "EpiWeek", "ModelError", "SurveyDesign", "TestResult", "TooLargeError", "binomial", "categorical", "chi_square", "cochran_q", "compare",
    "compare_survival", "count_strata", "count_two_by_two", "cox", "cross_tabulate", "describe", "epi_week", "exact_proportion", "fisher_exact", "fleiss_proportion", "frequency_limits", "growth",
    "interaction", "kaplan_meier", "kruskal_wallis", "linear", "log_binomial", "logistic", "matched", "matched_pairs", "numeric", "one_sample_t", "pearson",
    "poisson", "sample_size", "spearman", "stratified", "survey_frequencies", "survey_mean_difference", "survey_means", "survey_ratios", "survey_table",
    "to_frame", "trend", "two_by_two", "wilson_proportion",
]
