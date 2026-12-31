"""Going between tables of records and the library: counts from a line list, and results as pandas DataFrames."""
from __future__ import annotations

import math
from dataclasses import fields, is_dataclass

import numpy as np

from ._common import Estimate, TestResult, flags, labels, same_length
from .means import Anova, MeanDifference
from .regression import CONSTANT, LinearModel, RatioModel
from .survival import SurvivalCurve
from .surveys import SurveyDifference


def count_two_by_two(exposed, ill) -> tuple[int, int, int, int]:
    """The four counts for two_by_two, from one yes/no value per person in each list."""
    x, y = flags(exposed, "exposed"), flags(ill, "ill")
    same_length(len(x), y)
    return int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())


def count_strata(exposed, ill, strata) -> dict[object, tuple[int, int, int, int]]:
    """One set of counts per stratum. Pass its .values() to stratified."""
    x, y = flags(exposed, "exposed"), flags(ill, "ill")
    same_length(len(x), y, strata)
    code, names = labels(strata, "strata")
    counts = np.bincount(4 * code + 2 * ~x + ~y, minlength=4 * len(names)).reshape(-1, 4)
    return {name: tuple(row) for name, row in zip(names, counts.tolist())}


def _entry(v) -> dict:
    if isinstance(v, MeanDifference):
        return {**v.difference._asdict(), **v.t._asdict()}
    if isinstance(v, Anova):
        return dict(statistic=v.f, df=v.between_df, p_value=v.p_value)
    return v._asdict() if hasattr(v, "_asdict") else dict(value=v)


def _flat(record) -> dict:
    out = {}
    for name, v in record._asdict().items():
        if isinstance(v, Estimate):
            out.update({name: v.value, f"{name}_lower": v.lower, f"{name}_upper": v.upper})
        else:
            out[name] = v
    return out


def _rows(result) -> list[dict]:
    if isinstance(result, RatioModel):
        ratios, blank = result.ratios, Estimate(math.nan, math.nan, math.nan)
        return [dict(term=c.name, ratio=r.value, lower=r.lower, upper=r.upper, coefficient=c.value.value, standard_error=c.standard_error, p_value=c.test.p_value)
                for c in result.coefficients for r in [ratios.get(c.name, blank)]]
    if isinstance(result, LinearModel):
        return [dict(term=c.name, coefficient=c.value.value, lower=c.value.lower, upper=c.value.upper, standard_error=c.standard_error, p_value=c.test.p_value) for c in result.coefficients]
    if isinstance(result, SurveyDifference):
        return [_flat(result)]
    if isinstance(result, SurvivalCurve):
        return [dict(group=result.group, **p._asdict()) for p in result.points]
    if isinstance(result, (Estimate, TestResult, MeanDifference, Anova)):
        return [_entry(result)]
    if is_dataclass(result) or hasattr(result, "_asdict"):
        items = [(f.name, getattr(result, f.name)) for f in fields(result)] if is_dataclass(result) else result._asdict().items()
        rows = []
        for name, v in items:
            if type(v) is tuple:
                # Per-level numbers get a row each. Lists of whole results, such as curves, are frames of their own
                rows += [dict(measure=f"{name}_{i}", value=x) for i, x in enumerate(v, 1) if np.isscalar(x)]
            elif v is not None:
                rows.append(dict(measure=name, **_entry(v)))
        return rows
    if isinstance(result, (list, tuple)) and result and all(hasattr(r, "_asdict") for r in result):
        return [row for r in result for row in (_rows(r) if isinstance(r, SurvivalCurve) else [_flat(r)])]
    raise TypeError(f"There's no table for {type(result).__name__}.")


def to_frame(result):
    """A result as a pandas DataFrame, for showing in a notebook or saving. Needs pandas.

    Models give a row per variable, survival curves a row per time, and surveys a row per cell or group. Everything
    else gives a row per measure. Group summaries from compare and curves from compare_survival are left out: pass
    result.groups or result.curves for those. Plain numbers and counts aren't results, so they raise TypeError.
    """
    import pandas as pd

    return pd.DataFrame(_rows(result))
