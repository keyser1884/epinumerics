"""Growth z-scores by the LMS method.

No reference tables are included: supply L, M and S from the publisher of the reference you use.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import stats

from ._common import positive


class LMS(NamedTuple):
    l: float
    m: float
    s: float


def z_score(measurement: float, l: float, m: float, s: float) -> float:
    g = math.log(positive(measurement, "measurement") / positive(m, "m"))
    positive(s, "s")
    return (g + l * g * g / 2) / s if abs(l * g) < 1e-5 else math.expm1(l * g) / (l * s)


def measurement_at(z: float, l: float, m: float, s: float) -> float:
    """The measurement at a given z-score."""
    if abs(l) < 1e-9:
        return m * math.exp(s * z)
    if l * s * z <= -1:
        raise ValueError("No measurement has a z-score this extreme.")
    return m * math.exp(math.log1p(l * s * z) / l)


def z_score_who(measurement: float, l: float, m: float, s: float) -> float:
    """WHO's version, which spaces scores beyond +/-3 by the gap between 2 and 3.

    WHO uses it for weight-based measures, and Epi Info for all.
    """
    z = z_score(measurement, l, m, s)
    if abs(z) <= 3:
        return z
    sign = math.copysign(1, z)
    three, two = measurement_at(3 * sign, l, m, s), measurement_at(2 * sign, l, m, s)
    return sign * (3 + (measurement - three) / (three - two))


def percentile(z: float) -> float:
    """Percentile (0 to 100) for a z-score."""
    return float(100 * stats.norm.cdf(z))


class GrowthReference:
    """One sex's values by age, length or height, joined by straight lines. rows is a list of (x, L, M, S)."""

    def __init__(self, rows):
        self._rows = np.asarray(rows, dtype=float)
        if self._rows.ndim != 2 or self._rows.shape[1] != 4 or not len(self._rows) or not np.isfinite(self._rows).all():
            raise ValueError("Each reference row needs x, L, M and S.")
        if not (np.diff(self._rows[:, 0]) > 0).all():
            raise ValueError("Rows must be in increasing order, with no repeats.")

    def at(self, x: float) -> LMS:
        """Raises ValueError outside the reference, rather than guessing."""
        known = self._rows[:, 0]
        if not known[0] <= x <= known[-1]:
            raise ValueError(f"The reference covers {known[0]:g} to {known[-1]:g}.")
        return LMS(*(float(np.interp(x, known, self._rows[:, i])) for i in (1, 2, 3)))
