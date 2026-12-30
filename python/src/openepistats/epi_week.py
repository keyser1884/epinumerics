from __future__ import annotations

import datetime
from typing import NamedTuple


class EpiWeek(NamedTuple):
    year: int
    week: int


def epi_week(date: datetime.date) -> EpiWeek:
    """MMWR epidemiological week. Weeks start on Sunday, and week 1 is the first with at least four days in the year."""
    # A week belongs to the year its Wednesday falls in
    wednesday = date + datetime.timedelta(days=3 - date.isoweekday() % 7)
    return EpiWeek(wednesday.year, (wednesday.timetuple().tm_yday - 1) // 7 + 1)
