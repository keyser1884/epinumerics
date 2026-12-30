from __future__ import annotations

import datetime
from typing import NamedTuple


class EpiWeek(NamedTuple):
    year: int
    week: int


def epi_week(date) -> EpiWeek:
    """MMWR epidemiological week. Weeks start on Sunday, and week 1 is the first with at least four days in the year.

    Takes one date, or text such as 2026-12-30. For a column, use dates.map(epi_week).
    """
    try:
        if hasattr(date, "astype"):  # NumPy
            date = date.astype("datetime64[D]").item()
        elif isinstance(date, str):
            date = datetime.date.fromisoformat(date)
        date = datetime.date(date.year, date.month, date.day)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("Needs one date, such as 2026-12-30.") from None
    # A week belongs to the year its Wednesday falls in
    wednesday = date + datetime.timedelta(days=3 - date.isoweekday() % 7)
    return EpiWeek(wednesday.year, (wednesday.timetuple().tm_yday - 1) // 7 + 1)
