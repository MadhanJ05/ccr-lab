"""Date arithmetic, day counts and payment schedules.

Conventions:
- Model time is ACT/365F years from the valuation date (``year_fraction(d0, d1, "ACT/365F")``).
- Schedules are generated backward from the end date in whole months, so any stub is at the
  front. Dates are not adjusted for business days (a simplification worth at most a couple
  of days of accrual, immaterial for exposure).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

DayCount = str  # "ACT/365F", "ACT/360" or "30/360"


def to_timestamp(d: str | pd.Timestamp | np.datetime64) -> pd.Timestamp:
    """Normalize a date-like value to a midnight ``pd.Timestamp``."""
    return pd.Timestamp(d).normalize()


def add_months(d: pd.Timestamp, months: int) -> pd.Timestamp:
    """Add calendar months, clipping to month end (Jan 31 + 1M = Feb 28/29)."""
    return to_timestamp(d) + pd.DateOffset(months=months)


def year_fraction(d0: pd.Timestamp, d1: pd.Timestamp, convention: DayCount = "ACT/365F") -> float:
    """Accrual fraction between two dates.

    ``30/360`` is the US (bond basis) rule: day 31 becomes 30, and day 31 of the end date
    becomes 30 only if the start date is on day 30 or 31.
    """
    d0, d1 = to_timestamp(d0), to_timestamp(d1)
    if convention == "ACT/365F":
        return (d1 - d0).days / 365.0
    if convention == "ACT/360":
        return (d1 - d0).days / 360.0
    if convention == "30/360":
        day0 = min(d0.day, 30)
        day1 = d1.day
        if day1 == 31 and day0 == 30:
            day1 = 30
        return (360 * (d1.year - d0.year) + 30 * (d1.month - d0.month) + (day1 - day0)) / 360.0
    raise ValueError(f"unknown day count convention: {convention}")


def year_fractions(
    d0: pd.Timestamp, dates: Sequence[pd.Timestamp], convention: DayCount = "ACT/365F"
) -> np.ndarray:
    """Vector of ``year_fraction(d0, d)`` for each date."""
    return np.array([year_fraction(d0, d, convention) for d in dates], dtype=float)


def schedule(start: pd.Timestamp, end: pd.Timestamp, freq_months: int) -> list[pd.Timestamp]:
    """Payment dates from ``start`` (excluded) to ``end`` (included), generated backward.

    Returns the period end dates. The first period may be a short stub if the tenor is not
    a whole number of periods. Example: start 2026-11-23, end 2028-11-23, 6M gives
    [2027-05-23, 2027-11-23, 2028-05-23, 2028-11-23].
    """
    start, end = to_timestamp(start), to_timestamp(end)
    if end <= start:
        raise ValueError("end must be after start")
    if freq_months <= 0:
        raise ValueError("freq_months must be positive")
    dates: list[pd.Timestamp] = []
    k = 0
    while True:
        d = add_months(end, -k * freq_months)
        if d <= start:
            break
        dates.append(d)
        k += 1
    dates.reverse()
    return dates


def tenor_to_months(tenor: str) -> int:
    """Parse a tenor label such as '1M', '6M', '2Y' into months."""
    tenor = tenor.strip().upper()
    n, unit = int(tenor[:-1]), tenor[-1]
    if unit == "M":
        return n
    if unit == "Y":
        return 12 * n
    raise ValueError(f"cannot parse tenor {tenor!r}")
