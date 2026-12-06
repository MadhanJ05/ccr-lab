"""Expected publication calendars for the data-quality checks.

Three calendars cover the sources used here. Each was checked against the observed gaps in
the FRED and Yahoo data from 2015 to 2026:

- ``fed``: US federal holidays (pandas ``USFederalHolidayCalendar``). Used for the H.10 FX
  series, which is published on Good Friday but not on federal holidays.
- ``us_bond``: federal holidays plus Good Friday. Used for Treasury yields (H.15), SOFR and
  ICE BofA spreads. The bond market closes on Good Friday in most years. In years with an
  early close the series has a value, which is fine: the check only flags missing days.
- ``nyse``: NYSE holidays (no Columbus Day or Veterans Day, Good Friday closed, Juneteenth
  from 2022). Used for SPY.

``special_closures`` adds one-off closures (for example national days of mourning) from
config. Key ``all`` applies to every calendar.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USFederalHolidayCalendar,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)


class USBondHolidayCalendar(AbstractHolidayCalendar):
    """Federal holidays plus Good Friday (approximates the SIFMA bond market calendar)."""

    rules = [*USFederalHolidayCalendar.rules, GoodFriday]


class NYSEHolidayCalendar(AbstractHolidayCalendar):
    """NYSE full-day holidays (rules only; special closures come from config)."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-06-19", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


_CALENDARS: dict[str, type[AbstractHolidayCalendar] | None] = {
    "fed": USFederalHolidayCalendar,
    "us_bond": USBondHolidayCalendar,
    "nyse": NYSEHolidayCalendar,
    "weekdays": None,
}

SpecialClosures = Mapping[str, Sequence[str]]


def holidays(
    calendar: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    special_closures: SpecialClosures | None = None,
) -> pd.DatetimeIndex:
    """Weekday holidays of ``calendar`` between ``start`` and ``end`` inclusive."""
    if calendar not in _CALENDARS:
        raise ValueError(f"unknown calendar {calendar!r}; choose from {sorted(_CALENDARS)}")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    cls = _CALENDARS[calendar]
    hol = cls().holidays(start, end) if cls is not None else pd.DatetimeIndex([])
    extra: list[str] = []
    if special_closures:
        extra += list(special_closures.get("all", []))
        extra += list(special_closures.get(calendar, []))
    if extra:
        ex = pd.DatetimeIndex(pd.to_datetime(extra))
        hol = hol.union(ex[(ex >= start) & (ex <= end)])
    return hol[hol.day_of_week < 5]


def business_days(
    calendar: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    special_closures: SpecialClosures | None = None,
) -> pd.DatetimeIndex:
    """Weekdays between ``start`` and ``end`` inclusive, excluding the calendar's holidays."""
    days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
    return days.difference(holidays(calendar, start, end, special_closures))
