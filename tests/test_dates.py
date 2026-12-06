"""Day counts and schedules."""

import pandas as pd
import pytest

from ccr.dates import add_months, schedule, tenor_to_months, year_fraction

T = pd.Timestamp


def test_act365_leap_year():
    assert year_fraction(T("2024-01-01"), T("2025-01-01")) == pytest.approx(366 / 365)


def test_act360():
    assert year_fraction(T("2024-01-01"), T("2024-04-01"), "ACT/360") == pytest.approx(91 / 360)


@pytest.mark.parametrize(
    ("d0", "d1", "days"),
    [
        ("2024-01-31", "2024-03-31", 60),  # both 31sts become 30
        ("2024-02-28", "2024-08-31", 183),  # end stays 31 because start is not 30/31
        ("2024-01-15", "2024-07-15", 180),
        ("2023-11-23", "2024-05-23", 180),
    ],
)
def test_30_360_us(d0, d1, days):
    assert year_fraction(T(d0), T(d1), "30/360") == pytest.approx(days / 360)


def test_unknown_daycount_raises():
    with pytest.raises(ValueError):
        year_fraction(T("2024-01-01"), T("2024-02-01"), "ACT/ACT")


def test_add_months_clips_to_month_end():
    assert add_months(T("2024-01-31"), 1) == T("2024-02-29")
    assert add_months(T("2026-11-23"), 6) == T("2027-05-23")


def test_schedule_regular_and_front_stub():
    assert schedule(T("2026-11-23"), T("2028-11-23"), 6) == [
        T("2027-05-23"),
        T("2027-11-23"),
        T("2028-05-23"),
        T("2028-11-23"),
    ]
    # 15 months with 6M periods: 3M front stub
    assert schedule(T("2026-11-23"), T("2028-02-23"), 6) == [
        T("2027-02-23"),
        T("2027-08-23"),
        T("2028-02-23"),
    ]


def test_tenor_parsing():
    assert [tenor_to_months(x) for x in ["1M", "6M", "1Y", "30Y"]] == [1, 6, 12, 360]
    with pytest.raises(ValueError):
        tenor_to_months("5W")
