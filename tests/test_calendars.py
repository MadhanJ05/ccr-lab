"""Holiday calendars match the published 2024 schedules."""

import pandas as pd

from ccr.data.calendars import business_days, holidays

NYSE_2024 = [
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
    "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
]  # fmt: skip
FED_2024 = [
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19",
    "2024-07-04", "2024-09-02", "2024-10-14", "2024-11-11", "2024-11-28", "2024-12-25",
]  # fmt: skip


def test_nyse_2024_holidays():
    got = holidays("nyse", "2024-01-01", "2024-12-31")
    assert list(got.strftime("%Y-%m-%d")) == NYSE_2024


def test_fed_2024_holidays():
    got = holidays("fed", "2024-01-01", "2024-12-31")
    assert list(got.strftime("%Y-%m-%d")) == FED_2024


def test_us_bond_is_fed_plus_good_friday():
    got = holidays("us_bond", "2024-01-01", "2024-12-31")
    assert list(got.strftime("%Y-%m-%d")) == sorted([*FED_2024, "2024-03-29"])


def test_juneteenth_not_an_nyse_holiday_before_2022():
    assert pd.Timestamp("2021-06-18") not in holidays("nyse", "2021-01-01", "2021-12-31")
    assert pd.Timestamp("2022-06-20") in holidays("nyse", "2022-01-01", "2022-12-31")


def test_special_closures_apply_to_named_calendar_and_all():
    sc = {"all": ["2018-12-05"], "nyse": ["2025-01-09"]}
    assert pd.Timestamp("2018-12-05") in holidays("fed", "2018-01-01", "2018-12-31", sc)
    assert pd.Timestamp("2025-01-09") in holidays("nyse", "2025-01-01", "2025-12-31", sc)
    assert pd.Timestamp("2025-01-09") not in holidays("us_bond", "2025-01-01", "2025-12-31", sc)


def test_business_day_count_2024():
    # 262 weekdays in 2024
    assert len(business_days("weekdays", "2024-01-01", "2024-12-31")) == 262
    assert len(business_days("nyse", "2024-01-01", "2024-12-31")) == 262 - 10
    assert len(business_days("us_bond", "2024-01-01", "2024-12-31")) == 262 - 12
