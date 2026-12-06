"""Data-quality checks: clean data passes, and every injected fault is caught where it was put."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ccr.data import quality as q
from conftest import synthetic_yield_series, to_long

SPEC = q.SeriesSpec(
    series_id="Y",
    calendar="us_bond",
    change="diff",
    lo=-1.0,
    hi=20.0,
    stale_days=5,
    max_lag_bdays=3,
    mad_floor=0.005,
)
SETTINGS = q.DQSettings(outlier_window=252, outlier_min_periods=60, outlier_threshold=10.0)


@pytest.fixture
def clean_series() -> pd.Series:
    return synthetic_yield_series()


def run_one(s: pd.Series, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    asof = asof if asof is not None else s.index.max()
    return q.run_quality_checks(to_long({"Y": s}), {"Y": SPEC}, SETTINGS, asof)


def test_clean_series_has_no_exceptions(clean_series):
    exc = run_one(clean_series)
    assert exc.empty, exc


def test_missing_business_day_dropped_row(clean_series):
    day = clean_series.index[100]
    exc = q.check_missing_business_days("Y", clean_series.drop(day), "us_bond")
    assert list(exc["date"]) == [day]
    assert set(exc["severity"]) == {"warning"}


def test_missing_business_day_nan_value(clean_series):
    s = clean_series.copy()
    day = s.index[200]
    s.iloc[200] = np.nan
    exc = q.check_missing_business_days("Y", s, "us_bond")
    assert list(exc["date"]) == [day]


def test_holiday_is_not_missing(clean_series):
    # Thanksgiving is not a us_bond business day, so its absence is not an exception
    assert pd.Timestamp("2023-11-23") not in clean_series.index
    assert q.check_missing_business_days("Y", clean_series, "us_bond").empty


def test_stale_run_flagged_once_at_run_start(clean_series):
    s = clean_series.copy()
    i0 = 300
    s.iloc[i0 : i0 + 7] = s.iloc[i0]  # 6 zero changes in a row
    exc = q.check_stale("Y", s, stale_days=5)
    assert len(exc) == 1
    assert exc["date"].iloc[0] == s.index[i0]
    assert "6 observations" in exc["detail"].iloc[0]


def test_short_flat_run_not_flagged(clean_series):
    s = clean_series.copy()
    s.iloc[300:305] = s.iloc[300]  # 4 zero changes, below the limit of 5
    assert q.check_stale("Y", s, stale_days=5).empty


def test_outlier_spike_flagged(clean_series):
    s = clean_series.copy()
    day = s.index[400]
    s.loc[day] += 1.0  # +100 bp bad print, 20x the daily vol
    exc = q.check_outliers("Y", s, "diff", 252, 60, 10.0, 0.005)
    assert day in set(exc["date"])
    # the reversal the next day is also a 10+ MAD move
    assert s.index[401] in set(exc["date"])
    assert len(exc) == 2


def test_outlier_window_excludes_current_point(clean_series):
    # a single huge jump must not be hidden by including itself in the median/MAD
    s = clean_series.copy()
    s.iloc[450:] += 5.0
    exc = q.check_outliers("Y", s, "diff", 252, 60, 10.0, 0.005)
    assert list(exc["date"]) == [s.index[450]]


def test_mad_floor_prevents_infinite_scores():
    days = pd.bdate_range("2021-01-04", periods=200)
    s = pd.Series(0.05, index=days)  # zero-lower-bound style flat series
    s.iloc[150:] = 0.06  # one 1 bp move
    exc = q.check_outliers("Y", s, "diff", 252, 60, 10.0, mad_floor=0.005)
    assert exc.empty  # 1 bp / 0.5 bp floor = score 2
    exc_nofloor = q.check_outliers("Y", s, "diff", 252, 60, 10.0, mad_floor=1e-12)
    assert len(exc_nofloor) == 1


def test_logret_outlier():
    days = pd.bdate_range("2022-01-03", periods=400)
    rng = np.random.default_rng(1)
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=days)
    px.iloc[300:] *= 0.80  # -22% log return in one day
    exc = q.check_outliers("P", px, "logret", 252, 60, 10.0, 0.0005)
    assert list(exc["date"]) == [days[300]]


def test_out_of_range_is_error_and_removed_by_clean(clean_series):
    s = clean_series.copy()
    day = s.index[50]
    s.loc[day] = 55.0  # yield in basis points by mistake
    exc = run_one(s)
    err = exc[exc["check"] == "out_of_range"]
    assert list(err["date"]) == [day]
    assert set(err["severity"]) == {"error"}
    cleaned = q.clean(to_long({"Y": s}), exc)
    assert day not in set(cleaned["date"])
    assert len(cleaned) == len(s) - 1


def test_duplicate_date_is_error_and_clean_keeps_last(clean_series):
    s = clean_series.copy()
    day = s.index[10]
    dup = pd.Series([s.loc[day] + 0.5], index=[day])
    s2 = pd.concat([s, dup]).sort_index(kind="stable")
    exc = q.check_duplicates("Y", s2)
    assert list(exc["date"]) == [day]
    cleaned = q.clean(to_long({"Y": s2}), exc)
    row = cleaned[cleaned["date"] == day]
    assert len(row) == 1
    assert row["value"].iloc[0] == pytest.approx(s.loc[day] + 0.5)


def test_stale_feed(clean_series):
    last = clean_series.index.max()
    asof_ok = last + pd.offsets.BDay(3)
    asof_late = last + pd.offsets.BDay(6)
    assert q.check_freshness("Y", clean_series, asof_ok, "weekdays", 3).empty
    exc = q.check_freshness("Y", clean_series, asof_late, "weekdays", 3)
    assert len(exc) == 1 and exc["date"].iloc[0] == last


def test_curve_inversion_info_flags():
    days = pd.bdate_range("2024-01-01", periods=10)
    short = pd.Series(4.0, index=days)
    long = pd.Series(4.5, index=days)
    long.iloc[[3, 4, 7]] = 3.9
    wide = pd.DataFrame({"S": short, "L": long})
    exc = q.check_curve_inversion(wide, "S", "L")
    assert list(exc["date"]) == list(days[[3, 4, 7]])
    assert set(exc["severity"]) == {"info"}
    np.testing.assert_allclose(exc["value"], -0.1)


def test_full_run_catches_every_injected_fault(clean_series):
    s = clean_series.copy()
    faults = {
        "missing_business_day": s.index[120],
        "out_of_range": s.index[160],
        "stale_value": s.index[250],
        "outlier_change": s.index[350],
    }
    s.loc[faults["missing_business_day"]] = np.nan
    s.loc[faults["out_of_range"]] = -5.0
    s.iloc[250:257] = s.iloc[250]
    s.loc[faults["outlier_change"]] += 2.0
    exc = run_one(s, asof=s.index.max() + pd.offsets.BDay(10))
    for check, day in faults.items():
        hits = exc[(exc["check"] == check) & (exc["date"] == day)]
        assert len(hits) == 1, f"{check} not caught on {day:%Y-%m-%d}"
    assert (exc["check"] == "stale_feed").sum() == 1
    summary = q.summarize(exc)
    assert summary["count"].sum() == len(exc)


def test_specs_from_config_defaults_and_overrides(base_cfg):
    specs, settings = q.specs_from_config(base_cfg)
    assert specs["DGS10"].stale_days == base_cfg["data_quality"]["stale_days"]
    assert specs["DEXUSEU"].max_lag_bdays == 10  # weekly H.10 release
    assert specs["SPY"].mad_floor == base_cfg["data_quality"]["mad_floor"]["logret"]
    assert ("DGS3MO", "DGS10") in settings.inversion_pairs
