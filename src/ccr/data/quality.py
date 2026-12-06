"""Data-quality checks on raw market data.

Each check takes one series (a ``pd.Series`` of values indexed by date, NaN for a missing
value) and returns a DataFrame of exceptions with columns ``EXCEPTION_COLUMNS``. The checks:

========================  ========  ===========================================================
check                     severity  rule
========================  ========  ===========================================================
duplicate_date            error     the same date appears more than once
out_of_range              error     value outside the hard bounds in config
missing_business_day      warning   expected business day (series calendar) has no value
stale_value               warning   value unchanged for ``stale_days`` consecutive observations
outlier_change            warning   |change - trailing median| / trailing MAD > threshold
stale_feed                warning   last value older than ``max_lag_bdays`` at snapshot time
curve_inversion           info      long yield below short yield (curve shape flag)
========================  ========  ===========================================================

Errors remove the affected value from the clean data. Warnings and info flags are reported
but the value is kept: a large move or an unchanged rate is often real.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from ccr.data.calendars import SpecialClosures, business_days

EXCEPTION_COLUMNS = ["series_id", "date", "check", "severity", "value", "detail"]

SEVERITY: dict[str, str] = {
    "duplicate_date": "error",
    "out_of_range": "error",
    "missing_business_day": "warning",
    "stale_value": "warning",
    "outlier_change": "warning",
    "stale_feed": "warning",
    "curve_inversion": "info",
}


@dataclass(frozen=True)
class SeriesSpec:
    """Data-quality settings for one series."""

    series_id: str
    calendar: str
    change: Literal["diff", "logret"]
    lo: float
    hi: float
    stale_days: int
    max_lag_bdays: int
    mad_floor: float


@dataclass(frozen=True)
class DQSettings:
    """Settings shared by all series."""

    outlier_window: int = 252
    outlier_min_periods: int = 60
    outlier_threshold: float = 10.0
    special_closures: SpecialClosures = field(default_factory=dict)
    inversion_pairs: Sequence[tuple[str, str]] = ()


def specs_from_config(cfg: Mapping[str, Any]) -> tuple[dict[str, SeriesSpec], DQSettings]:
    """Build ``SeriesSpec`` objects and ``DQSettings`` from the config dictionary."""
    dq = cfg["data_quality"]
    specs: dict[str, SeriesSpec] = {}
    for sid, s in cfg["data"]["series"].items():
        change = s["change"]
        specs[sid] = SeriesSpec(
            series_id=sid,
            calendar=s["calendar"],
            change=change,
            lo=float(s["range"][0]),
            hi=float(s["range"][1]),
            stale_days=int(s.get("stale_days", dq["stale_days"])),
            max_lag_bdays=int(s.get("max_lag_bdays", dq["max_lag_bdays"])),
            mad_floor=float(s.get("mad_floor", dq["mad_floor"][change])),
        )
    settings = DQSettings(
        outlier_window=int(dq["outlier_window"]),
        outlier_min_periods=int(dq["outlier_min_periods"]),
        outlier_threshold=float(dq["outlier_threshold"]),
        special_closures=cfg.get("calendars", {}).get("special_closures", {}),
        inversion_pairs=[tuple(p) for p in dq.get("inversion_pairs", [])],
    )
    return specs, settings


def _exceptions(
    series_id: str,
    check: str,
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    values: Sequence[float] | np.ndarray,
    details: Sequence[str],
) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame(
        {
            "series_id": [series_id] * n,
            "date": pd.DatetimeIndex(dates),
            "check": [check] * n,
            "severity": [SEVERITY[check]] * n,
            "value": np.asarray(values, dtype=float),
            "detail": list(details),
        }
    )[EXCEPTION_COLUMNS]


def _empty() -> pd.DataFrame:
    return _exceptions("", "duplicate_date", [], [], [])


def _valid(s: pd.Series) -> pd.Series:
    """Non-missing values, one per date (last one wins), sorted by date."""
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s.sort_index()


def check_duplicates(series_id: str, s: pd.Series) -> pd.DataFrame:
    """Flag every date that appears more than once."""
    dup = s.index.duplicated(keep=False)
    if not dup.any():
        return _empty()
    d = s[dup]
    counts = d.groupby(level=0).size()
    first = d.groupby(level=0).first()
    return _exceptions(
        series_id,
        "duplicate_date",
        counts.index,
        first.to_numpy(),
        [f"date appears {n} times" for n in counts],
    )


def check_range(series_id: str, s: pd.Series, lo: float, hi: float) -> pd.DataFrame:
    """Flag values outside ``[lo, hi]``."""
    v = s.dropna()
    bad = v[(v < lo) | (v > hi)]
    return _exceptions(
        series_id,
        "out_of_range",
        bad.index,
        bad.to_numpy(),
        [f"outside [{lo}, {hi}]"] * len(bad),
    )


def check_missing_business_days(
    series_id: str,
    s: pd.Series,
    calendar: str,
    special_closures: SpecialClosures | None = None,
) -> pd.DataFrame:
    """Flag expected business days with no value, between the first and last valid dates.

    Days before the series starts or after its last value are not flagged here; the
    ``stale_feed`` check covers a feed that stopped.
    """
    v = _valid(s)
    if v.empty:
        return _empty()
    expected = business_days(calendar, v.index[0], v.index[-1], special_closures)
    missing = expected.difference(v.index)
    return _exceptions(
        series_id,
        "missing_business_day",
        missing,
        np.full(len(missing), np.nan),
        [f"no value on a {calendar} business day"] * len(missing),
    )


def check_stale(series_id: str, s: pd.Series, stale_days: int) -> pd.DataFrame:
    """Flag runs where the value is unchanged for at least ``stale_days`` observations.

    One exception per run, dated at the first observation of the run. ``stale_days`` counts
    consecutive zero changes, so 5 means six identical values in a row.
    """
    v = _valid(s)
    if len(v) < stale_days + 1:
        return _empty()
    same = np.r_[False, v.to_numpy()[1:] == v.to_numpy()[:-1]]
    # label runs of consecutive True values
    run_start = same & ~np.r_[False, same[:-1]]
    run_id = np.cumsum(run_start) * same
    dates, values, details = [], [], []
    for rid in np.unique(run_id[run_id > 0]):
        idx = np.flatnonzero(run_id == rid)
        length = len(idx)
        if length >= stale_days:
            i0, i1 = idx[0] - 1, idx[-1]
            dates.append(v.index[i0])
            values.append(v.iloc[i0])
            details.append(
                f"unchanged for {length} observations "
                f"({v.index[i0]:%Y-%m-%d} to {v.index[i1]:%Y-%m-%d})"
            )
    return _exceptions(series_id, "stale_value", dates, values, details)


def daily_changes(s: pd.Series, change: Literal["diff", "logret"]) -> pd.Series:
    """Changes between consecutive valid observations: differences or log returns."""
    v = _valid(s)
    if change == "diff":
        return v.diff().dropna()
    if change == "logret":
        if (v <= 0).any():
            raise ValueError("log returns need strictly positive values")
        return np.log(v).diff().dropna()
    raise ValueError(f"unknown change type {change!r}")


def _rolling_mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def check_outliers(
    series_id: str,
    s: pd.Series,
    change: Literal["diff", "logret"],
    window: int,
    min_periods: int,
    threshold: float,
    mad_floor: float,
) -> pd.DataFrame:
    """Flag daily changes far from their trailing median, measured in trailing MADs.

    score_t = |c_t - median(c_{t-w..t-1})| / max(MAD(c_{t-w..t-1}), mad_floor)

    The window ends the day before, so a jump does not inflate its own yardstick. The first
    ``min_periods`` changes of a series are not scored.
    """
    c = daily_changes(s, change)
    if len(c) <= min_periods:
        return _empty()
    roll = c.rolling(window, min_periods=min_periods)
    med = roll.median().shift(1)
    mad = roll.apply(_rolling_mad, raw=True).shift(1)
    scale = np.maximum(mad, mad_floor)
    score = (c - med).abs() / scale
    hit = score > threshold
    if not hit.any():
        return _empty()
    level = _valid(s).reindex(c.index[hit])
    unit = "pp" if change == "diff" else "log"
    details = [
        f"change {c[d]:+.4f} {unit} is {score[d]:.1f} MADs from trailing median "
        f"({med[d]:+.4f}, MAD {mad[d]:.4f})"
        for d in c.index[hit]
    ]
    return _exceptions(series_id, "outlier_change", c.index[hit], level.to_numpy(), details)


def check_freshness(
    series_id: str,
    s: pd.Series,
    asof: pd.Timestamp,
    calendar: str,
    max_lag_bdays: int,
    special_closures: SpecialClosures | None = None,
) -> pd.DataFrame:
    """Flag a series whose last value is more than ``max_lag_bdays`` business days old."""
    v = _valid(s)
    if v.empty:
        return _exceptions(series_id, "stale_feed", [asof], [np.nan], ["series has no values"])
    last = v.index[-1]
    if last >= asof:
        return _empty()
    lag = len(business_days(calendar, last + pd.Timedelta(days=1), asof, special_closures))
    if lag <= max_lag_bdays:
        return _empty()
    return _exceptions(
        series_id,
        "stale_feed",
        [last],
        [v.iloc[-1]],
        [f"last value is {lag} business days before {asof:%Y-%m-%d} (limit {max_lag_bdays})"],
    )


def check_curve_inversion(
    wide: pd.DataFrame, short_id: str, long_id: str, tol: float = 0.0
) -> pd.DataFrame:
    """Flag dates where ``long_id`` yield is below ``short_id`` yield by more than ``tol``."""
    if short_id not in wide or long_id not in wide:
        return _empty()
    spread = (wide[long_id] - wide[short_id]).dropna()
    inv = spread[spread < -tol]
    return _exceptions(
        f"{long_id}-{short_id}",
        "curve_inversion",
        inv.index,
        inv.to_numpy(),
        [f"{long_id} - {short_id} = {x:+.2f} pp" for x in inv],
    )


def run_quality_checks(
    long_df: pd.DataFrame,
    specs: Mapping[str, SeriesSpec],
    settings: DQSettings,
    asof: pd.Timestamp,
) -> pd.DataFrame:
    """Run every check on every series in ``long_df`` (columns ``series_id, date, value``).

    Returns the exceptions table sorted by series, date and check.
    """
    out: list[pd.DataFrame] = []
    for sid, grp in long_df.groupby("series_id", sort=True):
        sid = str(sid)
        if sid not in specs:
            raise KeyError(f"no data-quality spec for series {sid}")
        sp = specs[sid]
        s = pd.Series(grp["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(grp["date"]))
        s = s.sort_index(kind="stable")
        out += [
            check_duplicates(sid, s),
            check_range(sid, s, sp.lo, sp.hi),
            check_missing_business_days(sid, s, sp.calendar, settings.special_closures),
            check_stale(sid, s, sp.stale_days),
            check_outliers(
                sid,
                s,
                sp.change,
                settings.outlier_window,
                settings.outlier_min_periods,
                settings.outlier_threshold,
                sp.mad_floor,
            ),
            check_freshness(sid, s, asof, sp.calendar, sp.max_lag_bdays, settings.special_closures),
        ]
    if settings.inversion_pairs:
        wide = to_wide(long_df)
        out += [check_curve_inversion(wide, a, b) for a, b in settings.inversion_pairs]
    out = [x for x in out if not x.empty]
    if not out:
        return _empty()
    exc = pd.concat(out, ignore_index=True)
    return exc.sort_values(["series_id", "date", "check"], ignore_index=True)


def to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot a long frame to dates x series (last value wins on duplicates)."""
    dedup = long_df.dropna(subset=["value"]).drop_duplicates(["series_id", "date"], keep="last")
    return dedup.pivot(index="date", columns="series_id", values="value").sort_index()


def clean(long_df: pd.DataFrame, exceptions: pd.DataFrame) -> pd.DataFrame:
    """Build the clean table: drop missing values, duplicate dates and error-severity values.

    Duplicates keep the last row. Warnings and info flags do not change the data.
    """
    df = long_df.dropna(subset=["value"])
    df = df.drop_duplicates(["series_id", "date"], keep="last")
    errors = exceptions[
        (exceptions["severity"] == "error") & (exceptions["check"] != "duplicate_date")
    ]
    if not errors.empty:
        key = pd.MultiIndex.from_frame(errors[["series_id", "date"]])
        mask = pd.MultiIndex.from_frame(df[["series_id", "date"]]).isin(key)
        df = df[~mask]
    return df.sort_values(["series_id", "date"], ignore_index=True)


def summarize(exceptions: pd.DataFrame) -> pd.DataFrame:
    """Counts of exceptions by series and check, with the severity of each check."""
    if exceptions.empty:
        return pd.DataFrame(columns=["series_id", "check", "severity", "count", "first", "last"])
    g = exceptions.groupby(["series_id", "check", "severity"])
    out = g.agg(count=("date", "size"), first=("date", "min"), last=("date", "max"))
    return out.reset_index().sort_values(["severity", "series_id", "check"], ignore_index=True)
