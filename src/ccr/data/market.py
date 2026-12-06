"""Read access to clean market data.

``MarketData`` wraps the long ``clean_market`` table and answers the questions the models
ask: the value of a series on a date, a dates x series history, and the latest date on
which a set of series is complete.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ccr.data.quality import to_wide

# CMT tenor label -> FRED series id, in maturity order
CMT_SERIES: dict[str, str] = {
    "1M": "DGS1MO",
    "3M": "DGS3MO",
    "6M": "DGS6MO",
    "1Y": "DGS1",
    "2Y": "DGS2",
    "3Y": "DGS3",
    "5Y": "DGS5",
    "7Y": "DGS7",
    "10Y": "DGS10",
    "20Y": "DGS20",
    "30Y": "DGS30",
}


class MarketDataError(LookupError):
    """Requested market data is not available."""


class MarketData:
    """Clean market data in source units (percent for yields and spreads)."""

    def __init__(self, clean_long: pd.DataFrame) -> None:
        df = clean_long[["series_id", "date", "value"]].copy()
        df["date"] = pd.to_datetime(df["date"])
        self._wide = to_wide(df)

    @property
    def wide(self) -> pd.DataFrame:
        """Dates x series table of clean values (NaN where a series has no value)."""
        return self._wide

    def history(
        self,
        series: Sequence[str],
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Dates x ``series`` between ``start`` and ``end`` (inclusive)."""
        missing = set(series) - set(self._wide.columns)
        if missing:
            raise MarketDataError(f"unknown series: {sorted(missing)}")
        return self._wide.loc[start:end, list(series)]

    def on(self, date: str | pd.Timestamp, series: Sequence[str]) -> pd.Series:
        """Values of ``series`` on ``date``. Raises if any is missing."""
        date = pd.Timestamp(date)
        if date not in self._wide.index:
            raise MarketDataError(f"no market data on {date:%Y-%m-%d}")
        row = self._wide.loc[date, list(series)]
        if row.isna().any():
            raise MarketDataError(f"missing on {date:%Y-%m-%d}: {sorted(row[row.isna()].index)}")
        return row

    def latest_common_date(self, series: Sequence[str]) -> pd.Timestamp:
        """Latest date on which every series in ``series`` has a value."""
        sub = self._wide[list(series)].dropna()
        if sub.empty:
            raise MarketDataError("no date has every requested series")
        return pd.Timestamp(sub.index.max())

    def cmt_par_yields(self, date: str | pd.Timestamp) -> dict[str, float]:
        """Treasury CMT par yields on ``date`` as decimals, keyed by tenor label."""
        row = self.on(date, list(CMT_SERIES.values()))
        return {tenor: float(row[sid]) / 100.0 for tenor, sid in CMT_SERIES.items()}
