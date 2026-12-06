"""Download market data from free public sources.

- FRED CSV endpoint (no API key): Treasury CMT yields, SOFR, USD/EUR, ICE BofA spreads.
- Yahoo Finance through ``yfinance``: SPY daily close and dividend-adjusted close.

Every fetcher returns a long DataFrame with columns ``[source, series_id, date, value]``.
Missing observations (FRED writes ``.``) are kept as NaN so the data-quality layer can see
them. Any failure raises ``DataSourceError``: the pipeline stops rather than continue on
partial data.
"""

from __future__ import annotations

import io
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

LONG_COLUMNS = ["source", "series_id", "date", "value"]


class DataSourceError(RuntimeError):
    """A data source could not be reached or returned something unexpected."""


def http_get(url: str, user_agent: str, timeout_s: float = 60, retries: int = 3) -> str:
    """GET ``url`` and return the body as text, retrying with linear backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if resp.status != 200:
                    raise DataSourceError(f"HTTP {resp.status} for {url}")
                return resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, ConnectionError, DataSourceError) as err:
            last_err = err
            log.warning("GET %s failed (attempt %d/%d): %s", url, attempt, retries, err)
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise DataSourceError(f"GET {url} failed after {retries} attempts: {last_err}")


def parse_fred_csv(text: str, series_id: str) -> pd.DataFrame:
    """Parse a FRED ``fredgraph.csv`` body into the long format.

    The first column is the date (named ``observation_date`` or ``DATE`` depending on the
    FRED version). ``.`` marks a missing value. Any other non-numeric value is an error.
    """
    raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if raw.shape[1] != 2 or series_id not in raw.columns:
        raise DataSourceError(
            f"unexpected FRED header for {series_id}: {list(raw.columns)} "
            "(the series id may be wrong or the endpoint may have changed)"
        )
    vals = raw[series_id].str.strip()
    missing = vals.isin([".", ""])
    num = pd.to_numeric(vals.where(~missing), errors="coerce")
    bad = num.isna() & ~missing
    if bad.any():
        examples = raw.loc[bad].head(3).to_dict("records")
        raise DataSourceError(f"non-numeric values in FRED {series_id}: {examples}")
    return pd.DataFrame(
        {
            "source": "fred",
            "series_id": series_id,
            "date": pd.to_datetime(raw.iloc[:, 0]),
            "value": num.astype(float),
        }
    )[LONG_COLUMNS]


def fetch_fred(series_id: str, start: str, fred_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Download one FRED series from ``start`` to the latest observation."""
    url = fred_cfg["url"].format(series_id=series_id, start=start)
    text = http_get(url, fred_cfg["user_agent"], fred_cfg["timeout_s"], fred_cfg["retries"])
    df = parse_fred_csv(text, series_id)
    if df["value"].notna().sum() == 0:
        raise DataSourceError(f"FRED {series_id} returned no observations from {start}")
    return df


def fetch_yahoo(ticker: str, fields: Mapping[str, str], start: str) -> pd.DataFrame:
    """Download daily prices for ``ticker`` from Yahoo Finance via yfinance.

    ``fields`` maps our series id to a yfinance column label, for example
    ``{"SPY": "Close", "SPY_ADJ": "Adj Close"}``.
    """
    import yfinance as yf  # imported lazily: only needed when downloading

    try:
        px = yf.download(
            ticker,
            start=start,
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
        )
    except Exception as err:  # yfinance raises many exception types
        raise DataSourceError(f"yfinance download of {ticker} failed: {err}") from err
    if px is None or px.empty:
        raise DataSourceError(f"yfinance returned no data for {ticker}")
    if isinstance(px.columns, pd.MultiIndex):
        px = px.xs(ticker, axis=1, level=-1)
    frames = []
    for sid, col in fields.items():
        if col not in px.columns:
            raise DataSourceError(f"yfinance result for {ticker} has no column {col!r}")
        s = px[col].astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "source": "yahoo",
                    "series_id": sid,
                    "date": pd.to_datetime(s.index).tz_localize(None).normalize(),
                    "value": s.to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[LONG_COLUMNS]


_YAHOO_FIELD = {"close": "Close", "adj_close": "Adj Close"}


def fetch_all(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Download every series in ``cfg['data']['series']`` and return one long frame."""
    data_cfg = cfg["data"]
    start = str(data_cfg["history_start"])
    frames: list[pd.DataFrame] = []
    yahoo_fields: dict[str, dict[str, str]] = {}
    for sid, spec in data_cfg["series"].items():
        if spec["source"] == "fred":
            log.info("FRED %s", sid)
            frames.append(fetch_fred(sid, start, data_cfg["fred"]))
        elif spec["source"] == "yahoo":
            yahoo_fields.setdefault(spec["ticker"], {})[sid] = _YAHOO_FIELD[spec["field"]]
        else:
            raise DataSourceError(f"unknown source {spec['source']!r} for {sid}")
    for ticker, fields in yahoo_fields.items():
        log.info("Yahoo %s", ticker)
        frames.append(fetch_yahoo(ticker, fields, start))
    out = pd.concat(frames, ignore_index=True)
    out["value"] = out["value"].astype(np.float64)
    return out.sort_values(["source", "series_id", "date"], ignore_index=True)
