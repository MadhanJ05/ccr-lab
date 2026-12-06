"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ccr.config import load_config
from ccr.data.calendars import business_days

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def base_cfg() -> dict:
    return load_config(REPO_ROOT / "config" / "base.yaml")


def synthetic_yield_series(
    start: str = "2023-01-02",
    end: str = "2024-12-31",
    calendar: str = "us_bond",
    level: float = 4.0,
    daily_vol_pp: float = 0.05,
    seed: int = 7,
) -> pd.Series:
    """A clean random-walk yield (percent) on the business days of ``calendar``."""
    days = business_days(calendar, start, end)
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, daily_vol_pp, len(days))
    steps[0] = 0.0
    return pd.Series(level + np.cumsum(steps), index=days)


def to_long(series: dict[str, pd.Series], source: str = "fred") -> pd.DataFrame:
    """Build the long format ``[source, series_id, date, value]`` from named series."""
    frames = [
        pd.DataFrame({"source": source, "series_id": sid, "date": s.index, "value": s.to_numpy()})
        for sid, s in series.items()
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def committed_market(base_cfg):
    """Clean market data from the committed snapshot and the resolved valuation date."""
    from ccr.config import resolve_path
    from ccr.data import quality
    from ccr.data.market import MarketData
    from ccr.data.snapshot import read_manifest, read_snapshot

    snap = resolve_path(base_cfg, "snapshot")
    raw = read_snapshot(snap, allow_missing_restricted=True)  # CI has no licensed files
    specs, settings = quality.specs_from_config(base_cfg)
    manifest = read_manifest(snap)
    exc = quality.run_quality_checks(raw, specs, settings, pd.Timestamp(manifest["snapshot_date"]))
    md = MarketData(quality.clean(raw, exc))
    return md, pd.Timestamp(manifest["latest_common_date"])
