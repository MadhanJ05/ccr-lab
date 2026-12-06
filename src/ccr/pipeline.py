"""Run stages: fetch, load (with data quality) and curve.

Each stage reads the config, writes its outputs under ``reports/`` and returns its main
result so tests and notebooks can use it directly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ccr.config import resolve_path
from ccr.data import store
from ccr.data.fetch import fetch_all
from ccr.data.market import MarketData
from ccr.data.snapshot import write_snapshot

log = logging.getLogger(__name__)


def reports_dir(cfg: dict[str, Any], sub: str) -> Path:
    """``reports/<sub>/`` (created if needed)."""
    d = resolve_path(cfg, "reports") / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_fetch(cfg: dict[str, Any], snapshot_date: pd.Timestamp | None = None) -> Path:
    """Download every series and write a new snapshot folder named after today's date."""
    snapshot_date = snapshot_date or pd.Timestamp.today().normalize()
    raw = fetch_all(cfg)
    out = resolve_path(cfg, "snapshot").parent / snapshot_date.strftime("%Y-%m-%d")
    write_snapshot(raw, out, cfg, snapshot_date)
    log.info("snapshot written to %s", out)
    return out


def stage_load(cfg: dict[str, Any]) -> store.LoadResult:
    """Snapshot -> DuckDB raw/clean/DQ tables, plus DQ report CSVs."""
    res = store.load_snapshot(cfg)
    out = reports_dir(cfg, "tables")
    con = store.connect(res.db_path, read_only=True)
    try:
        by_series = store.run_sql(con, resolve_path(cfg, "sql"), "dq_exceptions_by_series")
    finally:
        con.close()
    by_series.to_csv(out / "dq_exceptions_by_series.csv", index=False)
    return res


def market_data(cfg: dict[str, Any]) -> MarketData:
    """Clean market data from DuckDB (run ``stage_load`` first)."""
    return MarketData(store.read_clean(resolve_path(cfg, "duckdb")))


def valuation_date(cfg: dict[str, Any], md: MarketData) -> pd.Timestamp:
    """Resolve ``cfg['valuation_date']``: an explicit date, or 'auto'."""
    v = cfg.get("valuation_date", "auto")
    required = list(cfg["data"]["required_for_valuation"])
    if str(v).lower() == "auto":
        return md.latest_common_date(required)
    d = pd.Timestamp(v)
    md.on(d, required)  # raises if anything is missing on that date
    return d


def stage_all(cfg: dict[str, Any]) -> None:
    """Every offline stage, in order."""
    stage_load(cfg)
