"""DuckDB storage and SQL report runner.

Tables written by ``load_snapshot``:

- ``raw_market``     every downloaded row, missing values included (source, series_id, date, value)
- ``clean_market``   values that passed the error-level checks (series_id, date, value)
- ``dq_exceptions``  one row per data-quality exception
- ``series_meta``    the series registry from config

Report queries live in ``sql/*.sql`` and run through ``run_sql``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from ccr.config import resolve_path
from ccr.data import quality
from ccr.data.snapshot import read_manifest, read_snapshot

log = logging.getLogger(__name__)


def connect(path: Path | str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open (or create) a DuckDB database file."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def write_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """Create or replace table ``name`` with the contents of ``df``."""
    con.register("_df", df)
    try:
        con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df')
    finally:
        con.unregister("_df")


def run_sql(
    con: duckdb.DuckDBPyConnection,
    sql_dir: Path,
    name: str,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Run ``sql_dir/<name>.sql`` with optional ``$name`` parameters and return a DataFrame."""
    query = (Path(sql_dir) / f"{name}.sql").read_text()
    return con.execute(query, params or {}).df()


@dataclass
class LoadResult:
    """What ``load_snapshot`` produced."""

    db_path: Path
    snapshot_date: pd.Timestamp
    n_raw: int
    n_clean: int
    exceptions: pd.DataFrame
    summary: pd.DataFrame


def series_meta(cfg: dict[str, Any]) -> pd.DataFrame:
    """The series registry as a table."""
    rows = []
    for sid, s in cfg["data"]["series"].items():
        rows.append(
            {
                "series_id": sid,
                "source": s["source"],
                "description": s.get("description", ""),
                "units": s.get("units", ""),
                "calendar": s["calendar"],
                "change": s["change"],
                "range_lo": float(s["range"][0]),
                "range_hi": float(s["range"][1]),
            }
        )
    return pd.DataFrame(rows)


def load_snapshot(cfg: dict[str, Any]) -> LoadResult:
    """Read the configured snapshot, run data-quality checks and write all tables to DuckDB."""
    snap_dir = resolve_path(cfg, "snapshot")
    manifest = read_manifest(snap_dir)
    asof = pd.Timestamp(manifest["snapshot_date"])
    raw = read_snapshot(snap_dir, allow_missing_restricted=True)
    specs, settings = quality.specs_from_config(cfg)
    exc = quality.run_quality_checks(raw, specs, settings, asof=asof)
    clean = quality.clean(raw, exc)[["series_id", "date", "value"]]
    summary = quality.summarize(exc)

    db_path = resolve_path(cfg, "duckdb")
    con = connect(db_path)
    try:
        write_table(con, "raw_market", raw)
        write_table(con, "clean_market", clean)
        write_table(con, "dq_exceptions", exc)
        write_table(con, "series_meta", series_meta(cfg))
    finally:
        con.close()
    log.info("loaded %d raw rows, %d clean rows, %d DQ exceptions", len(raw), len(clean), len(exc))
    return LoadResult(db_path, asof, len(raw), len(clean), exc, summary)


def read_clean(db_path: Path) -> pd.DataFrame:
    """Read ``clean_market`` from DuckDB."""
    con = connect(db_path, read_only=True)
    try:
        return con.execute("SELECT series_id, date, value FROM clean_market").df()
    finally:
        con.close()


def read_exceptions(db_path: Path) -> pd.DataFrame:
    """Read ``dq_exceptions`` from DuckDB."""
    con = connect(db_path, read_only=True)
    try:
        return con.execute("SELECT * FROM dq_exceptions").df()
    finally:
        con.close()
