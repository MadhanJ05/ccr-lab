"""Frozen market data snapshots.

A snapshot is a folder ``data/snapshot/<YYYY-MM-DD>/`` named after the download date. It
holds one long-format CSV per source and a ``manifest.json`` with row counts, date
coverage, source URLs and a SHA-256 hash of each file. Every downstream number is computed
from a snapshot, so a run is reproducible offline. ``read_snapshot`` refuses a snapshot
whose files no longer match their hashes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ccr.data.fetch import LONG_COLUMNS


class SnapshotError(RuntimeError):
    """The snapshot is missing, incomplete or has been modified."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_common_date(long_df: pd.DataFrame, series_ids: list[str]) -> pd.Timestamp:
    """Latest date on which every series in ``series_ids`` has a non-missing value."""
    sub = long_df[long_df["series_id"].isin(series_ids)].dropna(subset=["value"])
    missing = set(series_ids) - set(sub["series_id"])
    if missing:
        raise SnapshotError(f"series with no observations: {sorted(missing)}")
    counts = sub.groupby("date")["series_id"].nunique()
    full = counts[counts == len(series_ids)]
    if full.empty:
        raise SnapshotError("no date has every required series")
    return pd.Timestamp(full.index.max())


def write_snapshot(
    long_df: pd.DataFrame,
    out_dir: Path,
    cfg: dict[str, Any],
    snapshot_date: pd.Timestamp,
) -> Path:
    """Write one CSV per source plus ``manifest.json`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for source, df in long_df.groupby("source", sort=True):
        path = out_dir / f"{source}.csv"
        out = df[["date", "series_id", "value"]].sort_values(["series_id", "date"])
        out.to_csv(path, index=False, date_format="%Y-%m-%d")
        files[path.name] = {"sha256": _sha256(path), "rows": len(out)}

    series_info: dict[str, dict[str, Any]] = {}
    fred_url = cfg["data"]["fred"]["url"]
    start = str(cfg["data"]["history_start"])
    for sid, df in long_df.groupby("series_id", sort=True):
        spec = cfg["data"]["series"][sid]
        valid = df.dropna(subset=["value"])
        source_ref = (
            fred_url.format(series_id=sid, start=start)
            if spec["source"] == "fred"
            else f"yfinance {spec['ticker']} {spec['field']}"
        )
        series_info[str(sid)] = {
            "source": spec["source"],
            "source_ref": source_ref,
            "description": spec.get("description", ""),
            "units": spec.get("units", ""),
            "first_date": valid["date"].min().strftime("%Y-%m-%d"),
            "last_date": valid["date"].max().strftime("%Y-%m-%d"),
            "n_rows": int(len(df)),
            "n_missing": int(df["value"].isna().sum()),
        }

    required = list(cfg["data"]["required_for_valuation"])
    manifest = {
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "history_start": start,
        "latest_common_date": latest_common_date(long_df, required).strftime("%Y-%m-%d"),
        "required_for_valuation": required,
        "files": files,
        "series": series_info,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir


def read_manifest(snapshot_dir: Path) -> dict[str, Any]:
    """Load ``manifest.json`` from a snapshot folder."""
    path = snapshot_dir / "manifest.json"
    if not path.exists():
        raise SnapshotError(f"no manifest.json in {snapshot_dir}; run `make data` first")
    return json.loads(path.read_text())


def read_snapshot(snapshot_dir: Path, verify: bool = True) -> pd.DataFrame:
    """Read a snapshot into the long format ``[source, series_id, date, value]``.

    With ``verify=True`` each file's SHA-256 must match the manifest.
    """
    manifest = read_manifest(snapshot_dir)
    frames = []
    for name, info in manifest["files"].items():
        path = snapshot_dir / name
        if not path.exists():
            raise SnapshotError(f"snapshot file missing: {path}")
        if verify and _sha256(path) != info["sha256"]:
            raise SnapshotError(f"hash mismatch for {path}: the snapshot was modified")
        df = pd.read_csv(path, parse_dates=["date"], dtype={"series_id": str})
        df.insert(0, "source", Path(name).stem)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["value"] = out["value"].astype(float)
    return out[LONG_COLUMNS]
