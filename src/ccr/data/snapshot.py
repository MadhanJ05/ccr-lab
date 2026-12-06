"""Frozen market data snapshots.

A snapshot is a folder ``data/snapshot/<YYYY-MM-DD>/`` named after the download date. It
holds long-format CSVs and a ``manifest.json`` with row counts, date coverage, source URLs
and a SHA-256 hash of each file. Every downstream number is computed from a snapshot, so a
run is reproducible offline. ``read_snapshot`` refuses a file that no longer matches its
hash.

Files:

- ``fred.csv``: Federal Reserve and NY Fed series (Treasury yields, SOFR, USD/EUR).
  Public data, committed to git.
- ``ice.csv``: ICE BofA spreads. ICE licenses these for internal use only, so the file is
  restricted: kept locally, never committed.
- ``yahoo.csv``: SPY prices. Yahoo's terms do not allow redistribution, so also restricted.

Restricted files are listed in the manifest with their hashes, so a local copy can still
be verified. A clone without them can run everything that does not need them.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ccr.data.fetch import LONG_COLUMNS

log = logging.getLogger(__name__)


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
    """Write one CSV per file group plus ``manifest.json`` into ``out_dir``.

    A series goes to ``<file>.csv``, where ``file`` comes from its config entry (default:
    its source). The file's ``restricted`` flag and license note (``data.file_licenses``)
    are recorded in the manifest.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    series_cfg = cfg["data"]["series"]
    file_of = {sid: s.get("file", s["source"]) for sid, s in series_cfg.items()}
    files: dict[str, dict[str, Any]] = {}
    for fname, df in long_df.groupby(long_df["series_id"].map(file_of), sort=True):
        path = out_dir / f"{fname}.csv"
        out = df[["date", "series_id", "value"]].sort_values(["series_id", "date"])
        out.to_csv(path, index=False, date_format="%Y-%m-%d")
        specs = [series_cfg[s] for s in out["series_id"].unique()]
        sources = {s["source"] for s in specs}
        restricted = {bool(s.get("restricted", False)) for s in specs}
        if len(sources) != 1 or len(restricted) != 1:
            raise SnapshotError(f"{path.name} mixes sources or restricted flags")
        entry: dict[str, Any] = {
            "sha256": _sha256(path),
            "rows": len(out),
            "source": sources.pop(),
            "restricted": restricted.pop(),
        }
        if entry["restricted"]:
            entry["license"] = cfg["data"].get("file_licenses", {}).get(str(fname), "restricted")
        files[path.name] = entry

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


def missing_restricted_files(snapshot_dir: Path) -> list[str]:
    """Restricted files listed in the manifest but not present on disk."""
    manifest = read_manifest(snapshot_dir)
    return [
        name
        for name, info in manifest["files"].items()
        if info.get("restricted", False) and not (snapshot_dir / name).exists()
    ]


def read_snapshot(
    snapshot_dir: Path, verify: bool = True, allow_missing_restricted: bool = False
) -> pd.DataFrame:
    """Read a snapshot into the long format ``[source, series_id, date, value]``.

    With ``verify=True`` each file's SHA-256 must match the manifest. A missing restricted
    file is an error unless ``allow_missing_restricted`` is set, in which case it is
    skipped and its series are simply absent.
    """
    manifest = read_manifest(snapshot_dir)
    frames = []
    for name, info in manifest["files"].items():
        path = snapshot_dir / name
        if not path.exists():
            if info.get("restricted", False) and allow_missing_restricted:
                log.warning("restricted file %s not present; its series are skipped", name)
                continue
            hint = " (licensed data, not in git: run `make data`)" if info.get("restricted") else ""
            raise SnapshotError(f"snapshot file missing: {path}{hint}")
        if verify and _sha256(path) != info["sha256"]:
            raise SnapshotError(f"hash mismatch for {path}: the snapshot was modified")
        df = pd.read_csv(path, parse_dates=["date"], dtype={"series_id": str})
        df.insert(0, "source", info.get("source", Path(name).stem))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["value"] = out["value"].astype(float)
    return out[LONG_COLUMNS]
