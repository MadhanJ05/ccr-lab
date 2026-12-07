"""Federal Reserve supervisory stress test scenarios.

The Fed publishes each year's scenarios as CSV files at
``https://www.federalreserve.gov/supervisionreg/files/<file>``: one file of domestic and
one of international variables per scenario, plus historical files that end at the
scenario's jump-off quarter. Variable definitions are in the scenario document (for 2026:
"2026 Stress Test Scenarios", February 2026, "Variables for the Supervisory Scenarios"):

- 3-month Treasury rate, 5-year and 10-year Treasury yields: quarterly averages, percent
- BBB corporate yield: quarterly average of the ICE BofA US Corporate 7-10 Year BBB index
  yield, percent
- Dow Jones Total Stock Market Index: end-of-quarter level
- Market Volatility Index (VIX): level
- Euro area bilateral dollar exchange rate (USD per euro): end of quarter

The scenario files are hypothetical paths and are committed with the snapshot. The
historical files carry ICE yield and index history, so they are kept out of git like
the other licensed series; only the jump-off quarter's values are committed, in a small
derived file with the SHA-256 of the files they came from.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ccr.data.fetch import DataSourceError, http_get

# our name -> (file kind, column in the Fed CSV)
VARIABLES: dict[str, tuple[str, str]] = {
    "t3m": ("domestic", "3-month Treasury rate"),
    "t5y": ("domestic", "5-year Treasury yield"),
    "t10y": ("domestic", "10-year Treasury yield"),
    "bbb": ("domestic", "BBB corporate yield"),
    "equity": ("domestic", "Dow Jones Total Stock Market Index (Level)"),
    "vix": ("domestic", "Market Volatility Index (Level)"),
    "eurusd": ("international", "Euro area bilateral dollar exchange rate (USD/euro)"),
}
UNITS = {
    "t3m": "percent",
    "t5y": "percent",
    "t10y": "percent",
    "bbb": "percent",
    "equity": "index level",
    "vix": "index level",
    "eurusd": "USD per EUR",
}
# plausible ranges: a value outside is a parsing or source error, not a scenario
RANGES = {
    "t3m": (-5.0, 25.0),
    "t5y": (-5.0, 25.0),
    "t10y": (-5.0, 25.0),
    "bbb": (-5.0, 30.0),
    "equity": (1.0, 1e7),
    "vix": (1.0, 200.0),
    "eurusd": (0.3, 3.0),
}
FILE_KINDS = ("domestic", "international", "historic_domestic", "historic_international")


class ScenarioError(ValueError):
    """A scenario file is missing, malformed or inconsistent."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scenario_dir(snapshot: Path) -> Path:
    return snapshot / "fed"


def parse_fed_csv(
    text: str, kind: str, scenario: str | None = None, allow_missing: bool = False
) -> pd.DataFrame:
    """Mapped variables of one Fed CSV, one row per quarter (index: pandas Period 'Q').

    ``kind`` is 'domestic' or 'international'. ``scenario`` keeps only rows with that
    'Scenario Name' (for example 'Actual' in a historical file). Raises ``ScenarioError``
    if a mapped column is missing, a quarter label cannot be parsed, quarters are not
    consecutive, or a mapped value is out of range or (unless ``allow_missing``, for the
    historical files, whose early years have gaps) missing.
    """
    raw = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    for col in ("Scenario Name", "Date"):
        if col not in raw.columns:
            raise ScenarioError(f"Fed {kind} file has no {col!r} column")
    if scenario is not None:
        raw = raw[raw["Scenario Name"] == scenario]
    if raw.empty:
        raise ScenarioError(f"Fed {kind} file has no rows for scenario {scenario!r}")
    cols = {name: col for name, (k, col) in VARIABLES.items() if k == kind}
    missing = [c for c in cols.values() if c not in raw.columns]
    if missing:
        raise ScenarioError(f"Fed {kind} file is missing columns {missing}")
    try:
        q = pd.PeriodIndex([str(d).replace(" ", "") for d in raw["Date"]], freq="Q")
    except (ValueError, TypeError) as err:
        raise ScenarioError(f"cannot parse quarter labels in the Fed {kind} file") from err
    out = pd.DataFrame({name: raw[col].to_numpy(dtype=float) for name, col in cols.items()}, q)
    out.index.name = "quarter"
    steps = (out.index[1:] - out.index[:-1]).map(lambda d: d.n)
    if len(out) > 1 and (steps != 1).any():
        raise ScenarioError(f"quarters in the Fed {kind} file are not consecutive")
    for name in out.columns:
        lo, hi = RANGES[name]
        bad = (out[name] < lo) | (out[name] > hi)
        if not allow_missing:
            bad |= out[name].isna()
        if bad.any():
            raise ScenarioError(
                f"{name} has missing or out-of-range values in the Fed {kind} file: "
                f"{out.loc[bad, name].to_dict()}"
            )
    return out


def read_scenario(snapshot: Path, files: dict[str, str], scenario: str) -> pd.DataFrame:
    """The scenario path of every mapped variable, hash-checked against the manifest."""
    manifest = read_scenario_manifest(snapshot)
    frames = []
    for kind in ("domestic", "international"):
        path = scenario_dir(snapshot) / files[kind]
        _verify(path, manifest)
        frames.append(parse_fed_csv(path.read_text(), kind, scenario))
    out = frames[0].join(frames[1], how="inner")
    if len(out) != len(frames[0]) or len(out) != len(frames[1]):
        raise ScenarioError("domestic and international scenario quarters differ")
    return out


def jumpoff_from_historic(
    snapshot: Path, files: dict[str, str], first_quarter: pd.Period
) -> pd.Series:
    """Last 'Actual' quarter of the historical files; must be the quarter before
    ``first_quarter``, the scenario's first quarter."""
    manifest = read_scenario_manifest(snapshot)
    parts = []
    for kind, fkey in (
        ("domestic", "historic_domestic"),
        ("international", "historic_international"),
    ):
        path = scenario_dir(snapshot) / files[fkey]
        _verify(path, manifest)
        hist = parse_fed_csv(path.read_text(), kind, "Actual", allow_missing=True)
        if hist.iloc[-1].isna().any():
            raise ScenarioError(f"the last quarter of {path.name} has missing values")
        parts.append(hist.iloc[-1])
        if hist.index[-1] != first_quarter - 1:
            raise ScenarioError(
                f"jump-off {hist.index[-1]} in {path.name} is not the quarter before the "
                f"scenario start {first_quarter}"
            )
    return pd.concat(parts)


@dataclass
class Jumpoff:
    """Values of the mapped variables in the scenario's jump-off quarter."""

    quarter: pd.Period
    values: dict[str, float]
    provenance: dict[str, Any]

    def to_yaml(self, path: Path) -> Path:
        doc = {
            "description": (
                "Jump-off quarter of the Fed supervisory scenario: the last historical quarter "
                "before the scenario starts. Written by `python -m ccr fetch-scenario` from the "
                "Fed's historical CSVs, which are not in git (they carry ICE and index "
                "history). Do not edit by hand."
            ),
            "quarter": str(self.quarter),
            "values": {k: float(v) for k, v in self.values.items()},
            "units": {k: UNITS[k] for k in self.values},
            "provenance": self.provenance,
        }
        path.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
        return path

    @classmethod
    def from_yaml(cls, path: Path) -> Jumpoff:
        if not path.exists():
            raise ScenarioError(f"{path} not found; run `python -m ccr fetch-scenario`")
        doc = yaml.safe_load(path.read_text())
        return cls(pd.Period(doc["quarter"], freq="Q"), dict(doc["values"]), doc["provenance"])


def read_scenario_manifest(snapshot: Path) -> dict[str, Any]:
    path = snapshot / "manifest.json"
    if not path.exists():
        raise ScenarioError(f"no manifest.json in {snapshot}")
    fed = json.loads(path.read_text()).get("fed_scenarios")
    if not fed:
        raise ScenarioError(
            f"the manifest in {snapshot} lists no Fed scenario files; run "
            "`python -m ccr fetch-scenario`"
        )
    return dict(fed)


def _verify(path: Path, manifest: dict[str, Any]) -> None:
    info = manifest.get("files", {}).get(path.name)
    if info is None:
        raise ScenarioError(f"{path.name} is not in the snapshot manifest")
    if not path.exists():
        hint = (
            " (kept out of git: run `python -m ccr fetch-scenario`)"
            if info.get("restricted")
            else ""
        )
        raise ScenarioError(f"scenario file missing: {path}{hint}")
    if _sha256(path) != info["sha256"]:
        raise ScenarioError(f"hash mismatch for {path}: the file was modified")


def fetch_scenarios(scfg: dict[str, Any], snapshot: Path, user_agent: str) -> dict[str, Any]:
    """Download the scenario's four CSVs into ``<snapshot>/fed/`` and record them in the
    snapshot manifest under ``fed_scenarios``. Returns that manifest entry."""
    out_dir = scenario_dir(snapshot)
    out_dir.mkdir(parents=True, exist_ok=True)
    restricted = set(scfg.get("restricted_files", []))
    files: dict[str, Any] = {}
    for kind in FILE_KINDS:
        name = scfg["files"][kind]
        url = scfg["url"].format(file=name)
        text = http_get(url, user_agent)
        if "Scenario Name" not in text[:200]:
            raise DataSourceError(f"{url} did not return a Fed scenario CSV")
        path = out_dir / name
        with path.open("w", newline="") as fh:
            fh.write(text)
        files[name] = {
            "kind": kind,
            "url": url,
            "sha256": _sha256(path),
            "rows": text.strip().count("\n"),  # data rows (lines after the header)
            "restricted": kind in restricted,
        }
        if kind in restricted:
            files[name]["license"] = scfg.get("restricted_note", "restricted")
    entry = {
        "scenario_year": int(scfg["scenario_year"]),
        "scenario": scfg["scenario"],
        "fetched_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
    }
    mpath = snapshot / "manifest.json"
    manifest = json.loads(mpath.read_text())
    manifest["fed_scenarios"] = entry
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return entry


def derive_jumpoff(scfg: dict[str, Any], snapshot: Path) -> Jumpoff:
    """Jump-off values from the downloaded historical files, with provenance."""
    path = read_scenario(snapshot, scfg["files"], scfg["scenario"])
    values = jumpoff_from_historic(snapshot, scfg["files"], path.index[0])
    manifest = read_scenario_manifest(snapshot)
    prov = {
        "source": f"Federal Reserve {scfg['scenario_year']} supervisory stress test scenarios",
        "files": {
            scfg["files"][k]: manifest["files"][scfg["files"][k]]["sha256"]
            for k in ("historic_domestic", "historic_international")
        },
        "snapshot": str(snapshot.name),
    }
    return Jumpoff(path.index[0] - 1, {k: float(values[k]) for k in VARIABLES}, prov)
