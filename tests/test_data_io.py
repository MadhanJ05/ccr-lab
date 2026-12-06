"""FRED parsing, snapshot round trip and integrity, DuckDB load and SQL reports."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from ccr.config import resolve_path
from ccr.data import quality, store
from ccr.data.fetch import DataSourceError, fetch_fred, parse_fred_csv
from ccr.data.market import CMT_SERIES, MarketData
from ccr.data.snapshot import (
    SnapshotError,
    latest_common_date,
    missing_restricted_files,
    read_manifest,
    read_snapshot,
    write_snapshot,
)
from conftest import REPO_ROOT, synthetic_yield_series, to_long


def test_parse_fred_csv_current_header_and_missing_marker():
    text = "observation_date,DGS10\n2024-01-01,.\n2024-01-02,3.95\n2024-01-03,3.91\n"
    df = parse_fred_csv(text, "DGS10")
    assert list(df.columns) == ["source", "series_id", "date", "value"]
    assert np.isnan(df["value"].iloc[0])
    assert df["value"].iloc[1:].tolist() == [3.95, 3.91]


def test_parse_fred_csv_legacy_header():
    df = parse_fred_csv("DATE,SOFR\n2024-01-02,5.40\n", "SOFR")
    assert df["value"].iloc[0] == 5.40


def test_parse_fred_csv_rejects_garbage_and_wrong_series():
    with pytest.raises(DataSourceError, match="non-numeric"):
        parse_fred_csv("observation_date,DGS10\n2024-01-02,N/A\n", "DGS10")
    with pytest.raises(DataSourceError, match="unexpected FRED header"):
        parse_fred_csv("observation_date,DGS2\n2024-01-02,4.0\n", "DGS10")


def _mini_cfg(base_cfg, tmp_path):
    cfg = copy.deepcopy(base_cfg)
    cfg["_root"] = str(tmp_path)
    cfg["paths"] = {**cfg["paths"], "snapshot": "snap/2025-01-03", "duckdb": "db.duckdb"}
    cfg["paths"]["sql"] = str(REPO_ROOT / "sql")
    cfg["data"]["series"] = {k: base_cfg["data"]["series"][k] for k in ("DGS2", "DGS10")}
    cfg["data"]["required_for_valuation"] = ["DGS2", "DGS10"]
    return cfg


def _mini_data():
    a = synthetic_yield_series("2024-01-02", "2025-01-02", seed=1, level=4.2)
    b = synthetic_yield_series("2024-01-02", "2025-01-02", seed=2, level=4.4)
    b.iloc[-1] = np.nan  # DGS10 missing on the last day
    return to_long({"DGS2": a, "DGS10": b})


def test_latest_common_date_skips_incomplete_days():
    df = _mini_data()
    last = df["date"].max()
    got = latest_common_date(df, ["DGS2", "DGS10"])
    assert got < last
    assert got == df[(df["series_id"] == "DGS10")].dropna()["date"].max()


def test_snapshot_round_trip_and_tamper_detection(base_cfg, tmp_path):
    cfg = _mini_cfg(base_cfg, tmp_path)
    raw = _mini_data()
    out = write_snapshot(raw, tmp_path / "snap" / "2025-01-03", cfg, pd.Timestamp("2025-01-03"))
    back = read_snapshot(out)
    pd.testing.assert_frame_equal(
        back.sort_values(["series_id", "date"], ignore_index=True),
        raw.sort_values(["series_id", "date"], ignore_index=True),
        check_dtype=False,
    )
    man = read_manifest(out)
    assert man["series"]["DGS10"]["n_missing"] == 1
    # editing a file must break the hash check
    with (out / "fred.csv").open("a") as f:
        f.write("2025-01-02,DGS2,9.99\n")
    with pytest.raises(SnapshotError, match="hash mismatch"):
        read_snapshot(out)


def test_load_snapshot_to_duckdb_and_sql_matches_pandas(base_cfg, tmp_path):
    cfg = _mini_cfg(base_cfg, tmp_path)
    raw = _mini_data()
    raw.loc[raw.index[5], "value"] = 99.0  # out-of-range error
    write_snapshot(raw, tmp_path / "snap" / "2025-01-03", cfg, pd.Timestamp("2025-01-03"))
    res = store.load_snapshot(cfg)
    con = store.connect(res.db_path, read_only=True)
    try:
        tables = set(con.execute("SHOW TABLES").df()["name"])
        assert {"raw_market", "clean_market", "dq_exceptions", "series_meta"} <= tables
        n_raw = con.execute("SELECT COUNT(*) FROM raw_market").fetchone()[0]
        n_clean = con.execute("SELECT COUNT(*) FROM clean_market").fetchone()[0]
        by_series = store.run_sql(con, resolve_path(cfg, "sql"), "dq_exceptions_by_series")
    finally:
        con.close()
    assert n_raw == len(raw)
    # clean drops the one NaN and the one out-of-range value
    assert n_clean == len(raw) - 2
    pandas_counts = quality.summarize(res.exceptions).set_index(["series_id", "check"])["count"]
    sql_counts = by_series.set_index(["series_id", "check"])["n_exceptions"]
    pd.testing.assert_series_equal(
        sql_counts.sort_index(), pandas_counts.sort_index(), check_names=False, check_dtype=False
    )
    assert by_series["severity"].iloc[0] == "error"  # errors sort first


# ---- tests on the committed snapshot -------------------------------------------------


@pytest.fixture(scope="module")
def committed(base_cfg, tmp_path_factory):
    """Load the committed snapshot into a temporary DuckDB file."""
    cfg = copy.deepcopy(base_cfg)
    tmp = tmp_path_factory.mktemp("db")
    cfg["paths"] = {**cfg["paths"], "duckdb": str(tmp / "ccr.duckdb")}
    res = store.load_snapshot(cfg)
    return cfg, res


def _restricted_missing(cfg) -> list[str]:
    return missing_restricted_files(resolve_path(cfg, "snapshot"))


def test_committed_snapshot_integrity(base_cfg):
    snap = resolve_path(base_cfg, "snapshot")
    man = read_manifest(snap)
    raw = read_snapshot(snap, allow_missing_restricted=True)  # raises on hash mismatch
    missing = set(_restricted_missing(base_cfg))
    expected = {
        sid
        for sid, s in base_cfg["data"]["series"].items()
        if f"{s.get('file', s['source'])}.csv" not in missing
    }
    assert set(raw["series_id"]) == expected
    assert man["latest_common_date"] <= man["snapshot_date"]
    # only licensed files may be flagged restricted, and they are never public data
    flagged = {n for n, f in man["files"].items() if f["restricted"]}
    assert flagged == {"ice.csv", "yahoo.csv"}


def test_committed_snapshot_has_no_errors_and_curve_inputs_present(committed):
    cfg, res = committed
    assert (res.exceptions["severity"] == "error").sum() == 0
    md = MarketData(store.read_clean(res.db_path))
    man = read_manifest(resolve_path(cfg, "snapshot"))
    yields = md.cmt_par_yields(pd.Timestamp(man["latest_common_date"]))
    assert list(yields) == list(CMT_SERIES)
    assert all(0.0 < y < 0.2 for y in yields.values())


def test_manifest_valuation_date_matches_clean_data(committed):
    cfg, res = committed
    if _restricted_missing(cfg):
        pytest.skip("licensed files (ICE, Yahoo) not present; run `make data`")
    md = MarketData(store.read_clean(res.db_path))
    man = read_manifest(resolve_path(cfg, "snapshot"))
    vd = md.latest_common_date(cfg["data"]["required_for_valuation"])
    assert vd == pd.Timestamp(man["latest_common_date"])


def test_restricted_files_are_split_out_and_optional(base_cfg, tmp_path):
    cfg = _mini_cfg(base_cfg, tmp_path)
    cfg["data"]["series"]["DGS10"] = {
        **cfg["data"]["series"]["DGS10"],
        "file": "licensed",
        "restricted": True,
    }
    cfg["data"]["file_licenses"] = {"licensed": "internal use only"}
    out = write_snapshot(
        _mini_data(), tmp_path / "snap" / "2025-01-03", cfg, pd.Timestamp("2025-01-03")
    )
    man = read_manifest(out)
    assert man["files"]["licensed.csv"]["restricted"] is True
    assert man["files"]["licensed.csv"]["license"] == "internal use only"
    assert man["files"]["fred.csv"]["restricted"] is False
    assert "DGS10" not in (out / "fred.csv").read_text()
    (out / "licensed.csv").unlink()
    assert missing_restricted_files(out) == ["licensed.csv"]
    with pytest.raises(SnapshotError, match="licensed data, not in git"):
        read_snapshot(out)
    part = read_snapshot(out, allow_missing_restricted=True)
    assert set(part["series_id"]) == {"DGS2"}


@pytest.mark.network
def test_fred_endpoint_live(base_cfg):
    df = fetch_fred("DGS10", "2024-01-01", base_cfg["data"]["fred"])
    assert df["value"].notna().sum() > 200
