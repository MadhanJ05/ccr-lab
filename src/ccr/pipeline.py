"""Run stages: fetch, load (with data quality) and curve.

Each stage reads the config, writes its outputs under ``reports/`` and returns its main
result so tests and notebooks can use it directly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ccr import plots
from ccr.config import resolve_path
from ccr.curves.bootstrap import BootstrapResult, bootstrap_treasury
from ccr.curves.risk import cashflow_dv01, cashflow_pv, dv01, key_rate_dv01, par_swap_rate
from ccr.data import store
from ccr.data.fetch import fetch_all
from ccr.data.market import MarketData
from ccr.data.snapshot import read_manifest, write_snapshot
from ccr.dates import add_months, year_fraction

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
    """Resolve ``cfg['valuation_date']``: an explicit date, or 'auto'.

    'auto' is the manifest's ``latest_common_date``: the latest date on which every
    required series had a value when the snapshot was taken. Using the manifest keeps the
    date the same when restricted (licensed) files are not present locally. Every required
    series that is present must have a clean value on the chosen date.
    """
    v = cfg.get("valuation_date", "auto")
    if str(v).lower() == "auto":
        d = pd.Timestamp(read_manifest(resolve_path(cfg, "snapshot"))["latest_common_date"])
    else:
        d = pd.Timestamp(v)
    present = [s for s in cfg["data"]["required_for_valuation"] if s in md.wide.columns]
    md.on(d, present)  # raises if a present required series has no clean value on d
    return d


def par_bond_risk(res: BootstrapResult, keys: list[float], notional: float = 1e6) -> pd.DataFrame:
    """DV01 and key-rate DV01 of a par bond at each CMT coupon tenor (per ``notional``).

    DV01 is the PV change for +1 bp in zero rates (negative for a long bond). The analytic
    column is sum(-t * CF * P(t)) * 1 bp, the finite-difference column bumps the curve.
    """
    rows = []
    val = res.valuation_date
    for _, r in res.repricing[res.repricing["instrument"] == "par bond"].iterrows():
        n = int(round(2 * r["t"]))
        dates = [add_months(val, 6 * j) for j in range(1, n + 1)]
        t = np.array([year_fraction(val, d) for d in dates])
        cf = np.full(n, 0.5 * r["market_yield_pct"] / 100 * notional)
        cf[-1] += notional

        def pv(c, t=t, cf=cf):
            return cashflow_pv(c, t, cf)

        kr = key_rate_dv01(pv, res.curve, keys)
        row = {
            "tenor": r["tenor"],
            "pv": pv(res.curve),
            "dv01_fd": dv01(pv, res.curve),
            "dv01_analytic": cashflow_dv01(res.curve, t, cf),
        }
        row.update({f"kr_{int(k)}y": v for k, v in kr.items()})
        row["kr_sum"] = sum(kr.values())
        rows.append(row)
    return pd.DataFrame(rows)


def stage_curve(cfg: dict[str, Any], md: MarketData | None = None) -> BootstrapResult:
    """Bootstrap the curve on the valuation date; write tables and the curve figure."""
    md = md or market_data(cfg)
    vd = valuation_date(cfg, md)
    ccfg = cfg["curve"]
    res = bootstrap_treasury(vd, md.cmt_par_yields(vd), ccfg["interpolation"])

    tables = reports_dir(cfg, "tables")
    res.repricing.to_csv(tables / "curve_repricing.csv", index=False, float_format="%.10g")
    res.grid.to_csv(tables / "curve_grid.csv", index=False, float_format="%.10g")

    swaps = pd.DataFrame(
        {
            "tenor_years": ccfg["par_swap_tenors"],
            "par_swap_rate_pct": [
                100
                * par_swap_rate(
                    res.curve,
                    vd,
                    vd,
                    add_months(vd, 12 * int(n)),
                    ccfg["swap_fixed_freq_months"],
                    ccfg["swap_fixed_daycount"],
                )
                for n in ccfg["par_swap_tenors"]
            ],
        }
    )
    swaps["zero_cc_pct"] = [100 * float(res.curve.zero(n)) for n in swaps["tenor_years"]]
    swaps.to_csv(tables / "curve_par_swap_rates.csv", index=False, float_format="%.6f")

    risk = par_bond_risk(res, [float(k) for k in ccfg["key_rate_tenors"]])
    risk.to_csv(tables / "curve_par_bond_dv01.csv", index=False, float_format="%.4f")

    plots.plot_curve(
        res.curve,
        res.repricing,
        vd,
        reports_dir(cfg, "figures") / "curve.png",
        longest_trade_years=ccfg.get("longest_trade_years"),
    )
    log.info(
        "curve %s: max repricing error %.2e bp (inputs), %.2e bp (semiannual grid)",
        vd.date(),
        res.max_abs_error_bp,
        res.max_abs_grid_error_bp,
    )
    return res


def stage_all(cfg: dict[str, Any]) -> None:
    """Every offline stage, in order."""
    stage_load(cfg)
    stage_curve(cfg)
