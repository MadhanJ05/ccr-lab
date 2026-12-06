"""Run stages: fetch, load (with data quality), curve, calibrate, models, products.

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
from ccr.data.snapshot import missing_restricted_files, read_manifest, write_snapshot
from ccr.dates import add_months, year_fraction
from ccr.models.calibration import calibrate
from ccr.models.checks import lognormal_martingale_table, martingale_table
from ccr.models.hull_white import HullWhite
from ccr.models.params import MarketParams, model_inputs
from ccr.models.scenario import Scenarios, simulate, time_grid
from ccr.products.base import Market, mc_price_t0, value_process_check
from ccr.products.portfolio import Portfolio, load_portfolio, longest_tenor_years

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
        longest_trade_years=longest_tenor_years(resolve_path(cfg, "portfolio")),
    )
    log.info(
        "curve %s: max repricing error %.2e bp (inputs), %.2e bp (semiannual grid)",
        vd.date(),
        res.max_abs_error_bp,
        res.max_abs_grid_error_bp,
    )
    return res


def stage_calibrate(cfg: dict[str, Any]) -> MarketParams:
    """Derive the market parameters file from the snapshot (needs the licensed files)."""
    snap = resolve_path(cfg, "snapshot")
    missing = missing_restricted_files(snap)
    if missing:
        raise RuntimeError(
            f"calibration needs the licensed files {missing}; run `make data` to download them"
        )
    stage_load(cfg)
    md = market_data(cfg)
    vd = valuation_date(cfg, md)
    mp = calibrate(cfg, md, vd, read_manifest(snap), cfg["paths"]["snapshot"])
    out = mp.to_yaml(resolve_path(cfg, "market_params"))
    log.info("market parameters written to %s", out)
    return mp


def load_market_params(cfg: dict[str, Any], vd: pd.Timestamp) -> MarketParams:
    """Read the committed market parameters and check they belong to ``vd``."""
    mp = MarketParams.from_yaml(resolve_path(cfg, "market_params"))
    if pd.Timestamp(mp.valuation_date) != vd:
        raise ValueError(
            f"market parameters are for {mp.valuation_date}, valuation date is {vd:%Y-%m-%d}; "
            "run `make calibrate` or point paths.market_params at the right file"
        )
    return mp


def build_model(cfg: dict[str, Any], curve_res: BootstrapResult) -> tuple[HullWhite, Any]:
    """Hull-White model on the curve plus the resolved model inputs."""
    mp = load_market_params(cfg, curve_res.valuation_date)
    inputs = model_inputs(cfg, mp)
    if inputs.overrides:
        log.warning("config overrides in use: %s", ", ".join(inputs.overrides))
    return HullWhite(inputs.a, inputs.sigma, curve_res.curve), inputs


def build_market(cfg: dict[str, Any], curve_res: BootstrapResult) -> Market:
    """Time-0 market: Hull-White on the curve, FX and equity specs, correlation."""
    hw, inputs = build_model(cfg, curve_res)
    return Market(hw, inputs.fx, inputs.equity, inputs.corr)


def build_portfolio(cfg: dict[str, Any], market: Market, vd: pd.Timestamp) -> Portfolio:
    return load_portfolio(resolve_path(cfg, "portfolio"), vd, market)


def simulation_grid(cfg: dict[str, Any], portfolio: Portfolio) -> np.ndarray:
    """Weekly then monthly to the last cash flow, plus every portfolio reset and payment."""
    return time_grid(
        portfolio.maturity,
        float(cfg["simulation"]["weekly_until_years"]),
        extra=list(portfolio.event_times()),
    )


def stage_models(cfg: dict[str, Any], curve_res: BootstrapResult | None = None) -> Scenarios:
    """Simulate the risk factors and write the martingale checks and the fan chart."""
    curve_res = curve_res or stage_curve(cfg)
    hw, inputs = build_model(cfg, curve_res)
    scfg = cfg["simulation"]
    market = Market(hw, inputs.fx, inputs.equity, inputs.corr)
    times = simulation_grid(cfg, build_portfolio(cfg, market, curve_res.valuation_date))
    sc = simulate(
        hw,
        inputs.fx,
        inputs.equity,
        inputs.corr,
        times,
        int(scfg["n_paths"]),
        int(cfg["seed"]),
        bool(scfg["antithetic"]),
    )
    tables = reports_dir(cfg, "tables")
    mp = load_market_params(cfg, curve_res.valuation_date)
    mp.summary().to_csv(tables / "market_params.csv", index=False, float_format="%.8g")
    pd.DataFrame(mp.hw_vol_fit).to_csv(tables / "hw_vol_fit.csv", index=False, float_format="%.4f")
    mt = martingale_table(sc, scfg["martingale_check_times"], list(range(11, 31)))
    mt.to_csv(tables / "martingale_test.csv", index=False, float_format="%.10g")
    lm = lognormal_martingale_table(sc)
    lm.to_csv(tables / "fx_equity_martingale.csv", index=False, float_format="%.10g")
    plots.plot_risk_factors(
        sc, curve_res.valuation_date, reports_dir(cfg, "figures") / "risk_factors.png"
    )
    log.info(
        "simulated %d paths x %d times; max |z|: bonds %.2f, FX %.2f, equity %.2f",
        sc.n_paths,
        len(times),
        mt["z"].abs().max(),
        lm["fx_z"].abs().max(),
        lm["equity_z"].abs().max(),
    )
    return sc


def trade_dv01(market: Market, trade: Any, keys: list[float]) -> dict[str, float]:
    """Parallel and key-rate DV01 of a trade's time-0 value (terms held fixed)."""

    def pv(curve: Any) -> float:
        return trade.price_t0(market.with_curve(curve))

    out = {"dv01": dv01(pv, market.curve)}
    for k, v in key_rate_dv01(pv, market.curve, keys).items():
        out[f"kr_dv01_{k:g}y"] = v
    return out


def stage_products(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
) -> tuple[Portfolio, pd.DataFrame]:
    """Price every trade analytically and on the paths; write checks and DV01 tables."""
    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    market = Market.from_scenarios(sc)
    pf = build_portfolio(cfg, market, curve_res.valuation_date)
    keys = [float(k) for k in cfg["curve"]["key_rate_tenors"]]
    rows = []
    for ns, trade in pf.trades():
        pv0 = trade.price_t0(market)
        mc, se = mc_price_t0(trade, sc)
        vp = value_process_check(trade, sc)
        rows.append(
            {
                "netting_set": ns,
                **trade.terms(),
                "pv_t0": pv0,
                "pv_mc": mc,
                "pv_mc_se": se,
                "z_t0": (mc - pv0) / se if se > 0 else 0.0,
                "value_process_max_abs_z": float(vp["z"].abs().max()),
                **trade_dv01(market, trade, keys),
            }
        )
    table = pd.DataFrame(rows)
    tables = reports_dir(cfg, "tables")
    table.to_csv(tables / "products.csv", index=False, float_format="%.10g")
    risk_cols = ["pv_t0", "dv01"] + [c for c in table.columns if c.startswith("kr_dv01")]
    by_ns = table.groupby("netting_set")[risk_cols].sum()
    by_ns.loc["total"] = by_ns.sum()
    by_ns.reset_index().to_csv(tables / "portfolio_dv01.csv", index=False, float_format="%.2f")
    log.info(
        "priced %d trades on %d paths: max |z| t0 %.2f, value process %.2f; portfolio DV01 %.0f",
        len(table),
        sc.n_paths,
        table["z_t0"].abs().max(),
        table["value_process_max_abs_z"].max(),
        by_ns.loc["total", "dv01"],
    )
    return pf, table


def stage_all(cfg: dict[str, Any]) -> None:
    """Every offline stage, in order."""
    stage_load(cfg)
    res = stage_curve(cfg)
    sc = stage_models(cfg, res)
    stage_products(cfg, res, sc)
