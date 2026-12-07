"""Run stages: fetch, load (with data quality), curve, calibrate, models, products, exposure,
cva, attribution, assumptions, sft, saccr, stress, ml, backtest, monitoring.

Each stage reads the config, writes its outputs under ``reports/`` and returns its main
result so tests and notebooks can use it directly.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ccr import plots
from ccr.attribution.euler import EulerAllocator, attribute, incremental_cva
from ccr.backtest import pfe as bt_pfe
from ccr.backtest import var as bt_var
from ccr.backtest.history import History
from ccr.collateral.csa import CSA, NO_CSA, load_csas, lookback_times
from ccr.config import resolve_path
from ccr.curves.bootstrap import BootstrapResult, bootstrap_treasury
from ccr.curves.risk import cashflow_dv01, cashflow_pv, dv01, key_rate_dv01, par_swap_rate
from ccr.cva.cva import CreditCurve, cs01, cva_paths, cva_with_se
from ccr.data import fed, store
from ccr.data.fetch import fetch_all
from ccr.data.market import MarketData
from ccr.data.snapshot import missing_restricted_files, read_manifest, write_snapshot
from ccr.dates import add_months, year_fraction
from ccr.exposure import metrics
from ccr.exposure.engine import (
    ExposureProfile,
    build_profile,
    exposure_paths,
    netting_benefit,
    netting_set_value,
)
from ccr.models.calibration import calibrate
from ccr.models.checks import (
    lognormal_martingale_table,
    martingale_table,
    pooled_lognormal_martingale,
)
from ccr.models.hull_white import HullWhite
from ccr.models.params import MarketParams, model_inputs
from ccr.models.scenario import Scenarios, simulate, time_grid
from ccr.monitoring import monitoring as mon
from ccr.products.base import Market, mc_price_t0, value_process_check
from ccr.products.portfolio import (
    Portfolio,
    build_trade,
    load_portfolio,
    longest_tenor_years,
    trade_values,
)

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
    stage_fetch_scenario(cfg, out)
    log.info("snapshot written to %s", out)
    return out


def stage_fetch_scenario(cfg: dict[str, Any], snapshot: Path | None = None) -> Path:
    """Download the Fed scenario CSVs into ``<snapshot>/fed/``, record them in the
    manifest, and write the jump-off quarter to ``paths.fed_jumpoff``."""
    snap = snapshot or resolve_path(cfg, "snapshot")
    entry = fed.fetch_scenarios(cfg["stress"], snap, cfg["data"]["fred"]["user_agent"])
    log.info("Fed scenario files written to %s: %s", fed.scenario_dir(snap), list(entry["files"]))
    jump = fed.derive_jumpoff(cfg["stress"], snap)
    out = jump.to_yaml(resolve_path(cfg, "fed_jumpoff"))
    log.info("jump-off %s written to %s", jump.quarter, out)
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


def load_csa_map(cfg: dict[str, Any]) -> dict[str, CSA]:
    return load_csas(resolve_path(cfg, "csa"))


def netting_set_csa(csas: dict[str, CSA], name: str) -> CSA | None:
    if name == NO_CSA:
        return None
    if name not in csas:
        raise ValueError(f"netting set names CSA {name!r}, which is not in csa.yaml")
    return csas[name]


def simulation_grid(
    cfg: dict[str, Any], portfolio: Portfolio, csas: dict[str, CSA]
) -> tuple[np.ndarray, np.ndarray]:
    """Simulation grid and exposure times.

    Exposure times: weekly to ``weekly_until_years`` (null = the last cash flow), monthly
    after, plus every reset and payment date. Weekly spacing matters for collateralized
    netting sets: a payment inside the MPoR causes an exposure spike lasting one MPoR
    (14 days), and with Basel right-point weights a grid coarser than the MPoR weights
    those spikes wrongly (see docs/notes/exposure.md for the test against a daily grid).

    The simulation grid adds t - MPoR for every exposure time of a collateralized netting
    set, so the collateral can be read from the path.
    """
    weekly = cfg["simulation"].get("weekly_until_years")
    exposure_times = time_grid(
        portfolio.maturity,
        portfolio.maturity if weekly is None else float(weekly),
        extra=list(portfolio.event_times()),
    )
    back = [
        lookback_times(exposure_times, csa.mpor_years)
        for ns in portfolio.netting_sets.values()
        if (csa := netting_set_csa(csas, ns.csa)) is not None
    ]
    grid = np.unique(np.round(np.concatenate([exposure_times, *back]), 10))
    return grid, exposure_times


def stage_models(cfg: dict[str, Any], curve_res: BootstrapResult | None = None) -> Scenarios:
    """Simulate the risk factors and write the martingale checks and the fan chart."""
    curve_res = curve_res or stage_curve(cfg)
    hw, inputs = build_model(cfg, curve_res)
    scfg = cfg["simulation"]
    market = Market(hw, inputs.fx, inputs.equity, inputs.corr)
    pf = build_portfolio(cfg, market, curve_res.valuation_date)
    times, _ = simulation_grid(cfg, pf, load_csa_map(cfg))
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
    n_seeds = int(scfg["pooled_check_seeds"])
    seeds = [int(cfg["seed"]) + 1 + k for k in range(n_seeds)]
    pooled, per_seed = pooled_lognormal_martingale(
        hw, inputs.fx, inputs.equity, inputs.corr, times, int(scfg["n_paths"]), seeds
    )
    pooled.to_csv(tables / "fx_equity_martingale_pooled.csv", index=False, float_format="%.6g")
    per_seed.to_csv(tables / "fx_equity_martingale_by_seed.csv", index=False, float_format="%.6g")
    plots.plot_risk_factors(
        sc, curve_res.valuation_date, reports_dir(cfg, "figures") / "risk_factors.png"
    )
    log.info(
        "simulated %d paths x %d times; max |z|: bonds %.2f, FX %.2f, equity %.2f; "
        "pooled over %d seeds: FX %.2f, equity %.2f",
        sc.n_paths,
        len(times),
        mt["z"].abs().max(),
        lm["fx_z"].abs().max(),
        lm["equity_z"].abs().max(),
        n_seeds,
        pooled["fx_z_pooled"].abs().max(),
        pooled["equity_z_pooled"].abs().max(),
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
) -> tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]]:
    """Price every trade analytically and on the paths; write checks and DV01 tables.

    Returns the portfolio, the trade table and the pathwise trade values on the grid.
    """
    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    market = Market.from_scenarios(sc)
    pf = build_portfolio(cfg, market, curve_res.valuation_date)
    values = trade_values(pf, sc)
    keys = [float(k) for k in cfg["curve"]["key_rate_tenors"]]
    rows = []
    for ns, trade in pf.trades():
        pv0 = trade.price_t0(market)
        mc, se = mc_price_t0(trade, sc)
        vp = value_process_check(trade, sc, values[trade.trade_id])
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
    return pf, table, values


def exposure_profiles(
    pf: Portfolio,
    values: dict[str, np.ndarray],
    sc: Scenarios,
    exposure_times: np.ndarray,
    csas: dict[str, CSA],
) -> tuple[dict[tuple[str, str], ExposureProfile], pd.DataFrame]:
    """Profiles per (netting set, basis) and standalone trade exposure."""
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    profiles: dict[tuple[str, str], ExposureProfile] = {}
    trade_rows = []
    for name, ns in pf.netting_sets.items():
        v = netting_set_value([values[t.trade_id] for t in ns.trades])
        bases: list[tuple[str, CSA | None]] = [("uncollateralized", None)]
        if (csa := netting_set_csa(csas, ns.csa)) is not None:
            bases.append(("collateralized", csa))
        for basis, c in bases:
            e = exposure_paths(v, sc.times, exposure_times, c)
            profiles[name, basis] = build_profile(
                name, basis, e, exposure_times, disc, ns.maturity, sc.antithetic
            )
        for t in ns.trades:
            # standalone, uncollateralized, on the netting set's EPE horizon
            e = exposure_paths(values[t.trade_id], sc.times, exposure_times)
            p = build_profile(name, "standalone", e, exposure_times, disc, ns.maturity)
            trade_rows.append(
                {
                    "netting_set": name,
                    "trade_id": t.trade_id,
                    "type": t.kind,
                    "standalone_epe": p.epe,
                    "standalone_peak_pfe_97_5": p.peak(0.975)[0],
                }
            )
    return profiles, pd.DataFrame(trade_rows)


def exposure_summary(
    profiles: dict[tuple[str, str], ExposureProfile], trades: pd.DataFrame
) -> pd.DataFrame:
    """One row per netting set and basis, with collateral reduction and netting benefit."""
    rows = []
    for (name, _basis), p in profiles.items():
        row = p.summary()
        unc = profiles[name, "uncollateralized"]
        standalone = trades.loc[trades["netting_set"] == name, "standalone_epe"]
        row["netting_benefit"] = netting_benefit(standalone, unc.epe)
        row["collateral_reduction_epe"] = 1 - p.epe / unc.epe
        row["collateral_reduction_eepe"] = 1 - p.eepe / unc.eepe
        row["collateral_reduction_peak_pfe"] = 1 - p.peak()[0] / unc.peak()[0]
        rows.append(row)
    return pd.DataFrame(rows)


def collateral_decomposition(
    pf: Portfolio,
    values: dict[str, np.ndarray],
    sc: Scenarios,
    exposure_times: np.ndarray,
    csas: dict[str, CSA],
) -> pd.DataFrame:
    """Collateralized metrics with the MTA or the MPoR switched off, per CSA netting set.

    Separates the two sources of residual exposure under a VM CSA: the MPoR (value moves
    before collateral catches up) and the H + MTA under-collateralization band. Both
    variants use look-back times already on the grid (t and t - MPoR).
    """
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    rows = []
    for name, ns in pf.netting_sets.items():
        base = netting_set_csa(csas, ns.csa)
        if base is None:
            continue
        v = netting_set_value([values[t.trade_id] for t in ns.trades])
        variants = [
            ("base: MPoR and H + MTA", base),
            ("MTA = 0 (MPoR only)", replace(base, mta=0.0)),
            ("MPoR = 0 (H + MTA only)", replace(base, mpor_business_days=0.0)),
        ]
        for label, csa in variants:
            e = exposure_paths(v, sc.times, exposure_times, csa)
            p = build_profile(name, label, e, exposure_times, disc, ns.maturity, sc.antithetic)
            rows.append(
                {
                    "netting_set": name,
                    "variant": label,
                    "mpor_business_days": csa.mpor_business_days,
                    "threshold": csa.threshold,
                    "mta": csa.mta,
                    "epe": p.epe,
                    "eepe": p.eepe,
                    "peak_pfe_97_5": p.peak()[0],
                }
            )
    return pd.DataFrame(rows)


def convergence_table(
    cfg: dict[str, Any], market: Market, pf: Portfolio, path_counts: list[int]
) -> pd.DataFrame:
    """EPE and its standard error for increasing path counts (uncollateralized).

    Each count uses its own seed (base seed + n), so the rows are independent runs.
    """
    csas = load_csa_map(cfg)
    grid, ex_times = simulation_grid(cfg, pf, csas)
    # EPE only needs the first year, so the grid stops there
    grid, ex_times = grid[grid <= 1.0 + 1e-9], ex_times[ex_times <= 1.0 + 1e-9]
    rows = []
    for n in path_counts:
        sc = simulate(
            market.model, market.fx, market.eq, market.corr, grid, n, int(cfg["seed"]) + n
        )
        profiles, _ = exposure_profiles(pf, trade_values(pf, sc), sc, ex_times, csas)
        row: dict[str, float] = {"n_paths": n}
        for name in pf.netting_sets:
            s = profiles[name, "uncollateralized"].summary()
            row[f"epe_{name}"] = s["epe"]
            row[f"epe_se_{name}"] = s["epe_se"]
            row[f"epe_se_x_sqrt_n_{name}"] = s["epe_se"] * np.sqrt(n)
        rows.append(row)
    return pd.DataFrame(rows)


def stage_exposure(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
) -> tuple[dict[tuple[str, str], ExposureProfile], pd.DataFrame]:
    """Netted and collateralized exposure profiles, metrics, SQL reports and figure."""
    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    pf, _, values = products or stage_products(cfg, curve_res, sc)
    csas = load_csa_map(cfg)
    _, ex_times = simulation_grid(cfg, pf, csas)
    profiles, trades = exposure_profiles(pf, values, sc, ex_times, csas)
    summary = exposure_summary(profiles, trades)

    tables = reports_dir(cfg, "tables")
    profile_df = pd.concat([p.frame() for p in profiles.values()], ignore_index=True)
    profile_df.to_csv(tables / "exposure_profiles.csv", index=False, float_format="%.6g")
    summary.to_csv(tables / "exposure_summary.csv", index=False, float_format="%.10g")
    trades.to_csv(tables / "trade_exposure.csv", index=False, float_format="%.6g")

    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "exposure_profile", profile_df)
        store.write_table(con, "exposure_summary", summary)
        store.write_table(con, "trade_exposure", trades)
        q = "exposure_profile_by_netting_set"
        out = store.run_sql(con, resolve_path(cfg, "sql"), q)
        out.to_csv(tables / f"sql_{q}.csv", index=False, float_format="%.6g")
    finally:
        con.close()

    decomp = collateral_decomposition(pf, values, sc, ex_times, csas)
    decomp.to_csv(tables / "collateral_decomposition.csv", index=False, float_format="%.6g")

    counts = [int(n) for n in cfg["simulation"]["convergence_paths"]]
    conv = convergence_table(cfg, Market.from_scenarios(sc), pf, counts)
    conv.to_csv(tables / "exposure_convergence.csv", index=False, float_format="%.6g")

    plots.plot_exposure(
        profiles,
        curve_res.valuation_date,
        sc.n_paths,
        reports_dir(cfg, "figures") / "exposure_profiles.png",
    )
    for _, r in summary.iterrows():
        log.info(
            "exposure %s %s: EPE %.0f, EEPE %.0f, peak PFE97.5 %.0f at %.2fy",
            r["netting_set"],
            r["basis"],
            r["epe"],
            r["eepe"],
            r["peak_pfe_97_5"],
            r["t_peak_pfe_97_5"],
        )
    return profiles, summary


def credit_curves(cfg: dict[str, Any], pf: Portfolio, vd: pd.Timestamp) -> dict[str, CreditCurve]:
    """Flat hazard credit curve per netting set from its spread proxy and the config LGD."""
    mp = load_market_params(cfg, vd)
    lgd = float(cfg["cva"]["lgd"])
    return {
        name: CreditCurve(mp.value(ns.credit_spread), lgd) for name, ns in pf.netting_sets.items()
    }


def netting_set_cvas(
    pf: Portfolio,
    values: dict[str, np.ndarray],
    sc: Scenarios,
    exposure_times: np.ndarray,
    csas: dict[str, CSA],
    credit: dict[str, CreditCurve],
    cs01_bp: float = 1.0,
) -> dict[tuple[str, str], dict[str, float]]:
    """CVA, its standard error, CS01 and EPE per (netting set, basis)."""
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    out: dict[tuple[str, str], dict[str, float]] = {}
    for name, ns in pf.netting_sets.items():
        v = netting_set_value([values[t.trade_id] for t in ns.trades])
        bases: list[tuple[str, CSA | None]] = [("uncollateralized", None)]
        if (csa := netting_set_csa(csas, ns.csa)) is not None:
            bases.append(("collateralized", csa))
        for basis, c in bases:
            e = exposure_paths(v, sc.times, exposure_times, c)
            value, se = cva_with_se(exposure_times, e, disc, credit[name], sc.antithetic)
            p = build_profile(name, basis, e, exposure_times, disc, ns.maturity, sc.antithetic)
            out[name, basis] = {
                "cva": value,
                "cva_se": se,
                "cs01": cs01(exposure_times, p.dee, credit[name], cs01_bp),
                "epe": p.epe,
            }
    return out


def stage_cva(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
) -> pd.DataFrame:
    """CVA per counterparty, with and without collateral, CS01 and +/- curve shifts."""
    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    pf, _, values = products or stage_products(cfg, curve_res, sc)
    csas = load_csa_map(cfg)
    _, ex = simulation_grid(cfg, pf, csas)
    mp = load_market_params(cfg, curve_res.valuation_date)
    ccfg = cfg["cva"]
    lgd = float(ccfg["lgd"])
    credit = credit_curves(cfg, pf, curve_res.valuation_date)
    cs01_bp = float(ccfg["cs01_bp"])
    base = netting_set_cvas(pf, values, sc, ex, csas, credit, cs01_bp)

    # parallel curve shifts: same trades (terms fixed on the base curve), same seed
    market = Market.from_scenarios(sc)
    shifted = {}
    for bp in (-float(ccfg["curve_shift_bp"]), float(ccfg["curve_shift_bp"])):
        m = market.with_curve(market.curve.shift(bp))
        sc_b = simulate(
            m.model, m.fx, m.eq, m.corr, sc.times, sc.n_paths, int(cfg["seed"]), sc.antithetic
        )
        shifted[bp] = netting_set_cvas(pf, trade_values(pf, sc_b), sc_b, ex, csas, credit)

    rows = []
    for (name, basis), r in base.items():
        ns = pf.netting_sets[name]
        notional = ns.gross_notional()
        row = {
            "netting_set": name,
            "counterparty": ns.counterparty,
            "basis": basis,
            "spread_param": ns.credit_spread,
            "spread_bp": credit[name].spread / 1e-4,
            "spread_source": mp.params[ns.credit_spread].source,
            "spread_asof": mp.params[ns.credit_spread].asof,
            "lgd": lgd,
            "hazard": credit[name].hazard,
            "gross_notional": notional,
            "epe": r["epe"],
            "cva": r["cva"],
            "cva_se": r["cva_se"],
            "cva_bp_of_notional": r["cva"] / notional / 1e-4,
            "cs01": r["cs01"],
        }
        for bp, res in shifted.items():
            tag = "down" if bp < 0 else "up"
            row[f"cva_curve_{tag}_{abs(bp):g}bp"] = res[name, basis]["cva"]
            row[f"dcva_curve_{tag}_{abs(bp):g}bp"] = res[name, basis]["cva"] - r["cva"]
        rows.append(row)
    table = pd.DataFrame(rows)
    tables = reports_dir(cfg, "tables")
    table.to_csv(tables / "cva.csv", index=False, float_format="%.10g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "cva_summary", table)
    finally:
        con.close()
    for _, r in table.iterrows():
        log.info(
            "CVA %s %s: %.0f (SE %.0f, %.2f bp of notional), CS01 %.0f",
            r["netting_set"],
            r["basis"],
            r["cva"],
            r["cva_se"],
            r["cva_bp_of_notional"],
            r["cs01"],
        )
    return table


def netting_set_bases(csas: dict[str, CSA], csa_name: str) -> list[tuple[str, CSA | None]]:
    """Collateral bases reported for a netting set: always uncollateralized, plus its CSA."""
    bases: list[tuple[str, CSA | None]] = [("uncollateralized", None)]
    if (csa := netting_set_csa(csas, csa_name)) is not None:
        bases.append(("collateralized", csa))
    return bases


def trade_attribution(
    pf: Portfolio,
    values: dict[str, np.ndarray],
    sc: Scenarios,
    exposure_times: np.ndarray,
    csas: dict[str, CSA],
    credit: dict[str, CreditCurve],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Euler contributions per trade (with standalone metrics for contrast) and profiles."""
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    tables, profiles = [], []
    for name, ns in pf.netting_sets.items():
        tv = {t.trade_id: values[t.trade_id] for t in ns.trades}
        v = netting_set_value(list(tv.values()))
        horizon = metrics.basel_horizon(ns.maturity)
        for basis, csa in netting_set_bases(csas, ns.csa):
            alloc = EulerAllocator(v, sc.times, exposure_times, csa)
            att = attribute(
                name,
                basis,
                alloc,
                tv,
                exposure_times,
                disc,
                credit[name],
                ns.maturity,
                sc.antithetic,
            )
            tb = att.table()
            tb.insert(3, "type", [t.kind for t in ns.trades])
            standalone_epe, standalone_cva = [], []
            for tid in tv:
                e = EulerAllocator(tv[tid], sc.times, exposure_times, csa).exposure
                standalone_epe.append(metrics.epe(exposure_times, e.mean(axis=0), horizon))
                standalone_cva.append(
                    float(cva_paths(exposure_times, e, disc, credit[name]).mean())
                )
            tb["standalone_epe"] = standalone_epe
            tb["standalone_cva"] = standalone_cva
            tb["netting_set_epe"] = att.total["epe"]
            tb["netting_set_eepe"] = att.total["eepe"]
            tb["netting_set_cva"] = att.total["cva"]
            tables.append(tb)
            profiles.append(att.profile_frame())
    return pd.concat(tables, ignore_index=True), pd.concat(profiles, ignore_index=True)


def proposed_trade_cva(
    cfg: dict[str, Any],
    pf: Portfolio,
    values: dict[str, np.ndarray],
    sc: Scenarios,
    exposure_times: np.ndarray,
    csas: dict[str, CSA],
    credit: dict[str, CreditCurve],
    vd: pd.Timestamp,
) -> pd.DataFrame:
    """Incremental CVA of each proposed trade in ``attribution.proposed_trades``."""
    market = Market.from_scenarios(sc)
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    on_grid = set(np.round(exposure_times, 8))
    rows = []
    for item in cfg.get("attribution", {}).get("proposed_trades", []):
        name = item["netting_set"]
        ns = pf.netting_sets[name]
        trade = build_trade(item["trade"], vd, market)
        missing = [t for t in trade.event_times() if round(float(t), 8) not in on_grid]
        if missing:
            raise ValueError(
                f"proposed trade {trade.trade_id}: {len(missing)} reset or payment dates are "
                "not on the exposure grid; use a tenor starting on the valuation date"
            )
        v_new = trade.values(sc)
        v = netting_set_value([values[t.trade_id] for t in ns.trades])
        for basis, csa in netting_set_bases(csas, ns.csa):
            r = incremental_cva(
                v, v_new, sc.times, exposure_times, disc, credit[name], csa, sc.antithetic
            )
            rows.append(
                {
                    "trade_id": trade.trade_id,
                    "netting_set": name,
                    "basis": basis,
                    "purpose": item.get("purpose", ""),
                    **trade.terms(),
                    "pv_t0": trade.price_t0(market),
                    **r,
                    "incremental_cva_pct": r["incremental_cva"] / r["cva_before"],
                }
            )
    out = pd.DataFrame(rows)
    # terms() repeats trade_id; keep the netting set from the config entry
    return out.loc[:, ~out.columns.duplicated()]


def stage_attribution(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Euler attribution of EPE, EEPE and CVA to trades; incremental CVA of proposed trades."""
    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    pf, _, values = products or stage_products(cfg, curve_res, sc)
    csas = load_csa_map(cfg)
    _, ex = simulation_grid(cfg, pf, csas)
    vd = curve_res.valuation_date
    credit = credit_curves(cfg, pf, vd)
    table, profiles = trade_attribution(pf, values, sc, ex, csas, credit)
    inc = proposed_trade_cva(cfg, pf, values, sc, ex, csas, credit, vd)

    tables = reports_dir(cfg, "tables")
    table.to_csv(tables / "attribution_trades.csv", index=False, float_format="%.10g")
    profiles.to_csv(tables / "attribution_profiles.csv", index=False, float_format="%.6g")
    inc.to_csv(tables / "incremental_cva.csv", index=False, float_format="%.10g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "trade_attribution", table)
        store.write_table(con, "incremental_cva", inc)
        top = store.run_sql(con, resolve_path(cfg, "sql"), "top_contributors")
        top.to_csv(tables / "sql_top_contributors.csv", index=False, float_format="%.6g")
    finally:
        con.close()
    plots.plot_attribution(
        profiles, table, vd, sc.n_paths, reports_dir(cfg, "figures") / "attribution.png"
    )
    for (name, basis), g in table.groupby(["netting_set", "basis"], sort=False):
        top_row = g.loc[g["cva_contribution"].idxmax()]
        log.info(
            "attribution %s %s: largest CVA contribution %s %.0f (%.0f%% of %.0f)",
            name,
            basis,
            top_row["trade_id"],
            top_row["cva_contribution"],
            100 * top_row["cva_share"],
            top_row["netting_set_cva"],
        )
    for _, r in inc.iterrows():
        log.info(
            "incremental CVA %s in %s %s: %+.0f (SE %.0f), first dollar %+.0f",
            r["trade_id"],
            r["netting_set"],
            r["basis"],
            r["incremental_cva"],
            r["incremental_cva_se"],
            r["marginal_cva"],
        )
    return table, inc


def stage_assumptions(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Discounting and valuation assumption study: PV, EEPE, peak PFE and CVA per scenario."""
    from ccr import assumptions

    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    products = products or stage_products(cfg, curve_res, sc)
    scenarios = assumptions.run_study(cfg, curve_res, sc, products)
    table = assumptions.study_table(scenarios)
    tables = reports_dir(cfg, "tables")
    table.to_csv(tables / "assumption_study.csv", index=False, float_format="%.10g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "assumption_study", table)
    finally:
        con.close()
    plots.plot_assumptions(
        table, curve_res.valuation_date, sc.n_paths, reports_dir(cfg, "figures") / "assumptions.png"
    )
    for _, r in table.iterrows():
        log.info(
            "assumption %-22s %s %-16s CVA %8.0f (%+6.1f%%, SE of change %.0f), EEPE %9.0f, "
            "peak PFE %10.0f",
            r["scenario"],
            r["netting_set"],
            r["basis"],
            r["cva"],
            100 * r["pct_cva"],
            r["d_cva_se"],
            r["eepe"],
            r["peak_pfe_97_5"],
        )
    return table


def stage_sft(cfg: dict[str, Any], curve_res: BootstrapResult | None = None) -> Any:
    """Securities financing netting sets: exposure, Basel E* benchmark and sweeps."""
    from ccr.collateral import sft

    curve_res = curve_res or stage_curve(cfg)
    market = build_market(cfg, curve_res)
    scfg = cfg["simulation"]
    run = sft.run_sft(
        cfg["sft"],
        market.model,
        market.fx,
        market.eq,
        market.corr,
        curve_res.valuation_date,
        int(scfg["n_paths"]),
        int(cfg["seed"]),
        bool(scfg["antithetic"]),
    )
    tables = reports_dir(cfg, "tables")
    run.summary.to_csv(tables / "sft_summary.csv", index=False, float_format="%.10g")
    run.profiles.to_csv(tables / "sft_profiles.csv", index=False, float_format="%.6g")
    run.sweeps.to_csv(tables / "sft_sweeps.csv", index=False, float_format="%.10g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "sft_summary", run.summary)
        store.write_table(con, "sft_sweeps", run.sweeps)
    finally:
        con.close()
    plots.plot_sft(
        run.profiles,
        run.sweeps,
        curve_res.valuation_date,
        int(scfg["n_paths"]),
        reports_dir(cfg, "figures") / "sft.png",
    )
    for _, r in run.summary.iterrows():
        log.info(
            "SFT %-6s EPE %9.0f (SE %.0f), EEPE %9.0f, peak PFE 97.5%% %10.0f, 99%% %10.0f, "
            "Basel E* %10.0f",
            r["netting_set"],
            r["epe"],
            r["epe_se"],
            r["eepe"],
            r["peak_pfe_97_5"],
            r["peak_pfe_99"],
            r["e_star"],
        )
    return run


def subset_eepe(
    pf: Portfolio, values: dict[str, np.ndarray], sc: Scenarios, exposure_times: np.ndarray
) -> Callable[[Sequence[str]], float]:
    """A function giving the uncollateralized EEPE of any set of trades netted together.

    The horizon is the longest maturity in the set, so EEPE runs over min(1 year, that
    maturity). Used for each trade alone and for each asset class of a netting set.
    """
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    maturity = {t.trade_id: t.maturity for ns in pf.netting_sets.values() for t in ns.trades}

    def eepe(trade_ids: Sequence[str]) -> float:
        v = sum(values[i] for i in trade_ids)
        e = exposure_paths(v, sc.times, exposure_times)
        horizon = max(maturity[i] for i in trade_ids)
        return build_profile(
            "subset", "uncollateralized", e, exposure_times, disc, horizon, sc.antithetic
        ).eepe

    return eepe


def stage_saccr(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
    exposure: pd.DataFrame | None = None,
) -> Any:
    """SA-CCR EAD per netting set against 1.4 x EEPE, trade detail and variants."""
    from ccr.saccr.run import run_saccr

    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    products = products or stage_products(cfg, curve_res, sc)
    if exposure is None:
        _, exposure = stage_exposure(cfg, curve_res, sc, products)
    pf, table, values = products
    csas = load_csa_map(cfg)
    _, ex_times = simulation_grid(cfg, pf, csas)
    run = run_saccr(
        cfg.get("saccr", {}),
        pf,
        Market.from_scenarios(sc),
        dict(zip(table["trade_id"], table["pv_t0"], strict=True)),
        {name: netting_set_csa(csas, ns.csa) for name, ns in pf.netting_sets.items()},
        {(r.netting_set, r.basis): float(r.eepe) for r in exposure.itertuples()},
        subset_eepe(pf, values, sc, ex_times),
    )
    tables = reports_dir(cfg, "tables")
    run.summary.to_csv(tables / "saccr_summary.csv", index=False, float_format="%.10g")
    run.trades.to_csv(tables / "saccr_trades.csv", index=False, float_format="%.10g")
    run.variants.to_csv(tables / "saccr_variants.csv", index=False, float_format="%.10g")
    run.classes.to_csv(tables / "saccr_classes.csv", index=False, float_format="%.10g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "saccr_summary", run.summary)
        store.write_table(con, "saccr_trades", run.trades)
    finally:
        con.close()
    plots.plot_saccr(
        run.summary,
        run.trades,
        curve_res.valuation_date,
        sc.n_paths,
        reports_dir(cfg, "figures") / "saccr.png",
    )
    for r in run.summary.itertuples():
        log.info(
            "SA-CCR %s %-16s RC %9.0f AddOn IR %9.0f FX %9.0f EQ %9.0f mult %.3f EAD %10.0f; "
            "1.4 x EEPE %10.0f; ratio %.2f",
            r.netting_set,
            r.basis,
            r.rc,
            r.addon_ir,
            r.addon_fx,
            r.addon_eq,
            r.multiplier,
            r.ead,
            r.ead_imm,
            r.ratio,
        )
    return run


def stage_stress(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
) -> Any:
    """Fed severely adverse scenario as instantaneous shocks: every quarter, the worst
    quarter against base, and the worst quarter one factor at a time."""
    from ccr.stress.run import run_stress

    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    products = products or stage_products(cfg, curve_res, sc)
    vd = curve_res.valuation_date
    scfg = cfg["stress"]
    path = fed.read_scenario(resolve_path(cfg, "snapshot"), scfg["files"], scfg["scenario"])
    jump = fed.Jumpoff.from_yaml(resolve_path(cfg, "fed_jumpoff"))
    if jump.quarter != path.index[0] - 1:
        raise fed.ScenarioError(
            f"jump-off {jump.quarter} is not the quarter before the scenario start "
            f"{path.index[0]}; run `python -m ccr fetch-scenario`"
        )
    yields = market_data(cfg).cmt_par_yields(vd)
    run = run_stress(cfg, curve_res, sc, products, yields, path, jump.values)
    tables = reports_dir(cfg, "tables")
    for name, df in [
        ("stress_scenario", run.scenario),
        ("stress_quarters", run.quarters),
        ("stress_factors", run.factors),
        ("stress_summary", run.summary),
        ("stress_profiles", run.profiles),
    ]:
        df.to_csv(tables / f"{name}.csv", index=False, float_format="%.10g")
    spreads = pd.DataFrame(
        [(n, b, s) for n, (b, s) in run.spreads.items()],
        columns=["netting_set", "spread_base", "spread_stressed"],
    )
    spreads.insert(1, "quarter", run.worst_quarter)
    spreads.to_csv(tables / "stress_spreads.csv", index=False, float_format="%.10g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "stress_scenario", run.scenario)
        store.write_table(con, "stress_summary", run.summary)
    finally:
        con.close()
    plots.plot_stress(
        run.scenario,
        run.quarters,
        run.factors,
        run.worst_quarter,
        vd,
        sc.n_paths,
        reports_dir(cfg, "figures") / "stress.png",
    )
    for r in run.summary.itertuples():
        log.info(
            "stress %-8s %s %-16s PV %11.0f EEPE %10.0f peak PFE %11.0f CVA %9.0f (%+.1f%%)",
            r.scenario,
            r.netting_set,
            r.basis,
            r.pv,
            r.eepe,
            r.peak_pfe_97_5,
            r.cva,
            100 * r.pct_cva,
        )
    return run


def stage_ml(
    cfg: dict[str, Any],
    curve_res: BootstrapResult | None = None,
    sc: Scenarios | None = None,
    products: tuple[Portfolio, pd.DataFrame, dict[str, np.ndarray]] | None = None,
) -> Any:
    """Surrogate pricers in the exposure engine against full repricing on the base paths."""
    from ccr.ml.run import run_ml

    curve_res = curve_res or stage_curve(cfg)
    sc = sc or stage_models(cfg, curve_res)
    pf, _, _ = products or stage_products(cfg, curve_res, sc)
    csas = load_csa_map(cfg)
    _, ex_times = simulation_grid(cfg, pf, csas)
    credit = credit_curves(cfg, pf, curve_res.valuation_date)
    items = [
        (name, ns, netting_set_csa(csas, ns.csa), credit[name])
        for name, ns in pf.netting_sets.items()
    ]
    run = run_ml(cfg, items, sc, ex_times)
    tables = reports_dir(cfg, "tables")
    run.accuracy.to_csv(tables / "ml_accuracy.csv", index=False, float_format="%.10g")
    run.timings.to_csv(tables / "ml_timings.csv", index=False, float_format="%.6g")
    run.profiles.to_csv(tables / "ml_profiles.csv", index=False, float_format="%.6g")
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "ml_accuracy", run.accuracy)
        store.write_table(con, "ml_timings", run.timings)
    finally:
        con.close()
    plots.plot_ml(
        run.accuracy,
        run.timings,
        run.profiles,
        curve_res.valuation_date,
        sc.n_paths,
        reports_dir(cfg, "figures") / "ml_surrogate.png",
    )
    for r in run.accuracy.itertuples():
        log.info(
            "ml %s %-16s %-11s n=%5d: EE error %.2f%% of peak, PFE %.2f%%, CVA %+.2f%%",
            r.netting_set,
            r.basis,
            r.method,
            r.n_train,
            100 * r.ee_error,
            100 * r.pfe_error,
            100 * r.cva_error,
        )
    return run


@dataclass
class BacktestRun:
    history: History
    windows: pd.DataFrame  # one row per (frequency, window, portfolio)
    pfe_summary: pd.DataFrame
    overlap: pd.DataFrame
    var_days: pd.DataFrame
    var_summary: pd.DataFrame


def require_licensed(cfg: dict[str, Any], what: str) -> None:
    missing = missing_restricted_files(resolve_path(cfg, "snapshot"))
    if missing:
        raise RuntimeError(f"{what} needs the licensed files {missing}; run `make data`")


def stage_backtest(cfg: dict[str, Any], md: MarketData | None = None) -> BacktestRun:
    """PFE backtest (monthly and weekly start dates) and historical VaR/ES backtest.

    Needs the licensed SPY prices; recalibrates point in time on every start date.
    """
    require_licensed(cfg, "the backtest")
    md = md or market_data(cfg)
    h = History.build(md, cfg)
    path = resolve_path(cfg, "portfolio")
    b = cfg["backtest"]
    q = float(b["pfe"]["quantile"])
    cal_log = logging.getLogger("ccr.models.calibration")
    level = cal_log.level
    cal_log.setLevel(logging.ERROR)  # the bound warning is a column of the windows table
    try:
        windows = pd.concat(
            [bt_pfe.run_backtest(h, cfg, path, f) for f in b["pfe"]["frequencies"]],
            ignore_index=True,
        )
        var_days = bt_var.run_var_backtest(h, cfg, path)
    finally:
        cal_log.setLevel(level)
    run = BacktestRun(
        history=h,
        windows=windows,
        pfe_summary=bt_pfe.summarize(windows, q, b["traffic_light"]),
        overlap=bt_pfe.overlap_analysis(windows, q),
        var_days=var_days,
        var_summary=bt_var.summarize_var(var_days, cfg),
    )
    out = reports_dir(cfg, "tables")
    # monthly windows only: the weekly ones (about 6,500 rows) stay in DuckDB
    monthly = run.windows[run.windows["frequency"] == "monthly"]
    monthly.to_csv(out / "backtest_pfe_windows.csv", index=False, float_format="%.10g")
    run.pfe_summary.to_csv(out / "backtest_pfe_summary.csv", index=False)
    run.overlap.to_csv(out / "backtest_pfe_overlap.csv", index=False)
    run.var_days.to_csv(out / "backtest_var_days.csv", index=False, float_format="%.10g")
    run.var_summary.to_csv(out / "backtest_var_summary.csv", index=False)
    con = store.connect(resolve_path(cfg, "duckdb"))
    try:
        store.write_table(con, "backtest_pfe_windows", run.windows)
        store.write_table(con, "backtest_pfe_summary", run.pfe_summary)
        store.write_table(con, "backtest_var_days", run.var_days)
    finally:
        con.close()
    plots.plot_backtest(
        windows,
        run.pfe_summary,
        run.overlap,
        var_days,
        reports_dir(cfg, "figures") / "backtest.png",
    )
    mo = run.pfe_summary[run.pfe_summary["frequency"] == "monthly"]
    for r in mo[mo["kind"] == "netting set"].itertuples():
        log.info(
            "PFE backtest %s: %d exceedances in %d windows (expected %.1f), Kupiec p %.3f, %s",
            r.portfolio,
            r.x_hi,
            r.n,
            r.expected,
            r.kupiec_p_hi,
            r.zone_hi,
        )
    v = run.var_summary.iloc[0]
    log.info(
        "VaR backtest: %d exceptions in %d days (expected %.1f), Kupiec p %.3f, %s",
        v["exceptions"],
        v["n"],
        v["expected"],
        v["kupiec_p"],
        v["zone"],
    )
    return run


def stage_monitoring(
    cfg: dict[str, Any], history: History | None = None, phase1_seconds: float | None = None
) -> pd.DataFrame:
    """Monitoring report as of the valuation date (reads the tables of the last run).

    ``phase1_seconds``: run time of the Phase 1 stages; read from ``run_timings.csv`` when
    not given.
    """
    require_licensed(cfg, "the monitoring report")
    md = market_data(cfg)
    vd = valuation_date(cfg, md)
    h = history or History.build(md, cfg)
    mp = load_market_params(cfg, vd)
    t = reports_dir(cfg, "tables")
    tables = {
        name: pd.read_csv(t / f"{name}.csv")
        for name in (
            "exposure_summary",
            "cva",
            "curve_repricing",
            "martingale_test",
            "fx_equity_martingale_pooled",
            "backtest_pfe_summary",
            "backtest_var_summary",
        )
    }
    drift = mon.parameter_drift(h, mp, vd, cfg)
    dq = mon.dq_counts(store.read_exceptions(resolve_path(cfg, "duckdb")), vd, cfg)
    if phase1_seconds is None and (t / "run_timings.csv").exists():
        tm = pd.read_csv(t / "run_timings.csv")
        phase1_seconds = float(
            tm.loc[tm["stage"].isin(cfg["monitoring"]["phase1_stages"]), "seconds"].sum()
        )
    rep = mon.monitoring_report(cfg, tables, drift, dq, phase1_seconds)
    rep.insert(0, "asof", f"{vd:%Y-%m-%d}")
    rep.to_csv(t / "monitoring.csv", index=False)
    counts = rep["status"].value_counts().to_dict()
    log.info("monitoring: overall %s, %s", mon.overall(rep), counts)
    return rep


def stage_all(cfg: dict[str, Any]) -> None:
    """Every offline stage, in order, then RESULTS.md and the README blocks."""
    from ccr import report

    times: list[tuple[str, float]] = []
    t_start = t0 = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal t0
        now = time.perf_counter()
        times.append((stage, now - t0))
        t0 = now

    stage_load(cfg)
    lap("load")
    res = stage_curve(cfg)
    lap("curve")
    sc = stage_models(cfg, res)
    lap("models")
    prod = stage_products(cfg, res, sc)
    lap("products")
    _, exposure = stage_exposure(cfg, res, sc, prod)
    lap("exposure")
    stage_cva(cfg, res, sc, prod)
    lap("cva")
    stage_attribution(cfg, res, sc, prod)
    lap("attribution")
    stage_assumptions(cfg, res, sc, prod)
    lap("assumptions")
    stage_sft(cfg, res)
    lap("sft")
    stage_saccr(cfg, res, sc, prod, exposure)
    lap("saccr")
    stage_stress(cfg, res, sc, prod)
    lap("stress")
    stage_ml(cfg, res, sc, prod)
    lap("ml")
    missing = missing_restricted_files(resolve_path(cfg, "snapshot"))
    if missing:
        log.warning(
            "backtest and monitoring skipped: they need the licensed files %s; the committed "
            "tables are used in the report",
            missing,
        )
    else:
        bt = stage_backtest(cfg)
        lap("backtest")
        phase1 = sum(sec for st, sec in times if st in cfg["monitoring"]["phase1_stages"])
        stage_monitoring(cfg, bt.history, phase1)
        lap("monitoring")
    times.append(("total", time.perf_counter() - t_start))
    pd.DataFrame(times, columns=["stage", "seconds"]).to_csv(
        reports_dir(cfg, "tables") / "run_timings.csv", index=False, float_format="%.1f"
    )
    out = report.write_results(cfg)
    log.info("wrote %s and the README results blocks", out.name)
