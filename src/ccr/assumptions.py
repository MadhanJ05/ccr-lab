"""Discounting and valuation assumption study.

Reruns exposure and CVA for the base portfolio with one assumption changed at a time:

    (a) base: Treasury curve, log-linear discount factors, linear par interpolation
    (b) curve interpolation: cubic spline on zero rates; PCHIP (monotone cubic) on par yields
    (c) curve level: every zero rate moved by -25 bp and +25 bp, a proxy for discounting on
        a swap curve instead of Treasuries; once with the booked trade terms, once with the
        trades re-struck at market on the shifted curve (which isolates the level effect
        from the trades moving into or out of the money)
    (d) curve date: the Treasury curve of another date, with every trade re-struck at market
        on that curve (swaps at par, FX forward at the forward, option at the money)
    (e) MPoR of 5, 10 and 20 business days (collateralized netting set only)
    (f) LGD 40% instead of 60%: once with the hazard re-implied from the same spread (credit
        triangle), once with the hazard held at its 60% value

Everything else stays at base: Hull-White a and sigma, vols, correlations, spots, credit
spreads, seed and path count. Each row has a kind: "assumption" (a modelling choice:
rows b, c, e and the credit-triangle LGD row), "regime" (row d, a market state rather
than a choice) or "contrast" (LGD with the hazard held, which is not consistent with a
spread-implied hazard and shows what LGD would do under a historical PD).

Rows (b), (c) and (f) keep the base time grid and seed, so
they use the same random numbers as the base run, and the standard error of each change
comes from the pathwise CVA difference. Row (d) has its own trade schedule, hence its own
grid and paths. Row (e) needs look-back points for every MPoR, so its three rows share one
simulation on an extended grid and are compared with its own 10-day row.

Money in USD, times in years.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ccr import pipeline as P
from ccr.collateral.csa import CSA
from ccr.config import resolve_path
from ccr.curves.bootstrap import BootstrapResult, bootstrap_treasury
from ccr.cva.cva import CreditCurve, cva_paths
from ccr.data.market import MarketData
from ccr.exposure.engine import (
    ExposureProfile,
    build_profile,
    exposure_paths,
    netting_set_value,
)
from ccr.models.scenario import Scenarios, mc_mean_se, simulate
from ccr.products.base import Market
from ccr.products.portfolio import Portfolio, load_portfolio, trade_values

Array = NDArray[np.float64]
Key = tuple[str, str]  # (netting set, basis)
DESCRIBE = {
    "log_linear": "Log-linear discount factors",
    "cubic_zero": "Cubic spline on zero rates",
    "linear": "Linear par yields",
    "pchip": "PCHIP on par yields",
}


@dataclass
class Evaluation:
    """Metrics per (netting set, basis) under one assumption, with pathwise CVA."""

    metrics: dict[Key, dict[str, float]]
    cva_paths: dict[Key, Array]
    sim: str  # simulation id: evaluations with the same id share random numbers
    profiles: dict[Key, ExposureProfile] | None = None


def evaluate(
    pf: Portfolio,
    values: dict[str, Array],
    sc: Scenarios,
    exposure_times: Array,
    ns_csa: dict[str, CSA | None],
    credit: dict[str, CreditCurve],
    sim: str,
    bases: tuple[str, ...] = ("uncollateralized", "collateralized"),
) -> Evaluation:
    """PV at time 0, EPE, EEPE, peak PFE 97.5% and CVA for every netting set and basis."""
    market = Market.from_scenarios(sc)
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    metrics: dict[Key, dict[str, float]] = {}
    paths: dict[Key, Array] = {}
    profiles: dict[Key, ExposureProfile] = {}
    for name, ns in pf.netting_sets.items():
        v = netting_set_value([values[t.trade_id] for t in ns.trades])
        pv = float(sum(t.price_t0(market) for t in ns.trades))
        options: list[tuple[str, CSA | None]] = [("uncollateralized", None)]
        if ns_csa[name] is not None:
            options.append(("collateralized", ns_csa[name]))
        for basis, csa in options:
            if basis not in bases:
                continue
            e = exposure_paths(v, sc.times, exposure_times, csa)
            prof = build_profile(name, basis, e, exposure_times, disc, ns.maturity, sc.antithetic)
            cp = cva_paths(exposure_times, e, disc, credit[name])
            cva, cva_se = mc_mean_se(cp, sc.antithetic)
            peak, t_peak = prof.peak(0.975)
            metrics[name, basis] = {
                "pv": pv,
                "epe": prof.epe,
                "eepe": prof.eepe,
                "peak_pfe_97_5": peak,
                "t_peak_pfe_97_5": t_peak,
                "cva": float(cva),
                "cva_se": float(cva_se),
            }
            paths[name, basis] = cp
            profiles[name, basis] = prof
    return Evaluation(metrics, paths, sim, profiles)


@dataclass
class Scenario:
    id: str
    group: str
    kind: str  # base, assumption, regime or contrast
    label: str
    evaluation: Evaluation
    reference: str  # id of the scenario its changes are measured against


def simulate_market(cfg: dict[str, Any], market: Market, grid: Array) -> Scenarios:
    """Simulate ``market`` on ``grid`` with the config's path count, seed and antithetics."""
    s = cfg["simulation"]
    return simulate(
        market.model,
        market.fx,
        market.eq,
        market.corr,
        grid,
        int(s["n_paths"]),
        int(cfg["seed"]),
        bool(s["antithetic"]),
    )


def run_study(
    cfg: dict[str, Any],
    curve_res: BootstrapResult,
    sc: Scenarios,
    products: tuple[Portfolio, pd.DataFrame | None, dict[str, Array]],
    md: MarketData | None = None,
) -> list[Scenario]:
    """Every scenario of the study, base first.

    ``md`` supplies the CMT yields for rebuilt curves (default: the clean DuckDB tables).
    """
    acfg = cfg["assumptions"]
    pf, _, values = products
    vd = curve_res.valuation_date
    csas = P.load_csa_map(cfg)
    ns_csa = {name: P.netting_set_csa(csas, ns.csa) for name, ns in pf.netting_sets.items()}
    _, ex = P.simulation_grid(cfg, pf, csas)
    credit = P.credit_curves(cfg, pf, vd)
    market = Market.from_scenarios(sc)
    md = md or P.market_data(cfg)
    yields = md.cmt_par_yields(vd)
    out: list[Scenario] = []

    def add(sid: str, group: str, kind: str, label: str, ev: Evaluation, ref: str = "base") -> None:
        out.append(Scenario(sid, group, kind, label, ev, ref))

    base = evaluate(pf, values, sc, ex, ns_csa, credit, "base")
    add("base", "a", "base", "Base: Treasury curve, log-linear discount factors", base, "base")

    def on_curve(curve, sid: str, group: str, label: str, restrike: bool = False) -> None:
        # same valuation date, so the same schedule and grid as the base run: common random
        # numbers. Booked terms keep the base trades; re-struck trades are at market on curve
        m = market.with_curve(curve)
        book = load_portfolio(resolve_path(cfg, "portfolio"), vd, m) if restrike else pf
        sc_s = simulate_market(cfg, m, sc.times)
        ev = evaluate(book, trade_values(book, sc_s), sc_s, ex, ns_csa, credit, "base")
        add(sid, group, "assumption", label, ev)

    # (b) interpolation
    for interp in acfg.get("curve_interpolation", []):
        curve = bootstrap_treasury(vd, yields, interp, report=False).curve
        on_curve(curve, f"interp_{interp}", "b", DESCRIBE[interp])
    for par_interp in acfg.get("par_interpolation", []):
        curve = bootstrap_treasury(vd, yields, report=False, par_interpolation=par_interp).curve
        on_curve(curve, f"par_{par_interp}", "b", DESCRIBE[par_interp])

    # (c) curve level: booked terms, then re-struck at market
    for restrike in (False, True):
        for bp in acfg.get("curve_shift_bp", []):
            terms = "re-struck at market" if restrike else "booked terms"
            on_curve(
                market.curve.shift(float(bp)),
                f"shift_{float(bp):+g}bp" + ("_restruck" if restrike else ""),
                "c",
                f"Curve {float(bp):+g} bp, {terms}",
                restrike,
            )

    # (d) curve of another date, trades re-struck at market on it
    if (other := acfg.get("curve_date")) is not None:
        d = pd.Timestamp(other)
        curve = bootstrap_treasury(d, md.cmt_par_yields(d), report=False).curve
        m = market.with_curve(curve)
        pf_d = load_portfolio(resolve_path(cfg, "portfolio"), d, m)
        grid_d, ex_d = P.simulation_grid(cfg, pf_d, csas)
        sc_d = simulate_market(cfg, m, grid_d)
        ev = evaluate(pf_d, trade_values(pf_d, sc_d), sc_d, ex_d, ns_csa, credit, "date")
        add("curve_date", "d", "regime", f"Curve of {d:%Y-%m-%d}, re-struck at market", ev)

    # (e) MPoR: one simulation with look-back points for every MPoR
    mpors = [float(x) for x in acfg.get("mpor_business_days", [])]
    if mpors:
        variants = {
            m: {n: (replace(c, mpor_business_days=m) if c else None) for n, c in ns_csa.items()}
            for m in mpors
        }
        grids = [
            P.simulation_grid(cfg, pf, {**csas, **{c.name: c for c in v.values() if c}})[0]
            for v in variants.values()
        ]
        grid_e = np.unique(np.round(np.concatenate(grids), 10))
        sc_e = simulate_market(cfg, market, grid_e)
        values_e = trade_values(pf, sc_e)
        ref = f"mpor_{10:g}bd" if 10.0 in mpors else f"mpor_{mpors[0]:g}bd"
        for m, v in variants.items():
            ev = evaluate(pf, values_e, sc_e, ex, v, credit, "mpor", bases=("collateralized",))
            add(f"mpor_{m:g}bd", "e", "assumption", f"MPoR {m:g} business days", ev, ref)

    # (f) LGD on the base paths
    for lgd in acfg.get("lgd", []):
        lgd = float(lgd)
        tri = {n: CreditCurve(c.spread, lgd) for n, c in credit.items()}
        held = {n: CreditCurve(c.spread * lgd / c.lgd, lgd) for n, c in credit.items()}
        pct = f"{100 * lgd:g}%"
        add(
            f"lgd_{pct}_triangle",
            "f",
            "assumption",
            f"LGD {pct}, hazard from spread",
            evaluate(pf, values, sc, ex, ns_csa, tri, "base"),
        )
        add(
            f"lgd_{pct}_hazard_held",
            "f",
            "contrast",
            f"LGD {pct}, hazard held at base",
            evaluate(pf, values, sc, ex, ns_csa, held, "base"),
        )
    return out


def study_table(scenarios: list[Scenario]) -> pd.DataFrame:
    """One row per scenario, netting set and basis, with changes against the reference.

    The standard error of the CVA change uses the pathwise difference when the scenario and
    its reference share random numbers, else the two standard errors in quadrature.
    """
    by_id = {s.id: s for s in scenarios}
    rows = []
    for s in scenarios:
        ref = by_id[s.reference]
        for key, m in s.evaluation.metrics.items():
            r = ref.evaluation.metrics[key]
            if s.evaluation.sim == ref.evaluation.sim:
                diff = s.evaluation.cva_paths[key] - ref.evaluation.cva_paths[key]
                d_se = float(mc_mean_se(diff)[1])
            else:
                d_se = float(np.hypot(m["cva_se"], r["cva_se"]))
            rows.append(
                {
                    "scenario": s.id,
                    "group": s.group,
                    "kind": s.kind,
                    "label": s.label,
                    "reference": s.reference,
                    "netting_set": key[0],
                    "basis": key[1],
                    **m,
                    "d_pv": m["pv"] - r["pv"],
                    "d_eepe": m["eepe"] - r["eepe"],
                    "d_peak_pfe_97_5": m["peak_pfe_97_5"] - r["peak_pfe_97_5"],
                    "d_cva": m["cva"] - r["cva"],
                    "d_cva_se": d_se,
                    "pct_eepe": m["eepe"] / r["eepe"] - 1,
                    "pct_peak_pfe_97_5": m["peak_pfe_97_5"] / r["peak_pfe_97_5"] - 1,
                    "pct_cva": m["cva"] / r["cva"] - 1,
                }
            )
    return pd.DataFrame(rows)


def most_material(table: pd.DataFrame) -> pd.DataFrame:
    """Per netting set and basis, the modelling assumption with the largest CVA change.

    Only rows of kind "assumption" count; regime and contrast rows are reported but are
    not choices a modeller makes for this book.
    """
    t = table[(table["kind"] == "assumption") & (table["scenario"] != table["reference"])]
    idx = t.groupby(["netting_set", "basis"], sort=False)["pct_cva"].apply(
        lambda s: s.abs().idxmax()
    )
    return t.loc[idx.to_numpy()].reset_index(drop=True)
