"""Run the Fed severely adverse scenario as instantaneous shocks (approach 1).

Every scenario quarter is applied to today's market as an instantaneous shock, with the
trades at their booked terms. The book is then revalued and its exposure and CVA
recomputed on the same time grid and random numbers as the base run, so each change has a
paired standard error. The worst quarter is the one with the largest total CVA, counting
each netting set on its actual terms (A under its CSA, B without one). At that quarter
the change is split two ways: each factor alone (which leaves an interaction remainder,
large here because CVA is roughly spread times exposure), and cumulatively in the order
rates, FX, equity, credit (which adds up exactly; credit last means the spread change
acts on the stressed exposure).

The shocked market is the new starting point, with collateral settled against the
shocked value: the jump itself does not fall inside a margin period of risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from ccr import assumptions as A
from ccr import pipeline as P
from ccr.curves.bootstrap import BootstrapResult
from ccr.models.scenario import Scenarios
from ccr.products.base import Market
from ccr.products.portfolio import Portfolio, trade_values
from ccr.stress import scenario as SC

ACTUAL_BASIS = {True: "collateralized", False: "uncollateralized"}


@dataclass
class StressRun:
    scenario: pd.DataFrame  # one row per quarter: scenario values and the mapped shocks
    quarters: pd.DataFrame  # study-table rows, one scenario per quarter
    factors: pd.DataFrame  # study-table rows at the worst quarter, one factor at a time
    summary: pd.DataFrame  # base vs worst quarter per netting set and basis
    profiles: pd.DataFrame  # EE and PFE 97.5% by time, base and worst quarter
    worst_quarter: str
    spreads: dict[str, tuple[float, float]]  # netting set -> (base, stressed) spread


def scenario_table(path: pd.DataFrame, shocks: list[SC.Shock], jumpoff: dict) -> pd.DataFrame:
    rows = [{"quarter": "jump-off", **jumpoff}]
    for (q, r), s in zip(path.iterrows(), shocks, strict=True):
        rows.append(
            {
                "quarter": str(q),
                **r.to_dict(),
                "d_t3m_bp": 1e4 * s.rate_change[0],
                "d_t5y_bp": 1e4 * s.rate_change[1],
                "d_t10y_bp": 1e4 * s.rate_change[2],
                "bbb_spread_pct": 100 * s.bbb_spread,
                "d_bbb_spread_bp": 1e4 * s.bbb_spread_change,
                "equity_return": s.equity_return,
                "fx_return": s.fx_return,
            }
        )
    return pd.DataFrame(rows)


def profile_table(ev: A.Evaluation, scenario: str) -> pd.DataFrame:
    """EE and PFE 97.5% by exposure time for every netting set and basis."""
    frames = []
    for (name, basis), prof in (ev.profiles or {}).items():
        frames.append(
            pd.DataFrame(
                {
                    "scenario": scenario,
                    "netting_set": name,
                    "basis": basis,
                    "t": prof.times,
                    "ee": prof.ee,
                    "pfe_97_5": prof.pfe[0.975],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def total_cva(ev: A.Evaluation, has_csa: dict[str, bool]) -> float:
    """CVA summed over netting sets, each on its actual terms."""
    return sum(ev.metrics[name, ACTUAL_BASIS[c]]["cva"] for name, c in has_csa.items())


def run_stress(
    cfg: dict[str, Any],
    curve_res: BootstrapResult,
    sc: Scenarios,
    products: tuple[Portfolio, pd.DataFrame | None, dict],
    par_yields: dict[str, float],
    path: pd.DataFrame,
    jumpoff: dict[str, float],
) -> StressRun:
    """``par_yields``: CMT yields of the valuation date (decimals); ``path`` and
    ``jumpoff``: the mapped scenario variables (see ``ccr.data.fed``)."""
    pf, _, values = products
    vd = curve_res.valuation_date
    interp = cfg["curve"]["interpolation"]
    csas = P.load_csa_map(cfg)
    ns_csa = {name: P.netting_set_csa(csas, ns.csa) for name, ns in pf.netting_sets.items()}
    has_csa = {name: c is not None for name, c in ns_csa.items()}
    _, ex = P.simulation_grid(cfg, pf, csas)
    credit = P.credit_curves(cfg, pf, vd)
    bbb_today = P.load_market_params(cfg, vd).value("spread_bbb")
    market = Market.from_scenarios(sc)
    shocks = SC.shocks(path, jumpoff)

    def evaluate(shock: SC.Shock, factors: tuple[str, ...]) -> A.Evaluation:
        cr = SC.stressed_credit(credit, bbb_today, shock, factors)
        if set(factors) <= {"credit"}:  # same paths and trade values as the base run
            return A.evaluate(pf, values, sc, ex, ns_csa, cr, "base")
        m = SC.stressed_market(market, vd, par_yields, shock, factors, interp)
        sc_s = A.simulate_market(cfg, m, sc.times)
        return A.evaluate(pf, trade_values(pf, sc_s), sc_s, ex, ns_csa, cr, "base")

    base = A.evaluate(pf, values, sc, ex, ns_csa, credit, "base")
    scen = [A.Scenario("base", "base", "base", "Base", base, "base")]
    for s in shocks:
        scen.append(
            A.Scenario(
                s.quarter,
                "quarter",
                "stress",
                f"{s.quarter}, all factors",
                evaluate(s, SC.FACTORS),
                "base",
            )
        )
    quarters = A.study_table(scen)
    by_q = {x.id: total_cva(x.evaluation, has_csa) for x in scen[1:]}
    worst = max(by_q, key=lambda q: by_q[q])
    shock = next(s for s in shocks if s.quarter == worst)

    worst_ev = next(x.evaluation for x in scen if x.id == worst)
    fac = [scen[0]]
    runs: dict[tuple[str, ...], A.Evaluation] = {SC.FACTORS: worst_ev}
    # each factor alone, then cumulatively in the order rates, FX, equity, credit
    for f in SC.FACTORS:
        runs[(f,)] = evaluate(shock, (f,))
        fac.append(A.Scenario(f, "alone", "stress", f"{worst}, {f} only", runs[(f,)], "base"))
    for n in range(2, len(SC.FACTORS) + 1):
        fs = SC.FACTORS[:n]
        if fs not in runs:
            runs[fs] = evaluate(shock, fs)
        sid = "+".join(fs) if n < len(SC.FACTORS) else "all"
        fac.append(
            A.Scenario(sid, "cumulative", "stress", f"{worst}, {' + '.join(fs)}", runs[fs], "base")
        )
    factors = A.study_table(fac)

    quarters.insert(
        1, "total_cva", quarters["scenario"].map({"base": total_cva(base, has_csa), **by_q})
    )
    summary = quarters[quarters["scenario"].isin(["base", worst])].copy()
    stressed = SC.stressed_credit(credit, bbb_today, shock)
    spreads = {n: (credit[n].spread, stressed[n].spread) for n in credit}
    profiles = pd.concat(
        [profile_table(base, "base"), profile_table(worst_ev, worst)], ignore_index=True
    )
    return StressRun(
        scenario=scenario_table(path, shocks, jumpoff),
        quarters=quarters,
        factors=factors,
        summary=summary.reset_index(drop=True),
        profiles=profiles,
        worst_quarter=worst,
        spreads=spreads,
    )
