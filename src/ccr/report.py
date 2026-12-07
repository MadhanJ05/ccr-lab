"""RESULTS.md and the generated README blocks, built from the tables of the last run.

Every number here is read from ``reports/tables/`` (written by the same ``run``) and from
``reports/junit.xml`` (written by ``make test``), so the published numbers cannot drift
from the code. RESULTS.md is rewritten whole; README.md only between the markers

    <!-- results:start --> ... <!-- results:end -->
    <!-- validation:start --> ... <!-- validation:end -->
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ccr.config import resolve_path
from ccr.models.params import MarketParams


def _usd(x: float) -> str:
    return f"{x:,.0f}"


def _signed(x: float) -> str:
    """Signed whole dollars, with values under 50 cents shown as 0 (no '-0')."""
    return "0" if abs(x) < 0.5 else f"{x:+,.0f}"


def _se(x: float) -> str:
    """A standard error: one decimal below 10, whole dollars above."""
    return f"{x:.1f}" if x < 10 else _usd(x)


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def test_summary(path: Path) -> dict[str, int] | None:
    """Counts from a pytest JUnit XML file, or None if it does not exist."""
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        return None
    n = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    n["passed"] = n["tests"] - n["failures"] - n["errors"] - n["skipped"]
    return n


def collect(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read every table the report needs."""
    t = resolve_path(cfg, "reports") / "tables"

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(t / f"{name}.csv")

    mp = MarketParams.from_yaml(resolve_path(cfg, "market_params"))
    return {
        "mp": mp,
        "repricing": read("curve_repricing"),
        "mart": read("martingale_test"),
        "lognormal": read("fx_equity_martingale"),
        "pooled": read("fx_equity_martingale_pooled"),
        "products": read("products"),
        "dv01": read("portfolio_dv01"),
        "exposure": read("exposure_summary"),
        "profiles": read("exposure_profiles"),
        "decomp": read("collateral_decomposition"),
        "convergence": read("exposure_convergence"),
        "cva": read("cva"),
        "timings": read("run_timings") if (t / "run_timings.csv").exists() else None,
        "attribution": read("attribution_trades")
        if (t / "attribution_trades.csv").exists()
        else None,
        "incremental": read("incremental_cva") if (t / "incremental_cva.csv").exists() else None,
        "study": read("assumption_study") if (t / "assumption_study.csv").exists() else None,
        "sft": read("sft_summary") if (t / "sft_summary.csv").exists() else None,
        "sft_sweeps": read("sft_sweeps") if (t / "sft_sweeps.csv").exists() else None,
        "saccr": read("saccr_summary") if (t / "saccr_summary.csv").exists() else None,
        "saccr_trades": read("saccr_trades") if (t / "saccr_trades.csv").exists() else None,
        "saccr_variants": read("saccr_variants") if (t / "saccr_variants.csv").exists() else None,
        "saccr_classes": read("saccr_classes") if (t / "saccr_classes.csv").exists() else None,
        **{
            k: read(k) if (t / f"{k}.csv").exists() else None
            for k in (
                "stress_summary",
                "stress_quarters",
                "stress_factors",
                "stress_scenario",
                "stress_spreads",
                "backtest_pfe_summary",
                "backtest_pfe_overlap",
                "backtest_pfe_windows",
                "backtest_var_summary",
                "monitoring",
                "ml_accuracy",
                "ml_timings",
            )
        },
        "tests": test_summary(resolve_path(cfg, "reports") / "junit.xml"),
    }


def _row(df: pd.DataFrame, **match: str) -> pd.Series:
    sel = df
    for k, v in match.items():
        sel = sel[sel[k] == v]
    if len(sel) != 1:
        raise ValueError(f"expected one row for {match}, found {len(sel)}")
    return sel.iloc[0]


def results_table(d: dict[str, Any]) -> str:
    """Per-counterparty exposure and CVA table (markdown)."""
    ex, cva = d["exposure"], d["cva"]
    lines = [
        "| | A uncollateralized | A collateralized (VM CSA) | B (no CSA) |",
        "|---|---|---|---|",
    ]
    keys = [("A", "uncollateralized"), ("A", "collateralized"), ("B", "uncollateralized")]
    e = [_row(ex, netting_set=n, basis=b) for n, b in keys]
    c = [_row(cva, netting_set=n, basis=b) for n, b in keys]

    def line(label: str, vals: list[str]) -> None:
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    line("EPE (USD)", [_usd(r["epe"]) for r in e])
    line("EEPE (USD)", [_usd(r["eepe"]) for r in e])
    line(
        "Peak PFE 97.5% (USD, at)",
        [f"{_usd(r['peak_pfe_97_5'])} ({r['t_peak_pfe_97_5']:.2f}Y)" for r in e],
    )
    line(
        "Reduction from collateral: EPE / EEPE / peak PFE",
        [
            "",
            f"{_pct(e[1]['collateral_reduction_epe'])} / {_pct(e[1]['collateral_reduction_eepe'])}"
            f" / {_pct(e[1]['collateral_reduction_peak_pfe'])}",
            "",
        ],
    )
    line("Reduction from collateral: CVA", ["", _pct(1 - c[1]["cva"] / c[0]["cva"]), ""])
    line(
        "Netting benefit (EPE)",
        [_pct(e[0]["netting_benefit"]), "", _pct(e[2]["netting_benefit"])],
    )
    line(
        "Credit spread proxy",
        [f"{c[0]['spread_bp']:.0f} bp (BBB)", "", f"{c[2]['spread_bp']:.0f} bp (A)"],
    )
    line("CVA (USD, SE)", [f"{_usd(r['cva'])} ({_usd(r['cva_se'])})" for r in c])
    line("CVA (bp of gross notional)", [f"{r['cva_bp_of_notional']:.2f}" for r in c])
    line("CS01 (USD per bp of spread)", [_usd(r["cs01"]) for r in c])
    line(
        "CVA change, curve -25 bp / +25 bp",
        [f"{r['dcva_curve_down_25bp']:+,.0f} / {r['dcva_curve_up_25bp']:+,.0f}" for r in c],
    )
    return "\n".join(lines)


def spread_lines(d: dict[str, Any]) -> str:
    mp = d["mp"]
    out = []
    for name, label in [("spread_bbb", "Counterparty A (BBB)"), ("spread_a", "Counterparty B (A)")]:
        p = mp.params[name]
        out.append(
            f"- {label}: {100 * p.value:.2f}%, {p.source.replace(', FRED', '')}, via FRED, {p.asof}"
        )
    return "\n".join(out)


def trade_label(r: pd.Series) -> str:
    """Short description of a trade from its terms, e.g. '5Y payer swap $100mm'."""
    m = float(r["maturity"])
    tenor = f"{round(12 * m)}M" if m < 1 - 1e-6 else f"{round(m)}Y"
    size = f"${float(r['notional_usd']) / 1e6:,.0f}mm"
    kind = str(r["type"])
    if kind == "irs":
        return f"{tenor} {r['side']} swap {size}"
    if kind == "fx_forward":
        return f"{tenor} FX forward, {str(r['side']).replace('_eur', ' EUR')} {size}"
    return f"{tenor} SPY {kind.replace('equity_', '')} {size}"


def attribution_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 8: Euler attribution table and incremental CVA of proposed trades."""
    att, inc = d.get("attribution"), d.get("incremental")
    if att is None or inc is None:
        return None
    labels = {r["trade_id"]: trade_label(r) for _, r in d["products"].iterrows()}
    head = []
    rows = [
        "| Netting set | Trade | EPE share | EEPE share | CVA contribution (USD) | CVA share |"
        " Marginal CVA (USD) | Standalone CVA (USD) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (name, basis), g in att.groupby(["netting_set", "basis"], sort=False):
        top_cva = g.loc[g["cva_contribution"].idxmax()]
        top_epe = g.loc[g["epe_contribution"].idxmax()]
        head.append(
            f"- {name} {basis} (CVA {_usd(top_cva['netting_set_cva'])}): largest CVA share "
            f"{top_cva['trade_id']} ({labels[top_cva['trade_id']]}) "
            f"{_pct(top_cva['cva_share'])}; largest EPE share {top_epe['trade_id']} "
            f"({labels[top_epe['trade_id']]}) {_pct(top_epe['epe_share'])}"
        )
        for _, r in g.iterrows():
            rows.append(
                f"| {name} {basis} | {r['trade_id']} {labels[r['trade_id']]} | "
                f"{_pct(r['epe_share'])} | {_pct(r['eepe_share'])} | "
                f"{r['cva_contribution']:+,.0f} | {_pct(r['cva_share'])} | "
                f"{r['cva_marginal']:+,.0f} | {_usd(r['standalone_cva'])} |"
            )
    inc_rows = [
        "| Proposed trade | Netting set | Purpose | CVA before | CVA after | Incremental CVA (SE) "
        "| Change | First-dollar CVA |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in inc.iterrows():
        inc_rows.append(
            f"| {r['trade_id']} {trade_label(r)} | {r['netting_set']} {r['basis']} | "
            f"{r['purpose']} | {_usd(r['cva_before'])} | {_usd(r['cva_after'])} | "
            f"{r['incremental_cva']:+,.0f} ({_usd(r['incremental_cva_se'])}) | "
            f"{100 * r['incremental_cva_pct']:+.1f}% | {r['marginal_cva']:+,.0f} |"
        )
    return (
        "### Exposure attribution (Euler allocation)\n\n"
        + "\n".join(head)
        + "\n\nShares are of the netting set total and add up to 100%; a negative share "
        "lowers the total. EPE and EEPE cover the first year, CVA the whole life. Marginal "
        "CVA is the derivative in the trade's size: equal to the contribution without a CSA, "
        "different under the CSA because the $250k MTA band does not scale with the trades "
        "(see docs/notes/attribution.md).\n\n"
        + "\n".join(rows)
        + "\n\n### Incremental CVA of proposed trades\n\n"
        "Each proposed trade is priced on the base paths and added to its netting set. "
        "First-dollar CVA is the derivative at zero size (the trade's Euler contribution if "
        "it were added in a small amount).\n\n" + "\n".join(inc_rows)
    )


def assumptions_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 9: assumption study table and the most material assumption."""
    from ccr.assumptions import most_material

    st = d.get("study")
    if st is None:
        return None
    lines = [
        "| Scenario | Netting set | PV (USD) | EEPE (USD) | Peak PFE 97.5% (USD) | CVA (USD) "
        "| CVA change (SE) |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in st.iterrows():
        change = (
            "reference"
            if r["scenario"] == r["reference"]
            else f"{100 * r['pct_cva']:+.1f}% ({_signed(r['d_cva'])}, SE {_se(r['d_cva_se'])})"
        )
        lines.append(
            f"| {r['label']} | {r['netting_set']} {r['basis']} | {_signed(r['pv'])} | "
            f"{_usd(r['eepe'])} | {_usd(r['peak_pfe_97_5'])} | {_usd(r['cva'])} | {change} |"
        )
    top = most_material(st)
    bullets = [
        f"- {r['netting_set']} {r['basis']}: {r['label']}, CVA {100 * r['pct_cva']:+.1f}% "
        f"({_signed(r['d_cva'])} USD, SE {_se(r['d_cva_se'])})"
        for _, r in top.iterrows()
    ]
    return (
        "### Discounting and valuation assumptions\n\n"
        "Most material modelling assumption for CVA, per netting set (regime and contrast "
        "rows excluded):\n\n" + "\n".join(bullets) + "\n\n"
        "One change at a time; model parameters, spots, spreads, seed and path count stay at "
        "base. Changes are against the base run, except the MPoR rows, which share one "
        "simulation on an extended grid and are compared with its 10-day row. Curve, "
        "interpolation and LGD rows use the base random numbers, so their changes carry "
        "little noise. Discussion of every row: "
        "[docs/notes/assumptions.md](docs/notes/assumptions.md).\n\n" + "\n".join(lines)
    )


SWEEP_LABELS = {
    "mpor_business_days": ("MPoR (business days)", lambda v: f"{v:g}"),
    "haircut": ("Repo haircut", lambda v: f"{100 * v:g}%"),
    "margin": ("Cash collateral per USD lent", lambda v: f"{100 * v:g}%"),
    "collateral_maturity": ("Treasury collateral maturity", lambda v: f"{v:g}Y"),
    "equity_vol": ("SPY volatility", lambda v: f"{100 * v:.1f}%"),
    "rates_equity_corr": ("Input rho(rates, SPY)", lambda v: f"{v:+.2f}"),
}


def sft_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 10: SFT exposure, the Basel E* benchmark and the sweeps."""
    sm, sw = d.get("sft"), d.get("sft_sweeps")
    if sm is None or sw is None:
        return None
    lines = [
        "| SFT | Terms | EPE (SE) | EEPE | Peak PFE 97.5% | Peak PFE 99% | Basel E* | 1.4 x EEPE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in sm.iterrows():
        lines.append(
            f"| {r['netting_set']} | {r['description']} | {_usd(r['epe'])} ({_se(r['epe_se'])}) "
            f"| {_usd(r['eepe'])} | {_usd(r['peak_pfe_97_5'])} | {_usd(r['peak_pfe_99'])} "
            f"| {_usd(r['e_star'])} | {_usd(r['ead_1_4_eepe'])} |"
        )
    sweep_lines = ["| Input | SFT | Values | EPE (USD) |", "|---|---|---|---|"]
    for (name, tid), g in sw.groupby(["sweep", "netting_set"], sort=False):
        label, fmt = SWEEP_LABELS[name]
        g = g.sort_values("value")
        vals = " / ".join(
            f"**{fmt(v)}**" if b else fmt(v) for v, b in zip(g["value"], g["is_base"], strict=True)
        )
        epes = " / ".join(
            f"**{_usd(e)}**" if b else _usd(e) for e, b in zip(g["epe"], g["is_base"], strict=True)
        )
        sweep_lines.append(f"| {label} | {tid} | {vals} | {epes} |")
    corr = sw[sw["sweep"] == "rates_equity_corr"].sort_values("rho_lent_collateral")
    net = sm[sm["netting_set"].str.contains("+", regex=False)]
    bullets = []
    if len(net):
        r = net.iloc[0]
        parts = r["netting_set"].split("+")
        alone = sm[sm["netting_set"].isin(parts)]
        bullets.append(
            f"- Netting {r['netting_set']}: EPE {_usd(r['epe'])} against "
            f"{_usd(alone['epe'].sum())} standalone, a {_pct(r['netting_benefit'])} netting "
            f"benefit. Basel E* (CRE22.65) {_usd(r['e_star'])} against "
            f"{_usd(alone['e_star'].sum())} standalone "
            f"({_pct(1 - r['e_star'] / alone['e_star'].sum())} lower)."
        )
    if len(corr):
        lo, hi = corr.iloc[0], corr.iloc[-1]
        bullets.append(
            f"- S3 EPE falls from {_usd(lo['epe'])} to {_usd(hi['epe'])} as the simulated "
            f"correlation of SPY and 10Y note returns over the MPoR goes from "
            f"{lo['rho_lent_collateral']:+.2f} to {hi['rho_lent_collateral']:+.2f}."
        )
    single = sm[~sm["netting_set"].str.contains("+", regex=False)]
    ratio = ", ".join(
        f"{r['netting_set']} {r['e_star'] / r['peak_pfe_99']:.1f}x"
        for _, r in single.iterrows()
        if r["peak_pfe_99"] > 0
    )
    bullets.append(f"- Basel E* over the model's peak 99% PFE: {ratio}.")
    return (
        "### Securities financing\n\n"
        "Each SFT is its own netting set; S1+S2 is the contrast with both under one master "
        "agreement. Daily remargining to the stated collateral level, then a 5-business-day "
        "classical MPoR. One-year horizon, weekly dates. Basel E* is the comprehensive approach "
        "with supervisory haircuts scaled to the 5-day repo-style holding period. USD. "
        "Discussion: [docs/notes/sft.md](docs/notes/sft.md).\n\n"
        + "\n".join(lines)
        + "\n\n"
        + "\n".join(bullets)
        + "\n\nSensitivities, one input at a time (base in bold). Trade-term rows reuse the "
        "base paths; volatility and correlation rows re-simulate with the same seed.\n\n"
        + "\n".join(sweep_lines)
    )


def saccr_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 11: SA-CCR EAD against 1.4 x EEPE, variants and trade ratios."""
    sm, tr, va = d.get("saccr"), d.get("saccr_trades"), d.get("saccr_variants")
    cl = d.get("saccr_classes")
    if sm is None or tr is None or va is None or cl is None:
        return None
    lines = [
        "| Netting set | Basis | V | C | RC | AddOn IR | AddOn FX | AddOn EQ | Multiplier "
        "| SA-CCR EAD | 1.4 x EEPE | Ratio |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in sm.iterrows():
        lines.append(
            f"| {r['netting_set']} | {r['basis']} | {_usd(r['v'])} | {_usd(r['c'])} "
            f"| {_usd(r['rc'])} | {_usd(r['addon_ir'])} | {_usd(r['addon_fx'])} "
            f"| {_usd(r['addon_eq'])} | {r['multiplier']:.3f} | {_usd(r['ead'])} "
            f"| {_usd(r['ead_imm'])} | {r['ratio']:.2f}x |"
        )
    var_lines = [
        "| Variant | Netting set | Basis | SA-CCR EAD | Change | Ratio |",
        "|---|---|---|---|---|---|",
    ]
    for (ns, basis), g in va.groupby(["netting_set", "basis"], sort=False):
        base = float(g.loc[g["variant"] == "base", "ead"].iloc[0])
        for _, r in g.iterrows():
            if r["variant"] == "base":
                continue
            var_lines.append(
                f"| {r['variant']} | {ns} | {basis} | {_usd(r['ead'])} "
                f"| {100 * (r['ead'] / base - 1):+.1f}% | {r['ratio']:.2f}x |"
            )
    trade_lines = [
        "| Trade | Class | Hedging set | Bucket | Delta | MF | Effective notional "
        "| SA-CCR EAD alone | 1.4 x EEPE alone | Ratio |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in tr.iterrows():
        bucket = "" if pd.isna(r["bucket"]) else str(int(r["bucket"]))
        trade_lines.append(
            f"| {r['trade_id']} | {r['asset_class']} | {r['hedging_set']} | {bucket} "
            f"| {r['delta']:+.3f} | {r['mf']:.3f} | {_usd(r['effective_notional'])} "
            f"| {_usd(r['standalone_ead'])} | {_usd(r['standalone_ead_imm'])} "
            f"| {r['standalone_ratio']:.2f}x |"
        )
    class_lines = [
        "| Netting set | Asset class | Trades | SA-CCR alone | SA-CCR netted | Reduction "
        "| 1.4 x EEPE alone | 1.4 x EEPE netted | Reduction |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in cl.iterrows():
        what = "all (EAD)" if r["asset_class"] == "all" else f"{r['asset_class']} (add-on)"
        class_lines.append(
            f"| {r['netting_set']} | {what} | {r['trades']} | {_usd(r['saccr_alone'])} "
            f"| {_usd(r['saccr_netted'])} | {_pct(r['saccr_reduction'])} "
            f"| {_usd(r['imm_alone'])} | {_usd(r['imm_netted'])} "
            f"| {_pct(r['imm_reduction'])} |"
        )
    bullets = []
    for ns, g in tr.groupby("netting_set", sort=False):
        un = _row(sm, netting_set=ns, basis="uncollateralized")
        bullets.append(
            f"- Netting set {ns}, uncollateralized: trade ratios run "
            f"{g['standalone_ratio'].min():.2f}x to {g['standalone_ratio'].max():.2f}x; the "
            f"netting set ratio is {un['ratio']:.2f}x."
        )
    return (
        "### SA-CCR benchmark\n\n"
        "SA-CCR EAD (Basel CRE52, alpha 1.4) for each netting set against the internal-model "
        "form 1.4 x EEPE from the simulation. V is the netting set value today and C the "
        "variation margin held under the classical CSA model. A collateralized is margined "
        "(MPoR 10 business days, the CRE52.50 floor); the other rows are unmargined. USD. "
        "Discussion: [docs/notes/saccr.md](docs/notes/saccr.md).\n\n"
        + "\n".join(lines)
        + "\n\n"
        + "\n".join(bullets)
        + "\n\nVariants, one change at a time (change against the base SA-CCR EAD of the "
        "same row):\n\n"
        + "\n".join(var_lines)
        + "\n\nTrade inputs (unmargined) and each trade as its own netting set:\n\n"
        + "\n".join(trade_lines)
        + "\n\nNetting within and across asset classes, unmargined. SA-CCR nets within a "
        "class through the hedging set formulas and adds the classes (CRE52.25); the "
        "simulation nets everything with the estimated correlations:\n\n" + "\n".join(class_lines)
    )


def stress_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 12: Fed severely adverse scenario as instantaneous shocks."""
    keys = ["stress_summary", "stress_quarters", "stress_factors", "stress_scenario"]
    if any(d.get(k) is None for k in keys) or d.get("stress_spreads") is None:
        return None
    sm, qt, fa, sc = (d[k] for k in keys)
    sp = d["stress_spreads"]
    worst = str(sm.loc[sm["scenario"] != "base", "scenario"].iloc[0])
    w = sc[sc["quarter"] == worst].iloc[0]
    jump = sc[sc["quarter"] == "jump-off"].iloc[0]
    shock = (
        f"In {worst.replace('Q', ' Q')} the scenario has the 3M Treasury "
        f"{w['d_t3m_bp']:+.0f} bp, 5Y {w['d_t5y_bp']:+.0f} bp, 10Y {w['d_t10y_bp']:+.0f} bp, "
        f"BBB spread {w['bbb_spread_pct']:.1f}% ({w['d_bbb_spread_bp']:+.0f} bp from "
        f"{jump['bbb'] - jump['t10y']:.1f}%), equity {_pct(w['equity_return'])} and EUR/USD "
        f"{_pct(w['fx_return'])} against its jump-off quarter."
    )
    spreads = ", ".join(
        f"{r['netting_set']} {1e4 * r['spread_base']:.0f} bp to {1e4 * r['spread_stressed']:.0f} bp"
        for _, r in sp.iterrows()
    )
    lines = [
        "| Netting set | Basis | PV base | PV stressed | EEPE base | EEPE stressed "
        "| Peak PFE 97.5% base | stressed | change | CVA base | CVA stressed (SE of change) "
        "| change |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    base = sm[sm["scenario"] == "base"].set_index(["netting_set", "basis"])
    st = sm[sm["scenario"] == worst].set_index(["netting_set", "basis"])
    for key, r in st.iterrows():
        b = base.loc[key]
        lines.append(
            f"| {key[0]} | {key[1]} | {_usd(b['pv'])} | {_usd(r['pv'])} | {_usd(b['eepe'])} "
            f"| {_usd(r['eepe'])} | {_usd(b['peak_pfe_97_5'])} | {_usd(r['peak_pfe_97_5'])} "
            f"| {100 * r['pct_peak_pfe_97_5']:+.1f}% | {_usd(b['cva'])} | {_usd(r['cva'])} "
            f"({_se(r['d_cva_se'])}) | {100 * r['pct_cva']:+.1f}% |"
        )
    steps = [("rates", "Rates"), ("rates+fx", "+ FX"), ("rates+fx+equity", "+ Equity"),
             ("all", "+ Credit spread")]  # fmt: skip
    fac_lines = [
        "| Netting set | Basis | Rates | + FX | + Equity | + Credit spread | Total "
        "| Credit alone | Interaction (alone) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    f = fa[fa["scenario"] != "base"].set_index(["scenario", "netting_set", "basis"])["d_cva"]
    for key in st.index:
        levels = [0.0] + [float(f[(s, *key)]) for s, _ in steps]
        inc = [levels[i + 1] - levels[i] for i in range(len(steps))]
        alone = sum(float(f[(s, *key)]) for s in ("rates", "fx", "equity", "credit"))
        fac_lines.append(
            f"| {key[0]} | {key[1]} | "
            + " | ".join(_signed(x) for x in inc)
            + f" | {_signed(levels[-1])} | {_signed(float(f[('credit', *key)]))} "
            f"| {_signed(levels[-1] - alone)} |"
        )
    tot = qt.drop_duplicates("scenario")[["scenario", "total_cva"]]
    base_tot = float(tot.loc[tot["scenario"] == "base", "total_cva"].iloc[0])
    q_lines = ["| Quarter | Total CVA | Change |", "|---|---|---|"]
    for _, r in tot[tot["scenario"] != "base"].iterrows():
        b = "**" if r["scenario"] == worst else ""
        q = r["scenario"].replace("Q", " Q")
        chg = f"{100 * (r['total_cva'] / base_tot - 1):+.0f}%"
        q_lines.append(f"| {b}{q}{b} | {b}{_usd(r['total_cva'])}{b} | {chg} |")
    return (
        "### Stress test: Fed supervisory severely adverse scenario\n\n"
        "Each quarter of the Fed's severely adverse scenario is applied to the valuation-date "
        "market as an instantaneous shock, measured from the scenario's jump-off quarter: "
        "Treasury yield changes to the curve, the BBB spread change to the hazard rates, the "
        "equity index to SPY, the euro rate to EUR/USD. Trades keep their booked terms; vols "
        "and correlations stay at their calibrated values; same paths as base. The worst "
        "quarter has the largest total CVA (A under its CSA plus B). USD. Discussion: "
        "[docs/notes/stress.md](docs/notes/stress.md).\n\n"
        f"Worst quarter: **{worst.replace('Q', ' Q')}**. {shock} Credit spreads: {spreads}.\n\n"
        + "\n".join(lines)
        + f"\n\nTotal CVA (A collateralized + B): {_usd(base_tot)} base. By quarter:\n\n"
        + "\n".join(q_lines)
        + f"\n\nCVA change at {worst.replace('Q', ' Q')}, adding one factor at a time in the "
        "order rates, FX, equity, credit (the steps add up to the total). The last two "
        "columns apply each factor alone: the credit change alone, and what the four "
        "single-factor changes leave unexplained, which is large because CVA is roughly "
        "spread times exposure.\n\n" + "\n".join(fac_lines)
    )


WHAT_IT_TESTS = {
    "A": "netting set A",
    "B": "netting set B",
}


def _p(x: float) -> str:
    return f"{x:.3f}" if x >= 0.001 else f"{x:.0e}"


def backtest_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 13: PFE and VaR backtests."""
    keys = ["backtest_pfe_summary", "backtest_pfe_overlap", "backtest_pfe_windows",
            "backtest_var_summary"]  # fmt: skip
    if any(d.get(k) is None for k in keys):
        return None
    sm, ov, win, vs = (d[k] for k in keys)
    trades = d["products"].set_index("trade_id") if d.get("products") is not None else None
    mo = sm[sm["frequency"] == "monthly"]

    def label(name: str) -> str:
        if name in WHAT_IT_TESTS:
            return WHAT_IT_TESTS[name]
        if trades is not None and name in trades.index:
            return trade_label(trades.loc[name].rename(name))
        return name

    lines = [
        "| Portfolio | Above 97.5% | Kupiec p | Christoffersen p | Zone | Below 2.5% "
        "| Kupiec p | Zone | Spread, realized / model |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in mo.itertuples():
        lines.append(
            f"| {r.portfolio}: {label(r.portfolio)} | {r.x_hi} | {_p(r.kupiec_p_hi)} "
            f"| {_p(r.christoffersen_p_hi)} | {r.zone_hi} | {r.x_lo} | {_p(r.kupiec_p_lo)} "
            f"| {r.zone_lo} | {r.z_std:.2f} |"
        )
    r0 = mo.iloc[0]
    w = win[win["portfolio"] == win["portfolio"].iloc[0]].copy()
    w["start"] = pd.to_datetime(w["start"])
    bound = w[w["hw_a_at_bound"].astype(bool)]
    free = w[~w["hw_a_at_bound"].astype(bool)]
    hw = ""
    if len(bound) and len(free):
        dev = max(
            (free["model_hist_vol_long"] - 1).abs().max(),
            (free["model_hist_vol_short"] - 1).abs().max(),
        )
        hw = (
            f"The fitted Hull-White mean reversion sits at its lower bound (a = 1e-4) in "
            f"{len(bound)} of {len(w)} windows, every start date from "
            f"{bound['start'].min():%B %Y} to {bound['start'].max():%B %Y}. In those windows "
            f"the model's 10Y zero-rate vol is on average "
            f"{_pct(bound['model_hist_vol_long'].mean(), 0)} of the historical one and its 2Y "
            f"vol {_pct(bound['model_hist_vol_short'].mean(), 0)}; in the other {len(free)} "
            f"windows both are within {_pct(dev, 0)} of the historical vol."
        )
    o = ov[(ov["tail"] == "hi") & (ov["frequency"] == "weekly")].set_index("portfolio")
    om = ov[(ov["tail"] == "hi") & (ov["frequency"] == "monthly")].set_index("portfolio")
    k = int(o["subsamples"].iloc[0]) if len(o) else 0
    o_lines = [
        f"| Portfolio | Monthly | Weekly, overlapping | Kupiec p (naive) | Christoffersen p "
        f"| Lag-1 autocorrelation | {k} weekly subsamples without overlap: exceedances "
        "| Kupiec p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in o.iterrows():
        m = om.loc[name]
        o_lines.append(
            f"| {name} | {int(m['x'])} of {int(m['n'])} | {int(r['x'])} of {int(r['n'])} "
            f"| {_p(r['kupiec_p_naive'])} | {_p(r['christoffersen_p'])} "
            f"| {r['lag1_autocorr']:.2f} | {int(r['sub_x_min'])} to {int(r['sub_x_max'])} of "
            f"about {int(r['sub_n_min'])} | {_p(r['sub_kupiec_p_min'])} to "
            f"{_p(r['sub_kupiec_p_max'])} |"
        )
    v = vs.iloc[0]
    var_lines = [
        "| Test days | Exceptions (expected) | Kupiec p | Christoffersen p | Zone "
        "| Mean VaR 99% | Mean ES 97.5% | Std of daily P&L | Worst daily loss |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| {int(v['n'])}, {str(v['first_day'])[:10]} to {str(v['last_day'])[:10]} "
        f"| {int(v['exceptions'])} ({v['expected']:.1f}) | {_p(v['kupiec_p'])} "
        f"| {_p(v['christoffersen_p'])} | {v['zone']} (amber from {int(v['amber_from'])}, red "
        f"from {int(v['red_from'])}) | {_usd(v['mean_var'])} | {_usd(v['mean_es'])} "
        f"| {_usd(v['realized_std'])} | {_usd(v['worst_loss'])} |",
    ]
    return (
        "### Backtesting\n\n"
        "**PFE backtest.** On every start date the model is recalibrated with data up to "
        "that date only, the portfolio of `config/portfolio.yaml` is struck at market, and "
        "the model's 1-month value distribution is compared with the value on the actual "
        "market one month later. An exceedance is a realized value above the 97.5% quantile "
        f"(the PFE); the lower 2.5% tail is counted too. {int(r0['n'])} monthly start dates "
        f"from {str(r0['first_start'])[:7]} (windows do not overlap), expected "
        f"{r0['expected']:.1f} per tail. Zones from the binomial traffic-light rule "
        "(Basel 1996). The last column is the standard deviation of the realized change "
        "measured in model standard deviations, over every window: above 1 the model's "
        "spread is too narrow, below 1 too wide. Discussion: "
        "[docs/notes/backtest.md](docs/notes/backtest.md).\n\n"
        + "\n".join(lines)
        + (f"\n\n{hw}" if hw else "")
        + "\n\n**Overlapping windows.** Weekly start dates with the same 1-month horizon "
        "give about four times as many windows, but neighbours share most of their market "
        "move: the exceedances cluster, Christoffersen rejects independence, and the naive "
        "Kupiec test (which assumes independence) overstates the information. Splitting the "
        f"weekly windows into {k} interleaved subsamples gives valid tests without overlap; "
        "their spread shows how much one sample of this size can vary.\n\n"
        + "\n".join(o_lines)
        + "\n\n**VaR backtest.** 1-day 99% VaR and 97.5% ES of the whole book (both netting "
        "sets, struck at market each day) by historical simulation with full revaluation: "
        "500 daily changes of zero rates, EUR/USD and SPY applied to the day's market. "
        "Realized P&L revalues the same trades on the next day's market.\n\n" + "\n".join(var_lines)
    )


def _mon_value(r: pd.Series) -> str:
    u, x = r["unit"], float(r["value"])
    if u == "fraction":
        return _pct(x, 2)
    if u == "bp":
        return f"{x:.1e}" if x < 0.01 else f"{x:.1f}"
    if u == "seconds":
        return f"{x:.0f} s"
    if u == "count":
        return f"{x:.0f}"
    if u == "flag":
        return "yes" if x else "no"
    return f"{x:.2f}"


def monitoring_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 13: the monitoring report."""
    m = d.get("monitoring")
    if m is None:
        return None
    lines = ["| Area | Metric | Value | Green | Amber | Status |", "|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        st = r["status"] if r["status"] == "green" else f"**{r['status']}**"
        lines.append(
            f"| {r['area']} | {r['description']} | {_mon_value(r)} | {r['green']} "
            f"| {r['amber']} | {st} |"
        )
    counts = m["status"].value_counts()
    summary = ", ".join(f"{int(counts.get(s, 0))} {s}" for s in ("green", "amber", "red"))
    return (
        f"### Monitoring report\n\nAs of {m['asof'].iloc[0]}: {summary}. Thresholds are in "
        "`config/base.yaml` (`monitoring`); the plan behind them is in MODEL_DOC.md section 7."
        "\n\n" + "\n".join(lines)
    )


ML_LABELS = {
    "poly": "Polynomial, one fit per date",
    "lgbm_node": "LightGBM, one model per date",
    "lgbm_global": "LightGBM, one model for all dates",
    "amc": "Regression on cash flows",
}
ML_SETS = {
    ("A", "uncollateralized"): "A uncollateralized",
    ("A", "collateralized"): "A under its CSA",
    ("B", "uncollateralized"): "B uncollateralized",
}


def _ml_label(method: str, n: int) -> str:
    return f"{ML_LABELS[method]}, {n:,} paths" if method == "amc" else ML_LABELS[method]


def _ml_runtime(tm: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Seconds per method for both netting sets, speedups and the break-even slowdown.

    Break-even slowdown: how many times slower the pricer would have to be before the
    surrogate, training included, costs less than full repricing. Full repricing costs
    k R; the surrogate costs its overhead plus k R n_label / n_paths for labelling its
    training paths (none for cash-flow labels). Equal at k = overhead / (R (1 - n_label /
    n_paths)).
    """
    reprice = float(tm.drop_duplicates("netting_set")["reprice_s"].sum())
    cols = ["train_sim_s", "train_labels_s", "fit_s", "predict_s"]
    g = tm.groupby(["method", "n_train", "labels"], sort=False)[cols].sum().reset_index()
    n_paths = int(tm["n_paths"].iloc[0])
    g["total_s"] = g[cols].sum(axis=1)
    cash = g["labels"] == "cash flows"
    overhead = g["train_sim_s"] + g["fit_s"] + g["predict_s"] + cash * g["train_labels_s"]
    n_label = np.where(cash, 0, g["n_train"])
    g["breakeven_slowdown"] = overhead / (reprice * (1.0 - n_label / n_paths))
    g["speedup_predict"] = reprice / g["predict_s"]
    g["speedup_total"] = reprice / g["total_s"]
    return g, reprice


def ml_headline(d: dict[str, Any]) -> str | None:
    """One line for the top of the ML section: best surrogate error and speed."""
    acc, tm = d.get("ml_accuracy"), d.get("ml_timings")
    if acc is None or tm is None:
        return None
    rt, reprice = _ml_runtime(tm)
    p = acc[acc["method"] == "poly"].set_index(["netting_set", "basis"])
    best = acc[acc["labels"] == "exact values"].groupby("method")["ee_error"].max().idxmin()
    b = acc[acc["method"] == best]
    r = rt[rt["method"] == "poly"].iloc[0]
    rb = rt[rt["method"] == best].iloc[0]
    worst_amc = acc[acc["method"] == "amc"].groupby("n_train")["ee_error"].max()
    a_unc = p.loc[("A", "uncollateralized"), "ee_error"]
    a_csa = p.loc[("A", "collateralized"), "ee_error"]
    b_unc = p.loc[("B", "uncollateralized"), "ee_error"]
    return (
        f"Polynomial surrogate: largest EE error {_pct(a_unc, 2)} of peak EE for A "
        f"uncollateralized, {_pct(a_csa, 2)} under the CSA, {_pct(b_unc, 2)} for B; "
        f"prediction {r['speedup_predict']:.1f}x faster than full repricing "
        f"({r['predict_s']:.2f} s against {reprice:.2f} s), {r['speedup_total']:.2f}x end to "
        f"end with its training. Most accurate: {ML_LABELS[best]}, at most "
        f"{_pct(b['ee_error'].max(), 2)} of peak EE, {1 / rb['speedup_predict']:.1f}x slower "
        "to predict than full repricing. Regression on cash flows (no pricer), largest EE "
        "error: "
        + ", ".join(f"{_pct(e, 1)} with {n:,} training paths" for n, e in worst_amc.items())
        + "."
    )


def ml_section(d: dict[str, Any]) -> str | None:
    """Phase 2, module 14: surrogate pricers against full repricing."""
    acc, tm = d.get("ml_accuracy"), d.get("ml_timings")
    if acc is None or tm is None:
        return None
    rows = [
        "| Exposure | Method | EE error | PFE 97.5% error | EEPE error | CVA error | Value RMSE |",
        "|---|---|---|---|---|---|---|",
    ]
    se = []
    for (ns, basis), label in ML_SETS.items():
        g = acc[(acc["netting_set"] == ns) & (acc["basis"] == basis)]
        if g.empty:
            continue
        se.append(f"{_pct(float(g['ee_se'].iloc[0]), 2)} ({label})")
        for r in g.itertuples():
            rows.append(
                f"| {label} | {_ml_label(r.method, int(r.n_train))} | {_pct(r.ee_error, 2)} "
                f"| {_pct(r.pfe_error, 2)} | {100 * r.eepe_error:+.2f}% "
                f"| {100 * r.cva_error:+.2f}% | {_pct(r.value_rmse, 1)} |"
            )
    rt, reprice = _ml_runtime(tm)
    n_paths, n_grid = int(tm["n_paths"].iloc[0]), int(tm["n_grid"].iloc[0])
    n_train = int(tm.loc[tm["method"] == "poly", "n_train"].iloc[0])
    t_rows = [
        "| Method | Training set (s) | Fit (s) | Predict (s) | Total (s) | Speedup, "
        "prediction | Speedup, end to end | Pays off if the pricer is slower by |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rt.itertuples():
        t_rows.append(
            f"| {_ml_label(r.method, int(r.n_train))} | {r.train_sim_s + r.train_labels_s:.2f} "
            f"| {r.fit_s:.2f} | {r.predict_s:.2f} | {r.total_s:.2f} | {r.speedup_predict:.2f}x "
            f"| {r.speedup_total:.2f}x | {r.breakeven_slowdown:.1f}x |"
        )
    pricer_us = 1e6 * reprice / (n_paths * n_grid)
    return (
        "### ML surrogate pricers\n\n"
        f"{ml_headline(d)}\n\n"
        "Each surrogate learns the netting-set value from the state at a date (Hull-White "
        "x, the current swap fixing, log EUR/USD, log SPY) on an independent training "
        f"simulation ({n_train:,} paths), then replaces the pricers on the base run's "
        f"{n_paths:,} paths and {n_grid} grid dates. Errors are against full repricing on "
        "the same paths, so Monte Carlo noise cancels: EE and PFE errors are the largest "
        "absolute difference over the dates as a share of the exact profile's peak; EEPE "
        "and CVA errors are relative; value RMSE is over every path and date, as a share of "
        "peak EE. For scale, the Monte Carlo standard error of EE itself is up to "
        + ", ".join(se)
        + " of peak EE. The regression on cash flows is the Longstaff-Schwartz (American "
        "Monte Carlo) baseline: it is fitted to discounted future cash flows and needs no "
        "pricer. Discussion: [docs/notes/ml.md](docs/notes/ml.md).\n\n"
        + "\n".join(rows)
        + f"\n\nRuntime for both netting sets, one run (full repricing {reprice:.2f} s, "
        f"{pricer_us:.2f} microseconds per netting-set value). The training set is the "
        "simulation plus its labels (full repricing of the training paths, or their cash "
        "flows). The last column is how many times slower the pricer would have to be "
        "before the surrogate, training included, costs less than full repricing. The "
        "pricers and the per-date LightGBM models run on one core, the global LightGBM "
        "model on four.\n\n" + "\n".join(t_rows)
    )


def validation_lines(d: dict[str, Any]) -> list[str]:
    mart, ln, po, pr = d["mart"], d["lognormal"], d["pooled"], d["products"]
    n = d["tests"]
    tests = (
        f"{n['tests']} tests: {n['passed']} passed, {n['skipped']} skipped, "
        f"{n['failures'] + n['errors']} failed (one more test, a live data download, runs only "
        "with `pytest -m network`)"
        if n
        else "test counts not available (run `make test`)"
    )
    return [
        f"- {tests}.",
        f"- Curve: the 11 Treasury inputs reprice to within "
        f"{d['repricing']['error_bp'].abs().max():.1e} bp.",
        f"- Hull-White martingale test: E[D(0,t) P(t,T)] = P(0,T) within "
        f"{mart['z'].abs().max():.2f} standard errors over {len(mart):,} (t, T) pairs.",
        f"- Discounted FX and SPY are martingales: max |z| {ln['fx_z'].abs().max():.2f} and "
        f"{ln['equity_z'].abs().max():.2f} over {len(ln)} dates; "
        f"{po['fx_z_pooled'].abs().max():.2f} and {po['equity_z_pooled'].abs().max():.2f} "
        "pooled over 20 more seeds (200,000 paths).",
        f"- Products: Monte Carlo time-0 value within {pr['z_t0'].abs().max():.2f} standard "
        "errors of the analytic value for every trade; par swap rates equal the CMT yields; "
        "put-call parity on every path; zero-volatility paths reproduce the time-0 value "
        "exactly.",
        "- Exposure: netting never increases EE; perfect collateral (H = MTA = MPoR = 0) "
        "gives zero exposure; EPE standard error falls as 1/sqrt(N).",
        "- CVA: zero without exposure, matches the constant-EE closed form, CS01 matches the "
        "analytic derivative.",
        *(
            [
                "- Attribution: trade contributions add up to EE, EPE, EEPE and CVA on every "
                "path; without an H + MTA band each contribution equals the derivative in the "
                "trade's size; the incremental CVA of a small trade equals its first-dollar "
                "CVA."
            ]
            if d.get("attribution") is not None
            else []
        ),
        *(
            [
                "- Assumption study: each row changes one input; LGD with the hazard held "
                "scales CVA exactly; a curve shift moves PV by its DV01; re-struck trades are "
                "at market; rows on the base paths have paired standard errors."
            ]
            if d.get("study") is not None
            else []
        ),
        *(
            [
                "- Securities financing: zero volatility with full collateral gives zero "
                "exposure (to 1e-12 of notional, coupons inside the MPoR included); SPY lent "
                "against cash matches a Black closed form; EPE rises with volatility, MPoR "
                "and collateral maturity and falls with collateral level and lent-collateral "
                "correlation; Basel E* checked by hand against CRE22.46 and CRE22.65."
            ]
            if d.get("sft") is not None
            else []
        ),
        *(
            [
                "- SA-CCR: reproduces the EAD of Basel worked example 1 (BCBS 279) and the "
                "interest rate add-on of example 5; each component (supervisory duration, "
                "maturity factors, option delta, bucket and hedging set aggregation, "
                "multiplier, margined replacement cost, the cap at the unmargined EAD) is "
                "checked by hand."
            ]
            if d.get("saccr") is not None
            else []
        ),
        *(
            [
                "- Stress: the scenario files parse to the published values and each fault "
                "type is caught; a quarter equal to the jump-off reproduces the base run "
                "exactly; a credit-only shock leaves exposure unchanged and raises CVA; a "
                "parallel curve shock moves every par yield by the shock and still reprices."
            ]
            if d.get("stress_summary") is not None
            else []
        ),
        *(
            [
                "- Backtests: Kupiec and Christoffersen statistics match the binomial "
                "likelihood ratios; the traffic light reproduces the Basel 1996 table; "
                "revaluation on a realized market equals the pathwise pricer on simulated "
                "states to 1e-12; point-in-time calibration ignores later data and reproduces "
                "the base calibration on the valuation date; with i.i.d. moves the historical "
                "VaR is exceeded at the expected rate."
            ]
            if d.get("backtest_pfe_summary") is not None
            else []
        ),
        *(
            [
                "- Monitoring: every metric is green on clean inputs, and each injected "
                "fault (Monte Carlo error, a red backtest, a vol or correlation shift, data "
                "errors, a stale feed) turns its own metric red and no other."
            ]
            if d.get("monitoring") is not None
            else []
        ),
        *(
            [
                "- ML surrogates: a cubic is recovered exactly out of sample; x and the "
                "current fixing reproduce a swap's value to 5e-8 of notional; discounted "
                "future cash flows are unbiased labels of the value on every date; one "
                "LightGBM bin per date puts value steps on the right date; LightGBM fits "
                "are deterministic; exact predictions give zero error."
            ]
            if d.get("ml_accuracy") is not None
            else []
        ),
    ]


def write_results(cfg: dict[str, Any], d: dict[str, Any] | None = None) -> Path:
    d = d or collect(cfg)
    mp: MarketParams = d["mp"]
    pr, dv = d["products"], d["dv01"]
    n_ex = d["profiles"]["t"].nunique()
    timings = d["timings"]
    runtime = (
        f"{float(timings.loc[timings['stage'] == 'total', 'seconds'].iloc[0]):.0f} s for the "
        "full `run` (load, curve, models with the 20-seed pooled check, products, exposure "
        "with the convergence runs, CVA with two curve-shift runs, attribution, assumption "
        "study, securities financing, SA-CCR, stress test with 18 re-simulations, ML "
        "surrogates"
        + (
            ", PFE and VaR backtests with a point-in-time recalibration on every start date, "
            "monitoring report)"
            if "backtest" in set(timings["stage"])
            else ")"
        )
        if timings is not None
        else "not recorded"
    )
    stage_times = (
        ", ".join(
            f"{r.stage} {r.seconds:.1f} s" for r in timings.itertuples() if r.stage != "total"
        )
        if timings is not None
        else ""
    )
    conv = d["convergence"]
    c10 = conv[conv["n_paths"] == int(cfg["simulation"]["n_paths"])]
    sims = int(cfg["simulation"]["n_paths"])
    total_dv01 = float(dv.loc[dv["netting_set"] == "total", "dv01"].iloc[0])
    kr = dv.loc[dv["netting_set"] == "total"].iloc[0]
    hw = f"a = {mp.value('hw_a'):.4f}, sigma = {1e4 * mp.value('hw_sigma'):.1f} bp"
    mart, ln, po = d["mart"], d["lognormal"], d["pooled"]
    c10_a = float(c10["epe_se_A"].iloc[0] / c10["epe_A"].iloc[0])
    c10_b = float(c10["epe_se_B"].iloc[0] / c10["epe_B"].iloc[0])
    max_t = d["profiles"]["t"].max()
    bullets = {
        "inputs": (
            f"- **Market inputs:** `{cfg['paths']['market_params']}`, calibration window "
            f"{mp.window_start} to {mp.window_end}"
        ),
        "repricing": (
            "- Max repricing error of the 11 Treasury CMT inputs: "
            f"{d['repricing']['error_bp'].abs().max():.1e} bp"
        ),
        "dv01": (
            f"- Portfolio DV01: {total_dv01:+,.0f} USD per bp; key-rate DV01 "
            f"2Y {kr['kr_dv01_2y']:+,.0f}, 5Y {kr['kr_dv01_5y']:+,.0f}, "
            f"10Y {kr['kr_dv01_10y']:+,.0f}, 30Y {kr['kr_dv01_30y']:+,.0f}"
        ),
        "params": (
            f"- Hull-White {hw} (historical fit to 2Y-10Y zero-rate vols); EUR/USD vol "
            f"{_pct(mp.value('fx_vol'), 2)}; SPY vol {_pct(mp.value('equity_vol'), 2)}"
        ),
        "hw": (
            f"- Hull-White martingale test: max deviation {mart['z'].abs().max():.2f} "
            f"standard errors over {len(mart):,} (t, T) pairs"
        ),
        "fxeq": (
            f"- FX and SPY martingale tests: max {ln['fx_z'].abs().max():.2f} and "
            f"{ln['equity_z'].abs().max():.2f} standard errors over {len(ln)} dates; pooled "
            f"over 20 more seeds (200,000 paths): {po['fx_z_pooled'].abs().max():.2f} and "
            f"{po['equity_z_pooled'].abs().max():.2f}"
        ),
        "grid": (
            f"- {sims:,} paths on {n_ex} exposure dates (weekly to {max_t:.1f} years plus "
            "every payment date)"
        ),
        "se": (
            f"- Monte Carlo standard error of EPE at {sims:,} paths: {_pct(c10_a, 2)} (A), "
            f"{_pct(c10_b, 2)} (B)"
        ),
        "products": (
            "- Products: max |z| of Monte Carlo vs analytic time-0 value "
            f"{pr['z_t0'].abs().max():.2f}"
        ),
    }
    sections = [
        attribution_section(d),
        assumptions_section(d),
        sft_section(d),
        saccr_section(d),
        stress_section(d),
        backtest_section(d),
        monitoring_section(d),
        ml_section(d),
    ]
    phase2 = "\n\n".join(x for x in sections if x) or "Not started."
    body = f"""# Results

Generated by `make all` from the committed snapshot. Do not edit by hand:
`src/ccr/report.py` writes this file from the tables in `reports/tables/`.

- **Valuation date:** {mp.valuation_date}
- **Paths:** {sims:,} ({sims // 2:,} antithetic pairs), seed {cfg["seed"]}
{bullets["inputs"]}

## Phase 1

### Curve and fixed income

{bullets["repricing"]}
{bullets["dv01"]}

### Risk factor models

{bullets["params"]}
{bullets["hw"]}
{bullets["fxeq"]}

### Simulation

{bullets["grid"]}
- Runtime: {runtime}
- By stage: {stage_times}
{bullets["se"]}
{bullets["products"]}

### Exposure and CVA per counterparty

Counterparty A: hedge fund, two-way VM CSA (H = 0, MTA = $250k, MPoR = 10 business days).
Counterparty B: corporate, no CSA. LGD 60%. USD unless stated.

{results_table(d)}

Credit spreads (CDS proxies, valuation date):

{spread_lines(d)}

### Tests

{validation_lines(d)[0][2:]}

## Phase 2

{phase2}
"""
    path = Path(cfg["_root"]) / "RESULTS.md"
    path.write_text(body)
    update_readme(cfg, d)
    return path


def _replace_block(text: str, name: str, content: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:start -->\n)(?:.*?\n)?(<!-- {name}:end -->)", re.S)
    if not pattern.search(text):
        raise ValueError(f"README.md has no <!-- {name}:start/end --> block")
    return pattern.sub(lambda m: m.group(1) + content + "\n" + m.group(2), text)


def update_readme(cfg: dict[str, Any], d: dict[str, Any]) -> Path:
    path = Path(cfg["_root"]) / "README.md"
    text = path.read_text()
    mp: MarketParams = d["mp"]
    results = (
        f"Valuation date {mp.valuation_date}, {int(cfg['simulation']['n_paths']):,} paths. "
        "Full list: [RESULTS.md](RESULTS.md).\n\n"
        f"{results_table(d)}\n\n"
        f"Credit spreads used for CVA:\n\n{spread_lines(d)}"
    )
    text = _replace_block(text, "results", results)
    text = _replace_block(text, "validation", "\n".join(validation_lines(d)))
    path.write_text(text)
    return path
