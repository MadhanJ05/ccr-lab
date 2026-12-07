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

import pandas as pd

from ccr.config import resolve_path
from ccr.models.params import MarketParams


def _usd(x: float) -> str:
    return f"{x:,.0f}"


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
        "with the convergence runs, CVA with two curve-shift runs)"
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

Not started.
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
