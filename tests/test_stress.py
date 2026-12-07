"""Stress testing with the Fed supervisory severely adverse scenario.

What the tests prove:
- the committed scenario files parse to the published values, and the parser rejects each
  fault type (missing column, gap in quarters, missing or out-of-range value, edited file)
- the committed jump-off is the quarter before the scenario and matches the Fed's
  historical files (when they are present locally)
- the mapping: rate changes interpolate between the 3M, 5Y and 10Y knots and are flat
  outside; a zero shock leaves the curve unchanged; a parallel shock moves every par yield
  by the shock and the shocked curve still reprices its inputs; a BBB name takes the BBB
  spread change, other names move in proportion
- end to end on 2,000 paths: a quarter equal to the jump-off reproduces the base run
  exactly (same random numbers), a credit-only shock leaves exposure unchanged and raises
  CVA, and the cumulative split ends at the all-factor result
"""

from __future__ import annotations

import copy
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from ccr import pipeline as P
from ccr.config import resolve_path
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.data import fed
from ccr.models.scenario import simulate
from ccr.products.portfolio import trade_values
from ccr.stress import scenario as SC
from ccr.stress.run import run_stress


@pytest.fixture(scope="module")
def snap(base_cfg):
    return resolve_path(base_cfg, "snapshot")


@pytest.fixture(scope="module")
def path(base_cfg, snap):
    s = base_cfg["stress"]
    return fed.read_scenario(snap, s["files"], s["scenario"])


@pytest.fixture(scope="module")
def jump(base_cfg):
    return fed.Jumpoff.from_yaml(resolve_path(base_cfg, "fed_jumpoff"))


# ---- data -----------------------------------------------------------------------------


def test_committed_scenario_has_the_published_values(path):
    assert list(path.index.astype(str)) == [f"{y}Q{q}" for y in (2026, 2027, 2028) for q in
                                            (1, 2, 3, 4)] + ["2029Q1"]  # fmt: skip
    q3, q4 = path.loc[pd.Period("2026Q3")], path.loc[pd.Period("2026Q4")]
    assert q3["equity"] == 28490.3 and q3["bbb"] == 8.1 and q3["vix"] == 70.9
    assert q4["t3m"] == 0.1 and q4["t5y"] == 1.3 and q4["t10y"] == 2.3
    assert q4["eurusd"] == 1.021


def test_jumpoff_is_the_quarter_before_the_scenario(path, jump):
    assert jump.quarter == path.index[0] - 1 == pd.Period("2025Q4")
    # the scenario document's narrative: BBB 5.1%, 10Y 4.1% in 2025 Q4
    assert jump.values["bbb"] == 5.1 and jump.values["t10y"] == 4.1


def test_jumpoff_matches_the_historical_files(base_cfg, snap, jump):
    files = base_cfg["stress"]["files"]
    hist = [
        fed.scenario_dir(snap) / files[k] for k in ("historic_domestic", "historic_international")
    ]
    if not all(p.exists() for p in hist):
        pytest.skip("Fed historical files not present (kept out of git); run fetch-scenario")
    derived = fed.derive_jumpoff(base_cfg["stress"], snap)
    assert derived.quarter == jump.quarter
    assert derived.values == pytest.approx(jump.values, rel=0, abs=0)
    assert derived.provenance["files"] == jump.provenance["files"]


@pytest.fixture(scope="module")
def domestic_text(base_cfg, snap):
    return (fed.scenario_dir(snap) / base_cfg["stress"]["files"]["domestic"]).read_text()


def test_parser_rejects_each_fault(domestic_text):
    sa = "Supervisory Severely Adverse"
    lines = domestic_text.splitlines(keepends=True)
    fed.parse_fed_csv(domestic_text, "domestic", sa)  # the clean file parses
    with pytest.raises(fed.ScenarioError, match="missing columns"):
        fed.parse_fed_csv(domestic_text.replace("BBB corporate yield", "BBB yield"), "domestic", sa)
    with pytest.raises(fed.ScenarioError, match="not consecutive"):
        fed.parse_fed_csv("".join(lines[:3] + lines[4:]), "domestic", sa)
    header = lines[0].rstrip("\r\n").split(",")
    i10 = header.index("10-year Treasury yield")

    def with_value(v: str) -> str:
        cells = lines[2].rstrip("\r\n").split(",")
        cells[i10] = v
        return "".join(lines[:2] + [",".join(cells) + "\r\n"] + lines[3:])

    with pytest.raises(fed.ScenarioError, match="out-of-range"):
        fed.parse_fed_csv(with_value(""), "domestic", sa)
    with pytest.raises(fed.ScenarioError, match="out-of-range"):
        fed.parse_fed_csv(with_value("99"), "domestic", sa)
    gap = fed.parse_fed_csv(with_value(""), "domestic", sa, allow_missing=True)
    assert gap["t10y"].isna().sum() == 1


def test_an_edited_scenario_file_is_refused(base_cfg, snap, tmp_path):
    shutil.copy(snap / "manifest.json", tmp_path / "manifest.json")
    (tmp_path / "fed").mkdir()
    files = base_cfg["stress"]["files"]
    for k in ("domestic", "international"):
        shutil.copy(fed.scenario_dir(snap) / files[k], tmp_path / "fed" / files[k])
    fed.read_scenario(tmp_path, files, base_cfg["stress"]["scenario"])  # unchanged: fine
    p = tmp_path / "fed" / files["domestic"]
    p.write_text(p.read_text().replace("28490.3", "28490.4"))
    with pytest.raises(fed.ScenarioError, match="hash mismatch"):
        fed.read_scenario(tmp_path, files, base_cfg["stress"]["scenario"])
    m = json.loads((tmp_path / "manifest.json").read_text())
    del m["fed_scenarios"]
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(fed.ScenarioError, match="lists no Fed scenario"):
        fed.read_scenario(tmp_path, files, base_cfg["stress"]["scenario"])


# ---- mapping --------------------------------------------------------------------------


def test_shocks_are_changes_from_the_jumpoff(path, jump):
    s = {x.quarter: x for x in SC.shocks(path, jump.values)}["2026Q4"]
    assert s.rate_change == pytest.approx(((0.1 - 3.7) / 100, (1.3 - 3.7) / 100, (2.3 - 4.1) / 100))
    assert s.equity_return == pytest.approx(31161.2 / 67501.5 - 1)
    assert s.fx_return == pytest.approx(1.021 / 1.174 - 1)
    assert s.bbb_spread == pytest.approx(0.056)
    assert s.bbb_spread_change == pytest.approx(0.056 - 0.010)


def test_rate_shift_interpolates_between_knots_and_is_flat_outside():
    s = SC.Shock("x", (-0.03, -0.02, -0.01), 0.0, 0.0, 0.0, 0.0)
    assert s.rate_shift(0.25) == pytest.approx(-0.03)
    assert s.rate_shift(5.0) == pytest.approx(-0.02)
    assert s.rate_shift(10.0) == pytest.approx(-0.01)
    assert s.rate_shift(1 / 12) == pytest.approx(-0.03)  # flat below 3M
    assert s.rate_shift(30.0) == pytest.approx(-0.01)  # flat beyond 10Y
    assert s.rate_shift(2.625) == pytest.approx(-0.025)  # midpoint of 3M and 5Y
    assert s.rate_shift(7.5) == pytest.approx(-0.015)


def test_zero_and_parallel_curve_shocks(committed_market):
    md, vd = committed_market
    y = md.cmt_par_yields(vd)
    assert SC.shocked_par_yields(y, SC.Shock.zero()) == y
    up = SC.Shock("p", (0.005, 0.005, 0.005), 0.0, 0.0, 0.0, 0.0)
    y_up = SC.shocked_par_yields(y, up)
    assert all(y_up[k] - y[k] == pytest.approx(0.005) for k in y)
    base = bootstrap_treasury(vd, y)
    res = bootstrap_treasury(vd, y_up)
    assert res.max_abs_error_bp < 0.1  # the shocked curve reprices the shocked inputs
    for t in (1.0, 5.0, 10.0):
        dz = float(res.curve.zero(t) - base.curve.zero(t))
        assert 0.0045 < dz < 0.0052  # about +50 bp continuously compounded


def test_spread_mapping():
    s = SC.Shock("c", (0.0, 0.0, 0.0), 0.0, 0.0, 0.056, 0.046)
    bbb_today = 0.012
    assert SC.stressed_spread(0.012, bbb_today, s) == pytest.approx(0.012 + 0.046)
    assert SC.stressed_spread(0.008, bbb_today, s) == pytest.approx(0.008 * (1 + 0.046 / 0.012))
    assert SC.stressed_spread(0.008, bbb_today, SC.Shock.zero()) == 0.008
    tight = SC.Shock("t", (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, -0.02)
    assert SC.stressed_spread(0.008, bbb_today, tight) == 0.0  # floored


# ---- end to end -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_run(base_cfg, committed_market, path, jump):
    """A two-quarter scenario: the first quarter equals the jump-off (no shock), the second
    is the published 2026 Q4. 2,000 paths."""
    md, vd = committed_market
    cfg = copy.deepcopy(base_cfg)
    cfg["simulation"]["n_paths"] = 2_000
    cfg["seed"] = 7
    res = bootstrap_treasury(vd, md.cmt_par_yields(vd))
    market = P.build_market(cfg, res)
    pf = P.build_portfolio(cfg, market, vd)
    grid, _ = P.simulation_grid(cfg, pf, P.load_csa_map(cfg))
    sc = simulate(market.model, market.fx, market.eq, market.corr, grid, 2_000, 7)
    two = pd.DataFrame(
        [pd.Series(jump.values), path.loc[pd.Period("2026Q4")]],
        index=pd.PeriodIndex(["2026Q1", "2026Q2"], freq="Q"),
    )[path.columns]
    run = run_stress(cfg, res, sc, (pf, None, trade_values(pf, sc)), md.cmt_par_yields(vd),
                     two, jump.values)  # fmt: skip
    return run


def test_a_quarter_at_the_jumpoff_reproduces_base_exactly(small_run):
    q = small_run.quarters
    flat = q[q["scenario"] == "2026Q1"]
    for col in ("d_pv", "d_eepe", "d_peak_pfe_97_5", "d_cva"):
        assert np.all(flat[col].to_numpy() == 0.0), col


def test_stressed_quarter_directions(small_run):
    q = small_run.quarters.set_index(["scenario", "netting_set", "basis"])
    assert small_run.worst_quarter == "2026Q2"
    b = q.loc[("2026Q2", "B", "uncollateralized")]
    assert b["d_pv"] > 0  # receiver swap and EUR seller gain when rates and EUR fall
    assert b["d_cva"] > 0
    a = q.loc[("2026Q2", "A", "uncollateralized")]
    assert a["d_pv"] < 0  # payer swaps, EUR buyer and SPY call lose
    assert small_run.spreads["A"][1] == pytest.approx(small_run.spreads["A"][0] + 0.046)


def test_factor_split(small_run):
    f = small_run.factors.set_index(["scenario", "netting_set", "basis"])
    q = small_run.quarters.set_index(["scenario", "netting_set", "basis"])
    for key in [("A", "uncollateralized"), ("A", "collateralized"), ("B", "uncollateralized")]:
        credit = f.loc[("credit", *key)]
        assert credit["d_pv"] == 0 and credit["d_eepe"] == 0  # same paths, same values
        assert credit["d_cva"] > 0
        # the cumulative split ends at the all-factor run of that quarter
        assert f.loc[("all", *key), "cva"] == q.loc[("2026Q2", *key), "cva"]
