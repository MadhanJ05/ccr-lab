"""Assumption study: each row changes exactly one input, and the changes behave as theory
says (LGD scaling, credit triangle, MPoR, DV01, re-striking, common random numbers).

Runs the real study on the base portfolio with 2,000 paths from the committed snapshot."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from ccr import assumptions as A
from ccr import pipeline as P
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.models.scenario import simulate
from ccr.products.portfolio import trade_values


@pytest.fixture(scope="module")
def study(base_cfg, committed_market):
    md, vd = committed_market
    cfg = copy.deepcopy(base_cfg)
    cfg["simulation"]["n_paths"] = 2_000
    cfg["assumptions"] = {
        "curve_interpolation": ["cubic_zero"],
        "par_interpolation": [],
        "curve_shift_bp": [-25],
        "curve_date": "2021-11-23",
        "mpor_business_days": [5, 10, 20],
        "lgd": [0.4],
    }
    res = bootstrap_treasury(vd, md.cmt_par_yields(vd))
    market = P.build_market(cfg, res)
    pf = P.build_portfolio(cfg, market, vd)
    grid, _ = P.simulation_grid(cfg, pf, P.load_csa_map(cfg))
    sc = simulate(market.model, market.fx, market.eq, market.corr, grid, 2_000, 7)
    cfg["seed"] = 7
    scen = A.run_study(cfg, res, sc, (pf, None, trade_values(pf, sc)), md)
    return A.study_table(scen), market, pf


def rows(table: pd.DataFrame, scenario: str) -> pd.DataFrame:
    return table[table["scenario"] == scenario].set_index(["netting_set", "basis"])


def test_base_rows_have_zero_change_and_every_scenario_is_present(study):
    table, _, _ = study
    base = rows(table, "base")
    assert set(base.index) == {
        ("A", "uncollateralized"),
        ("A", "collateralized"),
        ("B", "uncollateralized"),
    }
    assert np.all(base[["d_pv", "d_eepe", "d_cva", "d_cva_se"]].to_numpy() == 0.0)
    expected = {
        "base", "interp_cubic_zero", "shift_-25bp", "shift_-25bp_restruck", "curve_date",
        "mpor_5bd", "mpor_10bd", "mpor_20bd", "lgd_40%_triangle", "lgd_40%_hazard_held",
    }  # fmt: skip
    assert set(table["scenario"]) == expected


def test_lgd_rows(study):
    table, _, _ = study
    base, held, tri = (rows(table, s) for s in ("base", "lgd_40%_hazard_held", "lgd_40%_triangle"))
    # same default probabilities, loss scaled by 0.4 / 0.6: CVA scales exactly
    np.testing.assert_allclose(held["cva"], base["cva"] * 0.4 / 0.6, rtol=1e-12)
    # hazard re-implied from the same spread: CVA ~ spread x integral of DEE, so a lower LGD
    # changes CVA only through survival weighting, slightly down
    assert np.all(tri["cva"] < base["cva"]) and np.all(tri["cva"] > 0.9 * base["cva"])
    # exposure is untouched
    np.testing.assert_array_equal(held["eepe"], base["eepe"])


def test_mpor_rows_only_touch_collateral_and_increase_with_mpor(study):
    table, _, _ = study
    m = table[table["group"] == "e"]
    assert set(m["basis"]) == {"collateralized"}
    m = m.set_index("scenario")
    for col in ("cva", "eepe"):
        assert m.loc["mpor_5bd", col] < m.loc["mpor_10bd", col] < m.loc["mpor_20bd", col]
    assert np.all(m["reference"] == "mpor_10bd")


def test_booked_shift_moves_pv_by_dv01_and_restriking_removes_it(study):
    table, market, pf = study
    base, shift, re = (rows(table, s) for s in ("base", "shift_-25bp", "shift_-25bp_restruck"))
    for name, ns in pf.netting_sets.items():
        key = (name, "uncollateralized")
        dv01 = sum(P.trade_dv01(market, t, [])["dv01"] for t in ns.trades)
        # first order: dPV = -25 x DV01 (USD per bp), plus a small convexity term
        assert shift.loc[key, "d_pv"] == pytest.approx(-25 * dv01, rel=0.02)
    # re-struck at market on the shifted curve: swaps at par and forwards at the forward
    assert abs(re.loc[("B", "uncollateralized"), "pv"]) < 1.0
    # B is a receiver: CVA rises when rates fall with booked terms, barely moves re-struck
    assert shift.loc[("B", "uncollateralized"), "pct_cva"] > 0.15
    assert abs(re.loc[("B", "uncollateralized"), "pct_cva"]) < 0.05


def test_common_random_numbers_shrink_the_standard_error_of_changes(study):
    table, _, _ = study
    for sid in ("interp_cubic_zero", "shift_-25bp", "lgd_40%_triangle"):
        r = rows(table, sid)
        # paired difference: far smaller than the two standard errors in quadrature
        assert np.all(r["d_cva_se"] < 0.5 * np.hypot(r["cva_se"], rows(table, "base")["cva_se"]))
    # the other-date row has its own grid and paths: unpaired, quadrature
    d = rows(table, "curve_date")
    np.testing.assert_allclose(
        d["d_cva_se"], np.hypot(d["cva_se"], rows(table, "base")["cva_se"]), rtol=1e-12
    )


def test_other_date_row_re_strikes_the_book_at_market(study):
    table, _, _ = study
    d = rows(table, "curve_date")
    assert abs(d.loc[("B", "uncollateralized"), "pv"]) < 1.0
    assert set(d["kind"]) == {"regime"}


def test_most_material_considers_only_modelling_assumptions():
    t = pd.DataFrame(
        {
            "scenario": ["base", "x", "y", "z", "ref"],
            "reference": ["base", "base", "base", "base", "ref"],
            "kind": ["base", "assumption", "regime", "contrast", "assumption"],
            "netting_set": ["A"] * 5,
            "basis": ["uncollateralized"] * 5,
            "pct_cva": [0.0, -0.10, 0.9, -0.5, 0.0],
        }
    )
    out = A.most_material(t)
    assert list(out["scenario"]) == ["x"]
