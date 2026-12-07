"""CVA: limiting cases, closed forms, sensitivities and consistency with the exposure paths."""

from __future__ import annotations

import numpy as np
import pytest

from ccr.collateral.csa import CSA
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.cva.cva import (
    CreditCurve,
    cs01,
    cva,
    cva_paths,
    cva_spread_derivative,
    cva_with_se,
)
from ccr.exposure.engine import exposure_paths
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, simulate, time_grid
from ccr.products.base import Market
from ccr.products.portfolio import build_trade

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
CREDIT = CreditCurve(spread=0.012, lgd=0.6)
DAILY = np.arange(0, 5 * 365 + 1) / 365.0


def test_credit_triangle_and_survival():
    assert CREDIT.hazard == pytest.approx(0.02)
    assert CREDIT.survival(0.0) == 1.0
    w = CREDIT.default_weights(DAILY)
    assert w[0] == 0.0 and np.all(w[1:] > 0)
    assert w.sum() == pytest.approx(1 - np.exp(-0.02 * 5), rel=1e-12)
    with pytest.raises(ValueError):
        CreditCurve(0.01, 0.0)
    with pytest.raises(ValueError):
        CreditCurve(-0.01, 0.6)


def test_cva_is_zero_without_exposure():
    assert cva(DAILY, np.zeros_like(DAILY), CREDIT) == 0.0


def test_constant_dee_telescopes_exactly():
    # constant DEE = c: CVA = LGD c (1 - S(T)) for any grid
    t = np.array([0.0, 0.3, 1.0, 2.5, 5.0])
    c = 1e6
    assert cva(t, np.full(5, c), CREDIT) == pytest.approx(0.6 * c * (1 - np.exp(-0.1)), rel=1e-14)


def test_constant_ee_with_discounting_matches_the_continuous_closed_form():
    # EE = c, discount e^{-rt}: CVA = LGD c lam / (r + lam) (1 - e^{-(r + lam) T})
    c, r, lam, T = 2e6, 0.045, CREDIT.hazard, 5.0
    dee = c * np.exp(-r * DAILY)
    closed = 0.6 * c * lam / (r + lam) * (1 - np.exp(-(r + lam) * T))
    assert cva(DAILY, dee, CREDIT) == pytest.approx(closed, rel=1e-4)  # daily right-point rule


def test_cva_increases_with_spread_and_lgd():
    dee = 1e6 * np.exp(-0.04 * DAILY) * np.sin(np.pi * DAILY / 5) ** 2
    spreads = [0.004, 0.008, 0.012, 0.03]
    vals = [cva(DAILY, dee, CreditCurve(s, 0.6)) for s in spreads]
    assert np.all(np.diff(vals) > 0)
    lgds = [0.3, 0.4, 0.6, 0.9]
    vals = [cva(DAILY, dee, CreditCurve(0.012, g)) for g in lgds]
    # at a fixed spread CVA rises with LGD, but only slightly: to first order CVA ~ s * int DEE.
    # A lower LGD means a higher hazard (s / LGD), so survival falls faster: from LGD 0.3 to
    # 0.9 the hazard drops from 4.0% to 1.33%, worth about exp(0.0267 x 2.5y) = 1.07 here
    assert np.all(np.diff(vals) > 0)
    assert 1.0 < vals[-1] / vals[0] < 1.10


def test_cs01_matches_the_analytic_derivative():
    dee = 1e6 * np.exp(-0.04 * DAILY) * (1 + DAILY)
    fd = cs01(DAILY, dee, CREDIT, bp=1.0)
    analytic = cva_spread_derivative(DAILY, dee, CREDIT) * 1e-4
    assert fd == pytest.approx(analytic, rel=1e-3)  # one-sided bump: O(1 bp) convexity
    # small-hazard rule of thumb: CS01 is about CVA / spread per bp
    assert fd == pytest.approx(cva(DAILY, dee, CREDIT) / 120, rel=0.1)


# ---- with simulated exposure -------------------------------------------------------------


@pytest.fixture(scope="module")
def sim(committed_market):
    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    market = Market(HullWhite(0.03, 0.01, curve), FX, EQ, CORR)
    trades = [
        build_trade(
            {"id": "r", "type": "irs", "side": "receiver", "notional": 1e8, "tenor": "5Y"},
            vd,
            market,
        ),
        build_trade(
            {
                "id": "f",
                "type": "fx_forward",
                "side": "buy_eur",
                "notional_usd": 4e7,
                "tenor": "2Y",
            },
            vd,
            market,
        ),
    ]
    ex = time_grid(5.0028, 5.0028, extra=list(np.concatenate([t.event_times() for t in trades])))
    csa = CSA("one", False, 0.0, 0.0, 10)
    grid = np.unique(np.round(np.r_[ex, np.maximum(ex - csa.mpor_years, 0)], 10))
    return market, trades, grid, ex, csa


def run(market, trades, grid, ex, seed=8, n=8_000):
    sc = simulate(market.model, FX, EQ, CORR, grid, n, seed)
    v = sum(t.values(sc) for t in trades)
    disc = sc.discount()[:, [sc.index(t) for t in ex]]
    return sc, v, disc


def test_pathwise_cva_matches_the_dee_formula(sim):
    market, trades, grid, ex, _ = sim
    sc, v, disc = run(market, trades, grid, ex)
    e = exposure_paths(v, sc.times, ex)
    mean, se = cva_with_se(ex, e, disc, CREDIT)
    dee = (disc * e).mean(axis=0)
    assert mean == pytest.approx(cva(ex, dee, CREDIT), rel=1e-12)
    assert 0 < se < 0.05 * mean
    assert cva_paths(ex, e, disc, CREDIT).shape == (sc.n_paths,)


def test_one_way_collateral_lowers_cva(sim):
    market, trades, grid, ex, csa = sim
    sc, v, disc = run(market, trades, grid, ex)
    unc = cva_with_se(ex, exposure_paths(v, sc.times, ex), disc, CREDIT)[0]
    col = cva_with_se(ex, exposure_paths(v, sc.times, ex, csa), disc, CREDIT)[0]
    assert col < 0.5 * unc


def test_receiver_swap_cva_rises_when_rates_fall(sim):
    market, trades, grid, ex, _ = sim
    rec = trades[:1]
    out = {}
    for bp in (-25, 0, 25):
        m = market.with_curve(market.curve.shift(bp))
        sc, v, disc = run(m, rec, grid, ex)  # same seed: common random numbers
        out[bp] = cva_with_se(ex, exposure_paths(v, sc.times, ex), disc, CREDIT)[0]
    assert out[-25] > out[0] > out[25]
