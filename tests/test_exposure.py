"""Exposure engine: netting, collateral, Basel metrics and Monte Carlo convergence."""

from __future__ import annotations

import numpy as np
import pytest

from ccr.collateral.csa import CSA, lookback_index, lookback_times
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.exposure import metrics
from ccr.exposure.engine import (
    build_profile,
    exposure_paths,
    netting_benefit,
    netting_set_value,
)
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, simulate, time_grid
from ccr.products.base import Market
from ccr.products.portfolio import build_trade

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
MPOR = CSA("vm", two_way=True, threshold=0.0, mta=0.0, mpor_business_days=10)


@pytest.fixture(scope="module")
def market(committed_market):
    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    return Market(HullWhite(a=0.03, sigma=0.01, curve=curve), FX, EQ, CORR)


@pytest.fixture(scope="module")
def book(market, committed_market):
    vd = committed_market[1]
    specs = [
        {"id": "pay5", "type": "irs", "side": "payer", "notional": 1e8, "tenor": "5Y"},
        {"id": "rec3", "type": "irs", "side": "receiver", "notional": 6e7, "tenor": "3Y"},
        {"id": "fx1", "type": "fx_forward", "side": "buy_eur", "notional_usd": 4e7, "tenor": "1Y"},
    ]
    return [build_trade(s, vd, market) for s in specs]


def make_grid(trades, mpor_years=MPOR.mpor_years):
    horizon = max(t.maturity for t in trades)
    events = np.unique(np.concatenate([t.event_times() for t in trades]))
    ex = time_grid(horizon, horizon, extra=list(events))
    grid = np.unique(np.round(np.r_[ex, lookback_times(ex, mpor_years)], 10))
    return grid, ex


@pytest.fixture(scope="module")
def sim(market, book):
    grid, ex = make_grid(book)
    sc = simulate(market.model, FX, EQ, CORR, grid, 10_000, seed=3)
    values = {t.trade_id: t.values(sc) for t in book}
    disc = sc.discount()[:, [sc.index(t) for t in ex]]
    return sc, ex, values, disc


# ---- netting -----------------------------------------------------------------------------


def test_netting_never_increases_exposure(sim, book):
    sc, ex, values, disc = sim
    v = netting_set_value(list(values.values()))
    netted = exposure_paths(v, sc.times, ex).mean(axis=0)
    standalone = sum(exposure_paths(values[t.trade_id], sc.times, ex).mean(axis=0) for t in book)
    assert np.all(netted <= standalone + 1e-9)
    mat = max(t.maturity for t in book)
    epes = [
        build_profile("x", "s", exposure_paths(values[t.trade_id], sc.times, ex), ex, disc, mat).epe
        for t in book
    ]
    net = build_profile("x", "n", exposure_paths(v, sc.times, ex), ex, disc, mat).epe
    assert 0.0 < netting_benefit(epes, net) < 1.0


def test_offsetting_trade_removes_exposure(sim, book, market, committed_market):
    sc, ex, values, _ = sim
    vd = committed_market[1]
    mirror = build_trade(
        {"id": "m", "type": "irs", "side": "receiver", "notional": 1e8, "tenor": "5Y"}, vd, market
    )
    v = values["pay5"] + mirror.values(sc)
    np.testing.assert_allclose(exposure_paths(v, sc.times, ex), 0.0, atol=1e-6)


# ---- collateral --------------------------------------------------------------------------


def test_collateral_function_one_way_and_two_way():
    v = np.array([-3e6, -1e6, -2e5, 0.0, 2e5, 1e6, 3e6])
    two = CSA("t", True, threshold=5e5, mta=2.5e5, mpor_business_days=10)
    one = CSA("o", False, threshold=5e5, mta=2.5e5, mpor_business_days=10)
    np.testing.assert_allclose(two.collateral(v), [-2.25e6, -2.5e5, 0, 0, 0, 2.5e5, 2.25e6])
    np.testing.assert_allclose(one.collateral(v), [0, 0, 0, 0, 0, 2.5e5, 2.25e6])
    assert MPOR.mpor_years == pytest.approx(14 / 365)
    with pytest.raises(ValueError):
        CSA("bad", True, threshold=-1.0, mta=0.0, mpor_business_days=10)


def test_perfect_collateral_removes_exposure(sim):
    # H = 0, MTA = 0, MPoR = 0: collateral equals the current value, so exposure is 0
    sc, ex, values, _ = sim
    v = netting_set_value(list(values.values()))
    perfect = CSA("p", True, 0.0, 0.0, 0.0)
    e = exposure_paths(v, sc.times, ex, perfect)
    assert np.abs(e).max() == 0.0


def test_mpor_exposure_on_a_deterministic_path():
    # V(t) = k t on a grid holding t and t - MPoR: E = max(k MPoR - H - MTA, 0) + ...
    csa = CSA("c", True, threshold=1e5, mta=5e4, mpor_business_days=10)
    ex = np.round(np.arange(0, 1.0001, 7 / 365), 10)
    grid = np.unique(np.round(np.r_[ex, lookback_times(ex, csa.mpor_years)], 10))
    k = 5e7  # USD per year
    v = (k * grid)[None, :]
    e = exposure_paths(v, grid, ex, csa)[0]
    # once k (t - MPoR) exceeds H + MTA the collateral is k (t - MPoR) - H - MTA
    late = k * (ex - csa.mpor_years) > csa.threshold + csa.mta
    assert late.sum() > 40
    # grid times are rounded to 1e-10 years, so values agree to about 0.01 USD
    np.testing.assert_allclose(e[late], k * csa.mpor_years + csa.threshold + csa.mta, atol=0.01)
    early = ~late & (ex > 0)
    np.testing.assert_allclose(e[early], k * ex[early], atol=0.01)  # nothing posted yet


def test_one_way_csa_never_increases_exposure_but_two_way_can(sim):
    sc, ex, values, _ = sim
    v = netting_set_value(list(values.values()))
    unc = exposure_paths(v, sc.times, ex)
    one = exposure_paths(v, sc.times, ex, CSA("o", False, 0.0, 0.0, 10))
    two = exposure_paths(v, sc.times, ex, CSA("t", True, 0.0, 0.0, 10))
    assert np.all(one <= unc + 1e-9)
    # posted collateral that is not returned: two-way exposure exceeds uncollateralized
    assert np.any(two > unc + 1.0)


def test_huge_threshold_means_no_collateral(sim):
    sc, ex, values, _ = sim
    v = netting_set_value(list(values.values()))
    big = CSA("b", True, threshold=1e12, mta=0.0, mpor_business_days=10)
    np.testing.assert_array_equal(
        exposure_paths(v, sc.times, ex, big), exposure_paths(v, sc.times, ex)
    )


def test_missing_lookback_points_raise():
    ex = np.array([0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="missing"):
        lookback_index(ex, ex, 14 / 365)


# ---- single swap profile -----------------------------------------------------------------


def test_par_swap_profile_is_zero_humped_zero(sim, book):
    sc, ex, values, disc = sim
    s = book[0]  # 5Y payer at par
    p = build_profile("s", "u", exposure_paths(values["pay5"], sc.times, ex), ex, disc, s.maturity)
    assert p.ee[0] < 1e-6 * s.notional  # worth 0 at inception
    assert p.ee[ex >= s.maturity - 1e-9].max() == 0.0  # nothing left at maturity
    t_peak = ex[np.argmax(p.ee)]
    assert 0.15 * s.maturity < t_peak < 0.6 * s.maturity  # hump in early to mid life
    mid = (ex > 0.25) & (ex < s.maturity - 0.5)
    assert (p.ee[mid] > 0.001 * s.notional).all()


# ---- metrics -----------------------------------------------------------------------------


def test_time_weights_and_epe_of_constant_profile():
    t = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 1.5])
    w = metrics.time_weights(t, 1.0)
    np.testing.assert_allclose(w, [0, 0.1, 0.15, 0.25, 0.5, 0])
    assert metrics.epe(t, np.full(6, 7.0), 1.0) == pytest.approx(7.0)
    with pytest.raises(ValueError, match="horizon"):
        metrics.time_weights(t, 0.8)


def test_effective_ee_and_eepe():
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ee = np.array([0.0, 4.0, 2.0, 5.0, 1.0])
    np.testing.assert_array_equal(metrics.effective_ee(ee), [0, 4, 4, 5, 5])
    assert metrics.epe(t, ee, 1.0) == pytest.approx((4 + 2 + 5 + 1) / 4)
    assert metrics.eepe(t, ee, 1.0) == pytest.approx((4 + 4 + 5 + 5) / 4)
    assert metrics.basel_horizon(0.5) == 0.5 and metrics.basel_horizon(7.0) == 1.0


def test_pfe_is_the_quantile_and_profile_metrics_are_consistent(sim):
    sc, ex, values, disc = sim
    v = netting_set_value(list(values.values()))
    e = exposure_paths(v, sc.times, ex)
    p = build_profile("x", "u", e, ex, disc, 5.0)
    np.testing.assert_allclose(p.pfe[0.975], np.quantile(e, 0.975, axis=0))
    assert np.all(p.pfe[0.975] >= p.pfe[0.95])
    assert p.eepe >= p.epe
    assert np.all(np.diff(p.effective_ee) >= 0)
    # the pathwise EPE average agrees with the EPE of the EE profile
    assert p.epe_paths.mean() == pytest.approx(p.epe, rel=1e-12)


def test_ee_standard_error_shrinks_like_one_over_sqrt_n(market, book):
    grid, ex = make_grid(book)
    grid, ex = grid[grid <= 1.0 + 1e-9], ex[ex <= 1.0 + 1e-9]
    ses = []
    for n in [2_000, 8_000, 32_000]:
        sc = simulate(market.model, FX, EQ, CORR, grid, n, seed=n)
        v = netting_set_value([t.values(sc) for t in book])
        disc = sc.discount()[:, [sc.index(t) for t in ex]]
        p = build_profile("x", "u", exposure_paths(v, sc.times, ex), ex, disc, 5.0)
        ses.append(p.summary()["epe_se"])
    ratios = np.array(ses[1:]) / np.array(ses[:-1])
    np.testing.assert_allclose(ratios, 0.5, atol=0.08)  # 4x paths -> half the SE
