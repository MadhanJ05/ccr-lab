"""Euler attribution and incremental CVA: additivity, the Euler (derivative) property,
offsetting trades, and the link between incremental, marginal and standalone CVA."""

from __future__ import annotations

import numpy as np
import pytest

from ccr.attribution.euler import (
    EulerAllocator,
    attribute,
    effective_ee_index,
    incremental_cva,
)
from ccr.collateral.csa import CSA
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.cva.cva import CreditCurve, cva_paths
from ccr.exposure import metrics
from ccr.exposure.engine import exposure_paths
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, simulate, time_grid
from ccr.products.base import Market
from ccr.products.portfolio import build_trade

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
CREDIT = CreditCurve(spread=0.012, lgd=0.6)
MATURITY = 5.0028
NO_BAND = CSA("vm0", two_way=True, threshold=0.0, mta=0.0, mpor_business_days=10)
BAND = CSA("vm", two_way=True, threshold=1e6, mta=2.5e5, mpor_business_days=10)
ONE_WAY = CSA("one", two_way=False, threshold=5e5, mta=0.0, mpor_business_days=10)

SPECS = {
    "rec5": {"type": "irs", "side": "receiver", "notional": 1e8, "tenor": "5Y"},
    "pay3": {"type": "irs", "side": "payer", "notional": 6e7, "tenor": "3Y"},
    "fx2": {"type": "fx_forward", "side": "buy_eur", "notional_usd": 4e7, "tenor": "2Y"},
}
EXTRA = {
    "pay5": {"type": "irs", "side": "payer", "notional": 5e7, "tenor": "5Y"},
    "pay4": {"type": "irs", "side": "payer", "notional": 3e7, "tenor": "4Y"},
}


@pytest.fixture(scope="module")
def sim(committed_market):
    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    market = Market(HullWhite(0.03, 0.01, curve), FX, EQ, CORR)
    trades = {k: build_trade({"id": k, **s}, vd, market) for k, s in {**SPECS, **EXTRA}.items()}
    events = np.concatenate([t.event_times() for t in trades.values()])
    ex = time_grid(MATURITY, 1.0, extra=list(events))
    grid = np.unique(np.round(np.r_[ex, np.maximum(ex - NO_BAND.mpor_years, 0)], 10))
    sc = simulate(market.model, FX, EQ, CORR, grid, 4_000, 11)
    values = {k: t.values(sc) for k, t in trades.items()}
    disc = sc.discount()[:, [sc.index(t) for t in ex]]
    return sc, ex, disc, values


def book(values, ids=tuple(SPECS)):
    tv = {k: values[k] for k in ids}
    return tv, sum(tv.values())


def scaled_metrics(sc, ex, disc, tv, csa, scale):
    """EPE, EEPE and CVA of the netting set with each trade scaled by ``scale[id]``."""
    v = sum(scale.get(k, 1.0) * x for k, x in tv.items())
    e = exposure_paths(v, sc.times, ex, csa)
    ee = e.mean(axis=0)
    h = metrics.basel_horizon(MATURITY)
    return np.array(
        [
            metrics.epe(ex, ee, h),
            metrics.eepe(ex, ee, h),
            cva_paths(ex, e, disc, CREDIT).mean(),
        ]
    )


@pytest.mark.parametrize("csa", [None, NO_BAND, BAND, ONE_WAY], ids=str)
def test_allocated_paths_add_up_to_exposure_on_every_path(sim, csa):
    sc, ex, _, values = sim
    tv, v = book(values)
    alloc = EulerAllocator(v, sc.times, ex, csa)
    parts = sum(alloc.allocate(x) for x in tv.values())
    e = exposure_paths(v, sc.times, ex, csa)
    np.testing.assert_allclose(alloc.exposure, e, rtol=0, atol=1e-12)
    np.testing.assert_allclose(parts, e, rtol=0, atol=1e-6)  # USD, float rounding only


@pytest.mark.parametrize("csa", [None, BAND], ids=["uncollateralized", "band"])
def test_contributions_add_up_to_every_metric(sim, csa):
    sc, ex, disc, values = sim
    tv, v = book(values)
    alloc = EulerAllocator(v, sc.times, ex, csa)
    att = attribute("X", "b", alloc, tv, ex, disc, CREDIT, MATURITY)
    e = exposure_paths(v, sc.times, ex, csa)
    np.testing.assert_allclose(att.ee.sum(axis=0), e.mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(att.dee.sum(axis=0), (disc * e).mean(axis=0), atol=1e-6)
    direct = scaled_metrics(sc, ex, disc, tv, csa, {})
    sums = np.array([att.epe.sum(), att.eepe.sum(), att.cva.sum()])
    totals = np.array([att.total[m] for m in ("epe", "eepe", "cva")])
    np.testing.assert_allclose(sums, direct, rtol=1e-12)
    np.testing.assert_allclose(totals, direct, rtol=1e-12)
    tb = att.table()
    for m in ("epe", "eepe", "cva"):
        assert tb[f"{m}_share"].sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("csa", [None, NO_BAND], ids=["uncollateralized", "zero_band"])
def test_contribution_is_the_derivative_in_trade_size(sim, csa):
    # Euler: with no H + MTA band, exposure is homogeneous of degree one in trade sizes and
    # each contribution equals d(metric)/d(size of trade i), checked by a central difference
    sc, ex, disc, values = sim
    tv, v = book(values)
    att = attribute("X", "b", EulerAllocator(v, sc.times, ex, csa), tv, ex, disc, CREDIT, MATURITY)
    np.testing.assert_allclose(att.cva_marginal, att.cva, rtol=1e-12)
    h = 1e-5
    for i, k in enumerate(tv):
        up = scaled_metrics(sc, ex, disc, tv, csa, {k: 1 + h})
        dn = scaled_metrics(sc, ex, disc, tv, csa, {k: 1 - h})
        fd = (up - dn) / (2 * h)
        euler = np.array([att.epe[i], att.eepe[i], att.cva[i]])
        np.testing.assert_allclose(fd, euler, rtol=1e-4, atol=1e-6 * np.abs(euler).max())


def test_with_a_band_marginal_is_the_derivative_and_allocation_adds_up(sim):
    # a threshold breaks homogeneity: the derivative (marginal) no longer adds up, so the
    # allocation rescales the collateral term pro rata; it adds up but is not the derivative
    sc, ex, disc, values = sim
    tv, v = book(values)
    alloc = EulerAllocator(v, sc.times, ex, BAND)
    h = 1e-5
    marg_sum = 0.0
    for k, x in tv.items():
        up = scaled_metrics(sc, ex, disc, tv, BAND, {k: 1 + h})[2]
        dn = scaled_metrics(sc, ex, disc, tv, BAND, {k: 1 - h})[2]
        marginal = cva_paths(ex, alloc.marginal(x), disc, CREDIT).mean()
        allocated = cva_paths(ex, alloc.allocate(x), disc, CREDIT).mean()
        assert (up - dn) / (2 * h) == pytest.approx(marginal, rel=1e-4)
        assert abs(allocated - marginal) > 1e-3 * abs(marginal)
        marg_sum += marginal
    total = cva_paths(ex, alloc.exposure, disc, CREDIT).mean()
    assert abs(marg_sum - total) > 0.01 * total


def test_offsetting_trade_reduces_exposure(sim):
    sc, ex, disc, values = sim
    # an exact half offset halves exposure on every path
    rec = values["rec5"]
    e0 = exposure_paths(rec, sc.times, ex)
    e1 = exposure_paths(rec - 0.5 * rec, sc.times, ex)
    np.testing.assert_allclose(e1, 0.5 * e0, atol=1e-6)
    # a payer swap against the receiver-heavy book: lower EE, EPE and CVA, and a negative
    # Euler contribution in the combined netting set
    tv, v = book(values)
    before = scaled_metrics(sc, ex, disc, tv, None, {})
    tv2 = {**tv, "pay5": values["pay5"]}
    after = scaled_metrics(sc, ex, disc, tv2, None, {})
    assert np.all(after < before)
    ee_b = exposure_paths(v, sc.times, ex).mean(axis=0)
    ee_a = exposure_paths(v + values["pay5"], sc.times, ex).mean(axis=0)
    assert ee_a.sum() < ee_b.sum()
    att = attribute(
        "X", "b", EulerAllocator(v + values["pay5"], sc.times, ex), tv2, ex, disc, CREDIT, MATURITY
    )
    assert att.cva[list(tv2).index("pay5")] < 0


@pytest.mark.parametrize("csa", [None, BAND], ids=["uncollateralized", "band"])
def test_incremental_cva_of_a_small_trade_is_its_marginal_cva(sim, csa):
    sc, ex, disc, values = sim
    _, v = book(values)
    eps = 1e-4
    r = incremental_cva(v, eps * values["pay4"], sc.times, ex, disc, CREDIT, csa)
    full = incremental_cva(v, values["pay4"], sc.times, ex, disc, CREDIT, csa)
    assert r["marginal_cva"] == pytest.approx(eps * full["marginal_cva"], rel=1e-12)
    assert r["incremental_cva"] / eps == pytest.approx(full["marginal_cva"], rel=1e-3)
    assert full["cva_after"] - full["cva_before"] == pytest.approx(full["incremental_cva"])


def test_incremental_cva_bounds_and_unwind(sim):
    sc, ex, disc, values = sim
    tv, v = book(values)
    for k in EXTRA:
        r = incremental_cva(v, values[k], sc.times, ex, disc, CREDIT)
        # max is convex and subadditive, so on every path
        #   W 1{V > 0} <= max(V + W, 0) - max(V, 0) <= max(W, 0):
        # first-dollar CVA <= incremental CVA <= standalone CVA
        assert r["marginal_cva"] <= r["incremental_cva"] <= r["standalone_cva"]
        assert r["incremental_cva_se"] > 0
    # adding the exact opposite of a trade gives the CVA of the book without it
    r = incremental_cva(v, -values["pay3"], sc.times, ex, disc, CREDIT)
    without = {k: x for k, x in tv.items() if k != "pay3"}
    assert r["cva_after"] == pytest.approx(scaled_metrics(sc, ex, disc, without, None, {})[2])


def test_single_trade_gets_the_whole_exposure(sim):
    sc, ex, disc, values = sim
    tv = {"rec5": values["rec5"]}
    att = attribute(
        "X", "b", EulerAllocator(values["rec5"], sc.times, ex, BAND), tv, ex, disc, CREDIT, 5.0
    )
    assert att.table()["cva_share"].iloc[0] == pytest.approx(1.0, abs=1e-12)
    assert att.eepe[0] == pytest.approx(att.total["eepe"], rel=1e-12)


def test_effective_ee_index_points_to_the_running_maximum():
    ee = np.array([0.0, 2.0, 1.0, 3.0, 3.0, 2.5, 4.0])
    j = effective_ee_index(ee)
    np.testing.assert_array_equal(j, [0, 1, 1, 3, 4, 4, 6])
    np.testing.assert_array_equal(ee[j], metrics.effective_ee(ee))
