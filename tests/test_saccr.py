"""SA-CCR (Basel CRE52).

What the tests prove:
- the worked examples of the Basel SA-CCR paper (BCBS 279, Annex 4a) are reproduced:
  Example 1 (unmargined interest rate netting set, EAD 569) and the interest rate part of
  Example 5 (the same trades margined weekly, add-on 123, RC 0)
- each component matches a hand calculation: supervisory duration and its floor, maturity
  factors and MPoR floors, supervisory delta, bucket edges, the IR, FX and equity
  aggregation formulas, the multiplier, both RC formulas and the margined cap
- the engine's products map to SA-CCR trades with the right signs and notionals
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from ccr.saccr import saccr as S


def ir(tid, notional, end, delta, start=0.0, ccy="USD", maturity=None):
    return S.SACCRTrade(tid, "IR", ccy, notional, delta, maturity or end, start, end)


# ---- BCBS 279, Annex 4a -------------------------------------------------------------------


@pytest.fixture
def example1():
    """Example 1 (thousands of USD): pay-fixed 10Y USD swap (long the floating rate),
    receive-fixed 4Y USD swap, bought physically settled 1-into-10 EUR receiver swaption
    (short the rate: a bought put), P = 6%, K = 5%, market values 30, -20, 50."""
    delta3 = S.supervisory_delta_option(0.06, 0.05, 1.0, 0.50, "put", bought=True)
    trades = [
        ir("1", 10_000, 10.0, +1.0),
        ir("2", 10_000, 4.0, -1.0),
        ir("3", 5_000, 11.0, delta3, start=1.0, ccy="EUR", maturity=11.0),
    ]
    return trades, 30.0 - 20.0 + 50.0


def test_bcbs279_example1_intermediate_values(example1):
    trades, _ = example1
    assert [round(t.sd, 2) for t in trades] == [7.87, 3.63, 7.49]
    assert [round(t.adjusted_notional) for t in trades] == [78_694, 36_254, 37_428]
    assert round(trades[2].delta, 2) == -0.27
    assert [t.bucket for t in trades] == [3, 2, 3]
    addon, en = S.addon_ir(trades, [1.0, 1.0, 1.0])
    assert round(en["USD"]) == 59_270
    assert round(en["EUR"]) == 10_083
    assert round(addon) == 347


def test_bcbs279_example1_ead_is_569(example1):
    trades, v = example1
    res = S.ead(trades, v, 0.0)
    assert res.rc == pytest.approx(60.0)
    assert res.multiplier == 1.0
    assert round(res.ead) == 569


def test_bcbs279_example5_margined_interest_rate_part(example1):
    """Weekly margining: MPOR = 10 + 5 - 1 = 14 business days. TH 0, MTA 5, NICA 150,
    net collateral held 200; V = 80 for the combined netting set of Examples 1 and 3."""
    trades, _ = example1
    mpor = S.mpor_floor_business_days(remargin_days=5)
    assert mpor == 14
    mf = S.maturity_factor_margined(mpor)
    assert mf == pytest.approx(1.5 * np.sqrt(14 / 250))
    d = [round(t.effective_notional(mf)) for t in trades]
    assert d == [27_934, -12_869, -3_579]
    addon, en = S.addon_ir(trades, [mf] * 3)
    assert round(en["USD"]) == 21_039 and round(en["EUR"]) == 3_579
    assert round(addon) == 123
    margin = S.MarginTerms(threshold=0.0, mta=5.0, nica=150.0, mpor_business_days=mpor)
    assert S.replacement_cost(80.0, 200.0, margin) == 0.0


# ---- components by hand -----------------------------------------------------------------


def test_supervisory_duration():
    assert S.supervisory_duration(0.0, 10.0) == pytest.approx((1 - np.exp(-0.5)) / 0.05)
    # a started trade has S = 0
    assert S.supervisory_duration(-1.0, 5.0) == S.supervisory_duration(0.0, 5.0)
    # floored at 10 business days
    assert S.supervisory_duration(0.0, 0.01) == pytest.approx(10 / 250)
    # close to E for short trades (discounting at 5% matters little)
    assert S.supervisory_duration(0.0, 0.5) == pytest.approx(0.5, rel=0.02)


def test_maturity_factors_and_mpor_floors():
    assert S.maturity_factor_unmargined(5.0) == 1.0
    assert S.maturity_factor_unmargined(0.25) == pytest.approx(0.5)
    assert S.maturity_factor_unmargined(1 / 365) == pytest.approx(np.sqrt(10 / 250))
    assert S.maturity_factor_margined(10) == pytest.approx(1.5 * np.sqrt(10 / 250)) == 0.3
    assert S.mpor_floor_business_days(1) == 10
    assert S.mpor_floor_business_days(5) == 14
    assert S.mpor_floor_business_days(1, large_or_illiquid=True) == 20


def test_supervisory_delta():
    p, k, t, vol = 100.0, 90.0, 0.5, 0.75
    d = (np.log(p / k) + 0.5 * vol**2 * t) / (vol * np.sqrt(t))
    call = S.supervisory_delta_option(p, k, t, vol, "call", bought=True)
    put = S.supervisory_delta_option(p, k, t, vol, "put", bought=True)
    assert call == pytest.approx(norm.cdf(d))
    assert put == pytest.approx(-norm.cdf(-d))
    assert call - put == pytest.approx(1.0)  # Phi(d) + Phi(-d) = 1
    assert S.supervisory_delta_option(p, k, t, vol, "call", bought=False) == -call
    assert S.supervisory_delta_option(p, k, t, vol, "put", bought=False) == -put
    with pytest.raises(ValueError):
        S.supervisory_delta_option(-0.01, 0.01, 1.0, 0.5, "call", True)


def test_ir_bucket_edges():
    assert [S.ir_bucket(e) for e in (0.99, 1.0, 5.0, 5.0001, 30.0)] == [1, 2, 2, 3, 3]


def test_ir_aggregation_by_hand():
    one = [ir("x", 300.0, 7.0, 1.0)]
    assert S.addon_ir(one, [1.0])[1]["USD"] == pytest.approx(300.0 * S.supervisory_duration(0, 7))
    # buckets 1 and 3: cross coefficient 0.6
    trades = [ir("p", 300.0, 0.5, 1.0), ir("q", 200.0, 8.0, -1.0)]
    d1 = 300.0 * S.supervisory_duration(0, 0.5)
    d3 = -200.0 * S.supervisory_duration(0, 8.0)
    _, en = S.addon_ir(trades, [1.0, 1.0])
    assert en["USD"] == pytest.approx(np.sqrt(d1**2 + d3**2 + 0.6 * d1 * d3))
    # the no-offset formula is never below the offset formula
    rng = np.random.default_rng(3)
    for _ in range(50):
        ts = [
            ir(str(i), rng.uniform(1, 9), rng.uniform(0.1, 12), rng.choice([-1, 1]))
            for i in range(6)
        ]
        mfs = [1.0] * 6
        assert S.addon_ir(ts, mfs, offset=True)[0] <= S.addon_ir(ts, mfs, offset=False)[0] + 1e-12


def test_fx_aggregation_by_hand():
    buy = S.SACCRTrade("a", "FX", "EUR/USD", 50.0, 1.0, 1.0)
    sell = S.SACCRTrade("b", "FX", "EUR/USD", 30.0, -1.0, 2.0)
    yen = S.SACCRTrade("c", "FX", "USD/JPY", 10.0, -1.0, 1.0)
    addon, en = S.addon_fx([buy, sell, yen], [1.0, 1.0, 1.0])
    assert en == {"EUR/USD": 20.0, "USD/JPY": -10.0}
    assert addon == pytest.approx(0.04 * (20.0 + 10.0))


def test_equity_aggregation_by_hand():
    a = S.SACCRTrade("a", "EQ", "SPX", 100.0, 1.0, 1.0, equity_index=True)
    b = S.SACCRTrade("b", "EQ", "SX5E", 60.0, -1.0, 1.0, equity_index=True)
    c = S.SACCRTrade("c", "EQ", "XYZ", 40.0, 1.0, 1.0, equity_index=False)
    # one entity: the add-on is |SF x EN|
    assert S.addon_equity([b], [1.0])[0] == pytest.approx(0.20 * 60.0)
    addon, _ = S.addon_equity([a, b, c], [1.0, 1.0, 1.0])
    ea, eb, ec = 0.20 * 100.0, 0.20 * -60.0, 0.32 * 40.0
    systematic = 0.8 * ea + 0.8 * eb + 0.5 * ec
    idio = (1 - 0.64) * (ea**2 + eb**2) + (1 - 0.25) * ec**2
    assert addon == pytest.approx(np.sqrt(systematic**2 + idio))


def test_multiplier():
    assert S.multiplier(10.0, 0.0, 5.0) == 1.0
    assert S.multiplier(0.0, 0.0, 5.0) == 1.0
    assert S.multiplier(0.0, 5.0, 5.0) == pytest.approx(0.05 + 0.95 * np.exp(-5 / (2 * 0.95 * 5)))
    assert S.multiplier(-1e9, 0.0, 5.0) == pytest.approx(0.05)
    assert S.multiplier(-10.0, 0.0, 0.0) == 1.0


def test_replacement_cost():
    m = S.MarginTerms(threshold=100.0, mta=50.0, nica=30.0, mpor_business_days=10)
    assert S.replacement_cost(40.0, 0.0, None) == 40.0
    assert S.replacement_cost(-40.0, 0.0, None) == 0.0
    assert S.replacement_cost(40.0, 10.0, m) == 120.0  # TH + MTA - NICA binds
    assert S.replacement_cost(500.0, 10.0, m) == 490.0
    big_ica = S.MarginTerms(threshold=0.0, mta=0.0, nica=1_000.0, mpor_business_days=10)
    assert S.replacement_cost(40.0, 1_040.0, big_ica) == 0.0


def test_margined_ead_is_capped_at_unmargined():
    """A trade of 10 business days: unmargined MF sqrt(10/250) = 0.2 is below the margined
    1.5 sqrt(10/250) = 0.3, so the cap binds (the anomaly in the CRE52.2 FAQ)."""
    t = [S.SACCRTrade("a", "FX", "EUR/USD", 1e8, 1.0, 10 / 250)]
    margin = S.MarginTerms(0.0, 0.0, 0.0, 10)
    res = S.ead(t, 0.0, 0.0, margin)
    unmargined = S.ead(t, 0.0, 0.0, None)
    assert res.ead_uncapped == pytest.approx(1.4 * 0.04 * 1e8 * 0.3)
    assert res.ead == pytest.approx(unmargined.ead)
    assert res.ead < res.ead_uncapped


def test_alpha_and_the_asset_class_sum():
    trades = [
        ir("a", 1e8, 5.0, 1.0),
        S.SACCRTrade("b", "FX", "EUR/USD", 5e7, 1.0, 1.0),
        S.SACCRTrade("c", "EQ", "SPX", 2e7, 1.0, 1.0),
    ]
    res = S.ead(trades, 0.0)
    assert res.addon == pytest.approx(res.addon_ir + res.addon_fx + res.addon_eq)
    assert S.ead(trades, 0.0, alpha=1.0).ead == pytest.approx(res.ead / 1.4)


# ---- mapping from the engine's products ------------------------------------------------------


def test_product_mapping(committed_market):
    from ccr.curves.bootstrap import bootstrap_treasury
    from ccr.models.hull_white import HullWhite
    from ccr.models.scenario import GBMSpec
    from ccr.products.base import Market
    from ccr.products.portfolio import build_trade
    from ccr.saccr.mapping import to_saccr

    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    eq = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
    fx = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
    corr = np.eye(3)
    market = Market(HullWhite(0.03, 0.01, curve), fx, eq, corr)
    payer = to_saccr(
        build_trade(
            {
                "id": "p",
                "type": "irs",
                "side": "payer",
                "notional": 1e8,
                "tenor": "5Y",
                "fixed_rate": "par",
            },
            vd,
            market,
        ),
        market,
    )  # noqa: E501
    recv = to_saccr(
        build_trade(
            {
                "id": "r",
                "type": "irs",
                "side": "receiver",
                "notional": 1e8,
                "tenor": "5Y",
                "fixed_rate": "par",
            },
            vd,
            market,
        ),
        market,
    )  # noqa: E501
    assert (payer.delta, recv.delta) == (1.0, -1.0)
    assert payer.start == 0.0 and payer.end == pytest.approx(5.0, abs=0.01)
    fwd = build_trade(
        {
            "id": "f",
            "type": "fx_forward",
            "side": "sell_eur",
            "notional_usd": 3e7,
            "tenor": "2Y",
            "strike": "forward",
        },
        vd,
        market,
    )  # noqa: E501
    f = to_saccr(fwd, market)
    assert f.delta == -1.0 and f.notional == pytest.approx(fwd.notional_eur * fx.spot)
    opt = build_trade(
        {
            "id": "o",
            "type": "equity_option",
            "option": "call",
            "position": "long",
            "notional_usd": 2e7,
            "tenor": "6M",
            "strike_pct_spot": 100,
        },
        vd,
        market,
    )  # noqa: E501
    o = to_saccr(opt, market)
    assert o.notional == pytest.approx(2e7)
    # ATM spot strike, forward above spot (r > q): delta above the zero-rate value
    d0 = norm.cdf(0.5 * 0.75 * np.sqrt(opt.expiry))
    assert d0 < o.delta < 1.0
    assert o.sf == 0.20


def test_ir_netting_never_exceeds_trades_alone():
    """Over random books of swaps, the hedging set add-on is at most the sum of the trades'
    standalone add-ons (the bucket formula's cross terms are below 2), and the no-offset
    formula is at least the offset formula."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        n = int(rng.integers(2, 8))
        trades = [
            ir(str(i), float(rng.uniform(1e6, 1e8)), float(rng.uniform(0.1, 30)), float(s))
            for i, s in enumerate(rng.choice([-1.0, 1.0], n))
        ]
        mfs = [S.maturity_factor_unmargined(t.maturity) for t in trades]
        netted, _ = S.addon_ir(trades, mfs)
        no_offset, _ = S.addon_ir(trades, mfs, offset=False)
        alone = sum(S.addon_ir([t], [m])[0] for t, m in zip(trades, mfs, strict=True))
        assert netted <= no_offset * (1 + 1e-12)
        assert no_offset <= alone * (1 + 1e-12)
