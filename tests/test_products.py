"""Products: analytic identities, pathwise pricing vs Monte Carlo, the portfolio file."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ccr.config import resolve_path
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.curves.curve import BP
from ccr.curves.risk import dv01
from ccr.dates import add_months
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, mc_mean_se, simulate, time_grid
from ccr.products.base import Market, mc_price_t0, value_process_check
from ccr.products.equity_option import (
    EquityOption,
    black_scholes,
    forward_total_variance,
)
from ccr.products.fx_forward import FXForward, fx_forward_rate
from ccr.products.portfolio import build_trade, load_portfolio, longest_tenor_years
from ccr.products.swap import InterestRateSwap

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
N = 20_000


@pytest.fixture(scope="module")
def vd(committed_market):
    return committed_market[1]


@pytest.fixture(scope="module")
def market(committed_market):
    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    return Market(HullWhite(a=0.03, sigma=0.01, curve=curve), FX, EQ, CORR)


@pytest.fixture(scope="module")
def trades(market, vd):
    """One of each product, including off-market and forward-starting cases."""
    specs = [
        {"id": "par5", "type": "irs", "side": "payer", "notional": 1e8, "tenor": "5Y"},
        {
            "id": "off3",
            "type": "irs",
            "side": "receiver",
            "notional": 5e7,
            "tenor": "3Y",
            "fixed_rate": 0.03,
        },
        {"id": "fx1", "type": "fx_forward", "side": "buy_eur", "notional_usd": 5e7, "tenor": "1Y"},
        {
            "id": "fx2",
            "type": "fx_forward",
            "side": "sell_eur",
            "notional_usd": 3e7,
            "tenor": "2Y",
            "strike": 1.05,
        },
        {
            "id": "call",
            "type": "equity_option",
            "option": "call",
            "position": "long",
            "notional_usd": 2e7,
            "tenor": "6M",
        },
        {
            "id": "put",
            "type": "equity_option",
            "option": "put",
            "position": "short",
            "notional_usd": 2e7,
            "tenor": "1Y",
            "strike_pct_spot": 90,
        },
    ]
    out = {s["id"]: build_trade(s, vd, market) for s in specs}
    out["fwd_start"] = InterestRateSwap.from_dates(
        "fwd_start",
        "payer",
        4e7,
        vd,
        add_months(vd, 6),
        add_months(vd, 30),
        curve=market.curve,
    )
    return out


def grid_for(trades, horizon):
    events = np.unique(np.concatenate([t.event_times() for t in trades]))
    return time_grid(horizon, 0.25, extra=list(events))


@pytest.fixture(scope="module")
def sc(market, trades):
    g = grid_for(trades.values(), max(t.maturity for t in trades.values()))
    return simulate(market.model, FX, EQ, CORR, g, N, seed=21)


# ---- swaps -------------------------------------------------------------------------------


def test_par_swap_is_worth_zero_at_inception(trades, market, sc):
    s = trades["par5"]
    assert abs(s.price_t0(market)) < 1e-6 * s.notional
    assert s.par_rate(market) == pytest.approx(s.fixed_rate, abs=1e-15)
    # pathwise price at t = 0 (x = 0) is the analytic price
    np.testing.assert_allclose(s.price(0.0, sc), s.price_t0(market), atol=1e-6)


@pytest.mark.parametrize("tenor", ["2Y", "3Y", "5Y", "7Y", "10Y"])
def test_par_swap_rate_equals_the_treasury_par_yield(committed_market, market, vd, tenor):
    # single curve, spot start, semiannual 30/360 accruals of exactly 0.5: the fixed leg
    # annuity is the par bond's, so the par swap rate is the CMT yield the curve reprices
    md, _ = committed_market
    cmt = md.cmt_par_yields(vd)
    s = build_trade(
        {"id": "s", "type": "irs", "side": "payer", "notional": 1e6, "tenor": tenor}, vd, market
    )
    assert np.allclose(s.fixed_accruals, 0.5)
    assert s.fixed_rate == pytest.approx(cmt[tenor], abs=1e-12)


def test_swap_value_is_linear_in_the_fixed_rate(trades, market, vd):
    s = trades["off3"]
    ann = float(np.sum(s.fixed_accruals * market.curve.df(s.fixed_times)))
    expected = -s.notional * (s.par_rate(market) - s.fixed_rate) * ann  # receiver
    assert s.price_t0(market) == pytest.approx(expected, rel=1e-12)
    payer = InterestRateSwap.from_dates(
        "p", "payer", s.notional, vd, vd, add_months(vd, 36), fixed_rate=0.03
    )
    assert payer.price_t0(market) == pytest.approx(-s.price_t0(market), rel=1e-12)


def test_swap_dv01_matches_analytic_zero_rate_derivative(trades, market):
    s = trades["par5"]
    c = market.curve

    def pv(curve):
        return s.price_t0(market.with_curve(curve))

    # d/dz of [P(T0) - P(Tn) - K sum tau P(Ti)] with dP(t)/dz = -t P(t)
    tf = s.fixed_times
    analytic = (
        s.notional
        * BP
        * (
            -s.start_time * float(c.df(s.start_time))
            + s.maturity * float(c.df(s.maturity))
            + s.fixed_rate * float(np.sum(s.fixed_accruals * tf * c.df(tf)))
        )
    )
    assert dv01(pv, c) == pytest.approx(analytic, rel=1e-6)
    assert analytic > 0  # payer gains when rates rise


def test_swap_value_on_a_reset_date_uses_the_new_fixing(trades, sc):
    # on a floating payment date the next period fixes at t, so the floating leg is
    # N (1 - P(t, T_end)) on every path
    s = trades["par5"]
    t = float(s.float_pay_times[5])
    i = sc.index(t)
    live = s.fixed_times > t + 1e-8
    p_fix = sc.zcb(i, s.fixed_times[live])
    expected = s.notional * (
        (1 - sc.zcb(i, np.array([s.maturity]))[:, 0])
        - s.fixed_rate * p_fix @ s.fixed_accruals[live]
    )
    np.testing.assert_allclose(s.price(t, sc), expected, rtol=1e-12, atol=1e-6)


def test_swap_value_is_zero_from_maturity_and_off_grid_times_raise(trades, sc):
    s = trades["par5"]
    assert np.all(s.price(s.maturity, sc) == 0)
    assert np.all(s.values(sc)[:, sc.times >= s.maturity - 1e-8] == 0)
    with pytest.raises(ValueError, match="not on the simulation grid"):
        s.price(s.maturity / 3 + 1e-4, sc)


def test_swap_rejects_bad_terms(vd):
    with pytest.raises(ValueError, match="side"):
        InterestRateSwap.from_dates("x", "long", 1e6, vd, vd, add_months(vd, 24), 0.04)
    with pytest.raises(ValueError, match="before the valuation date"):
        InterestRateSwap.from_dates(
            "x", "payer", 1e6, vd, add_months(vd, -3), add_months(vd, 24), 0.04
        )


# ---- FX forwards -------------------------------------------------------------------------


def test_fx_forward_at_the_forward_rate_is_worth_zero(trades, market):
    f = trades["fx1"]
    assert f.strike == pytest.approx(fx_forward_rate(market, f.expiry), rel=1e-15)
    assert abs(f.price_t0(market)) < 1e-9 * f.notional_eur
    assert f.notional_eur * f.strike == pytest.approx(5e7)  # USD leg = notional_usd


def test_fx_forward_buy_and_sell_offset(market):
    buy = FXForward("b", "buy_eur", 1e7, 1.05, 2.0)
    sell = FXForward("s", "sell_eur", 1e7, 1.05, 2.0)
    assert buy.price_t0(market) == pytest.approx(-sell.price_t0(market), rel=1e-15)
    # off-market: value is N P(0,T) (F - K)
    fwd = fx_forward_rate(market, 2.0)
    assert buy.price_t0(market) == pytest.approx(
        1e7 * float(market.curve.df(2.0)) * (fwd - 1.05), rel=1e-12
    )


# ---- equity options ----------------------------------------------------------------------


def test_black_scholes_textbook_values():
    # Hull, Options, Futures and Other Derivatives, Black-Scholes worked example:
    # S = 42, K = 40, r = 10%, sigma = 20%, T = 0.5 -> c = 4.76, p = 0.81
    assert black_scholes(42, 40, 0.5, 0.10, 0.0, 0.20, "call") == pytest.approx(4.7594, abs=5e-5)
    assert black_scholes(42, 40, 0.5, 0.10, 0.0, 0.20, "put") == pytest.approx(0.8086, abs=5e-5)


def test_put_call_parity_on_every_path(market, sc):
    T = 1.0
    i = int(np.searchsorted(sc.times, 0.4))  # a grid time before expiry
    t = float(sc.times[i])
    call = EquityOption("c", "call", 100.0, 650.0, T)
    put = EquityOption("p", "put", 100.0, 650.0, T)
    p_tT = sc.zcb(i, np.array([T]))[:, 0]
    fwd_value = 100.0 * (sc.equity[:, i] * np.exp(-EQ.carry * (T - t)) - 650.0 * p_tT)
    np.testing.assert_allclose(call.price(t, sc) - put.price(t, sc), fwd_value, rtol=1e-10)
    lhs = call.price_t0(market) - put.price_t0(market)
    rhs = 100.0 * (EQ.spot * np.exp(-EQ.carry * T) - 650.0 * float(market.curve.df(T)))
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_forward_variance_matches_quadrature(market):
    # v^2 = int_t^T (s_eq^2 + s^2 B(T-u)^2 + 2 rho s_eq s B(T-u)) du
    m = market.model
    rho = market.rho("equity", "rates")
    t, T = 0.3, 1.7
    x, w = np.polynomial.legendre.leggauss(40)
    u = 0.5 * (T - t) * x + 0.5 * (T + t)
    b = m.B(T - u)
    integrand = EQ.vol**2 + m.sigma**2 * b**2 + 2 * rho * EQ.vol * m.sigma * b
    num = 0.5 * (T - t) * np.sum(w * integrand)
    assert forward_total_variance(EQ.vol, rho, m, t, T) == pytest.approx(num, rel=1e-12)


def test_option_reduces_to_black_scholes_without_rate_vol(market):
    m0 = Market(HullWhite(0.03, 0.0, market.curve), FX, EQ, CORR)
    T = 0.75
    opt = EquityOption("c", "call", 1.0, 720.0, T)
    r = float(market.curve.zero(T))
    expected = black_scholes(EQ.spot, 720.0, T, r, EQ.carry, EQ.vol, "call")
    assert opt.price_t0(m0) == pytest.approx(expected, rel=1e-12)


# ---- Monte Carlo against analytic --------------------------------------------------------


@pytest.mark.parametrize("tid", ["par5", "off3", "fwd_start", "fx1", "fx2", "call", "put"])
def test_mc_time0_value_matches_analytic_within_3se(trades, market, sc, tid):
    tr = trades[tid]
    mean, se = mc_price_t0(tr, sc)
    assert abs(mean - tr.price_t0(market)) < 3 * se, (mean, tr.price_t0(market), se)


@pytest.mark.parametrize("tid", ["par5", "off3", "fwd_start", "fx1", "fx2", "call", "put"])
def test_value_process_is_a_martingale(trades, sc, tid):
    # E[D(0,t) V(t) + discounted cash flows paid by t] = V(0), checked at six times
    vp = value_process_check(trades[tid], sc)
    tr = trades[tid]
    idx = np.unique(np.searchsorted(sc.times, np.linspace(0.05, tr.maturity, 6)))
    idx = idx[idx < len(sc.times)]
    assert vp["z"].iloc[idx].abs().max() < 3.0, vp.iloc[idx]


def test_zero_volatility_price_and_cashflows_agree_exactly(market, trades):
    # with no randomness, D(0,t) V(t) + discounted cash flows paid by t must equal V(0)
    # on every path at every time: a noise-free check that price, cash flows and the
    # analytic value are the same model
    m0 = Market(
        HullWhite(0.03, 0.0, market.curve),
        GBMSpec(FX.spot, 0.0, FX.carry),
        GBMSpec(EQ.spot, 0.0, EQ.carry),
        CORR,
    )
    tr = list(trades.values())
    g = grid_for(tr, max(t.maturity for t in tr))
    s0 = simulate(m0.model, m0.fx, m0.eq, CORR, g, 2, seed=0)
    disc = s0.discount()
    for t in tr:
        gains = disc * t.values(s0) + np.cumsum(disc * t.cashflows(s0), axis=1)
        atol = 1e-10 * float(t.terms()["notional_usd"])  # 0.01 USD per 100mm
        np.testing.assert_allclose(gains, t.price_t0(m0), rtol=0, atol=atol, err_msg=t.trade_id)


def test_discounted_swap_cashflows_per_period(trades, sc):
    # E[D(0, T_j) tau_j L_j] = P(0, T_{j-1}) - P(0, T_j) for each floating period
    s = trades["par5"]
    disc = sc.discount()
    curve = sc.model.curve
    for j in [0, 7, 19]:
        i = sc.index(float(s.float_pay_times[j]))
        mean, se = mc_mean_se(disc[:, i] * s.float_accruals[j] * s.fixing(j, sc))
        exact = float(curve.df(s.float_reset_times[j]) - curve.df(s.float_pay_times[j]))
        assert abs(mean - exact) < 3 * se


# ---- portfolio file ----------------------------------------------------------------------


def test_portfolio_file_builds_the_specified_trades(base_cfg, market, vd):
    pf = load_portfolio(resolve_path(base_cfg, "portfolio"), vd, market)
    assert set(pf.netting_sets) == {"A", "B"}
    a, b = pf.netting_sets["A"], pf.netting_sets["B"]
    assert [t.trade_id for t in a.trades] == ["A1", "A2", "A3", "A4", "A5"]
    assert a.csa == "vm_two_way" and b.csa == "none"
    assert a.credit_spread == "spread_bbb" and b.credit_spread == "spread_a"
    table = pf.trade_table(market)
    swaps = table[table["type"] == "irs"]
    assert (swaps["pv_t0"].abs() < 1e-6 * swaps["notional_usd"]).all()  # all at par
    fx = table[table["type"] == "fx_forward"]
    assert (fx["pv_t0"].abs() < 1e-3).all()
    opt = a.trades[4]
    assert opt.quantity * EQ.spot == pytest.approx(2e7) and opt.strike == EQ.spot
    assert pf.maturity == pytest.approx(10.0082, abs=1e-4)  # 10Y swap, 3,653 days
    assert longest_tenor_years(resolve_path(base_cfg, "portfolio")) == 10.0
    assert a.gross_notional() == pytest.approx(2.95e8)


def test_portfolio_rejects_duplicates_and_unknown_types(tmp_path, market, vd):
    p = tmp_path / "pf.yaml"
    p.write_text(
        "netting_sets:\n  X:\n    counterparty: X\n    credit_spread: spread_a\n    trades:\n"
        "      - {id: T1, type: irs, side: payer, notional: 1e6, tenor: 2Y}\n"
        "      - {id: T1, type: irs, side: payer, notional: 1e6, tenor: 3Y}\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_portfolio(p, vd, market)
    with pytest.raises(ValueError, match="unknown trade type"):
        build_trade({"id": "Z", "type": "cds", "tenor": "1Y"}, vd, market)


def test_trade_table_has_terms(base_cfg, market, vd):
    pf = load_portfolio(resolve_path(base_cfg, "portfolio"), vd, market)
    t = pf.trade_table(market)
    assert isinstance(t, pd.DataFrame) and len(t) == 7
    assert {"trade_id", "type", "side", "notional_usd", "strike", "pv_t0"} <= set(t.columns)
