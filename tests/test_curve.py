"""Yield curve: bootstrap correctness, curve identities, bumps and DV01."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ccr.curves.bootstrap import bill_df, bill_yield, bootstrap_treasury, par_yield_from_dfs
from ccr.curves.curve import DiscountCurve, key_rate_weights
from ccr.curves.risk import (
    cashflow_dv01,
    cashflow_pv,
    dv01,
    fixed_leg_annuity,
    key_rate_dv01,
    par_swap_rate,
)
from ccr.dates import add_months, year_fraction

VAL = pd.Timestamp("2026-11-23")
INTERPS = ["log_linear", "cubic_zero"]
CMT = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def nelson_siegel(t, b0=0.05, b1=-0.01, b2=0.02, tau=2.0):
    """Continuously compounded zero rate of a smooth, humped reference curve."""
    t = np.maximum(np.asarray(t, float), 1e-8)
    x = t / tau
    f1 = (1 - np.exp(-x)) / x
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x))


def true_df(t):
    return np.exp(-nelson_siegel(t) * np.asarray(t, float))


def quotes_from_true_curve(tenors: list[str]) -> dict[str, float]:
    """CMT-style quotes implied by the reference curve: BEY for bills, par yields for bonds."""
    out = {}
    for k in tenors:
        m = int(k[:-1]) * (12 if k.endswith("Y") else 1)
        t = year_fraction(VAL, add_months(VAL, m))
        if m <= 12:
            out[k] = bill_yield(float(true_df(t)), t)
        else:
            ts = [year_fraction(VAL, add_months(VAL, 6 * j)) for j in range(1, m // 6 + 1)]
            out[k] = par_yield_from_dfs(true_df(np.array(ts)))
    return out


@pytest.fixture(scope="module")
def real(committed_market):
    md, vd = committed_market
    return bootstrap_treasury(vd, md.cmt_par_yields(vd))


# ---- bill formulas -----------------------------------------------------------------------


def treasury_investment_rate(price: float, days: int) -> float:
    """Reference formula as printed in 31 CFR 356 Appendix B (price per 100)."""
    if days <= 182:
        return (100 - price) / price * 365 / days
    a = days / 365
    return (-2 * a + 2 * np.sqrt(a**2 - (2 * a - 1) * (1 - 100 / price))) / (2 * a - 1)


@pytest.mark.parametrize(("price", "days"), [(99.65, 28), (98.9, 91), (97.8, 182), (95.6, 364)])
def test_bill_yield_matches_treasury_formula(price, days):
    assert bill_yield(price / 100, days / 365) == pytest.approx(
        treasury_investment_rate(price, days), abs=1e-12
    )


def test_bill_formula_continuity_and_one_year_limit():
    y = 0.045
    assert bill_df(y, 0.5) == pytest.approx(1 / (1 + y / 2))
    assert bill_df(y, 0.5 + 1e-9) == pytest.approx(bill_df(y, 0.5), abs=1e-9)
    assert bill_df(y, 1.0) == pytest.approx((1 + y / 2) ** -2)
    for t in [0.08, 0.25, 0.5, 0.75, 1.0]:
        assert bill_yield(bill_df(y, t), t) == pytest.approx(y, abs=1e-13)


# ---- bootstrap ---------------------------------------------------------------------------


@pytest.mark.parametrize("interp", INTERPS)
def test_exact_recovery_when_every_grid_par_yield_is_quoted(interp):
    # quote every semiannual par yield, so no par-yield interpolation is needed:
    # the bootstrap must then recover the reference discount factors exactly
    tenors = ["1M", "3M", "6M", "1Y"] + [f"{6 * k}M" for k in range(3, 61)]
    res = bootstrap_treasury(VAL, quotes_from_true_curve(tenors), interp)
    t = res.curve.knot_times
    np.testing.assert_allclose(res.curve.knot_dfs, true_df(t), rtol=0, atol=1e-13)


def test_recovery_from_cmt_tenors_only_is_close():
    # With only the 11 CMT tenors, par yields between tenors are interpolated linearly.
    # The reference curve is strongly concave between 3Y and 5Y, where linear interpolation
    # understates the par yield; the zero-rate error peaks at about 2.5 bp at 4Y.
    res = bootstrap_treasury(VAL, quotes_from_true_curve(CMT))
    t = res.curve.knot_times
    err_bp = 1e4 * np.abs(res.curve.knot_zeros - nelson_siegel(t))
    assert err_bp.max() < 3.0
    # bills are zero-coupon, so their knots are recovered exactly
    assert err_bp[:4].max() < 1e-8


@pytest.mark.parametrize("interp", INTERPS)
def test_real_inputs_reprice_within_0_1bp(committed_market, interp):
    md, vd = committed_market
    res = bootstrap_treasury(vd, md.cmt_par_yields(vd), interp)
    assert len(res.repricing) == 11
    assert res.max_abs_error_bp < 0.1
    assert res.max_abs_grid_error_bp < 0.1  # interpolated semiannual par bonds too
    assert res.repricing["price_error_per_100"].abs().max() < 1e-8


def test_pchip_par_interpolation_reprices_and_does_not_overshoot(committed_market):
    md, vd = committed_market
    res = bootstrap_treasury(vd, md.cmt_par_yields(vd), par_interpolation="pchip")
    assert res.max_abs_error_bp < 0.1
    assert res.max_abs_grid_error_bp < 0.1
    # every interpolated par yield lies between the quoted yields on either side
    g = res.grid
    quoted = g[g["source"] == "market"]
    for _, r in g[g["source"] == "interpolated"].iterrows():
        lo = quoted[quoted["t"] < r["t"]]["par_yield_pct"]
        hi = quoted[quoted["t"] > r["t"]]["par_yield_pct"]
        if len(lo) and len(hi):
            pair = (lo.iloc[-1], hi.iloc[0])
            assert min(pair) - 1e-12 <= r["par_yield_pct"] <= max(pair) + 1e-12
    with pytest.raises(ValueError, match="par interpolation"):
        bootstrap_treasury(vd, md.cmt_par_yields(vd), par_interpolation="cubic")


def test_pchip_par_removes_the_20y_forward_jump(committed_market):
    # linear par interpolation kinks the par curve at 20Y (the 20Y yield is above the 30Y),
    # which the bootstrap turns into a jump in forwards; PCHIP has no kink at the tenors
    md, vd = committed_market
    t = [year_fraction(vd, add_months(vd, m)) for m in (234, 240, 246)]  # 19.5Y, 20Y, 20.5Y

    def jump(par_interpolation):
        c = bootstrap_treasury(vd, md.cmt_par_yields(vd), par_interpolation=par_interpolation)
        return float(c.curve.fwd(t[0], t[1]) - c.curve.fwd(t[1], t[2]))

    assert jump("linear") > 0.01  # more than 100 bp
    assert abs(jump("pchip")) < 0.001  # less than 10 bp


def test_bootstrap_rejects_missing_short_bills():
    q = quotes_from_true_curve(CMT)
    del q["6M"]
    with pytest.raises(ValueError, match="6M"):
        bootstrap_treasury(VAL, q)


# ---- curve identities --------------------------------------------------------------------


@pytest.mark.parametrize("interp", INTERPS)
def test_df_at_zero_is_one(real, interp):
    c = real.curve.with_interpolation(interp)
    assert c.df(0.0) == 1.0


@pytest.mark.parametrize("interp", INTERPS)
def test_dfs_decrease_when_rates_positive(real, interp):
    c = real.curve.with_interpolation(interp)
    t = np.linspace(0.0, 40.0, 4001)
    assert np.all(c.inst_fwd(t[1:]) > 0)
    assert np.all(np.diff(c.df(t)) < 0)


@pytest.mark.parametrize("interp", INTERPS)
def test_zero_df_round_trip(real, interp):
    c = real.curve.with_interpolation(interp)
    t = np.random.default_rng(0).uniform(0.01, 35, 500)
    np.testing.assert_allclose(np.exp(-c.zero(t) * t), c.df(t), rtol=1e-14)
    # a curve built from its own discount factors reproduces its zero rates
    c2 = DiscountCurve(np.sort(t), c.df(np.sort(t)), "log_linear")
    np.testing.assert_allclose(c2.zero(np.sort(t)), c.zero(np.sort(t)), rtol=1e-12)


@pytest.mark.parametrize("interp", INTERPS)
def test_knots_are_honoured(real, interp):
    c = real.curve.with_interpolation(interp)
    np.testing.assert_allclose(c.df(c.knot_times), c.knot_dfs, rtol=1e-14)


@pytest.mark.parametrize("interp", INTERPS)
def test_forward_rates_consistent_with_dfs(real, interp):
    c = real.curve.with_interpolation(interp)
    t1 = np.array([0.1, 1.3, 4.0, 9.9, 25.0])
    t2 = t1 + np.array([0.25, 0.5, 1.0, 5.0, 10.0])
    np.testing.assert_allclose(c.df(t2), c.df(t1) * np.exp(-c.fwd(t1, t2) * (t2 - t1)), rtol=1e-14)
    # integral of the instantaneous forward equals ln(P(t1) / P(t2)); integrate piece by
    # piece between knots, where f is constant (log-linear) or a cubic polynomial (spline),
    # so 5-point Gauss-Legendre is exact
    x, w = np.polynomial.legendre.leggauss(5)
    for a, b in zip(t1, t2, strict=True):
        cuts = np.unique(np.r_[a, c.knot_times[(c.knot_times > a) & (c.knot_times < b)], b])
        integral = 0.0
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            s = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
            integral += 0.5 * (hi - lo) * np.sum(w * c.inst_fwd(s))
        assert integral == pytest.approx(np.log(c.df(a) / c.df(b)), rel=1e-12)


def test_log_linear_forwards_are_flat_between_knots(real):
    c = real.curve
    k = c.knot_times
    mid = 0.5 * (k[10] + k[11])
    assert c.inst_fwd(mid) == pytest.approx(c.fwd(k[10], k[11]), rel=1e-12)


def test_invalid_knots_raise():
    with pytest.raises(ValueError):
        DiscountCurve([1.0, 0.5], [0.97, 0.98])
    with pytest.raises(ValueError):
        DiscountCurve([0.5, 1.0], [0.98, -0.1])
    with pytest.raises(ValueError):
        DiscountCurve([0.5, 1.0], [0.98, 0.95], "linear_zero")


# ---- bumps -------------------------------------------------------------------------------


@pytest.mark.parametrize("interp", INTERPS)
def test_parallel_shift_moves_every_zero_rate_equally(real, interp):
    c = real.curve.with_interpolation(interp)
    t = np.linspace(0.01, 40, 2000)  # includes extrapolation beyond 30Y
    np.testing.assert_allclose(c.shift(25).zero(t) - c.zero(t), 25e-4, atol=1e-13)


def test_key_rate_weights_shape_and_partition_of_unity():
    keys = (2.0, 5.0, 10.0, 30.0)
    assert key_rate_weights(5.0, 5.0, keys) == 1.0
    assert key_rate_weights(3.5, 5.0, keys) == pytest.approx(0.5)
    assert key_rate_weights(7.5, 5.0, keys) == pytest.approx(0.5)
    assert key_rate_weights(2.0, 5.0, keys) == 0.0
    assert key_rate_weights(1.0, 2.0, keys) == 1.0  # flat below the first key
    assert key_rate_weights(40.0, 30.0, keys) == 1.0  # flat above the last key
    t = np.linspace(0, 40, 801)
    total = sum(key_rate_weights(t, k, keys) for k in keys)
    np.testing.assert_allclose(total, 1.0)


def test_key_rate_bumps_add_up_to_parallel(real):
    c = real.curve
    t = np.linspace(0.05, 35, 1500)
    total = sum(c.key_rate_bump(k, 1.0).zero(t) - c.zero(t) for k in (2, 5, 10, 30))
    np.testing.assert_allclose(total, c.shift(1.0).zero(t) - c.zero(t), atol=1e-14)


# ---- DV01 and par swap rates -------------------------------------------------------------


def par_bond_cashflows(curve_val: pd.Timestamp, years: int, coupon: float, notional: float):
    dates = [add_months(curve_val, 6 * j) for j in range(1, 2 * years + 1)]
    t = np.array([year_fraction(curve_val, d) for d in dates])
    cf = np.full(len(t), 0.5 * coupon * notional)
    cf[-1] += notional
    return t, cf


@pytest.mark.parametrize("years", [2, 5, 10, 30])
def test_dv01_finite_difference_matches_analytic(real, years):
    c = real.curve
    coupon = float(real.repricing.set_index("tenor").loc[f"{years}Y", "market_yield_pct"]) / 100
    t, cf = par_bond_cashflows(real.valuation_date, years, coupon, 1_000_000)
    assert cashflow_pv(c, t, cf) == pytest.approx(1_000_000, rel=1e-12)  # par bond
    fd = dv01(lambda cv: cashflow_pv(cv, t, cf), c)
    an = cashflow_dv01(c, t, cf)
    assert fd < 0  # long bond loses value when rates rise
    assert fd == pytest.approx(an, rel=1e-6)


def test_key_rate_dv01_sums_to_parallel_and_loads_on_right_bucket(real):
    c = real.curve
    t, cf = par_bond_cashflows(real.valuation_date, 10, 0.0492, 1_000_000)
    pv = lambda cv: cashflow_pv(cv, t, cf)  # noqa: E731
    kr = key_rate_dv01(pv, c)
    assert sum(kr.values()) == pytest.approx(dv01(pv, c), rel=1e-6)
    assert max(kr, key=lambda k: abs(kr[k])) == 10.0
    # the last cash flow is at t = 10.008 (ACT/365F), just past the 10Y key, so the 30Y key
    # carries a weight of 0.0004 on it: tiny but not zero
    assert abs(kr[30.0]) < 1e-3 * abs(kr[10.0])
    assert kr[2.0] < 0 and kr[5.0] < 0  # coupons load on the shorter keys


def test_par_swap_rate_identities(real):
    c, v = real.curve, real.valuation_date
    # with 30/360 semiannual accruals from the 23rd every period is exactly 0.5, so the
    # par swap rate equals the par bond yield the bootstrap was fitted to
    for k in ["2Y", "5Y", "10Y", "30Y"]:
        yrs = int(k[:-1])
        s = par_swap_rate(c, v, v, add_months(v, 12 * yrs))
        mkt = real.repricing.set_index("tenor").loc[k, "market_yield_pct"] / 100
        assert s == pytest.approx(mkt, abs=1e-12)
    # forward-starting swap: A(0,10) S(0,10) = A(0,5) S(0,5) + A(5,10) S(5,10)
    t5, t10 = add_months(v, 60), add_months(v, 120)
    lhs = fixed_leg_annuity(c, v, v, t10) * par_swap_rate(c, v, v, t10)
    rhs = fixed_leg_annuity(c, v, v, t5) * par_swap_rate(c, v, v, t5) + fixed_leg_annuity(
        c, v, t5, t10
    ) * par_swap_rate(c, v, t5, t10)
    assert lhs == pytest.approx(rhs, rel=1e-13)
