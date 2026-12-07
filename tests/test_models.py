"""Risk factor models: Hull-White identities, exact simulation, martingales, correlation."""

from __future__ import annotations

import numpy as np
import pytest

from ccr.curves.bootstrap import bootstrap_treasury
from ccr.models.checks import lognormal_martingale_table, martingale_table
from ccr.models.hull_white import HullWhite, _g
from ccr.models.scenario import (
    GBMSpec,
    check_correlation,
    mc_mean_se,
    simulate,
    time_grid,
)

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
GRID = time_grid(10.0)
N = 20_000


@pytest.fixture(scope="module")
def curve(committed_market):
    md, vd = committed_market
    return bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve


@pytest.fixture(scope="module")
def hw(curve):
    return HullWhite(a=0.03, sigma=0.01, curve=curve)


@pytest.fixture(scope="module")
def sc(hw):
    return simulate(hw, FX, EQ, CORR, GRID, N, seed=11, keep_shocks=True)


# ---- analytic identities -----------------------------------------------------------------


def test_zcb_boundary_values(hw):
    x = np.array([-0.02, 0.0, 0.03])
    np.testing.assert_allclose(hw.zcb(2.0, np.array([2.0]), x)[:, 0], 1.0, rtol=1e-14)
    T = np.array([0.5, 1.0, 5.0, 10.0, 30.0])
    np.testing.assert_allclose(hw.zcb(0.0, T, np.array([0.0]))[0], hw.curve.df(T), rtol=1e-14)


@pytest.mark.parametrize("t", [0.37, 2.2, 7.9])
def test_zcb_matches_textbook_short_rate_form(hw, t):
    # P = A(t,T) exp(-B r) with r = x + phi(t) must equal the x-form used in the engine
    x = np.random.default_rng(0).normal(0, 0.02, 50)
    T = t + np.array([0.1, 0.5, 1.0, 3.0, 10.0, 20.0])
    np.testing.assert_allclose(
        hw.zcb(t, T, x), hw.zcb_from_short_rate(t, T, hw.short_rate(t, x)), rtol=1e-12
    )


def test_step_moments_compose_to_unconditional_moments(hw):
    # propagate the (x, I) covariance through the exact one-step transitions; the result
    # must equal the closed-form unconditional moments at every grid time
    cov = np.zeros((2, 2))
    for t0, t1 in zip(GRID[:-1], GRID[1:], strict=True):
        m = hw.step(t1 - t0)
        M = np.array([[m.decay, 0.0], [m.b, 1.0]])
        Q = np.array([[m.var_x, m.cov], [m.cov, m.var_i]])
        cov = M @ cov @ M.T + Q
        expected = np.array(
            [[hw.var_x(t1), hw.cov_x_i(t1)], [hw.cov_x_i(t1), hw.V(0.0, t1)]], dtype=float
        )
        np.testing.assert_allclose(cov, expected, rtol=1e-12)


def test_small_mean_reversion_is_numerically_stable(curve):
    m = HullWhite(a=1e-6, sigma=0.01, curve=curve)
    dt = 7 / 365
    # limits as a -> 0: B -> tau, V(0, tau) -> sigma^2 tau^3 / 3
    assert m.B(dt) == pytest.approx(dt, rel=1e-6)
    assert m.V(0.0, dt) == pytest.approx(0.01**2 * dt**3 / 3, rel=1e-6)


@pytest.mark.parametrize("u", [1e-6, 1e-3, 0.1, 0.2499999, 0.2500001, 0.5, 3.0])
def test_variance_function_matches_high_precision_reference(u):
    # g(u) = u - 2(1 - e^-u) + (1 - e^-2u)/2 computed with 60 significant digits
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    d = Decimal(repr(u))
    exact = float(d - 2 * (1 - (-d).exp()) + (1 - (-2 * d).exp()) / 2)
    assert float(_g(u)) == pytest.approx(exact, rel=1e-13)


def test_integral_of_phi_matches_quadrature(hw):
    # the closed form int phi = -ln P(0,t) + V(0,t)/2 vs Gauss-Legendre on each knot
    # segment (f(0,s) is piecewise flat, the convexity term is smooth)
    x, w = np.polynomial.legendre.leggauss(12)
    for a, b in [(0.0, 0.3), (0.7, 2.6), (3.0, 9.9)]:
        k = hw.curve.knot_times
        cuts = np.unique(np.r_[a, k[(k > a) & (k < b)], b])
        num = 0.0
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            s = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
            num += 0.5 * (hi - lo) * np.sum(w * hw.phi(s))
        assert float(hw.integral_phi(a, b)) == pytest.approx(num, rel=1e-10)


def test_zero_vol_limit_is_deterministic(curve):
    m = HullWhite(a=0.05, sigma=0.0, curve=curve)
    fx0 = GBMSpec(FX.spot, 0.0, FX.carry)
    eq0 = GBMSpec(EQ.spot, 0.0, EQ.carry)
    s = simulate(m, fx0, eq0, CORR, GRID, 4, seed=1)
    p = np.asarray(curve.df(GRID))
    np.testing.assert_allclose(s.discount(), np.broadcast_to(p, (4, len(GRID))), rtol=1e-12)
    np.testing.assert_allclose(s.fx[0], FX.spot * np.exp(-FX.carry * GRID) / p, rtol=1e-12)
    T = np.array([12.0, 20.0])
    np.testing.assert_allclose(s.zcb(30, T)[0], curve.df(T) / curve.df(GRID[30]), rtol=1e-12)


def test_invalid_parameters_raise(curve):
    with pytest.raises(ValueError):
        HullWhite(a=0.0, sigma=0.01, curve=curve)
    with pytest.raises(ValueError):
        HullWhite(a=0.05, sigma=-0.01, curve=curve)


# ---- Monte Carlo -------------------------------------------------------------------------


def test_bond_martingale_within_3se_for_every_maturity(sc):
    mt = martingale_table(sc, [0.25, 1.0, 2.0, 5.0, 9.5], list(range(11, 31)))
    assert len(mt) > 400
    assert mt["z"].abs().max() < 3.0, mt.loc[mt["z"].abs().idxmax()]


def test_discount_factor_mean_matches_curve(sc):
    mean, se = mc_mean_se(sc.discount()[:, 1:], sc.antithetic)
    z = (mean - np.asarray(sc.model.curve.df(sc.times[1:]))) / se
    assert np.abs(z).max() < 3.0


def test_fx_forward_is_a_martingale_under_the_domestic_measure(sc):
    # FX forward: receive 1 EUR, pay K USD at T. Value in USD:
    #   V(t) = S(t) e^{-r_EUR (T - t)} - K P(t, T)
    # Struck at the forward rate, V(0) = 0, and E[D(0,t) V(t)] = 0 for every t <= T.
    T = 2.0
    k_fwd = FX.spot * np.exp(-FX.carry * T) / float(sc.model.curve.df(T))
    disc = sc.discount()
    zs = []
    for i in np.flatnonzero((sc.times > 0) & (sc.times <= T)):
        t = sc.times[i]
        v = sc.fx[:, i] * np.exp(-FX.carry * (T - t)) - k_fwd * sc.zcb(i, np.array([T]))[:, 0]
        mean, se = mc_mean_se(disc[:, i] * v, sc.antithetic)
        zs.append(mean / se)
    assert np.abs(zs).max() < 3.0
    lm = lognormal_martingale_table(sc)
    assert lm["fx_z"].abs().max() < 3.0


def test_equity_discounted_with_dividends_is_a_martingale(sc):
    assert lognormal_martingale_table(sc)["equity_z"].abs().max() < 3.0


@pytest.mark.parametrize("i", [5, 40, 131])
def test_simulated_variances_match_analytic(sc, hw, i):
    t = sc.times[i]
    # with N = 20,000 the sampling error of a variance is about 1%
    assert sc.x[:, i].var() == pytest.approx(float(hw.var_x(t)), rel=0.04)
    assert sc.integral_x[:, i].var() == pytest.approx(float(hw.V(0.0, t)), rel=0.04)


def test_shock_correlation_matches_input(sc):
    z = sc.shocks.reshape(-1, 3)
    np.testing.assert_allclose(np.corrcoef(z.T), CORR, atol=0.01)


def test_antithetic_paths_mirror(sc):
    h = N // 2
    np.testing.assert_array_equal(sc.shocks[:h], -sc.shocks[h:])
    np.testing.assert_allclose(sc.x[:h], -sc.x[h:], atol=1e-15)  # x is linear in shocks


def test_same_seed_same_paths(hw):
    a = simulate(hw, FX, EQ, CORR, GRID[:20], 100, seed=5)
    b = simulate(hw, FX, EQ, CORR, GRID[:20], 100, seed=5)
    c = simulate(hw, FX, EQ, CORR, GRID[:20], 100, seed=6)
    np.testing.assert_array_equal(a.fx, b.fx)
    assert not np.allclose(a.fx, c.fx)


def test_mc_se_uses_antithetic_pairs():
    z = np.random.default_rng(0).standard_normal(500)
    s = np.r_[z, -z]  # a linear payoff cancels exactly within each pair
    mean, se = mc_mean_se(s, antithetic=True)
    assert mean == pytest.approx(0.0, abs=1e-15) and se == pytest.approx(0.0, abs=1e-15)


# ---- correlation and grid ----------------------------------------------------------------


def test_correlation_matrix_checks():
    check_correlation(CORR)
    with pytest.raises(ValueError, match="positive semi-definite"):
        check_correlation(np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]]))
    with pytest.raises(ValueError, match="symmetric"):
        check_correlation(np.array([[1, 0.2, 0], [0.1, 1, 0], [0, 0, 1]]))
    with pytest.raises(ValueError, match="diagonal"):
        check_correlation(np.array([[1, 0, 0], [0, 0.9, 0], [0, 0, 1]]))


def test_time_grid_weekly_then_monthly_with_extras():
    g = time_grid(2.0, 0.25, extra=[0.6, 1.234])
    assert g[0] == 0.0 and g[-1] == 2.0
    assert np.allclose(np.diff(g[g <= 0.25 - 1e-9])[:5], 7 / 365)
    assert 0.6 in g and 1.234 in g
    assert np.all(np.diff(g) > 0)


def test_pooled_martingale_check_reports_every_date_and_seed(hw):
    from ccr.models.checks import pooled_lognormal_martingale

    g = GRID[:30]
    pooled, per_seed = pooled_lognormal_martingale(hw, FX, EQ, CORR, g, 2_000, [1, 2, 3])
    assert len(pooled) == len(g) - 1 and list(per_seed["seed"]) == [1, 2, 3]
    assert np.isfinite(pooled[["fx_z_pooled", "equity_z_pooled"]].to_numpy()).all()
    # pooling 3 runs of 1,000 pairs: still no detectable bias
    assert pooled["fx_z_pooled"].abs().max() < 3.5
