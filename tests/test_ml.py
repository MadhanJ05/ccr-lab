"""Surrogate pricers: features, regressions, cash-flow labels and the exposure comparison."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

from ccr.collateral.csa import CSA, lookback_times
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.cva.cva import CreditCurve
from ccr.exposure.engine import netting_set_value
from ccr.ml.features import (
    StateFeatures,
    build_features,
    current_fixing,
    discounted_future_cashflows,
)
from ccr.ml.run import breakeven_cost_us, compare_exposure, run_netting_set
from ccr.ml.surrogate import (
    GlobalLightGBM,
    NodeLightGBM,
    NodePolynomial,
    monomials,
    poly_basis,
)
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, mc_mean_se, simulate, time_grid
from ccr.products.base import Market
from ccr.products.portfolio import NettingSet, build_trade

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
CSA_VM = CSA("vm", two_way=True, threshold=0.0, mta=0.0, mpor_business_days=10)


@pytest.fixture(scope="module")
def market(committed_market):
    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    return Market(HullWhite(a=0.03, sigma=0.01, curve=curve), FX, EQ, CORR)


@pytest.fixture(scope="module")
def book(market, committed_market):
    vd = committed_market[1]
    specs = [
        {"id": "pay2", "type": "irs", "side": "payer", "notional": 1e8, "tenor": "2Y"},
        {"id": "fx1", "type": "fx_forward", "side": "buy_eur", "notional_usd": 4e7, "tenor": "1Y"},
        {
            "id": "call6m",
            "type": "equity_option",
            "option": "call",
            "position": "long",
            "notional_usd": 2e7,
            "tenor": "6M",
        },  # fmt: skip
    ]
    return [build_trade(s, vd, market) for s in specs]


@pytest.fixture(scope="module")
def grids(book):
    horizon = max(t.maturity for t in book)
    events = np.unique(np.concatenate([t.event_times() for t in book]))
    ex = time_grid(horizon, horizon, extra=list(events))
    grid = np.unique(np.round(np.r_[ex, lookback_times(ex, CSA_VM.mpor_years)], 10))
    return grid, ex


@pytest.fixture(scope="module")
def paths(market, grids):
    """Production paths (seed 11) and an independent training set (seed 12)."""
    grid, _ = grids
    prod = simulate(market.model, FX, EQ, CORR, grid, 6_000, seed=11)
    train = simulate(market.model, FX, EQ, CORR, grid, 4_000, seed=12)
    return prod, train


# ---- polynomial basis --------------------------------------------------------------------


def test_monomial_count_and_basis_columns():
    for k in range(1, 5):
        for d in range(0, 5):
            assert len(monomials(k, d)) == comb(k + d, d)
    z = np.array([[2.0, 3.0], [-1.0, 0.5]])
    b = poly_basis(z, 2)  # 1, z0, z1, z0^2, z0 z1, z1^2
    np.testing.assert_allclose(b[0], [1, 2, 3, 4, 6, 9])
    np.testing.assert_allclose(b[1], [1, -1, 0.5, 1, -0.5, 0.25])


def _fake_features(rng, n_paths: int, n_times: int, k: int) -> StateFeatures:
    values = rng.standard_normal((n_paths, n_times, k))
    active = np.ones((n_times, k), dtype=bool)
    active[-1] = False  # last date: nothing alive
    active[1, -1] = False  # one feature switched off on one date
    return StateFeatures(tuple(f"f{j}" for j in range(k)), np.arange(n_times, dtype=float),
                         values, active)  # fmt: skip


def _cubic_target(f: StateFeatures) -> np.ndarray:
    """A cubic in the active features with date-dependent coefficients; 7 on the last date."""
    y = np.zeros((f.n_paths, len(f.times)))
    for i in range(len(f.times)):
        z = f.values[:, i, :] * f.active[i]  # inactive features do not enter
        y[:, i] = 1.0 + i * z[:, 0] - 0.5 * z[:, 0] * z[:, 1] + 0.3 * z[:, 1] ** 3 + z[:, 2] ** 2
    y[:, -1] = 7.0
    return y


def test_node_polynomial_recovers_a_cubic_out_of_sample():
    rng = np.random.default_rng(0)
    f_train, f_test = _fake_features(rng, 500, 4, 3), _fake_features(rng, 300, 4, 3)
    model = NodePolynomial(degree=3).fit(f_train, _cubic_target(f_train))
    np.testing.assert_allclose(model.predict(f_test), _cubic_target(f_test), atol=1e-9)
    assert model.nodes[-1].model == pytest.approx(7.0)  # constant date: the training mean


# ---- features ----------------------------------------------------------------------------


def test_fixing_feature_is_the_fixing_of_the_running_period(book, paths):
    prod, _ = paths
    swap = book[0]
    fix, running = current_fixing(swap, prod)
    for t in [0.0, 0.1, 0.3, 1.0, 1.9]:
        i = int(np.argmin(np.abs(prod.times - t)))
        j = int(np.flatnonzero(swap.float_pay_times > prod.times[i] + 1e-10)[0])
        np.testing.assert_allclose(fix[:, i], swap.fixing(j, prod), rtol=1e-14)
        assert running[i]
    assert not running[prod.times >= swap.maturity - 1e-10].any()


def test_features_are_active_only_while_their_trades_live(book, paths):
    prod, _ = paths
    f = build_features(book, prod)
    assert f.names == ("x", "fixing", "log_fx", "log_spy")
    t = prod.times
    swap, fx, opt = book
    np.testing.assert_array_equal(f.active[:, 3], t < opt.maturity - 1e-10)
    np.testing.assert_array_equal(f.active[:, 2], t < fx.maturity - 1e-10)
    np.testing.assert_array_equal(f.active[:, 0], t < swap.maturity - 1e-10)
    np.testing.assert_allclose(f.values[:, :, 3], np.log(prod.equity))


def test_x_and_the_fixing_are_a_sufficient_state_for_a_swap(book, paths):
    """The swap value at a date is a smooth function of (x, fixing) alone: a quartic in
    them reproduces it out of sample to a few dollars per $100mm."""
    prod, train = paths
    swap = [book[0]]
    model = NodePolynomial(degree=4).fit(build_features(swap, train), swap[0].values(train))
    err = model.predict(build_features(swap, prod)) - swap[0].values(prod)
    assert np.abs(err).max() < 5e-8 * swap[0].notional


# ---- cash-flow labels --------------------------------------------------------------------


def test_discounted_cash_flows_are_unbiased_labels_of_the_value(book, paths, market):
    """E[Y(t) | state at t] = V(t): the mean of Y(t) - V(t) is zero within Monte Carlo
    error on every date, and the mean of Y(0) is the analytic time-0 value."""
    prod, _ = paths
    y = discounted_future_cashflows(book, prod)
    v = netting_set_value([t.values(prod) for t in book])
    d = prod.discount()
    # discounted to time 0 so the martingale holds on every date
    mean, se = mc_mean_se(d * (y - v), prod.antithetic)
    live = se > 0
    assert np.abs(mean[live] / se[live]).max() < 4.0
    v0 = sum(t.price_t0(market) for t in book)
    m0, se0 = mc_mean_se(y[:, 0], prod.antithetic)
    assert abs(m0 - v0) < 3.0 * se0


def test_cash_flow_labels_are_zero_after_the_last_payment(book, paths):
    prod, _ = paths
    y = discounted_future_cashflows(book, prod)
    last = max(t.maturity for t in book)
    assert np.all(y[:, prod.times >= last - 1e-10] == 0.0)


# ---- LightGBM ----------------------------------------------------------------------------

LGB_SMALL = {"num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20, "num_threads": 1}


def test_lightgbm_surrogates_are_deterministic(book, paths):
    prod, train = paths
    y = netting_set_value([t.values(train) for t in book])
    ft, fp = build_features(book, train), build_features(book, prod)
    a = NodeLightGBM(LGB_SMALL, 20, seed=1).fit(ft, y).predict(fp)
    b = NodeLightGBM(LGB_SMALL, 20, seed=1).fit(ft, y).predict(fp)
    np.testing.assert_array_equal(a, b)


def test_global_model_needs_one_time_bin_per_date():
    """Values that step at 20 payment dates among 600 grid dates. LightGBM's default 255
    bins put several dates in one bin, so a step can land on the wrong date; with one bin
    per date the model places every step on its date."""
    import lightgbm as lgb

    rng = np.random.default_rng(1)
    n_paths, n_times = 200, 600
    times = np.linspace(0.0, 10.0, n_times)
    values = rng.standard_normal((n_paths, n_times, 1))
    f = StateFeatures(("x",), times, values, np.ones((n_times, 1), dtype=bool))
    pay = np.sort(rng.choice(np.arange(1, n_times), 20, replace=False))
    passed = np.searchsorted(pay, np.arange(n_times), side="right")
    y = values[:, :, 0] + 0.5 * passed[None, :]

    class DefaultBins(GlobalLightGBM):
        def time_bins(self, n_times: int) -> int:
            return 255

    params = {"num_leaves": 31, "learning_rate": 0.2, "min_data_in_leaf": 20,
              "linear_tree": True, "num_threads": 1}  # fmt: skip
    wrong_dates = {}
    for cls in (GlobalLightGBM, DefaultBins):
        model = cls(params, 60, seed=1).fit(f, y)
        bias = np.abs((model.predict(f) - y).mean(axis=0))  # error common to all paths
        wrong_dates[cls] = int((bias > 0.1).sum())
        x = np.column_stack([np.repeat(times[None, :], n_paths, 0).ravel(), values.ravel()])
        bins = {"verbose": -1, "max_bin_by_feature": [model.time_bins(n_times), 255]}
        ds = lgb.Dataset(x, params=bins)
        assert ds.construct().feature_num_bin(0) == min(model.time_bins(n_times), n_times)
    assert wrong_dates[GlobalLightGBM] * 5 < wrong_dates[DefaultBins]


# ---- exposure comparison -----------------------------------------------------------------


def test_exact_prediction_has_zero_error(book, paths, grids):
    prod, _ = paths
    _, ex = grids
    v = netting_set_value([t.values(prod) for t in book])
    disc = prod.discount()[:, [prod.index(t) for t in ex]]
    for csa in (None, CSA_VM):
        err, _ = compare_exposure(v, v.copy(), prod, ex, disc, csa, CreditCurve(0.01, 0.6), 2.0)
        for k in ("ee_error", "pfe_error", "eepe_error", "peak_pfe_error", "cva_error",
                  "value_rmse"):  # fmt: skip
            assert err[k] == 0.0


def test_breakeven_cost_by_hand():
    # 3 s of overhead spread over (10,000 - 2,000) paths x 500 dates = 0.75 microseconds
    assert breakeven_cost_us(3.0, 10_000, 2_000, 500) == pytest.approx(0.75)
    assert breakeven_cost_us(3.0, 10_000, 10_000, 500) == float("inf")


def test_surrogates_in_the_exposure_engine(book, paths, grids, base_cfg):
    """End to end on a small netting set: every method gives a row per basis. The
    polynomial surrogate's error sits at the option's expiry, where the payoff kink is
    not a cubic: within 2% of peak EE overall, within 0.5% away from the last three months
    before expiry. More training paths make the cash-flow regression more accurate."""
    prod, _ = paths
    _, ex = grids
    cfg = {
        "seed": 5,
        "ml": {
            **base_cfg["ml"],
            "n_train_paths": 2_000,
            "amc_train_paths": [2_000, 16_000],
            "lightgbm_node": {"n_rounds": 30, "params": LGB_SMALL},
            "lightgbm_global": {"n_rounds": 30, "params": {**LGB_SMALL, "num_leaves": 31}},
        },
    }
    ns = NettingSet("T", "test", "test", "spread_bbb", "vm", book)
    disc = prod.discount()[:, [prod.index(t) for t in ex]]
    acc, tim, prof = run_netting_set(cfg, "T", ns, CSA_VM, CreditCurve(0.01, 0.6), prod, ex,
                                     disc)  # fmt: skip
    assert len(tim) == 5 and len(acc) == 10
    by = {(r["method"], r["n_train"], r["basis"]): r for r in acc}
    assert by["poly", 2_000, "uncollateralized"]["ee_error"] < 0.02
    ee = {(p["method"].iloc[0], p["basis"].iloc[0]): p.set_index("t")["ee"] for p in prof}
    exact, poly = ee["full repricing", "uncollateralized"], ee["poly", "uncollateralized"]
    expiry = book[2].maturity
    smooth = (exact.index < expiry - 0.25) | (exact.index >= expiry)
    assert (poly - exact).abs()[smooth].max() < 0.005 * exact.max()
    small = by["amc", 2_000, "uncollateralized"]["value_rmse"]
    large = by["amc", 16_000, "uncollateralized"]["value_rmse"]
    assert large < 0.7 * small
