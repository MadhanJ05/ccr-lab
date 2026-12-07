"""Backtests: test statistics, revaluation on realized markets, point-in-time calibration,
the PFE and VaR backtests, and the monitoring report."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from ccr.backtest import pfe, stats
from ccr.backtest import var as bvar
from ccr.backtest.history import CMT_TENORS, History
from ccr.backtest.revalue import MarketState, interp_weights, value
from ccr.config import resolve_path
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.curves.curve import DiscountCurve
from ccr.data.calendars import business_days
from ccr.data.snapshot import missing_restricted_files
from ccr.dates import year_fraction
from ccr.models.calibration import Estimates
from ccr.models.hull_white import HullWhite
from ccr.models.params import MarketParams
from ccr.models.scenario import GBMSpec, simulate
from ccr.monitoring import monitoring as mon
from ccr.products.base import Market
from ccr.products.portfolio import build_trade, load_portfolio

CORR = np.array([[1.0, -0.2, 0.3], [-0.2, 1.0, 0.1], [0.3, 0.1, 1.0]])


# ---- statistics ----------------------------------------------------------------------------


def test_kupiec_matches_the_binomial_likelihood_ratio():
    for n, x, p in [(250, 10, 0.01), (165, 4, 0.025), (165, 10, 0.025), (721, 0, 0.025)]:
        lr, pv = stats.kupiec_pof(n, x, p)
        # the binomial coefficient cancels in the ratio
        expected = 2.0 * (binom.logpmf(x, n, x / n) - binom.logpmf(x, n, p))
        assert lr == pytest.approx(expected, rel=1e-10, abs=1e-12)
        assert 0.0 <= pv <= 1.0
    assert stats.kupiec_pof(200, 5, 0.025) == (0.0, 1.0)  # x = n p exactly
    assert stats.kupiec_pof(100, 0, 0.01)[0] == pytest.approx(-200.0 * math.log(0.99))


def test_traffic_light_reproduces_the_basel_1996_table():
    # Basel Committee (1996), Table 1: 250 observations, 99% coverage
    published = [8.11, 28.58, 54.32, 75.81, 89.22, 95.88, 98.63, 99.60, 99.89, 99.97, 99.99]
    for x, cum in enumerate(published):
        assert 100 * binom.cdf(x, 250, 0.01) == pytest.approx(cum, abs=0.006)
    zones = [stats.traffic_light(250, x, 0.01) for x in range(12)]
    assert zones == ["green"] * 5 + ["amber"] * 5 + ["red"] * 2
    assert stats.zone_bounds(250, 0.01) == (5, 10)


def test_christoffersen_detects_clustering_not_the_count():
    rng = np.random.default_rng(5)
    iid = rng.random(2000) < 0.05
    clustered = np.zeros(2000, bool)
    for s in range(0, 2000, 200):  # same count, in runs of 10
        clustered[s : s + 10] = True
    assert 50 < iid.sum() < 150 and clustered.sum() == 100  # similar counts
    assert stats.christoffersen_independence(iid)[1] > 0.05
    assert stats.christoffersen_independence(clustered)[1] < 1e-6
    assert stats.christoffersen_independence(np.zeros(50, bool)) == (0.0, 1.0)


def test_christoffersen_by_hand():
    h = np.array([0, 1, 1, 0, 0, 0, 1, 0, 0, 0], bool)
    # transitions: n00 = 4, n01 = 2, n10 = 2, n11 = 1
    pi, p01, p11 = 3 / 9, 2 / 6, 1 / 3
    ll0 = 6 * math.log(1 - pi) + 3 * math.log(pi)
    ll1 = 4 * math.log(1 - p01) + 2 * math.log(p01) + 2 * math.log(1 - p11) + math.log(p11)
    assert stats.christoffersen_independence(h)[0] == pytest.approx(-2 * (ll0 - ll1), abs=1e-12)


def test_empirical_var_and_es_on_a_known_sample():
    pnl = -np.arange(1.0, 501.0)  # losses 1 ... 500
    var = stats.empirical_var(pnl, 0.99)
    assert var == 495.0  # the 6th largest loss
    assert np.sum(-pnl > var) == 5  # exactly 1% of scenarios lose more
    es = stats.empirical_es(pnl, 0.975)
    assert es == pytest.approx((sum(range(489, 501)) + 0.5 * 488) / 12.5)
    assert es >= stats.empirical_var(pnl, 0.975)


def test_es_975_is_close_to_var_99_for_normal_pnl():
    z = norm.ppf((np.arange(1_000_000) + 0.5) / 1_000_000)  # an exact normal sample
    assert stats.empirical_var(z, 0.99) == pytest.approx(norm.ppf(0.99), abs=1e-4)
    es = norm.pdf(norm.ppf(0.975)) / 0.025
    assert stats.empirical_es(z, 0.975) == pytest.approx(es, abs=1e-3)
    assert abs(es - norm.ppf(0.99)) < 0.015


# ---- revaluation ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def market(committed_market):
    md, vd = committed_market
    curve = bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve
    return Market(
        HullWhite(0.03, 0.01, curve), GBMSpec(1.10, 0.08, 0.02), GBMSpec(500.0, 0.2, 0.012), CORR
    )


@pytest.fixture(scope="module")
def trades(market, committed_market):
    vd = committed_market[1]
    specs = [
        {"id": "pay5", "type": "irs", "side": "payer", "notional": 1e8, "tenor": "5Y"},
        {
            "id": "rec10",
            "type": "irs",
            "side": "receiver",
            "notional": 5e7,
            "tenor": "10Y",
            "fixed_rate": 0.03,
        },  # fmt: skip
        {"id": "fx", "type": "fx_forward", "side": "sell_eur", "notional_usd": 3e7, "tenor": "2Y"},
        {
            "id": "call",
            "type": "equity_option",
            "option": "call",
            "position": "long",
            "notional_usd": 2e7,
            "tenor": "6M",
        },  # fmt: skip
        {
            "id": "put",
            "type": "equity_option",
            "option": "put",
            "position": "short",
            "notional_usd": 2e7,
            "tenor": "1Y",
            "strike_pct_spot": 90,
        },  # fmt: skip
    ]
    return [build_trade(s, vd, market) for s in specs]


def test_interp_weights_reproduce_np_interp():
    knots = np.array([0.25, 1.0, 2.0, 5.0, 10.0, 30.0])
    x = np.array([0.0, 0.25, 0.7, 2.0, 7.3, 30.0, 45.0])
    y = np.random.default_rng(1).standard_normal(len(knots))
    np.testing.assert_allclose(interp_weights(x, knots) @ y, np.interp(x, knots, y), atol=1e-15)


def test_revalue_at_time_zero_equals_the_analytic_price(market, trades):
    s = MarketState.from_curve(0.0, market.curve, market.fx.spot, market.eq.spot)
    for tr in trades:
        assert value(tr, s, market)[0] == pytest.approx(tr.price_t0(market), rel=1e-12, abs=1e-6)


def test_revalue_matches_the_pathwise_pricer_on_simulated_states(market, trades):
    t = 30 / 365  # before the first reset of every swap
    sc = simulate(market.model, market.fx, market.eq, CORR, np.array([0.0, t]), 2000, 9)

    def df(tau: np.ndarray) -> np.ndarray:
        return sc.zcb(1, t + np.asarray(tau))

    state = MarketState(t, df, sc.fx[:, 1], sc.equity[:, 1])
    for tr in trades:
        np.testing.assert_allclose(
            value(tr, state, market), tr.price(t, sc), rtol=1e-12, atol=1e-6, err_msg=tr.trade_id
        )


def test_shifted_state_applies_zero_rate_shifts(market, trades):
    zero = MarketState.shifted(0.0, market.curve, CMT_TENORS, np.zeros((1, 11)), [1.1], [500.0])
    base = MarketState.from_curve(0.0, market.curve, 1.1, 500.0)
    tau = np.array([0.1, 1.0, 4.5, 12.0, 40.0])
    np.testing.assert_allclose(zero.df(tau), base.df(tau), rtol=1e-15)
    par = MarketState.shifted(0.0, market.curve, CMT_TENORS, np.full((2, 11), 0.01), [1.1] * 2,
                              [500.0] * 2)  # fmt: skip
    want = np.broadcast_to(base.df(tau) * np.exp(-0.01 * tau), (2, len(tau)))
    np.testing.assert_allclose(par.df(tau), want, rtol=1e-14)
    # a +1 bp parallel shift moves the payer swap by about its DV01
    pay5 = trades[0]
    up = MarketState.shifted(0.0, market.curve, CMT_TENORS, np.full((1, 11), 1e-4), [1.1], [500.0])
    dv01 = value(pay5, up, market)[0] - value(pay5, base, market)[0]
    assert 3.5e4 < dv01 < 5.5e4  # 5Y, $100mm, paying fixed gains when rates rise


def test_revalue_refuses_a_state_after_an_unknown_fixing(market, trades):
    s = MarketState.from_curve(0.4, market.curve, 1.1, 500.0)  # past the 3M reset
    with pytest.raises(ValueError, match="fixing"):
        value(trades[0], s, market)


# ---- windows and overlap -------------------------------------------------------------------


def test_monthly_windows_do_not_overlap_and_weekly_ones_do():
    dates = business_days("us_bond", "2015-01-01", "2016-12-31")
    mo = pfe.windows(dates, pd.Timestamp("2015-01-01"), 1, "monthly")
    wk = pfe.windows(dates, pd.Timestamp("2015-01-01"), 1, "weekly")
    for ws in (mo, wk):
        for w in ws:
            assert w.end <= w.start + pd.DateOffset(months=1) and w.end in dates
            later = dates[dates > w.end]
            assert len(later) == 0 or later[0] > w.start + pd.DateOffset(months=1)
        assert ws[-1].start + pd.DateOffset(months=1) <= dates[-1]
    starts = pd.Series([w.start for w in mo])
    ends = pd.Series([w.end for w in mo])
    assert pfe.nonoverlap_step(starts, ends) == 1
    ws_, we_ = pd.Series([w.start for w in wk]), pd.Series([w.end for w in wk])
    assert pfe.nonoverlap_step(ws_, we_) == 5  # 5 weeks always cover a month
    assert len(wk) > 4 * len(mo)


def _fake_results(hits: np.ndarray, freq: str) -> pd.DataFrame:
    n = len(hits)
    start = pd.date_range("2015-01-02", periods=n, freq="W-FRI")
    return pd.DataFrame(
        {
            "frequency": freq,
            "start": start,
            "end": start + pd.Timedelta(days=30),
            "portfolio": "X",
            "kind": "netting set",
            "exceed_hi": hits,
            "exceed_lo": np.zeros(n, bool),
            "pit": 0.5,
            "realized": np.where(hits, 3.0, 0.0),
            "sim_mean": 0.0,
            "sim_std": 1.0,
        }
    )


def test_summary_and_overlap_counts():
    hits = np.zeros(400, bool)
    hits[[10, 11, 12, 13, 14, 200, 201, 202, 203, 204]] = True  # two clusters of 5
    res = _fake_results(hits, "weekly")
    s = pfe.summarize(res, 0.975, {"green_below": 0.95, "red_from": 0.9999}).iloc[0]
    assert (s["n"], s["x_hi"]) == (400, 10) and s["expected"] == pytest.approx(10.0)
    assert s["kupiec_p_hi"] == pytest.approx(1.0) and s["zone_hi"] == "green"
    assert s["christoffersen_p_hi"] < 1e-6  # clustered
    o = pfe.overlap_analysis(res, 0.975)
    o = o[o["tail"] == "hi"].iloc[0]
    assert o["subsamples"] == 5 and o["lag1_autocorr"] > 0.7
    # every 5th window: each cluster puts exactly one hit in each subsample
    assert o["sub_x_min"] == o["sub_x_max"] == 2 and o["sub_n_min"] == 80


# ---- point in time, no look-ahead ----------------------------------------------------------


def _synthetic_history(cfg: dict, n_days: int, seed: int = 3) -> History:
    """A History of random walks: zeros at every tenor, EUR/USD and SPY."""
    rng = np.random.default_rng(seed)
    dates = business_days("us_bond", "2012-01-02", "2030-12-31")[:n_days]
    ccfg = cfg["calibration"]
    tenors = sorted(
        {float(t) for t in ccfg["hw_report_tenors"]}
        | {float(ccfg["rate_proxy_tenor"])}
        | {float(t) for t in CMT_TENORS}
    )
    vol = 0.0004 + 0.0003 * np.log1p(np.asarray(tenors))  # vol rising with maturity
    zeros = pd.DataFrame(
        0.03 + np.cumsum(rng.standard_normal((n_days, len(tenors))) * vol, axis=0),
        index=dates,
        columns=tenors,
    )
    fx = pd.Series(1.1 * np.exp(np.cumsum(0.005 * rng.standard_normal(n_days))), dates)
    spy = pd.Series(400 * np.exp(np.cumsum(0.01 * rng.standard_normal(n_days))), dates)
    adj = spy * np.exp(0.015 * np.arange(n_days) / 252)
    curve = DiscountCurve([0.5, 30.0], [np.exp(-0.015), np.exp(-0.9)])
    return History({d: curve for d in dates}, zeros, fx, spy, adj, dates, cfg)


def test_point_in_time_calibration_uses_no_later_data(base_cfg):
    h = _synthetic_history(base_cfg, 1100)
    d = h.dates[900]
    est = h.estimates(d)
    # scramble everything after d: the estimates on d must not move
    h2 = _synthetic_history(base_cfg, 1100)
    after = h2.dates > d
    h2.zeros.loc[after] *= 3.0
    h2.fx.loc[after] *= 0.5
    h2.spy.loc[after] *= 2.0
    h2.spy_adj.loc[after] *= 2.0
    est2 = h2.estimates(d)
    for f in ("a", "sigma", "fx_vol", "equity_vol", "dividend_yield"):
        assert getattr(est2, f) == getattr(est, f), f
    np.testing.assert_array_equal(est2.corr, est.corr)
    # and a later date does see the change
    assert h2.estimates(h2.dates[-1]).fx_vol != h.estimates(h.dates[-1]).fx_vol


# ---- VaR -----------------------------------------------------------------------------------


def test_historical_var_is_calibrated_when_history_repeats(base_cfg, tmp_path):
    """With i.i.d. daily moves, tomorrow's loss exceeds the 99% VaR of the last 500 days
    with probability 5/501, about 1%: the backtest must find a rate close to that."""
    cfg = copy.deepcopy(base_cfg)
    cfg["backtest"]["var"]["test_days"] = 1500
    n = 500 + 1500 + 2
    h = _synthetic_history(cfg, n, seed=11)
    flat = {float(c): 0.03 for c in h.zeros.columns}
    h.zeros.loc[:, :] = pd.Series(flat).to_numpy()  # rates fixed: only FX moves
    est = Estimates(0.03, 0.01, 0.08, 0.2, 0.01, np.eye(3), 0, pd.DataFrame())
    h.cache.update({d: est for d in h.dates})
    pf = tmp_path / "portfolio.yaml"
    pf.write_text(
        "netting_sets:\n  X:\n    counterparty: X\n    credit_spread: spread_a\n    csa: none\n"
        "    trades:\n      - {id: F, type: fx_forward, side: buy_eur, notional_usd: 1.0e+8, "
        "tenor: 1Y}\n"
    )
    days = bvar.run_var_backtest(h, cfg, pf)
    x = int(days["exception"].sum())
    assert len(days) == 1500
    assert stats.kupiec_pof(1500, x, 5 / 501)[1] > 0.05
    # first day by hand: P&L_k = N_EUR [S e^{r_k} e^{-r_EUR tau} - K P(tau)] - V0, tau = T - h
    r = days.iloc[0]
    t, t1 = r["date"], r["next_date"]
    m0 = h.market(t)
    tr = next(load_portfolio(pf, t, m0).trades())[1]
    pos = h.dates.get_loc(t)
    rets = np.diff(np.log(h.fx.loc[h.dates].to_numpy()))[pos - 500 : pos]  # ending on t
    tau = tr.expiry - year_fraction(t, t1)
    spot = h.fx[t] * np.exp(rets)
    pnl = tr.notional_eur * (
        spot * np.exp(-m0.fx.carry * tau) - tr.strike * m0.curve.df(tau)
    ) - tr.price_t0(m0)
    assert r["var"] == pytest.approx(stats.empirical_var(pnl, 0.99), rel=1e-12)
    assert r["es"] == pytest.approx(stats.empirical_es(pnl, 0.975), rel=1e-12)


def test_var_positions_leave_room_for_the_window():
    pos = bvar.backtest_positions(1000, 500, 250)
    assert pos[-1] == 998 and len(pos) == 250 and pos[0] >= 500
    with pytest.raises(ValueError):
        bvar.backtest_positions(600, 500, 250)


# ---- monitoring ----------------------------------------------------------------------------


def test_status_rules_are_inclusive():
    m = {"kind": "max", "green": 0.02, "amber": 0.05}
    assert [mon.status(v, m) for v in (0.0, 0.02, 0.03, 0.05, 0.051)] == [
        "green", "green", "amber", "amber", "red"
    ]  # fmt: skip
    b = {"kind": "band", "green": [0.8, 1.25], "amber": [0.67, 1.5]}
    assert [mon.status(v, b) for v in (1.0, 0.8, 0.7, 1.5, 0.6, 2.0)] == [
        "green", "green", "amber", "amber", "red", "red"
    ]  # fmt: skip


def _tables(se_cva: float = 0.01, var_zone: str = "green") -> dict[str, pd.DataFrame]:
    return {
        "exposure_summary": pd.DataFrame({"epe": [1e6, 2e6], "epe_se": [5e3, 1e4]}),
        "cva": pd.DataFrame({"cva": [1e5, 2e5], "cva_se": [1e3, se_cva * 2e5]}),
        "curve_repricing": pd.DataFrame({"error_bp": [1e-12, -2e-12]}),
        "martingale_test": pd.DataFrame({"z": [0.5, -1.2]}),
        "fx_equity_martingale_pooled": pd.DataFrame(
            {"fx_z_pooled": [1.0, -2.1], "equity_z_pooled": [0.3, 1.9]}
        ),
        "backtest_pfe_summary": pd.DataFrame(
            {
                "frequency": ["monthly"],
                "kind": ["netting set"],
                "portfolio": ["A"],
                "n": [165],
                "expected": [4.125],
                "x_hi": [4],
                "zone_hi": ["green"],
            }
        ),  # fmt: skip
        "backtest_var_summary": pd.DataFrame(
            {
                "n": [250],
                "expected": [2.5],
                "exceptions": [1],
                "zone": [var_zone],
                "amber_from": [5],
                "red_from": [10],
            }
        ),  # fmt: skip
    }


GOOD_DRIFT = {
    "hw_fit_rmse_bp": 1.6,
    "hw_a_at_bound": False,
    "vol_ratio_rates": 1.0,
    "vol_ratio_fx": 1.1,
    "vol_ratio_equity": 0.9,
    "corr_drift": 0.05,
    "corr_drift_pair": "rates-fx",
    "corr_drift_recent": 0.1,
    "corr_drift_calibrated": 0.05,
}
GOOD_DQ = {"dq_errors": 0.0, "dq_warnings_recent": 1.0, "stale_feeds": 0.0}


def test_monitoring_all_green_and_each_injected_fault_is_caught(base_cfg):
    rep = mon.monitoring_report(base_cfg, _tables(), GOOD_DRIFT, GOOD_DQ, 60.0)
    assert len(rep) == 17 and set(rep["status"]) == {"green"} and mon.overall(rep) == "green"
    faults = [
        ("mc_rel_se_cva", dict(tables=_tables(se_cva=0.08))),
        ("var_exceptions", dict(tables=_tables(var_zone="red"))),
        ("hw_fit_rmse_bp", dict(drift={**GOOD_DRIFT, "hw_fit_rmse_bp": 12.0})),
        ("vol_ratio_fx", dict(drift={**GOOD_DRIFT, "vol_ratio_fx": 2.1})),
        ("corr_drift", dict(drift={**GOOD_DRIFT, "corr_drift": 0.5})),
        ("dq_errors", dict(dq={**GOOD_DQ, "dq_errors": 1.0})),
        ("dq_warnings_recent", dict(dq={**GOOD_DQ, "dq_warnings_recent": 6.0})),
        ("stale_feeds", dict(dq={**GOOD_DQ, "stale_feeds": 2.0})),
        ("runtime_phase1_s", dict(runtime=400.0)),
    ]
    for metric, kw in faults:
        r = mon.monitoring_report(
            base_cfg,
            kw.get("tables", _tables()),
            kw.get("drift", GOOD_DRIFT),
            kw.get("dq", GOOD_DQ),
            kw.get("runtime", 60.0),
        ).set_index("metric")
        assert r.loc[metric, "status"] == "red", metric
        assert (r.drop(index=metric)["status"] == "green").all(), metric
    bound = {**GOOD_DRIFT, "hw_a_at_bound": True}
    r = mon.monitoring_report(base_cfg, _tables(), bound, GOOD_DQ, 60.0).set_index("metric")
    assert r.loc["hw_a_at_bound", "status"] == "amber"
    assert (
        "runtime_phase1_s"
        not in mon.monitoring_report(base_cfg, _tables(), GOOD_DRIFT, GOOD_DQ)["metric"].to_list()
    )


def test_dq_counts_only_valuation_inputs_and_the_recent_window(base_cfg):
    vd = pd.Timestamp("2026-11-23")
    exc = pd.DataFrame(
        {
            "series_id": ["DGS2", "DGS2", "SOFR", "DGS10", "SPY", "DEXUSEU"],
            "date": pd.to_datetime(
                ["2026-11-20", "2025-01-02", "2026-11-20", "2026-11-19", "2026-10-01", "2026-11-23"]
            ),  # fmt: skip
            "check": [
                "outlier_change",
                "outlier_change",
                "outlier_change",
                "out_of_range",
                "stale_value",
                "stale_feed",
            ],  # fmt: skip
            "severity": ["warning", "warning", "warning", "error", "warning", "warning"],
        }
    )
    dq = mon.dq_counts(exc, vd, base_cfg)
    # 20 business days back from 2026-11-23: the SPY warning of 2026-10-01 is too old
    assert dq == {"dq_errors": 1.0, "dq_warnings_recent": 2.0, "stale_feeds": 1.0}


class _Params:
    """The parts of MarketParams that parameter_drift reads."""

    def __init__(self, values: dict[str, float], corr: np.ndarray, fit: list[dict]) -> None:
        self._v, self.corr, self.hw_vol_fit = values, corr, fit

    def value(self, name: str) -> float:
        return self._v[name]


def test_parameter_drift_measures_recent_vol_against_the_calibration(base_cfg):
    h = _synthetic_history(base_cfg, 900, seed=4)
    vd = h.dates[-1]
    n = int(base_cfg["monitoring"]["recent_vol_days"])
    r = np.log(h.fx).diff().dropna().iloc[-n:]
    recent = float(r.std(ddof=1) * np.sqrt(252))
    est = h.estimates(vd)
    mp = _Params(
        {"hw_a": est.a, "hw_sigma": est.sigma, "fx_vol": recent / 2.0,
         "equity_vol": est.equity_vol},
        est.corr,
        est.fit.to_dict("records"),
    )  # fmt: skip
    d = mon.parameter_drift(h, mp, vd, base_cfg)  # type: ignore[arg-type]
    assert d["vol_ratio_fx"] == pytest.approx(2.0, rel=1e-12)
    f = est.fit[est.fit["used_in_fit"]]
    rmse = np.sqrt(np.mean((f["model_vol_bp"] - f["hist_vol_bp"]) ** 2))
    assert d["hw_fit_rmse_bp"] == pytest.approx(rmse, rel=1e-12)
    assert 0.5 < d["vol_ratio_equity"] < 2.0 and 0.0 <= d["corr_drift"] <= 2.0


# ---- the real data (needs the licensed files) ----------------------------------------------


@pytest.fixture(scope="module")
def history(base_cfg, committed_market):
    if missing_restricted_files(resolve_path(base_cfg, "snapshot")):
        pytest.skip("licensed files (ICE, Yahoo) not present; run `make data`")
    return History.build(committed_market[0], base_cfg)


def test_point_in_time_calibration_on_the_valuation_date_is_the_base_calibration(
    base_cfg, committed_market, history
):
    vd = committed_market[1]
    mp = MarketParams.from_yaml(resolve_path(base_cfg, "market_params"))
    est = history.estimates(vd)
    for name, v in [("hw_a", est.a), ("hw_sigma", est.sigma), ("fx_vol", est.fx_vol),
                    ("equity_vol", est.equity_vol),
                    ("equity_dividend_yield", est.dividend_yield)]:  # fmt: skip
        assert v == pytest.approx(mp.value(name), rel=1e-12), name
    np.testing.assert_allclose(est.corr, mp.corr, rtol=1e-12)


def test_first_committed_backtest_window_reproduces(base_cfg, history):
    t = resolve_path(base_cfg, "reports") / "tables" / "backtest_pfe_windows.csv"
    old = pd.read_csv(t, parse_dates=["start", "end"])
    first = old[old["start"] == old["start"].min()]
    w = pfe.Window(first["start"].iloc[0], first["end"].iloc[0])
    b = base_cfg["backtest"]["pfe"]
    new = pd.DataFrame(
        pfe.run_window(
            history,
            w,
            resolve_path(base_cfg, "portfolio"),
            int(b["n_paths"]),
            int(base_cfg["seed"]),
            float(b["quantile"]),
        )  # fmt: skip
    )
    cols = ["v0", "q_lo", "q_hi", "realized", "pit", "hw_a", "hw_sigma"]
    np.testing.assert_allclose(
        new[cols].to_numpy(float), first[cols].to_numpy(float), rtol=1e-8, atol=1e-6
    )
