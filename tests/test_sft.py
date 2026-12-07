"""Securities financing exposure (repo and securities lending).

What the tests prove:
- with no volatility and at least full collateral the exposure is exactly zero, and with
  too little collateral it equals the deterministic shortfall
- coupons the collateral pays inside the MPoR must be added back, or every coupon date
  shows a false exposure
- Monte Carlo EE of SPY lent against cash matches a closed form (Black on the MPoR return)
- the Treasury collateral is priced consistently on the paths (discounted martingale)
- EPE rises with volatility, MPoR and collateral maturity, falls with collateral level,
  and falls as the lent asset and the collateral become more correlated
- the Basel comprehensive approach uses the CRE22.49 haircuts and CRE22.59 scaling
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from ccr.collateral import sft as S
from ccr.curves.bootstrap import bootstrap_treasury
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, mc_mean_se

FX = GBMSpec(spot=1.09, vol=0.07, carry=0.0245)
EQ = GBMSpec(spot=700.0, vol=0.16, carry=0.011)
CORR = np.array([[1.0, -0.3, 0.1], [-0.3, 1.0, 0.05], [0.1, 0.05, 1.0]])
N_PATHS = 10_000
SEED = 11
NOTIONAL = 1e8


@pytest.fixture(scope="module")
def curve_vd(committed_market):
    md, vd = committed_market
    return bootstrap_treasury(vd, md.cmt_par_yields(vd)).curve, vd


def make(lent: str, coll: str, margin: float = 1.02, mpor: float = 5, tid: str = "T") -> S.SFT:
    return S.SFT(tid, "test", S.Asset.parse(lent), S.Asset.parse(coll), NOTIONAL, margin, mpor)


def run_sim(curve_vd, sigma=0.01, eq=EQ, corr=CORR, n=N_PATHS, mpors=(5, 10, 20)):
    curve, vd = curve_vd
    model = HullWhite(0.03, sigma, curve)
    return S.simulate_sft(model, FX, eq, corr, vd, 1.0, list(mpors), n, SEED)


def epe(sim: S.SFTSimulation, trade: S.SFT) -> float:
    return sim.profile(trade.id, sim.position(trade)).epe


@pytest.fixture(scope="module")
def base(curve_vd):
    return run_sim(curve_vd)


@pytest.fixture(scope="module")
def flat(curve_vd):
    """No volatility in any factor."""
    return run_sim(curve_vd, sigma=0.0, eq=replace(EQ, vol=0.0), n=4)


# ---- limiting cases ---------------------------------------------------------------------


@pytest.mark.parametrize("lent,coll", [("SPY", "cash"), ("cash", "UST10Y"), ("SPY", "UST10Y")])
@pytest.mark.parametrize("mpor", [5, 10, 20])
def test_zero_vol_and_full_collateral_give_zero_exposure(flat, lent, coll, mpor):
    for margin in (1.0, 1.02):
        v = flat.position(make(lent, coll, margin, mpor))
        # at m = 1 owed and held move together exactly, so only float rounding remains
        assert np.max(v) < 1e-12 * NOTIONAL


def test_zero_vol_undercollateralized_equals_the_deterministic_shortfall(flat, curve_vd):
    curve, _ = curve_vd
    t = make("SPY", "cash", margin=0.98, mpor=5)
    e = np.maximum(flat.position(t), 0.0)
    ex = flat.ex_times
    lb = np.maximum(ex - t.mpor_years, 0.0)
    q = EQ.carry
    # SPY grows at r - q, cash at r: E = N / P(0,t) * (e^{-q t} - m e^{-q (t - M)})
    expected = NOTIONAL / curve.df(ex) * np.maximum(np.exp(-q * ex) - 0.98 * np.exp(-q * lb), 0)
    np.testing.assert_allclose(e, np.broadcast_to(expected, e.shape), rtol=1e-10, atol=1e-6)
    assert np.all(e[:, 1:] > 0.019 * NOTIONAL)


def test_coupons_inside_the_mpor_must_be_added_back(flat):
    t = make("cash", "UST10Y", margin=1.005)  # 0.5% haircut, below the 2.1% coupon
    assert np.max(flat.position(t)) < 1e-6 * NOTIONAL
    # the same trade with the coupon income dropped: a false exposure after each coupon
    note = flat.asset(t.collateral)
    dropped = S.AssetPaths(note.value, np.zeros_like(note.income))
    v = S.net_position(t, flat.asset(t.lent), dropped, flat.sc.times, flat.ex_times)
    spikes = flat.ex_times[np.max(v, axis=0) > 0.01 * NOTIONAL]
    _, c = S.bond_schedule(flat.valuation_date, 10, flat.sc.model)
    assert len(spikes) >= 2  # one per coupon inside the first year
    assert np.max(v) == pytest.approx(NOTIONAL * (0.5 * c - 0.005), rel=0.05)


# ---- closed form and pricing --------------------------------------------------------------


def test_spy_against_cash_matches_black_on_the_mpor_return(curve_vd):
    """Deterministic rates: EE(t) = N e^{-q s} / P(0,t) * Black(F = e^{-q tau}, K = m, vol sqrt tau)
    with s = max(t - M, 0) the last remargining and tau = t - s."""
    curve, _ = curve_vd
    sim = run_sim(curve_vd, sigma=0.0, n=40_000)
    t = make("SPY", "cash", margin=1.02, mpor=10)
    ee, se = mc_mean_se(np.maximum(sim.position(t), 0.0))
    ex = sim.ex_times
    s = np.maximum(ex - t.mpor_years, 0.0)
    tau = ex - s
    q, vol, m = EQ.carry, EQ.vol, t.margin
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = vol * np.sqrt(tau)
        f = np.exp(-q * tau)
        d1 = (np.log(f / m) + 0.5 * sd**2) / sd
        black = np.where(tau > 0, f * norm.cdf(d1) - m * norm.cdf(d1 - sd), 0.0)
    expected = NOTIONAL * np.exp(-q * s) / curve.df(ex) * black
    z = (ee[1:] - expected[1:]) / se[1:]
    assert np.max(np.abs(z)) < 4.0
    assert ee.mean() == pytest.approx(expected.mean(), rel=0.01)


def test_treasury_note_prices_at_par_and_is_a_discounted_martingale(base, curve_vd):
    curve, _ = curve_vd
    note = base.asset(S.Asset.parse("UST10Y"))
    np.testing.assert_allclose(note.value[:, 0], 1.0, rtol=1e-12)
    times, c = S.bond_schedule(base.valuation_date, 10, base.sc.model)
    assert 0.0 < c < 0.10
    d = base.sc.discount()
    for t in (0.25, 0.5, 0.75, 1.0):
        i = int(np.argmin(np.abs(base.sc.times - t)))
        ti = base.sc.times[i]
        mean, se = mc_mean_se(d[:, i] * note.value[:, i])
        live = times > ti
        analytic = 0.5 * c * curve.df(times[live]).sum() + curve.df(times[-1])
        assert abs(mean - analytic) < 4 * se + 1e-12


# ---- sensitivities ------------------------------------------------------------------------


def test_exposure_rises_with_equity_vol(curve_vd):
    t = make("SPY", "cash")
    values = [epe(run_sim(curve_vd, eq=replace(EQ, vol=v)), t) for v in (0.08, 0.16, 0.32)]
    assert values[0] < values[1] < values[2]


def test_exposure_rises_with_mpor(base):
    for lent, coll in [("SPY", "cash"), ("cash", "UST10Y"), ("SPY", "UST10Y")]:
        values = [epe(base, make(lent, coll, mpor=d)) for d in (5, 10, 20)]
        assert values[0] < values[1] < values[2]


def test_exposure_rises_with_collateral_maturity_and_falls_with_haircut(base):
    by_maturity = [epe(base, make("cash", f"UST{y}Y", margin=1.0)) for y in (2, 5, 10, 30)]
    assert all(a < b for a, b in zip(by_maturity, by_maturity[1:], strict=False))
    by_haircut = [epe(base, make("cash", "UST10Y", margin=1 / (1 - h))) for h in (0, 0.01, 0.02)]
    assert by_haircut[0] > by_haircut[1] > by_haircut[2]
    by_margin = [epe(base, make("SPY", "cash", margin=m)) for m in (1.0, 1.02, 1.05)]
    assert by_margin[0] > by_margin[1] > by_margin[2]


def test_exposure_falls_as_lent_and_collateral_returns_become_correlated(curve_vd):
    t = make("SPY", "UST10Y")
    rows = []
    for rho in (-0.6, 0.0, 0.6):
        sim = run_sim(curve_vd, corr=S.with_rates_equity_corr(rho))
        rows.append((sim.rho(t), epe(sim, t)))
        # higher rates lower the note price: the SPY-note correlation is minus the input
        assert sim.rho(t) == pytest.approx(-rho, abs=0.02)
    rows.sort()
    assert rows[0][1] > rows[1][1] > rows[2][1]


def test_netting_two_sfts_never_increases_exposure(base):
    a, b = make("SPY", "cash", tid="a"), make("cash", "UST10Y", margin=1 / 0.98, tid="b")
    va, vb = base.position(a), base.position(b)
    netted = np.maximum(va + vb, 0.0)
    assert np.all(netted <= np.maximum(va, 0.0) + np.maximum(vb, 0.0) + 1e-9)
    assert base.profile("n", va + vb).epe < epe(base, a) + epe(base, b)


# ---- Basel comprehensive approach ---------------------------------------------------------


@pytest.mark.parametrize(
    "name,h10",
    [("cash", 0.0), ("SPY", 0.20), ("UST1Y", 0.005), ("UST2Y", 0.02), ("UST3Y", 0.02),
     ("UST5Y", 0.02), ("UST7Y", 0.04), ("UST10Y", 0.04), ("UST30Y", 0.04)],
)  # fmt: skip
def test_cre22_49_supervisory_haircuts(name, h10):
    assert S.Asset.parse(name).supervisory_haircut() == h10


def test_cre22_59_holding_period_scaling():
    assert S.scaled_haircut(0.04, 10) == pytest.approx(0.04)  # the table's own basis
    assert S.scaled_haircut(0.20, 5) == pytest.approx(0.20 * np.sqrt(0.5))
    assert S.scaled_haircut(0.20, 20) == pytest.approx(0.20 * np.sqrt(2.0))
    assert S.scaled_haircut(0.20, 5, remargin_days=5) == pytest.approx(0.20 * np.sqrt(0.9))


def test_cre22_46_e_star_by_hand():
    root_half = np.sqrt(0.5)
    s1 = S.comprehensive_e_star(make("SPY", "cash", margin=1.02))
    assert s1["e_star"] == pytest.approx(1e8 * (1 + 0.20 * root_half) - 1.02e8)
    s2 = S.comprehensive_e_star(make("cash", "UST10Y", margin=1 / 0.98))
    assert s2["e_star"] == pytest.approx(1e8 - 1e8 / 0.98 * (1 - 0.04 * root_half))
    s3 = S.comprehensive_e_star(make("SPY", "UST10Y", margin=1.02))
    assert s3["e_star"] == pytest.approx(
        1e8 * (1 + 0.20 * root_half) - 1.02e8 * (1 - 0.04 * root_half)
    )
    # enough collateral: floored at zero
    assert S.comprehensive_e_star(make("cash", "UST10Y", margin=1.05))["e_star"] == 0.0


def test_cre22_65_netting_formula():
    s1 = make("SPY", "cash", margin=1.02)
    s2 = make("cash", "UST10Y", margin=1 / 0.98)
    s3 = make("SPY", "UST10Y", margin=1.02)
    # one security issue: the netting formula is the single-trade formula
    for t in (s1, s2):
        assert S.netted_e_star([t])["e_star"] == pytest.approx(S.comprehensive_e_star(t)["e_star"])
    # SPY lent (+) and the note held (-) offset in the net term
    h_spy, h_ust = 0.20 * np.sqrt(0.5), 0.04 * np.sqrt(0.5)
    spy, ust = 1e8, 1e8 / 0.98
    net = abs(spy * h_spy - ust * h_ust)
    gross = spy * h_spy + ust * h_ust
    expected = 2e8 - (1.02e8 + ust) + 0.4 * net + 0.6 * gross / np.sqrt(2)
    out = S.netted_e_star([s1, s2])
    assert out["n_issues"] == 2 and out["e_star"] == pytest.approx(expected)
    assert (
        out["e_star"] < S.comprehensive_e_star(s1)["e_star"] + S.comprehensive_e_star(s2)["e_star"]
    )
    # SPY against the note under a netting agreement recognises the offset; CRE22.46 does not
    assert S.netted_e_star([s3])["e_star"] < S.comprehensive_e_star(s3)["e_star"]


# ---- configuration and the run --------------------------------------------------------------


def test_config_haircut_becomes_margin_and_both_is_an_error():
    t = S.SFT.from_config(
        {"id": "x", "type": "reverse_repo", "lent": "cash", "collateral": "UST10Y",
         "notional": 1e8, "haircut": 0.02},
        5,
    )  # fmt: skip
    assert t.margin == pytest.approx(1 / 0.98) and t.haircut == pytest.approx(0.02)
    with pytest.raises(ValueError, match="exactly one"):
        S.SFT.from_config(
            {"id": "x", "type": "repo", "lent": "cash", "collateral": "UST10Y",
             "notional": 1e8, "haircut": 0.02, "margin": 1.02},
            5,
        )  # fmt: skip
    with pytest.raises(ValueError, match="unknown SFT asset"):
        S.Asset.parse("gold")


def test_run_sft_on_the_base_config(base_cfg, curve_vd):
    curve, vd = curve_vd
    cfg = copy.deepcopy(base_cfg["sft"])
    run = S.run_sft(cfg, HullWhite(0.03, 0.01, curve), FX, EQ, CORR, vd, 2_000, SEED)
    summary = run.summary.set_index("netting_set")
    assert list(summary.index) == ["S1", "S2", "S3", "S1+S2"]
    assert 0.0 < summary.loc["S1+S2", "netting_benefit"] < 1.0
    assert summary.loc["S1+S2", "e_star"] < summary.loc[["S1", "S2"], "e_star"].sum()
    sw = run.sweeps
    # one base point per sweep and trade; trade-term sweeps reuse the base paths exactly
    assert (sw.groupby(["sweep", "netting_set"])["is_base"].sum() == 1).all()
    for name in ("haircut", "margin", "collateral_maturity", "mpor_business_days"):
        for tid, g in sw[(sw["sweep"] == name) & sw["is_base"]].groupby("netting_set"):
            assert g["epe"].iloc[0] == pytest.approx(summary.loc[tid, "epe"], rel=1e-12)
