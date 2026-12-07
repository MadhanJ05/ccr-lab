"""Historical (real-world) calibration of the risk factor models.

This is a real-world calibration, the standard choice for PFE: volatilities and
correlations come from historical daily changes. A risk-neutral CVA desk would instead
calibrate Hull-White to swaption volatilities, which are not freely available.

Hull-White (a, sigma). Under the model the continuously compounded zero yield of maturity
tau moves by dy(tau) = (B(tau) / tau) dx, so its volatility is

    vol_y(tau) = sigma * B(tau) / tau,      B(tau) = (1 - e^{-a tau}) / a.

Every day in the window the CMT curve is bootstrapped, and the daily changes of zero rates
at fixed maturities give the historical volatility term structure. (a, sigma) minimize
the squared gap between model and historical vols on the fit tenors (2Y to 10Y by default).

Why not the 3M bill? In the 3-year window, 3M yields moved with an annualized vol of
about 34 bp against about 83 bp for the 10Y, because the policy rate anchors the front
end. A one-factor model with positive mean reversion always has vol_y falling with
maturity, so pairing 3M with 10Y implies a < 0. Fitting the 2Y to 10Y segment, which is
where the swaps in the portfolio take their risk, gives a stable positive a.

Other inputs:
- FX and equity vols: annualized standard deviation of daily log returns (USD per EUR,
  dividend-adjusted SPY), sqrt(252) scaling.
- Correlation: daily changes of the 2Y zero rate (proxy for the rate factor), EUR/USD log
  returns and SPY log returns, on the dates where all three are observed.
- Dividend yield: trailing one-year log return of the adjusted close minus that of the
  close.
- Spot values and credit spreads: values on the valuation date.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ccr.curves.bootstrap import bootstrap_treasury
from ccr.data.market import CMT_SERIES, MarketData
from ccr.models.params import MarketParams, Param
from ccr.models.scenario import check_correlation

log = logging.getLogger(__name__)


A_BOUNDS = (1e-4, 3.0)  # range of the mean reversion fit (1/year)


def a_at_bound(a: float) -> bool:
    """True when a fitted mean reversion sits at (within 1% of) a bound of its range."""
    return a <= 1.01 * A_BOUNDS[0] or a >= 0.99 * A_BOUNDS[1]


def hw_model_vol(a: float, sigma: float, tau: np.ndarray) -> np.ndarray:
    """Model volatility of the tau-year zero yield: sigma * B(tau) / tau."""
    tau = np.asarray(tau, dtype=float)
    return sigma * (-np.expm1(-a * tau) / a) / tau


def daily_zero_rates(
    md: MarketData, start: pd.Timestamp, end: pd.Timestamp, tenors: Sequence[float]
) -> pd.DataFrame:
    """Bootstrap the CMT curve on every complete date in [start, end] and read zero rates.

    Returns dates x tenors, continuously compounded decimals.
    """
    hist = md.history(list(CMT_SERIES.values()), start, end).dropna()
    rows = []
    for d, row in hist.iterrows():
        quotes = {tenor: float(row[sid]) / 100.0 for tenor, sid in CMT_SERIES.items()}
        curve = bootstrap_treasury(d, quotes, report=False).curve
        rows.append(np.asarray(curve.zero(np.asarray(tenors, dtype=float))))
    return pd.DataFrame(rows, index=hist.index, columns=list(tenors))


def fit_hull_white(
    zero_changes: pd.DataFrame, fit_tenors: Sequence[float], periods_per_year: float = 252.0
) -> tuple[float, float, pd.DataFrame]:
    """Least-squares fit of (a, sigma) to the volatility term structure of zero yields.

    ``zero_changes`` holds daily changes (decimal) with tenors in years as columns.
    Returns (a, sigma, table of historical vs model vol in bp for every column).
    """
    vol = zero_changes.std(ddof=1) * np.sqrt(periods_per_year)
    tau = np.asarray(fit_tenors, dtype=float)
    target = vol[list(fit_tenors)].to_numpy()

    def resid(p: np.ndarray) -> np.ndarray:
        return hw_model_vol(p[0], p[1], tau) - target

    res = least_squares(
        resid, x0=[0.05, float(target.mean())], bounds=([A_BOUNDS[0], 1e-6], [A_BOUNDS[1], 1.0])
    )
    a, sigma = float(res.x[0]), float(res.x[1])
    if a_at_bound(a):
        log.warning("Hull-White a=%.4g is at a bound of the fit; check the fit tenors", a)
    cols = np.asarray(zero_changes.columns, dtype=float)
    table = pd.DataFrame(
        {
            "tenor_years": cols,
            "hist_vol_bp": 1e4 * vol.to_numpy(),
            "model_vol_bp": 1e4 * hw_model_vol(a, sigma, cols),
            "used_in_fit": np.isin(cols, tau),
        }
    )
    return a, sigma, table


def annualized_vol(levels: pd.Series, periods_per_year: float = 252.0) -> float:
    """Annualized standard deviation of daily log returns of a price series."""
    r = np.log(levels.dropna()).diff().dropna()
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def trailing_dividend_yield(
    close: pd.Series, adj_close: pd.Series, end: pd.Timestamp, years: float = 1.0
) -> float:
    """Continuous dividend yield from the gap between adjusted and raw price returns.

    q = [ln(adj_1 / adj_0) - ln(close_1 / close_0)] / (t_1 - t_0), where t_1 is the last
    date on or before ``end`` and t_0 the last date on or before ``end - years``.
    """
    both = pd.concat([close.rename("c"), adj_close.rename("a")], axis=1).dropna().loc[:end]
    before = both.loc[: end - pd.DateOffset(months=round(12 * years))]
    if before.empty:
        raise ValueError("not enough price history for the dividend yield window")
    r0, r1 = before.iloc[-1], both.iloc[-1]
    span = (both.index[-1] - before.index[-1]).days / 365.0
    return float((np.log(r1["a"] / r0["a"]) - np.log(r1["c"] / r0["c"])) / span)


@dataclass(frozen=True)
class Estimates:
    """Model parameters estimated from one calibration window, without provenance.

    ``calibrate`` wraps these with sources and hashes for the valuation date; the backtests
    call ``estimate`` directly to recalibrate point in time on every start date.
    """

    a: float  # Hull-White mean reversion, 1/year
    sigma: float  # Hull-White short-rate vol, decimal per sqrt(year)
    fx_vol: float  # EUR/USD, decimal per sqrt(year)
    equity_vol: float  # SPY (dividend adjusted), decimal per sqrt(year)
    dividend_yield: float  # continuous, per year
    corr: NDArray[np.float64]  # (rates, fx, equity)
    n_corr: int  # common dates behind the correlation
    fit: pd.DataFrame  # historical vs model zero-rate vol by tenor


def estimate(
    zeros: pd.DataFrame,
    fx: pd.Series,
    equity_adj: pd.Series,
    close: pd.Series,
    adj_close: pd.Series,
    end: pd.Timestamp,
    ccfg: dict[str, Any],
) -> Estimates:
    """Estimate every model parameter from one window of daily data.

    ``zeros``: zero rates (continuous decimals) on every CMT date of the window, one column
    per tenor in years, covering at least ``hw_report_tenors``, ``hw_fit_tenors`` and
    ``rate_proxy_tenor``. ``fx`` and ``equity_adj``: EUR/USD and dividend-adjusted SPY
    over the window (NaN allowed). ``close`` and ``adj_close``: SPY history up to ``end``
    for the trailing dividend yield. ``ccfg`` is the ``calibration`` block of the config.
    """
    ppy = float(ccfg["periods_per_year"])
    report_tenors = [float(t) for t in ccfg["hw_report_tenors"]]
    fit_tenors = [float(t) for t in ccfg["hw_fit_tenors"]]
    proxy = float(ccfg["rate_proxy_tenor"])
    a, sigma, fit = fit_hull_white(zeros.diff().dropna()[report_tenors], fit_tenors, ppy)
    q = trailing_dividend_yield(close, adj_close, end, float(ccfg["dividend_window_years"]))
    lv = pd.concat(
        [zeros[proxy].rename("rates"), fx.rename("fx"), equity_adj.rename("equity")],
        axis=1,
        sort=True,
    ).dropna()
    ch = pd.DataFrame(
        {
            "rates": lv["rates"].diff(),
            "fx": np.log(lv["fx"]).diff(),
            "equity": np.log(lv["equity"]).diff(),
        }
    ).dropna()
    corr = ch.corr().to_numpy()
    check_correlation(corr)
    return Estimates(
        a=a,
        sigma=sigma,
        fx_vol=annualized_vol(fx, ppy),
        equity_vol=annualized_vol(equity_adj, ppy),
        dividend_yield=q,
        corr=corr,
        n_corr=len(ch),
        fit=fit,
    )


def calibrate(
    cfg: dict[str, Any],
    md: MarketData,
    valuation_date: pd.Timestamp,
    manifest: dict[str, Any],
    snapshot_rel: str,
) -> MarketParams:
    """Derive every market parameter for ``valuation_date`` from clean market data."""
    ccfg = cfg["calibration"]
    series_cfg = cfg["data"]["series"]
    vd = pd.Timestamp(valuation_date)
    start = vd - pd.DateOffset(years=int(ccfg["window_years"]))
    ppy = float(ccfg["periods_per_year"])
    asof = f"{vd:%Y-%m-%d}"

    def raw(*sids: str) -> dict[str, str]:
        files = {f"{series_cfg[s].get('file', series_cfg[s]['source'])}.csv" for s in sids}
        return {f: manifest["files"][f]["sha256"] for f in sorted(files)}

    def desc(sid: str) -> str:
        src = "FRED" if series_cfg[sid]["source"] == "fred" else "Yahoo Finance via yfinance"
        return f"{series_cfg[sid]['description']} ({sid}), {src}"

    params: dict[str, Param] = {}
    window = f"daily data {start:%Y-%m-%d} to {asof}"

    # Hull-White from the zero-rate volatility term structure
    report_tenors = [float(t) for t in ccfg["hw_report_tenors"]]
    fit_tenors = [float(t) for t in ccfg["hw_fit_tenors"]]
    proxy = float(ccfg["rate_proxy_tenor"])
    tenors = sorted(set(report_tenors) | set(fit_tenors) | {proxy})
    zeros = daily_zero_rates(md, start, vd, tenors)
    fx_hist = md.history(["DEXUSEU"], start, vd)["DEXUSEU"]
    eq_hist = md.history(["SPY_ADJ"], start, vd)["SPY_ADJ"]
    both = md.history(["SPY", "SPY_ADJ"], None, vd)
    est = estimate(zeros, fx_hist, eq_hist, both["SPY"], both["SPY_ADJ"], vd, ccfg)
    a, sigma, fit = est.a, est.sigma, est.fit
    cmt = list(CMT_SERIES.values())
    hw_method = (
        f"least squares fit of sigma*B(tau)/tau to the annualized vol of daily zero-rate changes "
        f"at {fit_tenors} years; zero rates bootstrapped daily from CMT yields; {window}"
    )
    params["hw_a"] = Param(
        a,
        "1/year",
        "Hull-White mean reversion",
        "Treasury CMT yields, FRED (H.15)",
        asof,
        hw_method,
        raw(*cmt),
    )
    params["hw_sigma"] = Param(
        sigma,
        "decimal per sqrt(year)",
        "Hull-White short-rate volatility (normal)",
        "Treasury CMT yields, FRED (H.15)",
        asof,
        hw_method,
        raw(*cmt),
    )

    # spots and spreads on the valuation date
    spot = md.on(vd, ["DEXUSEU", "SPY", "BAMLC0A4CBBB", "BAMLC0A3CA"])
    params["fx_spot"] = Param(
        float(spot["DEXUSEU"]),
        "USD per EUR",
        "EUR/USD spot",
        desc("DEXUSEU"),
        asof,
        "value on valuation date",
        raw("DEXUSEU"),
    )
    params["equity_spot"] = Param(
        float(spot["SPY"]),
        "USD",
        "SPY close",
        desc("SPY"),
        asof,
        "value on valuation date",
        raw("SPY"),
    )
    params["spread_bbb"] = Param(
        float(spot["BAMLC0A4CBBB"]) / 100.0,
        "decimal",
        "BBB credit spread (CDS proxy for counterparty A)",
        desc("BAMLC0A4CBBB"),
        asof,
        "value on valuation date, percent / 100",
        raw("BAMLC0A4CBBB"),
    )
    params["spread_a"] = Param(
        float(spot["BAMLC0A3CA"]) / 100.0,
        "decimal",
        "A credit spread (CDS proxy for counterparty B)",
        desc("BAMLC0A3CA"),
        asof,
        "value on valuation date, percent / 100",
        raw("BAMLC0A3CA"),
    )

    # vols and dividend yield
    params["fx_vol"] = Param(
        est.fx_vol,
        "decimal per sqrt(year)",
        "EUR/USD volatility",
        desc("DEXUSEU"),
        asof,
        f"std of daily log returns x sqrt({ppy:g}); {window}",
        raw("DEXUSEU"),
    )
    params["equity_vol"] = Param(
        est.equity_vol,
        "decimal per sqrt(year)",
        "SPY volatility",
        desc("SPY_ADJ"),
        asof,
        f"std of daily log returns of the adjusted close x sqrt({ppy:g}); {window}",
        raw("SPY_ADJ"),
    )
    dy_years = float(ccfg["dividend_window_years"])
    params["equity_dividend_yield"] = Param(
        est.dividend_yield,
        "decimal per year (continuous)",
        "SPY dividend yield",
        f"{desc('SPY')} and {desc('SPY_ADJ')}",
        asof,
        f"trailing {dy_years:g}-year log return of adjusted close minus close",
        raw("SPY", "SPY_ADJ"),
    )

    # correlation of daily shocks on common dates
    corr = est.corr
    corr_meta = {
        "method": (
            f"Pearson correlation of daily changes on {est.n_corr} common dates ({window}): "
            f"{proxy:g}Y zero rate change (rate factor proxy), EUR/USD log return, "
            "SPY adjusted log return"
        ),
        "asof": asof,
        "raw_files": raw(*cmt, "DEXUSEU", "SPY_ADJ"),
    }

    return MarketParams(
        valuation_date=asof,
        snapshot=snapshot_rel,
        window_start=f"{start:%Y-%m-%d}",
        window_end=asof,
        params=params,
        correlation=[[float(v) for v in row] for row in corr],
        correlation_meta=corr_meta,
        hw_vol_fit=[
            {k: (bool(v) if k == "used_in_fit" else float(v)) for k, v in r.items()}
            for r in fit.to_dict("records")
        ],
    )
