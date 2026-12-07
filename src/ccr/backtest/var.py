"""Historical-simulation VaR and ES with full revaluation, and their backtest.

Portfolio: every trade of ``config/portfolio.yaml`` (both netting sets), struck at market
on each test day t, the same hypothetical constant portfolio as the PFE backtest.

Scenarios: the ``window_days`` daily changes of the risk factors ending on t, between
consecutive backtest dates (dates with a curve, EUR/USD and SPY):

- rates: change of the zero rate at the 11 CMT maturities (absolute, so negative and
  near-zero rates need no special handling), linear in maturity in between
- EUR/USD and SPY: log returns of the spot (SPY close, the option's underlying)

Each scenario applies one historical change to t's market and revalues every trade one
step later, at t + h with h the gap to the next backtest date, so the P&L includes the
time decay (carry and roll-down at constant maturity) as the realized P&L does. Pricing
parameters (vols, dividend yield, Hull-White terms of the option variance) are those of
t's point-in-time calibration and are not shocked.

Realized (hypothetical) P&L: the same trades revalued on the actual curve and spots of
the next date. An exception is a realized loss larger than the 99% VaR. 97.5% ES is
reported alongside: for a normal distribution it is close to the 99% VaR (2.338 against
2.326 standard deviations), which is why the Basel market risk framework (FRTB) moved
from one to the other.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ccr.backtest import stats
from ccr.backtest.history import CMT_TENORS, History
from ccr.backtest.revalue import MarketState, value
from ccr.dates import year_fraction
from ccr.products.portfolio import load_portfolio


def backtest_positions(n_dates: int, window: int, test_days: int) -> range:
    """Positions (in the backtest dates) of the test days: the last ``test_days`` dates
    that have a next date and ``window`` changes before them."""
    last = n_dates - 2
    first = last - test_days + 1
    if first < window:
        raise ValueError("not enough history for the VaR window and the test period")
    return range(first, last + 1)


def run_var_backtest(h: History, cfg: dict[str, Any], portfolio_path: Path) -> pd.DataFrame:
    """One row per test day: VaR, ES, realized P&L, exception flag."""
    v = cfg["backtest"]["var"]
    alpha, alpha_es = float(v["confidence"]), float(v["es_confidence"])
    window = int(v["window_days"])
    dates = h.dates
    dz = h.zero_changes(CMT_TENORS).to_numpy()
    rfx = np.log(h.fx.loc[dates].to_numpy())
    req = np.log(h.spy.loc[dates].to_numpy())
    rfx = np.r_[np.nan, np.diff(rfx)]
    req = np.r_[np.nan, np.diff(req)]
    rows = []
    for i in backtest_positions(len(dates), window, int(v["test_days"])):
        t, t1 = dates[i], dates[i + 1]
        m0 = h.market(t)
        pf = load_portfolio(portfolio_path, t, m0)
        trades = [tr for _, tr in pf.trades()]
        step = year_fraction(t, t1)
        sl = slice(i - window + 1, i + 1)  # changes ending on t
        scen = MarketState.shifted(
            step,
            h.curves[t],
            CMT_TENORS,
            dz[sl],
            float(h.fx[t]) * np.exp(rfx[sl]),
            float(h.spy[t]) * np.exp(req[sl]),
        )
        real = MarketState.from_curve(step, h.curves[t1], h.fx[t1], h.spy[t1])
        v0 = sum(tr.price_t0(m0) for tr in trades)
        pnl = sum(value(tr, scen, m0) for tr in trades) - v0
        realized = float(sum(value(tr, real, m0)[0] for tr in trades) - v0)
        var = stats.empirical_var(pnl, alpha)
        rows.append(
            {
                "date": t,
                "next_date": t1,
                "v0": v0,
                "var": var,
                "es": stats.empirical_es(pnl, alpha_es),
                "scenario_pnl_mean": float(pnl.mean()),
                "realized_pnl": realized,
                "exception": bool(-realized > var),
                "first_scenario": dates[i - window],
            }
        )
    return pd.DataFrame(rows)


def summarize_var(days: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Exceptions, Kupiec, Christoffersen and the traffic-light zone."""
    v = cfg["backtest"]["var"]
    p = 1.0 - float(v["confidence"])
    tl = cfg["backtest"]["traffic_light"]
    hits = days["exception"].to_numpy(bool)
    n, x = len(hits), int(hits.sum())
    lr, pv = stats.kupiec_pof(n, x, p)
    amber, red = stats.zone_bounds(n, p, **tl)
    return pd.DataFrame(
        [
            {
                "first_day": days["date"].min(),
                "last_day": days["date"].max(),
                "n": n,
                "confidence": float(v["confidence"]),
                "expected": n * p,
                "exceptions": x,
                "kupiec_lr": lr,
                "kupiec_p": pv,
                "christoffersen_p": stats.christoffersen_independence(hits)[1],
                "zone": stats.traffic_light(n, x, p, **tl),
                "amber_from": amber,
                "red_from": red,
                "mean_var": float(days["var"].mean()),
                "mean_es": float(days["es"].mean()),
                "es_over_var": float((days["es"] / days["var"]).mean()),
                "realized_std": float(days["realized_pnl"].std(ddof=1)),
                "worst_loss": float(-days["realized_pnl"].min()),
            }
        ]
    )
