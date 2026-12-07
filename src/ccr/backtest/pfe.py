"""PFE backtest: the model's 1-month value distribution against what happened.

For each start date d in the data window:

1. Recalibrate every model parameter with data up to d only (point in time, the same
   3-year window and code as the base calibration).
2. Strike the portfolio of ``config/portfolio.yaml`` at market on d: swaps at par, FX
   forwards at the forward rate, the SPY option at the money. The composition is fixed;
   the strikes are reset on every start date (a hypothetical portfolio, as in the Basel
   Committee's "Sound practices for backtesting counterparty credit risk models",
   December 2010).
3. Simulate the risk factors from d to the horizon end e (1 month by default) and value
   every trade there: the model's distribution of portfolio value at e.
4. Revalue the same trades on the actual curve and spots of e.

Each row also records the point-in-time parameters, whether the Hull-White mean
reversion sits at a bound of its fit, and the model over historical zero-rate vol at the
shortest and longest fit tenor (2Y and 10Y): the backtest results are read against them.

An exceedance is a realized value above the model's 97.5% quantile, which is the 97.5%
PFE whenever that quantile is positive (always here: the book is struck near zero value
and its value spreads both ways). The lower 2.5% tail is counted too: it is the
counterparty's side of the same distribution. The probability integral transform
u = F_model(realized) is uniform on [0, 1] if the model is right. The standardized
outcome z = (realized - model mean) / model standard deviation has mean 0 and standard
deviation 1 if the model is right: its standard deviation measures whether the model's
spread is too narrow (above 1) or too wide (below 1), using every window, not only the
tail ones.

Each netting set is backtested as a whole and each trade on its own; single trades test
one risk factor model at a time (a payer swap the upper tail of rates, the receiver the
lower tail).

Monthly start dates with a 1-month horizon give windows that do not overlap. Weekly start
dates with the same horizon give about four times as many windows, but each shares most
of its market move with its neighbours: the outcomes are not independent, which the
binomial Kupiec test assumes. ``overlap_analysis`` shows the effect.

Values in USD from the bank's side; times in years.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ccr.backtest import stats
from ccr.backtest.history import History
from ccr.backtest.revalue import MarketState, value
from ccr.dates import year_fraction
from ccr.models.calibration import a_at_bound
from ccr.models.scenario import simulate
from ccr.products.portfolio import load_portfolio


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    end: pd.Timestamp


def windows(
    dates: pd.DatetimeIndex, first: pd.Timestamp, horizon_months: int, freq: str
) -> list[Window]:
    """Backtest windows: the last date of each month (``monthly``) or week (``weekly``,
    weeks ending Friday) from ``first`` on, each ending on the last date on or before
    start + ``horizon_months`` calendar months. Windows that would run past the last date
    are dropped."""
    periods = {"monthly": "M", "weekly": "W-FRI"}
    if freq not in periods:
        raise ValueError(f"freq must be monthly or weekly, got {freq!r}")
    s = pd.Series(dates[dates >= pd.Timestamp(first)])
    starts = s.groupby(s.dt.to_period(periods[freq])).max()
    out = []
    for d in starts:
        target = d + pd.DateOffset(months=horizon_months)
        if target > dates[-1]:
            break
        out.append(Window(pd.Timestamp(d), pd.Timestamp(dates[dates <= target][-1])))
    return out


def run_window(
    h: History,
    w: Window,
    portfolio_path: Path,
    n_paths: int,
    seed: int,
    q: float,
    antithetic: bool = True,
) -> list[dict[str, Any]]:
    """One row per portfolio (each netting set and each trade) for one window."""
    est = h.estimates(w.start)
    m0 = h.market(w.start, est)
    pf = load_portfolio(portfolio_path, w.start, m0)
    t = year_fraction(w.start, w.end)
    sc = simulate(m0.model, m0.fx, m0.eq, m0.corr, np.array([0.0, t]), n_paths, seed, antithetic)
    state = MarketState.from_curve(t, h.curves[w.end], h.fx[w.end], h.spy[w.end])
    sim, real, v0 = {}, {}, {}
    groups: dict[str, tuple[str, list[str]]] = {}
    for ns_name, ns in pf.netting_sets.items():
        groups[ns_name] = ("netting set", [tr.trade_id for tr in ns.trades])
    for _, tr in pf.trades():
        sim[tr.trade_id] = tr.price(t, sc)
        real[tr.trade_id] = float(value(tr, state, m0)[0])
        v0[tr.trade_id] = tr.price_t0(m0)
        groups[tr.trade_id] = ("trade", [tr.trade_id])
    fit = est.fit.set_index("tenor_years")
    used = fit.index[fit["used_in_fit"]]
    ratio = fit["model_vol_bp"] / fit["hist_vol_bp"]
    rows = []
    for name, (kind, ids) in groups.items():
        s = np.sum([sim[i] for i in ids], axis=0)
        r = sum(real[i] for i in ids)
        lo, hi = np.quantile(s, [1.0 - q, q])
        rows.append(
            {
                "start": w.start,
                "end": w.end,
                "horizon": t,
                "portfolio": name,
                "kind": kind,
                "v0": sum(v0[i] for i in ids),
                "sim_mean": float(s.mean()),
                "sim_std": float(s.std(ddof=1)),
                "q_lo": float(lo),
                "q_hi": float(hi),
                "pfe": max(float(hi), 0.0),
                "realized": r,
                "exceed_hi": bool(r > hi),
                "exceed_lo": bool(r < lo),
                "pit": float(np.mean(s <= r)),
                "hw_a": est.a,
                "hw_sigma": est.sigma,
                "hw_a_at_bound": a_at_bound(est.a),
                "model_hist_vol_short": float(ratio[used.min()]),
                "model_hist_vol_long": float(ratio[used.max()]),
                "fx_vol": est.fx_vol,
                "equity_vol": est.equity_vol,
            }
        )
    return rows


def run_backtest(h: History, cfg: dict[str, Any], portfolio_path: Path, freq: str) -> pd.DataFrame:
    """Every window of one start-date frequency, one row per (window, portfolio)."""
    b = cfg["backtest"]["pfe"]
    ws = windows(h.dates, pd.Timestamp(b["first_start"]), int(b["horizon_months"]), freq)
    rows: list[dict[str, Any]] = []
    for w in ws:
        rows += run_window(
            h,
            w,
            portfolio_path,
            int(b["n_paths"]),
            int(cfg["seed"]),
            float(b["quantile"]),
            bool(cfg["simulation"]["antithetic"]),
        )
    out = pd.DataFrame(rows)
    out.insert(0, "frequency", freq)
    return out


def summarize(res: pd.DataFrame, q: float, tl: dict[str, float]) -> pd.DataFrame:
    """Per portfolio: exceedances in each tail, Kupiec, Christoffersen, zone."""
    rows = []
    p = 1.0 - q
    for (freq, name), g in res.groupby(["frequency", "portfolio"], sort=False):
        g = g.sort_values("start")
        n = len(g)
        row: dict[str, Any] = {
            "frequency": freq,
            "portfolio": name,
            "kind": g["kind"].iloc[0],
            "n": n,
            "first_start": g["start"].min(),
            "last_end": g["end"].max(),
            "expected": n * p,
        }
        for tail in ("hi", "lo"):
            hits = g[f"exceed_{tail}"].to_numpy(bool)
            x = int(hits.sum())
            lr, pv = stats.kupiec_pof(n, x, p)
            _, pind = stats.christoffersen_independence(hits)
            row |= {
                f"x_{tail}": x,
                f"kupiec_lr_{tail}": lr,
                f"kupiec_p_{tail}": pv,
                f"christoffersen_p_{tail}": pind,
                f"zone_{tail}": stats.traffic_light(n, x, p, **tl),
            }
        row["pit_mean"] = float(g["pit"].mean())
        z = (g["realized"] - g["sim_mean"]) / g["sim_std"]
        row["z_mean"] = float(z.mean())  # 0 if the model is centred right
        row["z_std"] = float(z.std(ddof=1))  # 1 if the model's spread is right
        rows.append(row)
    return pd.DataFrame(rows)


def nonoverlap_step(starts: pd.Series, ends: pd.Series) -> int:
    """Smallest k such that window i + k starts on or after window i ends, for every i."""
    s, e = starts.to_numpy(), ends.to_numpy()
    for k in range(1, len(s)):
        if np.all(s[k:] >= e[:-k]):
            return k
    return len(s)


def overlap_analysis(res: pd.DataFrame, q: float) -> pd.DataFrame:
    """For overlapping windows: the naive Kupiec test on every window against the same
    test on interleaved subsamples that do not overlap (window j, j + k, j + 2k, ...),
    plus the lag-1 autocorrelation of the exceedance indicators."""
    p = 1.0 - q
    rows = []
    for (freq, name), g in res.groupby(["frequency", "portfolio"], sort=False):
        g = g.sort_values("start").reset_index(drop=True)
        k = nonoverlap_step(g["start"], g["end"])
        for tail in ("hi", "lo"):
            hits = g[f"exceed_{tail}"].to_numpy(bool)
            n, x = len(hits), int(hits.sum())
            _, p_naive = stats.kupiec_pof(n, x, p)
            sub = []
            for j in range(k):
                hj = hits[j::k]
                sub.append((len(hj), int(hj.sum()), stats.kupiec_pof(len(hj), int(hj.sum()), p)[1]))
            ac = (
                float(np.corrcoef(hits[:-1], hits[1:])[0, 1])
                if 0 < x < n and hits[:-1].std() > 0 and hits[1:].std() > 0
                else 0.0
            )
            rows.append(
                {
                    "frequency": freq,
                    "portfolio": name,
                    "tail": tail,
                    "n": n,
                    "x": x,
                    "rate": x / n,
                    "kupiec_p_naive": p_naive,
                    "christoffersen_p": stats.christoffersen_independence(hits)[1],
                    "lag1_autocorr": ac,
                    "subsamples": k,
                    "sub_n_min": min(s[0] for s in sub),
                    "sub_x_min": min(s[1] for s in sub),
                    "sub_x_max": max(s[1] for s in sub),
                    "sub_kupiec_p_min": min(s[2] for s in sub),
                    "sub_kupiec_p_max": max(s[2] for s in sub),
                }
            )
    return pd.DataFrame(rows)
