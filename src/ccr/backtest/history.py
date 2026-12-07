"""Daily market history for the backtests: curves, zero rates, spots, point-in-time
calibration.

The CMT curve is bootstrapped once on every date with all 11 Treasury yields; zero rates
at fixed maturities are read off it. A backtest date must also have EUR/USD and SPY (raw
and adjusted close), so ``dates`` is the set of common dates of all of them.

``estimates(d)`` recalibrates every model parameter with data up to and including ``d``
only (the window of ``calibration.window_years`` ending on ``d``), with the same code as
the base calibration. ``market(d)`` is the time-0 market on ``d``: Hull-White on that
day's curve, spots of that day, the point-in-time parameters, and the flat EUR rate of
the config (a stated limitation: the EUR rate is not a history in the snapshot).

Rates as continuously compounded decimals, times in years (ACT/365F).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ccr.curves.bootstrap import bootstrap_treasury
from ccr.curves.curve import DiscountCurve
from ccr.data.market import CMT_SERIES, MarketData
from ccr.dates import tenor_to_months
from ccr.models.calibration import Estimates, estimate
from ccr.models.hull_white import HullWhite
from ccr.models.params import estr_to_continuous
from ccr.models.scenario import GBMSpec
from ccr.products.base import Market

# maturities (years) of the CMT inputs: the zero-rate tenors of the VaR scenarios
CMT_TENORS = np.array([tenor_to_months(t) / 12.0 for t in CMT_SERIES])


@dataclass
class History:
    """Clean daily market history on the dates a backtest can use."""

    curves: dict[pd.Timestamp, DiscountCurve]  # every date with all CMT yields
    zeros: pd.DataFrame  # same dates x tenors (years), continuous decimals
    fx: pd.Series  # USD per EUR (own dates)
    spy: pd.Series  # SPY close (own dates)
    spy_adj: pd.Series  # SPY dividend-adjusted close (own dates)
    dates: pd.DatetimeIndex  # dates with a curve, EUR/USD, SPY and adjusted SPY
    cfg: dict[str, Any]
    cache: dict[pd.Timestamp, Estimates] = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, md: MarketData, cfg: dict[str, Any]) -> History:
        ccfg = cfg["calibration"]
        tenors = sorted(
            {float(t) for t in ccfg["hw_report_tenors"]}
            | {float(t) for t in ccfg["hw_fit_tenors"]}
            | {float(ccfg["rate_proxy_tenor"])}
            | {float(t) for t in CMT_TENORS}
        )
        cmt = md.history(list(CMT_SERIES.values())).dropna()
        curves: dict[pd.Timestamp, DiscountCurve] = {}
        rows = []
        for d, row in cmt.iterrows():
            quotes = {tenor: float(row[sid]) / 100.0 for tenor, sid in CMT_SERIES.items()}
            c = bootstrap_treasury(d, quotes, report=False).curve
            curves[pd.Timestamp(d)] = c
            rows.append(np.asarray(c.zero(np.asarray(tenors))))
        zeros = pd.DataFrame(rows, index=cmt.index, columns=tenors)
        fx = md.history(["DEXUSEU"])["DEXUSEU"].dropna()
        spy = md.history(["SPY"])["SPY"].dropna()
        adj = md.history(["SPY_ADJ"])["SPY_ADJ"].dropna()
        dates = zeros.index.intersection(fx.index).intersection(spy.index)
        dates = pd.DatetimeIndex(dates.intersection(adj.index)).sort_values()
        return cls(curves, zeros, fx, spy, adj, dates, cfg)

    def window_start(self, d: pd.Timestamp) -> pd.Timestamp:
        return pd.Timestamp(d) - pd.DateOffset(years=int(self.cfg["calibration"]["window_years"]))

    def estimates(self, d: pd.Timestamp) -> Estimates:
        """Every model parameter from the calibration window ending on ``d``."""
        return _estimates(self, pd.Timestamp(d))

    def market(self, d: pd.Timestamp, est: Estimates | None = None) -> Market:
        """Time-0 market on ``d`` with point-in-time parameters."""
        d = pd.Timestamp(d)
        est = est or self.estimates(d)
        eur = estr_to_continuous(float(self.cfg["models"]["fx"]["eur_rate_estr_pct"]))
        return Market(
            HullWhite(est.a, est.sigma, self.curves[d]),
            GBMSpec(float(self.fx[d]), est.fx_vol, eur),
            GBMSpec(float(self.spy[d]), est.equity_vol, est.dividend_yield),
            est.corr,
        )

    def zero_changes(self, tenors: np.ndarray) -> pd.DataFrame:
        """Zero-rate changes at ``tenors`` between consecutive backtest dates."""
        return self.zeros.loc[self.dates, list(tenors)].diff()


def _estimates(h: History, d: pd.Timestamp) -> Estimates:
    if d not in h.cache:
        start = h.window_start(d)
        h.cache[d] = estimate(
            h.zeros.loc[start:d],
            h.fx.loc[start:d],
            h.spy_adj.loc[start:d],
            h.spy.loc[:d],
            h.spy_adj.loc[:d],
            d,
            h.cfg["calibration"],
        )
    return h.cache[d]
