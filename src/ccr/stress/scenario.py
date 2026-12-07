"""Map the Fed scenario variables to the engine's risk factors.

Each quarter of the scenario becomes an instantaneous shock to today's market, measured
from the scenario's jump-off quarter (the last historical quarter):

- Rates: the changes in the 3-month, 5-year and 10-year Treasury yields, interpolated
  linearly in maturity between 0.25, 5 and 10 years and held flat outside, are added to
  the CMT par yields of the valuation date. The curve is then bootstrapped again.
- FX: EUR/USD spot moves by the scenario's percentage change in USD per euro.
- Equity: SPY moves by the percentage change in the Dow Jones Total Stock Market Index.
- Credit: the BBB spread is the BBB corporate yield minus the 10-year Treasury yield. A
  counterparty whose spread proxy is BBB gets the scenario's change in that spread; other
  ratings move in proportion to their spread: s' = s (1 + dS_BBB / s_BBB), with s_BBB the
  BBB spread on the valuation date.

Volatilities, correlations and the Hull-White parameters stay at their calibrated values:
the stress moves market levels, not the model. Rates in decimals, times in years.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ccr.curves.bootstrap import bootstrap_treasury
from ccr.cva.cva import CreditCurve
from ccr.dates import tenor_to_months
from ccr.products.base import Market

FACTORS = ("rates", "fx", "equity", "credit")
RATE_KNOTS = {"t3m": 0.25, "t5y": 5.0, "t10y": 10.0}  # scenario variable -> maturity (years)


@dataclass(frozen=True)
class Shock:
    """One scenario quarter as changes from the jump-off quarter."""

    quarter: str
    rate_change: tuple[float, float, float]  # 3M, 5Y, 10Y, decimals
    equity_return: float  # level ratio - 1
    fx_return: float
    bbb_spread: float  # BBB yield - 10Y yield in the scenario, decimal
    bbb_spread_change: float  # change from the jump-off, decimal

    def rate_shift(self, tenor_years: float | np.ndarray) -> float | np.ndarray:
        """Change in the par yield at ``tenor_years``: linear between the knots, flat
        outside."""
        return np.interp(tenor_years, list(RATE_KNOTS.values()), self.rate_change)

    @classmethod
    def zero(cls, quarter: str = "none") -> Shock:
        return cls(quarter, (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0.0)


def shocks(path: pd.DataFrame, jumpoff: dict[str, float]) -> list[Shock]:
    """One shock per scenario quarter. ``path`` and ``jumpoff`` use the variable names of
    ``ccr.data.fed.VARIABLES`` (rates and yields in percent, levels as published)."""
    j_spread = (jumpoff["bbb"] - jumpoff["t10y"]) / 100.0
    out = []
    for q, r in path.iterrows():
        spread = (r["bbb"] - r["t10y"]) / 100.0
        out.append(
            Shock(
                quarter=str(q),
                rate_change=tuple((r[k] - jumpoff[k]) / 100.0 for k in RATE_KNOTS),  # type: ignore[arg-type]
                equity_return=r["equity"] / jumpoff["equity"] - 1.0,
                fx_return=r["eurusd"] / jumpoff["eurusd"] - 1.0,
                bbb_spread=spread,
                bbb_spread_change=spread - j_spread,
            )
        )
    return out


def shocked_par_yields(par_yields: dict[str, float], shock: Shock) -> dict[str, float]:
    """CMT par yields (decimals, keyed by tenor label) plus the scenario's rate change."""
    return {
        tenor: y + float(shock.rate_shift(tenor_to_months(tenor) / 12.0))
        for tenor, y in par_yields.items()
    }


def stressed_spread(spread: float, bbb_spread_today: float, shock: Shock) -> float:
    """s (1 + dS_BBB / s_BBB), floored at zero. For a BBB name this is s + dS_BBB."""
    return max(spread * (1.0 + shock.bbb_spread_change / bbb_spread_today), 0.0)


def stressed_market(
    market: Market,
    valuation_date: pd.Timestamp,
    par_yields: dict[str, float],
    shock: Shock,
    factors: tuple[str, ...] = FACTORS,
    interpolation: str = "log_linear",
) -> Market:
    """Today's market with the shock applied to the chosen factors (credit is separate)."""
    unknown = set(factors) - set(FACTORS)
    if unknown:
        raise ValueError(f"unknown stress factors {sorted(unknown)}")
    m = market
    if "rates" in factors:
        y = shocked_par_yields(par_yields, shock)
        m = m.with_curve(
            bootstrap_treasury(valuation_date, y, interpolation, report=False).curve  # type: ignore[arg-type]
        )
    if "fx" in factors:
        m = replace(m, fx=replace(m.fx, spot=m.fx.spot * (1.0 + shock.fx_return)))
    if "equity" in factors:
        m = replace(m, eq=replace(m.eq, spot=m.eq.spot * (1.0 + shock.equity_return)))
    return m


def stressed_credit(
    credit: dict[str, CreditCurve],
    bbb_spread_today: float,
    shock: Shock,
    factors: tuple[str, ...] = FACTORS,
) -> dict[str, CreditCurve]:
    """Credit curves with the scenario's spread change (unchanged without 'credit')."""
    if "credit" not in factors:
        return dict(credit)
    return {
        n: CreditCurve(stressed_spread(c.spread, bbb_spread_today, shock), c.lgd)
        for n, c in credit.items()
    }
