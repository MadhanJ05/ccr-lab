"""Map the engine's products to SA-CCR trades (CRE52.31-52.43).

- Swap: IR hedging set USD, S = start (0 once started), E = last payment, M = E,
  delta +1 for a payer (long the floating rate), -1 for a receiver.
- FX forward: hedging set EUR/USD, adjusted notional = EUR leg at today's spot, M = expiry,
  delta +1 when the bank buys EUR (long USD per EUR).
- SPY option: equity index (SPY tracks the S&P 500), adjusted notional = spot x shares,
  M = T = expiry, supervisory delta with the 75% index option volatility and the forward
  as the underlying price P (CRE52.40 FAQ1 asks for the forward where appropriate).
"""

from __future__ import annotations

import numpy as np

from ccr.products.base import Market, Product
from ccr.products.equity_option import EquityOption
from ccr.products.fx_forward import FXForward
from ccr.products.swap import InterestRateSwap
from ccr.saccr.saccr import SUPERVISORY, SACCRTrade, supervisory_delta_option


def to_saccr(product: Product, market: Market) -> SACCRTrade:
    """SA-CCR view of one product at t = 0."""
    if isinstance(product, InterestRateSwap):
        end = product.maturity
        return SACCRTrade(
            trade_id=product.trade_id,
            asset_class="IR",
            hedging_set="USD",
            notional=float(product.notional),
            delta=product.sign,
            maturity=end,
            start=max(float(product.start_time), 0.0),
            end=end,
        )
    if isinstance(product, FXForward):
        return SACCRTrade(
            trade_id=product.trade_id,
            asset_class="FX",
            hedging_set="EUR/USD",
            notional=float(product.notional_eur * market.fx.spot),
            delta=product.sign,
            maturity=product.expiry,
        )
    if isinstance(product, EquityOption):
        t = product.expiry
        forward = market.eq.spot * np.exp(-market.eq.carry * t) / float(market.curve.df(t))
        delta = supervisory_delta_option(
            forward,
            product.strike,
            t,
            SUPERVISORY["EQ_index"]["vol"],
            product.option,
            bought=product.quantity > 0,
        )
        return SACCRTrade(
            trade_id=product.trade_id,
            asset_class="EQ",
            hedging_set="S&P 500",
            notional=float(abs(product.quantity) * market.eq.spot),
            delta=delta,
            maturity=t,
            equity_index=True,
        )
    raise TypeError(f"no SA-CCR mapping for {type(product).__name__}")
