"""EUR/USD FX forward.

The bank buys ``notional_eur`` EUR for ``strike`` USD per EUR at T (``buy_eur``), or the
reverse (``sell_eur``). With a flat EUR rate r_EUR (continuous), the value in USD is

    V(t) = sign * N_EUR * [ S(t) e^{-r_EUR (T - t)} - K P_USD(t, T) ]

where S is USD per EUR. At T the bank receives sign * N_EUR * (S(T) - K) USD (the two
currency payments, netted at the spot rate; settlement risk is not modelled).

The forward rate is F(0, T) = S(0) e^{-r_EUR T} / P_USD(0, T). A forward struck at F is
worth 0 at time 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ccr.models.scenario import Scenarios
from ccr.products.base import EPS, Array, Market, Product

FXSide = Literal["buy_eur", "sell_eur"]


def fx_forward_rate(market: Market, T: float) -> float:
    """F(0, T) in USD per EUR."""
    return market.fx.spot * float(np.exp(-market.fx.carry * T)) / float(market.curve.df(T))


@dataclass(frozen=True, eq=False)
class FXForward(Product):
    trade_id: str
    side: FXSide
    notional_eur: float
    strike: float  # USD per EUR
    expiry: float  # years

    def __post_init__(self) -> None:
        if self.side not in ("buy_eur", "sell_eur"):
            raise ValueError(f"side must be buy_eur or sell_eur, got {self.side!r}")
        if self.expiry <= 0:
            raise ValueError("expiry must be after the valuation date")

    @property
    def maturity(self) -> float:
        return float(self.expiry)

    @property
    def kind(self) -> str:
        return "fx_forward"

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "buy_eur" else -1.0

    def event_times(self) -> Array:
        return np.array([self.expiry])

    def price(self, t: float, sc: Scenarios) -> Array:
        i = sc.index(t)
        if t >= self.expiry - EPS:
            return np.zeros(sc.n_paths)
        tau = self.expiry - t
        p = sc.zcb(i, np.array([self.expiry]))[:, 0]
        eur_leg = sc.fx[:, i] * np.exp(-sc.fx_spec.carry * tau)
        return self.sign * self.notional_eur * (eur_leg - self.strike * p)

    def price_t0(self, market: Market) -> float:
        fwd = fx_forward_rate(market, self.expiry)
        return (
            self.sign
            * self.notional_eur
            * float(market.curve.df(self.expiry))
            * (fwd - self.strike)
        )

    def cashflows(self, sc: Scenarios) -> Array:
        cf = np.zeros((sc.n_paths, len(sc.times)))
        i = sc.index(self.expiry)
        cf[:, i] = self.sign * self.notional_eur * (sc.fx[:, i] - self.strike)
        return cf

    def terms(self) -> dict[str, object]:
        return {
            **super().terms(),
            "side": self.side,
            "notional_usd": self.notional_eur * self.strike,
            "strike": self.strike,
            "strike_units": "USD per EUR",
        }
