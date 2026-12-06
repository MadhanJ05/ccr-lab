"""European option on SPY, priced with Black-Scholes at every node.

Black-Scholes on the forward (Black 1976):

    F = E e^{-q tau} / P(t, T)
    C = P(t, T) [F N(d1) - K N(d2)],   P = P(t, T) [K N(-d2) - F N(-d1)]
    d1 = (ln(F / K) + v^2 / 2) / v,     d2 = d1 - v

Here v^2 is the total variance of ln F from t to T. With deterministic rates it is
sigma_eq^2 tau, the usual Black-Scholes. Under the simulation model (Hull-White rates
correlated with the equity) the forward also moves with the bond price P(s, T), whose
normal vol is sigma B(T - s). Then (Merton 1973)

    v^2 = sigma_eq^2 tau + V(t, T) + 2 rho sigma_eq sigma (tau - B(tau)) / a

with V(t, T) = sigma^2 int_t^T B(T - s)^2 ds the Hull-White variance function and rho the
correlation between the equity and the rate factor. This makes the node price exactly the
model's conditional expectation of the payoff, so the Monte Carlo checks hold without a
model mismatch. For the 6M option in the portfolio the correction is small (see
docs/notes/products.md); with sigma = 0 it is plain Black-Scholes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from ccr.models.hull_white import HullWhite
from ccr.models.scenario import Scenarios
from ccr.products.base import EPS, Array, Market, Product

OptionType = Literal["call", "put"]


def black_price(
    forward: ArrayLike,
    strike: float,
    discount: ArrayLike,
    total_var: float,
    option: OptionType,
) -> Array:
    """Black (1976) price for each forward and discount factor (vectorized)."""
    f = np.asarray(forward, dtype=float)
    p = np.asarray(discount, dtype=float)
    w = 1.0 if option == "call" else -1.0
    if total_var <= 0.0:
        return p * np.maximum(w * (f - strike), 0.0)
    v = np.sqrt(total_var)
    d1 = (np.log(f / strike) + 0.5 * total_var) / v
    d2 = d1 - v
    return p * w * (f * ndtr(w * d1) - strike * ndtr(w * d2))


def black_scholes(
    spot: float, strike: float, T: float, r: float, q: float, vol: float, option: OptionType
) -> float:
    """Textbook Black-Scholes with a flat continuous rate r and dividend yield q."""
    disc = np.exp(-r * T)
    fwd = spot * np.exp(-q * T) / disc
    return float(black_price(fwd, strike, disc, vol**2 * T, option))


def forward_total_variance(
    eq_vol: float, rho: float, model: HullWhite, t: float, T: float
) -> float:
    """Variance of ln F(T) over [t, T] for an equity forward under Hull-White rates."""
    tau = T - t
    if tau <= 0:
        return 0.0
    cross = 2.0 * rho * eq_vol * model.sigma * (tau - float(model.B(tau))) / model.a
    return float(eq_vol**2 * tau + float(model.V(t, T)) + cross)


@dataclass(frozen=True, eq=False)
class EquityOption(Product):
    """European option on SPY. ``quantity`` is the number of shares (negative = short)."""

    trade_id: str
    option: OptionType
    quantity: float
    strike: float  # USD per share
    expiry: float  # years
    notional_usd: float | None = None  # |quantity| x spot at trade date, for reports

    def __post_init__(self) -> None:
        if self.option not in ("call", "put"):
            raise ValueError(f"option must be call or put, got {self.option!r}")
        if self.expiry <= 0 or self.strike <= 0:
            raise ValueError("expiry and strike must be positive")

    @property
    def maturity(self) -> float:
        return float(self.expiry)

    @property
    def kind(self) -> str:
        return f"equity_{self.option}"

    def event_times(self) -> Array:
        return np.array([self.expiry])

    def _price(self, spot: Array, disc: Array, var: float, carry: float, tau: float) -> Array:
        fwd = spot * np.exp(-carry * tau) / disc
        return self.quantity * black_price(fwd, self.strike, disc, var, self.option)

    def price(self, t: float, sc: Scenarios) -> Array:
        i = sc.index(t)
        if t >= self.expiry - EPS:
            return np.zeros(sc.n_paths)
        disc = sc.zcb(i, np.array([self.expiry]))[:, 0]
        var = forward_total_variance(
            sc.eq_spec.vol, sc.rho("equity", "rates"), sc.model, t, self.expiry
        )
        return self._price(sc.equity[:, i], disc, var, sc.eq_spec.carry, self.expiry - t)

    def price_t0(self, market: Market) -> float:
        disc = np.array([float(market.curve.df(self.expiry))])
        var = forward_total_variance(
            market.eq.vol, market.rho("equity", "rates"), market.model, 0.0, self.expiry
        )
        spot = np.array([market.eq.spot])
        return float(self._price(spot, disc, var, market.eq.carry, self.expiry)[0])

    def cashflows(self, sc: Scenarios) -> Array:
        cf = np.zeros((sc.n_paths, len(sc.times)))
        i = sc.index(self.expiry)
        w = 1.0 if self.option == "call" else -1.0
        cf[:, i] = self.quantity * np.maximum(w * (sc.equity[:, i] - self.strike), 0.0)
        return cf

    def terms(self) -> dict[str, object]:
        return {
            **super().terms(),
            "side": "long" if self.quantity > 0 else "short",
            "notional_usd": self.notional_usd,
            "strike": self.strike,
            "strike_units": "USD per share",
        }
