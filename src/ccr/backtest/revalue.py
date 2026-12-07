"""Revalue trades at a later market state: a realized market, or a historical scenario.

The pathwise pricers in ``ccr.products`` value a trade on simulated Hull-White states. A
backtest also needs the value on a market that the model did not generate: the actual
curve and spots on a later date, or today's market moved by a historical daily change.
``MarketState`` holds such a market, ``t`` years after the date the trades were struck,
as a discount function of time to maturity plus FX and SPY spots, for ``n`` scenarios at
once. ``value`` prices each product on it with the same formulas as the pathwise pricers:

    swap         sign N [ (1 + tau_j L_j) P(T_j) - P(T_end) - K sum_i tau_i P(T_i) ]
    FX forward   sign N_EUR [ S e^{-r_EUR (T - t)} - K P(T) ]
    SPY option   q Black(F, K, P(T), v(t, T)),  F = E e^{-q (T - t)} / P(T)

with P(T) the state's discount factor to each date. Pricing parameters (EUR rate, SPY
dividend yield and volatility, the Hull-White terms in the option variance) come from the
market the trades were struck on: the backtests move market levels, not model
parameters, the same way the simulation does.

Fixings: a swap's floating period that started at time 0 was fixed on the strike date's
curve, L_0 = (1 / P_0(T_1) - 1) / tau_1. A reset strictly between 0 and t would need the
fixing from that date's curve, which a single state does not carry; ``value`` refuses
such a state. The backtests use horizons shorter than the first reset (3 months).

Times in years (ACT/365F), money in USD.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ccr.curves.curve import DiscountCurve
from ccr.products.base import EPS, Market, Product
from ccr.products.equity_option import EquityOption, forward_total_variance
from ccr.products.fx_forward import FXForward
from ccr.products.swap import InterestRateSwap

Array = NDArray[np.float64]


@dataclass(frozen=True)
class MarketState:
    """A market ``t`` years after the strike date, for ``n`` scenarios.

    ``df(tau)`` returns discount factors for times to maturity ``tau`` (years from the
    state's date), shape (n, len(tau)). ``fx`` (USD per EUR) and ``equity`` (SPY, USD)
    have shape (n,).
    """

    t: float
    df: Callable[[Array], Array]
    fx: Array
    equity: Array

    @property
    def n(self) -> int:
        return len(self.fx)

    @classmethod
    def from_curve(cls, t: float, curve: DiscountCurve, fx: float, equity: float) -> MarketState:
        """One scenario: a bootstrapped curve and spot values on a given date."""

        def df(tau: Array) -> Array:
            return np.asarray(curve.df(np.asarray(tau, dtype=float)), dtype=float)[None, :]

        return cls(t, df, np.array([float(fx)]), np.array([float(equity)]))

    @classmethod
    def shifted(
        cls,
        t: float,
        curve: DiscountCurve,
        tenors: Array,
        zero_shifts: Array,
        fx: Array,
        equity: Array,
    ) -> MarketState:
        """Scenarios on one base curve: each adds a zero-rate shift to it.

        ``zero_shifts`` has shape (n, len(tenors)): the change of the continuously
        compounded zero rate at each tenor, linear in maturity in between and flat
        outside. The scenario curve is P(tau) = P_base(tau) exp(-shift(tau) tau).
        """
        ten = np.asarray(tenors, dtype=float)
        dz = np.atleast_2d(np.asarray(zero_shifts, dtype=float))
        if dz.shape[1] != len(ten):
            raise ValueError("zero_shifts must have one column per tenor")

        def df(tau: Array) -> Array:
            tau = np.asarray(tau, dtype=float)
            w = interp_weights(tau, ten)  # (len(tau), len(tenors))
            base = np.asarray(curve.df(tau), dtype=float)[None, :]
            return base * np.exp(-(dz @ w.T) * tau[None, :])

        return cls(t, df, np.asarray(fx, dtype=float), np.asarray(equity, dtype=float))


def interp_weights(x: Array, knots: Array) -> Array:
    """Matrix W with W @ y = np.interp(x, knots, y) for any y (flat outside the knots)."""
    x = np.asarray(x, dtype=float)
    k = np.asarray(knots, dtype=float)
    w = np.zeros((len(x), len(k)))
    xc = np.clip(x, k[0], k[-1])
    j = np.clip(np.searchsorted(k, xc, side="right") - 1, 0, len(k) - 2)
    frac = (xc - k[j]) / (k[j + 1] - k[j])
    rows = np.arange(len(x))
    w[rows, j] = 1.0 - frac
    w[rows, j + 1] += frac
    return w


def _swap(trade: InterestRateSwap, s: MarketState, m0: Market) -> Array:
    t = s.t
    if t >= trade.maturity - EPS:
        return np.zeros(s.n)
    live = trade.fixed_times > t + EPS
    fixed = trade.fixed_rate * (s.df(trade.fixed_times[live] - t) @ trade.fixed_accruals[live])
    end = trade.maturity - t
    if t < trade.float_reset_times[0] - EPS:  # forward starting
        p = s.df(np.array([trade.float_reset_times[0] - t, end]))
        floating = p[:, 0] - p[:, 1]
    else:
        j = int(np.flatnonzero(trade.float_pay_times > t + EPS)[0])
        reset = float(trade.float_reset_times[j])
        if reset > EPS:
            raise ValueError(
                f"{trade.trade_id}: the floating period from t = {reset:.4f} reset after the "
                "strike date; its fixing is not in the state"
            )
        p0 = float(m0.curve.df(trade.float_pay_times[j]))
        l_fix = (1.0 / p0 - 1.0) / trade.float_accruals[j]
        p = s.df(np.array([trade.float_pay_times[j] - t, end]))
        floating = (1.0 + trade.float_accruals[j] * l_fix) * p[:, 0] - p[:, 1]
    return trade.sign * trade.notional * (floating - fixed)


def _fx_forward(trade: FXForward, s: MarketState, m0: Market) -> Array:
    if s.t >= trade.expiry - EPS:
        return np.zeros(s.n)
    tau = trade.expiry - s.t
    p = s.df(np.array([tau]))[:, 0]
    eur_leg = s.fx * np.exp(-m0.fx.carry * tau)
    return trade.sign * trade.notional_eur * (eur_leg - trade.strike * p)


def _equity_option(trade: EquityOption, s: MarketState, m0: Market) -> Array:
    if s.t >= trade.expiry - EPS:
        return np.zeros(s.n)
    tau = trade.expiry - s.t
    disc = s.df(np.array([tau]))[:, 0]
    var = forward_total_variance(m0.eq.vol, m0.rho("equity", "rates"), m0.model, s.t, trade.expiry)
    return trade._price(s.equity, disc, var, m0.eq.carry, tau)


def value(trade: Product, state: MarketState, m0: Market) -> Array:
    """Value of ``trade`` (struck on market ``m0``) in every scenario of ``state`` (USD)."""
    if isinstance(trade, InterestRateSwap):
        return _swap(trade, state, m0)
    if isinstance(trade, FXForward):
        return _fx_forward(trade, state, m0)
    if isinstance(trade, EquityOption):
        return _equity_option(trade, state, m0)
    raise TypeError(f"no revaluation for {type(trade).__name__}")
