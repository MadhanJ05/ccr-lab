"""Common product interface and the time-0 market.

Every product exposes

- ``price(t, sc)``: value at grid time ``t`` on every path (shape (n_paths,)), in USD,
  from the bank's side;
- ``price_t0(market)``: the analytic value at time 0;
- ``cashflows(sc)``: the cash paid on each path at each grid time (shape (n_paths, n_times)),
  positive when the bank receives;
- ``event_times()``: the reset and payment times that must be on the simulation grid.

Convention at a payment date: ``price(t)`` is the value *after* any cash flow paid at t.
So a profile drops at a payment date and is 0 at maturity.

A consistency check that follows from no-arbitrage: for every grid time t,

    E[ D(0, t) price(t) + sum over s <= t of D(0, s) cashflow(s) ] = price_t0

(see ``value_process_check``). Times are ACT/365F years from the valuation date.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ccr.curves.curve import DiscountCurve
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import FACTORS, GBMSpec, Scenarios, mc_mean_se

Array = NDArray[np.float64]
EPS = 1e-8  # tolerance when comparing times (years)


@dataclass(frozen=True)
class Market:
    """Time-0 market and model parameters: what an analytic t = 0 price needs."""

    model: HullWhite
    fx: GBMSpec
    eq: GBMSpec
    corr: Array

    @property
    def curve(self) -> DiscountCurve:
        return self.model.curve

    def rho(self, a: str, b: str) -> float:
        return float(self.corr[FACTORS.index(a), FACTORS.index(b)])

    def with_curve(self, curve: DiscountCurve) -> Market:
        """Same parameters on another initial curve (for DV01 bumps)."""
        return replace(self, model=replace(self.model, curve=curve))

    @classmethod
    def from_scenarios(cls, sc: Scenarios) -> Market:
        if sc.corr is None:
            raise ValueError("scenarios were built without a correlation matrix")
        return cls(sc.model, sc.fx_spec, sc.eq_spec, sc.corr)


class Product(ABC):
    """A trade priced on simulated paths."""

    trade_id: str

    @property
    @abstractmethod
    def maturity(self) -> float:
        """Time of the last cash flow (years)."""

    @property
    @abstractmethod
    def kind(self) -> str:
        """Short product label, e.g. 'irs'."""

    @abstractmethod
    def event_times(self) -> Array:
        """Reset and payment times (years) that must be simulation grid points."""

    @abstractmethod
    def price(self, t: float, sc: Scenarios) -> Array:
        """Value after cash flows at grid time ``t`` on every path (USD)."""

    @abstractmethod
    def price_t0(self, market: Market) -> float:
        """Analytic value at time 0 (USD)."""

    @abstractmethod
    def cashflows(self, sc: Scenarios) -> Array:
        """Cash received (+) or paid (-) at each grid time, shape (n_paths, n_times)."""

    def values(self, sc: Scenarios) -> Array:
        """``price`` at every grid time, shape (n_paths, n_times); 0 from maturity on."""
        out = np.zeros((sc.n_paths, len(sc.times)))
        for i, t in enumerate(sc.times):
            if t < self.maturity - EPS:
                out[:, i] = self.price(float(t), sc)
        return out

    def terms(self) -> dict[str, object]:
        """Trade terms for reports."""
        return {"trade_id": self.trade_id, "type": self.kind, "maturity": self.maturity}


def mc_price_t0(product: Product, sc: Scenarios) -> tuple[float, float]:
    """Monte Carlo time-0 value: mean of the pathwise discounted cash flows, and its SE."""
    pv = np.sum(sc.discount() * product.cashflows(sc), axis=1)
    mean, se = mc_mean_se(pv, sc.antithetic)
    return float(mean), float(se)


def value_process_check(
    product: Product, sc: Scenarios, values: Array | None = None
) -> pd.DataFrame:
    """z-scores of E[D(0,t) V(t) + discounted cash flows paid up to t] against price_t0.

    Ties the pathwise ``price`` to the ``cashflows`` and the analytic ``price_t0``: a bias in
    any of them shows up as a z-score that drifts away from 0.
    """
    disc = sc.discount()
    v = product.values(sc) if values is None else values
    gains = disc * v + np.cumsum(disc * product.cashflows(sc), axis=1)
    mean, se = mc_mean_se(gains, sc.antithetic)
    exact = product.price_t0(Market.from_scenarios(sc))
    # at t = 0 every path is identical and se is rounding noise; floor it relative to size
    floor = 1e-9 * (1.0 + float(np.max(np.abs(mean))))
    z = (mean - exact) / np.maximum(se, floor)
    return pd.DataFrame({"t": sc.times, "exact": exact, "mc_mean": mean, "mc_se": se, "z": z})
