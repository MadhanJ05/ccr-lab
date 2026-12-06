"""Fixed-for-floating interest rate swap in the single-curve setup.

Fixed leg: semiannual, 30/360. Floating leg: quarterly, ACT/360, each coupon fixed at the
start of its period at the simple rate of the projection curve,

    L_j = (1 / P(T_{j-1}, T_j) - 1) / tau_j.

Value at time t (per unit notional), with T_next the payment date of the current floating
period and L_fix that period's fixing, stored per path at its reset date:

    floating = (1 + tau L_fix) P(t, T_next) - P(t, T_end)
    fixed    = K * sum over remaining fixed dates of tau_i P(t, T_i)
    payer    = floating - fixed,    receiver = fixed - floating

Before the first reset (a forward-starting swap) the floating leg is P(t, T_start) -
P(t, T_end). Every reset date is a simulation grid point, so L_fix comes from the path at
its reset date with no interpolation.

Dates are not adjusted for business days (see ``ccr.dates``). The swap must start on or
after the valuation date, so no historical fixing is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ccr.curves.curve import DiscountCurve
from ccr.curves.risk import par_swap_rate
from ccr.dates import DayCount, schedule, to_timestamp, year_fraction, year_fractions
from ccr.models.scenario import Scenarios
from ccr.products.base import EPS, Array, Market, Product

Side = Literal["payer", "receiver"]


@dataclass(frozen=True, eq=False)
class InterestRateSwap(Product):
    """Vanilla swap from the bank's side: ``payer`` pays fixed and receives floating."""

    trade_id: str
    side: Side
    notional: float
    fixed_rate: float  # decimal
    start_time: float  # years
    fixed_times: Array  # payment times of the fixed leg
    fixed_accruals: Array
    float_reset_times: Array  # start of each floating period
    float_pay_times: Array
    float_accruals: Array

    def __post_init__(self) -> None:
        if self.side not in ("payer", "receiver"):
            raise ValueError(f"side must be payer or receiver, got {self.side!r}")
        if self.start_time < -EPS:
            raise ValueError("swap starts before the valuation date (needs a past fixing)")
        if abs(self.fixed_times[-1] - self.float_pay_times[-1]) > EPS:
            raise ValueError("fixed and floating legs must end on the same date")

    @classmethod
    def from_dates(
        cls,
        trade_id: str,
        side: Side,
        notional: float,
        valuation_date: pd.Timestamp,
        start: pd.Timestamp,
        end: pd.Timestamp,
        fixed_rate: float | None = None,
        curve: DiscountCurve | None = None,
        fixed_freq_months: int = 6,
        float_freq_months: int = 3,
        fixed_daycount: DayCount = "30/360",
        float_daycount: DayCount = "ACT/360",
    ) -> InterestRateSwap:
        """Build the schedules. ``fixed_rate=None`` strikes the swap at par on ``curve``."""
        val, start, end = to_timestamp(valuation_date), to_timestamp(start), to_timestamp(end)
        if fixed_rate is None:
            if curve is None:
                raise ValueError("a curve is needed to strike the swap at par")
            fixed_rate = par_swap_rate(curve, val, start, end, fixed_freq_months, fixed_daycount)
        fx_dates = schedule(start, end, fixed_freq_months)
        fl_dates = schedule(start, end, float_freq_months)
        fx_prev = [start, *fx_dates[:-1]]
        fl_prev = [start, *fl_dates[:-1]]

        def accruals(prev: list[pd.Timestamp], dates: list[pd.Timestamp], dc: DayCount) -> Array:
            return np.array([year_fraction(a, b, dc) for a, b in zip(prev, dates, strict=True)])

        return cls(
            trade_id=trade_id,
            side=side,
            notional=float(notional),
            fixed_rate=float(fixed_rate),
            start_time=year_fraction(val, start),
            fixed_times=year_fractions(val, fx_dates),
            fixed_accruals=accruals(fx_prev, fx_dates, fixed_daycount),
            float_reset_times=year_fractions(val, fl_prev),
            float_pay_times=year_fractions(val, fl_dates),
            float_accruals=accruals(fl_prev, fl_dates, float_daycount),
        )

    # ---- Product interface ----------------------------------------------------------------

    @property
    def maturity(self) -> float:
        return float(self.fixed_times[-1])

    @property
    def kind(self) -> str:
        return "irs"

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "payer" else -1.0

    def event_times(self) -> Array:
        return np.unique(np.r_[self.float_reset_times, self.float_pay_times, self.fixed_times])

    def fixing(self, j: int, sc: Scenarios) -> Array:
        """Floating rate L_j fixed at the start of period j, on every path."""
        r = sc.index(float(self.float_reset_times[j]))
        p = sc.zcb(r, np.array([self.float_pay_times[j]]))[:, 0]
        return (1.0 / p - 1.0) / self.float_accruals[j]

    def price(self, t: float, sc: Scenarios) -> Array:
        i = sc.index(t)
        if t >= self.maturity - EPS:
            return np.zeros(sc.n_paths)
        live = self.fixed_times > t + EPS
        p_fix = sc.zcb(i, self.fixed_times[live])
        fixed = self.fixed_rate * (p_fix @ self.fixed_accruals[live])
        if t < self.float_reset_times[0] - EPS:  # forward-starting
            p = sc.zcb(i, np.array([self.float_reset_times[0], self.maturity]))
            floating = p[:, 0] - p[:, 1]
        else:
            j = int(np.flatnonzero(self.float_pay_times > t + EPS)[0])
            l_fix = self.fixing(j, sc)
            p = sc.zcb(i, np.array([self.float_pay_times[j], self.maturity]))
            floating = (1.0 + self.float_accruals[j] * l_fix) * p[:, 0] - p[:, 1]
        return self.sign * self.notional * (floating - fixed)

    def price_t0(self, market: Market) -> float:
        c = market.curve
        fixed = self.fixed_rate * float(np.sum(self.fixed_accruals * c.df(self.fixed_times)))
        floating = float(c.df(self.start_time)) - float(c.df(self.maturity))
        return self.sign * self.notional * (floating - fixed)

    def cashflows(self, sc: Scenarios) -> Array:
        cf = np.zeros((sc.n_paths, len(sc.times)))
        for t, acc in zip(self.fixed_times, self.fixed_accruals, strict=True):
            cf[:, sc.index(float(t))] -= self.fixed_rate * acc
        for j, (t, acc) in enumerate(zip(self.float_pay_times, self.float_accruals, strict=True)):
            cf[:, sc.index(float(t))] += acc * self.fixing(j, sc)
        return self.sign * self.notional * cf

    def par_rate(self, market: Market) -> float:
        """Fixed rate that makes the swap worth 0 at time 0."""
        c = market.curve
        ann = float(np.sum(self.fixed_accruals * c.df(self.fixed_times)))
        return (float(c.df(self.start_time)) - float(c.df(self.maturity))) / ann

    def terms(self) -> dict[str, object]:
        return {
            **super().terms(),
            "side": self.side,
            "notional_usd": self.notional,
            "strike": self.fixed_rate,
            "strike_units": "fixed rate (decimal)",
        }
