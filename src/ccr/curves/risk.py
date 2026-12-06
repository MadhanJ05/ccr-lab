"""Rate risk on a discount curve: par swap rates, DV01 and key-rate DV01.

Sign convention: **DV01 is the PV change for a +1 bp move in zero rates.** A long bond or a
receiver swap has negative DV01; a payer swap has positive DV01. Bumps are applied to the
continuously compounded zero rates at the curve knots (see ``DiscountCurve.shift`` and
``DiscountCurve.key_rate_bump``). Finite differences are central: (PV(+h) - PV(-h)) / 2.

Single-curve setup: the same curve discounts and projects, so a floating leg that resets
at T0 and pays at Tn is worth P(T0) - P(Tn) per unit notional.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ccr.curves.curve import BP, KEY_RATE_TENORS, DiscountCurve
from ccr.dates import DayCount, schedule, to_timestamp, year_fraction, year_fractions

PVFunction = Callable[[DiscountCurve], float]


def cashflow_pv(curve: DiscountCurve, times: ArrayLike, amounts: ArrayLike) -> float:
    """PV of fixed cash flows ``amounts`` paid at ``times`` (years)."""
    return float(np.sum(np.asarray(amounts, float) * np.asarray(curve.df(times))))


def cashflow_dv01(curve: DiscountCurve, times: ArrayLike, amounts: ArrayLike) -> float:
    """Analytic DV01 of fixed cash flows: sum of -t * CF * P(t) * 1 bp."""
    t = np.asarray(times, float)
    return float(np.sum(-t * np.asarray(amounts, float) * np.asarray(curve.df(t))) * BP)


def dv01(pv: PVFunction, curve: DiscountCurve, bp: float = 1.0) -> float:
    """Finite-difference DV01: PV change per +1 bp parallel zero-rate shift."""
    return (pv(curve.shift(bp)) - pv(curve.shift(-bp))) / (2.0 * bp)


def key_rate_dv01(
    pv: PVFunction,
    curve: DiscountCurve,
    keys: Sequence[float] = KEY_RATE_TENORS,
    bp: float = 1.0,
) -> dict[float, float]:
    """Finite-difference DV01 to each triangular key-rate bump. Sums to the parallel DV01."""
    out = {}
    for k in keys:
        up = pv(curve.key_rate_bump(k, bp, keys))
        down = pv(curve.key_rate_bump(k, -bp, keys))
        out[float(k)] = (up - down) / (2.0 * bp)
    return out


def fixed_leg_annuity(
    curve: DiscountCurve,
    valuation_date: pd.Timestamp,
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq_months: int = 6,
    daycount: DayCount = "30/360",
) -> float:
    """sum_i tau_i P(0, T_i) over the fixed leg schedule (per unit notional)."""
    val = to_timestamp(valuation_date)
    dates = schedule(start, end, freq_months)
    prev = [to_timestamp(start), *dates[:-1]]
    tau = np.array([year_fraction(a, b, daycount) for a, b in zip(prev, dates, strict=True)])
    return float(np.sum(tau * np.asarray(curve.df(year_fractions(val, dates)))))


def par_swap_rate(
    curve: DiscountCurve,
    valuation_date: pd.Timestamp,
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq_months: int = 6,
    daycount: DayCount = "30/360",
) -> float:
    """Single-curve par swap rate (P(T0) - P(Tn)) / annuity, as a decimal."""
    val = to_timestamp(valuation_date)
    t0 = year_fraction(val, start)
    tn = year_fraction(val, end)
    ann = fixed_leg_annuity(curve, val, start, end, freq_months, daycount)
    return (float(curve.df(t0)) - float(curve.df(tn))) / ann
