"""Unilateral CVA.

    CVA = LGD * sum_i DEE(t_i) [S(t_{i-1}) - S(t_i)]

DEE(t) = E[D(0, t) E(t)] is the discounted expected exposure, computed pathwise. S is the
counterparty's survival probability with a flat hazard rate from the credit triangle:

    S(t) = exp(-lambda t),     lambda = s / LGD

where s is a credit spread. Here s is the ICE BofA option-adjusted spread of the
counterparty's rating bucket on the valuation date, used as a proxy for its CDS spread.
That is a proxy: bond OAS and CDS spreads differ by the CDS-bond basis, and a rating index
is not the name's own curve. Unilateral: the bank's own default (DVA) is ignored, and
exposure and default are independent (no wrong-way risk).

The sum puts the exposure at the end of each interval against the default probability in
that interval (right-point rule, matching the Basel EE weights). Times in years, money in
USD, spreads as decimals.

Because CVA is linear in the discounted exposure paths, a pathwise CVA can be formed for
each path, and its Monte Carlo standard error follows from the antithetic pairs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ccr.models.scenario import mc_mean_se

Array = NDArray[np.float64]
BP = 1e-4


@dataclass(frozen=True)
class CreditCurve:
    """Flat hazard rate credit curve from a spread and an LGD (credit triangle)."""

    spread: float  # decimal, e.g. 0.012 for 120 bp
    lgd: float  # loss given default, e.g. 0.6

    def __post_init__(self) -> None:
        if not 0.0 < self.lgd <= 1.0:
            raise ValueError("LGD must be in (0, 1]")
        if self.spread < 0.0:
            raise ValueError("spread must be non-negative")

    @property
    def hazard(self) -> float:
        return self.spread / self.lgd

    def survival(self, t: ArrayLike) -> Array:
        return np.exp(-self.hazard * np.asarray(t, dtype=float))

    def default_weights(self, times: ArrayLike) -> Array:
        """S(t_{i-1}) - S(t_i) for each time, 0 at t_0 = 0."""
        s = self.survival(times)
        w = np.zeros_like(s)
        w[1:] = s[:-1] - s[1:]
        return w

    def bumped(self, bp: float) -> CreditCurve:
        """Same LGD, spread moved by ``bp`` basis points."""
        return replace(self, spread=self.spread + bp * BP)


def cva(times: ArrayLike, dee: ArrayLike, credit: CreditCurve) -> float:
    """CVA from a discounted EE profile on ``times`` (first time must be 0)."""
    t = np.asarray(times, dtype=float)
    if t[0] != 0.0:
        raise ValueError("times must start at 0")
    return float(credit.lgd * np.sum(np.asarray(dee, dtype=float) * credit.default_weights(t)))


def cva_paths(times: ArrayLike, exposure: Array, discount: Array, credit: CreditCurve) -> Array:
    """Pathwise CVA: LGD * sum_i D(0, t_i) E(t_i) [S(t_{i-1}) - S(t_i)], one value per path."""
    w = credit.lgd * credit.default_weights(times)
    return (np.asarray(discount) * np.asarray(exposure)) @ w


def cva_with_se(
    times: ArrayLike,
    exposure: Array,
    discount: Array,
    credit: CreditCurve,
    antithetic: bool = True,
) -> tuple[float, float]:
    """CVA and its Monte Carlo standard error."""
    mean, se = mc_mean_se(cva_paths(times, exposure, discount, credit), antithetic)
    return float(mean), float(se)


def cs01(times: ArrayLike, dee: ArrayLike, credit: CreditCurve, bp: float = 1.0) -> float:
    """CVA change for a +``bp`` move in the spread (one-sided), LGD held fixed."""
    return cva(times, dee, credit.bumped(bp)) - cva(times, dee, credit)


def cva_spread_derivative(times: ArrayLike, dee: ArrayLike, credit: CreditCurve) -> float:
    """Analytic dCVA/ds: sum_i DEE_i (t_i S_i - t_{i-1} S_{i-1}) (per unit of spread)."""
    t = np.asarray(times, dtype=float)
    ts = t * credit.survival(t)
    d = np.zeros_like(t)
    d[1:] = ts[1:] - ts[:-1]
    return float(np.sum(np.asarray(dee, dtype=float) * d))
