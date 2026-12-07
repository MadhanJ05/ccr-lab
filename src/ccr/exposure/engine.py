"""Netting set exposure paths and profiles.

Netting: the netting set value is the sum of its trade values on each path,
V_NS(t) = sum_i V_i(t). Uncollateralized exposure is max(V_NS(t), 0). Collateralized
exposure is max(V_NS(t) - C(t), 0) with C from ``ccr.collateral.csa``.

The simulation grid holds the exposure times plus the look-back times t - MPoR that the
collateral needs. Profiles are reported on the exposure times only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ccr.collateral.csa import CSA, lookback_index
from ccr.exposure import metrics
from ccr.models.scenario import mc_mean_se

Array = NDArray[np.float64]
QUANTILES = (0.95, 0.975)


def pfe_column(q: float) -> str:
    """Column name for PFE at quantile q, e.g. 0.975 -> 'pfe_97_5'."""
    return "pfe_" + f"{100 * q:g}".replace(".", "_")


def netting_set_value(trade_values: Sequence[Array]) -> Array:
    """V_NS on every path and grid time: the sum of the trade values."""
    return np.sum(np.stack(list(trade_values)), axis=0)


def exposure_paths(
    v: Array,
    grid: Array,
    exposure_times: Array,
    csa: CSA | None = None,
) -> Array:
    """Exposure on the exposure times, shape (n_paths, len(exposure_times)).

    ``v`` is the netting set value on the full ``grid``. Without a CSA, max(V, 0). With a
    CSA, max(V(t) - C(t), 0) with C(t) from V(t - MPoR).
    """
    ex = lookback_index(grid, exposure_times, 0.0)
    if csa is None:
        return np.maximum(v[:, ex], 0.0)
    lb = lookback_index(grid, exposure_times, csa.mpor_years)
    return np.maximum(v[:, ex] - csa.collateral(v[:, lb]), 0.0)


@dataclass
class ExposureProfile:
    """Exposure profile and Basel metrics of one netting set on one collateral basis."""

    netting_set: str
    basis: str  # "uncollateralized" or "collateralized"
    times: Array
    ee: Array
    ee_se: Array
    dee: Array  # discounted EE, mean of D(0,t) E(t) pathwise
    dee_se: Array
    pfe: dict[float, Array]
    maturity: float
    epe_paths: Array  # pathwise time-average of E over (0, T*], for the EPE standard error

    @property
    def horizon(self) -> float:
        return metrics.basel_horizon(self.maturity)

    @property
    def effective_ee(self) -> Array:
        return metrics.effective_ee(self.ee)

    @property
    def epe(self) -> float:
        return metrics.epe(self.times, self.ee, self.horizon)

    @property
    def eepe(self) -> float:
        return metrics.eepe(self.times, self.ee, self.horizon)

    def peak(self, q: float = 0.975) -> tuple[float, float]:
        """Peak PFE_q and the time it occurs."""
        k = int(np.argmax(self.pfe[q]))
        return float(self.pfe[q][k]), float(self.times[k])

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "netting_set": self.netting_set,
                "basis": self.basis,
                "t": self.times,
                "ee": self.ee,
                "ee_se": self.ee_se,
                "dee": self.dee,
                "effective_ee": self.effective_ee,
            }
        )
        for q, p in self.pfe.items():
            out[pfe_column(q)] = p
        return out

    def summary(self) -> dict[str, float | str]:
        peak, t_peak = self.peak(0.975)
        epe_mean, epe_se = mc_mean_se(self.epe_paths)
        return {
            "netting_set": self.netting_set,
            "basis": self.basis,
            "maturity": self.maturity,
            "epe": self.epe,
            "epe_se": float(epe_se),
            "eepe": self.eepe,
            "peak_ee": float(self.ee.max()),
            "peak_pfe_97_5": peak,
            "t_peak_pfe_97_5": t_peak,
            "peak_pfe_95": self.peak(0.95)[0],
        }


def build_profile(
    netting_set: str,
    basis: str,
    e: Array,
    times: Array,
    discount: Array,
    maturity: float,
    antithetic: bool = True,
    quantiles: Sequence[float] = QUANTILES,
) -> ExposureProfile:
    """Profile from exposure paths ``e`` and pathwise discount factors on the same times."""
    ee, ee_se = mc_mean_se(e, antithetic)
    dee, dee_se = mc_mean_se(discount * e, antithetic)
    horizon = metrics.basel_horizon(maturity)
    w = metrics.time_weights(times, horizon)
    return ExposureProfile(
        netting_set=netting_set,
        basis=basis,
        times=np.asarray(times, dtype=float),
        ee=ee,
        ee_se=ee_se,
        dee=dee,
        dee_se=dee_se,
        pfe={q: metrics.pfe(e, q) for q in quantiles},
        maturity=float(maturity),
        epe_paths=(e @ w) / w.sum(),
    )


def netting_benefit(standalone_epe: Sequence[float], netted_epe: float) -> float:
    """(sum of standalone EPE - netted EPE) / sum of standalone EPE."""
    total = float(np.sum(standalone_epe))
    return (total - netted_epe) / total if total > 0 else 0.0
