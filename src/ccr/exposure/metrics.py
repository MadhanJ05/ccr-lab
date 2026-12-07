"""Exposure metrics with the Basel definitions (CRE53).

Inputs are exposure paths E of shape (n_paths, n_times) on exposure times t_0 = 0 < t_1 <
... (years). Money in USD.

    EE(t)          mean of E(t) across paths
    PFE_q(t)       q-quantile of E(t) across paths (linear interpolation between order stats)
    EPE            time-weighted average of EE over (0, T*]
    Effective EE   EffEE(t_k) = max(EffEE(t_{k-1}), EE(t_k)), a non-decreasing EE
    EEPE           time-weighted average of Effective EE over (0, T*]

T* = min(1 year, longest maturity in the netting set). The weights are Delta t_k = t_k -
t_{k-1} for t_k <= T*, so EE(t_k) stands for the interval that ends at t_k, as in the Basel
formula EEPE = sum_k EffEE_k Delta t_k (divided here by T*, the sum of the weights).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def expected_exposure(e: Array) -> Array:
    return np.asarray(e, dtype=float).mean(axis=0)


def pfe(e: Array, q: float) -> Array:
    """q-quantile of exposure at each time."""
    if not 0.0 < q < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    return np.quantile(np.asarray(e, dtype=float), q, axis=0)


def effective_ee(ee: ArrayLike) -> Array:
    """Running maximum of EE (non-decreasing)."""
    return np.maximum.accumulate(np.asarray(ee, dtype=float))


def basel_horizon(maturity: float) -> float:
    """T* = min(1 year, maturity of the longest trade)."""
    return min(1.0, float(maturity))


def time_weights(times: ArrayLike, horizon: float, tol: float = 1e-9) -> Array:
    """Delta t_k = t_k - t_{k-1} for 0 < t_k <= horizon, else 0."""
    t = np.asarray(times, dtype=float)
    if t[0] != 0.0:
        raise ValueError("exposure times must start at 0")
    w = np.zeros_like(t)
    w[1:] = np.diff(t)
    w[t > horizon + tol] = 0.0
    if abs(w.sum() - horizon) > 1e-6:
        raise ValueError(f"exposure grid does not reach the horizon {horizon:.6f} exactly")
    return w


def time_average(times: ArrayLike, profile: ArrayLike, horizon: float) -> float:
    """Time-weighted average of a profile over (0, horizon]."""
    w = time_weights(times, horizon)
    return float(np.sum(w * np.asarray(profile, dtype=float)) / w.sum())


def epe(times: ArrayLike, ee: ArrayLike, horizon: float) -> float:
    return time_average(times, ee, horizon)


def eepe(times: ArrayLike, ee: ArrayLike, horizon: float) -> float:
    return time_average(times, effective_ee(ee), horizon)
