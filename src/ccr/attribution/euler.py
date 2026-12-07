"""Exposure attribution: Euler allocation of EE, EPE, EEPE and CVA to trades, and the
incremental CVA of a proposed trade.

**Uncollateralized.** The netting set exposure is E(t) = max(V(t), 0) with V = sum_i V_i.
Path by path,

    E(t) = sum_i V_i(t) 1{V(t) > 0}

so trade i's contribution to EE is c_i(t) = E[V_i(t) 1{V(t) > 0}], and the contributions add
up to EE(t) exactly. This is the Euler allocation: EE is homogeneous of degree one in the
trade sizes, and c_i(t) is the derivative of EE(t) with respect to the size of trade i.

**Collateralized.** E(t) = max(V(t) - C(t), 0), with C set from v = V(t - MPoR). The
collateral is split pro rata to each trade's value on the date that set it:

    C_i(t) = C(t) V_i(t - MPoR) / V(t - MPoR)

and the trade's allocated exposure is (V_i(t) - C_i(t)) 1{V(t) - C(t) > 0}. These add up to
E(t) exactly. With H = MTA = 0, C = v and this is again the Euler allocation. With a
threshold or MTA, exposure is not homogeneous in the trade sizes (the H + MTA band does not
scale with them), so no split can be both additive and marginal. The pro rata split is the
marginal collateral V_i(t - MPoR) scaled by C / v, so that the parts add up to C.

**Other metrics.** Discounted EE, EPE (a time average) and CVA (a weighted sum of discounted
EE) are linear in the exposure paths, so they inherit the allocation. EEPE averages the
running maximum of EE; its derivative takes each trade's EE contribution on the date where
the running maximum was set, which again adds up exactly.

**Incremental CVA** of a proposed trade is CVA(netting set + trade) - CVA(netting set), on
the same paths. Its first-dollar version is the derivative at zero size (``marginal``).

Times in years, money in USD. Arrays are (n_paths, n_times) unless stated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ccr.collateral.csa import CSA, lookback_index
from ccr.cva.cva import CreditCurve, cva_paths
from ccr.exposure import metrics
from ccr.models.scenario import mc_mean_se

Array = NDArray[np.float64]


class EulerAllocator:
    """Splits one netting set's exposure paths into trade parts.

    ``v`` is the netting set value on the full simulation ``grid``; trade values passed to
    ``allocate`` and ``marginal`` must be on the same grid.
    """

    def __init__(
        self, v: Array, grid: Array, exposure_times: Array, csa: CSA | None = None
    ) -> None:
        self.ex = lookback_index(grid, exposure_times, 0.0)
        self.lb: NDArray | None = None
        v_ex = v[:, self.ex]
        c = np.zeros_like(v_ex)
        self.k = np.zeros_like(v_ex)  # pro rata factor C / V(t - MPoR), 0 where C = 0
        self.held = np.zeros_like(v_ex, dtype=bool)  # collateral moves with v: dC/dv = 1
        if csa is not None:
            self.lb = lookback_index(grid, exposure_times, csa.mpor_years)
            v_lag = v[:, self.lb]
            c = csa.collateral(v_lag)
            self.held = c != 0.0
            # |v_lag| > H + MTA >= 0 wherever C != 0, so the division is safe there
            np.divide(c, v_lag, out=self.k, where=self.held)
        self.positive = v_ex - c > 0.0
        self.exposure = np.where(self.positive, v_ex - c, 0.0)

    def allocate(self, vi: Array) -> Array:
        """Trade's part of the exposure, path by path: (V_i - C_i) 1{V - C > 0}."""
        x = vi[:, self.ex]
        if self.lb is not None:
            x = x - self.k * vi[:, self.lb]
        return np.where(self.positive, x, 0.0)

    def marginal(self, vi: Array) -> Array:
        """Pathwise derivative of exposure in the trade's size: (V_i - dC/dw_i) 1{V - C > 0}.

        Equal to ``allocate`` without a CSA or with H = MTA = 0. With a band, the collateral
        term is V_i(t - MPoR) wherever collateral is held (``allocate`` scales it by C / v).
        """
        x = vi[:, self.ex]
        if self.lb is not None:
            x = x - np.where(self.held, vi[:, self.lb], 0.0)
        return np.where(self.positive, x, 0.0)


def effective_ee_index(ee: Array) -> NDArray:
    """For each date k, the date j <= k where the running maximum of EE was last set."""
    ee = np.asarray(ee, dtype=float)
    idx = np.arange(len(ee))
    record = ee >= np.maximum.accumulate(ee)
    return np.maximum.accumulate(np.where(record, idx, 0))


@dataclass
class Attribution:
    """Trade contributions for one netting set on one collateral basis."""

    netting_set: str
    basis: str
    trade_ids: list[str]
    times: Array
    ee: Array  # (n_trades, n_times), sums over trades to the netting set EE
    dee: Array  # same for discounted EE
    epe: Array  # (n_trades,)
    eepe: Array
    cva: Array
    cva_se: Array
    cva_marginal: Array  # derivative of CVA in the trade's size; equals cva without a band
    total: dict[str, float]  # netting set EPE, EEPE and CVA from the summed exposure paths

    def table(self) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "netting_set": self.netting_set,
                "basis": self.basis,
                "trade_id": self.trade_ids,
                "epe_contribution": self.epe,
                "eepe_contribution": self.eepe,
                "cva_contribution": self.cva,
                "cva_contribution_se": self.cva_se,
                "cva_marginal": self.cva_marginal,
            }
        )
        for m in ("epe", "eepe", "cva"):
            out[f"{m}_share"] = out[f"{m}_contribution"] / self.total[m]
        return out

    def profile_frame(self) -> pd.DataFrame:
        rows = [
            pd.DataFrame(
                {
                    "netting_set": self.netting_set,
                    "basis": self.basis,
                    "trade_id": tid,
                    "t": self.times,
                    "ee_contribution": self.ee[i],
                    "dee_contribution": self.dee[i],
                }
            )
            for i, tid in enumerate(self.trade_ids)
        ]
        return pd.concat(rows, ignore_index=True)


def attribute(
    netting_set: str,
    basis: str,
    allocator: EulerAllocator,
    trade_values: Mapping[str, Array],
    times: Array,
    discount: Array,
    credit: CreditCurve,
    maturity: float,
    antithetic: bool = True,
) -> Attribution:
    """Euler contributions of every trade to EE, discounted EE, EPE, EEPE and CVA.

    ``discount`` holds D(0, t) on the exposure ``times``. One trade's allocated exposure is
    held in memory at a time.
    """
    horizon = metrics.basel_horizon(maturity)
    w = metrics.time_weights(times, horizon)
    ids = list(trade_values)
    ee = np.empty((len(ids), len(times)))
    dee = np.empty_like(ee)
    cva = np.empty(len(ids))
    cva_se = np.empty(len(ids))
    cva_marginal = np.empty(len(ids))
    for i, tid in enumerate(ids):
        a = allocator.allocate(trade_values[tid])
        ee[i] = a.mean(axis=0)
        dee[i] = (discount * a).mean(axis=0)
        cva[i], cva_se[i] = mc_mean_se(cva_paths(times, a, discount, credit), antithetic)
        m = allocator.marginal(trade_values[tid])
        cva_marginal[i] = float(cva_paths(times, m, discount, credit).mean())
    total_ee = allocator.exposure.mean(axis=0)
    j = effective_ee_index(total_ee)
    total = {
        "epe": metrics.epe(times, total_ee, horizon),
        "eepe": metrics.eepe(times, total_ee, horizon),
        "cva": float(cva_paths(times, allocator.exposure, discount, credit).mean()),
    }
    return Attribution(
        netting_set=netting_set,
        basis=basis,
        trade_ids=ids,
        times=np.asarray(times, dtype=float),
        ee=ee,
        dee=dee,
        epe=ee @ w / w.sum(),
        eepe=ee[:, j] @ w / w.sum(),
        cva=cva,
        cva_se=cva_se,
        cva_marginal=cva_marginal,
        total=total,
    )


def incremental_cva(
    v: Array,
    v_new: Array,
    grid: Array,
    exposure_times: Array,
    discount: Array,
    credit: CreditCurve,
    csa: CSA | None = None,
    antithetic: bool = True,
) -> dict[str, float]:
    """CVA of a netting set before and after adding a trade, on the same paths.

    ``v`` and ``v_new`` are the netting set and new trade values on ``grid``. Returns the
    CVA before and after, the incremental CVA and its standard error (pathwise difference,
    so common random numbers cancel most of the noise), the trade's standalone CVA under
    the same CSA, and its first-dollar (marginal) CVA in the existing netting set.
    """

    def pathwise(e: Array) -> Array:
        return cva_paths(exposure_times, e, discount, credit)

    before = EulerAllocator(v, grid, exposure_times, csa)
    after = EulerAllocator(v + v_new, grid, exposure_times, csa)
    alone = EulerAllocator(v_new, grid, exposure_times, csa)
    cb, ca = pathwise(before.exposure), pathwise(after.exposure)
    inc, inc_se = mc_mean_se(ca - cb, antithetic)
    return {
        "cva_before": float(cb.mean()),
        "cva_after": float(ca.mean()),
        "incremental_cva": float(inc),
        "incremental_cva_se": float(inc_se),
        "standalone_cva": float(pathwise(alone.exposure).mean()),
        "marginal_cva": float(pathwise(before.marginal(v_new)).mean()),
    }
