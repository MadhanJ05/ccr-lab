"""Variation margin under a CSA: the classical margin period of risk model.

The bank holds collateral C(t) set from the netting set value one margin period of risk
(MPoR) earlier. The idea: the counterparty stops posting at t - MPoR, and the bank needs
the MPoR to close out after the default. Exposure at t is then

    E(t) = max(V(t) - C(t), 0),     C(t) = c(V(t - MPoR))

with the collateral function, for threshold H and minimum transfer amount MTA,

    c(v) = max(v - H - MTA, 0)                        one-way (only the counterparty posts)
    c(v) = sign(v) * max(|v| - H - MTA, 0)            two-way (the bank posts when v < 0)

Why H + MTA. With daily margining a call is made only when the shortfall reaches the MTA,
so a margined position can be under-collateralized by up to H + MTA. Using the full
H + MTA is the conservative end of that range. It is also the uncollateralized amount
SA-CCR uses for margined netting sets (replacement cost floor TH + MTA - NICA).

Simplifications of the classical model, stated in docs/notes/exposure.md:

- Both parties keep paying trade cash flows during the MPoR, and the collateral stops
  moving at t - MPoR for both. So a payment inside the MPoR moves V(t) away from C(t)
  and shows up as a short spike or dip in exposure.
- No initial margin, no independent amount, cash collateral only (no haircut).
- Collateral for t < MPoR is set from V(0): the CSA is assumed fully margined today.
- Business days are converted to calendar days as 7/5 per business day (holidays ignored).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
NO_CSA = "none"


@dataclass(frozen=True)
class CSA:
    """Variation margin terms. Amounts in USD."""

    name: str
    two_way: bool
    threshold: float
    mta: float
    mpor_business_days: float
    description: str = ""

    def __post_init__(self) -> None:
        if self.threshold < 0 or self.mta < 0 or self.mpor_business_days < 0:
            raise ValueError("threshold, MTA and MPoR must be non-negative")

    @property
    def mpor_years(self) -> float:
        """MPoR in ACT/365F years, with 7 calendar days per 5 business days."""
        return self.mpor_business_days * 7.0 / 5.0 / 365.0

    def collateral(self, v_lag: ArrayLike) -> Array:
        """Collateral held by the bank (negative = posted by the bank) given V(t - MPoR)."""
        v = np.asarray(v_lag, dtype=float)
        h = self.threshold + self.mta
        held = np.maximum(v - h, 0.0)
        if not self.two_way:
            return held
        return held + np.minimum(v + h, 0.0)


def load_csas(path: Path) -> dict[str, CSA]:
    """Read ``config/csa.yaml``."""
    raw = yaml.safe_load(Path(path).read_text())["agreements"]
    return {
        name: CSA(
            name=name,
            two_way=bool(a["two_way"]),
            threshold=float(a["threshold"]),
            mta=float(a["mta"]),
            mpor_business_days=float(a["mpor_business_days"]),
            description=str(a.get("description", "")),
        )
        for name, a in raw.items()
    }


def lookback_times(times: ArrayLike, mpor_years: float) -> Array:
    """t - MPoR for each exposure time, floored at 0 (collateral before MPoR uses V(0))."""
    return np.maximum(np.asarray(times, dtype=float) - mpor_years, 0.0)


def lookback_index(grid: Array, times: ArrayLike, mpor_years: float, tol: float = 1e-8) -> NDArray:
    """Index in ``grid`` of t - MPoR for each exposure time. Raises if a point is missing."""
    lb = lookback_times(times, mpor_years)
    idx = np.searchsorted(grid, lb - tol)
    idx = np.minimum(idx, len(grid) - 1)
    if np.any(np.abs(grid[idx] - lb) > tol):
        raise ValueError("look-back times t - MPoR are missing from the simulation grid")
    return idx
