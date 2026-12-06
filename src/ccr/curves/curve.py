"""Discount curve P(0, t) with log-linear or cubic-spline interpolation.

The curve is defined by knots (t_k, P_k), t in ACT/365F years from the valuation date.
Rates are continuously compounded:

    zero(t)      = -ln P(t) / t
    fwd(t1, t2)  = ln(P(t1) / P(t2)) / (t2 - t1)
    inst_fwd(t)  = -d ln P(t) / dt

Interpolation schemes:

- ``log_linear`` (default): ln P is linear between knots, with an added knot P(0) = 1.
  Instantaneous forwards are piecewise flat. Beyond the last knot the last forward is
  extended (flat forward extrapolation).
- ``cubic_zero``: natural cubic spline through the knot zero rates. Zero rates are held
  flat before the first knot and after the last knot. Used in the assumption study.

Bumps (``shift``, ``key_rate_bump``) move the knot zero rates and rebuild the curve with
the same interpolation. A parallel shift moves every zero rate by exactly the same amount
under both schemes, because both are linear in the knot values.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

Interpolation = Literal["log_linear", "cubic_zero"]
KEY_RATE_TENORS: tuple[float, ...] = (2.0, 5.0, 10.0, 30.0)
BP = 1e-4


def _as_array(t: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    arr = np.asarray(t, dtype=float)
    return np.atleast_1d(arr), arr.ndim == 0


def _ret(x: NDArray[np.float64], scalar: bool) -> float | NDArray[np.float64]:
    return float(x[0]) if scalar else x


def parse_tenor_years(tenor: float | str) -> float:
    """'5Y' -> 5.0, '6M' -> 0.5, 7 -> 7.0."""
    if isinstance(tenor, str):
        s = tenor.strip().upper()
        if s.endswith("Y"):
            return float(s[:-1])
        if s.endswith("M"):
            return float(s[:-1]) / 12.0
        raise ValueError(f"cannot parse tenor {tenor!r}")
    return float(tenor)


def key_rate_weights(t: ArrayLike, tenor: float, keys: Sequence[float]) -> NDArray[np.float64]:
    """Triangular key-rate weight of ``tenor`` at times ``t``.

    The weight is 1 at ``tenor``, falls linearly to 0 at the neighbouring keys, and is held
    flat (at 1) below the first key and above the last key. Weights over all keys sum to 1
    at every t, so the key-rate bumps add up to a parallel bump.
    """
    keys = [float(k) for k in keys]
    if tenor not in keys:
        raise ValueError(f"tenor {tenor} is not one of the key rates {keys}")
    unit = np.array([1.0 if k == tenor else 0.0 for k in keys])
    return np.interp(np.asarray(t, dtype=float), keys, unit)


class DiscountCurve:
    """Zero-coupon discount curve built from knot discount factors.

    Parameters
    ----------
    times : knot times in years (ACT/365F), strictly increasing and positive
    dfs : discount factors P(0, t_k), positive
    interpolation : ``log_linear`` or ``cubic_zero``
    """

    def __init__(
        self,
        times: ArrayLike,
        dfs: ArrayLike,
        interpolation: Interpolation = "log_linear",
    ) -> None:
        t = np.asarray(times, dtype=float)
        p = np.asarray(dfs, dtype=float)
        if t.ndim != 1 or t.shape != p.shape or t.size < 2:
            raise ValueError("times and dfs must be 1-d arrays of the same length (>= 2)")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("knot times must be positive and strictly increasing")
        if np.any(p <= 0):
            raise ValueError("discount factors must be positive")
        self.interpolation: Interpolation = interpolation
        self._t = t
        self._p = p
        self._lnp = np.log(p)
        if interpolation == "log_linear":
            self._tt = np.r_[0.0, t]
            self._ll = np.r_[0.0, self._lnp]
            self._f_last = -(self._ll[-1] - self._ll[-2]) / (self._tt[-1] - self._tt[-2])
        elif interpolation == "cubic_zero":
            self._spline = CubicSpline(t, -self._lnp / t, bc_type="natural")
        else:
            raise ValueError(f"unknown interpolation {interpolation!r}")

    # ---- knots -------------------------------------------------------------------------

    @property
    def knot_times(self) -> NDArray[np.float64]:
        return self._t.copy()

    @property
    def knot_dfs(self) -> NDArray[np.float64]:
        return self._p.copy()

    @property
    def knot_zeros(self) -> NDArray[np.float64]:
        return -self._lnp / self._t

    # ---- core --------------------------------------------------------------------------

    def _ln_df(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        if np.any(t < 0):
            raise ValueError("time must be non-negative")
        if self.interpolation == "log_linear":
            out = np.interp(t, self._tt, self._ll)
            beyond = t > self._tt[-1]
            out[beyond] = self._ll[-1] - self._f_last * (t[beyond] - self._tt[-1])
            return out
        tc = np.clip(t, self._t[0], self._t[-1])
        return -self._spline(tc) * t

    def df(self, t: ArrayLike) -> float | NDArray[np.float64]:
        """Discount factor P(0, t)."""
        arr, scalar = _as_array(t)
        return _ret(np.exp(self._ln_df(arr)), scalar)

    def zero(self, t: ArrayLike) -> float | NDArray[np.float64]:
        """Continuously compounded zero rate. At t = 0 returns the instantaneous forward."""
        arr, scalar = _as_array(t)
        out = np.empty_like(arr)
        pos = arr > 0
        out[pos] = -self._ln_df(arr[pos]) / arr[pos]
        if np.any(~pos):
            out[~pos] = self.inst_fwd(np.zeros(int((~pos).sum())))
        return _ret(out, scalar)

    def fwd(self, t1: ArrayLike, t2: ArrayLike) -> float | NDArray[np.float64]:
        """Continuously compounded forward rate between t1 and t2 (t2 > t1)."""
        a1, s1 = _as_array(t1)
        a2, s2 = _as_array(t2)
        a1, a2 = np.broadcast_arrays(a1, a2)
        if np.any(a2 <= a1):
            raise ValueError("fwd needs t2 > t1")
        out = (self._ln_df(a1) - self._ln_df(a2)) / (a2 - a1)
        return _ret(out, s1 and s2)

    def inst_fwd(self, t: ArrayLike) -> float | NDArray[np.float64]:
        """Instantaneous forward rate f(0, t).

        Log-linear: the forward of the segment containing t (right-continuous at knots).
        Cubic: f = z(t) + t z'(t) from the spline.
        """
        arr, scalar = _as_array(t)
        if self.interpolation == "log_linear":
            seg = np.clip(np.searchsorted(self._tt, arr, side="right") - 1, 0, len(self._tt) - 2)
            f = -(self._ll[seg + 1] - self._ll[seg]) / (self._tt[seg + 1] - self._tt[seg])
            f = np.where(arr >= self._tt[-1], self._f_last, f)
        else:
            tc = np.clip(arr, self._t[0], self._t[-1])
            inside = (arr > self._t[0]) & (arr < self._t[-1])
            f = self._spline(tc) + np.where(inside, arr * self._spline(tc, 1), 0.0)
        return _ret(np.asarray(f, dtype=float), scalar)

    # ---- bumps -------------------------------------------------------------------------

    def bumped(
        self, bump_bp: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    ) -> DiscountCurve:
        """New curve with knot zero rates moved by ``bump_bp(t_k)`` basis points."""
        dz = np.asarray(bump_bp(self._t), dtype=float) * BP
        return DiscountCurve(self._t, self._p * np.exp(-dz * self._t), self.interpolation)

    def shift(self, bp: float) -> DiscountCurve:
        """Parallel shift of all zero rates by ``bp`` basis points."""
        return self.bumped(lambda t: np.full_like(t, bp))

    def key_rate_bump(
        self, tenor: float | str, bp: float, keys: Sequence[float] = KEY_RATE_TENORS
    ) -> DiscountCurve:
        """Triangular zero-rate bump of ``bp`` centred on key tenor ``tenor``."""
        tenor_y = parse_tenor_years(tenor)
        return self.bumped(lambda t: bp * key_rate_weights(t, tenor_y, keys))

    def with_interpolation(self, interpolation: Interpolation) -> DiscountCurve:
        """Same knots, different interpolation."""
        return DiscountCurve(self._t, self._p, interpolation)

    def __repr__(self) -> str:
        return (
            f"DiscountCurve({self.interpolation}, {len(self._t)} knots, "
            f"t in [{self._t[0]:.3f}, {self._t[-1]:.2f}])"
        )
