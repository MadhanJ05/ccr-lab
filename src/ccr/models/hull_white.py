"""Hull-White one-factor short-rate model, fitted exactly to the initial curve.

    dr(t) = (theta(t) - a r(t)) dt + sigma dW(t)

We work with the decomposition r(t) = x(t) + phi(t), where x is an Ornstein-Uhlenbeck
process with x(0) = 0,

    dx = -a x dt + sigma dW,

and phi(t) = f(0, t) + (sigma^2 / (2 a^2)) (1 - e^{-a t})^2 is deterministic. This choice of
phi makes the model reprice every zero-coupon bond on the initial curve.

Notation (tau = T - t):

    B(tau)   = (1 - e^{-a tau}) / a
    B2(tau)  = (1 - e^{-2 a tau}) / (2 a)
    V(t, T)  = (sigma^2 / a^2) (tau - 2 B(tau) + B2(tau))     variance of int_t^T x ds given x(t)
               (computed by a series when a tau is small, see ``_g``)

Zero-coupon bond at time t (exact):

    P(t, T) = P(0, T) / P(0, t) * exp(0.5 [V(t, T) - V(0, T) + V(0, t)] - B(T - t) x(t))

This equals the textbook form A(t, T) exp(-B r(t)) with r = x + phi: the f(0, t) terms in A
and in phi cancel (``zcb_from_short_rate`` implements that form for the tests).

Pathwise discount factor. With I(t) = int_0^t x(s) ds,

    int_0^t phi(s) ds = -ln P(0, t) + 0.5 V(0, t)          (exact, no numerical integration)
    D(0, t) = exp(-int_0^t r ds) = P(0, t) exp(-I(t) - 0.5 V(0, t))

so f(0, t) never has to be integrated. This matters with log-linear discount factors,
where f(0, t) is piecewise flat with jumps.

The pair (x, I) is jointly Gaussian and is simulated exactly over any step dt:

    x(t + dt) = e^{-a dt} x(t) + e1,          Var(e1) = sigma^2 B2(dt)
    I(t + dt) = I(t) + B(dt) x(t) + e2,       Var(e2) = V(t, t + dt)
    Cov(e1, e2) = sigma^2 / (2 a^2) (1 - e^{-a dt})^2

Units: time in years (ACT/365F), rates continuously compounded decimals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ccr.curves.curve import DiscountCurve

Array = NDArray[np.float64]


_N = np.arange(3, 23)
_G_COEF = (-1.0) ** (_N + 1) * (2.0 ** (_N - 1) - 2.0) / np.cumprod(np.arange(1, 23))[2:]


def _g(u: ArrayLike) -> Array:
    """g(u) = u - 2 (1 - e^{-u}) + (1 - e^{-2u}) / 2, accurate for all u >= 0."""
    u = np.asarray(u, dtype=float)
    closed = u + 2.0 * np.expm1(-u) - 0.5 * np.expm1(-2.0 * u)
    small = np.abs(u) < 0.25
    if not np.any(small):
        return closed
    us = np.where(small, u, 0.0)
    series = np.polynomial.polynomial.polyval(us, np.r_[0.0, 0.0, 0.0, _G_COEF])
    return np.where(small, series, closed)


@dataclass(frozen=True)
class StepMoments:
    """Exact one-step transition of (x, I) over ``dt``."""

    dt: float
    decay: float  # e^{-a dt}
    b: float  # B(dt)
    var_x: float  # Var(e1)
    var_i: float  # Var(e2)
    cov: float  # Cov(e1, e2)


@dataclass(frozen=True)
class HullWhite:
    """Hull-White 1F model on an initial discount curve.

    Parameters
    ----------
    a : mean reversion speed (1/year), must be positive
    sigma : short-rate volatility (decimal per sqrt(year), normal vol)
    curve : initial discount curve P(0, t)
    """

    a: float
    sigma: float
    curve: DiscountCurve

    def __post_init__(self) -> None:
        if not self.a > 0:
            raise ValueError("mean reversion a must be positive")
        if not self.sigma >= 0:
            raise ValueError("sigma must be non-negative")

    # ---- building blocks ------------------------------------------------------------------
    # B, B2 and the covariance use expm1, which is accurate for small a * tau. V needs more:
    # tau - 2 B + B2 cancels to O((a tau)^3), so below a * tau = 0.25 it uses the series
    #   g(u) = u - 2 (1 - e^{-u}) + (1 - e^{-2u}) / 2 = sum_{n>=3} (-1)^{n+1} (2^{n-1} - 2) u^n / n!
    # with V = sigma^2 / a^3 * g(a tau). Twenty terms are exact to machine precision there.

    def B(self, tau: ArrayLike) -> Array:
        """(1 - e^{-a tau}) / a."""
        return -np.expm1(-self.a * np.asarray(tau, dtype=float)) / self.a

    def B2(self, tau: ArrayLike) -> Array:
        """(1 - e^{-2 a tau}) / (2 a)."""
        return -np.expm1(-2.0 * self.a * np.asarray(tau, dtype=float)) / (2.0 * self.a)

    def V(self, t: ArrayLike, T: ArrayLike) -> Array:
        """Variance of int_t^T x(s) ds conditional on x(t): sigma^2 / a^3 * g(a (T - t))."""
        tau = np.asarray(T, dtype=float) - np.asarray(t, dtype=float)
        return self.sigma**2 / self.a**3 * _g(self.a * tau)

    def var_x(self, t: ArrayLike) -> Array:
        """Unconditional variance of x(t) (x(0) = 0)."""
        return self.sigma**2 * self.B2(t)

    def cov_x_i(self, t: ArrayLike) -> Array:
        """Unconditional covariance of x(t) and I(t)."""
        e = -np.expm1(-self.a * np.asarray(t, dtype=float))
        return self.sigma**2 / (2.0 * self.a**2) * e**2

    def step(self, dt: float) -> StepMoments:
        """Exact transition moments of (x, I) over a step of length ``dt``."""
        return StepMoments(
            dt=dt,
            decay=float(np.exp(-self.a * dt)),
            b=float(self.B(dt)),
            var_x=float(self.var_x(dt)),
            var_i=float(self.V(0.0, dt)),
            cov=float(self.cov_x_i(dt)),
        )

    # ---- rates and prices ----------------------------------------------------------------

    def phi(self, t: ArrayLike) -> Array:
        """Deterministic shift phi(t) = f(0, t) + sigma^2 / (2 a^2) (1 - e^{-a t})^2."""
        t = np.asarray(t, dtype=float)
        e = -np.expm1(-self.a * t)
        return np.asarray(self.curve.inst_fwd(t)) + self.sigma**2 / (2.0 * self.a**2) * e**2

    def short_rate(self, t: ArrayLike, x: ArrayLike) -> Array:
        """r(t) = x(t) + phi(t)."""
        return np.asarray(x, dtype=float) + self.phi(t)

    def zcb(self, t: float, T: ArrayLike, x: ArrayLike) -> Array:
        """P(t, T) for each path value ``x`` (shape (n,)) and maturities ``T``.

        Returns shape ``x.shape + T.shape``. ``T`` must be >= ``t``.
        """
        T = np.asarray(T, dtype=float)
        x = np.asarray(x, dtype=float)
        if np.any(t - 1e-12 > T):
            raise ValueError("maturity T must not be before t")
        p0T = np.asarray(self.curve.df(T))
        p0t = float(self.curve.df(t))
        conv = 0.5 * (self.V(t, T) - self.V(0.0, T) + self.V(0.0, t))
        b = self.B(T - t)
        return (p0T / p0t) * np.exp(conv - np.multiply.outer(x, b))

    def zcb_from_short_rate(self, t: float, T: ArrayLike, r: ArrayLike) -> Array:
        """Textbook form A(t, T) exp(-B(t, T) r(t)), used to cross-check ``zcb``.

        ln A = ln(P(0,T) / P(0,t)) + B f(0,t) - sigma^2 / (4a) (1 - e^{-2at}) B^2
        """
        T = np.asarray(T, dtype=float)
        b = self.B(T - t)
        f0t = float(self.curve.inst_fwd(t))
        ln_a = (
            np.log(np.asarray(self.curve.df(T)) / float(self.curve.df(t)))
            + b * f0t
            - self.sigma**2 / (4.0 * self.a) * (-np.expm1(-2.0 * self.a * t)) * b**2
        )
        return np.exp(ln_a - np.multiply.outer(np.asarray(r, dtype=float), b))

    def discount(self, t: ArrayLike, integral_x: ArrayLike) -> Array:
        """Pathwise D(0, t) = P(0, t) exp(-I(t) - 0.5 V(0, t))."""
        t = np.asarray(t, dtype=float)
        return np.asarray(self.curve.df(t)) * np.exp(
            -np.asarray(integral_x, dtype=float) - 0.5 * self.V(0.0, t)
        )

    def integral_phi(self, t0: ArrayLike, t1: ArrayLike) -> Array:
        """int_{t0}^{t1} phi(s) ds = ln(P(0,t0) / P(0,t1)) + 0.5 (V(0,t1) - V(0,t0))."""
        t0 = np.asarray(t0, dtype=float)
        t1 = np.asarray(t1, dtype=float)
        return np.log(np.asarray(self.curve.df(t0)) / np.asarray(self.curve.df(t1))) + 0.5 * (
            self.V(0.0, t1) - self.V(0.0, t0)
        )
