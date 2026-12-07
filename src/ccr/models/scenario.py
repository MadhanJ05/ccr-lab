"""Joint simulation of the three risk factors: USD rates, EUR/USD and SPY.

Model, under the USD risk-neutral measure (bank-account numeraire):

    rates   Hull-White 1F, r = x + phi, (x, I = int x) stepped exactly (see hull_white.py)
    FX      dS/S = (r_USD(t) - r_EUR) dt + sigma_fx dW_fx      S = USD per EUR
    equity  dE/E = (r_USD(t) - q) dt + sigma_eq dW_eq           q = dividend yield

FX and equity are stepped exactly in log space using the pathwise integral of r:

    ln S(t+dt) = ln S(t) + int_t^{t+dt} r ds - (q + sigma^2 / 2) dt + sigma sqrt(dt) z

so D(0, t) S(t) e^{q t} = S(0) exp(sigma W(t) - sigma^2 t / 2) on every path: discounted
FX (with the EUR carry) and discounted equity (with dividends) are exact martingales.

Drifts are risk-neutral; volatilities and correlations are historical (real-world). This
is the usual hybrid for exposure simulation.

Correlation. Each step draws three correlated standard normals (z_rates, z_fx, z_eq) by
Cholesky, plus one independent normal for the part of the I increment that is not
explained by the x increment. z_rates drives the x increment, so the input correlation is
between rate shocks and FX/equity shocks. The exact Brownian increment dW_rates and the
x increment differ by a factor that is 1 - O((a dt)^2), which is below 1e-5 for monthly
steps.

Antithetic variates: the second half of the paths uses the negated normals of the first
half. Path i and path i + n/2 form a pair; standard errors must use pair averages
(``mc_mean_se``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ccr.models.hull_white import HullWhite

Array = NDArray[np.float64]
FACTORS = ("rates", "fx", "equity")


@dataclass(frozen=True)
class GBMSpec:
    """Lognormal factor: spot, volatility, continuous carry (foreign rate or dividend yield)."""

    spot: float
    vol: float
    carry: float


def check_correlation(corr: Array, tol: float = 1e-10) -> Array:
    """Validate a correlation matrix and return its Cholesky factor.

    Raises if the matrix is not symmetric, has a diagonal other than 1, has entries
    outside [-1, 1], or is not positive semi-definite.
    """
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("correlation matrix must be square")
    if not np.allclose(c, c.T, atol=tol):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(c), 1.0, atol=tol):
        raise ValueError("correlation matrix must have ones on the diagonal")
    if np.any(np.abs(c) > 1.0 + tol):
        raise ValueError("correlations must be in [-1, 1]")
    eig = np.linalg.eigvalsh(c)
    if eig.min() < -tol:
        raise ValueError(
            f"correlation matrix is not positive semi-definite (min eig {eig.min():.3g})"
        )
    # tiny jitter lets Cholesky handle a PSD matrix with a zero eigenvalue
    return np.linalg.cholesky(c + max(0.0, -eig.min() + 1e-14) * np.eye(len(c)))


def correlated_normals(
    rng: np.random.Generator,
    n_paths: int,
    n_steps: int,
    chol: Array,
    antithetic: bool = True,
) -> tuple[Array, Array]:
    """Correlated normals of shape (n_paths, n_steps, k) and independent ones (n_paths, n_steps).

    With ``antithetic`` the second half of paths is the negation of the first half.
    """
    k = chol.shape[0]
    if antithetic:
        if n_paths % 2:
            raise ValueError("antithetic sampling needs an even number of paths")
        half = n_paths // 2
        w = rng.standard_normal((half, n_steps, k + 1))
        w = np.concatenate([w, -w], axis=0)
    else:
        w = rng.standard_normal((n_paths, n_steps, k + 1))
    z = w[..., :k] @ chol.T
    return z, w[..., k]


def mc_mean_se(samples: Array, antithetic: bool = True) -> tuple[Array, Array]:
    """Monte Carlo mean and standard error along axis 0.

    With antithetic pairs (path i with path i + n/2) the pair averages are the independent
    draws, so the standard error is computed from them.
    """
    s = np.asarray(samples, dtype=float)
    if antithetic:
        half = s.shape[0] // 2
        s = 0.5 * (s[:half] + s[half:])
    n = s.shape[0]
    return s.mean(axis=0), s.std(axis=0, ddof=1) / np.sqrt(n)


def time_grid(
    horizon: float, weekly_until: float = 0.25, extra: list[float] | None = None
) -> Array:
    """Simulation times from 0 to ``horizon``: weekly up to ``weekly_until``, then monthly.

    ``extra`` times (for example cash-flow dates) are merged in. Times are in years.
    """
    weekly_until = min(weekly_until, horizon)
    weekly = np.arange(0.0, weekly_until + 1e-12, 7.0 / 365.0)
    monthly = np.arange(weekly_until, horizon + 1e-12, 1.0 / 12.0)
    pts = [weekly, monthly, [horizon]]
    if extra:
        pts.append([e for e in extra if 0.0 <= e <= horizon])
    g = np.unique(np.round(np.concatenate([np.asarray(p, dtype=float) for p in pts]), 10))
    return g


@dataclass
class Scenarios:
    """Simulated paths on ``times`` (first time is 0). Arrays have shape (n_paths, n_times)."""

    times: Array
    x: Array
    integral_x: Array
    fx: Array
    equity: Array
    model: HullWhite
    fx_spec: GBMSpec
    eq_spec: GBMSpec
    antithetic: bool
    corr: Array | None = field(default=None, repr=False)  # (rates, fx, equity) correlation
    shocks: Array | None = field(default=None, repr=False)  # (n_paths, n_steps, 3) if kept

    @property
    def n_paths(self) -> int:
        return self.x.shape[0]

    def index(self, t: float, tol: float = 1e-8) -> int:
        """Index of grid time ``t``. Raises if ``t`` is not on the grid."""
        i = int(np.argmin(np.abs(self.times - t)))
        if abs(self.times[i] - t) > tol:
            raise ValueError(f"time {t:.10f} is not on the simulation grid")
        return i

    def rho(self, a: str, b: str) -> float:
        """Input correlation between two factors (names in ``FACTORS``)."""
        if self.corr is None:
            raise ValueError("scenarios were built without a correlation matrix")
        return float(self.corr[FACTORS.index(a), FACTORS.index(b)])

    def discount(self) -> Array:
        """Pathwise D(0, t) at every grid time."""
        return self.model.discount(self.times, self.integral_x)

    def short_rate(self) -> Array:
        """r(t) = x(t) + phi(t) at every grid time."""
        return self.model.short_rate(self.times, self.x)

    def zcb(self, i: int, maturities: Array) -> Array:
        """P(t_i, T) on every path, shape (n_paths, len(maturities))."""
        return self.model.zcb(float(self.times[i]), maturities, self.x[:, i])


def simulate(
    model: HullWhite,
    fx: GBMSpec,
    eq: GBMSpec,
    corr: Array,
    times: Array,
    n_paths: int,
    seed: int,
    antithetic: bool = True,
    keep_shocks: bool = False,
) -> Scenarios:
    """Simulate (x, I, FX, equity) exactly on ``times`` (must start at 0, increasing)."""
    times = np.asarray(times, dtype=float)
    if times[0] != 0.0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must start at 0 and increase strictly")
    chol = check_correlation(corr)
    if chol.shape[0] != len(FACTORS):
        raise ValueError(f"correlation must be {len(FACTORS)}x{len(FACTORS)} ({FACTORS})")
    rng = np.random.default_rng(seed)
    n_steps = len(times) - 1
    z, z_i = correlated_normals(rng, n_paths, n_steps, chol, antithetic)

    x = np.zeros((n_paths, n_steps + 1))
    ix = np.zeros((n_paths, n_steps + 1))
    lfx = np.full((n_paths, n_steps + 1), np.log(fx.spot))
    leq = np.full((n_paths, n_steps + 1), np.log(eq.spot))
    for k in range(n_steps):
        t0, t1 = times[k], times[k + 1]
        m = model.step(t1 - t0)
        sx = np.sqrt(m.var_x)
        e1 = sx * z[:, k, 0]
        # e2 given e1: regression on e1 plus an independent residual
        beta = m.cov / m.var_x if m.var_x > 0 else 0.0
        resid_var = max(m.var_i - beta * m.cov, 0.0)
        e2 = beta * e1 + np.sqrt(resid_var) * z_i[:, k]
        x[:, k + 1] = m.decay * x[:, k] + e1
        ix[:, k + 1] = ix[:, k] + m.b * x[:, k] + e2
        int_r = (ix[:, k + 1] - ix[:, k]) + float(model.integral_phi(t0, t1))
        dt = t1 - t0
        lfx[:, k + 1] = (
            lfx[:, k]
            + int_r
            - (fx.carry + 0.5 * fx.vol**2) * dt
            + fx.vol * np.sqrt(dt) * z[:, k, 1]
        )
        leq[:, k + 1] = (
            leq[:, k]
            + int_r
            - (eq.carry + 0.5 * eq.vol**2) * dt
            + eq.vol * np.sqrt(dt) * z[:, k, 2]
        )
    return Scenarios(
        times=times,
        x=x,
        integral_x=ix,
        fx=np.exp(lfx),
        equity=np.exp(leq),
        model=model,
        fx_spec=fx,
        eq_spec=eq,
        antithetic=antithetic,
        corr=np.asarray(corr, dtype=float),
        shocks=z if keep_shocks else None,
    )
