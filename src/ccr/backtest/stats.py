"""Backtest statistics: exceedance tests, traffic-light zones, empirical VaR and ES.

Kupiec (1995) proportion of failures. With x exceedances in n independent trials and
expected rate p, the likelihood ratio

    LR_POF = -2 ln[ (1 - p)^(n - x) p^x ] + 2 ln[ (1 - x/n)^(n - x) (x/n)^x ]

is chi-squared with one degree of freedom under the null that the true rate is p. It
tests the count only and assumes independent trials.

Christoffersen (1998) independence. With n_ij the number of times state i (0 = no
exceedance, 1 = exceedance) is followed by state j,

    LR_IND = -2 ln[ (1 - pi)^(n00 + n10) pi^(n01 + n11) ]
             + 2 ln[ (1 - pi01)^n00 pi01^n01 (1 - pi11)^n10 pi11^n11 ]

with pi01 = n01 / (n00 + n01), pi11 = n11 / (n10 + n11), pi = (n01 + n11) / (n - 1). It
is chi-squared with one degree of freedom when exceedances do not cluster. Overlapping
backtest windows make consecutive outcomes share most of their market move, so
exceedances cluster even for a correct model: this test picks that up.

Traffic light (Basel Committee, "Supervisory framework for the use of backtesting in
conjunction with the internal models approach to market risk capital requirements",
January 1996). With F the binomial(n, p) distribution function, x exceedances are in the
green zone if F(x) < 95%, red if F(x) >= 99.99%, amber otherwise. For n = 250 and
p = 1% this gives the published zones: green 0 to 4, amber 5 to 9, red 10 or more. The
same rule is applied here to other n and p.

Empirical VaR and ES of a P&L sample of size n (losses are -P&L). VaR at level alpha is
the lower alpha-quantile of the loss distribution, inf{l : F_n(l) >= alpha}: the
ceil(n alpha)-th smallest loss. For n = 500 and alpha = 99% that is the 6th largest loss,
so exactly 5 scenarios (1%) lose more. ES at level alpha is the average of the worst
k = n (1 - alpha) losses, with the next loss weighted by the fractional part when k is
not whole (12.5 of 500 at 97.5%).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import binom, chi2

ZONES = ("green", "amber", "red")


def _xlogy(x: float, y: float) -> float:
    """x ln y with 0 ln 0 = 0."""
    return 0.0 if x == 0 else x * math.log(y)


def kupiec_pof(n: int, x: int, p: float) -> tuple[float, float]:
    """Kupiec likelihood ratio and its chi-squared(1) p-value."""
    if n <= 0 or not 0 <= x <= n or not 0 < p < 1:
        raise ValueError("need n > 0, 0 <= x <= n and 0 < p < 1")
    phat = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - phat) + _xlogy(x, phat)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return lr, float(chi2.sf(lr, 1))


def christoffersen_independence(hits: ArrayLike) -> tuple[float, float]:
    """Christoffersen independence likelihood ratio and its chi-squared(1) p-value.

    Returns (0, 1) when the sequence has no exceedance or only exceedances (nothing to
    test).
    """
    h = np.asarray(hits, dtype=bool)
    if h.size < 2:
        raise ValueError("need at least two outcomes")
    prev, nxt = h[:-1], h[1:]
    n00 = int(np.sum(~prev & ~nxt))
    n01 = int(np.sum(~prev & nxt))
    n10 = int(np.sum(prev & ~nxt))
    n11 = int(np.sum(prev & nxt))
    n1 = n01 + n11
    total = n00 + n01 + n10 + n11
    if n1 in (0, total):
        return 0.0, 1.0
    pi = n1 / total
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n1, pi)
    ll1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return lr, float(chi2.sf(lr, 1))


def traffic_light(
    n: int, x: int, p: float, green_below: float = 0.95, red_from: float = 0.9999
) -> str:
    """Zone of x exceedances in n trials at expected rate p (Basel 1996 rule)."""
    f = float(binom.cdf(x, n, p))
    if f < green_below:
        return "green"
    if f >= red_from:
        return "red"
    return "amber"


def zone_bounds(
    n: int, p: float, green_below: float = 0.95, red_from: float = 0.9999
) -> tuple[int, int]:
    """(first amber count, first red count) for n trials at rate p."""
    k = np.arange(n + 1)
    f = binom.cdf(k, n, p)
    return int(k[f >= green_below][0]), int(k[f >= red_from][0])


def empirical_var(pnl: ArrayLike, alpha: float) -> float:
    """VaR at level ``alpha`` as a positive loss: the ceil(n alpha)-th smallest loss."""
    loss = np.sort(-np.asarray(pnl, dtype=float))
    k = math.ceil(len(loss) * alpha - 1e-9)
    return float(loss[k - 1])


def empirical_es(pnl: ArrayLike, alpha: float) -> float:
    """Expected shortfall at level ``alpha``: mean of the worst n (1 - alpha) losses."""
    loss = np.sort(-np.asarray(pnl, dtype=float))[::-1]  # largest first
    k = len(loss) * (1.0 - alpha)
    whole = int(math.floor(k + 1e-9))
    frac = k - whole
    total = float(loss[:whole].sum())
    if frac > 1e-9:
        total += frac * float(loss[whole])
    return total / k
