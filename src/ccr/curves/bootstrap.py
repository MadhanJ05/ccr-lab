"""Bootstrap a zero curve from Treasury constant maturity (CMT) par yields.

Inputs are the 11 CMT yields on the valuation date (1M to 30Y), as decimals.

1. **Bills (1M, 3M, 6M, 1Y)** are zero-coupon. CMT bill yields are bond-equivalent yields
   (the Treasury "investment rate"). The price per 1 of face for t = days / 365 is
   (31 CFR 356, Appendix B):

       t <= 0.5:  P = 1 / (1 + y t)
       t >  0.5:  P = 1 / ((1 + y/2) (1 + y (t - 1/2)))

   The second formula assumes the half-year coupon is reinvested at the same yield.
   Both agree at t = 1/2, and at t = 1 the second gives (1 + y/2)^-2.

2. **Coupon tenors (2Y to 30Y)** are par bonds paying c/2 every six months, where c is the
   CMT yield. Coupon dates fall on the valuation date + 6k months, k = 1..60.

3. **Semiannual grid.** Par yields for grid maturities that are not CMT tenors (1.5Y,
   2.5Y, 4Y, ...) are linear interpolations in time between neighbouring tenors (default),
   or a monotone cubic (PCHIP) through the tenors, which has no kink at the quoted tenors
   and never overshoots between them. The 1Y bill yield anchors the 1.5Y point.

4. **Bootstrap.** P(0.5) and P(1) come from the 6M and 1Y bills, whose maturities are the
   first two coupon dates. For every later grid point the par condition

       1 = (c_k / 2) * sum_{j <= k} P_j + P_k

   has one unknown, so P_k = (1 - (c_k / 2) * sum_{j < k} P_j) / (1 + c_k / 2).

The knots are the four bill maturities plus every grid date from 1.5Y to 30Y. Because
every coupon date is a knot, the interpolation choice does not change the knot values,
only the curve between knots.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ccr.curves.curve import DiscountCurve, Interpolation
from ccr.dates import add_months, tenor_to_months, to_timestamp, year_fraction

ParInterpolation = Literal["linear", "pchip"]


def bill_df(y: float, t: float) -> float:
    """Price per 1 of face of a T-bill with bond-equivalent yield ``y`` and ``t`` years left."""
    if t <= 0:
        raise ValueError("t must be positive")
    if t <= 0.5:
        return 1.0 / (1.0 + y * t)
    return 1.0 / ((1.0 + 0.5 * y) * (1.0 + y * (t - 0.5)))


def bill_yield(df: float, t: float) -> float:
    """Inverse of ``bill_df``: bond-equivalent yield from a price per 1 of face."""
    if not df > 0:
        raise ValueError("df must be positive")
    if t <= 0.5:
        return (1.0 / df - 1.0) / t
    # (1 + y/2)(1 + y(t - 1/2)) = 1/df  ->  a y^2 + b y + c = 0
    a, b, c = 0.5 * (t - 0.5), t, 1.0 - 1.0 / df
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)


def par_yield_from_dfs(dfs: np.ndarray) -> float:
    """Semiannual par yield of a bond whose coupon dates have discount factors ``dfs``."""
    return 2.0 * (1.0 - dfs[-1]) / dfs.sum()


@dataclass
class BootstrapResult:
    """Bootstrapped curve plus the tables that document it."""

    curve: DiscountCurve
    valuation_date: pd.Timestamp
    grid: pd.DataFrame
    repricing: pd.DataFrame

    @property
    def max_abs_error_bp(self) -> float:
        """Largest repricing error over the market inputs, in basis points of yield."""
        return float(self.repricing["error_bp"].abs().max())

    @property
    def max_abs_grid_error_bp(self) -> float:
        """Largest repricing error over every semiannual grid par bond."""
        return float(self.grid["error_bp"].abs().max())


def bootstrap_treasury(
    valuation_date: str | pd.Timestamp,
    par_yields: Mapping[str, float],
    interpolation: Interpolation = "log_linear",
    report: bool = True,
    par_interpolation: ParInterpolation = "linear",
) -> BootstrapResult:
    """Bootstrap a ``DiscountCurve`` from CMT yields keyed by tenor label ('1M' ... '30Y').

    ``interpolation`` sets how the curve fills in between knots; ``par_interpolation`` how
    par yields are filled in between CMT tenors before the bootstrap (linear or pchip).

    With ``report=False`` the repricing and grid tables are skipped (faster, for daily
    curves in calibration).
    """
    val = to_timestamp(valuation_date)
    quotes = sorted(((tenor_to_months(k), k, float(v)) for k, v in par_yields.items()))
    months = [m for m, _, _ in quotes]
    bills = [(m, k, y) for m, k, y in quotes if m <= 12]
    coupons = [(m, k, y) for m, k, y in quotes if m > 12]
    for need in (6, 12):
        if need not in months:
            raise ValueError(f"the bootstrap needs the {need}M bill yield")
    for m, k, _ in coupons:
        if m % 6:
            raise ValueError(f"coupon tenor {k} is not a whole number of half years")

    def t_of(m: int) -> float:
        return year_fraction(val, add_months(val, m))

    # 1. bill knots
    bill_t = np.array([t_of(m) for m, _, _ in bills])
    bill_p = np.array([bill_df(y, t) for (_, _, y), t in zip(bills, bill_t, strict=True)])

    # 2-3. semiannual grid and par yields
    n_grid = max(months) // 6
    grid_m = np.arange(1, n_grid + 1) * 6
    grid_t = np.array([t_of(int(m)) for m in grid_m])
    y12 = next(y for m, _, y in bills if m == 12)
    anchor_t = np.r_[t_of(12), [t_of(m) for m, _, _ in coupons]]
    anchor_y = np.r_[y12, [y for _, _, y in coupons]]
    coupon_months = {m for m, _, _ in coupons}
    if par_interpolation == "linear":
        par = np.interp(grid_t, anchor_t, anchor_y)
    elif par_interpolation == "pchip":
        par = PchipInterpolator(anchor_t, anchor_y, extrapolate=False)(grid_t)
    else:
        raise ValueError(f"unknown par interpolation {par_interpolation!r}")
    source = np.where(np.isin(grid_m, list(coupon_months)), "market", "interpolated")
    source[grid_m <= 12] = "bill"
    par[grid_m <= 12] = np.nan  # bills are zero-coupon, no par yield used

    # 4. bootstrap
    bill_months = [m for m, _, _ in bills]
    p = np.empty(n_grid)
    p[0] = bill_p[bill_months.index(6)]  # first coupon date = 6M bill maturity
    p[1] = bill_p[bill_months.index(12)]  # second coupon date = 1Y bill maturity
    for k in range(2, n_grid):
        c = par[k]
        p[k] = (1.0 - 0.5 * c * p[:k].sum()) / (1.0 + 0.5 * c)

    knot_t = np.r_[bill_t, grid_t[2:]]
    knot_p = np.r_[bill_p, p[2:]]
    order = np.argsort(knot_t)
    curve = DiscountCurve(knot_t[order], knot_p[order], interpolation)
    if not report:
        return BootstrapResult(curve, val, pd.DataFrame(), pd.DataFrame())

    # Repricing, using the curve object (not the bootstrap arrays) as an independent check.
    grid_rows = []
    curve_grid_p = np.asarray(curve.df(grid_t))
    for k in range(2, n_grid):
        model = par_yield_from_dfs(curve_grid_p[: k + 1])
        grid_rows.append(
            {
                "maturity": add_months(val, int(grid_m[k])),
                "t": grid_t[k],
                "source": source[k],
                "par_yield_pct": 100 * par[k],
                "model_par_yield_pct": 100 * model,
                "error_bp": 1e4 * (model - par[k]),
                "df": curve_grid_p[k],
                "zero_cc_pct": 100 * float(curve.zero(grid_t[k])),
            }
        )
    grid = pd.DataFrame(grid_rows)

    rep_rows = []
    for m, k, y in quotes:
        mat = add_months(val, m)
        t = t_of(m)
        if m <= 12:
            p_model = float(curve.df(t))
            model = bill_yield(p_model, t)
            price = 100 * p_model
            price_mkt = 100 * bill_df(y, t)
            kind = "bill"
        else:
            n = m // 6
            dfs = curve_grid_p[:n]
            model = par_yield_from_dfs(dfs)
            price = 100 * (0.5 * y * dfs.sum() + dfs[-1])
            price_mkt = 100.0
            kind = "par bond"
        rep_rows.append(
            {
                "tenor": k,
                "instrument": kind,
                "maturity": mat,
                "t": t,
                "market_yield_pct": 100 * y,
                "model_yield_pct": 100 * model,
                "error_bp": 1e4 * (model - y),
                "price_error_per_100": price - price_mkt,
                "zero_cc_pct": 100 * float(curve.zero(t)),
                "df": float(curve.df(t)),
            }
        )
    repricing = pd.DataFrame(rep_rows)
    return BootstrapResult(curve=curve, valuation_date=val, grid=grid, repricing=repricing)
