# Yield curve

Code: `src/ccr/curves/` (`bootstrap.py`, `curve.py`, `risk.py`). Config: `curve` in
`config/base.yaml`. Outputs: `reports/figures/curve.png`, `reports/tables/curve_*.csv`.

## What it computes

A zero-coupon discount curve P(0, t) from the 11 Treasury constant maturity (CMT) yields
on the valuation date (2026-11-23). Every later module uses this curve to discount cash
flows and, in Phase 1, to project floating rates as well.

API on `DiscountCurve`:

| Method | Returns |
|---|---|
| `df(t)` | discount factor P(0, t) |
| `zero(t)` | continuously compounded zero rate, -ln P(t) / t |
| `fwd(t1, t2)` | continuously compounded forward rate, ln(P(t1) / P(t2)) / (t2 - t1) |
| `inst_fwd(t)` | instantaneous forward f(0, t), used by Hull-White |
| `shift(bp)` | new curve, every zero rate moved by `bp` |
| `key_rate_bump(tenor, bp)` | new curve, triangular zero-rate bump centred on 2Y, 5Y, 10Y or 30Y |

Time is ACT/365F years from the valuation date. `risk.py` adds par swap rates, DV01 and
key-rate DV01.

## Method

**Bills (1M, 3M, 6M, 1Y).** CMT bill yields are bond-equivalent yields. The Treasury's own
formula (31 CFR 356, Appendix B) converts them to a price per 1 of face, with t = days / 365:

```
t <= 0.5:  P = 1 / (1 + y t)
t >  0.5:  P = 1 / ((1 + y/2) (1 + y (t - 0.5)))
```

**Coupon tenors (2Y to 30Y).** Each CMT yield is the coupon of a par bond paying c/2 every
six months. Coupon dates are the valuation date plus 6, 12, ..., 360 months.

**Semiannual grid.** Par yields at maturities between quoted tenors (1.5Y, 2.5Y, 4Y, ...)
are linear interpolations in time. The 1Y bill yield anchors the 1.5Y point.

**Bootstrap.** P(0.5) and P(1) come from the 6M and 1Y bills, which mature exactly on the
first two coupon dates. For each later grid point the par condition has one unknown:

```
1 = (c_k / 2) * (P_1 + ... + P_k) + P_k
P_k = (1 - (c_k / 2) * (P_1 + ... + P_{k-1})) / (1 + c_k / 2)
```

No root finding is needed. The curve has 62 knots: the four bill maturities plus every
semiannual date from 1.5Y to 30Y.

**Interpolation.** Default is linear in ln P (piecewise flat instantaneous forwards), with
P(0) = 1 added as a knot and flat-forward extrapolation past 30Y. The alternative is a
natural cubic spline through the knot zero rates, kept for the Phase 2 assumption study.
Because every coupon date is a knot, the interpolation choice does not move the knots.
Between knots the two schemes differ by at most 3.4 bp in zero rate on this curve, at
t = 0.14 between the 1M and 3M knots, where the spline bends the most.

**Bumps.** `shift` and `key_rate_bump` move the knot zero rates and rebuild the curve with
the same interpolation. Key-rate weights are triangles on (2, 5, 10, 30): weight 1 at the
key, falling to 0 at the neighbouring keys, flat beyond the first and last keys. The four
weights sum to 1 at every maturity, so the four key-rate bumps add up to the parallel bump.

**DV01 sign convention.** DV01 = PV change for a +1 bp move in zero rates, by central
difference. A long bond has negative DV01; a payer swap has positive DV01.

## Worked example (from the committed snapshot)

Valuation date 2026-11-23. Quotes: 6M 4.45%, 1Y 4.57%, 2Y 4.63%.

1. **6M bill.** Matures 2027-05-23, 181 days, t = 0.495890 (at most 0.5).
   P(0.5) = 1 / (1 + 0.0445 x 0.495890) = **0.978409**.
2. **1Y bill.** Matures 2027-11-23, t = 1.000000.
   P(1) = 1 / ((1 + 0.02285) (1 + 0.0457 x 0.5)) = 1 / 1.02285^2 = **0.955820**.
3. **1.5Y par yield** (interpolated). t = 1.498630, between 1Y (4.57% at t = 1.0) and
   2Y (4.63% at t = 2.002740):
   c = 4.57% + 0.06% x (1.498630 - 1.0) / (2.002740 - 1.0) = **4.599836%**.
4. **Bootstrap 1.5Y.**
   P(1.5) = (1 - 0.02299918 x (0.978409 + 0.955820)) / 1.02299918 = **0.934032**.
   Zero rate = -ln(0.934032) / 1.498630 = 4.5538% (continuous).
5. **Bootstrap 2Y.** c = 4.63%:
   P(2) = (1 - 0.02315 x (0.978409 + 0.955820 + 0.934032)) / 1.02315 = **0.912476**.
6. **Check.** The 2Y par bond priced on the curve:
   0.02315 x (0.978409 + 0.955820 + 0.934032 + 0.912476) + 0.912476 = 1.000000.

**DV01 of a $1mm 10Y par bond** (coupon 4.92%): -$801.09 by bumping the curve, -$801.09
from the analytic formula sum(-t x CF x P(t)) x 1 bp. Key-rate split: 2Y -$28.20,
5Y -$83.51, 10Y -$689.12, 30Y -$0.26. The 30Y bucket is not exactly zero because the
final cash flow sits at t = 10.008 (two leap days), just past the 10Y key.

## Validation

| Check | Result |
|---|---|
| Every CMT input reprices (bill yield or par yield, from the curve object) | max error 7e-12 bp |
| Every interpolated semiannual par bond reprices | max error 5e-13 bp |
| Bill formula matches the 31 CFR 356 formula as printed | to 1e-12 |
| Round trip: quotes generated from a known Nelson-Siegel curve at every semiannual tenor | knots recovered to 1e-13 |
| Same round trip with only the 11 CMT tenors | max zero error 2.5 bp (at 4Y) |
| df(0) = 1, discount factors strictly decreasing to 40Y, forwards positive | pass, both schemes |
| Integral of inst_fwd over [t1, t2] = ln(P(t1) / P(t2)) | to 1e-12 relative |
| Parallel shift moves every zero rate by exactly the bump | to 1e-13 |
| Key-rate bumps sum to the parallel bump | to 1e-14 |
| Finite-difference DV01 = analytic DV01 (2Y, 5Y, 10Y, 30Y par bonds) | to 1e-6 relative |
| Par swap rate identities (spot = par yield at CMT tenors, forward-start additivity) | to 1e-12 |

The repricing errors are tiny because the bootstrap is exact by construction: each step
solves one equation in one unknown. That test proves the curve object (interpolation,
schedule, day count) agrees with the bootstrap. The round trip from a known curve is the
independent test of the bootstrap algebra. The 2.5 bp result with CMT tenors only measures
the cost of interpolating par yields linearly between quoted tenors.

## Known artifact: forward spike at 19.5Y, drop at 20Y

**What it is.** On the valuation date the instantaneous forward climbs to 6.67% at 19.5Y,
then drops to 5.15% at 20Y. It is annotated on the curve figure.

**Why it happens.** Two things combine:

1. The data. The 20Y CMT yield (5.33%) is above the 30Y (5.29%), and there is no quote
   between 10Y (4.92%) and 20Y. Any curve that reprices the 20Y exactly has to put high
   forwards somewhere between 10Y and 20Y to lift the 20Y zero rate that far.
2. The method. Linear interpolation of par yields puts a kink in the par curve at 20Y,
   where the slope turns from rising to falling. The bootstrap turns that kink into a
   jump in forwards.

The hump at 20Y is a known feature of the Treasury curve. The Treasury began issuing
20-year bonds again in May 2020, and the 20Y point has tended to trade cheap (yield more)
relative to its neighbours since then. The snapshot shows the change clearly:

| Period | Days 20Y yield > 30Y yield | Median 20Y minus average of 10Y and 30Y |
|---|---|---|
| Jan 2010 to May 2020 | 0% | +9 bp |
| May 2020 to Nov 2026 | 62% | +23 bp |
| Valuation date 2026-11-23 | yes | +22.5 bp |

**Is it the method or the data?** I tested monotone cubic (PCHIP) interpolation of par
yields. It removes the jump at 20Y (5.36% just before, 5.30% just after) but still peaks
at 6.37% around 16Y. So the high 10Y to 20Y forwards come from the data. Only the jump
comes from the method.

**Does it matter here?** No. The longest trade in the portfolio is a 10Y swap, so no cash
flow reaches the spike. Inside 10Y the two methods differ by at most 0.3 bp in zero rates
and 2.2 bp in forwards. Past 10Y the zero rates differ by up to 8 bp. The default stays
linear par interpolation. A trade longer than 10Y would need the smoother method.

**Follow-up.** The Phase 2 assumption study adds PCHIP par interpolation (and monotone
convex if it is cheap to add) as rows, with their PV, EE and CVA impact.

**Hull-White does not inherit the jump.** With log-linear discount factors f(0, t) is
piecewise flat, so it is never integrated numerically. The model uses the integral of
f(0, s) from 0 to t, which is exactly -ln P(0, t) (see `docs/notes/models.md`).

### A second, smaller artifact: an 8 bp sawtooth

Treasury coupons pay c/2 per period whatever the period length, and periods alternate
between 181 and 184 days. Measured per year of ACT/365 time, the forward over a short
period comes out higher than over a long one. The median alternation is about 8 bp. Zero
rates and discount factors are smooth.

## Limitations

- **Single curve on Treasuries.** Real swaps are discounted and projected on SOFR. Free
  SOFR swap quotes are not available. In recent years SOFR swap rates have traded below
  Treasury yields at 10Y and longer (negative swap spreads). The Phase 2 study brackets
  this with a +/-25 bp shift.
- CMT yields are read off a par curve the Treasury fits to on-the-run securities. They are
  smoothed estimates for hypothetical par bonds, not quotes of traded bonds.
- Hypothetical bonds start on the valuation date: no settlement lag and no business-day
  adjustment of coupon dates.
- Linear interpolation of par yields between quoted tenors (see the two sections above).

## Interview questions

**Why interpolate linearly in log discount factors?**
It keeps forwards positive whenever discount factors fall, it is local (moving one knot
only changes the two segments next to it, which gives clean key-rate risk), and it never
oscillates. The cost is piecewise flat forwards with jumps at the knots. That is fine for
discounting and for swaps, but a product that depends on the shape of forwards between
knots (a CMS spread option, say) needs a smoother method.

**Every input reprices to 1e-11 bp. Does that prove the curve is right?**
No. The bootstrap is exact by construction, so repricing only proves the curve object is
consistent with the bootstrap. The real tests are the round trip from a known curve
(exact when every semiannual par yield is given) and the analytic checks: forwards that
integrate back to discount factors, DV01 matching its closed form, bumps that add up.
What repricing cannot test is the interpolation between quotes. That error is about
2.5 bp at worst on a strongly curved test curve.

**What changes if you use SOFR swaps instead of Treasuries?**
The curve level changes by the swap spread, which moves swap PVs and the fixed-versus-
floating balance that drives exposure. A full setup also separates the curves: SOFR
discounting for collateralized trades, and a projection curve for the floating index. In
a single-curve world a floating leg is worth P(T0) - P(Tn) per unit notional. With two
curves that identity breaks, and the basis between them becomes a risk factor.
