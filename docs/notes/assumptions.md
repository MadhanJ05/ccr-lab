# Discounting and valuation assumption study

Code: `src/ccr/assumptions.py`, stage `stage_assumptions` in `src/ccr/pipeline.py`, PCHIP par
interpolation in `src/ccr/curves/bootstrap.py`. Config: `assumptions` in
`config/base.yaml`. Outputs: `reports/tables/assumption_study.csv`, DuckDB table
`assumption_study`, figure `reports/figures/assumptions.png`.

## What it computes

PV, EEPE, peak PFE 97.5% and CVA for the base portfolio with one assumption changed at a
time, to find which choices move the numbers and which do not. Everything else stays at
base: Hull-White a and sigma, vols, correlations, spots, credit spreads, seed and path
count.

| Row | Change | Trades | Paths |
|---|---|---|---|
| (a) | Base: Treasury curve, log-linear discount factors, linear par interpolation | Booked | Base |
| (b) | Cubic spline on zero rates; PCHIP on par yields | Booked | Base random numbers |
| (c) | Every zero rate -25 bp or +25 bp (proxy for swap vs Treasury discounting) | Booked, then re-struck at market | Base random numbers |
| (d) | Treasury curve of 2021-11-23 (low-rate regime) | Re-struck at market on that curve | Own grid and paths |
| (e) | MPoR 5, 10, 20 business days (netting set A under its CSA) | Booked | One extended-grid simulation |
| (f) | LGD 40%: hazard re-implied from the spread; hazard held at its 60% value | Booked | Base paths |

**Common random numbers.** Rows (b), (c) and (f) use the base grid and seed. The normal
draws are the same as in the base run, so most Monte Carlo noise cancels in the change.
Its standard error comes from the pathwise CVA difference. For the curve and
interpolation rows it is under $1 to $52, against CVA standard errors of 32 to 686. Row (d) has a different trade schedule, so it
needs its own grid and its own paths. Its change has the two standard errors combined.

**MPoR rows.** A 5- or 20-day MPoR needs look-back points t - MPoR that the base grid does
not have. Adding grid points changes how the random draws are used, so the three MPoR rows
share one simulation on an extended grid and are compared with that simulation's 10-day
row. That 10-day row differs from the base run only by noise: CVA +0.06%, EEPE -0.7%,
peak PFE +1.1%. The peak PFE figure is a reminder that a 97.5% quantile from 10,000
paths moves by about 1% between independent runs.

**Row kinds.** Rows (b), (c), (e) and the credit-triangle LGD row are modelling
assumptions. Row (d) is a market regime, not a choice. The hazard-held LGD row is a
contrast: holding the default probability fixed while changing LGD is not consistent with
a spread-implied hazard, and the row shows what LGD would do under a historical PD. The
"most material" pick in RESULTS.md counts modelling assumptions only.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

CVA in USD, change against the reference row. Full table with PV, EEPE and peak PFE in
[RESULTS.md](../../RESULTS.md).

| Row | A uncollateralized | A collateralized | B (no CSA) |
|---|---|---|---|
| Base | 66,931 | 15,199 | 68,897 |
| Cubic spline on zero rates | +0.0% | -0.1% | -0.0% |
| PCHIP on par yields | -0.1% | -0.1% | +0.0% |
| Curve -25 bp, booked terms | +11.9% | +5.7% | +30.5% |
| Curve +25 bp, booked terms | -8.6% | -5.3% | -24.2% |
| Curve -25 bp, re-struck | +1.7% | -0.3% | +0.1% |
| Curve +25 bp, re-struck | -1.6% | +0.4% | -0.1% |
| Curve of 2021-11-23, re-struck | +40.6% | +15.2% | -24.3% |
| MPoR 5 / 20 business days (vs 10) | n/a | -21.5% / +36.9% | n/a |
| LGD 40%, hazard from spread | -4.9% | -3.9% | -1.9% |
| LGD 40%, hazard held | -33.3% | -33.3% | -33.3% |

## What moved and why, row by row

**(b) Interpolation: nothing material (at most 0.12% of CVA).** Every semiannual coupon
date out to 30 years is a knot of the bootstrapped curve, and every trade starts on the
valuation date. So the fixed-leg discount factors are knot values, and the interpolation
choice cannot touch them. Interpolation only acts on the quarterly floating dates between
knots. The cubic spline differs from the base curve by up to 3.4 bp in zero rates in
the first year, where the knots are sparse (1M, 3M, 6M, 1Y), and by under 0.25 bp from 2
to 10 years. That moves a few early floating fixings, such as the 9-month one. PCHIP on
par yields differs by at most 0.3 bp inside 10 years. It changes the par yields between
quoted tenors, but the swaps mature on quoted tenors (2Y, 5Y, 7Y, 10Y), where all methods
agree. The method matters beyond 10 years,
where the 20Y forward artifact lives (see `docs/notes/curves.md`). No trade here reaches
it. PCHIP removes the jump: the forward is 5.36% just before 20Y and 5.30% just after,
against 6.67% and 5.15% with linear par interpolation.

**(c) Curve ±25 bp with booked terms: large for B, moderate for A.** The trades keep
their base-curve fixed rates, so a lower curve puts receivers in the money. B is a 7Y
receiver: its PV rises by $1.35mm, EEPE by 63% and CVA by 30.5%. A's PV moves the other
way: A's DV01 is +$24.9k per bp, because the payers dominate in the first years. So at
-25 bp A's EEPE falls by 30% while its CVA rises by 11.9%. EEPE only sees the first year,
where A is a net payer. CVA sees the whole life, where A2, the 10Y receiver, runs alone
after year 5. Collateral absorbs most of a PV change, so A collateralized moves only
5 to 6%. The PV change matches -25 x DV01 (tested).

**(c) Curve ±25 bp, re-struck at market: almost nothing (at most 1.7%).** When the trades
are struck at par on the shifted curve, no trade starts in the money. Under a normal
(Hull-White) model the exposure of an at-market swap depends on the rate vol and the
annuity, and 25 bp barely changes the annuity. So the booked-terms row measures a 25 bp
move on existing trades, not a discounting effect. For pricing a new at-market trade, a
Treasury vs swap curve choice of this size hardly matters. For revaluing an existing book
it matters a lot, through mark-to-market.

**(d) 2021 curve, re-struck: the largest moves, from curve shape and discounting.** On
2021-11-23 the curve was steep (3M 0.06%, 10Y 1.67%) where the base curve is nearly
flat (3M 4.37%, 10Y 4.92%). Two effects follow.

- *Drift.* Under the risk-neutral measure, rates drift along the forward curve. A payer
  struck at par on a steep curve pays more than the floating rate early and is expected
  to receive more later, so its expected value rises over time. In a 4,000-path
  diagnostic run, A1 (5Y payer) has a mean value of +$1.1mm to +$1.5mm in years 1 to 3,
  against +$0.2mm to +$0.3mm on the base curve. B1 (7Y receiver) has -$1.1mm to -$1.6mm,
  against -$0.2mm to -$0.4mm. So B's CVA falls by 24% and A's payer exposure rises.
- *Discounting.* Discount factors are 18% higher at 5 years and 38% higher at 10 years on
  the 2021 curve. That lifts every discounted exposure, and it is why A's uncollateralized
  CVA (+41%) rises even though its EEPE hardly moves (-0.1%).

A collateralized splits the same way: EEPE -33% and CVA +15%. Its EEPE was set by the
6-month payment spike, and at 2021 rates the bank's net semiannual fixed payment is
$0.47mm against $2.88mm, so the spike is much smaller. Its lifetime CVA still gains from
the higher discount factors. One caveat: the base Hull-White vol (94 bp) at 2021 rate
levels puts 20% of paths at a negative short rate by year 1. A recalibrated 2021 vol
would give a different picture. This row isolates the curve.

**(e) MPoR: the largest effect on the collateralized netting set.** CVA moves by -21.5%
at 5 days and +36.9% at 20 days. EEPE moves less (-6.5% and +11.6%), and peak PFE
barely at all (7.18mm to 7.19mm). Peak PFE sits inside the FX settlement spike in every
row (at 1.02, 1.04 and 1.07 years): its height is set by the payment, which does not
depend on the MPoR. Only its length does. A square-root rule
(exposure growing with the square root of the time collateral lags) would give -29% and
+41%. Two things bend it. The $250k MTA band adds exposure that does not depend on the
MPoR: EPE is $122k even with an MPoR of 0, from the Phase 1 collateral decomposition.
That damps the change. And a payment spike lasts one MPoR, so its weight grows in
proportion to the MPoR. That amplifies it. The 10-day MPoR is the regulatory floor for
daily-margined OTC netting sets. Basel sets 20 days for large netting sets (over 5,000
trades) or ones with illiquid collateral, and doubles the MPoR after repeated margin
disputes, so the 20-day row is a realistic stress.

**(f) LGD: small when the hazard comes from the spread, proportional when it does not.**
With the credit triangle, lambda = s / LGD, so CVA is roughly LGD x lambda x integral of
DEE = s x integral of DEE. To first order LGD cancels: the market spread already prices
the expected loss. The residual -2% to -5% is survival weighting. A lower LGD means a
higher hazard (A: 2.0% to 3.0%), so survival falls faster and late exposure counts less.
A is hit harder than B because its CVA is back-loaded (A2 after year 5) and its hazard is
higher. If the default probability is held fixed instead, as with a historical PD, CVA
scales with LGD exactly: -33.3%.

## Which assumption matters most

- **For the collateralized netting set, the MPoR.** Going from 10 to 20 business days
  adds 37% to CVA. No other modelling choice moves A collateralized by more than 6%.
- **For the uncollateralized netting sets, the valuation curve of the existing book.** A
  curve 25 bp lower changes B's CVA by +30.5% and A's by +11.9%. This works through the
  trades' mark-to-market, not through discounting itself: re-struck at market, the same
  shift moves CVA by under 2%.
- **Interpolation is immaterial here** (at most 0.12%), because every coupon date is a
  curve knot and no trade reaches past 10 years.
- **LGD is second order under spread-implied hazards** (2% to 5%). It becomes first order
  (33%) only if the PD is not taken from the market.

The market regime (row d) moves CVA more than any choice (+41% for A uncollateralized),
which says the numbers are more sensitive to where rates are than to how the curve is
built.

## Validation

Tests in `tests/test_assumptions.py` (7) run the real study on the base portfolio with
2,000 paths, plus two curve tests in `tests/test_curve.py`:

- Base rows have zero change, and every configured scenario is present.
- LGD with the hazard held scales CVA by exactly 0.4 / 0.6. With the hazard re-implied,
  CVA falls by less than 10%. Exposure is untouched.
- MPoR rows only touch the collateralized netting set, and CVA and EEPE increase with
  the MPoR.
- A booked -25 bp shift moves each netting set's PV by -25 x its DV01 (within 2%).
  Re-struck, B's PV is 0. B's CVA moves by more than 15% booked, and by less than 5%
  re-struck.
- Rows on the base paths have a paired standard error less than half the unpaired one.
  The other-date row uses the unpaired one. A mutation that gives scenario runs a
  different seed fails this test.
- The other-date row re-strikes B at market (PV 0).
- The "most material" pick ignores regime and contrast rows.
- PCHIP par interpolation reprices every input within 0.1 bp, never overshoots between
  quoted tenors, and removes the 20Y forward jump (linear: more than 100 bp, PCHIP: less
  than 10 bp).

## Limitations

- One change at a time: no interactions (for example a 20-day MPoR on the 2021 curve).
- Row (c) shifts the single curve, so projection moves with discounting. A true dual-curve
  setup (project on SOFR, discount on OIS) would separate them.
- Row (d) changes only the USD curve. EUR rate, vols, correlations and spots stay at base.
- Monotone convex interpolation (Hagan-West) is not included. The two alternatives
  tested move CVA by at most 0.12%, so a third smooth method would not change the
  conclusion for this book.

## Interview questions

**1. Your ±25 bp curve shift moves B's CVA by 30%, but the re-struck version moves it by
0.1%. Which is the right number?** They answer different questions. Booked terms: the
same trades valued on a different curve. The PV changes by $1.35mm, and exposure with
it. That is the question for an existing book: which curve do we mark it on? Re-struck:
what would CVA be for the same at-market trades if the curve were 25 bp lower? That is
the question for pricing a new trade. Most of the booked-terms effect is moneyness.

**2. Why does LGD barely matter for your CVA?** Because the hazard comes from the spread
through the credit triangle, lambda = s / LGD. CVA is approximately LGD x lambda x
integral of DEE = s x integral of DEE, so the LGD cancels to first order. The spread pins
the expected loss. LGD only matters through survival weighting, or if the PD comes from
somewhere else, such as a rating-based historical PD. Then it scales CVA in proportion.

**3. Why does a longer MPoR raise collateralized CVA by less than the square-root rule
suggests?** Part of the collateralized exposure is the MTA band, which stays the same
whatever the MPoR ($122k of EPE with an MPoR of 0). Only the part from value moving
during the MPoR grows with it. Payment spikes push the other way: they last one MPoR, so
their weight grows in proportion to it. Net: +37% for doubling the MPoR, against +41%
from the square-root rule.
