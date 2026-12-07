# Stress test: Fed supervisory severely adverse scenario

Code: `src/ccr/data/fed.py` (scenario files), `src/ccr/stress/scenario.py` (mapping to risk
factors), `src/ccr/stress/run.py` (the runs). Stages `stage_fetch_scenario` and
`stage_stress` in `src/ccr/pipeline.py`. Config: `stress` and `paths.fed_jumpoff` in
`config/base.yaml`. Outputs: `reports/tables/stress_scenario.csv`, `stress_quarters.csv`,
`stress_factors.csv`, `stress_summary.csv`, `stress_spreads.csv`, `stress_profiles.csv`
(EE and PFE by date, base and worst quarter), DuckDB tables
`stress_scenario` and `stress_summary`, figure `reports/figures/stress.png`.

## What it computes

The book's PV, EEPE, peak PFE and CVA after the market moves the way the Federal Reserve's
2026 supervisory severely adverse scenario says it does. Each of the scenario's 13 quarters
(2026 Q1 to 2029 Q1) is applied to the valuation-date market as an instantaneous shock.
The worst quarter is the one with the largest total CVA. At that quarter the change is
split by risk factor.

This is approach 1 in the project brief. Approach 2, re-centring the simulation drifts on
the scenario path, is not done (see limitations).

## Data

The Fed publishes each year's scenarios as CSV files. For 2026 (final scenarios, February
2026) the engine uses four:

| File | What | In git |
|---|---|---|
| `2026_Final_Supervisory_Severely_Adverse_Domestic.csv` | US variables, 13 quarters | yes |
| `2026_Final_Supervisory_Severely_Adverse_International.csv` | international variables | yes |
| `2026_Final_Historic_Domestic.csv` | US history to 2025 Q4 | no |
| `2026_Final_Historic_International.csv` | international history to 2025 Q4 | no |

`python -m ccr fetch-scenario` downloads them into `data/snapshot/2026-12-06/fed/` and
records each file's URL and SHA-256 in the snapshot manifest. The historical files carry
ICE BofA yield history and Dow Jones index levels, so they stay out of git like the other
licensed series. Only their last quarter, the scenario's jump-off, is committed, in
`config/fed_jumpoff_2026.yaml` with the hashes of the files it came from. `make data` does
the same for a new snapshot.

The variables used and their definitions (scenario document, "Variables for the
Supervisory Scenarios"):

| Variable | Definition | Jump-off (2025 Q4) | Worst quarter (2026 Q4) |
|---|---|---|---|
| 3-month Treasury rate | quarterly average, discount basis | 3.7% | 0.1% |
| 5-year Treasury yield | quarterly average | 3.7% | 1.3% |
| 10-year Treasury yield | quarterly average | 4.1% | 2.3% |
| BBB corporate yield | quarterly average, ICE BofA US Corporate 7-10Y | 5.1% | 7.9% |
| Dow Jones Total Stock Market Index | end of quarter | 67,501.5 | 31,161.2 |
| USD per euro | end of quarter | 1.174 | 1.021 |
| VIX | level | 26.4 | 66.6 (not used) |

The loader checks that every mapped column is present, quarters are consecutive, values are
present and in a plausible range, the files match their hashes, and the jump-off is the
quarter before the scenario starts. Tests inject each fault.

## Mapping to risk factors

Changes are measured from the jump-off quarter and applied to the market of the valuation
date, 2026-11-23.

| Scenario variable | Risk factor | Rule |
|---|---|---|
| 3M, 5Y, 10Y Treasury | Treasury curve | change in each, interpolated linearly in maturity between 0.25, 5 and 10 years and flat outside, added to each CMT par yield; curve bootstrapped again |
| Dow Jones Total Stock Market | SPY spot | same percentage change |
| USD per euro | EUR/USD spot | same percentage change |
| BBB yield - 10Y yield | counterparty spreads | s' = s (1 + dS_BBB / s_BBB): a BBB name moves by dS_BBB, others in proportion to their spread |

s_BBB is the BBB spread on the valuation date (120 bp). Hazard rates follow from the credit
triangle, lambda = s / LGD.

What stays fixed: Hull-White a and sigma, FX and equity vols, correlations, the flat EUR
rate, the LGD, and the trades' booked terms. The stress moves market levels, not the model.
Collateral is settled against the shocked value: the shocked market is the new starting
point, and the jump itself is not inside a margin period of risk.

Each stressed run uses the base time grid and seed, so the base and stressed runs share
random numbers and every change has a paired standard error.

## Factor split

At the worst quarter the CVA change is split two ways.

- **Cumulative.** Rates first, then FX, then equity, then credit. The steps add up to the
  total. Credit last means the spread change acts on the stressed exposure, which is how
  the two combine in a real stress.
- **Alone.** Each factor applied on its own. The four changes do not add up. CVA is
  roughly LGD x hazard x discounted EE, so a spread that rises 4.8x on an exposure that rises
  11x leaves a large cross term.

## Worked example: netting set B at 2026 Q4

1. **Curve.** The 5Y change is -240 bp and the 10Y change -180 bp, so the 7Y par yield moves
   by -240 + (2/5) x 60 = -216 bp. The 7Y zero rate goes from 4.76% to 2.68%.
2. **B1, 7Y receiver swap on $80mm.** At par before the shock. Receiving 4.81% fixed
   when the 7Y rate is 216 bp lower is worth +11.15mm (about notional x annuity x 2.16%).
3. **B2, 2Y forward selling EUR.** EUR/USD falls 13.0% (1.0894 to 0.9474): +3.57mm. Lower
   USD rates raise the value of the USD amount the bank receives: +1.76mm. Together
   +5.32mm.
4. **PV of B:** 0 to **+16.47mm**. EEPE rises from 1.44mm to 16.64mm (11.5x).
5. **Spread.** dS_BBB = (7.9% - 2.3%) - (5.1% - 4.1%) = +460 bp. B is single-A (80 bp), so
   s' = 80 x (1 + 460 / 120) = 387 bp. Hazard 0.0387 / 0.6 = 6.4% a year, against 1.3%.
6. **CVA:** 68,897 to **1,549,645** (22.5x). Adding factors in order: rates +227,755, FX
   +55,925, equity 0, credit +1,197,068.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

Worst quarter: 2026 Q4. Total CVA (A collateralized plus B) is 84,096 at base and
1,631,591 stressed.

| Netting set | PV base | PV stressed | EEPE base | EEPE stressed | Peak PFE 97.5% | CVA base | CVA stressed | CVA change |
|---|---|---|---|---|---|---|---|---|
| A uncollateralized | 1,052,675 | -16,029,260 | 1,359,467 | 0 | 8.48mm to 11.14mm (+31%) | 66,931 | 342,426 | +412% |
| A collateralized | 1,052,675 | -16,029,260 | 650,259 | 1,273,434 | 7.10mm to 15.14mm (+113%) | 15,199 | 81,946 | +439% |
| B | 0 | 16,471,286 | 1,441,893 | 16,638,262 | 10.47mm to 24.16mm (+131%) | 68,897 | 1,549,645 | +2,149% |

CVA change at 2026 Q4, factors added in order:

| Netting set | Rates | + FX | + Equity | + Credit | Total |
|---|---|---|---|---|---|
| A uncollateralized | +42,562 | -24 | 0 | +232,958 | +275,495 |
| A collateralized | +4,822 | +2,450 | +11 | +59,464 | +66,747 |
| B | +227,755 | +55,925 | 0 | +1,197,068 | +1,480,748 |

Total CVA by quarter rises from +823% in 2026 Q1 to +1,840% in 2026 Q4, then falls to
+412% by 2029 Q1 as rates, spreads and EUR/USD recover. Full table in RESULTS.md.

## What drives the numbers

**B is the story.** B's book is two at-market trades that both win when rates and the euro
fall: a receiver swap and a forward that sells EUR. The scenario does both, so a book worth
0 becomes a +16.5mm claim on the corporate. Its exposure rises 11.5x and its spread 4.8x;
CVA rises 22.5x. Most of the CVA change (81%) arrives with the spread, but only because
the spread now acts on the much larger exposure: the spread alone, on base exposure, adds
218k.

**A loses money, which cuts its first-year exposure to nothing.** A's payer swaps, its EUR
purchase and its SPY call lose 25.0mm together; the 10Y receiver gains 7.9mm. The book goes
from +1.05mm to -16.0mm, so the bank owes A, and uncollateralized EE over the first year is
zero on every path: EEPE is 0. CVA still rises 5.1x. Part comes from later years: once the 2Y
and 5Y payers mature, the 10Y receiver is left deep in the money for the bank, and peak
PFE (at 5.5 years) rises 31%. Most comes from the spread (120 to 580 bp).

**Under the CSA, A's exposure comes from the bank's own payments.** Now the bank posts
collateral. Its typical collateralized EE falls (median over the first year 269k to 105k,
from `stress_profiles.csv`),
because the H + MTA band now lags in the bank's favour. But the payment spikes grow. The
bank pays the fixed coupon on 175mm of payer swaps and settles the losing FX forward. A
payment inside the margin period of risk leaves A holding collateral posted against a
liability that has just been paid. Mean EE at the 1Y settlement date goes from 1.9mm to
10.1mm, and from 0.82mm to 2.30mm at the half-year fixed payment. Effective EE keeps the
running maximum, so EEPE nearly doubles (650k to 1.27mm) while A is 16mm out of the money.
Peak PFE rises 113%, to 15.1mm at the FX settlement. This is finding F1 in MODEL_DOC under
stress.

**Equity barely matters.** The index falls 54%, but the only equity trade is A's bought SPY
call. It loses its 1.05mm value, and once rates and FX have moved, A's netting set is so
far below zero that the call changes nothing.

**Why 2026 Q4.** Short rates are at their floor from 2026 Q2. The 5Y and 10Y yields and
EUR/USD reach their lows in 2026 Q4 and stay there into 2027 Q1. The BBB spread peaks a
quarter earlier (5.7% in 2026 Q3, 5.6% in Q4). Q4 has the largest rate and FX moves with the
spread close to its peak. B's CVA drives the choice.

## Validation

`tests/test_stress.py`, 12 tests.

- The committed scenario parses to the published values (for example 2026 Q3 equity
  28,490.3, 2026 Q4 10Y 2.3%).
- The jump-off is 2025 Q4, the quarter before the scenario, and matches the historical
  files when they are present (skipped in CI, which does not have them).
- Fault injection: a renamed column, a missing quarter, a blank value, an out-of-range
  value, an edited file (hash mismatch) and a manifest without the scenario are each
  refused.
- Mapping: shocks equal the published changes; the rate shift is exact at the knots,
  linear between and flat outside; a zero shock leaves the par yields unchanged; a
  parallel +50 bp shock moves every par yield by 50 bp, the shocked curve reprices its
  inputs within 0.1 bp, and zero rates move by about 50 bp; the spread rule gives s + dS for
  a BBB name, the proportional move for others, and floors at zero.
- End to end on 2,000 paths: a quarter equal to the jump-off reproduces the base PV,
  EEPE, peak PFE and CVA exactly; the stressed quarter raises B's PV and CVA and lowers
  A's PV; a credit-only shock leaves PV and EEPE unchanged and raises CVA; the cumulative
  split ends at the all-factor result.

## Limitations

1. **Instantaneous shock.** The whole move happens today. A real stress unfolds over
   quarters while trades age and cash flows are paid. Approach 2 (simulating along the
   scenario path) would capture that.
2. **Vols and correlations unchanged.** The scenario's VIX goes from 26 to 67. Higher vols
   would raise exposure further. A stressed calibration, as the IMM requires for its
   stressed EEPE, is a separate exercise.
3. **Jump-off timing.** The scenario starts from 2025 Q4; the book is valued on 2026-11-23.
   The changes are applied to today's levels. With the 3M rate 67 bp above its jump-off
   level, the stressed 3M yield is 0.77%, not the scenario's 0.1%.
4. **Three-point curve shock.** Only the 3M, 5Y and 10Y yields are in the scenario. The
   shape between and beyond them is interpolated, and the scenario's quarterly averages of
   smoothed yields are applied as par yield changes.
5. **One credit variable.** Only the BBB spread is in the scenario. The proportional rule
   for B (single-A) is a choice; an additive rule would give B 540 bp instead of 387 bp.
   The ICE OAS proxy and the scenario's yield spread over the 10Y Treasury are different
   measures.
6. **No wrong-way risk.** A hedge fund's default probability likely rises with these
   market moves beyond what its rating spread shows.

## Interview questions

**1. How do you apply a macro scenario like the Fed's to a counterparty credit book?**
Map each scenario variable to a risk factor of the exposure model: Treasury yields to the
curve, the BBB spread to the counterparty hazard rates, the equity index to the equity
spots, the exchange rate to FX spots. Take changes from the scenario's jump-off, apply them
to today's market, revalue the trades at their booked terms and rerun exposure and CVA on
the same random numbers. Report the worst quarter and split the change by factor.

**2. Why is the factor split done cumulatively and not one factor at a time?**
CVA is roughly spread times exposure, so a spread shock and an exposure shock interact.
Applied alone, the spread change on base exposure adds 218k to B's CVA and the market
factors add about 268k, but together they add 1.48mm; the remainder is the cross term. A
cumulative split puts the spread last, so it acts on the stressed exposure, and the steps
add up. The cost is that the split depends on the order, so the order has to be stated.

**3. A's book is 16mm out of the money, yet its collateralized EEPE doubles. How?**
Under a two-way CSA the bank has posted about 16mm of collateral. When the bank pays a
coupon or settles the FX forward, A still holds collateral posted against the value
before the payment. If A defaults inside the margin period of risk, that excess is lost.
The bank's payments are much larger in the stress, so the spikes are larger, and
Effective EE keeps the running maximum. Segregated initial margin or settling payments
against collateral would remove most of it.
