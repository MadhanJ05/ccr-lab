# CVA

Code: `src/ccr/cva/cva.py`, stage `stage_cva` in `src/ccr/pipeline.py`. Config: `cva` in
`config/base.yaml`. Output: `reports/tables/cva.csv`, DuckDB table `cva_summary`.

## What it computes

The credit valuation adjustment: the expected loss from the counterparty defaulting while
it owes the bank money, as a price today. One number per netting set, with and without
collateral, plus its sensitivities to the credit spread (CS01) and to a parallel move in
the rate curve.

## Method

**Formula (unilateral).**

```
CVA = LGD * sum_i DEE(t_i) [S(t_{i-1}) - S(t_i)]
```

- DEE(t) = E[D(0, t) E(t)] is the discounted expected exposure from module 5, discounted
  path by path with the simulated D(0, t).
- S(t) is the counterparty's survival probability, so S(t_{i-1}) - S(t_i) is the chance
  it defaults in the interval (t_{i-1}, t_i].
- The exposure at the end of each interval stands for the interval (right-point rule,
  the same weights as the Basel EE metrics). The grid is weekly, so the choice of
  endpoint barely matters.

**Survival from a spread (credit triangle).** With a flat hazard rate lambda,

```
S(t) = exp(-lambda t),     lambda = s / LGD,     LGD = 60%
```

The spread s is the counterparty's rating-bucket proxy on the valuation date, from the
committed market parameters file:

| Netting set | Proxy | Spread | Hazard rate | Default probability to maturity |
|---|---|---|---|---|
| A (hedge fund) | ICE BofA BBB US Corporate Index Option-Adjusted Spread (BAMLC0A4CBBB), via FRED, 2026-11-23 | 120 bp | 2.00% | 18.1% to 10Y |
| B (corporate) | ICE BofA Single-A US Corporate Index Option-Adjusted Spread (BAMLC0A3CA), via FRED, 2026-11-23 | 80 bp | 1.33% | 8.9% to 7Y |

*The OAS-as-CDS assumption.* A bond index OAS is not a CDS spread. The two differ by the
CDS-bond basis, and a rating index is not the counterparty's own curve. A bank would use
the name's CDS curve, or a proxy curve built by rating, sector and region. Here the OAS is
the only free spread source, and the proxy is flat (one spread for all maturities).

**Standard error.** CVA is linear in the discounted exposure paths. Each path gets a
pathwise CVA, LGD * sum_i D(0, t_i) E(t_i) [S(t_{i-1}) - S(t_i)], and the Monte Carlo
standard error comes from the 5,000 antithetic pair averages.

**Sensitivities.**

- CS01: CVA with the spread 1 bp higher, minus base CVA. LGD is held fixed, so the hazard
  rate moves by 1 bp / LGD.
- Curve shift: every zero rate moved by -25 bp and +25 bp. The model is rebuilt on the
  shifted curve and the paths are simulated again with the same seed (common random
  numbers), so the difference has very little Monte Carlo noise. Trade terms stay as
  struck on the base curve, so the trades move off par.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

| Netting set | Basis | CVA (USD) | SE | bp of gross notional | CS01 | CVA at -25 bp | CVA at +25 bp |
|---|---|---|---|---|---|---|---|
| A ($295mm) | uncollateralized | 66,931 | 686 | 2.27 | 501 | 74,879 (+11.9%) | 61,196 (-8.6%) |
| A ($295mm) | collateralized | 15,199 | 32 | 0.52 | 116 | 16,066 (+5.7%) | 14,393 (-5.3%) |
| B ($110mm) | uncollateralized | 68,897 | 511 | 6.26 | 827 | 89,907 (+30.5%) | 52,235 (-24.2%) |

**What the numbers say.**

- *Collateral cuts A's CVA by 77%,* more than it cuts EEPE (52%). CVA integrates the whole
  life, where the collateralized exposure sits at 0.1 to 0.4mm between spikes. EEPE only
  sees the first year, where Effective EE carries the 6-month payment spike forward.
- *B has a higher CVA than A uncollateralized despite a lower spread and a third of the
  notional.* B has no offsetting trades (netting benefit 23.5% against 71.9% for A), and
  its 7Y receiver keeps exposure high for most of its life.
- *Both books lose CVA when rates rise.* A ends up net receiver once its 5Y payer ages,
  and B is a receiver. A receiver gains value when rates fall, so exposure, and CVA, rise.
  B is far more rate-sensitive because nothing offsets its swap.
- *CS01 is close to CVA / spread.* For B, 68,897 / 80 = 861 against a CS01 of 827. The
  gap is the survival effect: a higher spread also means fewer surviving years to default
  in.

## Worked example (netting set B)

One weekly interval, (1.9370, 1.9562] years:

```
DEE(1.9562)                    = 2,093,560
S(1.9370) = exp(-0.01333 x 1.9370) = 0.974504
S(1.9562) = exp(-0.01333 x 1.9562) = 0.974255
default probability in the week     = 0.000249
contribution = 0.6 x 2,093,560 x 0.000249 = 313
```

Summing about 365 such weeks gives 68,897. By year of life: 10,306, 13,959, 13,165,
11,744, 9,352, 6,511 and 3,859 (years 1 to 7). The second year contributes most because
that is where B's exposure peaks.

A quick check: for a small hazard rate, CVA is roughly s x the integral of DEE over time.
For B that is 0.008 x 8.96mm-years = 71,690, 4% above the exact 68,897. The gap is the
survival weighting, exp(-lambda t), which the shortcut ignores.

## Validation

Tests in `tests/test_cva.py` (9):

- Credit triangle: hazard = s / LGD, S(0) = 1, default weights sum to 1 - S(T).
- CVA is exactly 0 when EE is 0.
- A constant DEE telescopes to LGD c (1 - S(T)) on any grid, to 1e-14.
- Constant EE with deterministic discounting matches the continuous closed form
  LGD c lambda / (r + lambda) (1 - e^(-(r + lambda) T)) to 1e-4 on a daily grid.
- CVA rises with the spread, and rises slightly with LGD at a fixed spread.
- The finite-difference CS01 matches the analytic derivative of CVA in the spread.
- The mean of the pathwise CVA equals the CVA from the DEE profile.
- A one-way CSA lowers CVA; a receiver swap's CVA rises when rates fall (common random
  numbers).

## Limitations

- Unilateral: the bank's own default (DVA) is ignored. Bilateral CVA is a Phase 3 item.
- Exposure and default are independent: no wrong-way risk. A hedge fund that is long
  rates risk against the bank would default more often exactly when it owes more.
- Flat hazard from a rating-index OAS: no term structure and no name-specific spread.
- Historical (real-world) volatilities drive the exposure, so this is not the price a CVA
  desk would quote; a market CVA uses implied vols (see `docs/notes/models.md`).
- LGD is a fixed 60%, with no recovery uncertainty.

## Interview questions

**1. Why does CVA use discounted EE computed pathwise, not EE times the discount curve?**
Rates are stochastic, and exposure is correlated with them: a receiver swap is worth most
when rates are low, which is also when discount factors are high. E[D E] is not
E[D] E[E]. Discounting path by path keeps that covariance.

**2. Why is CS01 not exactly CVA divided by the spread?** With the credit triangle,
CVA ≈ s x integral of DEE x survival. Raising the spread raises the default intensity,
but it also lowers survival at later dates, which removes some future default
probability. So CS01 is a little below CVA / s: 827 against 861 for B.

**3. Your spreads are bond OAS. What would you use at a bank, and what changes?** The
counterparty's CDS curve if it trades, otherwise a proxy CDS curve from rating, sector and
region (the Basel CVA framework requires one). A term structure replaces the flat hazard,
and the CDS-bond basis comes out. Hedging also changes: CS01 is hedged with CDS, so the
proxy has to be something tradeable.
