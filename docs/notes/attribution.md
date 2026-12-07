# Exposure attribution

Code: `src/ccr/attribution/euler.py`, stage `stage_attribution` in `src/ccr/pipeline.py`.
Config: `attribution.proposed_trades` in `config/base.yaml`. Outputs:
`reports/tables/attribution_trades.csv`, `attribution_profiles.csv`, `incremental_cva.csv`,
`sql_top_contributors.csv`, DuckDB tables `trade_attribution` and `incremental_cva`, figure
`reports/figures/attribution.png`.

## What it computes

How much of a netting set's exposure and CVA each trade is responsible for, in a way that
adds up to the netting set total. And for a proposed new trade, how much it would change the
netting set's CVA (incremental CVA). A desk uses the first to see which trades drive a
counterparty's risk, and the second to price a new trade's CVA charge.

## Method

### Uncollateralized: Euler allocation

The netting set exposure on one path is E(t) = max(V(t), 0), with V = sum of trade values
V_i. On that path it can be written as

```
E(t) = sum_i V_i(t) 1{V(t) > 0}
```

So each trade gets V_i(t) when the netting set is in the money and nothing otherwise.
Averaging over paths:

```
contribution_i(t) = E[ V_i(t) 1{V(t) > 0} ]        sum_i contribution_i(t) = EE(t)
```

The sum is exact, path by path, not just on average.

Why "Euler": scale every trade by the same factor and EE scales by that factor (EE is
homogeneous of degree one in the trade sizes). Euler's theorem then says EE equals the sum
of size times derivative. The derivative of EE in the size of trade i is exactly
contribution_i(t), so each contribution is also the trade's marginal effect.

A trade can have a negative contribution: it is worth less than zero on the paths where
the netting set is in the money, so it lowers the exposure.

### Collateralized: pro rata collateral

With a CSA, E(t) = max(V(t) - C(t), 0), and C(t) is set from v = V(t - MPoR). The engine
splits the collateral in proportion to each trade's value on the date that set it:

```
C_i(t) = C(t) V_i(t - MPoR) / V(t - MPoR)
allocated exposure_i(t) = (V_i(t) - C_i(t)) 1{V(t) - C(t) > 0}
```

The C_i add up to C, so the allocations add up to E(t) on every path. Where no collateral
is held, C_i = 0. Where it is held, |V(t - MPoR)| is above H + MTA, so the division is safe.

*Why this choice.* With H = MTA = 0 the collateral is C = v. Exposure is then homogeneous
again, and this split is exactly the Euler allocation. With a threshold or an MTA it is
not. The H + MTA band stays fixed when the trades are scaled, so exposure is not
homogeneous. Then no allocation can both add up and equal the derivatives. The derivative
(marginal) version uses V_i(t - MPoR) for the collateral term wherever collateral is held.
The pro rata split uses the same term scaled by C / v, so the parts add up to C. The engine
reports both: `cva_contribution` (adds up) and `cva_marginal` (the derivative).

### EEPE

EEPE averages Effective EE, the running maximum of EE over the first year. At each date k,
Effective EE equals EE on the earlier date j(k) where the running maximum was last set. Its
derivative in trade i's size is therefore trade i's EE contribution on date j(k):

```
EEPE contribution_i = sum_k w_k contribution_i(t_j(k)) / sum_k w_k
```

These add up to EEPE exactly. EPE, discounted EE and CVA are linear in the exposure paths,
so they take the contributions directly. CVA uses the discounted contributions:
CVA_i = LGD sum_k DEE_i(t_k) [S(t_{k-1}) - S(t_k)].

### Incremental and first-dollar CVA

```
incremental CVA = CVA(netting set + trade) - CVA(netting set)
```

The new trade is priced on the base paths, so both CVAs use the same random numbers. The
standard error comes from the pathwise difference. The first-dollar CVA is the derivative
at zero size: the CVA change per unit of the trade, if only a small amount were added.

Without a CSA, three bounds hold on every path, because max(., 0) is convex and
subadditive:

```
W 1{V > 0}  <=  max(V + W, 0) - max(V, 0)  <=  max(W, 0)
first-dollar CVA  <=  incremental CVA  <=  standalone CVA
```

## Worked example

**Uncollateralized.** Two trades, three equally likely paths, one date:

| Path | V_1 | V_2 | V = V_1 + V_2 | E = max(V, 0) | V_1 1{V > 0} | V_2 1{V > 0} |
|---|---|---|---|---|---|---|
| 1 | 3 | -1 | 2 | 2 | 3 | -1 |
| 2 | -2 | 1 | -1 | 0 | 0 | 0 |
| 3 | 1 | -2 | -1 | 0 | 0 | 0 |
| Mean | | | | 0.667 | 1.000 | -0.333 |

The contributions are 1.000 and -0.333, which add up to EE = 0.667. Scale trade 1 by
(1 + h): path 1 becomes 2 + 3h and paths 2 and 3 stay negative, so EE = (2 + 3h) / 3. The
derivative is 1.000, trade 1's contribution.

**Collateralized** (one path, USD mm). MTA 0.25, two-way CSA. Values on the collateral
date: V_1 = 3.0, V_2 = -2.0, so v = 1.0 and C = 1.0 - 0.25 = 0.75. Today: V_1 = 3.2,
V_2 = -2.1, so V = 1.1 and E = 1.1 - 0.75 = 0.35.

| | Collateral share | Allocated exposure | Marginal |
|---|---|---|---|
| Trade 1 | 0.75 x 3.0 / 1.0 = 2.25 | 3.2 - 2.25 = 0.95 | 3.2 - 3.0 = 0.20 |
| Trade 2 | 0.75 x -2.0 / 1.0 = -1.50 | -2.1 + 1.50 = -0.60 | -2.1 + 2.0 = -0.10 |
| Sum | 0.75 | 0.35 = E | 0.10 |

The allocation adds up to E. The marginal values fall short by 0.25, the MTA band. Note
how much the two columns differ per trade when the trades offset each other (v is small
next to V_1 and V_2).

## Results (base run, 10,000 paths, valuation date 2026-11-23)

Full table in [RESULTS.md](../../RESULTS.md). CVA in USD.

| Netting set | Largest CVA contributor | Largest EPE contributor | Sum of standalone CVAs | Netting set CVA |
|---|---|---|---|---|
| A uncollateralized | A2, 10Y receiver: +73,014 (109%) | A4, 1Y FX forward: 73% | 180,211 | 66,931 |
| A collateralized | A2: +11,703 (77%) | A4: 72% | 38,611 | 15,199 |
| B (no CSA) | B1, 7Y receiver: +65,360 (95%) | B1: 88% | 77,861 | 68,897 |

Incremental CVA of the proposed trades:

| Trade | Added to | CVA before -> after | Incremental (SE) | First-dollar |
|---|---|---|---|---|
| B-P1 5Y payer $40mm (hedge) | B | 68,897 -> 51,907 | -16,990 (127), -24.7% | -17,427 |
| B-P2 5Y receiver $40mm | B | 68,897 -> 86,568 | +17,671 (124), +25.6% | +17,427 |
| A-P1 10Y payer $50mm (unwinds A2) | A uncollateralized | 66,931 -> 52,806 | -14,125 (532), -21.1% | -73,014 |
| A-P1 | A collateralized | 15,199 -> 15,269 | +70 (23), +0.5% | -4,961 |

## What the numbers say

- **CVA and EPE are driven by different trades.** EPE covers the first year. Then the swaps
  are near par and offset each other, and the 1Y FX forward (73%) and the SPY call (44%)
  carry the exposure. CVA covers the whole life. After 5 years A2, the 10Y receiver, is
  the only trade left, so it carries 109% of A's CVA. A1, the 5Y payer, is -28%: while
  both live it hedges A2.
- **EEPE shares come from one date.** Uncollateralized, Effective EE is set at 0.249 years
  and held for the rest of the year. That is the last date before the first quarterly
  floating payment (0.252 years), where the bank receives a net $1.38mm on its payer
  swaps. On that date the SPY call is 64% of EE, hence its 67% EEPE share.
  Collateralized, the running maximum is set at 0.518 years, inside the 6-month payment
  spike. At 0.496 years the bank pays a net $2.2mm on its payer swaps A1 and A3 (fixed
  out, floating in) while collateral still reflects the value before payment. So A1 and
  A3 carry 64% and 42% of collateralized EEPE. The SPY call pays its $1.07mm payoff to the
  bank on the same date, which is why A5's contribution is negative on that date.
- **Offsetting trades get large, opposite contributions.** In the figure, between 1 and 2
  years, A1 and A2 swing between about +1.5mm and -1.5mm while the total stays near zero.
  With one rate factor the two swaps are almost perfectly anti-correlated (-1.00). Small
  changes in their net rate sensitivity over the payment cycle decide whether the netting
  set is in the money when rates are high or when they are low, and that flips which
  swap gets the positive part. The total is stable. The split between two near-perfect
  hedges is not.
- **Under the CSA, A1's sign depends on the convention.** The pro rata allocation gives A1
  -1,905. The derivative gives +1,659. A2's share falls from 11,703 to 4,961. The marginal
  values add up to 11,185, 26% short of the 15,199 total: that gap is the $250k MTA band.
  It is large per trade because A1 and A2 offset each other, so the netting set value v
  is small next to the trade values. When collateral is held, A2's value on the collateral
  date is more than 3.85 times v on 10% of paths and dates. The ranking (A2 largest) holds
  under both conventions. A1's sign does not, so it should not be read as a hedge or a
  driver under the CSA.
- **The hedge works, and the bounds hold.** The 5Y payer cuts B's CVA by 24.7%. The mirror
  receiver adds 25.6%. The first-dollar values are equal and opposite (±17,427), because
  the derivative is linear in the trade. The full changes are not: the hedge saves less
  than its first dollar suggests, and the risk-adding trade costs more. This is the
  convexity bound above.
- **A 109% Euler share does not mean removing the trade saves 109%.** Unwinding A2 (A-P1)
  cuts A's uncollateralized CVA by only 21%, because A1 is then unhedged. Collateralized,
  it changes CVA by +70 (SE 23), about nothing. Euler shares are derivatives at the
  current size. Removing a trade is a large move, and CVA is convex in size. The
  first-dollar CVA of an equal and opposite trade is exactly minus the trade's derivative
  (-73,014 uncollateralized).

## Validation

Tests in `tests/test_attribution.py` (15):

- The allocated exposure paths add up to the netting set exposure on every path: no CSA,
  CSA without a band, CSA with a band, one-way CSA.
- Contributions add up to EE, discounted EE, EPE, EEPE and CVA, and the shares to 1.
- Without a band, each contribution to EPE, EEPE and CVA equals the central finite
  difference of the metric in that trade's size (relative 1e-4). This is the Euler
  property, including the EEPE running-maximum rule.
- With a band, `marginal` matches the finite difference, `allocate` does not, and the
  marginal values do not add up to the total.
- An exact half offset halves exposure on every path. A payer swap against a
  receiver-heavy book lowers EPE, EEPE and CVA and has a negative contribution.
- The incremental CVA of a trade scaled by 1e-4, divided by 1e-4, equals its first-dollar
  CVA (with and without a band).
- first-dollar <= incremental <= standalone CVA. Adding the exact opposite of a trade
  gives the CVA of the book without it.
- A one-trade netting set gets 100% of everything. The running-maximum index matches a hand
  example.

A mutation check confirmed the tests catch three planted errors: collateral split by
current value instead of collateral-date value, the marginal using the pro rata factor,
and the EEPE contribution taken on date k instead of j(k).

## Limitations

- With a threshold or MTA, the collateralized allocation is a convention, not a
  derivative. Per-trade numbers for offsetting trades depend on it (A1 above).
- No PFE attribution. The Euler contribution to a quantile is E[V_i | V = PFE], which
  needs kernel smoothing around one path value and is noisy at 10,000 paths.
- Incremental CVA reuses the base paths, so a proposed trade's dates must fall on the
  existing grid. The stage raises an error otherwise.
- One rate factor makes swap contributions unstable when trades nearly offset (see above).
  A two-factor model would separate the 5Y and 10Y swaps.

## Interview questions

**1. Why allocate with Euler rather than by standalone exposure?** Standalone CVAs ignore
netting and do not add up: A's trades sum to 180,211 against a netting set CVA of 66,931.
Euler contributions add up exactly and each equals the trade's marginal effect, which is
what you need to allocate a charge or a limit and to see which trades hedge others (A1
is negative).

**2. A2 has 109% of the CVA, yet unwinding it saves only 21%. How?** The Euler share is the
derivative at the current size. Unwinding is a full-size change, and CVA is convex in
trade size. Once A2 is gone, A1 (the 5Y payer it was hedging) is exposed on its own. Use
incremental CVA for decisions about whole trades, and Euler for allocation.

**3. How do you allocate collateralized exposure, and what goes wrong?** Split the
collateral across trades and apply the same idea to V - C. Here collateral is split pro
rata to each trade's value on the collateral date. That is exact Euler when H = MTA = 0.
With a threshold or MTA, exposure is not homogeneous, so the allocation cannot also be
the derivative. For near-offsetting trades the split is unstable: A1 is -1,905 under one
convention and +1,659 under the other. A bank picks a convention, documents it, and checks
which conclusions survive a change of convention. Here the ranking survives.
