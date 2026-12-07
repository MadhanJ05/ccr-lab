# SA-CCR benchmark

Code: `src/ccr/saccr/saccr.py` (the standard), `src/ccr/saccr/mapping.py` (products to
SA-CCR trades), `src/ccr/saccr/run.py` (netting sets, variants, trade table). Stage
`stage_saccr` in `src/ccr/pipeline.py`. Config: `saccr` in `config/base.yaml`. Outputs:
`reports/tables/saccr_summary.csv`, `saccr_trades.csv`, `saccr_variants.csv`, DuckDB tables
`saccr_summary` and `saccr_trades`, figure `reports/figures/saccr.png`.

## What it computes

Exposure at default (EAD) for each derivatives netting set under the Basel standardised
approach for counterparty credit risk (SA-CCR, chapter CRE52 of the Basel Framework). It
then compares that EAD with the internal-model form, 1.4 x EEPE, using the EEPE from the
simulation. The ratio of the two is the benchmark: it shows how much more capital the
standardised approach asks for on this book, and why.

Three rows: netting set A without its CSA, netting set A under its CSA (margined), and
netting set B (no CSA). Every trade is also run as its own netting set, so a trade-level
ratio sits next to the netting set ratio. Variants change one input at a time.

## The formulas, with the paragraph each comes from

All paragraph numbers are CRE52 of the Basel Framework, the version in force from
2023-01-01 (last updated 2020-06-05; that update only added a FAQ on benchmark rate reform
under CRE52.51). "Table 2" is the table of supervisory parameters in CRE52.72.

### Top level

| Item | Formula or value | Source |
|---|---|---|
| EAD | alpha x (RC + PFE) | CRE52.1 |
| alpha | 1.4 | CRE52.1 |
| Margined cap | margined EAD is capped at the EAD of the same netting set on an unmargined basis | CRE52.2 |
| RC, unmargined | max{V - C; 0} | CRE52.10 |
| RC, margined | max{V - C; TH + MTA - NICA; 0} | CRE52.18 |
| PFE | multiplier x AddOn(aggregate) | CRE52.20 |
| Multiplier | min{1; floor + (1 - floor) x exp[(V - C) / (2 (1 - floor) AddOn)]}, floor 5% | CRE52.22, CRE52.23 |
| AddOn(aggregate) | sum of the asset class add-ons, no diversification across classes | CRE52.25 |

V is the value of the netting set today, C the net collateral held (here the variation
margin; there is no independent amount, so NICA = 0). TH and MTA are the CSA threshold and
minimum transfer amount.

### Trade level

| Item | Formula or value | Source |
|---|---|---|
| Time parameters | M (maturity), S and E (start and end of the underlying period), T (option exercise date), all in years | CRE52.31 |
| Effective notional | D = d x delta x MF | CRE52.30, CRE52.57 step 1 |
| Adjusted notional, rates | d = notional x SD | CRE52.34 |
| Supervisory duration | SD = [exp(-0.05 S) - exp(-0.05 E)] / 0.05, floored at 10 business days | CRE52.34 |
| Adjusted notional, FX | the foreign currency leg converted to the domestic currency | CRE52.35 |
| Adjusted notional, equity | price of one unit x number of units | CRE52.36 |
| Delta, linear trades | +1 if long the primary risk factor, -1 if short | CRE52.39 |
| Delta, options | bought call +Phi(d), bought put -Phi(-d), sold options the negative; d = [ln(P/K) + 0.5 sigma^2 T] / (sigma sqrt(T)) | CRE52.40 |
| P in the option delta | the forward where appropriate (accounts for rates and dividends) | CRE52.40 FAQ1 |
| sigma in the option delta | supervisory option volatility from Table 2 | CRE52.40, CRE52.72 FAQ2 (required) |
| MF, unmargined | sqrt(min{M; 1 year} / 1 year), M floored at 10 business days | CRE52.48 |
| MF, margined | 1.5 x sqrt(MPOR / 1 year) | CRE52.52 |
| MPOR floor | 10 business days for daily margining; 9 + N for remargining every N days; 20 for netting sets over 5,000 trades or with illiquid collateral | CRE52.50, CRE52.51 |
| Days to years | 250 business days per year | CRE52.53 |

### Asset classes

| Item | Formula or value | Source |
|---|---|---|
| Hedging sets | rates: one per currency; FX: one per currency pair | CRE52.45 |
| Rate buckets | E < 1 year (1), 1 to 5 years (2), over 5 years (3) | CRE52.57 step 3 |
| Rate hedging set | EN = sqrt(D1^2 + D2^2 + D3^2 + 1.4 D1 D2 + 1.4 D2 D3 + 0.6 D1 D3) | CRE52.57 step 5 |
| Rate hedging set, no offset | EN = abs(D1) + abs(D2) + abs(D3), the bank's option | CRE52.57 step 5 |
| Rate add-on | 0.5% x EN, summed over currencies | CRE52.57 steps 6 and 7, Table 2 |
| FX add-on | 4% x abs(sum of D in the pair), summed over pairs | CRE52.59, Table 2 |
| Equity add-on | sqrt[(sum rho AddOn_e)^2 + sum (1 - rho^2) AddOn_e^2], AddOn_e = SF x sum of D for entity e | CRE52.66 |
| Equity factors | index: SF 20%, rho 80%, option vol 75%; single name: SF 32%, rho 50%, option vol 120% | Table 2 |
| Rate and FX option vols | rates 50%, FX 15% | Table 2 |

### US implementation

The US rule (12 CFR 217.132(c), Federal Reserve version) follows CRE52 with the same
supervisory factors, correlations and option volatilities (its Table 3). Differences that
matter here:

- alpha may be 1 for a netting set with a commercial end-user (217.132(c)(5)(iv)). This is
  run as a variant for counterparty B, the corporate.
- S, E and T are counted in business days (divided by 250), not calendar years. A1, the
  5Y swap, ends after 1,826 calendar days (E = 5.0027 on ACT/365), about 1,260 business
  days (E about 5.04), so it is in bucket 3 under either convention.
- P in the option delta is "the current fair value of the instrument or risk factor".
  This engine uses the forward, as CRE52.40 FAQ1 asks.
- The MPOR floor is 10 + N - 1 business days, or 5 + N - 1 for client-facing trades
  (217.132(c)(9)(iv), maturity factor). Same as Basel for daily margining.

The internal-model EAD in the US rule is max(0, alpha x Effective EPE - CVA), with alpha
1.4 and Effective EPE the larger of an unstressed and a stressed calibration
(217.132(d)(2)). The comparison here uses only the current calibration and does not
subtract CVA, so its 1.4 x EEPE is lower than a full IMM EAD would be. See limitations.

## Mapping the products

| Product | Asset class, hedging set | Adjusted notional | Delta | Maturity |
|---|---|---|---|---|
| Payer swap | IR, USD | notional x SD(S, E) | +1 (long the floating rate) | M = E = last payment |
| Receiver swap | IR, USD | notional x SD(S, E) | -1 | M = E |
| FX forward, buy EUR | FX, EUR/USD | EUR notional x spot | +1 | M = expiry |
| FX forward, sell EUR | FX, EUR/USD | EUR notional x spot | -1 | M = expiry |
| Bought SPY call | EQ, S&P 500 index | shares x spot | +Phi(d), P = forward, sigma 75% | M = T = expiry |

SPY tracks the S&P 500, so the option is an equity index trade. S = 0 because every swap
has started (CRE52.31).

## Worked example: netting set B

B has a 7Y receiver swap on $80mm (B1) and a 2Y forward that sells EUR (B2). Both are at
market, so V = 0. No CSA, so C = 0.

1. B1: E = 7.0055 years. SD = [1 - exp(-0.05 x 7.0055)] / 0.05 = (1 - 0.7045) / 0.05 =
   5.910. Adjusted notional 80mm x 5.910 = 472.8mm. Delta -1, MF 1 (maturity over a
   year). D = -472.8mm, in bucket 3.
2. Rate add-on: one bucket, so EN = 472.8mm. AddOn IR = 0.5% x 472.8mm = 2,364,040.
3. B2: EUR notional x spot (1.0894) = 28.77mm. Delta -1, MF 1. AddOn FX = 4% x 28.77mm =
   1,150,657.
4. AddOn = 2,364,040 + 1,150,657 = 3,514,696. Rates and FX are added, not combined.
5. RC = max(0 - 0, 0) = 0. Multiplier = min{1; 0.05 + 0.95 exp(0)} = 1. PFE = 3,514,696.
6. EAD = 1.4 x (0 + 3,514,696) = **4,920,575**.
7. The simulation gives EEPE 1,441,893, so 1.4 x EEPE = 2,018,650. Ratio **2.44x**.

With alpha 1 (US commercial end-user) the EAD is 3,514,696 and the ratio 1.74x.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

| Netting set | RC | AddOn IR | AddOn FX | AddOn EQ | SA-CCR EAD | 1.4 x EEPE | Ratio |
|---|---|---|---|---|---|---|---|
| A, uncollateralized | 1,052,675 | 902,816 | 1,959,580 | 1,735,554 | 7,910,875 | 1,903,253 | 4.16x |
| A, collateralized (margined) | 250,000 | 270,845 | 587,874 | 739,378 | 2,587,335 | 910,363 | 2.84x |
| B | 0 | 2,364,040 | 1,150,657 | 0 | 4,920,575 | 2,018,650 | 2.44x |

The multiplier is 1 in every row: V - C is positive for A and zero for B.

Each trade as its own netting set:

| Trade | What | SA-CCR EAD | 1.4 x EEPE | Ratio |
|---|---|---|---|---|
| A1 | 5Y payer swap $100mm | 3,098,283 | 1,364,631 | 2.27x |
| A2 | 10Y receiver swap $50mm | 2,756,030 | 1,478,808 | 1.86x |
| A3 | 2Y payer swap $75mm | 1,000,508 | 398,794 | 2.51x |
| A4 | 1Y forward, buy EUR | 2,743,411 | 1,183,544 | 2.32x |
| A5 | 6M SPY calls, bought | 3,903,521 | 1,489,429 | 2.62x |
| B1 | 7Y receiver swap $80mm | 3,309,655 | 1,929,882 | 1.71x |
| B2 | 2Y forward, sell EUR | 1,610,919 | 664,173 | 2.43x |

Variants (full table in RESULTS.md):

| Variant | Row | SA-CCR EAD | Change | Ratio |
|---|---|---|---|---|
| A1 moved to bucket 2 | A uncollateralized | 9,576,240 | +21.1% | 5.03x |
| A1 moved to bucket 2 | A collateralized | 3,086,945 | +19.3% | 3.39x |
| No-offset rate formula | A uncollateralized | 7,989,693 | +1.0% | 4.20x |
| MPoR 20 business days | A collateralized | 3,514,070 | +35.8% | 3.86x |
| alpha 1 (US commercial end-user) | B | 3,514,696 | -28.6% | 1.74x |
| Asset classes in quadrature (not CRE52) | A uncollateralized | 5,350,299 | -32.4% | 2.81x |

## Why SA-CCR is 2 to 4 times the simulation

### 1. The supervisory factors are calibrated to stressed volatilities

Take an unmargined trade whose value is driftless and normal with annual volatility sigma
per unit of adjusted notional. Then EE(t) = sigma sqrt(t) phi(0) = 0.399 sigma sqrt(t). EE
rises, so Effective EE = EE, and EEPE over one year is

    EEPE = 0.399 sigma x (integral of sqrt(t) from 0 to 1) = 0.399 x (2/3) x sigma = 0.266 sigma.

So the SA-CCR add-on, SF x adjusted notional, is the EEPE of a one-year at-the-money trade
with volatility SF / 0.266. That is how to read the supervisory factors:

| Class | SF (Table 2) | Implied vol SF / 0.266 | Table 2 option vol | This model |
|---|---|---|---|---|
| FX | 4% | 15.0% | 15% | 6.6% (EUR/USD, 3 years) |
| Equity index | 20% | 75.2% | 75% | 15.9% (SPY, 3 years) |
| Equity single name | 32% | 120% | 120% | not used |
| Rates | 0.5% x SD | 188 bp normal | 50% lognormal | 84 to 93 bp at 2Y to 10Y |

The implied vols for FX and equity match the Table 2 option vols, which suggests this is
how the factors were set. They are stressed levels. This model uses three years of
history. The vol ratio alone is about 2.3x for FX and 2.0x to 2.2x for rates, which is
where the trade ratios sit.

The same algebra explains the margined maturity factor. With daily margining the classical
model's EE is flat at about 0.399 sigma sqrt(MPoR). Divided by the unmargined 0.266 sigma
that is 1.5 sqrt(MPoR / 1 year), which is CRE52.52 exactly. The 3/2 is 0.399 / 0.266.

### 2. Trade effects the formula ignores

- **FX.** A4 (1Y) is 2.32x, close to the vol ratio of 2.27x. B2 (2Y) is 2.43x: the model's
  exposure to spot carries the EUR discount factor to the forward's maturity, while SA-CCR
  takes the full notional.
- **Option.** A5 is bought, so its exposure is its value, which never goes below zero. Its
  EEPE (1,063,878) is close to its value today (1,052,675). SA-CCR counts that value as RC
  and then adds a full add-on of 1,735,554 on top. The add-on is 165% of the option value;
  the model has almost nothing above the value. Ratio 2.62x.
- **Short swap.** SA-CCR holds SD fixed for the whole year. A3, a 2Y swap, loses half its
  duration during that year, so its model exposure grows more slowly. Highest swap ratio,
  2.51x.
- **Payer against receiver.** The swaps pay floating quarterly and fixed semiannually.
  Between a floating payment and the next fixed payment, the fixed receiver is owed about
  a quarter of the fixed coupon, 1.1% of notional. In this base run, A1's mean value is
  -1.10mm in (0.25, 0.5) years and -1.00mm in (0.75, 1.0), and B1's is +0.88mm and
  +0.77mm. That is
  half of the first year. Receivers gain EE from it and payers lose it. SA-CCR ignores
  payment timing, so the receivers have the lowest ratios (A2 1.86x, B1 1.71x) and the
  payers higher ones (A1 2.27x, A3 2.51x).

### 3. No diversification across asset classes

For netting set A (uncollateralized), from `reports/tables/saccr_classes.csv`:

| | Sum of trades alone | Netted | Reduction |
|---|---|---|---|
| Rates only, SA-CCR add-on | 4,896,301 | 902,816 | 81.6% |
| Rates only, model 1.4 x EEPE | 3,242,233 | 559,750 | 82.7% |
| All trades, SA-CCR EAD | 13,501,753 | 7,910,875 | 41.4% |
| All trades, model 1.4 x EEPE | 5,915,205 | 1,903,253 | 67.8% |

Within rates the two approaches net the same way. A1 and A2 sit in bucket 3 and offset in
full; A3 is in bucket 2 with a 1.4 cross term. The difference is across classes. SA-CCR adds
the rate, FX and equity add-ons (CRE52.25). The simulation nets them with the estimated
correlations. Adding the model's class figures the way SA-CCR does gives 559,750 +
1,183,544 + 1,489,429 = 3,232,723; the full netting set is 1,903,253, 41% lower. The
option's value also sits in SA-CCR's RC, undiversified.

So A's 4.16x is the average trade ratio (13.50 / 5.92 = 2.28x) times the netting gap
(0.586 / 0.322 = 1.82x). The quadrature variant, which combines asset classes as if
independent, brings the ratio down to 2.81x. That variant is an illustration only.

B has one trade in each class, so SA-CCR gives no netting benefit at all (4.92mm netted and
alone). The model gives 22%.

### 4. Margined netting set

A under its CSA is 2.84x, lower than unmargined. Both approaches carry the 250k H + MTA
band: SA-CCR as the RC floor TH + MTA - NICA = 250,000 (here V - C is also exactly 250,000),
the model as uncollateralized exposure up to the band. In the model the band alone gives
EEPE 250,000 (MPoR = 0 row of `collateral_decomposition.csv`), and the MPoR adds 400,259
for a total of 650,259. SA-CCR's MPoR part is the add-on, 1,598,097, about 4.0x the model's.
That is the same multiple as unmargined; the common 250k band pulls the netting set ratio
down to 2.84x.

## What the variants show

- **Bucket edge.** A1 ends 5.0027 years out, two days past the bucket 2 limit. In bucket 3
  it offsets the 10Y receiver A2 in full. Moved to bucket 2 it offsets only through the
  1.4 cross term, and EAD rises 21%. A swap a few days shorter would carry a materially
  higher capital charge. The simulation has no such edge.
- **No-offset formula.** Only 1% higher. After the bucket 3 offset both buckets are long
  (D2 = +142.9mm, D3 = +48.9mm), so the two formulas differ only in the cross term: 1.4 in
  place of 2.
- **MPoR 20 days.** MF rises by sqrt(2), the add-on by 41%, EAD by 36%. In the assumption
  study the model's collateralized EEPE rose 11.6% for the same change (module 9). The
  classical model's EEPE is dominated by the band and payment spikes, which do not scale
  with sqrt(MPoR).
- **alpha 1.** B is a corporate; if it is a US commercial end-user, EAD falls 29% and the
  ratio to 1.4 x EEPE is 1.74x.

## Validation

`tests/test_saccr.py`, 16 tests.

- **Basel worked examples.** The Basel paper "The standardised approach for measuring
  counterparty credit risk exposures" (BCBS 279, March 2014, revised April 2014), Annex 4a:
  - Example 1 (three rate trades, unmargined): supervisory durations 7.87, 3.63, 7.49;
    adjusted notionals 78,694, 36,254, 37,428; swaption delta -0.27; effective notionals
    59,270 (USD) and 10,083 (EUR); add-on 347; RC 60; EAD 569. All reproduced.
  - Example 5, rate part (the same trades margined weekly): MPOR 14 days, effective
    notionals 27,934, -12,869 and -3,579, add-on 123, RC 0. Reproduced.
- **Hand checks.** SD and its floor, MF unmargined and margined, the MPOR floors, option
  delta against Black-Scholes without rates (with put-call relation Phi(d) + Phi(-d) = 1),
  bucket edges at 1 and 5 years, the bucket aggregation with 1.4 and 0.6 cross terms, FX
  offset within a pair, equity single-factor aggregation, the multiplier at its floor and at
  1, both RC formulas, the margined cap (CRE52.2 FAQ1 case: a 10-day trade has a higher MF
  margined, 0.3, than unmargined, 0.2), alpha, and the sum over asset classes.
- **Netting property.** Over 200 random swap books, the hedging set add-on is at most the
  no-offset add-on, which is at most the sum of the trades alone.
- **Mapping.** Payer and receiver map to +1 and -1 with the same adjusted notional; the
  forward maps to EUR notional at spot; the option delta uses the forward and the 75% vol.

## Limitations

1. **The IMM comparator is not a full IMM EAD.** No stressed calibration (the US rule and
   CRE53 take the larger of current and stressed Effective EPE), no CVA deduction, alpha
   fixed at 1.4. A stressed calibration would raise 1.4 x EEPE and lower the ratios.
2. **One rate factor.** The model's 82.7% rate offset rests on perfect correlation between
   the 5Y and 10Y rates (MODEL_DOC limitation 2). SA-CCR's 81.6% happens to be close, but a
   two-factor model would net less, which also lowers the ratio.
3. **Collateral at t = 0.** C is the classical model's collateral for today's value. A real
   CSA balance would come from the last margin call.
4. **Calendar years for S, E, M and T.** CRE52.31 asks for years; the US rule counts
   business days. Neither changes a bucket here.
5. **Scope.** Only the products in the book: no basis or volatility hedging sets (CRE52.46,
   52.47), no credit or commodity trades, no multiple margin agreements per netting set
   (CRE52.74).

## Interview questions

**1. Why is SA-CCR so much higher than your internal model?**
Three reasons, in order of size here. The supervisory factors are calibrated to stressed
volatilities: the FX factor is the one-year EEPE of a 15% vol trade, against 6.6% in my
calibration. SA-CCR adds asset class add-ons with no diversification, while the
simulation nets rates, FX and equity with real correlations. And the formula ignores
details that lower model exposure, such as a bought option's exposure being only its value
and the amortization of a short swap. For netting set A that gives 2.3x at the trade level
and 4.2x at the netting set level.

**2. What does the multiplier do, and why is it 1 here?**
It recognizes over-collateralization or a negative mark-to-market. When V - C is negative,
the exponential falls below 1 and scales the add-on down, with a floor of 5%. Here A's V - C
is +1.05mm uncollateralized and +250k collateralized, and B's is exactly 0. A positive or
zero V - C gives a multiplier of 1. If the bank held initial margin, C would exceed V and the
multiplier would start to bite.

**3. A 5Y swap ends two days past five years. Why does that matter?**
SA-CCR puts it in bucket 3 (over 5 years) instead of bucket 2. Within a bucket, long and
short positions offset fully; across adjacent buckets only through a 1.4 cross term. Here
A1 in bucket 3 offsets the 10Y receiver in full. If it ended two days earlier, netting set
A's EAD would be 21% higher. It is a cliff effect of a bucketed standard, and a reason
desks pay attention to maturity dates around bucket edges. An internal model has no such
edge.
