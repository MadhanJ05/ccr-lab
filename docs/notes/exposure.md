# Exposure engine: netting, collateral and Basel metrics

Code: `src/ccr/exposure/` (`engine.py`, `metrics.py`), `src/ccr/collateral/csa.py`.
Config: `config/csa.yaml`, `simulation` in `config/base.yaml`. Outputs in `reports/tables/`:
`exposure_profiles.csv`, `exposure_summary.csv`, `trade_exposure.csv`,
`collateral_decomposition.csv`, `exposure_convergence.csv`, and the SQL reports
`sql_exposure_profile_by_netting_set.csv` and `sql_top_contributors.csv`. Figure:
`reports/figures/exposure_profiles.png`. DuckDB tables: `exposure_profile`,
`exposure_summary`, `trade_exposure`.

## What it computes

For each netting set, the distribution of the bank's credit exposure at future dates, with
and without collateral, and the Basel summary numbers: EE, PFE, EPE, Effective EE and EEPE.

## Method

**Netting.** Trades under one netting agreement offset each other. On every path and date
the netting set value is V_NS(t) = sum of V_i(t). Uncollateralized exposure is

```
E(t) = max(V_NS(t), 0)
```

**Collateral: the classical margin period of risk model.** Under a variation margin CSA
the counterparty posts collateral every day. If it defaults, the last collateral the bank
received was set some days before the bank can close out. That gap is the margin period of
risk (MPoR), 10 business days here, the Basel floor for daily-margined OTC netting sets.
Collateral at t is set from the value at t - MPoR:

```
C(t) = sign(v) * max(|v| - H - MTA, 0),   v = V_NS(t - MPoR)      two-way CSA
E(t) = max(V_NS(t) - C(t), 0)
```

H is the threshold and MTA the minimum transfer amount. With a two-way CSA the bank also
posts (C < 0) when it owes money. 10 business days are taken as 14 calendar days.

*Why H + MTA.* With daily margining a call is only made when the shortfall reaches the
MTA, so a margined position can be under-collateralized by up to H + MTA. The model uses
the full amount. That is the conservative end, and it is the same band SA-CCR uses for the
replacement cost of margined netting sets.

*Simplifications.*

- Both parties keep paying trade cash flows during the MPoR, while collateral stops
  moving at t - MPoR. A payment inside the MPoR therefore moves V(t) away from C(t).
- No initial margin, cash collateral only, no haircuts.
- Collateral for t < MPoR is set from V(0): the CSA is fully margined today.

**Payment spikes.** The first simplification has a visible effect. When the bank makes a
payment inside the MPoR (a fixed coupon on a payer swap, or an FX settlement where it
owes), V(t) jumps up but the collateral still reflects the value before the payment. With
a two-way CSA the bank may also have posted collateral that the defaulted counterparty
does not return. Exposure spikes for one MPoR after the payment. When the bank receives a
payment, exposure dips instead, because the bank is over-collateralized for an MPoR. The
"advanced" model of Andersen, Pykhtin and Sokol (2017) treats who pays what during the MPoR
in more detail. That is a stated limitation here.

**Time grid.** Exposure dates are weekly to the last cash flow (10.008 years), plus every
reset and payment date: 558 dates. The simulation grid adds t - MPoR for each date: 680
dates in all. The spec suggested weekly to 3 months and monthly after. I moved to weekly
throughout because a spike lasts one MPoR (14 days). With the Basel right-point weights a
monthly grid puts a whole month of weight on a payment date. A one-off diagnostic (seed 5,
10,000 paths, not part of `make all`) against a daily grid:

| Grid | A uncoll. EPE | A coll. EPE | A coll. lifetime CVA proxy |
|---|---|---|---|
| Daily (reference) | 916,046 | 302,137 | 15,230 (4,000 paths) |
| Weekly to maturity (used) | 918,386 | 302,885 | 15,256 |
| Weekly to 1Y, monthly after | 920,561 | 301,968 | 14,231 |
| Weekly to 3M, monthly after (spec) | 879,871 | 461,463 | not run |

The spec grid overstates collateralized EPE by 53%. Weekly to 1Y fixes EPE but still
understates collateralized CVA by 7%, because CVA integrates over the whole life.

**Metrics (Basel CRE53).** On exposure dates t_0 = 0 < t_1 < ...:

```
EE(t)         = mean of E(t) across paths
PFE_q(t)      = q-quantile of E(t), q = 95% and 97.5%
EPE           = sum_k EE(t_k) dt_k / T*,          dt_k = t_k - t_{k-1}, t_k <= T*
EffEE(t_k)    = max(EffEE(t_{k-1}), EE(t_k))
EEPE          = sum_k EffEE(t_k) dt_k / T*
T*            = min(1 year, longest maturity in the netting set)
DEE(t)        = mean of D(0, t) E(t), discounted pathwise (used by CVA)
```

**Netting benefit** = (sum of standalone EPE - netted EPE) / sum of standalone EPE, with
every standalone EPE on its netting set's horizon T*, so the sum is comparable.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

| Netting set | Basis | EPE | EEPE | Peak EE | Peak PFE 97.5% (at) | Peak PFE 95% |
|---|---|---|---|---|---|---|
| A | uncollateralized | 920,785 | 1,359,467 | 1,593,590 | 8,478,929 (5.48Y) | 7,078,610 |
| A | collateralized | 301,737 | 650,259 | 1,971,490 | 7,099,913 (1.04Y) | 6,229,390 |
| B | uncollateralized (no CSA) | 1,330,370 | 1,441,893 | 2,281,200 | 10,473,581 (1.96Y) | 8,830,920 |

Monte Carlo standard error of EPE: 6,938 (A uncollateralized), 652 (A collateralized),
9,291 (B).

**Collateral (netting set A).** It cuts EPE by 67.2%, EEPE by 52.2% and peak PFE by only
16.3%. The peak collateralized PFE is a payment spike. On 2027-11-23 (t = 1.0) the FX
forward settles. On paths where EUR has fallen the bank pays the settlement. The same day
it pays a net fixed coupon of about $2.9mm and receives about $1.5mm of floating. These
payments fall inside the MPoR, so exposure jumps for 14 days. Without spikes the collateralized PFE 97.5% stays between about 0.5 and
2.0mm.

EEPE falls less than EPE for the same reason. Effective EE is a running maximum, so the
spike at the 6-month payment date (bank pays fixed, about $2.9mm net) is carried forward
for the rest of the year (collateralized EE is about 0.82mm there, against 0.1 to 0.4mm on
ordinary dates).

What drives the residual exposure (`collateral_decomposition.csv`):

| Variant | EPE | EEPE | Peak PFE 97.5% |
|---|---|---|---|
| Base: MPoR 10 days and H + MTA | 301,737 | 650,259 | 7,099,913 |
| MTA = 0 (MPoR only) | 281,308 | 626,014 | 7,349,913 |
| MPoR = 0 (H + MTA only) | 122,050 | 250,000 | 250,000 |

The MPoR is the main driver. The MTA band adds about 20,000 to EPE. With MPoR = 0 exposure
can never exceed H + MTA = $250k, so EEPE and peak PFE are exactly that.

**Netting.** Benefit 71.9% for A and 23.5% for B.

| Trade | Standalone EPE | Share of standalone sum |
|---|---|---|
| A2 10Y receiver | 992,223 | 30.3% |
| A4 1Y FX forward | 841,860 | 25.7% |
| A1 5Y payer | 776,034 | 23.7% |
| A5 6M SPY call | 509,504 | 15.6% |
| A3 2Y payer | 154,278 | 4.7% |
| B1 7Y receiver | 1,264,640 | 72.7% of B |
| B2 2Y FX forward | 474,409 | 27.3% of B |

A holds payers and a receiver, so its swaps offset each other. With one rate factor the
offset is perfect in direction: the values of A1 and A2 have correlation -1.00 at 1 year.
A two-factor model would let them decorrelate and would show less netting. B's two trades
are only weakly related (correlation about -0.1 between their values at 1 year): the
rates/FX shock correlation of -0.32 is partly cancelled by the forward's own rate
sensitivity. So netting helps less in B. Standalone shares do not add up to the netted EPE.
Euler attribution in Phase 2 gives additive contributions.

**Profile shapes.**

- *A uncollateralized.* Exposure is high in the first year, where the FX forward and the
  SPY call add exposure the swaps do not offset. It almost vanishes between 1.2 and 2.5 years. The
  5Y payer's DV01 (about +$33k per bp at 1.5 years) nearly cancels the 10Y receiver's
  (about -$34.5k), so the netting set is close to rate-neutral. As the payer ages, the
  netting set turns net receiver. Exposure then peaks at 5.5 years, just after the payer
  matures.
- *B.* The 7Y receiver gives the usual swap hump. The 2Y FX forward adds to it until it
  settles. The quarterly sawtooth comes from the swap's payments: exposure drops when the
  bank receives its fixed coupon and rises when it pays floating.

**Convergence** (`exposure_convergence.csv`, uncollateralized EPE, one independent seed per
row, first-year grid):

| Paths | EPE A | SE A | SE x sqrt(N), A | EPE B | SE B | SE x sqrt(N), B |
|---|---|---|---|---|---|---|
| 1,250 | 944,620 | 21,023 | 743,258 | 1,261,770 | 25,857 | 914,173 |
| 2,500 | 930,653 | 13,951 | 697,568 | 1,329,620 | 18,469 | 923,434 |
| 5,000 | 921,703 | 9,777 | 691,312 | 1,332,660 | 13,212 | 934,243 |
| 10,000 | 922,419 | 6,945 | 694,488 | 1,316,220 | 9,223 | 922,257 |
| 20,000 | 920,962 | 4,917 | 695,307 | 1,323,550 | 6,510 | 920,708 |
| 40,000 | 924,496 | 3,470 | 693,981 | 1,316,180 | 4,565 | 912,892 |

SE x sqrt(N) is flat from 2,500 paths on, so the error falls as 1/sqrt(N). At 10,000 paths
the EPE standard error is 0.75% (A) and 0.70% (B).

## Worked example

**Collateralized exposure on one path (netting set A, H = 0, MTA = $250k).** Illustrative
numbers.

1. On day t - MPoR the netting set is worth +3.00mm. The counterparty has posted
   3.00 - 0.25 = 2.75mm.
2. Over the MPoR rates fall and the value rises to +3.80mm. Exposure is
   max(3.80 - 2.75, 0) = 1.05mm.
3. Second path: on day t - MPoR the value is -2.00mm, so the bank has posted 1.75mm. During
   the MPoR the bank pays a 2.50mm coupon, and the value moves to +0.50mm. Exposure is
   max(0.50 - (-1.75), 0) = 2.25mm. Uncollateralized exposure would be only 0.50mm; the
   other 1.75mm is the posted collateral the bank does not get back.

**EPE vs EEPE on a toy profile.** Dates 0, 0.25, 0.5, 0.75, 1.0 with EE 0, 4, 2, 5, 1:

```
EPE  = (4 + 2 + 5 + 1) x 0.25 = 3.0
EffEE = 0, 4, 4, 5, 5
EEPE = (4 + 4 + 5 + 5) x 0.25 = 4.5
```

## Validation

Tests in `tests/test_exposure.py` (13):

- Netting never increases EE at any date, and the netting benefit is between 0 and 1.
- A trade plus its mirror image has zero exposure on every path.
- H = 0, MTA = 0 and MPoR = 0 give exactly zero collateralized exposure.
- On a deterministic path V(t) = k t, exposure is k MPoR + H + MTA once collateral is
  posted, and k t before.
- A one-way CSA never increases exposure; a two-way CSA can (posted collateral at risk).
- An infinite threshold gives the uncollateralized profile exactly.
- A single par swap: EE 0 at inception, a hump in early to mid life, 0 at maturity.
- Metric formulas on hand-checked profiles: time weights, EPE of a constant, Effective EE,
  EEPE >= EPE, PFE equals the empirical quantile.
- The EPE standard error halves when paths quadruple (ratios within 0.5 +/- 0.08).

## Limitations

- One rate factor: payer and receiver swaps are perfectly anti-correlated, which
  overstates netting between them.
- Classical MPoR model: payments during the MPoR, posting behaviour around default and
  close-out costs are simplified. Payment spikes drive the collateralized peak PFE and
  inflate EEPE through the running maximum.
- MTA treated as a full H + MTA under-collateralization band (conservative).
- Cash VM only: no initial margin, no securities collateral, no haircuts, no FX mismatch.
- Business days approximated as 7/5 calendar days; holidays ignored.
- PFE uses the empirical quantile of 10,000 paths. At 97.5% that is about the 250th worst
  path, so peak PFE carries more noise than EE.

## Interview questions

**1. Why is EEPE higher than EPE, and why is the gap bigger for the collateralized
netting set?** Effective EE never decreases within the first year, so any early peak is
carried forward. That stops a bank from understating exposure on short trades that will be
rolled over. For netting set A collateralized, the early peaks are payment spikes. The
6-month spike is carried to year end, so EEPE is more than twice EPE.

**2. A two-way CSA should reduce exposure. Can it ever increase it?** Yes. If the bank has
posted collateral and the counterparty defaults, the bank may not get that collateral back.
On a path where the value moves in the bank's favour during the MPoR, or where the bank
makes a payment, the posted collateral adds to exposure. The test suite shows paths where
two-way collateralized exposure exceeds uncollateralized. On average collateral still cuts
EPE by 67% here.

**3. What drives the remaining exposure under daily margining?** Mostly the margin period
of risk. With MPoR = 0 exposure is capped at H + MTA = $250k; with the MPoR it reaches
$302k EPE and spikes of several million around payments. The MPoR length matters most;
Phase 2 tests 5, 10 and 20 days. The time grid also has to be finer than the MPoR. On the
spec's monthly grid, collateralized EPE came out 53% too high.
