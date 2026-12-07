# Model documentation: ccr-lab counterparty credit risk engine

Version 1.7 (Phase 1, exposure attribution, assumption study, securities financing,
SA-CCR benchmark, supervisory stress test, backtesting and monitoring, ML surrogate
prototype), 2026-12-06. Valuation date of the base run: 2026-11-23.

This document follows the structure that US supervisory guidance on model risk management
(SR 11-7) expects of bank model documentation. It describes what the model is for, how it
works, what it assumes, how it was tested and how it should be monitored. Numbers quoted
here come from the base run (10,000 paths, seed 20261123) and are listed in full in
[RESULTS.md](RESULTS.md). The per-module notes in [docs/notes/](docs/notes/) give the
formulas, worked examples and test lists in more detail.

## Contents

1. Model purpose and intended use
2. Products and scope
3. Methodology
4. Data and data quality
5. Assumptions and limitations
6. Validation
7. Ongoing monitoring plan
8. Model change log

---

## 1. Model purpose and intended use

**Purpose.** The model measures counterparty credit risk on OTC derivatives and on
securities financing transactions (repo and securities lending). For each netting set it
produces:

- exposure profiles: expected exposure (EE), discounted EE and potential future exposure
  (PFE at 95% and 97.5%) on a time grid out to the last maturity
- Basel exposure metrics: EPE, Effective EE and EEPE (CRE53 definitions)
- unilateral credit valuation adjustment (CVA), with its sensitivity to the credit spread
  (CS01) and to a parallel move in the rate curve

Each metric is produced with and without a variation margin agreement (CSA), so the effect
of netting and collateral can be read off directly.

**Intended uses.**

| Use | Metric | Comment |
|---|---|---|
| Credit limit monitoring | Peak PFE 97.5% | Real-world calibration, the usual basis for PFE |
| Capital benchmark | EEPE, and 1.4 x EEPE as an internal-model-style EAD; SA-CCR EAD (CRE52) | Comparison only; not a regulatory EAD |
| CVA estimate | CVA, CS01, rate sensitivity | Indicative only, see below |
| Netting and collateral analysis | Netting benefit, collateral reduction | Same paths for every basis |
| Risk drivers and new-trade CVA | Euler contributions to EPE, EEPE and CVA; incremental CVA | Under a CSA with an MTA the split is a convention |
| Stress testing | PV, EEPE, peak PFE and CVA under the Fed supervisory severely adverse scenario, split by factor | Instantaneous shocks to market levels; model parameters unchanged |
| SFT haircut and margin analysis | SFT EPE and PFE against haircut, MPoR, collateral type and correlation; Basel comprehensive-approach E* | Exposure only, no SFT CVA |
| Model performance evidence | PFE backtest (1 month, 97.5%), historical VaR and ES backtest, monitoring report | Hypothetical portfolio; see section 6.3 |
| Surrogate pricer prototype | EE, PFE, EEPE and CVA from surrogate values, against full repricing | Research only; no other reported number uses a surrogate |

**Not intended for.**

- Market CVA pricing or CVA hedging. Volatilities are historical, not implied, and the
  credit spreads are rating-index proxies, not the counterparties' own CDS curves.
- Regulatory capital under an approved internal model. The engine has no supervisory
  approval and has not had an independent validation.
- Products outside section 2.

**Status.** This is a demonstration model built on real public market data and a
synthetic portfolio. It is documented and tested as a bank model would be, so that its
methodology and evidence can be reviewed in that frame.

## 2. Products and scope

**Risk factors.** USD short rate (one factor), EUR/USD spot, SPY spot. Three correlated
Brownian motions.

**Products.**

| Product | Valuation on each path | Analytic time-0 price |
|---|---|---|
| USD fixed-float interest rate swap, payer or receiver | Hull-White zero-coupon bonds, per-path floating fixings | Single-curve discounting |
| EUR/USD FX forward, buy or sell EUR | Discounted forward from simulated spot and USD bonds, flat EUR rate | Same formula at t = 0 |
| European option on SPY, call or put | Black-Scholes with the forward variance implied by the joint model | Same formula at t = 0 |

**Portfolio (synthetic, `config/portfolio.yaml`).** All trades are new and at market on the
valuation date. Swaps are struck at par, the FX forwards at the forward rate, and the option
at the money.

| Netting set | Counterparty | Credit proxy | CSA | Trades |
|---|---|---|---|---|
| A | Hedge fund | ICE BofA BBB OAS | Two-way VM, threshold 0, MTA $250k, MPoR 10 business days | 5Y payer $100mm, 10Y receiver $50mm, 2Y payer $75mm, 1Y buy EUR $50mm, 6M SPY call on $20mm |
| B | Corporate | ICE BofA single-A OAS | None | 7Y receiver $80mm, 2Y sell EUR $30mm |

**Securities financing (`config/base.yaml`, section `sft`).** Each SFT is its own netting
set, daily remargined, with a 5-business-day MPoR. The bank is the lender in all three.

| Netting set | Type | Bank lends | Collateral held | Terms |
|---|---|---|---|---|
| S1 | Securities lending | $100mm SPY | Cash | 102% |
| S2 | Reverse repo | $100mm cash | 10Y Treasury note (par, new issue) | 2% haircut |
| S3 | Securities lending | $100mm SPY | 10Y Treasury note | 102% |
| S1+S2 | Contrast: S1 and S2 under one master netting agreement | | | |

**Out of scope.** Multi-currency rates, basis
between discount and projection curves, credit derivatives, exotic or path-dependent
products, initial margin, wrong-way risk, own-default adjustment (DVA).

## 3. Methodology

The engine runs as a sequence of stages, each writing tables to `reports/tables/` and to
DuckDB. `make all` runs every stage from the committed data snapshot.

### 3.1 Yield curve ([notes](docs/notes/curves.md))

- Inputs: 11 Treasury constant maturity (CMT) par yields from 1M to 30Y on the valuation
  date.
- Bootstrap: tenors up to 1Y are zero-coupon (converted from bond-equivalent yield).
  Tenors from 2Y are semiannual par bonds. Par yields are interpolated linearly to fill the
  semiannual grid, then zero rates are solved one node at a time.
- Interpolation: linear in log discount factors (piecewise flat forwards).
- Outputs: discount factors, zero and forward rates, par swap rates, DV01 and key-rate
  DV01 at 2Y, 5Y, 10Y and 30Y.
- Single curve: the same Treasury curve discounts and projects.

### 3.2 Risk factor models ([notes](docs/notes/models.md))

**Rates: Hull-White one factor.** dr = (theta(t) - a r) dt + sigma dW. The model is written
as r(t) = x(t) + phi(t), with x an Ornstein-Uhlenbeck process started at 0. phi(t) is set
so the model reprices the initial curve exactly. Zero-coupon bonds at each node come from
the closed form P(t, T) = A(t, T) exp(-B(t, T) r(t)).

The pathwise discount factor D(0, t) needs the integral of r. The engine simulates x(t)
and its integral jointly with the exact bivariate Gaussian transition, so there is no time
discretization error on any grid. The deterministic part of the integral is taken as
-ln P(0, t) plus a closed-form variance term, so the curve's piecewise-flat forwards are
never integrated numerically.

**FX and equity.** Geometric Brownian motion under the USD risk-neutral measure. EUR/USD
drifts at r_USD(t) - r_EUR, with r_USD the simulated short rate and r_EUR a flat rate
(euro short-term rate on the valuation date). SPY drifts at r_USD(t) - q, with q a
trailing dividend yield. Both are stepped exactly in log space using the pathwise integral
of r.

**Correlation.** A 3 x 3 matrix applied through a Cholesky factor. The engine checks that
the matrix is positive semi-definite before use.

**Calibration (historical, real-world).** No free swaption or FX option vols are
available, so every parameter is estimated from 3 years of daily history ending on the
valuation date.

| Parameter | Value | Method |
|---|---|---|
| Hull-White a | 0.0229 | Least-squares fit of sigma B(tau) / tau to the annualized vol of daily zero-rate changes at 2Y, 3Y, 5Y, 7Y, 10Y |
| Hull-White sigma | 93.7 bp | Same fit |
| EUR/USD vol | 6.60% | Std of daily log returns x sqrt(252) |
| SPY vol | 15.86% | Same, on dividend-adjusted closes |
| SPY dividend yield | 1.07% | Trailing 1-year log return of adjusted close minus close |
| Correlation rates/FX, rates/SPY, FX/SPY | -0.32, 0.09, 0.05 | Pearson correlation of daily 2Y zero-rate changes, EUR/USD and SPY log returns |

Historical calibration is the usual basis for PFE. A market CVA would calibrate to
implied vols instead. Every parameter can be overridden in `config/base.yaml`.

**Simulation.** 10,000 paths as 5,000 antithetic pairs. Monte Carlo standard errors are
computed from the pair averages, which are independent.

### 3.3 Products ([notes](docs/notes/products.md))

Every product has a vectorized price over paths at any grid time and an analytic time-0
price.

- Swap: fixed leg K sum(tau_i P(t, T_i)). Between resets the floating leg is
  (1 + L_fix tau) P(t, T_next) - P(t, T_end), with the fixing L_fix stored per path at each
  reset date.
- FX forward: N_EUR [S(t) exp(-r_EUR (T - t)) - K P(t, T)].
- SPY option: Black-Scholes on the forward, with total variance that adds the bond
  variance and the equity/rate covariance from the joint model.

### 3.4 Exposure, netting and collateral ([notes](docs/notes/exposure.md))

- Netting set value: V_NS(t) = sum of trade values on each path.
- Uncollateralized exposure: E(t) = max(V_NS(t), 0).
- Collateral, classical margin period of risk (MPoR) model: collateral at t is set from
  the netting set value one MPoR earlier, v = V(t - MPoR):

  ```
  C(t) = sign(v) max(|v| - H - MTA, 0)      (two-way CSA)
  E(t) = max(V(t) - C(t), 0)
  ```

  MPoR is 10 business days (14 calendar days). The threshold H plus the minimum transfer
  amount MTA is treated as a band of under-collateralization, which is conservative.
- Time grid: weekly to the last cash flow, plus every reset and payment date (558 exposure
  dates), plus the lookback date t - MPoR for each (680 simulation dates).
- Metrics on exposure dates, Basel definitions: EE, PFE at 95% and 97.5% (empirical
  quantile), EPE and EEPE as time-weighted averages over min(1 year, maturity), Effective
  EE as the running maximum of EE.
- Discounted EE is computed path by path, DEE(t) = mean of D(0, t) E(t), so the covariance
  between rates and exposure is kept.
- Netting benefit: 1 - netted EPE / sum of standalone EPEs.

### 3.5 CVA ([notes](docs/notes/cva.md))

```
CVA = LGD x sum_i DEE(t_i) [S(t_{i-1}) - S(t_i)]
S(t) = exp(-lambda t),   lambda = s / LGD,   LGD = 60%
```

- s is the ICE BofA option-adjusted spread of the counterparty's rating bucket on the
  valuation date (BBB 120 bp for A, single-A 80 bp for B), used as a CDS proxy.
- The standard error comes from the pathwise CVA of each antithetic pair.
- CS01: CVA with the spread 1 bp higher, minus base CVA.
- Rate sensitivity: the whole simulation is rerun on the curve shifted by -25 bp and
  +25 bp with the same random numbers. Trades keep their base-curve strikes.

### 3.6 Exposure attribution ([notes](docs/notes/attribution.md))

- Uncollateralized, Euler allocation: E(t) = sum_i V_i(t) 1{V(t) > 0} on every path, so
  trade i contributes E[V_i(t) 1{V(t) > 0}] to EE. Contributions add up exactly and equal
  the derivative of EE in the trade's size (EE is homogeneous of degree one).
- Collateralized: collateral is split pro rata to each trade's value on the collateral
  date, C_i = C V_i(t - MPoR) / V(t - MPoR), and the same rule is applied to V - C. This
  is exact Euler when H = MTA = 0. With a band it adds up but is not the derivative; the
  derivative is reported alongside it.
- EPE, discounted EE and CVA take the contributions directly. EEPE takes each trade's EE
  contribution on the date where the running maximum of EE was set.
- Incremental CVA of a proposed trade: CVA with the trade minus CVA without it, on the
  same paths, with a standard error from the pathwise difference. First-dollar CVA is the
  derivative at zero size.

### 3.7 Assumption study ([notes](docs/notes/assumptions.md))

PV, EEPE, peak PFE and CVA are recomputed with one assumption changed at a time: curve
interpolation (cubic spline on zero rates, PCHIP on par yields), curve level ±25 bp (with
booked terms and re-struck at market), the curve of another date (2021-11-23, re-struck),
MPoR of 5, 10 and 20 business days, and LGD 40% (hazard re-implied from the spread, and
held). Rows on the base grid reuse the base random numbers, so their changes have paired
standard errors. Results are in section 5 and RESULTS.md.

### 3.8 Securities financing ([notes](docs/notes/sft.md))

- Classical MPoR with two moving legs. Owed to the bank: N u_L(t). Collateral units are set
  at the last margin call, t - MPoR, to m times the value owed, then frozen:
  held(t) = m N u_L(t - M) u_C(t) / u_C(t - M). E(t) = max(owed - held, 0). A repo haircut
  h is m = 1 / (1 - h).
- Unit values on the Phase 1 paths: cash is the bank account (repo rate = simulated
  short rate), SPY the simulated price, Treasury notes are par semiannual notes repriced
  with Hull-White zero-coupon bonds. Coupons paid inside the MPoR stay with the bank and
  are added back with overnight interest; coupon dates are on the grid.
- Weekly grid to a one-year horizon, plus every t - MPoR. Basel EPE and EEPE over the year.
- Benchmark: Basel comprehensive approach E* (CRE22.46 for one SFT, CRE22.65 for a netting
  set), supervisory haircuts from CRE22.49 scaled to the 5-day repo-style holding period
  (CRE22.57, CRE22.59).
- Sweeps, one input at a time: haircut, cash collateral level, collateral maturity, SPY
  volatility, rates-equity correlation (hence SPY-note correlation), MPoR.

### 3.9 SA-CCR benchmark ([notes](docs/notes/saccr.md))

- SA-CCR EAD = 1.4 (RC + multiplier x AddOn) per CRE52 (in force 2023-01-01): RC
  unmargined and margined (TH + MTA - NICA floor), multiplier with its 5% floor, asset
  class add-ons summed. Rates: hedging set per currency, three maturity buckets with
  supervisory duration and the 1.4 and 0.6 cross terms. FX: per currency pair. Equity:
  single-factor formula, index SF 20% and correlation 80%.
- Maturity factor sqrt(min(M, 1)) unmargined, 1.5 sqrt(MPOR / 250) margined with the
  10-business-day floor. Margined EAD capped at the unmargined EAD (CRE52.2).
- Mapping: swaps delta +1 payer, -1 receiver; FX forwards at EUR notional x spot; the SPY
  call as an index option, supervisory delta with the forward and the 75% Table 2 vol.
- Compared with 1.4 x EEPE from the simulation per netting set, per trade and per asset
  class. Variants: no-offset rate formula, A1 across the 5-year bucket edge, MPoR 20 days,
  alpha 1 for a US commercial end-user (12 CFR 217.132(c)(5)(iv)).

### 3.10 Stress test ([notes](docs/notes/stress.md))

- Scenario: the Fed's 2026 supervisory severely adverse scenario (final, February 2026),
  13 quarters from 2026 Q1, jump-off 2025 Q4.
- Each quarter is an instantaneous shock to the valuation-date market, measured from the
  jump-off: changes in the 3M, 5Y and 10Y Treasury yields interpolated in maturity (flat
  outside) and added to the CMT par yields before a new bootstrap; the percentage changes
  in the Dow Jones Total Stock Market index and USD per euro applied to SPY and EUR/USD;
  the change in the BBB spread (BBB yield minus 10Y yield) applied to a BBB name, other
  names in proportion to their spread.
- Trades at booked terms; Hull-White parameters, vols, correlations and the EUR rate
  unchanged; same grid and seed as base. Worst quarter = largest total CVA (A under its CSA
  plus B). At that quarter, factors are added in the order rates, FX, equity, credit, and
  also applied alone.

### 3.11 Backtesting and monitoring ([notes](docs/notes/backtest.md))

- PFE backtest. On each month-end start date from January 2013, every parameter is
  recalibrated with the 3 years of data up to that date (same code as the base
  calibration), the portfolio of `config/portfolio.yaml` is struck at market, and the
  model's 1-month value distribution (10,000 paths, one exact step) is compared with the
  value of the same trades on the actual market one month later. Exceedances of the 97.5%
  quantile (the PFE) and of the 2.5% quantile are counted for each netting set and each
  trade; Kupiec, Christoffersen and the binomial traffic light are applied. A second run
  with weekly start dates shows the effect of overlapping windows.
- Revaluation on a realized market uses the pricers' formulas on a bootstrapped curve and
  spot values; pricing parameters stay at the start date's values.
- Historical VaR and ES. Each of the last 250 days, the whole book is struck at market
  and revalued under the 500 preceding daily changes of zero rates (absolute, at the 11 CMT
  maturities), EUR/USD and SPY (log returns), one day forward. VaR 99% and ES 97.5% are the
  empirical quantile and tail mean; realized P&L revalues the trades on the next day's
  market.
- Monitoring report: 18 metrics with thresholds in config (section 7).

### 3.12 ML surrogate pricers ([notes](docs/notes/ml.md))

- Prototype. A surrogate maps the simulation state at a grid date (Hull-White x, the
  fixing of the running swap period, log EUR/USD, log SPY; each only while a trade that
  depends on it is alive) to the netting-set value. The state is sufficient: the pricers
  are functions of it.
- Methods: least-squares polynomial of degree 3 per date; LightGBM per date (linear
  leaves); one LightGBM model for all dates with t as an input (one bin per date, target
  standardized per date); and the Longstaff-Schwartz regression of discounted future cash
  flows on the same polynomial, which needs no pricer.
- Training data come from an independent simulation (5,000 paths; 20,000 as well for the
  cash-flow regression). The surrogate values replace the pricers on the 10,000 base
  paths; the exposure engine, the CSA and CVA run unchanged and are compared with full
  repricing on the same paths, so Monte Carlo noise cancels.

## 4. Data and data quality

### 4.1 Sources ([notes](docs/notes/data.md))

| Series | Content | Source | Use |
|---|---|---|---|
| DGS1MO to DGS30 (11) | Treasury CMT yields | FRED (Federal Reserve H.15) | Curve, Hull-White calibration |
| SOFR | Secured overnight financing rate | FRED (New York Fed) | Reference only in v1 |
| DEXUSEU | USD per EUR, noon buying rate | FRED (Federal Reserve H.10) | FX spot and vol, correlation |
| BAMLC0A3CA, BAMLC0A4CBBB, BAMLH0A0HYM2 | ICE BofA OAS: single-A, BBB, high yield | FRED | CVA spreads |
| SPY, SPY_ADJ | SPY close and dividend-adjusted close | Yahoo Finance via yfinance | Equity spot, vol, dividend yield, correlation |
| Euro short-term rate | One value, 2.443% on the valuation date | ECB via FRED | Flat EUR rate (config) |
| 2026 supervisory scenario | Severely adverse paths (domestic, international) and the historical files for the jump-off quarter | Federal Reserve Board | Stress test |

### 4.2 Storage and reproducibility

- Raw downloads are frozen in `data/snapshot/2026-12-06/` with a manifest of SHA-256
  hashes. DuckDB holds `raw_*` and `clean_*` tables built from the snapshot.
- Valuation date: the latest date on which every required series has a clean value. H.10
  FX is published weekly with a lag, so on the download date (2026-12-06) this is
  2026-11-23.
- Licensed data: ICE allows internal use only and Yahoo's terms do not allow
  redistribution. Their files are kept out of git. The derived inputs (the two spreads,
  SPY spot, vols, dividend yield, correlations) are committed in
  `config/market_params_2026-11-23.yaml`, each with its source, as-of date and the hash of
  the raw file it came from. With the licensed files present, `make calibrate` regenerates
  that file byte for byte (tested).
- Fed scenario files are in `data/snapshot/2026-12-06/fed/`, hashed in the manifest. The
  scenario paths are committed. The Fed's historical files carry ICE BofA yield and Dow
  Jones index history, so they are kept out of git; their jump-off quarter is committed in
  `config/fed_jumpoff_2026.yaml` with the hashes of the files it came from (tested
  against them when present).
- The backtests and the monitoring report read daily SPY prices, so they run only where
  the licensed files are present. Their tables are committed and are not regenerated in
  CI; the point-in-time calibration on the valuation date reproduces the committed market
  parameters exactly (tested).
- FRED carries only 3 years of ICE BofA history (from 2023-12-05). This is enough for the
  valuation-date spread, not for a long spread history.

### 4.3 Data-quality checks

`src/ccr/data/quality.py` runs on every series and writes an exceptions table.

| Check | Rule | Severity |
|---|---|---|
| Missing business day | No value on a day the series' calendar expects one | Warning |
| Stale value | Unchanged for 5 consecutive observations | Warning |
| Outlier change | abs(x - median) / MAD above 10 on a 252-day trailing window, with a MAD floor | Warning |
| Out of range | Outside hard bounds per series; the value is dropped from clean data | Error |
| Stale feed | Last value older than 3 business days at snapshot time (10 for H.10 FX) | Warning |
| Curve inversion | 10Y below 2Y or below 3M | Info |

Each check has a test that injects the fault and asserts that it is caught.

**Results on the snapshot.** 63,814 clean rows. 1,767 exceptions: 0 errors, 485 warnings,
1,282 info flags. The warnings are explained events: short-rate moves in the 2022 hiking
cycle, bills at the zero lower bound, SOFR around policy and quarter-end dates, and equity
sell-offs. In the quarter before the valuation date there are 2 warnings. One is on a
valuation input: a 12 bp one-day move in the 6M bill yield on 2026-11-10 (4.26% to 4.38%).
The yield stayed between 4.38% and 4.46% over the next two weeks, so it was a real
repricing, not a bad print, and the value is kept. The info flags are the 2019 and 2022 to 2025 inversions. No value used by
the model was dropped or changed.

## 5. Assumptions and limitations

| # | Assumption or limitation | Effect on results | Direction | Plan |
|---|---|---|---|---|
| 1 | Single Treasury curve for discounting and projection; real swaps are SOFR-based and OIS-discounted | Swap PVs and DV01 differ from a SOFR curve; swap spreads are ignored | Large on booked trades, small at market | Study: ±25 bp moves CVA by up to 30% (B) with booked terms, under 2% re-struck |
| 2 | One rate factor: all rate moves perfectly correlated along the curve | Payer and receiver swaps offset perfectly in direction; netting set A's 71.9% netting benefit is overstated | Understates A's exposure | Note; a two-factor model is out of scope |
| 3 | Hull-White vol fitted to 2Y to 10Y | Model vol 93 bp against 33 bp historical at 3M; 30Y vol understated (68 bp vs 78 bp) | Overstates short-tenor rate exposure | Monitor fit RMSE; vol not varied in the study |
| 4 | Historical (real-world) calibration | Standard for PFE; CVA is not a market price | Either | Stated in use limits |
| 5 | Gaussian short rate | Negative rates possible: 0.6% of paths at 5Y, 1.6% at 10Y | Small | Note |
| 6 | Constant FX and equity vols, flat EUR rate, no smile | Option and FX exposure tails may be off | Likely understates tails | Note |
| 7 | Correlations are a 3-year average | Regime changes not captured; rates/FX sign drives FX forward exposure | Either | Monitor drift |
| 8 | Classical MPoR collateral model | Payment spikes inside the MPoR drive collateralized peak PFE (7.10mm at 1.04Y, the 1Y FX forward settling) and lift EEPE through the running maximum | Conservative near payments | Note; the advanced model of Andersen, Pykhtin and Sokol is a possible extension |
| 9 | H + MTA treated as one band of under-collateralization | Collateral lags by up to H + MTA | Conservative | Note |
| 10 | Derivatives: cash VM only, no initial margin, no securities collateral | Collateralized exposure higher than with IM | Conservative | Securities collateral with haircuts is modelled for SFTs (section 3.8) |
| 11 | Business days as 7/5 calendar days, no holiday calendar in the MPoR | MPoR is 14 calendar days everywhere | Negligible | Note |
| 12 | Rating-index OAS as CDS proxy, flat in maturity | CVA level depends on the CDS-bond basis and on the proxy choice | Either | Stated in use limits |
| 13 | Credit triangle, fixed LGD 60% | No recovery uncertainty; CVA moves with LGD through the hazard | Small under spread-implied hazard | Study: LGD 40% moves CVA by -2% to -5% with the hazard re-implied, -33% with it held |
| 14 | Unilateral CVA, exposure independent of default | No DVA, no wrong-way risk | Understates CVA for a hedge fund that is long the same risk | Phase 3 |
| 15 | Linear interpolation of par yields | Forward spike at 19.5Y and drop at 20Y from the 20Y/30Y inversion; no trade reaches it (longest is 10Y) | None on this portfolio | Study: PCHIP par interpolation removes the jump and moves CVA by at most 0.12% |
| 16 | New, at-market synthetic trades; no fixings history, no business-day adjustment, no payment lag | Results are for a clean book, not a seasoned one | Not applicable | Note |
| 17 | PFE as an empirical quantile of 10,000 paths | Peak PFE 97.5% rests on about 250 tail paths and is noisier than EE | Noise | Monitor standard error |
| 18 | Collateralized attribution splits collateral pro rata to trade values on the collateral date | With the $250k MTA the split is not the derivative; A1's CVA contribution is -1,905 by the split and +1,659 by the derivative | Convention | Both reported; ranking checked under both |
| 19 | MPoR of 10 business days (the floor for daily-margined OTC netting sets) | Collateralized CVA -21.5% at 5 days, +36.9% at 20 days; the largest effect of any modelling choice on netting set A | Either | Study row (e); 20 days applies to large or illiquid netting sets |
| 20 | SFT close-out: collateral frozen for a 5-business-day MPoR, no liquidation cost, notes priced on the Treasury curve, repo rate = Treasury short rate | Exposure is the MPoR move beyond the margin buffer; EPE is 2.2x at 10 days and 4.1x at 20 days for S1 | Understates if close-out is slow or costly | Sweep in RESULTS.md; a liquidation cost would act as a smaller haircut |
| 21 | SFTs: one-year horizon with constant terms, SPY dividends inside the MPoR ignored (about 0.02% of the position), no wrong-way risk between counterparty and collateral | Small for Treasury collateral | Understates for equity collateral from an equity fund | Note |
| 22 | SPY given the 20% main index equity haircut by look-through (CRE22.49 gives a fund the highest haircut of what it can hold) | E* for S1 and S3 | None if look-through is allowed; 30% haircut otherwise | Note |
| 23 | SA-CCR comparator 1.4 x EEPE uses the current calibration only, no stressed EPE and no CVA deduction (12 CFR 217.132(d)(2)) | The IMM-style EAD is lower than a full IMM EAD would be | Overstates the SA-CCR / IMM ratio | Note; stress testing is module 12 |
| 24 | SA-CCR time parameters in calendar years (CRE52.31); the US rule counts business days / 250 | None on this book: no trade is near a bucket edge under one convention and not the other | None | Note |
| 25 | Stress as an instantaneous shock to market levels; vols, correlations and Hull-White parameters unchanged | No ageing of trades along the scenario; the VIX move (26 to 67) is not passed to exposure | Understates exposure in stress | Note; approach 2 (scenario-path drifts) and a stressed calibration are extensions |
| 26 | Scenario changes measured from its 2025 Q4 jump-off and applied to 2026-11-23 levels | The stressed 3M yield is 0.77%, not the scenario's 0.1% | Either | Note |
| 27 | Stress credit mapping: BBB spread change to a BBB name, proportional for others | B (single-A) goes to 387 bp; an additive rule would give 540 bp | Either | Note |
| 28 | Hull-White mean reversion bounded at a >= 1e-4 | When zero-rate vol rises with maturity (2013 to early 2023) the fit sits at the bound with a flat vol: 10Y vol 87% of historical, 2Y 141% | Understates long-end rate exposure in low-rate regimes | Finding F14; negative a or a second factor would need a model change |
| 29 | Backtest portfolio is hypothetical: the booked composition re-struck at market on each start date | Tests the risk factor models, not a seasoned book's moneyness | Not applicable | Note |
| 30 | PFE backtest at a 1-month horizon only; collateral (MPoR) not backtested | No direct evidence for long horizons or the collateralized exposure | Unknown | Note; pooled long-horizon tests are an extension |
| 31 | Backtests use the flat EUR rate of the valuation date and the start date's vols for revaluation | FX drift off by up to 0.25% of spot a month in 2014-2022; no vega P&L | Small | Note |
| 32 | Historical VaR: equal weights over 500 days, no volatility scaling, no vol or spread scenarios | VaR reacts slowly to regime changes; currently held up by the April 2025 and November 2024 moves | Either | Note |
| 33 | Surrogates trained on the base run's model and parameters | A market move or recalibration needs a retrain | Not applicable | Prototype only |
| 34 | Polynomial surrogate: one generic basis (all monomials up to degree 3) | Misses the call's payoff kink in its last three months; EEPE for A under its CSA 1.7% low | Understates near option expiry | Note; a payoff basis function would fix it |
| 35 | LightGBM settings chosen by hand on this book; timings from one run on one machine | Accuracy and speed would move with tuning, hardware and implementation | Either | Note |

## 6. Validation

This section records the developer's own testing. An independent validation has not
been performed.

### 6.1 Conceptual soundness

- **Hull-White one factor** is a standard exposure model. Bond prices are closed form,
  the model fits the initial curve by construction, and Gaussian rates make the joint
  simulation with FX and equity exact. Its known weakness for this book is the single
  factor (limitation 2).
- **Exact simulation.** x(t) and its integral are drawn from their joint Gaussian
  transition, so discount factors carry no discretization bias at any step size. This is
  what lets the martingale tests below pass at tight tolerances on an uneven grid.
- **Measure.** Risk factors drift under the USD risk-neutral measure, so every price is a
  martingale after discounting. Volatilities are historical. This mix is common for PFE
  and is stated in the use limits.
- **Classical MPoR.** The Basel 10-business-day floor for daily-margined OTC netting sets,
  with collateral lagged by one MPoR. Its simplifications are listed in section 5.
- **Time grid.** The suggested grid (weekly to 3 months, monthly after) overstated
  collateralized EPE by 53% in a diagnostic against a daily grid, because a monthly grid
  gives a full month of weight to a 2-week payment spike. The engine uses a weekly grid to
  maturity plus every cash-flow date. Against the daily grid its EPE differs by 0.3%
  (uncollateralized) and 0.2% (collateralized), and a collateralized lifetime CVA proxy by
  0.2%. Weekly to 1 year and monthly after fixes EPE but understates that CVA proxy by 7%.
- **Credit triangle** with a flat hazard is the simplest consistent link from a spread to
  default probabilities. It is adequate for a single spread quote and is the usual first
  approximation.

### 6.2 Implementation testing

291 tests, all passing (`make test`). They check properties, not only that the code runs.
CI runs lint and the full suite on Python 3.11 and 3.12 on every push, then reruns the
pipeline from the snapshot and compares the published exposure, CVA, product,
attribution, assumption-study, SFT, SA-CCR and stress tables (relative tolerance 1e-6),
and the polynomial and cash-flow rows of the ML accuracy table (LightGBM fits are
deterministic on one platform but not bit-identical across platforms).
The backtest and monitoring tables need the licensed SPY history and are regenerated only
where it is present; two backtest tests check them against it.

| Area | Key checks | Base-run result |
|---|---|---|
| Data (42 tests) | Each DQ fault type injected and caught; calendars; snapshot round trip | All pass |
| Curve (33) | Each input par bond reprices; df(0) = 1; discount factors decrease; zero/df round trip; DV01 matches a finite difference | Max repricing error 7.4e-12 bp (tolerance 0.1 bp) |
| Calibration (10) | Hull-White fit recovers exact parameters; vol and dividend estimators recover known values; committed parameters match a recalibration from the raw files | All pass (the recalibration test skips without the licensed files) |
| Models (30) | E[D(0,t) P(t,T)] = P(0,T); discounted FX and SPY are martingales; simulated correlation matches input; exact step moments compose to the unconditional moments; integral of phi matches quadrature | Hull-White max abs z 1.21 over 2,291 pairs; FX 2.15 and SPY 1.92 pooled over 200,000 paths |
| Products (36) | Par swap PV 0; MC vs analytic time-0 price within 3 SE; put-call parity on every path; forward at the forward rate has PV 0; zero-vol paths reproduce time-0 value; discounted value plus paid cash flows is a martingale | Max abs z 1.73; par swap rates equal the CMT yields |
| Exposure (13) | Netting never increases EE; perfect collateral gives zero exposure; par swap profile 0 at start, hump, 0 at maturity; SE falls as 1/sqrt(N); MPoR collateral on a deterministic path; Effective EE and EEPE on known profiles | All pass; EPE SE x sqrt(N) stable at about 694k (A) from 1,250 to 40,000 paths |
| CVA (9) | Zero without exposure; constant-EE closed forms; monotone in spread and LGD; CS01 matches the analytic derivative; pathwise mean equals the profile formula | All pass |
| Attribution (15) | Contributions add up on every path and for every metric; without a band each equals a finite-difference derivative; incremental CVA of a small trade equals its first-dollar CVA; first-dollar <= incremental <= standalone | All pass; three planted errors caught |
| Assumption study (7, plus 2 curve) | Hazard-held LGD scales CVA exactly; a curve shift moves PV by its DV01; re-struck trades are at market; MPoR raises collateralized CVA; paired standard errors; PCHIP reprices and removes the 20Y jump | All pass; a planted seed change caught |
| SA-CCR (16) | BCBS 279 example 1 (EAD 569) and the rate part of example 5 (add-on 123) reproduced; SD, MF, MPOR floors, option delta, bucket edges, aggregation formulas, multiplier, both RC formulas and the margined cap by hand; hedging set add-on never above the trades alone (200 random books) | All pass |
| Stress (12) | Scenario files parse to the published values; a renamed column, missing quarter, blank or out-of-range value, edited file and missing manifest entry are each refused; jump-off matches the Fed's historical files; curve shock interpolation; zero shock reproduces base exactly; parallel shock reprices; credit-only shock leaves exposure unchanged | All pass |
| Backtesting and monitoring (22) | Kupiec and Christoffersen against the binomial likelihood ratios and by hand; Basel 1996 traffic-light table reproduced; empirical VaR and ES exact on a known sample; revaluation equals the pathwise pricer on simulated states (1e-12) and `price_t0` at t = 0; point-in-time calibration ignores later data; historical VaR exceeded at the expected rate under i.i.d. moves; each injected monitoring fault turns only its own metric red | All pass (two real-data tests skip without the licensed files) |
| ML surrogates (12) | A cubic recovered exactly out of sample; x and the fixing reproduce a swap to 5e-8 of notional; discounted future cash flows unbiased for the value on every date (max abs z < 4) and at time 0 (within 3 SE); one LightGBM bin per date puts value steps on the right date (1 wrong date against 26 with default bins); LightGBM deterministic; exact predictions give zero error; break-even cost by hand | All pass |
| Securities financing (32) | Zero vol with 100%+ collateral gives zero exposure; zero vol with 98% gives the exact shortfall; coupon add-back removes coupon spikes; SPY vs cash EE matches a Black closed form; the note is a discounted martingale; EPE monotone in vol, MPoR, maturity, haircut and correlation; CRE22.46, 22.59 and 22.65 by hand | All pass; the zero-vol test found missing coupon interest (about $2,500 at 100% collateral), fixed |

**Single-seed martingale results.** On the base seed, discounted FX shows a max abs z of
2.58 over 679 dates. Across 20 further seeds the single-seed max ranged from 1.31 to 3.98.
z values on neighbouring dates share paths, so the max of 679 correlated z values is
expected to sit in this range. Pooled over all 20 seeds the max is 2.15. The test uses the
pooled check for that reason.

### 6.3 Outcomes analysis

**PFE backtest** (165 non-overlapping monthly windows, January 2013 to October 2026,
97.5% quantile, expected 4.1 exceedances per tail; full table in RESULTS.md):

| Portfolio | Above 97.5% | Kupiec p | Zone | Below 2.5% | Spread, realized / model |
|---|---|---|---|---|---|
| Netting set A | 4 | 0.950 | green | 3 | 0.90 |
| Netting set B | 10 | 0.013 | amber | 2 | 1.05 |
| Long swaps (A1, A2, B1) | 7 to 9 | 0.035 to 0.192 | green or amber | 5 to 9 | 1.13 to 1.16 |
| FX forwards (A4, B2) | 2 to 3 | 0.24 to 0.56 | green | 1 to 2 | 0.87 to 0.90 |
| SPY call (A5) | 4 | 0.950 | green | 4 | 0.88 |

- Netting set A passes in both tails. Netting set B fails Kupiec at 5% (p = 0.013) and is
  amber. The cause is the rates model in low-rate regimes (finding F14): long swaps
  exceed in both tails and their realized spread is 1.13 to 1.16 model standard
  deviations. B also holds a currency leg that the calibrated rates-FX correlation treats
  as an offset; in January 2015 both legs gained together (+4.81mm against a 97.5%
  quantile of 2.18mm).
- The B result depends on the start-date phase: five interleaved weekly subsamples
  without overlap give 4 to 6 exceedances of about 144 (expected 3.6), Kupiec p 0.24 to
  0.84.
- FX and equity are slightly conservative (spread below 1). Equity outcomes sit above the
  model median on average (PIT mean 0.585): the risk-neutral drift leaves out the equity
  risk premium (finding F15).
- Overlapping weekly windows make exceedances cluster (lag-1 autocorrelation up to 0.66;
  Christoffersen rejects independence everywhere), so only the non-overlapping monthly
  windows are used for the formal tests.

**VaR backtest** (whole book, 250 days to 2026-11-20): 1 exception against 2.5 expected,
Kupiec p 0.278, Christoffersen p 0.928, green zone. Mean VaR 99% 690k and ES 97.5% 695k,
against a daily P&L standard deviation of 241k. The exception (15 May 2026, loss 701k
against VaR 675k) is a day when rates rose 9 to 13 bp, EUR/USD fell 0.4% and SPY 1.2%,
all against the book.

### 6.4 Benchmarking

Done in v1:

- Every Monte Carlo time-0 price against its analytic price (max abs z 1.73).
- CVA against closed forms: constant DEE telescopes to LGD c (1 - S(T)) to 1e-14;
  constant EE with deterministic discounting matches the continuous formula to 1e-4.
- Weekly exposure grid against a daily grid (section 6.1).
- Monte Carlo convergence: EPE standard error falls as 1/sqrt(N) from 1,250 to 40,000
  paths. At 10,000 paths it is 0.75% of EPE for A and 0.70% for B.

- Assumption study (section 3.7): interpolation is immaterial for this book (at most
  0.12% of CVA); the MPoR (collateralized) and the valuation curve of booked trades
  (uncollateralized) matter most.
- SFTs against the Basel comprehensive approach (section 3.8): E* is 3.5x (S1), 4.4x (S2)
  and 3.7x (S3) the model's peak 99% PFE. The 20% supervisory equity haircut implies
  about 43% annual volatility at 99% over 10 days, against 15.9% calibrated. For the
  netted S1+S2, CRE22.65 lowers E* by 41% and the model lowers EPE by 76%.

- SA-CCR (section 3.9) against 1.4 x EEPE: 4.16x for A uncollateralized, 2.84x for A
  under its CSA, 2.44x for B. Trade by trade 1.71x to 2.62x. The supervisory factors equal
  the one-year EEPE of an at-the-money trade at stressed vols (SF = 0.266 sigma: FX 15%,
  equity index 75%, rates 188 bp normal) against 6.6%, 15.9% and 84 to 93 bp here. Within
  rates both approaches net about the same (81.6% and 82.7%); SA-CCR then adds the asset
  classes, which the simulation diversifies (41% lower than the class sum).

- Stress test (section 3.10): worst quarter 2026 Q4. Total CVA (A under its CSA plus B)
  goes from 84k to 1.63mm. B's CVA rises 22.5x (+2,149%): its receiver swap and EUR sale
  gain 16.5mm, its exposure rises 11.5x and its spread 4.8x. Peak PFE rises 31% (A
  uncollateralized), 113% (A collateralized) and 131% (B).

- ML surrogates (section 3.12) against full repricing on the same 10,000 paths: largest
  EE error 0.59% of peak (A uncollateralized), 1.08% (A under its CSA) and 0.00% (B) for
  the per-date polynomial; 0.11% to 0.25% for per-date LightGBM; 0.55% to 0.81% for one
  LightGBM model; 1.5% to 3.6% for the cash-flow regression. The Monte Carlo standard
  error of EE itself is 0.56% to 1.21% of peak. CVA errors are within 0.3% except the
  cash-flow regression under the CSA.

### 6.5 Findings and open items

| # | Finding | Status |
|---|---|---|
| F1 | Collateralized peak PFE for A (7.10mm) is a settlement spike: the 1Y FX forward pays inside the MPoR while collateral still reflects the pre-payment value. Collateral cuts EPE by 67% but peak PFE by only 16%. | Feature of the classical model; documented |
| F2 | A's exposure is low between about 1.2 and 2.5 years because the 5Y payer and 10Y receiver have nearly opposite DV01. One rate factor makes this offset exact in direction. | Limitation 2; documented |
| F3 | Hull-White overstates short-tenor vol (93 bp vs 33 bp at 3M) | Limitation 3; monitored |
| F4 | Forward spike at 19.5Y from the Treasury 20Y/30Y inversion and linear par interpolation | No effect on this book; PCHIP added and tested in the study |
| F5 | No outcomes analysis yet | Closed in v1.6: PFE and VaR backtests (section 6.3) |
| F6 | Under the CSA, per-trade attribution for the offsetting swaps A1 and A2 depends on the collateral split (A1 changes sign). The ranking does not. | Limitation 18; documented |
| F7 | Euler shares are not removal effects: A2 has 109% of A's uncollateralized CVA, but unwinding it cuts CVA by 21% | Expected (CVA is convex in trade size); documented |
| F8 | The curve regime moves CVA more than any modelling choice: on the 2021 curve (re-struck) A's uncollateralized CVA is +41% and B's -24%, from forward-curve drift and higher discount factors | Market state, not a choice; documented |
| F9 | SFT exposure grows faster than the square root of the MPoR when collateral exceeds the value lent (S1: 2.2x at 10 days, 4.1x at 20); at 100% collateral it follows the square root (1.40x, 1.95x) | Expected (out-of-the-money option on the MPoR move); documented |
| F10 | The 2% haircut on the 10Y note covers more than 97.5% of weekly moves (peak PFE 97.5% is 0), while 102% cash against SPY leaves 18% of paths short at close-out | Haircut levels, not model error; documented |
| F11 | SA-CCR has a cliff at the 5-year bucket edge: A1 ends 5.0027 years out and offsets the 10Y receiver in bucket 3. Two days shorter, A's EAD would be 21% higher (9.58mm against 7.91mm) | Feature of the standard; documented |
| F12 | 86 of the 680 simulation times duplicate another time to within 1e-10 years: t - MPoR lands on an earlier weekly date and rounding to 10 decimals leaves the two apart. The extra steps have zero length, so results are unaffected, but the grid has 594 distinct dates, not 680 | Open: dedupe with a tolerance at the next recalibration (it changes the random stream, so all numbers move by Monte Carlo noise) |
| F14 | One-factor Hull-White with a >= 0 cannot fit zero-rate vol that rises with maturity. In all 122 monthly backtest windows from January 2013 to February 2023 the fit sits at the bound (a = 1e-4) and the 10Y vol is 87% of historical (as low as 72%). Long swaps then exceed their 1-month PFE in both tails (realized spread 1.13 to 1.16 model standard deviations) and netting set B fails Kupiec at 5% (10 exceedances, p = 0.013), though not in the weekly subsamples (p 0.24 to 0.84). Since March 2023 the fit is within 3% at 2Y and 10Y | Open: monitored by the a-at-bound flag; remediation options (negative a, tenor-weighted fit, two-factor model) need a model change |
| F15 | SPY outcomes sit above the model median on average (PIT mean 0.585, standardized mean +0.19 over 165 months): the risk-neutral drift r - q leaves out the equity risk premium. Tail counts are on target (4 and 4) | Expected for a risk-neutral-drift PFE model; documented |
| F16 | Surrogates save no time on this book. The closed-form pricers cost 0.26 microseconds per value; the polynomial predicts 2.7x faster but loses end to end once it prices its own training paths (0.56x); LightGBM is slower even to predict (0.43x per date, 0.07x for one model). They pay off once the pricer is 1.3x to 47x slower, which lattice, PDE or nested Monte Carlo pricers are by orders of magnitude | Expected; documented |
| F13 | Under the stress, A is 16mm out of the money to the bank, yet its collateralized EEPE nearly doubles (650k to 1.27mm) and peak PFE reaches 15.1mm. The bank's coupon payments and the FX settlement fall inside the MPoR while A holds collateral the bank posted against them. Mean EE at the 1Y settlement rises from 1.9mm to 10.1mm | Feature of the classical model with unsegregated VM (F1 under stress); documented |

## 7. Ongoing monitoring plan

`src/ccr/monitoring/monitoring.py` produces the monitoring report
(`reports/tables/monitoring.csv`, and the table in RESULTS.md) with these metrics and the
thresholds in `config/base.yaml` (`monitoring`). Amber requires a review and a note in the
change log. Red stops use of the affected output until resolved.

| Metric | Frequency | Green | Amber | Red | Basis | 2026-11-23 |
|---|---|---|---|---|---|---|
| MC standard error, EPE and CVA, % of value | Each run | <= 2% | <= 5% | > 5% | 2% of CVA is about a 3 bp spread move | 0.75%, 1.03% |
| Curve repricing error, max over inputs | Each run | <= 0.01 bp | <= 0.1 bp | > 0.1 bp | Spec tolerance 0.1 bp | 7e-12 bp |
| Hull-White martingale test, max abs z | Each run | <= 3 | <= 4 | > 4 | About 2,300 correlated pairs | 1.21 |
| FX and SPY martingale test, pooled max abs z | Each run | <= 3.5 | <= 4.5 | > 4.5 | Single seeds range 1.31 to 3.98 | 2.15 |
| Hull-White vol fit RMSE, 2Y to 10Y | Each calibration | <= 5 bp | <= 10 bp | > 10 bp | Fit quality where the book has its risk | 1.6 bp |
| Hull-White mean reversion at a bound | Each calibration | no | yes | n/a | Finding F14 | no (a = 0.023) |
| PFE backtest exceedances per netting set, monthly, 97.5% | Quarterly | binomial cdf < 95% | < 99.99% | >= 99.99% | Basel 1996 traffic light; 165 windows: green 0 to 7, red from 13 | A 4, **B 10 (amber)** |
| VaR backtest exceptions, 250 days, 99% | Quarterly | 0 to 4 | 5 to 9 | 10+ | Basel 1996 | 1 |
| Realized 3-month vol / calibrated vol (rates 2Y-10Y, EUR/USD, SPY) | Monthly | 0.75 to 1.33 | 0.5 to 2 | outside | Regime change; a 63-day vol has about 9% sampling error | 1.09, 0.79, 1.24 |
| Largest change of a correlation, last 252 days against the calibration | Monthly | <= 0.2 | <= 0.4 | > 0.4 | Rates/FX sign drives FX forward exposure | 0.17 (rates-equity) |
| Data quality: errors on valuation inputs | Each run | 0 | n/a | >= 1 | An error drops the value | 0 |
| Data quality: warnings on valuation inputs, last 20 business days | Each run | 0 to 2 | 3 to 5 | > 5 | Base run 1 (6M bill, 2026-11-10) | 1 |
| Stale feeds at snapshot time | Each run | 0 | 1 | > 1 | Publication lag limits in config | 0 |
| Run time of the Phase 1 stages (load to CVA) | Each run | <= 120 s | <= 300 s | > 300 s | Target about 2 minutes | about 30 s |
| CI reproduce step | Each push | Pass | n/a | Fail | Tables must match the snapshot run | Pass |

Status on 2026-11-23: 17 green, 1 amber (netting set B's PFE backtest, finding F14).
Recalibration is annual or when a red or repeated amber appears on a drift metric. Each
recalibration writes a new market parameters file with its own provenance hashes, and the
change is logged in section 8.

## 8. Model change log

| Version | Date | Change | Commit |
|---|---|---|---|
| 0.1 | 2026-12-06 | Data layer, snapshot and data-quality checks; licensed data kept out of git | `52d067c`, `42db208` |
| 0.2 | 2026-12-06 | Treasury curve bootstrap, DV01, key-rate DV01; 20Y forward artifact documented | `9eda854`, `aecdfb8` |
| 0.3 | 2026-12-06 | Hull-White 1F with exact integral, FX and equity GBM, historical calibration, market parameters file | `cb0ca98` |
| 0.4 | 2026-12-06 | Swaps, FX forwards, SPY options; two-netting-set portfolio | `420d040` |
| 0.5 | 2026-12-06 | Exposure engine, classical MPoR collateral, Basel metrics; weekly grid to maturity in place of the suggested weekly/monthly grid (section 6.1) | `248a738` |
| 1.0 | 2026-12-06 | Unilateral CVA, CS01, curve shifts; RESULTS.md, README and this document; CI reproduce step | `7ede2c8` |
| 1.1 | 2026-12-06 | Euler attribution of EPE, EEPE and CVA to trades; incremental CVA of proposed trades | `c4216af` |
| 1.2 | 2026-12-06 | Assumption study (interpolation, curve level, curve date, MPoR, LGD); PCHIP par interpolation option in the bootstrap | `0ac9ad5` |
| 1.3 | 2026-12-06 | Securities financing netting sets (repo, securities lending) with the Basel comprehensive-approach benchmark and sensitivity sweeps | `a021297` |
| 1.4 | 2026-12-06 | SA-CCR EAD (CRE52) for the derivatives netting sets, compared with 1.4 x EEPE by netting set, trade and asset class | `4e131f4` |
| 1.5 | 2026-12-06 | Stress test with the Fed 2026 severely adverse scenario: data loader with hash checks, mapping to risk factors, every quarter as an instantaneous shock, factor split | `c06a8e3` |
| 1.6 | 2026-12-06 | PFE backtest with point-in-time recalibration (monthly and overlapping weekly windows), historical VaR and ES backtest, monitoring report with thresholds; calibration refactored into a shared `estimate` (committed parameters unchanged) | `1936593` |
| 1.7 | 2026-12-06 | ML surrogate prototype: polynomial and LightGBM surrogates and the Longstaff-Schwartz cash-flow regression in the exposure engine, against full repricing; LightGBM added as a dependency | this release |

Phase 2 is complete. Possible Phase 3 work: wrong-way risk, bilateral CVA (DVA), a
dashboard.
