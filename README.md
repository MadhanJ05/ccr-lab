# ccr-lab: counterparty credit risk engine

A Python engine for the core work of a bank counterparty credit risk team. It builds a
Treasury zero curve from market data, simulates USD rates (Hull-White), EUR/USD and SPY
jointly, and prices a portfolio of swaps, FX forwards and equity options on every path.
From those paths it computes EE, PFE, EPE and EEPE per netting set, with netting and a
variation margin CSA, and unilateral CVA from market credit spreads. It also measures
repo and securities lending exposure against haircuts and the Basel comprehensive
approach, benchmarks its EEPE against the Basel standardised EAD (SA-CCR), stresses the
book under the Fed's supervisory severely adverse scenario, backtests its PFE and VaR
against 14 years of market history, reports monitoring metrics against thresholds, and
tests machine-learning surrogates for the pricers against full repricing. Market data is
real
(FRED, Yahoo Finance) and frozen in a snapshot, trades are synthetic, and `make all`
regenerates every number and figure below.

**Status:** Phase 1 (core engine) and Phase 2 (attribution, assumption study,
securities financing, SA-CCR, stress test, backtesting and monitoring, ML surrogates)
complete.

![Exposure profiles](reports/figures/exposure_profiles.png)

## Results

<!-- results:start -->
Valuation date 2026-11-23, 10,000 paths. Full list: [RESULTS.md](RESULTS.md).

| | A uncollateralized | A collateralized (VM CSA) | B (no CSA) |
|---|---|---|---|
| EPE (USD) | 920,785 | 301,737 | 1,330,370 |
| EEPE (USD) | 1,359,467 | 650,259 | 1,441,893 |
| Peak PFE 97.5% (USD, at) | 8,478,929 (5.48Y) | 7,099,913 (1.04Y) | 10,473,581 (1.96Y) |
| Reduction from collateral: EPE / EEPE / peak PFE |  | 67.2% / 52.2% / 16.3% |  |
| Reduction from collateral: CVA |  | 77.3% |  |
| Netting benefit (EPE) | 71.9% |  | 23.5% |
| Credit spread proxy | 120 bp (BBB) |  | 80 bp (A) |
| CVA (USD, SE) | 66,931 (686) | 15,199 (32) | 68,897 (511) |
| CVA (bp of gross notional) | 2.27 | 0.52 | 6.26 |
| CS01 (USD per bp of spread) | 501 | 116 | 827 |
| CVA change, curve -25 bp / +25 bp | +7,949 / -5,735 | +867 / -806 | +21,010 / -16,662 |

Credit spreads used for CVA:

- Counterparty A (BBB): 1.20%, ICE BofA BBB US Corporate Index Option-Adjusted Spread (BAMLC0A4CBBB), via FRED, 2026-11-23
- Counterparty B (A): 0.80%, ICE BofA Single-A US Corporate Index Option-Adjusted Spread (BAMLC0A3CA), via FRED, 2026-11-23
<!-- results:end -->

What stands out:

- Collateral cuts netting set A's EPE by about two thirds but its peak PFE much less. The
  collateralized peak is a payment spike: the 1Y FX forward settles inside the margin
  period of risk, while collateral still reflects the value before it.
- Netting set B's CVA is as large as A's uncollateralized CVA, despite the lower spread
  and a third of the notional: nothing offsets its 7Y receiver swap.
- Both books end up net receivers of fixed, so CVA rises when rates fall.
- Euler attribution: netting set A's 10Y receiver carries 109% of its CVA and the 5Y payer
  -28%, because the payer hedges the receiver for half its life. Unwinding the receiver
  would still cut CVA by only 21%: an Euler share is a derivative, not a removal effect.
  A 5Y payer added to B cuts B's CVA by 25%.

![Exposure attribution](reports/figures/attribution.png)

- Assumption study: for the collateralized netting set the MPoR matters most (20 days adds
  37% to CVA). For the uncollateralized ones it is the curve the booked trades are valued
  on (25 bp lower adds 30% to B's CVA, through mark-to-market; re-struck at market, under
  2%). Curve interpolation moves CVA by at most 0.12%, and LGD by 2% to 5% when the hazard
  comes from the spread.

![Assumption study](reports/figures/assumptions.png)

- Securities financing: what matters is the margin buffer against the move over the
  5-day close-out. A 2% haircut on a 10Y note is 2.2 weekly standard deviations, so EPE
  is $3.8k on $100mm. 102% cash against SPY is 0.9, so EPE is $222k. Exposure grows
  faster than the square root of the MPoR once there is a buffer. Basel's comprehensive
  approach gives 3.5x to 4.4x the model's 99% PFE: its 20% equity haircut implies about
  43% volatility.

![Securities financing](reports/figures/sft.png)

- SA-CCR: the standardised EAD is 4.2x the internal-model form 1.4 x EEPE for netting set
  A without collateral, 2.8x under its CSA and 2.4x for B. Trade by trade it is 1.7x to
  2.6x: each supervisory factor is the one-year EEPE of a trade at a stressed vol (FX 15%,
  equity index 75%), against 6.6% and 15.9% calibrated. The netting set gap is wider
  because SA-CCR adds asset classes that the simulation diversifies. Two days on one swap
  maturity, across the 5-year bucket edge, would move A's EAD by 21%.

![SA-CCR benchmark](reports/figures/saccr.png)

- Stress test: the Fed's 2026 severely adverse scenario, each quarter applied as an
  instantaneous shock, is worst in 2026 Q4. Total CVA goes from $84k to $1.63mm. Nearly
  all of it is B: rates and the euro fall, so its receiver swap and EUR sale become a
  $16.5mm claim on a counterparty whose spread goes from 80 to 387 bp. A loses $17mm and has
  no first-year exposure left, yet under its CSA its EEPE nearly doubles: the bank now
  makes the payments, and each one inside the margin period of risk leaves A holding
  collateral the bank posted.

![Stress test](reports/figures/stress.png)

- Backtesting: on 165 month-end dates since 2013 the model is recalibrated with data up to
  that date and its 1-month value distribution is compared with what the market did.
  Netting set A has 4 exceedances of its 97.5% PFE against 4.1 expected (green). B has 10
  (Kupiec p = 0.013, amber). From 2013 to early 2023 short rates sat near zero, the
  one-factor fit put the mean reversion at its bound, and long rates got 13% too little
  vol, which the long swaps show in both tails. Overlapping weekly windows show why the
  formal tests use non-overlapping ones. The book's 1-day 99% VaR has 1 exception in 250
  days (green). The monitoring report is 17 green, 1 amber.

![Backtests](reports/figures/backtest.png)

- ML surrogates: a cubic polynomial per date, fitted to 5,000 training paths, reproduces
  EE within 0.59% of peak for A, 1.08% under its CSA and 0.00% for B, the same size as
  the Monte Carlo error of EE itself (0.56% to 1.21%). Its misses sit in the SPY option's last three months, where
  the payoff kink is not a cubic; LightGBM per date handles that (0.11% to 0.25%). The
  Longstaff-Schwartz regression on cash flows needs no pricer but 20,000 paths for 1.5%
  to 1.8%. None of them saves time here: the closed-form pricers cost 0.26 microseconds a
  value, and the surrogates only pay off once a pricer is 1.3 to 47 times slower.

![ML surrogates](reports/figures/ml_surrogate.png)

## Methodology

| Step | Method | Notes |
|---|---|---|
| Data | 16 FRED series and SPY, DuckDB `raw_*`/`clean_*` tables, data-quality checks (missing days, stale values, MAD outliers, ranges, stale feeds, curve inversions) | [data](docs/notes/data.md) |
| Curve | Treasury CMT bootstrap: bills from bond-equivalent yields, 2Y to 30Y as semiannual par bonds, log-linear discount factors; DV01 and key-rate DV01 | [curves](docs/notes/curves.md) |
| Risk factors | Hull-White 1F fitted to the curve, simulated exactly with its integral; EUR/USD and SPY as GBM under the USD risk-neutral measure; historical calibration of vols and correlations; antithetic paths | [models](docs/notes/models.md) |
| Products | Swaps with per-path fixings, FX forwards, SPY options (Black-Scholes with the model's forward variance), each with a pathwise and an analytic price | [products](docs/notes/products.md) |
| Exposure | Netting, classical MPoR collateral model (10 business days, H + MTA), weekly grid with every payment date, Basel EE/PFE/EPE/EEPE | [exposure](docs/notes/exposure.md) |
| CVA | LGD x sum of discounted EE x default probability, flat hazard from ICE BofA OAS (credit triangle), CS01, curve shifts | [cva](docs/notes/cva.md) |
| Attribution | Euler allocation of EE, EPE, EEPE and CVA to trades (collateral split pro rata under the CSA), incremental and first-dollar CVA of proposed trades | [attribution](docs/notes/attribution.md) |
| Assumptions | PV, EEPE, peak PFE and CVA under other curve interpolations, curve levels and dates, MPoRs and LGDs, one change at a time on common random numbers | [assumptions](docs/notes/assumptions.md) |
| Securities financing | Repo and securities lending with daily remargining and a 5-day MPoR, Treasury collateral repriced on the paths, Basel comprehensive approach (CRE22) benchmark, haircut, volatility, correlation and MPoR sweeps | [sft](docs/notes/sft.md) |
| Stress test | Fed 2026 supervisory severely adverse scenario: Treasury yields to the curve, BBB spread to hazard rates, equity index to SPY, USD per euro to EUR/USD; every quarter as an instantaneous shock on common random numbers; factor split | [stress](docs/notes/stress.md) |
| Backtesting | PFE backtest with point-in-time recalibration on every start date, the book struck at market and revalued on the actual market a month later; Kupiec, Christoffersen, Basel traffic light; overlapping-window analysis; historical VaR and ES with full revaluation | [backtest](docs/notes/backtest.md) |
| Monitoring | 18 metrics (Monte Carlo error, model checks, backtest zones, vol and correlation drift, data quality, run time), each green, amber or red against thresholds in config | [backtest](docs/notes/backtest.md#monitoring) |
| ML surrogates | Netting-set value learned from the state at each date (Hull-White x, current fixing, log EUR/USD, log SPY): polynomial and LightGBM per date, one LightGBM model across dates, and the Longstaff-Schwartz regression on discounted cash flows; run through the exposure engine and compared with full repricing on the same paths | [ml](docs/notes/ml.md) |
| SA-CCR | Basel CRE52 EAD (RC, multiplier, rate buckets, FX and equity add-ons, margined maturity factor and cap) against 1.4 x EEPE by netting set, trade and asset class; BCBS 279 worked examples reproduced | [saccr](docs/notes/saccr.md) |

Model documentation in the structure of SR 11-7 (purpose, methodology, data,
assumptions, validation, monitoring): [MODEL_DOC.md](MODEL_DOC.md).

## Validation

<!-- validation:start -->
- 291 tests: 291 passed, 0 skipped, 0 failed (one more test, a live data download, runs only with `pytest -m network`).
- Curve: the 11 Treasury inputs reprice to within 7.4e-12 bp.
- Hull-White martingale test: E[D(0,t) P(t,T)] = P(0,T) within 1.21 standard errors over 2,291 (t, T) pairs.
- Discounted FX and SPY are martingales: max |z| 2.58 and 2.14 over 679 dates; 2.15 and 1.92 pooled over 20 more seeds (200,000 paths).
- Products: Monte Carlo time-0 value within 1.73 standard errors of the analytic value for every trade; par swap rates equal the CMT yields; put-call parity on every path; zero-volatility paths reproduce the time-0 value exactly.
- Exposure: netting never increases EE; perfect collateral (H = MTA = MPoR = 0) gives zero exposure; EPE standard error falls as 1/sqrt(N).
- CVA: zero without exposure, matches the constant-EE closed form, CS01 matches the analytic derivative.
- Attribution: trade contributions add up to EE, EPE, EEPE and CVA on every path; without an H + MTA band each contribution equals the derivative in the trade's size; the incremental CVA of a small trade equals its first-dollar CVA.
- Assumption study: each row changes one input; LGD with the hazard held scales CVA exactly; a curve shift moves PV by its DV01; re-struck trades are at market; rows on the base paths have paired standard errors.
- Securities financing: zero volatility with full collateral gives zero exposure (to 1e-12 of notional, coupons inside the MPoR included); SPY lent against cash matches a Black closed form; EPE rises with volatility, MPoR and collateral maturity and falls with collateral level and lent-collateral correlation; Basel E* checked by hand against CRE22.46 and CRE22.65.
- SA-CCR: reproduces the EAD of Basel worked example 1 (BCBS 279) and the interest rate add-on of example 5; each component (supervisory duration, maturity factors, option delta, bucket and hedging set aggregation, multiplier, margined replacement cost, the cap at the unmargined EAD) is checked by hand.
- Stress: the scenario files parse to the published values and each fault type is caught; a quarter equal to the jump-off reproduces the base run exactly; a credit-only shock leaves exposure unchanged and raises CVA; a parallel curve shock moves every par yield by the shock and still reprices.
- Backtests: Kupiec and Christoffersen statistics match the binomial likelihood ratios; the traffic light reproduces the Basel 1996 table; revaluation on a realized market equals the pathwise pricer on simulated states to 1e-12; point-in-time calibration ignores later data and reproduces the base calibration on the valuation date; with i.i.d. moves the historical VaR is exceeded at the expected rate.
- Monitoring: every metric is green on clean inputs, and each injected fault (Monte Carlo error, a red backtest, a vol or correlation shift, data errors, a stale feed) turns its own metric red and no other.
- ML surrogates: a cubic is recovered exactly out of sample; x and the current fixing reproduce a swap's value to 5e-8 of notional; discounted future cash flows are unbiased labels of the value on every date; one LightGBM bin per date puts value steps on the right date; LightGBM fits are deterministic; exact predictions give zero error.
<!-- validation:end -->

Every module's tests prove a property (repricing, martingales, closed forms, limiting
cases, convergence), not only that the code runs. CI runs lint and the tests on Python
3.11 and 3.12, then reruns the whole pipeline from the snapshot and checks it reproduces
the published tables.

## How to run

```bash
make install   # .venv with pinned dependencies (Python 3.11+; on macOS LightGBM also needs `brew install libomp`)
make test      # all tests
make all       # lint, tests, every stage from the snapshot, RESULTS.md and this README's tables
```

`make all` needs no internet and no licensed data: it runs from the committed snapshot and
the committed market parameters file. `make data` downloads the licensed series (below),
after which `make calibrate` regenerates the parameters file byte for byte. The backtests
and the monitoring report read daily SPY prices, so `make all` runs them only when the
licensed files are present and otherwise keeps their committed tables. The full run takes
about three and a half minutes on a laptop, the Phase 1 stages about 30 seconds.

## Limitations

- **Single curve.** Treasury curve for discounting and projection. Real USD swaps are
  SOFR-based and OIS-discounted; free SOFR swap quotes are not available.
- **One rate factor.** Rate moves are perfectly correlated along the curve, so payer and
  receiver swaps offset perfectly in direction. That overstates netting between swaps.
  With the mean reversion bounded at zero the model also cannot fit vol that rises with
  maturity, as it did from 2013 to early 2023; the PFE backtest finds the long swaps'
  realized 1-month moves 13% to 16% wider than the model's.
- **Historical calibration.** Vols and correlations are real-world (standard for PFE). A
  market CVA would use swaption and option implied vols.
- **Credit spreads.** ICE BofA rating-index OAS stands in for the counterparties' CDS
  curves, flat in maturity.
- **Collateral.** Classical MPoR model, cash VM only, no initial margin. Payment spikes
  drive the collateralized peak PFE.
- **Securities financing.** One-year horizon with constant terms, repo rate equal to the
  Treasury short rate, no liquidation cost at close-out, no SFT CVA.
- **SA-CCR comparison.** 1.4 x EEPE uses the current calibration only: no stressed EPE
  and no CVA deduction, so it is not a full internal-model EAD.
- **Stress test.** Instantaneous shocks to market levels only: vols and correlations stay
  at their calibrated values, and trades do not age along the scenario.
- **Backtests.** A hypothetical portfolio (the book re-struck each month), a 1-month
  horizon only, no backtest of the collateral model, and no vol re-marking. 250 days of
  VaR backtest has little power.
- **ML surrogates.** A prototype trained on the base run's own model; LightGBM settings
  chosen by hand; timings from one run on one machine. No reported number outside its
  own section uses a surrogate.
- **CVA.** Unilateral, no wrong-way risk, fixed LGD.
- **Portfolio.** Synthetic, all trades new and at market on the valuation date, no
  business-day adjustment.

## Data licensing

The snapshot in `data/snapshot/2026-12-06/` commits only public data: Treasury yields and
USD/EUR (Federal Reserve), SOFR (New York Fed) and the Fed's 2026 severely adverse scenario
paths. Three sources are kept out of git:

- **ICE BofA credit spreads** (via FRED). ICE licenses them for internal use only and
  prohibits redistribution.
- **SPY prices** (Yahoo Finance via yfinance). Yahoo's terms do not allow redistribution.
- **The Fed's historical scenario files.** They carry ICE BofA yield and Dow Jones index
  history. Only their last quarter (the scenario's jump-off) is committed, in
  [config/fed_jumpoff_2026.yaml](config/fed_jumpoff_2026.yaml).

`make data` downloads them into a new local snapshot. The manifest stores their SHA-256
hashes, so a local copy can be checked against the one used for the published results.
Only derived values (the two spreads on the valuation date, SPY spot, vols, correlations)
are committed, in [config/market_params_2026-11-23.yaml](config/market_params_2026-11-23.yaml).
No spread or price history is in git. Without the licensed files every stage except the
backtests and the monitoring report still runs, and the five tests that recompute values
from the licensed files are skipped.

The MIT license in `LICENSE` covers the code. The data belongs to its sources and is used
under their own terms.

## Repository layout

```
config/        run configuration, portfolio, CSA terms, market parameters file
data/snapshot/ frozen market data with a hashed manifest
sql/           report queries run against DuckDB
src/ccr/       data/ curves/ models/ products/ exposure/ collateral/ (CSA, SFTs) cva/ attribution/
               saccr/ (CRE52 and the product mapping) stress/ (Fed scenario mapping and runs)
               backtest/ (PFE and VaR backtests) monitoring/ (monitoring report)
               ml/ (surrogate pricers and the cash-flow regression)
               pipeline.py (stages), assumptions.py (study), report.py (RESULTS.md),
               plots.py, cli.py
tests/         pytest suite
reports/       generated figures and tables
docs/notes/    plain-English notes per module, with worked examples
```
