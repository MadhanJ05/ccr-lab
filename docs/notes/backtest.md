# Backtesting and monitoring

Code:
- `src/ccr/backtest/history.py`: daily curves, zero rates and spots; point-in-time calibration.
- `src/ccr/backtest/revalue.py`: values trades on a realized or historical market.
- `src/ccr/backtest/pfe.py`: the PFE backtest.
- `src/ccr/backtest/var.py`: historical VaR and ES.
- `src/ccr/backtest/stats.py`: Kupiec, Christoffersen, traffic light, empirical VaR and ES.
- `src/ccr/monitoring/monitoring.py`: the monitoring report.

The calibration is shared with the base run through `estimate` in
`src/ccr/models/calibration.py`. The stages are `stage_backtest` and `stage_monitoring` in
`src/ccr/pipeline.py`. Config: the `backtest` and `monitoring` blocks of `config/base.yaml`.

Outputs in `reports/tables/`:
- `backtest_pfe_windows.csv`: monthly windows. The weekly ones are in DuckDB table
  `backtest_pfe_windows`.
- `backtest_pfe_summary.csv`, `backtest_pfe_overlap.csv`, `backtest_var_days.csv` and
  `backtest_var_summary.csv`.
- `monitoring.csv`.

The figure is `reports/figures/backtest.png`.

Both stages read daily SPY prices, which are licensed and not in git. So they run only
where `make data` has downloaded them. Their tables are committed, and CI does not
regenerate them.

## What it computes

Three things.

1. **PFE backtest.** Does the model's 1-month value distribution contain what actually
   happened, as often as it should? This covers each netting set and each trade, on 165
   monthly start dates from January 2013 to September 2026.
2. **VaR backtest.** The 1-day 99% VaR and 97.5% ES of the whole book, by historical
   simulation with full revaluation, checked against 250 days of realized P&L.
3. **Monitoring report.** Eighteen metrics as of the valuation date. Each is green, amber
   or red against thresholds in config: Monte Carlo error, model checks, backtest counts,
   parameter drift, data quality and run time.

## PFE backtest: method

For each start date d (the last backtest date of each month):

1. **Recalibrate point in time.** Every model parameter (Hull-White a and sigma, EUR/USD
   and SPY vols, dividend yield, correlations) uses the 3 years of data up to d and
   nothing later. The code is the same `estimate` function as the base calibration. On
   the valuation date it reproduces the committed parameters exactly (tested).
2. **Strike the portfolio at market on d.** Take the composition of
   `config/portfolio.yaml`: swaps at par, FX forwards at the forward rate, the SPY option
   at the money. This is a hypothetical portfolio, as in the Basel Committee's "Sound
   practices for backtesting counterparty credit risk models" (2010). The composition
   stays fixed; only the strikes reset.
3. **Simulate to the horizon end e.** e is the last date on or before d plus one month.
   Use 10,000 antithetic paths, one exact step, and price every trade with the engine's
   pathwise pricers. This gives the model's distribution of V(e).
4. **Revalue on the actual market of e.** Use the bootstrapped curve, EUR/USD and SPY of
   e. The pricing parameters (vols, EUR rate, dividend yield) stay those of d, so the
   backtest tests the risk factor dynamics, not a re-marking of volatility.
   `revalue.value` uses the same formulas as the pathwise pricers. On simulated states it
   matches them to 1e-12 (tested). Swaps keep the fixing set on d. No other reset falls
   inside one month.

Then:

- **Exceedance:** the realized V(e) is above the model's 97.5% quantile. That quantile is
  the 97.5% PFE whenever it is positive, which it always is here. The 2.5% lower tail is
  counted the same way.
- **PIT:** u = share of simulated values at or below the realized one. It is uniform if
  the model is right.
- **Standardized outcome:** z = (realized - model mean) / model standard deviation. It
  should have mean 0 and standard deviation 1. It uses every window, not just the tails,
  so its standard deviation is the most sensitive check of the model's spread.

Single trades test one factor model at a time. A payer swap tests the upper tail of
rates, the receiver swap the lower tail, A4 and B2 test EUR/USD, A5 tests SPY. The
netting sets test the joint model, correlations included.

## Test statistics

**Kupiec (1995) proportion of failures.** This applies to x exceedances in n trials at
expected rate p:

    LR = -2 [ (n - x) ln(1 - p) + x ln p ] + 2 [ (n - x) ln(1 - x/n) + x ln(x/n) ]

LR is chi-squared with one degree of freedom when the true rate is p and the trials are
independent.

**Christoffersen (1998) independence.** Count the transitions n_ij from state i to
state j (1 = exceedance). Then compare a Markov chain (pi01 = n01 / (n00 + n01),
pi11 = n11 / (n10 + n11)) against one constant rate. It is also chi-squared with one
degree of freedom. It detects clustering, not the count.

**Traffic light (Basel Committee, 1996).** Let F be the binomial(n, p) distribution
function.
- Green: F(x) < 95%.
- Red: F(x) >= 99.99%.
- Amber: otherwise.

For n = 250 and p = 1% this gives the published zones: green 0 to 4, amber 5 to 9, red
10 or more. The test reproduces the published cumulative probabilities to 0.01%. The same
rule sets the zones for other n and p. For 165 windows at 2.5% the zones are green 0 to
7, amber 8 to 12, red 13 or more.

The zone and Kupiec answer different questions:
- The zone is one-sided. It asks whether there are too many exceedances.
- Kupiec is two-sided. Too few exceedances also rejects (a model that is too
  conservative).

## Worked example: netting set B, January 2015

The start date is 31 December 2014 and the end date 30 January 2015 (horizon 30 days,
0.0822 years). Netting set B is a 7Y receiver swap ($80mm) plus a 2Y forward that sells
EUR ($30mm). Both are struck at market, so V(d) = 0.

Point-in-time parameters:
- Hull-White a = 1e-4 (at its lower bound) and sigma = 57 bp.
- EUR/USD vol 7.6%.
- Rates-FX correlation -0.085. When US rates fall, USD per EUR tends to rise. The
  receiver swap gains and the sell-EUR forward loses, so the model treats the two legs as
  partly offsetting.

The model's 1-month distribution of V_B has a mean of about 0, a 2.5% quantile of -2.17mm
and a 97.5% quantile of +2.18mm.

What happened: the 7Y CMT yield fell 48 bp (1.97% to 1.49%) and the 10Y fell 49 bp. EUR/USD
fell 6.7% (1.2101 to 1.1290) as markets priced in the ECB's quantitative easing. Both legs
gained at once:

| | Model 97.5% quantile | Realized | PIT |
|---|---|---|---|
| B1, 7Y receiver | 1.65mm | 2.74mm | 0.9995 |
| B2, sell EUR 2Y | 1.27mm | 2.07mm | 0.9992 |
| Netting set B | 2.18mm | **4.81mm** | 1.0000 |

Each leg alone exceeded its own 97.5% quantile. Together they moved in the direction the
negative correlation makes unlikely, so none of the 10,000 paths came close. That is one
of B's 10 upper exceedances.

**Kupiec for B.** n = 165, x = 10, p = 0.025:

    (n - x) ln(1 - p) + x ln p          = 155 ln 0.975 + 10 ln 0.025        = -40.813
    (n - x) ln(1 - x/n) + x ln(x/n)     = 155 ln(155/165) + 10 ln(10/165)   = -37.724
    LR = -2 (-40.813 + 37.724) = 6.18,   p-value = P(chi2_1 > 6.18) = 0.013

The binomial distribution function at 10 is F(10) = 99.69%: amber. It would take 13
exceedances to reach red.

## Results (165 monthly windows, 2013-01 to 2026-09, expected 4.1 per tail)

| Portfolio | Above 97.5% | Kupiec p | Zone | Below 2.5% | Kupiec p | Spread, realized / model |
|---|---|---|---|---|---|---|
| A (netting set) | 4 | 0.950 | green | 3 | 0.556 | 0.90 |
| B (netting set) | 10 | 0.013 | amber | 2 | 0.240 | 1.05 |
| A1 5Y payer | 7 | 0.192 | green | 9 | 0.035 | 1.16 |
| A2 10Y receiver | 8 | 0.086 | amber | 5 | 0.673 | 1.13 |
| A3 2Y payer | 7 | 0.192 | green | 6 | 0.381 | 1.02 |
| A4 FX forward, buy EUR | 3 | 0.556 | green | 2 | 0.240 | 0.90 |
| A5 SPY call | 4 | 0.950 | green | 4 | 0.950 | 0.88 |
| B1 7Y receiver | 9 | 0.035 | amber | 6 | 0.381 | 1.16 |
| B2 FX forward, sell EUR | 2 | 0.240 | green | 1 | 0.062 | 0.87 |

## What drives the results

**Rates: the mean-reversion bound in the zero-rate era.**

The rates model is too narrow for long swaps: their realized spread is 1.13 to 1.16
model standard deviations. Their exceedances cluster in two episodes:
- falling rates in 2014-2016 and 2019-2020 (receivers above the band, the payer below);
- rising rates in 2022 (the reverse).

The cause is the calibration. From January 2013 to February 2023, every one of the 122
start dates has the fitted mean reversion at its lower bound, a = 1e-4. With the policy
rate held near zero, short yields barely moved. In the 2014 window the 2Y zero-rate vol
was 30 bp against 86 bp for the 10Y. A one-factor model with a >= 0 always has zero-rate
vol falling with maturity: sigma B(tau) / tau. It cannot produce vol rising with
maturity. The fit settles on a flat vol in between:
- the 10Y vol is 87% of the historical vol on average in those windows (as low as 72%);
- the 2Y vol is 141% (as high as 210%).

From March 2023 the historical term structure falls with maturity again. The fit is then
within 3% of the historical vol at both ends.

This also explains the shorter swap. A3 (2Y payer) sits on the overestimated part of the
curve, and its spread is 1.02.

**Netting set B fails Kupiec at the 5% level (10 against 4.1, p = 0.013).** It holds the
longest swap and a currency leg that the model treats as an offset. Five of its 10
exceedances fall in 2019-2020, when US rates fell sharply. The January 2015 example adds
a joint move against the calibrated correlation.

The evidence is weaker than the single p-value suggests:
- the weekly start dates give 25 exceedances in 721 windows (rate 3.5%);
- the five non-overlapping weekly subsamples give 4 to 6 each, with Kupiec p-values from
  0.24 to 0.84.

The month-end sample is at the unlucky end of the range. Record it as a finding (F14 in
MODEL_DOC.md), not as a rejection of the engine.

**Netting set A passes** (4 above, 3 below). Its payer and receiver swaps offset most of
its rate risk. Its spread ratio of 0.90 shows the model slightly too wide for the
diversified book.

**FX and equity are slightly conservative.**
- **FX:** the spread is 0.87 to 0.90 and the exceedances are below the expected count in
  both tails.
- **Equity:** the spread is 0.88. Realized values sit above the model median on average
  (PIT mean 0.585, z mean +0.19). SPY rose faster than the risk-neutral drift r - q. The
  equity risk premium is not in a risk-neutral drift, and PFE models that keep the
  risk-neutral drift accept this bias.

## Overlapping windows

Weekly start dates with the same 1-month horizon give 721 windows instead of 165. But a
window shares about three quarters of its market move with the next one, so the outcomes
are not independent:

- The lag-1 autocorrelation of the exceedance indicator is 0.18 to 0.66. Christoffersen
  rejects independence for every portfolio (p from 0.002 down to 1e-22). This is
  mechanical, not a model failure.
- The naive Kupiec test treats 721 overlapping windows as 721 independent ones. With
  positive autocorrelation the true variance of the count is larger than the binomial
  variance, so the naive test overstates the information and rejects too often.
- The valid alternative is interleaved subsamples. Windows j, j + 5, j + 10, ... do not
  overlap, because five weeks always cover a month. Each subsample of about 144 windows
  is a proper test. Their spread shows the sampling noise of one sample this size.
  Netting set A goes from 0 to 6 exceedances (Kupiec p 0.007 to 0.834) depending only on
  the weekday phase.

Practical rule: report non-overlapping windows for the formal test. Use overlapping
windows only with a correction (subsamples, or a variance adjusted for the overlap, such
as Newey-West on the indicator). For long horizons, such as 1-year PFE, non-overlapping
windows leave only a handful of observations. That is why banks backtest long horizons
across many portfolios and risk factors together, not one netting set at a time.

## VaR and ES backtest

The portfolio is every trade of the book (both netting sets), struck at market on each
test day t. The test runs on 250 days, from 20 November 2025 to 20 November 2026.

Scenarios are the 500 daily changes ending on t, between consecutive dates with a curve,
EUR/USD and SPY:
- zero-rate changes at the 11 CMT maturities (absolute, linear in maturity between them);
- EUR/USD and SPY log returns.

Each change is applied to t's market, and the trades are revalued at t + h (the gap to
the next date). The scenario P&L carries the same time decay as the realized P&L.
- VaR 99% is the 495th smallest of 500 losses (the 6th largest), so exactly 1% of
  scenarios lose more.
- ES 97.5% is the mean of the worst 12.5 losses, with the 13th loss weighted 0.5.

Results:
- 1 exception in 250 days, expected 2.5. Kupiec p = 0.278, Christoffersen p = 0.928,
  green zone.
- Mean VaR 690k and mean ES 695k. Realized daily P&L has a standard deviation of 241k.
  VaR is 2.9 standard deviations, more than the 2.33 of a normal distribution. The
  500-day window holds the large moves of 7 and 8 April 2025 (tariff announcements), 6
  November 2024 (the US election) and 19 December 2024 (FOMC). These are the worst
  scenarios on every test day.
- ES 97.5% is within 1% of VaR 99%. For a normal distribution they are 2.338 and 2.326
  standard deviations; that closeness is why the Basel market risk framework (FRTB)
  could swap one for the other.

The exception is 15 May 2026, a loss of 701k against a VaR of 675k. The day's moves:
- 2Y yield +9 bp, 5Y +13 bp, 10Y +12 bp: the book's DV01 is negative (about -29k per bp
  on the valuation date, mostly at 10Y);
- EUR/USD -0.4%: the book is net long EUR 20mm;
- SPY -1.2%: the bank is long calls.

All three hurt the book on the same day.

## Monitoring

`monitoring.csv` holds 18 metrics. The thresholds are the plan in MODEL_DOC.md section 7.
As of 23 November 2026: 17 green, 1 amber, 0 red.

| Area | Metrics | Value | Status |
|---|---|---|---|
| Monte Carlo | relative SE of EPE and of CVA (green up to 2%) | 0.75%, 1.03% | green |
| Model checks | curve repricing error | 7e-12 bp | green |
| Model checks | martingale max z: Hull-White; FX and SPY pooled | 1.21; 2.15 | green |
| Model checks | Hull-White vol fit RMSE, 2Y to 10Y | 1.6 bp | green |
| Backtests | PFE exceedances, netting set A | 4 | green |
| Backtests | PFE exceedances, netting set B | 10 | **amber** |
| Backtests | VaR exceptions | 1 | green |
| Parameter drift | realized 3-month vol over calibrated: rates, EUR/USD, SPY (green 0.75 to 1.33) | 1.09, 0.79, 1.24 | green |
| Parameter drift | largest correlation change, last year against the calibration | 0.17 | green |
| Parameter drift | Hull-White a at a bound of its fit | no (a = 0.023) | green |
| Data quality | errors; warnings in the last 20 business days; stale feeds | 0; 1; 0 | green |
| Operations | Phase 1 run time (load to CVA) | about 30 s | green |

**The amber: netting set B's PFE backtest.** This is the finding above. Action: model
owner review, with the remediation options under limitations.

Three green metrics sit near their bounds and are worth watching:
- **EUR/USD vol.** The last 3 months ran at 79% of the 3-year vol, against an amber
  bound of 75%. The model is conservative here, which matches the FX backtest (spread
  0.87 to 0.90).
- **SPY vol.** It ran at 124% against an amber bound of 133%.
- **Rates-equity correlation.** It changed sign over the last year, from +0.09 to
  -0.08, a change of 0.17 against an amber bound of 0.2. It feeds the SPY option's
  variance. The option is small, so the effect on exposure is minor.

Why these thresholds:
- **Monte Carlo error.** 2% of CVA is about the effect of a 3 bp spread move: CS01 is
  about 0.75% of CVA per bp for A. That is the size of an ordinary daily move in the BBB
  spread, so simulation noise stays below market noise.
- **Vol bands.** They allow the sampling error of a 63-day vol (about 9%) plus regime
  moves.
- **Correlation window.** The change uses 252 days, because a 63-day correlation has a
  standard error near 0.13.
- **Backtest counts.** They use the binomial traffic light, so their bands follow from n
  and p.
- **Hull-White at its bound.** This flag is amber by design. In the backtest it was at its
  bound for ten years of start dates, and that is when the long-end vol was too low.

## Validation

`tests/test_backtest.py`, 22 tests. Two of them need the licensed files.

- **Kupiec:** equals 2 [log L(x/n) - log L(p)] from the binomial pmf. The traffic light
  reproduces the Basel 1996 table. Christoffersen is checked by hand on a short sequence,
  and it rejects clustered hits but not i.i.d. ones with the same count.
- **Empirical VaR and ES:** exact on the losses 1 to 500 (VaR = 495, 5 losses larger;
  ES by the 12.5-loss formula). On an exact normal sample they converge to 2.326 and
  2.338.
- **Revaluation:**
  - at t = 0 it equals `price_t0` for every product;
  - on simulated Hull-White states it equals the pathwise `price` on every path
    (rtol 1e-12);
  - a zero shift changes nothing;
  - a parallel shift multiplies discount factors by exp(-dz tau);
  - a state after an unknown fixing is refused.
- **Windows:** monthly windows do not overlap, weekly ones need 5 subsamples, and each
  window ends on the last date within the horizon. The overlap analysis puts exactly one
  hit of each 5-hit cluster in each subsample.
- **No look-ahead:** scrambling every value after d leaves the estimates on d unchanged
  bit for bit.
- **VaR calibration:** with i.i.d. moves, tomorrow's loss exceeds the 99% VaR of the
  last 500 days with probability 5/501. Over 1,500 synthetic days the backtest's rate
  passes Kupiec at that rate. The first day's VaR and ES match a hand computation of the
  FX forward's P&L.
- **Monitoring:**
  - all metrics are green on clean inputs;
  - each injected fault turns its own metric red and no other: Monte Carlo error, a red
    VaR zone, a poor vol fit, a vol ratio of 2.1, a correlation shift of 0.5, one data
    error, 6 recent warnings, 2 stale feeds, a slow run;
  - a vol ratio built to be exactly 2 measures 2, and the fit RMSE matches the fit table;
  - DQ counts keep only valuation inputs and the recent window.
- **Real data:** point-in-time calibration on the valuation date equals the committed
  market parameters (rel 1e-12). The first committed backtest window reproduces.

## Limitations

- **The rates model.** One factor with a >= 0 cannot fit a vol term structure rising with
  maturity. Remediation options:
  - allow a < 0 (Hull-White is well defined over finite horizons with negative mean
    reversion);
  - calibrate sigma(t) and a to the tenors where the book has its risk;
  - move to a two-factor model (G2++).

  Any of them needs a model change and its own validation.
- **Hypothetical portfolio.** The composition is re-struck at par every month. A real
  backtest also runs the actual, seasoned portfolio. Its moneyness changes the exposure
  profile.
- **One-month horizon only.** CCR exposure runs to 10 years. Longer horizons need
  overlapping windows, with the corrections above, or pooling across portfolios.
- **Collateral is not backtested.** The MPoR model of netting set A would need a 2-week
  horizon on the collateralized exposure.
- **No vol re-marking.** Implied vols are not in the free data, so the option is
  revalued at its start-date vol. Vega P&L is missing from both the model and the
  realized side.
- **Flat EUR rate.** The flat EUR rate of the valuation date (2.443%) is used on every
  start date. EUR rates were negative from 2014 to 2022, so the model's 1-month FX drift
  was off by up to about 0.25% of spot, about 0.1 standard deviations. This matters
  little for tail counts.
- **Short VaR test.** 250 days at 99% expects 2.5 exceptions. The test has little power:
  a model with a true rate of 2%, twice the target, still lands in the green zone 44% of
  the time.

## Interview questions

**1. Your netting set B fails the Kupiec test at 5%. Is the model rejected?**

Not on this evidence alone. The month-end sample has 10 exceedances against 4.1 expected
(p = 0.013). Five interleaved weekly samples, each without overlap, give 4 to 6, with p
up to 0.84. So the result depends on which day of the month the windows start. The
backtest does point to a real cause, though. In 2013-2022 the one-factor fit put the
mean reversion at its bound and underestimated long-end vol by about 13%. The long swaps
exceed in both tails and their realized spread is 1.16 model standard deviations. That
is a finding for the model owner with a remediation plan: allow negative mean reversion
or a second factor. The engine is not withdrawn: since 2023 the fit is within 3%.

**2. Why not use daily start dates to get more observations?**

The windows would overlap, so the outcomes would be strongly dependent. With a 1-month
horizon, consecutive daily windows share about 95% of their move. The exceedance count
then has a much larger variance than the binomial, and Kupiec, which assumes
independence, rejects too often. Weekly windows here show it: the lag-1 autocorrelation
of hits reaches 0.66 and Christoffersen rejects independence everywhere. Use
non-overlapping windows for the formal test, or interleaved subsamples, or adjust the
variance for the overlap.

**3. The VaR backtest is green with 1 exception. Does that mean the VaR is good?**

It means the VaR is not too low by much. 250 days at 99% expects 2.5 exceptions, so the
test has little power: a model with a true rate of 2%, twice the target, lands in the
green zone 44% of the time. One exception against 2.5 also hints the VaR may be high. VaR is 2.9
daily standard deviations, because the 500-day window still holds the April 2025 and
November 2024 moves.
More information would come from:
- the full distribution (PIT tests on every day);
- ES backtests (Acerbi-Szekely);
- a longer history.
