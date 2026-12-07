# Risk factor models

Code: `src/ccr/models/` (`hull_white.py`, `scenario.py`, `calibration.py`, `params.py`,
`checks.py`). Config: `models`, `calibration` and `simulation` in `config/base.yaml`.
Inputs: `config/market_params_2026-11-23.yaml`. Outputs: `reports/figures/risk_factors.png`,
`reports/tables/{market_params,hw_vol_fit,martingale_test,fx_equity_martingale}.csv`.

## What it computes

Joint Monte Carlo paths of the three risk factors the portfolio depends on:

| Factor | Model | What the products need from it |
|---|---|---|
| USD rates | Hull-White one factor, fitted to the Treasury curve | P(t, T) at each node, pathwise discount factor D(0, t) |
| EUR/USD (USD per EUR) | geometric Brownian motion | spot S(t) |
| SPY | geometric Brownian motion with a dividend yield | spot E(t) |

The default run is 10,000 paths (5,000 antithetic pairs) on 680 times: weekly to the last
cash flow of the portfolio (10.008 years), every reset and payment date of the trades, and
the look-back dates t - MPoR that collateral needs (see `docs/notes/exposure.md` for why
the grid is weekly throughout). Simulation takes about 0.5 seconds.

All three factors are simulated under the USD risk-neutral measure (bank account
numeraire). Drifts come from the curve and carry rates. Volatilities and correlations are
historical. Section "Calibration" explains why.

## Method

### Hull-White, written as r = x + phi

The model is dr = (theta(t) - a r) dt + sigma dW. We never compute theta. Instead the short
rate is split into a zero-mean Ornstein-Uhlenbeck part and a deterministic shift:

```
dx = -a x dt + sigma dW,   x(0) = 0
phi(t) = f(0, t) + (sigma^2 / (2 a^2)) (1 - e^(-a t))^2
r(t) = x(t) + phi(t)
```

This phi makes the model reprice every bond on the initial curve. Define, with tau = T - t:

```
B(tau)  = (1 - e^(-a tau)) / a
B2(tau) = (1 - e^(-2 a tau)) / (2 a)
V(t, T) = (sigma^2 / a^2) (tau - 2 B(tau) + B2(tau))     variance of int_t^T x ds given x(t)
```

**Bond price at a node.** The closed form is

```
P(t, T) = [P(0, T) / P(0, t)] exp( 0.5 [V(t, T) - V(0, T) + V(0, t)] - B(T - t) x(t) )
```

It is the same as the textbook A(t, T) exp(-B r(t)). The f(0, t) terms inside A and inside
phi cancel, so the engine never needs the instantaneous forward to price a bond. A test
checks the two forms agree to 1e-12.

**Pathwise discount factor.** With I(t) = int_0^t x(s) ds:

```
int_0^t phi(s) ds = -ln P(0, t) + 0.5 V(0, t)
D(0, t) = exp(-int_0^t r ds) = P(0, t) exp(-I(t) - 0.5 V(0, t))
```

This follows because the integral of f(0, s) from 0 to t is -ln P(0, t) by definition. So
no numerical integration of the forward curve is needed. That matters here: with
log-linear discount factors f(0, t) is piecewise flat with jumps (including the 20Y jump
described in `docs/notes/curves.md`). A trapezoid rule on the grid would put a small error
into every discount factor, and the martingale test would show it.

**Exact step for (x, I).** x and I are jointly Gaussian, so a step of any length dt can be
simulated with no discretization error:

```
x(t + dt) = e^(-a dt) x(t) + e1                 Var(e1) = sigma^2 B2(dt)
I(t + dt) = I(t) + B(dt) x(t) + e2              Var(e2) = V(t, t + dt)
Cov(e1, e2) = (sigma^2 / (2 a^2)) (1 - e^(-a dt))^2
```

e2 is drawn as (Cov / Var(e1)) e1 plus an independent normal for the rest. The monthly and
weekly steps are therefore exact, and the grid can be as coarse as the products allow.

**Numerical detail.** tau - 2 B + B2 cancels to order (a tau)^3. With a = 0.023 and a
weekly step, a tau is about 4e-4, and the direct formula loses about seven of its 16
digits (relative error near 1e-9). At a = 1e-6 it can even turn negative. Below
a tau = 0.25 the code uses the Taylor series g(u) = sum over n >= 3 of
(-1)^(n+1) (2^(n-1) - 2) u^n / n!, with V = sigma^2 / a^3 g(a tau). A test compares g with
a 60-digit reference and requires 1e-13 relative accuracy.

### FX and equity

```
dS/S = (r_USD(t) - r_EUR) dt + sigma_fx dW_fx      S = USD per EUR
dE/E = (r_USD(t) - q) dt + sigma_eq dW_eq           q = SPY dividend yield
```

Both are stepped exactly in log space, using the same pathwise int r that drives D(0, t):

```
ln S(t + dt) = ln S(t) + int_t^(t+dt) r ds - (r_EUR + sigma_fx^2 / 2) dt + sigma_fx sqrt(dt) z_fx
```

So D(0, t) S(t) e^(r_EUR t) = S(0) exp(sigma W(t) - sigma^2 t / 2) on every path. Discounted
FX (with the EUR carry) and discounted equity (with dividends) are exact martingales, not
just approximately.

The EUR rate is flat at the euro short-term rate (€STR) on the valuation date: 2.443%
ACT/360, from the ECB via FRED series ECBESTRVOLWGTTRMDMNRT. Converted to continuous
ACT/365F: 365 ln(1 + 0.02443 / 360) = 2.4768%. A flat EUR curve is a simplification; the
only FX products are 1Y and 2Y forwards, where the EUR curve shape matters little.

### Correlation

Each step draws three correlated standard normals (z_rates, z_fx, z_eq) by Cholesky of the
input matrix, plus one independent normal for the part of e2 not explained by e1. z_rates
drives e1. So the input correlation is applied between the x innovation and the FX and
equity shocks.

Strictly, the Brownian increment of the rate factor and the x innovation are not perfectly
correlated. Their correlation is B(dt) / sqrt(B2(dt) dt), which is 1 minus 1.5e-7 for a
monthly step and 1 minus 8e-9 for a weekly step at the calibrated a. That gap is ignored.

`check_correlation` rejects a matrix that is not symmetric, has a diagonal other than 1,
has entries outside [-1, 1], or is not positive semi-definite.

### Antithetic paths and standard errors

The second half of the paths uses the negated normals of the first half. Path i and path
i + N/2 form a pair. The pairs are independent, the paths within a pair are not. So every
standard error in the engine (`mc_mean_se`) is computed from the 5,000 pair averages, not
from the 10,000 paths. Treating the paths as independent would understate the error for a
payoff that is nearly linear in the shocks.

## Calibration

This is a real-world (historical) calibration, which is the standard choice for PFE. A
risk-neutral CVA desk would calibrate Hull-White to swaption implied vols and use implied
FX and equity vols. Free swaption quotes are not available, so CVA here uses historical
vols. Read it as a CVA measured with real-world volatility, not a price a desk would quote.

Window: daily data from 2023-11-23 to 2026-11-23 (3 years).

**Hull-White a and sigma.** Under the model the continuously compounded zero yield of
maturity tau moves by dy(tau) = (B(tau) / tau) dx. Its volatility is

```
vol_y(tau) = sigma B(tau) / tau
```

Every day in the window the CMT curve is bootstrapped (the same code as the valuation
curve). The annualized standard deviation of daily zero-rate changes at fixed maturities
gives the historical term structure. a and sigma minimize the squared gap at 2, 3, 5, 7
and 10 years.

Result: a = 0.02287 (half-life of a rate shock ln 2 / a = 30 years), sigma = 93.7 bp.
RMSE on the fit tenors 1.6 bp.

| Tenor | Historical vol (bp) | Model vol (bp) | In fit |
|---|---|---|---|
| 3M | 33.4 | 93.4 | no |
| 6M | 40.8 | 93.2 | no |
| 1Y | 65.5 | 92.6 | no |
| 2Y | 89.9 | 91.6 | yes |
| 3Y | 90.5 | 90.6 | yes |
| 5Y | 90.2 | 88.5 | yes |
| 7Y | 88.5 | 86.6 | yes |
| 10Y | 81.8 | 83.8 | yes |
| 20Y | 81.2 | 75.2 | no |
| 30Y | 77.7 | 67.8 | no |

*Why not include the bills.* Over the window the 3M CMT yield moved with an annualized vol
of 34 bp, against 83 bp for the 10Y, because the policy rate anchors the front end. With
positive mean reversion a one-factor model always has vol_y falling with maturity. A fit
that pairs 3M with 10Y needs vol rising with maturity, which means a < 0. The 2Y to 10Y
segment is where the swaps in the portfolio take their risk, and it gives a stable
positive a.

*What the misfit means.* The model overstates short-end vol by up to 60 bp at 3M. That is
conservative for exposure on short trades. It understates 30Y vol by 10 bp, which does not
matter here because the longest trade is 10Y. A one-factor model cannot fit both ends; a
second factor (G2++) would.

**FX and equity.** Vol is the annualized standard deviation of daily log returns, scaled
by sqrt(252). FX uses the H.10 USD per EUR series. Equity uses the dividend-adjusted SPY
close, so ex-dividend drops are not counted as volatility. The dividend yield is the
trailing one-year log return of the adjusted close minus that of the raw close.

**Correlation.** Pearson correlation of daily changes on the 745 dates where all three are
observed: the 2Y zero rate change (proxy for the rate factor), EUR/USD log return and SPY
adjusted log return.

| | rates | fx | equity |
|---|---|---|---|
| rates | 1 | -0.322 | 0.086 |
| fx | -0.322 | 1 | 0.054 |
| equity | 0.086 | 0.054 | 1 |

The negative rates/FX value has the expected sign: when US yields rise, the dollar tends to
strengthen, so USD per EUR falls.

**Parameter values (valuation date 2026-11-23).**

| Parameter | Value | Source |
|---|---|---|
| HW a | 0.02287 | Treasury CMT yields (H.15), FRED |
| HW sigma | 93.7 bp | Treasury CMT yields (H.15), FRED |
| EUR/USD spot | 1.0894 | DEXUSEU (H.10), FRED |
| EUR/USD vol | 6.60% | DEXUSEU (H.10), FRED |
| SPY spot | 722.29 | Yahoo Finance via yfinance |
| SPY vol | 15.86% | Yahoo Finance via yfinance (adjusted close) |
| SPY dividend yield | 1.067% | Yahoo Finance via yfinance |
| BBB spread (counterparty A) | 1.20% | ICE BofA BBB US Corporate Index OAS (BAMLC0A4CBBB), via FRED |
| A spread (counterparty B) | 0.80% | ICE BofA Single-A US Corporate Index OAS (BAMLC0A3CA), via FRED |

The two spreads are not used by this module; they feed CVA in module 6.

### The market parameters file

ICE spreads and SPY prices are licensed and stay out of git. So `make calibrate` writes
every value derived from them, plus the Hull-White parameters, to a committed file:
`config/market_params_2026-11-23.yaml`. Each entry records its value, units, source series,
as-of date, method, and the SHA-256 of the raw snapshot file it came from. The engine reads
only this file, never the raw licensed data.

Three tests protect it:

- every hash in the file matches the snapshot manifest;
- when the licensed files are present, a fresh calibration reproduces every value to
  1e-12 (skipped in a clone without them);
- config overrides (`models.hw.a` and so on) replace calibrated values and are recorded.

Calibration is deterministic: rerunning it rewrites the file byte for byte.

## Worked example (calibrated parameters)

**One monthly step.** dt = 1/12, a = 0.02287, sigma = 0.00937:

```
e^(-a dt)        = 0.998096
B(dt)            = 0.083254
sd(e1)           = sigma sqrt(B2(dt))  = 27.0 bp
sd(e2)           = sqrt(V(0, dt))      = 1.30 bp-years
corr(e1, e2)     = 0.866
```

Over the first month int phi = -ln P(0, 1/12) + 0.5 V(0, 1/12) = 0.0034966 + 0.0000000085.
The convexity term is tiny at short horizons and grows like t^3.

**A 5-year bond seen from t = 1.** P(0, 1) = 0.955820 and P(0, 6) = 0.753160, so the
forward bond price is 0.753160 / 0.955820 = 0.787973.

```
V(1, 6) = 0.0033605,  V(0, 6) = 0.0057104,  V(0, 1) = 0.0000288
convexity = 0.5 (0.0033605 - 0.0057104 + 0.0000288) = -0.0011606
B(5) = 4.7247
```

| x(1) | P(1, 6) |
|---|---|
| -1.00% | 0.787973 x e^(-0.0011606 + 0.047247) = 0.825137 |
| 0 | 0.787973 x e^(-0.0011606) = 0.787059 |
| +1.00% | 0.787973 x e^(-0.0011606 - 0.047247) = 0.750737 |

The standard deviation of x(1) is sigma sqrt(B2(1)) = 92.6 bp, so a one-sd rate move
changes this bond's price by about 4.6%. By 10 years the sd of x is 265 bp.

**FX and equity forwards.** The 1Y EUR/USD forward is 1.0894 x e^(-0.024768) / 0.955820 =
1.1119. The 1Y SPY forward is 722.29 x e^(-0.010672) / 0.955820 = 747.65. The paths
reproduce both in expectation after discounting (next section).

**The fan chart.** In `reports/figures/risk_factors.png` the median short rate moves in
steps every six months. That is phi(t), which follows the instantaneous forward f(0, t),
and f(0, t) is flat between the semiannual curve knots. The EUR/USD median drifts up
because the risk-neutral drift is the USD minus EUR rate gap (about 2 points a year); it is
not a forecast.

**Negative rates.** The Gaussian model allows them. On the base run 0.0% of paths have
r < 0 at 1 year, 0.6% at 5 years and 1.6% at 10 years.

## Validation

| Check | Result (base run, 10,000 paths) |
|---|---|
| Bond martingale E[D(0,t) P(t,T)] = P(0,T): 5 check times x every later grid time and 11Y to 30Y | 2,291 checks, max abs z 1.21, none above 2 |
| Discounted FX with EUR carry, every grid time | 679 dates, max abs z 2.58, 134 above 2 |
| Discounted equity with dividends, every grid time | 679 dates, max abs z 2.14, 9 above 2 |
| Same FX and equity checks pooled over 20 more seeds (200,000 paths) | FX max abs z 2.15, equity 1.92 |

z is (MC mean - exact) / MC standard error, using pair averages. The z values across
maturities and dates share the same paths, so they are strongly correlated, and counts of
|z| > 2 mean little. For bonds none of 2,291 exceeds 2. For FX, 134 of 679 weekly dates do:
one excursion of the noise lasts many weeks, and neighbouring dates share almost all
their noise.

The pooled check settles whether that is bias (`fx_equity_martingale_pooled.csv` and
`fx_equity_martingale_by_seed.csv`). Twenty more seeds of 10,000 paths each give 200,000
paths. A real bias would grow the pooled z by sqrt(20) = 4.5; the pooled maximum is 2.15
for FX and 1.92 for equity. Across the 20 single seeds the FX maximum ranges from 1.31 to
3.98, and the share of dates above 2 from 0 to 54%. So the base run's 2.58 and 20% are
ordinary for one seed. By construction D(0, t) S(t) e^(r_EUR t) is an exact lognormal
martingale (see Method), so this is the expected result.

Unit tests (`tests/test_models.py`, `tests/test_calibration.py`):

- P(t, t) = 1 and P(0, T) matches the curve to 1e-14.
- The engine's bond formula equals the textbook A(t, T) exp(-B r) form to 1e-12.
- Propagating the exact step moments reproduces the unconditional covariance of (x, I) at
  every grid time to 1e-12.
- The closed-form integral of phi matches Gauss-Legendre quadrature (split at the forward
  jumps) to 1e-10.
- With zero volatility every path equals the forward curve and the forward FX rate.
- Simulated variances of x and I match the formulas within sampling error.
- Shock correlation matches the input within 0.01; antithetic paths mirror exactly; the
  same seed gives the same paths.
- Calibration recovers known a and sigma from synthetic data, a known GBM vol, and a known
  dividend yield.

## Limitations

- One factor: all rate moves along the curve are perfectly correlated. Curve twists, which
  drive exposure on a book of payers and receivers at different maturities, are missing.
- Historical vols drive both PFE and CVA. A market CVA would use implied vols.
- Short-end vol overstated (93 bp model vs 33 bp historical at 3M); 30Y vol understated.
- Gaussian rates can go negative (1.6% of paths at 10 years).
- Flat EUR rate, constant FX and equity vols (no smile, no term structure).
- Correlations are a 3-year average and do not move with the regime.
- The rate correlation proxy is the 2Y zero rate; a different tenor gives a different
  rates/FX number.

## Interview questions

**1. Your rate model is fitted to the curve. How do you know the simulation actually is?**
Discounted bond prices must be martingales: E[D(0, t) P(t, T)] = P(0, T) for every t and T.
I check this for 2,291 (t, T) pairs and the worst gap is 1.2 standard errors. It tests three
things together: the fit to the curve (phi), the bond formula, and the pathwise discount
factor. A wrong convexity term or an approximate integral of r would show up as z-scores
growing with t.

**2. Why calibrate to history instead of swaption vols, and what changes for CVA?**
PFE is a risk measure: it asks how far the portfolio can move, so real-world vol is the
standard input. CVA is a price, so a desk calibrates to swaption implied vols and implied
FX and equity vols. Free swaption quotes are not available, so here CVA uses historical
vols too, and I say so. In practice implied normal vols have often been above realized
vols, so a market CVA would tend to be higher.

**3. Why simulate the integral of r jointly with x instead of summing r on the grid?**
D(0, t) = exp(-int r ds) is needed on every path. Summing r on a monthly grid has a
discretization bias that grows with t and breaks the martingale test. Because x and its
integral are jointly Gaussian, the pair can be stepped exactly over any dt, so the grid can
follow the products' needs without adding bias. The deterministic part, int phi, comes in
closed form from -ln P(0, t), so the jumps in the log-linear forward curve cause no error.
