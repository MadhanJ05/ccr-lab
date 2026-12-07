# ML surrogate pricers

Code: `src/ccr/ml/features.py` (the state at a date, cash-flow labels),
`src/ccr/ml/surrogate.py` (the regressions), `src/ccr/ml/run.py` (the comparison with
full repricing). Stage `stage_ml` in `src/ccr/pipeline.py`. Config: `ml` in
`config/base.yaml`. Outputs: `reports/tables/ml_accuracy.csv`, `ml_timings.csv`,
`ml_profiles.csv` (EE and PFE by date for every method), DuckDB tables `ml_accuracy` and
`ml_timings`, figure `reports/figures/ml_surrogate.png`.

This is a prototype. No other number in the project uses a surrogate.

## What it computes

The exposure engine needs the value of every netting set on every path and date:
10,000 paths times 680 dates, 6.8 million values per netting set. Here the analytic
pricers produce them. A surrogate learns the map from the simulation state at a date to
the netting-set value, from a separate training simulation, and then produces the values
instead of the pricers. The question is how much accuracy that costs and how much time
it saves.

Four ways to get the values on the base paths:

| Method | Fitted to | Structure |
|---|---|---|
| Polynomial, one fit per date | exact values from the pricers | least squares on all monomials of the state up to degree 3 |
| LightGBM, one model per date | exact values | 100 boosted trees with 7 leaves and a linear model in each leaf |
| LightGBM, one model for all dates | exact values | 300 trees with 63 leaves, linear leaves, t as an input |
| Regression on cash flows | discounted future cash flows, no pricer | the same polynomial as the first row (Longstaff-Schwartz) |

Each run then goes through the exposure engine unchanged: uncollateralized exposure, and
for A the CSA with collateral from the predicted value at t - MPoR. EE, PFE, EEPE and CVA
are compared with the same metrics from full repricing on the same 10,000 paths.

## The state

In this model the value of a netting set at date t depends on four numbers:

| Feature | What it is | Why it is needed |
|---|---|---|
| `x` | Hull-White state x(t) | with the initial curve it fixes the whole curve at t: P(t,T) = A(t,T) exp(-B(t,T) r(t)), r = x + phi |
| `fixing` | the floating rate fixed at the start of the current swap period | set at an earlier date, so x(t) does not carry it; it fixes the next floating coupon |
| `log_fx` | ln of EUR/USD | the FX forwards |
| `log_spy` | ln of SPY | the option |

A feature is used at a date only while a trade that depends on it is alive. After the
option expires on day 181, `log_spy` drops out. All swaps in the book start on the
valuation date and reset on the same quarterly dates, so one `fixing` feature covers
them; swaps on different schedules would get one feature each.

The state is sufficient: the pricers are deterministic functions of (t, active features).
A test checks this. A quartic in x and the fixing reproduces a 2Y swap's value out of
sample to within 5e-8 of its notional.

## Formulas

**Polynomial per date.** At each grid date t_i, standardize the active features
(z = (s - mean) / std on the training paths) and solve

    beta_i = argmin sum over training paths of ( V(t_i) - sum_m beta_m phi_m(z) )^2

where phi_m runs over every monomial up to degree d. With k features there are
C(k + d, d) terms: 20 for k = 3, d = 3; 35 for k = 4. The prediction on a base path is
sum_m beta_m phi_m(z).

**LightGBM per date.** Same inputs, a boosted tree ensemble per date. `linear_tree` fits
a linear model in each leaf, so a leaf covers a region where the value is close to linear
in the state. Plain trees give a step function; in development runs their errors were 2 to
6 times larger.

**LightGBM, one model.** One ensemble for all dates with t as an extra input. The target
is standardized per date, (V(t_i) - mean_i) / std_i, so a date with a small spread of
values counts as much as one with a large spread. LightGBM sorts every input into at most
255 bins by default. With 680 dates, two or three dates share a bin and get the same
prediction, which misses the jumps at payment dates. Giving t one bin per date cut A's EE
error from 10.5% to 0.7% of peak in development. A test shows the mechanism.

**Regression on cash flows.** The label on training path p at date t_i is

    Y_p(t_i) = sum over t_j > t_i of CF_p(t_j) D_p(0, t_j) / D_p(0, t_i)

the discounted value of the cash flows the netting set actually pays after t_i on that
path. Its conditional expectation given the state at t_i is V(t_i), so regressing Y on
the state estimates V without a pricer. This is how American Monte Carlo prices exotics
and callables for exposure. The label is noisy. Its noise does not average out on one
path; it averages out across paths, so the error falls like 1 / sqrt(training paths).

**Error metrics.** EE error = max over dates of |EE_surrogate(t) - EE_exact(t)| / peak
EE_exact. PFE error is the same for the 97.5% PFE, divided by peak PFE. EEPE and CVA
errors are relative and signed. Value RMSE is over every path and date, divided by peak
EE. Both sides use the same base paths, so Monte Carlo noise cancels and the numbers
measure the surrogate alone.

**Break-even.** Full repricing costs k R, where R is today's repricing time and k says
how much slower a pricer could be. A surrogate costs its overhead O (training simulation,
fit, prediction) plus k R n_train / n_paths to price its training paths (zero for
cash-flow labels). They are equal at

    k* = O / ( R (1 - n_label / n_paths) )

Above k* the surrogate is cheaper.

## Worked example: netting set B at t = 1.13 years

Netting set B is a 7Y receiver swap on $80mm and a 2Y FX forward selling EUR 26.4mm. At
the grid date t = 1.1315 (between the resets at 1.0 and 1.25) the active features are x,
the fixing set at t = 1.0 and log EUR/USD. Their correlation is high (x and the fixing:
0.94) but not perfect, because x has moved since the reset.

A degree-1 fit on the 5,000 training paths gives slopes that read as the trades' deltas:

| Slope | Fitted | Check |
|---|---|---|
| per bp of x | -$40,357 | the 7Y receiver loses about $80mm x 5.3 years of duration x 1 bp = $42,000 when rates rise |
| per bp of the fixing | -$2,020 | the bank pays the fixed floating coupon: $80mm x 0.25 years x 1 bp = $2,000 |
| per 1% of EUR/USD | -$288,106 | short EUR 26.4mm at about 1.09: 26.4mm x 1.09 x 1% = $288,000 |

On base path 0 the state is x = 0.00392, fixing = 5.347%, EUR/USD = 1.1812. Full
repricing gives -$3,747,365. The degree-1 fit predicts -$3,687,382, off by $60,000. Over
all 10,000 base paths at this date the error shrinks with the degree:

| Degree | Terms | RMSE | Largest error |
|---|---|---|---|
| 1 | 4 | $163,054 | $1,218,377 |
| 2 | 10 | $5,358 | $75,835 |
| 3 | 20 | $159 | $3,616 |

The spread of V across paths at this date is $4.1mm, so degree 3 is accurate to about
4 parts in 100,000.

The cash-flow label for the same path is -$12,566,164: the cash flows path 0 happened to
pay after t, discounted. Across paths the label misses V by $4.8mm (standard deviation),
more than the $4.1mm spread of V itself. That noise is why the cash-flow regression needs
far more paths for the same accuracy.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

RESULTS.md has both tables. The main lines:

| Exposure | Polynomial per date | LightGBM per date | LightGBM, one model | Cash flows, 5,000 / 20,000 paths |
|---|---|---|---|---|
| A uncollateralized, EE error | 0.59% | 0.25% | 0.81% | 2.38% / 1.59% |
| A under its CSA, EE error | 1.08% | 0.14% | 0.55% | 2.17% / 1.46% |
| B, EE error | 0.00% | 0.11% | 0.59% | 3.61% / 1.78% |
| Monte Carlo SE of EE, for scale | A 1.21%, A CSA 0.56%, B 0.94% | | | |

CVA errors are all within 0.3%, except the cash-flow regression under the CSA (+1.5%
at 5,000 paths, +0.8% at 20,000).

Runtime for both netting sets (one run on a laptop): full repricing 1.80 s, or 0.26
microseconds per netting-set value.

| Method | Total, training included | Predict only | Pays off if the pricer is slower by |
|---|---|---|---|
| Polynomial per date | 3.2 s | 0.66 s (2.7x faster) | 2.4x |
| LightGBM per date | 21.8 s | 4.2 s (2.3x slower) | 23x |
| LightGBM, one model | 43.1 s | 25.3 s (14x slower) | 47x |
| Cash flows, 5,000 paths | 2.3 s | 0.63 s | 1.3x |
| Cash flows, 20,000 paths | 7.2 s | 0.70 s | 4.0x |

Timings move by 10% to 20% from run to run. The accuracy numbers are reproducible.

## What drives the numbers

**The polynomial is exact where the value is smooth.** B's value is a sum of discount
factors (exponentials in x), the fixed floating coupon, and a linear function of
EUR/USD. A cubic in standardized
features fits that to a few dollars, so B's EE error is 0.00%. For A, the polynomial's
error sits in the last three months before the SPY option expires (top panels of the
figure). Near expiry the call's value approaches max(S - K, 0), which has a kink at the
strike. A cubic cannot bend that sharply, so it misprices paths near the money. Under
the CSA this shows up twice, in V(t) and in the collateral from V(t - MPoR), and EEPE
for A under its CSA is 1.7% low because the error falls inside the first year.

**LightGBM per date handles the kink.** A tree splits SPY at the strike, and the linear
leaf fits each side. That is why it is the most accurate here. It also costs the most to
train per date: 680 small fits.

**One LightGBM model for all dates is the weakest surrogate fitted to exact values.**
It has to learn how the value depends on the state and how that dependence changes with
t, including the jumps at every payment date. With 300 trees it gets to 0.5% to 0.8% of
peak EE, with errors spread over all dates (figure). It is also the slowest to predict:
6.8 million rows through 300 trees.

**The cash-flow regression trades a pricer for noise.** Four times the training paths
halve its value RMSE (9.0% to 4.4% of peak EE for A, 7.3% to 3.4% for B), the
1/sqrt(4) the noise argument gives. The EE error falls by a third to a half (2.4% to 3.6%
at 5,000 paths, 1.5% to 1.8% at 20,000). Its errors are smooth and keep one sign for
months (bottom left panel): labels at neighbouring dates share almost all their future
cash flows, so their noise, and the fitted coefficients' errors, barely change from one
date to the next.

**Speed.** The closed-form pricers here cost 0.26 microseconds per value. The polynomial
predicts 2.7 times faster than that, but once it has to price its own 5,000 training
paths it loses overall (0.56x). LightGBM is slower than the pricers even at prediction.
Surrogates pay off when the pricer is expensive, not when it is a closed form.

## Where surrogates pay off

- **Products without a fast pricer.** Bermudan swaptions, callable bonds, path-dependent
  options. A pricer that needs a lattice, a PDE or an inner Monte Carlo can cost 1,000 to
  100,000 times more per value than a closed form. The break-even slowdowns above are 1.3x
  to 47x, so any of these surrogates would win by orders of magnitude.
- **Nested simulation.** XVA sensitivities, initial margin (SIMM along paths, MVA) and
  some capital calculations need values under many inner scenarios at each outer node. A
  surrogate trained once replaces the inner loop.
- **American Monte Carlo.** The regression on cash flows is the industry standard for
  exposure on callable and path-dependent books. It needs only the cash flows on the
  paths and gives values for every trade type with one method.
- **Many reruns of the same book.** Intraday limit checks or what-if trades reuse a
  surrogate trained once.

None of these applies to the book here, which is why the honest result is that the
surrogates save no time on it.

## Validation

`tests/test_ml.py`, 12 tests:

- the polynomial basis has C(k + d, d) columns with the right products;
- the per-date polynomial recovers a cubic exactly out of sample, and a date with a
  constant label predicts its mean;
- the fixing feature equals the swap's own fixing for the running period on every path;
- features are active only while their trades live;
- x and the fixing reproduce a swap's value to 5e-8 of its notional (the state is
  sufficient);
- discounted future cash flows are unbiased labels: mean(D(t) (Y(t) - V(t))) is zero
  within 4 standard errors on every date, and the mean of Y(0) is the analytic time-0
  value within 3 standard errors;
- cash-flow labels are zero after the last payment;
- LightGBM fits are deterministic (same seed and threads, same predictions);
- one bin per date: with 600 dates and value steps at 20 of them, LightGBM's default 255
  bins put the steps on the wrong date for 26 dates, one bin per date for 1;
- predicting the exact values gives zero error in every metric, with and without a CSA;
- the break-even cost matches a hand calculation;
- end to end on a small book: every method reports, the polynomial is within 2% of peak
  EE overall and 0.5% away from the option's last three months, and 16,000 training
  paths cut the cash-flow regression's RMSE to below 0.7 of its value at 2,000.

## Limitations

- **One training simulation per run.** The surrogate is trained on the same model and
  parameters as the base run. If the market moves, it has to be retrained.
- **Fixed basis.** The polynomial uses all monomials up to degree 3. Adding the option's
  payoff max(S - K, 0) as a basis function would remove most of its error near expiry;
  it is not done, to keep one generic method.
- **No hyperparameter search.** LightGBM settings were chosen by hand on this book in
  development (trees per date, leaves, linear leaves). A real use would tune them on a
  validation set.
- **Timing is one run on one machine.** The comparison also depends on implementation:
  the pricers are vectorized numpy; LightGBM prediction is per row.
- **Cash-flow regression fitted out of sample.** Production American Monte Carlo usually
  regresses on the same paths it prices, which is cheaper but adds a small upward bias
  (the coefficients have seen the paths' futures). Here the training set is separate.

## Interview questions

**1. Why fit the surrogate per date rather than one model with time as an input?**
The value as a function of the state changes shape over time: durations shrink,
options approach expiry, and the value jumps at every payment date. A per-date model only
has to learn one smooth function of three or four inputs. One global model has to learn
all of them plus the jumps, and here it is both less accurate (0.5% to 0.8% of peak EE
against 0.1% to 0.25%) and slower. The global model's advantage is that it can predict at
dates it was not trained on.

**2. What is the difference between fitting to exact values and fitting to cash flows?**
Exact values need a pricer for the training paths, but the labels have no noise, so the
error is pure approximation error and few paths are needed. Discounted future cash flows
need no pricer, but each label is one random outcome whose expectation is the value, so
the regression error falls like 1 / sqrt(paths). The second is American Monte Carlo, used
when no pricer exists. Here it needed 20,000 training paths to reach 1.5% to 1.8% of peak
EE, against 0.6% for the polynomial on exact values with 5,000.

**3. The surrogate is slower than full repricing. Why build it?**
Because the pricers here are closed forms at 0.26 microseconds per value. The table gives
the break-even: the polynomial pays off once the pricer is 2.4 times slower, LightGBM per
date once it is 23 times slower. A Bermudan priced on a lattice or an inner Monte Carlo
is thousands of times slower, and nested calculations such as initial margin along paths
multiply that again. The prototype shows the accuracy a surrogate reaches on products
where the answer is known exactly, which is the evidence a model validator would ask for
before trusting it on products where it is not.
