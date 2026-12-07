# Products

Code: `src/ccr/products/` (`base.py`, `swap.py`, `fx_forward.py`, `equity_option.py`,
`portfolio.py`). Trades: `config/portfolio.yaml`. Outputs: `reports/tables/products.csv`
(terms, PV, Monte Carlo checks, DV01 per trade), `reports/tables/portfolio_dv01.csv`.

## What it computes

The value of every trade on every simulated path at every grid date, plus an analytic
time-0 value. The exposure engine (module 5) adds these values up by netting set.

Every product has the same interface:

| Method | Returns |
|---|---|
| `price(t, sc)` | value at grid time t on every path, USD, from the bank's side |
| `price_t0(market)` | analytic value at time 0 |
| `cashflows(sc)` | cash received (+) or paid (-) on each path at each grid time |
| `event_times()` | reset and payment times, added to the simulation grid |

**Conventions.**

- Values are from the bank's side. Positive means the counterparty owes the bank.
- At a payment date `price(t)` is the value *after* the payment. Profiles drop at payment
  dates and are 0 at maturity.
- Every reset and payment date is a grid point. A fixing is read from the path on its
  reset date, never interpolated.
- Dates are not adjusted for business days (see `ccr.dates`).
- Every trade starts on the valuation date, 2026-11-23, struck at market. So the book has no
  mark-to-market at time 0 except the option premium. A seasoned book would; this is a
  stated simplification.

## Method

### Interest rate swap

Fixed leg semiannual 30/360, floating leg quarterly ACT/360, single curve. Coupon j of the
floating leg fixes at the start of its period:

```
L_j = (1 / P(T_{j-1}, T_j) - 1) / tau_j
```

Value per unit notional at t, with T_next the payment date of the current floating period
and L_fix its fixing on this path:

```
floating = (1 + tau L_fix) P(t, T_next) - P(t, T_end)
fixed    = K * sum over remaining fixed dates of tau_i P(t, T_i)
payer    = floating - fixed          receiver = fixed - floating
```

The floating formula is the single-curve shortcut: all future coupons together are worth
P(t, T_next) - P(t, T_end), so only the coupon already fixed needs its own term. Before the
first reset (a forward-starting swap) the floating leg is P(t, T_start) - P(t, T_end).

At time 0 the floating leg is P(0, T_start) - P(0, T_end) and the par rate is that over the
fixed-leg annuity. For a spot-starting swap with exact 6-month periods the 30/360 accruals
are all 0.5, so the annuity is the Treasury par bond's and **the par swap rate equals the
CMT yield** at 2Y, 3Y, 5Y, 7Y and 10Y. A test checks this to 1e-12; it ties the swap
code to the curve bootstrap.

### FX forward

The bank buys (`buy_eur`) or sells (`sell_eur`) N_EUR euros for K USD per EUR at T:

```
V(t) = sign * N_EUR * [ S(t) e^(-r_EUR (T - t)) - K P(t, T) ]
F(0, T) = S(0) e^(-r_EUR T) / P(0, T)
```

At T the bank receives sign * N_EUR * (S(T) - K) USD. A forward struck at F(0, T) is worth
0 at time 0. In the YAML file `notional_usd` is the USD leg, so N_EUR = notional_usd / K.

### Equity option

European call or put on SPY, cash-settled at expiry, priced by Black-Scholes on the forward
at every node:

```
F = E e^(-q tau) / P(t, T)
call = P(t, T) [F N(d1) - K N(d2)],   d1 = (ln(F / K) + v^2 / 2) / v,   d2 = d1 - v
```

With deterministic rates v^2 = sigma_eq^2 tau. In the simulation rates are stochastic and
correlated with SPY, so the forward also moves with the bond P(s, T). The exact total
variance is (Merton 1973)

```
v^2 = sigma_eq^2 tau + V(t, T) + 2 rho sigma_eq sigma (tau - B(tau)) / a
```

with V and B from Hull-White and rho the equity/rate correlation. Using it makes the node
price the model's own conditional expectation, so the Monte Carlo checks below hold
exactly in expectation. With sigma = 0 it is plain Black-Scholes, and a test checks that.

## The portfolio

| Trade | Netting set | Product | Side | Notional (USD) | Strike | DV01 (USD per bp) |
|---|---|---|---|---|---|---|
| A1 | A | 5Y swap | payer | 100mm | 4.74% | +45,114 |
| A2 | A | 10Y swap | receiver | 50mm | 4.92% | -40,055 |
| A3 | A | 2Y swap | payer | 75mm | 4.63% | +14,516 |
| A4 | A | 1Y FX forward | buy EUR | 50mm | 1.111871 | +4,779 |
| A5 | A | 6M SPY call | long | 20mm | 722.29 | +521 |
| B1 | B | 7Y swap | receiver | 80mm | 4.81% | -48,216 |
| B2 | B | 2Y FX forward | sell EUR | 30mm | 1.136117 | -5,482 |

DV01 is the PV change for +1 bp on every zero rate. Key-rate DV01 (triangular bumps):

| | Total | 2Y | 5Y | 10Y | 30Y |
|---|---|---|---|---|---|
| Netting set A | +24,875 | +21,110 | +38,212 | -34,434 | -13 |
| Netting set B | -53,698 | -7,683 | -28,994 | -17,021 | 0 |
| Portfolio | -28,823 | +13,427 | +9,218 | -51,455 | -13 |

Netting set A is close to flat in total but not by maturity: it pays fixed at 2Y and 5Y and
receives at 10Y. That is a curve flattener: it gains if 2Y and 5Y rates rise relative to
10Y. The small 30Y entry comes from the 10Y swap's last
payment at 10.008 years, just past the 10Y key.

At time 0 every trade except A5 is worth 0. A5 is worth $1,052,675.

## Worked example

**A3, the 2Y payer swap ($75mm, K = 4.63%).** The first floating period runs from 0 to
0.2521 years (92 days, tau = 92/360 = 0.25556). P(0, 0.2521) = 0.989105, so

```
L_0 = (1 / 0.989105 - 1) / 0.25556 = 4.310%
```

On 2027-02-23 (t = 0.2521) the bank receives 75mm x 0.25556 x 4.310% = $826,110 and the
next coupon fixes. Value just after the payment, on three paths:

| x(t) | New fixing L_1 | Floating leg | Fixed leg | Payer value |
|---|---|---|---|---|
| +1.00% | 5.418% | 6,990,259 | 6,572,656 | +417,603 |
| 0 | 4.422% | 5,813,071 | 6,636,502 | -823,431 |
| -1.00% | 3.429% | 4,615,508 | 6,701,169 | -2,085,662 |

On the middle path the swap is worth about minus the coupon just received. That is the
payment drop: the floating coupon left the trade's value and became cash.

**A5, the SPY call.** 27,690 shares (20mm / 722.29), strike 722.29, expiry 0.4959 years.
P(0, T) = 0.978409, q = 1.067%, so F = 722.29 e^(-0.01067 x 0.4959) / 0.978409 = 734.33.
The rate terms add 3.54e-6 (V) and 3.14e-5 (cross term) to sigma_eq^2 T = 0.012474, so the
effective vol is 15.883% instead of 15.861%. Price per share 38.017 against 37.973 for
plain Black-Scholes. On the position that is $1,052,675 against $1,051,459, a difference of
$1,217 (0.12%).

## Validation

Base run, 10,000 antithetic paths, 680 dates:

| Check | Result |
|---|---|
| MC time-0 value (mean of discounted pathwise cash flows) vs analytic, each trade | max abs z 1.73 (B2) |
| Value process: E[D(0,t) V(t) + discounted cash flows paid by t] = V(0), every date, each trade | max abs z 2.02 (B2, an FX forward; swaps at most 1.10) |

As with the FX martingale check in `docs/notes/models.md`, z values across dates are
strongly correlated, so the maximum over 680 dates is the number to read.

Unit tests (`tests/test_products.py`, 36 tests):

- A par swap is worth 0 at inception, and `price(0)` on the paths equals `price_t0`.
- Par swap rate equals the CMT yield at 2Y, 3Y, 5Y, 7Y, 10Y (single-curve identity).
- Swap value is linear in the fixed rate; payer = -receiver.
- Finite-difference DV01 matches the analytic zero-rate derivative.
- On a payment date the floating leg is exactly N (1 - P(t, T_end)) on every path.
- FX forward struck at the forward is worth 0; buy = -sell; off-market value N P (F - K).
- Black-Scholes matches the textbook values (Hull, S = 42, K = 40: call 4.76, put 0.81).
- Put-call parity holds on every path at a node and at time 0, to 1e-10.
- The closed-form forward variance matches quadrature; with zero rate vol the option is
  plain Black-Scholes.
- MC time-0 value within 3 SE of analytic for seven trades (on- and off-market,
  forward-starting, calls and puts, long and short).
- Zero-volatility test: with no randomness, D(0, t) V(t) plus discounted cash flows paid
  equals V(0) on every path and date to 0.01 USD per 100mm. This is a noise-free check that
  `price`, `cashflows` and `price_t0` describe the same trade.

## Limitations

- Single curve: one Treasury curve discounts and projects. Real USD swaps are SOFR-based
  and discounted on OIS, and the Treasury-SOFR basis is ignored.
- No seasoned trades, so no historical fixings and no starting mark-to-market.
- No business-day adjustment, no payment lag, no spot lag.
- FX forwards are valued as net cash settlement; the gross exchange of currencies
  (settlement risk) is not modelled.
- The option uses one flat vol (no smile), and the bank holds it long, so it can only add
  exposure.

## Interview questions

**1. Why does your swap exposure profile drop at payment dates, and what happens with
collateral?** The value after a payment excludes the coupon just paid, so the profile falls
by about one coupon at each payment date. With collateral there is a known side effect: the
collateral is set from the value one margin period of risk earlier, before the payment.
If the bank makes a payment inside that window, exposure spikes for a few days. Module 5
has every payment date on the grid so these spikes show up.

**2. How do you value the floating leg between reset dates?** Future coupons together are
worth P(t, T_next) - P(t, T_end) in a single-curve setup, because each coupon is the
forward rate times accrual and those telescope. The coupon already fixed is known on the
path, so it adds (1 + tau L_fix) P(t, T_next) minus the P(t, T_next) that the telescoping
assumed. L_fix must be stored per path at its reset date. Using today's forward instead
would give the wrong value between resets.

**3. Why not plain Black-Scholes for the option?** The simulation has stochastic rates
correlated with SPY. Under the T-forward measure the SPY forward's variance includes the
bond's variance and a covariance term. Plain Black-Scholes at each node would be slightly
inconsistent with the paths, and the martingale test would eventually see it. Here the
difference is 0.02 vol points and $1,217 on a $1.05mm option, so it does not move exposure,
but the consistent formula costs nothing and keeps the validation clean.
