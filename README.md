# ccr-lab: counterparty credit risk engine

A Python engine for the core work of a bank counterparty credit risk team: build a yield
curve from market data, simulate exposure for a portfolio of rates, FX and equity
derivatives, and compute EE, PFE, EEPE and CVA with netting and collateral. Market data is
real (FRED, Yahoo Finance) and frozen in a snapshot so every number can be regenerated.

**Status: Phase 1 in progress.** Done: data layer with data-quality checks, Treasury yield
curve, risk factor models (Hull-White, FX, equity), products, exposure engine with netting
and collateral. Next: CVA.
This README will carry the full results once Phase 1 is complete.

## Yield curve (valuation date 2026-11-23)

![Treasury curve](reports/figures/curve.png)

Bootstrapped from the 11 Treasury constant maturity yields: bills from their
bond-equivalent yields, 2Y to 30Y as semiannual par bonds, log-linear discount factors.
Every input reprices to within 1e-11 bp. The independent check is a round trip from a known
curve, recovered to 1e-13. Method, worked example and validation:
[docs/notes/curves.md](docs/notes/curves.md).

## Risk factor models

![Simulated risk factors](reports/figures/risk_factors.png)

USD rates follow Hull-White one factor, fitted exactly to the Treasury curve and simulated
with an exact Gaussian step for the short rate and its integral, so bond prices and
pathwise discount factors carry no discretization error. EUR/USD and SPY follow
correlated GBMs under the USD risk-neutral measure. Volatilities and correlations are
calibrated to 3 years of daily history (real-world, the standard for PFE):

- Hull-White a = 0.0229, sigma = 93.7 bp, fitted to zero-rate vols from 2Y to 10Y (RMSE
  1.6 bp). Bills are left out because their low vol would force a < 0.
- EUR/USD vol 6.6%, SPY vol 15.9%; rates/FX correlation -0.32.
- Martingale tests on 10,000 antithetic paths: discounted bonds within 1.21 standard
  errors over 2,291 checks; discounted FX and SPY within 2.58 and 2.14 over 679 dates
  each, and within 2.15 and 1.92 when pooled over 20 more seeds (200,000 paths).

Simulating 10,000 paths on 680 dates takes about 0.5 seconds. Formulas, calibration table,
worked example and limitations: [docs/notes/models.md](docs/notes/models.md).

## Products and portfolio

Interest rate swaps, EUR/USD forwards and SPY options, each priced in closed form on every
path and date, with an analytic time-0 value. Two netting sets
([config/portfolio.yaml](config/portfolio.yaml)), all trades new on the valuation date and
struck at market:

| Netting set | Trades | DV01 (USD per bp) |
|---|---|---|
| A: hedge fund, two-way VM CSA | 5Y payer $100mm, 10Y receiver $50mm, 2Y payer $75mm, 1Y EUR/USD forward $50mm, 6M SPY calls $20mm | +24,875 |
| B: corporate, no CSA | 7Y receiver $80mm, 2Y EUR/USD forward $30mm | -53,698 |

Checks: every trade's Monte Carlo time-0 value is within 1.73 standard errors of its
analytic value; par swap rates equal the CMT yields the curve reprices (a single-curve
identity, tested to 1e-12); with volatility set to zero, pathwise values and cash flows
reproduce the time-0 value to 0.01 USD per 100mm on every date. Details, key-rate DV01 and
a worked example: [docs/notes/products.md](docs/notes/products.md).

## Exposure

![Exposure profiles](reports/figures/exposure_profiles.png)

10,000 paths, weekly dates to the last cash flow plus every payment date. Netting set A has
a two-way VM CSA (H = 0, MTA = $250k, MPoR = 10 business days, classical model); B has
none. USD:

| Netting set | Basis | EPE | EEPE | Peak PFE 97.5% |
|---|---|---|---|---|
| A | uncollateralized | 920,785 | 1,359,467 | 8,478,929 |
| A | collateralized | 301,737 | 650,259 | 7,099,913 |
| B | uncollateralized | 1,330,370 | 1,441,893 | 10,473,581 |

Collateral cuts A's EPE by 67% but its peak PFE by only 16%. The collateralized peak is a
payment spike: the 1Y FX forward settles inside the MPoR while collateral still reflects
the value before it. Netting benefit: 71.9% for A, 23.5% for B. The EPE standard error falls as
1/sqrt(N) (0.75% of EPE at 10,000 paths). Method, grid test against a daily grid,
collateral decomposition and convergence table:
[docs/notes/exposure.md](docs/notes/exposure.md).

## Market inputs (2026-11-23)

The engine reads its derived inputs from
[config/market_params_2026-11-23.yaml](config/market_params_2026-11-23.yaml). Each value
carries its source, as-of date and the SHA-256 of the raw file it came from. The two
counterparty credit spreads, used as CDS proxies for CVA:

| Counterparty | Spread | Series |
|---|---|---|
| A (hedge fund) | 1.20% | ICE BofA BBB US Corporate Index Option-Adjusted Spread (BAMLC0A4CBBB), via FRED, 2026-11-23 |
| B (corporate) | 0.80% | ICE BofA Single-A US Corporate Index Option-Adjusted Spread (BAMLC0A3CA), via FRED, 2026-11-23 |

## Data and data quality

16 FRED series and SPY from 2010, stored in DuckDB with `raw_*` and `clean_*` tables.
Checks for missing business days (per-source holiday calendars), stale values, robust
outliers (median and MAD), out-of-range values, stale feeds and curve inversions. On the
snapshot: 0 errors, 485 warnings, 1,282 informational flags, each explained in
[docs/notes/data.md](docs/notes/data.md).

## How to run

```bash
make install   # create .venv with pinned dependencies (Python 3.11+)
make data      # download licensed series locally (see below); needs internet
make all       # lint, tests, and every stage from the snapshot
```

`make data` is optional: `make all` runs from the committed snapshot and the committed
market parameters file. With the licensed files present, `make calibrate` regenerates
that file, byte for byte.

## Data licensing

The snapshot in `data/snapshot/2026-12-06/` commits only public data: Treasury yields and
USD/EUR (Federal Reserve) and SOFR (New York Fed). Two sources are kept out of git:

- **ICE BofA credit spreads** (via FRED). ICE licenses them for internal use only and
  prohibits redistribution.
- **SPY prices** (Yahoo Finance via yfinance). Yahoo's terms do not allow redistribution.

`make data` downloads them into a new local snapshot. The manifest stores their SHA-256
hashes, so a local copy can be checked against the one used for the published results.
Only derived values (the two spreads on the valuation date, SPY spot, vols, correlations)
are committed, in the market parameters file above. No spread or price history is in git.
Without the licensed files every stage still runs; the two tests that recompute values from
them are skipped.

The MIT license in `LICENSE` covers the code. The data belongs to its sources and is used
under their own terms.

## Repository layout

```
config/        run configuration and the market parameters file
data/snapshot/ frozen market data with a hashed manifest
sql/           report queries run against DuckDB
src/ccr/       data/ (fetch, snapshot, quality, store), curves/ (bootstrap, curve, risk),
               models/ (Hull-White, scenario simulation, calibration, market parameters),
               products/ (swap, FX forward, equity option, portfolio),
               exposure/ (netting, metrics), collateral/ (CSA, MPoR)
tests/         pytest suite
reports/       generated figures and tables
docs/notes/    plain-English notes per module
```
