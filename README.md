# ccr-lab: counterparty credit risk engine

A Python engine for the core work of a bank counterparty credit risk team: build a yield
curve from market data, simulate exposure for a portfolio of rates, FX and equity
derivatives, and compute EE, PFE, EEPE and CVA with netting and collateral. Market data is
real (FRED, Yahoo Finance) and frozen in a snapshot so every number can be regenerated.

**Status: Phase 1 in progress.** Done: data layer with data-quality checks, Treasury yield
curve. Next: risk factor models (Hull-White, FX and equity), products, exposure engine,
CVA. This README will carry the full results once Phase 1 is complete.

## Yield curve (valuation date 2026-11-23)

![Treasury curve](reports/figures/curve.png)

Bootstrapped from the 11 Treasury constant maturity yields: bills from their
bond-equivalent yields, 2Y to 30Y as semiannual par bonds, log-linear discount factors.
Every input reprices to within 1e-11 bp. The independent check is a round trip from a known
curve, recovered to 1e-13. Method, worked example and validation:
[docs/notes/curves.md](docs/notes/curves.md).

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

## Data licensing

The snapshot in `data/snapshot/2026-12-06/` commits only public data: Treasury yields and
USD/EUR (Federal Reserve) and SOFR (New York Fed). Two sources are kept out of git:

- **ICE BofA credit spreads** (via FRED). ICE licenses them for internal use only and
  prohibits redistribution.
- **SPY prices** (Yahoo Finance via yfinance). Yahoo's terms do not allow redistribution.

`make data` downloads them into a new local snapshot. The manifest stores their SHA-256
hashes, so a local copy can be checked against the one used for the published results.
Without them, the tests and the curve still run: one test that needs them is skipped.

The MIT license in `LICENSE` covers the code. The data belongs to its sources and is used
under their own terms.

## Repository layout

```
config/        run configuration (series registry, data-quality thresholds, curve settings)
data/snapshot/ frozen market data with a hashed manifest
sql/           report queries run against DuckDB
src/ccr/       data/ (fetch, snapshot, quality, store), curves/ (bootstrap, curve, risk)
tests/         pytest suite
reports/       generated figures and tables
docs/notes/    plain-English notes per module
```
