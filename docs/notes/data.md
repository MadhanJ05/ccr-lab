# Data layer and data quality

Code: `src/ccr/data/`. Config: `data`, `calendars` and `data_quality` in `config/base.yaml`.
SQL: `sql/dq_exceptions_by_series.sql`, `sql/dq_exceptions_recent.sql`.

## What it does

1. **Fetch** (`python -m ccr fetch`, needs internet). Downloads 16 FRED series and SPY
   from Yahoo Finance, starting 2010-01-01.
2. **Snapshot.** Writes the raw data to `data/snapshot/<download date>/` as long CSVs
   (`date, series_id, value`) plus `manifest.json`. The manifest records each file's
   SHA-256 hash, the date coverage of each series, the source URL and the latest date on
   which every valuation input is available. Every later step reads the snapshot, never
   the internet, so results are reproducible offline. A modified file fails the hash check.
3. **Load** (`python -m ccr load`). Reads the snapshot into DuckDB (`data/ccr.duckdb`):
   `raw_market` (as downloaded), `dq_exceptions`, `clean_market` and `series_meta`.
4. **Report.** SQL in `sql/` summarizes exceptions by series and check.

## Sources

| Series | What | Source | Coverage in snapshot |
|---|---|---|---|
| DGS1MO ... DGS30 | Treasury constant maturity yields, 11 tenors | FRED (H.15) | 2010 to 2026-12-03 |
| SOFR | Secured overnight financing rate | FRED (NY Fed) | 2018-04-03 to 2026-12-03 |
| DEXUSEU | USD per EUR, noon buying rate | FRED (H.10) | 2010 to 2026-11-23 |
| BAMLC0A3CA, BAMLC0A4CBBB, BAMLH0A0HYM2 | ICE BofA OAS: A, BBB, high yield | FRED | 2023-12-05 to 2026-12-03 |
| SPY, SPY_ADJ | SPY close and dividend-adjusted close | Yahoo via yfinance | 2010 to 2026-12-04 |

Findings worth knowing:

- **FRED only carries 3 years of ICE BofA history.** The spread series start on
  2023-12-05. This is enough for the valuation-date CVA spread. It is not enough for a
  long spread history (for example, a spread-based backtest).
- **H.10 FX is published weekly, about a week late.** On the download date (2026-12-06)
  the last EUR/USD value is 2026-11-23, while yields run to 2026-12-03. The valuation date
  is the latest date on which every input exists, so it is **2026-11-23**.
- **ICE and Yahoo data are licensed and stay out of git.** ICE allows internal use only
  and Yahoo's terms do not allow redistribution. Their rows go to `ice.csv` and
  `yahoo.csv`, which are gitignored. The manifest keeps their hashes. A clone without
  them can still run the data checks and the curve; anything needing them says so.
- **Yahoo adjusted closes change after the fact** when a new dividend is paid. The
  snapshot freezes them.
- FRED rejected one custom User-Agent string over HTTP/2 during setup. The fetcher uses
  Python's `urllib` (HTTP/1.1), which worked with every User-Agent tried.

## Data-quality checks

Each check runs on one series and writes rows to `dq_exceptions`
(`series_id, date, check, severity, value, detail`).

| Check | Severity | Rule |
|---|---|---|
| `duplicate_date` | error | a date appears more than once |
| `out_of_range` | error | value outside hard bounds (yields in [-1%, 20%], EUR/USD in [0.7, 1.8], ...) |
| `missing_business_day` | warning | an expected business day has no value |
| `stale_value` | warning | value unchanged for 5 or more consecutive observations |
| `outlier_change` | warning | daily change more than 10 MADs from its trailing median |
| `stale_feed` | warning | last value older than the allowed lag at snapshot time |
| `curve_inversion` | info | 10Y below 3M, or 10Y below 2Y |

**Errors** remove the value from `clean_market`. **Warnings and info flags** are reported
but the value stays. A 25 bp jump in SOFR on a Fed decision day is a real move, not bad
data, so the check should flag it for review but not delete it.

### Expected business days

"Missing" needs a calendar. I checked the gaps in each source against holiday rules and
used the rule that explains them:

- Treasury yields, SOFR and ICE spreads (`us_bond`): federal holidays plus Good Friday.
- H.10 FX (`fed`): federal holidays only. It is published on Good Friday.
- SPY (`nyse`): NYSE holidays (open on Columbus Day and Veterans Day).
- One-off closures from config: Hurricane Sandy (2012-10-29/30) and two national days of
  mourning (2018-12-05, 2025-01-09).

With these rules the only missing days left are 8 dates in EUR/USD (for example
2018-12-24 and 2021-01-20, inauguration day). These are real gaps in the H.10 release. The
data is correct to flag them.

### Outlier score

For daily change c_t (difference for yields and spreads, log return for prices):

```
score_t = |c_t - median(c over the previous 252 days)| / max(MAD over the previous 252 days, floor)
MAD = median(|c - median(c)|)
```

The window ends the day before, so a jump cannot hide itself by moving its own median.
The floor (0.5 bp for yields, 5 bp for log returns) stops flat periods, like bill yields
stuck at 0.01% in 2021, from producing infinite scores. A threshold of 10 MADs is about
6.7 standard deviations if changes were normal.

## Worked example

SOFR on 2026-09-17 (from the snapshot):

- SOFR moved from 3.62% to 3.85%, so c = +0.23 pp.
- Over the previous 252 days the median daily change was 0.00 pp and the MAD was 0.015 pp
  (SOFR moves by 1 or 2 bp on a normal day).
- score = |0.23 - 0.00| / max(0.015, 0.005) = 15.3, above 10, so it is flagged.
- It is a warning, so 3.85% stays in the clean data. SOFR then stays at 3.85% the next
  day, so this is a level shift, not a one-day bad print. A reviewer would check it against
  the FOMC calendar and close the exception.

## Results on the committed snapshot

66,119 raw rows. 2,305 are FRED missing markers (`.` on holidays). 63,814 clean rows.
1,767 exceptions: 0 errors, 485 warnings, 1,282 info.

- 291 outlier warnings. Most are short rates during the 2022 hiking cycle (bills moved
  10 to 25 bp in a day while their trailing MAD was 1 to 2 bp), SOFR policy and quarter-end
  moves, and equity sell-offs (August 2011, February 2018, March 2020, April 2025).
- 186 stale warnings. Most are short bill yields at the zero lower bound (mostly 2010 to
  2015), SOFR in the weeks between policy moves, and ICE spreads quoted to 1 bp. A rate
  quoted to 1 bp that genuinely did not move is not bad data.
- 8 missing-day warnings, all EUR/USD, described above.
- 1,282 info flags: the 2s10s and 3m10y inversions of 2019 and 2022 to 2025.
- In the quarter before the valuation date there are only 2 warnings: the SOFR move above
  and a 12 bp jump in the 6M bill on 2026-11-10.

## Interview questions

**Why not fix or drop outliers automatically?**
Most large moves in rates are real (Fed decisions, quarter ends, March 2020). Dropping
them would make the history calmer than the market was, which understates volatility
and therefore PFE. The check flags them for a person to review. Only values that cannot
be right (out of range, duplicate dates) are removed automatically.

**Why use the median and MAD instead of the mean and standard deviation?**
Daily changes have fat tails. One extreme day inflates the standard deviation and hides
the next extreme day. The median and MAD barely move when one point is extreme, so the
score stays sensitive. The window also excludes the current day for the same reason.

**How do you choose the valuation date, and what if an input is late?**
The valuation date is the latest date on which every required series has a clean value.
Here the weekly FX release sets it to 2026-11-23. The alternative is to carry the last FX
value forward to a later date, which mixes dates across inputs. That is worse for a risk
number than using a slightly older but consistent date. The `stale_feed` check catches a
feed that stopped, as opposed to one that is just weekly.
