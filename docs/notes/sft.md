# Securities financing: repo and securities lending

Code: `src/ccr/collateral/sft.py`, stage `stage_sft` in `src/ccr/pipeline.py`. Config: `sft`
in `config/base.yaml`. Outputs: `reports/tables/sft_summary.csv`, `sft_profiles.csv`,
`sft_sweeps.csv`, DuckDB tables `sft_summary` and `sft_sweeps`, figure
`reports/figures/sft.png`.

## What it computes

Exposure of three securities financing transactions (SFTs), each its own netting set, plus
one netted contrast. The bank is the lender in all three.

| SFT | Bank lends | Bank holds as collateral | Terms |
|---|---|---|---|
| S1, securities lending | $100mm of SPY | cash | 102% of the SPY value |
| S2, reverse repo | $100mm cash | 10Y Treasury note | 2% haircut: collateral = cash / 0.98 |
| S3, securities lending | $100mm of SPY | 10Y Treasury note | 102% of the SPY value |
| S1+S2 | both under one master netting agreement | | contrast |

For each: EE and PFE profiles over one year, EPE, EEPE, peak PFE at 97.5% and 99%, and the
Basel comprehensive-approach exposure E* as a regulatory benchmark. Then sweeps that change
one input at a time: haircut, collateral level, collateral maturity (its volatility), SPY
volatility, the correlation between the lent security and the collateral, and the MPoR.

## Method

### Classical MPoR with two moving legs

Both legs are remargined daily until the counterparty defaults. The bank then needs the
margin period of risk M to close out: it buys back the lent security (or recovers the cash)
and sells the collateral. During the MPoR the collateral quantity is frozen. With N the
amount lent at t = 0, u_L and u_C the unit values of the lent asset and the collateral (1
at t = 0), and m the collateral value per USD lent:

    owed(t) = N u_L(t)
    q       = m owed(t - M) / u_C(t - M)        units of collateral after the last margin call
    held(t) = q u_C(t)
    E(t)    = max(owed(t) - held(t), 0)

So E(t) is positive when the lent asset outperforms the collateral by more than the margin
buffer over the MPoR. A repo haircut h means the bank lends (1 - h) of the collateral value,
so m = 1 / (1 - h). Margining is two-way (excess collateral goes back), with no threshold
and no MTA. Before t = M the last margin call is the trade date. The MPoR is 5 business
days, the CRE22.57 minimum holding period for repo-style transactions, converted to 7
calendar days as in `csa.py`.

### Assets on the paths

The same Hull-White, SPY and correlation model as Phase 1, on a weekly grid to one year
plus every t - MPoR and the two coupon dates.

- **Cash** accrues at the simulated overnight rate: u(t) = 1 / D(0, t), the bank account.
  So the repo rate is the Treasury short rate.
- **SPY** is the simulated ex-dividend price. Dividends the borrower owes during the MPoR
  (about 0.02% of the position per week) are ignored.
- **Treasury notes** are new par semiannual notes on the valuation-date curve (the 10Y
  coupon is 4.92%, equal to the 10Y CMT yield). Each path reprices the remaining coupons
  with Hull-White zero-coupon bonds.

**Coupons inside the MPoR.** Before default, the bank passes coupons on the collateral back
to the counterparty. After default it keeps them, so a coupon paid inside the MPoR is added
back to the collateral value, plus the overnight interest it earns until t. Without the
add-back each coupon date (2.46% of face) shows a false exposure spike larger than the
2% haircut. Without the interest, the model leaves a residue of about $2,500 at 100%
collateral and zero volatility. A test caught that residue; with the interest the
zero-volatility exposure is zero to 1e-12 of notional.

### Basel comprehensive approach benchmark

For one SFT (CRE22.46):

    E* = max{0, E (1 + He) - C (1 - Hc - Hfx)}

E is the value lent, C the collateral value, He and Hc the supervisory haircuts, Hfx the
currency mismatch haircut (8%, CRE22.52; 0 here because everything is in USD).

For SFTs under one master netting agreement (CRE22.65):

    E* = max{0, sum E_i - sum C_j + 0.4 net + 0.6 gross / sqrt(N) + sum E_fx H_fx}
    net   = |sum_s E_s H_s|
    gross = sum_s E_s |H_s|

over security issues s, with E_s the net value of issue s, H_s positive when the bank is a
net lender of s and negative when it is a net holder, and N the number of issues with E_s
at least a tenth of the largest. Cash is not a security issue. For one trade with one
security the two formulas agree (a test checks it).

Supervisory haircuts, 10-business-day basis (CRE22.49, jurisdictions that use external
ratings):

| Asset | Haircut | Source |
|---|---|---|
| Sovereign debt rated AAA to AA-, residual maturity up to 1Y / 1-3Y / 3-5Y / 5-10Y / over 10Y | 0.5% / 2% / 2% / 4% / 4% | CRE22.49, Sovereigns column |
| Main index equities | 20% | CRE22.49 |
| Cash in the same currency | 0% | CRE22.49 |

SPY is a fund. CRE22.49 gives a fund the highest haircut of anything it can hold, or a
look-through. SPY holds only S&P 500 stocks, which are main index equities, so it gets 20%.
US Treasuries are in the AAA to AA- band.

Holding period scaling (CRE22.59): H = H10 sqrt((NR + TM - 1) / 10), with NR the days
between remargining (1, daily) and TM the minimum holding period, 5 business days for
repo-style transactions (CRE22.57). CRE22.56 defines repo-style as repo and reverse repo
plus securities lending and borrowing, so all three SFTs qualify. The scaling factor is
sqrt(0.5): SPY 14.14%, the 10Y note 2.83%.

Sources: the BIS Basel Framework chapter CRE22, version effective 1 January 2023. The
formulas in CRE22.46, CRE22.59 and CRE22.65 are printed as images; the symbol definitions
used here are from the text of those paragraphs.

## Worked example

S1 on one date, with SPY's 2.20% weekly volatility (15.86% a year times sqrt(7/365)) and
dividend yield q = 1.07%.

1. Last margin call: SPY position worth $100mm, cash collateral $102mm.
2. Default. Over the 7-day MPoR SPY rises 3%; cash earns about 4.2% x 7/365 = 0.08%.
3. Owed $103.0mm, held $102.08mm: exposure $0.92mm.

Expected exposure is a call option on the MPoR return R = u_L(t) / u_L(t - M), struck at the
margin:

    EE = N E[max(e^{-q tau} R' - m, 0)] = N Black(F = e^{-q tau}, K = m, vol = 2.20%)

with R' the driftless part of R. Here F = 0.99980, K = 1.02, d1 = -0.900, d2 = -0.922, so
Black = 0.99980 x 0.1841 - 1.02 x 0.1783 = 0.00218, and EE = $218k at the start of the year. A
shortfall happens on 17.8% of paths (N(d2)). The simulated EPE is $221,899: the extra
comes from SPY's drift, which raises the position value over the year. A test checks the
Monte Carlo EE against this closed form at every date (deterministic rates).

E* for S1: 100 x (1 + 0.1414) - 102 = $12.14mm.

## Results (base run, 10,000 paths, valuation date 2026-11-23)

| | S1 SPY vs cash | S2 cash vs 10Y note | S3 SPY vs 10Y note | S1+S2 netted |
|---|---|---|---|---|
| EPE (SE) | 221,899 (860) | 3,788 (66) | 290,908 (1,039) | 54,049 (449) |
| EEPE | 230,370 | 5,916 | 303,010 | 59,805 |
| Peak PFE 97.5% | 2,574,246 | 0 | 3,102,222 | 1,012,668 |
| Peak PFE 99% | 3,518,448 | 192,148 | 4,083,711 | 1,944,111 |
| Basel E* | 12,142,136 | 845,334 | 15,027,131 | 7,686,068 |
| 1.4 x EEPE | 322,518 | 8,283 | 424,213 | 83,726 |

Sweeps (EPE, USD, base in bold):

| Input | Values | EPE |
|---|---|---|
| S2 repo haircut | 0% / 1% / **2%** / 3% / 4% / 6% | 364,418 / 59,749 / **3,788** / 88 / 0 / 0 |
| S1 cash collateral | 100% / **102%** / 105% / 110% | 881,606 / **221,899** / 10,160 / 3 |
| S2 collateral maturity | 2Y / 5Y / **10Y** / 30Y | 0 / 6 / **3,788** / 65,404 |
| S1 SPY vol | 7.9% / **15.9%** / 23.8% / 31.7% | 15,279 / **221,899** / 564,202 / 956,661 |
| S3 SPY-note correlation | +0.90 / +0.30 / 0.00 / **-0.09** / -0.30 / -0.90 | 56,398 / 198,277 / 270,469 / **290,872** / 340,223 / 472,555 |
| MPoR 5 / 10 / 20 days | S1 / S2 / S3 | 221,899 / 490,997 / 913,636; 3,788 / 29,591 / 113,100; 290,908 / 607,024 / 1,091,615 |

The correlation row shows the simulated correlation of SPY and note returns over the MPoR
(-0.90 to +0.90). The input is rho(rates, SPY); a rate rise lowers the note price, so the
SPY-note correlation is minus the input.

## What the numbers say

**The margin buffer against the weekly volatility decides everything.** Weekly return
volatility on the paths: SPY 2.20%, 30Y note 1.51%, 10Y note 0.89%, 5Y note 0.50%, 2Y note
0.19%. S1's 2% buffer is 0.9 standard deviations of SPY, so 18% of paths are short at
close-out. S2's 2% haircut is 2.2 standard deviations of the 10Y note, so PFE at 97.5% is
zero and EPE is $3,788. Each extra 1% of haircut on the 10Y note cuts EPE by a factor of 6
to 43. On 2Y and 5Y notes the same 2% haircut leaves essentially no exposure; on the 30Y
bond EPE is $65k.

**Correlation between lent asset and collateral.** In S3 the shortfall is the SPY return
minus the note return, with variance s_SPY^2 + s_note^2 - 2 rho s_SPY s_note. At the
calibrated rho(rates, SPY) = +0.09 the SPY-note correlation is slightly negative, so S3
(291k) is riskier than S1 with cash (222k). A collateral that moves with the lent security
protects: at +0.90 EPE is $56k. A collateral that moves against it hurts: $473k at -0.90.

**MPoR scales faster than the square root.** With 100% collateral, S1's EPE grows by 1.40
and 1.95 for 2x and 4x the MPoR, the square-root rule. With the 2% buffer it grows by 2.2
and 4.1: exposure is an out-of-the-money option on the MPoR move, and a longer MPoR pushes
it toward the money. For S2, deeper out of the money, the growth is 7.8x and 30x.

**Netting S1 with S2 cuts EPE by 76%.** Each trade holds about $2mm of excess collateral.
Under one netting agreement S2's excess also covers S1's shortfall, so the buffer against
SPY roughly doubles to 1.8 standard deviations. CRE22.65 recognises less: E* falls 41%,
because it nets only the haircut terms partly (0.4 on net, 0.6 on gross over sqrt(N)).
Netting across a securities lending and a repo agreement needs a cross-product master
agreement; most banks have separate GMSLA and GMRA netting sets.

**Basel E* is 3.5x to 4.4x the model's peak 99% PFE.** A 20% 10-day haircut on main index
equities implies an annual volatility of about 43% at 99% (0.20 / (2.33 sqrt(10/252))),
almost three times SPY's calibrated 15.9%. The supervisory haircuts are calibrated to
stressed markets and add no diversification for a single trade. Against an internal-model
style EAD (1.4 x EEPE, CRE53) the gap is larger still: $12.1mm vs $0.32mm for S1. That gap
is why banks with internal model approval use it for SFTs.

## Validation

`tests/test_sft.py`, 32 tests:

- Zero volatility with collateral of 100% or more gives zero exposure for all three asset
  pairs and MPoRs of 5, 10 and 20 days (to 1e-12 of notional).
- Zero volatility with 98% collateral gives the exact deterministic shortfall,
  N / P(0,t) (e^{-q t} - m e^{-q (t - M)}).
- Coupon add-back: dropping coupon income creates spikes of N (c/2 - h) after each coupon
  date; with it, none.
- SPY against cash with deterministic rates matches the Black closed form above at every
  date (max |z| under 4 with 40,000 paths) and on average within 1%.
- The 10Y note prices at par at t = 0 and E[D(0,t) note(t)] equals the remaining coupons
  priced on the t = 0 curve, within 4 standard errors.
- EPE rises with SPY vol, with MPoR (all three SFTs) and with collateral maturity, and
  falls with haircut, cash collateral level and SPY-note correlation.
- Netting two SFTs never increases exposure on any path.
- CRE22.49 haircuts for every bucket used, CRE22.59 scaling at 5, 10 and 20 days, E* for
  S1, S2 and S3 by hand, CRE22.65 for S1+S2 by hand and equal to CRE22.46 for
  single-security trades.
- Trade-term sweeps reproduce the base EPE exactly at the base point (same paths).

## Limitations

- A one-year horizon with constant terms: open or rolled trades, no maturity, no recall.
- Classical MPoR: collateral frozen for the whole MPoR, no partial deliveries, MTA 0.
- Repo rate = simulated Treasury short rate. No repo specialness, no GC-to-SOFR basis.
- The notes are priced on the Treasury curve: no on-the-run premium, no bid-ask or
  liquidation cost at close-out. A liquidation cost would act like a smaller haircut.
- No wrong-way risk between the counterparty and the collateral (small for Treasuries,
  material for equity collateral posted by an equity fund).
- SPY dividends during the MPoR ignored (about 0.02% of the position).
- Exposure only. No CVA for the SFT netting sets.
- The netted contrast assumes a cross-product netting agreement.

## Interview questions

**1. Why does a 2% haircut on a 10Y note leave almost no exposure, while 102% cash against
SPY leaves $222k?** Compare the buffer with the move over the MPoR. The 10Y note moves 0.89%
a week, so 2% is 2.2 standard deviations and a shortfall needs a rare rate jump. SPY moves
2.20% a week, so a 2% buffer is 0.9 standard deviations and 18% of paths end short.
Haircuts should scale with the collateral's (and the lent asset's) volatility over the
close-out period, which is what the supervisory table does by maturity and asset class.

**2. Why does EPE grow faster than the square root of the MPoR?** Exposure is
E[max(owed - held, 0)], a call on the MPoR return struck at the margin buffer. With no
buffer (100% collateral) it is at the money and scales as sqrt(MPoR): 1.40 and 1.95 here.
With a buffer the option is out of the money, and a longer MPoR raises both the volatility
and the chance of finishing in the money: 2.2 and 4.1 for S1. Doubling the MPoR is worse
than the square-root rule suggests for well-collateralized trades.

**3. Basel E* for S1 is $12.1mm and the model's 99% PFE is $3.5mm. Which is right?** They
answer different questions. E* is a standardized capital measure: a fixed 20% 10-day
equity haircut (scaled to 5 days) that implies about 43% annual volatility, set for
stressed markets, and it needs no model. The PFE uses 15.9% volatility from the last three
years. A bank would check its model with a stressed calibration (the 2020 or 2008 window)
before arguing for a lower number, and an internal model needs supervisory approval.
Under that approval the EAD would be 1.4 x EEPE = $0.32mm.
