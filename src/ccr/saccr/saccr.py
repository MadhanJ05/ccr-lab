"""SA-CCR exposure at default for interest rate, FX and equity derivatives.

Basel Framework CRE52 (version in force from 1 January 2023), with the US rule
(12 CFR 217.132(c)) where it differs. Paragraph numbers refer to CRE52.

    EAD  = alpha (RC + PFE), alpha = 1.4                                    CRE52.1
    RC   = max{V - C; 0}                                    unmargined      CRE52.10
    RC   = max{V - C; TH + MTA - NICA; 0}                   margined        CRE52.18
    PFE  = multiplier * AddOn_aggregate                                     CRE52.20
    multiplier = min{1; F + (1 - F) exp((V - C) / (2 (1 - F) AddOn_aggregate))}, F = 5%
                                                                            CRE52.23
    AddOn_aggregate = sum of the asset class add-ons                        CRE52.25

Trade level (CRE52.30): effective notional D_i = d_i * MF_i * delta_i, with

    d_i   IR: notional * SD_i, SD_i = (exp(-0.05 S_i) - exp(-0.05 E_i)) / 0.05, floored at
          10 business days                                                  CRE52.34
          FX: foreign currency leg in USD                                   CRE52.35
          equity: price of one unit times the number of units               CRE52.36
    MF_i  unmargined: sqrt(min{M_i; 1 year} / 1 year), M_i floored at 10 business days
                                                                            CRE52.48
          margined: 1.5 sqrt(MPOR_i / 1 year), MPOR floored at 10 business days for
          daily margining (9 + N for remargining every N days)              CRE52.50, 52.52
    delta +1 long, -1 short in the primary risk factor                      CRE52.39
          options: +-Phi(+-(ln(P/K) + 0.5 sigma^2 T) / (sigma sqrt T))     CRE52.40

Asset class add-ons:

    IR      per currency, maturity buckets E < 1, 1 to 5, > 5 years; EN_HS =
            sqrt(D1^2 + D2^2 + D3^2 + 1.4 D1 D2 + 1.4 D2 D3 + 0.6 D1 D3); AddOn = 0.5% EN_HS
                                                                            CRE52.57
    FX      per currency pair, AddOn = 4% |sum D_i|                         CRE52.59
    equity  per entity AddOn_e = SF EN_e (index 20%, single name 32%);
            AddOn = sqrt((sum rho AddOn_e)^2 + sum (1 - rho^2) AddOn_e^2), rho index 80%,
            single name 50%                                                 CRE52.66
    Supervisory factors, correlations and option volatilities (IR 50%, FX 15%, equity
    index 75%, single name 120%) from Table 2, CRE52.72.

Times are in years. Business-day floors use 250 business days a year (CRE52.49, 52.53).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

AssetClass = Literal["IR", "FX", "EQ"]

ALPHA = 1.4  # CRE52.1
MULTIPLIER_FLOOR = 0.05  # CRE52.23
BUSINESS_DAYS_PER_YEAR = 250.0  # CRE52.49, CRE52.53
FLOOR_YEARS = 10.0 / BUSINESS_DAYS_PER_YEAR  # 10 business days (CRE52.34, CRE52.48)
SD_RATE = 0.05  # CRE52.34

# CRE52.72, Table 2: supervisory factor, correlation, supervisory option volatility
SUPERVISORY = {
    "IR": {"sf": 0.005, "rho": None, "vol": 0.50},
    "FX": {"sf": 0.04, "rho": None, "vol": 0.15},
    "EQ_index": {"sf": 0.20, "rho": 0.80, "vol": 0.75},
    "EQ_single": {"sf": 0.32, "rho": 0.50, "vol": 1.20},
}
IR_BUCKET_CORR = {(1, 2): 1.4, (2, 3): 1.4, (1, 3): 0.6}  # CRE52.57 step 5 (cross terms)


def supervisory_duration(start: float, end: float) -> float:
    """SD = (exp(-0.05 S) - exp(-0.05 E)) / 0.05, S set to 0 once started, floored at 10
    business days (CRE52.34)."""
    s = max(start, 0.0)
    sd = (np.exp(-SD_RATE * s) - np.exp(-SD_RATE * end)) / SD_RATE
    return float(max(sd, FLOOR_YEARS))


def maturity_factor_unmargined(maturity: float) -> float:
    """sqrt(min{M; 1} / 1) with M floored at 10 business days (CRE52.48, CRE52.49)."""
    m = max(maturity, FLOOR_YEARS)
    return float(np.sqrt(min(m, 1.0)))


def mpor_floor_business_days(remargin_days: float = 1.0, large_or_illiquid: bool = False) -> float:
    """CRE52.50-52.51: 10 business days for daily margining, 9 + N for remargining every
    N days, 20 for netting sets over 5,000 trades or with illiquid collateral."""
    floor = 10.0 if remargin_days <= 1 else 9.0 + remargin_days
    return max(floor, 20.0) if large_or_illiquid else floor


def maturity_factor_margined(mpor_business_days: float) -> float:
    """1.5 sqrt(MPOR / 1 year), MPOR in business days over 250 (CRE52.52, CRE52.53)."""
    return float(1.5 * np.sqrt(mpor_business_days / BUSINESS_DAYS_PER_YEAR))


def supervisory_delta_option(
    price: float, strike: float, expiry: float, vol: float, option: str, bought: bool
) -> float:
    """CRE52.40: bought call +Phi(d), sold call -Phi(d), bought put -Phi(-d), sold put
    +Phi(-d), with d = (ln(P/K) + 0.5 sigma^2 T) / (sigma sqrt(T))."""
    if price <= 0 or strike <= 0:
        raise ValueError("P and K must be positive (CRE52.40 FAQ2 shifts them otherwise)")
    t = max(expiry, 0.0)
    d = (
        (np.log(price / strike) + 0.5 * vol**2 * t) / (vol * np.sqrt(t))
        if t > 0
        else (np.inf if price >= strike else -np.inf)
    )
    if option == "call":
        delta = norm.cdf(d)
    elif option == "put":
        delta = -norm.cdf(-d)
    else:
        raise ValueError(f"option must be call or put, got {option!r}")
    return float(delta if bought else -delta)


def ir_bucket(end: float) -> int:
    """CRE52.57 step 3: E < 1 year bucket 1, 1 to 5 years bucket 2, over 5 years bucket 3."""
    if end < 1.0:
        return 1
    return 2 if end <= 5.0 else 3


@dataclass(frozen=True)
class SACCRTrade:
    """One derivative in SA-CCR terms. Money in USD, times in years.

    ``notional``: IR trade notional; FX foreign currency leg at spot; equity price times
    units. ``maturity`` is M_i; ``start`` and ``end`` are S_i and E_i (IR only).
    """

    trade_id: str
    asset_class: AssetClass
    hedging_set: str  # IR: currency; FX: currency pair; EQ: reference entity
    notional: float
    delta: float
    maturity: float
    start: float = 0.0
    end: float = 0.0
    equity_index: bool = True
    bucket_override: int | None = None  # for the bucket-convention variant only

    @property
    def supervisory_key(self) -> str:
        if self.asset_class == "EQ":
            return "EQ_index" if self.equity_index else "EQ_single"
        return self.asset_class

    @property
    def sf(self) -> float:
        return SUPERVISORY[self.supervisory_key]["sf"]

    @property
    def sd(self) -> float:
        return supervisory_duration(self.start, self.end) if self.asset_class == "IR" else 1.0

    @property
    def adjusted_notional(self) -> float:
        return self.notional * self.sd

    @property
    def bucket(self) -> int | None:
        if self.asset_class != "IR":
            return None
        return self.bucket_override or ir_bucket(self.end)

    def effective_notional(self, mf: float) -> float:
        return self.adjusted_notional * mf * self.delta


@dataclass(frozen=True)
class MarginTerms:
    """Variation margin agreement inputs for SA-CCR. Money in USD."""

    threshold: float
    mta: float
    nica: float
    mpor_business_days: float


def maturity_factor(trade: SACCRTrade, margin: MarginTerms | None) -> float:
    if margin is None:
        return maturity_factor_unmargined(trade.maturity)
    return maturity_factor_margined(margin.mpor_business_days)


def addon_ir(
    trades: list[SACCRTrade], mfs: list[float], offset: bool = True
) -> tuple[float, dict[str, float]]:
    """IR add-on and EN_HS per currency (CRE52.57). ``offset=False`` is the no-offset
    formula |D1| + |D2| + |D3|."""
    by_ccy: dict[str, dict[int, float]] = {}
    for t, mf in zip(trades, mfs, strict=True):
        if t.asset_class != "IR":
            continue
        b = by_ccy.setdefault(t.hedging_set, {1: 0.0, 2: 0.0, 3: 0.0})
        b[t.bucket] += t.effective_notional(mf)
    en = {}
    for ccy, d in by_ccy.items():
        if offset:
            q = d[1] ** 2 + d[2] ** 2 + d[3] ** 2
            q += sum(c * d[i] * d[j] for (i, j), c in IR_BUCKET_CORR.items())
            en[ccy] = float(np.sqrt(max(q, 0.0)))
        else:
            en[ccy] = float(sum(abs(x) for x in d.values()))
    return SUPERVISORY["IR"]["sf"] * sum(en.values()), en


def addon_fx(trades: list[SACCRTrade], mfs: list[float]) -> tuple[float, dict[str, float]]:
    """FX add-on: 4% |sum of D_i| per currency pair, summed over pairs (CRE52.59)."""
    en: dict[str, float] = {}
    for t, mf in zip(trades, mfs, strict=True):
        if t.asset_class == "FX":
            en[t.hedging_set] = en.get(t.hedging_set, 0.0) + t.effective_notional(mf)
    return SUPERVISORY["FX"]["sf"] * sum(abs(v) for v in en.values()), en


def addon_equity(trades: list[SACCRTrade], mfs: list[float]) -> tuple[float, dict[str, float]]:
    """Equity add-on, single-factor aggregation over entities (CRE52.66)."""
    by_entity: dict[str, tuple[float, str]] = {}
    for t, mf in zip(trades, mfs, strict=True):
        if t.asset_class == "EQ":
            en, key = by_entity.get(t.hedging_set, (0.0, t.supervisory_key))
            by_entity[t.hedging_set] = (en + t.effective_notional(mf), key)
    addons = {e: SUPERVISORY[k]["sf"] * en for e, (en, k) in by_entity.items()}
    rho = {e: SUPERVISORY[k]["rho"] for e, (_, k) in by_entity.items()}
    systematic = sum(rho[e] * a for e, a in addons.items())
    idio = sum((1.0 - rho[e] ** 2) * a**2 for e, a in addons.items())
    return float(np.sqrt(systematic**2 + idio)), {e: en for e, (en, _) in by_entity.items()}


def multiplier(v: float, c: float, addon: float, floor: float = MULTIPLIER_FLOOR) -> float:
    """CRE52.23. Equal to 1 when V - C >= 0; falls toward the floor with excess collateral."""
    if addon <= 0:
        return 1.0
    return float(min(1.0, floor + (1.0 - floor) * np.exp((v - c) / (2.0 * (1.0 - floor) * addon))))


def replacement_cost(v: float, c: float, margin: MarginTerms | None) -> float:
    """CRE52.10 (unmargined) and CRE52.18 (margined)."""
    if margin is None:
        return max(v - c, 0.0)
    return max(v - c, margin.threshold + margin.mta - margin.nica, 0.0)


@dataclass
class SACCRResult:
    """EAD and its components for one netting set on one basis."""

    v: float
    c: float
    rc: float
    addon_ir: float
    addon_fx: float
    addon_eq: float
    multiplier: float
    alpha: float
    margined: bool
    ead_uncapped: float
    ead: float
    hedging_sets: dict[str, float] = field(default_factory=dict)

    @property
    def addon(self) -> float:
        return self.addon_ir + self.addon_fx + self.addon_eq

    @property
    def pfe(self) -> float:
        return self.multiplier * self.addon


def _ead_once(
    trades: list[SACCRTrade],
    v: float,
    c: float,
    margin: MarginTerms | None,
    alpha: float,
    ir_offset: bool,
) -> SACCRResult:
    mfs = [maturity_factor(t, margin) for t in trades]
    a_ir, en_ir = addon_ir(trades, mfs, ir_offset)
    a_fx, en_fx = addon_fx(trades, mfs)
    a_eq, en_eq = addon_equity(trades, mfs)
    agg = a_ir + a_fx + a_eq
    m = multiplier(v, c, agg)
    rc = replacement_cost(v, c, margin)
    ead = alpha * (rc + m * agg)
    hs = {f"IR {k}": x for k, x in en_ir.items()}
    hs.update({f"FX {k}": x for k, x in en_fx.items()})
    hs.update({f"EQ {k}": x for k, x in en_eq.items()})
    return SACCRResult(v, c, rc, a_ir, a_fx, a_eq, m, alpha, margin is not None, ead, ead, hs)


def ead(
    trades: list[SACCRTrade],
    v: float,
    c: float = 0.0,
    margin: MarginTerms | None = None,
    alpha: float = ALPHA,
    ir_offset: bool = True,
) -> SACCRResult:
    """SA-CCR EAD of one netting set. A margined EAD is capped at the EAD of the same
    netting set on an unmargined basis, with the same V and C (CRE52.2)."""
    res = _ead_once(trades, v, c, margin, alpha, ir_offset)
    if margin is not None:
        unmargined = _ead_once(trades, v, c, None, alpha, ir_offset)
        res.ead = min(res.ead_uncapped, unmargined.ead)
    return res


def trade_table(trades: list[SACCRTrade], margin: MarginTerms | None) -> pd.DataFrame:
    """Trade-level inputs: SD, adjusted notional, delta, MF, effective notional, SF."""
    rows = []
    for t in trades:
        mf = maturity_factor(t, margin)
        rows.append(
            {
                "trade_id": t.trade_id,
                "asset_class": t.asset_class,
                "hedging_set": t.hedging_set,
                "bucket": t.bucket,
                "notional": t.notional,
                "start": t.start,
                "end": t.end,
                "maturity": t.maturity,
                "sd": t.sd,
                "adjusted_notional": t.adjusted_notional,
                "delta": t.delta,
                "mf": mf,
                "effective_notional": t.effective_notional(mf),
                "sf": t.sf,
            }
        )
    return pd.DataFrame(rows)


def with_bucket(trades: list[SACCRTrade], trade_id: str, bucket: int) -> list[SACCRTrade]:
    """The same trades with one IR trade moved to another maturity bucket."""
    return [replace(t, bucket_override=bucket) if t.trade_id == trade_id else t for t in trades]
