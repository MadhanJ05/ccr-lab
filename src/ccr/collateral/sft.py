"""Securities financing transactions (SFT): securities lending and repo exposure.

The bank lends an asset (cash or a security) and holds collateral (cash or a security).
Both are remargined daily until the counterparty defaults; the bank then needs the margin
period of risk (MPoR) to close out. This is the classical MPoR model of csa.py applied to
two moving legs instead of one:

    owed(t) = N * u_L(t)                       value of what the bank lent, N = USD lent at 0
    q       = m * owed(t - M) / u_C(t - M)      units of collateral held, fixed during the MPoR
    held(t) = q * u_C(t)
    E(t)    = max(owed(t) - held(t), 0)

with u_L and u_C the unit values of the lent asset and the collateral (1 at t = 0), m the
margin ratio (collateral value per USD lent at each remargining) and M the MPoR. A repo
haircut h means the bank lends (1 - h) of the collateral value, so m = 1 / (1 - h).
Securities lending against 102% cash collateral is m = 1.02.

Income during the MPoR. Between remarginings the holder of a security passes its income
back to the original owner (manufactured payments). After a default that stops, so a coupon
the collateral pays inside the MPoR stays with the bank and is added back to the collateral
value, with the overnight interest it earns from the coupon date to t (the bank account
ratio on the path, so coupon dates are on the grid). The same holds in reverse for income on
the lent asset, which is added to what is owed. Coupons are discrete (about 2% of face per
coupon), so ignoring them would create a false exposure spike at every coupon date. With
the interest included, zero volatility and m = 1 give zero exposure exactly. SPY dividends
(about 1.1% a year, 0.02% per week) are ignored.

Asset unit values on the simulated paths (single-curve, under the USD risk-neutral measure):

    cash      bank account 1 / D(0, t): the cash leg accrues at the overnight rate
    SPY       S(t) / S(0), ex-dividend price from the simulation
    Treasury  dirty price of a par semiannual note on the valuation-date curve, repriced on
              each path with Hull-White zero-coupon bonds

Basel benchmark: the comprehensive approach for collateral (CRE22.46),

    E* = max{0, E (1 + He) - C (1 - Hc - Hfx)}

with supervisory haircuts He, Hc from CRE22.49 (10-business-day holding period) scaled to
the 5-business-day minimum holding period of repo-style transactions (CRE22.57) with
CRE22.59, H = H10 sqrt((NR + TM - 1) / 10), NR = 1 for daily remargining. SFTs under one
master netting agreement use CRE22.65,

    E* = max{0, sum E_i - sum C_j + 0.4 net + 0.6 gross / sqrt(N) + sum E_fx H_fx}
    net = |sum_s E_s H_s|,  gross = sum_s E_s |H_s|

over security issues s (E_s the net value of issue s, H_s positive if net lent and negative
if net held, N the issues with E_s at least a tenth of the largest).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ccr.collateral.csa import lookback_index, lookback_times
from ccr.dates import add_months, year_fraction
from ccr.exposure.engine import ExposureProfile, build_profile
from ccr.models.hull_white import HullWhite
from ccr.models.scenario import FACTORS, GBMSpec, Scenarios, simulate, time_grid

Array = NDArray[np.float64]
AssetKind = Literal["cash", "equity", "bond"]
QUANTILES = (0.95, 0.975, 0.99)

# CRE22.49, AAA to AA- sovereign column, by residual maturity in years (upper bound, haircut)
SOVEREIGN_AAA_HAIRCUTS = ((1.0, 0.005), (3.0, 0.02), (5.0, 0.02), (10.0, 0.04), (np.inf, 0.04))
MAIN_INDEX_EQUITY_HAIRCUT = 0.20  # CRE22.49, main index equities
CASH_HAIRCUT = 0.0  # CRE22.49, cash in the same currency
REPO_STYLE_HOLDING_DAYS = 5  # CRE22.57, repo-style transactions with daily remargining


@dataclass(frozen=True)
class Asset:
    """A lent asset or a collateral asset. Bonds carry their maturity in years."""

    name: str
    kind: AssetKind
    maturity_years: float = 0.0

    @classmethod
    def parse(cls, name: str) -> Asset:
        """``cash``, ``SPY`` or ``UST<n>Y`` (a par Treasury note maturing in n years)."""
        if name.lower() == "cash":
            return cls("cash", "cash")
        if name.upper() == "SPY":
            return cls("SPY", "equity")
        m = re.fullmatch(r"UST(\d+)Y", name.upper())
        if m:
            return cls(f"UST{m.group(1)}Y", "bond", float(m.group(1)))
        raise ValueError(f"unknown SFT asset {name!r}: use cash, SPY or UST<n>Y")

    def supervisory_haircut(self) -> float:
        """10-business-day supervisory haircut from CRE22.49 (decimal).

        SPY is a fund; CRE22.49 gives a fund the highest haircut of what it can hold, or a
        look-through. It holds only S&P 500 constituents, which are main index equities.
        US Treasuries are sovereign debt rated in the AAA to AA- band.
        """
        if self.kind == "cash":
            return CASH_HAIRCUT
        if self.kind == "equity":
            return MAIN_INDEX_EQUITY_HAIRCUT
        for upper, h in SOVEREIGN_AAA_HAIRCUTS:
            if self.maturity_years <= upper + 1e-12:
                return h
        raise AssertionError("unreachable")


@dataclass(frozen=True)
class SFT:
    """One SFT from the bank's side. Money in USD, MPoR in business days."""

    id: str
    type: str  # securities_lending or reverse_repo
    lent: Asset
    collateral: Asset
    notional: float  # USD value lent at t = 0
    margin: float  # collateral value per USD lent, restored at each remargining
    mpor_business_days: float
    description: str = ""

    def __post_init__(self) -> None:
        if self.notional <= 0 or self.margin <= 0 or self.mpor_business_days < 0:
            raise ValueError("notional and margin must be positive, MPoR non-negative")

    @property
    def mpor_years(self) -> float:
        """MPoR in ACT/365F years, 7 calendar days per 5 business days (as in csa.py)."""
        return self.mpor_business_days * 7.0 / 5.0 / 365.0

    @property
    def haircut(self) -> float:
        """Repo-style haircut 1 - 1/m: the share of collateral value not lent against."""
        return 1.0 - 1.0 / self.margin

    @classmethod
    def from_config(cls, d: dict[str, Any], mpor_business_days: float) -> SFT:
        if ("margin" in d) == ("haircut" in d):
            raise ValueError(f"SFT {d.get('id')}: give exactly one of margin or haircut")
        margin = float(d["margin"]) if "margin" in d else 1.0 / (1.0 - float(d["haircut"]))
        return cls(
            id=str(d["id"]),
            type=str(d["type"]),
            lent=Asset.parse(str(d["lent"])),
            collateral=Asset.parse(str(d["collateral"])),
            notional=float(d["notional"]),
            margin=margin,
            mpor_business_days=float(d.get("mpor_business_days", mpor_business_days)),
            description=str(d.get("description", "")),
        )

    def label(self) -> str:
        cover = (
            f"{100 * self.margin:.0f}%"
            if self.type == "securities_lending"
            else (f"{100 * self.haircut:.0f}% haircut")
        )
        return f"lend {self.lent.name} vs {self.collateral.name} ({cover})"


@dataclass(frozen=True)
class AssetPaths:
    """Unit value of an asset on every path and grid time, 1 at t = 0.

    ``income`` (bonds only) is the value at each grid time of the coupons paid per unit so
    far, each reinvested in the bank account ``bank`` from its payment date.
    """

    value: Array  # (n_paths, n_times)
    income: Array | None = None  # (n_paths, n_times)
    bank: Array | None = None  # (n_paths, n_times), 1 / D(0, t)

    def income_since(self, lb: NDArray, ex: NDArray) -> Array | float:
        """Value at t_ex of the income paid in (t_lb, t_ex], interest included."""
        if self.income is None or self.bank is None:
            return 0.0
        return self.income[:, ex] - self.income[:, lb] * self.bank[:, ex] / self.bank[:, lb]


def bond_schedule(
    valuation_date: pd.Timestamp, maturity_years: float, model: HullWhite
) -> tuple[Array, float]:
    """Semiannual coupon times (years, ACT/365F) and the par coupon rate on the t = 0 curve.

    The coupon c solves sum_i (c / 2) P(0, t_i) + P(0, T) = 1, so the note prices at par.
    """
    n = int(round(2 * maturity_years))
    times = np.array(
        [year_fraction(valuation_date, add_months(valuation_date, 6 * k)) for k in range(1, n + 1)]
    )
    df = np.asarray(model.curve.df(times))
    coupon = 2.0 * (1.0 - df[-1]) / df.sum()
    return times, float(coupon)


def coupon_times(valuation_date: pd.Timestamp, horizon: float) -> Array:
    """Semiannual dates from the valuation date up to ``horizon``: the coupon dates inside
    the horizon of every note issued on the valuation date, whatever its maturity."""
    out, k = [], 1
    while (t := year_fraction(valuation_date, add_months(valuation_date, 6 * k))) <= horizon:
        out.append(t)
        k += 1
    return np.array(out)


def asset_paths(sc: Scenarios, asset: Asset, valuation_date: pd.Timestamp) -> AssetPaths:
    """Unit values of ``asset`` on the scenario paths (see the module docstring).

    Coupon dates up to the last grid time must be on the grid.
    """
    bank = 1.0 / sc.discount()
    if asset.kind == "cash":
        return AssetPaths(bank)
    if asset.kind == "equity":
        return AssetPaths(sc.equity / sc.eq_spec.spot)
    times, c = bond_schedule(valuation_date, asset.maturity_years, sc.model)
    flows = np.full(len(times), 0.5 * c)
    flows[-1] += 1.0
    value = np.zeros((sc.n_paths, len(sc.times)))
    income = np.zeros_like(value)
    paid = [(sc.index(t), f) for t, f in zip(times, flows, strict=True) if t <= sc.times[-1]]
    for i, t in enumerate(sc.times):
        live = times > t + 1e-12
        if live.any():
            value[:, i] = sc.zcb(i, times[live]) @ flows[live]
        for j, f in paid:
            if j <= i:
                income[:, i] += f * bank[:, i] / bank[:, j]
    return AssetPaths(value, income, bank)


def net_position(
    trade: SFT, lent: AssetPaths, coll: AssetPaths, grid: Array, ex_times: Array
) -> Array:
    """owed(t) - held(t) at each exposure time, shape (n_paths, len(ex_times)).

    Positive means the counterparty owes the bank more than the collateral is worth.
    """
    ex = lookback_index(grid, ex_times, 0.0)
    lb = lookback_index(grid, ex_times, trade.mpor_years)
    n = trade.notional
    owed = n * (lent.value[:, ex] + lent.income_since(lb, ex))
    units = trade.margin * n * lent.value[:, lb] / coll.value[:, lb]
    held = units * (coll.value[:, ex] + coll.income_since(lb, ex))
    return owed - held


def mpor_return_correlation(
    trade: SFT, lent: AssetPaths, coll: AssetPaths, grid: Array, ex_times: Array
) -> float:
    """Correlation of MPoR log returns (income included) of the lent asset and the collateral.

    Pooled over paths and the exposure times with t >= MPoR (earlier lookbacks are floored
    at 0 and cover a shorter period).
    """
    full = ex_times >= trade.mpor_years - 1e-12
    ex = lookback_index(grid, ex_times[full], 0.0)
    lb = lookback_index(grid, ex_times[full], trade.mpor_years)

    def ret(p: AssetPaths) -> Array:
        return np.log((p.value[:, ex] + p.income_since(lb, ex)) / p.value[:, lb]).ravel()

    rl, rc = ret(lent), ret(coll)
    if rl.std() == 0 or rc.std() == 0:
        return float("nan")
    return float(np.corrcoef(rl, rc)[0, 1])


def scaled_haircut(h10: float, holding_days: float, remargin_days: float = 1.0) -> float:
    """CRE22.59: H = H10 sqrt((NR + TM - 1) / 10)."""
    return h10 * np.sqrt((remargin_days + holding_days - 1.0) / 10.0)


def comprehensive_e_star(
    trade: SFT, holding_days: float = REPO_STYLE_HOLDING_DAYS, hfx: float = 0.0
) -> dict[str, float]:
    """Basel comprehensive approach exposure after collateral, CRE22.46, at t = 0.

    E = USD lent, C = collateral value (m E), He and Hc from CRE22.49 scaled with CRE22.59.
    ``hfx`` is 0 here: every leg is in USD.
    """
    he = scaled_haircut(trade.lent.supervisory_haircut(), holding_days)
    hc = scaled_haircut(trade.collateral.supervisory_haircut(), holding_days)
    e = trade.notional
    c = trade.margin * e
    return {
        "he": he,
        "hc": hc,
        "hfx": hfx,
        "e": e,
        "c": c,
        "e_star": max(0.0, e * (1.0 + he) - c * (1.0 - hc - hfx)),
    }


def netted_e_star(
    trades: list[SFT], holding_days: float = REPO_STYLE_HOLDING_DAYS
) -> dict[str, float]:
    """CRE22.65 exposure of SFTs under one master netting agreement, at t = 0, all in USD.

    Cash is not a security issue (and its haircut is 0), so only SPY and the notes count.
    """
    e = sum(t.notional for t in trades)
    c = sum(t.margin * t.notional for t in trades)
    net_by_issue: dict[str, float] = {}
    haircut: dict[str, float] = {}
    for t in trades:
        for asset, value in ((t.lent, t.notional), (t.collateral, -t.margin * t.notional)):
            if asset.kind == "cash":
                continue
            net_by_issue[asset.name] = net_by_issue.get(asset.name, 0.0) + value
            haircut[asset.name] = scaled_haircut(asset.supervisory_haircut(), holding_days)
    es = {k: abs(v) for k, v in net_by_issue.items()}
    largest = max(es.values(), default=0.0)
    n_issues = sum(1 for v in es.values() if v > 0 and v >= 0.1 * largest)
    net = abs(sum(v * haircut[k] for k, v in net_by_issue.items()))
    gross = sum(es[k] * haircut[k] for k in es)
    idio = 0.6 * gross / np.sqrt(n_issues) if n_issues else 0.0
    return {
        "e": e,
        "c": c,
        "net": net,
        "gross": gross,
        "n_issues": float(n_issues),
        "e_star": max(0.0, e - c + 0.4 * net + idio),
    }


# ---- simulation and the run -------------------------------------------------------------


@dataclass
class SFTSimulation:
    """Scenarios on the SFT grid plus the exposure times (weekly to the horizon)."""

    sc: Scenarios
    ex_times: Array
    valuation_date: pd.Timestamp
    horizon: float
    _cache: dict[Asset, AssetPaths]

    def asset(self, a: Asset) -> AssetPaths:
        if a not in self._cache:
            self._cache[a] = asset_paths(self.sc, a, self.valuation_date)
        return self._cache[a]

    def position(self, trade: SFT) -> Array:
        for a in (trade.lent, trade.collateral):
            if a.kind == "bond" and a.maturity_years <= self.horizon:
                raise ValueError(f"{a.name} matures inside the {self.horizon:g}-year horizon")
        return net_position(
            trade, self.asset(trade.lent), self.asset(trade.collateral), self.sc.times,
            self.ex_times,
        )  # fmt: skip

    def discount(self) -> Array:
        ex = lookback_index(self.sc.times, self.ex_times, 0.0)
        return self.sc.discount()[:, ex]

    def profile(self, name: str, v: Array) -> ExposureProfile:
        return build_profile(
            name,
            "classical MPoR",
            np.maximum(v, 0.0),
            self.ex_times,
            self.discount(),
            self.horizon,
            self.sc.antithetic,
            QUANTILES,
        )

    def rho(self, trade: SFT) -> float:
        return mpor_return_correlation(
            trade, self.asset(trade.lent), self.asset(trade.collateral), self.sc.times,
            self.ex_times,
        )  # fmt: skip


def sft_grid(
    horizon: float, mpor_years: list[float], extra: Array | None = None
) -> tuple[Array, Array]:
    """Weekly exposure times to ``horizon`` and the simulation grid with every t - MPoR and
    the ``extra`` times (coupon dates)."""
    ex = time_grid(horizon, horizon)
    back = [lookback_times(ex, m) for m in mpor_years]
    more = [] if extra is None else [np.asarray(extra, dtype=float)]
    return np.unique(np.round(np.concatenate([ex, *back, *more]), 10)), ex


def simulate_sft(
    model: HullWhite,
    fx: GBMSpec,
    eq: GBMSpec,
    corr: Array,
    valuation_date: pd.Timestamp,
    horizon: float,
    mpor_business_days: list[float],
    n_paths: int,
    seed: int,
    antithetic: bool = True,
) -> SFTSimulation:
    mpor_years = [d * 7.0 / 5.0 / 365.0 for d in mpor_business_days]
    grid, ex = sft_grid(horizon, mpor_years, coupon_times(valuation_date, horizon))
    sc = simulate(model, fx, eq, corr, grid, n_paths, seed, antithetic)
    return SFTSimulation(sc, ex, valuation_date, horizon, {})


def summary_row(sim: SFTSimulation, name: str, v: Array, trade: SFT | None) -> dict[str, Any]:
    """Exposure metrics of one SFT (or a netted set) and the Basel E* when it is one trade."""
    p = sim.profile(name, v)
    s = p.summary()
    peak99, t99 = p.peak(0.99)
    row: dict[str, Any] = {
        "netting_set": name,
        "description": trade.label() if trade else name,
        "notional": trade.notional if trade else np.nan,
        "margin": trade.margin if trade else np.nan,
        "mpor_business_days": trade.mpor_business_days if trade else np.nan,
        "epe": s["epe"],
        "epe_se": s["epe_se"],
        "eepe": s["eepe"],
        "peak_pfe_97_5": s["peak_pfe_97_5"],
        "t_peak_pfe_97_5": s["t_peak_pfe_97_5"],
        "peak_pfe_99": peak99,
        "t_peak_pfe_99": t99,
        "rho_lent_collateral": sim.rho(trade) if trade else np.nan,
    }
    if trade is not None:
        b = comprehensive_e_star(trade)
        row.update(he=b["he"], hc=b["hc"], e_star=b["e_star"])
    else:
        row.update(he=np.nan, hc=np.nan, e_star=np.nan)
    row["ead_1_4_eepe"] = 1.4 * row["eepe"]
    return row


def with_rates_equity_corr(rho: float) -> Array:
    """Correlation matrix with rho(rates, equity) set and the FX correlations set to 0.

    FX does not enter any SFT, and zeroing its correlations keeps every rho in [-1, 1]
    positive semi-definite. The joint law of (rates, equity) depends only on rho.
    """
    out = np.eye(len(FACTORS))
    i, j = FACTORS.index("rates"), FACTORS.index("equity")
    out[i, j] = out[j, i] = rho
    return out


@dataclass
class SFTRun:
    trades: dict[str, SFT]
    summary: pd.DataFrame
    profiles: pd.DataFrame
    sweeps: pd.DataFrame


def run_sft(
    scfg: dict[str, Any],
    model: HullWhite,
    fx: GBMSpec,
    eq: GBMSpec,
    corr: Array,
    valuation_date: pd.Timestamp,
    n_paths: int,
    seed: int,
    antithetic: bool = True,
) -> SFTRun:
    """Base SFT exposures, the netted contrast and the sensitivity sweeps from ``scfg``."""
    horizon = float(scfg["horizon_years"])
    mpor = float(scfg["mpor_business_days"])
    trades = {t["id"]: SFT.from_config(t, mpor) for t in scfg["trades"]}
    sweeps_cfg = scfg.get("sweeps", {})
    mpors = sorted(
        {mpor, *(t.mpor_business_days for t in trades.values())}
        | set(map(float, sweeps_cfg.get("mpor_business_days", {}).get("values", [])))
    )

    def sim_with(m: HullWhite, e: GBMSpec, c: Array) -> SFTSimulation:
        return simulate_sft(m, fx, e, c, valuation_date, horizon, mpors, n_paths, seed, antithetic)

    base = sim_with(model, eq, corr)
    rows, frames, positions = [], [], {}
    for tid, t in trades.items():
        v = base.position(t)
        positions[tid] = v
        rows.append(summary_row(base, tid, v, t))
        frames.append(base.profile(tid, v).frame())
    netted = scfg.get("netted") or []
    if netted:
        name = "+".join(netted)
        v = sum(positions[t] for t in netted)
        row = summary_row(base, name, v, None)
        row["description"] = f"{' and '.join(netted)} under one master netting agreement"
        row["e_star"] = netted_e_star([trades[t] for t in netted])["e_star"]
        standalone = sum(r["epe"] for r in rows if r["netting_set"] in netted)
        row["netting_benefit"] = (standalone - row["epe"]) / standalone
        rows.append(row)
        frames.append(base.profile(name, v).frame())
    summary = pd.DataFrame(rows)
    profiles = pd.concat(frames, ignore_index=True)
    sweeps = run_sweeps(sweeps_cfg, trades, base, sim_with, model, eq, corr)
    return SFTRun(trades, summary, profiles, sweeps)


def run_sweeps(
    sweeps_cfg: dict[str, Any],
    trades: dict[str, SFT],
    base: SFTSimulation,
    sim_with: Any,
    model: HullWhite,
    eq: GBMSpec,
    corr: Array,
) -> pd.DataFrame:
    """One input changed at a time. Trade-term sweeps reuse the base paths; vol and
    correlation sweeps re-simulate with the same seed (common random numbers)."""
    out: list[dict[str, Any]] = []

    def add(sweep: str, param: str, value: float, sim: SFTSimulation, t: SFT, base_value: float):
        r = summary_row(sim, t.id, sim.position(t), t)
        r.update(
            sweep=sweep, parameter=param, value=value, is_base=bool(np.isclose(value, base_value))
        )
        out.append(r)

    if "haircut" in sweeps_cfg:
        t = trades[sweeps_cfg["haircut"]["trade"]]
        for h in sweeps_cfg["haircut"]["values"]:
            add(
                "haircut", "repo haircut", float(h), base, replace(t, margin=1 / (1 - h)), t.haircut
            )
    if "margin" in sweeps_cfg:
        t = trades[sweeps_cfg["margin"]["trade"]]
        for m in sweeps_cfg["margin"]["values"]:
            add(
                "margin",
                "cash collateral / value lent",
                float(m),
                base,
                replace(t, margin=m),
                t.margin,
            )
    if "collateral_maturity" in sweeps_cfg:
        t = trades[sweeps_cfg["collateral_maturity"]["trade"]]
        for y in sweeps_cfg["collateral_maturity"]["values"]:
            c = Asset.parse(f"UST{int(y)}Y")
            add("collateral_maturity", "Treasury collateral maturity (years)", float(y), base,
                replace(t, collateral=c), t.collateral.maturity_years)  # fmt: skip
    if "equity_vol_scale" in sweeps_cfg:
        t = trades[sweeps_cfg["equity_vol_scale"]["trade"]]
        for k in sweeps_cfg["equity_vol_scale"]["values"]:
            sim = base if k == 1 else sim_with(model, replace(eq, vol=eq.vol * k), corr)
            add("equity_vol", "SPY vol (annual, decimal)", eq.vol * k, sim, t, eq.vol)
    if "rates_equity_corr" in sweeps_cfg:
        t = trades[sweeps_cfg["rates_equity_corr"]["trade"]]
        calibrated = float(corr[FACTORS.index("rates"), FACTORS.index("equity")])
        values = sorted({*map(float, sweeps_cfg["rates_equity_corr"]["values"]), calibrated})
        for rho in values:
            sim = sim_with(model, eq, with_rates_equity_corr(rho))
            add("rates_equity_corr", "input rho(rates, equity)", rho, sim, t, calibrated)
    if "mpor_business_days" in sweeps_cfg:
        mp = sweeps_cfg["mpor_business_days"]
        for tid in mp["trades"]:
            t = trades[tid]
            for d in mp["values"]:
                add("mpor_business_days", "MPoR (business days)", float(d), base,
                    replace(t, mpor_business_days=float(d)), t.mpor_business_days)  # fmt: skip
    cols = ["sweep", "parameter", "value", "is_base", "netting_set", "description", "margin",
            "mpor_business_days", "epe", "epe_se", "eepe", "peak_pfe_97_5", "peak_pfe_99",
            "rho_lent_collateral", "he", "hc", "e_star"]  # fmt: skip
    return pd.DataFrame(out, columns=cols)
