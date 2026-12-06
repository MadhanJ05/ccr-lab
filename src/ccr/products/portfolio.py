"""Portfolio and netting sets, loaded from ``config/portfolio.yaml``.

Trade terms written as ``par``, ``forward`` or a percent of spot are resolved against the
time-0 market, so the YAML file needs no market numbers.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ccr.dates import add_months, tenor_to_months, to_timestamp, year_fraction
from ccr.models.scenario import Scenarios
from ccr.products.base import Array, Market, Product
from ccr.products.equity_option import EquityOption
from ccr.products.fx_forward import FXForward, fx_forward_rate
from ccr.products.swap import InterestRateSwap


@dataclass
class NettingSet:
    """Trades with one counterparty under one netting agreement."""

    name: str
    counterparty: str
    description: str
    credit_spread: str  # parameter name in the market parameters file
    csa: str  # agreement name in csa.yaml, or "none"
    trades: list[Product] = field(default_factory=list)

    @property
    def maturity(self) -> float:
        return max(t.maturity for t in self.trades)

    def event_times(self) -> Array:
        return np.unique(np.concatenate([t.event_times() for t in self.trades]))

    def gross_notional(self) -> float:
        """Sum of trade notionals in USD (for CVA in bp of notional)."""
        return float(sum(abs(t.terms()["notional_usd"] or 0.0) for t in self.trades))


@dataclass
class Portfolio:
    valuation_date: pd.Timestamp
    netting_sets: dict[str, NettingSet]

    def trades(self) -> Iterator[tuple[str, Product]]:
        for ns in self.netting_sets.values():
            for t in ns.trades:
                yield ns.name, t

    @property
    def maturity(self) -> float:
        return max(ns.maturity for ns in self.netting_sets.values())

    def event_times(self) -> Array:
        return np.unique(np.concatenate([ns.event_times() for ns in self.netting_sets.values()]))

    def trade_table(self, market: Market) -> pd.DataFrame:
        rows = []
        for ns, t in self.trades():
            rows.append({"netting_set": ns, **t.terms(), "pv_t0": t.price_t0(market)})
        return pd.DataFrame(rows)


def build_trade(spec: dict[str, Any], valuation_date: pd.Timestamp, market: Market) -> Product:
    """One trade from its YAML spec."""
    val = to_timestamp(valuation_date)
    kind = spec["type"]
    end = add_months(val, tenor_to_months(spec["tenor"]))
    T = year_fraction(val, end)
    if kind == "irs":
        rate = spec.get("fixed_rate", "par")
        return InterestRateSwap.from_dates(
            trade_id=spec["id"],
            side=spec["side"],
            notional=float(spec["notional"]),
            valuation_date=val,
            start=val,
            end=end,
            fixed_rate=None if rate == "par" else float(rate),
            curve=market.curve,
        )
    if kind == "fx_forward":
        k = spec.get("strike", "forward")
        strike = fx_forward_rate(market, T) if k == "forward" else float(k)
        return FXForward(
            trade_id=spec["id"],
            side=spec["side"],
            notional_eur=float(spec["notional_usd"]) / strike,
            strike=strike,
            expiry=T,
        )
    if kind == "equity_option":
        spot = market.eq.spot
        sign = {"long": 1.0, "short": -1.0}[spec["position"]]
        notional = float(spec["notional_usd"])
        return EquityOption(
            trade_id=spec["id"],
            option=spec["option"],
            quantity=sign * notional / spot,
            strike=spot * float(spec.get("strike_pct_spot", 100.0)) / 100.0,
            expiry=T,
            notional_usd=notional,
        )
    raise ValueError(f"unknown trade type {kind!r} for trade {spec.get('id')}")


def load_portfolio(path: Path, valuation_date: pd.Timestamp, market: Market) -> Portfolio:
    """Read the portfolio YAML and build every trade against the time-0 market."""
    raw = yaml.safe_load(Path(path).read_text())
    sets: dict[str, NettingSet] = {}
    seen: set[str] = set()
    for name, ns in raw["netting_sets"].items():
        trades = []
        for spec in ns["trades"]:
            if spec["id"] in seen:
                raise ValueError(f"duplicate trade id {spec['id']}")
            seen.add(spec["id"])
            trades.append(build_trade(spec, valuation_date, market))
        sets[name] = NettingSet(
            name=name,
            counterparty=ns["counterparty"],
            description=ns.get("description", ""),
            credit_spread=ns["credit_spread"],
            csa=str(ns.get("csa", "none")),
            trades=trades,
        )
    return Portfolio(to_timestamp(valuation_date), sets)


def longest_tenor_years(path: Path) -> float:
    """Longest trade tenor in the portfolio file, in years (no market data needed)."""
    raw = yaml.safe_load(Path(path).read_text())
    months = [
        tenor_to_months(t["tenor"]) for ns in raw["netting_sets"].values() for t in ns["trades"]
    ]
    return max(months) / 12.0


def trade_values(portfolio: Portfolio, sc: Scenarios) -> dict[str, Array]:
    """Pathwise values of every trade on the grid: trade id -> (n_paths, n_times)."""
    return {t.trade_id: t.values(sc) for _, t in portfolio.trades()}
