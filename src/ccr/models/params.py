"""Market parameters file: derived model inputs with provenance.

``python -m ccr calibrate`` writes ``config/market_params_<valuation date>.yaml``. The file
holds every input the engine derives from licensed data (credit spreads, SPY spot,
volatilities, correlations) plus the Hull-White parameters. Each value records its source
series, as-of date, method and the SHA-256 of the raw snapshot file(s) it came from.

The engine always reads this file, never the licensed raw files directly. So a clone that
does not have the licensed files still reproduces the published numbers exactly. When the
raw files are present, a test recomputes the file and checks it matches.

``model_inputs`` applies the optional overrides in ``config/base.yaml`` (``models``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from ccr.models.scenario import FACTORS, GBMSpec, check_correlation

HEADER = """\
# Market parameters for the valuation date below, derived from the data snapshot by
# `python -m ccr calibrate` (make calibrate). Do not edit by hand.
#
# The engine reads these values instead of the raw data. Credit spreads and SPY prices are
# licensed (ICE, Yahoo) and are not in git; this file carries only the derived inputs, each
# with its source, as-of date and the SHA-256 of the raw file it came from.
"""


@dataclass
class Param:
    """One derived value and where it came from."""

    value: float
    units: str
    description: str
    source: str
    asof: str
    method: str
    raw_files: dict[str, str] = field(default_factory=dict)  # file name -> sha256


@dataclass
class MarketParams:
    """All derived market inputs for one valuation date."""

    valuation_date: str
    snapshot: str
    window_start: str
    window_end: str
    params: dict[str, Param]
    correlation: list[list[float]]
    correlation_meta: dict[str, Any]
    hw_vol_fit: list[dict[str, Any]]

    def value(self, name: str) -> float:
        return float(self.params[name].value)

    @property
    def corr(self) -> NDArray[np.float64]:
        return np.asarray(self.correlation, dtype=float)

    def to_yaml(self, path: Path) -> Path:
        body = {
            "valuation_date": self.valuation_date,
            "snapshot": self.snapshot,
            "calibration_window": {"start": self.window_start, "end": self.window_end},
            "parameters": {k: asdict(v) for k, v in self.params.items()},
            "correlation": {
                "factors": list(FACTORS),
                "matrix": self.correlation,
                **self.correlation_meta,
            },
            "hw_vol_fit": self.hw_vol_fit,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(HEADER + yaml.safe_dump(body, sort_keys=False, width=100))
        return path

    @classmethod
    def from_yaml(cls, path: Path) -> MarketParams:
        if not path.exists():
            raise FileNotFoundError(
                f"market parameters file not found: {path}. "
                "Run `make calibrate` (needs the licensed data from `make data`)."
            )
        d = yaml.safe_load(path.read_text())
        corr = dict(d["correlation"])
        factors = corr.pop("factors")
        if tuple(factors) != FACTORS:
            raise ValueError(f"correlation factors {factors} != {FACTORS}")
        matrix = corr.pop("matrix")
        return cls(
            valuation_date=str(d["valuation_date"]),
            snapshot=str(d["snapshot"]),
            window_start=str(d["calibration_window"]["start"]),
            window_end=str(d["calibration_window"]["end"]),
            params={k: Param(**v) for k, v in d["parameters"].items()},
            correlation=matrix,
            correlation_meta=corr,
            hw_vol_fit=d["hw_vol_fit"],
        )

    def summary(self) -> pd.DataFrame:
        """One row per parameter: name, value, units, source, as-of date."""
        return pd.DataFrame(
            [
                {
                    "name": k,
                    "value": p.value,
                    "units": p.units,
                    "source": p.source,
                    "asof": p.asof,
                }
                for k, p in self.params.items()
            ]
        )


def estr_to_continuous(rate_pct: float) -> float:
    """Convert an overnight rate quoted ACT/360 (percent) to a continuous ACT/365F rate.

    Daily compounding over 365 days: r_cc = 365 * ln(1 + r / 360).
    """
    return 365.0 * float(np.log1p(rate_pct / 100.0 / 360.0))


@dataclass(frozen=True)
class ModelInputs:
    """Inputs the simulation uses, after config overrides."""

    a: float
    sigma: float
    fx: GBMSpec
    equity: GBMSpec
    corr: NDArray[np.float64]
    overrides: tuple[str, ...]


def model_inputs(cfg: dict[str, Any], mp: MarketParams) -> ModelInputs:
    """Combine the market parameters file with the overrides in ``cfg['models']``.

    A config value of ``null`` means "use the calibrated value".
    """
    m = cfg["models"]
    used: list[str] = []

    def pick(override: Any, name: str) -> float:
        if override is None:
            return mp.value(name)
        used.append(name)
        return float(override)

    a = pick(m["hw"]["a"], "hw_a")
    sigma = pick(m["hw"]["sigma"], "hw_sigma")
    fx = GBMSpec(
        spot=mp.value("fx_spot"),
        vol=pick(m["fx"]["vol"], "fx_vol"),
        carry=estr_to_continuous(float(m["fx"]["eur_rate_estr_pct"])),
    )
    eq = GBMSpec(
        spot=mp.value("equity_spot"),
        vol=pick(m["equity"]["vol"], "equity_vol"),
        carry=pick(m["equity"]["dividend_yield"], "equity_dividend_yield"),
    )
    if m.get("correlation") is not None:
        corr = np.asarray(m["correlation"], dtype=float)
        used.append("correlation")
    else:
        corr = mp.corr
    check_correlation(corr)
    return ModelInputs(a, sigma, fx, eq, corr, tuple(used))
