"""Monte Carlo checks that the simulated risk factors are arbitrage-free.

- Rates: E[D(0, t) P(t, T)] = P(0, T) for every t and T (discounted bond prices are
  martingales and the model fits the initial curve).
- FX: E[D(0, t) S(t)] = S(0) e^{-r_EUR t}, so a forward struck at the forward rate is worth
  zero at every horizon in expectation.
- Equity: E[D(0, t) E(t)] = E(0) e^{-q t}.

Each comparison is reported as a z-score: (MC mean - exact) / MC standard error, with the
standard error from antithetic pair averages.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ccr.models.scenario import Scenarios, mc_mean_se


def martingale_table(
    sc: Scenarios, check_times: Sequence[float], long_maturities: Sequence[float] = ()
) -> pd.DataFrame:
    """z-scores of E[D(0,t) P(t,T)] against P(0,T).

    For each check time t (snapped to the nearest grid time), T runs over every later grid
    time plus ``long_maturities``.
    """
    disc = sc.discount()
    rows = []
    for tc in check_times:
        i = int(np.argmin(np.abs(sc.times - tc)))
        t = float(sc.times[i])
        mats = np.unique(np.r_[sc.times[sc.times > t], [m for m in long_maturities if m > t]])
        vals = disc[:, i][:, None] * sc.zcb(i, mats)
        mean, se = mc_mean_se(vals, sc.antithetic)
        exact = np.asarray(sc.model.curve.df(mats))
        rows.append(
            pd.DataFrame(
                {
                    "t": t,
                    "T": mats,
                    "P0T": exact,
                    "mc_mean": mean,
                    "mc_se": se,
                    "z": (mean - exact) / se,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def lognormal_martingale_table(sc: Scenarios) -> pd.DataFrame:
    """z-scores of E[D(0,t) S(t)] against S(0) e^{-carry t} for FX and equity, t > 0."""
    disc = sc.discount()[:, 1:]
    t = sc.times[1:]
    out = {"t": t}
    for name, paths, spec in [("fx", sc.fx, sc.fx_spec), ("equity", sc.equity, sc.eq_spec)]:
        mean, se = mc_mean_se(disc * paths[:, 1:], sc.antithetic)
        exact = spec.spot * np.exp(-spec.carry * t)
        out[f"{name}_exact"] = exact
        out[f"{name}_mc_mean"] = mean
        out[f"{name}_z"] = (mean - exact) / se
    return pd.DataFrame(out)
