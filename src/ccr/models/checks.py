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

from ccr.models.hull_white import HullWhite
from ccr.models.scenario import GBMSpec, Scenarios, mc_mean_se, simulate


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


def pooled_lognormal_martingale(
    model: HullWhite,
    fx: GBMSpec,
    eq: GBMSpec,
    corr: np.ndarray,
    times: np.ndarray,
    n_paths: int,
    seeds: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """FX and equity martingale check pooled over several independent seeds.

    The z-scores of one run are strongly autocorrelated across dates (neighbouring weekly
    dates share almost all their noise), so the share of dates with |z| > 2 in one run
    says little. Pooling len(seeds) runs multiplies the sample size: a real bias would
    grow the pooled z by sqrt(len(seeds)), noise would not.

    Returns (per-date pooled z, per-seed maximum |z| and share of dates with |z| > 2).
    Pair averages are accumulated as running sums, so memory does not grow with seeds.
    """
    t = np.asarray(times, dtype=float)[1:]
    exact = {"fx": fx.spot * np.exp(-fx.carry * t), "equity": eq.spot * np.exp(-eq.carry * t)}
    s1 = {k: np.zeros_like(t) for k in exact}
    s2 = {k: np.zeros_like(t) for k in exact}
    n_pairs = 0
    per_seed = []
    for seed in seeds:
        sc = simulate(model, fx, eq, corr, times, n_paths, int(seed), antithetic=True)
        disc = sc.discount()[:, 1:]
        h = n_paths // 2
        row: dict[str, float] = {"seed": int(seed)}
        for k, paths in [("fx", sc.fx), ("equity", sc.equity)]:
            x = disc * paths[:, 1:]
            pair = 0.5 * (x[:h] + x[h:])
            s1[k] += pair.sum(axis=0)
            s2[k] += (pair**2).sum(axis=0)
            z = (pair.mean(axis=0) - exact[k]) / (pair.std(axis=0, ddof=1) / np.sqrt(h))
            row[f"{k}_max_abs_z"] = float(np.abs(z).max())
            row[f"{k}_share_abs_z_above_2"] = float((np.abs(z) > 2).mean())
        n_pairs += h
        per_seed.append(row)
    out = {"t": t}
    for k in exact:
        mean = s1[k] / n_pairs
        var = (s2[k] - n_pairs * mean**2) / (n_pairs - 1)
        out[f"{k}_z_pooled"] = (mean - exact[k]) / np.sqrt(var / n_pairs)
    return pd.DataFrame(out), pd.DataFrame(per_seed)
