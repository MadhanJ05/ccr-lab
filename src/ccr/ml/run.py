"""Surrogate pricers in the exposure engine, against full repricing on the same paths.

For each netting set:

1. Simulate an independent training set (``n_train_paths``, seed + ``train_seed_offset``
   + n) on the production grid and label it: the exact netting-set value from the
   analytic pricers, or, for the Longstaff-Schwartz baseline, the discounted future cash
   flows (no pricer needed).
2. Fit each surrogate on the training set.
3. Predict the netting-set value on the production paths (the base run's 10,000 paths)
   and run the exposure engine on the predictions: uncollateralized, and under the CSA
   where there is one, with collateral from the predicted value at t - MPoR.
4. Compare EE, PFE, EEPE and CVA with the same metrics from full repricing on the same
   paths. Monte Carlo noise is common to both, so the difference is the surrogate's
   error alone.

Timing: wall-clock seconds on one run. Full repricing calls the analytic pricers for
every trade at every grid time. A surrogate's prediction time includes building its
features (fixings, logs). The analytic pricers and the per-date LightGBM models run on
one core; the global LightGBM model on four (``num_threads`` in the config). The
break-even pricer cost is the cost per value (one path, one date) above which the
surrogate, including its training simulation and fit, is cheaper than full repricing.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ccr.collateral.csa import CSA
from ccr.cva.cva import CreditCurve, cva
from ccr.exposure.engine import build_profile, exposure_paths, netting_set_value
from ccr.ml.features import build_features, discounted_future_cashflows
from ccr.ml.surrogate import GlobalLightGBM, NodeLightGBM, NodePolynomial
from ccr.models.scenario import Scenarios, simulate
from ccr.products.base import Product
from ccr.products.portfolio import NettingSet

METHODS = {
    "poly": "Polynomial, one fit per date",
    "lgbm_node": "LightGBM, one model per date",
    "lgbm_global": "LightGBM, one model for all dates",
    "amc": "Regression on cash flows (Longstaff-Schwartz)",
}


@dataclass
class MLRun:
    accuracy: pd.DataFrame  # one row per netting set, basis, method and training size
    timings: pd.DataFrame  # one row per netting set, method and training size
    profiles: pd.DataFrame  # EE and PFE 97.5% per netting set, basis and method


def _timed(fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    """``fn(*args)`` and its wall-clock seconds."""
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def _reprice(trades: list[Product], sc: Scenarios) -> np.ndarray:
    """Full repricing: the netting set value from the analytic pricers on every path."""
    return netting_set_value([t.values(sc) for t in trades])


def _predict(model: Any, trades: list[Product], sc: Scenarios) -> np.ndarray:
    """Surrogate prediction on the paths of ``sc``, features included."""
    return model.predict(build_features(trades, sc))


def breakeven_cost_us(overhead_s: float, n_paths: int, n_label: int, n_grid: int) -> float:
    """Pricer cost per value (microseconds) at which a surrogate costs as much as full
    repricing.

    Full repricing costs c n_paths n_grid. A surrogate costs its overhead (training
    simulation, fit, prediction) plus c n_label n_grid for pricing its ``n_label``
    training paths (0 for cash-flow labels). They are equal at
    c = overhead / ((n_paths - n_label) n_grid).
    """
    if n_paths <= n_label:
        return float("inf")
    return 1e6 * overhead_s / ((n_paths - n_label) * n_grid)


def make_surrogate(method: str, mcfg: dict[str, Any], seed: int) -> Any:
    """An unfitted surrogate of the given method from the ``ml`` config block."""
    if method in ("poly", "amc"):
        return NodePolynomial(int(mcfg["poly_degree"]))
    if method == "lgbm_node":
        c = mcfg["lightgbm_node"]
        return NodeLightGBM(dict(c["params"]), int(c["n_rounds"]), seed)
    if method == "lgbm_global":
        c = mcfg["lightgbm_global"]
        return GlobalLightGBM(dict(c["params"]), int(c["n_rounds"]), seed)
    raise ValueError(f"unknown surrogate method {method!r}")


def compare_exposure(
    v: np.ndarray,
    vh: np.ndarray,
    sc: Scenarios,
    exposure_times: np.ndarray,
    discount: np.ndarray,
    csa: CSA | None,
    credit: CreditCurve,
    maturity: float,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Errors of exposure metrics from predicted values ``vh`` against exact values ``v``.

    EE and PFE errors are the largest absolute difference over the exposure dates, as a
    fraction of the peak of the exact profile. EEPE, peak PFE and CVA errors are relative
    and signed. The value RMSE is over every path and exposure date, as a fraction of
    peak EE.
    """
    e = exposure_paths(v, sc.times, exposure_times, csa)
    eh = exposure_paths(vh, sc.times, exposure_times, csa)
    p = build_profile("", "", e, exposure_times, discount, maturity, sc.antithetic)
    ph = build_profile("", "", eh, exposure_times, discount, maturity, sc.antithetic)
    peak_ee = float(p.ee.max())
    pfe, pfeh = p.pfe[0.975], ph.pfe[0.975]
    c, ch = cva(exposure_times, p.dee, credit), cva(exposure_times, ph.dee, credit)
    ex = [sc.index(t) for t in exposure_times]
    err = {
        "peak_ee": peak_ee,
        "ee_error": float(np.abs(ph.ee - p.ee).max()) / peak_ee,
        "ee_se": float(p.ee_se.max()) / peak_ee,
        "peak_pfe_97_5": float(pfe.max()),
        "pfe_error": float(np.abs(pfeh - pfe).max()) / float(pfe.max()),
        "eepe": p.eepe,
        "eepe_error": ph.eepe / p.eepe - 1.0,
        "peak_pfe_error": float(pfeh.max()) / float(pfe.max()) - 1.0,
        "cva": c,
        "cva_error": ch / c - 1.0,
        "value_rmse": float(np.sqrt(np.mean((vh[:, ex] - v[:, ex]) ** 2))) / peak_ee,
    }
    return err, {"ee": ph.ee, "pfe_97_5": pfeh, "ee_exact": p.ee, "pfe_exact": pfe}


def _profile_frame(
    name: str, basis: str, method: str, n: int, t: np.ndarray, ee: np.ndarray, pfe: np.ndarray
) -> pd.DataFrame:
    cols = {"netting_set": name, "basis": basis, "method": method, "n_train": n}
    return pd.DataFrame({**cols, "t": t, "ee": ee, "pfe_97_5": pfe})


def run_netting_set(
    cfg: dict[str, Any],
    name: str,
    ns: NettingSet,
    csa: CSA | None,
    credit: CreditCurve,
    sc: Scenarios,
    exposure_times: np.ndarray,
    discount: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame]]:
    """Accuracy rows, timing rows and profiles of every surrogate on one netting set."""
    mcfg = cfg["ml"]
    seed = int(cfg["seed"])
    n_train = int(mcfg["n_train_paths"])
    runs = [(m, n_train) for m in ("poly", "lgbm_node", "lgbm_global")]
    runs += [("amc", int(n)) for n in mcfg["amc_train_paths"]]
    trades = list(ns.trades)
    n_grid = len(sc.times)
    bases = [("uncollateralized", None)] + ([("collateralized", csa)] if csa else [])

    v, reprice_s = _timed(_reprice, trades, sc)
    train: dict[int, tuple[Scenarios, float]] = {}
    labels: dict[tuple[str, int], tuple[np.ndarray, float]] = {}
    acc, tim, prof = [], [], []
    for method, n in runs:
        if n not in train:
            off = seed + int(mcfg["train_seed_offset"]) + n
            args = (sc.model, sc.fx_spec, sc.eq_spec, sc.corr, sc.times, n, off, sc.antithetic)
            train[n] = _timed(simulate, *args)
        tsc, sim_s = train[n]
        kind = "cash flows" if method == "amc" else "exact values"
        if (kind, n) not in labels:
            label_fn = discounted_future_cashflows if kind == "cash flows" else _reprice
            labels[kind, n] = _timed(label_fn, trades, tsc)
        y, label_s = labels[kind, n]
        model = make_surrogate(method, mcfg, seed)
        _, fit_s = _timed(model.fit, build_features(trades, tsc), y)
        vh, predict_s = _timed(_predict, model, trades, sc)
        # the pricer's cost on the training paths scales with the pricer; the rest does not
        n_label = 0 if kind == "cash flows" else n
        overhead = sim_s + fit_s + predict_s + (label_s if kind == "cash flows" else 0.0)
        tim.append(
            {
                "netting_set": name,
                "method": method,
                "labels": kind,
                "n_train": n,
                "n_paths": sc.n_paths,
                "n_grid": n_grid,
                "train_sim_s": sim_s,
                "train_labels_s": label_s,
                "fit_s": fit_s,
                "predict_s": predict_s,
                "reprice_s": reprice_s,
                "speedup_predict": reprice_s / predict_s,
                "speedup_total": reprice_s / (sim_s + label_s + fit_s + predict_s),
                "pricer_us": 1e6 * reprice_s / (sc.n_paths * n_grid),
                "breakeven_us": breakeven_cost_us(overhead, sc.n_paths, n_label, n_grid),
            }
        )
        for basis, c in bases:
            err, p = compare_exposure(v, vh, sc, exposure_times, discount, c, credit, ns.maturity)
            acc.append({"netting_set": name, "basis": basis, "method": method, "labels": kind,
                        "n_train": n, **err})  # fmt: skip
            if (method, n) == runs[0]:  # the exact profile once per basis
                prof.append(_profile_frame(name, basis, "full repricing", 0, exposure_times,
                                           p["ee_exact"], p["pfe_exact"]))  # fmt: skip
            prof.append(_profile_frame(name, basis, method, n, exposure_times, p["ee"],
                                       p["pfe_97_5"]))  # fmt: skip
    return acc, tim, prof


def run_ml(
    cfg: dict[str, Any],
    ns_items: list[tuple[str, NettingSet, CSA | None, CreditCurve]],
    sc: Scenarios,
    exposure_times: np.ndarray,
) -> MLRun:
    """Every surrogate on every netting set; see the module docstring."""
    disc = sc.discount()[:, [sc.index(t) for t in exposure_times]]
    acc, tim, prof = [], [], []
    for name, ns, csa, credit in ns_items:
        a, t, p = run_netting_set(cfg, name, ns, csa, credit, sc, exposure_times, disc)
        acc += a
        tim += t
        prof += p
    return MLRun(
        accuracy=pd.DataFrame(acc),
        timings=pd.DataFrame(tim),
        profiles=pd.concat(prof, ignore_index=True),
    )
