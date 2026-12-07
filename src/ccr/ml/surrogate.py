"""Surrogate pricers: fit on training paths, predict netting-set value on new paths.

Each surrogate learns V(t, state) from a training simulation and predicts it on the
production paths, in place of the analytic pricers. Three designs:

    NodePolynomial    one least-squares fit per grid time on a full polynomial basis of
                      the active state features (standardized), degree d. This is the
                      regression of the Longstaff-Schwartz method; fitted to the exact
                      values it is a surrogate pricer, fitted to discounted future cash
                      flows (``discounted_future_cashflows``) it is American Monte Carlo.
    NodeLightGBM      one gradient-boosted tree ensemble per grid time on the same
                      features, with linear models in the leaves (``linear_tree``).
    GlobalLightGBM    one ensemble for all grid times, with t as an input. The target is
                      standardized per grid time with the training mean and standard
                      deviation, so every date has the same weight. LightGBM bins every
                      input (255 bins by default); t gets one bin per grid time, otherwise
                      neighbouring dates, such as the two sides of a payment date, would
                      share a bin and a prediction.

Labels and predictions are USD values on every path and grid time, shape
(n_paths, n_times). A grid time where the label does not vary (time 0, dates after the
last maturity) is predicted by its training mean.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ccr.ml.features import StateFeatures

Array = NDArray[np.float64]


def _constant(y: Array) -> bool:
    """True if a label column does not vary (up to float noise)."""
    return bool(np.ptp(y) <= 1e-9 * max(1.0, float(np.abs(y).max())))


def monomials(k: int, degree: int) -> list[tuple[int, ...]]:
    """Exponent index tuples of every monomial in k variables up to ``degree``.

    () is the constant; (0, 0, 1) is z0^2 z1. There are C(k + degree, degree).
    """
    out: list[tuple[int, ...]] = [()]
    for d in range(1, degree + 1):
        out += list(itertools.combinations_with_replacement(range(k), d))
    return out


def poly_basis(z: Array, degree: int) -> Array:
    """Every monomial of the columns of ``z`` up to ``degree``, shape (n, C(k + d, d)).

    Built incrementally: each monomial is a lower-degree one times one variable.
    """
    z = np.atleast_2d(np.asarray(z, dtype=float))
    cols: dict[tuple[int, ...], Array] = {(): np.ones(z.shape[0])}
    for m in monomials(z.shape[1], degree)[1:]:
        cols[m] = cols[m[:-1]] * z[:, m[-1]]
    return np.column_stack(list(cols.values()))


@dataclass
class _Node:
    """Fitted model at one grid time: feature columns, scaling, and the model."""

    cols: list[int]
    mu: Array
    sd: Array
    model: Any  # coefficient vector, LightGBM booster, or a float for a constant node


def _scaled_inputs(f: StateFeatures, i: int, ref: _Node | None = None) -> tuple[_Node, Array]:
    """Active, non-constant features at grid time i, standardized.

    Fitting (``ref`` None) drops features that do not vary on the training paths and
    stores their mean and standard deviation; predicting reuses them.
    """
    if ref is not None:
        z = f.values[:, i, ref.cols]
        return ref, (z - ref.mu) / ref.sd
    cols, z = f.at(i)
    sd = z.std(axis=0)
    keep = sd > 1e-12 * np.maximum(1.0, np.abs(z).max(axis=0))
    cols = [c for c, k in zip(cols, keep, strict=True) if k]
    z, sd = z[:, keep], sd[keep]
    mu = z.mean(axis=0)
    return _Node(cols, mu, sd, None), (z - mu) / sd


@dataclass
class NodePolynomial:
    """Least-squares polynomial regression at each grid time."""

    degree: int = 3
    nodes: list[_Node] = field(default_factory=list, repr=False)

    def fit(self, f: StateFeatures, y: Array) -> NodePolynomial:
        self.nodes = []
        for i in range(len(f.times)):
            node, z = _scaled_inputs(f, i)
            if _constant(y[:, i]) or not node.cols:
                node.model = float(y[:, i].mean())
            else:
                b = poly_basis(z, self.degree)
                node.model = np.linalg.lstsq(b, y[:, i], rcond=None)[0]
            self.nodes.append(node)
        return self

    def predict(self, f: StateFeatures) -> Array:
        out = np.empty((f.n_paths, len(f.times)))
        for i, node in enumerate(self.nodes):
            if isinstance(node.model, float):
                out[:, i] = node.model
            else:
                _, z = _scaled_inputs(f, i, node)
                out[:, i] = poly_basis(z, self.degree) @ node.model
        return out


def _lgb_params(params: dict[str, Any], seed: int) -> dict[str, Any]:
    """LightGBM parameters with reproducibility switches set."""
    return {
        "objective": "regression",
        "verbose": -1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        **params,
    }


@dataclass
class NodeLightGBM:
    """A gradient-boosted tree ensemble at each grid time."""

    params: dict[str, Any]
    n_rounds: int
    seed: int = 0
    nodes: list[_Node] = field(default_factory=list, repr=False)

    def fit(self, f: StateFeatures, y: Array) -> NodeLightGBM:
        import lightgbm as lgb

        p = _lgb_params(self.params, self.seed)
        self.nodes = []
        for i in range(len(f.times)):
            node, z = _scaled_inputs(f, i)
            if _constant(y[:, i]) or not node.cols:
                node.model = float(y[:, i].mean())
            else:
                node.model = lgb.train(p, lgb.Dataset(z, y[:, i]), self.n_rounds)
            self.nodes.append(node)
        return self

    def predict(self, f: StateFeatures) -> Array:
        out = np.empty((f.n_paths, len(f.times)))
        for i, node in enumerate(self.nodes):
            if isinstance(node.model, float):
                out[:, i] = node.model
            else:
                _, z = _scaled_inputs(f, i, node)
                out[:, i] = node.model.predict(z)
        return out


@dataclass
class GlobalLightGBM:
    """One gradient-boosted tree ensemble for every grid time, t as an input."""

    params: dict[str, Any]
    n_rounds: int
    seed: int = 0
    mean: Array = field(default_factory=lambda: np.zeros(0), repr=False)
    std: Array = field(default_factory=lambda: np.zeros(0), repr=False)
    fitted: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, bool), repr=False)
    booster: Any = field(default=None, repr=False)

    def _design(self, f: StateFeatures) -> Array:
        t = np.broadcast_to(f.times[None, :, None], (f.n_paths, len(f.times), 1))
        x = np.concatenate([t, f.values], axis=-1)
        return x[:, self.fitted, :].reshape(-1, x.shape[-1])

    def time_bins(self, n_times: int) -> int:
        """Bins for t: one per grid time (at least LightGBM's default 255)."""
        return max(255, n_times + 1)

    def fit(self, f: StateFeatures, y: Array) -> GlobalLightGBM:
        import lightgbm as lgb

        self.mean = y.mean(axis=0)
        self.std = y.std(axis=0)
        self.fitted = np.array([not _constant(y[:, i]) for i in range(y.shape[1])])
        z = (y[:, self.fitted] - self.mean[self.fitted]) / self.std[self.fitted]
        p = _lgb_params(self.params, self.seed)
        p["max_bin_by_feature"] = [self.time_bins(len(f.times))] + [255] * len(f.names)
        self.booster = lgb.train(p, lgb.Dataset(self._design(f), z.reshape(-1)), self.n_rounds)
        return self

    def predict(self, f: StateFeatures) -> Array:
        out = np.broadcast_to(self.mean, (f.n_paths, len(f.times))).copy()
        pred = self.booster.predict(self._design(f)).reshape(f.n_paths, int(self.fitted.sum()))
        out[:, self.fitted] = self.mean[self.fitted] + self.std[self.fitted] * pred
        return out
