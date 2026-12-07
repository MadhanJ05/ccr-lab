"""The risk-factor state at a simulation date: the inputs of a surrogate pricer.

A netting set's value at grid time t is a function of the state of the simulation at t.
In this model the state is small:

    x        Hull-White state x(t). With the initial curve it fixes the whole curve at t:
             P(t, T) = A(t, T) exp(-B(t, T) (x(t) + phi(t))).
    fixing   the floating rate fixed at the start of the current coupon period of a swap,
             L_j = (1 / P(t_j, t_j + tau_j) - 1) / tau_j. It was set at an earlier date, so
             x(t) alone does not carry it. One feature per distinct floating schedule.
    log_fx   ln S(t), S = USD per EUR.
    log_spy  ln E(t), the SPY level.

A feature is active at t only while a trade that depends on it is alive: log_spy until
the last option expires, log_fx until the last FX forward expires, a fixing while a swap
on that schedule has a period running, x while any trade is alive. With the active
features the state is sufficient: the analytic pricers in ``ccr.products`` are
deterministic functions of (t, active features). A surrogate only has to learn that
function.

Units: x is a rate (decimal), fixings are simple rates (decimal), spots are logged USD
levels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ccr.models.scenario import Scenarios
from ccr.products.base import EPS, Product
from ccr.products.equity_option import EquityOption
from ccr.products.fx_forward import FXForward
from ccr.products.swap import InterestRateSwap

Array = NDArray[np.float64]


@dataclass(frozen=True)
class StateFeatures:
    """State features on every path and grid time.

    ``values`` has shape (n_paths, n_times, k); ``active`` has shape (n_times, k) and says
    which features the live trades depend on at each time.
    """

    names: tuple[str, ...]
    times: Array
    values: Array
    active: NDArray[np.bool_]

    @property
    def n_paths(self) -> int:
        return self.values.shape[0]

    def at(self, i: int) -> tuple[list[int], Array]:
        """Indices and values (n_paths, k_active) of the active features at grid time i."""
        cols = [j for j in range(len(self.names)) if self.active[i, j]]
        return cols, self.values[:, i, cols]


def current_fixing(swap: InterestRateSwap, sc: Scenarios) -> tuple[Array, NDArray[np.bool_]]:
    """Fixing of the period running at each grid time, shape (n_paths, n_times).

    The period running at t is the first one paying after t, as in ``InterestRateSwap.price``.
    The second array marks the times where a fixed period is running (after the first
    reset and before maturity); elsewhere the value is 0.
    """
    out = np.zeros((sc.n_paths, len(sc.times)))
    live = np.zeros(len(sc.times), dtype=bool)
    fixings: dict[int, Array] = {}
    for i, t in enumerate(sc.times):
        if t >= swap.maturity - EPS or t < swap.float_reset_times[0] - EPS:
            continue
        j = int(np.flatnonzero(swap.float_pay_times > t + EPS)[0])
        if j not in fixings:
            fixings[j] = swap.fixing(j, sc)
        out[:, i] = fixings[j]
        live[i] = True
    return out, live


def _schedule_key(swap: InterestRateSwap) -> tuple[float, ...]:
    return tuple(np.round(np.r_[swap.float_reset_times, swap.float_pay_times], 10))


def build_features(trades: Sequence[Product], sc: Scenarios) -> StateFeatures:
    """State features of a netting set on the paths of ``sc``."""
    t = sc.times
    n_t = len(t)

    def alive(products: Sequence[Product]) -> NDArray[np.bool_]:
        m = np.zeros(n_t, dtype=bool)
        for p in products:
            m |= t < p.maturity - EPS
        return m

    names: list[str] = ["x"]
    cols: list[Array] = [sc.x]
    act: list[NDArray[np.bool_]] = [alive(trades)]

    swaps = [p for p in trades if isinstance(p, InterestRateSwap)]
    schedules: dict[tuple[float, ...], InterestRateSwap] = {}
    for s in sorted(swaps, key=lambda s: -s.maturity):  # longest swap of each schedule first
        schedules.setdefault(_schedule_key(s), s)
    for k, s in enumerate(schedules.values()):
        group = [p for p in swaps if _schedule_key(p) == _schedule_key(s)]
        fix, running = current_fixing(s, sc)
        names.append("fixing" if len(schedules) == 1 else f"fixing_{k + 1}")
        cols.append(fix)
        act.append(running & alive(group))

    fx = [p for p in trades if isinstance(p, FXForward)]
    if fx:
        names.append("log_fx")
        cols.append(np.log(sc.fx))
        act.append(alive(fx))
    eq = [p for p in trades if isinstance(p, EquityOption)]
    if eq:
        names.append("log_spy")
        cols.append(np.log(sc.equity))
        act.append(alive(eq))
    return StateFeatures(
        names=tuple(names),
        times=np.asarray(t, dtype=float),
        values=np.stack(cols, axis=-1),
        active=np.stack(act, axis=-1),
    )


def discounted_future_cashflows(trades: Sequence[Product], sc: Scenarios) -> Array:
    """Pathwise value of the cash flows strictly after each grid time, shape (n_paths, n_times).

    Y(t_i) = sum over t_j > t_i of CF(t_j) D(0, t_j) / D(0, t_i). Its conditional
    expectation given the state at t_i is the netting set value V(t_i) (ex cash flow at
    t_i, like the pricers), so it is an unbiased but noisy label: the regression target of
    the Longstaff-Schwartz (American Monte Carlo) approach, which needs no pricer at all.
    """
    cf = np.sum([p.cashflows(sc) for p in trades], axis=0)
    d = sc.discount()
    dcf = cf * d
    from_i = np.cumsum(dcf[:, ::-1], axis=1)[:, ::-1]  # sum over j >= i
    return (from_i - dcf) / d
