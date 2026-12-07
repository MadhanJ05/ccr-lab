"""Ongoing model monitoring: one table of metrics, each with a green, amber or red status.

Metrics, as of the valuation date:

- Monte Carlo error: the largest standard error of EPE and of CVA relative to its value,
  over netting sets and bases.
- Model checks: the largest curve repricing error, the largest |z| of the Hull-White
  martingale test and of the pooled FX and SPY martingale tests, and the RMSE of the
  Hull-White vol fit.
- Backtests: PFE exceedances of each netting set (monthly start dates, 97.5%) and VaR
  exceptions (250 days, 99%). Their status is the traffic-light zone of the count, with
  the bounds from the binomial rule in ``backtest.traffic_light``.
- Parameter drift: realized volatility over the last ``recent_vol_days`` against the
  calibrated model (rates: the average ratio over the Hull-White fit tenors of the
  realized zero-rate vol to the model vol sigma B(tau) / tau), and the largest change of
  a correlation over the last ``recent_corr_days`` against the calibrated matrix. Also
  whether the Hull-White mean reversion sits at a bound of its fit.
- Data quality: error exceptions on valuation inputs in the snapshot, warnings on
  valuation inputs in the last ``dq_recent_bdays`` business days, and stale feeds.
- Operations: the run time of the Phase 1 stages against the 2-minute target.

Thresholds are in ``monitoring.thresholds`` of the config: ``max`` metrics are green up
to ``green`` and amber up to ``amber``; ``band`` metrics are green inside the ``green``
range and amber inside the ``amber`` range. Anything else is red.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ccr.backtest import stats
from ccr.backtest.history import History
from ccr.models.calibration import a_at_bound, hw_model_vol
from ccr.models.params import MarketParams

STATUS_ORDER = {"green": 0, "amber": 1, "red": 2}


def status(value: float, rule: dict[str, Any]) -> str:
    """Green, amber or red for ``value`` under a ``max`` or ``band`` rule."""
    kind = rule["kind"]
    if kind == "max":
        if value <= float(rule["green"]):
            return "green"
        return "amber" if value <= float(rule["amber"]) else "red"
    if kind == "band":
        g, a = rule["green"], rule["amber"]
        if float(g[0]) <= value <= float(g[1]):
            return "green"
        return "amber" if float(a[0]) <= value <= float(a[1]) else "red"
    raise ValueError(f"unknown threshold kind {kind!r}")


def _fmt(x: float, unit: str) -> str:
    return f"{100 * x:g}%" if unit == "fraction" else f"{x:g}"


def _bounds(rule: dict[str, Any], unit: str) -> tuple[str, str]:
    """Threshold text in the metric's display unit (fractions as percent)."""
    if rule["kind"] == "max":
        return f"<= {_fmt(rule['green'], unit)}", f"<= {_fmt(rule['amber'], unit)}"
    g, a = rule["green"], rule["amber"]
    return (
        f"{_fmt(g[0], unit)} to {_fmt(g[1], unit)}",
        f"{_fmt(a[0], unit)} to {_fmt(a[1], unit)}",
    )


def parameter_drift(
    h: History, mp: MarketParams, vd: pd.Timestamp, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Recent realized vols over calibrated vols, and the largest correlation change."""
    m = cfg["monitoring"]
    ccfg = cfg["calibration"]
    ppy = float(ccfg["periods_per_year"])
    nv, nc = int(m["recent_vol_days"]), int(m["recent_corr_days"])
    fit = [float(t) for t in ccfg["hw_fit_tenors"]]
    z = h.zeros.loc[:vd, fit].diff().dropna().iloc[-nv:]
    model = hw_model_vol(mp.value("hw_a"), mp.value("hw_sigma"), np.asarray(fit))
    rates = float(np.mean(z.std(ddof=1).to_numpy() * np.sqrt(ppy) / model))

    def recent_vol(s: pd.Series) -> float:
        r = np.log(s.loc[:vd]).diff().dropna().iloc[-nv:]
        return float(r.std(ddof=1) * np.sqrt(ppy))

    proxy = float(ccfg["rate_proxy_tenor"])
    lv = pd.concat(
        [
            h.zeros.loc[:vd, proxy].rename("rates"),
            h.fx.loc[:vd].rename("fx"),
            h.spy_adj.loc[:vd].rename("equity"),
        ],
        axis=1,
    ).dropna()
    ch = pd.DataFrame(
        {
            "rates": lv["rates"].diff(),
            "fx": np.log(lv["fx"]).diff(),
            "equity": np.log(lv["equity"]).diff(),
        }
    ).dropna()
    recent_corr = ch.iloc[-nc:].corr().to_numpy()
    iu = np.triu_indices(3, 1)
    diff = np.abs(recent_corr - mp.corr)[iu]
    k = int(np.argmax(diff))
    names = list(ch.columns)
    fit_rows = [r for r in mp.hw_vol_fit if r["used_in_fit"]]
    rmse = float(np.sqrt(np.mean([(r["model_vol_bp"] - r["hist_vol_bp"]) ** 2 for r in fit_rows])))
    return {
        "hw_fit_rmse_bp": rmse,
        "hw_a_at_bound": a_at_bound(mp.value("hw_a")),
        "vol_ratio_rates": rates,
        "vol_ratio_fx": recent_vol(h.fx) / mp.value("fx_vol"),
        "vol_ratio_equity": recent_vol(h.spy_adj) / mp.value("equity_vol"),
        "corr_drift": float(diff[k]),
        "corr_drift_pair": f"{names[iu[0][k]]}-{names[iu[1][k]]}",
        "corr_drift_recent": float(recent_corr[iu][k]),
        "corr_drift_calibrated": float(mp.corr[iu][k]),
    }


def dq_counts(exceptions: pd.DataFrame, vd: pd.Timestamp, cfg: dict[str, Any]) -> dict[str, float]:
    """Data-quality exception counts on the valuation inputs."""
    req = set(cfg["data"]["required_for_valuation"]) | {"SPY_ADJ"}
    e = exceptions[exceptions["series_id"].isin(req)].copy()
    e["date"] = pd.to_datetime(e["date"])
    start = vd - pd.tseries.offsets.BDay(int(cfg["monitoring"]["dq_recent_bdays"]))
    recent = e[(e["date"] > start) & (e["date"] <= vd)]
    return {
        "dq_errors": float((e["severity"] == "error").sum()),
        "dq_warnings_recent": float((recent["severity"] == "warning").sum()),
        "stale_feeds": float((e["check"] == "stale_feed").sum()),
    }


def monitoring_report(
    cfg: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    drift: dict[str, Any],
    dq: dict[str, float],
    runtime_s: float | None = None,
) -> pd.DataFrame:
    """The monitoring table. ``tables`` holds exposure_summary, cva, curve_repricing,
    martingale_test, fx_equity_martingale_pooled, backtest_pfe_summary and
    backtest_var_summary; ``drift`` comes from ``parameter_drift``, ``dq`` from
    ``dq_counts``; ``runtime_s`` is the Phase 1 run time (omitted when None)."""
    th = cfg["monitoring"]["thresholds"]
    tl = cfg["backtest"]["traffic_light"]
    rows: list[dict[str, Any]] = []

    def add(metric: str, desc: str, value: float, unit: str, area: str) -> None:
        rule = th[metric]
        green, amber = _bounds(rule, unit)
        rows.append(
            {
                "area": area,
                "metric": metric,
                "description": desc,
                "value": value,
                "unit": unit,
                "green": green,
                "amber": amber,
                "status": status(value, rule),
            }
        )

    ex, cva = tables["exposure_summary"], tables["cva"]
    add(
        "mc_rel_se_epe",
        "largest Monte Carlo SE of EPE, relative to EPE",
        float((ex["epe_se"] / ex["epe"]).max()),
        "fraction",
        "Monte Carlo",
    )
    add(
        "mc_rel_se_cva",
        "largest Monte Carlo SE of CVA, relative to CVA",
        float((cva["cva_se"] / cva["cva"]).max()),
        "fraction",
        "Monte Carlo",
    )
    add(
        "curve_repricing_bp",
        "largest repricing error of the 11 Treasury inputs",
        float(tables["curve_repricing"]["error_bp"].abs().max()),
        "bp",
        "Model checks",
    )
    add(
        "martingale_max_z",
        "largest absolute z-score of the Hull-White martingale test",
        float(tables["martingale_test"]["z"].abs().max()),
        "standard errors",
        "Model checks",
    )
    po = tables["fx_equity_martingale_pooled"]
    add(
        "martingale_pooled_max_z",
        "largest absolute z-score of the FX and SPY martingale tests, pooled seeds",
        float(max(po["fx_z_pooled"].abs().max(), po["equity_z_pooled"].abs().max())),
        "standard errors",
        "Model checks",
    )
    add(
        "hw_fit_rmse_bp",
        "RMSE of the Hull-White vol fit at the fit tenors (2Y to 10Y)",
        float(drift["hw_fit_rmse_bp"]),
        "bp",
        "Model checks",
    )

    pfe = tables["backtest_pfe_summary"]
    pfe = pfe[(pfe["frequency"] == "monthly") & (pfe["kind"] == "netting set")]
    for r in pfe.itertuples():
        amber_from, red_from = stats.zone_bounds(int(r.n), r.expected / r.n, **tl)
        rows.append(
            {
                "area": "Backtests",
                "metric": f"pfe_exceedances_{r.portfolio}",
                "description": (
                    f"PFE 97.5% backtest, netting set {r.portfolio}: exceedances in {r.n} "
                    f"monthly windows (expected {r.expected:.1f})"
                ),
                "value": float(r.x_hi),
                "unit": "count",
                "green": f"<= {amber_from - 1}",
                "amber": f"<= {red_from - 1}",
                "status": r.zone_hi,
            }
        )
    var = tables["backtest_var_summary"].iloc[0]
    rows.append(
        {
            "area": "Backtests",
            "metric": "var_exceptions",
            "description": (
                f"99% VaR backtest: exceptions in {int(var['n'])} days "
                f"(expected {var['expected']:.1f})"
            ),
            "value": float(var["exceptions"]),
            "unit": "count",
            "green": f"<= {int(var['amber_from']) - 1}",
            "amber": f"<= {int(var['red_from']) - 1}",
            "status": var["zone"],
        }
    )

    m = cfg["monitoring"]
    nv, nc = int(m["recent_vol_days"]), int(m["recent_corr_days"])
    add(
        "vol_ratio_rates",
        f"realized zero-rate vol (2Y-10Y, last {nv} days) over the Hull-White model vol",
        drift["vol_ratio_rates"],
        "ratio",
        "Parameter drift",
    )
    add(
        "vol_ratio_fx",
        f"realized EUR/USD vol (last {nv} days) over the calibrated vol",
        drift["vol_ratio_fx"],
        "ratio",
        "Parameter drift",
    )
    add(
        "vol_ratio_equity",
        f"realized SPY vol (last {nv} days) over the calibrated vol",
        drift["vol_ratio_equity"],
        "ratio",
        "Parameter drift",
    )
    add(
        "corr_drift",
        f"largest change of a correlation (last {nc} days against the calibration): "
        f"{drift['corr_drift_pair']}, {drift['corr_drift_calibrated']:+.2f} to "
        f"{drift['corr_drift_recent']:+.2f}",
        drift["corr_drift"],
        "correlation",
        "Parameter drift",
    )
    add(
        "hw_a_at_bound",
        "Hull-White mean reversion at a bound of its fit (1 = yes)",
        float(drift["hw_a_at_bound"]),
        "flag",
        "Parameter drift",
    )
    add(
        "dq_errors",
        "error exceptions on valuation inputs in the snapshot",
        dq["dq_errors"],
        "count",
        "Data quality",
    )
    add(
        "dq_warnings_recent",
        f"warnings on valuation inputs in the last {int(m['dq_recent_bdays'])} business days",
        dq["dq_warnings_recent"],
        "count",
        "Data quality",
    )
    add(
        "stale_feeds",
        "valuation inputs older than their publication lag limit at snapshot time",
        dq["stale_feeds"],
        "count",
        "Data quality",
    )
    if runtime_s is not None:
        add(
            "runtime_phase1_s",
            "run time of the Phase 1 stages (load to CVA, 10,000 paths)",
            float(runtime_s),
            "seconds",
            "Operations",
        )
    return pd.DataFrame(rows)


def overall(report: pd.DataFrame) -> str:
    """Worst status in the report."""
    return max(report["status"], key=lambda s: STATUS_ORDER[s])
