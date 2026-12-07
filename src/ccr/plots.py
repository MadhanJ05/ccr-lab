"""Shared figure style and the report figures.

Style rules (applied to every figure): categorical colours in a fixed order, thin 2px
lines, solid hairline grid, recessive axes, one y-axis per panel (no dual axes), a legend
for two or more series plus direct labels on line ends.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# Categorical slots in fixed order (validated palette, light surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": INK_2,
    "lines.linewidth": 1.6,
    "lines.markersize": 6,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.facecolor": SURFACE,
}


def save(fig: Figure, path: Path) -> Path:
    """Write ``fig`` to ``path`` (PNG) and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _end_label(ax, x: float, y: float, text: str, color_dot: str | None, dy: float = 0.0) -> None:
    """Direct label at a line end: text in secondary ink, an optional dot carries the colour."""
    if color_dot is not None:
        ax.plot([x], [y], "o", ms=4, color=color_dot, clip_on=False, zorder=5)
    ax.annotate(
        text,
        (x, y),
        xytext=(6, dy),
        textcoords="offset points",
        va="center",
        fontsize=8.5,
        color=INK_2,
        annotation_clip=False,
    )


def plot_curve(
    curve,
    repricing,
    valuation_date,
    path: Path,
    t_max: float = 30.0,
    longest_trade_years: float | None = None,
) -> Path:
    """Two panels: (a) CMT quotes, zero rates and forwards in percent; (b) discount factors.

    If ``longest_trade_years`` is given, a hairline marks it and the largest forward beyond
    it is annotated as a known artifact (see docs/notes/curves.md).
    """
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]}
        )
        t = np.linspace(1e-4, t_max, 3001)
        zero = 100 * np.asarray(curve.zero(t))
        fwd = 100 * np.asarray(curve.inst_fwd(t))
        ax1.plot(t, fwd, color=SERIES[1], drawstyle="steps-post", label="Instantaneous forward")
        ax1.plot(t, zero, color=SERIES[0], label="Zero rate (cont. comp.)")
        ax1.plot(
            repricing["t"],
            repricing["market_yield_pct"],
            "o",
            color=SERIES[2],
            mec=SURFACE,
            mew=1.5,
            ms=7,
            label="CMT quote (BEY / par yield)",
            zorder=4,
        )
        offsets = {"1M": (9, 0), "2Y": (0, -13), "5Y": (0, -13), "10Y": (0, -13), "20Y": (-14, -6)}
        for _, r in repricing.iterrows():
            if r["tenor"] in offsets:
                ax1.annotate(
                    r["tenor"],
                    (r["t"], r["market_yield_pct"]),
                    xytext=offsets[r["tenor"]],
                    textcoords="offset points",
                    ha="left" if r["tenor"] == "1M" else "center",
                    va="center",
                    fontsize=7.5,
                    color=INK_2,
                )
        _end_label(ax1, t[-1], zero[-1], "Zero", None, dy=-6)  # dot would hide the 30Y quote
        _end_label(ax1, t[-1], fwd[-1], "Forward", SERIES[1], dy=6)
        ax1.set_xlim(0, t_max)
        ax1.set_xlabel("Maturity (years)")
        ax1.set_ylabel("Rate (%)")
        ax1.set_title("Treasury curve: quotes, zero rates and forwards")
        ax1.legend(loc="lower right")
        if longest_trade_years is not None:
            ax1.axvline(longest_trade_years, color=AXIS, lw=0.9, zorder=1)
            ax1.annotate(
                f"Longest trade: {longest_trade_years:g}Y",
                (longest_trade_years, ax1.get_ylim()[1]),
                xytext=(-4, -4),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=8,
                color=INK_2,
            )
            beyond = t > longest_trade_years
            i_pk = int(np.flatnonzero(beyond)[np.argmax(fwd[beyond])])
            ax1.annotate(
                f"Known artifact: forward peaks at {fwd[i_pk]:.2f}%\n"
                "because the 20Y quote sits above the 30Y.\n"
                "No trade reaches it.",
                (t[i_pk], fwd[i_pk]),
                xytext=(0.695, 0.985),
                textcoords="axes fraction",
                ha="left",
                va="top",
                fontsize=8,
                color=INK_2,
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8},
            )

        df = np.asarray(curve.df(t))
        ax2.plot(t, df, color=SERIES[0])
        _end_label(ax2, t[-1], df[-1], f"{df[-1]:.3f}", SERIES[0])
        ax2.set_xlim(0, t_max)
        ax2.set_ylim(0, 1.02)
        ax2.set_xlabel("Maturity (years)")
        ax2.set_ylabel("P(0, t)")
        ax2.set_title("Discount factor")

        fig.suptitle(
            f"Bootstrapped from FRED CMT yields on {valuation_date:%Y-%m-%d}, "
            f"{curve.interpolation.replace('_', '-')} interpolation",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


# Sequential blue steps for percentile bands (light = outer band).
BAND_OUTER = "#cce3fd"
BAND_INNER = "#84b9f3"
BAND_LINE = "#1b64be"


def _fan(ax, t, paths, scale: float = 1.0) -> None:
    q = np.percentile(paths * scale, [2.5, 25, 50, 75, 97.5], axis=0)
    ax.fill_between(t, q[0], q[4], color=BAND_OUTER, lw=0, label="95% band")
    ax.fill_between(t, q[1], q[3], color=BAND_INNER, lw=0, label="50% band")
    ax.plot(t, q[2], color=BAND_LINE, lw=1.6, label="Median")
    for val, lab in [(q[4][-1], "97.5%"), (q[2][-1], "50%"), (q[0][-1], "2.5%")]:
        ax.annotate(
            lab,
            (t[-1], val),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            color=INK_2,
            annotation_clip=False,
        )
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Horizon (years)")


def plot_risk_factors(sc, valuation_date, path: Path) -> Path:
    """Fan charts of the simulated short rate, EUR/USD and SPY (one y-axis per panel)."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        t = sc.times
        _fan(axes[0], t, sc.short_rate(), 100.0)
        axes[0].set_ylabel("Short rate (%)")
        axes[0].set_title("USD short rate (Hull-White)")
        axes[0].legend(loc="upper left")
        _fan(axes[1], t, sc.fx)
        axes[1].set_ylabel("USD per EUR")
        axes[1].set_title("EUR/USD")
        _fan(axes[2], t, sc.equity)
        axes[2].set_ylabel("USD")
        axes[2].set_title("SPY")
        fig.suptitle(
            f"{sc.n_paths:,} simulated paths from {valuation_date:%Y-%m-%d}; "
            f"Hull-White a = {sc.model.a:.4f}, sigma = {1e4 * sc.model.sigma:.0f} bp; "
            f"FX vol {100 * sc.fx_spec.vol:.1f}%, SPY vol {100 * sc.eq_spec.vol:.1f}%",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def plot_exposure(profiles, valuation_date, n_paths: int, path: Path) -> Path:
    """EE and PFE 97.5% profiles in USD millions, one y-axis per panel.

    Colour = collateral basis (blue uncollateralized, orange collateralized); line style =
    metric (solid EE, dashed PFE 97.5%). One shared legend above the panels.
    """
    from matplotlib.lines import Line2D

    colors = {"uncollateralized": SERIES[0], "collateralized": SERIES[1]}
    dash = (0, (4, 2))

    def line(ax, p, metric: str) -> None:
        y = p.ee if metric == "ee" else p.pfe[0.975]
        ax.plot(p.times, y / 1e6, color=colors[p.basis], lw=1.4, ls="-" if metric == "ee" else dash)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
        a_unc, a_col = profiles["A", "uncollateralized"], profiles["A", "collateralized"]
        b = profiles["B", "uncollateralized"]
        for p in (a_unc, a_col):
            line(axes[0], p, "ee")
            line(axes[1], p, "pfe")
        line(axes[2], b, "pfe")
        line(axes[2], b, "ee")
        axes[0].set_title("Netting set A: EE")
        axes[1].set_title("Netting set A: PFE 97.5%")
        axes[2].set_title("Netting set B (no CSA): EE and PFE 97.5%")
        for ax, mat in zip(axes, [a_unc.maturity, a_unc.maturity, b.maturity], strict=True):
            ax.set_xlabel("Horizon (years)")
            ax.set_ylabel("USD millions")
            ax.set_xlim(0, mat * 1.02)
            ax.set_ylim(0, None)
        handles = [
            Line2D([], [], color=colors["uncollateralized"], lw=1.6, label="EE, uncollateralized"),
            Line2D([], [], color=colors["collateralized"], lw=1.6, label="EE, collateralized"),
            Line2D(
                [],
                [],
                color=colors["uncollateralized"],
                lw=1.6,
                ls=dash,
                label="PFE 97.5%, uncollateralized",
            ),
            Line2D(
                [],
                [],
                color=colors["collateralized"],
                lw=1.6,
                ls=dash,
                label="PFE 97.5%, collateralized",
            ),
        ]
        fig.legend(handles=handles, loc="lower left", ncol=4, bbox_to_anchor=(0.01, 0.98))
        fig.suptitle(
            f"{n_paths:,} paths from {valuation_date:%Y-%m-%d}. Collateral: two-way VM, H = 0, "
            "MTA = $250k, MPoR = 10 business days. Collateralized spikes: the bank makes a "
            "payment while collateral still reflects the value before it.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def plot_attribution(profiles, table, valuation_date, n_paths: int, path: Path) -> Path:
    """Euler attribution: EE by trade for netting set A, CVA by trade for every basis.

    Colour = trade, the same in both panels. Contributions can be negative (a trade that
    lowers the netting set's exposure), so both panels keep a zero line.
    """
    trades = list(dict.fromkeys(table["trade_id"]))
    colors = {t: SERIES[i % len(SERIES)] for i, t in enumerate(trades)}
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1]}
        )

        # left: EE contributions over time, netting set A uncollateralized
        sel = profiles[(profiles["netting_set"] == "A") & (profiles["basis"] == "uncollateralized")]
        for tid, g in sel.groupby("trade_id", sort=False):
            ax1.plot(g["t"], g["ee_contribution"] / 1e6, color=colors[tid], lw=1.4, label=tid)
        total = sel.groupby("t", sort=True)["ee_contribution"].sum()
        ax1.plot(total.index, total / 1e6, color=INK, lw=1.8, label="Netting set EE")
        ax1.axhline(0, color=AXIS, lw=0.9, zorder=1)
        ax1.set_title("Netting set A, uncollateralized: EE by trade")
        ax1.set_xlabel("Horizon (years)")
        ax1.set_ylabel("USD millions")
        ax1.set_xlim(0, total.index.max() * 1.02)
        ax1.legend(loc="lower right", ncol=2)

        # right: CVA contributions, one group per (netting set, basis)
        groups = list(dict.fromkeys(zip(table["netting_set"], table["basis"], strict=True)))
        y, ticks, labels = 0.0, [], []
        for name, basis in groups:
            g = table[(table["netting_set"] == name) & (table["basis"] == basis)]
            head = y
            for _, r in g.iterrows():
                y += 1
                val = r["cva_contribution"] / 1e3
                ax2.barh(y, val, height=0.72, color=colors[r["trade_id"]])
                ax2.annotate(
                    f"{val:,.1f}",
                    (val, y),
                    xytext=(4 if val >= 0 else -4, 0),
                    textcoords="offset points",
                    ha="left" if val >= 0 else "right",
                    va="center",
                    fontsize=8,
                    color=INK_2,
                )
                ticks.append(y)
                labels.append(r["trade_id"])
            ax2.annotate(
                f"{name} {basis}: CVA {g['netting_set_cva'].iloc[0] / 1e3:,.1f}k",
                (0, head + 0.25),
                xycoords=("axes fraction", "data"),
                fontsize=8.5,
                color=INK,
                fontweight="bold",
                va="center",
            )
            y += 1.0
        ax2.set_yticks(ticks, labels)
        ax2.set_ylim(y - 0.4, -0.4)
        ax2.axvline(0, color=AXIS, lw=0.9, zorder=1)
        ax2.grid(axis="y", visible=False)
        ax2.set_title("CVA contribution by trade (USD thousands)")
        ax2.set_xlabel("USD thousands")
        lo, hi = ax2.get_xlim()
        ax2.set_xlim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
        fig.suptitle(
            f"Euler allocation, {n_paths:,} paths from {valuation_date:%Y-%m-%d}. Contributions "
            "add up to the netting set total; a negative value lowers it. A1 and A2 nearly offset "
            "(one rate factor), so before 2 years their parts are large and opposite while the "
            "total is small.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def plot_assumptions(table, valuation_date, n_paths: int, path: Path) -> Path:
    """CVA change per assumption, one panel per netting set and basis, shared rows.

    Bars are the relative CVA change against each row's reference (the base run, or the
    10-day MPoR row for the other MPoR rows). Colour = row kind.
    """
    from matplotlib.patches import Patch

    kinds = {
        "assumption": (SERIES[0], "Modelling assumption"),
        "regime": (SERIES[3], "Market regime"),
        "contrast": ("#a7a7a7", "Contrast (hazard held, not spread-consistent)"),
    }
    rows = table[table["scenario"] != table["reference"]]
    order = list(dict.fromkeys(rows["scenario"]))
    labels = dict(zip(rows["scenario"], rows["label"], strict=False))
    panels = list(dict.fromkeys(zip(rows["netting_set"], rows["basis"], strict=True)))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(12.5, 4.6), sharey=True)
        span = max(0.45, float(rows["pct_cva"].abs().max()) * 1.35)
        for ax, (name, basis) in zip(axes, panels, strict=True):
            sel = rows[(rows["netting_set"] == name) & (rows["basis"] == basis)]
            by_id = {r["scenario"]: r for _, r in sel.iterrows()}
            for y, sid in enumerate(order):
                if sid not in by_id:
                    ax.annotate(
                        "n/a",
                        (0, y),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=8,
                        color=AXIS,
                    )
                    continue
                r = by_id[sid]
                val = 100 * r["pct_cva"]
                ax.barh(y, val, height=0.7, color=kinds[r["kind"]][0])
                ax.annotate(
                    f"{val:+.1f}%",
                    (val, y),
                    xytext=(4 if val >= 0 else -4, 0),
                    textcoords="offset points",
                    ha="left" if val >= 0 else "right",
                    va="center",
                    fontsize=8,
                    color=INK_2,
                )
            ax.axvline(0, color=AXIS, lw=0.9, zorder=1)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(-100 * span, 100 * span)
            base_cva = float(
                table[
                    (table["scenario"] == "base")
                    & (table["netting_set"] == name)
                    & (table["basis"] == basis)
                ]["cva"].iloc[0]
            )
            ax.set_title(f"{name} {basis}\nbase CVA {base_cva / 1e3:,.1f}k", fontsize=10)
            ax.set_xlabel("CVA change (%)")
        axes[0].set_yticks(range(len(order)), [labels[s] for s in order])
        axes[0].set_ylim(len(order) - 0.4, -0.6)
        handles = [Patch(color=c, label=lab) for c, lab in kinds.values()]
        fig.legend(handles=handles, loc="lower left", ncol=3, bbox_to_anchor=(0.01, 0.99))
        fig.suptitle(
            f"{n_paths:,} paths from {valuation_date:%Y-%m-%d}. Change against the base run; "
            "MPoR rows against the 10-day MPoR on the same paths. Curve shifts and "
            "interpolation share random numbers with the base run.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def plot_sft(profiles, sweeps, valuation_date, n_paths: int, path: Path) -> Path:
    """Securities financing: EE profiles, then EPE against one input at a time.

    Colour = netting set (S1, S2, S3, the netted pair), the same in every panel. Each sweep
    panel shows EPE (the one-year average EE) and rings the base point.
    """
    names = list(dict.fromkeys(profiles["netting_set"]))
    colors = {n: SERIES[i % len(SERIES)] for i, n in enumerate(names)}

    def sweep_panel(ax, sweep: str, x_of, xlabel: str, title: str) -> None:
        sel = sweeps[sweeps["sweep"] == sweep]
        for tid, g in sel.groupby("netting_set", sort=False):
            g = g.assign(x=x_of(g)).sort_values("x")
            ax.plot(g["x"], g["epe"] / 1e3, color=colors[tid], marker="o", ms=4, lw=1.4, label=tid)
            b = g[g["is_base"]]
            ax.plot(b["x"], b["epe"] / 1e3, "o", ms=10, mfc="none", mec=INK_2, mew=1.0)
            last = g.iloc[-1]
            ax.annotate(
                tid,
                (last["x"], last["epe"] / 1e3),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=INK_2,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("EPE, USD thousands")
        ax.set_ylim(bottom=0)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
        ax = axes[0, 0]
        for name in names:
            g = profiles[profiles["netting_set"] == name]
            ax.plot(g["t"], g["ee"] / 1e3, color=colors[name], lw=1.4, label=name)
        ax.set_title("EE by netting set", fontsize=10)
        ax.set_xlabel("Horizon (years)")
        ax.set_ylabel("EE, USD thousands")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper center", ncol=len(names), bbox_to_anchor=(0.5, 1.0))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)

        sweep_panel(
            axes[0, 1], "mpor_business_days", lambda g: g["value"], "MPoR (business days)",
            "EPE vs margin period of risk",
        )  # fmt: skip
        sweep_panel(
            axes[0, 2], "margin", lambda g: 100 * g["margin"], "Collateral per USD lent (%)",
            "S1: EPE vs cash collateral level",
        )  # fmt: skip
        sel = sweeps[sweeps["sweep"] == "haircut"]
        if len(sel):
            sweep_panel(
                axes[1, 0], "haircut", lambda g: 100 * g["value"], "Repo haircut (%)",
                "S2: EPE vs haircut on the 10Y note",
            )  # fmt: skip
        sweep_panel(
            axes[1, 1], "collateral_maturity", lambda g: g["value"],
            "Treasury collateral maturity (years)", "S2: EPE vs collateral volatility (maturity)",
        )  # fmt: skip
        sweep_panel(
            axes[1, 2], "rates_equity_corr", lambda g: g["rho_lent_collateral"],
            "Correlation of SPY and 10Y note returns over the MPoR",
            "S3: EPE vs lent-collateral correlation",
        )  # fmt: skip
        vol = sweeps[sweeps["sweep"] == "equity_vol"]
        if len(vol):
            ins = axes[0, 2].inset_axes([0.55, 0.5, 0.42, 0.42])
            x, y = 100 * vol["value"], vol["epe"] / 1e3
            ins.plot(x, y, color=colors["S1"], marker="o", ms=3, lw=1.2)
            b = vol["is_base"].to_numpy()
            ins.plot(x[b], y[b], "o", ms=8, mfc="none", mec=INK_2, mew=1.0)
            ins.set_title("S1: EPE vs SPY vol (%)", fontsize=8, loc="left", fontweight="normal")
            ins.tick_params(labelsize=7)
            ins.set_ylim(bottom=0)
        fig.suptitle(
            f"Securities financing, {n_paths:,} paths from {valuation_date:%Y-%m-%d}, 1-year "
            "horizon, daily remargining, classical MPoR (base 5 business days). Rings mark the "
            "base terms. Sweeps change one input; trade-term sweeps reuse the base paths.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def plot_saccr(summary, trades, valuation_date, n_paths: int, path: Path) -> Path:
    """SA-CCR EAD by component against 1.4 x EEPE, per netting set; trade-level ratios.

    Left: one pair of bars per netting set and basis. The SA-CCR bar is split into
    alpha x RC and alpha x multiplier x each asset class add-on (they add up to EAD
    because the multiplier is applied to the sum). Right: each trade as its own netting
    set, SA-CCR EAD divided by 1.4 x its standalone EEPE.
    """
    parts = [
        ("rc", "RC", SERIES[3]),
        ("addon_ir", "IR add-on", SERIES[0]),
        ("addon_fx", "FX add-on", SERIES[1]),
        ("addon_eq", "Equity add-on", SERIES[2]),
    ]
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]}
        )
        ticks, labels = [], []
        for k, r in enumerate(summary.itertuples()):
            y = 3 * k
            left = 0.0
            for col, lab, color in parts:
                scale = r.alpha * (1.0 if col == "rc" else r.multiplier)
                w = scale * getattr(r, col) / 1e6
                # the margined cap scales every part down in proportion
                w *= r.ead / r.ead_uncapped if r.ead_uncapped > 0 else 1.0
                ax1.barh(y, w, left=left, height=0.8, color=color, label=lab if k == 0 else None)
                left += w
            ax1.annotate(
                f"{r.ead / 1e6:,.2f}",
                (left, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
            ax1.barh(y + 0.9, r.ead_imm / 1e6, height=0.8, color=INK_2,
                     label="1.4 x EEPE (simulation)" if k == 0 else None)  # fmt: skip
            ax1.annotate(
                f"{r.ead_imm / 1e6:,.2f}  (SA-CCR {r.ratio:.1f}x)",
                (r.ead_imm / 1e6, y + 0.9),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
            ticks.append(y + 0.45)
            labels.append(f"{r.netting_set} {r.basis}")
        ax1.set_yticks(ticks, labels)
        ax1.set_ylim(3 * len(summary) - 1.2, -0.8)
        ax1.grid(axis="y", visible=False)
        ax1.set_xlabel("EAD, USD millions")
        ax1.set_title("SA-CCR EAD by component vs 1.4 x EEPE")
        ax1.set_xlim(0, summary["ead"].max() / 1e6 * 1.35)
        ax1.legend(loc="lower right")

        t = trades.sort_values(["netting_set", "trade_id"])
        y = np.arange(len(t))
        ax2.barh(y, t["standalone_ratio"], height=0.7, color=SERIES[0])
        for yi, (ratio, ead) in enumerate(
            zip(t["standalone_ratio"], t["standalone_ead"], strict=True)
        ):
            ax2.annotate(
                f"{ratio:.1f}x  ({ead / 1e6:,.2f}mm)",
                (ratio, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
        ax2.axvline(1.0, color=AXIS, lw=0.9)
        ax2.set_yticks(
            y, [f"{a} {b}" for a, b in zip(t["trade_id"], t["asset_class"], strict=True)]
        )
        ax2.set_ylim(len(t) - 0.4, -0.6)
        ax2.grid(axis="y", visible=False)
        ax2.set_xlim(0, t["standalone_ratio"].max() * 1.45)
        ax2.set_xlabel("SA-CCR EAD / (1.4 x EEPE), each trade alone")
        ax2.set_title("Trade by trade")
        fig.suptitle(
            f"SA-CCR (CRE52) at {valuation_date:%Y-%m-%d} against the internal-model form "
            f"1.4 x EEPE from {n_paths:,} paths. A collateralized is margined (MPoR 10 "
            "business days); the others are unmargined.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def plot_stress(
    scenario, quarters, factors, worst: str, valuation_date, n_paths: int, path: Path
) -> Path:
    """Fed severely adverse scenario as instantaneous shocks.

    Left: the scenario's changes from its jump-off quarter, rates and the BBB spread in bp
    (top), equity and EUR/USD in percent (bottom). Right: CVA change against base for every
    quarter applied as a shock (top), and the worst quarter split by factor (bottom).
    """
    sc = scenario[scenario["quarter"] != "jump-off"].reset_index(drop=True)
    x = np.arange(len(sc))
    qlabels = [q.replace("Q", " Q") for q in sc["quarter"]]
    rows = (
        quarters[quarters["scenario"] != "base"][["netting_set", "basis"]]
        .drop_duplicates()
        .itertuples(index=False)
    )
    keys = [(r.netting_set, r.basis) for r in rows]
    colors = {k: SERIES[i] for i, k in enumerate(keys)}
    wi = list(sc["quarter"]).index(worst)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6))
        (a1, a3), (a2, a4) = axes
        for i, (col, lab) in enumerate(
            [
                ("d_t3m_bp", "3M Treasury"),
                ("d_t5y_bp", "5Y Treasury"),
                ("d_t10y_bp", "10Y Treasury"),
                ("d_bbb_spread_bp", "BBB spread"),
            ]  # fmt: skip
        ):
            a1.plot(x, sc[col], color=SERIES[i], label=lab)
        a1.axhline(0, color=AXIS, lw=0.9)
        a1.set_ylabel("change from jump-off, bp")
        a1.set_title("Scenario: rates and BBB spread")
        a1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.43), ncols=2)
        for i, (col, lab) in enumerate([("equity_return", "Equity (DJ Total Market)"),
                                        ("fx_return", "EUR/USD")]):  # fmt: skip
            a2.plot(x, 100 * sc[col], color=SERIES[i], label=lab)
        a2.axhline(0, color=AXIS, lw=0.9)
        a2.set_ylabel("change from jump-off, %")
        a2.set_title("Scenario: equity and EUR/USD")
        a2.legend(loc="lower right")
        for ax in (a1, a2):
            ax.set_xticks(x[::2], qlabels[::2])
            ax.axvline(wi, color=INK_2, lw=0.8, ls=":")

        for k in keys:
            q = quarters[(quarters["netting_set"] == k[0]) & (quarters["basis"] == k[1])]
            q = q[q["scenario"] != "base"].set_index("scenario").loc[sc["quarter"]]
            a3.plot(x, 100 * q["pct_cva"], color=colors[k], label=f"{k[0]} {k[1]}")
        a3.axvline(wi, color=INK_2, lw=0.8, ls=":")
        a3.annotate(
            f"worst quarter {qlabels[wi]}",
            (wi, a3.get_ylim()[1]),
            xytext=(4, -10),
            textcoords="offset points",
            fontsize=8,
            color=INK_2,
        )
        a3.set_xticks(x[::2], qlabels[::2])
        a3.set_ylabel("CVA change against base, %")
        a3.set_title("CVA with each quarter applied as an instantaneous shock")
        a3.legend(loc="upper right")

        f = factors[factors["scenario"] != "base"]
        cum = ["rates", "rates+fx", "rates+fx+equity", "all"]
        steps = ["Rates", "+ FX", "+ Equity", "+ Credit spread", "Total"]
        h = 0.8 / max(len(keys), 1)
        for j, k in enumerate(keys):
            g = f[(f["netting_set"] == k[0]) & (f["basis"] == k[1])].set_index("scenario")["d_cva"]
            levels = [0.0] + [float(g[c]) for c in cum]
            vals = [levels[i + 1] - levels[i] for i in range(len(cum))] + [levels[-1]]
            y = np.arange(len(steps)) + (j - (len(keys) - 1) / 2) * h
            a4.barh(y, [v / 1e3 for v in vals], height=h * 0.9, color=colors[k],
                    label=f"{k[0]} {k[1]}")  # fmt: skip
        a4.axvline(0, color=AXIS, lw=0.9)
        a4.set_yticks(np.arange(len(steps)), steps)
        a4.set_ylim(len(steps) - 0.5, -0.5)
        a4.grid(axis="y", visible=False)
        a4.set_xlabel("CVA change against base, USD thousands")
        a4.set_title(f"{qlabels[wi]}: CVA change added one factor at a time")
        a4.legend(loc="center right")
        first = pd.Period(sc["quarter"].iloc[0], freq="Q")
        jump = str(first - 1).replace("Q", " Q")
        fig.suptitle(
            f"Fed {first.year} supervisory severely adverse scenario, changes from its {jump} "
            f"jump-off applied to the market of {valuation_date:%Y-%m-%d}; booked trades, "
            f"{n_paths:,} paths, same random numbers as base.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)


def _pfe_band(ax, w: pd.DataFrame, title: str) -> None:
    """Model 2.5% to 97.5% band of the value change against the realized change ($mm)."""
    w = w.sort_values("start")
    x = w["start"]
    lo, hi = (w["q_lo"] - w["v0"]) / 1e6, (w["q_hi"] - w["v0"]) / 1e6
    real = (w["realized"] - w["v0"]) / 1e6
    ax.fill_between(x, lo, hi, step="mid", color=SERIES[0], alpha=0.18, lw=0,
                    label="model 2.5% to 97.5%")  # fmt: skip
    ax.plot(x, real, "o", ms=2.6, color=INK_2, label="realized")
    hit = w["exceed_hi"] | w["exceed_lo"]
    ax.plot(x[hit], real[hit], "o", ms=6, mfc="none", mec=SERIES[7], mew=1.4,
            label=f"outside the band ({int(w['exceed_hi'].sum())} above, "
            f"{int(w['exceed_lo'].sum())} below)")  # fmt: skip
    ax.axhline(0, color=AXIS, lw=0.9)
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y - 0.22 * (hi_y - lo_y), hi_y)  # room for the legend row
    ax.set_ylabel("1-month value change, USD mm")
    ax.set_title(title)
    ax.legend(loc="lower center", ncols=3, fontsize=8)


def plot_backtest(
    windows: pd.DataFrame,
    pfe_summary: pd.DataFrame,
    overlap: pd.DataFrame,
    var_days: pd.DataFrame,
    path: Path,
) -> Path:
    """PFE and VaR backtests.

    Top: each netting set's 1-month value change against the model band, monthly start
    dates. Middle left: exceedances per portfolio in each tail against the expected count.
    Middle right: daily realized P&L of the book against the 99% VaR and 97.5% ES.
    Bottom left: model over historical zero-rate vol at the shortest and longest fit
    tenor. Bottom right: exceedance rate with monthly windows, with overlapping weekly
    windows, and the range over the non-overlapping weekly subsamples.
    """
    mo = windows[windows["frequency"] == "monthly"]
    sm = pfe_summary[pfe_summary["frequency"] == "monthly"].reset_index(drop=True)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(12.5, 11.5))
        (a1, a2), (a3, a4), (a5, a6) = axes
        _pfe_band(a1, mo[mo["portfolio"] == "A"], "Netting set A: realized vs model, 1 month")
        _pfe_band(a2, mo[mo["portfolio"] == "B"], "Netting set B: realized vs model, 1 month")

        x = np.arange(len(sm))
        wd = 0.38
        a3.bar(x - wd / 2 - 0.01, sm["x_hi"], wd, color=SERIES[0], label="above 97.5%")
        a3.bar(x + wd / 2 + 0.01, sm["x_lo"], wd, color=SERIES[1], label="below 2.5%")
        exp = float(sm["expected"].iloc[0])
        a3.axhline(exp, color=INK_2, lw=1.0, ls="--")
        a3.annotate(f"expected {exp:.1f}", (len(sm) - 0.5, exp), xytext=(0, 3),
                    textcoords="offset points", ha="right", fontsize=8, color=INK_2)  # fmt: skip
        a3.set_xticks(x, sm["portfolio"])
        a3.set_ylabel("exceedances")
        a3.set_title(f"Exceedances in {int(sm['n'].iloc[0])} monthly windows")
        a3.set_ylim(0, 1.3 * max(sm["x_hi"].max(), sm["x_lo"].max()))
        a3.legend(loc="upper left", ncols=2)

        v = var_days.sort_values("date")
        a4.bar(v["date"], v["realized_pnl"] / 1e3, width=1.0, color=AXIS, label="realized P&L")
        a4.plot(v["date"], -v["var"] / 1e3, color=SERIES[0], lw=1.4, label="-VaR 99%")
        a4.plot(v["date"], -v["es"] / 1e3, color=SERIES[1], lw=1.0, ls="--", label="-ES 97.5%")
        e = v[v["exception"]]
        a4.plot(e["date"], e["realized_pnl"] / 1e3, "o", ms=6, mfc="none", mec=SERIES[7],
                mew=1.4, label=f"exception ({len(e)})")  # fmt: skip
        a4.axhline(0, color=AXIS, lw=0.9)
        a4.set_ylabel("1-day P&L of the book, USD thousands")
        a4.set_title(f"Historical VaR backtest, {len(v)} days")
        top = 1.1 * float(v["realized_pnl"].max()) / 1e3
        a4.set_ylim(-1.5 * float(v["var"].max()) / 1e3, top)
        a4.legend(loc="lower center", ncols=4)

        w = mo[mo["portfolio"] == "A"].sort_values("start")
        a5.plot(w["start"], w["model_hist_vol_short"], color=SERIES[0], label="2Y zero rate")
        a5.plot(w["start"], w["model_hist_vol_long"], color=SERIES[2], label="10Y zero rate")
        a5.axhline(1.0, color=AXIS, lw=0.9)
        bound = w["hw_a_at_bound"].to_numpy(bool)
        if bound.any():
            a5.fill_between(w["start"], 0, 1, where=bound, step="mid", color=INK_2, alpha=0.08,
                            lw=0, transform=a5.get_xaxis_transform(),
                            label="mean reversion at its lower bound")  # fmt: skip
        a5.set_ylabel("model vol / historical vol")
        a5.set_title("Hull-White fit: model over historical zero-rate vol")
        a5.legend(loc="upper right")

        o = overlap[overlap["tail"] == "hi"]
        names = list(sm["portfolio"])
        om = o[o["frequency"] == "monthly"].set_index("portfolio").loc[names]
        ow = o[o["frequency"] == "weekly"].set_index("portfolio").loc[names]
        sub_lo = ow["sub_x_min"] / ow["sub_n_min"]
        sub_hi = ow["sub_x_max"] / ow["sub_n_min"]
        k = int(ow["subsamples"].iloc[0])
        a6.vlines(x, 100 * sub_lo, 100 * sub_hi, color=SERIES[2], lw=4, alpha=0.5,
                  label=f"weekly, {k} non-overlapping subsamples")  # fmt: skip
        a6.plot(x - 0.12, 100 * om["rate"], "o", color=SERIES[0], label="monthly, no overlap")
        a6.plot(x + 0.12, 100 * ow["rate"], "D", ms=5, color=SERIES[1],
                label="weekly, overlapping")  # fmt: skip
        a6.axhline(2.5, color=INK_2, lw=1.0, ls="--")
        a6.set_xticks(x, names)
        a6.set_ylabel("exceedance rate above 97.5%, %")
        a6.set_title("Overlapping windows: same data, more noise")
        a6.set_ylim(0, 1.45 * max(om["rate"].max(), ow["rate"].max(), sub_hi.max()) * 100)
        a6.legend(loc="upper left", ncols=2)
        fig.tight_layout(h_pad=2.0)
        return save(fig, path)


ML_LINES = {
    ("poly", "exact values"): ("Polynomial per date", SERIES[0]),
    ("lgbm_node", "exact values"): ("LightGBM per date", SERIES[1]),
    ("lgbm_global", "exact values"): ("LightGBM, one model", SERIES[2]),
}
ML_STAGES = [
    ("training paths", "#c2c2c2"),
    ("fit", "#8f8f8f"),
    ("predict on the base paths", "#4d4d4d"),
]


def _ml_error_panel(ax, profiles: pd.DataFrame, ns: str, basis: str, runs, title: str) -> None:
    """Signed EE error of each surrogate against full repricing, % of peak EE."""
    p = profiles[(profiles["netting_set"] == ns) & (profiles["basis"] == basis)]
    exact = p[p["method"] == "full repricing"].set_index("t")["ee"]
    peak = float(exact.max())
    for method, n, label, color in runs:
        q = p[(p["method"] == method) & (p["n_train"] == n)].set_index("t")["ee"]
        ax.plot(q.index, 100 * (q - exact) / peak, color=color, lw=1.2, label=label)
    ax.axhline(0.0, color=AXIS, lw=0.9)
    ax.set_xlabel("years")
    ax.set_ylabel("EE error, % of peak EE")
    ax.set_title(title)
    ax.legend(loc="upper right")


def plot_ml(accuracy, timings, profiles, valuation_date, n_paths: int, path: Path) -> Path:
    """Surrogate pricers against full repricing: EE error over time and runtime.

    Top: netting set A, surrogates fitted to exact values, without and with the CSA.
    Bottom left: regression on discounted cash flows (Longstaff-Schwartz) with two
    training sizes. Bottom right: seconds for the whole portfolio, split into building the
    training set, fitting and predicting, against full repricing of the base paths.
    """
    n_train = int(timings.loc[timings["method"] == "poly", "n_train"].iloc[0])
    exact_runs = [(m, n_train, lab, c) for (m, _), (lab, c) in ML_LINES.items()]
    amc_n = sorted(timings.loc[timings["method"] == "amc", "n_train"].unique())
    amc_colors = [SERIES[3], SERIES[4], SERIES[6]]
    amc_runs = [
        ("amc", int(n), f"Cash flows, {int(n):,} paths", amc_colors[k]) for k, n in enumerate(amc_n)
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
        _ml_error_panel(axes[0, 0], profiles, "A", "uncollateralized", exact_runs,
                        "A uncollateralized: surrogates fitted to exact values")  # fmt: skip
        _ml_error_panel(axes[0, 1], profiles, "A", "collateralized", exact_runs,
                        "A under its CSA: collateral from predicted V(t - MPoR)")  # fmt: skip
        _ml_error_panel(axes[1, 0], profiles, "A", "uncollateralized", amc_runs,
                        "A uncollateralized: regression on cash flows, no pricer")  # fmt: skip
        lim = max(abs(v) for a in axes[0] for v in a.get_ylim())
        for a in axes[0]:
            a.set_ylim(-lim, lim)

        ax = axes[1, 1]
        tot = timings.groupby(["method", "n_train"], sort=False)[
            ["train_sim_s", "train_labels_s", "fit_s", "predict_s"]
        ].sum()
        reprice = float(timings.drop_duplicates("netting_set")["reprice_s"].sum())
        rows = [(m, n, lab) for m, n, lab, _ in exact_runs + amc_runs]
        for y, (m, n, _) in enumerate(rows):
            r = tot.loc[(m, n)]
            parts = [r["train_sim_s"] + r["train_labels_s"], r["fit_s"], r["predict_s"]]
            left = 0.0
            for (lab, color), w in zip(ML_STAGES, parts, strict=True):
                ax.barh(y, w, left=left, height=0.7, color=color, label=lab if y == 0 else None)
                left += w
            ax.annotate(
                f"{left:.1f} s (predict {parts[2]:.1f} s)",
                (left, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
        ax.axvline(reprice, color=INK, lw=1.2, ls="--")
        ax.annotate(
            f"full repricing of the base paths: {reprice:.1f} s",
            (reprice, -0.55),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
        ax.set_yticks(range(len(rows)), [lab for _, _, lab in rows])
        ax.set_ylim(len(rows) - 0.2, -0.9)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, float((tot.sum(axis=1)).max()) * 1.45)
        ax.set_xlabel("seconds, both netting sets")
        ax.set_title("Runtime against full repricing")
        ax.legend(loc="lower right")
        fig.suptitle(
            f"Surrogate pricers in the exposure engine at {valuation_date:%Y-%m-%d}: "
            f"errors against full repricing on the same {n_paths:,} paths (Monte Carlo noise "
            "cancels). Training paths are an independent simulation.",
            x=0.01,
            ha="left",
            fontsize=9,
            color=INK_2,
            y=0.0,
        )
        fig.tight_layout()
        return save(fig, path)
