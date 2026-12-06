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
) -> Path:
    """Two panels: (a) CMT quotes, zero rates and forwards in percent; (b) discount factors."""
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
