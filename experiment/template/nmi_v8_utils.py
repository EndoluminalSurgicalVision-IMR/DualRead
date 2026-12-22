from __future__ import annotations

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

# Nature Machine Intelligence-style low-saturation palette.
DEEP = "#484878"
STEEL = "#7884B4"
LAV = "#B4C0E4"
ROSE = "#F0C0CC"
INK = "#272727"
SOFT = "#606060"
BORDER = "#A8A8A8"

AXIS_LW = 0.45
GRID_LW = 0.30
BAR_LW = 0.30

METHOD_STYLE = {
    "Source": dict(color=STEEL, hatch=None, marker="o", alpha=0.92),
    "Tent": dict(color=ROSE, hatch=None, marker="s", alpha=0.90),
    "CoTTA": dict(color=LAV, hatch=None, marker="^", alpha=0.92),
    "SAR": dict(color=STEEL, hatch=None, marker="D", alpha=0.78),
    "VPTTA": dict(color=LAV, hatch=None, marker="P", alpha=0.88),
    "GRATA": dict(color=ROSE, hatch=None, marker="X", alpha=0.82),
    "GITTA-E": dict(color=DEEP, hatch=None, marker="h", alpha=0.96),
    "GITTA-I": dict(color=DEEP, hatch=None, marker="v", alpha=0.86),
}


def rgba(color, alpha):
    return mcolors.to_rgba(color, alpha)


def apply_refined_theme(scale: float = 1.0):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 6.8 * scale,
            "axes.titlesize": 7.0 * scale,
            "axes.labelsize": 6.7 * scale,
            "xtick.labelsize": 6.0 * scale,
            "ytick.labelsize": 6.0 * scale,
            "legend.fontsize": 5.8 * scale,
            "axes.linewidth": AXIS_LW,
            "axes.edgecolor": BORDER,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.major.width": AXIS_LW,
            "ytick.major.width": AXIS_LW,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.labelcolor": INK,
            "text.color": INK,
            "grid.color": rgba(STEEL, 0.22),
            "grid.linewidth": GRID_LW,
            "grid.alpha": 0.65,
            "legend.frameon": False,
            "legend.handlelength": 1.0,
            "legend.handletextpad": 0.35,
            "legend.borderaxespad": 0.2,
            "patch.linewidth": BAR_LW,
            "savefig.dpi": 600,
            "mathtext.fontset": "dejavusans",
        }
    )


def style_panel(
    ax,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    grid_y: bool = False,
    grid_x: bool = False,
):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(AXIS_LW)
        ax.spines[side].set_color(BORDER)
    ax.tick_params(axis="both", width=AXIS_LW, length=2.2, pad=1.6, colors=SOFT)
    if grid_y:
        ax.grid(axis="y", color=rgba(STEEL, 0.22), linewidth=GRID_LW)
    if grid_x:
        ax.grid(axis="x", color=rgba(STEEL, 0.22), linewidth=GRID_LW)
    if title:
        ax.set_title(title, loc="left", pad=2.2, color=INK, fontsize=7.0, fontweight="normal")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    ax.set_axisbelow(True)


def panel_label(ax, label: str, x: float = -0.055, y: float = 1.01):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=INK,
    )


def draw_bar(ax, x, height, width, method, *, bottom=0.0, edge="white", lw=BAR_LW, z=2):
    st = METHOD_STYLE[method]
    return ax.bar(
        x,
        height,
        width=width,
        bottom=bottom,
        color=rgba(st["color"], st["alpha"]),
        edgecolor=edge,
        linewidth=lw,
        hatch=st["hatch"],
        zorder=z,
    )


def draw_reliability_diagram(
    ax,
    bins,
    acc,
    color,
    *,
    ece=None,
    show_ylabel=True,
    show_xlabel=True,
    title=None,
    title_fs=7.0,
    title_y=1.05,
    xlim=(0.0, 1.0),
    tick_step=0.2,
):
    """Reliability diagram in the canonical FIG2 idiom.

    Visual recipe (kept identical to FIG2's `_draw_reliability` so every figure
    in the paper draws calibration the same way):
      - dashed y = x diagonal (perfect calibration),
      - translucent accuracy bars at the bin centres,
      - the calibration gap shaded toward the diagonal,
      - an accuracy line with white-filled circle markers,
      - the ECE annotated at the bottom-right.

    Args:
        bins : bin-centre confidences (x), in [0, 1].
        acc  : accuracy per bin (y), in [0, 1]; same length as `bins`. Non-finite
               entries (empty bins) are skipped.
        color: the method/task hue (a hex string or RGBA tuple).
        ece  : ECE in percent; annotated bottom-right when given.
    """
    bins = np.asarray(bins, dtype=float)
    acc = np.asarray(acc, dtype=float)
    valid = np.isfinite(acc)
    lo, hi = xlim

    style_panel(
        ax,
        xlabel="Confidence" if show_xlabel else None,
        ylabel="Accuracy" if show_ylabel else None,
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.0, 1.0)

    bar_w = (bins[1] - bins[0]) * 0.88 if len(bins) > 1 else 0.088

    ax.plot([lo, hi], [lo, hi], color=rgba(INK, 0.28), lw=0.5,
            linestyle="--", zorder=1)
    ax.bar(bins[valid], acc[valid], width=bar_w, color=rgba(color, 0.22),
           edgecolor="white", linewidth=0.45, zorder=2)
    ax.fill_between(bins[valid], acc[valid], bins[valid],
                    color=rgba(color, 0.10), zorder=2)
    ax.plot(bins[valid], acc[valid], color=color, marker="o", ms=3.0, lw=1.15,
            mfc="white", mec=color, mew=0.75, zorder=4)

    ax.xaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    if not show_ylabel:
        ax.set_yticklabels([])
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)

    if ece is not None:
        ax.text(0.95, 0.06, f"ECE {ece:.1f}%", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.0, color=SOFT)
    if title:
        ax.text(0.5, title_y, title, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=title_fs, color=INK, fontweight="bold")
    return ax


def tiny_legend(ax, handles, *, loc="upper right", ncol=1, anchor=None):
    kw = dict(
        frameon=False,
        fontsize=5.4,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.70,
        borderaxespad=0.20,
    )
    if anchor is None:
        return ax.legend(handles=handles, loc=loc, ncol=ncol, **kw)
    return ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=ncol, **kw)

