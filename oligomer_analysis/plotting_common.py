# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
from __future__ import annotations

"""Shared plotting utilities and calibration controls.

The default plots are intentionally conservative because protein aggregation
simulations can produce oligomers ranging from dimers to very large assemblies.
When oligomer sizes approach ~100, naive plots become unreadable: node sizes blow
up, y-axis ticks become crowded, and transition graphs dominate the page.  The
:class:`PlotCalibration` object gives one consistent place to tune these choices.
"""

from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass
import functools
from pathlib import Path
import re
from typing import Optional, Sequence, Tuple

import numpy as np

# Okabe & Ito colour-blind-safe palette (https://jfly.uni-koeln.de/color/).
# Grey is darkened from the original #999999 so thin lines keep 4:1 contrast on white.
PALETTE = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "grey": "#7F7F7F",
    "dark_grey": "#4D4D4D",
    "light_grey": "#D9D9D9",
}

# Default order for data series. Yellow is left out: it is unreadable on white.
SERIES_COLORS = (
    PALETTE["blue"],
    PALETTE["vermillion"],
    PALETTE["bluish_green"],
    PALETTE["orange"],
    PALETTE["reddish_purple"],
    PALETTE["sky_blue"],
    PALETTE["black"],
)

CLASS_COLORS = {
    "on-pathway": PALETTE["bluish_green"],
    "off-pathway": PALETTE["vermillion"],
    "uncertain": PALETTE["grey"],
}

# No event colour repeats a fate colour, because a lineage figure shows both.
# The segment end causes (growth, shrink, birth, death) reuse the colours of
# the graph events, which never appear in the same figure as they do.
EVENT_COLORS = {
    "split": PALETTE["blue"],
    "merge": PALETTE["reddish_purple"],
    "split_merge": PALETTE["orange"],
    "rearrangement": PALETTE["dark_grey"],
    "continuation": PALETTE["sky_blue"],
    "growth": PALETTE["blue"],
    "shrink": PALETTE["orange"],
    "birth": PALETTE["sky_blue"],
    "death": PALETTE["black"],
}

# Figure widths in inches. ACS journals: single column 3.25 in, double column 7 in.
FIGURE_WIDTHS = {"single": 3.25, "onehalf": 5.0, "double": 7.0}


@dataclass(slots=True)
class PlotCalibration:
    """Calibration parameters for size-heavy aggregation figures.

    Use this when oligomer sizes can become large, e.g. 50--100 monomers.

    Parameters
    ----------
    max_oligomer_size
        Expected maximum oligomer size. If supplied, size axes default to
        ``0..max_oligomer_size`` for linear plots.
    size_ylim
        Explicit y-limits for size axes. Overrides ``max_oligomer_size``.
    size_tick_step
        Tick spacing for size axes. For max size 100, 10 or 20 is usually good.
    size_scale
        ``"linear"``, ``"log"``, or ``"symlog"`` for size axes.
        Linear is best for direct biological interpretation; log is useful when
        monomers/dimers and large aggregates coexist.
    frame_xlim
        Optional x-limits for frame axes.
    contact_scale
        ``"linear"`` or ``"log"`` for contact-count panels.
    contact_ylim
        Optional y-limits for contact-count panels.
    marker_size, line_width
        Global line-plot styling for dense trajectories.
    node_size_min, node_size_max
        Bounds for network node areas. This prevents 100-mers from producing
        huge nodes that obscure the graph.
    node_size_transform
        ``"sqrt"`` is recommended for sizes up to ~100 because visual area grows
        moderately while preserving ordering. Options: ``"linear"``, ``"sqrt"``,
        ``"log"``.
    matrix_max_size
        Optional maximum size to show in transition matrices. If None, show all.
    show_legend
        Global default for whether plot legends are shown. Individual plotting
        functions can override this with ``show_legend=True`` or ``False``.
    time_per_frame, time_unit
        Physical time of one *trajectory* frame, not of one analysed frame: an
        axis shows ``frame_number * time_per_frame``, so a cache strided by ten
        still takes the trajectory's own step. (``--dt`` of ``coana survival``
        is the other convention: time per analysed frame.)
        If ``time_per_frame`` is given, time axes show ``frame * time_per_frame``
        labelled ``Time (<time_unit>)`` instead of the frame index. The cache
        does not store the trajectory time step, so it must be supplied here
        (for example ``time_per_frame=1.0, time_unit="ns"``).
    figure_width
        Width of new figures in inches, or ``"single"``, ``"onehalf"`` or
        ``"double"`` (3.25, 5.0 and 7.0 in). None uses each function's default.
    pathway_label_mode
        How long pathway labels are displayed in plots. ``"full"`` keeps labels
        like ``oli8_16_20_25_26``; ``"ordinal"``/``"short"`` displays only
        ``oli8``. This changes plot text only; the stored pathway label remains
        unchanged for lookup and reproducibility.
    """

    max_oligomer_size: Optional[int] = None
    size_ylim: Optional[Tuple[float, float]] = None
    size_tick_step: Optional[int] = None
    size_scale: str = "linear"
    frame_xlim: Optional[Tuple[float, float]] = None
    contact_scale: str = "linear"
    contact_ylim: Optional[Tuple[float, float]] = None
    marker_size: float = 2.5
    line_width: float = 1.0
    node_size_min: float = 30.0
    node_size_max: float = 420.0
    node_size_transform: str = "sqrt"
    matrix_max_size: Optional[int] = None
    show_legend: bool = True
    pathway_label_mode: str = "full"
    time_per_frame: Optional[float] = None
    time_unit: str = "ns"
    figure_width: Optional[float | str] = None


def resolve_plot_calibration(calibration: Optional[PlotCalibration | dict] = None, **overrides) -> PlotCalibration:
    """Return a :class:`PlotCalibration` from None, dict, or existing object.

    An existing object is copied, so overrides never change the caller's
    calibration.
    """
    if calibration is None:
        cal = PlotCalibration()
    elif isinstance(calibration, PlotCalibration):
        cal = dataclasses.replace(calibration)
    elif isinstance(calibration, dict):
        cal = PlotCalibration(**calibration)
    else:
        raise TypeError("calibration must be None, dict, or PlotCalibration")

    for key, value in overrides.items():
        if value is not None:
            if not hasattr(cal, key):
                raise ValueError(f"Unknown PlotCalibration field: {key}")
            setattr(cal, key, value)
    return cal



def format_oligomer_label(label, mode: str = "full") -> str:
    """Return a plot-friendly display label for an oligomer/pathway label.

    The original pathway label stores the initial membership, for example
    ``oli8_16_20_25_26``. That is useful for reproducibility but too long for
    legends and titles. Use ``mode="ordinal"`` or ``mode="short"`` to display
    only the ordinal prefix, e.g. ``oli8``.

    Supported modes
    ---------------
    full / long
        Keep the complete original label.
    ordinal / short / id / oli
        Keep only the leading ``oli<number>`` part. If the label does not match
        that pattern, use the text before the first underscore.
    none / hide
        Return an empty label.
    """
    text = str(label)
    key = str(mode or "full").strip().lower()
    if key in {"full", "long", "complete", "components"}:
        return text
    if key in {"ordinal", "short", "id", "oli", "compact"}:
        m = re.match(r"^(oli\d+)", text)
        if m:
            return m.group(1)
        return text.split("_", 1)[0]
    if key in {"none", "hide", "blank", ""}:
        return ""
    raise ValueError("label mode must be one of: full, ordinal/short/id/oli, none/hide")


def display_oligomer_label(label, calibration: Optional[PlotCalibration | dict] = None, label_mode: Optional[str] = None) -> str:
    """Display label using either explicit ``label_mode`` or ``PlotCalibration``.

    This helper changes only plot text. It never changes the actual pathway
    labels used to find pathways or save analysis output.
    """
    mode = label_mode
    if mode is None:
        mode = resolve_plot_calibration(calibration).pathway_label_mode
    return format_oligomer_label(label, mode=mode)


def legend_enabled(calibration: Optional[PlotCalibration | dict] = None, show_legend: Optional[bool] = None) -> bool:
    """Return whether legends should be shown for a plot.

    If ``show_legend`` is explicitly passed to a plotting function, it overrides
    ``PlotCalibration.show_legend``. Otherwise the calibration object supplies
    the default.
    """
    if show_legend is not None:
        return bool(show_legend)
    return bool(resolve_plot_calibration(calibration).show_legend)


def _auto_size_tick_step(ymax: float) -> int:
    if ymax <= 20:
        return 2
    if ymax <= 50:
        return 5
    if ymax <= 120:
        return 10
    if ymax <= 250:
        return 25
    return 50


def calibrate_size_axis(ax, calibration: Optional[PlotCalibration | dict] = None, *, observed_max: Optional[float] = None, ylabel: str = "Oligomer size"):
    """Apply consistent size-axis scaling/ticks.

    This is the key helper for simulations where oligomer size can reach 100 or
    more. It keeps all size plots comparable across whole-system, lineage, and
    single-pathway figures.
    """
    cal = resolve_plot_calibration(calibration)
    ax.set_ylabel(ylabel)
    ax.set_yscale(cal.size_scale)

    if cal.size_scale == "linear":
        if cal.size_ylim is not None:
            ymin, ymax = cal.size_ylim
        elif cal.max_oligomer_size is not None:
            ymin, ymax = 0, float(cal.max_oligomer_size)
        elif observed_max is not None and np.isfinite(observed_max):
            ymin, ymax = 0, max(2.0, float(observed_max) * 1.08)
        else:
            ymin, ymax = None, None

        if ymin is not None and ymax is not None:
            ax.set_ylim(ymin, ymax)
            step = cal.size_tick_step or _auto_size_tick_step(ymax)
            if step > 0:
                ax.set_yticks(np.arange(ymin, ymax + 0.5 * step, step))
    else:
        if cal.size_ylim is not None:
            ax.set_ylim(max(cal.size_ylim[0], 1e-6), cal.size_ylim[1])
        elif cal.max_oligomer_size is not None:
            ax.set_ylim(1, max(2, cal.max_oligomer_size))

    apply_frame_xlim(ax, cal)
    return ax


def calibrate_contact_axis(ax, calibration: Optional[PlotCalibration | dict] = None, *, ylabel: str = "Contacts"):
    """Apply contact-count axis scaling."""
    cal = resolve_plot_calibration(calibration)
    ax.set_ylabel(ylabel)
    ax.set_yscale(cal.contact_scale)
    if cal.contact_ylim is not None:
        ax.set_ylim(*cal.contact_ylim)
    apply_frame_xlim(ax, cal)
    return ax


def scale_node_sizes(values: Sequence[float], calibration: Optional[PlotCalibration | dict] = None) -> np.ndarray:
    """Scale numeric values to bounded matplotlib node areas.

    For large aggregates, never map size directly to node area.  This helper caps
    the visual area while retaining rank/order information.
    """
    cal = resolve_plot_calibration(calibration)
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return x

    x = np.maximum(x, 0.0)
    if cal.node_size_transform == "sqrt":
        z = np.sqrt(x)
    elif cal.node_size_transform == "log":
        z = np.log1p(x)
    elif cal.node_size_transform == "linear":
        z = x
    else:
        raise ValueError("node_size_transform must be 'linear', 'sqrt', or 'log'")

    zmin, zmax = float(np.nanmin(z)), float(np.nanmax(z))
    if not np.isfinite(zmin) or not np.isfinite(zmax) or np.isclose(zmax, zmin):
        return np.full_like(z, (cal.node_size_min + cal.node_size_max) / 2.0, dtype=float)
    return cal.node_size_min + (z - zmin) / (zmax - zmin) * (cal.node_size_max - cal.node_size_min)


def matrix_display_slice(M: np.ndarray, *, min_size: int = 1, calibration: Optional[PlotCalibration | dict] = None):
    """Return matrix slice and tick labels for size-transition matrices.

    Parameters
    ----------
    M
        Matrix indexed by actual size. Row/column 0 is unused for oligomers.
    min_size
        Smallest size to display, typically 2 for oligomers.
    """
    cal = resolve_plot_calibration(calibration)
    max_size = M.shape[0] - 1
    if cal.matrix_max_size is not None:
        max_size = min(max_size, int(cal.matrix_max_size))
    if max_size < min_size:
        return M[0:0, 0:0], []
    labels = list(range(int(min_size), int(max_size) + 1))
    sub = M[min_size:max_size + 1, min_size:max_size + 1]
    return sub, labels


# ---------------------------------------------------------------------------
# House style (3.11): one look for every figure CoAna draws.
# matplotlib is imported inside the functions so that importing this module
# (done by the non-plotting modules) stays cheap and display-free.
# ---------------------------------------------------------------------------

_STYLE_STATE = {"enabled": True}


def style_rc() -> dict:
    """Return the matplotlib rcParams of the CoAna house style.

    Sans-serif text at 8 pt (tick labels and legends 7 pt), 0.6 pt axes,
    outward ticks, no top or right spines, no grid, frameless legends, the
    Okabe-Ito colour cycle, constrained layout, and TrueType fonts embedded in
    PDF, PostScript and SVG output so that text stays editable.
    """
    from cycler import cycler

    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "figure.titlesize": 9.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "legend.title_fontsize": 7.0,
        "mathtext.default": "regular",
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.titlelocation": "left",
        "axes.titlepad": 3.0,
        "axes.labelpad": 2.0,
        "axes.prop_cycle": cycler(color=list(SERIES_COLORS)),
        "axes.formatter.use_mathtext": True,
        "axes.formatter.limits": (-4, 5),
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.5,
        "patch.linewidth": 0.5,
        "errorbar.capsize": 1.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 1.0,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03,
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "savefig.pad_inches": 0.02,
        "image.cmap": "viridis",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }


def set_plot_style(enabled: bool = True) -> None:
    """Switch the CoAna house style on (default) or off for all plot functions.

    With the style off, plots use your own matplotlib settings, as in CoAna
    3.10 and earlier; figure sizes and colours still follow the plot functions.
    """
    _STYLE_STATE["enabled"] = bool(enabled)


@contextmanager
def coana_style(enabled: Optional[bool] = None):
    """Context manager that applies :func:`style_rc` inside its block.

    ``enabled=None`` follows :func:`set_plot_style`. Use it to give your own
    figures the same look::

        with coana_style():
            fig, ax = new_figure(width="single")
    """
    use = _STYLE_STATE["enabled"] if enabled is None else bool(enabled)
    if not use:
        yield
        return
    import matplotlib as mpl

    with mpl.rc_context(style_rc()):
        yield


def styled(func):
    """Decorator: run a plotting function inside :func:`coana_style`."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with coana_style():
            return func(*args, **kwargs)

    return wrapper


def figure_size(width="single", height: Optional[float] = None, *, aspect: float = 0.75,
                calibration: Optional[PlotCalibration | dict] = None) -> Tuple[float, float]:
    """Return ``(width, height)`` in inches.

    ``width`` is a number of inches or one of ``"single"`` (3.25 in),
    ``"onehalf"`` (5.0 in) and ``"double"`` (7.0 in). A ``figure_width`` in the
    calibration overrides it. ``height`` defaults to ``width * aspect``.
    """
    cal = resolve_plot_calibration(calibration)
    chosen = cal.figure_width if cal.figure_width is not None else width
    if isinstance(chosen, str):
        key = chosen.strip().lower()
        if key not in FIGURE_WIDTHS:
            raise ValueError(f"figure width must be a number or one of {sorted(FIGURE_WIDTHS)}, got {chosen!r}")
        w = FIGURE_WIDTHS[key]
    else:
        w = float(chosen)
    if not np.isfinite(w) or w <= 0:
        raise ValueError(f"figure width must be positive, got {chosen!r}")
    h = float(height) if height is not None else w * float(aspect)
    if not np.isfinite(h) or h <= 0:
        raise ValueError(f"figure height must be positive, got {height!r}")
    return (w, h)


def new_figure(nrows: int = 1, ncols: int = 1, *, width="single", height: Optional[float] = None,
               aspect: float = 0.75, figsize: Optional[Tuple[float, float]] = None,
               calibration: Optional[PlotCalibration | dict] = None, **subplot_kw):
    """Create a figure with constrained layout at a journal width.

    ``figsize`` (inches), when given, wins over ``width``/``height``. Returns
    ``(fig, axes)`` exactly as :func:`matplotlib.pyplot.subplots` does.
    """
    import matplotlib.pyplot as plt

    size = tuple(figsize) if figsize is not None else figure_size(width, height, aspect=aspect, calibration=calibration)
    return plt.subplots(nrows, ncols, figsize=size, layout="constrained", **subplot_kw)


def label_panels(axes, *, start: str = "a", fontsize: float = 9.0) -> None:
    """Put bold panel letters (a, b, c, ...) at the top left of each axes."""
    flat = list(np.ravel(np.asarray(axes, dtype=object)))
    first = ord(start)
    for k, ax in enumerate(flat):
        ax.set_title(chr(first + k), loc="left", fontweight="bold", fontsize=fontsize)


def _checked_time_step(cal: PlotCalibration) -> Optional[float]:
    dt = cal.time_per_frame
    if dt is None:
        return None
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"time_per_frame must be positive and finite, got {cal.time_per_frame!r}")
    return dt


def time_axis(frames, calibration: Optional[PlotCalibration | dict] = None):
    """Return ``(x, label)`` for a time axis.

    Without ``time_per_frame`` in the calibration, ``x`` is the frame index and
    the label is ``"Frame"``; with it, ``x`` is ``frame * time_per_frame`` and
    the label is ``"Time (<time_unit>)"``.
    """
    cal = resolve_plot_calibration(calibration)
    x = np.asarray(frames, dtype=float)
    dt = _checked_time_step(cal)
    if dt is None:
        return x, "Frame"
    return x * dt, f"Time ({cal.time_unit})"


def time_label(calibration: Optional[PlotCalibration | dict] = None, *, lag: bool = False) -> str:
    """Axis label for a time (or, with ``lag=True``, a lag-time) axis."""
    cal = resolve_plot_calibration(calibration)
    if _checked_time_step(cal) is None:
        return "Lag (frames)" if lag else "Frame"
    return f"Lag time ({cal.time_unit})" if lag else f"Time ({cal.time_unit})"


def apply_frame_xlim(ax, calibration: Optional[PlotCalibration | dict] = None) -> None:
    """Apply ``frame_xlim`` (given in frames) to a frame or time axis."""
    cal = resolve_plot_calibration(calibration)
    if cal.frame_xlim is None:
        return
    dt = _checked_time_step(cal) or 1.0
    lo, hi = cal.frame_xlim
    ax.set_xlim(lo * dt, hi * dt)


def series_style(n_points: int, calibration: Optional[PlotCalibration | dict] = None, *,
                 marker_limit: int = 120) -> dict:
    """Line keyword arguments for a data series of ``n_points`` points.

    Markers are drawn only for short series; on thousands of frames they merge
    into a solid band and hide the line.
    """
    cal = resolve_plot_calibration(calibration)
    kw = {"linewidth": cal.line_width}
    if int(n_points) <= marker_limit:
        kw.update(marker="o", markersize=cal.marker_size)
    return kw


def integer_axis(ax, axis: str = "y") -> None:
    """Use integer tick positions on ``axis`` ("x", "y" or "both").

    ``min_n_ticks=1`` keeps the integer rule even when the data span a single
    value, where matplotlib would otherwise fall back to fractional ticks such
    as 1.875, 1.900, ... around a constant size of 2.
    """
    from matplotlib.ticker import MaxNLocator

    if axis not in ("x", "y", "both"):
        raise ValueError("axis must be 'x', 'y' or 'both'")
    if axis in ("x", "both"):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    if axis in ("y", "both"):
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))


def save_figure(fig, path, *, formats: Optional[Sequence[str]] = None, dpi: int = 600) -> list:
    """Save a figure for publication and return the written paths.

    The file type follows the suffix of ``path``; ``formats=("pdf", "png")``
    writes one file per format next to it. Vector formats keep fonts as
    editable text; raster formats use ``dpi`` (600 by default).
    """
    import matplotlib as mpl

    target = Path(path)
    if formats:
        kinds = [str(f).lower().lstrip(".") for f in formats]
        # Replace the suffix only when it is an image suffix: "fig_v3.11" is a
        # stem, not a file with an ".11" extension.
        known = {"png", "pdf", "svg", "eps", "ps", "jpg", "jpeg", "tif", "tiff"}
        drop = target.suffix.lower().lstrip(".") in known
        paths = [(target.with_suffix("." + k) if drop else Path(str(target) + "." + k)) for k in kinds]
    else:
        if not target.suffix:
            raise ValueError("save_figure needs a file suffix (e.g. .pdf) or formats=...")
        paths = [target]
    export_rc = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                 "savefig.facecolor": "white", "savefig.pad_inches": 0.02}
    with mpl.rc_context(export_rc):
        for p in paths:
            fig.savefig(p, dpi=dpi)
    return paths


def declutter_texts(ax, texts, *, max_iter: int = 60, pad_px: float = 1.0) -> None:
    """Move overlapping labels apart vertically (in place).

    Labels are shifted in display space by their overlap plus ``pad_px`` until
    no two overlap or ``max_iter`` passes have run. Use it after placing data
    labels; tick labels and legends are not touched.
    """
    texts = [t for t in texts if t is not None and t.get_text().strip()]
    if len(texts) < 2:
        return
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for _ in range(max_iter):
        moved = False
        boxes = [t.get_window_extent(renderer) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: boxes[i].y0)
        for a_pos, i in enumerate(order):
            for j in order[a_pos + 1:]:
                bi, bj = boxes[i], boxes[j]
                w = min(bi.x1, bj.x1) - max(bi.x0, bj.x0)
                h = min(bi.y1, bj.y1) - max(bi.y0, bj.y0)
                if w > 0 and h > 0:
                    shift = h + pad_px
                    tj = texts[j]
                    if hasattr(tj, "xyann") and tj.get_anncoords() == "offset points":
                        dx, dy = tj.xyann
                        tj.xyann = (dx, dy + shift * 72.0 / fig.dpi)
                    else:
                        x, y = tj.get_position()
                        disp = ax.transData.transform((x, y))
                        tj.set_position(tuple(inv.transform((disp[0], disp[1] + shift))))
                    boxes[j] = tj.get_window_extent(renderer)
                    moved = True
        if not moved:
            return


def _drawn_tick_labels(axis):
    update = getattr(axis, "_update_ticks", None)
    ticks = update() if callable(update) else axis.get_major_ticks()
    labels = []
    for tick in ticks:
        for lab in (tick.label1, tick.label2):
            if lab.get_visible() and lab.get_text().strip():
                labels.append(lab)
    return labels


def _all_axes(fig):
    """Every axes of a figure, inset axes included."""
    found = []
    stack = list(fig.axes)
    while stack:
        ax = stack.pop()
        found.append(ax)
        stack.extend(list(getattr(ax, "child_axes", []) or []))
    return found


def audit_figure(fig, *, min_font: float = 5.0, max_font: float = 10.0, tolerance_px: float = 1.0) -> list:
    """Check a figure for layout faults and return a list of problems.

    Reports text smaller than ``min_font`` or larger than ``max_font`` points,
    text that extends past the figure edge, and pairs of text items that
    overlap (tick labels, axis labels, titles, legend entries, annotations).
    An empty list means no fault was found. The figure is drawn once.
    """
    import matplotlib.text as mtext

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    items = []
    skip = set()
    for ax in _all_axes(fig):
        if not ax.axison:
            skip.update(id(t) for t in ax.get_xticklabels() + ax.get_yticklabels())
            skip.update({id(ax.xaxis.label), id(ax.yaxis.label)})
            # An axis turned off after the figure was drawn keeps the offset
            # text it had ("+1e8"), and matplotlib still exposes it, so without
            # this the audit complains about text nobody can see.
            skip.update({id(ax.xaxis.offsetText), id(ax.yaxis.offsetText)})
            continue
        for axis in (ax.xaxis, ax.yaxis):
            all_labels = [t.label1 for t in axis.get_major_ticks()] + [t.label2 for t in axis.get_major_ticks()]
            all_labels += [t.label1 for t in axis.get_minor_ticks()] + [t.label2 for t in axis.get_minor_ticks()]
            drawn = {id(t) for t in _drawn_tick_labels(axis)}
            skip.update(id(t) for t in all_labels if id(t) not in drawn)
    for t in fig.findobj(mtext.Text):
        if id(t) in skip or not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        bb = t.get_window_extent(renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t, bb))
    problems = []
    for t, bb in items:
        size = t.get_fontsize()
        label = t.get_text().strip().replace("\n", " ")[:40]
        if size < min_font - 1e-9 or size > max_font + 1e-9:
            problems.append(f"font {size:g} pt outside {min_font:g}-{max_font:g} pt: {label!r}")
        if bb.x0 < -tolerance_px or bb.y0 < -tolerance_px or bb.x1 > fw + tolerance_px or bb.y1 > fh + tolerance_px:
            problems.append(f"text extends past the figure edge: {label!r}")
    for i in range(len(items)):
        ti, bi = items[i]
        for j in range(i + 1, len(items)):
            tj, bj = items[j]
            w = min(bi.x1, bj.x1) - max(bi.x0, bj.x0)
            h = min(bi.y1, bj.y1) - max(bi.y0, bj.y0)
            if w > tolerance_px and h > tolerance_px:
                a = ti.get_text().strip().replace("\n", " ")[:30]
                b = tj.get_text().strip().replace("\n", " ")[:30]
                problems.append(f"overlapping text: {a!r} / {b!r}")
    return problems


__all__ = [
    "CLASS_COLORS",
    "EVENT_COLORS",
    "PlotCalibration",
    "resolve_plot_calibration",
    "calibrate_size_axis",
    "calibrate_contact_axis",
    "scale_node_sizes",
    "matrix_display_slice",
    "format_oligomer_label",
    "display_oligomer_label",
    "legend_enabled",
    "PALETTE",
    "SERIES_COLORS",
    "FIGURE_WIDTHS",
    "style_rc",
    "set_plot_style",
    "coana_style",
    "styled",
    "figure_size",
    "new_figure",
    "label_panels",
    "time_axis",
    "time_label",
    "apply_frame_xlim",
    "series_style",
    "integer_axis",
    "save_figure",
    "declutter_texts",
    "audit_figure",
]
