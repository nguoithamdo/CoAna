# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
from __future__ import annotations

from typing import Iterable, Optional

import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
import pandas as pd

from .graph_tools import build_cluster_transition_matrix, intra_cluster_contacts, pathway_transition_matrix
from .metrics import (
    build_contact_graph_snapshot,
    compactness_timeseries,
    compute_free_energy_from_sizes,
    msd_pathway_peak_members,
    small_worldness_S,
)
from .models import ContactCache, Pathway
from .plotting_common import (
    PALETTE,
    SERIES_COLORS,
    PlotCalibration,
    apply_frame_xlim,
    calibrate_size_axis,
    calibrate_contact_axis,
    integer_axis,
    matrix_display_slice,
    new_figure,
    resolve_plot_calibration,
    scale_node_sizes,
    series_style,
    styled,
    time_axis,
    time_label,
    display_oligomer_label,
    legend_enabled,
)

PANEL_NAMES = {
    1: "size",
    2: "intercontacts",
    3: "free_energy",
    4: "transition_matrix",
    5: "transition_graph",
    6: "snapshot_connections",
    7: "compactness",
    8: "msd",
    9: "small_world",
}
PANEL_ALIASES = {v: k for k, v in PANEL_NAMES.items()}


def _resolve_panel_id(panel) -> int:
    if isinstance(panel, int):
        if panel not in PANEL_NAMES:
            raise ValueError(f"panel must be 1..9, got {panel}")
        return panel
    if isinstance(panel, str):
        key = panel.strip().lower()
        if key in PANEL_ALIASES:
            return PANEL_ALIASES[key]
        raise ValueError(f"Unknown panel name '{panel}'")
    raise TypeError("panel must be an int or a str")


def _find_pathway(finished: Iterable[Pathway], label: str) -> Pathway:
    """Find a pathway by label, accepting either dataclass or dict pathways."""
    for pathway in finished:
        if _pathway_get(pathway, "label") == label:
            return pathway
    raise ValueError(f"Pathway label not found: {label}")


def _pathway_get(pathway, key):
    """Support both dataclass-style pathways and dict-style pathways."""
    return getattr(pathway, key) if hasattr(pathway, key) else pathway[key]

def _get_label_map(cache: ContactCache, use_segids: bool):
    if not use_segids:
        return None
    segids = cache.meta.get("segids")
    if segids is None:
        return None
    return {i: str(segids[i]) for i in range(len(segids))}


def _snapshot_indices(pathway: Pathway) -> tuple[int, int, int]:
    sizes = list(_pathway_get(pathway, "sizes"))
    t_peak = next(i for i, z in enumerate(sizes) if z == max(sizes))
    return 0, t_peak, int(_pathway_get(pathway, "duration")) - 1


def _transition_prob_matrix(T: np.ndarray, normalise: Optional[str] = "all") -> np.ndarray:
    """Counts as probabilities, by row or over the whole matrix.

    An infinite or missing cell is kept out of the denominator and passed
    through as it is. Summing it in made every finite cell zero (over the whole
    matrix) or wiped out its row, so one bad cell silently deleted good
    observations instead of only itself.
    """
    M = T.astype(float)
    bad = ~np.isfinite(M)
    if bad.any():
        M = np.where(bad, 0.0, M)
    if normalise == "row":
        row = M.sum(axis=1, keepdims=True)
        row[row == 0] = 1.0
        M = M / row
    elif normalise == "all":
        total = M.sum()
        if total > 0:
            M = M / total
    if bad.any():
        M = np.where(bad, np.nan, M)      # masked by the drawing, not counted
    return M


NORMALISE_LABELS = {
    None: "Transitions (count)",
    "row": "P(size at t+1 | size at t)",
    "all": "Fraction of all transitions",
}

COMPACTNESS_LABELS = {
    "density": "Contact density (fraction of pairs)",
    "degree": "Contact partners per monomer",
    "weighted": "Residue contacts per monomer pair",
    "rg": "Radius of gyration (Å)",
}


def _new_or_given_ax(ax, *, width, height, calibration, figsize=None):
    if ax is not None:
        return ax.figure, ax
    return new_figure(width=width, height=height, figsize=figsize, calibration=calibration)


def _draw_size_matrix(ax, M_plot, labels, *, normalise, cmap, log_color: bool, calibration, colorbar: bool = True):
    """Draw a size-transition matrix whose cells are centred on integer sizes."""
    from matplotlib.colors import LogNorm

    fig = ax.figure
    if M_plot.size == 0:
        ax.text(0.5, 0.5, "No size states to show", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return None
    lo, hi = labels[0] - 0.5, labels[-1] + 0.5
    norm = None
    data = np.asarray(M_plot, dtype=float)
    # A cell that never happened is grey, always: masking only when something
    # else is positive would draw an all-zero matrix in the lightest blue, which
    # reads as "seen once". Infinities cannot set a colour scale either.
    positive = data[np.isfinite(data) & (data > 0)]
    invalid = ~np.isfinite(data)
    data = np.ma.masked_where(invalid | (data <= 0.0), data)
    if log_color and positive.size:
        vmin, vmax = float(positive.min()), float(positive.max())
        if vmax > vmin:
            norm = LogNorm(vmin=vmin, vmax=vmax)
    # The palest end of a sequential map is nearly white, so a single observation
    # would read as "never happened". Start the ramp away from white, and show
    # the empty cells in grey instead.
    shown_cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    shown_cmap = ListedColormap(shown_cmap(np.linspace(0.18, 1.0, 256)), name=f"{getattr(shown_cmap, 'name', 'cmap')}_hi")
    shown_cmap = shown_cmap.with_extremes(bad=PALETTE["light_grey"])
    im = ax.imshow(data, origin="lower", cmap=shown_cmap, norm=norm, extent=(lo, hi, lo, hi),
                   interpolation="nearest", aspect="equal")
    if invalid.any():
        # Hatch the cells that could not be measured, so they are not read as
        # cells where the transition never happened. One patch per cell, because
        # a contour set hides its hatching from anything that checks the figure.
        from matplotlib.patches import Rectangle

        for i, j in zip(*np.nonzero(invalid)):
            ax.add_patch(Rectangle((labels[j] - 0.5, labels[i] - 0.5), 1.0, 1.0, fill=False,
                                   hatch="///", edgecolor=PALETTE["dark_grey"], linewidth=0.0))
    cal = resolve_plot_calibration(calibration)
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    for axis in (ax.xaxis, ax.yaxis):
        if cal.size_tick_step:
            axis.set_major_locator(MultipleLocator(cal.size_tick_step))
        else:
            axis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    if colorbar:
        cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        label = NORMALISE_LABELS.get(normalise, "Value")
        if np.ma.is_masked(data) and np.ma.getmaskarray(data).any():
            # A cell can be grey for two reasons, and calling both "never
            # observed" tells a reader that a measurement that failed is
            # evidence that the transition does not happen. The hatching marks
            # the invalid ones, and the label says so only when there are any.
            label += ("\n(grey: never observed; hatched: not measurable)" if invalid.any()
                      else "\n(grey: never observed)")
        cb.set_label(label)
        cb.outline.set_linewidth(0.5)
    return im


@styled
def plot_size_transition_matrix(
    T: np.ndarray,
    normalise: Optional[str] = None,
    cmap: str = "Blues",
    *,
    min_size: int = 1,
    calibration: Optional[PlotCalibration | dict] = None,
    log_color: bool = True,
    ax=None,
    show: bool = True,
) -> np.ndarray:
    """Plot a cluster-size transition matrix (rows: size at t, columns: size at t+1).

    ``normalise`` is None (counts), ``"row"`` (probability of each next size
    given the current one) or ``"all"`` (fraction of all transitions). With
    ``log_color`` (default) the colour scale is logarithmic so that rare
    transitions stay visible next to the dominant diagonal; cells with no
    transition are drawn in grey. Returns the (normalised) matrix.

    For oligomers up to size 100, use for example:
    ``PlotCalibration(max_oligomer_size=100, size_tick_step=10,
    matrix_max_size=100)``.
    """
    if normalise not in NORMALISE_LABELS:
        raise ValueError("normalise must be None, 'row' or 'all'")
    cal = resolve_plot_calibration(calibration)
    M = _transition_prob_matrix(T, normalise=normalise)
    M_plot, labels = matrix_display_slice(M, min_size=min_size, calibration=cal)
    fig, ax = _new_or_given_ax(ax, width="single", height=2.7, calibration=cal)
    _draw_size_matrix(ax, M_plot, labels, normalise=normalise, cmap=cmap, log_color=log_color, calibration=cal)
    ax.set_xlabel("Size at frame t+1 (monomers)")
    ax.set_ylabel("Size at frame t (monomers)")
    if show:
        plt.show()
    return M


def _cycled_line_styles(k: int) -> dict:
    """Colour from the house cycle; after seven series, change the dash pattern."""
    dashes = ["-", "--", ":", "-."]
    return {"color": SERIES_COLORS[k % len(SERIES_COLORS)], "linestyle": dashes[(k // len(SERIES_COLORS)) % len(dashes)]}


def _series_legend(ax, n_series: int, *, max_entries: int = 14) -> None:
    if n_series == 0:
        return
    if n_series <= max_entries:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1 if n_series <= 7 else 2)
    else:
        ax.text(1.01, 1.0, f"{n_series} oligomers\n(legend omitted)", transform=ax.transAxes, va="top", ha="left", fontsize=7)


@styled
def plot_cluster_contacts(pathways: Iterable[Pathway], cache: ContactCache, min_duration: int = 1, *, calibration: Optional[PlotCalibration | dict] = None, label_mode: Optional[str] = None, show_legend: Optional[bool] = None, show: bool = True):
    """Inter-monomer residue contacts inside each oligomer pathway against time.

    Only pathways lasting at least ``min_duration`` frames are drawn. Returns
    the figure.
    """
    cal = resolve_plot_calibration(calibration)
    fig, ax = new_figure(width="onehalf", height=2.8, calibration=cal)
    plotted = 0
    for p in pathways:
        if p.duration < min_duration:
            continue
        s = p.start_idx
        e = s + p.duration
        x, _ = time_axis(cache.frames[s:e], cal)
        y = [intra_cluster_contacts(clu, cache.cmaps[s + t]) for t, clu in enumerate(p.sets)]
        ax.plot(x, y, label=display_oligomer_label(p.label, cal, label_mode), **series_style(len(x), cal), **_cycled_line_styles(plotted))
        plotted += 1
    ax.set_xlabel(time_label(cal))
    calibrate_contact_axis(ax, cal, ylabel="Inter-monomer contacts\nwithin the oligomer")
    if plotted:
        if cal.contact_ylim is None and cal.contact_scale == "linear":
            ax.set_ylim(bottom=0)
        if legend_enabled(cal, show_legend):
            _series_legend(ax, plotted)
    else:
        ax.text(0.5, 0.5, f"No pathway lasts ≥ {min_duration} frames", ha="center", va="center", transform=ax.transAxes)
    if show:
        plt.show()
    return fig


@styled
def plot_total_contacts_per_frame(cache: ContactCache, *, calibration: Optional[PlotCalibration | dict] = None, show: bool = True):
    """All residue contacts (within and between monomers) in each frame. Returns the figure."""
    cal = resolve_plot_calibration(calibration)
    fig, ax = new_figure(width="single", height=2.2, calibration=cal)
    x, xlabel = time_axis(cache.frames, cal)
    ax.plot(x, cache.ntotal, color=PALETTE["blue"], **series_style(len(x), cal))
    ax.set_xlabel(xlabel)
    calibrate_contact_axis(ax, cal, ylabel="Residue contacts\n(within + between monomers)")
    if show:
        plt.show()
    return fig


@styled
def plot_total_intercontacts_per_frame(cache: ContactCache, *, calibration: Optional[PlotCalibration | dict] = None, show: bool = True):
    """Residue contacts between different monomers in each frame. Returns the figure."""
    cal = resolve_plot_calibration(calibration)
    fig, ax = new_figure(width="single", height=2.2, calibration=cal)
    x, xlabel = time_axis(cache.frames, cal)
    ax.plot(x, cache.ninter, color=PALETTE["blue"], **series_style(len(x), cal))
    ax.set_xlabel(xlabel)
    calibrate_contact_axis(ax, cal, ylabel="Inter-monomer\nresidue contacts")
    if cal.contact_ylim is None and cal.contact_scale == "linear":
        ax.set_ylim(bottom=0)
    if show:
        plt.show()
    return fig


@styled
def plot_pathway_sizes(
    frames: np.ndarray,
    pathways: Iterable[Pathway],
    min_duration: int = 1,
    *,
    calibration: Optional[PlotCalibration | dict] = None,
    label_mode: Optional[str] = None,
    show_legend: Optional[bool] = None,
    show: bool = True,
):
    """Size of each legacy (linear) pathway against time, with a calibrated size axis.

    Only pathways lasting at least ``min_duration`` frames are drawn. Returns
    the figure.
    """
    cal = resolve_plot_calibration(calibration)
    fig, ax = new_figure(width="onehalf", height=2.8, calibration=cal)
    plotted = 0
    observed_max = 0.0
    for p in pathways:
        if p.duration < min_duration:
            continue
        sidx = p.start_idx
        e = sidx + p.duration
        y = np.asarray(p.sizes, dtype=float)
        observed_max = max(observed_max, float(np.max(y)) if y.size else 0.0)
        x, _ = time_axis(frames[sidx:e], cal)
        ax.plot(x, y, drawstyle="steps-post", label=display_oligomer_label(p.label, cal, label_mode),
                **series_style(len(x), cal), **_cycled_line_styles(plotted))
        plotted += 1
    ax.set_xlabel(time_label(cal))
    if plotted:
        calibrate_size_axis(ax, cal, observed_max=observed_max, ylabel="Oligomer size (monomers)")
        if legend_enabled(cal, show_legend):
            _series_legend(ax, plotted)
    else:
        ax.set_ylabel("Oligomer size (monomers)")
        ax.text(0.5, 0.5, f"No pathway lasts ≥ {min_duration} frames", ha="center", va="center", transform=ax.transAxes)
    apply_frame_xlim(ax, cal)
    if show:
        plt.show()
    return fig


def _conditional_transitions(P: np.ndarray) -> np.ndarray:
    """Row-normalise a transition matrix (counts, joint or conditional) to P(b | a).

    An invalid cell is left out of its row's total and passed through as it is.
    Summing it in made the whole row NaN and then zero, so one bad cell erased
    every real transition out of that size -- the matrix was repaired upstream
    and the network drawn from it was still wrong.
    """
    P = np.asarray(P, dtype=float)
    finite = np.where(np.isfinite(P), P, 0.0)
    rows = finite.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        Q = np.where(rows > 0, finite / np.where(rows > 0, rows, 1.0), 0.0)
    return np.where(np.isfinite(P), Q, np.nan)


def _row_normalised(P: np.ndarray) -> bool:
    """True when every row that holds anything already sums to one.

    A matrix with a single live row is never called row-normalised: joint
    probabilities of one source size also sum to one, and with one source the
    node areas carry no information either way, so a warning would only be
    noise. Give this the whole matrix, never a block cut out of it: a row of a
    block sums to less than one whenever the size can also dissolve, fall to a
    monomer or grow past the drawn cap.
    """
    A = np.asarray(P, dtype=float)
    rows = np.where(np.isfinite(A), A, 0.0).sum(axis=1)
    live = rows[np.isfinite(rows) & (rows > 0)]
    if live.size < 2 or not np.allclose(live, 1.0, atol=1e-6):
        return False
    # Counts of one look exactly like probabilities of one. A matrix of whole
    # numbers whose live rows hold a single entry each is a sparse count
    # matrix, so say nothing: warning about it would train the reader to
    # ignore the warning in the case that matters.
    finite = A[np.isfinite(A)]
    whole = bool(np.all(finite == np.round(finite)))
    # Only a finite positive entry counts: an infinite cell made a sparse count
    # matrix look wide, and the network then drew every node the same size.
    positive = np.isfinite(A) & (A > 0)
    widest = int(np.max(positive.sum(axis=1))) if A.size else 0
    return not (whole and widest <= 1)


def _node_mass(full: np.ndarray, labels: np.ndarray, mode: str) -> np.ndarray:
    """How much traffic each drawn size carries, counted over the whole matrix."""
    full = np.asarray(full, dtype=float)
    # An invalid cell is skipped, not allowed to make its row and column zero:
    # nan_to_num after the sum turned the traffic of every size that shares a
    # row or column with one bad cell into nothing.
    finite = np.where(np.isfinite(full), full, 0.0)
    out = finite.sum(axis=1)
    into = finite.sum(axis=0)
    totals = {"out": out, "in": into, "total": out + into}[mode]
    return totals[labels]


def _draw_size_transition_network(ax, M: np.ndarray, labels: np.ndarray, *, thr: float, remove_self_loops: bool,
                                  layout: str, seed: int, calibration, node_size_by: str, show_legend: bool,
                                  conditional: Optional[np.ndarray] = None, node_size_mode: str = "total",
                                  mass: Optional[np.ndarray] = None, mass_is_informative: Optional[bool] = None):
    """Draw the size-transition network on ``ax``; return the NetworkX graph.

    Edges are the conditional probabilities P(size b at t+1 | size a at t) above
    ``thr``; growth (b > a) in blue, shrinkage in vermillion, width proportional
    to probability. Node area shows the traffic through each size -- the
    transitions into it plus the transitions out of it (``mass``) -- or the
    size itself (``size``). Traffic is not abundance: two dimers merging into
    one tetramer give both sizes a mass of two, although the dimer occurred
    twice as often.
    """
    import networkx as nx
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch

    cal = resolve_plot_calibration(calibration)
    P_raw = np.asarray(M, dtype=float)
    Q = _conditional_transitions(P_raw) if conditional is None else np.asarray(conditional, dtype=float)
    if node_size_by == "mass":
        # ``mass`` and ``mass_is_informative`` come from the whole matrix. Taken
        # from the drawn block they would miss every transition to dissolution,
        # to a monomer or to a size above the cap, which is most of the mass of
        # a size that often falls apart.
        informative = (not _row_normalised(P_raw)) if mass_is_informative is None else bool(mass_is_informative)
        if not informative:
            # Every visited row sums to one, so the matrix carries no information
            # about how often a size occurred: a node area from it would say that
            # the rarest size is the most important one.
            warnings.warn(
                "node_size_by='mass' needs counts or joint probabilities; the matrix given is already "
                "row-normalised, so every node is drawn at the same area. Pass the transition counts "
                "for node areas that mean something.",
                UserWarning, stacklevel=2,
            )
            values = np.ones(len(labels), dtype=float)
        elif mass is not None:
            values = np.asarray(mass, dtype=float)
            values = values if np.nanmax(values) > np.nanmin(values) else np.ones_like(values)
        else:
            out = np.nan_to_num(P_raw.sum(axis=1))
            into = np.nan_to_num(P_raw.sum(axis=0))
            totals = {"out": out, "in": into, "total": out + into}[node_size_mode]
            values = totals if np.nanmax(totals) > np.nanmin(totals) else np.ones_like(totals)
    elif node_size_by == "size":
        values = labels.astype(float)
    else:
        raise ValueError("node_size_by must be 'mass' or 'size'")
    areas = scale_node_sizes(values, cal) if len(values) else np.array([])
    if layout == "arc" and len(labels):
        # Keep neighbouring size nodes from overlapping on the line. Clipping
        # each area at the same ceiling flattened every node to one size as soon
        # as the ceiling fell below node_size_min, which is what happens on a
        # hundred states: the whole point of the areas was then lost. The range
        # is rescaled into the space available instead, so the order and the
        # relative differences survive however many states there are.
        fig_w = ax.figure.get_size_inches()[0]
        spacing_pt = fig_w * ax.get_position().width * 72.0 / max(len(labels), 1)
        ceiling = (0.85 * spacing_pt) ** 2
        if areas.size and float(np.nanmax(areas)) > ceiling:
            lo, hi = float(np.nanmin(areas)), float(np.nanmax(areas))
            floor = min(ceiling * 0.12, lo)       # still visible, still smaller
            if hi > lo:
                areas = floor + (areas - lo) / (hi - lo) * (ceiling - floor)
            else:
                areas = np.full_like(areas, ceiling)

    G = nx.DiGraph()
    for idx, size_label in enumerate(labels):
        G.add_node(int(size_label), size=float(areas[idx]), label=str(int(size_label)))
    edges = []
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            prob = float(Q[i, j])
            # An invalid probability is no edge: NaN compares false against the
            # threshold, so it would otherwise be drawn with a NaN width.
            if not np.isfinite(prob) or prob <= thr or (a == b and remove_self_loops):
                continue
            if a == b and layout == "arc":
                # An arc from a point to itself has nowhere to go; the stay
                # probability is read from the matrix figure instead.
                continue
            G.add_edge(int(a), int(b), weight=prob)
            edges.append((int(a), int(b), prob))
    probs = np.array([e[2] for e in edges]) if edges else np.array([])

    def width(prob):
        if probs.size == 0 or probs.max() <= probs.min():
            return 1.0
        return 0.4 + 2.2 * (prob - probs.min()) / (probs.max() - probs.min())

    if layout == "arc":
        x = {int(s): float(s) for s in labels}
        pos = {n: (x[n], 0.0) for n in G.nodes}
        up = max((b - a for a, b, _ in edges if b > a), default=0.0)
        down = max((a - b for a, b, _ in edges if b < a), default=0.0)
        # matplotlib bends an arc3 connection in display pixels: an arc spanning
        # W pixels rises 0.5*rad*W whatever the data limits are, and the panel is
        # far wider than it is tall, so the curvature has to be capped for the
        # longest arc or it is drawn outside the axes.
        ax.figure.canvas.draw_idle()
        box = ax.get_window_extent()
        span = max(float(labels[-1] - labels[0]), 1.0) + 1.2
        px_per_size = max(box.width / span, 1e-6)
        longest_px = max(up, down, 1.0) * px_per_size
        # The box is measured before the layout settles and before the axis
        # labels take their room, so the budget keeps a margin: at 0.72 of the
        # half-panel a growth-only arc still fits after the panel shrinks.
        room_px = (0.40 if (up and down) else 0.72) * max(box.height, 1.0)
        rad = float(min(0.35, 2.0 * room_px / max(longest_px, 1e-6)))
        for a, b, prob in edges:
            color = PALETTE["blue"] if b > a else PALETTE["vermillion"]
            node_r = 0.5 * float(np.sqrt(max(G.nodes[a]["size"], G.nodes[b]["size"])))
            arrow = FancyArrowPatch((x[a], 0.0), (x[b], 0.0), connectionstyle=f"arc3,rad={-rad}",
                                    arrowstyle="-|>", mutation_scale=5, linewidth=width(prob), color=color,
                                    alpha=0.85, shrinkA=node_r + 1.0, shrinkB=node_r + 1.0, zorder=1)
            ax.add_patch(arrow)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[G.nodes[n]["size"] for n in G.nodes],
                               node_color=PALETTE["light_grey"], edgecolors=PALETTE["dark_grey"], linewidths=0.5)
        # networkx switches tick labels off; the size axis needs them.
        ax.tick_params(axis="x", which="both", bottom=True, labelbottom=True)
        ax.set_xlim(labels[0] - 0.6, labels[-1] + 0.6)
        # Height for the highest arc each way, in data units (arc3 peaks at rad*d/2).
        head = 0.35
        ax.set_ylim(-(0.5 * rad * down + head), 0.5 * rad * up + head)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, min_n_ticks=1))
        ax.set_xlabel("Oligomer size (monomers)")
        if up > 0:
            ax.text(0.0, 1.0, "growth", transform=ax.transAxes, ha="left", va="top", fontsize=6, color=PALETTE["blue"])
        if down > 0:
            ax.text(0.0, 0.0, "shrinkage", transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color=PALETTE["vermillion"])
    elif layout == "spring":
        pos = nx.spring_layout(G, seed=seed, weight="weight")
        common = dict(arrows=True, arrowstyle="-|>", arrowsize=6, node_size=[G.nodes[n]["size"] for n in G.nodes])
        fwd = [(a, b) for a, b, _ in edges if b > a]
        rev = [(a, b) for a, b, _ in edges if b < a]
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=fwd, width=[width(G.edges[e]["weight"]) for e in fwd],
                               edge_color=PALETTE["blue"], connectionstyle="arc3,rad=0.2", **common)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=rev, width=[width(G.edges[e]["weight"]) for e in rev],
                               edge_color=PALETTE["vermillion"], connectionstyle="arc3,rad=0.2", **common)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[G.nodes[n]["size"] for n in G.nodes],
                               node_color=PALETTE["light_grey"], edgecolors=PALETTE["dark_grey"], linewidths=0.5)
        nx.draw_networkx_labels(G, pos, ax=ax, labels={n: str(n) for n in G.nodes}, font_size=6)
        ax.axis("off")
        if show_legend:
            ax.legend(handles=[Line2D([0], [0], color=PALETTE["blue"], lw=1.2, label="Growth"),
                               Line2D([0], [0], color=PALETTE["vermillion"], lw=1.2, label="Shrinkage")],
                      loc="upper left", bbox_to_anchor=(1.0, 1.0))
    else:
        raise ValueError("layout must be 'arc' or 'spring'")
    return G


def _size_labels_and_block(M, min_size, cal):
    """The sizes to draw, the block of ``M`` they span, and P(b | a) for them.

    The conditional probabilities are computed over *every* successor state,
    including the ones the drawing leaves out: dissolution, monomers, and sizes
    above ``matrix_max_size``. Normalising the cut-out block instead would turn
    a transition that happens once in a hundred steps into the only thing that
    an oligomer of that size ever does. The full matrix is returned with them,
    because the node areas have to be taken from it for the same reason.
    """
    max_size = np.asarray(M).shape[0] - 1
    if cal.matrix_max_size is not None:
        max_size = min(max_size, int(cal.matrix_max_size))
    if max_size < int(min_size):
        raise ValueError("No size states available for the requested min_size/matrix_max_size")
    labels = np.arange(int(min_size), int(max_size) + 1)
    full = np.asarray(M, dtype=float)
    lo, hi = int(min_size), max_size + 1
    P = full[lo:hi, lo:hi]
    Q = _conditional_transitions(full)[lo:hi, lo:hi]
    return labels, P, Q, full


@styled
def network_plot_global(
    M: np.ndarray,
    thr: float = 1e-3,
    seed: int = 40,
    remove_self_loops: bool = True,
    *,
    min_size: int = 1,
    calibration: Optional[PlotCalibration | dict] = None,
    layout: str = "arc",
    node_size_by: str = "mass",
    show_legend: Optional[bool] = None,
    show: bool = True,
):
    """Directed cluster-size transition network of the whole system.

    ``M`` may hold counts, joint probabilities or conditional probabilities:
    edges always show the conditional probability P(size b at t+1 | size a at t),
    and only those above ``thr`` are drawn. ``layout="arc"`` (default) places
    sizes on a line with growth arcs above it and shrinkage arcs below;
    ``layout="spring"`` gives the force-directed graph of CoAna 3.10. Node area
    shows how often a size occurs (``node_size_by="mass"``) or the size itself
    (``"size"``), bounded by the calibration. Self-transitions (staying at the
    same size) are not drawn. Returns the figure.
    """
    cal = resolve_plot_calibration(calibration)
    labels, P, Q, full = _size_labels_and_block(M, min_size, cal)
    import networkx  # noqa: F401  (checked before a figure is opened)

    fig, ax = new_figure(width="onehalf", height=2.6 if layout == "arc" else 3.6, calibration=cal)
    _draw_size_transition_network(ax, P, labels, thr=thr, remove_self_loops=remove_self_loops, layout=layout,
                                  seed=seed, calibration=cal, node_size_by=node_size_by,
                                  show_legend=legend_enabled(cal, show_legend), conditional=Q,
                                  mass=_node_mass(full, labels, "total"),
                                  mass_is_informative=not _row_normalised(full))
    if show:
        plt.show()
    return fig


def _draw_transition_graph(ax, M: np.ndarray, thr: float = 1e-3, seed: int = 40, node_size_mode: str = "total", *, calibration: Optional[PlotCalibration | dict] = None) -> None:
    """Dashboard panel: size-transition network of one pathway (sizes 1 and up)."""
    cal = resolve_plot_calibration(calibration)
    if node_size_mode not in ("out", "in", "total"):
        raise ValueError("node_size_mode must be one of: out, in, total")
    labels, P, Q, full = _size_labels_and_block(M, 1, cal)
    _draw_size_transition_network(ax, P, labels, thr=thr, remove_self_loops=True, layout="arc", seed=seed,
                                  calibration=cal, node_size_by="mass", show_legend=False, conditional=Q,
                                  node_size_mode=node_size_mode,
                                  mass=_node_mass(full, labels, node_size_mode),
                                  mass_is_informative=not _row_normalised(full))


def _snapshot_graph_on_ax(ax, G, *, label_map=None, node_size: Optional[float] = None, weighted: bool = False,
                          weight_range: Optional[tuple] = None) -> None:
    """Contact network of one snapshot: circular layout, labels for small oligomers only.

    ``weight_range`` is the ``(low, high)`` contact count that the thinnest and
    the thickest edge stand for. Several snapshots of one oligomer are drawn on
    the range of all of them, so a thicker edge in the last frame really does
    mean more contacts than in the first; without it each snapshot is scaled on
    its own and the widths of two frames say nothing about each other.
    """
    import networkx as nx

    ax.set_axis_off()
    n = G.number_of_nodes()
    if n == 0:
        ax.text(0.5, 0.5, "no members", ha="center", va="center", transform=ax.transAxes, fontsize=7)
        return
    pos = nx.circular_layout(G) if n > 1 else {next(iter(G.nodes)): (0.0, 0.0)}
    if node_size is None:
        node_size = float(np.clip(260.0 / max(n, 1) ** 0.8, 12.0, 120.0))
    if G.number_of_edges():
        if weighted:
            w = np.array([float(G.edges[e].get("weight", 1.0)) for e in G.edges])
            lo, hi = (float(min(weight_range)), float(max(weight_range))) if weight_range else (w.min(), w.max())
            widths = (0.4 + 1.8 * np.clip((w - lo) / (hi - lo), 0.0, 1.0) if hi > lo
                      else np.full(len(w), 0.8))
        else:
            widths = 0.6
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=PALETTE["dark_grey"], width=widths)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=PALETTE["blue"], node_size=node_size, linewidths=0)
    if n <= 12:
        labels = {v: str(label_map.get(v, v)) for v in G.nodes} if label_map else {v: str(v) for v in G.nodes}
        nx.draw_networkx_labels(G, pos, ax=ax, labels=labels, font_color="white", font_size=5)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")


def _three_snapshot_axes(ax):
    """Three stacked inset axes with room above each for its title."""
    ax.set_axis_off()
    return [ax.inset_axes([0.0, y0, 1.0, 0.23]) for y0 in (0.64, 0.32, 0.0)]


def _weighted_contact_graph(members, cmap, inter_thresh):
    import networkx as nx

    G = nx.Graph()
    members = list(members)
    G.add_nodes_from(members)
    for i in range(len(members) - 1):
        for j in range(i + 1, len(members)):
            a, b = members[i], members[j]
            if cmap[a, b] >= inter_thresh:
                G.add_edge(a, b, weight=int(cmap[a, b]))
    return G


def _draw_three_config_chain_graphs(ax, members_start, cmap_start, fr_start, members_peak, cmap_peak, fr_peak, members_last, cmap_last, fr_last, inter_thresh, label_map=None, node_size: Optional[float] = None, calibration=None):
    """Dashboard panel 6: contact networks at the first, peak and last frame (edge width = residue contacts)."""
    cal = resolve_plot_calibration(calibration)
    subaxes = _three_snapshot_axes(ax)
    drawn = [_weighted_contact_graph(m, c, inter_thresh)
             for m, c in zip((members_start, members_peak, members_last),
                             (cmap_start, cmap_peak, cmap_last))]
    span = _weight_range(drawn)
    for sub, name, G, members, fr in zip(
        subaxes, ("First", "Peak", "Last"), drawn,
        (members_start, members_peak, members_last), (fr_start, fr_peak, fr_last),
    ):
        _snapshot_graph_on_ax(sub, G, label_map=label_map, node_size=node_size, weighted=True,
                              weight_range=span)
        sub.set_title(f"{name}: {_time_text(fr, cal)}, N = {len(members)}", fontsize=7, loc="center", pad=1.5)


def _time_text(frame, calibration) -> str:
    cal = resolve_plot_calibration(calibration)
    if cal.time_per_frame is None:
        return f"frame {int(frame)}"
    t, _ = time_axis([frame], cal)
    return f"{t[0]:g} {cal.time_unit}"


def _draw_chain_graph(ax, members, cmap, inter_thresh, title="", label_map=None, node_size: Optional[float] = None):
    """Contact network of one set of members (kept for code that calls it directly)."""
    G = _weighted_contact_graph(members, cmap, inter_thresh)
    if G.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No members", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return
    _snapshot_graph_on_ax(ax, G, label_map=label_map, node_size=node_size, weighted=True)
    if title:
        ax.set_title(title, fontsize=7, loc="center")


def _fmt_member_list(members, per_line: int = 9, max_lines: int = 8) -> str:
    """Compact multi-line member-id listing (plain ints, capped line count)."""
    vals = [str(int(m)) for m in members]
    lines = [" ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    if len(lines) > max_lines:
        shown = max_lines * per_line
        lines = lines[:max_lines] + [f"... (+{len(vals) - shown} more)"]
    return "\n".join(lines)


def _weight_range(graphs) -> Optional[tuple]:
    """The contact counts the thinnest and thickest edge of a set stand for."""
    weights = [float(d.get("weight", 1.0)) for G in graphs for *_e, d in G.edges(data=True)]
    return (min(weights), max(weights)) if weights else None


def _draw_snapshot_network(ax, G, label_map=None, node_size: Optional[float] = None):
    _snapshot_graph_on_ax(ax, G, label_map=label_map, node_size=node_size, weighted=False)


def draw_panel9_small_world(ax9, *, cache: ContactCache, pathway: Pathway, members_start, fr_start, members_peak, fr_peak, members_last, fr_last, inter_thresh: int, label_map=None, n_rand: int = 30, seed: int = 0, node_size: Optional[float] = None, calibration=None):
    """Dashboard panel 9: contact graphs at the first, peak and last frame with small-world index S."""
    t_start, t_peak, t_last = _snapshot_indices(pathway)
    s0 = int(_pathway_get(pathway, "start_idx"))
    cmaps = [cache.cmaps[s0 + t] for t in (t_start, t_peak, t_last)]
    graphs = [build_contact_graph_snapshot(m, c, inter_thresh) for m, c in zip((members_start, members_peak, members_last), cmaps)]
    span = _weight_range(graphs)
    scores = [small_worldness_S(G, n_rand=n_rand, seed=seed + k + 1) for k, G in enumerate(graphs)]

    def fmt(x):
        return f"{x:.2f}" if np.isfinite(x) else "n/a"

    subaxes = _three_snapshot_axes(ax9)
    for sub, name, G, sc, fr, members in zip(subaxes, ("First", "Peak", "Last"), graphs, scores,
                                             (fr_start, fr_peak, fr_last), (members_start, members_peak, members_last)):
        _snapshot_graph_on_ax(sub, G, label_map=label_map, node_size=node_size, weighted=True,
                              weight_range=span)
        sub.set_title(f"{name}: N = {len(members)}, S = {fmt(sc.S)}", fontsize=7, loc="center", pad=1.5)
    return {"start": scores[0], "peak": scores[1], "last": scores[2]}


def _frame_title(frame: int, calibration=None) -> str:
    """"Frame 120", or "60 ns" when the calibration carries a time step."""
    cal = resolve_plot_calibration(calibration)
    x, label = time_axis([int(frame)], cal)
    if label.startswith("Frame"):
        return f"Frame {int(frame)}"
    return f"{float(x[0]):g} {cal.time_unit}"


def _trajectory_step(frames) -> Optional[int]:
    """Trajectory frames per analysed frame, or ``None`` when the sampling is irregular.

    A stride is a single number only when every gap is the same. Taking the
    smallest gap of an irregular cache (two caches joined, a hand-made subset)
    turned frames 0, 1 and 100 into a lifetime of three frames and an MSD lag
    axis of three units, understating the elapsed time a hundredfold. Callers
    must handle ``None`` rather than multiply by a number that does not exist.
    """
    frames = np.asarray(frames)
    if frames.size > 1:
        diffs = np.diff(frames.astype(np.int64))
        # A repeated frame (elapsed time zero) and a frame out of order have no
        # single physical lag between them, so neither is a stride: dropping the
        # non-positive gaps instead let a cache of [0, 0, 5], which a plain
        # subset by indices produces, be drawn as 2.5 ns a step.
        if not bool(np.all(diffs > 0)):
            return None
        first = int(diffs[0])
        return first if bool(np.all(diffs == first)) else None
    return 1


def _closing_step(cache_frames, frames) -> tuple:
    """How far past its last observation the final state of a record is drawn.

    Nothing is drawn past the record's last observation unless an analysed
    frame after it says the record had ended by then: an oligomer still there
    in the last analysed frame is right-censored, and reporting its span as a
    measured lifetime overstates what the run shows, whether the sampling is
    regular or not. Where a later frame exists, the closing step is one stride
    on a regular cache, and on an irregular one no longer than the sampling the
    record itself was seen at: a record seen at frames 0 and 1 of a cache
    holding 0, 1 and 100 was drawn flat across the gap and called 100 frames
    long, when all that is known is that it was gone by frame 100.
    """
    cf = np.asarray(cache_frames)
    # Present in the first analysed frame: its age is unknown, however it ends,
    # which is the left censoring the survival analysis records and the manual
    # explains. The span is a lower bound, not a lifetime.
    record_first = int(np.min(frames)) if np.size(frames) else None
    left_censored = bool(cf.size and record_first is not None and record_first <= int(np.min(cf)))

    def _start_unknown(scale) -> bool:
        """Whether the record's age at its first observation is unknown.

        A gap before the first observation does the same to the start as a gap
        after the last one does to the end: a record first seen at frame 100 of
        a cache holding 0, 100, 101, 102 may have formed at any time after
        frame 0, so its span is a lower bound and not a measured lifetime. With
        a regular stride the previous analysed frame is one step back and
        nothing changes.
        """
        if left_censored or record_first is None or not cf.size or scale is None:
            return left_censored
        before = cf[cf < record_first]
        if not before.size:
            return False
        return bool(int(record_first) - int(np.max(before)) > int(scale))
    # "The next analysed frame" only means something while the frames run
    # forward: in a cache whose frames repeat or go backwards there is no next
    # one, and the record is reported over the span it covers instead.
    if cf.size > 1 and not bool(np.all(np.diff(cf.astype(np.int64)) > 0)):
        return 0, False
    record = np.asarray(frames)
    if not record.size:
        return 0, False
    later = cf[cf > int(np.max(record))]
    if not later.size:
        # Still there when the analysis stopped: a lower bound, not a lifetime.
        return 0, False
    step = _trajectory_step(cf if cf.size > 1 else record)
    if step is not None:
        return int(step), not _start_unknown(step)
    if record.size < 2:
        # One observation on an irregular cache: the next analysed frame may be
        # far away, and nothing says the record lasted into the gap.
        return 0, False
    next_gap = int(np.min(later) - int(np.max(record)))
    gaps = np.diff(np.asarray(record, dtype=np.int64))
    gaps = gaps[gaps > 0]
    if not gaps.size:
        # The record's own frames give no scale (one frame, or repeated), so
        # the gap to the next analysed frame is not one to draw across.
        return 0, False
    own = int(np.min(gaps))
    if next_gap <= own:
        return next_gap, not _start_unknown(own)
    return own, False


PANEL_TITLES = {
    1: "Size",
    2: "Contacts within the oligomer",
    3: "Size free energy",
    4: "Size transitions",
    5: "Size transition network",
    6: "Contact networks",
    7: "Compactness",
    8: "Mean squared displacement",
    9: "Small-world index",
}


def _draw_panel(fig, ax, panel_id: int, *, cache: ContactCache, pathway: Pathway, frames: np.ndarray, sizes: np.ndarray, inter_thresh: int, compactness_mode: str = "density", rg_use_mic: bool = True, transition_thr: float = 1e-3, label_map=None, msd_max_lag: int = 150, hide_member_curves: bool = True, hide_oligomer_curve: bool = False, sw_n_rand: int = 30, sw_seed: int = 0, calibration: Optional[PlotCalibration | dict] = None, panel6_node_size: Optional[float] = None, panel9_node_size: Optional[float] = None, show_legend: Optional[bool] = None):
    cal = resolve_plot_calibration(calibration)
    s = int(_pathway_get(pathway, "start_idx"))
    dur = int(_pathway_get(pathway, "duration"))
    sets = list(_pathway_get(pathway, "sets"))
    x, xlabel = time_axis(frames, cal)
    line = series_style(len(x), cal)
    if panel_id in (1, 2, 7):
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

    if panel_id == 1:
        # The stride belongs to the cache: a pathway that lives for one frame
        # has no gap of its own to measure, and would otherwise be drawn and
        # annotated as if the trajectory had been analysed frame by frame.
        step, closed = _closing_step(cache.frames, frames)
        x_end, _ = time_axis([frames[-1] + step], cal)
        # The last point only closes the final step of the staircase; a marker
        # there would claim an observation at a frame the oligomer never saw.
        tail = dict(line)
        if tail.get("marker"):
            tail["markevery"] = slice(0, -1)
        ax.plot(np.append(x, x_end), np.append(sizes, sizes[-1]), drawstyle="steps-post", color=PALETTE["blue"], **tail)
        ax.set_xlabel(xlabel)
        calibrate_size_axis(ax, cal, observed_max=float(np.max(sizes)) if len(sizes) else None, ylabel="Oligomer size (monomers)")
        # The lifetime is the span the oligomer was seen over, measured on the
        # frame numbers themselves: first to last, plus the step that closes the
        # last state. Multiplying the number of analysed frames by one stride
        # said three frames for an oligomer seen at frames 0, 1 and 100.
        # First to last of the frames themselves, so a record whose frames are
        # not in order is reported over the time it covers rather than with a
        # negative lifetime.
        spanned = (int(np.max(frames)) - int(np.min(frames)) + int(step)) if len(frames) else 0
        life = (f"{spanned} frames" if cal.time_per_frame is None
                else f"{spanned * float(cal.time_per_frame):g} {cal.time_unit}")
        # Without a frame to close at, the number is the span between the first
        # and the last observation, which is not the same claim as a lifetime;
        # and a record seen once, with nothing after it, has no span at all.
        said = ("seen in one frame" if (not closed and spanned == 0)
                else f"{'lifetime' if closed else 'seen over'} {life}")
        ax.text(0.98, 0.04, said,
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
        return {}

    if panel_id == 2:
        intercontacts = np.array([intra_cluster_contacts(sets[t], cache.cmaps[s + t]) for t in range(dur)], dtype=float)
        ax.plot(x, intercontacts, color=PALETTE["blue"], **line)
        ax.set_xlabel(xlabel)
        calibrate_contact_axis(ax, cal, ylabel="Inter-monomer contacts")
        if cal.contact_ylim is None and cal.contact_scale == "linear":
            ax.set_ylim(bottom=0)
        return {"intercontacts": intercontacts}

    if panel_id == 3:
        profile = compute_free_energy_from_sizes(sizes, shift_min_to_zero=True)
        # Plot the uncertainty, not just the curve: most bins hold few frames.
        if profile.F_stderr is not None:
            ax.errorbar(profile.sizes, profile.F_over_kBT, yerr=profile.F_stderr, marker="o", markersize=cal.marker_size,
                        linewidth=cal.line_width, elinewidth=0.6, color=PALETTE["blue"])
        else:
            ax.plot(profile.sizes, profile.F_over_kBT, marker="o", markersize=cal.marker_size, color=PALETTE["blue"])
        ax.set_xlabel("Oligomer size (monomers)")
        ax.set_ylabel(r"$F/k_\mathrm{B}T$")
        integer_axis(ax, "x")
        if len(profile.sizes) == 1:
            only = float(profile.sizes[0])
            ax.set_xlim(only - 1.0, only + 1.0)
        return {"free_energy": profile}

    if panel_id == 4:
        T = pathway_transition_matrix(list(sizes))
        M = _transition_prob_matrix(T, normalise="all")
        Mp, labels = matrix_display_slice(M, min_size=1, calibration=cal)
        _draw_size_matrix(ax, Mp, labels, normalise="all", cmap="Blues", log_color=True, calibration=cal)
        ax.set_xlabel("Size at t+1")
        ax.set_ylabel("Size at t")
        return {"T_counts": T, "M_prob": M}

    if panel_id == 5:
        T = pathway_transition_matrix(list(sizes))
        M = _transition_prob_matrix(T, normalise="all")
        try:
            _draw_transition_graph(ax, M, thr=transition_thr, node_size_mode="total", calibration=cal)
        except ImportError:
            ax.axis("off")
            ax.text(0.5, 0.5, "networkx not installed", ha="center", va="center", transform=ax.transAxes)
        return {"M_prob": M}

    if panel_id == 6:
        t_start, t_peak, t_last = _snapshot_indices(pathway)
        members = [sorted(list(sets[t])) for t in (t_start, t_peak, t_last)]
        try:
            _draw_three_config_chain_graphs(
                ax, members[0], cache.cmaps[s + t_start], int(frames[t_start]),
                members[1], cache.cmaps[s + t_peak], int(frames[t_peak]),
                members[2], cache.cmaps[s + t_last], int(frames[t_last]),
                inter_thresh=inter_thresh, label_map=label_map, node_size=panel6_node_size, calibration=cal,
            )
        except ImportError:
            ax.axis("off")
            ax.text(0.5, 0.5, "networkx not installed", ha="center", va="center", transform=ax.transAxes)
        return {}

    if panel_id == 7:
        y = compactness_timeseries(cache, pathway, inter_thresh, mode=compactness_mode, rg_use_mic=rg_use_mic)
        if np.isnan(y).all():
            ax.axis("off")
            ax.text(0.5, 0.5, f"Compactness '{compactness_mode}' unavailable", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.plot(x, y, color=PALETTE["blue"], **line)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(COMPACTNESS_LABELS.get(compactness_mode.lower(), compactness_mode))
        return {"compactness": y}

    if panel_id == 8:
        try:
            msd_out = msd_pathway_peak_members(cache, pathway, max_lag=msd_max_lag)
            lags = np.asarray(msd_out["lags"], dtype=float)
            dt = float(cal.time_per_frame) if cal.time_per_frame is not None else 1.0
            # lags count analysed-frame steps; on a strided cache one such step
            # is `step` trajectory frames, which is what dt refers to.
            # The stride belongs to the cache, as in panel 1: a pathway of one
            # frame has no gap of its own, and would be read as frame by frame.
            step = _trajectory_step(cache.frames if np.size(cache.frames) > 1 else frames)
            if step is None:
                # The lags count analysed-frame steps, which are not all the
                # same length here, so no time axis can be put under them.
                lag_x = lags
                irregular_lag = True
            else:
                lag_x = lags * step * dt
                irregular_lag = False
            if not hide_member_curves:
                for k, curve in enumerate(msd_out["msd_members"]):
                    ax.plot(lag_x, curve, linewidth=0.5, alpha=0.5, color=PALETTE["grey"],
                            label="Peak members" if k == 0 else None)
            ax.plot(lag_x, msd_out["msd_mean"], color=PALETTE["blue"], label="Peak-member mean", linewidth=1.2)
            if not hide_oligomer_curve:
                ax.plot(lag_x, msd_out["msd_oligo"], color=PALETTE["vermillion"], label="Peak-member centre", linewidth=1.2)
            ax.set_xlabel("Lag (analysed frames, unevenly spaced)" if irregular_lag
                          else time_label(cal, lag=True))
            ax.set_ylabel("MSD (Å$^2$)")
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.text(0.98, 0.04, f"peak N = {len(msd_out['peak_members'])}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
            if legend_enabled(cal, show_legend):
                ax.legend(loc="upper left")
            return {"msd": msd_out}
        except Exception as exc:
            ax.axis("off")
            ax.text(0.5, 0.5, f"MSD unavailable\n{exc}", ha="center", va="center", transform=ax.transAxes, fontsize=7)
            return {"msd": None}

    if panel_id == 9:
        t_start, t_peak, t_last = _snapshot_indices(pathway)
        members = [sorted(list(sets[t])) for t in (t_start, t_peak, t_last)]
        try:
            sw_scores = draw_panel9_small_world(
                ax, cache=cache, pathway=pathway,
                members_start=members[0], fr_start=int(frames[t_start]),
                members_peak=members[1], fr_peak=int(frames[t_peak]),
                members_last=members[2], fr_last=int(frames[t_last]),
                inter_thresh=inter_thresh, label_map=label_map, n_rand=sw_n_rand, seed=sw_seed,
                node_size=panel9_node_size, calibration=cal,
            )
            return {"small_world": sw_scores}
        except ImportError:
            ax.axis("off")
            ax.text(0.5, 0.5, "networkx not installed", ha="center", va="center", transform=ax.transAxes)
            return {"small_world": None}

    raise ValueError(f"Unknown panel_id {panel_id}")


def _panel_figure_height(panel_id: int) -> float:
    return 3.4 if panel_id in (6, 9) else 2.5


@styled
def plot_oligomer_panel(cache: ContactCache, finished: Iterable[Pathway], label: str, panel=1, *, inter_thresh: int = 1, use_segids: bool = False, compactness_mode: str = "density", rg_use_mic: bool = True, transition_thr: float = 1e-3, msd_max_lag: int = 150, hide_member_curves: bool = True, hide_oligomer_curve: bool = False, sw_n_rand: int = 30, sw_seed: int = 0, figsize=None, show: bool = True, calibration: Optional[PlotCalibration | dict] = None, label_mode: Optional[str] = None, show_legend: Optional[bool] = None, panel6_node_size: Optional[float] = None, panel9_node_size: Optional[float] = None):
    """One panel of the oligomer dashboard (1-9 or its name, e.g. ``"msd"``) as a single-column figure.

    Returns ``(fig, ax, extra)``, where ``extra`` holds the panel's data.
    """
    panel_id = _resolve_panel_id(panel)
    pathway = _find_pathway(finished, label)
    s = int(_pathway_get(pathway, "start_idx"))
    dur = int(_pathway_get(pathway, "duration"))
    if dur <= 0:
        raise ValueError(f"pathway '{label}' has no frames, so there is nothing to draw")
    frames = np.asarray(cache.frames[s : s + dur], dtype=int)
    sizes = np.asarray(_pathway_get(pathway, "sizes"), dtype=int)

    fig, ax = new_figure(width="single", height=_panel_figure_height(panel_id), figsize=figsize, calibration=calibration)
    extra = _draw_panel(
        fig, ax, panel_id, cache=cache, pathway=pathway, frames=frames, sizes=sizes, inter_thresh=inter_thresh,
        compactness_mode=compactness_mode, rg_use_mic=rg_use_mic, transition_thr=transition_thr,
        label_map=_get_label_map(cache, use_segids), msd_max_lag=msd_max_lag, hide_member_curves=hide_member_curves,
        hide_oligomer_curve=hide_oligomer_curve, sw_n_rand=sw_n_rand, sw_seed=sw_seed, calibration=calibration,
        panel6_node_size=panel6_node_size, panel9_node_size=panel9_node_size, show_legend=show_legend,
    )
    ax.set_title(f"{PANEL_TITLES[panel_id]}: {display_oligomer_label(label, calibration, label_mode)}", loc="left", fontsize=8)
    if show:
        plt.show()
    return fig, ax, extra


@styled
def monitor_oligomer_label(cache: ContactCache, finished: Iterable[Pathway], label: str, inter_thresh: int, temperature_K: float = 330.0, transition_thr: float = 1e-3, figsize=None, use_segids: bool = False, compactness_mode: str = "density", rg_use_mic: bool = True, msd_max_lag: int = 150, hide_member_curves: bool = True, hide_oligomer_curve: bool = False, sw_n_rand: int = 30, sw_seed: int = 0, show: bool = True, calibration: Optional[PlotCalibration | dict] = None, label_mode: Optional[str] = None, show_legend: Optional[bool] = None, panel6_node_size: Optional[float] = None, panel9_node_size: Optional[float] = None):
    """Nine-panel dashboard of one legacy pathway (double column).

    Panels: (a) size, (b) contacts within the oligomer, (c) size free energy
    with standard errors, (d) size-transition matrix, (e) size-transition
    network, (f) contact networks at the first, peak and last frame, (g)
    compactness, (h) mean squared displacement of the peak members and (i)
    small-world index of the three snapshots. Returns a dict with the panel
    data and the figure (key ``"figure"``).
    """
    pathway = _find_pathway(finished, label)
    s = int(_pathway_get(pathway, "start_idx"))
    dur = int(_pathway_get(pathway, "duration"))
    if dur <= 0:
        raise ValueError("This pathway has duration 0")

    frames = np.asarray(cache.frames[s : s + dur], dtype=int)
    sizes = np.asarray(_pathway_get(pathway, "sizes"), dtype=int)
    fig, axs = new_figure(3, 3, width="double", height=7.0, figsize=figsize, calibration=calibration)
    axes = list(np.ravel(axs))

    extras = {}
    for panel_id, ax in enumerate(axes, start=1):
        extra = _draw_panel(
            fig, ax, panel_id, cache=cache, pathway=pathway, frames=frames, sizes=sizes, inter_thresh=inter_thresh,
            compactness_mode=compactness_mode, rg_use_mic=rg_use_mic, transition_thr=transition_thr,
            label_map=_get_label_map(cache, use_segids), msd_max_lag=msd_max_lag,
            hide_member_curves=hide_member_curves, hide_oligomer_curve=hide_oligomer_curve,
            sw_n_rand=sw_n_rand, sw_seed=sw_seed, calibration=calibration,
            panel6_node_size=panel6_node_size, panel9_node_size=panel9_node_size, show_legend=show_legend,
        )
        extras.update(extra)
    for k, ax in enumerate(axes):
        ax.set_title(f"({chr(ord('a') + k)}) {PANEL_TITLES[k + 1]}", loc="left", fontsize=7)
    fig.suptitle(f"Oligomer {display_oligomer_label(label, calibration, label_mode)}", fontsize=9)
    if show:
        plt.show()

    free_energy = compute_free_energy_from_sizes(sizes, shift_min_to_zero=True, temperature_K=temperature_K)
    return {
        "pathway": pathway,
        "frames": frames,
        "sizes": sizes,
        "T_counts": pathway_transition_matrix(list(sizes)),
        "free_energy_kBT": {
            "size": free_energy.sizes,
            "count": free_energy.counts,
            "F_over_kBT": free_energy.F_over_kBT,
            "F_joule": free_energy.F_joule,
        },
        "msd": extras.get("msd"),
        "small_world": extras.get("small_world"),
        "compactness": extras.get("compactness"),
        "figure": fig,
    }


def _draw_panel9_style_snapshot_on_ax(
    ax,
    cache: ContactCache,
    members,
    frame: int,
    inter_thresh: int,
    label_map=None,
    n_rand: int = 30,
    seed: int = 0,
    frame_is_index: bool = False,
    node_size: Optional[float] = None,
    calibration: Optional[PlotCalibration | dict] = None,
    weight_range: Optional[tuple] = None,
):
    """Draw one contact-graph snapshot with its small-world index on an existing axis.

    ``weight_range`` lets a caller drawing several snapshots give them one edge
    width scale; on its own each snapshot is scaled by its own extremes.
    """
    if frame_is_index:
        idx = int(frame)
        if idx < 0 or idx >= len(cache.frames):
            raise ValueError(f"frame index out of range: {idx}")
        fr_num = int(cache.frames[idx])
    else:
        frame_to_idx = {int(f): i for i, f in enumerate(cache.frames)}
        fr_num = int(frame)
        if fr_num not in frame_to_idx:
            raise ValueError(f"frame {fr_num} not found in cache.frames")
        idx = frame_to_idx[fr_num]

    members = sorted(list(members))
    cmap = cache.cmaps[idx]
    G = build_contact_graph_snapshot(members, cmap, inter_thresh)
    score = small_worldness_S(G, n_rand=n_rand, seed=seed)
    fmt = lambda x: f"{x:.2f}" if np.isfinite(x) else "n/a"  # noqa: E731
    _snapshot_graph_on_ax(ax, G, label_map=label_map, node_size=node_size, weighted=True,
                          weight_range=weight_range)
    ax.set_title(f"{_frame_title(fr_num, calibration)}\nN = {len(members)}, S = {fmt(score.S)}",
                 fontsize=6, loc="center", pad=2)
    return {"frame": fr_num, "members": members, "S": score.S, "C": score.C, "L": score.L, "Cr": score.Cr, "Lr": score.Lr, "n": score.n, "m": score.m}


@styled
def plot_small_world_range(
    cache: ContactCache,
    finished: Iterable[Pathway],
    target_label: str,
    i: int,
    j: int,
    inter_thresh: int,
    *,
    by: str = "pathway_index",
    n_rand: int = 30,
    seed: int = 0,
    label_map=None,
    ncols: int = 5,
    cell_figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    label_mode: str = "full",
    panel9_node_size: Optional[float] = None,
    calibration: Optional[PlotCalibration | dict] = None,
):
    """Contact-graph snapshots with small-world index S for a range of one pathway's frames.

    Parameters
    ----------
    by
        ``"pathway_index"`` interprets ``i`` and ``j`` as pathway-local indices.
        ``"absolute_frame"`` interprets them as trajectory frame numbers.
    ncols
        Number of snapshots per row (default 5). Each cell is
        ``7 in / ncols`` wide unless ``cell_figsize`` is given.

    Returns ``(fig, axes, table)`` with one table row per snapshot.
    """
    pathway = next((p for p in finished if _pathway_get(p, "label") == target_label), None)
    if pathway is None:
        raise ValueError(f"Pathway label not found: {target_label}")
    if int(ncols) < 1:
        raise ValueError("ncols must be at least 1")

    start_idx = int(_pathway_get(pathway, "start_idx"))
    duration = int(_pathway_get(pathway, "duration"))
    sets = list(_pathway_get(pathway, "sets"))

    if by == "pathway_index":
        t_start = max(0, int(i))
        t_end = min(duration - 1, int(j))
        if t_start > t_end:
            raise ValueError(f"Invalid pathway index range after clipping: {t_start}..{t_end}")
        selected_t = list(range(t_start, t_end + 1))
    elif by == "absolute_frame":
        selected_t = []
        for t in range(duration):
            cache_idx = start_idx + t
            fr = int(cache.frames[cache_idx])
            if int(i) <= fr <= int(j):
                selected_t.append(t)
        if not selected_t:
            raise ValueError(f"No frames found for label '{target_label}' in frame range [{i}, {j}]")
    else:
        raise ValueError("`by` must be either 'pathway_index' or 'absolute_frame'")

    n_panels = len(selected_t)
    ncols = int(min(ncols, max(n_panels, 1)))
    nrows = max(1, math.ceil(n_panels / ncols))
    if cell_figsize is None:
        cell = max(7.0 / max(ncols, 5), 3.25 / max(ncols, 1))
        cell_figsize = (cell, cell)
    fig, axes = new_figure(nrows, ncols, figsize=(cell_figsize[0] * ncols, cell_figsize[1] * nrows + 0.25))
    axes = np.atleast_1d(axes).ravel()

    # One width scale over the whole strip, so a thicker edge in a later frame
    # means more contacts and not merely a different frame.
    span = _weight_range([build_contact_graph_snapshot(sets[t], cache.cmaps[start_idx + t], inter_thresh)
                          for t in selected_t])
    rows = []
    for k, t in enumerate(selected_t):
        ax = axes[k]
        cache_idx = start_idx + t
        fr_num = int(cache.frames[cache_idx])
        # By index: the frame number is ambiguous on a cache that holds one
        # frame twice (a subset taken by indices), and the lookup from number
        # to index then drew a different frame's contacts.
        info = _draw_panel9_style_snapshot_on_ax(
            ax=ax, cache=cache, members=sets[t], frame=cache_idx, inter_thresh=inter_thresh,
            label_map=label_map, n_rand=n_rand, seed=seed + k, frame_is_index=True,
            node_size=panel9_node_size, calibration=calibration, weight_range=span,
        )
        rows.append({
            "label": target_label,
            "display_label": display_oligomer_label(target_label, label_mode=label_mode),
            "pathway_t": int(t),
            "frame": int(fr_num),
            "n_members": int(len(info["members"])),
            "members": info["members"],
            "S": info["S"],
            "C": info["C"],
            "L": info["L"],
            "Cr": info["Cr"],
            "Lr": info["Lr"],
            "n": info["n"],
            "m": info["m"],
        })

    for k in range(n_panels, len(axes)):
        axes[k].axis("off")

    fig.suptitle(f"Oligomer {display_oligomer_label(target_label, label_mode=label_mode)}", fontsize=8)
    if show:
        plt.show()
    return fig, axes, pd.DataFrame(rows)


@styled
def plot_panel9_style_snapshot(cache: ContactCache, members, frame: int, inter_thresh: int, label_map=None, n_rand: int = 30, seed: int = 0, figsize=None, frame_is_index: bool = False, show: bool = True, node_size: Optional[float] = None, calibration: Optional[PlotCalibration | dict] = None):
    """Contact graph of ``members`` at one frame with its small-world index S. Returns ``(fig, ax, info)``."""
    fig, ax = new_figure(width="single", height=2.6, figsize=figsize, calibration=calibration)
    out = _draw_panel9_style_snapshot_on_ax(
        ax=ax, cache=cache, members=members, frame=frame, inter_thresh=inter_thresh, label_map=label_map,
        n_rand=n_rand, seed=seed, frame_is_index=frame_is_index, node_size=node_size, calibration=calibration,
    )
    if show:
        plt.show()
    return fig, ax, out


@styled
def draw_transition_graph_from_prob(
    M: np.ndarray,
    thr: float = 1e-3,
    min_size: int = 2,
    max_size: Optional[int] = None,
    calibration: Optional[PlotCalibration | dict] = None,
    title: Optional[str] = None,
    *,
    layout: str = "arc",
    node_size_by: str = "mass",
    show_legend: Optional[bool] = None,
    show: bool = True,
):
    """Draw a directed size-transition network from a transition matrix.

    ``M[a, b]`` counts (or gives the probability of) transitions from oligomer
    size ``a`` to size ``b``; rows are normalised, so edges show
    P(size b at t+1 | size a at t). Use ``min_size=2`` to exclude monomers.
    See :func:`network_plot_global` for ``layout`` and ``node_size_by``.
    The calibration you pass is not modified.

    Returns the NetworkX graph for further inspection; the figure is
    ``plt.gcf()``.
    """
    cal = resolve_plot_calibration(calibration, matrix_max_size=int(max_size) if max_size is not None else None)
    labels, P, Q, full = _size_labels_and_block(M, min_size, cal)
    import networkx  # noqa: F401  (checked before a figure is opened)

    fig, ax = new_figure(width="onehalf", height=2.6 if layout == "arc" else 3.6, calibration=cal)
    G = _draw_size_transition_network(ax, P, labels, thr=thr, remove_self_loops=True, layout=layout, seed=40,
                                      calibration=cal, node_size_by=node_size_by,
                                      show_legend=legend_enabled(cal, show_legend), conditional=Q,
                                      mass=_node_mass(full, labels, "total"),
                                      mass_is_informative=not _row_normalised(full))
    if title:
        ax.set_title(title, loc="center")
    if show:
        plt.show()
    return G
