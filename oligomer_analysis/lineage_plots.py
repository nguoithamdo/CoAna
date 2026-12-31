# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
from __future__ import annotations

"""Figure utilities for split/merge-aware aggregation analysis.

This module implements the four core figure classes for protein aggregation:

1. whole-system background plots
2. lineage graph with split/merge events
3. fate plot showing lineage size vs time
4. deep-dive dashboards for representative on- and off-pathway lineages

All figures use the CoAna house style (:mod:`oligomer_analysis.plotting_common`):
journal column widths, 7-8 pt text, colour-blind-safe colours and, when the
calibration gives ``time_per_frame``, a time axis in physical units. All
size-bearing plots accept ``calibration`` so the same code works for small
oligomers and large assemblies up to ~100 monomers or more.
"""

from typing import Optional

import numpy as np

from .lineage import ancestry_edges, representative_pathways_for_lineages
from .models import ContactCache, LineageTrackingResult
from .monitor import monitor_oligomer_label
from .system_analysis import build_system_summary_dataframe
from .plotting_common import (
    CLASS_COLORS,
    EVENT_COLORS,
    PALETTE,
    PlotCalibration,
    calibrate_contact_axis,
    calibrate_size_axis,
    apply_frame_xlim,
    declutter_texts,
    integer_axis,
    label_panels,
    legend_enabled,
    new_figure,
    resolve_plot_calibration,
    scale_node_sizes,
    series_style,
    styled,
    time_axis,
)

CLASS_ORDER = ("on-pathway", "off-pathway", "uncertain")
CLASS_NAMES = {"on-pathway": "On-pathway", "off-pathway": "Off-pathway", "uncertain": "Uncertain"}
EVENT_NAMES = {
    "split": "Split",
    "merge": "Merge",
    "split_merge": "Split and merge",
    "rearrangement": "Rearrangement",
    "growth": "Growth",
    "shrink": "Shrinkage",
    "death": "Dissolution",
    "birth": "Birth",
    "continuation": "Continuation",
}


def _frame_step(frames, fallback: int = 1) -> int:
    """Spacing of consecutive analysed frames (1 unless the cache was strided).

    A segment that lived for one frame cannot show its own spacing, so the
    caller passes the stride of the whole analysis as ``fallback``; drawing it
    one frame wide on a strided cache would make it ten times too narrow.
    """
    if len(frames) > 1:
        diffs = np.diff(np.asarray(frames, dtype=float))
        diffs = diffs[diffs > 0]
        if diffs.size:
            return int(np.min(diffs))
    return int(fallback)


def _global_step(result) -> int:
    """The stride of the analysis, from every segment that spans two frames."""
    steps = [_frame_step(seg.frames, 0) for seg in getattr(result, "segments", [])]
    steps = [st for st in steps if st > 0]
    return min(steps) if steps else 1


def _analysed_frames(result) -> np.ndarray:
    """Every frame the analysis looked at, in order.

    The segments alone are not all of them: a frame in which nothing survived
    is analysed too, and the events record it. Without those, a segment that
    dissolved was either drawn across the empty frames that followed it, up to
    whatever appeared next, or stopped short of the frame its own death was
    recorded in.
    """
    seen = set()
    for seg in getattr(result, "segments", []):
        seen.update(int(f) for f in seg.frames)
    for ev in getattr(result, "events", []):
        for attr in ("prev_frame", "next_frame"):
            value = getattr(ev, attr, None)
            if value is not None:
                seen.add(int(value))
    return np.array(sorted(seen), dtype=np.int64)


def _segment_end(seg, step: int, analysed: np.ndarray) -> float:
    """Where a segment's bar stops: at the next analysed frame, at the latest.

    Closing with the segment's own spacing drew a bar nine frames past the end
    of an irregular run and over the child it merged into, and the connector
    to that child then ran backwards in time. The bar may reach the next frame
    the analysis looked at and no further; a segment still there in the last
    analysed frame stops at its last observation.
    """
    last = int(seg.frames[-1]) if len(seg.frames) else int(seg.end_frame)
    later = analysed[analysed > last] if analysed.size else np.array([], dtype=np.int64)
    if not later.size:
        return float(last)
    # The next analysed frame is where the bar stops. Its own spacing is used
    # only to stop it earlier, and a segment seen in one frame has none: taking
    # the global step there, which is 1 whenever no segment spans two frames,
    # drew a fifth of a bar on a cache sampled every five frames.
    own = _frame_step(seg.frames, 0)
    if own <= 0:
        own = step if step > 0 else int(later[0]) - last
    return float(min(last + own, int(later[0])))


@styled
def plot_whole_system_background(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    figsize=None,
    calibration: Optional[PlotCalibration | dict] = None,
    max_oligomer_size: Optional[int] = None,
    size_tick_step: Optional[int] = None,
    size_scale: Optional[str] = None,
    show_legend: Optional[bool] = None,
    inter_thresh: Optional[int] = None,
):
    """Six-panel whole-system background figure (double column).

    ``inter_thresh`` is the edge rule the free and bound panels count with. It
    defaults to the threshold ``result`` was built with, so the panels of one
    figure cannot disagree: counting with Stage A's cached rule instead showed a
    system with no oligomer in it and every chain bound.

    Panels: (a) number of oligomers of two or more monomers, (b) largest and
    (c) mean oligomer size, (d) inter-monomer and total contacts, (e) free and
    bound monomers, (f) fraction of monomers bound. Returns
    ``(fig, axes, df_system)``.

    Use ``calibration=PlotCalibration(max_oligomer_size=100,
    size_tick_step=10)`` when large aggregates appear, and
    ``time_per_frame=...`` for a time axis in physical units.
    """
    cal = resolve_plot_calibration(
        calibration,
        max_oligomer_size=max_oligomer_size,
        size_tick_step=size_tick_step,
        size_scale=size_scale,
    )
    thresh = inter_thresh if inter_thresh is not None else (result.inter_thresh or 1)
    # The clusters handed over were already filtered by the tracker, so
    # counting them as "two or more" claimed a population they do not hold: a
    # run tracked from trimers upwards showed no oligomers while every chain
    # was bound.
    kept = int(result.cluster_min_size or 2)
    df_system = build_system_summary_dataframe(cache, result.frames_clusters, cluster_min_size=kept,
                                               inter_thresh=thresh)
    inter_col = 'ninter_contacts' if 'ninter_contacts' in df_system.columns else 'inter_contacts'
    total_col = 'ntotal_contacts' if 'ntotal_contacts' in df_system.columns else 'total_contacts'

    observed_max = float(max(df_system['largest_cluster'].max(), df_system['mean_cluster_size'].max())) if len(df_system) else None
    x, xlabel = time_axis(df_system['frame'].to_numpy(), cal)
    line = series_style(len(x), cal)
    step = dict(line, drawstyle='steps-post')

    fig, axes = new_figure(2, 3, width='double', height=4.2, figsize=figsize, calibration=cal)
    show = legend_enabled(cal, show_legend)

    ax = axes[0, 0]
    ax.plot(x, df_system['n_clusters'], color=PALETTE['blue'], **step)
    ax.set_ylabel(f'Oligomers (≥ {kept} monomers)')
    ax.set_ylim(bottom=0)
    integer_axis(ax, 'y')

    ax = axes[0, 1]
    ax.plot(x, df_system['largest_cluster'], color=PALETTE['blue'], **step)
    calibrate_size_axis(ax, cal, observed_max=observed_max, ylabel='Largest oligomer (monomers)')

    ax = axes[0, 2]
    ax.plot(x, df_system['mean_cluster_size'], color=PALETTE['blue'], **step)
    calibrate_size_axis(ax, cal, observed_max=observed_max, ylabel='Mean oligomer size (monomers)')

    ax = axes[1, 0]
    ax.plot(x, df_system[total_col], color=PALETTE['grey'], label='All contacts', **line)
    ax.plot(x, df_system[inter_col], color=PALETTE['blue'], label='Inter-monomer', **line)
    calibrate_contact_axis(ax, cal, ylabel='Residue contacts')
    if cal.contact_ylim is None and cal.contact_scale == 'linear':
        ax.set_ylim(bottom=0)
    if show:
        ax.legend(loc='best')

    ax = axes[1, 1]
    ax.plot(x, df_system['n_bound_monomers'], color=PALETTE['blue'], label='Bound', **step)
    ax.plot(x, df_system['n_free_monomers'], color=PALETTE['vermillion'], label='Free', **step)
    ax.set_ylabel('Monomers')
    ax.set_ylim(bottom=0)
    integer_axis(ax, 'y')
    if show:
        ax.legend(loc='best')

    denom = (df_system['n_bound_monomers'] + df_system['n_free_monomers']).replace(0, np.nan)
    bound_fraction = df_system['n_bound_monomers'] / denom
    ax = axes[1, 2]
    ax.plot(x, bound_fraction, color=PALETTE['blue'], **step)
    ax.set_ylabel('Fraction of monomers bound')
    ax.set_ylim(-0.02, 1.02)

    for ax in axes.flat:
        ax.set_xlabel(xlabel)
        apply_frame_xlim(ax, cal)
    label_panels(axes)
    return fig, axes, df_system


def _segment_values(result: LineageTrackingResult, node_size_by: str, lin_by_id) -> list:
    raw_values = []
    for seg in result.segments:
        lineage = lin_by_id.get(seg.lineage_id or '')
        if node_size_by == 'duration':
            raw_values.append(seg.duration)
        elif node_size_by == 'max_size':
            raw_values.append(seg.max_size)
        elif node_size_by == 'mean_size':
            raw_values.append(seg.mean_size)
        elif node_size_by == 'contribution':
            raw_values.append(lineage.contribution_score if lineage else 0.0)
        else:
            raise ValueError("node_size_by must be duration, max_size, mean_size, or contribution")
    return raw_values


def _labelled_segments(values, show_labels, max_labels: int) -> set:
    """Indices of the segments that get a text label."""
    if show_labels is False or show_labels is None or len(values) == 0:
        return set()
    if show_labels == 'all':
        return set(range(len(values)))
    k = int(show_labels) if not isinstance(show_labels, bool) else int(max_labels)
    if k <= 0:
        return set()
    order = np.argsort(-np.asarray(values, dtype=float), kind='stable')
    return {int(i) for i in order[:k]}


def _fate_legend(ax, classes_present, events_present):
    """One legend, right of the axes: fate classes, then event types."""
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=CLASS_COLORS[c], lw=2.0, label=CLASS_NAMES[c])
        for c in CLASS_ORDER if c in classes_present
    ]
    events = [e for e in EVENT_NAMES if e in events_present]
    if events:
        handles.append(Line2D([], [], linestyle='none', label=''))
        handles.append(Line2D([], [], linestyle='none', label='Event'))
        handles += [
            Line2D([0], [0], color=EVENT_COLORS.get(e, PALETTE['grey']), lw=1.0, label=EVENT_NAMES[e])
            for e in events
        ]
    if handles:
        leg = ax.legend(handles=handles, title='Lineage fate', loc='upper left', bbox_to_anchor=(1.01, 1.0))
        for text in leg.get_texts():
            if text.get_text() == 'Event':
                text.set_fontweight('bold')
        leg.get_title().set_fontweight('bold')


@styled
def plot_lineage_graph(
    result: LineageTrackingResult,
    *,
    figsize=None,
    layout_seed: int = 13,
    show_labels=True,
    calibration: Optional[PlotCalibration | dict] = None,
    node_size_by: str = 'duration',
    show_legend: Optional[bool] = None,
    layout: str = 'time',
    max_labels: int = 10,
):
    """Segments and the split/merge events that link them, coloured by lineage fate.

    ``layout='time'`` (default) draws each segment as a horizontal line from
    its first to its last frame at its mean size (a small fixed vertical offset
    separates segments of equal size), and each event as a thin connector from
    the end of a parent to the start of a child, coloured by event type.
    ``layout='spring'`` draws the classic node-link graph (CoAna 3.10 and
    earlier), with node areas bounded by the calibration.

    ``node_size_by`` (``duration``, ``max_size``, ``mean_size`` or
    ``contribution``) sets line width or node area and decides which segments
    are labelled: ``show_labels=True`` labels the ``max_labels`` largest,
    an integer labels that many, ``'all'`` labels every segment and ``False``
    none. Returns ``(fig, ax)``.
    """
    cal = resolve_plot_calibration(calibration)
    lin_by_id = {lin.lineage_id: lin for lin in result.lineages}
    raw_values = _segment_values(result, node_size_by, lin_by_id)
    if layout not in ('time', 'spring'):
        raise ValueError("layout must be 'time' or 'spring'")
    labelled = _labelled_segments(raw_values, show_labels, max_labels)
    seg_class = []
    for seg in result.segments:
        lineage = lin_by_id.get(seg.lineage_id or '')
        seg_class.append(lineage.class_label if lineage else 'uncertain')
    classes_present = set(seg_class)
    events_present = {ev.event_type for ev in result.events if ev.parent_segment_ids and ev.child_segment_ids}
    show = legend_enabled(cal, show_legend)

    if layout == 'time':
        fig, ax = new_figure(width='double', height=3.4, figsize=figsize, calibration=cal)
        rng = np.random.default_rng(layout_seed)
        jitter = rng.uniform(-0.18, 0.18, size=len(result.segments))
        ypos = {}
        step = _global_step(result)
        analysed = _analysed_frames(result)
        values = np.asarray(raw_values, dtype=float)
        if values.size and np.nanmax(values) > np.nanmin(values):
            widths = 0.6 + 1.8 * (values - np.nanmin(values)) / (np.nanmax(values) - np.nanmin(values))
        else:
            widths = np.full(len(result.segments), 1.0)
        # A segment whose score is missing is still drawn, at the default width.
        widths = np.where(np.isfinite(widths), widths, 1.0)
        for k, seg in enumerate(result.segments):
            # The jitter must not push a segment out of a calibrated axis:
            # with max_oligomer_size set to the largest size observed, the only
            # oligomer of a run was drawn above the top of the figure.
            placed = seg.mean_size + jitter[k]
            if cal.size_ylim is not None:
                low, high = float(cal.size_ylim[0]), float(cal.size_ylim[1])
            elif cal.max_oligomer_size is not None:
                low, high = 0.0, float(cal.max_oligomer_size)
            else:
                low = high = None
            # Only the jitter is taken back. An oligomer genuinely larger than
            # the axis asked for stays where its size puts it, outside the
            # figure: clamping it too drew a ten-chain assembly as a tetramer.
            if low is not None and low <= seg.mean_size <= high:
                placed = min(max(placed, low), high)
            ypos[seg.segment_id] = placed
        seg_by_id = {seg.segment_id: seg for seg in result.segments}
        for parent, child, ev in ancestry_edges(result):
            ps, cs = seg_by_id.get(parent), seg_by_id.get(child)
            if ps is None or cs is None or not ps.frames or not cs.frames:
                continue
            # from the right edge of the parent, not from its last frame
            xs, _ = time_axis([_segment_end(ps, step, analysed), cs.start_frame], cal)
            colour = EVENT_COLORS.get(ev.event_type, PALETTE['grey']) if ev is not None else PALETTE['grey']
            ax.plot(xs, [ypos[parent], ypos[child]], color=colour,
                    linewidth=0.5, alpha=0.8, zorder=1, solid_capstyle='butt')
        order = sorted(range(len(result.segments)), key=lambda i: CLASS_ORDER.index(seg_class[i]) if seg_class[i] in CLASS_ORDER else 3, reverse=True)
        for k in order:
            seg = result.segments[k]
            if not seg.frames:
                continue
            xs, _ = time_axis([seg.start_frame, _segment_end(seg, step, analysed)], cal)
            # A segment seen in one frame, that frame the last of the run, has
            # no width to draw. A zero-length line renders nothing at all in
            # Agg, cap or no cap, so it is marked instead and the oligomer does
            # not vanish from the figure.
            flat = xs[0] == xs[1]
            ax.plot(xs, [ypos[seg.segment_id]] * 2, color=CLASS_COLORS.get(seg_class[k], PALETTE['grey']),
                    linewidth=float(widths[k]), solid_capstyle='butt', zorder=2,
                    marker='o' if flat else None,
                    markersize=max(float(widths[k]), 1.5) if flat else 0.0)
        texts = []
        for k in sorted(labelled):
            seg = result.segments[k]
            if not seg.frames:
                continue
            xs, _ = time_axis([seg.start_frame], cal)
            texts.append(ax.annotate(seg.segment_id, (xs[0], ypos[seg.segment_id]), xytext=(0, 2),
                                     textcoords='offset points', fontsize=6, color=PALETTE['dark_grey'],
                                     ha='left', va='bottom', zorder=3))
        _, xlabel = time_axis([0], cal)
        ax.set_xlabel(xlabel)
        observed_max = max((seg.max_size for seg in result.segments), default=None)
        # room for the jitter, so a dimer-only run does not clip its own bars
        calibrate_size_axis(ax, cal, observed_max=(observed_max + 0.25) if observed_max is not None else None,
                            ylabel='Mean segment size (monomers)')
        if show:
            _fate_legend(ax, classes_present, events_present)
        declutter_texts(ax, texts)
        return fig, ax

    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError('plot_lineage_graph requires networkx') from exc
    scaled_sizes = scale_node_sizes(raw_values, cal)
    G = nx.DiGraph()
    for k, (seg, node_area) in enumerate(zip(result.segments, scaled_sizes)):
        G.add_node(seg.segment_id, size=float(node_area), color=CLASS_COLORS.get(seg_class[k], PALETTE['grey']))
    for parent, child, ev in ancestry_edges(result):
        G.add_edge(parent, child, event_type=(ev.event_type if ev is not None else "unknown"))
    n = max(G.number_of_nodes(), 1)
    pos = nx.spring_layout(G, seed=layout_seed, k=1.6 / np.sqrt(n), iterations=200)
    fig, ax = new_figure(width='double', height=5.0, figsize=figsize, calibration=cal)
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowstyle='-|>', arrowsize=5, width=0.5,
                           edge_color=[EVENT_COLORS.get(G.edges[e].get('event_type', 'rearrangement'), PALETTE['grey']) for e in G.edges],
                           node_size=[G.nodes[v]['size'] for v in G.nodes])
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[G.nodes[v]['size'] for v in G.nodes],
                           node_color=[G.nodes[v]['color'] for v in G.nodes], linewidths=0.3, edgecolors='white')
    if labelled:
        ids = [result.segments[k].segment_id for k in sorted(labelled)]
        label_artists = nx.draw_networkx_labels(G, pos, ax=ax, labels={v: v for v in ids}, font_size=6,
                                                font_color=PALETTE['black'], verticalalignment='bottom')
    else:
        label_artists = {}
    if show:
        _fate_legend(ax, classes_present, events_present)
    ax.axis('off')
    declutter_texts(ax, list(label_artists.values()))
    return fig, ax


@styled
def plot_lineage_fate(
    result: LineageTrackingResult,
    *,
    figsize=None,
    annotate: bool = False,
    calibration: Optional[PlotCalibration | dict] = None,
    max_oligomer_size: Optional[int] = None,
    size_tick_step: Optional[int] = None,
    size_scale: Optional[str] = None,
    show_legend: Optional[bool] = None,
):
    """Fate plot: oligomer size of every segment against time, coloured by lineage fate.

    Each segment is a step line of its size per frame. The legend gives the
    number of lineages in each fate class. Returns ``(fig, ax)``.
    """
    cal = resolve_plot_calibration(
        calibration,
        max_oligomer_size=max_oligomer_size,
        size_tick_step=size_tick_step,
        size_scale=size_scale,
    )
    seg_by_id = {seg.segment_id: seg for seg in result.segments}
    observed_max = max((seg.max_size for seg in result.segments), default=None)

    fig, ax = new_figure(width='onehalf', height=3.0, figsize=figsize, calibration=cal)
    counts = {c: 0 for c in CLASS_ORDER}
    for lin in result.lineages:
        counts[lin.class_label] = counts.get(lin.class_label, 0) + 1
    # Markers only when the whole time axis is short; on long runs they merge
    # into blobs. Single-frame segments always get a dot, or they vanish.
    n_axis = len(result.frames_clusters) if result.frames_clusters is not None else 0
    axis_style = series_style(n_axis, cal)
    fate_step = _global_step(result)
    fate_analysed = _analysed_frames(result)
    annotations = []
    # Draw the most common class first so that rare classes stay visible on top.
    lineages = sorted(result.lineages, key=lambda lin: -counts.get(lin.class_label, 0))
    for z, lin in enumerate(lineages):
        color = CLASS_COLORS.get(lin.class_label, PALETTE['grey'])
        for sid in lin.segment_ids:
            seg = seg_by_id[sid]
            if not seg.frames:
                continue
            xs, _ = time_axis(list(seg.frames) + [_segment_end(seg, fate_step, fate_analysed)], cal)
            ys = list(seg.sizes) + [seg.sizes[-1]]
            kw = dict(axis_style)
            if seg.duration == 1 and 'marker' not in kw:
                kw.update(marker='o', markersize=max(1.5, 0.6 * cal.marker_size), markevery=[0])
            elif kw.get('marker'):
                # The last point exists to close the final step; the oligomer was
                # no longer there, so it gets no marker.
                kw['markevery'] = slice(0, -1)
            ax.plot(xs, ys, color=color, drawstyle='steps-post', alpha=0.9, solid_capstyle='butt',
                    zorder=1 + 1.0 / (1 + counts.get(lin.class_label, 0)), **kw)
            if annotate:
                annotations.append(ax.annotate(sid, (xs[0], ys[0]), xytext=(0, 2), textcoords='offset points',
                                               fontsize=6, color=color))
    _, xlabel = time_axis([0], cal)
    ax.set_xlabel(xlabel)
    calibrate_size_axis(ax, cal, observed_max=observed_max, ylabel='Oligomer size (monomers)')
    apply_frame_xlim(ax, cal)
    if annotations:
        declutter_texts(ax, annotations)
    if legend_enabled(cal, show_legend):
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color=CLASS_COLORS[c], lw=1.5,
                   label=f"{CLASS_NAMES[c]} ({counts[c]} lineage{'s' if counts[c] != 1 else ''})")
            for c in CLASS_ORDER if counts.get(c, 0) > 0
        ]
        if handles:
            ax.legend(handles=handles, title='Lineage fate', loc='upper left')
    return fig, ax


def _find_representative_segment_pathways(result: LineageTrackingResult):
    reps = representative_pathways_for_lineages(result)
    rep_by_label = {p.label: p for p in reps}
    return {lin.lineage_id: rep_by_label.get(lin.representative_segment_id or '') for lin in result.lineages}


def plot_on_off_pathway_dashboards(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    inter_thresh: int,
    temperature_K: float = 330.0,
    on_lineage_id: Optional[str] = None,
    off_lineage_id: Optional[str] = None,
    calibration: Optional[PlotCalibration | dict] = None,
    show_legend: Optional[bool] = None,
    show: bool = True,
):
    """Deep-dive dashboards for representative on- and off-pathway lineages.

    Draws :func:`oligomer_analysis.monitor.monitor_oligomer_label` for the
    representative segment of the highest-contribution on-pathway lineage and
    of the most persistent off-pathway lineage. Returns a dict with keys
    ``on_pathway`` and ``off_pathway`` (each present only when such a lineage
    exists).
    """
    on_candidates = [lin for lin in result.lineages if lin.class_label == 'on-pathway']
    off_candidates = [lin for lin in result.lineages if lin.class_label == 'off-pathway']
    if on_lineage_id is not None:
        on_candidates = [lin for lin in result.lineages if lin.lineage_id == on_lineage_id]
    if off_lineage_id is not None:
        off_candidates = [lin for lin in result.lineages if lin.lineage_id == off_lineage_id]

    on_lineage = max(on_candidates, key=lambda lin: (lin.contribution_score, lin.persistence_score), default=None)
    off_lineage = max(off_candidates, key=lambda lin: (lin.persistence_score, -lin.contribution_score), default=None)
    rep_by_lineage = _find_representative_segment_pathways(result)

    outputs = {}
    if on_lineage is not None and rep_by_lineage.get(on_lineage.lineage_id) is not None:
        pathway = rep_by_lineage[on_lineage.lineage_id]
        outputs['on_pathway'] = monitor_oligomer_label(
            cache=cache,
            finished=[pathway],
            label=pathway.label,
            inter_thresh=inter_thresh,
            temperature_K=temperature_K,
            transition_thr=1e-3,
            compactness_mode='rg',
            rg_use_mic=True,
            hide_member_curves=False,
            hide_oligomer_curve=True,
            calibration=calibration,
            show_legend=show_legend,
            show=show,
        )
    if off_lineage is not None and rep_by_lineage.get(off_lineage.lineage_id) is not None:
        pathway = rep_by_lineage[off_lineage.lineage_id]
        outputs['off_pathway'] = monitor_oligomer_label(
            cache=cache,
            finished=[pathway],
            label=pathway.label,
            inter_thresh=inter_thresh,
            temperature_K=temperature_K,
            transition_thr=1e-3,
            compactness_mode='rg',
            rg_use_mic=True,
            hide_member_curves=False,
            hide_oligomer_curve=True,
            calibration=calibration,
            show_legend=show_legend,
            show=show,
        )
    return outputs


__all__ = [
    'plot_whole_system_background',
    'plot_lineage_graph',
    'plot_lineage_fate',
    'plot_on_off_pathway_dashboards',
]
