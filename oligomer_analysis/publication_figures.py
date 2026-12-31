# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
from __future__ import annotations

"""Publication-oriented figure builders.

These functions compose the lower-level analysis tables into figures for a
manuscript: commitment predictors, LLPS coupling and contact-hotspot
enrichment. They use the CoAna house style
(:mod:`oligomer_analysis.plotting_common`): journal column widths, 7-8 pt text
and colour-blind-safe colours. Every one returns its figure and the table it
was drawn from, so the numbers can be re-plotted or exported.
"""

from typing import Optional, Sequence

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .commitment import build_commitment_feature_table
from .hotspots import rank_contact_hotspots
from .llps import (
    calibrate_dense_phase,
    dense_phase_fraction_timeseries,
    lineage_dense_phase_table,
)
from .predictors import build_feature_table
from .models import ContactCache, LineageTrackingResult
from .lineage_plots import (
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_ORDER,
    plot_whole_system_background,
    plot_lineage_graph,
    plot_lineage_fate,
)
from .plotting_common import (
    PALETTE,
    PlotCalibration,
    apply_frame_xlim,
    label_panels,
    new_figure,
    resolve_plot_calibration,
    series_style,
    styled,
    time_axis,
)

#: Readable axis labels for the predictor columns of ``build_feature_table``.
FEATURE_LABELS = {
    "duration": "Lifetime (frames)",
    "initial_size": "Size at formation (monomers)",
    "final_size": "Size at the end (monomers)",
    "max_size": "Largest size (monomers)",
    "mean_size": "Mean size (monomers)",
    "growth_rate": "Growth rate (monomers per frame)",
    "size_slope": "Size slope (monomers per frame)",
    "mean_contact_density": "Contact density (fraction of pairs)",
    "mean_degree": "Contact partners per monomer",
    "mean_weighted_contacts": "Residue contacts per monomer pair",
    "mean_rg": "Radius of gyration (Å)",
    "initial_weighted_contacts": "Residue contacts per pair at formation",
    "final_weighted_contacts": "Residue contacts per pair at the end",
    "initial_rg": "Radius of gyration at formation (Å)",
    "final_rg": "Radius of gyration at the end (Å)",
    "contact_persistence": "Contact persistence (fraction of frames kept)",
    "exchange_fraction": "Monomer exchange (fraction replaced)",
    "mean_smallworld_S": "Small-world index S",
    "mean_smallworld_C": "Clustering coefficient C",
    "mean_smallworld_L": "Path length L",
    "max_commitment": "Highest future commitment",
    "mean_commitment": "Mean future commitment",
}


def feature_label(column: str) -> str:
    """Readable axis label for a feature column (the column name if unknown)."""
    return FEATURE_LABELS.get(column, str(column).replace("_", " ").capitalize())


@styled
def figure_commitment_predictors(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    inter_thresh: int,
    predictors: Sequence[str] = ("mean_contact_density", "mean_weighted_contacts", "contact_persistence", "mean_rg"),
    figsize=None,
    calibration: Optional[PlotCalibration | dict] = None,
    annotate_correlation: bool = True,
):
    """Each predictor against the segment's highest future commitment.

    Commitment is the largest fraction of a segment's monomers that later
    belong to one target-size oligomer, so 1 means the whole segment ends up in
    a productive aggregate and 0 that none of it does. Points are drawn
    semi-transparent because many segments share the same commitment value.
    With ``annotate_correlation`` each panel shows Spearman's rank correlation
    with the number of segments it uses. Returns ``(fig, axes, table)``.
    """
    cal = resolve_plot_calibration(calibration)
    table = build_feature_table(cache, result, inter_thresh=inter_thresh, include_commitment=True)
    if len(predictors) == 0:
        raise ValueError("predictors is empty: name at least one feature column to plot")
    # A feature the table does not have gets no panel: an empty panel is a hole
    # in the figure, and a reader cannot tell it from a feature with no data.
    # The warning says which one went, so nothing disappears quietly.
    drawn = [p for p in predictors if p in table.columns]
    missing = [p for p in predictors if p not in table.columns]
    if missing:
        warnings.warn(
            "no panel for " + ", ".join(repr(p) for p in missing)
            + ": not a column of the feature table (it has "
            + ", ".join(repr(c) for c in table.columns if c not in ("segment_id", "lineage_id")) + ")",
            # 3, not 2: this function is wrapped by @styled, so 2 would name
            # the wrapper's line in plotting_common.py instead of the caller's.
            UserWarning, stacklevel=3,
        )
    if not drawn:
        if not len(table):
            # Nothing aggregated in this run: an empty feature table is an
            # ordinary control, not a mistake in the call, and it gets the
            # empty panel the other figures draw rather than an exception.
            fig, ax = new_figure(width="single", height=2.0, figsize=figsize, calibration=cal)
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No oligomer lasted long enough to measure",
                    ha="center", va="center", transform=ax.transAxes, fontsize=7)
            return fig, np.atleast_1d(ax), table
        raise ValueError(
            "none of the predictors is a column of the feature table: "
            + ", ".join(repr(p) for p in predictors)
        )
    n = len(drawn)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = new_figure(nrows, ncols, width="double" if ncols > 1 else "single",
                           height=2.3 * nrows, figsize=figsize, calibration=cal)
    axes = np.atleast_1d(axes).ravel()
    for ax, pred in zip(axes, drawn):
        x = pd.to_numeric(table[pred], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(table["max_commitment"], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=6, alpha=0.45, color=PALETTE["blue"], linewidths=0, rasterized=ok.sum() > 2000)
        ax.set_xlabel(feature_label(pred))
        ax.set_ylabel("Highest future commitment")
        ax.set_ylim(-0.03, 1.03)
        if annotate_correlation and ok.sum() >= 3:
            # A constant column has no rank correlation; say so rather than print "nan".
            rs = _spearman(x[ok], y[ok])
            shown = f"{rs:.2f}" if np.isfinite(rs) else "n/a"
            ax.text(0.98, 0.04, f"$r_s$ = {shown}, n = {int(ok.sum())}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
    for ax in axes[n:]:
        ax.set_axis_off()
    if n > 1:
        label_panels(axes[:n])
    return fig, axes, table


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (ties averaged); NaN when either side is constant."""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


@styled
def figure_llps_coupling(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    grid_shape=(24, 24, 24),
    dense_quantile: float = 0.85,
    dense_threshold: Optional[float] = None,
    smoothing_length: Optional[float] = None,
    figsize=None,
    calibration: Optional[PlotCalibration | dict] = None,
):
    """Dense-phase fraction over time, and dense-phase exposure by lineage fate.

    Both panels use ONE :class:`~oligomer_analysis.llps.DensePhaseCalibration`.
    They used to disagree: the left panel used a run-level threshold calibrated
    on chain densities while the right rebuilt a per-frame cell-based quantile,
    which labelled everything dense and made the fate boxplot three identical
    distributions of 1.0.

    Pass ``dense_threshold`` to fix the cut absolutely, which is what comparing
    runs requires. Panel (b) shows each segment as a point beside its box, and the count in
    each tick label is of segments, so a class with few of them cannot look
    like a distribution. Returns
    ``(fig, axes, dense_ts, lineage_dense)``.
    """
    cal = resolve_plot_calibration(calibration)
    calibration_dense = calibrate_dense_phase(
        cache, grid_shape=grid_shape, dense_quantile=dense_quantile,
        dense_threshold=dense_threshold, smoothing_length=smoothing_length,
    )
    dense_ts = dense_phase_fraction_timeseries(cache, calibration=calibration_dense)
    lineage_dense = lineage_dense_phase_table(cache, result, calibration=calibration_dense)
    class_map = {lin.lineage_id: lin.classification for lin in result.lineages}
    if lineage_dense.empty:
        # No lineage survived the filters, so there is nothing to classify. The
        # empty frame needs the columns too: a run in which nothing aggregated
        # is ordinary input, and selecting a column of an empty table that has
        # none raised KeyError before the empty panel could be drawn.
        lineage_dense = pd.DataFrame(columns=["lineage_id", "mean_dense_fraction_of_members",
                                              "classification"])
    else:
        lineage_dense["classification"] = lineage_dense["lineage_id"].map(class_map).fillna("uncertain")

    fig, axes = new_figure(1, 2, width="double", height=2.8, figsize=figsize, calibration=cal)
    x, xlabel = time_axis(dense_ts["frame"].to_numpy(), cal)
    axes[0].plot(x, dense_ts["dense_fraction"], color=PALETTE["blue"], **series_style(len(x), cal))
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Chains in dense cells (fraction)")
    axes[0].set_ylim(-0.02, 1.02)
    apply_frame_xlim(axes[0], cal)

    # Always all three classes, in a fixed order, so panels from different runs
    # can be compared; a class with no lineage shows an empty slot and n = 0.
    order = list(CLASS_ORDER)
    data = [lineage_dense.loc[lineage_dense["classification"] == cls, "mean_dense_fraction_of_members"].dropna().to_numpy()
            for cls in order]
    ax = axes[1]
    if any(len(d) for d in data):
        positions = np.arange(len(order)) + 1
        # matplotlib 3.9 renamed ``labels`` to ``tick_labels`` and 3.11 removed the old name.
        box_kw = dict(positions=positions, widths=0.5, showfliers=False,
                      medianprops=dict(color=PALETTE["black"], linewidth=1.0),
                      boxprops=dict(linewidth=0.6), whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6))
        tick_text = [f"{CLASS_NAMES[c]}\n(n = {len(d)})" for c, d in zip(order, data)]
        try:
            ax.boxplot(data, tick_labels=tick_text, **box_kw)
        except TypeError:
            ax.boxplot(data, labels=tick_text, **box_kw)
        rng = np.random.default_rng(0)
        for pos, cls, values in zip(positions, order, data):
            if len(values):
                jitter = rng.uniform(-0.12, 0.12, size=len(values))
                ax.scatter(pos + jitter, values, s=5, alpha=0.6, linewidths=0, color=CLASS_COLORS[cls], zorder=3)
        ax.set_ylim(-0.02, 1.02)
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No lineage dense-phase data", ha="center", va="center", transform=ax.transAxes, fontsize=7)
    ax.set_ylabel("Members in dense cells (fraction)")
    ax.set_xlabel("Lineage fate")
    label_panels(axes)
    return fig, axes, dense_ts, lineage_dense


@styled
def figure_contact_hotspots(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    inter_thresh: int,
    top_n: int = 20,
    figsize=None,
    calibration: Optional[PlotCalibration | dict] = None,
):
    """Monomer pairs whose contact is most enriched in on-pathway lineages.

    The bar is log2 of the ratio of the pair's contact frequency inside
    on-pathway lineages to its frequency inside off-pathway ones. One bar is
    twice the frequency only while both are well away from zero: the ratio
    carries a pseudocount of 0.001, so a pair absent from one class saturates
    near +-10 instead of running to infinity.

    A run with lineages of only one of the two classes has nothing to compare,
    and the figure then ranks the pairs by their frequency in the class that
    exists and says so on its axis. Returns ``(fig, ax, table)``.
    """
    cal = resolve_plot_calibration(calibration)
    top = rank_contact_hotspots(cache, result, inter_thresh=inter_thresh, top_n=top_n)
    n = len(top)
    fig, ax = new_figure(width="single", height=float(np.clip(0.9 + 0.13 * max(n, 1), 1.6, 8.0)),
                         figsize=figsize, calibration=cal)
    if top.empty:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No contact hotspots available", ha="center", va="center", transform=ax.transAxes, fontsize=7)
        return fig, ax, top
    labels = [f"{int(r.seg_i)}-{int(r.seg_j)}" for _, r in top.iterrows()][::-1]
    comparable = bool(top.attrs.get("comparable", True))
    if comparable:
        values = top["log2_enrichment_on_vs_off"].to_numpy(dtype=float)[::-1]
    else:
        # No two classes to compare, so there is no enrichment to draw; the
        # frequency of whatever class was measured is drawn instead, and the
        # axis says which one.
        column = top.attrs.get("ranked_column") or "on_frequency"
        values = top[column].to_numpy(dtype=float)[::-1]
    colors = [PALETTE["bluish_green"] if v >= 0 else PALETTE["vermillion"] for v in values]
    ax.barh(np.arange(len(labels)), values, color=colors, height=0.75)
    # Beyond ~45 rows the 6 pt labels touch; show every k-th instead of a black band.
    every = max(1, int(np.ceil(len(labels) / 45)))
    ax.set_yticks(np.arange(0, len(labels), every))
    ax.set_yticklabels(labels[::every], fontsize=6)
    ax.axvline(0.0, color=PALETTE["dark_grey"], linewidth=0.6)
    if comparable:
        ax.set_xlabel("On/off-pathway enrichment ($\\log_2$)")
    else:
        only = top.attrs.get("ranked_by")
        if only:
            missing = "off-pathway" if only == "on-pathway" else "on-pathway"
            ax.set_xlabel(f"Contact frequency in {only} lineages\n"
                          f"(no {missing} lineage to compare)")
        else:
            classes = ", ".join(top.attrs.get("fate_classes") or []) or "no"
            ax.set_xlabel(f"Contact frequency ({classes} lineages only;\nno enrichment to compute)")
    ax.set_ylabel("Monomer pair")
    ax.set_ylim(-0.6, len(labels) - 0.4)
    return fig, ax, top


def figure_system_overview(cache: ContactCache, result: LineageTrackingResult, **kwargs):
    """Whole-system background figure; see :func:`plot_whole_system_background`."""
    return plot_whole_system_background(cache, result, **kwargs)


def figure_lineage_overview(result: LineageTrackingResult, **kwargs):
    """Lineage graph and fate plot as a pair: ``((fig1, ax1), (fig2, ax2))``."""
    fig1, ax1 = plot_lineage_graph(result, **kwargs)
    fig2, ax2 = plot_lineage_fate(result, **kwargs)
    return (fig1, ax1), (fig2, ax2)


__all__ = [
    "FEATURE_LABELS",
    "feature_label",
    "figure_commitment_predictors",
    "figure_llps_coupling",
    "figure_contact_hotspots",
    "figure_system_overview",
    "figure_lineage_overview",
]
