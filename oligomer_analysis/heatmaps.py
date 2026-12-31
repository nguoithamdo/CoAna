# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
from __future__ import annotations

"""Memory-safe heatmap utilities for pathway/oligomer monitoring."""

from typing import Optional, Tuple

import math

import numpy as np
import pandas as pd


def plot_pathway_presence_heatmap_safe(
    df_pathways: pd.DataFrame,
    finished=None,
    *,
    min_duration: int = 10,
    label_column: str = "display_label",
    max_pathways: Optional[int] = 80,
    max_frames: Optional[int] = None,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 100,
    fontsize_y: float = 6,
    fontsize_x: float = 7,
    show: bool = True,
    calibration=None,
):
    """Plot a memory-safe pathway presence/size heatmap.

    This function is designed for large simulations where a naive heatmap can
    create enormous Matplotlib canvases and raise ``MemoryError``. It caps the
    figure size, optionally limits the number of pathways and optionally
    downsamples frames.

    Parameters
    ----------
    df_pathways
        Long-format pathway table, usually from
        :func:`oligomer_analysis.pathway_timeline_dataframe`. Required columns:
        ``label``, ``frame``, ``size``. If present, ``display_label`` can be used
        for short labels such as ``oli1``.
    finished
        Optional list of old-style pathway objects. If supplied, pathways are
        filtered by ``min_duration`` using the pathway duration.
    min_duration
        Minimum pathway duration if ``finished`` is supplied.
    label_column
        Column used for y-axis labels. Defaults to ``display_label`` and falls
        back to ``label`` if not present.
    max_pathways
        Keep only the longest/largest pathways. Set to ``None`` to include all,
        but this can be visually crowded.
    max_frames
        Optional maximum number of frame columns to show. If exceeded, frames
        are evenly downsampled (every k-th frame, so at most ``max_frames``).
    figsize, dpi
        Figure size in inches (default: double column, height growing with the
        number of pathways up to 9 in) and screen resolution.
    calibration
        Optional :class:`PlotCalibration`; ``time_per_frame`` gives a time axis.

    The columns form a regular frame grid from the first to the last frame,
    so the horizontal axis is proportional to time even when some frames hold
    no pathway; such frames, like frames where a pathway is absent, are white.

    Returns
    -------
    fig, ax, matrix, labels, frames
    """
    import matplotlib.pyplot as plt

    if df_pathways is None:
        print("No pathway data available.")
        return None, None, None, [], []
    df = df_pathways.copy()
    if df.empty:
        print("No pathway data available.")
        return None, None, None, [], []

    if label_column not in df.columns:
        label_column = "label"

    if finished is not None:
        long_labels = [p.label if hasattr(p, "label") else p["label"] for p in finished
                       if (p.duration if hasattr(p, "duration") else p["duration"]) >= int(min_duration)]
        df = df[df["label"].isin(long_labels)]

    if df.empty:
        print("No pathways met the lifetime filter.")
        return None, None, None, [], []

    # The display label may be the identity label itself, when the caller gave
    # only the three documented columns. Grouping by the same name twice made
    # reset_index refuse to insert it, so the documented minimum input crashed.
    group_cols = ["label"] if label_column == "label" else ["label", label_column]
    pathway_stats = (
        df.groupby(group_cols, dropna=False)
        .agg(duration=("frame", "nunique"), max_size=("size", "max"), mean_size=("size", "mean"))
        .reset_index()
        .sort_values(["duration", "max_size", "mean_size"], ascending=False)
    )

    if max_pathways is not None:
        pathway_stats = pathway_stats.head(int(max_pathways))

    keep_labels = set(pathway_stats["label"])
    df = df[df["label"].isin(keep_labels)]

    labels_to_plot = pathway_stats[label_column].astype(str).tolist()
    full_labels_order = pathway_stats["label"].tolist()
    observed = np.unique(df["frame"].to_numpy(dtype=np.int64))
    if not labels_to_plot or observed.size == 0:
        print("No pathways met the filter.")
        return None, None, None, [], []

    # The column grid has to be regular, so that the axis is proportional to
    # time, and it has to land on every observed frame, so that no observation
    # is dropped. The greatest common divisor of the gaps is the only step that
    # does both; the smallest gap does not when the frames are irregular.
    diffs = np.diff(observed)
    positive = [int(d) for d in diffs if d > 0]
    step0 = int(math.gcd(*positive)) if len(positive) > 1 else (positive[0] if positive else 1)
    if max_frames is not None and int(max_frames) < 1:
        raise ValueError(f"max_frames must be at least 1, got {max_frames}")
    # Count the columns before building them: a run whose frames span millions of
    # steps would otherwise allocate the dense grid and only then thin it.
    n_grid = (int(observed[-1]) - int(observed[0])) // step0 + 1
    stride = 1
    if max_frames is not None and n_grid > int(max_frames):
        stride = int(math.ceil(n_grid / int(max_frames)))
    grid = np.arange(int(observed[0]), int(observed[-1]) + 1, step0 * stride, dtype=np.int64)
    if stride > 1 and len(labels_to_plot):
        # Thinning must not empty a row. A pathway whose frames all fall
        # between two kept columns was drawn as a blank line, which reads as
        # "never present" rather than "not sampled here", so one frame of each
        # such pathway is added to the grid.
        kept = set(int(f) for f in grid)
        extra = []
        for label in labels_to_plot:
            frames_here = df.loc[df["label"] == label, "frame"].astype(np.int64)
            if len(frames_here) and not any(int(f) in kept for f in frames_here):
                extra.append(int(frames_here.iloc[0]))
        if extra:
            grid = np.array(sorted(kept | set(extra)), dtype=np.int64)
    heatmap_frames = [int(f) for f in grid]

    matrix = np.full((len(labels_to_plot), len(grid)), np.nan)
    row_of = {lab: i for i, lab in enumerate(full_labels_order)}
    col_of = {int(fr): j for j, fr in enumerate(grid)}
    rows = df["label"].map(row_of)
    cols = df["frame"].astype(np.int64).map(col_of)
    ok = rows.notna() & cols.notna()
    matrix[rows[ok].astype(int).to_numpy(), cols[ok].astype(int).to_numpy()] = df.loc[ok, "size"].to_numpy(dtype=float)

    from .plotting_common import coana_style, new_figure, resolve_plot_calibration, time_axis

    cal = resolve_plot_calibration(calibration)
    col_step = int(grid[1] - grid[0]) if len(grid) > 1 else step0
    x_edges, xlabel = time_axis([grid[0] - 0.5 * col_step, grid[-1] + 0.5 * col_step], cal)
    n_rows = len(labels_to_plot)
    with coana_style():
        height = float(np.clip(1.4 + 0.11 * n_rows, 2.4, 9.0))
        if figsize is not None:
            fig, ax = new_figure(figsize=figsize, dpi=dpi)
        else:
            fig, ax = new_figure(width=cal.figure_width or "double", height=height, dpi=dpi, calibration=cal)
        masked = np.ma.masked_invalid(matrix)
        im = ax.imshow(masked, aspect="auto", origin="lower", interpolation="nearest", resample=False,
                       extent=(x_edges[0], x_edges[1], -0.5, n_rows - 0.5), cmap="viridis")
        cb = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.9)
        cb.set_label("Oligomer size (monomers)")
        cb.outline.set_linewidth(0.5)
        every = max(1, int(np.ceil(n_rows / 60)))
        ticks = list(range(0, n_rows, every))
        ax.set_yticks(ticks)
        ax.set_yticklabels([labels_to_plot[i] for i in ticks], fontsize=fontsize_y)
        ax.tick_params(axis="x", labelsize=fontsize_x)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Pathway (longest at the bottom)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    if show:
        plt.show()
    return fig, ax, matrix, labels_to_plot, heatmap_frames


__all__ = ["plot_pathway_presence_heatmap_safe"]
