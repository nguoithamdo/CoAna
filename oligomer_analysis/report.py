# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Publication-grade HTML reporting for CoAnaPure / oligomer-analysis runs.

:func:`generate_html_report` turns a Stage A cache (plus the lineage analysis
derived from it) into a single self-contained HTML file: every figure is
embedded as base64 PNG, every style is inlined, so the report can be copied off
an HPC cluster, mailed, or archived as one file and will render identically
anywhere -- including printed to PDF from the browser.

The report covers the full analysis surface: run configuration and methods,
whole-system aggregation evolution, oligomer populations, contact maps,
split/merge-aware lineage and fate classification, reproducibility metadata,
and an appendix describing the engine's capabilities.

Figures are rendered headless (Agg canvas, no display needed -- SLURM/batch
safe) with a colorblind-validated palette.

Typical use::

    from oligomer_analysis import load_cache, generate_html_report
    generate_html_report("cache.npz", "report.html", title="Oligomer aggregation, 300 K")

or from the shell::

    coana report cache.npz -o report.html
"""

from __future__ import annotations

from ._display import printable

import base64
import html
import io
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import math

import numpy as np
import pandas as pd

from .cache_io import load_cache
from .graph_tools import clusters_from_cmap
from .models import ContactCache, LineageTrackingResult, TargetStateConfig
from .system_analysis import (
    build_system_summary_dataframe,
    oligomer_sizes_by_frame_dataframe,
    oligomer_summary_by_frame_dataframe,
)

__all__ = ["generate_html_report"]


# --------------------------------------------------------------------------- #
# Palette (colorblind-validated reference palette; light mode)
# --------------------------------------------------------------------------- #

from .plotting_common import PALETTE as _P

_C = {
    # The figures' colour-blind-safe palette, so a series in the report is the
    # same colour as the same series in a figure of the paper.
    "blue": _P["blue"],
    "orange": _P["vermillion"],
    "aqua": _P["bluish_green"],
    "yellow": _P["yellow"],
    "magenta": _P["reddish_purple"],
    "green": _P["bluish_green"],
    "violet": _P["reddish_purple"],
    "red": _P["vermillion"],
    "ink": _P["black"],
    "ink2": _P["dark_grey"],
    "muted": _P["grey"],
    # page furniture, not data
    "grid": "#e1e0d9",
    "baseline": "#c3c2b7",
    "surface": "#fcfcfb",
    "page": "#f9f9f7",
}

# One ramp for the whole package, ending on the figures' blue. It starts at a
# pale blue rather than at white, so the first step above zero is visible; a
# cell nobody measured is masked instead and drawn in grey.
_SEQ_BLUES = [
    "#eef4fb", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2b7ad2", _P["blue"], "#1c5cab", "#184f95",
    "#104281", "#0d366b",
]


def _blues_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("coana_blues", _SEQ_BLUES)


# --------------------------------------------------------------------------- #
# Figure helpers (pure-Figure Agg rendering; no pyplot state, headless-safe)
# --------------------------------------------------------------------------- #

def _new_fig(width: float = 9.2, height: float = 3.4):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), facecolor=_C["surface"], constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def _style_ax(ax, *, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(_C["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_C["baseline"])
        ax.spines[side].set_linewidth(1.0)
    ax.grid(True, color=_C["grid"], linewidth=0.8, alpha=1.0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_C["muted"], labelsize=9, length=3)
    if xlabel:
        ax.set_xlabel(xlabel, color=_C["ink2"], fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=_C["ink2"], fontsize=10)


def _legend(ax) -> None:
    leg = ax.legend(frameon=False, fontsize=9, loc="best")
    for text in leg.get_texts():
        text.set_color(_C["ink2"])


def _fig_b64(fig, dpi: int = 115) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _img(b64: str, caption: str, alt: str) -> str:
    return (
        f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


# --------------------------------------------------------------------------- #
# Individual figures
# --------------------------------------------------------------------------- #

def _time(frames, calibration=None):
    """``(x, label)`` for a report time axis; frames unless a time step is set."""
    from .plotting_common import time_axis

    return time_axis(frames, calibration)


#: How each contact mode decides that two residues touch, for the report's prose.
_CONTACT_RULES = {
    "residue_cog": "centres of geometry of the residue/bead groups",
    "min_atom": "closest atoms of the residue/bead groups",
}


def _cal_of(calibration):
    from .plotting_common import resolve_plot_calibration

    return resolve_plot_calibration(calibration)


def _boxed_frames(boxes) -> Optional[Tuple[int, int]]:
    """How many frames carry a usable box, and how many there are.

    A box counts only when all three lengths are positive, the rule Stage A
    itself applies (:func:`precompute.valid_box`). Asking whether *any* number
    in the array was positive, as this did, called a degenerate box such as
    ``[80, 0, 0, 90, 90, 90]`` a box, and a cache where only the first frame
    carried one was described as periodic throughout.
    """
    if boxes is None:
        return None
    box_array = np.asarray(boxes, dtype=float)
    # Six components, as precompute.valid_box requires of the box Stage A uses
    # and as _valid_fallback requires of a supplied one. Accepting three here
    # while refusing three there answered the same question two ways.
    if box_array.ndim != 2 or box_array.shape[0] == 0 or box_array.shape[1] != 6:
        return None
    good = int(np.count_nonzero(np.all(box_array[:, :3] > 0.0, axis=1)))
    return good, int(box_array.shape[0])


def _valid_fallback(meta: dict) -> bool:
    """Whether the metadata holds a box Stage A could have used."""
    fallback = meta.get("fallback_box")
    if fallback is None:
        return False
    try:
        values = [float(v) for v in tuple(fallback)]
    except (TypeError, ValueError):
        return False
    # precompute.valid_box asks for six numbers, so three of them is not a box
    # Stage A would have used.
    return len(values) == 6 and all(v > 0.0 for v in values[:3])


def periodic_frames(meta_boxes) -> Optional[Tuple[int, int]]:
    """How many of the stored boxes are usable, and how many there are.

    Public so that `coana info` counts them the way the report does.
    """
    return _boxed_frames(meta_boxes)


def periodic_state(meta: dict, boxes=None) -> str:
    """``all``, ``some``, ``fallback``, ``none`` or ``unknown``.

    Public so that `coana info` answers the question the way the report does.
    """
    return _periodic_summary(meta, boxes)


def _periodic_summary(meta: dict, boxes=None) -> str:
    """``all``, ``some``, ``fallback``, ``none`` or ``unknown``.

    ``fallback_box`` is a box the user supplied for frames that carry none, and
    the engine computes periodic distances with it: calling such a cache
    non-periodic, as an earlier version did, was exactly backwards.
    """
    counted = _boxed_frames(boxes)
    if counted is None:
        return "fallback" if _valid_fallback(meta) else "unknown"
    good, total = counted
    if good == total:
        return "all"
    if good:
        return "some"
    return "fallback" if _valid_fallback(meta) else "none"


def _periodic_phrase(meta: dict, boxes=None) -> str:
    """How the Methods section describes the periodic treatment."""
    state = _periodic_summary(meta, boxes)
    if state == "all":
        return "with periodic-boundary-safe unwrapping"
    if state == "fallback":
        return ("with periodic-boundary-safe unwrapping, using the fallback box recorded in the "
                "cache, because these frames carry none of their own")
    if state == "some":
        good, total = _boxed_frames(boxes)
        return (f"with periodic-boundary-safe unwrapping in the {good:,} of {total:,} frames that "
                "carry a box, and without periodic images in the rest")
    if state == "unknown":
        # The cache holds no boxes at all, which is not the same as holding
        # unusable ones: nothing in it says whether periodic images were used.
        # Claiming the unwrapping here, while `coana info` printed "no box
        # stored", had the same cache described both ways.
        return ("with a periodic treatment this cache does not record, because it stores no "
                "per-frame boxes")
    return ("without periodic images, because these frames carry no box: a contact across a box "
            "face is missed, and wrapped coordinates can produce contacts that are not there")


def _periodic_config_row(meta: dict, boxes=None) -> str:
    """How the run-configuration table says the same thing."""
    state = _periodic_summary(meta, boxes)
    if state == "all":
        return "yes (box stored per frame)"
    if state == "fallback":
        return "yes (no box in the frames; the fallback box recorded in the cache was used)"
    if state == "some":
        good, total = _boxed_frames(boxes)
        return f"in {good:,} of {total:,} frames (the rest carry no box)"
    if state == "unknown":
        return "not recorded"
    return "none (matches the original MDAnalysis pipeline for this input)"


def _contact_methods_text(meta: dict, boxes=None) -> str:
    """The contact rule this cache was built with, in words.

    The report used to describe residue centres whatever the cache said, so a
    closest-atom cache carried a methods section that was simply false.
    """
    mode = str(meta.get("contact_mode", "residue_cog"))
    cutoff = meta.get("cutoff_contact")
    periodic = _periodic_phrase(meta, boxes)
    if mode == "min_atom":
        return (f"For every frame, the distance between the closest atoms of each pair of "
                f"residue/bead groups is computed {periodic}; two "
                f"residues are in contact when that distance is within "
                f"<strong>{cutoff} &#8491;</strong>.")
    if mode == "residue_cog":
        return (f"For every frame, the centre of geometry (COG) of each residue/bead group is "
                f"computed {periodic}; two residues are in contact "
                f"when their COGs lie within <strong>{cutoff} &#8491;</strong>.")
    return (f"Two residues are in contact within <strong>{cutoff} &#8491;</strong> under the "
            f"contact rule <code>{html.escape(mode)}</code> recorded in the cache.")


def _engine_methods_text(engine: str) -> str:
    """What computed Stage A, named from the cache rather than assumed."""
    if str(engine).startswith("coanapure"):
        return (f"Stage A was computed by <strong>CoAnaPure</strong> ({html.escape(str(engine))}), "
                "a pure NumPy/SciPy engine with no MDAnalysis dependency, cross-validated against "
                "MDAnalysis 2.9 (exact agreement on contact maps, inter-monomer contacts, free/bound "
                "counts and boxes; segment centres to ~1e-4 &#8491;). See the capabilities appendix "
                "for the full feature set.")
    if not str(engine):
        return ("This cache does not record which engine computed Stage A, so the capabilities "
                "appendix below describes this package's CoAnaPure engine, which may not be the "
                "one that produced it.")
    return (f"Stage A was computed by <strong>{html.escape(str(engine))}</strong>, "
            "which is not this package's CoAnaPure engine, so the capabilities appendix below "
            "describes CoAnaPure and not the engine that produced this cache.")


def _json_safe(value):
    """The same settings, in types ``json.dumps`` can write.

    The analysis had already succeeded when the report died on a species map or
    a NumPy integer in ``lineage_kwargs``, both of which ``build_lineages_from_cache``
    accepts: a whole run was lost at the last step for want of a converter.
    """
    import numpy as _np

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, _np.generic):
        return _json_safe(value.item())
    if isinstance(value, _np.ndarray):
        return _json_safe(value.tolist())
    describe = getattr(value, "describe", None)
    if callable(describe):
        try:
            return str(describe())
        except Exception:
            pass
    return repr(value)


def _shell_quote(value) -> str:
    """One shell word, quoted when it would otherwise be read as several.

    A path with a space in it, and a unit written as "ns (sim)", were emitted
    bare: the command then lost its directories and the parser refused the
    rest of the line as unrecognised arguments.
    """
    text = str(value)
    if text and not any(ch in text for ch in ' \t\r\n"\'()<>|&;$`*?[]#!~{}\\'):
        return text
    # Single quotes: inside them a POSIX shell expands nothing, so a title
    # holding $HOME, a backtick or a newline survives. Double quotes did not,
    # and escaping only the double quote left a backslash before it unpaired,
    # which made even shlex refuse the line.
    return "'" + text.replace("'", "'\"'\"'") + "'"


def _number(value) -> str:
    """A number that reads back as the number given, not a rounded copy."""
    out = repr(float(value))
    return out[:-2] if out.endswith(".0") else out


def _regenerate_command(cache_path, out_html, inter_thresh: int, tc, calibration, *,
                        include_lineage: bool = True, max_table_rows: Optional[int] = None,
                        title: Optional[str] = None, subtitle: Optional[str] = None,
                        author: Optional[str] = None, lineage_kwargs: Optional[dict] = None) -> str:
    """The command that reproduces this report, with every setting it used.

    Every option it prints exists in ``coana report``; leaving one out is what
    made the advertised command produce a different report, with the lineage
    section back, the table lengths reset and the title gone.
    """
    cal = _cal_of(calibration)
    cache_word = _shell_quote(cache_path if cache_path else "cache.npz")
    parts = ["coana report", cache_word,
             # --out=value, not -o value: an output name beginning with a dash
             # is read as the next option otherwise.
             f"--out={_shell_quote(out_html)}",
             f"--inter-thresh {int(inter_thresh)}",
             f"--min-size {int(tc.min_size)}",
             f"--min-duration {int(tc.min_duration)}",
             f"--min-contribution {_number(tc.min_contribution)}"]
    if not include_lineage:
        parts.append("--no-lineage")
    if max_table_rows is not None:
        parts.append(f"--max-table-rows {int(max_table_rows)}")
    if cal.max_oligomer_size is not None:
        parts.append(f"--max-size {int(cal.max_oligomer_size)}")
    if cal.time_per_frame is not None:
        parts.append(f"--time-per-frame {_number(cal.time_per_frame)}")
        parts.append(f"--time-unit={_shell_quote(cal.time_unit)}")
    for flag, value in (("--title", title), ("--subtitle", subtitle), ("--author", author)):
        if value:
            # --flag=value, not --flag value: a value beginning with a dash is
            # read as the next option otherwise, and argparse refuses the line.
            parts.append(f"{flag}={_shell_quote(value)}")
    if str(cache_path or "").startswith("-"):
        # A path beginning with a dash is only a path after the end of the
        # options, so it moves there.
        parts.remove(cache_word)
        parts.append("-- " + cache_word)
    command = " ".join(parts)
    # Settings that decide the fates and that no option of coana report can
    # set. Printing the command without them advertises a command that
    # reproduces different results, so each one is named instead.
    unreachable = []
    on_path = getattr(tc, "on_path_contribution_threshold", None)
    if on_path is not None and float(on_path) != float(tc.min_contribution):
        unreachable.append(f"on_path_contribution_threshold={_number(on_path)} (separate from "
                           f"--min-contribution {_number(tc.min_contribution)})")
    off_path = getattr(tc, "off_path_contribution_threshold", None)
    default_off = type(tc)().off_path_contribution_threshold if hasattr(tc, "__class__") else 0.30
    if off_path is not None and float(off_path) != float(default_off):
        unreachable.append(f"off_path_contribution_threshold={_number(off_path)}")
    if lineage_kwargs:
        # repr() outside the conversion: in an f-string `!r` applies to the
        # whole conditional, so a float came out quoted like a string.
        unreachable.append("lineage_kwargs=" + ", ".join(
            "{}={}".format(k, _number(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                           else repr(v))
            for k, v in sorted(lineage_kwargs.items())))
    if unreachable:
        command += (
            "\n# This report also used " + "; ".join(unreachable) + ". No command-line option of "
            "coana report sets these, so the command above reproduces it only through the Python "
            "API, with generate_html_report(target_config=TargetStateConfig(...))."
        )
    return command


def _free_bound_counts(cache: ContactCache, inter_thresh: int = 1):
    """Bound and free chains per frame at ``inter_thresh`` (see metrics)."""
    from .metrics import free_bound_counts

    return free_bound_counts(cache, inter_thresh)


def _fig_free_bound(cache: ContactCache, calibration=None, inter_thresh: int = 1) -> str:
    fig = _new_fig()
    ax = fig.add_subplot(111)
    x, xlabel = _time(cache.frames, calibration)
    n_bound, n_free = _free_bound_counts(cache, inter_thresh)
    ax.plot(x, n_bound, color=_C["blue"], linewidth=2, label="Bound monomers")
    ax.plot(x, n_free, color=_C["orange"], linewidth=2, label="Free monomers")
    ax.set_ylim(bottom=0)
    _style_ax(ax, xlabel=xlabel, ylabel="Monomers")
    _legend(ax)
    return _fig_b64(fig)


def _fig_bound_fraction(cache: ContactCache, calibration=None, inter_thresh: int = 1) -> str:
    fig = _new_fig(height=2.9)
    ax = fig.add_subplot(111)
    n_bound, n_free = _free_bound_counts(cache, inter_thresh)
    total = n_bound.astype(float) + n_free.astype(float)
    total[total == 0] = np.nan
    frac = n_bound / total
    x, xlabel = _time(cache.frames, calibration)
    ax.plot(x, frac, color=_C["blue"], linewidth=2)
    ax.fill_between(x, 0, frac, color=_C["blue"], alpha=0.10, linewidth=0)
    ax.set_ylim(0, 1.02)
    _style_ax(ax, xlabel=xlabel, ylabel="Fraction of monomers bound")
    return _fig_b64(fig)


def _fig_contacts(cache: ContactCache, calibration=None) -> str:
    from .plotting_common import resolve_plot_calibration

    cal = resolve_plot_calibration(calibration)
    fig = _new_fig()
    ax = fig.add_subplot(111)
    x, xlabel = _time(cache.frames, calibration)
    ax.plot(x, cache.ntotal, color=_C["blue"], linewidth=2, label="All contacts")
    ax.plot(x, cache.ninter, color=_C["orange"], linewidth=2, label="Inter-monomer contacts")
    # A reader who asked for a log contact axis asked for it everywhere, the
    # report included.
    ax.set_yscale(cal.contact_scale)
    if cal.contact_ylim is not None:
        ax.set_ylim(*cal.contact_ylim)
    elif cal.contact_scale == "linear":
        ax.set_ylim(bottom=0)
    _style_ax(ax, xlabel=xlabel, ylabel="Residue contacts")
    _legend(ax)
    return _fig_b64(fig)


def _fig_cluster_panels(df_system: pd.DataFrame, calibration=None, cluster_min_size: int = 2) -> str:
    fig = _new_fig(height=3.0)
    # The label follows the minimum the run actually tracked, as the figures of
    # the package do; claiming "two or more" over clusters filtered at three
    # named a population the panel does not count.
    panels = [
        ("n_clusters", f"Oligomers (\u2265 {int(cluster_min_size)} monomers)"),
        ("largest_cluster", "Largest oligomer (monomers)"),
        ("mean_cluster_size", "Mean oligomer size (monomers)"),
    ]
    # --max-size scales the lineage figures; the size panels of this report
    # ignored it, so the same report showed two different size axes.
    top = None
    if calibration is not None:
        ylim = getattr(calibration, "size_ylim", None)
        top = (float(ylim[1]) if ylim is not None
               else (float(getattr(calibration, "max_oligomer_size", None))
                     if getattr(calibration, "max_oligomer_size", None) else None))
    x, xlabel = _time(df_system["frame"].to_numpy(), calibration)
    for i, (col, label) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, i)
        ax.plot(x, df_system[col], color=_C["blue"], linewidth=1.8)
        if top is not None and col in ("largest_cluster", "mean_cluster_size"):
            ax.set_ylim(0, top)
        else:
            ax.set_ylim(bottom=0)
        _style_ax(ax, xlabel=xlabel, ylabel=label)
    return _fig_b64(fig)


def _fig_size_histogram(frames_clusters: List[List[frozenset]]) -> str:
    sizes = [len(c) for clusters in frames_clusters for c in clusters if len(c) >= 2]
    fig = _new_fig(height=3.0)
    ax = fig.add_subplot(111)
    if sizes:
        top = max(sizes)
        bins = np.arange(1.5, top + 1.5 + 1)
        ax.hist(sizes, bins=bins, color=_C["blue"], edgecolor=_C["surface"], linewidth=0.8)
        ax.set_yscale("log")
    _style_ax(ax, xlabel="Oligomer size (monomers)", ylabel="Oligomers seen (all frames)")
    return _fig_b64(fig)


#: Past this many columns a time heatmap is wider than any screen, and the
#: regular grid is abandoned for the analysed frames themselves.
_MAX_GRID_COLUMNS = 4000


def _frame_grid(frames) -> np.ndarray:
    """A regular frame grid that holds every analysed frame.

    Analysed frames need not be evenly spaced (``--frames 0:40:5`` after a
    manual subset, two caches joined). Drawing one column per analysed frame
    would then put frame 3 of ``[0, 3, 5]`` halfway between its neighbours, so
    the picture would be of the index, not of time.
    """
    f = np.asarray(frames, dtype=np.int64).ravel()
    if f.size <= 1:
        return f
    f = np.unique(f)                      # frames out of order describe no grid
    if f.size <= 1:
        return f
    diffs = np.diff(f)
    positive = diffs[diffs > 0]
    step = int(math.gcd(*(int(d) for d in positive))) if positive.size > 1 else int(positive[0]) if positive.size else 1
    step = max(step, 1)
    span = int(f[-1]) - int(f[0])
    # One frame that does not fit the pattern (two caches joined, a hand-made
    # subset) can make the gcd 1 and the grid as long as the trajectory. The
    # grid is then coarsened until it fits, so a column still sits at the time
    # it describes: dropping to the analysed frames themselves would space three
    # frames 0, 1 and 100000 evenly and invent everything in between.
    while span // step + 1 > _MAX_GRID_COLUMNS:
        step *= 2
    # The last column is the one holding the last analysed frame: it begins at
    # or before that frame, so this stop includes it. Adding another step, as
    # an earlier version did to "make room", appended a column beyond the end of
    # the trajectory with nothing in it.
    return np.arange(int(f[0]), int(f[-1]) + 1, step, dtype=np.int64)


def _heatmap_caption(frames_clusters, frames) -> str:
    """What one column of the heatmap is, which depends on how wide it had to be.

    On an irregular cache the grid is coarsened until it fits, and a column then
    covers several analysed frames: calling the colour "the number of clusters
    in each frame" described an average as a count.
    """
    grid = _frame_grid(frames)
    step = _grid_step(grid)
    f = np.unique(np.asarray(frames, dtype=np.int64).ravel())
    # A strided cache has wide columns holding one analysed frame each, where the
    # mean and the count are the same number; only a column holding several
    # needs the longer wording.
    per_column = np.bincount(((f - int(grid[0])) // max(step, 1)).astype(np.int64)) if f.size else np.array([0])
    if int(per_column.max()) <= 1:
        return ("Oligomer size occupancy over time: colour gives the number of clusters of each "
                "size in each analysed frame.")
    return ("Oligomer size occupancy over time: each column covers "
            f"{step} trajectory frames, and the colour gives the mean number of clusters of that "
            "size per analysed frame within the column.")


def _final_frame_title(cache, calibration=None) -> str:
    """"Final frame (frame 46)", or "(23 ns)" when a time step was given."""
    from .plotting_common import resolve_plot_calibration

    cal = resolve_plot_calibration(calibration)
    last = int(cache.frames[-1])
    if cal.time_per_frame is None:
        return f"Final frame (frame {last})"
    if not np.isfinite(cal.time_per_frame) or float(cal.time_per_frame) <= 0:
        raise ValueError(f"time_per_frame must be a positive number, not {cal.time_per_frame!r}")
    # The unit comes from the calibration, not from parsing the axis label: a
    # unit of its own may hold brackets ("ns (sim)").
    return f"Final frame ({last * float(cal.time_per_frame):g} {cal.time_unit})"


def _grid_step(grid) -> int:
    """The width of one column of ``grid``, in frames."""
    g = np.asarray(grid, dtype=np.int64).ravel()
    return int(g[1] - g[0]) if g.size > 1 else 1


def _size_time_grid(frames_clusters, frames: np.ndarray, max_size: int):
    """The heatmap's bins, what was seen in each, and how much was analysed.

    Returns ``(grid, occ, analysed, n_obs)``. ``grid`` holds the **left edge**
    of each bin in frame numbers, and a bin covers ``[grid[i], grid[i] + step)``
    -- the same edges the drawing uses, because using a value as a left edge
    here and as a centre there put frame 31 of a 32-frame bin in the column
    before its own time. ``occ[size - 2, i]`` is the mean number of oligomers of
    that size **per analysed frame of the bin**, not the sum: on a coarsened
    grid a bin holding more frames would otherwise be darker merely for having
    been sampled more often. ``n_obs`` is how many analysed frames each bin
    holds, so the sum can still be recovered, and ``analysed`` is ``n_obs > 0``.
    """
    grid = _frame_grid(frames)
    step = _grid_step(grid)
    n_col = max(len(grid), 1)
    totals = np.zeros((max(max_size - 1, 1), n_col), dtype=float)
    n_obs = np.zeros(n_col, dtype=np.int64)
    seen = set()
    for t, clusters in enumerate(frames_clusters):
        if t >= len(frames):
            continue
        frame = int(frames[t])
        col = int((frame - int(grid[0])) // step) if step > 0 else 0
        # A frame analysed twice (a subset taken with a repeated index) is one
        # observation, not two.
        if col < 0 or col >= n_col or frame in seen:
            continue
        seen.add(frame)
        n_obs[col] += 1
        for c in clusters:
            if len(c) >= 2:
                totals[len(c) - 2, col] += 1
    analysed = n_obs > 0
    occ = np.zeros_like(totals)
    np.divide(totals, n_obs, out=occ, where=analysed)
    return grid, occ, analysed, n_obs


def _bin_extent(grid, calibration=None):
    """The x range of the heatmap: the left edge of the first bin to the right edge of the last."""
    g = np.asarray(grid, dtype=np.int64).ravel()
    if g.size == 0:
        return (0.0, 1.0)
    step = _grid_step(g)
    x, _ = _time(np.array([int(g[0]), int(g[-1]) + step], dtype=np.int64), calibration)
    x = np.asarray(x, dtype=float)
    return (float(x[0]), float(x[1]))


def _fig_size_time_heatmap(frames_clusters: List[List[frozenset]], frames: np.ndarray, calibration=None) -> str:
    if len(frames) == 0:
        fig = _new_fig(height=3.6)
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No frames in this cache", ha="center", va="center", transform=ax.transAxes)
        _style_ax(ax)
        return _fig_b64(fig)
    max_size = max(
        (len(c) for clusters in frames_clusters for c in clusters), default=1
    )
    max_size = max(max_size, 2)
    grid, occ, analysed, _n_obs = _size_time_grid(frames_clusters, frames, max_size)
    # A column nobody analysed is not a column with no oligomers in it: it is
    # masked, and drawn in the "nothing here" grey.
    data = np.ma.masked_where(np.broadcast_to(~analysed, occ.shape), occ)
    _edges = _bin_extent(grid, calibration)
    fig = _new_fig(height=3.6)
    ax = fig.add_subplot(111)
    ramp = _blues_cmap()
    ramp.set_bad(_C["baseline"])
    im = ax.imshow(
        data,
        aspect="auto",
        origin="lower",
        cmap=ramp,
        interpolation="nearest",
        extent=(float(_edges[0]), float(_edges[1]), 1.5, max_size + 0.5),
    )
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_label("Oligomers of this size per analysed frame", color=_C["ink2"], fontsize=9)
    cb.ax.tick_params(colors=_C["muted"], labelsize=8)
    cb.outline.set_edgecolor(_C["baseline"])
    _style_ax(ax, xlabel=_time(frames, calibration)[1], ylabel="Oligomer size (monomers)")
    ax.grid(False)
    return _fig_b64(fig)


def _fig_contact_maps(cache: ContactCache, calibration=None) -> str:
    fig = _new_fig(height=4.2)
    mean_map = cache.cmaps.mean(axis=0)
    last_map = cache.cmaps[-1]
    for i, (mat, label) in enumerate(
        [(mean_map, "Time-averaged contact map"), (last_map, _final_frame_title(cache, calibration))],
        start=1,
    ):
        ax = fig.add_subplot(1, 2, i)
        im = ax.imshow(mat, cmap=_blues_cmap(), interpolation="nearest", origin="lower")
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.set_label("Residue contacts", color=_C["ink2"], fontsize=9)
        cb.ax.tick_params(colors=_C["muted"], labelsize=8)
        cb.outline.set_edgecolor(_C["baseline"])
        ax.set_title(label, color=_C["ink2"], fontsize=10)
        _style_ax(ax, xlabel="Monomer index", ylabel="Monomer index")
        ax.grid(False)
    return _fig_b64(fig)


def _fig_lineage_classes(result: LineageTrackingResult) -> str:
    from collections import Counter

    counts = Counter(lin.class_label for lin in result.lineages)
    order = ["on-pathway", "off-pathway", "uncertain"]
    labels = [lab for lab in order if lab in counts] + [
        lab for lab in counts if lab not in order
    ]
    values = [counts[lab] for lab in labels]
    from .plotting_common import CLASS_COLORS

    colors = dict(CLASS_COLORS)
    fig = _new_fig(height=2.8, width=6.0)
    ax = fig.add_subplot(111)
    bars = ax.bar(
        range(len(labels)), values,
        color=[colors.get(lab, _C["aqua"]) for lab in labels],
        width=0.62, edgecolor=_C["surface"],
    )
    for rect, v in zip(bars, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2, rect.get_height(), f" {v}",
            ha="center", va="bottom", color=_C["ink2"], fontsize=10,
        )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([lab.replace("_", " ") for lab in labels], color=_C["ink2"])
    _style_ax(ax, xlabel="Lineage fate", ylabel="Lineages")
    return _fig_b64(fig)


def _lineage_package_figs(cache: ContactCache, result: LineageTrackingResult, calibration) -> List[Tuple[str, str]]:
    """Render the package's own lineage graph / fate figures, headless."""
    out: List[Tuple[str, str]] = []
    try:
        import matplotlib

        if not matplotlib.get_backend().lower().startswith("agg"):
            try:
                matplotlib.use("Agg", force=False)
            except Exception:
                pass
        import matplotlib.pyplot as plt

        from .lineage_plots import plot_lineage_fate, plot_lineage_graph

        try:
            fig, _ = plot_lineage_graph(result, calibration=calibration, node_size_by="max_size")
            out.append(
                (
                    _fig_b64(fig),
                    "Lineage graph: each horizontal line is one continuous oligomer episode, drawn at its mean size against time; the connectors are "
                    "split/merge events linking parents to children.",
                )
            )
            plt.close(fig)
        except Exception:
            pass
        try:
            fig, _ = plot_lineage_fate(result, calibration=calibration)
            out.append(
                (
                    _fig_b64(fig),
                    "Lineage fate: size trajectory of every lineage over time, colored by "
                    "its on/off-pathway classification (fate-based, not size-based).",
                )
            )
            plt.close(fig)
        except Exception:
            pass
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------- #
# HTML assembly
# --------------------------------------------------------------------------- #

_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  margin: 0; background: %(page)s; color: %(ink)s;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 15px; line-height: 1.55;
}
.wrap { max-width: 1080px; margin: 0 auto; padding: 32px 28px 64px; }
header.rpt {
  border-bottom: 2px solid %(ink)s; padding-bottom: 18px; margin-bottom: 26px;
}
header.rpt h1 { margin: 0 0 4px; font-size: 30px; letter-spacing: -0.01em; }
header.rpt .sub { color: %(ink2)s; font-size: 16px; }
.chips { margin-top: 10px; }
.chip {
  display: inline-block; border: 1px solid %(baseline)s; border-radius: 999px;
  padding: 2px 12px; margin: 2px 6px 2px 0; font-size: 12.5px; color: %(ink2)s;
  background: %(surface)s;
}
h2 {
  font-size: 21px; margin: 40px 0 6px; padding-top: 10px;
  border-top: 1px solid %(grid)s;
}
h2 .no { color: %(muted)s; font-weight: 600; margin-right: 8px; }
h3 { font-size: 16px; margin: 22px 0 4px; color: %(ink)s; }
p.lead { color: %(ink2)s; margin: 4px 0 14px; }
.tiles { display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0 6px; }
.tile {
  flex: 1 1 150px; min-width: 150px; background: %(surface)s;
  border: 1px solid rgba(11,11,11,0.10); border-radius: 10px; padding: 14px 16px;
}
.tile .v { font-size: 26px; font-weight: 650; letter-spacing: -0.01em; }
.tile .k { font-size: 12.5px; color: %(ink2)s; margin-top: 2px; }
figure {
  margin: 18px 0; background: %(surface)s; border: 1px solid rgba(11,11,11,0.10);
  border-radius: 10px; padding: 14px; overflow-x: auto;
}
figure img { max-width: 100%%; height: auto; display: block; margin: 0 auto; }
figcaption { color: %(ink2)s; font-size: 13px; margin-top: 10px; }
.tblwrap { overflow-x: auto; background: %(surface)s; border: 1px solid rgba(11,11,11,0.10); border-radius: 10px; padding: 6px 10px; margin: 14px 0; }
table.tbl { border-collapse: collapse; width: 100%%; font-size: 13.5px; }
table.tbl th {
  text-align: left; color: %(ink2)s; font-weight: 600; border-bottom: 1.5px solid %(baseline)s;
  padding: 7px 10px; white-space: nowrap;
}
table.tbl td { padding: 6px 10px; border-bottom: 1px solid %(grid)s; font-variant-numeric: tabular-nums; }
table.tbl tr:last-child td { border-bottom: none; }
table.tbl td.num, table.tbl th.num { text-align: right; }
.note { color: %(muted)s; font-size: 12.5px; margin: 6px 0 0; }
pre.code {
  background: %(surface)s; border: 1px solid rgba(11,11,11,0.10); border-radius: 10px;
  padding: 14px 16px; overflow-x: auto; font-size: 12.8px; line-height: 1.5;
}
.toc { background: %(surface)s; border: 1px solid rgba(11,11,11,0.10); border-radius: 10px; padding: 12px 18px; margin: 18px 0; }
.toc a { color: %(blue)s; text-decoration: none; }
.toc a:hover { text-decoration: underline; }
.toc ol { margin: 6px 0; padding-left: 22px; columns: 2; }
footer.rpt {
  margin-top: 48px; padding-top: 14px; border-top: 1px solid %(grid)s;
  color: %(muted)s; font-size: 12.5px;
}
@media print {
  body { background: #ffffff; }
  .wrap { max-width: none; padding: 0; }
  h2 { break-before: page; border-top: none; }
  h2:first-of-type, h2.nopgbrk { break-before: auto; }
  figure, .tblwrap, .tile { break-inside: avoid; border-color: #ddd; }
}
""" % _C


def _fmt_num(v) -> str:
    if isinstance(v, float):
        return f"{v:,.3f}".rstrip("0").rstrip(".")
    return f"{v:,}"


def _tile(value: str, label: str) -> str:
    return f'<div class="tile"><div class="v">{value}</div><div class="k">{html.escape(label)}</div></div>'


def _df_to_html(df: pd.DataFrame, *, max_rows: int = 30, floatfmt: str = "%.3f") -> str:
    n = len(df)
    shown = df if n <= max_rows else df.head(max_rows)
    num_cols = {c for c in shown.columns if pd.api.types.is_numeric_dtype(shown[c])}

    head_cells = "".join(
        f'<th class="{"num" if c in num_cols else ""}">{html.escape(str(c))}</th>'
        for c in shown.columns
    )
    body_rows = []
    for _, row in shown.iterrows():
        cells = []
        for c in shown.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                txt = floatfmt % v
            else:
                txt = str(v)
            cls = ' class="num"' if c in num_cols else ""
            cells.append(f"<td{cls}>{html.escape(txt)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    note = (
        f'<p class="note">Showing first {max_rows} of {n:,} rows; the full table is '
        "available from the cache with the package's dataframe utilities.</p>"
        if n > max_rows
        else ""
    )
    return (
        '<div class="tblwrap"><table class="tbl">'
        f"<thead><tr>{head_cells}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>{note}"
    )


def _kv_table(rows: Sequence[Tuple[str, str]]) -> str:
    body = "".join(
        f"<tr><td style='color:{_C['ink2']};white-space:nowrap'>{html.escape(k)}</td>"
        f"<td>{html.escape(str(v))}</td></tr>"
        for k, v in rows
    )
    return f'<div class="tblwrap"><table class="tbl"><tbody>{body}</tbody></table></div>'


_CAPABILITIES: List[Tuple[str, str]] = [
    ("Trajectory formats",
     "PDB (single/multi-MODEL, streaming), GRO (single/multi-frame), TRR, and XTC via a "
     "native pure-Python 3dfcoord decompressor. No MDAnalysis required for any of them."),
    ("Constant-memory streaming",
     "Frames are parsed and consumed one at a time; peak memory stays at O(workers) frames "
     "regardless of trajectory size (multi-GB PDB files run in well under 1 GB RSS)."),
    ("Random frame access",
     "A byte-offset model index sidecar (built once with `coana index` or build_model_index) "
     "lets sparse frame subsets seek directly to the wanted models."),
    ("Parallel execution",
     "Threaded contact computation (NumPy/SciPy release the GIL), plus a process-parallel "
     "mode (parallel='process') that distributes parsing itself across CPU cores via the "
     "model index -- the scaling mode for HPC nodes."),
    ("Atom selection",
     "cfg.selection restricts the analysis to a subset of atoms before segmentation: "
     "'resname BB', 'not resname W ION', 'resid 1-128', 'chain A B', 'index 0-9999'."),
    ("Monomer segmentation",
     "Four segment modes: chain-id based ('mdanalysis'), equal atom blocks ('atom_blocks'), "
     "equal residue blocks ('residue_blocks'), and unequal per-monomer atom counts "
     "('atom_counts') for mixed systems."),
    ("Periodic boundary handling",
     "Orthorhombic and triclinic minimum-image PBC. The default reproduces the original "
     "MDAnalysis pipeline bit-for-bit (a leading CRYST1 in a multi-model PDB is dropped, "
     "with an explicit warning); broadcast_box=True applies the box to every frame for "
     "physically correct new analyses."),
    ("Checkpoint / resume",
     "checkpoint_every writes a crash-safe, configuration-fingerprinted checkpoint; "
     "resume=True lets a walltime-killed batch job continue where it stopped."),
    ("Progress reporting", "Rate and ETA lines suitable for interactive shells and SLURM logs."),
    ("Validation",
     "Cross-validated against MDAnalysis 2.9: contact maps, inter-monomer contact counts, "
     "free/bound monomer counts, boxes and frame numbering match exactly; segment centres "
     "agree to ~1e-4 A (CoAnaPure computes in float64). A benchmark module "
     "(python -m oligomer_analysis.coanapure.benchmark) re-runs the comparison on any "
     "trajectory where MDAnalysis is installed."),
    ("Command-line interface",
     "coana precompute / index / info / report / benchmark cover the full Stage A "
     "workflow without writing Python."),
    ("Cache & exports",
     "Compressed .npz cache identical to the original pipeline, per-frame CSV statistics, "
     "cache subsetting helpers, per-frame oligomer tables and Excel export."),
    ("Downstream analysis (Stage B)",
     "Split/merge-aware lineage tracking, fate-based on/off-pathway classification, "
     "commitment scoring, structural predictors, LLPS-style dense/dilute observables, "
     "contact hotspot enrichment, dashboards and this HTML report."),
]


def generate_html_report(
    cache: "ContactCache | str | Path",
    out_html: "str | Path | None" = None,
    *,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    author: Optional[str] = None,
    inter_thresh: int = 1,
    include_lineage: bool = True,
    target_config: Optional[TargetStateConfig] = None,
    lineage_kwargs: Optional[dict] = None,
    calibration=None,
    max_table_rows: int = 30,
    verbose: bool = True,
) -> str:
    """Render a self-contained HTML analysis report for a Stage A cache.

    Parameters
    ----------
    cache
        A loaded :class:`ContactCache` or a path to the ``.npz`` cache file.
    out_html
        Output path; defaults to ``<cache stem>_report.html`` next to the cache
        (or ``coanapure_report.html`` when a cache object is passed).
    inter_thresh
        Contact-count threshold defining a monomer-monomer edge (project rule:
        ``cmap[i, j] >= inter_thresh``).
    include_lineage
        Build the split/merge-aware lineage analysis and include the lineage /
        fate section.  Set False for a faster population-only report.
    target_config, lineage_kwargs
        Passed to :func:`~oligomer_analysis.lineage.build_lineages_from_cache`
        (defaults follow the documented V2 workflow).
    calibration
        Optional :class:`~oligomer_analysis.plotting_common.PlotCalibration`
        for the package-native lineage figures.

    Returns
    -------
    str
        The path of the written HTML file.
    """
    t_start = time.monotonic()

    cache_path: Optional[Path] = None
    if isinstance(cache, (str, Path)):
        cache_path = Path(cache)
        cache = load_cache(cache_path)
    if out_html is None:
        out_html = (
            cache_path.with_name(cache_path.stem + "_report.html")
            if cache_path is not None
            else Path("coanapure_report.html")
        )
    out_html = Path(out_html)

    meta = dict(cache.meta)
    n_frames = int(len(cache.frames))
    nseg = int(meta.get("nseg", cache.cmaps.shape[1]))
    periodic_row = _periodic_config_row(meta, getattr(cache, "boxes", None))

    if verbose:
        print(f"CoAnaPure report: {n_frames} frames, {nseg} monomers", flush=True)

    # ---- population analysis ------------------------------------------------
    # The whole report counts oligomers the way the lineages were built: with
    # lineage_kwargs={"cluster_min_size": 3} the tiles and panels went on
    # counting dimers the tracker had thrown away.
    report_min_size = int((lineage_kwargs or {}).get("cluster_min_size", 2) or 2)
    frames_clusters_full = [
        clusters_from_cmap(cache.cmaps[i], inter_thresh) for i in range(n_frames)
    ]
    df_system = build_system_summary_dataframe(cache, frames_clusters_full,
                                               cluster_min_size=report_min_size,
                                               inter_thresh=inter_thresh)
    df_olig = oligomer_sizes_by_frame_dataframe(cache, frames_clusters_full,
                                                min_size=report_min_size)
    df_olig_summary = (
        oligomer_summary_by_frame_dataframe(df_olig) if len(df_olig) else pd.DataFrame()
    )

    # Every component, singletons included, made a run of free monomers report
    # a largest oligomer of 1 while the rest of the report, which counts an
    # oligomer from two monomers upwards, found none.
    sizes_all = [len(c) for clusters in frames_clusters_full for c in clusters
                 if len(c) >= report_min_size]
    max_size_seen = max(sizes_all) if sizes_all else 0
    _rep_bound, _rep_free = _free_bound_counts(cache, inter_thresh)
    final_bound_frac = (
        float(_rep_bound[-1]) / max(1.0, float(_rep_bound[-1] + _rep_free[-1]))
    )

    # ---- lineage analysis ---------------------------------------------------
    lineage_result: Optional[LineageTrackingResult] = None
    lineage_error: Optional[str] = None
    df_lineage = pd.DataFrame()
    if include_lineage:
        if verbose:
            print("  building split/merge-aware lineages ...", flush=True)
        try:
            from .lineage import build_lineages_from_cache, lineage_summary_dataframe

            kwargs = dict(
                inter_thresh=inter_thresh,
                cluster_min_size=report_min_size,
                overlap_min=1,
                parent_frac_min=0.30,
                child_frac_min=0.30,
                union_cover_min=0.70,
                target_config=target_config or TargetStateConfig(),
            )
            kwargs.update(lineage_kwargs or {})
            lineage_result = build_lineages_from_cache(cache, **kwargs)
            df_lineage = lineage_summary_dataframe(lineage_result)
        except Exception as exc:  # keep the report usable even if Stage B fails
            lineage_error = f"{type(exc).__name__}: {exc}"
            lineage_result = None

    # ---- figures ------------------------------------------------------------
    if verbose:
        print("  rendering figures ...", flush=True)
    fig_free_bound = _fig_free_bound(cache, calibration, inter_thresh)
    fig_bound_frac = _fig_bound_fraction(cache, calibration, inter_thresh)
    fig_contacts = _fig_contacts(cache, calibration)
    fig_clusters = _fig_cluster_panels(df_system, calibration, cluster_min_size=report_min_size)
    fig_hist = _fig_size_histogram(frames_clusters_full)
    fig_heat = _fig_size_time_heatmap(frames_clusters_full, cache.frames, calibration)
    fig_cmaps = _fig_contact_maps(cache, calibration)
    fig_classes = _fig_lineage_classes(lineage_result) if lineage_result else None
    pkg_figs = (
        _lineage_package_figs(cache, lineage_result, calibration) if lineage_result else []
    )

    # ---- header / metadata --------------------------------------------------
    traj_file = str(meta.get("traj_file", "?"))
    traj_name = Path(traj_file).name if traj_file != "?" else "?"
    title = title or "Oligomer Aggregation Analysis"
    subtitle = subtitle or f"{traj_name} - {nseg} monomers, {n_frames} frames"
    today = time.strftime("%Y-%m-%d %H:%M")

    engine = str(meta.get("engine", "?"))
    selection = meta.get("selection")
    seg_mode = str(meta.get("segment_mode", "?"))

    config_rows: List[Tuple[str, str]] = [
        ("Trajectory", traj_file),
        ("Topology", str(meta.get("topology_file") or "from trajectory (first model)")),
        ("Format", str(meta.get("traj_format", "?"))),
        ("Frames analysed", f"{n_frames:,} (frame {meta.get('frames_min')} .. {meta.get('frames_max')})"),
        ("Contact cutoff", f"{meta.get('cutoff_contact')} Å ({_CONTACT_RULES.get(str(meta.get('contact_mode', 'residue_cog')), str(meta.get('contact_mode')))})"),
        ("Intra-chain exclusion", f"|Δresidue| < {meta.get('intra_exclude')} ignored within a monomer"),
        ("Segment mode", seg_mode),
    ]
    if meta.get("atoms_per_monomer"):
        config_rows.append(("Atoms per monomer", str(meta["atoms_per_monomer"])))
    if meta.get("residues_per_monomer"):
        config_rows.append(("Residues per monomer", str(meta["residues_per_monomer"])))
    if meta.get("monomer_atom_counts"):
        counts = meta["monomer_atom_counts"]
        config_rows.append(
            ("Monomer atom counts", f"{len(counts)} monomers, {min(counts)}..{max(counts)} atoms")
        )
    config_rows += [
        ("Monomers (segments)", f"{nseg:,}"),
        ("Topology size", f"{meta.get('topology_n_atoms', '?'):,} atoms / {meta.get('topology_n_residues', '?'):,} residues"
         if isinstance(meta.get("topology_n_atoms"), int) else str(meta.get("topology_n_atoms", "?"))),
    ]
    if selection:
        config_rows.append(
            ("Atom selection", f"{selection}  ({meta.get('selection_n_atoms', '?'):,} atoms kept)")
        )
    config_rows += [
        ("Periodic boundaries", periodic_row),
        ("Engine", f"{engine}, {meta.get('parallel', 'thread')} mode"),
        ("Edge rule (this report)", f"monomers i,j linked when cmap[i,j] ≥ {inter_thresh}"),
    ]

    # ---- tiles --------------------------------------------------------------
    tiles = [
        _tile(f"{n_frames:,}", "Frames"),
        _tile(f"{nseg:,}", "Monomers"),
        _tile(f"{max_size_seen}", "Largest oligomer"),
        _tile(f"{final_bound_frac * 100:.0f}%", "Final bound fraction"),
    ]
    if lineage_result is not None:
        n_on = sum(1 for l in lineage_result.lineages if l.class_label == "on-pathway")
        tiles += [
            _tile(f"{len(lineage_result.lineages)}", "Lineages tracked"),
            _tile(f"{n_on}", "On-pathway lineages"),
        ]

    # ---- section HTML -------------------------------------------------------
    sec: List[str] = []
    toc: List[Tuple[str, str]] = []

    def add_section(anchor: str, heading: str, body: str) -> None:
        toc.append((anchor, heading))
        sec.append(f'<h2 id="{anchor}"><span class="no">{len(toc)}.</span>{heading}</h2>{body}')

    add_section(
        "config", "Run configuration",
        '<p class="lead">Everything below was read from the cache metadata; the cache, '
        "not the trajectory, is the reproducible interface between the expensive Stage A "
        "computation and this report.</p>" + _kv_table(config_rows),
    )

    methods_html = f"""
<p class="lead">How the numbers in this report are defined.</p>
<p><strong>Contact definition.</strong> {_contact_methods_text(meta, getattr(cache, "boxes", None))}
Contacts between residues of the same monomer closer than {meta.get('intra_exclude')} positions
in sequence are excluded from the intra-monomer count. The monomer-level contact map
<code>cmap[i,j]</code> counts residue-residue contacts between monomers i and j.</p>
<p><strong>Oligomer definition.</strong> Monomers are nodes; an edge exists when
<code>cmap[i,j] &#8805; {inter_thresh}</code>. Connected components of this graph are the
clusters; size 1 is a free monomer, size &#8805; 2 is an oligomer.</p>
<p><strong>Lineage &amp; fate.</strong> Oligomer episodes are tracked through splits and merges;
a lineage is classified on/off-pathway by its <em>future fate</em> (whether its monomers
persistently commit to a target aggregate), never by size alone &mdash; temporary fragmentation
does not mean off-pathway.</p>
<p><strong>Engine.</strong> {_engine_methods_text(engine)}</p>
"""
    add_section("methods", "Methods", methods_html)

    evolution_html = (
        _img(fig_free_bound, "Free vs bound monomers per frame. A monomer is bound when it has at "
             f"least one inter-monomer contact partner (edge rule: cmap &#8805; {inter_thresh}).",
             "Free and bound monomer counts over time")
        + _img(fig_bound_frac, "Fraction of all monomers bound in an oligomer.",
               "Bound monomer fraction over time")
        + _img(fig_contacts, "System-wide residue-pair contact counts per frame.",
               "Contact counts over time")
        + _img(fig_clusters, "Oligomer count, largest oligomer, and mean oligomer size per frame "
               "(clusters of size ≥ 2).", "Cluster statistics over time")
    )
    add_section("evolution", "System evolution", evolution_html)

    pop_html = (
        _img(fig_hist, "Pooled size distribution of all oligomers over all frames (log count).",
             "Oligomer size histogram")
        + _img(fig_heat, _heatmap_caption(frames_clusters_full, cache.frames),
                "Size-time occupancy heatmap")
    )
    if len(df_olig_summary):
        pop_html += "<h3>Per-frame oligomer summary</h3>" + _df_to_html(
            df_olig_summary, max_rows=max_table_rows
        )
    add_section("populations", "Oligomer populations", pop_html)

    add_section(
        "cmaps", "Contact maps",
        _img(fig_cmaps, "Monomer-monomer contact maps: residue-contact counts averaged over all "
             "frames (left) and in the final frame (right).", "Contact maps"),
    )

    if lineage_result is not None:
        lin_html = (
            '<p class="lead">Split/merge-aware tracking: an oligomer episode ends at every split '
            "or merge, and episodes are joined into lineages whose fate determines the "
            "classification.</p>"
        )
        if fig_classes:
            lin_html += _img(fig_classes, "Lineage classification counts (fate-based).",
                             "Lineage class counts")
        ev_types: Dict[str, int] = {}
        for ev in lineage_result.events:
            ev_types[ev.event_type] = ev_types.get(ev.event_type, 0) + 1
        if ev_types:
            lin_html += _kv_table(
                [("Episodes (segments)", f"{len(lineage_result.segments):,}")]
                + [(f"Events: {k}", f"{v:,}") for k, v in sorted(ev_types.items())]
            )
        if len(df_lineage):
            lin_html += "<h3>Lineage summary</h3>" + _df_to_html(df_lineage, max_rows=max_table_rows)
        for b64, cap in pkg_figs:
            lin_html += _img(b64, cap, cap.split(":")[0])
        add_section("lineage", "Lineage &amp; fate analysis", lin_html)
    elif include_lineage and lineage_error:
        add_section(
            "lineage", "Lineage &amp; fate analysis",
            f'<p class="lead">Lineage analysis could not be completed for this cache: '
            f"<code>{html.escape(lineage_error)}</code></p>",
        )

    # Reproducibility
    repro_cfg = {
        k: meta.get(k)
        for k in (
            "topology_file", "traj_file", "traj_format", "frames_min", "frames_max",
            "n_frames", "cutoff_contact", "contact_mode", "intra_exclude", "segment_mode",
            "atoms_per_monomer", "residues_per_monomer", "n_monomers",
            "monomer_atom_counts", "selection", "fallback_box", "engine", "parallel",
        )
        if meta.get(k) is not None
    }
    # The Stage B choices belong here too: this report's fates and its figures
    # cannot be reproduced from the cache and the threshold alone.
    tc = target_config or TargetStateConfig()
    repro_cfg["stage_b"] = {
        "inter_thresh": int(inter_thresh),
        "target_min_size": int(tc.min_size),
        "target_min_duration": int(tc.min_duration),
        "max_oligomer_size": (None if _cal_of(calibration).max_oligomer_size is None
                              else int(_cal_of(calibration).max_oligomer_size)),
        "target_min_contribution": float(tc.min_contribution),
        # Both thresholds decide the fates, and the on-pathway one can be
        # overridden on its own through the legacy alias: two reports with
        # different conclusions otherwise recorded the same settings.
        "on_path_contribution_threshold": (None if tc.on_path_contribution_threshold is None
                                           else float(tc.on_path_contribution_threshold)),
        "off_path_contribution_threshold": float(tc.off_path_contribution_threshold),
        "include_lineage": bool(include_lineage),
        "max_table_rows": int(max_table_rows),
        "lineage_kwargs": _json_safe(lineage_kwargs or {}),
        "time_per_frame": (None if _cal_of(calibration).time_per_frame is None
                           else float(_cal_of(calibration).time_per_frame)),
        "time_unit": _cal_of(calibration).time_unit,
    }
    repro_html = (
        '<p class="lead">The cache file plus the metadata below fully determine every number in '
        "this report.</p>"
        f"<pre class='code'>{html.escape(json.dumps(repro_cfg, indent=2))}</pre>"
        "<p>Regenerate this report from the cache at any time:</p>"
        f"<pre class='code'>{html.escape(_regenerate_command(cache_path, out_html, inter_thresh, tc, calibration, include_lineage=include_lineage, max_table_rows=max_table_rows, title=title, subtitle=subtitle, author=author, lineage_kwargs=lineage_kwargs))}</pre>"
    )
    add_section("repro", "Reproducibility", repro_html)

    caps_html = '<p class="lead">What the CoAnaPure engine in this package provides.</p>'
    caps_html += '<div class="tblwrap"><table class="tbl"><tbody>'
    for name, desc in _CAPABILITIES:
        caps_html += (
            f"<tr><td style='color:{_C['ink2']};white-space:nowrap;vertical-align:top'>"
            f"<strong>{html.escape(name)}</strong></td><td>{html.escape(desc)}</td></tr>"
        )
    caps_html += "</tbody></table></div>"
    add_section("caps", "Appendix: CoAnaPure capabilities", caps_html)

    # ---- assemble -----------------------------------------------------------
    try:
        import scipy

        scipy_v = scipy.__version__
    except Exception:  # pragma: no cover
        scipy_v = "not installed"
    import matplotlib

    from . import __version__ as pkg_version

    toc_html = (
        '<nav class="toc"><strong>Contents</strong><ol>'
        + "".join(f'<li><a href="#{a}">{t}</a></li>' for a, t in toc)
        + "</ol></nav>"
    )

    chips = [
        f"Generated {today}",
        f"Engine {engine}",
        f"CoAna {pkg_version}",
    ]
    if author:
        chips.insert(0, f"Author: {author}")

    elapsed = time.monotonic() - t_start
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
<header class="rpt">
  <h1>{html.escape(title)}</h1>
  <div class="sub">{html.escape(subtitle)}</div>
  <div class="chips">{''.join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)}</div>
</header>
<div class="tiles">{''.join(tiles)}</div>
{toc_html}
{''.join(sec)}
<footer class="rpt">
Generated by CoAna (CoAnaPure engine) in {elapsed:.1f}&nbsp;s
on {html.escape(platform.node())} &middot; Python {sys.version.split()[0]},
NumPy {np.__version__}, SciPy {scipy_v}, pandas {pd.__version__},
Matplotlib {matplotlib.__version__}.
</footer>
</div>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    if verbose:
        size_kb = out_html.stat().st_size / 1024
        print(f"Report written: {printable(out_html)} ({size_kb:,.0f} KB, {elapsed:.1f} s)", flush=True)
    return str(out_html)
