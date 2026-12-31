# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""3.11.0: the house style of every figure CoAna draws.

The checks here are the ones a reader notices first and a unit test usually
misses: text that overlaps or falls off the page, fonts that differ between
figures, raw column names on an axis, frame indices where the user asked for
time, and markers that merge into a band on a long run. ``audit_figure`` draws
each figure and measures its text, so these tests fail on a layout fault, not
only on an exception.
"""
from __future__ import annotations

import inspect
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from oligomer_analysis import heatmaps, lineage_plots, monitor, publication_figures  # noqa: E402
from oligomer_analysis.graph_tools import build_cluster_transition_matrix  # noqa: E402
from oligomer_analysis.lineage import build_lineages_from_cache  # noqa: E402
from oligomer_analysis.models import TargetStateConfig  # noqa: E402
from oligomer_analysis.plotting_common import (  # noqa: E402
    CLASS_COLORS,
    EVENT_COLORS,
    FIGURE_WIDTHS,
    PlotCalibration,
    audit_figure,
    coana_style,
    declutter_texts,
    figure_size,
    integer_axis,
    new_figure,
    resolve_plot_calibration,
    save_figure,
    series_style,
    set_plot_style,
    style_rc,
    time_axis,
    time_label,
)
from oligomer_analysis.system_analysis import pathway_timeline_dataframe  # noqa: E402
from oligomer_analysis.tracking import analyze_from_cache  # noqa: E402
from synthetic import cache_from_cmaps  # noqa: E402

TARGET = TargetStateConfig(min_size=4, min_duration=2, min_contribution=0.5)
ALLOWED_WIDTHS = set(FIGURE_WIDTHS.values())


def _cmap(groups, nseg=14, w=3):
    c = np.zeros((nseg, nseg), dtype=np.int32)
    for g in groups:
        g = list(g)
        for i in g:
            for j in g:
                if i != j:
                    c[i, j] = w
    return c


def _growth_cmaps(n_frames=24):
    """Two dimers that merge, grow to six, split again and re-form."""
    out = []
    for t in range(n_frames):
        if t < 2:
            groups = []
        elif t < 6:
            groups = [(0, 1), (2, 3), (12, 13)]
        elif t < 12:
            groups = [(0, 1, 2, 3), (12, 13)]
        elif t < 16:
            groups = [(0, 1, 2, 3, 4, 5)]
        elif t < 19:
            groups = [(0, 1, 2), (3, 4, 5)]
        else:
            groups = [(0, 1, 2, 3, 4, 5, 6, 7)]
        out.append(_cmap(groups))
    return out


@pytest.fixture(scope="module")
def run():
    """A small designed run: cache, lineage result and legacy pathways."""
    cache = cache_from_cmaps(_growth_cmaps(), frames=[2 * t for t in range(24)])
    rng = np.random.default_rng(0)
    cache.seg_centers = rng.normal(scale=20.0, size=(len(cache.frames), cache.cmaps.shape[1], 3))
    cache.boxes = np.tile(np.array([200.0, 200.0, 200.0, 90.0, 90.0, 90.0]), (len(cache.frames), 1))
    result = build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2, target_config=TARGET)
    legacy = analyze_from_cache(cache, inter_thresh=1, size_thresh=2, continue_min_size=1, overlap_min=1,
                                shrink_tolerance=2, dur_store_min=1, do_plots=False)
    return cache, result, legacy["finished"]


@pytest.fixture()
def cal():
    return PlotCalibration(time_per_frame=0.5, time_unit="ns")


def _figures_of(obj):
    """Every matplotlib figure reachable from what a plot function returned."""
    found = []
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, plt.Figure):
            found.append(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return found


def _check(fig, *, widths=ALLOWED_WIDTHS):
    problems = audit_figure(fig)
    assert problems == [], "\n".join(problems)
    if widths is not None:
        assert round(float(fig.get_size_inches()[0]), 2) in widths, fig.get_size_inches()


def _data_axes(fig):
    return [ax for ax in fig.axes if ax.axison and (ax.lines or ax.collections or ax.patches or ax.images)]


# --------------------------------------------------------------------------- #
# the style itself
# --------------------------------------------------------------------------- #

def test_style_does_not_leak_into_the_users_settings():
    before = dict(plt.rcParams)
    with coana_style():
        assert plt.rcParams["font.size"] == 8.0
    assert plt.rcParams["font.size"] == before["font.size"]
    assert dict(plt.rcParams) == before


def test_style_can_be_switched_off():
    """set_plot_style(False) must leave the user's own settings alone."""
    set_plot_style(False)
    try:
        with matplotlib.rc_context({"font.size": 14.0}):
            with coana_style():
                assert plt.rcParams["font.size"] == 14.0
    finally:
        set_plot_style(True)
    with matplotlib.rc_context({"font.size": 14.0}):
        with coana_style():
            assert plt.rcParams["font.size"] == 8.0


def test_style_embeds_editable_fonts_in_vector_output():
    rc = style_rc()
    assert rc["pdf.fonttype"] == 42 and rc["ps.fonttype"] == 42 and rc["svg.fonttype"] == "none"


def test_figure_widths_are_journal_widths():
    assert figure_size("single")[0] == 3.25
    assert figure_size("double")[0] == 7.0
    assert figure_size("single", 2.0) == (3.25, 2.0)
    with pytest.raises(ValueError):
        figure_size("enormous")
    with pytest.raises(ValueError):
        figure_size(0)


def test_calibration_figure_width_overrides_the_default():
    fig, _ = new_figure(width="single", calibration=PlotCalibration(figure_width="double"))
    assert fig.get_size_inches()[0] == 7.0
    plt.close(fig)


def test_fate_and_event_colours_never_collide():
    assert not set(EVENT_COLORS.values()) & set(CLASS_COLORS.values())
    assert len(set(CLASS_COLORS.values())) == len(CLASS_COLORS)


def test_resolve_plot_calibration_leaves_the_callers_object_alone():
    mine = PlotCalibration(matrix_max_size=None, size_scale="linear")
    got = resolve_plot_calibration(mine, matrix_max_size=12, size_scale="log")
    assert mine.matrix_max_size is None and mine.size_scale == "linear"
    assert got.matrix_max_size == 12 and got.size_scale == "log"


def test_draw_transition_graph_does_not_change_the_calibration(run):
    _, result, _ = run
    T = build_cluster_transition_matrix(result.frames_clusters, min_size=2)
    mine = PlotCalibration()
    monitor.draw_transition_graph_from_prob(T.astype(float), min_size=2, max_size=5, calibration=mine, show=False)
    assert mine.matrix_max_size is None
    plt.close("all")


# --------------------------------------------------------------------------- #
# time axes and units
# --------------------------------------------------------------------------- #

def test_time_axis_is_frames_until_a_time_step_is_given():
    x, label = time_axis([0, 2, 4])
    assert label == "Frame" and list(x) == [0, 2, 4]
    x, label = time_axis([0, 2, 4], PlotCalibration(time_per_frame=0.5, time_unit="ns"))
    assert label == "Time (ns)" and list(x) == [0.0, 1.0, 2.0]
    assert time_label(PlotCalibration(time_per_frame=0.5), lag=True) == "Lag time (ns)"
    assert time_label(lag=True) == "Lag (frames)"


def test_a_bad_time_step_is_refused():
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            time_axis([0, 1], PlotCalibration(time_per_frame=bad))


def test_frame_limits_follow_the_time_axis():
    cal = PlotCalibration(time_per_frame=0.5, frame_xlim=(0, 10))
    fig, ax = new_figure(calibration=cal)
    ax.plot([0, 5], [0, 1])
    from oligomer_analysis.plotting_common import apply_frame_xlim

    apply_frame_xlim(ax, cal)
    assert ax.get_xlim() == (0.0, 5.0)
    plt.close(fig)


def test_markers_disappear_on_long_series():
    assert "marker" in series_style(50)
    assert "marker" not in series_style(5000)


def test_integer_axis_keeps_integers_on_constant_data():
    fig, ax = new_figure()
    ax.plot([0, 1, 2], [2, 2, 2])
    integer_axis(ax, "both")
    fig.canvas.draw()
    assert all(float(t).is_integer() for t in ax.get_yticks())
    plt.close(fig)
    with pytest.raises(ValueError):
        integer_axis(ax, "diagonal")


def test_declutter_separates_overlapping_labels():
    fig, ax = new_figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    texts = [ax.annotate(f"label{k}", (0.5, 0.5), xytext=(0, 0), textcoords="offset points") for k in range(4)]
    declutter_texts(ax, texts)
    fig.canvas.draw()
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            overlap_w = min(boxes[i].x1, boxes[j].x1) - max(boxes[i].x0, boxes[j].x0)
            overlap_h = min(boxes[i].y1, boxes[j].y1) - max(boxes[i].y0, boxes[j].y0)
            assert overlap_w <= 1.0 or overlap_h <= 1.0
    plt.close(fig)


def test_save_figure_writes_every_format(tmp_path):
    fig, ax = new_figure()
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("Time (ns)")
    paths = save_figure(fig, tmp_path / "f", formats=("pdf", "png"))
    assert [p.name for p in paths] == ["f.pdf", "f.png"]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert b"/FontFile" in (tmp_path / "f.pdf").read_bytes()  # the font travels with the file
    with pytest.raises(ValueError):
        save_figure(fig, tmp_path / "no_suffix")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# the audit itself must be able to fail
# --------------------------------------------------------------------------- #

def test_audit_reports_text_that_overlaps_or_leaves_the_page():
    fig, ax = new_figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.5, "aaaaaaaa", fontsize=8)
    ax.text(0.5, 0.5, "bbbbbbbb", fontsize=8)
    assert any("overlapping" in p for p in audit_figure(fig))
    plt.close(fig)

    fig, ax = new_figure()
    ax.text(-4.0, 0.5, "far outside", fontsize=8)
    assert any("past the figure edge" in p for p in audit_figure(fig))
    plt.close(fig)

    fig, ax = new_figure()
    ax.set_title("huge", fontsize=24)
    assert any("font" in p for p in audit_figure(fig))
    plt.close(fig)


def test_audit_ignores_tick_labels_outside_the_view():
    """Ticks beyond the axis limits are never drawn, so they cannot overlap."""
    fig, ax = new_figure()
    ax.plot([0, 1], [0, 1])
    ax.set_xticks(np.linspace(0, 40, 60))  # all but one lie outside the view
    ax.set_xlim(0, 1)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Oligomer size (monomers)")
    assert audit_figure(fig) == []
    plt.close(fig)


# --------------------------------------------------------------------------- #
# every figure CoAna draws
# --------------------------------------------------------------------------- #

def test_whole_system_background(run, cal):
    cache, result, _ = run
    fig, axes, df = lineage_plots.plot_whole_system_background(cache, result, calibration=cal)
    _check(fig)
    assert fig.get_size_inches()[0] == 7.0
    for ax in axes.flat:
        assert ax.get_xlabel() == "Time (ns)"
        assert ax.get_ylabel() and "_" not in ax.get_ylabel()
    assert len(df) == len(cache.frames)
    plt.close(fig)


@pytest.mark.parametrize("layout", ["time", "spring"])
def test_lineage_graph(run, cal, layout):
    _, result, _ = run
    fig, ax = lineage_plots.plot_lineage_graph(result, calibration=cal, layout=layout)
    _check(fig)
    plt.close(fig)


def test_lineage_graph_refuses_an_unknown_layout(run):
    _, result, _ = run
    with pytest.raises(ValueError):
        lineage_plots.plot_lineage_graph(result, layout="circular")


def test_lineage_graph_labels_only_the_largest_segments(run):
    _, result, _ = run
    fig, ax = lineage_plots.plot_lineage_graph(result, show_labels=2)
    assert len([t for t in ax.texts if t.get_text().startswith("seg")]) == 2
    plt.close(fig)
    fig, ax = lineage_plots.plot_lineage_graph(result, show_labels=False)
    assert [t for t in ax.texts if t.get_text().startswith("seg")] == []
    plt.close(fig)


def test_lineage_fate(run, cal):
    _, result, _ = run
    fig, ax = lineage_plots.plot_lineage_fate(result, calibration=cal)
    _check(fig)
    assert ax.get_xlabel() == "Time (ns)"
    assert "monomers" in ax.get_ylabel()
    plt.close(fig)


def test_lineage_fate_legend_counts_the_lineages(run):
    _, result, _ = run
    fig, ax = lineage_plots.plot_lineage_fate(result)
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts and all("lineage" in t for t in texts)
    counted = sum(int(t.split("(")[1].split()[0]) for t in texts)
    assert counted == len(result.lineages)
    plt.close(fig)


def test_on_off_dashboards(run, cal):
    cache, result, _ = run
    out = lineage_plots.plot_on_off_pathway_dashboards(cache, result, inter_thresh=1, calibration=cal,
                                                       show=False)
    figures = _figures_of(out)
    assert figures
    for fig in figures:
        _check(fig)
    plt.close("all")


def test_size_transition_matrix(run, cal):
    _, result, _ = run
    T = build_cluster_transition_matrix(result.frames_clusters, min_size=2)
    M = monitor.plot_size_transition_matrix(T, normalise="row", min_size=2, calibration=cal, show=False)
    fig = plt.gcf()
    _check(fig)
    # Each row of the full matrix is a probability distribution over next sizes;
    # the drawn block starts at size 2, so its own rows need not sum to 1.
    rows = M.sum(axis=1)
    assert np.allclose(rows[rows > 0], 1.0)
    plt.close("all")
    with pytest.raises(ValueError):
        monitor.plot_size_transition_matrix(T, normalise="columns", show=False)


def test_transition_network_keeps_its_size_axis(run):
    _, result, _ = run
    T = build_cluster_transition_matrix(result.frames_clusters, min_size=2)
    fig = monitor.network_plot_global(T.astype(float), min_size=2, show=False)
    ax = fig.axes[0]
    fig.canvas.draw()
    drawn = [t.get_text() for t in ax.get_xticklabels() if t.get_text().strip()]
    assert drawn, "networkx switches the tick labels off; the size axis needs them"
    assert ax.get_xlabel().startswith("Oligomer size")
    _check(fig)
    plt.close(fig)


@pytest.mark.parametrize("panel", list(range(1, 10)))
def test_every_dashboard_panel(run, cal, panel):
    cache, _, finished = run
    label = max(finished, key=lambda p: p.duration).label
    fig, ax, extra = monitor.plot_oligomer_panel(cache, finished, label, panel, inter_thresh=1, show=False,
                                                 calibration=cal)
    _check(fig)
    plt.close(fig)


def test_nine_panel_dashboard(run, cal):
    cache, _, finished = run
    label = max(finished, key=lambda p: p.duration).label
    out = monitor.monitor_oligomer_label(cache, finished, label, inter_thresh=1, show=False, calibration=cal)
    fig = out["figure"]
    _check(fig)
    titles = [ax.get_title(loc="left") for ax in fig.axes[:9]]
    assert [s[:3] for s in titles] == [f"({c})" for c in "abcdefghi"]
    assert titles[0].endswith("Size") and "Mean squared displacement" in titles[7]
    plt.close(fig)


def test_pathway_plots(run, cal):
    cache, _, finished = run
    fig = monitor.plot_pathway_sizes(cache.frames, finished, min_duration=1, calibration=cal, show=False)
    _check(fig)
    plt.close(fig)
    fig = monitor.plot_cluster_contacts(finished, cache, min_duration=1, calibration=cal, show=False)
    _check(fig)
    plt.close(fig)
    for fn in (monitor.plot_total_contacts_per_frame, monitor.plot_total_intercontacts_per_frame):
        fig = fn(cache, calibration=cal, show=False)
        _check(fig)
        assert fn(cache, calibration=cal, show=False) is not None
        plt.close("all")


def test_pathway_plots_say_when_nothing_passed_the_filter(run, cal):
    cache, _, finished = run
    fig = monitor.plot_pathway_sizes(cache.frames, finished, min_duration=10_000, calibration=cal, show=False)
    ax = fig.axes[0]
    assert any("No pathway" in t.get_text() for t in ax.texts)
    _check(fig)
    plt.close(fig)


def test_small_world_snapshots(run):
    cache, _, finished = run
    label = max(finished, key=lambda p: p.duration).label
    fig, axes, table = monitor.plot_small_world_range(cache, finished, label, 0, 5, 1, show=False)
    _check(fig, widths=None)
    assert len(table) == 6
    plt.close(fig)


def test_pathway_presence_heatmap(run, cal):
    cache, _, finished = run
    df = pathway_timeline_dataframe(cache, finished, label_mode="ordinal")
    fig, ax, matrix, labels, frames = heatmaps.plot_pathway_presence_heatmap_safe(
        df, finished, min_duration=1, show=False, calibration=cal)
    _check(fig, widths=None)
    assert ax.get_xlabel() == "Time (ns)"
    # the columns are a regular time grid, not only the frames that hold data
    assert len(set(np.diff(frames))) == 1
    plt.close(fig)


def test_pathway_heatmap_keeps_every_observation_on_an_irregular_grid():
    """A grid built from the smallest gap would drop frames 3 and 5 of [0, 3, 5]."""
    import pandas as pd

    df = pd.DataFrame({"label": ["oli0"] * 3, "ordinal": ["1"] * 3, "frame": [0, 3, 5], "size": [2, 4, 6]})
    fig, ax, matrix, labels, frames = heatmaps.plot_pathway_presence_heatmap_safe(
        df, None, min_duration=1, show=False, label_column="ordinal")
    assert frames == [0, 1, 2, 3, 4, 5]
    present = matrix[0][np.isfinite(matrix[0])]
    assert sorted(present.tolist()) == [2.0, 4.0, 6.0]
    plt.close(fig)


def test_pathway_heatmap_refuses_a_zero_frame_budget():
    import pandas as pd

    df = pd.DataFrame({"label": ["oli0"] * 2, "ordinal": ["1"] * 2, "frame": [0, 1], "size": [2, 3]})
    with pytest.raises(ValueError):
        heatmaps.plot_pathway_presence_heatmap_safe(df, None, min_duration=1, show=False, max_frames=0,
                                                    label_column="ordinal")


def test_pathway_presence_heatmap_survives_no_data():
    out = heatmaps.plot_pathway_presence_heatmap_safe(None, None, show=False)
    assert out[0] is None


def test_commitment_predictors(run, cal):
    cache, result, _ = run
    fig, axes, table = publication_figures.figure_commitment_predictors(
        cache, result, inter_thresh=1, predictors=("mean_contact_density", "mean_rg"), calibration=cal)
    _check(fig)
    assert [ax.get_xlabel() for ax in axes[:2]] == [
        "Contact density (fraction of pairs)", "Radius of gyration (Å)"]
    assert not table.empty
    plt.close(fig)


def test_a_missing_predictor_gets_no_panel_but_a_warning(run):
    """An empty panel is a hole in the figure: a reader cannot tell it from a feature with no data."""
    cache, result, _ = run
    with pytest.warns(UserWarning, match="no panel for 'no_such_column'"):
        fig, axes, _ = publication_figures.figure_commitment_predictors(
            cache, result, inter_thresh=1, predictors=("no_such_column", "mean_rg"))
    assert len(fig.axes) == 1, "the missing feature must not reserve an axes"
    assert axes[0].get_xlabel() == "Radius of gyration (Å)"
    assert not audit_figure(fig)
    plt.close(fig)


def test_llps_coupling(run, cal):
    cache, result, _ = run
    fig, axes, ts, table = publication_figures.figure_llps_coupling(cache, result, calibration=cal)
    _check(fig)
    assert axes[0].get_xlabel() == "Time (ns)"
    ticks = [t.get_text() for t in axes[1].get_xticklabels()]
    assert [t.split("\n")[0] for t in ticks] == ["On-pathway", "Off-pathway", "Uncertain"]
    assert all("n = " in t for t in ticks)   # the count belongs to the class it describes
    assert len(ts) == len(cache.frames)
    plt.close(fig)


def test_contact_hotspots(run, cal):
    cache, result, _ = run
    fig, ax, table = publication_figures.figure_contact_hotspots(cache, result, inter_thresh=1, top_n=8,
                                                                 calibration=cal)
    _check(fig)
    assert "log" in ax.get_xlabel()
    plt.close(fig)


def test_overview_aliases(run, cal):
    cache, result, _ = run
    fig, axes, _ = publication_figures.figure_system_overview(cache, result, calibration=cal)
    _check(fig)
    plt.close(fig)
    (fig1, _), (fig2, _) = publication_figures.figure_lineage_overview(result, calibration=cal)
    for fig in (fig1, fig2):
        _check(fig)
    plt.close("all")


# --------------------------------------------------------------------------- #
# the HTML report
# --------------------------------------------------------------------------- #

def test_report_figures_use_the_time_axis_and_the_shared_colours(run, tmp_path, monkeypatch):
    """Every figure in the report must honour the time step and the palette."""
    import base64
    import re

    from oligomer_analysis import report
    from oligomer_analysis.plotting_common import PALETTE

    seen = []
    original = report._fig_b64

    def spy(fig, *a, **kw):
        seen.append(fig)
        return original(fig, *a, **kw)

    monkeypatch.setattr(report, "_fig_b64", spy)
    cache, _, _ = run
    out = tmp_path / "r.html"
    report.generate_html_report(cache, str(out), inter_thresh=1, include_lineage=True, verbose=False,
                                calibration=PlotCalibration(time_per_frame=0.5, time_unit="ns"))
    html = out.read_text(encoding="utf-8")
    images = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)
    assert len(images) >= 10, "the lineage figures are missing from the report"
    assert all(base64.b64decode(img)[:4] == b"\x89PNG" for img in images)

    time_axes = [ax for fig in seen for ax in fig.axes if ax.get_xlabel().startswith("Time")]
    assert len(time_axes) >= 4, [ax.get_xlabel() for fig in seen for ax in fig.axes]
    assert not any(ax.get_xlabel() == "Frame" for fig in seen for ax in fig.axes)

    # The label alone said "Time" while the data were still frame numbers, so
    # check the coordinates against the step the report was given.
    step = 0.5
    last_frame = float(np.max(np.asarray(cache.frames, dtype=float)))
    scaled = []
    for fig in seen:
        for ax in fig.axes:
            if not ax.get_xlabel().startswith("Time"):
                continue
            for line in ax.lines:
                xs = np.asarray(line.get_xdata(), dtype=float)
                if xs.size > 1:
                    scaled.append(float(np.nanmax(xs)))
    assert scaled, "no time series to check"
    furthest = max(scaled)
    assert furthest <= last_frame * step + 1e-6, \
        f"an axis labelled Time runs to {furthest}, past {last_frame * step} ns"
    assert abs(furthest - last_frame) > 1e-6, \
        "an axis labelled Time still carries frame numbers"

    house = {c.lower() for c in PALETTE.values()}
    drawn = {ln.get_color().lower() for fig in seen for ax in fig.axes for ln in ax.lines
             if isinstance(ln.get_color(), str)}
    assert drawn, "no line series found in the report figures"
    assert drawn <= house | {"none"}, drawn - house


def test_report_rejects_a_bad_time_step(tmp_path):
    """The time step is checked before the cache is read, so the message is clear."""
    from oligomer_analysis.cli import main

    code = main(["report", str(tmp_path / "missing.npz"), "-o", str(tmp_path / "r.html"),
                 "--time-per-frame", "0", "-q"])
    assert code == 2
    assert not (tmp_path / "r.html").exists()


# --------------------------------------------------------------------------- #
# the faults the 3.11 review found, each with the input that showed it
# --------------------------------------------------------------------------- #

def test_transition_probabilities_count_every_successor():
    """A rare transition must not become the only thing a size ever does.

    The drawing leaves out dissolution, monomers and sizes above the cap, so the
    probabilities have to be normalised over all of them, not over the block.
    """
    from oligomer_analysis.monitor import _transition_prob_matrix

    T = np.zeros((4, 4))
    T[2, 0] = 99.0     # 99 of 100 steps from a dimer end in dissolution
    T[2, 3] = 1.0
    T[3, 3] = 10.0
    G = monitor.draw_transition_graph_from_prob(T, thr=0.0, min_size=2, show=False)
    plt.close("all")
    assert G.edges[(2, 3)]["weight"] == pytest.approx(0.01)
    # the same answer when the caller normalises first
    G2 = monitor.draw_transition_graph_from_prob(_transition_prob_matrix(T, "row"), thr=0.0, min_size=2,
                                                 show=False)
    plt.close("all")
    assert G2.edges[(2, 3)]["weight"] == pytest.approx(0.01)
    assert G.nodes[2]["label"] == "2"       # the attribute 3.10 wrote is still there


def test_node_areas_refuse_a_matrix_that_cannot_say_how_often_a_size_occurred():
    from oligomer_analysis.monitor import _transition_prob_matrix

    T = np.zeros((5, 5))
    T[2, 2] = 10000.0; T[2, 3] = 100.0; T[3, 3] = 1.0; T[3, 4] = 1.0; T[4, 4] = 1.0
    counts = monitor.draw_transition_graph_from_prob(T, thr=0.0, min_size=2, show=False)
    plt.close("all")
    areas = {n: d["size"] for n, d in counts.nodes(data=True)}
    assert areas[2] > areas[3] > areas[4]    # the common size is the big node
    with pytest.warns(UserWarning, match="row-normalised"):
        probs = monitor.draw_transition_graph_from_prob(_transition_prob_matrix(T, "row"), thr=0.0,
                                                        min_size=2, show=False)
    plt.close("all")
    equal = {d["size"] for _, d in probs.nodes(data=True)}
    assert len(equal) == 1, "a row-normalised matrix must not pretend to know the occupancy"


def test_a_strided_cache_keeps_its_physical_time(run):
    """dur counts analysed frames; the axis counts trajectory frames."""
    cache, _, finished = run                      # frames 0, 2, 4, ... (stride 2)
    label = max(finished, key=lambda p: p.duration).label
    cal = PlotCalibration(time_per_frame=0.5, time_unit="ns")
    fig, ax, _ = monitor.plot_oligomer_panel(cache, finished, label, 1, inter_thresh=1, show=False,
                                             calibration=cal)
    spans = [np.asarray(ln.get_xdata()) for ln in ax.lines if len(ln.get_xdata())]
    width = max(x.max() for x in spans) - min(x.min() for x in spans)
    stated = [t.get_text() for t in ax.texts
              if t.get_text().startswith(("lifetime", "seen over"))]
    assert stated, f"panel 1 states the span: {[t.get_text() for t in ax.texts]}"
    quoted = float(stated[0].split()[-2])
    assert quoted == pytest.approx(width, abs=0.51), (quoted, width)
    plt.close(fig)

    fig, ax, _ = monitor.plot_oligomer_panel(cache, finished, label, 8, inter_thresh=1, show=False,
                                             calibration=cal)
    lags = [np.asarray(ln.get_xdata()) for ln in ax.lines if len(ln.get_xdata()) > 1]
    assert lags, "panel 8 drew no curve, so the time axis was never tested"
    assert max(x.max() for x in lags) > 0.5 * width
    plt.close(fig)


def test_no_marker_sits_after_the_last_frame(run):
    """The point that closes a staircase is not an observation."""
    _, result, _ = run
    fig, ax = lineage_plots.plot_lineage_fate(result, calibration=PlotCalibration(marker_size=3.0))
    checked = 0
    for line in ax.lines:
        if line.get_marker() not in ("", "None", None) and len(line.get_xdata()) >= 2:
            assert line.get_markevery() == slice(0, -1), (
                f"the closing point would be drawn as data: markevery={line.get_markevery()!r}")
            checked += 1
    assert checked, "no marked staircase to check"
    plt.close(fig)


def test_contact_limits_the_caller_asked_for_are_kept(run):
    cache, result, _ = run
    fig, axes, _ = lineage_plots.plot_whole_system_background(
        cache, result, calibration=PlotCalibration(contact_ylim=(5, 50)))
    assert any(tuple(ax.get_ylim()) == (5.0, 50.0) for ax in axes.flat)
    plt.close(fig)
    import warnings as _w

    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        fig, axes2, _ = lineage_plots.plot_whole_system_background(
            cache, result, calibration=PlotCalibration(contact_scale="log"))
        assert not [c for c in caught if "non-positive ylim" in str(c.message)]
        assert any(ax.get_yscale() == "log" for ax in axes2.flat), "the log scale was ignored"
        plt.close(fig)


def test_a_single_size_still_gets_integer_ticks():
    T = np.zeros((3, 3))
    T[2, 2] = 5.0
    monitor.plot_size_transition_matrix(T, min_size=2, show=False)
    fig = plt.gcf()
    fig.canvas.draw()
    assert all(float(t).is_integer() for t in fig.axes[0].get_xticks())
    plt.close("all")
    fig = monitor.network_plot_global(T, min_size=2, show=False)
    fig.canvas.draw()
    assert all(float(t).is_integer() for t in fig.axes[0].get_xticks())
    plt.close(fig)


@pytest.mark.parametrize("normalise", [None, "row", "all"])
def test_an_invalid_cell_does_not_take_the_real_observations_with_it(normalise):
    """One infinite cell must lose only itself, whatever the normalisation."""
    from oligomer_analysis.monitor import _transition_prob_matrix

    T = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, np.inf], [0.0, 2.0, 3.0]])
    M = _transition_prob_matrix(T, normalise)
    kept = np.isfinite(M) & (M > 0)
    assert kept.sum() == 3, f"{3 - int(kept.sum())} real observations were erased by the invalid cell"
    assert not np.isfinite(M[1, 2]), "the invalid cell must stay invalid"
    if normalise == "row":
        assert M[2, 1] == pytest.approx(0.4) and M[2, 2] == pytest.approx(0.6)
        assert M[1, 1] == pytest.approx(1.0), "the row with the invalid cell is normalised on what is left"
    elif normalise == "all":
        assert M[1, 1] == pytest.approx(1 / 6) and M[2, 2] == pytest.approx(0.5)
    else:
        assert M[1, 1] == 1.0 and M[2, 2] == 3.0


def test_an_infinite_entry_does_not_break_the_colour_scale():
    T = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, np.inf], [0.0, 2.0, 3.0]])
    monitor.plot_size_transition_matrix(T, show=False)   # must not raise
    data = plt.gcf().axes[0].images[0].get_array()
    mask = np.ma.getmaskarray(data)
    assert mask.any(), "the infinite cell must be masked"
    assert not mask.all(), "the finite cells must still be drawn"
    assert np.isfinite(data.compressed()).all(), "an infinite value reached the colour scale"
    plt.close("all")


def test_a_cell_that_happened_once_differs_from_one_that_never_did():
    T = np.zeros((5, 5))
    T[2, 3] = 1.0
    T[3, 3] = 100.0
    monitor.plot_size_transition_matrix(T, show=False)
    fig = plt.gcf()
    image = fig.axes[0].get_images()[0]
    assert np.ma.getmaskarray(image.get_array()).any(), "zero cells must be masked, not pale"
    assert "never observed" in fig.axes[-1].get_ylabel()
    plt.close("all")


def test_long_arcs_stay_inside_the_panel():
    """arc3 bends in display pixels, so the curvature has to follow the axes."""
    T = np.zeros((101, 101))
    T[2, 100] = 5.0
    T[100, 2] = 5.0
    fig = monitor.network_plot_global(T, min_size=2, calibration=PlotCalibration(figure_width="double"),
                                      show=False)
    fig.canvas.draw()
    ax = fig.axes[0]
    box = ax.get_window_extent()
    tops = []
    for patch in ax.patches:
        extents = patch.get_path().get_extents(patch.get_transform())
        tops += [extents.y0, extents.y1]
    assert tops, "the arcs were not drawn"
    assert min(tops) >= box.y0 - 1 and max(tops) <= box.y1 + 1, (min(tops), max(tops), box.y0, box.y1)
    plt.close(fig)


def test_a_correlation_that_does_not_exist_is_not_printed_as_a_number(run):
    cache, _, _ = run
    from oligomer_analysis.models import TargetStateConfig

    import oligomer_analysis as oa

    unreachable = oa.build_lineages_from_cache(
        cache, inter_thresh=1, cluster_min_size=2,
        target_config=TargetStateConfig(min_size=500, min_duration=5))
    fig, axes, _ = publication_figures.figure_commitment_predictors(
        cache, unreachable, inter_thresh=1, predictors=("mean_contact_density", "mean_rg"))
    printed = [t.get_text() for ax in axes for t in ax.texts]
    assert printed and all("nan" not in t for t in printed), printed
    plt.close(fig)


def test_save_figure_keeps_a_dotted_stem(tmp_path):
    fig, ax = new_figure()
    ax.plot([0, 1], [0, 1])
    written = save_figure(fig, tmp_path / "fig_v3.11", formats=("png",))
    assert written[0].name == "fig_v3.11.png"
    plt.close(fig)


def test_the_interactive_page_checks_its_time_step(run):
    from oligomer_analysis import interactive

    _, result, _ = run
    for bad in (-5.0, 0.0, float("nan")):
        with pytest.raises(ValueError):
            interactive.plot_lineage_temporal_network(result, calibration=PlotCalibration(time_per_frame=bad))


def test_one_panel_refuses_an_empty_pathway(run):
    cache, _, finished = run

    class Empty:
        label = "empty"
        duration = 0
        start_idx = 0
        frames = np.array([], dtype=int)
        sizes = np.array([], dtype=int)
        sets: list = []

    with pytest.raises(ValueError, match="no frames"):
        monitor.plot_oligomer_panel(cache, list(finished) + [Empty()], "empty", 1, inter_thresh=1, show=False)


def test_predictors_cannot_be_empty(run):
    cache, result, _ = run
    with pytest.raises(ValueError, match="predictors is empty"):
        publication_figures.figure_commitment_predictors(cache, result, inter_thresh=1, predictors=())


def test_the_style_helpers_are_importable_from_the_package():
    import oligomer_analysis as oa

    for name in ("PALETTE", "CLASS_COLORS", "coana_style", "new_figure", "save_figure", "audit_figure",
                 "figure_size", "time_axis", "set_plot_style", "column_docs"):
        assert hasattr(oa, name), name


def test_predictors_that_are_all_missing_raise(run):
    cache, result, _ = run
    with pytest.raises(ValueError, match="none of the predictors"):
        publication_figures.figure_commitment_predictors(
            cache, result, inter_thresh=1, predictors=("nope", "also_nope"))


# --- round 2: the fixes of the first review round, checked again ----------- #

def test_node_mass_counts_transitions_the_drawing_leaves_out():
    """A size whose mass is mostly dissolution must not become the smallest node."""
    T = np.zeros((5, 5))
    T[2, 0] = 99.0   # dimers almost always fall apart: out of the drawn block
    T[2, 3] = 1.0
    T[3, 3] = 10.0
    T[3, 4] = 1.0
    T[4, 4] = 1.0
    monitor.draw_transition_graph_from_prob(T, thr=0.0, min_size=2, show=False)
    fig = plt.gcf()
    areas = [c.get_sizes() for ax in fig.axes for c in ax.collections if len(c.get_sizes()) == 3]
    assert areas, "no nodes drawn"
    sizes = list(areas[0])
    assert sizes[0] > sizes[1] > sizes[2], f"node areas must follow the traffic, got {sizes}"
    plt.close(fig)


def test_a_row_normalised_matrix_is_caught_even_with_mass_outside_the_block():
    T = np.zeros((5, 5))
    T[2, 0] = 99.0
    T[2, 3] = 1.0
    T[3, 3] = 10.0
    T[3, 4] = 1.0
    T[4, 4] = 1.0
    row = monitor._transition_prob_matrix(T, "row")
    with pytest.warns(UserWarning, match="row-normalised"):
        monitor.draw_transition_graph_from_prob(row, thr=0.0, min_size=2, show=False)
    fig = plt.gcf()
    areas = [list(c.get_sizes()) for ax in fig.axes for c in ax.collections if len(c.get_sizes()) == 3]
    assert len(set(areas[0])) == 1, "a matrix without mass must draw equal nodes"
    plt.close(fig)


def test_one_source_size_is_not_called_row_normalised():
    """Joint probabilities of a single source size also sum to one."""
    T = np.zeros((3, 3))
    T[2, 2] = 10.0
    joint = monitor._transition_prob_matrix(T, "all")
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        monitor._draw_transition_graph(ax, joint, thr=0.0)
    plt.close(fig)


def test_an_infinite_cell_does_not_break_the_colour_scale():
    monitor.plot_size_transition_matrix(np.array([[0.0, 0.0], [0.0, np.inf]]), min_size=1, show=False)
    image = plt.gcf().axes[0].images[0]
    assert np.ma.getmaskarray(image.get_array()).all(), "an infinite cell must not be coloured"
    plt.close("all")


def test_a_matrix_of_zeros_is_all_grey():
    monitor.plot_size_transition_matrix(np.zeros((4, 4)), min_size=2, show=False)
    images = [im for ax in plt.gcf().axes for im in ax.get_images()]
    assert images and np.ma.is_masked(images[0].get_array())
    assert images[0].get_array().mask.all(), "every cell of an empty matrix is 'never observed'"
    plt.close("all")


def test_the_lifetime_annotation_uses_the_stride_of_the_cache(tmp_path):
    """A one-frame pathway has no gap of its own, so it takes the cache's."""
    from oligomer_analysis.monitor import _closing_step

    # One frame, with analysed frames after it: closed by the cache's stride.
    assert _closing_step(np.array([0, 5, 10, 15]), np.array([10])) == (5, True)
    # The same record at the end of the run is censored instead.
    assert _closing_step(np.array([0, 5, 10]), np.array([10])) == (0, False)

    cmaps = _growth_cmaps(n_frames=3)
    cache = cache_from_cmaps(cmaps, frames=np.array([0, 5, 10]))
    tracked = analyze_from_cache(cache, inter_thresh=1, size_thresh=2, continue_min_size=1,
                                 overlap_min=1, shrink_tolerance=2, dur_store_min=1, do_plots=False)
    finished = list(tracked["finished"]) + list(tracked.get("active", []))
    one = min(finished, key=lambda p: p.duration)
    cal = PlotCalibration(time_per_frame=0.5, time_unit="ns")
    out = monitor.monitor_oligomer_label(cache, finished, one.label, 1, calibration=cal, show=False)
    fig = out["figure"]
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "seen in one frame" in texts, texts
    assert not [t for t in texts if t.startswith("lifetime")], \
        "a record seen once in the last frame was given a lifetime"
    plt.close(fig)


@pytest.mark.parametrize("func", ["plot_cluster_contacts", "plot_total_contacts_per_frame",
                                  "plot_total_intercontacts_per_frame"])
def test_every_contact_plot_honours_the_contact_axis(run, func):
    """A log contact axis asked for once is a log contact axis in every figure."""
    cache, result, _ = run
    cal = PlotCalibration(contact_ylim=(5.0, 5000.0), contact_scale="log")
    tracked = analyze_from_cache(cache, inter_thresh=1, size_thresh=2, continue_min_size=1,
                                 overlap_min=1, shrink_tolerance=2, dur_store_min=1, do_plots=False)
    pathways = list(tracked["finished"]) + list(tracked.get("active", []))
    if func == "plot_cluster_contacts":
        fig = monitor.plot_cluster_contacts(pathways, cache, calibration=cal, show=False)
    else:
        fig = getattr(monitor, func)(cache, calibration=cal, show=False)
    ax = _data_axes(fig)[0]
    assert ax.get_yscale() == "log", func
    assert ax.get_ylim() == (5.0, 5000.0), f"{func}: {ax.get_ylim()}"
    plt.close(fig)


# --------------------------------------------------------------------------- #
# The parts an outside review found untested                                   #
# --------------------------------------------------------------------------- #

def test_node_size_mode_measures_what_it_names():
    """out, in and total weigh a node by different mass."""
    from oligomer_analysis.monitor import _node_mass

    # size 2 feeds size 3 and nothing comes back; size 4 only receives.
    full = np.array([[0.0, 9.0, 0.0],
                     [0.0, 0.0, 4.0],
                     [0.0, 0.0, 0.0]], dtype=float)
    labels = np.array([0, 1, 2])
    out = _node_mass(full, labels, "out")
    into = _node_mass(full, labels, "in")
    total = _node_mass(full, labels, "total")
    assert list(out) == [9.0, 4.0, 0.0]
    assert list(into) == [0.0, 9.0, 4.0]
    assert list(total) == [9.0, 13.0, 4.0]
    # A drawn block that leaves out the first size must not change the rest.
    assert list(_node_mass(full, np.array([1, 2]), "total")) == [13.0, 4.0]


def test_an_invalid_node_size_mode_is_refused(run):
    _, result, _ = run
    M = build_cluster_transition_matrix(result.frames_clusters, min_size=2)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="node_size_mode"):
        monitor._draw_transition_graph(ax, M, node_size_mode="sideways")
    plt.close(fig)


def test_the_report_time_grid_is_regular_when_frames_are_not():
    """Unevenly analysed frames must not be drawn as if they were even."""
    from oligomer_analysis.report import _frame_grid

    assert list(_frame_grid([0, 3, 5])) == [0, 1, 2, 3, 4, 5]
    assert list(_frame_grid([0, 5, 10, 15])) == [0, 5, 10, 15]
    assert list(_frame_grid([7])) == [7]
    assert list(_frame_grid([])) == []


def test_the_final_frame_title_takes_its_unit_from_the_calibration(run):
    """It must not parse the axis label: a unit may itself hold brackets."""
    from oligomer_analysis.report import _final_frame_title

    cache, _, _ = run
    last = int(cache.frames[-1])
    assert _final_frame_title(cache) == f"Final frame (frame {last})"
    title = _final_frame_title(cache, PlotCalibration(time_per_frame=0.5, time_unit="ns (sim)"))
    assert title == f"Final frame ({last * 0.5:g} ns (sim))"


def test_a_column_covers_the_interval_it_was_measured_in(run):
    """The bins are assigned and drawn on the same edges."""
    from oligomer_analysis.report import _bin_extent, _grid_step, _size_time_grid

    cache, _, _ = run
    grid, _occ, analysed, n_obs = _size_time_grid([[] for _ in cache.frames], cache.frames, 3)
    step = _grid_step(grid)
    lo, hi = _bin_extent(grid)
    assert lo == float(grid[0]), "the axis starts at the left edge of the first bin"
    assert hi == float(int(grid[-1]) + step), "and ends at the right edge of the last"
    assert int(n_obs.sum()) == len(set(int(f) for f in cache.frames))
    # Every analysed frame falls inside the bin it was counted in.
    for t_idx, frame in enumerate(cache.frames):
        col = int((int(frame) - int(grid[0])) // step)
        assert int(grid[col]) <= int(frame) < int(grid[col]) + step
    assert _bin_extent([]) == (0.0, 1.0)
    one = _bin_extent([4], PlotCalibration(time_per_frame=2.0))
    assert one == (8.0, 10.0), "a single frame still spans one column"

def test_a_snapshot_strip_reads_in_physical_time(run):
    """plot_small_world_range takes a calibration, so its titles can show time."""
    cache, _, finished = run
    label = max(finished, key=lambda p: p.duration).label
    fig, axes, _table = monitor.plot_small_world_range(
        cache, finished, label, 0, 4, 1,
        calibration=PlotCalibration(time_per_frame=0.5, time_unit="ns"), show=False)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles, "the snapshots have no titles"
    assert any("ns" in t for t in titles), titles
    plt.close(fig)


def test_the_audit_looks_inside_an_inset():
    """Unreadable text in an inset is still unreadable."""
    from oligomer_analysis.plotting_common import audit_figure

    with coana_style():
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        ax.set_xlabel("Frame")
        ax.set_ylabel("Size (chains)")
        inset = ax.inset_axes((0.6, 0.6, 0.35, 0.35))
        inset.plot([0, 1], [0, 1])
        inset.text(0.5, 0.5, "3 pt", fontsize=3.0)
        problems = audit_figure(fig)
    assert any("font" in p.lower() or "small" in p.lower() for p in problems), problems
    plt.close(fig)


def test_an_inset_with_no_axis_raises_no_complaint_of_its_own():
    """An inset drawn without a frame must not be reported as a fault.

    A guard rather than a regression test: the audit draws the figure before it
    collects text, which leaves an axis-off axes with no offset text to report.
    """
    from oligomer_analysis.plotting_common import audit_figure

    with coana_style():
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0.0, 2.5e6])
        ax.set_xlabel("Frame")
        ax.set_ylabel("Contacts")
        inset = ax.inset_axes((0.55, 0.15, 0.4, 0.4))
        inset.imshow(np.arange(16, dtype=float).reshape(4, 4))
        inset.axis("off")
        problems = audit_figure(fig)
    assert problems == [], problems
    plt.close(fig)



# --------------------------------------------------------------------------- #
# What round 3 found                                                           #
# --------------------------------------------------------------------------- #

def test_a_snapshot_graph_weighs_its_edges():
    """weighted=True needs the contact counts to be on the edges."""
    from oligomer_analysis.metrics import build_contact_graph_snapshot

    cmap = np.zeros((4, 4))
    for a, b, n in ((0, 1, 1), (1, 2, 20), (2, 3, 5)):
        cmap[a, b] = cmap[b, a] = n
    G = build_contact_graph_snapshot([0, 1, 2, 3], cmap, 1)
    assert sorted(d["weight"] for _, _, d in G.edges(data=True)) == [1.0, 5.0, 20.0]

    fig, ax = plt.subplots()
    monitor._snapshot_graph_on_ax(ax, G, weighted=True)
    widths = {round(float(w), 2) for c in ax.collections for w in np.atleast_1d(c.get_linewidths())}
    assert len(widths - {0.0}) > 1, f"every edge was drawn at the same width: {widths}"
    plt.close(fig)


def test_a_dashboard_snapshot_weighs_its_edges():
    """Panel 9 must mean the same thing by edge width as panel 6.

    The fixture's contacts are all 1, which would give one width whatever the
    code did, so this builds a cache whose pairs differ.
    """
    n = 4
    cmap = np.zeros((n, n))
    for a, b, w in ((0, 1, 1), (1, 2, 20), (2, 3, 5)):
        cmap[a, b] = cmap[b, a] = w
    cache = cache_from_cmaps([cmap, cmap])
    fig, ax, _info = monitor.plot_panel9_style_snapshot(cache, list(range(n)), 0, 1,
                                                        frame_is_index=True, show=False)
    widths = {round(float(w), 2) for c in ax.collections for w in np.atleast_1d(c.get_linewidths())}
    assert len(widths - {0.0}) > 1, f"the snapshot drew one width only: {widths}"
    plt.close(fig)


def test_a_sparse_count_matrix_is_not_called_row_normalised():
    """Counts of one look exactly like probabilities of one."""
    from oligomer_analysis.monitor import _row_normalised

    counts = np.zeros((5, 5))
    counts[2, 3] = 1.0
    counts[3, 4] = 1.0
    assert not _row_normalised(counts)
    probabilities = np.zeros((5, 5))
    probabilities[2, 3] = 0.4
    probabilities[2, 4] = 0.6
    probabilities[3, 4] = 1.0
    assert _row_normalised(probabilities)


def test_the_time_grid_does_not_explode_on_one_odd_frame():
    """One frame off the pattern must be coarsened, never evenly spaced."""
    from oligomer_analysis.report import _MAX_GRID_COLUMNS, _frame_grid

    grid = _frame_grid([0, 1, 100000])
    assert len(grid) <= _MAX_GRID_COLUMNS + 1
    assert int(grid[-1]) >= 100000, "the axis must still reach the last frame"
    assert int(grid[1] - grid[0]) > 1, "the step is widened until the grid fits"
    assert list(_frame_grid([10, 0])) == [0, 10]


def test_the_final_frame_title_refuses_a_time_step_that_is_not_one(run):
    from oligomer_analysis.report import _final_frame_title

    cache, _, _ = run
    with pytest.raises(ValueError, match="positive"):
        _final_frame_title(cache, PlotCalibration(time_per_frame=-1.0))


def test_an_unanalysed_frame_is_not_a_frame_with_nothing_in_it():
    """A gap in the analysed frames is masked, not drawn as zero.

    The frames are 0, 3 and 5: their spacing has a greatest common divisor of
    one, so the grid holds columns 1, 2 and 4 that nothing was analysed in, and
    they must be masked. [0, 3] alone would not test anything, because a grid of
    step three has no column between them.
    """
    from oligomer_analysis.report import _size_time_grid

    clusters = [[frozenset({0, 1})], [frozenset({0, 1, 2})], [frozenset({0, 1, 2, 3})]]
    grid, occ, analysed, n_obs = _size_time_grid(clusters, np.array([0, 3, 5]), max_size=5)
    assert list(grid) == [0, 1, 2, 3, 4, 5]
    assert list(np.flatnonzero(analysed)) == [0, 3, 5], "only the analysed frames are columns with data"
    assert list(np.flatnonzero(~analysed)) == [1, 2, 4], "the gaps must stay unanalysed"
    assert occ[:, [1, 2, 4]].sum() == 0, "an unanalysed column holds no observation"
    assert list(n_obs) == [1, 0, 0, 1, 0, 1], "one analysed frame per column, and none in the gaps"
    assert occ[0, 0] == 1 and occ[1, 3] == 1 and occ[2, 5] == 1


# --------------------------------------------------------------------------- #
# What a fourth review found: irregular time, clipped areas, cross-frame widths
# --------------------------------------------------------------------------- #

def test_an_irregular_cache_keeps_its_time_coordinates():
    """Frames 0, 1 and 100000 must not be spaced as if they were regular."""
    from oligomer_analysis.report import _MAX_GRID_COLUMNS, _frame_grid, _size_time_grid

    frames = np.array([0, 1, 100000])
    grid = _frame_grid(frames)
    assert len(grid) <= _MAX_GRID_COLUMNS + 1, "the grid must stay inside its cap"
    step = int(grid[1] - grid[0])
    assert step > 1, "an enormous span has to be coarsened, not drawn frame by frame"
    _, occ, analysed, n_obs = _size_time_grid([[frozenset({0, 1})]] * 3, frames, max_size=3)
    columns = list(np.flatnonzero(analysed))
    # The first two frames fall in the first column; the last sits at the end,
    # near its own time, not a third of the way along as even spacing would put it.
    assert columns[0] == 0
    assert columns[-1] >= len(grid) - 2, "the last frame must stay at the end of the axis"
    assert int(grid[columns[-1]]) <= 100000 < int(grid[columns[-1]]) + step
    # Every frame holds one dimer, so every analysed column must say one dimer,
    # however many frames the bin happens to hold.
    assert [float(v) for v in occ[0][analysed]] == [1.0, 1.0], "a busier bin was drawn darker"
    assert int(n_obs.sum()) == 3


def test_a_frame_analysed_twice_is_one_observation():
    from oligomer_analysis.report import _size_time_grid

    clusters = [[frozenset({0, 1})], [frozenset({0, 1})], [frozenset({0, 1, 2})]]
    _, occ, _analysed, n_obs = _size_time_grid(clusters, np.array([0, 0, 1]), max_size=4)
    assert occ[0, 0] == 1, "the repeated frame was counted twice"
    assert int(n_obs[0]) == 1, "the repeated frame is one observation"


def test_the_report_counts_bound_chains_at_the_threshold_it_names(tmp_path):
    """The caption names the edge rule, so the counts must use it."""
    from oligomer_analysis.report import _free_bound_counts

    cache = _cache_with_one_weak_pair()
    at_one, free_one = _free_bound_counts(cache, 1)
    at_four, free_four = _free_bound_counts(cache, 4)
    assert at_one[0] == 4 and free_one[0] == 0
    assert at_four[0] == 2, "a pair held by one contact is not bound at a threshold of four"
    assert free_four[0] == 2
    assert list(at_one) == list(np.asarray(cache.n_bound)), "threshold 1 is the cached rule"


def _cache_with_one_weak_pair():
    """Four chains: one strongly held pair, one held by a single contact."""
    from synthetic import cache_from_cmaps

    cmap = np.zeros((4, 4), dtype=np.int32)
    cmap[0, 1] = cmap[1, 0] = 9
    cmap[2, 3] = cmap[3, 2] = 1
    return cache_from_cmaps([cmap])


def test_node_areas_are_rescaled_rather_than_flattened():
    """A hundred states must still show which ones carry the mass."""
    n = 99
    T = np.zeros((n + 2, n + 2))
    rng = np.random.default_rng(0)
    for i in range(1, n):
        T[i, i + 1] = rng.integers(1, 500)
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    monitor._draw_transition_graph(ax, T, thr=0.0)
    areas = {round(float(s), 2) for c in ax.collections for s in np.atleast_1d(c.get_sizes())}
    assert len(areas) > 10, f"only {len(areas)} distinct node areas survived the fit to the axis"
    plt.close(fig)


def test_edge_widths_can_be_compared_across_snapshots():
    """One scale over a strip, so a later frame's thicker edge means more contacts."""
    from synthetic import cache_from_cmaps

    weak = np.zeros((4, 4), dtype=np.int32)
    strong = np.zeros((4, 4), dtype=np.int32)
    for a, b in ((0, 1), (1, 2), (2, 3)):
        weak[a, b] = weak[b, a] = 1
        strong[a, b] = strong[b, a] = 20
    cache = cache_from_cmaps([weak, strong])
    widths = []
    for t in (0, 1):
        fig, ax = plt.subplots()
        monitor._draw_panel9_style_snapshot_on_ax(
            ax=ax, cache=cache, members=[0, 1, 2, 3], frame=t, inter_thresh=1,
            frame_is_index=True, weight_range=(1.0, 20.0))
        widths.append(max(float(w) for c in ax.collections for w in np.atleast_1d(c.get_linewidths())))
        plt.close(fig)
    assert widths[1] > widths[0] * 2, "the same scale must make the stronger frame visibly thicker"


def test_a_hidden_axis_keeps_its_offset_text_out_of_the_audit():
    """Text nobody can see is not a layout problem."""
    with coana_style():
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1e8, 1e8 + 1])
        ax.set_xlabel("Frame")
        ax.set_ylabel("Contacts")
        fig.canvas.draw()
        ax.yaxis.offsetText.set_fontsize(24)        # stale, and now enormous
        ax.set_axis_off()
        assert audit_figure(fig) == [], "an invisible offset was reported as a problem"
        plt.close(fig)


def test_the_late_error_is_measured_on_the_late_window():
    from oligomer_analysis.compare import _late_window

    x = np.array([1.0, 2.0, 3.0, 10.0, 10.0, 10.0, 10.0])
    assert list(_late_window(x, 0.25)) == [10.0, 10.0]
    assert len(_late_window(x, 1.0)) == len(x)
    assert list(_late_window(np.array([]), 0.5)) == []


def test_a_species_cannot_overwrite_a_measurement():
    from oligomer_analysis.species import colliding_columns, parse_species_spec

    assert parse_species_spec("A:8x12,B:4x6") == [("A", 8, 12), ("B", 4, 6)]
    assert parse_species_spec("aSyn:295x50") == [("aSyn", 295, 50)]
    with pytest.raises(ValueError, match="n_segments"):
        parse_species_spec("segments:8x12,B:4x6")
    assert colliding_columns("segments") == ["n_segments"]
    assert colliding_columns("aSyn") == []


def test_a_species_name_with_punctuation_is_still_documented():
    from oligomer_analysis import column_docs

    species = ("A_B", "B-2")
    for column in ("K_A_B", "K_A_B_sd", "n_B-2_in_hetero", "bound_fraction_A_B", "peak_B-2",
                   "contacts_A_B_B-2", "n_pure_A_B_clusters"):
        text = column_docs.describe(column, species=species)
        assert text != column_docs.UNKNOWN, f"{column} has no description"
        assert "standard deviation of the partition" not in column_docs.describe("K_A_B", species=species)


def test_the_description_parser_cannot_run_away():
    from oligomer_analysis import column_docs

    assert column_docs.describe("rate_merge" + "_lo" * 1100).startswith("lower end")
    assert column_docs.describe("x" + "_mean" * 500) == column_docs.UNKNOWN


def test_a_missing_output_folder_is_explained(tmp_path):
    from oligomer_analysis.cache_io import save_cache

    with pytest.raises(FileNotFoundError, match="folder for the cache does not exist"):
        save_cache(tmp_path / "nope" / "c.npz", results=[], meta={})


# --------------------------------------------------------------------------- #
# What a fifth review found: the fixes that were not finished
# --------------------------------------------------------------------------- #

def test_a_busier_bin_is_not_drawn_as_more_oligomers():
    """A coarsened column reports what a frame held, not what the bin summed to."""
    from oligomer_analysis.report import _size_time_grid

    frames = np.array([0, 31, 100000])
    _, occ, analysed, n_obs = _size_time_grid([[frozenset({0, 1})]] * 3, frames, max_size=2)
    assert list(n_obs[analysed]) == [2, 1], "the first bin holds two analysed frames"
    assert [float(v) for v in occ[0][analysed]] == [1.0, 1.0], "sampling density was read as abundance"


def test_a_frame_is_drawn_in_the_bin_it_was_counted_in():
    """The same edges decide the column and the picture."""
    from oligomer_analysis.report import _bin_extent, _frame_grid, _grid_step

    grid = _frame_grid(np.array([0, 31, 100000]))
    step = _grid_step(grid)
    lo, hi = _bin_extent(grid)
    assert lo == float(grid[0]) and hi == float(int(grid[-1]) + step)
    for frame in (0, 31, 100000):
        col = int((frame - int(grid[0])) // step)
        left = lo + col * step
        assert left <= frame < left + step, f"frame {frame} is drawn outside its own column"


def test_an_invalid_cell_does_not_delete_a_real_transition():
    """The network drawn from a repaired matrix must keep its observations."""
    T = np.array([[0, 0, 0], [0, np.inf, 2], [0, 3, 0]], dtype=float)
    for mode in (None, "all", "row"):
        M = monitor._transition_prob_matrix(T, mode)
        Q = monitor._conditional_transitions(M)
        assert Q[1, 2] == pytest.approx(1.0), f"the 1 -> 2 step vanished with normalise={mode}"
        assert not np.isfinite(Q[1, 1]), "the invalid cell must stay invalid"
        mass = monitor._node_mass(M, np.array([1, 2]), "total")
        assert float(mass[0]) > 0 and float(mass[1]) > 0, "a size lost all its traffic to one bad cell"


def test_an_invalid_probability_draws_no_edge():
    T = np.array([[0, 0, 0], [0, np.inf, 2], [0, 3, 0]], dtype=float)
    fig, ax = plt.subplots()
    monitor._draw_transition_graph(ax, T, thr=0.0)
    widths = [float(w) for c in ax.collections for w in np.atleast_1d(c.get_linewidths())]
    assert widths and all(np.isfinite(widths)), "an invalid probability became an edge width"
    plt.close(fig)


def test_an_unmeasurable_cell_is_not_called_never_observed():
    T = np.array([[0, 0, 0], [0, np.inf, 2], [0, 3, 0]], dtype=float)
    monitor.plot_size_transition_matrix(T, min_size=1, show=False)
    fig = plt.gcf()
    hatched = [p for p in fig.axes[0].patches if p.get_hatch()]
    assert len(hatched) == 1, "the unmeasurable cell is not marked apart from an empty one"
    assert "not measurable" in fig.axes[-1].get_ylabel()
    plt.close("all")
    monitor.plot_size_transition_matrix(np.array([[0, 0, 0], [0, 1, 2], [0, 3, 0]], dtype=float),
                                        min_size=1, show=False)
    assert "not measurable" not in plt.gcf().axes[-1].get_ylabel(), "nothing was unmeasurable here"
    plt.close("all")


def test_a_stride_is_only_claimed_when_the_sampling_is_regular():
    assert monitor._trajectory_step([0, 5, 10]) == 5
    assert monitor._trajectory_step([0, 1, 100]) is None, "an irregular cache has no single stride"
    assert monitor._trajectory_step([7]) == 1


def test_every_output_agrees_about_how_many_chains_are_bound():
    """The report, the campaign table and the whole-system table share one rule."""
    from oligomer_analysis import compare, system_analysis
    from oligomer_analysis.metrics import free_bound_counts
    from oligomer_analysis.report import _free_bound_counts
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)])
    assert list(_free_bound_counts(cache, 4)[0]) == [0]
    assert list(free_bound_counts(cache, 4)[0]) == [0]
    row = compare.summarize_cache(cache, inter_thresh=4, include_lineage=False)
    assert row["bound_fraction_late"] == 0.0, "the campaign table still used the cached rule"
    df = system_analysis.build_system_summary_dataframe(cache, [[]], inter_thresh=4)
    assert int(df["n_bound_monomers"][0]) == 0 and int(df["n_clusters"][0]) == 0
    # And at the cached threshold nothing changes.
    assert list(free_bound_counts(cache, 1)[0]) == list(np.asarray(cache.n_bound))


def test_two_species_cannot_write_each_others_columns():
    from oligomer_analysis.species import check_species_names, parse_species_spec

    parse_species_spec("tau:1x1,B:1x1")               # a real protein, and no clash
    parse_species_spec("A_B:1x1,B-2:1x1")
    for spec in ("A:1x1,A_sd:1x1", "A:1x1,A_B:1x1,B_C:1x1,C:1x1", "A_in_hetero:1x1,free_A:1x1",
                 "segments:1x1,B:1x1"):
        with pytest.raises(ValueError, match="cannot be told apart"):
            parse_species_spec(spec)
    with pytest.raises(ValueError, match="cannot be told apart"):
        check_species_names(["A", "A_sd"])


def test_a_cache_written_before_the_check_cannot_bypass_it():
    from oligomer_analysis import species
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)])
    cache.meta["species"] = [dict(name="segments", beads=1, count=2)]
    with pytest.raises(ValueError, match="cannot be told apart"):
        species.SpeciesMap.from_cache(cache)
    with pytest.raises(ValueError, match="cannot be told apart"):
        species.SpeciesMap(names=["A", "A_sd"], seg_species=np.array([0, 1]))


def test_a_descriptor_cannot_be_replaced_by_a_species_column():
    from oligomer_analysis import compare
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)])
    with pytest.raises(ValueError, match="collide"):
        compare.summarize_cache(cache, species_spec="A:1x1,B:1x1", descriptors={"K_A": "salt"},
                                include_lineage=False)
    row = compare.summarize_cache(cache, species_spec="A:1x1,B:1x1", descriptors={"cond_salt": "150 mM"},
                                  include_lineage=False)
    assert row["cond_salt"] == "150 mM"


def test_the_report_describes_the_contact_rule_of_its_own_cache(tmp_path):
    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 5], [5, 0]], dtype=np.int32)])
    cache.meta.update(contact_mode="min_atom", cutoff_contact=4.5, engine="mdanalysis-2.9")
    out = tmp_path / "r.html"
    oa.generate_html_report(cache, out, verbose=False)
    html = out.read_text(encoding="utf-8")
    assert "closest atoms" in html, "a closest-atom cache was described as residue centres"
    assert "centre of geometry (COG)" not in html
    assert "not this package's CoAnaPure engine" in html


def test_the_regeneration_command_carries_every_setting(tmp_path):
    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 5], [5, 0]], dtype=np.int32)] * 3)
    out = tmp_path / "r.html"
    oa.generate_html_report(cache, out, inter_thresh=4, verbose=False,
                            target_config=oa.TargetStateConfig(min_size=6, min_duration=2,
                                                               min_contribution=0.6),
                            calibration={"time_per_frame": 0.5, "time_unit": "ns"})
    html = out.read_text(encoding="utf-8")
    for part in ("--inter-thresh 4", "--min-size 6", "--min-duration 2", "--min-contribution 0.6",
                 "--time-per-frame 0.5"):
        assert part in html, f"the command cannot reproduce the report without {part}"
    assert "stage_b" in html, "the Stage B settings are not in the reproducibility section"


def test_the_pathway_heatmap_takes_its_documented_minimum_input():
    import pandas as pd

    from oligomer_analysis.heatmaps import plot_pathway_presence_heatmap_safe

    df = pd.DataFrame({"label": ["L1"] * 3, "frame": [0, 1, 100000], "size": [2, 3, 4]})
    assert plot_pathway_presence_heatmap_safe(df, show=False)[0] is not None
    df2 = df.assign(display_label=["oli1"] * 3)
    assert plot_pathway_presence_heatmap_safe(df2, show=False)[0] is not None
    plt.close("all")


def test_the_whole_system_figure_counts_at_the_threshold_it_was_built_with():
    """No caller has to remember the threshold for the panels to agree."""
    import oligomer_analysis as oa
    from oligomer_analysis import lineage_plots
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)] * 4)
    result = oa.build_lineages_from_cache(cache, inter_thresh=4, cluster_min_size=2)
    assert result.inter_thresh == 4, "the result does not remember its own edge rule"
    _fig, _axes, df = lineage_plots.plot_whole_system_background(cache, result, show_legend=False)
    assert list(df["n_clusters"]) == [0, 0, 0, 0]
    assert list(df["n_bound_monomers"]) == [0, 0, 0, 0], "the panels disagree about the same frame"
    plt.close("all")


# --------------------------------------------------------------------------- #
# What a sixth review found
# --------------------------------------------------------------------------- #

def test_an_irregular_record_is_not_given_an_invented_interval():
    """The staircase closes at the next analysed frame, or not at all."""
    # A record that began after the first analysed frame and ended before the
    # last: its whole life was watched.
    assert monitor._closing_step(np.array([0, 5, 10]), np.array([5])) == (5, True)
    assert monitor._closing_step(np.array([0, 1, 100, 101]), np.array([1, 100])) == (1, True)
    assert monitor._closing_step(np.array([0, 1, 100]), np.array([0, 1, 100])) == (0, False), \
        "a record that ends with the trajectory was closed with the last gap"


def test_a_repeated_frame_is_not_a_time_step():
    """A cache with two copies of one frame has no single physical lag."""
    assert monitor._trajectory_step([0, 0, 5]) is None, "elapsed time zero was read as a stride"
    assert monitor._trajectory_step([10, 5, 0]) is None, "frames out of order were read as a stride"
    assert monitor._trajectory_step([0, 5, 10]) == 5


def test_an_infinite_cell_does_not_flatten_the_network():
    """However an unmeasurable cell is written, the nodes keep their areas."""
    base = np.zeros((4, 4))
    base[1, 2] = base[3, 2] = 1
    for bad in (np.inf, np.nan):
        M = base.copy()
        M[1, 3] = bad
        assert monitor._row_normalised(M) is False
        assert list(monitor._node_mass(M, np.array([1, 2, 3]), "total")) == [1.0, 2.0, 1.0]


def test_a_report_survives_the_settings_its_own_api_accepts(tmp_path):
    """The analysis is done by then: nothing may be lost writing the metadata."""
    import oligomer_analysis as oa
    from oligomer_analysis import species
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 5], [5, 0]], dtype=np.int32)] * 3)
    out = tmp_path / "r.html"
    oa.generate_html_report(cache, out, verbose=False,
                            lineage_kwargs={"species_map": species.SpeciesMap.from_spec("A:1x1,B:1x1"),
                                            "overlap_min": np.int64(1)})
    assert out.exists() and "species_map" in out.read_text(encoding="utf-8")


def test_two_reports_with_different_fates_record_different_settings(tmp_path):
    import re

    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    # A fixture whose fates really do change with this threshold: a dimer, a
    # frame in which it is gone, then a tetramer holding one of its two chains,
    # so the earlier lineage contributes half. The old fixture was a permanent
    # dimer, whose single lineage was off-pathway either way, and the test
    # proved only that two numbers printed differently.
    def _cmap(groups, n=5):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    cache = cache_from_cmaps([_cmap([{0, 1}]), _cmap([]), _cmap([{0, 2, 3, 4}]), _cmap([{0, 2, 3, 4}])])
    fates = []
    blocks = []
    for off in (0.30, 0.55):
        out = tmp_path / f"r{off}.html"
        config = oa.TargetStateConfig(min_size=4, min_duration=2, min_contribution=0.7,
                                      off_path_contribution_threshold=off)
        result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2,
                                              target_config=config)
        fates.append(sorted(oa.lineage_summary_dataframe(result)["classification"]))
        oa.generate_html_report(cache, out, verbose=False, target_config=config)
        # The settings block is HTML-escaped in the page.
        found = re.search(r"off_path_contribution_threshold&quot;: ([0-9.]+)",
                          out.read_text(encoding="utf-8"))
        assert found, "the off-pathway threshold is not recorded at all"
        blocks.append(found.group(1))
    assert blocks[0] != blocks[1], "the threshold that decided the fates is not recorded"
    assert fates[0] != fates[1], \
        f"the fixture's fates do not change with the threshold: {fates}"
    # And the command the report prints must not claim to reproduce a page it
    # cannot: it names the setting no option can set.
    page = (tmp_path / "r0.55.html").read_text(encoding="utf-8")
    assert "off_path_contribution_threshold=0.55" in page, \
        "the regeneration command restores the default threshold in silence"


def test_the_regeneration_command_parses_back_to_the_settings_used():
    import shlex
    from pathlib import Path as _Path

    import oligomer_analysis as oa
    from oligomer_analysis import cli, report

    cmd = report._regenerate_command(_Path("data/one run.npz"), _Path("html/one file.html"), 2,
                                     oa.TargetStateConfig(min_size=6, min_duration=2,
                                                          min_contribution=0.6),
                                     {"time_per_frame": 0.123456789, "time_unit": "ns (sim)",
                                      "max_oligomer_size": 12},
                                     include_lineage=False, max_table_rows=2, author="A", title="B")
    args = cli._build_parser().parse_args(shlex.split(cmd, posix=True)[1:])
    assert args.cache.endswith("one run.npz") and "data" in args.cache, "the folder was dropped"
    assert args.no_lineage is True and args.max_table_rows == 2
    assert args.author == "A" and args.title == "B" and args.max_size == 12
    assert args.time_per_frame == pytest.approx(0.123456789, rel=0, abs=0), "the time step was rounded"
    assert args.time_unit == "ns (sim)" and args.min_contribution == pytest.approx(0.6)


def test_the_methods_section_does_not_claim_a_box_the_cache_lacks(tmp_path):
    from oligomer_analysis import report

    meta = {"contact_mode": "min_atom", "cutoff_contact": 4.5}
    with_box = report._contact_methods_text(meta, np.tile([80.0, 80.0, 80.0, 90.0, 90.0, 90.0], (3, 1)))
    no_box = report._contact_methods_text(meta, np.zeros((3, 6)))
    assert "periodic-boundary-safe" in with_box
    assert "without periodic images" in no_box, "a boxless cache was credited with a correction"
    assert "does not record which engine" in report._engine_methods_text("")


def test_a_coarsened_heatmap_stops_with_the_trajectory():
    from oligomer_analysis import report

    grid = report._frame_grid(np.array([0, 31, 100000]))
    assert int(grid[-1]) <= 100000, "a column was added past the last frame"
    step = report._grid_step(grid)
    assert int(grid[-1]) + step > 100000, "the last column does not contain the last frame"
    _g, _occ, _analysed, n_obs = report._size_time_grid([[frozenset({0, 1})], [], [frozenset({0, 1})]],
                                                        np.array([0, 31, 100000]), 2)
    assert int(n_obs[-1]) == 1 and int(n_obs.sum()) == 3


def test_the_heatmap_caption_says_what_a_column_holds():
    from oligomer_analysis import report

    three = [[frozenset({0, 1})]] * 3
    assert "in each analysed frame" in report._heatmap_caption(three, np.array([0, 5, 10]))
    coarse = report._heatmap_caption(three, np.array([0, 31, 100000]))
    assert "mean number of clusters" in coarse and "trajectory frames" in coarse


@pytest.fixture(scope="module")
def mixture_cache(tmp_path_factory):
    """A real two-species cache, built by the precompute command itself."""
    import subprocess
    import sys as _sys

    import oligomer_analysis as oa

    work = tmp_path_factory.mktemp("mixture")
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual" / "scripts"))
    import make_demo_system

    make_demo_system.build(work)
    subprocess.run(
        [_sys.executable, "-m", "oligomer_analysis", "precompute", "--traj",
         str(work / "demo_mixture.gro"), "--cutoff", "6.5", "--intra-exclude", "0",
         "--species", "A:8x12,B:4x6", "-o", str(work / "m.npz")],
        check=True, capture_output=True,
    )
    return oa.load_cache(str(work / "m.npz"))


def test_a_campaign_column_cannot_hold_a_condition_and_a_measurement(mixture_cache):
    from oligomer_analysis import compare
    from synthetic import cache_from_cmaps

    for name in ("on_fraction_pure", "on_fraction_hetero"):
        with pytest.raises(ValueError, match="collide"):
            compare.summarize_cache(mixture_cache, descriptors={name: "salt"})
    single = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)] * 3)
    single.meta["species"] = [dict(name="A", beads=1, count=2)]
    # Alone, this run writes no partition coefficient, so the name is free.
    assert compare.summarize_cache(single, descriptors={"K_A": "salt"},
                                   include_lineage=False)["K_A"] == "salt"
    # In a campaign whose other run has two species, it is not.
    with pytest.raises(ValueError, match="collide"):
        compare.compare_caches([single, mixture_cache], labels=["one", "two"],
                               descriptor_fn=lambda n: {"K_A": 150} if n == "one" else {},
                               include_lineage=False)


def test_a_restored_or_mutated_species_map_is_still_checked():
    import pickle

    from oligomer_analysis.species import SpeciesMap

    sm = SpeciesMap(names=["aSyn", "Ab40"], seg_species=np.array([0, 0, 1]))
    assert list(pickle.loads(pickle.dumps(sm)).names) == ["aSyn", "Ab40"]
    names = ["A", "B"]
    live = SpeciesMap(names, np.array([0, 1]))
    names[0] = "segments"
    assert list(live.names) == ["A", "B"], "the map followed a list its owner changed"
    restored = SpeciesMap.__new__(SpeciesMap)
    with pytest.raises(ValueError, match="cannot be told apart"):
        restored.__setstate__({"names": ["segments", "B"],
                               "seg_species": np.array([0, 0, 1], dtype=np.int16)})


def test_the_species_helpers_take_any_sequence():
    from oligomer_analysis import species

    assert species.species_column_clashes(iter(["A", "A_sd"])) == species.species_column_clashes(["A", "A_sd"])
    assert species.species_columns(iter(["A", "B"]), "partition") == ["n_A", "n_B", "x_A", "x_B", "K_A", "K_B"]


def test_a_column_is_described_as_the_table_it_came_from_writes_it():
    from oligomer_analysis import column_docs

    assert "partition coefficient" in column_docs.describe("K_tau", species=["tau", "B"], table="compare")
    assert "autocorrelation" in column_docs.describe("K_tau", species=["tau", "B"])
    assert column_docs.describe("n_bound_A", species=["A", "bound_A"], table="species") == \
        column_docs.describe("n_bound_A", species=["A"])
    assert column_docs.table_of_file("out/species.csv") == "species"
    assert column_docs.table_of_file("graphs/transitions.csv") == column_docs.PLAIN
    assert column_docs.table_of_file("graphs/unknown_file.csv") is None


def _split_merge_result():
    """Two oligomers that exchange chains: seg1 gives nothing to seg2."""
    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    def cmap(groups, nseg=6):
        m = np.zeros((nseg, nseg), dtype=np.int32)
        for members in groups:
            members = sorted(members)
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    cache = cache_from_cmaps([cmap([{0, 1, 2, 3}, {4, 5}]), cmap([{0, 1}, {2, 3, 4, 5}])])
    return oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)


def test_the_lineage_graphs_draw_only_the_links_the_tracker_recorded(tmp_path):
    """A split-merge shares chains between some pairs, not all of them."""
    import re

    from oligomer_analysis import lineage_plots, network
    from oligomer_analysis.lineage import ancestry_edges

    result = _split_merge_result()
    recorded = {(p, c) for p, c, _ in ancestry_edges(result)}
    assert recorded == {("seg0", "seg2"), ("seg0", "seg3"), ("seg1", "seg3")}
    _fig, ax = lineage_plots.plot_lineage_graph(result, layout="time")
    drawn = sum(1 for line in ax.lines if abs(line.get_linewidth() - 0.5) < 1e-9)
    assert drawn == 3, "the time layout drew a link between segments that share no chain"
    out = tmp_path / "g.gexf"
    network.write_lineage_gexf(result, out)
    exported = set(re.findall(r'source="(\w+)" target="(\w+)"', out.read_text(encoding="utf-8")))
    assert exported == recorded, "the exported graph has edges CoAna's own fates do not"
    plt.close("all")


def test_a_result_can_still_be_built_from_positional_arguments():
    """A new field may not take the place of one callers already pass."""
    from oligomer_analysis.models import LineageTrackingResult, TargetStateConfig

    r = LineageTrackingResult([[]], [], [], [], TargetStateConfig(), None, ["a warning"])
    assert r.warnings == ["a warning"] and r.inter_thresh is None


def test_a_campaign_reads_only_metadata_to_find_its_species(tmp_path, monkeypatch):
    """Reserving the campaign's columns may not re-read every contact map."""
    from oligomer_analysis import cache_io, compare
    from synthetic import cache_from_cmaps

    cache = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)] * 3)
    cache.meta["species"] = [dict(name="A", beads=1, count=2)]
    path = tmp_path / "c.npz"
    cache_io.save_contact_cache(cache, path, save_csv_stats=False)
    loads = []
    real = cache_io.load_cache
    # Both doors, because the campaign can reach the loader either way and
    # watching only its own name left a second read through cache_io unseen.
    spy = lambda p: (loads.append(str(p)), real(p))[1]  # noqa: E731
    monkeypatch.setattr(cache_io, "load_cache", spy)
    monkeypatch.setattr(compare, "load_cache", spy)
    compare.compare_caches([path, path], labels=["a", "b"],
                           descriptor_fn=lambda n: {"salt": 150}, include_lineage=False)
    assert len(loads) == 2, f"each run was read {len(loads) / 2:g} times"


def test_the_manuals_fate_example_is_what_the_classifier_gives():
    """Chapter 3 names settings and three fates; the code must agree."""
    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    nseg = 14

    def cmap(groups):
        m = np.zeros((nseg, nseg), dtype=np.int32)
        for members in groups:
            members = sorted(members)
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    frames = [[{0, 1}, set(range(2, min(4 + t, 8))), set(range(8, min(10 + t // 2, 12)))]
              for t in range(8)]
    cache = cache_from_cmaps([cmap(g) for g in frames])
    result = oa.build_lineages_from_cache(
        cache, inter_thresh=1, cluster_min_size=2,
        target_config=oa.TargetStateConfig(min_size=6, min_duration=2))
    assert sorted(lin.classification for lin in result.lineages) == \
        ["off-pathway", "on-pathway", "uncertain"], "the chapter's three fates"
    roots = oa.lineage.directed_fates(result)
    assert sorted(roots["fate"]) == ["on-pathway", "uncertain", "uncertain"]
    assert all(roots["born_in_first_frame"]), "the chapter says the survival analysis leaves them out"
    at_default = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    assert not any(lin.target_reached for lin in at_default.lineages), \
        "the chapter says the default target is not reached in this run"


def test_the_manual_names_the_mechanism_settings_the_code_uses():
    import inspect

    from oligomer_analysis import mechanism

    chapter = (Path(__file__).resolve().parents[1] / "docs" / "manual" / "chapters"
               / "06_example_mixture.md").read_text(encoding="utf-8")
    defaults = inspect.signature(mechanism.residence_events).parameters
    for name, shown in (("growth_min", "`growth_min` (1 chain)"),
                        ("after_window", "`after_window` (10 frames)"),
                        ("end_tolerance", "`end_tolerance` (1 frame)")):
        assert shown in chapter, f"the chapter does not name {name}"
        written = int(shown.split("(")[1].split()[0])
        assert defaults[name].default == written, f"{name} is {defaults[name].default}, not {written}"


# --------------------------------------------------------------------------- #
# A seventh review, cut short by its own usage limit, left two findings in its log
# --------------------------------------------------------------------------- #

def test_a_supplied_box_is_a_box():
    """--fallback-box gives the engine periodic images; the report must say so."""
    from oligomer_analysis import report

    meta = {"contact_mode": "min_atom", "cutoff_contact": 4.5}
    with_fallback = dict(meta, fallback_box=[100.0, 100.0, 100.0, 90.0, 90.0, 90.0])
    frames_box = np.tile([80.0, 80.0, 80.0, 90.0, 90.0, 90.0], (3, 1))
    no_box = np.zeros((3, 6))
    own = report._periodic_phrase(meta, frames_box)
    fallback = report._periodic_phrase(with_fallback, no_box)
    none_at_all = report._periodic_phrase(meta, no_box)
    assert own == "with periodic-boundary-safe unwrapping"
    assert "fallback box" in fallback and "without periodic images" not in fallback, \
        "a cache whose contacts used a supplied box was called non-periodic"
    assert "without periodic images" in none_at_all


def test_a_lifetime_is_never_negative():
    """A cache whose frames do not run forward still reports a real span."""
    import matplotlib.pyplot as _plt

    from synthetic import cache_from_cmaps

    class _Pathway:
        def __init__(self, n):
            self.start_idx, self.duration = 0, n
            self.sets = [frozenset({0, 1})] * n
            self.label = "p"

    for frames in ([10, 5, 0], [0, 5, 0], [0, 1, 100]):
        f = np.array(frames)
        cache = cache_from_cmaps([np.array([[0, 5], [5, 0]], dtype=np.int32)] * len(frames))
        cache.frames = f
        fig, ax = _plt.subplots()
        monitor._draw_panel(fig, ax, 1, cache=cache, pathway=_Pathway(len(frames)), frames=f,
                            sizes=np.full(len(frames), 2), inter_thresh=1,
                            calibration={"time_per_frame": 0.5, "time_unit": "ns"})
        said = [t.get_text() for t in ax.texts]
        assert said and not any("-" in t for t in said), f"{frames}: {said}"
        if sorted(frames) != list(frames):
            assert said[0].startswith("seen over"), f"{frames} was given a lifetime: {said}"
        _plt.close(fig)


# --------------------------------------------------------------------------- #
# An eighth review read the seventh's fixes, and the tests that let these through
# --------------------------------------------------------------------------- #

def test_a_column_means_what_the_file_it_came_from_writes():
    """`coana partition` writes the species in a column, not in column names."""
    from oligomer_analysis import column_docs as cd

    partition = cd.table_of_file("partition.csv")
    campaign = cd.table_of_file("runs.csv")
    series = cd.table_of_file("segment_series.csv")
    assert campaign == "compare" and series == "segment_states"
    summary = cd.describe("K_tau", species=["tau", "B"], table=partition)
    assert "autocorrelation" in summary, f"a species called tau rewrote the summary: {summary}"
    assert "partition coefficient" in cd.describe("K_tau", species=["tau", "B"], table=campaign)
    # A table that does not write contact columns does not describe one.
    assert "residue contacts between" in cd.describe("contacts_A_B", species=["A", "B"], table="species")
    # With the table named, the species patterns of another table never answer,
    # by name or by the regular expressions behind them.
    assert cd.describe("n_bound_A", species=["A"], table=partition) == cd.UNKNOWN
    assert cd.describe("K_A", species=["A", "B"], table="roots") == cd.UNKNOWN
    assert cd.describe("contacts_A_B", species=["A", "B"], table="partition") == cd.UNKNOWN
    assert "species A" in cd.describe("n_bound_A", species=["A"], table="species")
    # mean_x_fraction is the mean of x_fraction, not a contact channel.
    assert cd.describe("mean_exchange_fraction").startswith("mean of exchange fraction")


def test_a_campaign_reserves_the_columns_its_runs_write():
    """Not more, which refused real descriptors, and not fewer, which let one through."""
    from oligomer_analysis import compare as cmp_mod
    from synthetic import cache_from_cmaps

    def cache(species=None):
        c = cache_from_cmaps([np.array([[0, 1], [1, 0]], dtype=np.int32)] * 3)
        if species:
            c.meta["species"] = species
        return c

    one_a = [{"name": "A", "beads": 1, "count": 2}]
    one_b = [{"name": "B", "beads": 1, "count": 2}]
    mixture = [{"name": "A", "beads": 1, "count": 1}, {"name": "B", "beads": 1, "count": 1}]

    # Two pure controls write no K column at all, so K_A is a free name.
    df = cmp_mod.compare_caches([cache(one_a), cache(one_b)], labels=["a", "b"],
                                descriptor_fn=lambda n: {"K_A": 150}, include_lineage=False)
    assert list(df["K_A"]) == [150, 150]
    assert not [c for c in df.columns if c.startswith("K_") and c != "K_A"], \
        "a campaign of pure controls wrote a partition coefficient after all"

    # A single-species run does write bound_fraction_A, whatever the other runs are.
    with pytest.raises(ValueError, match="bound_fraction_A"):
        cmp_mod.compare_caches([cache(one_a), cache()], labels=["x", "y"],
                               descriptor_fn=lambda n: {"bound_fraction_A": "ctrl"} if n == "y" else {},
                               include_lineage=False)

    # An explicit spec decides the columns, as it decides the species map.
    df = cmp_mod.compare_caches([cache(mixture)], labels=["ab"], species_spec="Only:1x2",
                                descriptor_fn=lambda n: {"K_A": 150}, include_lineage=False)
    assert list(df["K_A"]) == [150]

    # A real mixture still protects its own measurement.
    with pytest.raises(ValueError, match="K_A"):
        cmp_mod.compare_caches([cache(mixture)], labels=["ab"],
                               descriptor_fn=lambda n: {"K_A": 150}, include_lineage=False)


def test_the_report_says_one_thing_about_periodic_boundaries():
    """The methods section and the run configuration table cannot disagree."""
    from oligomer_analysis import report

    meta = {"contact_mode": "min_atom", "cutoff_contact": 4.5}
    fallback = dict(meta, fallback_box=[100.0, 100.0, 100.0, 90.0, 90.0, 90.0])
    good = [80.0, 80.0, 80.0, 90.0, 90.0, 90.0]
    cases = {
        "all": (meta, np.tile(good, (4, 1))),
        "some": (meta, np.vstack([good, np.zeros((3, 6))])),
        "none": (meta, np.tile([80.0, 0.0, 0.0, 90.0, 90.0, 90.0], (4, 1))),
        "fallback": (fallback, np.zeros((4, 6))),
    }
    for expected, (m, boxes) in cases.items():
        assert report._periodic_summary(m, boxes) == expected, expected
        methods = report._periodic_phrase(m, boxes)
        config = report._periodic_config_row(m, boxes)
        methods_periodic = "with periodic-boundary-safe unwrapping" in methods
        config_periodic = not config.startswith("none")
        assert methods_periodic == config_periodic, f"{expected}: {methods!r} vs {config!r}"
        if expected == "some":
            # Both say how many frames, and neither claims the whole run.
            assert "1 of 4 frames" in methods and "1 of 4 frames" in config
    # A degenerate box is no box, as Stage A reads it.
    assert "without periodic images" in report._periodic_phrase(*cases["none"])
    assert "1 of 4 frames" in report._periodic_phrase(*cases["some"])
    # The shape matters, and nothing below tested it: precompute.valid_box asks
    # for six numbers, so three of them is not a box the engine could have used,
    # and a stored array of three columns is not one either.
    # precompute.py imports MDAnalysis, which an install without that optional
    # engine does not have, so its own rule is checked only where it exists.
    # The report's rule below is checked either way, and it is the one this
    # test is about.
    try:
        from oligomer_analysis.precompute import valid_box
    except ImportError:
        valid_box = None
    if valid_box is not None:
        assert valid_box([80.0, 80.0, 80.0]) is False
    short = dict(meta, fallback_box=[100.0, 100.0, 100.0])
    assert report._periodic_summary(short, np.zeros((4, 6))) == "none", \
        "a three-number fallback was taken for a box"
    assert report._periodic_summary(meta, np.tile(good[:3], (4, 1))) == "unknown", \
        "a three-column box array was read as a box per frame"
    assert report._valid_fallback(short) is False


def test_the_interactive_network_draws_only_recorded_links():
    """The static figures stopped inventing split-merge links; so does this one."""
    from oligomer_analysis import interactive, lineage

    result = _split_merge_result()
    recorded = {(p, c) for p, c, ev in lineage.ancestry_edges(result) if ev is not None}
    _seg, events, *_ = interactive.build_temporal_network_dataframe(result)
    drawn = set(zip(events["parent_id"], events["child_id"])) if len(events) else set()
    assert drawn == recorded, f"phantom links {sorted(drawn - recorded)}"


def test_the_regeneration_command_survives_the_strings_a_title_can_hold():
    import shlex

    from oligomer_analysis.lineage import TargetStateConfig
    from oligomer_analysis.plotting_common import PlotCalibration
    from oligomer_analysis import report

    cal = PlotCalibration(time_per_frame=0.5, time_unit="ns (sim)")
    tc = TargetStateConfig(min_size=10, min_duration=2, min_contribution=0.7)
    for title in ['a\\"b', "line1\nline2", "-foo", "cost $5 `date`", "a 'quoted' run"]:
        command = report._regenerate_command("c.npz", "out.html", 1, tc, cal, title=title)
        words = shlex.split(command, posix=True)
        assert f"--title={title}" in words, f"{title!r} came back as {words[-1]!r}"
    # A threshold no option can set is said, not silently dropped.
    split = TargetStateConfig(min_size=10, min_duration=2, min_contribution=0.7,
                              on_path_contribution_threshold=0.5)
    text = report._regenerate_command("c.npz", "o.html", 1, split, cal)
    assert "on_path_contribution_threshold=0.5" in text, text


def test_a_gap_nobody_analysed_is_not_a_lifetime():
    """An oligomer seen at frames 0 and 1 did not live to frame 100."""
    from oligomer_analysis.monitor import _closing_step

    assert _closing_step(np.array([0, 5, 10]), np.array([5])) == (5, True)
    assert _closing_step(np.array([0, 1, 100, 101]), np.array([1, 100])) == (1, True)
    step, closed = _closing_step(np.array([0, 1, 100]), np.array([0, 1]))
    assert (step, closed) == (1, False), "the 99-frame gap was drawn as life"
    assert _closing_step(np.array([0, 1, 100]), np.array([1]))[1] is False


def test_a_wide_table_in_the_manual_hides_the_build_directory():
    import sys as _sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual"))
    import build as manual_build

    assert "_pagescan" in manual_build.BUILD_CONTENTS
    row = manual_build._csv_as_table.__doc__
    assert row  # the helper exists; its behaviour is checked below
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "wide.csv"
        path.write_text("label,where,note\nr1," + str(Path(tmp) / "growth.npz") + ",a|b\n",
                        encoding="utf-8")
        text = manual_build._csv_as_table(path, "out/wide.csv", 4,
                                          rewrite=lambda t: str(t).replace(tmp, "out"))
        assert tmp.split("\\")[-1] not in text, "the build directory reached the page"
        assert "a\\|b" in text, "a pipe in a cell was left to break the column"


def test_a_pickle_without_slots_keeps_its_fields():
    from oligomer_analysis.species import SpeciesMap

    restored = SpeciesMap.__new__(SpeciesMap)
    restored.__setstate__(({"names": ["A", "B"],
                            "seg_species": np.array([0, 1], dtype=np.int16)}, None))
    assert list(restored.names) == ["A", "B"]
    # The names alone are not the map: without this the fields could vanish.
    assert list(restored.seg_species) == [0, 1]
    assert list(restored.counts()) == [1, 1]
    assert restored.nseg == 2


# --------------------------------------------------------------------------- #
# Parts of this release the reviews found untested
# --------------------------------------------------------------------------- #

def test_the_page_scan_sees_ink_in_the_margin(tmp_path):
    """The check that catches a table typeset off the paper is itself checked."""
    import shutil as _shutil

    import matplotlib.pyplot as _plt

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual"))
    import build as manual_build

    if _shutil.which("pdftoppm") is None:
        pytest.skip("pdftoppm is not on PATH")

    def page(text_x):
        fig = _plt.figure(figsize=(4, 3))
        fig.text(text_x, 0.5, "wide", fontsize=14)
        path = tmp_path / f"page_{text_x}.pdf"
        fig.savefig(path)
        _plt.close(fig)
        return path

    manual_build.check_page_bounds(page(0.4), margin_pt=12.0)  # nothing in the margin
    with pytest.raises(RuntimeError, match="typeset into the page margin"):
        manual_build.check_page_bounds(page(0.92), margin_pt=12.0)
    assert not list(tmp_path.glob("_pagescan")), "the scan left its folder behind"


def test_a_rewritten_table_is_still_recorded(tmp_path):
    """A --keep rebuild writing the same number of bytes must not lose a table."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual"))
    import build as manual_build

    import os as _os

    run = manual_build.Runner.__new__(manual_build.Runner)
    run.out = tmp_path
    run.produced = {}
    table = tmp_path / "t.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    stamp = table.stat().st_mtime_ns
    before = run._tables()
    # Same length, same timestamp: only the contents give it away.
    table.write_text("a,b\n3,4\n", encoding="utf-8")
    _os.utime(table, ns=(stamp, stamp))
    run._record_products("second run", before)
    assert run.produced.get(table) == "second run", "a rewritten table vanished from the reference"


def test_the_msd_axis_follows_the_cache_not_the_record():
    """A strided cache's lag axis is in trajectory frames, a mixed one has none."""
    import matplotlib.pyplot as _plt

    from synthetic import cache_from_cmaps

    class _Pathway:
        def __init__(self, n):
            self.start_idx, self.duration = 0, n
            self.sets = [frozenset({0, 1})] * n
            self.sizes = np.full(n, 2)
            self.label = "p"

    for frames, expect_time in ((np.arange(0, 60, 5), True), (np.array([0, 1, 50, 90, 140]), False)):
        cache = cache_from_cmaps([np.array([[0, 5], [5, 0]], dtype=np.int32)] * len(frames))
        cache.frames = frames
        # A drifting pair, so the displacement is not identically zero.
        cache.seg_centers = np.stack([np.arange(len(frames), dtype=float)] * 3, axis=1)[:, None, :]
        cache.seg_centers = np.repeat(cache.seg_centers, 2, axis=1)
        fig, ax = _plt.subplots()
        monitor._draw_panel(fig, ax, 8, cache=cache, pathway=_Pathway(len(frames)), frames=frames,
                            sizes=np.full(len(frames), 2), inter_thresh=1, msd_max_lag=3,
                            calibration={"time_per_frame": 2.0, "time_unit": "ns"})
        label = ax.get_xlabel().lower()
        assert ("ns" in label) == expect_time, f"{frames[:3]}...: {label!r}"
        if expect_time:
            # One analysed step is five trajectory frames, so ten ns, not two.
            xs = [l.get_xdata() for l in ax.lines if len(l.get_xdata()) > 1]
            assert xs and max(x[1] for x in xs) == pytest.approx(10.0)
        _plt.close(fig)


# --------------------------------------------------------------------------- #
# A ninth review, on the eighth's fixes
# --------------------------------------------------------------------------- #

def test_a_record_alive_at_the_end_has_no_measured_lifetime():
    """Right-censored is a lower bound, on a regular cache as on an irregular one."""
    import matplotlib.pyplot as _plt

    from oligomer_analysis.monitor import _closing_step
    from synthetic import cache_from_cmaps

    assert _closing_step(np.arange(40), np.arange(10, 30)) == (1, True)
    assert _closing_step(np.arange(40), np.arange(10, 40)) == (0, False), \
        "an oligomer still there in the last frame was given a lifetime"
    assert _closing_step(np.array([0, 1, 100]), np.array([1, 0])) == (0, False)
    assert _closing_step(np.array([0, 1, 100]), np.array([1, 1])) == (0, False)

    class _Pathway:
        def __init__(self, n):
            self.start_idx, self.duration = 0, n
            self.sets = [frozenset({0, 1})] * n
            self.label = "p"

    frames = np.arange(20)
    cache = cache_from_cmaps([np.array([[0, 5], [5, 0]], dtype=np.int32)] * len(frames))
    cache.frames = frames
    fig, ax = _plt.subplots()
    monitor._draw_panel(fig, ax, 1, cache=cache, pathway=_Pathway(len(frames)), frames=frames,
                        sizes=np.full(len(frames), 2), inter_thresh=1,
                        calibration={"time_per_frame": 0.5, "time_unit": "ns"})
    said = [t.get_text() for t in ax.texts]
    assert said and said[0].startswith("seen over"), said
    drawn = max(max(line.get_xdata()) for line in ax.lines if len(line.get_xdata()))
    assert drawn <= 19 * 0.5 + 1e-9, "the staircase was drawn past the end of the run"
    _plt.close(fig)


def test_a_bar_stops_where_the_next_analysed_frame_begins():
    """On an irregular cache a segment must not cover its own child."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import lineage_plots
    from synthetic import cache_from_cmaps

    def cmap(groups, nseg=4):
        m = np.zeros((nseg, nseg), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    cache = cache_from_cmaps([cmap([{0, 1}]), cmap([{0, 1}, {2, 3}]), cmap([{0, 1, 2, 3}])])
    cache.frames = np.array([0, 10, 11], dtype=np.int32)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    n_segments = len(result.segments)
    assert n_segments >= 3, "the fixture lost its segments"
    _fig, ax = lineage_plots.plot_lineage_graph(result, layout="time")
    bars = [line for line in ax.lines if abs(line.get_linewidth() - 0.5) >= 1e-9]
    connectors = [line for line in ax.lines if abs(line.get_linewidth() - 0.5) < 1e-9]
    # Without these the test passed against a figure with nothing drawn in it.
    assert len(bars) >= n_segments, f"{len(bars)} bars for {n_segments} segments"
    assert connectors, "the merge drew no connector"
    for line in bars + connectors:
        xs = [float(v) for v in line.get_xdata()]
        assert max(xs) <= 11.0, f"drawn past the last analysed frame: {xs}"
    for line in connectors:
        xs = [float(v) for v in line.get_xdata()]
        assert xs[0] <= xs[1], f"a connector runs backwards in time: {xs}"
    _plt.close("all")
    # The fate figure closes its segments the same way.
    _fig, ax = lineage_plots.plot_lineage_fate(result)
    drawn = [line for line in ax.lines if len(line.get_xdata())]
    assert len(drawn) >= n_segments, f"the fate figure drew {len(drawn)} of {n_segments} segments"
    for line in drawn:
        xs = [float(v) for v in line.get_xdata()]
        assert max(xs) <= 11.0, f"the fate figure drew past the run: {xs}"
    _plt.close("all")


def test_the_regeneration_command_keeps_every_backslash(tmp_path):
    """A Windows path and a leading dash have to come back unchanged."""
    import shlex

    from oligomer_analysis import cli, report
    from oligomer_analysis.lineage import TargetStateConfig
    from oligomer_analysis.plotting_common import PlotCalibration

    tc = TargetStateConfig(min_size=10, min_duration=2, min_contribution=0.7)
    cases = [("c.npz", "out.html", "a\\b", "ns"),
             ("C:\\Users\\alice\\growth.npz", "C:\\Users\\alice\\out.html", None, "ns"),
             ("c.npz", "-out.html", None, "ns"),
             ("c.npz", "out.html", None, "-ns"),
             ("-weird.npz", "out.html", None, "ns")]
    for cache_path, out_html, title, unit in cases:
        command = report._regenerate_command(
            cache_path, out_html, 1, tc,
            PlotCalibration(time_per_frame=0.5, time_unit=unit), title=title)
        parsed = cli._build_parser().parse_args(shlex.split(command, posix=True)[1:])
        assert (parsed.cache, parsed.out, parsed.title, parsed.time_unit) == \
               (cache_path, out_html, title, unit), command


def test_a_keep_rebuild_still_records_its_tables(tmp_path):
    """Deterministic commands write the same bytes again, and still wrote them."""
    import os as _os

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual"))
    import build as manual_build

    run = manual_build.Runner.__new__(manual_build.Runner)
    run.out = tmp_path
    run.produced = {}
    table = tmp_path / "t.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    # A file left by an earlier build, which this one writes again, identically.
    old_time = table.stat().st_mtime_ns - 60_000_000_000
    _os.utime(table, ns=(old_time, old_time))
    before = run._tables()
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    run._record_products("the rebuild", before)
    assert run.produced.get(table) == "the rebuild", \
        "a --keep rebuild lost the table from the column reference"
    # And the stamp must not be read from a clock this process keeps.
    import inspect

    source = inspect.getsource(manual_build.Runner._record_products)
    assert "time_ns" not in source, "two clocks of different resolution are being compared"


# --------------------------------------------------------------------------- #
# A tenth review, on the ninth's fixes
# --------------------------------------------------------------------------- #

def test_a_segment_seen_once_at_the_end_is_still_drawn():
    """A zero-length line renders nothing, so such a segment needs a mark."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import lineage_plots
    from synthetic import cache_from_cmaps

    def cmap(groups, nseg=4):
        m = np.zeros((nseg, nseg), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    cache = cache_from_cmaps([cmap([]), cmap([{0, 1}])])
    cache.frames = np.array([0, 11], dtype=np.int32)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    drawn = {
        "lineage graph": lineage_plots.plot_lineage_graph(
            result, layout="time", show_labels=False, show_legend=False)[0],
        "fate figure": lineage_plots.plot_lineage_fate(result, show_legend=False)[0],
    }
    for what, figure in drawn.items():
        # Everything but the segments themselves is turned off, so the pixels
        # counted are the oligomer's own.
        figure.axes[0].axis("off")
        figure.canvas.draw()
        rgba = np.asarray(figure.canvas.buffer_rgba())
        ink = int(np.sum(np.any(rgba[:, :, :3] < 250, axis=2)))
        assert ink > 0, f"{what}: an oligomer born in the last frame is invisible"
        _plt.close(figure)


def test_an_empty_frame_is_a_frame_the_analysis_looked_at():
    """A segment that dissolved is drawn to its death, and no further."""
    import oligomer_analysis as oa
    from oligomer_analysis import lineage_plots
    from synthetic import cache_from_cmaps

    def cmap(groups, nseg=4):
        m = np.zeros((nseg, nseg), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    # One dimer for five frames, then nothing for fifteen.
    cache = cache_from_cmaps([cmap([{0, 1}])] * 5 + [cmap([])] * 15)
    cache.frames = np.arange(20, dtype=np.int32)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    analysed = lineage_plots._analysed_frames(result)
    end = lineage_plots._segment_end(result.segments[0], lineage_plots._global_step(result), analysed)
    assert end == 5.0, f"the segment stopped short of the frame it died in: {end}"

    # A dimer in frame 0, gone, and another pair much later.
    cache = cache_from_cmaps([cmap([{0, 1}])] + [cmap([])] * 9 + [cmap([{2, 3}]), cmap([{2, 3}])])
    cache.frames = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20], dtype=np.int32)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    analysed = lineage_plots._analysed_frames(result)
    step = lineage_plots._global_step(result)
    first = next(s for s in result.segments if list(s.frames) == [0])
    assert lineage_plots._segment_end(first, step, analysed) == 1.0, \
        "a dissolved segment was drawn across the frames it was absent from"


def test_one_observation_is_not_a_span():
    """A record seen once before a gap has no duration to draw."""
    import matplotlib.pyplot as _plt

    from oligomer_analysis.monitor import _closing_step
    from synthetic import cache_from_cmaps

    assert _closing_step(np.array([0, 1, 100]), np.array([1])) == (0, False)

    class _Pathway:
        start_idx, duration, label = 1, 1, "p"
        sets = [frozenset({0, 1})]

    empty = np.zeros((4, 4), dtype=np.int32)
    pair = empty.copy()
    pair[0, 1] = pair[1, 0] = 5
    cache = cache_from_cmaps([empty, pair, empty])
    cache.frames = np.array([0, 1, 100], dtype=np.int32)
    fig, ax = _plt.subplots()
    monitor._draw_panel(fig, ax, 1, cache=cache, pathway=_Pathway(), frames=np.array([1]),
                        sizes=np.array([2]), inter_thresh=1,
                        calibration={"time_per_frame": 0.5, "time_unit": "ns"})
    assert [t.get_text() for t in ax.texts] == ["seen in one frame"]
    for line in ax.lines:
        xs = [float(v) for v in line.get_xdata()]
        assert max(xs) <= 0.5 + 1e-9, f"drawn into the unanalysed gap: {xs}"
    _plt.close(fig)


def test_the_command_names_every_setting_no_option_can_set():
    import oligomer_analysis as oa
    from oligomer_analysis import report

    plain = oa.TargetStateConfig(min_size=10, min_duration=2, min_contribution=0.7)
    assert len(report._regenerate_command("c.npz", "o.html", 1, plain, {}).splitlines()) == 1

    off = oa.TargetStateConfig(min_size=10, min_duration=2, min_contribution=0.7,
                               off_path_contribution_threshold=0.55)
    said = report._regenerate_command("c.npz", "o.html", 1, off, {})
    assert "off_path_contribution_threshold=0.55" in said

    with_kwargs = report._regenerate_command("c.npz", "o.html", 1, plain, {},
                                             lineage_kwargs={"union_cover_min": 0.6})
    assert "union_cover_min=0.6" in with_kwargs, with_kwargs


def test_the_gallery_draws_each_run_with_its_own_captions(tmp_path):
    """Two runs in one process must not share the first one's caption text."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual" / "scripts"))
    import make_gallery

    import matplotlib.pyplot as _plt

    snapshot = dict(make_gallery.CAPTIONS)
    first, second = {}, {}
    fig = _plt.figure(figsize=(3, 2))
    make_gallery._save(fig, tmp_path / "a.png", 100, "alpha_whole_system", first, strict=False,
                       captions={**snapshot, "alpha_whole_system": "the first run"})
    fig = _plt.figure(figsize=(3, 2))
    make_gallery._save(fig, tmp_path / "b.png", 100, "alpha_whole_system", second, strict=False,
                       captions={**snapshot, "alpha_whole_system": "the second run"})
    assert first["alpha_whole_system"]["caption"] == "the first run"
    assert second["alpha_whole_system"]["caption"] == "the second run"
    assert dict(make_gallery.CAPTIONS) == snapshot, "a draw rewrote the shared caption table"
    # Reading the source only proved the line exists. Draw two real galleries:
    # with the shared table filled in place, the second described the first.
    from synthetic import cache_from_cmaps, write_cache_npz

    def _cmap(groups, n=10):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            members = sorted(group)
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    frames = ([_cmap([{0, 1}])] * 4 + [_cmap([{0, 1, 2}])] * 4
              + [_cmap([{0, 1, 2, 3}, {5, 6}])] * 4 + [_cmap([{0, 1, 2, 3, 4, 5, 6}])] * 8)
    write_cache_npz(tmp_path / "mini.npz", cache_from_cmaps(frames))
    before = dict(make_gallery.CAPTIONS)
    one = make_gallery.draw_all(tmp_path / "mini.npz", tmp_path / "g1", 60, None)
    two = make_gallery.draw_all(tmp_path / "mini.npz", tmp_path / "g2", 60, None)
    assert one and two, "the gallery drew nothing"
    assert all("caption" in entry for entry in one.values())
    assert dict(make_gallery.CAPTIONS) == before, \
        "draw_all rewrote the shared caption table, so the next run inherits this one's text"
    # A run with nothing long enough to follow skips its dashboard and says so.
    source = inspect.getsource(make_gallery.draw_all)
    assert "alpha_dashboard: skipped" in source and "if real_finished:" in source


def test_an_assembly_already_there_at_the_first_frame_has_no_measured_lifetime():
    """Left censoring: its age is unknown, however it ends."""
    import matplotlib.pyplot as _plt

    from oligomer_analysis.monitor import _closing_step
    from synthetic import cache_from_cmaps

    # Present from the first analysed frame, gone by the last: the end is
    # observed, the beginning is not, so the span is a lower bound.
    assert _closing_step(np.arange(5), np.arange(3)) == (1, False)
    # The same record, seen from one frame later, is measured.
    assert _closing_step(np.arange(5), np.arange(1, 3)) == (1, True)

    class _Pathway:
        start_idx, duration, label = 0, 3, "p"
        sets = [frozenset({0, 1})] * 3

    pair = np.zeros((4, 4), dtype=np.int32)
    pair[0, 1] = pair[1, 0] = 5
    empty = np.zeros((4, 4), dtype=np.int32)
    cache = cache_from_cmaps([pair, pair, pair, empty, empty])
    fig, ax = _plt.subplots()
    monitor._draw_panel(fig, ax, 1, cache=cache, pathway=_Pathway(), frames=np.arange(3),
                        sizes=np.full(3, 2), inter_thresh=1,
                        calibration={"time_per_frame": 0.5, "time_unit": "ns"})
    said = " ".join(t.get_text() for t in ax.texts)
    assert "lifetime" not in said, f"a lower bound was called a lifetime: {said!r}"
    assert "seen over" in said, said
    _plt.close(fig)


def test_the_dense_phase_panel_counts_what_its_label_says():
    """The n in each tick label is segments, as the caption claims."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import llps, publication_figures
    from synthetic import cache_from_cmaps

    def _cmap(groups, n=6):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    # Two populations far apart in the box: one crowded, one on its own, so a
    # panel that flattens every segment to the same fraction is visible here.
    frames = ([_cmap([{0, 1, 2, 3, 4, 5}, {6, 7}], 8)] * 2
              + [_cmap([{0, 1, 2}, {3, 4, 5}, {6, 7}], 8)] * 2
              + [_cmap([{0, 1, 2, 3, 4, 5}, {6, 7}], 8)] * 2)
    cache = cache_from_cmaps(frames)
    centres = np.zeros((len(frames), 8, 3), dtype=np.float32)
    centres[:, :6] = np.array([[10, 10, 10], [11, 10, 10], [10, 11, 10],
                               [11, 11, 10], [10, 10, 11], [11, 10, 11]], dtype=np.float32)
    centres[:, 6] = [60, 60, 60]
    centres[:, 7] = [61, 60, 60]
    cache.seg_centers = centres
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    fig, _axes, _series, _info = publication_figures.figure_llps_coupling(cache, result)
    # The counts come from the per-segment table, not from the figure's own
    # return value, which is the dense-phase time series.
    per_segment = llps.lineage_dense_phase_table(cache, result)
    fate = {lin.lineage_id: lin.classification for lin in result.lineages}
    expected = {"on-pathway": 0, "off-pathway": 0, "uncertain": 0}
    for _i, row in per_segment.iterrows():
        if np.isfinite(float(row["mean_dense_fraction_of_members"])):
            expected[fate.get(row["lineage_id"], "uncertain")] += 1
    counted = {}
    for ax in fig.axes:
        for label in ax.get_xticklabels():
            text = label.get_text()
            if "n =" in text:
                head, _, tail = text.partition("(n =")
                counted[head.strip().lower()] = int("".join(c for c in tail if c.isdigit()) or 0)
    assert counted, "the panel lost the counts its caption promises"
    assert len(per_segment) > len(result.lineages), \
        "the fixture cannot tell segments from lineages"
    for name, shown in counted.items():
        assert shown == expected[name], \
            f"{name}: the label says {shown} segments, the table holds {expected[name]}"
    # The counts alone did not notice a panel drawing one flat value for every
    # segment, so compare the points themselves with the table they came from.
    drawn = sorted(round(float(y), 9)
                   for ax in fig.axes for coll in ax.collections
                   for _x, y in coll.get_offsets())
    wanted = sorted(round(float(v), 9)
                    for v in per_segment["mean_dense_fraction_of_members"]
                    if np.isfinite(float(v)))
    assert drawn == wanted, f"the panel draws {drawn}, the table holds {wanted}"
    assert len(set(wanted)) > 1, "the fixture cannot tell a flattened panel from a true one"
    _plt.close(fig)


def test_the_hotspot_figure_draws_the_values_it_ranked():
    """Both classes appear, and the bars are the table's own numbers."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import publication_figures
    from synthetic import cache_from_cmaps

    def _cmap(groups, n=6):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    # One growing assembly and one dimer that never joins it.
    frames = [_cmap([{0, 1}, {4, 5}]), _cmap([{0, 1, 2}, {4, 5}]), _cmap([{0, 1, 2, 3}, {4, 5}]),
              _cmap([{0, 1, 2, 3}, {4, 5}])]
    cache = cache_from_cmaps(frames)
    result = oa.build_lineages_from_cache(
        cache, inter_thresh=1, cluster_min_size=2,
        target_config=oa.TargetStateConfig(min_size=4, min_duration=2, min_contribution=0.5))
    fig, ax, table = publication_figures.figure_contact_hotspots(cache, result, inter_thresh=1, top_n=10)
    assert not table.empty, "this fixture is supposed to rank contacts; nothing was ranked"
    if True:
        drawn = [float(p.get_width()) for p in ax.patches]
        column = ("log2_enrichment_on_vs_off" if table.attrs.get("comparable", True)
                  else ("on_frequency" if "on-pathway" in (table.attrs.get("fate_classes") or [])
                        else "off_frequency"))
        expected = [float(v) for v in table[column]][::-1]
        assert len(drawn) == len(expected), f"{len(drawn)} bars for {len(expected)} rows"
        for got, want in zip(drawn, expected):
            assert abs(got - want) < 1e-9, f"a bar shows {got}, the table says {want}"
        if table.attrs.get("comparable", True):
            assert min(expected) < 0 < max(expected), \
                "a run with both fate classes drew bars in one direction only"
        assert "enrichment" in ax.get_xlabel().lower()
    _plt.close(fig)


def test_an_enrichment_needs_something_to_compare_with():
    """One fate class only: no ratio, and the figure says which class it drew."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import publication_figures
    from synthetic import cache_from_cmaps

    pair = np.zeros((4, 4), dtype=np.int32)
    pair[0, 1] = pair[1, 0] = 5
    cache = cache_from_cmaps([pair] * 5)
    result = oa.build_lineages_from_cache(
        cache, inter_thresh=1, cluster_min_size=2,
        target_config=oa.TargetStateConfig(min_size=2, min_duration=2, min_contribution=0.5))
    classes = set(oa.lineage_summary_dataframe(result)["classification"])
    assert classes == {"on-pathway"}, classes
    fig, ax, table = publication_figures.figure_contact_hotspots(cache, result, inter_thresh=1, top_n=10)
    assert not table.empty
    assert table.attrs.get("comparable") is False
    assert all(not np.isfinite(v) for v in table["log2_enrichment_on_vs_off"]), \
        "an enrichment was computed with nothing to compare against"
    assert "no off-pathway" in ax.get_xlabel(), ax.get_xlabel()
    _plt.close(fig)


def test_a_column_description_is_checked_against_the_table_it_came_from():
    """A recognised but wrong description must not satisfy the check."""
    from oligomer_analysis import column_docs

    # root_routes.csv writes no species column, so a species reading of one of
    # its names is wrong even though it is a description.
    assert column_docs.table_of_file("root_routes.csv") == column_docs.PLAIN
    for name in ("root_match_stride.csv", "root_match_thresh.csv"):
        assert column_docs.table_of_file(name) == column_docs.PLAIN, name
    said = column_docs.describe("n_tau_at_birth", species=["tau"],
                                table=column_docs.table_of_file("root_routes.csv"))
    assert "species tau" not in said, said
    # And the incidence table's survival is not "still alive".
    survival = column_docs.describe("survival", table=column_docs.PLAIN)
    assert "risk set" in survival and "time_to_target" in survival, survival


def test_a_threshold_of_zero_is_a_threshold():
    """`or` read 0.0 as unset and made the rule stricter instead of looser."""
    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    def _cmap(groups, n=5):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    cache = cache_from_cmaps([_cmap([{0, 1}]), _cmap([]), _cmap([{0, 2, 3, 4}]), _cmap([{0, 2, 3, 4}])])
    fates = {}
    for on in (0.0, 0.3):
        result = oa.build_lineages_from_cache(
            cache, inter_thresh=1, cluster_min_size=2,
            target_config=oa.TargetStateConfig(min_size=4, min_duration=2, min_contribution=0.7,
                                               on_path_contribution_threshold=on))
        summary = oa.lineage_summary_dataframe(result)
        fates[on] = dict(zip(summary["contribution_score"].round(2), summary["classification"]))
    # Everything counts at zero, so nothing it classified at 0.3 may be stricter.
    assert fates[0.0][0.5] == "on-pathway", \
        f"a threshold of 0.0 was replaced by min_contribution: {fates[0.0]}"


def test_a_calibrated_axis_keeps_the_oligomers_inside_it():
    """The jitter must not push a segment out of the figure."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import lineage_plots
    from oligomer_analysis.plotting_common import PlotCalibration
    from synthetic import cache_from_cmaps

    pair = np.zeros((4, 4), dtype=np.int32)
    pair[0, 1] = pair[1, 0] = 5
    cache = cache_from_cmaps([pair] * 3)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    for limit in (2, 4):
        fig, ax = lineage_plots.plot_lineage_graph(
            result, layout="time", calibration=PlotCalibration(max_oligomer_size=limit))
        low, high = ax.get_ylim()
        drawn = [float(v) for line in ax.lines for v in line.get_ydata()]
        assert drawn, "nothing was drawn"
        assert min(drawn) >= low - 1e-9 and max(drawn) <= high + 1e-9, \
            f"max_oligomer_size={limit}: drew at {max(drawn)} outside ({low}, {high})"
        # Clamping must not move a segment to a size it never had: the jitter
        # is small, so every drawn value stays near the real size of 2.
        assert all(abs(v - 2.0) < 0.75 for v in drawn), \
            f"max_oligomer_size={limit}: a dimer was drawn at {sorted(set(drawn))}"
        _plt.close(fig)


def test_an_event_marker_sits_at_the_frame_it_happened_in():
    """One event, one time, however many links it made."""
    import oligomer_analysis as oa
    from oligomer_analysis import interactive
    from synthetic import cache_from_cmaps

    def _cmap(groups, n=6):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    # Two dimers of different ages merge, so the two links of one event would
    # otherwise land at two different midpoints.
    frames = ([_cmap([{0, 1}])] * 6 + [_cmap([{0, 1}, {2, 3}])] * 2
              + [_cmap([{0, 1, 2, 3}])] * 3)
    cache = cache_from_cmaps(frames)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    _segments, events, *_rest = interactive.build_temporal_network_dataframe(result)
    assert len(events) >= 2, f"the fixture made {len(events)} links"
    by_event = {}
    for _i, row in events.iterrows():
        by_event.setdefault(int(row["frame_number"]), set()).add(round(float(row["xm"]), 6))
    assert max(len(places) for places in by_event.values()) == 1, \
        f"one event was drawn at several times: { {k: sorted(v) for k, v in by_event.items()} }"
    for frame, places in by_event.items():
        assert places == {float(frame)}, f"event at frame {frame} drawn at {sorted(places)}"


def test_the_system_panel_counts_the_oligomers_the_tracker_kept():
    """A run tracked from trimers upwards does not claim to count dimers."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import lineage_plots
    from synthetic import cache_from_cmaps

    pair = np.zeros((4, 4), dtype=np.int32)
    pair[0, 1] = pair[1, 0] = 5
    cache = cache_from_cmaps([pair] * 3)
    for minimum, expected in ((2, 1), (3, 0)):
        result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=minimum)
        assert result.cluster_min_size == minimum, "the result does not record its own filter"
        fig, axes, _table = lineage_plots.plot_whole_system_background(cache, result)
        label = axes[0, 0].get_ylabel()
        assert f"{minimum} monomers" in label, f"min {minimum} labelled {label!r}"
        drawn = [float(v) for v in axes[0, 0].lines[0].get_ydata()]
        assert max(drawn) == expected, f"min {minimum}: counted {max(drawn)}, expected {expected}"
        _plt.close(fig)


def test_the_report_header_does_not_call_a_free_chain_an_oligomer():
    import re

    import oligomer_analysis as oa
    from synthetic import cache_from_cmaps

    free = np.zeros((2, 2), dtype=np.int32)
    cache = cache_from_cmaps([free] * 3)
    out = Path(tempfile.mkdtemp()) / "r.html"
    oa.generate_html_report(cache, out, verbose=False)
    page = out.read_text(encoding="utf-8")
    found = re.search(r'<div class="v">([^<]*)</div><div class="k">Largest oligomer</div>', page)
    assert found, "the header tile is not where this test looks for it"
    assert found.group(1).strip() == "0", \
        f"a run of free monomers reports a largest oligomer of {found.group(1)!r}"


def test_two_runs_may_not_write_one_column_with_two_meanings(tmp_path):
    """Species A,B in one run and A_sd,B in another collide in K_A_sd."""
    import pytest as _pytest

    from oligomer_analysis import cache_io, compare
    from synthetic import cache_from_cmaps

    paths = []
    for i, names in enumerate((("A", "B"), ("A_sd", "B"))):
        pair = np.zeros((2, 2), dtype=np.int32)
        pair[0, 1] = pair[1, 0] = 5
        cache = cache_from_cmaps([pair] * 8)
        cache.meta["species"] = [dict(name=names[0], beads=1, count=1),
                                 dict(name=names[1], beads=1, count=1)]
        path = tmp_path / f"c{i}.npz"
        cache_io.save_contact_cache(cache, path, save_csv_stats=False)
        paths.append(path)
    with _pytest.raises(ValueError, match="different") as raised:
        compare.compare_caches(paths, labels=["one", "two"], include_lineage=False)
    # The message names the two readings, and they come from the patterns that
    # wrote the column, not from reading the name: K_A_host_ranked of species A
    # must not be mistaken for K of a species called A_host_ranked.
    said = str(raised.value)
    assert "K_A_sd" in said and "K_{s}_sd" in said and "K_{s}" in said, said
    from oligomer_analysis.species import species_column_meanings

    assert species_column_meanings(["A", "B"], "compare")["K_A_host_ranked"] == \
        ("K_{s}_host_ranked", "A")
    # Each run on its own is legitimate.
    for path, label in zip(paths, ["one", "two"]):
        compare.compare_caches([path], labels=[label], include_lineage=False)

    def _run(names, name):
        pair = np.zeros((2, 2), dtype=np.int32)
        pair[0, 1] = pair[1, 0] = 5
        cache = cache_from_cmaps([pair] * 8)
        cache.meta["species"] = [dict(name=n, beads=1, count=1) for n in names]
        path = tmp_path / name
        cache_io.save_contact_cache(cache, path, save_csv_stats=False)
        return path

    # The same clash through another suffix: K_A_host_ranked of species A reads
    # as K of a species called A_host_ranked in the other run. Only checking
    # `_sd` would have let this one through.
    clashing = [_run(("A", "B"), "d1.npz"), _run(("A_host_ranked", "B"), "d2.npz")]
    with _pytest.raises(ValueError, match="different"):
        compare.compare_caches(clashing, labels=["one", "two"], include_lineage=False)
    # And a campaign whose species differ without clashing is still accepted.
    fine = [_run(("A", "B"), "e1.npz"), _run(("A", "host"), "e2.npz")]
    table = compare.compare_caches(fine, labels=["one", "two"], include_lineage=False)
    assert len(table) == 2 and "K_A" in table.columns


def test_grouping_keeps_the_condition_it_groups_by():
    """A descriptor named like a group column was overwritten by the statistic."""
    import pandas as pd
    import pytest as _pytest

    from oligomer_analysis import compare

    for name in ("n_runs", "runs", "mixed_columns", "largest_cluster_late_mean"):
        df = pd.DataFrame({"label": ["a", "b"], name: ["hot", "cold"],
                           "n_lineages": [3, 4], "largest_cluster_late": [10.0, 11.0]})
        df.attrs["descriptor_columns"] = [name]
        with _pytest.raises(ValueError, match="writes these columns itself"):
            compare.group_summary(df, by=[name], metrics=["largest_cluster_late"])


def test_a_visit_whose_assembly_fell_apart_is_not_catalytic():
    import oligomer_analysis as oa
    from oligomer_analysis import mechanism
    from oligomer_analysis.species import SpeciesMap
    from synthetic import cache_from_cmaps

    def _cmap(groups, n=3):
        m = np.zeros((n, n), dtype=np.int32)
        for group in groups:
            group = sorted(group)
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    m[a, b] = m[b, a] = 5
        return m

    smap = SpeciesMap(names=("H", "G"), seg_species=np.array([0, 0, 1], dtype=np.int16))
    for host_only in (2, 3):
        frames = [_cmap([{0, 1, 2}])] * 5 + [_cmap([{0, 1}])] * host_only + [_cmap([])] * 6
        cache = cache_from_cmaps(frames)
        result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2,
                                             species_map=smap)
        table = mechanism.residence_dataframe(
            mechanism.residence_events(result, guest_species="G", host_species="H",
                                       commit_size=2, commit_duration=2))
        assert list(table["classification"]) == ["transient"], \
            f"{host_only} host-only frames: {list(table['classification'])}"
        assert float(table["host_growth_after"].iloc[0]) < 0


def test_a_restored_species_index_is_checked_before_it_is_narrowed():
    import pytest as _pytest

    from oligomer_analysis.species import SpeciesMap

    for bad in (np.array([0, 65536]), np.array([0, -1]), np.array([0, 2])):
        restored = SpeciesMap.__new__(SpeciesMap)
        with _pytest.raises(ValueError):
            restored.__setstate__({"names": ["A", "B"], "seg_species": bad})
    good = SpeciesMap.__new__(SpeciesMap)
    good.__setstate__({"names": ["A", "B"], "seg_species": np.array([0, 1])})
    assert list(good.counts()) == [1, 1]


def test_coana_info_and_the_report_agree_about_periodic_images(capsys):
    from oligomer_analysis import cli, report
    from synthetic import cache_from_cmaps

    pair = np.zeros((2, 2), dtype=np.int32)
    cache = cache_from_cmaps([pair] * 5)
    good = [80.0, 80.0, 80.0, 90.0, 90.0, 90.0]
    cases = {
        "degenerate": np.tile([80.0, 0.0, 0.0, 90.0, 90.0, 90.0], (5, 1)),
        "one good box": np.vstack([good, np.zeros((4, 6))]),
    }
    from synthetic import write_cache_npz

    for what, boxes in cases.items():
        cache.boxes = boxes
        state = report.periodic_state(cache.meta, boxes)
        said = report._periodic_phrase(cache.meta, boxes)
        report_periodic = "with periodic-boundary-safe unwrapping" in said or "fallback box" in said
        assert state != "all", f"{what} was called periodic throughout"
        # Run the command itself: reading the helper left the command free to
        # keep its own, looser rule, which is how the two disagreed before.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.npz"
            write_cache_npz(path, cache)
            code = cli.main(["info", str(path)])
        assert code == 0, f"{what}: coana info failed"
        printed = capsys.readouterr().out
        line = next((ln for ln in printed.splitlines() if ln.strip().startswith("pbc")), "")
        assert line, f"{what}: no pbc line in {printed!r}"
        info_periodic = ("yes" in line) or ("in " in line and "of" in line)
        assert info_periodic == report_periodic, f"{what}: {line.strip()!r} vs {said!r}"
    # A cache that stores no boxes at all says so in both places, rather than
    # the report promising unwrapping while the command says "no box stored".
    no_boxes = cache_from_cmaps([pair] * 3)
    no_boxes.boxes = np.zeros((0, 6), dtype=np.float32)
    assert report.periodic_state(no_boxes.meta, None) == "unknown"
    phrase = report._periodic_phrase(no_boxes.meta, None)
    assert "does not record" in phrase, phrase
    assert "with periodic-boundary-safe unwrapping" not in phrase

# --------------------------------------------------------------------------- #
# round 11: what the two reviewers found in the round-10 fixes
# --------------------------------------------------------------------------- #


def _groups_cmap(groups, n):
    """A contact map in which every named group is one fully connected cluster."""
    m = np.zeros((n, n), dtype=np.int32)
    for group in groups:
        members = sorted(group)
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                m[a, b] = m[b, a] = 5
    return m


def _guest_run(host_only_frames, empty_frames):
    """A guest that leaves a trimer, which then stays a dimer and may dissolve."""
    import oligomer_analysis as oa
    from oligomer_analysis.species import SpeciesMap
    from synthetic import cache_from_cmaps

    frames = ([_groups_cmap([{0, 1, 2}], 3)] * 5
              + [_groups_cmap([{0, 1}], 3)] * host_only_frames
              + [_groups_cmap([], 3)] * empty_frames)
    cache = cache_from_cmaps(frames)
    smap = SpeciesMap(names=("H", "G"), seg_species=np.array([0, 0, 1], dtype=np.int16))
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2,
                                          species_map=smap)
    return cache, result


def test_both_modes_agree_about_an_assembly_that_fell_apart():
    """A visit whose host dissolved is transient however the events were built."""
    from oligomer_analysis import mechanism

    _, result = _guest_run(host_only_frames=2, empty_frames=6)
    seen = {}
    for mode in ("branch", "lineage"):
        events = mechanism.residence_events(result, guest_species="G", host_species="H",
                                            commit_size=2, commit_duration=2, mode=mode)
        table = mechanism.residence_dataframe(events)
        assert len(table) == 1, f"{mode}: {len(table)} visits"
        seen[mode] = (float(table["host_growth_after"].iloc[0]),
                      str(table["classification"].iloc[0]))
    assert seen["branch"] == seen["lineage"], seen
    growth, label = seen["branch"]
    assert label == "transient", f"a dissolved assembly was called {label}"
    assert growth == -2.0, f"growth after was {growth}, not the host it lost"


def test_a_window_the_run_ends_inside_is_not_a_measurement():
    """No follow-up means no number, in both modes, not a growth of zero."""
    import math

    from oligomer_analysis import mechanism

    _, result = _guest_run(host_only_frames=2, empty_frames=0)
    for mode in ("branch", "lineage"):
        events = mechanism.residence_events(result, guest_species="G", host_species="H",
                                            commit_size=2, commit_duration=2, mode=mode,
                                            after_window=50)
        table = mechanism.residence_dataframe(events)
        assert len(table) == 1
        value = float(table["host_growth_after"].iloc[0])
        assert math.isnan(value), f"{mode}: reported {value} with no frames to look at"
        assert "could not be followed" in str(table["reason"].iloc[0]).lower(), \
            table["reason"].iloc[0]


def test_a_species_index_is_never_read_from_text():
    """Only whole numbers index species: not strings, booleans or complex values."""
    from decimal import Decimal

    from oligomer_analysis.species import SpeciesMap

    names = ("A", "B", "C")
    refused = {
        "object strings": np.array(["0", "2", "100"], dtype=object),
        "unicode strings": np.array(["0", "2", "100000"]),
        "mixed": np.array([0, "1"], dtype=object),
        "complex": np.array([0 + 0j, 1 + 1j]),
        "booleans": np.array([False, True]),
        "a Decimal a float cannot hold": np.array([Decimal("1.00000000000000000001")], dtype=object),
        "a fraction": np.array([0.0, 0.5]),
        "out of range": np.array([0, 3]),
        "negative": np.array([0, -1]),
    }
    for what, values in refused.items():
        with pytest.raises(ValueError):
            SpeciesMap(names=names, seg_species=values)
    # The honest cases still work, including whole numbers stored as floats.
    assert list(SpeciesMap(names=names, seg_species=np.array([0, 1, 2])).seg_species) == [0, 1, 2]
    assert list(SpeciesMap(names=names, seg_species=np.array([0.0, 2.0])).seg_species) == [0, 2]
    kept = SpeciesMap(names=names, seg_species=np.array([2, 0], dtype=object))
    assert list(kept.seg_species) == [2, 0] and kept.seg_species.dtype == np.int16


def test_a_control_with_no_oligomer_still_draws_its_panels():
    """A run in which nothing aggregated is a control, not a crash."""
    import matplotlib.pyplot as _plt

    import oligomer_analysis as oa
    from oligomer_analysis import publication_figures
    from synthetic import cache_from_cmaps

    free = cache_from_cmaps([np.zeros((4, 4), dtype=np.int32)] * 4)
    result = oa.build_lineages_from_cache(free, inter_thresh=1, cluster_min_size=2)
    assert not result.segments, "the control is supposed to hold no oligomer"
    for name, call in (
        ("llps", lambda: publication_figures.figure_llps_coupling(free, result)),
        ("predictors", lambda: publication_figures.figure_commitment_predictors(
            free, result, inter_thresh=1)),
        ("hotspots", lambda: publication_figures.figure_contact_hotspots(
            free, result, inter_thresh=1)),
    ):
        out = call()
        fig = out[0]
        assert isinstance(fig, _plt.Figure), name
        texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any(t.strip() for t in texts) or fig.axes, f"{name} drew an empty panel"
        _plt.close(fig)


def test_a_strip_of_snapshots_follows_the_index_not_the_frame_number():
    """A cache holding one frame number twice still draws each panel's own frame."""
    import matplotlib.pyplot as _plt

    from oligomer_analysis import monitor as _monitor
    from synthetic import cache_from_cmaps

    pair = _groups_cmap([{0, 1}], 4)
    empty = np.zeros((4, 4), dtype=np.int32)
    cache = cache_from_cmaps([pair, empty, pair, pair])
    # A subset taken by indices can repeat a frame number; the lookup from
    # number to index then resolved index 0 to index 1's empty contacts.
    cache.frames = np.array([0, 0, 5, 10], dtype=np.int64)
    from oligomer_analysis.models import Pathway

    pathway = Pathway(label="oli1", start_idx=0, start_frame=0, duration=4,
                      sizes=[2, 0, 2, 2],
                      sets=[frozenset({0, 1}), frozenset({0, 1}),
                            frozenset({0, 1}), frozenset({0, 1})])
    fig, _, rows = _monitor.plot_small_world_range(
        cache, [pathway], "oli1", 0, 3, 1, by="pathway_index", show=False)
    table = rows if hasattr(rows, "columns") else __import__("pandas").DataFrame(rows)
    assert len(table) == 4, table
    column = next(c for c in ("m", "n_edges", "edges", "m_edges") if c in table.columns)
    edges = [int(v) for v in table[column]]
    assert edges[0] == 1, f"the first panel drew {edges[0]} edges, not the dimer it holds"
    assert edges[1] == 0, f"the second panel drew {edges[1]} edges for an empty frame"
    assert [int(v) for v in table["frame"]] == [0, 0, 5, 10]
    _plt.close(fig)


def test_grouping_a_grouped_table_again_is_allowed():
    """Only a grouping column can be overwritten, so descriptors may stay."""
    import pandas as pd

    from oligomer_analysis.compare import group_summary

    runs = pd.DataFrame({
        "label": ["a", "b", "c", "d"],
        "salt": [100, 100, 200, 200],
        "replica": [1, 2, 1, 2],
        "largest_cluster_late": [4.0, 6.0, 8.0, 10.0],
    })
    first = group_summary(runs, by=["salt", "replica"], metrics=["largest_cluster_late"])
    assert {"runs", "mixed_columns"} <= set(first.columns)
    # `runs` and `mixed_columns` are descriptors of this table, not grouping
    # columns: grouping it again must work.
    again = group_summary(first, by=["salt"], metrics=["largest_cluster_late_mean"])
    assert len(again) == 2 and "largest_cluster_late_mean_mean" in again.columns
    # Grouping by a name the function writes itself is still refused.
    with pytest.raises(ValueError, match="writes these columns itself"):
        group_summary(runs.assign(n_runs=1), by=["n_runs"], metrics=["largest_cluster_late"])


def test_the_report_follows_the_minimum_size_it_was_given():
    """With a floor of three, no tile, panel or label counts dimers."""
    import re

    import oligomer_analysis as oa
    from oligomer_analysis import report
    from synthetic import cache_from_cmaps

    pair = _groups_cmap([{0, 1}], 4)
    cache = cache_from_cmaps([pair] * 6)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.html"
        report.generate_html_report(cache, str(out), inter_thresh=1, include_lineage=False,
                                    verbose=False, lineage_kwargs={"cluster_min_size": 3})
        page = out.read_text(encoding="utf-8")
    m = re.search(r'<div class="v">([^<]*)</div><div class="k">Largest oligomer</div>', page)
    assert m, "the header tile is missing"
    assert m.group(1).strip() in {"0", "-", "0.0"}, \
        f"a dimer-only run reported a largest oligomer of {m.group(1)!r} with a floor of three"
    assert "cluster_min_size" in page, "the report does not record the floor it used"
    # The panel's own label is drawn inside the figure, so read it from the
    # function that draws it rather than from the page.
    import pandas as pd

    frame = pd.DataFrame({"frame": [0, 1], "n_clusters": [0, 0],
                          "largest_cluster": [0, 0], "mean_cluster_size": [0.0, 0.0]})
    drawn = []
    real = report._fig_b64

    def _keep(fig, *a, **kw):
        drawn.append([ax.get_ylabel() for ax in fig.axes])
        return real(fig, *a, **kw)

    report._fig_b64, _ = _keep, None
    try:
        report._fig_cluster_panels(frame, None, cluster_min_size=3)
    finally:
        report._fig_b64 = real
    assert drawn and any("\u2265 3 monomers" in label for label in drawn[0]), drawn


def test_thinning_never_empties_a_pathway_row():
    """A selected pathway keeps at least one sampled frame, whatever the stride."""
    import matplotlib.pyplot as _plt
    import pandas as pd

    from oligomer_analysis import heatmaps as _heatmaps

    df = pd.DataFrame({
        "label": ["oli1", "oli1", "oli2"],
        "display_label": ["oli1", "oli1", "oli2"],
        "frame": [0, 1, 100000],
        "size": [2, 2, 2],
    })
    fig, ax, matrix, labels, frames = _heatmaps.plot_pathway_presence_heatmap_safe(
        df, min_duration=1, max_frames=50, show=False)
    grid = [int(f) for f in frames]
    assert labels == ["oli1", "oli2"], labels
    assert 100000 in grid, "the only frame of oli2 was thinned away, leaving a blank row"
    per_row = [int(np.count_nonzero(~np.isnan(np.asarray(row, dtype=float)))) for row in matrix]
    assert all(n > 0 for n in per_row), f"a row has no cell at all: {per_row}"
    _plt.close(fig)


def test_every_commitment_column_is_documented():
    """`features --commitment` writes nine columns; all of them have an entry."""
    import oligomer_analysis as oa
    from oligomer_analysis import column_docs
    from synthetic import cache_from_cmaps

    frames = ([_groups_cmap([{0, 1}], 5)] * 3 + [_groups_cmap([{0, 1, 2}], 5)] * 3
              + [_groups_cmap([{0, 1, 2, 3}], 5)] * 3)
    cache = cache_from_cmaps(frames)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    table = oa.build_feature_table(cache, result, inter_thresh=1, include_commitment=True)
    missing = [c for c in table.columns
               if column_docs.describe(c, table=column_docs.PLAIN) == column_docs.UNKNOWN]
    assert not missing, f"undocumented: {missing}"
    # The merge suffix is not a second quantity, and the mean is over frames.
    assert "merge" in column_docs.describe("mean_size_commitment", table=column_docs.PLAIN)
    assert "over the segment's frames" in column_docs.describe("mean_commitment",
                                                               table=column_docs.PLAIN)
    assert "not a mean over records" in column_docs.describe("mean_commitment",
                                                             table=column_docs.PLAIN)


def test_one_name_can_mean_one_thing_per_table():
    """`n_frames` is the run's length in a campaign and the test's window elsewhere."""
    from oligomer_analysis import column_docs

    campaign = column_docs.describe("n_frames", table="compare")
    plain = column_docs.describe("n_frames", table=column_docs.PLAIN)
    assert campaign != plain
    assert "run" in campaign
    for word in ("converged.csv", "partition.csv"):
        assert word in plain, plain


def test_a_gap_before_the_first_sighting_is_censoring_too():
    """An oligomer first seen after a long gap has no measured lifetime."""
    from oligomer_analysis.monitor import _closing_step

    # Analysed at 0, then not again until 100: the record first seen at 100 may
    # have formed at any time after frame 0.
    step, closed = _closing_step([0, 100, 101, 102], [100, 101])
    assert not closed, "a record whose age is unknown was called a measured lifetime"
    # With a regular stride the previous analysed frame is one step back.
    assert _closing_step([0, 5, 10, 15], [5, 10]) == (5, True)
    assert _closing_step([0, 1, 2, 3], [1, 2]) == (1, True)
    # Still there in the first analysed frame: left-censored, as before.
    assert _closing_step([0, 5, 10, 15], [0, 5]) == (5, False)
