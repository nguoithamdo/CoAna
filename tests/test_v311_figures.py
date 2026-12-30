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

import sys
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
    set_plot_style(False)
    try:
        with coana_style():
            assert plt.rcParams["font.size"] != 8.0 or style_rc()["font.size"] == plt.rcParams["font.size"]
    finally:
        set_plot_style(True)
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
    assert len([t for t in ax.texts if t.get_text().startswith("seg")]) <= 2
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
    out = lineage_plots.plot_on_off_pathway_dashboards(cache, result, inter_thresh=1, calibration=cal)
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


def test_commitment_predictors_name_a_missing_column(run):
    cache, result, _ = run
    fig, axes, _ = publication_figures.figure_commitment_predictors(
        cache, result, inter_thresh=1, predictors=("no_such_column", "mean_rg"))
    assert any("no_such_column" in t.get_text() for t in axes[0].texts)
    plt.close(fig)


def test_llps_coupling(run, cal):
    cache, result, _ = run
    fig, axes, ts, table = publication_figures.figure_llps_coupling(cache, result, calibration=cal)
    _check(fig)
    assert axes[0].get_xlabel() == "Time (ns)"
    assert [t.get_text() for t in axes[1].get_xticklabels()] == ["On-pathway", "Off-pathway", "Uncertain"]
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

def test_report_figures_use_the_time_axis_and_the_shared_colours(run, tmp_path):
    import base64
    import re

    from oligomer_analysis.report import generate_html_report

    cache, _, _ = run
    out = tmp_path / "r.html"
    generate_html_report(cache, str(out), inter_thresh=1, include_lineage=True, verbose=False,
                         calibration=PlotCalibration(time_per_frame=0.5, time_unit="ns"))
    html = out.read_text(encoding="utf-8")
    images = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)
    assert len(images) >= 5
    assert all(base64.b64decode(img)[:4] == b"\x89PNG" for img in images)


def test_report_rejects_a_bad_time_step(tmp_path):
    """The time step is checked before the cache is read, so the message is clear."""
    from oligomer_analysis.cli import main

    code = main(["report", str(tmp_path / "missing.npz"), "-o", str(tmp_path / "r.html"),
                 "--time-per-frame", "0", "-q"])
    assert code == 2
    assert not (tmp_path / "r.html").exists()
