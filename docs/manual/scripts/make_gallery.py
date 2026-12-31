# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Draw one example of every figure CoAna makes, for the manual's gallery.

Each figure is audited with ``audit_figure`` before it is written: a figure with
text that overlaps, falls off the page or uses the wrong font size is a build
failure, not something the reader has to notice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import oligomer_analysis as oa  # noqa: E402
from oligomer_analysis import heatmaps, lineage_plots, monitor, publication_figures  # noqa: E402
from oligomer_analysis.graph_tools import build_cluster_transition_matrix  # noqa: E402
from oligomer_analysis.plotting_common import PlotCalibration, audit_figure  # noqa: E402
from oligomer_analysis.system_analysis import pathway_timeline_dataframe  # noqa: E402
from oligomer_analysis.tracking import analyze_from_cache  # noqa: E402

CAPTIONS = {
    "whole_system": "The whole box, frame by frame (demo growth system).",
    "lineage_graph_time": "The lineage graph on a time axis.",
    "lineage_graph_spring": "The same lineage graph as a node-link diagram.",
    "lineage_fate": "Every lineage over time, coloured by fate.",
    "size_matrix": "Transitions between oligomer sizes, row-normalised.",
    "size_network": "The same transitions as an arc diagram: growth above the size axis, shrinkage below.",
    "dashboard": "The nine-panel record of one oligomer: first, largest and last frame.",
    "pathway_sizes": "The size of every tracked oligomer over time.",
    "pathway_heatmap": "One row per oligomer, one column per frame, shaded by size.",
    "predictors": ("Whole-segment features against the highest commitment, with the rank "
                   "correlation. The features cover each segment's whole life, so this is an "
                   "association and not a test of early prediction."),
    "llps": "The dense-phase fraction, and where each fate class spent its time.",
    "hotspots": ("The ten most strongly associated pairs of chains: a bar to the right means the pair was in contact more often inside on-pathway lineages, to the left more often inside off-pathway ones."),
    "small_world": "Contact-network snapshots over one oligomer's lifetime.",
    # The three real-run captions are completed from the cache actually given,
    # because the chain count, the length and the number of lineages were
    # written out by hand and would describe someone else's run.
    "alpha_whole_system": "The whole-system view of a real coarse-grained run{detail}.",
    "alpha_lineage_fate": "Fates in that run{fates}.",
    # Which oligomer this is: the largest of those the legacy tracker keeps,
    # which is not necessarily the largest in the run -- a bigger one that
    # appears only in the last frames is filtered out before the choice.
    "alpha_dashboard": "The nine-panel record for the largest oligomer that lasts at least five analysed frames.",
}


def _save(fig, path: Path, dpi: int, name: str, manifest: Dict[str, dict], *, strict: bool = True,
          captions: Optional[Dict[str, str]] = None) -> None:
    problems = audit_figure(fig)
    if problems and strict:
        raise RuntimeError(f"{name}: " + "; ".join(problems))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    captions = CAPTIONS if captions is None else captions
    manifest[name] = {"file": path.name, "caption": captions.get(name, name),
                      "width_in": round(float(fig.get_size_inches()[0]), 2),
                      "problems": problems}
    print(f"  {name}: {'ok' if not problems else 'PROBLEMS: ' + '; '.join(problems)}", flush=True)


def draw_all(cache_path: Path, out_dir: Path, dpi: int, alpha_syn: Optional[Path],
             real_time_per_frame: float = 1.0, real_time_unit: str = "ns") -> Dict[str, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict] = {}
    # One copy per call: filling the module-level templates in place left the
    # second gallery of a session describing the first one's system.
    captions: Dict[str, str] = dict(CAPTIONS)
    real_facts: Dict[str, object] = {}
    cache = oa.load_cache(str(cache_path))
    style = PlotCalibration(time_per_frame=0.5, time_unit="ns")
    result = oa.build_lineages_from_cache(
        cache, inter_thresh=1, cluster_min_size=2,
        target_config=oa.TargetStateConfig(min_size=6, min_duration=3, min_contribution=0.7))
    legacy = analyze_from_cache(cache, inter_thresh=1, size_thresh=2, continue_min_size=1, overlap_min=1,
                                shrink_tolerance=2, dur_store_min=1, do_plots=False)
    finished = legacy["finished"]

    fig, _, _ = lineage_plots.plot_whole_system_background(cache, result, calibration=style)
    _save(fig, out_dir / "whole_system.png", dpi, "whole_system", manifest)

    fig, _ = lineage_plots.plot_lineage_graph(result, calibration=style, layout="time")
    _save(fig, out_dir / "lineage_graph_time.png", dpi, "lineage_graph_time", manifest)

    fig, _ = lineage_plots.plot_lineage_graph(result, calibration=style, layout="spring")
    _save(fig, out_dir / "lineage_graph_spring.png", dpi, "lineage_graph_spring", manifest)

    fig, _ = lineage_plots.plot_lineage_fate(result, calibration=style)
    _save(fig, out_dir / "lineage_fate.png", dpi, "lineage_fate", manifest)

    T = build_cluster_transition_matrix(result.frames_clusters, min_size=2)
    monitor.plot_size_transition_matrix(T, normalise="row", min_size=2, calibration=style, show=False)
    _save(plt.gcf(), out_dir / "size_matrix.png", dpi, "size_matrix", manifest)

    fig = monitor.network_plot_global(T.astype(float), min_size=2, calibration=style, show=False)
    _save(fig, out_dir / "size_network.png", dpi, "size_network", manifest)

    label = max(finished, key=lambda p: p.duration).label
    out = monitor.monitor_oligomer_label(cache, finished, label, inter_thresh=1, show=False, calibration=style)
    _save(out["figure"], out_dir / "dashboard.png", dpi, "dashboard", manifest)

    fig = monitor.plot_pathway_sizes(cache.frames, finished, min_duration=1, calibration=style, show=False)
    _save(fig, out_dir / "pathway_sizes.png", dpi, "pathway_sizes", manifest)

    df = pathway_timeline_dataframe(cache, finished, label_mode="ordinal")
    fig, _, _, _, _ = heatmaps.plot_pathway_presence_heatmap_safe(df, finished, min_duration=1, show=False,
                                                                 calibration=style)
    _save(fig, out_dir / "pathway_heatmap.png", dpi, "pathway_heatmap", manifest)

    fig, _, _ = publication_figures.figure_commitment_predictors(
        cache, result, inter_thresh=1,
        predictors=("mean_contact_density", "mean_rg", "exchange_fraction"), calibration=style)
    _save(fig, out_dir / "predictors.png", dpi, "predictors", manifest)

    fig, _, _, _ = publication_figures.figure_llps_coupling(cache, result, calibration=style)
    _save(fig, out_dir / "llps.png", dpi, "llps", manifest)

    fig, _, _ = publication_figures.figure_contact_hotspots(cache, result, inter_thresh=1, top_n=10,
                                                            calibration=style)
    _save(fig, out_dir / "hotspots.png", dpi, "hotspots", manifest)

    # i and j are pathway-local indices by default, and the sixth positional
    # argument is inter_thresh, not a frame step.
    longest = max(finished, key=lambda p: p.duration)
    fig, _, _ = monitor.plot_small_world_range(cache, finished, label, 0, min(4, longest.duration - 1), 1,
                                               show=False, calibration=style)
    _save(fig, out_dir / "small_world.png", dpi, "small_world", manifest)

    if alpha_syn is not None:
        real = oa.load_cache(str(alpha_syn))
        # The real cache carries no time step, so the one used for its axes is
        # the caller's and is named as an assumption in the caption.
        real_style = PlotCalibration(time_per_frame=real_time_per_frame, time_unit=real_time_unit)
        real_result = oa.build_lineages_from_cache(
            real, inter_thresh=1, cluster_min_size=2,
            target_config=oa.TargetStateConfig(min_size=10, min_duration=5, min_contribution=0.7))
        n_chains = int(real.cmaps.shape[1])
        n_frames = int(len(real.frames))
        # The elapsed time is the first frame to the last, which is what the
        # axis shows. Multiplying by the number of analysed frames gave three
        # nanoseconds for a run plotted over ten.
        span = (int(real.frames[-1]) - int(real.frames[0])) * float(real_time_per_frame) if n_frames else 0.0
        span_text = (f"{span / 1000:.2f} us" if real_time_unit == "ns" and span >= 1000
                     else f"{span:g} {real_time_unit}")
        captions["alpha_whole_system"] = CAPTIONS["alpha_whole_system"].format(
            detail=f": {n_chains} chains, {n_frames} analysed frames spanning {span_text} at "
                   f"{real_time_per_frame:g} {real_time_unit} per trajectory frame")
        n_lineages = len(real_result.lineages)
        n_on = sum(1 for lin in real_result.lineages if getattr(lin, "classification", "") == "on-pathway")
        captions["alpha_lineage_fate"] = CAPTIONS["alpha_lineage_fate"].format(
            fates=f": {n_lineages} lineages, {n_on} of them on-pathway")
        real_facts.update(n_chains=n_chains, n_frames=n_frames, span=span, time_unit=real_time_unit,
                          time_per_frame=float(real_time_per_frame), span_text=span_text,
                          n_lineages=n_lineages, n_on_pathway=n_on)

        fig, _, _ = lineage_plots.plot_whole_system_background(real, real_result, calibration=real_style)
        _save(fig, out_dir / "alpha_whole_system.png", dpi, "alpha_whole_system", manifest,
              captions=captions)

        fig, _ = lineage_plots.plot_lineage_fate(real_result, calibration=real_style)
        _save(fig, out_dir / "alpha_lineage_fate.png", dpi, "alpha_lineage_fate", manifest,
              captions=captions)

        real_legacy = analyze_from_cache(real, inter_thresh=1, size_thresh=2, continue_min_size=1,
                                         overlap_min=1, shrink_tolerance=2, dur_store_min=5, do_plots=False)
        real_finished = [p for p in real_legacy["finished"] if len(p.sizes)]
        if real_finished:
            real_label = max(real_finished, key=lambda p: max(p.sizes)).label
            out = monitor.monitor_oligomer_label(real, real_finished, real_label, inter_thresh=1, show=False,
                                                 calibration=real_style)
            _save(out["figure"], out_dir / "alpha_dashboard.png", dpi, "alpha_dashboard", manifest,
                  captions=captions)
        else:
            # Nothing in this run lived the five frames the legacy tracker keeps,
            # so there is no dashboard to draw. An unguarded max() over the empty
            # selection used to stop the whole manual here.
            print("  alpha_dashboard: skipped, no pathway of this run lasts five analysed frames",
                  flush=True)

    (out_dir / "gallery.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if real_facts:
        (out_dir / "real_run.json").write_text(json.dumps(real_facts, indent=1), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cache", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--alpha-syn", type=Path, default=None)
    ap.add_argument("--real-time-per-frame", type=float, default=1.0,
                    help="time per TRAJECTORY frame of the real cache, for its axes and caption. "
                         "A cache strided every 5 frames still takes the time of one frame here, "
                         "not of one analysed frame: the span is measured on the frame numbers")
    ap.add_argument("--real-time-unit", default="ns")
    args = ap.parse_args()
    manifest = draw_all(args.cache, args.out_dir, args.dpi, args.alpha_syn,
                        args.real_time_per_frame, args.real_time_unit)
    bad = {k: v["problems"] for k, v in manifest.items() if v["problems"]}
    print(f"{len(manifest)} figures, {len(bad)} with layout problems")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
