# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Regressions fixed in 3.10.1 (found by an independent review of 3.9-3.10).

Each test is the reviewer's counterexample; the expected values are counted
by hand from the designed frames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oligomer_analysis import (
    TargetStateConfig,
    aalen_johansen,
    build_lineages_from_cache,
    compare_root_fates,
    kaplan_meier,
    lifetime_survival,
    logrank_test,
    segment_lifetimes,
    survival_summary,
    time_to_target,
)
from oligomer_analysis.cache_io import save_contact_cache
from oligomer_analysis.cli import main
from oligomer_analysis.lineage import root_target_routes
from oligomer_analysis.predictors import compute_lineage_features, compute_segment_features

from synthetic import cache_from_cmaps


def _cmaps(frames, n):
    out = []
    for groups in frames:
        c = np.zeros((n, n), dtype=np.int32)
        for g in groups:
            for i in g:
                for j in g:
                    if i != j:
                        c[i, j] = 3
        out.append(c)
    return out


def _save(tmp_path, name, frames, n, frame_numbers=None):
    path = tmp_path / name
    save_contact_cache(cache_from_cmaps(_cmaps(frames, n), frames=frame_numbers), path, save_csv_stats=False)
    return path


# ---------------------------------------------------------------- survival estimators

def test_run_without_oligomers(tmp_path, capsys):
    cache = cache_from_cmaps(_cmaps([[], []], 2))
    res = build_lineages_from_cache(cache, inter_thresh=1)
    life = segment_lifetimes(res)
    assert len(life) == 0 and {"left_censored", "observed", "time"} <= set(life.columns)
    km = lifetime_survival(res)
    assert km.empty and km.attrs["groups"] == {}
    path = _save(tmp_path, "empty.npz", [[], []], 2)
    assert main(["survival", str(path), "--target", str(tmp_path / "t.csv")]) == 0


def test_logrank_df_is_the_rank_of_the_covariance():
    full = logrank_test([1, 2, 3, 4, 5, 6, 0], [1, 1, 1, 1, 1, 1, 0], list("AAABBBC"))
    two = logrank_test([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], list("AAABBB"))
    # group C is censored before the first event: it adds no information
    assert full["df"] == 1 and two["df"] == 1
    assert full["chi2"] == pytest.approx(two["chi2"]) == pytest.approx(5.0516, abs=1e-3)
    assert full["p_value"] == pytest.approx(two["p_value"]) == pytest.approx(0.0246, abs=1e-3)


def test_event_at_its_own_entry_time_is_rejected():
    with pytest.raises(ValueError, match="entry"):
        kaplan_meier([1, 1], [True, True], entry=[0, 1])
    with pytest.raises(ValueError, match="entry"):
        aalen_johansen([1, 1], ["a", "b"], entry=[0, 1])
    with pytest.raises(ValueError, match="entry"):
        logrank_test([1, 1], [True, True], ["x", "y"], entry=[0, 1])
    # censoring at the entry time is allowed (the subject is never at risk)
    km = kaplan_meier([1, 2], [False, True], entry=[1, 0])
    assert km["survival"].iloc[-1] == pytest.approx(0.0)


def test_median_on_an_exact_half_step():
    km = kaplan_meier([1, 2, 2, 3, 4, 5, 6, 7, 8, 9], [True] * 10)
    assert survival_summary(km)["median"] == 4


def test_baseline_at_risk_with_delayed_entry():
    km = kaplan_meier([3, 4], [True, True], entry=[1, 2])
    assert km.iloc[0]["time"] == 0 and km.iloc[0]["at_risk"] == 0
    assert kaplan_meier([3, 4], [True, True]).iloc[0]["at_risk"] == 2


def test_blank_cause_is_censoring_not_a_cause():
    with pytest.raises(ValueError, match="censoring"):
        aalen_johansen([1, 2], ["death", ""], causes=["death", ""])
    aj = aalen_johansen([1, 2], ["death", ""])
    assert aj.attrs["n_censored"] == 1
    assert list(aj["survival"]) == pytest.approx([0.5, 0.5])


# ---------------------------------------------------------------- roots and routes

def test_threshold_is_the_first_frame_any_reachable_target_has_the_size():
    T = TargetStateConfig(min_size=4, min_duration=2)
    frames = [[], [(0, 1, 2, 3), (4, 5)], [(0, 1), (2, 3), (4, 5)], [(0, 1), (2, 3, 4, 5)],
              [(0, 1, 8, 9), (2, 3, 4, 5)], []]
    res = build_lineages_from_cache(cache_from_cmaps(_cmaps(frames, 10)), inter_thresh=1, target_config=T)
    r = root_target_routes(res).set_index("root_id")
    root = next(s for s in res.segments if not s.parent_ids and len(s.sizes[0:1]) and s.sizes[0] == 4)
    row = r.loc[root.segment_id]
    # the earliest target segment is the dimer line (0,1) (starts at 2, has 4 chains at 4);
    # the merged (2,3,4,5) starts later (3) but holds 4 chains first
    assert int(row["target_start_idx"]) == 2
    assert int(row["target_threshold_idx"]) == 3 and int(row["frames_to_threshold"]) == 2
    assert row["threshold_segment"] != row["target_segment"]
    tt = time_to_target(res).set_index("root_id")
    assert int(tt.loc[root.segment_id, "frames"]) == 2


def test_route_flag_ignores_a_merger_on_a_side_branch(tmp_path, capsys):
    T = TargetStateConfig(min_size=4, min_duration=3)
    frames = [[], [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9)], [(0, 1), (2, 3), (4, 5, 6, 7), (8, 9)],
              [(0, 1, 4, 5, 6, 7), (2, 3), (8, 9)], [(2, 3, 8, 9)], [(2, 3, 8, 9)], [(2, 3, 8, 9)], []]
    res = build_lineages_from_cache(cache_from_cmaps(_cmaps(frames, 10)), inter_thresh=1, target_config=T)
    r = root_target_routes(res)
    root = r[r["initial_size"] == 4].sort_values("root_start_idx")
    tetra = root[root["reaches_target"]].iloc[0]
    assert bool(tetra["merged_with_outside_large"]) is True     # the side branch joined (4,5,6,7)
    assert bool(tetra["merged_on_route_to_target"]) is False    # the route to the target did not
    path = _save(tmp_path, "side.npz", frames, 10)
    assert main(["features", str(path), "--routes", str(tmp_path / "r.csv"),
                 "--min-size", "4", "--min-duration", "3"]) == 0
    assert "0 through a merger" in capsys.readouterr().out


def test_reference_root_matched_twice_counts_once():
    T = TargetStateConfig(min_size=2, min_duration=2)
    # the dimer (2,3) in the last frame keeps that frame from being empty
    ref = build_lineages_from_cache(cache_from_cmaps(_cmaps([[], [(0, 1)], [(0, 1)], [(0, 1)], [(0, 1)], [(2, 3)]], 4)),
                                    inter_thresh=1, target_config=T)
    oth = build_lineages_from_cache(cache_from_cmaps(_cmaps([[], [(0, 1)], [(0, 1)], [], [(0, 1)], [(2, 3)]], 4)),
                                    inter_thresh=1, target_config=T)
    s = compare_root_fates(ref, oth)
    assert s["on_same_as_reference"] == 1 and s["reference_on_now_off"] == 0


# ---------------------------------------------------------------- commands

def test_lineage_floor_applies_to_features_survival_and_compare_roots(tmp_path, capsys):
    path = _save(tmp_path, "blip.npz", [[], [(0, 1)], []], 2)
    for cmd in (["features", str(path), "-o", str(tmp_path / "s.csv")],
                ["survival", str(path)],
                ["compare-roots", str(path)]):
        assert main(cmd + ["--lineage-min-duration", "2"]) == 0
        out = capsys.readouterr().out
        assert "0 of 1 lineages" in out, cmd
    assert main(["compare-roots", str(path), "--lineage-min-duration", "2"]) == 0
    out = capsys.readouterr().out
    assert "roots                  0" in out
    # the survival export really uses the filtered result
    with_floor, without = tmp_path / "r1.csv", tmp_path / "r0.csv"
    assert main(["survival", str(path), "--rates", str(without)]) == 0
    assert main(["survival", str(path), "--rates", str(with_floor), "--lineage-min-duration", "2"]) == 0
    capsys.readouterr()
    assert pd.read_csv(without)["intervals"].sum() > 0
    assert len(pd.read_csv(with_floor)) == 0 or pd.read_csv(with_floor)["intervals"].sum() == 0
    km1, km0 = tmp_path / "k1.csv", tmp_path / "k0.csv"
    assert main(["survival", str(path), "-o", str(km0)]) == 0
    assert main(["survival", str(path), "-o", str(km1), "--lineage-min-duration", "2"]) == 0
    capsys.readouterr()
    assert len(pd.read_csv(km0)) > 0 and len(pd.read_csv(km1)) == 0


def test_min_seg_duration_also_filters_the_timeseries(tmp_path):
    path = _save(tmp_path, "two.npz", [[], [(0, 1), (2, 3)], [(2, 3)], []], 4)
    seg_csv, ts_csv = tmp_path / "seg.csv", tmp_path / "ts.csv"
    assert main(["features", str(path), "-o", str(seg_csv), "--timeseries", str(ts_csv),
                 "--min-seg-duration", "2"]) == 0
    assert len(pd.read_csv(seg_csv)) == 1
    ts = pd.read_csv(ts_csv)
    assert len(ts) == 2 and ts["segment_id"].nunique() == 1


def test_compare_roots_tolerance_in_frame_numbers(tmp_path, capsys):
    path = _save(tmp_path, "spaced.npz", [[], [(0, 1)], [(0, 1)], [(0, 1)], [(0, 1)]], 2,
                 frame_numbers=[0, 10, 20, 30, 40])
    assert main(["compare-roots", str(path), "--stride", "2", "--min-size", "2", "--min-duration", "2"]) == 0
    out = capsys.readouterr().out
    assert "within 20" in out
    assert "on_new                 0" in out and "reference_on_absent    0" in out


def test_smallworld_counts_only_finite_scores(tmp_path, capsys):
    path = _save(tmp_path, "dimer.npz", [[], [(0, 1)], []], 2)
    assert main(["features", str(path), "-o", str(tmp_path / "s.csv"), "--smallworld-min-size", "2",
                 "--n-rand", "2"]) == 0
    assert "no finite score" in capsys.readouterr().out
    assert int(pd.read_csv(tmp_path / "s.csv")["n_smallworld_snapshots"].sum()) == 0


def test_lineage_means_pool_segment_frames():
    frames = [[]] + [[(0, 1, 2, 3)]] * 9 + [[(0, 1), (2, 3)], []]
    cache = cache_from_cmaps(_cmaps(frames, 4))
    res = build_lineages_from_cache(cache, inter_thresh=1)
    seg = compute_segment_features(cache, res, inter_thresh=1)
    lin = compute_lineage_features(seg)
    assert len(lin) == 1
    assert lin["mean_size"].iloc[0] == pytest.approx(40 / 11)


# ---------------------------------------------------------------- second review round

def test_compare_roots_tolerance_with_uneven_sampling(tmp_path, capsys):
    frames = [[]] * 3 + [[(0, 1)]] * 6
    path = _save(tmp_path, "uneven.npz", frames, 2, frame_numbers=[0, 1, 2, 3, 100, 101, 102, 103, 104])
    assert main(["compare-roots", str(path), "--stride", "2", "--min-size", "2", "--min-duration", "2"]) == 0
    out = capsys.readouterr().out
    assert "on_same_as_reference  1" in out or "on_same_as_reference   1" in out
    assert "on_new                 0" in out and "reference_on_absent    0" in out


def _triangle_tail_cmaps():
    out = []
    for t in range(5):
        c = np.zeros((6, 6), dtype=np.int32)
        if t == 1:
            c[0, 1] = c[1, 0] = 3
        if t in (2, 3):
            for i, j in ((2, 3), (3, 4), (2, 4), (4, 5)):
                c[i, j] = c[j, i] = 3
        out.append(c)
    return out


def test_lineage_floor_keeps_the_small_world_seeds(tmp_path):
    path = tmp_path / "tail.npz"
    save_contact_cache(cache_from_cmaps(_triangle_tail_cmaps()), path, save_csv_stats=False)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    base = ["features", str(path), "--smallworld-min-size", "4", "--n-rand", "1", "--seed", "0"]
    assert main(base + ["-o", str(a)]) == 0
    assert main(base + ["-o", str(b), "--lineage-min-duration", "2"]) == 0
    A, B = pd.read_csv(a), pd.read_csv(b)
    assert len(B) == 1
    row = A[A["segment_id"] == B["segment_id"].iloc[0]].iloc[0]
    assert row["n_smallworld_snapshots"] == B["n_smallworld_snapshots"].iloc[0]
    assert row["mean_smallworld_S"] == pytest.approx(B["mean_smallworld_S"].iloc[0], nan_ok=True)


def test_lineage_rg_pools_only_frames_with_an_rg():
    seg = pd.DataFrame(dict(
        segment_id=["a", "b", "c"], lineage_id=["L"] * 3, duration=[2, 1, 1], max_size=[4, 2, 2],
        mean_size=[4.0, 2.0, 2.0], growth_rate=[0.0] * 3, mean_contact_density=[1.0] * 3,
        mean_degree=[1.0] * 3, mean_weighted_contacts=[1.0] * 3, mean_rg=[1.0, 3.0, 3.0],
        n_rg_frames=[1, 1, 1], contact_persistence=[1.0] * 3, exchange_fraction=[0.0] * 3,
        mean_smallworld_S=[np.nan] * 3, n_smallworld_snapshots=[0] * 3))
    lin = compute_lineage_features(seg)
    assert lin["mean_rg"].iloc[0] == pytest.approx(7 / 3)
    assert lin["mean_size"].iloc[0] == pytest.approx((8 + 2 + 2) / 4)


def test_invalid_survival_inputs_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        kaplan_meier([2, 2], [True, True], entry=[np.nan, 0])
    with pytest.raises(ValueError, match="finite"):
        aalen_johansen([2, 2], ["a", "a"], entry=[np.nan, 0])
    with pytest.raises(ValueError, match="later than its exit"):
        logrank_test([1, 2, 3], [False, True, False], ["A", "B", "B"], entry=[3, 0, 0])
    with pytest.raises(ValueError, match="group label"):
        logrank_test([1, 2, 3], [True, False, True], ["A", "B", np.nan])
    with pytest.raises(ValueError, match="censoring"):
        aalen_johansen([1, 2], ["death", float("nan")], causes=["death", float("nan")])


def test_median_limits_at_the_boundaries():
    km = pd.DataFrame(dict(time=[0.0, 1.0, 2.0], survival=[1.0, 0.5000000000005, 0.4],
                           ci_lower=[1.0, 0.3, 0.2], ci_upper=[1.0, 0.7, 0.6]))
    assert survival_summary(km)["median"] == 2
    # the survival reaches 0 at time 2, where the upper band is undefined
    s = survival_summary(kaplan_meier([1, 2], [True, True]))
    assert s["median"] == 1 and np.isnan(s["median_ci_upper"])


def test_empty_outputs_are_readable_csv(tmp_path):
    path = _save(tmp_path, "free.npz", [[], []], 2)
    files = {k: tmp_path / f"{k}.csv" for k in ("out", "rates", "lifetimes", "target", "roots")}
    assert main(["survival", str(path), "-o", str(files["out"]), "--rates", str(files["rates"]),
                 "--lifetimes", str(files["lifetimes"]), "--target", str(files["target"]),
                 "--target-roots", str(files["roots"])]) == 0
    for k, f in files.items():
        df = pd.read_csv(f)
        assert len(df) == 0 and len(df.columns) > 3, k
    assert {"root_id", "fate", "frames"} <= set(pd.read_csv(files["roots"]).columns)
    path2 = _save(tmp_path, "blip.npz", [[], [(0, 1)], []], 2)
    seg, ts = tmp_path / "seg.csv", tmp_path / "ts.csv"
    assert main(["features", str(path2), "-o", str(seg), "--timeseries", str(ts),
                 "--min-seg-duration", "2"]) == 0
    assert len(pd.read_csv(seg)) == 0 and len(pd.read_csv(ts)) == 0
    assert "segment_id" in pd.read_csv(ts).columns


# ---------------------------------------------------------------- third review round

def test_more_invalid_inputs_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        logrank_test([1, np.nan], [True, False], ["A", "B"])
    with pytest.raises(ValueError, match="alpha"):
        kaplan_meier([1, 2], [True, False], alpha=1.5)
    with pytest.raises(ValueError, match="censoring"):
        aalen_johansen([1], ["a"], causes=["a", np.float32("nan")])
    aj = aalen_johansen([1], [np.float32("nan")])
    assert aj.attrs["n_censored"] == 1 and aj["survival"].iloc[-1] == 1.0
    path = _save(tmp_path, "d.npz", [[], [(0, 1)], []], 2)
    assert main(["survival", str(path), "--dt", "0"]) == 2
    with pytest.raises(ValueError, match="dt"):
        segment_lifetimes(build_lineages_from_cache(cache_from_cmaps(_cmaps([[], [(0, 1)], []], 2)),
                                                    inter_thresh=1), dt=0)


def test_a_rearrangement_is_not_counted_as_a_merger(tmp_path, capsys):
    frames = [[], [(0, 1), (2, 3, 4, 5)], [(0, 1, 2, 3, 6, 7)], [(0, 1, 2, 3, 6, 7)]]
    res = build_lineages_from_cache(cache_from_cmaps(_cmaps(frames, 8)), inter_thresh=1,
                                    target_config=TargetStateConfig(min_size=4, min_duration=2))
    child = next(s for s in res.segments if s.sizes and s.sizes[0] == 6)
    assert child.event_start == "rearrangement"
    r = root_target_routes(res)
    assert not r["merged_on_route_to_target"].fillna(False).astype(bool).any()
    path = _save(tmp_path, "rearr.npz", frames, 8)
    assert main(["features", str(path), "--routes", str(tmp_path / "r.csv"),
                 "--min-size", "4", "--min-duration", "2"]) == 0
    assert "0 through a merger" in capsys.readouterr().out


def test_compare_roots_tolerance_with_a_sparse_reference(tmp_path, capsys):
    ref = _save(tmp_path, "ref.npz", [[], [(0, 1)], [(0, 1)]], 2, frame_numbers=[0, 100, 101])
    oth = _save(tmp_path, "oth.npz", [[]] * 10 + [[(0, 1)]] * 92, 2, frame_numbers=list(range(102)))
    assert main(["compare-roots", str(ref), "--other", str(oth), "--min-size", "2", "--min-duration", "2"]) == 0
    out = capsys.readouterr().out
    assert "on_new                 0" in out and "reference_on_absent    0" in out


def test_flat_rows_do_not_move_the_median():
    n = 1203
    surv = [1.0] + [0.5000000000005] * (n - 2) + [0.4]
    km = pd.DataFrame(dict(time=np.arange(n, dtype=float), survival=surv,
                           ci_lower=[0.3] * n, ci_upper=[0.7] * n))
    assert survival_summary(km)["median"] == n - 1


def test_more_empty_exports_keep_their_columns(tmp_path):
    path = _save(tmp_path, "free.npz", [[], []], 2)
    lin, routes, matches = tmp_path / "lin.csv", tmp_path / "routes.csv", tmp_path / "m.csv"
    assert main(["features", str(path), "--per-lineage", str(lin), "--routes", str(routes)]) == 0
    assert main(["compare-roots", str(path), "-o", str(matches)]) == 0
    assert "lineage_id" in pd.read_csv(lin).columns
    assert "merged_on_route_to_target" in pd.read_csv(routes).columns
    assert {"root_id", "fate", "ref_root_id"} <= set(pd.read_csv(matches).columns)


# ---------------------------------------------------------------- final review round

def test_logrank_rank_and_statistic_use_the_same_directions():
    # A and B lose half at time 1 and are then censored; C enters late and has
    # the only event at time 2: two informative contrasts on very different scales
    n = 400_000
    t = np.array([1.0] * (n // 2) + [2.0] * (n // 2) + [1.0] * (n // 2) + [1.0] * (n // 2) + [2.0])
    o = np.array([True] * (n // 2) + [False] * (n // 2) + [True] * (n // 2) + [False] * (n // 2) + [True])
    g = np.array(["A"] * n + ["B"] * n + ["C"])
    e = np.array([0.0] * (2 * n) + [1.5])
    r = logrank_test(t, o, g, entry=e)
    assert r["df"] == 2
    assert r["chi2"] > 1e3 and r["p_value"] < 1e-10


def test_exact_median_with_later_steps():
    pairs = [(319996, 79996), (240003, 79999), (80001, 1), (80001, 1), (80000, 1)]
    n = np.array([p[0] for p in pairs]); d = np.array([p[1] for p in pairs])
    s = np.cumprod(1 - d / n)
    km = pd.DataFrame(dict(time=[1.0, 2, 3, 4, 5], at_risk=n, events=d, survival=s,
                           ci_lower=s - 0.1, ci_upper=s + 0.1))
    assert survival_summary(km)["median"] == 5
    assert np.isnan(survival_summary(km.iloc[:4])["median"])


def test_validation_does_not_depend_on_the_path(tmp_path):
    empty = build_lineages_from_cache(cache_from_cmaps(_cmaps([[], []], 2)), inter_thresh=1)
    with pytest.raises(ValueError, match="alpha"):
        lifetime_survival(empty, alpha=1.5)
    with pytest.raises(ValueError, match="dt"):
        lifetime_survival(segment_lifetimes(empty), dt=0)
    with pytest.raises(ValueError, match="event"):
        time_to_target(empty, event="typo")
    path = _save(tmp_path, "d.npz", [[], [(0, 1)], []], 2)
    assert main(["survival", str(path), "--dt", "inf"]) == 2


def test_small_alpha_keeps_finite_limits():
    from oligomer_analysis import size_event_rates

    res = build_lineages_from_cache(cache_from_cmaps(_cmaps([[], [(0, 1)], [(0, 1)], []], 2)), inter_thresh=1)
    r = size_event_rates(res, alpha=1e-20)
    assert np.isfinite(r["rate_grow_hi"]).all()
    km = kaplan_meier([1, 2], [True, False], alpha=1e-20)
    assert km.loc[km["time"] == 1, "ci_upper"].iloc[0] < 1.0


class _NoEventLabel:
    """A segment seen through a wrapper that has no event_start attribute."""

    def __init__(self, seg):
        object.__setattr__(self, "_seg", seg)

    def __getattr__(self, name):
        if name == "event_start":
            raise AttributeError(name)
        return getattr(self._seg, name)


def test_bare_segments_without_event_labels_are_not_mergers():
    frames = [[], [(0, 1), (2, 3, 4, 5)], [(0, 1, 2, 3, 6, 7)], [(0, 1, 2, 3, 6, 7)]]
    res = build_lineages_from_cache(cache_from_cmaps(_cmaps(frames, 8)), inter_thresh=1,
                                    target_config=TargetStateConfig(min_size=4, min_duration=2))
    import copy

    cfg = TargetStateConfig(min_size=4, min_duration=2)
    for strip in ("blank", "absent"):
        bare = []
        for s in res.segments:
            b = copy.copy(s)
            if strip == "blank":
                object.__setattr__(b, "event_start", "")
            else:
                b = _NoEventLabel(s)
                assert not hasattr(b, "event_start")
            bare.append(b)
        r = root_target_routes(bare, cfg).set_index("root_id")
        dimer = next(x.segment_id for x in res.segments if x.sizes and x.sizes[0] == 2)
        assert bool(r.at[dimer, "reaches_target"]) and bool(r.at[dimer, "merged_with_outside_large"])
        assert not bool(r.at[dimer, "merged_on_route_to_target"])


def test_a_true_merge_on_the_route_is_flagged(tmp_path, capsys):
    # dimer {0,1} and an outside tetramer {2..5} fuse into one hexamer: a merge
    frames = [[], [(0, 1), (2, 3, 4, 5)], [(0, 1, 2, 3, 4, 5)], [(0, 1, 2, 3, 4, 5)]]
    res = build_lineages_from_cache(cache_from_cmaps(_cmaps(frames, 6)), inter_thresh=1,
                                    target_config=TargetStateConfig(min_size=4, min_duration=2))
    hexamer = next(s for s in res.segments if s.sizes and s.sizes[0] == 6)
    assert hexamer.event_start == "merge"
    r = root_target_routes(res).set_index("root_id")
    dimer = next(x.segment_id for x in res.segments if x.sizes and x.sizes[0] == 2)
    assert bool(r.at[dimer, "merged_on_route_to_target"])
    path = _save(tmp_path, "merge.npz", frames, 6)
    assert main(["features", str(path), "--routes", str(tmp_path / "r.csv"),
                 "--min-size", "4", "--min-duration", "2"]) == 0
    assert "1 through a merger" in capsys.readouterr().out


def test_segment_rg_uses_only_finite_frames(monkeypatch):
    import oligomer_analysis.predictors as pred

    frames = [[], [(0, 1)], [(0, 1)], [(0, 1)]]
    cache = cache_from_cmaps(_cmaps(frames, 2))
    res = build_lineages_from_cache(cache, inter_thresh=1)
    real = pred.compactness_timeseries

    def fake(cache, pathway, inter_thresh, mode="weighted"):
        if mode == "rg":
            return np.array([2.0, np.inf, np.nan])
        return real(cache, pathway, inter_thresh, mode=mode)

    monkeypatch.setattr(pred, "compactness_timeseries", fake)
    seg = pred.compute_segment_features(cache, res, inter_thresh=1)
    assert seg["mean_rg"].iloc[0] == 2.0 and seg["n_rg_frames"].iloc[0] == 1
    assert pred.compute_lineage_features(seg)["mean_rg"].iloc[0] == 2.0


def test_empty_species_tables_keep_species_columns():
    from oligomer_analysis import SpeciesMap
    from oligomer_analysis.lineage import directed_fates

    smap = SpeciesMap.from_spec("A:1x1,B:1x1") if hasattr(SpeciesMap, "from_spec") else None
    if smap is None:
        pytest.skip("no SpeciesMap.from_spec")
    res = build_lineages_from_cache(cache_from_cmaps(_cmaps([[], []], 2)), inter_thresh=1, species_map=smap)
    cols = set(directed_fates(res).columns)
    assert {"n_A_at_birth", "n_B_at_birth", "is_hetero_at_birth"} <= cols


def test_median_of_a_sliced_table_uses_its_survival_column():
    km = kaplan_meier([1, 2, 3, 4], [True, True, True, True])
    part = km[km["time"] >= 2].reset_index(drop=True)
    assert survival_summary(part)["median"] == survival_summary(km)["median"] == 2


# ---------------------------------------------------------------- fifth review round

def test_logrank_df_counts_disconnected_pairs_without_roundoff():
    # A,B share event time 1; C,D share event time 3; the pairs never meet
    t, o, g, e = [], [], [], []
    def add(grp, n, n_ev, ent, ex):
        for i in range(n):
            t.append(ex); o.append(i < n_ev); g.append(grp); e.append(ent)
    add("A", 1000, 144, 0.0, 1.0); add("B", 1, 1, 0.0, 1.0)
    add("C", 1000, 145, 2.0, 3.0); add("D", 1, 0, 2.0, 3.0)
    r = logrank_test(np.array(t), np.array(o), np.array(g), entry=np.array(e))
    assert r["df"] == 2
    assert abs(r["chi2"] - 6.073) < 0.01 and abs(r["p_value"] - 0.0480) < 0.001


def test_logrank_components_match_scipy_two_groups():
    stats = pytest.importorskip("scipy.stats")
    if not hasattr(stats, "logrank"):
        pytest.skip("scipy.stats.logrank needs SciPy >= 1.12")
    CensoredData, logrank = stats.CensoredData, stats.logrank

    rng = np.random.default_rng(3)
    a, b = rng.exponential(5, 30).round(), rng.exponential(8, 25).round()
    ca, cb = rng.random(30) < 0.25, rng.random(25) < 0.25
    ours = logrank_test(np.r_[a, b], np.r_[~ca, ~cb], ["a"] * 30 + ["b"] * 25)
    ref = logrank(CensoredData(uncensored=a[~ca], right=a[ca]), CensoredData(uncensored=b[~cb], right=b[cb]))
    assert ours["df"] == 1 and abs(ours["chi2"] - ref.statistic ** 2) < 1e-9


def test_exact_median_on_a_long_whole_curve():
    n = 420_000
    km = kaplan_meier(np.arange(1, n + 1), np.ones(n, dtype=bool))
    assert survival_summary(km)["median"] == n // 2


def test_a_slice_close_to_its_own_first_factor_keeps_its_floats():
    N = 2 ** 40
    km = pd.DataFrame(dict(time=[1.0, 2.0], at_risk=[N, 2 * N - 2], events=[1, N - 2],
                           survival=[(N - 1) / N, 0.5], ci_lower=[0.9, 0.4], ci_upper=[1.0, 0.6]))
    part = km.iloc[1:].reset_index(drop=True)
    assert survival_summary(part)["median"] == 2


def test_alpha_below_the_double_range_is_rejected():
    with pytest.raises(ValueError, match="alpha"):
        kaplan_meier([1, 2], [True, False], alpha=5e-324)
    km = kaplan_meier([1] * 50 + [2] * 50, [True] * 50 + [False] * 50, alpha=1e-300)
    assert km.loc[km["time"] == 1, "ci_upper"].iloc[0] < 1.0


def test_old_feature_tables_warn_about_pooling():
    from oligomer_analysis.predictors import compute_lineage_features

    old = pd.DataFrame(dict(lineage_id=["L", "L"], duration=[2, 1], max_size=[2, 2], mean_size=[2.0, 2.0],
                            growth_rate=[0.0, 0.0], mean_contact_density=[1.0, 1.0], mean_degree=[1.0, 1.0],
                            mean_weighted_contacts=[1.0, 1.0], mean_rg=[1.0, 3.0], contact_persistence=[1.0, 1.0],
                            exchange_fraction=[0.0, 0.0], mean_smallworld_S=[np.nan, np.nan],
                            n_smallworld_snapshots=[0, 0]))
    with pytest.warns(UserWarning, match="n_rg_frames"):
        compute_lineage_features(old)


# ---------------------------------------------------------------- sixth review round

def test_logrank_does_not_depend_on_group_order():
    n = 1_000_000
    t = np.r_[np.ones(2 * n), np.full(n, 3.0), [3.0]]
    o = np.r_[np.tile(np.r_[np.ones(n // 2, bool), np.zeros(n // 2, bool)], 2), np.zeros(n, bool), [True]]
    g = np.r_[np.full(n, "A"), np.full(n, "B"), np.full(n, "B"), ["C"]].astype(object)
    e = np.r_[np.zeros(2 * n), np.full(n, 2.0), [2.0]]
    r1 = logrank_test(t, o, g, entry=e)
    r2 = logrank_test(t[::-1], o[::-1], g[::-1], entry=e[::-1])
    assert r1["df"] == r2["df"] == 2
    assert abs(r1["chi2"] - r2["chi2"]) <= 1e-9 * r1["chi2"]
    assert abs(r1["chi2"] - 1e6) <= 1e-6 * 1e6


def test_a_table_missing_an_event_row_keeps_its_floats():
    n = 524_288
    t = np.r_[[1.0], np.full(262_143, 2.0), np.full(n - 262_144, 3.0)]
    o = np.r_[[True], np.ones(262_143, bool), np.zeros(n - 262_144, bool)]
    km = kaplan_meier(t, o)
    gap = km[km["time"] != 1].reset_index(drop=True)
    assert survival_summary(km)["median"] == 2 and survival_summary(gap)["median"] == 2


def test_numpy_scalar_alpha_is_used_as_a_float():
    t, o = [1] * 50 + [2] * 50, [True] * 50 + [False] * 50
    a16 = kaplan_meier(t, o, alpha=np.float16(2 ** -24))
    af = kaplan_meier(t, o, alpha=float(np.float16(2 ** -24)))
    assert np.allclose(a16["ci_lower"], af["ci_lower"]) and a16.loc[1, "ci_lower"] > 0


def test_cli_rejects_alpha_below_the_floor(tmp_path):
    path = _save(tmp_path, "d.npz", [[], [(0, 1)], []], 2)
    assert main(["survival", str(path), "--alpha", "1e-301"]) == 2


def test_mixed_old_and_new_rows_pool_rg_by_their_frames():
    from oligomer_analysis.predictors import compute_lineage_features

    base = dict(lineage_id="L", duration=1, max_size=2, mean_size=2.0, growth_rate=0.0,
                mean_contact_density=1.0, mean_degree=1.0, mean_weighted_contacts=1.0,
                contact_persistence=1.0, exchange_fraction=0.0, mean_smallworld_S=np.nan,
                n_smallworld_snapshots=0)
    old = pd.DataFrame([dict(base, mean_rg=1.0)])
    new = pd.DataFrame([dict(base, mean_rg=3.0, n_rg_frames=1)])
    with pytest.warns(UserWarning, match="n_rg_frames"):
        out = compute_lineage_features(pd.concat([old, new], ignore_index=True))
    assert out["mean_rg"].iloc[0] == 2.0
