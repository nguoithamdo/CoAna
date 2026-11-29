# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""3.9.0: root routes to the target, root matching, per-oligomer records, small-world."""
from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from oligomer_analysis import (
    TargetStateConfig,
    build_lineages_from_cache,
    compare_root_fates,
    compute_segment_features,
    directed_fates,
    lineage_summary_dataframe,
    match_roots,
    root_target_routes,
    segment_timeseries,
)
from oligomer_analysis.lineage import _classify_event_type
from oligomer_analysis.metrics import small_worldness_S

from synthetic import cache_from_cmaps

TARGET = TargetStateConfig(min_size=10, min_duration=5, min_contribution=0.7)


# --------------------------------------------------------------------------
# root_target_routes on designed graphs (ported from the paper's own tests)
# --------------------------------------------------------------------------

def seg(sid, start, sizes, parents=(), children=()):
    return SimpleNamespace(segment_id=sid, start_idx=start, sizes=list(sizes),
                           parent_ids=list(parents), child_ids=list(children))


def rows(df):
    return {r["root_id"]: r for r in df.to_dict("records")}


def test_split_and_remerge_is_not_an_outside_merge():
    g = [seg("A", 0, [4, 4], children=["B", "C"]), seg("B", 2, [2, 2], ["A"], ["D"]),
         seg("C", 2, [2, 2], ["A"], ["D"]), seg("D", 4, [10] * 5, ["B", "C"])]
    r = rows(root_target_routes(g, TARGET))["A"]
    assert r["reaches_first_target"] and r["target_segment"] == "D"
    assert r["merged_with_outside_large"] is False


def test_many_to_many_event_feeds_both_roots():
    g = [seg("R1", 0, [3, 3], children=["X", "Y"]), seg("R2", 0, [3, 3], children=["X", "Y"]),
         seg("X", 2, [10] * 6, ["R1", "R2"]), seg("Y", 2, [2, 2], ["R1", "R2"])]
    out = rows(root_target_routes(g, TARGET))
    assert out["R1"]["target_segment"] == out["R2"]["target_segment"] == "X"
    assert out["R1"]["merged_with_outside_large"] is False
    assert out["R2"]["merged_with_outside_large"] is False


def test_merge_into_an_existing_large_cluster_is_flagged():
    g = [seg("L", 0, [12] * 10, children=["T"]), seg("R", 5, [2] * 5, children=["T"]),
         seg("T", 10, [14] * 6, ["L", "R"])]
    df = root_target_routes(g, TARGET)
    assert df.attrs["first_target"] == "L"
    r = rows(df)["R"]
    assert r["reaches_target"] and not r["reaches_first_target"]
    assert r["merged_with_outside_large"] is True and r["largest_outside_merged"] == 12
    assert r["first_large_merge_idx"] == 10


def test_large_cluster_reached_by_another_route_is_inside_the_history():
    g = [seg("R", 0, [6, 6], children=["S", "G"]), seg("S", 2, [2] * 3, ["R"], ["T"]),
         seg("G", 2, [4, 8, 12], ["R"], ["T"]), seg("T", 5, [14] * 5, ["S", "G"])]
    r = rows(root_target_routes(g, TARGET))["R"]
    assert r["target_segment"] == "T" and r["merged_with_outside_large"] is False


def test_target_segment_that_begins_below_the_threshold():
    g = [seg("R", 0, [2, 3], children=["T"]), seg("T", 2, [8, 9, 10, 11, 11], ["R"])]
    r = rows(root_target_routes(g, TARGET))["R"]
    assert r["target_start_idx"] == 2 and r["target_threshold_idx"] == 4
    assert r["frames_to_target_start"] == 2 and r["frames_to_threshold"] == 4


def test_no_target_in_the_trajectory():
    df = root_target_routes([seg("R", 0, [2, 2]), seg("Q", 3, [3])], TARGET)
    assert df.attrs["first_target"] is None and df.attrs["n_targets"] == 0
    assert not df["reaches_target"].any()


def test_target_needs_duration_not_only_size():
    df = root_target_routes([seg("R", 0, [12, 12, 12])], TARGET)
    assert df.attrs["first_target"] is None


def test_bare_segments_need_a_target_config():
    with pytest.raises(ValueError):
        root_target_routes([seg("R", 0, [2])])


# --------------------------------------------------------------------------
# a real cache: a 10-chain clique assembles from two founders, plus a dimer
# --------------------------------------------------------------------------

NSEG = 14


def _cmap(groups, w=3):
    c = np.zeros((NSEG, NSEG), dtype=np.int32)
    for g in groups:
        for i in g:
            for j in g:
                if i != j:
                    c[i, j] = w
    return c


def _growth_cmaps():
    frames = []
    for t in range(12):
        if t < 3:
            groups = [range(0, 3), range(3, 6), (12, 13)]
        elif t < 5:
            groups = [range(0, 6), (12, 13)]
        else:
            groups = [range(0, 10)]  # the dimer dissolves at t = 5
        frames.append(_cmap(groups, w=3 if t < 5 else 5))
    return frames


@pytest.fixture()
def growth():
    cache = cache_from_cmaps(_growth_cmaps(), frames=[10 * t for t in range(12)])
    res = build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2,
                                    target_config=TARGET)
    return cache, res


def test_routes_agree_with_directed_fates(growth):
    _, res = growth
    routes = root_target_routes(res)
    fates = directed_fates(res).set_index("root_id")
    for r in routes.to_dict("records"):
        assert r["reaches_target"] == (fates.at[r["root_id"], "fate"] == "on-pathway")
        if r["reaches_target"]:
            assert r["frames_to_target_start"] == fates.at[r["root_id"], "frames_to_target"]
    assert routes["reaches_target"].sum() == 2  # the two trimers; the dimer dissolves


def test_features_record_formation_end_and_censoring(growth):
    cache, res = growth
    df = compute_segment_features(cache, res, inter_thresh=1, smallworld_min_size=8,
                                  n_rand_smallworld=5).set_index("segment_id")
    for s in res.segments:
        row = df.loc[s.segment_id]
        assert row["left_censored"] == (s.start_idx == 0)
        assert row["right_censored"] == (s.end_idx == 11)
    big = max(res.segments, key=lambda s: s.max_size)
    row = df.loc[big.segment_id]
    assert row["final_weighted_contacts"] == pytest.approx(5.0)
    assert row["n_smallworld_snapshots"] == 7  # frames 5-11 have 10 chains
    # a complete contact graph: C = L = 1 and S = 1 exactly
    for k in ("C", "L", "Cr", "Lr", "S"):
        assert row[f"mean_smallworld_{k}"] == pytest.approx(1.0)
    small = [s for s in res.segments if s.start_idx == 0]
    for s in small:
        assert df.loc[s.segment_id, "initial_weighted_contacts"] == pytest.approx(3.0)
        assert np.isnan(df.loc[s.segment_id, "mean_smallworld_S"])


def test_timeseries_matches_feature_means(growth):
    cache, res = growth
    feats = compute_segment_features(cache, res, inter_thresh=1, smallworld_min_size=8,
                                     n_rand_smallworld=5).set_index("segment_id")
    ts = segment_timeseries(cache, res, inter_thresh=1, smallworld_min_size=8,
                            n_rand_smallworld=5)
    assert len(ts) == sum(s.duration for s in res.segments)
    for sid, g in ts.groupby("segment_id"):
        assert g["weighted_contacts"].mean() == pytest.approx(
            feats.at[sid, "mean_weighted_contacts"])
        s_ts = g["smallworld_S"].dropna()
        if len(s_ts):
            assert s_ts.mean() == pytest.approx(feats.at[sid, "mean_smallworld_S"])
    one = ts[ts["segment_id"] == res.segments[0].segment_id]
    assert list(one["frame"]) == [int(f) for f in res.segments[0].frames]
    only = segment_timeseries(cache, res, inter_thresh=1,
                              segment_ids=[res.segments[0].segment_id])
    assert set(only["segment_id"]) == {res.segments[0].segment_id}
    assert "smallworld_S" not in only.columns


def test_lineage_summary_carries_censoring(growth):
    _, res = growth
    df = lineage_summary_dataframe(res)
    assert {"left_censored", "right_censored"} <= set(df.columns)
    assert df["left_censored"].all()  # every lineage here has a root in frame 0


def test_match_roots_same_analysis_is_identity(growth):
    _, res = growth
    m = match_roots(res, res)
    assert (m["ref_root_id"] == m["root_id"]).all()
    s = compare_root_fates(res, res)
    assert s["on"] == s["on_same_as_reference"] == s["reference_on"] == 2
    assert s["on_new"] == s["reference_on_absent"] == s["reference_on_now_off"] == 0
    assert s["jaccard_on_roots"] == 1.0 and s["on_chains"] == s["on_chains_shared_with_reference"] == 6


def test_match_roots_under_a_stricter_target(growth):
    cache, res = growth
    strict = build_lineages_from_cache(
        cache, inter_thresh=1, cluster_min_size=2,
        target_config=TargetStateConfig(min_size=11, min_duration=5, min_contribution=0.7))
    s = compare_root_fates(res, strict)
    assert s["on"] == 0 and s["reference_on"] == 2
    # still alive at the end without reaching 11 chains: uncertain, not off-pathway
    assert s["reference_on_absent"] == 0 and s["reference_on_now_uncertain"] == 2


def test_match_roots_respects_the_birth_tolerance(growth):
    cache, res = growth
    shifted = cache_from_cmaps(_growth_cmaps(), frames=[10 * t + 7 for t in range(12)])
    other = build_lineages_from_cache(shifted, inter_thresh=1, cluster_min_size=2,
                                      target_config=TARGET)
    assert (match_roots(res, other, tol=5)["ref_root_id"] == "").all()
    assert (match_roots(res, other, tol=7)["ref_root_id"] != "").all()


# --------------------------------------------------------------------------
# small-worldness against graphs whose answer is known
# --------------------------------------------------------------------------

def test_small_world_reference_graphs():
    ws = small_worldness_S(nx.connected_watts_strogatz_graph(100, 6, 0.05, seed=1),
                           n_rand=20, seed=0)
    er = small_worldness_S(nx.gnm_random_graph(100, 300, seed=1), n_rand=20, seed=0)
    assert ws.S > 3.0          # clustered lattice with shortcuts
    assert 0.5 < er.S < 1.5    # a random graph is its own null
    k8 = small_worldness_S(nx.complete_graph(8), n_rand=5, seed=0)
    assert k8.S == pytest.approx(1.0)
    star = small_worldness_S(nx.star_graph(9), n_rand=5, seed=0)
    assert star.S == 0.0       # no triangles
    assert np.isnan(small_worldness_S(nx.path_graph(2), n_rand=5, seed=0).S)


# --------------------------------------------------------------------------
# events that are not one-to-one
# --------------------------------------------------------------------------

def test_many_to_many_is_split_merge():
    prev = [frozenset({0, 1, 2}), frozenset({3, 4, 5})]
    curr = [frozenset({0, 1, 3}), frozenset({2, 4, 5})]
    assert _classify_event_type([0, 1], [0, 1], prev, curr, 0.8) == "split_merge"


def test_split_without_coverage_is_rearrangement():
    prev = [frozenset(range(10))]
    curr = [frozenset({0, 1}), frozenset({2, 3})]  # 4 of 10 chains stay in clusters
    assert _classify_event_type([0], [0, 1], prev, curr, 0.8) == "rearrangement"
    assert _classify_event_type([0], [0, 1], prev,
                                [frozenset(range(5)), frozenset(range(5, 10))], 0.8) == "split"


def test_split_merge_from_a_cache():
    a = _cmap([range(0, 3), range(3, 6)])
    b = _cmap([(0, 1, 3), (2, 4, 5)])
    cache = cache_from_cmaps([a, a, b, b])
    res = build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2,
                                    target_config=TARGET)
    kinds = {e.event_type for e in res.events}
    assert "split_merge" in kinds


# --------------------------------------------------------------------------
# the commands
# --------------------------------------------------------------------------

def test_features_and_compare_roots_commands(tmp_path, capsys):
    import pandas as pd

    from oligomer_analysis.cache_io import save_contact_cache
    from oligomer_analysis.cli import main

    path = tmp_path / "growth.npz"
    save_contact_cache(cache_from_cmaps(_growth_cmaps()), path, save_csv_stats=False)
    seg_csv, ts_csv, routes_csv, lin_csv = (tmp_path / f for f in
                                            ("seg.csv", "ts.csv", "routes.csv", "lin.csv"))
    assert main(["features", str(path), "-o", str(seg_csv), "--timeseries", str(ts_csv),
                 "--routes", str(routes_csv), "--per-lineage", str(lin_csv),
                 "--n-rand", "3"]) == 0
    out = capsys.readouterr().out
    assert "small-world S" in out and "2 reach a target" in out
    seg = pd.read_csv(seg_csv)
    assert {"mean_smallworld_S", "initial_weighted_contacts", "right_censored"} <= set(seg.columns)
    assert "smallworld_S" in pd.read_csv(ts_csv).columns
    assert pd.read_csv(routes_csv)["reaches_target"].sum() == 2
    assert main(["compare-roots", str(path), "--other-min-size", "11"]) == 0
    out = capsys.readouterr().out
    import re
    assert re.search(r"reference_on_now_uncertain\s+2\b", out)
    assert re.search(r"\bon\s+0\b", out)
