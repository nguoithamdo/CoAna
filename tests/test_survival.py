# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Survival, competing ends, per-size rates, time to target, and Jaccard root matching.

Every expected value below is counted by hand from the designed system or the
toy durations, not taken from a previous run.
"""
from __future__ import annotations

import numpy as np
import pytest

from oligomer_analysis import (
    TargetStateConfig,
    aalen_johansen,
    build_lineages_from_cache,
    compare_root_fates,
    kaplan_meier,
    lifetime_survival,
    logrank_test,
    match_roots,
    segment_lifetimes,
    size_event_rates,
    survival_summary,
    target_incidence,
    time_to_target,
)

from synthetic import cache_from_cmaps

N = 14
TARGET = TargetStateConfig(min_size=10, min_duration=5, min_contribution=0.7)


# --------------------------------------------------------------------------
# generic estimators on toy durations
# --------------------------------------------------------------------------

def test_kaplan_meier_by_hand():
    km = kaplan_meier([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    # t=1: 5 at risk, 1 end -> 0.8; t=2: 4 at risk, 1 end (+1 censored) -> 0.6;
    # t=3: 2 at risk, 1 end -> 0.3; t=4: censored only
    assert list(km["time"]) == [0, 1, 2, 3, 4]
    assert list(km["at_risk"]) == [5, 5, 4, 2, 1]
    assert np.allclose(km["survival"], [1, 0.8, 0.6, 0.3, 0.3])
    # Greenwood at t=1: S^2 * d/(n(n-d)) = 0.64 * 1/20
    assert km["se"].iloc[1] == pytest.approx(np.sqrt(0.64 / 20))
    # Nelson-Aalen: 1/5 + 1/4 + 1/2
    assert km["cumulative_hazard"].iloc[-1] == pytest.approx(0.95)
    assert (km["ci_lower"] <= km["survival"]).all() and (km["survival"] <= km["ci_upper"]).all()
    s = survival_summary(km)
    assert s["median"] == 3
    # area under the step curve up to t=4: 1*1 + 0.8*1 + 0.6*1 + 0.3*1
    assert s["restricted_mean"] == pytest.approx(2.7)


def test_kaplan_meier_delayed_entry():
    # the third subject enters at 1.5, so it is not at risk at t=1
    km = kaplan_meier([1, 2, 3], [1, 1, 1], entry=[0, 0, 1.5])
    assert list(km["at_risk"].iloc[1:]) == [2, 2, 1]
    assert np.allclose(km["survival"].iloc[1:], [0.5, 0.25, 0.0])


def test_aalen_johansen_sums_to_one():
    aj = aalen_johansen([1, 2, 3, 4], ["merge", "split", "merge", None])
    assert np.allclose(aj["cif_merge"], [0.25, 0.25, 0.5, 0.5])
    assert np.allclose(aj["cif_split"], [0, 0.25, 0.25, 0.25])
    assert np.allclose(aj["survival"] + aj["cif_merge"] + aj["cif_split"], 1.0)
    with pytest.raises(ValueError):
        aalen_johansen([1, 2], ["merge", "fuse"], causes=["merge"])


def test_aalen_johansen_single_cause_is_one_minus_km():
    t, o = [1, 2, 2, 3, 4, 6], [1, 0, 1, 1, 0, 1]
    km = kaplan_meier(t, o)
    aj = aalen_johansen(t, ["merge" if x else "terminal" for x in o])
    assert np.allclose(aj["cif_merge"], 1 - km["survival"].iloc[1:].to_numpy())


def test_logrank():
    same = logrank_test([1, 2, 3, 1, 2, 3], [1] * 6, list("aaabbb"))
    assert same["chi2"] == pytest.approx(0.0)
    diff = logrank_test([1, 2, 3, 4, 5, 6], [1] * 6, list("aaabbb"))
    assert diff["observed"] == [3, 3] and diff["expected"][0] == pytest.approx(1.15)
    assert diff["p_value"] < 0.05
    with pytest.raises(ValueError):
        logrank_test([1, 2], [1, 1], ["a", "a"])


# --------------------------------------------------------------------------
# a designed system: nothing at frame 0; at frame 1 two trimers {0,1,2},
# {3,4,5} and a dimer {12,13}; the trimers merge at frame 3; the hexamer grows
# to 10 chains at frame 5 while the dimer dissolves; 12 frames
# --------------------------------------------------------------------------

def _cmap(groups, w=3):
    c = np.zeros((N, N), dtype=np.int32)
    for g in groups:
        for i in g:
            for j in g:
                if i != j:
                    c[i, j] = w
    return c


def _cmaps(extra_chain=False):
    out = []
    for t in range(12):
        if t < 1:
            g = []
        elif t < 3:
            g = [(0, 1, 2, 6) if extra_chain else (0, 1, 2), (3, 4, 5), (12, 13)]
        elif t < 5:
            g = [range(0, 7) if extra_chain else range(0, 6), (12, 13)]
        else:
            g = [range(0, 10)]
        out.append(_cmap(g))
    return out


def _build(extra_chain=False):
    cache = cache_from_cmaps(_cmaps(extra_chain), frames=[10 * t for t in range(12)])
    return build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2, target_config=TARGET)


@pytest.fixture()
def designed():
    return _build()


def test_segment_lifetimes(designed):
    life = segment_lifetimes(designed).set_index("initial_size")
    assert not life["left_censored"].any()
    trimers = segment_lifetimes(designed).query("initial_size == 3")
    assert list(trimers["end_event"]) == ["merge", "merge"] and list(trimers["time"]) == [2, 2]
    assert life.at[2, "end_event"] == "death" and life.at[2, "time"] == 4
    # the hexamer, frames 3..11, still present at the end: censored at offset 8
    assert life.at[6, "end_event"] == "terminal" and life.at[6, "time"] == 8
    assert not life.at[6, "observed"]


def test_lifetime_survival_with_competing_ends(designed):
    tab = lifetime_survival(designed, dt=0.5)
    g = tab.attrs["groups"]["all"]
    assert g["n"] == 4 and g["ends_merge"] == 2 and g["ends_death"] == 1 and g["censored"] == 1
    last = tab.iloc[-1]
    assert last["cif_merge"] == pytest.approx(0.5) and last["cif_death"] == pytest.approx(0.25)
    assert last["survival"] + last["cif_merge"] + last["cif_death"] == pytest.approx(1.0)
    assert tab["time"].max() == 4.0  # 8 frames x 0.5
    strat = lifetime_survival(designed, size_bins=[2, 3])
    assert set(strat["group"]) == {"2", "3+"} and "logrank" in strat.attrs


def test_size_event_rates(designed):
    r = size_event_rates(designed).set_index("size")
    # dimer: 3 intervals inside the segment + the one in which it dissolves
    assert r.at[2, "intervals"] == 4 and r.at[2, "n_death"] == 1
    assert r.at[2, "rate_death"] == pytest.approx(0.25)
    # trimers: 2 x (1 interval inside + 1 in which they merge)
    assert r.at[3, "intervals"] == 4 and r.at[3, "n_merge"] == 2
    # hexamer: frames 3->4 unchanged, 4->5 grows by 4 chains
    assert r.at[6, "n_grow"] == 1 and r.at[6, "mean_chains_gained"] == 4
    # 10 chains from frame 5 to 11: 6 intervals, the last frame is not at risk
    assert r.at[10, "intervals"] == 6 and r.at[10, "rate_any"] == 0
    # exact Poisson upper limit for 0 events in 4 intervals: chi2(0.975, 2) / 2 / 4
    assert r.at[3, "rate_grow_hi"] == pytest.approx(7.377758908 / 8, rel=1e-6)


def test_time_to_target(designed):
    tt = time_to_target(designed).set_index("initial_size")
    on = time_to_target(designed).query("outcome == 'target'")
    # born at frame 1, ten chains at frame 5
    assert len(on) == 2 and (on["frames"] == 4).all()
    assert tt.at[2, "outcome"] == "dissolved" and tt.at[2, "frames"] == 4
    inc = target_incidence(designed)
    assert inc.attrs["target"] == 2 and inc.attrs["dissolved"] == 1
    assert inc["cif_target"].iloc[-1] == pytest.approx(2 / 3)
    start = time_to_target(designed, event="start").query("outcome == 'target'")
    assert (start["frames"] <= on["frames"].to_numpy()).all()


# --------------------------------------------------------------------------
# root matching with overlapping chain sets
# --------------------------------------------------------------------------

def test_default_matching_is_exact_and_unchanged(designed):
    other = _build(extra_chain=True)  # the first trimer is born with chain 6 as well
    m = match_roots(designed, other)
    assert "chain_jaccard" not in m.columns
    assert (m["ref_root_id"] == "").sum() == 1
    s = compare_root_fates(designed, other)
    assert s["on_same_as_reference"] == 1 and s["on_new"] == 1


def test_jaccard_matching(designed):
    other = _build(extra_chain=True)
    m = match_roots(designed, other, min_jaccard=0.7)
    assert (m["ref_root_id"] != "").all()
    assert sorted(m["chain_jaccard"]) == [0.75, 1.0, 1.0]  # {0,1,2} vs {0,1,2,6}
    assert m["ref_root_id"].is_unique
    s = compare_root_fates(designed, other, min_jaccard=0.7)
    assert s["on_same_as_reference"] == 2 and s["on_new"] == 0 and s["jaccard_on_roots"] == 1.0
    # 0.75 is below a 0.8 threshold: back to one unmatched root
    assert (match_roots(designed, other, min_jaccard=0.8)["ref_root_id"] == "").sum() == 1


def test_jaccard_matching_is_one_to_one(designed):
    m = match_roots(designed, designed, min_jaccard=0.1)
    assert (m["ref_root_id"] == m["root_id"]).all() and (m["chain_jaccard"] == 1.0).all()


# --------------------------------------------------------------------------
# many-to-many exchange (split_merge) and a run that ends with every chain free
# --------------------------------------------------------------------------

def _exchange_cmaps():
    # frame 0 empty; frames 1-2: A = 0-3 and B = 4-7; frames 3-4: C = {0,1,4,5}
    # and D = {2,3,6,7} (each shares half of each parent: one split_merge event);
    # frame 5: every chain free, so C and D dissolve one frame before the end.
    out = []
    for t in range(6):
        if t in (1, 2):
            g = [(0, 1, 2, 3), (4, 5, 6, 7)]
        elif t in (3, 4):
            g = [(0, 1, 4, 5), (2, 3, 6, 7)]
        else:
            g = []
        out.append(_cmap(g))
    return out


@pytest.fixture()
def exchange():
    cache = cache_from_cmaps(_exchange_cmaps(), frames=list(range(6)))
    return build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2, target_config=TARGET)


def test_split_merge_is_a_competing_end(exchange):
    from oligomer_analysis import END_CAUSES

    assert "split_merge" in END_CAUSES
    life = segment_lifetimes(exchange).sort_values("start_idx")
    assert list(life["end_event"]) == ["split_merge", "split_merge", "death", "death"]
    assert list(life["time"]) == [2, 2, 2, 2] and life["observed"].all()
    tab = lifetime_survival(exchange)
    g = tab.attrs["groups"]["all"]
    assert g["n"] == 4 and g["ends_split_merge"] == 2 and g["ends_death"] == 2 and g["censored"] == 0
    last = tab.iloc[-1]
    assert last["cif_split_merge"] == pytest.approx(0.5) and last["cif_death"] == pytest.approx(0.5)
    r = size_event_rates(exchange).set_index("size")
    # four tetramers: one interval inside each plus the one in which it ends
    assert r.at[4, "intervals"] == 8 and r.at[4, "n_split_merge"] == 2 and r.at[4, "n_death"] == 2
    assert r.at[4, "rate_any"] == pytest.approx(4 / 8)


def test_directed_fate_when_the_last_frame_has_no_cluster(exchange):
    from oligomer_analysis import directed_fates

    df = directed_fates(exchange)
    # both roots' descendants dissolve at frame 4, before the last frame (5)
    assert list(df["fate"]) == ["off-pathway", "off-pathway"]
    assert not df["alive_at_end"].any()
    tt = time_to_target(exchange)
    assert list(tt["outcome"]) == ["dissolved", "dissolved"] and list(tt["frames"]) == [4, 4]
