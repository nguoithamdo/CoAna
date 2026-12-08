# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
from __future__ import annotations

"""Structural and dynamical predictors of aggregation fate.

These features are designed for the scientific question: which early oligomer
properties predict future productive aggregation?  They should be joined with
commitment scores from :mod:`oligomer_analysis.commitment` rather than used as
circular definitions of on/off-pathway state.
"""

from typing import Optional

import numpy as np
import pandas as pd

from .metrics import compactness_timeseries, small_worldness_S
from .models import ContactCache, LineageTrackingResult, OligomerSegment, Pathway


def segment_as_pathway(segment: OligomerSegment) -> Pathway:
    """The frame-by-frame members of a segment as a :class:`Pathway`.

    Every per-frame metric of :mod:`oligomer_analysis.metrics` (for example
    :func:`compactness_timeseries`) takes a pathway, so this is how a segment
    of the lineage graph is passed to them.
    """
    return Pathway(
        label=segment.segment_id,
        start_idx=segment.start_idx,
        start_frame=segment.start_frame,
        duration=segment.duration,
        sizes=list(segment.sizes),
        sets=list(segment.sets),
    )


_segment_as_pathway = segment_as_pathway  # name used before 3.9.0


def _snapshot_graph(members, cmap, inter_thresh: int):
    import networkx as nx

    members = sorted(list(members))
    G = nx.Graph()
    G.add_nodes_from(members)
    for i in range(len(members) - 1):
        for j in range(i + 1, len(members)):
            a, b = members[i], members[j]
            if cmap[a, b] >= inter_thresh:
                G.add_edge(a, b, weight=int(cmap[a, b]))
    return G


def segment_contact_persistence(cache: ContactCache, segment: OligomerSegment, inter_thresh: int) -> float:
    """Fraction of internal segment-pair edges that persist across the segment.

    High persistence suggests a stable nucleus or trap; low persistence suggests
    a loose encounter complex.  This is intentionally separate from future fate.

    Each pair is scored only over the frames in which **both** partners belong to
    the segment.  Dividing instead by the whole segment duration would charge a
    pair for the frames before it could exist at all, which makes a growing
    assembly look unstable purely because it recruited chains late: a nucleus
    that grows 2 -> 11 chains with every contact present in every frame it could
    be scores 0.4 under that denominator and 1.0 under this one.  Since this
    predictor is tested against future fate, that artefact would be
    anti-correlated with growth by construction.
    """
    edge_counts: dict[tuple[int, int], int] = {}
    edge_coresident: dict[tuple[int, int], int] = {}
    for local_t, members in enumerate(segment.sets):
        idx = segment.start_idx + local_t
        mem = sorted(list(members))
        cmap = cache.cmaps[idx]
        for i in range(len(mem) - 1):
            for j in range(i + 1, len(mem)):
                a, b = mem[i], mem[j]
                edge_coresident[(a, b)] = edge_coresident.get((a, b), 0) + 1
                if cmap[a, b] >= inter_thresh:
                    edge_counts[(a, b)] = edge_counts.get((a, b), 0) + 1
    if not edge_counts:
        return 0.0
    return float(
        np.mean(
            [
                count / max(1, edge_coresident[edge])
                for edge, count in edge_counts.items()
            ]
        )
    )


def segment_exchange_fraction(segment: OligomerSegment) -> float:
    """Membership exchange over a segment.

    0 means initial and final membership are identical; high values indicate
    exchange/reorganization, which may be relevant for LLPS-like fluidity.
    """
    if segment.duration <= 1:
        return 0.0
    initial, final = set(segment.initial_set), set(segment.final_set)
    union = initial | final
    if not union:
        return 0.0
    return float(1.0 - len(initial & final) / len(union))


def _smallworld_terms(cache, seg, k, local_t, members, inter_thresh, n_rand, seed):
    """Small-world terms of one oligomer in one frame (the seed rule is shared by
    :func:`compute_segment_features` and :func:`segment_timeseries`)."""
    G = _snapshot_graph(members, cache.cmaps[seg.start_idx + local_t], inter_thresh)
    return small_worldness_S(G, n_rand=n_rand, seed=seed + k + local_t)


SEGMENT_FEATURE_COLUMNS = [
    "segment_id", "lineage_id", "start_frame", "end_frame", "duration", "initial_size", "final_size",
    "max_size", "mean_size", "growth_rate", "size_slope", "mean_contact_density", "mean_degree",
    "mean_weighted_contacts", "mean_rg", "n_rg_frames", "initial_weighted_contacts",
    "final_weighted_contacts", "initial_rg", "final_rg", "left_censored", "right_censored",
    "contact_persistence", "exchange_fraction", "mean_smallworld_S", "mean_smallworld_C",
    "mean_smallworld_L", "mean_smallworld_Cr", "mean_smallworld_Lr", "n_smallworld_snapshots",
]


def _last_index(result: LineageTrackingResult) -> int:
    if result.frames_clusters:
        return len(result.frames_clusters) - 1
    return max((int(s.end_idx) for s in result.segments), default=-1)


def _nanmean(values) -> float:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else np.nan


def compute_segment_features(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    inter_thresh: int,
    n_rand_smallworld: int = 20,
    smallworld_min_size: int = 8,
    seed: int = 0,
) -> pd.DataFrame:
    """Compute predictor features for every oligomer segment.

    Small-worldness is reported only for snapshots with enough monomers by
    default, because small-world statistics are unstable for tiny oligomers.
    Each scored snapshot is the contact graph of the oligomer's chains (an edge
    when ``C_ab >= inter_thresh``); ``mean_smallworld_S`` is the mean of
    S = (C/C_r)/(L/L_r) over those snapshots (Humphries and Gurney 2008), and
    ``mean_smallworld_C``, ``_L``, ``_Cr`` and ``_Lr`` are the means of its terms.
    Set ``smallworld_min_size`` above the system size to skip them.

    ``initial_*`` and ``final_*`` are the first- and last-frame values of the
    residue contacts per chain pair and of the radius of gyration, so the
    contacts of a root at formation are ``initial_weighted_contacts`` of its
    root segment.  ``left_censored`` marks a segment already present in the
    first analysed frame and ``right_censored`` one still present in the last:
    their lifetimes are lower bounds.
    """
    rows = []
    last_idx = _last_index(result)
    for k, seg in enumerate(result.segments):
        pathway = _segment_as_pathway(seg)
        density = compactness_timeseries(cache, pathway, inter_thresh, mode="density")
        degree = compactness_timeseries(cache, pathway, inter_thresh, mode="degree")
        weighted = compactness_timeseries(cache, pathway, inter_thresh, mode="weighted")
        rg = compactness_timeseries(cache, pathway, inter_thresh, mode="rg")

        sw_list = []
        for local_t, members in enumerate(seg.sets):
            if len(members) < int(smallworld_min_size):
                continue
            sw_list.append(_smallworld_terms(cache, seg, k, local_t, members, inter_thresh,
                                             n_rand_smallworld, seed))
        sw_values = [sw.S for sw in sw_list]

        sizes = np.asarray(seg.sizes, dtype=float)
        if seg.duration > 1:
            growth_rate = float((sizes[-1] - sizes[0]) / max(1.0, seg.duration - 1))
            size_slope = float(np.polyfit(np.arange(seg.duration, dtype=float), sizes, 1)[0])
        else:
            growth_rate = 0.0
            size_slope = 0.0

        rows.append({
            "segment_id": seg.segment_id,
            "lineage_id": seg.lineage_id,
            "start_frame": seg.start_frame,
            "end_frame": seg.end_frame,
            "duration": seg.duration,
            "initial_size": int(seg.sizes[0]) if seg.sizes else 0,
            "final_size": int(seg.sizes[-1]) if seg.sizes else 0,
            "max_size": seg.max_size,
            "mean_size": seg.mean_size,
            "growth_rate": growth_rate,
            "size_slope": size_slope,
            "mean_contact_density": float(np.nanmean(density)) if len(density) else np.nan,
            "mean_degree": float(np.nanmean(degree)) if len(degree) else np.nan,
            "mean_weighted_contacts": float(np.nanmean(weighted)) if len(weighted) else np.nan,
            "mean_rg": (float(np.mean(np.asarray(rg, dtype=float)[np.isfinite(rg)]))
                        if np.isfinite(rg).any() else np.nan),
            "n_rg_frames": int(np.isfinite(np.asarray(rg, dtype=float)).sum()),
            "initial_weighted_contacts": float(weighted[0]) if len(weighted) else np.nan,
            "final_weighted_contacts": float(weighted[-1]) if len(weighted) else np.nan,
            "initial_rg": float(rg[0]) if len(rg) else np.nan,
            "final_rg": float(rg[-1]) if len(rg) else np.nan,
            "left_censored": bool(int(seg.start_idx) == 0),
            "right_censored": bool(int(seg.end_idx) >= last_idx),
            "contact_persistence": segment_contact_persistence(cache, seg, inter_thresh),
            "exchange_fraction": segment_exchange_fraction(seg),
            "mean_smallworld_S": float(np.nanmean(sw_values)) if sw_values else np.nan,
            "mean_smallworld_C": _nanmean([sw.C for sw in sw_list]),
            "mean_smallworld_L": _nanmean([sw.L for sw in sw_list]),
            "mean_smallworld_Cr": _nanmean([sw.Cr for sw in sw_list]),
            "mean_smallworld_Lr": _nanmean([sw.Lr for sw in sw_list]),
            "n_smallworld_snapshots": int(np.isfinite(np.asarray(sw_values, dtype=float)).sum()),
        })
    return pd.DataFrame(rows, columns=SEGMENT_FEATURE_COLUMNS)


def segment_timeseries(
    cache: ContactCache,
    result: LineageTrackingResult,
    *,
    inter_thresh: int,
    segment_ids=None,
    lineage_id: Optional[str] = None,
    smallworld_min_size: Optional[int] = None,
    n_rand_smallworld: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """The record of each oligomer frame by frame.

    One row per segment and frame: size, residue contacts per chain pair
    (``weighted_contacts``), fraction of chain pairs in contact
    (``contact_density``), mean degree of the chain contact graph, radius of
    gyration of the chain centers gathered across the periodic boundary
    (``rg``, in the cache's length unit) and, for oligomers of at least
    ``smallworld_min_size`` chains, the small-world terms S, C, L, C_r and L_r
    of that frame's contact graph (same seeds as
    :func:`compute_segment_features`, so the per-segment means agree).
    ``segment_ids`` or ``lineage_id`` restrict the table; by default every
    segment is included.  With a species map, the chain count of each species
    is added.
    """
    wanted = None if segment_ids is None else {str(x) for x in segment_ids}
    names = list(result.species_map.names) if result.species_map is not None else []
    rows = []
    for k, seg in enumerate(result.segments):
        if wanted is not None and seg.segment_id not in wanted:
            continue
        if lineage_id is not None and seg.lineage_id != lineage_id:
            continue
        pathway = segment_as_pathway(seg)
        series = {mode: compactness_timeseries(cache, pathway, inter_thresh, mode=mode)
                  for mode in ("weighted", "density", "degree", "rg")}
        for local_t, members in enumerate(seg.sets):
            idx = int(seg.start_idx) + local_t
            row = {
                "segment_id": seg.segment_id,
                "lineage_id": seg.lineage_id,
                "frame_idx": idx,
                "frame": int(seg.frames[local_t]),
                "size": len(members),
                "weighted_contacts": float(series["weighted"][local_t]),
                "contact_density": float(series["density"][local_t]),
                "mean_degree": float(series["degree"][local_t]),
                "rg": float(series["rg"][local_t]),
            }
            if seg.compositions is not None and names:
                for i, name in enumerate(names):
                    row[f"n_{name}"] = int(seg.compositions[local_t][i])
            if smallworld_min_size is not None:
                sw = None
                if len(members) >= int(smallworld_min_size):
                    sw = _smallworld_terms(cache, seg, k, local_t, members, inter_thresh,
                                           n_rand_smallworld, seed)
                for key in ("S", "C", "L", "Cr", "Lr"):
                    row[f"smallworld_{key}"] = float(getattr(sw, key)) if sw is not None else np.nan
            rows.append(row)
    cols = ["segment_id", "lineage_id", "frame_idx", "frame", "size", "weighted_contacts",
            "contact_density", "mean_degree", "rg"] + [f"n_{name}" for name in names]
    if smallworld_min_size is not None:
        cols += [f"smallworld_{key}" for key in ("S", "C", "L", "Cr", "Lr")]
    return pd.DataFrame(rows, columns=cols)


def compute_lineage_features(segment_features: pd.DataFrame) -> pd.DataFrame:
    """Aggregate segment features to lineage-level predictors.

    Per-frame quantities (size, contact density, degree, weighted contacts,
    Rg) are pooled over all segment-frames of the lineage, i.e. each segment's
    mean is weighted by its duration (Rg by its frames with a defined Rg,
    ``n_rg_frames``); the small-world S is weighted by the
    number of scored snapshots.  Per-segment quantities (growth rate, contact
    persistence, exchange fraction) are plain means over segments.
    """
    if segment_features.empty:
        return pd.DataFrame(columns=[
            "lineage_id", "n_segments", "total_segment_duration", "max_size", "mean_size",
            "mean_growth_rate", "mean_contact_density", "mean_degree", "mean_weighted_contacts",
            "mean_rg", "mean_contact_persistence", "mean_exchange_fraction", "mean_smallworld_S",
            "n_smallworld_snapshots"])

    def pooled(sub, col, wcol):
        x = sub[col].to_numpy(float)
        w = sub[wcol].to_numpy(float)
        ok = np.isfinite(x) & (w > 0)
        return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan

    # rows from a table made before 3.10.1 have no n_rg_frames (or NaN after a
    # concatenation with a current table): weight them by duration and warn
    has_old_rows = ("n_rg_frames" not in segment_features.columns
                    or bool(segment_features["n_rg_frames"].isna().any()))
    if has_old_rows:
        segment_features = segment_features.copy()
        if "n_rg_frames" not in segment_features.columns:
            segment_features["n_rg_frames"] = np.nan
        old = segment_features["n_rg_frames"].isna()
        segment_features.loc[old, "n_rg_frames"] = segment_features.loc[old, "duration"]
        import warnings

        warnings.warn(
            "segment rows without n_rg_frames (made before coana 3.10.1): their Rg is pooled "
            "by segment duration and small-world S by n_smallworld_snapshots, which there "
            "may count undefined scores; segments with missing frames are then misweighted. "
            "Recompute the table with compute_segment_features for exact pooling.",
            UserWarning, stacklevel=2)
    rows = []
    for lid, sub in segment_features.groupby("lineage_id", dropna=False, sort=True):
        rows.append({
            "lineage_id": lid,
            "n_segments": int(len(sub)),
            "total_segment_duration": int(sub["duration"].sum()),
            "max_size": sub["max_size"].max(),
            "mean_size": pooled(sub, "mean_size", "duration"),
            "mean_growth_rate": sub["growth_rate"].mean(),
            "mean_contact_density": pooled(sub, "mean_contact_density", "duration"),
            "mean_degree": pooled(sub, "mean_degree", "duration"),
            "mean_weighted_contacts": pooled(sub, "mean_weighted_contacts", "duration"),
            "mean_rg": pooled(sub, "mean_rg", "n_rg_frames"),
            "mean_contact_persistence": sub["contact_persistence"].mean(),
            "mean_exchange_fraction": sub["exchange_fraction"].mean(),
            "mean_smallworld_S": pooled(sub, "mean_smallworld_S", "n_smallworld_snapshots"),
            "n_smallworld_snapshots": int(sub["n_smallworld_snapshots"].sum()),
        })
    return pd.DataFrame(rows)


def build_feature_table(cache: ContactCache, result: LineageTrackingResult, *, inter_thresh: int, include_commitment: bool = True) -> pd.DataFrame:
    """One-call segment feature table, optionally joined with commitment scores."""
    features = compute_segment_features(cache, result, inter_thresh=inter_thresh)
    if not include_commitment:
        return features
    from .commitment import build_commitment_feature_table

    return build_commitment_feature_table(result, features)


__all__ = [
    "segment_as_pathway",
    "segment_timeseries",
    "segment_contact_persistence",
    "segment_exchange_fraction",
    "compute_segment_features",
    "compute_lineage_features",
    "build_feature_table",
]
