# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""What every column of CoAna's tables means.

A table is only useful if the reader knows what its columns are, and a column
name in a CSV cannot say whether a length is in angstrom, whether a time is in
frames, or whether a count is per interval. This module keeps those answers
beside the code that writes them, so the manual, the HTML report and
``coana columns`` all give the same description.

``describe("mean_rg")`` returns one sentence. ``columns_of("survival_table")``
lists a table's columns in the order they are written.
"""
from __future__ import annotations

from typing import Dict, List

#: Suffixes shared by many columns, applied when a name has no entry of its own.
_SUFFIXES = (
    ("_lo", "lower end of the confidence interval for {stem}"),
    ("_hi", "upper end of the confidence interval for {stem}"),
    ("_se", "standard error of {stem}"),
)

#: Prefixes of generated column families (one column per event type or species).
_PREFIXES = (
    ("events_", "how many {rest} ends happened at this time"),
    ("cif_", "cumulative incidence of {rest}: the fraction of oligomers that have ended "
             "this way by this time, with the competing ends accounted for"),
    ("cumhaz_", "Nelson-Aalen cumulative hazard for {rest} ends"),
    ("rate_", "rate of {rest} per oligomer per unit of time, from the exposure of this size"),
    ("n_", "number of {rest}"),
    ("mean_", "mean of {rest} over the frames of the record"),
    ("frac_", "fraction of {rest}"),
)

DESCRIPTIONS: Dict[str, str] = {
    # --- identity ---------------------------------------------------------- #
    "segment_id": "identifier of the segment: one oligomer followed between two events.",
    "lineage_id": "identifier of the lineage the segment belongs to: a root and everything "
                  "that descended from it.",
    "lineage_label": "human-readable name of the lineage.",
    "root_id": "identifier of the root: a cluster of the first analysed frame, or a later birth.",
    "representative_segment_id": "the segment that stands for the lineage, the largest one.",
    "label": "name of the tracked oligomer in the legacy tracker's numbering.",
    "group": "the group this row belongs to, from `--by` (all rows together when no grouping was asked).",
    "species": "species name, as given to `precompute --species`.",
    "cache": "path of the cache the row was computed from.",
    "run": "name of the run, taken from the cache file.",

    # --- time and frames ---------------------------------------------------- #
    "frame": "frame number as it is stored in the trajectory.",
    "start_frame": "first trajectory frame in which the oligomer was present.",
    "end_frame": "last trajectory frame in which it was present.",
    "start_idx": "index of the first analysed frame (counts analysed frames, not trajectory frames, "
                 "so a strided cache counts in steps of the stride).",
    "end_idx": "index of the last analysed frame.",
    "root_start_idx": "analysed-frame index at which the root first appeared.",
    "duration": "lifetime in analysed frames, counted inclusively, so a one-frame oligomer has duration 1.",
    "time": "lifetime in physical time, that is duration times `--dt`; in frames when no `--dt` was given.",
    "exposure": "total time oligomers of this size were at risk, the denominator of every rate in the row.",
    "intervals": "how many frame-to-frame steps contributed to that exposure.",
    "frames_to_target_start": "analysed frames from the root's first frame to the first frame of the "
                              "segment that reached the target.",
    "frames_to_threshold": "analysed frames from the root's first frame to the frame in which the target "
                           "size was first reached.",
    "target_start_idx": "analysed-frame index at which the target segment began.",
    "target_threshold_idx": "analysed-frame index at which the target size was first reached.",
    "first_large_merge_idx": "analysed-frame index of the first merge with an outside oligomer that was "
                             "itself large.",

    # --- size and composition ------------------------------------------------ #
    "size": "number of chains in the oligomer.",
    "initial_size": "size in the first frame of the record.",
    "final_size": "size in the last frame of the record.",
    "max_size": "largest size reached.",
    "mean_size": "mean size over the frames of the record.",
    "target_start_size": "size of the target segment when it began.",
    "largest_outside_merged": "size of the largest outside oligomer this root merged with.",
    "n_segments": "number of segments in the lineage.",
    "total_segment_duration": "the lineage's segment lifetimes added together, in analysed frames; segments that coexisted are counted once each, so this can exceed the lineage's own duration.",
    "n_events": "number of events on the lineage.",
    "n_chains_gained": "chains the oligomer gained at this event.",
    "n_chains_lost": "chains it lost.",
    "composition": "how many chains of each species the oligomer holds.",

    # --- events and censoring ------------------------------------------------- #
    "start_event": "what started the segment: a birth, or the event that produced it.",
    "end_event": "how the segment ended: `merge`, `split`, `split_merge` (chains were exchanged both ways), "
                 "`rearrangement`, `death` (it dissolved), or `censored` when the run ended first.",
    "observed": "1 when the end was seen, 0 when the record was cut off by the end of the run.",
    "left_censored": "the oligomer already existed in the first analysed frame, so its age is unknown.",
    "right_censored": "the run ended while the oligomer still existed, so its lifetime is a lower bound.",
    "censored": "how many records were censored at this time.",
    "events": "how many ends of any kind happened at this time.",
    "at_risk": "how many oligomers were still being followed just before this time.",

    # --- fates ----------------------------------------------------------------- #
    "classification": "fate of the lineage: on-pathway, off-pathway or uncertain.",
    "class_label": "the fate as it is printed and drawn.",
    "target_reached": "whether any segment of the lineage satisfied the target-state rule.",
    "reaches_target": "whether this root reached the target at all.",
    "reaches_first_target": "whether this root was the first to reach it.",
    "target_segment": "the segment that satisfied the target rule.",
    "threshold_segment": "the segment that first reached the target size.",
    "merged_with_outside_large": "the root merged with an oligomer that was itself large, so the target was "
                                 "not reached by its own growth alone.",
    "merged_on_route_to_target": "that merge happened before the target was reached.",
    "persistence_score": "fraction of the lineage's life spent above the target size.",
    "growth_score": "how much of the lineage's size change was growth rather than loss.",
    "contribution_score": "largest fraction of a target oligomer that came from this lineage.",
    "target_contribution_score": "contribution to the target oligomer specifically.",
    "trap_score": "how long the lineage stayed at a size below the target.",
    "reversibility_score": "fraction of the lineage's events that undid an earlier one.",
    "structural_score": "how compact the lineage's oligomers were, relative to the run.",

    # --- contacts and structure --------------------------------------------------- #
    "contact_density": "inter-chain contacts as a fraction of the chain pairs that could touch.",
    "mean_contact_density": "mean contact density over the frames of the record.",
    "mean_degree": "mean number of partner chains per chain.",
    "mean_weighted_contacts": "mean number of residue-residue contacts between chains.",
    "initial_weighted_contacts": "residue-residue contacts in the first frame of the record.",
    "final_weighted_contacts": "residue-residue contacts in the last frame.",
    "contact_persistence": "fraction of chain pairs in contact that were still in contact one frame later.",
    "exchange_fraction": "fraction of the oligomer's chains that were replaced during its life.",
    "n_chain_exchanges": "how many times a chain left and another joined.",
    "mean_rg": "mean radius of gyration of the oligomer, in angstrom.",
    "initial_rg": "radius of gyration in the first frame, in angstrom.",
    "final_rg": "radius of gyration in the last frame, in angstrom.",
    "n_rg_frames": "frames in which the radius of gyration could be computed.",
    "growth_rate": "chains gained per analysed frame, from a straight-line fit.",
    "size_slope": "slope of size against frame index, the same fit in frames.",

    # --- small world ------------------------------------------------------------------ #
    "mean_smallworld_S": "small-world index S = (C/C_random)/(L/L_random) of the contact network: above 1 "
                         "means more clustered and no less connected than chance.",
    "mean_smallworld_C": "mean clustering coefficient of the contact network.",
    "mean_smallworld_L": "mean shortest path length in the contact network.",
    "mean_smallworld_Cr": "the same clustering coefficient for the random networks it is compared with.",
    "mean_smallworld_Lr": "the same path length for those random networks.",
    "n_smallworld_snapshots": "how many frames the small-world index was computed in.",

    # --- survival ------------------------------------------------------------------------ #
    "survival": "Kaplan-Meier estimate of the fraction of oligomers still alive at this time.",
    "se": "Greenwood standard error of the survival estimate.",
    "ci_lower": "lower end of the log-log confidence band for the survival estimate.",
    "ci_upper": "upper end of that band.",
    "cumulative_hazard": "Nelson-Aalen cumulative hazard of ending in any way.",
    "cumulative_hazard_se": "standard error of the cumulative hazard.",
    "rate_any": "rate of ending in any way, per oligomer per unit of time.",
    "mean_chains_gained": "mean number of chains gained per growth step at this size.",
    "mean_chains_lost": "mean number of chains lost per shrink step at this size.",

    # --- species, chemistry, partition ------------------------------------------------------- #
    "partition_coefficient": "mole fraction of the species inside the largest assembly over its mole "
                             "fraction in the box; 1 means no preference.",
    "partition_spread": "spread of the partition coefficient over the frames it was measured in.",
    "n_free": "chains not in contact with any other chain.",
    "n_bound": "chains in contact with at least one other chain.",
    "bound_fraction": "fraction of chains that are bound.",
    "hydrophobic": "inter-chain contacts between hydrophobic residues.",
    "polar": "inter-chain contacts involving a polar residue.",
    "salt_bridge": "inter-chain contacts between oppositely charged residues.",
    "other": "inter-chain contacts that fall in none of the named channels.",
    "total": "all inter-chain contacts of the row.",
    "fraction": "this channel as a fraction of the row's total contacts.",
    "block_a": "residue block of the first species, numbered from the start of the chain.",
    "block_b": "residue block of the second species.",
    "contacts": "residue-residue contacts counted for this pair.",
    "enrichment": "observed contacts over what random pairing of the same blocks would give.",
    "log2_enrichment": "the same enrichment as a base-2 logarithm, so 1 means twice as many.",

    # --- mechanism -------------------------------------------------------------------------- #
    "visit_id": "identifier of one visit of a guest chain to an assembly.",
    "guest_chain": "the chain whose visit the row describes.",
    "role": "what the visit was: incorporated, catalytic, pre-commitment or bystander.",
    "present_at_commitment": "the guest was in the assembly when it reached the commitment size.",
    "present_at_end": "the guest was still in it at the end of the run.",

    # --- convergence -------------------------------------------------------------------------- #
    "observable": "the quantity tested for a steady state.",
    "geweke_z": "Geweke statistic comparing an early and a late window; |z| above 2 is a warning.",
    "drift_slope": "slope of the late window, per analysed frame.",
    "drift_se": "standard error of that slope, corrected for autocorrelation.",
    "converged": "whether the observable passed both the Geweke and the drift test.",
}

#: Which columns each table writes, in order. Used by the manual's reference.
TABLES: Dict[str, List[str]] = {
    "lineages": ["lineage_id", "classification", "class_label", "target_reached", "n_segments", "n_events",
                 "max_size", "duration", "start_frame", "end_frame", "persistence_score", "growth_score",
                 "target_contribution_score", "contribution_score", "trap_score", "reversibility_score",
                 "structural_score", "representative_segment_id", "left_censored", "right_censored"],
    "lifetimes": ["segment_id", "lineage_id", "lineage_label", "start_idx", "end_idx", "start_frame",
                  "end_frame", "start_event", "end_event", "duration", "time", "observed", "left_censored",
                  "right_censored", "initial_size", "max_size", "final_size"],
}


def describe(column: str) -> str:
    """One sentence about ``column``, or a plain fallback when it is not known."""
    name = str(column)
    if name in DESCRIPTIONS:
        return DESCRIPTIONS[name]
    for suffix, template in _SUFFIXES:
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            if stem in DESCRIPTIONS:
                return template.format(stem=f"`{stem}`")
    for prefix, template in _PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            rest = name[len(prefix):].replace("_", " ")
            return template.format(rest=rest)
    return "(not documented in this version; see the command's `--help`)"


def columns_of(table: str) -> List[str]:
    """The columns ``table`` writes, in order."""
    if table not in TABLES:
        raise KeyError(f"unknown table '{table}'; known: {', '.join(sorted(TABLES))}")
    return list(TABLES[table])


def undocumented(columns) -> List[str]:
    """Which of ``columns`` have no description of their own or by pattern."""
    return [c for c in columns if describe(c).startswith("(not documented")]
