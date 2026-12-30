# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""What every column of CoAna's tables means.

A table is only useful if the reader knows what its columns are, and a column
name in a CSV cannot say whether a length is in angstrom, whether a time is in
frames, or whether a count is per interval. This module keeps those answers
beside the code that writes them, so every description comes from one place.

``describe("mean_rg")`` returns one sentence; it also understands the generated
families (``rate_merge``, ``cif_death``, ``K_aSyn``) and their ``_lo``/``_hi``
confidence bounds. ``columns_of("lineages")`` lists a table's columns in the
order they are written, for the tables named in ``TABLES``. The manual's column
reference is generated from this module, and a test checks it against the
columns the commands really write.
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
    ("K_", "partition coefficient of species {rest}: its mole fraction inside the largest assembly "
           "over its mole fraction in the box, so 1 means no preference"),
    ("bound_fraction_", "fraction of the chains of species {rest} that are bound"),
    ("largest_", "chains of species {rest} in the largest oligomer of the frame"),
    ("contacts_", "residue contacts between chains of species {rest}"),
)

DESCRIPTIONS: Dict[str, str] = {
    # --- identity ---------------------------------------------------------- #
    "segment_id": "identifier of the segment: one oligomer followed between two events.",
    "lineage_id": "identifier of the lineage the segment belongs to: one connected component of "
                  "the segment graph, so a lineage can hold several roots and every segment "
                  "belongs to exactly one lineage.",
    "lineage_label": "the lineage's fate class, used to group the survival curves "
                     "(on-pathway, off-pathway or uncertain).",
    "root_id": "identifier of the root: a cluster of the first analysed frame, or a later birth.",
    "representative_segment_id": "the segment that stands for the lineage: the longest-lived one, "
                                 "and among equals the largest.",
    "label": "name of the tracked oligomer in the legacy tracker's numbering.",
    "group": "the group this row belongs to, from `--by` (all rows together when no grouping was asked).",
    "species": "species name, as given to `precompute --species`.",
    "path": "path of the cache the row was computed from.",

    # --- time and frames ---------------------------------------------------- #
    "frame": "frame number as it is stored in the trajectory.",
    "start_frame": "first trajectory frame in which the oligomer was present.",
    "end_frame": "last trajectory frame in which it was present.",
    "start_idx": "index of the first analysed frame (counts analysed frames, not trajectory frames, "
                 "so a strided cache counts in steps of the stride).",
    "end_idx": "index of the last analysed frame.",
    "root_start_idx": "analysed-frame index at which the root first appeared.",
    "duration": "lifetime in analysed frames, counted inclusively, so a one-frame oligomer has duration 1.",
    "time": "in `lifetimes.csv`, the observed lifetime in physical time: `duration * --dt`, or "
            "`(duration - 1) * --dt` when the record was cut off by the end of the run, because the "
            "last frame only says the oligomer was still there. In `survival_table.csv` it is the grid "
            "of event times instead, starting at 0. Without `--dt` both are in analysed frames.",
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
    "n_chains": "chains of the species in the whole box.",

    # --- events and censoring ------------------------------------------------- #
    "start_event": "what started the segment: a birth, or the event that produced it.",
    "end_event": "how the segment ended: `merge`, `split`, `split_merge` (chains were exchanged both ways), "
                 "`rearrangement`, `death` (it dissolved), or `terminal` when the run ended while it was "
                 "still there.",
    "observed": "True when the end was seen, False when the record was cut off by the end of the run.",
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
    "persistence_score": "the lineage's duration as a fraction of the whole trajectory, so 1 means it "
                         "existed in every analysed frame.",
    "growth_score": "`(max_size - initial_size) / initial_size`: how many times over the lineage grew from "
                    "the size it started at.",
    "contribution_score": "the largest fraction of a *segment's own chains* that are later found together "
                          "in one target oligomer, taken over the lineage's segments (the size of that "
                          "overlap divided by the segment's own size), and 1 when the lineage reached the "
                          "target itself. "
                          "A dimer that joins a 20-mer therefore scores 1, not 0.1.",
    "target_contribution_score": "the same number as `contribution_score`; both columns are written so that "
                                 "older scripts keep working.",
    "trap_score": "a composite index in [0, 1] of being stuck: 0.45 * low contribution + 0.25 * low growth "
                  "+ 0.20 * reversibility + 0.10 * death rate.",
    "reversibility_score": "how often the lineage's size changed direction: the mean fraction of its "
                           "segments' size steps that reversed the previous one.",
    "structural_score": "mean inter-chain contact density of the lineage's representative segment; it is not "
                        "normalised against the rest of the run.",

    # --- roots (`compare-roots`) ------------------------------------------------ #
    "born_in_first_frame": "the root was already there in the first analysed frame, so nothing is known "
                           "about how it formed.",
    "birth_frame": "trajectory frame in which the root appeared.",
    "frames_to_target": "analysed frames from the root's first frame to the frame in which its descendants "
                        "first reached the target size; empty when it never did.",
    "forward_max_size": "largest size reached by anything descended from this root.",
    "forward_end_idx": "analysed-frame index at which its last descendant ended.",
    "forward_span": "analysed frames from the root's first frame to that end.",
    "alive_at_end": "a descendant of the root still existed in the last analysed frame.",
    "fate": "the fate of the root's own line: on-pathway, off-pathway or uncertain.",
    "chains": "the chains the root was made of when it was born.",
    "ref_root_id": "the root of the reference analysis this one was matched to, or empty when there is none.",
    "ref_fate": "the fate that matched root had in the reference analysis, so the two can be compared.",

    # --- per-frame records (`features --timeseries`) ----------------------------- #
    "frame_idx": "index of the analysed frame, counting from 0.",
    "weighted_contacts": "residue-residue contacts per chain pair in this frame.",
    "rg": "radius of gyration of the oligomer in this frame, in angstrom.",
    "smallworld_S": "small-world index of its contact network in this frame.",
    "smallworld_C": "clustering coefficient of that network.",
    "smallworld_L": "mean shortest path length in it.",
    "smallworld_Cr": "the clustering coefficient of the random networks it is compared with.",
    "smallworld_Lr": "the path length of those random networks.",
    "length_share": "the region's share of the sequence, the denominator of its enrichment.",

    # --- comparing runs (`compare`) ---------------------------------------------- #
    "frame_first": "first trajectory frame of the run.",
    "frame_last": "last trajectory frame of the run.",
    "largest_cluster_max": "the largest oligomer the run ever reached.",
    "largest_cluster_final": "the largest oligomer in the final frame.",
    "largest_cluster_late": "mean largest oligomer over the late fraction of the run (`--last-fraction`).",
    "largest_cluster_sem": "standard error of that late mean, corrected for autocorrelation.",
    "ninter_late": "mean inter-chain contacts over the same late window.",
    "bound_fraction_late": "mean fraction of chains bound over the late window.",
    "on_fraction": "fraction of the run's roots whose line is on-pathway.",
    "on_fraction_pure": "the same fraction among roots of a single species.",
    "on_fraction_hetero": "the same among roots that already held more than one species.",
    "hetero_lineage_fraction": "fraction of lineages that hold more than one species.",
    "lineage_min_duration": "the `--lineage-min-duration` the comparison was run with.",
    "lineage_warnings": "warnings the lineage build raised for this run, joined by semicolons.",

    # --- contacts and structure --------------------------------------------------- #
    "contact_density": "inter-chain contacts as a fraction of the chain pairs that could touch.",
    "mean_contact_density": "mean contact density over the frames of the record.",
    "mean_degree": "mean number of partner chains per chain.",
    "mean_weighted_contacts": "mean residue-residue contacts per chain pair (the total divided by "
                              "n(n-1)/2), averaged over the frames of the record.",
    "initial_weighted_contacts": "residue-residue contacts per chain pair in the first frame of the record.",
    "final_weighted_contacts": "the same in the last frame.",
    "contact_persistence": "of the frames in which two chains were both in the oligomer, the fraction in "
                           "which they were in contact, averaged over its pairs.",
    "exchange_fraction": "fraction of the oligomer's chains that were replaced during its life.",
    "mean_rg": "mean radius of gyration of the oligomer, in angstrom.",
    "initial_rg": "radius of gyration in the first frame, in angstrom.",
    "final_rg": "radius of gyration in the last frame, in angstrom.",
    "n_rg_frames": "frames in which the radius of gyration could be computed.",
    "growth_rate": "chains gained per analysed frame between the first and the last frame of the record: "
                   "`(final_size - initial_size) / (duration - 1)`.",
    "size_slope": "least-squares slope of size against analysed-frame index, which unlike `growth_rate` "
                  "uses every frame in between.",

    # --- small world ------------------------------------------------------------------ #
    "mean_smallworld_S": "small-world index S = (C/C_random)/(L/L_random) of the contact network, over its "
                         "largest connected component. Above 1 says clustering has gained more against "
                         "chance than path length has lost, not that either one is better on its own.",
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
    "rate_any": "rate of *any* change at this size, per oligomer per unit of time: growth and shrinkage "
                "as well as every way of ending.",
    "mean_chains_gained": "mean number of chains gained per growth step at this size.",
    "mean_chains_lost": "mean number of chains lost per shrink step at this size.",

    # --- the whole system, per frame (`*_contact_stats.csv`, `species.csv`) --- #
    "n_free": "chains not in contact with any other chain.",
    "n_bound": "chains in contact with at least one other chain.",
    "nintra": "residue-residue contacts inside chains, after `--intra-exclude`.",
    "ninter": "residue-residue contacts between different chains.",
    "ntotal": "all residue-residue contacts counted in the frame, inside and between chains.",
    "n_clusters": "oligomers of at least two chains in this frame.",
    "n_hetero_clusters": "of those, the ones that hold more than one species.",
    "largest_size": "chains in the largest oligomer of the frame.",
    "largest_score": "the value by which that largest oligomer was chosen (its size, or the count of the "
                     "species named by `--size-species`).",
    "largest_A": "chains of species A in that largest oligomer (one column per species).",
    "largest_B": "chains of species B in it.",
    "n_pure_A_clusters": "oligomers made of species A alone (one column per species).",
    "n_A_in_hetero": "chains of species A sitting in oligomers that hold more than one species.",
    "contacts_A_A": "residue contacts between two chains of species A in this frame.",
    "contacts_A_B": "residue contacts between a chain of A and a chain of B.",
    "contacts_B_B": "residue contacts between two chains of species B.",

    # --- partition (`partition.csv`) ----------------------------------------- #
    "K_mean": "partition coefficient K of the species, averaged over the frames used: its mole fraction "
              "inside the largest assembly over its mole fraction in the box, so 1 means no preference.",
    "K_sd": "standard deviation of K over those frames.",
    "K_sem": "standard error of `K_mean`, corrected for autocorrelation (this is the one to quote).",
    "K_sem_naive": "the uncorrected standard error, which treats consecutive frames as independent and is "
                   "therefore too small.",
    "K_tau": "integrated autocorrelation time of the K series, in retained samples.",
    "K_n_eff": "effective number of independent samples, `n / (2 * K_tau)`.",
    "K_n_dropped": "frames in which K could not be measured and were dropped before the autocorrelation "
                   "was estimated; when it is non-zero the retained samples are not adjacent in time.",
    "frames_used": "frames that contributed to `K_mean`.",
    "degenerate": "True when K carries no information, which is the case with a single species.",
    "K_host_ranked": "the same K with the host assembly chosen by rank instead of by size.",
    "rank_agreement": "fraction of frames in which both rules pick the same assembly.",

    # --- chemistry (`chemistry.csv`) ----------------------------------------- #
    "class_a": "residue class of the first partner (apolar, polar, cation, anion, special).",
    "class_b": "residue class of the second partner.",
    "channel": "the physical interaction this class pair stands for: `cation-anion` is the salt-bridge "
               "channel, `apolar-apolar` the hydrophobic one, and so on.",
    "mean_all": "mean contacts of this class pair per frame, over the whole trajectory.",
    "mean_late": "the same mean over the late tail of the trajectory only.",
    "fraction_late": "`mean_late` as a fraction of the row's total late contacts.",

    # --- hotspots (`hotspots.csv`) ------------------------------------------- #
    "resid": "residue number, counted from 1 along the chain.",
    "partner": "the species on the other side of the contact.",
    "contacts": "residue-residue contacts counted for this row.",
    "fraction": "this row's contacts as a fraction of the interface it belongs to.",
    "region": "the named stretch of sequence the residue falls in, from `--regions`.",
    "contact_share": "the region's contacts as a fraction of the interface.",
    "enrichment": "`contact_share` divided by the region's share of the sequence, so 1 means a region "
                  "carries exactly as much of the interface as its length would give it.",
    "block": "index of the time block, written by `hotspot_block_dataframe` "
             "(`--hotspot-blocks` divides the trajectory into equal blocks).",
    "frame_lo": "first trajectory frame of that block.",
    "frame_hi": "last trajectory frame of it.",
    "log2_enrichment_on_vs_off": "base-2 logarithm of how much more often a pair of chains is in contact "
                                 "inside on-pathway lineages than inside off-pathway ones (the contact "
                                 "hotspot figure); 1 means twice as often.",

    # --- mechanism (`mechanism.csv`): one row per guest visit ----------------- #
    "chain": "the guest chain whose visit the row describes.",
    "host_at_entry": "host chains in the assembly when the guest arrived.",
    "host_at_exit": "host chains in it when the guest left.",
    "host_max_during": "the most host chains the assembly held while the guest was there.",
    "host_growth_during": "host chains gained between the guest's arrival and its departure.",
    "host_growth_after": "host chains gained in the follow-up window after the guest left.",
    "committed": "whether the assembly reached the commitment size during the visit.",
    "commit_idx": "analysed-frame index of that commitment.",
    "commit_frame": "trajectory frame of it.",
    "present_at_commit": "the guest was in the assembly in the commitment frame.",
    "joined_after_commit": "the guest arrived only after the assembly had committed.",
    "survives_to_end": "the guest was still in the assembly at the end of the lineage.",
    "reason": "the sentence behind `classification`: which numbers put the visit in that class.",
    "later_commit_idx": "analysed-frame index of a commitment that happened only after the guest left; "
                        "data rather than a verdict, since one visit cannot show causation.",
    "later_commit_frame": "trajectory frame of that later commitment.",
    "departure_to_commit_lag": "analysed frames between the guest leaving and that later commitment.",

    # --- convergence (`converged.csv`) ---------------------------------------- #
    "observable": "the quantity tested for a steady state.",
    "n_frames": "frames the test used.",
    "mean": "mean of the observable over those frames.",
    "sd": "standard deviation of the observable.",
    "sem_naive": "standard error that treats consecutive frames as independent; for a correlated series "
                 "it can be many times too small.",
    "sem_corrected": "block-averaged standard error, which accounts for the correlation (quote this one).",
    "autocorr_time": "integrated autocorrelation time tau, in analysed frames.",
    "n_effective": "independent samples the series is worth, `n / (2 * tau)`.",
    "geweke_z": "Geweke statistic comparing an early and a late window; above 2 in absolute size is "
                "a warning.",
    "drift_per_1000_frames": "slope of a straight line through the late window, per 1000 analysed frames.",
    "relative_drift": "the change across the late window as a fraction of the mean.",
    "converged": "whether the observable passed both the Geweke and the drift test.",
    "notes": "the sentences the test printed, joined by semicolons.",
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


#: What ``describe`` says about a name it does not know.
UNKNOWN = "(not documented in this version; see the command's `--help`)"


def describe(column: str) -> str:
    """One sentence about ``column``, or a plain fallback when it is not known.

    A suffix is stripped whenever the stem can be described at all, by name or
    by pattern: ``rate_merge_lo`` is the confidence bound of ``rate_merge``,
    which only the ``rate_`` pattern knows about. Requiring the stem to have an
    entry of its own turned every confidence bound of a generated family into
    nonsense ("rate of merge lo").
    """
    name = str(column)
    if name in DESCRIPTIONS:
        return DESCRIPTIONS[name]
    for suffix, template in _SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            stem = name[: -len(suffix)]
            if not describe(stem).startswith("(not documented"):
                return template.format(stem=f"`{stem}`")
    for prefix, template in _PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            rest = name[len(prefix):].replace("_", " ")
            return template.format(rest=rest)
    return UNKNOWN


def columns_of(table: str) -> List[str]:
    """The columns ``table`` writes, in order."""
    if table not in TABLES:
        raise KeyError(f"unknown table '{table}'; known: {', '.join(sorted(TABLES))}")
    return list(TABLES[table])


def undocumented(columns) -> List[str]:
    """Which of ``columns`` have no description of their own or by pattern."""
    return [c for c in columns if describe(c) == UNKNOWN]
