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

import re
from typing import Dict, List, Optional

#: Suffixes shared by many columns, applied when a name has no entry of its own.
#: Families whose members carry ``_lo``/``_hi`` confidence bounds. A suffix is
#: only read as a bound inside one of these: ``resid_lo`` is the first residue
#: of a region, not the lower end of a confidence interval for a residue.
_BOUNDED = ("rate_", "cif_", "cumhaz_")

#: ``compare --group-by`` adds these to every metric it averages over runs.
_GROUP_STATS = {
    "mean": "mean of {stem} over the runs of the group",
    "sd": "standard deviation of {stem} over those runs",
    "sem": "standard error of that mean, `sd / sqrt(n)`",
    "n": "how many runs had a finite {stem}",
}

#: The columns one species generates, as (name pattern, description). Matched
#: by name when the species are known, so any name the spec accepts works.
_SPECIES_FAMILIES = (
    ("n_{s}", "chains of species {rest} in this record"),
    ("peak_{s}", "chains of species {rest} in the largest state the lineage ever reached, counted in "
                 "that state: it is the composition at the peak, not the most chains of this "
                 "species the lineage ever held"),
    ("largest_{s}", "chains of species {rest} in the frame's chosen largest oligomer"),
    ("K_{s}", "partition coefficient of species {rest}: its mole fraction inside the chosen assembly "
              "over its mole fraction in the box, so 1 means no preference. In `compare.csv` it is "
              "the mean over the late window"),
    ("K_{s}_sd", "standard deviation of that partition coefficient over the frames measured"),
    ("K_{s}_host_ranked", "the same partition coefficient with the assembly chosen by the majority "
                          "species alone"),
    ("x_{s}", "mole fraction of species {rest} inside the chosen assembly"),
    ("n_free_{s}", "chains of species {rest} with no contact at the requested threshold"),
    ("n_bound_{s}", "chains of species {rest} with at least one contact at that threshold"),
    ("bound_fraction_{s}", "fraction of the chains of species {rest} that are bound, averaged over "
                           "the late window at the requested threshold"),
    ("n_pure_{s}_clusters", "oligomers made of species {rest} alone"),
    ("n_{s}_in_hetero", "chains of species {rest} in oligomers that hold more than one species"),
    ("n_{s}_at_birth", "chains of species {rest} in the root when it was born"),
)

_SUFFIXES = (
    ("_se", "standard error of {stem}"),
)

#: Ordered patterns, tried after the literal names. ``{rest}`` is what the
#: pattern captured, with underscores turned into spaces. The species families
#: are patterns rather than entries because a species is named by the user:
#: ``K_aSyn`` has to work as well as ``K_A``.
_PATTERNS = (
    (r"^events_(?P<rest>[a-z_]+)$", "how many {rest} ends happened at this time"),
    (r"^cif_(?P<rest>[a-z_]+)$", "cumulative incidence of {rest}: the fraction of oligomers that have "
                                "ended this way by this time, with the competing ends accounted for"),
    (r"^cumhaz_(?P<rest>[a-z_]+)$", "Nelson-Aalen cumulative hazard for {rest} ends"),
    (r"^rate_(?P<rest>[a-z_]+)$", "rate of {rest} per oligomer per unit of time, from the exposure of "
                                 "this size"),
    (r"^K_(?P<rest>[A-Za-z0-9]+)$", "partition coefficient of species {rest}: its mole fraction inside "
                                    "the largest assembly over its mole fraction in the box, so 1 means "
                                    "no preference"),
    (r"^K_(?P<rest>[A-Za-z0-9]+)_sd$", "standard deviation of the partition coefficient of species "
                                       "{rest} over the frames measured"),
    (r"^K_(?P<rest>[A-Za-z0-9]+)_host_ranked$", "the partition coefficient of species {rest} with the "
                                                "assembly chosen by the majority species alone"),
    (r"^x_(?P<rest>[A-Za-z0-9]+)$", "mole fraction of species {rest} inside the chosen assembly"),
    (r"^bound_fraction_(?P<rest>[A-Za-z0-9]+)$", "fraction of the chains of species {rest} that are "
                                                 "bound to at least one other chain"),
    (r"^largest_(?P<rest>[A-Za-z0-9]+)$", "chains of species {rest} in the largest oligomer of the frame"),
    (r"^contacts_(?P<a>[A-Za-z0-9]+)_(?P<b>[A-Za-z0-9]+)$", "residue contacts between a chain of species "
                                                            "{a} and a chain of species {b} in this frame"),
    (r"^n_pure_(?P<rest>[A-Za-z0-9]+)_clusters$", "oligomers made of species {rest} alone"),
    (r"^n_(?P<rest>[A-Za-z0-9]+)_in_hetero$", "chains of species {rest} sitting in oligomers that hold "
                                              "more than one species"),
    (r"^n_(?P<rest>[A-Za-z0-9]+)_at_birth$", "chains of species {rest} in the root when it was born"),
    (r"^n_free_(?P<rest>[A-Za-z0-9]+)$", "chains of species {rest} in contact with no other chain"),
    (r"^n_bound_(?P<rest>[A-Za-z0-9]+)$", "chains of species {rest} in contact with at least one other"),
    # Same wording as the species table above: the fallback used to promise the
    # most chains ever held, which is not what the writer records.
    (r"^peak_(?P<rest>[A-Za-z0-9]+)$", "chains of species {rest} in the largest state the lineage "
                                       "ever reached, counted in that state"),
    (r"^n_(?P<rest>[A-Za-z0-9]+)$", "chains of species {rest} in the lineage, or the number of {rest} "
                                    "where {rest} is not a species"),
    # mean_* comes before the fraction rule: mean_exchange_fraction is the mean
    # of exchange_fraction, and the fraction rule read it as a contact channel
    # called "mean exchange".
    (r"^mean_(?P<rest>[a-z_]+)$", "mean of {rest} over the records this table summarises"),
    (r"^(?P<rest>[a-z_]+)_fraction$", "the share of this record that is {rest}"),
    (r"^frac_(?P<rest>[a-z_]+)$", "fraction of {rest}"),
)

#: Which of the patterns above describe a column a species generates. With a
#: table named, only the species families that table writes may answer, and
#: these are skipped unless the table writes them: otherwise the restriction
#: added for ``K_tau`` was undone one step later by the same reading.
_SPECIES_PATTERNS = {
    r"^K_(?P<rest>[A-Za-z0-9]+)$": "K_{s}",
    r"^K_(?P<rest>[A-Za-z0-9]+)_sd$": "K_{s}_sd",
    r"^K_(?P<rest>[A-Za-z0-9]+)_host_ranked$": "K_{s}_host_ranked",
    r"^x_(?P<rest>[A-Za-z0-9]+)$": "x_{s}",
    r"^bound_fraction_(?P<rest>[A-Za-z0-9]+)$": "bound_fraction_{s}",
    r"^largest_(?P<rest>[A-Za-z0-9]+)$": "largest_{s}",
    r"^contacts_(?P<a>[A-Za-z0-9]+)_(?P<b>[A-Za-z0-9]+)$": "contacts_{a}_{b}",
    r"^n_pure_(?P<rest>[A-Za-z0-9]+)_clusters$": "n_pure_{s}_clusters",
    r"^n_(?P<rest>[A-Za-z0-9]+)_in_hetero$": "n_{s}_in_hetero",
    r"^n_(?P<rest>[A-Za-z0-9]+)_at_birth$": "n_{s}_at_birth",
    r"^n_free_(?P<rest>[A-Za-z0-9]+)$": "n_free_{s}",
    r"^n_bound_(?P<rest>[A-Za-z0-9]+)$": "n_bound_{s}",
    r"^peak_(?P<rest>[A-Za-z0-9]+)$": "peak_{s}",
    r"^n_(?P<rest>[A-Za-z0-9]+)$": "n_{s}",
}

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
    "label": "in a tracker table, the name of the oligomer in the legacy numbering; in `compare.csv`, "
             "the name of the run.",
    "group": "the group this row belongs to, from `--by` (all rows together when no grouping was asked).",
    "species": "species name, as given to `precompute --species`. In `compare.csv` it is instead a "
               "summary of the whole layout, such as `Ax12, Bx6`.",
    "path": "path of the cache the row was computed from.",

    # --- time and frames ---------------------------------------------------- #
    "frame": "frame number as it is stored in the trajectory.",
    "start_frame": "first trajectory frame in which the oligomer was present; in `mechanism.csv`, "
                   "the first frame of the guest's visit, which may be well after the assembly "
                   "formed.",
    "end_frame": "last trajectory frame in which it was present.",
    "start_idx": "index of the first analysed frame, counting analysed frames and not trajectory "
                 "frames: on a cache strided by ten it goes up by one per stored frame while "
                 "`start_frame` goes up by ten.",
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
    "target_threshold_idx": "analysed-frame index at which the target size was first reached, among "
                            "the segments that satisfy the whole target rule. A shorter-lived "
                            "oligomer that touched the size earlier is not counted.",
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
    "n_chains": "chains in the whole box: of the species in a per-species table, of every species "
                "together in `compare.csv`.",

    # --- events and censoring ------------------------------------------------- #
    "start_event": "what started the segment: a birth, or the event that produced it.",
    "end_event": "how the segment ended: `merge`, `split`, `split_merge` (chains were exchanged both ways), "
                 "`rearrangement`, `death` (it dissolved), or `terminal` when the run ended while it was "
                 "still there.",
    "observed": "True when the end was seen, False when the record was cut off by the end of the "
                "run. In the per-root table it means a target or dissolution outcome was reached; "
                "reaching the target does not end the oligomer.",
    "left_censored": "the oligomer already existed in the first analysed frame, so its age is unknown.",
    "right_censored": "the run ended while the oligomer still existed, so its lifetime is a lower bound.",
    "censored": "how many records were censored at this time.",
    "events": "how many ends of any kind happened at this time.",
    "at_risk": "how many oligomers were still being followed just before this time.",

    # --- fates ----------------------------------------------------------------- #
    "classification": "in a lineage table, the fate: on-pathway, off-pathway or uncertain. In "
                      "`mechanism.csv` it is the role of the guest's visit instead.",
    "class_label": "the fate as it is printed and drawn.",
    "target_reached": "whether any segment of the lineage satisfied the target-state rule.",
    "reaches_target": "whether this root reached the target at all.",
    "reaches_first_target": "whether the earliest target segment of the whole run descends from this "
                            "root. Several roots can be true at once, because a merged assembly "
                            "descends from all of them.",
    "target_segment": "the segment that satisfied the target rule.",
    "threshold_segment": "the segment that first reached the target size.",
    "merged_with_outside_large": "a descendant of this root that started no later than the earliest "
                                 "reachable target segment merged with an outside oligomer whose "
                                 "final size reached `large_size`. Side branches count, so this "
                                 "alone does not say the target was reached that way; "
                                 "`merged_on_route_to_target` is the one that does.",
    "merged_on_route_to_target": "such a merge lies on the route to the earliest-starting reachable "
                                 "target segment itself, its first frame included. Only `merge` and "
                                 "`split_merge` events count. This is the column to read when the "
                                 "question is whether the assembly grew or was joined.",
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
                           "segments' size steps that reversed the previous one. Steps with no change "
                           "are dropped first, so 2, 3, 3, 2 counts as one rise and one fall and "
                           "scores 1.",
    "structural_score": "mean inter-chain contact density of the lineage's representative segment; it is not "
                        "normalised against the rest of the run.",

    # --- roots (`compare-roots`) ------------------------------------------------ #
    "born_in_first_frame": "the root was already there in the first analysed frame, so nothing is known "
                           "about how it formed.",
    "birth_frame": "trajectory frame in which the root appeared.",
    "frames_to_target": "analysed frames from the root's first frame to the *start* of the first "
                        "segment of its descendants that satisfies the target rule; empty when none "
                        "does. That segment may have been smaller than the target when it began, so "
                        "this can be shorter than the time to the target size.",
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
    "largest_cluster_sem": "standard error of `largest_cluster_late`, measured on the same late "
                           "window and corrected for autocorrelation. Empty when that window holds "
                           "fewer than eight observations, which is too few to estimate the "
                           "correlation from.",
    "ninter_late": "mean inter-chain contacts over the same late window.",
    "bound_fraction_late": "mean fraction of chains bound over the late window.",
    "on_fraction": "fraction of the run's *lineages* that are on-pathway. The directed-fate table "
                   "printed by `coana lineage` reports a fraction of roots under the same name, and "
                   "the two differ: five of six roots can share one of two lineages.",
    "on_fraction_pure": "the same fraction among lineages that hold a single species.",
    "on_fraction_hetero": "the same among lineages that hold more than one.",
    "hetero_lineage_fraction": "fraction of lineages that hold more than one species.",
    "lineage_min_duration": "the `--lineage-min-duration` the comparison was run with.",
    "lineage_warnings": "warnings the lineage build raised for this run, joined by semicolons.",

    # --- contacts and structure --------------------------------------------------- #
    "contact_density": "the fraction of the oligomer's chain pairs that are in contact at the "
                       "requested threshold. It counts pairs, not residue contacts.",
    "mean_contact_density": "mean of `contact_density` over the frames of the record, so still a "
                            "fraction of chain pairs. A lineage row pools the states of all its "
                            "segments, concurrent ones included, each segment weighted by how long "
                            "it lasted.",
    "mean_degree": "mean number of partner chains per chain.",
    "mean_weighted_contacts": "mean residue-residue contacts per chain pair (the total divided by "
                              "n(n-1)/2), averaged over the frames of the record.",
    "initial_weighted_contacts": "residue-residue contacts per chain pair in the first frame of the record.",
    "final_weighted_contacts": "the same in the last frame.",
    "contact_persistence": "of the frames in which two chains were both in the oligomer, the fraction "
                           "in which they were in contact, averaged over the pairs that touched at "
                           "least once. Pairs that shared the oligomer but never touched are left out.",
    "free_fraction": "the share of this species' chains that are free, as the mean over the frames measured: `n_free_mean / n_chains`.",
    "dense_fraction": "the share of the chain centres of that frame sitting in a cell of the density grid counted as dense.",
    "exchange_fraction": "how far the final set of chains is from the first, as a Jaccard distance: "
                         "`1 - shared / union`. Growth alone moves it too, so a dimer that grows into "
                         "a tetramer scores 0.5 with nothing exchanged.",
    "mean_rg": "mean radius of gyration of the oligomer over the frames of the record, in angstrom, "
               "computed from the chain centres weighted equally. It is not an all-atom or "
               "mass-weighted radius of gyration. A lineage row pools its segments, each weighted by "
               "how many finite measurements it contributed.",
    "initial_rg": "radius of gyration in the first frame, in angstrom.",
    "final_rg": "radius of gyration in the last frame, in angstrom.",
    "n_rg_frames": "frames in which the radius of gyration could be computed.",
    "growth_rate": "chains gained per analysed frame between the first and the last frame of the "
                   "record, `(final_size - initial_size) / (duration - 1)`; 0 for a record of one "
                   "frame, which has no interval to measure over.",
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
    "n_smallworld_snapshots": "snapshots in which the small-world index came out finite, measured "
                              "on the largest connected component of each. Snapshots where it is "
                              "undefined are not counted even though they were attempted. A lineage "
                              "row sums this over its segments.",

    # --- survival ------------------------------------------------------------------------ #
    "survival": (
        "Kaplan-Meier estimate of the probability of still being event-free at this time: "
        "the share of records that have not yet ended, with censored records accounted for. "
        "It is not the share still in the risk set, which also falls when a record is "
        "censored. In `survival_table.csv` the event is the end of an oligomer. In "
        "`time_to_target.csv`, where reaching the target and dissolving compete, either one "
        "is the event, so this falling to zero while `cif_target` rises means the roots "
        "arrived, not that they dissolved."
    ),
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
    "n_free": "chains with no inter-chain contact at all, as Stage A stored it.",
    "n_bound": "chains with at least one inter-chain contact, as Stage A stored it: any positive "
               "contact, whatever threshold a later command uses. The report, the campaign table "
               "and the whole-system figure count again at their own threshold, so they can report "
               "fewer bound chains than this.",
    "n_bound_monomers": "chains with at least one contact at the threshold this table was built "
                        "with, so they agree with the clusters counted in the same row.",
    "n_free_monomers": "chains with no contact at that threshold.",
    "nintra": "residue-residue contacts inside chains, after `--intra-exclude`.",
    "ninter": "residue-residue contacts between different chains.",
    "ntotal": "all residue-residue contacts counted in the frame, inside and between chains.",
    "n_clusters": "connected components of at least `--min-size` chains in this frame, two unless "
                   "that option says otherwise.",
    "n_hetero_clusters": "of those, the ones that hold more than one species.",
    "largest_size": "chains in the frame's chosen oligomer: the largest by chain count, or by the "
                    "count of the species named by `--size-species`, which can be a smaller one.",
    "largest_score": "the value by which that largest oligomer was chosen (its size, or the count of the "
                     "species named by `--size-species`).",

    # --- comparing runs, continued ------------------------------------------- #
    "n_runs": "runs pooled into this group.",
    "runs": "their labels: what the caller passed, or a name made from the cache's path.",
    "mixed_columns": "descriptor columns in which the pooled runs differ although they were averaged "
                     "together. When this is not empty the group's mean describes none of the "
                     "conditions, and the command says so. It checks the descriptors, not every "
                     "measured column.",
    "error": "what went wrong for this run, with `--skip-errors`. The command drops the failed rows "
              "before it writes the CSV, so the column can appear while the messages are only on "
              "the screen.",
    "n_on_pathway": "lineages classed on-pathway.",
    "n_off_pathway": "lineages classed off-pathway.",
    "n_lineages": "lineages the run produced after the duration filter.",

    # --- per-size event counts ------------------------------------------------ #
    "n_grow": "steps at this size in which the oligomer gained chains.",
    "n_shrink": "steps in which it lost chains but survived.",
    "n_merge": "ends by merging into another oligomer.",
    "n_split": "ends by splitting apart.",
    "n_split_merge": "ends in which chains were exchanged both ways at once.",
    "n_death": "ends by dissolving into free chains.",
    "n_rearrangement": "ends where the chain set changed without a clean merge or split.",

    # --- per-species, per frame ------------------------------------------------ #
    "resid_lo": "first residue of the region, counted from 1 along the chain.",
    "resid_hi": "its last residue, inclusive.",
    "n_residues": "residues in the region, `resid_hi - resid_lo + 1`.",

    # --- state-transition network (`coana export`) --------------------------- #
    "source": "the state the step started in: an oligomer size, a composition "
              "(`--composition-states`), a capped state such as `>=20`, or `solution`.",
    "target": "the state it ended in, in the same vocabulary. A cluster with no successor gives a "
              "step *to* `solution`, and `solution` is the source of every cluster of the next "
              "frame that no predecessor claimed, the fragments of a split among them: a tetramer "
              "breaking into two dimers writes `4 -> 2` and `solution -> 2`.",
    "count": "how many steps of this kind were seen.",
    "probability": "`count` divided by every outgoing count of this source, worked out before "
                   "`--min-count` drops any row, so it is the conditional probability of the step. "
                   "The probabilities of the rows that survive the filter therefore need not add "
                   "up to 1. A state with no outgoing step keeps a row of zeros in the matrix, "
                   "which this edge table leaves out.",
    "self_transition": "True when the step stayed in the same state, which is most of the steps in a "
                       "slow run.",

    # --- chemistry per oligomer or lineage ----------------------------------- #
    "frames": "in a chemistry table, the segment states this record contributed. In "
              "`--target-roots` it is instead the analysed frames until the outcome, or until the "
              "run ended for a root with none.",
    "mean_contacts": "`contacts` divided by `frames`.",
    "hydrophobic_fraction": "share of the record's inter-chain contacts between two apolar or aromatic "
                            "residues.",
    "salt_bridge_fraction": "share between a cation and an anion.",
    "polar_fraction": "share between two polar residues.",
    "cation_pi_fraction": "share between a cation and an aromatic ring.",
    "mixed_polar_apolar_fraction": "share between a polar residue and an apolar or aromatic one.",
    "polar_charged_fraction": "the fallback channel for contacts with a charge that are in none of "
                              "the channels above, so it also holds apolar-cation, apolar-anion and "
                              "aromatic-anion contacts.",
    "like_charge_repulsive_contact_fraction": "share between two residues of the same charge. The "
                                              "count is geometric: it says the residues are close, "
                                              "not what the interaction costs.",
    "involves_unclassified_residues_fraction": "share where at least one residue fell in no class. "
                                               "Every channel uses the same total, this one "
                                               "included, so the shares add to 1 and the others are "
                                               "not shares of the remainder.",

    # --- heterogeneity (a cache with more than one species) ------------------- #
    "n_species_present": "species with at least one chain in the lineage.",
    "is_hetero": "more than one species appears somewhere in the lineage. It does not require that "
                 "two species were ever in the same oligomer at the same time; `hetero_fraction` "
                 "says how often that happened.",
    "is_hetero_at_birth": "the root already held more than one species when it formed.",
    "hetero_fraction": "fraction of the lineage's segment *states* that held more than one species. "
                       "Segments that existed at the same time are counted separately, so the "
                       "denominator is not the number of frames.",

    # --- roots matched between analyses -------------------------------------- #
    "chain_jaccard": "overlap of the two roots' chain sets, `shared / union`, kept when it is at least "
                     "`--min-jaccard`. 1.0 means the sets are identical.",

    # --- time to the target, per root (`survival --target-roots`) ------------- #
    "outcome": "what happened to the root: `target` when its descendants reached the target, "
               "`dissolved` when they ended off-pathway, and empty when neither was seen by the end "
               "of the run. `observed` is False for that empty case.",

    # --- partition (`partition.csv`) ----------------------------------------- #
    "K_mean": "partition coefficient K of the species, averaged over the frames used: its mole fraction "
              "inside the largest assembly over its mole fraction in the box, so 1 means no preference.",
    "K_sd": "standard deviation of K over those frames.",
    "K_sem": "standard error of `K_mean`, corrected for autocorrelation (this is the one to quote).",
    "K_sem_naive": "the sample standard deviation divided by the square root of the number of "
                   "finite retained observations. It ignores serial dependence, so for a positively "
                   "correlated series it understates the uncertainty; for an independent one the two "
                   "agree.",
    "K_tau": "integrated autocorrelation time of the K series, in retained samples.",
    "K_n_eff": "effective number of independent samples, `n / (2 * K_tau)`.",
    "K_n_dropped": "frames in which K could not be measured and were dropped before the "
                   "autocorrelation was estimated. They need not leave gaps: they may all lie at "
                   "one end of the window.",
    "frames_used": "which part of the trajectory was measured, as text (\"last 25%\"). The number of "
                   "frames is `n_frames`.",
    "degenerate": "True when K carries no information, which is the case with a single species.",
    "K_host_ranked": "the same K with the assembly chosen by the chain count of the majority species "
                     "alone, instead of by total chain count. The two differ when a handful of the "
                     "minority species promotes a small cluster.",
    "rank_agreement": "fraction of the frames of the selected late window in which the two rules "
                      "pick an assembly of the same composition, frames with no assembly included. "
                      "It therefore changes with `--last-fraction`, and is empty when the "
                      "host-ranked measurement was not made. When it is low, K is a property of the "
                      "definition rather than of the system.",

    # --- chemistry (`chemistry.csv`) ----------------------------------------- #
    "class_a": "residue class of the first partner: apolar, aromatic, polar, cation, anion or other.",
    "class_b": "residue class of the second partner.",
    "channel": "the physical interaction this class pair stands for: `cation-anion` is the salt-bridge "
               "channel, `apolar-apolar` the hydrophobic one, and so on.",
    "mean_all": "mean contacts of this class pair per frame, over the whole trajectory.",
    "mean_late": "the same mean over the late tail of the trajectory only.",
    "fraction_late": "`mean_late` divided by the mean late inter-chain contacts of the whole system, "
                     "so the rows of one run add up to 1 -- or are all NaN, when there were no late "
                     "contacts at all.",

    # --- hotspots (`hotspots.csv`) ------------------------------------------- #
    "resid": "residue number, counted from 1 along the chain.",
    "partner": "the species on the other side of the contact.",
    "contacts": "residue-residue contacts counted for this row.",
    "fraction": "this row's contacts as a fraction of the interface it belongs to.",
    "region": "the named stretch of sequence the residue falls in, from `--regions`.",
    "contact_share": "the region's contacts as a fraction of the interface.",
    "enrichment": "`contact_share` divided by the region's share of the sequence, so 1 means a region "
                  "carries exactly as much of the interface as its length would give it.",
    "block": "index of the time block, written by `hotspot_block_dataframe` and printed by "
             "`hotspots --regions`. The blocks hold as equal a number of analysed frames as divides, "
             "which is equal physical time only on a regularly sampled cache.",
    "frame_lo": "first trajectory frame of that block.",
    "frame_hi": "last trajectory frame of it.",
    "log2_enrichment_on_vs_off": "base-2 logarithm of how much more often a pair of chains is in "
                                 "contact inside on-pathway lineages than inside off-pathway ones "
                                 "(the contact hotspot figure). Both frequencies carry a 0.001 "
                                 "pseudocount, so 1 means twice the smoothed frequency, and a pair "
                                 "seen only off-pathway has a large negative value.",

    # --- mechanism (`mechanism.csv`): one row per guest visit ----------------- #
    "chain": "the guest chain whose visit the row describes.",
    "host_at_entry": "host chains in the assembly when the guest arrived.",
    "host_at_exit": "host chains in it when the guest left.",
    "host_max_during": "the most host chains the assembly held while the guest was there.",
    "host_growth_during": "`host_max_during - host_at_entry`: how much larger the assembly got at its "
                          "peak while the guest was there, which is not the same as its size at the "
                          "guest's departure.",
    "host_growth_after": "net change in host chains from the guest's departure to the end of the "
                         "follow-up window, which can be shorter than asked for, and can be negative "
                         "or undefined.",
    "committed": "whether a commitment is attributed to this visit. In the default branch mode that "
                 "means the assembly committed while the guest was there, finished a commitment run "
                 "that began during the visit, or had already committed when it arrived (then "
                 "`joined_after_commit` is true); a commitment that begins only after the guest "
                 "leaves is False here and recorded in `later_commit_idx`. Following the whole "
                 "lineage instead attributes that later commitment, so the same visit reads True. "
                 "Neither says the guest caused anything.",
    "commit_idx": "analysed-frame index of that commitment.",
    "commit_frame": "trajectory frame of it.",
    "present_at_commit": "the guest was in the assembly in the commitment frame.",
    "joined_after_commit": "the guest arrived only after the assembly had committed.",
    "survives_to_end": "the guest was still there at the end, within the tolerance of the "
                       "`end_tolerance` argument, one analysed frame by default and not settable "
                       "from the command line. In the default branch mode the end is the "
                       "assembly's own track or the last frame of the run, whichever comes first, "
                       "and a track can finish before its lineage does; following the whole lineage "
                       "it is the lineage's end.",
    "reason": "the sentence behind `classification`: which numbers put the visit in that class.",
    "later_commit_idx": "analysed-frame index of a commitment that happened only after the guest left; "
                        "data rather than a verdict, since one visit cannot show causation.",
    "later_commit_frame": "trajectory frame of that later commitment.",
    "departure_to_commit_lag": "analysed frames between the guest leaving and that later commitment.",

    # --- future commitment (`features --commitment`) ------------------------- #
    "max_commitment": "highest future commitment of this segment: over its frames, the largest share of "
                      "its chains that later appear together inside an assembly of the target size. "
                      "A segment that reached the target itself is counted as 1.",
    "mean_commitment": "the same share averaged over the segment's frames, not a mean over records.",
    "class_hint": "`on-pathway` when the segment reached a target state, or its highest commitment "
                  "reaches the contribution threshold; otherwise `not-committed`.",
    # The merge of the feature table with the commitment table suffixes every
    # name both of them write. The values are the segment's own, computed
    # twice, and not a second quantity "of the commitment".
    "start_frame_commitment": "the segment's `start_frame`, carried in from the commitment table by the merge.",
    "end_frame_commitment": "the segment's `end_frame`, carried in from the commitment table by the merge.",
    "duration_commitment": "the segment's `duration`, carried in from the commitment table by the merge.",
    "initial_size_commitment": "the segment's `initial_size`, carried in from the commitment table by the merge.",
    "max_size_commitment": "the segment's `max_size`, carried in from the commitment table by the merge.",
    "mean_size_commitment": "the segment's `mean_size`, carried in from the commitment table by the merge.",

    # --- convergence (`converged.csv`) ---------------------------------------- #
    "observable": "the quantity tested for a steady state.",
    "n_frames": "frames this row rests on: in `converged.csv` the frames the test used, in "
                "`partition.csv` the frames of the window in which the coefficient could be "
                "computed, and in a campaign table the frames of the run.",
    "mean": "mean of the observable over those frames.",
    "sd": "standard deviation of the observable.",
    "sem_naive": "standard error that treats consecutive frames as independent; for a correlated series "
                 "it can be many times too small.",
    "sem_corrected": "standard error corrected for the correlation between frames, "
                     "`sd / sqrt(n / (2 * tau))` with tau the integrated autocorrelation time "
                     "(quote this one).",
    "autocorr_time": "integrated autocorrelation time tau, in analysed frames.",
    "n_effective": "independent samples the series is worth, `n / (2 * tau)`.",
    "geweke_z": "Geweke statistic comparing an early and a late window. The default test fails at 2 "
                "in absolute size and above.",
    "drift_per_1000_frames": "slope of a straight line through the late window, per 1000 analysed frames.",
    "relative_drift": "the size of the fitted change across the late window, divided by the size of "
                      "the mean of the whole series.",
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


#: Which CSV a column came from, from the file name the command writes it to.
#: Only the tables that write per-species columns need an entry.
#: A table whose rows name the species, so no column of it is ever a species
#: column: ``coana partition`` writes one row per species, and ``K_tau`` there
#: is the autocorrelation time of the K series whatever the species are called.
PLAIN = "plain"

_TABLE_OF_FILE = {
    "species.csv": "species",
    "compare.csv": "compare",
    "runs.csv": "compare",
    "lineages.csv": "lineages",
    "roots.csv": "roots",
    "directed_fates.csv": "roots",
    "segment_states.csv": "segment_states",
    "segment_timeseries.csv": "segment_states",
    "segment_series.csv": "segment_states",
    # Written with the species in a column of their own.
    "partition.csv": PLAIN,
    "chemistry.csv": PLAIN,
    "chemistry_per_lineage.csv": PLAIN,
    "hotspots.csv": PLAIN,
    "mechanism.csv": PLAIN,
    "residences.csv": PLAIN,
    "lifetimes.csv": PLAIN,
    "survival_table.csv": PLAIN,
    "time_to_target.csv": PLAIN,
    "per_size_rates.csv": PLAIN,
    "segment_features.csv": PLAIN,
    "lineage_features.csv": PLAIN,
    "root_routes.csv": PLAIN,
    "root_match.csv": PLAIN,
    "root_match_stride.csv": PLAIN,
    "root_match_thresh.csv": PLAIN,
    "convergence.csv": PLAIN,
    "transitions.csv": PLAIN,
}


#: Where a name means one thing in one table and another elsewhere, the
#: table's own reading. Consulted before :data:`DESCRIPTIONS` when the caller
#: names the table, so the general entry can still cover the other readings.
DESCRIPTIONS_BY_TABLE = {
    "compare": {
        "n_frames": "frames of this run that the campaign compared.",
    },
}


def _usable_patterns(table: Optional[str]):
    """The patterns that may answer for a column of ``table``.

    With no table named, all of them: the caller has not said which file the
    column came from, so the best guess is all this package can offer.
    """
    if table is None:
        return _PATTERNS
    written = _patterns_of_table(table)
    return tuple((p, t) for p, t in _PATTERNS
                 if p not in _SPECIES_PATTERNS or _SPECIES_PATTERNS[p] in written)


def _patterns_of_table(table: str):
    """The species patterns a table writes, in the spelling used here."""
    from .species import _SPECIES_COLUMNS_BY_TABLE

    if table == PLAIN:
        return set()
    patterns = set(_SPECIES_COLUMNS_BY_TABLE.get(table, ()))
    if table == "species":
        patterns |= {"contacts_{a}_{b}"}
    return patterns


def table_of_file(name: str):
    """The table key for a written file, or ``None`` when it has no species columns."""
    stem = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    return _TABLE_OF_FILE.get(stem)


def describe(column: str, *, species=(), table: Optional[str] = None, _depth: int = 0) -> str:
    """One sentence about ``column``, or a plain fallback when it is not known.

    A suffix is stripped once, and only when the stem can be described at all,
    by name or by pattern: ``rate_merge_lo`` is the confidence bound of
    ``rate_merge``, which only the ``rate_`` pattern knows about. Requiring the
    stem to have an entry of its own turned every confidence bound of a
    generated family into nonsense ("rate of merge lo"); following suffix after
    suffix instead ran Python out of stack on a name like ``x_lo_lo_lo...``.

    ``species`` names the species of the run, for the columns a species
    generates. Pass them whenever they are known: a name such as ``A_sd`` or
    ``late`` cannot be told from a statistic by its spelling alone, and without
    the names the pattern reads ``K_A_sd`` as the spread of ``K_A``.

    ``table`` is the table the column was read from (see :func:`table_of_file`).
    With it, a name that means two things is read as the one that table writes:
    ``K_tau`` is the partition coefficient of a species called tau in the
    campaign table and an autocorrelation time in the partition summary, and
    ``n_bound_A`` is the bound chains of species A in the species table even
    when another species is called ``bound_A``.
    """
    name = str(column)
    if table is not None:
        # The table was named, so only the species columns it writes are
        # considered. Falling back to every pattern afterwards, as this did,
        # gave back the reading the caller asked to rule out.
        for text in _species_description(name, species, table=table):
            return text
        own = DESCRIPTIONS_BY_TABLE.get(table, {})
        if name in own:
            return own[name]
        if name in DESCRIPTIONS:
            return DESCRIPTIONS[name]
    elif name in DESCRIPTIONS:
        return DESCRIPTIONS[name]
    else:
        for text in _species_description(name, species):
            return text
    if _depth > 0:
        # Resolving the stem of a suffix: the patterns may answer, but no
        # further suffix is stripped.
        for pattern, template in _usable_patterns(table):
            m = re.match(pattern, name)
            if m:
                parts = {k: (v or "").replace("_", " ") for k, v in m.groupdict().items()}
                return template.format(**parts)
        return UNKNOWN
    # A confidence bound, but only of a family that has them.
    for bound, phrase in (("_lo", "lower"), ("_hi", "upper")):
        if name.endswith(bound) and len(name) > len(bound):
            stem = name[: -len(bound)]
            if any(stem.startswith(p) for p in _BOUNDED) and describe(stem, species=species, table=table, _depth=1) != UNKNOWN:
                return f"{phrase} end of the confidence interval for `{stem}`"
    for pattern, template in _usable_patterns(table):
        m = re.match(pattern, name)
        if m:
            parts = {k: (v or "").replace("_", " ") for k, v in m.groupdict().items()}
            return template.format(**parts)
    # A statistic over the runs of a group (`compare --group-by`).
    for stat, template in _GROUP_STATS.items():
        tail = "_" + stat
        if name.endswith(tail) and len(name) > len(tail):
            stem = name[: -len(tail)]
            if describe(stem, species=species, table=table, _depth=1) != UNKNOWN:
                return template.format(stem=f"`{stem}`")
    for suffix, template in _SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            stem = name[: -len(suffix)]
            if describe(stem, species=species, table=table, _depth=1) != UNKNOWN:
                return template.format(stem=f"`{stem}`")
    return UNKNOWN


def _species_description(name: str, species=(), table: Optional[str] = None):
    """Yield one description when ``name`` is a column of a named species.

    The species are matched by name, so a species may be called anything the
    spec accepts, underscores and hyphens included. Without this the patterns
    only recognise alphanumeric names, and nineteen real columns of a run with
    species ``A_B`` and ``B-2`` had no description at all.
    """
    for s in sorted(species or (), key=len, reverse=True):
        for pattern, template in _SPECIES_FAMILIES:
            if table is not None and pattern not in _patterns_of_table(table):
                continue
            if name == pattern.format(s=s):
                yield template.format(rest=s, a=s, b=s)
                return
    # contacts_<A>_<B> names two species, so it is matched as a pair.
    if table is not None and "contacts_{a}_{b}" not in _patterns_of_table(table):
        return
    for a in sorted(species or (), key=len, reverse=True):
        for b in sorted(species or (), key=len, reverse=True):
            if name == f"contacts_{a}_{b}":
                yield (f"residue contacts between a chain of species {a} and a chain of species {b} "
                       f"in this frame, summed over every such pair")
                return


def columns_of(table: str) -> List[str]:
    """The columns ``table`` writes, in order."""
    if table not in TABLES:
        raise KeyError(f"unknown table '{table}'; known: {', '.join(sorted(TABLES))}")
    return list(TABLES[table])


def undocumented(columns) -> List[str]:
    """Which of ``columns`` have no description of their own or by pattern."""
    return [c for c in columns if describe(c) == UNKNOWN]
