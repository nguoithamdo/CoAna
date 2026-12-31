# The concepts

Everything CoAna reports rests on six definitions. They are operational, not universal: each one is a rule with parameters, the parameters are the user's choice, and the choice is stored in the cache and printed with the result. Two people analysing the same trajectory with different rules will get different oligomers, and both can be right, provided each says which rule was used.

## Contact

Two chains are in contact when at least one pair of their residues is closer than the cutoff. By default CoAna measures between residue centres (`--contact-mode residue_cog`); `--contact-mode min_atom` measures between the closest atoms of the two residues instead. Neither rule contains the other: a residue centre can be inside the cutoff while every atom pair is outside it, and the other way round. The cutoff and the mode are given to `precompute` and written into the cache.

CoAna counts contacts at two levels. A **residue contact** is one close pair; the number of them measures how extensive an interface is. A **chain contact** is whether that number reaches the inter-chain threshold `--inter-thresh`, which is what decides whether the two chains belong to the same oligomer. Raising `--inter-thresh` from 1 to, say, 5 ignores glancing touches without recomputing anything, because Stage A stored the counts.

Two contact rules are available. The default compares **residue centres**: the centre of each residue's beads, which suits coarse-grained models where a residue is a few beads. The alternative compares the **closest atoms** of the two residues, which is what an all-atom study usually means by a contact. These rules are not nested: the same cutoff can give a contact under one rule and not under the other, and a cache records which it used.

Periodic boundaries are applied when the trajectory carries a box. A trajectory with whole molecules and no box misses every contact across a box face, so CoAna refuses such a trajectory unless you say explicitly what to do about it.

## Cluster

A **cluster** is a connected component of the chain-contact graph in one frame: a set of chains joined directly or through other chains. `--cluster-min-size` sets the smallest cluster CoAna follows, usually 2, so that free chains are not treated as oligomers.

Clusters have no identity. The clusters of frame 10 and the clusters of frame 11 are two separate lists, and nothing in them says which is which.

## Segment

A **segment** is one oligomer identity through time: a cluster followed from frame to frame for as long as it stays recognisably the same object. When the chains of a cluster in one frame overlap the chains of exactly one cluster in the next, and no other cluster claims them, and that overlap is at least one chain (`overlap_min`) and covers at least 30% of the chains of the parent (`parent_frac_min`) **or** at least 30% of those of the child (`child_frac_min`), the segment continues. On the command line those two are `--parent-frac-min` and `--child-frac-min`. A single shared chain between two clusters of four is a death and a birth, not a continuation. Its size may change along the way — a chain can join or leave — and that change is recorded in the segment's size series rather than as a separate event.

A segment ends when its chains are shared with more than one cluster, or with none.

## Event

An **event** is what happened at that moment, classified by how many oligomers went in and how many came out:

| Event | What it means |
|---|---|
| `birth` | an oligomer appeared where none was followed before |
| `death` | an oligomer dissolved into free chains or sub-threshold pieces |
| `merge` | several oligomers became one |
| `split` | one oligomer became several |
| `split_merge` | several became several, with chains exchanged both ways |
| `rearrangement` | the pieces are connected, but too little of the chains carried over to call it a clean split or merge |

The last two deserve their names. In a dense system, chains are exchanged between neighbouring assemblies in the same frame, which is neither a split nor a merge; forcing such a step into a linear story would invent a history that did not happen. How much of the chains must carry over before a step is called a split or a merge rather than a rearrangement is set by `--union-cover-min` on `coana timeline`, and by `union_cover_min=` of `build_lineages_from_cache` everywhere else.

## Lineage

A **lineage** is a connected component of the segment graph: the oligomer identities joined by events, in both directions. A root is a cluster of the first analysed frame, or an oligomer that was born later. A lineage is not one root's descendants, because a merge joins two roots' histories into one component.

A lineage is a connected component of the segment graph, so every segment belongs to exactly one of them. When two roots merge, their segments end up in the *same* lineage; that is why a lineage can have several roots, and why the number of lineages is smaller than the number of roots. CoAna reports both.

## Fate

A fate is assigned relative to a **target state** the user defines: a segment that reaches `min_size` chains in at least one frame and that lasts at least `min_duration` frames. The size does not have to be held for those frames; the duration is the segment's own lifetime.

The **contribution score** is the largest fraction of one of the lineage's own oligomers whose chains are later found together inside a target oligomer. The denominator is the lineage's own size, not the target's, so a dimer that joins a 20-mer and stays scores 1.

The score is not the whole rule. With the target defined, a lineage is

- **on-pathway** when a segment of it is itself a target, whatever the score; or when the score reaches `min_contribution` (0.70 by default) **and** the trap score is below 0.70, so an oligomer that merely sat beside the target while oscillating is not called productive,
- **off-pathway** when the score never exceeds `off_path_contribution_threshold` (0.30 by default) **and** the lineage is also short-lived (shorter than `min_duration`), trapped (trap score 0.50 or more) or not growing (growth score 0.05 or less). A low score on its own is not enough,
- **uncertain** otherwise: between the thresholds, or low-scoring without any of those three signs, or when the run ended before the question could be settled.

Two lineages with the same contribution can therefore end up with different fates, and the settings decide which. Take a run of eight frames with `--min-size 6 --min-duration 2`, holding three oligomers that never meet: a dimer that sits unchanged, a cluster that grows from two chains to four, and one that grows to six. Both of the first two contribute nothing to the target (score 0), but only the dimer is also not growing, so it alone is off-pathway; the growing four-mer is uncertain, and the six-mer is a target itself and therefore on-pathway.

Change one setting and the fates change with it. At the default `--min-size 10` none of the three is a target, and the question the fates answer no longer exists in the run.

This is the fate of the **lineage**. A root's fate is a different question, asked forward from that root alone, and the two can disagree: in the example all three roots are born in the first frame and two of them come out uncertain, including the dimer whose lineage is off-pathway. `coana lineage --directed-out roots.csv` writes that table for every root. The survival analysis asks something narrower still: the target size there is `--min-size` (10 by default), while `--target` and `--target-roots` each name a CSV file to write. It leaves out the roots already present in the first frame unless you pass `--include-left-censored`, so on this example it has nothing to measure.

The thresholds are deliberately separated by a gap. An analysis in which most lineages come out *uncertain* is telling you that the run is too short, or the target too demanding, for the question being asked.

## Censoring

Two kinds of ignorance affect every lifetime measured in a finite trajectory.

**Right censoring**: the oligomer was still alive when the run ended, so its lifetime is a lower bound. Averaging such a record with completed ones underestimates the lifetime, and the error grows with the share of oligomers that survive.

**Left censoring**: the oligomer already existed in the first analysed frame, so its age is unknown. Its lifetime cannot be measured at all, only the part of it inside the window.

CoAna marks both in every table (`left_censored`, `right_censored`, `observed`) and uses estimators built for them: Kaplan–Meier for survival, Nelson–Aalen for cumulative hazard, and cumulative incidence when there are competing ways to end — a merge, a split and a dissolution are different ends, and treating them as one hides which of them dominates.

## The two stages, and why they are separate

**Stage A** reads the trajectory and writes a cache: for every analysed frame, how many residue contacts each pair of chains has, plus the centres, the box and the options used. It is the expensive step, proportional to the trajectory.

**Stage B** is everything else: clusters, segments, events, lineages, fates, lifetimes, figures, reports. It reads the cache, not the trajectory, and it is fast enough to repeat with a different threshold, a different target or a different minimum size — which is what makes it practical to check whether a conclusion depends on the rule that produced it.
