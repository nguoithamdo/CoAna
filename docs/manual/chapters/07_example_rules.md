# Worked example: does the answer depend on the rule?

Every number in the previous two chapters depends on choices the user made: the contact cutoff, how many residue contacts make two chains one oligomer, what counts as the target state, and how often the trajectory was sampled. A result that changes when those choices change is a result about the choices.

This chapter runs the same analysis under different rules and compares the answers. It is the part of the workflow that belongs in a paper's Supporting Information.

## Changing the contact threshold

`--inter-thresh` is the cheapest rule to vary, because Stage A stored the counts: nothing has to be recomputed.

{{run: lineage_thresh}}

Raising the threshold from 1 to 4 residue contacts means that two chains must touch at four places before they count as one oligomer. In this system the chains of the growing assembly lie alongside each other and share eight to eleven residue contacts, so they are unaffected; the dimer of chains 10 and 11 touches end to end and shares one or two, so at a threshold of 4 it is not an oligomer at all. It disappears, and with it a root, a lineage, a segment and two events.

That is the honest shape of this kind of check: the result did not merely wobble, one of the objects stopped existing. Whether that is a loss depends on what a reader means by "an oligomer", which is exactly the question the threshold answers.

## Matching the roots of two analyses

Counting lineages in each analysis says little, because the two sets of lineages are not the same objects. `coana compare-roots` matches them: it takes the roots of one analysis and asks which root of the other holds the same chains.

{{run: compare_roots_thresh}}

The table has one row per root of the *other* analysis, with the reference root it was matched to (`ref_root_id`) and that root's fate (`ref_fate`). A root of the reference that the other rule does not produce has no row at all, which is why five rows follow and not six:

{{file: out/root_match_thresh.csv}}

Five roots are left under the stricter rule, and all five match the reference and keep their fate (`jaccard_on_roots 1.0`, `reference_on_now_off 0`). The productive history is the same under both rules; what the threshold decided was whether the weakly bound pair is part of the story at all. For a paper, that is the statement to make: the conclusion about the assembly holds at 1 and at 4 residue contacts, and the number of off-pathway oligomers does not.

## Sampling less often

A trajectory is often analysed every frame, but a reader will ask whether every tenth frame would have given the same answer. A strided cache answers that:

{{run: subset_stride}}

{{run: lineage_stride}}

Two things change with a stride. Events that happen and reverse inside a skipped interval are not seen at all, so a run with fast, reversible binding loses events; here the dimers live for six frames or more, so every one of them is still caught. Lifetimes are also counted in analysed frames, so time in physical units needs a step: a figure takes `--time-per-frame` and a lifetime table takes `--dt`, and the two count differently. `--time-per-frame` is the time of one *trajectory* frame, which the frame numbers are multiplied by; `--dt` is the time of one *analysed* frame. On this stride-5 cache they would be 0.5 ns and 2.5 ns.

{{run: compare_roots_stride}}

`--stride 5` here means "analyse every fifth frame of this same cache and compare", which is why no second file is given; the matching tolerance grows with the stride, because a root born at frame 4 appears at frame 5 in the coarser analysis.

All six roots survive the thinning with their fates intact (`reference_on_absent 0`). That is a property of this system rather than a general licence: its roots are followed over the whole run, and the segments that carry them to the target last long enough to be seen at every fifth frame. The individual segments are shorter than that — several last four frames — so the roots survive the stride while the segment boundaries inside them move. In a run where dimers come and go within two or three frames the same comparison typically loses most of the roots, and the way to find out is to run it rather than to assume either answer.

## Changing the target

The fate of a lineage is defined against the target state, so moving the target moves the fates. This is not a flaw: it is what "on-pathway" means. The honest way to report it is to show the target in the caption and the sensitivity in the Supporting Information.

{{run: lineage_target}}

Here the answer does not move, and the timeline shows why. The six-chain assembly splits into two trimers; separately, two dimers merge into a four-chain assembly; at frame 28 all three join into the ten-chain segment, which holds that size to the end of the run. The largest cluster in the system therefore falls to four between the six-chain and ten-chain segments, but no single object shrank: those are different branches of one lineage, which is why the same five roots are on-pathway under both targets. In a run where the largest assembly only touches the target in its final frames, the same comparison usually turns most lineages *uncertain* — which is the correct answer for such a run rather than a failure of the analysis.

## What to report

For a paper, three statements cover the question:

1. the rule that produced the main result, with every option listed,
2. the roots that keep their fate under a different threshold and a stride, as a fraction of the roots the result rests on,
3. the quantities that moved when the target changed.

The commands in this chapter produce all three, and the dataset of a paper should contain the caches they were run on, so a reader can repeat the comparison with their own rule.
