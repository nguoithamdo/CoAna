# Worked example: does the answer depend on the rule?

Every number in the previous two chapters depends on choices the user made: the contact cutoff, how many residue contacts make two chains one oligomer, what counts as the target state, and how often the trajectory was sampled. A result that changes when those choices change is a result about the choices.

This chapter runs the same analysis under different rules and compares the answers. It is the part of the workflow that belongs in a paper's Supporting Information.

## Changing the contact threshold

`--inter-thresh` is the cheapest rule to vary, because Stage A stored the counts: nothing has to be recomputed.

{{run: lineage_thresh}}

Raising the threshold from 1 to 4 residue contacts means that two chains must touch at four places before they are treated as one oligomer. Three segments and two events disappear — brief touches that no longer make a cluster — but the fates do not move: five roots still reach the target and the dissolving dimer still does not. That is the outcome to hope for, and it is a statement about this system, not a general one.

## Matching the roots of two analyses

Counting lineages in each analysis says little, because the two sets of lineages are not the same objects. `coana compare-roots` matches them: it takes the roots of one analysis and asks which root of the other holds the same chains.

{{run: compare_roots_thresh}}

The table says, for each root of the reference analysis, whether a matching root exists under the other rule, and whether the two agree about its fate:

{{file: out/root_match_thresh.csv}}

Every root matched here, and every one kept its fate (`jaccard_on_roots 1.0`, `reference_on_now_off 0`), so the conclusion does not rest on the contact threshold. A root that changed fate would be one the paper should not make a claim about without naming the rule; a root with no match at all would mean the two analyses are not describing the same objects.

## Sampling less often

A trajectory is often analysed every frame, but a reader will ask whether every tenth frame would have given the same answer. A strided cache answers that:

{{run: subset_stride}}

{{run: lineage_stride}}

Two things change with a stride. Events that happened and reversed inside a skipped interval are not seen at all, so there are fewer of them, and the dimers of this run form and merge between the sampled frames. Lifetimes are also measured in analysed frames, so a lifetime in physical time must be multiplied by the stride; that is why a figure needs `--time-per-frame`, and a lifetime table `--dt`, to say what one analysed frame is worth.

{{run: compare_roots_stride}}

`--stride` tells `compare-roots` that the frame numbers of the two analyses are five apart, so a root born at frame 4 in one may appear at frame 5 in the other.

The answer here is blunt: the strided analysis finds three roots, none of which is one of the five the full analysis relies on (`reference_on_absent 5`). Sampling every fifth frame does not give a coarser view of the same histories, it gives different objects, because the dimers that start those histories live for six frames and the strided cache never sees them separately. On this run, a conclusion about *which* oligomers were productive cannot be drawn from every fifth frame. That is worth knowing before a long trajectory is thinned to save time.

## Changing the target

The fate of a lineage is defined against the target state, so moving the target moves the fates. This is not a flaw: it is what "on-pathway" means. The honest way to report it is to show the target in the caption and the sensitivity in the Supporting Information.

{{run: lineage_target}}

Here the answer does not move: the assembly that reaches six chains is the same one that reaches ten, and it holds that size for the last twelve frames, so the same five roots are on-pathway under both targets. In a run where the largest assembly only touches the target in its final frames, the same comparison usually turns most lineages *uncertain*, which is the correct answer for such a run rather than a failure of the analysis.

## What to report

For a paper, three statements cover the question:

1. the rule that produced the main result, with every option listed,
2. the roots that keep their fate under a different threshold and a stride, as a fraction of the roots the result rests on,
3. the quantities that moved when the target changed.

The commands in this chapter produce all three, and the dataset of a paper should contain the caches they were run on, so a reader can repeat the comparison with their own rule.
