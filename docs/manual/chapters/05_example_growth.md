# Worked example: one run from start to finish

This chapter runs the whole analysis on the demo growth system and explains each output. Every command is the one that produced the output beneath it.

## Stage A: the cache

```console
$ coana precompute --traj data/demo_growth.gro --frames all --cutoff 6.5 \
      --intra-exclude 0 --segment-mode atom_blocks \
      --atoms-per-monomer 8 --n-monomers 16 -o out/growth.npz
```

`--segment-mode atom_blocks` with `--atoms-per-monomer 8 --n-monomers 16` says that the first 8 beads are chain 0, the next 8 chain 1, and so on. A system with chains of different lengths uses `--species` instead (chapter 6). `--intra-exclude 0` keeps every residue pair inside a chain in the intra-chain count. The option never touches contacts *between* chains, which is what the analyses use; it only decides which pairs inside one chain are counted in `nintra`, and a larger value is the usual choice when that number is of interest.

Stage A writes two files: the cache, and a `*_contact_stats.csv` with per-frame contact counts. The cache is what every later command reads.

### Checking what a cache holds

{{run: info}}

The engine line matters for reproducibility: `coanapure-1.3` is CoAna's own engine, `mdanalysis` the alternative. `pbc : yes` means the trajectory carried a box and periodic images were used. `cutoff` and `intra_exclude` are the Stage A options, stored so that a later analysis cannot silently use a different rule.

## Stage B: lineages, events and fates

{{run: lineage}}

Three things are worth reading carefully.

**The counts.** {{value: demo_growth_chains}} chains produced {{value: demo_segments}} segments and {{value: demo_events}} events. There are more segments than oligomers because every split and merge ends the segments that went into it and starts new ones.

**Roots and lineages are different counts.** {{value: demo_roots}} roots were followed, but only {{value: demo_lineages}} lineages are reported: a lineage is a connected component of the segment graph, and {{value: demo_roots_on}} of the {{value: demo_roots}} roots merged into the same one.

**The directed-fate table** is the one to quote. It counts roots, not lineages, and it asks of each root only whether its own descendants reached the target. Five of the six did.

The table written by `-o` has one row per lineage:

{{file: out/lineages.csv}}

`contribution_score` is the largest fraction of one of the lineage's own oligomers that is later found together inside a target oligomer. The productive lineage reached the target itself and scores 1; the dissolving dimer never joins it and scores 0.

## Per-oligomer records

`coana features` writes the record every later analysis is built from: one row per segment, one per lineage, one per frame, and one per root.

{{run: features}}

The segment table carries, for each oligomer identity, its sizes, its lifetime with both censoring flags, its contact density and radius of gyration at formation, at the end and on average, how much of its contact pattern persisted frame to frame, how many of its chains were exchanged, and — when networkx is installed — the small-world index of its contact network:

{{file: out/segment_features.csv | head=4}}

The route table answers a question that matters for any claim about growth: did a root reach the target by growing, or by merging with something that was already large?

{{file: out/root_routes.csv}}

In this run five roots reached the target and every one of them merged with an outside oligomer on the way. That is the honest description of this system: the large assembly was built by merging, not by adding one chain at a time. The columns `merged_with_outside_large` and `largest_outside_merged` are what distinguish the two stories.

## Lifetimes, with censoring

{{run: survival | head=30}}

The survival table is a Kaplan–Meier curve with a Greenwood standard error and a log–log confidence band, plus the Nelson–Aalen cumulative hazard, and then one block of columns per way of ending. In a system where merges, splits and dissolutions compete, the cumulative incidence (`cif_*`) of each end is the quantity to report: a plain survival curve for "ending somehow" hides which end dominates.

{{file: out/survival_table.csv | head=6}}

Per-size rates say the same thing in another way: at each size, how often an oligomer grew, shrank, merged, split or dissolved, per unit of time at risk.

{{file: out/per_size_rates.csv | head=4}}

`exposure` is the denominator. A rate computed from a handful of intervals is not a measurement, and the confidence bounds (`*_lo`, `*_hi`) show it: at a size the run barely visited, they span almost everything.

## Did the run reach a steady state?

{{run: converged}}

`converged` compares an early and a late window (Geweke), fits a drift to the late window, and corrects the error bar for autocorrelation. It exits non-zero when the run has not settled, so a sweep over many runs can flag its own. This demo deliberately ends while the assembly is still forming, which is what the result says.

## Graphs for other tools

{{run: export}}

Two GEXF files are written, readable by Gephi and Cytoscape: the lineage provenance graph (one node per segment, edges for events) and the coarse state-transition network between oligomer sizes. The transition CSV is an edge list, one row per ordered pair of states (`source`, `target`, `count`, `probability`, `self_transition`), where a state is a size or the `solution` pseudo-state, not a matrix: the probabilities of all the rows that share a `source` sum to one, while a single row is one conditional probability. `--min-count` drops rows below a count, after which the shares of a source no longer sum to one; at its default of 1 a size with no outgoing observation contributes no row at all, and only `--min-count 0` writes its zeros.

## The deliverables

{{run: report | head=10}}

{{run: timeline | head=8}}

The report is a single HTML file with the figures, the tables and the options; the timeline is an interactive page where the lineage graph can be explored frame by frame. Both are self-contained, so they can be attached to a message or put in a repository without anything else beside them.

Because the demo's frames are 0.5 ns apart, `--time-per-frame 0.5 --time-unit ns` was given to the report, and every axis in it reads in nanoseconds. Without it the axes read in frames, which is correct but harder to compare with an experiment.
