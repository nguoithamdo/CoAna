# The figures

CoAna draws {{value: gallery_count}} kinds of figure. All of them follow one house style: journal column widths (3.25, 5.0 or 7.0 inches), 7–8 pt sans-serif text, a colour-blind-safe palette, no decorative titles or grids, units on every axis, and fonts embedded in vector output so a journal can edit the text. Every figure in this chapter was drawn by the build and checked automatically for text that overlaps, falls outside the page or uses the wrong size.

Two conventions run through all of them. **Fate colours** — green for on-pathway, orange-red for off-pathway, grey for uncertain — mean the same thing in every static figure, in the HTML report and in the Plotly network. **Event colours** are deliberately different from all three, because the lineage graph draws fates and events together. The standalone timeline page (`coana timeline`) is the exception: on a dark background it draws off-pathway in violet and uncertain in amber, because orange-red beside its split colour failed the contrast check. That page carries its own key, and it is the one to read there.

## Setting the style

A figure takes its scale from a `PlotCalibration`, which is also how a frame axis becomes a time axis:

```python
from oligomer_analysis.plotting_common import PlotCalibration

style = PlotCalibration(
    time_per_frame=0.5,       # ns per trajectory frame; omit to keep frame numbers
    time_unit="ns",
    max_oligomer_size=16,     # fixes the size axis across figures of one study
    figure_width="double",    # "single" (3.25 in), "onehalf" (5.0) or "double" (7.0)
)
```

Pass the same object to every figure of a study and the axes agree. Writing a figure for a journal:

```python
from oligomer_analysis.plotting_common import save_figure

save_figure(fig, "figures/fig3", formats=("pdf", "png", "svg"))
```

## The whole system

{{figure: whole_system}}

Start here. Six panels — how many oligomers, the largest and the mean size, the contacts within and between chains, and the fraction of chains bound — say what the box did and whether the run settled at all. The lines are steps rather than slopes, because a cluster count holds its value between frames instead of sliding to the next one.

## Lineages

{{figure: lineage_graph_time}}

The time layout puts every segment at its mean size against time, with connectors coloured by the event that linked them. It is the figure to use when the question is *when* something happened. Only a few segments are labelled, chosen by the same quantity that sets the line widths — by default the segment's lifetime, so a long-lived dimer is named before a short-lived trimer. `node_size_by="max_size"` labels the largest instead. Labelling all of them makes the figure unreadable as soon as a run has more than a few dozen.

{{figure: lineage_graph_spring}}

The node-link layout ignores time and shows the branching structure, which is clearer for a short run or a single lineage.

{{figure: lineage_fate}}

The legend counts the lineages in each class, so the figure answers "how many histories were there, and how many of them led anywhere" before a single number is quoted. It is usually the one figure a reader needs.

## Transitions between sizes

{{figure: size_matrix}}

Each row is a probability distribution over what happened next, taken over every successor state — including dissolution and sizes the figure does not draw — so a rare transition stays rare. The colour scale is logarithmic by default, because the diagonal otherwise flattens everything else to one colour, and a cell that was never observed is grey rather than pale, so that "once" and "never" cannot be confused. Cells are centred on integer sizes.

{{figure: size_network}}

Node area comes from the traffic through each size — the transitions into it plus the transitions out of it — not from how many oligomers of that size were seen: two dimers merging into a tetramer give the dimer node two steps out and the tetramer node two steps in, and both are drawn the same size although the dimer occurred twice as often. Read the area as how busy a size is, and the size distribution from the whole-system figure. This needs the transition counts, and the figure says so when it is given probabilities instead. The arc form makes the direction of the flux visible, which the matrix does not.

## One oligomer in detail

{{figure: dashboard}}

Size, internal contacts, compactness, mobility, the free energy of the sizes it visited, and its contact network in its first frame, in its largest frame and in its last. Use it for the assembly a paper is about, and to check that a lineage really is what a summary table says it is.

{{figure: small_world}}

The edge width is the number of residue contacts holding each pair of chains together, on one scale across the frames of the figure, so a network that looks the same size can be seen to be far more tightly bound at the end than at the start. Two separate figures each use their own scale, so widths may only be compared inside one.

## Many oligomers at once

{{figure: pathway_sizes}}

Every tracked oligomer as one line. Honest and simple, and it becomes a thicket beyond about thirty oligomers, which is when the next figure takes over.

{{figure: pathway_heatmap}}

The columns are a regular time grid rather than "the frames that happen to hold data", so the horizontal axis stays proportional to time even when oligomers appear and vanish, and on the full grid no observation is dropped when the analysed frames are unevenly spaced. The grid has one column per frame of the trajectory it spans, which for sparse frame numbers is a large array: `max_frames` thins it, and a thinned grid can drop the sizes that were only ever seen in the frames it skips.

## Questions about mechanism

{{figure: predictors}}

Which features go with commitment? Each point is one segment, and each panel is one of its features against its highest commitment: the largest fraction of the segment's own chains that sit together in one target-size oligomer, which is 1 for a segment that is itself a target. The features shown here are measured over the segment's whole life, not over an early window, so a correlation on this figure is an association and not a demonstration that early information predicts a later outcome. For prediction, compute the features inside a stated early window and keep the outcome outside it. Spearman's rank correlation and the number of segments are printed on each panel, because a correlation computed from a handful of them is not evidence.

{{figure: llps}}

The dense-phase fraction over time, and beside it, for each fate class, how much of its segments sat in dense cells (`mean_dense_fraction_of_members`, one value per segment, so the `n` in each tick label counts segments and not lineages). That is a measure of where those segments were, not of what they contributed. All three classes are always drawn, even when one is empty, so two runs can be compared panel by panel.

{{figure: hotspots}}

How much more often each pair of chains is in contact inside on-pathway lineages than inside off-pathway ones, as a base-2 logarithm of the ratio. Bars run both ways: the pairs at the top of this figure are the on-pathway ones, and those at the bottom belong to the off-pathway dimer this example was built with. Near the middle, +1 means twice as often; a pair absent from one class is not twice anything, and the ratio's pseudocount of 0.001 parks it near the end of the axis instead of at infinity. A run whose lineages are all of one class has nothing to compare, and the figure then ranks the pairs by frequency and says so on its axis. For residue-level hotspots between two species, use `coana hotspots` on a cache built with `--hotspot-blocks`.

{{include: real_run_figures}}

## Checking a figure before you publish it

The same check the build runs is available to you:

```python
from oligomer_analysis.plotting_common import audit_figure

problems = audit_figure(fig)
if problems:
    print("\n".join(problems))
```

It draws the figure and measures its text, reporting any that overlaps, extends past the page or uses a font outside 5–10 pt. It does not judge whether the figure answers a question; that is still your job, and looking at the figure at print size is still the last step.
