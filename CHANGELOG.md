# Changelog

## Unreleased (3.11.0 candidate)

### Figures: one house style, and a manual

Every figure CoAna draws now follows one style, so figures from different
commands can sit in the same paper: journal column widths (single 3.25 in,
one-and-a-half 5.0 in, double 7.0 in), 7-8 pt sans-serif text, the Okabe-Ito
colour-blind-safe palette, no decorative titles or grids, units on every axis,
and TrueType fonts in vector output so a journal can edit the text.

- New in `oligomer_analysis.plotting_common`, and exported from the package:
  `coana_style()` (a context manager that leaves your own matplotlib settings
  untouched), `set_plot_style(False)` to switch the style off, `style_rc()`,
  `new_figure()`, `figure_size()`, `save_figure()`, `label_panels()`,
  `series_style()`, `integer_axis()`, `time_axis()`, `declutter_texts()`,
  `audit_figure()`, `PALETTE`, `SERIES_COLORS`, `FIGURE_WIDTHS`.
- `audit_figure(fig)` draws a figure and reports text that overlaps, falls
  outside the page or uses a font outside 5-10 pt. The test suite runs it on
  every figure the package produces.
- `PlotCalibration` gains `time_per_frame`, `time_unit` and `figure_width`, so
  any frame axis can be a time axis. A cache does not store the trajectory's
  time step, so CoAna still never guesses it. `coana report` gains
  `--time-per-frame` and `--time-unit`.
- `resolve_plot_calibration` returns a copy. Before, passing `max_size=` to
  `draw_transition_graph_from_prob` changed the calibration object you passed in.
- No event colour repeats a fate colour, which matters where the lineage graph
  draws both. The HTML report and the interactive network use the same colours
  as the figures.
- New `oligomer_analysis.column_docs`: what every column of the tables CoAna
  writes means, with `describe()`, `columns_of()` and `undocumented()`.
- New `docs/manual`: an 86-page PDF user manual whose commands are all run while
  it is built, with the real output, figures drawn from those runs and checked,
  and the command, Python and column references generated from the package.
  Build it with `python docs/manual/build.py`. The build audits every figure it
  draws, renders its own pages and fails if anything is typeset into the margin,
  and the worked examples of the chapters are covered by the test suite.

### Figures that were wrong

- **Size-transition network**: the conditional probabilities were computed over
  the block being drawn, after dissolution, monomers and sizes above the cap had
  been cut away. A transition taken once in a hundred steps was drawn as
  certain. They are now computed over every successor state.
- **Node area** (`node_size_by="mass"`) was taken from whatever matrix was
  passed, so a row-normalised matrix made the rarest size the largest node. It
  now needs counts or joint probabilities, warns otherwise, and `node_size_mode`
  (`out`, `in`, `total`) is honoured instead of ignored.
- **Strided caches**: the dashboard's lifetime annotation and its mean-squared-
  displacement lag axis were out by the stride.
- **Pathway heat map**: the column grid came from the smallest gap between
  analysed frames, so irregularly spaced frames were silently dropped (of frames
  0, 3 and 5, only frame 0 survived). It now uses the greatest common divisor,
  sizes the grid before building it, and refuses `max_frames` below 1.
- **Colour scale**: a transition observed once was drawn in almost the same
  white as one never observed. Cells that never happened are grey, and the
  colour bar says so.
- A constant feature column printed `r_s = nan` on the panel; it prints `n/a`.
- Long arcs were drawn outside the panel, because `arc3` bends in display
  pixels; the curvature now follows the axes.
- A marker was drawn one frame after an oligomer ended, where the staircase is
  only being closed.
- `contact_ylim` and `contact_scale="log"` were overwritten by a forced zero.
- `save_figure(fig, "fig_v3.11", formats=("png",))` wrote `fig_v3.png`.
- The interactive timeline accepted a negative or non-finite time step.
- Empty or single-frame input crashed four functions instead of reporting the
  problem; a missing networkx left an empty figure open; `audit_figure` did not
  look at inset axes.

### Results that were wrong

Seven independent reviews of this release, four by Codex and three by
Antigravity, read the new work against the code. These are the faults they
found that change a number, a figure or a file a user reads; each has a test.

- **The lineage graph and the GEXF export invented ancestry.** Both took every
  parent of an event with every child of it. Where two oligomers exchange
  chains, that draws and exports links between segments that share no chain, so
  a published figure could show a root contributing to an assembly it never
  contributed to, and an external graph analysis could find routes CoAna's own
  fates do not contain. Both now follow the links the tracker records.
- **Bound and free chains disagreed between outputs of one run.** The report
  counted at its threshold while the campaign table and the whole-system figure
  used Stage A's cached counts, so a run could be reported with no oligomer in
  it and every chain bound. All of them share one rule now, the tracking result
  records the threshold it was built with, and the whole-system figure uses it.
- **Two species could overwrite each other's columns, and a species named after
  a measurement could overwrite that.** `A` and `A_sd` both write `K_A_sd`; a
  species called `segments` wrote `n_segments`. Species names are checked
  against every column the tables would write, per table, when a map is built,
  loaded from a cache or restored from a pickle. Legitimate names such as `tau`
  are accepted.
- **A campaign descriptor could be replaced by a measurement in silence**, among
  them `K_A`, `on_fraction_pure` and `on_fraction_hetero`. Descriptor names are
  refused when they collide with anything the campaign writes.
- **The dashboard misread an irregular cache.** The smallest gap was taken as
  the stride, so an oligomer seen at frames 0, 1 and 100 had a lifetime of three
  frames and an MSD axis a hundredfold too short; a record was also extended
  past its last observation by the last gap. A repeated frame, which a subset by
  indices can produce, no longer yields a physical time axis at all.
- **A coarsened size-time heatmap** summed the oligomers of every frame in a bin
  and drew the columns off their own times, and its caption called the result a
  count per frame. A column is the mean per analysed frame, bins are placed on
  one set of edges, and no column is added beyond the trajectory.
- **An unmeasurable transition** (a division by no observations) removed every
  real transition out of that size from the network and was explained as "never
  observed". Such cells are skipped in the sums, drawn hatched, and named.
- **The HTML report** described residue centres and CoAnaPure whatever the cache
  said, could not be reproduced from the command it printed, recorded only one
  of the two thresholds that decide the fates, and was lost at the last step
  when `lineage_kwargs` held a species map or a NumPy integer.
- **`coana compare` with `--stride`** and the small-world snapshot widths, the
  convergence window, `--lineage-min-duration`, the pathway heatmap on its own
  documented minimum input, and the column descriptions: see the entries above
  and in 3.10.1.

### Changes for users of 3.10.x

- `plot_lineage_graph` defaults to `layout="time"` (segments on a time axis) and
  labels only the ten largest segments. `layout="spring", show_labels="all"`
  gives the 3.10 figure. It no longer needs networkx by default.
- `network_plot_global` and `draw_transition_graph_from_prob` default to
  `layout="arc"`, `node_size_by="mass"` and no title; edge weights are
  conditional probabilities. The `label` node attribute of 3.10 is still written.
- `plot_size_transition_matrix` defaults to a logarithmic colour scale and
  raises `ValueError` on an unknown `normalise` value instead of ignoring it.
- `plot_cluster_contacts`, `plot_total_contacts_per_frame`,
  `plot_total_intercontacts_per_frame`, `plot_pathway_sizes` and
  `network_plot_global` return their figure instead of `None` and take `show=`;
  `monitor_oligomer_label` adds `"figure"` to the dict it returns;
  `plot_on_off_pathway_dashboards` takes `show=`.
- `figure_llps_coupling` always draws all three fate classes, in a fixed order,
  with the count in the tick label, and draws each segment beside its box
  (the value is per segment, so that count is of segments, not lineages).
- `plot_pathway_presence_heatmap_safe` returns a regular time grid, so the
  matrix and the frame list have a column for every step of that grid.
- `plot_small_world_range` and `plot_panel9_style_snapshot` take `calibration`,
  so their snapshot titles can read in physical time.
- Default calibration values changed with the new style: `marker_size` 4.0 to
  2.5, `line_width` 1.5 to 1.0, `node_size_min` 250 to 30, `node_size_max` 1800
  to 420, `figsize` to the journal widths. Pass `figsize=` for the old sizes.
  The node sizes are areas in points squared, so a script that set its own
  `node_size_min`/`node_size_max` keeps the sizes it asked for, and only a
  script that relied on the defaults sees smaller nodes.
- `plot_small_world_range` now puts at most 5 snapshots in a row instead of 8,
  so each panel is wide enough for its labels. A row of 8 is still available
  with `ncols=8`.
- `columns_of` raises `KeyError` for a table it does not list; it holds
  `lineages` and `lifetimes` only. Column *descriptions* cover every table the
  commands write, and a test fails if a command writes a column with no entry.
  Several descriptions were wrong before this release, `contribution_score`
  among them, where the denominator was inverted: a script that printed them
  beside its results was printing a wrong sentence about a right number.

## Unreleased (3.10.2 candidate)

- The MDAnalysis engine (`precompute_cache`) computes residue-centre contacts
  only. It silently ignored `contact_mode='min_atom'`, `selection`,
  `species_spec`, `contact_classes` and `hotspot_blocks`, and so returned a
  residue-centre cache of the whole system when asked for something else. It
  now raises `ValueError` naming the setting and pointing to
  `precompute_cache_pure`, and records `contact_mode` and `engine` in the cache
  metadata. The `coana precompute` command uses CoAnaPure and is not affected;
  `coana benchmark` runs this engine with supported settings only. A blank
  selection string is refused, as in CoAnaPure; a whole-system selection
  (`selection='all'`) is still accepted.
- The help of `--contact-mode` and a comment in `PrecomputeConfig` claimed that
  `min_atom` always finds at least as many contacts as `residue_cog`. That is
  false: a residue centre can lie within the cutoff while every atom pair lies
  outside it. Both texts now say that neither contact set is guaranteed to
  contain the other.
- The MDAnalysis engine printed a check mark that Windows cannot encode when
  output goes to a console or file in cp1252, so it crashed after saving the
  cache. It now prints plain ASCII. File and species names in messages are
  written with non-ASCII characters as escapes, and the `coana` command (new
  entry point `console_main`) sets its own console streams to write any other
  character they cannot encode, such as a species name in a table, as an
  escape. `main()` never changes the caller's streams.
- `transition_counts`: the docstring claimed that every row and column of the
  count matrix balances. Steps from the `solution` state include the unselected
  fragments of splits as well as births, and equal overlaps go to the first
  cluster; the docstring now says so. Counts are unchanged.
- `build_cluster_transition_matrix` linked a cluster that shares no chain with
  any cluster of the next frame to the first of them (for example a dimer to an
  unrelated dimer, counted as 2 -> 2). Such a cluster is now counted as having
  no successor (column 0). Results are unchanged when the clusters remaining
  after `min_size` filtering cover the same complete set of chains in every
  frame. Results can change for prefiltered lists, such as the
  `frames_clusters` of a default lineage build, or when size filtering removes
  all overlapping successors.
- Messages that name a file, in both engines and in the report, timeline,
  HTML and CSV writers, escape non-ASCII characters, and the reported statistics
  file is the one actually written (`old.npz-dir/x.npz` gave a wrong name).
- Tests: `tests/test_v3102_contact_rules.py`.

## 3.10.1 — 2026-12-08

Corrections to the 3.9 and 3.10 analyses, found by an independent code review
and each covered by a regression test (`tests/test_v3101_regressions.py`). On
the 50-chain Martini reference run every published number of `coana survival`
and of the root routes is unchanged.

### Fixed

- **Many-to-many exchanges ended the survival analysis.** A segment that ends
  in a `split_merge` event made `lifetime_survival` and `coana survival` fail;
  `split_merge` is now a competing end of its own (`ends_split_merge`,
  `cif_split_merge`, `rate_split_merge`), and an unknown end raises an error
  instead of being dropped from the rates.
- **Directed fates when the last frame holds no cluster.** Roots whose line had
  dissolved before the end were labelled `uncertain` when every chain was free
  in the last analysed frame; the end of the run is now the last analysed
  frame, as in the lineage table.
- **A run without oligomers** made `segment_lifetimes` return a table without
  columns, and `lifetime_survival` / `coana survival` failed; they now return
  empty tables.
- **`--lineage-min-duration` was ignored** by `coana features`,
  `coana compare-roots` and `coana survival`; it now filters the lineages as in
  `coana lineage`.
- **Log-rank degrees of freedom.** A group never at risk together with another
  group at an event time still added a degree of freedom, which inflated the
  p-value. The degrees of freedom are now counted from the structure of the
  data: groups at risk together at an event time are linked, and each set of
  linked groups adds its size minus one, so roundoff can neither add nor remove
  a degree of freedom. In each set the group with the largest variance is the
  reference, so weak contrasts keep their precision and the result does not
  depend on the order of the groups; a contrast too weak for double precision
  gives NaN with a warning. Checked against `scipy.stats.logrank` (two groups)
  and against exact rational arithmetic (up to five groups, delayed entry).
- **Delayed entry.** An event at or before its own entry time (impossible under
  the at-risk rule entry < t) gave negative survival; it now raises an error.
  The time-0 row of `kaplan_meier` counts the subjects under observation at 0.
- **Median on an exact half.** A survival product equal to 1/2 but rounded just
  above it skipped the median to the next event time; values within 1e-9 of
  1/2 are now decided on the exact product of (n - d)/n, for whole curves only
  (a table sliced after an event keeps its floating-point survival). Where the survival
  reaches 0 the upper confidence band is undefined; it no longer counts as
  crossing 0.5, so the upper limit of the median is NaN instead of that time.
- **Input checks.** Non-finite entry or exit times and an exit before entry in
  `logrank_test`, a missing group label (whose events were dropped), NaN of any
  float type as a cause, `alpha` outside [1e-300, 1) and a non-positive or infinite
  `dt` now raise an error on every path, empty results included; a NumPy NaN
  cause is censoring, as documented. Confidence limits use upper-tail
  quantiles, so a very small `alpha` no longer gives infinite or unit limits.
- **Empty results keep their columns** (`lifetime_survival`, `size_event_rates`,
  `time_to_target`, `compute_segment_features`, `segment_timeseries`,
  `compute_lineage_features`, `directed_fates` and `match_roots` with their
  species columns, `root_target_routes`), so the
  CSV files of a run without oligomers can be read back.
- **`aalen_johansen` with a blank cause** listed in `causes` counted censored
  subjects as events; the censoring markers can no longer be causes.
- **Time to the target size.** `frames_to_threshold` (and `time_to_target`,
  `target_incidence` with `event="threshold"`) used the earliest-starting target
  segment; a target segment that starts later can reach the size first. It is
  now the first frame in which any reachable target segment holds the target
  size (`threshold_segment` names it).
- **Root routes.** `coana features --routes` printed the number of roots
  "reaching the target by joining a large cluster" from a flag that also
  counts mergers on side branches. The new column `merged_on_route_to_target`
  counts only merge (or split_merge) events on the route to the target
  segment, not rearrangements or segments without an event label, and the
  command prints it;
  `merged_with_outside_large` is unchanged.
- **Root comparison.** A reference root matched by two roots of the other
  analysis could be counted both as kept and as lost; it now keeps its best
  fate (on-pathway > uncertain > off-pathway). The default `--tol` of
  `coana compare-roots` is in frame numbers, as documented, not in cache
  positions: the larger of 5 and the largest gap between analysed frames of
  either analysis, so uneven or sparse sampling is covered too.
- **`coana features`.** `--min-seg-duration` now filters the `--timeseries`
  file too; small-world counts include only snapshots with a finite S;
  per-lineage means of per-frame quantities pool segment-frames (each segment
  weighted by its duration; Rg by its frames with a finite Rg, new column
  `n_rg_frames`, which is also the sample of the segment's `mean_rg`) instead
  of averaging segment means. A segment table saved by an earlier version, which
  lacks `n_rg_frames` (alone or concatenated with a current one), gives a
  warning, and its rows are weighted by duration.
- **`split_merge` in the guide and help text** of `coana survival`: the
  survival plus all five incidences sum to 1; `split_merge` also in the
  lifetime table's `end_event` list. With
  `--lineage-min-duration`, features are computed before the filter, so a kept
  segment's small-world null graphs use the same random seeds as without it.

### Added

- `coana citations` lists Kaplan & Meier (1958) and Putter, Fiocco & Geskus
  (2007) for the survival analysis.

### Documentation

- GUIDE.md, README.md, the engine README, the examples and the CLI help no
  longer use a third-party trajectory: the guide's example numbers now come
  from a 50-chain α-synuclein Martini run, and file names are generic.
- `tests/test_coanapure.py` reads its optional reference PDB from
  `COANA_REFERENCE_PDB` and `COANA_REFERENCE_LAYOUT`.

- GUIDE.md brought up to 3.10.0: new sections 18 (`coana features`, root
  routes, `coana compare-roots`) and 19 (`coana survival`), each with output
  from a designed system; the periodic-box rules of 3.6 and 3.8, the full
  command list, the test count and the API index corrected; two references to
  example pages that are not in the repository removed.
- README: a "New in 3.9 and 3.10" section; `examples/run_survival_analysis.py`.
- `oligomer_analysis/coanapure/README.md` lists what changed in the engine
  since 1.1 (native XTC, process parallelism, checkpoints, the no-box rule,
  memory); `docs/lineage_timeline/README.md` no longer says a page is shipped.

## 3.10.0 — 2026-12-04

How long oligomers live, how they end, and how long a root takes to reach the
target, with censoring handled; root matching that tolerates small differences
in chain sets. No default or existing output changed.

### Added

- **Lifetimes and competing ends** (`oligomer_analysis.survival`, CLI
  `coana survival`). `segment_lifetimes` gives one row per segment with its
  lifetime, how it ended (merge, split, death, rearrangement) and its
  censoring: still present in the last frame is right-censored; present in the
  first frame (unknown start) is left out of lifetime estimates by default.
  `lifetime_survival` gives the Kaplan-Meier survival (Greenwood SE, log-log
  band), the Nelson-Aalen cumulative hazard and the Aalen-Johansen cumulative
  incidence of each end, optionally stratified by size at formation or lineage
  label with a log-rank test, and the median lifetime with confidence limits
  and the restricted mean.
- **Per-size event rates**: `size_event_rates` counts, for each size n, the
  frame intervals spent at n and how often an n-mer grows, shrinks, merges,
  splits, dissolves or rearranges, with rates and exact Poisson limits.
- **Time to target**: `time_to_target` and `target_incidence` give, per root,
  the time from birth to the target size, with dissolution as the competing
  outcome and roots still alive without a target censored.
- Generic estimators `kaplan_meier` (with delayed entry), `aalen_johansen`,
  `logrank_test` and `survival_summary` for any durations.
- **Root matching with overlapping chain sets**: `match_roots`,
  `compare_root_fates` and `coana compare-roots` take `min_jaccard` /
  `--min-jaccard`. Below 1, roots whose chain sets at birth have a Jaccard index
  of at least that value are paired one to one (largest overlap first, then
  nearest birth) and the table gains `chain_jaccard`. The default, 1, keeps the
  exact matching and output of 3.9.0.

## 3.9.0 — 2026-11-29

Every analysis of the CoAna application note is now a library function or a
command; the paper scripts only call them.

### Added

- **How each root reaches the target**: `root_target_routes(result)` and
  `coana features --routes CSV` (also `coana lineage --routes-out CSV`). Per
  root: whether it reaches the earliest target segment of the trajectory, the
  first target segment it reaches, when that segment starts and when it first
  holds the target size, and whether the root's line merged with a large
  cluster that does not descend from it. Graph facts, not causal labels;
  checked against `directed_fates` and on seven designed graphs.
- **Same roots across settings**: `match_roots(reference, other, tol=)` pairs
  the roots of two analyses by identical chain set at birth and birth frame
  within a tolerance; `compare_root_fates` counts on-pathway roots that are the
  same, new, lost, or now off-pathway or uncertain, with a Jaccard index and
  chain counts. CLI: `coana compare-roots ref.npz --other other.npz [--stride k]`.
- **Per-oligomer record**: `segment_timeseries(cache, result, ...)` gives one
  row per segment and frame (size, contacts per chain pair, contact density,
  mean degree, radius of gyration, composition, and optionally the small-world
  terms S, C, L, C_r, L_r). `coana features` writes segment features, lineage
  aggregates (`--per-lineage`) and the per-frame record (`--timeseries`), with
  small-world scoring on by default for oligomers of at least 8 chains.
- `compute_segment_features` gains `initial_/final_weighted_contacts` (contacts
  at formation and at the end), `initial_/final_rg`, the small-world terms
  `mean_smallworld_C/_L/_Cr/_Lr`, and lifetime-censoring flags
  `left_censored` / `right_censored` (present in the first or last analysed
  frame, so the lifetime is a lower bound). `lineage_summary_dataframe` carries
  the same two flags.
- `segment_as_pathway` is public (the private name stays as an alias).
- Tests for `small_worldness_S` on graphs with known answers (Watts-Strogatz,
  Erdős-Rényi, complete, star) and for split-merge and rearrangement events.

### Fixed

- The GEXF lineage export no longer describes its edges as growth events: a
  one-to-one transition extends its segment, and the size change stays in the
  segment's size series. The unreachable one-to-one branch of the event
  classifier is documented as such.

## 3.8.1 — 2026-11-25

### Fixed

- **Broken links on the PyPI page.** The README linked to LICENSE, NOTICE,
  GUIDE.md, HISTORY.md, CITATION.md and pyproject.toml by relative path. PyPI
  shows the README without the repository, so these links opened pages such as
  `pypi.org/project/coana/HISTORY.md/` and returned Not Found. They now point to
  the files on GitHub, and a test fails if a relative link comes back.

## 3.8.0 — 2026-11-20

### Added

- **Contact chemistry of each oligomer and lineage.** With
  `--contact-classes`, Stage A (CoAnaPure engine) now also stores the
  residue-class decomposition for every chain pair in contact, as sparse rows
  in the cache (`pair_class_rows`, `pair_class_offsets`). Stage B sums the rows
  of the chains of an oligomer: `oligomer_class_matrix`,
  `segment_chemistry_timeseries` and `oligomer_chemistry_tables`, and
  `coana chemistry --per-oligomer CSV --per-lineage CSV`. The per-pair rows of a
  frame sum exactly to its system-wide class matrix and to its chain contact
  map (tested). Older caches still load; they lack the per-pair rows, and the
  new functions say so.
- Checkpoints of runs with `--contact-classes` written by earlier versions are
  not resumed (their frames lack the per-pair rows); the run restarts.

- Stage A warns when the contact cutoff is not below half the smallest box
  height (`coanapure.pbc.min_box_height`). Below that limit the minimum-image
  contact search is exact for any cell shape, triclinic included (tested
  against a brute-force search over 125 images in strongly skewed cells);
  above it a chain can touch two images of another.

### Changed

- The `reason` text of guest-visit labels now states only what was observed
  (order of events, retention, host-chain counts). "Catalytic" no longer says
  the guest "promotes formation" and "passenger" no longer says it was
  "recruited by the aggregate"; the labels themselves are unchanged. When the
  assembly cannot be followed through the whole follow-up window, the reason
  says so.
- Roots are no longer called "nucleation events": `coana lineage` prints
  "directed fates of roots" and the `--directed-out` help, the `directed_fates`
  and `directed_fate_summary` docstrings and GUIDE section 8 say that roots
  include clusters already present in the first frame (formation not observed),
  that an on-pathway root may have reached the target by merging into an
  existing aggregate, and that `frames_to_target` counts to the start of the
  first reachable target segment. Column names, fate values and the CSV schema
  are unchanged (regression test added).
- GUIDE section 8 explains the two on-pathway routes of lineage fate (target
  segment, or later material overlap) and the `target_reached` column.
- Package metadata matches the Zenodo record and `CITATION.cff`: the PyPI
  summary is the software's title ("Lineage-aware analysis of protein
  aggregation in molecular dynamics"), with the same keywords and a link to
  the Zenodo concept DOI.

### Fixed

- Documentation said Stage A runs "at constant memory". It streams the
  coordinates, but keeps every frame's chain contact map until the cache is
  written, so memory grows with the number of frames and the square of the
  number of chains; README, the CoAnaPure docstrings and the package docstring
  now say so. The README's stale test count is replaced by a statement of what
  CI runs.

- `coana precompute --hotspot-blocks N` failed on every trajectory with a box:
  the box check reran frame 0 with the same settings and Stage A rejected one
  frame for N blocks. The check now runs without the optional extras
  (regression test added).
- `coana chemistry` and `contact_class_summary` labelled polar–polar contacts
  as "mixed polar/apolar": the mixed case was tested first and `{"polar"}` is a
  subset of it. They are now labelled "polar". Counts and fractions per class
  pair were always right; only the channel name was wrong.

## 3.7.0 — 2026-10-27

Security, compatibility and report fixes, and a new license; every analysis
result is unchanged.

### License

- **CoAna is now licensed under the GNU Lesser General Public License, version
  2.1 or later (LGPL-2.1-or-later)**, the model GROMACS uses. Academic and
  commercial use, modification and redistribution are allowed under the LGPL's
  terms; redistributed changes to CoAna's own code must stay under the LGPL.
  The change covers **every version**: 3.6.0 and 3.6.1 (and the v3.6.2 tag),
  first published under MIT, are now licensed under the LGPL-2.1-or-later too
  (see `NOTICE`).
- Every source file carries an SPDX header. `NOTICE` keeps the MIT-era
  copyright notice and the BSD-2-Clause notice of the xdrfile code that the XTC
  reader ports; `AUTHORS` lists the author.
- New `coana citations` command (and `coana.citations` module): what to cite
  when CoAna contributes to published work, with BibTeX via `--bibtex`. The
  citation policy is in `CITATION.md`; it is a request, not a license condition.

### Fixes

- **Loading a cache can no longer run code from the file.** `load_cache` used
  `np.load(..., allow_pickle=True)`, so a crafted `.npz` executed arbitrary
  code as soon as it was opened. Caches are now read with
  `allow_pickle=False`. The metadata of caches written before 3.7.0 is a
  pickled string; it is read through an allowlist that can rebuild that
  string and nothing else, so every existing cache still loads. New caches
  store the metadata as plain text, readable by older CoAna versions too.
- `load_cache` also accepts an open binary file (for example a web upload).
- `figure_llps_coupling` no longer crashes on matplotlib 3.11, which removed
  the `labels` argument of `boxplot`.
- The HTML report (`coana report`) showed **0 on-pathway lineages** whatever
  the run contained, and drew the fate bar chart without its fate colours: it
  looked for the label `on_pathway`, while lineages are labelled
  `on-pathway`. The classification itself was always correct; `coana
  lineage` and every table were unaffected.

## 3.6.2 — 2026-10-24

Tagged only; not released on GitHub or PyPI. The code is unchanged from
3.6.1. The Zenodo DOI (10.5281/zenodo.23623975) was created from the 3.6.1
release.

## 3.6.1 — 2026-10-24

Documentation only; the code is unchanged from 3.6.0.

- README: the 3.6.0 page compared three runs simulated with different
  force-field parameters (protein–water scaling 1.001 vs 1.010, different
  crowder scaling and concentration) as if only the guest peptide differed.
  That comparison is removed; each example figure now states its run's
  parameters.
- README opens with a one-line summary, a lineage-fate figure and a
  three-command quick start; HISTORY.md added.

## 3.6.0 — 2026-10-23

Merges a correctness audit of the 3.4.0 analysis layer (sixteen defects, each
with regression tests proven to fail without its fix) onto 3.5.1, and licenses
the package under MIT. Branch-local mechanism and directed fates from 3.5.x are
unchanged.

### Renamed
- The distribution is now **`coana`** (`pip install coana`), and `import coana`
  is the canonical import. `import oligomer_analysis` keeps working: both names
  refer to the same module objects, so objects made through one pass
  `isinstance` checks written against the other. The CLI banner and report
  footer read "coana" / "CoAna".

### Recompute these
- **Any cache built from a trajectory without a periodic box.** Stage A ran
  without periodic boundaries and said nothing. With whole molecules this
  misses every contact across a box face, so clusters that span a face are
  split. With wrapped coordinates it also creates fake contacts between
  fragments of chains cut by the box. `meta["has_box"]` now records it.
- **Frame 0 of a GROMACS-written PDB** (CRYST1 before every MODEL): its box was
  dropped, so frame 0 alone ran without periodic boundaries.
- **Dense-phase / LLPS numbers.** `dense_phase_fraction_timeseries`,
  `lineage_dense_phase_table` and both panels of `figure_llps_coupling` returned
  exactly 1.0 for every frame of every trajectory. Any earlier value carried no
  information.
- **Contact persistence** (`compute_segment_features`, `build_feature_table`,
  `figure_commitment_predictors`). It was divided by segment duration instead of
  co-residency, which made it anti-correlated with growth by construction.
- **Rg and MSD across periodic boundaries.** Without MDAnalysis installed no
  minimum image was applied at all; with it, the oligomer centre and the Rg
  centroid were taken from wrapped coordinates (Rg 49.0 instead of 1.0 for a
  dimer astride a boundary). Caches without a box are unaffected by this fix —
  but they had no periodic boundaries to begin with.
- **Partition-coefficient error bars.** `K_sem` was a naive sd/sqrt(n) over
  correlated frames, about 10x too small at an autocorrelation time of 100 frames.
- **Salt-bridge counts**, only if your topology uses protonation-variant names
  (ASPP, GLUP, ARGN, ...): neutral residues were counted as charged.

### Added
- `calibrate_dense_phase` / `DensePhaseCalibration`: one dense-phase rule shared
  by every consumer, with the smoothing bandwidth in Angstroms and a
  `relative_to_reference` column marking quantile-calibrated (relative) results.
- `gather_cluster_images`: puts a cluster into one periodic image along its own
  contact graph, independent of member order.
- Free-energy profiles carry `F_stderr` (and the size trace's autocorrelation
  time); `min_count` drops sizes seen too rarely to estimate; panel 3 of the
  monitor dashboard draws error bars.
- Partition summary columns `K_sem_naive`, `K_tau`, `K_n_eff`, `K_n_dropped`.
- Residence tables: `later_commit_idx`, `later_commit_frame`,
  `departure_to_commit_lag` — whether the guest's own assembly committed only
  after the guest left. Data for an ensemble test against pseudo-guests, not a
  label.
- Mechanism label `pre-commitment` in `mode="lineage"`: a guest that left before
  its lineage committed, with growth during the visit. Branch mode keeps its
  3.5.0 rule (OPEN-01).
- `classify_residues` warns, naming them, when residues fall into "other".

### Fixed
- Chemistry: neutral protonation variants classified as charged; `normalize=True`
  divided by the full symmetric sum (fractions summed to 0.5).
- Compare: numeric descriptors were never checked for pooling; descriptor names
  could silently overwrite measurements; `last_fraction` was unvalidated.
- CLI: `coana benchmark --help` exited with "unrecognized arguments".
- Network: empty transition tables raised `KeyError`; quotes in names broke GEXF.
- Convergence: overlapping Geweke windows were accepted, biasing z toward 0.
- Mechanism: two reason strings asserted facts a visit-scoped rule cannot see
  ("never reached N", "no commitment").
- Lineage: notes claimed persistence was a fate criterion; it never was.
  `_classify_lineage` no longer accepts the unused argument; classifications are
  provably unchanged.

### Changed — may break scripts
- `coana precompute` refuses a trajectory without a periodic box (exit 2).
  Supply the box (`--broadcast-box`, `--fallback-box`) or, for a system that
  really has no periodic boundaries, pass `--allow-no-box`. The Python API
  warns with `NoBoxWarning` instead of refusing.
- GEXF node attribute `occupancy` renamed `n_departures` (it counts departures).
- `assess_convergence` raises on overlapping windows; `summarize_cache` raises on
  an out-of-range `last_fraction` or a descriptor named after a measurement.
- The dense-phase threshold is calibrated once per series; pass
  `dense_threshold` for an absolute rule that is comparable between runs.

### License
MIT. Before this release the package carried no license. Relicensed under the
LGPL-2.1-or-later in 3.7.0, together with every other version.

## 3.5.1 — 2026-10-09

Fixes four defects in the 3.5.0 branch-local mechanism and directed fates, found
by an independent review and
reproduced on synthetic caches. Every 3.5.0 guest-role and directed-fate number
should be recomputed.

### Fixed
- **Commitment leaked between the halves of a split.** Sustained-commitment runs
  were shared through each assembly's predecessor, so after a split both halves
  carried one run: a guest on a half that shrank was labelled `passenger` because
  the *other* half stayed big. Commitment is now per assembly, along its own
  main-predecessor chain.
- **A dip below `commit_size` erased commitment.** An assembly that committed,
  dipped below the threshold and recovered started a new run, so a guest joining
  during the dip was credited with the recommitment (`catalytic`). Commitment is
  now irreversible along the assembly's own history; that guest is `passenger`.
- **A hop carried by a second guest was one visit.** Visit continuity used any
  shared chain, so two guests moving together into an unrelated assembly kept one
  visit. Continuity now needs a shared *host* chain whenever both assemblies hold
  hosts.
- **Directed fates used invented parent/child edges.** Every parent of a
  split/merge event was linked to every child (the Cartesian product), so a
  parent that fed only a dead-end child was scored `on-pathway` through a sibling
  it never touched. `parent_ids` / `child_ids` now follow the actual overlaps.
  Lineage membership (the undirected label) is unchanged.
- **`coana mechanism` ignored `--lineage-min-duration`**, and the mechanism
  classifier read every cluster in the trajectory even when given a filtered
  result. The filter is now applied, and assemblies of filtered-out lineages are
  removed from the classification itself.
- **`commit_frame` was an index.** Residence tables now carry `commit_idx` and
  the real frame number `commit_frame`.
- Docstring, CLI help and GUIDE no longer call the majority-species-as-guest run a
  control (it judges a different assembly); they describe the pseudo-guest control.

### Known limitation
Equal host overlaps between two successor candidates are still broken by total
cluster size.

### Tests
`tests/test_v351_regressions.py`: 8 cases with hand-worked answers, each paired
with a control; all 8 fail on 3.5.0.

### Correction to the 3.5.0 entry
The campaign numbers under "Effect on the alpha-synuclein campaign" below are
smoke-test values written before the full re-run and are superseded; the 3.5.0
re-run itself is superseded by the 3.5.1 re-run.

## 3.5.0 — 2026-10-06

### Fixed: guest roles were judged on the wrong assembly
`residence_events` / `coana mechanism` judged commitment, survival and
post-departure growth on the whole lineage. A lineage is every segment ever
linked by any split or merge, in both directions, including clusters that merge
in only later. A guest on a small assembly that never grew was therefore
labelled `passenger` or `catalytic` when a *different* branch had committed, or
when its own cluster merged into that branch after the guest had left.

The default rule is now `mode="branch"`:
- **Own-assembly tracks.** Every rule is judged on the guest's own assembly,
  followed through time by chain identity (successor and predecessor = the
  cluster holding most of its host chains).
- **Sustained commitment.** An assembly commits only when it holds
  `commit_size` host chains for `commit_duration` consecutive frames (default:
  the target's `min_duration`), so a one-frame touch of the threshold is not a
  commitment. The commit frame is the first frame of that run.
- **Hops start new visits.** A visit is cut when the guest hops directly into an
  unrelated assembly.

The 3.4.0 rule remains available as `mode="lineage"` / `--mode lineage`. On
real data it reproduces the 3.4.0 residence tables exactly.

Effect on the alpha-synuclein campaign (production PEG, share of bound frames):
- Ab40 passenger 28.6% → ~12.6%, incorporated 10.3% → ~21.7%.
- The catalytic class is essentially unchanged.
- The host-species control is unchanged.

### Added: directed fates
`directed_fates(result)` and `directed_fate_summary(df, min_span=...)`, plus
`coana lineage --directed-out CSV`, score every nucleation event (a segment with
no parent) by whether a target state is reachable *forward* through its own
descendants. The undirected lineage label is unchanged and still reported. It
groups shed fragments and late mergers with the product, so its on-pathway
fraction answers a looser question.

### Tests
`tests/test_v35_branch_local.py` adds 10 cases with hand-worked answers. Three of
them fail on the 3.4.0 rule, as intended.

## 3.4.0 — 2026-09-03
Species-aware Stage A; `partition`, `chemistry`, `hotspots`, `converged`,
`lineage`, `mechanism`, `compare` and `export` subcommands. See GUIDE.md §17.
