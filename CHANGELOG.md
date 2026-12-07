# Changelog

## Unreleased

### Documentation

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
  misses every contact across a box face: 10.3 % of chain-chain contacts and a
  largest cluster of 54.7 instead of 66.4 chains on average, on a 128-chain
  Martini run. With wrapped coordinates it also creates fake
  contacts (largest cluster 26 instead of 13). `meta["has_box"]` now records it.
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
