# CoAna User Guide

**Package:** `coana` 3.10.1 · **Engine:** CoAnaPure 1.3 · **Guide date:** 2026-12-08

A complete, example-driven guide to the toolkit: from a raw MD trajectory to
oligomer contact maps, aggregation-pathway tracking, split/merge-aware lineage
and fate analysis, lifetimes and rates, publication figures, and the
one-command HTML report. Numbers quoted in sections 3–14 come from the
reference run: 50 α-synuclein chains in Martini 3, 5 µs saved every 1 ns
(5001 frames, the run shown in the README), computed with the code shown next
to them (3.10).
Sections 17–19 use small designed systems whose answers are known by
construction.

> This guide is about *using* the toolkit. Section 14 covers running on a
> SLURM cluster.

**New since 3.5.1** (CHANGELOG.md has the full list):

| Version | What changed for a user | Where |
|---|---|---|
| 3.6 | The package is `coana` (`import coana`; `import oligomer_analysis` still works). Stage A refuses a trajectory without a periodic box | §2, §4.4 |
| 3.7 | LGPL-2.1-or-later; `coana citations`; caches load without pickle | §2 |
| 3.8 | Contact chemistry of each oligomer and lineage; warning when the cutoff reaches half the box height | §17.3, §4.4 |
| 3.9 | `coana features` (per-oligomer record, small-world terms), root routes, `coana compare-roots` | §18 |
| 3.10 | `coana survival`: lifetimes, competing ends, per-size rates, time to target; root matching by Jaccard index | §19, §18.3 |

---

> **A fuller manual.** `docs/manual` builds a PDF user manual with worked
> examples, a figure gallery and generated command, Python and column
> references; every command in it is run while it is built. Build it with
> `python docs/manual/build.py`. This guide stays the quick reference.

## Contents

1. [Concepts: what the toolkit computes](#1-concepts-what-the-toolkit-computes)
2. [Installation](#2-installation)
3. [Quick start: trajectory → report in three commands](#3-quick-start-trajectory--report-in-three-commands)
4. [Stage A: building the contact cache](#4-stage-a-building-the-contact-cache)
5. [The cache: loading, inspecting, subsetting](#5-the-cache-loading-inspecting-subsetting)
6. [Whole-system analysis](#6-whole-system-analysis)
7. [Classic pathway tracking and the 9-panel dashboard](#7-classic-pathway-tracking-and-the-9-panel-dashboard)
8. [Lineage and fate analysis](#8-lineage-and-fate-analysis)
9. [Publication layer: commitment, predictors, LLPS, hotspots](#9-publication-layer-commitment-predictors-llps-hotspots)
10. [Tables and exports](#10-tables-and-exports)
11. [Interactive temporal networks](#11-interactive-temporal-networks)
12. [Figures: house style, calibration and display options](#12-figures-house-style-calibration-and-display-options)
13. [The one-command HTML report](#13-the-one-command-html-report)
14. [Running on an HPC cluster](#14-running-on-an-hpc-cluster)
15. [Validation and reliability](#15-validation-and-reliability)
16. [Troubleshooting and FAQ](#16-troubleshooting-and-faq)
17. [Mixed systems and mechanism (v3.4)](#17-mixed-systems-and-mechanism-v34)
18. [Per-oligomer records, root routes and root comparison (v3.9)](#18-per-oligomer-records-root-routes-and-root-comparison-v39)
19. [Lifetimes, competing ends and time to target (v3.10)](#19-lifetimes-competing-ends-and-time-to-target-v310)
20. [Appendix: API index](#20-appendix-api-index)

---

## 1. Concepts: what the toolkit computes

The toolkit answers a specific scientific question about self-assembling
(aggregating) proteins in MD trajectories:

> Which oligomeric lineages progress toward productive aggregation, and which
> are off-pathway traps, dead ends, or transient nonproductive species?

Four definitions carry the whole analysis:

| Term | Definition |
|---|---|
| **Contact** | Two residues (bead groups) whose PBC-safe centres of geometry lie within `cutoff_contact` (typically 6.5 Å). Residue pairs closer than `intra_exclude` positions in sequence are excluded from the intra-monomer count. |
| **Contact map** `cmap[i,j]` | The number of residue–residue contacts between monomers *i* and *j* in one frame. |
| **Oligomer / cluster** | A connected component of the monomer graph in which an edge exists when `cmap[i,j] ≥ inter_thresh`. Size 1 = free monomer; size ≥ 2 = oligomer. |
| **On/off-pathway** | Decided by a lineage's **future fate** — whether its monomers persistently commit to a target aggregate — never by size alone. A temporary split (10-mer → 6+4 → 10-mer) stays one lineage with explicit split and merge events. |

The architecture is two-stage, and the stages talk through one file:

```
trajectory (.pdb/.gro/.trr/.xtc)
        │  Stage A — CoAnaPure engine (expensive, run once)
        ▼
  cache .npz  (cmaps · ninter · n_free · n_bound · seg_centers · boxes · meta)
        │  Stage B and beyond — cache-only (cheap, repeat freely)
        ▼
  system analysis · pathway tracking · lineages & fate · publication figures
  tables & Excel · interactive networks · HTML report
```

Because everything downstream reads only the cache, you can re-run any
analysis, change thresholds, or make new figures without touching the
trajectory again.

## 2. Installation

```bash
pip install coana        # from PyPI; installs the `coana` command
pip install .            # or from the package directory
coana version            # -> coana 3.10.1 (CoAnaPure engine 1.3)
coana citations          # what to cite for the version you installed
python -m pytest tests -q   # optional self-check from a checkout: 375 passed, 1 skipped
```

The import name is `coana`; `oligomer_analysis`, used throughout this guide,
is the same package under its older name, and both names refer to the same
objects. Install one exact version for a paper (`pip install coana==3.10.1`)
and quote it with the DOI that `coana citations` prints.

Requirements: Python ≥ 3.10 with NumPy, SciPy, pandas, matplotlib (plus
joblib, openpyxl, ipywidgets, plotly, networkx for specific features). No
compiled extensions of its own, so it installs anywhere — including cluster
login nodes.

**MDAnalysis is not required.** Install it only for cross-validation or exotic
formats: `pip install ".[mdanalysis]"`.

In a notebook, either install the package or put the package directory on the
path:

```python
from pathlib import Path
import sys
PROJECT_ROOT = Path(".").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
```

## 3. Quick start: trajectory → report in three commands

```bash
# 1. Stage A: build the contact cache (all CPU cores, crash-safe)
coana precompute --traj prod.xtc --topology prod.gro --frames all \
    --cutoff 6.5 --intra-exclude 2 \
    --segment-mode atom_blocks --atoms-per-monomer 295 --n-monomers 50 \
    --n-jobs -1 --checkpoint-every 200 --resume \
    -o cache_cut6.5.npz

# 2. Sanity-check what was computed
coana info cache_cut6.5.npz

# 3. One self-contained HTML analysis report (figures embedded, prints to PDF)
coana report cache_cut6.5.npz -o report.html --title "α-synuclein aggregation" --max-size 50
```

The same from Python:

```python
from oligomer_analysis import (
    PrecomputeConfig, precompute_cache_pure, load_cache, generate_html_report,
)

cfg = PrecomputeConfig(
    topology_file="prod.gro",
    traj_file="prod.xtc",
    frames=list(range(5001)),
    cutoff_contact=6.5, intra_exclude=2, n_jobs=-1,
    segment_mode="atom_blocks", atoms_per_monomer=295, n_monomers=50,
)
precompute_cache_pure(cfg, out_npz="cache_cut6.5.npz")
generate_html_report("cache_cut6.5.npz", "report.html", title="α-synuclein aggregation")
```

## 4. Stage A: building the contact cache

### 4.1 Input formats

| Format | Support | Notes |
|---|---|---|
| `.pdb` | native, streaming | single- or multi-`MODEL`; byte-offset index for random access; the fastest path with `parallel="process"` |
| `.gro` | native, streaming | single- or multi-frame |
| `.trr` | native | float32/float64 XDR; needs `topology_file` (`.pdb`/`.gro`) |
| `.xtc` | native | pure-Python 3dfcoord decompressor; needs `topology_file`; the slowest reader — for repeated heavy use convert once: `gmx trjconv -f traj.xtc -o traj.trr` |
| anything else (DCD, …) | via MDAnalysis extra | `precompute_cache` (original engine), or convert with `gmx trjconv` |

Coordinates from GRO/TRR/XTC are converted nm → Å automatically.

### 4.2 Defining monomers (segment modes)

The single most common pitfall in large Martini systems: **PDB chain IDs are
one character**, so a system with more chains than there are one-character
IDs reuses them, and Stage A may then read far fewer "chains" than there are
monomers, merging distinct monomers and silently corrupting every count.
Diagnose with:

```python
from oligomer_analysis import pdb_chain_id_summary
pdb_chain_id_summary("topology.pdb", atoms_per_monomer=295)
```

Then pick the segment mode that matches your topology:

| `segment_mode` | Monomer definition | When to use |
|---|---|---|
| `"mdanalysis"` (default) | unique chain-ID values | small systems with truly unique chain IDs |
| `"atom_blocks"` | `monomer = atom_index // atoms_per_monomer` | **the safe choice for large Martini PDBs**; equal-size monomers |
| `"residue_blocks"` | consecutive residue blocks of `residues_per_monomer` | monomers defined by residue count |
| `"atom_counts"` | explicit per-monomer atom counts, `monomer_atom_counts=[295, 295, 120, ...]` | mixed systems with unequal monomers |

### 4.3 Atom selection

Restrict the analysis to a subset of atoms *before* segmentation — for
example, drop solvent or keep only backbone beads:

```python
cfg = PrecomputeConfig(..., selection="not resname W ION")   # drop solvent
cfg = PrecomputeConfig(..., selection="resname BB")          # backbone beads only
```

Grammar (one clause, optionally negated; ranges are inclusive):

```
all
[not] resname NAME [NAME ...]     e.g. "not resname W ION NA CL"
[not] resid RANGE [RANGE ...]     e.g. "resid 1-140"
[not] chain ID [ID ...]           e.g. "chain A B"
[not] index RANGE [RANGE ...]     e.g. "index 0-9959"   (0-based atom index)
```

**Important:** with block segmentation, `atoms_per_monomer` then counts the
*selected* atoms per monomer (e.g. 83-bead monomers with 20 backbone beads →
`selection="resname BB", atoms_per_monomer=20`). The selection is recorded in
the cache metadata.

### 4.4 Periodic boundaries: an explicit policy

A quirk inherited from the original pipeline (full story in the engine
report, §8): in a multi-model PDB, a single *leading* `CRYST1` line is
**dropped from every frame** by MDAnalysis semantics, so such trajectories
have always been analysed **without PBC**.

- **Default (`broadcast_box=False`)** reproduces that behaviour bit-for-bit, so
  old results stay reproducible. Such a trajectory then has no box, and since
  3.6 that is no longer silent (see below).
- **`broadcast_box=True`** (CLI: `--broadcast-box`) applies the box to every
  frame — physically correct for constant-volume runs and **recommended for
  new analyses**. State your choice in your methods section.
- `fallback_box=(a, b, c, alpha, beta, gamma)` (CLI: `--fallback-box a,b,c`)
  supplies a box when the file has none at all.

**A trajectory without a box is refused (3.6).** Without periodic boundaries,
whole molecules lose every contact across a box face and wrapped coordinates
gain false ones. `coana precompute` therefore stops with exit status 2 when
the first requested frame has no box, and names the three ways out:
a trajectory that carries the box (XTC, TRR, GRO, or `CRYST1` in every PDB
model), `--broadcast-box`, or `--fallback-box`. Pass `--allow-no-box` only for
a system that really has no periodic boundaries. The Python API warns with
`NoBoxWarning` instead of refusing, and the cache records the outcome in
`meta["has_box"]`.

**Cutoff and box size (3.8).** The minimum-image contact search is exact for
any cell shape, triclinic included, while the cutoff is below half the
smallest box height. Stage A warns when it is not: a chain can then touch two
images of another.

### 4.5 Performance: workers, threads, processes, the index

```python
precompute_cache_pure(cfg, out_npz="cache.npz")                       # serial
precompute_cache_pure(cfg, out_npz="cache.npz")                       # cfg.n_jobs=-1: threads
precompute_cache_pure(cfg, out_npz="cache.npz", parallel="process")   # processes
```

- **Threads** (`cfg.n_jobs`, default mode) parallelise only the contact math.
  On trajectories whose cost is dominated by parsing they add little.
- **`parallel="process"`** distributes whole frame chunks — *parsing
  included* — across worker processes that seek through the byte-offset
  index (built automatically). This is the mode that scales with the number
  of cores on large PDB trajectories, with byte-identical output. PDB input
  only; other formats fall back to threads with a warning.
- **The index** (`coana index traj.pdb`, or automatic) is a one-off byte-offset
  sidecar (`<traj>.coanapure-index.npz`, staleness-checked) that also makes
  sparse frame subsets seek directly instead of reading the file from the
  start.

Full measured tables for every version and mode: engine report §6.6–§6.7.

### 4.6 Long jobs: progress, checkpoint, resume

```python
precompute_cache_pure(cfg, out_npz="cache.npz", parallel="process",
                      checkpoint_every=200, resume=True)
```

- Progress lines (rate + ETA) print at most every 2 s — readable in a
  terminal *and* in a SLURM log.
- `checkpoint_every=N` writes an atomic checkpoint
  (`cache.npz.checkpoint.npz`) every N frames. `resume=True` continues an
  interrupted run. The checkpoint is fingerprinted against the complete
  configuration (trajectory, frames, cutoff, selection, …), so a changed
  parameter can never contaminate a resumed cache. It is deleted after a
  successful save, and a resumed cache is byte-identical to an uninterrupted
  run.
- **Windows note:** a *script* using `parallel="process"` must call it under
  `if __name__ == "__main__":` (spawn re-imports the script in each worker;
  CoAnaPure raises a clear error if you forget). The `coana` CLI is already
  guarded; Linux needs no guard.

### 4.7 CLI reference

```
coana precompute   run Stage A            (--traj --topology --frames --cutoff
                                           --intra-exclude --segment-mode
                                           --atoms-per-monomer --n-monomers
                                           --monomer-atom-counts --selection
                                           --species --contact-classes
                                           --hotspot-blocks --contact-mode
                                           --broadcast-box --fallback-box
                                           --allow-no-box
                                           --n-jobs --parallel --checkpoint-every
                                           --resume --index-file -o --quiet)
coana index        build the byte-offset model index for a PDB
coana info         summarize a cache      (--json for full metadata)
coana report       build the HTML report  (see §13 for options)
coana timeline     interactive lineage timeline page       (§13)
coana benchmark    cross-validate CoAnaPure vs MDAnalysis
coana validate     check a --monomer-atom-counts layout against a .gro file
coana species      species-resolved contacts of an existing cache (§17.1)
coana partition    enrichment of each species in the assembly    (§17.2)
coana chemistry    contacts by interaction type                  (§17.3)
coana hotspots     residue-resolved cross-species contacts       (§17.4)
coana converged    steady-state test of an observable            (§17.5)
coana lineage      lineage fate table                            (§8, §17.6)
coana mechanism    what the guest species did                    (§17.7)
coana compare      many caches, one table                        (§17.8)
coana export       GEXF graphs and the transition matrix         (§17.9)
coana features     per-oligomer record, root routes              (§18)
coana compare-roots  same on-pathway roots in two analyses?      (§18.3)
coana survival     lifetimes, ends, per-size rates, time to target (§19)
coana version      print versions
coana citations    what to cite (--bibtex)
```

Every command prints its options with `--help`. `--contact-mode` chooses how
a contact is decided: `residue_cog` (default, the distance between residue
centres of geometry) or `min_atom` (the minimum distance over all atom pairs).
The two rules can pick different residue pairs at the same cutoff; neither set
is guaranteed to contain the other. The MDAnalysis engine (`precompute_cache` in Python)
supports `residue_cog` only and refuses CoAnaPure-only settings.

Frame specifications use Python slice semantics: `0:5001` = frames 0..5000
(stop exclusive), `0:5001:5` = every 5th, `0,10,20` = a list, `all` = the
whole trajectory (frame count resolved via the index or format headers).
`python -m oligomer_analysis …` is equivalent to `coana …`.

## 5. The cache: loading, inspecting, subsetting

```python
from oligomer_analysis import load_cache
cache = load_cache("cache_cut6.5.npz")

cache.frames        # (n_frames,)  trajectory frame numbers
cache.cmaps         # (n_frames, nseg, nseg)  monomer contact maps
cache.nintra, cache.ninter, cache.ntotal   # per-frame contact counts
cache.n_free, cache.n_bound                # per-frame monomer states
cache.seg_centers   # (n_frames, nseg, 3)  monomer centres of geometry
cache.boxes         # (n_frames, 6)        per-frame unit cell
cache.meta          # dict: cutoff, segment mode, engine tag, selection, ...
```

Utilities:

```python
from oligomer_analysis import (
    subset_cache_by_frames, subset_cache_by_indices, save_contact_cache,
)
cache_250 = subset_cache_by_frames(cache, range(1, 251))   # by frame number
save_contact_cache(cache_250, "cache_250.npz")             # save the subset
```

From the shell: `coana info cache.npz` prints frames, monomers, engine,
PBC status, selection, and the final bound fraction.

Alongside every cache, Stage A writes `<name>_contact_stats.csv` with the
per-frame `nintra/ninter/ntotal/n_free/n_bound` series — convenient for quick
plotting in any tool.

## 6. Whole-system analysis

The first look at any run: how much aggregation happened, and when.

```python
from oligomer_analysis import (
    load_cache, TargetStateConfig, PlotCalibration,
    build_lineages_from_cache, plot_whole_system_background,
)

cache = load_cache("cache_cut6.5.npz")
cal = PlotCalibration(max_oligomer_size=100, size_tick_step=10,
                      matrix_max_size=100, node_size_transform="sqrt")

lineage_result = build_lineages_from_cache(
    cache, inter_thresh=1, cluster_min_size=2, overlap_min=1,
    parent_frac_min=0.30, child_frac_min=0.30, union_cover_min=0.70,
    target_config=TargetStateConfig(min_size=10, min_duration=5, min_contribution=0.70),
)

fig, axes, df_system = plot_whole_system_background(cache, lineage_result, calibration=cal)
```

*Six panels from the reference dataset: oligomer count, largest and mean
oligomer size, contact counts, free vs bound monomers, and bound fraction —
the run aggregates from free monomers to a majority-bound system.*

The returned `df_system` DataFrame holds the same series numerically
(`build_system_summary_dataframe` builds it directly if you don't need the
figure).

## 7. Classic pathway tracking and the 9-panel dashboard

The original tracker follows individual oligomers as linear pathways — still
the best tool for a detailed look at one aggregate.

```python
from oligomer_analysis import analyze_from_cache

res = analyze_from_cache(
    cache, inter_thresh=1, size_thresh=3, continue_min_size=1,
    overlap_min=1, shrink_tolerance=3, dur_store_min=5,
)
finished = res["finished"]          # list of Pathway objects
best = max(finished, key=lambda p: (p.duration, max(p.sizes)))
print(best.label, best.duration, max(best.sizes))
# reference run: 67 pathways; the longest lives 3333 frames and reaches size 5
```

> **Recommended for new analyses: `follow="main_fragment"`.** The default
> (`follow="legacy"`) reproduces the historical tracker bit-for-bit — including
> a known artifact where, after a split like 10 = 8 + 2, the pathway follows
> the *small* fragment (sizes crash to 1–2 and recover; in the reference run
> 53 of 26,691 continuation steps, 0.2 %, take the wrong fragment, and they
> touch 44 of the 67 pathways). With
> `analyze_from_cache(..., follow="main_fragment")` each pathway follows the
> fragment sharing the most members (ties to the larger cluster): no wrong
> steps, 40 pathways instead of 67, and the longest pathway lasts the whole
> run (5001 frames).

### Size evolution of all pathways

```python
from oligomer_analysis.monitor import plot_pathway_sizes
plot_pathway_sizes(cache.frames, finished, min_duration=30, calibration=cal)
```

*Each trace is one tracked pathway (labels in short `ordinal` mode, §12).*

### Presence heatmap: which pathways exist when

```python
from oligomer_analysis import pathway_timeline_dataframe, plot_pathway_presence_heatmap_safe

df_pathways = pathway_timeline_dataframe(cache, finished, min_duration=1, label_mode="ordinal")
plot_pathway_presence_heatmap_safe(df_pathways, finished=finished,
                                   min_duration=30, max_pathways=40)
```

*The "safe" variant caps rows/columns so even hundreds of pathways cannot
produce an unreadable or memory-hungry figure.*

### The 9-panel dashboard for one oligomer

```python
from oligomer_analysis import monitor_oligomer_label

monitor_oligomer_label(cache, finished, label=best.label, inter_thresh=1,
                       calibration=cal, panel9_node_size=180)
```

*One pathway in depth: size trajectory, inter-monomer contacts, a
free-energy-style size landscape, the size transition matrix, connection
graphs at start/peak/end, compactness, MSD, and small-world network metrics.*

Single panels are available via
`plot_oligomer_panel(cache, finished, label, panel=1..9, inter_thresh=1)`,
with node-size controls `panel6_node_size=` / `panel9_node_size=`.

### Network snapshots

```python
from oligomer_analysis import plot_panel9_style_snapshot

plot_panel9_style_snapshot(cache, best.sets[-1],
                           best.start_idx + best.duration - 1,
                           inter_thresh=1, frame_is_index=True, node_size=400)
```

*The contact network of one oligomer in one frame; `plot_small_world_range`
renders a series of these across a frame window.*

### Cluster-size transition graph

```python
import numpy as np
from oligomer_analysis import build_cluster_transition_matrix, draw_transition_graph_from_prob

M = build_cluster_transition_matrix(lineage_result.frames_clusters, min_size=2)
P = M / np.where(M.sum(axis=1, keepdims=True) == 0, 1, M.sum(axis=1, keepdims=True))
draw_transition_graph_from_prob(P, thr=0.05, min_size=2, max_size=40, calibration=cal)
```

*How often clusters of size *n* become size *m* in the next frame — growth
runs up the diagonal, fragmentation below it.*

## 8. Lineage and fate analysis

The V2 layer replaces linear pathways with a **split/merge-aware graph**:

- an `OligomerSegment` is one continuous episode of a connected oligomer —
  a segment deliberately *ends* at every split or merge;
- a `LineageEvent` records each split, merge, birth, death, or rearrangement
  with full provenance (overlap matrices included);
- a `Lineage` is the connected family of segments, and **classification
  happens here**, from future fate.

```python
result = build_lineages_from_cache(
    cache,
    inter_thresh=1,          # edge rule: cmap >= 1 contact
    cluster_min_size=2,      # size 1 = monomer, not an oligomer
    overlap_min=1,           # min shared monomers to link frames
    parent_frac_min=0.30,    # min fraction of parent carried to child
    child_frac_min=0.30,     # min fraction of child coming from parent
    union_cover_min=0.70,    # split/merge grouping coverage
    target_config=TargetStateConfig(
        min_size=10,         # a "productive aggregate" is >= 10 monomers ...
        min_duration=5,      # ... persisting >= 5 frames
        min_contribution=0.70,
    ),
)

from oligomer_analysis import lineage_summary_dataframe
summary = lineage_summary_dataframe(result)   # one row per lineage
```

On the reference run this yields **68 lineages** (32 on-pathway,
1 off-pathway, 35 uncertain) built from 345 segments linked by 325
split, merge, birth and death events.

The classifier is a transparent rule set (auditable, not fitted): reached the
target → on-pathway; high future contribution and low trap score →
on-pathway; low contribution *and* (short-lived, or trapped, or non-growing)
→ off-pathway; otherwise uncertain.

Read the two on-pathway routes separately. The second (*material*) rule labels
a lineage on-pathway when most chains of one of its clusters later belong to a
target segment, so a dimer that lived two frames and whose chains were later
recruited into the aggregate is on-pathway too. The column `target_reached`
says which lineages contain a target segment themselves; in the reference
run, 1 of the 32 on-pathway lineages did.

### Directed fates of roots

`directed_fates(result)` (and `coana lineage --directed-out roots.csv`) follows
every **root**, a segment with no parent, forward through its own descendants.
Roots are the clusters present in the first analysed frame, whose formation was
not observed, and the later births. With the default inheritance fractions a
later-born dimer is always two chains that were unclustered in the previous
frame, so most roots are dimers by construction; tell them apart by their
histories, not their size at birth.

`fate` is `on-pathway` when a target segment is reachable forward,
`uncertain` when a descendant is still alive at the end without one, and
`off-pathway` otherwise. Reachability includes **merging into an aggregate
that already has the target size**, so an on-pathway root is not necessarily
one whose descendants built the aggregate. `frames_to_target` is the time to
the *start* of the first reachable target segment, which can precede the first
frame at which that segment holds `min_size` chains. Directed fates depend on
the cluster and inheritance settings and on `min_size` and `min_duration`;
they do not use the contribution thresholds or the trap score.

Three later additions start from this table: how each root reached the target
(its own growth, or a merger with a large cluster it did not build; §18.2),
whether two analyses find the same on-pathway roots (§18.3), and how long a
root takes to reach the target when dissolution competes with it (§19.3).

### Lineage graph

On a long run the full graph (345 segments here, many thousands in larger
systems) is hard to read; zoom into the window you care about with `subset_cache_by_frames` and rebuild
the lineages there (tracking a subset is fast):

```python
from oligomer_analysis import plot_lineage_graph, subset_cache_by_frames

window = subset_cache_by_frames(cache, range(0, 301))     # the first 300 ns
result_win = build_lineages_from_cache(
    window, inter_thresh=1, cluster_min_size=2, overlap_min=1,
    parent_frac_min=0.30, child_frac_min=0.30, union_cover_min=0.70,
    target_config=TargetStateConfig(min_size=10, min_duration=5, min_contribution=0.70),
)
plot_lineage_graph(result_win, calibration=cal, node_size_by="max_size",
                   show_labels=False)
```

*Frames 0–300 (37 lineages, 92 segments): nodes are oligomer episodes
(sized by max size, colored by fate class); edges are split/merge events,
colored by event type. The large on-pathway families sit at the centre;
short-lived off-pathway and uncertain episodes ring the outside. A lineage
that fragments and re-forms stays one connected family.*

### Fate plot

```python
from oligomer_analysis import plot_lineage_fate
plot_lineage_fate(result, calibration=cal)
```

*Size vs time for every lineage, colored by classification — the one-figure
summary of which aggregates mattered.*

For deep dives, `plot_on_off_pathway_dashboards(cache, result, inter_thresh=1)`
renders the full 9-panel dashboard for a representative on-pathway and
off-pathway lineage side by side.

## 9. Publication layer: commitment, predictors, LLPS, hotspots

This layer turns monitoring output into hypothesis tests: *can structure
predict fate?*

```python
from oligomer_analysis import (
    build_feature_table, target_state_table,
    figure_commitment_predictors, figure_llps_coupling, figure_contact_hotspots,
)

features = build_feature_table(cache, result, inter_thresh=1)  # per-segment descriptors
targets  = target_state_table(result)                          # the productive aggregates
```

`features` contains, per segment: `mean_contact_density`,
`mean_weighted_contacts`, `contact_persistence`, `exchange_fraction`,
`size_slope`, `mean_rg`, small-worldness, and (joined by default) the future
**commitment score** — the fraction of the segment's monomers that end up in
a target aggregate. Since 3.9 the same table is one command
(`coana features`), and it carries the contacts and radius of gyration at
formation and at the end, the terms of the small-world index and the
censoring flags; §18.1 describes it.

### Do structural descriptors predict commitment?

```python
figure_commitment_predictors(cache, result, inter_thresh=1)
```

*Each panel scatters one early structural descriptor against the future
commitment score — the correct inference direction for a publication claim
(fate is assigned independently, structure is tested as a predictor).*

### LLPS-style dense/dilute observables

```python
figure_llps_coupling(cache, result)
```

*Left: dense-phase fraction over time (grid-density definition from cached
monomer centres). Right: dense-phase exposure by fate class. These are
operational labels — validate against visualization and replicates.*

### Contact hotspots

```python
figure_contact_hotspots(cache, result, inter_thresh=1)
```

*Monomer-pair contacts enriched in on-pathway vs off-pathway lineages. The
default cache stores monomer-level contacts; extend Stage A if residue-level
hotspot maps are needed.*

## 10. Tables and exports

```python
from oligomer_analysis import (
    oligomer_sizes_by_frame_dataframe, oligomer_summary_by_frame_dataframe,
    save_oligomer_frame_excel, save_all_monitoring_csvs, collect_cluster_sizes,
)

df_olig    = oligomer_sizes_by_frame_dataframe(cache, result.frames_clusters, min_size=2)
df_summary = oligomer_summary_by_frame_dataframe(df_olig)
save_oligomer_frame_excel(df_olig, df_summary, "oligomer_frame_analysis.xlsx")
```

- `df_olig`: one row per oligomer per frame (frame, size, members).
- `df_summary`: per-frame aggregate statistics.
- The Excel export writes both as two sheets of one file — the format
  collaborators actually open.
- `save_all_monitoring_csvs(...)` dumps the classic monitoring series;
  `lineage_summary_dataframe`, `build_feature_table`, `target_state_table`
  are ordinary DataFrames — use `.to_csv()` / `.to_excel()` freely.

## 11. Interactive temporal networks

For exploring lineages interactively (hover, zoom, filter) in a notebook:

```python
from oligomer_analysis import (
    build_temporal_network_dataframe, plot_lineage_temporal_network,
    export_lineage_temporal_html, lineage_network_filter_panel,
)

df_net = build_temporal_network_dataframe(cache, result)
plot_lineage_temporal_network(df_net)                    # Plotly figure
export_lineage_temporal_html(df_net, "lineage_network.html")   # shareable file
```

`lineage_network_filter_panel(...)` adds ipywidgets controls (fate class,
size, frame window) and `make_lineage_temporal_animation(...)` renders an
animated version. These are Plotly-based and therefore live in the notebook /
exported HTML rather than in this static guide.

## 12. Figures: house style, calibration and display options

Since 3.11 every figure CoAna draws follows one style, so figures from
different commands can sit in the same paper: journal column widths (single
3.25 in, one-and-a-half 5.0 in, double 7.0 in), 7-8 pt sans-serif text, the
Okabe-Ito colour-blind-safe palette, no decorative titles or grids, units on
every axis, and fonts embedded in vector output so a journal can edit the text.
Fate colours (green on-pathway, orange-red off-pathway, grey uncertain) mean the
same thing in every figure, in the HTML report and in the interactive page.

```python
from oligomer_analysis import coana_style, figure_size, save_figure, audit_figure

save_figure(fig, "figures/fig3", formats=("pdf", "png", "svg"))  # 600 dpi, fonts embedded
print(audit_figure(fig) or "no layout problems")                  # overlaps, clipping, font sizes

with coana_style():                      # your own matplotlib settings are untouched outside
    fig, ax = plt.subplots(figsize=figure_size("single", 2.2))
```

To switch the style off for the rest of a session, call `set_plot_style(False)`.

Large aggregates (up to ~100 monomers) break naive plots. One
`PlotCalibration` object fixes axes, ticks, matrix sizes, network node sizes
and the time axis across *every* figure:

```python
from oligomer_analysis import PlotCalibration

cal = PlotCalibration(
    time_per_frame=1.0, time_unit="ns",  # frame axes become time axes (3.11)
    figure_width="double",               # "single", "onehalf" or "double" (3.11)
    max_oligomer_size=100,   # size axes end here
    size_tick_step=10,
    matrix_max_size=100,     # transition-matrix display cap
    node_size_min=10, node_size_max=120,
    node_size_transform="sqrt",   # node area ~ sqrt(size): big nodes can't dominate
    pathway_label_mode="ordinal", # "oli8" instead of "oli8_16_20_25_26"
)
```

A cache does not store the trajectory's time step, so an axis reads in frames
until you give `time_per_frame`; `coana report` takes `--time-per-frame` and
`--time-unit` for the same reason.

Pass `calibration=cal` to any plotting function. Related controls:

- **Label modes**: pathway labels store their founding members
  (`oli8_16_20_25_26`); display them short with `mode="ordinal"` globally
  (via calibration) or per plot (`label_mode="ordinal"`). Full labels remain
  the internal identifiers either way. `format_oligomer_label` /
  `display_oligomer_label` convert explicitly.
- **Node sizes**: `panel6_node_size=` and `panel9_node_size=` on the
  dashboard and panel functions.
- **Legends**: `show_legend=False` (or via calibration) for crowded figures.

## 13. The one-command HTML report

Everything in sections 6–10, generated automatically as **one self-contained
HTML file** (all figures embedded as images; no external resources; prints to
PDF from any browser):

```bash
coana report cache_cut6.5.npz -o report.html \
    --title "α-synuclein aggregation" --max-size 50 \
    --inter-thresh 1 --min-size 10 --min-duration 5 --min-contribution 0.70
```

```python
from oligomer_analysis import generate_html_report
generate_html_report("cache_cut6.5.npz", "report.html",
                     title="α-synuclein aggregation")
```

The report contains: headline stat tiles, the full run configuration and
methods with your actual parameters, system evolution figures, oligomer
population statistics and tables, contact maps, the lineage/fate analysis,
reproducibility metadata (including the exact regeneration command), and an
engine-capabilities appendix. `--no-lineage` skips the slow lineage build for
a quick population-only report. Figures render headless (Agg), so the report
can be generated inside a batch job.

### The interactive lineage timeline

The report's lineage graph uses a force-directed layout: good for topology,
useless for chronology. `coana timeline` renders the same segments and events
on a **real frame axis**, so splits and merges read left to right in the order
they happened, and inlines the result into one self-contained page:

```bash
coana timeline cache_cut6.5.npz -o TIMELINE.html \
    --frame-lo 640 --frame-hi 820 \
    --inter-thresh 1 --min-size 10 --min-duration 5
```

```python
from oligomer_analysis import generate_lineage_timeline
generate_lineage_timeline("cache_cut6.5.npz", "TIMELINE.html", frame_lo=640, frame_hi=820)
```

The lineage flags match `build_lineages_from_cache` and the `--min-*` flags
define the target state that drives the on/off-pathway colouring, so a system
unlike the reference run is a matter of flags, not code. Cost grows with the
number of *segments*, not frames, so window a long trajectory to keep the page
responsive; `docs/lineage_timeline/README.md` documents the page's marks and
controls.

## 14. Running on an HPC cluster

A minimal batch script:

```bash
#SBATCH --cpus-per-task=16 --mem=8G --time=01:00:00
coana precompute --traj traj.pdb --topology topo.pdb --frames all \
    --cutoff 6.5 --intra-exclude 2 \
    --segment-mode atom_blocks --atoms-per-monomer 295 --n-monomers 50 \
    --n-jobs "$SLURM_CPUS_PER_TASK" --parallel process \
    --checkpoint-every 200 --resume -o cache.npz
coana report cache.npz -o report.html
```

Why this works well on a cluster: coordinates are streamed frame by frame and
never loaded whole (the chain contact maps are kept until the cache is written, so memory grows with the
number of frames and the square of the number of chains),
process-parallel parsing that scales with
the node's cores, checkpoint/resume so walltime kills cost nothing (resubmit
the same script), progress lines in the SLURM log, and a single-file report
you `rsync` home.

## 15. Validation and reliability

- **Cross-validated against MDAnalysis 2.9**: contact maps, inter-monomer
  contacts, free/bound counts, frames and boxes match *exactly*; segment
  centres to ~1e-4 Å; `nintra`/`ntotal` within ±1 on a few frames (documented
  float32-vs-float64 rounding at the cutoff — CoAnaPure computes in float64
  and is the more accurate side). Re-run the comparison on your own data any
  time: `coana benchmark --traj traj.pdb --frames 0:250` (needs the
  `mdanalysis` extra).
- **Byte-identity across execution modes**: serial, threaded,
  process-parallel, indexed, checkpoint-resumed — all produce byte-identical
  caches, verified on the real production trajectory.
- **329 automated tests** (`python -m pytest tests -q`; 328 pass and 1, which
  needs a reference trajectory that is not shipped, is skipped), run by
  continuous integration on
  Linux and Windows with Python 3.10 and 3.13. They include brute-force
  neighbour-search references (triclinic cells included), XTC decoding vs
  MDAnalysis-written files, designed split/merge histories with known ground
  truth, and survival estimators checked against values counted by hand.
- Full measured performance history: engine report §6.

## 16. Troubleshooting and FAQ

**"My PDB system shows fewer segments than it has monomers."**
Chain-ID reuse — use `segment_mode="atom_blocks"` (§4.2).

**"`coana precompute` stops with 'No periodic box in this trajectory'."**
Your multi-model PDB has one leading `CRYST1`, which the legacy-compatible
default drops, or the file has no box at all (§4.4). Pass `--broadcast-box`
(`broadcast_box=True`) or `--fallback-box a,b,c`. From Python the same case
gives a `NoBoxWarning` and the run continues without periodic boundaries.

**"The median lifetime has no upper confidence limit (`nan`)."**
The upper confidence band of the survival curve never falls to 0.5, usually
because few segments end late (§19.1). Report the median with its lower limit,
or the restricted mean, which is always defined.

**"`coana compare-roots` matches almost no roots."**
The default matches roots with identical chain sets at birth. A different
cutoff or stride often adds or drops one chain at that moment; allow
overlapping sets with `--min-jaccard` and widen `--tol` to at least the stride
(§18.3).

**"`parallel='process'` crashes on my Windows machine."**
Put the call under `if __name__ == "__main__":` — the error message says
exactly this. Notebooks and the CLI are unaffected; Linux is unaffected.

**"XTC reading is slow."**
Expected — the decompressor is pure Python by design (zero dependencies).
Convert once with `gmx trjconv -f traj.xtc -o traj.trr` for repeated use.

**"My batch job hit the walltime."**
Run with `--checkpoint-every 200 --resume` and simply resubmit; the job
continues where it stopped (§4.6).

**"Frames don't match what I asked for."**
Frame specs are Python slices — `0:250` means frames 0..249. `coana info`
shows what a cache actually contains.

**"The old MDAnalysis engine prints garbage / crashes on Windows."**
Up to 3.10.1 that engine printed a check mark that a Windows console or a
redirected output file cannot encode; run those versions with
`PYTHONIOENCODING=utf-8`. From 3.10.2 messages that name a file or a species
write non-ASCII characters (such as Greek letters) as escapes, and the `coana`
command writes any other character its console cannot encode as an escape
instead of stopping.

**"Can I trust a resumed / parallel cache?"**
Yes — checkpoints are configuration-fingerprinted and every execution mode is
byte-identical (§15).

## 17. Mixed systems and mechanism (v3.4)

Version 3.4 turns the toolkit from a single-component aggregation tracker into
one that can answer the questions a **co-aggregation** study actually asks:
which species is inside the assembly, which residues touch which, whether the
minority component is *part of* the aggregate or merely *helps it form*, and
whether any of those numbers are converged and comparable across runs. Every
feature is reachable both from Python and from a `coana` subcommand, and every
one was built against a synthetic system whose answer is known by construction
(`tests/test_v34_features.py`).

### 17.1 Tell Stage A the composition once: `--species`

```bash
coana precompute --traj prod.xtc --topology start.gro --frames all --cutoff 6.5 \
    --species "aSyn:295x50,Ab40:92x10" --contact-classes --hotspot-blocks 5 \
    --n-jobs -1 --parallel process -o cache.npz
```

`--species` is `name:beads_per_chain x n_chains`, comma-separated, **in
topology order**. It sets the monomer block sizes (so `--segment-mode` and
`--monomer-atom-counts` are no longer needed for mixtures), switches to
`atom_counts` segmentation automatically (Martini PDBs reuse chain ids after
~62 chains, so chain-id segmentation is unsafe for large boxes) and records the
species in the cache. From then on nothing downstream has to be told the
composition again: `SpeciesMap.from_cache(cache)` recovers names and counts,
and two species of equal size can no longer be confused.

Two optional extras are computed while the residue-pair list is still in
scope, and **cannot be added to a finished cache** (residue identity is gone
once contacts are binned to chains):

| Option | Stores | Cost |
|---|---|---|
| `--contact-classes` | per frame, a 6×6 matrix of inter-chain contacts by residue chemistry: `apolar`, `aromatic`, `polar`, `cation`, `anion`, `other`; from 3.8 also the same counts per chain pair in contact (sparse) | matrix negligible; the per-pair rows grow with the contacting chain pairs (50 α-synuclein chains, 5001 frames: 5.0 M rows, cache 20 MB instead of 6 MB) |
| `--hotspot-blocks N` | a `(N, S, S, R, R)` residue×residue contact tensor between species, summed in `N` time blocks | ~`N·S²·R²·4` bytes, e.g. 5 blocks × 295² × 4 species-pairs ≈ 7 MB; folded as frames arrive, never held per frame |

`coana info` shows the species line and an `extras :` line naming what the
cache carries.

### 17.2 Where does each species sit? `coana partition`

```bash
coana partition cache.npz --last-fraction 0.25 -o partition.csv
```

Reports, per species, the **partition coefficient** K = (mole fraction inside
the largest assembly) / (mole fraction in the box), with SD and SEM over the
late window, and the free-chain count and concentration. K > 1 means enriched
in the assembly. This is the quantity a recruitment/co-localisation experiment
reports, so it is the number a simulation should quote beside one.

The free-chain table also carries `dilute_phase`: `False` when fewer than ~5 %
of a species' chains are ever free. In that regime a saturation concentration
is noise (its SD exceeds its mean) and the tool says so rather than returning
a c_sat that looks like a measurement.

Python: `partition_coefficients`, `partition_summary`,
`free_monomer_concentration`.

### 17.3 What holds the assembly together? `coana chemistry`

```bash
coana chemistry cache.npz --last-fraction 0.25 -o chemistry.csv
```

Needs `--contact-classes` at Stage A. Prints the inter-chain contact budget by
interaction type, each pair labelled by its physical channel (`salt bridge`,
`hydrophobic`, `cation-pi`, `polar/charged`, `like-charge repulsive contact`),
with the late-window mean and its share of all contacts; `fraction_late` sums
to 1. Two derived series are printed directly: the salt-bridge count and the
hydrophobic share.

This is how an electrostatics conclusion is *shown* rather than inferred: if
salt suppresses aggregation, the salt-bridge channel should be the one that
shrinks. Python: `contact_class_summary`, `contact_class_dataframe`,
`salt_bridge_timeseries`, `hydrophobic_fraction_timeseries`.

**Per oligomer and per lineage (3.8).** From 3.8, `--contact-classes` also
stores the same decomposition for every chain pair in contact (sparse rows
`chain_lo, chain_hi, class_lo, class_hi, count`), so the chemistry of each
oligomer can be read off the cache: only contacts between two chains of the
oligomer count.

```bash
coana chemistry cache.npz --per-oligomer seg_chem.csv --per-lineage lin_chem.csv \
    --min-size 10 --min-duration 5
```

`seg_chem.csv` has one row per oligomer segment (`segment_id`, `lineage_id`,
`frames`, `contacts`, `mean_contacts` and the fraction of its contacts in each
channel, e.g. `salt_bridge_fraction`, `hydrophobic_fraction`), pooled over the
segment's frames; `lin_chem.csv` pools all segments of a lineage. Join them on
`segment_id`/`lineage_id` with the lineage, directed-fate and feature tables.
Python: `oligomer_class_matrix(cache, frame_index, members)` for one oligomer
in one frame, `segment_chemistry_timeseries(cache, segment)` for its lifetime,
`oligomer_chemistry_tables(cache, result)` for all of them. Caches made before
3.8 hold only the system-wide matrix; rebuild Stage A to get these.

### 17.4 Which residues bind which? `coana hotspots`

```bash
coana hotspots cache.npz --species-a aSyn --species-b Ab40 \
    --regions "N-term:1-60,NAC:61-95,C-term:96-140" --top 20 -o hotspots.csv
```

Needs `--hotspot-blocks` at Stage A. Gives the residue-level cross-species
contact matrix, the per-residue profile (1-based `resid`, ready for a sequence
plot), the top residue pairs, and — with `--regions` — a region table whose
`enrichment` is the region's share of the interface divided by its share of
the sequence, so "the NAC region drives binding" is separated from "the NAC
region is simply long". The per-block table shows an interface forming or
shifting over time.

Python: `residue_hotspot_matrix`, `residue_hotspot_profile`,
`top_residue_pairs`, `region_contact_table`, `hotspot_block_dataframe`.

### 17.5 Is the run converged? `coana converged`

```bash
coana converged cache.npz --all -o convergence.csv     # exit status 1 if not
```

Two independent tests must both pass: a Geweke comparison of the first 10 %
and last 50 % of frames using autocorrelation-corrected standard errors, and
a late-window relative drift below 10 %. The table also reports the integrated
autocorrelation time, the effective sample count and both the naive and the
corrected SEM — over 1000 correlated frames the naive error can be ten times
too small. A non-converged run is not hidden: the mean is printed with the
instruction to quote it as a lower bound or extend the run.

Python: `assess_convergence`, `convergence_dataframe`,
`integrated_autocorrelation_time`.

### 17.6 Lineages that know their composition: `coana lineage`

```bash
coana lineage cache.npz --min-size 10 --min-duration 5 \
    --lineage-min-duration 50 --sweep 6,8,10,12,15 -o lineages.csv
```

The lineage table now carries `n_<species>`, `peak_<species>`,
`n_species_present`, `is_hetero` and `hetero_fraction` whenever a species map
is available, so the central question of a co-aggregation study — *are the
on-pathway lineages the mixed ones?* — is one line of the output
(`composition vs fate`). One-component tables keep their original shape.

Three guardrails, each tied to a misreading that has actually happened:

* **Warnings** are printed automatically when the tracker is counting
  transient dimers (more lineages than chains), when the target size cannot be
  reached in this box, when no lineage reaches it, or when the median lineage
  lasts ≤ 2 frames. The same list is on `result.warnings`.
* **`--lineage-min-duration N`** keeps only lineages lasting ≥ N frames and
  returns a self-consistent result (segments and events filtered with them).
  With the default `--cluster-min-size 2` a 50-chain box produces thousands of
  two-frame dimers; a persistence floor is usually the difference between raw
  output and a result.
* **`--sweep`** re-classifies against several target sizes and prints a
  verdict: *stable*, *varies monotonically* (quote the trend), or
  *non-monotonic and wide* (the target size is driving the result).

Python: `build_lineages_from_cache(..., species_map=smap)`,
`attach_species_compositions`, `lineage_warnings`, `filter_lineages`,
`target_size_sweep`, `sweep_verdict`.

### 17.7 Incorporation or catalysis? `coana mechanism`

```bash
coana mechanism cache.npz --guest Ab40 --commit-size 10 --after-window 20 \
    --frame-interval-ns 10 --min-size 10 --min-duration 5 -o residence.csv
```

Follows every chain of the *guest* species through the host assemblies it
visits and classifies each visit by its relationship to the host's
**commitment**. Since 3.5.0, commitment is judged on the guest's *own* assembly,
followed by chain identity, and requires `--commit-size` host chains (by default
the lineage target size) held for `--commit-duration` consecutive frames (by
default `--min-duration`). The 3.4.0 rule, which used the whole split/merge
lineage and could hand a guest another branch's commitment, is still available
as `--mode lineage` for comparison; see CHANGELOG.md.

| Class | Meaning |
|---|---|
| `incorporated` | present at commitment and still there at the end — part of the product |
| `catalytic` | present at commitment, then left while the assembly held or kept growing — promotes formation without joining the product |
| `passenger` | joined an assembly that had already committed — recruited by the aggregate, not contributing to its formation |
| `promoting` | the assembly grew during the visit but never committed |
| `transient` | present at commitment but the assembly shrank after departure |
| `bystander` | no commitment and no growth — an encounter, not a mechanism |

The summary gives both `visit_share` (each visit weighted equally) and
`frame_share` (weighted by residence time); reporting only the former makes
bystanders look like the dominant mechanism. Exchange statistics (visits per
chain, mean residence, bound fraction, exchange rate per chain per µs) follow.

Running it with the majority species as guest is **not** a fair control: those
chains are then judged against an assembly of the minority species, a different
question. The fair control designates a random subset of host chains (as many as
there are guest chains) as pseudo-guests and keeps the rest as host, so guest and
pseudo-guest are judged against the same assembly. Use several random draws.

Pass `--lineage-min-duration` (e.g. 50) here as everywhere else: since 3.5.1 the
filter removes short-lived assemblies from the classification itself, not just
from the output.

Python: `residence_events`, `residence_dataframe`, `mechanism_summary`,
`exchange_statistics`.

### 17.8 Many runs, one table: `coana compare`

```bash
coana compare runs/*/cache.npz \
    --descriptor-regex "runs/(?P<cond>[0-9.]+[a-z]+)_(?P<ff>[a-z]+)/" \
    --group-by cond --min-size 10 --min-duration 5 --lineage-min-duration 50 \
    -o campaign.csv
```

One row per cache: identity, late observables, convergence verdict, per-species
bound fractions and K, lineage counts, `on_fraction`, and the species×lineage
join (`on_fraction_hetero` vs `on_fraction_pure`). Descriptors come from a
named-group regex applied to the **path**; when all caches share a file name
the label becomes `directory/stem`.

With `--group-by`, `-o` receives the grouped table and the per-run rows are
written beside it as `<stem>_runs.csv` — a grouped mean is only defensible next
to the rows behind it.

`--group-by` aggregates (mean, SD, SEM, n) and — critically — reports
`mixed_columns`: descriptors that vary *within* a group but are not in
`--group-by`. This is the direct guard against pooling runs of two force-field
variants under one condition label: the terminal prints an explicit warning
naming the offending column. `--no-lineage` makes a campaign-wide sweep fast;
`--skip-errors` records unreadable caches instead of stopping.

Python: `summarize_cache`, `compare_caches`, `group_summary`.

### 17.9 Networks for Gephi: `coana export`

```bash
coana export cache.npz --what both --composition-states --max-state-size 15 \
    --min-size 10 --out-dir gexf/
```

Writes two GEXF 1.2 files (no library dependency): the lineage graph (one node
per segment, edges for the events that connect them) and the coarse
state-transition network whose states are cluster sizes, or size + composition
with `--composition-states` (`"12(10aSyn+2Ab40)"`). `--max-state-size N`
collapses everything at or above N into one capped state, which keeps the
network readable when a run ends in one large aggregate; it is not absorbing,
since a cluster that drops below N leaves it. A `solution` pseudo-state
receives a step from every cluster with no successor and sends one to every
next-frame cluster that no predecessor chose, which includes births and the
unselected fragments of splits. Rows with outgoing observations, including
self-transitions, normalise to conditional transition probabilities; rows
without outgoing observations stay zero, never uniform, because such a state
has no measured dynamics. The CSV is a long-form edge table with counts and
probabilities, filtered by `--min-count` like the GEXF edges.

Python: `state_labels_by_frame`, `transition_counts`, `transition_matrix`,
`transition_dataframe`, `write_lineage_gexf`, `write_transition_gexf`.

### 17.10 Speed

Per-frame clustering now uses `scipy.sparse.csgraph.connected_components`
with the original component ordering preserved (a pure-Python fallback is
kept and tested against it). Building lineages for a 2000-frame, 60-chain
cache dropped from ~80 s to a few seconds, which is what makes the target-size
sweep and campaign-wide comparison practical.

---

## 18. Per-oligomer records, root routes and root comparison (v3.9)

Version 3.9 turns three analyses that used to need a script into functions and
commands: the record of each oligomer, the way each root reaches the target,
and a test of whether two analyses of one system find the same on-pathway
roots. All three read the cache only, share the lineage options of
`coana lineage` (`--min-size`, `--min-duration`, `--lineage-min-duration`, …),
and are checked on designed graphs in `tests/test_v390_features.py`.

The outputs below come from a designed 14-chain, 12-frame system
(`tests/test_survival.py`): nothing is clustered in frame 0; two trimers and a
dimer form in frame 1; the trimers merge into a hexamer in frame 3; the
hexamer grows to 10 chains in frame 5, when the dimer dissolves; the 10-mer is
still there in the last frame. The target is 10 chains for 5 frames.

### 18.1 What is each oligomer like? `coana features`

```bash
coana features cache.npz -o seg.csv --per-lineage lin.csv \
    --timeseries frames.csv --segments seg3
```

```
built   : 2 lineages, 4 segments
segments: 4; left-censored 0, right-censored 1
small-world S (segments with >= 8 chains): 1 scored, median 1.00, range 1.00-1.00
```

`seg.csv` has one row per segment of the lineage graph (§8):

| Columns | Meaning |
|---|---|
| `start_frame`, `end_frame`, `duration` | lifetime in analysed frames |
| `left_censored`, `right_censored` | present in the first or the last analysed frame, so the lifetime is a lower bound |
| `initial_size`, `final_size`, `max_size`, `mean_size`, `growth_rate`, `size_slope` | size history |
| `mean_weighted_contacts`, `initial_…`, `final_…` | inter-chain residue contacts divided by the number of chain pairs of the oligomer: mean, at formation, at the end |
| `mean_contact_density`, `mean_degree` | fraction of chain pairs in contact; mean degree of the chain contact graph |
| `mean_rg`, `initial_rg`, `final_rg` | radius of gyration of the chain centres, gathered across the periodic boundary (length unit of the cache) |
| `contact_persistence` | for each chain pair that is ever in contact, the fraction of the frames in which both chains belong to the segment and are in contact; mean over pairs |
| `exchange_fraction` | 1 − Jaccard index of the first and the last chain set: 0 when the membership is unchanged |
| `mean_smallworld_S`, `_C`, `_L`, `_Cr`, `_Lr`, `n_smallworld_snapshots` | small-world index S = (C/C_r)/(L/L_r) of the chain contact network and its four terms: clustering and path length of the network, and of random graphs with the same numbers of chains and edges (Humphries and Gurney 2008) |

Small-worldness is scored in frames where the oligomer has at least
`--smallworld-min-size` chains (default 8; 0 switches it off), against
`--n-rand` random graphs (default 20) with a fixed `--seed`. In the designed
system every chain touches every other, so S = 1: a complete graph is not a
small world. Read S together with its terms; S alone cannot tell high
clustering from short paths.

`--per-lineage` pools the segments of each lineage: per-frame quantities (size, contact
density, degree, weighted contacts, Rg) are averaged over all segment-frames, so a
long segment weighs more than a one-frame one; S is weighted by its scored
snapshots; growth rate, persistence and exchange are plain means over segments. `--timeseries` writes the
same quantities **frame by frame** (one row per segment and frame, plus the
chain count of each species when the cache has a species map); `--segments`
restricts it to the segments you name, which keeps the file small.
`--min-seg-duration N` writes only segments lasting at least N frames (in both
files). Small-world counts include only snapshots with a finite S.

```python
from oligomer_analysis import (
    compute_segment_features, compute_lineage_features, segment_timeseries,
)
seg    = compute_segment_features(cache, result, inter_thresh=1)
lin    = compute_lineage_features(seg)
frames = segment_timeseries(cache, result, inter_thresh=1, segment_ids=["seg3"])
```

### 18.2 How did each root reach the target? `--routes`

A root is on-pathway when a target segment is reachable forward through its
descendants (§8). That includes a small cluster that merged into an aggregate
which already had the target size. The route table reports the graph facts
behind the label:

```bash
coana features cache.npz --routes routes.csv        # or: coana lineage --routes-out
```

```
targets : 1 target segments; first seg3 at frame index 3
roots   : 3; 2 reach a target, 2 the first one, 0 through a merger with a large cluster they did not build on the route to the target (merge events only)
```

| Column | Meaning |
|---|---|
| `reaches_target`, `reaches_first_target` | a target segment is among the root's descendants; the earliest target segment of the trajectory is |
| `target_segment`, `target_start_idx`, `target_start_size` | the earliest target segment the root reaches, its first frame and its size there |
| `target_threshold_idx`, `threshold_segment` | the first frame in which any target segment the root reaches holds the target size, and that segment (a target segment that starts later can reach the size first) |
| `frames_to_target_start`, `frames_to_threshold` | frames from the root's birth to those two moments (the first equals `frames_to_target` of the directed-fate table) |
| `merged_with_outside_large`, `largest_outside_merged`, `first_large_merge_idx` | some segment of the root's forward history (side branches included), starting no later than the target segment, merged with a cluster of at least `--large-size` chains (default: the target size) that does not descend from the root; its size and the frame of the merger |
| `merged_on_route_to_target` | the same, counted only on the segments that lead from the root to `target_segment` and that the tracker started with a `merge` or `split_merge` event (a `rearrangement` is not counted); this is the count the command prints |

In the designed system both trimers reach the target segment two frames after
their birth and the target size four frames after it, and neither joined a
large outside cluster (the largest outside partner had 3 chains). The table
describes merger events in the graph; it is not a causal label, and a
many-to-many event has no unique founder.

Python: `root_target_routes(result, large_size=None)`.

### 18.3 Are these the same roots? `coana compare-roots`

A fate is convincing when it survives a change of analysis settings. This
command matches the roots of two analyses of **one system** (another cutoff
cache, a stride, another target rule) and counts the on-pathway roots that are
the same, new, lost or reclassified:

```bash
coana compare-roots cache.npz --other cache_cut7.5.npz          # another cutoff
coana compare-roots cache.npz --stride 5                         # every 5th frame
coana compare-roots cache.npz --other-min-size 12                # another target
```

Two roots match when they have the same chains at birth and their birth
frames (original frame numbers) differ by at most `--tol` (default: the larger
of 5 and the largest gap between the analysed frames of either analysis, in
frame numbers). A birth is seen
only at the next sampled frame, so a smaller tolerance misses matches. `-o` writes the roots of the second analysis with
`ref_root_id` and `ref_fate`.

Printed counts: `roots` and `on` of the second analysis;
`on_same_as_reference`; `on_new` (on-pathway with no match);
`on_matched_but_not_on_in_reference`; `reference_on` and how many of them are
absent, now off-pathway or now uncertain; `jaccard_on_roots`, the overlap of
the two sets of on-pathway roots (1 = identical sets); the chains in the
on-pathway roots and how many the reference's on-pathway roots also hold.

**Overlapping chain sets (3.10).** A different cutoff often adds or drops one
chain at the moment of birth, and identical matching then reports a lost root
and a new one for what is the same cluster. `--min-jaccard J` matches roots
whose chain sets at birth have a Jaccard index |A∩B| / |A∪B| of at least J.
Pairs are assigned one to one, the largest overlap first and, among equal
overlaps, the nearest birth, and the output gains `chain_jaccard`. Compare the
designed system with a variant in which one trimer is born with a fourth chain:

```
$ coana compare-roots designed.npz --other designed_extra.npz
matching: identical chain set at birth, birth frames within 5
  roots                  3
  on                     2
  on_same_as_reference   1
  on_new                 1
  ...
  reference_on_absent    1
  ...
  jaccard_on_roots       0.3333333333333333

$ coana compare-roots designed.npz --other designed_extra.npz --min-jaccard 0.7
matching: chain sets at birth with Jaccard index >= 0.7, one to one, birth frames within 5
  roots                  3
  on                     2
  on_same_as_reference   2
  on_new                 0
  ...
  reference_on_absent    0
  ...
  jaccard_on_roots       1.0
```

The trimer {0,1,2} and the tetramer {0,1,2,6} share 3 of 4 chains (0.75), so a
threshold of 0.7 pairs them and 0.8 does not. State the threshold you used;
the default, 1, is the identical matching of 3.9 and gives the same output.

Python: `match_roots(reference, other, tol=5, min_jaccard=1.0)`,
`compare_root_fates(reference, other, tol=5, min_jaccard=1.0)`.

This compares two analyses of one trajectory. It is not a comparison between
runs: chain indices mean nothing across different simulations.

## 19. Lifetimes, competing ends and time to target (v3.10)

How long does an oligomer live, and how does it end? A mean over the observed
lifetimes answers neither question correctly, for two reasons this section
handles explicitly:

- **Censoring.** An oligomer still present in the last frame has a lifetime
  of *at least* what was seen. Dropping it, or counting it as ended, biases
  every lifetime downward. An oligomer present in the first frame has an
  unknown start.
- **Competing ends.** A segment ends by merging, splitting, dissolving or
  rearranging. The chance of ending by one route depends on the others: an
  oligomer that merged can no longer dissolve.

`coana survival` uses the standard estimators for this (Kaplan–Meier,
Nelson–Aalen, Aalen–Johansen, log-rank), works on any cache, and takes the
lineage options of `coana lineage`. `--dt` is the time per analysed frame and
`--time-unit` its label; without them, times are in frames. The outputs below
are from the designed system of §18 with `--dt 0.5 --time-unit ns`; every
expected value is counted by hand in `tests/test_survival.py`, and
`examples/run_survival_analysis.py` runs the whole section from Python.

```bash
coana survival cache.npz --dt 0.5 --time-unit ns \
    -o km.csv --lifetimes life.csv --rates rates.csv \
    --target tt.csv --target-roots tt_roots.csv
```

```
built   : 2 lineages, 4 segments; 0 present in the first frame (left out of lifetimes), 1 still present at the end (censored)
lifetime [all]: n 4 (merge 2, split 0, split_merge 0, death 1, rearrangement 0, censored 1); median 1 ns [1, nan], restricted mean 2 ns up to 4
target  : 3 roots; 2 reach it, 1 dissolve, 0 censored; by 2 ns: P(target) 0.667, P(dissolved) 0.333
```

### 19.1 Lifetimes and how they end

The unit is the **segment** (§8): one continuous episode of an oligomer, which
ends at every split or merge. `--lifetimes` writes one row per segment:

| Column | Meaning |
|---|---|
| `start_event`, `end_event` | how it began (`birth`, `merge`, `split`, …) and ended: `merge`, `split`, `split_merge` (a many-to-many exchange), `death` (dissolved below the cluster size), `rearrangement`, or `terminal` (still present in the last frame) |
| `duration`, `time` | frames in which it exists; its lifetime in time units |
| `observed`, `right_censored` | the end was seen; or the segment was still present at the end |
| `left_censored` | present in the first frame: the start is unknown |
| `initial_size`, `max_size`, `final_size`, `lineage_label` | for stratifying |

A segment seen in k frames that then ends has lifetime k·dt, because its end
falls in the interval after its last frame. One still present in the last
frame is censored at (k − 1)·dt: it is known to have lasted that long and
nothing more. Segments present in the first frame are left out of the
lifetime estimates unless you pass `--include-left-censored`, which treats the
first frame as their start and so underestimates their lifetimes.

`-o` writes the survival table, one row per event time:

| Columns | Meaning |
|---|---|
| `at_risk`, `events`, `censored` | segments still present just before that time, ends at it, censorings at it |
| `survival`, `se`, `ci_lower`, `ci_upper` | Kaplan–Meier probability of lasting beyond that time, Greenwood standard error, log-log confidence band (level 1 − `--alpha`, default 95 %) |
| `cumulative_hazard`, `cumulative_hazard_se` | Nelson–Aalen estimate |
| `cif_merge`, `cif_split`, `cif_split_merge`, `cif_death`, `cif_rearrangement` | Aalen–Johansen cumulative incidence: the probability of having ended *by that route* by that time |
| `events_<end>`, `cumhaz_<end>` | ends by that route and its cause-specific cumulative hazard |

At every time `survival` plus the five incidences equals 1. In the designed
system the two trimers merge after 1 ns (survival 0.5), the dimer dissolves
after 2 ns (0.25) and the hexamer is censored at 4 ns, so the incidence of
merging ends at 0.5 and that of dissolution at 0.25.

The printed summary gives the **median lifetime** with its confidence limits
(the first times the survival curve and its two bands reach 0.5; `nan` when a
band never does) and the **restricted mean**, the area under the survival
curve up to the last time, which is defined even when the median is not.

**Strata.** `--size-bins 2,5,10` splits segments by their size at formation
into 2–4, 5–9 and 10+ chains; `--by lineage_label` (or any column of the
lifetime table) splits by that column. Each group gets its own block and
summary, and a **log-rank test** compares the survival curves of the groups.
Its degrees of freedom are the number of groups that carry information minus
one (a group with nobody at risk at any event time adds none). The test
assumes independent subjects. Segments of one lineage graph are not
strictly independent, so read its p-value as a guide, not as a proof.

```python
from oligomer_analysis import segment_lifetimes, lifetime_survival

life = segment_lifetimes(result, dt=0.5)              # one row per segment
km   = lifetime_survival(result, dt=0.5)              # or size_bins=[2, 5, 10], by="lineage_label"
km.attrs["groups"]["all"]     # n, ends by route, censored, median with limits, restricted mean
km.attrs.get("logrank")       # chi2, df, p_value, observed/expected per group (two or more groups)
```

### 19.2 How fast does an n-mer change? `--rates`

```bash
coana survival cache.npz --dt 0.5 --rates rates.csv
```

For each size n, every pair of consecutive frames in which a segment has n
chains in the first frame is one interval at risk. In that interval the
segment stays, grows or shrinks (chains gained or lost inside the segment), or
ends by merge, split, dissolution or rearrangement. The table gives, per size:

| Columns | Meaning |
|---|---|
| `intervals`, `exposure` | intervals at risk at that size; the same in time units |
| `n_grow`, `n_shrink`, `n_merge`, `n_split`, `n_death`, `n_rearrangement` | events counted |
| `rate_<kind>`, `rate_<kind>_lo`, `rate_<kind>_hi` | events per unit time spent at that size, with exact Poisson limits |
| `rate_any` | any change |
| `mean_chains_gained`, `mean_chains_lost` | step size of growth and shrinkage |

In the designed system a dimer spends 4 intervals (2 ns) at size 2 and
dissolves once: 0.5 per ns, with 95 % limits 0.013–2.79. The width of that
interval is the point: a rate from one event is barely a measurement. Sizes
with no event still get an upper limit (3 chains: no growth in 4 intervals,
upper limit 1.84 per ns), which is the honest way to report "not observed".
Segments present in the first frame are included here, because a rate per unit
time needs no start time. The last frame of a segment still present at the end
has no following frame and is not at risk.

Python: `size_event_rates(result, dt=0.5, alpha=0.05)`.

### 19.3 How long until a root reaches the target? `--target`

The fraction of roots that are on-pathway (§8) says nothing about *when*, and
a root can only reach the target if it has not dissolved first.
`--target` treats the two as competing outcomes:

| Outcome | Root | Time |
|---|---|---|
| `target` | on-pathway | birth to the first frame with the target size in the earliest target segment it reaches (`--target-event threshold`, default), or to the start of that segment (`--target-event start`, the `frames_to_target` of §8) |
| `dissolved` | off-pathway | birth to the first frame after its last descendant |
| censored | uncertain: a descendant is alive at the end without a target | birth to its last observed frame |

`--target` writes the cumulative incidence of both outcomes over time
(`cif_target`, `cif_dissolved`, and `survival`, the probability of neither);
`--target-roots` writes one row per root with its outcome and time. In the
designed system the two trimers reach 10 chains 2 ns after their birth and the
dimer dissolves after 2 ns, so P(target by 2 ns) = 2/3.

Roots present in the first frame are left out by default, since their birth
was not observed; `--include-left-censored` keeps them and starts their clock
at the first frame. The two choices can differ noticeably when the aggregate
grows from clusters that already exist at the start, so say which one you
used.

Treating dissolution as censoring, that is, quoting 1 − Kaplan–Meier of the
target alone, would overstate the chance of reaching the target. CoAna does
not offer it.

```python
from oligomer_analysis import time_to_target, target_incidence

roots = time_to_target(result, dt=0.5)       # options: event="start", include_first_frame=True
inc   = target_incidence(result, dt=0.5)     # same options
inc.attrs                                    # roots, target, dissolved, censored
```

### 19.4 The estimators on their own

The four estimators take plain arrays, for durations that do not come from a
lineage graph (residence times of a guest, for example):

```python
from oligomer_analysis import kaplan_meier, aalen_johansen, logrank_test, survival_summary

km = kaplan_meier([1, 2, 2, 3, 4], observed=[1, 1, 0, 1, 0])
list(km["survival"])           # [1.0, 0.8, 0.6, 0.3, 0.3]
survival_summary(km)           # median 3, restricted mean 2.7 up to 4

aj = aalen_johansen([1, 2, 3, 4], ["merge", "split", "merge", None])   # None = censored
lr = logrank_test(time, observed, group)                                # chi2, df, p_value
```

`entry=` gives delayed-entry times (a subject is at risk only after it enters
observation). `survival_summary(km, tau=…)` sets the horizon of the restricted
mean.

### 19.5 Reading the results

- Lifetimes are in **analysed frames × `--dt`**. Pass the time between the
  frames in the cache, which is the saving interval times any stride used at
  Stage A. Nothing shorter than one frame interval can be resolved: an
  oligomer that forms and dissolves between two frames is never seen.
- The numbers depend on the cluster rule (`--inter-thresh`,
  `--cluster-min-size`) and on the cutoff of the cache. With the default
  cluster size of 2, most segments are short-lived dimers; stratify by size or
  set `--lineage-min-duration` before quoting one median for "the oligomers".
- One trajectory is one realisation. The confidence bands describe the
  segments of that run; they do not replace replicate simulations.

---

## 20. Appendix: API index

Everything importable from `oligomer_analysis` (`from oligomer_analysis import *`):

| Area | Names |
|---|---|
| Stage A | `PrecomputeConfig`, `precompute_cache_pure`, `precompute_cache` (MDAnalysis extra), `build_model_index`, `pdb_chain_id_summary` |
| Cache | `load_cache`, `validate_cache`, `save_contact_cache`, `subset_cache_by_frames`, `subset_cache_by_indices` |
| Whole system | `build_system_summary_dataframe`, `collect_cluster_sizes`, `filter_clusters_by_size`, `build_cluster_transition_matrix`, `clusters_from_cmap` (graph_tools) |
| Classic tracker | `analyze_from_cache`, `monitor_oligomer_label`, `plot_oligomer_panel`, `plot_panel9_style_snapshot`, `plot_small_world_range`, `pathway_timeline_dataframe`, `plot_pathway_presence_heatmap_safe`, `draw_transition_graph_from_prob` |
| Lineages | `build_lineages_from_cache`, `TargetStateConfig`, `lineage_summary_dataframe`, `representative_pathways_for_lineages`, `plot_whole_system_background`, `plot_lineage_graph`, `plot_lineage_fate`, `plot_on_off_pathway_dashboards` |
| Publication | `build_feature_table`, `compute_segment_features`, `compute_lineage_features`, `find_target_segments`, `target_state_table`, `compute_segment_commitment_scores`, `compute_lineage_commitment_scores`, `figure_commitment_predictors`, `figure_llps_coupling`, `figure_contact_hotspots`, `figure_system_overview`, `figure_lineage_overview`, `dense_phase_fraction_timeseries`, `radial_density_profile`, `lineage_dense_phase_table`, `rank_contact_hotspots`, `contact_frequency_by_fate`, `contact_enrichment_on_vs_off` |
| Exports | `oligomer_sizes_by_frame_dataframe`, `oligomer_summary_by_frame_dataframe`, `save_oligomer_frame_excel`, `save_all_monitoring_csvs` |
| Interactive | `build_temporal_network_dataframe`, `plot_lineage_temporal_network`, `make_lineage_temporal_animation`, `export_lineage_temporal_html`, `lineage_network_filter_panel` |
| Display | `PlotCalibration`, `format_oligomer_label`, `display_oligomer_label`, `legend_enabled` |
| Report | `generate_html_report` |
| Debug | `debug_show_big_clusters`, `debug_cmap_pairs`, `debug_row_sums`, `debug_edge_changes`, `debug_edge_changes_focus`, `debug_pathway`, `debug_cluster_overlap`, `debug_frame_transition`, `debug_lineage_summary`, `debug_lineage_events` |
| Species (v3.4) | `parse_species_spec`, `monomer_atom_counts_from_spec`, `SpeciesMap`, `partition_coefficients`, `partition_summary`, `free_monomer_concentration` |
| Chemistry (v3.4) | `CONTACT_CLASSES`, `classify_residues`, `contact_class_census`, `describe_contact_classes`, `contact_class_summary`, `contact_class_dataframe`, `salt_bridge_timeseries`, `hydrophobic_fraction_timeseries` |
| Residue hotspots (v3.4) | `residue_hotspot_matrix`, `residue_hotspot_profile`, `top_residue_pairs`, `region_contact_table`, `hotspot_block_dataframe` |
| Convergence (v3.4) | `assess_convergence`, `convergence_dataframe`, `integrated_autocorrelation_time` |
| Lineages (v3.4) | `attach_species_compositions`, `lineage_warnings`, `filter_lineages`, `target_size_sweep`, `sweep_verdict` |
| Mechanism (v3.4) | `residence_events`, `residence_dataframe`, `mechanism_summary`, `exchange_statistics` |
| Comparison (v3.4) | `summarize_cache`, `compare_caches`, `group_summary` |
| Networks (v3.4) | `state_labels_by_frame`, `transition_counts`, `transition_matrix`, `transition_dataframe`, `write_lineage_gexf`, `write_transition_gexf` |
| Directed fates (v3.5) | `directed_fates`, `directed_fate_summary` |
| Dense phase (v3.6) | `calibrate_dense_phase`, `DensePhaseCalibration`; `gather_cluster_images` (from `oligomer_analysis.metrics`) |
| Citations (v3.7) | `citation_text`, `citation_bibtex`, `software_reference` (from `coana.citations`) |
| Oligomer chemistry (v3.8) | `oligomer_class_matrix`, `segment_chemistry_timeseries`, `oligomer_chemistry_tables` |
| Oligomer record and roots (v3.9) | `segment_timeseries`, `segment_as_pathway`, `root_target_routes`, `match_roots`, `compare_root_fates` |
| Survival (v3.10) | `segment_lifetimes`, `lifetime_survival`, `size_event_rates`, `time_to_target`, `target_incidence`, `kaplan_meier`, `aalen_johansen`, `logrank_test`, `survival_summary`, `END_CAUSES` |
| Models | `ContactCache`, `FrameContacts`, `Pathway`, `OligomerSegment`, `LineageEvent`, `Lineage`, `LineageTrackingResult` |

CLI: `coana precompute | index | info | report | timeline | benchmark | species | validate | partition | chemistry | hotspots | converged | lineage | features | compare-roots | survival | mechanism | compare | export | version | citations`
(also `python -m oligomer_analysis`).

---

*Guide for coana 3.10.1 / CoAnaPure 1.3. Sections 1–17 were written for 3.5.1
and are kept current where behaviour changed; sections 18 and 19 were added
for 3.9 and 3.10.*
