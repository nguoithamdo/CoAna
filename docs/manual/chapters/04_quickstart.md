# Quick start

Five commands take a trajectory to a finished analysis. They are shown here on the demo system this manual builds; on your own run, replace the trajectory and the layout options.

The demo system is {{value: demo_growth_chains}} coarse-grained chains of 8 residues in a cubic box, over {{value: demo_growth_frames}} frames. Chains 0–9 build one assembly by forming dimers, merging, splitting once and coming back together; chains 10–11 form a dimer that dissolves without ever joining it, and they touch end to end, so that pair is held by one or two residue contacts where the others share eight to eleven; the rest stay free. It is small enough that every command finishes in a second and the answers can be checked by hand.

```console
$ python docs/manual/scripts/make_demo_system.py data
growth: data/demo_growth.gro (40 frames)
mixture: data/demo_mixture.gro (30 frames)
```

## Contacts

The commands below write into `out/`, so make it first; CoAna writes a file where it is told to, and does not create the folder.

```console
$ mkdir out
```

{{run: precompute}}

## What is in the cache

{{run: info}}

## Lineages and fates

{{run: lineage}}

{{value: demo_roots}} roots existed; {{value: demo_roots_on}} of them ended up contributing to the oligomer that reached the target, and {{value: demo_roots_off}} — the dimer of chains 10 and 11 — did not. The {{value: demo_lineages}} lineages are the productive one and that dimer.

## Lifetimes

{{run: survival | head=24}}

## A report to look at

{{run: report | head=12}}

`growth_report.html` is one self-contained file: figures, tables and the options used, with no external files to keep beside it. `coana timeline` writes a second page where the lineage graph can be explored frame by frame.

## What to change for your own run

The three options that matter most are the ones that define the objects:

- `--cutoff`, the contact distance. For a coarse-grained model, something near the first minimum of the bead–bead radial distribution function; 6.5 Å is a common choice for Martini.
- `--inter-thresh`, how many residue contacts make two chains part of one oligomer. 1 counts any touch; a larger value ignores glancing contacts.
- `--min-size` and `--min-duration`, the target state that fates are measured against. They should describe the assembly your study is about, not the largest thing in the box.

The layout options (`--segment-mode`, `--atoms-per-monomer`, `--n-monomers`, or `--species`) tell CoAna which atoms belong to which chain. `coana validate` checks a layout against a structure file before the expensive step, and is worth running once per system.
