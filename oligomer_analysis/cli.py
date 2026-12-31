# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""``coana`` -- the command-line interface of the CoAna package.

Runs the full CoAnaPure Stage A workflow (and the HTML report) without writing
Python, which is what batch schedulers want::

    # one-time random-access index for a huge PDB trajectory
    coana index traj.pdb

    # Stage A on all CPU cores of the node, crash-safe for walltime limits
    coana precompute --traj traj.pdb --frames all --cutoff 6.5 --intra-exclude 2 \\
        --segment-mode atom_blocks --atoms-per-monomer 295 --n-monomers 50 \\
        --n-jobs -1 --parallel process --checkpoint-every 200 --resume \\
        -o cache_cut6.5.npz

    # inspect a cache, then build the self-contained HTML report
    coana info cache_cut6.5.npz
    coana report cache_cut6.5.npz -o report.html --title "Oligomer aggregation"

    # the interactive split/merge timeline, laid out on a real frame axis
    coana timeline cache_cut6.5.npz -o TIMELINE.html --frame-lo 640 --frame-hi 820

    # cross-validate CoAnaPure against MDAnalysis (needs the mdanalysis extra)
    coana benchmark --traj traj.pdb --frames 0:250

Frame specifications use Python slice semantics: ``start:stop[:step]`` with an
*exclusive* stop (``0:5001`` = frames 0..5000), a comma list (``0,10,20``), a
single frame number, or ``all``.
"""

from __future__ import annotations

from ._display import printable

import argparse
import json
import math
import os
import sys
from typing import List, Optional

__all__ = ["main"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _parse_frames_spec(spec: str) -> Optional[List[int]]:
    """``all`` -> None; else Python-slice / comma-list / single frame."""
    spec = spec.strip().lower()
    if spec in ("all", ""):
        return None
    if ":" in spec:
        parts = spec.split(":")
        start = int(parts[0]) if parts[0] else 0
        stop = int(parts[1])
        step = int(parts[2]) if len(parts) > 2 and parts[2] else 1
        frames = list(range(start, stop, step))
        if not frames:
            raise SystemExit(f"error: frame spec {spec!r} selects no frames")
        return frames
    if "," in spec:
        return [int(x) for x in spec.split(",") if x.strip()]
    return [int(spec)]


def _count_frames(traj: str, topology: Optional[str], verbose: bool) -> int:
    """Number of frames in a trajectory, as cheaply as the format allows."""
    ext = os.path.splitext(traj)[1].lower()
    if ext in (".pdb", ".ent"):
        from .coanapure.pdb_io import PDBModelIndex, default_index_path

        sidecar = default_index_path(traj)
        if os.path.exists(sidecar):
            try:
                return PDBModelIndex.load(sidecar, traj).n_models
            except ValueError:
                pass
        if verbose:
            print(f"counting frames (building index sidecar {printable(sidecar)}) ...", flush=True)
        idx = PDBModelIndex.build(traj)
        idx.save(sidecar)
        return idx.n_models
    if ext == ".gro":
        with open(traj, "r", errors="replace") as fh:
            fh.readline()
            n_atoms = int(fh.readline().split()[0])
            n_lines = 2 + sum(1 for _ in fh)
        per_frame = n_atoms + 3
        if n_lines % per_frame:
            raise SystemExit(
                f"error: cannot count frames of {printable(traj)} (irregular .gro); "
                "pass --frames explicitly"
            )
        return n_lines // per_frame
    if ext == ".trr":
        from .coanapure.trr_io import TRRFrameStream

        stream = TRRFrameStream(traj, wanted=set())
        for _ in stream:
            pass
        return stream.n_frames_seen
    if ext == ".xtc":
        from .coanapure.xtc_io import count_xtc_frames

        return count_xtc_frames(traj)
    raise SystemExit(f"error: cannot count frames for format {ext!r}; pass --frames")


def _parse_box(spec: Optional[str]):
    if not spec:
        return None
    vals = [float(x) for x in spec.replace(",", " ").split()]
    if len(vals) == 3:
        vals += [90.0, 90.0, 90.0]
    if len(vals) != 6:
        raise SystemExit("error: --fallback-box needs 'a,b,c' or 'a,b,c,alpha,beta,gamma'")
    return tuple(vals)


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #

def _cmd_precompute(args: argparse.Namespace) -> int:
    from .coanapure import precompute_cache_pure
    from .models import PrecomputeConfig

    verbose = not args.quiet
    frames = _parse_frames_spec(args.frames)
    if frames is None:
        n = _count_frames(args.traj, args.topology, verbose)
        frames = list(range(n))
        if verbose:
            print(f"trajectory has {n} frames", flush=True)

    counts = None
    if args.monomer_atom_counts:
        counts = [int(x) for x in args.monomer_atom_counts.replace(",", " ").split()]

    cfg = PrecomputeConfig(
        topology_file=args.topology,
        traj_file=args.traj,
        frames=frames,
        cutoff_contact=args.cutoff,
        intra_exclude=args.intra_exclude,
        n_jobs=args.n_jobs,
        fallback_box=_parse_box(args.fallback_box),
        segment_mode=args.segment_mode,
        atoms_per_monomer=args.atoms_per_monomer,
        residues_per_monomer=args.residues_per_monomer,
        n_monomers=args.n_monomers,
        monomer_atom_counts=counts,
        selection=args.selection,
        species_spec=args.species,
        contact_classes=args.contact_classes,
        hotspot_blocks=(args.hotspot_blocks or None),
        contact_mode=args.contact_mode,
    )
    if not args.allow_no_box and not _first_frame_has_box(cfg, args):
        from .coanapure.precompute_pure import NO_BOX_MSG
        print(f"error: {NO_BOX_MSG}\n"
              "Pass --allow-no-box only for a system that "
              "really has no periodic boundaries.", file=sys.stderr)
        return 2
    precompute_cache_pure(
        cfg,
        out_npz=args.out,
        verbose=verbose,
        broadcast_box=args.broadcast_box,
        index_file=args.index_file,
        parallel=args.parallel,
        checkpoint_every=(args.checkpoint_every or None),
        resume=args.resume,
    )
    return 0


def _first_frame_has_box(cfg, args) -> bool:
    """Run Stage A on the first requested frame only and look at its box."""
    import dataclasses
    import tempfile
    import warnings

    import numpy as np

    from .coanapure import precompute_cache_pure
    from .coanapure.precompute_pure import NoBoxWarning

    # The probe only needs the box. Optional extras are switched off: with
    # hotspot blocks on, a one-frame probe raised "hotspot_blocks=N exceeds the 1
    # requested frames" and the whole command failed on a boxed trajectory.
    probe = dataclasses.replace(
        cfg, frames=list(cfg.frames)[:1], n_jobs=1, contact_classes=False, hotspot_blocks=None
    )
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "probe.npz")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NoBoxWarning)
            warnings.simplefilter("ignore", UserWarning)
            precompute_cache_pure(probe, out_npz=out, verbose=False,
                                  broadcast_box=args.broadcast_box,
                                  index_file=args.index_file)
        with np.load(out, allow_pickle=False) as z:
            return bool(np.any(z["boxes"][:, :3] > 0))


def _cmd_index(args: argparse.Namespace) -> int:
    from .coanapure.pdb_io import build_model_index, default_index_path

    out = args.out or default_index_path(args.traj)
    idx = build_model_index(args.traj, out)
    print(f"indexed {idx.n_models} models x {idx.n_atoms} atoms -> {printable(out)}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    import numpy as np

    from .cache_io import load_cache

    cache = load_cache(args.cache)
    meta = cache.meta
    print(f"cache: {printable(args.cache)}")
    print(f"  frames : {len(cache.frames)} (frame {int(cache.frames.min())}..{int(cache.frames.max())})")
    print(f"  nseg   : {meta.get('nseg')} monomers, segment_mode={meta.get('segment_mode')}")
    print(f"  cmaps  : {cache.cmaps.shape} int32")
    print(f"  engine : {meta.get('engine')}  format={meta.get('traj_format')}  parallel={meta.get('parallel', '-')}")
    # The report's rule, so the two cannot disagree: asking whether any number
    # in the array was positive called a run with degenerate or missing boxes
    # periodic throughout.
    from .report import periodic_frames, periodic_state

    state = periodic_state(meta, getattr(cache, "boxes", None))
    counted = periodic_frames(getattr(cache, "boxes", None))
    pbc = {
        "all": "yes (box stored per frame)",
        "some": (f"in {counted[0]} of {counted[1]} frames" if counted else "in some frames"),
        "fallback": f"yes, from the fallback box {tuple(meta.get('fallback_box') or ())}",
        "none": "no usable box stored",
        # Not "no box": the array is absent, so the cache says nothing either
        # way, which is what the report's Methods sentence now states too.
        "unknown": "not recorded in this cache (no boxes stored)",
    }[state]
    print(f"  pbc    : {pbc}")
    if meta.get("selection"):
        print(f"  select : {meta['selection']} ({meta.get('selection_n_atoms')} atoms)")
    if meta.get("species"):
        desc = ", ".join(
            f"{d['name']}:{d['beads']}x{d['count']}" for d in meta["species"]
        )
        print(f"  species: {printable(desc)}")
    extras = []
    if cache.class_cmaps is not None:
        extras.append(f"contact classes {cache.class_cmaps.shape[1]}x{cache.class_cmaps.shape[2]}")
    if cache.pair_class_rows is not None:
        extras.append(f"per-chain-pair classes ({len(cache.pair_class_rows)} rows)")
    if cache.hotspot_maps is not None:
        extras.append(f"residue hotspots in {cache.hotspot_maps.shape[0]} block(s)")
    print(f"  extras : {', '.join(extras) if extras else 'none'}")
    print(f"  cutoff : {meta.get('cutoff_contact')} A, intra_exclude={meta.get('intra_exclude')}")
    print(f"  bound  : final {int(cache.n_bound[-1])}/{int(cache.n_bound[-1] + cache.n_free[-1])} monomers "
          f"have at least one contact (Stage A's rule; a Stage B threshold gives fewer)")
    if args.json:
        print(json.dumps(meta, indent=2, default=str))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .models import TargetStateConfig
    from .report import generate_html_report

    from .plotting_common import PlotCalibration

    dt = getattr(args, "time_per_frame", None)
    if dt is not None and (not math.isfinite(dt) or dt <= 0):
        print("error: --time-per-frame must be positive and finite", file=sys.stderr)
        return 2
    calibration = PlotCalibration(
        max_oligomer_size=args.max_size or None,
        matrix_max_size=args.max_size or None,
        node_size_transform="sqrt",
        time_per_frame=dt,
        time_unit=getattr(args, "time_unit", "ns"),
    )
    generate_html_report(
        args.cache,
        args.out,
        title=args.title,
        subtitle=args.subtitle,
        author=args.author,
        inter_thresh=args.inter_thresh,
        include_lineage=not args.no_lineage,
        target_config=TargetStateConfig(
            min_size=args.min_size,
            min_duration=args.min_duration,
            min_contribution=args.min_contribution,
        ),
        calibration=calibration,
        max_table_rows=args.max_table_rows,
        verbose=not args.quiet,
    )
    return 0


def _cmd_timeline(args: argparse.Namespace) -> int:
    from .models import TargetStateConfig
    from .timeline import generate_lineage_timeline

    out = args.out
    if out is None:
        base = os.path.splitext(os.path.basename(args.cache))[0]
        out = f"{base}_timeline.html"

    generate_lineage_timeline(
        args.cache,
        out,
        frame_lo=args.frame_lo,
        frame_hi=args.frame_hi,
        target_config=TargetStateConfig(
            min_size=args.min_size,
            min_duration=args.min_duration,
            min_contribution=args.min_contribution,
        ),
        inter_thresh=args.inter_thresh,
        cluster_min_size=args.cluster_min_size,
        overlap_min=args.overlap_min,
        parent_frac_min=args.parent_frac_min,
        child_frac_min=args.child_frac_min,
        union_cover_min=args.union_cover_min,
        payload_json=args.payload_json,
        check_js=args.check_js,
        verbose=not args.quiet,
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .coanapure import benchmark

    old_argv = sys.argv
    try:
        sys.argv = ["coana benchmark"] + args.rest
        benchmark.main()
    finally:
        sys.argv = old_argv
    return 0


def _cmd_version(args: argparse.Namespace) -> int:
    from . import __version__ as pkg_version
    from .coanapure import __version__ as engine_version

    print(f"coana {pkg_version} (CoAnaPure engine {engine_version})")
    return 0


def _cmd_citations(args: argparse.Namespace) -> int:
    from .citations import citation_bibtex, citation_text

    print(citation_bibtex() if args.bibtex else citation_text(), end="" if args.bibtex else "\n")
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #



def _cmd_species(args) -> int:
    """Species-resolved statistics for a mixed-component cache."""
    from .cache_io import load_cache
    from .species import SpeciesMap, composition_timeseries, species_contact_matrix

    cache = load_cache(args.cache)
    smap = SpeciesMap.from_cache(cache, spec=args.species)
    print(f"cache   : {printable(args.cache)}")
    print(f"species : {printable(smap.describe())}  ({smap.n_species} species, {smap.nseg} segments)")

    size_species = args.size_species.split(",") if args.size_species else None
    df = composition_timeseries(
        cache, smap, inter_thresh=args.inter_thresh,
        min_size=args.min_size, size_species=size_species,
    )
    matrix = species_contact_matrix(cache, smap)
    last = matrix[-1]
    print("\nfinal-frame contacts (unique pairs):")
    for a in range(smap.n_species):
        for b in range(a, smap.n_species):
            print(f"  {printable(smap.names[a]):>8s} - {printable(smap.names[b]):<8s} {last[a, b]:10.0f}")
    print("\nfinal-frame bound fraction:")
    for k, name in enumerate(smap.names):
        nb = int(df.iloc[-1][f"n_bound_{name}"])
        nf = int(df.iloc[-1][f"n_free_{name}"])
        print(f"  {printable(name):>8s} {nb:4d}/{nb + nf:<4d} ({100.0 * nb / max(nb + nf, 1):5.1f}%)")

    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nwrote {printable(args.out)}  ({len(df)} frames, {len(df.columns)} columns)")
    return 0


def _cmd_validate(args) -> int:
    """Check that a monomer block layout matches a structure file."""
    from .species import validate_segmentation

    counts: list[int] = []
    for part in args.monomer_atom_counts.replace(" ", ",").split(","):
        if part:
            counts.append(int(part))
    report = validate_segmentation(counts, args.topology)
    print(report)
    return 0 if report.ok else 1

def _species_map(cache, spec):
    from .species import SpeciesMap

    return SpeciesMap.from_cache(cache, spec=spec)


def _target_config(args):
    from .models import TargetStateConfig

    return TargetStateConfig(
        min_size=args.min_size,
        min_duration=args.min_duration,
        min_contribution=args.min_contribution,
    )


def _write_csv(df, path, what):
    if path:
        df.to_csv(path, index=False)
        print(f"\nwrote {printable(path)}  ({len(df)} rows)")
    return df


def _cmd_partition(args) -> int:
    """Enrichment of each species inside the largest assembly."""
    import numpy as np

    from .cache_io import load_cache
    from .species import free_monomer_concentration, partition_summary

    cache = load_cache(args.cache)
    smap = _species_map(cache, args.species)
    print(f"cache   : {printable(args.cache)}")
    print(f"species : {printable(smap.describe())}")

    summary = partition_summary(
        cache, smap, inter_thresh=args.inter_thresh, min_size=args.min_size,
        last_fraction=args.last_fraction,
    )
    print("\npartition coefficient (>1 = enriched in the assembly):")
    print(summary.to_string(index=False))
    # K_sem is autocorrelation-corrected; K_sem_naive is what sd/sqrt(n) would
    # have claimed. A large ratio means the tail holds few independent samples,
    # which is a statement about the run rather than about the species.
    with np.errstate(invalid="ignore", divide="ignore"):
        inflation = (summary["K_sem"] / summary["K_sem_naive"]).max()
    if np.isfinite(inflation) and inflation > 2.0:
        n_eff = float(summary["K_n_eff"].min())
        tau = float(summary["K_tau"].max())
        print(
            f"\nnote: K_sem is corrected for autocorrelation and is {inflation:.1f}x "
            f"the naive sd/sqrt(n) (K_sem_naive). The tail's integrated "
            f"autocorrelation time is {tau:.1f} frames, so it holds only about "
            f"{n_eff:.0f} independent samples. Quote K_sem, not K_sem_naive, and "
            "treat a tail this correlated as a reason to run longer rather than "
            "a tighter measurement."
        )
    if bool(summary["degenerate"].any()):
        print(
            "\nnote: only one species is present, so K compares this species "
            "with itself and is identically 1 whatever the chains do. That is an "
            "identity, not a measurement -- do not read it as 'no enrichment'. "
            "A partition coefficient needs at least two species."
        )
    else:
        agreement = float(summary["rank_agreement"].iloc[0])
        gap = (summary["K_mean"] - summary["K_host_ranked"]).abs().max()
        if np.isfinite(agreement) and (agreement < 0.99 or gap > 0.05):
            print(
                f"\nnote: 'largest assembly' was decided by total chain count, and "
                f"in {100.0 * (1.0 - agreement):.0f}% of frames that is not the "
                "assembly with the most chains of the majority species -- a "
                "minority chain can make a cluster the largest and is then "
                "measured inside it. Ranking by the majority species instead "
                "gives the K_host_ranked column "
                f"(largest change {gap:.3f}). Quote the enrichment only if the "
                "two agree; otherwise it is a property of the definition."
            )

    free = free_monomer_concentration(
        cache, smap, inter_thresh=args.inter_thresh, last_fraction=args.last_fraction,
    )
    print("\nfree chains in the surrounding solution:")
    print(free.to_string(index=False))
    if not free["dilute_phase"].any():
        print(
            "\nnote: essentially every chain is condensed, so there is no dilute "
            "phase to measure. A saturation concentration from these numbers "
            "would be noise, not a c_sat."
        )
    _write_csv(summary, args.out, "partition summary")
    return 0


def _cmd_chemistry(args) -> int:
    """Interaction-type decomposition of inter-chain contacts."""
    from .cache_io import load_cache
    from .chemistry import (
        contact_class_dataframe,
        describe_contact_classes,
        contact_class_summary,
        hydrophobic_fraction_timeseries,
        salt_bridge_timeseries,
    )

    cache = load_cache(args.cache)
    summary = contact_class_summary(cache, last_fraction=args.last_fraction)
    print(f"cache : {printable(args.cache)}")
    print(f"classes: {', '.join(cache.class_names)}")
    if cache.meta.get("contact_class_census"):
        print(f"residues: {describe_contact_classes(cache.meta['contact_class_census'])}")
    print("\ninter-chain contacts by interaction type:")
    print(summary.head(args.top).to_string(index=False))

    salt = salt_bridge_timeseries(cache)
    hydro = hydrophobic_fraction_timeseries(cache)
    n = len(salt)
    lo = max(0, n - max(1, int(round(n * args.last_fraction))))
    import numpy as np

    print(
        f"\nsalt bridges (late mean)      : {float(np.mean(salt[lo:])):.1f}"
    )
    print(
        f"hydrophobic share (late mean) : "
        f"{100.0 * float(np.nanmean(hydro[lo:])):.1f}%"
    )
    _write_csv(
        contact_class_dataframe(cache) if args.long else summary, args.out, "chemistry"
    )
    if args.per_oligomer or args.per_lineage:
        from .chemistry import oligomer_chemistry_tables
        from .lineage import build_lineages_from_cache

        result = build_lineages_from_cache(
            cache,
            inter_thresh=args.inter_thresh,
            cluster_min_size=args.cluster_min_size,
            target_config=_target_config(args),
        )
        segs, lins = oligomer_chemistry_tables(cache, result)
        print(f"\nper-oligomer chemistry: {len(segs)} segments, {len(lins)} lineages")
        _write_csv(segs, args.per_oligomer, "per-oligomer chemistry")
        _write_csv(lins, args.per_lineage, "per-lineage chemistry")
    return 0


def _cmd_hotspots(args) -> int:
    """Residue-resolved cross-species contact maps."""
    from .cache_io import load_cache
    from .hotspots import (
        hotspot_block_dataframe,
        region_contact_table,
        residue_hotspot_profile,
        top_residue_pairs,
    )

    cache = load_cache(args.cache)
    names = cache.species_names
    a = args.species_a or (names[0] if names else 0)
    b = args.species_b or (names[1] if len(names) > 1 else a)
    print(f"cache : {printable(args.cache)}")
    print(f"pair  : {printable(a)} - {printable(b)}")

    regions = None
    if args.regions:
        regions = {}
        for part in args.regions.split(","):
            name, _, span = part.partition(":")
            lo, _, hi = span.partition("-")
            regions[name.strip()] = (int(lo), int(hi))

    if regions:
        table = region_contact_table(cache, a, b, regions)
        print("\ncontacts by region of " + printable(a) + " (enrichment > 1 = more than "
              "its share of the sequence):")
        print(table.to_string(index=False))
        blocks = hotspot_block_dataframe(cache, a, b, regions)
        print("\nper time block:")
        print(blocks.to_string(index=False))
        out_df = table
    else:
        pairs = top_residue_pairs(cache, a, b, top_n=args.top)
        print("\ntop residue pairs:")
        print(pairs.to_string(index=False))
        out_df = residue_hotspot_profile(cache, a, b)

    _write_csv(out_df, args.out, "hotspots")
    return 0


def _cmd_converged(args) -> int:
    """Has the run reached a steady state?"""
    from .cache_io import load_cache
    from .convergence import assess_convergence, convergence_dataframe

    cache = load_cache(args.cache)
    print(f"cache : {printable(args.cache)}  ({len(cache.frames)} frames)")
    if args.all:
        df = convergence_dataframe(
            cache, inter_thresh=args.inter_thresh, min_size=args.min_size
        )
        print(
            df[["observable", "mean", "sem_corrected", "autocorr_time",
                "geweke_z", "relative_drift", "converged"]].to_string(index=False)
        )
        _write_csv(df, args.out, "convergence")
        return 0 if bool(df["converged"].all()) else 1

    report = assess_convergence(
        cache, args.observable, inter_thresh=args.inter_thresh, min_size=args.min_size
    )
    print()
    print(report)
    if args.out:
        import pandas as pd

        _write_csv(pd.DataFrame([report.to_dict()]), args.out, "convergence")
    return 0 if report.converged else 1


def _cmd_lineage(args) -> int:
    """Lineage fate table, species-aware and persistence-filtered."""
    from .cache_io import load_cache
    from .lineage import (
        build_lineages_from_cache,
        directed_fate_summary,
        directed_fates,
        filter_lineages,
        lineage_summary_dataframe,
        sweep_verdict,
        target_size_sweep,
    )

    cache = load_cache(args.cache)
    smap = None
    if args.species or cache.meta.get("species"):
        smap = _species_map(cache, args.species)
        print(f"species : {printable(smap.describe())}")

    result = build_lineages_from_cache(
        cache,
        inter_thresh=args.inter_thresh,
        cluster_min_size=args.cluster_min_size,
        target_config=_target_config(args),
        species_map=smap,
    )
    print(f"cache   : {printable(args.cache)}")
    print(f"built   : {len(result.lineages)} lineages, {len(result.segments)} segments, "
          f"{len(result.events)} events")
    for msg in result.warnings:
        print(f"  warning: {msg}")

    directed = directed_fates(result)
    if not directed.empty:
        print("\ndirected fates of roots (clusters of the first frame and later births; "
              "forward descendants only):")
        print(directed_fate_summary(directed, min_span=args.lineage_min_duration).to_string(index=False))
    if args.directed_out:
        _write_csv(directed, args.directed_out, "directed fates")
    if args.routes_out:
        from .lineage import root_target_routes
        _write_csv(root_target_routes(result), args.routes_out, "root routes")

    if args.lineage_min_duration > 1:
        result = filter_lineages(result, min_duration=args.lineage_min_duration)
        print(f"filtered: {len(result.lineages)} lineages with duration >= "
              f"{args.lineage_min_duration}")

    df = lineage_summary_dataframe(result)
    if df.empty:
        print("no lineages survived the filter.")
        return 0

    counts = df["class_label"].value_counts()
    print("\nfate:")
    for label in ("on-pathway", "uncertain", "off-pathway"):
        n = int(counts.get(label, 0))
        print(f"  {label:<12s} {n:5d}  ({100.0 * n / len(df):5.1f}%)")

    if "is_hetero" in df.columns:
        # The join a separate species table cannot make: are the productive
        # lineages the mixed ones?
        hetero = df[df["is_hetero"]]
        pure = df[~df["is_hetero"]]
        print("\ncomposition vs fate:")
        for name, sub in (("mixed", hetero), ("single-species", pure)):
            if len(sub):
                on = int((sub["class_label"] == "on-pathway").sum())
                print(f"  {name:<15s} {len(sub):5d} lineages, "
                      f"{100.0 * on / len(sub):5.1f}% on-pathway")

    if args.sweep:
        sizes = [int(x) for x in args.sweep.replace(",", " ").split()]
        sweep = target_size_sweep(
            cache, sizes, inter_thresh=args.inter_thresh,
            cluster_min_size=args.cluster_min_size,
            min_duration=args.lineage_min_duration,
            target_config=_target_config(args), species_map=smap,
        )
        print("\ntarget-size robustness:")
        print(sweep.to_string(index=False))
        print(f"\n{sweep_verdict(sweep)}")

    _write_csv(df, args.out, "lineage summary")
    return 0


def _apply_lineage_floor(result, args):
    """Keep only lineages lasting --lineage-min-duration frames (no-op at 1)."""
    n = getattr(args, "lineage_min_duration", 1) or 1
    if n <= 1:
        return result
    from .lineage import filter_lineages
    out = filter_lineages(result, min_duration=n)
    print(f"filter  : {len(out.lineages)} of {len(result.lineages)} lineages last >= {n} frame(s)")
    return out


def _cmd_features(args) -> int:
    """Per-oligomer record: features, contact network, frame-by-frame series."""
    import numpy as np

    from .cache_io import load_cache
    from .lineage import build_lineages_from_cache, root_target_routes
    from .predictors import compute_lineage_features, compute_segment_features, segment_timeseries

    cache = load_cache(args.cache)
    smap = None
    if args.species or cache.meta.get("species"):
        smap = _species_map(cache, args.species)
    full = build_lineages_from_cache(
        cache, inter_thresh=args.inter_thresh, cluster_min_size=args.cluster_min_size,
        target_config=_target_config(args), species_map=smap,
    )
    result = _apply_lineage_floor(full, args)
    print(f"built   : {len(result.lineages)} lineages, {len(result.segments)} segments")
    sw_min = args.smallworld_min_size if args.smallworld_min_size > 0 else 10 ** 9
    # features are computed on the unfiltered result, so each segment keeps the random
    # seeds of its null graphs whatever the lineage floor removes, then filtered
    kept_ids = {s.segment_id for s in result.segments}
    seg = compute_segment_features(
        cache, full, inter_thresh=args.inter_thresh,
        n_rand_smallworld=args.n_rand, smallworld_min_size=sw_min, seed=args.seed,
    )
    seg = seg[seg["segment_id"].isin(kept_ids)].reset_index(drop=True)
    if args.min_seg_duration > 1 and not seg.empty:
        seg = seg[seg["duration"] >= args.min_seg_duration].reset_index(drop=True)
    if not seg.empty:
        scored = (seg["n_smallworld_snapshots"] > 0) & np.isfinite(seg["mean_smallworld_S"].astype(float))
        print(f"segments: {len(seg)}; left-censored {int(seg['left_censored'].sum())}, "
              f"right-censored {int(seg['right_censored'].sum())}")
        if args.smallworld_min_size > 0:
            s = seg.loc[scored, "mean_smallworld_S"]
            if len(s):
                print(f"small-world S (segments with >= {args.smallworld_min_size} chains): "
                      f"{len(s)} scored, median {s.median():.2f}, range {s.min():.2f}-{s.max():.2f}")
            else:
                print(f"small-world S: no finite score among segments with >= "
                      f"{args.smallworld_min_size} chains")
    _write_csv(seg, args.out, "segment features")
    if args.per_lineage:
        _write_csv(compute_lineage_features(seg), args.per_lineage, "lineage features")
    if args.timeseries:
        ids = None
        if args.segments:
            ids = [x for x in args.segments.replace(",", " ").split() if x]
        kept = set(seg["segment_id"])
        ids = sorted(kept) if ids is None else [x for x in ids if x in kept]
        ts = segment_timeseries(
            cache, full, inter_thresh=args.inter_thresh, segment_ids=ids,
            smallworld_min_size=(args.smallworld_min_size if args.smallworld_min_size > 0 else None),
            n_rand_smallworld=args.n_rand, seed=args.seed,
        )
        _write_csv(ts, args.timeseries, "per-frame records")
    if args.routes:
        routes = root_target_routes(result, large_size=args.large_size)
        print(f"targets : {routes.attrs['n_targets']} target segments; first "
              f"{routes.attrs['first_target']} at frame index {routes.attrs['first_target_start_idx']}")
        if len(routes):
            on = routes[routes["reaches_target"]]
            print(f"roots   : {len(routes)}; {len(on)} reach a target, "
                  f"{int(on['reaches_first_target'].sum())} the first one, "
                  f"{int(on['merged_on_route_to_target'].fillna(False).astype(bool).sum())} "
                  "through a merger with a large cluster they did not build on the route "
                  "to the target (merge events only)")
        _write_csv(routes, args.routes, "root routes")
    return 0


def _cmd_compare_roots(args) -> int:
    """Same roots, same fates? Two analyses of one system compared root by root."""
    import numpy as np

    from .cache_io import load_cache
    from .lineage import build_lineages_from_cache, compare_root_fates, match_roots
    from .models import TargetStateConfig

    def build(path, n_t, tau):
        cache = load_cache(path)
        if args.stride > 1:
            from .cache_io import subset_cache_by_indices
            cache = subset_cache_by_indices(cache, list(range(0, len(cache.frames), args.stride)))
        frac = args.other_frac if args.other_frac is not None else 0.30
        return _apply_lineage_floor(build_lineages_from_cache(
            cache, inter_thresh=args.other_inter_thresh or args.inter_thresh,
            cluster_min_size=args.cluster_min_size,
            overlap_min=args.other_overlap_min, parent_frac_min=frac, child_frac_min=frac,
            target_config=TargetStateConfig(min_size=n_t, min_duration=tau,
                                            min_contribution=args.min_contribution),
        ), args)

    ref = load_cache(args.reference)
    ref_result = _apply_lineage_floor(build_lineages_from_cache(
        ref, inter_thresh=args.inter_thresh, cluster_min_size=args.cluster_min_size,
        target_config=_target_config(args),
    ), args)
    other_tau = args.other_min_duration if args.other_min_duration else args.min_duration
    other_nt = args.other_min_size if args.other_min_size else args.min_size
    oth_result = build(args.other or args.reference, other_nt, other_tau)
    if args.tol is not None:
        tol = args.tol
    else:
        # in frame numbers: a birth is seen at the next analysed frame of --other, so up
        # to one gap between analysed frames late (gaps may be uneven)
        other_frames = np.asarray(load_cache(args.other).frames if args.other else ref.frames)
        sampled = other_frames[::max(args.stride, 1)]
        gaps = [int(np.max(np.diff(f))) for f in (sampled, np.asarray(ref.frames)) if len(f) > 1]
        tol = max(gaps + [5])
    mj = args.min_jaccard
    summary = compare_root_fates(ref_result, oth_result, tol=tol, min_jaccard=mj)
    rule = ("identical chain set at birth" if mj >= 1.0
            else f"chain sets at birth with Jaccard index >= {mj:g}, one to one")
    print(f"matching: {rule}, birth frames within {tol}")
    for key, val in summary.items():
        print(f"  {key:<22s} {val}")
    if args.out:
        _write_csv(match_roots(ref_result, oth_result, tol=tol, min_jaccard=mj), args.out, "matched roots")
    return 0


def _cmd_survival(args) -> int:
    """Lifetimes, competing ends, per-size event rates and time to the target."""
    import numpy as np

    from .cache_io import load_cache
    from .lineage import build_lineages_from_cache
    from .survival import (END_CAUSES, lifetime_survival, segment_lifetimes, size_event_rates,
                           target_incidence, time_to_target)

    if not (np.isfinite(args.dt) and args.dt > 0) or not (1e-300 <= args.alpha < 1):
        print("error: --dt must be positive and finite, and --alpha in [1e-300, 1)", file=sys.stderr)
        return 2
    cache = load_cache(args.cache)
    smap = None
    if args.species or cache.meta.get("species"):
        smap = _species_map(cache, args.species)
    result = build_lineages_from_cache(
        cache, inter_thresh=args.inter_thresh, cluster_min_size=args.cluster_min_size,
        target_config=_target_config(args), species_map=smap,
    )
    result = _apply_lineage_floor(result, args)
    dt = args.dt
    unit = args.time_unit
    life = segment_lifetimes(result, dt=dt)
    print(f"built   : {len(result.lineages)} lineages, {len(life)} segments; "
          f"{int(life['left_censored'].sum())} present in the first frame "
          f"({'kept' if args.include_left_censored else 'left out of lifetimes'}), "
          f"{int((~life['observed']).sum())} still present at the end (censored)")
    bins = [int(x) for x in args.size_bins.replace(",", " ").split()] if args.size_bins else None
    km = lifetime_survival(life, by=args.by, size_bins=bins,
                           include_left_censored=args.include_left_censored, alpha=args.alpha)
    for g, s in km.attrs["groups"].items():
        ends = ", ".join(f"{c} {s['ends_' + c]}" for c in END_CAUSES)
        print(f"lifetime [{g}]: n {s['n']} ({ends}, censored {s['censored']}); median "
              f"{s['median']:g} {unit} [{s['median_ci_lower']:g}, {s['median_ci_upper']:g}], "
              f"restricted mean {s['restricted_mean']:.3g} {unit} up to {s['tau']:g}")
    if "logrank" in km.attrs:
        lr = km.attrs["logrank"]
        print(f"log-rank: chi2 {lr['chi2']:.2f}, df {lr['df']}, p {lr['p_value']:.3g}")
    _write_csv(km, args.out, "survival and cumulative incidence")
    _write_csv(life, args.lifetimes, "segment lifetimes")
    if args.rates:
        _write_csv(size_event_rates(result, dt=dt, alpha=args.alpha), args.rates, "per-size event rates")
    if args.target:
        inc = target_incidence(result, dt=dt, event=args.target_event,
                               include_first_frame=args.include_left_censored)
        a = inc.attrs
        last = inc.iloc[-1] if len(inc) else None
        print(f"target  : {a['roots']} roots; {a['target']} reach it, {a['dissolved']} dissolve, "
              f"{a['censored']} censored" + (
                  f"; by {last['time']:g} {unit}: P(target) {last['cif_target']:.3f}, "
                  f"P(dissolved) {last['cif_dissolved']:.3f}" if last is not None else ""))
        _write_csv(inc, args.target, "time-to-target incidence")
        if args.target_roots:
            _write_csv(time_to_target(result, dt=dt, event=args.target_event,
                                      include_first_frame=args.include_left_censored),
                       args.target_roots, "time to target per root")
    return 0


def _cmd_mechanism(args) -> int:
    """Incorporation, catalysis, or neither."""
    from .cache_io import load_cache
    from .lineage import build_lineages_from_cache
    from .mechanism import (
        exchange_statistics,
        mechanism_summary,
        residence_dataframe,
        residence_events,
    )

    cache = load_cache(args.cache)
    smap = _species_map(cache, args.species)
    if smap.n_species < 2:
        raise SystemExit(
            "error: mechanism analysis needs at least two species; this cache "
            "has one. Pass --species or rebuild Stage A with --species."
        )
    result = build_lineages_from_cache(
        cache,
        inter_thresh=args.inter_thresh,
        cluster_min_size=args.cluster_min_size,
        target_config=_target_config(args),
        species_map=smap,
    )
    if args.lineage_min_duration > 1:
        from .lineage import filter_lineages
        result = filter_lineages(result, min_duration=args.lineage_min_duration)
    guest = args.guest or smap.names[int(smap.counts().argmin())]
    events = residence_events(
        result,
        guest_species=guest,
        host_species=args.host,
        commit_size=args.commit_size,
        after_window=args.after_window,
        frames=cache.frames,
        commit_duration=args.commit_duration,
        mode=args.mode,
    )
    n_guest = int(smap.counts()[smap.index(guest)])
    if args.host:
        host = args.host
    else:
        # Same rule as residence_events: the most abundant other species.
        counts = smap.counts()
        host = max(
            (name for name in smap.names if name != guest),
            key=lambda name: int(counts[smap.index(name)]),
        )
    n_host = int(smap.counts()[smap.index(host)])
    print(f"cache : {printable(args.cache)}")
    print(f"guest : {printable(guest)} ({n_guest} chains)")
    print(f"host  : {printable(host)} ({n_host} chains{'' if args.host else ', most abundant other species'})")
    print(f"rule  : {args.mode} (commitment judged on "
          f"{'the guest' + chr(39) + 's own assembly' if args.mode == 'branch' else 'the whole lineage, 3.4.0 rule'})")
    print(f"filter: lineages lasting >= {args.lineage_min_duration} frame(s)")
    print(f"visits: {len(events)}")

    summary = mechanism_summary(events, n_guest_chains=n_guest)
    if summary.empty:
        print("\nno visits recorded; the guest never joined a tracked assembly.")
        return 0
    print("\nmechanism:")
    print(summary.to_string(index=False))

    stats = exchange_statistics(
        events, n_frames=len(cache.frames), n_guest_chains=n_guest,
        frame_interval_ns=args.frame_interval_ns,
    )
    print("\nexchange:")
    for key, value in stats.items():
        print(f"  {key:<38s} {value:.4g}")

    _write_csv(residence_dataframe(events), args.out, "residence events")
    return 0


def _cmd_compare(args) -> int:
    """One row per run, grouped without pooling mistakes."""
    import re

    from .compare import compare_caches, group_summary

    # Campaign caches are usually all called the same thing inside a directory
    # named for the condition, so label by directory when stems collide and
    # match the descriptor regex against the whole path, not the label.
    paths = [str(c).replace("\\", "/") for c in args.caches]
    stems = [os.path.splitext(os.path.basename(p_)) [0] for p_ in paths]
    if len(set(stems)) == len(stems):
        labels = list(stems)
    else:
        labels = [f"{os.path.basename(os.path.dirname(p_))}/{st}" for p_, st in zip(paths, stems)]
        if len(set(labels)) != len(labels):
            labels = list(paths)
    path_of = dict(zip(labels, paths))

    descriptor_fn = None
    if args.descriptor_regex:
        pattern = re.compile(args.descriptor_regex)

        def descriptor_fn(label):  # noqa: F811
            match = pattern.search(path_of.get(label, label) or "")
            return dict(match.groupdict()) if match else {}

        n_hit = sum(1 for p_ in paths if pattern.search(p_))
        if n_hit == 0:
            print(f"warning: --descriptor-regex matched none of the {len(paths)} paths")
        elif n_hit < len(paths):
            print(f"warning: --descriptor-regex matched {n_hit}/{len(paths)} paths")

    df = compare_caches(
        args.caches,
        labels=labels,
        descriptor_fn=descriptor_fn,
        inter_thresh=args.inter_thresh,
        cluster_min_size=args.cluster_min_size,
        last_fraction=args.last_fraction,
        target_config=_target_config(args),
        lineage_min_duration=args.lineage_min_duration,
        include_lineage=not args.no_lineage,
        on_error=("skip" if args.skip_errors else "raise"),
    )
    failed = df[df.get("error").notna()] if "error" in df.columns else df.iloc[0:0]
    if len(failed):
        print(f"{len(failed)} cache(s) failed:")
        for _, row in failed.iterrows():
            print(f"  {printable(row['label'])}: {printable(row['error'])}")
        df = df[df["error"].isna()]

    cols = [c for c in ("label", "n_chains", "largest_cluster_late",
                        "bound_fraction_late", "on_fraction", "converged")
            if c in df.columns]
    print(df[cols].to_string(index=False))

    if args.group_by:
        by = [c.strip() for c in args.group_by.split(",") if c.strip()]
        grouped = group_summary(df, by)
        # The full table (every metric with mean/sd/sem/n) goes to the CSV;
        # the terminal gets the few columns a person compares by eye.
        shown = list(by) + ["n_runs"]
        for metric in ("largest_cluster_late", "bound_fraction_late", "on_fraction",
                       "on_fraction_hetero", "converged"):
            for suffix in ("_mean", "_sem"):
                if metric + suffix in grouped.columns:
                    shown.append(metric + suffix)
        shown.append("mixed_columns")
        print("\ngrouped (mean and SEM over runs; full table in the CSV):")
        print(grouped[shown].to_string(index=False))
        mixed = grouped[grouped["mixed_columns"] != ""]
        if len(mixed):
            print(
                "\nwarning: these groups pool runs that differ in a column not "
                "in --group-by. Averaging across it produces a mean that "
                "describes neither condition:"
            )
            for _, row in mixed.iterrows():
                keys = ", ".join(f"{c}={row[c]}" for c in by)
                print(f"  {keys}: varies in {row['mixed_columns']}")
        if args.out:
            grouped.to_csv(args.out, index=False)
            print(f"\nwrote {printable(args.out)}  (grouped)")
            # The per-run rows are what a grouped mean is accountable to, so
            # they are kept beside it rather than discarded.
            runs_path = os.path.splitext(str(args.out))[0] + "_runs.csv"
            df.to_csv(runs_path, index=False)
            print(f"wrote {printable(runs_path)}  ({len(df)} runs)")
            return 0
    _write_csv(df, args.out, "comparison")
    return 0


def _cmd_export(args) -> int:
    """GEXF and transition-matrix export."""
    from .cache_io import load_cache
    from .lineage import build_lineages_from_cache
    from .network import (
        transition_counts,
        transition_dataframe,
        write_lineage_gexf,
        write_transition_gexf,
    )

    cache = load_cache(args.cache)
    smap = None
    if args.species or cache.meta.get("species"):
        smap = _species_map(cache, args.species)

    base = os.path.splitext(os.path.basename(args.cache))[0]
    out_dir = args.out_dir or "."
    os.makedirs(out_dir, exist_ok=True)
    written = []

    if args.what in ("lineage", "both"):
        result = build_lineages_from_cache(
            cache,
            inter_thresh=args.inter_thresh,
            cluster_min_size=args.cluster_min_size,
            target_config=_target_config(args),
            species_map=smap,
        )
        path = os.path.join(out_dir, f"{base}_lineage.gexf")
        write_lineage_gexf(result, path, min_duration=args.lineage_min_duration)
        written.append(path)

    if args.what in ("transitions", "both"):
        names, counts = transition_counts(
            cache,
            inter_thresh=args.inter_thresh,
            min_size=args.cluster_min_size,
            species_map=(smap if args.composition_states else None),
            max_size=args.max_state_size,
        )
        gexf = os.path.join(out_dir, f"{base}_transitions.gexf")
        write_transition_gexf(names, counts, gexf, min_count=args.min_count)
        written.append(gexf)
        csv = os.path.join(out_dir, f"{base}_transitions.csv")
        transition_dataframe(names, counts, min_count=args.min_count).to_csv(
            csv, index=False
        )
        written.append(csv)
        print(f"{len(names)} states, {int(counts.sum())} observed transitions")

    for path in written:
        print(f"wrote {printable(path)}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coana",
        description="CoAnaPure oligomer contact analysis: Stage A precomputation, "
        "cache inspection, HTML reporting, and engine cross-validation.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "precompute",
        help="run Stage A and write the contact cache (.npz)",
        description="Run CoAnaPure Stage A over a trajectory and write the "
        "compressed contact cache plus per-frame CSV statistics.",
    )
    p.add_argument("--traj", required=True, help="trajectory (.pdb/.gro/.trr/.xtc)")
    p.add_argument("--topology", default=None,
                   help=".pdb/.gro topology (required for .trr/.xtc; otherwise "
                        "defaults to the trajectory's first frame)")
    p.add_argument("--frames", default="all",
                   help="'all' (default), start:stop[:step] (stop exclusive), "
                        "comma list, or a single frame")
    p.add_argument("--cutoff", type=float, default=6.5, help="contact cutoff in angstrom (default 6.5)")
    p.add_argument("--intra-exclude", type=int, default=2,
                   help="ignore intra-monomer contacts closer than this in sequence (default 2)")
    p.add_argument("--segment-mode", default="mdanalysis",
                   choices=["mdanalysis", "atom_blocks", "residue_blocks", "atom_counts"],
                   help="how atoms map to monomers (use atom_blocks for large "
                        "Martini PDBs with reused chain ids)")
    p.add_argument("--atoms-per-monomer", type=int, default=None)
    p.add_argument("--residues-per-monomer", type=int, default=None)
    p.add_argument("--n-monomers", type=int, default=None)
    p.add_argument("--monomer-atom-counts", default=None,
                   help="comma/space list of per-monomer atom counts "
                        "(segment_mode=atom_counts, unequal monomers)")
    p.add_argument("--selection", default=None,
                   help="atom selection, e.g. \"not resname W ION\" or \"resname BB\"")
    p.add_argument("--species", default=None, metavar="SPEC",
                   help="composition in topology order, e.g. "
                        "'aSyn:295x50,Ab40:92x10'. Sets the monomer block sizes "
                        "and records the species in the cache, so no later "
                        "analysis has to be told the composition again")
    p.add_argument("--contact-classes", action="store_true",
                   help="also store the residue-chemistry decomposition of "
                        "inter-chain contacts (hydrophobic / polar / salt "
                        "bridge); cannot be added to a finished cache")
    p.add_argument("--hotspot-blocks", type=int, default=0, metavar="N",
                   help="also store residue-resolved cross-species contact maps "
                        "in N time blocks (needs --species; 1 = whole run)")
    p.add_argument(
        "--contact-mode", choices=("residue_cog", "min_atom"), default="residue_cog",
        help="how a contact is decided: 'residue_cog' (default) uses the "
             "distance between residue centres of geometry; 'min_atom' uses the "
             "minimum distance over all atom pairs, the convention used by "
             "OLIGAMIX, ATRANET and most of the aggregation literature. The two "
             "rules can select different residue pairs at the same cutoff; "
             "neither contact set is guaranteed to contain the other.")
    p.add_argument("--broadcast-box", action="store_true",
                   help="apply the first CRYST1 box to every frame (physically "
                        "correct PBC for constant-volume runs; default keeps "
                        "bit-compatibility with the original pipeline)")
    p.add_argument("--allow-no-box", action="store_true",
                   help="run even if the trajectory has no periodic box "
                        "(only for systems without periodic boundaries)")
    p.add_argument("--fallback-box", default=None,
                   help="box to use when the trajectory has none: 'a,b,c[,al,be,ga]'")
    p.add_argument("--n-jobs", type=int, default=1, help="workers; -1 = all CPUs")
    p.add_argument("--parallel", default="thread", choices=["thread", "process"],
                   help="'process' distributes parsing across CPUs via the model "
                        "index (PDB; recommended on HPC nodes)")
    p.add_argument("--checkpoint-every", type=int, default=0, metavar="N",
                   help="write a crash-safe checkpoint every N frames (0 = off)")
    p.add_argument("--resume", action="store_true",
                   help="continue from a matching checkpoint if one exists")
    p.add_argument("--index-file", default=None,
                   help="PDB model index path (built if missing); default sidecar "
                        "is picked up automatically")
    p.add_argument("-o", "--out", required=True, help="output cache .npz path")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=_cmd_precompute)

    p = sub.add_parser("index", help="build the byte-offset model index for a PDB trajectory")
    p.add_argument("traj")
    p.add_argument("-o", "--out", default=None, help="index path (default: <traj>.coanapure-index.npz)")
    p.set_defaults(func=_cmd_index)

    p = sub.add_parser("info", help="summarize a Stage A cache")
    p.add_argument("cache")
    p.add_argument("--json", action="store_true", help="also dump the full metadata as JSON")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser(
        "report",
        help="generate the self-contained HTML analysis report from a cache",
        description="Build a publication-grade, single-file HTML report "
        "(figures embedded) covering system evolution, oligomer populations, "
        "contact maps, and lineage/fate analysis.",
    )
    p.add_argument("cache")
    p.add_argument("-o", "--out", default=None,
                   help="output .html (default: <cache>_report.html)")
    p.add_argument("--title", default=None)
    p.add_argument("--subtitle", default=None)
    p.add_argument("--author", default=None)
    p.add_argument("--inter-thresh", type=int, default=1,
                   help="contacts required for a monomer-monomer edge (default 1)")
    p.add_argument("--no-lineage", action="store_true",
                   help="skip the lineage/fate section (faster)")
    p.add_argument("--min-size", type=int, default=10,
                   help="target state: minimum aggregate size (default 10)")
    p.add_argument("--min-duration", type=int, default=5,
                   help="target state: minimum lifetime in frames (default 5)")
    p.add_argument("--min-contribution", type=float, default=0.70,
                   help="on-pathway contribution threshold (default 0.70)")
    p.add_argument("--max-size", type=int, default=None,
                   help="plot calibration: largest oligomer size axis")
    p.add_argument("--time-per-frame", type=float, default=None,
                   help="time per TRAJECTORY frame: an axis reads frame_number * this, so a "
                        "cache strided by 10 still takes the step of the trajectory, not 10x it "
                        "(the cache does not store it). Note --dt of 'coana survival' is per "
                        "ANALYSED frame.")
    p.add_argument("--time-unit", default="ns",
                   help="unit of --time-per-frame, shown on the axes (default ns)")
    p.add_argument("--max-table-rows", type=int, default=30)
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser(
        "timeline",
        help="build the standalone interactive lineage timeline page from a cache",
        description="Render the split/merge lineage graph on a real frame axis "
        "and inline it into one self-contained HTML page. Unlike the "
        "force-directed graph in the report, every node sits at its true time "
        "coordinate, so events read left to right in the order they happened.",
    )
    p.add_argument("cache")
    p.add_argument("-o", "--out", default=None,
                   help="output .html (default: <cache>_timeline.html)")
    p.add_argument("--frame-lo", type=int, default=None,
                   help="first frame of the window (default: start of cache)")
    p.add_argument("--frame-hi", type=int, default=None,
                   help="last frame of the window, inclusive (default: end of cache)")
    # Lineage construction. Same meanings as build_lineages_from_cache; the
    # defaults match it, so a bare invocation reproduces the library behaviour.
    p.add_argument("--inter-thresh", type=int, default=1,
                   help="contacts required for a monomer-monomer edge (default 1)")
    p.add_argument("--cluster-min-size", type=int, default=2,
                   help="smallest cluster tracked as an oligomer (default 2)")
    p.add_argument("--overlap-min", type=int, default=1,
                   help="shared monomers required to link segments (default 1)")
    p.add_argument("--parent-frac-min", type=float, default=0.30,
                   help="fraction of a parent that must carry into a child (default 0.30)")
    p.add_argument("--child-frac-min", type=float, default=0.30,
                   help="fraction of a child that must come from a parent (default 0.30)")
    p.add_argument("--union-cover-min", type=float, default=0.70,
                   help="coverage needed to call a clean split/merge (default 0.70)")
    # Target state: decides the on/off-pathway colouring of the page.
    p.add_argument("--min-size", type=int, default=10,
                   help="target state: minimum aggregate size (default 10)")
    p.add_argument("--min-duration", type=int, default=5,
                   help="target state: minimum lifetime in frames (default 5)")
    p.add_argument("--min-contribution", type=float, default=0.70,
                   help="on-pathway contribution threshold (default 0.70)")
    p.add_argument("--payload-json", default=None, metavar="PATH",
                   help="also write the intermediate JSON payload")
    p.add_argument("--check-js", action="store_true",
                   help="syntax-check the page's inline script with node, if installed")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=_cmd_timeline)

    p = sub.add_parser(
        "benchmark",
        help="cross-validate CoAnaPure vs MDAnalysis (forwards options to "
        "oligomer_analysis.coanapure.benchmark)",
        add_help=False,
    )
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=_cmd_benchmark)


    p = sub.add_parser(
        "species",
        help="species-resolved contacts and composition for a mixed system",
        description="Decompose an existing cache by species: cross-species "
        "contacts, per-species bound/free counts, and cluster composition. "
        "Reads the cache only -- Stage A does not need to be re-run.",
    )
    p.add_argument("cache")
    p.add_argument("--species", default=None,
                   help="species spec, e.g. 'aSyn:295x50,Ab40:92x10'; "
                        "inferred from the cache when omitted")
    p.add_argument("--inter-thresh", type=int, default=1,
                   help="contacts needed to call two chains bound (default 1)")
    p.add_argument("--min-size", type=int, default=2,
                   help="smallest cluster counted as an oligomer (default 2)")
    p.add_argument("--size-species", default=None,
                   help="rank cluster size by these species only, e.g. 'aSyn'")
    p.add_argument("-o", "--out", default=None, help="write the per-frame table to CSV")
    p.set_defaults(func=_cmd_species)

    p = sub.add_parser(
        "validate",
        help="check a monomer_atom_counts layout against a structure file",
        description="segment_mode='atom_counts' slices atoms into consecutive "
        "blocks; a wrong list silently creates chimeric monomers. This checks "
        "every block boundary against the chain starts in a .gro.",
    )
    p.add_argument("topology", help=".gro structure file")
    p.add_argument("--monomer-atom-counts", required=True,
                   help="comma/space separated per-monomer atom counts")
    p.set_defaults(func=_cmd_validate)

    def add_lineage_args(parser, *, with_target=True):
        """Options shared by every command that builds lineages."""
        parser.add_argument("--inter-thresh", type=int, default=1,
                            help="contacts required for a chain-chain edge (default 1)")
        parser.add_argument("--cluster-min-size", type=int, default=2,
                            help="smallest cluster tracked as an oligomer (default 2). "
                                 "The default tracks every transient dimer; pair it "
                                 "with --lineage-min-duration")
        parser.add_argument("--lineage-min-duration", type=int, default=1, metavar="N",
                            help="keep only lineages lasting at least N frames. The "
                                 "raw table is dominated by two-frame dimers, so a "
                                 "floor here is usually the difference between output "
                                 "and a result")
        if with_target:
            parser.add_argument("--min-size", type=int, default=10,
                                help="target state: minimum aggregate size (default 10)")
            parser.add_argument("--min-duration", type=int, default=5,
                                help="target state: minimum lifetime in frames (default 5)")
            parser.add_argument("--min-contribution", type=float, default=0.70,
                                help="on-pathway contribution threshold (default 0.70)")

    p = sub.add_parser(
        "partition",
        help="how strongly each species is enriched inside the assembly",
        description="Partition coefficient per species (mole fraction inside the "
        "largest assembly over its mole fraction in the box) with a spread, plus "
        "free-chain counts. This is the quantity a microscopy recruitment "
        "measurement reports, so it is what a simulation should quote beside one.",
    )
    p.add_argument("cache")
    p.add_argument("--species", default=None,
                   help="species spec; read from the cache when omitted")
    p.add_argument("--inter-thresh", type=int, default=1)
    p.add_argument("--min-size", type=int, default=2,
                   help="smallest cluster counted as an assembly (default 2)")
    p.add_argument("--last-fraction", type=float, default=0.25,
                   help="fraction of the trajectory treated as 'late' (default 0.25)")
    p.add_argument("-o", "--out", default=None, help="write the summary to CSV")
    p.set_defaults(func=_cmd_partition)

    p = sub.add_parser(
        "chemistry",
        help="decompose inter-chain contacts by interaction type",
        description="Split inter-chain contacts into hydrophobic, polar and "
        "salt-bridge channels using residue chemistry. Needs a cache built with "
        "`precompute --contact-classes`: the residue-pair list is discarded once "
        "contacts have been binned to chains, so it cannot be added afterwards.",
    )
    p.add_argument("cache")
    p.add_argument("--last-fraction", type=float, default=0.25)
    p.add_argument("--top", type=int, default=10, help="class pairs to print")
    p.add_argument("--long", action="store_true",
                   help="write the per-frame long-form table instead of the summary")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--per-oligomer", default=None, metavar="CSV",
                   help="also write the contact chemistry of every oligomer segment "
                        "(needs a cache from coana 3.8 or later)")
    p.add_argument("--per-lineage", default=None, metavar="CSV",
                   help="also write the contact chemistry pooled over each lineage")
    add_lineage_args(p)
    p.set_defaults(func=_cmd_chemistry)

    p = sub.add_parser(
        "hotspots",
        help="residue-resolved cross-species contact maps",
        description="Which part of one sequence touches which part of another. "
        "Needs a cache built with `precompute --species ... --hotspot-blocks N`.",
    )
    p.add_argument("cache")
    p.add_argument("--species-a", default=None, help="first species (default: the first)")
    p.add_argument("--species-b", default=None, help="second species (default: the second)")
    p.add_argument("--regions", default=None, metavar="SPEC",
                   help="named 1-based residue ranges of species A, e.g. "
                        "'N-term:1-60,NAC:61-95,C-term:96-140'")
    p.add_argument("--top", type=int, default=20, help="residue pairs to print")
    p.add_argument("-o", "--out", default=None)
    p.set_defaults(func=_cmd_hotspots)

    p = sub.add_parser(
        "converged",
        help="test whether an observable has reached a steady state",
        description="Geweke two-window comparison plus a late-window drift "
        "slope, with an autocorrelation-corrected error bar. Exits non-zero when "
        "the run has not converged, so a batch sweep can flag its own runs.",
    )
    p.add_argument("cache")
    p.add_argument("--observable", default="largest_cluster",
                   help="largest_cluster (default), mean_cluster_size, "
                        "n_clusters, n_bound, or ninter")
    p.add_argument("--all", action="store_true", help="test every observable")
    p.add_argument("--inter-thresh", type=int, default=1)
    p.add_argument("--min-size", type=int, default=2)
    p.add_argument("-o", "--out", default=None)
    p.set_defaults(func=_cmd_converged)

    p = sub.add_parser(
        "lineage",
        help="lineage fate table, species-aware and persistence-filtered",
        description="Build the split/merge lineage graph and summarise the fate "
        "of every assembly. With a species map the table also carries each "
        "lineage's composition, which is what answers whether the productive "
        "lineages are the mixed ones.",
    )
    p.add_argument("cache")
    p.add_argument("--species", default=None,
                   help="species spec; read from the cache when omitted")
    p.add_argument("--sweep", default=None, metavar="SIZES",
                   help="also re-classify against these target sizes, e.g. "
                        "'6,10,15', and report whether the conclusion survives")
    add_lineage_args(p)
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--directed-out", default=None, metavar="CSV",
                   help="write the directed fate of every root (cluster of the first "
                        "frame or later birth; forward descendants only) to CSV")
    p.add_argument("--routes-out", default=None, metavar="CSV",
                   help="write how each root reaches the target (see 'coana features --routes')")
    p.set_defaults(func=_cmd_lineage)

    p = sub.add_parser(
        "features",
        help="per-oligomer record: features, contact network, frame-by-frame series",
        description="One row per segment of the lineage graph: size, lifetime and "
        "censoring, contacts and radius of gyration at formation, at the end and on "
        "average, contact persistence, chain exchange, and the small-world index "
        "S = (C/C_r)/(L/L_r) of the chain contact network with its terms (ER null, "
        "Humphries and Gurney 2008). Optional: per-lineage aggregates, the per-frame "
        "record of chosen segments, and how each root reaches the target.",
    )
    p.add_argument("cache")
    p.add_argument("--species", default=None,
                   help="species spec; read from the cache when omitted")
    add_lineage_args(p)
    p.add_argument("--smallworld-min-size", type=int, default=8, metavar="N",
                   help="score small-worldness in frames where the oligomer has at least "
                        "N chains (default 8; 0 switches it off)")
    p.add_argument("--n-rand", type=int, default=20,
                   help="random graphs per small-world score (default 20)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-seg-duration", type=int, default=1, metavar="N",
                   help="write only segments lasting at least N frames")
    p.add_argument("-o", "--out", default=None, metavar="CSV", help="segment features")
    p.add_argument("--per-lineage", default=None, metavar="CSV", help="lineage aggregates")
    p.add_argument("--timeseries", default=None, metavar="CSV",
                   help="per-frame record (size, contacts, density, degree, Rg, S)")
    p.add_argument("--segments", default=None, metavar="IDS",
                   help="restrict --timeseries to these segment ids, e.g. 'seg281,seg297'")
    p.add_argument("--routes", default=None, metavar="CSV",
                   help="route of each root to the target (own growth or joining a "
                        "large cluster it did not build)")
    p.add_argument("--large-size", type=int, default=None,
                   help="size of an outside cluster counted as large in --routes "
                        "(default: the target size)")
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser(
        "compare-roots",
        help="are the on-pathway roots of two analyses the same roots?",
        description="Match the roots of two analyses of one system (another cutoff "
        "cache, a stride, another target rule) by identical chain set at birth and "
        "birth frame within a tolerance, and count how many on-pathway roots are "
        "the same, new, lost or reclassified.",
    )
    p.add_argument("reference", help="reference cache")
    p.add_argument("--other", default=None,
                   help="second cache (default: the reference cache again)")
    add_lineage_args(p)
    p.add_argument("--stride", type=int, default=1, help="analyse every N-th frame of --other")
    p.add_argument("--other-min-size", type=int, default=None)
    p.add_argument("--other-min-duration", type=int, default=None)
    p.add_argument("--other-inter-thresh", type=int, default=None,
                   help="contact threshold of the second analysis")
    p.add_argument("--other-overlap-min", type=int, default=1,
                   help="chains shared for a parent-child link in the second analysis")
    p.add_argument("--other-frac", type=float, default=None,
                   help="inheritance fraction (parent and child) of the second analysis")
    p.add_argument("--tol", type=int, default=None,
                   help="birth-frame tolerance in frame numbers (default the larger of 5 "
                        "and the largest gap between analysed frames of either analysis)")
    p.add_argument("--min-jaccard", type=float, default=1.0, metavar="J",
                   help="match roots whose chain sets at birth have a Jaccard index of at "
                        "least J, one to one, largest overlap first (default 1: identical sets)")
    p.add_argument("-o", "--out", default=None, metavar="CSV",
                   help="the second analysis's roots with their matched reference root")
    p.set_defaults(func=_cmd_compare_roots)

    p = sub.add_parser(
        "survival",
        help="oligomer lifetimes, competing ends, per-size rates, time to the target",
        description="Censoring-aware lifetimes of the segments of the lineage graph: "
        "Kaplan-Meier survival (Greenwood SE, log-log band), Nelson-Aalen cumulative "
        "hazard and the cumulative incidence of each way of ending (merge, split, split-merge, "
        "dissolution, rearrangement; Aalen-Johansen). Segments still present in the "
        "last frame are right-censored; those present in the first frame have an "
        "unknown start and are left out unless --include-left-censored. Optional: "
        "per-size event rates with Poisson limits, and per root the incidence of "
        "reaching the target versus dissolving.",
    )
    p.add_argument("cache")
    p.add_argument("--species", default=None,
                   help="species spec; read from the cache when omitted")
    add_lineage_args(p)
    p.add_argument("--dt", type=float, default=1.0,
                   help="time per analysed frame (default 1: times in frames)")
    p.add_argument("--time-unit", default="frames", help="label of the time unit in the printout")
    p.add_argument("--by", default=None, metavar="COLUMN",
                   help="stratify lifetimes by a column of the lifetime table, e.g. lineage_label")
    p.add_argument("--size-bins", default=None, metavar="EDGES",
                   help="stratify by size at formation, e.g. '2,5,10' gives 2-4, 5-9, 10+")
    p.add_argument("--include-left-censored", action="store_true",
                   help="keep segments (and roots) present in the first frame")
    p.add_argument("--alpha", type=float, default=0.05, help="1 - confidence level (default 0.05)")
    p.add_argument("-o", "--out", default=None, metavar="CSV",
                   help="survival, cumulative hazard and cumulative incidence per time")
    p.add_argument("--lifetimes", default=None, metavar="CSV", help="one row per segment")
    p.add_argument("--rates", default=None, metavar="CSV", help="event rates per size")
    p.add_argument("--target", default=None, metavar="CSV",
                   help="incidence of reaching the target versus dissolving, per root")
    p.add_argument("--target-roots", default=None, metavar="CSV",
                   help="with --target: time to target or dissolution of each root")
    p.add_argument("--target-event", choices=("threshold", "start"), default="threshold",
                   help="target time: first frame with the target size (default) or start "
                        "of the target segment")
    p.set_defaults(func=_cmd_survival)

    p = sub.add_parser(
        "mechanism",
        help="is the minority species incorporated, catalytic, or a bystander?",
        description="Classify every visit a guest chain makes to an assembly by "
        "its relationship to the assembly's commitment: incorporated (present at "
        "commitment and at the end), catalytic (present at commitment, then "
        "leaves), pre-commitment (left before the commitment size was reached), passenger (joins an already-committed aggregate), promoting, or "
        "bystander. This is the molecular form of a heterogeneous-nucleation "
        "claim.",
    )
    p.add_argument("cache")
    p.add_argument("--species", default=None,
                   help="species spec; read from the cache when omitted")
    p.add_argument("--guest", default=None,
                   help="species whose mechanism is in question (default: the "
                        "least abundant). Passing the majority species is not a "
                        "fair control; designate random host chains as "
                        "pseudo-guests instead")
    p.add_argument("--host", default=None,
                   help="species whose assembly is counted (default: the most "
                        "abundant other species)")
    p.add_argument("--commit-size", type=int, default=None,
                   help="host chains an assembly must reach to count as "
                        "committed (default: --min-size)")
    p.add_argument("--after-window", type=int, default=10, metavar="N",
                   help="frames past a departure to check whether the assembly "
                        "kept growing (default 10)")
    p.add_argument("--commit-duration", type=int, default=None, metavar="N",
                   help="consecutive frames an assembly must hold --commit-size "
                        "host chains to count as committed (default: --min-duration)")
    p.add_argument("--mode", choices=("branch", "lineage"), default="branch",
                   help="judge commitment on the guest's own assembly (branch, "
                        "default since 3.5.0) or on the whole split/merge lineage "
                        "(lineage, the 3.4.0 rule, kept for comparison)")
    p.add_argument("--frame-interval-ns", type=float, default=None,
                   help="ns between cache frames, to report exchange rates in time")
    add_lineage_args(p)
    p.add_argument("-o", "--out", default=None,
                   help="write the per-visit residence table to CSV")
    p.set_defaults(func=_cmd_mechanism)

    p = sub.add_parser(
        "compare",
        help="summarise many caches into one table and group them safely",
        description="One row per run, then optional grouping. The grouped table "
        "reports which descriptor columns vary *within* each group, so pooling "
        "two conditions into one mean is visible rather than silent.",
    )
    p.add_argument("caches", nargs="+")
    p.add_argument("--group-by", default=None, metavar="COLS",
                   help="comma-separated descriptor columns to group by")
    p.add_argument("--descriptor-regex", default=None, metavar="RE",
                   help="regex with named groups run against each cache's name; "
                        "the groups become descriptor columns, e.g. "
                        r"'(?P<conc>\d\.\d)(?P<variant>_\w+)_rep(?P<rep>\d)'")
    p.add_argument("--last-fraction", type=float, default=0.25)
    p.add_argument("--no-lineage", action="store_true",
                   help="skip lineage construction (much faster)")
    p.add_argument("--skip-errors", action="store_true",
                   help="keep going past unreadable caches and list them")
    add_lineage_args(p)
    p.add_argument("-o", "--out", default=None)
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser(
        "export",
        help="write GEXF graphs and the state-transition matrix",
        description="Export the lineage provenance graph and/or the coarse "
        "state-transition network as GEXF (Gephi, Cytoscape) plus a CSV edge "
        "table. Rows with outgoing observations normalise to the conditional "
        "transition probabilities the transition-network literature starts "
        "from; rows without any stay zero.",
    )
    p.add_argument("cache")
    p.add_argument("--what", default="both",
                   choices=["lineage", "transitions", "both"])
    p.add_argument("--species", default=None)
    p.add_argument("--composition-states", action="store_true",
                   help="label transition states by size *and* composition, so a "
                        "decamer that recruited two guest chains is a different "
                        "state from a pure one")
    p.add_argument("--max-state-size", type=int, default=None, metavar="N",
                   help="collapse every cluster of N or more chains into one "
                        "capped state '>=N', keeping the network readable. It is "
                        "not absorbing: a cluster dropping below N leaves it again")
    p.add_argument("--min-count", type=int, default=1,
                   help="drop edges observed fewer than this many times")
    p.add_argument("--out-dir", default=None)
    add_lineage_args(p)
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("version", help="print package and engine versions")
    p.set_defaults(func=_cmd_version)

    p = sub.add_parser("citations", help="what to cite when CoAna contributes to published work")
    p.add_argument("--bibtex", action="store_true", help="print BibTeX entries instead of text")
    p.set_defaults(func=_cmd_citations)

    return parser


def _escape_unencodable_console_output() -> None:
    """Make the ``coana`` command write what its console cannot encode as escapes.

    On Windows a console or a redirected file often uses cp1252, which cannot
    encode, for example, Greek letters in a file or species name. Only the
    process's own standard streams are changed, and only text streams that
    support ``reconfigure``; a missing stream (``pythonw``) is left alone.
    :func:`main` itself never changes the caller's streams.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="backslashreplace")
        except (ValueError, OSError, TypeError, AttributeError, RuntimeError):
            pass


def main(argv: Optional[List[str]] = None) -> int:
    """Run one ``coana`` command; ``argv`` defaults to ``sys.argv[1:]``.

    File and species names in messages are written with non-ASCII characters
    as escapes, but tables and reports are written as they are, and the
    caller's streams are never changed: a stream that cannot encode, say, a
    Greek species name in a table raises as any ``print`` would. The ``coana``
    command runs :func:`console_main`, which makes its own console streams
    escape such characters.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["benchmark"]:
        # argparse.REMAINDER cannot capture a leading "--help"; forward verbatim.
        return _cmd_benchmark(argparse.Namespace(rest=argv[1:]))
    args = _build_parser().parse_args(argv)
    return int(args.func(args) or 0)


def console_main() -> int:
    """Entry point of the ``coana`` command and of ``python -m oligomer_analysis``."""
    _escape_unencodable_console_output()
    return main()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(console_main())
