# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Stage A precomputation for large Martini PDB systems with reused chain IDs.

Use this when a PDB file contains many physical monomers but the one-character
PDB chain ID column cannot uniquely label all chains, so several monomers
share one chain ID. Example below: 50 monomers of 295 beads.

The key setting is:

    segment_mode="atom_blocks"
    atoms_per_monomer=295

This defines physical monomer index as:

    monomer_index = atom_index // atoms_per_monomer

instead of using PDB chain IDs.

Usage: python run_precompute_atom_blocks.py topology.pdb trajectory.pdb n_frames
"""
import sys

from oligomer_analysis import PrecomputeConfig, precompute_cache, pdb_chain_id_summary

TOPOLOGY = sys.argv[1] if len(sys.argv) > 1 else "topology.pdb"
TRAJECTORY = sys.argv[2] if len(sys.argv) > 2 else "trajectory.pdb"
N_FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 5001

# Optional diagnostic: confirms whether PDB chain IDs are reused.
pdb_chain_id_summary(TOPOLOGY, atoms_per_monomer=295)

cfg = PrecomputeConfig(
    topology_file=TOPOLOGY,
    traj_file=TRAJECTORY,
    frames=list(range(0, N_FRAMES)),
    cutoff_contact=6.5,
    intra_exclude=2,
    n_jobs=-1,
    chunk_size=50,
    in_memory=False,
    fallback_box=None,

    # Critical fix for >63-chain PDB systems.
    segment_mode="atom_blocks",
    atoms_per_monomer=295,
    n_monomers=50,
)

precompute_cache(cfg, out_npz="cache_cut6.5_atomblocks.npz")
