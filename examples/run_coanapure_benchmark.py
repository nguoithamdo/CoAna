# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Compare CoAnaPure 1.1 (pure NumPy/SciPy) against the MDAnalysis Stage A engine.

This reproduces, then benchmarks, the expensive trajectory-facing precomputation
without MDAnalysis.  Both engines run on the same PDB with the same config; the
two caches are compared array-by-array and timings are reported.

Run:
    python examples/run_coanapure_benchmark.py
"""

from oligomer_analysis.coanapure.benchmark import run_benchmark

# A multi-model Martini PDB with equal-length chains (here 50 chains x 295 beads).
# Large systems reuse PDB chain IDs, so monomers are defined by fixed atom blocks
# (segment_mode="atom_blocks").  Replace the file names and sizes with your own.
TOPOLOGY = "topology.pdb"
TRAJECTORY = "traj.pdb"

if __name__ == "__main__":
    # NOTE: MDAnalysis reads a large multi-model PDB by random access, so the
    # comparison is run on a subset here.  CoAnaPure reads the file once.
    run_benchmark(
        traj_file=TRAJECTORY,
        topology_file=TOPOLOGY,
        frames=range(0, 50),
        cutoff_contact=6.5,
        intra_exclude=2,
        segment_mode="atom_blocks",
        atoms_per_monomer=295,
        n_monomers=50,
        out_prefix="coanapure_bench",
    )
