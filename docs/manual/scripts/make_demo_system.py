# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Build the demo systems used throughout the CoAna manual.

Two small coarse-grained systems, written as GROMACS ``.gro`` trajectories so
that the manual's commands are the ones a reader runs on their own data:

``demo_growth``
    16 chains of one species. They start apart, form dimers, merge into larger
    oligomers, one of which splits and re-forms, so every event type appears.

``demo_mixture``
    12 chains of species A and 6 of a shorter species B, where B joins the A
    assemblies: the system for the species, partition, chemistry and hotspot
    chapters.

Everything is generated from a fixed seed, so the manual rebuilds byte for byte.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

BOX_NM = 60.0                   # large enough that nothing is ever rescaled
BEAD_SPACING_NM = 0.45          # along a chain
CONTACT_GAP_NM = 0.50           # between chains in contact (< 6.5 A cutoff)
APART_NM = 4.0                  # clear space between two groups (>> the cutoff)

#: Pairs that touch end to end rather than side by side. Only the last bead of
#: one chain is within the cutoff of the first bead of the other, so the pair is
#: held by a couple of residue contacts instead of the eight a side-by-side pair
#: has. A reader can then watch --inter-thresh decide whether it is an oligomer
#: at all, which is the point of the chapter on the rules.
WEAK_PAIRS = frozenset({frozenset({10, 11})})

RES_A = ("MET", "ASP", "VAL", "PHE", "LYS", "ALA", "GLU", "TYR")
RES_B = ("GLY", "SER", "ARG", "TRP")


def _chain(origin: Tuple[float, float, float], n_beads: int) -> np.ndarray:
    """A straight chain of ``n_beads`` beads laid along x from ``origin`` (nm)."""
    return np.array([[origin[0] + k * BEAD_SPACING_NM, origin[1], origin[2]] for k in range(n_beads)],
                    dtype=float)


def _write_gro(path: Path, frames: Sequence[np.ndarray], resnames: Sequence[str],
               resids: Sequence[int], box_nm: float = BOX_NM) -> None:
    n_atoms = len(resnames)
    lines: List[str] = []
    for k, pos in enumerate(frames):
        if pos.shape != (n_atoms, 3):
            raise ValueError(f"frame {k}: shape {pos.shape}, expected {(n_atoms, 3)}")
        lines.append(f"CoAna manual demo, frame {k}")
        lines.append(f"{n_atoms:5d}")
        for i in range(n_atoms):
            lines.append(
                f"{resids[i] % 100000:5d}{resnames[i]:<5s}{'BB':>5s}{(i + 1) % 100000:5d}"
                f"{pos[i, 0]:8.3f}{pos[i, 1]:8.3f}{pos[i, 2]:8.3f}"
            )
        lines.append(f"{box_nm:10.5f}{box_nm:10.5f}{box_nm:10.5f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def _layout(groups: Sequence[Sequence[int]], n_chains: int, rng: np.random.Generator,
            chain_beads: Sequence[int]) -> List[Tuple[float, float, float]]:
    """Place every chain: members of a group touch, groups stay far apart.

    A group of ``m`` chains is ``(m - 1) * CONTACT_GAP_NM`` wide, so the next
    group starts past that width plus ``APART_NM``. Advancing by a fixed step
    instead would push a hexamer into its neighbour, and the contact map would
    then show a merge the designed history never asked for. Free chains sit on
    a separate line in z, and nothing is ever rescaled to fit the box: the box
    is sized for the longest frame instead.
    """
    origins: List[Tuple[float, float, float]] = [None] * n_chains  # type: ignore[list-item]
    placed = {c for g in groups for c in g}
    free = [c for c in range(n_chains) if c not in placed]
    y = 1.0
    for g in groups:
        if frozenset(g) in WEAK_PAIRS and len(g) == 2:
            first, second = g
            beads = chain_beads[first]
            # End to end: the chains overlap by one bead, so the pair is held by
            # a couple of residue contacts rather than by the whole flank.
            origins[first] = (1.0, y, 1.0)
            origins[second] = (1.0 + (beads - 1) * BEAD_SPACING_NM, y + CONTACT_GAP_NM, 1.0)
        else:
            for k, chain in enumerate(g):
                origins[chain] = (1.0, y + k * CONTACT_GAP_NM, 1.0)
        y += (len(g) - 1) * CONTACT_GAP_NM + APART_NM
    # Free chains go on their own plane, four to a row, so a run with many of
    # them does not make the frame longer than the assemblies do.
    for i, chain in enumerate(free):
        origins[chain] = (1.0, 1.0 + (i % 4) * APART_NM, 1.0 + APART_NM * (3.0 + i // 4))
    rows = (len(free) + 3) // 4
    span = max(y, 1.0 + min(len(free), 4) * APART_NM, 1.0 + APART_NM * (3.0 + rows)) + 1.0
    if span > BOX_NM:
        raise ValueError(
            f"the frame needs {span:.1f} nm but the box is {BOX_NM} nm: raise BOX_NM. "
            "Rescaling the coordinates instead would quietly turn separate oligomers into one."
        )
    del rng
    return origins


def _frames_from_history(history: Sequence[Sequence[Sequence[int]]], chain_beads: Sequence[int],
                         seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    frames = []
    for groups in history:
        origins = _layout(groups, len(chain_beads), rng, chain_beads)
        pos = np.concatenate([_chain(origins[c], chain_beads[c]) for c in range(len(chain_beads))])
        pos = pos + rng.normal(scale=0.01, size=pos.shape)   # a little thermal noise
        frames.append(pos)
    return frames


def growth_history() -> List[List[List[int]]]:
    """Every fate in 40 frames.

    Chains 0-9 build the productive assembly: dimers form, merge, the hexamer
    splits in two and the pieces come back together as a ten-mer. Chains 10-11
    form a dimer that lives for nine frames and then dissolves without ever
    joining it (an off-pathway lineage), and chains 12-15 stay free.
    """
    history: List[List[List[int]]] = []
    for t in range(40):
        if t < 4:
            groups: List[List[int]] = []
        elif t < 10:
            groups = [[0, 1], [2, 3], [4, 5]]
        elif t < 13:
            groups = [[0, 1, 2, 3], [4, 5], [6, 7]]
        elif t < 16:
            groups = [[0, 1, 2, 3], [4, 5], [6, 7], [10, 11]]
        elif t < 22:
            groups = [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9], [10, 11]]
        elif t < 24:
            groups = [[0, 1, 2, 3, 4, 5], [6, 7], [8, 9]]       # the dimer dissolves
        elif t < 28:
            groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]       # the split
        else:
            groups = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]           # and back together
        history.append(groups)
    return history


def mixture_history() -> List[List[List[int]]]:
    """Species B (chains 12-17) joins the growing species-A assembly; 30 frames."""
    history: List[List[List[int]]] = []
    for t in range(30):
        if t < 3:
            groups: List[List[int]] = []
        elif t < 9:
            groups = [[0, 1, 2], [3, 4]]
        elif t < 15:
            groups = [[0, 1, 2, 3, 4], [12, 13]]
        elif t < 22:
            groups = [[0, 1, 2, 3, 4, 12], [5, 6, 13]]
        else:
            groups = [[0, 1, 2, 3, 4, 5, 6, 12, 13, 14]]
        history.append(groups)
    return history


def build(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # one species, 16 chains of 8 residues
    n_growth, beads_a = 16, len(RES_A)
    resnames = list(RES_A) * n_growth
    resids = [r + 1 for _ in range(n_growth) for r in range(beads_a)]
    frames = _frames_from_history(growth_history(), [beads_a] * n_growth, seed=11)
    growth = out_dir / "demo_growth.gro"
    _write_gro(growth, frames, resnames, resids)

    # two species: 12 x 8 residues (A) + 6 x 4 residues (B)
    n_a, n_b = 12, 6
    beads_b = len(RES_B)
    resnames_m = list(RES_A) * n_a + list(RES_B) * n_b
    resids_m = ([r + 1 for _ in range(n_a) for r in range(beads_a)]
                + [r + 1 for _ in range(n_b) for r in range(beads_b)])
    chain_beads = [beads_a] * n_a + [beads_b] * n_b
    frames_m = _frames_from_history(mixture_history(), chain_beads, seed=23)
    mixture = out_dir / "demo_mixture.gro"
    _write_gro(mixture, frames_m, resnames_m, resids_m)

    return {
        "growth": {"path": growth, "n_chains": n_growth, "residues_per_chain": beads_a,
                   "frames": len(frames)},
        "mixture": {"path": mixture, "n_a": n_a, "n_b": n_b, "residues_a": beads_a,
                    "residues_b": beads_b, "frames": len(frames_m)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    info = build(ap.parse_args().out_dir)
    for name, data in info.items():
        print(f"{name}: {data['path']} ({data['frames']} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
