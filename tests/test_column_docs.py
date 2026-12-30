# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""The column reference is checked against the columns the commands really write.

Descriptions written from memory drift away from the code without anything
failing, and the manual then publishes them. These tests run the commands on a
small designed system and compare the headers they produce with what
``column_docs`` claims to document.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "manual" / "scripts"))

from oligomer_analysis import column_docs  # noqa: E402


def _coana(work: Path, *args) -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, "-m", "oligomer_analysis", *[str(a) for a in args]],
                          capture_output=True, text=True, cwd=str(work))
    if proc.returncode not in (0, 1):      # 1 = "not converged", a verdict, not a failure
        raise AssertionError(f"coana {args[0]} exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return proc


@pytest.fixture(scope="module")
def produced(tmp_path_factory) -> dict:
    """Every CSV header the commands write on the manual's demo systems."""
    import make_demo_system

    work = tmp_path_factory.mktemp("columns")
    make_demo_system.build(work)
    growth, mixture = work / "g.npz", work / "m.npz"
    _coana(work, "precompute", "--traj", work / "demo_growth.gro", "--cutoff", 6.5,
           "--intra-exclude", 0, "--segment-mode", "atom_blocks", "--atoms-per-monomer", 8,
           "--n-monomers", 16, "-o", growth)
    _coana(work, "precompute", "--traj", work / "demo_mixture.gro", "--cutoff", 6.5,
           "--intra-exclude", 0, "--species", "A:8x12,B:4x6", "--contact-classes",
           "--hotspot-blocks", 4, "-o", mixture)
    _coana(work, "lineage", growth, "--inter-thresh", 1, "--min-size", 6, "--min-duration", 3,
           "-o", work / "lineages.csv")
    _coana(work, "features", growth, "--inter-thresh", 1, "-o", work / "features.csv",
           "--per-lineage", work / "lineage_features.csv", "--routes", work / "routes.csv",
           "--timeseries", work / "timeseries.csv")
    _coana(work, "compare-roots", growth, "--inter-thresh", 1, "--min-size", 6,
           "-o", work / "root_match.csv")
    _coana(work, "survival", growth, "--inter-thresh", 1, "--min-size", 6, "--dt", 0.5,
           "-o", work / "survival_table.csv", "--lifetimes", work / "lifetimes.csv",
           "--rates", work / "per_size_rates.csv", "--target", work / "time_to_target.csv")
    _coana(work, "species", mixture, "-o", work / "species.csv")
    _coana(work, "partition", mixture, "-o", work / "partition.csv")
    _coana(work, "chemistry", mixture, "-o", work / "chemistry.csv")
    _coana(work, "hotspots", mixture, "--species-a", "A", "--species-b", "B",
           "-o", work / "hotspots.csv")
    _coana(work, "hotspots", mixture, "--species-a", "A", "--species-b", "B",
           "--regions", "head:1-4,tail:5-8", "-o", work / "hotspot_regions.csv")
    _coana(work, "converged", growth, "--inter-thresh", 1, "-o", work / "converged.csv")
    _coana(work, "mechanism", mixture, "--inter-thresh", 1, "--host", "A", "--guest", "B",
           "-o", work / "mechanism.csv")
    _coana(work, "compare", growth, mixture, "--inter-thresh", 1, "--out", work / "compare.csv")

    headers = {}
    for path in sorted(work.glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            header = next(csv.reader(handle), [])
        if header:
            headers[path.name] = header
    assert len(headers) >= 14, f"only {len(headers)} tables were produced: {sorted(headers)}"
    return headers


def test_every_column_a_command_writes_has_a_description(produced):
    missing = {}
    for table, columns in produced.items():
        unknown = column_docs.undocumented(columns)
        if unknown:
            missing[table] = unknown
    assert not missing, f"columns with no description: {missing}"


@pytest.mark.parametrize("table,filename", [("lineages", "lineages.csv"), ("lifetimes", "lifetimes.csv")])
def test_the_listed_tables_match_what_is_written(produced, table, filename):
    assert column_docs.columns_of(table) == produced[filename]


def test_columns_of_refuses_a_table_it_does_not_know():
    with pytest.raises(KeyError, match="unknown table"):
        column_docs.columns_of("survival_table")


def test_a_confidence_bound_describes_its_own_quantity():
    """A generated family's _lo/_hi columns must not be parsed as their own names."""
    assert column_docs.describe("rate_merge_lo") == "lower end of the confidence interval for `rate_merge`"
    assert column_docs.describe("cif_death_hi").startswith("upper end of the confidence interval")
    assert column_docs.describe("survival_se").startswith("standard error of")


def test_no_description_would_break_a_markdown_table():
    """The manual renders these in a pipe table."""
    bad = {name: text for name, text in column_docs.DESCRIPTIONS.items() if "|" in text}
    assert not bad, bad


def test_the_fallback_is_honest():
    assert column_docs.describe("not_a_column_at_all") == column_docs.UNKNOWN
    assert column_docs.undocumented(["duration", "not_a_column_at_all"]) == ["not_a_column_at_all"]
