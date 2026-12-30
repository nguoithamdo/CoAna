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
    # The flags an earlier review found uncovered, each of which adds columns.
    _coana(work, "compare", growth, mixture, "--inter-thresh", 1, "--group-by", "n_chains",
           "--out", work / "compare_grouped.csv")
    _coana(work, "chemistry", mixture, "--inter-thresh", 1, "--per-oligomer",
           work / "chemistry_per_oligomer.csv", "--per-lineage", work / "chemistry_per_lineage.csv",
           "-o", work / "chemistry2.csv")
    _coana(work, "chemistry", mixture, "--long", "-o", work / "chemistry_long.csv")
    _coana(work, "export", growth, "--inter-thresh", 1, "--what", "both", "--out-dir", work / "net")
    _coana(work, "lineage", mixture, "--inter-thresh", 1, "--min-size", 4, "--min-duration", 2,
           "-o", work / "lineages_mixture.csv", "--directed-out", work / "directed.csv")
    _coana(work, "compare-roots", growth, "--inter-thresh", 1, "--min-size", 6, "--min-jaccard", 0.5,
           "-o", work / "root_match_jaccard.csv")
    _coana(work, "survival", growth, "--inter-thresh", 1, "--min-size", 6,
           "--target", work / "time_to_target2.csv", "--target-roots", work / "target_roots.csv",
           "-o", work / "survival_table2.csv")
    _coana(work, "hotspots", mixture, "--species-a", "A", "--species-b", "B",
           "--regions", "head:1-4,tail:5-8", "-o", work / "hotspot_regions.csv")

    headers = {}
    for path in sorted(list(work.glob("*.csv")) + list((work / "net").glob("*.csv"))):
        with path.open(encoding="utf-8") as handle:
            header = next(csv.reader(handle), [])
        if header:
            headers[path.name] = header
    assert len(headers) >= 24, f"only {len(headers)} tables were produced: {sorted(headers)}"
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


#: Names a pattern rule could plausibly mis-read, with what each must say.
#: An entry is checked for the phrase, not the whole sentence.
_MUST_SAY = {
    "resid_lo": "first residue",
    "resid_hi": "last residue",
    "rate_merge_lo": "confidence interval",
    "cif_death_hi": "confidence interval",
    "K_A": "partition coefficient",
    "K_A_sd": "over the frames measured",
    "K_A_host_ranked": "majority species",
    "largest_cluster_late_mean": "over the runs of the group",
    "bound_fraction_late_sem": "sd / sqrt(n)",
    "n_lineages_mean": "over the runs of the group",
    "contacts_A_B": "between a chain of species A and a chain of species B",
    "peak_aSyn": "species aSyn",
    "n_free_A": "species A",
    "frames_used": "as text",
    "on_fraction": "lineages",
    "class_a": "aromatic",
    "sem_corrected": "autocorrelation time",
    "committed": "while the guest was there",
    "host_growth_during": "peak",
    "exchange_fraction": "Jaccard",
}


@pytest.mark.parametrize("column,phrase", sorted(_MUST_SAY.items()))
def test_a_name_a_rule_could_misread_says_the_right_thing(column, phrase):
    """A description that parses the name wrongly is worse than none at all."""
    text = column_docs.describe(column)
    assert text != column_docs.UNKNOWN, f"{column} lost its description"
    assert phrase in text, f"{column}: {text}"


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


# --------------------------------------------------------------------------- #
# The species guard can only work while its table lists match the writers
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def species_tables(tmp_path_factory):
    """Every table that writes per-species columns, for a two-species run."""
    import pandas as pd

    import oligomer_analysis as oa
    from oligomer_analysis.compare import summarize_cache
    from oligomer_analysis.predictors import segment_timeseries

    work = tmp_path_factory.mktemp("species_tables")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "manual" / "scripts"))
    import make_demo_system

    make_demo_system.build(work)
    subprocess.run(
        [sys.executable, "-m", "oligomer_analysis", "precompute", "--traj", str(work / "demo_mixture.gro"),
         "--cutoff", "6.5", "--intra-exclude", "0", "--species", "A:8x12,B:4x6", "-o", str(work / "m.npz")],
        check=True, capture_output=True,
    )
    cache = oa.load_cache(str(work / "m.npz"))
    smap = oa.species.SpeciesMap.from_cache(cache)
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2, species_map=smap)
    return smap.names, {
        "species": list(oa.species.composition_timeseries(cache, smap).columns),
        "partition": list(oa.species.partition_coefficients(cache, smap, inter_thresh=1,
                                                            min_size=2).columns),
        "compare": list(pd.DataFrame([summarize_cache(cache, species_spec="A:8x12,B:4x6")]).columns),
        "lineages": list(oa.lineage_summary_dataframe(result).columns),
        "roots": list(oa.lineage.directed_fates(result).columns),
        "segment_states": list(segment_timeseries(cache, result, inter_thresh=1,
                                                  smallworld_min_size=3).columns),
    }


def test_the_guard_knows_every_species_column_each_table_writes(species_tables):
    from oligomer_analysis.species import species_columns

    names, tables = species_tables
    for table, columns in tables.items():
        predicted = set(species_columns(names, table))
        written = {c for c in columns if any(n in c for n in names)}
        assert predicted == written, (
            f"{table}: the guard predicts {sorted(predicted - written)} that are not written and "
            f"misses {sorted(written - predicted)}"
        )


def test_the_guard_knows_every_measurement_each_table_writes(species_tables):
    """Otherwise a species named after one of them overwrites it unseen."""
    from oligomer_analysis.species import _FIXED_COLUMNS_BY_TABLE, species_columns

    names, tables = species_tables
    for table, columns in tables.items():
        generated = set(species_columns(names, table))
        fixed = {c for c in columns if c not in generated}
        listed = set(_FIXED_COLUMNS_BY_TABLE.get(table, ()))
        assert fixed <= listed, f"{table}: not protected from a species named {sorted(fixed - listed)}"


def test_a_species_named_after_a_measurement_of_any_table_is_refused(species_tables):
    from oligomer_analysis.species import _FIXED_COLUMNS_BY_TABLE, _SPECIES_COLUMNS_BY_TABLE
    from oligomer_analysis.species import parse_species_spec

    for table, patterns in _SPECIES_COLUMNS_BY_TABLE.items():
        for column in _FIXED_COLUMNS_BY_TABLE.get(table, ()):
            for pattern in patterns:
                prefix, _, suffix = pattern.partition("{s}")
                if not column.startswith(prefix) or not column.endswith(suffix):
                    continue
                name = column[len(prefix):len(column) - len(suffix) or None]
                if not name:
                    continue
                with pytest.raises(ValueError, match="cannot be told apart"):
                    parse_species_spec(f"{name}:1x1,zz:1x1")

