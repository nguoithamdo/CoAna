# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""3.10.2: the two contact rules are not nested, and the MDAnalysis engine
refuses settings that only CoAnaPure implements instead of ignoring them."""
from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from oligomer_analysis import PrecomputeConfig, load_cache
from oligomer_analysis.coanapure import precompute_cache_pure


def _centre_only_pdb(tmp_path, name="centre_only.pdb"):
    """Two 2-atom chains whose residue centres are 6.4 A apart while their
    closest atoms are 7.03 A apart (the geometry of a centre-only contact)."""
    chains = (("A", ((47.0, 50.0, 50.0), (53.0, 50.0, 50.0))),
              ("B", ((49.9, 56.4, 50.0), (50.1, 56.4, 50.0))))
    lines = ["CRYST1  100.000  100.000  100.000  90.00  90.00  90.00 P 1           1"]
    serial = 0
    for chain, atoms in chains:
        for x, y, z in atoms:
            serial += 1
            lines.append(
                "ATOM  {:5d} {:<4s} {:>3s} {:1s}{:4d}    "
                "{:8.3f}{:8.3f}{:8.3f}  1.00  0.00".format(serial, "BB", "ALA", chain, 1, x, y, z))
        lines.append("TER")
    lines.append("END")
    path = Path(tmp_path) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _cfg(pdb, **kw):
    return PrecomputeConfig(topology_file=None, traj_file=str(pdb), frames=[0], cutoff_contact=6.5,
                            intra_exclude=2, segment_mode="atom_blocks", atoms_per_monomer=2,
                            n_monomers=2, **kw)


@pytest.mark.parametrize("mode,expect_contact", [("residue_cog", True), ("min_atom", False)])
def test_a_centre_contact_need_not_be_an_atom_contact(tmp_path, mode, expect_contact):
    """With test_contact_mode_changes_what_counts_as_a_contact (the opposite
    case), this shows that neither rule's contact set contains the other."""
    pdb = _centre_only_pdb(tmp_path)
    out = tmp_path / f"{mode}.npz"
    precompute_cache_pure(_cfg(pdb, contact_mode=mode), str(out), verbose=False)
    contacts = int(np.asarray(load_cache(str(out)).cmaps[0])[0, 1])
    assert (contacts > 0) is expect_contact, (mode, contacts)


@pytest.mark.parametrize("setting", [
    {"contact_mode": "min_atom"},
    {"selection": "resname ALA"},
    {"species_spec": "A:2x2"},
    {"contact_classes": True},
    {"hotspot_blocks": 1},
])
def test_mdanalysis_engine_refuses_coanapure_only_settings(tmp_path, setting):
    pytest.importorskip("MDAnalysis")
    from oligomer_analysis.precompute import precompute_cache

    pdb = _centre_only_pdb(tmp_path)
    with pytest.raises(ValueError, match="precompute_cache_pure"):
        precompute_cache(_cfg(pdb, n_jobs=1, chunk_size=1, **setting), str(tmp_path / "x.npz"))
    assert not (tmp_path / "x.npz").exists()


@pytest.mark.parametrize("selection", [None, "all", " ALL "])
def test_mdanalysis_engine_accepts_a_whole_system_selection(tmp_path, selection):
    """CoAnaPure reads 'all' as no selection, so the guard must not refuse it."""
    pytest.importorskip("MDAnalysis")
    from oligomer_analysis.precompute import precompute_cache

    pdb = _centre_only_pdb(tmp_path)
    out = tmp_path / "all.npz"
    precompute_cache(_cfg(pdb, n_jobs=1, chunk_size=1, selection=selection), str(out))
    assert int(np.asarray(load_cache(str(out)).cmaps[0])[0, 1]) > 0


def test_mdanalysis_engine_records_its_contact_rule(tmp_path):
    pytest.importorskip("MDAnalysis")
    from oligomer_analysis.precompute import precompute_cache

    pdb = _centre_only_pdb(tmp_path)
    out = tmp_path / "mda.npz"
    precompute_cache(_cfg(pdb, n_jobs=1, chunk_size=1), str(out))
    cache = load_cache(str(out))
    assert cache.meta.get("contact_mode") == "residue_cog"
    assert cache.meta.get("engine") == "mdanalysis"
    # same residue-centre contact as CoAnaPure on this geometry
    assert int(np.asarray(cache.cmaps[0])[0, 1]) > 0


def test_package_prints_only_ascii():
    """A redirected stdout on Windows uses cp1252, which cannot encode glyphs
    such as a check mark: 3.10.1's MDAnalysis engine crashed after saving."""
    import pathlib
    import re
    import oligomer_analysis

    root = pathlib.Path(oligomer_analysis.__file__).parent
    bad = []
    for p in root.rglob("*.py"):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bprint\(", line) and any(ord(c) > 127 for c in line):
                bad.append(f"{p.relative_to(root)}:{i}")
    assert not bad, bad


@pytest.mark.parametrize("selection", ["", "   "])
def test_mdanalysis_engine_refuses_a_blank_selection(tmp_path, selection):
    pytest.importorskip("MDAnalysis")
    from oligomer_analysis.precompute import precompute_cache

    pdb = _centre_only_pdb(tmp_path)
    with pytest.raises(ValueError, match="empty selection"):
        precompute_cache(_cfg(pdb, n_jobs=1, chunk_size=1, selection=selection), str(tmp_path / "x.npz"))


@pytest.mark.parametrize("name", ["cp1252.npz", "\u03b1_syn.npz"])
def test_mdanalysis_engine_runs_with_a_cp1252_stdout(tmp_path, monkeypatch, name):
    """A console or redirected file on Windows encodes with cp1252, which has
    no check mark and no Greek letters."""
    pytest.importorskip("MDAnalysis")
    import io
    import sys
    from oligomer_analysis.precompute import precompute_cache

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    pdb = _centre_only_pdb(tmp_path)
    out = tmp_path / name
    precompute_cache(_cfg(pdb, n_jobs=1, chunk_size=1), str(out))
    stream.flush()
    assert out.exists()


def test_cli_reports_a_non_ascii_file_name_on_a_cp1252_console(tmp_path, monkeypatch):
    import io
    import sys
    from oligomer_analysis.cli import main

    pdb = _centre_only_pdb(tmp_path)
    cache = tmp_path / "c.npz"
    precompute_cache_pure(_cfg(pdb), str(cache), verbose=False)
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    out = tmp_path / "\u03b1_lineages.csv"
    assert main(["lineage", str(cache), "-o", str(out)]) == 0
    stream.flush()
    assert out.exists()
    assert b"\\u03b1" in stream.buffer.getvalue()


@pytest.mark.parametrize("name", ["pure.npz", "\u03b1_syn.npz"])
def test_coanapure_verbose_runs_with_a_cp1252_stdout(tmp_path, monkeypatch, name):
    import io
    import sys

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    pdb = _centre_only_pdb(tmp_path)
    out = tmp_path / name
    precompute_cache_pure(_cfg(pdb), str(out), verbose=True)
    stream.flush()
    assert out.exists()
    assert b"Saved stats:" in stream.buffer.getvalue()


@pytest.mark.parametrize("engine", ["pure", "mdanalysis"])
@pytest.mark.parametrize("folder", ["old.npz-dir", "\u0141\u00f3d\u017a"])
def test_reported_stats_file_is_the_written_one(tmp_path, capsys, engine, folder):
    from oligomer_analysis._display import printable

    d = tmp_path / folder
    d.mkdir()
    pdb = _centre_only_pdb(tmp_path)
    out = d / "x.npz"
    if engine == "pure":
        precompute_cache_pure(_cfg(pdb), str(out), verbose=True)
    else:
        pytest.importorskip("MDAnalysis")
        from oligomer_analysis.precompute import precompute_cache

        precompute_cache(_cfg(pdb, n_jobs=1, chunk_size=1), str(out))
    printed = capsys.readouterr().out
    expected = d / "x_contact_stats.csv"
    assert expected.is_file()
    assert f"Saved stats: {printable(expected)}" in printed
    assert f"Saved cache: {printable(out)}" in printed


def test_display_helpers_follow_numpy_and_save_cache():
    from oligomer_analysis._display import cache_file_path, contact_stats_path, printable

    assert cache_file_path("a/b") == Path("a/b.npz")
    assert cache_file_path("x.npz/") == Path("x.npz")
    assert cache_file_path("old.npz-dir/") == Path("old.npz-dir.npz")
    assert contact_stats_path("old.npz-dir/x.npz") == Path("old.npz-dir/x_contact_stats.csv")
    assert printable("\u03b1_syn.npz") == "\\u03b1_syn.npz"


@pytest.mark.parametrize("parallel,n_jobs", [("thread", 1), ("process", 2)])
@pytest.mark.parametrize("traj", ["\u03b1_syn.pdb", "\u03b1 dir/syn.pdb"])
def test_coanapure_reports_a_non_ascii_trajectory_on_cp1252(tmp_path, monkeypatch, traj, parallel, n_jobs):
    import io
    import sys

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    pdb = _centre_only_pdb(tmp_path, traj)
    out = tmp_path / "\u03b2.npz"
    precompute_cache_pure(_cfg(pdb, n_jobs=n_jobs), str(out), verbose=True, parallel=parallel)
    stream.flush()
    assert out.exists()
    assert b"\\u03b1" in stream.buffer.getvalue()


def test_cli_escapes_file_names_on_a_stream_without_reconfigure(tmp_path, monkeypatch):
    """No stream setting is involved: the names are escaped in the message."""
    import codecs
    import io
    import sys
    from oligomer_analysis.cli import main

    pdb = _centre_only_pdb(tmp_path)
    cache = tmp_path / "\u03b1.npz"
    precompute_cache_pure(_cfg(pdb), str(cache), verbose=False)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", codecs.getwriter("cp1252")(raw, errors="strict"))
    out = tmp_path / "\u03b1_lineages.csv"
    assert main(["lineage", str(cache), "-o", str(out)]) == 0
    assert out.exists()
    assert b"\\u03b1" in raw.getvalue()


@pytest.mark.parametrize("command", [["info"], ["species"], ["lineage"]])
def test_cli_species_commands_on_a_strict_stream_without_reconfigure(tmp_path, monkeypatch, command):
    import codecs
    import io
    import sys
    from oligomer_analysis.cli import main

    pdb = _centre_only_pdb(tmp_path)
    cache = tmp_path / "c.npz"
    cfg = PrecomputeConfig(topology_file=None, traj_file=str(pdb), frames=[0], cutoff_contact=6.5,
                           intra_exclude=2, species_spec="\u03b1:2x2")
    precompute_cache_pure(cfg, str(cache), verbose=False)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", codecs.getwriter("cp1252")(raw, errors="strict"))
    monkeypatch.chdir(tmp_path)
    assert main([command[0], str(cache)] + command[1:]) == 0
    assert b"\\u03b1" in raw.getvalue()


def test_console_main_writes_a_table_with_a_greek_species_on_cp1252(tmp_path, monkeypatch):
    """Tables are the console's job: console_main makes a cp1252 console escape
    the species name in the partition table instead of stopping."""
    import io
    import sys
    from oligomer_analysis import cli

    pdb = _centre_only_pdb(tmp_path)
    cache = tmp_path / "c.npz"
    cfg = PrecomputeConfig(topology_file=None, traj_file=str(pdb), frames=[0], cutoff_contact=6.5,
                           intra_exclude=2, species_spec="\u03b1:2x2")
    precompute_cache_pure(cfg, str(cache), verbose=False)
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "argv", ["coana", "partition", str(cache)])
    monkeypatch.chdir(tmp_path)
    assert cli.console_main() == 0
    stream.flush()
    assert b"\\u03b1" in stream.buffer.getvalue()


def test_cli_escapes_names_even_on_a_utf8_stream(tmp_path, monkeypatch):
    import io
    import sys
    from oligomer_analysis.cli import main

    pdb = _centre_only_pdb(tmp_path)
    cache = tmp_path / "\u03b1.npz"
    cfg = PrecomputeConfig(topology_file=None, traj_file=str(pdb), frames=[0], cutoff_contact=6.5,
                           intra_exclude=2, species_spec="\u03b1:2x2")
    precompute_cache_pure(cfg, str(cache), verbose=False)
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", stream)
    assert main(["info", str(cache)]) == 0
    stream.flush()
    text = stream.buffer.getvalue()
    assert b"cache: " + str(cache).replace("\u03b1", "\\u03b1").encode() in text
    assert b"species: \\u03b1:" in text
    assert "\u03b1".encode("utf-8") not in text


@pytest.mark.parametrize("argv,exits", [(["version"], False), (["--help"], True), (["no-such-command"], True)])
def test_main_leaves_the_callers_streams_alone(monkeypatch, argv, exits):
    import io
    import sys
    from oligomer_analysis.cli import main

    shared = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", shared)
    monkeypatch.setattr(sys, "stderr", shared)
    if exits:
        with pytest.raises(SystemExit):
            main(argv)
    else:
        assert main(argv) == 0
    assert sys.stdout is shared and sys.stderr is shared
    assert shared.errors == "strict"


def test_console_main_escapes_what_its_console_cannot_encode(tmp_path, monkeypatch):
    import io
    import sys
    from oligomer_analysis import cli

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "argv", ["coana", "version"])
    monkeypatch.setattr(cli, "main", lambda: print("\u03b1 \u2713") or 0)
    assert cli.console_main() == 0
    stream.flush()
    assert stream.errors == "backslashreplace"
    assert b"\\u03b1 \\u2713" in stream.buffer.getvalue()


def test_console_main_escapes_its_error_stream_too(monkeypatch):
    import io
    import sys
    from oligomer_analysis import cli

    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    err = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.setattr(sys, "argv", ["coana", "\u03b1_bad"])
    with pytest.raises(SystemExit) as exc:
        cli.console_main()
    assert exc.value.code == 2
    err.flush()
    assert err.errors == "backslashreplace"
    assert b"\\u03b1_bad" in err.buffer.getvalue()


def test_checkpoint_mismatch_is_reported_as_such_on_cp1252(tmp_path, monkeypatch):
    import io
    import sys

    pdb = _centre_only_pdb(tmp_path)
    out = tmp_path / "\u03b1.npz"
    ckpt = Path(str(out) + ".checkpoint.npz")
    np.savez(ckpt, fingerprint=np.array("not this run", dtype=object))
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    precompute_cache_pure(_cfg(pdb), str(out), verbose=True, resume=True)
    stream.flush()
    text = stream.buffer.getvalue()
    assert b"configuration changed" in text
    assert b"codec can't encode" not in text
    assert out.exists()


@pytest.mark.parametrize("extra", [["--regions", "R1:1-1"]])
def test_hotspots_header_on_a_strict_stream_without_reconfigure(tmp_path, monkeypatch, extra):
    """Messages are escaped; tables (the default block table names species) are
    the console's job, so the region mode is the one a strict stream can run."""
    import codecs
    import io
    import sys
    from oligomer_analysis.cli import main

    pdb = _centre_only_pdb(tmp_path)
    cache = tmp_path / "h.npz"
    cfg = PrecomputeConfig(topology_file=None, traj_file=str(pdb), frames=[0], cutoff_contact=6.5,
                           intra_exclude=2, species_spec="\u03b1:2x1,\u03b2:2x1", hotspot_blocks=1)
    precompute_cache_pure(cfg, str(cache), verbose=False)
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", codecs.getwriter("cp1252")(raw, errors="strict"))
    main(["hotspots", str(cache)] + extra)
    assert b"pair  : \\u03b1 - \\u03b2" in raw.getvalue()


def test_console_main_runs_without_standard_streams(monkeypatch):
    import sys
    from oligomer_analysis import cli

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "argv", ["coana", "version"])
    assert cli.console_main() == 0


def test_the_coana_command_uses_console_main():
    root = Path(__file__).resolve().parents[1]
    toml = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'coana = "oligomer_analysis.cli:console_main"' in toml
    assert "console_main" in (root / "oligomer_analysis" / "__main__.py").read_text(encoding="utf-8")


def test_cluster_transition_matrix_needs_a_shared_chain():
    from oligomer_analysis.graph_tools import build_cluster_transition_matrix

    frames = [[frozenset({0, 1}), frozenset({2, 3})], [frozenset({4, 5})]]
    T = build_cluster_transition_matrix(frames, min_size=2)
    assert T[2, 0] == 2 and T[2, 2] == 0
    frames = [[frozenset({0, 1}), frozenset({2, 3})], [frozenset({1, 2})]]
    T = build_cluster_transition_matrix(frames, min_size=2)
    assert T[2, 2] == 2 and T[2, 0] == 0
