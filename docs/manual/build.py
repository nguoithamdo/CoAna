# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Build the CoAna manual: run every example, then assemble the PDF.

Nothing in the manual is typed by hand. This script

1. builds the demo systems (``scripts/make_demo_system.py``),
2. runs every command of the recipe below and captures its real output,
3. draws the figure gallery from those runs,
4. generates the command reference from the CLI itself, the Python reference
   from the docstrings, and the output-column tables from the files produced,
5. fills the placeholders in ``chapters/*.md`` and writes ``manual.md``,
6. renders ``CoAna_manual.pdf`` with pandoc and XeLaTeX.

Usage::

    python docs/manual/build.py                     # demo systems only
    python docs/manual/build.py --alpha-syn CACHE    # also the real-run chapter
    python docs/manual/build.py --no-pdf             # Markdown only

A command that fails stops the build: a manual must not show output that the
reader cannot reproduce.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CHAPTERS = HERE / "chapters"
PLACEHOLDER = re.compile(r"\{\{\s*(run|file|figure|include|value)\s*:\s*([^}]+?)\s*\}\}")

# The manual's figures are drawn at these widths (inches), matching the house style.
FIG_DPI = 300


# --------------------------------------------------------------------------- #
# running the examples
# --------------------------------------------------------------------------- #

class Runner:
    """Runs the manual's commands and remembers what they printed."""

    def __init__(self, work: Path, python: str) -> None:
        self.work = work
        self.python = python
        # When this build began, so the column reference can tell the tables it
        # wrote from any left behind by an earlier --keep build.
        self.started = time.time()
        self.out = work / "out"
        self.data = work / "data"
        self.figures = work / "figures"
        for d in (self.out, self.data, self.figures):
            d.mkdir(parents=True, exist_ok=True)
        self.records: Dict[str, dict] = {}
        # Which file each step wrote, recorded as it runs. Deciding by
        # modification time instead let a clock difference or a coarse
        # filesystem timestamp drop a table the build had just produced, or
        # describe a stale one as current.
        self.produced: Dict[Path, str] = {}
        self.values: Dict[str, str] = {}

    # the path the manual shows instead of the build directory
    def shown(self, path) -> str:
        """Rewrite a build path as the relative path a reader would type.

        The manual must not print where it happened to be built: that is both
        noise and somebody's home directory.
        """
        text = str(path)
        # Only the build paths are rewritten, and each is matched in every
        # spelling it can take: as written, with forward slashes, and with the
        # separators doubled as a Python repr shows them. A blanket
        # backslash-to-slash pass would also rewrite "n // 2" and "\n".
        for real, pretty in ((self.data, "data/"), (self.out, "out/"),
                             (self.figures, "figures/"), (self.work, "")):
            raw = str(real)
            for sep, form in ((os.sep, raw), ("/", raw.replace("\\", "/")),
                              ("\\\\", raw.replace("\\", "\\\\"))):
                for prefix in (form + sep, form):
                    if not prefix:
                        continue
                    # Windows paths are case-insensitive, so the comparison is too.
                    out, low, low_prefix, i = [], text.lower(), prefix.lower(), 0
                    while True:
                        j = low.find(low_prefix, i)
                        if j < 0:
                            out.append(text[i:])
                            break
                        out.append(text[i:j])
                        out.append(pretty if prefix.endswith(sep) or not pretty else pretty.rstrip("/"))
                        i = j + len(prefix)
                    text = "".join(out)
        # The prefix is gone, but a path under it still reads "graphs\\x.gexf".
        # Only what follows one of the rewritten prefixes is touched.
        for pretty in ("data/", "out/", "figures/"):
            start = 0
            while True:
                j = text.find(pretty, start)
                if j < 0:
                    break
                k = j + len(pretty)
                while k < len(text) and (text[k].isalnum() or text[k] in "_-./\\"):
                    k += 1
                text = text[:j] + text[j:k].replace("\\", "/") + text[k:]
                start = k
        return text

    def env(self) -> Dict[str, str]:
        """The environment every example runs in.

        ``REPO`` comes first on the path so the manual documents the code in
        this checkout, not an older wheel that happens to be installed.
        """
        existing = os.environ.get("PYTHONPATH", "")
        return {**os.environ,
                "PYTHONPATH": str(REPO) + (os.pathsep + existing if existing else ""),
                "PYTHONIOENCODING": "utf-8",
                "MPLBACKEND": "Agg"}

    def _tables(self) -> Dict[Path, tuple]:
        """Every table under ``out``, with enough of it to notice a rewrite.

        Size and modification time alone miss a --keep rebuild that writes the
        same number of bytes inside one timestamp tick, and the table then
        vanishes from the column reference. The contents decide instead; these
        files are small.
        """
        import hashlib

        found: Dict[Path, tuple] = {}
        for path in self.out.rglob("*"):
            if path.is_file() and path.suffix.lower() in (".csv", ".tsv"):
                st = path.stat()
                digest = hashlib.md5(path.read_bytes()).hexdigest() if st.st_size < (64 << 20) else ""
                found[path] = (st.st_size, digest)
        return found

    def _record_products(self, name: str, before: Dict[Path, tuple], started_ns: int) -> None:
        """Attribute to ``name`` every table it wrote, however it wrote it.

        Three signals, because no one of them holds in every case. The file is
        new, or its contents changed, or it was written after the step began.
        Contents alone miss a --keep rebuild, where the commands are
        deterministic and write the same bytes again, and the column reference
        then came out empty; timestamps alone miss a rewrite inside one tick of
        a coarse clock. A table keeps the first step that wrote it.
        """
        for path, stamp in self._tables().items():
            if path in self.produced:
                continue
            written = before.get(path) != stamp
            if not written:
                try:
                    written = path.stat().st_mtime_ns >= started_ns
                except OSError:
                    written = False
            if written:
                self.produced[path] = name

    def coana(self, name: str, args: Sequence[str], *, timeout: int = 1800,
              expect: Sequence[int] = (0,)) -> dict:
        """Run ``coana <args>`` and record the command line and its output.

        ``expect`` lists the exit codes the manual's text accounts for: a command
        such as ``converged`` reports "not converged" with status 1 on purpose.
        """
        argv = [self.python, "-m", "oligomer_analysis", *[str(a) for a in args]]
        started_ns, before = time.time_ns(), self._tables()
        start = time.time()
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                              cwd=str(self.work), env=self.env())
        seconds = time.time() - start
        if proc.returncode not in tuple(expect):
            raise RuntimeError(f"{name}: coana exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
        shown_cmd = "coana " + " ".join(self.shown(a) for a in args)
        record = {"command": shown_cmd, "exit": int(proc.returncode),
                  "stdout": self.shown(proc.stdout.replace("\r\n", "\n").rstrip()),
                  "stderr": self.shown(proc.stderr.replace("\r\n", "\n").rstrip()),
                  "seconds": round(seconds, 1)}
        self.records[name] = record
        self._record_products(name, before, started_ns)
        print(f"  {name}: {seconds:.1f} s", flush=True)
        return record

    def python_block(self, name: str, code: str, *, timeout: int = 1800) -> dict:
        """Run a Python snippet and record the snippet with its output."""
        script = self.work / f"_snippet_{name}.py"
        script.write_text(textwrap.dedent(code).strip() + "\n", encoding="utf-8")
        started_ns, before = time.time_ns(), self._tables()
        proc = subprocess.run([self.python, str(script)], capture_output=True, text=True, timeout=timeout,
                              cwd=str(self.work), env=self.env())
        if proc.returncode != 0:
            raise RuntimeError(f"{name}: python exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
        record = {"command": None, "code": self.shown(textwrap.dedent(code).strip()),
                  "stdout": self.shown(proc.stdout.replace("\r\n", "\n").rstrip()),
                  "stderr": self.shown(proc.stderr.replace("\r\n", "\n").rstrip()),
                  "seconds": 0.0}
        self.records[name] = record
        self._record_products(name, before, started_ns)
        print(f"  {name}: python ok", flush=True)
        return record


# --------------------------------------------------------------------------- #
# the recipe: every example in the manual
# --------------------------------------------------------------------------- #

def run_examples(run: Runner, alpha_syn: Optional[Path]) -> None:
    sys.path.insert(0, str(HERE / "scripts"))
    import make_demo_system

    info = make_demo_system.build(run.data)
    run.values["demo_growth_chains"] = str(info["growth"]["n_chains"])
    run.values["demo_growth_frames"] = str(info["growth"]["frames"])
    run.values["demo_mixture_frames"] = str(info["mixture"]["frames"])
    growth_gro = run.data / "demo_growth.gro"
    mixture_gro = run.data / "demo_mixture.gro"
    cache = run.out / "growth.npz"
    mixture_cache = run.out / "mixture.npz"

    # --- Stage A: contacts -------------------------------------------------- #
    run.coana("precompute", ["precompute", "--traj", growth_gro, "--frames", "all", "--cutoff", "6.5",
                             "--intra-exclude", "0", "--segment-mode", "atom_blocks",
                             "--atoms-per-monomer", "8", "--n-monomers", "16", "-o", cache])
    run.coana("info", ["info", cache])

    # --- Stage B: lineages and fates ---------------------------------------- #
    run.coana("lineage", ["lineage", cache, "--inter-thresh", "1", "--min-size", "6", "--min-duration", "3",
                          "-o", run.out / "lineages.csv"])
    run.coana("features", ["features", cache, "--inter-thresh", "1", "--min-size", "6", "--min-duration", "3",
                           "-o", run.out / "segment_features.csv",
                           "--per-lineage", run.out / "lineage_features.csv",
                           "--timeseries", run.out / "segment_series.csv",
                           "--routes", run.out / "root_routes.csv"])
    run.coana("survival", ["survival", cache, "--inter-thresh", "1", "--min-size", "6", "--min-duration", "3",
                           "--dt", "0.5", "--time-unit", "ns", "-o", run.out / "survival_table.csv",
                           "--lifetimes", run.out / "lifetimes.csv", "--rates", run.out / "per_size_rates.csv",
                           "--target", run.out / "time_to_target.csv"])
    run.coana("export", ["export", cache, "--what", "both", "--inter-thresh", "1", "--min-size", "6",
                         "--min-duration", "3", "--out-dir", run.out / "graphs"])
    # status 1 means "not a steady state", which is what this demo shows
    run.coana("converged", ["converged", cache, "--all"], timeout=600, expect=(0, 1))

    # --- the two-species system --------------------------------------------- #
    species_spec = "A:8x12,B:4x6"
    run.coana("precompute_mixture",
              ["precompute", "--traj", mixture_gro, "--frames", "all", "--cutoff", "6.5",
               "--intra-exclude", "0", "--species", species_spec,
               "--contact-classes", "--hotspot-blocks", "4", "-o", mixture_cache])
    run.coana("species", ["species", mixture_cache, "--inter-thresh", "1", "--min-size", "2",
                          "-o", run.out / "species.csv"])
    run.coana("partition", ["partition", mixture_cache, "--inter-thresh", "1",
                            "-o", run.out / "partition.csv"])
    run.coana("chemistry", ["chemistry", mixture_cache, "-o", run.out / "chemistry.csv",
                            "--per-lineage", run.out / "chemistry_per_lineage.csv"])
    run.coana("hotspots", ["hotspots", mixture_cache, "--species-a", "A", "--species-b", "B",
                           "-o", run.out / "hotspots.csv"])
    run.coana("mechanism", ["mechanism", mixture_cache, "--guest", "B", "--commit-size", "6",
                            "--inter-thresh", "1", "-o", run.out / "mechanism.csv"])

    # --- comparing runs ------------------------------------------------------ #
    run.coana("compare_roots", ["compare-roots", cache, "--other", cache, "--inter-thresh", "1",
                                "--min-size", "6", "--min-duration", "3",
                                "-o", run.out / "root_match.csv"])
    run.coana("compare", ["compare", cache, mixture_cache, "--skip-errors", "-o", run.out / "runs.csv"])

    # --- the deliverables ---------------------------------------------------- #
    run.coana("report", ["report", cache, "-o", run.out / "growth_report.html", "--inter-thresh", "1",
                         "--min-size", "6", "--min-duration", "3", "--time-per-frame", "0.5",
                         "--time-unit", "ns"])
    run.coana("timeline", ["timeline", cache, "-o", run.out / "growth_timeline.html",
                           "--inter-thresh", "1", "--min-size", "6", "--min-duration", "3"])
    run.coana("citations", ["citations"])
    run.coana("version", ["version"])

    # --- the figure gallery --------------------------------------------------- #
    # Numbers the text quotes come from the run that produced them, never from a
    # memory of an earlier build.
    built = re.search(r"built\s*:\s*(\d+) lineages, (\d+) segments, (\d+) events",
                      run.records["lineage"]["stdout"])
    roots = re.search(r"^\s*all\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", run.records["lineage"]["stdout"], re.M)
    if not built or not roots:
        raise RuntimeError("the lineage command did not print the counts the manual quotes:\n"
                           + run.records["lineage"]["stdout"])
    run.values["demo_lineages"] = built.group(1)
    run.values["demo_segments"] = built.group(2)
    run.values["demo_events"] = built.group(3)
    run.values["demo_roots"] = roots.group(1)
    run.values["demo_roots_on"] = roots.group(2)
    run.values["demo_roots_off"] = roots.group(3)

    # --- does the answer depend on the rule? ---------------------------------- #
    stride_gro = run.data / "demo_growth.gro"
    stride_cache = run.out / "growth_stride5.npz"
    run.coana("lineage_thresh", ["lineage", cache, "--inter-thresh", "4", "--min-size", "6",
                                 "--min-duration", "3"])
    run.coana("compare_roots_thresh", ["compare-roots", cache, "--other", cache, "--inter-thresh", "1",
                                       "--other-inter-thresh", "4", "--min-size", "6", "--min-duration", "3",
                                       "-o", run.out / "root_match_thresh.csv"])
    run.coana("subset_stride", ["precompute", "--traj", stride_gro, "--frames", "0:40:5", "--cutoff", "6.5",
                                "--intra-exclude", "0", "--segment-mode", "atom_blocks",
                                "--atoms-per-monomer", "8", "--n-monomers", "16", "-o", stride_cache])
    run.coana("lineage_stride", ["lineage", stride_cache, "--inter-thresh", "1", "--min-size", "6",
                                 "--min-duration", "1"])
    run.coana("compare_roots_stride", ["compare-roots", cache, "--stride", "5",
                                       "--inter-thresh", "1", "--min-size", "6", "--min-duration", "3",
                                       "--other-min-duration", "1",
                                       "-o", run.out / "root_match_stride.csv"])
    run.coana("lineage_target", ["lineage", cache, "--inter-thresh", "1", "--min-size", "10",
                                 "--min-duration", "5"])

    # --- the Python interface ------------------------------------------------ #
    run.python_block("api_basics", f"""
        import oligomer_analysis as oa

        cache = oa.load_cache({str(cache)!r})
        result = oa.build_lineages_from_cache(
            cache, inter_thresh=1, cluster_min_size=2,
            target_config=oa.TargetStateConfig(min_size=6, min_duration=3, min_contribution=0.7),
        )
        print("segments:", len(result.segments))
        print("lineages:", len(result.lineages))
        print("events   :", len(result.events))
        for lineage in result.lineages:
            print(f"  {{lineage.lineage_id}}: {{lineage.class_label}}, "
                  f"{{len(lineage.segment_ids)}} segments, "
                  f"contribution {{lineage.contribution_score:.2f}}")
    """)

    run.python_block("api_figure", f"""
        import matplotlib
        matplotlib.use("Agg")

        import oligomer_analysis as oa

        cache = oa.load_cache({str(cache)!r})
        result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)

        # one calibration for every figure of a study: physical time, size axis
        style = oa.PlotCalibration(time_per_frame=0.5, time_unit="ns", max_oligomer_size=16)

        fig, ax = oa.plot_lineage_fate(result, calibration=style, show_legend=True)
        print("layout problems:", oa.audit_figure(fig) or "none")
        written = oa.save_figure(fig, {str(run.figures / 'api_fate')!r}, formats=("pdf", "png"))
        print("wrote", ", ".join(p.name for p in written))
    """)

    # --- the figure gallery --------------------------------------------------- #
    gallery(run, cache, alpha_syn)


#: Time per analysed frame of the real cache given with --alpha-syn, in ns. It
#: cannot be read from a cache, which stores frame numbers only, so it is stated
#: here and printed in the caption it produces.
ALPHA_SYN_NS_PER_FRAME = 1.0


def gallery(run: Runner, cache: Path, alpha_syn: Optional[Path]) -> None:
    """Draw one example of every figure CoAna makes."""
    script = HERE / "scripts" / "make_gallery.py"
    argv = [run.python, str(script), str(cache), str(run.figures), "--dpi", str(FIG_DPI)]
    if alpha_syn is not None:
        argv += ["--alpha-syn", str(alpha_syn.resolve()),
                 "--real-time-per-frame", str(ALPHA_SYN_NS_PER_FRAME), "--real-time-unit", "ns"]
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=str(run.work), env=run.env())
    if proc.returncode != 0:
        raise RuntimeError(f"gallery failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "  gallery ok", flush=True)
    manifest = json.loads((run.figures / "gallery.json").read_text(encoding="utf-8"))
    kinds = [k for k in manifest if not k.startswith("alpha_")]
    run.values["gallery_count"] = str(len(kinds))
    run.values["gallery_files"] = str(len(manifest))
    run.values.update({f"figure_caption_{k}": v["caption"] for k, v in manifest.items()})


# --------------------------------------------------------------------------- #
# generated reference chapters
# --------------------------------------------------------------------------- #

def _import_checkout():
    """Import the package from this checkout, whatever is installed.

    The reference chapters are generated in the build script's own process, so
    without this they would document an older wheel if one is installed.
    """
    if str(REPO) not in sys.path[:1]:
        sys.path.insert(0, str(REPO))
    import oligomer_analysis

    where = Path(oligomer_analysis.__file__).resolve().parent.parent
    if where != REPO.resolve():
        raise RuntimeError(f"the manual would document {where}, not this checkout ({REPO})")
    return oligomer_analysis


def cli_reference(run: Runner) -> str:
    """The command reference, taken from the CLI's own help."""
    _import_checkout()
    from oligomer_analysis import cli

    parser = cli._build_parser()
    sub = next(a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict))
    lines = ["Every command below is printed by `coana <command> --help`; this section is generated",
             "from the same definitions, so it cannot drift from the program.", ""]
    for name, p in sub.choices.items():
        lines.append(f"### `coana {name}`")
        lines.append("")
        # The help text below already opens with the description, so printing it
        # above as well said everything twice.
        text = p.format_help().replace("python -m oligomer_analysis", "coana")
        lines.append("```text")
        lines.append(text.rstrip())
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def real_run_figures(run: Runner) -> str:
    """The real-run gallery, or nothing when the build had no real run.

    The manual has to build from a clean checkout with no private data, so this
    section exists only when ``--alpha-syn`` gave it something to show.
    """
    names = [n for n in ("alpha_whole_system", "alpha_lineage_fate", "alpha_dashboard")
             if (run.figures / f"{n}.png").exists()]
    if not names:
        return ""
    facts = {}
    record = run.figures / "real_run.json"
    if record.exists():
        facts = json.loads(record.read_text(encoding="utf-8"))
    # Written from the cache the build was given. The sentence used to state 50
    # chains and 2 us whatever cache that was.
    described = (f"a coarse-grained run of {facts['n_chains']} chains spanning {facts['span_text']} "
                 f"({facts['n_frames']} analysed frames)" if facts else "a real coarse-grained run")
    lines = ["## Figures from a real run", "",
             f"The demo system is small on purpose. The figures below come from {described}, where "
             "there are enough oligomers for the drawing choices to matter.", ""]
    for name in names:
        lines += [render_figure(run, name), ""]
    return "\n".join(lines).rstrip()


def api_reference(run: Runner) -> str:
    """The Python reference, taken from the package's own docstrings."""
    _import_checkout()
    import inspect

    import oligomer_analysis as oa

    groups = [
        ("Reading and writing caches", ["load_cache", "precompute_cache", "subset_cache_by_frames",
                                        "subset_cache_by_indices"]),
        ("Lineages and fates", ["build_lineages_from_cache", "TargetStateConfig", "lineage_summary_dataframe",
                                "filter_lineages", "compare_root_fates", "directed_fates", "lineage_warnings"]),
        ("Per-oligomer records", ["build_feature_table", "build_commitment_feature_table",
                                  "compute_lineage_commitment_scores"]),
        ("Lifetimes", ["segment_lifetimes", "lifetime_survival", "survival_summary", "size_event_rates"]),
        ("Species and chemistry", ["species_bound_free", "partition_coefficients", "contact_class_summary",
                                   "residue_hotspot_matrix"]),
        ("Figures", ["PlotCalibration", "plot_whole_system_background", "plot_lineage_graph",
                     "plot_lineage_fate", "monitor_oligomer_label", "plot_oligomer_panel",
                     "draw_transition_graph_from_prob"]),
        ("Reports", ["generate_html_report", "generate_lineage_timeline"]),
    ]
    lines = ["Every entry is the object's own docstring. `import oligomer_analysis as oa` gives all of them.", ""]
    for title, names in groups:
        # A name that is no longer exported must stop the build: skipping it
        # silently once erased a whole section of this reference.
        missing = [n for n in names if not hasattr(oa, n)]
        if missing:
            raise AttributeError(
                f"the manual's API reference names {', '.join(missing)}, which oligomer_analysis "
                "does not export; update the list in build.py"
            )
        present = names
        lines.append(f"### {title}")
        lines.append("")
        for name in present:
            obj = getattr(oa, name)
            try:
                signature = str(inspect.signature(obj))
            except (TypeError, ValueError):
                signature = ""
            doc = inspect.getdoc(obj) or "(no docstring)"
            first = doc.split("\n\n")[0].strip()
            lines.append(f"**`{name}{signature}`**")
            lines.append("")
            lines.append(first)
            lines.append("")
    return "\n".join(lines)


def _species_of_run(run: "Runner") -> tuple:
    """The species names of the example's cache, so their columns are described."""
    try:
        from oligomer_analysis import load_cache

        cache = run.out / "mixture.npz"
        if not cache.exists():
            return ()
        # The cache knows its own names, in every metadata shape Stage A has
        # written. Reading the raw metadata here understood two shapes and not
        # the one the package actually stores, so the species descriptions were
        # never used in a normal build.
        return tuple(load_cache(str(cache)).species_names or ())
    except Exception as exc:                      # pragma: no cover - diagnostics
        print(f"  (could not read the species of {cache}: {exc})", flush=True)
        return ()


def columns_reference(run: Runner) -> str:
    """What every column of the produced tables means, read from the files."""
    _import_checkout()
    import pandas as pd

    from oligomer_analysis import column_docs

    # Only the tables this build's own commands wrote, recorded step by step as
    # they ran: a --keep build can hold a table from an earlier recipe, and a
    # timestamp is not evidence of who wrote a file.
    paths = sorted((p for p in run.produced if p.suffix.lower() == ".csv" and p.is_file()),
                   key=lambda p: (p.parent != run.out, str(p.relative_to(run.out))))
    if not paths:
        return "The example wrote no tables, so this reference is empty."
    species = _species_of_run(run)
    lines = [f"Every one of the {len(paths)} tables the manual's example wrote is below, with its columns read "
             "from the file itself: a column that is not listed here is not written by this version of the "
             "command that produced that table. A command run with other options can write other columns; "
             "`oligomer_analysis.column_docs.describe(\"<column>\")` describes any of them.", ""]
    if species:
        lines[0] += f" The example's species are {', '.join('`' + s + '`' for s in species)}."
    for path in paths:
        df = pd.read_csv(path)
        name = str(path.relative_to(run.out)).replace("\\", "/")
        table = column_docs.table_of_file(name)
        lines.append(f"### `{name}`")
        lines.append("")
        lines.append(f"{len(df)} rows, {len(df.columns)} columns.")
        lines.append("")
        lines.append("| Column | Meaning |")
        lines.append("|---|---|")
        for col in df.columns:
            lines.append(f"| `{col}` | {column_docs.describe(col, species=species, table=table)} |")
        lines.append("")
    return "\n".join(lines)


GENERATED: Dict[str, Callable[[Runner], str]] = {
    "real_run_figures": real_run_figures,
    "cli_reference": cli_reference,
    "api_reference": api_reference,
    "columns_reference": columns_reference,
}


# --------------------------------------------------------------------------- #
# assembling the manual
# --------------------------------------------------------------------------- #

def fill(text: str, run: Runner, generated: Dict[str, str]) -> str:
    def replace(match: re.Match) -> str:
        kind, arg = match.group(1), match.group(2).strip()
        if kind == "run":
            return render_run(run, arg)
        if kind == "file":
            return render_file(run, arg)
        if kind == "figure":
            return render_figure(run, arg)
        if kind == "include":
            if arg not in generated:
                raise KeyError(f"unknown generated section: {arg}")
            return generated[arg]
        if kind == "value":
            if arg not in run.values:
                raise KeyError(f"unknown value: {arg}")
            return run.values[arg]
        raise KeyError(kind)

    return PLACEHOLDER.sub(replace, text)


def render_run(run: Runner, spec: str) -> str:
    name, _, options = spec.partition("|")
    name = name.strip()
    if name not in run.records:
        raise KeyError(f"no recorded run called '{name}'")
    record = run.records[name]
    opts = {k.strip() for k in options.split(",") if k.strip()}
    head = int(next((o.split("=")[1] for o in opts if o.startswith("head=")), 0) or 0)
    out = record["stdout"]
    if head:
        kept = out.splitlines()[:head]
        if len(out.splitlines()) > head:
            kept.append(f"... ({len(out.splitlines()) - head} more lines)")
        out = "\n".join(kept)
    if record["command"] is None:
        block = ["```python", record["code"], "```"]
        if out and "quiet" not in opts:
            block += ["", "```text", out, "```"]
        return "\n".join(block)
    block = ["```console", "$ " + record["command"]]
    if out and "quiet" not in opts:
        block.append(out)
    block.append("```")
    return "\n".join(block)


def render_file(run: Runner, spec: str) -> str:
    path_text, _, options = spec.partition("|")
    path = (run.work / path_text.strip()).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    opts = {k.strip() for k in options.split(",") if k.strip()}
    head = int(next((o.split("=")[1] for o in opts if o.startswith("head=")), 0) or 0)
    text = run.shown(path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip())
    lines = text.splitlines()
    if head and len(lines) > head:
        lines = lines[:head] + [f"... ({len(lines) - head} more lines)"]
    if path.suffix == ".csv" and max((len(ln) for ln in lines), default=0) > _LINE_BUDGET:
        return _csv_as_table(path, run.shown(path), head, rewrite=run.shown)
    language = "csv" if path.suffix == ".csv" else "text"
    return "\n".join([f"`{run.shown(path)}`", "", f"```{language}", *lines, "```"])


#: How many characters of one line fit between the margins of the manual at its
#: monospaced size. A CSV wider than this is shown as a table instead.
_LINE_BUDGET = 86


def _short(value: str, width: int = 12) -> str:
    """A cell that fits: long decimals are rounded, long words are cut."""
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text if len(text) <= width else text[: width - 1] + "\u2026"
    if text.lstrip("-").isdigit():
        return text
    return f"{number:.4g}"


def _csv_as_table(path: Path, shown: str, head: int, rewrite=None) -> str:
    """A CSV too wide to print as text, as a table of the columns that fit.

    A code block of a 30-column survival table was typeset straight off the
    right-hand edge of the paper, taking its uncertainty and route columns with
    it. Every column is still described in the column reference; here the
    reader needs to see the shape of the file.
    """
    import csv as _csv

    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(_csv.reader(fh))
    if not rows:
        return f"`{shown}`\n\n```text\n(empty file)\n```"
    header, body = rows[0], rows[1:]
    wanted = body[: head or 4]

    def _cell(text: str) -> str:
        # The same rewriting a printed file gets: a cell may hold a path, and
        # the manual must not show where it was built. A pipe would end the
        # column it sits in, so it is escaped.
        if rewrite is not None:
            text = rewrite(text)
        return _short(text).replace("|", "\\|")

    cells = [[_cell(c) for c in row] for row in wanted]
    header = [str(h).replace("|", "\\|") for h in header]
    widths = [max(len(header[i]), *(len(r[i]) for r in cells)) if cells else len(header[i])
              for i in range(len(header))]
    keep, used = 0, 0
    for i, w in enumerate(widths):
        if used + w + 3 > _LINE_BUDGET and keep:
            break
        used += w + 3
        keep = i + 1
    kept = header[:keep]
    out = ["| " + " | ".join(kept) + " |", "|" + "|".join(["---"] * len(kept)) + "|"]
    for row in cells:
        out.append("| " + " | ".join(row[:keep]) + " |")
    note = [f"`{shown}`: {len(body)} rows, {len(header)} columns"]
    if keep < len(header):
        rest = ", ".join(f"`{c}`" for c in header[keep:])
        note.append(f", of which the first {keep} are shown. The others are {rest}; "
                    "every one of them is described in the column reference.")
    else:
        note.append(".")
    if len(body) > len(wanted):
        note.append(f" The first {len(wanted)} of its rows:")
    return "".join(note) + "\n\n" + "\n".join(out)


def render_figure(run: Runner, spec: str) -> str:
    name, _, caption = spec.partition("|")
    name = name.strip()
    path = run.figures / f"{name}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    caption = caption.strip() or run.values.get(f"figure_caption_{name}", name)
    return f"![{caption}](figures/{name}.png)"


def check_named_api(text: str) -> None:
    """Every ``oa.<name>`` the manual prints must exist in the package.

    Some snippets are shown rather than run (they need a trajectory, or a
    directory of caches). Those are exactly the ones that rot unnoticed, so
    their names are checked even though their code is not executed.
    """
    import oligomer_analysis as oa

    names = sorted(set(re.findall(r"\boa\.([A-Za-z_][A-Za-z0-9_]*)", text)))
    missing = [n for n in names if not hasattr(oa, n)]
    if missing:
        raise AttributeError(
            "the manual shows oligomer_analysis functions that do not exist: " + ", ".join(missing)
        )


def assemble(run: Runner, generated: Dict[str, str]) -> str:
    order = sorted(CHAPTERS.glob("*.md"))
    if not order:
        raise FileNotFoundError(f"no chapters in {CHAPTERS}")
    parts = []
    for path in order:
        parts.append(fill(path.read_text(encoding="utf-8"), run, generated).rstrip())
    return "\n\n".join(parts) + "\n"


def build_pdf(markdown: Path, work: Path, out_pdf: Path, metadata: Path) -> None:
    _import_checkout()
    import oligomer_analysis as oa

    # The title page names the version it was built from, read from the package
    # rather than written in the metadata file, which went on saying 3.11.0
    # through every build of 3.10.1.
    argv = ["pandoc", str(metadata), str(markdown), "-o", str(out_pdf), "--pdf-engine=xelatex",
            "--toc", "--toc-depth=2", "--number-sections", "--resource-path", str(work),
            "-M", f"date=Version {oa.__version__}",
            "-V", "linkcolor=blue", "--highlight-style=tango"]
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=str(work))
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc failed:\n{proc.stdout}\n{proc.stderr}")


def check_page_bounds(pdf: Path, *, margin_pt: float = 12.0, tolerated: int = 40) -> None:
    """Fail when a page carries ink inside its outer margin.

    A wide CSV in a code block is not wrapped by plain LaTeX verbatim, so its
    right-hand columns were printed beyond the paper and could not be read. The
    figure audit cannot see this: it happens during typesetting, not drawing.
    The pages are rendered and their margins counted, which needs no library
    beyond the one that reads the images.
    """
    tool = shutil.which("pdftoppm")
    if tool is None:
        print("  page bounds: not checked (no pdftoppm on PATH)", flush=True)
        return
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        print("  page bounds: not checked (Pillow is not installed)", flush=True)
        return

    shots = pdf.parent / "_pagescan"
    if shots.exists():
        shutil.rmtree(shots)
    shots.mkdir()
    dpi = 72
    proc = subprocess.run([tool, "-r", str(dpi), "-gray", "-png", str(pdf), str(shots / "p")],
                          capture_output=True, text=True)
    pages = sorted(shots.glob("p*.png"))
    if proc.returncode != 0 or not pages:
        shutil.rmtree(shots, ignore_errors=True)
        print(f"  page bounds: not checked (pdftoppm exited {proc.returncode})", flush=True)
        return
    edge = max(int(round(margin_pt * dpi / 72.0)), 1)
    over = []
    try:
        for number, page in enumerate(pages, start=1):
            grey = np.asarray(Image.open(page).convert("L"))
            # Ink is dark; a margin band of a clean page is white but for the
            # occasional antialiased pixel, hence the small tolerance.
            for side, band in (("right", grey[:, -edge:]), ("left", grey[:, :edge])):
                dark = int((band < 200).sum())
                if dark > tolerated:
                    over.append(f"page {number} ({side}, {dark} dark pixels)")
    finally:
        # Left behind, this folder makes the next build refuse to clean its own
        # build directory.
        shutil.rmtree(shots, ignore_errors=True)
    if over:
        raise RuntimeError("something is typeset into the page margin: " + ", ".join(over[:8])
                           + (" and more" if len(over) > 8 else ""))
    print(f"  page bounds: {len(pages)} pages, nothing in the outer {margin_pt:g} pt", flush=True)


#: Written into the build folder, so a later run knows it may delete it.
MARKER = ".coana-manual-build"

#: Everything this script creates in the build folder. A folder holding anything
#: else is not emptied, whatever marker it carries.
BUILD_CONTENTS = frozenset({
    "out", "data", "figures", "manual.md", "CoAna_manual.pdf", "manual.tex",
    "gallery.json", "real_run.json", "manual.docx", "runs.json", "CoAna_manual.bbox.html",
    "_pagescan",
})


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, default=HERE / "_build", help="build directory")
    ap.add_argument("--alpha-syn", type=Path, default=None,
                    help="a real alpha-synuclein cache for the gallery's second column")
    ap.add_argument("--python", default=sys.executable, help="interpreter that runs the examples")
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the previous build directory")
    args = ap.parse_args(argv)

    # Resolved, or a relative --work would let absolute paths through the
    # rewriting (coana writes what it resolved) and into the page.
    work: Path = args.work.resolve()
    # Nothing is deleted, and no marker written, until the folder is known to be
    # this script's. The earlier check ran only without --keep, so the error
    # message's own advice ("pass --keep") claimed the folder and let the next
    # build delete it whole.
    marker = work / MARKER
    if work.exists() and any(work.iterdir()):
        # The marker alone is not evidence: a build before this check wrote the
        # same marker into whatever folder it was pointed at, so a user who
        # followed its advice would have that folder deleted by this version.
        # What the build itself creates is a known list, and anything else in
        # the folder means it is not ours to empty.
        unexpected = sorted(p.name for p in work.iterdir()
                            if p.name != MARKER and p.name not in BUILD_CONTENTS
                            and not p.name.startswith("_snippet_"))
        if not marker.exists() or unexpected:
            held = (f" It holds {', '.join(unexpected[:6])}"
                    f"{' and more' if len(unexpected) > 6 else ''}." if unexpected else "")
            raise SystemExit(
                f"--work {work} is not empty and is not a build folder of this manual.{held} "
                f"Point --work at a new or empty folder, or delete that one yourself; "
                f"neither --keep nor anything else will write into it."
            )
    if work.exists() and not args.keep:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        "This folder is rebuilt by docs/manual/build.py and holds nothing else.\n", encoding="utf-8")
    # --keep must not leave yesterday's figures behind: a real-run figure from
    # an earlier --alpha-syn build would otherwise be embedded by a build that
    # never drew it.
    if (work / "figures").exists():
        shutil.rmtree(work / "figures")

    print("running the manual's examples...", flush=True)
    run = Runner(work, args.python)
    run_examples(run, args.alpha_syn)

    print("generating the reference sections...", flush=True)
    generated = {name: fn(run) for name, fn in GENERATED.items()}

    print("assembling...", flush=True)
    markdown = work / "manual.md"
    text = assemble(run, generated)
    check_named_api(text)
    for form in (str(work), str(work).replace("\\", "/"), str(work).replace("\\", "\\\\")):
        if form.lower() in text.lower():
            raise RuntimeError(f"the manual still prints the build directory: {form}")
    markdown.write_text(text, encoding="utf-8")
    (work / "runs.json").write_text(json.dumps(run.records, indent=1), encoding="utf-8")

    if not args.no_pdf:
        print("rendering the PDF...", flush=True)
        out_pdf = work / "CoAna_manual.pdf"
        build_pdf(markdown, work, out_pdf, HERE / "metadata.yaml")
        check_page_bounds(out_pdf)
        print("wrote", out_pdf)
    print("wrote", markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
