# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Summarise many runs into one table, and group them without pooling mistakes.

A campaign produces dozens of caches that differ in concentration, force-field
variant, salt, and replicate.  Turning them into a comparison table is the step
where results are actually made -- and it is also where the two easiest errors
live:

1. **Pooling across a condition that matters.**  Averaging two force-field
   variants at the same concentration produces a mean that describes neither.
   The mistake is invisible in the output: the row looks exactly like a
   legitimate group mean.
2. **Sweeping in runs a filter was never meant to match.**  A regex over run
   names that accidentally admits a different series will happily invert a
   trend.

:func:`group_summary` guards against the first by reporting, for every group,
which descriptive columns were *not* constant within it.  A non-empty
``mixed_columns`` entry means the group is pooling something; it is then a
decision to make rather than an accident to discover later.  Against the second,
:func:`compare_caches` keeps the source path on every row, so a group can always
be expanded back into the exact runs behind it.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .cache_io import load_cache
from .convergence import assess_convergence
from .graph_tools import clusters_from_cmap
from .lineage import build_lineages_from_cache, filter_lineages
from .models import TargetStateConfig
from .species import (_FIXED_COLUMNS_BY_TABLE as _FIXED_BY_TABLE, species_column_meanings,
                      species_columns)

#: Every column the campaign table writes whatever the species are.
_FIXED_COMPARE_COLUMNS = tuple(_FIXED_BY_TABLE["compare"])

__all__ = [
    "summarize_cache",
    "compare_caches",
    "group_summary",
]

#: Columns produced by :func:`summarize_cache` that are measurements rather than
#: labels.  Everything else is treated as a descriptor when grouping.
DEFAULT_METRICS = (
    "largest_cluster_final",
    "largest_cluster_late",
    "bound_fraction_late",
    "ninter_late",
    "n_lineages",
    "on_fraction",
    "converged",
)

#: Column names :func:`summarize_cache` may produce itself, which a descriptor
#: therefore must not be called. The unconditional keys are checked against the
#: row directly; these are the ones added by the optional convergence, species
#: and lineage blocks *after* the descriptors are merged, so a collision there
#: would be silently overwritten rather than overwriting. Every name in
#: DEFAULT_METRICS is reserved too: group_summary excludes metric names from its
#: pooling check, so a descriptor wearing one would never be reported as mixed.
#: Written out here once, and taken from the table definition the species guard
#: checks against, so the two cannot drift: keeping a second list by hand left
#: ``on_fraction_pure`` and ``on_fraction_hetero`` unreserved, and a descriptor
#: of either name was merged and then replaced without a word.
_RESERVED_COLUMNS = frozenset(DEFAULT_METRICS) | frozenset(_FIXED_COMPARE_COLUMNS) | {
    # errors and the per-species columns are added where they are known
    "error",
}


def _late_window(x: np.ndarray, last_fraction: float) -> np.ndarray:
    """The tail of the series that `last_fraction` selects."""
    n = len(x)
    if n == 0:
        return np.asarray(x, dtype=float)
    lo = max(0, n - max(1, int(round(n * last_fraction))))
    return np.asarray(x, dtype=float)[lo:]


def _late_mean(x: np.ndarray, last_fraction: float) -> float:
    window = _late_window(x, last_fraction)
    return float(np.mean(window)) if window.size else float("nan")


def summarize_cache(
    cache_or_path,
    *,
    label: Optional[str] = None,
    inter_thresh: int = 1,
    cluster_min_size: int = 2,
    last_fraction: float = 0.25,
    target_config: Optional[TargetStateConfig] = None,
    lineage_min_duration: int = 1,
    species_spec: Optional[str] = None,
    include_lineage: bool = True,
    include_convergence: bool = True,
    descriptors: Optional[Dict[str, object]] = None,
    reserved_columns: Optional[Iterable[str]] = None,
) -> Dict[str, object]:
    """Reduce one cache to a single row of numbers.

    The row carries the run's identity (``label``, ``path``, plus any extra
    ``descriptors``), its late-time observables, its convergence verdict, and --
    when lineages are built -- the on-pathway fraction and, for a mixture, the
    composition of its assemblies.

    ``last_fraction`` sets what "late" means; the default quotes the final
    quarter of the trajectory, which is the part worth comparing between runs of
    different length.
    """
    # Validated here rather than in _late_mean, which several call sites share:
    # an out-of-range value there produces a silently wrong "late" window --
    # last_fraction=0 averages the final frame alone, last_fraction=5 averages
    # the whole run -- and both look like legitimate numbers. species.py and
    # convergence.py validate the same argument, so this keeps the package
    # consistent.
    if not 0.0 < last_fraction <= 1.0:
        raise ValueError(
            f"last_fraction must be in (0, 1]; got {last_fraction}"
        )

    path = None
    if isinstance(cache_or_path, (str, os.PathLike)):
        path = str(cache_or_path)
        cache = load_cache(path)
    else:
        cache = cache_or_path

    if label is None:
        label = (
            os.path.splitext(os.path.basename(path))[0] if path else "cache"
        )

    cmaps = np.asarray(cache.cmaps)
    n_frames, nseg = cmaps.shape[0], cmaps.shape[1]
    largest = np.array(
        [
            max(
                (len(c) for c in clusters_from_cmap(cmaps[f], inter_thresh) if len(c) >= cluster_min_size),
                default=0,
            )
            for f in range(n_frames)
        ],
        dtype=float,
    )
    from .metrics import free_bound_counts

    # At the threshold this summary was asked for, not Stage A's.
    n_bound = free_bound_counts(cache, inter_thresh)[0].astype(float)

    row: Dict[str, object] = {
        "label": label,
        "path": path,
        "n_frames": int(n_frames),
        "n_chains": int(nseg),
        "frame_first": int(cache.frames[0]) if n_frames else -1,
        "frame_last": int(cache.frames[-1]) if n_frames else -1,
        "largest_cluster_final": float(largest[-1]) if n_frames else float("nan"),
        "largest_cluster_late": _late_mean(largest, last_fraction),
        "largest_cluster_max": float(largest.max()) if n_frames else float("nan"),
        "bound_fraction_late": _late_mean(n_bound, last_fraction) / nseg if nseg else float("nan"),
        "ninter_late": _late_mean(np.asarray(cache.ninter, dtype=float), last_fraction),
    }
    # A descriptor sharing a name with a computed column used to overwrite that
    # measurement here -- or, for the convergence columns added just below, be
    # overwritten by it. Either way one of the two silently disappeared, and a
    # descriptor named e.g. "largest_cluster_late" would replace the number it
    # was meant to label. group_summary also excludes metric names from its
    # pooling check, so such a descriptor would never be reported as mixed.
    # None of that is recoverable downstream, so it is refused here.
    # The species columns are written further down, so they are worked out
    # here: a descriptor called K_A used to be merged and then replaced by the
    # partition coefficient of species A, with no sign in the file that the
    # condition label had ever been there.
    reserved_species = set(reserved_columns or ())
    if species_spec is not None or cache.meta.get("species"):
        from .species import SpeciesMap

        try:
            names = SpeciesMap.from_cache(cache, spec=species_spec).names
        except Exception:
            names = []
        # With one species there are no partition coefficients to collide with,
        # so a descriptor may use that name here; a campaign whose other runs
        # have two reserves them through ``reserved_columns``.
        reserved_species |= set(species_columns(names, "compare") if len(names) > 1
                                else [f"bound_fraction_{n}" for n in names])
    collisions = sorted(
        k for k in (descriptors or {}) if k in row or k in _RESERVED_COLUMNS or k in reserved_species
    )
    if collisions:
        raise ValueError(
            f"descriptor name(s) {collisions} collide with computed columns of "
            "the run summary. A descriptor must not be named after a "
            "measurement: it would replace that column's value and would also "
            "be skipped by group_summary's pooling check. Rename the "
            "descriptor(s), e.g. with a 'cond_' prefix."
        )
    for key, value in (descriptors or {}).items():
        row[key] = value

    if include_convergence:
        report = assess_convergence(
            cache, "largest_cluster", inter_thresh=inter_thresh,
            min_size=cluster_min_size, series=largest,
        )
        row["converged"] = bool(report.converged)
        row["geweke_z"] = report.geweke_z
        row["relative_drift"] = report.relative_drift
        row["autocorr_time"] = report.autocorr_time
        # The error belongs to `largest_cluster_late`, so it is measured on the
        # same window. Taking it from the convergence report, which reads the
        # whole series, reported the same error whatever the window was: a
        # constant final quarter still carried the error of the whole run.
        late = _late_window(largest, last_fraction)
        late_report = assess_convergence(
            cache, "largest_cluster", inter_thresh=inter_thresh,
            min_size=cluster_min_size, series=late,
        ) if late.size > 1 else None
        row["largest_cluster_sem"] = (late_report.sem_corrected if late_report is not None
                                      else float("nan"))

    smap = None
    if species_spec is not None or (cache.meta.get("species")):
        from .species import SpeciesMap, partition_summary, species_bound_free

        smap = SpeciesMap.from_cache(cache, spec=species_spec)
        row["species"] = smap.describe()
        n_bound_sp, n_free_sp, n_total_sp = species_bound_free(
            cache, smap, inter_thresh=inter_thresh
        )
        for k, name in enumerate(smap.names):
            row[f"bound_fraction_{name}"] = (
                _late_mean(n_bound_sp[:, k].astype(float), last_fraction) / n_total_sp[k]
                if n_total_sp[k]
                else float("nan")
            )
        if smap.n_species > 1:
            part = partition_summary(
                cache, smap, inter_thresh=inter_thresh,
                min_size=cluster_min_size, last_fraction=last_fraction,
            ).set_index("species")
            for name in smap.names:
                row[f"K_{name}"] = float(part.loc[name, "K_mean"])
                row[f"K_{name}_sd"] = float(part.loc[name, "K_sd"])
                # Carry the selection-rule check into the campaign table too.
                # Without it a comparison table shows only the total-ranked K,
                # which is the value that can be an artifact of calling the
                # biggest cluster "the assembly" -- and a table is exactly where
                # that number gets quoted from.
                row[f"K_{name}_host_ranked"] = float(part.loc[name, "K_host_ranked"])
            row["rank_agreement"] = float(part["rank_agreement"].iloc[0])

    if include_lineage:
        result = build_lineages_from_cache(
            cache,
            inter_thresh=inter_thresh,
            cluster_min_size=cluster_min_size,
            target_config=target_config or TargetStateConfig(),
            species_map=smap,
        )
        if lineage_min_duration > 1:
            result = filter_lineages(result, min_duration=lineage_min_duration)
        labels = [lin.class_label for lin in result.lineages]
        n_lin = len(labels)
        n_on = sum(1 for x in labels if x == "on-pathway")
        n_off = sum(1 for x in labels if x == "off-pathway")
        row["n_lineages"] = n_lin
        row["n_on_pathway"] = n_on
        row["n_off_pathway"] = n_off
        row["on_fraction"] = n_on / n_lin if n_lin else float("nan")
        row["lineage_min_duration"] = int(lineage_min_duration)
        row["lineage_warnings"] = "; ".join(result.warnings)
        if smap is not None and smap.n_species > 1 and n_lin:
            hetero = [lin for lin in result.lineages if (lin.composition > 0).sum() > 1]
            row["hetero_lineage_fraction"] = len(hetero) / n_lin
            on_hetero = sum(
                1 for lin in hetero if lin.class_label == "on-pathway"
            )
            # The join that a separate species table and lineage table cannot make:
            # are the productive lineages the mixed ones?
            row["on_fraction_hetero"] = (
                on_hetero / len(hetero) if hetero else float("nan")
            )
            pure = [lin for lin in result.lineages if (lin.composition > 0).sum() <= 1]
            row["on_fraction_pure"] = (
                sum(1 for lin in pure if lin.class_label == "on-pathway") / len(pure)
                if pure
                else float("nan")
            )
    return row


def compare_caches(
    caches: Iterable,
    *,
    labels: Optional[Sequence[str]] = None,
    descriptor_fn: Optional[Callable[[str], Dict[str, object]]] = None,
    on_error: str = "raise",
    **kwargs,
) -> pd.DataFrame:
    """Summarise many caches into one tidy table, one row per run.

    ``descriptor_fn`` receives each run's label and returns the condition
    columns it encodes -- concentration, force-field variant, replicate.  Those
    columns are what :func:`group_summary` then groups by and, just as
    importantly, what it checks for accidental pooling.

    ``on_error='skip'`` keeps going past an unreadable cache and records the
    failure in the returned table, which is what a campaign-wide sweep wants;
    the default raises.
    """
    if on_error not in ("raise", "skip"):
        raise ValueError("on_error must be 'raise' or 'skip'")

    caches = list(caches)
    labels = list(labels) if labels is not None else [None] * len(caches)
    if len(labels) != len(caches):
        raise ValueError("labels must be the same length as caches")

    rows: List[Dict[str, object]] = []
    # Which columns came from descriptor_fn, recorded rather than guessed later.
    # group_summary used to tell descriptors from results by dtype, which is
    # right for the path regex (its groupdict values are always strings) but
    # wrong for any descriptor_fn returning a number: a numeric condition such
    # as salt_mM then looked like a measurement and was never reported as
    # pooled. Provenance is known here, so it is carried instead of re-derived.
    descriptor_cols: List[str] = []
    # One run with two species makes ``K_A`` a partition coefficient for the
    # whole table, even where another run has only species A: a descriptor of
    # that name would put a condition and a measurement in one column. What is
    # reserved is what the runs actually write, run by run: a campaign of two
    # pure controls, A and B, writes no K column at all, and refusing ``K_A``
    # there was a false alarm; while a single-species run beside a run with no
    # species metadata writes ``bound_fraction_A``, which the previous rule,
    # keyed on the campaign holding more than one name, let through.
    reserved: List[str] = []
    # column -> (the run that wrote it, what it means there). Two runs whose
    # species are named differently can write the same column with different
    # meanings: with species A,B in one run and A_sd,B in another, K_A_sd is the
    # standard deviation of A's partition coefficient in the first row and the
    # partition coefficient of species A_sd in the second. The table cannot hold
    # both, and averaging or comparing down that column is meaningless, so the
    # campaign stops instead of writing it.
    written_by: Dict[str, Tuple[str, str]] = {}
    clashes: List[str] = []
    if True:
        from .cache_io import read_cache_meta
        from .species import parse_species_spec

        for cache, campaign_label in zip(caches, labels):
            try:
                names: List[str] = []
                if kwargs.get("species_spec") is not None:
                    # An explicit spec overrides the cache's own metadata, as
                    # SpeciesMap.from_cache does, so the columns follow it.
                    names = [n for n, _b, _c in parse_species_spec(kwargs["species_spec"])]
                else:
                    # Only the metadata: the arrays of every run in a sweep are
                    # not read to find out what its species are called.
                    meta = cache.meta if hasattr(cache, "meta") else read_cache_meta(str(cache))
                    names = [str(d["name"]) for d in (meta.get("species") or [])]
                if not names:
                    continue
                meanings = species_column_meanings(names, "compare")
                if len(names) == 1:
                    # A single-species run writes only the bound fraction.
                    meanings = {c: m for c, m in meanings.items()
                                if c.startswith("bound_fraction_")}
                run_name = str(campaign_label) if campaign_label is not None else str(cache)
                for column, meaning in meanings.items():
                    if descriptor_fn is not None and column not in reserved:
                        reserved.append(column)
                    # The pattern that wrote the column is its meaning; reading
                    # it off the name cannot tell K_{s}_sd of A from K_{s} of
                    # a species called A_sd.
                    earlier = written_by.get(column)
                    if earlier is None:
                        written_by[column] = (run_name, meaning)
                    elif earlier[1] != meaning:
                        clashes.append(
                            f"{column!r} is {meaning[0]} of species {meaning[1]!r} in run "
                            f"{run_name!r} but {earlier[1][0]} of species {earlier[1][1]!r} "
                            f"in run {earlier[0]!r}")
            except Exception:  # noqa: BLE001 - an unreadable cache is reported per row below
                continue
    if clashes:
        raise ValueError(
            "the runs of this campaign would write the same column with different "
            "meanings, so the table cannot be compared or pooled:\n  "
            + "\n  ".join(sorted(clashes))
            + "\nRename the species of one run, or summarise the runs separately."
        )
    for cache, label in zip(caches, labels):
        name = label
        if name is None and isinstance(cache, (str, os.PathLike)):
            name = os.path.splitext(os.path.basename(str(cache)))[0]
        try:
            descriptors = descriptor_fn(name) if descriptor_fn and name else None
            for key in (descriptors or {}):
                if key not in descriptor_cols:
                    descriptor_cols.append(str(key))
            rows.append(
                summarize_cache(cache, label=label, descriptors=descriptors,
                                reserved_columns=reserved, **kwargs)
            )
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            if on_error == "raise":
                raise
            rows.append({"label": name, "path": str(cache), "error": repr(exc)})
    out = pd.DataFrame(rows)
    # ``attrs`` can be dropped by some pandas operations, so group_summary also
    # accepts the list directly; this is the convenient default, not the only way.
    out.attrs["descriptor_columns"] = list(descriptor_cols)
    return out


def group_summary(
    df: pd.DataFrame,
    by: Sequence[str],
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    ignore: Sequence[str] = ("label", "path", "lineage_warnings", "error"),
    descriptor_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Mean, spread and count per group, with a warning for hidden pooling.

    For every metric the table gives ``<metric>_mean``, ``<metric>_sd`` and
    ``<metric>_sem``; ``n_runs`` counts the rows behind each group.

    The column that makes this worth using is ``mixed_columns``: the descriptors
    that vary *within* a group but are not part of ``by``.  If a group averages
    two force-field variants, that column names the variant, and the row can be
    rejected before it becomes a result.  An empty string means the group really
    is one condition.

    Which columns count as descriptors is taken from ``descriptor_columns``, or
    from ``df.attrs['descriptor_columns']`` as set by :func:`compare_caches`.
    Only when neither is available does it fall back to "every non-numeric
    column", which silently misses a numeric condition such as ``salt_mM``: that
    descriptor looks like a measurement, so a group pooling two salt conditions
    reports ``mixed_columns=''`` and the row is indistinguishable from a
    legitimate group mean.  Pass ``descriptor_columns`` explicitly whenever the
    table did not come straight from :func:`compare_caches`.
    """
    by = list(by)
    missing = [c for c in by if c not in df.columns]
    if missing:
        raise KeyError(f"grouping columns not in the table: {missing}")

    metrics = [m for m in metrics if m in df.columns]
    ignore_set = set(ignore) | set(by) | set(metrics)

    # Every non-numeric column is a candidate descriptor. Numeric ones are
    # assumed to be results -- including integer metrics such as
    # ``n_on_pathway``, which would otherwise be flagged as "mixed" in every
    # group and bury the warning this column exists for.
    heuristic = [
        c
        for c in df.columns
        if c not in ignore_set and not pd.api.types.is_numeric_dtype(df[c])
    ]

    declared = descriptor_columns
    if declared is None:
        declared = df.attrs.get("descriptor_columns")

    # Declared provenance ADDS the numeric descriptors the heuristic cannot
    # see; it does not replace it. Replacing it was a regression: an empty
    # declared list (which compare_caches sets whenever descriptor_fn is None)
    # switched the heuristic off entirely, so a built-in string descriptor such
    # as ``species`` stopped being checked and two differently-composed systems
    # could be pooled by n_chains with mixed_columns=''.
    if declared is None:
        descriptor_cols = heuristic
    else:
        extra = [c for c in declared if c in df.columns and c not in ignore_set]
        descriptor_cols = list(dict.fromkeys(heuristic + extra))

    # The grouped table writes these itself. A descriptor or grouping column of
    # the same name was overwritten by the statistic, and two conditions then
    # became indistinguishable in the output -- the pooling this function exists
    # to prevent, by a different route.
    produced = {"n_runs", "mixed_columns", "runs"}
    produced |= {f"{m}{suffix}" for m in metrics for suffix in ("_mean", "_sd", "_sem", "_n")}
    # Only the grouping columns are at risk: they are written into the output,
    # where the statistic of the same name would replace them. A descriptor
    # that is not grouped by is read for the mixed-columns check and never
    # written, so refusing it as well turned away a second grouping of a
    # grouped table, whose own `runs` and `mixed_columns` are descriptors.
    taken = sorted(produced.intersection(set(by)))
    if taken:
        raise ValueError(
            f"group_summary writes these columns itself, so grouping by them would "
            f"lose them: {taken}. Rename the descriptor before grouping."
        )

    rows: List[Dict[str, object]] = []
    for keys, group in df.groupby(by, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row: Dict[str, object] = dict(zip(by, keys))
        row["n_runs"] = int(len(group))
        for metric in metrics:
            vals = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            n = vals.size
            mean = float(vals.mean()) if n else float("nan")
            sd = float(vals.std(ddof=1)) if n > 1 else float("nan")
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_sem"] = sd / np.sqrt(n) if n > 1 else float("nan")
            row[f"{metric}_n"] = n

        mixed = [
            c
            for c in descriptor_cols
            if group[c].nunique(dropna=False) > 1
        ]
        row["mixed_columns"] = ", ".join(mixed)
        row["runs"] = ", ".join(str(x) for x in group.get("label", pd.Series(dtype=str)))
        rows.append(row)

    out = pd.DataFrame(rows)
    return out.sort_values(by).reset_index(drop=True)
