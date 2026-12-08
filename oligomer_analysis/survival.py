# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Lifetimes, survival, competing ends and event rates of oligomers.

A segment of the lineage graph lives from its first frame until a split, a
merge, a many-to-many exchange of chains ("split_merge"), a dissolution
("death") or a rearrangement ends it, or until the run ends ("terminal":
right-censored).  A segment present in the first analysed
frame has an unknown start (left-censored).  This module estimates, with that
censoring taken into account:

- the survival function of segment lifetimes (Kaplan-Meier, Greenwood standard
  error, log-log confidence band) and the Nelson-Aalen cumulative hazard;
- the probability of each way of ending by a given time (cumulative incidence,
  Aalen-Johansen), since merge, split and dissolution compete;
- per-size event rates (events per unit time spent at size n), with exact
  Poisson confidence intervals: growth and shrinkage inside a segment, and the
  merge, split, split_merge, dissolution and rearrangement that end it;
- for every root, the time to reach the target size, with dissolution as the
  competing outcome and roots still alive at the end censored.

Times are frame offsets multiplied by ``dt`` (time per analysed frame; 1 gives
frames).  An end observed first at offset k from the segment's first frame has
time k (a segment that ended lived k frames); a censored one is censored at the
offset of its last observed frame.  The generic estimators
(:func:`kaplan_meier`, :func:`aalen_johansen`, :func:`logrank_test`) accept any
durations and are not tied to CoAna objects.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

#: Every way the lineage tracker can end a segment before the last frame
#: (``build_lineages_from_cache``): one-to-many split, many-to-one merge,
#: many-to-many split_merge, dissolution and rearrangement.
END_CAUSES = ("merge", "split", "split_merge", "death", "rearrangement")
_CENSORED = ("", "terminal", None)


def _is_censor_mark(c) -> bool:
    """None, NaN of any float type, "" or "terminal"."""
    if c is None or isinstance(c, str):
        return c in _CENSORED
    try:
        return bool(pd.isna(c))
    except (TypeError, ValueError):
        return False


def _check_alpha(alpha) -> None:
    # below 1e-300, alpha / 2 is no longer a normal double and the quantiles lose it
    if not (1e-300 <= float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in [1e-300, 1) (got {alpha})")


def _check_dt(dt) -> None:
    if not (np.isfinite(float(dt)) and float(dt) > 0):
        raise ValueError(f"dt (time per analysed frame) must be positive (got {dt})")


# --------------------------------------------------------------------------------------------
# generic estimators
# --------------------------------------------------------------------------------------------
def _risk_table(time, event, entry=None):
    """Distinct times, numbers at risk, events per cause code, censorings."""
    t = np.asarray(time, dtype=float)
    ev = np.asarray(event, dtype=int)
    if t.ndim != 1 or t.shape != ev.shape:
        raise ValueError("time and event must be 1-D arrays of equal length")
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError("times must be finite and non-negative")
    u = np.unique(t)
    t_sorted = np.sort(t)
    n_lt = np.searchsorted(t_sorted, u, side="left")  # #{T < u}
    if entry is None:
        at_risk = len(t) - n_lt
    else:
        e = np.asarray(entry, dtype=float)
        if e.shape != t.shape:
            raise ValueError("entry must have the same length as time")
        if np.any(~np.isfinite(e)):
            raise ValueError("entry times must be finite")
        if np.any(e > t):
            raise ValueError("an entry time is later than its exit time")
        if np.any((ev != 0) & (t <= e)):
            raise ValueError("an event at or before its entry time cannot be observed "
                             "(a subject is at risk only for entry < t <= time)")
        e_sorted = np.sort(e)
        at_risk = np.searchsorted(e_sorted, u, side="left") - n_lt  # #{e < u <= T}
    idx = np.searchsorted(u, t)
    causes = sorted(int(c) for c in np.unique(ev) if c != 0)
    d = {c: np.bincount(idx[ev == c], minlength=len(u)) for c in causes}
    cens = np.bincount(idx[ev == 0], minlength=len(u))
    return u, at_risk.astype(int), d, cens


def _km_from_counts(n, d_all, alpha):
    from scipy.stats import norm

    z = float(norm.isf(float(alpha) / 2))  # isf keeps precision for very small alpha
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(n > 0, d_all / np.maximum(n, 1), 0.0)
        surv = np.cumprod(1.0 - frac)
        gw_terms = np.where((n > d_all) & (n > 0), d_all / (n * (n - d_all)), 0.0)
        gw = np.cumsum(gw_terms)
        se = surv * np.sqrt(gw)
        logS = np.log(surv)
        se_ll = np.sqrt(gw) / np.abs(logS)
        lo = surv ** np.exp(z * se_ll)
        hi = surv ** np.exp(-z * se_ll)
    lo = np.where(surv >= 1.0, 1.0, lo)
    hi = np.where(surv >= 1.0, 1.0, hi)
    lo = np.where(surv <= 0.0, np.nan, lo)
    hi = np.where(surv <= 0.0, np.nan, hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = np.cumsum(np.where(n > 0, d_all / np.maximum(n, 1), 0.0))
        H_se = np.sqrt(np.cumsum(np.where(n > 0, d_all / np.maximum(n, 1) ** 2, 0.0)))
    return surv, se, lo, hi, H, H_se


def kaplan_meier(time: Sequence[float], observed: Sequence[bool], *,
                 entry: Optional[Sequence[float]] = None, alpha: float = 0.05) -> pd.DataFrame:
    """Kaplan-Meier survival and Nelson-Aalen cumulative hazard.

    ``observed`` is True for an observed end and False for a right-censored one
    (known to last beyond its time).  ``entry`` gives delayed-entry
    (left-truncation) times: a subject is at risk at ``t`` when
    ``entry < t <= time``; without it every subject is at risk from time 0.
    Columns: ``time``, ``at_risk``, ``events``, ``censored``, ``survival``,
    ``se`` (Greenwood), ``ci_lower``/``ci_upper`` (log-log, level 1 - alpha;
    NaN once the survival reaches 0), ``cumulative_hazard`` and its standard
    error.  When no exit occurs at time 0, a first row for time 0 with
    survival 1 is added; its ``at_risk`` counts the subjects under observation
    at 0 (all of them without ``entry``, else those with entry <= 0).  Every
    other row, including an observed time 0, follows the at-risk rule.  An observed end at or
    before its own entry time is impossible under this rule and raises
    ValueError.
    """
    _check_alpha(alpha)
    obs = np.asarray(observed, dtype=bool)
    u, n, d, cens = _risk_table(time, obs.astype(int), entry)
    d_all = d.get(1, np.zeros(len(u), dtype=int))
    surv, se, lo, hi, H, H_se = _km_from_counts(n, d_all, alpha)
    df = pd.DataFrame(dict(time=u, at_risk=n, events=d_all, censored=cens, survival=surv, se=se,
                           ci_lower=lo, ci_upper=hi, cumulative_hazard=H, cumulative_hazard_se=H_se))
    if len(df) == 0 or df["time"].iloc[0] > 0:
        # under observation at time 0: everyone without delayed entry, else those entered by 0
        n0 = len(obs) if entry is None else int(np.sum(np.asarray(entry, dtype=float) <= 0))
        first = dict(time=0.0, at_risk=n0, events=0, censored=0, survival=1.0,
                     se=0.0, ci_lower=1.0, ci_upper=1.0, cumulative_hazard=0.0, cumulative_hazard_se=0.0)
        df = pd.concat([pd.DataFrame([first]), df], ignore_index=True)
    df.attrs.update(n=int(len(obs)), n_events=int(obs.sum()), alpha=alpha)
    return df


def aalen_johansen(time: Sequence[float], cause: Sequence[Optional[str]], *,
                   entry: Optional[Sequence[float]] = None,
                   causes: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Cumulative incidence of competing causes of ending (Aalen-Johansen).

    ``cause`` names how each subject ended; ``None``, ``""`` or ``"terminal"``
    marks a right-censored subject.  For every cause c the table gives
    ``cif_<c>``, the probability of having ended by c by that time, and
    ``cumhaz_<c>``, its cause-specific Nelson-Aalen hazard; ``survival`` is the
    all-cause Kaplan-Meier, so ``survival + sum(cif)`` = 1 up to rounding.
    ``causes`` fixes the order and set of cause columns (absent ones are 0).
    """
    lab = ["" if _is_censor_mark(c) else str(c) for c in cause]
    names = list(causes) if causes is not None else sorted({c for c in lab if c})
    reserved = [c for c in names if _is_censor_mark(c)]
    if reserved:
        raise ValueError(f"{reserved} mark censoring and cannot be causes")
    extra = sorted({c for c in lab if c and c not in names})
    if extra:
        raise ValueError(f"causes not listed: {extra}")
    code = {c: i + 1 for i, c in enumerate(names)}
    ev = np.array([code.get(c, 0) for c in lab], dtype=int)
    u, n, d, cens = _risk_table(time, ev, entry)
    d_all = sum(d.values()) if d else np.zeros(len(u), dtype=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        surv = np.cumprod(1.0 - np.where(n > 0, d_all / np.maximum(n, 1), 0.0))
    s_prev = np.concatenate([[1.0], surv[:-1]])
    out = dict(time=u, at_risk=n, events=d_all, censored=cens, survival=surv)
    for c in names:
        dc = d.get(code[c], np.zeros(len(u), dtype=int))
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.where(n > 0, dc / np.maximum(n, 1), 0.0)
        out[f"events_{c}"] = dc
        out[f"cif_{c}"] = np.cumsum(s_prev * h)
        out[f"cumhaz_{c}"] = np.cumsum(h)
    df = pd.DataFrame(out)
    df.attrs.update(causes=names, n=int(len(ev)), n_censored=int((ev == 0).sum()))
    return df


def logrank_test(time: Sequence[float], observed: Sequence[bool], group: Sequence, *,
                 entry: Optional[Sequence[float]] = None) -> Dict[str, object]:
    """Log-rank test that two or more groups share one survival function.

    Returns ``chi2``, ``df``, ``p_value`` and, per group, observed and expected
    events (``observed``, ``expected``).  Groups are linked when both are at
    risk at an event time that carries information (0 < d < n, n > 1); a set
    of m linked groups adds m - 1 degrees of freedom, so ``df`` is k - 1 for k
    groups that all meet, less when some never do (with no information at all
    ``df`` is 0 and the p-value NaN).  If a contrast is too weak to resolve in
    double precision, ``chi2`` and the p-value are NaN and a warning is given.
    Subjects are
    assumed independent; for segments of one lineage graph that is an
    approximation.
    """
    from scipy.stats import chi2 as chi2_dist

    t = np.asarray(time, dtype=float)
    obs = np.asarray(observed, dtype=bool)
    g = np.asarray(group, dtype=object)
    e = None if entry is None else np.asarray(entry, dtype=float)
    if t.ndim != 1 or obs.shape != t.shape or g.shape != t.shape:
        raise ValueError("time, observed and group must be 1-D arrays of equal length")
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError("times must be finite and non-negative")
    if pd.isna(pd.Series(g, dtype=object)).any():
        raise ValueError("every subject needs a group label (found a missing one)")
    if e is not None:
        if e.shape != t.shape or np.any(~np.isfinite(e)):
            raise ValueError("entry must be finite and have the same length as time")
        if np.any(e > t):
            raise ValueError("an entry time is later than its exit time")
        if np.any(obs & (t <= e)):
            raise ValueError("an event at or before its entry time cannot be observed "
                             "(a subject is at risk only for entry < t <= time)")
    levels = list(pd.unique(g))
    if len(levels) < 2:
        raise ValueError("the log-rank test needs at least two groups")
    u = np.unique(t[obs])
    k = len(levels)
    N = np.zeros((k, len(u)))
    D = np.zeros((k, len(u)))
    for i, lv in enumerate(levels):
        m = g == lv
        tt, oo = t[m], obs[m]
        ts = np.sort(tt)
        n_ge = len(tt) - np.searchsorted(ts, u, side="left")
        if e is not None:
            es = np.sort(e[m])
            n_ge = np.searchsorted(es, u, side="left") - np.searchsorted(ts, u, side="left")
        N[i] = n_ge
        idx = np.searchsorted(u, tt[oo])
        D[i] = np.bincount(idx, minlength=len(u))
    n_tot, d_tot = N.sum(0), D.sum(0)
    ok = n_tot > 0
    E = np.where(ok, N * d_tot / np.where(ok, n_tot, 1), 0.0)
    O_E = (D - E).sum(1)
    V = np.zeros((k, k))
    w = np.where(n_tot > 1, d_tot * (n_tot - d_tot) / np.where(n_tot > 1, n_tot - 1, 1), 0.0)
    safe_n = np.where(ok, n_tot, 1)
    frac = np.where(ok, N / safe_n, 0.0)
    for a in range(k):
        # 1 - p_a from integer counts, without cancellation
        V[a, a] = np.sum(w * frac[a] * np.where(ok, (n_tot - N[a]) / safe_n, 0.0))
        for b in range(a + 1, k):
            V[a, b] = V[b, a] = -np.sum(w * frac[a] * frac[b])
    # Groups are linked when both are at risk at an informative event time (one
    # with 0 < d < n and n > 1).  The covariance is block-diagonal over the
    # connected components of these links, and within a component its null space
    # is the constant vector, so a component of m groups adds exactly m - 1
    # degrees of freedom.  The rank is decided from this structure, not from
    # floating-point singular values, and each block is solved with one
    # reference group dropped.
    parent = list(range(k))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for j in np.flatnonzero(w > 0):
        present = np.flatnonzero(N[:, j] > 0)
        for x in present[1:]:
            ra, rb = find(int(present[0])), find(int(x))
            if ra != rb:
                parent[rb] = ra
    comps: Dict[int, List[int]] = {}
    for x in range(k):
        comps.setdefault(find(x), []).append(x)
    rank, stat = 0, 0.0
    for members in comps.values():
        m = len(members)
        if m < 2:
            continue
        # Drop the group with the largest variance as the reference (ties by
        # label): the weaker contrasts then keep their own, directly computed
        # entries, and the choice does not depend on the order of the input.
        ref = max(members, key=lambda x: (V[x, x], str(levels[x])))
        idx = np.array(sorted((x for x in members if x != ref), key=lambda x: str(levels[x])))
        block = V[np.ix_(idx, idx)]
        scale = 1.0 / np.sqrt(np.diag(block))
        scaled = block * np.outer(scale, scale)
        lam, vec = np.linalg.eigh((scaled + scaled.T) / 2)
        rank += m - 1
        if lam.min() <= m * 8 * np.finfo(float).eps:
            import warnings

            warnings.warn("log-rank: a contrast between groups is too weak to resolve in "
                          "double precision; chi2 and p are NaN", RuntimeWarning, stacklevel=2)
            stat = float("nan")
            continue
        proj = vec.T @ (O_E[idx] * scale)
        stat += float(np.sum(proj ** 2 / lam))
    p = float(chi2_dist.sf(stat, rank)) if rank and np.isfinite(stat) else float("nan")
    return dict(chi2=stat, df=rank, p_value=p,
                groups=[str(x) for x in levels],
                observed=[int(x) for x in D.sum(1)], expected=[float(x) for x in E.sum(1)])


def survival_summary(km: pd.DataFrame, *, tau: Optional[float] = None) -> Dict[str, float]:
    """Median survival time with its confidence limits, and the restricted mean.

    The median is the first time the survival is at or below 0.5 (NaN if it
    never is); where the floating-point survival lies within 1e-9 of 0.5 and the
    table has ``at_risk`` and ``events``, the comparison is made on the exact
    product of (n - d) / n.  Its limits are the first times the upper and lower
    confidence bands reach 0.5 (where the survival has reached 0 the log-log
    band is undefined: the lower band then counts as 0, the upper as not
    crossing).  The restricted mean is the area under the survival curve
    up to ``tau`` (default: the last time in the table).
    """
    t, s = km["time"].to_numpy(float), km["survival"].to_numpy(float)

    def first(mask):
        i = np.flatnonzero(mask)
        return float(t[i[0]]) if len(i) else float("nan")

    lo_band = km["ci_lower"].to_numpy(float)
    hi_band = km["ci_upper"].to_numpy(float)
    tau = float(t[-1]) if tau is None else float(tau)
    grid = np.append(t[t < tau], tau)
    rmean = float(np.sum(s[: len(grid) - 1] * np.diff(grid))) if len(grid) > 1 else 0.0
    # a product of fractions equal to 1/2 can round just above it: decide the rows
    # close to 1/2 exactly
    cross = s <= 0.5
    near = np.flatnonzero(np.abs(s - 0.5) <= 1e-9)
    if len(near) and {"at_risk", "events"} <= set(km.columns):
        from fractions import Fraction

        n_r, d_r = km["at_risk"].to_numpy(), km["events"].to_numpy()
        # The exact product applies only to a whole curve, one whose first row
        # equals its own factor (n - d) / n, i.e. nothing before it changed S.  A
        # slice that starts after an event fails this and keeps its floats.
        f0 = (Fraction(int(n_r[0] - d_r[0]), int(n_r[0]))
              if n_r[0] > 0 and d_r[0] > 0 else Fraction(1))
        whole = abs(s[0] - float(f0)) <= 4 * np.finfo(float).eps * max(float(f0), 1e-300)
        near_set, prod, exact = set(int(i) for i in near), Fraction(1), {}
        for i in range(int(near.max()) + 1) if whole else ():
            if n_r[i] > 0 and d_r[i] > 0:
                prod *= Fraction(int(n_r[i] - d_r[i]), int(n_r[i]))
            if abs(float(prod) - s[i]) > 8 * (i + 1) * np.finfo(float).eps:
                exact = {}  # at_risk and events do not describe this survival column
                break
            if i in near_set:
                exact[i] = prod <= Fraction(1, 2)
        for i, v in exact.items():
            cross[i] = v
    return dict(median=first(cross),
                median_ci_lower=first(np.nan_to_num(lo_band, nan=0.0) <= 0.5),
                median_ci_upper=first(np.nan_to_num(hi_band, nan=1.0) <= 0.5),
                restricted_mean=rmean, tau=tau)


# --------------------------------------------------------------------------------------------
# CoAna objects
# --------------------------------------------------------------------------------------------
def _segments_and_last(result):
    segs = list(result.segments)
    if getattr(result, "frames_clusters", None):
        last = len(result.frames_clusters) - 1
    else:
        last = max((int(s.end_idx) for s in segs), default=-1)
    return segs, last


_LIFETIME_COLUMNS = ["segment_id", "lineage_id", "lineage_label", "start_idx", "end_idx", "start_frame",
                     "end_frame", "start_event", "end_event", "duration", "time", "observed",
                     "left_censored", "right_censored", "initial_size", "max_size", "final_size"]


def segment_lifetimes(result, *, dt: float = 1.0) -> pd.DataFrame:
    """One row per segment: its lifetime, how it ended and whether it is censored.

    ``end_event`` is ``merge``, ``split``, ``split_merge`` (several clusters
    exchanged chains into several), ``death`` (dissolution below the cluster
    size), ``rearrangement`` or ``terminal`` (still present in the last
    frame).  ``time`` is ``duration * dt`` for an observed end and
    ``(duration - 1) * dt`` for a right-censored one (see the module docstring);
    ``observed`` is False when right-censored.  ``left_censored`` segments were
    present in the first frame, so their start, and their lifetime, are unknown.
    ``lineage_label`` is the class label of the segment's lineage.
    """
    _check_dt(dt)
    segs, last = _segments_and_last(result)
    lin = {x.lineage_id: x for x in getattr(result, "lineages", [])}
    rows = []
    for s in segs:
        dur = int(s.duration)
        right = int(s.end_idx) >= last or s.event_end in _CENSORED
        end = "terminal" if right else str(s.event_end)
        rows.append(dict(
            segment_id=s.segment_id, lineage_id=s.lineage_id,
            lineage_label=getattr(lin.get(s.lineage_id), "class_label", None),
            start_idx=int(s.start_idx), end_idx=int(s.end_idx),
            start_frame=s.start_frame, end_frame=s.end_frame, start_event=s.event_start,
            end_event=end, duration=dur, time=(dur - (1 if right else 0)) * float(dt),
            observed=not right, left_censored=int(s.start_idx) == 0, right_censored=right,
            initial_size=int(s.sizes[0]) if s.sizes else 0,
            max_size=int(s.max_size), final_size=int(s.sizes[-1]) if s.sizes else 0,
        ))
    return pd.DataFrame(rows, columns=_LIFETIME_COLUMNS)


def _size_class(sizes: pd.Series, bins: Sequence[int]) -> pd.Series:
    edges = sorted(int(b) for b in bins)
    labels = []
    for a, b in zip(edges, edges[1:] + [None]):
        labels.append(f"{a}+" if b is None else (f"{a}" if b == a + 1 else f"{a}-{b - 1}"))
    out = pd.Series([None] * len(sizes), index=sizes.index, dtype=object)
    for (a, b), lab in zip(zip(edges, edges[1:] + [np.inf]), labels):
        out[(sizes >= a) & (sizes < b)] = lab
    return out


def lifetime_survival(result, *, dt: float = 1.0, by: Optional[str] = None,
                      size_bins: Optional[Sequence[int]] = None, include_left_censored: bool = False,
                      alpha: float = 0.05) -> pd.DataFrame:
    """Survival, cumulative hazard and competing-end incidence of segment lifetimes.

    ``result`` is a :class:`LineageTrackingResult` or a table from
    :func:`segment_lifetimes`.  Left-censored segments are left out unless
    ``include_left_censored`` (their lifetimes are lower bounds of unknown
    size).  ``by`` names a column of the lifetime table to stratify on (for
    example ``lineage_label``); ``size_bins`` stratifies on ``initial_size``
    instead, e.g. ``[2, 5, 10]`` gives classes 2-4, 5-9 and 10+.

    Returns the Kaplan-Meier table (see :func:`kaplan_meier`) joined with the
    Aalen-Johansen incidence of each end (``cif_merge``, ``cif_split``,
    ``cif_split_merge``, ``cif_death``, ``cif_rearrangement``), one block per
    ``group``.  ``attrs``
    holds per-group summaries (n, ends by cause, censored, median lifetime with
    confidence limits, restricted mean) and, with two or more groups, the
    log-rank test.
    """
    _check_dt(dt)
    _check_alpha(alpha)
    tab = result if isinstance(result, pd.DataFrame) else segment_lifetimes(result, dt=dt)
    tab = tab.astype({"left_censored": bool, "observed": bool}) if len(tab) else tab
    n_left = int(tab["left_censored"].sum())
    if not include_left_censored:
        tab = tab[~tab["left_censored"].astype(bool)]
    tab = tab.copy()
    if size_bins is not None:
        tab["group"] = _size_class(tab["initial_size"], size_bins)
        tab = tab[tab["group"].notna()]
    elif by is not None:
        tab["group"] = tab[by].astype(str)
    else:
        tab["group"] = "all"
    blocks, summaries = [], {}
    for g, sub in tab.groupby("group", sort=False):
        km = kaplan_meier(sub["time"], sub["observed"], alpha=alpha)
        aj = aalen_johansen(sub["time"], sub["end_event"], causes=END_CAUSES)
        cols = [c for c in aj.columns if c.startswith(("cif_", "events_", "cumhaz_"))]
        km = km.merge(aj[["time"] + cols], on="time", how="left")
        km[cols] = km[cols].fillna(0.0)
        km.insert(0, "group", g)
        blocks.append(km)
        summaries[g] = dict(n=int(len(sub)), censored=int((~sub["observed"]).sum()),
                            **{f"ends_{c}": int((sub["end_event"] == c).sum()) for c in END_CAUSES},
                            **survival_summary(km))
    if blocks:
        out = pd.concat(blocks, ignore_index=True)
    else:
        cols = (["group"] + list(kaplan_meier([1.0], [True]).columns)
                + [c for c in aalen_johansen([1.0], ["merge"], causes=END_CAUSES).columns
                   if c.startswith(("cif_", "events_", "cumhaz_"))])
        out = pd.DataFrame(columns=cols)
    out.attrs.update(dt=dt, left_censored_excluded=0 if include_left_censored else n_left,
                     groups=summaries)
    if len(summaries) >= 2:
        out.attrs["logrank"] = logrank_test(tab["time"], tab["observed"], tab["group"])
    return out


def size_event_rates(result, *, dt: float = 1.0, alpha: float = 0.05) -> pd.DataFrame:
    """Rates of change of an oligomer of n chains, per unit time spent at size n.

    Every pair of consecutive frames in which a segment exists at the first
    frame is one interval at risk at the segment's size in that frame (the last
    frame of a right-censored segment has no following frame and is not at
    risk).  In an interval the segment either stays, grows or shrinks
    (``grow``/``shrink``: chains gained or lost inside the segment), or ends by
    ``merge``, ``split``, ``split_merge``, ``death`` or ``rearrangement``.  For each size the
    table gives the intervals (``exposure`` = intervals x dt), the counts, the
    rates ``rate_<kind>`` = count / exposure with exact Poisson limits
    (``_lo``/``_hi``, level 1 - alpha), ``rate_any`` for any change, the mean
    chains gained per growth step and lost per shrink step.  Left-censored
    segments contribute: a constant-rate estimate needs no start time.
    """
    from scipy.stats import chi2

    _check_dt(dt)
    _check_alpha(alpha)
    segs, last = _segments_and_last(result)
    kinds = ("grow", "shrink") + END_CAUSES
    counts: Dict[int, Dict[str, float]] = {}

    def bucket(n):
        return counts.setdefault(int(n), dict(intervals=0, gained=0, lost=0, **{k: 0 for k in kinds}))

    for s in segs:
        sizes = [int(x) for x in s.sizes]
        right = int(s.end_idx) >= last or s.event_end in _CENSORED
        for a, b in zip(sizes[:-1], sizes[1:]):
            c = bucket(a)
            c["intervals"] += 1
            if b > a:
                c["grow"] += 1
                c["gained"] += b - a
            elif b < a:
                c["shrink"] += 1
                c["lost"] += a - b
        if not right and sizes:
            c = bucket(sizes[-1])
            c["intervals"] += 1
            end = str(s.event_end)
            if end not in END_CAUSES:
                raise ValueError(f"segment {s.segment_id} ends with unknown event {end!r}; "
                                 f"expected one of {END_CAUSES}")
            c[end] += 1
    rows = []
    for n in sorted(counts):
        c = counts[n]
        expo = c["intervals"] * float(dt)
        row = dict(size=n, intervals=c["intervals"], exposure=expo)
        any_change = 0
        for k in kinds:
            cnt = int(c[k])
            any_change += cnt
            row[f"n_{k}"] = cnt
        for k, cnt in [(k, int(c[k])) for k in kinds] + [("any", any_change)]:
            if expo > 0:
                lo = 0.0 if cnt == 0 else chi2.ppf(float(alpha) / 2, 2 * cnt) / 2 / expo
                hi = chi2.isf(float(alpha) / 2, 2 * cnt + 2) / 2 / expo
                rate = cnt / expo
            else:
                lo = hi = rate = float("nan")
            row[f"rate_{k}"], row[f"rate_{k}_lo"], row[f"rate_{k}_hi"] = rate, lo, hi
        row["mean_chains_gained"] = c["gained"] / c["grow"] if c["grow"] else float("nan")
        row["mean_chains_lost"] = c["lost"] / c["shrink"] if c["shrink"] else float("nan")
        rows.append(row)
    cols = (["size", "intervals", "exposure"] + [f"n_{k}" for k in kinds]
            + [f"rate_{k}{x}" for k in kinds + ("any",) for x in ("", "_lo", "_hi")]
            + ["mean_chains_gained", "mean_chains_lost"])
    df = pd.DataFrame(rows, columns=cols)
    df.attrs.update(dt=dt, alpha=alpha)
    return df


def time_to_target(result, *, dt: float = 1.0, event: str = "threshold",
                   include_first_frame: bool = False) -> pd.DataFrame:
    """Per root: time from its birth to the target, or to dissolution, or censoring.

    Outcome ``target`` for an on-pathway root (:func:`directed_fates`), at the
    first frame in which any target segment reachable from it holds
    ``min_size`` chains (``event="threshold"``) or at the first frame of the
    earliest-starting reachable target segment
    (``event="start"``, the ``frames_to_target`` of :func:`directed_fates`).
    Outcome ``dissolved`` for an off-pathway root, at the first frame after its
    last descendant.  Roots whose line is still alive without a target
    (``uncertain``) are censored at their last observed frame.  Roots present
    in the first frame are left out unless ``include_first_frame`` (their
    birth time is unknown; their clock then starts at the first frame).
    """
    from .lineage import directed_fates, root_target_routes

    _check_dt(dt)
    if event not in ("threshold", "start"):
        raise ValueError("event must be 'threshold' or 'start'")
    cols = ["root_id", "lineage_id", "start_idx", "born_in_first_frame", "initial_size", "fate",
            "outcome", "frames", "time", "observed"]
    df = directed_fates(result)
    if df.empty:
        return pd.DataFrame(columns=cols)
    routes = root_target_routes(result).set_index("root_id")
    rows = []
    for r in df.itertuples():
        if r.fate == "on-pathway":
            k = (routes.at[r.root_id, "frames_to_threshold"] if event == "threshold"
                 else r.frames_to_target)
            outcome, offset = "target", int(k)
        elif r.fate == "off-pathway":
            outcome, offset = "dissolved", int(r.forward_span)
        else:
            outcome, offset = "", int(r.forward_span) - 1
        rows.append(dict(root_id=r.root_id, lineage_id=r.lineage_id, start_idx=int(r.start_idx),
                         born_in_first_frame=bool(r.born_in_first_frame), initial_size=int(r.initial_size),
                         fate=r.fate, outcome=outcome, frames=offset, time=offset * float(dt),
                         observed=bool(outcome)))
    out = pd.DataFrame(rows, columns=cols)
    if not include_first_frame:
        out = out[~out["born_in_first_frame"]].reset_index(drop=True)
    return out


def target_incidence(result, *, dt: float = 1.0, event: str = "threshold",
                     include_first_frame: bool = False) -> pd.DataFrame:
    """Probability that a root has reached the target, or dissolved, by time t.

    Aalen-Johansen incidence of the two outcomes of :func:`time_to_target`
    (``cif_target``, ``cif_dissolved``) with ``survival`` the probability of
    neither.  Treating dissolution as censoring (1 - Kaplan-Meier of the target
    alone) would overstate the chance of reaching the target, so it is not
    offered.  ``attrs`` holds the counts of each outcome.
    """
    tt = time_to_target(result, dt=dt, event=event, include_first_frame=include_first_frame)
    aj = aalen_johansen(tt["time"], tt["outcome"], causes=("target", "dissolved"))
    aj.attrs.update(roots=int(len(tt)), target=int((tt["outcome"] == "target").sum()),
                    dissolved=int((tt["outcome"] == "dissolved").sum()),
                    censored=int((tt["outcome"] == "").sum()), dt=dt, event=event)
    return aj
