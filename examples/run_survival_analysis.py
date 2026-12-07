# Copyright (c) 2026 Nguyen Truong Co
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Lifetimes, competing ends, per-size rates and time to target (GUIDE.md, sections 18-19).

Usage: python run_survival_analysis.py cache.npz [time_per_frame]
"""
import sys

from oligomer_analysis import (
    TargetStateConfig,
    build_lineages_from_cache,
    lifetime_survival,
    load_cache,
    root_target_routes,
    segment_lifetimes,
    size_event_rates,
    target_incidence,
    time_to_target,
)

cache_file = sys.argv[1] if len(sys.argv) > 1 else "cache_cut6.5.npz"
dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0   # time between analysed frames

cache = load_cache(cache_file)
result = build_lineages_from_cache(
    cache,
    inter_thresh=1,
    cluster_min_size=2,
    target_config=TargetStateConfig(min_size=10, min_duration=5, min_contribution=0.70),
)

# One row per segment: lifetime, how it ended, censoring.
life = segment_lifetimes(result, dt=dt)
print(life["end_event"].value_counts())

# Kaplan-Meier survival and the incidence of each end, by size at formation.
km = lifetime_survival(result, dt=dt, size_bins=[2, 5, 10])
for group, summary in km.attrs["groups"].items():
    print(group, summary)
print("log-rank:", km.attrs.get("logrank"))

# Events per unit time spent at each size, with exact Poisson limits.
rates = size_event_rates(result, dt=dt)
print(rates[["size", "intervals", "rate_grow", "rate_merge", "rate_death", "rate_any"]])

# Per root: reaching the target competes with dissolving.
roots = time_to_target(result, dt=dt)
print(roots["outcome"].value_counts())
incidence = target_incidence(result, dt=dt)
print(incidence[["time", "cif_target", "cif_dissolved"]].tail(1))

# How each root reached the target: own growth, or a merger with a large outside cluster.
routes = root_target_routes(result)
print(routes[["root_id", "reaches_target", "frames_to_threshold", "merged_with_outside_large"]].head(20))

km.to_csv("survival.csv", index=False)
rates.to_csv("size_event_rates.csv", index=False)
roots.to_csv("time_to_target.csv", index=False)
routes.to_csv("root_routes.csv", index=False)
