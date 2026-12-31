# The Python interface

Everything the commands do is available from Python, and a few things are only available there: custom figures, a loop over many runs with your own logic, and any analysis that needs the record rather than a table.

## The shape of a session

{{run: api_basics}}

Three objects carry everything:

- **`ContactCache`** — what Stage A wrote: `frames`, `cmaps` (residue contacts per chain pair per frame), `seg_centers`, `boxes` and `meta`, which holds the options used.
- **`LineageTrackingResult`** — what Stage B built: `segments`, `events`, `lineages`, `frames_clusters`, and the warnings the build raised.
- **`PlotCalibration`** — how figures are drawn: the time step, the size axis, the figure width.

A cache is loaded, never rebuilt, unless you are starting from a trajectory:

```python
import oligomer_analysis as oa

cache = oa.load_cache("out/growth.npz")                    # existing cache
cache = oa.precompute_cache(...)                           # from a trajectory
every_second = oa.subset_cache_by_indices(cache, range(0, len(cache.frames), 2))
window = oa.subset_cache_by_frames(cache, range(10, 31))   # by trajectory frame number
```

## Tables instead of files

Each command's table is a function that returns a DataFrame, so a sweep does not have to go through CSV files:

```python
from pathlib import Path

import oligomer_analysis as oa

rows = []
for path in sorted(Path("runs").glob("*.npz")):
    cache = oa.load_cache(str(path))
    result = oa.build_lineages_from_cache(cache, inter_thresh=1, cluster_min_size=2)
    summary = oa.lineage_summary_dataframe(result)
    # A control in which nothing aggregated is a legitimate run, and its summary
    # has no rows and therefore no columns: ask for them only when there are.
    rows.append({
        "run": path.stem,
        "lineages": len(result.lineages),
        "on_pathway": int((summary["classification"] == "on-pathway").sum()) if len(summary) else 0,
        "max_size": int(summary["max_size"].max()) if len(summary) else 0,
    })
```

Nothing in that loop reads a trajectory, so a sweep over fifty runs takes seconds once the caches exist.

## A figure of your own

{{run: api_figure}}

Most plotting functions return `(fig, ax)`, or a tuple beginning with the figure, so the figure can be combined with your own axes, annotated, or saved in several formats at once. A few return the thing they computed instead — `plot_size_transition_matrix` returns the matrix it drew, and `draw_transition_graph_from_prob` the graph — and those draw into the axes you pass them, so take the figure from your own `plt.subplots()` rather than from the return value. `save_figure` writes each format at 600 dpi with the fonts embedded.

To draw on an axis you created yourself, use the style context manager, which leaves the user's own matplotlib settings untouched:

```python
import matplotlib.pyplot as plt
from oligomer_analysis.plotting_common import coana_style, figure_size, time_axis

with coana_style():
    fig, ax = plt.subplots(figsize=figure_size("single", 2.2))
    x, label = time_axis(cache.frames, style)      # frames -> ns, and the axis label
    ax.plot(x, cache.n_bound / cache.meta["nseg"], drawstyle="steps-post")
    ax.set_xlabel(label)
    ax.set_ylabel("Fraction of monomers bound")
```

## Reference

{{include: api_reference}}
