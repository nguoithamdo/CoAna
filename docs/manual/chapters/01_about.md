# What CoAna is for

A molecular dynamics run of an aggregating or condensing system produces a trajectory in which chains meet, stick together, exchange partners and come apart again. The usual summaries — the largest cluster size, the number of contacts, the fraction of bound chains — say what the box looked like at each moment, but not which assembly became the large one, whether it did so by growing or by absorbing another assembly, or how long any of them lasted.

CoAna follows the individual oligomers. It turns a trajectory into a record in which every oligomer has an identity through time, every change of that identity is a named event, and every quantity derived afterwards — lifetimes, fates, rates, contact chemistry — refers back to that record.

Three questions set the design.

**Which oligomers mattered?** In a run that ends with one large assembly, that assembly had a history. Some of the oligomers that existed early became part of it; others dissolved, or stayed small until the run ended. CoAna labels each history *on-pathway*, *off-pathway* or *uncertain* by a rule the user states, and the rule is recorded with the result.

**How long do things last?** An oligomer that is still alive when the trajectory ends has an unknown lifetime; only a lower bound is known. An oligomer that already existed in the first analysed frame has an unknown age. Treating either as an exact measurement biases every average. CoAna estimates lifetimes with the censoring-aware methods used for the same problem elsewhere, so a short run and a long one can be compared.

**Can the analysis be repeated?** Every number CoAna prints can be recomputed from the cache file and the options recorded inside it. The cache stores the contact maps, not the coordinates, which is what makes the second stage fast enough to repeat with different thresholds.

## What CoAna does not do

- It does not run simulations and does not judge whether the force field or the sampling is appropriate.
- It does not decide what a contact is. The cutoff, the contact rule and the minimum oligomer size are the user's choices, and different choices give different oligomers.
- It does not test whether a system has phase-separated. The dense-phase tools measure a density field that the user interprets.
- It does not replace visual inspection. Every figure in this manual was looked at before it was published, and so should yours be.

## How the manual is organised

Chapter 2 installs CoAna and checks the installation. Chapter 3 explains the concepts the rest of the manual uses: contacts, clusters, segments, events, lineages, fates and censoring. Chapter 4 is a quick start of five commands. Chapters 5 to 7 are worked examples that run from a trajectory to a finished analysis, each on a system this manual builds, so every command can be run exactly as printed. Chapter 8 shows every figure CoAna draws and says when each is the right one. Chapter 9 is the Python interface, chapters 10 and 11 the command and column references, and chapter 12 what to do when something goes wrong.

Every command in this manual was run while the manual was built, and its output is the real output. A command that fails stops the build.

## Conventions

A line beginning with `$` is a shell command; the lines after it are what it printed. Paths are shown relative to the working directory. The analysis in this manual uses `coana`, which is installed with the package; `python -m oligomer_analysis` is the same program when the command is not on the path.

Lengths in a cache are in **ångström**, including the radius of gyration. Times are in **analysed frames** unless a time step was given, in which case they are in the unit that was given with it. A cache does not store the trajectory's time step, so CoAna never guesses it: a figure or table shows physical time only when you supply `--dt` or `--time-per-frame`.
