# When something goes wrong

## Messages CoAna raises on purpose

**"No periodic box in this trajectory."** Contacts were computed, or refused, without periodic images. With whole molecules this misses every contact across a box face; with wrapped coordinates it invents contacts between chains that are really far apart. Use a trajectory that carries the box (XTC, TRR, GRO, or `CRYST1` in every PDB model), or `--broadcast-box` for a PDB whose box appears only on the first model, or `--fallback-box a,b,c` to supply it. `--allow-no-box` says you have understood the consequence.

**"needs a cache built with `precompute --contact-classes`."** The residue-pair list is discarded once contacts have been binned to chains, so the chemistry channels cannot be reconstructed from an existing cache. Stage A has to be run again with that flag.

**"needs a cache built with `--hotspot-blocks N`."** The same situation for the residue-resolved contact maps: they are accumulated in N equal time blocks while Stage A runs, and cannot be recovered afterwards.

**`converged` exits with status 1.** This is not an error. The run has not reached a steady state by the test's criteria, and the non-zero status lets a sweep flag its own runs. Read the printed Geweke statistic and drift slope.

**`mechanism` says the cache has only one species.** Guest roles are defined by the relation between two species. A single-species cache cannot have a guest.

## Results that look wrong

**Everything is one giant cluster.** The cutoff or `--inter-thresh` is too permissive, or the coordinates are wrapped and the box is wrong. Check `coana info` for the box, then look at the contact count per frame in the `*_contact_stats.csv` that Stage A wrote: a number close to every pair being in contact means the rule, not the physics.

**Almost every lineage is "uncertain".** The run ended before the question could be settled, or the target state is too demanding. Lower `--min-size`, shorten `--min-duration`, or accept that this run cannot answer the question. Raising `min_contribution` makes this worse, not better.

**Mean lifetimes look short.** Check how many records are right-censored (`right_censored` in the lifetimes table). If many oligomers were still alive at the end, their lifetimes are lower bounds and any plain average is biased downwards. Use the Kaplan–Meier estimate from `coana survival`, which accounts for them.

**Per-size rates swing wildly between neighbouring sizes.** Look at `exposure` and `intervals` for those rows. A rate computed from a few intervals carries almost no information, and its confidence bounds say so.

**Two analyses of one run disagree about the lineages.** They probably used different rules. `coana compare-roots` matches the roots of the two analyses and reports which of them survive; that is the measurement of how much a conclusion depends on the threshold.

**The transition matrix has a row of zeros.** No step out of that size was ever observed, which happens when the size occurs only in the final frame; an oligomer that holds its size instead counts on the diagonal, because a step from a size to itself is a transition here. A row of zeros is different from "the probability is zero", and CoAna leaves it at zero rather than normalising it to something.

## Practical problems

**Stage A is slow.** It is proportional to frames × chains². Use `--frames` with a stride first, check that the analysis says what you expect, then run every frame. `--parallel process --n-jobs N` spreads frames across cores, and `--checkpoint-every` makes a long run resumable.

**Stage A runs out of memory.** The cache holds one `nseg × nseg` integer matrix per frame. For many chains and many frames that is large; a stride, a frame range, or splitting the trajectory keeps it in hand. Running with `--parallel process --n-jobs N` multiplies the working set by N.

**A command fails on Windows with an encoding error.** CoAna escapes characters a console cannot print, so this should not happen; if it does, the version is older than 3.10.2. `set PYTHONIOENCODING=utf-8` is a workaround in the meantime.

**A figure has overlapping labels.** Report it. Run `audit_figure(fig)` (chapter 8) and include what it prints: the build checks every figure CoAna ships, so an overlap is a bug and not something you should have to work around.

**A table has a column this manual does not describe.** `column_docs.describe(name)` is the first place to look, and a column it does not know is worth reporting too.

## Reporting a problem

<https://github.com/nguoithamdo/CoAna/issues>. What helps most:

- the exact command and the full message,
- the output of `coana version` and of `coana info` on the cache,
- how the chains are laid out in your system,
- whether the trajectory carries a box.

A cache with the coordinates removed is usually enough to reproduce a Stage B problem, and does not disclose a trajectory that is not yours to share.
