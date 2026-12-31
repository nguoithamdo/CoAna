# Reproducibility, provenance and citation

## What a cache records about itself

A cache is not only contact maps. `meta` holds the engine and its version, the contact rule and cutoff, the intra-chain exclusion, the chain layout, the species map, the frames analysed, whether periodic images were used, and the box. `coana info` prints it. Two analyses that disagree can therefore be compared on what they actually did, rather than on what someone remembers doing.

The Stage B options are not written into the CSV files themselves. `coana report` records them inside the report itself: the page holds a JSON block with the configuration and, beside it, the command that rebuilds the report, naming any setting no option can set. Nothing is written next to the HTML file, so keeping the page keeps the settings. For the other commands, the options live in the command line you ran, so keep it with the table — the next section says how.

## Making an analysis repeatable

1. **Keep the cache, not just the tables.** It is far smaller than the trajectory and every table can be rebuilt from it.
2. **Record the Stage B options with the result.** Keep the command line itself beside the table, in a shell script or a makefile; `coana report` is the one command that writes its settings out, in the JSON block and the regeneration command inside the page.
3. **Say which version produced it.** `coana version` prints the package and the engine. A fixed version in an environment file is better than "the latest".
4. **Check that the conclusion survives the rule.** Rebuild with a different `--inter-thresh`, a different `--min-size`, or a stride, and compare with `coana compare-roots`. A conclusion that changes with the threshold is a conclusion about the threshold.
5. **Do not pool runs that differ.** `coana compare --group-by` reports which descriptor columns vary inside a group, so that a mean over two conditions is visible rather than silent.

## Random numbers

Only the small-world index uses random numbers, to build the reference networks it compares against. `--seed` fixes them, and `--n-rand` sets how many are used. Everything else in CoAna is deterministic: the same cache and the same options give the same numbers.

## Citing CoAna

{{run: citations}}

`coana citations` prints the references for the methods that were actually used, so a paper cites the estimator it ran rather than a general list. The package itself has a DOI for each release; `CITATION.cff` in the repository holds the current one.
