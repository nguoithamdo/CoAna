# Worked example: two species in one box

A mixed system asks different questions. Which species ends up inside the assembly? Which part of one sequence touches which part of the other? Is the minority species built into the product, or does it help and leave?

The demo mixture is 12 chains of species A (8 residues) and 6 of species B (4 residues) over {{value: demo_mixture_frames}} frames. B joins the A assemblies as they grow.

## Stage A with species

{{run: precompute_mixture | head=8}}

`--species A:8x12,B:4x6` replaces the single-species layout options: it reads as beads first, then count, so this is 12 chains of 8 beads called A, then 6 chains of 4 beads called B. Writing it the other way round (`A:12x8`) is accepted, because 12 chains of 8 beads and 8 chains of 12 beads occupy the same atoms, and every chain is then cut in the wrong place. Two extra flags ask Stage A to keep information that cannot be added later:

- `--contact-classes` bins every inter-chain residue contact into hydrophobic, polar and salt-bridge channels while the residue pairs are still in memory. Without it, `coana chemistry` has nothing to work from, because the pair list is discarded once contacts have been counted per chain.
- `--hotspot-blocks 4` keeps a residue-resolved contact map between the species in each of 4 equal time blocks, which is what `coana hotspots` reads. The blocks are stretches of the trajectory, not of the sequence, so an interface that forms late can be told from one that was there at the start.

Both increase the cache size. Ask for them when the question needs them.

## Which species is where

{{run: species | head=20}}

The composition of each cluster is reported per species, so a cluster of six chains is not just "size 6" but, say, four A and two B.

## Recruitment, as a microscopy experiment would report it

{{run: partition | head=14}}

The partition coefficient is the mole fraction of the species inside the largest assembly divided by its mole fraction in the box. A value of 1 means the species is present in the assembly in the same proportion as everywhere else; above 1 means it is recruited. This is the quantity a recruitment measurement reports, which is why CoAna reports it in the same form rather than as a raw count.

## The chemistry of the interface

{{run: chemistry | head=18}}

Inter-chain contacts are split into channels by residue chemistry. The table says which interactions hold the assembly together, and the per-lineage version says whether the on-pathway oligomers differ in that respect from the off-pathway ones.

{{file: out/chemistry.csv | head=6}}

## Which residues touch which

{{run: hotspots | head=16}}

With `--hotspot-blocks N` the trajectory is divided into N equal time blocks, and for each block CoAna keeps the full residue-by-residue contact map between the two species. The table gives the residue pairs that carry the most contacts; `coana hotspots --regions` groups residues into named stretches of the sequence and reports each region's share and its enrichment over its length. In a real system this is where a sticker region shows itself, and comparing the blocks says whether it was there from the start.

## Is the guest incorporated, catalytic, or a bystander?

{{run: mechanism | head=20}}

Every visit a guest chain makes to an assembly is classified by its relation to the moment the assembly commits — reaches the commitment size and holds it:

| Role | The guest was |
|---|---|
| incorporated | present when the assembly committed, and still there at the end |
| catalytic | present at commitment, then left, and the assembly did not shrink afterwards |
| transient | present at commitment, then left, and the assembly then lost host chains |
| pre-commitment | gone before a commitment that is attributed to the visit, but the assembly grew while it was there |
| bystander | no commitment attributed to the visit, and little growth |
| passenger | joined an assembly that had already committed |
| promoting | the assembly grew during the visit, and no commitment is attributed to it |

**Which commitments count.** By default each visit is followed along the assembly's own branch, and a commitment that begins only after the guest has left is *not* attributed to the visit: it is recorded in `later_commit_idx`, and the visit is still *promoting*. Following the whole lineage instead (`mode="lineage"`) attributes that later commitment, and the same visit becomes *pre-commitment*. The two modes answer different questions, so read `committed` and `later_commit_idx` together rather than either alone.

Every one of these is a rule over reported numbers. `coana mechanism` prints the counts and shares of the roles and the exchange summary; the reason for each individual visit is written to the per-visit CSV (`coana mechanism ... -o residences.csv`), so a reader can disagree with the rule rather than with a verdict. *Catalytic* is a statement about the order of events, not a measured effect on a rate. The distinction between *incorporated* and *catalytic* cannot be drawn from a composition count: both show the guest inside the assembly. It needs the visit history, which is why this command reads the lineage record rather than the contact maps alone.

## Comparing runs

Two runs of the same system with different options, or two different systems, are summarised in one table:

{{run: compare | head=14}}

The grouped form reports which descriptor columns vary *within* a group, so pooling two conditions into one mean is visible rather than silent. This matters: averaging runs that differ in concentration or in crowder content produces a number that describes neither.

`coana compare-roots` answers a narrower question — whether two analyses of **the same** trajectory found the same roots:

{{run: compare_roots | head=16}}

Here the cache is compared with itself, so every root matches; that is the sanity check. Run against a cache built with a different cutoff, or with a stride, it says whether the lineages you are about to quote survive the choice of rule.
