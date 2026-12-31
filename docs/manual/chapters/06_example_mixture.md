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

Each frame is one row. The counts are over all the clusters of that frame — how many chains of each species are bound and free, how many oligomers hold one species only, how many hold several — and the composition columns describe one chosen cluster, the largest by the size rule in force, so a cluster of six chains is not just "size 6" but, say, four A and two B. The individual composition of every other cluster of that frame is not in this table; for that, read the per-lineage or per-segment tables, which carry a composition per oligomer.

## Recruitment, as a microscopy experiment would report it

{{run: partition | head=14}}

The partition coefficient is the mole fraction of the species inside the largest assembly divided by its mole fraction in the box. A value of 1 means the species is present in the assembly in the same proportion as everywhere else; above 1 means it is recruited. This is the quantity a recruitment measurement reports, which is why CoAna reports it in the same form rather than as a raw count.

## The chemistry of the interface

{{run: chemistry | head=18}}

Inter-chain contacts are split into channels by residue chemistry. The table says which interactions hold the assembly together, and the per-lineage version says whether the on-pathway oligomers differ in that respect from the off-pathway ones.

{{file: out/chemistry.csv | head=6}}

## Which residues touch which

{{run: hotspots | head=16}}

With `--hotspot-blocks N` the trajectory is divided into N time blocks as equal as the frame count allows — 30 frames in four blocks gives 8, 8, 7 and 7 — and for each block CoAna keeps the full residue-by-residue contact map between the two species. What is printed and what is written differ, deliberately: the screen shows the residue *pairs* carrying the most contacts, while the CSV written with `-o` is the per-residue profile (`resid`, `species`, `partner`, `contacts`, `fraction`), which says how much of the interface each residue carries but not which residue it faced. `coana hotspots --regions` groups residues into named stretches of the sequence and reports each region's share and its enrichment over its length. In a real system this is where a sticker region shows itself, and comparing the blocks says whether it was there from the start.

## Is the guest incorporated, catalytic, or a bystander?

{{run: mechanism | head=20}}

Every visit a guest chain makes to an assembly is classified by its relation to the moment the assembly commits — reaches the commitment size and holds it:

| Role | The guest was |
|---|---|
| incorporated | present when the assembly committed, and still there at the end |
| catalytic | present at commitment, then left, and the assembly held at least as many host chains at the end of the follow-up window as when it left |
| transient | present at commitment, then left, and the assembly held fewer host chains at the end of that window |
| pre-commitment | gone before a commitment attributed to the visit, and the assembly gained at least `growth_min` host chains while it was there |
| bystander | no commitment attributed to the visit, and the assembly gained fewer than `growth_min` host chains while the guest was there; also a guest gone before a commitment with less growth than that |
| passenger | joined an assembly that had already committed |
| promoting | no commitment attributed to the visit, and the assembly gained at least `growth_min` host chains during it |

Three numbers in that table are settings, and all three have defaults worth knowing.

- **`growth_min` (1 chain)** is the whole difference between *promoting* or *pre-commitment* and *bystander*. The growth it compares against is the assembly's **peak** during the visit minus its size when the guest arrived, not its size when the guest left: an assembly that goes 3 -> 5 -> 3 gained 2 by this rule, even though the guest leaves it no larger than it found it.
- **`after_window` (10 frames)** is how far the assembly is followed after the guest leaves, and *catalytic* compares the two ends of that window only. An assembly that shrinks and then recovers inside it is still catalytic: the rule is about the net, not about never shrinking. An assembly that dissolves inside the window holds no host chains, so `host_growth_after` is minus the host count at exit and the visit is *transient*: a visit whose assembly fell apart two frames after the guest left is not catalytic. The comparison is left missing only where the trajectory itself ends inside the window, so nobody could see what the assembly did next.
- **`end_tolerance` (1 frame)** decides "still there at the end". A guest absent from the final frame alone still counts as surviving, so *incorporated* means present to within that tolerance.

**Which commitments count.** By default each visit is followed along the assembly's own branch, and commitment means `commit_size` host chains held for `commit_duration` consecutive frames. A commitment that begins only after the guest has left is *not* attributed to the visit: it is recorded in `later_commit_idx`, and the visit keeps the label its own growth earns, which for a visit with no growth is *bystander*, not *promoting*. Following the whole lineage instead (`mode="lineage"`) attributes that later commitment and takes the first frame at or above `commit_size`, without the consecutive-frame test, so `committed` can be true there and false on the same visit in branch mode. The two modes answer different questions, so read `committed` and `later_commit_idx` together rather than either alone.

Every one of these is a rule over reported numbers. `coana mechanism` prints the counts and shares of the roles and the exchange summary; the reason for each individual visit is written to the per-visit CSV (`coana mechanism ... -o residences.csv`), so a reader can disagree with the rule rather than with a verdict. *Catalytic* is a statement about the order of events, not a measured effect on a rate. The distinction between *incorporated* and *catalytic* cannot be drawn from a composition count: both show the guest inside the assembly. It needs the visit history, which is why this command reads the lineage record rather than the contact maps alone.

## Comparing runs

Two runs of the same system with different options, or two different systems, are summarised in one table:

{{run: compare | head=14}}

The grouped form reports which descriptor columns vary *within* a group, so pooling two conditions into one mean is visible rather than silent. This matters: averaging runs that differ in concentration or in crowder content produces a number that describes neither.

`coana compare-roots` answers a narrower question — whether two analyses of **the same** trajectory found the same roots:

{{run: compare_roots | head=16}}

Here the cache is compared with itself, so every root matches; that is the sanity check. Run against a cache built with a different cutoff, or with a stride, it says whether the lineages you are about to quote survive the choice of rule.
