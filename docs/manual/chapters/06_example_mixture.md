# Worked example: two species in one box

A mixed system asks different questions. Which species ends up inside the assembly? Which part of one sequence touches which part of the other? Is the minority species built into the product, or does it help and leave?

The demo mixture is 12 chains of species A (8 residues) and 6 of species B (4 residues) over {{value: demo_mixture_frames}} frames. B joins the A assemblies as they grow.

## Stage A with species

{{run: precompute_mixture | head=8}}

`--species A:12x8,B:6x4` replaces the single-species layout options: 12 chains of 8 residues called A, then 6 chains of 4 residues called B. Two extra flags ask Stage A to keep information that cannot be added later:

- `--contact-classes` bins every inter-chain residue contact into hydrophobic, polar and salt-bridge channels while the residue pairs are still in memory. Without it, `coana chemistry` has nothing to work from, because the pair list is discarded once contacts have been counted per chain.
- `--hotspot-blocks 4` keeps a residue-block-resolved contact map between species, which is what `coana hotspots` reads.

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

With `--hotspot-blocks N`, each chain is divided into N blocks along the sequence, and the table gives the contacts between block *i* of one species and block *j* of the other, with the enrichment over what random pairing would give. In a real system this is where a sticker region shows itself.

## Is the guest incorporated, catalytic, or a bystander?

{{run: mechanism | head=20}}

Every visit a guest chain makes to an assembly is classified by its relation to the moment the assembly commits — reaches the commitment size and holds it:

| Role | The guest was |
|---|---|
| incorporated | present at commitment and still there at the end |
| catalytic | present at commitment, then left |
| pre-commitment | present before commitment and gone by then |
| bystander | present only after commitment |

The distinction between *incorporated* and *catalytic* cannot be drawn from a composition count: both show the guest inside the assembly. It needs the visit history, which is why this command reads the lineage record rather than the contact maps alone.

## Comparing runs

Two runs of the same system with different options, or two different systems, are summarised in one table:

{{run: compare | head=14}}

The grouped form reports which descriptor columns vary *within* a group, so pooling two conditions into one mean is visible rather than silent. This matters: averaging runs that differ in concentration or in crowder content produces a number that describes neither.

`coana compare-roots` answers a narrower question — whether two analyses of **the same** trajectory found the same roots:

{{run: compare_roots | head=16}}

Here the cache is compared with itself, so every root matches; that is the sanity check. Run against a cache built with a different cutoff, or with a stride, it says whether the lineages you are about to quote survive the choice of rule.
