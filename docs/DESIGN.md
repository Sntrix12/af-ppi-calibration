# Design decisions

## Positive set: X-ray structures only

**Decision.** The positive set contains X-ray diffraction structures and
nothing else. Cryo-EM, NMR and every other experimental method are excluded.

**This filter began as an accident and was made deliberate afterwards.** The
original search filtered on `rcsb_entry_info.diffrn_resolution_high.value`
≤ 3.5 Å. That attribute is X-ray-specific: RCSB populates it only for
diffraction experiments, so every cryo-EM and NMR entry carries no value and
was dropped by the comparison without ever being evaluated. Nothing in the
query said "X-ray" and nothing in the returned counts announced that a method
filter had been applied. The exclusion was total, silent, and unintended. An
explicit `exptl.method = X-RAY DIFFRACTION` condition was added later, once
the behaviour of the resolution attribute was understood.

**Adding that condition changed the result.** The search goes from 6,530
entries to 6,529. The single entry it removes is `7QAC`, "The T2 structure of
polycrystalline cubic human insulin", whose only experimental method is
`POWDER DIFFRACTION`. It passed the resolution filter with
`diffrn_resolution_high` = 2.29 Å, because RCSB populates that attribute for
diffraction experiments in general and not for single-crystal X-ray in
particular. One entry in 6,530 is a negligible change to the dataset and the
most important sentence in this section: **it is direct evidence that the
accidental filter and the deliberate filter were not the same filter.** The
resolution attribute was a good proxy for "X-ray" and it was not an exact
one, and nothing in the pipeline would ever have reported the difference.

Had the two agreed exactly, the point would stand anyway — an accidental
filter and a deliberate filter can produce an identical dataset, and only one
of them is science — but here they did not even agree. Before the condition
was added, the dataset was not wrong; it was unjustified. The restriction
existed, shaped every downstream number, and could not have been defended,
because nobody had chosen it. It would have reached the write-up as a
property of the data rather than as a decision about the data.

**Nothing downstream was rebuilt.** Four entries distinguish the candidate
formulations of this condition, and none of them reached the final 160.
`7QAC` was dropped before the 30% cluster dedup, by the minimum-chain-length
filter (its two chains are insulin A and B, 21 and 30 residues, and anything
with a chain under 50 is removed). Of the three joint-method
structures, only `9HH6` survived into the 1,021-pair pool, and the sampling
did not draw it. The 160 positives are single-method X-ray structures under
either formulation, so the correction is to the stated design and to the
entry count, not to the data.

**Which attribute.** `exptl.method` is used rather than
`rcsb_entry_info.experimental_method`. The two disagree on four entries and
disagree in opposite directions. `exptl.method = X-RAY DIFFRACTION` drops
`7QAC`, the one entry in the set that is not single-crystal X-ray, and keeps
`8EYP`, `8W6X` and `9HH6`, which are genuine X-ray structures that also had a
second experiment (neutron diffraction twice, solution scattering once) and
whose diffraction resolution is therefore trustworthy.
`rcsb_entry_info.experimental_method = X-ray` does the reverse: it keeps the
powder-diffraction entry, because RCSB files that under the `X-ray` category,
and discards all three joint-method structures, because their category is
`Multiple methods`. That is backwards on both counts. Both attribute names
were verified against the live search schema at
`search.rcsb.org/rcsbsearch/v2/metadata/schema` before use.

**Reasoning.** Resolution does not mean the same thing across methods. A
2.5 Å crystal structure and a 2.5 Å cryo-EM map are not interchangeable
statements about coordinate reliability, and NMR structures have no
resolution at all, so a single numeric quality gate cannot be applied across
methods without quietly comparing unlike things. Restricting to one method
keeps "≤ 3.5 Å" meaning one thing throughout. Within the size range this
benchmark uses, cryo-EM also contributes few complexes — the 350-residue
per-chain cap puts the ceiling near 77 kDa, well below where single-particle
cryo-EM is typically applied — and the entries it does contribute at that
size are atypical of the method.

**Rejected alternative.** Admit cryo-EM and NMR with a per-method quality
gate: a resolution cut for diffraction and cryo-EM, and some other criterion
for NMR. Rejected because it multiplies judgment calls without buying much.
Each method would need a defensible threshold, the thresholds would not be
comparable to one another, and the NMR criterion would be close to arbitrary.
Because few cryo-EM entries pass the 350-residue cap anyway, the gain in
breadth is small while the heterogeneity introduced is not — and the method
would then be a confound inside the positive set, since any difference in
AlphaFold confidence between a crystal structure and a cryo-EM structure
would be indistinguishable from the interaction signal being measured.

**Consequence.** Cryo-EM is where large assemblies and membrane complexes
live. Excluding it pushes the positive set further toward small, soluble,
globular domains — which is the same direction the 350-residue per-chain cap
already pushes it. The two filters are not independent and they do not
cancel: they compound. The positive set is therefore narrower than "protein
complexes", and the headline degradation curve from tier 1 to tier 4 is a
statement about small soluble globular protein pairs solved by
crystallography. Membrane-protein interfaces and large-assembly interfaces
are absent from the benchmark, and no result here extrapolates to them.

For Tiers 1 and 3, this bias limits what the result is *about* without
biasing the comparison itself. Those negatives are re-paired from the same
chains as the positives (see `scripts/04_build_negatives.py`), and their
organism composition is close to the positives' or matched to it by
construction, so both classes inherit the structural restriction equally and
it neither inflates nor deflates AUROC. For those two tiers, state it as a
scope limit rather than a source of error.

**That does not hold for Tiers 2 and 4.** Both are drawn from the same chain
pool but neither matches the positives' composition: Tier 2 is 95.0% human
and Tier 4 is 65.0%, against 35.0% for the positives, and Tier 4's chains are
shorter. Sharing a chain pool does not make a tier matched. Those two
mismatches do bias the comparison, with a direction, and they are set out
under "Limitations" below, which is where the scope limit above and the
composition biases are treated together.

## Cross-arm comparability

Scores come from two prediction arms, harvested by two scripts into one
schema:

| arm | predictor | harvester | output |
|---|---|---|---|
| `af3_server` | AlphaFold Server (AlphaFold 3) | `scripts/07_harvest_scores.py` | `data/final/scores_blind_af3.csv` |
| `colabfold` | ColabFold (AlphaFold 2-Multimer v3) | `scripts/08_harvest_colabfold.py` | `data/final/scores_blind_colabfold.csv` |

Both write the same 21 columns, `source` first, so the two files concatenate.
**Concatenating them is not the same as pooling them.** The two arms do not
even have the same row grain (below), and the columns after that either mean
different things in the two arms or exist in only one. Any analysis that
crosses arms has to say which of these applies, and any figure that mixes them
has to be split or faceted by `source`.

### Row grain: five AlphaFold Server rows per job, one ColabFold row

AlphaFold Server returns **five diffusion samples per job**, each with its own
`summary_confidences_N.json` and its own `full_data_N.json`. Script 07 keeps
all five, one row each, with `model_index` 0–4. ColabFold was run with
`num_models=1`, so script 08 writes a single row per job, at `model_index` 1.

The decision to keep all five, rather than reduce each job to its best model,
is deliberate: the five samples are the only direct measurement of how stable
a confidence score is for a given pair, and this benchmark is about exactly
that stability. Reducing first would have destroyed the measurement before it
was looked at. Measured on the first 60 AlphaFold Server jobs:

| ipTM across the five samples of one job | median | p90 | max |
|---|---|---|---|
| SD (population, ddof=0) | 0.008 | 0.038 | 0.107 |
| range (max − min) | 0.020 | 0.101 | 0.230 |

**15 of 60 jobs (25%) move more than 0.05 in ipTM between samples of the same
pair**, and the widest moves 0.23 (`job_0029`, 0.17 → 0.40). The server rounds
ipTM to two decimals, so all of these are quantised in steps of 0.01; an SD of
0.000 means the five samples agreed to two decimals, not that the predictions
were identical. Script 07 prints this table at the end of every run.

**Consequences, none of them optional:**

- `job_name` is not a unique key. The key is (`source`, `job_name`,
  `model_index`).
- Any count, median or AUROC taken over the raw concatenation is weighted 5:1
  toward the AlphaFold Server arm. Anything that treats one row as one pair
  must select one row per job first.
- **The headline uses sample 0; the spread is reported separately.** Sample 0
  is `ranking_score`-best in 60 of 60 jobs — read from the data, not assumed
  from file order — so it is the server's own best model, which is the number
  a user of AlphaFold Server would actually see. Using the per-job *mean* ipTM
  instead would report a figure no user ever sees and would quietly smooth
  away the instability that is itself a finding; using the per-job *max* would
  reward each pair for whichever sample happened to look best, which is the
  optimism this benchmark exists to measure. So: sample 0 for separation
  (AUROC, AP, per-tier degradation), and the SD and range above reported
  alongside it as a second result, not folded into the first.
All of that is implemented in `scripts/09_analyse.py` rather than left to
whoever reads the CSV:

- Selection happens in one function, `select_sample()`, and its rule is
  printed in full under "SAMPLE SELECTION" on every run — never left implicit
  in a filter.
- **The rule is per arm, not global.** An arm that already has one row per job
  is passed through *unfiltered*; only an arm that really has several rows per
  job is reduced, and then only to `--sample` (default 0), refusing outright
  if that index is missing for any of its jobs. This matters because the
  ColabFold arm's `model_index` is 1: a global `model_index == 0` filter would
  delete that entire arm and then report an empty analysis instead of an
  error. The code is built so that cannot happen, and a test confirms that a
  mixed frame run at `--sample 0` keeps all 280 ColabFold rows and reduces the
  AF3 arm to one row per job.
- The duplicate-row guard now checks the full key `(source, job_name,
  model_index)`. Repeating that key means the same sample of the same pair
  twice, which is the thing that would actually double-count.
- Coverage counts and per-group counts are taken over distinct `job_name`, so
  five AF3 rows do not read as five pairs.
- **The sensitivity check runs every time.** "SAMPLE SENSITIVITY" recomputes
  the whole tier 1→4 curve on every sample index and prints the curves side by
  side, flagging any metric whose t1−t4 drop changes sign between samples, or
  moves by more than 0.05. Point estimates only — the question is whether the
  curve moves, and the interval widths are in the main table.

### Columns that are not like for like

**`mean_plddt` — averaged over atoms in one arm, residues in the other.**
AlphaFold Server reports pLDDT per atom (`atom_plddts` in the full-data JSON),
so script 07 averages over atoms. ColabFold reports pLDDT per residue
(`plddt` in the scores JSON), so script 08 averages over residues. Per-atom
averaging weights each residue by how many atoms it has, so large side chains
pull the mean; per-residue averaging weights every residue equally. The
resulting offset is systematic within each arm, and its size has not been
measured here. Do not compare `mean_plddt` across arms, or threshold it with
one cutoff for both, without first quantifying the gap on the same structures.

**`msa_depth` and `msa_depth_paired` — both arms have both, counted
differently in each.**
AlphaFold Server writes two alignment files per job, an unpaired and a paired
MSA, so both depths are read straight off: `msa_depth` is the unpaired count,
`msa_depth_paired` the paired one. ColabFold writes a single merged `.a3m`, so
`msa_depth` is that file's sequence count and `msa_depth_paired` is **derived
from the header structure of that merged file** rather than read from a field
— the rule, its safeguards and its two known failure modes are in "MSA depth"
below and in the header of `scripts/08_harvest_colabfold.py`. Both columns are
per-job, not per-sample — AlphaFold Server builds the alignment once and
diffuses all five samples from it — so the same two numbers repeat on all five
rows of an AF3 job. Neither column is comparable across arms, and each carries
a caveat (a 50,000 cap on one side, 21 unpairable jobs and 84 uncounted ones
on the other); see below before using either.

**`ranking_score` — only the AlphaFold Server arm has it.**
AlphaFold Server writes a `ranking_score` that folds in terms of its own.
ColabFold writes no equivalent: it ranks models by its "multimer" metric but
never records the number. AlphaFold-Multimer's ranking confidence
(`0.8*ipTM + 0.2*pTM`) is a *different quantity* from AlphaFold Server's
score, so it is deliberately not back-filled into this column — that would
create a column that looks comparable and is not. `iptm` and `ptm` are
present in both arms; if a combined score is wanted for the ColabFold arm,
derive it as its own named column.

**`ipsae` and `pdockq2` — only the ColabFold arm has them.**
This ColabFold build computes both and writes them into the scores JSON, so
they are read as given. AlphaFold Server does not emit either (they are
third-party metrics, not AlphaFold outputs), so they are empty for every
`af3_server` row. They were not reimplemented, because the published
constants could not be verified from the sources to hand and a wrong formula
would quietly corrupt the headline result. Everything needed to compute them
later — PAE, pLDDT, the structure — is still in the results folders.

**`ipsae` and `pdockq2` are directional, and the stored value is a mean.**
This is a limitation to state explicitly in the write-up. Both metrics score
one chain's interface against the other, and that is not a symmetric
question: `A-B` asks how well chain A's interface residues are placed
relative to B, `B-A` asks the reverse. The ColabFold build writes both, as
`{"A-B": …, "B-A": …}`, and they disagree.

The harvester keeps all three numbers per metric — `ipsae_ab`, `ipsae_ba`,
`ipsae`, and the same for `pdockq2` — where the unsuffixed column is the
**arithmetic mean of the two directions**. The mean was chosen over max or
min because max rewards a pair for whichever direction happened to look
better, which is exactly the optimism this benchmark exists to measure. The
choice is printed at the top of every harvest run so it appears in the log,
and because both raw directions are stored, any later analysis can switch to
max, min or a single direction without re-folding anything.

What this means for the results — how far apart the two directions are, and
how a figure read off `log.txt` relates to the CSV — is set out under
Limitations, "ipSAE and pDockQ2 are directional, and the stored value is a
mean".

The `af3_server` arm has all six columns empty; they exist there only so the
two CSVs keep an identical 21-column schema.

**`model_index` — different meaning per arm.**
In the AlphaFold Server arm it is which of the five diffusion samples the row
*is*, 0–4, and all five are present (see "Row grain" above). In the ColabFold
arm it is the rank that was read, and with `num_models=1` that is always
1 (`rank_001`, the best). So `model_index == 0` selects the AF3 headline row
and `model_index == 1` selects the ColabFold row: the same filter cannot do
both, and the numbers are not on the same scale.

**`n_recycles` and `fold_seconds` — only the ColabFold arm has them.**
They are parsed from ColabFold's `log.txt` (`took 70.9s (3 recycles)`).
AlphaFold Server records neither anywhere in its output. Note that ColabFold
prints `recycle=0` as the first pass, so four recycle lines are reported as
"3 recycles"; the number is recorded exactly as printed.

### What is comparable

`iptm`, `ptm`, `min_inter_pae`, `mean_inter_pae`, `len_a` and `len_b` are
computed the same way in both arms. Chain lengths are read from the model's
own per-residue chain assignment in both (`token_chain_ids` for AlphaFold
Server, the PDB chain IDs for ColabFold), never by halving the sequence.
Inter-chain PAE is the two off-diagonal blocks of the PAE matrix in both.

Even for these, the underlying predictors differ (AlphaFold 3 vs AlphaFold
2-Multimer v3), so a difference between arms is a difference between models,
not evidence about the pairs. The benchmark's question — how fast separation
degrades from Tier 1 to Tier 4 — is answered within an arm, and the two arms
are two independent answers to it.

## MSA depth

### Paired depth is the column the mechanism lives in, and both arms now have it

ipTM scores the *interface*, and inter-chain co-evolution is the main evidence
an interface prediction has to work from: residue pairs on opposite chains
that vary together across species. That evidence can only come from a
**paired** alignment, where row *i* of chain A's alignment and row *i* of
chain B's alignment come from the same organism. An unpaired alignment,
however deep, carries within-chain co-evolution only and says nothing about
which chain-A residue sits across from which chain-B residue. (It is not the
*only* input — templates and whatever the model has learned about complexes in
general also contribute — but it is the only one that scales with alignment
depth.) So the depth that should predict ipTM is the paired depth, not the
total, and `msa_depth` is the wrong column to test the mechanism with in
either arm.

`msa_depth_paired` is now populated in **both** arms, but by two different
routes, and each has a caveat that has to travel with every figure drawn from
it.

**Caveat 1 — the AlphaFold Server arm is right-censored at 50,000.** On the
first 60 AF3 jobs: median 5,974, minimum 8, maximum 50,000, with **15 of 60
jobs sitting exactly at 50,000**. That is a server-side cap, not a
measurement. Those 15 must be read as "**≥ 50,000**", never as 50,000. The
median survives it (fewer than half are capped) but the maximum, the mean, any
regression slope and any correlation do not: they are all biased toward zero
at the top end. A quarter of an already-small arm being censored is the main
reason the AF3 depth result is an observation rather than a finding.
`09_analyse.py` counts the capped jobs and says so in its output.

**Caveat 2 — 21 of the 196 ColabFold jobs have zero paired sequences.** Not a
small depth: *no* species carried a hit for both chains, so those predictions
had no inter-chain co-evolution evidence at all and rest on templates and the
model's priors. A further 24 have between 1 and 9, which is the same thing in
practice. Zero is a real measurement here, not a parsing failure — see the
homodimer note below. `09_analyse.py` reports the zero count **per tier**,
because if one tier carries many more unpairable jobs than the positives do,
part of that tier's AUROC is the model having nothing to work from, which is a
property of how the tier was built rather than of AlphaFold's interface
judgement.

**Caveat 3 — the 84 Drive jobs are still empty.** Script 08 computes the
paired depth from the job's `.a3m`, and the 84 jobs folded on Colab have their
results in Drive without those files retrieved. So the ColabFold arm's paired
depth covers **196 of 280 jobs**, and the 84 missing ones are the *first* 84
folded, which have a different length distribution from the rest (median total
length 209 vs 368). Any ColabFold paired-depth figure is therefore computed on
a non-random three-quarters of the arm until those `.a3m` files are fetched
and `08_harvest_colabfold.py` is re-run.

**How the ColabFold count is obtained — it is derived, not read.** ColabFold
was run with
`pair_mode="unpaired_paired"`, and its single `jobname.a3m` is not an
undifferentiated merge: read in ColabFold v1.6.3,
`colabfold/input.py:msa_to_str` calls `pair_msa`, which returns
`pair_sequences(paired_msa, …) + "\n" + pad_sequences(unpaired_msa, …)` — the
paired rows first, then the unpaired ones — and `pair_sequences` builds a
paired row's header by appending the second chain's header to the first with
the leading `>` replaced by a tab (`line.replace(">", "\t", 1)` for every
chain after the first). A paired row is therefore a header line naming a hit
for *both* chains, and the count is recoverable by splitting the header on
tabs and counting the non-numeric fields: two sub-header names means paired,
one means unpaired.

Counted that way over the 196 Kaggle `.a3m` files: **median 885, minimum 0,
maximum 31,337, with 21 jobs at zero and 24 more between 1 and 9**. Paired
rows are a median of 5% of total a3m depth, 67% at most.

Two safeguards sit on the rule, because it is inferred rather than read:

- **Contiguity.** The source writes every paired row before every unpaired
  one, so the count is only trusted when the rows it finds are contiguous from
  the top. If a one-hit header appears before the last two-hit header, the
  rule has misfired on that file and `msa_depth_paired` is left empty with a
  note rather than written wrong. No file among the 196 fails this check.
- **A homodimer would read as zero, falsely.** ColabFold takes a
  homo-oligomer branch that skips pairing and writes numeric-only headers.
  None of the 320 pairs has two identical chains, so this does not arise here
  — but it would if the pair set changed, and then the zeros would be
  artefacts rather than measurements.

Two further details, stated rather than quietly reconciled: ColabFold's own
query-marker rows have numeric-only headers (`>101`, `>101<TAB>102`, about
five per file, one per alignment block) and are **excluded** from the paired
count while `msa_depth` counts every `>` line, so the two columns differ by
that handful of rows; and this count is **not comparable to the AF3 arm's**
`msa_depth_paired`, for the reasons in the next subsection.

### `msa_depth` is not comparable across arms

The two arms' `msa_depth` numbers count different things (unpaired alignment
vs merged alignment) and come from different pipelines — AlphaFold Server's
own search versus ColabFold's MMseqs2 against UniRef + Environmental — so
they also differ in size by a large factor:

| set | n | median `msa_depth` |
|---|---|---|
| `af3_server`, 60 jobs | 60 | 3,025 |
| `colabfold`, 280 jobs (merged file) | 280 | 12,330 |
| `colabfold`, the 196 Kaggle jobs alone | 196 | 12,855 |

That is the ~4× gap. Because those are different sets of pairs, it was also
checked pair-by-pair on the **55 jobs folded by both arms**: the per-pair
ratio (ColabFold ÷ AlphaFold Server) has median 2.85 and runs from 0.49 to
915, and ColabFold is the deeper of the two in 51 of the 55. Spearman
correlation between the two depths on those 55 pairs is 0.61 — related, as two
searches over overlapping databases should be, but nowhere near
interchangeable.

So `msa_depth` is a **within-arm covariate only**. It may be used to ask
whether deep alignments score higher inside one arm; it may not be used as a
shared axis, binned with one set of cut-offs across arms, or offered as an
explanation for a difference *between* arms. Within the AlphaFold Server arm
the unpaired and paired depths are themselves related but not redundant
(paired ÷ unpaired has median 2.53 on the 55 common jobs), so if both are used
as covariates that collinearity has to be stated.

## Limitations

Each item below is a known defect in what this benchmark can measure. Where a
bias has a direction, the direction is stated, along with whether it makes
the conclusion look better or worse than the truth. "Flatters" means the
benchmark overstates AlphaFold's ability to tell real interactions from fake
ones; "penalises" means it understates it.

### Tier composition is not matched to the positives

Measured over all chains in each group (`data/final/pairs.csv`):

| group | n pairs | human chains | median chain length |
|---|---|---|---|
| positives | 160 | 35.0% | 157.5 |
| tier 1 | 40 | 50.0% | 188.0 |
| tier 2 | 40 | **95.0%** | 199.0 |
| tier 3 | 40 | 35.0% | 158.5 |
| tier 4 | 40 | 65.0% | 139.0 |

**Tier 2, at 95.0% human against the positives' 35.0%, is the worst
composition mismatch in the set — worse than Tier 4.** This is easy to miss,
because Tier 4 is the tier the headline result turns on and so attracts the
scrutiny, but a 60-point gap is larger than Tier 4's 30-point gap. Tier 2 was
left uncontrolled deliberately: it pairs chains from the same organism, and
human pairs are 95.3% of the same-organism candidate pool, so the composition
follows from the tier's definition. It is included as the comparison to the
published literature, which mostly uses same-organism negatives, and the
controls were moved to Tier 3 instead. That is a defensible choice and it
does not make Tier 2 a clean measurement.

**The clean tiers are 1 and 3.** Tier 3 is matched on organism and length by
construction (35.0% vs 35.0%, 158.5 vs 157.5), which is what it exists for.
Tier 1 is close enough on organism to read directly, though its chains are
longer than the positives' (188.0 vs 157.5); `scripts/04_build_negatives.py`
checks each tier's length median against a simulation of draws from that
tier's own candidate pool, and the gap is within that range.

Direction of the organism mismatch. Human proteins have deeper multiple
sequence alignments, and deeper alignments raise AlphaFold's confidence
whether or not the pair interacts. A negative tier that is *more* human than
the positives therefore gets a confidence boost that the positives do not,
which compresses the gap between the classes and depresses AUROC. **Tiers 2
and 4 are both penalised by this, Tier 2 roughly twice as much as Tier 4.**
Part of the measured degradation from Tier 1 to Tier 4 may be MSA depth
rather than interface plausibility, which is why `scripts/09_analyse.py`
reports median `msa_depth` per tier and the correlation between `msa_depth`
and `iptm` within the positives alone. Until that has been run on the real
scores, the direction above is a mechanism and an expectation, not a
measurement.

The length mismatches are recorded but their direction is not established
here. Tier 4's chains are shorter than the positives' (139.0 vs 157.5) and
Tiers 1 and 2's are longer; no claim is made about which way chain length
moves ipTM in this set, because nothing in this project has measured it.

### The 350-residue cap excludes the proteins that motivated the work

Chains are capped at 350 residues. Coiled-coil proteins are long and
elongated, so the cap excludes them as a class — including the synaptonemal
complex proteins that prompted this benchmark in the first place. The
interfaces that remain are compact globular ones, which are the interfaces
AlphaFold handles best. Extended coiled-coil interfaces are harder for it,
and they are absent here.

**This makes the measured performance an upper bound.** Whatever separation
AlphaFold achieves on this set, it should be expected to do worse on the
long coiled-coil complexes the work is aimed at, and no number here
transfers to them. The cap compounds with the X-ray-only restriction, which
pushes the same way (see "Positive set: X-ray structures only"); the two are
not independent and they do not cancel.

### Tier 4 may contain real interactions

Tier 4 is built by swapping chains between real complexes, which produces
pairs that are structurally plausible by design. Some of those pairs may be
genuine interactions that simply have not been tested, and the literature
cannot rule it out for any individual pair. Any such pair is scored as a
false positive when AlphaFold is confident about it, even though the
confidence may be correct.

**This makes Tier 4 a conservative floor.** Measured specificity on Tier 4 is
at best a lower bound on the true specificity, so a poor Tier 4 result is
weaker evidence against AlphaFold than it appears. This pushes the same way
as the MSA-depth bias above, which also penalises Tier 4: both make
AlphaFold look worse on that tier than it is, so they compound rather than
offset, and the measured Tier 4 result understates AlphaFold on two counts at
once. Neither is quantified, so neither can be subtracted out.

### The benchmark runs at 50% positives

By construction the set is 160 real pairs against 160 fakes. A real
interactome screen tests every protein against every other, where the
fraction of pairs that genuinely interact is under 1% and often nearer 0.1%.
Sensitivity and specificity do not change with prevalence; precision
collapses with it, because the false positives are drawn from a pool that has
grown by orders of magnitude while the true positives have not.

**Any precision or AUROC figure quoted off this benchmark flatters what a
screen would see, and by a wide margin.** `scripts/09_analyse.py` therefore
fixes a threshold at 95% specificity on the pooled negatives and reports
precision at prevalence 0.5, 0.01, 0.001 and 0.0001, writing the result to
`data/final/results_prevalence.csv`. Quote the low-prevalence columns
alongside any headline number; the 50% column is the one that is not
representative of anything.

### ipSAE and pDockQ2 are directional, and the stored value is a mean

Both metrics score one chain's interface against the other, which is not a
symmetric question, and the ColabFold build writes the two directions
separately (`A-B` and `B-A`). They disagree, sometimes by 0.05 or more. The
`ipsae` and `pdockq2` columns of the ColabFold arm are the arithmetic mean of
the two; `ipsae_ab`, `ipsae_ba`, `pdockq2_ab` and `pdockq2_ba` keep both raw
values (see "Cross-arm comparability" for how they are stored and why the
mean was chosen). Two consequences:

- **A result on `ipsae` or `pdockq2` is a result on a summary of two
  disagreeing measurements, not on a single quantity, and for `ipsae` the
  disagreement has a long tail.** Measured on the 196 ColabFold jobs of
  Kaggle session 1, `|A-B − B-A|` for `ipsae` has a 90th percentile of
  0.155 and a maximum of 0.390, and **31 of the 196 pairs disagree by more
  than 0.10**. The median is deliberately not quoted: it is 0.007, which
  would describe a benchmark in which the two directions agree, and the
  pairs that matter are in the tail. For `pdockq2` the directions agree far
  better (90th percentile 0.050, maximum 0.228, 6 of 196 above 0.10). Because
  both raw directions are stored, the effect of the choice of summary on
  AUROC can be checked by recomputing with max, min or either direction
  alone, without re-folding; that check has not been done.

  **The disagreement does track chain-length asymmetry, and an earlier
  figure that said it did not was wrong.** The correlation between
  `|A-B − B-A|` for `ipsae` and the chain-length ratio (longer chain over
  shorter) is **+0.290 on the 196 Kaggle jobs**, so the more lopsided the
  pair, the more the two directions disagree. An earlier read of this
  correlation, **+0.088, came from the first 84 jobs (the Drive/Colab run),
  and those 84 are an unrepresentative subset**: their median total length
  is 209 residues against 368 for the 196 Kaggle jobs, so they skew short,
  and a correlation with a length ratio measured on a short-skewed sample is
  not the correlation of the benchmark. The null therefore cannot be read as
  a property of the metric. The 196 are not
  representative either: they span 251 to 474 residues, and the 40 jobs still
  to fold are all at least 476. (For `pdockq2` the same correlation is +0.054
  on the 196 jobs, which is weak.) The figure to quote is the one from the
  larger sample, and it will move again until all 320 are in; the 84-job figure should not be
  quoted at all.

- **A figure taken from ColabFold's `log.txt` is a different quantity from
  the same-named column in the CSV.** The log prints one number per metric,
  and it is the **maximum of the two directions**, not the mean. The
  harvester's cross-check against the scores JSON found the log quoting the
  maximum on **196 of 196** jobs (Kaggle session 1). The stored column is the
  **mean**. The two differ by half the directional gap, so a value read off
  the log can sit up to about 0.195 above the stored `ipsae` for the worst
  pair, and by more than 0.05 for any pair in the 31 whose directions
  disagree by over 0.10. A figure from the log and a figure from the CSV must
  not be compared, and nothing in this benchmark's analysis should be read
  from the log.

Only the ColabFold arm has these metrics at all (the AlphaFold Server arm
leaves all six columns empty), so any result on them comes from one predictor.
