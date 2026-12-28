# Design decisions

## Cross-arm comparability

Scores come from two prediction arms, harvested by two scripts into one
schema:

| arm | predictor | harvester | output |
|---|---|---|---|
| `af3_server` | AlphaFold Server (AlphaFold 3) | `scripts/07_harvest_scores.py` | `data/final/scores_blind_af3.csv` |
| `colabfold` | ColabFold (AlphaFold 2-Multimer v3) | `scripts/08_harvest_colabfold.py` | `data/final/scores_blind_colabfold.csv` |

Both write the same 17 columns, `source` first, so the two files concatenate.
**Concatenating them is not the same as pooling them.** The columns below
either mean different things in the two arms or exist in only one. Any
analysis that crosses arms has to say which of these applies, and any figure
that mixes them has to be split or faceted by `source`.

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

**`msa_depth_paired` — only the AlphaFold Server arm has it.**
AlphaFold Server writes two alignment files per job, an unpaired and a paired
MSA, so both depths are recorded: `msa_depth` is the unpaired count,
`msa_depth_paired` the paired one. ColabFold writes a single merged `.a3m`,
so `msa_depth` is that file's sequence count and `msa_depth_paired` is empty
for every ColabFold row. The two arms' `msa_depth` values are therefore
counting different things as well: one is the unpaired alignment alone, the
other a merged alignment. Treat MSA depth as within-arm only.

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

Two consequences worth carrying into the limitations section:

- Any result quoted on `ipsae` or `pdockq2` is a result on a summary of two
  disagreeing measurements, not on a single quantity. Report the observed
  median and maximum `|A-B − B-A|` alongside it; the harvester prints both at
  the end of every run.
- ColabFold's own `log.txt` quotes a single number for each metric, and it is
  not necessarily the mean. The harvester works out which one the log is
  quoting (`ab`, `ba`, `mean`, `max` or `min`) and prints the answer, so a
  figure taken from the log and a figure taken from the CSV are never
  silently different quantities.

The `af3_server` arm has all six columns empty; they exist there only so the
two CSVs keep an identical 21-column schema.

**`model_index` — different meaning per arm.**
AlphaFold Server returns five diffusion samples per job; `model_index` is the
0-based index of the one with the highest `ranking_score`. ColabFold returns
ranked models; `model_index` is the rank that was read (1 = `rank_001`, the
best). The numbers are not on the same scale and should not be compared.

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
