# Lab notebook

## 2026-12-28

- AlphaFold Server check: ipTM, pTM and PAE all present in downloaded JSON.
  5 diffusion samples per job. ipTM across samples: 0.66 0.64 0.64 0.63 0.62.
- Kaggle verified: 30 GPU-hours/week. Colab: Tesla T4, 15 GB.
- RCSB attribute names (from Advanced Search dropdowns):
  Release Date / Data Collection Resolution /
  Number of Distinct Protein Entities / Polymer Entity Sequence Length
- First query run: 10,268 hits — resolution filter was blank, and the
  length filter matched only one entity, not both. Re-running.
- Next query run:6,530 hits
- Positives are X-ray structures only. Cryo-EM contributes few complexes under ~77 kDa, and those it does contribute are atypical; mixing methods would introduce resolution-reliability differences unrelated to the question.
## 2026-12-28 — Segment 1 complete

Positive set: 6,530 PDB entries matched → 6,523 fetched (7 failed on a
length-field mismatch) → 2,687 after filters → 1,021 after 30% cluster
dedup → 160 sampled.

Step C removals: length>350: 1,433 | length<50: 2,279 | non-standard
letters: 59 | homodimer: 65. Non-standard letters were X (812 chains),
U (39), O (1).

Step D: 1,020 cluster groups, 302 multi-row, 1,666 rows collapsed.
Largest group 259 rows (AAR2 splicing factor complex).

Blank-cluster mystery resolved: the 936 blank chain-b entries were
peptide ligands (median 6 residues). RCSB does not cluster very short
chains. 959 of 960 removed by the min-length filter anyway.

Final pool: 1,021 pairs. 17.8% antibody/Ig-fold. Median chain 158 aa
(Q1 112, Q3 230). Median resolution 2.13 Å. Dates 2021-10-06 to
2026-12-23. 35.8% Homo sapiens, 357 distinct organisms.

Decisions: X-ray only (see DESIGN.md). Antibody cap 15%. Seed 20251228.

## 2026-12-28: blinding exposure, and what was done about it

On 2026-12-28 the 320 anonymised FASTAs (data/final/colab_fasta/job_0001.fasta
to job_0320.fasta) were pushed to the public GitHub repo, which already
contained data/final/positives.csv. Because positives.csv lists the 160
positive sequences, anyone holding both could match sequences and derive which
jobs are positives, so the job-to-label mapping was derivable from the public
repo by sequence matching.

The FASTAs were removed from the entire git history the same day, with
git-filter-repo, and the rewritten history was force-pushed to origin/main.
The files remain on disk and the folder is now in .gitignore. No
label-carrying file (job_map.csv, pairs.csv, fold_queue.csv) was ever
committed to any commit on any branch.

The pre-rewrite commit no longer exists on main but GitHub still serves it by
its old hash, and I chose not to request a GitHub Support purge, because that
commit is not discoverable from the repo and no label-carrying file was ever
in it.

## 2026-12-28 — X-ray restriction made explicit

The positives query filtered on rcsb_entry_info.diffrn_resolution_high.value
<= 3.5 A, which RCSB populates only for diffraction experiments. That silently
excluded every cryo-EM and NMR entry. Added an explicit
exptl.method = X-RAY DIFFRACTION condition to scripts/query_positives.json so
the restriction is stated rather than incidental.

Counts, both verified against the live search API:

- 6,530 — baseline, the query as it stood before, without the method condition
- 6,529 — with exptl.method = X-RAY DIFFRACTION added

The one entry removed is 7QAC, polycrystalline cubic human insulin, whose only
method is POWDER DIFFRACTION; it passed the resolution filter at 2.29 A. That
single entry is the evidence that the accidental filter was not identical to
the deliberate one.

Used exptl.method rather than rcsb_entry_info.experimental_method (which gives
6,527). The latter keeps the powder-diffraction entry and discards 8EYP, 8W6X
and 9HH6 — real X-ray structures that also had a neutron or scattering
experiment, filed under "Multiple methods" — which is backwards on both counts.

None of the four differing entries reached the final 160, so nothing
downstream was rebuilt. 7QAC was dropped before the cluster dedup; of the
joint-method structures only 9HH6 reached the 1,021-pair pool and was not
sampled. See DESIGN.md, "Positive set: X-ray structures only".

