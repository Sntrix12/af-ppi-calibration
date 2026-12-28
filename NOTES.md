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