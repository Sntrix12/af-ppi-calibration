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
