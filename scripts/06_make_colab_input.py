#!/usr/bin/env python3
# =============================================================================
# 06_make_colab_input.py  --  anonymous FASTA files for ColabFold
# =============================================================================
#
# ColabFold only reads fasta/a3m/pdb/cif files, one job per file, and it prints
# the file name next to each score as it folds. So the file name must tell you
# nothing about the answer. This script:
#
#   1. shuffles all 320 jobs completely, with a fixed seed. (A regular pattern
#      of real and non-real pairs, such as the interleaved queue order, would
#      give the labels away just as surely as a name would.)
#   2. renames them job_0001 ... job_0320 in the shuffled order.
#   3. writes data/final/colab_fasta/job_NNNN.fasta, each holding exactly two
#      lines:   >job_NNNN
#                SEQ_A:SEQ_B
#      The colon makes ColabFold fold the two chains as one complex.
#   4. writes data/final/job_map.csv (job_name, id, label, tier): the KEY back
#      to the truth. It stays on this machine. NEVER upload it to Drive, and
#      do not open it until all folding is finished.
#   5. writes data/final/colab_fasta_test5/ with the first 5 shuffled jobs.
#
# Old fasta files in both folders are deleted first, because the previous
# version named them after the real ids.
#
# Cost of the full shuffle: the interleaved order in fold_queue.csv was there
# so that stopping early still left a balanced set. A random order gives
# balance only on average. If folding is cut short, check the label mix of
# what finished (via job_map.csv) before analysing it.
#
# Every check below stops the script with an error if it fails.
#
# Standard library and pandas only.
# =============================================================================

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QUEUE_CSV = ROOT / "data" / "final" / "fold_queue.csv"
FULL_DIR = ROOT / "data" / "final" / "colab_fasta"
TEST_DIR = ROOT / "data" / "final" / "colab_fasta_test5"
MAP_CSV = ROOT / "data" / "final" / "job_map.csv"

SEED = 20251228
N_JOBS, N_TEST = 320, 5
AMINO = set("ACDEFGHIKLMNPQRSTVWY")
FORBIDDEN_WORDS = ["positive", "negative", "tier"]


def fail(msg):
    sys.exit(f"VALIDATION FAILED: {msg}")


def clear_fasta(folder):
    if not folder.exists():
        return 0
    old = list(folder.glob("*.fasta"))
    for f in old:
        f.unlink()
    return len(old)


def write_jobs(folder, jobs):
    folder.mkdir(parents=True, exist_ok=True)
    for name, seq in jobs:
        (folder / f"{name}.fasta").write_text(f">{name}\n{seq}\n")


def validate_folder(folder, names, original_ids, label):
    files = sorted(folder.glob("*.fasta"))
    others = [p.name for p in folder.iterdir() if p.suffix != ".fasta"]
    if others:
        fail(f"{label}: unexpected non-.fasta files {others[:5]}")
    if [p.stem for p in files] != names:
        got = [p.stem for p in files]
        fail(f"{label}: file names are not exactly {names[0]}..{names[-1]} "
             f"with no gaps (got {len(got)} files, first {got[:2]}, last {got[-2:]})")
    for p in files:
        text = p.read_text()
        if not text.endswith("\n") or text.endswith("\n\n"):
            fail(f"{p.name}: must end with exactly one newline")
        lines = text.split("\n")[:-1]
        if len(lines) != 2:
            fail(f"{p.name}: {len(lines)} lines, expected exactly 2")
        header, seq = lines
        if header != f">{p.stem}":
            fail(f"{p.name}: header {header!r} does not match the file name")
        if seq.count(":") != 1:
            fail(f"{p.name}: {seq.count(':')} colons, expected exactly 1")
        if re.search(r"\s", seq):
            fail(f"{p.name}: sequence contains whitespace")
        bad = set(seq) - AMINO - {":"}
        if bad:
            fail(f"{p.name}: non-standard characters {sorted(bad)}")
        # Leak check. Sequences are UPPERCASE amino-acid letters, so a short
        # word like TIER can turn up inside one by pure chance. Therefore:
        #  - the header line (the only text that is not sequence) is checked
        #    for the words, ignoring case;
        #  - the whole file is checked for the lowercase words, which cannot
        #    occur in an uppercase sequence;
        #  - the whole file is checked for every original id (they contain
        #    underscores, which no sequence can).
        for w in FORBIDDEN_WORDS:
            if w in header.lower():
                fail(f"{p.name}: header contains {w!r}")
            if w in text:
                fail(f"{p.name}: file contains lowercase {w!r}")
        hit = next((i for i in original_ids if i in text), None)
        if hit:
            fail(f"{p.name}: file contains the original id {hit!r}")
    print(f"  [PASS] {label}: {len(files)} files {names[0]}..{names[-1]}, no "
          f"gaps, 2 lines each, one colon, no whitespace, standard amino "
          f"acids only, no leak words or original ids")


def main():
    if not QUEUE_CSV.exists():
        sys.exit(f"missing {QUEUE_CSV} -- run scripts/05_make_fold_queue.py first")
    q = pd.read_csv(QUEUE_CSV, dtype=str)
    need = {"id", "label", "tier", "sequence"}
    if not need <= set(q.columns):
        fail(f"fold_queue.csv is missing columns {sorted(need - set(q.columns))}")
    if len(q) != N_JOBS:
        fail(f"fold_queue.csv has {len(q)} rows, expected {N_JOBS}")
    if q["id"].duplicated().any():
        fail("fold_queue.csv has duplicate ids")
    print(f"read {len(q)} rows from {QUEUE_CSV.name}")
    print(f"random seed: {SEED}")

    # ---- shuffle and name ----
    s = q.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["job_name"] = [f"job_{i:04d}" for i in range(1, len(s) + 1)]

    # ---- clear the old, revealing files, then write ----
    print("\nremoving old fasta files:")
    for folder in (FULL_DIR, TEST_DIR):
        n = clear_fasta(folder)
        print(f"  {folder.relative_to(ROOT)}/: deleted {n} file(s)")

    jobs = list(zip(s["job_name"], s["sequence"]))
    write_jobs(FULL_DIR, jobs)
    write_jobs(TEST_DIR, jobs[:N_TEST])
    s[["job_name", "id", "label", "tier"]].to_csv(MAP_CSV, index=False)

    # ---- validation ----
    print("\nVALIDATION")
    names = list(s["job_name"])
    ids = list(s["id"])
    validate_folder(FULL_DIR, names, ids, "colab_fasta")
    validate_folder(TEST_DIR, names[:N_TEST], ids, "colab_fasta_test5")

    m = pd.read_csv(MAP_CSV, dtype=str)
    if len(m) != N_JOBS:
        fail(f"job_map.csv has {len(m)} rows, expected {N_JOBS}")
    if list(m.columns) != ["job_name", "id", "label", "tier"]:
        fail(f"job_map.csv columns are {list(m.columns)}")
    if m["job_name"].duplicated().any() or m["id"].duplicated().any():
        fail("job_map.csv has a duplicate job_name or id")
    if set(m["id"]) != set(q["id"]):
        fail("job_map.csv does not cover exactly the ids in fold_queue.csv")
    # The map must reproduce each file's sequence from the original queue.
    seq_of = dict(zip(q["id"], q["sequence"]))
    for _, r in m.iterrows():
        body = (FULL_DIR / f"{r['job_name']}.fasta").read_text().split("\n")[1]
        if body != seq_of[r["id"]]:
            fail(f"{r['job_name']}: file sequence does not match the queue "
                 f"row that job_map.csv says it came from")
    print(f"  [PASS] job_map.csv: {len(m)} rows, unique job_name and id, covers "
          f"every queue id, and every job's sequence matches its mapped row")

    print(f"\nwrote {FULL_DIR.relative_to(ROOT)}/ ({N_JOBS} files)")
    print(f"wrote {TEST_DIR.relative_to(ROOT)}/ ({N_TEST} files)")
    print(f"wrote {MAP_CSV.relative_to(ROOT)}  <-- THE KEY. Keep local. Do not "
          f"upload to Drive. Do not open until folding is done.")

    # ---- the shuffle check ----
    print("\nshuffle check:")
    for n in (40, 80, 160, 320):
        head = s.head(n)
        pos = int((head["label"] == "1").sum())
        print(f"  first {n:>3} shuffled jobs: {pos} positive, {n - pos} negative")
    pos40 = int((s.head(40)["label"] == "1").sum())
    print(f"  (first 40: {pos40}/{40 - pos40}. A random 40 from 160+160 has "
          f"standard deviation ~3 positives, so 20 +/- 6 covers ~95% of draws; "
          f"exact 20/20 is not expected)")
    print("\nThe 5 test jobs are: " + ", ".join(names[:N_TEST]))
    print("(their sequences are real pairs and negatives in an order you cannot "
          "read from the names)")


if __name__ == "__main__":
    main()
