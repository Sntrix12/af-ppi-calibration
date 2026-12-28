#!/usr/bin/env python3
# =============================================================================
# 05_make_fold_queue.py  --  turn pairs.csv into a ColabFold job list
# =============================================================================
#
# ColabFold takes one line per job. A colon inside the sequence ("AAA:BBB")
# tells it these are TWO chains to be folded together as a complex; without
# the colon it would treat the line as one long single chain. So each job's
# sequence is seq_a + ":" + seq_b, with no spaces or line breaks.
#
# ORDER MATTERS. Folding 320 jobs takes weeks and may be stopped early. If the
# queue were grouped by tier, stopping halfway would leave you with, say, all
# positives and no hard negatives -- unanalysable. Instead the queue is
# interleaved in cycles of 8 rows:
#     positive, tier 1, positive, tier 2, positive, tier 3, positive, tier 4
# (4 positives + one row from each negative tier). 40 cycles = 320 rows, and
# stopping at any cycle boundary leaves a perfectly balanced set (stopping
# mid-cycle is off by at most one row per group). Within each group the rows
# are shuffled first with a fixed seed, so the order is not an accident of how
# pairs.csv happened to be sorted.
#
# Every check below stops the script with an error if it fails, so a bad
# queue is never written.
#
# Uses pandas only.
# =============================================================================

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAIRS_CSV = ROOT / "data" / "final" / "pairs.csv"
QUEUE_CSV = ROOT / "data" / "final" / "fold_queue.csv"

SEED = 20251228
N_CYCLES = 40
# One cycle, as (label, tier) per row. Positives alternate with negatives.
CYCLE = [(1, 0), (0, 1), (1, 0), (0, 2), (1, 0), (0, 3), (1, 0), (0, 4)]
AMINO = set("ACDEFGHIKLMNPQRSTVWY")
LONG_JOB = 700


def fail(msg):
    sys.exit(f"VALIDATION FAILED: {msg}")


def main():
    if not PAIRS_CSV.exists():
        sys.exit(f"missing {PAIRS_CSV} -- run scripts/04_build_negatives.py first")
    pairs = pd.read_csv(PAIRS_CSV, dtype={"id": str, "seq_a": str, "seq_b": str})
    print(f"read {len(pairs)} rows from {PAIRS_CSV.name}")
    print(f"random seed: {SEED}")

    # Shuffle within each (label, tier) group, then deal rows out by cycle.
    groups = {}
    for key, g in pairs.groupby(["label", "tier"]):
        groups[(int(key[0]), int(key[1]))] = (
            g.sample(frac=1, random_state=SEED).to_dict("records"))
    need = {}
    for key in CYCLE:
        need[key] = need.get(key, 0) + N_CYCLES
    for key, n in need.items():
        have = len(groups.get(key, []))
        if have != n:
            fail(f"group label={key[0]} tier={key[1]} has {have} rows, "
                 f"the queue needs exactly {n}")

    cursor = {k: 0 for k in groups}
    rows = []
    for _ in range(N_CYCLES):
        for key in CYCLE:
            rows.append(groups[key][cursor[key]])
            cursor[key] += 1
    q = pd.DataFrame(rows)
    q["sequence"] = q["seq_a"] + ":" + q["seq_b"]
    q["len_total"] = q["seq_a"].str.len() + q["seq_b"].str.len()

    # ---- validation: all checks run and are reported, then fail if any ----
    print("\nVALIDATION")
    checks = []

    def check(name, ok, detail=""):
        checks.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

    check("exactly 320 rows", len(q) == 320, f"(got {len(q)})")
    dups = int(q["id"].duplicated().sum())
    check("no duplicate ids", dups == 0, f"({dups} duplicates)")
    colons = q["sequence"].str.count(":")
    check("exactly one colon per sequence", bool((colons == 1).all()),
          f"({int((colons != 1).sum())} rows wrong)")
    ws = q["sequence"].str.contains(r"\s", regex=True)
    check("no whitespace in any sequence", not ws.any(), f"({int(ws.sum())} rows)")
    bad = q["sequence"].apply(lambda s: sorted(set(s) - AMINO - {":"}))
    n_bad = int(bad.astype(bool).sum())
    check("only the 20 standard amino acids plus ':'", n_bad == 0,
          f"({n_bad} rows; letters: {sorted({c for b in bad for c in b})})"
          if n_bad else "")
    expect = [CYCLE[i % len(CYCLE)] for i in range(len(q))]
    got = list(zip(q["label"].astype(int), q["tier"].astype(int)))
    wrong = [i for i, (e, g) in enumerate(zip(expect, got)) if e != g]
    check("row order matches the 8-row cycle pattern", not wrong,
          f"(first mismatch at row {wrong[0] + 1})" if wrong else "")
    # Extra, cheap, worth having: the colon must not be at either end.
    ends = q["sequence"].str.startswith(":") | q["sequence"].str.endswith(":")
    check("neither chain is empty", not ends.any())
    if not all(checks):
        fail("one or more checks above failed; fold_queue.csv NOT written")

    out = q[["id", "label", "tier", "sequence"]]
    out.to_csv(QUEUE_CSV, index=False)
    print(f"\nwrote {QUEUE_CSV} ({len(out)} rows)")

    # ---- report ----
    print("\nrows per label:")
    for k, v in q["label"].value_counts().sort_index().items():
        print(f"  label {k}: {v}")
    print("rows per tier:")
    for k, v in q["tier"].value_counts().sort_index().items():
        print(f"  tier {k}: {v}")

    print("\nfirst 16 ids, in queue order (label_tier_index):")
    first = list(q["id"].head(16))
    print("  cycle 1: " + "  ".join(first[:8]))
    print("  cycle 2: " + "  ".join(first[8:16]))

    t = q["len_total"]
    n_long = int((t > LONG_JOB).sum())
    print(f"\ntotal residues per job (len_a + len_b), {len(t)} jobs:")
    print(f"  median {t.median():.0f}   Q1 {t.quantile(.25):.0f}   "
          f"Q3 {t.quantile(.75):.0f}   min {t.min()}   max {t.max()}")
    print(f"  jobs over {LONG_JOB} residues: {n_long} "
          f"({100 * n_long / len(t):.1f}%)")
    if n_long:
        print("  by tier: " + ", ".join(
            f"tier {k}: {v}" for k, v in
            q[t > LONG_JOB].groupby("tier").size().items()))


if __name__ == "__main__":
    main()
