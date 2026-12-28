#!/usr/bin/env python3
"""
check_fold_order.py - does ColabFold fold the jobs in ascending order of length?

scripts/09_analyse.py refuses `--mode final` on a partial set of scores, and
the reason it gives is that ColabFold folds jobs shortest-first, so whatever
has finished is the shortest pairs and nothing else.  That is a claim about
ColabFold's behaviour, and this script checks it against a real log instead of
taking it on trust.

It reads two things and nothing else:

  * ColabFold's log.txt, which prints one line per job as it starts:
        Query 7/320: job_0227 (length 121)
    The number after "Query" is the position in the run.
  * data/final/colab_fasta/job_NNNN.fasta, whose total sequence length is the
    two chains added together.

It then reports whether position in the run rises with length.  It never
opens job_map.csv and refuses any path that mentions it: nothing here needs a
label, and nothing here may see one.

Usage:
    python3 scripts/check_fold_order.py /path/to/log.txt
    python3 scripts/check_fold_order.py log.txt --fasta-dir data/final/colab_fasta

Reads: scipy (Spearman), numpy.  Writes nothing.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
FASTA_DIR = ROOT / "data" / "final" / "colab_fasta"
QUERY_RE = re.compile(r"Query\s+(\d+)/(\d+):\s+(\S+)\s+\(length\s+(\d+)\)")

# "Close to +1".  A perfectly length-sorted run still scores a hair under 1
# because jobs of equal length are ranked by their position, so the bar is set
# below 1 but well above anything an unsorted run reaches.
RHO_CLOSE = 0.99


def refuse_job_map(*paths):
    for p in paths:
        if "job_map" in str(p).lower():
            sys.exit(f"refusing to read {p}: this script never touches the "
                     "key, and does not need it.")


def read_log(path):
    """[(position, job, length_in_log)] in order of first appearance."""
    seen, rows, repeats = set(), [], 0
    total = None
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = QUERY_RE.search(line)
        if not m:
            continue
        pos, tot, job, length = int(m[1]), int(m[2]), m[3], int(m[4])
        total = tot
        if job in seen:
            repeats += 1
            continue
        seen.add(job)
        rows.append((pos, job, length))
    return rows, total, repeats


def fasta_length(path):
    """Total residues over both chains (the colon is not a residue)."""
    seq = "".join(l.strip() for l in Path(path).read_text().splitlines()
                  if l.strip() and not l.startswith(">"))
    return len(seq.replace(":", ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log", type=Path, help="ColabFold log.txt")
    ap.add_argument("--fasta-dir", type=Path, default=FASTA_DIR)
    args = ap.parse_args()
    refuse_job_map(args.log, args.fasta_dir)

    rows, total, repeats = read_log(args.log)
    if not rows:
        sys.exit(f"no 'Query N/M: job_XXXX (length L)' lines in {args.log}.")

    lengths, missing = {}, []
    for _, job, _ in rows:
        f = args.fasta_dir / f"{job}.fasta"
        if f.exists():
            lengths[job] = fasta_length(f)
        else:
            missing.append(job)
    rows = [r for r in rows if r[1] in lengths]
    if len(rows) < 3:
        sys.exit(f"only {len(rows)} job(s) matched a FASTA in {args.fasta_dir}"
                 "; nothing to correlate.")

    pos = np.array([r[0] for r in rows])
    fl = np.array([lengths[r[1]] for r in rows])
    ll = np.array([r[2] for r in rows])

    order = np.argsort(pos, kind="stable")           # run order, whatever the
    pos, fl, ll = pos[order], fl[order], ll[order]   # file order was
    jobs = [rows[i][1] for i in order]

    rho, p = spearmanr(pos, fl)
    descents = int((np.diff(fl) < 0).sum())
    mism = int((fl != ll).sum())

    print(f"log          : {args.log}")
    print(f"fasta dir    : {args.fasta_dir}")
    print(f"queries read : {len(rows)}"
          + (f" of {total}" if total else "")
          + (f"   ({repeats} repeated 'Query' line(s) ignored)" if repeats
             else "")
          + (f"   ({len(missing)} with no FASTA, skipped)" if missing
             else ""))
    print(f"lengths      : min {fl.min()}, median {int(np.median(fl))}, "
          f"max {fl.max()}   ({len(set(fl.tolist()))} distinct values, so "
          "ties are expected)")
    print()
    print(f"Spearman rho, position in run vs total length : {rho:+.4f}"
          f"   (p = {p:.2g}, n = {len(rows)})")
    print(f"adjacent pairs where length FALLS             : {descents} of "
          f"{len(rows) - 1}   (0 for a strictly ascending run)")
    print(f"log's own '(length N)' differs from the FASTA : {mism} of "
          f"{len(rows)}   (0 means the log and the FASTAs describe the same "
          "jobs)")
    print()
    print("first five:", ", ".join(f"{j}={l}" for j, l in
                                   zip(jobs[:5], fl[:5].tolist())))
    print("last five :", ", ".join(f"{j}={l}" for j, l in
                                   zip(jobs[-5:], fl[-5:].tolist())))

    if total and len(rows) < total:
        all_len = sorted(fasta_length(f)
                         for f in args.fasta_dir.glob("job_*.fasta"))
        share = sum(1 for x in all_len if x <= fl.max()) / len(all_len)
        print(f"\nrun is incomplete: the longest job started so far is "
              f"{fl.max()}, and {100 * share:.0f}% of all {len(all_len)} jobs "
              "are no longer than that.")

    print("\n" + "=" * 72)
    if rho >= RHO_CLOSE and descents == 0:
        print(f"VERDICT: ascending by length (rho = {rho:+.3f}, no falls).")
        print("The claim in 09_analyse.py's refusal message holds for this run.")
    elif rho >= RHO_CLOSE:
        print(f"VERDICT: nearly ascending (rho = {rho:+.3f}) but {descents} "
              "fall(s) in length.")
        print("The message is approximately right; check the falls above "
              "before leaving it as it is.")
    else:
        print(f"VERDICT: NOT ascending by length (rho = {rho:+.3f}).")
        print("The refusal message in 09_analyse.py overstates, and needs "
              "rewording:")
        print("a partial set is not necessarily the shortest jobs.  The "
              "gate itself is")
        print("unaffected - it only checks that every job has a score.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
