#!/usr/bin/env python3
# =============================================================================
# 07_harvest_scores.py  --  pull confidence scores out of the folding results
# =============================================================================
#
# BLINDING: THIS SCRIPT NEVER OPENS job_map.csv.
#   Everything here is keyed by job_name (job_0001 ...) and nothing else. The
#   labels stay sealed until a later script does the join once, deliberately.
#   This is enforced, not just promised: every file read goes through
#   read_bytes(), which refuses any path containing "job_map".
#
# WHAT FORMAT THIS READS
#   It reads ALPHAFOLD SERVER (AF3) output, which is what the test results
#   actually are. One job looks like this -- a folder (or a .zip of one):
#
#     fold_job_0001/
#       fold_job_0001_job_request.json           the request: name, sequences
#       fold_job_0001_summary_confidences_0.json iptm, ptm, ranking_score, ...
#       ... _1 ... _4                            five models, best first
#       fold_job_0001_full_data_0.json           pae matrix, per-atom plddt,
#                                                token_chain_ids
#       fold_job_0001_model_0.cif                the structure
#       msas/fold_job_0001_unpaired_msa_chains_a_b.a3m
#       msas/fold_job_0001_paired_msa_chains_a_b.a3m
#       templates/...
#
#   The job name is taken from the file prefix: "fold_X_summary..." -> X.
#   Of the five models the one with the highest ranking_score is used (in the
#   sample these files were already in descending order, but it is read from
#   the data rather than assumed), and its index is recorded.
#
#   ColabFold writes something completely different (log.txt, *_scores_rank_*
#   .json, *_relaxed_rank_*.pdb). This script does NOT read that. Run
#   --inspect on a new results folder first; it prints the layout and the JSON
#   keys without parsing anything, which is how the AF3 format above was
#   established.
#
# THE TWO CHAINS are identified from token_chain_ids in the full-data JSON --
#   the actual per-residue chain assignment -- never by splitting the sequence
#   in half. A job whose output does not have exactly two chains is a failure,
#   not a guess.
#
# COLUMNS THAT CANNOT BE FILLED FROM AF3 OUTPUT (left empty, on purpose):
#   ipsae, ipsae_ab, ipsae_ba, pdockq2, pdockq2_ab, pdockq2_ba
#                   -- not AlphaFold outputs at all. They are third-party
#                      metrics computed from the PAE matrix and the structure
#                      (ipSAE: Dunbrack 2025; pDockQ2: Zhu et al. 2023). Their
#                      published constants could not be verified from the
#                      sources to hand, and a wrong formula here would quietly
#                      corrupt the headline result, so nothing is invented.
#                      Everything they need (PAE, plDDT, structure) is still
#                      in the results folder, so they can be added later.
#                      The _ab / _ba columns exist only so this CSV keeps the
#                      same 21 columns as the ColabFold arm, where those two
#                      metrics are written per direction (A-B and B-A) and the
#                      summary column is the mean of the two. Here all six are
#                      empty.
#   n_recycles      -- AF3 server does not report it anywhere in the output.
#   fold_seconds    -- no log or timing field exists in the output either.
#   They are kept as columns so the schema is what you asked for, and so the
#   gap is visible rather than silent.
#
# Uses pandas and numpy (plus the standard library for json/zip/paths).
# =============================================================================

import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Default outputs are arm-specific so the two harvesters can never
# overwrite each other. Script 08 (ColabFold) writes the *_colabfold pair.
OUT_CSV = ROOT / "data" / "final" / "scores_blind_af3.csv"
FAIL_CSV = ROOT / "data" / "final" / "harvest_failures_af3.csv"
SOURCE = "af3_server"

N_JOBS = 320
JOB_RE = re.compile(r"^job_\d{4}$")

# "source" is first so it shows in any preview: every row says which
# prediction arm it came from, because the two are not interchangeable
# (see docs/DESIGN.md, "Cross-arm comparability").
COLUMNS = ["source", "job_name", "iptm", "ptm", "ranking_score", "mean_plddt",
           "ipsae", "ipsae_ab", "ipsae_ba",
           "pdockq2", "pdockq2_ab", "pdockq2_ba",
           "msa_depth", "min_inter_pae", "mean_inter_pae",
           "len_a", "len_b", "n_recycles", "fold_seconds",
           # kept for reproducibility: which of the five models was used, and
           # the paired-MSA depth (AF3 writes two .a3m files per job)
           "model_index", "msa_depth_paired"]
NUMERIC = [c for c in COLUMNS if c not in ("job_name", "source")]


class Blinded(Exception):
    pass


# --------------------------------------------------------------- access ----
class Job:
    """One job's files, whether it is a folder or a .zip."""

    def __init__(self, source):
        self.source = source
        self.is_zip = source.suffix == ".zip"
        if self.is_zip:
            self._zip = zipfile.ZipFile(source)
            self.names = self._zip.namelist()
        else:
            self._zip = None
            self.names = [str(p.relative_to(source))
                          for p in source.rglob("*") if p.is_file()]

    def read_bytes(self, name):
        # The blinding guard. Every read in this script comes through here.
        if "job_map" in str(name).lower():
            raise Blinded("refusing to read job_map: this script stays blind")
        if self.is_zip:
            return self._zip.read(name)
        return (self.source / name).read_bytes()

    def read_json(self, name):
        return json.loads(self.read_bytes(name))

    def find(self, pattern):
        rx = re.compile(pattern)
        return sorted(n for n in self.names if rx.search(Path(n).name))

    def close(self):
        if self._zip:
            self._zip.close()


def discover(results_dir):
    """Every job unit under results_dir: folders or zips holding AF3 output."""
    units = []
    for p in sorted(results_dir.iterdir()):
        if p.is_dir():
            if any(p.rglob("*summary_confidences*.json")):
                units.append(p)
        elif p.suffix == ".zip":
            units.append(p)
    # The results dir might itself BE one job.
    if not units and any(results_dir.rglob("*summary_confidences*.json")):
        units.append(results_dir)
    return units


def job_name_of(job):
    """Job name from the file prefix: fold_<name>_summary_confidences_0.json."""
    for n in job.find(r"_summary_confidences_\d+\.json$"):
        stem = Path(n).name
        m = re.match(r"^(?:fold_)?(.+?)_summary_confidences_\d+\.json$", stem)
        if m:
            return m.group(1)
    stem = job.source.stem
    return re.sub(r"^fold_", "", stem)


# ---------------------------------------------------------------- parse ----
def a3m_depth(job, pattern):
    hits = job.find(pattern)
    if not hits:
        return np.nan
    text = job.read_bytes(hits[0]).decode("utf-8", errors="ignore")
    return sum(1 for line in text.splitlines() if line.startswith(">"))


def parse_job(job):
    """Return a row dict. Raises ValueError with a reason if it cannot."""
    summaries = job.find(r"_summary_confidences_\d+\.json$")
    if not summaries:
        raise ValueError("no summary_confidences JSON")

    # Best model = highest ranking_score (read, not assumed from file order).
    best, best_idx, best_score = None, None, -np.inf
    for n in summaries:
        d = job.read_json(n)
        if "ranking_score" not in d:
            raise ValueError(f"{Path(n).name} has no ranking_score "
                             f"(keys: {sorted(d)[:6]})")
        idx = int(re.search(r"_(\d+)\.json$", n).group(1))
        if d["ranking_score"] > best_score:
            best, best_idx, best_score = d, idx, d["ranking_score"]

    for k in ("iptm", "ptm"):
        if k not in best:
            raise ValueError(f"summary model {best_idx} has no {k!r}")

    full = job.find(rf"_full_data_{best_idx}\.json$")
    if not full:
        raise ValueError(f"no full_data JSON for model {best_idx}")
    fd = job.read_json(full[0])
    for k in ("pae", "token_chain_ids", "atom_plddts"):
        if k not in fd:
            raise ValueError(f"full_data has no {k!r} (keys: {sorted(fd)})")

    # --- chains, from the model's own per-token chain assignment ---
    tokens = np.asarray(fd["token_chain_ids"])
    order = list(dict.fromkeys(tokens.tolist()))   # first-appearance order
    if len(order) != 2:
        raise ValueError(f"expected 2 chains, found {len(order)}: "
                         f"{dict(Counter(tokens.tolist()))}")
    a_id, b_id = order
    a, b = tokens == a_id, tokens == b_id
    len_a, len_b = int(a.sum()), int(b.sum())

    pae = np.asarray(fd["pae"], dtype=np.float32)
    if pae.shape != (tokens.size, tokens.size):
        raise ValueError(f"pae is {pae.shape}, tokens are {tokens.size}")
    inter = np.concatenate([pae[np.ix_(a, b)].ravel(),
                            pae[np.ix_(b, a)].ravel()])
    if inter.size == 0:
        raise ValueError("no inter-chain PAE values")

    plddt = np.asarray(fd["atom_plddts"], dtype=np.float32)
    if plddt.size == 0:
        raise ValueError("atom_plddts is empty")

    return {
        "source": SOURCE,
        "job_name": job_name_of(job),
        "iptm": float(best["iptm"]),
        "ptm": float(best["ptm"]),
        "ranking_score": float(best["ranking_score"]),
        "mean_plddt": float(plddt.mean()),
        # see header: not AF3 outputs. The _ab / _ba pair exists only to keep
        # the schema identical to the ColabFold arm, where they are real.
        "ipsae": np.nan,
        "ipsae_ab": np.nan,
        "ipsae_ba": np.nan,
        "pdockq2": np.nan,
        "pdockq2_ab": np.nan,
        "pdockq2_ba": np.nan,
        "msa_depth": a3m_depth(job, r"unpaired_msa.*\.a3m$"),
        "min_inter_pae": float(inter.min()),
        "mean_inter_pae": float(inter.mean()),
        "len_a": len_a,
        "len_b": len_b,
        "n_recycles": np.nan,   # see header: not recorded by AF3 server
        "fold_seconds": np.nan,  # see header: not recorded by AF3 server
        "model_index": best_idx,
        "msa_depth_paired": a3m_depth(job, r"paired_msa.*\.a3m$"),
    }


# -------------------------------------------------------------- inspect ----
def inspect(results_dir, limit=2):
    """Print the layout and JSON keys without parsing. Run this FIRST on any
    results folder whose format you have not confirmed."""
    print(f"INSPECTING {results_dir}\n" + "=" * 70)
    units = discover(results_dir)
    print(f"job units found: {len(units)}")
    for u in units[:limit]:
        job = Job(u)
        print(f"\n--- {u.name} ({'zip' if job.is_zip else 'folder'}), "
              f"{len(job.names)} files, job_name={job_name_of(job)!r}")
        ext = Counter(Path(n).suffix for n in job.names)
        print(f"    by extension: {dict(ext)}")
        for n in sorted(job.names)[:25]:
            print(f"      {n}")
        if len(job.names) > 25:
            print(f"      ... and {len(job.names) - 25} more")
        for n in sorted(job.names):
            if not n.endswith(".json"):
                continue
            try:
                d = job.read_json(n)
            except Exception as e:
                print(f"    {Path(n).name}: unreadable ({e})")
                continue
            print(f"    {Path(n).name}:")
            items = d.items() if isinstance(d, dict) else enumerate(d)
            for k, v in items:
                if isinstance(v, list):
                    shape = f"list len={len(v)}"
                    if v and isinstance(v[0], list):
                        shape += f" x {len(v[0])}"
                    print(f"        {k}: {shape}")
                elif isinstance(v, dict):
                    print(f"        {k}: dict keys={sorted(v)}")
                else:
                    print(f"        {k}: {type(v).__name__} = {str(v)[:50]}")
        job.close()
    if len(units) > limit:
        print(f"\n(showing {limit} of {len(units)} units)")


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(
        description="Harvest AlphaFold confidence scores, blind to labels.")
    ap.add_argument("results_dir", type=Path,
                    help="folder holding one subfolder or .zip per job "
                         "(a mounted Drive folder works)")
    ap.add_argument("--inspect", action="store_true",
                    help="print the layout and JSON keys, parse nothing")
    ap.add_argument("--out", type=Path, default=OUT_CSV,
                    help=f"output CSV (default {OUT_CSV.relative_to(ROOT)})")
    ap.add_argument("--failures", type=Path, default=FAIL_CSV,
                    help=f"failures CSV (default {FAIL_CSV.relative_to(ROOT)})")
    ap.add_argument("--expect", type=int, default=N_JOBS,
                    help=f"how many jobs job_0001..job_NNNN should exist "
                         f"(default {N_JOBS}); 0 to skip the missing-job check")
    args = ap.parse_args()

    if not args.results_dir.is_dir():
        sys.exit(f"not a directory: {args.results_dir}")
    if args.inspect:
        inspect(args.results_dir)
        return

    print("BLIND HARVEST -- job_map.csv is never opened by this script")
    print(f"results dir: {args.results_dir}")
    units = discover(args.results_dir)
    print(f"job units found: {len(units)}")
    if not units:
        sys.exit("no AF3 job folders or zips found. Run with --inspect to see "
                 "what is actually in there.")

    rows, failures = [], []
    for u in units:
        job = None
        try:
            job = Job(u)
            rows.append(parse_job(job))
        except Blinded:
            raise
        except Exception as e:
            name = u.stem
            try:
                name = job_name_of(job) if job else name
            except Exception:
                pass
            failures.append({"job_name": name, "source": u.name,
                             "reason": f"{type(e).__name__}: {e}"})
        finally:
            if job:
                job.close()

    df = pd.DataFrame(rows, columns=COLUMNS) if rows else pd.DataFrame(columns=COLUMNS)
    df = df.sort_values("job_name").reset_index(drop=True)

    # Jobs with no results at all. The expected names come from the naming
    # convention and a count -- NOT from job_map.csv.
    if args.expect:
        expected = {f"job_{i:04d}" for i in range(1, args.expect + 1)}
        got = set(df["job_name"]) | {f["job_name"] for f in failures}
        for miss in sorted(expected - got):
            failures.append({"job_name": miss, "source": "",
                             "reason": "no results found in results_dir"})
        odd = sorted(n for n in got if not JOB_RE.match(str(n)))
        if odd:
            print(f"\n!! {len(odd)} job name(s) are not job_NNNN: {odd[:5]}")
            print("!! Expected anonymous names from script 06. If the real "
                  "batch was run under different names,")
            print("!! the later join to job_map.csv will not match.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    fails = pd.DataFrame(failures, columns=["job_name", "source", "reason"])
    fails = fails.sort_values("job_name") if not fails.empty else fails
    fails.to_csv(args.failures, index=False)

    print(f"\nwrote {args.out}  ({len(df)} rows, sorted by job_name, "
          f"source={SOURCE!r})")
    print(f"wrote {args.failures}  ({len(fails)} failures)")
    print(f"\nrows written: {len(df)}")
    print(f"failures:     {len(fails)}")
    if not fails.empty:
        print("failure reasons:")
        for reason, n in fails["reason"].str.slice(0, 60).value_counts().items():
            print(f"  {n:>4}  {reason}")

    # Pooled statistics only. Never split by anything -- there is nothing to
    # split by here, and that is the point.
    print("\nper-column statistics, ALL jobs pooled:")
    print(f"  {'column':<18}{'n':>5}{'median':>12}{'min':>12}{'max':>12}")
    for c in NUMERIC:
        s = pd.to_numeric(df[c], errors="coerce").dropna() if len(df) else pd.Series(dtype=float)
        if s.empty:
            print(f"  {c:<18}{0:>5}{'-':>12}{'-':>12}{'-':>12}"
                  + ("   (not available from AF3 output)"
                     if c in ("ipsae", "ipsae_ab", "ipsae_ba", "pdockq2",
                              "pdockq2_ab", "pdockq2_ba",
                              "n_recycles", "fold_seconds")
                     else ""))
            continue
        print(f"  {c:<18}{len(s):>5}{s.median():>12.3f}{s.min():>12.3f}"
              f"{s.max():>12.3f}")


if __name__ == "__main__":
    main()
