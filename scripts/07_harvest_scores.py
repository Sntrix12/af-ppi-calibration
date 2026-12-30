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
#       ... _1 ... _4                            five diffusion samples
#       fold_job_0001_full_data_0.json           pae matrix, per-atom plddt,
#                                                token_chain_ids
#       fold_job_0001_model_0.cif                the structure
#       msas/fold_job_0001_unpaired_msa_chains_a_b.a3m
#       msas/fold_job_0001_paired_msa_chains_a_b.a3m
#       templates/...
#
#   The job name is taken from the file prefix: "fold_X_summary..." -> X.
#
# ONE ROW PER SAMPLE, FIVE ROWS PER JOB.
#   AlphaFold Server returns five diffusion samples per job, not one answer.
#   Every sample has its own summary_confidences_N.json AND its own
#   full_data_N.json, so iptm, ptm, ranking_score, mean_plddt and both
#   inter-chain PAE columns are all per-sample quantities. This script writes
#   all five, one row each, with model_index 0..4. It does not pick a winner:
#   picking one would throw away the only direct measurement of how stable a
#   confidence score is for a given pair, which is the thing this benchmark is
#   about. The run ends with a report of that spread.
#
#   Two columns are per-JOB and are therefore repeated identically on all five
#   rows: msa_depth and msa_depth_paired. AF3 builds the alignment once and
#   diffuses every sample from it, so there is no per-sample MSA.
#   len_a and len_b are per-sample as written but must agree across samples;
#   the run warns if they do not.
#
#   A sample that cannot be parsed is a failure for that sample alone -- the
#   other four are still written -- and the run prints how many jobs ended up
#   with fewer than five rows.
#
# THE SCORES ARE ROUNDED TO TWO DECIMALS by the server: iptm, ptm and
#   ranking_score all arrive as e.g. 0.9, 0.23. The spread across samples is
#   therefore quantised in steps of 0.01, which sets a floor on any SD computed
#   from them. This is the server's rounding, not ours.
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

# AlphaFold Server returns five diffusion samples per job. Used only to decide
# what counts as a short job in the report -- the parser reads whatever indices
# are actually on disk.
N_SAMPLES = 5
# A job whose iptm moves more than this across its five samples is counted and
# listed in the spread report.
SPREAD_THRESHOLD = 0.05

# "source" is first so it shows in any preview: every row says which
# prediction arm it came from, because the two are not interchangeable
# (see docs/DESIGN.md, "Cross-arm comparability").
COLUMNS = ["source", "job_name", "iptm", "ptm", "ranking_score", "mean_plddt",
           "ipsae", "ipsae_ab", "ipsae_ba",
           "pdockq2", "pdockq2_ab", "pdockq2_ba",
           "msa_depth", "min_inter_pae", "mean_inter_pae",
           "len_a", "len_b", "n_recycles", "fold_seconds",
           # model_index is which of the five diffusion samples this row IS
           # (0..4); msa_depth_paired is per-job and repeats on all five rows
           # (AF3 writes two .a3m files per job)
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
    """Parse every diffusion sample of one job.

    Returns (rows, sample_failures): one row dict per sample that could be
    read, and a list of human-readable reasons for the ones that could not.
    Raises ValueError if the job yields nothing at all.
    """
    summaries = job.find(r"_summary_confidences_\d+\.json$")
    if not summaries:
        raise ValueError("no summary_confidences JSON")

    name = job_name_of(job)
    # Per-JOB, not per-sample: AF3 builds the alignment once and diffuses all
    # five samples from it. The same two numbers go on all five rows.
    depth_unpaired = a3m_depth(job, r"unpaired_msa.*\.a3m$")
    depth_paired = a3m_depth(job, r"paired_msa.*\.a3m$")

    rows, sample_failures = [], []
    for n in summaries:
        m = re.search(r"_(\d+)\.json$", n)
        if not m:
            sample_failures.append(f"{Path(n).name}: no sample index in name")
            continue
        idx = int(m.group(1))
        try:
            rows.append(parse_sample(job, n, idx, name,
                                     depth_unpaired, depth_paired))
        except Blinded:
            raise
        except Exception as e:
            sample_failures.append(f"sample {idx}: {type(e).__name__}: {e}")

    if not rows:
        raise ValueError("; ".join(sample_failures) or "no sample parsed")
    return rows, sample_failures


def parse_sample(job, summary_name, idx, name, depth_unpaired, depth_paired):
    """One row: diffusion sample `idx` of this job. Raises ValueError with a
    reason if that sample cannot be read."""
    conf = job.read_json(summary_name)
    for k in ("iptm", "ptm", "ranking_score"):
        if k not in conf:
            raise ValueError(f"summary has no {k!r} (keys: {sorted(conf)[:6]})")

    full = job.find(rf"_full_data_{idx}\.json$")
    if not full:
        raise ValueError(f"no full_data JSON for sample {idx}")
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
        "job_name": name,
        "iptm": float(conf["iptm"]),
        "ptm": float(conf["ptm"]),
        "ranking_score": float(conf["ranking_score"]),
        "mean_plddt": float(plddt.mean()),
        # see header: not AF3 outputs. The _ab / _ba pair exists only to keep
        # the schema identical to the ColabFold arm, where they are real.
        "ipsae": np.nan,
        "ipsae_ab": np.nan,
        "ipsae_ba": np.nan,
        "pdockq2": np.nan,
        "pdockq2_ab": np.nan,
        "pdockq2_ba": np.nan,
        "msa_depth": depth_unpaired,     # per-job, repeated on all five rows
        "min_inter_pae": float(inter.min()),
        "mean_inter_pae": float(inter.mean()),
        "len_a": len_a,
        "len_b": len_b,
        "n_recycles": np.nan,   # see header: not recorded by AF3 server
        "fold_seconds": np.nan,  # see header: not recorded by AF3 server
        "model_index": idx,
        "msa_depth_paired": depth_paired,  # per-job, as above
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


# --------------------------------------------------------------- report ----
def report_sample_spread(df):
    """How much does ipTM move across the five diffusion samples of one job?

    Same shape as the directional report in 08_harvest_colabfold.py: it is a
    property of the measurement, printed every run so it cannot be forgotten.
    Nothing here is split by anything -- there is nothing to split by, and
    that is the point.
    """
    print("\n" + "=" * 70)
    print("SPREAD OF ipTM ACROSS THE FIVE DIFFUSION SAMPLES")
    print("=" * 70)
    if df.empty:
        print("  no rows -- nothing to report")
        return

    g = df.groupby("job_name")["iptm"]
    per_job = pd.DataFrame({
        "n": g.size(),
        # Population SD (ddof=0): these five samples ARE the population AF3
        # returned, not a sample drawn from a larger one.
        "sd": g.std(ddof=0),
        "range": g.max() - g.min(),
        "iptm_min": g.min(),
        "iptm_max": g.max(),
    })
    full = per_job[per_job["n"] == N_SAMPLES]
    short = per_job[per_job["n"] != N_SAMPLES]

    print(f"  jobs: {len(per_job)}   with all {N_SAMPLES} samples: {len(full)}"
          f"   with fewer: {len(short)}")
    if len(short):
        print("  !! jobs with fewer than five rows (see the failures CSV): "
              + ", ".join(f"{j} (n={int(r)})"
                          for j, r in short["n"].items()))
    print("  computed over every job that has at least 2 samples.")

    usable = per_job[per_job["n"] >= 2]
    if usable.empty:
        print("  fewer than 2 samples anywhere -- no spread to measure")
        return

    print(f"\n  {'statistic':<18}{'median':>10}{'p90':>10}{'max':>10}")
    for label, col in (("SD of iptm", "sd"), ("range (max-min)", "range")):
        s = usable[col].dropna()
        print(f"  {label:<18}{s.median():>10.3f}{s.quantile(0.90):>10.3f}"
              f"{s.max():>10.3f}")

    over = usable[usable["range"] > SPREAD_THRESHOLD]
    pct = 100.0 * len(over) / len(usable)
    print(f"\n  jobs whose ipTM range exceeds {SPREAD_THRESHOLD}: "
          f"{len(over)} of {len(usable)}  ({pct:.1f}%)")
    if len(over):
        worst = over.sort_values("range", ascending=False).head(10)
        print("  the widest (job_name, ipTM min -> max, range):")
        for j, r in worst.iterrows():
            print(f"    {j}  {r['iptm_min']:.2f} -> {r['iptm_max']:.2f}"
                  f"   range {r['range']:.2f}")
        if len(over) > len(worst):
            print(f"    ... and {len(over) - len(worst)} more above "
                  f"{SPREAD_THRESHOLD}")

    # Does sample 0 deserve to be the headline? Read, never assumed.
    if "ranking_score" in df:
        best_is_0 = counted = 0
        for _, grp in df.groupby("job_name"):
            rs = pd.to_numeric(grp["ranking_score"], errors="coerce")
            if rs.notna().sum() < 2:
                continue
            counted += 1
            if int(grp.loc[rs.idxmax(), "model_index"]) == 0:
                best_is_0 += 1
        if counted:
            print(f"\n  sample 0 has the highest ranking_score in "
                  f"{best_is_0} of {counted} jobs"
                  + ("  (so sample 0 == the server's own best model)"
                     if best_is_0 == counted else
                     "  !! not always -- see docs/DESIGN.md before using "
                     "sample 0 as the headline"))

    # len_a / len_b must not move between samples of the same job.
    bad_len = [j for j, grp in df.groupby("job_name")
               if grp["len_a"].nunique() > 1 or grp["len_b"].nunique() > 1]
    if bad_len:
        print(f"\n  !! {len(bad_len)} job(s) have different chain lengths in "
              f"different samples: {bad_len[:5]}")
        print("  !! that should be impossible; the chain assignment is suspect.")

    print("\n  NOTE: AlphaFold Server rounds iptm to two decimals, so every")
    print("  spread above is quantised in steps of 0.01. An SD of 0.000 means")
    print("  all five samples reported the same two-decimal value, not that")
    print("  the underlying predictions were identical.")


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
            job_rows, sample_failures = parse_job(job)
            rows.extend(job_rows)
            # A sample that failed while its siblings parsed: recorded, but the
            # job is not thrown away.
            for reason in sample_failures:
                failures.append({"job_name": job_rows[0]["job_name"],
                                 "source": u.name, "reason": reason})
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
    df = df.sort_values(["job_name", "model_index"]).reset_index(drop=True)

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

    n_jobs = df["job_name"].nunique() if len(df) else 0
    print(f"\nwrote {args.out}  ({len(df)} rows, sorted by job_name then "
          f"model_index, source={SOURCE!r})")
    print(f"wrote {args.failures}  ({len(fails)} failures)")
    print(f"\nrows written: {len(df)}  "
          f"({n_jobs} job(s) x up to {N_SAMPLES} diffusion samples)")
    print(f"failures:     {len(fails)}")
    if not fails.empty:
        print("failure reasons:")
        for reason, n in fails["reason"].str.slice(0, 60).value_counts().items():
            print(f"  {n:>4}  {reason}")

    # Pooled statistics only. Never split by anything -- there is nothing to
    # split by here, and that is the point.
    print("\nper-column statistics, ALL rows pooled (five samples per job, so"
          "\neach job contributes five rows to every figure below):")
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

    report_sample_spread(df)


if __name__ == "__main__":
    main()
