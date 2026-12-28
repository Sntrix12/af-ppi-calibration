#!/usr/bin/env python3
# =============================================================================
# 10_run_boltz2.py  --  fold the 320 pairs with Boltz-2 and harvest the scores
#
# The third prediction arm, beside AlphaFold Server (07) and ColabFold (08).
# It does two jobs, and you normally run them as two separate steps:
#
#   --prepare   write one Boltz-2 YAML per pair into an input directory, plus
#               a shell script that runs them.  Needs no GPU and no Boltz
#               install.  Safe to run on a laptop.
#   --harvest   read a finished Boltz-2 output directory and write
#               data/final/scores_blind_boltz2.csv, the same 21 columns as the
#               other two arms, source='boltz2'.
#
# Running the fold itself is deliberately NOT this script's job: it shells out
# to the `boltz` CLI, or you run the generated script on the GPU box yourself.
# That keeps the GPU step inspectable and restartable.
#
# -----------------------------------------------------------------------------
# BLINDING  --  this script never sees a label
# -----------------------------------------------------------------------------
# Its input is data/final/colab_fasta/job_NNNN.fasta: the SAME anonymised files
# the ColabFold arm folded.  Those carry a job name and two sequences and
# nothing else.  Using them, rather than fold_queue.csv, has two consequences
# that both matter:
#
#   1. No label reaches this script.  fold_queue.csv and pairs.csv carry
#      `label` and `tier` columns, and their `id` is literally
#      "{label}_{tier}_{index}".  Reading either would put the ground truth in
#      front of the prediction step, which is the thing the whole design is
#      built to prevent.  read_bytes() below refuses all three label-carrying
#      files by name, not only job_map.csv.
#   2. The arms share job names.  job_0007 means the same pair in the Boltz-2
#      CSV as in the ColabFold CSV, so the three score files join on job_name
#      against the single existing key, and no second key is created.
#
# The join to labels happens once, later, in 09_analyse.py.  Not here.
#
# -----------------------------------------------------------------------------
# WHAT BOLTZ-2 ACTUALLY GIVES US  (verified against the docs, not from memory)
# -----------------------------------------------------------------------------
# Per prediction, Boltz-2 writes into predictions/<name>/:
#       <name>_model_0.cif                 structure, per-token pLDDT in the CIF
#       confidence_<name>_model_0.json     the scores we read
#       pae_<name>_model_0.npz             PAE matrix (needs --write_full_pae)
#       pde_<name>_model_0.npz             PDE matrix (needs --write_full_pde)
#       plddt_<name>_model_0.npz           per-token pLDDT
#       affinity_<name>.json               ligand affinity: not used here
#
# confidence_*.json keys, verbatim from docs/prediction.md:
#       confidence_score, ptm, iptm, ligand_iptm, protein_iptm,
#       complex_plddt, complex_iplddt, complex_pde, complex_ipde,
#       chains_ptm, pair_chains_iptm
#
# The 21 columns, and where each one comes from in this arm:
#
#   source            'boltz2'
#   job_name          the input stem, job_NNNN
#   iptm              confidence JSON "iptm".  SAME NAME, NOT THE SAME NUMBER
#                     as the AlphaFold arms -- see the caveat below.
#   ptm               confidence JSON "ptm".  Same caveat.
#   ranking_score     NaN.  Boltz-2 does emit a ranking quantity,
#                     "confidence_score", but it is documented as
#                     0.8 * complex_plddt + 0.2 * iptm, which is NOT AlphaFold
#                     3's ranking_score.  docs/DESIGN.md already declines to
#                     back-fill this column with ColabFold's differently
#                     defined equivalent, on the grounds that it "would create
#                     a column that looks comparable and is not"; the same
#                     reasoning applies here.  The value is kept in the
#                     sidecar as confidence_score.
#   mean_plddt        confidence JSON "complex_plddt" MULTIPLIED BY 100.
#                     Boltz-2 reports pLDDT on 0-1 (the docs' example shows
#                     complex_plddt 0.8402); both AlphaFold arms report 0-100.
#                     Rescaled so the shared column carries one unit; the raw
#                     0-1 value is in the sidecar as complex_plddt_raw.  Note
#                     it is a per-TOKEN mean, where the AF3 arm averages over
#                     atoms and the ColabFold arm over residues: a third
#                     averaging convention, so the unit now matches but the
#                     quantity still does not.
#   ipsae*, pdockq2*  all six NaN.  Boltz-2 does not emit them and nothing here
#                     reimplements either formula.
#   msa_depth         rows in the a3m/CSV actually used for chain A, when the
#                     MSA is on disk; NaN under --use_msa_server unless the
#                     server's a3m was kept, and NaN in single-sequence mode.
#   min/mean_inter_pae  from pae_*.npz, the two off-diagonal blocks, exactly as
#                     the other two arms compute them.  Requires the fold to
#                     have been run with --write_full_pae; NaN otherwise.
#   len_a, len_b      the two chain lengths, from the input FASTA.
#   n_recycles        --recycling_steps actually passed (recorded by --prepare
#                     in run_manifest.json, read back here).  Boltz does not
#                     write it into its own output.
#   fold_seconds      wall-clock per pair, recorded by the generated runner
#                     into timings.csv.  NaN if that file is absent.
#   model_index       which diffusion sample was read; 0 = model_0, Boltz-2's
#                     best-ranked sample.
#   msa_depth_paired  NaN.  Boltz-2 pairs chains through the `key` column of a
#                     CSV MSA or via the server's pairing, and does not report
#                     a separate paired depth.
#
# THE ipTM CAVEAT, which belongs in the write-up:
#   Boltz-2 is a different architecture from AlphaFold 2-Multimer and from
#   AlphaFold 3.  Its docs define ptm as "Predicted TM score for the complex"
#   and iptm as "Predicted TM score when aggregating at the interfaces", but
#   they do not state the head, the bin layout or the aggregation, and they
#   make no claim that either is comparable to AlphaFold's.  Treat
#   boltz2.iptm and colabfold.iptm as the same NAME for the same INTENT and
#   not as the same quantity: within-arm AUROC is meaningful, a numeric gap
#   between arms is not.  See docs/DESIGN.md, "Cross-arm comparability".
#
# Boltz-2 also emits protein_iptm, which for a two-protein complex is the
# interface number you probably want.  It is written to a sidecar file,
# scores_blind_boltz2_extra.csv, rather than squeezed into the shared schema.
#
# Libraries: pandas, numpy, and the standard library -- the same set the rest
# of the repo already pins.  The YAML is written as text rather than with
# pyyaml, so no new dependency is added.  Boltz itself is NOT imported:
# nothing here needs it installed, and --prepare runs fine on a laptop.
# =============================================================================

import argparse
import csv
import json
import re
import shlex
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

FASTA_DIR = ROOT / "data" / "final" / "colab_fasta"
YAML_DIR = ROOT / "data" / "final" / "boltz_input"
OUT_CSV = ROOT / "data" / "final" / "scores_blind_boltz2.csv"
EXTRA_CSV = ROOT / "data" / "final" / "scores_blind_boltz2_extra.csv"
FAILURES_CSV = ROOT / "data" / "final" / "harvest_failures_boltz2.csv"

SOURCE = "boltz2"
N_JOBS = 320
JOB_RE = re.compile(r"^job_\d{4}$")

# Pinned, with the reason in the preparation banner.
BOLTZ_VERSION = "2.2.1"

# Same 21 columns as 07 and 08, in the same order, so the three arms stack.
COLUMNS = ["source", "job_name", "iptm", "ptm", "ranking_score", "mean_plddt",
           "ipsae", "ipsae_ab", "ipsae_ba",
           "pdockq2", "pdockq2_ab", "pdockq2_ba",
           "msa_depth", "min_inter_pae", "mean_inter_pae",
           "len_a", "len_b", "n_recycles", "fold_seconds",
           "model_index", "msa_depth_paired"]
NUMERIC = [c for c in COLUMNS if c not in ("job_name", "source")]

# Boltz-2-only values, kept beside the shared schema rather than inside it.
EXTRA_COLUMNS = ["source", "job_name", "confidence_score",
                 "protein_iptm", "ligand_iptm",
                 "complex_plddt_raw", "complex_iplddt",
                 "complex_pde", "complex_ipde",
                 "chain_a_ptm", "chain_b_ptm", "pair_iptm_ab", "pair_iptm_ba"]


# ------------------------------------------------------------- blinding ----
class Blinded(Exception):
    pass


# Every file that carries label or tier.  job_map.csv is the key; the other
# two hold label and tier beside the sequences, so they are just as
# disqualifying for a script that runs before the unblinding.
LABEL_CARRYING = ("job_map", "fold_queue", "pairs.csv")


def read_bytes(path):
    """The blinding guard.  Every read in this script comes through here."""
    low = str(path).lower()
    for name in LABEL_CARRYING:
        if name in low:
            raise Blinded(
                f"refusing to read {path}: this script stays blind, and "
                f"{name} carries label/tier. Use the anonymised FASTAs in "
                f"{FASTA_DIR.name}/ instead.")
    return Path(path).read_bytes()


def read_text(path):
    return read_bytes(path).decode("utf-8", errors="ignore")


def read_json(path):
    return json.loads(read_bytes(path))


# ------------------------------------------------------------- the input ----
def read_pair(path):
    """(seq_a, seq_b) from an anonymised job_NNNN.fasta written by 06."""
    lines = [l.strip() for l in read_text(path).splitlines() if l.strip()]
    seq = "".join(l for l in lines if not l.startswith(">"))
    if ":" not in seq:
        raise ValueError(f"{path.name}: no ':' chain separator")
    parts = seq.split(":")
    if len(parts) != 2:
        raise ValueError(f"{path.name}: {len(parts)} chains, expected 2")
    a, b = parts[0].strip(), parts[1].strip()
    if not a or not b:
        raise ValueError(f"{path.name}: an empty chain")
    bad = set(a + b) - set("ACDEFGHIKLMNPQRSTVWYXBZUO")
    if bad:
        raise ValueError(f"{path.name}: non-amino-acid characters {sorted(bad)}")
    return a, b


def collect_jobs(fasta_dir):
    jobs = {}
    for p in sorted(Path(fasta_dir).glob("job_*.fasta")):
        if JOB_RE.match(p.stem):
            jobs[p.stem] = p
    if not jobs:
        sys.exit(f"no job_NNNN.fasta files in {fasta_dir}")
    return jobs


# ----------------------------------------------------------- --prepare -----
def write_yaml(job, seq_a, seq_b, out_dir, msa_mode):
    """
    One Boltz-2 YAML per pair.  Schema per docs/prediction.md:

        version: 1
        sequences:
          - protein: {id: A, sequence: ..., msa: ...}
          - protein: {id: B, sequence: ..., msa: ...}

    Written by hand rather than with yaml.dump so the sequences stay on one
    unwrapped line and the file is diffable.  msa_mode:
      server  - omit the msa key; the fold must pass --use_msa_server
      empty   - msa: empty, single-sequence mode (the docs advise against it)
    """
    if msa_mode == "empty":
        msa_line = "      msa: empty\n"
    else:
        msa_line = ""
    text = (
        "version: 1\n"
        "sequences:\n"
        "  - protein:\n"
        "      id: A\n"
        f"      sequence: {seq_a}\n"
        f"{msa_line}"
        "  - protein:\n"
        "      id: B\n"
        f"      sequence: {seq_b}\n"
        f"{msa_line}"
    )
    path = Path(out_dir) / f"{job}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def prepare(args):
    jobs = collect_jobs(args.fasta_dir)
    out_dir = Path(args.yaml_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"BOLTZ-2 INPUT PREPARATION (no GPU, no boltz install needed)")
    print(f"  reading  : {args.fasta_dir}   ({len(jobs)} anonymised pairs)")
    print(f"  writing  : {out_dir}")
    print(f"  msa mode : {args.msa}")
    print(f"  pinned   : boltz=={BOLTZ_VERSION}")
    if len(jobs) != N_JOBS:
        print(f"  !! {len(jobs)} jobs, expected {N_JOBS}")

    lengths, written, failures = {}, [], []
    for job, path in jobs.items():
        try:
            a, b = read_pair(path)
        except Blinded:
            raise
        except Exception as e:
            failures.append({"job_name": job, "source": path.name,
                             "reason": f"{type(e).__name__}: {e}"})
            continue
        write_yaml(job, a, b, out_dir, args.msa)
        lengths[job] = (len(a), len(b))
        written.append(job)

    # The runner records what the output itself does not: per-pair wall clock
    # and the recycling setting.
    runner = out_dir / "run_boltz2.sh"
    runner.write_text(RUNNER_TEMPLATE.format(
        version=BOLTZ_VERSION,
        yaml_dir=shlex.quote(str(out_dir)),
        recycling=args.recycling_steps,
        samples=args.diffusion_samples,
        msa_flag="--use_msa_server " if args.msa == "server" else "",
    ), encoding="utf-8")
    runner.chmod(0o755)

    manifest = {
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "boltz_version_pinned": BOLTZ_VERSION,
        "n_jobs": len(written),
        "msa_mode": args.msa,
        "recycling_steps": args.recycling_steps,
        "diffusion_samples": args.diffusion_samples,
        "source_fasta_dir": str(args.fasta_dir),
        "chain_lengths": {j: list(v) for j, v in lengths.items()},
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    tot = [sum(v) for v in lengths.values()]
    print()
    print(f"wrote {len(written)} YAML files")
    print(f"wrote {runner}")
    print(f"wrote {out_dir / 'run_manifest.json'}  "
          "(chain lengths, recycling, msa mode: read back by --harvest)")
    if tot:
        print(f"\ntotal tokens per pair: min {min(tot)}, "
              f"median {int(np.median(tot))}, max {max(tot)}")
        print("Boltz run time grows roughly with the square of the token "
              "count, so the")
        print("long tail dominates the wall clock; see the notes in "
              "docs/DESIGN.md.")
    if failures:
        print(f"\n{len(failures)} input(s) unreadable:")
        for f in failures[:5]:
            print(f"  {f['job_name']}: {f['reason']}")
    print("\nNothing has been folded. Run the generated script on the GPU "
          "machine, then")
    print(f"come back with:  python3 {Path(__file__).name} --harvest "
          "<boltz_out_dir>")
    return 0


RUNNER_TEMPLATE = """#!/usr/bin/env bash
# Generated by 10_run_boltz2.py -- runs Boltz-2 over the prepared YAMLs.
# Pinned: boltz=={version}
#
#   pip install "boltz[cuda]=={version}"
# On a GPU older than Ampere (e.g. a T4), add --no_kernels: the cuequivariance
# kernels Boltz ships do not support it.
#
# One pair at a time, so a crash costs one pair and the timings are per pair.
set -u
YAML_DIR={yaml_dir}
OUT_DIR="${{1:?usage: run_boltz2.sh <output_dir> [extra boltz flags...]}}"
shift || true
mkdir -p "$OUT_DIR"
TIMINGS="$OUT_DIR/timings.csv"
[ -f "$TIMINGS" ] || echo "job_name,fold_seconds,exit_code" > "$TIMINGS"

for y in "$YAML_DIR"/job_*.yaml; do
  job=$(basename "$y" .yaml)
  if grep -q "^$job," "$TIMINGS" 2>/dev/null; then
    echo "skip $job (already timed)"; continue
  fi
  echo "=== $job"
  start=$(date +%s)
  boltz predict "$y" \\
      --out_dir "$OUT_DIR" \\
      --recycling_steps {recycling} \\
      --diffusion_samples {samples} \\
      --write_full_pae \\
      --output_format mmcif \\
      {msa_flag}"$@"
  rc=$?
  echo "$job,$(( $(date +%s) - start )),$rc" >> "$TIMINGS"
done
echo "done. timings in $TIMINGS"
"""


# ----------------------------------------------------------- --harvest -----
def find_predictions(out_dir):
    """job_name -> {'confidence': path, 'pae': path, 'model_index': int}."""
    out_dir = Path(out_dir)
    jobs = {}
    for conf in sorted(out_dir.rglob("confidence_*_model_*.json")):
        m = re.match(r"^confidence_(?P<job>.+)_model_(?P<idx>\d+)\.json$",
                     conf.name)
        if not m:
            continue
        job, idx = m.group("job"), int(m.group("idx"))
        cur = jobs.get(job, {}).get("model_index")
        if cur is not None and cur <= idx:
            continue                      # keep model_0, the best sample
        pae = conf.parent / f"pae_{job}_model_{idx}.npz"
        jobs[job] = {"confidence": conf,
                     "pae": pae if pae.exists() else None,
                     "model_index": idx}
    return jobs


def inter_pae(npz_path, len_a, len_b):
    """(min, mean) over the two off-diagonal blocks, as in arms 07 and 08."""
    with np.load(read_bytes_io(npz_path)) as z:
        key = "pae" if "pae" in z else z.files[0]
        pae = np.asarray(z[key], dtype=float)
    if pae.ndim == 3 and pae.shape[0] == 1:
        pae = pae[0]
    n = len_a + len_b
    if pae.shape != (n, n):
        raise ValueError(f"PAE is {pae.shape} but the pair is "
                         f"{len_a}+{len_b}={n}")
    block = np.concatenate([pae[:len_a, len_a:].ravel(),
                            pae[len_a:, :len_a].ravel()])
    return float(block.min()), float(block.mean())


def read_bytes_io(path):
    import io
    return io.BytesIO(read_bytes(path))


def msa_depth_for(job, out_dir):
    """
    Rows in chain A's MSA, if Boltz left one on disk.  NaN is the honest
    answer under --use_msa_server (the server's a3m is not always kept) and in
    single-sequence mode.
    """
    for pat in (f"**/{job}*_A.a3m", f"**/{job}*.a3m", f"**/{job}*.csv"):
        for f in sorted(Path(out_dir).glob(pat)):
            if "timings" in f.name:
                continue
            try:
                if f.suffix == ".a3m":
                    return float(sum(1 for l in read_text(f).splitlines()
                                     if l.startswith(">")))
                rows = list(csv.DictReader(
                    read_text(f).splitlines()))
                if rows and "sequence" in rows[0]:
                    return float(len(rows))
            except Exception:
                continue
    return np.nan


def parse_job(job, files, lengths, timings, n_recycles):
    conf = read_json(files["confidence"])
    for k in ("ptm", "iptm"):
        if k not in conf:
            raise ValueError(f"confidence JSON has no {k!r} "
                             f"(keys: {sorted(conf)})")

    len_a, len_b = lengths.get(job, (np.nan, np.nan))
    min_pae = mean_pae = np.nan
    notes = []
    if files["pae"] is None:
        notes.append("no pae_*.npz (fold ran without --write_full_pae)")
    elif not (len_a == len_a and len_b == len_b):      # NaN check
        notes.append("chain lengths unknown, inter-PAE not computed")
    else:
        min_pae, mean_pae = inter_pae(files["pae"], int(len_a), int(len_b))

    def num(key):
        v = conf.get(key)
        return float(v) if isinstance(v, (int, float)) and \
            not isinstance(v, bool) else np.nan

    chains_ptm = conf.get("chains_ptm") or {}
    pair_iptm = conf.get("pair_chains_iptm") or {}

    def flat(d, i):
        """chains_ptm is keyed by chain index, as a string or an int."""
        for k in (str(i), i):
            v = (d or {}).get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        return np.nan

    def nested(d, i, j):
        """pair_chains_iptm is a dict of dicts, keys likewise either type."""
        for ki in (str(i), i):
            row = (d or {}).get(ki)
            if not isinstance(row, dict):
                continue
            for kj in (str(j), j):
                v = row.get(kj)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
        return np.nan

    row = {
        "source": SOURCE,
        "job_name": job,
        "iptm": num("iptm"),
        "ptm": num("ptm"),
        # NaN on purpose. Boltz-2's confidence_score is a ranking quantity,
        # but its formula (0.8*complex_plddt + 0.2*iptm) is not AF3's, and
        # docs/DESIGN.md already refuses to back-fill this column with
        # ColabFold's differently-defined equivalent. Same rule here; the
        # value is in the sidecar as confidence_score.
        "ranking_score": np.nan,
        # complex_plddt is a per-token mean on a 0-1 scale (the docs' own
        # example shows 0.8402). Both AlphaFold arms report pLDDT on 0-100, so
        # it is rescaled here: one column, one unit. The raw value is kept in
        # the sidecar as complex_plddt_raw.
        "mean_plddt": num("complex_plddt") * 100.0,
        "ipsae": np.nan, "ipsae_ab": np.nan, "ipsae_ba": np.nan,
        "pdockq2": np.nan, "pdockq2_ab": np.nan, "pdockq2_ba": np.nan,
        "msa_depth": np.nan,          # filled by the caller, needs out_dir
        "min_inter_pae": min_pae,
        "mean_inter_pae": mean_pae,
        "len_a": len_a,
        "len_b": len_b,
        "n_recycles": n_recycles,
        "fold_seconds": timings.get(job, np.nan),
        "model_index": files["model_index"],
        "msa_depth_paired": np.nan,
    }
    extra = {
        "source": SOURCE, "job_name": job,
        "confidence_score": num("confidence_score"),
        "protein_iptm": num("protein_iptm"),
        "ligand_iptm": num("ligand_iptm"),
        "complex_plddt_raw": num("complex_plddt"),   # 0-1, exactly as written
        "complex_iplddt": num("complex_iplddt"),
        "complex_pde": num("complex_pde"),
        "complex_ipde": num("complex_ipde"),
        "chain_a_ptm": flat(chains_ptm, 0),
        "chain_b_ptm": flat(chains_ptm, 1),
        "pair_iptm_ab": nested(pair_iptm, 0, 1),
        "pair_iptm_ba": nested(pair_iptm, 1, 0),
    }
    return row, extra, notes


def read_timings(out_dir):
    f = Path(out_dir) / "timings.csv"
    if not f.exists():
        return {}, {}
    secs, codes = {}, {}
    for r in csv.DictReader(read_text(f).splitlines()):
        try:
            secs[r["job_name"]] = float(r["fold_seconds"])
            codes[r["job_name"]] = int(r.get("exit_code") or 0)
        except (KeyError, TypeError, ValueError):
            continue
    return secs, codes


def harvest(args):
    out_dir = Path(args.harvest)
    if not out_dir.exists():
        sys.exit(f"no such directory: {out_dir}")

    print("BLIND HARVEST (Boltz-2) -- job_map.csv is never opened")
    print(f"results dir: {out_dir}")

    manifest_path = Path(args.yaml_dir) / "run_manifest.json"
    lengths, n_recycles = {}, np.nan
    if manifest_path.exists():
        man = read_json(manifest_path)
        lengths = {k: tuple(v) for k, v in man.get("chain_lengths", {}).items()}
        n_recycles = man.get("recycling_steps", np.nan)
        print(f"manifest   : {manifest_path}  "
              f"({len(lengths)} chain lengths, recycling={n_recycles}, "
              f"msa={man.get('msa_mode')})")
    else:
        print(f"manifest   : not found at {manifest_path}; chain lengths will "
              "come from the FASTAs")
    if not lengths and Path(args.fasta_dir).exists():
        for job, p in collect_jobs(args.fasta_dir).items():
            try:
                a, b = read_pair(p)
                lengths[job] = (len(a), len(b))
            except Exception:
                pass

    timings, codes = read_timings(out_dir)
    jobs = find_predictions(out_dir)
    print(f"predictions found: {len(jobs)}; timings rows: {len(timings)}")

    rows, extras, failures, all_notes = [], [], [], []
    for job in sorted(jobs):
        try:
            row, extra, notes = parse_job(job, jobs[job], lengths, timings,
                                          n_recycles)
            row["msa_depth"] = msa_depth_for(job, out_dir)
            rows.append(row)
            extras.append(extra)
            for n in notes:
                all_notes.append((job, n))
        except Blinded:
            raise
        except Exception as e:
            failures.append({"job_name": job,
                             "source": jobs[job]["confidence"].name,
                             "reason": f"{type(e).__name__}: {e}"})

    for job, rc in sorted(codes.items()):
        if rc != 0 and job not in jobs:
            failures.append({"job_name": job, "source": "timings.csv",
                             "reason": f"boltz exited {rc}, no prediction"})
    if args.expect:
        got = set(jobs) | {f["job_name"] for f in failures}
        for miss in sorted({f"job_{i:04d}" for i in range(1, args.expect + 1)}
                           - got):
            failures.append({"job_name": miss, "source": "",
                             "reason": "no prediction found"})

    df = (pd.DataFrame(rows, columns=COLUMNS) if rows
          else pd.DataFrame(columns=COLUMNS)).sort_values("job_name")
    ex = (pd.DataFrame(extras, columns=EXTRA_COLUMNS) if extras
          else pd.DataFrame(columns=EXTRA_COLUMNS)).sort_values("job_name")
    fails = pd.DataFrame(failures, columns=["job_name", "source", "reason"])

    for path, frame, what in ((args.out, df, "shared 21-column schema"),
                              (args.extra, ex, "Boltz-2-only columns"),
                              (args.failures, fails, "failures")):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.reset_index(drop=True).to_csv(path, index=False)
        print(f"wrote {path}  ({len(frame)} rows, {what})")

    if all_notes:
        print(f"\nnotes on {len({j for j, _ in all_notes})} job(s):")
        for note, n in Counter(n for _, n in all_notes).most_common(6):
            print(f"  {n:>4}  {note}")
    if not fails.empty:
        print("\nfailure reasons:")
        for reason, n in fails["reason"].str.slice(0, 70).value_counts().items():
            print(f"  {n:>4}  {reason}")

    print("\nper-column statistics:")
    print(f"  {'column':<18}{'n':>5}{'median':>12}{'min':>12}{'max':>12}")
    for c in NUMERIC:
        s = (pd.to_numeric(df[c], errors="coerce").dropna() if len(df)
             else pd.Series(dtype=float))
        if s.empty:
            why = ""
            if c.startswith(("ipsae", "pdockq2")):
                why = "   (not a Boltz-2 output; see header)"
            elif c == "msa_depth_paired":
                why = "   (Boltz-2 reports no paired depth)"
            elif c in ("min_inter_pae", "mean_inter_pae"):
                why = "   (needs --write_full_pae)"
            print(f"  {c:<18}{0:>5}{'-':>12}{'-':>12}{'-':>12}{why}")
            continue
        print(f"  {c:<18}{len(s):>5}{s.median():>12.3f}{s.min():>12.3f}"
              f"{s.max():>12.3f}")

    print("\nREMINDER: iptm and ptm here are Boltz-2 quantities. They share a "
          "name with")
    print("the AlphaFold arms, not necessarily a scale. Compare within an "
          "arm; see")
    print("docs/DESIGN.md, 'Cross-arm comparability'.")
    return 0


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Prepare Boltz-2 inputs for the 320 anonymised pairs, or "
                    "harvest a finished Boltz-2 run into the shared schema.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", action="store_true",
                   help="write YAML inputs + runner script; no GPU needed")
    g.add_argument("--harvest", metavar="BOLTZ_OUT_DIR",
                   help="parse a finished Boltz-2 output directory")
    ap.add_argument("--fasta-dir", default=str(FASTA_DIR),
                    help=f"anonymised inputs (default {FASTA_DIR})")
    ap.add_argument("--yaml-dir", default=str(YAML_DIR),
                    help=f"where YAMLs and the manifest live "
                         f"(default {YAML_DIR})")
    ap.add_argument("--msa", choices=["server", "empty"], default="server",
                    help="server: omit msa, fold with --use_msa_server "
                         "(default). empty: single-sequence mode, which the "
                         "Boltz docs advise against.")
    ap.add_argument("--recycling-steps", type=int, default=3,
                    help="Boltz default is 3; the docs' AlphaFold3-like "
                         "example uses 10")
    ap.add_argument("--diffusion-samples", type=int, default=1,
                    help="Boltz default is 1")
    ap.add_argument("--out", default=str(OUT_CSV))
    ap.add_argument("--extra", default=str(EXTRA_CSV))
    ap.add_argument("--failures", default=str(FAILURES_CSV))
    ap.add_argument("--expect", type=int, default=0,
                    help="flag missing jobs up to job_NNNN, e.g. 320")
    args = ap.parse_args()

    try:
        return prepare(args) if args.prepare else harvest(args)
    except Blinded as e:
        print(f"\nBLINDING GUARD: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
