#!/usr/bin/env python3
# =============================================================================
# 08_harvest_colabfold.py  --  pull confidence scores out of ColabFold output
# =============================================================================
#
# BLINDING: THIS SCRIPT NEVER OPENS job_map.csv.
#   Everything is keyed by job_name (job_0001 ...). The labels stay sealed
#   until a later script does the join once, deliberately. This is enforced,
#   not promised: every read goes through read_bytes(), which refuses any
#   path containing "job_map".
#
# WHAT FORMAT THIS READS
#   ColabFold (AlphaFold2-Multimer) batch output. Unlike AlphaFold Server,
#   which gives one folder per job, ColabFold writes every job into ONE FLAT
#   directory, with the job name as the filename prefix, plus one shared
#   log.txt for the whole run:
#
#     af-ppi-results/
#       log.txt                         shared: recycles, timing, per-job scores
#       config.json  cite.bibtex        shared run settings
#       job_0001.a3m                    the MSA (msa_depth is counted here)
#       job_0001.done.txt               written only when the job finished
#       job_0001_env  job_0001_pairgreedy   MSA-mode markers (ignored)
#       job_0001_coverage.png  _pae.png  _plddt.png   figures (ignored)
#       job_0001_predicted_aligned_error_v1.json
#           keys: predicted_aligned_error, max_predicted_aligned_error
#       job_0001_scores_rank_001_alphafold2_multimer_v3_model_1_seed_000.json
#           keys: plddt, max_pae, pae, ptm, iptm, ipsae, pdockq, pdockq2
#       job_0001_unrelaxed_rank_001_..._seed_000.pdb    the structure
#
#   Run --inspect on a results folder first; it prints the layout and every
#   JSON key without parsing, so the format is confirmed rather than assumed.
#
# ipSAE AND pDockQ2 ARE READ, NOT COMPUTED.
#   This ColabFold build writes "ipsae" and "pdockq2" straight into the scores
#   JSON (and prints them on the rank_001 line of log.txt). Both are taken
#   from the JSON as they stand. Neither formula is reimplemented here.
#
# ...AND THEY ARE DIRECTIONAL.
#   This build writes them as per-direction dicts, e.g.
#       "ipsae": {"A-B": 0.810, "B-A": 0.859}
#   "A-B" scores chain A's interface residues against chain B; "B-A" does the
#   reverse. They are different questions, so they disagree - sometimes by
#   0.05 or more - and neither is "the" value. A long chain docking onto a
#   short one is not the same measurement as the short one docking onto the
#   long one.
#
#   This script therefore writes THREE columns per metric:
#       ipsae_ab, ipsae_ba, ipsae          ipsae   = mean(ab, ba)
#       pdockq2_ab, pdockq2_ba, pdockq2    pdockq2 = mean(ab, ba)
#   The summary is the arithmetic MEAN of the two directions. That choice is
#   printed at the top of every run so it is visible in the log, and both raw
#   directions are kept so anyone can recompute with max, min, or either
#   direction alone without re-harvesting. Earlier versions of this script
#   wrote the dict as empty rather than reduce it by guesswork; this replaces
#   that, and the end of the run reports how far the two directions actually
#   diverge across the harvest.
#
#   If a future build writes a plain number instead, it goes to the summary
#   column and the _ab / _ba columns are left empty.
#
# n_recycles AND fold_seconds come from log.txt, which reports, per query:
#       Query 7/320: job_0227 (length 121)
#       ... recycle=0 ... recycle=3 ...
#       alphafold2_..._model_1_seed_000 took 70.9s (3 recycles)
#       rank_001_..._seed_000 pLDDT=80.2 pTM=0.512 ipTM=0.134 ipSAE=... pDockQ2=...
#   The "Query" line sets which job the following lines belong to. "(3
#   recycles)" is recorded exactly as printed; note ColabFold counts recycle=0
#   as the first pass, so four recycle lines are reported as 3 recycles.
#
# THE TWO CHAINS are read from the chain IDs in the unrelaxed PDB -- the real
#   per-residue chain assignment -- never by halving the sequence. The a3m's
#   "#len_a,len_b" header is used only as a cross-check.
#
# msa_depth_paired IS DERIVED FROM HEADER STRUCTURE, NOT READ FROM A FIELD.
#   This is the one column in this script that is inferred rather than read,
#   so the rule is written out in full here.
#
#   ColabFold writes ONE a3m per job, not a paired file and an unpaired file,
#   so there is no paired-MSA file to count the way script 07 counts AF3's.
#   But that single file is not an undifferentiated merge. Read in ColabFold
#   v1.6.3 (github.com/sokrypton/ColabFold at tag v1.6.3):
#
#     colabfold/input.py, msa_to_str() calls pair_msa(), which returns
#         pair_sequences(paired_msa, ...) + "\n" + pad_sequences(unpaired, ...)
#     -- so every PAIRED row precedes every UNPAIRED row -- and
#     pair_sequences() builds a paired row's header by appending each later
#     chain's header onto the first with the leading ">" replaced by a tab:
#         if n != 0: line = line.replace(">", "\t", 1)
#     batch.py then writes that string to result_dir/<jobname>.a3m.
#
#   So in the file on disk, a PAIRED row's header names a hit for BOTH chains
#   and an UNPAIRED row's header names one:
#
#     >UniRef100_P42196  203 1.000 ... <TAB>UniRef100_UPI00006C21E4  104 ...
#     >UniRef100_A0A8H5WP08  203 0.263 ...
#
#   THE COUNT: split the header on tabs and count the fields that are NOT
#   numeric. MMseqs2 writes only numbers after an accession, so the number of
#   non-numeric fields is the number of sub-headers. Two or more means paired.
#   msa_depth_paired is the number of such rows.
#
#   WHAT IS EXCLUDED: ColabFold's own query-marker rows, whose headers are
#   numeric only (">101", ">101<TAB>102") -- typically five per file, one per
#   block, because each chain contributes a uniref and an env block. msa_depth
#   counts every ">" line INCLUDING those, so the two columns are not on
#   exactly the same basis; they differ by that handful of rows. Said here
#   rather than quietly reconciled.
#
#   SAFEGUARD: since the source puts every paired row before every unpaired
#   one, the count is only trusted when the rows it found are contiguous from
#   the top. If a one-hit header appears before the last two-hit header, the
#   rule has misfired on that file and msa_depth_paired is left EMPTY with a
#   note, rather than written wrong. No file among the 196 Kaggle jobs fails
#   this check.
#
#   A HOMODIMER WOULD READ AS ZERO, FALSELY: ColabFold takes a homo-oligomer
#   branch that skips pairing altogether and writes numeric-only headers.
#   None of this benchmark's 320 pairs has two identical chains, so it does
#   not arise here -- but it would if the pair set changed.
#
#   Zero is otherwise a real measurement: MMseqs2 found no species carrying a
#   hit for both chains. 21 of the 196 Kaggle jobs are a true zero.
#
#   This column is the only thing in either arm that can test whether ipTM
#   depends on inter-chain co-evolution depth. See docs/DESIGN.md, "MSA
#   depth". It is NOT comparable to the AF3 arm's msa_depth_paired, which
#   comes from a different search against different databases.
#
# ranking_score IS LEFT EMPTY, ON PURPOSE.
#   ColabFold's scores JSON has no such key: the run ranks models by the
#   "multimer" metric but never writes the number out. AlphaFold-Multimer's
#   ranking confidence (0.8*ipTM + 0.2*pTM) could be computed, but AlphaFold
#   SERVER's ranking_score is a different quantity, built from other terms.
#   Putting both in one column would invite a cross-arm comparison that is not
#   like for like, so this arm leaves it blank. iptm and ptm are both present
#   if you want to derive it later, deliberately.
#
# Uses pandas and numpy (plus the standard library for json/paths).
# =============================================================================

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Default outputs are arm-specific so the two harvesters can never
# overwrite each other. Script 07 (AlphaFold Server) writes the *_af3 pair.
DEFAULT_OUT = ROOT / "data" / "final" / "scores_blind_colabfold.csv"
FAIL_CSV = ROOT / "data" / "final" / "harvest_failures_colabfold.csv"
SOURCE = "colabfold"

N_JOBS = 320
JOB_RE = re.compile(r"^job_\d{4}$")
SCORES_RE = re.compile(r"^(?P<job>.+?)_scores_rank_(?P<rank>\d+)_.*\.json$")
PDB_RE = re.compile(r"^(?P<job>.+?)_unrelaxed_rank_(?P<rank>\d+)_.*\.pdb$")

# Same 21 columns as the AlphaFold Server harvester, so the two arms stack.
# "source" is first so it shows in any preview: every row says which arm it
# came from, because the two are not interchangeable (see docs/DESIGN.md,
# "Cross-arm comparability"). The _ab / _ba columns are empty for the AF3
# arm, which has no directional equivalent - the schema still matches.
COLUMNS = ["source", "job_name", "iptm", "ptm", "ranking_score", "mean_plddt",
           "ipsae", "ipsae_ab", "ipsae_ba",
           "pdockq2", "pdockq2_ab", "pdockq2_ba",
           "msa_depth", "min_inter_pae", "mean_inter_pae",
           "len_a", "len_b", "n_recycles", "fold_seconds",
           "model_index", "msa_depth_paired"]
NUMERIC = [c for c in COLUMNS if c not in ("job_name", "source")]

# How the two directions are collapsed into the summary column. Stated here,
# printed at the top of every run, and recorded in docs/DESIGN.md.
SUMMARY_RULE = "mean"
DIRECTIONAL = ["ipsae", "pdockq2"]


class Blinded(Exception):
    pass


def read_bytes(path):
    """The blinding guard. Every read in this script comes through here."""
    if "job_map" in str(path).lower():
        raise Blinded("refusing to read job_map: this script stays blind")
    return Path(path).read_bytes()


def read_text(path):
    return read_bytes(path).decode("utf-8", errors="ignore")


def read_json(path):
    return json.loads(read_bytes(path))


def scalar(value):
    """A plain number, or NaN with the reason, if the key holds something else
    (some builds write per-chain-pair dicts). Never silently reduced."""
    if isinstance(value, bool) or value is None:
        return np.nan, type(value).__name__
    if isinstance(value, (int, float)):
        return float(value), None
    return np.nan, f"{type(value).__name__}"


def _num(v):
    """float(v) if v is genuinely a number, else None."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _key_parts(k):
    """'A-B' -> ('A', 'B').  Also handles 'A_B', 'A,B', ('A','B'), 'AB'."""
    if isinstance(k, (tuple, list)):
        return tuple(str(p) for p in k)
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", str(k)) if p]
    if len(parts) == 1 and len(parts[0]) == 2:      # 'AB'
        return (parts[0][0], parts[0][1])
    return tuple(parts)


def direction_pair(value, chain_a=None, chain_b=None):
    """
    ipSAE and pDockQ2 are directional (see the header). Return

        (ab, ba, summary, note)

    ab / ba are the two raw directions, summary is their mean, note is a
    string when something needed saying (or None).

    The directions are matched to the chain ids read from the PDB, so
    'ipsae_ab' always means chain_a-against-chain_b and not whatever order
    the JSON happened to serialise. If the keys cannot be matched to the
    chains, the sorted key order is used and the note says so - the
    difference between the two is reported either way, so a mix-up would
    change the sign of a per-job difference but not its magnitude.
    """
    if value is None:
        return np.nan, np.nan, np.nan, "absent from the scores JSON"

    n = _num(value)
    if n is not None:                      # a build that writes one number
        return np.nan, np.nan, n, None

    if isinstance(value, dict):
        items = list(value.items())
        if len(items) != 2:
            return (np.nan, np.nan, np.nan,
                    f"dict with {len(items)} keys {sorted(map(str, value))[:4]}, "
                    "expected exactly 2 directions")
        nums = {k: _num(v) for k, v in items}
        if any(v is None for v in nums.values()):
            bad = [str(k) for k, v in nums.items() if v is None]
            return (np.nan, np.nan, np.nan,
                    f"non-numeric value under key(s) {bad}")

        ab = ba = None
        if chain_a is not None and chain_b is not None:
            want_ab = (str(chain_a), str(chain_b))
            want_ba = (str(chain_b), str(chain_a))
            for k, v in nums.items():
                if _key_parts(k) == want_ab:
                    ab = v
                elif _key_parts(k) == want_ba:
                    ba = v
        note = None
        if ab is None or ba is None:       # fall back to a stable order
            ordered = sorted(nums.items(), key=lambda kv: str(kv[0]))
            ab, ba = ordered[0][1], ordered[1][1]
            note = (f"keys {sorted(map(str, value))} could not be matched to "
                    f"chains {chain_a}/{chain_b}; used sorted key order")
        return ab, ba, (ab + ba) / 2.0, note

    if isinstance(value, (list, tuple)) and len(value) == 2:
        nums = [_num(v) for v in value]
        if all(v is not None for v in nums):
            return (nums[0], nums[1], (nums[0] + nums[1]) / 2.0,
                    "stored as a 2-element list; direction order is "
                    "positional, not matched to chain ids")

    return np.nan, np.nan, np.nan, f"{type(value).__name__}, not understood"


# ------------------------------------------------------------ discovery ----
def group_jobs(results_dir):
    """job_name -> {'scores': path, 'pae': path, 'pdb': path, 'a3m': path}.
    Files are grouped by the job prefix of the scores/pdb file names."""
    jobs = defaultdict(dict)
    for p in sorted(results_dir.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        m = SCORES_RE.match(name)
        if m:
            rank = int(m.group("rank"))
            cur = jobs[m.group("job")].get("rank")
            if cur is None or rank < cur:       # keep rank_001
                jobs[m.group("job")].update(scores=p, rank=rank)
            continue
        m = PDB_RE.match(name)
        if m:
            rank = int(m.group("rank"))
            cur = jobs[m.group("job")].get("pdb_rank")
            if cur is None or rank < cur:
                jobs[m.group("job")].update(pdb=p, pdb_rank=rank)
            continue
        if name.endswith("_predicted_aligned_error_v1.json"):
            jobs[name[:-len("_predicted_aligned_error_v1.json")]]["pae"] = p
        elif name.endswith(".a3m"):
            jobs[name[:-4]]["a3m"] = p
        elif name.endswith(".done.txt"):
            jobs[name[:-len(".done.txt")]]["done"] = p
    return dict(jobs)


# ------------------------------------------------------------------ log ----
def parse_log(path):
    """job_name -> {'n_recycles', 'fold_seconds', 'log_iptm', 'log_ptm',
    'log_ipsae', 'log_pdockq2'} from the shared log.txt."""
    if not path.exists():
        return {}, 0
    out, current, lines = {}, None, 0
    q_re = re.compile(r"Query\s+\d+/\d+:\s+(\S+)\s+\(length\s+(\d+)\)")
    took_re = re.compile(r"(\S+)\s+took\s+([\d.]+)s\s+\((\d+)\s+recycles?\)")
    rank_re = re.compile(r"(rank_\d+\S*)\s+pLDDT=([\d.]+)\s+pTM=([\d.]+)\s+"
                         r"ipTM=([\d.]+)(?:\s+ipSAE=([\d.]+))?"
                         r"(?:\s+pDockQ2=([\d.]+))?")
    for line in read_text(path).splitlines():
        lines += 1
        m = q_re.search(line)
        if m:
            current = m.group(1)
            out.setdefault(current, {})["query_length"] = int(m.group(2))
            continue
        if current is None:
            continue
        m = took_re.search(line)
        if m:
            rec = out.setdefault(current, {})
            # One "took" line per model. Keep each; the rank_001 model wins
            # below, and if it cannot be matched the longest run is used.
            rec.setdefault("took", {})[m.group(1)] = (float(m.group(2)),
                                                      int(m.group(3)))
            continue
        m = rank_re.search(line)
        if m:
            rec = out.setdefault(current, {})
            rec["rank_model"] = m.group(1)
            rec["log_plddt"] = float(m.group(2))
            rec["log_ptm"] = float(m.group(3))
            rec["log_iptm"] = float(m.group(4))
            if m.group(5) is not None:
                rec["log_ipsae"] = float(m.group(5))
            if m.group(6) is not None:
                rec["log_pdockq2"] = float(m.group(6))
    # Resolve one (seconds, recycles) per job.
    for job, rec in out.items():
        took = rec.pop("took", {})
        if not took:
            continue
        model = rec.get("rank_model", "")
        hit = next((v for k, v in took.items()
                    if k in model or model.endswith(k)), None)
        if hit is None:
            hit = max(took.values(), key=lambda t: t[0])
            rec["took_ambiguous"] = len(took)
        rec["fold_seconds"], rec["n_recycles"] = hit
    return out, lines


# ---------------------------------------------------------------- parse ----
def chain_lengths_from_pdb(path):
    """Residues per chain, in order of first appearance, from ATOM records."""
    seen, order = {}, []
    for line in read_text(path).splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        chain = line[21:22]
        resid = line[22:27]          # resSeq + insertion code
        if chain not in seen:
            seen[chain], _ = set(), order.append(chain)
        seen[chain].add(resid)
    return [(c, len(seen[c])) for c in order]


def a3m_header_lengths(path):
    """ColabFold's a3m starts with '#len_a,len_b<TAB>1,1'. Cross-check only."""
    first = read_text(path).splitlines()[:1]
    if not first or not first[0].startswith("#"):
        return None
    head = first[0][1:].split("\t")[0]
    try:
        parts = [int(x) for x in head.split(",")]
    except ValueError:
        return None
    return parts or None


def a3m_depth(path):
    return sum(1 for line in read_text(path).splitlines()
               if line.startswith(">"))


# A header field is "numeric" if it is nothing but a number: MMseqs2 writes
# only numbers after an accession, so the non-numeric fields are the
# sub-header names. See the header, "msa_depth_paired IS DERIVED FROM ...".
NUMERIC_FIELD = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")


def a3m_header_names(header):
    """How many sub-headers (accession names) one '>' line carries.

    0 = a query-marker row ('>101', '>101<TAB>102'), 1 = an unpaired hit,
    2+ = a paired hit, one accession per chain.
    """
    fields = header.lstrip(">").rstrip("\n").split("\t")
    return sum(1 for f in fields if f and not NUMERIC_FIELD.match(f))


def a3m_paired_depth(path):
    """Paired-alignment depth, counted from header structure.

    Returns (depth, note). `note` is non-empty when the count could not be
    trusted, in which case `depth` is nan -- the rule is validated by the
    fact that ColabFold writes all paired rows before all unpaired ones, so
    a one-hit header appearing before the last two-hit header means the rule
    has misfired on this file and nothing is written for it.
    """
    paired = single = 0
    last_paired, first_single = -1, None
    for i, line in enumerate(read_text(path).splitlines()):
        if not line.startswith(">"):
            continue
        n = a3m_header_names(line)
        if n >= 2:
            paired += 1
            last_paired = i
        elif n == 1:
            single += 1
            if first_single is None:
                first_single = i
    if paired and first_single is not None and last_paired > first_single:
        return np.nan, (f"paired/unpaired a3m blocks are interleaved "
                        f"(a 1-hit header at line {first_single + 1} precedes "
                        f"a 2-hit header at line {last_paired + 1}); the "
                        f"paired-depth rule does not hold on this file, so "
                        f"msa_depth_paired is left empty")
    return paired, ""


def parse_job(job_name, files, log):
    """Return (row, notes). Raises ValueError with a reason if unusable."""
    notes = []
    if "scores" not in files:
        raise ValueError("no *_scores_rank_*.json")
    sc = read_json(files["scores"])
    for k in ("iptm", "ptm", "plddt"):
        if k not in sc:
            raise ValueError(f"scores JSON has no {k!r} (keys: {sorted(sc)})")

    iptm, bad = scalar(sc["iptm"])
    if bad:
        raise ValueError(f"'iptm' is {bad}, not a number")
    ptm, bad = scalar(sc["ptm"])
    if bad:
        raise ValueError(f"'ptm' is {bad}, not a number")

    plddt = sc["plddt"]
    if isinstance(plddt, (int, float)):
        mean_plddt = float(plddt)
    else:
        arr = np.asarray(plddt, dtype=np.float32)
        if arr.size == 0:
            raise ValueError("'plddt' is empty")
        mean_plddt = float(arr.mean())

    # --- chains, from the structure ---
    # Read before ipSAE / pDockQ2, because those are keyed BY chain and the
    # chain ids are what tell us which direction is which.
    if "pdb" not in files:
        raise ValueError("no *_unrelaxed_rank_*.pdb, cannot identify chains")
    chains = chain_lengths_from_pdb(files["pdb"])
    if len(chains) != 2:
        raise ValueError(f"expected 2 chains in the PDB, found {len(chains)}: "
                         f"{chains[:4]}")
    (chain_a, len_a), (chain_b, len_b) = chains

    # ipSAE / pDockQ2: read as written, both directions kept. The summary
    # column is the mean of the two; see SUMMARY_RULE and the header.
    ipsae_ab, ipsae_ba, ipsae, note_i = direction_pair(
        sc.get("ipsae"), chain_a, chain_b)
    if note_i:
        notes.append(f"ipsae: {note_i}")
    pdockq2_ab, pdockq2_ba, pdockq2, note_p = direction_pair(
        sc.get("pdockq2"), chain_a, chain_b)
    if note_p:
        notes.append(f"pdockq2: {note_p}")

    # --- PAE, preferring the ranked model's own matrix ---
    pae_src = "scores"
    pae_raw = sc.get("pae")
    if pae_raw is None and "pae" in files:
        pae_raw, pae_src = read_json(files["pae"]).get(
            "predicted_aligned_error"), "pae_v1"
    if pae_raw is None:
        raise ValueError("no PAE matrix in the scores JSON or the "
                         "_predicted_aligned_error_v1.json")
    pae = np.asarray(pae_raw, dtype=np.float32)
    total = len_a + len_b
    if pae.shape != (total, total):
        raise ValueError(f"PAE from {pae_src} is {pae.shape} but the PDB has "
                         f"{len_a}+{len_b}={total} residues")
    idx = np.arange(total) < len_a
    inter = np.concatenate([pae[np.ix_(idx, ~idx)].ravel(),
                            pae[np.ix_(~idx, idx)].ravel()])
    if inter.size == 0:
        raise ValueError("no inter-chain PAE values")

    # --- MSA depth, and the a3m header as a cross-check on the lengths ---
    msa_depth = np.nan
    msa_depth_paired = np.nan
    if "a3m" in files:
        msa_depth = a3m_depth(files["a3m"])
        head = a3m_header_lengths(files["a3m"])
        if head and len(head) == 2 and sorted(head) != sorted((len_a, len_b)):
            notes.append(f"a3m header says {head} but the PDB has "
                         f"{[len_a, len_b]}; PDB used")
        # Derived from header structure, not read from a field; the rule and
        # its safeguard are set out in the header of this script.
        msa_depth_paired, note_mp = a3m_paired_depth(files["a3m"])
        if note_mp:
            notes.append(note_mp)
        elif msa_depth_paired > msa_depth:
            notes.append(f"paired depth {msa_depth_paired} exceeds total "
                         f"depth {msa_depth}; the count is wrong, left empty")
            msa_depth_paired = np.nan

    rec = log.get(job_name, {})
    if rec.get("took_ambiguous"):
        notes.append(f"{rec['took_ambiguous']} models timed in the log; "
                     f"the slowest was used for fold_seconds")
    if "query_length" in rec and rec["query_length"] != total:
        notes.append(f"log says length {rec['query_length']} but the PDB has "
                     f"{total}")

    row = {
        "source": SOURCE,
        "job_name": job_name,
        "iptm": iptm,
        "ptm": ptm,
        "ranking_score": np.nan,   # see header: ColabFold does not write one
        "mean_plddt": mean_plddt,
        "ipsae": ipsae,
        "ipsae_ab": ipsae_ab,
        "ipsae_ba": ipsae_ba,
        "pdockq2": pdockq2,
        "pdockq2_ab": pdockq2_ab,
        "pdockq2_ba": pdockq2_ba,
        "msa_depth": msa_depth,
        "min_inter_pae": float(inter.min()),
        "mean_inter_pae": float(inter.mean()),
        "len_a": len_a,
        "len_b": len_b,
        "n_recycles": rec.get("n_recycles", np.nan),
        "fold_seconds": rec.get("fold_seconds", np.nan),
        # this arm: the rank that was read (1 = rank_001, the best model)
        "model_index": files.get("rank", np.nan),
        # counted from the merged a3m's header structure; see the header
        "msa_depth_paired": msa_depth_paired,
    }
    return row, notes


def paired_depth_report(df):
    """What the derived paired depth looks like across the harvest.

    Printed every run because the column is inferred from header structure
    rather than read from a field (see the script header), so it should never
    be used without its caveats in view.
    """
    print("\n" + "=" * 70)
    print("PAIRED MSA DEPTH  (derived from a3m header structure, not a field)")
    print("=" * 70)
    if df.empty:
        print("  no rows -- nothing to report")
        return
    s = pd.to_numeric(df["msa_depth_paired"], errors="coerce")
    total = pd.to_numeric(df["msa_depth"], errors="coerce")
    ok = s.dropna()
    print(f"  counted for {len(ok)} of {len(df)} job(s)"
          + ("" if len(ok) == len(df)
             else f"; {len(df) - len(ok)} left empty -- see the notes column"))
    if ok.empty:
        return
    print(f"  median {ok.median():.0f}   p10 {ok.quantile(0.10):.0f}   "
          f"p90 {ok.quantile(0.90):.0f}   min {ok.min():.0f}   "
          f"max {ok.max():.0f}")

    zero = ok[ok == 0]
    print(f"\n  jobs with ZERO paired sequences: {len(zero)} of {len(ok)} "
          f"({100.0 * len(zero) / len(ok):.1f}%)")
    print("  MMseqs2 found no species carrying a hit for both chains. For such")
    print("  a job there is no inter-chain co-evolution signal at all, so its")
    print("  ipTM rests on templates and the model's priors alone. These are")
    print("  the jobs to look at first in any depth-vs-ipTM analysis.")
    if len(zero):
        names = sorted(df.loc[zero.index, "job_name"])
        shown = names[:20]
        print("  " + ", ".join(shown)
              + (f", ... and {len(names) - len(shown)} more"
                 if len(names) > len(shown) else ""))
    thin = ok[(ok > 0) & (ok < 10)]
    if len(thin):
        print(f"  jobs with 1-9 paired sequences (effectively none): "
              f"{len(thin)}")

    frac = (ok / total.reindex(ok.index)).replace([np.inf, -np.inf], np.nan)
    frac = frac.dropna()
    if len(frac):
        print(f"\n  paired rows as a fraction of total a3m depth: "
              f"median {frac.median():.3f}   max {frac.max():.3f}")
        print("  (msa_depth counts the query-marker rows and this does not, "
              "so the\n  two are not on exactly the same basis; see the "
              "header.)")
    print("\n  NOT comparable to the af3_server arm's msa_depth_paired: that")
    print("  one is a different search against different databases. Use this")
    print("  column within this arm only. See docs/DESIGN.md, \"MSA depth\".")


def direction_report(df):
    """
    How far apart are the two directions, across everything harvested so far?

    This is the number the limitations section needs: if A-B and B-A routinely
    differ by more than the gap between a real pair and a fake one, then the
    choice of summary is doing real work and has to be declared.
    """
    print("\nDIRECTIONAL DISAGREEMENT  |A-B minus B-A|, across jobs harvested "
          "so far")
    print("  (the spread the summary column is hiding; quote the median and "
          "max)")
    if not len(df):
        print("  no rows harvested - nothing to report")
        return

    print(f"  {'metric':<10}{'n':>5}{'median':>10}{'mean':>10}{'p90':>10}"
          f"{'max':>10}{'>0.05':>8}{'>0.10':>8}{'summary range':>18}")
    for col in DIRECTIONAL:
        a = pd.to_numeric(df.get(f"{col}_ab"), errors="coerce")
        b = pd.to_numeric(df.get(f"{col}_ba"), errors="coerce")
        if a is None or b is None:
            print(f"  {col:<10} columns absent")
            continue
        d = (a - b).abs().dropna()
        if not len(d):
            print(f"  {col:<10}{0:>5}   no job has both directions")
            continue
        summ = pd.to_numeric(df[col], errors="coerce").dropna()
        rng = (f"{summ.min():.3f}-{summ.max():.3f}" if len(summ) else "n/a")
        print(f"  {col:<10}{len(d):>5}{d.median():>10.4f}{d.mean():>10.4f}"
              f"{d.quantile(0.90):>10.4f}{d.max():>10.4f}"
              f"{int((d > 0.05).sum()):>8}{int((d > 0.10).sum()):>8}"
              f"{rng:>18}")

    # Does the disagreement track chain-length asymmetry? That is the usual
    # cause: the two directions normalise by different interface sizes.
    if "len_a" in df.columns and "len_b" in df.columns:
        la = pd.to_numeric(df["len_a"], errors="coerce")
        lb = pd.to_numeric(df["len_b"], errors="coerce")
        ratio = (la.combine(lb, max) / la.combine(lb, min))
        for col in DIRECTIONAL:
            a = pd.to_numeric(df.get(f"{col}_ab"), errors="coerce")
            b = pd.to_numeric(df.get(f"{col}_ba"), errors="coerce")
            if a is None or b is None:
                continue
            ok = ratio.notna() & (a - b).abs().notna()
            if ok.sum() >= 10:
                r = np.corrcoef(ratio[ok], (a - b).abs()[ok])[0, 1]
                print(f"  {col}: correlation between |A-B - B-A| and the "
                      f"chain-length ratio = {r:+.3f} (n = {int(ok.sum())})")
        print("  (a positive correlation means the more lopsided the pair, "
              "the more the")
        print("   two directions disagree - which is what you would expect, "
              "and worth saying)")


# -------------------------------------------------------------- inspect ----
def inspect(results_dir, limit_jobs=2):
    print(f"INSPECTING {results_dir}\n" + "=" * 72)
    files = [p for p in sorted(results_dir.rglob("*")) if p.is_file()]
    print(f"{len(files)} files, flat layout: "
          f"{len({p.parent for p in files})} directory(ies)")
    print(f"by extension: {dict(Counter(p.suffix for p in files))}")
    jobs = group_jobs(results_dir)
    job_like = {k: v for k, v in jobs.items() if "scores" in v}
    print(f"job prefixes with a scores JSON: {len(job_like)}")
    shared = [p.name for p in files if not re.match(r"^job_|^\S+_scores_", p.name)
              and "_" not in p.name.split(".")[0][:4]]
    print(f"shared/run-level files: {sorted(set(shared))[:8]}")

    for job in sorted(job_like)[:limit_jobs]:
        print(f"\n--- {job}")
        for key, p in sorted(jobs[job].items()):
            if isinstance(p, Path):
                print(f"    {key:<8} {p.name}  ({p.stat().st_size:,} B)")
        for key in ("scores", "pae"):
            p = jobs[job].get(key)
            if not p:
                continue
            d = read_json(p)
            print(f"    KEYS of {p.name}:")
            for k, v in d.items():
                if isinstance(v, list):
                    shape = f"list len={len(v)}"
                    if v and isinstance(v[0], list):
                        shape += f" x {len(v[0])}"
                    elif v:
                        shape += f" of {type(v[0]).__name__}"
                    print(f"        {k}: {shape}")
                else:
                    print(f"        {k}: {type(v).__name__} = {str(v)[:40]}")
        p = jobs[job].get("pdb")
        if p:
            print(f"    PDB chains: {chain_lengths_from_pdb(p)}")
        p = jobs[job].get("a3m")
        if p:
            print(f"    a3m: {a3m_depth(p)} sequences, "
                  f"header lengths {a3m_header_lengths(p)}")

    log_path = results_dir / "log.txt"
    print(f"\n--- log.txt: {'found' if log_path.exists() else 'NOT FOUND'}")
    if log_path.exists():
        log, n = parse_log(log_path)
        print(f"    {n} lines, {len(log)} queries recognised")
        for job in sorted(log)[:3]:
            print(f"    {job}: " + ", ".join(
                f"{k}={v}" for k, v in sorted(log[job].items())))


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser(
        description="Harvest ColabFold confidence scores, blind to labels.")
    ap.add_argument("results_dir", type=Path,
                    help="the flat ColabFold output folder (a mounted Drive "
                         "folder works)")
    ap.add_argument("--inspect", action="store_true",
                    help="print the layout and every JSON key, parse nothing")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"output CSV (default {DEFAULT_OUT.relative_to(ROOT)})")
    ap.add_argument("--failures", type=Path, default=FAIL_CSV,
                    help=f"failures CSV (default {FAIL_CSV.relative_to(ROOT)})")
    ap.add_argument("--expect", type=int, default=N_JOBS,
                    help=f"how many jobs job_0001..job_NNNN should exist "
                         f"(default {N_JOBS}); 0 to skip the missing check")
    args = ap.parse_args()

    if not args.results_dir.is_dir():
        sys.exit(f"not a directory: {args.results_dir}")
    if args.inspect:
        inspect(args.results_dir)
        return

    print("BLIND HARVEST (ColabFold) -- job_map.csv is never opened")
    print(f"results dir: {args.results_dir}")
    if args.out.exists():
        try:
            prev = pd.read_csv(args.out)
            other = sorted(set(prev.get("source", pd.Series(dtype=str)).dropna())
                           - {SOURCE})
            print(f"\n!! {args.out.name} already exists with {len(prev)} rows "
                  f"and WILL BE OVERWRITTEN.")
            if other:
                print(f"!! It holds rows from another arm ({other}). Stop now "
                      f"and pass --out somewhere else.")
        except Exception:
            pass

    print(f"\nDIRECTIONAL SCORES: ipSAE and pDockQ2 are written per direction "
          f"(A-B and B-A).")
    print(f"  Both directions are kept as ipsae_ab/ipsae_ba and "
          f"pdockq2_ab/pdockq2_ba;")
    print(f"  the 'ipsae' and 'pdockq2' columns are the {SUMMARY_RULE.upper()} "
          f"of the two directions.")
    print(f"  How far the two actually diverge is reported at the end of this "
          f"run.")

    jobs = group_jobs(args.results_dir)
    log, log_lines = parse_log(args.results_dir / "log.txt")
    print(f"\njob prefixes found: {len(jobs)}; "
          f"log.txt: {log_lines} lines, {len(log)} queries")

    rows, failures, all_notes = [], [], []
    for job_name in sorted(jobs):
        files = jobs[job_name]
        if "scores" not in files:
            have = sorted(k for k, v in files.items() if isinstance(v, Path))
            failures.append({"job_name": job_name, "source": "",
                             "reason": f"no scores JSON (has: {have})"})
            continue
        try:
            row, notes = parse_job(job_name, files, log)
            rows.append(row)
            for n in notes:
                all_notes.append((job_name, n))
        except Blinded:
            raise
        except Exception as e:
            failures.append({"job_name": job_name,
                             "source": files["scores"].name,
                             "reason": f"{type(e).__name__}: {e}"})

    df = (pd.DataFrame(rows, columns=COLUMNS) if rows
          else pd.DataFrame(columns=COLUMNS))
    df = df.sort_values("job_name").reset_index(drop=True)

    if args.expect:
        expected = {f"job_{i:04d}" for i in range(1, args.expect + 1)}
        got = set(df["job_name"]) | {f["job_name"] for f in failures}
        for miss in sorted(expected - got):
            failures.append({"job_name": miss, "source": "",
                             "reason": "no results found in results_dir"})
        odd = sorted(n for n in got if not JOB_RE.match(str(n)))
        if odd:
            print(f"\n!! {len(odd)} job name(s) are not job_NNNN: {odd[:5]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    fails = pd.DataFrame(failures, columns=["job_name", "source", "reason"])
    if not fails.empty:
        fails = fails.sort_values("job_name")
    fails.to_csv(args.failures, index=False)

    print(f"\nwrote {args.out}  ({len(df)} rows, sorted by job_name, "
          f"source={SOURCE!r})")
    print(f"wrote {args.failures}  ({len(fails)} failures)")
    print(f"\nrows written: {len(df)}")
    print(f"failures:     {len(fails)}")
    if not fails.empty:
        print("failure reasons:")
        for reason, n in fails["reason"].str.slice(0, 64).value_counts().items():
            print(f"  {n:>4}  {reason}")
    if all_notes:
        print(f"\nnotes on {len({j for j, _ in all_notes})} job(s):")
        for note, n in Counter(n for _, n in all_notes).most_common(8):
            print(f"  {n:>4}  {note}")

    direction_report(df)

    # Cross-check the JSON against what the log printed for the same job. If
    # these disagree, the log lines have been attached to the wrong jobs.
    if log and len(df):
        checks = [("iptm", "log_iptm"), ("ptm", "log_ptm"),
                  ("ipsae", "log_ipsae"), ("pdockq2", "log_pdockq2")]
        print("\nJSON vs log.txt cross-check (same job, same model):")
        for col, logkey in checks:
            pairs = [(r[col], log.get(r["job_name"], {}).get(logkey))
                     for _, r in df.iterrows()]
            pairs = [(a, b) for a, b in pairs
                     if b is not None and pd.notna(a)]
            if not pairs:
                print(f"  {col:<10} not comparable (absent from one side)")
                continue
            diffs = [abs(a - b) for a, b in pairs]
            worst = max(diffs)
            ok = sum(1 for d in diffs if d <= 0.01)
            print(f"  {col:<10} {ok}/{len(pairs)} agree within 0.01, "
                  f"worst gap {worst:.4f}" + ("" if worst <= 0.01 else
                                              "   <-- CHECK THIS"))

        # For the directional metrics the log prints ONE number while the
        # JSON holds two. Work out which one the log is quoting, rather than
        # reporting a mismatch against the mean and leaving it there.
        for col, logkey in [("ipsae", "log_ipsae"),
                            ("pdockq2", "log_pdockq2")]:
            cands = {"ab": [], "ba": [], "mean": [], "max": [], "min": []}
            n = 0
            for _, r in df.iterrows():
                lv = log.get(r["job_name"], {}).get(logkey)
                a, b = r.get(f"{col}_ab"), r.get(f"{col}_ba")
                if lv is None or pd.isna(a) or pd.isna(b):
                    continue
                n += 1
                cands["ab"].append(abs(a - lv))
                cands["ba"].append(abs(b - lv))
                cands["mean"].append(abs((a + b) / 2 - lv))
                cands["max"].append(abs(max(a, b) - lv))
                cands["min"].append(abs(min(a, b) - lv))
            if not n:
                continue
            print(f"  what does log.txt quote for {col}? "
                  f"(n = {n} jobs, count agreeing within 0.001)")
            for which, ds in sorted(cands.items(),
                                    key=lambda kv: -sum(d <= 0.001
                                                        for d in kv[1])):
                hits = sum(d <= 0.001 for d in ds)
                print(f"      {which:<5} {hits:>4}/{n}   "
                      f"median gap {np.median(ds):.4f}")

    print("\nper-column statistics, ALL jobs pooled:")
    print(f"  {'column':<18}{'n':>5}{'median':>12}{'min':>12}{'max':>12}")
    for c in NUMERIC:
        s = (pd.to_numeric(df[c], errors="coerce").dropna() if len(df)
             else pd.Series(dtype=float))
        if s.empty:
            why = {"ranking_score": "   (ColabFold writes none; see header)",
                   "msa_depth_paired": "   (no a3m found for any job)"}
            print(f"  {c:<18}{0:>5}{'-':>12}{'-':>12}{'-':>12}{why.get(c, '')}")
            continue
        print(f"  {c:<18}{len(s):>5}{s.median():>12.3f}{s.min():>12.3f}"
              f"{s.max():>12.3f}")

    paired_depth_report(df)


if __name__ == "__main__":
    main()
