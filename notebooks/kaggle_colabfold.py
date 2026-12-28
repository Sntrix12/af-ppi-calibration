#!/usr/bin/env python3
"""
kaggle_colabfold.py -- run the ColabFold arm on Kaggle, across several sessions.

WHY THIS FILE EXISTS
--------------------
The ColabFold arm of this benchmark is 320 folds.  A free Kaggle GPU session is
capped (see SESSION NOTES below), so the arm has to be finished across several
sessions.  That only works if a later session can tell which jobs are already
done and skip them.  ColabFold already has that mechanism, so this script does
not reimplement it -- it feeds it.

Paste this whole file into one Kaggle notebook cell and run it.  Run it again in
the next session and it picks up where it stopped.

BLINDING -- READ THIS FIRST
---------------------------
This script is part of a blinded benchmark.  The ground truth (which pairs are
real interactions and which are decoys) lives in data/final/job_map.csv on the
local machine and must not reach the prediction step.  This script therefore:

  * reads ONLY the anonymous FASTA files, whose headers are job_NNNN and carry
    no label, no tier and no PDB id;
  * refuses, in code and not merely by convention, to open any file whose name
    looks label-carrying (see LABEL_CARRYING / read_bytes below).

Nothing here joins a label to a score.  That join happens once, later,
deliberately, in scripts/09_analyse.py.

WHAT IT DOES
------------
 1. Installs ColabFold, pinned (see THE PIN below).
 2. Downloads the AlphaFold2 parameters (3.82 GiB; a fresh Kaggle session has an
    empty cache, so this happens once per session).
 3. Copies every FASTA out of the read-only input dataset into one flat
    directory, because ColabFold's get_queries() wants a single directory.
 4. Marks the jobs listed in done_so_far.csv as already done, so ColabFold skips
    them (see SKIP LIST below).
 5. Runs the folds with the same settings as the Colab run.
 6. Packs the files the harvester needs into one zip, and writes the next
    session's done_so_far.csv.

SKIP LIST
---------
The skip list is a CSV in the input dataset:

    /kaggle/input/af-ppi-fastas/done_so_far.csv

with one column, job_name, holding the jobs that have already produced scores.
For each row this script touches <result_dir>/<job_name>.done.txt, which is the
marker ColabFold's run() already tests for.  It checks that marker BEFORE it
prints the "Query N/M" line, so a skipped job prints
"Skipping <jobname> (already done)" instead.

It is a CSV of SCORED jobs rather than a copy of the previous session's
done-markers because the two are not the same set.  Four jobs in the Drive run
have a .done.txt but no scores JSON: ColabFold touched the marker, but the usable
output is not there.  Copying markers forward would skip those four permanently
and silently, leaving the arm four jobs short with nothing in the log to say so.
The CSV lists only jobs that really produced scores, so those four return to the
queue and get refolded.

The script refuses to read the CSV at all if it has a label or tier column.  A
skip list has no reason to carry ground truth, and a column that should not be
there means the file was built by the wrong code path.

For the same reason, the CSV this script writes at the end is built from jobs
that have a rank_001 scores JSON, not from jobs that have a done-marker, and it
reports any job that has the marker without the scores.

THE PIN
-------
The Colab notebook that started this arm installs ColabFold from the tip of the
default branch, unpinned:

    pip install -q --no-warn-conflicts \
      "colabfold[alphafold-minus-jax] @ git+https://github.com/sokrypton/ColabFold"

-- so the Colab run has no version number of its own; it was whatever main was
that day.  Two things narrow it down to one release:

  * The harvested ColabFold log prints "ipSAE=" and "pDockQ2=" on every job.
    Those come from colabfold/alphafold/ipsae.py, which exists at tag v1.6.3 and
    does NOT exist at v1.6.2, v1.6.1, v1.6.0 or v1.5.5 (checked by requesting
    that path at each tag: 404 at every tag below v1.6.3, 200 at v1.6.3).  The
    string "ipsae" likewise appears 0 times in colabfold/batch.py at v1.6.1 and
    v1.6.2, and 5 times at v1.6.3.
  * v1.6.3 is the newest release (2026-09-14) and the version the batch notebook
    titles itself with.

So the Colab run was v1.6.3, or main at some commit after v1.6.3 was cut.  This
script pins v1.6.3, which is the earliest version consistent with the evidence.
To check that against the real thing rather than against this reasoning, see
CHECKING THE PIN AGAINST THE COLAB RUN below.

SETTINGS
--------
The Colab batch notebook does not call the colabfold_batch CLI.  It imports
colabfold.batch.run() and passes keyword arguments, and several of its values
differ from the CLI's defaults (relax_max_iterations is 200 in the notebook and
2000 on the CLI; the CLI flag is --num-recycle, singular, while the keyword is
num_recycles, plural).  This script therefore calls run() with the same keyword
arguments rather than shelling out, so the two arms are configured identically.

The notebook passes the old display strings "MMseqs2 (UniRef+Environmental)" and
"unpaired+paired"; run() maps those to "mmseqs2_uniref_env" and
"unpaired_paired" through its own backwards-compatibility table before using
them, so this script passes the canonical values directly.  Same behaviour,
fewer moving parts.

SESSION NOTES
-------------
  * Internet must be ON (Notebook settings -> Internet).  ColabFold needs it for
    pip, for the parameters, and for every MSA (the MMseqs2 server).  Without it
    every job fails.
  * Accelerator must be a GPU.  On CPU this will not finish.
  * ColabFold writes job_NNNN.done.txt the moment a job finishes, so if the
    session is killed mid-run you lose at most the one job in flight.
  * Kaggle's published figures are 30 GPU hours per week and a 9-hour session
    limit; the session limit is reported elsewhere as 12 hours and I could not
    confirm which is current, so plan against 9.

CHECKING THE PIN AGAINST THE COLAB RUN
--------------------------------------
run() writes config.json into the result directory, and it contains both

    "version": importlib_metadata.version("colabfold")
    "commit":  get_commit()

so the Google Drive result folder from the Colab run already records the exact
version and commit that produced those 84 results.  Open
<drive result folder>/config.json and read those two keys.  If "version" is not
1.6.3, change COLABFOLD_REF below to match it before folding anything else --
otherwise the two halves of this arm were produced by different code.

Verified against ColabFold v1.6.3 source, not from memory:
  colabfold/batch.py         -- run() signature, config.json contents, the
                                skip logic, the "Query N/M" line, ipSAE/pDockQ2
  colabfold/input.py         -- get_queries() and its sort order
  colabfold/download.py      -- parameter URL and cache location
  pyproject.toml             -- extras and the jax version range
  batch/AlphaFold2_batch.ipynb -- the install cell and the run() call
"""

import csv
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# The pin.  See THE PIN in the header before changing it.
COLABFOLD_REF = "v1.6.3"
COLABFOLD_SPEC = (
    f"colabfold[alphafold] @ git+https://github.com/sokrypton/ColabFold@{COLABFOLD_REF}"
)

# ColabFold v1.6.3 requires jax >=0.6.2,<0.12 (pyproject.toml).  The Colab
# notebook installs the "alphafold-minus-jax" extra because Colab already ships a
# CUDA-enabled jax in that range.  Kaggle's preinstalled jax is not guaranteed to
# be, so this script asks for the full "alphafold" extra and a CUDA jax in the
# same pip call, letting the resolver satisfy both at once.
JAX_SPEC = "jax[cuda12]>=0.6.2,<0.12"

# Where the FASTAs are.  Searched recursively: if you uploaded a zip containing a
# folder, Kaggle will have unpacked it to a subdirectory.
INPUT_ROOT = Path("/kaggle/input/af-ppi-fastas")

# Everything this script writes.
WORK = Path("/kaggle/working")
STAGED_FASTA_DIR = WORK / "fasta_all"      # one flat directory for get_queries()
RESULT_DIR = WORK / "results"              # ColabFold's result_dir
PACK_PATH = WORK / "colabfold_carryover.zip"
MANIFEST_PATH = WORK / "done_so_far.csv"

# The skip list.  A CSV listing the jobs that have already produced scores, in a
# column named job_name.  See SKIP LIST in the header for why it is a CSV of
# scored jobs rather than a copy of the previous session's done-markers.
DONE_CSV = INPUT_ROOT / "done_so_far.csv"
DONE_CSV_NAME = "done_so_far.csv"
JOB_COLUMN = "job_name"

# A skip list has no business carrying ground truth.  If either of these turns up
# as a column, the script stops rather than reading the file.
FORBIDDEN_COLUMNS = ("label", "tier")

N_JOBS_EXPECTED = 320

# Folding settings, matching the Colab batch notebook's run() call.
NUM_MODELS = 1
NUM_RECYCLES = 3
NUM_RELAX = 0
RELAX_MAX_ITERATIONS = 200          # notebook value; irrelevant while NUM_RELAX is 0
USE_TEMPLATES = False
DO_NOT_OVERWRITE_RESULTS = True     # -> keep_existing_results, the skip mechanism
ZIP_RESULTS = False                 # keep per-job files; the done-marker path
MSA_MODE = "mmseqs2_uniref_env"     # == "MMseqs2 (UniRef+Environmental)"
PAIR_MODE = "unpaired_paired"       # == "unpaired+paired"
MODEL_TYPE = "auto"                 # resolves to alphafold2_multimer_v3 for pairs
MODEL_ORDER = [1, 2, 3, 4, 5]
RANK_BY = "auto"
STOP_AT_SCORE = 100
USE_FAST_KERNELS = False
USER_AGENT = "colabfold/kaggle-batch"

FASTA_SUFFIXES = (".fasta", ".fa", ".faa")

# ---------------------------------------------------------------------------
# BLINDING GUARD
# ---------------------------------------------------------------------------

# Substrings that mark a file as carrying ground truth.  job_map.csv is the key;
# fold_queue.csv and pairs.csv carry label and tier columns too, and either would
# let the key be rebuilt by sequence match.
LABEL_CARRYING = ("job_map", "fold_queue", "pairs.csv")


class Blinded(Exception):
    """Raised when something tries to open a file that carries the ground truth."""


def read_bytes(path):
    """The only way this script is allowed to read a file.

    Enforced in code rather than stated in a comment, so that a later edit that
    reaches for the label file fails loudly instead of quietly unblinding the
    benchmark.
    """
    low = str(path).lower()
    for name in LABEL_CARRYING:
        if name in low:
            raise Blinded(
                f"refusing to read {path}: '{name}' marks a label-carrying file. "
                "This script is blind by design; the labels are joined once, "
                "later, in scripts/09_analyse.py."
            )
    return Path(path).read_bytes()


def read_text(path):
    return read_bytes(path).decode("utf-8")


# ---------------------------------------------------------------------------
# STEPS
# ---------------------------------------------------------------------------

def say(msg):
    print(msg, flush=True)


def banner(msg):
    say("")
    say("=" * 72)
    say(msg)
    say("=" * 72)


def preflight():
    """Fail early and legibly, rather than 40 minutes in."""
    banner("PREFLIGHT")
    say(f"python           : {sys.version.split()[0]}")

    if not INPUT_ROOT.exists():
        sys.exit(
            f"FATAL: {INPUT_ROOT} does not exist.\n"
            "  The FASTA dataset is not attached, or it is attached under a "
            "different name.\n"
            "  In the notebook, open the right-hand panel -> Input -> and check "
            "the folder name under /kaggle/input/, then fix INPUT_ROOT."
        )
    say(f"input dataset    : {INPUT_ROOT} (present)")

    # GPU.  nvidia-smi is the honest check; jax is not installed yet.
    smi = shutil.which("nvidia-smi")
    if smi is None:
        sys.exit(
            "FATAL: no nvidia-smi, so no GPU is attached.\n"
            "  Notebook settings -> Accelerator -> GPU T4 x2, then run again.\n"
            "  On CPU these 320 folds will not finish."
        )
    gpu = subprocess.run(
        [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    say(f"gpu              : {gpu.stdout.strip() or 'nvidia-smi gave nothing'}")

    # Internet.  Everything downstream needs it.
    probe = subprocess.run(
        ["python", "-c",
         "import socket,sys;"
         "s=socket.create_connection(('pypi.org',443),timeout=8);s.close()"],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        sys.exit(
            "FATAL: no internet from this session.\n"
            "  Notebook settings -> Internet -> on (Kaggle requires a verified "
            "phone number for this).\n"
            "  ColabFold needs the network for pip, for the parameters, and for "
            "every single MSA."
        )
    say("internet         : reachable")


def install_colabfold():
    """Install the pinned ColabFold, and skip the work if it is already here."""
    banner("INSTALL")

    try:
        from importlib.metadata import version
        have = version("colabfold")
    except Exception:
        have = None

    want = COLABFOLD_REF.lstrip("v")
    if have == want:
        say(f"colabfold {have} already installed; skipping pip.")
    else:
        if have:
            say(f"colabfold {have} installed but {want} wanted; reinstalling.")
        say(f"pip install  {COLABFOLD_SPEC}")
        say(f"pip install  {JAX_SPEC}")
        say("(a few minutes)")
        cmd = [
            sys.executable, "-m", "pip", "install", "-q", "--no-warn-conflicts",
            COLABFOLD_SPEC, JAX_SPEC,
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            sys.exit(
                f"FATAL: pip failed (exit {res.returncode}).\n"
                "  Scroll up for the resolver's complaint.  The usual cause is a "
                "jax that Kaggle preinstalled outside ColabFold's supported range "
                "(>=0.6.2,<0.12)."
            )

    from importlib.metadata import version
    say(f"colabfold        : {version('colabfold')}")
    import jax
    say(f"jax              : {jax.__version__}")
    devices = jax.devices()
    say(f"jax devices      : {devices}")
    if not any(d.platform == "gpu" for d in devices):
        sys.exit(
            "FATAL: jax sees no GPU, so the folds would run on CPU.\n"
            "  The CUDA plugin did not install or does not match the driver. "
            "Restart the session and run again."
        )


def download_params():
    """Fetch the AlphaFold2 parameters into ColabFold's cache."""
    banner("PARAMETERS")
    from colabfold.download import default_data_dir
    marker = Path(default_data_dir) / "params" / "download_complete_colab_2022-12-06.txt"
    say(f"cache            : {default_data_dir}")
    if marker.exists():
        say("parameters already present in this session's cache.")
        return
    say("downloading AlphaFold2 parameters: 3.82 GiB, a few minutes.")
    say("(A fresh Kaggle session starts with an empty cache, so this happens")
    say(" once per session.  It is not re-downloaded between jobs.)")
    res = subprocess.run([sys.executable, "-m", "colabfold.download"])
    if res.returncode != 0:
        sys.exit(f"FATAL: parameter download failed (exit {res.returncode}).")


def stage_fastas():
    """Copy every FASTA into one flat directory for get_queries().

    /kaggle/input is read-only and may be nested, while get_queries() wants a
    single directory containing nothing but inputs.  Copying is also the point at
    which the blinding guard sees every filename.
    """
    banner("STAGE INPUTS")

    found = [
        p for p in sorted(INPUT_ROOT.rglob("*"))
        if p.is_file() and p.suffix.lower() in FASTA_SUFFIXES
    ]
    if not found:
        sys.exit(
            f"FATAL: no {'/'.join(FASTA_SUFFIXES)} files anywhere under {INPUT_ROOT}.\n"
            "  Check what the dataset actually unpacked to:\n"
            "      import pathlib; print(list(pathlib.Path('/kaggle/input').rglob('*'))[:40])"
        )

    STAGED_FASTA_DIR.mkdir(parents=True, exist_ok=True)
    seen = {}
    staged = 0
    for src in found:
        # The guard runs on every input name, before anything is read.
        content = read_bytes(src)

        stem = src.stem
        if stem in seen:
            sys.exit(
                f"FATAL: two input files share the name {stem}:\n"
                f"  {seen[stem]}\n  {src}\n"
                "  ColabFold names results after the file stem, so these would "
                "collide.  Remove the duplicate from the dataset."
            )
        seen[stem] = src

        dst = STAGED_FASTA_DIR / f"{stem}.fasta"
        if not dst.exists() or dst.read_bytes() != content:
            dst.write_bytes(content)
            staged += 1

    say(f"found            : {len(found)} FASTA files under {INPUT_ROOT}")
    say(f"staged           : {staged} copied to {STAGED_FASTA_DIR} "
        f"({len(found) - staged} already identical)")

    if len(found) != N_JOBS_EXPECTED:
        say("")
        say(f"WARNING: expected {N_JOBS_EXPECTED} FASTAs, found {len(found)}.")
        say("  The 'Query N/M' log will read out of M = the number present, and a")
        say("  short input set means the arm cannot be completed from this dataset.")
        say("  Upload the missing files before relying on the numbering.")

    return set(seen)


def find_done_csv():
    """Locate the skip-list CSV, or return None if there isn't one."""
    if DONE_CSV.is_file():
        return DONE_CSV
    # Kaggle unpacks a zip to whatever folder structure it contained, so the CSV
    # may have landed a level down next to the FASTAs.
    loose = sorted(INPUT_ROOT.rglob(DONE_CSV_NAME))
    if loose:
        say(f"note             : {DONE_CSV} not found; using {loose[0]}")
        return loose[0]
    return None


def read_done_csv(path):
    """Read the job names out of the skip-list CSV.

    Refuses outright if the file carries a label or tier column.  The skip list
    says which jobs to leave alone; it has no reason to know which pairs are real
    interactions, and letting one carry that into the prediction step is exactly
    the unblinding this benchmark is built to prevent.
    """
    reader = csv.reader(io.StringIO(read_text(path)))
    try:
        header = next(reader)
    except StopIteration:
        sys.exit(f"FATAL: {path} is empty -- not even a header row.")

    # column name, lowercased and stripped -> its position
    normalised = {(f or "").strip().lower(): i for i, f in enumerate(header)}

    found_forbidden = [header[normalised[c]] for c in FORBIDDEN_COLUMNS
                       if c in normalised]
    if found_forbidden:
        sys.exit(
            f"FATAL: {path} has a {', '.join(repr(c) for c in found_forbidden)} "
            "column.\n"
            "  That is ground truth, and this script runs blind: the labels are "
            "joined once,\n"
            "  later, in scripts/09_analyse.py.  Rebuild the skip list with "
            f"nothing but a {JOB_COLUMN} column and upload it again.\n"
            "  Refusing to read it rather than ignoring the column, because a "
            "column that\n"
            "  should not exist means the file was built by the wrong code path."
        )

    if JOB_COLUMN not in normalised:
        sys.exit(
            f"FATAL: {path} has no {JOB_COLUMN!r} column.\n"
            f"  Columns found: {header}\n"
            f"  The skip list needs one column, {JOB_COLUMN}, holding the job "
            "names that already have scores."
        )

    idx = normalised[JOB_COLUMN]
    names, blank = [], 0
    for row in reader:
        value = row[idx].strip() if idx < len(row) else ""
        if value:
            names.append(value)
        else:
            blank += 1
    if blank:
        say(f"note             : {blank} row(s) had an empty {JOB_COLUMN}, ignored")
    return names


def seed_skip_list(staged):
    """Mark the jobs listed in the skip-list CSV as already done.

    ColabFold's run() skips a job when result_dir/<jobname>.done.txt exists, and
    it checks that BEFORE it prints the "Query N/M" line, so a skipped job prints
    "Skipping <jobname> (already done)" instead.  This function creates those
    markers from the CSV.

    It reads a CSV of scored jobs rather than copying the previous session's
    done-markers because the two are not the same set.  In the Drive run, four
    jobs have a .done.txt but no scores JSON: ColabFold touched the marker, but
    the usable output is not there.  Copying markers would skip those four
    permanently and silently, leaving the arm four jobs short with nothing in the
    log to say so.  The CSV lists only jobs that actually produced scores, so
    those four come back into the queue and get refolded.
    """
    banner("SKIP LIST")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    from_session = sorted(
        {p.name[: -len(".done.txt")] for p in RESULT_DIR.glob("*.done.txt")}
        | {p.name[: -len(".result.zip")] for p in RESULT_DIR.glob("*.result.zip")}
    )
    say(f"markers already in {RESULT_DIR}: {len(from_session)} (this session's own work)")

    path = find_done_csv()
    if path is None:
        say(f"skip list        : no {DONE_CSV_NAME} in the input dataset")
        say(f"  Expected at {DONE_CSV}.")
        say("  Treating every job as outstanding.  That is correct for the first")
        say("  session; for a later one it means the whole arm will be refolded,")
        say("  so stop now and upload the CSV if that is not what you want.")
        return sorted(set(from_session))

    names = read_done_csv(path)
    say(f"skip list        : {path}")
    say(f"rows             : {len(names)} job name(s)")

    unique = sorted(set(names))
    if len(unique) != len(names):
        say(f"note             : {len(names) - len(unique)} duplicate row(s) collapsed")

    unknown = [n for n in unique if n not in staged]
    known = [n for n in unique if n in staged]
    if unknown:
        say(f"WARNING          : {len(unknown)} job name(s) in the CSV have no FASTA "
            "in the input dataset")
        for n in unknown[:5]:
            say(f"                   {n}")
        if len(unknown) > 5:
            say(f"                   ... and {len(unknown) - 5} more")
        say("                   Not marked: a marker for a job ColabFold never "
            "sees does nothing.")

    marked, existing = 0, 0
    for n in known:
        dst = RESULT_DIR / f"{n}.done.txt"
        if dst.exists():
            existing += 1
        else:
            # A done-marker is an empty touch-file; its name is the whole signal.
            dst.touch()
            marked += 1

    say("")
    say(f"MARKED AS DONE   : {marked} job(s) newly marked from {DONE_CSV_NAME}")
    if existing:
        say(f"                   ({existing} already had a marker in this session)")

    done = sorted(
        {p.name[: -len(".done.txt")] for p in RESULT_DIR.glob("*.done.txt")}
        | {p.name[: -len(".result.zip")] for p in RESULT_DIR.glob("*.result.zip")}
    )
    say(f"will skip        : {len(done)} job(s) in total")
    return done


def report_plan(done):
    """Say what this session is about to do, before it does it."""
    banner("PLAN")

    lengths = {}
    for p in sorted(STAGED_FASTA_DIR.glob("*.fasta")):
        text = read_text(p)
        seq = "".join(
            line.strip() for line in text.splitlines() if not line.startswith(">")
        )
        # ColabFold measures a complex as its chains joined, so the ":" that
        # separates the two chains does not count.
        lengths[p.stem] = len(seq.replace(":", ""))

    todo = [j for j in sorted(lengths) if j not in set(done)]
    say(f"inputs           : {len(lengths)}")
    say(f"already done     : {len(done)}")
    say(f"to fold now      : {len(todo)}")

    if todo:
        by_len = sorted(todo, key=lambda j: lengths[j])
        say("")
        say("get_queries() sorts ascending by total complex length "
            "(sort_queries_by='length' is its default), so this session folds")
        say("the shortest outstanding jobs first:")
        for j in by_len[:5]:
            say(f"    {j}  {lengths[j]} residues")
        if len(by_len) > 5:
            say(f"    ... {len(by_len) - 5} more, up to "
                f"{by_len[-1]} at {lengths[by_len[-1]]} residues")
        say("")
        say("Because the order is length-ascending, a partial result set is")
        say("length-biased.  Do not unblind on one: scripts/09_analyse.py refuses")
        say("--mode final unless all 320 jobs have scores.")
    else:
        say("")
        say("Nothing outstanding: every input already has a done-marker.")


def fold():
    """The folds themselves."""
    banner("FOLD")

    from colabfold.batch import get_queries, run
    from colabfold.download import default_data_dir
    from colabfold.utils import setup_logging

    # ColabFold appends to this, so a resumed session extends the same log.
    setup_logging(RESULT_DIR / "log.txt")

    queries, is_complex = get_queries(str(STAGED_FASTA_DIR))
    say(f"queries          : {len(queries)}")
    say(f"is_complex       : {is_complex}")
    if not is_complex:
        sys.exit(
            "FATAL: ColabFold read these as single chains, not complexes.\n"
            "  Each FASTA must hold both chains on one sequence line separated "
            "by ':'.  Without that there is no interface, so no ipTM, no ipSAE "
            "and no pDockQ2 -- the entire point of the benchmark."
        )

    say("")
    say("Settings (matching the Colab batch notebook's run() call):")
    for k, v in [
        ("num_models", NUM_MODELS), ("num_recycles", NUM_RECYCLES),
        ("num_relax", NUM_RELAX), ("use_templates", USE_TEMPLATES),
        ("keep_existing_results", DO_NOT_OVERWRITE_RESULTS),
        ("msa_mode", MSA_MODE), ("pair_mode", PAIR_MODE),
        ("model_type", MODEL_TYPE), ("rank_by", RANK_BY),
        ("zip_results", ZIP_RESULTS),
    ]:
        say(f"    {k:<22} {v}")
    say("")

    run(
        queries=queries,
        result_dir=str(RESULT_DIR),
        use_templates=USE_TEMPLATES,
        num_relax=NUM_RELAX,
        relax_max_iterations=RELAX_MAX_ITERATIONS,
        msa_mode=MSA_MODE,
        model_type=MODEL_TYPE,
        num_models=NUM_MODELS,
        num_recycles=NUM_RECYCLES,
        model_order=MODEL_ORDER,
        is_complex=is_complex,
        data_dir=default_data_dir,
        keep_existing_results=DO_NOT_OVERWRITE_RESULTS,
        rank_by=RANK_BY,
        pair_mode=PAIR_MODE,
        stop_at_score=STOP_AT_SCORE,
        zip_results=ZIP_RESULTS,
        use_fast_kernels=USE_FAST_KERNELS,
        user_agent=USER_AGENT,
    )


def pack():
    """Write the next session's skip list and the carry-over zip.

    The skip list is built from jobs that have a rank_001 scores JSON, NOT from
    jobs that have a done-marker.  Those two sets can differ -- a job can end up
    with a marker and no scores -- and a skip list built from markers would carry
    that gap forward into the next session, which is the failure this CSV
    mechanism exists to avoid.  Any job marked but unscored is reported here and
    left out of the CSV, so the next session refolds it.

    The zip also holds what the harvester needs (the rank_001 scores JSON and
    PDB, the log and the config), and leaves out the plots, the MSAs and the
    lower-ranked models, which are large and unused.
    """
    banner("PACK")

    scores_re = re.compile(r"^(?P<job>.+?)_scores_rank_001_.*\.json$")
    scored = sorted(
        {m.group("job") for m in
         (scores_re.match(p.name) for p in RESULT_DIR.glob("*.json")) if m}
    )
    marked = sorted(p.name[: -len(".done.txt")] for p in RESULT_DIR.glob("*.done.txt"))

    with open(MANIFEST_PATH, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([JOB_COLUMN])
        for job in scored:
            w.writerow([job])
    say(f"skip list        : {MANIFEST_PATH} ({len(scored)} scored job(s))")

    gap = sorted(set(marked) - set(scored))
    if gap:
        say("")
        say(f"NOTE             : {len(gap)} job(s) have a done-marker but no "
            "rank_001 scores JSON:")
        for job in gap[:10]:
            say(f"                   {job}")
        if len(gap) > 10:
            say(f"                   ... and {len(gap) - 10} more")
        say("                   Left OUT of the skip list, so the next session "
            "refolds them.")

    keep = re.compile(
        r"(\.done\.txt$)|(_scores_rank_001_.*\.json$)|(_unrelaxed_rank_001_.*\.pdb$)"
    )
    wanted = [p for p in sorted(RESULT_DIR.rglob("*")) if p.is_file() and keep.search(p.name)]
    for extra in ("log.txt", "config.json"):
        p = RESULT_DIR / extra
        if p.exists():
            wanted.append(p)

    with zipfile.ZipFile(PACK_PATH, "w", zipfile.ZIP_DEFLATED) as z:
        for p in wanted:
            z.write(p, arcname=p.relative_to(RESULT_DIR).as_posix())
        z.write(MANIFEST_PATH, arcname=DONE_CSV_NAME)

    size_mb = PACK_PATH.stat().st_size / 1e6
    say(f"carry-over zip   : {PACK_PATH} ({len(wanted)} files, {size_mb:.1f} MB)")

    cfg = RESULT_DIR / "config.json"
    if cfg.exists():
        try:
            c = json.loads(read_text(cfg))
            say(f"colabfold version recorded in config.json : "
                f"{c.get('version')} (commit {c.get('commit')})")
        except Exception as e:
            say(f"could not parse config.json: {e}")

    remaining = N_JOBS_EXPECTED - len(scored)
    say("")
    if remaining > 0:
        say(f"{len(scored)}/{N_JOBS_EXPECTED} scored, {remaining} to go.")
        say("Before the session ends:")
        say("  1. Save Version (so /kaggle/working survives), or download")
        say(f"     {PACK_PATH.name} from the Output panel.")
        say(f"  2. Put the {DONE_CSV_NAME} from that zip into the "
            f"{INPUT_ROOT.name} dataset")
        say("     (Edit the dataset -> upload a new version). This script reads")
        say("     it next session and skips those jobs.")
    else:
        say(f"All {N_JOBS_EXPECTED} jobs have scores. The ColabFold arm is complete.")
        say("Download the results, then harvest with:")
        say("    python3 scripts/08_harvest_colabfold.py")


def main():
    banner("ColabFold arm on Kaggle -- blinded, resumable")
    say(f"pin              : {COLABFOLD_REF}")
    say(f"blinding guard   : refuses any path containing {LABEL_CARRYING}")

    preflight()
    install_colabfold()
    download_params()
    staged = stage_fastas()
    done = seed_skip_list(staged)
    report_plan(done)
    fold()
    pack()

    banner("DONE")


if __name__ == "__main__":
    main()
