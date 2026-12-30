#!/usr/bin/env python3
"""
09_analyse.py - the statistics for the AlphaFold PPI calibration benchmark.

==============================================================================
WHAT THIS SCRIPT IS FOR
==============================================================================
We folded 320 protein pairs: 160 that really interact (taken from PDB
complexes) and 160 that do not (built by re-pairing the same chains).  The
160 fakes are split into four tiers of 40, from tier 1 (easy: random chains
from unrelated organisms) to tier 4 (hard: chain swaps inside the real
complexes, matched on length and organism).

The question is NOT "what is AlphaFold's AUROC".  It is "how fast does the
AUROC fall as the negatives get harder".  A score that gets 0.95 on tier 1
and 0.55 on tier 4 is telling you that most of its apparent skill comes
from spotting proteins that were never plausible partners in the first
place - which is exactly the easy case a real screen never gives you.

So every number below is computed once per tier, separately, plus once on
all 160 negatives pooled.  The pooled number is the one people usually
quote.  The tier-by-tier numbers are the actual finding.

==============================================================================
WHAT AUROC IS, IN PLAIN ENGLISH
==============================================================================
Pick one real pair and one fake pair at random.  Look at the score each one
got.  AUROC (area under the ROC curve) is simply the probability that the
real pair got the higher score.

  1.0  = the score always ranks the real pair above the fake one
  0.5  = coin flip; the score knows nothing
  0.0  = the score is perfectly backwards (still informative - just flip it)

AUROC cares only about the ORDER of the scores, not their values, so it is
unaffected by an overall shift or stretch in the score.  It also does not
depend on how many of each class you have, which is why it is safe to
compare tier 1 (160 real vs 40 fake) against tier 4 (160 vs 40) even when
some folds are still missing and the counts drift apart.

What AUROC will NOT tell you: how usable the score is.  A score can have a
fine AUROC and still be useless in practice, because AUROC averages over
every possible threshold, including thresholds nobody would ever use.
That is what the next two sections are about.

==============================================================================
WHAT AVERAGE PRECISION IS, IN PLAIN ENGLISH
==============================================================================
Sort all the pairs by score, most confident first.  Walk down the list.
Every time you hit a real pair, write down what fraction of everything you
have seen so far is real - that fraction is the "precision at this depth".
Average Precision (AP) is the average of those fractions.

AP asks the question you actually care about when you are going to follow
up the top of a ranked list: if I take the best-scoring N, how much of what
I pick up is junk?  It weights the top of the ranking heavily, which AUROC
does not.

Unlike AUROC, AP DOES depend on how many real pairs are in the set.  A
score that knows nothing gets AP equal to the fraction of the set that is
real.  Here that fraction is 0.5 (or 160/200 = 0.8 for a single tier), so
"chance" for AP is not 0.5 across the board - it is whatever the positive
rate of that particular comparison is.  Read AP against that baseline, not
against zero.

==============================================================================
WHY THE PREVALENCE CORRECTION MATTERS - THE WHOLE POINT
==============================================================================
This benchmark is 50% real pairs.  That is a deliberate design choice (it
makes the tiers comparable and keeps the error bars small), but it is
nothing like a real experiment.  In a genuine interactome screen, you test
every protein against every other protein, and the fraction of those pairs
that really interact is well under 1% - often nearer 0.1%.

Sensitivity and specificity do not change with prevalence; they are
properties of the score.  PRECISION - the fraction of your hits that are
real - collapses with prevalence, because the false positives are drawn
from a pool that has got enormously bigger while the true positives have
not.  Bayes' rule:

    precision = sens*prev / ( sens*prev + (1-spec)*(1-prev) )

Worked example.  Say a score reaches 60% sensitivity at 95% specificity.
On this benchmark (prev = 0.5) that is a precision of about 0.92 - looks
excellent.  Run the identical score on a screen with prev = 0.001 and the
precision is about 0.012: 99 out of every 100 things you flag are wrong.
Same score, same thresholds, same AUROC.  The only thing that changed is
the question.

That is why this script fixes the threshold at 95% specificity on the
pooled negatives, reads off the sensitivity there, and then reports
precision at prevalence 0.5, 0.01, 0.001 and 0.0001.  The 0.5 column is
what a paper would print.  The 0.0001 column is what a screen would get.

==============================================================================
HOW THE CONFIDENCE INTERVALS ARE MADE
==============================================================================
Percentile bootstrap, 2000 resamples, fixed seed.  The unit of resampling
is the PAIR: we draw pairs with replacement and recompute the statistic.
We resample the real pairs and the fake pairs separately, keeping the
number of each fixed - the 160-vs-40 design is fixed by construction, not
something we sampled, so the uncertainty we want is uncertainty about
WHICH pairs we happened to pick, not about the ratio between the groups.
(The practical benefit: no resample can come out with zero positives.)

The reported interval is the 2.5th to 97.5th percentile of the 2000
resampled values.  Each (metric, comparison) cell gets its own generator
seeded identically, so a cell's interval does not depend on which other
metrics happened to be present in the file - important here, because the
file grows while folding runs.

==============================================================================
ONE ROW IS NOT ONE PAIR: THE KEY IS (source, job_name, model_index)
==============================================================================
AlphaFold Server returns FIVE diffusion samples per job and script 07 keeps
all five, one row each, with model_index 0-4.  ColabFold was run with
num_models=1 and script 08 writes one row per job, at model_index 1.  So a
scores file can hold five rows for one pair, and job_name alone does not
identify a pair.

Every statistic in this script treats one row as one pair, so a selection
has to happen first, and it happens in ONE place: select_sample().  The rule
is printed in full under "SAMPLE SELECTION" on every run, never left implicit
in a filter.  The rule is per ARM, not global:

  * An arm with exactly one row per job is passed through UNTOUCHED.  It is
    not filtered on model_index at all.  This is deliberate: the ColabFold
    arm's model_index is 1, so a global `model_index == 0` filter would
    silently delete the entire arm and report an empty analysis rather than
    an error.  The code is built so that cannot happen.

  * An arm with several rows per job is reduced to one row per job by
    model_index == --sample (default 0).  If that index is missing for any
    job in that arm, the run REFUSES rather than analysing a short set.

Why sample 0 is the default for the AlphaFold Server arm: it is the sample
with the highest ranking_score in 60 of 60 jobs measured, i.e. the server's
own best model, which is the number a user of AlphaFold Server actually sees.
Averaging the five would report a figure no user ever sees and would smooth
away the between-sample instability, which is itself a finding; taking the
max would reward each pair for whichever sample happened to look best, which
is the optimism this benchmark exists to measure.  See docs/DESIGN.md,
"Row grain".

Because that choice could flatter or flatten the result, the run also
recomputes the whole degradation curve on EVERY sample index and prints the
five curves side by side ("SAMPLE SENSITIVITY").  If the tier 1 -> tier 4
drop survives the choice of sample, say so; if it does not, the drop is not
safe at this sample count and the write-up has to say that instead.

==============================================================================
THE TWO MODES - READ THIS BEFORE RUNNING
==============================================================================
--mode is required and has no default, on purpose.

  shuffled : the (label, tier) assignment is permuted across job names
             before anything is computed.  Every result should come back at
             chance.  This is how you test the plumbing without learning
             anything about the real answer.  Use this while folding runs.

  final    : the real labels.  This is the unblinding.  It appends the date
             to NOTES.md so there is a record of when it happened.

Two safeguards, both enforced in code and neither a warning:

  1. The modes write to DIFFERENT files, and neither can overwrite the
     other's:
        --mode shuffled -> results_metrics_shuffled.csv
                           results_prevalence_shuffled.csv
        --mode final    -> results_metrics.csv
                           results_prevalence.csv
     An --out-metrics / --out-prevalence override that points at the other
     mode's file is refused before anything runs.

  2. --mode final REFUSES TO RUN unless all 320 jobs have scores.  ColabFold
     folds jobs in ascending order of length, so a partial set is the
     shortest pairs and nothing else; unblinding on it gives a length-biased
     answer that cannot be un-seen.  The check is made from job names and
     iptm alone, before any label is read and before NOTES.md is touched.
     --allow-partial overrides it deliberately, loudly, and the override is
     written to NOTES.md.  --mode shuffled has no such requirement.

Run `--self-test` to check the statistics against synthetic data where the
right answer is known.  It needs no real data and no --mode.

Libraries: scikit-learn, pandas, numpy, scipy.  No figures - that is 10.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

SCORES_CSV = ROOT / "data" / "final" / "scores_blind_colabfold.csv"
JOB_MAP_CSV = ROOT / "data" / "final" / "job_map.csv"
NOTES_MD = ROOT / "NOTES.md"

# Each mode has its own pair of output files.  They never share a name, so a
# run in one mode cannot overwrite the other's results.
OUTPUTS = {
    "final": (ROOT / "data" / "final" / "results_metrics.csv",
              ROOT / "data" / "final" / "results_prevalence.csv"),
    "shuffled": (ROOT / "data" / "final" / "results_metrics_shuffled.csv",
                 ROOT / "data" / "final" / "results_prevalence_shuffled.csv"),
}

SEED = 20251228
N_BOOT = 2000
CI_LO, CI_HI = 2.5, 97.5

# The design, for the "how much is still missing" report.
N_JOBS_EXPECTED = 320
N_POS_EXPECTED = 160
N_NEG_PER_TIER_EXPECTED = 40
TIERS = [1, 2, 3, 4]

# Metrics to evaluate.  direction = +1 means higher is more confident,
# -1 means lower is more confident (so we negate before ranking).
METRICS = [
    ("iptm", +1),
    ("ptm", +1),
    ("ipsae", +1),
    ("pdockq2", +1),
    ("min_inter_pae", -1),
    ("mean_inter_pae", -1),
]

# Which column distinguishes several rows of the same pair, and which value
# of it is the headline.  See the docstring, "ONE ROW IS NOT ONE PAIR".
SAMPLE_COLUMN = "model_index"
DEFAULT_SAMPLE = 0

# The two MSA-depth columns, for the tier-4 confound check.  They are NOT the
# same measurement: see docs/DESIGN.md, "MSA depth".
DEPTH_COLUMNS = [
    ("msa_depth", "total alignment depth (AF3: unpaired; ColabFold: merged)"),
    ("msa_depth_paired", "paired alignment depth - the one ipTM should care "
                         "about"),
]

SPEC_TARGET = 0.95
PREVALENCES = [0.5, 0.01, 0.001, 0.0001]

METRICS_COLUMNS = ["mode", "metric", "comparison", "n_pos", "n_neg",
                   "auroc", "auroc_lo", "auroc_hi", "ap", "ap_lo", "ap_hi"]

PREVALENCE_COLUMNS = ["mode", "metric", "direction", "n_pos", "n_neg_pooled",
                      "threshold", "threshold_original_scale",
                      "spec_target", "spec_achieved", "sens",
                      "spec_tier1", "spec_tier2", "spec_tier3", "spec_tier4",
                      "prevalence", "precision", "pairs_per_true_hit"]


# ---------------------------------------------------------------------------
# small printing helpers
# ---------------------------------------------------------------------------

def rule(char="=", width=78):
    print(char * width)


def head(title):
    print()
    rule()
    print(title)
    rule()


def f(x, nd=3, width=6):
    """Format a float that might be NaN."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a".rjust(width)
    return f"{x:>{width}.{nd}f}"


def pct(n, d):
    return "  n/a" if not d else f"{100.0 * n / d:5.1f}"


# ---------------------------------------------------------------------------
# the statistics
# ---------------------------------------------------------------------------

def auroc(y, s):
    """
    AUROC via the rank (Mann-Whitney U) identity.  Identical to
    sklearn.roc_auc_score including its handling of ties, but fast enough to
    sit inside a 2000-iteration bootstrap.  The self-test asserts the two
    agree, ties included.
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def avg_precision(y, s):
    y = np.asarray(y)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return float(average_precision_score(y, np.asarray(s, dtype=float)))


def bootstrap_ci(y, s, n_boot=N_BOOT, seed=SEED):
    """
    Percentile bootstrap over PAIRS, stratified by class (see the header).
    Returns (auroc_lo, auroc_hi, ap_lo, ap_hi).
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return (np.nan, np.nan, np.nan, np.nan)

    rng = np.random.default_rng(seed)
    a = np.empty(n_boot)
    p = np.empty(n_boot)
    for b in range(n_boot):
        take = np.concatenate([
            pos_idx[rng.integers(0, len(pos_idx), len(pos_idx))],
            neg_idx[rng.integers(0, len(neg_idx), len(neg_idx))],
        ])
        yb, sb = y[take], s[take]
        a[b] = auroc(yb, sb)
        p[b] = avg_precision(yb, sb)

    return (float(np.percentile(a, CI_LO)), float(np.percentile(a, CI_HI)),
            float(np.percentile(p, CI_LO)), float(np.percentile(p, CI_HI)))


def evaluate(y, s, n_boot=N_BOOT, seed=SEED):
    """Point estimates plus bootstrap interval for one comparison."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    out = {
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "auroc": auroc(y, s),
        "ap": avg_precision(y, s),
    }
    lo_a, hi_a, lo_p, hi_p = bootstrap_ci(y, s, n_boot=n_boot, seed=seed)
    out.update(auroc_lo=lo_a, auroc_hi=hi_a, ap_lo=lo_p, ap_hi=hi_p)
    return out


def threshold_at_specificity(neg_scores, target=SPEC_TARGET):
    """
    Smallest threshold t such that the false-positive rate, P(negative >= t),
    is at most 1 - target.  Scores are already oriented so higher = more
    confident.  Walking up from the bottom and stopping at the first t that
    satisfies the constraint gives the highest sensitivity compatible with
    the specificity floor.  Ties are handled correctly because we only ever
    evaluate thresholds at observed values.
    """
    neg = np.asarray(neg_scores, dtype=float)
    neg = neg[~np.isnan(neg)]
    if neg.size == 0:
        return np.nan, np.nan
    max_fpr = 1.0 - target
    # Candidates: every distinct negative value, plus one above the maximum
    # (which forces FPR to exactly zero if ties make that necessary).
    candidates = np.append(np.unique(neg), np.nextafter(neg.max(), np.inf))
    for t in candidates:
        fpr = float((neg >= t).mean())
        if fpr <= max_fpr:
            return float(t), 1.0 - fpr
    # Unreachable: the last candidate always has fpr == 0.
    return float(candidates[-1]), 1.0


def precision_at_prevalence(sens, spec, prev):
    """Bayes' rule.  See the header."""
    if np.isnan(sens) or np.isnan(spec):
        return np.nan
    tp = sens * prev
    fp = (1.0 - spec) * (1.0 - prev)
    return np.nan if (tp + fp) == 0 else float(tp / (tp + fp))


# ---------------------------------------------------------------------------
# data loading and the join
# ---------------------------------------------------------------------------

def load_and_join(scores_path, map_path, mode, source=None):
    if not Path(scores_path).exists():
        sys.exit(f"ERROR: no scores file at {scores_path}\n"
                 "        Folding has not produced anything yet, or you want "
                 "--scores to point somewhere else.")
    if not Path(map_path).exists():
        sys.exit(f"ERROR: no job map at {map_path}")

    scores = pd.read_csv(scores_path)
    jmap = pd.read_csv(map_path)

    for col in ("job_name",):
        if col not in scores.columns:
            sys.exit(f"ERROR: {scores_path} has no '{col}' column.")
        if col not in jmap.columns:
            sys.exit(f"ERROR: {map_path} has no '{col}' column.")
    for col in ("label", "tier"):
        if col not in jmap.columns:
            sys.exit(f"ERROR: {map_path} has no '{col}' column.")

    head("INPUTS")
    print(f"scores   : {scores_path}")
    print(f"job map  : {map_path}")
    print(f"mode     : {mode}")

    # If the file ever holds more than one folding arm, make the user choose.
    if "source" in scores.columns:
        arms = sorted(scores["source"].dropna().unique().tolist())
        print(f"source(s): {', '.join(map(str, arms)) if arms else '(none)'}")
        if source is not None:
            scores = scores[scores["source"] == source]
            print(f"           filtered to source == {source!r} "
                  f"-> {len(scores)} rows")
        elif len(arms) > 1:
            sys.exit("ERROR: this scores file mixes folding arms "
                     f"({arms}).  Pass --source to pick one.  Mixing arms in "
                     "one AUROC is not meaningful - see docs/DESIGN.md.")

    # The key is (source, job_name, model_index), NOT job_name: one pair can
    # legitimately appear five times, once per diffusion sample.  What must
    # never repeat is the full key - that would be the same sample of the same
    # pair twice, and it would double-count.
    key = [c for c in ("source", "job_name", SAMPLE_COLUMN)
           if c in scores.columns]
    dup_mask = scores.duplicated(subset=key, keep=False)
    if dup_mask.any():
        shown = (scores.loc[dup_mask, key].drop_duplicates()
                 .head(5).to_dict("records"))
        sys.exit(f"ERROR: the key {tuple(key)} is not unique in the scores "
                 f"file: {int(dup_mask.sum())} row(s) collide, e.g. {shown}. "
                 "Refusing to analyse: the same sample of the same pair would "
                 "be counted twice.")
    if jmap["job_name"].duplicated().any():
        sys.exit("ERROR: duplicated job_name in the job map.")
    if SAMPLE_COLUMN not in scores.columns:
        print(f"\nWARNING: no {SAMPLE_COLUMN!r} column.  Treating every row "
              "as its own pair;")
        print("         if this file has several samples per job they will "
              "all be counted.")

    # --- the shuffle --------------------------------------------------------
    # Permute (label, tier) TOGETHER, as a block, across all job names in the
    # map.  Permuting label alone would produce impossible rows (a tier-3 job
    # labelled positive); permuting the block keeps the 160/40/40/40/40 design
    # intact and only randomises which job sits in which group.  We permute the
    # whole map, not just the scored subset, so that not even the composition
    # of the already-folded subset leaks out.
    if mode == "shuffled":
        rng = np.random.default_rng(SEED)
        block = jmap[["label", "tier"]].to_numpy()
        jmap = jmap.copy()
        jmap[["label", "tier"]] = block[rng.permutation(len(block))]

    merged = jmap.merge(scores, on="job_name", how="inner")

    head("COVERAGE")
    # Counted in PAIRS, not rows: an AF3 job contributes five rows.
    n_map = len(jmap)
    n_scored = int(merged["job_name"].nunique())
    n_missing = n_map - n_scored
    print(f"jobs in the map            : {n_map}  (design: {N_JOBS_EXPECTED})")
    print(f"jobs with scores           : {n_scored}  ({pct(n_scored, n_map)}%)")
    print(f"jobs still missing scores  : {n_missing}  ({pct(n_missing, n_map)}%)")
    print(f"rows joined                : {len(merged)}"
          + ("" if len(merged) == n_scored else
             f"  ({len(merged) / n_scored:.1f} per job - several samples per "
             "pair; see SAMPLE SELECTION below)"))

    extra = set(scores["job_name"]) - set(jmap["job_name"])
    if extra:
        print(f"WARNING: {len(extra)} scored job(s) are not in the map and "
              f"were dropped, e.g. {sorted(extra)[:5]}")

    print()
    if mode == "shuffled":
        print("Group counts below use the SHUFFLED assignment.  They say "
              "nothing")
        print("about which real pairs have finished folding.")
    print(f"{'group':<12} {'scored':>7} {'design':>7} {'done':>7}")
    print("-" * 36)
    groups = [("positives", 1, 0, N_POS_EXPECTED)]
    groups += [(f"tier {t}", 0, t, N_NEG_PER_TIER_EXPECTED) for t in TIERS]
    for name, lab, tier, expected in groups:
        # distinct jobs, not rows
        got = int(merged.loc[(merged["label"] == lab)
                             & (merged["tier"] == tier),
                             "job_name"].nunique())
        print(f"{name:<12} {got:>7} {expected:>7} {pct(got, expected):>6}%")

    if n_scored == 0:
        sys.exit("\nERROR: no job in the map has a score yet.  Nothing to do.")

    return merged


def sample_indices(df, source=None):
    """The distinct model_index values present, for one arm or for all."""
    sub = df if source is None else df[df["source"] == source]
    if SAMPLE_COLUMN not in sub.columns:
        return []
    return sorted(pd.to_numeric(sub[SAMPLE_COLUMN], errors="coerce")
                  .dropna().astype(int).unique().tolist())


def select_sample(df, sample=DEFAULT_SAMPLE, verbose=True):
    """
    Reduce the frame to ONE ROW PER PAIR, per arm, and say exactly how.

    The rule is deliberately per-arm.  An arm that already has one row per
    job is passed through untouched -- it is never filtered on model_index,
    because the ColabFold arm's index is 1 and a global `== 0` filter would
    delete the whole arm and then report an empty analysis instead of an
    error.  Only an arm that really has several rows per job is reduced, and
    then only to the requested index, refusing if that index is absent.

    See the module docstring, "ONE ROW IS NOT ONE PAIR".
    """
    if verbose:
        head("SAMPLE SELECTION")
        print("One row must mean one pair.  The key in the scores file is")
        print(f"(source, job_name, {SAMPLE_COLUMN}), so an arm with several "
              "samples per job")
        print(f"is reduced here to {SAMPLE_COLUMN} == {sample}, and an arm "
              "that already has one")
        print("row per job is passed through UNFILTERED.  Both cases are "
              "reported below.")
        print()

    if SAMPLE_COLUMN not in df.columns:
        if verbose:
            print(f"no {SAMPLE_COLUMN!r} column: nothing to select, every row "
                  "kept as its own pair.")
        return df.copy()

    arms = (sorted(df["source"].dropna().unique().tolist())
            if "source" in df.columns else [None])
    if verbose:
        print(f"{'arm':<14} {'rows in':>8} {'jobs':>6} "
              f"{SAMPLE_COLUMN + ' values':<22} {'rule':<26} {'rows out':>8}")
        print("-" * 92)

    kept, problems = [], []
    for arm in arms:
        mask = (pd.Series(True, index=df.index) if arm is None
                else df["source"] == arm)
        sub = df[mask]
        n_jobs = int(sub["job_name"].nunique())
        present = sample_indices(sub)
        multi = len(sub) > n_jobs

        if not multi:
            rule = "one row per job: kept"
            chosen = sub
        elif sample in present:
            chosen = sub[pd.to_numeric(sub[SAMPLE_COLUMN],
                                       errors="coerce") == sample]
            rule = f"{SAMPLE_COLUMN} == {sample}"
            short = n_jobs - int(chosen["job_name"].nunique())
            if short:
                problems.append(
                    f"arm {arm!r}: {short} job(s) have no "
                    f"{SAMPLE_COLUMN} == {sample} row, so selecting it would "
                    f"analyse {short} pair(s) fewer than are scored")
        else:
            chosen = sub.iloc[0:0]
            rule = "REQUESTED INDEX ABSENT"
            problems.append(
                f"arm {arm!r} has {len(sub)} rows over {n_jobs} job(s) but no "
                f"{SAMPLE_COLUMN} == {sample}; it has {present}. "
                f"Pass --sample with one of those.")

        if verbose:
            print(f"{str(arm):<14} {len(sub):>8} {n_jobs:>6} "
                  f"{str(present):<22} {rule:<26} {len(chosen):>8}")
        kept.append(chosen)

    out = pd.concat(kept, ignore_index=True) if kept else df.iloc[0:0]

    if problems:
        sys.exit("\nERROR: sample selection cannot produce one clean row per "
                 "pair.\n  - " + "\n  - ".join(problems)
                 + "\n\nNothing was computed and no file was written.")
    if out.empty:
        sys.exit("\nERROR: sample selection left no rows at all.  Nothing to "
                 "do.")

    dup = out.duplicated(subset=[c for c in ("source", "job_name")
                                 if c in out.columns], keep=False)
    if dup.any():
        sys.exit(f"ERROR: after selection {int(dup.sum())} row(s) still share "
                 "(source, job_name).  Refusing: a pair would be counted "
                 "twice.")

    if verbose:
        print()
        print(f"selected {len(out)} row(s) = "
              f"{int(out['job_name'].nunique())} pair(s).  Every statistic "
              "below uses exactly these.")
    return out


def build_score_columns(df, verbose=True):
    """
    Add one oriented score column per metric, so that higher always means
    "more confident this is a real interaction".  Report what is usable.
    """
    if not verbose:
        usable = []
        for name, direction in METRICS:
            if name not in df.columns:
                continue
            vals = pd.to_numeric(df[name], errors="coerce")
            df[f"_score_{name}"] = vals * direction
            if int(vals.notna().sum()) > 0:
                usable.append((name, direction))
        return usable

    head("METRIC AVAILABILITY")
    print(f"{'metric':<16} {'direction':<22} {'present':>8} {'missing':>8}")
    print("-" * 58)

    usable = []
    for name, direction in METRICS:
        if name not in df.columns:
            print(f"{name:<16} {'(column absent)':<22} {0:>8} {len(df):>8}")
            continue
        vals = pd.to_numeric(df[name], errors="coerce")
        n_present = int(vals.notna().sum())
        arrow = "higher = more confident" if direction > 0 \
            else "lower = more confident "
        print(f"{name:<16} {arrow:<22} {n_present:>8} "
              f"{len(df) - n_present:>8}")
        df[f"_score_{name}"] = vals * direction
        if n_present > 0:
            usable.append((name, direction))

    skipped = [m for m, _ in METRICS if m not in [u for u, _ in usable]]
    if skipped:
        print()
        print("Skipped (nothing to rank): " + ", ".join(skipped))
        print("  For the ColabFold arm, empty ranking_score is expected; for "
              "the AF3 arm,")
        print("  ipsae and pdockq2 are expected to be empty.  See "
              "docs/DESIGN.md.")
    if not usable:
        sys.exit("\nERROR: not one metric has a usable value.  Nothing to do.")
    return usable


# ---------------------------------------------------------------------------
# the main analysis
# ---------------------------------------------------------------------------

def comparison_frames(df):
    """Yield (name, subframe) for each tier and for the pooled negatives."""
    pos = df[df["label"] == 1]
    for t in TIERS:
        neg = df[(df["label"] == 0) & (df["tier"] == t)]
        yield f"tier{t}", pd.concat([pos, neg], ignore_index=True)
    neg_all = df[df["label"] == 0]
    yield "pooled", pd.concat([pos, neg_all], ignore_index=True)


def run_metrics(df, usable, mode):
    head("AUROC AND AVERAGE PRECISION")
    print(f"Bootstrap: {N_BOOT} resamples, seed {SEED}, resampling pairs "
          "(stratified by class).")
    print("AP chance level = the positive rate of that comparison, shown in "
          "the last column.")

    rows = []
    for name, _direction in usable:
        col = f"_score_{name}"
        print()
        print(f"--- {name} " + "-" * (74 - len(name)))
        print(f"{'comparison':<12} {'n_pos':>6} {'n_neg':>6} "
              f"{'AUROC':>7} {'95% CI':>17} "
              f"{'AP':>7} {'95% CI':>17} {'AP chance':>10}")
        for comp, sub in comparison_frames(df):
            ok = sub[sub[col].notna()]
            n_dropped = len(sub) - len(ok)
            y = (ok["label"] == 1).to_numpy().astype(int)
            s = ok[col].to_numpy(dtype=float)

            if (y == 1).sum() == 0 or (y == 0).sum() == 0:
                res = {"n_pos": int((y == 1).sum()),
                       "n_neg": int((y == 0).sum()),
                       "auroc": np.nan, "auroc_lo": np.nan, "auroc_hi": np.nan,
                       "ap": np.nan, "ap_lo": np.nan, "ap_hi": np.nan}
            else:
                res = evaluate(y, s)

            baseline = (np.nan if len(y) == 0
                        else float((y == 1).sum()) / len(y))
            note = f"   ({n_dropped} row(s) dropped: no value)" if n_dropped \
                else ""
            print(f"{comp:<12} {res['n_pos']:>6} {res['n_neg']:>6} "
                  f"{f(res['auroc'])} "
                  f"[{f(res['auroc_lo'])}, {f(res['auroc_hi'])}] "
                  f"{f(res['ap'])} "
                  f"[{f(res['ap_lo'])}, {f(res['ap_hi'])}] "
                  f"{f(baseline, 3, 10)}{note}")

            rows.append({"mode": mode, "metric": name, "comparison": comp,
                         **{k: res[k] for k in
                            ("n_pos", "n_neg", "auroc", "auroc_lo",
                             "auroc_hi", "ap", "ap_lo", "ap_hi")}})

    out = pd.DataFrame(rows, columns=METRICS_COLUMNS)
    return out


def degradation_table(res, mode):
    """The headline: AUROC tier 1 -> tier 4, side by side."""
    head("THE HEADLINE: DEGRADATION FROM TIER 1 TO TIER 4")
    print("Tier 1 = easy (unrelated chains).  Tier 4 = hard (swaps within "
          "real complexes).")
    print("The drop is the result.  A score whose tier-4 CI includes 0.5 "
          "cannot tell a")
    print("real interface from a plausible-looking fake one.")
    print()
    print(f"{'metric':<16} {'tier1':>7} {'tier2':>7} {'tier3':>7} "
          f"{'tier4':>7} {'pooled':>7} {'t1-t4':>7}  tier-4 95% CI")
    print("-" * 85)
    for metric in res["metric"].unique():
        sub = res[res["metric"] == metric].set_index("comparison")
        cells = []
        for comp in ["tier1", "tier2", "tier3", "tier4", "pooled"]:
            cells.append(sub.loc[comp, "auroc"] if comp in sub.index
                         else np.nan)
        drop = cells[0] - cells[3]
        if "tier4" in sub.index:
            ci = (f"[{f(sub.loc['tier4', 'auroc_lo'])}, "
                  f"{f(sub.loc['tier4', 'auroc_hi'])}]")
            straddles = (not np.isnan(sub.loc["tier4", "auroc_lo"])
                         and sub.loc["tier4", "auroc_lo"] <= 0.5
                         <= sub.loc["tier4", "auroc_hi"])
            ci += "  <- includes 0.5" if straddles else ""
        else:
            ci = ""
        print(f"{metric:<16} " + " ".join(f(c) + " " for c in cells).rstrip()
              + f" {f(drop)}  {ci}")

    if mode == "shuffled":
        print()
        print("REMINDER: labels are scrambled.  Every cell above should be "
              "near 0.5 and")
        print("every 't1-t4' drop should be near zero.  If it is not, the "
              "code is wrong.")


def sample_sensitivity(df_all, usable, mode, chosen_sample=DEFAULT_SAMPLE):
    """
    Recompute the degradation curve on EVERY diffusion sample, not just the
    one the headline uses, and print the curves side by side.

    The headline rests on a choice (sample 0).  This is the check that the
    choice is not doing the work.  Point estimates only, no bootstrap: 2000
    resamples x 5 samples x 6 metrics x 5 comparisons is not worth the time,
    and the question here is whether the CURVE moves, not how wide each cell
    is.  Read the widths off the main table.
    """
    head("SAMPLE SENSITIVITY: DOES THE CURVE SURVIVE THE CHOICE OF SAMPLE?")

    multi = []
    if SAMPLE_COLUMN in df_all.columns and "source" in df_all.columns:
        for arm in sorted(df_all["source"].dropna().unique().tolist()):
            sub = df_all[df_all["source"] == arm]
            if len(sub) > sub["job_name"].nunique():
                multi.append((arm, sample_indices(sub)))

    if not multi:
        print("Every arm in this file has one row per job, so there is no "
              "sample to vary.")
        print("Nothing to check.  (The AlphaFold Server arm would give five "
              "per job.)")
        return pd.DataFrame(columns=["mode", "metric", "sample", "comparison",
                                     "auroc"])

    for arm, present in multi:
        print(f"arm {arm!r}: {len(present)} samples per job, indices "
              f"{present}.  The headline uses {chosen_sample}.")
    print("AUROC point estimates, no confidence intervals -- see the main "
          "table for those.")

    comparisons = ["tier1", "tier2", "tier3", "tier4", "pooled"]
    all_idx = sorted({i for _, present in multi for i in present})
    rows = []

    for name, _direction in usable:
        col = f"_score_{name}"
        print()
        print(f"--- {name} " + "-" * (74 - len(name)))
        print(f"{'sample':<10} {'tier1':>7} {'tier2':>7} {'tier3':>7} "
              f"{'tier4':>7} {'pooled':>7} {'t1-t4':>7}   n_pos  n_neg")
        print("-" * 78)
        curves = {}
        for s in all_idx:
            sub_df = select_sample(df_all, s, verbose=False)
            cells, npos, nneg = {}, 0, 0
            for comp, frame in comparison_frames(sub_df):
                ok = frame[frame[col].notna()]
                y = (ok["label"] == 1).to_numpy().astype(int)
                sc = ok[col].to_numpy(dtype=float)
                cells[comp] = (np.nan if (y == 1).sum() == 0
                               or (y == 0).sum() == 0 else auroc(y, sc))
                if comp == "tier4":
                    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
                rows.append({"mode": mode, "metric": name, "sample": s,
                             "comparison": comp, "auroc": cells[comp]})
            drop = cells["tier1"] - cells["tier4"]
            curves[s] = drop
            marker = "  <- headline" if s == chosen_sample else ""
            print(f"{s:<10} " + " ".join(f(cells[c]) + " "
                                         for c in comparisons).rstrip()
                  + f" {f(drop)}   {npos:>5}  {nneg:>5}{marker}")

        drops = [d for d in curves.values() if not np.isnan(d)]
        if len(drops) >= 2:
            lo, hi = min(drops), max(drops)
            print(f"  t1-t4 drop across samples: {lo:+.3f} to {hi:+.3f}  "
                  f"(spread {hi - lo:.3f})")
            if np.sign(lo) != np.sign(hi):
                print("  !! the drop CHANGES SIGN between samples: this "
                      "metric's degradation is")
                print("  !! not a property of the pairs at this sample count. "
                      "Do not report it")
                print("  !! as a result without saying so.")
            elif hi - lo > 0.05:
                print("  !  the drop moves by more than 0.05 between samples. "
                      "Report the range,")
                print("  !  not just the headline cell.")

    if mode == "shuffled":
        print()
        print("REMINDER: labels are scrambled.  Every curve above should sit "
              "near 0.5 with")
        print("a drop near zero, on every sample.")
    return pd.DataFrame(rows, columns=["mode", "metric", "sample",
                                       "comparison", "auroc"])


def run_prevalence(df, usable, mode):
    head("PREVALENCE CORRECTION")
    print("Threshold fixed at the lowest value giving at least "
          f"{SPEC_TARGET:.0%} specificity on the")
    print("POOLED negatives.  Sensitivity is then read off the positives at "
          "that same")
    print("threshold.  Precision is Bayes' rule at four prevalences:")
    print("  0.5    - this benchmark, by construction")
    print("  0.01   - an optimistic targeted screen")
    print("  0.001  - a realistic interactome screen")
    print("  0.0001 - a genome-scale all-vs-all")
    print()
    print("'pairs per true hit' = 1/precision: how many flagged pairs you "
          "pull to get one real one.")

    rows = []
    for name, direction in usable:
        col = f"_score_{name}"
        pos = df.loc[df["label"] == 1, col].dropna().to_numpy(dtype=float)
        neg = df.loc[df["label"] == 0, col].dropna().to_numpy(dtype=float)
        if pos.size == 0 or neg.size == 0:
            print(f"\n--- {name}: skipped (no positives or no negatives "
                  "with a value)")
            continue

        t, spec = threshold_at_specificity(neg, SPEC_TARGET)
        sens = float((pos >= t).mean())
        # Report the cut on the scale the user reads in the scores file.
        t_orig = t * direction

        per_tier = {}
        for tier in TIERS:
            tn = df.loc[(df["label"] == 0) & (df["tier"] == tier), col] \
                   .dropna().to_numpy(dtype=float)
            per_tier[tier] = (np.nan if tn.size == 0
                              else float((tn < t).mean()))

        print()
        print(f"--- {name} " + "-" * (74 - len(name)))
        arrow = ">=" if direction > 0 else "<="
        print(f"threshold (oriented score)      : {t:.4f}")
        print(f"threshold on the original scale : flag a pair when {name} "
              f"{arrow} {t_orig:.4f}")
        print(f"specificity achieved (pooled)   : {spec:.4f}  "
              f"(target {SPEC_TARGET:.2f}, n_neg = {neg.size})")
        print(f"sensitivity at that threshold   : {sens:.4f}  "
              f"(n_pos = {pos.size})")
        print("specificity by tier at the same threshold:")
        for tier in TIERS:
            n_t = int(((df["label"] == 0) & (df["tier"] == tier)
                       & df[col].notna()).sum())
            print(f"    tier {tier}: {f(per_tier[tier], 4, 7)}   (n = {n_t})")
        print("  (if tier-4 specificity is far below tier-1, the pooled 95% "
              "is an average")
        print("   over an easy majority and the hard cases are slipping "
              "through)")
        print()
        print(f"  {'prevalence':>11} {'precision':>11} "
              f"{'pairs per true hit':>20}")
        for prev in PREVALENCES:
            prec = precision_at_prevalence(sens, spec, prev)
            per_hit = (np.nan if (prec is None or np.isnan(prec) or prec == 0)
                       else 1.0 / prec)
            per_hit_s = ("n/a" if np.isnan(per_hit)
                         else (f"{per_hit:,.1f}" if per_hit < 10
                               else f"{per_hit:,.0f}"))
            print(f"  {prev:>11} {f(prec, 5, 11)} {per_hit_s:>20}")

            rows.append({
                "mode": mode, "metric": name,
                "direction": "higher_is_better" if direction > 0
                             else "lower_is_better",
                "n_pos": int(pos.size), "n_neg_pooled": int(neg.size),
                "threshold": t, "threshold_original_scale": t_orig,
                "spec_target": SPEC_TARGET, "spec_achieved": spec,
                "sens": sens,
                "spec_tier1": per_tier[1], "spec_tier2": per_tier[2],
                "spec_tier3": per_tier[3], "spec_tier4": per_tier[4],
                "prevalence": prev, "precision": prec,
                "pairs_per_true_hit": per_hit,
            })

    return pd.DataFrame(rows, columns=PREVALENCE_COLUMNS)


def msa_confound(df, mode):
    head("TIER 4 CONFOUND CHECK: IS THE DEGRADATION AN MSA-DEPTH EFFECT?")
    print("Tier 4 is enriched for human proteins relative to the positives, "
          "and human")
    print("proteins have deeper alignments.  Deeper alignment -> more "
          "coevolution signal")
    print("-> higher AlphaFold confidence, interaction or not.  So part of "
          "any tier-4")
    print("result could be MSA depth rather than interface quality.  This "
          "section")
    print("supplies the evidence; it does not adjust anything.")
    print()
    print("TWO DEPTH COLUMNS, AND THEY ARE NOT THE SAME QUESTION:")
    print("  msa_depth         total alignment depth.  For the AF3 arm the "
          "UNPAIRED count;")
    print("                    for the ColabFold arm the MERGED a3m.  A "
          "proxy for depth.")
    print("  msa_depth_paired  the PAIRED depth - rows where one species has "
          "a hit for")
    print("                    both chains.  Inter-chain coevolution can only "
          "come from")
    print("                    these, so this is the column ipTM should "
          "actually track.")
    print("Neither is comparable ACROSS arms (different searches, different")
    print("databases); both are read within one arm.  See docs/DESIGN.md, "
          "\"MSA depth\".")
    print()
    print("Right-censoring: the AF3 arm caps msa_depth_paired at 50000.  A "
          "job at")
    print("exactly 50000 means \">= 50000\", not 50000, and 15 of the first 60 "
          "AF3 jobs")
    print("sit there.  Medians below are unaffected unless more than half are "
          "capped;")
    print("maxima and correlations are.  Capped jobs are counted and reported.")

    for col, what in DEPTH_COLUMNS:
        depth_block(df, col, what, mode)
    zero_paired_block(df, mode)


def depth_block(df, col, what, mode):
    rule("-")
    print(f"{col}  --  {what}")
    rule("-")
    if col not in df.columns:
        print(f"{col} column is absent.  Cannot run this check.")
        return
    depth = pd.to_numeric(df[col], errors="coerce")
    if depth.notna().sum() == 0:
        print(f"{col} is empty for every row.  Cannot run this check.")
        if col == "msa_depth_paired":
            print("For the ColabFold arm this means the harvest predates the "
                  "paired-depth")
            print("count in script 08; re-run 08 on the results folder.  The "
                  "84 Drive jobs")
            print("need their .a3m files fetched first - see docs/DESIGN.md.")
        return

    n_have = int(depth.notna().sum())
    print(f"{col} present for {n_have} of {len(df)} scored jobs")
    if n_have < len(df):
        print(f"  {len(df) - n_have} job(s) have no value and drop out of "
              "every figure in this block.")
    capped = int((depth == 50000).sum())
    if capped:
        print(f"  {capped} job(s) sit exactly at 50000, the AF3 server cap: "
              "read those as \">= 50000\".")
    print()
    print(f"{'group':<12} {'n':>5} {'median':>10} {'q25':>10} {'q75':>10} "
          f"{'min':>8} {'max':>8}")
    print("-" * 68)

    def stat_row(label, mask):
        v = depth[mask].dropna().to_numpy(dtype=float)
        if v.size == 0:
            print(f"{label:<12} {0:>5} {'n/a':>10}")
            return np.nan
        print(f"{label:<12} {v.size:>5} {np.median(v):>10.1f} "
              f"{np.percentile(v, 25):>10.1f} {np.percentile(v, 75):>10.1f} "
              f"{v.min():>8.0f} {v.max():>8.0f}")
        return float(np.median(v))

    med_pos = stat_row("positives", df["label"] == 1)
    med_tier = {}
    for t in TIERS:
        med_tier[t] = stat_row(f"tier {t}",
                               (df["label"] == 0) & (df["tier"] == t))

    print()
    print("ratio of tier median to positive median (1.0 = no depth "
          "difference):")
    for t in TIERS:
        if np.isnan(med_pos) or med_pos == 0 or np.isnan(med_tier[t]):
            print(f"    tier {t}: n/a")
        else:
            print(f"    tier {t}: {med_tier[t] / med_pos:.2f}")

    # Correlation within the positives only - the clean test of whether
    # depth buys confidence when the pair is genuinely real.
    print()
    print(f"Correlation between {col} and iptm, WITHIN THE POSITIVES ONLY:")
    print("  (restricting to positives removes the label from the picture, "
          "so any")
    print("   correlation here is depth buying confidence on its own)")
    if "iptm" not in df.columns:
        print("  iptm column is absent - cannot correlate.")
        return
    sub = pd.DataFrame({
        "depth": depth,
        "iptm": pd.to_numeric(df["iptm"], errors="coerce"),
        "label": df["label"],
    })
    sub = sub[(sub["label"] == 1) & sub["depth"].notna()
              & sub["iptm"].notna()]
    n = len(sub)
    print(f"  n = {n} positives with both values")
    if n < 10:
        print("  too few to say anything; skipping the correlation.")
        return

    d = sub["depth"].to_numpy(dtype=float)
    i = sub["iptm"].to_numpy(dtype=float)
    rho, p_rho = spearmanr(d, i)
    r, p_r = pearsonr(np.log10(np.maximum(d, 1.0)), i)
    print(f"  Spearman rho (rank, robust)      : {rho:+.3f}   p = {p_rho:.3g}")
    print(f"  Pearson r (log10 depth vs iptm)  : {r:+.3f}   p = {p_r:.3g}")
    print(f"  variance of iptm explained by log-depth: {100 * r * r:.1f}%")
    print()
    if abs(rho) < 0.15:
        print("  Reading: little or no depth effect inside the positives, so "
              "a tier-4 drop")
        print("  is unlikely to be explained by MSA depth alone.")
    elif p_rho > 0.05:
        print(f"  Reading: the correlation points the right way to matter "
              f"(rho = {rho:+.3f}) but at")
        print(f"  n = {n} it is not separable from noise (p = {p_rho:.3g}).  "
              "Do not use it to argue")
        print("  either way; say in the write-up that the study is "
              "underpowered for it.")
    else:
        print("  Reading: depth does move iptm among genuinely interacting "
              "pairs.  Combined")
        print("  with the tier medians above, the degradation curve may be "
              "partly a depth")
        print("  effect and should not be read as interface discrimination "
              "on its own.")
    if capped:
        print(f"  CAVEAT: {capped} of these jobs are capped at 50000, so the "
              "correlation is")
        print("  computed on right-censored data and is biased toward zero at "
          "the top end.")
    if mode == "shuffled":
        print()
        print("NOTE: labels are scrambled, so 'positives' here is a random "
              "subset of all")
        print("jobs.  The correlation is still a real correlation over that "
              "subset, but it")
        print("is not the positives' correlation.")


def zero_paired_block(df, mode):
    """How many pairs have NO inter-chain coevolution signal at all, per tier.

    A job with zero paired sequences has nothing for the interface head to
    work from except templates and the model's priors.  If those jobs are not
    spread evenly across the tiers, the degradation curve is partly a
    pairability effect and not an interface effect, so the counts belong next
    to the depth medians rather than in a footnote.
    """
    rule("-")
    print("JOBS WITH ZERO PAIRED SEQUENCES, PER TIER")
    rule("-")
    if "msa_depth_paired" not in df.columns:
        print("msa_depth_paired column is absent.  Cannot count.")
        return
    paired = pd.to_numeric(df["msa_depth_paired"], errors="coerce")
    if paired.notna().sum() == 0:
        print("msa_depth_paired is empty for every row.  Cannot count.")
        return

    print("Zero paired rows = MMseqs2 (or AF3's search) found no species with "
          "a hit for")
    print("both chains, so the prediction has NO inter-chain coevolution "
          "evidence at all.")
    print()
    print(f"{'group':<12} {'with value':>11} {'zero':>6} {'%':>6} "
          f"{'1-9':>6} {'capped':>7}")
    print("-" * 52)

    def row(label, mask):
        v = paired[mask].dropna()
        if v.empty:
            print(f"{label:<12} {0:>11} {'-':>6} {'-':>6} {'-':>6} {'-':>7}")
            return
        z = int((v == 0).sum())
        thin = int(((v > 0) & (v < 10)).sum())
        cap = int((v == 50000).sum())
        print(f"{label:<12} {len(v):>11} {z:>6} {pct(z, len(v)):>5}% "
              f"{thin:>6} {cap:>7}")

    row("positives", df["label"] == 1)
    for t in TIERS:
        row(f"tier {t}", (df["label"] == 0) & (df["tier"] == t))

    print()
    print("Read the 'zero' column across the rows, not down it.  If one tier "
          "carries")
    print("many more unpairable jobs than the positives do, part of that "
          "tier's AUROC")
    print("is the model having nothing to go on, which is a property of the "
          "tier's")
    print("construction and not of AlphaFold's interface judgement.")
    if mode == "shuffled":
        print()
        print("NOTE: labels are scrambled, so these groups are random subsets "
              "and the")
        print("counts say nothing about the real tiers.")


# ---------------------------------------------------------------------------
# banners and the NOTES.md record
# ---------------------------------------------------------------------------

def banner_shuffled():
    print()
    print("#" * 78)
    print("#" + " " * 76 + "#")
    print("#" + "  LABELS ARE SCRAMBLED  --mode shuffled".ljust(76) + "#")
    print("#" + " " * 76 + "#")
    print("#" + "  Every number in this run is MEANINGLESS as science.".ljust(76) + "#")
    print("#" + "  The (label, tier) block was permuted across job names before".ljust(76) + "#")
    print("#" + "  anything was computed.  This run exists to test the code, not".ljust(76) + "#")
    print("#" + "  to measure AlphaFold.  Expect every AUROC near 0.5 and every".ljust(76) + "#")
    print("#" + "  confidence interval to straddle it.".ljust(76) + "#")
    print("#" + " " * 76 + "#")
    print("#" + "  DO NOT COPY THESE NUMBERS INTO THE LAB NOTEBOOK AS RESULTS.".ljust(76) + "#")
    print("#" + " " * 76 + "#")
    print("#" * 78)


def banner_final():
    print()
    print("!" * 78)
    print("!" + " " * 76 + "!")
    print("!" + "  THIS IS THE REAL UNBLINDING  --mode final".ljust(76) + "!")
    print("!" + " " * 76 + "!")
    print("!" + "  The true labels are about to be joined to the scores.  Once you".ljust(76) + "!")
    print("!" + "  have seen these numbers you cannot go back to being blind, and".ljust(76) + "!")
    print("!" + "  any later change to the scoring, the tiers or the metric list".ljust(76) + "!")
    print("!" + "  is a decision made with knowledge of the answer.".ljust(76) + "!")
    print("!" + " " * 76 + "!")
    print("!" + "  The date is being appended to NOTES.md as a record.".ljust(76) + "!")
    print("!" + " " * 76 + "!")
    print("!" * 78)


def _short(p):
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def resolve_outputs(mode, out_metrics, out_prevalence):
    """
    Pick this mode's output files, and refuse any override that points at the
    OTHER mode's files.  Neither mode may overwrite the other's results, by
    default or by flag.  Runs before anything is loaded.
    """
    default_m, default_p = OUTPUTS[mode]
    other = "final" if mode == "shuffled" else "shuffled"
    forbidden = {p.resolve() for p in OUTPUTS[other]}

    m = Path(out_metrics) if out_metrics else default_m
    p = Path(out_prevalence) if out_prevalence else default_p
    for path in (m, p):
        if path.resolve() in forbidden:
            sys.exit(
                f"REFUSING TO RUN: --mode {mode} was asked to write to\n"
                f"    {path}\n"
                f"which is a --mode {other} output file.  The two modes keep "
                f"separate files so\nthat neither can overwrite the other.  "
                f"Drop the override, or point it elsewhere.")
    if m.resolve() == p.resolve():
        sys.exit("REFUSING TO RUN: the metrics and prevalence outputs are "
                 f"the same file ({m}).")
    return m, p


def require_complete(scores_path, map_path, source, allow_partial,
                     sample=DEFAULT_SAMPLE):
    """
    The gate on --mode final.  Returns the number of jobs still missing (0
    unless --allow-partial was passed).

    This reads job names from the map and iptm from the scores - NOT labels.
    It is called before the unblinding banner, before the join, and before
    NOTES.md is touched, so a refusal leaves no trace and reveals nothing.
    """
    if not Path(scores_path).exists():
        sys.exit(f"REFUSING TO UNBLIND: no scores file at {scores_path}.")
    if not Path(map_path).exists():
        sys.exit(f"REFUSING TO UNBLIND: no job map at {map_path}.")

    # usecols: the label and tier columns are never parsed here.
    map_jobs = set(pd.read_csv(map_path, usecols=["job_name"])["job_name"])
    scores = pd.read_csv(scores_path)
    for col in ("job_name", "iptm"):
        if col not in scores.columns:
            sys.exit(f"REFUSING TO UNBLIND: {scores_path} has no '{col}' "
                     "column.")
    if source is not None and "source" in scores.columns:
        scores = scores[scores["source"] == source]

    # Count the rows that will ACTUALLY be analysed, not every sample: an
    # AF3 job contributes five rows and only one of them is the headline.
    # select_sample reads model_index and source only, never a label.
    scores = select_sample(scores, sample, verbose=False)

    if len(map_jobs) != N_JOBS_EXPECTED:
        sys.exit(f"REFUSING TO UNBLIND: the job map has {len(map_jobs)} "
                 f"distinct jobs, the design has {N_JOBS_EXPECTED}.  "
                 "--allow-partial does not override this: the map itself is "
                 "wrong.")

    # "Has scores" = a row with a usable iptm, the one value every metric
    # script requires.  A row that parsed to nothing does not count.
    scored = set(scores.loc[scores["iptm"].notna(), "job_name"]) & map_jobs
    missing = sorted(map_jobs - scored)

    if not missing:
        print(f"completeness gate: all {N_JOBS_EXPECTED} jobs have scores.")
        return 0

    n = len(missing)
    if not allow_partial:
        sys.exit(
            "\n" + "=" * 78 + "\n"
            f"REFUSING TO UNBLIND: {len(scored)} of {N_JOBS_EXPECTED} jobs "
            f"have scores; {n} {'is' if n == 1 else 'are'} missing.\n"
            + "=" * 78 + "\n"
            "ColabFold folds jobs in ascending order of length, so the jobs "
            "that have\nfinished are the SHORTEST ones, and nothing else.  "
            "A partial set is length-\nbiased, and unblinding on it produces "
            "an answer you cannot un-see.\n\n"
            f"missing, e.g.: {', '.join(missing[:8])}"
            f"{' ...' if n > 8 else ''}\n\n"
            "No label was read, no output was written, and NOTES.md was not "
            "touched.\n"
            "Wait for the remaining jobs, or - only if you really mean it - "
            "pass\n--allow-partial.  (--mode shuffled needs neither.)")

    print()
    print("!" * 78)
    print(f"!  --allow-partial: UNBLINDING ON {len(scored)} OF "
          f"{N_JOBS_EXPECTED} JOBS ({n} missing)".ljust(77) + "!")
    print("!  The scored set is the shortest pairs only.  Every number below "
          "is".ljust(77) + "!")
    print("!  length-biased and describes short complexes, not the benchmark."
          .ljust(77) + "!")
    print("!  The override is being recorded in NOTES.md.".ljust(77) + "!")
    print("!" * 78)
    return n


def record_unblinding(scores_path, map_path, n_scored, n_map,
                      notes_path=NOTES_MD, partial=False):
    """Append the unblinding date to NOTES.md.  Called once, in final mode."""
    notes_path = Path(notes_path)
    stamp = date.today().isoformat()
    caveat = (
        f"  **PARTIAL UNBLINDING: --allow-partial was passed with "
        f"{n_map - n_scored} job(s) still missing.**  ColabFold folds in "
        f"ascending length, so the scored set is length-biased.\n"
        if partial else "")
    entry = (
        f"\n## Unblinding\n\n"
        f"- {stamp} — ran `scripts/09_analyse.py --mode final` against "
        f"`{_short(scores_path)}`.\n"
        f"  {n_scored} of {n_map} jobs had scores at that point "
        f"({100.0 * n_scored / n_map:.1f}%).  Labels from "
        f"`{_short(map_path)}` were joined for the first time.\n"
        f"{caveat}"
    )
    with open(notes_path, "a", encoding="utf-8") as fh:
        fh.write(entry)
    shown = (notes_path.relative_to(ROOT)
             if notes_path.is_relative_to(ROOT) else notes_path)
    print(f"\nAppended the unblinding date ({stamp}) to {shown}")


def write_csv(frame, path, mode, what):
    # Cross-mode overwriting is impossible by construction: resolve_outputs()
    # has already refused any path belonging to the other mode, so there is
    # nothing to warn about here.  A re-run in the SAME mode replaces its own
    # earlier results, which is the intent.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {path}  ({len(frame)} rows, {what}, mode='{mode}')")


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def self_test():
    head("SELF-TEST ON SYNTHETIC DATA")
    print("No real data is touched.  Each case has a known right answer.")
    print(f"n_pos = {N_POS_EXPECTED}, n_neg = {N_POS_EXPECTED} "
          f"(a 50/50 set, like the pooled comparison).")
    print(f"Bootstrap: {N_BOOT} resamples, seed {SEED}.")

    rng = np.random.default_rng(SEED)
    n = N_POS_EXPECTED
    y = np.r_[np.ones(n, dtype=int), np.zeros(n, dtype=int)]

    cases = [
        ("perfect separation",
         np.r_[rng.uniform(1.0, 2.0, n), rng.uniform(0.0, 1.0, n)],
         1.0, "AUROC 1.0, AP 1.0"),
        ("pure noise",
         np.r_[rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)],
         0.5, "AUROC 0.5, CI straddling 0.5, AP about 0.5"),
        ("classes reversed",
         np.r_[rng.uniform(0.0, 1.0, n), rng.uniform(1.0, 2.0, n)],
         0.0, "AUROC 0.0, AP at the floor"),
    ]

    print()
    print(f"{'case':<22} {'expect':>7} {'AUROC':>7} {'95% CI':>17} "
          f"{'AP':>7} {'95% CI':>17}  verdict")
    print("-" * 94)

    ok = True
    results = {}
    for name, s, expect, _desc in cases:
        res = evaluate(y, s)
        results[name] = (res, s)
        hit = (not np.isnan(res["auroc"])
               and abs(res["auroc"] - expect) < 0.08)
        ok &= hit
        print(f"{name:<22} {expect:>7.2f} {f(res['auroc'])} "
              f"[{f(res['auroc_lo'])}, {f(res['auroc_hi'])}] "
              f"{f(res['ap'])} [{f(res['ap_lo'])}, {f(res['ap_hi'])}]"
              f"  {'PASS' if hit else 'FAIL'}")

    print()
    print("Detail, case by case:")
    for name, _s, expect, desc in cases:
        res = results[name][0]
        print(f"  {name}: expected {desc}")
        print(f"      got AUROC {res['auroc']:.4f} "
              f"[{res['auroc_lo']:.4f}, {res['auroc_hi']:.4f}], "
              f"AP {res['ap']:.4f} [{res['ap_lo']:.4f}, {res['ap_hi']:.4f}]")

    # Does the noise CI actually contain 0.5?
    noise = results["pure noise"][0]
    straddles = noise["auroc_lo"] <= 0.5 <= noise["auroc_hi"]
    print()
    print(f"CI check: the noise case's 95% interval "
          f"[{noise['auroc_lo']:.4f}, {noise['auroc_hi']:.4f}] "
          f"{'contains' if straddles else 'DOES NOT contain'} 0.5 "
          f"-> {'PASS' if straddles else 'FAIL'}")
    ok &= straddles

    sep = results["perfect separation"][0]
    sep_excl = sep["auroc_lo"] > 0.5
    print(f"CI check: the perfect case's interval excludes 0.5 "
          f"-> {'PASS' if sep_excl else 'FAIL'}")
    ok &= sep_excl

    # AUROC implementation agrees with sklearn, ties included.
    tied = rng.integers(0, 5, 2 * n).astype(float)   # heavy ties on purpose
    mine, theirs = auroc(y, tied), roc_auc_score(y, tied)
    agree = abs(mine - theirs) < 1e-12
    print(f"Tie check: rank-based AUROC {mine:.10f} vs "
          f"sklearn {theirs:.10f} -> {'PASS' if agree else 'FAIL'}")
    ok &= agree

    # The shuffle must destroy a perfect signal.
    perfect = results["perfect separation"][1]
    srng = np.random.default_rng(SEED)
    y_shuf = y[srng.permutation(len(y))]
    shuf = evaluate(y_shuf, perfect)
    shuf_ok = shuf["auroc_lo"] <= 0.5 <= shuf["auroc_hi"]
    print(f"Shuffle check: permuting the labels on the perfectly separating "
          f"score gives")
    print(f"               AUROC {shuf['auroc']:.4f} "
          f"[{shuf['auroc_lo']:.4f}, {shuf['auroc_hi']:.4f}] "
          f"-> {'PASS' if shuf_ok else 'FAIL'}  "
          f"(this is what --mode shuffled relies on)")
    ok &= shuf_ok

    # Prevalence machinery, end to end, on the noise case and a good case.
    print()
    print("Prevalence correction, worked on the synthetic cases:")
    print(f"  {'case':<22} {'spec':>7} {'sens':>7}" +
          "".join(f"{('P@' + str(p)):>12}" for p in PREVALENCES))
    for name, s, _e, _d in cases:
        neg = s[y == 0]
        pos = s[y == 1]
        t, spec = threshold_at_specificity(neg, SPEC_TARGET)
        sens = float((pos >= t).mean())
        line = f"  {name:<22} {spec:>7.3f} {sens:>7.3f}"
        for prev in PREVALENCES:
            line += f"{precision_at_prevalence(sens, spec, prev):>12.5f}"
        print(line)
    print()
    print("  Read the top row: a score that separates PERFECTLY still has "
          "its precision")
    print("  fall as prevalence drops, because the 5% false-positive rate is "
          "applied to")
    print("  a vastly larger pool of negatives.  That is the prevalence "
          "effect, with no")
    print("  help from a bad classifier at all.")

    print()
    rule()
    print("SELF-TEST: " + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED"))
    rule()
    return 0 if ok else 1


# ---------------------------------------------------------------------------

def main():
    global N_BOOT
    ap = argparse.ArgumentParser(
        description="Benchmark statistics: AUROC / AP per negative tier, "
                    "prevalence correction, MSA-depth confound check.")
    ap.add_argument("--mode", choices=["shuffled", "final"], default=None,
                    help="REQUIRED (no default). 'shuffled' permutes the "
                         "labels so you stay blind; 'final' is the real "
                         "unblinding and writes the date to NOTES.md.")
    ap.add_argument("--scores", default=str(SCORES_CSV),
                    help=f"scores CSV (default {SCORES_CSV})")
    ap.add_argument("--map", dest="job_map", default=str(JOB_MAP_CSV),
                    help=f"job map CSV (default {JOB_MAP_CSV})")
    ap.add_argument("--source", default=None,
                    help="restrict to one folding arm, e.g. colabfold")
    ap.add_argument("--sample", type=int, default=DEFAULT_SAMPLE,
                    help=f"which diffusion sample is the headline, for an arm "
                         f"that has several rows per job (default "
                         f"{DEFAULT_SAMPLE}: the AF3 server's own best "
                         f"model). An arm with one row per job is never "
                         f"filtered by this, whatever its model_index is. "
                         f"Every sample is reported either way under SAMPLE "
                         f"SENSITIVITY.")
    ap.add_argument("--notes", default=str(NOTES_MD),
                    help=f"where --mode final records the unblinding date "
                         f"(default {NOTES_MD})")
    ap.add_argument("--allow-partial", action="store_true",
                    help="--mode final only: unblind even though some of the "
                         "320 jobs have no scores.  Off by default and "
                         "deliberately inconvenient: ColabFold folds in "
                         "ascending length, so a partial set is "
                         "length-biased.  Recorded in NOTES.md.")
    ap.add_argument("--out-metrics", default=None,
                    help="override; default is results_metrics.csv "
                         "(final) or results_metrics_shuffled.csv "
                         "(shuffled).  Pointing at the other mode's file is "
                         "refused.")
    ap.add_argument("--out-prevalence", default=None,
                    help="override; default is results_prevalence.csv "
                         "(final) or results_prevalence_shuffled.csv "
                         "(shuffled).  Pointing at the other mode's file is "
                         "refused.")
    ap.add_argument("--n-boot", type=int, default=N_BOOT,
                    help=argparse.SUPPRESS)
    ap.add_argument("--self-test", action="store_true",
                    help="run the synthetic-data checks and exit; needs no "
                         "data and no --mode")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    if args.mode is None:
        ap.error("--mode is required and has no default. "
                 "Use --mode shuffled while you are still blind, or "
                 "--mode final to unblind. (--self-test needs neither.)")

    N_BOOT = args.n_boot

    # Both safeguards run before the banner, before any file is loaded for
    # analysis and before NOTES.md is touched, so a refusal leaves no trace.
    out_metrics, out_prevalence = resolve_outputs(
        args.mode, args.out_metrics, args.out_prevalence)

    n_missing = 0
    if args.mode == "final":
        n_missing = require_complete(args.scores, args.job_map, args.source,
                                     args.allow_partial, args.sample)
    elif args.allow_partial:
        print("note: --allow-partial has no effect in --mode shuffled, "
              "which never required a complete set.")

    if args.mode == "shuffled":
        banner_shuffled()
    else:
        banner_final()

    # df_all keeps EVERY row, including all five samples of an AF3 job; df is
    # the one-row-per-pair frame every statistic runs on.
    df_all = load_and_join(args.scores, args.job_map, args.mode, args.source)

    # The moment of unblinding is the join, so record it immediately -
    # before any statistic can fail and leave the record unwritten.
    if args.mode == "final":
        record_unblinding(args.scores, args.job_map,
                          int(df_all["job_name"].nunique()),
                          len(pd.read_csv(args.job_map)),
                          notes_path=args.notes, partial=n_missing > 0)

    # Oriented score columns go on the full frame first, so the sensitivity
    # check can re-select samples without rebuilding them each time.
    build_score_columns(df_all, verbose=False)
    df = select_sample(df_all, args.sample, verbose=True)

    usable = build_score_columns(df, verbose=True)
    res = run_metrics(df, usable, args.mode)
    degradation_table(res, args.mode)
    sample_sensitivity(df_all, usable, args.mode, args.sample)
    prev = run_prevalence(df, usable, args.mode)
    msa_confound(df, args.mode)

    head("OUTPUT FILES")
    write_csv(res, out_metrics, args.mode,
              "one row per metric x comparison")
    write_csv(prev, out_prevalence, args.mode,
              "one row per metric x prevalence")

    if args.mode == "shuffled":
        banner_shuffled()
    else:
        print()
        print("Figures are not made here - that is a separate script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
