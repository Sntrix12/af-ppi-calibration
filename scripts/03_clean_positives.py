#!/usr/bin/env python3
# =============================================================================
# 03_clean_positives.py  --  filter and de-duplicate the POSITIVE set
# =============================================================================
#
# WHERE WE ARE
#   Script 02 asked RCSB for every PDB entry that holds exactly two protein
#   molecules and saved one row per entry to data/interim/positives_raw.csv:
#   both sequences, their lengths, names, organisms, and the ID of each
#   chain's 30%-sequence-identity cluster. This script turns that raw list
#   into a clean benchmark set.
#
#   The benchmark asks: does AlphaFold's ipTM score tell real protein pairs
#   apart from pairs that do not interact? Every row here is a REAL pair (the
#   two proteins were seen touching in an experimental structure), so this is
#   the positive half. Its job is to be clean and not secretly repetitive.
#
# STEP C -- THE FILTERS, AND WHY EACH ONE EXISTS
#   1. max(len_a, len_b) > 350   -> drop
#      AlphaFold gets slow and memory-hungry on long chains, so the project
#      caps chain length at 350 residues. The original RCSB search already
#      asked for this, BUT that search matched an entry if ANY of its entities
#      was <= 350; the other chain could be much longer. So we re-apply the cap
#      here, and we measure it on the actual sequence string, not on the
#      length column RCSB reported (script 02 found entries where the two
#      disagree). If this rule removes nothing, something is wrong and the
#      script says so loudly.
#   2. min(len_a, len_b) < 50    -> drop
#      Very short chains are usually peptides or tags, not real folded
#      partners. ipTM is not meaningful for them.
#   3. a sequence has a character outside the 20 standard amino acids -> drop
#      The canonical one-letter sequence can contain X (unknown residue), U
#      (selenocysteine), O (pyrrolysine) and the like. AlphaFold takes the 20
#      standard letters, so anything else is dropped rather than patched.
#   4. seq_a == seq_b            -> drop
#      Identical sequences mean a homodimer: the same protein twice, not a
#      pair of different proteins. Predicting a homodimer is an easier and
#      different problem, so it does not belong in this benchmark.
#
# STEP C0 -- A DIAGNOSTIC, PRINTED AND NOTHING MORE
#   Chain b is far more likely than chain a to have no 30% cluster ID. This
#   step just describes those rows (how many, how long, what they are called)
#   so a human can judge whether the gap matters. It changes no data.
#
# STEP D -- NEAR-DUPLICATE REMOVAL, AND WHY
#   The PDB is redundant: the same complex is deposited many times (different
#   ligands, mutants, resolutions). If one complex appears 50 times, a score
#   threshold tuned on this set would really be tuned on that one complex. So
#   we treat two pairs as the same when they use the same two protein families
#   -- the same two 30% cluster IDs, as an UNORDERED set, because which chain
#   RCSB calls "a" is arbitrary. One row survives per group: the best (lowest)
#   resolution, ties broken by the earliest release date.
#
#   Rows missing a cluster ID cannot be grouped, so they are all kept. That
#   makes them a bigger share of what survives, and the step prints that share
#   before and after, with a warning if it jumps -- an uneven dedup means the
#   surviving set is not a fair sample of what we started with.
#
# STEP E -- REPORT, THEN STOP
#   Antibody complexes flood the PDB and are their own prediction problem
#   (AlphaFold is known to do poorly on antibody-antigen interfaces). The
#   script counts them and stops, so a human decides the cap rather than the
#   script picking one quietly.
#
#   Passing --antibody-cap runs the optional last stage: draw 160 pairs with
#   antibody pairs held to at most that percentage, write data/final/
#   positives.csv, and draw figures/fig1_positive_set.png. Pass
#   --antibody-cap none to stop after Step E and write nothing.
#
# Uses pandas and matplotlib only.
# =============================================================================

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write a PNG without needing a display
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "interim" / "positives_raw.csv"
DEDUP_CSV = ROOT / "data" / "interim" / "positives_dedup.csv"
FINAL_CSV = ROOT / "data" / "final" / "positives.csv"
FIG_PNG = ROOT / "figures" / "fig1_positive_set.png"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
ANTIBODY_WORDS = ["antibody", "immunoglobulin", "fab", "nanobody", "vhh", "scfv"]
SAMPLE_N = 160
RANDOM_SEED = 20251228


def pct(n, d):
    return 0.0 if d == 0 else 100.0 * n / d


def nonstandard_chars(seq):
    return sorted(set(seq) - STANDARD_AA)


def is_antibody(df):
    """True where either molecule name mentions an antibody-ish word."""
    names = df["name_a"].fillna("") + " || " + df["name_b"].fillna("")
    pattern = "|".join(ANTIBODY_WORDS)
    return names.str.contains(pattern, case=False, regex=True, na=False)


def organism_counts(df):
    """Count organisms across both chains. A chain can list several,
    joined with '; ' by script 02, so split them apart first."""
    cells = pd.concat([df["organism_a"], df["organism_b"]]).fillna("")
    orgs = cells.str.split("; ").explode().str.strip()
    return orgs[orgs != ""].value_counts()


# ---------------------------------------------------------------- load -----
def load():
    df = pd.read_csv(
        RAW_CSV,
        dtype={"pdb_id": str, "seq_a": str, "seq_b": str,
               "name_a": str, "name_b": str,
               "organism_a": str, "organism_b": str,
               "cluster_30_a": str, "cluster_30_b": str},
    )
    # Blank cluster cells read back as NaN; make them empty strings so
    # "has a cluster" is a simple truth test everywhere below.
    for c in ("cluster_30_a", "cluster_30_b"):
        df[c] = df[c].fillna("").str.strip()
    df["resolution"] = pd.to_numeric(df["resolution"], errors="coerce")
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    # Lengths measured from the sequence itself, not from RCSB's columns.
    df["true_len_a"] = df["seq_a"].fillna("").str.len()
    df["true_len_b"] = df["seq_b"].fillna("").str.len()
    df["no_cluster"] = (df["cluster_30_a"] == "") | (df["cluster_30_b"] == "")
    return df


# --------------------------------------------------------------- STEP C ----
def step_c(df):
    print("=" * 70)
    print("STEP C -- FILTER")
    print("=" * 70)
    n_in = len(df)

    long_chain = df[["true_len_a", "true_len_b"]].max(axis=1) > 350
    short_chain = df[["true_len_a", "true_len_b"]].min(axis=1) < 50
    bad_letters = (df["seq_a"].fillna("").apply(nonstandard_chars).astype(bool)
                   | df["seq_b"].fillna("").apply(nonstandard_chars).astype(bool))
    homodimer = df["seq_a"].fillna("") == df["seq_b"].fillna("")

    rules = [
        ("1. max(len) > 350 (length from the sequence string)", long_chain),
        ("2. min(len) < 50", short_chain),
        ("3. non-standard amino-acid letter", bad_letters),
        ("4. seq_a == seq_b (homodimer)", homodimer),
    ]

    # Two counts per rule, because they answer different questions:
    #   "removed here"   = rows this rule is the first to catch (these sum to
    #                      the total removed)
    #   "matches in all" = rows the rule catches on its own, overlaps included
    already = pd.Series(False, index=df.index)
    print(f"{'rule':<52}{'removed here':>14}{'matches in all':>16}")
    for label, mask in rules:
        new = mask & ~already
        print(f"{label:<52}{int(new.sum()):>14}{int(mask.sum()):>16}")
        already = already | mask

    kept = df[~already].copy()
    n_removed, n_keep = int(already.sum()), len(kept)
    print(f"\n{n_in} rows in, {n_removed} removed, {n_keep} remain")

    if int(long_chain.sum()) == 0:
        print("\n" + "!" * 70)
        print("!! WARNING: RULE 1 REMOVED ZERO ROWS.")
        print("!! Expected some: the RCSB search kept an entry when ANY entity")
        print("!! was <= 350, so long partner chains should be present.")
        print("!! The length filter is probably not working. Check it before")
        print("!! trusting anything below.")
        print("!" * 70)
    else:
        print(f"(rule 1 removed {int(long_chain.sum())} rows -- the length "
              f"filter is doing something, as expected)")

    # What the non-standard letters actually were, for the notebook.
    if int(bad_letters.sum()):
        odd = {}
        for col in ("seq_a", "seq_b"):
            for s in df.loc[bad_letters, col].fillna(""):
                for ch in nonstandard_chars(s):
                    odd[ch] = odd.get(ch, 0) + 1
        print("non-standard letters seen (letter: chains containing it): "
              + ", ".join(f"{k}: {v}" for k, v in sorted(odd.items())))
    return kept


# -------------------------------------------------------------- STEP C0 ----
def step_c0(raw, kept):
    print("\n" + "=" * 70)
    print("STEP C0 -- DIAGNOSE THE BLANK CLUSTERS (printed only, no changes)")
    print("=" * 70)

    before = int(raw["no_cluster"].sum())
    after = int(kept["no_cluster"].sum())
    blank_a = int((raw["cluster_30_a"] == "").sum())
    blank_b = int((raw["cluster_30_b"] == "").sum())
    print(f"blank-cluster rows before Step C: {before} "
          f"({pct(before, len(raw)):.1f}% of {len(raw)})")
    print(f"  of which blank on chain a: {blank_a}, blank on chain b: {blank_b}")
    print(f"surviving Step C: {after} "
          f"({pct(after, len(kept)):.1f}% of the {len(kept)} survivors); "
          f"{before - after} were dropped by the filters")

    is_blank_b = raw["cluster_30_b"] == ""
    print("\nlen_b distribution (measured from the sequence):")
    print(f"{'group':<22}{'n':>7}{'Q1':>8}{'median':>9}{'Q3':>8}{'min':>7}{'max':>7}")
    for label, mask in [("blank-b rows", is_blank_b), ("non-blank-b rows", ~is_blank_b)]:
        s = raw.loc[mask, "true_len_b"]
        if len(s) == 0:
            print(f"{label:<22}{0:>7}")
            continue
        print(f"{label:<22}{len(s):>7}{s.quantile(.25):>8.0f}"
              f"{s.median():>9.0f}{s.quantile(.75):>8.0f}{s.min():>7.0f}{s.max():>7.0f}")

    for label, mask in [("blank-b", is_blank_b), ("non-blank-b", ~is_blank_b)]:
        sub = raw.loc[mask, "name_b"].fillna("")
        print(f"\n10 most common name_b among {label} rows (n={len(sub)}):")
        for name, count in sub.value_counts().head(10).items():
            print(f"  {count:>6}  {name[:66]}")


# --------------------------------------------------------------- STEP D ----
def step_d(df):
    print("\n" + "=" * 70)
    print("STEP D -- REMOVE NEAR-DUPLICATES (same two 30% clusters)")
    print("=" * 70)
    n_in = len(df)
    blank_before = int(df["no_cluster"].sum())
    pct_before = pct(blank_before, n_in)

    groupable = df[~df["no_cluster"]].copy()
    ungroupable = df[df["no_cluster"]].copy()
    print(f"{n_in} rows in: {len(groupable)} have both cluster IDs and can be "
          f"grouped, {len(ungroupable)} cannot (blank cluster) and are all kept")

    # Unordered pair of cluster IDs: {a,b} and {b,a} are the same group.
    groupable["cluster_pair"] = [
        "|".join(sorted((a, b)))
        for a, b in zip(groupable["cluster_30_a"], groupable["cluster_30_b"])
    ]
    # Best row per group: lowest resolution, then earliest release date.
    # na_position keeps any missing resolution/date from winning by accident.
    ordered = groupable.sort_values(
        ["cluster_pair", "resolution", "release_date"],
        ascending=[True, True, True], na_position="last", kind="mergesort")
    winners = ordered.drop_duplicates("cluster_pair", keep="first")

    sizes = groupable["cluster_pair"].value_counts()
    n_groups = len(sizes)
    n_multi = int((sizes > 1).sum())
    collapsed = len(groupable) - n_groups
    print(f"groups found: {n_groups} ({n_multi} hold more than one row)")
    print(f"rows collapsed (removed as duplicates): {collapsed}")
    if n_groups:
        print(f"largest group: {int(sizes.max())} rows "
              f"(cluster pair {sizes.idxmax()})")

    kept = pd.concat([winners, ungroupable]).sort_values("pdb_id")
    blank_after = int(kept["no_cluster"].sum())
    pct_after = pct(blank_after, len(kept))
    print(f"rows remaining: {len(kept)}")

    print(f"\nblank-cluster rows: {blank_before}/{n_in} = {pct_before:.1f}% "
          f"before dedup -> {blank_after}/{len(kept)} = {pct_after:.1f}% after")
    rise = pct_after - pct_before
    print(f"change: {rise:+.1f} percentage points")
    if rise > 10:
        print("\n" + "!" * 70)
        print("!! WARNING: DEDUPLICATION IS UNEVEN ACROSS THE DATA.")
        print(f"!! Rows with no cluster ID went from {pct_before:.1f}% to "
              f"{pct_after:.1f}% of the set (+{rise:.1f} points), because")
        print("!! only rows WITH clusters can be collapsed. The survivors are")
        print("!! now skewed towards unclustered rows, which Step C0 shows are")
        print("!! not a random slice. Redundancy among them is NOT removed.")
        print("!" * 70)

    # The whole de-duplicated set, kept for script 04 (the negative set draws
    # its chains from here). The 160-pair sample below is a subset of this.
    cols = [c for c in kept.columns
            if c not in ("true_len_a", "true_len_b", "no_cluster", "cluster_pair")]
    DEDUP_CSV.parent.mkdir(parents=True, exist_ok=True)
    kept[cols].to_csv(DEDUP_CSV, index=False)
    print(f"wrote {DEDUP_CSV} ({len(kept)} rows)")
    return kept


# --------------------------------------------------------------- STEP E ----
def step_e(df):
    print("\n" + "=" * 70)
    print("STEP E -- REPORT")
    print("=" * 70)
    ab = is_antibody(df)
    n_ab = int(ab.sum())
    print(f"antibody-related pairs (name matches any of "
          f"{', '.join(ANTIBODY_WORDS)}): {n_ab} of {len(df)} "
          f"= {pct(n_ab, len(df)):.1f}%")

    lengths = pd.concat([df["true_len_a"], df["true_len_b"]])
    print("\n--- SUMMARY " + "-" * 57)
    print(f"total pairs:            {len(df)}")
    print(f"antibody pairs:         {n_ab} ({pct(n_ab, len(df)):.1f}%)")
    print(f"median chain length:    {lengths.median():.0f} residues "
          f"(both chains pooled; Q1 {lengths.quantile(.25):.0f}, "
          f"Q3 {lengths.quantile(.75):.0f})")
    print(f"chain length range:     {lengths.min():.0f} to {lengths.max():.0f}")
    print(f"resolution median:      {df['resolution'].median():.2f} A")
    dates = df["release_date"].dropna()
    if len(dates):
        print(f"release date range:     {dates.min():%Y-%m-%d} to "
              f"{dates.max():%Y-%m-%d}")
    print(f"rows with blank cluster: {int(df['no_cluster'].sum())} "
          f"({pct(int(df['no_cluster'].sum()), len(df)):.1f}%)")
    print("\ntop 10 organisms (both chains pooled):")
    counts = organism_counts(df)
    total_org = int(counts.sum())
    for name, count in counts.head(10).items():
        print(f"  {count:>6}  ({pct(count, total_org):>5.1f}%)  {name[:52]}")
    print(f"  distinct organisms: {len(counts)}")
    return ab


# ----------------------------------------------------- OPTIONAL: SAMPLE ----
def sample_and_write(df, ab, cap_pct):
    print("\n" + "=" * 70)
    print(f"SAMPLING {SAMPLE_N} PAIRS, ANTIBODIES CAPPED AT {cap_pct}%")
    print("=" * 70)
    print(f"random seed: {RANDOM_SEED}")

    max_ab = int(SAMPLE_N * cap_pct / 100)
    pool_ab, pool_rest = df[ab], df[~ab]
    n_ab = min(max_ab, len(pool_ab))
    n_rest = min(SAMPLE_N - n_ab, len(pool_rest))
    print(f"cap allows at most {max_ab} antibody pairs; "
          f"pool has {len(pool_ab)} antibody and {len(pool_rest)} non-antibody")
    print(f"drawing {n_ab} antibody + {n_rest} non-antibody = {n_ab + n_rest}")
    if n_ab + n_rest < SAMPLE_N:
        print(f"!! WARNING: only {n_ab + n_rest} pairs available, "
              f"{SAMPLE_N} requested -- the pool is too small for this cap.")

    out = pd.concat([
        pool_ab.sample(n=n_ab, random_state=RANDOM_SEED) if n_ab else pool_ab.iloc[:0],
        pool_rest.sample(n=n_rest, random_state=RANDOM_SEED) if n_rest else pool_rest.iloc[:0],
    ]).sample(frac=1, random_state=RANDOM_SEED)  # shuffle so order says nothing

    cols = [c for c in out.columns if c not in ("true_len_a", "true_len_b", "no_cluster", "cluster_pair")]
    FINAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(FINAL_CSV, index=False)
    final_ab = int(is_antibody(out).sum())
    print(f"wrote {FINAL_CSV} ({len(out)} rows, {final_ab} antibody "
          f"= {pct(final_ab, len(out)):.1f}%)")

    make_figure(out)
    return out


def make_figure(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    lengths = pd.concat([df["true_len_a"], df["true_len_b"]])
    axes[0].hist(lengths, bins=24, color="#4C72B0", edgecolor="white")
    axes[0].set_xlabel("chain length (residues)")
    axes[0].set_ylabel("chains")
    axes[0].set_title(f"Chain lengths (n={len(lengths)} chains)")

    dates = df["release_date"].dropna().sort_values()
    axes[1].hist(dates, bins=20, color="#55A868", edgecolor="white")
    axes[1].set_xlabel("PDB release date")
    axes[1].set_ylabel("pairs")
    axes[1].set_title("Release dates")
    axes[1].tick_params(axis="x", rotation=45)

    top = organism_counts(df).head(10).iloc[::-1]
    axes[2].barh([n[:28] for n in top.index], top.values, color="#C44E52")
    axes[2].set_xlabel("chains")
    axes[2].set_title("Top 10 organisms")

    fig.suptitle(f"Positive set: {len(df)} protein-protein pairs", y=1.02)
    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG_PNG}")


def parse_cap(value):
    """A percentage, or 'none' to stop after Step E and write nothing."""
    if value.strip().lower() in ("none", "no", "off", "report-only"):
        return None
    try:
        cap = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a percentage or 'none'")
    if not 0 <= cap <= 100:
        raise argparse.ArgumentTypeError("cap must be between 0 and 100")
    return cap


def main():
    ap = argparse.ArgumentParser(
        description="Filter, diagnose and de-duplicate the positive PPI set.")
    ap.add_argument(
        "--antibody-cap", required=True, type=parse_cap, metavar="PCT",
        help="REQUIRED, no default. Maximum %% of the 160-pair sample that may "
             "be antibody complexes; writes data/final/positives.csv and "
             "figures/fig1_positive_set.png. Pass 'none' to stop after the "
             "Step E report and write nothing.")
    args = ap.parse_args()

    if not RAW_CSV.exists():
        sys.exit(f"missing {RAW_CSV} -- run scripts/02_fetch_pairs.py first")

    raw = load()
    print(f"loaded {len(raw)} rows from {RAW_CSV}\n")

    kept = step_c(raw)
    step_c0(raw, kept)
    deduped = step_d(kept)
    ab = step_e(deduped)

    if args.antibody_cap is None:
        print("\n--antibody-cap none: stopping after the report. "
              "Nothing written to data/final/ or figures/.")
        return
    sample_and_write(deduped, ab, args.antibody_cap)


if __name__ == "__main__":
    main()
