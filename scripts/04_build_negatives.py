#!/usr/bin/env python3
# =============================================================================
# 04_build_negatives.py  --  build the NEGATIVE set, Tiers 1 to 4
# =============================================================================
#
# WHAT A NEGATIVE SET IS FOR
#   The benchmark asks whether AlphaFold's ipTM score can tell a real
#   protein-protein interaction from a pair of proteins that do not interact.
#   Script 03 produced the positives: pairs seen touching in an experimental
#   structure. A score alone proves nothing -- "ipTM is 0.6" only means
#   something if we know what ipTM looks like for pairs that are NOT partners.
#   So we need a control group: pairs of real proteins that have no reason to
#   bind each other. Those are the negatives.
#
#   Nobody deposits a structure of two proteins failing to interact, so there
#   is no database of non-interactions to download. Negatives have to be
#   constructed, by taking real protein chains and pairing them with partners
#   they were never observed with.
#
# THE RULE THAT GOVERNS THIS WHOLE SCRIPT
#   Every negative chain comes from chains that already appear in the PDB data
#   collected by scripts 02 and 03. Nothing is fetched from UniProt or any
#   other source. The reason: PDB sequences are CONSTRUCT sequences. They are
#   what was actually crystallised -- often truncated to one domain, carrying
#   purification tags, sometimes carrying stabilising mutations. A full-length
#   UniProt sequence is a different kind of object. If positives were
#   constructs and negatives were full-length proteins, AlphaFold could
#   separate them on that difference alone -- length, tags, missing domains --
#   and the benchmark would measure sequence provenance instead of binding.
#   So we re-pair the chains we already have.
#
# WHY TIERS
#   A single negative set gives a single number. The point of this project is
#   how fast performance DEGRADES as negatives get harder, so negatives are
#   built in tiers of increasing difficulty:
#     Tier 1  different domains of life (human protein + a bacterial,
#             archaeal or viral protein). The two proteins have most likely
#             never been in the same cell. These should be the easy ones; if
#             ipTM cannot reject these, it cannot reject anything.
#     Tier 2  same organism, paired at random. Two human proteins picked at
#             random almost certainly do not interact (a cell has ~10^4
#             proteins and each binds a handful), but they at least share a
#             proteome, a codon bias and an evolutionary background. This is
#             what most published benchmarks use, so it is the comparison
#             point with the literature.
#     Tier 3  same organism, but SAMPLED TO MATCH the positives on chain
#             length and on organism composition. Tier 2 is a random draw and
#             so inherits whatever its combinatorics give it -- 95% human,
#             because human chains dominate the pool and the number of
#             possible human-human pairs grows with the square of that. Tier 3
#             fixes both axes on purpose, so that if ipTM separates positives
#             from Tier 3, it cannot be because the two sets differ in chain
#             length or in which organisms they come from.
#     Tier 4  chain swaps. Take two real complexes A-B and C-D and emit A-D
#             and C-B. Every chain here is a chain that really does have a
#             partner in the positive set -- just not this one. Nothing varies
#             except partner identity: same chains, same lengths, same
#             organisms, same construct artefacts. This is the hardest tier
#             and the one that most directly asks whether ipTM recognises a
#             specific interface or merely a plausible-looking protein.
#
# WHY THE CONTROLS LIVE IN TIER 3 AND NOT IN TIER 2
#   Tier 2 is deliberately left uncontrolled. Its job is to be the thing the
#   published literature uses -- same organism, paired at random -- so that
#   this benchmark's numbers can be read against theirs. Controlling it would
#   make it a better experiment and a worse comparison, and there would then
#   be nothing in the set that matches what other groups report.
#   So Tier 2 answers "what would the usual method say?" and Tier 3 answers
#   "what survives once length and organism are held fixed?". The gap between
#   those two numbers is itself a result: it is how much of the usual
#   method's apparent performance comes from confounds rather than binding.
#
# WHAT COUNTS AS A VALID NEGATIVE PAIR HERE
#   - Its two 30%-identity clusters must not match a known complex. The
#     FORBIDDEN SET holds the cluster pair of every entry in the full raw
#     positives file (all 6,523, not just the de-duplicated 1,021), as an
#     unordered pair. If protein family X was ever seen bound to family Y,
#     then no X-Y pair may be used as a negative, whichever chains we picked.
#   - The two chains must not come from the same PDB entry (they were in the
#     same structure, so they are plausibly partners).
#   - The two chains must not be from the SAME cluster as each other. See the
#     note on the extra rule below.
#   - No chain appears in more than 2 negative pairs in total, across both
#     tiers. Pairs that share a chain are not independent observations, and
#     bootstrap confidence intervals computed later would be too narrow.
#
#   A caveat worth writing in the notebook: "not a known complex" here means
#   "not seen as a complex in THIS dataset". Two proteins could interact in
#   reality and simply have no structure in our slice of the PDB. Negatives
#   built this way are presumed non-interacting, not proven to be.
#
# AN EXTRA REJECTION RULE, NOT IN THE ORIGINAL SPEC (flagged on purpose)
#   Pairs whose two chains fall in the same 30% cluster are rejected. Two
#   chains from one cluster are essentially the same protein, so such a pair
#   is a homodimer -- and homodimers frequently DO self-associate, which
#   would put genuine interactions into the negative set and flatten the very
#   degradation curve this project measures. The count is printed. Delete the
#   SAME_CLUSTER check if you want them back.
#
# Uses pandas only.
# =============================================================================

import random
import statistics
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEDUP_CSV = ROOT / "data" / "interim" / "positives_dedup.csv"
RAW_CSV = ROOT / "data" / "interim" / "positives_raw.csv"
OUT_CSV = ROOT / "data" / "interim" / "negatives_tier1_2.csv"
OUT34_CSV = ROOT / "data" / "interim" / "negatives_tier3_4.csv"
POS_FINAL_CSV = ROOT / "data" / "final" / "positives.csv"
PAIRS_CSV = ROOT / "data" / "final" / "pairs.csv"
FIG2_PNG = ROOT / "figures" / "fig2_tier_matching.png"

RANDOM_SEED = 20251228
N_TIER1 = 40
N_TIER2 = 40
N_TIER3 = 40
N_TIER4 = 40          # 20 swaps, each emitting two pairs
MAX_CHAIN_USES = 2

# Positives, for the length comparison at the end (from script 03's report).
POS_MEDIAN, POS_Q1, POS_Q3 = 158, 112, 230
POS_MIN, POS_MAX = 50, 349
POS_HUMAN_PCT = 35.8          # share of positive chains that are human
POS_N_ORGANISMS = 357         # distinct organisms across the positive chains

# Length strata for Tier 3, cut at the positives' own quartiles, so an even
# 25% in each stratum reproduces the positives' length distribution.
BIN_EDGES = (POS_Q1, POS_MEDIAN, POS_Q3)
BIN_LABELS = (f"<{POS_Q1}", f"{POS_Q1}-{POS_MEDIAN}",
              f"{POS_MEDIAN}-{POS_Q3}", f">={POS_Q3}")

# Validated categorical palette (slots 1-4 of the reference instance, checked
# with the data-viz validator on a white surface). Positives are drawn in
# neutral grey because they are the reference series, not a fifth category.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STACK_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#6a4ce2"]
GREY, TEXT_1, TEXT_2 = "#8c8c8c", "#191919", "#666666"

# Strings that name no organism. Excluded from both tiers.
NOT_AN_ORGANISM = {
    "synthetic construct", "metagenome", "unclassified", "unidentified",
    "chemically synthesized", "unidentified organism",
}

# Anything matching these words is treated as viral. Applied to the FULL
# organism string, so "Enterobacteria phage ..." and "... coronavirus 2" are
# caught regardless of their first word.
VIRUS_WORDS = ("virus", "viridae", "virales", "phage", "viroid")
VIRUS_EXACT_PREFIX = ("hiv-1", "hiv-2", "sfts", "jc polyoma")

# Prokaryotic genera, by first word of the organism string. Written out
# explicitly rather than guessed by pattern, because the cost of a mistake is
# asymmetric: a bacterium missed from this list is merely unused, but a
# EUKARYOTE wrongly listed here would silently corrupt Tier 1. Fungi
# (Aspergillus, Candida, Saccharomyces, Talaromyces, Chaetomium ...) and
# protists (Plasmodium, Toxoplasma, Tetrahymena, Leishmania, Entamoeba ...)
# are eukaryotes and are deliberately ABSENT.
BACTERIA_GENERA = {
    "acinetobacter", "actinomadura", "aerococcus", "alcanivorax",
    "alicyclobacillus", "amycolatopsis", "aquifex", "azotobacter", "bacillus",
    "bacteroides", "borrelia", "borreliella", "bradyrhizobium", "brucella",
    "burkholderia", "campylobacter", "candidatus", "caulobacter", "cedecea",
    "chlamydia", "chlorobaculum", "chloroflexus", "chromobacterium",
    "chroococcidiopsis", "citrobacter", "clostridia", "clostridioides",
    "clostridium", "corynebacterium", "cupriavidus", "cyanobacteriota",
    "deinococcus", "edwardsiella", "ensifer", "enterobacter", "enterococcus",
    "erythrobacter", "escherichia", "eubacterium", "fervidobacterium",
    "francisella", "haemophilus", "helicobacter", "herbaspirillum",
    "hyphomicrobiales", "klebsiella", "lactiplantibacillus", "legionella",
    "leptospira", "leptotrichia", "listeria", "macrococcus",
    "magnetospirillum", "methylorubrum", "methylosinus", "micromonospora",
    "mycobacterium", "neisseria", "orientia", "parachlamydia",
    "paracidovorax", "pigmentiphaga", "planktothricoides", "planobispora",
    "proteus", "providencia", "pseudoalteromonas", "pseudomonas",
    "pseudonocardia", "rickettsia", "ruminococcus", "salmonella", "serratia",
    "shewanella", "shigella", "simkania", "staphylococcus",
    "stenotrophomonas", "streptococcus", "streptomyces", "synechocystis",
    "tannerella", "taylorella", "thauera", "thermoactinomyces",
    "thermosipho", "thermotoga", "thermus", "thomasclavelia", "veillonella",
    "verrucomicrobiota", "vibrio", "waddlia", "xanthomonas", "xenorhabdus",
    "yersinia",
}
ARCHAEA_GENERA = {
    "archaeoglobus", "methanocaldococcus", "methanococcus", "natronomonas",
    "pyrobaculum", "pyrococcus", "saccharolobus", "sulfolobus",
}
# Organism strings that name a prokaryote without a genus as first word.
PROKARYOTE_PHRASES = ("bacterium", "phytoplasma", "archaeon")

HUMAN = "Homo sapiens"


def pct(n, d):
    return 0.0 if d == 0 else 100.0 * n / d


def quartiles(s):
    return s.quantile(.25), s.median(), s.quantile(.75)


def expected_median_range(candidates, n_pairs, lengths, seed, reps=1000):
    """Where the median chain length of n_pairs SHOULD land, given how this
    tier draws its pairs.

    The right yardstick is not the whole chain pool. Tier 2, for instance,
    draws 95% of its candidates from human chains, which run longer than the
    pool average -- so a longer median is expected there, not a defect. This
    repeatedly draws n_pairs at random from the tier's own candidate list and
    reports the middle 95% of the medians that result. A tier landing inside
    that range is behaving exactly as its own sampling scheme predicts."""
    rng = random.Random(seed)
    meds = []
    for _ in range(reps):
        picks = rng.sample(candidates, n_pairs)
        vals = sorted(lengths[i] for pair in picks for i in pair)
        meds.append(statistics.median(vals))
    meds.sort()
    lo = meds[int(.025 * reps)]
    hi = meds[min(int(.975 * reps), reps - 1)]
    return lo, statistics.median(meds), hi


def classify(org):
    """Return 'virus', 'bacteria', 'archaea', 'human', or 'other'.
    'other' means eukaryote, unknown, or not an organism at all, and such
    chains are never used in Tier 1."""
    o = org.strip()
    low = o.lower()
    if low in NOT_AN_ORGANISM or o == "" or ";" in o:
        return "other"
    if any(w in low for w in VIRUS_WORDS) or low.startswith(VIRUS_EXACT_PREFIX):
        return "virus"
    genus = low.lstrip("[").split()[0].strip("[],")
    if genus in BACTERIA_GENERA:
        return "bacteria"
    if genus in ARCHAEA_GENERA:
        return "archaea"
    if any(p in low for p in PROKARYOTE_PHRASES):
        return "bacteria"
    if o == HUMAN:
        return "human"
    return "other"


# --------------------------------------------------------------- STEP A ----
def step_a():
    print("=" * 74)
    print("STEP A -- CHAIN POOL AND FORBIDDEN SET")
    print("=" * 74)

    ded = pd.read_csv(DEDUP_CSV, dtype=str).fillna("")
    print(f"loaded {len(ded)} de-duplicated positive pairs from {DEDUP_CSV.name}")

    # Split every pair into its two chains, remembering which side it was.
    frames = []
    for side in ("a", "b"):
        f = ded[["pdb_id", f"seq_{side}", f"name_{side}",
                 f"organism_{side}", f"cluster_30_{side}"]].copy()
        f.columns = ["pdb_id", "seq", "name", "organism", "cluster"]
        f["side"] = side
        frames.append(f)
    pool = pd.concat(frames, ignore_index=True)
    pool["length"] = pool["seq"].str.len()
    print(f"chains before de-duplication: {len(pool)}")

    pool = (pool.sort_values(["pdb_id", "side"], kind="mergesort")
                .drop_duplicates("seq", keep="first").reset_index(drop=True))
    print(f"unique chains (exact duplicate sequences dropped): {len(pool)}")

    # A chain with no cluster ID cannot be checked against the forbidden set,
    # so pairing it would produce a negative we cannot verify. Drop those.
    no_cluster = pool["cluster"] == ""
    if int(no_cluster.sum()):
        print(f"dropping {int(no_cluster.sum())} chain(s) with no 30% cluster ID "
              f"-- they cannot be checked against the forbidden set")
        pool = pool[~no_cluster].reset_index(drop=True)
    print(f"chain pool: {len(pool)} chains, "
          f"{pool['cluster'].nunique()} distinct clusters, "
          f"{pool['pdb_id'].nunique()} source entries")

    # --- forbidden set ---
    raw = pd.read_csv(RAW_CSV, dtype=str).fillna("")
    forbidden, skipped = set(), 0
    for ca, cb in zip(raw["cluster_30_a"], raw["cluster_30_b"]):
        if ca == "" or cb == "":
            skipped += 1
            continue
        forbidden.add(frozenset((ca, cb)))
    print(f"\nforbidden set built from all {len(raw)} raw positive rows")
    print(f"  rows skipped (a blank cluster, nothing to forbid): {skipped}")
    print(f"  FORBIDDEN SET SIZE: {len(forbidden)} distinct cluster pairs")
    n_self = sum(1 for f in forbidden if len(f) == 1)
    print(f"  of these, {n_self} are same-cluster pairs (a family bound to itself)")

    # --- positive control: prove the check actually fires ---
    # Random cross-domain pairs rarely hit the forbidden set, so a count of 0
    # later would be ambiguous. Test the mechanism directly on a pair we KNOW
    # is a real complex.
    known = raw[(raw["cluster_30_a"] != "") & (raw["cluster_30_b"] != "")].iloc[0]
    probe = frozenset((known["cluster_30_a"], known["cluster_30_b"]))
    hit = probe in forbidden
    print(f"\n  positive control: entry {known['pdb_id']} "
          f"({known['cluster_30_a']} + {known['cluster_30_b']}) "
          f"-> in forbidden set: {hit}")
    if not hit:
        sys.exit("FORBIDDEN-SET CHECK IS BROKEN: a known complex is not in it.")
    fake = frozenset(("__nosuch_a", "__nosuch_b"))
    print(f"  negative control: an invented cluster pair -> in forbidden set: "
          f"{fake in forbidden}")
    if fake in forbidden:
        sys.exit("FORBIDDEN-SET CHECK IS BROKEN: it matches everything.")

    # --- organism distribution ---
    counts = pool["organism"].value_counts()
    print(f"\nchain pool organism distribution: {len(counts)} distinct strings")
    print("top 50:")
    for i, (name, n) in enumerate(counts.head(50).items(), 1):
        print(f"  {i:>3}. {n:>5}  {name[:60]}")
    tail = int(counts.iloc[50:].sum()) if len(counts) > 50 else 0
    print(f"  (remaining {max(len(counts) - 50, 0)} organisms hold {tail} chains)")

    return pool, forbidden


# ------------------------------------------------- organism classification --
def report_classes(pool):
    """Classify every organism in the pool and print the result, so the
    prokaryote/virus list can be audited before anything is built on it."""
    print("\n" + "=" * 74)
    print("ORGANISM CLASSIFICATION (audit this before trusting Tier 1)")
    print("=" * 74)
    pool = pool.copy()
    pool["class"] = pool["organism"].map(classify)

    summary = pool["class"].value_counts()
    print("chains by class:")
    for k in ("human", "bacteria", "archaea", "virus", "other"):
        print(f"  {k:<10}{int(summary.get(k, 0)):>6}")

    for cls in ("bacteria", "archaea", "virus"):
        sub = pool[pool["class"] == cls]["organism"].value_counts()
        print(f"\n{cls.upper()}: {len(sub)} organisms, {int(sub.sum())} chains")
        for name, n in sub.items():
            print(f"  {n:>4}  {name[:64]}")

    other = pool[pool["class"] == "other"]["organism"].value_counts()
    print(f"\nNOT USED IN TIER 1 ('other': eukaryotes, synthetic, unknown): "
          f"{len(other)} organisms, {int(other.sum())} chains")
    print("  top 25 (check nothing prokaryotic or viral is hiding here):")
    for name, n in other.head(25).items():
        print(f"  {n:>4}  {name[:64]}")
    return pool


# ------------------------------------------------------------- pairing -----
class Pairer:
    """Greedy, seeded selection of pairs subject to every constraint.
    Counts each reason for rejection so the numbers can be reported."""

    def __init__(self, pool, forbidden, seed):
        self.pool = pool
        self.forbidden = forbidden
        self.rng = random.Random(seed)
        self.uses = {}            # pool index -> how many pairs use it
        self.chosen = set()       # unordered index pairs already taken
        self.rows = []

    def _reasons(self, i, j):
        a, b = self.pool.loc[i], self.pool.loc[j]
        if a["pdb_id"] == b["pdb_id"]:
            return "same_pdb"
        if a["cluster"] == b["cluster"]:
            return "same_cluster"
        if frozenset((a["cluster"], b["cluster"])) in self.forbidden:
            return "forbidden"
        if self.uses.get(i, 0) >= MAX_CHAIN_USES or self.uses.get(j, 0) >= MAX_CHAIN_USES:
            return "chain_reuse_cap"
        return None

    def check(self, i, j):
        """Why this pair is unusable, or None. Commits nothing."""
        if i == j:
            return "same_chain"
        if frozenset((i, j)) in self.chosen:
            return "duplicate"
        return self._reasons(i, j)

    def commit(self, i, j, tier):
        """Record a pair that check() has already cleared."""
        a, b = self.pool.loc[i], self.pool.loc[j]
        self.chosen.add(frozenset((i, j)))
        self.uses[i] = self.uses.get(i, 0) + 1
        self.uses[j] = self.uses.get(j, 0) + 1
        n = sum(1 for r in self.rows if r["tier"] == tier) + 1
        self.rows.append({
            "id": f"neg_t{tier}_{n:03d}", "tier": tier,
            "seq_a": a["seq"], "seq_b": b["seq"],
            "len_a": a["length"], "len_b": b["length"],
            "organism_a": a["organism"], "organism_b": b["organism"],
            "name_a": a["name"], "name_b": b["name"],
            "cluster_a": a["cluster"], "cluster_b": b["cluster"],
            "source_pdb_a": a["pdb_id"], "source_pdb_b": b["pdb_id"],
        })

    def try_take(self, i, j, tier):
        """check() then commit(). Returns the rejection reason, or None."""
        reason = self.check(i, j)
        if reason is None:
            self.commit(i, j, tier)
        return reason

    def run(self, candidates, n_wanted, tier, label):
        print(f"\n--- building {label}: want {n_wanted} pairs ---")
        print(f"candidate pairs enumerated: {len(candidates)}")

        # Scan every candidate once, to report how many are structurally
        # invalid regardless of the order sampling happens to visit them.
        counts = {"same_pdb": 0, "same_cluster": 0, "forbidden": 0}
        for i, j in candidates:
            a, b = self.pool.loc[i], self.pool.loc[j]
            if a["pdb_id"] == b["pdb_id"]:
                counts["same_pdb"] += 1
            elif a["cluster"] == b["cluster"]:
                counts["same_cluster"] += 1
            elif frozenset((a["cluster"], b["cluster"])) in self.forbidden:
                counts["forbidden"] += 1
        print("over the WHOLE candidate list:")
        print(f"  rejected, same source PDB entry : {counts['same_pdb']}")
        print(f"  rejected, same 30% cluster      : {counts['same_cluster']}"
              f"   (extra rule, see header)")
        print(f"  REJECTED BY FORBIDDEN SET       : {counts['forbidden']}"
              f"   ({100 * counts['forbidden'] / max(len(candidates), 1):.3f}% "
              f"of candidates)")
        if counts["forbidden"] == 0:
            print("  " + "!" * 66)
            print("  !! ZERO candidates hit the forbidden set.")
            print("  !! For this tier that may be genuine -- known complexes are")
            print("  !! mostly same-organism, so cross-domain pairs rarely match.")
            print("  !! The positive control in Step A proves the check itself")
            print("  !! fires on a real complex, so the mechanism works. Read")
            print("  !! this as 'no overlap', not as 'check disabled'.")
            print("  " + "!" * 66)

        order = list(candidates)
        self.rng.shuffle(order)
        taken, live = 0, {"same_pdb": 0, "same_cluster": 0,
                          "forbidden": 0, "chain_reuse_cap": 0, "duplicate": 0}
        for i, j in order:
            if taken >= n_wanted:
                break
            key = frozenset((i, j))
            if key in self.chosen:
                live["duplicate"] += 1
                continue
            reason = self._reasons(i, j)
            if reason:
                live[reason] += 1
                continue
            self.commit(i, j, tier)
            taken += 1

        print("during selection (candidates examined in random order):")
        for k, v in live.items():
            print(f"  skipped, {k:<16}: {v}")
        print(f"PAIRS BUILT: {taken} of {n_wanted} wanted")
        if taken < n_wanted:
            print("!" * 70)
            print(f"!! ONLY {taken} VALID PAIRS WERE POSSIBLE, {n_wanted} REQUESTED.")
            print("!! The definition was NOT relaxed to reach the target.")
            print("!" * 70)
        return taken


def tier_report(df, tier, label, pool_lengths, expected=None):
    sub = df[df["tier"] == tier]
    print(f"\n--- {label}: {len(sub)} pairs ---")
    if sub.empty:
        return
    lengths = pd.concat([sub["len_a"], sub["len_b"]])
    q1, med, q3 = quartiles(lengths)
    pq1, pmed, pq3 = quartiles(pool_lengths)
    print(f"chain length  median {med:.0f}  Q1 {q1:.0f}  Q3 {q3:.0f}  "
          f"(min {lengths.min():.0f}, max {lengths.max():.0f}, "
          f"n={len(lengths)} chains)")
    print(f"positives     median {POS_MEDIAN}  Q1 {POS_Q1}  Q3 {POS_Q3}"
          f"   <- the 1,021-pair positive set")
    print(f"difference    median {med - POS_MEDIAN:+.0f}  "
          f"Q1 {q1 - POS_Q1:+.0f}  Q3 {q3 - POS_Q3:+.0f}")
    # The honest reference is the chain pool these negatives were drawn from:
    # it holds the very same chains, so any gap against it is sampling noise,
    # not a built-in difference between positives and negatives.
    print(f"chain pool    median {pmed:.0f}  Q1 {pq1:.0f}  Q3 {pq3:.0f}"
          f"   <- what {len(lengths)} chains are drawn FROM")
    print(f"difference    median {med - pmed:+.0f}  "
          f"Q1 {q1 - pq1:+.0f}  Q3 {q3 - pq3:+.0f}")
    if expected:
        lo, mid, hi = expected
        print(f"expected      median {mid:.0f}  95% range {lo:.0f} to {hi:.0f}"
              f"   <- 1000 random draws of {len(sub)} pairs from this tier's "
              f"own candidates")
        if lo <= med <= hi:
            print(f"              -> median {med:.0f} is INSIDE that range: the "
                  f"gap against the positives is sampling noise at "
                  f"n={len(lengths)}, not a systematic length difference")
        else:
            print(f"              -> median {med:.0f} is OUTSIDE that range: "
                  f"the selected pairs are skewed by length relative to what "
                  f"this tier should produce; investigate before using these")
    orgs = pd.concat([sub["organism_a"], sub["organism_b"]]).value_counts()
    print("top 5 organisms (both chains pooled):")
    for name, n in orgs.head(5).items():
        print(f"  {n:>4}  {name[:60]}")
    print(f"  ({len(orgs)} distinct organisms in this tier)")


# --------------------------------------------------------------- STEP D ----
def length_bin(n):
    """Which positives-quartile stratum a chain length falls in (0-3)."""
    if n < BIN_EDGES[0]:
        return 0
    if n < BIN_EDGES[1]:
        return 1
    if n < BIN_EDGES[2]:
        return 2
    return 3


def pick_for_group(group, pool, pairer, deficits, tier, rng, rejects,
                   max_tries=400):
    """Choose one pair from a single organism's chains, preferring the pair
    that best fills the length strata still short of their target.

    This is the stratified part: the strata are chosen first and a pair is
    sought to fit them, rather than drawing pairs at random and throwing away
    the ones that do not fit."""
    bins = {i: length_bin(pool.at[i, "length"]) for i in group}
    by_bin = {b: [i for i in group if bins[i] == b] for b in range(4)}

    def value(b1, b2):
        # How much taking a (b1, b2) pair would reduce the shortfall.
        if b1 == b2:
            return max(deficits[b1], 0) + max(deficits[b1] - 1, 0)
        return max(deficits[b1], 0) + max(deficits[b2], 0)

    combos = sorted(((b1, b2) for b1 in range(4) for b2 in range(b1, 4)),
                    key=lambda bp: -value(*bp))
    for b1, b2 in combos:
        left, right = by_bin[b1], by_bin[b2]
        if not left or not right:
            continue
        if b1 == b2:
            cands = list(combinations(left, 2))
        else:
            cands = [(i, j) for i in left for j in right]
        if len(cands) > max_tries:
            cands = [(rng.choice(left), rng.choice(right))
                     for _ in range(max_tries)]
        rng.shuffle(cands)
        for i, j in cands:
            reason = pairer.try_take(i, j, tier)
            if reason is None:
                deficits[bins[i]] -= 1
                deficits[bins[j]] -= 1
                return i, j
            rejects[reason] = rejects.get(reason, 0) + 1
    return None


def step_d(pool, pairer, rng):
    print("\n" + "=" * 74)
    print("STEP D -- TIER 3: MATCHED NEGATIVES")
    print("=" * 74)

    # --- the two targets, stated before anything is sampled ---
    n_human_pairs = round(N_TIER3 * POS_HUMAN_PCT / 100)
    n_other_pairs = N_TIER3 - n_human_pairs
    per_bin = N_TIER3 * 2 / 4
    print(f"target 1, organism: {POS_HUMAN_PCT}% of positive chains are human")
    print(f"  -> {n_human_pairs} human pairs + {n_other_pairs} non-human pairs "
          f"= {2 * n_human_pairs}/{2 * N_TIER3} human chains "
          f"= {pct(2 * n_human_pairs, 2 * N_TIER3):.1f}%")
    print(f"target 2, length: strata cut at the positives' quartiles "
          f"{BIN_EDGES}, {per_bin:.0f} chains wanted in each of the 4 strata")

    # Organism composition of the positives, used as sampling weights so that
    # non-human organisms appear in proportion to their weight there.
    ded = pd.read_csv(DEDUP_CSV, dtype=str).fillna("")
    pos_orgs = pd.concat([ded["organism_a"], ded["organism_b"]]).value_counts()
    print(f"\npositives span {len(pos_orgs)} distinct organism strings")
    print(f"Tier 3 has {N_TIER3} pairs = {2 * N_TIER3} chains, and both chains "
          f"of a pair share an organism,")
    print(f"so AT MOST {N_TIER3} distinct organisms are reachable. "
          f"{POS_N_ORGANISMS} CANNOT BE MATCHED -- this is a hard limit of "
          f"{N_TIER3} pairs,")
    print("not a sampling choice. The organism FREQUENCIES are matched "
          "instead (weighted draw), and the human share is matched exactly.")

    groups = {}
    for org, idx in pool.groupby("organism").groups.items():
        if org.strip().lower() in NOT_AN_ORGANISM or org == "":
            continue
        if len(idx) >= 2:
            groups[org] = list(idx)
    human_group = groups.get(HUMAN, [])
    others = {o: g for o, g in groups.items() if o != HUMAN}
    print(f"\npool offers {len(others)} non-human organisms with 2+ chains "
          f"({sum(len(g) for g in others.values())} chains) "
          f"and {len(human_group)} human chains")

    # Most rare organisms contribute exactly two chains -- and those two are
    # the two halves of ONE complex, so they come from the same PDB entry and
    # may never be paired with each other. An organism that cannot yield a
    # single valid pair is removed before the draw rather than drawn and then
    # found wanting, which would leave the slot empty and the target missed.
    usable, unusable = {}, {}
    for org, g in others.items():
        why = {}
        for i, j in combinations(g, 2):
            reason = pairer.check(i, j)
            if reason is None:
                usable[org] = g
                break
            why[reason] = why.get(reason, 0) + 1
        else:
            unusable[org] = max(why, key=why.get) if why else "no_pair"
    print(f"  {len(usable)} can yield at least one valid pair; "
          f"{len(unusable)} cannot and are excluded from the draw")
    if unusable:
        tally = {}
        for reason in unusable.values():
            tally[reason] = tally.get(reason, 0) + 1
        for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
            note = (" (both chains are the two halves of one complex)"
                    if k == "same_pdb" else "")
            print(f"    {v:>4} excluded, every possible pair is {k}{note}")

    # Weighted draw of non-human organisms, without replacement.
    weighted = [(o, pos_orgs.get(o, 1)) for o in usable]
    in_pos = sum(1 for o, _ in weighted if o in pos_orgs.index)
    print(f"  {in_pos} of the usable ones appear in the positives and are "
          f"weighted by their chain count there; the rest get weight 1")
    if len(weighted) < n_other_pairs:
        print(f"!! only {len(weighted)} usable non-human organisms, "
              f"{n_other_pairs} slots wanted")

    deficits = {b: int(per_bin) for b in range(4)}
    rejects = {}
    chosen_orgs, missed_orgs = [], []
    remaining = list(weighted)
    slots = [HUMAN] * n_human_pairs
    while len(slots) < N_TIER3 and remaining:
        orgs = [o for o, _ in remaining]
        wts = [w for _, w in remaining]
        org = rng.choices(orgs, weights=wts, k=1)[0]
        remaining = [(o, w) for o, w in remaining if o != org]
        slots.append(org)
    rng.shuffle(slots)

    print(f"\nfilling {len(slots)} slots "
          f"({slots.count(HUMAN)} human, {len(slots) - slots.count(HUMAN)} "
          f"non-human)...")
    for org in slots:
        got = pick_for_group(groups[org], pool, pairer, deficits, 3, rng, rejects)
        if got is None:
            missed_orgs.append(org)
        else:
            chosen_orgs.append(org)

    print(f"pairs built: {len(chosen_orgs)} of {N_TIER3}")
    if rejects:
        print("candidate pairs rejected while filling slots:")
        for k, v in sorted(rejects.items()):
            print(f"  {k:<18}: {v}")
    else:
        print("no candidate pairs were rejected while filling slots")
    if missed_orgs:
        print(f"!! {len(missed_orgs)} organism slot(s) yielded NO valid pair "
              f"and were left unfilled: {', '.join(missed_orgs[:8])}")
        print("!! The organism target was NOT silently replaced by a random "
              "draw; these slots are simply missing.")

    # --- did it work? achieved vs target, printed side by side ---
    t3 = pd.DataFrame([r for r in pairer.rows if r["tier"] == 3])
    if t3.empty:
        return t3
    lengths = pd.concat([t3["len_a"], t3["len_b"]])
    q1, med, q3 = quartiles(lengths)
    print("\nACHIEVED vs POSITIVES")
    print(f"{'':<16}{'median':>9}{'Q1':>8}{'Q3':>8}{'min':>7}{'max':>7}")
    print(f"{'positives':<16}{POS_MEDIAN:>9}{POS_Q1:>8}{POS_Q3:>8}"
          f"{POS_MIN:>7}{POS_MAX:>7}")
    print(f"{'tier 3':<16}{med:>9.0f}{q1:>8.0f}{q3:>8.0f}"
          f"{lengths.min():>7.0f}{lengths.max():>7.0f}")
    print(f"{'difference':<16}{med - POS_MEDIAN:>+9.0f}{q1 - POS_Q1:>+8.0f}"
          f"{q3 - POS_Q3:>+8.0f}")

    print("\nlength strata (target 20 chains each):")
    got_bins = [length_bin(v) for v in lengths]
    for b in range(4):
        n = got_bins.count(b)
        print(f"  {BIN_LABELS[b]:<12} got {n:>3}  target {int(per_bin):>3}  "
              f"({n - int(per_bin):+d})")

    t3_orgs = pd.concat([t3["organism_a"], t3["organism_b"]])
    n_human = int((t3_orgs == HUMAN).sum())
    print(f"\norganism composition:")
    print(f"  human chains   got {n_human}/{len(t3_orgs)} = "
          f"{pct(n_human, len(t3_orgs)):.1f}%   target {POS_HUMAN_PCT}%")
    print(f"  distinct orgs  got {t3_orgs.nunique()}   "
          f"positives {POS_N_ORGANISMS}   "
          f"(ceiling for {len(t3)} pairs is {len(t3)}; see note above)")
    print("  organisms used:")
    for name, n in t3_orgs.value_counts().items():
        print(f"    {n:>3}  {name[:60]}")
    return t3


# --------------------------------------------------------------- STEP E ----
def step_e(pool, pairer, rng):
    print("\n" + "=" * 74)
    print("STEP E -- TIER 4: CHAIN SWAPS")
    print("=" * 74)
    pos = pd.read_csv(POS_FINAL_CSV, dtype=str).fillna("")
    print(f"loaded {len(pos)} final positive pairs from {POS_FINAL_CSV.name}")

    # Map each positive chain back to its pool row, by sequence.
    seq_to_idx = {s: i for i, s in pool["seq"].items()}
    rows, unmapped = [], 0
    for _, r in pos.iterrows():
        ia, ib = seq_to_idx.get(r["seq_a"]), seq_to_idx.get(r["seq_b"])
        if ia is None or ib is None:
            unmapped += 1
            continue
        rows.append((ia, ib))
    print(f"positive pairs usable for swapping: {len(rows)} "
          f"({unmapped} skipped: a chain is not in the pool, so it has no "
          f"cluster ID and cannot be checked)")

    # Score every possible swap. B and D are the chains that trade places, so
    # the swap changes least when B and D are alike.
    def org_penalty(x, y):
        ox, oy = pool.at[x, "organism"], pool.at[y, "organism"]
        if ox == oy:
            return 0
        if pool.at[x, "class"] == pool.at[y, "class"] != "other":
            return 1
        return 2

    cands = []
    for (ia, ib), (ic, idx_) in combinations(rows, 2):
        pen = org_penalty(ib, idx_)
        dl = abs(pool.at[ib, "length"] - pool.at[idx_, "length"])
        cands.append((pen, dl, rng.random(), ia, ib, ic, idx_))
    cands.sort()
    print(f"possible swaps between two positive pairs: {len(cands)}")
    same_org = sum(1 for c in cands if c[0] == 0)
    same_class = sum(1 for c in cands if c[0] == 1)
    print(f"  substituted partners share an organism exactly: {same_org}")
    print(f"  share only a domain of life:                    {same_class}")
    print("  (swaps are tried best-match first: same organism, then smallest "
          "length difference)")

    n_swaps = N_TIER4 // 2
    rejects, taken = {}, 0
    for pen, dl, _, ia, ib, ic, id_ in cands:
        if taken >= n_swaps:
            break
        # A-D and C-B must BOTH be usable, or the swap is not taken at all.
        r1 = pairer.check(ia, id_)
        r2 = pairer.check(ic, ib)
        if r1 or r2:
            for r in (r1, r2):
                if r:
                    rejects[r] = rejects.get(r, 0) + 1
            continue
        pairer.commit(ia, id_, 4)
        pairer.commit(ic, ib, 4)
        taken += 1
    print(f"\nswaps taken: {taken} of {n_swaps} wanted "
          f"-> {2 * taken} pairs")
    print("swap halves rejected, by reason:")
    if rejects:
        for k, v in sorted(rejects.items()):
            print(f"  {k:<18}: {v}")
    else:
        print("  none")
    if rejects.get("forbidden", 0) == 0:
        print("  note: no swap was blocked by the forbidden set. The Step A "
              "controls show the check works;")
        print("  swapped partners are simply rarely a known complex.")
    else:
        print(f"  the forbidden set blocked {rejects['forbidden']} swap halves "
              f"-- real complexes recreated by accident")

    t4 = pd.DataFrame([r for r in pairer.rows if r["tier"] == 4])
    if not t4.empty:
        d_org = sum(1 for _, r in t4.iterrows()
                    if r["organism_a"] == r["organism_b"])
        dl = (t4["len_a"] - t4["len_b"]).abs()
        pdl = (pos["seq_a"].str.len() - pos["seq_b"].str.len()).abs()
        p_org = int((pos["organism_a"] == pos["organism_b"]).sum())
        print(f"\nresulting pairs: {len(t4)}")
        print(f"  both chains same organism: {d_org}/{len(t4)} = "
              f"{pct(d_org, len(t4)):.0f}%   "
              f"(positives: {p_org}/{len(pos)} = {pct(p_org, len(pos)):.0f}%)")
        print(f"  |len_a - len_b| median {dl.median():.0f} "
              f"(Q1 {dl.quantile(.25):.0f}, Q3 {dl.quantile(.75):.0f})   "
              f"(positives: median {pdl.median():.0f}, "
              f"Q1 {pdl.quantile(.25):.0f}, Q3 {pdl.quantile(.75):.0f})")
    return t4


# --------------------------------------------------------------- STEP F ----
def assemble(pairer):
    """Positives + negatives in one file, with reconstructable ids."""
    pos = pd.read_csv(POS_FINAL_CSV, dtype=str).fillna("")
    cols = ["id", "label", "tier", "seq_a", "seq_b", "len_a", "len_b",
            "organism_a", "organism_b", "name_a", "name_b"]

    p = pd.DataFrame({
        "label": 1, "tier": 0,
        "seq_a": pos["seq_a"], "seq_b": pos["seq_b"],
        "len_a": pos["seq_a"].str.len(), "len_b": pos["seq_b"].str.len(),
        "organism_a": pos["organism_a"], "organism_b": pos["organism_b"],
        "name_a": pos["name_a"], "name_b": pos["name_b"],
    })
    p["id"] = [f"1_0_{i:03d}" for i in range(1, len(p) + 1)]

    neg = pd.DataFrame(pairer.rows)
    neg["label"] = 0
    neg["id"] = [f"0_{t}_{i:03d}" for t, i in
                 zip(neg["tier"], neg.groupby("tier").cumcount() + 1)]

    out = pd.concat([p[cols], neg[cols]], ignore_index=True)
    PAIRS_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PAIRS_CSV, index=False)
    print(f"\nwrote {PAIRS_CSV} ({len(out)} rows)")
    print(f"  id format {{label}}_{{tier}}_{{index}}, e.g. {out['id'].iloc[0]} "
          f"and {out['id'].iloc[-1]}")
    dup = int(out["id"].duplicated().sum())
    print(f"  duplicate ids: {dup}" + ("  <- BUG" if dup else "  (good)"))
    return out


def group_frames(pairs):
    """(label, DataFrame) for the positives and each negative tier, in order."""
    out = [("Positives", pairs[pairs["label"] == 1])]
    for t in (1, 2, 3, 4):
        out.append((f"Tier {t}", pairs[(pairs["label"] == 0)
                                       & (pairs["tier"] == t)]))
    return out


def final_table(pairs):
    print("\n" + "=" * 74)
    print("FINAL TABLE")
    print("=" * 74)
    hdr = (f"{'group':<12}{'n':>5}{'median':>8}{'Q1':>7}{'Q3':>7}"
           f"{'% human':>9}{'organisms':>11}")
    print(hdr)
    print("-" * len(hdr))
    for name, sub in group_frames(pairs):
        if sub.empty:
            continue
        lengths = pd.concat([sub["len_a"], sub["len_b"]]).astype(int)
        orgs = pd.concat([sub["organism_a"], sub["organism_b"]])
        q1, med, q3 = quartiles(lengths)
        print(f"{name:<12}{len(sub):>5}{med:>8.0f}{q1:>7.0f}{q3:>7.0f}"
              f"{pct(int((orgs == HUMAN).sum()), len(orgs)):>8.1f}%"
              f"{orgs.nunique():>11}")


def make_figure(pairs):
    groups = [(n, s) for n, s in group_frames(pairs) if not s.empty]
    names = [n for n, _ in groups]
    lengths = [pd.concat([s["len_a"], s["len_b"]]).astype(int).tolist()
               for _, s in groups]
    colors = [GREY] + PALETTE[:len(groups) - 1]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    # --- panel 1: length distribution per tier, positives overlaid ---
    ax = axes[0]
    pos_len = lengths[0]
    pq1, pmed, pq3 = (pd.Series(pos_len).quantile(.25),
                      pd.Series(pos_len).median(),
                      pd.Series(pos_len).quantile(.75))
    ax.axhspan(pq1, pq3, color=GREY, alpha=.16, zorder=0)
    ax.axhline(pmed, color=TEXT_2, ls="--", lw=1.4, zorder=1)
    bp = ax.boxplot(lengths, patch_artist=True, widths=.6, showfliers=False,
                    medianprops=dict(color=TEXT_1, lw=2),
                    whiskerprops=dict(color=TEXT_2, lw=1.2),
                    capprops=dict(color=TEXT_2, lw=1.2),
                    boxprops=dict(lw=0))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("white")
        patch.set_linewidth(2)       # 2px surface gap between adjacent fills
    for i, vals in enumerate(lengths, 1):
        m = pd.Series(vals).median()
        ax.text(i, max(vals) + 12, f"{m:.0f}", ha="center", fontsize=9,
                color=TEXT_1, fontweight="bold")
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(names, fontsize=9, color=TEXT_1)
    ax.set_ylabel("chain length (residues)", color=TEXT_2)
    ax.set_title(f"Chain length by tier\ngrey band = positives Q1-Q3, "
                 f"dashed = positives median {pmed:.0f}",
                 fontsize=11, color=TEXT_1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=.8)
    ax.set_axisbelow(True)

    # --- panel 2: organism composition per tier ---
    ax = axes[1]
    allorg = pd.concat([pd.concat([s["organism_a"], s["organism_b"]])
                        for _, s in groups])
    top = list(allorg.value_counts().head(6).index)
    cats = top + ["Other"]
    ax.set_xlim(0, 100)
    for row, (name, sub) in enumerate(groups):
        orgs = pd.concat([sub["organism_a"], sub["organism_b"]])
        left = 0.0
        for k, cat in enumerate(cats):
            share = (pct(int((orgs == cat).sum()), len(orgs)) if cat != "Other"
                     else pct(int((~orgs.isin(top)).sum()), len(orgs)))
            if share <= 0:
                continue
            ax.barh(row, share, left=left, height=.62,
                    color=STACK_PALETTE[k % len(STACK_PALETTE)],
                    edgecolor="white", linewidth=2)
            if share >= 9:
                ax.text(left + share / 2, row, f"{share:.0f}%", ha="center",
                        va="center", fontsize=8, color="white",
                        fontweight="bold")
            left += share
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(names, fontsize=9, color=TEXT_1)
    ax.invert_yaxis()
    ax.set_xlabel("% of chains", color=TEXT_2)
    ax.set_title("Organism composition by tier", fontsize=11, color=TEXT_1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1,
                             color=STACK_PALETTE[k % len(STACK_PALETTE)])
               for k in range(len(cats))]
    ax.legend(handles, [c[:26] for c in cats], fontsize=7.5, frameon=False,
              loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)

    # --- panel 3: n per tier, as text ---
    ax = axes[2]
    ax.axis("off")
    ax.set_title("What each tier is", fontsize=11, color=TEXT_1)
    blurb = {
        "Positives": "real complexes (PDB)",
        "Tier 1": "cross-domain, random",
        "Tier 2": "same organism, random",
        "Tier 3": "same organism, matched",
        "Tier 4": "chain swaps (hardest)",
    }
    y = .93
    ax.text(.02, y, f"{'group':<11}{'n':>4}  description", fontsize=9.5,
            family="monospace", color=TEXT_2, transform=ax.transAxes)
    y -= .07
    for (name, sub), c in zip(groups, colors):
        ax.add_patch(plt.Rectangle((.02, y - .012), .022, .030, color=c,
                                   transform=ax.transAxes, clip_on=False))
        ax.text(.055, y, f"{name:<9}{len(sub):>4}  {blurb.get(name, '')}",
                fontsize=9.5, family="monospace", color=TEXT_1,
                transform=ax.transAxes)
        y -= .075
    y -= .04
    ax.text(.02, y, f"total {len(pairs)} pairs  "
                    f"({int((pairs['label'] == 1).sum())} positive, "
                    f"{int((pairs['label'] == 0).sum())} negative)",
            fontsize=9.5, family="monospace", color=TEXT_2,
            transform=ax.transAxes)
    y -= .09
    for line in ("Tier 2 is left uncontrolled on purpose:",
                 "it is what published benchmarks use.",
                 "Tier 3 carries the length and organism",
                 "controls instead.",
                 "",
                 "Seed " + str(RANDOM_SEED) + ". Chains reused in at most",
                 str(MAX_CHAIN_USES) + " negative pairs."):
        ax.text(.02, y, line, fontsize=8.5, color=TEXT_2,
                transform=ax.transAxes)
        y -= .055

    fig.suptitle("Figure 2 -- negative tiers against the positive set",
                 fontsize=13, color=TEXT_1, y=1.0)
    fig.tight_layout()
    FIG2_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2_PNG, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {FIG2_PNG}")


def main():
    for p in (DEDUP_CSV, RAW_CSV):
        if not p.exists():
            sys.exit(f"missing {p} -- run the earlier scripts first")

    print(f"RANDOM SEED: {RANDOM_SEED}\n")
    pool, forbidden = step_a()
    pool = report_classes(pool)

    pairer = Pairer(pool, forbidden, RANDOM_SEED)

    # ---- STEP B: Tier 1, human x (bacteria | archaea | virus) ----
    print("\n" + "=" * 74)
    print("STEP B -- TIER 1: DIFFERENT DOMAINS OF LIFE")
    print("=" * 74)
    human = pool.index[pool["class"] == "human"].tolist()
    nonhuman = pool.index[pool["class"].isin(("bacteria", "archaea", "virus"))].tolist()
    print(f"{len(human)} human chains x {len(nonhuman)} "
          f"bacterial/archaeal/viral chains")
    if not human or not nonhuman:
        sys.exit("Tier 1 impossible: one side of the pairing is empty.")
    cands_t1 = [(i, j) for i in human for j in nonhuman]
    n1 = pairer.run(cands_t1, N_TIER1, 1, "TIER 1 (cross-domain)")

    # ---- STEP C: Tier 2, same organism ----
    print("\n" + "=" * 74)
    print("STEP C -- TIER 2: SAME ORGANISM, RANDOM")
    print("=" * 74)
    usable = pool[~pool["organism"].str.lower().isin(NOT_AN_ORGANISM)
                  & (pool["organism"] != "")]
    groups = {org: idx.tolist()
              for org, idx in usable.groupby("organism").groups.items()
              if len(idx) >= 2}
    print(f"{len(groups)} organisms have 2+ chains "
          f"({sum(len(v) for v in groups.values())} chains in total)")
    big = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:5]
    print("largest: " + ", ".join(f"{k} ({len(v)})" for k, v in big))
    cands_t2 = [pair for idx in groups.values() for pair in combinations(idx, 2)]
    n2 = pairer.run(cands_t2, N_TIER2, 2, "TIER 2 (same organism)")

    # ---- tiers 1 and 2 to disk ----
    out = pd.DataFrame(pairer.rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print("\n" + "=" * 74)
    print("TIER 1 AND TIER 2 RESULTS")
    print("=" * 74)
    print(f"wrote {OUT_CSV} ({len(out)} pairs: {n1} tier 1, {n2} tier 2)")

    lengths = pool["length"].to_dict()
    tier_report(out, 1, "TIER 1 (cross-domain)", pool["length"],
                expected_median_range(cands_t1, n1, lengths, RANDOM_SEED + 1))
    tier_report(out, 2, "TIER 2 (same organism)", pool["length"],
                expected_median_range(cands_t2, n2, lengths, RANDOM_SEED + 2))

    # ---- steps D and E ----
    step_d(pool, pairer, pairer.rng)
    step_e(pool, pairer, pairer.rng)

    t34 = pd.DataFrame([r for r in pairer.rows if r["tier"] in (3, 4)])
    t34.to_csv(OUT34_CSV, index=False)
    print(f"\nwrote {OUT34_CSV} ({len(t34)} pairs) -- same columns as "
          f"{OUT_CSV.name}, so tiers 3 and 4 keep their cluster IDs and "
          f"source entries too")

    # ---- step F ----
    print("\n" + "=" * 74)
    print("STEP F -- ASSEMBLE")
    print("=" * 74)
    pairs = assemble(pairer)
    make_figure(pairs)
    final_table(pairs)

    # ---- chain reuse ----
    print("\n--- chain reuse across ALL FOUR tiers (cap is "
          f"{MAX_CHAIN_USES} pairs per chain) ---")
    used = pd.Series(list(pairer.uses.values()))
    print(f"distinct chains used: {len(used)} "
          f"(of {len(pool)} in the pool)")
    for times, n in used.value_counts().sort_index().items():
        print(f"  used in {times} pair(s): {n} chains")
    print(f"total chain slots: {int(used.sum())} "
          f"(= 2 x {len(pairer.rows)} negative pairs)")
    if used.max() > MAX_CHAIN_USES:
        sys.exit(f"BUG: a chain was used {used.max()} times, cap is {MAX_CHAIN_USES}")
    print(f"max uses observed: {int(used.max())} -- within the cap")

    print("\nDone: four negative tiers built and assembled with the "
          "positives into data/final/pairs.csv.")


if __name__ == "__main__":
    main()
