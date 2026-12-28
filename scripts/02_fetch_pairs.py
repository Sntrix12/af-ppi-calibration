#!/usr/bin/env python3
# =============================================================================
# 02_fetch_pairs.py  --  collect the POSITIVE set of protein-protein pairs
# =============================================================================
#
# WHAT THIS BENCHMARK IS DOING
#   We want to test whether AlphaFold's confidence score (ipTM) can tell real
#   protein-protein interactions apart from pairs that do not interact. For the
#   "real interactions" side we use experimentally solved structures from the
#   Protein Data Bank (PDB), where two different proteins were crystallised
#   (or otherwise imaged) stuck together. This script collects those.
#
# THE RCSB API IN PLAIN ENGLISH
#   The PDB is run by an organisation called RCSB, and it offers two web APIs:
#
#   1. SEARCH API (https://search.rcsb.org/rcsbsearch/v2/query)
#      Think of it as a filter box. You POST it a JSON description of what you
#      want ("released after 2021-09-30, resolution <= 3.5 A, exactly two
#      protein entities, each <= 350 residues") and it answers with a list of
#      4-character entry IDs such as "7XYZ". It does NOT return sequences or
#      names, just IDs. Results come in pages, so we ask for 100 at a time
#      ("paginate": start=0, rows=100; then start=100; ...) until a page comes
#      back with fewer rows than we asked for, which means we reached the end.
#
#   2. DATA API, GraphQL flavour (https://data.rcsb.org/graphql)
#      Once you have IDs, this is how you ask "tell me about these entries".
#      GraphQL means you write out exactly which fields you want and get back
#      exactly those. You can ask about many entries in one request, so we send
#      50 IDs per request instead of 6,500 separate requests.
#
#   Vocabulary: an ENTRY is one PDB deposit (one ID). An ENTITY is one distinct
#   molecule inside it (chains A and B of a homodimer are the same entity; an
#   entry with two different proteins has two entities).
#
# THE TWO STEPS
#   STEP A: run the saved search (scripts/query_positives.json, unchanged
#           filters) and save the entry IDs to data/interim/positive_ids.txt.
#           If that file already exists we skip the search and reuse it, so
#           re-running is cheap and the ID list stays fixed.
#   STEP B: look up each entry's release date, resolution, and for BOTH protein
#           entities the sequence, length, molecule name and source organism.
#           Output: data/interim/positives_raw.csv (one row per entry).
#
# SAFETY PROPERTIES
#   - Nothing is silently dropped. An entry that errors, is missing from the
#     response, or has an unexpected shape (e.g. not exactly 2 protein
#     entities, or a sequence whose length disagrees with the reported length)
#     is written to data/interim/fetch_failures.csv with a reason, and the
#     count is printed at the end.
#   - Resume-safe: if positives_raw.csv exists, entries already in it are
#     skipped, so an interrupted run picks up where it left off. Entries listed
#     in the failures file are retried on the next run (the failures file is
#     rewritten each run).
#   - Polite: 0.2 s pause between HTTP requests.
#   - Entities are ordered by entity ID, so "a" is the lower-numbered entity.
#     This order is arbitrary; it carries no meaning about which is the
#     receptor or ligand.
#   - cluster_30_a / cluster_30_b hold RCSB's group_id for the entity's
#     sequence-identity cluster at 30% identity (e.g. "114_30"). Entities in
#     the same cluster are similar proteins. Blank means RCSB has not
#     clustered that entity; this is not a failure, and the number of rows with
#     a blank is printed at the end.
#   - If an entity has several source organisms, they are joined with "; ".
#     If RCSB lists none, the cell is left blank (that is not a failure).
#
# Only the standard library plus pandas are used.
# =============================================================================

import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QUERY_FILE = ROOT / "scripts" / "query_positives.json"
IDS_FILE = ROOT / "data" / "interim" / "positive_ids.txt"
RAW_CSV = ROOT / "data" / "interim" / "positives_raw.csv"
FAIL_CSV = ROOT / "data" / "interim" / "fetch_failures.csv"

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"

PAGE_ROWS = 100
BATCH_SIZE = 50
SLEEP_S = 0.2
MAX_TRIES = 3
PROGRESS_EVERY = 10  # batches

COLUMNS = [
    "pdb_id", "release_date", "resolution",
    "seq_a", "len_a", "name_a", "organism_a",
    "seq_b", "len_b", "name_b", "organism_b",
    "cluster_30_a", "cluster_30_b",
]

# Every field below was checked against the live schema via GraphQL
# introspection (CoreEntry, RcsbAccessionInfo, RcsbEntryInfo,
# RcsbEntryInfoDiffrnResolutionHigh, CorePolymerEntity, EntityPoly,
# RcsbPolymerEntity, RcsbEntitySourceOrganism): all exist.
GRAPHQL_QUERY = """
query ($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    rcsb_entry_info { diffrn_resolution_high { value } }
    polymer_entities {
      rcsb_id
      entity_poly {
        rcsb_entity_polymer_type
        pdbx_seq_one_letter_code_can
        rcsb_sample_sequence_length
      }
      rcsb_polymer_entity { pdbx_description }
      rcsb_entity_source_organism { scientific_name }
      rcsb_polymer_entity_group_membership {
        group_id
        aggregation_method
        similarity_cutoff
      }
    }
  }
}
"""


def post_json(url, payload):
    """POST JSON, return (parsed_json_or_None). Retries transient errors.
    HTTP 204 (search API's 'no results') returns None. Always sleeps first."""
    body = json.dumps(payload).encode()
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        time.sleep(SLEEP_S)
        req = urllib.request.Request(
            url, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status == 204:
                    return None
                return json.load(resp)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300]!r}"
            if e.code < 500 and e.code != 429:
                break  # client error: retrying will not help
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 ** attempt)
    raise RuntimeError(last)


# ---------------------------------------------------------------- STEP A ----
def step_a():
    if IDS_FILE.exists():
        ids = [l.strip() for l in IDS_FILE.read_text().splitlines() if l.strip()]
        print(f"Step A skipped: {IDS_FILE.name} exists ({len(ids)} IDs).")
        return ids

    query = json.loads(QUERY_FILE.read_text())
    opts = query["request_options"]
    opts.pop("return_counts", None)  # swap counting for pagination
    # A fixed sort keeps pages from overlapping or skipping between requests.
    # (Ordering only; it does not change which entries match.)
    opts["sort"] = [{"sort_by": "rcsb_entry_container_identifiers.entry_id",
                     "direction": "asc"}]

    ids, start, total = [], 0, None
    while True:
        opts["paginate"] = {"start": start, "rows": PAGE_ROWS}
        res = post_json(SEARCH_URL, query)
        if res is None:
            break
        total = res.get("total_count", total)
        page = [r["identifier"] for r in res.get("result_set", [])]
        ids.extend(page)
        if len(page) < PAGE_ROWS:
            break
        start += PAGE_ROWS

    if len(set(ids)) != len(ids):
        sys.exit(f"Step A: duplicate IDs returned ({len(ids)} vs {len(set(ids))} unique).")
    if total is not None and total != len(ids):
        sys.exit(f"Step A: API total_count={total} but collected {len(ids)}. Not writing.")
    IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    IDS_FILE.write_text("\n".join(ids) + "\n")
    print(f"Step A done: {len(ids)} IDs written to {IDS_FILE}")
    return ids


# ---------------------------------------------------------------- STEP B ----
def parse_entry(e):
    """Turn one GraphQL entry into a CSV row dict. Raises ValueError with a
    reason if the shape is not what we expect."""
    ents = e.get("polymer_entities") or []
    prot = [x for x in ents
            if (x.get("entity_poly") or {}).get("rcsb_entity_polymer_type") == "Protein"]
    if len(prot) != 2:
        raise ValueError(f"expected 2 protein entities, found {len(prot)}")
    prot.sort(key=lambda x: x["rcsb_id"])

    row = {"pdb_id": e["rcsb_id"]}
    row["release_date"] = ((e.get("rcsb_accession_info") or {})
                           .get("initial_release_date") or "")[:10]
    res = ((e.get("rcsb_entry_info") or {}).get("diffrn_resolution_high") or {}).get("value")
    row["resolution"] = "" if res is None else res

    for tag, ent in zip("ab", prot):
        poly = ent["entity_poly"]
        seq = poly.get("pdbx_seq_one_letter_code_can")
        length = poly.get("rcsb_sample_sequence_length")
        if not seq:
            raise ValueError(f"entity {ent['rcsb_id']}: missing sequence")
        seq = seq.replace("\n", "").strip()
        if length != len(seq):
            raise ValueError(f"entity {ent['rcsb_id']}: reported length {length} "
                             f"!= len(sequence) {len(seq)}")
        name = (ent.get("rcsb_polymer_entity") or {}).get("pdbx_description") or ""
        orgs = [o.get("scientific_name") for o in (ent.get("rcsb_entity_source_organism") or [])]
        row[f"seq_{tag}"] = seq
        row[f"len_{tag}"] = length
        row[f"name_{tag}"] = name
        row[f"organism_{tag}"] = "; ".join(dict.fromkeys(o for o in orgs if o))
        # Sequence-identity cluster at 30%: the group_id looks like "114_30".
        # Blank if RCSB has not clustered this entity (not a failure).
        groups = [g["group_id"]
                  for g in (ent.get("rcsb_polymer_entity_group_membership") or [])
                  if g.get("aggregation_method") == "sequence_identity"
                  and g.get("similarity_cutoff") == 30]
        if len(groups) > 1:
            raise ValueError(f"entity {ent['rcsb_id']}: {len(groups)} "
                             f"30% sequence_identity groups")
        row[f"cluster_30_{tag}"] = groups[0] if groups else ""
    return row


def step_b(ids):
    done = set()
    if RAW_CSV.exists():
        done = set(pd.read_csv(RAW_CSV, usecols=["pdb_id"], dtype=str)["pdb_id"])
        print(f"Resuming: {len(done)} entries already in {RAW_CSV.name}.")
    todo = [i for i in ids if i not in done]
    print(f"Step B: {len(todo)} entries to fetch.")

    new_file = not RAW_CSV.exists()
    n_ok = n_fail = 0
    batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]

    with open(RAW_CSV, "a", newline="") as fo, open(FAIL_CSV, "w", newline="") as ff:
        out = csv.DictWriter(fo, fieldnames=COLUMNS)
        fails = csv.writer(ff)
        fails.writerow(["pdb_id", "reason"])
        if new_file:
            out.writeheader()

        def fail(pid, reason):
            nonlocal n_fail
            fails.writerow([pid, reason])
            ff.flush()
            n_fail += 1

        for bi, batch in enumerate(batches, 1):
            try:
                res = post_json(GRAPHQL_URL, {"query": GRAPHQL_QUERY,
                                              "variables": {"ids": batch}})
                if "data" not in res or res["data"] is None:
                    raise RuntimeError(f"no data in response: {str(res.get('errors'))[:300]}")
                entries = res["data"].get("entries")
                if not isinstance(entries, list):
                    raise RuntimeError("'entries' missing or not a list")
            except Exception as ex:
                for pid in batch:
                    fail(pid, f"batch request failed: {ex}")
                continue

            by_id = {e["rcsb_id"].upper(): e for e in entries if e and e.get("rcsb_id")}
            for pid in batch:
                e = by_id.get(pid.upper())
                if e is None:
                    fail(pid, "not returned by GraphQL")
                    continue
                try:
                    out.writerow(parse_entry(e))
                    n_ok += 1
                except (ValueError, KeyError, TypeError) as ex:
                    fail(pid, f"unexpected shape: {ex!r}")
            fo.flush()

            if bi % PROGRESS_EVERY == 0 or bi == len(batches):
                print(f"  batch {bi}/{len(batches)}: {n_ok} written, {n_fail} failed")

    return n_ok, n_fail


def main():
    ids = step_a()
    n_ok, n_fail = step_b(ids)
    total_rows = len(pd.read_csv(RAW_CSV, usecols=["pdb_id"])) if RAW_CSV.exists() else 0
    print(f"\nDone. This run: {n_ok} written, {n_fail} FAILED. "
          f"positives_raw.csv now has {total_rows} rows (of {len(ids)} IDs).")
    if RAW_CSV.exists():
        raw = pd.read_csv(RAW_CSV, usecols=["cluster_30_a", "cluster_30_b"])
        print(f"Rows with a blank cluster ID: "
              f"{int(raw.isna().any(axis=1).sum())} "
              f"(a: {int(raw.cluster_30_a.isna().sum())}, "
              f"b: {int(raw.cluster_30_b.isna().sum())})")
    if n_fail:
        print(f"See {FAIL_CSV} for reasons.")


if __name__ == "__main__":
    main()
