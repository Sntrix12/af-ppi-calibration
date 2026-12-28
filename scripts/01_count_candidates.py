#!/usr/bin/env python3
"""
01_count_candidates.py - how many PDB entries does the positives query match?

Reads scripts/query_positives.json, asks the RCSB search API how many entries
match it, and prints that number with the conditions that produced it.  It
downloads nothing and writes nothing: it is a cheap check to run before
02_fetch_pairs.py, which does the same count as its Step A and then goes on to
page through every hit.

Why it exists: the candidate count is quoted in NOTES.md and docs/DESIGN.md
(6,530 before the explicit X-ray condition, 6,529 after), and a number in a
lab notebook should be reproducible by one command.

Usage:
    python3 scripts/01_count_candidates.py
    python3 scripts/01_count_candidates.py --query path/to/other_query.json

Standard library only.
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUERY = ROOT / "scripts" / "query_positives.json"
SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"


def conditions(node):
    """Yield (attribute, operator, value) for every terminal in the query."""
    if node.get("type") == "terminal":
        p = node["parameters"]
        yield p["attribute"], p["operator"], p.get("value")
    for child in node.get("nodes", []):
        yield from conditions(child)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--query", type=Path, default=QUERY,
                    help=f"query JSON (default {QUERY})")
    args = ap.parse_args()

    query = json.loads(args.query.read_text())

    # return_counts asks for the total on its own.  It must NOT be combined
    # with "paginate": RCSB rejects that pair with HTTP 400 ("conflicting
    # request options"), so any paginate key is dropped.
    query = dict(query)
    opts = {k: v for k, v in query.get("request_options", {}).items()
            if k != "paginate"}
    opts["return_counts"] = True
    query["request_options"] = opts
    url = SEARCH_URL + "?json=" + urllib.parse.quote(json.dumps(query))
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read())
    except Exception as e:
        sys.exit(f"RCSB request failed: {type(e).__name__}: {e}")

    if "total_count" not in out:
        sys.exit(f"RCSB reply has no total_count: {str(out)[:200]}")

    print(f"query: {args.query}")
    print("conditions:")
    for attr, op, val in conditions(json.loads(args.query.read_text())["query"]):
        print(f"  {attr:<50} {op:<14} {val}")
    print(f"\ncandidate entries: {out['total_count']:,}")


if __name__ == "__main__":
    main()
