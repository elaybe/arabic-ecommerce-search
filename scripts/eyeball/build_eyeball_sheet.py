"""Builds the Eyeball review sheet for Hybrid Fusion on the D003 Dev (decision D005). CPU only, no network.

Inputs (outputs of the Dev baseline run):
    per_query_hybrid_fusion.jsonl.gz   one row per Dev query: qkey, query, relevant (corpus ids), top50
    corpus.jsonl.gz                  item_id -> product text

Eyeball membership uses the same seeded hash as src/data/internal_split.py, so the sheet matches the split:
    eyeball  <=>  sha256-uniform(qkey, seed * 1000 + 4) < eyeball_query_frac

Error (D005): the first relevant product sits at rank 11..50 of the Hybrid Fusion list (the part a reranker
can fix). Queries with no relevant product in the top 50 are counted but not put in the sheet.

Usage:
    python scripts/eyeball/build_eyeball_sheet.py --per-query PATH --corpus PATH --out DIR
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

SEED = 42
EYEBALL_QUERY_FRAC = 0.05
TOP_SHOWN = 10


def uniform(text: str, seed: int) -> float:
    """Same function as src.data.splits._uniform (copied so this script runs without the repo)."""
    digest = hashlib.sha256(f"{seed}\x00{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def load_jsonl(path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def first_relevant_rank(top: list[int], relevant: set[int]) -> int:
    """1-based rank of the first relevant item, 0 if none is in the list."""
    for rank, item in enumerate(top, start=1):
        if item in relevant:
            return rank
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_jsonl(args.per_query)
    text = {int(r["item_id"]): r["text"] for r in load_jsonl(args.corpus)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    buckets = {"top10": 0, "rank_11_50": 0, "missing_top50": 0}
    eyeball, errors = [], []
    for r in rows:
        if uniform(r["qkey"], SEED * 1_000 + 4) >= EYEBALL_QUERY_FRAC:
            continue
        eyeball.append(r["qkey"])
        rank = first_relevant_rank(r["top50"], set(r["relevant"]))
        if 1 <= rank <= 10:
            buckets["top10"] += 1
        elif rank == 0:
            buckets["missing_top50"] += 1
        else:
            buckets["rank_11_50"] += 1
            errors.append((r, rank))

    errors.sort(key=lambda t: t[0]["qkey"])          # stable, not ordered by any score
    fields = ["n", "query", "first_correct_rank", "correct_products", "hybrid_fusion_top10",
              "error_category", "mislabeled", "comments"]
    with open(out / "eyeball_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for n, (r, rank) in enumerate(errors, start=1):
            rel = set(r["relevant"])
            top = [f"{i}. {'[CORRECT] ' if item in rel else ''}{text[item]}"
                   for i, item in enumerate(r["top50"][:TOP_SHOWN], start=1)]
            w.writerow({
                "n": n,
                "query": r["query"],
                "first_correct_rank": rank,
                "correct_products": "\n".join(text[i] for i in sorted(rel)),
                "hybrid_fusion_top10": "\n".join(top),
                "error_category": "", "mislabeled": "", "comments": "",
            })

    (out / "eyeball_qkeys.txt").write_text("\n".join(sorted(eyeball)) + "\n", encoding="utf-8")
    summary = {"decision": "D005", "seed": SEED, "eyeball_query_frac": EYEBALL_QUERY_FRAC,
               "dev_queries": len(rows), "eyeball_queries": len(eyeball),
               "blackbox_queries": len(rows) - len(eyeball), "eyeball_buckets": buckets,
               "errors_in_sheet": len(errors)}
    (out / "eyeball_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
