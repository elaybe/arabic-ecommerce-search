"""Hybrid Fusion on the benchmark with the official keyword-only Meilisearch as its lexical half (E011).

No GPU: the qwen06-lora dense top-50 lists (with scores) are reused from the saved benchmark run
(`bench_all_s42/final_backup/raw_lists_top50.json` on the cache dataset). Only the lexical lists are new:
the official setup (raw text, default settings, searchable=[name]) on a running Meilisearch server
that already holds the benchmark index built by `run_meili_official_keyword.py`.
Fusion is unchanged: `hybrid_fusion` (CombSUM alpha 0.5, lexical top 5 kept, depth 50).

Result (2026-11-30, Meilisearch v1.15.2): nDCG@10 0.6485, Recall@10 0.5282, MRR@10 0.7742, Recall@50 0.7372.

Usage:
    python scripts/bench/run_hybrid_fusion_official_meili.py --raw-lists raw_lists_top50.json \
        --order-run hybrid_fusion_run.jsonl --queries bench/data/queries.jsonl \
        --meili-url http://127.0.0.1:7711 --index bench_keyword --output hybrid_fusion_official_meili.jsonl
--order-run is the saved Hybrid Fusion run.jsonl; it gives the query id of each row of the raw lists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.train.rerank_mining import hybrid_fusion  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ["--raw-lists", "--order-run", "--queries", "--output"]:
        p.add_argument(a, type=Path, required=True)
    p.add_argument("--meili-url", default="http://127.0.0.1:7711")
    p.add_argument("--index", default="bench_keyword")
    a = p.parse_args()

    import meilisearch

    queries = {}
    for line in a.queries.open(encoding="utf-8"):
        row = json.loads(line)
        queries[row["query_id"]] = row["query"]
    dense_lists = json.load(a.raw_lists.open())["dense"]
    order = [json.loads(line)["query_id"] for line in a.order_run.open()]
    assert len(order) == len(dense_lists), "raw lists and order run differ in length"
    index = meilisearch.Client(a.meili_url).index(a.index)
    with a.output.open("w", encoding="utf-8") as out:
        for qid, dense in zip(order, dense_lists):
            hits = index.search(queries[qid], {"limit": 50, "showRankingScore": True})["hits"]
            lexical = [(h["item_id"], h["_rankingScore"]) for h in hits]
            fused = hybrid_fusion(dense, lexical, 50, 0.5, 5)
            out.write(json.dumps({"query_id": qid, "retrieved": [{"item_id": i} for i in fused]}) + "\n")
    print(f"wrote {len(order):,} queries to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
