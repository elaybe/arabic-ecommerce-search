"""EX01 reranker applied to Hybrid Fusion's top 10 only, full benchmark (E013). CPU only.

Reads the E012 work directory (Kaggle notebook output): Hybrid Fusion top 50 (new_hybrid.json), EX01 scores on
the old candidates (old_run.jsonl + old_scores/) and on the new pairs (new_scores/), and the benchmark data.
Reorders only the first `rerank_depth` items of each list; the rest keeps the Hybrid Fusion order.
Every ranking is scored with the official evaluate.py.

Usage:
    python scripts/bench/run_ex01_rerank_top10.py --config configs/bench/ex01-rerank-top10.yaml \
        --e012-dir /kaggle/input/e012-ex01-fusion-official-meili/e012 --workdir /kaggle/working/e013
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

CHUNK = 20_000  # must match the E012 runner


def minmax(xs):
    lo, hi = min(xs), max(xs)
    return [(x - lo) / (hi - lo) if hi > lo else 1.0 for x in xs]


def load_scores(e012: Path, order, new, shards: int):
    old_run = [json.loads(l) for l in open(e012 / "old_run.jsonl")]
    old_scores = []
    for c0 in range(0, len(order), 500):
        old_scores += json.load(open(e012 / "old_scores" / f"{c0}.json"))
    assert len(old_run) == len(old_scores) == len(order)
    known = [{x["item_id"]: s for x, s in zip(o["retrieved"], sc)} for o, sc in zip(old_run, old_scores)]
    missing = sorted({(qid, i) for qid, ids, k in zip(order, new, known) for i in ids if i not in k})
    new_score = {}
    for g in range(shards):
        shard = missing[g::shards]
        vals = []
        for c0 in range(0, len(shard), CHUNK):
            vals += json.load(open(e012 / "new_scores" / f"gpu{g}_{c0}.json"))
        assert len(vals) == len(shard), f"gpu{g}: {len(vals)} scores for {len(shard)} pairs"
        new_score.update(zip(shard, vals))
    print(f"scores: {sum(map(len, known)):,} saved + {len(new_score):,} new", flush=True)
    return [[k[i] if i in k else new_score[(qid, i)] for i in ids] for qid, ids, k in zip(order, new, known)]


def main(a) -> int:
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    e012, wd = Path(a.e012_dir), Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    order = [json.loads(l)["query_id"] for l in open(e012 / "old_run.jsonl")]
    new = json.load(open(e012 / "new_hybrid.json"))
    scores = load_scores(e012, order, new, cfg["e012_gpu_shards"])
    d = cfg["rerank_depth"]
    results = {}
    for w in cfg["fusion_weights"]:
        fn = wd / f"run_w{w}.jsonl"
        with open(fn, "w", encoding="utf-8") as f:
            for qid, ids, s in zip(order, new, scores):
                top, k = ids[:d], len(ids[:d])
                rn, hy = minmax(s[:d]), [(k - r) / k for r in range(k)]
                ranked = sorted(range(k), key=lambda j: (-(w * rn[j] + (1 - w) * hy[j]), j))
                out = [top[j] for j in ranked] + ids[d:]
                f.write(json.dumps({"query_id": qid, "retrieved": [{"item_id": i} for i in out]}) + "\n")
        rep = wd / f"report_w{w}.json"
        subprocess.run([sys.executable, "-I", str(e012 / "bench/evaluate.py"), "--run", str(fn),
                        "--data-dir", str(e012 / "bench/data"), "--output", str(rep)], check=True, capture_output=True)
        o = json.load(open(rep))["overall"]
        results[str(w)] = {m: o[m] for m in ["nDCG@10", "Recall@10", "MRR@10", "Recall@50"]}
        print(f"top{d} w={w}: {results[str(w)]}", flush=True)
    json.dump(results, open(wd / "results.json", "w"), indent=1)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--e012-dir", required=True)
    p.add_argument("--workdir", required=True)
    sys.exit(main(p.parse_args()))
