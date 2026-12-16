"""Hybrid Fusion top `freeze_top` kept, EX01 reranks the rest of the top 50, full benchmark (E015). CPU only.

Usage:
    python scripts/bench/run_ex01_freeze_top5.py --config configs/bench/ex01-freeze-top5.yaml \
        --e012-dir <input>/e012 --workdir /kaggle/working/e015
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ex01_rerank_top10 import load_scores, minmax  # noqa: E402


def main(a) -> int:
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    e012, wd = Path(a.e012_dir), Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    order = [json.loads(l)["query_id"] for l in open(e012 / "old_run.jsonl")]
    new = json.load(open(e012 / "new_hybrid.json"))
    scores = load_scores(e012, order, new, cfg["e012_gpu_shards"])
    k = cfg["freeze_top"]
    results = {}
    for w in cfg["fusion_weights"]:
        fn = wd / f"run_w{w}.jsonl"
        with open(fn, "w", encoding="utf-8") as f:
            for qid, ids, s in zip(order, new, scores):
                rest, rs = ids[k:], s[k:]
                if rest:
                    n = len(rest)
                    rn, hy = minmax(rs), [(n - r) / n for r in range(n)]
                    ranked = sorted(range(n), key=lambda j: (-(w * rn[j] + (1 - w) * hy[j]), j))
                    rest = [rest[j] for j in ranked]
                out = ids[:k] + rest
                f.write(json.dumps({"query_id": qid, "retrieved": [{"item_id": i} for i in out]}) + "\n")
        rep = wd / f"report_w{w}.json"
        subprocess.run([sys.executable, "-I", str(e012 / "bench/evaluate.py"), "--run", str(fn),
                        "--data-dir", str(e012 / "bench/data"), "--output", str(rep)], check=True, capture_output=True)
        o = json.load(open(rep))["overall"]
        results[str(w)] = {m: o[m] for m in ["nDCG@10", "Recall@10", "MRR@10", "Recall@50"]}
        print(f"freeze top{k} w={w}: {results[str(w)]}", flush=True)
    json.dump(results, open(wd / "results.json", "w"), indent=1)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--e012-dir", required=True)
    p.add_argument("--workdir", required=True)
    sys.exit(main(p.parse_args()))
