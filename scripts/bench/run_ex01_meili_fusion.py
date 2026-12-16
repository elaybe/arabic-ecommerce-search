"""EX01 reranker fused with the Meilisearch score over Hybrid Fusion's top 50, full benchmark (E014). CPU only.

Reuses the E012 work directory (candidates, EX01 scores, benchmark data, Meilisearch binary). Re-indexes the raw
corpus with the official keyword setup and asks Meilisearch for the ranking score of every candidate
(filter item_id IN candidates). Candidates Meilisearch does not match get score 0.

Usage:
    python scripts/bench/run_ex01_meili_fusion.py --config configs/bench/ex01-meili-fusion.yaml \
        --e012-dir <input>/e012 --workdir /kaggle/working/e014
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ex01_rerank_top10 import load_scores, minmax  # noqa: E402


def meili_scores(cfg, e012: Path, wd: Path, order, new):
    out = wd / "meili_scores.json"
    if out.exists():
        return json.load(open(out))
    import meilisearch
    binary = wd / "meilisearch"
    if not binary.exists():
        src = e012 / f"meilisearch-{cfg['meili_version']}"
        if src.exists():
            shutil.copy(src, binary)
        else:
            urllib.request.urlretrieve("https://github.com/meilisearch/meilisearch/releases/download/"
                                       f"{cfg['meili_version']}/meilisearch-linux-amd64", binary)
        binary.chmod(0o755)
    server = subprocess.Popen([str(binary), "--db-path", str(wd / "meili.db"), "--http-addr", "127.0.0.1:7713",
                               "--no-analytics"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = meilisearch.Client("http://127.0.0.1:7713")
        for _ in range(60):
            try:
                client.health(); break
            except Exception:
                time.sleep(1)
        queries = {}
        for l in open(e012 / "bench/data/queries.jsonl", encoding="utf-8"):
            r = json.loads(l); queries[r["query_id"]] = r["query"]
        docs = []
        for l in open(e012 / "bench/data/corpus.jsonl", encoding="utf-8"):
            r = json.loads(l); docs.append({"item_id": r["item_id"], "name": r["name"]})
        task = client.create_index("bench", {"primaryKey": "item_id"})
        client.wait_for_task(task.task_uid, timeout_in_ms=600_000)
        index = client.index("bench")
        client.wait_for_task(index.update_settings({"searchableAttributes": ["name"],
                                                    "filterableAttributes": ["item_id"]}).task_uid)
        for s in range(0, len(docs), 10_000):
            client.wait_for_task(index.add_documents(docs[s:s + 10_000]).task_uid, timeout_in_ms=600_000)
        print(f"indexed {len(docs):,} products", flush=True)
        res, matched = [], 0
        for n, (qid, ids) in enumerate(zip(order, new)):
            flt = "item_id IN [" + ", ".join(json.dumps(i) for i in ids) + "]"
            hits = index.search(queries[qid], {"limit": len(ids), "filter": flt, "showRankingScore": True})["hits"]
            got = {h["item_id"]: h["_rankingScore"] for h in hits}
            matched += len(got)
            res.append([got.get(i, 0.0) for i in ids])
            if (n + 1) % 5000 == 0:
                print(f"meili scores: {n + 1:,}/{len(order):,}", flush=True)
        print(f"candidates matched by Meilisearch: {matched:,} of {sum(map(len, new)):,}", flush=True)
    finally:
        server.terminate()
    json.dump(res, open(out, "w"))
    return res


def main(a) -> int:
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    e012, wd = Path(a.e012_dir), Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    order = [json.loads(l)["query_id"] for l in open(e012 / "old_run.jsonl")]
    new = json.load(open(e012 / "new_hybrid.json"))
    rr = load_scores(e012, order, new, cfg["e012_gpu_shards"])
    ms = meili_scores(cfg, e012, wd, order, new)
    results = {}
    for w in cfg["fusion_weights"]:
        fn = wd / f"run_w{w}.jsonl"
        with open(fn, "w", encoding="utf-8") as f:
            for qid, ids, r, m in zip(order, new, rr, ms):
                rn, mn = minmax(r), minmax(m)
                ranked = sorted(range(len(ids)), key=lambda j: (-(w * rn[j] + (1 - w) * mn[j]), j))
                f.write(json.dumps({"query_id": qid, "retrieved": [{"item_id": ids[j]} for j in ranked]}) + "\n")
        rep = wd / f"report_w{w}.json"
        subprocess.run([sys.executable, "-I", str(e012 / "bench/evaluate.py"), "--run", str(fn),
                        "--data-dir", str(e012 / "bench/data"), "--output", str(rep)], check=True, capture_output=True)
        o = json.load(open(rep))["overall"]
        results[str(w)] = {k: o[k] for k in ["nDCG@10", "Recall@10", "MRR@10", "Recall@50"]}
        print(f"meili+ex01 w={w}: {results[str(w)]}", flush=True)
    json.dump(results, open(wd / "results.json", "w"), indent=1)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--e012-dir", required=True)
    p.add_argument("--workdir", required=True)
    sys.exit(main(p.parse_args()))
