"""EX01 reranker fused with Hybrid Fusion on filler-cleaned queries, full benchmark.

Same as run_ex01_fusion_official_meili.py (E012), with two changes set in the config:
  - `dense_lists`: qwen06-lora top-50 on the cleaned queries (from run_dense_cleaned_queries.py) instead of the
    saved original-query lists;
  - `filler_words`: these words are removed from each query before the Meilisearch search (a query made only of
    filler words is kept as it is).
The reranker still reads the original query, so every saved EX01 score stays valid.


Steps (each step's output is kept in --workdir, so a rerun skips what is done):
  1. Download the benchmark, the saved qwen06-lora dense top-50 lists, the old Hybrid Fusion run (query order),
     the EX01 scores on the old candidates, and the EX01 adapter.
  2. Index the raw corpus in Meilisearch (official setup: raw text, defaults, searchable=[name]) and build the
     new Hybrid Fusion top-50 with `hybrid_fusion` (CombSUM alpha 0.5, lexical top 5 kept).
  3. Score only the (query, product) pairs that have no saved EX01 score, sharded over every visible GPU
     (one worker process per GPU), in resumable chunks.
  4. Fuse reranker and hybrid rank (min-max reranker score, linear rank score, as in the earlier benchmark
     runs) at each weight in the config, and score every ranking with the official evaluate.py.
The weights are a description of the benchmark, not a choice: the benchmark is the final test.

Usage:
    python scripts/bench/run_ex01_fusion_official_meili.py --config configs/bench/ex01-fusion-official-meili.yaml \
        --workdir /kaggle/working/e012
Needs HF_TOKEN (read access to the private cache repo). With write access, run.log and results are uploaded.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CHUNK = 20_000           # pairs per checkpoint file
LOG_EVERY_S = 600        # run.log upload interval


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def hf_download(repo: str, path: str, dest: Path, repo_type: str = "dataset") -> Path:
    if dest.exists():
        return dest
    from huggingface_hub import hf_hub_download
    got = hf_hub_download(repo, path, repo_type=repo_type, token=os.environ.get("HF_TOKEN"),
                          local_dir=str(dest.parent / "_hf"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(got, dest)
    return dest


def uploader(cfg: dict, stop: threading.Event) -> None:
    """Best effort: push run.log to the cache repo every LOG_EVERY_S seconds (single-file uploads only)."""
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    warned = False
    while not stop.wait(LOG_EVERY_S):
        try:
            api.upload_file(path_or_fileobj=str(LOG_PATH), path_in_repo=f"{cfg['upload_prefix']}/run.log",
                            repo_id=cfg["cache_repo"], repo_type="dataset")
        except Exception as exc:
            if not warned:
                print(f"[hf] run.log upload failed ({type(exc).__name__}); continuing without uploads", flush=True)
                warned = True


# ---- worker: one process per GPU --------------------------------------------------------------------------------

def worker(args) -> int:
    from src.train.rerank import Reranker, load_rerank_config
    rc = load_rerank_config(args.rerank_config)
    pairs = json.load(open(args.pairs, encoding="utf-8"))
    rr = Reranker(rc.model, adapter=args.adapter, max_length=rc.max_length, instruction=rc.instruction)
    out = Path(args.out_dir)
    t0 = time.time()
    for c0 in range(0, len(pairs), CHUNK):
        path = out / f"gpu{args.shard}_{c0}.json"
        if path.exists():
            continue
        chunk = pairs[c0:c0 + CHUNK]
        scores = rr.score([(q, d) for q, d in chunk], args.batch_size)
        bad = int((~__import__("numpy").isfinite(scores)).sum())
        assert bad == 0, f"{bad} non-finite scores in chunk {c0}"
        json.dump([float(s) for s in scores], open(path, "w"))
        done = min(c0 + CHUNK, len(pairs))
        print(f"[gpu{args.shard}] {done:,}/{len(pairs):,} pairs | {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


# ---- main --------------------------------------------------------------------------------------------------------

def minmax(xs):
    lo, hi = min(xs), max(xs)
    return [(x - lo) / (hi - lo) if hi > lo else 1.0 for x in xs]


def main(args) -> int:
    global LOG_PATH
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    LOG_PATH = wd / "run.log"
    from src.lab.env import prepare_runtime
    prepare_runtime(single_gpu=False)      # removes the old Kaggle torchao that breaks peft; keeps every GPU
    stop = threading.Event()
    threading.Thread(target=uploader, args=(cfg, stop), daemon=True).start()
    try:
        return run(cfg, wd)
    finally:
        stop.set()


def run(cfg: dict, wd: Path) -> int:
    from src.train.rerank_mining import hybrid_fusion

    # 1. inputs
    bench = wd / "bench"
    for f in ["data/corpus.jsonl", "data/queries.jsonl", "data/qrels.tsv", "data/candidates.jsonl",
              "data/meta.json", "evaluate.py"]:
        hf_download(cfg["bench_repo"], f, bench / f)
    order = [json.loads(l)["query_id"] for l in open(hf_download(cfg["cache_repo"], cfg["old_run"], wd / "old_run.jsonl"))]
    dl = json.load(open(hf_download(cfg["cache_repo"], cfg["dense_lists"], wd / "dense_lists.json")))
    assert dl["query_id"] == order, "dense lists and old run differ in query order"
    raw = {"dense": dl["dense"]}
    filler = set(open(ROOT / cfg["filler_words"], encoding="utf-8").read().split())

    def clean(q: str) -> str:
        kept = [w for w in q.split() if w not in filler]
        return " ".join(kept) if kept else q
    n_q = len(order)
    old_scores = []
    for c0 in range(0, n_q, 500):
        p = hf_download(cfg["cache_repo"], f"{cfg['old_scores_prefix']}_{c0}.json", wd / "old_scores" / f"{c0}.json")
        old_scores += json.load(open(p))
    from huggingface_hub import snapshot_download
    root = snapshot_download(cfg["cache_repo"], repo_type="dataset", token=os.environ.get("HF_TOKEN"),
                             allow_patterns=[f"{cfg['adapter_subfolder']}/*"])
    adapter = os.path.join(root, cfg["adapter_subfolder"])
    assert os.path.isfile(os.path.join(adapter, "adapter_model.safetensors")), "EX01 adapter not found"
    old_run = [json.loads(l) for l in open(wd / "old_run.jsonl")]
    assert len(raw["dense"]) == len(old_scores) == n_q, "saved lists, scores and order differ in length"
    log(f"inputs ready: {n_q:,} queries, adapter {adapter}")

    queries = {}
    for l in open(bench / "data/queries.jsonl", encoding="utf-8"):
        r = json.loads(l)
        queries[r["query_id"]] = r["query"]
    text = {}
    for l in open(bench / "data/corpus.jsonl", encoding="utf-8"):
        r = json.loads(l)
        text[r["item_id"]] = r["name"]

    # 2. new Hybrid Fusion lists
    new_path = wd / "new_hybrid.json"
    if not new_path.exists():
        import meilisearch
        binary = wd / f"meilisearch-{cfg['meili_version']}"
        if not binary.exists():
            urllib.request.urlretrieve("https://github.com/meilisearch/meilisearch/releases/download/"
                                       f"{cfg['meili_version']}/meilisearch-linux-amd64", binary)
            binary.chmod(0o755)
        server = subprocess.Popen([str(binary), "--db-path", str(wd / "meili.db"), "--http-addr", "127.0.0.1:7712",
                                   "--no-analytics"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            client = meilisearch.Client("http://127.0.0.1:7712")
            for _ in range(60):
                try:
                    client.health(); break
                except Exception:
                    time.sleep(1)
            task = client.create_index("bench", {"primaryKey": "item_id"})
            client.wait_for_task(task.task_uid, timeout_in_ms=600_000)
            index = client.index("bench")
            client.wait_for_task(index.update_settings({"searchableAttributes": ["name"],
                                                        "filterableAttributes": ["item_id"]}).task_uid)
            docs = [{"item_id": k, "name": v} for k, v in text.items()]
            for s in range(0, len(docs), 10_000):
                client.wait_for_task(index.add_documents(docs[s:s + 10_000]).task_uid, timeout_in_ms=600_000)
            log(f"indexed {len(docs):,} products")
            new = []
            for i, (qid, dense) in enumerate(zip(order, raw["dense"])):
                hits = index.search(clean(queries[qid]), {"limit": cfg["depth"], "showRankingScore": True})["hits"]
                lexical = [(h["item_id"], h["_rankingScore"]) for h in hits]
                new.append(hybrid_fusion(dense, lexical, cfg["depth"], cfg["hybrid_alpha"], cfg["hybrid_protect"]))
                if (i + 1) % 5000 == 0:
                    log(f"new hybrid lists: {i + 1:,}/{n_q:,}")
        finally:
            server.terminate()
        json.dump(new, open(new_path, "w"))
    new = json.load(open(new_path))
    log("new Hybrid Fusion lists ready")

    # 3. missing pairs, sharded over GPUs
    known = [{x["item_id"]: s for x, s in zip(o["retrieved"], sc)} for o, sc in zip(old_run, old_scores)]
    missing = sorted({(qid, i) for qid, ids, k in zip(order, new, known) for i in ids if i not in k})
    log(f"pairs to score: {len(missing):,} of {sum(map(len, new)):,}")
    if os.environ.get("E012_DRY_RUN") == "1":
        log("dry run: stopping before GPU scoring")
        return 0
    import torch
    n_gpu = max(1, torch.cuda.device_count())
    log(f"GPUs visible: {n_gpu}")
    shards = [missing[g::n_gpu] for g in range(n_gpu)]
    out_dir = wd / "new_scores"
    out_dir.mkdir(exist_ok=True)
    procs = []
    for g, shard in enumerate(shards):
        pf = wd / f"pairs_gpu{g}.json"
        json.dump([[queries[q], text[i]] for q, i in shard], open(pf, "w"))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
        cmd = [sys.executable, __file__, "--worker", "--shard", str(g), "--pairs", str(pf), "--out-dir", str(out_dir),
               "--adapter", adapter, "--rerank-config", str(ROOT / cfg["rerank_config"]),
               "--batch-size", str(cfg["score_batch_size"])]
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    threads = [threading.Thread(target=lambda p=p: [log(l.rstrip()) for l in p.stdout]) for p in procs]
    for t in threads: t.start()
    for t in threads: t.join()
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"worker exit codes {codes}"
    new_score = {}
    for g, shard in enumerate(shards):
        vals = []
        for c0 in range(0, len(shard), CHUNK):
            vals += json.load(open(out_dir / f"gpu{g}_{c0}.json"))
        assert len(vals) == len(shard), f"gpu{g}: {len(vals)} scores for {len(shard)} pairs"
        new_score.update(zip(shard, vals))
    log("scoring done")

    # 4. fuse and evaluate
    results = {}
    for w in cfg["fusion_weights"]:
        fn = wd / f"run_w{w}.jsonl"
        with open(fn, "w", encoding="utf-8") as f:
            for qid, ids, k in zip(order, new, known):
                s = [k[i] if i in k else new_score[(qid, i)] for i in ids]
                rn, hy = minmax(s), [(len(ids) - r) / len(ids) for r in range(len(ids))]
                ranked = sorted(range(len(ids)), key=lambda j: (-(w * rn[j] + (1 - w) * hy[j]), j))
                f.write(json.dumps({"query_id": qid, "retrieved": [{"item_id": ids[j]} for j in ranked]}) + "\n")
        rep = wd / f"report_w{w}.json"
        subprocess.run([sys.executable, "-I", str(bench / "evaluate.py"), "--run", str(fn),
                        "--data-dir", str(bench / "data"), "--output", str(rep)], check=True, capture_output=True)
        o = json.load(open(rep))["overall"]
        results[str(w)] = {k: o[k] for k in ["nDCG@10", "Recall@10", "MRR@10", "Recall@50"]}
        log(f"w={w}: {results[str(w)]}")
    json.dump(results, open(wd / "results.json", "w"), indent=1)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        for f in ["results.json", "run.log"]:
            api.upload_file(path_or_fileobj=str(wd / f), path_in_repo=f"{cfg['upload_prefix']}/{f}",
                            repo_id=cfg["cache_repo"], repo_type="dataset")
        log("results uploaded to HF")
    except Exception as exc:
        log(f"results upload failed ({type(exc).__name__}); results.json stays in {wd}")
    log("DONE")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config")
    p.add_argument("--workdir")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--shard", type=int)
    p.add_argument("--pairs")
    p.add_argument("--out-dir")
    p.add_argument("--adapter")
    p.add_argument("--rerank-config")
    p.add_argument("--batch-size", type=int, default=64)
    a = p.parse_args()
    sys.exit(worker(a) if a.worker else main(a))
