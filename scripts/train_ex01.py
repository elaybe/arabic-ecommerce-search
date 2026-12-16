"""EX01 on Kaggle: train CE Rerank on the saved Arm A data and evaluate it live on the Dev subset.

Inputs come from the private HF dataset elaybe/mining-cache (built on a rented GPU):
    ex01/train_rows_arm_a.jsonl.gz                          training groups (positive first)
    d003-dev-baseline/{per_query_hybrid_fusion,corpus}.jsonl.gz Hybrid Fusion top 50 for every Dev query

While training, every `live.eval_every` steps the current model reranks a fixed slice of the Dev subset
(Blackbox queries whose first relevant product is at Hybrid Fusion rank 11..50). Each point is appended to
live.jsonl, and live.jsonl, run.log and the latest adapter are pushed to HF under `live.hf_prefix`/,
so a failure is seen within minutes, not at the end.

Usage:
    python scripts/train_ex01.py --config configs/experiments/ex01.yaml --out /kaggle/working/ex01
Environment: HF_TOKEN (read + write).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.splits import _uniform  # noqa: E402
from src.models.metrics import first_relevant_rank, paired_bootstrap_diff, per_query_scores  # noqa: E402
from src.train.rerank import RerankConfig, format_pair, train_reranker  # noqa: E402
from src.train.rerank_mining import load_jsonl, rows_to_groups  # noqa: E402

CACHE_REPO = "elaybe/mining-cache"


class Tee:
    """Copies stdout/stderr into run.log so the log can be pushed while the run is alive."""

    def __init__(self, path, stream):
        self.file, self.stream = open(path, "a", encoding="utf-8", buffering=1), stream

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False                          # progress bars (huggingface_hub upload_folder) call this

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from src.lab.env import prepare_runtime
    prepare_runtime()                       # one GPU, Kaggle image fixes; before torch is imported
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path, live_path = out / "run.log", out / "live.jsonl"
    sys.stdout = Tee(log_path, sys.__stdout__)
    sys.stderr = Tee(log_path, sys.__stderr__)

    ex = yaml.safe_load(open(args.config, encoding="utf-8"))
    cfg = RerankConfig(**ex["rerank"]).replace(name=ex["arm_a"]["run_id"])
    ev, live = ex["eval"], ex["live"]
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    prefix = live["hf_prefix"]
    t_start = time.time()
    last_push = {"t": 0.0}

    def push(paths, note, force=False):
        if not force and time.time() - last_push["t"] < live["upload_every_s"]:
            return
        for p in paths:
            p = Path(p)
            try:
                if p.is_dir():
                    api.upload_folder(folder_path=str(p), path_in_repo=f"{prefix}/{p.name}", repo_id=CACHE_REPO,
                                      repo_type="dataset")
                elif p.exists():
                    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{prefix}/{p.name}", repo_id=CACHE_REPO,
                                    repo_type="dataset")
            except Exception as exc:          # an upload failure must never stop training
                print(f"[hf] {note}: upload of {p.name} failed ({type(exc).__name__}: {exc})", flush=True)
        last_push["t"] = time.time()
        print(f"[hf] {note}: pushed to {CACHE_REPO}/{prefix}", flush=True)

    def cached(name):
        return hf_hub_download(CACHE_REPO, name, repo_type="dataset", token=token)

    # 1. Data (no retrieval, no teacher: both were done on Vast and saved).
    groups = rows_to_groups(load_jsonl(cached(live["training_rows"])))
    dev_record = json.load(open(cached(f"{ev['dev_cache']}/record.json")))
    assert dev_record["dev_exam_fingerprint"] == ev["dev_exam_fingerprint"], "Dev cache is from another exam"
    dev_rows = load_jsonl(cached(f"{ev['dev_cache']}/per_query_hybrid_fusion.jsonl.gz"))
    corpus_text = {int(r["item_id"]): r["text"] for r in load_jsonl(cached(f"{ev['dev_cache']}/corpus.jsonl.gz"))}
    split_seed = yaml.safe_load(open("configs/data/internal_split.yaml"))["seed"]
    subset, correct = [], []                         # correct: Hybrid Fusion already has a relevant product in its top 10
    for r in dev_rows:
        if _uniform(r["qkey"], split_seed * 1_000 + 4) < ev["eyeball_query_frac"]:
            continue                                    # Eyeball part: never scored
        rank = int(first_relevant_rank(np.array([r["top50"]]), [set(r["relevant"])])[0])
        if ev["first_rank_min"] <= rank <= ev["first_rank_max"]:
            subset.append(r)
        elif 1 <= rank <= 10:
            correct.append(r)
    pick = lambda rows: sorted(rows, key=lambda r: _uniform(r["qkey"], 7))[:live["live_queries"]]  # noqa: E731
    # Live slices: "fix" = Hybrid misses (rank 11..50), the reranker should pull them up; "keep" = Hybrid already
    # right (rank 1..10), the reranker must not push them down. Both are compared with Hybrid Fusion on the same queries.
    live_fix, live_keep = pick(subset), pick(correct)
    rel = lambda rows: [set(r["relevant"]) for r in rows]  # noqa: E731
    hyb = {name: per_query_scores(np.array([r["top50"] for r in rows]), rel(rows), (10, 50))
           for name, rows in (("fix", live_fix), ("keep", live_keep))}
    print(f"train groups {len(groups):,} | dev {len(dev_rows):,} | subset 11..50 {len(subset):,} | "
          f"hybrid-correct {len(correct):,} | live slices fix {len(live_fix)} keep {len(live_keep)}", flush=True)
    for name in hyb:
        print(f"[live] hybrid-fusion on {name}: recall@10 {hyb[name]['recall@10'].mean():.4f} "
              f"ndcg@10 {hyb[name]['ndcg@10'].mean():.4f}", flush=True)

    def evaluate(rows, rr, model, batch=64):
        """Reranks the Hybrid Fusion top 50 of `rows` with the current model; returns per-query scores."""
        texts, owner = [], []
        for i, r in enumerate(rows):
            for j, item in enumerate(r["top50"]):
                texts.append(format_pair(r["query"], corpus_text[item], cfg.instruction))
                owner.append((i, j))
        order = np.argsort([len(t) for t in texts])
        scores = np.empty(len(texts), dtype=np.float32)
        was_training = model.training
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            for s in range(0, len(texts), batch):
                idx = order[s:s + batch]
                scores[idx] = rr.logits(model, [texts[k] for k in idx]).cpu().numpy()
        if was_training:
            model.train()
        per = [[0.0] * len(r["top50"]) for r in rows]
        for (i, j), sc in zip(owner, scores):
            per[i][j] = float(sc)
        ranked = [[item for _, item in sorted(zip(sc_row, r["top50"]), key=lambda t: (-t[0], t[1]))]
                  for sc_row, r in zip(per, rows)]
        top = np.array([rk[:50] + [-1] * (50 - len(rk[:50])) for rk in ranked])
        return per_query_scores(top, [set(r["relevant"]) for r in rows], (10, 50)), bool(np.isfinite(scores).all())

    def on_step(step, total, loss, rr, model):
        if step % live["eval_every"] == 0 or step == total or step == 1:
            t0 = time.time()
            point = {"step": step, "total": total, "loss": round(loss, 4)}
            finite = True
            for name, rows in (("fix", live_fix), ("keep", live_keep)):
                sc, ok = evaluate(rows, rr, model)
                finite &= ok
                for m in ("recall@10", "ndcg@10"):
                    point[f"{name}.{m}"] = round(float(sc[m].mean()), 4)
                    point[f"{name}.{m}.vs_hybrid"] = round(float(sc[m].mean() - hyb[name][m].mean()), 4)
            n_fix, n_keep = len(live_fix), len(live_keep)
            point["net_hits@10_vs_hybrid"] = int(round(point["fix.recall@10.vs_hybrid"] * n_fix
                                                       + point["keep.recall@10.vs_hybrid"] * n_keep))
            point.update(finite_scores=finite, eval_s=round(time.time() - t0, 1),
                         minutes=round((time.time() - t_start) / 60, 1))
            with open(live_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(point) + "\n")
            print(f"[live] {json.dumps(point)}", flush=True)
            if step % live["checkpoint_every"] == 0:
                ckpt = out / "checkpoint"
                model.save_pretrained(ckpt)
                json.dump(point, open(ckpt / "point.json", "w"))
                push([live_path, log_path, ckpt], f"step {step}", force=True)
                return
            push([live_path, log_path], f"step {step}", force=True)
        else:
            push([live_path, log_path], f"step {step}")

    # 2. Train with live evaluation.
    rr, summary = train_reranker(cfg, groups, out / cfg.name, on_step=on_step)
    json.dump(summary, open(out / cfg.name / "train_summary.json", "w"), indent=1)
    push([out / cfg.name, live_path, log_path], "trained adapter", force=True)

    # 3. Final evaluation, paired against Hybrid Fusion: the whole 11..50 subset ("fix") and an equal-size seeded
    #    sample of Hybrid-correct queries ("keep"), so gains and losses are both visible.
    model = rr.model
    keep_final = sorted(correct, key=lambda r: _uniform(r["qkey"], 7))[:len(subset)]
    results, comparison = {}, {}
    for name, rows in (("fix", subset), ("keep", keep_final)):
        final, finite = evaluate(rows, rr, model)
        assert finite, "non-finite reranker scores"
        hybrid = per_query_scores(np.array([r["top50"] for r in rows]), rel(rows), (10, 50))
        results[name] = {sys_: {m: round(float(v.mean()), 4) for m, v in sc.items()}
                         for sys_, sc in (("hybrid-fusion", hybrid), (cfg.name, final))}
        comparison[name] = {m + "_diff_vs_hybrid": [round(x, 4) for x in paired_bootstrap_diff(
            hybrid[m], final[m], n_resamples=ev["bootstrap_resamples"])] for m in ("recall@10", "ndcg@10")}
    record = {"experiment": "EX01", "run_id": cfg.name, "platform": "kaggle", "config": ex,
              "n_fix_queries": len(subset), "n_keep_queries": len(keep_final), "train": {k: v for k, v in summary.items() if k != "history"},
              "results": results, "comparison": comparison, "minutes_total": round((time.time() - t_start) / 60, 1)}
    json.dump(record, open(out / "record.json", "w"), indent=1)
    print("final:", json.dumps({"results": results, "comparison": comparison}), flush=True)
    push([out / "record.json", live_path, log_path], "final record", force=True)


if __name__ == "__main__":
    main()
