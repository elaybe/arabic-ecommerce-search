# CE Rerank (25% adapter) on the FULL BENCHMARK: Hybrid Fusion vs. the reranker, paired comparison on the same queries.
#
# What this script does (one GPU session, e.g. a Vast.ai RTX 4090 pod, runs top to bottom, never trains anything):
#   1. Builds Hybrid Fusion top-50 for the benchmark queries (qwen06-lora dense + Meilisearch, CombSUM alpha 0.5,
#      protect-top5), exactly as in the Dev runs.
#   2. Scores those 50 candidates per query with every reranker adapter in ADAPTERS (checkpointed in chunks).
#   3. Builds three rankings per adapter: reranker alone, and fusion with the Hybrid Fusion rank at the single
#      weight chosen on Dev (0.5). No weight is tuned here.
#   4. Scores every ranking with the benchmark's own evaluate.py (PES R10) through Lab.run (per-query on).
#   5. Prints paired bootstrap comparisons (same queries, 95% interval of the mean difference).
#
# NOTE: this path calls Lab.run directly. It does NOT use the one-look seal (src/lab/sealed_benchmark.py), so the
# benchmark is not "sealed" for these models. That was a deliberate choice of the project owner (2026-11-23).
#
# Environment variables (all optional except the tokens):
#   HF_TOKEN, GITHUB_TOKEN       as in the training runner. HF_TOKEN is the ONLY Hugging Face token used here: it
#                                reads the dataset/models and, if it has WRITE permission, also uploads the scores and
#                                results to the private cache dataset repo. With a read-only token the uploads fail
#                                with a printed warning and the run continues (files stay in OUT).
#   BENCH_N_QUERIES              number of benchmark queries; "all" = the full benchmark (default)
#   BENCH_SEED                   seed of the query subsample (default 42); identical for every adapter
#   BENCH_ADAPTERS               JSON {name: {"repo": ..., "repo_type": "dataset"|"model", "subfolder": ...}
#                                or {"path": local_dir} or {"zero_shot": true} (the base reranker, no adapter);
#                                default is the 25% adapter on the cache repo
#   BENCH_ADAPTERS_FILE          path of a JSON file in the same format (wins over BENCH_ADAPTERS)
#   BENCH_FUSION_WEIGHT          reranker weight in the fusion (default 0.5, the Dev choice)
#   BENCH_TIME_BUDGET_H          hard stop in hours (default 6)
#   BENCH_REHEARSAL              "1": 300 queries, wiring check only, results are not to be reported
#   BENCH_SHARD                  "k/n": score only every n-th chunk starting at k, push the chunks, skip scoring of
#                                rankings. Run one process per GPU (LAB_GPU=k), then once more without BENCH_SHARD:
#                                that run finds every chunk on disk or on HF and only evaluates.
import os, sys, json, time, signal, gc

BASE = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/workspace"
GPU_MEMORY_GB = 15 if BASE.startswith("/kaggle") else 24

# ---- 0. Reuse the setup and the Meilisearch watchdog cells of the training runner --------------------------------
# Everything before "cell 6" of the runner is setup only (clone, runtime, Meilisearch binary, watchdog retriever).
_here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
_runner_path = os.path.join(_here, "..", "vast", "run_ce_rerank_25pct.py")
if not os.path.isfile(_runner_path):
    _runner_path = os.path.join(BASE, "prestoai-arabic-search", "scripts", "vast", "run_ce_rerank_25pct.py")
_src = open(_runner_path, encoding="utf-8").read()
_setup = _src.split("# ---- cell 6")[0].replace("/workspace", BASE)
exec(compile(_setup, "runner_setup", "exec"), globals())

import numpy as np
import pandas as pd
import torch
from src.lab import Lab
from src.lab.search import search
from src.lab.encoders import LoadedModelEncoder
from src.lab.sealed_benchmark import PROTOCOL, paired_compare
from src.preprocessing import get_preprocessor
from src.train.finetune import load_trained_model
from src.train.rerank import Reranker, load_rerank_config
from src.train.rerank_mining import hybrid_fusion

# ---- 1. Settings --------------------------------------------------------------------------------------------------
REHEARSAL = os.environ.get("BENCH_REHEARSAL", "0") == "1"
_n = os.environ.get("BENCH_N_QUERIES", "all").strip().lower()
N_QUERIES = 300 if REHEARSAL else (None if _n in ("all", "0", "") else int(_n))
BENCH_SEED = int(os.environ.get("BENCH_SEED", "42"))
FUSION_W = float(os.environ.get("BENCH_FUSION_WEIGHT", "0.5"))
TIME_BUDGET_S = int(float(os.environ.get("BENCH_TIME_BUDGET_H", "6")) * 3600)
DEFAULT_ADAPTERS = {"ce-rerank-25pct-s42": {
    "repo": "elaybe/mining-cache", "repo_type": "dataset",
    "subfolder": "run25pct_v2/ce-rerank-hybrid-mined/adapter"}}
_adapters_file = os.environ.get("BENCH_ADAPTERS_FILE")
ADAPTERS = (json.load(open(_adapters_file)) if _adapters_file else
            json.loads(os.environ.get("BENCH_ADAPTERS", "null"))) or DEFAULT_ADAPTERS
_shard = os.environ.get("BENCH_SHARD", "").strip()
SHARD = tuple(int(x) for x in _shard.split("/")) if _shard else None     # (k, n)
RETRIEVE_DEPTH, HYBRID_ALPHA, HYBRID_PROTECT = 50, 0.5, 5
SETTINGS_NAME = "baseline"           # Meilisearch settings, as in the Dev runs (defined in cell 6 of the runner, not exec'd here)
DENSE_REPO = "elaybe/qwen06-lora-100pct-s42"
CACHE_REPO = os.environ.get("HF_CACHE_REPO", "elaybe/mining-cache")
SCORE_CHUNK_QUERIES = 500            # checkpoint granularity (500 queries = 25,000 pairs)
# Pairs scored per minute: 4,800 was measured on a Kaggle T4; the 24 GB value is an unmeasured guess for an RTX 4090.
PAIRS_PER_MIN = 4800 if GPU_MEMORY_GB < 20 else 20000

RCFG = load_rerank_config("configs/train/rerank_screen_5pct.yaml")
RCFG = RCFG.replace(score_batch_size=128 if GPU_MEMORY_GB >= 20 else 64)
TAG = f"bench_{'rehearsal' if REHEARSAL else (N_QUERIES or 'all')}_s{BENCH_SEED}"
OUT = f"{BASE}/{TAG}"
os.makedirs(OUT, exist_ok=True)

signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError("time budget exceeded")))
signal.alarm(TIME_BUDGET_S)
T0 = time.time()


def push_to_hf(paths, note):
    """Best-effort upload to the private cache dataset repo; never kills the run."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(f"[hf] {note}: skipped, HF_TOKEN is not set (files stay in {OUT})", flush=True)
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(CACHE_REPO, repo_type="dataset", private=True, exist_ok=True)
        for p in paths:
            if os.path.exists(p):
                dest = f"{TAG}/{os.path.basename(p.rstrip('/'))}"
                (api.upload_folder if os.path.isdir(p) else api.upload_file)(
                    **({"folder_path": p} if os.path.isdir(p) else {"path_or_fileobj": p}),
                    path_in_repo=dest, repo_id=CACHE_REPO, repo_type="dataset")
        print(f"[hf] {note}: pushed to {CACHE_REPO}/{TAG}", flush=True)
    except Exception as exc:
        print(f"[hf] {note}: upload failed ({type(exc).__name__}: {exc})", flush=True)


def restore_checkpoints():
    """Pulls score chunks of an earlier, interrupted session of the same TAG (best effort)."""
    try:
        from huggingface_hub import snapshot_download
        got = snapshot_download(repo_id=CACHE_REPO, repo_type="dataset", token=os.environ["HF_TOKEN"],
                                allow_patterns=[f"{TAG}/scores_*.json", f"{TAG}/hybrid_lists.json"],
                                local_dir=f"{OUT}/_restore")
        src = os.path.join(got, TAG)
        if os.path.isdir(src):
            for f in os.listdir(src):
                os.replace(os.path.join(src, f), os.path.join(OUT, f))
            print(f"restored {len(os.listdir(src))} checkpoint files from HF", flush=True)
    except Exception as exc:
        print(f"no earlier checkpoints restored ({type(exc).__name__})", flush=True)


def _adapter_folders_in_repo(spec):
    """Folders of the repo that hold an adapter_model.safetensors (used only to explain a wrong path)."""
    try:
        from huggingface_hub import HfApi
        files = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files(spec["repo"], repo_type=spec.get("repo_type", "model"))
        return sorted({os.path.dirname(f) for f in files if f.endswith("adapter_model.safetensors")})
    except Exception as exc:
        return [f"(could not list {spec['repo']}: {type(exc).__name__})"]


def resolve_adapter(name, spec):
    if spec.get("zero_shot"):
        return None                  # base Qwen3-Reranker without any adapter
    if "path" in spec:
        local = spec["path"]
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo_id=spec["repo"], repo_type=spec.get("repo_type", "model"),
                                 token=os.environ["HF_TOKEN"], allow_patterns=[f"{spec['subfolder']}/*"])
        local = os.path.join(root, spec["subfolder"])
    if not os.path.isfile(os.path.join(local, "adapter_model.safetensors")):
        hint = "" if "path" in spec else f" Adapter folders that do exist in {spec['repo']}: {_adapter_folders_in_repo(spec)}"
        raise FileNotFoundError(f"{name}: no adapter_model.safetensors in {local}.{hint}")
    return local


# ---- Early check: every adapter must resolve BEFORE any heavy work (retrieval alone takes ~30 min) ------------------
# A wrong repo/subfolder or a token without access stops the run here, in seconds, with a readable message.
ADAPTER_DIRS = {}
for _name, _spec in ADAPTERS.items():
    ADAPTER_DIRS[_name] = resolve_adapter(_name, _spec)
    print(f"[preflight] adapter {_name}: OK ({ADAPTER_DIRS[_name] or 'zero-shot base model, no adapter'})", flush=True)

try:
    restore_checkpoints()

    # ---- 2. Benchmark queries: the same deterministic subsample for every system ------------------------------------
    lab = Lab.from_config("configs/presto_ref_finetuned.yaml", out_dir=f"{OUT}/lab")
    pre = get_preprocessor(PROTOCOL["preprocess"])
    run_overrides = {**PROTOCOL, "n_queries": N_QUERIES, "seed": BENCH_SEED}
    cfg = lab.base.replace(name="eval-queries", **run_overrides)
    eval_q = lab.eval_queries(cfg)                     # same function Lab.run uses, so the query set is identical
    queries_raw = eval_q["query"].astype(str).tolist()
    n_q = len(queries_raw)
    corpus_ids = lab.corpus["item_id"].astype(str).tolist()
    corpus_texts = lab.corpus["name"].astype(str).tolist()
    text_by_id = dict(zip(corpus_ids, corpus_texts))
    est_min = n_q * RETRIEVE_DEPTH / PAIRS_PER_MIN
    print(f"benchmark queries: {n_q:,} of {len(lab.queries):,} | adapters: {list(ADAPTERS)} | "
          f"estimated GPU time: retrieval ~30 min + reranking {est_min:.0f} min per adapter "
          f"= ~{(30 + est_min * len(ADAPTERS)) / 60:.1f} h", flush=True)

    # ---- 3. Hybrid Fusion top-50 over the benchmark corpus (cached; a restart reuses it) -------------------------------
    hybrid_path = f"{OUT}/hybrid_lists.json"
    if os.path.exists(hybrid_path):
        hybrid = json.load(open(hybrid_path))
        assert len(hybrid) == n_q, "saved Hybrid Fusion lists do not match the current query sample"
        print(f"reusing saved Hybrid Fusion lists for {n_q:,} queries", flush=True)
    else:
        revision = __import__("huggingface_hub").HfApi(token=os.environ["HF_TOKEN"]).model_info(DENSE_REPO).sha
        dense_model = load_trained_model(DENSE_REPO, PROTOCOL["max_seq_length"], revision=revision)
        enc = LoadedModelEncoder(dense_model)
        t = time.time()
        d_emb = enc.encode([pre(x) for x in corpus_texts], is_query=False)
        q_emb = enc.encode([pre(x) for x in queries_raw], is_query=True)
        print(f"encoded {len(corpus_texts):,} products and {n_q:,} queries ({(time.time() - t) / 60:.1f} min)", flush=True)
        del dense_model, enc; gc.collect(); torch.cuda.empty_cache()

        safe_ids = [f"p{i}" for i in range(len(corpus_ids))]     # Meilisearch ids: alphanumeric only
        frame_ = pd.DataFrame({"item_id": safe_ids, "name": corpus_texts})
        server = serve(MEILI_BINARY, data_dir="meili_bench", fresh=True)
        searcher = MeiliSearcher.build(server, frame_, SETTINGS[SETTINGS_NAME], settings_name=SETTINGS_NAME,
                                       index=f"{DEFAULT_INDEX}_bench", preprocess=pre)
        lex_raw = WatchdogRetriever(server, searcher, len(corpus_ids))([pre(x) for x in queries_raw], RETRIEVE_DEPTH)
        lexical = [[(corpus_ids[int(str(i)[1:])], sc) for i, sc in lst] for lst in lex_raw]
        rows = search(q_emb, d_emb, RETRIEVE_DEPTH)
        sims = np.einsum("qd,qkd->qk", q_emb, d_emb[rows])
        dense = [[(corpus_ids[r], float(s)) for r, s in zip(rr, ss)] for rr, ss in zip(rows, sims)]
        server.stop()
        hybrid = [hybrid_fusion(d, l, RETRIEVE_DEPTH, HYBRID_ALPHA, HYBRID_PROTECT) for d, l in zip(dense, lexical)]
        hybrid = [[str(i) for i in ids] for ids in hybrid]
        json.dump(hybrid, open(hybrid_path, "w"))
        json.dump({"dense": dense, "lexical": lexical}, open(f"{OUT}/raw_lists_top{RETRIEVE_DEPTH}.json", "w"))
        push_to_hf([hybrid_path], "hybrid fusion lists")
        del d_emb, q_emb; gc.collect(); torch.cuda.empty_cache()
    unknown = {i for ids in hybrid for i in ids} - set(corpus_ids)
    assert not unknown, f"{len(unknown)} candidate ids are not in the corpus"
    cands = [[(i, text_by_id[i]) for i in ids] for ids in hybrid]

    # ---- 4. Reranker scores per adapter (chunked, resumable, finite-checked) ----------------------------------------
    def score_adapter(name, adapter_dir):
        rr = Reranker(RCFG.model, adapter=adapter_dir, max_length=RCFG.max_length, instruction=RCFG.instruction)
        scores = []
        for c0 in range(0, n_q, SCORE_CHUNK_QUERIES):
            path = f"{OUT}/scores_{name}_{c0}.json"
            if SHARD and (c0 // SCORE_CHUNK_QUERIES) % SHARD[1] != SHARD[0]:
                continue                     # another GPU's chunk
            if os.path.exists(path):
                chunk = json.load(open(path))
            else:
                chunk = rr.score_candidates(queries_raw[c0:c0 + SCORE_CHUNK_QUERIES],
                                            cands[c0:c0 + SCORE_CHUNK_QUERIES], RCFG.score_batch_size)
                n_bad = sum(1 for row in chunk for v in row if not np.isfinite(v))
                assert n_bad == 0, f"{name}: {n_bad} non-finite reranker scores in chunk {c0}"
                json.dump(chunk, open(path, "w"))
                push_to_hf([path], f"chunk {c0} of {name}")      # progress is visible on HF, chunk by chunk
            scores.extend(chunk)
            print(f"[{name}] {min(c0 + SCORE_CHUNK_QUERIES, n_q):,}/{n_q:,} queries | "
                  f"{(time.time() - T0) / 60:.0f} min since start", flush=True)
        del rr; gc.collect(); torch.cuda.empty_cache()
        return scores

    def minmax(xs):
        lo, hi = min(xs), max(xs)
        return [(x - lo) / (hi - lo) if hi > lo else 1.0 for x in xs]

    def rank_by_reranker(scores):
        return [[c[0] for _, c in sorted(zip(s, cs), key=lambda t: (-t[0], t[1][0]))] for s, cs in zip(scores, cands)]

    def rank_by_fusion(scores, w):
        out = []
        for s, cs in zip(scores, cands):
            rn, hy = minmax(s), [(len(cs) - r) / len(cs) for r in range(len(cs))]
            order = sorted(range(len(cs)), key=lambda j: (-(w * rn[j] + (1 - w) * hy[j]), j))
            out.append([cs[j][0] for j in order])
        return out

    rankings = {"hybrid-fusion": hybrid}
    for name, spec in ADAPTERS.items():
        scores = score_adapter(name, ADAPTER_DIRS[name])
        push_to_hf([f for f in (os.path.join(OUT, x) for x in os.listdir(OUT)) if f"scores_{name}_" in f],
                   f"scores of {name}")
        if SHARD:
            continue
        rankings[f"{name}-rerank"] = rank_by_reranker(scores)
        rankings[f"{name}-fusion-w{FUSION_W}"] = rank_by_fusion(scores, FUSION_W)
    if SHARD:
        print(f"shard {SHARD[0]}/{SHARD[1]} done; run once more without BENCH_SHARD to evaluate", flush=True)
        raise SystemExit(0)

    # ---- 5. Official scoring (benchmark's evaluate.py, per-query) ----------------------------------------------------
    run_names, reports = {}, {}
    for system, ranked in rankings.items():
        run = f"{TAG}-{system}"
        run_names[system] = run
        reports[system] = lab.run(run, per_query=True, retriever=(lambda q, k, r=ranked: r),
                                  model=system, overwrite=True, **run_overrides)["overall"]
    summary = {s: {m: round(float(v), 4) for m, v in rep.items() if m in ("nDCG@10", "Recall@10", "MRR@10", "Recall@50")}
               for s, rep in reports.items()}
    print("results:", json.dumps(summary), flush=True)

    # ---- 6. Paired comparisons (same queries, 95% interval of the mean difference) ----------------------------------
    pairs = [("hybrid-fusion", s) for s in rankings if s != "hybrid-fusion"]
    names = list(ADAPTERS)
    for kind in ("rerank", f"fusion-w{FUSION_W}"):
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pairs.append((f"{names[i]}-{kind}", f"{names[j]}-{kind}"))
    tables = []
    for a, b in pairs:
        table = paired_compare(lab.out_dir, run_names[a], run_names[b], n_resamples=2000, seed=42)
        table.insert(0, "pair", f"{a} -> {b}")
        tables.append(table)
        print(f"\n== {b} minus {a} ==\n{table.drop(columns=['pair']).to_string(index=False)}", flush=True)
    pd.concat(tables).to_csv(f"{OUT}/paired_comparisons.csv", index=False)
    json.dump({"tag": TAG, "n_queries": n_q, "seed": BENCH_SEED, "fusion_weight": FUSION_W,
               "adapters": ADAPTERS, "results": summary, "minutes_total": round((time.time() - T0) / 60, 1),
               "rehearsal": REHEARSAL}, open(f"{OUT}/benchmark_record.json", "w"), indent=1)
    push_to_hf([f"{OUT}/benchmark_record.json", f"{OUT}/paired_comparisons.csv"], "benchmark results")
    print("final:", json.dumps(summary), flush=True)
finally:
    signal.alarm(0)
