# kero-embed dense top-50 on the full benchmark, original queries vs. filler-cleaned queries.
#
# Encodes the benchmark corpus once with kero-embed-100pct-s42 (same preprocessing and model as the bench_all_s42
# run), then the queries twice: as they are, and with the words in configs/bench/filler_words.txt removed (a query
# made only of filler words is kept as it is). Saves both dense top-50 lists with scores and pushes them to the
# cache dataset repo under bench_dense_cleaned/. Fusion with Meilisearch and evaluation run on CPU afterwards.
# The original-query lists are a control: they must match bench_all_s42/final_backup/raw_lists_top50.json.
import os, json, time, gc

BASE = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/workspace"
_here = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(_here, "..", "vast", "run_kero_rerank_25pct.py"), encoding="utf-8").read()
exec(compile(_src.split("# ---- cell 6")[0].replace("/workspace", BASE), "runner_setup", "exec"), globals())

import numpy as np
from src.lab import Lab
from src.lab.search import search
from src.lab.encoders import LoadedModelEncoder
from src.lab.sealed_benchmark import PROTOCOL
from src.preprocessing import get_preprocessor
from src.train.finetune import load_trained_model

DENSE_REPO = "elaybe/kero-embed-100pct-s42"
CACHE_REPO = os.environ.get("HF_CACHE_REPO", "elaybe/kero-mining-cache")
DEPTH = 50
OUT = f"{BASE}/bench_dense_cleaned"
os.makedirs(OUT, exist_ok=True)
FILLER = set(open("configs/bench/filler_words.txt", encoding="utf-8").read().split())


def clean(q: str) -> str:
    kept = [w for w in q.split() if w not in FILLER]
    return " ".join(kept) if kept else q


lab = Lab.from_config("configs/presto_ref_finetuned.yaml", out_dir=f"{OUT}/lab")
pre = get_preprocessor(PROTOCOL["preprocess"])
cfg = lab.base.replace(name="eval-queries", **{**PROTOCOL, "n_queries": None, "seed": 42})
eval_q = lab.eval_queries(cfg)
qids = eval_q["query_id"].astype(str).tolist()
raw = eval_q["query"].astype(str).tolist()
cleaned = [clean(q) for q in raw]
print(f"{len(raw):,} queries, {sum(a != ' '.join(b.split()) for a, b in zip(cleaned, raw)):,} changed by cleaning", flush=True)
corpus_ids = lab.corpus["item_id"].astype(str).tolist()
corpus_texts = lab.corpus["name"].astype(str).tolist()

revision = __import__("huggingface_hub").HfApi(token=os.environ["HF_TOKEN"]).model_info(DENSE_REPO).sha
enc = LoadedModelEncoder(load_trained_model(DENSE_REPO, PROTOCOL["max_seq_length"], revision=revision))
t = time.time()
d_emb = enc.encode([pre(x) for x in corpus_texts], is_query=False)
print(f"encoded {len(corpus_texts):,} products ({(time.time() - t) / 60:.1f} min)", flush=True)
for name, texts in (("original", raw), ("cleaned", cleaned)):
    q_emb = enc.encode([pre(x) for x in texts], is_query=True)
    rows = search(q_emb, d_emb, DEPTH)
    sims = np.einsum("qd,qkd->qk", q_emb, d_emb[rows])
    dense = [[(corpus_ids[r], float(s)) for r, s in zip(rr, ss)] for rr, ss in zip(rows, sims)]
    path = f"{OUT}/dense_{name}_top{DEPTH}.json"
    json.dump({"query_id": qids, "query": texts, "dense": dense}, open(path, "w"), ensure_ascii=False)
    print(f"saved {path}", flush=True)
    del q_emb; gc.collect()

from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
for f in sorted(os.listdir(OUT)):
    if f.endswith(".json"):
        api.upload_file(path_or_fileobj=f"{OUT}/{f}", path_in_repo=f"bench_dense_cleaned/{f}",
                        repo_id=CACHE_REPO, repo_type="dataset")
        print(f"[hf] pushed bench_dense_cleaned/{f}", flush=True)
print("done", flush=True)
