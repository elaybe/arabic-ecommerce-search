"""Save embeddings to disk and publish them to the Hugging Face Hub (PES rule R15).

A published folder (a Hub *dataset* repo, private by default) contains:
    corpus_embeddings.npy   (n_products, dim)  one row per product, L2-normalized
    corpus_item_ids.json    product ids, same order as the rows above
    query_embeddings.npy    (n_queries, dim)   ALL benchmark queries
    query_ids.json          query ids, same order
    query_splits.json       "train" | "dev" | "test" per query (PES split, by raw query text)
    metadata.json           model, preprocessing, config, data fingerprint, git commit, shapes
    README.md               dataset card generated from the metadata

Usage:
    folder = lab.embeddings(push=True)                    # encode, save, push (private)
    data = load_embeddings("<user>/<repo>")               # later: no re-encoding needed
    data["corpus"], data["queries"], data["meta"]
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

DTYPES = ("float32", "float16")


def slugify(text: str) -> str:
    """Lowercase letters, digits and dots, everything else becomes one dash."""
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def model_slug(model: str) -> str:
    """Last path component of a model id or local path: 'Qwen/Qwen3-Embedding-0.6B' -> 'qwen3-embedding-0.6b'."""
    return slugify(model.rstrip("/").split("/")[-1])


def default_slug(cfg) -> str:
    """Descriptive repo name without owner, e.g. 'qwen3-embedding-0.6b-level0-bench-embeddings'."""
    return f"{model_slug(cfg.model)}-{slugify(cfg.preprocess)}-bench-embeddings"


def hf_username(api) -> str:
    """Hub user name of the token in use."""
    return api.whoami()["name"]


def build_card(meta: dict, slug: str) -> str:
    """Dataset card (README.md) generated from the metadata."""
    cfg = meta["config"]
    return f"""---
pretty_name: {slug}
tags:
- embeddings
- arabic
- e-commerce
- retrieval
---

# {slug}

Pre-computed embeddings of the ArabicEcomSearchBench corpus and queries, produced by
`{cfg['model']}` with preprocessing `{cfg['preprocess']}`.

| Item | Value |
|---|---|
| Products | {meta['n_products']:,} |
| Queries (all splits) | {meta['n_queries']:,} |
| Dimension | {meta['dim']} |
| Stored dtype | {meta['dtype']} |
| Max norm deviation from 1 | {meta['max_norm_deviation']:.2e} |
| max_seq_length | {cfg['max_seq_length']} |
| Query prompt | the model's own "query" prompt if it defines one; products are encoded plain |
| Data fingerprint | `{meta['data_fingerprint']}` |
| Code commit | `{meta['git']['commit']}` (dirty: {meta['git']['dirty']}) |

Vectors are L2-normalized, so cosine similarity is a dot product: `scores = q @ d.T`.
Rows are aligned with `corpus_item_ids.json` and `query_ids.json`; `query_splits.json` gives
the Dev/Test split used by the experiments.

These vectors derive from the benchmark data (research and evaluation use). Check the benchmark's
terms before making this repository public.
"""


def save_embeddings(folder, cfg, corpus_ids, corpus_emb, query_ids, query_splits, query_emb,
                    extra: dict, dtype: str = "float32") -> dict:
    """Writes the folder described in the module docstring and returns the metadata."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    corpus_emb, query_emb = np.asarray(corpus_emb), np.asarray(query_emb)
    if len(corpus_emb) != len(corpus_ids) or len(query_emb) != len(query_ids):
        raise ValueError("embeddings and ids must have the same length")
    if len(query_splits) != len(query_ids):
        raise ValueError("query_splits and query_ids must have the same length")
    if corpus_emb.shape[1] != query_emb.shape[1]:
        raise ValueError("corpus and query embeddings must have the same dimension")
    if not (np.isfinite(corpus_emb).all() and np.isfinite(query_emb).all()):
        raise ValueError("embeddings contain NaN or infinite values")

    norms = np.concatenate([np.linalg.norm(corpus_emb, axis=1), np.linalg.norm(query_emb, axis=1)])
    meta = {
        **extra,
        "config": cfg.to_dict(),
        "n_products": int(len(corpus_ids)),
        "n_queries": int(len(query_ids)),
        "dim": int(corpus_emb.shape[1]),
        "dtype": dtype,
        "max_norm_deviation": float(np.abs(norms - 1.0).max()),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "corpus_embeddings.npy", corpus_emb.astype(dtype))
    np.save(folder / "query_embeddings.npy", query_emb.astype(dtype))
    for fname, values in (("corpus_item_ids.json", corpus_ids), ("query_ids.json", query_ids),
                          ("query_splits.json", query_splits)):
        (folder / fname).write_text(json.dumps([str(v) for v in values], ensure_ascii=False),
                                    encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    (folder / "README.md").write_text(build_card(meta, folder.name), encoding="utf-8")
    return meta


def push_folder(folder, repo_id: str, api, private: bool = True,
                commit_message: str = "Add embeddings") -> str:
    """Creates the dataset repo if needed and uploads the folder. Returns the repo URL."""
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="dataset",
                          commit_message=commit_message)
    except Exception as exc:
        text = str(exc)
        if "403" in text or "401" in text or "Unauthorized" in text or "Forbidden" in text:
            raise PermissionError(
                "Hugging Face refused the upload. The HF_TOKEN needs WRITE permission "
                "(create a token with role 'Write' and attach it as the Kaggle secret HF_TOKEN)."
            ) from exc
        raise
    return f"https://huggingface.co/datasets/{repo_id}"


def build_model_card(record: dict, repo_name: str) -> str:
    """Model card (README.md) for a trained run, generated from its record."""
    cfg = record["config"]
    real, easy = record["means"]["realistic"], record["means"]["easy"]
    train = record.get("train", {})
    git = record["git"]
    return f"""---
library_name: sentence-transformers
base_model: {cfg['model']}
pipeline_tag: sentence-similarity
tags:
- sentence-transformers
- embeddings
- arabic
- e-commerce
- retrieval
- lora
---

# {repo_name}

LoRA fine-tune of `{cfg['model']}` for Arabic e-commerce search. Run name: `{record['name']}`.

## Training

| Item | Value |
|---|---|
| Training rows / queries | {record.get('n_train_rows_used', 0):,} / {record.get('n_train_queries_used', 0):,} ({100 * cfg['sample_frac']:.1f}% of Train queries) |
| Steps | {train.get('steps')} |
| Seed | {cfg['seed']} |
| LoRA | r={cfg['lora_r']}, alpha={cfg['lora_alpha']}, dropout={cfg['lora_dropout']}, targets {', '.join(cfg['lora_target_modules'])} |
| Batch / learning rate / epochs | {cfg['batch_size']} / {cfg['learning_rate']} / {cfg['epochs']} |
| max_seq_length | {cfg['max_seq_length']} |
| Loss | in-batch negatives (MultipleNegativesRankingLoss), chunk size {cfg['loss_mini_batch_size']} |

## Internal Dev exam (queries and products unseen in training)

| View | nDCG@10 | Recall@10 | MRR@10 | Recall@50 |
|---|---|---|---|---|
| realistic | {real['nDCG@10']:.4f} | {real['Recall@10']:.4f} | {real['MRR@10']:.4f} | {real['Recall@50']:.4f} |
| easy | {easy['nDCG@10']:.4f} | {easy['Recall@10']:.4f} | {easy['MRR@10']:.4f} | {easy['Recall@50']:.4f} |

Scored only on an internal Dev exam built from the training dataset; no benchmark number is claimed here.
Relevance labels are binary and incomplete, so compare only against runs on the same exam.

## Provenance

| Item | Value |
|---|---|
| Config hash | `{record.get('train_config_hash')}` |
| Split fingerprint | `{record['split_fingerprint']}` |
| Exam fingerprint | `{record['exam_fingerprint']}` |
| Code commit | `{git['commit']}` (dirty: {git['dirty']}) |

## Usage

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("<user>/{repo_name}")
queries = model.encode(["..."], prompt_name="query", normalize_embeddings=True)
products = model.encode(["..."], normalize_embeddings=True)
```

Trained on rows of the gated dataset `prestoai/arabic-ecom-data`. Keep this repository private unless the
dataset terms and the base model license allow otherwise.
"""


def push_model_folder(folder, repo_id: str, api, private: bool = True,
                      commit_message: str = "Add model") -> dict:
    """Creates the model repo if needed and uploads the folder. Returns {"url", "revision"}.

    Raises:
        PermissionError: if the token cannot write, or the repo already exists as PUBLIC while a
            private upload was requested (nothing is uploaded in that case).
    """
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        if private and not api.repo_info(repo_id=repo_id, repo_type="model").private:
            raise PermissionError(f"{repo_id} already exists and is PUBLIC; refusing to upload into it. "
                                  "Make it private on the Hub or choose another repo_id.")
        info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                                 commit_message=commit_message)
    except PermissionError:
        raise
    except Exception as exc:
        text = str(exc)
        if "403" in text or "401" in text or "Unauthorized" in text or "Forbidden" in text:
            raise PermissionError(
                "Hugging Face refused the upload. The token needs WRITE permission "
                "(create a token with role 'Write' and attach it as the Kaggle secret HF_WRITE_TOKEN)."
            ) from exc
        raise
    return {"url": f"https://huggingface.co/{repo_id}", "revision": getattr(info, "oid", None)}


def load_embeddings(source, token: str | None = None) -> dict:
    """Loads a saved folder, or downloads a Hub dataset repo ('<user>/<repo>') first.

    Returns {"corpus": {"ids", "embeddings"}, "queries": {"ids", "splits", "embeddings"}, "meta"}.
    """
    folder = Path(source)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(repo_id=str(source), repo_type="dataset", token=token))

    def ids(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    return {
        "corpus": {"ids": ids("corpus_item_ids.json"),
                   "embeddings": np.load(folder / "corpus_embeddings.npy")},
        "queries": {"ids": ids("query_ids.json"), "splits": ids("query_splits.json"),
                    "embeddings": np.load(folder / "query_embeddings.npy")},
        "meta": json.loads((folder / "metadata.json").read_text(encoding="utf-8")),
    }
