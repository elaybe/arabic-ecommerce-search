"""Benchmark access: download from Hugging Face and load into DataFrames.

The benchmark (prestoai/arabic-ecom-search-bench) ships its own `evaluate.py`; that file is
the official scorer used for every reported number (PES rule R10).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def download_benchmark(repo: str = "prestoai/arabic-ecom-search-bench") -> Path:
    """Downloads corpus, queries, candidates and evaluate.py; returns the local root."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            allow_patterns=["data/*.jsonl", "data/qrels.tsv", "data/meta.json", "evaluate.py"],
        )
    )


def load_training_queries(repo: str = "prestoai/arabic-ecom-data",
                          subsets=("pairs_with_negatives", "positives")) -> list[str]:
    """Distinct training queries (train splits of the given subsets) for the leakage check.

    Needs `pip install datasets`. Column `user_query` is the Arabic query text. The dataset is
    gated: accept its terms on the Hugging Face page and expose a token in the HF_TOKEN
    environment variable (the `datasets` library reads it automatically).
    """
    from datasets import load_dataset

    queries: set[str] = set()
    for subset in subsets:
        queries.update(str(q) for q in load_dataset(repo, subset, split="train")["user_query"])
    return sorted(queries)


def load_benchmark(bench_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (corpus[item_id, name], queries[query_id, query]) with string ids."""
    data_dir = Path(bench_dir) / "data"
    corpus = pd.read_json(data_dir / "corpus.jsonl", lines=True, dtype=False)
    queries = pd.read_json(data_dir / "queries.jsonl", lines=True, dtype=False)
    if not {"item_id", "name"} <= set(corpus.columns):
        raise ValueError(f"unexpected corpus columns: {list(corpus.columns)}")
    if not {"query_id", "query"} <= set(queries.columns):
        raise ValueError(f"unexpected query columns: {list(queries.columns)}")
    corpus["item_id"] = corpus["item_id"].astype(str)
    queries["query_id"] = queries["query_id"].astype(str)
    return corpus, queries
