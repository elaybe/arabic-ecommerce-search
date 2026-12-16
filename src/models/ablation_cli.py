"""Command-line entry point for the preprocessing ablation.

Example:
    python run_ablation.py \
        --catalog data/raw/product_catalog.csv \
        --queries data/raw/dev_queries.csv \
        --query-col query --query-id-col product_id \
        --variants raw level0 --retriever tfidf

Queries that appear on several rows are merged into one query whose relevant set
holds every product id listed for it. Dev data is read as-is and never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.ablation import (
    format_ablation_table,
    make_embedding_retriever,
    make_sentence_transformer_encoders,
    make_tfidf_retriever,
    results_to_rows,
    run_ablation,
)
from src.models.metrics import DEFAULT_KS, build_lenient_relevant_sets
from src.preprocessing import get_preprocessor, list_preprocessors


def load_table(path: str) -> pd.DataFrame:
    """Reads a .csv or .parquet file with every column kept as text."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return df


def build_inputs(
    catalog: pd.DataFrame,
    queries: pd.DataFrame,
    id_col: str,
    name_col: str,
    query_col: str,
    query_id_col: str,
    max_queries: int | None = None,
    seed: int = 42,
):
    """Turns two tables into the lists run_ablation expects.

    Returns:
        (query_texts, relevant_sets, product_ids, product_names)
    """
    for df, cols, label in (
        (catalog, [id_col, name_col], "catalog"),
        (queries, [query_col, query_id_col], "queries"),
    ):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"{label} file is missing columns {missing}; has {list(df.columns)}")

    product_ids = catalog[id_col].astype(str).tolist()
    product_names = catalog[name_col].tolist()

    pairs = queries[[query_col, query_id_col]].astype(str).drop_duplicates()
    grouped = pairs.groupby(query_col, sort=False)[query_id_col].apply(set)
    query_texts = grouped.index.tolist()
    relevant_sets = grouped.tolist()

    if max_queries is not None and max_queries < len(query_texts):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(query_texts), size=max_queries, replace=False))
        query_texts = [query_texts[i] for i in keep]
        relevant_sets = [relevant_sets[i] for i in keep]

    known = set(product_ids)
    orphans = sum(1 for rel in relevant_sets if not rel & known)
    if orphans:
        print(f"[warning] {orphans} queries have no relevant id present in the catalog")

    return query_texts, relevant_sets, product_ids, product_names


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocessing ablation on dev queries")
    parser.add_argument("--catalog", required=True, help="catalog .csv/.parquet")
    parser.add_argument("--queries", required=True, help="dev queries .csv/.parquet")
    parser.add_argument("--id-col", default="product_id")
    parser.add_argument("--name-col", default="product_name_ar")
    parser.add_argument("--query-col", default="query")
    parser.add_argument("--query-id-col", default="product_id")
    parser.add_argument("--variants", nargs="+", default=["raw", "level0"],
                        help=f"registered preprocessors: {list_preprocessors()}")
    parser.add_argument("--baseline", default="raw")
    parser.add_argument("--retriever", choices=["tfidf", "qwen3"], default="tfidf")
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--k", type=int, default=max(DEFAULT_KS))
    parser.add_argument("--max-queries", type=int, default=None,
                        help="random subset of queries for a faster run")
    parser.add_argument("--lenient", action="store_true",
                        help="also report metrics where same-name products count as relevant")
    parser.add_argument("--primary", default="ndcg@10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="write results as JSON")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    catalog = load_table(args.catalog)
    queries = load_table(args.queries)
    query_texts, relevant_sets, product_ids, product_names = build_inputs(
        catalog, queries, args.id_col, args.name_col, args.query_col,
        args.query_id_col, args.max_queries, args.seed,
    )
    print(f"[ablation] {len(query_texts):,} queries | {len(product_ids):,} products")

    if args.retriever == "tfidf":
        retriever = make_tfidf_retriever()
    else:
        encode_queries, encode_docs = make_sentence_transformer_encoders(args.model)
        retriever = make_embedding_retriever(encode_queries, encode_docs)

    lenient = None
    if args.lenient:
        # Fixed definition (level0 names) so the metric is comparable across variants.
        level0 = get_preprocessor("level0")
        lenient = build_lenient_relevant_sets(
            relevant_sets, product_ids, [level0(n) for n in product_names]
        )

    # Recall cutoffs must not exceed the retrieval depth, so derive them from --k.
    ks = sorted({c for c in DEFAULT_KS if c <= args.k} | {args.k})
    compare = [args.primary] + [f"recall@{c}" for c in (10, args.k) if c in ks]
    compare = list(dict.fromkeys(compare))
    if lenient is not None:
        compare.append(f"lenient_{args.primary}")

    results = run_ablation(
        query_texts, product_names, product_ids, relevant_sets, retriever,
        variants=args.variants, baseline=args.baseline, k=args.k, ks=ks,
        compare_metrics=compare, lenient_relevant_sets=lenient, seed=args.seed,
    )
    print(format_ablation_table(results, primary=args.primary))

    if args.out:
        Path(args.out).write_text(
            json.dumps(results_to_rows(results), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[ablation] results written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
