"""Overlap check between training queries and evaluation queries (PES rule R4, extended).

The training data (prestoai/arabic-ecom-data) and the benchmark come from the same catalog and
are both LLM-generated, so the same query can appear in both. Any such query inflates the score of
a fine-tuned model without the model getting better, so the overlap is measured and recorded.

Usage:
    from src.data.leakage import query_overlap

    report = query_overlap(train_queries, eval_queries, get_preprocessor("level0"))
    report["eval_fraction_affected"]     # share of evaluation queries also seen in training
"""

from __future__ import annotations

from typing import Callable, Sequence


def query_overlap(
    train_queries: Sequence[str],
    eval_queries: Sequence[str],
    preprocessor: Callable[[str], str] = lambda text: text,
) -> dict:
    """Counts evaluation queries that also occur in the training queries.

    Two levels are reported: "exact" (identical raw text) and "preprocessed" (identical after the
    given preprocessor, which also catches spacing, diacritics and digit variants).

    Returns:
        {"n_train": int, "n_eval": int, "exact": int, "preprocessed": int,
         "eval_fraction_affected": float, "examples": [str, ...]}
        where "exact" and "preprocessed" count evaluation queries (not distinct texts).
    """
    train_exact = set(train_queries)
    train_pre = {str(preprocessor(t)) for t in train_queries}
    exact = pre = 0
    examples: list[str] = []
    for text in eval_queries:
        in_exact = text in train_exact
        in_pre = str(preprocessor(text)) in train_pre
        exact += in_exact
        pre += in_pre
        if in_pre and len(examples) < 5:
            examples.append(text)
    n_eval = len(eval_queries)
    return {
        "n_train": len(train_queries),
        "n_eval": n_eval,
        "exact": exact,
        "preprocessed": pre,
        "eval_fraction_affected": pre / n_eval if n_eval else 0.0,
        "examples": examples,
    }
