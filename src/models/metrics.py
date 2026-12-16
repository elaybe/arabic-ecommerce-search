"""Retrieval evaluation metrics for the Arabic e-commerce search project.

Usage:
    from src.models.metrics import retrieve_top_k, evaluate_ranking

    top_ids = retrieve_top_k(query_emb, product_emb, product_ids, k=100)
    report = evaluate_ranking(top_ids, relevant_sets, ks=(1, 10, 100))

Design notes:
    - Relevance is binary. A query may have one or several relevant product ids.
    - "Strict" evaluation uses the labeled product ids only. "Lenient" evaluation
      (see build_lenient_relevant_sets) also accepts any product whose normalized
      name is identical to a labeled one, because the catalog contains products
      with the same name and different product_id.
    - Every function is deterministic and uses numpy only.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

DEFAULT_KS = (1, 5, 10, 50, 100)
NDCG_CUTOFF = 10
MRR_CUTOFF = 10


def retrieve_top_k(
    query_emb: np.ndarray,
    product_emb: np.ndarray,
    product_ids: Sequence,
    k: int = 100,
    batch_size: int = 512,
) -> np.ndarray:
    """Returns the ids of the top-k products per query, best first.

    Embeddings are L2-normalized here, so the score is cosine similarity.
    Queries are processed in batches to keep memory bounded for large catalogs.

    Args:
        query_emb: Array of shape (n_queries, dim).
        product_emb: Array of shape (n_products, dim).
        product_ids: Sequence of length n_products, aligned with product_emb rows.
        k: Number of results to keep per query.
        batch_size: Number of queries scored per matrix multiplication.

    Returns:
        Object array of shape (n_queries, k) holding product ids.
    """
    product_ids = np.asarray(product_ids)
    if product_emb.shape[0] != len(product_ids):
        raise ValueError("product_emb rows and product_ids must have the same length")
    k = min(k, product_emb.shape[0])

    q = _l2_normalize(query_emb)
    p = _l2_normalize(product_emb)

    results = np.empty((q.shape[0], k), dtype=product_ids.dtype)
    for start in range(0, q.shape[0], batch_size):
        scores = q[start : start + batch_size] @ p.T
        # argpartition finds the top-k unordered, then we sort only those k.
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1)
        results[start : start + batch_size] = product_ids[
            np.take_along_axis(part, order, axis=1)
        ]
    return results


def first_relevant_rank(
    top_ids: np.ndarray, relevant_sets: Sequence[Iterable]
) -> np.ndarray:
    """Returns the 1-based rank of the first relevant hit per query.

    Queries with no relevant product inside the retrieved list get rank 0
    (meaning "not found").
    """
    if len(top_ids) != len(relevant_sets):
        raise ValueError("top_ids and relevant_sets must have the same length")

    ranks = np.zeros(len(top_ids), dtype=np.int64)
    for i, (row, relevant) in enumerate(zip(top_ids, relevant_sets)):
        relevant = set(relevant)
        for position, pid in enumerate(row, start=1):
            if pid in relevant:
                ranks[i] = position
                break
    return ranks


def per_query_scores(
    top_ids: np.ndarray,
    relevant_sets: Sequence[Iterable],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, np.ndarray]:
    """Computes one score per query for every metric.

    Keeping per-query values (instead of only averages) lets us slice by query
    type and compute bootstrap confidence intervals.

    Returns:
        Dict with keys recall@K for each K, "mrr@10" and "ndcg@10", each an array
        of shape (n_queries,).
    """
    relevant_sets = [set(r) for r in relevant_sets]
    ranks = first_relevant_rank(top_ids, relevant_sets)
    found = ranks > 0

    scores: dict[str, np.ndarray] = {}

    for k in ks:
        # Recall@K with possibly several relevant items: fraction retrieved in top K.
        recalls = np.zeros(len(top_ids))
        for i, (row, relevant) in enumerate(zip(top_ids, relevant_sets)):
            if relevant:
                hits = len(relevant.intersection(row[:k]))
                recalls[i] = hits / len(relevant)
        scores[f"recall@{k}"] = recalls

    safe_ranks = np.where(found, ranks, 1)
    scores[f"mrr@{MRR_CUTOFF}"] = np.where(
        found & (ranks <= MRR_CUTOFF), 1.0 / safe_ranks, 0.0
    )

    ndcg = np.zeros(len(top_ids))
    for i, (row, relevant) in enumerate(zip(top_ids, relevant_sets)):
        if not relevant:
            continue
        gains = np.array(
            [1.0 if pid in relevant else 0.0 for pid in row[:NDCG_CUTOFF]]
        )
        discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
        dcg = float((gains * discounts).sum())
        ideal_hits = min(len(relevant), NDCG_CUTOFF)
        idcg = float((1.0 / np.log2(np.arange(2, ideal_hits + 2))).sum())
        ndcg[i] = dcg / idcg
    scores[f"ndcg@{NDCG_CUTOFF}"] = ndcg

    return scores


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Returns (mean, lower, upper) using a percentile bootstrap over queries."""
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = values[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])
    return float(values.mean()), float(lower), float(upper)


def paired_bootstrap_diff(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI of the mean difference (b - a) on the same queries.

    If the interval does not contain 0, model B is reliably different from A.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("Both score arrays must cover the same queries")
    return bootstrap_ci(
        scores_b - scores_a,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def evaluate_ranking(
    top_ids: np.ndarray,
    relevant_sets: Sequence[Iterable],
    ks: Sequence[int] = DEFAULT_KS,
    with_ci: bool = True,
) -> dict[str, dict[str, float]]:
    """Aggregates per-query scores into a report.

    Returns:
        Dict mapping metric name to {"mean": ..., "ci_low": ..., "ci_high": ...}.
        CI fields are omitted when with_ci is False.
    """
    report: dict[str, dict[str, float]] = {}
    for name, values in per_query_scores(top_ids, relevant_sets, ks).items():
        if with_ci:
            mean, low, high = bootstrap_ci(values)
            report[name] = {"mean": mean, "ci_low": low, "ci_high": high}
        else:
            report[name] = {"mean": float(values.mean())}
    return report


def evaluate_by_slice(
    top_ids: np.ndarray,
    relevant_sets: Sequence[Iterable],
    slice_labels: Sequence[str],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, dict[str, float]]:
    """Mean of every metric inside each query slice (e.g. "has_digits").

    Args:
        slice_labels: One label per query. Queries sharing a label are grouped.

    Returns:
        Dict mapping slice label to {"n_queries": ..., metric: mean, ...}.
    """
    scores = per_query_scores(top_ids, relevant_sets, ks)
    labels = np.asarray(slice_labels)
    out: dict[str, dict[str, float]] = {}
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        row = {"n_queries": float(mask.sum())}
        row.update({name: float(v[mask].mean()) for name, v in scores.items()})
        out[label] = row
    return out


def build_lenient_relevant_sets(
    strict_relevant: Sequence[Iterable],
    product_ids: Sequence,
    product_names: Sequence[str],
) -> list[set]:
    """Expands each relevant set with all products sharing the same name.

    The catalog contains identical names with different product_id values. Under
    strict evaluation a model that returns an identical-looking duplicate is
    penalized, so the lenient variant accepts every product whose (already
    normalized) name equals the name of a labeled product.

    Args:
        strict_relevant: Labeled relevant product ids per query.
        product_ids: All catalog product ids.
        product_names: Names aligned with product_ids (use the normalized names).

    Returns:
        List of expanded sets, one per query.
    """
    name_to_ids: dict[str, set] = {}
    id_to_name: dict = {}
    for pid, name in zip(product_ids, product_names):
        name_to_ids.setdefault(name, set()).add(pid)
        id_to_name[pid] = name

    expanded = []
    for relevant in strict_relevant:
        group: set = set()
        for pid in relevant:
            group |= name_to_ids.get(id_to_name.get(pid), {pid})
        expanded.append(group)
    return expanded


def format_report(report: dict[str, dict[str, float]]) -> str:
    """Renders a report as aligned plain text for logs and notebooks."""
    lines = []
    for name, stats in report.items():
        if "ci_low" in stats:
            lines.append(
                f"{name:<12} {stats['mean']:.4f}  "
                f"[{stats['ci_low']:.4f}, {stats['ci_high']:.4f}]"
            )
        else:
            lines.append(f"{name:<12} {stats['mean']:.4f}")
    return "\n".join(lines)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)
