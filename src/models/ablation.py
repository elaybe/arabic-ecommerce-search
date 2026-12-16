"""Fast ablation harness: does a preprocessing change help, before any training?

A "variant" is a named preprocessor from src.preprocessing. For every variant the
same retriever runs on the same dev queries, and each variant is compared with a
baseline using paired bootstrap confidence intervals.

Usage (library):
    from src.models.ablation import (
        run_ablation, format_ablation_table, make_tfidf_retriever)

    results = run_ablation(
        queries, product_names, product_ids, relevant_sets,
        retriever=make_tfidf_retriever(),
        variants=("raw", "level0"),
    )
    print(format_ablation_table(results))

Design notes:
    - Queries and the product catalog both go through the same variant
      (symmetric preprocessing), exactly as they would at inference time.
    - Raw dev data is never modified. Only the text fed to the retriever changes.
    - A retriever is any callable (queries, names, product_ids, k) -> top_ids,
      so a TF-IDF baseline, a zero-shot embedding model and a trained model all
      plug into the same harness.
    - The retrievers here are deterministic. For a trained model, repeat the run
      with several seeds to measure the noise floor first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from src.models.metrics import (
    DEFAULT_KS,
    bootstrap_ci,
    paired_bootstrap_diff,
    per_query_scores,
    retrieve_top_k,
)
from src.preprocessing import get_preprocessor

# (queries, product_names, product_ids, k) -> array of top-k product ids per query
Retriever = Callable[[Sequence[str], Sequence[str], Sequence, int], np.ndarray]

DEFAULT_COMPARE_METRICS = ("ndcg@10", "recall@10", "recall@100")


# --------------------------------------------------------------------------- #
# Retrievers
# --------------------------------------------------------------------------- #


def _select_top_k(scores: np.ndarray, product_ids: np.ndarray, k: int) -> np.ndarray:
    """Picks the k best-scoring products per row of a dense score matrix."""
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return product_ids[np.take_along_axis(part, order, axis=1)]


def make_tfidf_retriever(
    ngram_range: tuple[int, int] = (2, 4),
    analyzer: str = "char_wb",
    batch_size: int = 128,
) -> Retriever:
    """Builds a model-free retriever using TF-IDF over character n-grams.

    This is the cheapest meaningful test of a preprocessing change: it runs in
    seconds and is hard to beat on short product names.

    The vectorizer is fitted on the (already preprocessed) product names of each
    call. Lowercasing is disabled on purpose so that the retriever never applies
    hidden normalization that would blur the comparison between variants.
    """

    def retrieve(queries, names, product_ids, k):
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            sublinear_tf=True,
            lowercase=False,
        )
        product_matrix = vectorizer.fit_transform(names)
        query_matrix = vectorizer.transform(queries)

        ids = np.asarray(product_ids)
        top_k = min(k, len(ids))
        results = np.empty((query_matrix.shape[0], top_k), dtype=ids.dtype)
        for start in range(0, query_matrix.shape[0], batch_size):
            chunk = query_matrix[start : start + batch_size]
            scores = (chunk @ product_matrix.T).toarray()
            results[start : start + batch_size] = _select_top_k(scores, ids, top_k)
        return results

    return retrieve


class CachedEncoder:
    """Wraps an encode function and encodes each distinct text only once.

    Across preprocessing variants most product names do not change, so caching
    turns an ablation over a 100k-product catalog from one full encoding per
    variant into one full encoding plus only the changed texts.
    """

    def __init__(self, encode_fn: Callable[[list[str]], np.ndarray]):
        self._encode_fn = encode_fn
        self._cache: dict[str, np.ndarray] = {}
        self.n_encoded = 0  # number of texts actually sent to encode_fn

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vectors = np.asarray(self._encode_fn(missing))
            if len(vectors) != len(missing):
                raise ValueError("encode_fn must return one vector per input text")
            for text, vector in zip(missing, vectors):
                self._cache[text] = vector
            self.n_encoded += len(missing)
        return np.stack([self._cache[t] for t in texts])


def make_embedding_retriever(
    query_encode_fn: Callable[[list[str]], np.ndarray],
    doc_encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    batch_size: int = 512,
) -> Retriever:
    """Builds a dense retriever from encode functions, with per-text caching.

    Args:
        query_encode_fn: list of query texts -> array (n, dim).
        doc_encode_fn: same for product names. Defaults to query_encode_fn.
            Use a separate function when the model needs an instruction prefix
            for queries only.
        batch_size: queries scored per matrix multiplication.

    The returned callable exposes `.query_encoder` and `.doc_encoder`
    (CachedEncoder instances) so callers can inspect how much was encoded.
    """
    query_encoder = CachedEncoder(query_encode_fn)
    doc_encoder = CachedEncoder(doc_encode_fn or query_encode_fn)

    def retrieve(queries, names, product_ids, k):
        return retrieve_top_k(
            query_encoder(queries),
            doc_encoder(names),
            product_ids,
            k=k,
            batch_size=batch_size,
        )

    retrieve.query_encoder = query_encoder
    retrieve.doc_encoder = doc_encoder
    return retrieve


def make_sentence_transformer_encoders(
    model_name: str = "Qwen/Qwen3-Embedding-0.6B",
    batch_size: int = 64,
    device: str | None = None,
):
    """Loads a sentence-transformers model and returns (encode_queries, encode_docs).

    Queries use the model's "query" prompt (instruction prefix); product names are
    encoded as plain documents. Vectors are L2-normalized.

    Note: this needs `sentence-transformers` and a model download, so it is not
    exercised by the unit tests. Verify it once on your GPU before relying on it.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)

    def encode_queries(texts):
        return model.encode(
            list(texts),
            prompt_name="query",
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def encode_docs(texts):
        return model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    return encode_queries, encode_docs


# --------------------------------------------------------------------------- #
# Ablation runner
# --------------------------------------------------------------------------- #


@dataclass
class VariantResult:
    """Outcome of one preprocessing variant."""

    name: str
    means: dict[str, float]
    ci: dict[str, tuple[float, float, float]]
    per_query: dict[str, np.ndarray]
    pct_queries_changed: float
    pct_names_changed: float
    # metric -> (mean difference vs baseline, ci_low, ci_high); empty for baseline
    diff_vs_baseline: dict[str, tuple[float, float, float]] = field(default_factory=dict)


def verdict(diff: tuple[float, float, float]) -> str:
    """Reads a paired-difference interval: better, worse or no clear difference."""
    _, low, high = diff
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    return "no clear difference"


def _available_metrics(ks: Sequence[int], lenient: bool) -> set[str]:
    names = set(per_query_scores(np.empty((0, 1), dtype=object), [], ks))
    if lenient:
        names |= {f"lenient_{n}" for n in names}
    return names


def _pct_changed(before: Sequence, after: Sequence) -> float:
    if not before:
        return 0.0
    return 100.0 * sum(a != b for a, b in zip(before, after)) / len(before)


def run_ablation(
    queries: Sequence[str],
    names: Sequence[str],
    product_ids: Sequence,
    relevant_sets: Sequence,
    retriever: Retriever,
    variants: Sequence[str] = ("raw", "level0"),
    baseline: str = "raw",
    k: int = 100,
    ks: Sequence[int] = DEFAULT_KS,
    compare_metrics: Sequence[str] = DEFAULT_COMPARE_METRICS,
    lenient_relevant_sets: Sequence | None = None,
    seed: int = 42,
) -> list[VariantResult]:
    """Runs the same retriever under several preprocessing variants.

    Args:
        queries: Raw dev queries (never modified).
        names: Raw product names aligned with product_ids.
        product_ids: Catalog product ids.
        relevant_sets: Labeled relevant product ids per query.
        retriever: See Retriever. Receives already-preprocessed texts.
        variants: Names registered in src.preprocessing.
        baseline: Variant every other variant is compared with.
        k: Retrieval depth. Must be at least max(ks) for recall@K to be exact.
        ks: Cutoffs for Recall@K.
        compare_metrics: Metrics for confidence intervals and paired differences.
        lenient_relevant_sets: Optional expanded relevance (see
            metrics.build_lenient_relevant_sets). Adds `lenient_*` metrics.
        seed: Bootstrap seed.

    Returns:
        One VariantResult per variant, baseline first.
    """
    variants = list(dict.fromkeys(variants))
    if baseline not in variants:
        raise ValueError(f"baseline '{baseline}' must be one of the variants {variants}")
    queries, names = list(queries), list(names)
    if len(queries) != len(relevant_sets):
        raise ValueError("queries and relevant_sets must have the same length")
    if len(names) != len(product_ids):
        raise ValueError("names and product_ids must have the same length")
    if k < max(ks):
        raise ValueError(f"k={k} is smaller than max(ks)={max(ks)}")

    valid = _available_metrics(ks, lenient_relevant_sets is not None)
    unknown = [m for m in compare_metrics if m not in valid]
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}. Available: {sorted(valid)}")

    ordered = [baseline] + [v for v in variants if v != baseline]
    results: dict[str, VariantResult] = {}

    for variant in ordered:
        preprocess = get_preprocessor(variant)  # fails early with a helpful message
        prepared_queries = [preprocess(q) for q in queries]
        prepared_names = [preprocess(n) for n in names]

        top_ids = retriever(prepared_queries, prepared_names, product_ids, k)

        scores = per_query_scores(top_ids, relevant_sets, ks)
        if lenient_relevant_sets is not None:
            lenient_scores = per_query_scores(top_ids, lenient_relevant_sets, ks)
            scores.update({f"lenient_{m}": v for m, v in lenient_scores.items()})

        result = VariantResult(
            name=variant,
            means={m: float(v.mean()) for m, v in scores.items()},
            ci={m: bootstrap_ci(scores[m], seed=seed) for m in compare_metrics},
            per_query=scores,
            pct_queries_changed=_pct_changed(queries, prepared_queries),
            pct_names_changed=_pct_changed(names, prepared_names),
        )
        if variant != baseline:
            base = results[baseline]
            result.diff_vs_baseline = {
                m: paired_bootstrap_diff(base.per_query[m], scores[m], seed=seed)
                for m in compare_metrics
            }
        results[variant] = result

    return [results[v] for v in ordered]


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def results_to_rows(
    results: Sequence[VariantResult], compare_metrics: Sequence[str] | None = None
) -> list[dict]:
    """Flattens results into JSON-friendly dictionaries, one per variant."""
    rows = []
    for result in results:
        metrics = compare_metrics or list(result.ci)
        row: dict = {
            "variant": result.name,
            "pct_queries_changed": round(result.pct_queries_changed, 2),
            "pct_names_changed": round(result.pct_names_changed, 2),
        }
        for m in metrics:
            mean, low, high = result.ci[m]
            row[m] = {"mean": mean, "ci_low": low, "ci_high": high}
            if m in result.diff_vs_baseline:
                d_mean, d_low, d_high = result.diff_vs_baseline[m]
                row[m]["diff_vs_baseline"] = {
                    "mean": d_mean,
                    "ci_low": d_low,
                    "ci_high": d_high,
                    "verdict": verdict(result.diff_vs_baseline[m]),
                }
        rows.append(row)
    return rows


def format_ablation_table(
    results: Sequence[VariantResult], primary: str = "ndcg@10"
) -> str:
    """Renders results as aligned plain text.

    The verdict column judges `primary` only: "better" means the paired 95%
    interval of (variant - baseline) lies entirely above zero.
    """
    metrics = list(results[0].ci)
    if primary not in metrics:
        raise ValueError(f"primary metric '{primary}' not in {metrics}")

    widths = {m: max(12, len(m) + 2) for m in metrics}
    header = f"{'variant':<12}" + "".join(f"{m:>{widths[m]}}" for m in metrics)
    header += f"  {'diff ' + primary + ' [95% CI]':<34}{'verdict':<22}{'q_chg%':>8}{'name_chg%':>11}"
    lines = [header, "-" * len(header)]

    for r in results:
        line = f"{r.name:<12}" + "".join(f"{r.ci[m][0]:>{widths[m]}.4f}" for m in metrics)
        if primary in r.diff_vs_baseline:
            d = r.diff_vs_baseline[primary]
            diff_text = f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"
            verdict_text = verdict(d)
        else:
            diff_text, verdict_text = "-", "(baseline)"
        line += f"  {diff_text:<34}{verdict_text:<22}"
        line += f"{r.pct_queries_changed:>8.1f}{r.pct_names_changed:>11.1f}"
        lines.append(line)
    return "\n".join(lines)
