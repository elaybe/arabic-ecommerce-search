"""Internal Dev exam built only from the training dataset (PES R16).

The exam answers: "does the model find NEW products for NEW queries?" It never touches the
benchmark. Two views are scored in one pass:

    easy       corpus = Dev products only
    realistic  corpus = Dev products + a sample of Train products used as distractors

The realistic view also shows whether a fine-tuned model prefers products it has seen in
training (`seen_share@10`: share of the top-10 slots taken by Train products).

Relevance is binary and incomplete (LLM-generated pairs), so compare models on the SAME exam and
look at relative changes; absolute numbers are not comparable with the benchmark.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.lab.search import search
from src.models.metrics import paired_bootstrap_diff, per_query_scores

VIEWS = ("realistic", "easy")
DEFAULT_KS = (10, 50)
# (label in the table, key in per_query_scores)
TABLE_ROWS = [
    ("nDCG@10", "ndcg@10"),
    ("Recall@10", "recall@10"),
    ("MRR@10", "mrr@10"),
    ("Recall@50", "recall@50"),
]


@dataclass(frozen=True)
class DevExam:
    """Queries, corpus and relevance. Corpus rows [0, n_dev_products) are Dev products."""

    query_texts: list[str]
    query_keys: list[str]
    relevant: list[frozenset]          # per query: corpus indices of its relevant products
    corpus_texts: list[str]
    corpus_keys: list[str]
    n_dev_products: int
    fingerprint: str = ""

    @property
    def n_queries(self) -> int:
        return len(self.query_texts)


def build_dev_exam(
    frame: pd.DataFrame,
    n_distractors: int = 30000,
    seed: int = 42,
    max_queries: int | None = None,
) -> DevExam:
    """Builds the exam from the frame returned by `build_internal_splits`.

    Distractors are Train products that are NOT known to be relevant to any Dev query. "Known"
    includes rows that were discarded during splitting, otherwise a truly relevant product could be
    counted as a wrong answer.

    Args:
        max_queries: optional cap (random, deterministic) for quick smoke runs.

    Raises:
        ValueError: if the frame has no Dev rows.
    """
    dev = frame[frame["split"] == "dev"]
    if dev.empty:
        raise ValueError("the frame has no dev rows")

    dev_products = dev.drop_duplicates("pkey").sort_values("pkey")
    dev_keys = dev_products["pkey"].tolist()
    index_of = {key: i for i, key in enumerate(dev_keys)}

    first_query = dev.drop_duplicates("qkey").set_index("qkey")["user_query"]
    relevant_by_query = dev.groupby("qkey")["pkey"].agg(lambda s: frozenset(index_of[k] for k in set(s)))
    query_keys = sorted(relevant_by_query.index)
    rng = np.random.default_rng(seed)
    if max_queries is not None and len(query_keys) > max_queries:
        chosen = rng.choice(len(query_keys), max_queries, replace=False)
        query_keys = [query_keys[i] for i in sorted(chosen)]

    blocked = set(frame.loc[frame["qkey"].isin(set(relevant_by_query.index)), "pkey"])
    pool = frame[(frame["split"] == "train") & ~frame["pkey"].isin(blocked)]
    pool = pool.drop_duplicates("pkey").sort_values("pkey")
    n = min(n_distractors, len(pool))
    picked = np.sort(rng.choice(len(pool), n, replace=False)) if n else np.array([], dtype=int)
    distractors = pool.iloc[picked]

    corpus_keys = dev_keys + distractors["pkey"].tolist()
    corpus_texts = dev_products["positive_product_name"].astype(str).tolist() + \
        distractors["positive_product_name"].astype(str).tolist()
    relevant = [relevant_by_query[k] for k in query_keys]

    digest = hashlib.sha256()
    for part in (query_keys, corpus_keys):
        digest.update("\x00".join(part).encode("utf-8"))
        digest.update(b"\x01")
    for rel in relevant:
        digest.update(",".join(map(str, sorted(rel))).encode("utf-8"))
        digest.update(b";")
    return DevExam(
        query_texts=[str(first_query[k]) for k in query_keys],
        query_keys=query_keys,
        relevant=relevant,
        corpus_texts=corpus_texts,
        corpus_keys=corpus_keys,
        n_dev_products=len(dev_keys),
        fingerprint=digest.hexdigest()[:12],
    )


@dataclass
class ExamResult:
    """Per-query scores for each view, plus the seen-product share (realistic view)."""

    scores: dict = field(default_factory=dict)        # view -> metric -> array (n_queries,)
    seen_share_at_10: np.ndarray = field(default_factory=lambda: np.zeros(0))
    exam_fingerprint: str = ""

    def means(self) -> pd.DataFrame:
        """Mean of every metric per view (rows = metric label, columns = views)."""
        data = {view: {label: float(self.scores[view][key].mean()) for label, key in TABLE_ROWS}
                for view in self.scores}
        return pd.DataFrame(data)


def evaluate_exam(encoder, exam: DevExam, ks=DEFAULT_KS, search_k: int = 50) -> ExamResult:
    """Encodes queries and corpus once and scores both views.

    `encoder` is any object with `encode(texts, is_query) -> L2-normalized float32 array`.
    """
    q_emb = encoder.encode(exam.query_texts, True)
    d_emb = encoder.encode(exam.corpus_texts, False)
    result = ExamResult(exam_fingerprint=exam.fingerprint)

    top_all = search(q_emb, d_emb, search_k)
    result.scores["realistic"] = per_query_scores(top_all, exam.relevant, ks)
    result.seen_share_at_10 = (top_all[:, :10] >= exam.n_dev_products).mean(axis=1)

    top_dev = search(q_emb, d_emb[:exam.n_dev_products], search_k)
    result.scores["easy"] = per_query_scores(top_dev, exam.relevant, ks)
    return result


def compare_results(
    base: ExamResult,
    other: ExamResult,
    view: str = "realistic",
    labels: tuple[str, str] = ("Base", "Fine-tuned"),
    n_resamples: int = 2000,
) -> pd.DataFrame:
    """Metric | Base | Fine-tuned | Δ | Relative | CI95 low | CI95 high (paired bootstrap on queries).

    Raises:
        ValueError: if the two results come from different exams.
    """
    if base.exam_fingerprint != other.exam_fingerprint:
        raise ValueError("results come from different exams; compare like with like (R13)")
    rows = []
    for label, key in TABLE_ROWS:
        a, b = base.scores[view][key], other.scores[view][key]
        diff, low, high = paired_bootstrap_diff(a, b, n_resamples=n_resamples)
        rows.append({
            "Metric": label,
            labels[0]: float(a.mean()),
            labels[1]: float(b.mean()),
            "Δ": diff,
            "Relative": diff / float(a.mean()) if a.mean() else float("nan"),
            "CI95 low": low,
            "CI95 high": high,
        })
    return pd.DataFrame(rows)


def pretty_table(table: pd.DataFrame) -> pd.DataFrame:
    """Rounds a `compare_results` table for display; Relative becomes a signed percentage."""
    out = table.copy()
    for column in out.columns:
        if column == "Metric":
            continue
        if column == "Relative":
            out[column] = out[column].map(lambda v: f"{v:+.1%}")
        else:
            out[column] = out[column].round(4)
    return out
