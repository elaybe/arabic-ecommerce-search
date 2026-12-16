"""Tests for src/models/metrics.py.

Run: pytest tests/test_metrics.py
"""

import math

import numpy as np

from src.models.metrics import (
    bootstrap_ci,
    build_lenient_relevant_sets,
    evaluate_by_slice,
    evaluate_ranking,
    first_relevant_rank,
    paired_bootstrap_diff,
    per_query_scores,
    retrieve_top_k,
)


def test_retrieve_top_k_orders_by_cosine_similarity():
    product_emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    product_ids = np.array(["a", "b", "c"])
    query_emb = np.array([[1.0, 0.1], [0.1, 1.0]])

    top = retrieve_top_k(query_emb, product_emb, product_ids, k=3)

    assert top[0].tolist() == ["a", "c", "b"]
    assert top[1].tolist() == ["b", "c", "a"]


def test_retrieve_top_k_is_scale_invariant_and_batch_invariant():
    rng = np.random.default_rng(0)
    product_emb = rng.normal(size=(200, 16))
    query_emb = rng.normal(size=(50, 16))
    ids = np.arange(200)

    small_batch = retrieve_top_k(query_emb, product_emb, ids, k=10, batch_size=7)
    big_batch = retrieve_top_k(query_emb * 5.0, product_emb * 0.1, ids, k=10)

    assert np.array_equal(small_batch, big_batch)


def test_first_relevant_rank_and_not_found():
    top = np.array([["a", "b", "c"], ["x", "y", "z"]])
    ranks = first_relevant_rank(top, [{"b"}, {"nope"}])
    assert ranks.tolist() == [2, 0]


def test_metrics_for_known_ranks():
    top = np.array(
        [
            ["a", "b", "c"],  # relevant at rank 1
            ["x", "a", "c"],  # relevant at rank 2
            ["x", "y", "z"],  # not found
        ]
    )
    relevant = [{"a"}, {"a"}, {"a"}]
    scores = per_query_scores(top, relevant, ks=(1, 3))

    assert scores["recall@1"].tolist() == [1.0, 0.0, 0.0]
    assert scores["recall@3"].tolist() == [1.0, 1.0, 0.0]
    assert scores["mrr@10"].tolist() == [1.0, 0.5, 0.0]
    expected_ndcg_rank2 = 1.0 / math.log2(3)
    assert math.isclose(scores["ndcg@10"][1], expected_ndcg_rank2)
    assert scores["ndcg@10"][0] == 1.0
    assert scores["ndcg@10"][2] == 0.0


def test_recall_with_multiple_relevant_items():
    top = np.array([["a", "x", "b", "y"]])
    scores = per_query_scores(top, [{"a", "b", "c"}], ks=(2, 4))
    assert math.isclose(scores["recall@2"][0], 1 / 3)
    assert math.isclose(scores["recall@4"][0], 2 / 3)


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    values = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    mean, low, high = bootstrap_ci(values)
    assert low <= mean <= high
    assert (mean, low, high) == bootstrap_ci(values)


def test_paired_bootstrap_detects_clear_improvement():
    a = np.zeros(200)
    b = np.ones(200)
    mean, low, high = paired_bootstrap_diff(a, b)
    assert mean == 1.0 and low > 0 and high > 0


def test_evaluate_ranking_report_shape():
    top = np.array([["a", "b"], ["x", "a"]])
    report = evaluate_ranking(top, [{"a"}, {"a"}], ks=(1, 2))
    assert set(report) == {"recall@1", "recall@2", "mrr@10", "ndcg@10"}
    assert report["recall@1"]["mean"] == 0.5
    assert "ci_low" in report["recall@1"]


def test_evaluate_by_slice_groups_queries():
    top = np.array([["a"], ["x"], ["a"]])
    out = evaluate_by_slice(
        top, [{"a"}, {"a"}, {"a"}], ["digits", "digits", "plain"], ks=(1,)
    )
    assert out["digits"]["n_queries"] == 2.0
    assert out["digits"]["recall@1"] == 0.5
    assert out["plain"]["recall@1"] == 1.0


def test_lenient_relevant_sets_expand_identical_names():
    product_ids = ["1", "2", "3", "4"]
    names = ["perfume", "perfume", "shampoo", "soap"]
    expanded = build_lenient_relevant_sets([{"1"}, {"3"}], product_ids, names)
    assert expanded[0] == {"1", "2"}
    assert expanded[1] == {"3"}
