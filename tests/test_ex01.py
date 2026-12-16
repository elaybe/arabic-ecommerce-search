"""EX01 data builders (Arm A teacher filter, variable group sizes). No GPU needed."""

import numpy as np
import pytest

from src.train.rerank_mining import (build_filtered_groups, normalize_text,
                                     teacher_pairs)


def _record():
    return {"qkey": "q1", "query": "red shoe", "pos_keys": ["p1"], "pos_texts": ["Red Shoe"],
            "candidates": [["p1", "Red Shoe"], ["n1", "red  shoe"], ["n2", "Blue Shoe"],
                           ["n3", "Blue shoe"], ["n4", "Red Shoe Large"], ["n5", "Hat"]]}


def _teacher(rec, scores):
    return {(rec["query"], normalize_text(t)): s for t, s in scores.items()}


def test_teacher_pairs_unique_per_query_and_text():
    pairs = teacher_pairs([_record()])
    keys = [normalize_text(t) for _, t in pairs]
    assert sorted(keys) == sorted({"red shoe", "blue shoe", "red shoe large", "hat"})


def test_filter_removes_duplicates_and_false_negatives_in_rank_order():
    rec = _record()
    teacher = _teacher(rec, {"Red Shoe": 5.0, "Blue Shoe": 1.0, "Red Shoe Large": 6.0, "Hat": -3.0})
    groups, stats = build_filtered_groups([rec], teacher, max_negatives=15)
    assert groups == [{"query": "red shoe", "docs": ["Red Shoe", "Blue Shoe", "Hat"]}]
    assert stats["removed_by_teacher"] == 1 and stats["candidates_after_dedupe"] == 3


def test_filter_cap_keeps_hardest_and_drops_empty_groups():
    rec = _record()
    teacher = _teacher(rec, {"Red Shoe": 9.0, "Blue Shoe": 1.0, "Red Shoe Large": 2.0, "Hat": 0.0})
    groups, stats = build_filtered_groups([rec], teacher, max_negatives=2)
    assert groups[0]["docs"] == ["Red Shoe", "Blue Shoe", "Red Shoe Large"] and stats["groups_capped"] == 1
    teacher = _teacher(rec, {"Red Shoe": -9.0, "Blue Shoe": 1.0, "Red Shoe Large": 2.0, "Hat": 0.0})
    groups, stats = build_filtered_groups([rec], teacher)
    assert groups == [] and stats["dropped_no_negative"] == 1


def test_pad_groups_variable_sizes():
    torch = pytest.importorskip("torch")
    from src.train.rerank import pad_groups
    out = pad_groups(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), [3, 2])
    assert out.shape == (2, 3) and out[1, 2] == float("-inf") and out[1, 1] == 5.0
    loss = torch.nn.functional.cross_entropy(out, torch.zeros(2, dtype=torch.long))
    assert torch.isfinite(loss)
