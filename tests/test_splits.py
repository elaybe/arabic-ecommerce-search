"""Tests for src/data/splits.py.

Run: pytest tests/test_splits.py
"""

import pytest

from src.data import (
    DEFAULT_RATIOS,
    SPLITS,
    assign_split,
    cross_split_overlap,
    split_queries,
    split_sizes,
    validate_ratios,
)
from src.preprocessing import get_preprocessor


def _queries(n: int) -> list[str]:
    return [f"استعلام {i}" for i in range(n)]


def test_split_is_deterministic():
    texts = _queries(500)
    assert split_queries(texts, seed=42) == split_queries(texts, seed=42)


def test_adding_queries_never_moves_existing_ones():
    texts = _queries(500)
    before = dict(zip(texts, split_queries(texts, seed=42)))
    more = texts + _queries(1000)[500:]
    after = dict(zip(more, split_queries(more, seed=42)))
    assert all(after[t] == before[t] for t in texts)


def test_same_text_always_gets_the_same_split():
    labels = split_queries(["عطر", "ساعة", "عطر", "عطر"], seed=42)
    assert labels[0] == labels[2] == labels[3]
    assert labels[0] == assign_split("عطر", seed=42)


def test_ratios_are_respected_on_a_large_sample():
    labels = split_queries(_queries(20000), seed=42)
    sizes = split_sizes(labels)
    for name in SPLITS:
        assert abs(sizes[name] / 20000 - DEFAULT_RATIOS[name]) < 0.02


def test_different_seeds_give_different_splits():
    texts = _queries(500)
    assert split_queries(texts, seed=1) != split_queries(texts, seed=2)


def test_zero_ratio_split_stays_empty():
    ratios = {"train": 0.8, "dev": 0.2, "test": 0.0}
    sizes = split_sizes(split_queries(_queries(2000), seed=42, ratios=ratios))
    assert sizes["test"] == 0 and sizes["dev"] > 0


@pytest.mark.parametrize(
    "bad",
    [
        {"train": 0.5, "dev": 0.5},                           # missing key
        {"train": 0.5, "dev": 0.3, "test": 0.3},              # sums to 1.1
        {"train": 1.2, "dev": -0.1, "test": -0.1},            # negative
        {"train": 0.5, "dev": 0.25, "test": 0.25, "x": 0.0},  # extra key
    ],
)
def test_invalid_ratios_raise(bad):
    with pytest.raises(ValueError):
        validate_ratios(bad)


def test_split_sizes_includes_all_splits():
    assert split_sizes(["dev"]) == {"train": 0, "dev": 1, "test": 0}


def test_cross_split_overlap_detects_whitespace_variants_in_different_splits():
    base = "عطر"
    variants = [base + " " * n for n in range(60)]
    labels = split_queries(variants, seed=42)
    assert len(set(labels)) > 1, "test setup needs variants landing in different splits"
    report = cross_split_overlap(variants, labels, get_preprocessor("level0"))
    assert report["n_texts_in_multiple_splits"] == 1
    assert report["n_queries_affected"] == 60
    assert report["examples"] == [base]


def test_cross_split_overlap_is_zero_for_distinct_queries():
    texts = _queries(300)
    report = cross_split_overlap(texts, split_queries(texts), get_preprocessor("level0"))
    assert report["n_texts_in_multiple_splits"] == 0 and report["examples"] == []


def test_cross_split_overlap_checks_lengths():
    with pytest.raises(ValueError):
        cross_split_overlap(["a"], ["dev", "dev"], get_preprocessor("raw"))
