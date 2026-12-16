"""Tests for src/data/leakage.py.

Run: pytest tests/test_leakage.py
"""

from src.data import query_overlap
from src.preprocessing import get_preprocessor


def test_no_overlap():
    report = query_overlap(["عطر", "ساعة"], ["حذاء", "نظارة"])
    assert report["exact"] == 0 and report["preprocessed"] == 0
    assert report["eval_fraction_affected"] == 0.0 and report["examples"] == []


def test_exact_overlap_counts_evaluation_queries_not_distinct_texts():
    report = query_overlap(["عطر"], ["عطر", "عطر", "ساعة"])
    assert report["exact"] == 2 and report["preprocessed"] == 2
    assert report["eval_fraction_affected"] == 2 / 3


def test_preprocessed_overlap_catches_variants_that_exact_misses():
    level0 = get_preprocessor("level0")
    report = query_overlap(["عطر 500 مل"], ["عِطْر  ٥٠٠ مل"], level0)
    assert report["exact"] == 0 and report["preprocessed"] == 1
    assert report["examples"] == ["عِطْر  ٥٠٠ مل"]


def test_empty_evaluation_set_is_safe():
    assert query_overlap(["عطر"], [])["eval_fraction_affected"] == 0.0
