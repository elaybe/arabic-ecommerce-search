"""Tests for src/models/ablation.py and its command-line wrapper.

The synthetic data corrupts queries with tatweel and diacritics, which level0
removes, so a working harness must report level0 as clearly better than raw.

Run: pytest tests/test_ablation.py
"""

import json
import random

import numpy as np
import pytest

from src.models.ablation import (
    CachedEncoder,
    format_ablation_table,
    make_embedding_retriever,
    make_tfidf_retriever,
    results_to_rows,
    run_ablation,
    verdict,
)
from src.models.ablation_cli import main as cli_main

WORDS = [
    "عطر", "شامبو", "صابون", "كريم", "زيت", "قميص",
    "حذاء", "حقيبة", "ساعة", "نظارة", "وسادة", "مخدة",
]


def _corrupt(text: str, rng: random.Random, p: float = 1.0) -> str:
    """Adds tatweel and a diacritic after Arabic letters with probability p.

    With p=1.0 no original character bigram survives, so a raw character n-gram
    retriever has nothing to match while level0 restores the exact product name.
    """
    out = []
    for ch in text:
        is_letter = "ء" <= ch <= "ي"
        if is_letter and rng.random() < p:
            out.append("ـ")  # tatweel before the letter breaks word-start bigrams
        out.append(ch)
        if is_letter:
            if rng.random() < p:
                out.append("ـ")
            if rng.random() < p:
                out.append("َ")
    return "".join(out)


def _make_dataset(n_products=60, seed=0, corrupt_p=1.0):
    rng = random.Random(seed)
    combos = set()
    while len(combos) < n_products:
        # Sorted words: char n-gram TF-IDF ignores word order, so two names with the
        # same words in a different order would tie and blur the test.
        combos.add(tuple(sorted(rng.sample(WORDS, 3))))
    names = [" ".join(c) for c in sorted(combos)]
    ids = [f"p{i}" for i in range(n_products)]
    queries = [_corrupt(n, rng, corrupt_p) if corrupt_p > 0 else n for n in names]
    relevant = [{pid} for pid in ids]
    return queries, names, ids, relevant


def test_ablation_detects_clear_improvement_from_level0():
    queries, names, ids, relevant = _make_dataset()
    results = run_ablation(
        queries, names, ids, relevant,
        retriever=make_tfidf_retriever(), variants=("raw", "level0"), k=20, ks=(1, 10),
        compare_metrics=("ndcg@10", "recall@1"),
    )
    raw, level0 = results
    assert raw.name == "raw" and raw.diff_vs_baseline == {}
    assert raw.pct_queries_changed == 0.0

    diff = level0.diff_vs_baseline["ndcg@10"]
    assert diff[0] > 0.5 and diff[1] > 0
    assert verdict(diff) == "better"
    assert level0.means["recall@1"] == 1.0
    assert level0.means["recall@1"] > raw.means["recall@1"]
    assert level0.pct_queries_changed == 100.0
    assert level0.pct_names_changed == 0.0


def test_ablation_reports_no_difference_when_preprocessing_changes_nothing():
    # Clean queries: level0 leaves every text unchanged, so nothing can improve.
    queries, names, ids, relevant = _make_dataset(corrupt_p=0)
    results = run_ablation(
        queries, names, ids, relevant,
        retriever=make_tfidf_retriever(), variants=("raw", "level0"), k=10, ks=(1, 10),
        compare_metrics=("ndcg@10",),
    )
    level0 = results[1]
    assert level0.pct_queries_changed == 0.0
    assert level0.diff_vs_baseline["ndcg@10"][0] == 0.0
    assert verdict(level0.diff_vs_baseline["ndcg@10"]) == "no clear difference"


def test_baseline_always_first_even_if_listed_last():
    queries, names, ids, relevant = _make_dataset(30)
    results = run_ablation(
        queries, names, ids, relevant, retriever=make_tfidf_retriever(),
        variants=("level0", "raw"), baseline="raw", k=10, ks=(1, 10),
        compare_metrics=("ndcg@10",),
    )
    assert [r.name for r in results] == ["raw", "level0"]


def test_validation_errors():
    queries, names, ids, relevant = _make_dataset(10)
    retriever = make_tfidf_retriever()
    with pytest.raises(ValueError, match="baseline"):
        run_ablation(queries, names, ids, relevant, retriever,
                     variants=("level0",), baseline="raw", k=10, ks=(1, 10))
    with pytest.raises(ValueError, match="Unknown metrics"):
        run_ablation(queries, names, ids, relevant, retriever,
                     k=10, ks=(1, 10), compare_metrics=("recall@999",))
    with pytest.raises(ValueError, match="smaller than"):
        run_ablation(queries, names, ids, relevant, retriever, k=5, ks=(1, 10))
    with pytest.raises(KeyError, match="Available"):
        run_ablation(queries, names, ids, relevant, retriever,
                     variants=("raw", "nope"), k=10, ks=(1, 10),
                     compare_metrics=("ndcg@10",))


def test_cached_encoder_encodes_each_text_once():
    calls = []

    def encode(texts):
        calls.extend(texts)
        return np.array([[float(len(t)), 1.0] for t in texts])

    enc = CachedEncoder(encode)
    enc(["a", "bb", "a"])
    enc(["bb", "ccc"])
    assert sorted(calls) == ["a", "bb", "ccc"]
    assert enc.n_encoded == 3


def _toy_encode(texts):
    """Deterministic bag-of-character-bigrams embedding (64 dims)."""
    vectors = np.zeros((len(texts), 64))
    for i, text in enumerate(texts):
        for a, b in zip(text, text[1:]):
            vectors[i, (ord(a) * 31 + ord(b)) % 64] += 1.0
    return vectors


def test_embedding_retriever_reuses_cache_across_variants():
    queries, names, ids, relevant = _make_dataset(30)
    retriever = make_embedding_retriever(_toy_encode)
    results = run_ablation(
        queries, names, ids, relevant, retriever,
        variants=("raw", "level0"), k=10, ks=(1, 10), compare_metrics=("ndcg@10",),
    )
    # Product names do not change between raw and level0: encoded exactly once.
    assert retriever.doc_encoder.n_encoded == len(set(names))
    assert results[1].diff_vs_baseline["ndcg@10"][0] > 0


def test_format_table_and_rows_are_consistent():
    queries, names, ids, relevant = _make_dataset(30)
    results = run_ablation(
        queries, names, ids, relevant, retriever=make_tfidf_retriever(),
        k=10, ks=(1, 10), compare_metrics=("ndcg@10", "recall@10"),
    )
    table = format_ablation_table(results, primary="ndcg@10")
    assert "(baseline)" in table and "better" in table and "level0" in table

    rows = results_to_rows(results)
    assert rows[0]["variant"] == "raw"
    assert rows[1]["ndcg@10"]["diff_vs_baseline"]["verdict"] == "better"
    json.dumps(rows)  # must be JSON-serializable

    with pytest.raises(ValueError):
        format_ablation_table(results, primary="mrr@10")


def test_lenient_metrics_are_reported_when_requested():
    queries, names, ids, relevant = _make_dataset(20)
    lenient = [set(r) for r in relevant]
    results = run_ablation(
        queries, names, ids, relevant, retriever=make_tfidf_retriever(),
        k=10, ks=(1, 10), compare_metrics=("ndcg@10", "lenient_ndcg@10"),
        lenient_relevant_sets=lenient,
    )
    assert "lenient_ndcg@10" in results[0].means


def test_cli_end_to_end_with_csv_files(tmp_path, capsys):
    queries, names, ids, relevant = _make_dataset(30)
    catalog_path = tmp_path / "catalog.csv"
    queries_path = tmp_path / "dev.csv"
    out_path = tmp_path / "out.json"

    catalog_path.write_text(
        "product_id,product_name_ar\n"
        + "\n".join(f"{i},{n}" for i, n in zip(ids, names)),
        encoding="utf-8",
    )
    queries_path.write_text(
        "query,product_id\n"
        + "\n".join(f"{q},{next(iter(r))}" for q, r in zip(queries, relevant)),
        encoding="utf-8",
    )

    code = cli_main([
        "--catalog", str(catalog_path), "--queries", str(queries_path),
        "--k", "10", "--out", str(out_path), "--lenient",
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "30 queries" in printed and "better" in printed

    rows = json.loads(out_path.read_text(encoding="utf-8"))
    assert [r["variant"] for r in rows] == ["raw", "level0"]
    assert "lenient_ndcg@10" in rows[0]


def test_cli_reports_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(KeyError, match="missing columns"):
        cli_main(["--catalog", str(bad), "--queries", str(bad)])
