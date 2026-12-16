"""Tests for src/lab/internal_eval.py and src/train/finetune.py data helpers (no GPU, no network).

Run: pytest tests/test_internal_eval.py
"""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.data.internal_split_d001 import InternalSplitConfig, build_internal_splits
from src.lab.internal_eval import (
    TABLE_ROWS,
    build_dev_exam,
    compare_results,
    evaluate_exam,
)
from src.train.finetune import (
    TrainConfig,
    load_train_config,
    prepare_training_rows,
    sample_by_query,
)


def _toy_frame(n_groups=40, products_per_group=30, queries_per_group=60, seed=0):
    """Queries 'grp{g} want{i}' are relevant to products 'item{p} grp{g}' (same group)."""
    rng = np.random.default_rng(seed)

    def rows(groups):
        out = []
        for g in groups:
            for i in range(queries_per_group):
                for p in rng.choice(products_per_group, 3, replace=False):
                    out.append({
                        "user_query": f"grp{g} want{i}",
                        "positive_product_name": f"item{g}x{p} grp{g}",
                        "negative_product_name": None,
                    })
        return pd.DataFrame(out)

    return rows(range(n_groups)), rows(range(n_groups, n_groups + 8))


class BagEncoder:
    """Hashed bag-of-words fake encoder: texts sharing tokens get similar vectors."""

    def __init__(self, dim=128):
        self.dim = dim

    def encode(self, texts, is_query):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.split():
                if token.startswith("grp"):                      # the informative token
                    h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                    out[row, h % self.dim] += 1.0
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norm, 1e-9)


@pytest.fixture(scope="module")
def frame():
    train, test = _toy_frame()
    cfg = InternalSplitConfig(test_disjoint="query", dev_query_frac=0.3, dev_product_frac=0.3)
    frame, _ = build_internal_splits(train, test, cfg)
    return frame


def test_exam_dev_products_come_first_and_distractors_are_train_products(frame):
    exam = build_dev_exam(frame, n_distractors=200, seed=1)
    dev_keys = set(frame[frame.split == "dev"].pkey)
    train_keys = set(frame[frame.split == "train"].pkey)
    assert set(exam.corpus_keys[:exam.n_dev_products]) == dev_keys
    assert set(exam.corpus_keys[exam.n_dev_products:]) <= train_keys
    assert len(exam.corpus_keys) == len(set(exam.corpus_keys))


def test_distractors_exclude_products_known_to_be_relevant_to_dev_queries(frame):
    exam = build_dev_exam(frame, n_distractors=10_000, seed=1)
    dev_qkeys = set(frame[frame.split == "dev"].qkey)
    known = set(frame[frame.qkey.isin(dev_qkeys)].pkey)          # includes discarded rows
    assert not set(exam.corpus_keys[exam.n_dev_products:]) & known


def test_exam_is_deterministic_and_respects_max_queries(frame):
    a = build_dev_exam(frame, 100, seed=3, max_queries=20)
    b = build_dev_exam(frame, 100, seed=3, max_queries=20)
    assert a.fingerprint == b.fingerprint and a.n_queries == 20
    assert build_dev_exam(frame, 100, seed=4, max_queries=20).fingerprint != a.fingerprint


def test_relevant_indices_point_to_dev_products(frame):
    exam = build_dev_exam(frame, 50, seed=1)
    assert all(all(0 <= i < exam.n_dev_products for i in rel) and rel for rel in exam.relevant)


def test_exam_needs_dev_rows(frame):
    with pytest.raises(ValueError):
        build_dev_exam(frame[frame.split != "dev"])


def test_evaluate_exam_finds_same_group_products(frame):
    exam = build_dev_exam(frame, 500, seed=1)
    result = evaluate_exam(BagEncoder(), exam)
    assert result.scores["easy"]["recall@50"].mean() > 0.5
    assert 0.0 <= result.seen_share_at_10.min() and result.seen_share_at_10.max() <= 1.0
    assert set(result.means().index) == {label for label, _ in TABLE_ROWS}


def test_realistic_view_is_not_easier_than_easy_view(frame):
    exam = build_dev_exam(frame, 500, seed=1)
    r = evaluate_exam(BagEncoder(), exam)
    assert r.scores["realistic"]["ndcg@10"].mean() <= r.scores["easy"]["ndcg@10"].mean() + 1e-9


def test_compare_identical_results_gives_zero_difference(frame):
    exam = build_dev_exam(frame, 100, seed=1)
    r = evaluate_exam(BagEncoder(), exam)
    table = compare_results(r, r, "realistic")
    assert list(table.columns) == ["Metric", "Base", "Fine-tuned", "Δ", "Relative", "CI95 low", "CI95 high"]
    assert (table["Δ"].abs() < 1e-12).all()


def test_compare_refuses_different_exams(frame):
    a = evaluate_exam(BagEncoder(), build_dev_exam(frame, 100, seed=1))
    b = evaluate_exam(BagEncoder(), build_dev_exam(frame, 100, seed=2))
    with pytest.raises(ValueError):
        compare_results(a, b)


# ---- training data helpers -----------------------------------------------------------------

def _train_rows():
    return pd.DataFrame({
        "user_query": ["q a", "q a", "q b", "q c", "q c"],
        "positive_product_name": ["p1", "p1", "p2", "p3", "p3"],
        "negative_product_name": [None, "n9", None, "n8", "n7"],
        "qkey": ["q a", "q a", "q b", "q c", "q c"],
        "pkey": ["p1", "p1", "p2", "p3", "p3"],
        "nkey": ["", "n9", "", "n8", "n7"],
    })


def test_pair_without_negative_is_dropped_when_the_same_pair_has_one():
    rows = prepare_training_rows(_train_rows(), use_hard_negatives=True)
    assert len(rows) == 4
    assert rows[rows.qkey == "q a"]["negative"].tolist() == ["n9"]
    assert rows[rows.qkey == "q b"]["negative"].isna().all()


def test_without_hard_negatives_pairs_are_deduplicated():
    rows = prepare_training_rows(_train_rows(), use_hard_negatives=False)
    assert len(rows) == 3 and rows["negative"].isna().all()


def test_sample_by_query_is_deterministic_nested_and_keeps_whole_queries():
    rows = pd.DataFrame({"qkey": [f"q{i % 400}" for i in range(2000)], "x": range(2000)})
    small = sample_by_query(rows, 0.1, seed=42)
    big = sample_by_query(rows, 0.3, seed=42)
    assert small.equals(sample_by_query(rows, 0.1, seed=42))
    assert set(small.qkey) <= set(big.qkey)
    for q in set(small.qkey):
        assert (small.qkey == q).sum() == (rows.qkey == q).sum()
    assert 0.05 < small.qkey.nunique() / 400 < 0.18


def test_sample_by_query_never_returns_nothing():
    rows = pd.DataFrame({"qkey": ["only"], "x": [1]})
    assert len(sample_by_query(rows, 0.0001)) == 1


def test_train_config_validation_hash_and_yaml(tmp_path):
    cfg = TrainConfig(name="a")
    assert cfg.hash() == TrainConfig(name="b", notes="x").hash()      # name/notes do not change the hash
    assert cfg.hash() != cfg.replace(learning_rate=2e-4).hash()
    with pytest.raises(ValueError):
        TrainConfig(name="a", sample_frac=0.0).validate()
    path = tmp_path / "c.yaml"
    path.write_text("name: t\nsample_frac: 0.1\nlora_target_modules: [q_proj]\n", encoding="utf-8")
    loaded = load_train_config(path)
    assert loaded.lora_target_modules == ("q_proj",) and loaded.sample_frac == 0.1


def test_shipped_train_configs_load():
    from pathlib import Path

    paths = sorted((Path(__file__).resolve().parent.parent / "configs" / "train").glob("*.yaml"))
    assert paths
    for path in paths:
        if path.name.startswith("rerank"):
            from src.train.rerank import load_rerank_config
            assert load_rerank_config(path).name
        else:
            assert load_train_config(path).name


def test_pretty_table_formats_relative_as_signed_percent(frame):
    exam = build_dev_exam(frame, 100, seed=1)
    result = evaluate_exam(BagEncoder(), exam)
    from src.lab.internal_eval import pretty_table

    table = pretty_table(compare_results(result, result, "realistic"))
    assert set(table["Relative"]) <= {"+0.0%", "-0.0%"}
    assert table["Base"].map(lambda v: round(v, 4) == v).all()


def test_export_runs_skips_the_trainer_folder(tmp_path):
    import zipfile

    from src.train.screening import export_runs

    out = tmp_path / "internal_runs"
    (out / "run1").mkdir(parents=True)
    (out / "run1" / "record.json").write_text("{}", encoding="utf-8")
    (out / "_trainer" / "x").mkdir(parents=True)
    (out / "_trainer" / "x" / "big.bin").write_bytes(b"0" * 10)
    path = export_runs(out, tmp_path / "runs.zip")
    names = zipfile.ZipFile(path).namelist()
    assert names == ["internal_runs/run1/record.json"]
