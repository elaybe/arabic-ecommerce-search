"""Tests for src/data/internal_split_d001.py (legacy D001 layout) (synthetic data, no network).

Run: pytest tests/test_internal_split_d001.py
"""

import numpy as np
import pandas as pd
import pytest

from src.data.internal_split_d001 import (
    InternalSplitConfig,
    build_internal_splits,
    format_manifest,
    make_key_function,
    verify_isolation,
)


def _frames(n_train=6000, n_test=1500, seed=0):
    rng = np.random.default_rng(seed)
    n_prod = 1200

    def rows(n, offset):
        return pd.DataFrame({
            "user_query": [f"query {int(i)}" for i in rng.integers(0, n * 2, n) + offset],
            "positive_product_name": [f"product {int(i)}" for i in rng.integers(0, n_prod, n)],
            "negative_product_name": [
                f"product {int(i)}" if rng.random() < 0.4 else None
                for i in rng.integers(0, n_prod, n)
            ],
        })

    # Test queries come from the same pool on purpose, so overlaps with train exist.
    return rows(n_train, 0), rows(n_test, 0)


@pytest.fixture(scope="module")
def built():
    train, test = _frames()
    frame, manifest = build_internal_splits(train, test, InternalSplitConfig())
    return train, test, frame, manifest


def test_every_input_row_is_kept_and_counts_add_up(built):
    train, test, frame, manifest = built
    assert len(frame) == len(train) + len(test)
    parts = sum(p["rows"] for p in manifest["parts"].values())
    assert parts + manifest["discarded_rows"] == len(frame)
    assert set(frame["split"]) <= {"train", "dev", "test", "test2", "discarded"}


def test_isolation_holds(built):
    _, _, frame, _ = built
    assert verify_isolation(frame, InternalSplitConfig()) == []
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"), ("test", "test2")):
        assert not set(frame[frame.split == a].qkey) & set(frame[frame.split == b].qkey)
    assert not set(frame[frame.split == "train"].pkey) & set(frame[frame.split == "dev"].pkey)


def test_all_four_parts_are_non_empty(built):
    _, _, frame, manifest = built
    for name in ("train", "dev", "test", "test2"):
        assert manifest["parts"][name]["rows"] > 0, name


def test_deterministic_and_seed_sensitive():
    train, test = _frames()
    a, ma = build_internal_splits(train, test, InternalSplitConfig(seed=42))
    b, mb = build_internal_splits(train, test, InternalSplitConfig(seed=42))
    c, mc = build_internal_splits(train, test, InternalSplitConfig(seed=7))
    assert ma["fingerprint"] == mb["fingerprint"] and a["split"].tolist() == b["split"].tolist()
    assert ma["fingerprint"] != mc["fingerprint"]


def test_product_disjoint_mode_also_isolates_test_products():
    train, test = _frames()
    cfg = InternalSplitConfig(test_disjoint="query_and_product")
    frame, _ = build_internal_splits(train, test, cfg)
    test_products = set(frame[frame.split.isin(["test", "test2"])].pkey)
    assert not test_products & set(frame[frame.split.isin(["train", "dev"])].pkey)


def test_negative_equal_to_positive_is_removed_but_row_kept():
    train = pd.DataFrame({
        "user_query": ["a1", "a2"],
        "positive_product_name": ["item x", "item y"],
        "negative_product_name": ["item x", "item z"],
    })
    test = pd.DataFrame({"user_query": ["t1"], "positive_product_name": ["item t"]})
    frame, manifest = build_internal_splits(train, test, InternalSplitConfig())
    row = frame[frame.user_query == "a1"].iloc[0]
    assert row["negative_product_name"] is None and row["nkey"] == ""
    assert manifest["modified_rows"].get("negative_equals_positive") == 1


def test_variants_after_normalization_are_deduplicated_and_grouped():
    train = pd.DataFrame({
        "user_query": ["عطر", "عطر "],
        "positive_product_name": ["إسوارة", "اسوارة"],
    })
    test = pd.DataFrame({"user_query": ["z"], "positive_product_name": ["z item"]})
    frame, manifest = build_internal_splits(train, test, InternalSplitConfig())
    assert manifest["discard_reasons"].get("duplicate") == 1
    assert frame[frame.user_query.isin(["عطر", "عطر "])].qkey.nunique() == 1


def test_negative_pointing_to_heldout_product_is_removed_from_train(built):
    _, _, frame, _ = built
    heldout = set(frame[frame.split.isin(["dev", "test", "test2"])].pkey)
    assert not set(frame[frame.split == "train"].nkey) & (heldout - {""})


def test_missing_columns_raise():
    bad = pd.DataFrame({"user_query": ["a"]})
    ok = pd.DataFrame({"user_query": ["a"], "positive_product_name": ["b"]})
    with pytest.raises(ValueError):
        build_internal_splits(bad, ok)


def test_config_validation():
    with pytest.raises(ValueError):
        InternalSplitConfig(dev_query_frac=0.0).validate()
    with pytest.raises(ValueError):
        InternalSplitConfig(test_disjoint="nope").validate()
    assert InternalSplitConfig().hash() != InternalSplitConfig(seed=1).hash()


def test_key_function_and_manifest_text(built):
    key = make_key_function("level1")
    assert key("  عطر،  رجالي ") == key("عطر رجالي")
    assert key(None) == ""
    text = format_manifest(built[3])
    assert "train" in text and "fingerprint" in text


def test_removed_negatives_are_counted_even_when_the_row_becomes_a_duplicate():
    train = pd.DataFrame({
        "user_query": ["a1", "a1"],
        "positive_product_name": ["x item", "x item"],
        "negative_product_name": [None, "x item"],   # 2nd row becomes a copy of the 1st
    })
    test = pd.DataFrame({"user_query": ["t"], "positive_product_name": ["t item"]})
    _, manifest = build_internal_splits(train, test, InternalSplitConfig())
    assert manifest["negatives_removed"] == {"negative_equals_positive": 1}
    assert manifest["discard_reasons"].get("duplicate") == 1


def test_missing_negatives_never_become_a_text_key():
    train = pd.DataFrame({
        "user_query": ["a1", "a2"],
        "positive_product_name": ["x item", "y item"],
        "negative_product_name": [None, float("nan")],
    })
    test = pd.DataFrame({"user_query": ["t"], "positive_product_name": ["t item"]})
    frame, manifest = build_internal_splits(train, test, InternalSplitConfig())
    assert set(frame["nkey"]) == {""}
    assert all(p["rows_with_hard_negative"] == 0 for p in manifest["parts"].values())


def test_load_data_config_and_fingerprint_check(tmp_path, monkeypatch):
    from src.data import hf_train

    path = tmp_path / "split.yaml"
    path.write_text("repo: x/y\nrevision: abc\nseed: 1\ndev_query_frac: 0.2\ndev_product_frac: 0.2\n"
                    "test_disjoint: query\nexpected_fingerprint: wrong\n", encoding="utf-8")
    source = hf_train.load_data_config(path)
    assert source.repo == "x/y" and source.revision == "abc" and source.config.seed == 1

    train, test = _frames()
    monkeypatch.setattr(hf_train, "load_official_frames", lambda *a, **k: (train, test))
    with pytest.raises(RuntimeError):
        hf_train.prepare_internal_splits(path)
    _, manifest = build_internal_splits(train, test, source.config)
    path.write_text(path.read_text().replace("wrong", manifest["fingerprint"]), encoding="utf-8")
    frame, got = hf_train.prepare_internal_splits(path)
    assert got["fingerprint"] == manifest["fingerprint"] and len(frame) == len(train) + len(test)


def test_unpinned_revision_is_refused():
    from src.data.hf_train import load_official_frames

    with pytest.raises(ValueError):
        load_official_frames(revision=None)
