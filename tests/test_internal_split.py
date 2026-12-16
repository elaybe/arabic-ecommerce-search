"""Tests for src/data/internal_split.py (D003 layout; synthetic data, no network).

Run: pytest tests/test_internal_split.py
"""

import numpy as np
import pandas as pd
import pytest

from src.data.internal_split import (
    InternalSplitConfig,
    build_internal_splits,
    format_manifest,
    load_split_config,
    verify_isolation,
)


def _frames(n_train=6000, n_test=1500, seed=0):
    rng = np.random.default_rng(seed)
    n_prod = 1200

    def rows(n):
        return pd.DataFrame({
            "user_query": [f"query {int(i)}" for i in rng.integers(0, n * 2, n)],
            "positive_product_name": [f"product {int(i)}" for i in rng.integers(0, n_prod, n)],
            "negative_product_name": [
                f"product {int(i)}" if rng.random() < 0.4 else None
                for i in rng.integers(0, n_prod, n)
            ],
        })

    # Both come from the same pools on purpose, so overlaps between train and test exist.
    return rows(n_train), rows(n_test)


@pytest.fixture(scope="module")
def built():
    train, test = _frames()
    config = InternalSplitConfig(eyeball_query_frac=0.2)
    frame, manifest = build_internal_splits(train, test, config)
    return train, test, frame, manifest, config


def test_every_input_row_is_kept_and_counts_add_up(built):
    train, test, frame, manifest, _ = built
    assert len(frame) == len(train) + len(test)
    parts = sum(p["rows"] for p in manifest["parts"].values())
    assert parts + manifest["discarded_rows"] == len(frame)
    assert set(frame["split"]) <= {"train", "dev", "discarded"}
    assert manifest["decision"] == "D003"


def test_whole_official_test_becomes_dev(built):
    _, _, frame, _, _ = built
    test_origin = frame[frame["origin"] == "test"]
    assert set(test_origin["split"]) <= {"dev", "discarded"}
    # Only cleaning (duplicates) may discard official-test rows.
    assert set(test_origin.loc[test_origin["split"] == "discarded", "reason"]) <= {"duplicate"}
    assert (frame.loc[frame["origin"] == "train", "split"] != "dev").all()


def test_isolation_holds(built):
    _, _, frame, _, config = built
    assert verify_isolation(frame, config) == []
    train, dev = frame[frame.split == "train"], frame[frame.split == "dev"]
    assert not set(train.qkey) & set(dev.qkey)
    assert not set(train.pkey) & set(dev.pkey)
    assert not set(train.nkey) & (set(dev.pkey) - {""})


def test_eyeball_and_blackbox_split_dev_by_query(built):
    _, _, frame, manifest, _ = built
    dev = frame[frame.split == "dev"]
    assert set(dev["dev_part"]) == {"eyeball", "blackbox"}
    eye = set(dev.loc[dev.dev_part == "eyeball", "qkey"])
    black = set(dev.loc[dev.dev_part == "blackbox", "qkey"])
    assert eye and black and not eye & black
    share = len(eye) / (len(eye) + len(black))
    assert 0.1 < share < 0.3
    assert set(manifest["dev_parts"]) == {"eyeball", "blackbox"}


def test_eyeball_unassigned_until_decided():
    train, test = _frames(n_train=800, n_test=200)
    frame, manifest = build_internal_splits(train, test, InternalSplitConfig())
    assert set(frame.loc[frame.split == "dev", "dev_part"]) == {"unassigned"}
    assert set(manifest["dev_parts"]) == {"unassigned"}


def test_query_mode_keeps_more_train():
    train, test = _frames(n_train=2000, n_test=500)
    strict, _ = build_internal_splits(train, test, InternalSplitConfig())
    loose, _ = build_internal_splits(train, test, InternalSplitConfig(dev_disjoint="query"))
    assert (loose.split == "train").sum() > (strict.split == "train").sum()


def test_deterministic_and_seed_sensitive():
    train, test = _frames(n_train=1500, n_test=400)
    _, a = build_internal_splits(train, test, InternalSplitConfig(eyeball_query_frac=0.3, seed=42))
    _, b = build_internal_splits(train, test, InternalSplitConfig(eyeball_query_frac=0.3, seed=42))
    _, c = build_internal_splits(train, test, InternalSplitConfig(eyeball_query_frac=0.3, seed=7))
    assert a["fingerprint"] == b["fingerprint"] != c["fingerprint"]


def test_bad_config_is_rejected():
    with pytest.raises(ValueError):
        InternalSplitConfig(dev_disjoint="nope").validate()
    with pytest.raises(ValueError):
        InternalSplitConfig(eyeball_query_frac=1.5).validate()


def test_shipped_config_loads_and_manifest_formats(built):
    _, _, _, manifest, _ = built
    repo, revision, config, _ = load_split_config("configs/data/internal_split.yaml")
    assert repo == "prestoai/arabic-ecom-data" and revision
    assert config.dev_disjoint == "query_and_product"
    assert "[D003]" in format_manifest(manifest)
