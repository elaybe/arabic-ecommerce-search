"""Tests for src/lab/seal.py (freeze and one-look-per-config guard, PES R17).

Run: pytest tests/test_seal.py
"""

import pytest

from src.lab.seal import SealError, freeze, open_seal, read_frozen, read_ledger


def _freeze(registry, name="final-a", config_hash="h1"):
    return freeze(registry, name, config_hash, source_run="run-a", git_commit="abc1234")


def test_freeze_writes_an_entry(tmp_path):
    entry = _freeze(tmp_path)
    assert entry["name"] == "final-a" and entry["config_hash"] == "h1"
    assert [e["name"] for e in read_frozen(tmp_path)] == ["final-a"]


def test_frozen_names_are_never_reused(tmp_path):
    _freeze(tmp_path)
    with pytest.raises(SealError, match="already frozen"):
        _freeze(tmp_path, config_hash="h2")


def test_same_config_cannot_be_frozen_under_two_names(tmp_path):
    _freeze(tmp_path)
    with pytest.raises(SealError, match="second sealed look"):
        _freeze(tmp_path, name="final-b", config_hash="h1")


@pytest.mark.parametrize("name", ["", "../x", "a b", "-x"])
def test_invalid_names_are_rejected(tmp_path, name):
    with pytest.raises(SealError, match="invalid name"):
        _freeze(tmp_path, name=name)


def test_a_sealed_look_needs_a_frozen_config(tmp_path):
    with pytest.raises(SealError, match="not frozen"):
        open_seal(tmp_path, "final-a", "benchmark")
    assert read_ledger(tmp_path) == []


def test_unknown_split_is_rejected(tmp_path):
    _freeze(tmp_path)
    with pytest.raises(SealError, match="split must be"):
        open_seal(tmp_path, "final-a", "dev")


def test_one_look_per_split_and_config(tmp_path):
    _freeze(tmp_path)
    first = open_seal(tmp_path, "final-a", "benchmark")
    assert first["split"] == "benchmark"
    with pytest.raises(SealError, match="already used"):
        open_seal(tmp_path, "final-a", "benchmark")
    open_seal(tmp_path, "final-a", "test")               # another split is a separate look
    assert [(e["split"], e["name"]) for e in read_ledger(tmp_path)] == [
        ("benchmark", "final-a"), ("test", "final-a")]


def test_the_look_is_logged_before_the_evaluation_runs(tmp_path):
    _freeze(tmp_path)
    open_seal(tmp_path, "final-a", "benchmark")
    # simulate a crash during the evaluation: the look still counts
    with pytest.raises(SealError):
        open_seal(tmp_path, "final-a", "benchmark")
