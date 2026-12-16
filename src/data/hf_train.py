"""Loads the official train/test frames of the training dataset from Hugging Face (pinned revision).

The dataset is gated and small (about 9 MB), so it is NOT copied into the repo or re-hosted:
every session downloads it from the source at a pinned revision, which keeps runs reproducible
(competition rules require results to be reproducible from the submitted code).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from src.data.internal_split_d001 import InternalSplitConfig, build_internal_splits

DEFAULT_REPO = "prestoai/arabic-ecom-data"
SUBSETS = ("positives", "pairs_with_negatives")


def load_official_frames(
    repo: str = DEFAULT_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (official_train, official_test) with both subsets stacked.

    Each frame gets a `source` column ("positives" or "pairs_with_negatives"). Rows from
    `positives` have no hard negative (the column is empty there).

    Raises:
        ValueError: if `revision` is not pinned (an unpinned dataset breaks reproducibility).
    """
    if not revision:
        raise ValueError(
            "Pin a dataset revision (commit sha), e.g. HfApi().dataset_info(repo).sha, "
            "and set it in the data config (configs/data/*.yaml)."
        )
    from datasets import load_dataset  # imported lazily: the module is tested without network

    token = token or os.environ.get("HF_TOKEN")
    train_parts, test_parts = [], []
    for subset in SUBSETS:
        ds = load_dataset(repo, subset, revision=revision, token=token)
        for split, bucket in (("train", train_parts), ("test", test_parts)):
            part = ds[split].to_pandas()
            part["source"] = subset
            bucket.append(part)
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


@dataclass(frozen=True)
class DataSource:
    """Everything needed to rebuild the internal splits exactly."""

    repo: str
    revision: str | None
    config: InternalSplitConfig
    expected_fingerprint: str | None = None


def load_data_config(path) -> DataSource:
    """Reads configs/data/internal_split_d001.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw.pop("decision", None)
    repo = raw.pop("repo", DEFAULT_REPO)
    revision = raw.pop("revision", None)
    expected = raw.pop("expected_fingerprint", None)
    config = InternalSplitConfig(**raw)
    config.validate()
    return DataSource(repo, revision, config, expected)


def prepare_internal_splits(config_path, token: str | None = None) -> tuple[pd.DataFrame, dict]:
    """One call for notebooks: download (pinned), split, and verify the fingerprint.

    Raises:
        RuntimeError: if the rebuilt splits differ from `expected_fingerprint` in the config
            (the data revision, the code or the config changed).
    """
    source = load_data_config(config_path)
    official_train, official_test = load_official_frames(source.repo, source.revision, token)
    frame, manifest = build_internal_splits(official_train, official_test, source.config)
    if source.expected_fingerprint and manifest["fingerprint"] != source.expected_fingerprint:
        raise RuntimeError(
            f"split fingerprint {manifest['fingerprint']} != expected {source.expected_fingerprint}: "
            "the dataset revision, the code or the config changed"
        )
    return frame, manifest
