"""Train/Dev split built from the training dataset only (decision D003, PES rules R4, R5, R16).

The competition forbids using benchmark data for training, hyperparameter selection or model
development, so every development signal comes from the training dataset
(`prestoai/arabic-ecom-data`). That dataset ships with two official splits, `train` and `test`:

    official train  ->  train  (learn)
    official test   ->  dev    (decide; split into an Eyeball part and a Blackbox part)
    benchmark       ->  locked final test, never read here (D002: it compares, it never chooses)

The older D001 layout (train/dev/test/test2) lives in `src/data/internal_split_d001.py` and is kept
only to reproduce the D001-era experiments.

Isolation rules (all keyed on a normalized text, so spacing and letter variants stay together):
    - Decontamination: Train drops every row whose query occurs in Dev, and (with
      `dev_disjoint="query_and_product"`) every row whose positive product occurs in Dev.
    - Dev products must not appear as hard negatives inside Train (the negative is removed,
      the row stays).
    - Eyeball and Blackbox never share a query (assigned per query by a seeded hash).

Usage:
    from src.data.internal_split import InternalSplitConfig, build_internal_splits

    frame, manifest = build_internal_splits(official_train, official_test, InternalSplitConfig())
    dev = frame[frame["split"] == "dev"]
    eyeball = dev[dev["dev_part"] == "eyeball"]
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml

from src.data.internal_split_d001 import (
    DISCARDED,
    NEGATIVE_COL,
    POSITIVE_COL,
    QUERY_COL,
    _map_unique,
    _mark_duplicates,
    _nullify_negative,
    _prepare,
    make_key_function,
)
from src.data.splits import _uniform

SPLIT_NAMES = ("train", "dev")
DEV_PARTS = ("eyeball", "blackbox")
DEV_DISJOINT_MODES = ("query", "query_and_product")

__all__ = [
    "DEV_PARTS",
    "InternalSplitConfig",
    "NEGATIVE_COL",
    "POSITIVE_COL",
    "QUERY_COL",
    "SPLIT_NAMES",
    "build_internal_splits",
    "build_manifest",
    "format_manifest",
    "load_split_config",
    "make_key_function",
    "prepare_splits",
    "verify_isolation",
]


@dataclass(frozen=True)
class InternalSplitConfig:
    """Decided before any result is seen (R5); change only with a new decision entry."""

    seed: int = 42
    dev_disjoint: str = "query_and_product"   # or "query" (keeps more Train, but Dev products are warm)
    # Share of Dev queries in the Eyeball part. None = not decided yet (every Dev row gets
    # dev_part "unassigned"). Size it so the Eyeball part yields about 100 errors (MLY ch. 18).
    eyeball_query_frac: float | None = None
    key_preprocessor: str = "level1"          # only used to build grouping keys, never model input

    def validate(self) -> None:
        if self.dev_disjoint not in DEV_DISJOINT_MODES:
            raise ValueError(f"dev_disjoint must be one of {DEV_DISJOINT_MODES}")
        if self.eyeball_query_frac is not None and not 0.0 < self.eyeball_query_frac < 1.0:
            raise ValueError(f"eyeball_query_frac must be in (0, 1) or None, got {self.eyeball_query_frac}")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:10]


def build_internal_splits(
    official_train: pd.DataFrame,
    official_test: pd.DataFrame,
    config: InternalSplitConfig = InternalSplitConfig(),
) -> tuple[pd.DataFrame, dict]:
    """Builds Train and Dev (with its Eyeball/Blackbox parts) and a manifest.

    Returns:
        (frame, manifest). Every input row is kept in `frame` with a `split` value in
        {train, dev, discarded}, a `dev_part` value for Dev rows, and a `reason` for discarded
        or modified rows, so row counts always add up.

    Raises:
        ValueError: on bad columns or config.
        AssertionError: if the self-check finds an isolation violation (a bug, not a data issue).
    """
    config.validate()
    key = make_key_function(config.key_preprocessor)
    train = _prepare(official_train, key, "train")
    test = _prepare(official_test, key, "test")
    # Official-test rows come first so that an identical row present in both is kept in Dev.
    frame = pd.concat([test, train], ignore_index=True)
    frame["dev_part"] = ""

    # 1. Data-only cleaning: a negative equal to its positive is a label error (the row stays,
    #    the negative is removed), then exact duplicates are discarded.
    same = (frame["nkey"] != "") & (frame["nkey"] == frame["pkey"])
    _nullify_negative(frame, same, "negative_equals_positive")
    frame.loc[same, "reason"] = "negative_equals_positive"
    _mark_duplicates(frame)

    live = frame["split"] == ""
    is_test_origin = frame["origin"] == "test"

    # 2. The whole official test -> Dev.
    dev_rows = live & is_test_origin
    frame.loc[dev_rows, "split"] = "dev"

    # 3. Official train -> decontaminate against Dev, everything else -> Train.
    dev_q = set(frame.loc[dev_rows, "qkey"])
    dev_p = set(frame.loc[dev_rows, "pkey"])
    train_rows = live & ~is_test_origin
    hit_q = train_rows & frame["qkey"].isin(dev_q)
    frame.loc[hit_q, ["split", "reason"]] = [DISCARDED, "overlaps_dev_query"]
    if config.dev_disjoint == "query_and_product":
        hit_p = train_rows & (frame["split"] == "") & frame["pkey"].isin(dev_p)
        frame.loc[hit_p, ["split", "reason"]] = [DISCARDED, "overlaps_dev_product"]
    frame.loc[train_rows & (frame["split"] == ""), "split"] = "train"

    # 4. Dev products must not appear as hard negatives inside Train.
    in_train = frame["split"] == "train"
    leaky_neg = in_train & frame["nkey"].isin(dev_p - {""})
    _nullify_negative(frame, leaky_neg, "negative_in_dev_product")
    frame.loc[leaky_neg & (frame["reason"] == ""), "reason"] = "negative_in_dev_product"
    # Nullifying a negative can create new duplicates inside Train.
    dup_after = in_train & frame.duplicated(["qkey", "pkey", "nkey", "split"], keep="first")
    frame.loc[dup_after, ["split", "reason"]] = [DISCARDED, "duplicate"]

    # 5. Dev -> Eyeball / Blackbox, per query (a query never sits in both parts).
    in_dev = frame["split"] == "dev"
    if config.eyeball_query_frac is None:
        frame.loc[in_dev, "dev_part"] = "unassigned"
    else:
        u = _map_unique(frame["qkey"], lambda q: _uniform(q, config.seed * 1_000 + 4))
        frame.loc[in_dev & (u < config.eyeball_query_frac), "dev_part"] = "eyeball"
        frame.loc[in_dev & (u >= config.eyeball_query_frac), "dev_part"] = "blackbox"

    violations = verify_isolation(frame, config)
    assert not violations, f"isolation violated: {violations}"
    return frame, build_manifest(frame, config)


def verify_isolation(frame: pd.DataFrame, config: InternalSplitConfig) -> list[str]:
    """Returns a list of violated isolation rules (empty = clean)."""
    train = frame[frame["split"] == "train"]
    dev = frame[frame["split"] == "dev"]
    problems: list[str] = []
    if set(train["qkey"]) & set(dev["qkey"]):
        problems.append("query shared between train and dev")
    if config.dev_disjoint == "query_and_product" and set(train["pkey"]) & set(dev["pkey"]):
        problems.append("product shared between train and dev")
    if set(train["nkey"]) & (set(dev["pkey"]) - {""}):
        problems.append("dev product used as a hard negative in train")
    eyeball = set(dev.loc[dev["dev_part"] == "eyeball", "qkey"])
    blackbox = set(dev.loc[dev["dev_part"] == "blackbox", "qkey"])
    if eyeball & blackbox:
        problems.append("query shared between eyeball and blackbox")
    return problems


def _part_stats(part: pd.DataFrame) -> dict:
    return {
        "rows": int(len(part)),
        "unique_queries": int(part["qkey"].nunique()),
        "unique_products": int(part["pkey"].nunique()),
        "rows_with_hard_negative": int((part["nkey"] != "").sum()),
    }


def build_manifest(frame: pd.DataFrame, config: InternalSplitConfig) -> dict:
    """Counts, discard reasons and a content fingerprint (store this in the repo, not the data)."""
    counts = {name: _part_stats(frame[frame["split"] == name]) for name in SPLIT_NAMES}
    dev = frame[frame["split"] == "dev"]
    dev_parts = {
        name: _part_stats(dev[dev["dev_part"] == name]) for name in sorted(dev["dev_part"].unique())
    }
    discarded = frame[frame["split"] == DISCARDED]
    changed = frame[(frame["split"] != DISCARDED) & (frame["reason"] != "")]
    lines = sorted(
        f"{s}\x00{d}\x00{q}\x00{p}\x00{n}"
        for s, d, q, p, n in zip(frame["split"], frame["dev_part"], frame["qkey"], frame["pkey"], frame["nkey"])
    )
    fingerprint = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]
    return {
        "decision": "D003",
        "config": config.to_dict(),
        "config_hash": config.hash(),
        "input_rows": int(len(frame)),
        "parts": counts,
        "dev_parts": dev_parts,
        "discarded_rows": int(len(discarded)),
        "discard_reasons": {k: int(v) for k, v in discarded["reason"].value_counts().items()},
        "modified_rows": {k: int(v) for k, v in changed["reason"].value_counts().items()},
        "negatives_removed": {
            k: int(v) for k, v in frame.loc[frame["neg_note"] != "", "neg_note"].value_counts().items()
        },
        "fingerprint": fingerprint,
    }


def format_manifest(manifest: dict) -> str:
    """Short human-readable summary for a notebook cell."""
    total = manifest["input_rows"]
    lines = [
        f"[{manifest['decision']}] input rows: {total:,} | config {manifest['config_hash']}"
        f" | fingerprint {manifest['fingerprint']}"
    ]
    for name, stats in manifest["parts"].items():
        lines.append(
            f"  {name:<9} rows={stats['rows']:>8,} ({100 * stats['rows'] / total:4.1f}%)"
            f" queries={stats['unique_queries']:>7,} products={stats['unique_products']:>6,}"
            f" hard_neg_rows={stats['rows_with_hard_negative']:>7,}"
        )
    for name, stats in manifest["dev_parts"].items():
        lines.append(f"    dev/{name:<10} rows={stats['rows']:>7,} queries={stats['unique_queries']:>7,}")
    lines.append(f"  discarded rows={manifest['discarded_rows']:,} -> {manifest['discard_reasons']}")
    lines.append(f"  modified rows (kept) -> {manifest['modified_rows']}")
    lines.append(f"  negatives removed (before dedup) -> {manifest['negatives_removed']}")
    return "\n".join(lines)


def load_split_config(path) -> tuple[str, str | None, InternalSplitConfig, str | None]:
    """Reads configs/data/internal_split.yaml -> (repo, revision, config, expected_fingerprint)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw.pop("decision", None)
    repo = raw.pop("repo", "prestoai/arabic-ecom-data")
    revision = raw.pop("revision", None)
    expected = raw.pop("expected_fingerprint", None)
    config = InternalSplitConfig(**raw)
    config.validate()
    return repo, revision, config, expected


def prepare_splits(
    config_path="configs/data/internal_split.yaml", token: str | None = None
) -> tuple[pd.DataFrame, dict]:
    """One call for notebooks: download (pinned), split, and verify the fingerprint.

    Raises:
        RuntimeError: if the rebuilt splits differ from `expected_fingerprint` in the config.
    """
    from src.data.hf_train import load_official_frames  # local import: avoids a circular import

    repo, revision, config, expected = load_split_config(config_path)
    official_train, official_test = load_official_frames(repo, revision, token)
    frame, manifest = build_internal_splits(official_train, official_test, config)
    if expected and manifest["fingerprint"] != expected:
        raise RuntimeError(
            f"split fingerprint {manifest['fingerprint']} != expected {expected}: "
            "the dataset revision, the code or the config changed"
        )
    return frame, manifest
