"""LEGACY (D001, superseded by D003): internal Train/Dev/Test/Test2 split built ONLY from the training dataset (PES rules R4, R5, R16).

The competition forbids using benchmark data for training, hyperparameter selection or model
development, so every development signal must come from the training dataset itself
(`prestoai/arabic-ecom-data`). That dataset ships with two official splits, `train` and `test`.
This module turns them into four isolated parts:

    official train  ->  train  (learn)       dev   (decide, used many times)
    official test   ->  test   (final, locked)    test2 (spare, opened only if test is used up)

Isolation rules (all keyed on a normalized text, so spacing and letter variants stay together):
    - Dev is "cold-cold": its queries AND its products never occur in Train. A row goes to Dev
      only if both its query and its product are held out; rows where only one of them is held
      out are discarded (they would leak one side into Train).
    - Test and Test2 never share a query. Train and Dev drop every row whose query occurs in the
      official test; optionally the same for products (`test_disjoint="query_and_product"`).
    - Hard negatives that are held-out products are removed from Train rows (a held-out product
      must not be seen in training, not even as a negative).

Nothing from the benchmark is read here.

Usage:
    from src.data.internal_split_d001 import InternalSplitConfig, build_internal_splits

    frame, manifest = build_internal_splits(official_train, official_test, InternalSplitConfig())
    train = frame[frame["split"] == "train"]
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Callable

import pandas as pd

from src.data.splits import _uniform
from src.preprocessing import get_preprocessor

QUERY_COL = "user_query"
POSITIVE_COL = "positive_product_name"
NEGATIVE_COL = "negative_product_name"
REQUIRED_COLUMNS = (QUERY_COL, POSITIVE_COL)

SPLIT_NAMES = ("train", "dev", "test", "test2")
DISCARDED = "discarded"
TEST_DISJOINT_MODES = ("query", "query_and_product")


@dataclass(frozen=True)
class InternalSplitConfig:
    """Decided before any result is seen (R5); change only with a new manifest hash."""

    seed: int = 42
    dev_query_frac: float = 0.20
    dev_product_frac: float = 0.20
    test_disjoint: str = "query_and_product"   # or "query" (keeps more Train, but Test products are not cold)
    key_preprocessor: str = "level1"    # only used to build grouping keys, never model input

    def validate(self) -> None:
        for name in ("dev_query_frac", "dev_product_frac"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value}")
        if self.test_disjoint not in TEST_DISJOINT_MODES:
            raise ValueError(f"test_disjoint must be one of {TEST_DISJOINT_MODES}")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:10]


def make_key_function(preprocessor_name: str = "level1") -> Callable[[object], str]:
    """Returns text -> grouping key: preprocessed, punctuation removed, whitespace collapsed."""
    pre = get_preprocessor(preprocessor_name)

    def key(text: object) -> str:
        if text is None or (isinstance(text, float) and text != text):
            return ""
        return " ".join(re.sub(r"[^\w\s]", " ", str(pre(str(text)))).split())

    return key


def _map_unique(series: pd.Series, func: Callable[[object], object]) -> pd.Series:
    """Applies func once per distinct value (the data has many repeated strings)."""
    uniques = series.drop_duplicates()
    mapping = dict(zip(uniques, uniques.map(func)))
    return series.map(mapping)


def _prepare(frame: pd.DataFrame, key: Callable[[object], str], origin: str) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{origin}: missing columns {missing}")
    out = frame.copy().reset_index(drop=True)
    if NEGATIVE_COL not in out.columns:
        out[NEGATIVE_COL] = None
    # Missing negatives are normalized to None (pandas may hold NaN, which would become the key "nan").
    out[NEGATIVE_COL] = pd.Series(
        [None if pd.isna(v) else v for v in out[NEGATIVE_COL].tolist()], dtype=object, index=out.index
    )
    out["qkey"] = _map_unique(out[QUERY_COL].astype(str), key)
    out["pkey"] = _map_unique(out[POSITIVE_COL].astype(str), key)
    neg = out[NEGATIVE_COL].map(lambda v: "" if pd.isna(v) else str(v))
    out["nkey"] = _map_unique(neg, key)
    out["origin"] = origin
    out["split"] = ""
    out["reason"] = ""
    out["neg_note"] = ""
    return out


def _nullify_negative(frame: pd.DataFrame, mask: pd.Series, note: str = "") -> None:
    frame.loc[mask, NEGATIVE_COL] = None
    frame.loc[mask, "nkey"] = ""
    if note:
        frame.loc[mask, "neg_note"] = note


def _mark_duplicates(frame: pd.DataFrame) -> None:
    """Keeps the first row of every (query, positive, negative) key; the rest are discarded."""
    duplicate = frame.duplicated(["qkey", "pkey", "nkey"], keep="first")
    frame.loc[duplicate, ["split", "reason"]] = [DISCARDED, "duplicate"]


def build_internal_splits(
    official_train: pd.DataFrame,
    official_test: pd.DataFrame,
    config: InternalSplitConfig = InternalSplitConfig(),
) -> tuple[pd.DataFrame, dict]:
    """Builds the four isolated parts and a manifest.

    Args:
        official_train / official_test: frames with user_query, positive_product_name and
            (optionally) negative_product_name; extra columns are kept.

    Returns:
        (frame, manifest). Every input row is kept in `frame` with a `split` value in
        {train, dev, test, test2, discarded} and a `reason` for discarded or modified rows,
        so row counts always add up.

    Raises:
        ValueError: on bad columns or config.
        AssertionError: if the self-check finds an isolation violation (a bug, not a data issue).
    """
    config.validate()
    key = make_key_function(config.key_preprocessor)
    train = _prepare(official_train, key, "train")
    test = _prepare(official_test, key, "test")
    # Test rows come first so that an identical row present in both is kept in Test, not in Train.
    frame = pd.concat([test, train], ignore_index=True)

    # 1. Data-only cleaning that is part of splitting: a negative equal to its positive is a label
    #    error (the row stays, the negative is removed), then exact duplicates are discarded.
    same = (frame["nkey"] != "") & (frame["nkey"] == frame["pkey"])
    _nullify_negative(frame, same, "negative_equals_positive")
    frame.loc[same, "reason"] = "negative_equals_positive"
    _mark_duplicates(frame)

    live = frame["split"] == ""
    is_test_origin = frame["origin"] == "test"

    # 2. Official test -> test / test2, by query hash (a query never sits in both).
    u_test = _map_unique(frame["qkey"], lambda q: _uniform(q, config.seed * 1_000 + 1))
    test_rows = live & is_test_origin
    frame.loc[test_rows & (u_test < 0.5), "split"] = "test"
    frame.loc[test_rows & (u_test >= 0.5), "split"] = "test2"

    # 3. Official train -> discard anything touching the official test, then dev / train.
    held_q = set(frame.loc[test_rows, "qkey"])
    held_p = set(frame.loc[test_rows, "pkey"])
    train_rows = live & ~is_test_origin
    hit_q = train_rows & frame["qkey"].isin(held_q)
    frame.loc[hit_q, ["split", "reason"]] = [DISCARDED, "overlaps_test_query"]
    if config.test_disjoint == "query_and_product":
        hit_p = train_rows & (frame["split"] == "") & frame["pkey"].isin(held_p)
        frame.loc[hit_p, ["split", "reason"]] = [DISCARDED, "overlaps_test_product"]

    train_rows = (frame["split"] == "") & ~is_test_origin
    q_dev = _map_unique(frame["qkey"], lambda q: _uniform(q, config.seed * 1_000 + 2)) < config.dev_query_frac
    p_dev = _map_unique(frame["pkey"], lambda p: _uniform(p, config.seed * 1_000 + 3)) < config.dev_product_frac
    frame.loc[train_rows & q_dev & p_dev, "split"] = "dev"
    frame.loc[train_rows & ~q_dev & ~p_dev, "split"] = "train"
    mixed = train_rows & (q_dev ^ p_dev)
    frame.loc[mixed, ["split", "reason"]] = [DISCARDED, "dev_holdout_cross"]

    # 4. Held-out products must not appear as hard negatives inside Train.
    held_products = set(frame.loc[frame["split"].isin(["dev", "test", "test2"]), "pkey"])
    in_train = frame["split"] == "train"
    leaky_neg = in_train & frame["nkey"].isin(held_products)
    _nullify_negative(frame, leaky_neg, "negative_in_heldout_product")
    frame.loc[leaky_neg & (frame["reason"] == ""), "reason"] = "negative_in_heldout_product"
    # Nullifying a negative can create new duplicates inside Train.
    dup_after = in_train & frame.duplicated(["qkey", "pkey", "nkey", "split"], keep="first")
    frame.loc[dup_after, ["split", "reason"]] = [DISCARDED, "duplicate"]

    violations = verify_isolation(frame, config)
    assert not violations, f"isolation violated: {violations}"
    return frame, build_manifest(frame, config)


def verify_isolation(frame: pd.DataFrame, config: InternalSplitConfig) -> list[str]:
    """Returns a list of violated isolation rules (empty = clean)."""
    keys = {name: frame[frame["split"] == name] for name in SPLIT_NAMES}
    problems: list[str] = []

    def shared(col: str, a: str, b: str) -> int:
        return len(set(keys[a][col]) & set(keys[b][col]))

    for a, b in (("train", "dev"), ("train", "test"), ("train", "test2"),
                 ("dev", "test"), ("dev", "test2"), ("test", "test2")):
        if shared("qkey", a, b):
            problems.append(f"query shared between {a} and {b}")
    if shared("pkey", "train", "dev"):
        problems.append("product shared between train and dev")
    if config.test_disjoint == "query_and_product":
        for other in ("train", "dev"):
            for test_name in ("test", "test2"):
                if shared("pkey", other, test_name):
                    problems.append(f"product shared between {other} and {test_name}")
    heldout = set(frame.loc[frame["split"].isin(["dev", "test", "test2"]), "pkey"])
    if set(keys["train"]["nkey"]) & (heldout - {""}):
        problems.append("held-out product used as a hard negative in train")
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
    discarded = frame[frame["split"] == DISCARDED]
    changed = frame[(frame["split"] != DISCARDED) & (frame["reason"] != "")]
    lines = sorted(
        f"{s}\x00{q}\x00{p}\x00{n}"
        for s, q, p, n in zip(frame["split"], frame["qkey"], frame["pkey"], frame["nkey"])
    )
    fingerprint = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]
    return {
        "config": config.to_dict(),
        "config_hash": config.hash(),
        "input_rows": int(len(frame)),
        "parts": counts,
        "discarded_rows": int(len(discarded)),
        "discard_reasons": {k: int(v) for k, v in discarded["reason"].value_counts().items()},
        "modified_rows": {k: int(v) for k, v in changed["reason"].value_counts().items()},
        # Counted before duplicate removal: a row whose negative was removed often becomes a
        # duplicate of the same pair in the `positives` subset and is then discarded.
        "negatives_removed": {
            k: int(v) for k, v in frame.loc[frame["neg_note"] != "", "neg_note"].value_counts().items()
        },
        "fingerprint": fingerprint,
    }


def format_manifest(manifest: dict) -> str:
    """Short human-readable summary for a notebook cell."""
    total = manifest["input_rows"]
    lines = [f"input rows: {total:,} | config {manifest['config_hash']} | fingerprint {manifest['fingerprint']}"]
    for name, stats in manifest["parts"].items():
        lines.append(
            f"  {name:<6} rows={stats['rows']:>8,} ({100 * stats['rows'] / total:4.1f}%)"
            f" queries={stats['unique_queries']:>7,} products={stats['unique_products']:>6,}"
            f" hard_neg_rows={stats['rows_with_hard_negative']:>7,}"
        )
    lines.append(f"  discarded rows={manifest['discarded_rows']:,} -> {manifest['discard_reasons']}")
    lines.append(f"  modified rows (kept) -> {manifest['modified_rows']}")
    lines.append(f"  negatives removed (before dedup) -> {manifest['negatives_removed']}")
    return "\n".join(lines)
