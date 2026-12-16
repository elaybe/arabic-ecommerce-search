"""Deterministic Train/Dev/Test split of queries (PES rule R4).

Queries are split by their RAW text, before any preprocessing, so the same query never
appears in two splits and the assignment does not depend on a preprocessing choice.

The assignment is a hash of (seed, text): it is stable, needs no stored state, and adding
new queries later never moves an existing query to another split.

Usage:
    from src.data import split_queries, split_sizes

    labels = split_queries(query_texts, seed=42)       # ["train", "dev", "train", ...]
    split_sizes(labels)                                # {"train": 20310, "dev": 4350, ...}

Design notes:
    - The ratios are a PES default (0/50/50: benchmark queries are for evaluation only). Change them in a config file, never in code,
      and decide them BEFORE the first result is looked at.
    - Raw-text splitting can still leak: "عطر" and "عطر " are different raw texts but the
      same query after preprocessing. `cross_split_overlap` measures this so it is a known
      number and not a silent assumption.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Callable, Mapping, Sequence

SPLITS = ("train", "dev", "test")
DEFAULT_SEED = 42
# The benchmark is evaluation-only (training data is a separate dataset), so it has no train share.
DEFAULT_RATIOS: dict[str, float] = {"train": 0.0, "dev": 0.50, "test": 0.50}


def validate_ratios(ratios: Mapping[str, float]) -> None:
    """Checks that ratios has exactly the split names, is non-negative and sums to 1.

    Raises:
        ValueError: if any condition fails.
    """
    if set(ratios) != set(SPLITS):
        raise ValueError(f"ratios must have exactly the keys {SPLITS}, got {sorted(ratios)}")
    if any(r < 0 for r in ratios.values()):
        raise ValueError("ratios must be non-negative")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1, got {total}")


def _edges(ratios: Mapping[str, float]) -> list[tuple[str, float]]:
    """Cumulative upper bounds per split, in SPLITS order."""
    validate_ratios(ratios)
    edges, acc = [], 0.0
    for name in SPLITS:
        acc += ratios[name]
        edges.append((name, acc))
    return edges


def _uniform(text: str, seed: int) -> float:
    """Maps (seed, text) to a stable number in [0, 1)."""
    digest = hashlib.sha256(f"{seed}\x00{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _pick(u: float, edges: Sequence[tuple[str, float]]) -> str:
    for name, edge in edges:
        if u < edge:
            return name
    return edges[-1][0]


def assign_split(
    query_text: str,
    seed: int = DEFAULT_SEED,
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
) -> str:
    """Returns the split ("train", "dev" or "test") of one query."""
    return _pick(_uniform(query_text, seed), _edges(ratios))


def split_queries(
    query_texts: Sequence[str],
    seed: int = DEFAULT_SEED,
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
) -> list[str]:
    """Returns one split label per query, aligned with query_texts.

    Identical texts always get the same label, wherever they appear in the list.
    """
    edges = _edges(ratios)
    return [_pick(_uniform(text, seed), edges) for text in query_texts]


def split_sizes(labels: Sequence[str]) -> dict[str, int]:
    """Counts queries per split (every split is present, possibly with 0)."""
    counts = Counter(labels)
    return {name: counts.get(name, 0) for name in SPLITS}


def cross_split_overlap(
    query_texts: Sequence[str],
    labels: Sequence[str],
    preprocessor: Callable[[str], str],
) -> dict:
    """Measures queries that become identical after preprocessing yet sit in different splits.

    Returns:
        {"n_texts_in_multiple_splits": int, "n_queries_affected": int, "examples": [str, ...]}
    """
    if len(query_texts) != len(labels):
        raise ValueError("query_texts and labels must have the same length")
    splits_of: dict[str, set[str]] = {}
    count_of: Counter = Counter()
    for text, label in zip(query_texts, labels):
        key = str(preprocessor(text))
        splits_of.setdefault(key, set()).add(label)
        count_of[key] += 1
    shared = [key for key, seen in splits_of.items() if len(seen) > 1]
    return {
        "n_texts_in_multiple_splits": len(shared),
        "n_queries_affected": sum(count_of[key] for key in shared),
        "examples": shared[:5],
    }
