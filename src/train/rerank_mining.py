"""Hard-negative mining for ce-rerank from the outputs of Hybrid Fusion.

Why: a reranker should train on the mistakes the first stage really makes. Hybrid Fusion is the first
stage (Meilisearch + qwen06-lora, score fusion with the top Meilisearch results protected), so its top-50
list for a Train query is the natural source of "hard" negatives.

The work is split in two on purpose:

    1. retrieve  (slow, needs Meilisearch and the dense model): the top-N Hybrid Fusion list per Train query
                 is saved once as raw `records`.
    2. select    (instant, pure Python, this module): turn records into training groups. Changing the
                 selection strategy never needs a new retrieval.

A record is a dict:
    {"qkey": str, "query": str, "pos_keys": [str], "pos_texts": [str],
     "dataset_neg_texts": [str],                       # the dataset's own hard negatives (optional use)
     "candidates": [[item_id, text], ...]}             # Hybrid Fusion order, best first

A group is {"query": str, "docs": [positive, neg_1, ..., neg_n]}, the positive first, which is what
`src.train.rerank.train_reranker` expects.

No torch or network imports here, so everything is unit-testable without a GPU.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

STRATEGIES = ("top", "random", "mix")
MISSING_POSITIVE = ("inject", "skip")


# ---------------------------------------------------------------------------------------------
# Hybrid Fusion fusion (pure copy of the validated recipe: protect-top5, CombSUM alpha 0.5)
# ---------------------------------------------------------------------------------------------

def _minmax(pairs: list[tuple[str, float]]) -> dict[str, float]:
    """Per-query min-max normalization of one result list; a constant list maps to 1.0."""
    if not pairs:
        return {}
    lo = min(s for _, s in pairs)
    hi = max(s for _, s in pairs)
    return {i: ((s - lo) / (hi - lo) if hi > lo else 1.0) for i, s in pairs}


def hybrid_fusion(dense_pairs: list[tuple[str, float]], lexical_pairs: list[tuple[str, float]],
                k: int = 50, alpha: float = 0.5, protect: int = 5) -> list[str]:
    """Hybrid Fusion ranking: the lexical top-`protect` stay in place, the rest is ordered by CombSUM.

    fused = alpha * dense_norm + (1 - alpha) * lexical_norm, items missing from a list score 0 there.
    Both inputs are (item_id, score) lists, best first. Ties break by item_id for determinism.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    dense, lexical = _minmax(dense_pairs), _minmax(lexical_pairs)
    fused = sorted(set(dense) | set(lexical),
                   key=lambda i: (-(alpha * dense.get(i, 0.0) + (1 - alpha) * lexical.get(i, 0.0)), i))
    head = [i for i, _ in lexical_pairs[:protect]]
    seen = set(head)
    return (head + [i for i in fused if i not in seen])[:k]


# ---------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Cheap, language-neutral key for duplicate detection: lowercase and collapsed whitespace."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


@dataclass(frozen=True)
class MiningConfig:
    n_negatives: int = 7
    strategy: str = "mix"            # top: best ranks | random: uniform over the list | mix: half top, half random
    skip_top: int = 0                # leading ranks ignored as likely false negatives (unlabeled relevant items)
    max_dataset_negatives: int = 0   # how many of the dataset's own hard negatives to put first (0 = none)
    missing_positive: str = "inject" # positive not in the list: "inject" it anyway, or "skip" the query
    seed: int = 42

    def validate(self) -> None:
        if self.n_negatives < 1:
            raise ValueError("n_negatives must be >= 1")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {self.strategy!r}")
        if self.missing_positive not in MISSING_POSITIVE:
            raise ValueError(f"missing_positive must be one of {MISSING_POSITIVE}")
        if self.skip_top < 0:
            raise ValueError("skip_top must be >= 0")
        if not 0 <= self.max_dataset_negatives <= self.n_negatives:
            raise ValueError("max_dataset_negatives must be in [0, n_negatives]")

    def to_dict(self) -> dict:
        return asdict(self)


def dedupe_candidates(candidates: list, drop_texts: set[str]) -> list[tuple[str, str]]:
    """Keeps one candidate per normalized text, in rank order, so the model sees each text once.

    Candidates whose normalized text is in `drop_texts` (the positives' texts) are removed, so a
    duplicate of the positive can never become a negative.
    """
    seen = set(drop_texts)
    out = []
    for item_id, text in candidates:
        key = normalize_text(text)
        if key in seen:
            continue
        seen.add(key)
        out.append((str(item_id), str(text)))
    return out


def _pick(pool: list[tuple[str, str]], n: int, strategy: str, rng: random.Random) -> list[str]:
    """Chooses up to n texts from a rank-ordered pool."""
    if strategy == "top":
        return [t for _, t in pool[:n]]
    if strategy == "random":
        return [t for _, t in rng.sample(pool, min(n, len(pool)))]
    n_top = math.ceil(n / 2)                       # mix: the hardest half, then random from the rest
    head, rest = pool[:n_top], pool[n_top:]
    return [t for _, t in head] + [t for _, t in rng.sample(rest, min(n - len(head), len(rest)))]


def build_mined_groups(records: list[dict], cfg: MiningConfig,
                       filler_texts: list[str] | None = None) -> tuple[list[dict], dict]:
    """Turns retrieval records into training groups (one group per (query, positive)).

    Steps per record: drop the positives and duplicates of them from the candidates, deduplicate the
    rest by normalized text, skip the first `skip_top` ranks, then pick negatives by `cfg.strategy`.
    If fewer than n_negatives remain, `filler_texts` (random products) top the group up; without
    filler the group is dropped.

    Returns:
        (groups, stats). `stats` counts what happened so a run can be judged: how often the positive
        was inside the retrieved list, how many groups were skipped or filled.
    """
    cfg.validate()
    rng = random.Random(cfg.seed)
    stats = {"records": len(records), "groups": 0, "positive_in_list": 0, "positive_missing": 0,
             "skipped_missing_positive": 0, "dropped_short": 0, "filled": 0}
    groups = []
    for rec in records:
        pos_keys, pos_texts = list(rec["pos_keys"]), list(rec["pos_texts"])
        cand_ids = {str(i) for i, _ in rec["candidates"]}
        pos_key_set = {str(k) for k in pos_keys}
        pos_norm = {normalize_text(t) for t in pos_texts}
        pool = dedupe_candidates([(i, t) for i, t in rec["candidates"] if str(i) not in pos_key_set], pos_norm)
        pool = pool[cfg.skip_top:]
        for pkey, ptext in zip(pos_keys, pos_texts):
            if str(pkey) in cand_ids:
                stats["positive_in_list"] += 1
            else:
                stats["positive_missing"] += 1
                if cfg.missing_positive == "skip":
                    stats["skipped_missing_positive"] += 1
                    continue
            negs, used = [], {normalize_text(ptext)}
            for text in list(rec.get("dataset_neg_texts") or [])[:cfg.max_dataset_negatives]:
                if normalize_text(text) not in used:
                    negs.append(str(text)); used.add(normalize_text(text))
            remaining = [(i, t) for i, t in pool if normalize_text(t) not in used]
            for text in _pick(remaining, cfg.n_negatives - len(negs), cfg.strategy, rng):
                negs.append(text); used.add(normalize_text(text))
            if len(negs) < cfg.n_negatives and filler_texts:
                for text in rng.sample(filler_texts, min(len(filler_texts), 4 * cfg.n_negatives)):
                    if len(negs) >= cfg.n_negatives:
                        break
                    if normalize_text(text) not in used:
                        negs.append(str(text)); used.add(normalize_text(text)); stats["filled"] += 1
            if len(negs) < cfg.n_negatives:
                stats["dropped_short"] += 1
                continue
            groups.append({"query": rec["query"], "docs": [str(ptext)] + negs[:cfg.n_negatives]})
    rng.shuffle(groups)
    stats["groups"] = len(groups)
    return groups, stats


# ---------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------

def groups_to_rows(groups: list[dict]) -> list[dict]:
    """Flat (query, product_text, label) rows, label 1 for the positive and 0 for negatives."""
    return [{"query": g["query"], "product_text": d, "label": int(i == 0)}
            for g in groups for i, d in enumerate(g["docs"])]


def rows_to_groups(rows: list[dict]) -> list[dict]:
    """Inverse of `groups_to_rows`: consecutive rows of one group, positive first."""
    groups, cur = [], None
    for r in rows:
        if r["label"] == 1:
            cur = {"query": r["query"], "docs": [r["product_text"]]}
            groups.append(cur)
        elif cur is None or cur["query"] != r["query"]:
            raise ValueError("a negative row appears before the positive of its group")
        else:
            cur["docs"].append(r["product_text"])
    return groups


def save_jsonl(rows: list[dict], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------------------------
# EX01: teacher-filtered negatives (Arm A)
# ---------------------------------------------------------------------------------------------

def teacher_pairs(records: list[dict]) -> list[tuple[str, str]]:
    """Unique (query, text) pairs a teacher must score for `build_filtered_groups`: positives and candidates."""
    seen, out = set(), []
    for rec in records:
        for text in list(rec["pos_texts"]) + [t for _, t in rec["candidates"]]:
            key = (rec["query"], normalize_text(text))
            if key not in seen:
                seen.add(key)
                out.append((rec["query"], str(text)))
    return out


def build_filtered_groups(records: list[dict], teacher: dict, max_negatives: int = 15,
                          margin: float = 0.0) -> tuple[list[dict], dict]:
    """Arm A of EX01: Hybrid Fusion candidates, deduplicated, filtered by a teacher, hardest first, capped.

    One group per (query, positive). The candidates are the Hybrid Fusion list in rank order (rank = hardness).
    Steps: drop the positives and texts identical to them, keep one candidate per normalized text, then drop
    every negative the teacher scores at or above (positive score - margin): such a "negative" is most likely an
    unlabeled relevant product (a false negative). The first `max_negatives` survivors are kept; a group with
    fewer survivors keeps all of them (variable group size), a group with none is dropped.

    Args:
        teacher: {(query, normalize_text(text)): score}, e.g. from bge-reranker-v2-m3 over `teacher_pairs`.
    """
    if max_negatives < 1:
        raise ValueError("max_negatives must be >= 1")
    stats = {"records": len(records), "groups": 0, "positive_in_list": 0, "positive_missing": 0,
             "candidates_after_dedupe": 0, "removed_by_teacher": 0, "kept_negatives": 0,
             "groups_capped": 0, "dropped_no_negative": 0}
    groups = []
    for rec in records:
        q = rec["query"]
        pos_key_set = {str(k) for k in rec["pos_keys"]}
        pos_norm = {normalize_text(t) for t in rec["pos_texts"]}
        cand_ids = {str(i) for i, _ in rec["candidates"]}
        pool = dedupe_candidates([(i, t) for i, t in rec["candidates"] if str(i) not in pos_key_set], pos_norm)
        for pkey, ptext in zip(rec["pos_keys"], rec["pos_texts"]):
            stats["positive_in_list" if str(pkey) in cand_ids else "positive_missing"] += 1
            stats["candidates_after_dedupe"] += len(pool)
            limit = teacher[(q, normalize_text(ptext))] - margin
            kept = [t for _, t in pool if teacher[(q, normalize_text(t))] < limit]
            stats["removed_by_teacher"] += len(pool) - len(kept)
            if not kept:
                stats["dropped_no_negative"] += 1
                continue
            if len(kept) > max_negatives:
                stats["groups_capped"] += 1
            kept = kept[:max_negatives]
            stats["kept_negatives"] += len(kept)
            groups.append({"query": q, "docs": [str(ptext)] + kept})
    random.Random(42).shuffle(groups)
    stats["groups"] = len(groups)
    return groups, stats

