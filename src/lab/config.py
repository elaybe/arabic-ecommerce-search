"""Experiment configuration (PES rule R8: every run is driven by a config file).

A config is a small YAML file under `configs/`. It is the single description of an
experiment: change a field, get a different experiment, with a different hash.

Usage:
    from src.lab.config import load_config

    cfg = load_config("configs/baseline_qwen3_level0.yaml")
    cfg2 = cfg.replace(preprocess="level1")      # a new, validated config
    cfg.differs_from(cfg2)                       # {"preprocess": ("level0", "level1")}
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from src.data.splits import DEFAULT_RATIOS, DEFAULT_SEED, SPLITS, validate_ratios
from src.preprocessing import list_preprocessors

BENCH_REPO = "prestoai/arabic-ecom-search-bench"

# Fields that do not change what is computed, so they are ignored when comparing runs.
NON_SCIENTIFIC_FIELDS = ("name", "notes", "batch_size")


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything that defines one retrieval experiment."""

    name: str
    model: str = "Qwen/Qwen3-Embedding-0.6B"
    preprocess: str = "level0"          # a name from src.preprocessing
    split: str = "dev"                  # which query split is evaluated: train | dev | test
    seed: int = DEFAULT_SEED            # seed for the split and for query subsampling
    ratios: dict = None                 # None -> DEFAULT_RATIOS (set in __post_init__)
    n_queries: int | None = None        # None -> all queries of the split
    max_seq_length: int = 128
    batch_size: int = 128
    padding_side: str = "left"          # last-token pooling models (Qwen3) expect "left"
    k: int = 50                         # results per query written to the run file
    cutoffs: tuple = (10, 20, 50)       # cutoffs passed to the official evaluate.py
    bench_repo: str = BENCH_REPO
    train_data: str | None = None       # HF dataset of training queries, used only for the leakage check
    notes: str = ""

    def __post_init__(self):
        if self.ratios is None:
            object.__setattr__(self, "ratios", dict(DEFAULT_RATIOS))
        object.__setattr__(self, "cutoffs", tuple(int(c) for c in self.cutoffs))
        self.validate()

    def validate(self) -> None:
        """Raises ValueError on any field that cannot produce a sound experiment."""
        if not self.name or "/" in self.name or self.name.startswith("."):
            raise ValueError(f"name must be a simple identifier, got {self.name!r}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if self.preprocess not in list_preprocessors():
            raise ValueError(
                f"unknown preprocess {self.preprocess!r}; available: {list_preprocessors()}"
            )
        validate_ratios(self.ratios)
        if self.ratios[self.split] == 0:
            raise ValueError(
                f"split {self.split!r} has ratio 0 in {self.ratios}, so it contains no queries")
        if self.n_queries is not None and self.n_queries <= 0:
            raise ValueError("n_queries must be positive or None")
        if self.k < max(self.cutoffs):
            raise ValueError(f"k={self.k} must be >= the largest cutoff {max(self.cutoffs)}")
        if self.padding_side not in ("left", "right"):
            raise ValueError("padding_side must be 'left' or 'right'")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cutoffs"] = list(self.cutoffs)
        return d

    def replace(self, **changes) -> "ExperimentConfig":
        """Returns a validated copy with some fields changed."""
        unknown = set(changes) - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        return replace(self, **changes)

    def hash(self) -> str:
        """Short stable hash of the fields that define the experiment."""
        d = {k: v for k, v in self.to_dict().items() if k not in NON_SCIENTIFIC_FIELDS}
        blob = json.dumps(d, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:10]

    def differs_from(self, other: "ExperimentConfig") -> dict[str, tuple]:
        """Fields (except name/notes/batch_size) whose values differ: {field: (mine, theirs)}."""
        a, b = self.to_dict(), other.to_dict()
        return {k: (a[k], b[k]) for k in a if k not in NON_SCIENTIFIC_FIELDS and a[k] != b[k]}


def config_from_dict(data: dict) -> ExperimentConfig:
    known = {f.name for f in fields(ExperimentConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    return ExperimentConfig(**data)


def load_config(path) -> ExperimentConfig:
    """Loads and validates a YAML config file."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return config_from_dict(data)


def save_config(cfg: ExperimentConfig, path) -> None:
    """Writes a config as YAML (the copy stored next to every run)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
