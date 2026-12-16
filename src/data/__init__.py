"""Data utilities: deterministic splits (R4), Train/Dev from the training dataset (D003).

The legacy D001 layout (train/dev/test/test2) is in `src.data.internal_split_d001` and is loaded
by `prepare_internal_splits` (kept only to reproduce D001-era experiments)."""

from src.data.hf_train import DataSource, load_data_config, load_official_frames, prepare_internal_splits
from src.data.internal_split import (
    InternalSplitConfig,
    build_internal_splits,
    format_manifest,
    prepare_splits,
    verify_isolation,
)
from src.data.leakage import query_overlap
from src.data.splits import (
    DEFAULT_RATIOS,
    DEFAULT_SEED,
    SPLITS,
    assign_split,
    cross_split_overlap,
    split_queries,
    split_sizes,
    validate_ratios,
)

__all__ = [
    "DEFAULT_RATIOS",
    "DEFAULT_SEED",
    "DataSource",
    "InternalSplitConfig",
    "SPLITS",
    "assign_split",
    "build_internal_splits",
    "cross_split_overlap",
    "format_manifest",
    "load_data_config",
    "load_official_frames",
    "prepare_internal_splits",
    "prepare_splits",
    "query_overlap",
    "split_queries",
    "split_sizes",
    "validate_ratios",
    "verify_isolation",
]
