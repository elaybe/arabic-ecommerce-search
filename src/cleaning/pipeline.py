"""Chains all cleaning stages in order and saves each stage to data/interim/.

Usage:
    from src.cleaning.pipeline import run_cleaning_pipeline
    df_clean = run_cleaning_pipeline()
"""

import pandas as pd

from src.cleaning.dedup import remove_exact_duplicates
from src.cleaning.extract_metadata import extract_weight_and_model
from src.cleaning.normalize_arabic import apply_normalization
from src.config import (
    DEDUPED_PATH,
    FINAL_CLEAN_PATH,
    NORMALIZED_PATH,
    RAW_DATA_PATH,
    STRUCTURED_PATH,
)


def run_cleaning_pipeline(raw_path=RAW_DATA_PATH, save_interim: bool = True) -> pd.DataFrame:
    """Runs all cleaning stages in order: dedup -> normalize -> extract metadata.

    Args:
        raw_path: Path of the raw data file.
        save_interim: If True, saves each stage's output to data/interim/ and
            data/processed/. Disable it for quick runs that should not write files.

    Returns:
        The final DataFrame after all cleaning stages.
    """
    print(f"[pipeline] loading raw data from: {raw_path}")
    df = pd.read_csv(raw_path)
    print(f"[pipeline] original shape: {df.shape}")

    # Stage 01: remove duplicates
    df = remove_exact_duplicates(df)
    if save_interim:
        df.to_csv(DEDUPED_PATH, index=False)
        print(f"[pipeline] saved: {DEDUPED_PATH}")

    # Stage 02: normalize Arabic text
    df = apply_normalization(df)
    if save_interim:
        df.to_csv(NORMALIZED_PATH, index=False)
        print(f"[pipeline] saved: {NORMALIZED_PATH}")

    # Stage 03: extract weight and model code
    df = extract_weight_and_model(df)
    if save_interim:
        df.to_csv(STRUCTURED_PATH, index=False)
        print(f"[pipeline] saved: {STRUCTURED_PATH}")
        df.to_csv(FINAL_CLEAN_PATH, index=False)
        print(f"[pipeline] final version saved: {FINAL_CLEAN_PATH}")

    print(f"[pipeline] final shape: {df.shape}")
    return df


if __name__ == "__main__":
    run_cleaning_pipeline()
