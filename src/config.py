"""Central project settings: data paths and constants.

Never hardcode paths in any other file - always import them from here.
"""

from pathlib import Path

# Project root (computed automatically, regardless of where the script runs from)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "products_raw.csv"

INTERIM_DIR = DATA_DIR / "interim"
DEDUPED_PATH = INTERIM_DIR / "01_deduped.csv"
NORMALIZED_PATH = INTERIM_DIR / "02_normalized.csv"
STRUCTURED_PATH = INTERIM_DIR / "03_structured.csv"

PROCESSED_DIR = DATA_DIR / "processed"
FINAL_CLEAN_PATH = PROCESSED_DIR / "products_clean_final.csv"

# Reproducibility
RANDOM_SEED = 42

# Data columns
PRODUCT_ID_COL = "product_id"
PRODUCT_NAME_COL = "product_name_ar"
