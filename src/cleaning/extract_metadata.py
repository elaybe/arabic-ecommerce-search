"""Stage 03: split weight/quantity and model code out of the product name.

Extracts patterns such as "- 500 غ" or "(M-46)" into separate columns, which
leaves a cleaner product-name column for semantic embedding.
"""

import re

import pandas as pd

# Pattern: optional dash + number + common Arabic unit (g, kg, ml, liter, ...)
_WEIGHT_PATTERN = re.compile(
    r"-?\s*(\d+(?:\.\d+)?)\s*(غ|كغ|مل|لتر|جم|كجم)\b"
)

# Pattern: model code in parentheses, e.g. (M-46) or (H25)
_MODEL_CODE_PATTERN = re.compile(r"\(([A-Za-z]?-?\d+[A-Za-z]?)\)")


def extract_weight_and_model(
    df: pd.DataFrame, column: str = "product_name_ar_normalized"
) -> pd.DataFrame:
    """Extracts weight/quantity and model code into separate columns.

    Args:
        df: Input DataFrame, preferably after the normalization stage.
        column: Source column to extract the information from.

    Returns:
        A new DataFrame with extra columns: weight_value, weight_unit, model_code.
    """
    df = df.copy()

    weight_extracted = df[column].str.extract(_WEIGHT_PATTERN)
    df["weight_value"] = pd.to_numeric(weight_extracted[0], errors="coerce")
    df["weight_unit"] = weight_extracted[1]

    df["model_code"] = df[column].str.extract(_MODEL_CODE_PATTERN)[0]

    n_weight = df["weight_value"].notna().sum()
    n_model = df["model_code"].notna().sum()
    print(f"[extract_metadata] weight/quantity extracted: {n_weight:,} | model code extracted: {n_model:,}")

    return df
