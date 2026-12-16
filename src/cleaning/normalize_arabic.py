"""Stage 02: Arabic text normalization to improve embedding matches.

Unifies alef forms and collapses repeated whitespace.
Latin brand names (Nike, Zara, ...) are deliberately left untouched: automatic
spelling correction on them is risky. If a fuzzy-matching dictionary is ever
needed, it belongs in a separate later stage.
"""

import re

import pandas as pd


def normalize_arabic_text(text: str) -> str:
    """Unifies alef forms (أ/إ/آ -> ا) and collapses repeated whitespace.

    Args:
        text: Original text. Non-string values (NaN, for example) are returned unchanged.

    Returns:
        The normalized text.
    """
    if not isinstance(text, str):
        return text

    # Unify alef forms
    text = re.sub(r"[إأآ]", "ا", text)

    # Collapse repeated whitespace and trim both ends
    text = re.sub(r"\s{2,}", " ", text).strip()

    return text


def apply_normalization(df: pd.DataFrame, column: str = "product_name_ar") -> pd.DataFrame:
    """Applies normalize_arabic_text to the product-name column.

    Args:
        df: Input DataFrame.
        column: Name of the column to normalize.

    Returns:
        A new DataFrame with an extra column `{column}_normalized`.
    """
    df = df.copy()
    df[f"{column}_normalized"] = df[column].apply(normalize_arabic_text)

    changed = (df[column] != df[f"{column}_normalized"]).sum()
    print(f"[normalize] rows actually changed: {changed:,} of {len(df):,}")

    return df
