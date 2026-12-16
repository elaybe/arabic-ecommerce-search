"""Stage 01: remove fully duplicated rows.

Important: products with identical names but different product_id are kept
(they are different products sharing a generic name - see the EDA).
This module removes only rows that are duplicated entirely (same id and same name).
"""

import pandas as pd


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Removes fully duplicated rows (product_id and product_name_ar together).

    Args:
        df: DataFrame with at least product_id and product_name_ar.

    Returns:
        A new DataFrame without full duplicates, with the index reset.
    """
    before = len(df)
    df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)
    after = len(df_clean)

    print(f"[dedup] rows before: {before:,} | after: {after:,} | removed: {before - after:,}")
    return df_clean
