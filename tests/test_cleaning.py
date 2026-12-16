"""Simple tests for the functions in src/cleaning/.

Run: pytest tests/
"""

import pandas as pd

from src.cleaning.dedup import remove_exact_duplicates
from src.cleaning.extract_metadata import extract_weight_and_model
from src.cleaning.normalize_arabic import normalize_arabic_text


def test_normalize_arabic_unifies_alef():
    assert normalize_arabic_text("إعلان") == "اعلان"
    assert normalize_arabic_text("آلة") == "الة"
    assert normalize_arabic_text("أحمد") == "احمد"


def test_normalize_arabic_collapses_spaces():
    assert normalize_arabic_text("فراغ    زائد") == "فراغ زائد"
    assert normalize_arabic_text("  مسافة طرفية  ") == "مسافة طرفية"


def test_normalize_arabic_handles_non_string():
    assert normalize_arabic_text(None) is None
    assert pd.isna(normalize_arabic_text(float("nan")))


def test_remove_exact_duplicates():
    df = pd.DataFrame(
        {
            "product_id": ["1", "1", "2"],
            "product_name_ar": ["قميص", "قميص", "بنطلون"],
        }
    )
    result = remove_exact_duplicates(df)
    assert len(result) == 2


def test_extract_weight_and_model():
    df = pd.DataFrame(
        {
            "product_name_ar_normalized": [
                "شامبو - 500 مل",
                "عطر رجالي (M-46)",
                "بدلة مواليد",
            ]
        }
    )
    result = extract_weight_and_model(df)
    assert result.loc[0, "weight_value"] == 500
    assert result.loc[0, "weight_unit"] == "مل"
    assert result.loc[1, "model_code"] == "M-46"
    assert pd.isna(result.loc[2, "weight_value"])
