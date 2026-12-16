"""Tests for src/preprocessing/.

Run: pytest tests/test_preprocessing.py
"""

import pytest

from src.preprocessing import (
    compose,
    get_preprocessor,
    list_preprocessors,
    preprocess,
    preprocess_many,
    register_preprocessor,
)
from src.preprocessing import steps


def test_remove_diacritics_keeps_base_letters():
    assert steps.remove_diacritics("عِطْرٌ") == "عطر"


def test_remove_tatweel():
    assert steps.remove_tatweel("عـــطـــر") == "عطر"


def test_normalize_digits_both_digit_sets():
    assert steps.normalize_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"
    assert steps.normalize_digits("۰۱۲۳۴۵۶۷۸۹") == "0123456789"
    assert steps.normalize_digits("500 مل") == "500 مل"


def test_nfkc_expands_presentation_forms():
    assert steps.nfkc("ﻻ") == "لا"  # lam-alef ligature


def test_collapse_whitespace_handles_tabs_and_edges():
    assert steps.collapse_whitespace("  شامبو \t  اطفال \n") == "شامبو اطفال"


def test_level0_end_to_end():
    assert preprocess("  عِطْـــر   ٥٠٠ مل ", "level0") == "عطر 500 مل"


def test_level0_does_not_touch_hamza_or_ta_marbuta():
    # Alef variants and ta marbuta belong to later levels, not level 0.
    text = "أحذية إسلامية آلة مدرسة"
    assert preprocess(text, "level0") == text


def test_level0_keeps_composed_hamza_from_decomposed_input():
    decomposed = "أحمد"  # alef + combining hamza above
    assert preprocess(decomposed, "level0") == "أحمد"


def test_level0_leaves_latin_and_codes_alone():
    assert preprocess("Nike Air (M-46)", "level0") == "Nike Air (M-46)"


@pytest.mark.parametrize(
    "text",
    ["  عِطْـــر   ٥٠٠ مل ", "Nike  Air", "", "ﻻ شامبو", "أحذية ٣٠٠ غ"],
)
def test_level0_is_idempotent(text):
    pre = get_preprocessor("level0")
    assert pre(pre(text)) == pre(text)


def test_non_string_values_pass_through():
    pre = get_preprocessor("level0")
    assert pre(None) is None
    assert pre(float("nan")) != pre(float("nan"))  # NaN stays NaN


def test_raw_is_identity():
    text = "  عِطْـــر   ٥٠٠ "
    assert preprocess(text, "raw") == text


def test_registry_lists_builtin_levels():
    assert {"raw", "level0"} <= set(list_preprocessors())


def test_unknown_preprocessor_raises_helpful_error():
    with pytest.raises(KeyError, match="Available"):
        get_preprocessor("does_not_exist")


def test_register_new_level_extends_level0():
    from src.preprocessing.registry import LEVEL0_STEPS

    def upper_latin(text: str) -> str:
        return text.upper()

    register_preprocessor(
        "test_level_x", compose(*LEVEL0_STEPS, upper_latin), overwrite=True
    )
    assert preprocess("nike  ٥", "test_level_x") == "NIKE 5"


def test_register_duplicate_name_requires_overwrite():
    with pytest.raises(ValueError):
        register_preprocessor("level0", lambda t: t)


def test_preprocess_many_returns_list():
    assert preprocess_many(["  أ ", "٣"], "level0") == ["أ", "3"]


def test_level1_unifies_alef_yeh_kaf_on_top_of_level0():
    assert preprocess("أإآٱ", "level1") == "اااا"
    assert preprocess("مستشفى", "level1") == "مستشفي"
    assert preprocess("کی", "level1") == "كي"
    assert preprocess("كَهرباءٌ ٣", "level1") == "كهرباء 3"


def test_level1_is_idempotent_and_registered():
    pre = get_preprocessor("level1")
    text = "  إِسْتِيرَاد  مستشفى ٥ "
    assert pre(pre(text)) == pre(text)
    assert "level1" in list_preprocessors()
