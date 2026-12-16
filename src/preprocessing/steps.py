"""Atomic text-normalization steps for Arabic e-commerce queries and products.

Every step is a pure function: str -> str. Steps are combined into named
preprocessors in registry.py. This module depends on the standard library only,
so it runs anywhere (for example on Kaggle) without installing anything.

Level 0 policy: only changes that remove noise without discarding information
a pretrained model could use. Hamza forms and ta marbuta are NOT touched here.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable

TextStep = Callable[[str], str]

# Kashida / tatweel: the elongation character used for decoration only.
_TATWEEL = "ـ"

# Arabic diacritics (tashkeel) and Quranic annotation marks.
# Ranges: U+0610-061A, U+064B-065F, U+0670, U+06D6-06DC, U+06DF-06E4,
# U+06E7-06E8, U+06EA-06ED.
_DIACRITICS_RE = re.compile(
    "[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۤۧۨ-ۭ]"
)

# Arabic-Indic digits (U+0660-0669) and Eastern Arabic-Indic digits
# (U+06F0-06F9) mapped to ASCII 0-9.
_DIGIT_MAP = str.maketrans(
    {
        **{chr(0x0660 + i): str(i) for i in range(10)},
        **{chr(0x06F0 + i): str(i) for i in range(10)},
    }
)

_WHITESPACE_RE = re.compile(r"\s+")


def nfkc(text: str) -> str:
    """Applies Unicode NFKC normalization.

    Converts Arabic presentation forms (for example the lam-alef ligature) to
    their base letters, full-width Latin letters to ASCII, and non-breaking
    spaces to normal spaces. Composed hamza letters stay composed.
    """
    return unicodedata.normalize("NFKC", text)


def remove_tatweel(text: str) -> str:
    """Removes the tatweel (kashida) elongation character."""
    return text.replace(_TATWEEL, "")


def remove_diacritics(text: str) -> str:
    """Removes Arabic diacritics (tashkeel) while keeping the base letters."""
    return _DIACRITICS_RE.sub("", text)


def normalize_digits(text: str) -> str:
    """Maps Arabic-Indic and Eastern Arabic-Indic digits to ASCII digits."""
    return text.translate(_DIGIT_MAP)


def collapse_whitespace(text: str) -> str:
    """Collapses any whitespace run into one space and trims both ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


# --- Level 1 steps: lossy unifications (they discard distinctions, so test them) ---

_ALEF_VARIANTS_RE = re.compile("[أإآٱ]")  # hamza above/below, madda, wasla


def unify_alef(text: str) -> str:
    """Maps alef variants (أ إ آ ٱ) to a bare alef (ا)."""
    return _ALEF_VARIANTS_RE.sub("ا", text)


def unify_yeh(text: str) -> str:
    """Maps alef maksura (ى) and Persian yeh (ی) to Arabic yeh (ي)."""
    return text.replace("ى", "ي").replace("ی", "ي")


def unify_kaf(text: str) -> str:
    """Maps Persian kaf (ک) to Arabic kaf (ك)."""
    return text.replace("ک", "ك")
