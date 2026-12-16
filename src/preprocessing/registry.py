"""Named, swappable preprocessors.

The preprocessing layer is intentionally variable: every experiment picks a
preprocessor by name, and new levels are added without touching existing code.

Usage:
    from src.preprocessing import get_preprocessor, preprocess_many

    pre = get_preprocessor("level0")
    pre("  عِطْـــر   ٥٠٠ مل ")        # -> "عطر 500 مل"
    queries = preprocess_many(raw_queries, "level0")

Adding a new level (example):
    from src.preprocessing.registry import compose, register_preprocessor, LEVEL0_STEPS

    register_preprocessor("level1", compose(*LEVEL0_STEPS, my_new_step))

Rules every preprocessor must follow:
    - Pure and deterministic: same input, same output.
    - Idempotent: preprocess(preprocess(x)) == preprocess(x).
    - Non-string values (None, NaN) are returned unchanged.
    - The exact same preprocessor is applied to training data, dev/test queries
      and the product catalog.
"""

from __future__ import annotations

from typing import Iterable

from src.preprocessing.steps import (
    TextStep,
    collapse_whitespace,
    nfkc,
    normalize_digits,
    remove_diacritics,
    remove_tatweel,
    unify_alef,
    unify_kaf,
    unify_yeh,
)

DEFAULT_LEVEL = "level0"

_REGISTRY: dict[str, TextStep] = {}


def compose(*steps: TextStep) -> TextStep:
    """Chains steps left to right into one text -> text function.

    The composed function returns non-string inputs unchanged.
    """

    def run(text):
        if not isinstance(text, str):
            return text
        for step in steps:
            text = step(text)
        return text

    return run


def register_preprocessor(name: str, fn: TextStep, overwrite: bool = False) -> None:
    """Registers a preprocessor under a name.

    Raises:
        ValueError: if the name already exists and overwrite is False.
    """
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"Preprocessor '{name}' is already registered")
    _REGISTRY[name] = fn


def get_preprocessor(name: str = DEFAULT_LEVEL) -> TextStep:
    """Returns the preprocessor registered under the given name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown preprocessor '{name}'. Available: {available}") from None


def list_preprocessors() -> list[str]:
    """Returns all registered preprocessor names, sorted."""
    return sorted(_REGISTRY)


def preprocess(text, name: str = DEFAULT_LEVEL):
    """Applies the named preprocessor to a single value."""
    return get_preprocessor(name)(text)


def preprocess_many(texts: Iterable, name: str = DEFAULT_LEVEL) -> list:
    """Applies the named preprocessor to every item and returns a list."""
    fn = get_preprocessor(name)
    return [fn(t) for t in texts]


# Level 0: safe noise removal only. Hamza forms and ta marbuta are left intact.
LEVEL0_STEPS: tuple[TextStep, ...] = (
    nfkc,
    remove_tatweel,
    remove_diacritics,
    normalize_digits,
    collapse_whitespace,
)

# "raw" is the no-op baseline every ablation compares against.
register_preprocessor("raw", lambda text: text)
register_preprocessor("level0", compose(*LEVEL0_STEPS))

# Level 1: level0 + unification of alef variants, yeh forms and Persian kaf.
# Lossy by design: it is only kept if the ablation shows a clear gain (docs/experiment-log.md).
LEVEL1_STEPS: tuple[TextStep, ...] = (*LEVEL0_STEPS, unify_alef, unify_yeh, unify_kaf)
register_preprocessor("level1", compose(*LEVEL1_STEPS))
