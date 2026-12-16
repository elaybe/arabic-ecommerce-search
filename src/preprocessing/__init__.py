"""Swappable text preprocessing layer (standard library only)."""

from src.preprocessing.registry import (
    DEFAULT_LEVEL,
    LEVEL0_STEPS,
    LEVEL1_STEPS,
    compose,
    get_preprocessor,
    list_preprocessors,
    preprocess,
    preprocess_many,
    register_preprocessor,
)

__all__ = [
    "DEFAULT_LEVEL",
    "LEVEL0_STEPS",
    "LEVEL1_STEPS",
    "compose",
    "get_preprocessor",
    "list_preprocessors",
    "preprocess",
    "preprocess_many",
    "register_preprocessor",
]
