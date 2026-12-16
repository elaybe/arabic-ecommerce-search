"""Every shipped config must load and validate (PES R8).

Run: pytest tests/test_configs.py
"""

from pathlib import Path

import pytest

from src.config import PROJECT_ROOT
from src.lab.config import load_config

CONFIGS = sorted((PROJECT_ROOT / "configs").glob("*.yaml"))


def test_configs_exist():
    assert CONFIGS, "no configs found"


@pytest.mark.parametrize("path", CONFIGS, ids=[p.name for p in CONFIGS])
def test_config_loads_and_validates(path: Path):
    cfg = load_config(path)
    assert cfg.name  # the name inside the file is the default run name


def test_reference_finetune_differs_from_baseline_only_in_model_and_train_data():
    base = load_config(PROJECT_ROOT / "configs" / "baseline_qwen3_level0.yaml")
    ref = load_config(PROJECT_ROOT / "configs" / "presto_ref_finetuned.yaml")
    assert set(base.differs_from(ref)) == {"model", "train_data"}
