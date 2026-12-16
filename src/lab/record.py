"""Run records (PES rule R9): every run leaves config, data fingerprint, code version, metrics.

A run lives in `experiments/<name>/`:
    config.yaml   the exact config                       (tracked in git)
    record.json   provenance + headline metrics          (tracked in git)
    report.json   the official evaluate.py report        (tracked in git)
    run.jsonl     the ranked results sent to the scorer  (ignored, can be large)
and one row in `experiments/index.csv` (tracked) so all runs can be compared at a glance.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.lab.official_eval import ROWS

INDEX_NAME = "index.csv"


def git_state(repo_dir) -> dict:
    """Current commit and whether the working tree has uncommitted changes."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=repo_dir, capture_output=True, text=True)

    try:
        commit = run("rev-parse", "--short", "HEAD")
        status = run("status", "--porcelain")
    except (FileNotFoundError, OSError):
        return {"commit": "unknown", "dirty": None}
    if commit.returncode != 0:
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


def fingerprint(*parts: Sequence[str]) -> str:
    """Stable short hash of one or more lists of strings (identifies the exact data used)."""
    h = hashlib.sha256()
    for part in parts:
        for text in part:
            h.update(str(text).encode("utf-8"))
            h.update(b"\x00")
        h.update(b"\x01")
    return h.hexdigest()[:12]


def write_record(exp_dir, record: dict, report: dict) -> None:
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "record.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    (exp_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def read_record(exp_dir) -> tuple[dict, dict]:
    exp_dir = Path(exp_dir)
    try:
        record = json.loads((exp_dir / "record.json").read_text(encoding="utf-8"))
        report = json.loads((exp_dir / "report.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"No run found in {exp_dir}") from None
    return record, report


def update_index(out_dir, record: dict, report: dict) -> pd.DataFrame:
    """Adds (or replaces, by name) this run's row in experiments/index.csv."""
    path = Path(out_dir) / INDEX_NAME
    row = {
        "name": record["name"],
        "timestamp": record["timestamp"],
        "split": record["config"]["split"],
        "model": record["config"]["model"],
        "preprocess": record["config"]["preprocess"],
        "seed": record["config"]["seed"],
        "n_queries": record["n_queries_evaluated"],
        "n_products": record["n_products"],
        "config_hash": record["config_hash"],
        "data": record["data_fingerprint"],
        "commit": record["git"]["commit"],
        "dirty": record["git"]["dirty"],
        **{label: report["overall"].get(key) for label, key in ROWS},
    }
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, dtype={"name": str})
        new = pd.concat([old[old["name"] != record["name"]], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def read_index(out_dir) -> pd.DataFrame:
    path = Path(out_dir) / INDEX_NAME
    return pd.read_csv(path, dtype={"name": str}) if path.exists() else pd.DataFrame(columns=["name"])


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
