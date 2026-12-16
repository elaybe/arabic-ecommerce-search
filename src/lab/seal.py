"""Freeze and seal: makes "one look per frozen config" checkable (PES R17).

Two sealed yardsticks, two jobs:
    "test"       internal Test: confirms the model chosen among our own models, once
    "benchmark"  external yardstick: compares against models outside this lab, once

Workflow:
    1. `freeze(...)` registers a config under a name. The same config cannot be frozen under a second
       name (that would buy a second look).
    2. `open_seal(...)` must be called before every sealed evaluation. It refuses names that are not
       frozen and (split, config) pairs that were already looked at, and it writes the ledger line
       BEFORE the evaluation starts, so a crashed run still counts as a look.

Files live in a registry folder (default `experiments_sealed/` in the repo):
    frozen/<name>.json   what was frozen
    ledger.jsonl         append-only log of sealed looks

Limit: the guard knows only what is in the registry folder. After a sealed look on a fresh machine,
commit the ledger, otherwise the next session cannot see it. It prevents accidents and leaves an audit
trail; it cannot stop someone who deletes the folder.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.lab.record import now

SPLITS = ("test", "benchmark")
LEDGER = "ledger.jsonl"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class SealError(RuntimeError):
    """Raised when a freeze or a sealed look would break the one-look rule."""


def _frozen_dir(registry_dir) -> Path:
    return Path(registry_dir) / "frozen"


def read_frozen(registry_dir) -> list[dict]:
    folder = _frozen_dir(registry_dir)
    if not folder.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def read_ledger(registry_dir) -> list[dict]:
    path = Path(registry_dir) / LEDGER
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def freeze(registry_dir, name: str, config_hash: str, source_run: str, git_commit: str,
           note: str = "") -> dict:
    """Registers a config as final. Returns the frozen entry.

    Raises:
        SealError: for an invalid or reused name, or a config that is already frozen under
            another name.
    """
    if not _NAME.match(name or ""):
        raise SealError(f"invalid name {name!r}: letters, digits, '.', '_' and '-' only")
    for entry in read_frozen(registry_dir):
        if entry["name"] == name:
            raise SealError(f"{name!r} is already frozen; frozen names are never reused (R15)")
        if entry["config_hash"] == config_hash:
            raise SealError(f"this config is already frozen as {entry['name']!r}; a second name "
                            "would give a second sealed look")
    entry = {"name": name, "config_hash": config_hash, "source_run": source_run,
             "git_commit": git_commit, "note": note, "timestamp": now()}
    folder = _frozen_dir(registry_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def open_seal(registry_dir, name: str, split: str) -> dict:
    """Permission for ONE sealed evaluation of a frozen config; logs the look before it starts.

    Raises:
        SealError: if `split` is unknown, `name` is not frozen, or this config was already looked
            at on this split (under any name).
    """
    if split not in SPLITS:
        raise SealError(f"split must be one of {SPLITS}, got {split!r}")
    frozen = {entry["name"]: entry for entry in read_frozen(registry_dir)}
    if name not in frozen:
        raise SealError(f"{name!r} is not frozen; freeze it first (nothing is evaluated on {split} "
                        "before the config is final)")
    config_hash = frozen[name]["config_hash"]
    for line in read_ledger(registry_dir):
        if line["split"] == split and line["config_hash"] == config_hash:
            raise SealError(f"{split} was already used for this config (as {line['name']!r} on "
                            f"{line['timestamp']}); a sealed split is looked at once per config")
    entry = {"split": split, "name": name, "config_hash": config_hash, "timestamp": now()}
    Path(registry_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(registry_dir) / LEDGER, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
