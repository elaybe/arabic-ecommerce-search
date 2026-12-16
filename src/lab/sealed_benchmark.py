"""Sealed benchmark looks: the external yardstick, once per frozen config (PES R17, D002, E007).

The benchmark is used to compare models from outside this lab. It is never used to choose a model.
Every frozen config gets ONE look; the seal (`src/lab/seal.py`) enforces that.

Protocol (fixed before any look, identical for every model; see E007 in docs/experiment-log.md):
    queries        all judged benchmark queries (the 50/50 dev/test split is not used)
    preprocess     level0
    max_seq_length 128
    padding_side   left
    k / cutoffs    50 / (10, 20, 50)
    scorer         the benchmark's own evaluate.py with --per-query (R10)

Typical flow (Kaggle, see notebooks/kaggle_benchmark.ipynb):
    1. rehearsal   `benchmark_look(..., sealed=False, n_queries=300)` on the zero-shot base model:
                   checks the wiring (data, encoder, scorer, per-query file) without touching a
                   frozen model.
    2. freeze      `InternalLab.freeze(run)` for our model, `freeze_external(...)` for Presto's.
    3. look        `benchmark_look(...)` once per frozen name. The seal opens after encoding and
                   searching and right before scoring, so a crash while encoding does not burn the look.
    4. compare     `paired_compare(lab.out_dir, run_a, run_b)`: paired bootstrap on queries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.lab.lab import ComparabilityError, Lab
from src.lab.record import git_state
from src.lab.seal import SealError, freeze, open_seal, read_frozen
from src.models.metrics import paired_bootstrap_diff

REGISTRY_DIR = "experiments_sealed"
MAX_REHEARSAL_QUERIES = 500
COMPARE_METRICS = ("nDCG@10", "Recall@10", "MRR@10", "Recall@50")

# The config only supplies the benchmark repo and the leakage-diagnostic dataset; every field that
# changes what is computed comes from PROTOCOL below.
BENCH_CONFIG = "configs/presto_ref_finetuned.yaml"

# Every field of the benchmark protocol that changes what is computed. All of dev, none of train/test:
# the split function then assigns every query to "dev", so the whole benchmark is scored.
PROTOCOL = {
    "preprocess": "level0",
    "split": "dev",
    "ratios": {"train": 0.0, "dev": 1.0, "test": 0.0},
    "max_seq_length": 128,
    "padding_side": "left",
    "k": 50,
    "cutoffs": (10, 20, 50),
}


def protocol_hash() -> str:
    """Short hash of the protocol, stored with every external freeze."""
    blob = json.dumps({**PROTOCOL, "cutoffs": list(PROTOCOL["cutoffs"])}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:10]


def freeze_external(name: str, model: str, git_commit: str, note: str = "",
                    revision: str | None = None, registry_dir=REGISTRY_DIR) -> dict:
    """Freezes a model that was not trained here (for example Presto's published fine-tune).

    The config hash covers the model id, its revision (when known) and the benchmark protocol, so
    a changed protocol counts as a new config.
    """
    blob = json.dumps({"model": model, "revision": revision, "protocol": protocol_hash()},
                      sort_keys=True)
    config_hash = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:10]
    text = note + (f" | revision {revision}" if revision else " | revision not pinned")
    return freeze(registry_dir, name, config_hash, source_run=model, git_commit=git_commit,
                  note=text.strip(" |"))


def benchmark_look(lab: Lab, frozen_name: str, run_name: str, model: str, encoder=None,
                   sealed: bool = True, n_queries: int | None = None,
                   registry_dir=REGISTRY_DIR, git_override: dict | None = None) -> dict:
    """Scores one model on the benchmark with the fixed protocol and records the run.

    Args:
        lab: a `Lab` on the benchmark (its `out_dir` receives the run folder).
        frozen_name: the frozen name whose look this is (ignored for a rehearsal).
        run_name: name of the run folder, for example "bench-qwen06-lora-25pct-s42-r2".
        model: what the Lab loads by name (a Hugging Face id or local path); with `encoder` given it
            is only a label for the run and the embedding cache.
        encoder: an already-built encoder (for our fine-tuned model, loaded with its adapter).
        sealed: True for a real look (needs a frozen name, opens the seal, scores all queries);
            False for a rehearsal (no seal, at most 500 queries, run name must start with "rehearsal-").
        n_queries: only for a rehearsal.
        git_override: git state recorded with the run. Defaults to the state read here, before the
            seal appends to its ledger inside the repository; pass the state captured even earlier
            (before `freeze_external`) when the caller froze the config itself.

    Returns:
        {"report": official report, "ledger": the sealed-look entry or None, "run": run_name}.

    Raises:
        SealError: not frozen, or this config was already looked at on the benchmark.
        ValueError: a sealed look with n_queries, or a rehearsal that is too large or badly named.
    """
    if sealed:
        if n_queries is not None:
            raise ValueError("a sealed look scores the whole benchmark: do not pass n_queries")
        if frozen_name not in {e["name"] for e in read_frozen(registry_dir)}:
            raise SealError(f"{frozen_name!r} is not frozen; freeze it first (nothing is scored before)")
    else:
        if n_queries is None or n_queries > MAX_REHEARSAL_QUERIES:
            raise ValueError(f"a rehearsal needs n_queries <= {MAX_REHEARSAL_QUERIES}")
        if not run_name.startswith("rehearsal-"):
            raise ValueError("a rehearsal run name must start with 'rehearsal-'")

    # Read before anything is written into the repository: freezing and opening the seal both add
    # files under `registry_dir`, which would otherwise show up as an uncommitted change.
    git_override = git_override or git_state(lab.repo_dir)

    if encoder is not None:
        lab.use_encoder(model, encoder, PROTOCOL["max_seq_length"], PROTOCOL["padding_side"])
    ledger: dict = {}

    def open_the_seal():
        if sealed:
            ledger.update(open_seal(registry_dir, frozen_name, "benchmark"))

    report = lab.run(run_name, per_query=True, before_score=open_the_seal, model=model,
                     n_queries=n_queries, git_override=git_override, **PROTOCOL)
    look = {"run": run_name, "frozen_name": frozen_name if sealed else None, "model": model,
            "sealed": sealed, "protocol_hash": protocol_hash(), "ledger": ledger or None}
    (lab.out_dir / run_name / "benchmark_look.json").write_text(
        json.dumps(look, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"report": report, "ledger": ledger or None, "run": run_name}


def run_name_for(repo_id: str) -> str:
    """'elaybe/qwen06-lora-50pct-s42' -> 'qwen06-lora-50pct-s42' (the part after the owner)."""
    name = str(repo_id).strip().split("/")[-1].split("@")[0]
    if not name:
        raise ValueError(f"cannot derive a run name from {repo_id!r}")
    return name


def resolve_revision(repo_id: str, token: str | None = None) -> str:
    """The current commit sha of a Hub model repo, so a look is pinned to exact weights."""
    from huggingface_hub import HfApi

    sha = HfApi(token=token).model_info(repo_id).sha
    if not sha:
        raise ValueError(f"{repo_id!r} has no revision sha on the Hub")
    return str(sha)


def run_benchmark(repo_id: str, *, lab: Lab | None = None, revision: str | None = None,
                  name: str | None = None, note: str = "", rehearsal_queries: int | None = None,
                  config: str = BENCH_CONFIG, out_dir=None, repo_dir=".",
                  registry_dir=REGISTRY_DIR, export: bool = True, token: str | None = None,
                  loader=None, revision_resolver=None, lab_factory=None,
                  encoder_factory=None) -> dict:
    """One call: pin the weights, freeze the config, take the one sealed look, record and export.

    This is `freeze_external` + `benchmark_look` with the bookkeeping filled in. It changes nothing
    about how the numbers are produced: PROTOCOL and the seal are exactly as before.

    Args:
        repo_id: the Hub model repo, for example "elaybe/qwen06-lora-50pct-s42".
        lab: an existing `Lab` on the benchmark; built from `config` when not given.
        revision: the commit sha to pin; looked up on the Hub when not given.
        name: run name; derived from `repo_id` when not given.
        note: free text stored with the frozen entry.
        rehearsal_queries: wiring check on this many queries instead of a sealed look (no freeze,
            no ledger entry, the run name is prefixed with "rehearsal-"). Never a reported result.
        export: also zip the run folder when the look is done.

    Returns:
        {"run", "revision", "frozen", "report", "ledger", "export", "sealed"}.

    Raises:
        SealError: this config was already looked at on the benchmark.
        RuntimeError: the git tree is dirty, so the look could not be attributed to a commit.
    """
    if encoder_factory is None:
        from src.lab.encoders import LoadedModelEncoder

        encoder_factory = LoadedModelEncoder
    loader = loader or _default_loader
    sealed = rehearsal_queries is None
    revision = revision or (revision_resolver or resolve_revision)(repo_id, token)
    name = name or run_name_for(repo_id)
    label = f"{repo_id}@{revision[:8]}"

    frozen = None
    state = git_state(repo_dir)
    if sealed:
        if state["dirty"]:
            raise RuntimeError(
                f"the git tree is dirty at {state['commit']}: commit or discard changes first, "
                "so this look can be attributed to an exact commit")
        frozen = freeze_external(f"{name}-hub", repo_id, state["commit"], revision=revision,
                                 note=note or f"run {name}; weights pinned by the Hub revision",
                                 registry_dir=registry_dir)
    if lab is None:
        lab = (lab_factory or Lab.from_config)(config, out_dir=out_dir)

    model = loader(repo_id, PROTOCOL["max_seq_length"], revision=revision)
    look = benchmark_look(lab, f"{name}-hub" if sealed else "-",
                          f"bench-{name}" if sealed else f"rehearsal-{name}", label,
                          encoder=encoder_factory(model), sealed=sealed,
                          n_queries=rehearsal_queries, registry_dir=registry_dir,
                          git_override=state)
    out = {"run": look["run"], "revision": revision, "frozen": frozen, "sealed": sealed,
           "report": look["report"], "ledger": look["ledger"], "export": None}
    if export:
        out["export"] = lab.export()
    return out


def _default_loader(repo_id, max_seq_length, revision=None):
    from src.train.finetune import load_trained_model

    return load_trained_model(repo_id, max_seq_length, revision=revision)


def load_per_query(out_dir, run: str) -> dict[str, dict[str, float]]:
    path = Path(out_dir) / run / "per_query.json"
    if not path.exists():
        raise FileNotFoundError(f"no per-query scores for {run!r}: run it with per_query=True")
    return json.loads(path.read_text(encoding="utf-8"))


def paired_compare(out_dir, run_a: str, run_b: str, metrics=COMPARE_METRICS,
                   n_resamples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Metric | A | B | delta | relative | CI95 low | CI95 high (paired bootstrap on queries).

    The delta is B - A on the same queries; the interval is for that mean difference.

    Raises:
        ComparabilityError: if the two runs scored different query sets.
    """
    a, b = load_per_query(out_dir, run_a), load_per_query(out_dir, run_b)
    if set(a) != set(b):
        raise ComparabilityError(
            f"{run_a!r} scored {len(a)} queries and {run_b!r} {len(b)}; "
            f"{len(set(a) ^ set(b))} differ. Paired comparison needs the same queries.")
    ids = sorted(a)
    rows = []
    for metric in metrics:
        x = np.array([a[q][metric] for q in ids])
        y = np.array([b[q][metric] for q in ids])
        diff, low, high = paired_bootstrap_diff(x, y, n_resamples=n_resamples, seed=seed)
        rows.append({"Metric": metric, run_a: round(float(x.mean()), 4), run_b: round(float(y.mean()), 4),
                     "Delta": f"{diff:+.4f}",
                     "Relative": f"{diff / x.mean() * 100:+.1f}%" if x.mean() else "n/a",
                     "CI95": f"{low:+.4f} to {high:+.4f}"})
    return pd.DataFrame(rows)
