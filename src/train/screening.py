"""One-call screening run: baseline exam -> LoRA fine-tune -> exam again -> record (PES R9, R12, R15).

The notebook only calls `run_screening`. Everything is read from two config files:
    configs/data/internal_split_d001.yaml   (what the data is)
    configs/train/<name>.yaml          (what the run changes)

Nothing from the benchmark is used. Results are written to `<out_dir>/<name>/` and an existing
run folder is never overwritten.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from src.data.hf_train import prepare_internal_splits
from src.lab.encoders import LoadedModelEncoder
from src.lab.internal_eval import VIEWS, TABLE_ROWS, build_dev_exam, compare_results, evaluate_exam
from src.lab.record import git_state, now
from src.train.finetune import (
    finetune, load_base_model, load_train_config, prepare_training_rows, sample_by_query,
)


def run_screening(
    train_config_path,
    data_config_path="configs/data/internal_split_d001.yaml",
    out_dir="/kaggle/working/internal_runs",
    repo_dir=".",
    token: str | None = None,
) -> dict:
    """Runs the whole screening experiment and returns {"tables": {view: DataFrame}, "record": dict}.

    Raises:
        FileExistsError: if the run folder already exists (R15: results are never overwritten).
    """
    cfg = load_train_config(train_config_path)
    run_dir = Path(out_dir) / cfg.name
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists: use a new name in the train config (R15)")

    frame, manifest = prepare_internal_splits(data_config_path, token=token)
    exam = build_dev_exam(frame, cfg.exam_distractors, cfg.seed, cfg.exam_max_queries)
    print(f"exam: {exam.n_queries:,} queries | corpus {len(exam.corpus_texts):,} "
          f"({exam.n_dev_products:,} dev + {len(exam.corpus_texts) - exam.n_dev_products:,} train distractors)")

    model = load_base_model(cfg)
    encoder = LoadedModelEncoder(model)
    print("\n== baseline (zero-shot) on the Dev exam")
    base = evaluate_exam(encoder, exam)

    train_rows = prepare_training_rows(frame[frame["split"] == "train"], cfg.use_hard_negatives)
    sample = sample_by_query(train_rows, cfg.sample_frac, cfg.seed)
    print(f"\n== training on {len(sample):,} rows from {sample['qkey'].nunique():,} queries "
          f"({100 * cfg.sample_frac:.1f}% of Train queries)")
    model, summary = finetune(cfg, sample, model=model, work_dir=Path(out_dir) / "_trainer")

    print("\n== fine-tuned on the Dev exam")
    tuned = evaluate_exam(encoder, exam)

    tables = {view: compare_results(base, tuned, view, ("Base", "Fine-tuned")) for view in VIEWS}
    seen = {"base": float(base.seen_share_at_10.mean()), "fine_tuned": float(tuned.seen_share_at_10.mean())}
    record = {
        "name": cfg.name,
        "timestamp": now(),
        "git": git_state(repo_dir),
        "train_config": cfg.to_dict(),
        "train_config_hash": cfg.hash(),
        "split_fingerprint": manifest["fingerprint"],
        "split_config_hash": manifest["config_hash"],
        "exam_fingerprint": exam.fingerprint,
        "n_exam_queries": exam.n_queries,
        "n_train_rows_used": int(len(sample)),
        "n_train_queries_used": int(sample["qkey"].nunique()),
        "train": {"steps": summary.steps, "seconds": summary.seconds, "final_loss": summary.final_loss,
                  "pair_rows": summary.n_pair_rows, "triplet_rows": summary.n_triplet_rows},
        "seen_share_at_10": seen,
        "tables": {view: tables[view].to_dict("records") for view in VIEWS},
    }
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        run_dir / "per_query.npz",
        **{f"{who}_{view}_{key}": res.scores[view][key]
           for who, res in (("base", base), ("tuned", tuned))
           for view in VIEWS for _, key in TABLE_ROWS},
        base_seen=base.seen_share_at_10, tuned_seen=tuned.seen_share_at_10,
    )
    return {"tables": tables, "record": record, "base": base, "tuned": tuned, "exam": exam}


def export_runs(out_dir="/kaggle/working/internal_runs", zip_path="/kaggle/working/internal_runs.zip") -> Path:
    """Zips the record and per-query scores of every run (not folders starting with "_":
    trainer scratch and saved models).

    Download the zip, then commit the run folders under `experiments_internal/` in the repo.
    """
    root = Path(out_dir)
    zip_path = Path(zip_path)
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.relative_to(root).parts[0].startswith("_"))
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root.parent))
    size_kb = zip_path.stat().st_size / 1024
    print(f"wrote {zip_path} ({size_kb:.0f} KB, {len(files)} files)")
    return zip_path
