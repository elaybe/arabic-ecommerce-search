"""InternalLab: the screening workflow with the same verbs as `Lab` (PES R9, R12, R13, R15, R16).

Usage (Kaggle notebook, one task per cell):
    from src.lab.env import prepare_runtime
    prepare_runtime()                                   # first cell: one GPU, no old torchao
    from src.train import InternalLab

    lab = InternalLab.from_config("configs/train/screen_5pct.yaml", out_dir=OUT)
    lab.baseline("qwen06-base")                          # zero-shot score on the Dev exam
    lab.train("qwen06-lora-5pct-s42")                    # LoRA fine-tune, then the same exam
    lab.compare("qwen06-base", "qwen06-lora-5pct-s42")   # Metric | base | tuned | delta | CI95
    lab.results()                                        # every recorded run, one row each
    lab.export()                                         # zip of the records

Any TrainConfig field can be overridden per run: `lab.train("..-s1", seed=1, sample_frac=0.25)`.
The Dev exam is fixed for the lab (same queries and corpus), so every run is comparable (R13).
No benchmark data is used. The model is loaded fresh for every call and released afterwards, so
GPU memory does not pile up between runs. Run names are never reused (R15).
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.hf_train import prepare_internal_splits
from src.lab.encoders import LoadedModelEncoder
from src.lab import hub
from src.lab.env import gpu_memory_gib, reset_gpu_peak
from src.lab.internal_eval import (
    TABLE_ROWS, VIEWS, ExamResult, build_dev_exam, compare_results, evaluate_exam, pretty_table,
)
from src.lab.record import git_state, now
from src.lab.seal import SealError, freeze as freeze_config
from src.lab.display import Table, progress_bars, summary as print_summary
from src.train.curve import DevCurve
from src.train.finetune import (
    TrainConfig, finetune, load_base_model, load_trained_model, load_train_config, merge_lora_into_fresh,
    prepare_training_rows, sample_by_query,
)
from src.train.screening import export_runs

EXAM_FIELDS = ("exam_distractors", "exam_max_queries")
HEADLINE = ("nDCG@10", "Recall@10", "MRR@10")


def _release_gpu() -> None:
    """Frees cached GPU memory after the caller dropped its references to the model."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _report_gpu(tag: str) -> None:
    usage = gpu_memory_gib()
    if usage is not None:
        print(f"GPU memory {tag}: {usage[0]:.2f} GiB in use")


def _headline(means: dict, view: str = "realistic") -> str:
    return " | ".join(f"{label}={means[view][label]:.4f}" for label in HEADLINE)


class InternalLab:
    def __init__(self, base: TrainConfig, data_config="configs/data/internal_split_d001.yaml",
                 out_dir="/kaggle/working/internal_runs", repo_dir=".", token: str | None = None,
                 data_loader=None, model_loader=None, trainer=None, encoder_factory=None,
                 trained_loader=None, hub_api=None, merger=None):
        """The last seven arguments exist so tests can run without network or GPU."""
        base.validate()
        self.base = base
        self.data_config = data_config
        self.out_dir = Path(out_dir)
        self.repo_dir = repo_dir
        self.token = token
        self._load_data = data_loader or (lambda: prepare_internal_splits(data_config, token=token))
        self._load_model = model_loader or load_base_model
        self._train = trainer or finetune
        self._make_encoder = encoder_factory or LoadedModelEncoder
        self._load_trained = trained_loader or load_trained_model
        self._merge = merger or merge_lora_into_fresh
        self._hub_api = hub_api
        self._mini = None
        self._frame = None
        self._manifest = None
        self._exam = None
        self._scores: dict[str, tuple[dict, ExamResult]] = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_config(cls, train_config_path, **kwargs) -> "InternalLab":
        return cls(load_train_config(train_config_path), **kwargs)

    # -- data -----------------------------------------------------------

    @property
    def exam(self):
        """The Dev exam; the data is downloaded and split on first use only."""
        if self._exam is None:
            self._frame, self._manifest = self._load_data()
            self._exam = build_dev_exam(
                self._frame, self.base.exam_distractors, self.base.seed, self.base.exam_max_queries)
            n_dev = self._exam.n_dev_products
            print(f"exam: {self._exam.n_queries:,} queries | corpus {len(self._exam.corpus_texts):,} "
                  f"({n_dev:,} dev + {len(self._exam.corpus_texts) - n_dev:,} train distractors)")
        return self._exam

    # -- public API -----------------------------------------------------

    def baseline(self, name: str = "base") -> dict:
        """Scores the untouched model on the Dev exam and records it. Returns the record."""
        run_dir = self._free_run_dir(name)
        exam = self.exam
        _report_gpu("before loading the model")
        model = self._load_model(self.base)
        try:
            print(f"== {name}: zero-shot model on the Dev exam")
            result = evaluate_exam(self._make_encoder(model), exam)
        finally:
            model = None
            _release_gpu()
        record = self._record("baseline", name, self.base, result)
        self._save(run_dir, record, result)
        print(f"[{name}] realistic: {_headline(record['means'])}")
        return record

    def train(self, name: str, baseline: str = "base", **overrides) -> dict:
        """Fine-tunes a fresh model, scores it on the same exam and records it. Returns the record.

        Raises:
            FileNotFoundError: if the baseline run does not exist yet (run `baseline()` first).
            ValueError: if the baseline was scored on another exam or model, or if the overrides
                try to change the exam.
            FileExistsError: if `name` was already used (R15).
        """
        for field_name in EXAM_FIELDS:
            if field_name in overrides and overrides[field_name] != getattr(self.base, field_name):
                raise ValueError(f"{field_name} is fixed for this lab (the exam must stay the same, "
                                 "R13); create a new InternalLab to change it")
        cfg = self.base.replace(name=name, **overrides)
        run_dir = self._free_run_dir(name)
        exam = self.exam
        base_record, base_result = self._load(baseline)
        self._check_baseline(base_record, cfg, exam.fingerprint)
        print(f"baseline {baseline!r} (realistic): {_headline(base_record['means'])}")

        rows = prepare_training_rows(self._frame[self._frame["split"] == "train"], cfg.use_hard_negatives)
        sample = sample_by_query(rows, cfg.sample_frac, cfg.seed)
        progress_bars(False)
        print_summary(f"run {name!r}", {
            "model": cfg.model,
            "share of Train queries": f"{100 * cfg.sample_frac:.1f}%",
            "training rows": len(sample),
            "training queries": int(sample["qkey"].nunique()),
            "seed": cfg.seed,
            "batch / seq length": f"{cfg.batch_size} / {cfg.max_seq_length}",
            "LoRA r / alpha": f"{cfg.lora_r} / {cfg.lora_alpha}",
            "exam fingerprint": exam.fingerprint,
        })
        curve = DevCurve(self._mini_exam(), self._make_encoder, cfg.eval_every) if cfg.eval_every else None
        train_kwargs = {"work_dir": self.out_dir / "_trainer"}
        if curve is not None:
            train_kwargs["callbacks"] = [curve.as_callback()]
        _report_gpu("before loading the model (should be ~0)")
        model = self._load_model(cfg)
        reset_gpu_peak()
        try:
            model, summary = self._train(cfg, sample, model=model, **train_kwargs)
            usage = gpu_memory_gib()
            peak_gib = round(usage[1], 2) if usage is not None else None
            if peak_gib is not None:
                print(f"peak GPU memory during training: {peak_gib:.2f} GiB")
            print("\n== fine-tuned model on the Dev exam")
            result = evaluate_exam(self._make_encoder(model), exam)
            model_dir, model_save_error, model_merged = self._save_model(model, name, cfg)
        finally:
            model = None
            _release_gpu()

        record = self._record("train", name, cfg, result)
        record.update({
            "baseline": baseline,
            "train_config_hash": cfg.hash(),
            "n_train_rows_used": int(len(sample)),
            "n_train_queries_used": int(sample["qkey"].nunique()),
            "train": {"steps": summary.steps, "seconds": summary.seconds,
                      "final_loss": summary.final_loss, "pair_rows": summary.n_pair_rows,
                      "triplet_rows": summary.n_triplet_rows,
                      "peak_gpu_gib": peak_gib},
            "model_dir": model_dir,
            "model_save_error": model_save_error,
            "model_merged": model_merged,
            "dev_curve": curve.summary() if curve is not None else None,
        })
        self._save(run_dir, record, result)
        if cfg.push_to_hub:
            try:
                self.push_model(name)
            except Exception as exc:  # the Dev results are already recorded; a push problem must not undo them
                print(f"WARNING: the model was NOT pushed to the Hub ({type(exc).__name__}: {str(exc)[:300]}); "
                      f"the run is recorded. Retry with lab.push_model({name!r}).")
        table = Table({"metric": 12, baseline[:10]: 10, "this run": 10, "delta": 9, "relative": 9},
                      title=f"{name} on the Dev exam (realistic view)")
        base_means = base_record["means"]["realistic"]
        for metric in ("nDCG@10", "Recall@10", "MRR@10", "Recall@50"):
            if metric not in base_means or metric not in record["means"]["realistic"]:
                continue
            before, after = base_means[metric], record["means"]["realistic"][metric]
            table.row({"metric": metric, baseline[:10]: before, "this run": after,
                       "delta": f"{after - before:+.4f}",
                       "relative": f"{after / before - 1:+.1%}" if before else "-"})
        table.close()
        print_summary("run finished", {
            "steps": summary.steps,
            "minutes": round(summary.seconds / 60, 1),
            "final loss": summary.final_loss,
            "peak GPU (GiB)": peak_gib,
            "weights merged": model_merged,
            "saved to": model_dir or f"NOT SAVED ({model_save_error})",
        })
        progress_bars(True)
        return record

    def load_model(self, run: str):
        """Loads the model of a training run: the local copy, or the Hub copy if the local one is gone."""
        record, _ = self._load(run)
        max_seq_length = record["config"]["max_seq_length"]
        path = record.get("model_dir")
        if path and Path(path).exists():
            return self._load_trained(path, max_seq_length)
        hub_file = self.out_dir / run / "hub.json"
        if hub_file.exists():
            info = json.loads(hub_file.read_text(encoding="utf-8"))
            print(f"local copy not found; loading {info['repo_id']} from the Hub (revision {info['revision']})")
            return self._load_trained(info["repo_id"], max_seq_length, info["revision"])
        raise FileNotFoundError(f"no saved model for {run!r}"
                                + (f" (save failed: {record['model_save_error']})"
                                   if record.get("model_save_error") else ""))

    def push_model(self, run: str, repo_id: str | None = None, private: bool = True,
                   token: str | None = None) -> dict:
        """Uploads the saved model of a run to a Hugging Face model repo (PRIVATE by default).

        The repo is '<your-user>/<run name>' unless `repo_id` is given. The token is `token`, else the
        env var HF_WRITE_TOKEN, else HF_TOKEN; it needs WRITE permission. Writes a model card and a
        copy of the run record into the uploaded folder, and `<run>/hub.json` (repo, revision) next to
        the record, so the model can be reloaded from the Hub later. Refuses to upload into a repo that
        is already public when private=True.
        """
        record, _ = self._load(run)
        model_dir = record.get("model_dir")
        if not model_dir or not Path(model_dir).exists():
            raise FileNotFoundError(f"no saved model for {run!r}; nothing to push")
        api = self._hub_api
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token or os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN"))
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", run)
        repo = repo_id or f"{hub.hf_username(api)}/{name}"
        folder = Path(model_dir)
        (folder / "README.md").write_text(hub.build_model_card(record, repo.split("/")[-1]), encoding="utf-8")
        (folder / "run_record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        result = hub.push_model_folder(folder, repo, api, private=private,
                                       commit_message=f"Add {run} (config {record.get('train_config_hash')})")
        info = {"repo_id": repo, "revision": result["revision"], "private": private, "url": result["url"],
                "pushed_at": now()}
        (self.out_dir / run / "hub.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"pushed {run!r} to {result['url']} ({'private' if private else 'PUBLIC'}), "
              f"revision {result['revision']}")
        return info

    def verify_saved(self, run: str, tol: float = 0.003) -> dict:
        """Reloads the saved model and checks that it reproduces the recorded Dev nDCG@10.

        Run this once after the first training with saving, before relying on a saved model.
        """
        record, _ = self._load(run)
        exam = self.exam
        if record["exam_fingerprint"] != exam.fingerprint:
            raise ValueError(f"{run!r} was scored on another exam; cannot verify it here")
        model = self.load_model(run)
        try:
            result = evaluate_exam(self._make_encoder(model), exam)
        finally:
            model = None
            _release_gpu()
        reloaded = float(result.scores["realistic"]["ndcg@10"].mean())
        recorded = record["means"]["realistic"]["nDCG@10"]
        ok = abs(reloaded - recorded) <= tol
        print(f"[{run}] saved model: realistic nDCG@10={reloaded:.4f} vs recorded {recorded:.4f} "
              f"-> {'OK' if ok else 'MISMATCH'} (tolerance {tol})")
        return {"run": run, "recorded": recorded, "reloaded": reloaded, "ok": ok}

    def compare(self, base: str, other: str, view: str = "realistic",
                n_resamples: int = 2000) -> pd.DataFrame:
        """Metric | base | other | delta | Relative | CI95 (paired bootstrap on the exam queries).

        Refuses runs scored on different exams (R13). `view` is "realistic" or "easy".
        """
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        _, a = self._load(base)
        _, b = self._load(other)
        return pretty_table(compare_results(a, b, view, (base, other), n_resamples))

    def results(self) -> pd.DataFrame:
        """All recorded runs, one row each, with the headline numbers."""
        rows = []
        for path in sorted(self.out_dir.glob("*/record.json")):
            if path.parent.name.startswith("_"):
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            real, easy = rec["means"]["realistic"], rec["means"]["easy"]
            rows.append({
                "name": rec["name"], "kind": rec["kind"],
                "nDCG@10": round(real["nDCG@10"], 4), "Recall@10": round(real["Recall@10"], 4),
                "MRR@10": round(real["MRR@10"], 4), "Recall@50": round(real["Recall@50"], 4),
                "easy nDCG@10": round(easy["nDCG@10"], 4),
                "seen@10": round(rec["seen_share_at_10"], 3),
                "train rows": rec.get("n_train_rows_used"),
                "steps": rec.get("train", {}).get("steps"),
                "exam": rec["exam_fingerprint"],
                "time": rec["timestamp"],
            })
        columns = ["name", "kind", "nDCG@10", "Recall@10", "MRR@10", "Recall@50", "easy nDCG@10",
                   "seen@10", "train rows", "steps", "exam", "time"]
        return pd.DataFrame(rows, columns=columns)

    def freeze(self, run: str, name: str | None = None, note: str = "", registry_dir=None) -> dict:
        """Registers a finished training run as a final candidate (PES R17), before any sealed look.

        Records the recipe (config hash and git commit), not the weights: saving the trained model
        is a separate step. Raises SealError for a baseline run, a run made on uncommitted code, a
        reused name, or a config that is already frozen.
        """
        record, _ = self._load(run)
        if record["kind"] != "train":
            raise SealError(f"{run!r} is a {record['kind']} run; only training runs can be frozen")
        if record["git"]["dirty"]:
            raise SealError(f"{run!r} was run on uncommitted code; commit, re-run, then freeze")
        registry = Path(registry_dir) if registry_dir else Path(self.repo_dir) / "experiments_sealed"
        entry = freeze_config(registry, name or run, record["train_config_hash"], run,
                              record["git"]["commit"], note)
        print(f"frozen {entry['name']!r} (config {entry['config_hash']}, commit {entry['git_commit']}) "
              f"in {registry}")
        return entry

    def export(self, path=None) -> Path:
        """Zips every run's record and per-query scores (not the trainer scratch folder)."""
        path = Path(path) if path else self.out_dir.parent / "internal_runs.zip"
        return export_runs(self.out_dir, path)

    # -- internals ------------------------------------------------------

    def _mini_exam(self):
        """A fixed small subset of Dev for the in-training curve (display only)."""
        if self._mini is None:
            self.exam  # makes sure the data is loaded
            self._mini = build_dev_exam(self._frame, 3000, self.base.seed, 1000)
            print(f"dev curve exam: {self._mini.n_queries:,} queries | corpus {len(self._mini.corpus_texts):,}")
        return self._mini

    def _save_model(self, model, name: str, cfg: TrainConfig):
        """Writes the trained weights to <out_dir>/_models/<name>. A failure never loses the run.

        The LoRA update is merged into a fresh copy of the base model and that copy is saved, so the
        folder holds an ordinary full model (see `merge_lora_into_fresh`). Called after the Dev exam.
        Returns (folder or None, error or None, merged).
        """
        if not cfg.save_model:
            return None, None, False
        path = self.out_dir / "_models" / name
        merged = False
        try:
            path.mkdir(parents=True, exist_ok=False)
            to_save = model
            fresh = self._load_model(cfg)
            if self._merge(model, fresh):
                to_save, merged = fresh, True
            else:
                print("WARNING: no LoRA layers found to merge; saving the model as it is.")
            to_save.save_pretrained(str(path))
        except Exception as exc:  # the Dev results of a finished run must survive a save problem
            message = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"WARNING: the trained model could NOT be saved ({message}); the Dev results are kept.")
            return None, message, merged
        finally:
            fresh = to_save = None
        print(f"model saved to {path} (LoRA {'merged into the weights' if merged else 'NOT merged'})")
        return str(path), None, merged

    def _free_run_dir(self, name: str) -> Path:
        if not name or name.startswith("_") or "/" in name or "\\" in name:
            raise ValueError(f"invalid run name {name!r}: no slashes, and not starting with '_'")
        run_dir = self.out_dir / name
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} exists: use a new run name (R15)")
        return run_dir

    def _record(self, kind: str, name: str, cfg: TrainConfig, result: ExamResult) -> dict:
        exam = self.exam
        return {
            "kind": kind,
            "name": name,
            "timestamp": now(),
            "git": git_state(self.repo_dir),
            "config": cfg.to_dict(),
            "split_fingerprint": self._manifest["fingerprint"],
            "split_config_hash": self._manifest["config_hash"],
            "exam_fingerprint": exam.fingerprint,
            "n_exam_queries": exam.n_queries,
            "n_corpus": len(exam.corpus_texts),
            "means": {view: {label: float(result.scores[view][key].mean()) for label, key in TABLE_ROWS}
                      for view in VIEWS},
            "seen_share_at_10": float(result.seen_share_at_10.mean()),
        }

    def _save(self, run_dir: Path, record: dict, result: ExamResult) -> None:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "record.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        arrays = {f"{view}_{key}": result.scores[view][key] for view in VIEWS for _, key in TABLE_ROWS}
        np.savez_compressed(run_dir / "per_query.npz", seen_share=result.seen_share_at_10, **arrays)
        self._scores[record["name"]] = (record, result)

    def _load(self, name: str) -> tuple[dict, ExamResult]:
        if name in self._scores:
            return self._scores[name]
        run_dir = self.out_dir / name
        if not (run_dir / "record.json").exists():
            raise FileNotFoundError(
                f"no run named {name!r} in {self.out_dir}; run lab.baseline({name!r}) or lab.train({name!r}) first")
        record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
        with np.load(run_dir / "per_query.npz") as data:
            scores = {view: {key: data[f"{view}_{key}"] for _, key in TABLE_ROWS} for view in VIEWS}
            result = ExamResult(scores=scores, seen_share_at_10=data["seen_share"],
                                exam_fingerprint=record["exam_fingerprint"])
        self._scores[name] = (record, result)
        return record, result

    @staticmethod
    def _check_baseline(base_record: dict, cfg: TrainConfig, exam_fingerprint: str) -> None:
        if base_record["exam_fingerprint"] != exam_fingerprint:
            raise ValueError("the baseline was scored on a different exam; run lab.baseline() again "
                             "under a new name in this lab (R13)")
        old = base_record["config"]
        if old["model"] != cfg.model or old["max_seq_length"] != cfg.max_seq_length:
            raise ValueError(f"the baseline used {old['model']} (max_seq_length {old['max_seq_length']}) "
                             f"but this run uses {cfg.model} ({cfg.max_seq_length}); a gain over a "
                             "different base model would be misleading")
