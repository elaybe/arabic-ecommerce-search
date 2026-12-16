"""The Lab: one call runs a complete, recorded, comparable experiment.

Usage (Kaggle notebook or local):
    from src.lab import Lab

    lab = Lab.from_config("configs/baseline_qwen3_level0.yaml")
    lab.run("base")                          # config as in the file
    lab.run("level1", preprocess="level1")   # one change, everything else identical
    lab.compare("base", "level1")            # Metric | base | level1 | Δ | Relative
    lab.results()                            # every recorded run

PES rules enforced here:
    R5  the test split needs final=True and a given name can be run on it only once
    R9  every run writes config.yaml, record.json, report.json and one index.csv row
    R10 numbers come from the benchmark's official evaluate.py
    R13 compare() refuses runs on different data and names the fields that differ
    R15 embeddings are cached on disk by content, so repeating a run costs no encoding
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.data.leakage import query_overlap
from src.data.splits import cross_split_overlap, split_queries, split_sizes
from src.lab.bench import download_benchmark, load_benchmark, load_training_queries
from src.lab import hub
from src.lab.config import ExperimentConfig, config_from_dict, load_config, save_config
from src.lab.official_eval import (
    ROWS, call_evaluate, compact_per_query, report_table, write_run_file)
from src.lab.record import (
    fingerprint, git_state, now, read_index, read_record, update_index, write_record)
from src.lab.search import search
from src.preprocessing import get_preprocessor


class ComparabilityError(ValueError):
    """Raised when two runs were not evaluated on the same data and cannot be compared."""


class RunNameConflictError(ValueError):
    """Raised when a run name is reused for a different experiment (PES rule R15)."""


class TestSplitLockError(RuntimeError):
    """Raised when the test split is used without final=True or a second time."""

    __test__ = False  # not a pytest class


# Config fields that must match for two runs to be comparable (same queries, same split).
_COMPARABLE_FIELDS = ("split", "seed", "ratios", "n_queries", "bench_repo", "k", "cutoffs")


def default_out_dir() -> Path:
    kaggle = Path("/kaggle/working")
    return kaggle / "experiments" if kaggle.exists() else PROJECT_ROOT / "experiments"


class Lab:
    def __init__(self, base: ExperimentConfig, out_dir=None, cache_dir=None, bench_dir=None,
                 encoder_factory: Callable | None = None, repo_dir=PROJECT_ROOT,
                 train_queries_loader: Callable | None = None):
        self.base = base
        self.out_dir = Path(out_dir) if out_dir else default_out_dir()
        self.cache_dir = Path(cache_dir) if cache_dir else self.out_dir.parent / ".cache_lab"
        self.repo_dir = Path(repo_dir)
        self._factory = encoder_factory
        self._train_loader = train_queries_loader or load_training_queries
        self._train_queries: dict = {}
        self._encoders: dict = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.bench_dir = Path(bench_dir) if bench_dir else download_benchmark(base.bench_repo)
        self.evaluate_py = self.bench_dir / "evaluate.py"
        self.corpus, self.queries = load_benchmark(self.bench_dir)
        print(f"Lab ready | products={len(self.corpus)} | queries={len(self.queries)} | "
              f"out={self.out_dir}")

    @classmethod
    def from_config(cls, path, **kwargs) -> "Lab":
        return cls(load_config(path), **kwargs)

    # -- data -----------------------------------------------------------

    def split_labels(self, cfg: ExperimentConfig) -> list[str]:
        """Split label for every benchmark query (by raw query text, PES rule R4)."""
        return split_queries(self.queries["query"].astype(str).tolist(), cfg.seed, cfg.ratios)

    def eval_queries(self, cfg: ExperimentConfig) -> pd.DataFrame:
        """The queries of cfg.split, subsampled to n_queries with cfg.seed (deterministic)."""
        labels = np.asarray(self.split_labels(cfg))
        subset = self.queries[labels == cfg.split]
        if cfg.n_queries is not None and cfg.n_queries < len(subset):
            subset = subset.sample(cfg.n_queries, random_state=cfg.seed)
        return subset.sort_values("query_id").reset_index(drop=True)

    # -- encoding -------------------------------------------------------

    def _encoder(self, cfg: ExperimentConfig):
        key = (cfg.model, cfg.max_seq_length, cfg.padding_side)
        if key not in self._encoders:
            if self._factory is None:
                from src.lab.encoders import default_encoder_factory
                self._factory = default_encoder_factory
            self._encoders[key] = self._factory(cfg)
        return self._encoders[key]

    def _encode(self, cfg: ExperimentConfig, texts: list[str], is_query: bool) -> np.ndarray:
        kind = "q" if is_query else "d"
        key = fingerprint([cfg.model, kind, str(cfg.max_seq_length), cfg.padding_side], texts)
        path = self.cache_dir / f"{kind}_{key}.npy"
        if path.exists():
            print(f"cache hit: {path.name}")
            return np.load(path)
        emb = np.asarray(self._encoder(cfg).encode(texts, is_query), dtype=np.float32)
        if len(emb) != len(texts):
            raise ValueError("encoder must return one vector per text")
        np.save(path, emb)
        return emb

    def _train_leakage(self, cfg: ExperimentConfig, queries: pd.DataFrame, pre) -> dict | None:
        """Overlap of the evaluated queries with the training dataset (None if not configured)."""
        if not cfg.train_data:
            return None
        if cfg.train_data not in self._train_queries:
            try:
                self._train_queries[cfg.train_data] = self._train_loader(cfg.train_data)
            except Exception as exc:  # a helper check must never discard a finished run
                message = f"{type(exc).__name__}: {str(exc)[:300]}"
                print(f"warning: leakage check skipped, could not load {cfg.train_data!r} "
                      f"({message.splitlines()[0]}). Leakage is UNKNOWN for this run.")
                return {"error": message}
        report = query_overlap(self._train_queries[cfg.train_data],
                               queries["query"].astype(str).tolist(), pre)
        if report["preprocessed"]:
            print(f"warning: {report['preprocessed']} of {report['n_eval']} evaluated queries "
                  "also occur in the training data (see record.json: train_leakage).")
        return report

    # -- guards ---------------------------------------------------------

    def _check_test_lock(self, cfg: ExperimentConfig, final: bool) -> None:
        if cfg.split != "test":
            return
        if not final:
            raise TestSplitLockError(
                "The test split is only for the final result: pass final=True (PES rule R5).")
        index = read_index(self.out_dir)
        if "split" in index.columns and ((index["name"] == cfg.name) & (index["split"] == "test")).any():
            raise TestSplitLockError(
                f"{cfg.name!r} was already evaluated on the test split; test is touched once "
                "per experiment (PES rule R5). Use a new name only for a genuinely new experiment.")

    # -- public API -----------------------------------------------------

    def _check_name_free(self, cfg: ExperimentConfig, overwrite: bool) -> None:
        """A name may be re-run only with the same experiment; a different one needs a new name."""
        path = self.out_dir / cfg.name / "record.json"
        if overwrite or not path.exists():
            return
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["config_hash"] != cfg.hash():
            changed = config_from_dict(old["config"]).differs_from(cfg)
            raise RunNameConflictError(
                f"{cfg.name!r} already holds a different experiment ({changed}). "
                "Use a new name (for example '<model>_<preprocess>'), or pass overwrite=True "
                "to replace it on purpose (PES rule R15).")

    def use_encoder(self, model: str, encoder, max_seq_length: int, padding_side: str = "left") -> None:
        """Registers an already-built encoder for `model` (a label, not necessarily a loadable id).

        A later `run(..., model=<that label>, max_seq_length=..., padding_side=...)` uses it instead of
        loading the model by name. Used for fine-tuned models that are loaded from a local folder or
        the Hub with their LoRA adapter.
        """
        self._encoders[(model, max_seq_length, padding_side)] = encoder

    def run(self, name: str, final: bool = False, overwrite: bool = False,
            per_query: bool = False, before_score=None, git_override: dict | None = None,
            retriever=None, **overrides) -> dict:
        """Runs one full experiment (encode, search, official evaluation) and records it.

        Any ExperimentConfig field can be overridden, e.g. `preprocess="level1"` or
        `model="/kaggle/working/my-finetuned-model"`. Returns the official report.
        Re-running a name is allowed only for the same experiment; reusing it for a different
        one raises RunNameConflictError unless overwrite=True.

        Args:
            per_query: also keep the per-query scores of the official script, in
                `<run>/per_query.json` ({query_id: {metric: value}}). They are removed from the
                returned report and from report.json, which stay small.
            git_override: git state to record instead of reading it now. Pass the state captured
                before this run wrote anything into the repository (the seal appends to its ledger
                there), so `dirty` keeps meaning "uncommitted code", not "we just wrote a record".
            before_score: optional callable, called after encoding and searching and right before
                the ranked results are sent to the scorer. It may raise to stop the run; nothing has
                been scored yet at that point. The sealed benchmark uses it to open the seal.
            retriever: optional `retriever(query_texts, k) -> list[list[item_id]]`, used INSTEAD of
                encoding and dense search (a lexical engine, for example `MeiliSearcher`). It is
                given the preprocessed query texts and returns ranked item ids, best first, at most
                k per query; everything after that (the run file, the official scorer, the record)
                is identical to a dense run, so the two are comparable. `cfg.model` is then only a
                label for the record.
        """
        cfg = self.base.replace(name=name, **overrides)
        self._check_test_lock(cfg, final)
        self._check_name_free(cfg, overwrite)
        t0 = time.time()

        pre = get_preprocessor(cfg.preprocess)
        queries = self.eval_queries(cfg)
        doc_texts = [pre(t) for t in self.corpus["name"].astype(str)]
        query_texts = [pre(t) for t in queries["query"].astype(str)]
        item_ids = self.corpus["item_id"].to_numpy()
        if retriever is None:
            d_emb = self._encode(cfg, doc_texts, is_query=False)
            q_emb = self._encode(cfg, query_texts, is_query=True)
            ranked = [item_ids[r] for r in search(q_emb, d_emb, cfg.k)]
        else:
            ranked = retriever(query_texts, cfg.k)
            if len(ranked) != len(query_texts):
                raise ValueError(
                    f"retriever returned {len(ranked)} result lists for {len(query_texts)} queries")
            known = set(map(str, item_ids))
            unknown = {str(i) for row in ranked for i in row} - known
            if unknown:
                raise ValueError(
                    f"retriever returned {len(unknown)} item ids that are not in the corpus, "
                    f"for example {sorted(unknown)[:3]}")
        exp_dir = self.out_dir / name
        if before_score is not None:
            before_score()
        write_run_file(exp_dir / "run.jsonl", queries["query_id"], ranked)
        report = call_evaluate(self.evaluate_py, exp_dir / "run.jsonl", self.bench_dir / "data",
                               exp_dir / "report.json", cfg.cutoffs, per_query=per_query)
        if per_query:
            if "per_query" not in report:
                raise RuntimeError("evaluate.py returned no 'per_query' part although it was asked for")
            wanted = [f"{m}@{k}" for m in ("nDCG", "Recall", "MRR", "Success") for k in cfg.cutoffs]
            compact = compact_per_query(report.pop("per_query"), wanted)
            (exp_dir / "per_query.json").write_text(
                json.dumps(compact, ensure_ascii=False), encoding="utf-8")

        all_texts = self.queries["query"].astype(str).tolist()
        labels = self.split_labels(cfg)
        record = {
            "name": name,
            "timestamp": now(),
            "config": cfg.to_dict(),
            "config_hash": cfg.hash(),
            "data_fingerprint": fingerprint(
                self.corpus["item_id"] + "|" + self.corpus["name"].astype(str),
                queries["query_id"] + "|" + queries["query"].astype(str),
                [json.dumps(cfg.ratios, sort_keys=True), str(cfg.seed), cfg.split]),
            "n_products": len(self.corpus),
            "n_queries_evaluated": int(report["metadata"]["queries_evaluated"]),
            "split_sizes": split_sizes(labels),
            "split_overlap_after_preprocessing": cross_split_overlap(all_texts, labels, pre),
            "train_leakage": self._train_leakage(cfg, queries, pre),
            # `git_override` is the state captured before the run wrote anything into the repo
            # (the seal writes its ledger there), so "dirty" keeps meaning "uncommitted code".
            "git": git_override or git_state(self.repo_dir),
            "seconds": round(time.time() - t0, 1),
        }
        save_config(cfg, exp_dir / "config.yaml")
        write_record(exp_dir, record, report)
        update_index(self.out_dir, record, report)
        if record["git"]["dirty"]:
            print("warning: git working tree has uncommitted changes; the record notes it.")
        print(f"[{name}] nDCG@10={report['overall']['nDCG@10']:.4f} | "
              f"Recall@10={report['overall']['Recall@10']:.4f} | {record['seconds']}s")
        return report

    def sanity(self, n_queries: int = 500, seed: int = 0) -> pd.DataFrame:
        """Checks the scoring wiring with two runs whose answer is known in advance.

        oracle: ranks each query's judged positives, best grade first -> nDCG@10 must be 1.0.
        random: ranks random products -> metrics must be near 0.
        If either is off, the run-file format, id handling or evaluate.py call is wrong, and no
        model result can be trusted. Only queries with at least one positive are used (the others
        have no correct answer). Nothing is added to the experiment index.
        """
        cfg = self.base
        queries = self.eval_queries(cfg.replace(n_queries=None))
        positives: dict[str, list[str]] = {}
        with open(self.bench_dir / "data" / "candidates.jsonl", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                good = sorted((c for c in row["candidates"] if c["relevance"] > 0),
                              key=lambda c: -c["relevance"])
                if good:
                    positives[str(row["query_id"])] = [str(c["item_id"]) for c in good]
        queries = queries[queries["query_id"].isin(positives)]
        if len(queries) > n_queries:
            queries = queries.sample(n_queries, random_state=seed)
        qids = queries["query_id"].tolist()

        rng = np.random.default_rng(seed)
        item_ids = self.corpus["item_id"].to_numpy()
        runs = {
            "oracle": [positives[q][:cfg.k] for q in qids],
            "random": [list(rng.choice(item_ids, cfg.k, replace=False)) for _ in qids],
        }
        rows = []
        for kind, ranked in runs.items():
            folder = self.out_dir / "_sanity" / kind
            write_run_file(folder / "run.jsonl", qids, ranked)
            rep = call_evaluate(self.evaluate_py, folder / "run.jsonl", self.bench_dir / "data",
                                folder / "report.json", cfg.cutoffs)
            rows.append({"run": kind, "queries": rep["metadata"]["queries_evaluated"],
                         "sent": len(qids), **{label: round(rep["overall"][key], 4)
                                               for label, key in ROWS[:4]}})
        table = pd.DataFrame(rows)
        oracle = table.loc[table["run"] == "oracle"].iloc[0]
        if abs(oracle["nDCG@10"] - 1.0) > 1e-6 or (table["queries"] != table["sent"]).any():
            print("SANITY FAILED: oracle nDCG@10 is not 1.0 or queries were not all evaluated.")
        else:
            print("sanity passed: oracle = 1.0 and every query was evaluated.")
        return table

    def embeddings(self, push: bool = False, private: bool = True, repo_id: str | None = None,
                   dtype: str = "float32", token: str | None = None, api=None,
                   **overrides) -> Path:
        """Encodes the whole benchmark with a model and saves (optionally publishes) the vectors.

        Saves the embeddings of ALL products and ALL queries (with their Dev/Test split) to
        <out_dir>/_embeddings/<descriptive-name>/ and, with push=True, uploads that folder to a
        Hugging Face dataset repo named '<your-user>/<descriptive-name>' (private by default).
        The descriptive name is '<model>-<preprocess>-bench-embeddings'. Any config field can be
        overridden, e.g. `lab.embeddings(model="prestoai/qwen3-embedding-0.6b-arabic-ecom")`.
        Needs an HF_TOKEN with WRITE permission only when push=True.
        """
        cfg = self.base.replace(name="embeddings", **overrides)
        pre = get_preprocessor(cfg.preprocess)
        doc_texts = [pre(t) for t in self.corpus["name"].astype(str)]
        query_texts = [pre(t) for t in self.queries["query"].astype(str)]
        d_emb = self._encode(cfg, doc_texts, is_query=False)
        q_emb = self._encode(cfg, query_texts, is_query=True)

        slug = hub.default_slug(cfg)
        folder = self.out_dir / "_embeddings" / slug
        meta = hub.save_embeddings(
            folder, cfg, self.corpus["item_id"].tolist(), d_emb,
            self.queries["query_id"].tolist(), self.split_labels(cfg), q_emb,
            extra={
                "timestamp": now(),
                "data_fingerprint": fingerprint(
                    self.corpus["item_id"] + "|" + self.corpus["name"].astype(str),
                    self.queries["query_id"] + "|" + self.queries["query"].astype(str)),
                "git": git_state(self.repo_dir),
            },
            dtype=dtype)
        print(f"saved {meta['n_products']} product and {meta['n_queries']} query vectors "
              f"(dim {meta['dim']}, {dtype}) to {folder}")

        if push:
            if api is None:
                from huggingface_hub import HfApi
                api = HfApi(token=token)
            repo = repo_id or f"{hub.hf_username(api)}/{slug}"
            url = hub.push_folder(folder, repo, api, private=private,
                                  commit_message=f"Add {slug} (data {meta['data_fingerprint']})")
            print(f"pushed to {url} ({'private' if private else 'PUBLIC'})")
        return folder

    # Large or regenerable files that are never tracked in git (see .gitignore)
    _EXPORT_SKIP = ("run.jsonl", "_embeddings", "_sanity")

    def export(self, path=None) -> Path:
        """Zips the run records (config, record, report, index.csv) for download.

        Skips large or regenerable files: run.jsonl, saved embeddings and sanity runs. On Kaggle
        the zip lands in /kaggle/working and a clickable download link is shown.
        """
        path = Path(path) if path else self.out_dir.parent / "experiments.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in sorted(self.out_dir.rglob("*")):
                rel = file.relative_to(self.out_dir)
                if file.is_dir() or rel.parts[0] in self._EXPORT_SKIP or file.name == "run.jsonl":
                    continue
                zf.write(file, Path(self.out_dir.name) / rel)
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
        try:  # a clickable link in notebooks
            from IPython.display import FileLink, display
            display(FileLink(str(path)))
        except Exception:
            pass
        return path

    def results(self) -> pd.DataFrame:
        """All recorded runs, one row each, with provenance and headline metrics."""
        return read_index(self.out_dir)

    def compare(self, base: str, other: str | None = None, base_label: str | None = None,
                other_label: str | None = None):
        """Comparison table of two recorded runs (or one). Refuses runs on different data."""
        b_rec, b_rep = read_record(self.out_dir / base)
        o_rec = o_rep = None
        if other is not None:
            o_rec, o_rep = read_record(self.out_dir / other)
            self._check_comparable(b_rec, o_rec)
        table = report_table(b_rep, o_rep, base_label or base, other_label or other or "")

        cfg_b = config_from_dict(b_rec["config"])
        caption = f"{cfg_b.model.split('/')[-1]} | {cfg_b.split} split | " \
                  f"{b_rec['n_queries_evaluated']} queries | {b_rec['n_products']} products"
        if o_rec is not None:
            diff = cfg_b.differs_from(config_from_dict(o_rec["config"]))
            caption += " | changed: " + (
                ", ".join(f"{k}: {a} -> {b}" for k, (a, b) in diff.items()) or "nothing")
        try:
            return table.style.hide(axis="index").set_caption(caption)
        except Exception:  # styling needs jinja2; fall back to a plain table
            print(caption)
            return table

    @staticmethod
    def _check_comparable(a: dict, b: dict) -> None:
        bad = [f for f in _COMPARABLE_FIELDS if a["config"][f] != b["config"][f]]
        if bad or a["data_fingerprint"] != b["data_fingerprint"]:
            detail = ", ".join(f"{f}: {a['config'][f]} vs {b['config'][f]}" for f in bad) \
                or "data fingerprints differ"
            raise ComparabilityError(
                f"{a['name']!r} and {b['name']!r} were not evaluated on the same data ({detail}). "
                "Run both under the same split, seed, ratios and n_queries (PES rule R13).")
