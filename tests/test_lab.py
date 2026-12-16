"""Tests for src/lab (config, official evaluation helpers, records, Lab).

They need no GPU, network or real model: a fake encoder and a stub evaluate.py stand in.

Run: pytest tests/test_lab.py
"""

import json
import zlib

import numpy as np
import pytest

from src.lab import ComparabilityError, ExperimentConfig, Lab, TestSplitLockError, load_config
from src.lab.config import config_from_dict
from src.lab.official_eval import ROWS, call_evaluate, report_table, write_run_file
from src.lab.record import fingerprint, git_state
from src.lab.search import search

# Stub of the benchmark's evaluate.py: same CLI and report layout, simple real metrics.
STUB_EVALUATE = '''
import argparse, json
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--data-dir", required=True)
p.add_argument("--k", type=int, nargs="+", default=[10, 20, 50])
p.add_argument("--output")
a = p.parse_args()
relevant = {}
for line in open(a.data_dir + "/candidates.jsonl", encoding="utf-8"):
    row = json.loads(line)
    relevant[row["query_id"]] = {c["item_id"] for c in row["candidates"] if c["relevance"] > 0}
runs = [json.loads(l) for l in open(a.run, encoding="utf-8")]
overall = {}
for k in a.k:
    succ, rr = [], []
    for r in runs:
        ids = [x["item_id"] for x in r["retrieved"]][:k]
        hit = [i in relevant[r["query_id"]] for i in ids]
        succ.append(float(any(hit)))
        rr.append(next((1 / (n + 1) for n, h in enumerate(hit) if h), 0.0))
    s, m = sum(succ) / len(succ), sum(rr) / len(rr)
    overall.update({f"Success@{k}": s, f"MRR@{k}": m, f"nDCG@{k}": m,
                    f"Recall@{k}": s, f"Precision@{k}": s / k, f"ERR@{k}": m})
json.dump({"metadata": {"queries_evaluated": len(runs), "queries_missing": 0, "k_values": a.k},
           "overall": overall}, open(a.output, "w"))
'''

N_QUERIES = 400


class FakeEncoder:
    """Deterministic embeddings: the same text always maps to the same unit vector."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, is_query):
        self.calls += 1
        vecs = np.array([np.random.default_rng(zlib.crc32(t.encode())).normal(size=32)
                         for t in texts], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@pytest.fixture
def bench(tmp_path):
    """60 products with hamza names; 400 queries typed without the hamza, one product each."""
    root = tmp_path / "bench"
    data = root / "data"
    data.mkdir(parents=True)
    corpus = [{"item_id": f"P{i}", "name": f"أداة {i}"} for i in range(60)]
    queries = [{"query_id": str(i), "query": f"اداة {i % 60} نوع {i}"} for i in range(N_QUERIES)]
    cands = [{"query_id": str(i), "candidates": [{"item_id": f"P{i % 60}", "relevance": 3}]}
             for i in range(N_QUERIES)]
    for fname, rows in (("corpus.jsonl", corpus), ("queries.jsonl", queries),
                        ("candidates.jsonl", cands)):
        (data / fname).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                                  encoding="utf-8")
    (root / "evaluate.py").write_text(STUB_EVALUATE, encoding="utf-8")
    return root


@pytest.fixture
def lab(bench, tmp_path):
    encoder = FakeEncoder()
    ratios = {"train": 0.70, "dev": 0.15, "test": 0.15}  # explicit: the default has no train share
    base = ExperimentConfig(name="base", preprocess="raw", n_queries=50, ratios=ratios)
    lab = Lab(base, out_dir=tmp_path / "out" / "experiments", bench_dir=bench,
              encoder_factory=lambda cfg: encoder, repo_dir=tmp_path)
    lab.encoder = encoder
    return lab


# -- config -----------------------------------------------------------------


def test_config_defaults_and_roundtrip(tmp_path):
    cfg = ExperimentConfig(name="a")
    assert cfg.split == "dev" and cfg.ratios == {"train": 0.0, "dev": 0.50, "test": 0.50}
    again = config_from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert again == cfg and again.hash() == cfg.hash()


def test_load_config_from_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("name: x\npreprocess: level1\ncutoffs: [10, 20]\nk: 20\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.preprocess == "level1" and cfg.cutoffs == (10, 20)


@pytest.mark.parametrize("bad", [
    {"name": ""}, {"name": "a/b"}, {"name": "a", "split": "val"},
    {"name": "a", "preprocess": "nope"}, {"name": "a", "n_queries": 0},
    {"name": "a", "k": 5}, {"name": "a", "padding_side": "middle"},
    {"name": "a", "ratios": {"train": 1.0, "dev": 0.5, "test": 0.0}},
    {"name": "a", "split": "train"},                      # default ratios give train no queries
    {"name": "a", "typo_field": 1},
])
def test_invalid_config_raises(bad):
    with pytest.raises(ValueError):
        config_from_dict(bad)


def test_hash_ignores_name_and_notes_but_not_real_changes():
    a = ExperimentConfig(name="a")
    assert a.replace(name="b", notes="x", batch_size=8).hash() == a.hash()
    assert a.replace(preprocess="level1").hash() != a.hash()


def test_differs_from_lists_only_real_changes():
    a = ExperimentConfig(name="a")
    b = a.replace(name="b", preprocess="level1")
    assert a.differs_from(b) == {"preprocess": ("level0", "level1")}
    with pytest.raises(ValueError):
        a.replace(bogus=1)


# -- official evaluation helpers --------------------------------------------


def test_report_table_layout_and_guards():
    rep = {"overall": {key: 0.5 for _, key in ROWS}}
    better = {"overall": {key: 0.6 for _, key in ROWS}}
    t = report_table(rep, better, "Base", "Fine-tuned")
    assert list(t.columns) == ["Metric", "Base", "Fine-tuned", "Δ", "Relative"]
    assert (t["Δ"] == "+0.1000").all() and (t["Relative"] == "+20.0%").all()
    assert list(report_table(rep).columns) == ["Metric", "Base"]
    zero = {"overall": {key: 0.0 for _, key in ROWS}}
    assert (report_table(zero, better)["Relative"] == "n/a").all()
    with pytest.raises(KeyError, match="Available"):
        report_table({"overall": {"nDCG@10": 0.1}})


def test_write_run_file_uses_string_ids(tmp_path):
    path = tmp_path / "sub" / "run.jsonl"
    write_run_file(path, [1, 2], [np.array(["P_1", "P_2"]), np.array(["P_3", "P_4"])])
    first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert first == {"query_id": "1", "retrieved": [{"item_id": "P_1"}, {"item_id": "P_2"}]}


def test_call_evaluate_surfaces_stderr(tmp_path):
    boom = tmp_path / "boom.py"
    boom.write_text("import sys; sys.stderr.write('bad input'); sys.exit(2)")
    with pytest.raises(RuntimeError, match="bad input"):
        call_evaluate(boom, tmp_path / "run.jsonl", tmp_path, tmp_path / "r.json")


def test_search_matches_brute_force():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(200, 16)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = d[[3, 7, 11]]
    top = search(q, d, k=5, chunk=2)
    assert (top == np.argsort(-(q @ d.T), axis=1)[:, :5]).all()


def test_fingerprint_changes_with_content_and_grouping():
    assert fingerprint(["a", "b"]) == fingerprint(["a", "b"])
    assert fingerprint(["a", "b"]) != fingerprint(["a", "c"])
    assert fingerprint(["a"], ["b"]) != fingerprint(["a", "b"])


def test_git_state_outside_a_repo_is_unknown(tmp_path):
    assert git_state(tmp_path) == {"commit": "unknown", "dirty": None}


# -- Lab --------------------------------------------------------------------


def test_eval_queries_are_split_deterministic_and_subsampled(lab):
    cfg = lab.base
    a, b = lab.eval_queries(cfg), lab.eval_queries(cfg)
    assert list(a["query_id"]) == list(b["query_id"]) and len(a) == 50
    splits = {s: set(lab.eval_queries(cfg.replace(split=s, n_queries=None))["query_id"])
              for s in ("train", "dev", "test")}
    assert not (splits["train"] & splits["dev"]) and not (splits["dev"] & splits["test"])
    assert sum(len(v) for v in splits.values()) == N_QUERIES


def test_run_writes_a_full_record_and_index_row(lab):
    report = lab.run("base")
    exp = lab.out_dir / "base"
    assert {"config.yaml", "record.json", "report.json", "run.jsonl"} <= {p.name for p in exp.iterdir()}
    record = json.loads((exp / "record.json").read_text(encoding="utf-8"))
    assert record["config"]["preprocess"] == "raw" and record["n_queries_evaluated"] == 50
    assert {"commit", "dirty"} <= set(record["git"]) and record["data_fingerprint"]
    assert sum(record["split_sizes"].values()) == N_QUERIES
    assert load_config(exp / "config.yaml").name == "base"
    index = lab.results()
    assert list(index["name"]) == ["base"] and "nDCG@10" in index.columns
    assert index["nDCG@10"].iloc[0] == pytest.approx(report["overall"]["nDCG@10"])


def test_preprocessing_changes_the_result_and_compare_names_the_change(lab):
    lab.run("base")                           # raw: hamza in products, none in queries
    lab.run("level1", preprocess="level1")    # level1 unifies the alef on both sides
    res = lab.results().set_index("name")
    assert res.loc["level1", "MRR@10"] > res.loc["base", "MRR@10"]
    shown = lab.compare("base", "level1")
    table = shown.data if hasattr(shown, "data") else shown
    assert list(table.columns) == ["Metric", "base", "level1", "Δ", "Relative"]
    caption = shown.caption if hasattr(shown, "caption") else ""
    if caption:
        assert "preprocess: raw -> level1" in caption


def test_rerun_replaces_row_and_uses_embedding_cache(lab):
    lab.run("base")
    calls = lab.encoder.calls
    lab.run("base")
    assert lab.encoder.calls == calls
    assert list(lab.results()["name"]) == ["base"]


def test_compare_refuses_runs_on_different_data(lab):
    lab.run("base")
    lab.run("other_split", split="train")
    with pytest.raises(ComparabilityError, match="split"):
        lab.compare("base", "other_split")
    lab.run("other_n", n_queries=20)
    with pytest.raises(ComparabilityError, match="n_queries"):
        lab.compare("base", "other_n")


def test_compare_unknown_run_is_clear(lab):
    lab.run("base")
    with pytest.raises(FileNotFoundError, match="No run found"):
        lab.compare("base", "missing")


def test_test_split_needs_final_and_runs_once_per_name(lab):
    with pytest.raises(TestSplitLockError, match="final=True"):
        lab.run("t", split="test")
    lab.run("t", split="test", final=True)
    with pytest.raises(TestSplitLockError, match="already evaluated"):
        lab.run("t", split="test", final=True)
    lab.run("t2", split="test", final=True)   # a different experiment may use test once


def test_invalid_override_fails_before_any_work(lab):
    with pytest.raises(ValueError):
        lab.run("bad", preprocess="nope")
    assert not (lab.out_dir / "bad").exists() and lab.encoder.calls == 0


# -- CLI --------------------------------------------------------------------


def test_cli_parse_overrides_types():
    from src.lab.cli import _parse_overrides

    assert _parse_overrides(["n_queries=20", "preprocess=level1", "x=null", "c=[10,20]"]) == {
        "n_queries": 20, "preprocess": "level1", "x": None, "c": [10, 20]}
    with pytest.raises(SystemExit):
        _parse_overrides(["oops"])


def test_cli_results_and_compare_on_recorded_runs(lab, bench, capsys):
    from src.lab.cli import main

    lab.run("base")
    lab.run("level1", preprocess="level1")
    common = ["--out-dir", str(lab.out_dir), "--bench-dir", str(bench)]
    assert main(common + ["results"]) == 0
    assert "level1" in capsys.readouterr().out
    assert main(common + ["compare", "base", "level1"]) == 0
    assert "nDCG@10" in capsys.readouterr().out


# -- training-data leakage ---------------------------------------------------


def test_run_records_train_leakage_when_train_data_is_configured(lab, bench):
    # Use a few evaluation queries as "training queries" plus a spacing variant of another one.
    evaluated = lab.eval_queries(lab.base)["query"].tolist()
    train = evaluated[:5] + ["  " + evaluated[5]]
    lab._train_loader = lambda repo: train
    lab.run("leak", preprocess="level0", train_data="some/train-data")
    record = json.loads((lab.out_dir / "leak" / "record.json").read_text(encoding="utf-8"))
    leak = record["train_leakage"]
    assert leak["exact"] == 5 and leak["preprocessed"] == 6
    assert leak["n_eval"] == 50 and leak["eval_fraction_affected"] == pytest.approx(6 / 50)


def test_train_leakage_is_none_without_train_data(lab):
    lab.run("noleak")
    record = json.loads((lab.out_dir / "noleak" / "record.json").read_text(encoding="utf-8"))
    assert record["train_leakage"] is None


# -- sanity checks ---------------------------------------------------------


def test_sanity_oracle_is_perfect_and_random_is_not(lab, capsys):
    table = lab.sanity(n_queries=40).set_index("run")
    assert table.loc["oracle", "nDCG@10"] == 1.0 and table.loc["oracle", "Success@10 (HitRate)"] == 1.0
    assert table.loc["random", "nDCG@10"] < 0.5
    assert (table["queries"] == table["sent"]).all() and table["sent"].iloc[0] == 40
    assert "sanity passed" in capsys.readouterr().out
    assert lab.results().empty or "_sanity" not in set(lab.results()["name"])


def test_sanity_flags_a_broken_scorer(lab, tmp_path, capsys):
    (lab.bench_dir / "evaluate.py").write_text(
        STUB_EVALUATE.replace('json.dump({"metadata"', 'overall = {k: 0.5 for k in overall}\njson.dump({"metadata"'),
        encoding="utf-8")
    lab.sanity(n_queries=10)
    assert "SANITY FAILED" in capsys.readouterr().out


def test_failed_train_data_load_does_not_discard_the_run(lab, capsys):
    def broken(repo):
        raise RuntimeError("gated dataset, not authenticated")

    lab._train_loader = broken
    lab.run("gated", train_data="some/gated-data")
    record = json.loads((lab.out_dir / "gated" / "record.json").read_text(encoding="utf-8"))
    assert "gated dataset" in record["train_leakage"]["error"]
    assert "Leakage is UNKNOWN" in capsys.readouterr().out
    assert list(lab.results()["name"]) == ["gated"]


# -- embeddings export and Hugging Face push ---------------------------------


class FakeHubApi:
    """Stands in for huggingface_hub.HfApi: records calls instead of touching the network."""

    def __init__(self, fail_with=None):
        self.calls, self.fail_with = [], fail_with

    def whoami(self):
        return {"name": "ahmed"}

    def create_repo(self, **kwargs):
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs):
        if self.fail_with:
            raise self.fail_with
        self.calls.append(("upload_folder", kwargs))


def test_model_and_default_names():
    from src.lab.hub import default_slug, model_slug

    assert model_slug("Qwen/Qwen3-Embedding-0.6B") == "qwen3-embedding-0.6b"
    assert model_slug("/kaggle/working/My Tuned Model/") == "my-tuned-model"
    cfg = ExperimentConfig(name="x", model="Qwen/Qwen3-Embedding-0.6B", preprocess="level0")
    assert default_slug(cfg) == "qwen3-embedding-0.6b-level0-bench-embeddings"


def test_embeddings_saves_aligned_files_and_roundtrips(lab):
    from src.lab.hub import load_embeddings

    folder = lab.embeddings()
    assert folder.name == "qwen3-embedding-0.6b-raw-bench-embeddings"
    data = load_embeddings(folder)
    assert data["corpus"]["embeddings"].shape == (60, 32) and len(data["corpus"]["ids"]) == 60
    assert data["queries"]["embeddings"].shape == (N_QUERIES, 32)
    assert set(data["queries"]["splits"]) == {"train", "dev", "test"}
    assert data["meta"]["n_products"] == 60 and data["meta"]["max_norm_deviation"] < 1e-5
    assert (folder / "README.md").read_text(encoding="utf-8").startswith("---")
    # Row i of the query matrix is the vector of query_ids[i] (FakeEncoder is deterministic)
    first = lab.queries.iloc[0]
    expected = lab.encoder.encode([first["query"]], True)[0]
    assert abs(float(data["queries"]["embeddings"][0] @ expected) - 1.0) < 1e-5


def test_embeddings_float16_halves_the_size(lab):
    import numpy as np

    folder = lab.embeddings(dtype="float16")
    assert np.load(folder / "corpus_embeddings.npy").dtype == np.float16
    with pytest.raises(ValueError, match="dtype"):
        lab.embeddings(dtype="int8")


def test_embeddings_push_is_private_by_default_and_named_after_the_user(lab):
    api = FakeHubApi()
    lab.embeddings(push=True, api=api)
    create = dict(api.calls)["create_repo"]
    assert create["private"] is True and create["repo_type"] == "dataset"
    assert create["repo_id"].startswith("ahmed/") and create["repo_id"].endswith("-bench-embeddings")
    assert [name for name, _ in api.calls] == ["create_repo", "upload_folder"]


def test_embeddings_push_custom_repo_and_public_only_when_asked(lab):
    api = FakeHubApi()
    lab.embeddings(push=True, api=api, repo_id="lab/custom-name", private=False)
    assert dict(api.calls)["create_repo"]["repo_id"] == "lab/custom-name"
    assert dict(api.calls)["create_repo"]["private"] is False


def test_embeddings_without_push_never_touches_the_hub(lab):
    api = FakeHubApi()
    lab.embeddings(api=api)
    assert api.calls == []


def test_embeddings_push_explains_a_read_only_token(lab):
    api = FakeHubApi(fail_with=RuntimeError("403 Forbidden: token has no write access"))
    with pytest.raises(PermissionError, match="WRITE"):
        lab.embeddings(push=True, api=api)


def test_save_embeddings_rejects_nan_and_misaligned_inputs(tmp_path):
    import numpy as np
    from src.lab.hub import save_embeddings

    cfg = ExperimentConfig(name="x")
    good = np.eye(2, dtype=np.float32)
    bad = good.copy()
    bad[0, 0] = np.nan
    extra = {"data_fingerprint": "f", "git": {"commit": "c", "dirty": False}}
    with pytest.raises(ValueError, match="NaN"):
        save_embeddings(tmp_path / "a", cfg, ["a", "b"], bad, ["q"], ["dev"], good[:1], extra)
    with pytest.raises(ValueError, match="same length"):
        save_embeddings(tmp_path / "b", cfg, ["a"], good, ["q"], ["dev"], good[:1], extra)


# -- run-name conflicts -------------------------------------------------------


def test_reusing_a_name_for_a_different_experiment_is_refused(lab):
    from src.lab import RunNameConflictError

    lab.run("base")
    before = (lab.out_dir / "base" / "record.json").read_text(encoding="utf-8")
    with pytest.raises(RunNameConflictError, match="preprocess"):
        lab.run("base", preprocess="level1")
    assert (lab.out_dir / "base" / "record.json").read_text(encoding="utf-8") == before


def test_overwrite_true_replaces_a_different_experiment_on_purpose(lab):
    lab.run("base")
    lab.run("base", preprocess="level1", overwrite=True)
    record = json.loads((lab.out_dir / "base" / "record.json").read_text(encoding="utf-8"))
    assert record["config"]["preprocess"] == "level1"
    assert list(lab.results()["name"]) == ["base"]


def test_same_experiment_may_be_rerun_under_the_same_name(lab):
    lab.run("base")
    lab.run("base")    # identical config: allowed, replaces the record
    assert list(lab.results()["name"]) == ["base"]


# -- export ------------------------------------------------------------------


def test_export_zips_records_and_skips_heavy_files(lab, tmp_path):
    import zipfile

    lab.run("base")
    lab.sanity(n_queries=10)
    lab.embeddings()
    path = lab.export(tmp_path / "out.zip")
    names = set(zipfile.ZipFile(path).namelist())
    assert {"experiments/index.csv", "experiments/base/config.yaml",
            "experiments/base/record.json", "experiments/base/report.json"} <= names
    assert not any(n.endswith("run.jsonl") or "_embeddings" in n or "_sanity" in n for n in names)


def test_export_default_path_is_next_to_the_experiments_folder(lab):
    lab.run("base")
    path = lab.export()
    assert path == lab.out_dir.parent / "experiments.zip" and path.exists()
