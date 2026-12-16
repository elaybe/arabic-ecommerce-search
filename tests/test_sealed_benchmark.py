"""Tests for the sealed benchmark look, the per-query path and the paired comparison.

No GPU, network or real model: a fake encoder and a stub evaluate.py (same CLI and per-query layout
as the benchmark's script) stand in.

Run: pytest tests/test_sealed_benchmark.py
"""

import json
import zlib

import numpy as np
import pytest

from src.lab import ExperimentConfig, Lab
from src.lab.lab import ComparabilityError
from src.lab.official_eval import call_evaluate, compact_per_query
from src.lab.sealed_benchmark import (
    PROTOCOL, benchmark_look, freeze_external, paired_compare, protocol_hash,
    run_benchmark, run_name_for)
from src.lab.seal import SealError, freeze, read_ledger

STUB_EVALUATE = '''
import argparse, json
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--data-dir", required=True)
p.add_argument("--k", type=int, nargs="+", default=[10, 20, 50])
p.add_argument("--output")
p.add_argument("--per-query", action="store_true")
a = p.parse_args()
relevant = {}
for line in open(a.data_dir + "/candidates.jsonl", encoding="utf-8"):
    row = json.loads(line)
    relevant[row["query_id"]] = {c["item_id"] for c in row["candidates"] if c["relevance"] > 0}
rows = []
for line in open(a.run, encoding="utf-8"):
    r = json.loads(line)
    ids = [x["item_id"] for x in r["retrieved"]]
    entry = {}
    for k in a.k:
        hit = [i in relevant[r["query_id"]] for i in ids[:k]]
        rr = next((1 / (n + 1) for n, h in enumerate(hit) if h), 0.0)
        for name in ("nDCG", "MRR", "ERR"):
            entry[f"{name}@{k}"] = rr
        entry[f"Recall@{k}"] = entry[f"Success@{k}"] = float(any(hit))
        entry[f"Precision@{k}"] = sum(hit) / k
    entry.update({"query_id": r["query_id"], "query": "text", "retrieved_count": len(ids),
                  "hard_negative_diagnostics": {"HN-rate@10": 0.0}})
    rows.append(entry)
metrics = [k for k in rows[0] if "@" in k]
overall = {k: sum(x[k] for x in rows) / len(rows) for k in metrics}
report = {"metadata": {"queries_evaluated": len(rows), "queries_missing": 0, "k_values": a.k},
          "overall": overall, "hard_negative_diagnostics": {}}
if a.per_query:
    report["per_query"] = rows
json.dump(report, open(a.output, "w"))
'''

N_QUERIES = 400


class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def encode(self, texts, is_query):
        self.calls += 1
        vecs = np.array([np.random.default_rng(zlib.crc32(t.encode())).normal(size=32)
                         for t in texts], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class PerfectEncoder(FakeEncoder):
    """Maps the query 'اداة i نوع j' and the product 'أداة i' to the same vector (every hit is rank 1)."""

    def encode(self, texts, is_query):
        self.calls += 1
        out = []
        for t in texts:
            number = t.split()[1]
            out.append(np.random.default_rng(int(number)).normal(size=32))
        vecs = np.array(out, dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


@pytest.fixture
def bench(tmp_path):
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


def make_lab(bench, tmp_path, encoder, sub="a"):
    base = ExperimentConfig(name="base", preprocess="raw")
    return Lab(base, out_dir=tmp_path / sub / "experiments", bench_dir=bench,
               encoder_factory=lambda cfg: encoder, repo_dir=tmp_path)


@pytest.fixture
def lab(bench, tmp_path):
    encoder = FakeEncoder()
    lab = make_lab(bench, tmp_path, encoder)
    lab.encoder = encoder
    return lab


@pytest.fixture
def registry(tmp_path):
    return tmp_path / "sealed"


# -- compact_per_query ---------------------------------------------------------


def test_compact_per_query_accepts_list_and_dict_and_drops_text():
    rows = [{"query_id": 1, "query": "x", "retrieved_count": 50, "nDCG@10": 0.5,
             "hard_negative_diagnostics": {"a": 1}}]
    assert compact_per_query(rows) == {"1": {"nDCG@10": 0.5}}
    assert compact_per_query({"1": {"nDCG@10": 0.5}}) == {"1": {"nDCG@10": 0.5}}
    assert compact_per_query(rows, ["nDCG@10"]) == {"1": {"nDCG@10": 0.5}}


def test_compact_per_query_rejects_bad_input():
    with pytest.raises(ValueError):
        compact_per_query("nope")
    with pytest.raises(ValueError):
        compact_per_query([{"nDCG@10": 1.0}])
    with pytest.raises(ValueError):
        compact_per_query([{"query_id": 1, "nDCG@10": 1.0}, {"query_id": 1, "nDCG@10": 0.0}])
    with pytest.raises(KeyError):
        compact_per_query([{"query_id": 1, "nDCG@10": 1.0}], ["Recall@10"])


# -- official call and Lab.run -------------------------------------------------


def test_call_evaluate_passes_per_query_flag(bench, tmp_path):
    run = tmp_path / "run.jsonl"
    run.write_text(json.dumps({"query_id": "0", "retrieved": [{"item_id": "P0"}]}) + "\n")
    plain = call_evaluate(bench / "evaluate.py", run, bench / "data", tmp_path / "r1.json", (10,))
    detailed = call_evaluate(bench / "evaluate.py", run, bench / "data", tmp_path / "r2.json", (10,),
                             per_query=True)
    assert "per_query" not in plain and len(detailed["per_query"]) == 1


def test_lab_run_keeps_per_query_out_of_the_report(lab):
    report = lab.run("pq", per_query=True, n_queries=50, split="dev")
    folder = lab.out_dir / "pq"
    saved = json.loads((folder / "per_query.json").read_text(encoding="utf-8"))
    assert "per_query" not in report
    assert "per_query" not in json.loads((folder / "report.json").read_text(encoding="utf-8"))
    one = next(iter(saved.values()))
    assert set(one) == {f"{m}@{k}" for m in ("nDCG", "Recall", "MRR", "Success") for k in (10, 20, 50)}


def test_before_score_runs_before_anything_is_scored_and_can_stop_the_run(lab):
    seen = {}

    def hook():
        seen["encoded"] = lab.encoder.calls
        seen["run_file"] = (lab.out_dir / "hook" / "run.jsonl").exists()
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        lab.run("hook", before_score=hook, n_queries=20)
    assert seen == {"encoded": 2, "run_file": False}
    assert not (lab.out_dir / "hook" / "report.json").exists()


# -- sealed look ---------------------------------------------------------------


def frozen(registry, name="cand", model_hash="h1"):
    return freeze(registry, name, model_hash, "src-run", "abc1234", "test")


def test_sealed_look_scores_the_whole_benchmark_and_logs_the_look(lab, registry):
    frozen(registry)
    out = benchmark_look(lab, "cand", "bench-cand", "label", encoder=lab.encoder, registry_dir=registry)
    assert out["report"]["metadata"]["queries_evaluated"] == N_QUERIES
    assert out["ledger"]["split"] == "benchmark" and out["ledger"]["name"] == "cand"
    assert [line["name"] for line in read_ledger(registry)] == ["cand"]
    folder = lab.out_dir / "bench-cand"
    assert (folder / "per_query.json").exists() and (folder / "benchmark_look.json").exists()
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    assert record["config"]["max_seq_length"] == 128 and record["config"]["preprocess"] == "level0"
    assert record["config"]["ratios"] == {"train": 0.0, "dev": 1.0, "test": 0.0}


def test_second_look_at_the_same_config_is_refused(lab, registry):
    frozen(registry)
    benchmark_look(lab, "cand", "bench-cand", "label", encoder=lab.encoder, registry_dir=registry)
    with pytest.raises(SealError, match="already used"):
        benchmark_look(lab, "cand", "bench-cand-again", "label", encoder=lab.encoder,
                       registry_dir=registry)
    assert len(read_ledger(registry)) == 1


def test_unfrozen_name_is_refused_before_any_encoding(lab, registry):
    with pytest.raises(SealError, match="not frozen"):
        benchmark_look(lab, "ghost", "bench-ghost", "label", encoder=lab.encoder, registry_dir=registry)
    assert lab.encoder.calls == 0 and read_ledger(registry) == []


def test_crash_while_encoding_does_not_burn_the_look(bench, tmp_path, registry):
    class Broken(FakeEncoder):
        def encode(self, texts, is_query):
            raise RuntimeError("out of memory")

    frozen(registry)
    lab = make_lab(bench, tmp_path, Broken(), "b")
    with pytest.raises(RuntimeError, match="out of memory"):
        benchmark_look(lab, "cand", "bench-cand", "label", registry_dir=registry)
    assert read_ledger(registry) == []


def test_sealed_look_rejects_n_queries(lab, registry):
    frozen(registry)
    with pytest.raises(ValueError, match="whole benchmark"):
        benchmark_look(lab, "cand", "bench-cand", "label", n_queries=50, registry_dir=registry)


def test_rehearsal_needs_small_n_queries_and_a_rehearsal_name_and_writes_no_ledger(lab, registry):
    with pytest.raises(ValueError):
        benchmark_look(lab, "x", "rehearsal-big", "label", sealed=False, registry_dir=registry)
    with pytest.raises(ValueError):
        benchmark_look(lab, "x", "rehearsal-big", "label", sealed=False, n_queries=501,
                       registry_dir=registry)
    with pytest.raises(ValueError, match="rehearsal-"):
        benchmark_look(lab, "x", "bench-oops", "label", sealed=False, n_queries=50,
                       registry_dir=registry)
    out = benchmark_look(lab, "x", "rehearsal-base", "label", sealed=False, n_queries=50,
                         registry_dir=registry)
    assert out["ledger"] is None and read_ledger(registry) == []
    assert out["report"]["metadata"]["queries_evaluated"] == 50


def test_protocol_is_the_approved_one():
    assert PROTOCOL["preprocess"] == "level0" and PROTOCOL["max_seq_length"] == 128
    assert PROTOCOL["padding_side"] == "left" and PROTOCOL["k"] == 50
    assert PROTOCOL["ratios"] == {"train": 0.0, "dev": 1.0, "test": 0.0}


# -- external freeze -----------------------------------------------------------


def test_freeze_external_hash_depends_on_model_and_revision(registry):
    a = freeze_external("presto-ft", "prestoai/m", "abc", registry_dir=registry)
    b = freeze_external("other", "prestoai/other", "abc", registry_dir=registry)
    assert a["config_hash"] != b["config_hash"] and a["source_run"] == "prestoai/m"
    with pytest.raises(SealError):
        freeze_external("presto-ft-2", "prestoai/m", "abc", registry_dir=registry)
    c = freeze_external("presto-ft-rev", "prestoai/m", "abc", revision="sha1", registry_dir=registry)
    assert c["config_hash"] != a["config_hash"] and "sha1" in c["note"]
    assert len(protocol_hash()) == 10


# -- paired comparison ---------------------------------------------------------


def test_paired_compare_reports_delta_and_interval(bench, tmp_path, registry):
    random_lab = make_lab(bench, tmp_path, FakeEncoder(), "r")
    perfect_lab = make_lab(bench, tmp_path, PerfectEncoder(), "p")
    frozen(registry, "a", "ha")
    frozen(registry, "b", "hb")
    benchmark_look(random_lab, "a", "bench-a", "m", registry_dir=registry)
    benchmark_look(perfect_lab, "b", "bench-b", "m", registry_dir=registry)
    # put both runs in one folder, as on Kaggle where one Lab holds both
    import shutil
    shutil.copytree(perfect_lab.out_dir / "bench-b", random_lab.out_dir / "bench-b")
    table = paired_compare(random_lab.out_dir, "bench-a", "bench-b", n_resamples=200)
    row = table.set_index("Metric").loc["nDCG@10"]
    assert float(row["bench-b"]) == 1.0 and float(row["Delta"]) > 0
    low, high = [float(x) for x in row["CI95"].replace(" to ", " ").split()]
    assert 0 < low <= high


def test_paired_compare_refuses_different_query_sets(lab, registry):
    lab.run("one", per_query=True, n_queries=30)
    lab.run("two", per_query=True, n_queries=31)
    with pytest.raises(ComparabilityError):
        paired_compare(lab.out_dir, "one", "two", n_resamples=50)
    with pytest.raises(FileNotFoundError):
        paired_compare(lab.out_dir, "one", "missing")


# -- run_benchmark (one call: pin, freeze, look, export) -----------------------


def _run_kwargs(lab, registry, **over):
    """run_benchmark wired to the fake lab: no Hub, no real model, no torch encoder."""
    kwargs = dict(lab=lab, registry_dir=registry, export=False, repo_dir=lab.repo_dir,
                  revision_resolver=lambda repo, token=None: "a" * 40,
                  loader=lambda repo, max_seq_length, revision=None: lab.encoder,
                  encoder_factory=lambda model: model)
    kwargs.update(over)
    return kwargs


def test_run_name_for_strips_owner_and_revision():
    assert run_name_for("elaybe/qwen06-lora-50pct-s42") == "qwen06-lora-50pct-s42"
    assert run_name_for("qwen06-lora-50pct-s42") == "qwen06-lora-50pct-s42"
    assert run_name_for("elaybe/qwen06-lora@abc1234") == "qwen06-lora"
    with pytest.raises(ValueError):
        run_name_for("elaybe/")


def test_run_benchmark_freezes_looks_and_records(lab, registry):
    out = run_benchmark("elaybe/qwen06-lora-50pct-s42", **_run_kwargs(lab, registry))

    assert out["run"] == "bench-qwen06-lora-50pct-s42"
    assert out["revision"] == "a" * 40
    assert out["sealed"] is True
    assert out["frozen"]["name"] == "qwen06-lora-50pct-s42-hub"
    assert out["ledger"]["split"] == "benchmark"
    assert out["export"] is None
    assert len(read_ledger(registry)) == 1

    look = json.loads((lab.out_dir / out["run"] / "benchmark_look.json").read_text())
    assert look["model"] == "elaybe/qwen06-lora-50pct-s42@aaaaaaaa"
    assert look["protocol_hash"] == protocol_hash()
    # the whole benchmark was scored with the fixed protocol, not the config's split
    record = json.loads((lab.out_dir / out["run"] / "record.json").read_text())
    assert record["config"]["ratios"] == PROTOCOL["ratios"]
    assert record["n_queries_evaluated"] == N_QUERIES
    assert (lab.out_dir / out["run"] / "per_query.json").exists()


def test_run_benchmark_uses_a_given_revision_without_asking_the_hub(lab, registry):
    def no_hub(repo, token=None):
        raise AssertionError("the Hub must not be queried when a revision is given")

    out = run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry, revision="b" * 40,
                                                     revision_resolver=no_hub))
    assert out["revision"] == "b" * 40


def test_run_benchmark_refuses_a_second_look_at_the_same_config(lab, registry):
    run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry))
    with pytest.raises(SealError):
        run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry, name="qwen06-lora-again"))


def test_run_benchmark_refuses_a_dirty_tree_before_touching_the_seal(lab, registry, monkeypatch):
    monkeypatch.setattr("src.lab.sealed_benchmark.git_state",
                        lambda repo_dir: {"commit": "abc1234", "dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry))
    assert read_ledger(registry) == []
    assert not (lab.out_dir / "bench-qwen06-lora").exists()


def test_run_benchmark_rehearsal_does_not_freeze_or_seal(lab, registry):
    out = run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry, rehearsal_queries=50))

    assert out["run"] == "rehearsal-qwen06-lora"
    assert out["sealed"] is False
    assert out["frozen"] is None and out["ledger"] is None
    assert read_ledger(registry) == []
    record = json.loads((lab.out_dir / out["run"] / "record.json").read_text())
    assert record["n_queries_evaluated"] == 50


def test_run_benchmark_exports_when_asked(lab, registry):
    out = run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry, export=True))
    assert out["export"].exists() and out["export"].suffix == ".zip"


def test_record_keeps_the_git_state_from_before_the_seal_wrote_anything(lab, registry, monkeypatch):
    """Freezing and opening the seal write into the repo; that must not count as a dirty tree."""
    seen = []

    def fake_git_state(repo_dir):
        # dirty only once the registry directory exists, i.e. once freeze has written to it
        seen.append(registry.exists())
        return {"commit": "abc1234", "dirty": registry.exists()}

    monkeypatch.setattr("src.lab.sealed_benchmark.git_state", fake_git_state)
    monkeypatch.setattr("src.lab.lab.git_state", fake_git_state)

    out = run_benchmark("elaybe/qwen06-lora", **_run_kwargs(lab, registry))

    record = json.loads((lab.out_dir / out["run"] / "record.json").read_text())
    assert record["git"] == {"commit": "abc1234", "dirty": False}
    assert seen[0] is False, "the git state must be read before the registry is written"
    assert registry.exists(), "the test is only meaningful if freezing did write to the repo"
