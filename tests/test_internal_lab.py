"""Tests for src/train/internal_lab.py and src/lab/env.py (no GPU, no network).

The model, trainer and data loader are replaced by small fakes, so these tests check the
orchestration: order of steps, recording, comparability and the name/exam guards.

Run: pytest tests/test_internal_lab.py
"""

import hashlib
import json
import pathlib
import types

import numpy as np
import pytest

from src.data.internal_split_d001 import InternalSplitConfig, build_internal_splits
from src.lab.env import _version_tuple, torchao_is_too_old
from src.train.finetune import TrainConfig, TrainSummary
from src.train.internal_lab import InternalLab
from test_internal_eval import BagEncoder, _toy_frame


class FakeModel:
    tuned = False
    training = True
    fail_save = False
    has_adapter = True
    merged = False

    def save_pretrained(self, path):
        if self.fail_save:
            raise OSError("disk full")
        (pathlib.Path(path) / "model.safetensors").write_bytes(b"merged" if self.merged else b"adapter")

    def train(self, flag=True):
        self.training = flag


class RandomEncoder:
    """Knows nothing: every text gets a fixed pseudo-random vector."""

    def encode(self, texts, is_query):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
            out[row] = np.random.default_rng(seed).normal(size=64)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class FakeTrainer:
    def __init__(self):
        self.calls = []

    def __call__(self, cfg, rows, model, work_dir, callbacks=None):
        self.calls.append((cfg, rows))
        for callback in callbacks or []:
            callback.measure(0, model)
        model.tuned = True
        for callback in callbacks or []:
            callback.measure(2, model)
        return model, TrainSummary(steps=3, seconds=0.1, n_pair_rows=len(rows), final_loss=0.5)


RELOADS = []


def _fake_merge(trained, fresh):
    """Like merge_lora_into_fresh: copies the tuned weights into `fresh`, or False without an adapter."""
    if not trained.has_adapter:
        return False
    fresh.merged = True
    return True


def _reload(path, max_seq_length, revision=None):
    RELOADS.append((str(path), revision))
    model = FakeModel()
    weights = pathlib.Path(path) / "model.safetensors"
    # Like the real library: a saved adapter comes back untrained; only merged weights are tuned.
    model.tuned = (weights.exists() and weights.read_bytes() == b"merged") or revision is not None
    return model


class FakeHubApi:
    """Stands in for huggingface_hub.HfApi: records calls, never touches the network."""

    class _Info:
        def __init__(self, private):
            self.private = private

    class _Commit:
        oid = "abc123"

    def __init__(self, existing_public=False, error=None):
        self.existing_public = existing_public
        self.error = error
        self.created, self.uploads = [], []

    def whoami(self):
        return {"name": "ahmed"}

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        self.created.append((repo_id, repo_type, private))

    def repo_info(self, repo_id, repo_type):
        return self._Info(private=not self.existing_public)

    def upload_folder(self, folder_path, repo_id, repo_type, commit_message):
        if self.error:
            raise RuntimeError(self.error)
        self.uploads.append((folder_path, repo_id, repo_type, sorted(p.name for p in pathlib.Path(folder_path).iterdir())))
        return self._Commit()


def _encoder_for(model):
    return BagEncoder() if model.tuned else RandomEncoder()


@pytest.fixture(scope="module")
def data():
    train, test = _toy_frame()
    cfg = InternalSplitConfig(test_disjoint="query", dev_query_frac=0.3, dev_product_frac=0.3)
    return build_internal_splits(train, test, cfg)


def _lab(tmp_path, data, trainer=None, hub_api=None, **config):
    base = TrainConfig(name="t", sample_frac=0.5, exam_distractors=100, **config)
    return InternalLab(
        base, out_dir=tmp_path / "runs", repo_dir=tmp_path, hub_api=hub_api,
        data_loader=lambda: data,
        model_loader=lambda cfg: FakeModel(),
        trainer=trainer or FakeTrainer(),
        encoder_factory=_encoder_for,
        trained_loader=_reload,
        merger=_fake_merge,
    )


def test_baseline_then_train_is_recorded_and_improves(tmp_path, data):
    trainer = FakeTrainer()
    lab = _lab(tmp_path, data, trainer)
    lab.baseline("base")
    record = lab.train("tuned", seed=1)

    assert (tmp_path / "runs" / "base" / "record.json").exists()
    assert (tmp_path / "runs" / "tuned" / "per_query.npz").exists()
    assert record["baseline"] == "base" and record["train"]["steps"] == 3
    assert record["means"]["realistic"]["nDCG@10"] > lab.results().set_index("name").loc["base", "nDCG@10"]

    table = lab.compare("base", "tuned")
    assert list(table.columns)[:3] == ["Metric", "base", "tuned"]
    ndcg = table[table["Metric"] == "nDCG@10"].iloc[0]
    assert ndcg["CI95 low"] > 0                       # the fake fine-tune is clearly better
    assert set(lab.results()["kind"]) == {"baseline", "train"}


def test_train_applies_overrides_and_uses_train_rows_only(tmp_path, data):
    trainer = FakeTrainer()
    lab = _lab(tmp_path, data, trainer)
    lab.baseline("base")
    lab.train("tuned", seed=7, sample_frac=0.25)
    cfg, rows = trainer.calls[0]
    frame = data[0]
    assert cfg.seed == 7 and cfg.sample_frac == 0.25 and cfg.name == "tuned"
    train_keys = set(frame.loc[frame["split"] == "train", "qkey"])
    assert set(rows["qkey"]) <= train_keys
    assert 0 < rows["qkey"].nunique() < len(train_keys)


def test_train_needs_a_baseline_first(tmp_path, data):
    lab = _lab(tmp_path, data)
    with pytest.raises(FileNotFoundError, match="baseline"):
        lab.train("tuned")


def test_run_names_are_never_reused(tmp_path, data):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    with pytest.raises(FileExistsError):
        lab.baseline("base")
    lab.train("tuned")
    with pytest.raises(FileExistsError):
        lab.train("tuned")


@pytest.mark.parametrize("name", ["", "_trainer", "a/b", "a\\b"])
def test_invalid_run_names_are_rejected(tmp_path, data, name):
    with pytest.raises(ValueError, match="invalid run name"):
        _lab(tmp_path, data).baseline(name)


def test_exam_cannot_change_between_runs(tmp_path, data):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    with pytest.raises(ValueError, match="exam"):
        lab.train("tuned", exam_distractors=5)


def test_a_different_model_cannot_use_the_baseline(tmp_path, data):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    with pytest.raises(ValueError, match="different base model"):
        lab.train("tuned", model="other/model")


def test_baseline_on_another_exam_is_refused(tmp_path, data):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    path = tmp_path / "runs" / "base" / "record.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["exam_fingerprint"] = "other"
    path.write_text(json.dumps(record), encoding="utf-8")
    fresh = _lab(tmp_path, data)                       # reads the edited record from disk
    with pytest.raises(ValueError, match="different exam"):
        fresh.train("tuned")


def test_results_and_compare_work_in_a_new_session_without_loading_data(tmp_path, data):
    first = _lab(tmp_path, data)
    first.baseline("base")
    first.train("tuned")

    def no_data():
        raise AssertionError("data must not be loaded just to read results")

    second = InternalLab(TrainConfig(name="t"), out_dir=tmp_path / "runs", data_loader=no_data)
    assert list(second.results()["name"]) == ["base", "tuned"]
    assert not second.compare("base", "tuned", view="easy").empty


def test_empty_lab_has_an_empty_results_table(tmp_path):
    lab = InternalLab(TrainConfig(name="t"), out_dir=tmp_path / "runs")
    assert lab.results().empty and "nDCG@10" in lab.results().columns


def test_export_writes_a_zip_without_scratch(tmp_path, data):
    import zipfile

    lab = _lab(tmp_path, data)
    lab.baseline("base")
    (tmp_path / "runs" / "_trainer").mkdir()
    (tmp_path / "runs" / "_trainer" / "big.bin").write_bytes(b"0")
    names = zipfile.ZipFile(lab.export()).namelist()
    assert "runs/base/record.json" in names and not any("_trainer" in n for n in names)


def test_env_helpers():
    assert _version_tuple("0.10.0") == (0, 10, 0)
    assert _version_tuple("0.16.0+cu128") == (0, 16, 0)
    assert torchao_is_too_old("0.10.0") is True
    assert torchao_is_too_old("0.16.0") is False
    assert torchao_is_too_old(None) is False


def test_loss_mini_batch_size_is_validated_and_shipped_in_the_configs():
    from src.train.finetune import load_train_config

    with pytest.raises(ValueError, match="loss_mini_batch_size"):
        TrainConfig(name="x", loss_mini_batch_size=0).validate()
    TrainConfig(name="x", loss_mini_batch_size=None).validate()
    for path in ("configs/train/screen_5pct.yaml", "configs/train/smoke.yaml"):
        assert load_train_config(path).loss_mini_batch_size == 16


def test_freeze_registers_a_training_run_and_blocks_baselines_and_repeats(tmp_path, data):
    from src.lab.seal import SealError, read_frozen

    lab = _lab(tmp_path, data)
    lab.baseline("base")
    lab.train("tuned")
    registry = tmp_path / "sealed"
    with pytest.raises(SealError, match="baseline"):
        lab.freeze("base", registry_dir=registry)
    entry = lab.freeze("tuned", name="final-1", registry_dir=registry)
    assert entry["config_hash"] == lab._load("tuned")[0]["train_config_hash"]
    assert [e["name"] for e in read_frozen(registry)] == ["final-1"]
    with pytest.raises(SealError):
        lab.freeze("tuned", name="final-2", registry_dir=registry)   # same config, second name


def test_freeze_refuses_a_run_made_on_uncommitted_code(tmp_path, data):
    from src.lab.seal import SealError

    lab = _lab(tmp_path, data)
    lab.baseline("base")
    lab.train("tuned")
    record, _ = lab._load("tuned")
    record["git"]["dirty"] = True
    with pytest.raises(SealError, match="uncommitted"):
        lab.freeze("tuned", registry_dir=tmp_path / "sealed")


def test_trained_weights_are_saved_outside_the_exported_records(tmp_path, data):
    import zipfile

    lab = _lab(tmp_path, data)
    lab.baseline("base")
    record = lab.train("tuned")
    assert record["model_save_error"] is None
    assert (pathlib.Path(record["model_dir"]) / "model.safetensors").read_bytes() == b"merged"
    assert record["model_merged"] is True
    assert record["model_dir"].endswith("_models/tuned") or record["model_dir"].endswith("_models\\tuned")
    assert not any("_models" in n for n in zipfile.ZipFile(lab.export()).namelist())
    assert list(lab.results()["name"]) == ["base", "tuned"]          # the weights folder is not a run


def test_a_model_without_an_adapter_is_saved_as_it_is_and_recorded_as_not_merged(tmp_path, data, monkeypatch):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    monkeypatch.setattr(FakeModel, "has_adapter", False)
    record = lab.train("tuned")
    assert record["model_merged"] is False and record["model_save_error"] is None
    assert (pathlib.Path(record["model_dir"]) / "model.safetensors").read_bytes() == b"adapter"


def test_a_failed_save_keeps_the_dev_results(tmp_path, data, monkeypatch):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    monkeypatch.setattr(FakeModel, "fail_save", True)
    record = lab.train("tuned")
    assert record["model_dir"] is None and "disk full" in record["model_save_error"]
    assert (tmp_path / "runs" / "tuned" / "record.json").exists()
    with pytest.raises(FileNotFoundError, match="disk full"):
        lab.load_model("tuned")


def test_save_model_false_skips_saving(tmp_path, data):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    record = lab.train("tuned", save_model=False)
    assert record["model_dir"] is None and record["model_save_error"] is None


def test_verify_saved_reproduces_the_recorded_score(tmp_path, data):
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    lab.train("tuned")
    check = lab.verify_saved("tuned")
    assert check["ok"] and abs(check["reloaded"] - check["recorded"]) < 1e-9


def test_dev_curve_is_recorded_and_display_only(tmp_path, data, monkeypatch):
    from src.train.curve import DevCurve

    monkeypatch.setattr(DevCurve, "as_callback", lambda self: self)   # no transformers needed here
    lab = _lab(tmp_path, data)
    lab.baseline("base")
    record = lab.train("tuned", eval_every=2)
    curve = record["dev_curve"]
    assert [p["step"] for p in curve["points"]] == [0, 2]
    assert curve["points"][1]["nDCG@10"] > curve["points"][0]["nDCG@10"]   # the fake model learned
    assert "display only" in curve["note"]


def test_dev_curve_restores_training_mode():
    from src.lab.internal_eval import build_dev_exam
    from src.train.curve import DevCurve

    train, test = _toy_frame()
    frame, _ = build_internal_splits(
        train, test, InternalSplitConfig(test_disjoint="query", dev_query_frac=0.3, dev_product_frac=0.3))
    curve = DevCurve(build_dev_exam(frame, 50, seed=1), _encoder_for, every=5)
    model = FakeModel()
    curve.measure(5, model)
    assert model.training is True and curve.points[0]["step"] == 5
    with pytest.raises(ValueError):
        DevCurve(curve.exam, _encoder_for, every=0)


def test_eval_every_and_save_model_do_not_change_the_config_hash():
    base = TrainConfig(name="x")
    assert base.hash() == base.replace(eval_every=250, save_model=False).hash()
    with pytest.raises(ValueError, match="eval_every"):
        TrainConfig(name="x", eval_every=0).validate()


def test_push_model_uploads_a_private_repo_with_card_and_records_the_revision(tmp_path, data):
    api = FakeHubApi()
    lab = _lab(tmp_path, data, hub_api=api)
    lab.baseline("base")
    lab.train("tuned")
    info = lab.push_model("tuned")
    assert api.created == [("ahmed/tuned", "model", True)]
    folder, repo, repo_type, files = api.uploads[0]
    assert repo == "ahmed/tuned" and repo_type == "model"
    assert {"README.md", "run_record.json", "model.safetensors"} <= set(files)
    assert info["revision"] == "abc123" and info["private"] is True
    saved = json.loads((tmp_path / "runs" / "tuned" / "hub.json").read_text(encoding="utf-8"))
    assert saved["repo_id"] == "ahmed/tuned" and saved["revision"] == "abc123"
    card = (pathlib.Path(folder) / "README.md").read_text(encoding="utf-8")
    assert "base_model: Qwen/Qwen3-Embedding-0.6B" in card and "no benchmark number" in card


def test_push_refuses_a_public_repo_and_explains_a_permission_error(tmp_path, data):
    lab = _lab(tmp_path, data, hub_api=FakeHubApi(existing_public=True))
    lab.baseline("base")
    lab.train("tuned")
    with pytest.raises(PermissionError, match="PUBLIC"):
        lab.push_model("tuned")
    denied = _lab(tmp_path / "other", data, hub_api=FakeHubApi(error="403 Forbidden"))
    denied.baseline("base")
    denied.train("tuned")
    with pytest.raises(PermissionError, match="WRITE"):
        denied.push_model("tuned")


def test_push_needs_a_saved_model(tmp_path, data):
    lab = _lab(tmp_path, data, hub_api=FakeHubApi())
    lab.baseline("base")
    lab.train("tuned", save_model=False)
    with pytest.raises(FileNotFoundError, match="nothing to push"):
        lab.push_model("tuned")


def test_push_to_hub_in_the_config_pushes_after_the_run_is_recorded(tmp_path, data):
    api = FakeHubApi()
    lab = _lab(tmp_path, data, hub_api=api)
    lab.baseline("base")
    lab.train("tuned", push_to_hub=True)
    assert len(api.uploads) == 1 and (tmp_path / "runs" / "tuned" / "hub.json").exists()


def test_a_failed_push_never_loses_the_run(tmp_path, data, capsys):
    lab = _lab(tmp_path, data, hub_api=FakeHubApi(error="network down"))
    lab.baseline("base")
    record = lab.train("tuned", push_to_hub=True)
    assert (tmp_path / "runs" / "tuned" / "record.json").exists() and record["model_dir"]
    assert "NOT pushed" in capsys.readouterr().out
    assert not (tmp_path / "runs" / "tuned" / "hub.json").exists()


def test_load_model_falls_back_to_the_hub_when_the_local_copy_is_gone(tmp_path, data):
    import shutil

    lab = _lab(tmp_path, data, hub_api=FakeHubApi())
    lab.baseline("base")
    record = lab.train("tuned")
    lab.push_model("tuned")
    shutil.rmtree(record["model_dir"])
    RELOADS.clear()
    lab.load_model("tuned")
    assert RELOADS == [("ahmed/tuned", "abc123")]            # pinned to the pushed revision


def test_push_to_hub_requires_save_model():
    with pytest.raises(ValueError, match="push_to_hub"):
        TrainConfig(name="x", push_to_hub=True, save_model=False).validate()
    assert TrainConfig(name="x").hash() == TrainConfig(name="x", push_to_hub=True).hash()
