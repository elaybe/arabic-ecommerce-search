"""LoRA fine-tuning of an embedding model on the internal Train split (PES R8, R11, R16).

Everything that changes the result lives in `TrainConfig` (a YAML file under configs/train/).
Heavy imports (torch, sentence-transformers, peft) happen inside the functions, so the data
helpers can be tested without a GPU.

The recipe follows the reference model card of the published Presto fine-tune (LoRA r=16,
alpha=32, lr 1e-4, batch 32, in-batch negatives); the differences are named in the config:
shorter `max_seq_length` (queries and titles are short) and the LoRA target modules (not stated
by the reference), here all attention and MLP projections.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import pandas as pd
import yaml

from src.data.splits import _uniform

DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
HASH_IGNORED = ("name", "notes", "eval_every", "save_model", "push_to_hub")   # do not change the trained weights


@dataclass(frozen=True)
class TrainConfig:
    name: str
    model: str = "Qwen/Qwen3-Embedding-0.6B"
    sample_frac: float = 0.05            # share of Train QUERIES used (all rows of a chosen query)
    seed: int = 42
    epochs: int = 1
    batch_size: int = 32
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = DEFAULT_TARGET_MODULES
    max_seq_length: int = 64
    use_hard_negatives: bool = True
    loss_mini_batch_size: int | None = None  # None: plain in-batch loss; N: same loss in chunks of N (less GPU memory)
    exam_distractors: int = 30000        # Train products added to the Dev corpus (realistic view)
    exam_max_queries: int | None = None  # cap for smoke runs only
    eval_every: int | None = None        # steps between small Dev exams during training (display only)
    save_model: bool = True              # keep the trained LoRA weights on disk after the run
    push_to_hub: bool = False            # after the run, upload the saved model to a PRIVATE Hub repo
    notes: str = ""

    def validate(self) -> None:
        if not self.name:
            raise ValueError("name is required")
        if not 0.0 < self.sample_frac <= 1.0:
            raise ValueError(f"sample_frac must be in (0, 1], got {self.sample_frac}")
        for field_name in ("epochs", "batch_size", "lora_r", "lora_alpha", "max_seq_length"):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.loss_mini_batch_size is not None and self.loss_mini_batch_size < 1:
            raise ValueError("loss_mini_batch_size must be >= 1 or null")
        if self.eval_every is not None and self.eval_every < 1:
            raise ValueError("eval_every must be >= 1 or null")
        if self.push_to_hub and not self.save_model:
            raise ValueError("push_to_hub needs save_model=True")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["lora_target_modules"] = list(self.lora_target_modules)
        return data

    def hash(self) -> str:
        data = {k: v for k, v in self.to_dict().items() if k not in HASH_IGNORED}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()[:10]

    def replace(self, **changes) -> "TrainConfig":
        new = replace(self, **changes)
        new.validate()
        return new


def load_train_config(path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "lora_target_modules" in raw:
        raw["lora_target_modules"] = tuple(raw["lora_target_modules"])
    cfg = TrainConfig(**raw)
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------------------------
# Data helpers (pure pandas, tested without a GPU)
# ---------------------------------------------------------------------------------------------

def prepare_training_rows(train: pd.DataFrame, use_hard_negatives: bool = True) -> pd.DataFrame:
    """Turns the Train part of the split frame into (anchor, positive, negative) rows.

    - A (query, positive) pair that also exists WITH a hard negative keeps only the row with the
      hard negative, so the pair is not counted twice.
    - Without hard negatives, the negative column is dropped and pairs are de-duplicated.

    Returns a frame with columns anchor, positive, negative (None when absent), qkey, pkey.
    """
    required = {"user_query", "positive_product_name", "negative_product_name", "qkey", "pkey", "nkey"}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    rows = train.copy()
    if not use_hard_negatives:
        rows["nkey"] = ""
        rows["negative_product_name"] = None
        rows = rows.drop_duplicates(["qkey", "pkey"], keep="first")
    else:
        with_neg = rows["nkey"] != ""
        covered = set(zip(rows.loc[with_neg, "qkey"], rows.loc[with_neg, "pkey"]))
        pair_keys = pd.Series(list(zip(rows["qkey"], rows["pkey"])), index=rows.index)
        redundant = ~with_neg & pair_keys.isin(covered)
        rows = rows[~redundant].drop_duplicates(["qkey", "pkey", "nkey"], keep="first")
    out = pd.DataFrame({
        "anchor": rows["user_query"].astype(str).to_numpy(),
        "positive": rows["positive_product_name"].astype(str).to_numpy(),
        "negative": [None if k == "" else str(v) for k, v in zip(rows["nkey"], rows["negative_product_name"])],
        "qkey": rows["qkey"].to_numpy(),
        "pkey": rows["pkey"].to_numpy(),
    })
    return out.reset_index(drop=True)


def sample_by_query(rows: pd.DataFrame, frac: float, seed: int = 42) -> pd.DataFrame:
    """Keeps every row of a deterministic `frac` of the queries (nested: 5% is inside 15%).

    Selection hashes (seed, query key), so a bigger fraction always contains a smaller one.
    """
    if not 0.0 < frac <= 1.0:
        raise ValueError("frac must be in (0, 1]")
    if frac >= 1.0:
        return rows.reset_index(drop=True)
    unique = rows["qkey"].drop_duplicates()
    keep = {q for q in unique if _uniform(q, seed * 1_000 + 4) < frac}
    if not keep:                       # tiny inputs: keep at least one query
        keep = {min(unique, key=lambda q: _uniform(q, seed * 1_000 + 4))}
    return rows[rows["qkey"].isin(keep)].reset_index(drop=True)


def to_datasets(rows: pd.DataFrame) -> dict:
    """Splits rows into {"pairs": (anchor, positive), "triplets": (anchor, positive, negative)}."""
    from datasets import Dataset

    has_neg = rows["negative"].notna()
    out = {}
    pairs = rows[~has_neg]
    triplets = rows[has_neg]
    if len(pairs):
        out["pairs"] = Dataset.from_dict({"anchor": pairs["anchor"].tolist(), "positive": pairs["positive"].tolist()})
    if len(triplets):
        out["triplets"] = Dataset.from_dict({
            "anchor": triplets["anchor"].tolist(),
            "positive": triplets["positive"].tolist(),
            "negative": triplets["negative"].tolist(),
        })
    if not out:
        raise ValueError("no training rows")
    return out


# ---------------------------------------------------------------------------------------------
# Training (needs torch, sentence-transformers, peft)
# ---------------------------------------------------------------------------------------------

@dataclass
class TrainSummary:
    steps: int = 0
    seconds: float = 0.0
    n_pair_rows: int = 0
    n_triplet_rows: int = 0
    final_loss: float | None = None
    extra: dict = field(default_factory=dict)


def _load_st(name_or_path, max_seq_length: int, revision: str | None = None):
    """Loads a SentenceTransformer in fp32 with the settings training and scoring both need."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extra = {"revision": revision} if revision else {}
    model = SentenceTransformer(str(name_or_path), device=device,
                                model_kwargs={"torch_dtype": torch.float32}, **extra)
    model.max_seq_length = max_seq_length
    try:
        model.tokenizer.padding_side = "left"          # last-token pooling needs left padding
    except AttributeError:
        print("warning: could not set tokenizer.padding_side; verify it manually")
    return model


def load_base_model(cfg: TrainConfig):
    """Loads the base model in fp32 (LoRA weights train in fp32, compute uses fp16 autocast)."""
    return _load_st(cfg.model, cfg.max_seq_length)


def merged_state_dict(model) -> dict | None:
    """Weights of `model` with every LoRA update added into its base layer, or None without LoRA.

    Works on the layer objects themselves, so it does not depend on how the library wraps the adapter
    (PeftModel or layers injected into the transformer). The model is not changed.
    """
    import torch
    from peft.tuners.tuners_utils import BaseTunerLayer

    layers = {name: module for name, module in model.named_modules() if isinstance(module, BaseTunerLayer)}
    if not layers:
        return None
    state = {}
    with torch.no_grad():
        for name, layer in layers.items():
            base = layer.get_base_layer()
            delta = layer.get_delta_weight(layer.active_adapters[0])
            state[f"{name}.weight"] = (base.weight + delta.to(base.weight.dtype)).detach().cpu()
            if getattr(base, "bias", None) is not None:
                state[f"{name}.bias"] = base.bias.detach().cpu()
        for key, tensor in model.state_dict().items():
            if "lora_" in key or ".base_layer." in key:
                continue                                   # replaced by the merged entries above
            state[key] = tensor.detach().cpu()
    return state


def merge_lora_into_fresh(trained, fresh) -> bool:
    """Copies the merged weights of `trained` (base plus LoRA) into `fresh`, a plain base model.

    Saving `fresh` then writes an ordinary full model that loads without any adapter handling. A
    model saved with its adapter came back with the untrained weights on the first Kaggle check
    (the LoRA B matrices were zero, so it scored like the zero-shot model); the merged copy does not
    depend on the library's adapter format.

    Returns:
        True if the weights were copied; False if `trained` has no LoRA layers (`fresh` is untouched).

    Raises:
        RuntimeError: if the merged weights do not fit `fresh` exactly (missing or unexpected keys).
    """
    state = merged_state_dict(trained)
    if state is None:
        return False
    result = fresh.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"merged weights do not fit the base model: missing {result.missing_keys[:3]}, "
                           f"unexpected {result.unexpected_keys[:3]}")
    return True


def load_trained_model(path, max_seq_length: int, revision: str | None = None):
    """Loads a model saved by `InternalLab` (the full model, with the LoRA merged into its weights).

    `path` is a local folder or a Hub repo id ('<user>/<repo>'); `revision` pins a Hub commit.
    """
    return _load_st(path, max_seq_length, revision)


def finetune(cfg: TrainConfig, rows: pd.DataFrame, model=None, work_dir="train_runs", callbacks=None):
    """Adds a LoRA adapter to `model` (or loads the base model) and trains it on `rows`.

    Returns:
        (model, TrainSummary). The model keeps the adapter attached and can be evaluated directly.
    """
    import time

    import torch
    from datasets import DatasetDict
    from peft import LoraConfig, TaskType
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    try:
        from sentence_transformers.base.sampler import BatchSamplers, MultiDatasetBatchSamplers
        from sentence_transformers.sentence_transformer.losses import (
            CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss)
    except ImportError:                                   # older layouts
        from sentence_transformers.losses import (
            CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss)
        from sentence_transformers.training_args import BatchSamplers, MultiDatasetBatchSamplers

    cfg.validate()
    model = model if model is not None else load_base_model(cfg)
    model.add_adapter(LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
    ))

    datasets = to_datasets(rows)
    if cfg.loss_mini_batch_size is None:
        loss = MultipleNegativesRankingLoss(model)
    else:
        # Same loss and gradients as the plain version over the whole batch, but the model runs on
        # chunks of `loss_mini_batch_size` texts at a time, so activations take far less memory.
        loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=cfg.loss_mini_batch_size)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(Path(work_dir) / cfg.name),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        fp16=torch.cuda.is_available(),
        batch_sampler=BatchSamplers.NO_DUPLICATES,          # no repeated query inside a batch
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL,
        prompts={"anchor": model.prompts.get("query") or ""},   # same query prompt as at inference
        seed=cfg.seed,
        save_strategy="no",
        logging_steps=25,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=DatasetDict(datasets) if len(datasets) > 1 else next(iter(datasets.values())),
        loss={name: loss for name in datasets} if len(datasets) > 1 else loss,
        callbacks=callbacks,
    )
    started = time.time()
    result = trainer.train()
    summary = TrainSummary(
        steps=int(result.global_step),
        seconds=round(time.time() - started, 1),
        n_pair_rows=len(datasets["pairs"]) if "pairs" in datasets else 0,
        n_triplet_rows=len(datasets["triplets"]) if "triplets" in datasets else 0,
        final_loss=float(result.training_loss) if result.training_loss is not None else None,
    )
    return model, summary
