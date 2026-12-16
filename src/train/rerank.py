"""Cross-encoder reranker (kero-rerank): LoRA fine-tuning of Qwen3-Reranker on the internal Train split.

Qwen3-Reranker is a causal LM that answers "yes" or "no" to "does this Document meet the Query?".
The relevance score of a (query, product) pair is logit("yes") - logit("no") at the last position,
following the official model card.

Training data (no benchmark data is used):
    - positives: (query, positive product) pairs of the internal Train split
    - negatives per query: the dataset's own hard negatives, plus negatives mined with the dense
      model (kero-embed) from the Train product pool, excluding that query's known positives
    - Train queries that also occur in the benchmark (after preprocessing) are dropped (leakage)

Loss: listwise softmax cross-entropy over one group = 1 positive + `n_negatives` negatives,
the positive at index 0.

Heavy imports (torch, transformers, peft) happen inside the functions, so the data helpers can be
tested without a GPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_INSTRUCTION = "Given an Arabic e-commerce search query, judge whether the product matches the query"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
          "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
HASH_IGNORED = ("name", "notes", "push_to_hub", "hub_repo")


@dataclass(frozen=True)
class RerankConfig:
    name: str
    model: str = "Qwen/Qwen3-Reranker-0.6B"
    instruction: str = DEFAULT_INSTRUCTION
    sample_frac: float = 0.05            # share of Train QUERIES used
    seed: int = 42
    n_negatives: int = 7                 # per group: 1 positive + n_negatives
    mined_depth: int = 30                # dense top-k searched in the Train pool for mined negatives
    max_dataset_negatives: int = 2       # at most this many of the dataset's own hard negatives per group
    epochs: int = 1
    groups_per_step: int = 4             # groups in one forward pass
    grad_accum: int = 4                  # effective batch = groups_per_step * grad_accum groups
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_length: int = 192                # tokens per (prompt + query + product) sequence
    score_batch_size: int = 128          # pairs per forward pass when scoring
    rerank_depth: int = 50               # hybrid candidates passed to the reranker
    push_to_hub: bool = False
    hub_repo: str = ""
    notes: str = ""

    def validate(self) -> None:
        if not self.name:
            raise ValueError("name is required")
        if not 0.0 < self.sample_frac <= 1.0:
            raise ValueError(f"sample_frac must be in (0, 1], got {self.sample_frac}")
        for f in ("n_negatives", "mined_depth", "epochs", "groups_per_step", "grad_accum",
                  "lora_r", "lora_alpha", "max_length", "score_batch_size", "rerank_depth"):
            if getattr(self, f) < 1:
                raise ValueError(f"{f} must be >= 1")
        if self.max_dataset_negatives < 0 or self.max_dataset_negatives > self.n_negatives:
            raise ValueError("max_dataset_negatives must be in [0, n_negatives]")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        d = {k: v for k, v in self.to_dict().items() if k not in HASH_IGNORED}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def replace(self, **changes) -> "RerankConfig":
        cfg = replace(self, **changes)
        cfg.validate()
        return cfg


def load_rerank_config(path) -> RerankConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = RerankConfig(**raw)
    cfg.validate()
    return cfg


# ---------------------------------------------------------------------------------------------
# Data (pure pandas / numpy)
# ---------------------------------------------------------------------------------------------

def train_query_table(train: pd.DataFrame, exclude_qkeys: set | None = None) -> pd.DataFrame:
    """One row per Train query: text, its positive product keys/names and dataset hard negatives.

    Args:
        train: rows of the internal split frame with split == "train".
        exclude_qkeys: query keys to drop (e.g. Train queries that also occur in the benchmark).
    """
    required = {"user_query", "positive_product_name", "negative_product_name", "qkey", "pkey", "nkey"}
    missing = required - set(train.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    rows = train if not exclude_qkeys else train[~train["qkey"].isin(exclude_qkeys)]
    out = []
    for qkey, g in rows.groupby("qkey", sort=True):
        pos = dict(zip(g["pkey"], g["positive_product_name"].astype(str)))
        neg = {k: str(v) for k, v in zip(g["nkey"], g["negative_product_name"]) if k and k not in pos}
        out.append({"qkey": qkey, "query": str(g["user_query"].iloc[0]),
                    "pos_keys": list(pos), "pos_names": list(pos.values()),
                    "neg_keys": list(neg), "neg_names": list(neg.values())})
    return pd.DataFrame(out)


def product_pool(train: pd.DataFrame) -> pd.DataFrame:
    """Unique Train products (positives and negatives) as (pkey, name)."""
    a = train[["pkey", "positive_product_name"]].rename(columns={"positive_product_name": "name"})
    b = train.loc[train["nkey"] != "", ["nkey", "negative_product_name"]].rename(
        columns={"nkey": "pkey", "negative_product_name": "name"})
    pool = pd.concat([a, b]).dropna().drop_duplicates("pkey").reset_index(drop=True)
    pool["name"] = pool["name"].astype(str)
    return pool


def build_groups(queries: pd.DataFrame, pool: pd.DataFrame, mined_rows: np.ndarray | None,
                 n_negatives: int, max_dataset_negatives: int, seed: int = 42) -> list[dict]:
    """Builds training groups {"query", "docs"} with the positive first, then n_negatives negatives.

    One group per (query, positive). Negatives: up to max_dataset_negatives of the dataset's hard
    negatives, then mined negatives (pool rows from `mined_rows[i]`, best first) that are not a
    positive of the query, then random pool products to fill. Deterministic for a given seed.
    """
    rng = random.Random(seed)
    pool_keys = pool["pkey"].tolist()
    pool_names = pool["name"].tolist()
    groups = []
    for i, q in enumerate(queries.itertuples(index=False)):
        positives = set(q.pos_keys)
        for pkey, pname in zip(q.pos_keys, q.pos_names):
            chosen, seen = [], set(positives)
            data_negs = list(zip(q.neg_keys, q.neg_names))
            rng.shuffle(data_negs)
            for k, name in data_negs[:max_dataset_negatives]:
                if k not in seen:
                    chosen.append(name); seen.add(k)
            if mined_rows is not None:
                for r in mined_rows[i]:
                    if len(chosen) >= n_negatives:
                        break
                    k = pool_keys[r]
                    if k not in seen:
                        chosen.append(pool_names[r]); seen.add(k)
            while len(chosen) < n_negatives and len(seen) < len(pool_keys):
                r = rng.randrange(len(pool_keys))
                if pool_keys[r] not in seen:
                    chosen.append(pool_names[r]); seen.add(pool_keys[r])
            if len(chosen) == n_negatives:
                groups.append({"query": q.query, "docs": [pname] + chosen})
    rng.shuffle(groups)
    return groups


def format_pair(query: str, doc: str, instruction: str = DEFAULT_INSTRUCTION) -> str:
    return f"{PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}{SUFFIX}"


# ---------------------------------------------------------------------------------------------
# Model (needs torch, transformers, peft)
# ---------------------------------------------------------------------------------------------

class Reranker:
    """Scores (query, document) pairs with a Qwen3-Reranker (optionally with a LoRA adapter)."""

    def __init__(self, model_name: str, adapter: str | None = None, max_length: int = 192,
                 instruction: str = DEFAULT_INSTRUCTION, device: str | None = None, dtype=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).to(self.device)
        self.model.eval()
        self.max_length = max_length
        self.instruction = instruction
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")

    def _batch(self, texts: list[str]):
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def logits(self, model, texts: list[str]):
        """yes-minus-no logit at the last position, one value per text (keeps the graph)."""
        # logits_to_keep=1 computes the vocabulary projection only at the last position; without it a batch
        # of 256 x 192 tokens x 151k vocabulary needs about 15 GB and runs out of memory on a 24 GB GPU.
        out = model(**self._batch(texts), logits_to_keep=1).logits[:, -1, :]
        return (out[:, self.yes_id] - out[:, self.no_id]).float()

    def score(self, pairs: list[tuple[str, str]], batch_size: int = 128) -> np.ndarray:
        texts = [format_pair(q, d, self.instruction) for q, d in pairs]
        order = np.argsort([len(t) for t in texts])      # length-sorted batches waste less padding
        scores = np.empty(len(texts), dtype=np.float32)
        with self.torch.inference_mode():
            for s in range(0, len(texts), batch_size):
                idx = order[s:s + batch_size]
                scores[idx] = self.logits(self.model, [texts[i] for i in idx]).cpu().numpy()
        return scores

    def score_candidates(self, query_texts: list[str], candidates: list[list[tuple[str, str]]],
                         batch_size: int = 128, log_every: int = 2000) -> list[list[float]]:
        """Scores every candidate; the result has the same shape and order as `candidates`.

        candidates[i] = [(item_id, product_text), ...]
        """
        pairs, owner = [], []
        for i, (q, cands) in enumerate(zip(query_texts, candidates)):
            for j, (_, text) in enumerate(cands):
                pairs.append((q, text)); owner.append((i, j))
        t0 = time.time()
        scores = np.empty(len(pairs), dtype=np.float32)
        chunk = batch_size * 50
        for s in range(0, len(pairs), chunk):
            scores[s:s + chunk] = self.score(pairs[s:s + chunk], batch_size)
            done = min(s + chunk, len(pairs))
            print(f"[rerank] {done:,}/{len(pairs):,} pairs | {(time.time() - t0) / 60:.1f} min", flush=True)
        out = [[0.0] * len(c) for c in candidates]
        for (i, j), sc in zip(owner, scores):
            out[i][j] = float(sc)
        return out

    def rerank(self, query_texts: list[str], candidates: list[list[tuple[str, str]]],
               batch_size: int = 128, log_every: int = 2000) -> list[list[str]]:
        """candidates[i] = [(item_id, product_text), ...]; returns item ids by reranker score."""
        scores = self.score_candidates(query_texts, candidates, batch_size, log_every)
        return [[item for _, item in sorted(((sc, c[0]) for sc, c in zip(sc_row, cands)),
                                            key=lambda x: (-x[0], x[1]))]
                for sc_row, cands in zip(scores, candidates)]


def pad_groups(flat, sizes: list[int]):
    """Splits one flat logit vector into groups (positive first) padded with -inf to the longest group.

    -inf padding gives zero probability in the softmax, so groups of different sizes share one
    cross-entropy call; with equal sizes this is the same as a plain reshape.
    """
    import torch
    width = max(sizes)
    out = flat.new_full((len(sizes), width), float("-inf"))
    start = 0
    for r, n in enumerate(sizes):
        out[r, :n] = flat[start:start + n]
        start += n
    return out


def train_reranker(cfg: RerankConfig, groups: list[dict], out_dir, on_step=None) -> tuple[Reranker, dict]:
    """LoRA fine-tuning with listwise softmax cross-entropy (positive at index 0).

    on_step: optional callable(step, total, loss, rr, model) run after every optimizer step, e.g. for live
    Dev evaluation, checkpoints and log uploads. It must leave the model in train mode.
    """
    import torch
    from peft import LoraConfig, get_peft_model

    rr = Reranker(cfg.model, max_length=cfg.max_length, instruction=cfg.instruction, dtype=torch.float32)
    torch.manual_seed(cfg.seed)
    model = get_peft_model(rr.model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(TARGET_MODULES), task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate)
    steps_per_epoch = math.ceil(len(groups) / (cfg.groups_per_step * cfg.grad_accum))
    total = max(1, steps_per_epoch * cfg.epochs)
    warm = int(cfg.warmup_ratio * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = rr.device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    sizes = [len(g["docs"]) for g in groups]
    if min(sizes) < 2:
        raise ValueError("every group needs a positive and at least one negative")
    print(f"[train] {len(groups):,} groups | {total:,} optimizer steps | group size {min(sizes)}..{max(sizes)} "
          f"(mean {np.mean(sizes):.1f})", flush=True)

    t0, step, losses, history = time.time(), 0, [], []
    # Numerical guards (a 25% run once turned NaN at step ~1150 and stayed NaN; fp16 autocast can overflow).
    # They never change a healthy run: a micro-batch with a non-finite loss is skipped, and if the trainable
    # weights ever become non-finite they are restored from the last good snapshot (taken every SNAPSHOT_EVERY steps).
    SNAPSHOT_EVERY, MAX_BAD_IN_ROW = 100, 20
    snapshot = {"step": 0, "params": [p.detach().cpu().clone() for p in params]}
    n_skipped, bad_in_row, n_restores = 0, 0, 0

    def weights_finite():
        return all(bool(torch.isfinite(p).all()) for p in params)

    def restore_snapshot():
        with torch.no_grad():
            for p, saved in zip(params, snapshot["params"]):
                p.copy_(saved.to(p.device))
        opt.state.clear()
        opt.zero_grad(set_to_none=True)

    for epoch in range(cfg.epochs):
        rng = random.Random(cfg.seed + epoch)
        order = list(range(len(groups)))
        rng.shuffle(order)
        micro = [order[s:s + cfg.groups_per_step] for s in range(0, len(order), cfg.groups_per_step)]
        valid_in_window = 0
        for m, idx in enumerate(micro):
            texts = [format_pair(groups[i]["query"], d, cfg.instruction) for i in idx for d in groups[i]["docs"]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                flat = rr.logits(model, texts)
            logits = pad_groups(flat, [len(groups[i]["docs"]) for i in idx])
            target = torch.zeros(len(idx), dtype=torch.long, device=logits.device)
            loss = torch.nn.functional.cross_entropy(logits, target) / cfg.grad_accum
            boundary = (m + 1) % cfg.grad_accum == 0 or m == len(micro) - 1
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                losses.append(loss.item() * cfg.grad_accum)
                valid_in_window += 1
                bad_in_row = 0
            else:
                n_skipped += 1
                bad_in_row += 1
                if n_skipped <= 5 or bad_in_row == MAX_BAD_IN_ROW:
                    print(f"[train] non-finite loss at step {step}, micro-batch {m}: skipped "
                          f"(total skipped {n_skipped}, in a row {bad_in_row}, loss scale {scaler.get_scale():.1f}, "
                          f"max |logit| {float(torch.nan_to_num(logits.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max()):.1f}, "
                          f"max text length {max(len(t) for t in texts)})", flush=True)
                if bad_in_row >= MAX_BAD_IN_ROW:
                    restore_snapshot()
                    n_restores += 1
                    bad_in_row, valid_in_window = 0, 0
                    print(f"[train] {MAX_BAD_IN_ROW} non-finite micro-batches in a row: restored weights from step "
                          f"{snapshot['step']} (restore #{n_restores})", flush=True)
                    if n_restores > 5:
                        raise RuntimeError("training keeps producing non-finite losses after 5 restores")
            if boundary:
                if valid_in_window:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True); sched.step()
                valid_in_window = 0
                step += 1
                if step % SNAPSHOT_EVERY == 0:
                    if weights_finite():
                        snapshot = {"step": step, "params": [p.detach().cpu().clone() for p in params]}
                    else:
                        restore_snapshot()
                        n_restores += 1
                        print(f"[train] non-finite weights at step {step}: restored from step {snapshot['step']} "
                              f"(restore #{n_restores})", flush=True)
                        if n_restores > 5:
                            raise RuntimeError("weights keep turning non-finite after 5 restores")
                if on_step is not None:
                    on_step(step, total, float(np.mean(losses[-100:])) if losses else float("nan"), rr, model)
                if step % 25 == 0 or step == total:
                    recent = float(np.mean(losses[-100:])) if losses else float("nan")
                    history.append({"step": step, "loss": recent})
                    print(f"[train] step {step}/{total} | loss {recent:.4f} | skipped {n_skipped} | restores {n_restores} | "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)

    if not weights_finite():
        raise RuntimeError("final trainable weights are non-finite")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir / "adapter")
    rr.tok.save_pretrained(out_dir / "adapter")
    model.eval()
    model.half() if use_amp else None
    rr.model = model
    summary = {"steps": step, "seconds": round(time.time() - t0, 1), "n_groups": len(groups),
               "final_loss": float(np.mean(losses[-100:])) if losses else None,
               "skipped_microbatches": n_skipped, "weight_restores": n_restores, "history": history}
    return rr, summary
