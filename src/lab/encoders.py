"""Text encoders used by the Lab.

An encoder is any object with `encode(texts: list[str], is_query: bool) -> np.ndarray`
returning L2-normalized float32 vectors of shape (n, dim). The Lab only depends on this
interface, so a zero-shot model, a fine-tuned checkpoint and a test fake all plug in alike.
"""

from __future__ import annotations

import numpy as np


class SentenceTransformerEncoder:
    """sentence-transformers wrapper (fp16 on GPU). Needs `pip install sentence-transformers`."""

    def __init__(self, model: str, max_seq_length: int = 128, batch_size: int = 128,
                 padding_side: str = "left", show_progress: bool = False):
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading {model} on {device}")
        self.model = SentenceTransformer(
            model, device=device, model_kwargs={"torch_dtype": dtype},
            tokenizer_kwargs={"padding_side": padding_side})
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        # Off by default: the lab prints its own progress, and a nested bar per encode call buries
        # it. Turn it on to watch a single slow encode.
        self.show_progress = show_progress

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        kwargs = {}
        if is_query and "query" in (getattr(self.model, "prompts", None) or {}):
            kwargs["prompt_name"] = "query"  # e.g. Qwen3-Embedding defines a query instruction
        emb = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                show_progress_bar=self.show_progress, **kwargs)
        return np.asarray(emb, dtype=np.float32)


class LoadedModelEncoder:
    """Wraps an already-loaded SentenceTransformer (e.g. one that is being fine-tuned).

    Uses fp16 autocast on GPU for both the baseline and the fine-tuned model, so the two are scored
    with identical numerics.
    """

    def __init__(self, model, batch_size: int = 128, show_progress: bool = False):
        self.model = model
        self.batch_size = batch_size
        self.show_progress = show_progress

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        import torch

        kwargs = {}
        if is_query and "query" in (getattr(self.model, "prompts", None) or {}):
            kwargs["prompt_name"] = "query"
        use_cuda = torch.cuda.is_available()
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda), torch.no_grad():
            emb = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=self.show_progress, **kwargs)
        return np.asarray(emb, dtype=np.float32)


def default_encoder_factory(cfg) -> SentenceTransformerEncoder:
    """Builds the real encoder for an ExperimentConfig."""
    return SentenceTransformerEncoder(
        cfg.model, cfg.max_seq_length, cfg.batch_size, cfg.padding_side)
