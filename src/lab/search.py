"""Dense search: top-k product indices per query (cosine == dot product on unit vectors)."""

from __future__ import annotations

import numpy as np


def search(q_emb: np.ndarray, d_emb: np.ndarray, k: int = 50, chunk: int = 1024) -> np.ndarray:
    """Returns an int array (n_queries, k) of product row indices, best first.

    Uses torch (GPU when available) if installed, otherwise numpy. Embeddings must be
    L2-normalized by the encoder.
    """
    k = min(k, len(d_emb))
    try:
        import torch
    except ImportError:
        torch = None

    out = []
    if torch is None:
        for s in range(0, len(q_emb), chunk):
            sims = q_emb[s:s + chunk] @ d_emb.T
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1, kind="stable")
            out.append(np.take_along_axis(part, order, axis=1))
        return np.vstack(out)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    docs = torch.from_numpy(np.ascontiguousarray(d_emb)).float().to(device)
    for s in range(0, len(q_emb), chunk):
        q = torch.from_numpy(np.ascontiguousarray(q_emb[s:s + chunk])).float().to(device)
        out.append((q @ docs.T).topk(k, dim=1).indices.cpu().numpy())
    return np.vstack(out)
