"""Runtime preparation for GPU notebooks (Kaggle). Call `prepare_runtime()` first, before torch.

It fixes two problems seen on Kaggle's T4 x2 image:
    1. With two GPUs the trainer wraps the model in DataParallel, which breaks sentence-transformers
       training ("TypeError: 'int' object is not iterable"). Using one GPU avoids it.
    2. The preinstalled `torchao` is older than the version `peft` requires, and peft raises
       ImportError on the first LoRA layer. The package is not used here, so it is removed.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import metadata

MIN_TORCHAO = (0, 16, 0)


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def torchao_is_too_old(installed: str | None, minimum: tuple[int, ...] = MIN_TORCHAO) -> bool:
    """True when torchao is installed and older than `minimum` (None means not installed)."""
    return installed is not None and _version_tuple(installed) < minimum


def prepare_runtime(single_gpu: bool = True, fix_torchao: bool = True) -> dict:
    """Applies the two fixes above and returns what it did (for the notebook output).

    Call it before importing torch-based code. If CUDA is already initialised in this process,
    the single-GPU setting cannot take effect and a warning says to restart the session.
    """
    done = {}
    if single_gpu:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            print("warning: CUDA is already initialised; restart the session and call "
                  "prepare_runtime() first so that only one GPU is used.")
            done["single_gpu"] = False
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("KERO_GPU", "0")   # KERO_GPU picks the card
            done["single_gpu"] = True
    if fix_torchao:
        try:
            installed = metadata.version("torchao")
        except metadata.PackageNotFoundError:
            installed = None
        if torchao_is_too_old(installed):
            result = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                                    capture_output=True, text=True)
            done["torchao_removed"] = result.returncode == 0
            print(f"torchao {installed} removed (exit code {result.returncode})")
        else:
            done["torchao_removed"] = False
    return done


def gpu_memory_gib() -> tuple[float, float] | None:
    """(currently allocated, peak allocated) GPU memory in GiB, or None without a GPU."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    gib = 1024 ** 3
    return torch.cuda.memory_allocated() / gib, torch.cuda.max_memory_allocated() / gib


def reset_gpu_peak() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
