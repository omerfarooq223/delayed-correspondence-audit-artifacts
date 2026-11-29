"""Explicit random-state controls for future experiments."""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy's global RNG, and Torch; configure deterministic operations.

    Call before creating tensors or initializing CUDA. Independent NumPy Generators
    need their own seed. PYTHONHASHSEED must be set before launching Python.
    Deterministic mode may reject unsupported operations, including on accelerators.
    Reproducibility across devices or PyTorch releases is not guaranteed.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
