"""Device helpers so the same code runs on CUDA, Apple Silicon (MPS) and CPU."""
from __future__ import annotations

import contextlib

import torch


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    """bf16 autocast on CUDA GPUs with native bf16 (Ampere+); full fp32 elsewhere (pre-Ampere GPUs
    such as the T4 only emulate bf16, and MPS bf16 autocast is still patchy)."""
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()
