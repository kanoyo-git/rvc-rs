"""Atomic and resumable checkpoint serialization helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def atomic_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_training(path: Path, *, step: int, signature: dict, modules: dict, optimizers: dict, ema, margin: float | None, reason: str | None) -> None:
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    atomic_save(
        {
            "step": step,
            "signature": signature,
            "modules": {k: v.state_dict() for k, v in modules.items()},
            "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
            "ema": ema.shadow,
            "margin": margin,
            "stop_reason": reason,
            "python_rng": random.getstate(),
            "numpy_rng": (algorithm, keys.tolist(), pos, has_gauss, cached),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        },
        path,
    )


def restore_training(path: Path, *, signature: dict, modules: dict, optimizers: dict, ema) -> tuple[int, float | None]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("signature") != signature:
        raise ValueError("Resume requires matching training config, data, and schedule")
    for name, module in modules.items():
        module.load_state_dict(state["modules"][name], strict=True)
    for name, opt in optimizers.items():
        opt.load_state_dict(state["optimizers"][name])
    for name, shadow in ema.shadow.items():
        for k, tensor in shadow.items():
            tensor.copy_(state["ema"][name][k])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda_rng"])
    return int(state["step"]), state["margin"]
