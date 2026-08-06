# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SUMMARY_PATH_ENV = "PINNACLE_SUMMARY_PATH"


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "1" if default else "0").strip().lower()
    return raw not in {"0", "false", "no", "off", ""}


def configure_runtime_caches(example_dir: str | Path) -> Path:
    root = Path(example_dir).resolve() / ".runtime_cache"
    mpl_dir = root / "mpl"
    xdg_dir = root / "xdg"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    xdg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_dir))
    return root


def select_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def count_parameters(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def validate_opt_schedule(env_name: str, schedule: str, allowed: set[str]) -> str:
    value = schedule.strip().lower()
    if value not in allowed:
        opts = ", ".join(sorted(repr(item) for item in allowed))
        raise ValueError(f"Unsupported {env_name}={schedule!r}; expected one of {opts}.")
    return value


def mean_square_residual(r: torch.Tensor) -> torch.Tensor:
    flat = r.reshape(-1)
    if torch.is_complex(flat):
        return (flat.real.square() + flat.imag.square()).mean()
    return flat.square().mean()


def adam_objective(
    residual_module,
    *,
    device: torch.device,
    dtype: torch.dtype,
    epoch: int,
) -> torch.Tensor:
    total = torch.zeros((), device=device, dtype=dtype)
    for provider in residual_module.providers:
        if hasattr(provider, "prepare_epoch"):
            provider.prepare_epoch(epoch, device=device)
        cache = provider.build_cache((None, None))
        residual = provider.residuals(cache, None, track_grad=True)
        total = total + float(getattr(residual_module, "weight", 1.0)) * mean_square_residual(residual)
    return total


def run_adam_phase(
    residual_module,
    params,
    *,
    device: torch.device,
    dtype: torch.dtype,
    epochs: int,
    lr: float,
    weight_decay: float,
    print_every: int,
    log_prefix: str,
    optimizer_state: dict[str, Any] | None = None,
    epoch_offset: int = 0,
    return_optimizer_state: bool = False,
):
    if int(epochs) <= 0:
        if return_optimizer_state:
            return None, 0.0, None
        return None, 0.0
    optimizer = torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    if optimizer_state is not None:
        optimizer.load_state_dict(copy.deepcopy(optimizer_state))
    last_loss: float | None = None
    t0 = time.perf_counter()
    for phase_epoch in range(int(epochs)):
        epoch = int(epoch_offset) + phase_epoch
        optimizer.zero_grad(set_to_none=True)
        loss = adam_objective(residual_module, device=device, dtype=dtype, epoch=epoch)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().item())
        if phase_epoch % max(1, int(print_every)) == 0:
            print(f"[{log_prefix}] {epoch:5d}  loss = {last_loss:.3e}")
    elapsed = time.perf_counter() - t0
    if return_optimizer_state:
        return last_loss, elapsed, copy.deepcopy(optimizer.state_dict())
    return last_loss, elapsed


def clone_module_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}


def clone_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch_cpu": torch.random.get_rng_state().clone(),
        "numpy": np.random.get_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = [item.clone() for item in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    torch.random.set_rng_state(state["torch_cpu"])
    np.random.set_state(state["numpy"])
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.device):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return obj.item()
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def resolve_summary_path(path: str | Path) -> Path:
    override = os.environ.get(SUMMARY_PATH_ENV, "").strip()
    target = Path(override) if override else Path(path)
    return target.expanduser().resolve()


def write_summary(path: str | Path, payload: dict[str, Any]) -> Path:
    out_path = resolve_summary_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(_to_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path
