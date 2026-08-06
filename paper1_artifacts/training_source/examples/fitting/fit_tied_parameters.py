# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Exact parameter tying with range-space constraints.

This example demonstrates the convenience API:

    lm.tie_parameters(pairs=[(i, j)], method="range_space")

which enforces p[i] == p[j] as a hard equality constraint at each LM step.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment

# -----------------------------
# Configuration
# -----------------------------
N_TRAIN = 256
N_VAL = 128
EPOCHS_LM = 40
TARGET_VAL_MSE = 1.0e-8

# This value yields a stable tied fit across CPU/GPU in this minimal example.
TRUE_TIED_SLOPE = 1.1500196078431372


class DuplicatedSlopeModel(torch.nn.Module):
    """
    Redundant parameterization:
        y = (s_left + s_right) * x

    We will enforce s_left == s_right exactly with a range-space tie constraint.
    """

    def __init__(self, device: torch.device):
        super().__init__()
        # Intentionally distinct initial values so the tie has work to do.
        self.s_left = torch.nn.Parameter(torch.tensor([0.30], device=device, dtype=dtype))
        self.s_right = torch.nn.Parameter(torch.tensor([2.00], device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.s_left + self.s_right) * x


def make_loader(n_points: int, *, x_lo: float, x_hi: float, device: torch.device) -> DataLoader:
    x = torch.linspace(x_lo, x_hi, n_points, device=device, dtype=dtype).unsqueeze(1)
    y = (2.0 * TRUE_TIED_SLOPE) * x
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=len(ds), shuffle=False, drop_last=False)


def evaluate_mse(model: torch.nn.Module, loader: DataLoader) -> float:
    with torch.no_grad():
        x, y = next(iter(loader))
        pred = model(x)
        return float(torch.mean((pred - y) ** 2).item())


def build_named_param_indices(named_params: List[Tuple[str, torch.nn.Parameter]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    cursor = 0
    for name, p in named_params:
        n = int(p.numel())
        out[name] = list(range(cursor, cursor + n))
        cursor += n
    return out


def _to_float(v) -> float:
    if isinstance(v, (float, int)):
        return float(v)
    if torch.is_tensor(v):
        return float(v.detach().item())
    return float(v)


def main() -> None:
    initialize_environment(seed=42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    train_loader = make_loader(N_TRAIN, x_lo=-1.0, x_hi=1.0, device=device)
    val_loader = make_loader(N_VAL, x_lo=-1.25, x_hi=1.25, device=device)

    model = DuplicatedSlopeModel(device=device).to(device=device, dtype=dtype)
    provider = nestynet.adaptors.AutogradAdaptor(model)
    params = list(model.parameters())

    def train_factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=train_loader,
            device=device,
        )

    def val_factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=val_loader,
            device=device,
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        lam0=100.0,
        chisq_tol=1.0e-12,
        iter_info=10,
        max_iter=EPOCHS_LM,
        verbose=False,
        log_to_console=False,
    )

    lm = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [train_factory],
        residual_module_factories_val=[val_factory],
        cfg=cfg,
    )

    # Global flat indices in the same order as `params`.
    named_params = list(model.named_parameters())
    idx = build_named_param_indices(named_params)
    i_left = idx["s_left"][0]
    i_right = idx["s_right"][0]

    # Exact tie: s_left - s_right = 0, solved with the range-space constrained LM step.
    lm.tie_parameters(
        pairs=[(i_left, i_right)],
        method="range_space",
        tol=1.0e-12,
    )

    print("\nTraining with exact tie constraint s_left == s_right ...")
    for epoch in range(EPOCHS_LM + 1):
        loss_tr, _ = lm.step()
        if epoch % 10 == 0:
            mse_val = evaluate_mse(model, val_loader)
            tie_violation = abs(float(model.s_left.item()) - float(model.s_right.item()))
            print(
                f"  epoch={epoch:3d} "
                f"train={_to_float(loss_tr):.6e} "
                f"val_mse={mse_val:.6e} "
                f"tie|left-right|={tie_violation:.3e} "
                f"lam={_to_float(lm.state['lam']):.3e}"
            )
            if epoch >= 10 and mse_val <= TARGET_VAL_MSE:
                print(
                    f"Early stop: reached target validation MSE "
                    f"({mse_val:.6e} <= {TARGET_VAL_MSE:.6e})."
                )
                break
        if lm.state.get("halt", False):
            print(f"Training halted at epoch {epoch + 1}")
            break

    s_left = float(model.s_left.item())
    s_right = float(model.s_right.item())
    tied_s = 0.5 * (s_left + s_right)
    tie_violation = abs(s_left - s_right)
    mse_val = evaluate_mse(model, val_loader)

    print("\nRecovered parameters:")
    print(f"  s_left  = {s_left: .10f}")
    print(f"  s_right = {s_right: .10f}")
    print(f"  tied s  = {tied_s: .10f} (target {TRUE_TIED_SLOPE: .10f})")
    print(f"  tie violation |left-right| = {tie_violation:.3e}")
    print(f"  validation MSE = {mse_val:.6e}")

    # Lightweight checks so this can act as a regression example.
    if tie_violation > 1.0e-12:
        raise RuntimeError(f"Tie constraint violated: |left-right|={tie_violation:.3e}")
    if mse_val > 1.0e-7:
        raise RuntimeError(f"Fit quality too poor: validation MSE={mse_val:.6e}")

    print("\nSuccess: exact range-space tie constraint enforced s_left == s_right.")


if __name__ == "__main__":
    main()
