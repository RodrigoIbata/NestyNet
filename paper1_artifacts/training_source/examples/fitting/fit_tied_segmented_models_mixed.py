# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Exact mixed parameter tying across two segmented models.

This example fits two independent segmented models and applies hard cross-model
ties on two parameter families at once:

    model1.base_model.a_fit[i] == model2.base_model.a_fit[i]
    model1.base_model.K_fit[j] == model2.base_model.K_fit[j]

Ties are enforced with range-space linear constraints via:

    lm_optimizer.tie_parameters(..., method="range_space")
"""

from __future__ import annotations

import copy
import os
import sys
from typing import Dict, Iterable, List, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment

# -----------------------------
# Configuration
# -----------------------------
MODEL_BASE = "G_Model"
NX = 1
NY = 1
NUM_SEGMENTS = 4
MODEL_SCALE = 0.1

N_TRAIN = 256
N_VAL = 128
EPOCHS_LM = 30
N_SHARED_A = 2
N_SHARED_K = 2
TIE_TOL = 1.0e-10


def build_named_index_map(named_groups: Iterable[Tuple[str, List[Tuple[str, torch.nn.Parameter]]]]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    cursor = 0
    for prefix, named_params in named_groups:
        for name, p in named_params:
            n = int(p.numel())
            out[f"{prefix}.{name}"] = list(range(cursor, cursor + n))
            cursor += n
    return out


def make_factory(provider: torch.nn.Module, dataloader: DataLoader, device: torch.device):
    def _factory(_opt):
        return nestynet.optimizer.ResidualsModule(
            providers=[provider],
            dataloader=dataloader,
            device=device,
        )

    return _factory


def build_model(device: torch.device) -> torch.nn.Module:
    return nestynet.nets.NestyNet_Model(
        MODEL_BASE,
        NY,
        NX,
        NUM_SEGMENTS,
        MODEL_SCALE,
        dtype,
        device,
    ).to(device=device, dtype=dtype)


def build_dataloader(x: torch.Tensor, y: torch.Tensor) -> DataLoader:
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=len(ds), shuffle=False, drop_last=False)


def mean_validation_mse(model1: torch.nn.Module, model2: torch.nn.Module, x1: torch.Tensor, y1: torch.Tensor, x2: torch.Tensor, y2: torch.Tensor) -> float:
    with torch.no_grad():
        mse1 = torch.mean((model1(x1) - y1) ** 2)
        mse2 = torch.mean((model2(x2) - y2) ** 2)
        return float(0.5 * (mse1 + mse2).item())


def max_tie_violation(t1: torch.Tensor, t2: torch.Tensor, n_shared: int) -> float:
    with torch.no_grad():
        return float(torch.max(torch.abs(t1[:n_shared] - t2[:n_shared])).item())


def main() -> None:
    initialize_environment(seed=42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    # Ground-truth segmented models. We enforce shared truth on selected a_fit and
    # K_fit entries across both models.
    true_model1 = build_model(device=device)
    true_model2 = build_model(device=device)
    shared_a_truth = torch.tensor([0.55, -0.35], device=device, dtype=dtype)
    shared_k_truth = torch.tensor([0.20, -0.15], device=device, dtype=dtype)
    with torch.no_grad():
        true_model1.base_model.a_fit.reshape(-1)[:N_SHARED_A] = shared_a_truth
        true_model2.base_model.a_fit.reshape(-1)[:N_SHARED_A] = shared_a_truth
        true_model1.base_model.K_fit.reshape(-1)[:N_SHARED_K] = shared_k_truth
        true_model2.base_model.K_fit.reshape(-1)[:N_SHARED_K] = shared_k_truth

    # Two independent datasets with different x-ranges.
    x1_train = torch.linspace(-2.0, 1.5, N_TRAIN, device=device, dtype=dtype).unsqueeze(1)
    x2_train = torch.linspace(-1.2, 2.2, N_TRAIN, device=device, dtype=dtype).unsqueeze(1)
    x1_val = torch.linspace(-2.3, 1.7, N_VAL, device=device, dtype=dtype).unsqueeze(1)
    x2_val = torch.linspace(-1.4, 2.4, N_VAL, device=device, dtype=dtype).unsqueeze(1)
    with torch.no_grad():
        y1_train = true_model1(x1_train)
        y2_train = true_model2(x2_train)
        y1_val = true_model1(x1_val)
        y2_val = true_model2(x2_val)

    # Trainable models start close to truth, but we intentionally break the future ties
    # in both families.
    model1 = copy.deepcopy(true_model1)
    model2 = copy.deepcopy(true_model2)
    with torch.no_grad():
        model1.base_model.a_fit.reshape(-1)[:N_SHARED_A] += torch.tensor([+0.20, -0.10], device=device, dtype=dtype)
        model2.base_model.a_fit.reshape(-1)[:N_SHARED_A] += torch.tensor([-0.25, +0.15], device=device, dtype=dtype)
        model1.base_model.K_fit.reshape(-1)[:N_SHARED_K] += torch.tensor([+0.12, -0.07], device=device, dtype=dtype)
        model2.base_model.K_fit.reshape(-1)[:N_SHARED_K] += torch.tensor([-0.10, +0.09], device=device, dtype=dtype)

    seg1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(NUM_SEGMENTS, device=device),
        block_size_target=None,
        shuffle_parameters=False,
    )
    seg2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(NUM_SEGMENTS, device=device),
        block_size_target=None,
        shuffle_parameters=False,
    )

    params = list(model1.parameters()) + list(model2.parameters())
    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        lam0=10.0,
        chisq_tol=1.0e-12,
        iter_info=10,
        max_iter=EPOCHS_LM,
        verbose=False,
        log_to_console=False,
        # Keep the constrained step as the only update path in this demo.
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_quadratic_extrapolation=False,
    )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [
            make_factory(seg1, build_dataloader(x1_train, y1_train), device),
            make_factory(seg2, build_dataloader(x2_train, y2_train), device),
        ],
        residual_module_factories_val=[
            make_factory(seg1, build_dataloader(x1_val, y1_val), device),
            make_factory(seg2, build_dataloader(x2_val, y2_val), device),
        ],
        cfg=cfg,
    )

    named_groups = [
        ("model1", list(model1.named_parameters())),
        ("model2", list(model2.named_parameters())),
    ]
    idx = build_named_index_map(named_groups)
    a1_idx = idx["model1.base_model.a_fit"]
    a2_idx = idx["model2.base_model.a_fit"]
    k1_idx = idx["model1.base_model.K_fit"]
    k2_idx = idx["model2.base_model.K_fit"]
    tie_pairs = (
        [(a1_idx[i], a2_idx[i]) for i in range(N_SHARED_A)]
        + [(k1_idx[i], k2_idx[i]) for i in range(N_SHARED_K)]
    )

    init_tie_a = max_tie_violation(model1.base_model.a_fit.reshape(-1), model2.base_model.a_fit.reshape(-1), n_shared=N_SHARED_A)
    init_tie_k = max_tie_violation(model1.base_model.K_fit.reshape(-1), model2.base_model.K_fit.reshape(-1), n_shared=N_SHARED_K)
    print(f"\nInitial max tie violation over first {N_SHARED_A} a_fit entries: {init_tie_a:.6e}")
    print(f"Initial max tie violation over first {N_SHARED_K} K_fit entries: {init_tie_k:.6e}")

    lm_optimizer.tie_parameters(
        pairs=tie_pairs,
        method="range_space",
        tol=1.0e-12,
    )

    print("Training with exact mixed cross-model ties (range-space) ...")
    for epoch in range(EPOCHS_LM + 1):
        loss_tr, _ = lm_optimizer.step()
        if epoch % 5 == 0:
            val_mse = mean_validation_mse(model1, model2, x1_val, y1_val, x2_val, y2_val)
            tie_now_a = max_tie_violation(model1.base_model.a_fit.reshape(-1), model2.base_model.a_fit.reshape(-1), n_shared=N_SHARED_A)
            tie_now_k = max_tie_violation(model1.base_model.K_fit.reshape(-1), model2.base_model.K_fit.reshape(-1), n_shared=N_SHARED_K)
            print(
                f"  epoch={epoch:3d} "
                f"train={float(loss_tr):.6e} "
                f"val_mse_mean={val_mse:.6e} "
                f"max_tie_a={tie_now_a:.3e} "
                f"max_tie_K={tie_now_k:.3e} "
                f"lam={float(lm_optimizer.state['lam']):.3e}"
            )
        if lm_optimizer.state.get("halt", False):
            print(f"Training halted at epoch {epoch + 1}")
            break

    final_tie_a = max_tie_violation(model1.base_model.a_fit.reshape(-1), model2.base_model.a_fit.reshape(-1), n_shared=N_SHARED_A)
    final_tie_k = max_tie_violation(model1.base_model.K_fit.reshape(-1), model2.base_model.K_fit.reshape(-1), n_shared=N_SHARED_K)
    final_val_mse = mean_validation_mse(model1, model2, x1_val, y1_val, x2_val, y2_val)

    print("\nShared-parameter report (first tied entries of a_fit):")
    with torch.no_grad():
        a1 = model1.base_model.a_fit.reshape(-1)
        a2 = model2.base_model.a_fit.reshape(-1)
        for i in range(N_SHARED_A):
            print(
                f"  i={i}: model1={float(a1[i]): .6f}, "
                f"model2={float(a2[i]): .6f}, "
                f"|diff|={abs(float(a1[i] - a2[i])):.3e}"
            )

    print("\nShared-parameter report (first tied entries of K_fit):")
    with torch.no_grad():
        k1 = model1.base_model.K_fit.reshape(-1)
        k2 = model2.base_model.K_fit.reshape(-1)
        for i in range(N_SHARED_K):
            print(
                f"  i={i}: model1={float(k1[i]): .6f}, "
                f"model2={float(k2[i]): .6f}, "
                f"|diff|={abs(float(k1[i] - k2[i])):.3e}"
            )

    print(f"\nFinal max tie violation (a_fit): {final_tie_a:.3e}")
    print(f"Final max tie violation (K_fit): {final_tie_k:.3e}")
    print(f"Final mean validation MSE: {final_val_mse:.6e}")

    # Lightweight checks for this demonstration:
    if init_tie_a < 1.0e-3 or init_tie_k < 1.0e-3:
        raise RuntimeError("Initial tie violation unexpectedly small; demo setup did not break ties as intended.")
    if not (final_tie_a <= TIE_TOL):
        raise RuntimeError(f"a_fit tie constraint violated: final max |diff|={final_tie_a:.3e} > {TIE_TOL:.1e}")
    if not (final_tie_k <= TIE_TOL):
        raise RuntimeError(f"K_fit tie constraint violated: final max |diff|={final_tie_k:.3e} > {TIE_TOL:.1e}")
    if not torch.isfinite(torch.tensor(final_val_mse, device=device, dtype=dtype)):
        raise RuntimeError("Final validation MSE is not finite.")

    print("\nSuccess: exact range-space mixed ties enforced across two segmented models.")


if __name__ == "__main__":
    main()
