# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Joint LM fitting with shared + local parameters across multiple datasets.

This example demonstrates a stand-alone pattern for "class SR"-style fitting:

1) Multiple experiment-specific model views (independent local heads).
2) Shared global parameters used by every experiment.
3) One LM solve over all datasets via multiple ResidualsModule factories.

Model per dataset d:
    y_d(x) = s2 * x^2 + s3 * x^3 + b_d + m_d * x

Shared parameters:   s2, s3
Local parameters:    (b_d, m_d) per dataset
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment

# -----------------------------
# Configuration
# -----------------------------
D = 3
N_TRAIN = 256
N_VAL = 128
NOISE_STD = 0.02
EPOCHS_LM = 120
TARGET_VAL_MSE = 1.0e-3

X_RANGES = [
    (-1.0, 1.5),
    (-2.0, 0.5),
    (0.0, 2.5),
]

TRUE_SHARED = {"s2": 0.8, "s3": -0.15}
TRUE_LOCAL = [
    {"b": 1.0, "m": 0.5},
    {"b": -0.3, "m": 1.4},
    {"b": 2.0, "m": -0.8},
]


@dataclass
class DatasetPack:
    train_loader: DataLoader
    val_loader: DataLoader
    x_val: torch.Tensor
    y_val: torch.Tensor


class SharedPolynomial(torch.nn.Module):
    """Global/shared nonlinear component."""

    def __init__(self, device: torch.device):
        super().__init__()
        # Intentionally poor initial guesses.
        self.s2 = torch.nn.Parameter(torch.tensor([0.05], device=device, dtype=dtype))
        self.s3 = torch.nn.Parameter(torch.tensor([0.30], device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.s2 * x.pow(2) + self.s3 * x.pow(3)


class LocalAffine(torch.nn.Module):
    """Per-dataset local affine head."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.b = torch.nn.Parameter(torch.tensor([0.0], device=device, dtype=dtype))
        self.m = torch.nn.Parameter(torch.tensor([0.0], device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b + self.m * x


class MultiDatasetModel(torch.nn.Module):
    """Single base model holding both shared and local parameters."""

    def __init__(self, n_datasets: int, device: torch.device):
        super().__init__()
        self.shared = SharedPolynomial(device=device)
        self.locals = torch.nn.ModuleList([LocalAffine(device=device) for _ in range(n_datasets)])

    def forward_dataset(self, x: torch.Tensor, dataset_idx: int) -> torch.Tensor:
        return self.shared(x) + self.locals[dataset_idx](x)


class DatasetView(torch.nn.Module):
    """
    Provider view for one dataset.

    Each view shares the same base model object but routes forward() to a
    dataset-specific local head.
    """

    def __init__(self, base: MultiDatasetModel, dataset_idx: int):
        super().__init__()
        self.base = base
        self.dataset_idx = int(dataset_idx)
        # Expose canonical base model for optimizer registry packing.
        self.base_model = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base.forward_dataset(x, self.dataset_idx)


def _to_float(value) -> float:
    if isinstance(value, (float, int)):
        return float(value)
    if torch.is_tensor(value):
        return float(value.detach().item())
    return float(value)


def make_synthetic_dataset(
    *,
    x_lo: float,
    x_hi: float,
    b_true: float,
    m_true: float,
    device: torch.device,
    seed: int,
) -> DatasetPack:
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    x_train = x_lo + (x_hi - x_lo) * torch.rand(N_TRAIN, 1, generator=g, device=device, dtype=dtype)
    x_val = x_lo + (x_hi - x_lo) * torch.rand(N_VAL, 1, generator=g, device=device, dtype=dtype)

    def true_fn(x: torch.Tensor) -> torch.Tensor:
        return (
            TRUE_SHARED["s2"] * x.pow(2)
            + TRUE_SHARED["s3"] * x.pow(3)
            + b_true
            + m_true * x
        )

    y_train_clean = true_fn(x_train)
    y_val_clean = true_fn(x_val)

    y_train = y_train_clean + NOISE_STD * torch.randn(
        y_train_clean.shape,
        generator=g,
        device=device,
        dtype=dtype,
    )
    y_val = y_val_clean + NOISE_STD * torch.randn(
        y_val_clean.shape,
        generator=g,
        device=device,
        dtype=dtype,
    )

    ds_train = TensorDataset(x_train, y_train)
    ds_val = TensorDataset(x_val, y_val)

    # Full-batch loaders keep this example deterministic and easy to read.
    train_loader = DataLoader(ds_train, batch_size=len(ds_train), shuffle=False, drop_last=False)
    val_loader = DataLoader(ds_val, batch_size=len(ds_val), shuffle=False, drop_last=False)

    return DatasetPack(
        train_loader=train_loader,
        val_loader=val_loader,
        x_val=x_val,
        y_val=y_val,
    )


def build_factories(
    adaptors: List[torch.nn.Module],
    loaders: List[DataLoader],
    device: torch.device,
) -> List:
    factories = []
    for adaptor, loader in zip(adaptors, loaders):
        def _factory(_opt, ad=adaptor, dl=loader):
            return nestynet.optimizer.ResidualsModule(
                providers=[ad],
                dataloader=dl,
                device=device,
            )

        factories.append(_factory)
    return factories


def evaluate_per_dataset(
    model: MultiDatasetModel,
    packs: List[DatasetPack],
) -> List[float]:
    losses = []
    with torch.no_grad():
        for i, pack in enumerate(packs):
            pred = model.forward_dataset(pack.x_val, i)
            mse = torch.mean((pred - pack.y_val) ** 2).item()
            losses.append(float(mse))
    return losses


def print_parameter_report(model: MultiDatasetModel) -> Tuple[float, float]:
    s2_fit = float(model.shared.s2.item())
    s3_fit = float(model.shared.s3.item())

    print("\nShared parameters:")
    print(f"  s2 = {s2_fit: .6f}   (true {TRUE_SHARED['s2']: .6f})")
    print(f"  s3 = {s3_fit: .6f}   (true {TRUE_SHARED['s3']: .6f})")

    print("\nLocal parameters:")
    for i in range(D):
        b_fit = float(model.locals[i].b.item())
        m_fit = float(model.locals[i].m.item())
        b_true = TRUE_LOCAL[i]["b"]
        m_true = TRUE_LOCAL[i]["m"]
        print(
            f"  ds{i}: b={b_fit: .6f} (true {b_true: .6f}), "
            f"m={m_fit: .6f} (true {m_true: .6f})"
        )

    return s2_fit, s3_fit


def main() -> None:
    initialize_environment(seed=42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    dataset_packs: List[DatasetPack] = []
    for i in range(D):
        x_lo, x_hi = X_RANGES[i]
        pack = make_synthetic_dataset(
            x_lo=x_lo,
            x_hi=x_hi,
            b_true=TRUE_LOCAL[i]["b"],
            m_true=TRUE_LOCAL[i]["m"],
            device=device,
            seed=1000 + i,
        )
        dataset_packs.append(pack)

    base_model = MultiDatasetModel(n_datasets=D, device=device).to(device=device, dtype=dtype)
    views = [DatasetView(base_model, i).to(device=device, dtype=dtype) for i in range(D)]
    adaptors = [nestynet.adaptors.AutogradAdaptor(v) for v in views]

    # One global parameter set; local heads are distinct per dataset inside base_model.
    params = list(base_model.parameters())
    train_factories = build_factories(
        adaptors=adaptors,
        loaders=[p.train_loader for p in dataset_packs],
        device=device,
    )
    val_factories = build_factories(
        adaptors=adaptors,
        loaders=[p.val_loader for p in dataset_packs],
        device=device,
    )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        chisq_tol=1.0e-12,
        iter_info=20,
        max_iter=EPOCHS_LM,
        verbose=False,
        log_to_console=False,
    )

    lm = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        train_factories,
        residual_module_factories_val=val_factories,
        cfg=cfg,
    )

    print("\nTraining joint LM over all datasets...")
    for epoch in range(EPOCHS_LM + 1):
        loss_tr, _ = lm.step()
        if epoch % 20 == 0:
            progress_mses = evaluate_per_dataset(base_model, dataset_packs)
            progress_mean = sum(progress_mses) / len(progress_mses)
            print(
                f"  epoch={epoch:4d} "
                f"train={_to_float(loss_tr):.6e} "
                f"val_mse_mean={progress_mean:.6e} "
                f"lam={_to_float(lm.state['lam']):.3e}"
            )
            if epoch >= 20 and progress_mean <= TARGET_VAL_MSE:
                print(
                    f"Early stop: reached target validation MSE "
                    f"({progress_mean:.6e} <= {TARGET_VAL_MSE:.6e})."
                )
                break
        if lm.state.get("halt", False):
            print(f"Training halted at epoch {epoch + 1}")
            break

    per_ds_mse = evaluate_per_dataset(base_model, dataset_packs)
    print("\nPer-dataset validation MSE:")
    for i, mse in enumerate(per_ds_mse):
        print(f"  ds{i}: {mse:.6e}")
    print(f"  mean: {sum(per_ds_mse) / len(per_ds_mse):.6e}")

    s2_fit, s3_fit = print_parameter_report(base_model)

    # Lightweight sanity checks so this can act as a stand-alone regression test.
    max_mse = max(per_ds_mse)
    if max_mse > 2.5e-3:
        raise RuntimeError(f"Fit quality too poor: max per-dataset val MSE = {max_mse:.6e}")
    if abs(s2_fit - TRUE_SHARED["s2"]) > 0.08 or abs(s3_fit - TRUE_SHARED["s3"]) > 0.08:
        raise RuntimeError("Shared-parameter recovery outside tolerance.")

    print("\nSuccess: joint LM recovered shared + local parameters from multiple datasets.")


if __name__ == "__main__":
    main()
