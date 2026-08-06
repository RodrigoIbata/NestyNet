# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import torch


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = torch.as_tensor(pred)
    target = torch.as_tensor(target, device=pred.device, dtype=pred.dtype)
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).item())


def relative_l2_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    pred = torch.as_tensor(pred)
    target = torch.as_tensor(target, device=pred.device, dtype=pred.dtype)
    num = torch.linalg.vector_norm((pred - target).reshape(-1))
    den = torch.linalg.vector_norm(target.reshape(-1))
    return float((num / den.clamp_min(float(eps))).item())


def residual_summary(residual: torch.Tensor) -> dict[str, float]:
    r = torch.as_tensor(residual)
    r_abs = r.abs().reshape(-1)
    return {
        "mean_abs": float(r_abs.mean().item()),
        "p95_abs": float(torch.quantile(r_abs, 0.95).item()),
        "max_abs": float(r_abs.max().item()),
        "rms": float(torch.sqrt(torch.mean(r.reshape(-1) ** 2)).item()),
    }
