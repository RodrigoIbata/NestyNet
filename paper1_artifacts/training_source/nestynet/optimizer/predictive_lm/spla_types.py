# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Data contracts used by the SPLA solver and its compatibility facade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from nestynet.optimizer.predictive_lm.hard_schur import HardSchurSelection

Tensor = torch.Tensor


@dataclass(frozen=True)
class CoarseSpace:
    Z: Tensor
    AZ: Tensor
    theta: Optional[Tensor]
    source: str
    metadata: Optional[dict[str, object]] = None


@dataclass(frozen=True)
class SPLACandidateSpace:
    """Uncertified or provisionally screened SPLA candidate columns."""

    Z: Tensor
    source: str
    metadata: Optional[dict[str, object]] = None
    column_metadata: tuple[dict[str, object], ...] = ()


@dataclass
class _HardSchurPrincipalCache:
    """Cached hard-coordinate data for one fixed linearization/layout."""

    cache_key: str
    selection_key: str
    linearization_token: str
    selection: HardSchurSelection
    hard_indices: Tensor
    complement_indices: Tensor
    undamped_principal: Tensor
    damping_hard: Tensor


@dataclass
class _HardSchurBasePilot:
    """Reusable base-PCG pilot for route launch decisions."""

    x: Tensor
    iterations: int
    residual_norm: float
    initial_residual_norm: float
    target_norm: float
    estimated_total_iterations: int
    converged: bool
    elapsed_ms: float


@dataclass
class _SPLAOneStepProbe:
    """Economic one-step probe from a common residual checkpoint."""

    label: str
    x: Tensor
    residual_norm: float
    residual_ratio: float
    model_decrease: float
    elapsed_ms: float
    ok: bool
    reason: str


@dataclass
class _SPLAProjectedSalvage:
    """Verified Galerkin correction from a route-neutral probe subspace."""

    x: Tensor
    residual_norm: float
    initial_residual_norm: float
    target_norm: float
    rank: int
    raw_rank: int
    model_decrease: float
    rel_decrease: float
    elapsed_ms: float
    source: str
