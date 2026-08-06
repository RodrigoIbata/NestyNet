# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Exact stationary-point curvature for small NestyNet audits.

The production sister uses Gauss--Newton curvature because it is positive
semidefinite and matrix-free.  For small fitted models this module provides an
independent audit of the omitted residual-curvature term by differentiating
the complete standardized least-squares objective,

    0.5 * ||r(theta)||^2,

with respect to every trainable parameter.  The result is returned in the
optimizer/adaptor-facing OSTP order used by :class:`~nestynet_stat.Curvature`.
It is intentionally a dense, small-P diagnostic rather than a production
replacement for Gauss--Newton curvature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.func import functional_call

from nestynet.adaptors.param_order import tsop_to_ostp

__all__ = [
    "RetainedSymmetricInverse",
    "exact_stationary_hessian",
]


@dataclass(frozen=True)
class RetainedSymmetricInverse:
    """Eigen-based inverse of a symmetric matrix on a declared subspace.

    ``H_stat`` need not be positive semidefinite away from a local minimum, so
    numerical rank is selected by eigenvalue *magnitude*.  Significant
    negative eigenvalues remain in the inverse and are exposed through
    ``n_negative``; callers should report them rather than interpreting this
    object as a proper Gaussian posterior precision.
    """

    H: torch.Tensor
    rcond: float
    eigenvalues_all: torch.Tensor
    eigenvectors: torch.Tensor
    eigenvalues: torch.Tensor
    cutoff: float
    rank: int
    n_negative: int

    @classmethod
    def from_hessian(cls, H: torch.Tensor, *, rcond: float = 1e-10):
        matrix = torch.as_tensor(H).detach()
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("H must be a square matrix")
        rcond = float(rcond)
        if math.isnan(rcond) or rcond < 0.0:
            raise ValueError("rcond must be non-negative and not NaN")
        matrix = 0.5 * (matrix + matrix.T)
        evals, evecs = torch.linalg.eigh(matrix)
        spectral_radius = float(evals.abs().max()) if evals.numel() else 0.0
        cutoff = math.inf if math.isinf(rcond) else rcond * spectral_radius
        keep = evals.abs() > cutoff
        kept_evals = evals[keep]
        return cls(
            H=matrix,
            rcond=rcond,
            eigenvalues_all=evals,
            eigenvectors=evecs[:, keep],
            eigenvalues=kept_evals,
            cutoff=cutoff,
            rank=int(keep.sum()),
            n_negative=int((kept_evals < 0.0).sum()),
        )

    def solve(self, b: torch.Tensor) -> torch.Tensor:
        """Apply the retained-subspace Moore--Penrose inverse to ``b``."""
        rhs = torch.as_tensor(b, dtype=self.H.dtype, device=self.H.device)
        squeeze = rhs.ndim == 1
        if squeeze:
            rhs = rhs.unsqueeze(1)
        if rhs.ndim != 2 or rhs.shape[0] != self.H.shape[0]:
            raise ValueError(
                f"b must have leading dimension {self.H.shape[0]}; "
                f"got {tuple(rhs.shape)}"
            )
        if self.rank:
            result = self.eigenvectors @ (
                (self.eigenvectors.T @ rhs) / self.eigenvalues.unsqueeze(1)
            )
        else:
            result = torch.zeros_like(rhs)
        return result.squeeze(1) if squeeze else result


def _prior_matrix(prior_precision, n_params: int, *, dtype, device) -> torch.Tensor:
    if prior_precision is None:
        return torch.zeros((n_params, n_params), dtype=dtype, device=device)
    if isinstance(prior_precision, (int, float)):
        return float(prior_precision) * torch.eye(n_params, dtype=dtype, device=device)
    prior = torch.as_tensor(prior_precision, dtype=dtype, device=device)
    if prior.ndim == 1:
        if prior.numel() != n_params:
            raise ValueError(
                f"diagonal prior has {prior.numel()} entries; expected {n_params}"
            )
        return torch.diag(prior)
    if prior.shape != (n_params, n_params):
        raise ValueError(
            f"prior matrix has shape {tuple(prior.shape)}; "
            f"expected ({n_params}, {n_params})"
        )
    return prior


def exact_stationary_hessian(
    model,
    X: torch.Tensor,
    Y: torch.Tensor,
    sigma: torch.Tensor | None = None,
    *,
    prior_precision=None,
) -> torch.Tensor:
    """Differentiate the complete standardized least-squares objective.

    The trainable parameter vector is differentiated in PyTorch's native
    parameter (TSOP) order and then permuted into NestyNet's OSTP order.  A
    fixed quadratic prior precision can be added in OSTP order.  The prior
    mean is irrelevant to the Hessian.
    """
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named:
        raise ValueError("model has no trainable parameters")
    reference = named[0][1]
    X = torch.as_tensor(X, dtype=reference.dtype, device=reference.device)
    Y = torch.as_tensor(Y, dtype=reference.dtype, device=reference.device)
    if sigma is not None:
        sigma = torch.as_tensor(sigma, dtype=reference.dtype, device=reference.device)
        if sigma.numel() != Y.numel():
            raise ValueError(
                f"sigma has {sigma.numel()} entries; expected {Y.numel()}"
            )
        if not bool(torch.isfinite(sigma).all()) or not bool((sigma > 0.0).all()):
            raise ValueError("sigma entries must be finite and positive")
        sigma = sigma.reshape_as(Y)

    offsets = []
    start = 0
    theta_pieces = []
    for name, parameter in named:
        stop = start + parameter.numel()
        offsets.append((name, parameter, slice(start, stop)))
        theta_pieces.append(parameter.detach().reshape(-1))
        start = stop
    theta_tsop = torch.cat(theta_pieces).requires_grad_(True)

    def objective(flat_tsop):
        replacements = {
            name: flat_tsop[piece].reshape_as(parameter)
            for name, parameter, piece in offsets
        }
        prediction = functional_call(model, replacements, (X,), strict=False)
        residual = Y - prediction
        if sigma is not None:
            residual = residual / sigma
        return 0.5 * residual.reshape(-1).square().sum()

    H_tsop = torch.autograd.functional.hessian(
        objective,
        theta_tsop,
        create_graph=False,
        strict=True,
        vectorize=False,
    ).detach()

    base_model = getattr(model, "base_model", None)
    if base_model is None or not hasattr(base_model, "all_global_map"):
        H_ostp = H_tsop
    else:
        order = tsop_to_ostp(
            torch.arange(start, dtype=torch.long, device=reference.device),
            base_model,
        )
        if order.numel() != start:
            raise ValueError(
                f"OSTP map has {order.numel()} entries; expected {start}"
            )
        H_ostp = H_tsop.index_select(0, order).index_select(1, order)

    H_ostp = 0.5 * (H_ostp + H_ostp.T)
    H_ostp = H_ostp + _prior_matrix(
        prior_precision,
        start,
        dtype=H_ostp.dtype,
        device=H_ostp.device,
    )
    return 0.5 * (H_ostp + H_ostp.T)
