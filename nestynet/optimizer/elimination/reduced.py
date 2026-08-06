# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""The reduced Gauss-Newton operator over retained coordinates.

Given any :class:`~nestynet.optimizer.elimination.protocol.EliminableBlock`
and the retained-coordinate Jacobian expressed as a matrix-free pair
``(jvp, vjp)``, everything downstream is written once here:

    S v      = J^T  W_eff  J v
    g_tilde  = J^T (W_eff r0 + w * expand(H_zz^{-1} penalty))
    dz       = H_zz^{-1} (g_z - H_zk dtheta)

``W_eff`` is the Schur-reduced row weighting supplied by the block, so the
caller never sees ``H_kz`` or ``H_zz`` and nothing of size ``P x P`` or
``(Nz) x (Nz)`` is materialised.

``ReducedOperator`` satisfies the structural interface of
``nestynet.optimizer._protocols.JTJOperator`` but deliberately does not inherit
from it: that ``Protocol`` has ``...`` method bodies, so inheriting it would
silently return ``None`` from any method left unoverridden.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from .protocol import EliminableBlock


def pcg_solve(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    *,
    diag: Optional[torch.Tensor] = None,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    maxiter: Optional[int] = None,
) -> tuple[torch.Tensor, dict]:
    """Jacobi-preconditioned conjugate gradient for a symmetric operator.

    ``predictive_lm.linalg`` has a PCG, but it is a bound method of the solver
    class rather than a free function, so it cannot be reused here without
    constructing that solver.  This is the small standalone equivalent used by
    the elimination package.

    Returns the solution and a diagnostics dictionary.  A non-positive
    curvature encounter stops the iteration and reports ``converged=False``
    rather than continuing with a meaningless step.
    """
    b = torch.as_tensor(b).detach()
    n = int(b.numel())
    max_iterations = int(maxiter) if maxiter is not None else max(32, min(4 * n, 4096))

    x = torch.zeros_like(b)
    r = b.clone()
    target = max(float(atol), float(rtol) * float(torch.linalg.vector_norm(b)))
    if float(torch.linalg.vector_norm(r)) <= target:
        return x, {"converged": True, "iterations": 0,
                   "residual_norm": float(torch.linalg.vector_norm(r))}

    tiny = torch.finfo(b.dtype).tiny

    def precondition(vec: torch.Tensor) -> torch.Tensor:
        if diag is None:
            return vec
        return vec / torch.as_tensor(diag, device=vec.device, dtype=vec.dtype).clamp_min(tiny)

    z = precondition(r)
    p = z.clone()
    rz = torch.dot(r, z)
    converged = False
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        Ap = matvec(p).detach()
        curvature = torch.dot(p, Ap)
        if not bool(torch.isfinite(curvature)) or float(curvature) <= 0.0:
            break
        alpha = rz / curvature
        x = x + alpha * p
        r = r - alpha * Ap
        if float(torch.linalg.vector_norm(r)) <= target:
            converged = True
            break
        z = precondition(r)
        rz_next = torch.dot(r, z)
        if not bool(torch.isfinite(rz_next)):
            break
        p = z + (rz_next / rz) * p
        rz = rz_next

    return x, {
        "converged": converged,
        "iterations": iteration,
        "residual_norm": float(torch.linalg.vector_norm(r)),
        "target_norm": target,
    }


def reduced_rhs_rows(block: EliminableBlock, r0: torch.Tensor) -> torch.Tensor:
    """Return the row-space vector whose ``J^T`` image is the reduced RHS.

    The direct expression is ``w * (r0 - expand(H_zz^{-1} g_z))``.  When the
    block can report its penalty gradient separately this is split as

        W_eff r0  +  w * expand(H_zz^{-1} Lambda z) ,

    which is algebraically identical but lets the first term use the block's
    stable reduced weight instead of a cancelling subtraction.
    """
    penalty_fn = getattr(block, "penalty_gradient", None)
    if callable(penalty_fn):
        rows = block.apply_reduced_weight(r0)
        penalty = penalty_fn()
        if penalty is not None:
            correction = block.expand_groups(block.apply_inverse(penalty))
            rows = rows + block.row_weights() * correction
        return rows

    correction = block.expand_groups(block.apply_inverse(block.block_rhs(r0)))
    return block.row_weights() * (r0.reshape(-1) - correction)


class ReducedOperator:
    """Matrix-free Schur-reduced normal operator over the retained coordinates.

    Parameters
    ----------
    block : EliminableBlock
        The variable block being profiled out.
    jvp : callable
        ``jvp(v) -> [B]`` computing ``J v`` for the retained coordinates.
    vjp : callable
        ``vjp(w) -> [P]`` computing ``J^T w``.
    n_params : int
        Number of retained coordinates ``P``.
    dense_jacobian : Tensor ``[B, P]``, optional
        Explicit retained Jacobian.  When supplied, ``dense()`` and an exact
        ``diag()`` become available; otherwise the diagonal is estimated.
    diag_probes : int
        Rademacher probes used for the estimated diagonal.
    diag_seed : int
        Seed for the probe generator, so the damping metric is reproducible.
    """

    __slots__ = ("block", "_jvp", "_vjp", "_P", "_J", "_probes", "_seed", "_device", "_dtype")

    def __init__(
        self,
        *,
        block: EliminableBlock,
        jvp: Callable[[torch.Tensor], torch.Tensor],
        vjp: Callable[[torch.Tensor], torch.Tensor],
        n_params: int,
        dense_jacobian: Optional[torch.Tensor] = None,
        diag_probes: int = 16,
        diag_seed: int = 12345,
    ):
        self.block = block
        self._jvp = jvp
        self._vjp = vjp
        self._P = int(n_params)
        self._J = dense_jacobian
        self._probes = max(1, int(diag_probes))
        self._seed = int(diag_seed)
        weights = block.row_weights()
        self._device = weights.device
        self._dtype = weights.dtype

    # ------------------------------------------------------------------ #
    # JTJOperator structural interface                                   #
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int]:
        return (self._P, self._P)

    def _diagonal_weight(self) -> Optional[torch.Tensor]:
        """Return the reduced row weights as a vector, when they are diagonal.

        The reduced weighting is diagonal only when each eliminated group owns
        a single row.  With multi-row groups it couples the rows of a group, so
        no weight vector exists and the explicit forms below do not apply.
        """
        accessor = getattr(self.block, "reduced_weight_vector", None)
        return accessor() if callable(accessor) else None

    @property
    def has_dense(self) -> bool:
        return self._J is not None and self._diagonal_weight() is not None

    def dense(self) -> torch.Tensor:
        """Return ``J^T W_eff J`` explicitly; requires a diagonal reduced weight."""
        weights = self._diagonal_weight()
        if self._J is None or weights is None:
            raise RuntimeError(
                "ReducedOperator.dense() requires dense_jacobian and a diagonal "
                "reduced weight (one row per eliminated group); this instance "
                "advertises has_dense=False."
            )
        matrix = torch.einsum("bp,b,bq->pq", self._J, weights, self._J)
        return 0.5 * (matrix + matrix.transpose(-2, -1))

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Apply the reduced operator to ``v`` ``[P]``."""
        return self._vjp(self.block.apply_reduced_weight(self._jvp(v)))

    def matmat(self, V: torch.Tensor) -> torch.Tensor:
        """Apply the reduced operator column-wise to ``V`` ``[P, m]``."""
        if V.dim() == 1:
            return self.matvec(V)
        return torch.stack([self.matvec(V[:, j]) for j in range(V.shape[1])], dim=1)

    def diag(self) -> torch.Tensor:
        """Return the operator diagonal, exactly when possible.

        With an explicit Jacobian the diagonal is ``sum_i W_eff_i J_ip^2``.
        Otherwise a Rademacher Hutchinson estimate is used: ``E[z * (S z)]`` is
        unbiased for the diagonal.  The reduced operator is positive
        semidefinite, so estimated entries are floored at a small multiple of
        the mean positive entry rather than taking an absolute value, which
        would bias every near-zero entry upward.
        """
        weights = self._diagonal_weight()
        if self._J is not None and weights is not None:
            return torch.einsum("bp,b,bp->p", self._J, weights, self._J)

        generator = torch.Generator(device=self._device)
        generator.manual_seed(self._seed)
        total = torch.zeros(self._P, device=self._device, dtype=self._dtype)
        for _ in range(self._probes):
            probe = torch.randint(
                0, 2, (self._P,), generator=generator, device=self._device, dtype=torch.int64
            ).to(dtype=self._dtype) * 2.0 - 1.0
            total = total + probe * self.matvec(probe)
        estimate = total / float(self._probes)

        positive = estimate[estimate > 0]
        if positive.numel() == 0:
            return estimate.clamp_min(torch.finfo(self._dtype).eps)
        floor = float(positive.mean()) * 1.0e-8
        return estimate.clamp_min(max(floor, torch.finfo(self._dtype).eps))

    # ------------------------------------------------------------------ #
    # reduced right-hand side and recovery of the eliminated block       #
    # ------------------------------------------------------------------ #
    def reduced_rhs(self, r0: torch.Tensor) -> torch.Tensor:
        """Return the reduced gradient ``g_tilde`` ``[P]``."""
        return self._vjp(reduced_rhs_rows(self.block, r0))

    def recover_block_step(
        self,
        r0: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        """Return the eliminated-coordinate step for a retained step ``[P]``."""
        lift = getattr(self.block, "lift", None)
        row_image = self._jvp(step)
        if callable(lift):
            return lift(r0, row_image)
        return self.block.apply_inverse(
            self.block.block_rhs(r0) - self.block.project_rows(row_image)
        )
