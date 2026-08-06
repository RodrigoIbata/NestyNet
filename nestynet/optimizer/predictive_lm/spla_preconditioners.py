# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch

Tensor = torch.Tensor


class _WoodburyPrecond:
    """
    Apply the inverse of (B + U U^H) using the Woodbury identity:
        M^{-1} = B^{-1} - B^{-1} U (I + U^H B^{-1} U)^{-1} U^H B^{-1}.
    Parameters
    ----------
    Binv : torch.Tensor (diag as 1-D or dense as 2-D) or callable
        Base inverse preconditioner. If callable, must accept (n,k) and return (n,k).
    U : torch.Tensor, shape (n, r)
        Low-rank basis (already in the same coordinate system as the solve).
    L : torch.Tensor, shape (r, r)
        Cholesky factor of G = I + U^H Binv U (lower-triangular).
    """

    def __init__(self, Binv, U, L):
        assert U.dim() == 2 and L.dim() == 2, "Shapes: U=[n,r], L=[r,r]"
        self.Binv = Binv
        self.U = U
        self.L = L
        self._is_diag = torch.is_tensor(Binv) and Binv.dim() == 1
        self._is_dense = torch.is_tensor(Binv) and Binv.dim() == 2

        # Precompute B^{-1} U once for speed (small r)
        if self._is_diag:
            self.BU = Binv.view(-1, 1) * U
        elif self._is_dense:
            self.BU = Binv @ U
        else:
            # functional/operator case
            self.BU = Binv(U)

    def _apply_Binv(self, X):
        if self._is_diag:
            return self.Binv.view(-1, 1) * X
        elif self._is_dense:
            return self.Binv @ X
        else:
            return self.Binv(X)

    def mv(self, x: torch.Tensor) -> torch.Tensor:
        """Apply M^{-1} to x. Accepts (n,) or (n,k)."""
        x2d = x if x.dim() == 2 else x.view(-1, 1)
        # y = B^{-1} x
        y = self._apply_Binv(x2d)
        # w = U^H y
        w = self.U.mH @ y
        # s = (I + U^H B^{-1} U)^{-1} w  via Cholesky solve with L
        # L is lower from torch.linalg.cholesky
        s = torch.cholesky_solve(w, self.L, upper=False)
        # y = y - (B^{-1} U) s
        y = y - (self.BU @ s)
        return y if x.dim() == 2 else y.view(-1)

    # Allow calling the object directly
    __call__ = mv


class _BlockDiagPrecond:
    """
    Apply a block-diagonal inverse with a diagonal fallback for uncovered entries.

    Blocks are stored in the current solve coordinates. Entries may be either
    ``(start, end, L)`` for contiguous blocks or ``(indices, L)`` for indexed
    blocks such as graph aggregates.
    """

    def __init__(self, diag_inv: Tensor, blocks):
        self.diag_inv = diag_inv.contiguous()
        self.blocks = tuple(blocks)

    def matvec(self, x: Tensor) -> Tensor:
        X = x if x.dim() == 2 else x.reshape(-1, 1)
        Y = self.diag_inv.to(device=X.device, dtype=X.dtype).view(-1, 1) * X
        for block in self.blocks:
            if len(block) == 3:
                start, end, L = block
                rhs = X[start:end]
                L_use = L.to(device=X.device, dtype=X.dtype)
                Y[start:end] = torch.cholesky_solve(rhs, L_use, upper=False)
            else:
                idx, L = block
                idx = idx.to(device=X.device, dtype=torch.long).reshape(-1)
                rhs = X.index_select(0, idx)
                L_use = L.to(device=X.device, dtype=X.dtype)
                sol = torch.cholesky_solve(rhs, L_use, upper=False)
                Y.index_copy_(0, idx, sol)
        return Y if x.dim() == 2 else Y.reshape(-1)

    __call__ = matvec


class _UniformBlockDiagPrecond:
    """
    Batched block-diagonal inverse with a diagonal fallback for uncovered entries.

    This is the uniform-size fast path for segment blocks.  All block RHS values
    are gathered, solved in one ``torch.cholesky_solve`` call, then scattered
    back into the output.
    """

    def __init__(self, diag_inv: Tensor, starts: Tensor, L: Tensor):
        self.diag_inv = diag_inv.contiguous()
        self.starts = starts.to(device=diag_inv.device, dtype=torch.long).contiguous()
        self.L = L.contiguous()
        self.block_size = int(L.shape[-1])

    def matvec(self, x: Tensor) -> Tensor:
        vec = x.dim() == 1
        X = x.reshape(-1, 1) if vec else x
        Y = self.diag_inv.to(device=X.device, dtype=X.dtype).view(-1, 1) * X
        if self.starts.numel() == 0:
            return Y.reshape(-1) if vec else Y
        starts = self.starts.to(device=X.device)
        rel = torch.arange(self.block_size, device=X.device, dtype=torch.long)
        idx = starts[:, None] + rel[None, :]
        rhs = X.index_select(0, idx.reshape(-1)).reshape(
            int(starts.numel()), self.block_size, -1
        )
        L = self.L.to(device=X.device, dtype=X.dtype)
        sol = torch.cholesky_solve(rhs, L, upper=False)
        Y[idx.reshape(-1)] = sol.reshape(-1, X.shape[1])
        return Y.reshape(-1) if vec else Y

    __call__ = matvec


class _HardBlockPrecond:
    """Full-space preconditioner using the factored hard block plus complement blocks."""

    def __init__(
        self, *, hard_idx: Tensor, comp_idx: Tensor, hard_chol: Tensor, comp_precond
    ):
        self.hard_idx = hard_idx.reshape(-1).to(dtype=torch.long).contiguous()
        self.comp_idx = comp_idx.reshape(-1).to(dtype=torch.long).contiguous()
        self.L = hard_chol.detach().contiguous()
        self.comp_precond = comp_precond

    def matvec(self, x: Tensor) -> Tensor:
        vec = x.dim() == 1
        X = x.reshape(-1, 1) if vec else x
        Y = torch.zeros_like(X)
        if int(self.hard_idx.numel()) > 0:
            idx = self.hard_idx.to(device=X.device, dtype=torch.long)
            L = self.L.to(device=X.device, dtype=X.dtype)
            Y.index_copy_(
                0,
                idx,
                torch.cholesky_solve(X.index_select(0, idx), L, upper=False),
            )
        if int(self.comp_idx.numel()) > 0:
            idx = self.comp_idx.to(device=X.device, dtype=torch.long)
            rhs = X.index_select(0, idx)
            if hasattr(self.comp_precond, "matvec"):
                sol = self.comp_precond.matvec(rhs)
            else:
                sol = self.comp_precond(rhs)
            Y.index_copy_(0, idx, sol)
        return Y.reshape(-1) if vec else Y

    __call__ = matvec


class _BalancingPrecond:
    """
    Apply the SPD balancing two-level inverse

        M2^{-1} = P^H M0^{-1} P + Z E^{-1} Z^H,
        P = I - A Z E^{-1} Z^H,  E = Z^H A Z.
    """

    def __init__(self, base_precond, Z: Tensor, AZ: Tensor, L: Tensor):
        self.base_precond = base_precond
        self.Z = Z.contiguous()
        self.AZ = AZ.contiguous()
        self.L = L.contiguous()
        self._timing_add = None
        self._spla_times_own_apply = True

    def solve_E(self, T: Tensor) -> Tensor:
        return torch.cholesky_solve(T, self.L, upper=False)

    def _apply_base(self, X: Tensor) -> Tensor:
        t0 = time.perf_counter()
        try:
            M = self.base_precond
            if M is None:
                return X
            if hasattr(M, "matvec"):
                return M.matvec(X)
            if callable(M):
                return M(X)
            if torch.is_tensor(M):
                if M.dim() == 1:
                    return (
                        M.to(device=X.device, dtype=X.dtype).view(-1, 1) * X
                        if X.dim() == 2
                        else M.to(device=X.device, dtype=X.dtype) * X
                    )
                if M.dim() == 2:
                    B = M.to(device=X.device, dtype=X.dtype)
                    return B @ X
            return X
        finally:
            if callable(self._timing_add):
                self._timing_add(
                    "spla_base_precond_apply_ms", 1e3 * (time.perf_counter() - t0)
                )

    def matvec(self, r: Tensor) -> Tensor:
        t0 = time.perf_counter()
        try:
            vec = r.dim() == 1
            R = r.reshape(-1, 1) if vec else r
            Z = self.Z.to(device=R.device, dtype=R.dtype)
            AZ = self.AZ.to(device=R.device, dtype=R.dtype)
            L = self.L.to(device=R.device, dtype=R.dtype)

            def solve_E(T: Tensor) -> Tensor:
                return torch.cholesky_solve(T, L, upper=False)

            c = solve_E(Z.mH @ R)
            Y = self._apply_base(R - AZ @ c)
            Y = Y - Z @ solve_E(AZ.mH @ Y) + Z @ c
            return Y.reshape(-1) if vec else Y
        finally:
            if callable(self._timing_add):
                self._timing_add(
                    "spla_balancing_apply_ms", 1e3 * (time.perf_counter() - t0)
                )

    __call__ = matvec


@dataclass(frozen=True)
class BalancingDiagnostics:
    symmetry_relerr: float
    coarse_exactness_relerr: float
    coarse_eig_min: float
    coarse_eig_max: float
    coarse_condition: float


class FixedBalancingPreconditioner:
    """Fixed SPD Nabben-Vuik balancing inverse for one PCG solve."""

    def __init__(self, base_precond: Any, Z: Tensor, AZ: Tensor, coarse_chol: Tensor):
        self.base_precond = base_precond
        self.Z = Z.contiguous()
        self.AZ = AZ.contiguous()
        self.coarse_chol = coarse_chol.contiguous()

    def solve_coarse(self, X: Tensor) -> Tensor:
        return torch.cholesky_solve(X, self.coarse_chol.to(device=X.device, dtype=X.dtype), upper=False)

    def _apply_base(self, X: Tensor) -> Tensor:
        M = self.base_precond
        if M is None:
            return X
        if torch.is_tensor(M):
            B = M.to(device=X.device, dtype=X.dtype)
            if B.dim() == 1:
                return B.view(-1, 1) * X if X.dim() == 2 else B * X
            if B.dim() == 2:
                return B @ X
        matmat = getattr(M, "matmat", None)
        if X.dim() == 2 and callable(matmat):
            return matmat(X)
        matvec = getattr(M, "matvec", None)
        if callable(matvec):
            if X.dim() == 1:
                return matvec(X)
            return torch.stack(
                [matvec(X[:, column]) for column in range(X.shape[1])],
                dim=1,
            )
        if callable(M):
            return M(X)
        return X

    def matvec(self, r: Tensor) -> Tensor:
        vec = r.dim() == 1
        R = r.reshape(-1, 1) if vec else r
        Z = self.Z.to(device=R.device, dtype=R.dtype)
        AZ = self.AZ.to(device=R.device, dtype=R.dtype)
        L = self.coarse_chol.to(device=R.device, dtype=R.dtype)

        def solve_E(T: Tensor) -> Tensor:
            return torch.cholesky_solve(T, L, upper=False)

        c = solve_E(Z.mH @ R)
        Y = self._apply_base(R - AZ @ c)
        Y = Y - Z @ solve_E(AZ.mH @ Y) + Z @ c
        return Y.reshape(-1) if vec else Y

    __call__ = matvec


def build_fixed_balancing_preconditioner(base_precond: Any, A_op: Any, Z: Tensor) -> FixedBalancingPreconditioner:
    if torch.is_tensor(A_op):
        AZ = A_op @ Z
    else:
        matmat = getattr(A_op, "matmat", None)
        matvec = getattr(A_op, "matvec", None)
        if callable(matmat):
            AZ = matmat(Z)
        elif callable(matvec):
            AZ = torch.stack(
                [matvec(Z[:, column]) for column in range(Z.shape[1])],
                dim=1,
            )
        elif callable(A_op):
            AZ = A_op(Z)
        else:
            raise TypeError("A_op must be a tensor, callable, or expose matvec/matmat.")
    E = 0.5 * (Z.mH @ AZ + AZ.mH @ Z)
    L = torch.linalg.cholesky(E)
    return FixedBalancingPreconditioner(base_precond, Z, AZ, L)


def balancing_diagnostics(precond: FixedBalancingPreconditioner, A: Tensor) -> BalancingDiagnostics:
    Z = precond.Z.to(device=A.device, dtype=A.dtype)
    AZ = A @ Z
    E = 0.5 * (Z.mH @ AZ + AZ.mH @ Z)
    evals = torch.linalg.eigvalsh(E).real
    PAZ = precond.matvec(AZ)
    exact = torch.linalg.vector_norm(PAZ - Z) / torch.linalg.vector_norm(Z).clamp_min(torch.finfo(Z.real.dtype).tiny)
    probes = torch.eye(int(A.shape[0]), dtype=A.dtype, device=A.device)
    P = precond.matvec(probes)
    sym = torch.linalg.vector_norm(P - P.mH) / torch.linalg.vector_norm(P).clamp_min(torch.finfo(P.real.dtype).tiny)
    emin = float(evals.min().item())
    emax = float(evals.max().item())
    return BalancingDiagnostics(
        symmetry_relerr=float(sym.item()),
        coarse_exactness_relerr=float(exact.item()),
        coarse_eig_min=emin,
        coarse_eig_max=emax,
        coarse_condition=float(emax / max(emin, torch.finfo(evals.dtype).tiny)),
    )
