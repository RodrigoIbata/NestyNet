# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock
from nestynet.utils.dtype_utils import safe_finfo

Tensor = torch.Tensor


@dataclass(frozen=True)
class HardSchurSelection:
    hard_indices: Tensor
    complement_indices: Tensor
    selected_block_indices: tuple[int, ...]
    complement_block_indices: tuple[int, ...]
    selected_block_ids: tuple[str, ...]
    selected_block_scores: tuple[float, ...]
    selected_block_sizes: tuple[int, ...]
    selector: str
    budget: int
    reason: Optional[str] = None


@dataclass(frozen=True)
class HardSchurSolveResult:
    x: Tensor
    iterations: int
    recursive_relres: float
    true_schur_relres: float
    full_relres: float
    hard_relres: float
    schur_matvecs: int
    schur_matvec_columns: int
    full_A_apps: int
    matvec_ms: float
    pcg_ms: float
    rhs_reduction_ms: float
    reconstruction_ms: float
    full_residual_ms: float
    recursive_drift_restarts: int
    ritz_rank: int = 0
    ritz_candidate_rank: int = 0
    ritz_rank_after_B: int = 0
    ritz_admitted_rank: int = 0
    ritz_theta_min: Optional[float] = None
    ritz_theta_max: Optional[float] = None
    ritz_residual_max: Optional[float] = None
    ritz_setup_ms: float = 0.0
    ritz_schur_matvecs: int = 0
    ritz_schur_matvec_columns: int = 0
    ritz_full_A_apps: int = 0
    ritz_reason: Optional[str] = None
    balancing_used: bool = False
    sidecar_rank: int = 0
    collision_rank: int = 0
    collision_candidate_rank: int = 0
    collision_rank_after_B: int = 0
    collision_admitted_rank: int = 0
    collision_selected_rank: int = 0
    collision_theta_min: Optional[float] = None
    collision_theta_max: Optional[float] = None
    collision_residual_max: Optional[float] = None
    collision_reason: Optional[str] = None
    lifted_sidecar_basis: Optional[Tensor] = None


@dataclass(frozen=True)
class HardSchurRitzConfig:
    enable: bool = False
    rank_cap: int = 0
    dense_nmax: int = 128
    oversample: int = 8
    random_cols: int = 0
    sweeps: int = 1
    krylov_dim: int = 64
    theta_low: float = 0.5
    theta_high: float = 2.0
    residual_tol: float = 1.0e-6
    rank_tol: float = 1.0e-10
    seed: int = 20260625


@dataclass(frozen=True)
class HardSchurRitzBuildResult:
    preconditioner: Optional[Callable[[Tensor], Tensor]]
    rank: int
    candidate_rank: int
    rank_after_B: int
    admitted_rank: int
    theta_min: Optional[float]
    theta_max: Optional[float]
    residual_max: Optional[float]
    setup_ms: float
    schur_matvecs: int
    schur_matvec_columns: int
    full_A_apps: int
    reason: Optional[str]
    collision_rank: int = 0
    collision_candidate_rank: int = 0
    collision_rank_after_B: int = 0
    collision_admitted_rank: int = 0
    collision_selected_rank: int = 0
    collision_theta_min: Optional[float] = None
    collision_theta_max: Optional[float] = None
    collision_residual_max: Optional[float] = None
    collision_reason: Optional[str] = None
    lifted_basis: Optional[Tensor] = None
    sidecar_rank: int = 0


@dataclass(frozen=True)
class HardSchurReducedCandidateSet:
    """Reduced-coordinate sidecar candidates before active Schur certification."""

    Z: Tensor
    source: str
    column_metadata: tuple[dict[str, object], ...] = ()


def _as_real_norm(x: Tensor) -> Tensor:
    return torch.linalg.vector_norm(x.reshape(-1))


def _real_vdot(left: Tensor, right: Tensor) -> Tensor:
    """Hermitian vector product for the real PCG scalar recurrence."""
    return torch.vdot(left.reshape(-1), right.reshape(-1)).real


def default_validation_tol(dtype: torch.dtype) -> float:
    eps = float(safe_finfo(dtype).eps)
    if dtype in (torch.float32, torch.complex64):
        return 5.0e-4
    return max(1.0e-10, 5000.0 * eps)


def _finite_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    return out if math.isfinite(out) else float(default)


def _block_trace_score(
    block: SPLAParameterBlock,
    *,
    damping_diag: Optional[Tensor],
    lam: float,
) -> float:
    normal = getattr(block, "normal", None)
    if torch.is_tensor(normal) and normal.numel() > 0:
        trace = float(torch.diagonal(normal).real.sum().item())
        if damping_diag is not None and float(lam) != 0.0:
            idx = block.indices.to(device=damping_diag.device, dtype=torch.long).reshape(-1)
            if int(idx.numel()) > 0 and int(idx.max().item()) < int(damping_diag.numel()):
                trace -= float(lam) * float(damping_diag.index_select(0, idx).real.sum().item())
        return max(0.0, trace)
    meta = getattr(block, "metadata", {}) or {}
    if "activity" in meta:
        return max(0.0, _finite_float(meta.get("activity"), 0.0))
    return float(max(1, int(block.indices.numel())))


def _block_score(
    block: SPLAParameterBlock,
    b: Tensor,
    *,
    selector: str,
    damping_diag: Optional[Tensor],
    lam: float,
) -> float:
    idx = block.indices.to(device=b.device, dtype=torch.long).reshape(-1)
    if int(idx.numel()) == 0:
        return float("-inf")
    selector_l = str(selector or "hybrid_trace_rhs").lower()
    rhs_score = float((b.index_select(0, idx).abs() ** 2).sum().real.item())
    trace_score = _block_trace_score(block, damping_diag=damping_diag, lam=float(lam))
    if selector_l in {"trace", "structural_trace", "trace_only"}:
        return trace_score
    if selector_l in {"rhs", "rhs_norm"}:
        return rhs_score
    if selector_l in {"hybrid", "hybrid_trace_rhs", "trace_rhs"}:
        return trace_score * max(rhs_score, 1.0e-300)
    raise ValueError(f"unknown hard-Schur block selector {selector!r}")


def select_hard_parameter_blocks(
    blocks: Sequence[SPLAParameterBlock],
    b: Tensor,
    *,
    budget: int,
    selector: str = "hybrid_trace_rhs",
    damping_diag: Optional[Tensor] = None,
    lam: float = 0.0,
) -> HardSchurSelection:
    """Select whole parameter blocks for exact hard-coordinate elimination."""

    budget_i = int(budget)
    if budget_i <= 0:
        empty = torch.empty(0, dtype=torch.long, device=b.device)
        all_idx = torch.arange(int(b.numel()), dtype=torch.long, device=b.device)
        return HardSchurSelection(
            hard_indices=empty,
            complement_indices=all_idx,
            selected_block_indices=(),
            complement_block_indices=tuple(range(len(blocks))),
            selected_block_ids=(),
            selected_block_scores=(),
            selected_block_sizes=(),
            selector=str(selector),
            budget=budget_i,
            reason="nonpositive_budget",
        )
    if len(blocks) < 2:
        empty = torch.empty(0, dtype=torch.long, device=b.device)
        all_idx = torch.arange(int(b.numel()), dtype=torch.long, device=b.device)
        return HardSchurSelection(
            hard_indices=empty,
            complement_indices=all_idx,
            selected_block_indices=(),
            complement_block_indices=tuple(range(len(blocks))),
            selected_block_ids=(),
            selected_block_scores=(),
            selected_block_sizes=(),
            selector=str(selector),
            budget=budget_i,
            reason="need_at_least_two_blocks",
        )

    scored: list[tuple[float, int, int]] = []
    for block_id, block in enumerate(blocks):
        size = int(block.indices.numel())
        if size <= 0 or size > budget_i:
            continue
        score = _block_score(
            block,
            b,
            selector=selector,
            damping_diag=damping_diag,
            lam=float(lam),
        )
        if math.isfinite(score):
            scored.append((float(score), -int(block_id), int(block_id)))
    scored.sort(reverse=True)
    order = [block_id for _score, _neg, block_id in scored]

    selected: list[int] = []
    used = 0
    for block_id in order:
        size = int(blocks[block_id].indices.numel())
        if used + size > budget_i:
            continue
        if len(selected) + 1 >= len(blocks):
            continue
        selected.append(int(block_id))
        used += size
        if used >= budget_i:
            break

    if not selected:
        empty = torch.empty(0, dtype=torch.long, device=b.device)
        all_idx = torch.arange(int(b.numel()), dtype=torch.long, device=b.device)
        return HardSchurSelection(
            hard_indices=empty,
            complement_indices=all_idx,
            selected_block_indices=(),
            complement_block_indices=tuple(range(len(blocks))),
            selected_block_ids=(),
            selected_block_scores=(),
            selected_block_sizes=(),
            selector=str(selector),
            budget=budget_i,
            reason="no_block_fits_budget",
        )

    selected_set = set(selected)
    complement_block_indices = tuple(i for i in range(len(blocks)) if i not in selected_set)
    hard = torch.cat([
        blocks[i].indices.to(device=b.device, dtype=torch.long).reshape(-1)
        for i in selected
    ])
    hard = torch.sort(hard).values.contiguous()
    all_idx = torch.arange(int(b.numel()), dtype=torch.long, device=b.device)
    mask = torch.ones(int(b.numel()), dtype=torch.bool, device=b.device)
    mask.index_fill_(0, hard, False)
    comp = all_idx[mask].contiguous()
    scores = tuple(
        _block_score(
            blocks[i],
            b,
            selector=selector,
            damping_diag=damping_diag,
            lam=float(lam),
        )
        for i in selected
    )
    ids = tuple(repr(blocks[i].identity) for i in selected)
    sizes = tuple(int(blocks[i].indices.numel()) for i in selected)
    reason = None
    if int(comp.numel()) == 0:
        reason = "empty_complement"
    return HardSchurSelection(
        hard_indices=hard,
        complement_indices=comp,
        selected_block_indices=tuple(selected),
        complement_block_indices=complement_block_indices,
        selected_block_ids=ids,
        selected_block_scores=tuple(float(v) for v in scores),
        selected_block_sizes=sizes,
        selector=str(selector),
        budget=budget_i,
        reason=reason,
    )


class ComplementBlockMetric:
    """Block-diagonal complement metric and inverse on reduced coordinates."""

    def __init__(self, local_blocks: Sequence[tuple[Tensor, Tensor, Tensor]]):
        self.local_blocks = tuple(
            (pos.detach().clone().contiguous(), L.detach().clone().contiguous(), H.detach().clone().contiguous())
            for pos, L, H in local_blocks
        )

    def _as_matrix(self, x: Tensor) -> tuple[Tensor, bool]:
        vec = x.dim() == 1
        return x.reshape(-1, 1) if vec else x, vec

    def matvec(self, x: Tensor) -> Tensor:
        X, vec = self._as_matrix(x)
        Y = torch.empty_like(X)
        for pos, _L, H in self.local_blocks:
            pos_d = pos.to(device=X.device)
            H_d = H.to(device=X.device, dtype=X.dtype)
            Y.index_copy_(0, pos_d, H_d @ X.index_select(0, pos_d))
        return Y.reshape(-1) if vec else Y

    def solve(self, x: Tensor) -> Tensor:
        X, vec = self._as_matrix(x)
        Y = torch.empty_like(X)
        for pos, L, _H in self.local_blocks:
            pos_d = pos.to(device=X.device)
            rhs = X.index_select(0, pos_d)
            L_d = L.to(device=X.device, dtype=X.dtype)
            if int(pos.numel()) == 1 and L.numel() == 1 and float(L.reshape(-1)[0].abs().item()) == 1.0:
                sol = rhs
            else:
                sol = torch.cholesky_solve(rhs, L_d, upper=False)
            Y.index_copy_(0, pos_d, sol)
        return Y.reshape(-1) if vec else Y

    def __call__(self, x: Tensor) -> Tensor:
        return self.solve(x)


def complement_block_preconditioner(
    blocks: Sequence[SPLAParameterBlock],
    complement_block_indices: Sequence[int],
    complement_indices: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    tiny: float,
) -> ComplementBlockMetric:
    """Build B_C^{-1} from exact block factors wholly contained in C."""

    comp = complement_indices.to(device=device, dtype=torch.long).reshape(-1).contiguous()
    comp_pos = torch.full((int(comp.max().item()) + 1 if int(comp.numel()) else 0,), -1, dtype=torch.long, device=device)
    if int(comp.numel()) > 0:
        comp_pos = torch.full(
            (max(int(comp.max().item()) + 1, int(max((int(block.indices.max().item()) for block in blocks if int(block.indices.numel()) > 0), default=-1)) + 1),),
            -1,
            dtype=torch.long,
            device=device,
        )
        comp_pos.index_copy_(0, comp, torch.arange(int(comp.numel()), dtype=torch.long, device=device))

    local_blocks: list[tuple[Tensor, Tensor, Tensor]] = []
    covered = torch.zeros(int(comp.numel()), dtype=torch.bool, device=device)
    for block_id in complement_block_indices:
        block = blocks[int(block_id)]
        idx = block.indices.to(device=device, dtype=torch.long).reshape(-1)
        if int(idx.numel()) == 0:
            continue
        if int(idx.max().item()) >= int(comp_pos.numel()):
            raise RuntimeError("complement block index outside complement map")
        pos = comp_pos.index_select(0, idx)
        if bool((pos < 0).any().item()):
            raise RuntimeError("complement block is not wholly contained in complement")
        L = getattr(block, "chol", None)
        H = getattr(block, "normal", None)
        if not torch.is_tensor(L):
            if not torch.is_tensor(H):
                raise RuntimeError("complement block lacks exact Cholesky factor")
            Hs = 0.5 * (H.to(device=device, dtype=dtype) + H.to(device=device, dtype=dtype).mH)
            L, info = torch.linalg.cholesky_ex(Hs)
            if int(info.max().item()) != 0:
                raise RuntimeError("complement block is not SPD")
        Ld = L.to(device=device, dtype=dtype).contiguous()
        Hmetric = (Ld @ Ld.mH).contiguous()
        local_blocks.append((pos.contiguous(), Ld, Hmetric))
        covered.index_fill_(0, pos, True)
    uncovered = torch.nonzero(~covered, as_tuple=False).flatten()
    if int(uncovered.numel()) > 0:
        raise RuntimeError(f"complement preconditioner missing {int(uncovered.numel())} coordinates")

    return ComplementBlockMetric(local_blocks)


class HardSchurOperatorContext:
    """Reduced Schur-complement operator for one fixed hard set and metric."""

    def __init__(
        self,
        A_mv: Callable[[Tensor], Tensor],
        *,
        n: int,
        dtype: torch.dtype,
        device: torch.device,
        hard_indices: Tensor,
        complement_indices: Tensor,
        hard_cholesky: Tensor,
        complement_metric: Optional[Callable[[Tensor], Tensor]] = None,
    ):
        self.A_mv = A_mv
        self.n = int(n)
        self.dtype = dtype
        self.device = device
        self.H = hard_indices.to(device=device, dtype=torch.long).reshape(-1).contiguous()
        self.C = complement_indices.to(device=device, dtype=torch.long).reshape(-1).contiguous()
        self.h = int(self.H.numel())
        self.c = int(self.C.numel())
        if self.h <= 0:
            raise RuntimeError("hard-Schur requires a nonempty hard set")
        if self.c <= 0:
            raise RuntimeError("hard-Schur requires a nonempty complement")
        if int(torch.unique(self.H).numel()) != self.h or int(torch.unique(self.C).numel()) != self.c:
            raise RuntimeError("hard-Schur indices must be unique")
        if bool(torch.isin(self.H, self.C).any().item()):
            raise RuntimeError("hard and complement indices overlap")
        self.L = hard_cholesky.to(device=device, dtype=dtype)
        if tuple(self.L.shape) != (self.h, self.h):
            raise RuntimeError("hard Cholesky factor has incompatible shape")
        self.complement_metric = complement_metric
        self.full_A_apps = 0
        self.schur_matvecs = 0
        self.schur_matvec_columns = 0
        self.matvec_ms = 0.0

    def zeros_full(self, columns: Optional[int] = None) -> Tensor:
        if columns is None:
            return torch.zeros(self.n, dtype=self.dtype, device=self.device)
        return torch.zeros(self.n, int(columns), dtype=self.dtype, device=self.device)

    def full_A(self, v: Tensor) -> Tensor:
        self.full_A_apps += 1
        return self.A_mv(v)

    def restrict_hard(self, x: Tensor) -> Tensor:
        return x.index_select(0, self.H.to(device=x.device))

    def restrict_complement(self, x: Tensor) -> Tensor:
        return x.index_select(0, self.C.to(device=x.device))

    def embed(self, indices: Tensor, values: Tensor) -> Tensor:
        idx = indices.to(device=self.device, dtype=torch.long).reshape(-1)
        if values.dim() == 1:
            out = self.zeros_full()
            out.index_copy_(0, idx, values.to(device=self.device, dtype=self.dtype).reshape(-1))
            return out
        V = values.to(device=self.device, dtype=self.dtype)
        out = self.zeros_full(int(V.shape[1]))
        out.index_copy_(0, idx, V.reshape(int(idx.numel()), int(V.shape[1])))
        return out

    def embed_hard(self, values: Tensor) -> Tensor:
        return self.embed(self.H, values)

    def embed_complement(self, values: Tensor) -> Tensor:
        return self.embed(self.C, values)

    def hard_solve(self, rhs: Tensor) -> Tensor:
        rhs_d = rhs.to(device=self.device, dtype=self.dtype)
        rhs2 = rhs_d.reshape(self.h, -1)
        out = torch.cholesky_solve(rhs2, self.L, upper=False)
        return out.reshape_as(rhs_d) if rhs.dim() == 1 else out

    def S_mv(self, vC: Tensor) -> Tensor:
        t0 = time.perf_counter()
        vec = vC.dim() == 1
        VC = vC.reshape(-1) if vec else vC
        q = self.full_A(self.embed_complement(VC))
        qH = self.restrict_hard(q)
        y = self.hard_solve(qH)
        u = self.full_A(self.embed_hard(y))
        out = self.restrict_complement(q) - self.restrict_complement(u)
        self.schur_matvecs += 1
        self.schur_matvec_columns += 1 if vec else int(VC.shape[1])
        self.matvec_ms += 1.0e3 * (time.perf_counter() - t0)
        return out.reshape(-1) if vec else out

    def B_R_matvec(self, x: Tensor) -> Tensor:
        metric = self.complement_metric
        if metric is None:
            return x.clone()
        matvec = getattr(metric, "matvec", None)
        if callable(matvec):
            return matvec(x)
        raise RuntimeError("reduced complement metric does not expose matvec")

    def B_R_solve(self, x: Tensor) -> Tensor:
        metric = self.complement_metric
        if metric is None:
            return x.clone()
        solve = getattr(metric, "solve", None)
        if callable(solve):
            return solve(x)
        if callable(metric):
            return metric(x)
        raise RuntimeError("reduced complement metric does not expose solve")

    def reduced_rhs(self, r0: Tensor) -> Tensor:
        r0H = self.restrict_hard(r0)
        y0 = self.hard_solve(r0H)
        u0 = self.full_A(self.embed_hard(y0))
        return self.restrict_complement(r0) - self.restrict_complement(u0)

    def harmonic_lift(self, vC: Tensor) -> Tensor:
        vec = vC.dim() == 1
        VC = vC.reshape(-1) if vec else vC
        qC = self.full_A(self.embed_complement(VC))
        vH = -self.hard_solve(self.restrict_hard(qC))
        out = self.embed_complement(VC)
        out.index_copy_(0, self.H, vH.reshape(self.h, -1) if not vec else vH.reshape(-1))
        return out.reshape(-1) if vec else out

    def correction_lift(self, xC: Tensor, r0: Tensor) -> Tensor:
        vec = xC.dim() == 1
        XC = xC.reshape(-1) if vec else xC
        qC = self.full_A(self.embed_complement(XC))
        rhsH0 = self.restrict_hard(r0)
        if vec:
            rhsH = rhsH0.reshape(self.h, 1)
        elif rhsH0.dim() == 1:
            rhsH = rhsH0.reshape(self.h, 1).expand(self.h, int(XC.shape[1]))
        else:
            rhsH = rhsH0.reshape(self.h, int(XC.shape[1]))
        deltaH = self.hard_solve(rhsH - self.restrict_hard(qC).reshape_as(rhsH))
        out = self.embed_complement(XC)
        out.index_copy_(0, self.H, deltaH.reshape(self.h, -1) if not vec else deltaH.reshape(-1))
        return out.reshape(-1) if vec else out


class ReducedSchurBalancingPreconditioner:
    """Fixed SPD balancing inverse on the reduced Schur complement."""

    def __init__(
        self,
        base_solve: Callable[[Tensor], Tensor],
        Z: Tensor,
        SZ: Tensor,
        L_E: Tensor,
    ):
        self.base_solve = base_solve
        self.Z = Z.detach().clone().contiguous()
        self.SZ = SZ.detach().clone().contiguous()
        self.L_E = L_E.detach().clone().contiguous()

    def solve_E(self, T: Tensor) -> Tensor:
        L = self.L_E.to(device=T.device, dtype=T.dtype)
        return torch.cholesky_solve(T, L, upper=False)

    def matvec(self, r: Tensor) -> Tensor:
        vec = r.dim() == 1
        R = r.reshape(-1, 1) if vec else r
        Z = self.Z.to(device=R.device, dtype=R.dtype)
        SZ = self.SZ.to(device=R.device, dtype=R.dtype)
        c = self.solve_E(Z.mH @ R)
        Y = self.base_solve(R - SZ @ c)
        Y = Y - Z @ self.solve_E(SZ.mH @ Y) + Z @ c
        return Y.reshape(-1) if vec else Y

    def __call__(self, r: Tensor) -> Tensor:
        return self.matvec(r)


def _symmetrize(A: Tensor) -> Tensor:
    return 0.5 * (A + A.mH)


def _as_column_matrix(x: Tensor) -> Tensor:
    return x.reshape(-1, 1) if x.dim() == 1 else x


def _filter_finite_nonzero_columns(Z: Tensor) -> Tensor:
    if not torch.is_tensor(Z) or Z.dim() != 2 or int(Z.numel()) == 0:
        return Z.new_zeros((int(Z.shape[0]) if torch.is_tensor(Z) and Z.dim() >= 1 else 0, 0))
    finite = torch.isfinite(Z).all(dim=0)
    norms = torch.linalg.vector_norm(torch.nan_to_num(Z), dim=0)
    keep = torch.nonzero(finite & (norms > 0.0), as_tuple=False).flatten()
    if int(keep.numel()) == 0:
        return Z.new_zeros((int(Z.shape[0]), 0))
    return Z.index_select(1, keep).contiguous()


def _b_orthonormalize_reduced_with_coeff(
    ctx: HardSchurOperatorContext,
    Z0: Tensor,
    *,
    rank_tol: float,
    tiny: float,
) -> tuple[Tensor, Tensor, int, Tensor, Tensor]:
    Z_raw = Z0.to(device=ctx.device, dtype=ctx.dtype)
    if not torch.is_tensor(Z_raw) or Z_raw.dim() != 2 or int(Z_raw.numel()) == 0:
        empty = torch.zeros(0, dtype=torch.long, device=ctx.device)
        return Z_raw.new_zeros((ctx.c, 0)), Z_raw.new_zeros((ctx.c, 0)), 0, Z_raw.new_zeros((0, 0)), empty
    finite = torch.isfinite(Z_raw).all(dim=0)
    norms = torch.linalg.vector_norm(torch.nan_to_num(Z_raw), dim=0)
    keep0 = torch.nonzero(finite & (norms > 0.0), as_tuple=False).flatten()
    if int(keep0.numel()) == 0:
        return Z_raw.new_zeros((ctx.c, 0)), Z_raw.new_zeros((ctx.c, 0)), 0, Z_raw.new_zeros((0, 0)), keep0
    Z = Z_raw.index_select(1, keep0).contiguous()
    BZ = ctx.B_R_matvec(Z)
    G = _symmetrize(Z.mH @ BZ)
    evals, V = torch.linalg.eigh(G)
    emax = float(evals.real.max().clamp_min(0.0).item()) if int(evals.numel()) else 0.0
    tol = max(float(tiny), float(rank_tol) * emax)
    keep = torch.nonzero(evals.real > tol, as_tuple=False).flatten()
    if int(keep.numel()) == 0:
        return Z.new_zeros((ctx.c, 0)), Z.new_zeros((ctx.c, 0)), 0, Z.new_zeros((int(Z.shape[1]), 0)), keep0
    evals_k = evals.index_select(0, keep).real
    V_k = V.index_select(1, keep)
    coeff = V_k * evals_k.rsqrt().to(dtype=Z.dtype).reshape(1, -1)
    Zhat = Z @ coeff
    BZhat = ctx.B_R_matvec(Zhat)
    return Zhat.contiguous(), BZhat.contiguous(), int(Zhat.shape[1]), coeff.contiguous(), keep0


def _b_orthonormalize_reduced(
    ctx: HardSchurOperatorContext,
    Z0: Tensor,
    *,
    rank_tol: float,
    tiny: float,
) -> tuple[Tensor, Tensor, int]:
    Z, BZ, rank, _coeff, _keep0 = _b_orthonormalize_reduced_with_coeff(
        ctx,
        Z0,
        rank_tol=float(rank_tol),
        tiny=float(tiny),
    )
    return Z, BZ, rank


def _reduced_ritz_trial_space(
    ctx: HardSchurOperatorContext,
    gS: Tensor,
    cfg: HardSchurRitzConfig,
    *,
    tiny: float,
) -> tuple[Tensor, str]:
    c = int(ctx.c)
    cap = max(0, int(cfg.rank_cap))
    if c <= 0 or cap <= 0:
        return gS.new_zeros((c, 0)), "disabled_or_empty"
    dense_nmax = max(0, int(cfg.dense_nmax))
    if dense_nmax > 0 and c <= dense_nmax:
        return torch.eye(c, dtype=ctx.dtype, device=ctx.device), "dense_reduced_basis"

    cols: list[Tensor] = []

    def add(Z: Tensor) -> None:
        if not torch.is_tensor(Z):
            return
        Z2 = _as_column_matrix(Z.to(device=ctx.device, dtype=ctx.dtype))
        if int(Z2.numel()) == 0:
            return
        cols.append(Z2.contiguous())

    g = gS.to(device=ctx.device, dtype=ctx.dtype).reshape(-1)
    if int(g.numel()) == c and float(torch.linalg.vector_norm(g).real.item()) > float(tiny):
        add(g)
        add(ctx.B_R_solve(g))

    target_cols = max(cap + max(0, int(cfg.oversample)), cap)
    random_cols = int(cfg.random_cols)
    if random_cols <= 0:
        random_cols = max(0, target_cols - sum(int(z.shape[1]) for z in cols))
    random_cols = min(max(0, random_cols), max(0, int(cfg.krylov_dim) or target_cols))
    if random_cols > 0:
        gen = torch.Generator(device=ctx.device)
        try:
            gen.manual_seed(int(cfg.seed))
            R = torch.randn(c, random_cols, dtype=ctx.dtype, device=ctx.device, generator=gen)
        except Exception:
            R = torch.randn(c, random_cols, dtype=ctx.dtype, device=ctx.device)
        add(R)

    if not cols:
        return gS.new_zeros((c, 0)), "empty_trial_seed"

    Q_raw = torch.cat(cols, dim=1).contiguous()
    max_cols = max(1, min(max(int(cfg.krylov_dim), cap), c))
    if max(0, int(cfg.sweeps)) <= 0:
        if int(Q_raw.shape[1]) > max_cols:
            Q_raw = Q_raw[:, :max_cols].contiguous()
        return Q_raw, "seed_reduced_basis"
    Q = Q_raw
    Q, _BQ, _rank = _b_orthonormalize_reduced(ctx, Q, rank_tol=float(cfg.rank_tol), tiny=float(tiny))
    if int(Q.numel()) == 0:
        return Q, "rank_deficient_trial_seed"
    if int(Q.shape[1]) > max_cols:
        Q = Q[:, :max_cols].contiguous()

    sweeps = max(0, int(cfg.sweeps))
    for _ in range(sweeps):
        if int(Q.shape[1]) >= max_cols:
            break
        W = ctx.B_R_solve(ctx.S_mv(Q))
        Qcat = torch.cat([Q, W], dim=1)
        Q, _BQ, _rank = _b_orthonormalize_reduced(ctx, Qcat, rank_tol=float(cfg.rank_tol), tiny=float(tiny))
        if int(Q.numel()) == 0:
            return Q, "rank_deficient_krylov_space"
        if int(Q.shape[1]) > max_cols:
            Q = Q[:, :max_cols].contiguous()
    return Q.contiguous(), "krylov_reduced_basis"


def build_reduced_schur_ritz_preconditioner(
    ctx: HardSchurOperatorContext,
    gS: Tensor,
    cfg: Optional[HardSchurRitzConfig],
    *,
    tiny: float,
    collision_candidates: Optional[HardSchurReducedCandidateSet] = None,
) -> HardSchurRitzBuildResult:
    t0 = time.perf_counter()
    before_A = int(ctx.full_A_apps)
    before_S = int(ctx.schur_matvecs)
    before_S_cols = int(getattr(ctx, "schur_matvec_columns", before_S))

    def schur_calls_delta() -> int:
        return int(ctx.schur_matvecs - before_S)

    def schur_cols_delta() -> int:
        return int(getattr(ctx, "schur_matvec_columns", ctx.schur_matvecs) - before_S_cols)

    cfg_eff = cfg if cfg is not None else HardSchurRitzConfig(enable=False, rank_cap=0)
    collision_Z = None
    collision_candidate_rank = 0
    if collision_candidates is not None and torch.is_tensor(collision_candidates.Z):
        Zc = collision_candidates.Z.to(device=ctx.device, dtype=ctx.dtype)
        if Zc.dim() == 1:
            Zc = Zc.reshape(-1, 1)
        if Zc.dim() == 2 and int(Zc.shape[0]) == int(ctx.c) and int(Zc.numel()) > 0:
            collision_Z = Zc.contiguous()
            collision_candidate_rank = int(collision_Z.shape[1])
    ritz_enabled = bool(cfg_eff.enable)
    if (not ritz_enabled) and collision_candidate_rank <= 0:
        return HardSchurRitzBuildResult(None, 0, 0, 0, 0, None, None, None, 0.0, 0, 0, 0, "disabled")
    rank_cap = max(0, int(cfg_eff.rank_cap))
    if rank_cap <= 0 and collision_candidate_rank > 0:
        rank_cap = collision_candidate_rank
    if rank_cap <= 0:
        return HardSchurRitzBuildResult(None, 0, 0, 0, 0, None, None, None, 0.0, 0, 0, 0, "rank_cap_zero")
    try:
        cols: list[Tensor] = []
        source_labels: list[str] = []
        if collision_Z is not None:
            cols.append(collision_Z)
            source_labels.extend(["collision"] * int(collision_Z.shape[1]))
        ritz_candidate_rank = 0
        trial_reason = "no_ritz_requested"
        if ritz_enabled:
            Zr, trial_reason = _reduced_ritz_trial_space(ctx, gS, cfg_eff, tiny=float(tiny))
            ritz_candidate_rank = int(Zr.shape[1]) if torch.is_tensor(Zr) and Zr.dim() == 2 else 0
            if ritz_candidate_rank > 0:
                cols.append(Zr)
                source_labels.extend(["ritz"] * ritz_candidate_rank)
        if not cols:
            elapsed = 1.0e3 * (time.perf_counter() - t0)
            return HardSchurRitzBuildResult(
                None, 0, 0, 0, 0, None, None, None, elapsed,
                schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), trial_reason,
                collision_candidate_rank=collision_candidate_rank,
                collision_reason="no_reduced_collision_candidates" if collision_candidate_rank <= 0 else None,
            )
        Z0 = torch.cat(cols, dim=1).contiguous()
        candidate_rank = int(Z0.shape[1]) if torch.is_tensor(Z0) and Z0.dim() == 2 else 0
        if candidate_rank <= 0:
            elapsed = 1.0e3 * (time.perf_counter() - t0)
            return HardSchurRitzBuildResult(
                None, 0, 0, 0, 0, None, None, None, elapsed,
                schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), trial_reason,
                collision_candidate_rank=collision_candidate_rank,
                collision_reason="no_reduced_collision_candidates" if collision_candidate_rank <= 0 else None,
            )
        Q, BQ, rank_after_B, coeff_B, keep0 = _b_orthonormalize_reduced_with_coeff(
            ctx,
            Z0,
            rank_tol=float(cfg_eff.rank_tol),
            tiny=float(tiny),
        )
        if rank_after_B <= 0:
            elapsed = 1.0e3 * (time.perf_counter() - t0)
            return HardSchurRitzBuildResult(
                None, 0, candidate_rank, 0, 0, None, None, None, elapsed,
                schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), "rank_deficient_candidates",
                collision_candidate_rank=collision_candidate_rank,
                collision_reason="rank_deficient_collision_candidates" if collision_candidate_rank > 0 else None,
            )
        kept_sources = [source_labels[int(i)] for i in keep0.detach().cpu().tolist()]
        SQ = ctx.S_mv(Q)
        T = _symmetrize(Q.mH @ SQ)
        theta, Y = torch.linalg.eigh(T)
        theta_r = theta.real
        Z = Q @ Y
        BZ = BQ @ Y
        SZ = SQ @ Y
        coeff_raw_modes = coeff_B @ Y
        R = SZ - BZ * theta.to(dtype=SZ.dtype).reshape(1, -1)
        BinvR = ctx.B_R_solve(R)
        eta = ((R.conj() * BinvR).sum(dim=0).real.clamp_min(0.0)).sqrt()
        theta_min = float(theta_r.min().item()) if int(theta_r.numel()) else None
        theta_max = float(theta_r.max().item()) if int(theta_r.numel()) else None
        residual_max = float(eta.max().item()) if int(eta.numel()) else None
        lower = theta_r + eta < float(cfg_eff.theta_low)
        upper = theta_r - eta > float(cfg_eff.theta_high)
        certified = (lower | upper) & torch.isfinite(theta_r) & torch.isfinite(eta)
        idx_all = torch.nonzero(certified, as_tuple=False).flatten()
        admitted_rank = int(idx_all.numel())
        mode_sources: list[str] = []
        for j in range(int(theta_r.numel())):
            src = "ritz"
            if int(coeff_raw_modes.shape[0]) > 0:
                raw_i = int(torch.argmax(coeff_raw_modes[:, j].abs()).item())
                if 0 <= raw_i < len(kept_sources):
                    src = str(kept_sources[raw_i])
            mode_sources.append(src)
        collision_admitted_all = sum(1 for i in idx_all.detach().cpu().tolist() if mode_sources[int(i)] == "collision")
        if admitted_rank <= 0:
            elapsed = 1.0e3 * (time.perf_counter() - t0)
            return HardSchurRitzBuildResult(
                None, 0, ritz_candidate_rank, rank_after_B, 0, theta_min, theta_max, residual_max, elapsed,
                schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), "no_certified_reduced_ritz_outliers",
                collision_candidate_rank=collision_candidate_rank,
                collision_rank_after_B=sum(1 for src in kept_sources if src == "collision"),
                collision_admitted_rank=0,
                collision_selected_rank=0,
                collision_theta_min=theta_min if collision_candidate_rank > 0 else None,
                collision_theta_max=theta_max if collision_candidate_rank > 0 else None,
                collision_residual_max=residual_max if collision_candidate_rank > 0 else None,
                collision_reason="no_certified_reduced_collision_outliers" if collision_candidate_rank > 0 else None,
            )
        if admitted_rank > rank_cap:
            scores = torch.where(
                lower.index_select(0, idx_all),
                (float(cfg_eff.theta_low) - theta_r.index_select(0, idx_all)).abs(),
                (theta_r.index_select(0, idx_all) - float(cfg_eff.theta_high)).abs(),
            )
            order = torch.argsort(scores, descending=True)
            idx = idx_all.index_select(0, order[:rank_cap])
        else:
            idx = idx_all
        selected_sources = [mode_sources[int(i)] for i in idx.detach().cpu().tolist()]
        collision_selected_rank = sum(1 for src in selected_sources if src == "collision")
        ritz_selected_rank = sum(1 for src in selected_sources if src == "ritz")
        Zsel = Z.index_select(1, idx).contiguous()
        SZsel = SZ.index_select(1, idx).contiguous()
        E = _symmetrize(Zsel.mH @ SZsel)
        L_E, info = torch.linalg.cholesky_ex(E)
        if int(info.max().item()) != 0:
            elapsed = 1.0e3 * (time.perf_counter() - t0)
            return HardSchurRitzBuildResult(
                None, 0, ritz_candidate_rank, rank_after_B, admitted_rank, theta_min, theta_max, residual_max, elapsed,
                schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), "reduced_ritz_energy_not_spd",
                collision_candidate_rank=collision_candidate_rank,
                collision_rank_after_B=sum(1 for src in kept_sources if src == "collision"),
                collision_admitted_rank=collision_admitted_all,
                collision_selected_rank=0,
                collision_theta_min=theta_min if collision_candidate_rank > 0 else None,
                collision_theta_max=theta_max if collision_candidate_rank > 0 else None,
                collision_residual_max=residual_max if collision_candidate_rank > 0 else None,
                collision_reason="reduced_sidecar_energy_not_spd" if collision_candidate_rank > 0 else None,
            )
        precond = ReducedSchurBalancingPreconditioner(ctx.B_R_solve, Zsel, SZsel, L_E.contiguous())
        lifted = ctx.harmonic_lift(Zsel).detach().clone().contiguous()
        elapsed = 1.0e3 * (time.perf_counter() - t0)
        return HardSchurRitzBuildResult(
            precond, int(ritz_selected_rank), ritz_candidate_rank, rank_after_B, admitted_rank,
            theta_min, theta_max, residual_max, elapsed,
            schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), None,
            collision_rank=int(collision_selected_rank),
            collision_candidate_rank=int(collision_candidate_rank),
            collision_rank_after_B=sum(1 for src in kept_sources if src == "collision"),
            collision_admitted_rank=int(collision_admitted_all),
            collision_selected_rank=int(collision_selected_rank),
            collision_theta_min=theta_min if collision_candidate_rank > 0 else None,
            collision_theta_max=theta_max if collision_candidate_rank > 0 else None,
            collision_residual_max=residual_max if collision_candidate_rank > 0 else None,
            collision_reason=None if collision_candidate_rank <= 0 or collision_selected_rank > 0 else "rank_budget_evicted_collision_modes",
            lifted_basis=lifted,
            sidecar_rank=int(Zsel.shape[1]),
        )
    except Exception as exc:
        elapsed = 1.0e3 * (time.perf_counter() - t0)
        return HardSchurRitzBuildResult(
            None, 0, 0, 0, 0, None, None, None, elapsed,
            schur_calls_delta(), schur_cols_delta(), int(ctx.full_A_apps - before_A), f"reduced_ritz:{exc}",
            collision_candidate_rank=collision_candidate_rank,
            collision_reason=f"reduced_collision:{exc}" if collision_candidate_rank > 0 else None,
        )


def solve_hard_schur_system(
    A_mv: Callable[[Tensor], Tensor],
    b: Tensor,
    *,
    hard_indices: Tensor,
    complement_indices: Tensor,
    hard_cholesky: Tensor,
    complement_precond: Optional[Callable[[Tensor], Tensor]] = None,
    x0: Optional[Tensor] = None,
    initial_residual: Optional[Tensor] = None,
    rtol: float = 1.0e-10,
    atol: float = 0.0,
    minit: int = 0,
    maxit: Optional[int] = None,
    true_residual_every: int = 25,
    residual_safety_factor: float = 1.0,
    tiny: float = 1.0e-30,
    ritz_config: Optional[HardSchurRitzConfig] = None,
    collision_candidates: Optional[HardSchurReducedCandidateSet] = None,
) -> HardSchurSolveResult:
    """Solve ``A x = b`` by exact hard-coordinate Schur elimination."""

    n = int(b.numel())
    ctx = HardSchurOperatorContext(
        A_mv,
        n=n,
        dtype=b.dtype,
        device=b.device,
        hard_indices=hard_indices,
        complement_indices=complement_indices,
        hard_cholesky=hard_cholesky,
        complement_metric=complement_precond,
    )
    c = ctx.c

    rhs_t0 = time.perf_counter()
    if x0 is None:
        x_base = b.new_zeros(n)
        r0 = b if initial_residual is None else initial_residual.to(device=b.device, dtype=b.dtype).reshape(-1)
    else:
        x_base = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
        if int(x_base.numel()) != n:
            raise RuntimeError("hard-Schur initial guess has incompatible shape")
        if initial_residual is None:
            r0 = b - ctx.full_A(x_base)
        else:
            r0 = initial_residual.to(device=b.device, dtype=b.dtype).reshape(-1)
    if int(r0.numel()) != n:
        raise RuntimeError("hard-Schur initial residual has incompatible shape")
    gS = ctx.reduced_rhs(r0)
    rhs_reduction_ms = 1.0e3 * (time.perf_counter() - rhs_t0)

    b_norm = float(_as_real_norm(b).clamp_min(tiny).item())
    abs_tol = float(atol) + float(rtol) * b_norm
    if c == 0:
        raise RuntimeError("empty Schur complement")
    maxit_i = int(maxit if maxit is not None else max(1, min(c, 400)))
    minit_i = max(0, int(minit))
    true_every = max(0, int(true_residual_every))
    ritz = build_reduced_schur_ritz_preconditioner(
        ctx,
        gS,
        ritz_config,
        tiny=float(tiny),
        collision_candidates=collision_candidates,
    )
    M = ritz.preconditioner if ritz.preconditioner is not None else ctx.B_R_solve

    pcg_t0 = time.perf_counter()
    xC = b.new_zeros(c)
    r = gS.clone()
    z = M(r)
    rz = _real_vdot(r, z)
    if rz <= 0 or not torch.isfinite(rz):
        z = r.clone()
        rz = _real_vdot(r, z)
    p = z.clone()
    recursive = float(_as_real_norm(r).item())
    true_norm = recursive
    iterations = 0
    restarts = 0
    if recursive <= abs_tol and minit_i <= 0:
        pcg_ms = 1.0e3 * (time.perf_counter() - pcg_t0)
    else:
        pcg_ms = 0.0
        for k in range(maxit_i):
            Ap = ctx.S_mv(p)
            denom = _real_vdot(p, Ap)
            if denom <= 0 or not torch.isfinite(denom):
                raise RuntimeError("Schur operator failed SPD diagnostic during PCG")
            alpha = rz / denom
            xC = xC + alpha * p
            r = r - alpha * Ap
            iterations = k + 1
            recursive = float(_as_real_norm(r).item())
            need_true = (
                (true_every > 0 and (iterations % true_every) == 0)
                or (iterations >= minit_i and recursive <= abs_tol)
                or iterations >= maxit_i
            )
            if need_true:
                r_true = gS - ctx.S_mv(xC)
                true_norm = float(_as_real_norm(r_true).item())
                if iterations >= minit_i and true_norm <= abs_tol:
                    break
                if recursive <= abs_tol and true_norm > abs_tol:
                    r = r_true
                    z = M(r)
                    rz = _real_vdot(r, z)
                    p = z.clone()
                    recursive = true_norm
                    restarts += 1
                    continue
            z_new = M(r)
            rz_new = _real_vdot(r, z_new)
            if rz_new <= 0 or not torch.isfinite(rz_new):
                z_new = r.clone()
                rz_new = _real_vdot(r, z_new)
            beta = rz_new / rz
            p = z_new + beta * p
            z = z_new
            rz = rz_new
        pcg_ms = 1.0e3 * (time.perf_counter() - pcg_t0)

    recon_t0 = time.perf_counter()
    delta = ctx.correction_lift(xC, r0)
    x = x_base + delta
    reconstruction_ms = 1.0e3 * (time.perf_counter() - recon_t0)

    full_t0 = time.perf_counter()
    full_residual = b - ctx.full_A(x)
    full_residual_ms = 1.0e3 * (time.perf_counter() - full_t0)
    hard_norm = float(_as_real_norm(ctx.restrict_hard(full_residual)).item())
    full_norm = float(_as_real_norm(full_residual).item())
    if full_norm > float(residual_safety_factor) * abs_tol:
        raise RuntimeError(
            f"hard-Schur final full residual failed:{full_norm:.6e}>{float(residual_safety_factor) * abs_tol:.6e}"
        )

    return HardSchurSolveResult(
        x=x,
        iterations=int(iterations),
        recursive_relres=float(recursive / b_norm),
        true_schur_relres=float(true_norm / b_norm),
        full_relres=float(full_norm / b_norm),
        hard_relres=float(hard_norm / b_norm),
        schur_matvecs=int(ctx.schur_matvecs),
        schur_matvec_columns=int(getattr(ctx, "schur_matvec_columns", ctx.schur_matvecs)),
        full_A_apps=int(ctx.full_A_apps),
        matvec_ms=float(ctx.matvec_ms),
        pcg_ms=float(pcg_ms),
        rhs_reduction_ms=float(rhs_reduction_ms),
        reconstruction_ms=float(reconstruction_ms),
        full_residual_ms=float(full_residual_ms),
        recursive_drift_restarts=int(restarts),
        ritz_rank=int(ritz.rank),
        ritz_candidate_rank=int(ritz.candidate_rank),
        ritz_rank_after_B=int(ritz.rank_after_B),
        ritz_admitted_rank=int(ritz.admitted_rank),
        ritz_theta_min=ritz.theta_min,
        ritz_theta_max=ritz.theta_max,
        ritz_residual_max=ritz.residual_max,
        ritz_setup_ms=float(ritz.setup_ms),
        ritz_schur_matvecs=int(ritz.schur_matvecs),
        ritz_schur_matvec_columns=int(ritz.schur_matvec_columns),
        ritz_full_A_apps=int(ritz.full_A_apps),
        ritz_reason=ritz.reason,
        balancing_used=bool(ritz.preconditioner is not None and int(ritz.sidecar_rank) > 0),
        sidecar_rank=int(ritz.sidecar_rank),
        collision_rank=int(ritz.collision_rank),
        collision_candidate_rank=int(ritz.collision_candidate_rank),
        collision_rank_after_B=int(ritz.collision_rank_after_B),
        collision_admitted_rank=int(ritz.collision_admitted_rank),
        collision_selected_rank=int(ritz.collision_selected_rank),
        collision_theta_min=ritz.collision_theta_min,
        collision_theta_max=ritz.collision_theta_max,
        collision_residual_max=ritz.collision_residual_max,
        collision_reason=ritz.collision_reason,
        lifted_sidecar_basis=ritz.lifted_basis,
    )
