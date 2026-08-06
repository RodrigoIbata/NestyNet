# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import torch

from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

Tensor = torch.Tensor


@dataclass(frozen=True)
class BlockMetric:
    """Block-diagonal SPD metric B with matvec, solve, and quadratic products."""

    blocks: tuple[SPLAParameterBlock, ...]
    n: int
    dtype: torch.dtype
    device: torch.device
    B_source: str = "block_metric"
    B_is_exact_for_active_preconditioner: bool = True

    def matvec(self, X: Tensor) -> Tensor:
        vec = X.dim() == 1
        X2 = X.reshape(-1, 1) if vec else X
        Y = torch.zeros_like(X2)
        for block in self.blocks:
            idx = block.indices.to(device=X2.device, dtype=torch.long).reshape(-1)
            normal = block.normal
            if normal is None:
                if block.chol is None:
                    raise ValueError("BlockMetric block needs normal or Cholesky factor")
                L = block.chol.to(device=X2.device, dtype=X2.dtype)
                normal = L @ L.mH
            B = normal.to(device=X2.device, dtype=X2.dtype)
            Y.index_copy_(0, idx, B @ X2.index_select(0, idx))
        return Y.reshape(-1) if vec else Y

    def solve(self, X: Tensor) -> Tensor:
        vec = X.dim() == 1
        X2 = X.reshape(-1, 1) if vec else X
        Y = torch.zeros_like(X2)
        for block in self.blocks:
            idx = block.indices.to(device=X2.device, dtype=torch.long).reshape(-1)
            L = block.chol
            if L is None:
                if block.normal is None:
                    raise ValueError("BlockMetric block needs normal or Cholesky factor")
                L = torch.linalg.cholesky(0.5 * (block.normal + block.normal.mH))
            L = L.to(device=X2.device, dtype=X2.dtype)
            Y.index_copy_(0, idx, torch.cholesky_solve(X2.index_select(0, idx), L, upper=False))
        return Y.reshape(-1) if vec else Y

    def B_apply(self, V: Tensor) -> Tensor:
        """Apply the active metric B to a vector or column batch."""

        return self.matvec(V)

    def B_solve(self, V: Tensor) -> Tensor:
        """Apply B^{-1} to a vector or column batch."""

        return self.solve(V)

    def B_inner(self, U: Tensor, V: Tensor) -> Tensor:
        """Return U^H B V with vector and batched-column semantics."""

        U2 = U.reshape(-1, 1) if U.dim() == 1 else U
        V2 = V.reshape(-1, 1) if V.dim() == 1 else V
        out = U2.mH @ self.matvec(V2)
        if U.dim() == 1 and V.dim() == 1:
            return out.reshape(())
        return out

    def B_norm(self, V: Tensor) -> Tensor:
        """Return sqrt(v^H B v) per column, or scalar for a vector."""

        V2 = V.reshape(-1, 1) if V.dim() == 1 else V
        vals = (V2.conj() * self.matvec(V2)).sum(dim=0).real.clamp_min(0.0).sqrt()
        return vals.reshape(()) if V.dim() == 1 else vals

    def quadratic(self, X: Tensor) -> Tensor:
        X2 = X.reshape(-1, 1) if X.dim() == 1 else X
        BX = self.matvec(X2)
        return (X2.conj() * BX).sum(dim=0).real

    def dense(self) -> Tensor:
        B = torch.zeros(self.n, self.n, dtype=self.dtype, device=self.device)
        for block in self.blocks:
            idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
            normal = block.normal
            if normal is None:
                if block.chol is None:
                    raise ValueError("BlockMetric block needs normal or Cholesky factor")
                L = block.chol.to(device=self.device, dtype=self.dtype)
                normal = L @ L.mH
            B[idx[:, None], idx[None, :]] = normal.to(device=self.device, dtype=self.dtype)
        return B


@dataclass(frozen=True)
class CertifiedCoarseMode:
    vector: Tensor
    A_vector: Tensor
    B_vector: Tensor
    theta: float
    residual: float
    tail: str
    source_kind: str
    metadata: dict[str, Any] = field(default_factory=dict)
    selected: bool = True
    rejection_reason: str | None = None


@dataclass(frozen=True)
class CoarseSelectionResult:
    modes: tuple[CertifiedCoarseMode, ...]
    admitted_modes: tuple[CertifiedCoarseMode, ...]
    selected_modes: tuple[CertifiedCoarseMode, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    rejection_counts: dict[str, int] = field(default_factory=dict)

    @property
    def selected_rank(self) -> int:
        return int(len(self.selected_modes))

    @property
    def selected_basis(self) -> Tensor | None:
        if not self.selected_modes:
            return None
        return torch.stack([m.vector for m in self.selected_modes], dim=1).contiguous()

    @property
    def selected_A_basis(self) -> Tensor | None:
        if not self.selected_modes:
            return None
        return torch.stack([m.A_vector for m in self.selected_modes], dim=1).contiguous()


@dataclass(frozen=True)
class ProjectedCandidateScreenResult:
    """Cheap JZ0 projected screen before full generalized residual checks."""

    Z_input: Tensor
    Z_rank_revealed: Tensor
    Z_projected_modes: Tensor
    Z_provisional: Tensor
    JZ0: Tensor
    A0_projected: Tensor
    B0_projected: Tensor
    D_projected: Tensor
    B_lambda_projected: Tensor
    theta: Tensor
    provisional_indices: Tensor
    candidate_metadata: tuple[dict[str, Any], ...]
    provisional_metadata: tuple[dict[str, Any], ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    rejection_counts: dict[str, int] = field(default_factory=dict)

    @property
    def provisional_rank(self) -> int:
        return int(self.Z_provisional.shape[1]) if torch.is_tensor(self.Z_provisional) and self.Z_provisional.dim() == 2 else 0


@dataclass(frozen=True)
class ProjectedCandidateCache:
    """Lambda-independent projected candidate data for one linearization."""

    Z_input: Tensor
    JZ0: Tensor
    A0_projected: Tensor
    B0_projected: Tensor
    D_projected: Tensor
    candidate_metadata: tuple[dict[str, Any], ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    rejection_counts: dict[str, int] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return int(self.Z_input.shape[1]) if torch.is_tensor(self.Z_input) and self.Z_input.dim() == 2 else 0


def _symmetrize(A: Tensor) -> Tensor:
    return 0.5 * (A + A.mH)


def _positive_generalized_eigvals(
    A: Tensor,
    B: Tensor,
    *,
    rank_tol: float,
    abs_tol: float = 0.0,
) -> Tensor:
    """Return positive finite generalized eigenvalues of A y = lambda B y."""

    if A.numel() == 0 or B.numel() == 0:
        return A.new_zeros((0,), dtype=A.real.dtype)
    Bsym = _symmetrize(B)
    try:
        evals_B, vecs_B = torch.linalg.eigh(Bsym)
    except RuntimeError:
        return A.new_zeros((0,), dtype=A.real.dtype)
    emax = float(evals_B.real.max().clamp_min(0.0).item()) if int(evals_B.numel()) else 0.0
    tol = max(float(abs_tol), float(rank_tol) * emax)
    keep = torch.nonzero(evals_B.real > tol, as_tuple=False).flatten()
    if int(keep.numel()) == 0:
        return A.new_zeros((0,), dtype=A.real.dtype)
    evals = evals_B.index_select(0, keep).real
    V = vecs_B.index_select(1, keep)
    C = V * evals.rsqrt().to(dtype=A.dtype).reshape(1, -1)
    T = _symmetrize(C.mH @ _symmetrize(A) @ C)
    try:
        out = torch.linalg.eigvalsh(T).real
    except RuntimeError:
        return A.new_zeros((0,), dtype=A.real.dtype)
    finite = torch.isfinite(out) & (out > 0.0)
    return torch.sort(out[finite]).values


def projected_ritz_values_from_cache(
    A0_projected: Tensor,
    B0_projected: Tensor,
    D_projected: Tensor,
    *,
    lam: float,
    rank_tol: float,
    abs_tol: float = 0.0,
) -> Tensor:
    """Small generalized Ritz values for a cached candidate linearization."""

    if A0_projected.numel() == 0:
        return A0_projected.new_zeros((0,), dtype=A0_projected.real.dtype)
    A_lam = _symmetrize(A0_projected + float(lam) * D_projected)
    B_lam = _symmetrize(B0_projected + float(lam) * D_projected)
    try:
        evals_B, vecs_B = torch.linalg.eigh(B_lam)
    except RuntimeError:
        return A0_projected.new_zeros((0,), dtype=A0_projected.real.dtype)
    emax = float(evals_B.real.max().clamp_min(0.0).item()) if int(evals_B.numel()) else 0.0
    tol = max(float(abs_tol), float(rank_tol) * emax)
    keep = torch.nonzero(evals_B.real > tol, as_tuple=False).flatten()
    if int(keep.numel()) == 0:
        return A0_projected.new_zeros((0,), dtype=A0_projected.real.dtype)
    evals = evals_B.index_select(0, keep).real
    V = vecs_B.index_select(1, keep)
    C = V * evals.rsqrt().to(dtype=A0_projected.dtype).reshape(1, -1)
    try:
        theta = torch.linalg.eigvalsh(_symmetrize(C.mH @ A_lam @ C)).real
    except RuntimeError:
        return A0_projected.new_zeros((0,), dtype=A0_projected.real.dtype)
    return torch.sort(theta[torch.isfinite(theta)]).values


def projected_outlier_rank_from_cache(
    A0_projected: Tensor,
    B0_projected: Tensor,
    D_projected: Tensor,
    *,
    lam: float,
    theta_low: float,
    theta_high: float,
    rank_tol: float,
    abs_tol: float = 0.0,
) -> int:
    """Projected release count r_tau,Z(lambda), using the configured target band."""

    theta = projected_ritz_values_from_cache(
        A0_projected,
        B0_projected,
        D_projected,
        lam=float(lam),
        rank_tol=float(rank_tol),
        abs_tol=float(abs_tol),
    )
    if int(theta.numel()) == 0:
        return 0
    return int(((theta < float(theta_low)) | (theta > float(theta_high))).sum().item())


def projected_release_crossings(
    A0_projected: Tensor,
    B0_projected: Tensor,
    D_projected: Tensor,
    *,
    theta_low: float,
    theta_high: float,
    rank_tol: float,
    abs_tol: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Positive damping values where projected modes enter the target band."""

    lower = A0_projected.new_zeros((0,), dtype=A0_projected.real.dtype)
    upper = A0_projected.new_zeros((0,), dtype=A0_projected.real.dtype)
    if A0_projected.numel() == 0:
        return lower, upper
    if float(theta_low) < 1.0:
        lower = _positive_generalized_eigvals(
            float(theta_low) * B0_projected - A0_projected,
            (1.0 - float(theta_low)) * D_projected,
            rank_tol=float(rank_tol),
            abs_tol=float(abs_tol),
        )
    if float(theta_high) > 1.0:
        upper = _positive_generalized_eigvals(
            A0_projected - float(theta_high) * B0_projected,
            (float(theta_high) - 1.0) * D_projected,
            rank_tol=float(rank_tol),
            abs_tol=float(abs_tol),
        )
    return lower, upper


def _projected_screen_base_diagnostics(candidate_rank: int) -> dict[str, Any]:
    return {
        "candidate_rank": int(candidate_rank),
        "cache_candidate_rank": int(candidate_rank),
        "rank_after_B": 0,
        "projected_mode_rank": 0,
        "provisional_rank": 0,
        "provisional_lower_rank": 0,
        "provisional_upper_rank": 0,
        "theta_min": None,
        "theta_max": None,
        "r_tau_Z_lambda": 0,
        "release_lower_crossings": (),
        "release_upper_crossings": (),
    }


def _empty_projected_cache(
    n: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    candidate_rank: int,
    rejection_counts: dict[str, int] | None = None,
) -> ProjectedCandidateCache:
    empty = torch.zeros(int(n), 0, dtype=dtype, device=device)
    return ProjectedCandidateCache(
        Z_input=empty,
        JZ0=torch.zeros(0, 0, dtype=dtype, device=device),
        A0_projected=torch.zeros(0, 0, dtype=dtype, device=device),
        B0_projected=torch.zeros(0, 0, dtype=dtype, device=device),
        D_projected=torch.zeros(0, 0, dtype=dtype, device=device),
        candidate_metadata=(),
        diagnostics=_projected_screen_base_diagnostics(candidate_rank),
        rejection_counts=dict(rejection_counts or {}),
    )


def build_projected_candidate_cache(
    product_ctx: Any,
    B_metric: BlockMetric,
    Z0: Tensor,
    *,
    candidate_metadata: Sequence[Mapping[str, Any]] | None = None,
) -> ProjectedCandidateCache:
    """Build lambda-independent projected data for a candidate space."""

    candidate_rank = int(Z0.shape[1]) if torch.is_tensor(Z0) and Z0.dim() == 2 else 0
    diagnostics = _projected_screen_base_diagnostics(candidate_rank)
    rejection_counts: dict[str, int] = {}
    if not torch.is_tensor(Z0) or Z0.dim() != 2 or Z0.numel() == 0:
        return _empty_projected_cache(
            B_metric.n,
            dtype=B_metric.dtype,
            device=B_metric.device,
            candidate_rank=candidate_rank,
            rejection_counts=rejection_counts,
        )

    Z = Z0.to(device=B_metric.device, dtype=B_metric.dtype)
    finite = torch.isfinite(Z).all(dim=0)
    norms = torch.linalg.vector_norm(torch.nan_to_num(Z), dim=0)
    keep0 = torch.nonzero(finite & (norms > 0.0), as_tuple=False).flatten()
    rejection_counts["nonfinite_or_tiny"] = int(Z.shape[1] - keep0.numel())
    if int(keep0.numel()) == 0:
        return _empty_projected_cache(
            int(Z.shape[0]),
            dtype=Z.dtype,
            device=Z.device,
            candidate_rank=candidate_rank,
            rejection_counts=rejection_counts,
        )
    Z = Z.index_select(1, keep0)
    if candidate_metadata is not None:
        meta0 = [dict(candidate_metadata[int(i)]) for i in keep0.tolist()]
    else:
        meta0 = [{} for _ in range(int(Z.shape[1]))]

    JZ0 = product_ctx.JZ(Z)
    projected_jtj = getattr(product_ctx, "projected_jtj", None)
    if callable(projected_jtj):
        A0_Z = _symmetrize(projected_jtj(Z))
    else:
        A0_Z = _symmetrize(JZ0.mH @ JZ0)
    D_Z = _symmetrize(product_ctx.projected_damping(Z))
    lam = float(getattr(product_ctx, "lam", 0.0) or 0.0)
    B_lam_Z = _symmetrize(Z.mH @ B_metric.matvec(Z))
    B0_Z = _symmetrize(B_lam_Z - lam * D_Z)
    diagnostics["cache_candidate_rank"] = int(Z.shape[1])
    diagnostics["cache_build_lam"] = float(lam)
    diagnostics["cache_row_count"] = int(getattr(product_ctx, "row_count", int(JZ0.shape[0])) or int(JZ0.shape[0]))
    diagnostics["cache_has_JZ0"] = True
    return ProjectedCandidateCache(
        Z_input=Z.contiguous(),
        JZ0=JZ0.contiguous(),
        A0_projected=A0_Z.contiguous(),
        B0_projected=B0_Z.contiguous(),
        D_projected=D_Z.contiguous(),
        candidate_metadata=tuple(dict(md) for md in meta0),
        diagnostics=diagnostics,
        rejection_counts=rejection_counts,
    )


def projected_candidate_screen_from_cache(
    cache: ProjectedCandidateCache,
    *,
    lam: float,
    theta_low: float,
    theta_high: float,
    rank_tol: float,
    abs_tol: float = 0.0,
    rhs: Tensor | None = None,
    B_metric: BlockMetric | None = None,
    compute_release: bool = True,
    cache_hit: bool = False,
) -> ProjectedCandidateScreenResult:
    """Evaluate cached projected candidate data at one damping value."""

    Z = cache.Z_input
    diagnostics = _projected_screen_base_diagnostics(int(cache.diagnostics.get("candidate_rank", cache.rank) or cache.rank))
    diagnostics.update(dict(cache.diagnostics))
    diagnostics["cache_hit"] = bool(cache_hit)
    diagnostics["screen_lam"] = float(lam)
    rejection_counts = dict(cache.rejection_counts)
    if not torch.is_tensor(Z) or Z.dim() != 2 or Z.numel() == 0:
        empty = Z if torch.is_tensor(Z) and Z.dim() == 2 else cache.A0_projected.new_zeros((0, 0))
        if empty.dim() == 2 and int(empty.shape[0]) == 0 and B_metric is not None:
            empty = torch.zeros(B_metric.n, 0, dtype=B_metric.dtype, device=B_metric.device)
        return ProjectedCandidateScreenResult(
            Z_input=empty,
            Z_rank_revealed=empty,
            Z_projected_modes=empty,
            Z_provisional=empty,
            JZ0=cache.JZ0,
            A0_projected=cache.A0_projected,
            B0_projected=cache.B0_projected,
            D_projected=cache.D_projected,
            B_lambda_projected=cache.B0_projected,
            theta=torch.zeros(0, dtype=cache.A0_projected.real.dtype, device=cache.A0_projected.device),
            provisional_indices=torch.zeros(0, dtype=torch.long, device=cache.A0_projected.device),
            candidate_metadata=(),
            provisional_metadata=(),
            diagnostics=diagnostics,
            rejection_counts=rejection_counts,
        )

    A_lam_Z = _symmetrize(cache.A0_projected + float(lam) * cache.D_projected)
    B_lam_Z = _symmetrize(cache.B0_projected + float(lam) * cache.D_projected)
    evals, V = torch.linalg.eigh(B_lam_Z)
    emax = float(evals.real.max().clamp_min(0.0).item()) if int(evals.numel()) else 0.0
    tol = max(float(abs_tol), float(rank_tol) * emax)
    keep = torch.nonzero(evals.real > tol, as_tuple=False).flatten()
    rejection_counts["rank_dependent"] = int(evals.numel() - keep.numel())
    if int(keep.numel()) == 0:
        empty = Z.new_zeros((int(Z.shape[0]), 0))
        diagnostics["r_tau_Z_lambda"] = 0
        return ProjectedCandidateScreenResult(
            Z_input=Z,
            Z_rank_revealed=empty,
            Z_projected_modes=empty,
            Z_provisional=empty,
            JZ0=cache.JZ0,
            A0_projected=cache.A0_projected,
            B0_projected=cache.B0_projected,
            D_projected=cache.D_projected,
            B_lambda_projected=B_lam_Z,
            theta=torch.zeros(0, dtype=Z.real.dtype, device=Z.device),
            provisional_indices=torch.zeros(0, dtype=torch.long, device=Z.device),
            candidate_metadata=tuple(dict(md) for md in cache.candidate_metadata),
            provisional_metadata=(),
            diagnostics=diagnostics,
            rejection_counts=rejection_counts,
        )

    evals_k = evals.index_select(0, keep).real
    V_k = V.index_select(1, keep)
    C_rank = V_k * evals_k.rsqrt().to(dtype=Z.dtype).reshape(1, -1)
    Zhat = Z @ C_rank
    diagnostics["rank_after_B"] = int(Zhat.shape[1])
    T = _symmetrize(C_rank.mH @ A_lam_Z @ C_rank)
    theta, Y = torch.linalg.eigh(T)
    theta_r = theta.real
    diagnostics["projected_mode_rank"] = int(theta_r.numel())
    diagnostics["theta_min"] = float(theta_r.min().item()) if int(theta_r.numel()) else None
    diagnostics["theta_max"] = float(theta_r.max().item()) if int(theta_r.numel()) else None

    coeff_modes = C_rank @ Y
    Z_modes = Z @ coeff_modes
    finite_theta = torch.isfinite(theta_r)
    lower_mask = theta_r < float(theta_low)
    upper_mask = theta_r > float(theta_high)
    provisional_mask = finite_theta & (lower_mask | upper_mask)
    prov = torch.nonzero(provisional_mask, as_tuple=False).flatten()
    rejection_counts["damping_neutralized"] = int(theta_r.numel() - prov.numel())
    Z_prov = Z_modes.index_select(1, prov) if int(prov.numel()) else Z.new_zeros((int(Z.shape[0]), 0))
    prov_meta: list[dict[str, Any]] = []
    all_meta: list[dict[str, Any]] = []
    for i in range(int(theta_r.numel())):
        source, md = _metadata_for_projected_mode(cache.candidate_metadata, coeff_modes[:, i])
        md = dict(md)
        md["source_kind"] = source
        md["projected_theta"] = float(theta_r[i].item())
        md["projected_screen"] = True
        md["projected_tail"] = "lower" if bool(lower_mask[i].item()) else ("upper" if bool(upper_mask[i].item()) else "central")
        all_meta.append(md)
        if bool(provisional_mask[i].item()):
            prov_meta.append(md)
    diagnostics["provisional_rank"] = int(prov.numel())
    diagnostics["provisional_lower_rank"] = int((theta_r.index_select(0, prov) < float(theta_low)).sum().item()) if int(prov.numel()) else 0
    diagnostics["provisional_upper_rank"] = int((theta_r.index_select(0, prov) > float(theta_high)).sum().item()) if int(prov.numel()) else 0
    diagnostics["r_tau_Z_lambda"] = int(diagnostics["provisional_rank"])
    if bool(compute_release):
        lower_cross, upper_cross = projected_release_crossings(
            cache.A0_projected,
            cache.B0_projected,
            cache.D_projected,
            theta_low=float(theta_low),
            theta_high=float(theta_high),
            rank_tol=float(rank_tol),
            abs_tol=float(abs_tol),
        )
    else:
        lower_cross = cache.A0_projected.new_zeros((0,), dtype=cache.A0_projected.real.dtype)
        upper_cross = cache.A0_projected.new_zeros((0,), dtype=cache.A0_projected.real.dtype)
    diagnostics["release_lower_crossings"] = tuple(float(x) for x in lower_cross.detach().cpu().tolist())
    diagnostics["release_upper_crossings"] = tuple(float(x) for x in upper_cross.detach().cpu().tolist())
    if rhs is not None and int(prov.numel()) > 0 and B_metric is not None:
        try:
            rhs_v = rhs.to(device=Z.device, dtype=Z.dtype).reshape(-1)
            denom = (rhs_v.conj() * B_metric.solve(rhs_v)).sum().real.clamp_min(torch.finfo(rhs_v.real.dtype).tiny)
            coeff_rhs = Z_prov.mH @ rhs_v
            weights = (coeff_rhs.abs() * coeff_rhs.abs()).real / denom
            diagnostics["provisional_rhs_weights"] = tuple(float(x) for x in weights.detach().cpu().tolist())
        except Exception:
            diagnostics["provisional_rhs_weights"] = ()
    return ProjectedCandidateScreenResult(
        Z_input=Z,
        Z_rank_revealed=Zhat.contiguous(),
        Z_projected_modes=Z_modes.contiguous(),
        Z_provisional=Z_prov.contiguous(),
        JZ0=cache.JZ0,
        A0_projected=cache.A0_projected,
        B0_projected=cache.B0_projected,
        D_projected=cache.D_projected,
        B_lambda_projected=B_lam_Z.contiguous(),
        theta=theta_r.contiguous(),
        provisional_indices=prov.contiguous(),
        candidate_metadata=tuple(all_meta),
        provisional_metadata=tuple(prov_meta),
        diagnostics=diagnostics,
        rejection_counts=rejection_counts,
    )


def projected_jz0_candidate_screen(
    product_ctx: Any,
    B_metric: BlockMetric,
    Z0: Tensor,
    *,
    theta_low: float,
    theta_high: float,
    rank_tol: float,
    abs_tol: float = 0.0,
    candidate_metadata: Sequence[Mapping[str, Any]] | None = None,
    rhs: Tensor | None = None,
    compute_release: bool = True,
) -> ProjectedCandidateScreenResult:
    """Filter analytic candidates by a cheap projected eigensolve from JZ0."""

    cache = build_projected_candidate_cache(
        product_ctx,
        B_metric,
        Z0,
        candidate_metadata=candidate_metadata,
    )
    return projected_candidate_screen_from_cache(
        cache,
        lam=float(getattr(product_ctx, "lam", 0.0) or 0.0),
        theta_low=float(theta_low),
        theta_high=float(theta_high),
        rank_tol=float(rank_tol),
        abs_tol=float(abs_tol),
        rhs=rhs,
        B_metric=B_metric,
        compute_release=bool(compute_release),
        cache_hit=False,
    )


def block_metric_from_dense(
    B: Tensor,
    blocks: Sequence[Tensor | slice | tuple[int, int] | SPLAParameterBlock] | None = None,
) -> BlockMetric:
    """Build a BlockMetric from a dense SPD matrix and disjoint blocks."""

    n = int(B.shape[0])
    if blocks is None:
        raw_blocks: list[Any] = [torch.arange(n, device=B.device, dtype=torch.long)]
    else:
        raw_blocks = list(blocks)
    out_blocks: list[SPLAParameterBlock] = []
    seen = torch.zeros(n, device=B.device, dtype=torch.bool)
    for pos, raw in enumerate(raw_blocks):
        if isinstance(raw, SPLAParameterBlock):
            idx = raw.indices.to(device=B.device, dtype=torch.long).reshape(-1)
            identity = raw.identity
            metadata = raw.metadata
        elif isinstance(raw, slice):
            start, stop, step = raw.indices(n)
            idx = torch.arange(start, stop, step, device=B.device, dtype=torch.long)
            identity = ("slice", start, stop, step)
            metadata = {}
        elif isinstance(raw, tuple) and len(raw) == 2:
            start, stop = int(raw[0]), int(raw[1])
            idx = torch.arange(start, stop, device=B.device, dtype=torch.long)
            identity = ("slice", start, stop)
            metadata = {}
        else:
            idx = torch.as_tensor(raw, device=B.device, dtype=torch.long).reshape(-1)
            identity = ("block", pos)
            metadata = {}
        if idx.numel() == 0:
            continue
        if bool(seen.index_select(0, idx).any().item()):
            raise ValueError("BlockMetric blocks must be disjoint")
        seen.index_fill_(0, idx, True)
        H = B[idx[:, None], idx[None, :]]
        H = 0.5 * (H + H.mH)
        L = torch.linalg.cholesky(H)
        out_blocks.append(SPLAParameterBlock(indices=idx, identity=identity, metadata=dict(metadata), normal=H, chol=L))
    if not bool(seen.all().item()):
        missing = torch.nonzero(~seen, as_tuple=False).flatten()
        for j in missing.tolist():
            idx = torch.tensor([int(j)], device=B.device, dtype=torch.long)
            H = B[idx[:, None], idx[None, :]]
            L = torch.linalg.cholesky(H)
            out_blocks.append(SPLAParameterBlock(indices=idx, identity=("diag", int(j)), normal=H, chol=L))
    return BlockMetric(
        blocks=tuple(out_blocks),
        n=n,
        dtype=B.dtype,
        device=B.device,
        B_source="dense_block_metric",
        B_is_exact_for_active_preconditioner=True,
    )


def block_metric_from_parameter_blocks(
    blocks: Sequence[SPLAParameterBlock],
    *,
    n: int,
    dtype: torch.dtype,
    device: torch.device,
    source: str = "parameter_block_metric",
    exact_for_active_preconditioner: bool = True,
) -> BlockMetric:
    if not blocks:
        raise ValueError("at least one parameter block is required")
    seen = torch.zeros(int(n), device=device, dtype=torch.bool)
    normalized: list[SPLAParameterBlock] = []
    for block in blocks:
        idx = block.indices.to(device=device, dtype=torch.long).reshape(-1)
        if idx.numel() == 0:
            continue
        if bool(seen.index_select(0, idx).any().item()):
            raise ValueError("BlockMetric blocks must be disjoint")
        seen.index_fill_(0, idx, True)
        normal = None if block.normal is None else block.normal.to(device=device, dtype=dtype)
        chol = None if block.chol is None else block.chol.to(device=device, dtype=dtype)
        normalized.append(replace(block, indices=idx, normal=normal, chol=chol))
    if not bool(seen.all().item()):
        raise ValueError("BlockMetric blocks must cover all solved coordinates")
    return BlockMetric(
        blocks=tuple(normalized),
        n=int(n),
        dtype=dtype,
        device=device,
        B_source=str(source),
        B_is_exact_for_active_preconditioner=bool(exact_for_active_preconditioner),
    )


def _apply_A(A_op: Tensor | Callable[[Tensor], Tensor] | Any, X: Tensor) -> Tensor:
    if torch.is_tensor(A_op):
        return A_op @ X
    matmat = getattr(A_op, "matmat", None)
    if callable(matmat) and X.dim() == 2:
        return matmat(X)
    matvec = getattr(A_op, "matvec", None)
    if callable(matvec):
        if X.dim() == 1:
            return matvec(X)
        return torch.stack([matvec(X[:, j]) for j in range(int(X.shape[1]))], dim=1)
    if callable(A_op):
        if X.dim() == 1:
            return A_op(X)
        try:
            Y = A_op(X)
            if torch.is_tensor(Y) and Y.shape == X.shape:
                return Y
        except Exception:
            pass
        return torch.stack([A_op(X[:, j]) for j in range(int(X.shape[1]))], dim=1)
    raise TypeError("A_op must be a tensor, callable, or object with matvec/matmat")


def _metadata_for_projected_mode(
    candidate_metadata: Sequence[Mapping[str, Any]] | None,
    coeffs: Tensor,
) -> tuple[str, dict[str, Any]]:
    if not candidate_metadata:
        return "projected", {}
    if coeffs.numel() == 0:
        return "projected", {}
    j = int(torch.argmax(coeffs.abs()).item())
    if j >= len(candidate_metadata):
        return "projected", {}
    md = dict(candidate_metadata[j])
    source = str(md.get("source_kind", md.get("source", "projected")))
    return source, md


def certify_coarse_candidates(
    A_op: Tensor | Callable[[Tensor], Tensor] | Any,
    B_metric: BlockMetric,
    Z0: Tensor,
    *,
    theta_low: float,
    theta_high: float,
    residual_tol: float,
    rank_tol: float,
    abs_tol: float = 0.0,
    candidate_metadata: Sequence[Mapping[str, Any]] | None = None,
) -> CoarseSelectionResult:
    """B-orthonormalize, project, and certify coarse candidates."""

    diagnostics: dict[str, Any] = {
        "candidate_rank": int(Z0.shape[1]) if torch.is_tensor(Z0) and Z0.dim() == 2 else 0,
        "rank_after_B": 0,
        "admitted_rank": 0,
        "lower_rank": 0,
        "upper_rank": 0,
        "interval_certified_rank": 0,
        "theta_min": None,
        "theta_max": None,
        "residual_max": None,
        "residual_tol": float(residual_tol),
        "residual_hygiene_large_count": 0,
        "admitted_residual_hygiene_large_count": 0,
        "metric_source": str(getattr(B_metric, "B_source", "unknown_metric")),
        "metric_exact_for_active_preconditioner": bool(
            getattr(B_metric, "B_is_exact_for_active_preconditioner", True)
        ),
        "B_orthogonality_error": None,
    }
    rejection_counts: dict[str, int] = {}
    if not torch.is_tensor(Z0) or Z0.dim() != 2 or Z0.numel() == 0:
        return CoarseSelectionResult((), (), (), diagnostics, rejection_counts)
    Z = Z0.to(device=B_metric.device, dtype=B_metric.dtype)
    finite = torch.isfinite(Z).all(dim=0)
    norms = torch.linalg.vector_norm(torch.nan_to_num(Z), dim=0)
    keep0 = torch.nonzero(finite & (norms > 0.0), as_tuple=False).flatten()
    rejection_counts["nonfinite_or_tiny"] = int(Z.shape[1] - keep0.numel())
    if keep0.numel() == 0:
        return CoarseSelectionResult((), (), (), diagnostics, rejection_counts)
    Z = Z.index_select(1, keep0)
    if candidate_metadata is not None:
        meta0 = [dict(candidate_metadata[int(i)]) for i in keep0.tolist()]
    else:
        meta0 = None

    BZ = B_metric.matvec(Z)
    KB = 0.5 * (Z.mH @ BZ + BZ.mH @ Z)
    evals, V = torch.linalg.eigh(KB)
    emax = float(evals.real.max().clamp_min(0.0).item()) if evals.numel() else 0.0
    tol = max(float(abs_tol), float(rank_tol) * emax)
    keep = torch.nonzero(evals.real > tol, as_tuple=False).flatten()
    rejection_counts["rank_dependent"] = int(evals.numel() - keep.numel())
    if keep.numel() == 0:
        return CoarseSelectionResult((), (), (), diagnostics, rejection_counts)
    evals_k = evals.index_select(0, keep).real
    V_k = V.index_select(1, keep)
    Zhat = Z @ (V_k * evals_k.rsqrt().to(dtype=Z.dtype).view(1, -1))
    BZhat = B_metric.matvec(Zhat)
    diagnostics["rank_after_B"] = int(Zhat.shape[1])
    I = torch.eye(int(Zhat.shape[1]), dtype=Zhat.dtype, device=Zhat.device)
    diagnostics["B_orthogonality_error"] = float(torch.linalg.vector_norm(Zhat.mH @ BZhat - I).real.item())

    AZhat = _apply_A(A_op, Zhat)
    TZ = 0.5 * (Zhat.mH @ AZhat + AZhat.mH @ Zhat)
    theta, Y = torch.linalg.eigh(TZ)
    theta_r = theta.real
    diagnostics["theta_min"] = float(theta_r.min().item()) if theta_r.numel() else None
    diagnostics["theta_max"] = float(theta_r.max().item()) if theta_r.numel() else None
    Zritz = Zhat @ Y
    AZritz = AZhat @ Y
    BZritz = BZhat @ Y
    R = AZritz - BZritz * theta.to(dtype=AZritz.dtype).view(1, -1)
    BinvR = B_metric.solve(R)
    eta2 = (R.conj() * BinvR).sum(dim=0).real.clamp_min(0.0)
    eta = eta2.sqrt()
    diagnostics["residual_max"] = float(eta.max().item()) if eta.numel() else None
    modes: list[CertifiedCoarseMode] = []
    admitted: list[CertifiedCoarseMode] = []
    coeff_orig = V_k * evals_k.rsqrt().to(dtype=Z.dtype).view(1, -1)
    coeff_modes = coeff_orig @ Y
    for i in range(int(theta_r.numel())):
        th = float(theta_r[i].item())
        res = float(eta[i].item())
        finite_ok = bool(torch.isfinite(theta_r[i]).item()) and bool(torch.isfinite(eta[i]).item())
        tail = "lower" if th < float(theta_low) else ("upper" if th > float(theta_high) else "central")
        interval_certified = bool(
            finite_ok
            and (
                (tail == "lower" and th + res < float(theta_low))
                or (tail == "upper" and th - res > float(theta_high))
            )
        )
        source, md = _metadata_for_projected_mode(meta0, coeff_modes[:, i])
        exact_gauge = bool(md.get("exact_duplicate", False) or md.get("exact_mirror", False))
        if exact_gauge:
            md = dict(md)
            md["gauge_redundant"] = True
            md["gauge_policy"] = str(md.get("duplicate_action", "merge_or_prune"))
        mode = CertifiedCoarseMode(
            vector=Zritz[:, i].contiguous(),
            A_vector=AZritz[:, i].contiguous(),
            B_vector=BZritz[:, i].contiguous(),
            theta=th,
            residual=res,
            tail=tail,
            source_kind=source,
            metadata={
                **md,
                "interval_certified": bool(interval_certified),
                "residual_hygiene_ok": bool(res <= float(residual_tol)),
                "residual_tol": float(residual_tol),
                "metric_source": str(getattr(B_metric, "B_source", "unknown_metric")),
                "metric_exact_for_active_preconditioner": bool(
                    getattr(B_metric, "B_is_exact_for_active_preconditioner", True)
                ),
            },
            selected=(not exact_gauge) and interval_certified,
            rejection_reason="exact_gauge_redundant" if exact_gauge else None,
        )
        modes.append(mode)
        if exact_gauge:
            rejection_counts["exact_gauge_redundant"] = rejection_counts.get("exact_gauge_redundant", 0) + 1
            continue
        if tail == "central":
            rejection_counts["damping_neutralized"] = rejection_counts.get("damping_neutralized", 0) + 1
            continue
        if not finite_ok:
            rejection_counts["nonfinite"] = rejection_counts.get("nonfinite", 0) + 1
            continue
        if res > float(residual_tol):
            rejection_counts["ritz_residual_hygiene_large"] = rejection_counts.get("ritz_residual_hygiene_large", 0) + 1
            diagnostics["residual_hygiene_large_count"] = int(diagnostics["residual_hygiene_large_count"]) + 1
        if not interval_certified:
            rejection_counts["outlier_interval_overlaps_band"] = rejection_counts.get("outlier_interval_overlaps_band", 0) + 1
            continue
        if res > float(residual_tol):
            rejection_counts["interval_certified_residual_hygiene_large"] = (
                rejection_counts.get("interval_certified_residual_hygiene_large", 0) + 1
            )
            diagnostics["admitted_residual_hygiene_large_count"] = int(
                diagnostics["admitted_residual_hygiene_large_count"]
            ) + 1
        admitted.append(mode)
    diagnostics["admitted_rank"] = int(len(admitted))
    diagnostics["interval_certified_rank"] = int(len(admitted))
    diagnostics["lower_rank"] = sum(1 for m in admitted if m.tail == "lower")
    diagnostics["upper_rank"] = sum(1 for m in admitted if m.tail == "upper")
    return CoarseSelectionResult(tuple(modes), tuple(admitted), tuple(admitted), diagnostics, rejection_counts)


def select_budgeted_modes(
    result: CoarseSelectionResult,
    *,
    rank_cap: int,
    strategy: str = "condition",
) -> CoarseSelectionResult:
    """Select lower/upper certified modes under a hard coarse-rank cap."""

    cap = max(0, int(rank_cap))
    admitted = list(result.admitted_modes)
    if cap >= len(admitted):
        return result
    lower = sorted([m for m in admitted if m.tail == "lower"], key=lambda m: m.theta)
    upper = sorted([m for m in admitted if m.tail == "upper"], key=lambda m: m.theta, reverse=True)
    strategy_key = str(strategy or "condition").lower()
    if strategy_key in {"distance", "magnitude", "extreme", "extremeness"}:
        def score_mode(m: CertifiedCoarseMode) -> tuple[float, int, float]:
            tail_bias = 1 if m.tail == "lower" else 0
            return (abs(float(m.theta) - 1.0), tail_bias, abs(float(m.theta)))

        selected = sorted(admitted, key=score_mode, reverse=True)[:cap]
    elif strategy_key in {"log_distance", "log_extreme", "log_extremeness"}:
        def score_mode(m: CertifiedCoarseMode) -> tuple[float, int, float]:
            theta = max(float(m.theta), 1e-300)
            tail_bias = 1 if m.tail == "lower" else 0
            return (abs(torch.log(torch.tensor(theta)).item()), tail_bias, abs(float(m.theta) - 1.0))

        selected = sorted(admitted, key=score_mode, reverse=True)[:cap]
    elif strategy_key in {"lower_first", "lower"}:
        selected = (lower + upper)[:cap]
    elif strategy_key in {"upper_first", "upper"}:
        selected = (upper + lower)[:cap]
    elif strategy_key in {"predicted_time", "time", "cost", "solve_time"}:
        def predicted_iters(kappa: float) -> float:
            k = max(1.0, float(kappa))
            if k <= 1.0 + 1e-14:
                return 1.0
            root = k**0.5
            denom = torch.log(torch.tensor((root + 1.0) / max(root - 1.0, 1e-300))).item()
            if not torch.isfinite(torch.tensor(denom)) or denom <= 0.0:
                return float("inf")
            return float(torch.log(torch.tensor(2.0 / 1e-6)).item() / denom)

        best_score: tuple[float, float, int, int] | None = None
        best_counts: tuple[int, int] | None = None
        for l_count in range(0, min(len(lower), cap) + 1):
            for u_count in range(0, min(len(upper), cap - l_count) + 1):
                if l_count + u_count == 0 and admitted:
                    continue
                rem_low = lower[l_count].theta if l_count < len(lower) else 1.0
                rem_high = upper[u_count].theta if u_count < len(upper) else 1.0
                denom = max(min(1.0, float(rem_low)), 1e-300)
                kappa = max(1.0, float(rem_high)) / denom
                r = l_count + u_count
                setup_cost = float(r)
                apply_cost = 1.0 + 0.05 * float(r)
                total = setup_cost + predicted_iters(kappa) * apply_cost
                score = (float(total), float(kappa), int(r), -int(l_count))
                if best_score is None or score < best_score:
                    best_score = score
                    best_counts = (int(l_count), int(u_count))
        if best_counts is None:
            selected = []
        else:
            l_count, u_count = best_counts
            selected = lower[:l_count] + upper[:u_count]
    else:
        best: tuple[float, int, int] | None = None
        best_score: tuple[float, int, int] | None = None
        for l_count in range(0, min(len(lower), cap) + 1):
            for u_count in range(0, min(len(upper), cap - l_count) + 1):
                if l_count + u_count == 0 and admitted:
                    continue
                rem_low = lower[l_count].theta if l_count < len(lower) else 1.0
                rem_high = upper[u_count].theta if u_count < len(upper) else 1.0
                denom = max(min(1.0, float(rem_low)), 1e-300)
                kappa = max(1.0, float(rem_high)) / denom
                # Deterministic tie-breaks: smaller kappa, fewer columns, then more lower-tail protection.
                score = (float(kappa), l_count + u_count, -l_count)
                if best_score is None or score < best_score:
                    best = (float(kappa), int(l_count), int(u_count))
                    best_score = score
        if best is None:
            selected = []
        else:
            _kappa, l_count, u_count = best
            selected = lower[:l_count] + upper[:u_count]
    selected_ids = {id(m) for m in selected}
    modes = tuple(
        m if id(m) in selected_ids else replace(m, selected=False, rejection_reason="rank_cap_eviction")
        for m in result.modes
    )
    admitted_marked = tuple(
        m if id(m) in selected_ids else replace(m, selected=False, rejection_reason="rank_cap_eviction")
        for m in admitted
    )
    counts = dict(result.rejection_counts)
    counts["rank_cap_eviction"] = max(0, len(admitted) - len(selected))
    diagnostics = dict(result.diagnostics)
    diagnostics["selected_rank"] = int(len(selected))
    diagnostics["rank_cap"] = int(cap)
    diagnostics["selection_strategy"] = strategy_key
    return CoarseSelectionResult(modes, admitted_marked, tuple(selected), diagnostics, counts)
