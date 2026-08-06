# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch

Tensor = torch.Tensor


@dataclass(frozen=True)
class SPLAParameterBlock:
    """One disjoint parameter block in the current LM solved coordinates."""

    indices: Tensor
    identity: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    normal: Optional[Tensor] = None
    chol: Optional[Tensor] = None

    @property
    def parameter_count(self) -> int:
        return int(self.indices.numel())


@dataclass(frozen=True)
class SPLAOverlapDiagnostics:
    rho_gate: Optional[float] = None
    rho_lev: Optional[float] = None
    rho_gamma: Optional[float] = None
    rho_coherence: Optional[float] = None
    defect_exact: Optional[float] = None
    eig_min_exact: Optional[float] = None
    eig_max_exact: Optional[float] = None
    certified: bool = False
    certificate_kind: str = "none"
    block_count: int = 0
    row_count: int = 0
    gamma_lev: Optional[Tensor] = None
    coherence: Optional[Tensor] = None
    unavailable_reason: Optional[str] = None
    timings: dict[str, float] = field(default_factory=dict)

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "rho_gate": self.rho_gate,
            "rho_lev": self.rho_lev,
            "rho_gamma": self.rho_gamma,
            "rho_coherence": self.rho_coherence,
            "defect_exact": self.defect_exact,
            "eig_min_exact": self.eig_min_exact,
            "eig_max_exact": self.eig_max_exact,
            "certified": bool(self.certified),
            "certificate_kind": self.certificate_kind,
            "block_count": int(self.block_count),
            "row_count": int(self.row_count),
            "unavailable_reason": self.unavailable_reason,
            "timings": dict(self.timings),
        }


def _as_index_tensor(block: Any, *, n: int, device: torch.device) -> Tensor:
    if isinstance(block, slice):
        start, stop, step = block.indices(n)
        if step != 1:
            return torch.arange(start, stop, step, device=device, dtype=torch.long)
        return torch.arange(start, stop, device=device, dtype=torch.long)
    if isinstance(block, tuple) and len(block) == 2:
        start, stop = int(block[0]), int(block[1])
        return torch.arange(start, stop, device=device, dtype=torch.long)
    if isinstance(block, SPLAParameterBlock):
        return block.indices.to(device=device, dtype=torch.long).reshape(-1)
    if torch.is_tensor(block):
        return block.to(device=device, dtype=torch.long).reshape(-1)
    return torch.as_tensor(block, device=device, dtype=torch.long).reshape(-1)


def normalize_disjoint_blocks(blocks: Sequence[Any], *, n: int, device: torch.device) -> list[Tensor]:
    out: list[Tensor] = []
    seen = torch.zeros(n, device=device, dtype=torch.bool)
    for raw in blocks:
        idx = _as_index_tensor(raw, n=n, device=device)
        if idx.numel() == 0:
            raise ValueError("SPLA block has no parameters")
        if bool(((idx < 0) | (idx >= n)).any().item()):
            raise ValueError("SPLA block index out of bounds")
        if int(torch.unique(idx).numel()) != int(idx.numel()):
            raise ValueError("SPLA block contains duplicate parameter indices")
        if bool(seen.index_select(0, idx).any().item()):
            raise ValueError("SPLA parameter blocks must be disjoint")
        idx = torch.sort(idx).values
        seen.index_fill_(0, idx, True)
        out.append(idx)
    if not bool(seen.all().item()):
        raise ValueError("SPLA parameter blocks must cover all solved coordinates")
    return out


def _chol_exact_spd(H: Tensor) -> Tensor:
    H = 0.5 * (H + H.mH)
    L, info = torch.linalg.cholesky_ex(H)
    if int(info.max().item()) != 0:
        raise ValueError("SPLA certificate unavailable: block normal is not SPD")
    return L


def block_normals_and_cholesky(
    J: Tensor,
    blocks: Sequence[Any],
    *,
    damping_diag: Optional[Tensor] = None,
    lam: float = 0.0,
    damping_only: bool = False,
) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
    if J.dim() != 2:
        raise ValueError("J must be a dense row-by-parameter matrix")
    m, n = int(J.shape[0]), int(J.shape[1])
    del m
    idx_blocks = normalize_disjoint_blocks(blocks, n=n, device=J.device)
    if damping_diag is None:
        D = torch.ones(n, dtype=J.real.dtype, device=J.device)
    else:
        D = damping_diag.to(device=J.device).real.reshape(-1)
        if int(D.numel()) != n:
            raise ValueError("damping_diag must have one entry per parameter")
    lam_f = float(lam)
    normals: list[Tensor] = []
    chols: list[Tensor] = []
    for idx in idx_blocks:
        Js = J.index_select(1, idx)
        if damping_only:
            if lam_f <= 0.0 or bool((D.index_select(0, idx) <= 0).any().item()):
                raise ValueError("damping-only certificate requires positive lambda and positive damping")
            B = torch.diag((lam_f * D.index_select(0, idx)).to(dtype=J.dtype))
        else:
            B = Js.mH @ Js
            if lam_f > 0.0:
                B = B + torch.diag((lam_f * D.index_select(0, idx)).to(dtype=J.dtype))
        L = _chol_exact_spd(B)
        normals.append(B)
        chols.append(L)
    return idx_blocks, normals, chols


def _cholesky_whitened_rows(Js: Tensor, L: Tensor) -> Tensor:
    X = torch.linalg.solve_triangular(L, Js.mH.contiguous(), upper=False, left=True)
    return X.mH.contiguous()


def _spectral_radius_hermitian_or_nonnegative(M: Tensor) -> float:
    if M.numel() == 0:
        return 0.0
    vals = torch.linalg.eigvals(M)
    return float(vals.abs().max().real.item())


def compute_overlap_diagnostics(
    J: Tensor,
    blocks: Sequence[Any],
    *,
    damping_diag: Optional[Tensor] = None,
    lam: float = 0.0,
    rho_gate: Optional[float] = None,
    certificate_kind: str = "full",
    build_graph: bool = True,
    compute_coherence: bool = True,
    compute_exact: bool = True,
    row_batch_size: Optional[int] = None,
) -> SPLAOverlapDiagnostics:
    mode = str(certificate_kind or "full").lower()
    if mode in {"off", "none", "disabled"}:
        return SPLAOverlapDiagnostics(
            rho_gate=rho_gate,
            certified=False,
            certificate_kind="none",
            unavailable_reason="certificate_mode_off",
        )
    if mode == "auto":
        mode = "damping_only"
    if mode not in {"full", "damping_only"}:
        return SPLAOverlapDiagnostics(
            rho_gate=rho_gate,
            certified=False,
            certificate_kind="none",
            unavailable_reason=f"unsupported_certificate_kind:{certificate_kind}",
        )
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        damping_only = mode == "damping_only"
        idx_blocks, normals, chols = block_normals_and_cholesky(
            J,
            blocks,
            damping_diag=damping_diag,
            lam=lam,
            damping_only=damping_only,
        )
        timings["block_normals_ms"] = 1000.0 * (time.perf_counter() - t0)
    except Exception as exc:
        return SPLAOverlapDiagnostics(
            rho_gate=rho_gate,
            certified=False,
            certificate_kind="none",
            unavailable_reason=str(exc),
            timings=timings,
        )

    m, n = int(J.shape[0]), int(J.shape[1])
    S = len(idx_blocks)
    delta = torch.zeros(S, dtype=J.real.dtype, device=J.device)
    gamma_graph = torch.zeros(S, S, dtype=J.real.dtype, device=J.device) if build_graph and S > 0 else None
    batch_size = m
    if row_batch_size is not None and int(row_batch_size) > 0:
        batch_size = max(1, int(row_batch_size))

    t_lev = time.perf_counter()
    for r0 in range(0, m, batch_size):
        r1 = min(m, r0 + batch_size)
        gamma_cols = []
        Jb = J[r0:r1, :]
        for idx, L in zip(idx_blocks, chols):
            Js = Jb.index_select(1, idx)
            W = _cholesky_whitened_rows(Js, L)
            gamma_cols.append(torch.linalg.vector_norm(W, dim=1).real)
        if not gamma_cols:
            continue
        GammaRows = torch.stack(gamma_cols, dim=1)
        q = GammaRows.sum(dim=1, keepdim=True)
        delta = delta + (GammaRows * (q - GammaRows)).sum(dim=0)
        if gamma_graph is not None:
            gamma_graph = gamma_graph + GammaRows.mT @ GammaRows
    timings["leverage_ms"] = 1000.0 * (time.perf_counter() - t_lev)
    rho_lev = float(delta.max().item()) if delta.numel() else 0.0

    t_graph = time.perf_counter()
    rho_gamma = None
    if gamma_graph is not None and gamma_graph.numel() > 0:
        gamma_graph.fill_diagonal_(0.0)
        rho_gamma = _spectral_radius_hermitian_or_nonnegative(gamma_graph)
    timings["gamma_graph_ms"] = 1000.0 * (time.perf_counter() - t_graph)

    C = None
    rho_C = None
    if compute_coherence and (not damping_only) and len(idx_blocks) > 0:
        t_coh = time.perf_counter()
        S = len(idx_blocks)
        C = torch.zeros(S, S, dtype=J.real.dtype, device=J.device)
        for s in range(S):
            Js = J.index_select(1, idx_blocks[s])
            Ls = chols[s]
            for t in range(S):
                if s == t:
                    continue
                Jt = J.index_select(1, idx_blocks[t])
                cross = Js.mH @ Jt
                Y = torch.linalg.solve_triangular(Ls, cross, upper=False, left=True)
                Z = torch.linalg.solve_triangular(chols[t], Y.mH.contiguous(), upper=False, left=True).mH
                C[s, t] = torch.linalg.matrix_norm(Z, ord=2).real
        rho_C = _spectral_radius_hermitian_or_nonnegative(C)
        timings["coherence_ms"] = 1000.0 * (time.perf_counter() - t_coh)

    defect = eig_min = eig_max = None
    if compute_exact and not damping_only:
        t_exact = time.perf_counter()
        A = J.mH @ J
        if lam > 0.0:
            if damping_diag is None:
                D = torch.ones(n, dtype=J.real.dtype, device=J.device)
            else:
                D = damping_diag.to(device=J.device).real.reshape(-1)
            A = A + torch.diag((float(lam) * D).to(dtype=J.dtype))
        Lbig = torch.zeros(n, n, dtype=J.dtype, device=J.device)
        for idx, L in zip(idx_blocks, chols):
            Lbig[idx[:, None], idx[None, :]] = L
        T = torch.linalg.solve_triangular(Lbig, A, upper=False, left=True)
        T = torch.linalg.solve_triangular(Lbig, T.mH.contiguous(), upper=False, left=True).mH
        T = 0.5 * (T + T.mH)
        I = torch.eye(n, dtype=J.dtype, device=J.device)
        defect = float(torch.linalg.matrix_norm(T - I, ord=2).real.item())
        eigs = torch.linalg.eigvalsh(T).real
        eig_min = float(eigs.min().item())
        eig_max = float(eigs.max().item())
        timings["exact_defect_ms"] = 1000.0 * (time.perf_counter() - t_exact)

    return SPLAOverlapDiagnostics(
        rho_gate=rho_gate,
        rho_lev=rho_lev,
        rho_gamma=rho_gamma,
        rho_coherence=rho_C,
        defect_exact=defect,
        eig_min_exact=eig_min,
        eig_max_exact=eig_max,
        certified=True,
        certificate_kind="damping_only" if mode == "damping_only" else "full",
        block_count=len(idx_blocks),
        row_count=m,
        gamma_lev=gamma_graph,
        coherence=C,
        timings=timings,
    )
