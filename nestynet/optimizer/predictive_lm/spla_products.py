# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch

from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

Tensor = torch.Tensor


@dataclass(frozen=True)
class SPLAWeightedJacobianBatch:
    """One weighted local Jacobian batch mapped into current solve coordinates."""

    local_jacobian: Tensor
    local_cols: Tensor
    solve_cols: Tensor
    col_scale: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        J = self.local_jacobian
        if J.dim() != 2:
            raise ValueError("local_jacobian must be a 2-D row-by-local-parameter matrix")
        local_cols = self.local_cols.to(device=J.device, dtype=torch.long).reshape(-1)
        solve_cols = self.solve_cols.to(device=J.device, dtype=torch.long).reshape(-1)
        col_scale = self.col_scale.to(device=J.device, dtype=J.real.dtype).reshape(-1)
        if int(local_cols.numel()) != int(solve_cols.numel()) or int(local_cols.numel()) != int(col_scale.numel()):
            raise ValueError("local_cols, solve_cols, and col_scale must have matching lengths")
        if int(local_cols.numel()) > 0:
            if bool(((local_cols < 0) | (local_cols >= int(J.shape[1]))).any().item()):
                raise ValueError("local_cols out of bounds")
            if bool((solve_cols < 0).any().item()):
                raise ValueError("solve_cols out of bounds")
        object.__setattr__(self, "local_jacobian", J.contiguous())
        object.__setattr__(self, "local_cols", local_cols.contiguous())
        object.__setattr__(self, "solve_cols", solve_cols.contiguous())
        object.__setattr__(self, "col_scale", col_scale.contiguous())

    @property
    def row_count(self) -> int:
        return int(self.local_jacobian.shape[0])

    @property
    def active_col_count(self) -> int:
        return int(self.solve_cols.numel())

    def scaled_local_jacobian(self, *, dtype: Optional[torch.dtype] = None, device: Optional[torch.device] = None) -> Tensor:
        J = self.local_jacobian
        if device is not None or dtype is not None:
            J = J.to(device=device or J.device, dtype=dtype or J.dtype)
        if self.active_col_count == 0:
            return J.new_zeros((int(J.shape[0]), 0))
        local_cols = self.local_cols.to(device=J.device, dtype=torch.long)
        scale = self.col_scale.to(device=J.device, dtype=J.real.dtype).to(dtype=J.dtype)
        return J.index_select(1, local_cols) * scale.reshape(1, -1)


@dataclass(frozen=True)
class SPLAWeightedProductBatch:
    """One weighted local Jacobian batch represented by provider JVP/VJP products."""

    n: int
    row_count: int
    solve_cols: Tensor
    col_scale: Tensor
    apply_jz: Callable[[Tensor], Tensor]
    apply_jt: Callable[[Tensor], Tensor]
    apply_normal: Optional[Callable[[Tensor], Tensor]] = None
    apply_selected_normal: Optional[Callable[[Tensor], Tensor]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = int(self.n)
        row_count = int(self.row_count)
        if n <= 0:
            raise ValueError("n must be positive")
        if row_count <= 0:
            raise ValueError("row_count must be positive")
        solve_cols = self.solve_cols.to(dtype=torch.long).reshape(-1)
        col_scale = self.col_scale.reshape(-1)
        if int(solve_cols.numel()) != int(col_scale.numel()):
            raise ValueError("solve_cols and col_scale must have matching lengths")
        if int(solve_cols.numel()) > 0:
            if bool(((solve_cols < 0) | (solve_cols >= n)).any().item()):
                raise ValueError("solve_cols out of bounds")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "row_count", row_count)
        object.__setattr__(self, "solve_cols", solve_cols.contiguous())
        object.__setattr__(self, "col_scale", col_scale.contiguous())

    @property
    def active_col_count(self) -> int:
        return int(self.solve_cols.numel())

    def JZ(self, Z: Tensor) -> Tensor:
        if Z.dim() == 1:
            Z = Z.reshape(-1, 1)
        if int(Z.shape[0]) != int(self.n):
            raise ValueError("product input has wrong leading dimension")
        out = self.apply_jz(Z)
        if out.dim() == 1:
            out = out.reshape(-1, 1)
        if int(out.shape[0]) != int(self.row_count):
            raise ValueError("provider JVP returned the wrong row count")
        return out

    def JT(self, Y: Tensor) -> Tensor:
        if Y.dim() == 1:
            Y = Y.reshape(-1, 1)
        if int(Y.shape[0]) != int(self.row_count):
            raise ValueError("transpose product input has wrong leading dimension")
        out = self.apply_jt(Y)
        if out.dim() == 1:
            out = out.reshape(-1, 1)
        if int(out.shape[0]) != int(self.n):
            raise ValueError("provider VJP returned the wrong solve dimension")
        return out

    def normal_product(self, Z: Tensor) -> Tensor:
        if self.apply_normal is None:
            raise AttributeError("weighted product batch has no normal-product backend")
        if Z.dim() == 1:
            Z = Z.reshape(-1, 1)
        if int(Z.shape[0]) != int(self.n):
            raise ValueError("normal-product input has wrong leading dimension")
        out = self.apply_normal(Z)
        if out.dim() == 1:
            out = out.reshape(-1, 1)
        if int(out.shape[0]) != int(self.n):
            raise ValueError("normal-product backend returned the wrong solve dimension")
        return out

    def selected_normal(self, indices: Tensor) -> Tensor:
        if self.apply_selected_normal is None:
            raise AttributeError("weighted product batch has no selected-normal backend")
        idx = indices.to(dtype=torch.long).reshape(-1)
        out = self.apply_selected_normal(idx)
        if out.dim() != 2 or int(out.shape[0]) != int(idx.numel()) or int(out.shape[1]) != int(idx.numel()):
            raise ValueError("selected-normal backend returned the wrong shape")
        return out


@dataclass(frozen=True)
class SPLAProductContext:
    """
    Exact products for one SPLA/LM linearization.

    The context can be backed by dense weighted residual rows, materialized
    local streaming batches, or provider JVP/VJP products.  Dense rows are a
    small-system oracle; the streaming/product backends provide the same
    operations without materializing the global row matrix.
    """

    n: int
    dtype: torch.dtype
    device: torch.device
    lam: float
    damping_diag: Tensor
    dense_rows: Optional[Tensor] = None
    batches: Sequence[SPLAWeightedJacobianBatch] = ()
    product_batches: Sequence[SPLAWeightedProductBatch] = ()
    prior_matrix: Optional[Tensor] = None
    weight_space: str = "full_lm_operator"
    rows_are_sqrt_weighted: bool = True
    source: str = "dense_weighted_residual_rows"
    dense_oracle: bool = True

    def __post_init__(self) -> None:
        n = int(self.n)
        if n <= 0:
            raise ValueError("SPLAProductContext requires a positive solve dimension")
        D = self.damping_diag.to(device=self.device).real.reshape(-1)
        if int(D.numel()) != n:
            raise ValueError("damping_diag must have one entry per solve coordinate")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "damping_diag", D)
        if self.dense_rows is not None:
            J = self.dense_rows.to(device=self.device, dtype=self.dtype)
            if J.dim() != 2 or int(J.shape[1]) != n:
                raise ValueError("dense_rows must be a row-by-solve-coordinate matrix")
            object.__setattr__(self, "dense_rows", J)
        if self.prior_matrix is not None:
            P = self.prior_matrix.to(device=self.device, dtype=self.dtype)
            if P.dim() != 2 or int(P.shape[0]) != n or int(P.shape[1]) != n:
                raise ValueError("prior_matrix must be an n-by-n solve-coordinate matrix")
            object.__setattr__(self, "prior_matrix", 0.5 * (P + P.mH))
        object.__setattr__(self, "weight_space", str(self.weight_space or "full_lm_operator"))
        object.__setattr__(self, "rows_are_sqrt_weighted", bool(self.rows_are_sqrt_weighted))
        object.__setattr__(
            self,
            "batches",
            tuple(
                batch
                for batch in self.batches
                if isinstance(batch, SPLAWeightedJacobianBatch) and batch.row_count > 0
            ),
        )
        object.__setattr__(
            self,
            "product_batches",
            tuple(
                batch
                for batch in self.product_batches
                if isinstance(batch, SPLAWeightedProductBatch) and batch.row_count > 0
            ),
        )

    @property
    def row_count(self) -> int:
        if self.dense_rows is not None:
            return int(self.dense_rows.shape[0])
        return int(sum(batch.row_count for batch in self.batches) + sum(batch.row_count for batch in self.product_batches))

    def require_dense_rows(self) -> Tensor:
        if self.dense_rows is None:
            raise RuntimeError("SPLA product context has no dense oracle rows")
        return self.dense_rows

    def _as_matrix(self, Z: Tensor) -> tuple[Tensor, bool]:
        vec = Z.dim() == 1
        Zm = Z.reshape(-1, 1) if vec else Z
        if int(Zm.shape[0]) != int(self.n):
            raise ValueError("product input has wrong leading dimension")
        return Zm.to(device=self.device, dtype=self.dtype), vec

    def damping_product(self, Z: Tensor) -> Tensor:
        Zm, vec = self._as_matrix(Z)
        Y = self.damping_diag.to(dtype=Zm.dtype).reshape(-1, 1) * Zm
        return Y.reshape(-1) if vec else Y

    def JZ(self, Z: Tensor) -> Tensor:
        Zm, vec = self._as_matrix(Z)
        if self.dense_rows is not None:
            Y = self.dense_rows @ Zm
        elif self.batches or self.product_batches:
            parts: list[Tensor] = []
            for batch in self.batches:
                Jb = batch.scaled_local_jacobian(dtype=Zm.dtype, device=Zm.device)
                if batch.active_col_count == 0:
                    parts.append(Zm.new_zeros((batch.row_count, int(Zm.shape[1]))))
                    continue
                solve_cols = batch.solve_cols.to(device=Zm.device, dtype=torch.long)
                parts.append(Jb @ Zm.index_select(0, solve_cols))
            parts.extend(batch.JZ(Zm).to(device=Zm.device, dtype=Zm.dtype) for batch in self.product_batches)
            Y = torch.cat(parts, dim=0) if parts else Zm.new_zeros((0, int(Zm.shape[1])))
        else:
            raise RuntimeError("SPLA product context has no weighted Jacobian products")
        return Y.reshape(-1) if vec else Y

    def JT(self, Y: Tensor) -> Tensor:
        vec = Y.dim() == 1
        Ym = Y.reshape(-1, 1) if vec else Y
        if int(Ym.shape[0]) != int(self.row_count):
            raise ValueError("transpose product input has wrong leading dimension")
        Ym = Ym.to(device=self.device, dtype=self.dtype)
        if self.dense_rows is not None:
            out = self.dense_rows.mH @ Ym
        elif self.batches or self.product_batches:
            out = Ym.new_zeros((int(self.n), int(Ym.shape[1])))
            row0 = 0
            for batch in self.batches:
                row1 = row0 + batch.row_count
                if batch.active_col_count > 0:
                    Jb = batch.scaled_local_jacobian(dtype=Ym.dtype, device=Ym.device)
                    solve_cols = batch.solve_cols.to(device=Ym.device, dtype=torch.long)
                    contrib = Jb.mH @ Ym[row0:row1]
                    out.index_add_(0, solve_cols, contrib)
                row0 = row1
            for batch in self.product_batches:
                row1 = row0 + batch.row_count
                out = out + batch.JT(Ym[row0:row1]).to(device=Ym.device, dtype=Ym.dtype)
                row0 = row1
        else:
            raise RuntimeError("SPLA product context has no weighted Jacobian products")
        return out.reshape(-1) if vec else out

    def JTJ(self, Z: Tensor) -> Tensor:
        return self.JT(self.JZ(Z))

    def prior_product(self, Z: Tensor) -> Tensor:
        Zm, vec = self._as_matrix(Z)
        if self.prior_matrix is None:
            out = torch.zeros_like(Zm)
        else:
            out = self.prior_matrix @ Zm
        return out.reshape(-1) if vec else out

    def A0(self, Z: Tensor) -> Tensor:
        Zm, vec = self._as_matrix(Z)
        out = self.JTJ(Zm)
        if self.prior_matrix is not None:
            out = out + self.prior_matrix @ Zm
        return out.reshape(-1) if vec else out

    def A_lambda(self, Z: Tensor) -> Tensor:
        Zm, vec = self._as_matrix(Z)
        out = self.A0(Zm)
        if float(self.lam) != 0.0:
            out = out + float(self.lam) * self.damping_product(Zm)
        return out.reshape(-1) if vec else out

    def projected_jtj(self, Z: Tensor) -> Tensor:
        Zm, _vec = self._as_matrix(Z)
        return Zm.mH @ self.A0(Zm)

    def projected_damping(self, Z: Tensor) -> Tensor:
        Zm, _vec = self._as_matrix(Z)
        return Zm.mH @ self.damping_product(Zm)

    def projected_A_lambda(self, Z: Tensor) -> Tensor:
        out = self.projected_jtj(Z)
        if float(self.lam) != 0.0:
            out = out + float(self.lam) * self.projected_damping(Z)
        return out

    def dense_oracle_rows(self) -> Tensor:
        """Return dense rows, constructing them from streaming batches if needed."""
        if self.dense_rows is not None:
            return self.dense_rows
        if not self.batches and not self.product_batches:
            raise RuntimeError("SPLA product context has no rows to densify")
        if self.product_batches:
            eye = torch.eye(int(self.n), dtype=self.dtype, device=self.device)
            return self.JZ(eye)
        parts: list[Tensor] = []
        for batch in self.batches:
            Jsolve = torch.zeros(batch.row_count, int(self.n), dtype=self.dtype, device=self.device)
            if batch.active_col_count > 0:
                solve_cols = batch.solve_cols.to(device=self.device, dtype=torch.long)
                Jsolve.index_copy_(1, solve_cols, batch.scaled_local_jacobian(dtype=self.dtype, device=self.device))
            parts.append(Jsolve)
        return torch.cat(parts, dim=0) if parts else torch.zeros(0, int(self.n), dtype=self.dtype, device=self.device)

    def accumulate_block_normals(
        self,
        blocks: Sequence[SPLAParameterBlock],
        *,
        include_damping: bool = True,
    ) -> tuple[Tensor, list[Tensor]]:
        """Accumulate diagonal and principal block matrices without dense global rows."""
        if not blocks:
            raise ValueError("at least one SPLA block is required")
        real_dtype = torch.empty((), dtype=self.dtype, device=self.device).real.dtype
        diag = torch.zeros(int(self.n), dtype=real_dtype, device=self.device)
        normals = [
            torch.zeros(
                int(block.indices.numel()),
                int(block.indices.numel()),
                dtype=self.dtype,
                device=self.device,
            )
            for block in blocks
        ]
        block_id = torch.full((int(self.n),), -1, dtype=torch.long, device=self.device)
        block_pos = torch.full((int(self.n),), -1, dtype=torch.long, device=self.device)
        for bid, block in enumerate(blocks):
            idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
            pos = torch.arange(int(idx.numel()), device=self.device, dtype=torch.long)
            block_id.index_fill_(0, idx, int(bid))
            block_pos.index_copy_(0, idx, pos)

        if self.dense_rows is not None:
            diag = (self.dense_rows.abs() * self.dense_rows.abs()).sum(dim=0).real
            for bid, block in enumerate(blocks):
                idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
                Js = self.dense_rows.index_select(1, idx)
                normals[bid] = Js.mH @ Js
        else:
            if not self.batches and not self.product_batches:
                raise RuntimeError("SPLA product context has no weighted Jacobian products")
            for batch in self.batches:
                if batch.active_col_count == 0:
                    continue
                Jb = batch.scaled_local_jacobian(dtype=self.dtype, device=self.device)
                solve_cols = batch.solve_cols.to(device=self.device, dtype=torch.long)
                diag.index_add_(0, solve_cols, (Jb.abs() * Jb.abs()).sum(dim=0).real)
                ids = block_id.index_select(0, solve_cols)
                valid_ids = torch.unique(ids[ids >= 0])
                for bid_t in valid_ids.tolist():
                    mask = ids == int(bid_t)
                    if not bool(mask.any().item()):
                        continue
                    local = torch.nonzero(mask, as_tuple=False).flatten()
                    pos = block_pos.index_select(0, solve_cols.index_select(0, local))
                    Jsub = Jb.index_select(1, local)
                    Hsub = Jsub.mH @ Jsub
                    normals[int(bid_t)].index_put_((pos[:, None], pos[None, :]), Hsub, accumulate=True)
            for bid, block in enumerate(blocks):
                idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
                basis = torch.zeros(int(self.n), int(idx.numel()), dtype=self.dtype, device=self.device)
                if int(idx.numel()) > 0:
                    basis.index_copy_(0, idx, torch.eye(int(idx.numel()), dtype=self.dtype, device=self.device))
                product_parts = [
                    batch.JZ(basis).to(device=self.device, dtype=self.dtype)
                    for batch in self.product_batches
                ]
                Jbasis = (
                    torch.cat(product_parts, dim=0)
                    if product_parts
                    else torch.zeros(0, int(idx.numel()), dtype=self.dtype, device=self.device)
                )
                H = Jbasis.mH @ Jbasis
                normals[bid] = normals[bid] + H
                diag.index_add_(0, idx, torch.diagonal(H).real)

        if self.prior_matrix is not None:
            P = self.prior_matrix
            diag = diag + torch.diagonal(P).real
            for bid, block in enumerate(blocks):
                idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
                normals[bid] = normals[bid] + P.index_select(0, idx).index_select(1, idx)

        if include_damping and float(self.lam) != 0.0:
            damp = float(self.lam) * self.damping_diag.to(device=self.device).real
            diag = diag + damp
            for bid, block in enumerate(blocks):
                idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
                normals[bid] = normals[bid] + torch.diag(damp.index_select(0, idx).to(dtype=self.dtype))
        return diag, normals

    def accumulate_principal_normal(
        self,
        indices: Tensor,
        *,
        include_damping: bool = True,
        product_chunk_cols: int = 1,
    ) -> Tensor:
        """Accumulate an exact principal block on selected solve coordinates.

        This is the hard-coordinate Schur assembly primitive.  It accumulates
        only selected columns from each weighted residual batch and never
        materializes the global row-by-parameter Jacobian.
        """
        idx = indices.to(device=self.device, dtype=torch.long).reshape(-1).contiguous()
        h = int(idx.numel())
        if h <= 0:
            raise ValueError("principal normal requires at least one selected coordinate")
        if bool(((idx < 0) | (idx >= int(self.n))).any().item()):
            raise ValueError("principal normal index out of bounds")
        if int(torch.unique(idx).numel()) != h:
            raise ValueError("principal normal indices must be unique")
        pos_map = torch.full((int(self.n),), -1, dtype=torch.long, device=self.device)
        pos_map.index_copy_(0, idx, torch.arange(h, dtype=torch.long, device=self.device))
        H = torch.zeros(h, h, dtype=self.dtype, device=self.device)
        principal_source = "none"
        used_provider_selected = False
        used_provider_normal = False
        used_provider_jz = False
        used_streamed_rows = False

        if self.dense_rows is not None:
            JH = self.dense_rows.index_select(1, idx)
            H = H + JH.mH @ JH
            principal_source = "dense_weighted_residual_rows"
        else:
            if not self.batches and not self.product_batches:
                raise RuntimeError("SPLA product context has no weighted Jacobian products")
            for batch in self.batches:
                if batch.active_col_count == 0:
                    continue
                solve_cols = batch.solve_cols.to(device=self.device, dtype=torch.long)
                selected_pos = pos_map.index_select(0, solve_cols)
                active = selected_pos >= 0
                if not bool(active.any().item()):
                    continue
                batch_cols = torch.nonzero(active, as_tuple=False).flatten()
                hpos = selected_pos.index_select(0, batch_cols)
                Jb = batch.scaled_local_jacobian(dtype=self.dtype, device=self.device).index_select(1, batch_cols)
                Hsub = Jb.mH @ Jb
                H.index_put_((hpos[:, None], hpos[None, :]), Hsub, accumulate=True)
                used_streamed_rows = True
            for batch in self.product_batches:
                solve_cols = batch.solve_cols.to(device=self.device, dtype=torch.long)
                selected_pos = pos_map.index_select(0, solve_cols)
                active = selected_pos >= 0
                if not bool(active.any().item()):
                    continue
                active_solve = solve_cols.index_select(0, torch.nonzero(active, as_tuple=False).flatten())
                active_hpos = pos_map.index_select(0, active_solve)
                order = torch.argsort(active_hpos)
                active_solve = active_solve.index_select(0, order)
                active_hpos = active_hpos.index_select(0, order)
                chunk = max(1, int(product_chunk_cols))
                used_normal_product = False
                used_selected_normal = False
                if getattr(batch, "apply_selected_normal", None) is not None:
                    try:
                        Hsub = batch.selected_normal(active_solve).to(device=self.device, dtype=self.dtype)
                        H.index_put_((active_hpos[:, None], active_hpos[None, :]), Hsub, accumulate=True)
                        used_selected_normal = True
                        used_provider_selected = True
                    except (AttributeError, NotImplementedError):
                        used_selected_normal = False
                if used_selected_normal:
                    continue
                if getattr(batch, "apply_normal", None) is not None:
                    try:
                        for start in range(0, int(active_solve.numel()), chunk):
                            stop = min(int(active_solve.numel()), start + chunk)
                            cols_chunk = active_solve[start:stop]
                            hpos_chunk = active_hpos[start:stop]
                            basis = torch.zeros(int(self.n), int(cols_chunk.numel()), dtype=self.dtype, device=self.device)
                            basis.index_copy_(
                                0,
                                cols_chunk,
                                torch.eye(int(cols_chunk.numel()), dtype=self.dtype, device=self.device),
                            )
                            normal_cols = batch.normal_product(basis).to(device=self.device, dtype=self.dtype)
                            Hsub = normal_cols.index_select(0, active_solve)
                            H.index_put_((active_hpos[:, None], hpos_chunk[None, :]), Hsub, accumulate=True)
                        used_normal_product = True
                        used_provider_normal = True
                    except (AttributeError, NotImplementedError):
                        used_normal_product = False
                if used_normal_product:
                    continue
                cols: list[Tensor] = []
                for start in range(0, int(active_solve.numel()), chunk):
                    stop = min(int(active_solve.numel()), start + chunk)
                    cols_chunk = active_solve[start:stop]
                    basis = torch.zeros(int(self.n), int(cols_chunk.numel()), dtype=self.dtype, device=self.device)
                    basis.index_copy_(
                        0,
                        cols_chunk,
                        torch.eye(int(cols_chunk.numel()), dtype=self.dtype, device=self.device),
                    )
                    cols.append(batch.JZ(basis).to(device=self.device, dtype=self.dtype))
                if not cols:
                    continue
                JH_active = torch.cat(cols, dim=1)
                Hsub = JH_active.mH @ JH_active
                H.index_put_((active_hpos[:, None], active_hpos[None, :]), Hsub, accumulate=True)
                used_provider_jz = True
            if used_provider_selected:
                principal_source = "provider_selected_normal"
            elif used_provider_normal:
                principal_source = "provider_normal_product"
            elif used_provider_jz:
                principal_source = "provider_jz_products"
            elif used_streamed_rows:
                principal_source = "streamed_weighted_residual_rows"

        if self.prior_matrix is not None:
            H = H + self.prior_matrix.index_select(0, idx).index_select(1, idx)
        if include_damping and float(self.lam) != 0.0:
            damp = float(self.lam) * self.damping_diag.to(device=self.device).real.index_select(0, idx)
            H = H + torch.diag(damp.to(dtype=self.dtype))
        object.__setattr__(self, "_last_principal_normal_source", principal_source)
        return 0.5 * (H + H.mH)

    def B_lambda_matvec(self, X: Tensor, blocks: Sequence[SPLAParameterBlock]) -> Tensor:
        """Apply the block metric implied by ``blocks`` to ``X``."""
        Xmat, vec = self._as_matrix(X)
        _diag, normals = self.accumulate_block_normals(blocks, include_damping=True)
        Y = torch.zeros_like(Xmat)
        for block, H in zip(blocks, normals):
            idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
            Y.index_copy_(0, idx, H @ Xmat.index_select(0, idx))
        return Y.reshape(-1) if vec else Y

    def B_lambda_solve(self, X: Tensor, blocks: Sequence[SPLAParameterBlock]) -> Tensor:
        """Solve the block metric implied by ``blocks`` against ``X``."""
        Xmat, vec = self._as_matrix(X)
        _diag, normals = self.accumulate_block_normals(blocks, include_damping=True)
        Y = torch.zeros_like(Xmat)
        for block, H in zip(blocks, normals):
            idx = block.indices.to(device=self.device, dtype=torch.long).reshape(-1)
            H = 0.5 * (H + H.mH)
            L, info = torch.linalg.cholesky_ex(H)
            if int(info.max().item()) != 0:
                raise RuntimeError("SPLA block metric solve requires SPD principal blocks")
            Y.index_copy_(0, idx, torch.cholesky_solve(Xmat.index_select(0, idx), L, upper=False))
        return Y.reshape(-1) if vec else Y
