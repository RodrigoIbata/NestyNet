# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch


@dataclass(slots=True)
class SparseRowOperator:
    """Small sparse row-operator with efficient row/apply/adjoint operations.

    The operator stores rows as padded index/value tensors and supports both
    vector inputs ``(N,)`` and matrix inputs ``(N, O)`` where columns are
    treated independently.
    """

    indices: torch.Tensor
    values: torch.Tensor
    num_cols: int
    _mask: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.indices.ndim != 2 or self.values.ndim != 2:
            raise ValueError("SparseRowOperator indices/values must be rank-2 tensors")
        if self.indices.shape != self.values.shape:
            raise ValueError("SparseRowOperator indices/values must share the same shape")
        if int(self.num_cols) <= 0:
            raise ValueError("SparseRowOperator num_cols must be positive")
        self.num_cols = int(self.num_cols)
        self.indices = self.indices.long().contiguous()
        self.values = self.values.contiguous()
        valid = self.indices >= 0
        if valid.any():
            max_idx = int(self.indices[valid].max().item())
            if max_idx >= self.num_cols:
                raise ValueError(
                    f"SparseRowOperator index {max_idx} exceeds num_cols={self.num_cols}"
                )
        self._mask = valid.to(dtype=self.values.dtype)

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[tuple[Sequence[int] | torch.Tensor, Sequence[float] | torch.Tensor]],
        *,
        num_cols: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "SparseRowOperator":
        if not rows:
            raise ValueError("SparseRowOperator.from_rows requires at least one row")
        max_nnz = max(len(r[0]) for r in rows)
        if max_nnz <= 0:
            raise ValueError("SparseRowOperator.from_rows received an empty row")
        idx = torch.full((len(rows), max_nnz), -1, dtype=torch.long, device=device)
        val_dtype = dtype or torch.float64
        vals = torch.zeros((len(rows), max_nnz), dtype=val_dtype, device=device)
        for i, (cols_i, vals_i) in enumerate(rows):
            cols_t = torch.as_tensor(cols_i, dtype=torch.long, device=device).flatten()
            vals_t = torch.as_tensor(vals_i, dtype=val_dtype, device=device).flatten()
            if cols_t.numel() != vals_t.numel():
                raise ValueError("SparseRowOperator row indices/values length mismatch")
            if cols_t.numel() == 0:
                continue
            idx[i, : cols_t.numel()] = cols_t
            vals[i, : vals_t.numel()] = vals_t
        return cls(indices=idx, values=vals, num_cols=int(num_cols))

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @property
    def num_rows(self) -> int:
        return int(self.indices.shape[0])

    def to(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> "SparseRowOperator":
        return SparseRowOperator(
            indices=self.indices.to(device=device),
            values=self.values.to(device=device, dtype=dtype or self.values.dtype),
            num_cols=self.num_cols,
        )

    def _gather(self, x: torch.Tensor) -> torch.Tensor:
        idx = self.indices.clamp_min(0)
        if x.ndim == 1:
            gathered = x.index_select(0, idx.reshape(-1)).reshape(self.num_rows, -1)
            return gathered * self._mask
        if x.ndim == 2:
            cols = x.shape[1]
            gathered = x.index_select(0, idx.reshape(-1)).reshape(self.num_rows, -1, cols)
            return gathered * self._mask.unsqueeze(-1)
        raise ValueError("SparseRowOperator expects input rank 1 or 2")

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        gathered = self._gather(x)
        if x.ndim == 1:
            return (gathered * self.values).sum(dim=1)
        return (gathered * self.values.unsqueeze(-1)).sum(dim=1)

    def rmatvec(self, u: torch.Tensor) -> torch.Tensor:
        """Apply the Hermitian adjoint to one or more cotangent columns."""
        idx = self.indices.clamp_min(0)
        dtype = torch.promote_types(u.dtype, self.values.dtype)
        values_h = self.values.conj().to(dtype=dtype)
        mask = self._mask.to(dtype=dtype)
        if u.ndim == 1:
            out = torch.zeros(self.num_cols, device=u.device, dtype=dtype)
            contrib = values_h * u.to(dtype=dtype).unsqueeze(-1)
            out.scatter_add_(0, idx.reshape(-1), (contrib * mask).reshape(-1))
            return out
        if u.ndim == 2:
            out = torch.zeros(self.num_cols, u.shape[1], device=u.device, dtype=dtype)
            contrib = values_h.unsqueeze(-1) * u.to(dtype=dtype).unsqueeze(1)
            flat_idx = idx.reshape(-1, 1).expand(-1, u.shape[1])
            out.scatter_add_(
                0,
                flat_idx,
                (contrib * mask.unsqueeze(-1)).reshape(-1, u.shape[1]),
            )
            return out
        raise ValueError("SparseRowOperator expects cotangent rank 1 or 2")

    def gram_matvec(self, x: torch.Tensor) -> torch.Tensor:
        return self.rmatvec(self.matvec(x))

    def dense(self) -> torch.Tensor:
        out = torch.zeros(self.num_rows, self.num_cols, device=self.device, dtype=self.dtype)
        idx = self.indices.clamp_min(0)
        out.scatter_add_(1, idx, self.values * self._mask)
        return out

    def gram_dense(self) -> torch.Tensor:
        A = self.dense()
        return A.mH @ A

    def mean_gram_diagonal(self) -> float:
        diag = torch.zeros(
            self.num_cols,
            device=self.device,
            dtype=self.values.real.dtype,
        )
        idx = self.indices.clamp_min(0)
        vals2 = self.values.abs().square() * self._mask.real
        diag.scatter_add_(0, idx.reshape(-1), vals2.reshape(-1))
        if diag.numel() == 0:
            return 0.0
        return float(diag.mean().item())

    def scaled(self, factor: float) -> "SparseRowOperator":
        return SparseRowOperator(
            indices=self.indices,
            values=self.values * float(factor),
            num_cols=self.num_cols,
        )

    def coverage_normalized(self, target_mean_diag: float = 1.0, eps: float = 1e-12) -> "SparseRowOperator":
        cur = self.mean_gram_diagonal()
        if cur <= eps:
            return self
        scale = float(target_mean_diag / cur) ** 0.5
        return self.scaled(scale)

    def export_coo(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self.indices >= 0
        row = torch.arange(self.num_rows, device=self.device, dtype=torch.long).unsqueeze(1).expand_as(self.indices)
        return row[idx], self.indices[idx], self.values[idx]

    def iter_rows(self) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        for i in range(self.num_rows):
            mask = self.indices[i] >= 0
            yield self.indices[i][mask], self.values[i][mask]
