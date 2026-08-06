# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fixed linear response operators for observation modelling.

A :class:`ResponseOperator` is a fixed (parameter-independent) linear map
``A`` from ``Q`` latent model evaluations to ``M`` observed rows.  It is the
geometry half of the observation model: binning, masks/selection, PSF or LSF
convolution, and line-of-sight projection are all instances.  Statistical
structure (noise, likelihood family) lives in
:mod:`nestynet.adaptors.likelihoods`; the two are composed by
:class:`nestynet.adaptors.observation_model.ObservationModelProvider`.

The operator contract is ``matvec``/``rmatvec`` (apply ``A`` and its adjoint
``A^T``), on rank-1 inputs ``(Q,)`` or rank-2 inputs ``(Q, O)`` whose columns
are treated independently.  :class:`~nestynet.optimizer.sparse_row_operator.SparseRowOperator`
already satisfies the contract and is the workhorse implementation for sparse
rows (binning, masks, local kernels).

Operators are built once, from fixed nodes, and held fixed during
optimization: stochastic re-binning or resampled quadrature would corrupt the
trust ratios and secant geometry of the LM solve.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import torch

from nestynet.optimizer.sparse_row_operator import SparseRowOperator


@runtime_checkable
class ResponseOperator(Protocol):
    """Fixed linear map from Q latent evaluations to M observed rows."""

    @property
    def num_rows(self) -> int: ...

    @property
    def num_cols(self) -> int: ...

    def matvec(self, x: torch.Tensor) -> torch.Tensor: ...

    def rmatvec(self, u: torch.Tensor) -> torch.Tensor: ...


class IdentityResponse:
    """The trivial window: observed rows are the latent evaluations."""

    def __init__(self, n: int) -> None:
        if int(n) <= 0:
            raise ValueError("IdentityResponse requires a positive size")
        self._n = int(n)

    @property
    def num_rows(self) -> int:
        return self._n

    @property
    def num_cols(self) -> int:
        return self._n

    def _check(self, t: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t)
        if int(t.shape[0]) != self._n:
            raise ValueError(
                f"IdentityResponse expected leading dimension {self._n}, got {int(t.shape[0])}"
            )
        return t

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        return self._check(x)

    def rmatvec(self, u: torch.Tensor) -> torch.Tensor:
        return self._check(u)


class DenseResponse:
    """A dense response matrix ``A`` with shape ``(M, Q)``."""

    def __init__(self, matrix: torch.Tensor) -> None:
        A = torch.as_tensor(matrix)
        if A.ndim != 2:
            raise ValueError("DenseResponse expects a rank-2 matrix (M, Q)")
        self.matrix = A.contiguous()

    @property
    def num_rows(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def num_cols(self) -> int:
        return int(self.matrix.shape[1])

    def _aligned(self, t: torch.Tensor) -> torch.Tensor:
        return self.matrix.to(device=t.device, dtype=t.dtype)

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x)
        return self._aligned(x) @ x

    def rmatvec(self, u: torch.Tensor) -> torch.Tensor:
        u = torch.as_tensor(u)
        return self._aligned(u).mT @ u


class ComposedResponse:
    """Composition ``outer @ inner`` (e.g. PSF convolution followed by binning)."""

    def __init__(self, outer: ResponseOperator, inner: ResponseOperator) -> None:
        if int(inner.num_rows) != int(outer.num_cols):
            raise ValueError(
                "ComposedResponse: inner.num_rows "
                f"({int(inner.num_rows)}) must equal outer.num_cols ({int(outer.num_cols)})"
            )
        self.outer = outer
        self.inner = inner

    @property
    def num_rows(self) -> int:
        return int(self.outer.num_rows)

    @property
    def num_cols(self) -> int:
        return int(self.inner.num_cols)

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        return self.outer.matvec(self.inner.matvec(x))

    def rmatvec(self, u: torch.Tensor) -> torch.Tensor:
        return self.inner.rmatvec(self.outer.rmatvec(u))


def mask_response(
    keep: Sequence[int] | torch.Tensor,
    *,
    num_cols: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> SparseRowOperator:
    """Pure selection: one observed row per kept latent node."""
    keep_t = torch.as_tensor(keep, dtype=torch.long).reshape(-1)
    if keep_t.numel() == 0:
        raise ValueError("mask_response requires at least one kept index")
    if int(keep_t.min()) < 0 or int(keep_t.max()) >= int(num_cols):
        raise ValueError("mask_response indices out of range")
    rows = [([int(i)], [1.0]) for i in keep_t.tolist()]
    return SparseRowOperator.from_rows(rows, num_cols=int(num_cols), device=device, dtype=dtype)


def binning_response(
    node_cell: Sequence[int] | torch.Tensor,
    num_cells: int,
    *,
    node_weights: Sequence[float] | torch.Tensor | None = None,
    completeness: Sequence[float] | torch.Tensor | None = None,
    drop_empty: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[SparseRowOperator, torch.Tensor]:
    """Build a binning operator from a node-to-cell assignment.

    Row ``i`` of the operator integrates the latent field over cell ``i``:
    ``A_iq = w_q * C(x_q)`` for every latent node ``q`` assigned to cell ``i``.
    Quadrature weights carry the cell measure (and any exposure); the
    completeness/selection function folds in multiplicatively, so ``C = 0``
    regions simply drop out of the response.

    Parameters
    ----------
    node_cell : (Q,) integer tensor
        Cell index of each latent node; ``-1`` marks nodes outside every cell.
    num_cells : int
        Number of cells before empty-cell dropping.
    node_weights : (Q,) tensor, optional
        Quadrature weights (default 1).
    completeness : (Q,) tensor, optional
        Completeness evaluated at the latent nodes (default 1).
    drop_empty : bool
        Drop cells that received no (nonzero-weight) node.  A cell with no
        support has an undefined model prediction and must not contribute
        vacuous residual rows.

    Returns
    -------
    (operator, kept_cells)
        The operator has one row per kept cell; ``kept_cells`` maps row index
        back to the original cell index (identity when ``drop_empty=False``).
    """
    cell_t = torch.as_tensor(node_cell, dtype=torch.long).reshape(-1)
    q_nodes = int(cell_t.numel())
    if q_nodes == 0:
        raise ValueError("binning_response requires at least one latent node")
    if int(num_cells) <= 0:
        raise ValueError("binning_response requires num_cells > 0")
    if int(cell_t.max()) >= int(num_cells):
        raise ValueError("binning_response: node_cell index exceeds num_cells")

    w = torch.ones(q_nodes, dtype=dtype)
    if node_weights is not None:
        w = w * torch.as_tensor(node_weights, dtype=dtype).reshape(-1)
    if completeness is not None:
        w = w * torch.as_tensor(completeness, dtype=dtype).reshape(-1)
    if int(w.numel()) != q_nodes:
        raise ValueError("binning_response: node_weights/completeness must have one entry per node")

    per_cell: list[tuple[list[int], list[float]]] = [([], []) for _ in range(int(num_cells))]
    for q in range(q_nodes):
        c = int(cell_t[q])
        if c < 0:
            continue
        wq = float(w[q])
        if wq == 0.0:
            continue
        per_cell[c][0].append(q)
        per_cell[c][1].append(wq)

    if drop_empty:
        kept = [c for c in range(int(num_cells)) if per_cell[c][0]]
    else:
        kept = list(range(int(num_cells)))
    if not kept:
        raise ValueError("binning_response: every cell is empty after weighting")

    rows = []
    for c in kept:
        idx, vals = per_cell[c]
        if not idx:
            # explicit zero row for a kept-but-empty cell (drop_empty=False)
            idx, vals = [0], [0.0]
        rows.append((idx, vals))
    op = SparseRowOperator.from_rows(rows, num_cols=q_nodes, device=device, dtype=dtype)
    kept_t = torch.as_tensor(kept, dtype=torch.long, device=device)
    return op, kept_t


def convolution_response(
    kernel: Sequence[float] | torch.Tensor,
    q_nodes: int,
    *,
    normalize_rows: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> SparseRowOperator:
    """Banded PSF/LSF convolution on a regular 1D grid (linear boundaries).

    Row ``i`` is the centred kernel truncated at the grid edges (with
    ``normalize_rows=True`` each row is rescaled to the full kernel sum, so a
    flux-normalized kernel keeps unit response near the boundary).  Exact
    adjoint via the sparse-row machinery; preferred over the FFT operator for
    the narrow kernels typical of PSFs and for non-periodic domains.
    """
    k = torch.as_tensor(kernel, dtype=dtype).reshape(-1)
    if k.numel() % 2 != 1:
        raise ValueError("convolution_response expects an odd-length centred kernel")
    half = int(k.numel() // 2)
    q = int(q_nodes)
    ksum = float(k.sum())
    rows = []
    for i in range(q):
        lo, hi = max(0, i - half), min(q, i + half + 1)
        cols = list(range(lo, hi))
        vals = k[half - (i - lo) : half + (hi - i)].clone()
        if normalize_rows and float(vals.sum()) != 0.0:
            vals = vals * (ksum / float(vals.sum()))
        rows.append((cols, vals.tolist()))
    return SparseRowOperator.from_rows(rows, num_cols=q, device=device, dtype=dtype)


class FFTConvolutionResponse:
    """Circular convolution with a centred kernel via FFT.

    Adjoint = circular correlation (conjugate spectrum), exact to FFT
    round-off.  Use for wide kernels on periodic domains; for non-periodic
    boundaries prefer :func:`convolution_response`.
    """

    def __init__(self, kernel: Sequence[float] | torch.Tensor, q_nodes: int) -> None:
        k = torch.as_tensor(kernel, dtype=torch.float64).reshape(-1)
        if k.numel() % 2 != 1:
            raise ValueError("FFTConvolutionResponse expects an odd-length centred kernel")
        q = int(q_nodes)
        if k.numel() > q:
            raise ValueError("kernel longer than the grid")
        half = int(k.numel() // 2)
        padded = torch.zeros(q, dtype=k.dtype)
        padded[: half + 1] = k[half:]
        if half > 0:
            padded[-half:] = k[:half]
        self._q = q
        self._spectrum = torch.fft.rfft(padded)

    @property
    def num_rows(self) -> int:
        return self._q

    @property
    def num_cols(self) -> int:
        return self._q

    def _apply(self, x: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x)
        spec = spectrum.to(device=x.device)
        xf = torch.fft.rfft(x.to(torch.float64), n=self._q, dim=0)
        if x.ndim == 2:
            spec = spec.unsqueeze(-1)
        out = torch.fft.irfft(xf * spec, n=self._q, dim=0)
        return out.to(x.dtype)

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        return self._apply(x, self._spectrum)

    def rmatvec(self, u: torch.Tensor) -> torch.Tensor:
        return self._apply(u, self._spectrum.conj())


__all__ = [
    "ResponseOperator",
    "IdentityResponse",
    "DenseResponse",
    "ComposedResponse",
    "SparseRowOperator",
    "FFTConvolutionResponse",
    "mask_response",
    "binning_response",
    "convolution_response",
]
