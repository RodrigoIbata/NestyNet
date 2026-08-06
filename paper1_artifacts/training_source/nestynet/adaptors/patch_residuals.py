# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from scipy.spatial import cKDTree

from nestynet.adaptors._capability_guard import raise_if_cache_sensitive
from nestynet.adaptors._protocols import ExactCurvatureProvider, LAProvider
from nestynet.optimizer.sparse_row_operator import SparseRowOperator


def _normalize_sigma_like(cache: Dict[str, Any], ref: torch.Tensor) -> torch.Tensor:
    sigma = cache.get("target_sigma", None)
    if sigma is None:
        sigma = cache.get("y_sigma", None)
    rdtype = ref.real.dtype if ref.is_complex() else ref.dtype
    if sigma is None:
        return torch.ones_like(ref, dtype=rdtype, device=ref.device)
    sig = torch.as_tensor(sigma, dtype=rdtype, device=ref.device)
    if sig.ndim == 0:
        return sig.expand_as(ref)
    if ref.ndim >= 2 and sig.ndim == 1:
        sig = sig.unsqueeze(-1)
    if sig.ndim > ref.ndim:
        sig = torch.sqrt((sig * sig).mean(dim=tuple(range(ref.ndim, sig.ndim))))
    while sig.ndim < ref.ndim:
        sig = sig.unsqueeze(-1)
    eps = torch.finfo(sig.dtype).eps
    return sig.clamp_min(eps).expand_as(ref)


@dataclass(slots=True)
class PatchStencilBuilder:
    k: int = 16
    include_mean: bool = True
    include_slope: bool = True
    include_quad: bool = False
    coverage_normalize: bool = True
    knn_backend: str = "auto"
    tree_leafsize: int = 32
    tree_max_dim: int = 8
    knn_chunk_size: int | None = None
    knn_memory_budget_mb: float = 128.0
    eps: float = 1e-12

    def _required_basis_rank(self, n_dim: int) -> int:
        rank = 1
        if self.include_slope:
            rank += int(n_dim)
        if self.include_quad:
            rank += int(n_dim * (n_dim + 1) // 2)
        return rank

    def _knn_block_rows(self, n_pts: int, dtype: torch.dtype) -> int:
        if self.knn_chunk_size is not None:
            return max(1, min(int(self.knn_chunk_size), int(n_pts)))
        budget_mb = float(max(self.knn_memory_budget_mb, 0.0))
        if budget_mb <= 0.0:
            return int(n_pts)
        probe = torch.empty((), dtype=dtype)
        elem_size = max(1, int(probe.element_size()))
        budget_bytes = int(budget_mb * 1024.0 * 1024.0)
        max_dist_entries = max(1, budget_bytes // elem_size)
        return max(1, min(int(n_pts), max_dist_entries // max(1, int(n_pts))))

    def _use_tree_backend(self, x2: torch.Tensor) -> bool:
        backend = str(self.knn_backend).lower()
        if backend == "tree":
            return True
        if backend == "bruteforce":
            return False
        if backend != "auto":
            raise ValueError(f"Unsupported PatchStencilBuilder.knn_backend={self.knn_backend!r}")
        return int(x2.shape[1]) <= int(self.tree_max_dim)

    def _knn_indices_tree(self, x2: torch.Tensor, k: int) -> torch.Tensor:
        x_np = x2.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
        tree = cKDTree(x_np, leafsize=int(max(1, self.tree_leafsize)))
        _dist, idx = tree.query(x_np, k=int(k))
        idx_t = torch.as_tensor(idx, device=x2.device, dtype=torch.long)
        if idx_t.ndim == 1:
            idx_t = idx_t.unsqueeze(-1)
        return idx_t

    def _knn_indices(self, x2: torch.Tensor, k: int) -> torch.Tensor:
        if self._use_tree_backend(x2):
            return self._knn_indices_tree(x2, k=k)
        n_pts = int(x2.shape[0])
        block_rows = self._knn_block_rows(n_pts, x2.dtype)
        if block_rows >= n_pts:
            d2 = torch.cdist(x2, x2, p=2.0)
            return torch.topk(d2, k=k, dim=1, largest=False).indices

        knn_blocks = []
        for start in range(0, n_pts, block_rows):
            stop = min(n_pts, start + block_rows)
            d2_block = torch.cdist(x2[start:stop], x2, p=2.0)
            knn_blocks.append(torch.topk(d2_block, k=k, dim=1, largest=False).indices)
        return torch.cat(knn_blocks, dim=0)

    def build(self, x: torch.Tensor) -> dict[str, SparseRowOperator]:
        x2 = torch.as_tensor(x)
        if x2.ndim != 2:
            raise ValueError("PatchStencilBuilder.build expects x with shape (N, Dx)")
        n_pts, n_dim = int(x2.shape[0]), int(x2.shape[1])
        if n_pts < 2:
            raise ValueError("PatchStencilBuilder.build requires at least two points")
        k = max(2, min(int(self.k), n_pts))

        family_slices: dict[str, slice] = {}
        col_start = 0
        if self.include_mean:
            family_slices["mean"] = slice(col_start, col_start + 1)
        col_start += 1
        if self.include_slope:
            family_slices["slope"] = slice(col_start, col_start + n_dim)
            col_start += n_dim
        if self.include_quad:
            n_quad = n_dim * (n_dim + 1) // 2
            family_slices["quad"] = slice(col_start, col_start + n_quad)
        if not family_slices:
            return {}

        required_rank = self._required_basis_rank(n_dim)
        if k < required_rank:
            raise ValueError(
                "PatchStencilBuilder.build requires enough neighbors to represent the requested "
                f"patch basis. Got k={k}, but need at least {required_rank} rows for Dx={n_dim} "
                f"(mean={self.include_mean}, slope={self.include_slope}, quad={self.include_quad})."
            )

        knn = self._knn_indices(x2, k=k)  # [N, k]

        # Vectorised basis construction: all N patches at once
        xc = x2[knn] - x2.unsqueeze(1)               # [N, k, D]
        basis_cols = [torch.ones(n_pts, k, 1, device=x2.device, dtype=x2.dtype)]
        if self.include_slope:
            basis_cols.append(xc)                       # [N, k, D]
        if self.include_quad:
            quad_parts = []
            for a in range(n_dim):
                for b in range(a, n_dim):
                    quad_parts.append((xc[:, :, a] * xc[:, :, b]).unsqueeze(-1))
            basis_cols.append(torch.cat(quad_parts, dim=-1))  # [N, k, n_quad]

        basis = torch.cat(basis_cols, dim=-1)           # [N, k, rank]
        q, _ = torch.linalg.qr(basis, mode="reduced")  # [N, k, rank]

        # Build SparseRowOperators directly from the batched QR result
        ops: dict[str, SparseRowOperator] = {}
        for family, sl in family_slices.items():
            qfam = q[:, :, sl].detach().to(dtype=torch.float64)  # [N, k, n_fam]
            n_fam = qfam.shape[-1]
            # Each point contributes n_fam rows (one per QR column), each of width k.
            # Row ordering: [pt0_col0, pt0_col1, …, pt1_col0, …]
            indices = knn.detach().unsqueeze(1).expand(n_pts, n_fam, k).reshape(n_pts * n_fam, k)
            values = qfam.permute(0, 2, 1).reshape(n_pts * n_fam, k)
            op = SparseRowOperator(
                indices=indices,
                values=values,
                num_cols=n_pts,
            )
            if self.coverage_normalize:
                op = op.coverage_normalized()
            ops[family] = op
        return ops


class PatchResidualProvider(torch.nn.Module, LAProvider):
    def __init__(
        self,
        provider: LAProvider,
        *,
        operator: SparseRowOperator | None = None,
        full_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        lambda_getter,
        family: str | None = None,
        operators: dict[str, SparseRowOperator] | None = None,
        shared_base_cache: dict[str, Any] | None = None,
    ) -> None:
        torch.nn.Module.__init__(self)
        if operators is None:
            if operator is None or family is None:
                raise ValueError("PatchResidualProvider requires either (operator, family) or operators={...}")
            operators = {str(family): operator}
        elif operator is not None:
            raise ValueError("Pass either operators={...} or operator=..., not both")
        self.provider = provider
        self.operators = {str(k): v for k, v in operators.items()}
        self._full_data = full_data
        self._lambda_getter = lambda_getter
        self.family = str(family) if family is not None else ("composite" if len(self.operators) > 1 else next(iter(self.operators)))
        self._family_order = tuple(self.operators.keys())
        self._shared_base_cache = shared_base_cache if shared_base_cache is not None else {}
        self.uses_dataloader = False
        self.is_evidence_provider = True
        self.disable_robust_loss = True
        self.disable_robust_scale = True
        self.disable_observation_temperature = True

    def __getattr__(self, name):
        # Same protection as PriorResidualProvider: batched-kernel capability
        # probes must fail here rather than delegate, or the optimiser pairs
        # the wrapped model's kernels with this provider's patch-shaped cache
        # (see adaptors/_capability_guard.py).  The provider's own jvp/vjp
        # carry its residual block.
        raise_if_cache_sensitive(self, name)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.provider, name)

    def base_models(self):
        if hasattr(self.provider, "base_models"):
            return self.provider.base_models()
        bm = getattr(self.provider, "base_model", None)
        return [] if bm is None else [bm]

    def requests_primary(self, bm) -> bool:
        del bm
        return False

    def output_major(self, bm) -> bool:
        del bm
        return False

    def num_parameters(self) -> int:
        return int(self.provider.num_parameters())

    @property
    def n_params(self) -> int:
        return self.num_parameters()

    @property
    def n_outputs(self) -> int:
        return int(getattr(self.provider, "n_outputs", 1))

    def _lambda_value(self, family: str) -> float:
        return float(max(0.0, float(self._lambda_getter(str(family)))))

    def _sqrt_lambda(self, family: str, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(self._lambda_value(family) ** 0.5, device=device, dtype=dtype)

    def _full_batch(self):
        return self._full_data

    def _operator_rows_total(self) -> int:
        return int(sum(int(op.num_rows) for op in self.operators.values()))

    def _family_slices(self) -> dict[str, slice]:
        out: dict[str, slice] = {}
        ptr = 0
        for family in self._family_order:
            n = int(self.operators[family].num_rows)
            out[family] = slice(ptr, ptr + n)
            ptr += n
        return out

    def _provider_state_key(self) -> tuple[Any, ...]:
        versions = tuple(int(getattr(p, "_version", 0)) for p in self.provider.parameters())
        seg = getattr(self.provider, "_seg_arg", None)
        if seg is None:
            seg = getattr(self.provider, "segments", None)
        if torch.is_tensor(seg):
            seg_key = tuple(int(v) for v in seg.detach().cpu().tolist())
        elif seg is None:
            seg_key = None
        else:
            seg_key = tuple(int(v) for v in seg)
        return versions, seg_key

    @staticmethod
    def _row_weights(cache: Dict[str, Any], n_rows: int, n_out: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        w = cache.get("sample_weights", None)
        if w is None:
            return None
        w_t = torch.as_tensor(w, device=device, dtype=dtype)
        if w_t.ndim == 0:
            return w_t.reshape(1, 1).expand(n_rows, n_out)
        if w_t.ndim == 1:
            if int(w_t.numel()) != int(n_rows):
                raise ValueError(
                    f"PatchResidualProvider expected {n_rows} row weights, got {int(w_t.numel())}"
                )
            return w_t.unsqueeze(-1).expand(n_rows, n_out)
        if w_t.ndim == 2:
            if int(w_t.shape[0]) != int(n_rows):
                raise ValueError(
                    f"PatchResidualProvider expected row_weight.shape[0] == {n_rows}, got {int(w_t.shape[0])}"
                )
            if int(w_t.shape[1]) == int(n_out):
                return w_t
            if int(w_t.shape[1]) == 1:
                return w_t.expand(n_rows, n_out)
        raise ValueError(
            f"Unsupported sample_weights shape {tuple(w_t.shape)} for patch residual rows ({n_rows}, {n_out})"
        )

    def _standardized_jacobian(self, cache: Dict[str, Any], out_dim: Optional[int] = None) -> torch.Tensor:
        base_cache = cache["provider"]
        J = self.provider.jacobian(base_cache, out_dim=out_dim)
        if out_dim is not None:
            if J.ndim == 3:
                J = J[:, 0, :]
            sigma = _normalize_sigma_like(
                base_cache,
                torch.zeros(cache["_base_shape"], device=J.device, dtype=J.dtype),
            )
            sigma_k = sigma[:, int(out_dim)] if sigma.ndim > 1 else sigma.reshape(-1)
            return J / sigma_k.reshape(-1, 1)

        if J.ndim == 2:
            J = J.unsqueeze(1)
        sigma = _normalize_sigma_like(
            base_cache,
            torch.zeros(cache["_base_shape"], device=J.device, dtype=J.dtype),
        )
        return J / sigma.unsqueeze(-1)

    def analytic_Hessian_from_cache(self, cache, out_dim: Optional[int] = None):
        P = int(self.num_parameters())
        base_cache = cache["provider"]
        dev = base_cache["x"].device
        dt = next((p.dtype for p in self.provider.parameters()), base_cache["x"].dtype)
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            H0 = torch.zeros(P, P, device=dev, dtype=dt)
            return H0.unsqueeze(0) if out_dim is not None else H0.unsqueeze(0).expand(self.n_outputs, -1, -1).clone()

        if out_dim is not None:
            Jz = self._standardized_jacobian(cache, out_dim=out_dim)  # [B,P]
            H = torch.zeros(P, P, device=dev, dtype=dt)
            w = self._row_weights(cache, self._operator_rows_total(), 1, device=dev, dtype=dt)
            for family in self._family_order:
                lam_f = self._lambda_value(family)
                if lam_f <= 0.0:
                    continue
                op = self.operators[family].to(device=dev, dtype=dt)
                A = op.dense()
                AJ = A @ Jz
                sl = cache["family_slices"][family]
                if w is None:
                    H = H + lam_f * torch.einsum("mp,mq->pq", AJ, AJ)
                else:
                    H = H + lam_f * torch.einsum("m,mp,mq->pq", w[sl, 0], AJ, AJ)
            return H.unsqueeze(0)

        Jz = self._standardized_jacobian(cache, out_dim=None)          # [B,O,P]
        H = torch.zeros(int(Jz.shape[1]), P, P, device=dev, dtype=dt)
        w = self._row_weights(cache, self._operator_rows_total(), int(Jz.shape[1]), device=dev, dtype=dt)
        for family in self._family_order:
            lam_f = self._lambda_value(family)
            if lam_f <= 0.0:
                continue
            op = self.operators[family].to(device=dev, dtype=dt)
            A = op.dense()
            AJ = torch.einsum("mb,bop->mop", A, Jz)
            sl = cache["family_slices"][family]
            if w is None:
                H = H + lam_f * torch.einsum("mop,moq->opq", AJ, AJ)
            else:
                H = H + lam_f * torch.einsum("mo,mop,moq->opq", w[sl], AJ, AJ)
        return H

    def analytic_Hessian_diag_from_cache(self, cache, out_dim: Optional[int] = None):
        H = self.analytic_Hessian_from_cache(cache, out_dim=out_dim)
        return H.diagonal(dim1=-2, dim2=-1)

    def dense(self, cache, out_dim: Optional[int] = None):
        return self.analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def diag(self, cache, out_dim: Optional[int] = None):
        return self.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

    def build_cache(self, _data_unused=None, **kw) -> Dict[str, Any]:
        x, y, y_sigma = self._full_batch()
        use_shared = not kw
        state_key = self._provider_state_key()
        provider_cache = None
        base_shape = None
        n_out = None
        if use_shared:
            cached_key = self._shared_base_cache.get("key", None)
            if cached_key == state_key:
                provider_cache = self._shared_base_cache.get("provider_cache", None)
                base_shape = self._shared_base_cache.get("base_shape", None)
                n_out = self._shared_base_cache.get("n_out", None)
        if provider_cache is None:
            provider_cache = self.provider.build_cache((x, y, y_sigma), **kw)
            shape_ref = provider_cache.get("f", None)
            if not torch.is_tensor(shape_ref):
                shape_ref = provider_cache.get("y", y)
            shape_ref = torch.as_tensor(shape_ref, device=x.device)
            if shape_ref.ndim == 1:
                shape_ref = shape_ref.unsqueeze(-1)
            base_shape = tuple(shape_ref.shape)
            n_out = int(shape_ref.shape[-1]) if shape_ref.ndim > 1 else 1
            if use_shared:
                self._shared_base_cache["key"] = state_key
                self._shared_base_cache["provider_cache"] = provider_cache
                self._shared_base_cache["base_shape"] = base_shape
                self._shared_base_cache["n_out"] = n_out
        target_sigma = torch.ones(
            self._operator_rows_total(),
            int(n_out),
            device=x.device,
            dtype=x.real.dtype if x.is_complex() else x.dtype,
        )
        return {
            "provider": provider_cache,
            "x": x,
            "y": y,
            "y_sigma": y_sigma,
            "O": int(n_out),
            "S": provider_cache.get("S", 1),
            "Pseg": provider_cache.get("Pseg", self.num_parameters()),
            "SegmentedModel": provider_cache.get("SegmentedModel", False),
            "target_sigma": target_sigma,
            "_base_shape": tuple(base_shape),
            "family_slices": self._family_slices(),
        }

    def _standardized_residual(self, cache: Dict[str, Any], *, track_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        base_cache = cache["provider"]
        x, y = cache["x"], cache["y"]
        r = self.provider.residuals(base_cache, (x, y), track_grad=track_grad)
        if r.ndim == 1:
            r = r.unsqueeze(-1)
        sigma = _normalize_sigma_like(base_cache, r)
        return r / sigma, sigma

    def residuals(self, cache, data=None, track_grad: bool = False):
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            return torch.zeros_like(cache["target_sigma"])
        z, _ = self._standardized_residual(cache, track_grad=track_grad)
        rows = []
        for family in self._family_order:
            op = self.operators[family]
            lam_sqrt = self._sqrt_lambda(family, device=cache["x"].device, dtype=cache["x"].dtype)
            if float(lam_sqrt.item()) <= 0.0:
                rows.append(torch.zeros(op.num_rows, z.shape[1], device=z.device, dtype=z.dtype))
            else:
                rows.append(lam_sqrt * op.matvec(z))
        return torch.cat(rows, dim=0) if rows else torch.zeros_like(cache["target_sigma"])

    def residuals_lm(self, _p, _model_fn, _data, track_grad: bool = False):
        cache = self.build_cache(None)
        return self.residuals(cache, None, track_grad=track_grad)

    def dense_jacobian(self, cache=None, *_, dtype=None, device=None, **__):
        if not isinstance(cache, dict):
            cache = self.build_cache(None)
        base_cache = cache["provider"]
        dev = device if device is not None else cache["x"].device
        dt = dtype if dtype is not None else next((p.dtype for p in self.provider.parameters()), cache["x"].dtype)
        P = int(self.num_parameters())
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            return torch.zeros(int(cache["target_sigma"].numel()), P, device=dev, dtype=dt)

        Jz = self._standardized_jacobian(cache, out_dim=None)
        if Jz.ndim == 2:
            Jz = Jz.unsqueeze(1)
        Jz = Jz.to(device=base_cache["x"].device, dtype=dt)
        rows = []
        for family in self._family_order:
            op = self.operators[family].to(device=Jz.device, dtype=dt)
            lam_sqrt = self._sqrt_lambda(family, device=Jz.device, dtype=dt)
            if float(lam_sqrt.item()) <= 0.0:
                rows.append(torch.zeros(op.num_rows, int(Jz.shape[1]), P, device=Jz.device, dtype=dt))
            else:
                A = op.dense().to(device=Jz.device, dtype=dt)
                rows.append(lam_sqrt * torch.einsum("mb,bop->mop", A, Jz))
        if not rows:
            return torch.zeros(int(cache["target_sigma"].numel()), P, device=dev, dtype=dt)
        return torch.cat(rows, dim=0).reshape(-1, P).to(device=dev, dtype=dt)

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        """Forward exact residual-Hessian actions through the patch row metric."""
        if not isinstance(self.provider, ExactCurvatureProvider):
            return None
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            return torch.zeros_like(torch.as_tensor(v))

        base_cache = cache["provider"]
        base_shape = tuple(cache["_base_shape"])
        device = cache["x"].device
        dtype = cache["x"].dtype

        if out_dim is not None:
            if correction_weights is None:
                w_vec = torch.ones(self._operator_rows_total(), device=device, dtype=dtype)
            else:
                w_vec = torch.as_tensor(correction_weights, device=device, dtype=dtype)
            back = torch.zeros(base_shape[0], device=device, dtype=dtype)
            for family in self._family_order:
                sl = cache["family_slices"][family]
                lam_sqrt = self._sqrt_lambda(family, device=device, dtype=dtype)
                if float(lam_sqrt.item()) <= 0.0:
                    continue
                back = back + self.operators[family].rmatvec(lam_sqrt * w_vec[sl])
            sigma = _normalize_sigma_like(
                base_cache,
                torch.zeros(base_shape, device=back.device, dtype=back.dtype),
            )
            sigma_k = sigma[:, int(out_dim)] if sigma.ndim > 1 else sigma.reshape(-1)
            base_weights = back / sigma_k
            return self.provider.residual_hessian_jvp_from_cache(
                base_cache,
                v,
                correction_weights=base_weights,
                out_dim=out_dim,
            )

        if correction_weights is None:
            w_mat = torch.ones(self._operator_rows_total(), int(base_shape[-1]), device=device, dtype=dtype)
        else:
            w_mat = torch.as_tensor(correction_weights, device=device, dtype=dtype)
        if w_mat.ndim == 1:
            w_mat = w_mat.unsqueeze(-1)
        back = torch.zeros(base_shape, device=device, dtype=dtype)
        for family in self._family_order:
            sl = cache["family_slices"][family]
            lam_sqrt = self._sqrt_lambda(family, device=device, dtype=dtype)
            if float(lam_sqrt.item()) <= 0.0:
                continue
            back = back + self.operators[family].rmatvec(lam_sqrt * w_mat[sl])
        sigma = _normalize_sigma_like(base_cache, back)
        base_weights = back / sigma
        return self.provider.residual_hessian_jvp_from_cache(
            base_cache,
            v,
            correction_weights=base_weights,
            out_dim=None,
        )

    def jvp(self, cache, v, out_dim: Optional[int] = None):
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            n_rows = self._operator_rows_total()
            return torch.zeros(n_rows, device=cache["x"].device, dtype=cache["x"].dtype)

        base_cache = cache["provider"]
        jv = self.provider.jvp(base_cache, v, out_dim=out_dim)
        if out_dim is not None:
            if jv.ndim > 1:
                jv = jv.reshape(jv.shape[0], -1)[:, 0]
            sigma = _normalize_sigma_like(base_cache, torch.zeros(cache["_base_shape"], device=jv.device, dtype=jv.dtype))
            sigma_k = sigma[:, int(out_dim)] if sigma.ndim > 1 else sigma
            jstd = jv / sigma_k
            rows = []
            for family in self._family_order:
                op = self.operators[family]
                lam_sqrt = self._sqrt_lambda(family, device=cache["x"].device, dtype=cache["x"].dtype)
                if float(lam_sqrt.item()) <= 0.0:
                    rows.append(torch.zeros(op.num_rows, device=jstd.device, dtype=jstd.dtype))
                else:
                    rows.append(lam_sqrt * op.matvec(jstd))
            return torch.cat(rows, dim=0)

        if jv.ndim == 1:
            jv = jv.unsqueeze(-1)
        sigma = _normalize_sigma_like(base_cache, jv)
        jstd = jv / sigma
        rows = []
        for family in self._family_order:
            op = self.operators[family]
            lam_sqrt = self._sqrt_lambda(family, device=cache["x"].device, dtype=cache["x"].dtype)
            if float(lam_sqrt.item()) <= 0.0:
                rows.append(torch.zeros(op.num_rows, jstd.shape[1], device=jstd.device, dtype=jstd.dtype))
            else:
                rows.append(lam_sqrt * op.matvec(jstd))
        return torch.cat(rows, dim=0)

    def vjp(self, cache, w, out_dim: Optional[int] = None, **kwargs):
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            return torch.zeros(self.num_parameters(), device=cache["x"].device, dtype=cache["x"].dtype)

        base_cache = cache["provider"]
        if out_dim is not None:
            w_vec = torch.as_tensor(w, device=cache["x"].device, dtype=cache["x"].dtype)
            back = torch.zeros_like(base_cache["x"][:, 0], dtype=w_vec.dtype, device=w_vec.device)
            for family in self._family_order:
                sl = cache["family_slices"][family]
                lam_sqrt = self._sqrt_lambda(family, device=cache["x"].device, dtype=cache["x"].dtype)
                if float(lam_sqrt.item()) <= 0.0:
                    continue
                back = back + self.operators[family].rmatvec(lam_sqrt * w_vec[sl])
            sigma = _normalize_sigma_like(
                base_cache,
                torch.zeros(cache["_base_shape"], device=back.device, dtype=back.dtype),
            )
            sigma_k = sigma[:, int(out_dim)] if sigma.ndim > 1 else sigma
            return self.provider.vjp(base_cache, back / sigma_k, out_dim=out_dim, **kwargs)

        w_mat = torch.as_tensor(w, device=cache["x"].device, dtype=cache["x"].dtype)
        if w_mat.ndim == 1:
            w_mat = w_mat.unsqueeze(-1)
        back = torch.zeros(cache["_base_shape"], device=w_mat.device, dtype=w_mat.dtype)
        for family in self._family_order:
            sl = cache["family_slices"][family]
            lam_sqrt = self._sqrt_lambda(family, device=cache["x"].device, dtype=cache["x"].dtype)
            if float(lam_sqrt.item()) <= 0.0:
                continue
            back = back + self.operators[family].rmatvec(lam_sqrt * w_mat[sl])
        sigma = _normalize_sigma_like(base_cache, back)
        return self.provider.vjp(base_cache, back / sigma, out_dim=None, **kwargs)

    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        if not any(self._lambda_value(family) > 0.0 for family in self._family_order):
            return
        for blk in self.provider.blocks(block_size, shuffle=shuffle):
            b = dict(blk)
            b["owner"] = id(self)
            yield b

    def pre_block(self, *args, **kwargs):
        if hasattr(self.provider, "pre_block"):
            return self.provider.pre_block(*args, **kwargs)
        return None

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)
