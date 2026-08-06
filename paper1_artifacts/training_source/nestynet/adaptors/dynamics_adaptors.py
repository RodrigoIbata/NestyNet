# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
import warnings

import torch

from nestynet.adaptors.adaptors import LAProvider, SegmentedAdaptor
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp


def _column_probe_jacobian(provider, cache, P, *, out_dim=None):
    """Materialize the row-stacked Jacobian by probing parameter basis columns."""
    if P == 0:
        return cache["x"].new_zeros(0, 0)

    dev = cache["x"].device
    dt = cache["x"].dtype
    eye = torch.eye(P, dtype=dt, device=dev)
    cols = []
    for i in range(P):
        Ji = provider.jvp(cache, eye[i], out_dim=out_dim).reshape(-1)
        cols.append(Ji)
    return torch.stack(cols, dim=1).contiguous()


def _gram_diag_from_rows(rows):
    if rows.numel() == 0:
        return rows.new_zeros(rows.size(-1))
    return (rows * rows).sum(dim=0).contiguous()


def _gram_from_rows(rows):
    if rows.numel() == 0:
        return rows.new_zeros(rows.size(-1), rows.size(-1))
    return rows.t().matmul(rows).contiguous()


def _trace_target_like(stage_cache):
    y = stage_cache.get("y", None)
    if y is not None:
        return y
    return torch.zeros_like(stage_cache["f"])


def _supports_weighted_trace(stage) -> bool:
    return callable(getattr(stage, "weighted_trace_hessians_from_cache", None))


def _weighted_trace_chain_values(stages, stage_caches, x, projection):
    """Propagate projected Hessian traces through a stage chain."""
    B, Nx = int(x.shape[0]), int(x.shape[1])
    J_prev = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, Nx, Nx).expand(B, Nx, Nx)
    tau_prev = x.new_zeros(B, Nx)

    for st, ck in zip(stages, stage_caches):
        W_stage = torch.einsum("bin,bnm,bjm->bij", J_prev, projection, J_prev)
        W_stage = 0.5 * (W_stage + W_stage.transpose(-1, -2))

        tau_local = st.weighted_trace_hessians_from_cache(ck, W_stage, out_dim=None)
        if tau_local.ndim == 1:
            tau_local = tau_local.unsqueeze(-1)

        G = st.grad(ck, out_dim=None)
        if G.ndim == 2:
            G = G.unsqueeze(1)

        tau_prev = tau_local + torch.einsum("boi,bi->bo", G, tau_prev)
        J_prev = torch.einsum("boi,bin->bon", G, J_prev)

    return tau_prev


class _DynamicsProjectedTraceAutogradMixin:
    """Correctness-first projected-trace helpers for dynamics wrappers."""

    @staticmethod
    def _flatten_param_grads(params, grads, *, device, dtype):
        if not params:
            return torch.zeros(0, device=device, dtype=dtype)
        rows = []
        for p, g in zip(params, grads):
            rows.append((torch.zeros_like(p) if g is None else g).reshape(-1))
        return torch.cat(rows, dim=0)

    def _trace_projection_for_output(self, cache, x, out_dim):
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O = int(cache.get('O', getattr(cache.get('f', None), 'shape', [0, 1])[-1]))

        proj = cache.get('trace_projection', None)
        if proj is None:
            eye = torch.eye(Nx, device=x.device, dtype=x.dtype)
            return eye.view(1, Nx, Nx).expand(B, Nx, Nx)

        proj = torch.as_tensor(proj, device=x.device, dtype=x.dtype)
        if proj.ndim == 3:
            pass
        elif proj.ndim == 4:
            if proj.size(1) == 1:
                proj = proj[:, 0]
            elif proj.size(1) == O:
                proj = proj[:, int(out_dim)]
            else:
                raise RuntimeError(
                    f"trace_projection bad output axis {tuple(proj.shape)} for out_dim={out_dim} and O={O}"
                )
        else:
            raise RuntimeError(
                f"trace_projection must have shape (B,Nx,Nx) or (B,O,Nx,Nx); got {tuple(proj.shape)}"
            )

        if proj.shape != (B, Nx, Nx):
            raise RuntimeError(
                f"trace_projection bad shape {tuple(proj.shape)} for x with shape {tuple(x.shape)}"
            )
        return proj

    def _trace_model_param_grad_vector(self, scalar):
        device, dtype = scalar.device, scalar.dtype
        if not scalar.requires_grad:
            return torch.zeros(getattr(self, "_P_ostp", 0), device=device, dtype=dtype)
        params = list(self._bm0.parameters())
        grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True) if params else ()
        g_tsop = self._flatten_param_grads(params, grads, device=device, dtype=dtype)
        if g_tsop.numel() == 0:
            return torch.zeros(getattr(self, "_P_ostp", 0), device=device, dtype=dtype)
        return tsop_to_ostp(g_tsop, self._bm0)

    def _trace_param_grad_vector(self, scalar):
        return self._trace_model_param_grad_vector(scalar)

    def _exact_model_params(self):
        bm = getattr(self, "_bm0", None)
        return list(bm.parameters()) if bm is not None else []

    def _provider_ostp_to_tsop(self, v_provider: torch.Tensor) -> torch.Tensor:
        P = int(getattr(self, "_P_ostp", 0))
        if v_provider.ndim not in (1, 2):
            raise RuntimeError(
                f"{type(self).__name__} expected exact-curvature direction with ndim 1 or 2, got {tuple(v_provider.shape)}"
            )
        if int(v_provider.shape[0]) != P:
            raise RuntimeError(
                f"{type(self).__name__} expected exact-curvature direction leading dim {P}, got {tuple(v_provider.shape)}"
            )
        if P == 0:
            return v_provider.clone()
        return ostp_to_tsop(v_provider, self._bm0)

    def _tsop_to_provider_ostp(self, v_tsop: torch.Tensor) -> torch.Tensor:
        P = int(getattr(self, "_P_tsop", 0))
        if v_tsop.ndim not in (1, 2):
            raise RuntimeError(
                f"{type(self).__name__} expected TSOP vector/matrix with ndim 1 or 2, got {tuple(v_tsop.shape)}"
            )
        if int(v_tsop.shape[0]) != P:
            raise RuntimeError(
                f"{type(self).__name__} expected TSOP leading dim {P}, got {tuple(v_tsop.shape)}"
            )
        if P == 0:
            return v_tsop.clone()
        return tsop_to_ostp(v_tsop, self._bm0)

    def _residual_hessian_jvp_autograd(self, residual_builder, cache, v, *, correction_weights=None, out_dim=None):
        """Exact parameter-space action of Σ_i c_i ∇²r_i for dynamics wrappers."""
        params = self._exact_model_params()
        if len(params) == 0:
            return torch.zeros_like(torch.as_tensor(v))

        v_provider = torch.as_tensor(v, device=params[0].device, dtype=params[0].dtype)
        if v_provider.ndim == 1:
            v_cols = v_provider.view(-1, 1)
            squeeze_out = True
        elif v_provider.ndim == 2:
            v_cols = v_provider
            squeeze_out = False
        else:
            raise RuntimeError(
                f"{type(self).__name__} expected 1D or 2D exact-curvature direction, got shape {tuple(v_provider.shape)}"
            )

        v_tsop = self._provider_ostp_to_tsop(v_cols)
        r = residual_builder(cache)
        if r is None or not torch.is_tensor(r):
            return None
        if out_dim is not None:
            r = r[..., int(out_dim):int(out_dim) + 1]

        if correction_weights is None:
            c = torch.ones_like(r)
        else:
            c = torch.as_tensor(correction_weights, device=r.device, dtype=r.dtype)
            if out_dim is not None and c.ndim >= 1 and int(c.shape[-1]) != 1:
                c = c[..., int(out_dim):int(out_dim) + 1]
            try:
                c = c.expand_as(r)
            except RuntimeError:
                c = c.reshape_as(r)

        scalar = (c * r).sum()
        if not bool(getattr(scalar, "requires_grad", False)):
            return torch.zeros_like(v_provider)

        first = torch.autograd.grad(
            scalar,
            params,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        hv_cols = []
        for j in range(int(v_cols.shape[1])):
            col = v_tsop[:, j]
            chunks = []
            off = 0
            for p in params:
                n = int(p.numel())
                chunks.append(col[off:off + n].reshape_as(p))
                off += n

            directional = None
            for g, dv in zip(first, chunks):
                if g is None:
                    continue
                term = (g * dv).sum()
                directional = term if directional is None else (directional + term)

            if directional is None or not bool(getattr(directional, "requires_grad", False)):
                hv_cols.append(torch.zeros_like(v_cols[:, j:j + 1]))
                continue

            second = torch.autograd.grad(
                directional,
                params,
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )
            hv_tsop = torch.cat(
                [
                    (h if h is not None else torch.zeros_like(p)).reshape(-1)
                    for p, h in zip(params, second)
                ],
                dim=0,
            )
            hv_cols.append(self._tsop_to_provider_ostp(hv_tsop).reshape(-1, 1))

        hv = torch.cat(hv_cols, dim=1) if hv_cols else torch.zeros_like(v_cols)
        return hv[:, 0] if squeeze_out else hv

    def _trace_values_with_graph(self, cache, out_dim=None):
        fast_fn = getattr(self, "_fast_trace_values_from_cache", None)
        if callable(fast_fn):
            vals = fast_fn(cache, out_dim=out_dim)
            if vals is not None:
                return vals

        if not getattr(self, "_trace_autograd_notice_shown", False):
            warnings.warn(
                f"\033[35m[{type(self).__name__}] NOTE - projected-trace fast path unavailable; falling back to autograd.\033[0m",
                RuntimeWarning,
                stacklevel=2,
            )
            self._trace_autograd_notice_shown = True

        x = cache['x'].detach().clone().requires_grad_(True)
        f = self.forward(x)
        if f.ndim == 1:
            f = f.unsqueeze(-1)

        outputs = range(f.shape[1]) if out_dim is None else [int(out_dim)]
        vals = []
        for o in outputs:
            f_sum = f[:, o].sum()
            if not f_sum.requires_grad:
                vals.append(torch.zeros(x.shape[0], device=x.device, dtype=x.dtype))
                continue
            g = torch.autograd.grad(
                f_sum, x, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            if g is None:
                g = torch.zeros_like(x)
            proj = self._trace_projection_for_output(cache, x, o)
            F = torch.einsum('bij,bj->bi', proj, g)

            div_terms = []
            for i in range(x.shape[1]):
                Fi_sum = F[:, i].sum()
                if not Fi_sum.requires_grad:
                    div_terms.append(torch.zeros(x.shape[0], device=x.device, dtype=x.dtype))
                    continue
                dFi_dx = torch.autograd.grad(
                    Fi_sum, x, create_graph=True, retain_graph=True, allow_unused=True
                )[0]
                if dFi_dx is None:
                    dFi_dx = torch.zeros_like(x)
                div_terms.append(dFi_dx[:, i])
            vals.append(torch.stack(div_terms, dim=-1).sum(dim=-1))

        if out_dim is None:
            return torch.stack(vals, dim=1)
        return vals[0]

    def _trace_param_jacobian(self, cache, out_dim=None):
        vals = self._trace_values_with_graph(cache, out_dim=out_dim)
        if out_dim is None:
            B, O = vals.shape
            rows = []
            for b in range(B):
                rows_b = []
                for o in range(O):
                    rows_b.append(self._trace_param_grad_vector(vals[b, o]))
                rows.append(torch.stack(rows_b, dim=0))
            return torch.stack(rows, dim=0)

        B = vals.shape[0]
        rows = [self._trace_param_grad_vector(vals[b]) for b in range(B)]
        return torch.stack(rows, dim=0)

    def _trace_sample_weights(self, cache, out_dim=None, *, device=None, dtype=None):
        w = cache.get('sample_weights', None)
        if w is None:
            return None

        x = cache['x']
        B = int(x.shape[0])
        O = int(cache['O'])
        device = x.device if device is None else device
        dtype = x.dtype if dtype is None else dtype

        w = torch.as_tensor(w, device=device, dtype=dtype)
        if out_dim is None:
            if w.ndim == 1 and w.numel() == B:
                return w.view(B, 1).expand(B, O)
            if w.ndim == 2 and w.size(0) == B and w.size(1) == 1:
                return w.expand(B, O)
            if w.ndim == 2 and w.size(0) == B and w.size(1) == O:
                return w
        else:
            if w.ndim == 1 and w.numel() == B:
                return w
            if w.ndim == 2 and w.size(0) == B and w.size(1) == 1:
                return w[:, 0]
            if w.ndim == 2 and w.size(0) == B and w.size(1) == O:
                return w[:, int(out_dim)]

        raise RuntimeError(
            f"Unexpected sample_weights shape {tuple(w.shape)} for B={B}, O={O}, out_dim={out_dim}"
        )

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        return self._trace_values_with_graph(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        J = self._trace_param_jacobian(cache, out_dim=out_dim)
        if out_dim is None:
            O = int(cache['O'])
            if torch.is_tensor(v) and v.ndim == 2 and v.size(0) == O:
                return torch.einsum('bop,op->bo', J, v)
            return torch.einsum('bop,p->bo', J, v.reshape(-1))
        return J.matmul(v.reshape(-1))

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        J = self._trace_param_jacobian(cache, out_dim=out_dim)
        if out_dim is None:
            w = w if w.ndim == 2 else w.view(-1, 1)
            return torch.einsum('bo,bop->op', w, J)
        return J.t().matmul(w.reshape(-1)).unsqueeze(0)

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            J = self._trace_param_jacobian(cache, out_dim=None)
            w = self._trace_sample_weights(cache, out_dim=None, device=J.device, dtype=J.dtype)
            if w is None:
                return torch.einsum('bop,bop->op', J, J)
            return torch.einsum('bo,bop->op', w, J * J)

        J = self._trace_param_jacobian(cache, out_dim=out_dim)
        w = self._trace_sample_weights(cache, out_dim=out_dim, device=J.device, dtype=J.dtype)
        if w is None:
            d = torch.einsum('bp,bp->p', J, J)
        else:
            d = torch.einsum('b,bp->p', w, J * J)
        return d.unsqueeze(0)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            J = self._trace_param_jacobian(cache, out_dim=None)
            w = self._trace_sample_weights(cache, out_dim=None, device=J.device, dtype=J.dtype)
            if w is None:
                return torch.einsum('bop,boq->opq', J, J)
            return torch.einsum('bo,bop,boq->opq', w, J, J)

        J = self._trace_param_jacobian(cache, out_dim=out_dim)
        w = self._trace_sample_weights(cache, out_dim=out_dim, device=J.device, dtype=J.dtype)
        if w is None:
            H = torch.einsum('bp,bq->pq', J, J)
        else:
            H = torch.einsum('b,bp,bq->pq', w, J, J)
        return H.unsqueeze(0)


# =============================================================================
# DynamicsSequentialAdaptor - follows SequentialAdaptor pattern
# =============================================================================
class DynamicsSequentialAdaptor(_DynamicsProjectedTraceAutogradMixin, torch.nn.Module, LAProvider):
    """
    Sequential adaptor for dynamics (ODE) problems with only stage 0 trainable.

    This adaptor follows the SequentialAdaptor pattern:
    - Uses _Composite pattern for self.base_model (no self-managed parameters)
    - Delegates parameter ownership to the underlying SegmentedAdaptor in stage 0
    - blocks() yields LOCAL maps (optimizer lifts them to global)
    - Read-only provider_offset usage

    Designed for use with LeapfrogStepAdaptor stages where stage 0 has trainable=True
    and all later stages have trainable=False.
    """

    @staticmethod
    def _is_valid_provider(obj):
        """Check if obj has the required interface for a segmented provider.

        Valid providers have a base_model with:
        - build_global_map_for_all_segments method
        - all_global_map attribute
        - parameters() method
        """
        if not hasattr(obj, 'base_model'):
            return False
        bm = obj.base_model
        return (hasattr(bm, 'build_global_map_for_all_segments') and
                hasattr(bm, 'parameters') and
                callable(getattr(bm, 'parameters', None)))

    @staticmethod
    def _find_segmented_provider(obj):
        """Walk .pot/.provider/.model until a valid segmented provider is found.

        Recognizes SegmentedAdaptor, DualSegmentedAdaptor, and other providers
        with the required base_model interface.
        Guards against infinite loops from self-referential attributes.
        """
        seen = set()
        while obj is not None:
            if id(obj) in seen:
                return None  # Avoid infinite loops
            seen.add(id(obj))

            # Check for SegmentedAdaptor or any provider with valid base_model
            if isinstance(obj, SegmentedAdaptor):
                return obj
            if DynamicsSequentialAdaptor._is_valid_provider(obj):
                return obj

            # Walk through container attributes
            for attr in ("pot", "provider", "model", "module", "_model"):
                if hasattr(obj, attr):
                    candidate = getattr(obj, attr)
                    if candidate is not obj:  # Guard against self-reference
                        obj = candidate
                        break
            else:
                return None
        return None

    def __init__(self, *stages: LAProvider):
        super().__init__()
        self._trace_autograd_notice_shown = False

        if len(stages) < 1:
            raise ValueError("DynamicsSequentialAdaptor needs at least one stage")

        # Use _dyn_stages instead of _stages to avoid auto-traversal by optimizer's _walk_providers
        # which would register inner LeapfrogStepAdaptors as separate providers
        self._dyn_stages: tuple[LAProvider, ...] = tuple(stages)

        # Validate: stage 0 must be trainable, later stages must be frozen
        st0 = self._dyn_stages[0]
        if st0.num_parameters() == 0:
            raise RuntimeError("Stage 0 must carry parameters (trainable=True)")

        for i, st in enumerate(self._dyn_stages[1:], start=1):
            if st.num_parameters() > 0:
                raise RuntimeError(f"Only stage 0 may be trainable; stage {i} has {st.num_parameters()} params")

        # Find the SegmentedAdaptor backing stage 0
        # Use __seg_provider to avoid auto-traversal by optimizer's _walk_providers
        self.__seg_provider = self._find_segmented_provider(st0)
        if self.__seg_provider is None:
            raise ValueError("Stage 0 must be backed by a SegmentedAdaptor (directly or via .pot)")

        self._bm0 = self.__seg_provider.base_model

        # Build maps for the base model
        seg_all = torch.arange(self._bm0.num_segments, device=self._bm0.device, dtype=torch.long)
        self._bm0.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))

        # Size bookkeeping (OSTP = what optimizer packs, TSOP = native scatter width)
        gm = self._bm0.all_global_map.to(torch.long)
        self._P_ostp = int(gm.numel())
        self._P_tsop = int(gm.max().item()) + 1 if gm.numel() else 0

        # -------------------------- composite base-model --------------------------
        class _Composite:
            """
            Surface expected by the optimizer:
             - parameters()                             (delegates to stage 0's base_model)
             - update_model_parameters(θ)               (accepts OSTP or TSOP)
             - build_global_map_for_all_segments(...)   (delegates to stage 0's base_model)
            """
            def __init__(self, outer: "DynamicsSequentialAdaptor"):
                self._o = outer
                self._bm = outer._bm0

            @property
            def device(self):
                return getattr(self._bm, "device", torch.device("cpu"))

            @property
            def dtype(self):
                return getattr(self._bm, "dtype", torch.float64)

            @property
            def num_parameters(self) -> int:
                return self._o._P_ostp

            @property
            def num_segments(self) -> int:
                return int(self._bm.num_segments)

            @property
            def Nout_size(self) -> int:
                return int(self._bm.Nout_size)

            def parameters(self):
                """Yield parameters from stage 0's base model."""
                yield from self._bm.parameters()

            def update_model_parameters(self, p_any: torch.Tensor):
                """Accept OSTP or TSOP vector, scatter to base model."""
                P_os, P_ts = self._o._P_ostp, self._o._P_tsop
                if p_any.numel() == P_ts:
                    # Already TSOP
                    self._bm.update_model_parameters(p_any)
                    torch.nn.utils.vector_to_parameters(p_any, self._bm.parameters())
                elif p_any.numel() == P_os:
                    # OSTP -> TSOP conversion
                    p_tsop = ostp_to_tsop(p_any, self._bm)
                    self._bm.update_model_parameters(p_tsop)
                    torch.nn.utils.vector_to_parameters(p_tsop, self._bm.parameters())
                else:
                    raise RuntimeError(
                        f"update_model_parameters: unexpected length {p_any.numel()} "
                        f"(expected OSTP {P_os} or TSOP {P_ts})"
                    )

            def build_global_map_for_all_segments(self, all_segments: torch.Tensor, block_size: int):
                """Delegate to base model."""
                self._bm.build_global_map_for_all_segments(all_segments, block_size)

            @property
            def all_global_map(self):
                return self._bm.all_global_map

            @property
            def all_dimension_map(self):
                return getattr(self._bm, "all_dimension_map", None)

            def __getattr__(self, name):
                # Delegate unknown attributes to the base model
                return getattr(self._bm, name)

        self.base_model = _Composite(self)

    # ───────────────────── Provider surface ─────────────────────

    def num_parameters(self) -> int:
        return self._P_ostp

    def parameters(self, recurse: bool = True):
        return self.base_model.parameters()

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        for name, p in self._bm0.named_parameters():
            yield f"{prefix}stage0.{name}", p

    def named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        for name, b in self._bm0.named_buffers():
            yield f"{prefix}stage0.{name}", b

    @property
    def device(self):
        return self.base_model.device

    def extra_repr(self) -> str:
        return f"stages={len(self._dyn_stages)}, P_ostp={self._P_ostp}"

    # ───────────────────── blocks() - yields LOCAL maps ─────────────────────

    def blocks(self, *_, **__):
        """
        Yield one block with LOCAL maps. The optimizer lifts these to global.

        For dynamics adaptors, we yield sequential indices 0..P-1 since
        only stage 0 is trainable and all parameters are in a single block.
        """
        dev = self.device
        P = self._P_ostp

        if P == 0:
            yield dict(
                segments=None,
                global_map=torch.empty(0, dtype=torch.long, device=dev),
                analytic_map=torch.empty(0, dtype=torch.long, device=dev),
                dimension_map=None,
                weight=1.0,
                owner=id(self),
            )
            return

        # Simple sequential indices - optimizer lifts to global
        idx = torch.arange(P, device=dev, dtype=torch.long)
        # dimension_map: -1 means parameter influences all outputs (non-separable)
        dmap = torch.full((P,), -1, device=dev, dtype=torch.long)

        yield dict(
            segments=None,
            global_map=idx,
            analytic_map=idx,
            dimension_map=dmap,
            param_idx=idx,
            weight=1.0,
            owner=id(self),
        )

    def pre_block(self, theta, **kw):
        """Forward to stage 0's segmented adaptor."""
        if hasattr(self.__seg_provider, "pre_block"):
            return self.__seg_provider.pre_block(theta, **kw)
        return None

    def _stage_uses_stage0_params(self, stage) -> bool:
        """
        Return True if `stage` depends on the same parameter owner as stage 0.

        For Leapfrog chains this is typically true for every stage when the same
        `pot` provider instance is reused.
        """
        if stage is self._dyn_stages[0]:
            return True
        prov = self._find_segmented_provider(stage)
        if prov is None:
            return False
        if prov is self.__seg_provider:
            return True
        bm = getattr(prov, "base_model", None)
        if bm is self._bm0:
            return True
        try:
            p0 = next(self._bm0.parameters())
            pk = next(bm.parameters()) if bm is not None else None
            if pk is not None and id(pk) == id(p0):
                return True
        except StopIteration:
            pass
        return False

    def _stage_param_jvp(self, stage, stage_cache, v):
        """
        Parameter JVP for a stage in residual semantics (dr/dtheta · v).
        """
        forced = hasattr(stage, "trainable") and not bool(getattr(stage, "trainable"))
        if forced:
            old_trainable = stage.trainable
            stage.trainable = True
            try:
                out = stage.jvp(stage_cache, v, out_dim=None)
            finally:
                stage.trainable = old_trainable
        else:
            out = stage.jvp(stage_cache, v, out_dim=None)
        if out is None:
            return None
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out

    def _stage_param_vjp(self, stage, stage_cache, cot):
        """
        Parameter VJP for a stage in residual semantics (dr/dtheta)^T · cot.
        """
        forced = hasattr(stage, "trainable") and not bool(getattr(stage, "trainable"))
        if forced:
            old_trainable = stage.trainable
            stage.trainable = True
            try:
                g = stage.vjp(stage_cache, cot, out_dim=None)
            finally:
                stage.trainable = old_trainable
        else:
            g = stage.vjp(stage_cache, cot, out_dim=None)
        if g is None:
            return None
        if g.ndim == 1:
            g = g.unsqueeze(0)
        if g.ndim > 1 and g.shape[0] > 1:
            g = g.sum(0, keepdim=True)
        return g

    # ───────────────────── forward / caching ─────────────────────

    def forward(self, x):
        for st in self._dyn_stages:
            x = st(x)
        return x

    def build_cache(self, data, **kw):
        """Build per-stage caches."""
        x, y, *_ = data  # Allow extra elements in data tuple
        act = x
        stage_caches, stage_values = [], []

        for i, st in enumerate(self._dyn_stages):
            shares = self._stage_uses_stage0_params(st)
            # Frozen stages can still depend on stage-0 parameters when they
            # share the same provider object. Build their cache with temporary
            # trainable=True so we retain direct dr/dtheta terms.
            force_param_jac = (
                i > 0
                and shares
                and hasattr(st, "trainable")
                and not bool(getattr(st, "trainable"))
            )
            if force_param_jac:
                old_trainable = st.trainable
                st.trainable = True
                try:
                    ck = st.build_cache((act, y), **kw)
                finally:
                    st.trainable = old_trainable
            else:
                ck = st.build_cache((act, y), **kw)

            ck["_shares_stage0_params"] = bool(shares)
            stage_caches.append(ck)
            act = ck['f'].detach()
            stage_values.append(act)

        # Determine active parameter count from stage 0's Jacobian
        J0 = stage_caches[0].get('jac', None)
        P_active = int(J0.size(-1)) if (J0 is not None and J0.numel()) else self._P_ostp

        return {
            'x': x,
            'y': y,
            'f': stage_values[-1],
            'stage_caches': stage_caches,
            'stage_values': stage_values,
            'O': stage_values[-1].shape[-1],
            'SegmentedModel': False,
            'S': 1,
            'Pseg': P_active,
        }

    def _supports_fast_trace(self):
        return all(_supports_weighted_trace(st) for st in self._dyn_stages)

    def _trace_stage_caches_with_graph(self, cache):
        key = "_trace_stage_caches_graph"
        if key in cache:
            return cache[key]

        act = cache["x"]
        stage_caches = []
        for idx, st in enumerate(self._dyn_stages):
            y_i = _trace_target_like(cache["stage_caches"][idx])
            ck = st.build_cache((act, y_i))
            stage_caches.append(ck)
            act = ck["f"]

        cache[key] = stage_caches
        return stage_caches

    def _fast_trace_values_from_cache(self, cache, out_dim=None):
        if not self._supports_fast_trace():
            return None

        stage_caches = self._trace_stage_caches_with_graph(cache)
        x = cache["x"]
        outputs = range(int(cache["O"])) if out_dim is None else [int(out_dim)]
        vals = []
        for o in outputs:
            Q = self._trace_projection_for_output(cache, x, o)
            tau = _weighted_trace_chain_values(self._dyn_stages, stage_caches, x, Q)
            vals.append(tau[:, o])

        if out_dim is None:
            return torch.stack(vals, dim=1)
        return vals[0]

    def residuals(self, cache, *_, track_grad=False):
        r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    def _exact_residuals_with_graph(self, cache):
        act = cache["x"]
        for st in self._dyn_stages[:len(cache["stage_caches"])]:
            act = st(act)
        return cache["y"] - act

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        return self._residual_hessian_jvp_autograd(
            self._exact_residuals_with_graph,
            cache,
            v,
            correction_weights=correction_weights,
            out_dim=out_dim,
        )

    # ───────────────────── cumulative state Jacobian ─────────────────────

    def _get_cumulative_J(self, cache):
        """
        Returns J_cum = Jx[L-1] · ... · Jx[1]
        Shape: (B, O_final, O0)
        Computed once per cache.
        """
        if 'J_cum' in cache:
            return cache['J_cum']

        stage_caches = cache['stage_caches']
        B, O0 = stage_caches[0]['f'].shape
        J_cum = torch.eye(O0, dtype=stage_caches[0]['f'].dtype,
                          device=stage_caches[0]['f'].device).expand(B, O0, O0)

        for st, ck in zip(self._dyn_stages[1:], stage_caches[1:]):
            Jx = st.grad(ck)  # (B, O, I)
            J_cum = torch.bmm(Jx, J_cum)

        cache['J_cum'] = J_cum
        return J_cum

    # ───────────────────── grad (dF/dx) ─────────────────────

    def grad(self, cache, out_dim=None):
        """Jacobian of chain w.r.t. external inputs."""
        inner = cache.get('stage_caches', None)
        if inner is None:
            inner = self.build_cache((cache['x'], cache['y']))['stage_caches']

        J_tot = None
        for st, ck in zip(self._dyn_stages, inner):
            Jk = st.grad(ck, out_dim=None)
            J_tot = Jk if J_tot is None else torch.einsum('boi,bik->bok', Jk, J_tot)

        return J_tot[:, out_dim] if out_dim is not None else J_tot

    # ───────────────────── JVP (parameter space) ─────────────────────

    def jvp(self, cache, v, out_dim=None):
        """
        Parameter-space JVP of the final residual map.
        """
        v = torch.as_tensor(v, device=cache["x"].device, dtype=cache["x"].dtype)
        if v.ndim != 1 or v.numel() != self._P_ostp:
            raise ValueError(
                f"DynamicsSequentialAdaptor.jvp expects v shape ({self._P_ostp},), "
                f"got {tuple(v.shape)}"
            )
        stage_caches = cache["stage_caches"]
        tang = None

        for idx, (st, ck) in enumerate(zip(self._dyn_stages, stage_caches)):
            if tang is not None:
                Jx = st.grad(ck)  # (B, O_i, O_{i-1})
                tang = torch.einsum("boi,bi->bo", Jx, tang)

            if ck.get("_shares_stage0_params", False):
                dv_par = self._stage_param_jvp(st, ck, v)
                if dv_par is not None:
                    tang = dv_par if tang is None else (tang + dv_par)

        if tang is None:
            B = stage_caches[-1]["f"].size(0)
            O = stage_caches[-1]["f"].size(1)
            tang = stage_caches[-1]["f"].new_zeros(B, O)
        return tang[:, out_dim] if out_dim is not None else tang

    # ───────────────────── VJP (parameter space) ─────────────────────

    def vjp(self, cache, w, out_dim=None):
        """
        Parameter-space VJP of the final residual map.
        """
        stage_caches = cache["stage_caches"]
        B = stage_caches[-1]["f"].size(0)
        O_final = stage_caches[-1]["f"].size(1)

        cot = torch.as_tensor(w, device=stage_caches[-1]["f"].device, dtype=stage_caches[-1]["f"].dtype)
        if out_dim is not None:
            if cot.ndim == 1:
                cot = cot.unsqueeze(1)
            if cot.ndim == 2 and cot.size(1) == O_final:
                cot = cot[:, out_dim:out_dim + 1]
            elif cot.ndim == 2 and cot.size(1) == 1:
                pass
            else:
                raise ValueError(
                    f"DynamicsSequentialAdaptor.vjp unexpected w shape {tuple(cot.shape)} "
                    f"for out_dim={out_dim}"
                )
            one_hot = torch.nn.functional.one_hot(
                torch.tensor(int(out_dim), device=cot.device), num_classes=O_final
            ).to(cot.dtype)
            cot = cot * one_hot
        else:
            if cot.ndim == 1:
                if O_final != 1:
                    raise ValueError(
                        f"DynamicsSequentialAdaptor.vjp expected w shape (B,{O_final}) for multi-output; "
                        f"got {tuple(cot.shape)}"
                    )
                cot = cot.unsqueeze(1)
            elif cot.ndim != 2 or cot.size(1) != O_final:
                raise ValueError(
                    f"DynamicsSequentialAdaptor.vjp expected w shape (B,{O_final}); got {tuple(cot.shape)}"
                )
        if cot.size(0) != B:
            raise ValueError(
                f"DynamicsSequentialAdaptor.vjp batch mismatch: w has B={cot.size(0)}, cache has B={B}"
            )

        g_total = cot.new_zeros(1, self._P_ostp)
        for idx in range(len(stage_caches) - 1, -1, -1):
            st = self._dyn_stages[idx]
            ck = stage_caches[idx]
            if ck.get("_shares_stage0_params", False):
                gk = self._stage_param_vjp(st, ck, cot)
                if gk is not None:
                    g_total = g_total + gk
            if idx > 0:
                Jx = st.grad(ck)  # (B, O_i, O_{i-1})
                cot = torch.einsum("boi,bo->bi", Jx, cot)
        return g_total

    # ───────────────────── HVP ─────────────────────

    def hvp(self, cache, v, out_dim=None):
        """Gauss-Newton HVP: (J^T J) v"""
        Jv = self.jvp(cache, v, out_dim=out_dim)
        return self.vjp(cache, Jv, out_dim=out_dim).squeeze(0)

    # ───────────────────── diag / dense ─────────────────────

    def _get_JtJ_x(self, cache):
        """Return J_cum^T J_cum, computed once."""
        if 'JtJ_x' not in cache:
            Jx = self._get_cumulative_J(cache)  # (B, O, O0)
            cache['JtJ_x'] = torch.einsum('boj,bok->bjk', Jx, Jx)  # (B, O0, O0)
        return cache['JtJ_x']

    def _num_output_rows(self, cache, out_dim=None):
        B = int(cache["f"].size(0))
        O = int(cache["f"].size(1))
        return B if out_dim is not None else B * O

    def _row_jacobian_from_vjp(self, cache, out_dim=None):
        key = "_row_jacobian_all" if out_dim is None else f"_row_jacobian_{int(out_dim)}"
        if key in cache:
            return cache[key]

        B = int(cache["f"].size(0))
        O = int(cache["f"].size(1))
        P = int(self._P_ostp)
        dev = cache["f"].device
        dt = cache["f"].dtype

        if out_dim is None:
            rows = torch.empty(B * O, P, dtype=dt, device=dev)
            if P == 0:
                rows = rows[:, :0]
            else:
                probe = torch.zeros(B, O, dtype=dt, device=dev)
                row = 0
                for b in range(B):
                    for o in range(O):
                        probe.zero_()
                        probe[b, o] = 1.0
                        rows[row] = self.vjp(cache, probe, out_dim=None).reshape(-1)
                        row += 1
        else:
            rows = torch.empty(B, P, dtype=dt, device=dev)
            if P == 0:
                rows = rows[:, :0]
            else:
                probe = torch.zeros(B, dtype=dt, device=dev)
                for b in range(B):
                    probe.zero_()
                    probe[b] = 1.0
                    rows[b] = self.vjp(cache, probe, out_dim=out_dim).reshape(-1)

        cache[key] = rows.contiguous()
        return cache[key]

    def diag(self, cache, out_dim=None):
        """Diagonal of Gauss-Newton matrix."""
        P = self._P_ostp
        if P == 0:
            return cache["x"].new_zeros(1, 0)
        if self._num_output_rows(cache, out_dim=out_dim) <= P:
            rows = self._row_jacobian_from_vjp(cache, out_dim=out_dim)
        else:
            rows = _column_probe_jacobian(self, cache, P, out_dim=out_dim)
        return _gram_diag_from_rows(rows).unsqueeze(0)

    def dense(self, cache, out_dim=None):
        """Dense Gauss-Newton matrix."""
        P = self._P_ostp
        if P == 0:
            return cache["x"].new_zeros(0, 0)
        if self._num_output_rows(cache, out_dim=out_dim) <= P:
            rows = self._row_jacobian_from_vjp(cache, out_dim=out_dim)
        else:
            rows = _column_probe_jacobian(self, cache, P, out_dim=out_dim)
        return _gram_from_rows(rows)


# =============================================================================
# DynamicsStageSequentialAdaptor - with multi-step loss modes
# =============================================================================

class DynamicsStageSequentialAdaptor(_DynamicsProjectedTraceAutogradMixin, torch.nn.Module, LAProvider):
    """
    Sequential adaptor for dynamics with multi-step supervision and curriculum learning.

    This adaptor extends DynamicsSequentialAdaptor with:
    - loss_mode: "terminal" (supervise only last step) or "prefix" (supervise all steps)
    - _N_active: number of active stages for curriculum learning

    Uses the _Composite pattern for base_model (no self-managed parameters).
    """

    @staticmethod
    def _is_valid_provider(obj):
        """Check if obj has the required interface for a segmented provider."""
        if not hasattr(obj, 'base_model'):
            return False
        bm = obj.base_model
        return (hasattr(bm, 'build_global_map_for_all_segments') and
                hasattr(bm, 'parameters') and
                callable(getattr(bm, 'parameters', None)))

    @staticmethod
    def _find_segmented_provider(obj):
        """Walk .pot/.provider/.model until a valid segmented provider is found.

        Recognizes SegmentedAdaptor, DualSegmentedAdaptor, and other providers
        with the required base_model interface.
        Guards against infinite loops from self-referential attributes.
        """
        seen = set()
        while obj is not None:
            if id(obj) in seen:
                return None  # Avoid infinite loops
            seen.add(id(obj))

            # Check for SegmentedAdaptor or any provider with valid base_model
            if isinstance(obj, SegmentedAdaptor):
                return obj
            if DynamicsStageSequentialAdaptor._is_valid_provider(obj):
                return obj

            # Walk through container attributes
            for attr in ("pot", "provider", "model", "module", "_model"):
                if hasattr(obj, attr):
                    candidate = getattr(obj, attr)
                    if candidate is not obj:  # Guard against self-reference
                        obj = candidate
                        break
            else:
                return None
        return None

    def __init__(self, *stages: LAProvider, loss_mode: str = "terminal"):
        super().__init__()
        self._trace_autograd_notice_shown = False

        if len(stages) < 1:
            raise ValueError("DynamicsStageSequentialAdaptor needs at least one stage")

        # Use _dyn_stages to avoid auto-traversal by optimizer's _walk_providers
        self._dyn_stages: tuple[LAProvider, ...] = tuple(stages)

        # loss_mode: "terminal" -> only last step supervised
        #            "prefix"   -> supervise all intermediate steps
        self.loss_mode = str(loss_mode).lower().strip()
        self._N_active = len(self._dyn_stages)
        self._prefix_norm = True  # normalize multi-step objective by sqrt(N)
        # Tell ResidualsModule to preserve 3D target tensors (B, K, O) for multi-step supervision
        self.preserve_3d_targets = True

        # Validate: stage 0 must be trainable, later stages must be frozen
        st0 = self._dyn_stages[0]
        if st0.num_parameters() == 0:
            raise RuntimeError("Stage 0 must carry parameters (trainable=True)")

        for i, st in enumerate(self._dyn_stages[1:], start=1):
            if st.num_parameters() > 0:
                raise RuntimeError(f"Only stage 0 may be trainable; stage {i} has {st.num_parameters()} params")

        # Find the SegmentedAdaptor backing stage 0
        # Use __seg_provider (double underscore) to avoid auto-traversal
        self.__seg_provider = self._find_segmented_provider(st0)
        if self.__seg_provider is None:
            raise ValueError("Stage 0 must be backed by a SegmentedAdaptor")

        self._bm0 = self.__seg_provider.base_model

        # Build maps for the base model
        seg_all = torch.arange(self._bm0.num_segments, device=self._bm0.device, dtype=torch.long)
        self._bm0.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))

        # Size bookkeeping
        gm = self._bm0.all_global_map.to(torch.long)
        self._P_ostp = int(gm.numel())
        self._P_tsop = int(gm.max().item()) + 1 if gm.numel() else 0

        # _Composite pattern for base_model
        class _Composite:
            def __init__(self, outer: "DynamicsStageSequentialAdaptor"):
                self._o = outer
                self._bm = outer._bm0

            @property
            def device(self):
                return getattr(self._bm, "device", torch.device("cpu"))

            @property
            def dtype(self):
                return getattr(self._bm, "dtype", torch.float64)

            @property
            def num_parameters(self) -> int:
                return self._o._P_ostp

            @property
            def num_segments(self) -> int:
                return int(self._bm.num_segments)

            @property
            def Nout_size(self) -> int:
                return int(self._bm.Nout_size)

            def parameters(self):
                yield from self._bm.parameters()

            def update_model_parameters(self, p_any: torch.Tensor):
                P_os, P_ts = self._o._P_ostp, self._o._P_tsop
                if p_any.numel() == P_ts:
                    self._bm.update_model_parameters(p_any)
                    torch.nn.utils.vector_to_parameters(p_any, self._bm.parameters())
                elif p_any.numel() == P_os:
                    p_tsop = ostp_to_tsop(p_any, self._bm)
                    self._bm.update_model_parameters(p_tsop)
                    torch.nn.utils.vector_to_parameters(p_tsop, self._bm.parameters())
                else:
                    raise RuntimeError(f"Unexpected length {p_any.numel()}")

            def build_global_map_for_all_segments(self, all_segments, block_size):
                self._bm.build_global_map_for_all_segments(all_segments, block_size)

            @property
            def all_global_map(self):
                return self._bm.all_global_map

            @property
            def all_dimension_map(self):
                return getattr(self._bm, "all_dimension_map", None)

            def __getattr__(self, name):
                return getattr(self._bm, name)

        self.base_model = _Composite(self)

    # ───────────────────── Provider surface ─────────────────────

    def num_parameters(self) -> int:
        return self._P_ostp

    def parameters(self, recurse: bool = True):
        return self.base_model.parameters()

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        for name, p in self._bm0.named_parameters():
            yield f"{prefix}stage0.{name}", p

    @property
    def device(self):
        return self.base_model.device

    def extra_repr(self) -> str:
        return f"stages={len(self._dyn_stages)}, P_ostp={self._P_ostp}, loss_mode={self.loss_mode}"

    # ───────────────────── blocks() - yields LOCAL maps ─────────────────────

    def blocks(self, *_, **__):
        dev = self.device
        P = self._P_ostp

        if P == 0:
            yield dict(
                segments=None,
                global_map=torch.empty(0, dtype=torch.long, device=dev),
                analytic_map=torch.empty(0, dtype=torch.long, device=dev),
                dimension_map=None,
                weight=1.0,
                owner=id(self),
            )
            return

        idx = torch.arange(P, device=dev, dtype=torch.long)
        dmap = torch.full((P,), -1, device=dev, dtype=torch.long)

        yield dict(
            segments=None,
            global_map=idx,
            analytic_map=idx,
            dimension_map=dmap,
            param_idx=idx,
            weight=1.0,
            owner=id(self),
        )

    def pre_block(self, theta, **kw):
        if hasattr(self.__seg_provider, "pre_block"):
            return self.__seg_provider.pre_block(theta, **kw)
        return None

    def _stage_uses_stage0_params(self, stage) -> bool:
        """
        Return True if `stage` depends on the same parameter owner as stage 0.

        In shared-potential chains this is true for every stage, even when
        later stages are marked trainable=False.
        """
        if stage is self._dyn_stages[0]:
            return True
        prov = self._find_segmented_provider(stage)
        if prov is None:
            return False
        if prov is self.__seg_provider:
            return True
        bm = getattr(prov, "base_model", None)
        if bm is self._bm0:
            return True
        try:
            p0 = next(self._bm0.parameters())
            pk = next(bm.parameters()) if bm is not None else None
            if pk is not None and id(pk) == id(p0):
                return True
        except StopIteration:
            pass
        return False

    def _stage_param_jvp(self, stage, stage_cache, v):
        """
        Parameter JVP for a stage in residual semantics (dr/dtheta · v).
        """
        forced = hasattr(stage, "trainable") and not bool(getattr(stage, "trainable"))
        if forced:
            old_trainable = stage.trainable
            stage.trainable = True
            try:
                out = stage.jvp(stage_cache, v, out_dim=None)
            finally:
                stage.trainable = old_trainable
        else:
            out = stage.jvp(stage_cache, v, out_dim=None)
        if out is None:
            return None
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out

    def _stage_param_vjp(self, stage, stage_cache, cot):
        """
        Parameter VJP for a stage in residual semantics (dr/dtheta)^T · cot.
        """
        forced = hasattr(stage, "trainable") and not bool(getattr(stage, "trainable"))
        if forced:
            old_trainable = stage.trainable
            stage.trainable = True
            try:
                g = stage.vjp(stage_cache, cot, out_dim=None)
            finally:
                stage.trainable = old_trainable
        else:
            g = stage.vjp(stage_cache, cot, out_dim=None)
        if g is None:
            return None
        if g.ndim == 1:
            g = g.unsqueeze(0)
        if g.ndim > 1 and g.shape[0] > 1:
            g = g.sum(0, keepdim=True)
        return g

    # ───────────────────── target helper ─────────────────────

    def _target_for_stage(self, y, stage_idx, B, O):
        """Extract target for a given stage from y."""
        if y.dim() == 3:
            # y is (B, N, O) for prefix mode
            return y[:, stage_idx, :]
        else:
            # y is (B, O) for terminal mode - all stages use same target
            return y

    # ───────────────────── curriculum learning API ─────────────────────

    def set_active_steps(self, n: int):
        """Set the number of active stages for curriculum learning."""
        self._N_active = min(n, len(self._dyn_stages))

    def set_loss_mode(self, mode: str):
        """Set the loss mode: 'terminal' or 'prefix'."""
        self.loss_mode = str(mode).lower().strip()

    @property
    def stages(self):
        """Expose stages for compatibility (read-only access)."""
        return self._dyn_stages

    # ───────────────────── forward / caching ─────────────────────

    def forward(self, x):
        for st in self._dyn_stages[:self._N_active]:
            x = st(x)
        return x

    def build_cache(self, data, **kw):
        x, y, *_ = data
        act = x
        stage_caches, stage_values = [], []
        N = min(self._N_active, len(self._dyn_stages))

        for i, st in enumerate(self._dyn_stages[:N]):
            y_i = self._target_for_stage(y, i, B=act.size(0), O=act.size(-1))
            shares = self._stage_uses_stage0_params(st)
            force_param_jac = (
                i > 0
                and shares
                and hasattr(st, "trainable")
                and not bool(getattr(st, "trainable"))
            )
            if force_param_jac:
                old_trainable = st.trainable
                st.trainable = True
                try:
                    ck = st.build_cache((act, y_i), **kw)
                finally:
                    st.trainable = old_trainable
            else:
                ck = st.build_cache((act, y_i), **kw)
            ck["_shares_stage0_params"] = bool(shares)
            stage_caches.append(ck)
            f_i = ck['f']
            act = f_i.detach()
            stage_values.append(act)

        # Align targets to horizon
        if self.loss_mode == "prefix":
            y_slices = [self._target_for_stage(y, i, B=stage_values[i].size(0), O=stage_values[i].size(-1))
                        for i in range(N)]
            y_final = torch.stack(y_slices, dim=1)  # (B, N, O)
        else:
            y_final = self._target_for_stage(y, N - 1, B=stage_values[-1].size(0), O=stage_values[-1].size(-1))

        J0 = stage_caches[0].get('jac', None)
        P_active = int(J0.size(-1)) if (J0 is not None and J0.numel()) else self._P_ostp

        return {
            'x': x,
            'y': y_final,
            'f': stage_values[-1],
            'stage_caches': stage_caches,
            'stage_values': stage_values,
            'O': stage_caches[-1].get('O', stage_values[-1].shape[-1]),
            'SegmentedModel': False,
            'S': 1,
            'Pseg': P_active,
        }

    def _supports_fast_trace(self):
        N = min(self._N_active, len(self._dyn_stages))
        return all(_supports_weighted_trace(st) for st in self._dyn_stages[:N])

    def _trace_stage_caches_with_graph(self, cache):
        key = "_trace_stage_caches_graph"
        if key in cache:
            return cache[key]

        act = cache["x"]
        stage_caches = []
        N = len(cache["stage_caches"])
        for idx, st in enumerate(self._dyn_stages[:N]):
            y_i = _trace_target_like(cache["stage_caches"][idx])
            ck = st.build_cache((act, y_i))
            stage_caches.append(ck)
            act = ck["f"]

        cache[key] = stage_caches
        return stage_caches

    def _fast_trace_values_from_cache(self, cache, out_dim=None):
        if not self._supports_fast_trace():
            return None

        stage_caches = self._trace_stage_caches_with_graph(cache)
        stages = self._dyn_stages[:len(stage_caches)]
        x = cache["x"]
        outputs = range(int(cache["O"])) if out_dim is None else [int(out_dim)]
        vals = []
        for o in outputs:
            Q = self._trace_projection_for_output(cache, x, o)
            tau = _weighted_trace_chain_values(stages, stage_caches, x, Q)
            vals.append(tau[:, o])

        if out_dim is None:
            return torch.stack(vals, dim=1)
        return vals[0]

    def residuals(self, cache, *_, track_grad=False):
        if self.loss_mode == "prefix":
            # Stack predictions for all steps
            preds = torch.stack(cache['stage_values'], dim=1)  # (B, N, O)
            r = cache['y'] - preds
            if self._prefix_norm:
                r = r / math.sqrt(max(1, r.shape[1]))
        else:
            r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        """Residuals for line-search (parameter vector may have changed)."""
        x, y, *_ = data
        N = min(self._N_active, len(self._dyn_stages))
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)  # uses forward() with active horizon
            if self.loss_mode == "prefix":
                # Rebuild cache to get stage_values for all steps
                cache = self.build_cache((x, y))
                vals = cache['stage_values'][:N]
                yseq = cache['y']  # (B, N, O)
                rs = [yseq[:, i, ...] - vals[i] for i in range(len(vals))]
                r = torch.stack(rs, dim=1)  # (B, N, O)
                if self._prefix_norm:
                    r = r / math.sqrt(max(1, r.shape[1]))
            else:
                y_eff = self._target_for_stage(y, N - 1, B=x.size(0), O=x.size(-1))
                r = y_eff - f
        return r if track_grad else r.detach()

    def _exact_residuals_with_graph(self, cache):
        act = cache["x"]
        stage_values = []
        N = len(cache["stage_caches"])
        for st in self._dyn_stages[:N]:
            act = st(act)
            stage_values.append(act)

        if self.loss_mode == "prefix":
            preds = torch.stack(stage_values, dim=1)
            r = cache["y"] - preds
            if self._prefix_norm:
                r = r / math.sqrt(max(1, len(stage_values)))
            return r
        return cache["y"] - stage_values[-1]

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        return self._residual_hessian_jvp_autograd(
            self._exact_residuals_with_graph,
            cache,
            v,
            correction_weights=correction_weights,
            out_dim=out_dim,
        )

    # ───────────────────── cumulative state Jacobian ─────────────────────

    def _get_cumulative_J(self, cache, up_to=None):
        """Returns J_cum = Jx[up_to-1] · ... · Jx[1], shape (B, O, O0)."""
        key = f'J_cum_{up_to}'
        if key in cache:
            return cache[key]

        stage_caches = cache['stage_caches']
        N = up_to if up_to is not None else len(stage_caches)
        B, O0 = stage_caches[0]['f'].shape
        J_cum = torch.eye(O0, dtype=stage_caches[0]['f'].dtype,
                          device=stage_caches[0]['f'].device).expand(B, O0, O0).clone()

        for st, ck in zip(self._dyn_stages[1:N], stage_caches[1:N]):
            Jx = st.grad(ck)
            J_cum = torch.bmm(Jx, J_cum)

        cache[key] = J_cum
        return J_cum

    # ───────────────────── grad (dF/dx) ─────────────────────

    def grad(self, cache, out_dim=None):
        inner = cache.get('stage_caches', None)
        if inner is None:
            inner = self.build_cache((cache['x'], cache['y']))['stage_caches']

        J_tot = None
        for st, ck in zip(self._dyn_stages[:len(inner)], inner):
            Jk = st.grad(ck, out_dim=None)
            J_tot = Jk if J_tot is None else torch.einsum('boi,bik->bok', Jk, J_tot)

        return J_tot[:, out_dim] if out_dim is not None else J_tot

    # ───────────────────── JVP (parameter space) ─────────────────────

    def jvp(self, cache, v, out_dim=None):
        v = torch.as_tensor(v, device=cache["x"].device, dtype=cache["x"].dtype)
        if v.ndim != 1 or v.numel() != self._P_ostp:
            raise ValueError(
                f"DynamicsStageSequentialAdaptor.jvp expects v shape ({self._P_ostp},), "
                f"got {tuple(v.shape)}"
            )

        sc = cache["stage_caches"]
        N = len(sc)
        tang = None
        tangs = []

        for idx, (st, ck) in enumerate(zip(self._dyn_stages[:N], sc)):
            if tang is not None:
                Jx = st.grad(ck)
                tang = torch.einsum("boi,bi->bo", Jx, tang)

            if ck.get("_shares_stage0_params", False):
                dv_par = self._stage_param_jvp(st, ck, v)
                if dv_par is not None:
                    tang = dv_par if tang is None else (tang + dv_par)

            if tang is None:
                B = ck["f"].size(0)
                O = ck["f"].size(1)
                tang = ck["f"].new_zeros(B, O)

            if self.loss_mode == "prefix":
                tangs.append(tang)

        if self.loss_mode == "prefix":
            out = torch.stack(tangs, dim=1)  # (B, N, O)
            if self._prefix_norm:
                out = out / math.sqrt(max(1, N))
            return out[:, :, out_dim] if out_dim is not None else out

        return tang[:, out_dim] if out_dim is not None else tang

    # ───────────────────── VJP (parameter space) ─────────────────────

    def vjp(self, cache, w, out_dim=None):
        sc = cache["stage_caches"]
        N = len(sc)
        B = sc[-1]["f"].size(0)
        O_final = sc[-1]["f"].size(1)
        dt = sc[-1]["f"].dtype
        dev = sc[-1]["f"].device

        g_total = torch.zeros(1, self._P_ostp, dtype=dt, device=dev)

        if self.loss_mode == "prefix":
            ww = torch.as_tensor(w, device=dev, dtype=dt)
            if ww.ndim == 3:
                w3 = ww
            elif ww.ndim == 2:
                if ww.size(1) == N * O_final:
                    w3 = ww.view(B, N, O_final)
                elif ww.size(1) == N and out_dim is not None:
                    w3 = ww.unsqueeze(-1)  # (B, N, 1)
                else:
                    raise ValueError(
                        f"prefix vjp: unexpected w shape {tuple(ww.shape)}, N={N}, O={O_final}, out_dim={out_dim}"
                    )
            else:
                raise ValueError(f"prefix vjp: unexpected w shape {tuple(ww.shape)}")

            if w3.size(0) != B or w3.size(1) != N:
                raise ValueError(
                    f"prefix vjp batch/step mismatch: got {tuple(w3.shape)}, expected (B={B},N={N},O)"
                )

            if out_dim is not None:
                if w3.size(-1) == O_final:
                    one_hot = torch.nn.functional.one_hot(
                        torch.tensor(int(out_dim), device=dev), num_classes=O_final
                    ).to(dt)
                    w3 = w3 * one_hot
                elif w3.size(-1) == 1:
                    w_full = torch.zeros(B, N, O_final, dtype=dt, device=dev)
                    w_full[:, :, int(out_dim)] = w3.squeeze(-1)
                    w3 = w_full
                else:
                    raise ValueError(
                        f"prefix vjp unexpected last dim {w3.size(-1)} for out_dim={out_dim}"
                    )
            elif w3.size(-1) != O_final:
                raise ValueError(
                    f"prefix vjp expected last dim O={O_final}; got {w3.size(-1)}"
                )

            if self._prefix_norm:
                w3 = w3 / math.sqrt(max(1, N))

            cot = w3[:, -1, :]
            for idx in range(N - 1, -1, -1):
                st = self._dyn_stages[idx]
                ck = sc[idx]
                if ck.get("_shares_stage0_params", False):
                    gk = self._stage_param_vjp(st, ck, cot)
                    if gk is not None:
                        g_total = g_total + gk
                if idx > 0:
                    Jx = st.grad(ck)
                    cot = torch.einsum("boi,bo->bi", Jx, cot) + w3[:, idx - 1, :]
            return g_total

        cot = torch.as_tensor(w, device=dev, dtype=dt)
        if cot.ndim == 1:
            if cot.size(0) != B:
                raise ValueError(
                    f"terminal vjp batch mismatch: w has B={cot.size(0)}, cache has B={B}"
                )
            if out_dim is None:
                if O_final != 1:
                    raise ValueError(
                        f"terminal vjp expected w shape (B,{O_final}) for multi-output; got {tuple(cot.shape)}"
                    )
                cot = cot.unsqueeze(1)
            else:
                cot_full = torch.zeros(B, O_final, dtype=dt, device=dev)
                cot_full[:, int(out_dim)] = cot
                cot = cot_full
        elif cot.ndim == 2:
            if cot.size(1) == O_final:
                pass
            elif cot.size(1) == 1 and out_dim is not None:
                cot_full = torch.zeros(B, O_final, dtype=dt, device=dev)
                cot_full[:, int(out_dim)] = cot.squeeze(1)
                cot = cot_full
            else:
                raise ValueError(
                    f"terminal vjp expected w shape (B,{O_final}); got {tuple(cot.shape)}"
                )
        else:
            raise ValueError(
                f"terminal vjp expected w shape (B,{O_final}); got {tuple(cot.shape)}"
            )
        if cot.size(0) != B:
            raise ValueError(
                f"terminal vjp batch mismatch: w has B={cot.size(0)}, cache has B={B}"
            )
        if out_dim is not None:
            one_hot = torch.nn.functional.one_hot(
                torch.tensor(int(out_dim), device=dev), num_classes=O_final
            ).to(dt)
            cot = cot * one_hot

        for idx in range(N - 1, -1, -1):
            st = self._dyn_stages[idx]
            ck = sc[idx]
            if ck.get("_shares_stage0_params", False):
                gk = self._stage_param_vjp(st, ck, cot)
                if gk is not None:
                    g_total = g_total + gk
            if idx > 0:
                Jx = st.grad(ck)
                cot = torch.einsum("boi,bo->bi", Jx, cot)
        return g_total

    # ───────────────────── HVP ─────────────────────

    def hvp(self, cache, v, out_dim=None):
        Jv = self.jvp(cache, v, out_dim=out_dim)
        return self.vjp(cache, Jv, out_dim=out_dim).squeeze(0)

    # ───────────────────── diag / dense ─────────────────────

    def _num_output_rows(self, cache, out_dim=None):
        B = int(cache["f"].size(0))
        O = int(cache["f"].size(1))
        N = len(cache["stage_caches"])
        if self.loss_mode == "prefix":
            return B * N if out_dim is not None else B * N * O
        return B if out_dim is not None else B * O

    def _row_jacobian_from_vjp(self, cache, out_dim=None):
        suffix = "all" if out_dim is None else str(int(out_dim))
        key = f"_row_jacobian_{self.loss_mode}_{suffix}"
        if key in cache:
            return cache[key]

        B = int(cache["f"].size(0))
        O = int(cache["f"].size(1))
        N = len(cache["stage_caches"])
        P = int(self._P_ostp)
        dev = cache["f"].device
        dt = cache["f"].dtype

        if self.loss_mode == "prefix":
            if out_dim is None:
                rows = torch.empty(B * N * O, P, dtype=dt, device=dev)
                if P == 0:
                    rows = rows[:, :0]
                else:
                    probe = torch.zeros(B, N, O, dtype=dt, device=dev)
                    row = 0
                    for b in range(B):
                        for n in range(N):
                            for o in range(O):
                                probe.zero_()
                                probe[b, n, o] = 1.0
                                rows[row] = self.vjp(cache, probe, out_dim=None).reshape(-1)
                                row += 1
            else:
                rows = torch.empty(B * N, P, dtype=dt, device=dev)
                if P == 0:
                    rows = rows[:, :0]
                else:
                    probe = torch.zeros(B, N, dtype=dt, device=dev)
                    row = 0
                    for b in range(B):
                        for n in range(N):
                            probe.zero_()
                            probe[b, n] = 1.0
                            rows[row] = self.vjp(cache, probe, out_dim=out_dim).reshape(-1)
                            row += 1
        else:
            if out_dim is None:
                rows = torch.empty(B * O, P, dtype=dt, device=dev)
                if P == 0:
                    rows = rows[:, :0]
                else:
                    probe = torch.zeros(B, O, dtype=dt, device=dev)
                    row = 0
                    for b in range(B):
                        for o in range(O):
                            probe.zero_()
                            probe[b, o] = 1.0
                            rows[row] = self.vjp(cache, probe, out_dim=None).reshape(-1)
                            row += 1
            else:
                rows = torch.empty(B, P, dtype=dt, device=dev)
                if P == 0:
                    rows = rows[:, :0]
                else:
                    probe = torch.zeros(B, dtype=dt, device=dev)
                    for b in range(B):
                        probe.zero_()
                        probe[b] = 1.0
                        rows[b] = self.vjp(cache, probe, out_dim=out_dim).reshape(-1)

        cache[key] = rows.contiguous()
        return cache[key]

    def diag(self, cache, out_dim=None):
        P = self._P_ostp
        if P == 0:
            return cache["x"].new_zeros(1, 0)
        if self._num_output_rows(cache, out_dim=out_dim) <= P:
            rows = self._row_jacobian_from_vjp(cache, out_dim=out_dim)
        else:
            rows = _column_probe_jacobian(self, cache, P, out_dim=out_dim)
        return _gram_diag_from_rows(rows).unsqueeze(0)

    def dense(self, cache, out_dim=None):
        P = self._P_ostp
        if P == 0:
            return cache["x"].new_zeros(0, 0)
        if self._num_output_rows(cache, out_dim=out_dim) <= P:
            rows = self._row_jacobian_from_vjp(cache, out_dim=out_dim)
        else:
            rows = _column_probe_jacobian(self, cache, P, out_dim=out_dim)
        return _gram_from_rows(rows)



# =============================================================================
# DynamicsMultipleShootingAdaptor - multiple-shooting dynamics with continuity defects
# =============================================================================

class DynamicsMultipleShootingAdaptor(DynamicsStageSequentialAdaptor):
    """
    Multiple-shooting variant of :class:`DynamicsStageSequentialAdaptor`.

    The wrapped dynamics stages are split into windows. Each window starts from
    either the provided batch initial condition ``x`` (first window, by default)
    or from a learnable shot state. Continuity defects between consecutive
    windows are added as extra least-squares residuals.

    This implementation is intentionally conservative:
      * it keeps the LM-facing provider interface unchanged,
      * it exposes one composite parameter vector
            [ shared model params in OSTP | shot-state deltas ],
      * it currently assumes a fixed batch size for the shot-state parameters,
        which makes it best suited to one long trajectory (``B=1``).

    Parameters
    ----------
    stages:
        Dynamics stages, as for ``DynamicsStageSequentialAdaptor``.
    boundaries:
        Strictly increasing stage-boundary indices, including ``0`` and
        ``len(stages)``. Example: ``[0, 16, 32, 48, 64]``.
    state_dim:
        Dimension of the dynamical state carried between windows. Required unless
        it can be inferred from ``initial_shots``.
    loss_mode:
        ``"prefix"`` supervises every active stage; ``"terminal"`` supervises
        only the final active stage.
    continuity_weight:
        Weight for continuity-defect residuals.
    shot_prior_weight:
        Weight for the quadratic shot-delta prior.
    fit_first_shot:
        If ``True``, the first window also starts from a learnable shot state.
        Otherwise it starts from the batch input ``x``.
    shot_batch_size:
        Number of trajectories for which shot states are stored. This must match
        the batch size seen at training time. The intended use is ``1``.
    initial_shots:
        Optional initial shot values. Shape ``(K,O)`` / ``(1,K,O)`` when
        ``fit_first_shot=True`` and ``(K-1,O)`` / ``(1,K-1,O)`` otherwise.
    """

    def __init__(
        self,
        *stages: LAProvider,
        boundaries,
        state_dim: int | None = None,
        loss_mode: str = "prefix",
        continuity_weight: float = 1.0,
        shot_prior_weight: float = 0.0,
        fit_first_shot: bool = False,
        shot_batch_size: int = 1,
        initial_shots: torch.Tensor | None = None,
    ):
        super().__init__(*stages, loss_mode=loss_mode)

        n_total = len(self._dyn_stages)
        bd = tuple(int(b) for b in boundaries)
        if len(bd) < 2:
            raise ValueError("DynamicsMultipleShootingAdaptor needs at least two boundary entries")
        if bd[0] != 0 or bd[-1] != n_total:
            raise ValueError(f"boundaries must start at 0 and end at len(stages)={n_total}")
        if any(b1 >= b2 for b1, b2 in zip(bd[:-1], bd[1:])):
            raise ValueError("boundaries must be strictly increasing")

        self._window_boundaries = bd
        self._num_windows = len(bd) - 1
        self.fit_first_shot = bool(fit_first_shot)
        self.continuity_weight = float(continuity_weight)
        self.shot_prior_weight = float(shot_prior_weight)
        self.shot_batch_size = int(shot_batch_size)
        if self.shot_batch_size <= 0:
            raise ValueError("shot_batch_size must be >= 1")

        if initial_shots is not None:
            init = torch.as_tensor(initial_shots, dtype=self._bm0.dtype, device=self._bm0.device)
            if init.ndim == 2:
                init = init.unsqueeze(0)
            if init.ndim != 3:
                raise ValueError("initial_shots must have shape (K,O) or (B,K,O)")
            if state_dim is None:
                state_dim = int(init.size(-1))
        if state_dim is None:
            raise ValueError("state_dim must be provided unless initial_shots is given")
        self.state_dim = int(state_dim)
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")

        self._free_starts = tuple(self._window_boundaries[:-1] if self.fit_first_shot else self._window_boundaries[1:-1])
        self._free_start_to_index = {int(s): i for i, s in enumerate(self._free_starts)}
        self._num_free_shots = len(self._free_starts)

        if initial_shots is None:
            init = torch.zeros(
                self.shot_batch_size,
                self._num_free_shots,
                self.state_dim,
                dtype=self._bm0.dtype,
                device=self._bm0.device,
            )
            ref_init = init.clone()
            delta_init = init.clone()
            shots_initialized = False
        else:
            init = init.to(device=self._bm0.device, dtype=self._bm0.dtype)
            want_k = self._num_free_shots
            if init.size(1) != want_k:
                raise ValueError(
                    f"initial_shots has {init.size(1)} shots, expected {want_k} from boundaries/fit_first_shot"
                )
            if init.size(-1) != self.state_dim:
                raise ValueError(
                    f"initial_shots state dimension {init.size(-1)} != requested state_dim {self.state_dim}"
                )
            if init.size(0) == 1 and self.shot_batch_size != 1:
                init = init.expand(self.shot_batch_size, -1, -1).clone()
            elif init.size(0) != self.shot_batch_size:
                raise ValueError(
                    f"initial_shots batch size {init.size(0)} != shot_batch_size {self.shot_batch_size}"
                )
            ref_init = init.clone()
            delta_init = torch.zeros_like(init)
            shots_initialized = True

        self.shot_delta = torch.nn.Parameter(delta_init)
        self.register_buffer("shot_reference", ref_init.clone(), persistent=True)
        self.register_buffer("shot_initialized", torch.tensor(bool(shots_initialized)), persistent=True)

        self._P_model_ostp = int(super().num_parameters())
        model_params = list(self._bm0.parameters())
        self._P_model_tsop = int(sum(p.numel() for p in model_params))
        self._P_shots = int(self.shot_delta.numel())
        self._P_total = int(self._P_model_ostp + self._P_shots)
        self._P_total_tsop = int(self._P_model_tsop + self._P_shots)
        self._P_ostp = self._P_total
        self._P_tsop = self._P_total_tsop

        self._params_relocated_to_owner = True

        class _Composite:
            def __init__(self, outer: "DynamicsMultipleShootingAdaptor"):
                self._o = outer
                self._bm = outer._bm0
                self.all_global_map = None
                self.all_dimension_map = None

            @property
            def device(self):
                return getattr(self._bm, "device", torch.device("cpu"))

            @property
            def dtype(self):
                return getattr(self._bm, "dtype", torch.float64)

            @property
            def num_parameters(self) -> int:
                return int(self._o._P_total)

            @property
            def num_segments(self) -> int:
                return int(self._bm.num_segments)

            @property
            def Nout_size(self) -> int:
                return int(self._bm.Nout_size)

            def parameters(self):
                seen = set()
                for p in self._bm.parameters():
                    pid = id(p)
                    if pid in seen:
                        continue
                    seen.add(pid)
                    yield p
                yield self._o.shot_delta

            def update_model_parameters(self, p_tsop: torch.Tensor):
                o = self._o
                if p_tsop.numel() != o._P_total_tsop:
                    raise RuntimeError(
                        f"DynamicsMultipleShootingAdaptor.update_model_parameters: bad length {p_tsop.numel()} "
                        f"(expected {o._P_total_tsop})"
                    )
                p_model = p_tsop[:o._P_model_tsop]
                p_shot = p_tsop[o._P_model_tsop:]
                if o._P_model_tsop > 0:
                    self._bm.update_model_parameters(p_model)
                    torch.nn.utils.vector_to_parameters(p_model, self._bm.parameters())
                with torch.no_grad():
                    self._o.shot_delta.copy_(p_shot.view_as(self._o.shot_delta))

            def load_full_parameters_tsop_(self, p_tsop: torch.Tensor):
                o = self._o
                if p_tsop.numel() != o._P_total_tsop:
                    raise RuntimeError(
                        f"DynamicsMultipleShootingAdaptor.load_full_parameters_tsop_: "
                        f"bad length {p_tsop.numel()} (expected {o._P_total_tsop})"
                    )
                p_model = p_tsop[:o._P_model_tsop]
                p_shot = p_tsop[o._P_model_tsop:]
                if o._P_model_tsop > 0:
                    load_full = getattr(self._bm, "load_full_parameters_tsop_", None)
                    if callable(load_full):
                        load_full(p_model)
                    else:
                        self._bm.update_model_parameters(p_model)
                        self._bm.commit_fixed_parameters_to_fit_()
                with torch.no_grad():
                    o.shot_delta.copy_(p_shot.view_as(o.shot_delta))

            def commit_fixed_parameters_to_fit_(self):
                commit_fixed = getattr(self._bm, "commit_fixed_parameters_to_fit_", None)
                if callable(commit_fixed):
                    commit_fixed()

            def commit_fit_parameters_to_fixed_(self):
                commit_fit = getattr(self._bm, "commit_fit_parameters_to_fixed_", None)
                if callable(commit_fit):
                    commit_fit()

            def _refresh_parameters_from_fixed(self):
                """Compatibility alias for fixed-to-fit synchronization."""
                self.commit_fixed_parameters_to_fit_()

            def build_global_map_for_all_segments(self, all_segments, block_size):
                o = self._o
                self._bm.build_global_map_for_all_segments(all_segments, block_size)
                gm_model = getattr(self._bm, "all_global_map", None)
                if not torch.is_tensor(gm_model):
                    gm_model = torch.arange(o._P_model_ostp, device=self.device, dtype=torch.long)
                else:
                    gm_model = gm_model.to(device=self.device, dtype=torch.long)
                dm_model = getattr(self._bm, "all_dimension_map", None)
                if not torch.is_tensor(dm_model) or dm_model.numel() != gm_model.numel():
                    dm_model = torch.full_like(gm_model, -1, dtype=torch.long)
                gm_shot = torch.arange(o._P_shots, device=self.device, dtype=torch.long) + o._P_model_tsop
                dm_shot = torch.full((o._P_shots,), -1, device=self.device, dtype=torch.long)
                self.all_global_map = torch.cat((gm_model, gm_shot), dim=0)
                self.all_dimension_map = torch.cat((dm_model, dm_shot), dim=0)

            def __getattr__(self, name):
                return getattr(self._bm, name)

        self.base_model = _Composite(self)
        seg_all = torch.arange(self._bm0.num_segments, device=self._bm0.device, dtype=torch.long)
        self.base_model.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))

    def requests_primary(self, bm) -> bool:
        return bm is self.base_model

    def output_major(self, bm) -> bool:
        return bm is self.base_model

    def base_models(self):
        return [self.base_model]

    def num_parameters(self) -> int:
        return int(self._P_total)

    def parameters(self, recurse: bool = True):
        return self.base_model.parameters()

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        seen = set()
        for name, p in self._bm0.named_parameters():
            pid = id(p)
            if pid in seen and remove_duplicate:
                continue
            seen.add(pid)
            yield f"{prefix}stage0.{name}", p
        yield f"{prefix}shot_delta", self.shot_delta

    def named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        yield f"{prefix}shot_reference", self.shot_reference
        yield f"{prefix}shot_initialized", self.shot_initialized
        for name, b in self._bm0.named_buffers():
            yield f"{prefix}stage0.{name}", b

    def extra_repr(self) -> str:
        return (
            f"stages={len(self._dyn_stages)}, windows={self._num_windows}, "
            f"free_shots={self._num_free_shots}, P_model={self._P_model_ostp}, "
            f"P_shots={self._P_shots}, loss_mode={self.loss_mode}"
        )

    @property
    def window_boundaries(self):
        return self._window_boundaries

    @property
    def num_free_shots(self) -> int:
        return self._num_free_shots

    def set_continuity_weight(self, w: float):
        self.continuity_weight = float(w)

    def set_shot_prior_weight(self, w: float):
        self.shot_prior_weight = float(w)

    def zero_shot_deltas(self):
        with torch.no_grad():
            self.shot_delta.zero_()

    def set_shot_reference(self, ref: torch.Tensor, *, zero_deltas: bool = False):
        ref = torch.as_tensor(ref, device=self.shot_reference.device, dtype=self.shot_reference.dtype)
        if ref.ndim == 2:
            ref = ref.unsqueeze(0)
        if ref.shape != self.shot_reference.shape:
            raise ValueError(
                f"shot reference has shape {tuple(ref.shape)}, expected {tuple(self.shot_reference.shape)}"
            )
        with torch.no_grad():
            self.shot_reference.copy_(ref)
            self.shot_initialized.fill_(True)
            if zero_deltas:
                self.shot_delta.zero_()

    def initialize_shots_from_batch(self, data, *, zero_deltas: bool = True):
        if len(data) < 2:
            raise ValueError("initialize_shots_from_batch expects at least (x, y)")
        x, y = data[0], data[1]
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if y.ndim != 3:
            raise ValueError("initialize_shots_from_batch requires prefix targets with shape (B, N, O)")
        B = int(x.size(0))
        if B != self.shot_batch_size:
            raise ValueError(
                f"shot initialization batch size {B} != shot_batch_size {self.shot_batch_size}"
            )
        if x.size(-1) != self.state_dim or y.size(-1) != self.state_dim:
            raise ValueError(
                f"state dimension mismatch: x has {x.size(-1)}, y has {y.size(-1)}, expected {self.state_dim}"
            )
        ref = torch.zeros_like(self.shot_reference)
        for j, start in enumerate(self._free_starts):
            if start == 0:
                ref[:, j, :] = x
            else:
                idx = int(start) - 1
                if idx < 0 or idx >= y.size(1):
                    raise ValueError(
                        f"cannot initialize shot at stage start {start} from target with horizon {y.size(1)}"
                    )
                ref[:, j, :] = y[:, idx, :]
        self.set_shot_reference(ref, zero_deltas=zero_deltas)

    def _split_param_vec(self, v: torch.Tensor):
        v = torch.as_tensor(v, device=self.device, dtype=self.shot_delta.dtype)
        if v.ndim != 1 or v.numel() != self._P_total:
            raise ValueError(
                f"DynamicsMultipleShootingAdaptor expects parameter vector of shape ({self._P_total},), "
                f"got {tuple(v.shape)}"
            )
        v_model = v[:self._P_model_ostp]
        v_shots = v[self._P_model_ostp:].view(self.shot_batch_size, self._num_free_shots, self.state_dim)
        return v_model, v_shots

    def _trace_param_grad_vector(self, scalar):
        device, dtype = scalar.device, scalar.dtype
        if not scalar.requires_grad:
            return torch.zeros(self._P_total, device=device, dtype=dtype)
        params_model = list(self._bm0.parameters())
        params = params_model + [self.shot_delta]
        grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True)

        g_model_tsop = self._flatten_param_grads(
            params_model,
            grads[:len(params_model)],
            device=device,
            dtype=dtype,
        )
        if g_model_tsop.numel() == 0:
            g_model = torch.zeros(self._P_model_ostp, device=device, dtype=dtype)
        else:
            g_model = tsop_to_ostp(g_model_tsop, self._bm0)

        g_shot = (torch.zeros_like(self.shot_delta) if grads[-1] is None else grads[-1]).reshape(-1)
        return torch.cat((g_model, g_shot), dim=0)

    def _stage_model_jvp(self, stage, stage_cache, v_model):
        forced = hasattr(stage, "trainable") and not bool(getattr(stage, "trainable"))
        if forced:
            old_trainable = stage.trainable
            stage.trainable = True
            try:
                out = stage.jvp(stage_cache, v_model, out_dim=None)
            finally:
                stage.trainable = old_trainable
        else:
            out = stage.jvp(stage_cache, v_model, out_dim=None)
        if out is None:
            return None
        if out.ndim == 1:
            out = out.unsqueeze(1)
        return out

    def _stage_model_vjp(self, stage, stage_cache, cot):
        forced = hasattr(stage, "trainable") and not bool(getattr(stage, "trainable"))
        if forced:
            old_trainable = stage.trainable
            stage.trainable = True
            try:
                g = stage.vjp(stage_cache, cot, out_dim=None)
            finally:
                stage.trainable = old_trainable
        else:
            g = stage.vjp(stage_cache, cot, out_dim=None)
        if g is None:
            return None
        if g.ndim == 1:
            g = g.unsqueeze(0)
        if g.ndim > 1 and g.shape[0] > 1:
            g = g.sum(0, keepdim=True)
        return g

    def _active_window_ranges(self, n_active: int):
        n_active = int(max(0, min(n_active, len(self._dyn_stages))))
        if n_active <= 0:
            return []
        starts = [b for b in self._window_boundaries if b < n_active]
        if not starts or starts[0] != 0:
            starts = [0] + starts
        if starts[-1] != n_active:
            starts.append(n_active)
        out = []
        for a, b in zip(starts[:-1], starts[1:]):
            if b > a:
                out.append((int(a), int(b)))
        return out

    def _free_shot_state(self, shot_idx: int):
        return self.shot_reference[:, shot_idx, :] + self.shot_delta[:, shot_idx, :]

    def _window_start_info(self, wstart: int, x: torch.Tensor):
        shot_idx = self._free_start_to_index.get(int(wstart), None)
        if shot_idx is None:
            return dict(start_state=x, shot_idx=None, uses_input=True)
        return dict(start_state=self._free_shot_state(shot_idx), shot_idx=int(shot_idx), uses_input=False)

    def forward(self, x):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if int(x.size(0)) != self.shot_batch_size:
            raise ValueError(
                f"DynamicsMultipleShootingAdaptor.forward got batch size {x.size(0)}, expected {self.shot_batch_size}"
            )
        final = x
        for wstart, wend in self._active_window_ranges(self._N_active):
            info = self._window_start_info(wstart, x)
            act = info['start_state']
            for st in self._dyn_stages[wstart:wend]:
                act = st(act)
            final = act
        return final

    def build_cache(self, data, **kw):
        if len(data) == 2:
            x, y = data
        elif len(data) >= 3:
            x, y, _y_sigma = data[0], data[1], data[2]
        else:
            raise ValueError("data must be (x,y) or (x,y,y_sigma)")

        if x.ndim == 1:
            x = x.unsqueeze(0)
        B = int(x.size(0))
        if B != self.shot_batch_size:
            raise ValueError(
                f"DynamicsMultipleShootingAdaptor.build_cache got batch size {B}, expected {self.shot_batch_size}"
            )
        if int(x.size(-1)) != self.state_dim:
            raise ValueError(
                f"input state dimension {x.size(-1)} != configured state_dim {self.state_dim}"
            )

        stage_caches, stage_values = [], []
        window_infos = []
        active_ranges = self._active_window_ranges(self._N_active)
        N = sum(wend - wstart for wstart, wend in active_ranges)

        for w_idx, (wstart, wend) in enumerate(active_ranges):
            info = self._window_start_info(wstart, x)
            act = info['start_state']
            stage_idx_global = []
            stage_idx_local = []
            start_state = act
            for i in range(wstart, wend):
                st = self._dyn_stages[i]
                y_i = self._target_for_stage(y, i, B=act.size(0), O=act.size(-1))
                shares = self._stage_uses_stage0_params(st)
                force_param_jac = (
                    i > 0
                    and shares
                    and hasattr(st, "trainable")
                    and not bool(getattr(st, "trainable"))
                )
                if force_param_jac:
                    old_trainable = st.trainable
                    st.trainable = True
                    try:
                        ck = st.build_cache((act, y_i), **kw)
                    finally:
                        st.trainable = old_trainable
                else:
                    ck = st.build_cache((act, y_i), **kw)
                ck["_shares_stage0_params"] = bool(shares)
                ck["_global_stage_idx"] = int(i)
                ck["_window_idx"] = int(w_idx)
                stage_caches.append(ck)
                f_i = ck['f']
                act = f_i.detach()
                stage_values.append(act)
                stage_idx_global.append(int(i))
                stage_idx_local.append(len(stage_caches) - 1)

            window_infos.append(dict(
                start=int(wstart),
                end=int(wend),
                start_state=start_state,
                end_state=act,
                shot_idx=info['shot_idx'],
                uses_input=bool(info['uses_input']),
                stage_idx_global=tuple(stage_idx_global),
                stage_idx_local=tuple(stage_idx_local),
            ))

        if N == 0:
            raise RuntimeError("DynamicsMultipleShootingAdaptor has no active stages")

        if self.loss_mode == "prefix":
            y_slices = [
                self._target_for_stage(y, i, B=stage_values[k].size(0), O=stage_values[k].size(-1))
                for k, i in enumerate(range(N))
            ]
            y_obs = torch.stack(y_slices, dim=1)
        else:
            y_obs = self._target_for_stage(y, N - 1, B=stage_values[-1].size(0), O=stage_values[-1].size(-1))

        active_shot_indices = [win['shot_idx'] for win in window_infos if win['shot_idx'] is not None]
        continuity_pairs = []
        for cur_idx in range(len(window_infos) - 1):
            nxt = window_infos[cur_idx + 1]
            if nxt['shot_idx'] is None:
                continue
            continuity_pairs.append(dict(
                cur_window=int(cur_idx),
                next_window=int(cur_idx + 1),
                next_shot_idx=int(nxt['shot_idx']),
            ))

        J0 = stage_caches[0].get('jac', None)
        P_active = int(J0.size(-1)) if (J0 is not None and J0.numel()) else self._P_model_ostp

        return {
            'x': x,
            'y': y,
            'y_obs': y_obs,
            'f': stage_values[-1],
            'stage_caches': stage_caches,
            'stage_values': stage_values,
            'window_infos': window_infos,
            'continuity_pairs': continuity_pairs,
            'active_shot_indices': tuple(int(i) for i in active_shot_indices),
            'obs_count': int(N if self.loss_mode == "prefix" else 1),
            'O': stage_caches[-1].get('O', stage_values[-1].shape[-1]),
            'SegmentedModel': False,
            'S': 1,
            'Pseg': P_active,
        }

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        del cache, v, correction_weights, out_dim
        # Multiple-shooting augments the model parameters with shot-state deltas.
        # Keep the exact-curvature lane conservative until that enlarged
        # parameter space is implemented explicitly.
        return None

    def _supports_fast_trace(self):
        return all(_supports_weighted_trace(st) for st in self._dyn_stages[:self._N_active])

    def _trace_stage_caches_with_graph(self, cache):
        key = "_trace_stage_caches_graph"
        if key in cache:
            return cache[key]

        if not cache["window_infos"]:
            cache[key] = dict(uses_input=False, stages=(), stage_caches=())
            return cache[key]

        win = cache["window_infos"][-1]
        if not win["uses_input"]:
            cache[key] = dict(uses_input=False, stages=(), stage_caches=())
            return cache[key]

        act = cache["x"]
        stage_caches = []
        stages = []
        for loc_idx in win["stage_idx_local"]:
            ck_old = cache["stage_caches"][loc_idx]
            st = self._dyn_stages[ck_old["_global_stage_idx"]]
            y_i = _trace_target_like(ck_old)
            ck = st.build_cache((act, y_i))
            stage_caches.append(ck)
            stages.append(st)
            act = ck["f"]

        cache[key] = dict(uses_input=True, stages=tuple(stages), stage_caches=tuple(stage_caches))
        return cache[key]

    def _fast_trace_values_from_cache(self, cache, out_dim=None):
        if not self._supports_fast_trace():
            return None

        trace_cache = self._trace_stage_caches_with_graph(cache)
        if not trace_cache["uses_input"]:
            B = int(cache["x"].shape[0])
            O = int(cache["O"])
            z = cache["x"].new_zeros(B, O)
            return z if out_dim is None else z[:, int(out_dim)]

        x = cache["x"]
        outputs = range(int(cache["O"])) if out_dim is None else [int(out_dim)]
        vals = []
        for o in outputs:
            Q = self._trace_projection_for_output(cache, x, o)
            tau = _weighted_trace_chain_values(trace_cache["stages"], trace_cache["stage_caches"], x, Q)
            vals.append(tau[:, o])

        if out_dim is None:
            return torch.stack(vals, dim=1)
        return vals[0]

    def _obs_scale(self, cache) -> float:
        if self.loss_mode == "prefix" and self._prefix_norm:
            return 1.0 / math.sqrt(max(1, cache['obs_count']))
        return 1.0

    def _layout(self, cache):
        B = int(cache['f'].size(0))
        O = int(cache['f'].size(1))
        n_obs = int(cache['obs_count'])
        obs_cols = n_obs * O
        cont_cols = int(len(cache['continuity_pairs']) * O) if self.continuity_weight > 0.0 else 0
        prior_cols = int(len(cache['active_shot_indices']) * O) if self.shot_prior_weight > 0.0 else 0
        total = obs_cols + cont_cols + prior_cols
        return dict(B=B, O=O, n_obs=n_obs, obs_cols=obs_cols, cont_cols=cont_cols, prior_cols=prior_cols, total=total)

    def residuals(self, cache, *_, track_grad=False):
        B = int(cache['f'].size(0))
        obs_scale = self._obs_scale(cache)
        pieces = []

        if self.loss_mode == "prefix":
            preds = torch.stack(cache['stage_values'], dim=1)
            r_obs = (cache['y_obs'] - preds) * obs_scale
            pieces.append(r_obs.reshape(B, -1))
        else:
            r_obs = cache['y_obs'] - cache['f']
            pieces.append(r_obs.reshape(B, -1))

        if self.continuity_weight > 0.0 and cache['continuity_pairs']:
            cscale = math.sqrt(self.continuity_weight)
            r_cont = []
            for item in cache['continuity_pairs']:
                cur = cache['window_infos'][item['cur_window']]
                nxt = cache['window_infos'][item['next_window']]
                r_cont.append(cscale * (nxt['start_state'] - cur['end_state']))
            pieces.append(torch.cat([t.reshape(B, -1) for t in r_cont], dim=1))

        if self.shot_prior_weight > 0.0 and cache['active_shot_indices']:
            pscale = math.sqrt(self.shot_prior_weight)
            delta = self.shot_delta.index_select(
                1, torch.as_tensor(cache['active_shot_indices'], device=self.shot_delta.device, dtype=torch.long)
            )
            pieces.append((pscale * delta).reshape(B, -1))

        r = torch.cat(pieces, dim=1) if pieces else cache['f'].new_zeros(B, 0)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        cache = self.build_cache(data)
        r = self.residuals(cache, data, track_grad=track_grad)
        return r if track_grad else r.detach()

    def grad(self, cache, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("DynamicsMultipleShootingAdaptor.grad does not support out_dim")
        wins = cache['window_infos']
        B = int(cache['f'].size(0))
        O = int(cache['f'].size(1))
        if len(wins) != 1 or not wins[0]['uses_input']:
            return cache['f'].new_zeros(B, O, O)
        J_tot = None
        for idx in wins[0]['stage_idx_local']:
            st = self._dyn_stages[cache['stage_caches'][idx]['_global_stage_idx']]
            ck = cache['stage_caches'][idx]
            Jk = st.grad(ck, out_dim=None)
            J_tot = Jk if J_tot is None else torch.einsum('boi,bik->bok', Jk, J_tot)
        return J_tot

    def jvp(self, cache, v, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("DynamicsMultipleShootingAdaptor.jvp does not support out_dim")
        v_model, v_shots = self._split_param_vec(v)
        B = int(cache['f'].size(0))
        O = int(cache['f'].size(1))
        obs_scale = self._obs_scale(cache)
        pieces = []
        obs_parts = []
        end_tangents = []

        for win in cache['window_infos']:
            tang = None
            if win['shot_idx'] is not None:
                tang = -v_shots[:, win['shot_idx'], :]
            for loc_idx in win['stage_idx_local']:
                ck = cache['stage_caches'][loc_idx]
                st = self._dyn_stages[ck['_global_stage_idx']]
                if tang is not None:
                    Jx = st.grad(ck)
                    tang = torch.einsum('boi,bi->bo', Jx, tang)
                if ck.get('_shares_stage0_params', False):
                    dv_par = self._stage_model_jvp(st, ck, v_model)
                    if dv_par is not None:
                        tang = dv_par if tang is None else (tang + dv_par)
                if tang is None:
                    tang = ck['f'].new_zeros(B, O)
                if self.loss_mode == 'prefix':
                    obs_parts.append(obs_scale * tang)
            end_tangents.append(tang if tang is not None else cache['f'].new_zeros(B, O))

        if self.loss_mode == 'prefix':
            pieces.append(torch.stack(obs_parts, dim=1).reshape(B, -1))
        else:
            pieces.append(end_tangents[-1].reshape(B, -1))

        if self.continuity_weight > 0.0 and cache['continuity_pairs']:
            cscale = math.sqrt(self.continuity_weight)
            cont_parts = []
            for item in cache['continuity_pairs']:
                direct = v_shots[:, item['next_shot_idx'], :]
                cont_parts.append(cscale * (direct + end_tangents[item['cur_window']]))
            pieces.append(torch.cat([t.reshape(B, -1) for t in cont_parts], dim=1))

        if self.shot_prior_weight > 0.0 and cache['active_shot_indices']:
            pscale = math.sqrt(self.shot_prior_weight)
            idx = torch.as_tensor(cache['active_shot_indices'], device=v_shots.device, dtype=torch.long)
            pieces.append((pscale * v_shots.index_select(1, idx)).reshape(B, -1))

        return torch.cat(pieces, dim=1) if pieces else cache['f'].new_zeros(B, 0)

    def vjp(self, cache, w, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("DynamicsMultipleShootingAdaptor.vjp does not support out_dim")
        layout = self._layout(cache)
        B, O = layout['B'], layout['O']
        dev = cache['f'].device
        dt = cache['f'].dtype

        ww = torch.as_tensor(w, device=dev, dtype=dt)
        if ww.ndim == 1:
            if B != 1:
                raise ValueError(
                    f"vjp received a flat vector of length {ww.numel()} for batch size {B}; expected (B,R)"
                )
            ww = ww.unsqueeze(0)
        if ww.ndim != 2 or ww.size(0) != B:
            raise ValueError(f"vjp expected w shape (B,R); got {tuple(ww.shape)}")
        if ww.size(1) != layout['total']:
            raise ValueError(
                f"vjp expected residual width {layout['total']}; got {ww.size(1)}"
            )

        pos = 0
        if self.loss_mode == 'prefix':
            w_obs = ww[:, pos:pos + layout['obs_cols']].view(B, layout['n_obs'], O)
            pos += layout['obs_cols']
        else:
            w_obs = ww[:, pos:pos + O].view(B, O)
            pos += O
        if layout['cont_cols'] > 0:
            w_cont = ww[:, pos:pos + layout['cont_cols']].view(B, len(cache['continuity_pairs']), O)
            pos += layout['cont_cols']
        else:
            w_cont = None
        if layout['prior_cols'] > 0:
            w_prior = ww[:, pos:pos + layout['prior_cols']].view(B, len(cache['active_shot_indices']), O)
        else:
            w_prior = None

        g_model = torch.zeros(1, self._P_model_ostp, dtype=dt, device=dev)
        g_shot = torch.zeros(B, self._num_free_shots, O, dtype=dt, device=dev)

        cont_end_cot = [torch.zeros(B, O, dtype=dt, device=dev) for _ in cache['window_infos']]
        if w_cont is not None and self.continuity_weight > 0.0:
            cscale = math.sqrt(self.continuity_weight)
            for j, item in enumerate(cache['continuity_pairs']):
                wc = cscale * w_cont[:, j, :]
                cont_end_cot[item['cur_window']] = cont_end_cot[item['cur_window']] + wc
                g_shot[:, item['next_shot_idx'], :] = g_shot[:, item['next_shot_idx'], :] + wc

        if w_prior is not None and self.shot_prior_weight > 0.0:
            pscale = math.sqrt(self.shot_prior_weight)
            for j, shot_idx in enumerate(cache['active_shot_indices']):
                g_shot[:, shot_idx, :] = g_shot[:, shot_idx, :] + pscale * w_prior[:, j, :]

        for w_idx in range(len(cache['window_infos']) - 1, -1, -1):
            win = cache['window_infos'][w_idx]
            stage_loc = list(win['stage_idx_local'])
            if not stage_loc:
                continue

            if self.loss_mode == 'prefix':
                cot = cont_end_cot[w_idx] + w_obs[:, win['end'] - 1, :]
            else:
                cot = cont_end_cot[w_idx]
                if w_idx == len(cache['window_infos']) - 1:
                    cot = cot + w_obs

            for local_pos in range(len(stage_loc) - 1, -1, -1):
                loc_idx = stage_loc[local_pos]
                ck = cache['stage_caches'][loc_idx]
                st = self._dyn_stages[ck['_global_stage_idx']]
                if ck.get('_shares_stage0_params', False):
                    gk = self._stage_model_vjp(st, ck, cot)
                    if gk is not None:
                        g_model = g_model + gk
                Jx = st.grad(ck)
                cot_in = torch.einsum('boi,bo->bi', Jx, cot)
                if local_pos > 0:
                    if self.loss_mode == 'prefix':
                        prev_global = win['stage_idx_global'][local_pos - 1]
                        cot = cot_in + w_obs[:, prev_global, :]
                    else:
                        cot = cot_in
                else:
                    if win['shot_idx'] is not None:
                        g_shot[:, win['shot_idx'], :] = g_shot[:, win['shot_idx'], :] - cot_in

        g = torch.cat((g_model.reshape(1, -1), g_shot.reshape(1, -1)), dim=1)
        return g

    def hvp(self, cache, v, out_dim=None):
        Jv = self.jvp(cache, v, out_dim=out_dim)
        return self.vjp(cache, Jv, out_dim=out_dim).squeeze(0)

    def diag(self, cache, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("DynamicsMultipleShootingAdaptor.diag does not support out_dim")
        P = self.num_parameters()
        if P == 0:
            return cache["x"].new_zeros(1, 0)
        rows = _column_probe_jacobian(self, cache, P, out_dim=None)
        return _gram_diag_from_rows(rows).unsqueeze(0)

    def dense(self, cache, out_dim=None):
        if out_dim is not None:
            raise NotImplementedError("DynamicsMultipleShootingAdaptor.dense does not support out_dim")
        P = self.num_parameters()
        if P == 0:
            return cache["x"].new_zeros(0, 0)
        rows = _column_probe_jacobian(self, cache, P, out_dim=None)
        return _gram_from_rows(rows)
