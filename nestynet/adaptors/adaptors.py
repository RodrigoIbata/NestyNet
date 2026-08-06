# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
from typing import Mapping, Tuple

import torch

import nestynet
from nestynet.adaptors._protocols import LAProvider
from nestynet.adaptors.adaptor_utils import _infer_device
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.optimizer.registry import provider_offset

from ._types import ParamBlock

# NOTE: Providers = packaging for the Levenberg-Marquardt optimizer (data, buckets, offsets, sampling)

class SegmentedAdaptor(torch.nn.Module, LAProvider):
    """
    --------------------------------------------------------------
    Parameter-ordering conventions for *all* SegmentedAdaptor APIs
    --------------------------------------------------------------

    Vector arguments / results
    ==========================
    * Every routine exposed directly here jvp, vjp, diag, dense
    expects its *input* vectors *and returns its *output* in OSTP order.

    Sign convention (residual vs forward map)
    -----------------------------------------
    Let the forward model be f(x,θ) and the least-squares residual be r(x,θ)=y-f(x,θ).
    This adaptor exposes **residual-oriented** linear operators to the optimiser:

        jvp(cache, v)   ->  -(J_f · v)
        vjp(cache, w)   ->  -(J_fᵀ · w)
        jacobian(cache) ->  -J_f            (explicit, when requested)
        dense(cache)    ->   J_fᵀ J_f       (sign-invariant)
        diag(cache)     ->   diag(J_fᵀ J_f) (sign-invariant)

    Higher-order *input* derivatives follow the same rule:
        ∇ₓ r = -∇ₓ f,    Hₓ r = -Hₓ f,    tr(Hₓ r) = - tr(Hₓ f).

    The wrapped segmented *model* (e.g. ``G_Model``) provides analytic helpers
    in **f-semantics** (its ``analytic_*`` methods). SegmentedAdaptor applies
    the required sign so callers always see residual semantics for JVP/VJP/Jacobian.
    Downstream adaptors built **on top of** SegmentedAdaptor must not introduce
    extra sign flips.

    Input-derivative helpers
    ------------------------
    ``grad(x)`` and ``grad_grad(x)`` return ∇ₓf and Hₓf of the *forward* map,
    since these are the natural quantities for PDE constraints; use the sign
    relations above if you need residual semantics (e.g. ∇ₓr = -∇ₓf).
    """
    def __init__(self, model: nestynet.nets.Segmented_Base_Model, *, segments=None,
                 block_size_target: int | None = None,
                 shuffle_parameters: bool = False,
                 shuffle_frequency: int = 1):
        torch.nn.Module.__init__(self)
        self.model     = model
        # look for .model_attr_name, fall back to model itself
        self.base_model = getattr(model, getattr(model, "model_attr_name", ""), model)
        self.segments  = segments
        # pre-compute a safe device once
        self._device  = _infer_device(model, getattr(model, "device", None))
        self._block_size_target = block_size_target
        self.shuffle_parameters = shuffle_parameters
        self.shuffle_frequency  = shuffle_frequency

        self._last_shuffled_all_segments: torch.Tensor | None = None
        self._last_epoch_prepared: int | None = None

        self.time_conditioned = getattr(self.base_model, 'time_conditioned', False)

    _seg_arg: torch.Tensor|None = None
    _current_indices: Tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor] | None = None

    @property
    def device(self): return self._device

    # ---- torch API proxies -------------------------------------------
    def named_parameters(self, *args, **kwargs):
        for name, p in self.model.named_parameters(*args, **kwargs):
            yield "model." + name, p        # ‘model' is the registered sub-module

    def named_buffers(self, *args, **kwargs):
        for name, b in self.model.named_buffers(*args, **kwargs):
            yield "model." + name, b
    # -------------------------------------------------------------------

    def num_parameters(self) -> int:
        base = self.base_model            # G_Model / P_Model ...
        seg_size     = base.seg_size      # a+b+c+K *for one segment*
        num_segments = base.num_segments
        return int(seg_size * num_segments)

    def num_parameters_active(self) -> int:
        base = self.base_model            # G_Model / P_Model ...
        seg_size     = base.seg_size      # a+b+c+K *for one segment*
        return int(seg_size * self._active_segments().numel())

    def _active_segments(self) -> torch.Tensor:
        """
        Return the *global* segment indices that this adaptor currently exposes.
        """
        if self.segments is None:
            n = self.base_model.num_segments
            return torch.arange(n, device=self._device, dtype=torch.long)
        return self.segments          # already a LongTensor on the right device

    def pre_block(self, block: ParamBlock | Mapping[str,object], *, theta: torch.Tensor|None=None)->None:
        # Accept ParamBlock *or* legacy dict blocks
        if isinstance(block, dict) and "segments" in block:
            seg = block["segments"]
        elif isinstance(block, ParamBlock) and block.segments is not None:
            seg = block.segments
        else:
            seg = self._active_segments()
        seg = seg if torch.is_tensor(seg) else torch.as_tensor(seg, device=self._device, dtype=torch.long)
        self._seg_arg = seg

        # Ensure never-introduced segments are zeroed in the forward pass (opt-in).
        if getattr(self.base_model, "_segment_introduction_enabled", False):
            self.base_model.set_active_segments(seg)
        # compute per-block fit indices and configure base model
        a_idx, b_idx, c_idx, K_idx, *_ = self.base_model.block_indices_for_segments(
            int(seg.min().item()), int(seg.max().item()) + 1, segments=seg)
        self._current_indices = (a_idx, b_idx, c_idx, K_idx)
        if hasattr(self.base_model, "set_fitting_parameters"):
            self.base_model.set_fitting_parameters(a_idx, b_idx, c_idx, K_idx)

    def build_cache(self, data, **kw):
        # decide which segments to use
        seg_arg = kw.get("segments", None)
        if seg_arg is None: seg_arg = self._seg_arg
        if seg_arg is None: seg_arg = self.segments
        if seg_arg is None:
            # For a segmented provider, 'segments is None' means "all active segments"
            # so default to “all segments” of the wrapped model.
            # This should only be invoked when checking for overlapping parameters,
            # so it should not alter the actual segmented model calculation.
            seg_arg = torch.arange(
                getattr(self.model, self.model.model_attr_name).num_segments,
                device=self._device, dtype=torch.long)

        model_leaf = getattr(self.model, self.model.model_attr_name)

        if self.time_conditioned:
            # support (x,t,y) or (x,t,y,y_sigma)
            if isinstance(data, (tuple, list)):
                if len(data) == 3:
                    x, t, y = data; y_sigma = None
                elif len(data) == 4:
                    x, t, y, y_sigma = data[0], data[1], data[2], data[3]
                else:
                    raise ValueError("data must be (x,t,y) or (x,t,y,y_sigma)")
            else:
                raise TypeError("data must be a tuple/list")

            # model expects (x, t, y, y_sigma)
            cache = self._leaf_build_cache(model_leaf, (x, t, y, y_sigma), seg_arg, kw)
            cache["x"], cache["t"], cache["y"], cache["y_sigma"] = x, t, y, y_sigma
        else:
            # support (x,y) or (x,y,y_sigma)
            if isinstance(data, (tuple, list)):
                if len(data) == 2:
                    x, y = data; y_sigma = None
                elif len(data) == 3:
                    x, y, y_sigma = data[0], data[1], data[2]
                else:
                    raise ValueError("data must be (x,y) or (x,y,y_sigma)")
            else:
                raise TypeError("data must be a tuple/list")

            cache = self._leaf_build_cache(model_leaf, (x, y, y_sigma), seg_arg, kw)
            cache["x"], cache["y"], cache["y_sigma"] = x, y, y_sigma

        return cache

    @staticmethod
    def _leaf_build_cache(model_leaf, data, seg_arg, kw):
        """Forward ``need_derivatives`` to leaf models that support it.

        Loss-only callers pass ``need_derivatives=False`` so the leaf can skip
        derivative-only tensors (e.g. the sigmoid gates).  Leaves with the
        legacy two-argument signature get the full cache.
        """
        if bool(kw.get("need_derivatives", True)):
            return model_leaf.build_cache(data, seg_arg)
        try:
            return model_leaf.build_cache(data, seg_arg, need_derivatives=False)
        except TypeError:
            return model_leaf.build_cache(data, seg_arg)

    # special helper for dense JᵀJ construction in e.g. SequentialSegmentedAdaptor
    def _get_jacobian(self, cache_leaf, out_dim=None):
        key = f"jacobian_{out_dim}"
        if key in cache_leaf:
            return cache_leaf[key]

        # small analytic block
        J_small = self.jacobian(
            cache_leaf, out_dim=out_dim
        )                                              # (B,O,Psm)  or (B,1,Psm)

        if out_dim is not None:                       # single-output slice
            cache_leaf[key] = J_small
            return J_small

        # pad to global OSTP
        B, O, Psm = J_small.shape                     # Psm = S·Pseg
        P_full    = O * Psm
        J_big     = J_small.new_zeros(B, O, P_full)
        for o in range(O):
            start = o * Psm
            J_big[:, o, start:start + Psm] = J_small[:, o]

        cache_leaf[key] = J_big                      # (B,O,O·S·Pseg)
        return J_big

    # ------------------------------------------------------------------
    # forward, residuals, and gradients
    # ------------------------------------------------------------------
    def forward(self, x, t=None, *args, **kwargs):
        if self.time_conditioned:
            if t is None:
                raise TypeError("SegmentedAdaptor.forward expects (x, t) when time_conditioned=True")
            return self.model(x, t, *args, **kwargs)
        return self.model(x, *args, **kwargs)

    def residuals(self, cache, data, track_grad=False):
        """Least-squares residuals.

        Segmented providers almost always cache the forward prediction as
        ``cache['f']``. Reuse it when available to avoid an extra forward
        evaluation per batch (important for block/cluster sweeps).
        """
        if self.time_conditioned:
            x, t, y = cache['x'], cache['t'], cache['y']
            f = cache.get('f', None) if isinstance(cache, dict) else None
            if f is None:
                with torch.set_grad_enabled(track_grad):
                    f = self.model(x, t)
            r = y - f
            return r if track_grad else r.detach()
        else:
            x, y = cache['x'], cache['y']
            f = cache.get('f', None) if isinstance(cache, dict) else None
            if f is None:
                with torch.set_grad_enabled(track_grad):
                    try:  # models that need y (VarPro inside)
                        f = self.model(x, y=y)
                    except TypeError:  # pure-basis models
                        f = self.model(x)
            r = y - f
            return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        if self.time_conditioned:
            x, t, y, *_ = data
            with torch.set_grad_enabled(track_grad):
                r = y - model_fn(x, t)         # LS default
            return r if track_grad else r.detach()
        else:
            x, y, *_ = data
            with torch.set_grad_enabled(track_grad):
                r = y - model_fn(x)            # LS default
            return r if track_grad else r.detach()

    def _ensure_exact_global_map(self):
        bm = self.base_model
        gm = getattr(bm, "all_global_map", None)
        if torch.is_tensor(gm) and int(gm.numel()) == int(self.num_parameters()):
            return
        seg_all = self._active_segments()
        if hasattr(bm, "build_global_map_for_all_segments"):
            bm.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))

    def _provider_ostp_to_tsop(self, v_provider: torch.Tensor) -> torch.Tensor:
        self._ensure_exact_global_map()
        P = int(self.num_parameters())
        if v_provider.ndim not in (1, 2):
            raise RuntimeError(
                f"SegmentedAdaptor expected exact-curvature direction with ndim 1 or 2, got {tuple(v_provider.shape)}"
            )
        if int(v_provider.shape[0]) != P:
            raise RuntimeError(
                f"SegmentedAdaptor expected exact-curvature direction leading dim {P}, got {tuple(v_provider.shape)}"
            )
        if P == 0:
            return v_provider.clone()
        return ostp_to_tsop(v_provider, self.base_model)

    def _tsop_to_provider_ostp(self, v_tsop: torch.Tensor) -> torch.Tensor:
        self._ensure_exact_global_map()
        P = int(self.num_parameters())
        if v_tsop.ndim not in (1, 2):
            raise RuntimeError(
                f"SegmentedAdaptor expected TSOP vector/matrix with ndim 1 or 2, got {tuple(v_tsop.shape)}"
            )
        if int(v_tsop.shape[0]) != P:
            raise RuntimeError(
                f"SegmentedAdaptor expected TSOP leading dim {P}, got {tuple(v_tsop.shape)}"
            )
        if P == 0:
            return v_tsop.clone()
        return tsop_to_ostp(v_tsop, self.base_model)

    def _exact_residuals_with_graph(self, cache):
        if isinstance(cache, dict):
            f = cache.get("f", None)
            y = cache.get("y", None)
            if torch.is_tensor(f) and torch.is_tensor(y) and bool(getattr(f, "requires_grad", False)):
                return y - f

        if self.time_conditioned:
            x, t, y = cache["x"], cache["t"], cache["y"]
            with torch.enable_grad():
                try:
                    f = self.model(x, t, y=y)
                except TypeError:
                    f = self.model(x, t)
            return y - f

        x, y = cache["x"], cache["y"]
        with torch.enable_grad():
            try:
                f = self.model(x, y=y)
            except TypeError:
                f = self.model(x)
        return y - f

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        """Exact provider-space action of Σ_i c_i ∇²r_i on OSTP directions."""
        params = list(self.base_model.parameters())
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
                f"SegmentedAdaptor expected 1D or 2D exact-curvature direction, got shape {tuple(v_provider.shape)}"
            )

        v_tsop = self._provider_ostp_to_tsop(v_cols)
        r = self._exact_residuals_with_graph(cache)
        if out_dim is not None:
            r = r[..., int(out_dim):int(out_dim) + 1]
        if not torch.is_tensor(r):
            return None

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

    # --- Row-weights helpers (WLS) ------------------------------------------
    def _row_weights_from_cache(self, cache):
        """
        Return per-row weights W = 1/sigma^2 as a (B,O) tensor when available.
        Preference:
          (i) cache['sample_weights'] (already 1/sigma^2),
         (ii) derive from cache['y_sigma'] (any extra dims -> RMS to [B,O]).
        """
        if not isinstance(cache, dict):
            return None
        w = cache.get("sample_weights", None)
        if torch.is_tensor(w):
            return w
        sig = cache.get("y_sigma", None)
        if torch.is_tensor(sig):
            s = sig
            if s.ndim >= 3:
                # RMS over any trailing feature dims → [B,O]
                s = torch.sqrt((s * s).mean(dim=tuple(range(2, s.ndim))))
            eps = torch.finfo(s.dtype).eps
            return (1.0 / (s.clamp_min(eps) ** 2)).contiguous()
        return None

    def apply_residual_weights(self, Y, cache):
        """
        Multiply residual-space array Y (typically shape [B,O] or [B]) by row weights 1/sigma^2
        when available. No normalization here; the caller handles /R if needed.
        """
        w = self._row_weights_from_cache(cache)
        if torch.is_tensor(w):
            # Broadcast if Y is [B] and w is [B,O] (single-output callers pass out_dim)
            try:
                return (w * Y)
            except RuntimeError:
                # If Y is [B] for a single output but w is [B,O], collapse O
                if Y.ndim == 1 and w.ndim == 2 and w.size(1) == 1:
                    return (w[:, 0] * Y)
        return Y

    def grad(self, cache_or_x, out_dim=None, allow_unused=False):
        # allow_unused accepted for API compatibility but not used
        if isinstance(cache_or_x, dict):
            # Memoize the full input-gradient in the cache: a cache encodes one
            # linearization point (the same invariant jvp/vjp already rely on),
            # so J is constant for the cache's lifetime.  Composite chain rules
            # (e.g. DualSegmentedAdaptor) call this once or twice per normal
            # product, hundreds of times per PCG solve, on the same cache.
            # Callers receive the shared tensor and must not mutate it.
            J = cache_or_x.get('_grad_full_memo', None)
            if J is not None:
                return J[:, out_dim] if out_dim is not None else J
            x = cache_or_x['x']; t = cache_or_x.get('t', None)
        else:
            x = cache_or_x
            if torch.is_tensor(out_dim) and self.time_conditioned:
                t = out_dim
                out_dim = None
            else:
                t = None
        if t is not None and self.time_conditioned:
            J = self.base_model.grad(x, t)
        else:
            J = self.base_model.grad(x)
        if isinstance(cache_or_x, dict):
            cache_or_x['_grad_full_memo'] = J
        return J[:, out_dim] if out_dim is not None else J

    def grad_grad(self, cache_or_x, out_dim=None, allow_unused=False):
        # allow_unused accepted for API compatibility but not used
        if isinstance(cache_or_x, dict):
            x = cache_or_x['x']; t = cache_or_x.get('t', None)
        else:
            x = cache_or_x
            if torch.is_tensor(out_dim) and self.time_conditioned:
                t = out_dim
                out_dim = None
            else:
                t = None
        if t is not None and self.time_conditioned:
            JJ = self.base_model.grad_grad(x, t)
        else:
            JJ = self.base_model.grad_grad(x)
        return JJ[:, out_dim] if out_dim is not None else JJ

    @staticmethod
    def _coerce_input_dims(cache_or_x, input_dims):
        x = cache_or_x['x'] if isinstance(cache_or_x, dict) else cache_or_x
        if not torch.is_tensor(x) or x.ndim < 2:
            raise TypeError("input-Hessian diagonal methods expect a cache with cache['x'] or an input tensor")
        Nx = int(x.shape[-1])
        if input_dims is None:
            return torch.arange(Nx, device=x.device, dtype=torch.long)
        if isinstance(input_dims, slice):
            return torch.arange(Nx, device=x.device, dtype=torch.long)[input_dims]
        dims = torch.as_tensor(input_dims, device=x.device, dtype=torch.long)
        if dims.ndim == 0:
            dims = dims.reshape(1)
        elif dims.ndim != 1:
            raise ValueError(f"input_dims must be an int, slice, or 1-D sequence; got shape {tuple(dims.shape)}")
        dims = torch.where(dims < 0, dims + Nx, dims)
        if bool(((dims < 0) | (dims >= Nx)).any()):
            raise IndexError(f"input_dims={dims.tolist()} outside [0,{Nx})")
        return dims.contiguous()

    def grad_grad_diag(self, cache_or_x, out_dim=None, input_dims=None, allow_unused=False):
        """Selected diagonal entries of the input Hessian.

        ``input_dims=(1,2,3)`` on an input ordered as ``(t,x,y,z)`` returns
        ``(f_xx, f_yy, f_zz)`` with shape ``[B,O,3]`` or ``[B,3]`` when
        ``out_dim`` is selected.  Kernels with a native diagonal route never
        instantiate the full ``Nx x Nx`` Hessian.
        """
        dims = self._coerce_input_dims(cache_or_x, input_dims)
        if isinstance(cache_or_x, dict):
            return self.grad_grad_diag_from_cache(cache_or_x, out_dim=out_dim, input_dims=dims)

        fn = getattr(self.base_model, 'grad_grad_diag', None)
        if callable(fn) and not self.time_conditioned:
            Hdiag = fn(cache_or_x, input_dims=dims)
            return Hdiag[:, out_dim] if out_dim is not None else Hdiag

        H = self.grad_grad(cache_or_x, out_dim=out_dim, allow_unused=allow_unused)
        return H.diagonal(dim1=-2, dim2=-1).index_select(-1, dims)

    def grad_grad_diag_from_cache(self, cache, out_dim=None, input_dims=None):
        dims = self._coerce_input_dims(cache, input_dims)
        fn = getattr(self.base_model, 'grad_grad_diag_from_cache', None)
        if callable(fn):
            return fn(cache, out_dim=out_dim, input_dims=dims)

        contracted = getattr(self.base_model, 'weighted_trace_hessians_from_cache', None)
        if callable(contracted):
            x = cache['x']
            B, Nx = int(x.shape[0]), int(x.shape[1])
            cols = []
            for i in dims.tolist():
                Q = x.new_zeros(B, Nx, Nx)
                Q[:, i, i] = 1.0
                col = contracted(cache, Q, out_dim=out_dim)
                if out_dim is None and col.ndim == 1:
                    col = col.unsqueeze(1)
                cols.append(col)
            return torch.stack(cols, dim=-1)

        H = self.grad_grad(cache, out_dim=out_dim)
        return H.diagonal(dim1=-2, dim2=-1).index_select(-1, dims)

    # ------------------------------------------------------------------
    # linear algebra routes straight to the analytic code, switching sign
    # because of our convention that J_r = -J_f
    # ------------------------------------------------------------------
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return getattr(self.model, self.model.model_attr_name).analytic_jvp_from_cache(cache, v, out_dim)

    def analytic_vjp_from_cache(self, cache, v, out_dim=None, **kwargs):
        return getattr(self.model, self.model.model_attr_name).analytic_vjp_from_cache(
            cache, v, out_dim=out_dim, **kwargs
        )

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        return getattr(self.model, self.model.model_attr_name).analytic_Hessian_from_cache(cache, out_dim)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        provider = getattr(self.model, self.model.model_attr_name)
        if hasattr(provider, "analytic_Hessian_diag_from_cache"):
            return provider.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)
        H = provider.analytic_Hessian_from_cache(cache, out_dim=out_dim)
        return H.diagonal(dim1=-2, dim2=-1)

    def tgrad(self, cache_or_x, t=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad is only available for time-conditioned segmented models")
        if isinstance(cache_or_x, dict):
            x = cache_or_x['x']
            t = cache_or_x.get('t', t)
        else:
            x = cache_or_x
        if t is None:
            raise TypeError("tgrad expects either a cache dict or raw (x, t) for time-conditioned segmented models")
        return self.base_model.tgrad(x, t)

    def tgrad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_jvp_from_cache is only available for time-conditioned segmented models")
        return self.base_model.tgrad_analytic_jvp_from_cache(cache, v, out_dim)

    def tgrad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_vjp_from_cache is only available for time-conditioned segmented models")
        return self.base_model.tgrad_analytic_vjp_from_cache(cache, w, out_dim)

    # J_r·v = -J_f·v
    def jvp(self, cache, v, out_dim=None):
        jfv = self.analytic_jvp_from_cache(cache, v, out_dim)
        return -jfv

    # J_rᵀ·w = -J_fᵀ·w
    def vjp(self, cache, v, out_dim=None, **kwargs):
        # print(f"SegmentedAdaptor.vjp: out_dim={out_dim}, v.shape={v.shape}") # TODO - remove
        g = self.analytic_vjp_from_cache(cache, v, out_dim=out_dim, **kwargs)
        return -g if g.dim() == 2 else -g.unsqueeze(0)

    # ------------------------------------------------------------------
    # Batched (multi-direction) products: J_r·V = -J_f·V etc.  These raise
    # AttributeError/NotImplementedError when the leaf model has no batched
    # kernels, and callers (MatFreeJTJ.matmat) fall back to column loops.
    # ------------------------------------------------------------------
    def analytic_jvp_multi_from_cache(self, cache, V, out_dim=None):
        return getattr(self.model, self.model.model_attr_name).analytic_jvp_multi_from_cache(cache, V, out_dim)

    def analytic_vjp_multi_from_cache(self, cache, V, out_dim=None):
        return getattr(self.model, self.model.model_attr_name).analytic_vjp_multi_from_cache(cache, V, out_dim)

    def jvp_multi(self, cache, V, out_dim=None):
        return -self.analytic_jvp_multi_from_cache(cache, V, out_dim)

    def vjp_multi(self, cache, V, out_dim=None):
        return -self.analytic_vjp_multi_from_cache(cache, V, out_dim)

    # All-outputs batched products: one einsum pass over every output block
    # instead of a per-output loop.  Raise AttributeError/NotImplementedError
    # when the leaf model has no such kernel; composite callers (e.g.
    # DualSegmentedAdaptor's hidden-interface chain rule) fall back to their
    # per-output loop.
    def jvp_multi_all(self, cache, V):
        return -getattr(self.model, self.model.model_attr_name).analytic_jvp_multi_all_from_cache(cache, V)

    def vjp_multi_all(self, cache, U):
        return -getattr(self.model, self.model.model_attr_name).analytic_vjp_multi_all_from_cache(cache, U)

    def normal_matvec(self, cache, v, out_dim=None, row_weight=None, row_weight_scalar=None):
        fn = getattr(getattr(self.model, self.model.model_attr_name), "normal_matvec_from_cache", None)
        if not callable(fn):
            raise AttributeError("wrapped model has no normal_matvec_from_cache")
        return fn(cache, v, out_dim=out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)

    def normal_matmat(self, cache, V, out_dim=None, row_weight=None, row_weight_scalar=None):
        fn = getattr(getattr(self.model, self.model.model_attr_name), "normal_matmat_from_cache", None)
        if not callable(fn):
            raise AttributeError("wrapped model has no normal_matmat_from_cache")
        return fn(cache, V, out_dim=out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)

    def spla_normal_matmat(self, cache, V, *, out_dim=None, row_weight=None, row_weight_scalar=None):
        return self.normal_matmat(
            cache,
            V,
            out_dim=out_dim,
            row_weight=row_weight,
            row_weight_scalar=row_weight_scalar,
        )

    def _spla_selected_row_weight_for_output(self, cache, row_weight, out_dim: int):
        if row_weight is None:
            return None
        x = cache.get("x", None) if isinstance(cache, dict) else None
        B = int(x.shape[0]) if torch.is_tensor(x) and x.ndim >= 1 else 0
        O = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)) or 1) if isinstance(cache, dict) else 1
        w = torch.as_tensor(row_weight, device=self._device)
        if B <= 0:
            return w
        if w.ndim == 0:
            return w
        if w.ndim == 1:
            if int(w.numel()) == B:
                return w
            if int(w.numel()) == B * O:
                return w.reshape(B, O)[:, int(out_dim)]
            return w
        wr = w.reshape(B, -1)
        if int(wr.shape[1]) == 1:
            return wr[:, 0]
        if int(wr.shape[1]) == O:
            return wr[:, int(out_dim)]
        return row_weight

    def _spla_full_output_indices_to_cache_indices(self, cache, local_idx: torch.Tensor, *, out_dim: int):
        Pseg = int(cache.get("Pseg", 0) or 0)
        if Pseg <= 0:
            raise RuntimeError("cache does not expose a positive Pseg")
        S_active = int(cache.get("S", 0) or 0)
        S_full = int(getattr(self.base_model, "num_segments", S_active) or S_active)
        if S_active <= 0 or S_full <= 0:
            raise RuntimeError("cache does not expose segment layout")
        P_o_full = int(S_full) * int(Pseg)
        idx = local_idx.to(device=self._device, dtype=torch.long).reshape(-1)
        if bool(((idx < 0) | (idx >= P_o_full)).any().item()):
            raise IndexError("selected_normal indices out of provider output bounds")
        if S_active == S_full:
            return idx
        segments = cache.get("segments", None)
        if torch.is_tensor(segments):
            seg_ids = segments.to(device=self._device, dtype=torch.long).reshape(-1)
        else:
            seg_ids = torch.arange(S_active, device=self._device, dtype=torch.long)
        full_seg = torch.div(idx, Pseg, rounding_mode="floor")
        rem = idx - full_seg * Pseg
        local_pos = torch.full_like(full_seg, -1)
        for pos, sid in enumerate(seg_ids.tolist()):
            local_pos[full_seg == int(sid)] = int(pos)
        if bool((local_pos < 0).any().item()):
            raise IndexError("selected_normal requested a segment absent from the cache")
        return local_pos * Pseg + rem

    @torch.no_grad()
    def selected_normal(
        self,
        cache,
        selected,
        *,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        fn = getattr(self.base_model, "selected_normal_from_cache", None)
        if not callable(fn):
            return None
        if not isinstance(cache, dict):
            return None
        idx = torch.as_tensor(selected, device=self._device, dtype=torch.long).reshape(-1)
        h = int(idx.numel())
        if h <= 0:
            return torch.zeros(0, 0, device=self._device, dtype=getattr(self.base_model, "dtype", torch.float64))
        O = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)) or 1)
        P_provider = int(self.num_parameters())
        if out_dim is not None:
            return fn(
                cache,
                idx,
                out_dim=int(out_dim),
                row_weight=row_weight,
                row_weight_scalar=row_weight_scalar,
                normalize=normalize,
            )
        if O <= 1:
            local = self._spla_full_output_indices_to_cache_indices(cache, idx, out_dim=0)
            return fn(
                cache,
                local,
                out_dim=0,
                row_weight=row_weight,
                row_weight_scalar=row_weight_scalar,
                normalize=normalize,
            )
        if P_provider % O != 0:
            raise RuntimeError("provider parameter layout is not output-major")
        P_o_full = P_provider // O
        H = None
        for o in range(O):
            lo = int(o) * int(P_o_full)
            hi = lo + int(P_o_full)
            mask = (idx >= lo) & (idx < hi)
            if not bool(mask.any().item()):
                continue
            pos = torch.nonzero(mask, as_tuple=False).flatten()
            local_full = idx.index_select(0, pos) - lo
            local_cache = self._spla_full_output_indices_to_cache_indices(cache, local_full, out_dim=int(o))
            rw = self._spla_selected_row_weight_for_output(cache, row_weight, int(o))
            block = fn(
                cache,
                local_cache,
                out_dim=int(o),
                row_weight=rw,
                row_weight_scalar=row_weight_scalar,
                normalize=normalize,
            )
            if block is None:
                return None
            block = torch.as_tensor(block, device=idx.device)
            if H is None:
                H = block.new_zeros(h, h)
            H.index_put_((pos[:, None], pos[None, :]), block, accumulate=True)
        if H is None:
            return torch.zeros(h, h, device=idx.device, dtype=getattr(self.base_model, "dtype", torch.float64))
        return H.contiguous()

    def spla_selected_normal(
        self,
        cache,
        selected,
        *,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        return self.selected_normal(
            cache,
            selected,
            out_dim=out_dim,
            row_weight=row_weight,
            row_weight_scalar=row_weight_scalar,
            normalize=normalize,
        )

    # ------------------------------------------------------------------
    #  JᵀJ and diagonal (in OSTP order)
    # ------------------------------------------------------------------
    def dense(self, cache, out_dim=None):
        return self.analytic_Hessian_from_cache(cache, out_dim)

    def diag(self, cache, out_dim=None):
        return self.analytic_Hessian_diag_from_cache(cache, out_dim)

    def normal_equations(self, cache, rhs, out_dim=None):
        fn = getattr(self.base_model, "analytic_normal_equations_from_cache", None)
        if fn is None:
            raise AttributeError("base model does not expose analytic_normal_equations_from_cache")
        JTrhs, H, D = fn(cache, rhs, out_dim=out_dim)
        return -JTrhs, H, D

    # return -J_f  ->  J = ∂r/∂p     (because of residual convention)
    def jacobian(self, cache, out_dim=None):
        Jf = self.base_model.analytic_jacobian_from_cache(cache, out_dim=out_dim)
        return -Jf

    def grad_jvp(self, cache, v, out_dim=None):
        grad_jfv = getattr(self.model, self.model.model_attr_name).grad_analytic_jvp_from_cache(cache, v, out_dim)
        return -grad_jfv

    def grad_vjp(self, cache, v, out_dim=None, **kwargs):
        kwargs.pop("out_dim", None)
        g = getattr(self.model, self.model.model_attr_name).grad_analytic_vjp_from_cache(
                cache, v, out_dim=out_dim, **kwargs)
        return -g if g.dim() == 2 else -g.unsqueeze(0)

    def _build_linear_mask_for_block(self, segments: torch.Tensor) -> torch.Tensor:
        """
        Return a boolean mask in the *block-local OSTP order* with True exactly
        on the entries that correspond to linear amplitudes 'a'.

        Shape: (Ns * Nout * Psm,)
        """
        base   = self.base_model
        Ns     = int(segments.numel())
        Nout   = int(base.Nout_size)
        Psm    = int(base.Psm)
        Na     = int(base.Na)          # 0 if this architecture has no 'a' layer

        # all-False if there is no 'a' piece (e.g. WN-s variants)
        mask = torch.zeros(Ns * Nout * Psm, dtype=torch.bool, device=self._device)
        if Na == 0:
            return mask

        # In OSTP, the first Na entries of each (O,S) tile are the 'a' coefficients
        for o in range(Nout):
            for s_local in range(Ns):
                base_off = (o * Ns + s_local) * Psm
                mask[base_off : base_off + Na] = True
        return mask

    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        """
        Yield parameter blocks *only* for the segments in `self._active_segments()`.
        CONTRACT (LOCAL → UNIVERSAL lift happens in the optimiser):
          • global_map    : LOCAL per-model indexing (OSTP) for this provider
          • analytic_map  : LOCAL OSTP->TSOP gather (into PyTorch param order)
          • dimension_map : LOCAL per-param output id (-1 means cross-output)
          • param_idx     : LOCAL indices used for masks/caches (== global_map)
        No provider-offset arithmetic here.
        """
        seg_all = self._active_segments().clone()        # global IDs, e.g. [0,1,2,3,4]
        if shuffle:
            seg_all = seg_all[torch.randperm(seg_all.numel(), device=self._device)]

        block_size = block_size or self._block_size_target or seg_all.numel() or 1

        base = self.base_model

        for blk_start in range(0, seg_all.numel(), block_size):
            segs = seg_all[blk_start : blk_start + block_size]   # still global IDs

            # build slices for exactly these segments
            a_idx, b_idx, c_idx, K_idx, ana_map, dim_map = base.block_indices_for_segments(
                segs.min().item(), segs.max().item() + 1, segments=segs
            )

            linear_mask = self._build_linear_mask_for_block(segs)

            # ensure tensor helper (for any slice inputs)
            def _to_tensor(val):
                if isinstance(val, slice):
                    if val.step not in (None, 1):
                        raise ValueError("param_idx slice step must be 1")
                    return torch.arange(val.start, val.stop,
                                        device=self._device, dtype=torch.long)
                return val if torch.is_tensor(val) else torch.as_tensor(val, device=self._device, dtype=torch.long)

            # ---- LOCAL invariants (fail fast) ---------------------------------
            P_loc = int(self.num_parameters())
            ana_map = _to_tensor(ana_map).long().contiguous()
            dim_map = _to_tensor(dim_map).long().contiguous()
            if ana_map.numel() == 0:
                raise RuntimeError("SegmentedAdaptor.blocks: empty maps from base.block_indices_for_segments")
            if ana_map.numel() != dim_map.numel():
                raise RuntimeError("SegmentedAdaptor.blocks: map lengths must match (analytic/dimension)")
            if int(ana_map.min()) < 0 or int(ana_map.max()) >= P_loc:
                raise RuntimeError("SegmentedAdaptor.blocks: analytic_map must be LOCAL in [0, P_provider)")
            g_map = ana_map      # one map; the block dict exposes it under both names

            # print(f"SA.blocks: {g_map=}")
            # print(f"SA.blocks: {ana_map=}")
            # print(f"SA.blocks: {dim_map=}")

            yield dict(
                segments          = segs,
                # LOCAL maps (optimizer will lift to UNIVERSAL)
                global_map        = g_map,
                analytic_map      = ana_map,
                dimension_map     = dim_map,
                # LOCAL indices used for masks/caches -> choose per-model indexing
                param_idx         = g_map,
                a_fit_indices     = a_idx,        #  <- names the optimiser expects
                b_fit_indices     = b_idx,
                c_fit_indices     = c_idx,
                K_fit_indices     = K_idx,
                linear_mask       = linear_mask,
                weight            = 1.0,
                owner             = id(self),   # disambiguates when offsets are deduped
            )

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        """
        * optionally shuffle segment order
        * (re)build global_map / dimension_map for the chosen order
        """
        if self._last_epoch_prepared == epoch:         # already done
            return

        base = self.base_model        # convenience alias

        # segment order (may be absent on non-segmented models)
        if hasattr(base, "block_shuffle_segments"):
            if (epoch % self.shuffle_frequency == 0) or (self._last_shuffled_all_segments is None):
                seg_all = base.block_shuffle_segments(device, self.shuffle_parameters)
                self._last_shuffled_all_segments = seg_all
            else:
                seg_all = self._last_shuffled_all_segments
        else:           # not a segmented model -> one pseudo-segment
            seg_all = torch.arange(1, device=device) * 0   # length-0 tensor

        # make the shuffled ordering visible to .blocks(); (self._active_segments() returns self.segments)
        self.segments = seg_all

        # global map (only if method exists)
        if hasattr(base, "build_global_map_for_all_segments"):
            block_size = (self._block_size_target or seg_all.numel() or 1)
            base.build_global_map_for_all_segments(seg_all, block_size)

        self._last_epoch_prepared = epoch

    def dense_jacobian(self, X, y=None, *, dtype=None, device=None, chunk=2048):
        """
        Return a dense Jacobian J with shape (R, P) for residuals r(X,y;θ).
        Correctness-oriented dense diagnostic path.  The analytic ``vjp``
        contract expects cotangents with residual shape, so this uses parameter
        basis JVPs first and falls back to scalar residual VJPs if needed.
        """
        import torch
        # Normalize inputs:
        if isinstance(X, (tuple, list, dict)):
            data_in = X
        else:
            if self.time_conditioned:
                raise TypeError("dense_jacobian: for time-conditioned models pass (x,t,y) "
                                "or a cache dict built earlier.")
            data_in = (X, y)

        cache = self.build_cache(data_in)
        r = self.residuals(cache, data_in)
        R = int(r.numel())

        mdl = getattr(self, 'model', None) or getattr(self, 'base_model', None) or self
        P = sum(p.numel() for p in mdl.parameters() if getattr(p, 'requires_grad', False))
        _dtype = dtype or r.dtype
        _device = device or r.device

        # Preferred path: assemble columns through the provider-local JVP API.
        if hasattr(self, 'jvp') and callable(self.jvp):
            cols = []
            for j0 in range(0, P, max(1, int(chunk))):
                j1 = min(P, j0 + max(1, int(chunk)))
                block_cols = []
                for j in range(j0, j1):
                    u = torch.zeros(P, dtype=_dtype, device=_device)
                    u[j] = 1
                    Ju = self.jvp(cache, u)
                    Ju = torch.as_tensor(Ju, dtype=_dtype, device=_device).reshape(-1)
                    if int(Ju.numel()) != R:
                        Ju = Ju.reshape(R)
                    block_cols.append(Ju)
                if block_cols:
                    cols.append(torch.stack(block_cols, dim=1))
            if cols:
                return torch.cat(cols, dim=1).contiguous()

        # Fallback: assemble rows with one residual-shaped cotangent at a time.
        if hasattr(self, 'vjp') and callable(self.vjp):
            rows = []
            flat_template = torch.zeros(R, dtype=_dtype, device=_device)
            r_shape = tuple(r.shape)
            for i in range(R):
                v_flat = flat_template.clone()
                v_flat[i] = 1
                v = v_flat.reshape(r_shape)
                JT_row = self.vjp(cache, v)
                JT_row = torch.as_tensor(JT_row, dtype=_dtype, device=_device).reshape(-1)
                if int(JT_row.numel()) != P:
                    raise RuntimeError("dense_jacobian vjp row has wrong parameter dimension")
                rows.append(JT_row)
            if rows:
                return torch.stack(rows, dim=0).contiguous()
        raise NotImplementedError("Cannot form dense Jacobian: need vjp or jvp.")

    # optional helpers to match LAProvider properties
    @property
    def n_params(self)->int: return self.num_parameters()
    @property
    def n_outputs(self)->int:
        return int(getattr(self.base_model, "Nout_size", 1))

    def hessian(self, X, y=None):
        """Portable alias to the model's analytic Hessian if available."""
        mdl = getattr(self, 'model', None) or getattr(self, 'base_model', None) or self
        for name in ('hessian', 'Hessian', 'hessian_parameters', 'grad_grad'):
            f = getattr(mdl, name, None)
            if callable(f):
                try:  return f(X, y)
                except TypeError: return f(X)
        return None

    def hessian_diag(self, X, y=None):
        H = self.hessian(X, y)
        if H is None: return None
        import torch
        return torch.diagonal(H) if H.ndim == 2 else H

    def grad_grad_analytic_vjp_from_cache(self, cache, W4, out_dim=None):
        return self.base_model.grad_grad_analytic_vjp_from_cache(cache, W4, out_dim)

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        """Forward-map parameter Jacobian in provider-local OSTP order."""
        return self.base_model.analytic_jacobian_from_cache(cache, out_dim)

    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """Input-gradient parameter Jacobian in provider-local OSTP order."""
        return self.base_model.grad_analytic_jacobian_from_cache(cache, out_dim)

    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        return self.base_model.grad_grad_analytic_jacobian_from_cache(cache, out_dim)

    def grad_grad_diag_analytic_jacobian_from_cache(self, cache, out_dim=None, input_dims=None):
        """Parameter Jacobian of selected input-Hessian diagonal entries.

        Returns ``[B,O,D,P]`` or ``[B,D,P]``.  Native kernels avoid the full
        ``[B,O,Nx,Nx,P]`` Hessian-Jacobian; other kernels retain an exact dense
        fallback.
        """
        dims = self._coerce_input_dims(cache, input_dims)
        fn = getattr(self.base_model, 'grad_grad_diag_analytic_jacobian_from_cache', None)
        if callable(fn):
            return fn(cache, out_dim=out_dim, input_dims=dims)
        J = self.base_model.grad_grad_analytic_jacobian_from_cache(cache, out_dim)
        diag = J.diagonal(dim1=-3, dim2=-2).movedim(-1, -2)
        return diag.index_select(-2, dims)

    def grad_grad_diag_analytic_jvp_from_cache(self, cache, v, out_dim=None, input_dims=None):
        dims = self._coerce_input_dims(cache, input_dims)
        fn = getattr(self.base_model, 'grad_grad_diag_analytic_jvp_from_cache', None)
        if callable(fn):
            return fn(cache, v, out_dim=out_dim, input_dims=dims)
        H = self.base_model.grad_grad_analytic_jvp_from_cache(cache, v, out_dim)
        return H.diagonal(dim1=-2, dim2=-1).index_select(-1, dims)

    def grad_grad_diag_analytic_vjp_from_cache(self, cache, w, out_dim=None, input_dims=None):
        dims = self._coerce_input_dims(cache, input_dims)
        fn = getattr(self.base_model, 'grad_grad_diag_analytic_vjp_from_cache', None)
        if callable(fn):
            return fn(cache, w, out_dim=out_dim, input_dims=dims)

        x = cache['x']
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O = 1 if out_dim is not None else int(cache.get('O', getattr(self.base_model, 'Nout_size', 1)))
        D = int(dims.numel())
        w = torch.as_tensor(w, device=x.device, dtype=x.dtype)
        if out_dim is not None:
            if w.ndim == 1 and D == 1 and w.numel() == B:
                w = w.view(B, 1, 1)
            elif w.ndim == 2 and tuple(w.shape) == (B, D):
                w = w.unsqueeze(1)
            elif w.ndim != 3 or tuple(w.shape) != (B, 1, D):
                raise RuntimeError(f"expected diagonal-Hessian weights {(B, D)}; got {tuple(w.shape)}")
        else:
            if w.ndim == 2 and O == 1 and tuple(w.shape) == (B, D):
                w = w.unsqueeze(1)
            elif w.ndim != 3 or tuple(w.shape) != (B, O, D):
                raise RuntimeError(f"expected diagonal-Hessian weights {(B, O, D)}; got {tuple(w.shape)}")

        W4 = x.new_zeros(B, O, Nx, Nx)
        Wdiag = W4.diagonal(dim1=-2, dim2=-1)
        scatter_idx = dims.view(1, 1, D).expand(B, O, D)
        Wdiag.scatter_add_(2, scatter_idx, w)
        return self.base_model.grad_grad_analytic_vjp_from_cache(cache, W4, out_dim)

    def grad_analytic_vjp_from_cache(self, cache, V, out_dim=None):
        return self.base_model.grad_analytic_vjp_from_cache(cache, V, out_dim)

    def grad_grad_analytic_jvp_from_cache(self, cache, W4, out_dim=None):
        return self.base_model.grad_grad_analytic_jvp_from_cache(cache, W4, out_dim)

    def grad_analytic_jvp_from_cache(self, cache, V, out_dim=None):
        return self.base_model.grad_analytic_jvp_from_cache(cache, V, out_dim)

    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        provider = self._trace_provider()
        if not self._has_custom_trace_projection(cache):
            fn = getattr(provider, "grad_grad_trace_analytic_jacobian_from_cache", None)
            if callable(fn):
                return fn(cache, out_dim)

        fast = getattr(provider, "_projected_trace_row_jacobian_from_cache", None)
        if callable(fast):
            J = fast(cache, out_dim=out_dim)
            if out_dim is not None and J.ndim == 3 and J.size(1) == 1:
                return J[:, 0]
            return J

        fn = getattr(provider, "grad_grad_analytic_jacobian_from_cache", None)
        if not callable(fn):
            raise AttributeError(
                f"{type(provider).__name__} exposes neither a projected-trace row Jacobian "
                "nor a full input-Hessian parameter Jacobian"
            )
        J = fn(cache, out_dim)
        projection = self._normalize_trace_projection(cache, out_dim=out_dim)
        if projection is None:
            B, Nx = map(int, cache["x"].shape)
            O = 1 if out_dim is not None else int(
                cache.get("O", getattr(self.base_model, "Nout_size", 1))
            )
            projection = torch.eye(
                Nx, device=J.device, dtype=J.dtype
            ).view(1, 1, Nx, Nx).expand(B, O, Nx, Nx)
        if out_dim is None:
            if J.ndim != 5:
                raise RuntimeError(
                    "Expected full Hessian parameter Jacobian with shape [B,O,Nx,Nx,P], "
                    f"got {tuple(J.shape)}"
                )
            return torch.einsum("boij,boijp->bop", projection, J)
        if J.ndim != 4:
            raise RuntimeError(
                "Expected selected-output Hessian parameter Jacobian with shape [B,Nx,Nx,P], "
                f"got {tuple(J.shape)}"
            )
        return torch.einsum("bij,bijp->bp", projection[:, 0], J)

    def _trace_provider(self):
        return getattr(self.model, self.model.model_attr_name)

    def _normalize_trace_direction(self, v, cache, out_dim=None):
        if out_dim is not None or (not torch.is_tensor(v)) or v.ndim != 1:
            return v
        O = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)))
        P_out = int(cache.get("S", 1) * cache.get("Pseg", 0))
        if O > 1 and P_out > 0 and v.numel() == O * P_out:
            return v.view(O, P_out)
        return v

    def _normalize_trace_projection(self, cache, out_dim=None):
        proj = cache.get("trace_projection", None)
        if proj is None:
            return None

        x = cache["x"]
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O_tot = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)))

        proj = torch.as_tensor(proj, device=x.device, dtype=x.dtype)
        if proj.ndim == 3:
            proj = proj.unsqueeze(1)
        elif proj.ndim != 4:
            raise RuntimeError(
                f"trace_projection must have shape (B,Nx,Nx) or (B,O,Nx,Nx); got {tuple(proj.shape)}"
            )

        if proj.size(0) != B or proj.size(-2) != Nx or proj.size(-1) != Nx:
            raise RuntimeError(
                f"trace_projection bad shape {tuple(proj.shape)} for cache x with shape {tuple(x.shape)}"
            )

        if out_dim is None:
            if proj.size(1) == 1 and O_tot > 1:
                return proj.expand(B, O_tot, Nx, Nx)
            if proj.size(1) in (1, O_tot):
                return proj
        else:
            if proj.size(1) == 1:
                return proj
            if proj.size(1) == O_tot:
                o = int(out_dim)
                return proj[:, o:o + 1]

        raise RuntimeError(
            f"trace_projection bad output axis {tuple(proj.shape)} for out_dim={out_dim} and O={O_tot}"
        )

    def _has_custom_trace_projection(self, cache):
        proj = self._normalize_trace_projection(cache, out_dim=None)
        if proj is None:
            return False
        Nx = int(cache["x"].shape[1])
        eye = torch.eye(Nx, device=proj.device, dtype=proj.dtype).view(1, 1, Nx, Nx)
        return not torch.equal(proj, eye.expand_as(proj))

    def _normalize_trace_weights(self, w, cache, out_dim=None):
        x = cache["x"]
        B = int(x.shape[0])
        O_tot = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)))

        if out_dim is None:
            if w.ndim == 1:
                if O_tot == 1 and w.numel() == B:
                    return w.view(B, 1)
                if w.numel() == B * O_tot:
                    return w.view(B, O_tot)
            elif w.ndim == 2 and w.size(0) == B and w.size(1) in (1, O_tot):
                return w
        else:
            if w.ndim == 1 and w.numel() == B:
                return w.view(B, 1)
            if w.ndim == 2 and w.size(0) == B:
                if w.size(1) == 1:
                    return w
                if w.size(1) == O_tot:
                    o = int(out_dim)
                    return w[:, o:o + 1]

        raise RuntimeError(
            f"Unexpected projected-trace weight shape {tuple(w.shape)} for B={B}, O={O_tot}, out_dim={out_dim}"
        )

    def _contract_hessian_tensor(self, H, proj):
        if H.ndim == 2:
            return H
        if proj is None:
            return H.diagonal(0, -2, -1).sum(-1)
        if H.ndim == 3:
            return (H * proj.squeeze(1)).sum(dim=(-1, -2))
        if H.ndim == 4:
            if proj.size(1) == 1 and H.size(1) != 1:
                proj = proj.expand(H.size(0), H.size(1), H.size(2), H.size(3))
            return (H * proj).sum(dim=(-1, -2))
        raise RuntimeError(f"Unexpected Hessian tensor shape {tuple(H.shape)}")

    def _projected_trace_weight_tensor(self, cache, w, out_dim=None):
        x = cache["x"]
        B, Nx = int(x.shape[0]), int(x.shape[1])
        w_norm = self._normalize_trace_weights(w, cache, out_dim=out_dim)
        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        if proj is None:
            proj = torch.eye(x.shape[1], device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx)
            proj = proj.expand(B, w_norm.size(1), Nx, Nx)
        elif proj.size(1) == 1 and w_norm.size(1) != 1:
            proj = proj.expand(B, w_norm.size(1), Nx, Nx)
        return w_norm.unsqueeze(-1).unsqueeze(-1) * proj

    def _generic_projected_trace_hessian_diag(self, cache, out_dim=None):
        if out_dim is None:
            O = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)))
            rows = [
                self._generic_projected_trace_hessian_diag(cache, out_dim=o).reshape(-1)
                for o in range(O)
            ]
            return torch.stack(rows, dim=0)

        P_out = int(cache["S"] * cache["Pseg"])
        dev = cache["x"].device
        dtype = cache["x"].dtype
        eye = torch.eye(P_out, device=dev, dtype=dtype)
        diag = torch.empty(P_out, device=dev, dtype=dtype)
        for p in range(P_out):
            col = self.grad_grad_trace_analytic_jvp_from_cache(cache, eye[p], out_dim=out_dim).reshape(-1)
            diag[p] = (col * col).sum()
        return diag.unsqueeze(0)

    def _generic_projected_trace_hessian(self, cache, out_dim=None):
        if out_dim is None:
            O = int(cache.get("O", getattr(self.base_model, "Nout_size", 1)))
            rows = [
                self._generic_projected_trace_hessian(cache, out_dim=o).squeeze(0)
                for o in range(O)
            ]
            return torch.stack(rows, dim=0)

        P_out = int(cache["S"] * cache["Pseg"])
        dev = cache["x"].device
        dtype = cache["x"].dtype
        eye = torch.eye(P_out, device=dev, dtype=dtype)
        H = torch.empty(P_out, P_out, device=dev, dtype=dtype)
        for p in range(P_out):
            col = self.grad_grad_trace_analytic_jvp_from_cache(cache, eye[p], out_dim=out_dim).reshape(-1)
            H[:, p] = self.grad_grad_trace_analytic_vjp_from_cache(cache, col, out_dim=out_dim).reshape(-1)
        H = 0.5 * (H + H.t())
        return H.unsqueeze(0)

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        provider = self._trace_provider()
        if not self._has_custom_trace_projection(cache):
            fn = getattr(provider, "grad_grad_trace_from_cache", None)
            if callable(fn):
                return fn(cache, out_dim)

        fast = getattr(provider, "_projected_trace_from_cache", None)
        if callable(fast):
            return fast(cache, out_dim=out_dim)

        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        H = self.grad_grad(cache, out_dim=out_dim)
        return self._contract_hessian_tensor(H, proj)

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        provider = self._trace_provider()
        v_norm = self._normalize_trace_direction(v, cache, out_dim=out_dim)

        if not self._has_custom_trace_projection(cache):
            fn = getattr(provider, "grad_grad_trace_analytic_jvp_from_cache", None)
            if callable(fn):
                return fn(cache, v_norm, out_dim)

        fast = getattr(provider, "_projected_trace_jvp_from_cache", None)
        if callable(fast):
            return fast(cache, v_norm, out_dim=out_dim)

        H = provider.grad_grad_analytic_jvp_from_cache(cache, v_norm, out_dim)
        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        return self._contract_hessian_tensor(H, proj)

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        provider = self._trace_provider()
        w_norm = self._normalize_trace_weights(w, cache, out_dim=out_dim)

        if not self._has_custom_trace_projection(cache):
            fn = getattr(provider, "grad_grad_trace_analytic_vjp_from_cache", None)
            if callable(fn):
                w_native = w_norm.reshape(-1) if out_dim is not None else w_norm
                return fn(cache, w_native, out_dim)

        fast = getattr(provider, "_projected_trace_vjp_from_cache", None)
        if callable(fast):
            return fast(cache, w_norm, out_dim=out_dim)

        W4 = self._projected_trace_weight_tensor(cache, w_norm, out_dim=out_dim)
        return provider.grad_grad_analytic_vjp_from_cache(cache, W4, out_dim)

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        provider = self._trace_provider()
        if not self._has_custom_trace_projection(cache):
            fn = getattr(provider, "grad_grad_trace_analytic_Hessian_diag_from_cache", None)
            if callable(fn):
                return fn(cache, out_dim)

        fast = getattr(provider, "_projected_trace_Hdiag_from_cache", None)
        if callable(fast):
            return fast(cache, out_dim=out_dim)

        return self._generic_projected_trace_hessian_diag(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        provider = self._trace_provider()
        if not self._has_custom_trace_projection(cache):
            fn = getattr(provider, "grad_grad_trace_analytic_Hessian_from_cache", None)
            if callable(fn):
                return fn(cache, out_dim)

        fast = getattr(provider, "_projected_trace_H_from_cache", None)
        if callable(fast):
            return fast(cache, out_dim=out_dim)

        return self._generic_projected_trace_hessian(cache, out_dim=out_dim)

    def grad_analytic_jacobian(self, x: torch.Tensor | dict, segments=None) -> torch.Tensor:
        """
        Return ∂(∇ₓ u)/∂θ with shape [B, O, d, P_total] in the provider's OSTP order.
        No sign flip here (this is model-level ∇u).
        """
        bm = self.base_model
        if isinstance(x, dict):
            X = x['x']
            t = x.get('t', None)
            dev = X.device
        else:
            X = x
            t = None
            dev = X.device
        if segments is None:
            segments = torch.arange(bm.num_segments, device=dev, dtype=torch.long)
        if self.time_conditioned:
            if t is None:
                raise TypeError("grad_analytic_jacobian requires t for time-conditioned models")
            return bm.grad_analytic_jacobian(X, t, segments)
        return bm.grad_analytic_jacobian(X, segments)

    def _linear_refinement_a_indices(self, device):
        O = self.base_model.Nout_size
        S = self.base_model.num_segments
        W = int(getattr(self.base_model, "Na", self.base_model.seg_width))

        segs = torch.arange(S, device=device, dtype=torch.long)
        a_idx, *_ = self.base_model.block_indices_for_segments(
            int(segs.min().item()), int(segs.max().item()) + 1, segments=segs
        )
        if a_idx is None or int(a_idx.numel()) == 0:
            return None, None

        # ``a_new`` below is flattened as [output, a-channel, segment], while
        # block_indices_for_segments returns a indices as [segment, output, width].
        order = []
        for o in range(O):
            for p in range(W):
                for s in range(S):
                    order.append(s * O * W + o * W + p)
        order_t = torch.tensor(order, device=device, dtype=torch.long)
        local = a_idx.to(device=device, dtype=torch.long)[order_t]

        # Top-level providers need their optimizer offset; nested providers are
        # lifted by the composite adaptor that owns them.
        off = provider_offset.get(id(self), 0)
        return local, off + local

    def _add_evidence_prior_to_linear_refinement(self, STS, STy, local_a_idx, residual_modules) -> int:
        """Add diagonal segment-prior terms to the linear ``a`` normal equations."""
        if local_a_idx is None or int(local_a_idx.numel()) == 0:
            return 0

        opt = None
        target_rm = None
        ctrl = None
        leaf_offset = 0
        for mod in residual_modules:
            candidate_opt = getattr(mod, "_parent", None)
            candidate_ctrl = getattr(candidate_opt, "evidence_controller", None)
            if candidate_ctrl is None:
                continue
            provider = getattr(candidate_ctrl, "data_provider", None)
            offset = 0
            if provider is not self:
                found_leaf = False
                leaves = getattr(provider, "leaf", ())
                slices = getattr(provider, "_slice", ())
                try:
                    leaf_items = list(leaves)
                except Exception:
                    leaf_items = []
                for i, leaf in enumerate(leaf_items):
                    if leaf is not self:
                        continue
                    try:
                        offset = int(slices[i].start)
                    except Exception:
                        offset = 0
                    found_leaf = True
                    break
                if not found_leaf:
                    continue
            opt = candidate_opt
            target_rm = mod
            ctrl = candidate_ctrl
            leaf_offset = offset
            break
        if ctrl is None or target_rm is None:
            return 0

        try:
            active_prior = list(ctrl._active_prior_segments())
        except Exception:
            active_prior = list(getattr(ctrl, "segment_maps", {}).keys())
        if not active_prior:
            return 0

        try:
            nres = int(getattr(ctrl, "objective_n_residuals", 0) or 0)
            data_den = float(target_rm._normalization_denominator(nres))
        except Exception:
            data_den = 1.0
        data_weight = float(getattr(target_rm, "weight", 1.0) or 1.0)
        data_scale = data_weight / max(float(data_den), torch.finfo(STS.real.dtype).tiny)
        prior_scale = float(getattr(ctrl, "objective_scale", 1.0) or 1.0)
        relative_prior_scale = prior_scale / data_scale if data_scale > 0.0 else 0.0
        if not math.isfinite(relative_prior_scale) or relative_prior_scale <= 0.0:
            return 0

        n_params = int(self.num_parameters())
        full_to_flat = torch.full((n_params,), -1, device=STS.device, dtype=torch.long)
        local_a_idx = local_a_idx.to(device=STS.device, dtype=torch.long)
        valid_a = (local_a_idx >= 0) & (local_a_idx < n_params)
        full_to_flat[local_a_idx[valid_a]] = torch.arange(
            int(local_a_idx.numel()), device=STS.device, dtype=torch.long
        )[valid_a]

        P = int(STS.shape[-1])
        zero_col = None
        added = 0
        for seg_idx in active_prior:
            seg = int(seg_idx)
            try:
                alpha = float(ctrl.segment_alpha(seg))
            except Exception:
                continue
            if not math.isfinite(alpha) or alpha <= 0.0:
                continue
            try:
                gmap = ctrl.segment_maps[seg].to(device=STS.device, dtype=torch.long) - int(leaf_offset)
                center = torch.as_tensor(ctrl.prior_center(seg), device=STS.device, dtype=STy.dtype).flatten()
                precision = torch.as_tensor(ctrl.prior_scale_diag(seg), device=STS.device, dtype=STS.real.dtype).flatten()
            except Exception:
                continue
            n = min(int(gmap.numel()), int(center.numel()), int(precision.numel()))
            if n <= 0:
                continue
            gmap = gmap[:n]
            in_range = (gmap >= 0) & (gmap < n_params)
            if not bool(in_range.any().item()):
                continue
            gmap = gmap[in_range]
            pos = full_to_flat.index_select(0, gmap)
            keep = pos >= 0
            if not bool(keep.any().item()):
                continue
            pos = pos[keep]
            coeff = (relative_prior_scale * alpha) * precision[:n][in_range][keep]
            finite = torch.isfinite(coeff) & (coeff > 0)
            if not bool(finite.any().item()):
                continue
            pos = pos[finite]
            coeff = coeff[finite].to(dtype=STS.dtype)
            center_vals = center[:n][in_range][keep][finite]

            out_idx = torch.div(pos, P, rounding_mode="floor")
            p_idx = pos - out_idx * P
            STS.index_put_((out_idx, p_idx, p_idx), coeff, accumulate=True)
            if zero_col is None or int(zero_col.numel()) != int(p_idx.numel()):
                zero_col = torch.zeros_like(p_idx)
            rhs = coeff.to(dtype=STy.dtype) * center_vals
            STy.index_put_((out_idx, p_idx, zero_col[: int(p_idx.numel())]), rhs, accumulate=True)
            added += int(pos.numel())

        if opt is not None:
            try:
                opt.state["linear_refinement_prior_terms"] = int(added)
            except Exception:
                pass
        return added

    def _linear_refinement_row_weights(self, x, y_sigma, O, device):
        if y_sigma is None:
            return torch.ones(x.size(0), dtype=self.base_model.dtype, device=device)

        sig = torch.as_tensor(y_sigma, device=device)
        if sig.is_complex():
            sig = sig.abs()
        real_dt = x.real.dtype if x.is_complex() else x.dtype
        sig = sig.to(real_dt)
        if sig.ndim >= 3:
            sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))

        B = x.size(0)
        if sig.ndim == 0:
            sig = sig.view(1, 1)
        elif sig.ndim == 1:
            if sig.numel() == B:
                sig = sig.view(B, 1)
            elif sig.numel() == O:
                sig = sig.view(1, O)
        try:
            sig = sig.expand(B, O)
        except RuntimeError:
            return torch.ones(B, dtype=self.base_model.dtype, device=device)

        eps = torch.finfo(sig.dtype).eps
        return sig.clamp_min(eps).reciprocal().square()[:, 0].to(dtype=self.base_model.dtype)

    def _can_refine_pdf_simplex_weights(self):
        bm = self.base_model
        return (
            int(getattr(bm, "Nout_size", 0)) == 1
            and int(getattr(bm, "Na", 0)) == 1
            and callable(getattr(bm, "_canonical_pdf_evaluate_components", None))
            and callable(getattr(bm, "_canonical_pdf_simplex_weight_refit", None))
        )

    @torch.no_grad()
    def _pdf_simplex_linear_refinement(self, residual_modules, device, ridge_val=1e-10):
        """Exact fixed-geometry refinement for softmax-normalized PDF mixtures."""
        bm = self.base_model
        local_a_idx, perm = self._linear_refinement_a_indices(device)
        if local_a_idx is None or perm is None:
            return None, None

        segments = torch.arange(bm.num_segments, device=device, dtype=torch.long)
        G_chunks = []
        y_chunks = []
        w_chunks = []
        used_any = False

        for mod in residual_modules:
            if mod.dataloader is None:
                continue

            module_rows = []
            module_nres = 0
            for batch in mod.dataloader:
                x, y, y_sigma = mod.get_data_batch(batch, device)
                if x is None:
                    continue

                G = bm._canonical_pdf_evaluate_components(x, segments).to(dtype=bm.dtype, device=device)
                if G.ndim != 2 or int(G.shape[1]) != int(bm.num_segments):
                    return None, None

                y2 = y.to(dtype=bm.dtype, device=device)
                if y2.ndim == 1:
                    y2 = y2.unsqueeze(-1)
                y2 = y2[:, :1]
                rows = int(y2.shape[0])
                w = self._linear_refinement_row_weights(x, y_sigma, 1, device).reshape(rows, 1)
                module_rows.append((G, y2, w))
                module_nres += rows
                used_any = True

            if not module_rows:
                continue

            scale = float(getattr(mod, "weight", 1.0) or 1.0) / float(mod._normalization_denominator(module_nres))
            for G, y2, w in module_rows:
                G_chunks.append(G)
                y_chunks.append(y2)
                w_chunks.append(w * scale)

        if not used_any or not G_chunks:
            return None, None

        G_all = torch.cat(G_chunks, dim=0)
        y_all = torch.cat(y_chunks, dim=0)
        w_all = torch.cat(w_chunks, dim=0)
        alpha = bm._canonical_pdf_simplex_weight_refit(G_all, y_all, w_all, ridge=max(float(ridge_val), 0.0))
        floor = torch.as_tensor(1.0e-12, dtype=bm.dtype, device=device)
        if float(floor.item()) * int(alpha.numel()) >= 1.0:
            floor = torch.finfo(bm.dtype).eps
        alpha = alpha.to(dtype=bm.dtype, device=device).clamp_min(floor)
        alpha = alpha / alpha.sum().clamp_min(torch.finfo(bm.dtype).tiny)
        logits = torch.log(alpha)
        logits = logits - logits.mean()
        return perm, logits.reshape(-1)

    def linear_refinement(self, residual_modules, device, lam_LM, ridge_val=1e-5):
        """
        Solve for 'a', write it back into the model, and *tell the caller*
        which global-parameter indices were modified.

        Returns
        -------
        tuple(idx, new_vals)   where
            idx       : 1-D LongTensor with global (OSTP) indices of *this*
                        provider's parameters inside the optimiser vector.
            new_vals  : 1-D Tensor with the same length containing the
                        freshly solved parameter values in OSTP order.
        """
        # Bail out when there is no 'a' layer (e.g. WN-s variants)
        if int(getattr(self.base_model, "Na", 0)) == 0:
            return None, None

        if self._can_refine_pdf_simplex_weights():
            return self._pdf_simplex_linear_refinement(residual_modules, device, ridge_val=ridge_val)

        O = self.base_model.Nout_size
        P = int(getattr(self.base_model, "Na", self.base_model.seg_width)) * self.base_model.num_segments
        STS = torch.zeros(O, P, P, device=device, dtype=self.base_model.dtype)
        STy = torch.zeros(O, P, 1, device=device, dtype=self.base_model.dtype)

        used_any = False
        for mod in residual_modules:
            if mod.dataloader is None:
                continue
            batch_iter = getattr(mod, "batch_iter", None)
            if callable(batch_iter):
                # Reuses the module's prepared-batch cache (skips re-collation).
                data_iter = batch_iter(device)
            else:
                data_iter = (mod.get_data_batch(batch, device) for batch in mod.dataloader)
            for x, y, y_sigma in data_iter:
                if x is None:
                    continue

                used_any = True
                if not hasattr(self.base_model, "add_to_NormEqAccum_a"):
                    # No normal equation accumulation method for this module
                    return None, None

                if y_sigma is None:
                    w_rows = None
                else:
                    w_rows = self._linear_refinement_row_weights(x, y_sigma, O, device).reshape(-1, 1)
                self.base_model.add_to_NormEqAccum_a(x, y, STS, STy, sample_weights=w_rows)

        if not used_any:
            return None, None

        local_a_idx, perm = self._linear_refinement_a_indices(device)
        if local_a_idx is None or perm is None:
            return None, None
        self._add_evidence_prior_to_linear_refinement(STS, STy, local_a_idx, residual_modules)

        try:
            lam_ridge = max(ridge_val, lam_LM)
            STS_reg = STS + lam_ridge * torch.eye(STS.size(-1), device=STS.device, dtype=STS.dtype)  # regularisation
            a_new = torch.linalg.solve(STS_reg, STy).squeeze(-1)
        except RuntimeError:
            return None, None                                     # singular so skip

        a_new_flat = a_new.flatten()                        # (O·P,)

        return perm, a_new_flat

    def _spla_extract_agh(self, cache):
        bm=self.base_model
        try:
            a_p,b_p,c_p,K_p=bm.get_parameters()
            a=torch.stack(a_p,dim=-1).reshape(bm.Nout_size,-1)
        except Exception:
            a=next((p for n,p in bm.named_parameters() if n.endswith("a") or n.endswith("a_pieces")),None)
            if a is None: raise RuntimeError("cannot find 'a' parameters")
            if a.dim()==3: a=a.reshape(a.shape[0],-1)
        if "g" in cache: g=cache["g"]
        elif "sigma" in cache: g=cache["sigma"]
        elif "z" in cache:
            beta=cache.get("beta",1.0)
            g=torch.sigmoid(beta*cache["z"])
        else:
            raise RuntimeError("cache lacks SoftPlus gates; need one of {'g','sigma','z'}")
        if "h" in cache: h=cache["h"]
        else:
            beta=cache.get("beta",1.0)
            h=beta*g*(1-g)
        return a,g,h

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        """Return provider-global segment/output blocks for exact SPLA metrics."""
        bm = self.base_model
        O = int(getattr(bm, "Nout_size", 0) or 0)
        S_full = int(getattr(bm, "num_segments", 0) or 0)
        P_provider = int(self.num_parameters())
        if O <= 0 or S_full <= 0 or P_provider <= 0 or P_provider % O != 0:
            return []
        P_o = P_provider // O
        if P_o % S_full != 0:
            return []
        Pseg = P_o // S_full
        if Pseg <= 0:
            return []
        ctx = solved_context if isinstance(solved_context, dict) else {}
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        blocks = []
        for o in range(O):
            out_off = provider_offset + o * P_o
            for s in range(S_full):
                glo = out_off + s * Pseg
                ghi = glo + Pseg
                blocks.append(
                    {
                        "indices": torch.arange(glo, ghi, device=self._device, dtype=torch.long),
                        "identity": ("segment", int(glo), int(ghi)),
                        "metadata": {
                            "kind": "segment",
                            "provider_id": id(self),
                            "provider_offset": int(provider_offset),
                            "output": int(o),
                            "segment": int(s),
                            "Pseg": int(Pseg),
                            "source": "provider_hook",
                            "global_start": int(glo),
                            "global_stop": int(ghi),
                        },
                    }
                )
        return blocks

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    def spla_cache_semantics(self, cache=None):
        hooks = {
            "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
            "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
            "spla_parameter_blocks": callable(getattr(self, "spla_parameter_blocks", None)),
            "spla_normal_matmat": callable(getattr(self, "spla_normal_matmat", None)),
            "normal_matmat": callable(getattr(self, "normal_matmat", None)),
            "spla_selected_normal": callable(getattr(self, "spla_selected_normal", None)),
            "selected_normal": callable(getattr(self, "selected_normal", None)),
            "segment_block_normal": callable(getattr(self, "segment_block_normal", None)),
            "spla_diag_jtj": callable(getattr(self, "spla_diag_jtj", None)),
        }
        return {
            "provider": type(self).__name__,
            "base_model": type(self.base_model).__name__,
            "parameter_order": "OSTP",
            "index_space": "provider_local_plus_provider_offset",
            "cache_segments": tuple(
                int(v)
                for v in torch.as_tensor(cache.get("segments", []), device=self._device, dtype=torch.long).reshape(-1).tolist()
            )
            if isinstance(cache, dict) and "segments" in cache
            else None,
            "num_parameters": int(self.num_parameters()),
            "num_outputs": int(getattr(self.base_model, "Nout_size", 1)),
            "hooks": hooks,
        }

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        """
        Return atomic hinge descriptors and design metrics for SPLA geometry.

        The hook is intentionally conservative: it only advertises the standard
        softplus ``(a,b,K)`` layout packed in OSTP order. Providers with extra
        per-segment parameter families should fall back to generic Ritz SPLA
        until they expose their own geometry contract.
        """
        from nestynet.optimizer.predictive_lm.spla_geometry import (
            AtomicHingeDescriptor,
            HingeChannelGeometry,
            atomic_hinge_activity_from_rows,
        )

        if not isinstance(cache, dict):
            return [], {}
        required = ("x", "a", "b", "K", "segments", "S", "W", "Pseg")
        if any(k not in cache for k in required):
            return [], {}
        bm = self.base_model
        Nx = int(getattr(bm, "Nx_size", 0) or 0)
        O = int(getattr(bm, "Nout_size", 0) or 0)
        S_full = int(getattr(bm, "num_segments", 0) or 0)
        W = int(cache.get("W", 0) or 0)
        Pseg = int(cache.get("Pseg", 0) or 0)
        if Nx <= 0 or O <= 0 or S_full <= 0 or W <= 0 or Pseg != W * (2 + Nx):
            return [], {}
        if int(getattr(bm, "c_size", 0) or 0) != 0:
            return [], {}

        ctx = solved_context if isinstance(solved_context, dict) else {}
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        stage_key = ctx.get("stage_key", ("provider", id(self)))
        block_prefix = ctx.get("block_key_prefix", ("segment", provider_offset))

        x = cache["x"].reshape(-1, Nx)
        dev = x.device
        dt = x.dtype
        ones = torch.ones(int(x.shape[0]), 1, device=dev, dtype=dt)
        X_aug = torch.cat([ones, x.to(device=dev, dtype=dt)], dim=1)
        a = cache["a"].to(device=dev, dtype=dt)
        b = cache["b"].to(device=dev, dtype=dt)
        K = cache["K"].to(device=dev, dtype=dt)
        segments = torch.as_tensor(cache["segments"], device=dev, dtype=torch.long).reshape(-1)
        S_active = int(segments.numel())
        if tuple(a.shape) != (O, W, S_active) or tuple(b.shape) != (O, W, S_active):
            return [], {}
        if tuple(K.shape) != (O, Nx, W, S_active):
            return [], {}

        sample_weights = cache.get("sample_weights", None)
        if torch.is_tensor(sample_weights):
            sw = sample_weights.to(device=dev, dtype=dt).reshape(int(x.shape[0]), -1)
            if int(sw.shape[1]) == 1 and O > 1:
                sw = sw.expand(-1, O)
            if int(sw.shape[1]) != O:
                sw = None
        else:
            sw = None

        P_provider = int(self.num_parameters())
        if P_provider % max(1, O) != 0:
            return [], {}
        P_o = P_provider // max(1, O)
        if P_o % max(1, S_full) != 0 or P_o // max(1, S_full) != Pseg:
            return [], {}

        geometries = {}
        descriptors = []
        for o in range(O):
            if sw is None:
                w_rows = torch.ones(int(x.shape[0]), device=dev, dtype=dt)
            else:
                w_rows = sw[:, o].clamp_min(0.0)
                if float(w_rows.sum().item()) <= 0.0:
                    w_rows = torch.ones_like(w_rows)
            w_rows = w_rows / w_rows.sum().clamp_min(torch.finfo(dt).tiny)
            Mx = X_aug.mH @ (w_rows.reshape(-1, 1) * X_aug)
            channel_key = (stage_key, "output", int(o), "standard_softplus")
            geometries[channel_key] = HingeChannelGeometry(
                channel_key=channel_key,
                design_metric=0.5 * (Mx + Mx.mH),
                row_weights=w_rows,
                design_key=("augmented_x", int(Nx), int(o)),
                metadata={
                    "provider_id": id(self),
                    "output": int(o),
                    "design_rows": X_aug.detach(),
                    "row_weights": w_rows.detach(),
                    "weight_space": "geometry_normalized_atomic_output",
                    "row_weights_normalized": True,
                    "square_root_weights_applied": False,
                    "excludes_prior_rows": True,
                    "geometry_weight_valid": True,
                },
            )
            out_off = provider_offset + int(o) * P_o
            for s_pos in range(S_active):
                s_global = int(segments[s_pos].item())
                if s_global < 0 or s_global >= S_full:
                    continue
                seg_off = out_off + s_global * Pseg
                block_key = (block_prefix, int(o), int(s_global), int(seg_off), int(seg_off + Pseg))
                for w_idx in range(W):
                    idx_vals = [seg_off + int(w_idx), seg_off + W + int(w_idx)]
                    idx_vals.extend(seg_off + 2 * W + int(m) * W + int(w_idx) for m in range(Nx))
                    indices = torch.tensor(idx_vals, device=dev, dtype=torch.long)
                    affine = torch.cat([
                        b[o, w_idx, s_pos].reshape(1),
                        K[o, :, w_idx, s_pos].reshape(-1),
                    ])
                    amp = a[o, w_idx, s_pos].reshape(())
                    activity = atomic_hinge_activity_from_rows(
                        amp,
                        affine,
                        X_aug,
                        w_rows,
                        live_tol=1e-12,
                    )
                    block_floor = float(activity.get("beta_h", 0.0) or 0.0)
                    descriptors.append(
                        AtomicHingeDescriptor(
                            key=(stage_key, int(o), int(s_global), int(w_idx)),
                            channel_key=channel_key,
                            stage_key=stage_key,
                            coordinate_key=("output", int(o)),
                            segment_index=int(s_global),
                            width_index=int(w_idx),
                            parameter_indices=indices,
                            amplitude=amp,
                            affine=affine,
                            active=True,
                            block_key=block_key,
                            dtype=dt,
                            device=dev,
                            design_key=("augmented_x", int(Nx), int(o)),
                            metadata={
                                "provider_id": id(self),
                                "provider_offset": int(provider_offset),
                                "output": int(o),
                                "segment": int(s_global),
                                "width": int(w_idx),
                                "block_activity_floor": float(block_floor),
                                "block_activity_source": "weighted_atomic_gram",
                                "block_activity_rank": int(activity.get("rank", 0) or 0),
                                "block_activity_parameter_count": int(activity.get("parameter_count", 0) or 0),
                                "index_space": "global",
                            },
                        )
                    )
        return descriptors, geometries

    @torch.no_grad()
    def spla_select_hinges(self, cache, k:int, mode:str="curv", weight_residual:bool=True):
        a,g,h=self._spla_extract_agh(cache)
        g.shape[0]
        if mode=="gate": w=(g).mean(dim=0)
        elif mode=="flat": w=torch.ones_like(g,device=g.device).mean(dim=0)
        else: w=(h).mean(dim=0)
        s=a.abs()*w
        if weight_residual and ("x" in cache and "y" in cache):
            r=self.residuals(cache,(cache["x"],cache["y"],cache.get("y_sigma",None)))
            if r.ndim>2: r=r.flatten(2).mean(-1)
            # Use WLS row-weights if available (matches Jᵀ W J geometry)
            w_rows = self._row_weights_from_cache(cache)
            if torch.is_tensor(w_rows):
                rho = (w_rows * r.abs()).mean(dim=0)   # (O,)
            else:
                rho = r.abs().mean(dim=0)              # (O,)
            s = s * rho.view(-1, 1)         # (O,SW) * (O,1)
        s=s.reshape(-1)
        k=min(int(k),int(s.numel()))
        val,idx=torch.topk(s,k)
        a.shape[0]; SW=a.shape[1]
        o=idx//SW; j=idx%SW
        return o.tolist(),j.tolist(),val.tolist()

    @torch.no_grad()
    def spla_hinge_columns(self, cache, r, *, mode="curv", weight_residual=True):
        """
        Build a rank-r local basis that captures the dominant curvature subspace
        of H := JᵀJ using only jvp/vjp. Returns (Uloc, info) or None.
        """
        if mode in ("gate", "gate-l2", "gate-l1"):
            agg = "l1" if mode.endswith("l1") else "l2"
            return self.spla_gate_columns_from_cache(cache, r, agg=agg)

        P = int(self.num_parameters())
        r = int(min(max(r, 0), P))
        if r == 0:
            return None

        dev = cache["device"] if isinstance(cache, dict) and "device" in cache else next(self.parameters()).device
        dt  = next(self.parameters()).dtype

        # Matvec with H = JᵀJ in *parameter space* (OSTP flattened).
        def H_mv(v):   # v: (P,) or (P, k)
            P_tot = int(self.num_parameters())
            if v.ndim == 1:
                y = self.jvp(cache, v)           # (B, O)
                if weight_residual:
                    y = self.apply_residual_weights(y, cache)
                # Mirror per-batch normalization used by LM accumulation (mean over scalar residuals):
                # scale contributions by 1 / (# scalar residuals in the batch).
                norm = y.numel()
                if norm > 0:
                    y = y / float(norm)
                g = self.vjp(cache, y)           # (O, S*Pseg) in OSTP blocks
                return g.reshape(P_tot)          # -> (P,)
            elif v.ndim == 2:
                # Column-wise apply: v[:, j] is (P,)
                cols = [H_mv(v[:, j]) for j in range(v.shape[1])]
                return torch.stack(cols, dim=1)  # (P, k)
            else:
                # Defensive: squash any accidental higher-rank input to (P, k)
                v_flat = v.reshape(P_tot, -1)
                return H_mv(v_flat)

        # --- mode: "curv" → randomized range finder on H ------------------
        # A tiny oversampling (+ power iters) is plenty for preconditioning.
        r_os   = min(P, r + 4)      # oversample a bit
        power  = 1                  # 0–1 power iterations suffice in practice

        Ω = torch.randn(P, r_os, device=dev, dtype=dt)
        Y = H_mv(Ω)                 # Y ≈ H Ω
        for _ in range(power):
            Y = H_mv(Y)             # power iteration

        # Orthonormalize → local basis
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Uloc = Q[:, :r]

        # Optional polishing: re-orthogonalize (cheap and helps numerically)
        if Uloc.shape[1] > 1:
            Uloc, _ = torch.linalg.qr(Uloc, mode="reduced")

        info = {"mode": mode, "P": P, "r": int(Uloc.shape[1])}
        return Uloc, info

    @torch.no_grad()
    def spla_gate_columns_from_cache(self, cache, r: int, *, agg: str = "l2", batch_reduce: str = "mean"):
        """
        Build r provider-local columns (shape [P_provider, r]) using VJP only (no dense J materialization).
        Strategy:
        1) Compute per-(o,s) scores m_{os} = || a_{osw} * g_{osw} ||_{agg over w}.
        2) Pick top-k (o,s) by score.
        3) For each picked (o,s), compute jred = J_oᵀ v with a row-weight vector v (mean reducer),
           then slice the contiguous segment block s and scatter into the full provider vector.
        """
        a, g, _ = self._spla_extract_agh(cache)
        G = g.mean(dim=0)
        O = int(getattr(self.base_model, "Nout_size", a.shape[0]))
        # unify shapes to (O,W,S)
        if G.ndim == 3:
            O2, W, S = int(G.shape[0]), int(G.shape[1]), int(G.shape[2])
            assert O2 == a.shape[0]
            A3 = a.view(a.shape[0], -1, S)
            W = A3.shape[1]; S = A3.shape[2]
            AG = A3 * G
        elif G.ndim == 2:
            S = int(G.shape[1]); W = int(a.shape[1] // max(1, S))
            A3 = a.view(a.shape[0], W, S)
            AG = A3 * G.unsqueeze(1)
        else:
            WS = int(G.shape[1])
            S = int(getattr(self.base_model, "num_segments", WS))
            W = max(1, WS // max(1, S))
            A3 = a.view(a.shape[0], W, S)
            AG = G.view(a.shape[0], W, S) * A3
        # per-(o,s) score
        score = AG.abs().sum(dim=1) if agg == "l1" else torch.linalg.vector_norm(AG, dim=1)
        k = min(int(r), O * S)
        if k <= 0:
            return None, {"pairs": [], "scores": [], "Pseg": 0}
        vals, flat_idx = torch.topk(score.reshape(-1), k)
        os_pairs = [(int(idx // S), int(idx % S)) for idx in flat_idx]
        # Heteroskedastic row weights (prefer sample_weights; else derive from y_sigma)
        w_rows = self._row_weights_from_cache(cache)  # (B,O) or None
        # layout parameters (no dense J required)
        P_provider = int(self.num_parameters())
        assert P_provider % max(1, O) == 0, "[SPLA/gate] Unexpected provider size vs outputs."
        P_o = P_provider // max(1, O)
        S_model = int(getattr(self.base_model, "num_segments", S))
        assert P_o % max(1, S_model) == 0, "[SPLA/gate] Unexpected per-output vs segments."
        Pseg = P_o // max(1, S_model)
        B = int(cache["x"].shape[0])
        R = max(1, B * O)  # mean over scalar residuals (matches LM accumulation)
        if batch_reduce != "mean":
            import warnings as _warn
            _warn.warn("spla_gate_columns_from_cache: batch_reduce!='mean' not supported without dense J; using mean.")
        by_o = {}
        for (o, s) in os_pairs:
            by_o.setdefault(o, []).append(int(s))
        cols = []
        for o, s_list in by_o.items():
            # Build per-output row vector v with the same 1/R normalization as GN accumulation
            if w_rows is None:
                v = (torch.ones(B, device=a.device, dtype=a.dtype) / float(R))
            else:
                v = (w_rows[:, o] / float(R))
            jred = self.vjp(cache, v, out_dim=int(o))
            jred = jred.squeeze(0)  # (P_o,)
            offset_o = int(o) * P_o
            for s in s_list:
                seg_lo = offset_o + int(s) * Pseg
                seg_hi = seg_lo + Pseg
                col = torch.zeros(P_provider, dtype=jred.dtype, device=jred.device)
                col[seg_lo:seg_hi] = jred[seg_lo - offset_o: seg_hi - offset_o]
                w = score[int(o), int(s)]
                cols.append(w * col)
        if not cols:
            return None, {"pairs": [], "scores": [], "Pseg": Pseg}
        Uloc = torch.stack(cols, dim=1).contiguous()
        return Uloc, {"pairs": os_pairs, "scores": vals.tolist(), "Pseg": Pseg}

    @torch.no_grad()
    def segment_block_normal(self, cache, *, normalize: bool = True):
        """
        Return provider-local per-segment normal blocks when the wrapped model
        exposes an exact analytic implementation.
        """
        fn = getattr(self.base_model, "segment_block_normal_from_cache", None)
        if not callable(fn):
            return None
        return fn(cache, normalize=normalize)

    @torch.no_grad()
    def spla_diag_jtj(self, cache):
        """
        Return a *provider-local* diagonal consistent with GN accumulation:
            D = (1/R) · diag(Jᵀ W J),  with R = B·O and W = diag(1/σ²) (if σ is provided).
        Prefer the model's analytic Hessian diagonal when available; otherwise
        accumulate explicitly from Jacobian rows with proper row weighting.

        Note that we regard the base model as the single source of truth for row weights
        """
        O = int(getattr(self, "Nout_size", 1))
        if callable(O): O = int(O())
        P_provider = int(self.num_parameters())
        x = cache["x"] if isinstance(cache, dict) and "x" in cache else None
        B = int(x.shape[0]) if x is not None else 1
        # prefer parameter dtype/device; fall back to x
        try:
            p0 = next(self.parameters())
            dev, dt = p0.device, p0.dtype
        except StopIteration:
            dev, dt = (x.device, x.dtype) if x is not None else (None, None)

        # Row weights 1/σ² (prefer cache['sample_weights']); matches GN accumulation
        w_rows = self._row_weights_from_cache(cache)
        if torch.is_tensor(w_rows):
            w_rows = w_rows.to(device=dev, dtype=dt)

        provider = self.base_model

        force_explicit = (torch.is_tensor(w_rows) and "sample_weights" not in cache)
        # ----- Fast path: use model's analytic diag(Jᵀ W J) if provided -----
        if (not force_explicit) and hasattr(provider, "analytic_Hessian_diag_from_cache"):
            d = provider.analytic_Hessian_diag_from_cache(cache, out_dim=None)
            # Accept either shape (P_provider,) or (O, P_o)
            if d.ndim == 1 and int(d.numel()) == P_provider:
                diag = d.to(device=dev, dtype=dt).contiguous()
                R = max(1, B * O)
                return (diag / float(R)).contiguous()
            elif d.ndim == 2 and int(d.shape[0]) == O and (P_provider % max(1, O) == 0):
                P_o_guess = int(P_provider // max(1, O))
                if int(d.shape[1]) == P_o_guess:
                    diag = torch.empty(P_provider, dtype=dt, device=dev)
                    for o in range(O):
                        off = o * P_o_guess
                        diag[off:off + P_o_guess] = d[o].to(device=dev, dtype=dt).contiguous()
                    R = max(1, B * O)
                    return (diag / float(R)).contiguous()
            # Else fall through to explicit Jacobian route on shape mismatch.

        # ----- Explicit Jacobian route (handles WLS exactly) -----
        J0 = self.jacobian(cache, out_dim=0).contiguous()   # (B, P_o) or (B, P_provider)
        P_o = int(J0.shape[1])
        diag = torch.zeros(P_provider, dtype=J0.dtype, device=J0.device)
        if P_o * O == P_provider:
            # OSTP layout: outputs are contiguous tiles of length P_o
            for o in range(O):
                Jo = self.jacobian(cache, out_dim=o).contiguous()   # (B, P_o)
                if w_rows is not None:
                    w = w_rows[:, o:o+1]                             # (B,1)
                    block = torch.sum(w * (Jo * Jo), dim=0)
                else:
                    block = torch.sum(Jo * Jo, dim=0)
                off = o * P_o
                diag[off:off + P_o] += block
        else:
            # No clear OSTP tiling; sum over each output slice explicitly
            if w_rows is not None:
                w = w_rows[:, 0:1]
                diag += torch.sum(w * (J0 * J0), dim=0)
                for o in range(1, O):
                    Jo = self.jacobian(cache, out_dim=o).contiguous()
                    w = w_rows[:, o:o+1]
                    diag += torch.sum(w * (Jo * Jo), dim=0)
            else:
                diag += torch.sum(J0 * J0, dim=0)
                for o in range(1, O):
                    Jo = self.jacobian(cache, out_dim=o).contiguous()
                    diag += torch.sum(Jo * Jo, dim=0)

        # Mean over scalar residuals per batch (R = B·O)
        R = max(1, B * O)
        return (diag / float(R)).contiguous()

class AutogradAdaptor(torch.nn.Module, LAProvider):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        LAProvider.__init__(self)

        self.skip_jac_sanity = True  # FD check can't validate autograd JVP machinery

        # register the wrapped network so its parameters live at "model.*"
        self.model = net

        # Cache an ordered list of parameter tensors so that the mapping
        # vec <-> pytree is deterministic.
        self._param_tup = tuple(self.model.parameters())
        self._P_total   = sum(p.numel() for p in self._param_tup)

        # If the core leaf already exposes analytic input-derivative methods,
        # honour them: they encode structural facts (e.g. VarLeaf's identity
        # has constant 1 / zero Hessian) that the autograd shim below cannot
        # recover when the function is exactly affine in x.
        self._core_has_grad      = callable(getattr(type(net), "grad", None))
        self._core_has_grad_grad = callable(getattr(type(net), "grad_grad", None))

        # Do not attach an autograd closure to ``self.model.grad``.  Local
        # closures make wrapped leaves unpicklable when SR sends models to
        # witness-worker processes; ``AutogradAdaptor.grad`` below provides
        # the fallback Jacobian path directly.

    @property
    def base_model(self):
        """Expose a canonical leaf model for registry/walker compatibility."""
        bm = getattr(self.model, "base_model", None)
        if isinstance(bm, torch.nn.Module):
            return bm
        return self.model

    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        pass

    def num_parameters(self):
        return self._P_total

    # ------------------------------------------------------------------
    # forward - just run the wrapped network g(x;θ)
    # ------------------------------------------------------------------
    def forward(self, *args, **kwargs):
        """
        Return g(x;θ).

        Keeps AutogradAdaptor compatible with nn.Module so higher-level
        utilities such as torch.func.functional_call can treat the whole
        adaptor chain like a regular network.
        """
        return self.model(*args, **kwargs)

    # ----------------------------------------------------------------------
    # helpers to flatten / un-flatten a parameter PyTree -------------------
    # ----------------------------------------------------------------------
    def _tree_to_vec(self, params_ordered):
        """tuple[Tensor] -> (1D Tensor)  (keeps grad dtype / device)"""
        return torch.cat([p.reshape(-1) for p in params_ordered])

    def _vec_to_tree(self, vec, template_ordered):
        """(1D Tensor) -> tuple[Tensor] with the same shapes as template."""
        out, idx = [], 0
        for p in template_ordered:
            n = p.numel()
            out.append(vec[idx:idx+n].view_as(p))
            idx += n
        return tuple(out)

    # The forward cache ----------------------------------------------------
    def build_cache(self, data, **kw):
        # support (x,y) or (x,y,y_sigma)
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data; y_sigma = None
            elif len(data) == 3:
                x, y, y_sigma = data[0], data[1], data[2]
            else:
                raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        else:
            raise TypeError("data must be a tuple/list")

        # 1) dummy call for shape-probing?
        # if x is not None and x.numel() == 0:  # old check
        if x is not None and x.shape[0] == 0:
            # figure out how many fitting parameters this net has
            Pseg = sum(p.numel() for _, p in self.model.named_parameters())
            # return a minimal cache with the required keys
            return {
                "SegmentedModel": False,
                "x": x,
                "y": y,
                "y_sigma": y_sigma,
                "f": None, "r": None,
                "S": 1,            # non-segmented, so 1 block
                "Pseg": Pseg,      # total number of parameters
                "O": 1             # pretend one output dim
            }

        # 2) real batch: move to correct device/dtype **and enable grad now**
        try:
            param = next(self.model.parameters())
            dev, dt = param.device, param.dtype
        except StopIteration:
            # Parameter-free modules are valid (e.g., fixed analytic decoder blocks).
            dev, dt = x.device, x.dtype

        x = x.to(device=dev, dtype=dt)
        y = y.to(device=dev, dtype=dt)
        y_sigma = None if y_sigma is None else torch.as_tensor(y_sigma, device=dev, dtype=dt)
        if not x.requires_grad:
            # do this once, outside any functorch transform
            x = x.detach()                # make it a new leaf
            x.requires_grad_(True)

        # 3) normal forward + residual
        with torch.set_grad_enabled(True):
            f = self.model(x)
            r = y - f
            Pseg = sum(p.numel() for _, p in self.model.named_parameters())

        return {
            "SegmentedModel": False,
            "x": x, "y": y,
            "f": f, "r": r,
            "S": 1,
            "Pseg": Pseg,
            "O": r.shape[-1] if r is not None else 1
        }

    def residuals(self, cache, *_ , track_grad=False):  # used by make_operator
        r = cache["r"]
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        x, y, *_ = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def grad(self, cache, out_dim=None, allow_unused=False):
        # Delegate to the core's analytic input-Jacobian when it provides one.
        # The core convention is grad(x) -> [B, O, K].
        if self._core_has_grad:
            x = cache['x'] if isinstance(cache, dict) else cache
            J = self.model.grad(x)
            if out_dim is not None:
                return J[:, out_dim, :]
            return J

        x = cache['x']
        # Outside vmap this is a no-op; inside vmap we never execute it
        if not x.requires_grad:
            x = x.detach().clone().requires_grad_(True)

        # local context - guarantees that autograd is on even if the caller is inside torch.no_grad()
        with torch.set_grad_enabled(True):
            if out_dim is not None:                       # one column
                g = torch.autograd.grad(
                    self.model(x)[..., out_dim].sum(), x, allow_unused=True
                )[0]
                # Handle constant outputs (no gradient path to x)
                if g is None:
                    g = torch.zeros_like(x)
                return g                                  # (B, I)

            # all outputs
            y = self.model(x)                             # (B, O)
            J_cols = []
            for k in range(y.shape[-1]):
                g = torch.autograd.grad(
                    y[..., k].sum(), x, retain_graph=True, allow_unused=True
                )[0]
                if g is None:
                    g = torch.zeros_like(x)
                J_cols.append(g)
            return torch.stack(J_cols, dim=1)             # (B, O, I)

    def grad_grad(self, cache, out_dim=None, allow_unused=False):
        """Return input Hessians ∂²f/∂x² as ``[B, O, I, I]``.

        Accepts either a cache dict with key 'x' or a raw x tensor.
        This is only used for small leaf models, so a simple nested
        autograd approach is fine.
        """
        # Delegate to the core's analytic input-Hessian when it provides one.
        # The core convention is grad_grad(x) -> [B, O, K, K].
        if self._core_has_grad_grad:
            x = cache["x"] if isinstance(cache, dict) else cache
            H = self.model.grad_grad(x)
            if out_dim is None:
                return H
            return H[:, out_dim:out_dim + 1, :, :]

        # Accept either cache dict or raw x tensor
        if isinstance(cache, dict):
            x = cache["x"]
        else:
            x = cache

        # Work on a fresh leaf with grad enabled
        x = x.detach().clone().requires_grad_(True)

        with torch.set_grad_enabled(True):
            y = self.model(x)          # (B, O) or (B,)
            if y.dim() == 1:
                y = y.unsqueeze(-1)    # (B, 1)

            B, O_tot = y.shape
            # Which outputs do we differentiate?
            if out_dim is None:
                out_indices = range(O_tot)
            else:
                out_indices = [int(out_dim)]

            I = x.shape[-1]           # input dimension
            H = x.new_zeros(B, len(out_indices), I, I)

            for oi, o in enumerate(out_indices):
                # First derivative wrt x: shape (B, I)
                g = torch.autograd.grad(
                    y[:, o].sum(), x, create_graph=True, allow_unused=True
                )[0]
                # Handle constant outputs (no gradient path to x)
                if g is None:
                    # Output is constant w.r.t. x, so Hessian row is all zeros.
                    # Skip the second-derivative loop (H is already zeros).
                    continue
                if not g.requires_grad:
                    # The output is affine in x.  Autograd correctly returns
                    # a constant first derivative with no grad_fn; the Hessian
                    # is structurally zero, already represented by H.
                    continue

                # Second derivative by differentiating each component g[:, j]
                for j in range(I):
                    gj = g[:, j]                  # (B,)
                    g2 = torch.autograd.grad(
                        gj.sum(), x, retain_graph=True, allow_unused=True
                    )[0]                          # (B, I)
                    if g2 is None:
                        g2 = torch.zeros(B, I, dtype=x.dtype, device=x.device)
                    H[:, oi, j, :] = g2

        # For out_dim=None we return [B, O_tot, I, I]
        # For out_dim!=None the caller usually expects a 4D tensor as well.
        if out_dim is None:
            return H
        else:
            return H[:, :1, :, :]    # keep 4D shape [B,1,I,I] for consistency

    def jvp(self, cache, v, out_dim=None, **kw):
        """   J · v   """
        x, y  = cache["x"], cache["y"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        # current parameters (frozen leaf tensors)
        p_base = {k: p.detach() for k, p in self.model.named_parameters()}

        # tangent PyTree that mirrors p_base
        vec_leaf = self._vec_to_tree(v.flatten(), self._param_tup)
        p_tan    = {k: t for (k, _), t in zip(self.model.named_parameters(), vec_leaf)}

        # residuals as functional_call, returns 1-D
        def res_flat(pars):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        _, jv = torch.func.jvp(res_flat, (p_base,), (p_tan,))
        return jv          # already flat.

    def vjp(self, cache, w, out_dim=None, **kw):
        """   Jᵀ · w   """

        x, y  = cache["x"], cache["y"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        p_base = {k: p.detach() for k, p in self.model.named_parameters()}

        def res_flat(pars):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        _, vjp_fn = torch.func.vjp(res_flat, p_base)
        grad_tree = vjp_fn(w.reshape(-1))[0]      # dict -> grads

        grad_vec = self._tree_to_vec(
            [grad_tree[k] for k, _ in self.model.named_parameters()]
        )
        return grad_vec.unsqueeze(0)             # [1, P]

    def dense(self, cache, out_dim=None):
        """Returns (1, P, P) Gauss-Newton matrix"""
        x, y  = cache["x"], cache["y"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}
        p_base = {k: p.detach() for k, p in self.model.named_parameters()}

        def res_flat(pars):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        r0 = res_flat(p_base)
        R = int(r0.numel())
        param_items = list(self.model.named_parameters())
        param_sizes = [int(p.numel()) for _, p in param_items]
        cum_sizes = [0]
        for n in param_sizes:
            cum_sizes.append(cum_sizes[-1] + n)
        P = int(cum_sizes[-1])

        if P == 0:
            H = r0.new_zeros(0, 0)
            return H.unsqueeze(0)

        if P <= R:
            flat0 = torch.cat([p.reshape(-1) for _, p in param_items])
            cols = []
            for j in range(P):
                tangent_flat = torch.zeros_like(flat0)
                tangent_flat[j] = 1
                tangent = {
                    key: tangent_flat[cum_sizes[i]:cum_sizes[i + 1]].view_as(param)
                    for i, (key, param) in enumerate(param_items)
                }
                _, jv = torch.func.jvp(res_flat, (p_base,), (tangent,))
                cols.append(jv.reshape(R))
            J = torch.stack(cols, dim=1) if cols else r0.new_zeros(R, 0)
        else:
            J_cols = torch.func.jacrev(res_flat)(p_base)
            cols = [J_cols[k].reshape(R, -1) for k, _ in param_items]
            J = torch.cat(cols, dim=1) if cols else r0.new_zeros(R, 0)
        H      = J.T @ J                           # (P,P)
        return H.unsqueeze(0)                      # (1,P,P)

    def blocks(self, *_, **__):
        # Emit provider‑local maps; the registry lifts them via provider_offset.
        dev = (self._param_tup[0].device if self._P_total else torch.device('cpu'))
        P = int(self._P_total)
        g = torch.arange(P, device=dev, dtype=torch.long)
        d = torch.full((P,), -1, device=dev, dtype=torch.long)  # unknown separability
        yield dict(
            segments=None,
            global_map=g,          # identity in provider space
            analytic_map=g,        # same for autograd (no segmented packing)
            dimension_map=d,       # tensor, as required by ResidualsModule
            weight=1.0,
            owner=id(self),
        )


class VectorizedAutogradAdaptor(AutogradAdaptor):
    """AutogradAdaptor that assembles ``JᵀJ`` with a *vectorized* functorch
    Jacobian instead of a Python column loop.

    The base :class:`AutogradAdaptor.dense` builds the Gauss-Newton matrix one
    column at a time — a Python ``for`` loop of ``P`` separate
    ``torch.func.jvp`` calls, each of which re-traces the forward pass.  This
    subclass vmaps that *same* forward-mode sweep with ``torch.func.jacfwd``
    when ``P ≤ R`` (and ``jacrev`` when ``P > R``).  The result is
    bit-identical (``relerr = 0`` verified against the loop) but 3–5× faster on
    CPU because the forward trace is amortised across all parameter columns.
    It is the strongest *honest* autograd baseline for speed comparisons — no
    reviewer can call the column loop a handicap.

    ``torch.compile`` is deliberately **not** offered.  On this
    functorch-Jacobian workload it is not production-viable: the forward-mode
    transform (``jacfwd``) is silently miscompiled to an **all-zeros** ``J``
    with no warning (verified: ``|J| = 0`` vs eager ``|J| = 4.03e3``), and the
    reverse-mode transform (``jacrev``) either raises Inductor's
    ``Cannot access storage of TensorWrapper`` or, when it does compile, is
    slower than eager ``jacfwd``.  Eager vectorization is therefore both the
    fastest *correct* option and the safe one.

    Parameters
    ----------
    net : torch.nn.Module
        The network to differentiate, exactly as for :class:`AutogradAdaptor`.
    jac_mode : {"auto", "jacfwd", "jacrev"}
        Which functorch transform assembles the Jacobian.  ``"auto"`` (default)
        picks forward-mode when ``P ≤ R`` and reverse-mode otherwise — the
        cost-optimal choice.
    """

    def __init__(self, net: torch.nn.Module, *, jac_mode: str = "auto"):
        super().__init__(net)
        if jac_mode not in ("auto", "jacfwd", "jacrev"):
            raise ValueError(
                f"jac_mode must be 'auto', 'jacfwd' or 'jacrev', got {jac_mode!r}"
            )
        self._jac_mode = jac_mode

    def _res_flat_factory(self, out_dim):
        """Return ``res_flat(pars, x, y)`` closing only over fixed buffers."""
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        def res_flat(pars, x, y):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        return res_flat

    def dense(self, cache, out_dim=None):
        """Return the ``(1, P, P)`` Gauss-Newton matrix via a vectorized Jacobian."""
        x, y = cache["x"], cache["y"]
        p_base = {k: p.detach() for k, p in self.model.named_parameters()}
        param_items = list(self.model.named_parameters())

        res_flat = self._res_flat_factory(out_dim)
        r0 = res_flat(p_base, x, y)
        R = int(r0.numel())
        P = sum(int(p.numel()) for _, p in param_items)
        if P == 0:
            return r0.new_zeros(0, 0).unsqueeze(0)

        keys = [k for k, _ in param_items]
        forward_mode = (self._jac_mode == "jacfwd") or (
            self._jac_mode == "auto" and P <= R
        )
        transform = torch.func.jacfwd if forward_mode else torch.func.jacrev
        Jd = transform(res_flat)(p_base, x, y)
        cols = [Jd[k].reshape(R, -1) for k in keys]
        J = torch.cat(cols, dim=1) if cols else r0.new_zeros(R, 0)

        H = J.T @ J
        return H.unsqueeze(0)


class ColinearityAvoidance(torch.nn.Module):
    """
    Adds residuals

        r_ij = √λ · (|cosθ_{ij}| - τ)

    for every pair of *segments* (i,j) that belong to the **same output
    channel** and whose cosine similarity exceeds the threshold ``τ``.

    Parameters
    ----------
    seg_adaptor : SegmentedAdaptor
        The adaptor whose K-pieces we want to keep angularly separated.
    lam_colin   : float
        Weight λ - set small (e.g. 1e-4 … 1e-2).
    tau         : float
        Similarity threshold τ (e.g. 0.90).  Only pairs with
        |cosθ| > τ receive a residual.
    """

    # ------------- construction --------------------------------------
    def __init__(self,
                 seg_adaptor,            # a SegmentedAdaptor instance
                 lam_colin: float = 1e-4,
                 tau: float = 0.90):
        super().__init__()
        self.A = seg_adaptor
        self.base_model   = seg_adaptor.base_model      # convenience
        self.device       = seg_adaptor._device
        self.dtype        = seg_adaptor.base_model.dtype

        self.lam_sqrt = float(math.sqrt(lam_colin))
        self.tau      = float(tau)
        self.eps      = 1.0e-12

        # --------------------------------------------------------------
        #  Build once – which parameter indices in the *global* OSTP
        #  vector belong to each K-piece?
        # --------------------------------------------------------------
        K_idxs_flat = []         # list[list[int]] with flattened index lists
        ana_map     = []         # concatenated analytic_map for *all* K params
        offset      = provider_offset[id(seg_adaptor)]

        for seg in range(self.base_model.num_segments):
            k_tensor = self.base_model.K_pieces[seg]     # tensor shape (O, Nx, W)
            idxs_seg = torch.arange(k_tensor.numel(),
                                    device=self.device) + len(ana_map)
            K_idxs_flat.append(idxs_seg)
            ana_map.extend(range(offset, offset + k_tensor.numel()))
            offset += k_tensor.numel()

        self._K_idxs_flat = K_idxs_flat                 # still list[Tensor]
        self.analytic_map = torch.tensor(ana_map, dtype=torch.long,
                                         device=self.device)
        # Optimiser bookkeeping
        self.global_map    = self.analytic_map
        self.dimension_map = torch.full_like(self.analytic_map, -1)  # -> affects all outputs

    # -------------------   LAProvider API   --------------------------
    def num_parameters(self) -> int:
        return self.analytic_map.numel()

    # no block splitting – whole provider is one block
    def blocks(self, *a, **k):
        yield dict(
            segments      = None,
            global_map    = self.global_map,
            analytic_map  = self.analytic_map,
            dimension_map = self.dimension_map,
            weight        = 1.0
        )

    def pre_block_hook(self, *a, **k):
        # parameters are always active – nothing to do
        return

    # -------------------   cache build   -----------------------------
    def build_cache(self, data_unused: Tuple[None, None], **kw):
        # Flatten every K-piece once
        K_flat  = [k.flatten() for k in self.base_model.K_pieces]
        K_norm  = [k.norm()+self.eps for k in K_flat]

        bad_pairs = []            # (seg_i, seg_j, cos, sign)
        for i in range(len(K_flat)):
            for j in range(i+1, len(K_flat)):
                cos_ij = (K_flat[i] @ K_flat[j]) / (K_norm[i]*K_norm[j])
                if abs(cos_ij) > self.tau:
                    bad_pairs.append((i, j, cos_ij))

        return dict(
            K_flat   = K_flat,
            K_norm   = K_norm,
            bad      = bad_pairs,
            O        = len(bad_pairs)          # #residuals
        )

    # -------------------   residuals   -------------------------------
    def residuals(self, cache, batch_unused=None, track_grad=False):
        if cache['O'] == 0:
            return torch.empty(0, dtype=self.dtype, device=self.device)
        r = [self.lam_sqrt*(abs(c)-self.tau) for _,_,c in cache['bad']]
        t = torch.stack(r)
        return t if track_grad else t.detach()

    residuals_lm = residuals          # identical signature for explicit JTJ

    # -------------------   Jacobian-vector products   ----------------
    def vjp(self, cache, w_row, out_dim=None):
        """
        LM always calls vjp with a weight row `w_row` that is 1.
        We therefore return the *full* gradient row for residual ``out_dim``.
        """
        seg_i, seg_j, c = cache['bad'][out_dim]
        k1, k2 = cache['K_flat'][seg_i], cache['K_flat'][seg_j]
        n1, n2 = cache['K_norm'][seg_i], cache['K_norm'][seg_j]

        # analytic ∂r/∂k
        g1 = (k2*n1 - c*k1) / (n1**3 * n2)
        g2 = (k1*n2 - c*k2) / (n2**3 * n1)
        g  = torch.cat([g1, g2]) * self.lam_sqrt          # (len(k1)+len(k2),)

        return g

    # jvp not needed by LM; provide stub
    def jvp(self, *a, **k):
        raise NotImplementedError("not required for LM path")

    # diagonal / dense Hessian not required – let optimiser fall back
    def diag (self, *a, **k):  raise NotImplementedError
    def dense(self, *a, **k):  raise NotImplementedError

# ----------------------------------------------------------------------
#  Utilities for heteroskedastic residual weighting and whitening (not yet incorporated into the system)
# ----------------------------------------------------------------------
def _row_whitener_from_cache(cache):
    C = cache.get("y_cov", None)
    if C is None: return None
    L = torch.linalg.cholesky(torch.linalg.inv(C))  # L^T L = Σ^{-1}
    cache["row_whitener"] = L
    return L

def apply_residual_whitener(Y, cache):
    L = cache.get("row_whitener", None) or _row_whitener_from_cache(cache)
    if L is None: return Y
    return (L @ Y.unsqueeze(-1)).squeeze(-1)  # [B,O,O]@[B,O,1] -> [B,O]

# Errors-in-variables (x-uncertainty) is implemented in eiv_adaptor.py
# (ErrorsInVariablesAdaptor). Eliminating the per-point latent input error δx with
# prior Σₓ from the joint (θ, δx) Gauss-Newton step is exactly equivalent (Woodbury)
# to reweighting the residual by the effective covariance Σ_eff = Σ_y + J_x Σₓ J_xᵀ,
# recomputed each linearization; the adaptor injects that weight via
# cache['target_sigma'] (no optimizer changes), and recover_delta_x() returns δx.
#
# The literal block route is an equivalent alternative, retained for reference:
# append residuals r_x = Σₓ^{-1/2} δx, linearize r ≈ y − f(x,θ) − J_x δx − J_θ h, and
# pass a lin_mask so SchurJTJ eliminates δx from [h; δx] (SchurJTJ and
# recover_full_step already handle the RHS bookkeeping).
