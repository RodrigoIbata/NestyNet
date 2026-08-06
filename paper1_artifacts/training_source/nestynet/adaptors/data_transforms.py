# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# region imports
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor

import nestynet

# Make the wrapper pass ResidualsModule's type check
try:
    # canonical location in your tree
    from nestynet.optimizer.gauss_newton_ops import LAProvider
except Exception:
    # fallback if LAProvider is re-exported elsewhere
    from nestynet.adaptors.stacking_adaptors import LAProvider  # type: ignore
# endregion imports

# ---------------------------------------------------------------------------
# region Elementwise transforms (t, t', t''): log and asinh
# ---------------------------------------------------------------------------

class _ElementwiseTransform:
    """Minimal protocol for elementwise scalar transforms used on targets/predictions."""
    name: str
    def __call__(self, z: Tensor) -> Tensor: raise NotImplementedError
    def d1(self, z: Tensor) -> Tensor:      raise NotImplementedError
    def d2(self, z: Tensor) -> Tensor:      raise NotImplementedError

class LogTransform(_ElementwiseTransform):
    """
    t(z) = log(z)   ;   t'(z) = 1/z   ;   t''(z) = -1/z^2
    Only valid for z > 0.  We allow a tiny clamp at runtime for numerical safety.
    """
    def __init__(self, eps: float = 1e-12):
        self.eps  = float(eps)
        self.name = "log"

    def _clamp(self, z: Tensor) -> Tensor:
        # Gentle, data-scaled clamp: max(z, eps * median_pos) to avoid -inf when batching
        med = torch.median(z[z > 0]) if torch.any(z > 0) else torch.tensor(1.0, device=z.device, dtype=z.dtype)
        floor = max(self.eps, float(med.detach().item()) * self.eps)
        return torch.clamp(z, min=z.new_tensor(floor))

    def __call__(self, z: Tensor) -> Tensor: return torch.log(self._clamp(z))
    def d1(self, z: Tensor) -> Tensor:
        zc = self._clamp(z)
        return 1.0 / zc
    def d2(self, z: Tensor) -> Tensor:
        zc = self._clamp(z)
        return -1.0 / (zc * zc)

class AsinhTransform(_ElementwiseTransform):
    """
    t(z) = asinh(z/τ)               (a signed 'bi-log'); well-behaved through zero
    t'(z) = 1 / sqrt(z^2 + τ^2)
    t''(z) = - z / (z^2 + τ^2)^(3/2)
    """
    def __init__(self, tau: float):
        assert tau > 0.0
        self.tau  = float(tau)
        self.name = f"asinh(tau={tau:g})"

    def __call__(self, z: Tensor) -> Tensor:
        return torch.asinh(z / self.tau)

    def d1(self, z: Tensor) -> Tensor:
        # 1 / (tau * sqrt(1 + (z/tau)^2)) == 1 / sqrt(z^2 + tau^2)
        return 1.0 / torch.sqrt(z*z + (z.new_tensor(self.tau) ** 2))

    def d2(self, z: Tensor) -> Tensor:
        denom = torch.sqrt(z*z + (z.new_tensor(self.tau) ** 2)) ** 3
        return - z / denom

class IdentityTransform(_ElementwiseTransform):
    def __init__(self): self.name = "identity"
    def __call__(self, z: Tensor) -> Tensor: return z
    def d1(self, z: Tensor) -> Tensor: return torch.ones_like(z)
    def d2(self, z: Tensor) -> Tensor: return torch.zeros_like(z)
# endregion Elementwise transforms

# ---------------------------------------------------------------------------
# region TransformedTargetAdaptor: chain-rule correct wrapper for GN/LM
# ---------------------------------------------------------------------------
class TransformedTargetAdaptor(torch.nn.Module, LAProvider):
    """
    Wrap any LAProvider-like module that exposes residual operators for r = y - f.
    This adaptor optimizes in a transformed target space:
        r_t(x,θ) = t(y) - t(f(x,θ))

    and rescales all Jacobian products by t'(f) so that GN/LM remains exact for the
    transformed residuals.

    Notes
    -----
    * Parameterization, blocks, and base models are *unchanged*.
    * PDE/BC residual modules should continue to operate in linear space. Use this
      adaptor only on the *data-fit* provider.
    """
    def __init__(
        self,
        base: torch.nn.Module,                  # residual-oriented provider (SegmentedAdaptor, DualSegmentedAdaptor)
        transform: _ElementwiseTransform,       # LogTransform or AsinhTransform
        *,
        apply_bias_correction: bool = False,    # subtract 0.5 * t''(.) * sigma^2 from transformed targets
        bias_ref: str = "data",                 # "data" or "pred" for the 2nd-order correction reference
        detach_tprime: bool = True,             # multiply J by t'(f.detach()) to avoid higher-order grads
        preserve_owner: bool = True,            # keep child's block owner so predictive LM sees the same provider
        fast_when_identity: bool = True,        # use child's analytic path if transform is identity
        # advertise_primary: bool = True          # if False, never claim base ownership in ParamRegistry
    ):
        super().__init__()
        # Store the wrapped residual-oriented adaptor; avoid "base" to prevent
        # confusion with forward-map base models inside SegmentedAdaptor.
        self.provider = base
        self.transform = transform
        self.apply_bias_correction = bool(apply_bias_correction)
        self.bias_ref = str(bias_ref)
        self.detach_tprime = bool(detach_tprime)
        self.preserve_owner = bool(preserve_owner)
        self.fast_when_identity = bool(fast_when_identity)

        # ResidualsModule uses this flag to decide iteration over a dataloader
        self.uses_dataloader = True

        # Must be a residual-oriented LAProvider (e.g., SegmentedAdaptor/DualSegmentedAdaptor)
        for need in ("jvp", "vjp", "jacobian"):
            if not hasattr(self.provider, need) or not callable(getattr(self.provider, need)):
                raise TypeError("TransformedTargetAdaptor expects a residual-oriented adaptor (SegmentedAdaptor or DualSegmentedAdaptor).")

    # Back-compat alias (read-only) for any external code that still looks for .base
    @property
    def base(self): return self.provider

    # ---- parameter façade ---------------------------------------------------
    def num_parameters(self) -> int: return self.provider.num_parameters()

    def named_parameters(self, *a, **k):
        yield from self.provider.named_parameters(*a, **k)

    def named_buffers(self, *a, **k):
        yield from self.provider.named_buffers(*a, **k)

    # ---- discovery passthroughs for param_refresh.py --------------------------
    @property
    def model(self):
        return self.provider

    @property
    def base_model(self):
        """Expose the wrapped provider's parameter-ordering metadata."""
        return getattr(self.provider, "base_model", None)

    def _provider_ostp_to_tsop(self, v_provider: Tensor) -> Tensor:
        mapper = getattr(self.provider, "_provider_ostp_to_tsop", None)
        return mapper(v_provider) if callable(mapper) else v_provider

    def _tsop_to_provider_ostp(self, v_tsop: Tensor) -> Tensor:
        mapper = getattr(self.provider, "_tsop_to_provider_ostp", None)
        return mapper(v_tsop) if callable(mapper) else v_tsop

    # keep blocks identical except for owner id (so the solver can attribute ops to us)
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        for blk in self.provider.blocks(block_size=block_size, shuffle=shuffle):
            if self.preserve_owner:
                yield blk
            else:
                b = dict(blk); b["owner"] = id(self); yield b

    def pre_block(self, p_vec: Tensor, **kw): self.provider.pre_block(p_vec, **kw)

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)

    # ---- forward and cache --------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        # Transformed forward (for convenience / plotting)
        f = self.provider(x)
        return self.transform(f)

    @staticmethod
    def _leaf_cache(c: Dict[str, Any]) -> Dict[str, Any]:
        """Walk through wrapper layers (e.g., InputTransformAdaptor) until we find a dict with 'f'."""
        d = c; hops = 0
        while isinstance(d, dict) and ('f' not in d) and ('provider' in d) and hops < 6:
            d = d['provider']; hops += 1
        return d

    def _pack_cache(
        self,
        base_cache: Dict[str, Any],
        y_lin: Tensor,
        y_sigma: Optional[Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Take the child's cache and attach transformed y, transformed f, and all
        pieces needed by JVP/VJP scaling.
        """
        leaf   = self._leaf_cache(base_cache)
        if "f" not in leaf:
            raise KeyError("TransformedTargetAdaptor: could not find 'f' in provider cache chain.")
        f_lin  = leaf["f"]                                # (B,O)
        tf     = self.transform(f_lin)                    # t(f)
        ty     = self.transform(y_lin)                    # t(y)

        # choose reference for optional 2nd-order bias correction
        if self.apply_bias_correction and y_sigma is not None:
            if self.bias_ref == "pred":
                ref = f_lin
            else:
                ref = y_lin
            ty = ty - 0.5 * self.transform.d2(ref) * (y_sigma ** 2)

        # sample weights propagation if available
        sample_weights = leaf.get("sample_weights", None)
        target_sigma   = leaf.get("target_sigma",   y_sigma)
        if target_sigma is not None:
            # Var[t(y)] ≈ (t'(y_ref))^2 Var[y]
            ref = y_lin
            tp_ref = self.transform.d1(ref).abs()
            sigma_t = tp_ref * target_sigma
            # clamp for numerical safety
            eps = torch.finfo(sigma_t.dtype).eps
            sigma_t = sigma_t.clamp_min(eps)
            sample_weights = (1.0 / (sigma_t * sigma_t)).contiguous()

        # Store t'(f): detach by default (we scale Jacobians; no need for higher-order grads)
        tprime_f = self.transform.d1(f_lin)
        if self.detach_tprime:
            tprime_f = tprime_f.detach()

        cache = dict(provider=base_cache)
        cache.update(
            x = base_cache["x"],
            y = ty.contiguous(),                 # transformed target
            y_raw = y_lin.detach() if not y_lin.requires_grad else y_lin,  # original target (for lin-space metrics)
            f = tf.contiguous(),                 # transformed model output
            # Help eval helpers that expect linear predictions:
            # ResidualsModule.eval_batch() probes cache['y_hat'] and otherwise calls
            # provider.forward(x). Expose linear-space ŷ here so users get y - ŷ in
            # original units when they just want a quick batch eval.
            y_hat = f_lin.detach() if not f_lin.requires_grad else f_lin,
            O = int(base_cache.get("O", tf.shape[1] if tf.ndim == 2 else 1)),
            S = base_cache.get("S", 1),
            Pseg = base_cache.get("Pseg", self.num_parameters()),
            SegmentedModel = base_cache.get("SegmentedModel", False),

            # scalings & book-keeping
            _f_lin = f_lin,                      # original model output f
            _tprime_f = tprime_f,                # t'(f)
            target_sigma = sigma_t if target_sigma is not None else None,
            sample_weights = sample_weights if sample_weights is not None else None,
            _transform_name = self.transform.name,
        )
        return cache

    def build_cache(self, data, **kw) -> Dict[str, Any]:
        """
        Accepts (x, y) or (x, y, y_sigma). Forwards kwargs (e.g., 'segments')
        to the base provider.
        """
        if not isinstance(data, (tuple, list)):
            raise TypeError("data must be (x,y) or (x,y,y_sigma)")
        if len(data) == 2:
            x, y = data; y_sigma = None
        elif len(data) >= 3:
            x, y, y_sigma = data[0], data[1], data[2]
        else:
            raise ValueError("data must be (x,y) or (x,y,y_sigma)")

        base_cache = self.provider.build_cache((x, y), **kw)
        return self._pack_cache(base_cache, y_lin=y, y_sigma=y_sigma)

    # ---- residuals (transformed) -------------------------------------------
    def residuals(self, cache, data=None, *, track_grad: bool = False):
        if data is None:
            y_t = cache["y"]; f_t = cache["f"]
            return (y_t - f_t) if track_grad else (y_t - f_t).detach()

        # recompute on provided data (rare)
        if len(data) == 2:
            x, y = data; y_sigma = None
        else:
            x, y, y_sigma = data[0], data[1], data[2]
        with torch.set_grad_enabled(track_grad):
            base_cache = self.provider.build_cache((x, y))
            packed = self._pack_cache(base_cache, y_lin=y, y_sigma=y_sigma)
            return (packed["y"] - packed["f"])

    def residuals_lm(self, _p, model_fn, data, *, track_grad: bool = False):
        """
        LM trial: model_fn(x) returns the provider's forward.
        Here, provider == TransformedTargetAdaptor ⇒ model_fn(x) = t(f(x̃)).
        We must NOT apply `transform` again to that output.
        """
        if len(data) == 2:
            x, y = data; y_sigma = None
        else:
            x, y, y_sigma = data[0], data[1], data[2]
        with torch.set_grad_enabled(track_grad):
            f_t = model_fn(x)            # already transformed prediction
            y_t = self.transform(y)      # transform targets
            if self.apply_bias_correction and y_sigma is not None and self.bias_ref == "data":
                y_t = y_t - 0.5 * self.transform.d2(y) * (y_sigma ** 2)
            r = y_t - f_t
        return r if track_grad else r.detach()

    # ---- GN/LM operators (residual semantics) ------------------------------
    def jvp(self, cache, v: Tensor, out_dim=None) -> Tensor:
        """
        For r_t = t(y) - t(f):  J_{r_t}·v = -(t'(f) * (J_f·v))
        base.jvp already returns -(J_f·v)  -> multiply by t'(f).
        """
        j = self.provider.jvp(cache['provider'], v, out_dim)    # (B,) if out_dim is not None, else (B,O)
        tp = cache["_tprime_f"]                          # (B,O)
        if out_dim is None:
            # elementwise scale per output
            return tp * j                                # (B,O)
        else:
            # single output slice -> scale with the matching column to avoid (B,B) broadcasting
            tp_vec = tp[:, int(out_dim)].reshape(-1)     # (B,)
            j_vec  = j.reshape(-1)                       # (B,)
            return tp_vec * j_vec                        # (B,)

    def vjp(self, cache, w: Tensor, out_dim=None) -> Tensor:
        """
        J_{r_t}^T w = - J_f^T (t'(f) * w)
        """
        tp = cache["_tprime_f"]                              # (B,O)
        if out_dim is None:
            w = w.reshape(w.shape[0], -1)                    # (B,O)
            return self.provider.vjp(cache['provider'], tp * w, out_dim)
        else:
            # single output slice expects a length‑B vector
            w_vec = w.reshape(-1)                            # (B,)
            tp_vec = tp[:, int(out_dim)].reshape(-1)         # (B,)
            return self.provider.vjp(cache['provider'], tp_vec * w_vec, out_dim)

    def analytic_vjp_from_cache(self, cache, v, out_dim=None): return - self.vjp(cache, v, out_dim)
    def analytic_jvp_from_cache(self, cache, v, out_dim=None): return - self.jvp(cache, v, out_dim)

    # ---------- pass-through linear refinement (safe when t ≡ identity) ----------
    def linear_refinement(self, residual_modules, device, lam_LM, *args, **kw):
        """
        Cases:
          1) t = identity  -> delegate to child (original behaviour).
          2) t = log and provider has OutputLinkAdaptor(exp) underneath:
               refine in u-space by using ỹ = log(y) and σ̃ ≈ |t'(y)| σ.
          else: skip.
        """
        # (1) identity -> unchanged
        if isinstance(self.transform, IdentityTransform):
            lf = getattr(self.provider, "linear_refinement", None)
            return lf(residual_modules, device, lam_LM, *args, **kw) if callable(lf) else (None, None)

        # Helper: walk down to find an OutputLinkAdaptor(ExpLink)
        def _find_exp_link(node):
            cur = node
            while hasattr(cur, "provider"):
                # late import safety: class is defined below at runtime
                try:
                    if isinstance(cur, OutputLinkAdaptor) and isinstance(cur.link, ExpLink):
                        return cur
                except NameError:
                    pass
                cur = cur.provider
            return None

        # (2) exact transformed refinement for log–exp pairing
        exp_link = _find_exp_link(self.provider)
        if isinstance(self.transform, LogTransform) and (exp_link is not None):
            # We want to refine the provider *below* the exp-link, in u-space.
            target_provider = exp_link.provider

            class _RMProxyYLog:
                def __init__(self, rm, transform):
                    self._rm = rm; self._t = transform; self.dataloader = rm.dataloader
                def get_data_batch(self, batch, dev):
                    out = self._rm.get_data_batch(batch, dev)
                    if len(out) == 2:
                        x, y = out
                        return x, self._t(y)
                    else:
                        x, y, y_sigma = out
                        ty = self._t(y)
                        if y_sigma is None:
                            return x, ty, None
                        # propagate σ via delta-method: σ_t ≈ |t'(y)| σ
                        tp = self._t.d1(y).abs()
                        sig_t = (tp * y_sigma).clamp_min(torch.finfo(ty.dtype).eps)
                        return x, ty, sig_t

            proxied = [_RMProxyYLog(rm, self.transform) for rm in residual_modules]
            lf = getattr(target_provider, "linear_refinement", None)
            return lf(proxied, device, lam_LM, *args, **kw) if callable(lf) else (None, None)

        # other transforms: leave to GN / skip by default
        return (None, None)

    # ---------- original-space diagnostics (do not affect LM) ----------
    @staticmethod
    def _leaf_cache(c: Dict[str, Any]) -> Dict[str, Any]:
        d = c; hops = 0
        while isinstance(d, dict) and ('f' not in d) and ('provider' in d) and hops < 6:
            d = d['provider']; hops += 1
        return d

    @torch.no_grad()
    def chisq_original_from_cache(self, cache):
        """
        Exact χ² in original space:
          χ² = Σ (y - f)^2 / σ^2  if σ is present; otherwise SSE.
        Returns (chi_sum, weight_sum). Caller can form chi_sum/weight_sum.
        """
        leaf = self._leaf_cache(cache['provider'])
        y = cache.get('y_raw', None)
        f = cache.get('y_hat', None)
        if (y is None) or (f is None): return None, None
        r = (y - f)
        sig = leaf.get('y_sigma', None)
        if torch.is_tensor(sig):
            s = sig
            if s.ndim >= 3: s = torch.sqrt((s*s).mean(dim=tuple(range(2, s.ndim))))
            eps = torch.finfo(s.dtype).eps
            w = 1.0 / (s.clamp_min(eps)**2)
            return (w * (r*r)).sum().item(), w.sum().item()
        return (r*r).sum().item(), float(r.numel())

    @torch.no_grad()
    def chisq_original_delta_from_cache(self, cache):
        """
        Delta-method approximation using transformed residuals r_t:
          r_lin ≈ r_t / t'(f).
        If σ is known we use 1/σ^2 as weights; else unweighted.
        """
        rt = (cache['y'] - cache['f'])
        tp = cache['_tprime_f'].detach()
        leaf = self._leaf_cache(cache['provider'])
        sig  = leaf.get('y_sigma', None)
        if torch.is_tensor(sig):
            wlin = sig
            if wlin.ndim >= 3:
                wlin = torch.sqrt((wlin*wlin).mean(dim=tuple(range(2, wlin.ndim))))
            eps = torch.finfo(wlin.dtype).eps
            wlin = 1.0 / (wlin.clamp_min(eps)**2)
            scale = wlin / (tp*tp)
            return (scale * (rt*rt)).sum().item(), wlin.sum().item()
        return ((rt*rt) / (tp*tp)).sum().item(), float(rt.numel())

    # ---------- optional input-derivative reporting (delegates/fallback) ----------
    @torch.no_grad()
    def grad(self, cache_or_x, out_dim: Optional[int]=None):
        # TTA does not alter x->f; delegate if available
        if hasattr(self.provider, "grad"):
            if isinstance(cache_or_x, dict): return self.provider.grad(cache_or_x['provider'], out_dim)
            return self.provider.grad(cache_or_x, out_dim)
        # fallback: autograd on provider.forward
        x = cache_or_x['x'] if isinstance(cache_or_x, dict) else cache_or_x
        x = x.detach().requires_grad_(True)
        f = self.provider(x)
        if f.dim()==1: f=f.unsqueeze(1)
        O = f.shape[1]
        outs = [int(out_dim)] if out_dim is not None else list(range(O))
        G = []
        for k,o in enumerate(outs):
            g = torch.autograd.grad(f[:, o].sum(), x, retain_graph=(k < len(outs)-1))[0]
            G.append(g.unsqueeze(1))
        return torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)

    def grad_grad(self, cache_or_x, out_dim: Optional[int]=None):
        if hasattr(self.provider, "grad_grad"):
            if isinstance(cache_or_x, dict): return self.provider.grad_grad(cache_or_x['provider'], out_dim)
            return self.provider.grad_grad(cache_or_x, out_dim)
        # fallback: Hessian via autograd
        x = cache_or_x['x'] if isinstance(cache_or_x, dict) else cache_or_x
        x = x.detach().requires_grad_(True)
        f = self.provider(x)
        if f.dim()==1: f=f.unsqueeze(1)
        O = f.shape[1]; outs = [int(out_dim)] if out_dim is not None else list(range(O))
        H_all=[]
        for k,o in enumerate(outs):
            g = torch.autograd.grad(f[:, o].sum(), x, create_graph=True, retain_graph=(k < len(outs)-1))[0]
            rows=[]
            for j in range(x.shape[1]):
                Hj = torch.autograd.grad(g[:, j].sum(), x, retain_graph=True)[0]
                rows.append(Hj.unsqueeze(-2))   # (B,1,d)
            H = torch.cat(rows, dim=-2)         # (B,d,d)
            H_all.append(H.unsqueeze(1))        # (B,1,d,d)
        return torch.cat(H_all, dim=1) if out_dim is None else H_all[0].squeeze(1)

    # Residual Jacobian in transformed space: J_{r_t} = t'(f) ∘ J_r
    def jacobian(self, cache, out_dim=None):
        J = self.provider.jacobian(cache['provider'], out_dim)     # residual J_r
        tp = cache["_tprime_f"]
        if out_dim is None:        # J: (B,O,P), tp: (B,O)
            return (tp.unsqueeze(-1) * J).contiguous()
        else:                      # J: (B,1,P) or (B,P); tp[:,o]: (B,)
            s = tp[:, int(out_dim)].unsqueeze(-1)
            if J.dim() == 3: J = J.squeeze(1)
            return (s * J).contiguous()

    # Row-weight shaping and injection for the fast analytic path
    def _shape_row_weights(self, cache, out_dim):
        s2 = cache["_tprime_f"].detach().pow(2)
        if out_dim is None: return s2.contiguous()
        return s2[:, int(out_dim)].reshape(-1, 1).contiguous()

    def _inject_row_weights(self, obj, s2):
        if not isinstance(obj, dict): return obj
        bc = dict(obj)
        w = bc.get('sample_weights', None)
        bc['sample_weights'] = s2 if w is None else (w * s2)
        for k, v in list(bc.items()):
            if isinstance(v, dict): bc[k] = self._inject_row_weights(v, s2)
        return bc

    # Lightweight row-weights helpers in transformed space
    def _row_weights_from_cache(self, cache):
        w = cache.get("sample_weights", None)   # already 1/σ_t^2 if provided
        return w if torch.is_tensor(w) else None

    def apply_residual_weights(self, Y, cache):
        w = self._row_weights_from_cache(cache)
        if torch.is_tensor(w):
            try:   return w * Y
            except RuntimeError:                # handle single-output vector case
                if Y.ndim == 1 and w.ndim == 2 and w.size(1) == 1:
                    return w[:, 0] * Y
        return Y

    # Exact, explicit GN blocks for transformed residuals; honours W=1/σ_t^2
    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        # Prefer child's analytic path whenever safe. With identity transform,
        # (t'(f))^2 == 1 so row-weight injection is a no-op and it's safe even
        # for DualSegmentedAdaptor.
        fast = getattr(self.provider, "analytic_Hessian_from_cache", None)
        use_child_fast = callable(fast) and (
            self.fast_when_identity and isinstance(self.transform, IdentityTransform)
            or not isinstance(self.provider, nestynet.adaptors.DualSegmentedAdaptor)
        )
        if use_child_fast:
            # inject any row-weights (no-op for identity transform)
            s2 = self._shape_row_weights(cache, out_dim)
            bc = self._inject_row_weights(cache['provider'], s2)     # multiply any 1/σ_t^2 by s2
            return fast(bc, out_dim)

        # Explicit Gram: J̃ = √W · J_{r_t}
        J = self.jacobian(cache, out_dim)
        w = self._row_weights_from_cache(cache)                      # (B,O) or None
        if out_dim is None:
            if w is not None: J = (w.unsqueeze(-1).sqrt() * J)
            B, O, P = J.shape; J = J.view(B*O, P)
        else:
            if J.dim() == 3: J = J.squeeze(1)                        # (B,P)
            if w is not None: J = (w[:, int(out_dim)].sqrt().unsqueeze(-1) * J)
        return J.transpose(-1, -2).matmul(J)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        fast = getattr(self.provider, "analytic_Hessian_diag_from_cache", None)
        use_child_fast = callable(fast) and (
            self.fast_when_identity and isinstance(self.transform, IdentityTransform)
            or not isinstance(self.provider, nestynet.adaptors.DualSegmentedAdaptor)
        )
        if use_child_fast:
            s2 = self._shape_row_weights(cache, out_dim)             # (t'(f))^2
            bc = self._inject_row_weights(cache['provider'], s2)
            return fast(bc, out_dim)

        J = self.jacobian(cache, out_dim)
        w = self._row_weights_from_cache(cache)
        if out_dim is None:
            return ( (J*J) if w is None else (w.unsqueeze(-1) * (J*J)) ).sum(dim=(0,1))
        else:
            if J.dim() == 3: J = J.squeeze(1)                        # (B,P)
            return ( (J*J) if w is None else (w[:, int(out_dim)].unsqueeze(-1) * (J*J)) ).sum(dim=0)

    def diag(self, cache, out_dim=None):  return self.analytic_Hessian_diag_from_cache(cache, out_dim)
    def dense(self, cache, out_dim=None): return self.analytic_Hessian_from_cache(cache, out_dim)
# endregion TransformedTargetAdaptor

# ---------------------------------------------------------------------------
# region Concrete transformation adaptors
# ---------------------------------------------------------------------------
class IdentityTransformAdaptor(TransformedTargetAdaptor):
    def __init__(self, base: torch.nn.Module, **kw):
        super().__init__(base, transform=IdentityTransform(), **kw)

class LogTransformAdaptor(TransformedTargetAdaptor):
    """
    Use when targets are strictly positive. A gentle, data-scaled clamp avoids -inf
    without impacting the fit in practice (clamping floor ≈ eps * median(y_+)).
    """
    def __init__(self, base: torch.nn.Module, eps: float = 1e-12, **kw):
        super().__init__(base, transform=LogTransform(eps=eps), **kw)

class AsinhTransformAdaptor(TransformedTargetAdaptor):
    """
    Signed 'bi-log' (asinh) variant.  τ should have the same units as y and sets the
    crossover between linear (|y|≪τ) and log-like (|y|≫τ) behaviour.
    """
    def __init__(self, base: torch.nn.Module, tau: float, **kw):
        super().__init__(base, transform=AsinhTransform(tau=tau), **kw)

# ---------- bounded targets/features ----------
class Logit01Transform(_ElementwiseTransform):
    def __init__(self, eps: float = 1e-8):
        self.eps = float(eps); self.name = "logit01"
    def _clamp(self, z: Tensor): e = z.new_tensor(self.eps); return torch.clamp(z, min=e, max=1-e)
    def __call__(self, z: Tensor): zc = self._clamp(z); return torch.log(zc) - torch.log1p(-zc)
    def d1(self, z: Tensor): zc = self._clamp(z); return 1.0 / (zc * (1.0 - zc))
    def d2(self, z: Tensor):
        zc = self._clamp(z); inv = 1.0 / (zc * (1.0 - zc))
        return (2.0 * zc - 1.0) * (inv * inv) * (zc * (1.0 - zc))  # simplifies to (2z-1)/(z^2(1-z)^2)

class AffineLogitTransform(_ElementwiseTransform):
    def __init__(self, a: float, b: float, eps: float = 1e-8):
        assert b > a
        self.a, self.b, self.eps = float(a), float(b), float(eps)
        self.name = f"logit[{a:g},{b:g}]"
    def _clamp(self, z: Tensor):
        lo = z.new_tensor(self.a + self.eps); hi = z.new_tensor(self.b - self.eps)
        return torch.clamp(z, min=lo, max=hi)
    def __call__(self, z: Tensor):
        zc = self._clamp(z); return torch.log(zc - self.a) - torch.log(self.b - zc)
    def d1(self, z: Tensor):
        zc = self._clamp(z); return 1.0 / (zc - self.a) + 1.0 / (self.b - zc)
    def d2(self, z: Tensor):
        zc = self._clamp(z); return -1.0 / (zc - self.a)**2 + 1.0 / (self.b - zc)**2

# ---------- power-family ----------
class BoxCoxTransform(_ElementwiseTransform):
    def __init__(self, lam: float, shift: float = 0.0, eps: float = 1e-12):
        self.lam = float(lam); self.shift = float(shift); self.eps = float(eps)
        self.name = f"boxcox(λ={lam:g},shift={shift:g})"
    def _pos(self, z: Tensor):
        s = z + z.new_tensor(self.shift); floor = z.new_tensor(self.eps); return torch.clamp(s, min=floor)
    def __call__(self, z: Tensor):
        u = self._pos(z)
        if abs(self.lam) < 1e-12: return torch.log(u)
        return (torch.pow(u, self.lam) - 1.0) / self.lam
    def d1(self, z: Tensor):
        u = self._pos(z); return torch.pow(u, self.lam - 1.0)
    def d2(self, z: Tensor):
        u = self._pos(z); return (self.lam - 1.0) * torch.pow(u, self.lam - 2.0)

class YeoJohnsonTransform(_ElementwiseTransform):
    def __init__(self, lam: float):
        self.lam = float(lam); self.name = f"yeojohnson(λ={lam:g})"
    def __call__(self, z: Tensor):
        lam = self.lam; pos = z >= 0
        out = torch.empty_like(z)
        if abs(lam) < 1e-12:
            out[pos]  = torch.log1p(z[pos])
        else:
            out[pos]  = (torch.pow(1.0 + z[pos], lam) - 1.0) / lam
        if abs(lam - 2.0) < 1e-12:
            out[~pos] = -torch.log1p(-z[~pos])
        else:
            out[~pos] = - (torch.pow(1.0 - z[~pos], 2.0 - lam) - 1.0) / (2.0 - lam)
        return out
    def d1(self, z: Tensor):
        lam = self.lam; pos = z >= 0
        out = torch.empty_like(z)
        out[pos]  = (1.0 + z[pos])**(lam - 1.0) if abs(lam) >= 1e-12 else 1.0 / (1.0 + z[pos])
        out[~pos] = (1.0 - z[~pos])**(1.0 - lam) if abs(lam - 2.0) >= 1e-12 else 1.0 / (1.0 - z[~pos])
        return out
    def d2(self, z: Tensor):
        lam = self.lam; pos = z >= 0
        out = torch.zeros_like(z)
        out[pos]  = (lam - 1.0) * (1.0 + z[pos])**(lam - 2.0) if abs(lam) >= 1e-12 else -1.0 / (1.0 + z[pos])**2
        out[~pos] = -(1.0 - lam) * (1.0 - z[~pos])**(-lam) if abs(lam - 2.0) >= 1e-12 else 1.0 / (1.0 - z[~pos])**2
        return out
# endregion Concrete transformation adaptors

#---------------------------------------------------------------------------
# region InputTransformAdaptor: x -> s(x) wrapper for residual-oriented providers
#---------------------------------------------------------------------------
class InputTransformAdaptor(torch.nn.Module, LAProvider):
    """
    Wrap a residual-oriented provider (SegmentedAdaptor / DualSegmentedAdaptor)
    and feed it x̃ = s(x).  Since s depends only on x, parameter operators (JVP/VJP/Jacobian)
    are unchanged—just evaluated at x̃.
    """
    def __init__(self, provider: torch.nn.Module,
                 x_transform: "_ElementwiseTransform" | None = None,
                 feature_transforms: Optional[List["_ElementwiseTransform"]] = None,
                 apply_to: Optional[torch.Tensor] = None,
                 preserve_owner: bool = True):
        super().__init__()
        self.provider = provider
        self.x_transform = x_transform or IdentityTransform()
        self.feature_transforms = feature_transforms        # optional per-feature overrides
        self.apply_to = apply_to                            # optional boolean mask over features
        self.uses_dataloader = True                         # keep ResidualsModule happy
        self.preserve_owner = bool(preserve_owner)

        # Minimal contract check: must expose residual-oriented ops
        for need in ("jvp", "vjp", "jacobian"):
            if not hasattr(self.provider, need) or not callable(getattr(self.provider, need)):
                raise TypeError("InputTransformAdaptor expects a residual-oriented provider (SegmentedAdaptor/DualSegmentedAdaptor).")

    # ---- parameter façade ---------------------------------------------------
    def num_parameters(self): return self.provider.num_parameters()
    def named_parameters(self, *a, **k): yield from self.provider.named_parameters(*a, **k)
    def named_buffers(self, *a, **k):    yield from self.provider.named_buffers(*a, **k)
    @property
    def model(self): return self.provider     # lets param refreshers walk through
    @property
    def base_model(self):
        return getattr(self.provider, "base_model", None)

    # ---- x -> s(x) -----------------------------------------------------------
    def _tx(self, x: Tensor) -> Tensor:
        if self.feature_transforms is not None:
            T = self.feature_transforms
            assert x.shape[-1] == len(T), "feature_transforms length must match x dim"
            cols = [T[j](x[..., j]) for j in range(x.shape[-1])]
            return torch.stack(cols, dim=-1)
        if self.apply_to is not None:
            m = self.apply_to.to(dtype=torch.bool, device=x.device)
            z = x.clone()
            z[..., m] = self.x_transform(x[..., m])
            return z
        z = self.x_transform(x)
        if z.shape != x.shape:
            raise TypeError("InputTransformAdaptor.x_transform must be elementwise (shape-preserving). "
                            "Did you pass LogTransformAdaptor instead of LogTransform?")
        return z

    def _d1_d2(self, x: Tensor):
        # per-feature s'(x), s''(x) for chain rules
        if self.feature_transforms is not None:
            T = self.feature_transforms
            s1 = torch.stack([T[j].d1(x[..., j]) for j in range(x.shape[-1])], dim=-1)
            s2 = torch.stack([T[j].d2(x[..., j]) for j in range(x.shape[-1])], dim=-1)
            return s1, s2
        if self.apply_to is not None:
            m = self.apply_to.to(dtype=torch.bool, device=x.device)
            s1 = torch.ones_like(x); s2 = torch.zeros_like(x)
            s1[..., m] = self.x_transform.d1(x[..., m])
            s2[..., m] = self.x_transform.d2(x[..., m])
            return s1, s2
        return self.x_transform.d1(x), self.x_transform.d2(x)

    # ---- forward/cache/residuals -------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        return self.provider(self._tx(x))

    def build_cache(self, data, **kw) -> Dict[str, Any]:
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("InputTransformAdaptor.build_cache expects (x,y) or (x,y,y_sigma)")
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        x_t = self._tx(x)
        base_cache = self.provider.build_cache((x_t, y, y_sigma), **kw)
        return dict(provider=base_cache, x=x_t, x_raw=x, y=y, y_sigma=y_sigma,
                    O=base_cache.get("O", 1), S=base_cache.get("S", 1),
                    Pseg=base_cache.get("Pseg", self.num_parameters()),
                    SegmentedModel=base_cache.get("SegmentedModel", False))

    def residuals(self, cache, data=None, track_grad: bool=False):
        if data is None:
            return self.provider.residuals(cache['provider'], None, track_grad=track_grad)
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        with torch.set_grad_enabled(track_grad):
            x_t = self._tx(x)
            c = self.provider.build_cache((x_t, y, y_sigma))
            return self.provider.residuals(c, (x_t, y, y_sigma), track_grad=track_grad)

    def residuals_lm(self, _p, model_fn, data, track_grad: bool=False):
        x, y = data[0], data[1]
        data[2] if len(data) >= 3 else None
        with torch.set_grad_enabled(track_grad):
            f_lin = model_fn(self._tx(x))      # LM trial forward at transformed x
            r = y - f_lin
        return r if track_grad else r.detach()

    # ---------- pass-through linear refinement with x -> s(x) ----------
    def linear_refinement(self, residual_modules, device, lam_LM, *args, **kw):
        """
        Ensure the child sees transformed inputs in its normal equations by
        proxying residual modules' get_data_batch to return (s(x), y, y_sigma).
        """
        lf = getattr(self.provider, "linear_refinement", None)
        if not callable(lf): return (None, None)

        class _RMProxy:
            def __init__(self, rm, tx):
                self._rm = rm; self._tx = tx
                # Preserve the optimizer's iteration over the same dataloader
                self.dataloader = rm.dataloader
            def get_data_batch(self, batch, device):
                out = self._rm.get_data_batch(batch, device)
                if len(out) == 2:
                    x, y = out
                    return self._tx(x), y
                else:
                    x, y, y_sigma = out[0], out[1], out[2]
                    return self._tx(x), y, y_sigma

        proxied = [_RMProxy(rm, self._tx) for rm in residual_modules]
        return lf(proxied, device, lam_LM, *args, **kw)

    # -------- input derivatives (original x-units) --------
    @torch.no_grad()
    def grad(self, cache_or_x, out_dim: Optional[int]=None):
        # We need ∇_x f. Internally provider sees z = s(x).
        # First get ∇_z f, then map with s'(x).
        if isinstance(cache_or_x, dict):
            c = cache_or_x
            x = c.get('x_raw', c['x'])        # original x if available
            z = c['x']                        # transformed x
            if hasattr(self.provider, "grad"):
                gz = self.provider.grad(c['provider'], out_dim=None)    # (B,O,d)
            else:
                # autograd fallback on provider(z)
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim()==1: f=f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                G=[]
                for k,o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, retain_graph=(k < len(outs)-1))[0]
                    G.append(g.unsqueeze(1))
                gz = torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)
        else:
            x = cache_or_x
            z = self._tx(x)
            if hasattr(self.provider, "grad"):
                gz = self.provider.grad(z, out_dim=None)
            else:
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim()==1: f=f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                G=[]
                for k,o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, retain_graph=(k < len(outs)-1))[0]
                    G.append(g.unsqueeze(1))
                gz = torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)
        if gz.dim()==2: gz = gz.unsqueeze(1)
        s1,_ = self._d1_d2(x)                                 # (B,d)
        gx = gz * s1.unsqueeze(1)
        return gx[:, out_dim] if out_dim is not None else gx

    def grad_grad(self, cache_or_x, out_dim: Optional[int]=None):
        # H_x f = S' H_z f S' + diag( (∇_z f) ⊙ S'' ), where S' = diag(s'(x)), S'' per-feature.
        if isinstance(cache_or_x, dict):
            c = cache_or_x
            x = c.get('x_raw', c['x']); z = c['x']
            if hasattr(self.provider, "grad_grad") and hasattr(self.provider, "grad"):
                Hz = self.provider.grad_grad(c['provider'], out_dim=None)  # (B,O,d,d)
                gz = self.provider.grad(c['provider'], out_dim=None)       # (B,O,d)
            else:
                # autograd fallback on z
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim()==1: f=f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                H_list=[]; G_list=[]
                for k,o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, create_graph=True, retain_graph=(k < len(outs)-1))[0]
                    G_list.append(g.unsqueeze(1))
                    rows=[]
                    for j in range(z_req.shape[1]):
                        Hj = torch.autograd.grad(g[:, j].sum(), z_req, retain_graph=True)[0]
                        rows.append(Hj.unsqueeze(-2))
                    H = torch.cat(rows, dim=-2)             # (B,d,d)
                    H_list.append(H.unsqueeze(1))
                Hz = torch.cat(H_list, dim=1) if out_dim is None else H_list[0]
                gz = torch.cat(G_list, dim=1) if out_dim is None else G_list[0]
        else:
            x = cache_or_x
            z = self._tx(x)
            if hasattr(self.provider, "grad_grad") and hasattr(self.provider, "grad"):
                Hz = self.provider.grad_grad(z, out_dim=None)
                gz = self.provider.grad(z, out_dim=None)
            else:
                z_req = z.detach().requires_grad_(True)
                f = self.provider(z_req)
                if f.dim()==1: f=f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                H_list=[]; G_list=[]
                for k,o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), z_req, create_graph=True, retain_graph=(k < len(outs)-1))[0]
                    G_list.append(g.unsqueeze(1))
                    rows=[]
                    for j in range(z_req.shape[1]):
                        Hj = torch.autograd.grad(g[:, j].sum(), z_req, retain_graph=True)[0]
                        rows.append(Hj.unsqueeze(-2))
                    H = torch.cat(rows, dim=-2)
                    H_list.append(H.unsqueeze(1))
                Hz = torch.cat(H_list, dim=1) if out_dim is None else H_list[0]
                gz = torch.cat(G_list, dim=1) if out_dim is None else G_list[0]
        if gz.dim()==2: gz = gz.unsqueeze(1)
        if Hz.dim()==3: Hz = Hz.unsqueeze(1)
        s1, s2 = self._d1_d2(x)                               # (B,d), (B,d)
        H1 = s1.unsqueeze(-1).unsqueeze(1) * Hz * s1.unsqueeze(1).unsqueeze(-2)   # J^T H J
        H2 = torch.diag_embed(gz * s2.unsqueeze(1))           # diag(g_z ⊙ s'')
        Hx = H1 + H2
        return Hx[:, out_dim] if out_dim is not None else Hx

    # ---- parameter-space ops (unchanged; caches already carry x̃) -----------
    def jvp(self, cache, v: Tensor, out_dim=None): return self.provider.jvp(cache['provider'], v, out_dim)
    def vjp(self, cache, w: Tensor, out_dim=None): return self.provider.vjp(cache['provider'], w, out_dim)
    def jacobian(self, cache, out_dim=None):      return self.provider.jacobian(cache['provider'], out_dim)
    def dense(self, cache, out_dim=None):         return self.provider.dense(cache['provider'], out_dim)
    def diag(self, cache, out_dim=None):          return self.provider.diag(cache['provider'], out_dim)

    # Forward-semantics aliases used when this adaptor is nested under another
    # chain-rule wrapper such as OutputLinkAdaptor.
    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        return -self.jacobian(cache, out_dim=out_dim)

    def analytic_jvp_from_cache(self, cache, v: Tensor, out_dim=None):
        return -self.jvp(cache, v, out_dim=out_dim)

    def analytic_vjp_from_cache(self, cache, w: Tensor, out_dim=None):
        return -self.vjp(cache, w, out_dim=out_dim)

    # ---- plumbing -----------------------------------------------------------
    def blocks(self, block_size: Optional[int]=None, shuffle: bool=False):
        for blk in self.provider.blocks(block_size=block_size, shuffle=shuffle):
            if self.preserve_owner:
                yield blk
            else:
                b = dict(blk); b["owner"] = id(self); yield b
    def pre_block(self, p_vec: Tensor, **kw): self.provider.pre_block(p_vec, **kw)
    def prepare_epoch(self, epoch: int, *, device: torch.device):
        if hasattr(self.provider, "prepare_epoch"): self.provider.prepare_epoch(epoch, device=device)
# endregion InputTransformAdaptor

# ------------------------------------------------------------
# region Output link functions  g(u)  (positivity, monotonicity)
# ------------------------------------------------------------
class _OutputLink:
    name: str
    def __call__(self, u: Tensor) -> Tensor: raise NotImplementedError
    def d1(self, u: Tensor) -> Tensor:       raise NotImplementedError
    def d2(self, u: Tensor) -> Tensor:       raise NotImplementedError
    def d3(self, u: Tensor) -> Tensor:       raise NotImplementedError

class IdentityLink(_OutputLink):
    def __init__(self): self.name = "identity"
    def __call__(self, u: Tensor) -> Tensor: return u
    def d1(self, u: Tensor) -> Tensor:       return torch.ones_like(u)
    def d2(self, u: Tensor) -> Tensor:       return torch.zeros_like(u)
    def d3(self, u: Tensor) -> Tensor:       return torch.zeros_like(u)

class ExpLink(_OutputLink):
    def __init__(self): self.name = "exp"
    def __call__(self, u: Tensor) -> Tensor: return torch.exp(u)
    def d1(self, u: Tensor) -> Tensor:       return torch.exp(u)  # g'(u) = exp(u) = f
    def d2(self, u: Tensor) -> Tensor:       return torch.exp(u)  # g''(u) = g'(u)
    def d3(self, u: Tensor) -> Tensor:       return torch.exp(u)  # g'''(u) = g''(u)

class SigmoidLink(_OutputLink):
    """g(u) = sigmoid(u): probability-valued outputs (e.g. completeness fields)."""
    def __init__(self): self.name = "sigmoid"
    def __call__(self, u: Tensor) -> Tensor: return torch.sigmoid(u)
    def d1(self, u: Tensor) -> Tensor:
        s = torch.sigmoid(u)
        return s * (1.0 - s)
    def d2(self, u: Tensor) -> Tensor:
        s = torch.sigmoid(u)
        return s * (1.0 - s) * (1.0 - 2.0 * s)
    def d3(self, u: Tensor) -> Tensor:
        s = torch.sigmoid(u)
        return s * (1.0 - s) * (1.0 - 6.0 * s + 6.0 * s * s)

class SoftplusLink(_OutputLink):
    """g(u)=softplus(βu)/β; g'(u)=σ(βu). Safer than exp if you fear overflow."""
    def __init__(self, beta: float = 1.0):
        assert beta > 0
        self.beta = float(beta); self.name = f"softplus(beta={beta:g})"
    def __call__(self, u: Tensor) -> Tensor:
        return torch.nn.functional.softplus(self.beta * u) / self.beta
    def d1(self, u: Tensor) -> Tensor:
        return torch.sigmoid(self.beta * u)
    def d2(self, u: Tensor) -> Tensor:
        s = torch.sigmoid(self.beta * u)
        return self.beta * s * (1.0 - s)
    def d3(self, u: Tensor) -> Tensor:
        s = torch.sigmoid(self.beta * u)
        return (self.beta ** 2) * s * (1.0 - s) * (1.0 - 2.0 * s)
# endregion Output link functions

# ------------------------------------------------------------
# region OutputLinkAdaptor — compose f = g(u) above a residual provider
# ------------------------------------------------------------
class OutputLinkAdaptor(torch.nn.Module, LAProvider):
    """
    Wrap a residual-oriented provider that outputs u(x;θ), expose f(x;θ)=g(u).
    Residuals are r = y - f.  JVP/VJP are scaled by g'(u) (chain rule).
    Also exposes original-space input derivatives via chain rules.
    """
    def __init__(self, provider: torch.nn.Module, link: _OutputLink):
        super().__init__()
        self.provider = provider
        self.link = link
        self.uses_dataloader = True
        self.preserve_owner = True
        self.time_conditioned = bool(getattr(provider, "time_conditioned", False))
        for need in ("jvp", "vjp", "jacobian"):
            if not hasattr(self.provider, need) or not callable(getattr(self.provider, need)):
                raise TypeError("OutputLinkAdaptor expects a residual-oriented provider.")

    # façade
    def num_parameters(self): return self.provider.num_parameters()
    def named_parameters(self, *a, **k): yield from self.provider.named_parameters(*a, **k)
    def named_buffers(self, *a, **k):    yield from self.provider.named_buffers(*a, **k)
    @property
    def model(self): return self.provider
    @property
    def base_model(self):
        # Forward to the inner provider so callers (e.g. the LM JVP/FD sanity
        # check, PDE adaptors) can reach `all_global_map` and construct the
        # OSTP→TSOP mapping for our chain-ruled JVP/VJP.
        return getattr(self.provider, "base_model", None)

    # ---- plumbing -----------------------------------------------------------
    def blocks(self, block_size: Optional[int]=None, shuffle: bool=False):
        for blk in self.provider.blocks(block_size=block_size, shuffle=shuffle):
            if self.preserve_owner:
                yield blk
            else:
                b = dict(blk)
                b["owner"] = id(self)
                yield b

    def pre_block(self, p_vec: Tensor, **kw):
        self.provider.pre_block(p_vec, **kw)

    def prepare_epoch(self, epoch: int, *, device: torch.device):
        if hasattr(self.provider, "prepare_epoch"):
            self.provider.prepare_epoch(epoch, device=device)

    @staticmethod
    def _leaf_cache(c: Dict[str, Any]) -> Dict[str, Any]:
        d = c; hops = 0
        while isinstance(d, dict) and ('f' not in d) and ('provider' in d) and hops < 6:
            d = d['provider']; hops += 1
        return d

    @staticmethod
    def find_output_link_cache(d: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        while isinstance(d, dict):
            if ('_u' in d) and ('_gprime_u' in d):
                return d
            d = d.get('provider', None)
        return None

    def _inner_callable(self, name: str):
        fn = getattr(self.provider, name, None)
        if callable(fn):
            return fn
        base = getattr(self.provider, "base_model", getattr(self.provider, "model", None))
        fn = getattr(base, name, None)
        if callable(fn):
            return fn
        return None

    def _provider_cache(self, cache: Dict[str, Any]) -> Dict[str, Any]:
        return cache["provider"]

    def _select_link_tensor(self, cache: Dict[str, Any], key: str, out_dim=None) -> Tensor:
        t = torch.as_tensor(cache[key], device=cache["x"].device, dtype=cache["x"].dtype)
        if out_dim is None or t.ndim < 2:
            return t
        return t[:, int(out_dim)]

    def _normalize_param_direction(self, v, cache, out_dim=None) -> Tensor:
        x = cache["x"]
        v = torch.as_tensor(v, device=x.device, dtype=x.dtype)
        P = int(cache["S"] * cache["Pseg"])
        O = int(cache.get("O", 1))

        if out_dim is None:
            if v.ndim == 1:
                if O == 1 and v.numel() == P:
                    return v.view(1, P)
                if v.numel() == O * P:
                    return v.view(O, P)
            elif v.ndim == 2 and v.size(1) == P and v.size(0) in (1, O):
                return v
            raise RuntimeError(
                f"Unexpected parameter direction shape {tuple(v.shape)} for O={O}, P={P}, out_dim=None"
            )

        if v.ndim == 1 and v.numel() == P:
            return v
        if v.ndim == 2 and v.size(0) == 1 and v.size(1) == P:
            return v.reshape(P)
        raise RuntimeError(
            f"Unexpected parameter direction shape {tuple(v.shape)} for P={P}, out_dim={out_dim}"
        )

    def _weights_for_jacobian(self, w, J: Tensor, cache, out_dim=None):
        if w is None:
            return None

        x = cache["x"]
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O = int(cache.get("O", 1))
        w = torch.as_tensor(w, device=J.device, dtype=J.dtype)

        if out_dim is None:
            if J.ndim == 3:
                if w.ndim == 1 and w.numel() == B:
                    return w[:, None].expand(B, O)
                if w.ndim == 2:
                    if w.size(1) == O:
                        return w
                    if w.size(1) == 1:
                        return w.expand(B, O)

            elif J.ndim == 4:
                if w.ndim == 1 and w.numel() == B:
                    return w[:, None, None].expand(B, O, Nx)
                if w.ndim == 2:
                    if w.size(1) == O:
                        return w[:, :, None].expand(B, O, Nx)
                    if w.size(1) == 1:
                        return w.expand(B, O)[:, :, None].expand(B, O, Nx)
                    if w.size(1) == Nx:
                        return w[:, None, :].expand(B, O, Nx)
                if w.ndim == 3:
                    if w.size(1) == O and w.size(2) == Nx:
                        return w
                    if w.size(1) == 1 and w.size(2) == Nx:
                        return w.expand(B, O, Nx)

            elif J.ndim == 5:
                if w.ndim == 1 and w.numel() == B:
                    return w[:, None, None, None].expand(B, O, Nx, Nx)
                if w.ndim == 2:
                    if w.size(1) == O:
                        return w[:, :, None, None].expand(B, O, Nx, Nx)
                    if w.size(1) == 1:
                        return w.expand(B, O)[:, :, None, None].expand(B, O, Nx, Nx)
                    if w.size(1) == Nx:
                        return w[:, None, :, None].expand(B, O, Nx, Nx)
                if w.ndim == 3:
                    if w.size(1) == O and w.size(2) == Nx:
                        return w[:, :, :, None].expand(B, O, Nx, Nx)
                    if w.size(1) == Nx and w.size(2) == Nx:
                        return w[:, None, :, :].expand(B, O, Nx, Nx)
                    if w.size(1) == 1 and w.size(2) == Nx:
                        return w[:, :, :, None].expand(B, O, Nx, Nx)
                if w.ndim == 4:
                    if w.size(1) == O and w.size(2) == Nx and w.size(3) == Nx:
                        return w
                    if w.size(1) == 1 and w.size(2) == Nx and w.size(3) == Nx:
                        return w.expand(B, O, Nx, Nx)

        else:
            o = int(out_dim)
            if J.ndim == 2:
                if w.ndim == 1 and w.numel() == B:
                    return w
                if w.ndim == 2:
                    if w.size(1) == 1:
                        return w[:, 0]
                    if w.size(1) == O:
                        return w[:, o]

            elif J.ndim == 3:
                if w.ndim == 1 and w.numel() == B:
                    return w[:, None].expand(B, Nx)
                if w.ndim == 2:
                    if w.size(1) == 1:
                        return w.expand(B, Nx)
                    if w.size(1) == Nx:
                        return w
                    if w.size(1) == O:
                        return w[:, o:o + 1].expand(B, Nx)
                if w.ndim == 3:
                    if w.size(1) == O and w.size(2) == Nx:
                        return w[:, o]
                    if w.size(1) == 1 and w.size(2) == Nx:
                        return w[:, 0]

            elif J.ndim == 4:
                if w.ndim == 1 and w.numel() == B:
                    return w[:, None, None].expand(B, Nx, Nx)
                if w.ndim == 2:
                    if w.size(1) == 1:
                        return w[:, 0].view(B, 1, 1).expand(B, Nx, Nx)
                    if w.size(1) == Nx:
                        return w[:, :, None].expand(B, Nx, Nx)
                    if w.size(1) == O:
                        return w[:, o].view(B, 1, 1).expand(B, Nx, Nx)
                if w.ndim == 3:
                    if w.size(1) == O and w.size(2) == Nx:
                        return w[:, o][:, :, None].expand(B, Nx, Nx)
                    if w.size(1) == Nx and w.size(2) == Nx:
                        return w
                    if w.size(1) == 1 and w.size(2) == Nx:
                        return w[:, 0][:, :, None].expand(B, Nx, Nx)
                if w.ndim == 4:
                    if w.size(1) == O and w.size(2) == Nx and w.size(3) == Nx:
                        return w[:, o]
                    if w.size(1) == 1 and w.size(2) == Nx and w.size(3) == Nx:
                        return w[:, 0]

        raise RuntimeError(
            f"Unexpected operator-weight shape {tuple(w.shape)} for Jacobian shape {tuple(J.shape)} and out_dim={out_dim}"
        )

    def _flatten_operator_jacobian(self, J: Tensor, out_dim=None):
        if out_dim is None:
            if J.ndim == 3:
                return J.unsqueeze(2)
            if J.ndim == 4:
                return J
            if J.ndim == 5:
                B, O, Nx, Ny, P = J.shape
                return J.view(B, O, Nx * Ny, P)
        else:
            if J.ndim == 2:
                return J.unsqueeze(1)
            if J.ndim == 3:
                return J
            if J.ndim == 4:
                B, Nx, Ny, P = J.shape
                return J.view(B, Nx * Ny, P)
        raise RuntimeError(f"Unexpected Jacobian shape {tuple(J.shape)}")

    def _gram_from_jacobian(self, J: Tensor, cache, out_dim=None) -> Tensor:
        J_flat = self._flatten_operator_jacobian(J, out_dim=out_dim)
        w = self._weights_for_jacobian(cache.get("sample_weights", None), J, cache, out_dim=out_dim)

        if out_dim is None:
            if w is None:
                return torch.einsum("borp,borq->opq", J_flat, J_flat)
            return torch.einsum("bor,borp,borq->opq", w.reshape(J_flat.shape[:3]), J_flat, J_flat)

        if w is None:
            H = torch.einsum("brp,brq->pq", J_flat, J_flat)
        else:
            H = torch.einsum("br,brp,brq->pq", w.reshape(J_flat.shape[:2]), J_flat, J_flat)
        return H.unsqueeze(0)

    def _gram_diag_from_jacobian(self, J: Tensor, cache, out_dim=None) -> Tensor:
        J_flat = self._flatten_operator_jacobian(J, out_dim=out_dim)
        w = self._weights_for_jacobian(cache.get("sample_weights", None), J, cache, out_dim=out_dim)

        if out_dim is None:
            sq = J_flat * J_flat
            if w is None:
                return sq.sum(dim=(0, 2))
            return (w.reshape(J_flat.shape[:3]).unsqueeze(-1) * sq).sum(dim=(0, 2))

        sq = J_flat * J_flat
        if w is None:
            d = sq.sum(dim=(0, 1))
        else:
            d = (w.reshape(J_flat.shape[:2]).unsqueeze(-1) * sq).sum(dim=(0, 1))
        return d.unsqueeze(0)

    def _contract_jvp(self, J: Tensor, v, cache, out_dim=None):
        v = self._normalize_param_direction(v, cache, out_dim=out_dim)
        if out_dim is None:
            if J.ndim == 3:
                return torch.einsum("bop,op->bo", J, v)
            if J.ndim == 4:
                return torch.einsum("bonp,op->bon", J, v)
            if J.ndim == 5:
                return torch.einsum("bonmp,op->bonm", J, v)
        else:
            if J.ndim == 2:
                return torch.einsum("bp,p->b", J, v)
            if J.ndim == 3:
                return torch.einsum("bnp,p->bn", J, v)
            if J.ndim == 4:
                return torch.einsum("bnmp,p->bnm", J, v)
        raise RuntimeError(f"Unexpected JVP Jacobian shape {tuple(J.shape)}")

    def _contract_vjp(self, J: Tensor, w, cache, out_dim=None):
        w = self._weights_for_jacobian(w, J, cache, out_dim=out_dim)
        if out_dim is None:
            if J.ndim == 3:
                return torch.einsum("bop,bo->op", J, w)
            if J.ndim == 4:
                return torch.einsum("bonp,bon->op", J, w)
            if J.ndim == 5:
                return torch.einsum("bonmp,bonm->op", J, w)
        else:
            if J.ndim == 2:
                return torch.einsum("bp,b->p", J, w).unsqueeze(0)
            if J.ndim == 3:
                return torch.einsum("bnp,bn->p", J, w).unsqueeze(0)
            if J.ndim == 4:
                return torch.einsum("bnmp,bnm->p", J, w).unsqueeze(0)
        raise RuntimeError(f"Unexpected VJP Jacobian shape {tuple(J.shape)}")

    def _inner_value_jacobian(self, cache, out_dim=None):
        fn = self._inner_callable("analytic_jacobian_from_cache")
        if callable(fn):
            return fn(self._provider_cache(cache), out_dim=out_dim)
        fn = getattr(self.provider, "jacobian", None)
        if callable(fn):
            return -fn(self._provider_cache(cache), out_dim)
        raise AttributeError("OutputLinkAdaptor requires analytic_jacobian_from_cache or residual jacobian on the provider.")

    def _inner_grad_jacobian(self, cache, out_dim=None):
        fn = self._inner_callable("grad_analytic_jacobian_from_cache")
        if not callable(fn):
            raise AttributeError("OutputLinkAdaptor requires grad_analytic_jacobian_from_cache on the wrapped kernel.")
        return fn(self._provider_cache(cache), out_dim=out_dim)

    def _inner_hessian_jacobian(self, cache, out_dim=None):
        fn = self._inner_callable("grad_grad_analytic_jacobian_from_cache")
        if not callable(fn):
            raise AttributeError("OutputLinkAdaptor requires grad_grad_analytic_jacobian_from_cache on the wrapped kernel.")
        return fn(self._provider_cache(cache), out_dim=out_dim)

    def _inner_grad(self, cache, out_dim=None):
        return self.provider.grad(self._provider_cache(cache), out_dim=out_dim)

    def _inner_hessian(self, cache, out_dim=None):
        return self.provider.grad_grad(self._provider_cache(cache), out_dim=out_dim)

    def _normalize_trace_projection(self, cache, out_dim=None):
        proj = cache.get("trace_projection", None)
        if proj is None:
            return None

        x = cache["x"]
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O_tot = int(cache.get("O", 1))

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

    def _contract_hessian_tensor(self, H: Tensor, proj: Optional[Tensor]):
        if H.ndim == 2:
            return H
        if proj is None:
            if H.ndim == 3:
                return torch.einsum("bnn->b", H)
            if H.ndim == 4:
                return torch.einsum("bonn->bo", H)
        if H.ndim == 3:
            return (H * proj.squeeze(1)).sum(dim=(-1, -2))
        if H.ndim == 4:
            if proj.size(1) == 1 and H.size(1) != 1:
                proj = proj.expand(H.size(0), H.size(1), H.size(2), H.size(3))
            return (H * proj).sum(dim=(-1, -2))
        raise RuntimeError(f"Unexpected Hessian tensor shape {tuple(H.shape)}")

    # forward / cache
    def forward(self, x: Tensor, t: Optional[Tensor]=None) -> Tensor:
        if self.time_conditioned:
            if t is None:
                raise TypeError("OutputLinkAdaptor.forward expects (x, t) when time_conditioned=True")
            u = self.provider(x, t)
        else:
            u = self.provider(x)
        return self.link(u)

    def build_cache(self, data, **kw) -> Dict[str, Any]:
        if not isinstance(data, (tuple, list)):
            raise TypeError("OutputLinkAdaptor.build_cache expects a tuple/list batch")

        if self.time_conditioned:
            if len(data) == 3:
                x, t, y = data
                y_sigma = None
            elif len(data) == 4:
                x, t, y, y_sigma = data[0], data[1], data[2], data[3]
            else:
                raise TypeError("OutputLinkAdaptor.build_cache expects (x,t,y) or (x,t,y,y_sigma)")
            base_cache = self.provider.build_cache((x, t, y, y_sigma), **kw)
        else:
            if len(data) == 2:
                x, y = data
                y_sigma = None
            elif len(data) == 3:
                x, y, y_sigma = data[0], data[1], data[2]
            else:
                raise TypeError("OutputLinkAdaptor.build_cache expects (x,y) or (x,y,y_sigma)")
            t = None
            base_cache = self.provider.build_cache((x, y, y_sigma), **kw)

        leaf = self._leaf_cache(base_cache)
        if "f" not in leaf:
            raise KeyError("OutputLinkAdaptor: could not find 'f' (u) in provider cache chain.")
        u = leaf["f"]
        f = self.link(u)
        gp = self.link.d1(u).detach()
        gpp = self.link.d2(u).detach()
        gppp = self.link.d3(u).detach()

        out = dict(
            provider=base_cache,
            x=base_cache["x"],
            y=y,
            y_sigma=y_sigma,
            f=f.contiguous(),
            _u=u.detach() if torch.is_tensor(u) else u,
            _gprime_u=gp,
            _gpp_u=gpp,
            _gppp_u=gppp,
            O=base_cache.get("O", f.shape[1] if f.ndim == 2 else 1),
            S=base_cache.get("S", 1),
            Pseg=base_cache.get("Pseg", self.num_parameters()),
            SegmentedModel=base_cache.get("SegmentedModel", False),
            y_hat=f.detach() if not f.requires_grad else f,
        )
        if self.time_conditioned:
            out["t"] = base_cache.get("t", t)
        for key in ("sample_weights", "target_sigma", "segments", "trace_projection"):
            if key in base_cache:
                out[key] = base_cache[key]
        return out

    # residuals
    def residuals(self, cache, data=None, track_grad: bool=False):
        if data is None:
            r = cache["y"] - cache["f"]
            return r if track_grad else r.detach()
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        with torch.set_grad_enabled(track_grad):
            c = self.build_cache((x, y, y_sigma))
            return (c["y"] - c["f"])

    def residuals_lm(self, _p, model_fn, data, track_grad: bool=False):
        if self.time_conditioned:
            x, t, y = data[0], data[1], data[2]
            with torch.set_grad_enabled(track_grad):
                f = model_fn(x, t)
                r = y - f
        else:
            x, y = data[0], data[1]
            with torch.set_grad_enabled(track_grad):
                f = model_fn(x)
                r = y - f
        return r if track_grad else r.detach()

    # ---------- pass-through / u-space linear refinement ----------
    def linear_refinement(self, residual_modules, device, lam_LM, *args, **kw):
        lf = getattr(self.provider, "linear_refinement", None)
        if not callable(lf):
            return None, None

        # (1) identity link → unchanged: delegate
        if isinstance(self.link, IdentityLink):
            return lf(residual_modules, device, lam_LM, *args, **kw)

        # (2) invertible monotone links: refine in u-space by proxying (x, y[, σy])
        #     to (x, g^{-1}(y)[, σu ≈ |(g^{-1})'(y)| σy]).
        def _inv_and_dinv(y: torch.Tensor):
            # returns (u = g^{-1}(y), dinv = d(g^{-1})/dy at y)
            dt = y.dtype
            eps = torch.finfo(dt).eps
            if isinstance(self.link, ExpLink):
                y_pos = y.clamp_min(eps)
                u = torch.log(y_pos)
                dinv = 1.0 / y_pos
                return u, dinv
            if isinstance(self.link, SoftplusLink):
                beta = y.new_tensor(self.link.beta)
                # u = (1/β) log(expm1(β y)), stable near 0 via expm1
                z = torch.expm1(beta * y).clamp_min(eps)
                u = torch.log(z) / beta
                # du/dy = 1 / g'(u) with g'(u) = σ(β u)
                dinv = 1.0 / torch.sigmoid(beta * u).clamp_min(eps)
                return u, dinv
            return None, None

        u0, dinv0 = None, None
        # Quick probe on a single batch to decide whether we support this link
        for rm in residual_modules:
            if rm.dataloader is None:
                continue
            try:
                batch = next(iter(rm.dataloader))
            except StopIteration:
                continue
            xb, yb, *rest = rm.get_data_batch(batch, device)
            u0, dinv0 = _inv_and_dinv(yb)
            break
        if (u0 is None) or (dinv0 is None):
            # Link not handled → skip refinement
            return None, None

        class _RMProxyInv:
            def __init__(self, rm, inv_fn):
                self._rm = rm
                self._inv_fn = inv_fn
                self.dataloader = rm.dataloader
            def get_data_batch(self, batch, dev):
                out = self._rm.get_data_batch(batch, dev)
                if len(out) == 2:
                    x, y = out
                    u, _ = self._inv_fn(y)
                    return x, u
                else:
                    x, y, y_sigma = out
                    u, dinv = self._inv_fn(y)
                    if y_sigma is None:
                        return x, u, None
                    sig = torch.as_tensor(y_sigma, device=dev, dtype=u.dtype)
                    if sig.ndim >= 3:
                        sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))
                    eps = torch.finfo(u.dtype).eps
                    sig_u = (dinv.abs() * sig).clamp_min(eps)
                    return x, u, sig_u

        proxied = [_RMProxyInv(rm, _inv_and_dinv) for rm in residual_modules]
        return lf(proxied, device, lam_LM, *args, **kw)

    # -------- input derivatives in original space --------
    @torch.no_grad()
    def grad(self, cache_or_x, out_dim: Optional[int]=None):
        # Prefer child provider's grad (on u), then scale by g'(u).
        if isinstance(cache_or_x, dict):
            c = cache_or_x
            u = self._leaf_cache(c['provider'])['f']
            gp = self.link.d1(u)
            if hasattr(self.provider, "grad"):
                gu = self.provider.grad(c['provider'], out_dim=None)   # (B,O,d)
            else:
                x = c['x'].detach().requires_grad_(True)
                t = c.get("t", None)
                f = self.forward(x, t) if t is not None else self.forward(x)
                if f.dim()==1: f=f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                G=[]
                for k,o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), x, retain_graph=(k < len(outs)-1))[0]
                    G.append(g.unsqueeze(1))
                return torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)
        else:
            x = cache_or_x
            if torch.is_tensor(out_dim) and self.time_conditioned:
                t = out_dim
                out_dim = None
            else:
                t = None
            u = self.provider(x, t) if t is not None else self.provider(x)
            gp = self.link.d1(u)
            if hasattr(self.provider, "grad"):
                gu = self.provider.grad(x, t if t is not None else None)
            else:
                x = x.detach().requires_grad_(True)
                f = self.forward(x, t) if t is not None else self.forward(x)
                if f.dim()==1: f=f.unsqueeze(1)
                outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
                G=[]
                for k,o in enumerate(outs):
                    g = torch.autograd.grad(f[:, o].sum(), x, retain_graph=(k < len(outs)-1))[0]
                    G.append(g.unsqueeze(1))
                return torch.cat(G, dim=1) if out_dim is None else G[0].squeeze(1)
        # chain: ∇f = g'(u) ∇u
        if gu.dim()==2: gu = gu.unsqueeze(1)
        g = gp.unsqueeze(-1) * gu
        return g[:, out_dim] if out_dim is not None else g

    def grad_grad(self, cache_or_x, out_dim: Optional[int]=None):
        # Prefer child's second derivative and apply: H_f = g'(u)H_u + g''(u) (∇u)(∇u)^T
        if isinstance(cache_or_x, dict):
            c = cache_or_x
            leaf = self._leaf_cache(c['provider'])
            u = leaf['f']; gp = self.link.d1(u); g2 = self.link.d2(u)
            if hasattr(self.provider, "grad_grad") and hasattr(self.provider, "grad"):
                Hu = self.provider.grad_grad(c['provider'], out_dim=None)   # (B,O,d,d)
                gu = self.provider.grad(c['provider'], out_dim=None)        # (B,O,d)
                if gu.dim()==2: gu=gu.unsqueeze(1)
                term1 = gp.unsqueeze(-1).unsqueeze(-1) * Hu
                term2 = g2.unsqueeze(-1).unsqueeze(-1) * torch.einsum('bod,boe->bode', gu, gu)
                H = term1 + term2
                return H[:, out_dim] if out_dim is not None else H
            # fallback: autograd on composed f = g(u(x))
            x = c['x'].detach().requires_grad_(True)
            t = c.get("t", None)
            f = self.forward(x, t) if t is not None else self.forward(x)
        else:
            if torch.is_tensor(out_dim) and self.time_conditioned:
                t = out_dim
                out_dim = None
            else:
                t = None
            x = cache_or_x.detach().requires_grad_(True)
            f = self.forward(x, t) if t is not None else self.forward(x)
        if f.dim()==1: f=f.unsqueeze(1)
        outs = [int(out_dim)] if out_dim is not None else list(range(f.shape[1]))
        H_all=[]
        for k,o in enumerate(outs):
            g = torch.autograd.grad(f[:, o].sum(), x, create_graph=True, retain_graph=(k < len(outs)-1))[0]
            rows=[]
            for j in range(x.shape[1]):
                Hj = torch.autograd.grad(g[:, j].sum(), x, retain_graph=True)[0]
                rows.append(Hj.unsqueeze(-2))
            H = torch.cat(rows, dim=-2)    # (B,d,d)
            H_all.append(H.unsqueeze(1))
        return torch.cat(H_all, dim=1) if out_dim is None else H_all[0].squeeze(1)

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        J_u = self._inner_value_jacobian(cache, out_dim=out_dim)
        gp = self._select_link_tensor(cache, "_gprime_u", out_dim)
        return (gp.unsqueeze(-1) * J_u).contiguous()

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim)

    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim)

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self._gram_from_jacobian(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self._gram_diag_from_jacobian(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim)

    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        J_u = self._inner_value_jacobian(cache, out_dim=out_dim)
        J_grad_u = self._inner_grad_jacobian(cache, out_dim=out_dim)
        grad_u = self._inner_grad(cache, out_dim=out_dim)
        gp = self._select_link_tensor(cache, "_gprime_u", out_dim)
        gpp = self._select_link_tensor(cache, "_gpp_u", out_dim)

        if out_dim is None:
            term = gp.unsqueeze(-1).unsqueeze(-1) * J_grad_u
            outer = grad_u.unsqueeze(-1) * J_u.unsqueeze(-2)
            return (term + gpp.unsqueeze(-1).unsqueeze(-1) * outer).contiguous()

        term = gp.unsqueeze(-1).unsqueeze(-1) * J_grad_u
        outer = grad_u.unsqueeze(-1) * J_u.unsqueeze(1)
        return (term + gpp.unsqueeze(-1).unsqueeze(-1) * outer).contiguous()

    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(
            self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim
        )

    def grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(
            self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim
        )

    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        J_u = self._inner_value_jacobian(cache, out_dim=out_dim)
        J_grad_u = self._inner_grad_jacobian(cache, out_dim=out_dim)
        J_hess_u = self._inner_hessian_jacobian(cache, out_dim=out_dim)
        grad_u = self._inner_grad(cache, out_dim=out_dim)
        hess_u = self._inner_hessian(cache, out_dim=out_dim)
        gp = self._select_link_tensor(cache, "_gprime_u", out_dim)
        gpp = self._select_link_tensor(cache, "_gpp_u", out_dim)
        gppp = self._select_link_tensor(cache, "_gppp_u", out_dim)

        if out_dim is None:
            outer_gg = torch.einsum("bom,bon->bomn", grad_u, grad_u)
            alpha = gpp.unsqueeze(-1).unsqueeze(-1) * hess_u + gppp.unsqueeze(-1).unsqueeze(-1) * outer_gg
            term0 = gp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * J_hess_u
            term1 = alpha.unsqueeze(-1) * J_u.unsqueeze(-2).unsqueeze(-2)
            sym = (
                torch.einsum("bom,bonp->bomnp", grad_u, J_grad_u)
                + torch.einsum("bon,bomp->bomnp", grad_u, J_grad_u)
            )
            term2 = gpp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * sym
            return (term0 + term1 + term2).contiguous()

        outer_gg = torch.einsum("bm,bn->bmn", grad_u, grad_u)
        alpha = gpp.unsqueeze(-1).unsqueeze(-1) * hess_u + gppp.unsqueeze(-1).unsqueeze(-1) * outer_gg
        term0 = gp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * J_hess_u
        term1 = alpha.unsqueeze(-1) * J_u.unsqueeze(1).unsqueeze(1)
        sym = (
            torch.einsum("bm,bnp->bmnp", grad_u, J_grad_u)
            + torch.einsum("bn,bmp->bmnp", grad_u, J_grad_u)
        )
        term2 = gpp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * sym
        return (term0 + term1 + term2).contiguous()

    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim
        )

    def grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim
        )

    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self._gram_from_jacobian(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self._gram_diag_from_jacobian(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        H = self.grad_grad(cache, out_dim=out_dim)
        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        return self._contract_hessian_tensor(H, proj)

    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        J_hess = self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        if out_dim is None:
            if proj is None:
                return torch.einsum("bonnp->bop", J_hess)
            return torch.einsum("bonm,bonmp->bop", proj, J_hess).contiguous()

        if proj is None:
            return torch.einsum("bnnp->bp", J_hess).contiguous()
        return torch.einsum("bnm,bnmp->bp", proj[:, 0], J_hess).contiguous()

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim
        )

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim
        )

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self._gram_from_jacobian(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self._gram_diag_from_jacobian(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def tgrad(self, cache_or_x, t=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad is only available for time-conditioned output-link adaptors")
        if isinstance(cache_or_x, dict):
            tgrad_u = self.provider.tgrad(cache_or_x["provider"])
            gp = self._select_link_tensor(cache_or_x, "_gprime_u", out_dim=None)
        else:
            if t is None:
                raise TypeError("tgrad expects either a cache dict or raw (x, t) for time-conditioned output-link adaptors")
            u = self.provider(cache_or_x, t)
            tgrad_u = self.provider.tgrad(cache_or_x, t)
            gp = self.link.d1(u)
        return (gp * tgrad_u).contiguous()

    def tgrad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_jvp_from_cache is only available for time-conditioned output-link adaptors")
        tgrad_u = self.provider.tgrad(cache["provider"])
        du = self._inner_callable("analytic_jvp_from_cache")(cache["provider"], v, out_dim=out_dim)
        dt_u = self.provider.tgrad_analytic_jvp_from_cache(cache["provider"], v, out_dim=out_dim)
        gp = self._select_link_tensor(cache, "_gprime_u", out_dim=out_dim)
        gpp = self._select_link_tensor(cache, "_gpp_u", out_dim=out_dim)

        if tgrad_u.ndim == 2 and out_dim is not None:
            tgrad_u = tgrad_u[:, int(out_dim)]
        return (gp * dt_u + gpp * du * tgrad_u).contiguous()

    def tgrad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_vjp_from_cache is only available for time-conditioned output-link adaptors")

        x = cache["x"]
        w = torch.as_tensor(w, device=x.device, dtype=x.dtype)
        if out_dim is None:
            O = int(cache.get("O", 1))
            w_use = w.reshape(x.shape[0], O)
        else:
            w_use = w.reshape(x.shape[0], 1 if w.ndim == 2 and w.size(1) == 1 else -1)
            if w_use.ndim == 2 and w_use.size(1) != 1:
                w_use = w_use[:, int(out_dim):int(out_dim) + 1]
            elif w_use.ndim == 1:
                w_use = w_use.view(x.shape[0], 1)

        tgrad_u = self.provider.tgrad(cache["provider"])
        if tgrad_u.ndim == 1:
            tgrad_u = tgrad_u.view(x.shape[0], 1)
        if out_dim is not None and tgrad_u.size(1) != 1:
            tgrad_u = tgrad_u[:, int(out_dim):int(out_dim) + 1]

        gp = self._select_link_tensor(cache, "_gprime_u", out_dim=out_dim)
        gpp = self._select_link_tensor(cache, "_gpp_u", out_dim=out_dim)
        w_t = gp.reshape_as(w_use) * w_use
        w_u = gpp.reshape_as(w_use) * tgrad_u * w_use

        return (
            self.provider.tgrad_analytic_vjp_from_cache(cache["provider"], w_t, out_dim=out_dim)
            + self._inner_callable("analytic_vjp_from_cache")(cache["provider"], w_u, out_dim=out_dim)
        ).contiguous()

    def jvp(self, cache, v: Tensor, out_dim=None):
        return -self.analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def vjp(self, cache, w: Tensor, out_dim=None):
        return -self.analytic_vjp_from_cache(cache, w, out_dim=out_dim)

    def jacobian(self, cache, out_dim=None):
        return -self.analytic_jacobian_from_cache(cache, out_dim=out_dim)

    def dense(self, cache, out_dim=None):
        return self.analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def diag(self, cache, out_dim=None):
        return self.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)
# endregion OutputLinkAdaptor

# ---------------------------------------------------------------------------
# region Hard-normalized tilted-density adaptor
# ---------------------------------------------------------------------------
class _LogEnvelope(torch.nn.Module):
    """
    Minimal protocol for positive carrier measures q(x) used in

        f(x;θ) = M * q(x) * exp(u(x;θ) - c(θ)).

    The adaptor works in log-space, so subclasses provide log q and its first
    two input derivatives.
    """

    def log_value(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def grad_log(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def grad_grad_log(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def tgrad_log(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        return torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)


class IdentityLogEnvelope(_LogEnvelope):
    """q(x) = 1."""

    def log_value(self, x: Tensor) -> Tensor:
        return torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)

    def grad_log(self, x: Tensor) -> Tensor:
        return torch.zeros_like(x)

    def grad_grad_log(self, x: Tensor) -> Tensor:
        B, Nx = x.shape
        return torch.zeros(B, Nx, Nx, device=x.device, dtype=x.dtype)


class DiagonalGaussianLogEnvelope(_LogEnvelope):
    """
    log q(x) = -0.5 * sum_i precision_i * (x_i - center_i)^2.

    This is a simple, analytically cheap carrier for densities with controlled
    tails. The normalizing prefactor of the Gaussian is intentionally omitted;
    the outer adaptor absorbs any constant shift into the partition function.
    """

    def __init__(self, center: Tensor | float, precision_diag: Tensor | float):
        super().__init__()
        center_t = torch.as_tensor(center, dtype=torch.get_default_dtype()).reshape(-1)
        prec_t = torch.as_tensor(precision_diag, dtype=torch.get_default_dtype()).reshape(-1)
        if center_t.numel() != prec_t.numel():
            if center_t.numel() == 1:
                center_t = center_t.expand_as(prec_t).clone()
            elif prec_t.numel() == 1:
                prec_t = prec_t.expand_as(center_t).clone()
            else:
                raise ValueError("center and precision_diag must have matching lengths or be scalar.")
        if torch.any(prec_t <= 0):
            raise ValueError("precision_diag must be strictly positive.")
        self.register_buffer("center", center_t.contiguous())
        self.register_buffer("precision_diag", prec_t.contiguous())

    def _match(self, x: Tensor):
        center = self.center.to(device=x.device, dtype=x.dtype)
        prec = self.precision_diag.to(device=x.device, dtype=x.dtype)
        if center.numel() != x.shape[1]:
            raise ValueError(
                f"Envelope dimension mismatch: center has {center.numel()} dims, x has {x.shape[1]}."
            )
        return center, prec

    def log_value(self, x: Tensor) -> Tensor:
        center, prec = self._match(x)
        dx = x - center
        return (-0.5 * (prec * dx * dx).sum(dim=-1, keepdim=True)).contiguous()

    def grad_log(self, x: Tensor) -> Tensor:
        center, prec = self._match(x)
        return (-(x - center) * prec).contiguous()

    def grad_grad_log(self, x: Tensor) -> Tensor:
        _, prec = self._match(x)
        B, Nx = x.shape
        return (-torch.diag(prec).unsqueeze(0).expand(B, Nx, Nx)).contiguous()


class NormalizedTiltAdaptor(OutputLinkAdaptor):
    """
    Hard-normalized wrapper over a residual-oriented provider that models a
    single positive output as

        f(x;θ) = M_target * q(x[,t]) * exp(u(x[,t];θ) - c([t];θ)).

    The wrapper keeps two views of the model simultaneously:

    * full-model caches, used for the forward value and all input/time
      derivatives
    * block-local caches, used only for parameter Jacobians/JVPs/VJPs

    This preserves the exact normalized value while still allowing segmented
    block optimisation when the wrapped kernel supports block-local parameter
    derivatives.
    """

    def __init__(
        self,
        provider: torch.nn.Module,
        norm_points: Tensor,
        norm_weights: Optional[Tensor] = None,
        *,
        mass_target: float = 1.0,
        envelope: Optional[_LogEnvelope] = None,
        full_block: Optional[bool] = None,
    ):
        super().__init__(provider, IdentityLink())

        nout = int(getattr(self.base_model, "Nout_size", 1) or 1)
        if nout != 1:
            raise NotImplementedError(
                f"NormalizedTiltAdaptor currently supports only single-output models; got Nout_size={nout}."
            )

        if mass_target <= 0.0:
            raise ValueError("mass_target must be strictly positive.")

        pts = torch.as_tensor(norm_points, dtype=torch.get_default_dtype())
        if pts.ndim != 2:
            raise ValueError("norm_points must have shape (M, Nx).")
        if pts.shape[0] == 0:
            raise ValueError("norm_points must contain at least one quadrature node.")

        if norm_weights is None:
            w = torch.full((pts.shape[0],), 1.0 / float(pts.shape[0]), dtype=pts.dtype)
        else:
            w = torch.as_tensor(norm_weights, dtype=pts.dtype).reshape(-1)
            if w.numel() != pts.shape[0]:
                raise ValueError(
                    f"norm_weights must have length {pts.shape[0]}; got {w.numel()}."
                )
            if torch.any(w <= 0):
                raise ValueError("norm_weights must be strictly positive.")

        self.register_buffer("norm_points", pts.contiguous())
        self.register_buffer("norm_weights", w.contiguous())

        self.envelope = envelope if envelope is not None else IdentityLogEnvelope()
        self.mass_target = float(mass_target)

        inferred_full_block = bool(getattr(self.base_model, "requires_full_mixture", False))
        self.full_block = inferred_full_block if full_block is None else bool(full_block)

    def _zero_linear_mask(self, blk: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(blk)
        gm = out.get("global_map", None)
        if isinstance(out.get("linear_mask", None), torch.Tensor):
            out["linear_mask"] = torch.zeros_like(out["linear_mask"], dtype=torch.bool)
        elif isinstance(gm, torch.Tensor):
            out["linear_mask"] = torch.zeros(gm.numel(), dtype=torch.bool, device=gm.device)
        return out

    def _normalize_segments(self, segments, *, device):
        if segments is None:
            return None
        return torch.as_tensor(segments, device=device, dtype=torch.long).reshape(-1).contiguous()

    def _all_segments(self, device: Optional[torch.device] = None):
        fn = getattr(self.provider, "_active_segments", None)
        if callable(fn):
            seg = fn()
            if device is not None and torch.is_tensor(seg):
                seg = seg.to(device=device)
            return self._normalize_segments(seg, device=device or seg.device)

        seg = getattr(self.provider, "segments", None)
        if seg is not None:
            return self._normalize_segments(seg, device=device)

        nseg = getattr(self.base_model, "num_segments", None)
        if isinstance(nseg, int):
            return torch.arange(nseg, device=device, dtype=torch.long)
        return None

    def _local_segments(self, *, device, segments=None):
        if self.full_block:
            return self._all_segments(device=device)
        seg = self._normalize_segments(segments, device=device)
        if seg is not None:
            return seg
        seg = self._normalize_segments(getattr(self.provider, "_seg_arg", None), device=device)
        if seg is not None:
            return seg
        seg = self._normalize_segments(getattr(self.provider, "segments", None), device=device)
        if seg is not None:
            return seg
        return self._all_segments(device=device)

    @staticmethod
    def _same_segments(a, b) -> bool:
        if a is None or b is None:
            return a is None and b is None
        return bool(torch.equal(a, b))

    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        if self.full_block and hasattr(self.provider, "blocks"):
            seg = self._all_segments()
            nseg = int(seg.numel()) if torch.is_tensor(seg) else None
            forced = nseg if (nseg is not None and nseg > 0) else block_size
            blocks = list(self.provider.blocks(block_size=forced, shuffle=shuffle))
            if len(blocks) != 1:
                raise RuntimeError(
                    "NormalizedTiltAdaptor(full_block=True) expects the wrapped provider "
                    f"to expose a single full block; got {len(blocks)} blocks."
                )
            yield self._zero_linear_mask(blocks[0])
            return

        for blk in self.provider.blocks(block_size=block_size, shuffle=shuffle):
            yield self._zero_linear_mask(blk)

    def _build_provider_cache(self, batch, segments):
        if segments is None:
            return self.provider.build_cache(batch)
        try:
            return self.provider.build_cache(batch, segments=segments)
        except TypeError:
            return self.provider.build_cache(batch)

    def _full_provider_cache(self, cache: Dict[str, Any]) -> Dict[str, Any]:
        return cache["_provider_full"]

    def _local_provider_cache(self, cache: Dict[str, Any]) -> Dict[str, Any]:
        return cache["provider"]

    def _norm_full_provider_cache(self, cache: Dict[str, Any]) -> Dict[str, Any]:
        return cache["_norm_provider_full"]

    def _norm_local_provider_cache(self, cache: Dict[str, Any]) -> Dict[str, Any]:
        return cache["_norm_provider_local"]

    def _require_single_output(self, out_dim):
        if out_dim is not None and int(out_dim) != 0:
            raise ValueError("NormalizedTiltAdaptor only exposes out_dim=None or out_dim=0.")

    def _normalize_time(self, t, B: int, *, device, dtype) -> Tensor:
        tt = torch.as_tensor(t, device=device, dtype=dtype)
        if tt.ndim == 0:
            tt = tt.expand(B)
        if tt.numel() != B:
            raise ValueError(f"Expected {B} time values; got shape {tuple(tt.shape)}.")
        return tt.reshape(B, 1).contiguous()

    def _norm_inputs(self, x_eval: Tensor, t_eval: Optional[Tensor] = None):
        x_norm = self.norm_points.to(device=x_eval.device, dtype=x_eval.dtype)
        M = int(x_norm.shape[0])
        if not self.time_conditioned:
            return x_norm, None
        if t_eval is None:
            raise TypeError("time-conditioned normalized adaptor requires t for normalization.")
        B = int(x_eval.shape[0])
        x_rep = x_norm.unsqueeze(0).expand(B, M, x_norm.shape[1]).reshape(B * M, x_norm.shape[1]).contiguous()
        t_rep = t_eval.unsqueeze(1).expand(B, M, 1).reshape(B * M, 1).contiguous()
        return x_rep, t_rep

    def _reshape_norm_tensor(self, tensor: Tensor, cache: Dict[str, Any]) -> Tensor:
        M = int(self.norm_points.shape[0])
        if self.time_conditioned:
            B = int(cache["x"].shape[0])
            return tensor.reshape(B, M, *tensor.shape[1:]).contiguous()
        return tensor.unsqueeze(0).contiguous()

    @staticmethod
    def _expand_norm_batch(stat: Tensor, B: int) -> Tensor:
        if stat.size(0) == 1 and B != 1:
            return stat.expand(B, *stat.shape[1:]).contiguous()
        return stat

    def _envelope_log_value(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        fn = getattr(self.envelope, "log_value_t", None) or getattr(self.envelope, "log_value_time", None)
        if t is not None and callable(fn):
            return fn(x, t)
        return self.envelope.log_value(x)

    def _envelope_grad_log(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        fn = getattr(self.envelope, "grad_log_t", None) or getattr(self.envelope, "grad_log_time", None)
        if t is not None and callable(fn):
            return fn(x, t)
        return self.envelope.grad_log(x)

    def _envelope_grad_grad_log(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        fn = getattr(self.envelope, "grad_grad_log_t", None) or getattr(self.envelope, "grad_grad_log_time", None)
        if t is not None and callable(fn):
            return fn(x, t)
        return self.envelope.grad_grad_log(x)

    def _envelope_tgrad_log(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        fn = getattr(self.envelope, "tgrad_log", None)
        if callable(fn):
            return fn(x, t)
        return torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)

    def _scalar_value_jacobian(self, provider_cache: Dict[str, Any]) -> Tensor:
        J = self._inner_value_jacobian({"provider": provider_cache}, out_dim=None)
        if J.ndim == 3:
            return J[:, 0].contiguous()
        return J.contiguous()

    def _scalar_grad_jacobian(self, provider_cache: Dict[str, Any]) -> Tensor:
        J = self._inner_grad_jacobian({"provider": provider_cache}, out_dim=None)
        if J.ndim == 4:
            return J[:, 0].contiguous()
        return J.contiguous()

    def _scalar_hessian_jacobian(self, provider_cache: Dict[str, Any]) -> Tensor:
        J = self._inner_hessian_jacobian({"provider": provider_cache}, out_dim=None)
        if J.ndim == 5:
            return J[:, 0].contiguous()
        return J.contiguous()

    def _scalar_trace_hessian_jacobian(self, provider_cache: Dict[str, Any]) -> Tensor:
        fn = self._inner_callable("grad_grad_trace_analytic_jacobian_from_cache")
        if not callable(fn):
            raise AttributeError(
                "NormalizedTiltAdaptor requires grad_grad_trace_analytic_jacobian_from_cache on the wrapped kernel."
            )
        J = fn(provider_cache, out_dim=None)
        if J.ndim == 3:
            return J[:, 0].contiguous()
        return J.contiguous()

    def _scalar_tgrad_jacobian(self, provider_cache: Dict[str, Any]) -> Tensor:
        fn = getattr(self.provider, "tgrad_analytic_jvp_from_cache", None)
        if not callable(fn):
            raise AttributeError("NormalizedTiltAdaptor requires tgrad_analytic_* support on the wrapped kernel.")
        fnj = getattr(self.provider, "tgrad_analytic_vjp_from_cache", None)
        if not callable(fnj):
            raise AttributeError("NormalizedTiltAdaptor requires tgrad_analytic_* support on the wrapped kernel.")

        # Recover explicit Jacobian via the provider's analytic Jacobian builder when available.
        jac_fn = self._inner_callable("tgrad_analytic_jacobian_from_cache")
        if callable(jac_fn):
            J = jac_fn(provider_cache, out_dim=None)
            if J.ndim == 3:
                return J[:, 0].contiguous()
            return J.contiguous()

        # Generic fallback: column build via JVP of canonical basis.
        P = int(provider_cache["S"] * provider_cache["Pseg"])
        cols = []
        eye = torch.eye(P, device=provider_cache["x"].device, dtype=provider_cache["x"].dtype)
        for j in range(P):
            cols.append(self.provider.tgrad_analytic_jvp_from_cache(provider_cache, eye[j], out_dim=None).reshape(-1, 1))
        return torch.cat(cols, dim=1).contiguous()

    def _score(self, cache: Dict[str, Any]) -> Tensor:
        key = "_score"
        if key not in cache:
            grad_u = self.provider.grad(self._full_provider_cache(cache), out_dim=None)
            if grad_u.ndim == 3:
                grad_u = grad_u[:, 0]
            grad_logq = self._envelope_grad_log(cache["x"], cache.get("t", None))
            cache[key] = (grad_logq + grad_u).contiguous()
        return cache[key]

    def _log_hessian(self, cache: Dict[str, Any]) -> Tensor:
        key = "_log_hessian"
        if key not in cache:
            Hu = self.provider.grad_grad(self._full_provider_cache(cache), out_dim=None)
            if Hu.ndim == 4:
                Hu = Hu[:, 0]
            Hlogq = self._envelope_grad_grad_log(cache["x"], cache.get("t", None))
            cache[key] = (Hlogq + Hu).contiguous()
        return cache[key]

    def _trace_log_hessian(self, cache: Dict[str, Any]) -> Tensor:
        key = "_trace_log_hessian"
        if key not in cache:
            cache[key] = torch.einsum("bii->b", self._log_hessian(cache)).contiguous()
        return cache[key]

    def _value_jacobian_terms(self, cache: Dict[str, Any]):
        key = "_value_jacobian_terms"
        if key not in cache:
            B = int(cache["x"].shape[0])
            J_eval = self._scalar_value_jacobian(self._local_provider_cache(cache))
            J_norm = self._reshape_norm_tensor(self._scalar_value_jacobian(self._norm_local_provider_cache(cache)), cache)
            pi = self._expand_norm_batch(cache["_pi"], B)
            mu_J = torch.einsum("bm,bmp->bp", pi, self._expand_norm_batch(J_norm, B))
            key_data = {
                "J_eval": J_eval,
                "J_norm": J_norm,
                "mu_J": mu_J.contiguous(),
            }
            key_data["J_f"] = (cache["f"][:, 0:1] * (J_eval - mu_J)).contiguous()
            cache[key] = key_data
        return cache[key]

    def _grad_jacobian_scalar(self, cache: Dict[str, Any]) -> Tensor:
        key = "_grad_jacobian_scalar"
        if key not in cache:
            terms = self._value_jacobian_terms(cache)
            s = self._score(cache)
            J_grad_u = self._scalar_grad_jacobian(self._local_provider_cache(cache))
            J_f = terms["J_f"]
            cache[key] = (
                J_f.unsqueeze(1) * s.unsqueeze(-1)
                + cache["f"][:, 0:1, None] * J_grad_u
            ).contiguous()
        return cache[key]

    def _hessian_jacobian_scalar(self, cache: Dict[str, Any]) -> Tensor:
        key = "_hessian_jacobian_scalar"
        if key not in cache:
            terms = self._value_jacobian_terms(cache)
            s = self._score(cache)
            Hlog = self._log_hessian(cache)
            A = Hlog + torch.einsum("bm,bn->bmn", s, s)
            J_grad_u = self._scalar_grad_jacobian(self._local_provider_cache(cache))
            J_hess_u = self._scalar_hessian_jacobian(self._local_provider_cache(cache))
            J_f = terms["J_f"]
            sym = (
                torch.einsum("bm,bnp->bmnp", s, J_grad_u)
                + torch.einsum("bn,bmp->bmnp", s, J_grad_u)
            )
            cache[key] = (
                J_f.unsqueeze(1).unsqueeze(1) * A.unsqueeze(-1)
                + cache["f"][:, 0:1, None, None] * (J_hess_u + sym)
            ).contiguous()
        return cache[key]

    def _trace_hessian_jacobian_scalar(self, cache: Dict[str, Any]) -> Tensor:
        key = "_trace_hessian_jacobian_scalar"
        if key not in cache:
            terms = self._value_jacobian_terms(cache)
            s = self._score(cache)
            A_trace = self._trace_log_hessian(cache) + (s * s).sum(dim=-1)
            J_grad_u = self._scalar_grad_jacobian(self._local_provider_cache(cache))
            J_trace_u = self._scalar_trace_hessian_jacobian(self._local_provider_cache(cache))
            J_f = terms["J_f"]
            inner = J_trace_u + 2.0 * torch.einsum("bm,bmp->bp", s, J_grad_u)
            cache[key] = (J_f * A_trace.unsqueeze(-1) + cache["f"][:, 0:1] * inner).contiguous()
        return cache[key]

    def _time_terms(self, cache: Dict[str, Any]):
        if not self.time_conditioned:
            raise AttributeError("time terms are only available for time-conditioned normalized adaptors")
        key = "_time_terms"
        if key not in cache:
            B = int(cache["x"].shape[0])
            t_eval = cache.get("t", None)
            dtlogq_eval = self._envelope_tgrad_log(cache["x"], t_eval).reshape(B, 1)
            dtu_eval = self.provider.tgrad(self._full_provider_cache(cache)).reshape(B, 1)

            norm_full = self._norm_full_provider_cache(cache)
            dtlogq_norm = self._reshape_norm_tensor(
                self._envelope_tgrad_log(norm_full["x"], norm_full.get("t", None)),
                cache,
            ).squeeze(-1)
            dtu_norm = self._reshape_norm_tensor(self.provider.tgrad(norm_full), cache).squeeze(-1)
            tau_norm = dtlogq_norm + dtu_norm

            pi = self._expand_norm_batch(cache["_pi"], B)
            tau_norm = self._expand_norm_batch(tau_norm, B)
            mu_tau = torch.einsum("bm,bm->b", pi, tau_norm).view(B, 1)
            centered_tau = (dtlogq_eval + dtu_eval - mu_tau).contiguous()

            key_data = {
                "tau_eval_raw": (dtlogq_eval + dtu_eval).contiguous(),
                "tau_norm": tau_norm.contiguous(),
                "mu_tau": mu_tau.contiguous(),
                "centered_tau": centered_tau,
            }
            cache[key] = key_data
        return cache[key]

    def _tgrad_jacobian_scalar(self, cache: Dict[str, Any]) -> Tensor:
        if not self.time_conditioned:
            raise AttributeError("tgrad parameter Jacobians are only available for time-conditioned normalized adaptors")
        key = "_tgrad_jacobian_scalar"
        if key not in cache:
            B = int(cache["x"].shape[0])
            terms = self._value_jacobian_terms(cache)
            time_terms = self._time_terms(cache)
            pi = self._expand_norm_batch(cache["_pi"], B)

            J_dtu_eval = self._scalar_tgrad_jacobian(self._local_provider_cache(cache))
            J_dtu_norm = self._reshape_norm_tensor(
                self._scalar_tgrad_jacobian(self._norm_local_provider_cache(cache)),
                cache,
            )
            J_dtu_norm = self._expand_norm_batch(J_dtu_norm, B)
            J_u_norm = self._reshape_norm_tensor(
                self._scalar_value_jacobian(self._norm_local_provider_cache(cache)),
                cache,
            )
            J_u_norm = self._expand_norm_batch(J_u_norm, B)

            mu_Jdtu = torch.einsum("bm,bmp->bp", pi, J_dtu_norm)
            tau_centered_norm = time_terms["tau_norm"] - time_terms["mu_tau"]
            cov_term = torch.einsum("bm,bm,bmp->bp", pi, tau_centered_norm, J_u_norm)
            J_mu_tau = (mu_Jdtu + cov_term).contiguous()

            cache[key] = (
                terms["J_f"] * time_terms["centered_tau"]
                + cache["f"][:, 0:1] * (J_dtu_eval - J_mu_tau)
            ).contiguous()
        return cache[key]

    def forward(self, x: Tensor, t: Optional[Tensor] = None) -> Tensor:
        if self.time_conditioned:
            if t is None:
                raise TypeError("NormalizedTiltAdaptor.forward expects (x, t) when time_conditioned=True")
            t_col = self._normalize_time(t, x.shape[0], device=x.device, dtype=x.dtype)
            u_eval = self.provider(x, t_col)
            x_norm, t_norm = self._norm_inputs(x, t_col)
            u_norm = self.provider(x_norm, t_norm)
            if u_eval.ndim == 1:
                u_eval = u_eval.unsqueeze(1)
            if u_norm.ndim == 1:
                u_norm = u_norm.unsqueeze(1)
            logq_eval = self._envelope_log_value(x, t_col)
            logq_norm = self._reshape_norm_tensor(self._envelope_log_value(x_norm, t_norm), {"x": x})
        else:
            if t is not None:
                raise TypeError("NormalizedTiltAdaptor.forward expects x only when time_conditioned=False")
            u_eval = self.provider(x)
            x_norm, _ = self._norm_inputs(x)
            u_norm = self.provider(x_norm)
            if u_eval.ndim == 1:
                u_eval = u_eval.unsqueeze(1)
            if u_norm.ndim == 1:
                u_norm = u_norm.unsqueeze(1)
            logq_eval = self._envelope_log_value(x, None)
            logq_norm = self._reshape_norm_tensor(self._envelope_log_value(x_norm, None), {"x": x})

        if u_eval.shape[1] != 1 or u_norm.shape[-1] != 1:
            raise RuntimeError("NormalizedTiltAdaptor currently expects exactly one output.")

        u_norm_view = self._reshape_norm_tensor(u_norm, {"x": x})
        logw = torch.log(self.norm_weights.to(device=x.device, dtype=x.dtype)).view(1, -1, 1)
        log_terms = logw + logq_norm + u_norm_view
        logZ = torch.logsumexp(log_terms, dim=1)
        mass = x.new_tensor(self.mass_target)
        return (mass * torch.exp(logq_eval + u_eval - logZ)).contiguous()

    def build_cache(self, data, **kw) -> Dict[str, Any]:
        if not isinstance(data, (tuple, list)):
            raise TypeError("NormalizedTiltAdaptor.build_cache expects a tuple/list batch.")

        if self.time_conditioned:
            if len(data) == 3:
                x, t, y = data
                y_sigma = None
            elif len(data) == 4:
                x, t, y, y_sigma = data[0], data[1], data[2], data[3]
            else:
                raise TypeError("NormalizedTiltAdaptor.build_cache expects (x,t,y) or (x,t,y,y_sigma).")
            t_col = self._normalize_time(t, x.shape[0], device=x.device, dtype=x.dtype)
        else:
            if len(data) == 2:
                x, y = data
                y_sigma = None
            elif len(data) == 3:
                x, y, y_sigma = data[0], data[1], data[2]
            else:
                raise TypeError("NormalizedTiltAdaptor.build_cache expects (x,y) or (x,y,y_sigma).")
            t_col = None

        full_seg = self._all_segments(device=x.device)
        local_seg = self._local_segments(device=x.device, segments=kw.get("segments", None))
        if self.full_block:
            local_seg = full_seg

        if self.time_conditioned:
            eval_full = self._build_provider_cache((x, t_col, y, y_sigma), full_seg)
        else:
            eval_full = self._build_provider_cache((x, y, y_sigma), full_seg)

        if self.time_conditioned:
            x_norm_flat, t_norm_flat = self._norm_inputs(x, t_col)
            y_norm = torch.zeros(x_norm_flat.shape[0], 1, device=x.device, dtype=x.dtype)
            norm_full = self._build_provider_cache((x_norm_flat, t_norm_flat, y_norm, None), full_seg)
        else:
            x_norm_flat, _ = self._norm_inputs(x)
            t_norm_flat = None
            y_norm = torch.zeros(x_norm_flat.shape[0], 1, device=x.device, dtype=x.dtype)
            norm_full = self._build_provider_cache((x_norm_flat, y_norm, None), full_seg)

        if self._same_segments(local_seg, full_seg):
            eval_local = eval_full
            norm_local = norm_full
        else:
            if self.time_conditioned:
                eval_local = self._build_provider_cache((x, t_col, y, y_sigma), local_seg)
                norm_local = self._build_provider_cache((x_norm_flat, t_norm_flat, y_norm, None), local_seg)
            else:
                eval_local = self._build_provider_cache((x, y, y_sigma), local_seg)
                norm_local = self._build_provider_cache((x_norm_flat, y_norm, None), local_seg)

        leaf_eval = self._leaf_cache(eval_full)
        leaf_norm = self._leaf_cache(norm_full)
        if "f" not in leaf_eval or "f" not in leaf_norm:
            raise KeyError("NormalizedTiltAdaptor: wrapped provider cache must expose forward values under 'f'.")

        u_eval = leaf_eval["f"]
        u_norm = leaf_norm["f"]
        if u_eval.ndim == 1:
            u_eval = u_eval.unsqueeze(1)
        if u_norm.ndim == 1:
            u_norm = u_norm.unsqueeze(1)
        if u_eval.shape[1] != 1 or u_norm.shape[-1] != 1:
            raise RuntimeError("NormalizedTiltAdaptor currently expects exactly one output.")

        u_norm_view = self._reshape_norm_tensor(u_norm, {"x": x})
        logq_eval = self._envelope_log_value(x, t_col)
        logq_norm = self._reshape_norm_tensor(self._envelope_log_value(x_norm_flat, t_norm_flat), {"x": x})
        logw = torch.log(self.norm_weights.to(device=x.device, dtype=x.dtype)).view(1, -1, 1)
        log_terms = logw + logq_norm + u_norm_view
        logZ = torch.logsumexp(log_terms, dim=1)
        pi = torch.softmax(log_terms.squeeze(-1), dim=1).contiguous()
        ess = (1.0 / torch.clamp((pi * pi).sum(dim=1), min=torch.finfo(pi.dtype).eps)).contiguous()

        mass = x.new_tensor(self.mass_target)
        f = (mass * torch.exp(logq_eval + u_eval - logZ)).contiguous()

        out = dict(
            provider=eval_local,
            _provider_full=eval_full,
            _norm_provider_full=norm_full,
            _norm_provider_local=norm_local,
            x=eval_full["x"],
            y=y,
            y_sigma=y_sigma,
            f=f,
            y_hat=f.detach() if not f.requires_grad else f,
            O=1,
            S=eval_local.get("S", 1),
            Pseg=eval_local.get("Pseg", self.num_parameters()),
            SegmentedModel=eval_local.get("SegmentedModel", False),
            segments=local_seg,
            _segments_full=full_seg,
            _u_eval_full=u_eval.detach() if torch.is_tensor(u_eval) else u_eval,
            _u_norm_full=u_norm_view.detach(),
            _logq_eval=logq_eval.detach() if torch.is_tensor(logq_eval) else logq_eval,
            _logq_norm=logq_norm.detach(),
            _logZ=logZ.detach(),
            _pi=pi.detach(),
            norm_effective_sample_size=ess.detach(),
        )
        if self.time_conditioned:
            out["t"] = eval_full.get("t", t_col)
        for key in ("sample_weights", "target_sigma", "trace_projection"):
            if key in eval_full:
                out[key] = eval_full[key]
        return out

    def residuals(self, cache, data=None, track_grad: bool = False):
        if data is None:
            r = cache["y"] - cache["f"]
            return r if track_grad else r.detach()
        if self.time_conditioned:
            x, t, y = data[0], data[1], data[2]
            y_sigma = data[3] if len(data) >= 4 else None
            with torch.set_grad_enabled(track_grad):
                c = self.build_cache((x, t, y, y_sigma))
                return c["y"] - c["f"]
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        with torch.set_grad_enabled(track_grad):
            c = self.build_cache((x, y, y_sigma))
            return c["y"] - c["f"]

    def residuals_lm(self, _p, model_fn, data, track_grad: bool = False):
        if self.time_conditioned:
            x, t, y = data[0], data[1], data[2]
            with torch.set_grad_enabled(track_grad):
                r = y - model_fn(x, t)
            return r if track_grad else r.detach()
        x, y = data[0], data[1]
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    @torch.no_grad()
    def grad(self, cache_or_x, out_dim: Optional[int] = None):
        self._require_single_output(out_dim)
        if isinstance(cache_or_x, dict):
            cache = cache_or_x
        else:
            x = cache_or_x
            if self.time_conditioned:
                if not torch.is_tensor(out_dim):
                    raise TypeError("NormalizedTiltAdaptor.grad expects raw (x, t) when time_conditioned=True")
                t = out_dim
                out_dim = None
                y0 = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                cache = self.build_cache((x, t, y0), segments=self._all_segments(device=x.device))
            else:
                y0 = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                cache = self.build_cache((x, y0), segments=self._all_segments(device=x.device))
        s = self._score(cache)
        g = cache["f"][:, 0:1] * s
        return g.unsqueeze(1) if out_dim is None else g

    def grad_grad(self, cache_or_x, out_dim: Optional[int] = None):
        self._require_single_output(out_dim)
        if isinstance(cache_or_x, dict):
            cache = cache_or_x
        else:
            x = cache_or_x
            if self.time_conditioned:
                if not torch.is_tensor(out_dim):
                    raise TypeError("NormalizedTiltAdaptor.grad_grad expects raw (x, t) when time_conditioned=True")
                t = out_dim
                out_dim = None
                y0 = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                cache = self.build_cache((x, t, y0), segments=self._all_segments(device=x.device))
            else:
                y0 = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                cache = self.build_cache((x, y0), segments=self._all_segments(device=x.device))
        s = self._score(cache)
        A = self._log_hessian(cache) + torch.einsum("bm,bn->bmn", s, s)
        H = cache["f"][:, 0:1, None] * A
        return H.unsqueeze(1) if out_dim is None else H

    def tgrad(self, cache_or_x, t=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad is only available for time-conditioned normalized adaptors")
        if isinstance(cache_or_x, dict):
            cache = cache_or_x
        else:
            if t is None:
                raise TypeError("NormalizedTiltAdaptor.tgrad expects either a cache dict or raw (x, t)")
            x = cache_or_x
            y0 = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
            cache = self.build_cache((x, t, y0), segments=self._all_segments(device=x.device))
        time_terms = self._time_terms(cache)
        return (cache["f"] * time_terms["centered_tau"]).contiguous()

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        self._require_single_output(out_dim)
        J = self._value_jacobian_terms(cache)["J_f"]
        return J.unsqueeze(1) if out_dim is None else J

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim)

    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim)

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self._gram_from_jacobian(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self._gram_diag_from_jacobian(self.analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim)

    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        self._require_single_output(out_dim)
        J = self._grad_jacobian_scalar(cache)
        return J.unsqueeze(1) if out_dim is None else J

    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim)

    def grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(self.grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim)

    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        self._require_single_output(out_dim)
        J = self._hessian_jacobian_scalar(cache)
        return J.unsqueeze(1) if out_dim is None else J

    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim
        )

    def grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim
        )

    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self._gram_from_jacobian(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self._gram_diag_from_jacobian(
            self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        self._require_single_output(out_dim)
        H = self.grad_grad(cache, out_dim=out_dim)
        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        return self._contract_hessian_tensor(H, proj)

    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        self._require_single_output(out_dim)
        J_hess = self.grad_grad_analytic_jacobian_from_cache(cache, out_dim=out_dim)
        proj = self._normalize_trace_projection(cache, out_dim=out_dim)
        if out_dim is None:
            if proj is None:
                return torch.einsum("bonnp->bop", J_hess).contiguous()
            return torch.einsum("bonm,bonmp->bop", proj, J_hess).contiguous()
        if proj is None:
            return torch.einsum("bnnp->bp", J_hess).contiguous()
        return torch.einsum("bnm,bnmp->bp", proj[:, 0], J_hess).contiguous()

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return self._contract_jvp(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim
        )

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return self._contract_vjp(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim
        )

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        return self._gram_from_jacobian(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        return self._gram_diag_from_jacobian(
            self.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=out_dim), cache, out_dim=out_dim
        )

    def tgrad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_jacobian_from_cache is only available for time-conditioned normalized adaptors")
        self._require_single_output(out_dim)
        J = self._tgrad_jacobian_scalar(cache)
        return J.unsqueeze(1) if out_dim is None else J

    def tgrad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_jvp_from_cache is only available for time-conditioned normalized adaptors")
        return self._contract_jvp(self.tgrad_analytic_jacobian_from_cache(cache, out_dim=out_dim), v, cache, out_dim=out_dim)

    def tgrad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        if not self.time_conditioned:
            raise AttributeError("tgrad_analytic_vjp_from_cache is only available for time-conditioned normalized adaptors")
        return self._contract_vjp(self.tgrad_analytic_jacobian_from_cache(cache, out_dim=out_dim), w, cache, out_dim=out_dim)

    def effective_sample_size(self, cache: Dict[str, Any]) -> Tensor:
        return torch.as_tensor(cache["norm_effective_sample_size"])

    def jvp(self, cache, v: Tensor, out_dim=None):
        return -self.analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def vjp(self, cache, w: Tensor, out_dim=None):
        return -self.analytic_vjp_from_cache(cache, w, out_dim=out_dim)

    def jacobian(self, cache, out_dim=None):
        return -self.analytic_jacobian_from_cache(cache, out_dim=out_dim)

    def dense(self, cache, out_dim=None):
        return self.analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def diag(self, cache, out_dim=None):
        return self.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)
# endregion Hard-normalized tilted-density adaptor

# ------------------------------------------------------------
# region Auto-selection utilities
# ------------------------------------------------------------
def _q(v: Tensor, p: float) -> Tensor: return torch.quantile(v.reshape(-1), p)
def _dyn(v: Tensor) -> float:
    v = v.abs().reshape(-1); q1 = _q(v, 0.01); q9 = _q(v, 0.99)
    return (q9 / (q1 + torch.finfo(v.dtype).eps)).item()
def _frac(v: Tensor, pred: Tensor) -> float: return (pred.to(v.dtype).mean()).item()

def _looks_01_bounded(x: Tensor, tol: float = 5e-3) -> bool:
    m, M = torch.min(x), torch.max(x)
    return (m >= -tol) and (M <= 1.0 + tol)

def _choose_tau(x: Tensor, q: float, floor: float) -> float:
    tau = float(_q(x.abs(), q).item()); return max(tau, floor)

def _robust_skew(v: Tensor) -> float:
    v = v.reshape(-1)
    m  = torch.median(v)
    q1 = _q(v, 0.25); q3 = _q(v, 0.75); iqr = (q3 - q1).abs() + 1e-12
    q10 = _q(v, 0.10); q90 = _q(v, 0.90)
    s = (((q90 + q10) * 0.5) - m) / iqr
    return float(s.abs().item())

def _best_yj_lambda(y: Tensor, lam_lo=-1.5, lam_hi=2.5, steps=17) -> float:
    grid = torch.linspace(lam_lo, lam_hi, steps=steps, device=y.device, dtype=y.dtype)
    best_s, best_l = float("inf"), 0.0
    for lam in grid:
        t = YeoJohnsonTransform(float(lam))(y)
        s = _robust_skew(t)
        if s < best_s: best_s, best_l = s, float(lam)
    return best_l

def _dev_dt_of(module: torch.nn.Module):
    p = next(module.parameters())
    return p.device, p.dtype
# endregion Auto-selection utilities

# ------------------------------------------------------------
# region Automated builders
# ------------------------------------------------------------
# ---------- per-feature input transforms (with reporting) ----------
def make_auto_input_provider(provider: torch.nn.Module,
                             dataloader,
                             *,
                             prefer_log_if_positive: bool = True,
                             dr_thresh: float = 3.0,
                             tau_q: float = 0.20,
                             tau_floor: float = 1e-6,
                             detect_01: bool = True,
                             overrides: Optional[dict[int, _ElementwiseTransform]] = None,
                             force: Optional[_ElementwiseTransform] = None,
                             report: bool = True,
                             logger = print
                             ) -> torch.nn.Module:
    xb, _ = next(iter(dataloader))
    dev, dt = _dev_dt_of(provider)
    xb = xb.to(dev).to(dt)
    D = xb.shape[1]
    if force is not None:
        T = [force for _ in range(D)]
        if overrides:
            for j, tr in overrides.items():
                if 0 <= j < D: T[j] = tr
        wrap = InputTransformAdaptor(provider, feature_transforms=T)
        wrap._auto_meta = dict(kind="inputs",
                               names=[t.name for t in T],
                               dyn=[float('nan')]*D,
                               pos_frac=[None]*D,
                               forced=True)
        if report:
            cols = ", ".join(f"x{j}:{T[j].name}" for j in range(D))
            logger(f"[auto-x] FORCED {cols}")
        return wrap
    T: List[_ElementwiseTransform] = []
    metas = []
    for j in range(D):
        if overrides and (j in overrides):
            tr = overrides[j]; T.append(tr); metas.append((j, tr.name, math.nan, None)); continue
        xj = xb[:, j]
        pos_frac = _frac(xj, xj > 0.0)
        dyn = _dyn(xj)
        if detect_01 and _looks_01_bounded(xj):
            near_edges = _frac(xj, (xj < 0.02) | (xj > 0.98)) > 0.02
            tr = Logit01Transform() if near_edges else IdentityTransform()
        elif (pos_frac == 1.0) and prefer_log_if_positive and dyn >= dr_thresh:
            tr = LogTransform()
        elif dyn >= dr_thresh:
            tr = AsinhTransform(_choose_tau(xj, tau_q, tau_floor))
        else:
            tr = IdentityTransform()
        T.append(tr); metas.append((j, tr.name, dyn, pos_frac))
    wrap = InputTransformAdaptor(provider, feature_transforms=T)
    # attach metadata
    wrap._auto_meta = dict(kind="inputs",
                           names=[t.name for t in T],
                           dyn=[m[2] for m in metas],
                           pos_frac=[m[3] for m in metas])
    if report:
        cols = ", ".join(f"x{j}:{name}" for (j,name,_,_) in metas)
        logger(f"[auto-x] {cols}")
    return wrap

# ---------- target transform (with optional exp link) + reporting ----------
def make_auto_target_provider(provider: torch.nn.Module,
                              dataloader,
                              *,
                              prefer_log_if_positive: bool = True,
                              dr_thresh: float = 3.0,
                              tau_q: float = 0.20,
                              tau_floor: float = 1e-6,
                              try_yeo_johnson: bool = True,
                              link_if_log: bool = True,
                              log_eps_if_link: float = 0.0,
                              eps_log: float = 1e-12,
                              force: Optional[_ElementwiseTransform] = None,
                              report: bool = True,
                              logger = print
                              ) -> torch.nn.Module:
    _, yb = next(iter(dataloader))
    dev, dt = _dev_dt_of(provider)
    y = yb.to(dev).to(dt)
    if force is not None:
        dyn_for_report = _dyn(y)
        all_pos_for_report = _frac(y, y > 0.0) == 1.0
        wrap = TransformedTargetAdaptor(provider, transform=force)
        wrap._auto_meta = dict(kind="target",
                               name=force.name,
                               dyn=dyn_for_report,
                               all_pos=all_pos_for_report,
                               link=None,
                               forced=True)
        if report: logger(f"[auto-y] FORCED t={force.name}")
        return wrap
    all_pos = _frac(y, y > 0.0) == 1.0
    dyn = _dyn(y)
    link_name = None
    if all_pos and prefer_log_if_positive and dyn >= dr_thresh:
        if link_if_log:
            provider = OutputLinkAdaptor(provider, ExpLink())
            t = LogTransform(eps=log_eps_if_link)  # keep g'(u)*t'(f) ≡ 1
            link_name = "exp"
        else:
            t = LogTransform(eps=eps_log)
    elif dyn >= dr_thresh:
        t = AsinhTransform(_choose_tau(y, tau_q, tau_floor))
    else:
        t = YeoJohnsonTransform(_best_yj_lambda(y)) if try_yeo_johnson else IdentityTransform()
    wrap = TransformedTargetAdaptor(provider, transform=t)
    # attach metadata
    wrap._auto_meta = dict(kind="target", name=t.name, dyn=dyn, all_pos=all_pos, link=link_name)
    if report:
        logger(f"[auto-y] t={t.name}, dyn≈{dyn:.3g}, all_pos={all_pos}, link={link_name or 'none'}")
    return wrap
# endregion Automated builders

# ------------------------------------------------------------
# region Utilities
# ------------------------------------------------------------

@torch.no_grad()
def validation_metrics(provider: torch.nn.Module, dataloader, device=None):
    if device is None: device, _ = _dev_dt_of(provider)
    dt = next(provider.parameters()).dtype
    sse_t = 0.0; wsum_t = 0.0
    sse_lin = 0.0; l1_lin = 0.0; n_lin = 0
    for xb, yb in dataloader:
        x = xb.to(device).to(dt); y = yb.to(device).to(dt)
        # transformed-space residuals and weights
        c = provider.build_cache((x, y))
        rt = provider.residuals(c)                # transformed residuals
        w  = c.get("sample_weights", None)
        if w is None:
            sse_t  += (rt*rt).sum().item()
            wsum_t += rt.numel()
        else:
            # broadcast-safe
            w_s = w if w.ndim == rt.ndim else w.view(rt.shape)
            sse_t  += (w_s * (rt*rt)).sum().item()
            wsum_t += w.sum().item()
        # original-space residuals (linear y − f)
        f_lin = provider.provider(x)              # child of TTA returns linear-space f
        r  = y - f_lin
        sse_lin += (r*r).sum().item()
        l1_lin  += r.abs().sum().item()
        n_lin   += r.numel()
    return dict(
        chisq_trans_sum=sse_t,
        chisq_trans_per_elem=(sse_t / max(wsum_t, 1.0)),
        sse_lin=sse_lin,
        mse_lin=(sse_lin / max(n_lin, 1)),
        mae_lin=(l1_lin / max(n_lin, 1)),
        n=n_lin
    )

def describe_provider_stack(p: torch.nn.Module) -> str:
    lines=[]
    def rec(n, d=0):
        ind="  "*d; nm=n.__class__.__name__
        lines.append(f"{ind}- {nm}")
        if isinstance(n, InputTransformAdaptor) and hasattr(n, "_auto_meta"):
            names=n._auto_meta["names"]; lines.append(f"{ind}    x: {', '.join(names)}")
        if isinstance(n, OutputLinkAdaptor):
            lines.append(f"{ind}    link: {n.link.name}")
        if isinstance(n, TransformedTargetAdaptor):
            lines.append(f"{ind}    y: {n.transform.name}")
        if hasattr(n, "provider"): rec(n.provider, d+1)
    rec(p); return "\n".join(lines)
# endregion Utilities
