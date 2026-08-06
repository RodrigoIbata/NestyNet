# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.adaptors.adaptors import LAProvider
from nestynet.optimizer.registry import provider_offset


class LossAdaptor(torch.nn.Module, LAProvider):
    """
    Decorates *one* existing LAProvider (SegmentedAdaptor, AutogradAdaptor, ...)
    with an element-wise residual transformation  r = φ(f,y).

        J_r =  (dphi/df) * J_f => {   J_r.v = S.(J_f.v)      (jvp)
                                  { J_r.T.w = J_f.T.(S.T.w)  (vjp)

    where
        S(f,y) = ∂φ/∂f  is the diagonal scaling

    All heavy linear-algebra (explicit JTJ, matrix-free JTJ) is already implemented
    by our machinery for J_f; we only have to inject the diagonal scaling

    Parameters
    ----------
    base        : underlying LAProvider     (has analytic jvp/vjp/...)
    phi         : Callable(f,y) -> r        residual function
    dphi_df     : Callable(f,y) -> S        same shape as f  (∂φ/∂f)
    """
    def __init__(self, base, phi, dphi_df):
        torch.nn.Module.__init__(self)          # <- make it a real module
        self.base = base                        # the wrapped LAProvider
        self.phi  = phi
        self.Sfun = dphi_df

    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        pass

    # --------------------------------------------------------------- #
    # make attribute look-ups fall through to the wrapped provider    #
    # (so prefixes like  'P_Model'  resolve correctly)                #
    # --------------------------------------------------------------- #
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    # minimal forward pass - used only by functional_call
    def forward(self, x, *a, **k):
        # most LAProviders expose the underlying nn.Module as `.model`
        if hasattr(self.base, "model"):
            return self.base.model(x, *a, **k)
        # fall back: assume the provider itself is callable
        return self.base(x, *a, **k)

    # ---------------------------------------------------------------- #
    # bookkeeping helpers for the optimiser                            #
    # ---------------------------------------------------------------- #
    def named_parameters(self, *a, **k):  return self.base.named_parameters(*a, **k)
    def named_buffers   (self, *a, **k):  return self.base.named_buffers   (*a, **k)
    def num_parameters  (self)          : return self.base.num_parameters()

    # ------------------------------------------------------------------#
    # cache = base.cache  plus  f, S                                    #
    # ------------------------------------------------------------------#
    def build_cache(self, data, **kw):
        cache = self.base.build_cache(data, **kw)
        f, y       = cache['f'], cache['y']
        S          = self.Sfun(f, y)              # [B, O]
        cache.update(
            r              = self.phi(f, y),
            dphi_df        = S,                   # for jvp / vjp
            sample_weights = S**2                 # for analytic JTJ
        )
        return cache

    # ------------------------------------------------------------------#
    # residuals for matrix-free paths (cache is mandatory)               #
    # ------------------------------------------------------------------#
    def residuals(self, cache, data_unused=None, track_grad=False):
        r = cache['r']
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------#
    # residuals_lm for explicit JᵀJ construction (no cache)              #
    # ------------------------------------------------------------------#
    def residuals_lm(self, _p_unused, model_fn, data, *, track_grad=False):
        """
        Signature must be  (p_dummy, model_fn, (x,y), track_grad=False)
        where `model_fn(x)` already uses the right parameters.
        """
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = self.phi(f, y)
        return r if track_grad else r.detach()

    def grad(self, cache, out_dim=None):
        return self.base.grad(cache, out_dim)

    # ------------------------------------------------------------------#
    # analytic J·v  and  Jᵀ·w                                           #
    # ------------------------------------------------------------------#
    def jvp(self, cache, v, out_dim=None):
        # J_r v = S * (J_f v) = -S * (J_base * v)
        S   = cache['dphi_df']
        if out_dim is not None:            # matrix-free GN gives one column
            S = S[..., out_dim:out_dim+1]  # (B,1)
        JfV = self.base.jvp(cache, v, out_dim)          # shape like f ...
        # Match S shape to JfV: some models return (B,) others (B,1) for out_dim
        if S.dim() != JfV.dim():
            S = S.reshape_as(JfV)
        return -S * JfV

    def vjp(self, cache, w, out_dim=None):
        # Jᵀ w = J_fᵀ (Sᵀ w) = -J_baseᵀ (Sᵀ w)
        S   = cache['dphi_df']
        if out_dim is not None:
            S = S[..., out_dim:out_dim+1]  # (B,1)
        # Match S shape to w: some models return (B,) others (B,1)
        if S.dim() != w.dim():
            S = S.reshape_as(w)
        return -self.base.vjp(cache, S * w, out_dim)

    def dense(self, cache, out_dim=None):
        return self.base.dense(cache, out_dim)

    def diag (self, cache, out_dim=None):
        return self.base.diag (cache, out_dim)

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        hook = getattr(self.base, "spla_parameter_blocks", None)
        if not callable(hook):
            return []
        return hook(cache, solved_context)

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        hook = getattr(self.base, "spla_atomic_hinges", None)
        if not callable(hook):
            return [], {}
        return hook(cache, solved_context)

    def spla_normal_matmat(self, cache, V, *, out_dim=None, row_weight=None, row_weight_scalar=None):
        hook = getattr(self.base, "spla_normal_matmat", None)
        if not callable(hook):
            hook = getattr(self.base, "normal_matmat", None)
        if not callable(hook):
            raise AttributeError("base provider has no SPLA normal-matmat hook")
        S = cache.get("dphi_df", None) if isinstance(cache, dict) else None
        rw = row_weight
        if torch.is_tensor(S):
            s2 = S.to(device=S.device, dtype=S.real.dtype).reshape(-1)
            if out_dim is not None and S.ndim >= 2:
                s2 = S[..., int(out_dim)].reshape(-1).to(dtype=S.real.dtype)
            s2 = s2 * s2
            if rw is None:
                rw = s2
            else:
                rw_t = torch.as_tensor(rw, device=s2.device, dtype=s2.dtype).reshape(-1)
                if int(rw_t.numel()) == int(s2.numel()):
                    rw = rw_t * s2
                elif S.ndim >= 2 and int(rw_t.numel()) == int(S.shape[0]):
                    if out_dim is None:
                        rw = rw_t.reshape(-1, 1) * (S.to(dtype=s2.dtype) * S.to(dtype=s2.dtype))
                    else:
                        rw = rw_t * s2
        return hook(cache, V, out_dim=out_dim, row_weight=rw, row_weight_scalar=row_weight_scalar)

    @torch.no_grad()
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
        hook = getattr(self.base, "spla_selected_normal", None)
        if not callable(hook):
            hook = getattr(self.base, "selected_normal", None)
        if not callable(hook):
            return None
        S = cache.get("dphi_df", None) if isinstance(cache, dict) else None
        rw = row_weight
        if torch.is_tensor(S):
            if out_dim is None:
                s2 = S.to(dtype=S.real.dtype)
            else:
                s2 = S[..., int(out_dim)].to(dtype=S.real.dtype).reshape(-1)
            s2 = s2 * s2
            if rw is None:
                rw = s2
            else:
                rw_t = torch.as_tensor(rw, device=s2.device, dtype=s2.dtype)
                if out_dim is None and s2.ndim == 2 and rw_t.ndim == 1 and int(rw_t.numel()) == int(s2.shape[0]):
                    rw = rw_t.reshape(-1, 1) * s2
                else:
                    rw = rw_t.reshape_as(s2) * s2 if int(rw_t.numel()) == int(s2.numel()) else rw_t * s2
        return hook(
            cache,
            selected,
            out_dim=out_dim,
            row_weight=rw,
            row_weight_scalar=row_weight_scalar,
            normalize=normalize,
        )

    def spla_cache_semantics(self, cache=None):
        hook = getattr(self.base, "spla_cache_semantics", None)
        base_sem = dict(hook(cache) if callable(hook) else {})
        hooks = dict(base_sem.get("hooks", {}) or {})
        hooks.update(
            {
                "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
                "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
                "spla_selected_normal": callable(getattr(self, "spla_selected_normal", None)),
                "spla_normal_matmat": callable(getattr(self, "spla_normal_matmat", None)),
            }
        )
        return {
            **base_sem,
            "provider": type(self).__name__,
            "base_provider": type(self.base).__name__,
            "residual_transform": "diagonal_dphi_df",
            "hooks": hooks,
        }

    def blocks(self, block_size=None, shuffle=False):
        # make sure the wrapped adaptor is also registered
        if id(self.base) not in provider_offset and id(self) in provider_offset:
            provider_offset[id(self.base)] = provider_offset[id(self)]

        # now delegate
        yield from self.base.blocks(block_size, shuffle)

class AutoLossAdaptor(LossAdaptor):
    def __init__(self, base, loss_fn,
                 *, second_order=False,
                 keep_sign=False,
                 eps=None):
        super().__init__(base, phi=None, dphi_df=None)
        self.loss_fn      = loss_fn          # must return per‑sample loss; use reduction='none'
        self.second_order = second_order
        self.keep_sign    = keep_sign
        self.eps          = eps

    # ------------------------------------------------------------------
    # LossAdaptor override
    # ------------------------------------------------------------------
    def build_cache(self, data, *, segments=None, **kw):
        cache = self.base.build_cache(data, segments=segments, **kw)

        # --- re‑enable Autograd only where we need it ------------------
        with torch.enable_grad():
            f = cache['f'].detach().requires_grad_()
            y = cache['y']

            loss_el = self.loss_fn(f, y)           # shape (B,O) or (B,)
            if loss_el.ndim == f.ndim - 1:         # scalar per sample?
                loss_el = loss_el.unsqueeze(-1).expand_as(f)

            eps  = self.eps or (10 * torch.finfo(f.dtype).eps)
            rmag = torch.sqrt(2.0 * loss_el.clamp_min(0.) + eps)

            if self.keep_sign:
                g_tmp, = torch.autograd.grad(rmag.sum(), f, create_graph=True)
                r = rmag * g_tmp.sign().detach()
            else:
                r = rmag

            g_f, = torch.autograd.grad(r, f,
                                       grad_outputs=torch.ones_like(r),
                                       create_graph=self.second_order)

            if self.second_order:
                h_diag, = torch.autograd.grad(g_f, f,
                                              grad_outputs=torch.ones_like(g_f))
                W = h_diag.abs().detach()
            else:
                W = g_f.abs().detach() + eps

        # hand everything (detached) to the LM stack
        cache.update(r=r.detach(),
                     dphi_df=g_f.detach(),
                     sample_weights=W)
        return cache
