# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import nestynet

# def _infer_device(module: torch.nn.Module, fallback: torch.device) -> torch.device:
#     """Return the device of the first Parameter or `fallback` if none exist."""
#     for p in module.parameters(recurse=True):
#         return p.device
#     return fallback

def _infer_device(module, default_device):
    try:
        it = module.parameters(recurse=True)
    except TypeError:
        # fallback for custom modules that don't accept 'recurse'
        it = module.parameters()
    for p in it:
        return p.device
    return default_device

def get_detailed_dims(bm: 'nestynet.nets.Segmented_Base_Model'): # Use string hint
    """Helper to get consistent dimensional counts from the base model."""
    S = bm.num_segments
    O = bm.Nout_size
    Nx = bm.Nx_size
    W = bm.seg_width # For G_Model, this is well-defined.

    if bm.K_Hermitian: # This path is NOT taken for G_Model
        Na_ps = 1  # Params for A per (Output, Segment)
        Nb_ps = Nx # Params for B per (Output, Segment)
        NK_ps = Nx * (Nx + 1) // 2 # Params for K per (Output, Segment)
    else: # G_Model path (K_Hermitian is False)
        Na_ps = W
        Nb_ps = W
        NK_ps = W * Nx

    Psm_ps = Na_ps + Nb_ps + NK_ps # Total params for one (Output, Segment) pair, A+B+K

    # Total parameters for each type block in TSOP order
    total_A_params = S * O * Na_ps
    total_B_params = S * O * Nb_ps
    total_K_params = S * O * NK_ps
    P_total = total_A_params + total_B_params + total_K_params

    return {
        'S': S, 'O': O, 'Nx': Nx, 'W': W, 'K_H': bm.K_Hermitian,
        'Na_ps': Na_ps, 'Nb_ps': Nb_ps, 'NK_ps': NK_ps,
        'Psm_ps': Psm_ps,
        'P_total': P_total
    }

class TraceFastpathMixin:
    """Expose grad_grad_trace_* from .base_model/.model when present (no boilerplate)."""
    __slots__ = ()
    _TRACE_NAMES = (
        'grad_grad_trace_from_cache',
        'grad_grad_trace_analytic_jvp_from_cache',
        'grad_grad_trace_analytic_vjp_from_cache',
        'grad_grad_trace_analytic_Hessian_from_cache',
        'grad_grad_trace_analytic_Hessian_diag_from_cache',
    )
    def _kernel(self):
        k = getattr(self, 'base_model', None)
        return k if k is not None else getattr(self, 'model', None)
    def __getattr__(self, name):
        if name in self._TRACE_NAMES:
            k = self._kernel()
            if k is not None and hasattr(k, name):
                return getattr(k, name)  # forward exact base implementation
        raise AttributeError(f"{type(self).__name__} has no attribute {name}")

class _TraceKernelView:
    def __init__(self, target):
        # target can be a model or an adaptor
        self.target = target
        self.base   = getattr(target, 'base_model', getattr(target, 'model', target))

    @staticmethod
    def _is_cache_sensitive(name):
        return isinstance(name, str) and name.endswith('_from_cache')

    # --- shape helpers ---
    @property
    def Nx_size(self):   return getattr(self.target, 'Nx_size', getattr(self.base, 'Nx_size'))
    @property
    def Nout_size(self): return getattr(self.target, 'Nout_size', getattr(self.base, 'Nout_size'))
    @property
    def num_segments(self):
        return getattr(self.target, 'num_segments',
               getattr(self.base, 'num_segments', None))

    # --- dynamic resolver ---
    def _get(self, name):
        if hasattr(self.target, name):
            return getattr(self.target, name)

        # Cache-bound derivative helpers must be implemented by the wrapper
        # itself. Falling back through ``.model`` / ``.base_model`` is only
        # valid when the wrapper reuses the exact same cache contract, which is
        # not generally true for transform/composition adaptors.
        if self.target is not self.base and self._is_cache_sensitive(name):
            return None

        if hasattr(self.base, name):
            return getattr(self.base, name)
        return None

    # --- core calls (prefer (x,y) tuple for caches) ---
    def build_cache(self, data, *, segments=None):
        fn = self._get('build_cache')
        if fn is None:
            raise RuntimeError("Kernel needs a build_cache((x,y), segments=...)")
        try:    return fn(data, segments=segments)
        except TypeError:
            # some versions don’t accept segments kw
            return fn(data)

    def forward(self, x):    return self._get('forward')(x)
    def grad(self, x):       return self._get('grad')(x)
    def grad_grad(self, x):  return self._get('grad_grad')(x)

    # --- full Hessian map (always assumed present on segmented models) ---
    def gg_jvp(self, cache, v, out_dim=None):
        return self._get('grad_grad_analytic_jvp_from_cache')(cache, v, out_dim)
    def gg_vjp(self, cache, w4, out_dim=None):
        return self._get('grad_grad_analytic_vjp_from_cache')(cache, w4, out_dim)
    def gg_H(self, cache, out_dim=None):
        return self._get('grad_grad_analytic_Hessian_from_cache')(cache, out_dim)
    def gg_Hdiag(self, cache, out_dim=None):
        return self._get('grad_grad_analytic_Hessian_diag_from_cache')(cache, out_dim)

    # --- trace fast-path (optional) ---
    def has_trace(self):
        return all(self._get(n) is not None for n in (
            'grad_grad_trace_from_cache',
            'grad_grad_trace_analytic_jvp_from_cache',
            'grad_grad_trace_analytic_vjp_from_cache',
            'grad_grad_trace_analytic_Hessian_from_cache',
            'grad_grad_trace_analytic_Hessian_diag_from_cache'))

    def tr_val(self, cache, out_dim=None):
        return self._get('grad_grad_trace_from_cache')(cache, out_dim)
    def tr_jvp(self, cache, v, out_dim=None):
        return self._get('grad_grad_trace_analytic_jvp_from_cache')(cache, v, out_dim)
    def tr_vjp(self, cache, w, out_dim=None):
        return self._get('grad_grad_trace_analytic_vjp_from_cache')(cache, w, out_dim)
    def tr_H(self, cache, out_dim=None):
        return self._get('grad_grad_trace_analytic_Hessian_from_cache')(cache, out_dim)
    def tr_Hdiag(self, cache, out_dim=None):
        return self._get('grad_grad_trace_analytic_Hessian_diag_from_cache')(cache, out_dim)

    # --- convenience: expose trace helpers directly (needed by some PDE adaptors) ---
    def __getattr__(self, name):
        # Allow callers to use e.g. ``Kern.grad_grad_trace_from_cache`` directly.
        if name in TraceFastpathMixin._TRACE_NAMES:
            fn = self._get(name)
            if fn is not None:
                return fn
        raise AttributeError(f"{type(self).__name__} has no attribute {name}")
