# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
AbsOutputAdaptor: Wraps any model to guarantee positive output via |f(x)|

For a base model f(x,θ), this computes g(x,θ) = |f(x,θ)|.

Key property: The Gauss-Newton Hessian is IDENTICAL to the base model!
  - J_g = sign(f) · J_f
  - (J_g)ᵀ J_g = J_fᵀ · sign²(f) · J_f = J_fᵀ · J_f  (since sign² = 1)

So we only need to:
  - Forward: wrap output in torch.abs()
  - JVP/VJP: multiply by sign(f)
  - Hessian: use base model's Hessian unchanged
"""


import torch


class AbsOutputAdaptor(torch.nn.Module):  # Implicitly satisfies LAProvider protocol
    """
    Wraps any provider to guarantee positive output via absolute value.

    Given base provider with output f(x,θ), computes g(x,θ) = |f(x,θ)|.

    This is useful for density estimation where we need g ≥ 0 everywhere,
    but want the flexibility of the base model to use positive/negative
    parameters for constructive/destructive interference.

    Example:
        base_model = NestyNet_Model("G_Model", ...)
        base_adaptor = SegmentedAdaptor(base_model)
        abs_adaptor = AbsOutputAdaptor(base_adaptor)

        # Now abs_adaptor(x) is guaranteed ≥ 0
    """

    def __init__(self, base_provider):
        """
        Parameters
        ----------
        base_provider : torch.nn.Module
            The base provider (e.g., SegmentedAdaptor) to wrap.
            Must implement analytic_jvp_from_cache, analytic_vjp_from_cache,
            and analytic_Hessian_from_cache.
        """
        super().__init__()
        self.base_provider = base_provider
        self._params_relocated_to_owner = getattr(base_provider, '_params_relocated_to_owner', False)

    def parameters(self, recurse=True):
        """Forward parameter queries to base provider"""
        return self.base_provider.parameters(recurse=recurse)

    def named_parameters(self, prefix='', recurse=True):
        """Forward named parameter queries to base provider"""
        return self.base_provider.named_parameters(prefix=prefix, recurse=recurse)

    def forward(self, x):
        """
        Forward pass: |f(x)|
        """
        f = self.base_provider(x)
        return torch.abs(f)

    def build_cache(self, data, *, segments=None):
        """
        Build cache for analytic derivatives.

        We need to store:
        - Base model's cache
        - The raw output f (before abs) to compute sign(f)
        """
        cache = self.base_provider.build_cache(data, segments=segments)

        # Compute raw output and its sign
        if isinstance(data, (tuple, list)):
            x = data[0]
        else:
            x = data

        with torch.no_grad():
            f_raw = self.base_provider(x)  # Raw output before abs
            sign_f = torch.sign(f_raw)     # Sign for derivatives

        cache['f_raw'] = f_raw
        cache['sign_f'] = sign_f

        return cache

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        JVP: J_g · v = sign(f) · (J_f · v)

        Where J_g is Jacobian of |f| and J_f is Jacobian of f.
        """
        # Get base provider's JVP (which might add a negative sign for residuals)
        jvp_base = self.base_provider.jvp(cache, v, out_dim=out_dim)

        # Multiply by sign(f)
        sign_f = cache['sign_f']  # [B, O] or [B]

        if out_dim is not None:
            # jvp_base shape: [B]
            # sign_f shape: [B, O] -> select output dim
            if sign_f.ndim == 2:
                sign_f = sign_f[:, out_dim]
            result = sign_f * jvp_base
        else:
            # jvp_base shape: [B, O]
            # sign_f shape: [B, O]
            result = sign_f * jvp_base

        return result

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        VJP: J_gᵀ · v = J_fᵀ · (sign(f) · v)

        We need to multiply v by sign(f) first, then apply base VJP.
        """
        sign_f = cache['sign_f']  # [B, O] or [B]

        # Multiply v by sign(f)
        if out_dim is not None:
            # v shape: [B] or [B, 1]
            # sign_f shape: [B, O] -> select output dim
            if sign_f.ndim == 2:
                sign_f_selected = sign_f[:, out_dim]
            else:
                sign_f_selected = sign_f
            v_weighted = v * sign_f_selected
        else:
            # v shape: [B, O]
            # sign_f shape: [B, O]
            v_weighted = v * sign_f

        # Apply base provider's VJP (which might add negative sign for residuals)
        result = self.base_provider.vjp(cache, v_weighted, out_dim=out_dim)

        return result

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Gauss-Newton Hessian: J_gᵀ J_g = J_fᵀ J_f

        Due to sign²(f) = 1, the Hessian is identical to the base model!
        """
        return self.base_provider.analytic_Hessian_from_cache(cache, out_dim=out_dim)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Diagonal of Gauss-Newton Hessian: diag(J_gᵀ J_g) = diag(J_fᵀ J_f)

        Since Hessian is identical, diagonal is also identical.
        """
        return self.base_provider.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

    def blocks(self, block_size=None, shuffle=False):
        """Forward blocks query to base provider"""
        return self.base_provider.blocks(block_size=block_size, shuffle=shuffle)

    def num_parameters(self):
        """Total number of parameters"""
        return self.base_provider.num_parameters()

    # ===================================================================
    # LAProvider protocol methods
    # ===================================================================

    @property
    def n_params(self):
        """Number of parameters"""
        return self.base_provider.n_params

    @property
    def n_outputs(self):
        """Number of outputs"""
        return self.base_provider.n_outputs

    def pre_block(self, block, *, theta=None):
        """Pre-block hook"""
        return self.base_provider.pre_block(block, theta=theta)

    def residuals(self, cache, data, track_grad=False):
        """Compute residuals: y - |f(x)|"""
        # Get base residuals: y - f(x)
        # We want: y - |f(x)|
        # If we have y_target and f_raw, then:
        #   residual = y_target - |f_raw|

        # The base provider computes: y_target - f_raw
        # We need the raw f value from cache
        f_raw = cache['f_raw']

        # Recompute: y_target - |f_raw|
        # y_target = base_residual + f_raw
        base_residual = self.base_provider.residuals(cache, data, track_grad=track_grad)
        y_target = base_residual + f_raw

        return y_target - torch.abs(f_raw)

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        """Compute residuals for LM: y - |f(x)|"""
        # model_fn is a function that computes f(x) from model
        # We need to wrap it to compute |f(x)|

        # Compute base residuals: y - f(x)
        self.base_provider.residuals_lm(_p, model_fn, data, track_grad=track_grad)

        # Get y_target and f_raw
        # base_residual = y - f_raw
        # We want: y - |f_raw|

        # Extract data
        if isinstance(data, (tuple, list)):
            if len(data) >= 2:
                x, y_target = data[0], data[1]
            else:
                x = data[0]
                y_target = None
        else:
            x = data
            y_target = None

        # Compute raw f
        with torch.set_grad_enabled(track_grad):
            f_raw = model_fn(x) if hasattr(model_fn, '__call__') else self.base_provider(x)

        if y_target is not None:
            return y_target - torch.abs(f_raw)
        else:
            return -torch.abs(f_raw)

    def jvp(self, cache, v, out_dim=None):
        """JVP with sign correction"""
        return self.analytic_jvp_from_cache(cache, v, out_dim=out_dim)

    def vjp(self, cache, w, out_dim=None):
        """VJP with sign correction"""
        return self.analytic_vjp_from_cache(cache, w, out_dim=out_dim)

    def dense_jacobian(self, cache):
        """Dense Jacobian (optional)"""
        # Get base Jacobian and multiply rows by sign(f)
        J_base = self.base_provider.dense_jacobian(cache)
        if J_base is None:
            return None

        cache['sign_f']  # [B, O]
        # J_base shape: [B*O, P] or similar
        # Need to multiply each row by corresponding sign
        # This is complex, so return None for now (optimizer will use JVP/VJP)
        return None

    def dense_hessian(self, cache, out_dim=None):
        """Dense Hessian - identical to base due to sign² = 1"""
        return self.base_provider.dense_hessian(cache, out_dim=out_dim)
