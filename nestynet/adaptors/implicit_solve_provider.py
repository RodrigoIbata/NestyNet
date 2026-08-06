# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Implicit Solve Provider Base Class
==================================

Base class for providers that use implicit differentiation through root solves.
This provides a common contract for:
- ActionAnglesImplicitProvider (action-angle variables)
- HJImplicitProvider (Hamilton-Jacobi constraints) [future]
- Any other implicit constraint system

The key insight is that many physics problems involve implicit equations:
    F(x, p) = 0
where x depends on parameters p through an implicit solve. The derivatives
dx/dp are computed via implicit differentiation:
    dx/dp = -(∂F/∂x)⁻¹ · (∂F/∂p)

This base class standardizes:
- Cache structure with 'root_solve' contract
- Canonical residual convention: r = y - f, so J_r = -df/dp
- JVP/VJP through the implicit solve
- Integration with ResidualTransformAdaptor for composed residuals
"""

from abc import abstractmethod
from typing import Any, Dict, Optional

import torch
from torch import Tensor

from nestynet.adaptors.adaptors import SegmentedAdaptor


class ImplicitSolveProvider(SegmentedAdaptor):
    """
    Base class for providers with implicit differentiation through root solves.

    This class provides the common infrastructure for computing derivatives
    through implicit equations. Subclasses implement the physics-specific
    parts: the root equation, the Hessian structure, and the solve.

    Cache Contract
    --------------
    Subclasses must populate these cache entries in _build_implicit_cache():

    - "root_solve": ImplicitSolveCache object with solve() and solve_T() methods
    - "fcache": Base model cache at the solve point
    - "f" / "y_pred": The forward prediction f(x; p)
    - Any physics-specific entries (e.g., "HJJ" for action-angles)

    The base class then computes and caches:
    - "J_r": Explicit Jacobian ∂(y-f)/∂p = -df/dp

    Sign Convention
    ---------------
    We use the residual convention throughout:
    - Residuals: r = y - f  (data minus prediction)
    - Jacobian: J_r = ∂r/∂p = -∂f/∂p
    - JVP: returns -df/dp · v
    - VJP: returns -(df/dp)ᵀ · w

    This convention ensures clean composition with ResidualTransformAdaptor.

    Subclass Requirements
    ---------------------
    Subclasses must implement:

    1. _build_implicit_cache(cache, data, segments) -> None
       Populate cache with root_solve, fcache, and physics-specific entries.

    2. _compute_df_dp(cache) -> Tensor
       Compute the full Jacobian df/dp, shape (B, O_canonical, P).

    3. _implicit_jvp_f(cache, v) -> Tensor
       Compute df/dp · v efficiently (without forming full Jacobian).
       Returns shape (B, O_canonical).

    4. _implicit_vjp_f(cache, u) -> Tensor
       Compute (df/dp)ᵀ · u efficiently.
       Returns shape (O_model, P_per_output) in OSTP order.

    5. Nout_canonical (property or attribute)
       Number of canonical outputs (e.g., 6 for (θ, J)).
    """

    # Subclasses should set this
    Nout_canonical: int = 0

    # Disable linear refinement - input data shape differs from model input shape
    has_linear_params = False

    def linear_refinement(self, residual_modules, *, device, lam_LM, ridge_val=1e-8):
        """Linear refinement is disabled for implicit solve providers.

        The input data shape (e.g., toy coordinates) differs from the model's
        input shape (e.g., transformed features), so standard linear refinement
        doesn't apply.
        """
        return None, None

    def __init__(self, base_model, dataloader=None, device=None, **kw):
        super().__init__(base_model, **kw)
        self.dataloader = dataloader
        if device is not None:
            self.to(device)
        self.Nout_r = self.Nout_canonical

    # ---------------------------------------------------------------------
    # torch.nn.Module API
    # ---------------------------------------------------------------------
    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        """Return the canonical prediction f(x).

        Notes
        -----
        ``ImplicitSolveProvider`` subclasses define their forward map via
        :meth:`_forward`.  The parent :class:`~nestynet.adaptors.adaptors.SegmentedAdaptor`
        implementation would otherwise call the wrapped *base generating-function*
        model directly, which is **not** what we want for implicit providers.

        Keeping this override is essential when composing with adaptors such as
        :class:`~nestynet.adaptors.residuals_adaptor.ResidualTransformAdaptor`,
        which expects ``provider(x)`` to return the prediction used in residuals.
        """
        return self._forward(x)

    # -------------------------------------------------------------------------
    # Abstract methods - subclasses must implement
    # -------------------------------------------------------------------------

    @abstractmethod
    def _build_implicit_cache(
        self, cache: Dict[str, Any], data, segments: Optional[Tensor]
    ) -> None:
        """
        Build the implicit solve cache entries.

        This method should populate:
        - cache["root_solve"]: ImplicitSolveCache with solve() and solve_T()
        - cache["fcache"]: Base model cache at the solve point
        - Any physics-specific entries needed for JVP/VJP

        Parameters
        ----------
        cache : dict
            Cache dict to populate (already contains "x", "y", "y_pred", etc.)
        data : tuple
            Input data (x, y) or (x, y, y_sigma)
        segments : Tensor or None
            Segment indices for optimization
        """
        pass

    @abstractmethod
    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """
        Compute the full Jacobian df/dp using implicit differentiation.

        Returns
        -------
        df_dp : Tensor
            Shape (B, O_canonical, P) - Jacobian of f w.r.t. parameters
        """
        pass

    @abstractmethod
    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """
        Compute df/dp · v using implicit differentiation (matrix-free).

        Parameters
        ----------
        v : Tensor
            Parameter tangent vector, shape (P,)

        Returns
        -------
        df : Tensor
            Shape (B, O_canonical) - tangent in canonical output space
        """
        pass

    @abstractmethod
    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """
        Compute (df/dp)ᵀ · u using implicit differentiation.

        Parameters
        ----------
        u : Tensor
            Cotangent in canonical output space, shape (B, O_canonical)

        Returns
        -------
        grad : Tensor
            Shape (O_model, P_per_output) in OSTP order
        """
        pass

    @abstractmethod
    def _forward(self, x: Tensor) -> Tensor:
        """
        Forward pass: compute f(x; p).

        Parameters
        ----------
        x : Tensor
            Input, shape (B, N_in)

        Returns
        -------
        f : Tensor
            Prediction, shape (B, O_canonical)
        """
        pass

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """
        Optional hook: subclasses can compute f(x) and stash intermediates into cache.

        This is useful when the forward pass computes quantities (like J_pred)
        that are also needed by _build_implicit_cache, avoiding redundant computation.

        Default behavior just calls _forward(x).

        Parameters
        ----------
        x : Tensor
            Input, shape (B, N_in)
        cache : dict
            Cache dict to populate with intermediates

        Returns
        -------
        f : Tensor
            Prediction, shape (B, O_canonical)
        """
        return self._forward(x)

    # -------------------------------------------------------------------------
    # Provider API - common implementation
    # -------------------------------------------------------------------------

    def build_cache(self, data, **kw):
        """Build cache for optimization."""
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")

        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        segments = kw.get("segments", None)

        cache: Dict[str, Any] = {
            "x": x,
            "y": y,
            "y_sigma": y_sigma,
            "O": self.Nout_r,
        }

        # Forward pass (may populate cache with intermediates)
        y_pred = self._forward_with_cache(x, cache)
        cache.update({
            "y_pred": y_pred,
            "f": y_pred,          # ResidualTransformAdaptor expects 'f'
            "y_hat": y_pred,      # ResidualsModule.eval_batch convenience
        })

        if segments is None:
            return cache

        # Build implicit solve cache (subclass-specific)
        cache["segments"] = segments
        self._build_implicit_cache(cache, data, segments)

        # Compute explicit Jacobian: J_r = ∂(y-f)/∂p = -df/dp
        df_dp = self._compute_df_dp(cache)
        J_r = -df_dp

        P_loc = int(J_r.size(-1))
        cache.update({
            "J_r": J_r.contiguous(),
            "S": 1,
            "Pseg": P_loc,
            "SegmentedModel": False,
        })
        return cache

    def residuals(self, cache, data, *, track_grad: bool = False):
        """Compute canonical residuals r = y - f."""
        x, y = data[0], data[1]
        if track_grad:
            with torch.set_grad_enabled(True):
                f = self._forward(x)
                return y - f
        return (y - cache["y_pred"]).detach()

    def residuals_lm(self, _p, model_fn, data, track_grad: bool = False):
        """Compute residuals for LM with model function."""
        x, y = data[0], data[1]
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def jvp(self, cache, v, out_dim: Optional[int] = None):
        """
        Compute JVP: J_r · v = -df/dp · v.

        Returns shape (B, O_canonical) or (B,) if out_dim specified.
        """
        if cache.get("segments", None) is None:
            raise RuntimeError("JVP requested without segments")

        df = self._implicit_jvp_f(cache, v)  # (B, O_canonical)

        if out_dim is None:
            return -df
        return -df[..., out_dim]

    def vjp(self, cache, w, out_dim: Optional[int] = None):
        """
        Compute VJP: J_rᵀ · w = -(df/dp)ᵀ · w.

        When out_dim is None, w has shape (B, O_canonical) and we return
        the accumulated gradient.

        When out_dim is specified, w has shape (B,) and we compute the
        gradient for that single output dimension.
        """
        if cache.get("segments", None) is None:
            raise RuntimeError("VJP requested without segments")

        if out_dim is None:
            # w has shape (B, O_canonical)
            # VJP accumulates gradients across all outputs
            return -self._implicit_vjp_f(cache, w)

        # out_dim specified: build u in canonical space
        B = cache["y_pred"].shape[0]
        u = torch.zeros(
            B, self.Nout_canonical,
            device=cache["y_pred"].device,
            dtype=cache["y_pred"].dtype
        )
        u[..., int(out_dim)] = w

        return -self._implicit_vjp_f(cache, u)

    def jacobian(self, cache, out_dim: Optional[int] = None) -> Tensor:
        """Return the cached explicit Jacobian."""
        J = cache["J_r"]
        if out_dim is None:
            return J
        return J[:, int(out_dim):int(out_dim) + 1, :]

    def diag(self, cache, out_dim: Optional[int] = None) -> Tensor:
        """Compute diag(JᵀJ)."""
        J = self.jacobian(cache, out_dim)
        return (J.reshape(-1, J.size(-1)).square()).sum(0, keepdim=True)

    def dense(self, cache, out_dim: Optional[int] = None) -> Tensor:
        """Compute JᵀJ."""
        J = self.jacobian(cache, out_dim)
        B, O, P = J.shape
        J_flat = J.reshape(B * O, P)
        return J_flat.T @ J_flat
