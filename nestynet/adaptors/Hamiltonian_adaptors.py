# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Hamiltonian Adaptors
====================

Adaptor for action-angle variables with implicit differentiation through
root solves. Uses the ResidualTransform abstraction for clean separation
of residual logic from implicit differentiation.

ActionAnglesImplicitProvider inherits from ImplicitSolveProvider, which
factors out the common implicit differentiation infrastructure.
"""

from typing import Any, Dict, Optional

import torch
from torch import Tensor

import nestynet_extras
from nestynet.adaptors.implicit_solve_provider import ImplicitSolveProvider
from nestynet.adaptors.residuals_adaptor import ResidualTransform, ResidualTransformAdaptor

# ---------------------------------------------------------------------------
# ActionAngle Residual Transforms
# ---------------------------------------------------------------------------

class ActionAngleResidualTransform(ResidualTransform):
    """
    Residual transform for action-angle variables.

    For 3 angles (θ) and 3 actions (J):
    - Full mode (fit_Js_only=False):
        r = [cos(y_θ) - cos(f_θ), sin(y_θ) - sin(f_θ), y_J - f_J]
        Output dimension: 9 (3 cos + 3 sin + 3 actions)
    - Actions only (fit_Js_only=True):
        r = y_J - f_J
        Output dimension: 3

    The JVP/VJP account for the implicit differentiation through the root
    solve, which is provided via the `implicit_jvp` and `implicit_vjp` hooks.
    """

    def __init__(self, fit_Js_only: bool = True):
        self.fit_Js_only = fit_Js_only
        self._n_out = 3 if fit_Js_only else 9

    @property
    def n_outputs(self) -> int:
        return self._n_out

    def residuals(self, y: Tensor, f: Tensor) -> Tensor:
        """Compute action-angle residuals."""
        if self.fit_Js_only:
            return y[..., 3:6] - f[..., 3:6]
        else:
            r_cos = torch.cos(y[..., :3]) - torch.cos(f[..., :3])
            r_sin = torch.sin(y[..., :3]) - torch.sin(f[..., :3])
            r_J = y[..., 3:6] - f[..., 3:6]
            return torch.cat([r_cos, r_sin, r_J], dim=-1)

    def build_cache(self, y: Tensor, f: Tensor) -> Dict[str, Any]:
        """Build cache for JVP/VJP."""
        cache = {"y": y, "f": f}
        if not self.fit_Js_only:
            theta = f[..., :3]
            cache["theta"] = theta
            cache["sin_theta"] = torch.sin(theta)
            cache["cos_theta"] = torch.cos(theta)
        return cache

    def jvp(self, cache: Dict[str, Any], df: Tensor, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute JVP through the residual transform.

        For r = g(y, f):
            dr/dp = (∂g/∂f) · (df/dp)

        The caller provides df = (dθ, dJ) which already includes implicit
        differentiation through the root solve.

        Supports vectorized input where df has shape (..., 6) for batched
        parameter directions (e.g., (B, P, 6) for the full Jacobian).
        """
        if self.fit_Js_only:
            # r = y_J - f_J => dr = -df_J
            df_J = df[..., 3:6]
            if out_dim is None:
                return -df_J
            return -df_J[..., out_dim]
        else:
            # r = [cos(y_θ) - cos(f_θ), sin(y_θ) - sin(f_θ), y_J - f_J]
            sin_theta = cache["sin_theta"]  # (B, 3)
            cos_theta = cache["cos_theta"]  # (B, 3)
            df_theta = df[..., :3]
            df_J = df[..., 3:6]

            # For vectorized case, need to broadcast sin/cos properly
            # df might be (B, 6), (B, P, 6), or even (B, K, P, 6) in exotic cases
            # Use general "unsqueeze until ranks match" pattern for future-proofing
            while sin_theta.dim() < df_theta.dim():
                sin_theta = sin_theta.unsqueeze(1)
                cos_theta = cos_theta.unsqueeze(1)

            # d(cos(y) - cos(f))/df = sin(f) * df_θ
            # d(sin(y) - sin(f))/df = -cos(f) * df_θ
            # d(y_J - f_J)/df = -df_J
            jvp_cos = sin_theta * df_theta
            jvp_sin = -cos_theta * df_theta
            jvp_J = -df_J

            if out_dim is None:
                return torch.cat([jvp_cos, jvp_sin, jvp_J], dim=-1)

            if out_dim < 3:
                return jvp_cos[..., out_dim]
            elif out_dim < 6:
                return jvp_sin[..., out_dim - 3]
            else:
                return jvp_J[..., out_dim - 6]

    def vjp(self, cache: Dict[str, Any], w: Tensor, out_dim: Optional[int] = None) -> Tensor:
        """
        Compute VJP through the residual transform.

        Returns gradient w.r.t. f = (θ, J) in 6-dimensional space.
        """
        f = cache["f"]

        if self.fit_Js_only:
            # r = y_J - f_J => (dr/df)^T w = [0, 0, 0, -w]
            result = torch.zeros_like(f)
            if out_dim is None:
                result[..., 3:6] = -w
            else:
                result[..., 3 + out_dim] = -w
            return result
        else:
            sin_theta = cache["sin_theta"]
            cos_theta = cache["cos_theta"]
            result = torch.zeros_like(f)

            if out_dim is None:
                # w has shape (B, 9)
                w_cos = w[..., :3]
                w_sin = w[..., 3:6]
                w_J = w[..., 6:9]
                # (dr/df_θ)^T @ [w_cos; w_sin] = sin(θ)*w_cos - cos(θ)*w_sin
                result[..., :3] = sin_theta * w_cos - cos_theta * w_sin
                result[..., 3:6] = -w_J
            else:
                if out_dim < 3:
                    # cos channel k
                    result[..., out_dim] = sin_theta[..., out_dim] * w
                elif out_dim < 6:
                    # sin channel k
                    k = out_dim - 3
                    result[..., k] = -cos_theta[..., k] * w
                else:
                    # J channel k
                    k = out_dim - 6
                    result[..., 3 + k] = -w

            return result


# ---------------------------------------------------------------------------
# ActionAnglesImplicitProvider
# ---------------------------------------------------------------------------

class ActionAnglesImplicitProvider(ImplicitSolveProvider):
    """
    Implicit solve provider for action-angle variables.

    Wraps an ActionFinder and exposes analytic JVP/VJP for *canonical* residuals
    in (θ, J) space with implicit differentiation through the root solve.

    Residuals:
        r_can = y - f,   where   f = (θ, J) = ActionFinder(x)

    This provider does **not** apply any residual transform (no cos/sin). To
    use the usual action-angle residuals, compose it with a ResidualTransform,
    e.g. via :class:`~nestynet.adaptors.residuals_adaptor.ResidualTransformAdaptor`.

    Inherits from ImplicitSolveProvider which handles the common build_cache,
    residuals, jvp, vjp, jacobian, diag, dense methods.
    """

    Nout_canonical = 6  # (θ, J) has 6 components

    def __init__(self, action_finder, dataloader=None, device=None, **kw):
        # Parent expects a Segmented_Base_Model — give it the base_model
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        # Store action_finder as non-registered reference to avoid duplicate
        # parameter registration (action_finder already contains base_model)
        object.__setattr__(self, "action_finder", action_finder)

    # -------------------------------------------------------------------------
    # Abstract method implementations for ImplicitSolveProvider
    # -------------------------------------------------------------------------

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: compute f(x) = (θ, J) via ActionFinder."""
        return self.action_finder(x)

    def _build_implicit_cache(
        self, cache: Dict[str, Any], data, segments: Optional[Tensor]
    ) -> None:
        """
        Build the implicit solve cache entries for action-angles.

        Populates:
        - cache["root_solve"]: ImplicitSolveCache for (∂F/∂J)^{-1}
        - cache["fcache"]: Base model cache at the (t', J) solve point
        - cache["HJJ"]: The ∂²G/∂J² block of the Hessian
        - cache["tdJ"]: Concatenated (t', J) input
        """
        y_pred = cache["y_pred"]
        x = cache["x"]

        # Build (t', J) input for the generating function
        td = x[..., :3]
        J = y_pred[..., 3:6]
        tdJ = torch.cat([td, J], -1)

        # Base model cache at the solve point
        # Use dummy target with correct shape (B, 1) for scalar generating function G,
        # since cache["y"] has canonical shape (B, 6) which would cause shape mismatch
        y_dummy = tdJ.new_zeros(tdJ.shape[0], 1)
        fcache = self.base_model.build_cache((tdJ, y_dummy), segments)

        # Hessian of G w.r.t. (t', J)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)
        H = self.base_model.grad_grad(tdJ)[:, 0, :, :] * scale  # (B, 6, 6)

        # Build the implicit solve cache for (∂F/∂J)^{-1}
        # F = J' - ∂G/∂t' - J = 0 => ∂F/∂J = -∂²G/∂t'∂J - I
        I3 = nestynet_extras.root_utils.construct_identity_matrix(J)
        dfunc_root_dJ = -H[..., :3, 3:6] - I3
        U_inv, D_inv, L_inv = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ, I3
        )
        root_solve = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv, D_inv, L_inv)

        cache.update({
            "tdJ": tdJ,
            "fcache": fcache,
            "HJJ": H[..., 3:6, 3:6],
            "root_solve": root_solve,
        })

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """
        Compute df/dp where f = (θ, J) using implicit differentiation.

        Returns
        -------
        df_dp : Tensor
            Shape (B, 6, P) - Jacobian of (θ, J) w.r.t. parameters.
        """
        root_solve = cache["root_solve"]
        HJJ = cache["HJJ"]
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        # A = ∂(∂G/∂(tJ_in))/∂p  (input-gradient map w.r.t. params)
        # Shape: (B, 6, P_loc) for scalar G (O_model==1)
        A = self.base_model.grad_analytic_jacobian(
            cache["tdJ"], segments=cache["segments"]
        ).squeeze(1) * scale

        A_tp = A[..., :3, :]     # d(∂G/∂t')/dp
        A_Jp = A[..., 3:6, :]    # d(∂G/∂J )/dp

        # dJ/dp = (∂F/∂J)^{-1} @ A_tp
        # where F = J' - ∂G/∂t' - J = 0
        dJ_dp = root_solve.solve(A_tp)  # (B, 3, P)

        # dθ/dp = A_Jp + HJJ @ dJ/dp
        dth_dp = A_Jp + torch.einsum('bij,bjp->bip', HJJ, dJ_dp)
        return torch.cat([dth_dp, dJ_dp], dim=-2).contiguous()  # (B, 6, P)

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """
        Compute df/dp · v where f = (θ, J) includes implicit differentiation.

        Returns df with shape (B, 6).
        """
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        HJJ = cache["HJJ"]
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        Av = self.base_model.grad_analytic_jvp_from_cache(fcache, v, out_dim=None) * scale
        if Av.dim() == 3:
            Av = Av[:, 0, :]  # (B, 6)

        A_tp_v = Av[..., :3]   # (B, 3)
        A_Jp_v = Av[..., 3:6]  # (B, 3)

        dJ = root_solve.solve(A_tp_v)  # (B, 3)
        dth = A_Jp_v + (HJJ @ dJ.unsqueeze(-1)).squeeze(-1)  # (B, 3)

        return torch.cat([dth, dJ], dim=-1)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """
        Compute (df/dp)^T · u where f = (θ, J) includes implicit differentiation.

        Parameters
        ----------
        u : Tensor
            Cotangent in (θ, J) space, shape (B, 6)

        Returns
        -------
        grad : Tensor
            Shape (O_model, P_loc) in OSTP order (typically (1, P_loc) for scalar G).
        """
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        HJJ = cache["HJJ"]
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        u_th = u[..., :3]  # (B, 3)
        u_J = u[..., 3:6]  # (B, 3)

        # u_th contribution through A_Jp
        v6_Jp = torch.zeros(u.shape[0], 6, device=u.device, dtype=u.dtype)
        v6_Jp[..., 3:6] = u_th
        grad_Jp = self.base_model.grad_analytic_vjp_from_cache(fcache, v6_Jp, out_dim=None) * scale

        # u_th and u_J contribute through dJ/dp
        combined = (HJJ.transpose(-1, -2) @ u_th.unsqueeze(-1)).squeeze(-1) + u_J
        z = root_solve.solve_T(combined)

        v6_tp = torch.zeros(u.shape[0], 6, device=u.device, dtype=u.dtype)
        v6_tp[..., :3] = z
        grad_tp = self.base_model.grad_analytic_vjp_from_cache(fcache, v6_tp, out_dim=None) * scale

        return grad_Jp + grad_tp


# ---------------------------------------------------------------------------
# ActionAnglesAdaptor (composition)
# ---------------------------------------------------------------------------

class ActionAnglesAdaptor(ResidualTransformAdaptor):
    """
    Convenience adaptor: apply an action-angle residual transform on top of an
    implicit provider that outputs canonical (θ, J).

    Equivalent to:

        implicit = ActionAnglesImplicitProvider(action_finder, ...)
        transform = ActionAngleResidualTransform(fit_Js_only=...)
        pr = ResidualTransformAdaptor(implicit, transform)
    """

    def __init__(
        self,
        action_finder,
        dataloader=None,
        device=None,
        *,
        fit_Js_only: bool = True,
        preserve_owner: bool = True,
        **kw,
    ):
        implicit = ActionAnglesImplicitProvider(
            action_finder, dataloader=dataloader, device=device, **kw
        )
        transform = ActionAngleResidualTransform(fit_Js_only=fit_Js_only)
        super().__init__(implicit, transform, preserve_owner=preserve_owner)

        # Backwards-compatible conveniences
        self.action_finder = action_finder
        self.base_model = action_finder.base_model
        self.dataloader = dataloader
        self.fit_Js_only = bool(fit_Js_only)
        self.Nout_r = transform.n_outputs
