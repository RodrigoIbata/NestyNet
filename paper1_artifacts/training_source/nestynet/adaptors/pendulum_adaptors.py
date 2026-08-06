# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Pendulum Adaptors
=================

1D Hamilton-Jacobi implicit providers for the simple pendulum.

This module provides the 1D analogue of the 3D ActionAnglesImplicitProvider,
demonstrating how the ImplicitSolveProvider base class generalizes to
different dimensions.

Key Classes
-----------
PendulumActionFinder1D
    Wraps a generating function model G(θ', J) and solves for (θ, J).

PendulumActionsImplicitProvider
    ImplicitSolveProvider for training with action/energy constraints.

PendulumPairActionsImplicitProvider
    ImplicitSolveProvider for pairwise action constancy (J_i ≈ J_j).

The 1D Generating Function Formalism
------------------------------------
For a canonical transformation from toy (θ', J') to target (θ, J):

    G(θ', J)  : generating function (type 2)

Implicit relations:
    J' = ∂G/∂θ' + J     =>  F(J; θ', J') = J' - ∂G/∂θ' - J = 0
    θ  = θ' + ∂G/∂J

The implicit solve is scalar (1D), making everything fast and robust.
"""

from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch import Tensor

from .implicit_solve_provider import ImplicitSolveProvider


class PendulumActionFinder1D(torch.nn.Module):
    """1D action finder using a learned generating function.

    This wraps a segmented model G(θ', J) and solves for action J via
    the implicit equation:

        F(J; θ', J') = J' - ∂G/∂θ' - J = 0

    The angle is then computed as:

        θ = θ' + ∂G/∂J

    Parameters
    ----------
    base_model : torch.nn.Module
        A segmented model (e.g., G_Model) with:
        - Input dimension 3: [cos(θ'), sin(θ'), J]
        - Output dimension 1: G(θ', J)
        Must support grad() and grad_grad() methods.

    scale : float, default 1.0
        Scaling factor for model outputs (helps with initialization).

    root_tol : float, default 1e-14
        Tolerance for Newton root solve. Set tight for machine precision.

    max_iter : int, default 50
        Maximum Newton iterations.

    Example
    -------
    >>> model = nestynet.nets.NestyNet_Model('G_Model', 1, 3, 16, 0.1, dtype, device)
    >>> finder = PendulumActionFinder1D(model, scale=0.01)
    >>> toy_coords = torch.randn(32, 2)  # (θ', J')
    >>> theta_J = finder(toy_coords)  # (θ, J) shape (32, 2)
    """

    def __init__(
        self,
        base_model: torch.nn.Module,
        scale: float = 1.0,
        root_tol: float = 1e-14,
        max_iter: int = 50,
    ):
        super().__init__()
        self.base_model = base_model
        self.scale = scale
        self.root_tol = root_tol
        self.max_iter = max_iter

    def _build_features(self, theta_prime: Tensor, J: Tensor) -> Tensor:
        """Build model input features [cos(θ'), sin(θ'), J].

        Parameters
        ----------
        theta_prime : Tensor
            Toy angles, shape (B,).
        J : Tensor
            Actions, shape (B,).

        Returns
        -------
        features : Tensor
            Model inputs with shape (B, 3).
        """
        cos_tp = torch.cos(theta_prime)
        sin_tp = torch.sin(theta_prime)
        return torch.stack([cos_tp, sin_tp, J], dim=-1)

    def _compute_dG_dtheta_prime(self, theta_prime: Tensor, J: Tensor) -> Tensor:
        """Compute ∂G/∂θ' via chain rule through cos/sin features.

        ∂G/∂θ' = ∂G/∂cos(θ') * (-sin(θ')) + ∂G/∂sin(θ') * cos(θ')

        Parameters
        ----------
        theta_prime : Tensor
            Toy angles, shape (B,).
        J : Tensor
            Actions, shape (B,).

        Returns
        -------
        dG_dtp : Tensor
            Derivative with shape (B,).
        """
        x = self._build_features(theta_prime, J)
        grad_G = self.base_model.grad(x) * self.scale  # (B, 1, 3)
        grad_G = grad_G.squeeze(1)  # (B, 3)

        # Chain rule: ∂G/∂θ' = -sin(θ') * ∂G/∂x0 + cos(θ') * ∂G/∂x1
        sin_tp = torch.sin(theta_prime)
        cos_tp = torch.cos(theta_prime)

        dG_dtp = -sin_tp * grad_G[:, 0] + cos_tp * grad_G[:, 1]
        return dG_dtp

    def _compute_dG_dJ(self, theta_prime: Tensor, J: Tensor) -> Tensor:
        """Compute ∂G/∂J (direct gradient w.r.t. third input).

        Parameters
        ----------
        theta_prime : Tensor
            Toy angles, shape (B,).
        J : Tensor
            Actions, shape (B,).

        Returns
        -------
        dG_dJ : Tensor
            Derivative with shape (B,).
        """
        x = self._build_features(theta_prime, J)
        grad_G = self.base_model.grad(x) * self.scale  # (B, 1, 3)
        return grad_G[:, 0, 2]

    def _root_function(self, J: Tensor, theta_prime: Tensor, J_prime: Tensor) -> Tensor:
        """Compute root function F(J) = J' - ∂G/∂θ' - J.

        Parameters
        ----------
        J : Tensor
            Action to solve for, shape (B,).
        theta_prime : Tensor
            Toy angle, shape (B,).
        J_prime : Tensor
            Toy action, shape (B,).

        Returns
        -------
        F : Tensor
            Root function value with shape (B,).
        """
        dG_dtp = self._compute_dG_dtheta_prime(theta_prime, J)
        return J_prime - dG_dtp - J

    def _root_derivative(self, J: Tensor, theta_prime: Tensor) -> Tensor:
        """Compute ∂F/∂J = -∂²G/∂θ'∂J - 1.

        Parameters
        ----------
        J : Tensor
            Action, shape (B,).
        theta_prime : Tensor
            Toy angle, shape (B,).

        Returns
        -------
        dF_dJ : Tensor
            Derivative with shape (B,).
        """
        x = self._build_features(theta_prime, J)
        H = self.base_model.grad_grad(x) * self.scale  # (B, 1, 3, 3)
        H = H[:, 0, :, :]  # (B, 3, 3)

        # ∂²G/∂θ'∂J via chain rule
        # ∂/∂J[∂G/∂θ'] = -sin(θ') * H[0,2] + cos(θ') * H[1,2]
        sin_tp = torch.sin(theta_prime)
        cos_tp = torch.cos(theta_prime)

        d2G_dtp_dJ = -sin_tp * H[:, 0, 2] + cos_tp * H[:, 1, 2]

        return -d2G_dtp_dJ - 1.0

    def _solve_for_action(
        self,
        theta_prime: Tensor,
        J_prime: Tensor,
        J_init: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Newton solve for action J.

        Parameters
        ----------
        theta_prime : Tensor
            Toy angles, shape (B,).
        J_prime : Tensor
            Toy actions, shape (B,).
        J_init : Tensor, optional
            Initial guess for J. Default: J_prime.

        Returns
        -------
        J : Tensor
            Solved actions, shape (B,).
        converged : Tensor
            Boolean convergence flags, shape (B,).
        """
        J = J_init if J_init is not None else J_prime.clone()

        for _ in range(self.max_iter):
            F = self._root_function(J, theta_prime, J_prime)
            dF_dJ = self._root_derivative(J, theta_prime)

            # Newton step: delta = F / dF_dJ
            # Clamp absolute value to avoid division by near-zero while preserving sign
            dF_dJ_safe = torch.where(
                dF_dJ.abs() < 0.1,
                torch.sign(dF_dJ) * 0.1,
                dF_dJ
            )
            # Handle exactly zero case (shouldn't happen, but be safe)
            dF_dJ_safe = torch.where(dF_dJ == 0, torch.ones_like(dF_dJ), dF_dJ_safe)

            delta = F / dF_dJ_safe
            delta = delta.clamp(-1.0, 1.0)  # Limit step size

            J = J - delta

            # Check convergence
            if F.abs().max() < self.root_tol:
                break

        converged = self._root_function(J, theta_prime, J_prime).abs() < self.root_tol
        return J, converged

    def forward(self, toy_coords: Tensor) -> Tensor:
        """Compute action-angle coordinates from toy coordinates.

        Parameters
        ----------
        toy_coords : Tensor
            Toy coordinates with shape (..., 2) = (θ', J').

        Returns
        -------
        theta_J : Tensor
            Target coordinates with shape (..., 2) = (θ, J).
        """
        orig_shape = toy_coords.shape[:-1]
        toy_flat = toy_coords.reshape(-1, 2)

        theta_prime = toy_flat[:, 0]
        J_prime = toy_flat[:, 1]

        # Solve for J
        J, _ = self._solve_for_action(theta_prime, J_prime)

        # Compute θ = θ' + ∂G/∂J
        dG_dJ = self._compute_dG_dJ(theta_prime, J)
        theta = theta_prime + dG_dJ

        # Stack and reshape
        theta_J = torch.stack([theta, J], dim=-1)
        return theta_J.reshape(*orig_shape, 2)

    def forward_with_derivatives(
        self,
        toy_coords: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Forward pass with derivatives needed for implicit differentiation.

        Parameters
        ----------
        toy_coords : Tensor
            Toy coordinates with shape (B, 2) = (θ', J').

        Returns
        -------
        theta_J : Tensor
            Target coordinates (θ, J) with shape (B, 2).
        R_inv : Tensor
            Inverse root Jacobian (-∂²G/∂θ'∂J - 1)^{-1} with shape (B,).
        H_JJ : Tensor
            Second derivative ∂²G/∂J² with shape (B,).
        H_tpJ : Tensor
            Mixed derivative ∂²G/∂θ'∂J with shape (B,).
        """
        theta_prime = toy_coords[:, 0]
        J_prime = toy_coords[:, 1]

        # Solve for J
        J, _ = self._solve_for_action(theta_prime, J_prime)

        # Compute Hessian at solution
        x = self._build_features(theta_prime, J)
        H = self.base_model.grad_grad(x) * self.scale  # (B, 1, 3, 3)
        H = H[:, 0, :, :]  # (B, 3, 3)

        sin_tp = torch.sin(theta_prime)
        cos_tp = torch.cos(theta_prime)

        # ∂²G/∂θ'∂J = -sin(θ') * H[0,2] + cos(θ') * H[1,2]
        H_tpJ = -sin_tp * H[:, 0, 2] + cos_tp * H[:, 1, 2]

        # ∂²G/∂J² = H[2,2]
        H_JJ = H[:, 2, 2]

        # R = -∂²G/∂θ'∂J - 1
        R = -H_tpJ - 1.0
        R_inv = 1.0 / R

        # Compute θ = θ' + ∂G/∂J
        grad_G = self.base_model.grad(x) * self.scale
        dG_dJ = grad_G[:, 0, 2]
        theta = theta_prime + dG_dJ

        theta_J = torch.stack([theta, J], dim=-1)

        return theta_J, R_inv, H_JJ, H_tpJ


class PendulumActionsImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for pendulum action fitting.

    This provider outputs the predicted action J from toy coordinates,
    suitable for supervised training against J_true(E_true).

    Inputs
    ------
    The input ``x`` has shape ``(B, 2)`` = (θ', J').

    Targets
    -------
    The target ``y`` has shape ``(B, 1)`` = J_true.

    Parameters
    ----------
    action_finder : PendulumActionFinder1D
        The 1D action finder with a segmented generating function model.

    Example
    -------
    >>> finder = PendulumActionFinder1D(model, scale=0.01)
    >>> provider = PendulumActionsImplicitProvider(finder)
    >>> # Train to match J_true = pendulum_action_from_energy(E_true)
    """

    Nout_canonical = 1

    def __init__(
        self,
        action_finder: PendulumActionFinder1D,
        *,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)

    # ------------------------- ImplicitSolveProvider hooks -------------------------

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: returns J_pred with shape (B, 1)."""
        theta_J = self.action_finder(x)  # (B, 2)
        return theta_J[:, 1:2]  # (B, 1) - just the action

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates for derivatives."""
        theta_J, R_inv, H_JJ, H_tpJ = self.action_finder.forward_with_derivatives(x)

        cache["x"] = x
        cache["theta_J_pred"] = theta_J
        cache["J_pred"] = theta_J[:, 1]
        cache["theta_pred"] = theta_J[:, 0]
        cache["R_inv"] = R_inv
        cache["H_JJ"] = H_JJ
        cache["H_tpJ"] = H_tpJ
        cache["scale"] = self.action_finder.scale

        return theta_J[:, 1:2]  # (B, 1)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build the implicit solve cache for gradient computation."""
        x = cache["x"]
        J = cache["J_pred"]

        theta_prime = x[:, 0]

        # Build features at the solution
        features = self.action_finder._build_features(theta_prime, J)

        # Build model cache for efficient Jacobian computation
        y_dummy = features.new_zeros(features.shape[0], 1)
        fcache = self.base_model.build_cache((features, y_dummy), segments)

        cache["features"] = features
        cache["fcache"] = fcache
        cache["theta_prime"] = theta_prime

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = J_pred, returns shape (B, 1, P).

        Using implicit diff:
            dJ/dp = R^{-1} * A_{θ',p}

        where A_{θ',p} = ∂(∂G/∂θ')/∂p via chain rule through cos/sin.
        """
        R_inv = cache["R_inv"]
        theta_prime = cache["theta_prime"]
        scale = cache["scale"]
        segments = cache["segments"]

        # Get full Jacobian A = ∂G/∂p, shape (B, 1, 3, P)
        # But we need ∂(∂G/∂θ')/∂p which involves second derivatives
        # A_tp = ∂(∂G/∂θ')/∂p = -sin(θ')·∂²G/∂x0∂p + cos(θ')·∂²G/∂x1∂p

        # For a segmented model, the parameter Jacobian of the gradient is
        # available through grad_analytic_jacobian which gives ∂(∂f/∂x)/∂p
        features = cache["features"]

        # grad_analytic_jacobian gives (B, Nout, Nin, P)
        # We need derivative of gradient, which is (B, 1, 3, P) for our model
        grad_jacobian = self.base_model.grad_analytic_jacobian(features, segments=segments)
        grad_jacobian = grad_jacobian * scale  # (B, 1, 3, P)
        grad_jacobian = grad_jacobian[:, 0, :, :]  # (B, 3, P)

        sin_tp = torch.sin(theta_prime)
        cos_tp = torch.cos(theta_prime)

        # A_tp = -sin(θ')·(∂²G/∂x0∂p) + cos(θ')·(∂²G/∂x1∂p)
        # Here grad_jacobian[i] = ∂(∂G/∂x_i)/∂p
        A_tp = -sin_tp.unsqueeze(-1) * grad_jacobian[:, 0, :] + cos_tp.unsqueeze(-1) * grad_jacobian[:, 1, :]
        # A_tp has shape (B, P)

        # dJ/dp = R^{-1} * A_tp
        dJ_dp = R_inv.unsqueeze(-1) * A_tp  # (B, P)

        return dJ_dp.unsqueeze(1).contiguous()  # (B, 1, P)

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = J_pred, returns shape (B, 1)."""
        fcache = cache["fcache"]
        R_inv = cache["R_inv"]
        theta_prime = cache["theta_prime"]
        scale = cache["scale"]

        sin_tp = torch.sin(theta_prime)
        cos_tp = torch.cos(theta_prime)

        # JVP through grad_analytic_jvp gives ∂(∂G/∂x)/∂p · v
        grad_jvp = self.base_model.grad_analytic_jvp_from_cache(fcache, v, out_dim=None) * scale
        if grad_jvp.dim() == 3:
            grad_jvp = grad_jvp[:, 0, :]  # (B, 3)

        # A_tp · v = -sin(θ')·(∂²G/∂x0∂p·v) + cos(θ')·(∂²G/∂x1∂p·v)
        A_tp_v = -sin_tp * grad_jvp[:, 0] + cos_tp * grad_jvp[:, 1]  # (B,)

        # dJ · v = R^{-1} * (A_tp · v)
        dJ_v = R_inv * A_tp_v  # (B,)

        return dJ_v.unsqueeze(-1)  # (B, 1)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = J_pred, u has shape (B, 1)."""
        fcache = cache["fcache"]
        R_inv = cache["R_inv"]
        theta_prime = cache["theta_prime"]
        scale = cache["scale"]

        if u.dim() == 1:
            u = u.unsqueeze(-1)
        u_J = u[:, 0]  # (B,)

        sin_tp = torch.sin(theta_prime)
        cos_tp = torch.cos(theta_prime)

        # Pullback through dJ/dp = R^{-1} * A_tp
        # u^T · dJ/dp = u_J * R^{-1} * A_tp
        # = (u_J * R^{-1}) * A_tp
        # VJP through A_tp: need v3 such that v3^T · grad_jacobian gives the result

        u_scaled = u_J * R_inv  # (B,)

        # v3 = [v_x0, v_x1, v_x2] where:
        # v_x0 = -sin(θ') * u_scaled
        # v_x1 = cos(θ') * u_scaled
        # v_x2 = 0  (no contribution from ∂G/∂J term to A_tp)
        v3 = torch.zeros(u.shape[0], 3, device=u.device, dtype=u.dtype)
        v3[:, 0] = -sin_tp * u_scaled
        v3[:, 1] = cos_tp * u_scaled

        # VJP through grad_analytic_vjp
        grad_vjp = self.base_model.grad_analytic_vjp_from_cache(fcache, v3, out_dim=None) * scale

        return grad_vjp


class PendulumPairActionsImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for pairwise action constancy.

    This provider outputs ΔJ = J_i - J_j for pairs of points from the same
    orbit, enforcing J_i ≈ J_j (action is constant along orbits).

    Inputs
    ------
    The input ``x`` has shape ``(B, 4)`` = [θ'_i, J'_i, θ'_j, J'_j].

    Targets
    -------
    The target ``y`` has shape ``(B, 1)`` and should be zeros.

    Parameters
    ----------
    action_finder : PendulumActionFinder1D
        The 1D action finder.

    Notes
    -----
    The residual is r = y - f = 0 - ΔJ = -ΔJ, minimizing ||J_i - J_j||².
    """

    Nout_canonical = 1

    def __init__(
        self,
        action_finder: PendulumActionFinder1D,
        *,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)

    def _split_pair(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Split paired input (B, 4) into two (B, 2) tensors."""
        return x[..., :2], x[..., 2:4]

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: returns ΔJ = J_i - J_j with shape (B, 1)."""
        x_i, x_j = self._split_pair(x)

        theta_J_i = self.action_finder(x_i)  # (B, 2)
        theta_J_j = self.action_finder(x_j)  # (B, 2)

        J_i = theta_J_i[:, 1]
        J_j = theta_J_j[:, 1]

        return (J_i - J_j).unsqueeze(-1)  # (B, 1)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates."""
        x_i, x_j = self._split_pair(x)

        theta_J_i, R_inv_i, H_JJ_i, H_tpJ_i = self.action_finder.forward_with_derivatives(x_i)
        theta_J_j, R_inv_j, H_JJ_j, H_tpJ_j = self.action_finder.forward_with_derivatives(x_j)

        J_i = theta_J_i[:, 1]
        J_j = theta_J_j[:, 1]

        cache["x_i"] = x_i
        cache["x_j"] = x_j
        cache["J_i"] = J_i
        cache["J_j"] = J_j
        cache["R_inv_i"] = R_inv_i
        cache["R_inv_j"] = R_inv_j
        cache["theta_prime_i"] = x_i[:, 0]
        cache["theta_prime_j"] = x_j[:, 0]
        cache["scale"] = self.action_finder.scale

        return (J_i - J_j).unsqueeze(-1)  # (B, 1)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build implicit cache for both points."""
        x_i = cache["x_i"]
        x_j = cache["x_j"]
        J_i = cache["J_i"]
        J_j = cache["J_j"]

        theta_prime_i = x_i[:, 0]
        theta_prime_j = x_j[:, 0]

        # Build features and caches for both points
        features_i = self.action_finder._build_features(theta_prime_i, J_i)
        features_j = self.action_finder._build_features(theta_prime_j, J_j)

        y_dummy = features_i.new_zeros(features_i.shape[0], 1)
        fcache_i = self.base_model.build_cache((features_i, y_dummy), segments)
        fcache_j = self.base_model.build_cache((features_j, y_dummy), segments)

        cache["features_i"] = features_i
        cache["features_j"] = features_j
        cache["fcache_i"] = fcache_i
        cache["fcache_j"] = fcache_j

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = J_i - J_j, returns shape (B, 1, P)."""
        R_inv_i = cache["R_inv_i"]
        R_inv_j = cache["R_inv_j"]
        theta_prime_i = cache["theta_prime_i"]
        theta_prime_j = cache["theta_prime_j"]
        features_i = cache["features_i"]
        features_j = cache["features_j"]
        scale = cache["scale"]
        segments = cache["segments"]

        # Compute dJ_i/dp and dJ_j/dp separately, then subtract
        sin_i = torch.sin(theta_prime_i)
        cos_i = torch.cos(theta_prime_i)
        sin_j = torch.sin(theta_prime_j)
        cos_j = torch.cos(theta_prime_j)

        # Point i
        grad_jac_i = self.base_model.grad_analytic_jacobian(features_i, segments=segments) * scale
        grad_jac_i = grad_jac_i[:, 0, :, :]  # (B, 3, P)
        A_tp_i = -sin_i.unsqueeze(-1) * grad_jac_i[:, 0, :] + cos_i.unsqueeze(-1) * grad_jac_i[:, 1, :]
        dJ_i_dp = R_inv_i.unsqueeze(-1) * A_tp_i  # (B, P)

        # Point j
        grad_jac_j = self.base_model.grad_analytic_jacobian(features_j, segments=segments) * scale
        grad_jac_j = grad_jac_j[:, 0, :, :]  # (B, 3, P)
        A_tp_j = -sin_j.unsqueeze(-1) * grad_jac_j[:, 0, :] + cos_j.unsqueeze(-1) * grad_jac_j[:, 1, :]
        dJ_j_dp = R_inv_j.unsqueeze(-1) * A_tp_j  # (B, P)

        # d(J_i - J_j)/dp
        df_dp = dJ_i_dp - dJ_j_dp  # (B, P)

        return df_dp.unsqueeze(1).contiguous()  # (B, 1, P)

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = J_i - J_j."""
        fcache_i = cache["fcache_i"]
        fcache_j = cache["fcache_j"]
        R_inv_i = cache["R_inv_i"]
        R_inv_j = cache["R_inv_j"]
        theta_prime_i = cache["theta_prime_i"]
        theta_prime_j = cache["theta_prime_j"]
        scale = cache["scale"]

        sin_i = torch.sin(theta_prime_i)
        cos_i = torch.cos(theta_prime_i)
        sin_j = torch.sin(theta_prime_j)
        cos_j = torch.cos(theta_prime_j)

        # JVP for point i
        grad_jvp_i = self.base_model.grad_analytic_jvp_from_cache(fcache_i, v, out_dim=None) * scale
        if grad_jvp_i.dim() == 3:
            grad_jvp_i = grad_jvp_i[:, 0, :]
        A_tp_v_i = -sin_i * grad_jvp_i[:, 0] + cos_i * grad_jvp_i[:, 1]
        dJ_i = R_inv_i * A_tp_v_i

        # JVP for point j
        grad_jvp_j = self.base_model.grad_analytic_jvp_from_cache(fcache_j, v, out_dim=None) * scale
        if grad_jvp_j.dim() == 3:
            grad_jvp_j = grad_jvp_j[:, 0, :]
        A_tp_v_j = -sin_j * grad_jvp_j[:, 0] + cos_j * grad_jvp_j[:, 1]
        dJ_j = R_inv_j * A_tp_v_j

        return (dJ_i - dJ_j).unsqueeze(-1)  # (B, 1)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = J_i - J_j."""
        fcache_i = cache["fcache_i"]
        fcache_j = cache["fcache_j"]
        R_inv_i = cache["R_inv_i"]
        R_inv_j = cache["R_inv_j"]
        theta_prime_i = cache["theta_prime_i"]
        theta_prime_j = cache["theta_prime_j"]
        scale = cache["scale"]

        if u.dim() == 1:
            u = u.unsqueeze(-1)
        u_delta = u[:, 0]  # (B,)

        sin_i = torch.sin(theta_prime_i)
        cos_i = torch.cos(theta_prime_i)
        sin_j = torch.sin(theta_prime_j)
        cos_j = torch.cos(theta_prime_j)

        # VJP for point i (contributes +u_delta)
        u_scaled_i = u_delta * R_inv_i
        v3_i = torch.zeros(u.shape[0], 3, device=u.device, dtype=u.dtype)
        v3_i[:, 0] = -sin_i * u_scaled_i
        v3_i[:, 1] = cos_i * u_scaled_i
        grad_vjp_i = self.base_model.grad_analytic_vjp_from_cache(fcache_i, v3_i, out_dim=None) * scale

        # VJP for point j (contributes -u_delta)
        u_scaled_j = -u_delta * R_inv_j
        v3_j = torch.zeros(u.shape[0], 3, device=u.device, dtype=u.dtype)
        v3_j[:, 0] = -sin_j * u_scaled_j
        v3_j[:, 1] = cos_j * u_scaled_j
        grad_vjp_j = self.base_model.grad_analytic_vjp_from_cache(fcache_j, v3_j, out_dim=None) * scale

        return grad_vjp_i + grad_vjp_j


class PendulumAngleLinearityImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for angle linearity constraints.

    Enforces that angles evolve linearly with time:
        θ(t_j) - θ(t_i) ≈ Ω(J) · dt

    Uses sin/cos residuals to handle angle wrapping:
        r_cos = cos(Δθ) - cos(Ω·dt)
        r_sin = sin(Δθ) - sin(Ω·dt)

    Inputs
    ------
    The input ``x`` has shape ``(B, 5)`` = [θ'_i, J'_i, θ'_j, J'_j, dt].

    Targets
    -------
    The target ``y`` has shape ``(B, 2)`` and should be zeros.

    Parameters
    ----------
    action_finder : PendulumActionFinder1D
        The 1D action finder.

    omega_func : callable
        Function that computes frequency from action: Ω(J) -> Ω.
        Maps (B, 1) -> (B, 1).
    """

    Nout_canonical = 2

    def __init__(
        self,
        action_finder: PendulumActionFinder1D,
        omega_func: Callable[[Tensor], Tensor],
        *,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.omega_func = omega_func

    def _split_input(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Split input (B, 5) into toy_i (B, 2), toy_j (B, 2), dt (B, 1)."""
        return x[..., :2], x[..., 2:4], x[..., 4:5]

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: returns [cos(Δθ) - cos(Ωdt), sin(Δθ) - sin(Ωdt)]."""
        x_i, x_j, dt = self._split_input(x)

        theta_J_i = self.action_finder(x_i)  # (B, 2)
        theta_J_j = self.action_finder(x_j)  # (B, 2)

        theta_i = theta_J_i[:, 0]
        theta_j = theta_J_j[:, 0]
        J_i = theta_J_i[:, 1]

        # Compute frequency at J_i
        Omega = self.omega_func(J_i.unsqueeze(-1)).squeeze(-1)  # (B,)

        # Angle difference and expected evolution
        Delta_theta = theta_j - theta_i  # (B,)
        expected = Omega * dt.squeeze(-1)  # (B,)

        # Trig residuals
        r_cos = torch.cos(Delta_theta) - torch.cos(expected)
        r_sin = torch.sin(Delta_theta) - torch.sin(expected)

        return torch.stack([r_cos, r_sin], dim=-1)  # (B, 2)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates."""
        x_i, x_j, dt = self._split_input(x)

        theta_J_i, R_inv_i, H_JJ_i, H_tpJ_i = self.action_finder.forward_with_derivatives(x_i)
        theta_J_j, R_inv_j, H_JJ_j, H_tpJ_j = self.action_finder.forward_with_derivatives(x_j)

        theta_i = theta_J_i[:, 0]
        theta_j = theta_J_j[:, 0]
        J_i = theta_J_i[:, 1]
        J_j = theta_J_j[:, 1]

        Omega = self.omega_func(J_i.unsqueeze(-1)).squeeze(-1)

        Delta_theta = theta_j - theta_i
        expected = Omega * dt.squeeze(-1)

        r_cos = torch.cos(Delta_theta) - torch.cos(expected)
        r_sin = torch.sin(Delta_theta) - torch.sin(expected)

        cache["x_i"] = x_i
        cache["x_j"] = x_j
        cache["dt"] = dt
        cache["theta_i"] = theta_i
        cache["theta_j"] = theta_j
        cache["J_i"] = J_i
        cache["J_j"] = J_j
        cache["R_inv_i"] = R_inv_i
        cache["R_inv_j"] = R_inv_j
        cache["H_JJ_i"] = H_JJ_i
        cache["H_JJ_j"] = H_JJ_j
        cache["Omega"] = Omega
        cache["Delta_theta"] = Delta_theta
        cache["expected"] = expected
        cache["scale"] = self.action_finder.scale

        return torch.stack([r_cos, r_sin], dim=-1)  # (B, 2)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build implicit cache for both points."""
        x_i = cache["x_i"]
        x_j = cache["x_j"]
        J_i = cache["J_i"]
        J_j = cache["J_j"]

        theta_prime_i = x_i[:, 0]
        theta_prime_j = x_j[:, 0]

        features_i = self.action_finder._build_features(theta_prime_i, J_i)
        features_j = self.action_finder._build_features(theta_prime_j, J_j)

        y_dummy = features_i.new_zeros(features_i.shape[0], 1)
        fcache_i = self.base_model.build_cache((features_i, y_dummy), segments)
        fcache_j = self.base_model.build_cache((features_j, y_dummy), segments)

        cache["features_i"] = features_i
        cache["features_j"] = features_j
        cache["fcache_i"] = fcache_i
        cache["fcache_j"] = fcache_j
        cache["theta_prime_i"] = theta_prime_i
        cache["theta_prime_j"] = theta_prime_j

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = [r_cos, r_sin], returns shape (B, 2, P).

        r_cos = cos(Δθ) - cos(Ωdt)
        r_sin = sin(Δθ) - sin(Ωdt)

        dr_cos/dp = -sin(Δθ)·d(Δθ)/dp + sin(Ωdt)·dΩ/dp·dt
        dr_sin/dp = cos(Δθ)·d(Δθ)/dp - cos(Ωdt)·dΩ/dp·dt
        """
        # This is more complex due to the Ω(J) dependency
        # For now, use autograd fallback via explicit Jacobian
        # A full analytic implementation would compute dΩ/dJ numerically
        # and chain through dJ/dp

        # Fallback to explicit Jacobian computation
        return super()._compute_df_dp(cache)

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """JVP fallback to explicit computation."""
        J_r = self._compute_df_dp(cache)  # (B, 2, P)
        return torch.einsum('bop,p->bo', J_r, v)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """VJP fallback to explicit computation."""
        J_r = self._compute_df_dp(cache)  # (B, 2, P)
        if u.dim() == 1:
            u = u.unsqueeze(0)
        grad = torch.einsum('bo,bop->bp', u, J_r)
        return grad.sum(dim=0)
