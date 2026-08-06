# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""nestynet.adaptors.HJ_adaptors

Hamilton--Jacobi implicit-differentiation providers.

The first concrete implementation here (HJImplicitProvider) provides a
minimal, high-leverage H--J constraint for integrable systems:

    E = H0(J)

where J is obtained from an implicit root solve (through your generating
function machinery). The provider exposes a *canonical* residual convention:

    r = y - f,   with  y = E_true,  f = H0(J_pred)

so J_r = -df/dp and all JVP/VJP computations follow the same conventions as
the rest of your LM stack.

This is intentionally written as an ImplicitSolveProvider subclass so it can
be reused/composed in the same way as ActionAnglesImplicitProvider.

Providers
---------
HJImplicitProvider
    Single-output energy constraint: E_true ≈ H0(J_pred).

HJInvariantsImplicitProvider
    Two-output invariant constraints: [E_true, Lz_true] ≈ [H0(J), J_phi].

PairActionsImplicitProvider
    Pairwise action constancy: J(t_i) ≈ J(t_j) for samples from same orbit.

Utilities
---------
create_hj_training_factories
    Creates residual module factories for combined pointwise + pairwise training.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch import Tensor

import nestynet_extras
from nestynet.adaptors.implicit_solve_provider import ImplicitSolveProvider


class HJImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for a Hamilton--Jacobi energy constraint.

    This provider fits a generating function (through your ActionFinder / root
    solve machinery) such that the predicted actions :math:`J` satisfy an
    action-space Hamiltonian relation:

        E_true \approx H0(J_pred).

    Inputs
    ------
    The input ``x`` is whatever your ActionFinder expects (typically toy
    angles+actions :math:`(\theta', J')` per sample).

    Targets
    -------
    The target ``y`` is the (scalar) energy value for each sample, with shape
    ``(B, 1)`` (or ``(B,)`` is accepted and will be reshaped).

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance. It must expose:
        - ``base_model`` (the generating-function model that is segmented)
        - ``tJmodel_scale`` (optional scaling factor)
        - ``__call__(x) -> (theta, J)`` with shape (B, 6)

    H0_func:
        Callable ``H0_func(J) -> E`` mapping actions (B,3) to energies.
        Must be torch-differentiable if ``dH0_dJ_func`` is not provided.

    dH0_dJ_func:
        Optional callable returning the gradient ``∂H0/∂J`` with shape (B,3).
        If omitted, it will be computed with torch.autograd.

    Notes
    -----
    This provider only constrains the *energy* channel. It is often a good
    first H--J style constraint because it is single-output and plays nicely
    with LM.
    """

    Nout_canonical = 1

    def __init__(
        self,
        action_finder,
        H0_func: Callable[[Tensor], Tensor],
        *,
        dH0_dJ_func: Optional[Callable[[Tensor], Tensor]] = None,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.H0_func = H0_func
        self.dH0_dJ_func = dH0_dJ_func

    # ------------------------- helpers -------------------------

    @staticmethod
    def _as_col(y: Tensor) -> Tensor:
        if y.dim() == 1:
            return y.unsqueeze(-1)
        return y

    def _H0_and_grad(self, J: Tensor) -> Tuple[Tensor, Tensor]:
        """Return (E, dE/dJ) at the provided J.

        E has shape (B,1). dE/dJ has shape (B,3).
        """
        if self.dH0_dJ_func is not None:
            E = self._as_col(self.H0_func(J))
            dHdJ = self.dH0_dJ_func(J)
            if dHdJ.shape[-1] != 3:
                raise ValueError("dH0_dJ_func must return shape (...,3)")
            return E, dHdJ

        # Autograd fallback (no graph through parameters; only w.r.t. J)
        J_ = J.detach().requires_grad_(True)
        E_ = self.H0_func(J_)
        Ecol = self._as_col(E_)
        g = torch.autograd.grad(Ecol.sum(), J_, create_graph=False, retain_graph=False)[0]
        return Ecol.detach(), g.detach()

    # ------------------------- ImplicitSolveProvider hooks -------------------------

    def _forward(self, x: Tensor) -> Tensor:
        # Get (theta, J) from the ActionFinder, then map J -> energy
        y_pred_aa = self.action_finder(x)              # (B, 6)
        J = y_pred_aa[..., 3:6]
        E = self.H0_func(J)
        return self._as_col(E)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates (J_pred, dH0_dJ) into cache."""
        y_pred_aa = self.action_finder(x)              # (B, 6)
        J = y_pred_aa[..., 3:6]                        # (B, 3)

        # Stash intermediates for _build_implicit_cache
        cache["thetaJ_pred"] = y_pred_aa
        cache["J_pred"] = J
        cache["dH0_dJ"] = self._dH0_dJ(J)              # (B, 3)

        E = self.H0_func(J)
        return self._as_col(E)

    def _dH0_dJ(self, J: Tensor) -> Tensor:
        """Compute dH0/dJ, using analytic function if provided, else autograd."""
        if self.dH0_dJ_func is not None:
            return self.dH0_dJ_func(J)

        # Autograd fallback (cheap: dim=3, no graph through parameters)
        J_ = J.detach().requires_grad_(True)
        E_ = self.H0_func(J_)
        if E_.dim() == 2 and E_.size(-1) == 1:
            E_ = E_[:, 0]
        (g,) = torch.autograd.grad(E_.sum(), J_, create_graph=False)
        return g.detach()

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        x = cache["x"]
        J = cache["J_pred"]                            # from _forward_with_cache

        # Build (theta', J) input for the generating function
        td = x[..., :3]
        tdJ = torch.cat([td, J], -1)

        # Base model cache at the solve point.
        # The generating function is scalar, so its natural target is (B,1).
        y_dummy = tdJ.new_zeros(tdJ.shape[0], 1)
        fcache = self.base_model.build_cache((tdJ, y_dummy), segments)

        # Hessian of G w.r.t. (theta', J)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)
        H = self.base_model.grad_grad(tdJ)[:, 0, :, :] * scale  # (B, 6, 6)

        # Root solve cache for dJ/dp: F = J' - ∂G/∂theta' - J = 0
        I3 = nestynet_extras.root_utils.construct_identity_matrix(J)
        dfunc_root_dJ = -H[..., :3, 3:6] - I3
        U_inv, D_inv, L_inv = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ, I3
        )
        root_solve = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv, D_inv, L_inv)

        cache.update({
            "tdJ": tdJ,
            "fcache": fcache,
            "root_solve": root_solve,
            "scale": scale,
        })

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = H0(J_pred)."""
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]                         # (B, 3)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        # A = ∂(∂G/∂(theta',J))/∂p, shape (B, 6, P)
        A = self.base_model.grad_analytic_jacobian(cache["tdJ"], segments=cache["segments"]).squeeze(1) * scale
        A_tp = A[..., :3, :]                            # (B, 3, P)

        # dJ/dp = (∂F/∂J)^{-1} @ A_tp
        dJ_dp = root_solve.solve(A_tp)                  # (B, 3, P)

        # dE/dp = (∂H0/∂J) · (dJ/dp)
        dE_dp = torch.einsum("bi,bip->bp", dHdJ, dJ_dp) # (B, P)
        return dE_dp.unsqueeze(1).contiguous()          # (B, 1, P)

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = H0(J_pred)."""
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]                          # (B,3)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        Av = self.base_model.grad_analytic_jvp_from_cache(fcache, v, out_dim=None) * scale
        if Av.dim() == 3:
            Av = Av[:, 0, :]
        A_tp_v = Av[..., :3]                            # (B,3)

        dJ = root_solve.solve(A_tp_v)                   # (B,3)
        dE = (dHdJ * dJ).sum(dim=-1)                    # (B,)
        return dE.unsqueeze(-1)                         # (B,1)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = H0(J_pred)."""
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]                          # (B,3)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        # u is (B,1)
        if u.dim() == 1:
            uE = u
        else:
            uE = u[..., 0]

        # Pull back through E = H0(J): uJ = (∂H0/∂J)^T uE
        uJ = dHdJ * uE.unsqueeze(-1)                    # (B,3)

        # Pull back through J = J(p): (dJ/dp)^T uJ = A_tp^T R^{-T} uJ
        z = root_solve.solve_T(uJ)                      # (B,3)
        v6 = torch.zeros(uJ.shape[0], 6, device=uJ.device, dtype=uJ.dtype)
        v6[..., :3] = z
        grad = self.base_model.grad_analytic_vjp_from_cache(fcache, v6, out_dim=None) * scale
        return grad


class HJInvariantsImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for multiple Hamilton--Jacobi invariant constraints.

    This provider outputs both energy and the first action component (Jphi/Lz),
    enabling simultaneous fitting of:

        E_true ≈ H0(J_pred)
        Lz_true ≈ J_phi_pred

    This breaks the degeneracy of energy-only constraints for axisymmetric targets.

    Inputs
    ------
    The input ``x`` is whatever your ActionFinder expects (typically toy
    angles+actions :math:`(\\theta', J')` per sample), shape ``(B, 6)``.

    Targets
    -------
    The target ``y`` has shape ``(B, 2)`` with columns ``[E_true, Lz_true]``.

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance. It must expose:
        - ``base_model`` (the generating-function model that is segmented)
        - ``tJmodel_scale`` (optional scaling factor)
        - ``__call__(x) -> (theta, J)`` with shape (B, 6)

    H0_func:
        Callable ``H0_func(J) -> E`` mapping actions (B,3) to energies (B,1).
        Must be torch-differentiable if ``dH0_dJ_func`` is not provided.

    dH0_dJ_func:
        Optional callable returning the gradient ``∂H0/∂J`` with shape (B,3).
        If omitted, it will be computed with torch.autograd.

    Notes
    -----
    The canonical output is ``f = [E_pred, Jphi_pred]`` with shape ``(B, 2)``.
    Residuals are ``r = y - f = [E_true - H0(J), Lz_true - J_phi]``.
    """

    Nout_canonical = 2

    def __init__(
        self,
        action_finder,
        H0_func: Callable[[Tensor], Tensor],
        *,
        dH0_dJ_func: Optional[Callable[[Tensor], Tensor]] = None,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.H0_func = H0_func
        self.dH0_dJ_func = dH0_dJ_func

    # ------------------------- helpers -------------------------

    @staticmethod
    def _as_col(y: Tensor) -> Tensor:
        if y.dim() == 1:
            return y.unsqueeze(-1)
        return y

    def _dH0_dJ(self, J: Tensor) -> Tensor:
        """Compute dH0/dJ, using analytic function if provided, else autograd."""
        if self.dH0_dJ_func is not None:
            return self.dH0_dJ_func(J)

        # Autograd fallback (cheap: dim=3, no graph through parameters)
        J_ = J.detach().requires_grad_(True)
        E_ = self.H0_func(J_)
        if E_.dim() == 2 and E_.size(-1) == 1:
            E_ = E_[:, 0]
        (g,) = torch.autograd.grad(E_.sum(), J_, create_graph=False)
        return g.detach()

    # ------------------------- ImplicitSolveProvider hooks -------------------------

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: returns [E_pred, Jphi_pred] with shape (B, 2)."""
        y_pred_aa = self.action_finder(x)              # (B, 6)
        J = y_pred_aa[..., 3:6]                        # (B, 3)
        E = self._as_col(self.H0_func(J))              # (B, 1)
        Jphi = J[..., 0:1]                             # (B, 1)
        return torch.cat([E, Jphi], dim=-1)            # (B, 2)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates (J_pred, dH0_dJ) into cache."""
        y_pred_aa = self.action_finder(x)              # (B, 6)
        J = y_pred_aa[..., 3:6]                        # (B, 3)

        # Stash intermediates for _build_implicit_cache
        cache["thetaJ_pred"] = y_pred_aa
        cache["J_pred"] = J
        cache["dH0_dJ"] = self._dH0_dJ(J)              # (B, 3)

        E = self._as_col(self.H0_func(J))              # (B, 1)
        Jphi = J[..., 0:1]                             # (B, 1)
        return torch.cat([E, Jphi], dim=-1)            # (B, 2)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build the implicit solve cache (same as HJImplicitProvider)."""
        x = cache["x"]
        J = cache["J_pred"]                            # from _forward_with_cache

        # Build (theta', J) input for the generating function
        td = x[..., :3]
        tdJ = torch.cat([td, J], -1)

        # Base model cache at the solve point.
        y_dummy = tdJ.new_zeros(tdJ.shape[0], 1)
        fcache = self.base_model.build_cache((tdJ, y_dummy), segments)

        # Hessian of G w.r.t. (theta', J)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)
        H = self.base_model.grad_grad(tdJ)[:, 0, :, :] * scale  # (B, 6, 6)

        # Root solve cache for dJ/dp: F = J' - ∂G/∂theta' - J = 0
        I3 = nestynet_extras.root_utils.construct_identity_matrix(J)
        dfunc_root_dJ = -H[..., :3, 3:6] - I3
        U_inv, D_inv, L_inv = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ, I3
        )
        root_solve = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv, D_inv, L_inv)

        cache.update({
            "tdJ": tdJ,
            "fcache": fcache,
            "root_solve": root_solve,
            "scale": scale,
        })

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = [H0(J_pred), Jphi_pred], shape (B, 2, P)."""
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]                         # (B, 3)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        # A = ∂(∂G/∂(theta',J))/∂p, shape (B, 6, P)
        A = self.base_model.grad_analytic_jacobian(cache["tdJ"], segments=cache["segments"]).squeeze(1) * scale
        A_tp = A[..., :3, :]                           # (B, 3, P)

        # dJ/dp = (∂F/∂J)^{-1} @ A_tp, shape (B, 3, P)
        dJ_dp = root_solve.solve(A_tp)

        # Channel 0: dE/dp = (∂H0/∂J) · (dJ/dp)
        dE_dp = torch.einsum("bi,bip->bp", dHdJ, dJ_dp)  # (B, P)

        # Channel 1: dJphi/dp = dJ[..., 0]/dp (first row of dJ_dp)
        dJphi_dp = dJ_dp[:, 0, :]                        # (B, P)

        # Stack: (B, 2, P)
        return torch.stack([dE_dp, dJphi_dp], dim=1).contiguous()

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = [E, Jphi], returns shape (B, 2)."""
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]                          # (B, 3)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        Av = self.base_model.grad_analytic_jvp_from_cache(fcache, v, out_dim=None) * scale
        if Av.dim() == 3:
            Av = Av[:, 0, :]
        A_tp_v = Av[..., :3]                            # (B, 3)

        dJ = root_solve.solve(A_tp_v)                   # (B, 3)

        # Channel 0: dE = (dH0/dJ) · dJ
        dE = (dHdJ * dJ).sum(dim=-1)                    # (B,)

        # Channel 1: dJphi = dJ[..., 0]
        dJphi = dJ[..., 0]                              # (B,)

        return torch.stack([dE, dJphi], dim=-1)         # (B, 2)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = [E, Jphi], u has shape (B, 2)."""
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]                          # (B, 3)
        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)

        # u has shape (B, 2): [u_E, u_Jphi]
        if u.dim() == 1:
            u = u.unsqueeze(0)
        u_E = u[..., 0]                                 # (B,)
        u_Jphi = u[..., 1]                              # (B,)

        # Pull back through E = H0(J): contribution to uJ from energy channel
        uJ_from_E = dHdJ * u_E.unsqueeze(-1)            # (B, 3)

        # Pull back through Jphi = J[0]: contribution to uJ from Jphi channel
        uJ_from_Jphi = u.new_zeros(u.shape[0], 3)
        uJ_from_Jphi[..., 0] = u_Jphi                   # (B, 3)

        # Total uJ
        uJ = uJ_from_E + uJ_from_Jphi                   # (B, 3)

        # Pull back through J = J(p): (dJ/dp)^T uJ
        z = root_solve.solve_T(uJ)                      # (B, 3)
        v6 = torch.zeros(uJ.shape[0], 6, device=uJ.device, dtype=uJ.dtype)
        v6[..., :3] = z
        grad = self.base_model.grad_analytic_vjp_from_cache(fcache, v6, out_dim=None) * scale
        return grad


class PairActionsImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for pairwise action constancy constraints.

    This provider enforces that actions should be constant along an orbit:

        J(t_i) ≈ J(t_j)  for samples from the same orbit

    by outputting the action difference ΔJ = J_pred(x_i) - J_pred(x_j) and
    training it toward zero.

    Inputs
    ------
    The input ``x`` has shape ``(B, 12)`` where each row is the concatenation
    of two toy coordinate vectors: ``[toy_i, toy_j]`` with ``toy_i, toy_j``
    each having shape ``(6,)`` = ``(θ', J')``.

    This is the format produced by ``OrbitPairDataset``.

    Targets
    -------
    The target ``y`` should be zeros with shape ``(B, 3)`` (or ``(B, 6)`` for
    compatibility with OrbitPairDataset, in which case only the first 3 columns
    are used as the target for the action difference).

    The residual is ``r = y - f = 0 - ΔJ = -ΔJ``, minimizing ||ΔJ||².

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance. It must expose:
        - ``base_model`` (the generating-function model that is segmented)
        - ``tJmodel_scale`` (optional scaling factor)
        - ``__call__(x) -> (theta, J)`` with shape (B, 6)

    Notes
    -----
    The canonical output dimension is 3 (for Lz, J2, J3 differences).
    """

    Nout_canonical = 3

    def __init__(
        self,
        action_finder,
        *,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)

    # ------------------------- helpers -------------------------

    def _split_pair(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Split paired input (B, 12) into two (B, 6) tensors."""
        return x[..., :6], x[..., 6:]

    # ------------------------- ImplicitSolveProvider hooks -------------------------

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: returns ΔJ = J_pred(x_i) - J_pred(x_j) with shape (B, 3)."""
        x_i, x_j = self._split_pair(x)

        # Get action-angle coords for both points
        thetaJ_i = self.action_finder(x_i)  # (B, 6)
        thetaJ_j = self.action_finder(x_j)  # (B, 6)

        J_i = thetaJ_i[..., 3:6]  # (B, 3)
        J_j = thetaJ_j[..., 3:6]  # (B, 3)

        return J_i - J_j  # (B, 3)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates for both points."""
        x_i, x_j = self._split_pair(x)

        # Get action-angle coords for both points
        thetaJ_i = self.action_finder(x_i)  # (B, 6)
        thetaJ_j = self.action_finder(x_j)  # (B, 6)

        J_i = thetaJ_i[..., 3:6]  # (B, 3)
        J_j = thetaJ_j[..., 3:6]  # (B, 3)

        # Stash intermediates for _build_implicit_cache
        cache["x_i"] = x_i
        cache["x_j"] = x_j
        cache["thetaJ_pred_i"] = thetaJ_i
        cache["thetaJ_pred_j"] = thetaJ_j
        cache["J_pred_i"] = J_i
        cache["J_pred_j"] = J_j

        return J_i - J_j  # (B, 3)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build the implicit solve cache for both points."""
        x_i = cache["x_i"]
        x_j = cache["x_j"]
        J_i = cache["J_pred_i"]
        J_j = cache["J_pred_j"]

        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)
        cache["scale"] = scale

        # Build caches for point i
        td_i = x_i[..., :3]
        tdJ_i = torch.cat([td_i, J_i], -1)
        y_dummy_i = tdJ_i.new_zeros(tdJ_i.shape[0], 1)
        fcache_i = self.base_model.build_cache((tdJ_i, y_dummy_i), segments)

        H_i = self.base_model.grad_grad(tdJ_i)[:, 0, :, :] * scale  # (B, 6, 6)
        I3 = nestynet_extras.root_utils.construct_identity_matrix(J_i)
        dfunc_root_dJ_i = -H_i[..., :3, 3:6] - I3
        U_inv_i, D_inv_i, L_inv_i = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ_i, I3
        )
        root_solve_i = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv_i, D_inv_i, L_inv_i)

        # Build caches for point j
        td_j = x_j[..., :3]
        tdJ_j = torch.cat([td_j, J_j], -1)
        y_dummy_j = tdJ_j.new_zeros(tdJ_j.shape[0], 1)
        fcache_j = self.base_model.build_cache((tdJ_j, y_dummy_j), segments)

        H_j = self.base_model.grad_grad(tdJ_j)[:, 0, :, :] * scale  # (B, 6, 6)
        dfunc_root_dJ_j = -H_j[..., :3, 3:6] - I3
        U_inv_j, D_inv_j, L_inv_j = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ_j, I3
        )
        root_solve_j = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv_j, D_inv_j, L_inv_j)

        cache.update({
            "tdJ_i": tdJ_i,
            "tdJ_j": tdJ_j,
            "fcache_i": fcache_i,
            "fcache_j": fcache_j,
            "root_solve_i": root_solve_i,
            "root_solve_j": root_solve_j,
        })

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = J_i - J_j, shape (B, 3, P)."""
        root_solve_i = cache["root_solve_i"]
        root_solve_j = cache["root_solve_j"]
        scale = cache["scale"]
        segments = cache["segments"]

        # dJ_i/dp
        A_i = self.base_model.grad_analytic_jacobian(cache["tdJ_i"], segments=segments).squeeze(1) * scale
        A_tp_i = A_i[..., :3, :]  # (B, 3, P)
        dJ_i_dp = root_solve_i.solve(A_tp_i)  # (B, 3, P)

        # dJ_j/dp
        A_j = self.base_model.grad_analytic_jacobian(cache["tdJ_j"], segments=segments).squeeze(1) * scale
        A_tp_j = A_j[..., :3, :]  # (B, 3, P)
        dJ_j_dp = root_solve_j.solve(A_tp_j)  # (B, 3, P)

        # d(ΔJ)/dp = dJ_i/dp - dJ_j/dp
        return (dJ_i_dp - dJ_j_dp).contiguous()  # (B, 3, P)

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = J_i - J_j, returns shape (B, 3)."""
        fcache_i = cache["fcache_i"]
        fcache_j = cache["fcache_j"]
        root_solve_i = cache["root_solve_i"]
        root_solve_j = cache["root_solve_j"]
        scale = cache["scale"]

        # JVP for point i
        Av_i = self.base_model.grad_analytic_jvp_from_cache(fcache_i, v, out_dim=None) * scale
        if Av_i.dim() == 3:
            Av_i = Av_i[:, 0, :]
        A_tp_v_i = Av_i[..., :3]  # (B, 3)
        dJ_i = root_solve_i.solve(A_tp_v_i)  # (B, 3)

        # JVP for point j
        Av_j = self.base_model.grad_analytic_jvp_from_cache(fcache_j, v, out_dim=None) * scale
        if Av_j.dim() == 3:
            Av_j = Av_j[:, 0, :]
        A_tp_v_j = Av_j[..., :3]  # (B, 3)
        dJ_j = root_solve_j.solve(A_tp_v_j)  # (B, 3)

        return dJ_i - dJ_j  # (B, 3)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = J_i - J_j, u has shape (B, 3)."""
        fcache_i = cache["fcache_i"]
        fcache_j = cache["fcache_j"]
        root_solve_i = cache["root_solve_i"]
        root_solve_j = cache["root_solve_j"]
        scale = cache["scale"]

        # u has shape (B, 3): the cotangent for [ΔLz, ΔJ2, ΔJ3]
        if u.dim() == 1:
            u = u.unsqueeze(0)

        # VJP for point i: contributes +u (since ΔJ = J_i - J_j)
        z_i = root_solve_i.solve_T(u)  # (B, 3)
        v6_i = torch.zeros(u.shape[0], 6, device=u.device, dtype=u.dtype)
        v6_i[..., :3] = z_i
        grad_i = self.base_model.grad_analytic_vjp_from_cache(fcache_i, v6_i, out_dim=None) * scale

        # VJP for point j: contributes -u (since ΔJ = J_i - J_j)
        z_j = root_solve_j.solve_T(-u)  # (B, 3)
        v6_j = torch.zeros(u.shape[0], 6, device=u.device, dtype=u.dtype)
        v6_j[..., :3] = z_j
        grad_j = self.base_model.grad_analytic_vjp_from_cache(fcache_j, v6_j, out_dim=None) * scale

        return grad_i + grad_j

    def residuals(self, cache: Dict[str, Any], data: Tuple[Tensor, Tensor]) -> Tensor:
        """Compute residuals r = y - f.

        For action constancy, y should be zeros, so r = -ΔJ.
        However, the target from OrbitPairDataset may have shape (B, 6),
        so we only use the first 3 columns.
        """
        _, y = data
        y_pred = cache["y_pred"]

        # Handle OrbitPairDataset's (B, 6) target format
        if y.shape[-1] > 3:
            y = y[..., :3]

        return y - y_pred  # (B, 3)


class AngleLinearityImplicitProvider(ImplicitSolveProvider):
    """Implicit solve provider for angle linearity constraints.

    This provider enforces that angles evolve linearly with time along an orbit:

        θ(t) = θ_0 + Ω(J)·t

    where Ω = dH0/dJ is the frequency vector. For pairs of points (i, j) from
    the same orbit, the constraint is:

        θ_j - θ_i ≈ Ω(J) · (t_j - t_i)

    The residual uses sin() to handle angle wrapping:

        residual_k = sin(Δθ_k - Ω_k · dt)

    This naturally handles the 2π periodicity of angles and has bounded gradients.

    Inputs
    ------
    The input ``x`` has shape ``(B, 13)`` where each row is the concatenation
    of two toy coordinate vectors plus the time difference:
    ``[toy_i(6), toy_j(6), dt(1)]``.

    Targets
    -------
    The target ``y`` has shape ``(B, 3)`` and should be zeros.
    Use ``OrbitPairDataset(include_dt=True)`` to generate this format.

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance. Must expose ``base_model`` and ``__call__``.

    H0_func : callable
        Action-space Hamiltonian: H0(J) -> E, mapping (B, 3) -> (B, 1).

    dH0_dJ_func : callable, optional
        Frequency function: Ω = dH0/dJ, mapping (B, 3) -> (B, 3).
        If omitted, uses autograd.

    d2H0_dJ2_func : callable, optional
        Hessian of H0: d²H0/dJ², mapping (B, 3) -> (B, 3, 3).
        Needed for implicit differentiation. If omitted, uses autograd.

    Notes
    -----
    The canonical output dimension is 3 (one residual per angle component).
    The frequency Ω is evaluated at J_i (the actions at the first point).
    """

    Nout_canonical = 3

    def __init__(
        self,
        action_finder,
        H0_func: Callable[[Tensor], Tensor],
        *,
        dH0_dJ_func: Optional[Callable[[Tensor], Tensor]] = None,
        d2H0_dJ2_func: Optional[Callable[[Tensor], Tensor]] = None,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.H0_func = H0_func
        self.dH0_dJ_func = dH0_dJ_func
        self.d2H0_dJ2_func = d2H0_dJ2_func

    # ------------------------- helpers -------------------------

    def _split_pair(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Split paired input (B, 13) into toy_i (B, 6), toy_j (B, 6), dt (B, 1)."""
        return x[..., :6], x[..., 6:12], x[..., 12:13]

    def _dH0_dJ(self, J: Tensor) -> Tensor:
        """Compute frequency Ω = dH0/dJ."""
        if self.dH0_dJ_func is not None:
            return self.dH0_dJ_func(J)

        # Autograd fallback
        J_ = J.detach().requires_grad_(True)
        E_ = self.H0_func(J_)
        if E_.dim() == 2 and E_.size(-1) == 1:
            E_ = E_[:, 0]
        (g,) = torch.autograd.grad(E_.sum(), J_, create_graph=False)
        return g.detach()

    def _d2H0_dJ2(self, J: Tensor) -> Tensor:
        """Compute Hessian d²H0/dJ² with shape (B, 3, 3)."""
        if self.d2H0_dJ2_func is not None:
            return self.d2H0_dJ2_func(J)

        # Autograd fallback (compute full 3x3 Hessian)
        B = J.shape[0]
        J_ = J.detach().requires_grad_(True)
        E_ = self.H0_func(J_)
        if E_.dim() == 2 and E_.size(-1) == 1:
            E_ = E_[:, 0]

        # Compute gradient
        (g,) = torch.autograd.grad(E_.sum(), J_, create_graph=True)

        # Compute Hessian column by column
        H = J.new_zeros(B, 3, 3)
        for k in range(3):
            (Hk,) = torch.autograd.grad(g[:, k].sum(), J_, retain_graph=(k < 2))
            H[:, :, k] = Hk

        return H.detach()

    # ------------------------- ImplicitSolveProvider hooks -------------------------

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass without dt - returns placeholder zeros."""
        # dt is needed but not available in _forward; return zeros
        # Real computation happens in _forward_with_cache
        B = x.shape[0]
        return x.new_zeros(B, 3)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass: returns sin(Δθ - Ω·dt) with shape (B, 3)."""
        x_i, x_j, dt = self._split_pair(x)

        # Get action-angle coords for both points
        thetaJ_i = self.action_finder(x_i)  # (B, 6)
        thetaJ_j = self.action_finder(x_j)  # (B, 6)

        theta_i = thetaJ_i[..., :3]  # (B, 3)
        theta_j = thetaJ_j[..., :3]  # (B, 3)
        J_i = thetaJ_i[..., 3:6]     # (B, 3)
        J_j = thetaJ_j[..., 3:6]     # (B, 3)

        # Compute frequency Ω = dH0/dJ at J_i
        Omega = self._dH0_dJ(J_i)  # (B, 3)

        # Angle difference and expected evolution
        Delta_theta = theta_j - theta_i     # (B, 3)
        expected_evolution = Omega * dt     # (B, 3)

        # Angle residual with sin for wrapping
        arg = Delta_theta - expected_evolution  # (B, 3)
        residual = torch.sin(arg)               # (B, 3)

        # Stash intermediates for implicit cache
        cache["x_i"] = x_i
        cache["x_j"] = x_j
        cache["thetaJ_pred_i"] = thetaJ_i
        cache["thetaJ_pred_j"] = thetaJ_j
        cache["J_pred_i"] = J_i
        cache["J_pred_j"] = J_j
        cache["theta_i"] = theta_i
        cache["theta_j"] = theta_j
        cache["dt"] = dt
        cache["Omega"] = Omega
        cache["arg"] = arg

        return residual  # (B, 3)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build the implicit solve cache for both points."""
        x_i = cache["x_i"]
        x_j = cache["x_j"]
        J_i = cache["J_pred_i"]
        J_j = cache["J_pred_j"]

        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)
        cache["scale"] = scale

        # Build caches for point i
        td_i = x_i[..., :3]
        tdJ_i = torch.cat([td_i, J_i], -1)
        y_dummy_i = tdJ_i.new_zeros(tdJ_i.shape[0], 1)
        fcache_i = self.base_model.build_cache((tdJ_i, y_dummy_i), segments)

        H_i = self.base_model.grad_grad(tdJ_i)[:, 0, :, :] * scale  # (B, 6, 6)
        I3 = nestynet_extras.root_utils.construct_identity_matrix(J_i)
        dfunc_root_dJ_i = -H_i[..., :3, 3:6] - I3
        U_inv_i, D_inv_i, L_inv_i = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ_i, I3
        )
        root_solve_i = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv_i, D_inv_i, L_inv_i)

        # Build caches for point j
        td_j = x_j[..., :3]
        tdJ_j = torch.cat([td_j, J_j], -1)
        y_dummy_j = tdJ_j.new_zeros(tdJ_j.shape[0], 1)
        fcache_j = self.base_model.build_cache((tdJ_j, y_dummy_j), segments)

        H_j = self.base_model.grad_grad(tdJ_j)[:, 0, :, :] * scale  # (B, 6, 6)
        dfunc_root_dJ_j = -H_j[..., :3, 3:6] - I3
        U_inv_j, D_inv_j, L_inv_j = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ_j, I3
        )
        root_solve_j = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv_j, D_inv_j, L_inv_j)

        # Compute d²H0/dJ² at J_i for frequency gradient
        d2H0_dJ2 = self._d2H0_dJ2(J_i)  # (B, 3, 3)

        cache.update({
            "tdJ_i": tdJ_i,
            "tdJ_j": tdJ_j,
            "fcache_i": fcache_i,
            "fcache_j": fcache_j,
            "root_solve_i": root_solve_i,
            "root_solve_j": root_solve_j,
            "H_i": H_i,
            "H_j": H_j,
            "d2H0_dJ2": d2H0_dJ2,
        })

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = sin(Δθ - Ω·dt), shape (B, 3, P).

        Chain rule:
        df/dp = cos(arg) · d(arg)/dp
        d(arg)/dp = dθ_j/dp - dθ_i/dp - dt · (d²H0/dJ²) · dJ_i/dp

        where:
        dθ/dp = A_J + H_JJ · dJ/dp  (θ = ∂G/∂J depends on J implicitly)
        """
        root_solve_i = cache["root_solve_i"]
        root_solve_j = cache["root_solve_j"]
        H_i = cache["H_i"]
        H_j = cache["H_j"]
        d2H0_dJ2 = cache["d2H0_dJ2"]
        dt = cache["dt"]
        arg = cache["arg"]
        scale = cache["scale"]
        segments = cache["segments"]

        cos_arg = torch.cos(arg)  # (B, 3)

        # Compute dJ_i/dp and dθ_i/dp
        A_i = self.base_model.grad_analytic_jacobian(cache["tdJ_i"], segments=segments).squeeze(1) * scale
        A_tp_i = A_i[..., :3, :]   # (B, 3, P) - for root solve
        A_J_i = A_i[..., 3:6, :]   # (B, 3, P) - direct θ gradient

        dJ_i_dp = root_solve_i.solve(A_tp_i)  # (B, 3, P)

        # dθ_i/dp = A_J_i + H_JJ_i · dJ_i/dp
        H_JJ_i = H_i[..., 3:6, 3:6]  # (B, 3, 3)
        dtheta_i_dp = A_J_i + torch.einsum("bij,bjp->bip", H_JJ_i, dJ_i_dp)  # (B, 3, P)

        # Compute dJ_j/dp and dθ_j/dp
        A_j = self.base_model.grad_analytic_jacobian(cache["tdJ_j"], segments=segments).squeeze(1) * scale
        A_tp_j = A_j[..., :3, :]   # (B, 3, P)
        A_J_j = A_j[..., 3:6, :]   # (B, 3, P)

        dJ_j_dp = root_solve_j.solve(A_tp_j)  # (B, 3, P)

        H_JJ_j = H_j[..., 3:6, 3:6]  # (B, 3, 3)
        dtheta_j_dp = A_J_j + torch.einsum("bij,bjp->bip", H_JJ_j, dJ_j_dp)  # (B, 3, P)

        # d(Ω)/dp = (d²H0/dJ²) · dJ_i/dp
        dOmega_dp = torch.einsum("bij,bjp->bip", d2H0_dJ2, dJ_i_dp)  # (B, 3, P)

        # d(arg)/dp = dθ_j/dp - dθ_i/dp - dt · dΩ/dp
        darg_dp = dtheta_j_dp - dtheta_i_dp - dt.unsqueeze(-1) * dOmega_dp  # (B, 3, P)

        # df/dp = cos(arg) · d(arg)/dp
        df_dp = cos_arg.unsqueeze(-1) * darg_dp  # (B, 3, P)

        return df_dp.contiguous()

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = sin(Δθ - Ω·dt), returns shape (B, 3)."""
        fcache_i = cache["fcache_i"]
        fcache_j = cache["fcache_j"]
        root_solve_i = cache["root_solve_i"]
        root_solve_j = cache["root_solve_j"]
        H_i = cache["H_i"]
        H_j = cache["H_j"]
        d2H0_dJ2 = cache["d2H0_dJ2"]
        dt = cache["dt"]
        arg = cache["arg"]
        scale = cache["scale"]

        cos_arg = torch.cos(arg)  # (B, 3)

        # JVP for point i: compute dJ_i and dθ_i in direction v
        Av_i = self.base_model.grad_analytic_jvp_from_cache(fcache_i, v, out_dim=None) * scale
        if Av_i.dim() == 3:
            Av_i = Av_i[:, 0, :]
        A_tp_v_i = Av_i[..., :3]   # (B, 3)
        A_J_v_i = Av_i[..., 3:6]   # (B, 3)

        dJ_i = root_solve_i.solve(A_tp_v_i)  # (B, 3)
        H_JJ_i = H_i[..., 3:6, 3:6]
        dtheta_i = A_J_v_i + torch.einsum("bij,bj->bi", H_JJ_i, dJ_i)  # (B, 3)

        # JVP for point j
        Av_j = self.base_model.grad_analytic_jvp_from_cache(fcache_j, v, out_dim=None) * scale
        if Av_j.dim() == 3:
            Av_j = Av_j[:, 0, :]
        A_tp_v_j = Av_j[..., :3]
        A_J_v_j = Av_j[..., 3:6]

        dJ_j = root_solve_j.solve(A_tp_v_j)  # (B, 3)
        H_JJ_j = H_j[..., 3:6, 3:6]
        dtheta_j = A_J_v_j + torch.einsum("bij,bj->bi", H_JJ_j, dJ_j)  # (B, 3)

        # dΩ in direction v
        dOmega = torch.einsum("bij,bj->bi", d2H0_dJ2, dJ_i)  # (B, 3)

        # d(arg) in direction v
        darg = dtheta_j - dtheta_i - dt * dOmega  # (B, 3)

        # df in direction v
        df = cos_arg * darg  # (B, 3)

        return df

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = sin(Δθ - Ω·dt), u has shape (B, 3)."""
        fcache_i = cache["fcache_i"]
        fcache_j = cache["fcache_j"]
        root_solve_i = cache["root_solve_i"]
        root_solve_j = cache["root_solve_j"]
        H_i = cache["H_i"]
        H_j = cache["H_j"]
        d2H0_dJ2 = cache["d2H0_dJ2"]
        dt = cache["dt"]
        arg = cache["arg"]
        scale = cache["scale"]

        if u.dim() == 1:
            u = u.unsqueeze(0)

        cos_arg = torch.cos(arg)  # (B, 3)

        # Pull back through sin: u_arg = cos(arg) * u
        u_arg = cos_arg * u  # (B, 3)

        # u_arg flows to:
        # - dθ_j with +u_arg
        # - dθ_i with -u_arg
        # - dΩ with -dt·u_arg

        # VJP through dθ_j/dp = A_J_j + H_JJ_j · dJ_j/dp
        # u_theta_j = +u_arg
        # Contribution from A_J_j: direct VJP with (0, 0, 0, u_theta_j) in 6D
        # Contribution from H_JJ_j · dJ_j: needs VJP through root solve

        # Total u_J_j from H_JJ_j^T u_theta_j
        H_JJ_j = H_j[..., 3:6, 3:6]
        u_J_j_from_theta = torch.einsum("bji,bj->bi", H_JJ_j, u_arg)  # (B, 3)

        # VJP through root solve for j
        z_j = root_solve_j.solve_T(u_J_j_from_theta)  # (B, 3)
        v6_j = torch.zeros(u.shape[0], 6, device=u.device, dtype=u.dtype)
        v6_j[..., :3] = z_j
        v6_j[..., 3:6] = u_arg  # Direct contribution to A_J_j
        grad_j = self.base_model.grad_analytic_vjp_from_cache(fcache_j, v6_j, out_dim=None) * scale

        # VJP through dθ_i/dp = A_J_i + H_JJ_i · dJ_i/dp
        # u_theta_i = -u_arg
        H_JJ_i = H_i[..., 3:6, 3:6]
        u_J_i_from_theta = torch.einsum("bji,bj->bi", H_JJ_i, -u_arg)  # (B, 3)

        # VJP through dΩ/dp = (d²H0/dJ²) · dJ_i/dp
        # u_Omega = -dt·u_arg
        u_Omega = -dt * u_arg  # (B, 3)
        u_J_i_from_Omega = torch.einsum("bji,bj->bi", d2H0_dJ2, u_Omega)  # (B, 3)

        # Total u_J_i
        u_J_i_total = u_J_i_from_theta + u_J_i_from_Omega  # (B, 3)

        # VJP through root solve for i
        z_i = root_solve_i.solve_T(u_J_i_total)  # (B, 3)
        v6_i = torch.zeros(u.shape[0], 6, device=u.device, dtype=u.dtype)
        v6_i[..., :3] = z_i
        v6_i[..., 3:6] = -u_arg  # Direct contribution to A_J_i
        grad_i = self.base_model.grad_analytic_vjp_from_cache(fcache_i, v6_i, out_dim=None) * scale

        return grad_i + grad_j


# ---------------------------------------------------------------------------
# Combined Training Utilities
# ---------------------------------------------------------------------------

def create_hj_training_factories(
    action_finder,
    pointwise_loader,
    pair_loader,
    H0_func: Callable[[Tensor], Tensor],
    dH0_dJ_func: Optional[Callable[[Tensor], Tensor]] = None,
    *,
    pointwise_weight: float = 1.0,
    pair_weight: float = 1.0,
    device: Optional[torch.device] = None,
) -> Tuple[Callable, Callable]:
    """Create residual module factories for combined H-J training.

    This utility creates two factories for the Predictive_LM_Optimizer:
    one for pointwise invariant constraints (E, Lz) and one for pairwise
    action constancy constraints.

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance with a generating function model.

    pointwise_loader : DataLoader
        DataLoader yielding (x, y) batches from PointwiseHJDataset.
        x: toy coordinates (θ', J') with shape (B, 6)
        y: invariant labels [E_true, Lz_true] with shape (B, 2)

    pair_loader : DataLoader
        DataLoader yielding (x_pair, y_dummy) batches from OrbitPairDataset.
        x_pair: concatenated toy coords [toy_i, toy_j] with shape (B, 12)
        y_dummy: zeros with shape (B, 6) or (B, 3)

    H0_func : callable
        Action-space Hamiltonian: H0(J) -> E, mapping (B, 3) -> (B, 1).

    dH0_dJ_func : callable, optional
        Gradient ∂H0/∂J with shape (B, 3). If omitted, uses autograd.

    pointwise_weight : float, default 1.0
        Weight for pointwise (E, Lz) residuals.

    pair_weight : float, default 1.0
        Weight for pairwise action constancy residuals.

    device : torch.device, optional
        Device for computation.

    Returns
    -------
    pointwise_factory : callable
        Factory function: (opt) -> ResidualsModule for pointwise constraints.

    pair_factory : callable
        Factory function: (opt) -> ResidualsModule for pairwise constraints.

    Example
    -------
    >>> from nestynet.optimizer import ResidualsModule, Predictive_LM_Optimizer, LMConfig
    >>> from nestynet.adaptors.HJ_adaptors import create_hj_training_factories
    >>>
    >>> # Create factories
    >>> pointwise_factory, pair_factory = create_hj_training_factories(
    ...     action_finder,
    ...     pointwise_loader,
    ...     pair_loader,
    ...     H0_func=lambda J: Isochrone_H0_from_actions(J, M, b),
    ...     dH0_dJ_func=lambda J: Isochrone_dH0_dJ_from_actions(J, M, b),
    ...     pointwise_weight=1.0,
    ...     pair_weight=0.1,
    ... )
    >>>
    >>> # Create optimizer with both factories
    >>> cfg = LMConfig(LM_strategy='explicit', max_iter=1000)
    >>> opt = Predictive_LM_Optimizer(
    ...     model.parameters(),
    ...     [pointwise_factory, pair_factory],
    ...     cfg=cfg,
    ... )
    >>>
    >>> # Training loop
    >>> for epoch in range(cfg.max_iter):
    ...     loss, loss_val = opt.step()
    ...     if opt.state.get('halt'):
    ...         break
    """
    # Import here to avoid circular imports
    from nestynet.optimizer.gauss_newton_ops import ResidualsModule

    def pointwise_factory(opt):
        """Factory for pointwise (E, Lz) constraints."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_func,
            dH0_dJ_func=dH0_dJ_func,
        )
        return ResidualsModule(
            [provider],
            dataloader=pointwise_loader,
            device=device,
            weight=pointwise_weight,
        )

    def pair_factory(opt):
        """Factory for pairwise action constancy constraints."""
        provider = PairActionsImplicitProvider(action_finder)
        return ResidualsModule(
            [provider],
            dataloader=pair_loader,
            device=device,
            weight=pair_weight,
        )

    return pointwise_factory, pair_factory


def create_hj_training_system(
    action_finder,
    orbit_xv_list,
    orbit_t_list,
    toy_map: Callable[[Tensor], Tensor],
    energy_func: Callable[[Tensor], Tensor],
    H0_func: Callable[[Tensor], Tensor],
    dH0_dJ_func: Optional[Callable[[Tensor], Tensor]] = None,
    lz_func: Optional[Callable[[Tensor], Tensor]] = None,
    *,
    pointwise_batch_size: int = 256,
    n_pairs: int = 10000,
    pair_batch_size: int = 256,
    dt_min: float = 0.0,
    filter_unbound: bool = True,
    pointwise_weight: float = 1.0,
    pair_weight: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[Callable, Callable]:
    """Create complete H-J training system from orbit data.

    This is a high-level convenience function that:
    1. Creates PointwiseHJDataset and OrbitPairDataset from orbit data
    2. Wraps them in DataLoaders
    3. Returns factories for the optimizer

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance.

    orbit_xv_list : list of Tensors
        Phase-space orbit data, each (N_i, 6) = (x, y, z, vx, vy, vz).

    orbit_t_list : list of Tensors
        Time arrays for each orbit, each (N_i,).

    toy_map : callable
        Maps phase-space (B, 6) -> toy action-angles (B, 6).

    energy_func : callable
        Computes target energy from phase-space (B, 6) -> (B, 1).

    H0_func : callable
        Action-space Hamiltonian: H0(J) -> E.

    dH0_dJ_func : callable, optional
        Gradient ∂H0/∂J. Uses autograd if omitted.

    lz_func : callable, optional
        Computes Lz from phase-space. Default: x*vy - y*vx.

    pointwise_batch_size : int, default 256
        Batch size for pointwise dataloader.

    n_pairs : int, default 10000
        Number of pairs per epoch for action constancy.

    pair_batch_size : int, default 256
        Batch size for pair dataloader.

    dt_min : float, default 0.0
        Minimum time separation for pair selection.

    filter_unbound : bool, default True
        Filter out unbound orbits (E > 0).

    pointwise_weight : float, default 1.0
        Weight for pointwise constraints.

    pair_weight : float, default 1.0
        Weight for pairwise constraints.

    device : torch.device, optional
        Device for computation.

    dtype : torch.dtype, optional
        Data type (default: torch.float64).

    Returns
    -------
    pointwise_factory : callable
        Factory for pointwise ResidualsModule.

    pair_factory : callable
        Factory for pairwise ResidualsModule.

    Example
    -------
    >>> from nestynet.adaptors.HJ_adaptors import create_hj_training_system
    >>>
    >>> # Create complete training system from orbit data
    >>> pointwise_factory, pair_factory = create_hj_training_system(
    ...     action_finder,
    ...     orbit_xv_list,
    ...     orbit_t_list,
    ...     toy_map=lambda xv: toy_model(xv),
    ...     energy_func=lambda xv: target_energy(xv),
    ...     H0_func=lambda J: toy_H0(J),
    ...     n_pairs=10000,
    ...     pair_weight=0.1,
    ... )
    >>>
    >>> # Use with optimizer
    >>> opt = Predictive_LM_Optimizer(
    ...     model.parameters(),
    ...     [pointwise_factory, pair_factory],
    ...     cfg=LMConfig(max_iter=1000),
    ... )
    """
    # Import here to avoid circular imports
    from torch.utils.data import DataLoader

    from nestynet.dataloader.hj_datasets import (
        OrbitPairDataset,
        PointwiseHJDataset,
    )

    dtype = dtype or torch.float64

    # Create pointwise dataset
    pointwise_dataset = PointwiseHJDataset(
        xv_data=orbit_xv_list,
        toy_map=toy_map,
        energy_func=energy_func,
        lz_func=lz_func,
        filter_unbound=filter_unbound,
        device=device,
        dtype=dtype,
    )
    pointwise_loader = DataLoader(
        pointwise_dataset,
        batch_size=pointwise_batch_size,
        shuffle=True,
    )

    # Precompute toy coordinates for pair dataset
    toy_list = []
    for xv in orbit_xv_list:
        xv = xv.to(dtype=dtype)
        with torch.no_grad():
            toy = toy_map(xv)
        toy_list.append(toy)

    # Create pair dataset
    pair_dataset = OrbitPairDataset(
        toy_list=toy_list,
        t_list=orbit_t_list,
        n_pairs=n_pairs,
        dt_min=dt_min,
        device=device,
        dtype=dtype,
    )
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=pair_batch_size,
        shuffle=False,  # Pairs are already random
    )

    return create_hj_training_factories(
        action_finder,
        pointwise_loader,
        pair_loader,
        H0_func=H0_func,
        dH0_dJ_func=dH0_dJ_func,
        pointwise_weight=pointwise_weight,
        pair_weight=pair_weight,
        device=device,
    )


# ---------------------------------------------------------------------------
# Learnable H0 Module (Phase 5)
# ---------------------------------------------------------------------------

class LearnableH0Module(torch.nn.Module):
    """Base class for learnable action-space Hamiltonians.

    This class provides a framework for H0 potentials with learnable parameters.
    Subclasses implement specific potentials (e.g., isochrone, NFW, etc.).

    The module provides both the Hamiltonian H0(J) and its gradient dH0/dJ,
    with automatic gradient computation w.r.t. the learnable parameters.

    Subclasses must implement:
    - forward(J) -> E: Compute H0(J)
    - gradient(J) -> dH0/dJ: Compute frequency vector

    Subclasses should also implement:
    - per_sample_param_gradients(J) -> Dict[str, Tensor]: Compute per-sample
      gradients dH0/dp_i for each sample in the batch. This is required for
      correct implicit differentiation. Without this, the autograd fallback
      averages the sum of gradients by batch size, which is only valid when
      all per-sample gradients are identical (debug/testing use only).
    """

    def forward(self, J: Tensor) -> Tensor:
        """Compute H0(J).

        Parameters
        ----------
        J : Tensor
            Actions with shape (B, 3) = (Lz, J2, J3).

        Returns
        -------
        E : Tensor
            Energy with shape (B, 1).
        """
        raise NotImplementedError

    def gradient(self, J: Tensor) -> Tensor:
        """Compute dH0/dJ (frequency vector).

        Parameters
        ----------
        J : Tensor
            Actions with shape (B, 3).

        Returns
        -------
        Omega : Tensor
            Frequencies with shape (B, 3).
        """
        raise NotImplementedError

    def hessian(self, J: Tensor) -> Tensor:
        """Compute d²H0/dJ² (Hessian).

        Default implementation uses autograd.

        Parameters
        ----------
        J : Tensor
            Actions with shape (B, 3).

        Returns
        -------
        H : Tensor
            Hessian with shape (B, 3, 3).
        """
        B = J.shape[0]
        J_ = J.detach().requires_grad_(True)
        E_ = self.forward(J_)
        if E_.dim() == 2 and E_.size(-1) == 1:
            E_ = E_[:, 0]

        # Compute gradient
        (g,) = torch.autograd.grad(E_.sum(), J_, create_graph=True)

        # Compute Hessian column by column
        H = J.new_zeros(B, 3, 3)
        for k in range(3):
            (Hk,) = torch.autograd.grad(g[:, k].sum(), J_, retain_graph=(k < 2))
            H[:, :, k] = Hk

        return H.detach()

    def forward_with_grad(self, J: Tensor) -> Tensor:
        """Compute H0(J) with gradient tracking w.r.t. learnable parameters.

        Override this in subclasses to provide a tensor-based implementation
        that allows autograd to track gradients through the learnable parameters.

        Default implementation falls back to forward(), which may not track
        gradients properly if it uses float() conversions internally.
        """
        return self.forward(J)

    def h0_param_gradient(self, J: Tensor) -> Dict[str, Tensor]:
        """Compute gradients of H0 w.r.t. learnable parameters.

        This uses autograd to compute dH0/dp for each learnable parameter p.

        Parameters
        ----------
        J : Tensor
            Actions with shape (B, 3).

        Returns
        -------
        grads : dict
            Dictionary mapping parameter names to their gradients.
            Each gradient has shape (B, 1) (dH0/dp for each sample).
        """
        J_ = J.detach()
        # Use forward_with_grad to ensure gradient tracking through parameters
        E = self.forward_with_grad(J_)
        if E.dim() == 1:
            E = E.unsqueeze(-1)

        grads = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                # Compute dE/dparam for each sample
                # E is (B, 1), param is typically scalar or small
                (g,) = torch.autograd.grad(
                    E.sum(), param, create_graph=False, retain_graph=True
                )
                grads[name] = g
        return grads


class IsochroneLearnableH0(LearnableH0Module):
    """Isochrone H0 with learnable mass and scale parameters.

    The isochrone Hamiltonian is:

        H0(J) = -G*M / (b + sqrt(b² + r_a²))

    where r_a is the apocentric radius computed from actions J = (Lz, J2, J3).

    Parameters
    ----------
    M_init : float, default 1.0
        Initial mass parameter.

    b_init : float, default 0.3
        Initial scale length parameter.

    learn_M : bool, default True
        Whether to make M a learnable parameter.

    learn_b : bool, default True
        Whether to make b a learnable parameter.

    smooth_abs : float, default 0.0
        Smoothing parameter for |Lz| to handle Lz=0 differentiably.

    G : float, default 1.0
        Gravitational constant (set to 1 for natural units).

    dtype : torch.dtype, optional
        Data type for parameters.

    device : torch.device, optional
        Device for parameters.

    Example
    -------
    >>> h0_module = IsochroneLearnableH0(M_init=1.0, b_init=0.3)
    >>> J = torch.randn(32, 3)
    >>> E = h0_module(J)  # Shape (32, 1)
    >>> Omega = h0_module.gradient(J)  # Shape (32, 3)
    """

    def __init__(
        self,
        M_init: float = 1.0,
        b_init: float = 0.3,
        *,
        learn_M: bool = True,
        learn_b: bool = True,
        smooth_abs: float = 0.0,
        G: float = 1.0,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        dtype = dtype or torch.float64
        self.smooth_abs = smooth_abs
        self.G = G

        # Mass parameter
        M_tensor = torch.tensor(M_init, dtype=dtype, device=device)
        if learn_M:
            self.M = torch.nn.Parameter(M_tensor)
        else:
            self.register_buffer("M", M_tensor)

        # Scale length parameter
        b_tensor = torch.tensor(b_init, dtype=dtype, device=device)
        if learn_b:
            self.b = torch.nn.Parameter(b_tensor)
        else:
            self.register_buffer("b", b_tensor)

        self._tiny = 1.0e-10

    def _smooth_abs(self, x: Tensor) -> Tensor:
        """Smooth absolute value: sqrt(x² + ε²)."""
        if self.smooth_abs > 0:
            return torch.sqrt(x**2 + self.smooth_abs**2)
        return torch.abs(x)

    def _forward_tensor(self, J: Tensor, M: Tensor, b: Tensor) -> Tensor:
        """Compute H0 with tensor M and b (allows gradient tracking).

        Uses the isochrone formula:
            E = -M² / (2 * denom²)
        where:
            L = J2 + |Lz|
            alpha = sqrt(L² + 4*M*b)
            denom = J3 + 0.5*(L + alpha)
        """
        Lz = J[..., 0:1]
        J2 = J[..., 1:2]
        J3 = J[..., 2:3]

        L = J2 + self._smooth_abs(Lz)
        alpha = torch.sqrt(L**2 + 4.0 * M * b + self._tiny)
        denom = J3 + 0.5 * (L + alpha)
        denom = torch.clamp(denom, min=self._tiny)
        E = -(M**2) / (2.0 * denom**2)
        return E

    def forward(self, J: Tensor) -> Tensor:
        """Compute isochrone H0(J).

        Uses float conversion for M, b to match original Isochrone_H0_from_actions.
        For gradient tracking w.r.t. M, b, use forward_with_grad() instead.
        """
        from nestynet_extras.isochrone import Isochrone_H0_from_actions

        return Isochrone_H0_from_actions(
            J, float(self.M), float(self.b), smooth_abs=self.smooth_abs
        )

    def forward_with_grad(self, J: Tensor) -> Tensor:
        """Compute H0(J) with gradient tracking w.r.t. M and b.

        This method keeps M and b as tensors so autograd can track gradients.
        """
        return self._forward_tensor(J, self.M, self.b)

    def gradient(self, J: Tensor) -> Tensor:
        """Compute isochrone dH0/dJ (frequencies)."""
        from nestynet_extras.isochrone import Isochrone_dH0_dJ_from_actions

        return Isochrone_dH0_dJ_from_actions(
            J, float(self.M), float(self.b), smooth_abs=self.smooth_abs
        )

    def toy_map(self, xv: Tensor) -> Tensor:
        """Compute toy action-angles from phase-space coordinates.

        This provides a consistent toy map using the current M and b values.

        Parameters
        ----------
        xv : Tensor
            Phase-space coordinates (x, y, z, vx, vy, vz) with shape (B, 6).

        Returns
        -------
        toy : Tensor
            Toy action-angles (θ', J') with shape (B, 6).
        """
        from nestynet_extras.isochrone import Isochrone_Analytic_fun

        actions_angles, _, _ = Isochrone_Analytic_fun(
            xv, float(self.M), float(self.b)
        )
        return actions_angles

    def energy_from_xv(self, xv: Tensor) -> Tensor:
        """Compute energy from phase-space coordinates.

        Parameters
        ----------
        xv : Tensor
            Phase-space coordinates with shape (B, 6).

        Returns
        -------
        E : Tensor
            Energy with shape (B, 1).
        """
        from nestynet_extras.isochrone import Isochrone_energy_from_xv

        return Isochrone_energy_from_xv(xv, float(self.M), float(self.b))

    def per_sample_param_gradients(self, J: Tensor) -> Dict[str, Tensor]:
        """Compute per-sample gradients of E w.r.t. M and b.

        Returns per-sample dE/dM and dE/db analytically.

        For the isochrone formula:
            E = -M² / (2 * denom²)
            denom = J3 + 0.5 * (L + alpha)
            alpha = sqrt(L² + 4*M*b)
            L = J2 + |Lz|

        Derivatives:
            dE/dM = -M/denom² + M²b / (denom³ * alpha)
            dE/db = M³ / (denom³ * alpha)

        Returns
        -------
        grads : dict
            Dictionary with 'M' and 'b' keys, each mapping to
            per-sample gradients with shape (B, 1).
        """
        Lz = J[..., 0:1]
        J2 = J[..., 1:2]
        J3 = J[..., 2:3]

        M = self.M
        b = self.b

        L = J2 + self._smooth_abs(Lz)
        alpha = torch.sqrt(L**2 + 4.0 * M * b + self._tiny)
        denom = J3 + 0.5 * (L + alpha)
        denom = torch.clamp(denom, min=self._tiny)

        grads = {}

        # dE/dM = -M/denom² + M²b / (denom³ * alpha)
        if isinstance(self.M, torch.nn.Parameter):
            dE_dM = -M / denom**2 + (M**2 * b) / (denom**3 * alpha)
            grads['M'] = dE_dM

        # dE/db = M³ / (denom³ * alpha)
        if isinstance(self.b, torch.nn.Parameter):
            dE_db = (M**3) / (denom**3 * alpha)
            grads['b'] = dE_db

        return grads


class HJLearnableH0Provider(ImplicitSolveProvider):
    """H-J provider with learnable H0 parameters.

    This provider extends HJInvariantsImplicitProvider to include learnable
    parameters in the H0 function. The Jacobian includes gradients w.r.t.
    both the generating function parameters and the H0 parameters.

    The combined parameter vector is:
        [p_G, p_H0]

    where p_G are the generating function parameters (from action_finder.base_model)
    and p_H0 are the H0 parameters (from h0_module).

    Inputs
    ------
    Same as HJInvariantsImplicitProvider: toy coordinates (θ', J') with shape (B, 6).

    Targets
    -------
    Invariant labels [E_true, Lz_true] with shape (B, 2).

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance with base_model attribute.

    h0_module : LearnableH0Module
        A LearnableH0Module instance (e.g., IsochroneLearnableH0).

    Notes
    -----
    The Jacobian is partitioned as:
        J_r = [J_G, J_H0]

    where:
    - J_G = df/dp_G (gradients w.r.t. generating function parameters)
    - J_H0 = df/dp_H0 (gradients w.r.t. H0 parameters)

    The H0 parameter gradients are computed via autograd, while the generating
    function gradients use implicit differentiation as in HJInvariantsImplicitProvider.
    """

    Nout_canonical = 2

    def __init__(
        self,
        action_finder,
        h0_module: LearnableH0Module,
        *,
        dataloader=None,
        device=None,
        **kw,
    ):
        super().__init__(action_finder.base_model, dataloader=dataloader, device=device, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.h0_module = h0_module

        # Cache the H0 parameter count and names
        self._h0_param_names = [name for name, p in h0_module.named_parameters() if p.requires_grad]
        self._n_h0_params = sum(p.numel() for p in h0_module.parameters() if p.requires_grad)

    @property
    def n_h0_params(self) -> int:
        """Number of learnable H0 parameters."""
        return self._n_h0_params

    def get_h0_params_flat(self) -> Tensor:
        """Get flattened H0 parameters."""
        params = [p.view(-1) for p in self.h0_module.parameters() if p.requires_grad]
        if not params:
            return torch.tensor([], device=self.base_model.device if hasattr(self.base_model, 'device') else 'cpu')
        return torch.cat(params)

    # ------------------------- helpers -------------------------

    @staticmethod
    def _as_col(y: Tensor) -> Tensor:
        if y.dim() == 1:
            return y.unsqueeze(-1)
        return y

    def _dH0_dJ(self, J: Tensor) -> Tensor:
        """Compute dH0/dJ using the h0_module."""
        return self.h0_module.gradient(J)

    # ------------------------- ImplicitSolveProvider hooks -------------------------

    def _forward(self, x: Tensor) -> Tensor:
        """Forward pass: returns [E_pred, Jphi_pred] with shape (B, 2)."""
        y_pred_aa = self.action_finder(x)
        J = y_pred_aa[..., 3:6]
        E = self._as_col(self.h0_module(J))
        Jphi = J[..., 0:1]
        return torch.cat([E, Jphi], dim=-1)

    def _forward_with_cache(self, x: Tensor, cache: Dict[str, Any]) -> Tensor:
        """Forward pass that stashes intermediates."""
        y_pred_aa = self.action_finder(x)
        J = y_pred_aa[..., 3:6]

        # Stash intermediates
        cache["thetaJ_pred"] = y_pred_aa
        cache["J_pred"] = J
        cache["dH0_dJ"] = self._dH0_dJ(J)

        E = self._as_col(self.h0_module(J))
        Jphi = J[..., 0:1]
        return torch.cat([E, Jphi], dim=-1)

    def _build_implicit_cache(self, cache: Dict[str, Any], data, segments: Optional[Tensor]) -> None:
        """Build the implicit solve cache (same as HJInvariantsImplicitProvider)."""
        x = cache["x"]
        J = cache["J_pred"]

        td = x[..., :3]
        tdJ = torch.cat([td, J], -1)

        y_dummy = tdJ.new_zeros(tdJ.shape[0], 1)
        fcache = self.base_model.build_cache((tdJ, y_dummy), segments)

        scale = getattr(self.action_finder, "tJmodel_scale", 1.0)
        H = self.base_model.grad_grad(tdJ)[:, 0, :, :] * scale

        I3 = nestynet_extras.root_utils.construct_identity_matrix(J)
        dfunc_root_dJ = -H[..., :3, 3:6] - I3
        U_inv, D_inv, L_inv = nestynet_extras.root_utils.udl_inv_decomposition_3D_optimized(
            dfunc_root_dJ, I3
        )
        root_solve = nestynet_extras.root_utils.make_implicit_solve_cache(U_inv, D_inv, L_inv)

        cache.update({
            "tdJ": tdJ,
            "fcache": fcache,
            "root_solve": root_solve,
            "scale": scale,
        })

    def _compute_df_dp(self, cache: Dict[str, Any]) -> Tensor:
        """Compute df/dp for f = [H0(J), Jphi], including H0 parameters.

        Returns shape (B, 2, P_total) where P_total = P_G + P_H0.
        """
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]
        scale = cache["scale"]
        segments = cache["segments"]
        J = cache["J_pred"]
        B = J.shape[0]

        # --- Generating function gradients (same as HJInvariantsImplicitProvider) ---
        A = self.base_model.grad_analytic_jacobian(cache["tdJ"], segments=segments).squeeze(1) * scale
        A_tp = A[..., :3, :]

        dJ_dp_G = root_solve.solve(A_tp)

        # Channel 0: dE/dp_G = (dH0/dJ) · (dJ/dp_G)
        dE_dp_G = torch.einsum("bi,bip->bp", dHdJ, dJ_dp_G)

        # Channel 1: dJphi/dp_G = dJ[..., 0]/dp_G
        dJphi_dp_G = dJ_dp_G[:, 0, :]

        J_G = torch.stack([dE_dp_G, dJphi_dp_G], dim=1)  # (B, 2, P_G)

        # --- H0 parameter gradients ---
        if self._n_h0_params > 0:
            J_detached = J.detach()

            # Use per_sample_param_gradients if available (analytical per-sample grads)
            if hasattr(self.h0_module, 'per_sample_param_gradients'):
                per_sample_grads = self.h0_module.per_sample_param_gradients(J_detached)
                dE_dp_H0_list = []
                for name, param in self.h0_module.named_parameters():
                    if param.requires_grad and name in per_sample_grads:
                        dE_dp_H0_list.append(per_sample_grads[name])  # (B, 1)

                if dE_dp_H0_list:
                    dE_dp_H0 = torch.cat(dE_dp_H0_list, dim=-1)  # (B, P_H0)
                else:
                    dE_dp_H0 = J.new_zeros(B, 0)
            else:
                # DEBUG/TESTING FALLBACK: Use autograd to approximate per-sample grads.
                # This is mathematically incorrect: autograd gives sum-of-gradients,
                # not per-sample gradients. Dividing by B is only valid when all
                # per-sample gradients are identical. For production use, implement
                # per_sample_param_gradients() in your H0 module.
                E = self.h0_module.forward_with_grad(J_detached)
                if E.dim() == 1:
                    E = E.unsqueeze(-1)

                dE_dp_H0_list = []
                for name, param in self.h0_module.named_parameters():
                    if param.requires_grad:
                        (g,) = torch.autograd.grad(
                            E.sum(), param, create_graph=False, retain_graph=True
                        )
                        # Approximate per-sample gradient by averaging (debug only)
                        dE_dp_H0_list.append((g / B).expand(B).unsqueeze(-1))  # (B, 1)

                if dE_dp_H0_list:
                    dE_dp_H0 = torch.cat(dE_dp_H0_list, dim=-1)  # (B, P_H0)
                else:
                    dE_dp_H0 = J.new_zeros(B, 0)

            # Jphi doesn't depend on H0 params
            dJphi_dp_H0 = J.new_zeros(B, self._n_h0_params)

            J_H0 = torch.stack([dE_dp_H0, dJphi_dp_H0], dim=1)  # (B, 2, P_H0)

            # Concatenate
            return torch.cat([J_G, J_H0], dim=-1).contiguous()  # (B, 2, P_total)
        else:
            return J_G.contiguous()

    def _implicit_jvp_f(self, cache: Dict[str, Any], v: Tensor) -> Tensor:
        """Compute (df/dp)·v for f = [E, Jphi], including H0 parameters."""
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]
        scale = cache["scale"]
        J = cache["J_pred"]
        B = J.shape[0]

        # Split v into generating function and H0 parts
        P_G = sum(p.numel() for p in self.base_model.parameters())
        v_G = v[:P_G]
        v_H0 = v[P_G:] if self._n_h0_params > 0 else None

        # --- Generating function JVP ---
        Av = self.base_model.grad_analytic_jvp_from_cache(fcache, v_G, out_dim=None) * scale
        if Av.dim() == 3:
            Av = Av[:, 0, :]
        A_tp_v = Av[..., :3]

        dJ = root_solve.solve(A_tp_v)
        dE_G = (dHdJ * dJ).sum(dim=-1)
        dJphi_G = dJ[..., 0]

        # --- H0 parameter JVP ---
        if v_H0 is not None and len(v_H0) > 0:
            J_detached = J.detach()

            # Use per_sample_param_gradients if available
            if hasattr(self.h0_module, 'per_sample_param_gradients'):
                per_sample_grads = self.h0_module.per_sample_param_gradients(J_detached)
                dE_H0 = J.new_zeros(B)
                idx = 0
                for name, param in self.h0_module.named_parameters():
                    if param.requires_grad and name in per_sample_grads:
                        n = param.numel()
                        # dE_i = (dE_i/dp) * v_p for each sample
                        dE_H0 = dE_H0 + per_sample_grads[name].squeeze(-1) * v_H0[idx:idx+n].sum()
                        idx += n
            else:
                # DEBUG/TESTING FALLBACK - see _compute_df_dp for explanation
                E = self.h0_module.forward_with_grad(J_detached)
                if E.dim() == 1:
                    E = E.unsqueeze(-1)

                dE_H0 = E.new_zeros(B)
                idx = 0
                for name, param in self.h0_module.named_parameters():
                    if param.requires_grad:
                        n = param.numel()
                        (g,) = torch.autograd.grad(
                            E.sum(), param, create_graph=False, retain_graph=True
                        )
                        # Approximate per-sample gradient by averaging (debug only)
                        dE_H0 = dE_H0 + (g / B) * v_H0[idx:idx+n].sum()
                        idx += n

            dJphi_H0 = J.new_zeros(B)  # Jphi doesn't depend on H0 params
        else:
            dE_H0 = dE_G.new_zeros(B)
            dJphi_H0 = dE_G.new_zeros(B)

        dE = dE_G + dE_H0
        dJphi = dJphi_G + dJphi_H0

        return torch.stack([dE, dJphi], dim=-1)

    def _implicit_vjp_f(self, cache: Dict[str, Any], u: Tensor) -> Tensor:
        """Compute (df/dp)^T·u for f = [E, Jphi], including H0 parameters."""
        fcache = cache["fcache"]
        root_solve = cache["root_solve"]
        dHdJ = cache["dH0_dJ"]
        scale = cache["scale"]
        J = cache["J_pred"]
        B = J.shape[0]

        if u.dim() == 1:
            u = u.unsqueeze(0)
        u_E = u[..., 0]
        u_Jphi = u[..., 1]

        # --- Generating function VJP ---
        uJ_from_E = dHdJ * u_E.unsqueeze(-1)
        uJ_from_Jphi = u.new_zeros(B, 3)
        uJ_from_Jphi[..., 0] = u_Jphi
        uJ = uJ_from_E + uJ_from_Jphi

        z = root_solve.solve_T(uJ)
        v6 = torch.zeros(B, 6, device=uJ.device, dtype=uJ.dtype)
        v6[..., :3] = z
        grad_G = self.base_model.grad_analytic_vjp_from_cache(fcache, v6, out_dim=None) * scale

        # Ensure grad_G is 1D (sum over batch if necessary)
        if grad_G.dim() > 1:
            grad_G = grad_G.sum(dim=0)

        # --- H0 parameter VJP ---
        if self._n_h0_params > 0:
            J_detached = J.detach()

            # Use per_sample_param_gradients if available
            if hasattr(self.h0_module, 'per_sample_param_gradients'):
                per_sample_grads = self.h0_module.per_sample_param_gradients(J_detached)
                grad_H0_list = []
                for name, param in self.h0_module.named_parameters():
                    if param.requires_grad and name in per_sample_grads:
                        # VJP: sum over batch of u_E_i * dE_i/dp
                        grad_p = (u_E.unsqueeze(-1) * per_sample_grads[name]).sum()
                        grad_H0_list.append(grad_p.view(-1))
            else:
                # DEBUG/TESTING FALLBACK - see _compute_df_dp for explanation
                E = self.h0_module.forward_with_grad(J_detached)
                if E.dim() == 1:
                    E = E.unsqueeze(-1)

                grad_H0_list = []
                for name, param in self.h0_module.named_parameters():
                    if param.requires_grad:
                        (g,) = torch.autograd.grad(
                            E.sum(), param, create_graph=False, retain_graph=True
                        )
                        # Approximate per-sample gradient by averaging (debug only)
                        grad_H0_list.append((u_E.sum() * g / B).view(-1))

            if grad_H0_list:
                grad_H0 = torch.cat(grad_H0_list)
            else:
                grad_H0 = grad_G.new_zeros(0)

            # Concatenate
            return torch.cat([grad_G, grad_H0])
        else:
            return grad_G

    def parameters(self):
        """Yield all parameters: generating function + H0."""
        yield from self.base_model.parameters()
        yield from self.h0_module.parameters()

    def h0_parameters(self):
        """Yield only H0 parameters."""
        yield from self.h0_module.parameters()

    def get_h0_param_dict(self) -> Dict[str, Tensor]:
        """Get current H0 parameters as a dictionary."""
        return {name: param.data.clone() for name, param in self.h0_module.named_parameters()}


def create_learnable_h0_training_factories(
    action_finder,
    h0_module: LearnableH0Module,
    pointwise_loader,
    pair_loader=None,
    *,
    pointwise_weight: float = 1.0,
    pair_weight: float = 1.0,
    device: Optional[torch.device] = None,
) -> Tuple[Callable, Optional[Callable]]:
    """Create residual module factories for H-J training with learnable H0.

    This is similar to create_hj_training_factories but uses HJLearnableH0Provider
    which includes H0 parameters in the optimization.

    Parameters
    ----------
    action_finder:
        Your ActionFinder instance with a generating function model.

    h0_module : LearnableH0Module
        Learnable H0 module (e.g., IsochroneLearnableH0).

    pointwise_loader : DataLoader
        DataLoader for pointwise (E, Lz) constraints.

    pair_loader : DataLoader, optional
        DataLoader for pairwise action constancy constraints.
        If None, only pointwise training is set up.

    pointwise_weight : float, default 1.0
        Weight for pointwise residuals.

    pair_weight : float, default 1.0
        Weight for pairwise residuals.

    device : torch.device, optional
        Device for computation.

    Returns
    -------
    pointwise_factory : callable
        Factory for pointwise ResidualsModule with learnable H0.

    pair_factory : callable or None
        Factory for pairwise ResidualsModule (None if pair_loader not provided).

    Example
    -------
    >>> from nestynet.adaptors.HJ_adaptors import (
    ...     IsochroneLearnableH0,
    ...     create_learnable_h0_training_factories,
    ... )
    >>>
    >>> # Create learnable H0 module
    >>> h0_module = IsochroneLearnableH0(M_init=1.0, b_init=0.3)
    >>>
    >>> # Create factories
    >>> pointwise_factory, pair_factory = create_learnable_h0_training_factories(
    ...     action_finder,
    ...     h0_module,
    ...     pointwise_loader,
    ...     pair_loader,
    ... )
    >>>
    >>> # Optimize both generating function and H0 parameters
    >>> all_params = list(action_finder.base_model.parameters()) + list(h0_module.parameters())
    >>> opt = Predictive_LM_Optimizer(all_params, [pointwise_factory, pair_factory], cfg=cfg)
    """
    from nestynet.optimizer.gauss_newton_ops import ResidualsModule

    def pointwise_factory(opt):
        """Factory for pointwise (E, Lz) constraints with learnable H0."""
        provider = HJLearnableH0Provider(action_finder, h0_module)
        return ResidualsModule(
            [provider],
            dataloader=pointwise_loader,
            device=device,
            weight=pointwise_weight,
        )

    pair_factory = None
    if pair_loader is not None:
        def pair_factory(opt):
            """Factory for pairwise action constancy constraints."""
            provider = PairActionsImplicitProvider(action_finder)
            return ResidualsModule(
                [provider],
                dataloader=pair_loader,
                device=device,
                weight=pair_weight,
            )

    return pointwise_factory, pair_factory
