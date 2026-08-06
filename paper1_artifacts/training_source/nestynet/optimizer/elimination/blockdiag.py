# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Block-diagonal eliminable variable blocks.

Two apparently different features share one implementation here:

*Per-datum latent inputs* (errors-in-variables).  Every observation carries its
own latent true input, so ``H_zz`` is block diagonal with one tiny block per
row.  See :class:`LatentInputBlock`.

*Per-group nuisance parameters*.  Zero points, per-night calibration terms and
the per-experiment constants of multi-dataset fitting each attach to a group of
rows, so ``H_zz`` is block diagonal by group.  See
:class:`GroupNuisanceBlock`.

The second is the general case and the first is the special case where every
group holds exactly one row.  Both reduce to the same four primitives of
:class:`~nestynet.optimizer.elimination.protocol.EliminableBlock`, so the
reduced operator, reduced right-hand side and coordinate recovery are written
once in :mod:`nestynet.optimizer.elimination.reduced`.

Cost is ``O(G k^3)`` to factor and ``O(G k^2)`` per application, with ``k`` the
per-group dimension.  For latent inputs ``k`` is the input dimensionality (one
to three in practice), so elimination is linear in the number of observations.
"""
from __future__ import annotations

from typing import Optional

import torch

from .protocol import default_reduced_weight


def _batched_cholesky(matrix: torch.Tensor, *, max_tries: int = 6) -> torch.Tensor:
    """Return a batched Cholesky factor, escalating jitter until it succeeds.

    ``matrix`` is ``[G, k, k]`` and symmetric positive definite up to rounding.
    The jitter is scaled to the median positive diagonal entry so it stays
    meaningful for badly scaled priors, mirroring the strategy already used by
    ``SchurJTJ`` for its dense fast path.
    """
    symmetric = 0.5 * (matrix + matrix.transpose(-2, -1))
    k = symmetric.shape[-1]
    eye = torch.eye(k, device=symmetric.device, dtype=symmetric.dtype)
    diagonal = symmetric.diagonal(dim1=-2, dim2=-1)
    positive = diagonal[diagonal > 0]
    scale = float(positive.median()) if positive.numel() > 0 else 1.0
    base = (torch.finfo(symmetric.dtype).eps ** 0.5) * max(scale, 1.0)

    jitter = 0.0
    for _ in range(max_tries):
        candidate = symmetric if jitter == 0.0 else symmetric + jitter * eye
        try:
            return torch.linalg.cholesky(candidate)
        except Exception:
            jitter = base if jitter == 0.0 else 10.0 * jitter
    raise torch.linalg.LinAlgError(
        "block-diagonal elimination: could not factor H_zz even with jitter "
        f"{jitter:.3e}; check that the block prior precision is positive definite"
    )


class BlockDiagonalBlock:
    """An eliminable block whose ``H_zz`` is block diagonal over groups.

    Parameters
    ----------
    jz : Tensor ``[B, k]``
        Derivative of the model output with respect to that row's group of
        eliminated coordinates.
    weights : Tensor ``[B]``
        Residual weights, normally ``1 / sigma_i^2``.
    prior_precision : Tensor ``[k, k]`` or ``[G, k, k]``
        Precision of the penalty attached to the eliminated coordinates.  For
        latent inputs this is ``Sigma_x^{-1}``.
    group_index : Tensor ``[B]``, optional
        Group of each row.  ``None`` means one group per row, which is the
        latent-input case and enables the stable weight form below.
    n_groups : int, optional
        Number of groups; inferred from ``group_index`` when omitted.
    current_z : Tensor ``[G, k]``, optional
        Current value of the eliminated coordinates, used for the penalty
        gradient.  Defaults to zero.
    prior_covariance : Tensor ``[G, k, k]``, optional
        Inverse of ``prior_precision``, when the caller already has it.  With
        one row per group this activates an exact cancellation-free form of the
        reduced row weight and is strongly preferred.

    Notes
    -----
    ``apply_inverse`` deliberately does not include the outer
    Levenberg-Marquardt damping.  Damping the retained coordinates only is what
    the existing errors-in-variables solver does, and changing it would alter
    converged results rather than merely the path taken to them.
    """

    __slots__ = (
        "_jz", "_w", "_gi", "_G", "_k", "_B", "_lam", "_z",
        "_chol", "_M", "_identity_groups", "_row_per_group",
        "_diag_weight", "_diag_is_stable",
    )

    def __init__(
        self,
        *,
        jz: torch.Tensor,
        weights: torch.Tensor,
        prior_precision: torch.Tensor,
        group_index: Optional[torch.Tensor] = None,
        n_groups: Optional[int] = None,
        current_z: Optional[torch.Tensor] = None,
        prior_covariance: Optional[torch.Tensor] = None,
    ):
        jz = torch.as_tensor(jz)
        if jz.dim() != 2:
            raise ValueError(f"jz must be [B, k]; got shape {tuple(jz.shape)}")
        self._jz = jz.contiguous()
        self._B, self._k = int(jz.shape[0]), int(jz.shape[1])
        device, dtype = jz.device, jz.dtype

        w = torch.as_tensor(weights, device=device, dtype=dtype).reshape(-1)
        if w.numel() == 1:
            w = w.expand(self._B)
        if w.numel() != self._B:
            raise ValueError(f"weights must have {self._B} entries; got {w.numel()}")
        self._w = w.contiguous()

        if group_index is None:
            self._identity_groups = True
            self._row_per_group = True
            self._gi = None
            self._G = self._B
        else:
            self._identity_groups = False
            gi = torch.as_tensor(group_index, device=device).reshape(-1).long()
            if gi.numel() != self._B:
                raise ValueError(
                    f"group_index must have {self._B} entries; got {gi.numel()}"
                )
            if int(gi.min()) < 0:
                raise ValueError("group_index entries must be non-negative")
            self._gi = gi.contiguous()
            inferred = int(gi.max()) + 1
            self._G = int(n_groups) if n_groups is not None else inferred
            if self._G < inferred:
                raise ValueError(
                    f"n_groups={self._G} is smaller than the largest group index {inferred - 1}"
                )
            # A diagonal reduced weight exists exactly when no group owns more
            # than one row, however the groups happen to be numbered.
            counts = torch.bincount(self._gi, minlength=self._G)
            self._row_per_group = bool(int(counts.max()) <= 1)

        self._lam = self._expand_blocks(prior_precision, "prior_precision", device, dtype)
        if current_z is None:
            self._z = torch.zeros(self._G, self._k, device=device, dtype=dtype)
        else:
            z = torch.as_tensor(current_z, device=device, dtype=dtype)
            if z.shape != (self._G, self._k):
                raise ValueError(
                    f"current_z must be [{self._G}, {self._k}]; got {tuple(z.shape)}"
                )
            self._z = z.contiguous()

        self._M = self._build_hessian_blocks()
        self._chol = _batched_cholesky(self._M)

        # With one row per group the reduced row weighting is diagonal, so it
        # can be cached as a vector.  With multi-row groups it genuinely
        # couples the rows of a group and no such vector exists.
        self._diag_weight = None
        self._diag_is_stable = False
        if self._row_per_group:
            if prior_covariance is not None:
                cov = self._expand_blocks(prior_covariance, "prior_covariance", device, dtype)
                cov_rows = cov if self._identity_groups else cov[self._gi]
                quadratic = torch.einsum("bi,bij,bj->b", self._jz, cov_rows, self._jz)
                quadratic = quadratic.clamp_min(0.0)
                self._diag_weight = (self._w / (1.0 + self._w * quadratic)).contiguous()
                self._diag_is_stable = True
            else:
                # Cancelling form, kept only when the caller cannot supply the
                # prior covariance.  Clamped because the reduced weight is a
                # positive quantity that rounding can drive below zero.
                solved = self.apply_inverse(self._rows_to_groups(self._jz))
                solved_rows = solved if self._identity_groups else solved[self._gi]
                leverage = self._w * (self._jz * solved_rows).sum(dim=-1)
                self._diag_weight = (self._w * (1.0 - leverage).clamp_min(0.0)).contiguous()

    # ------------------------------------------------------------------ #
    # construction helpers                                               #
    # ------------------------------------------------------------------ #
    def _expand_blocks(self, value, name: str, device, dtype) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.dim() == 2:
            if tensor.shape != (self._k, self._k):
                raise ValueError(
                    f"{name} must be [{self._k}, {self._k}] or "
                    f"[{self._G}, {self._k}, {self._k}]; got {tuple(tensor.shape)}"
                )
            return tensor.expand(self._G, self._k, self._k).contiguous()
        if tensor.shape != (self._G, self._k, self._k):
            raise ValueError(
                f"{name} must be [{self._k}, {self._k}] or "
                f"[{self._G}, {self._k}, {self._k}]; got {tuple(tensor.shape)}"
            )
        return tensor.contiguous()

    def _rows_to_groups(self, rows: torch.Tensor) -> torch.Tensor:
        """Place per-row vectors ``[B, k]`` into group slots ``[G, k]``.

        Only meaningful when no group owns more than one row; used to evaluate
        the diagonal reduced weight when the groups are a permutation rather
        than the identity.
        """
        if self._identity_groups:
            return rows
        out = torch.zeros(self._G, self._k, device=rows.device, dtype=rows.dtype)
        out[self._gi] = rows
        return out

    def _build_hessian_blocks(self) -> torch.Tensor:
        outer = self._w[:, None, None] * self._jz[:, :, None] * self._jz[:, None, :]
        if self._identity_groups:
            return outer + self._lam
        blocks = torch.zeros_like(self._lam)
        blocks.index_add_(0, self._gi, outer)
        return blocks + self._lam

    # ------------------------------------------------------------------ #
    # EliminableBlock interface                                          #
    # ------------------------------------------------------------------ #
    @property
    def n_rows(self) -> int:
        return self._B

    @property
    def n_groups(self) -> int:
        return self._G

    @property
    def block_size(self) -> int:
        return self._k

    def row_weights(self) -> torch.Tensor:
        return self._w

    def project_rows(self, u: torch.Tensor) -> torch.Tensor:
        """Map row space to block coordinates: ``sum_{i in g} w_i jz_i u_i``."""
        contribution = (self._w * u.reshape(-1))[:, None] * self._jz
        if self._identity_groups:
            return contribution
        out = torch.zeros(self._G, self._k, device=self._jz.device, dtype=self._jz.dtype)
        out.index_add_(0, self._gi, contribution)
        return out

    def expand_groups(self, s: torch.Tensor) -> torch.Tensor:
        """Map block coordinates back to row space: ``jz_i . s_{g(i)}``."""
        per_row = s if self._identity_groups else s[self._gi]
        return (self._jz * per_row).sum(dim=-1)

    def apply_inverse(self, rhs: torch.Tensor) -> torch.Tensor:
        """Apply ``H_zz^{-1}`` to ``rhs`` ``[G, k]`` via the cached factor."""
        return torch.cholesky_solve(rhs.reshape(self._G, self._k, 1), self._chol).reshape(
            self._G, self._k
        )

    def block_rhs(self, r0: torch.Tensor) -> torch.Tensor:
        """Return ``g_z = sum_{i in g} w_i jz_i r0_i - Lambda_g z_g``."""
        penalty = torch.einsum("gij,gj->gi", self._lam, self._z)
        return self.project_rows(r0) - penalty

    def apply_reduced_weight(self, u: torch.Tensor) -> torch.Tensor:
        """Apply the Schur-reduced row weighting to ``u`` ``[B]``.

        With one row per group the generic expression ``w * (u - correction)``
        is algebraically equal to ``w / (1 + w * jz Sigma jz^T) * u`` by a
        rank-one Sherman-Morrison step.  The second form is a ratio of positive
        quantities, so it stays accurate when the latent coordinates absorb
        almost all of the row's freedom.  The generic form loses precision
        there because the correction approaches ``u``.
        """
        if self._diag_weight is not None:
            return self._diag_weight * u.reshape(-1)
        return default_reduced_weight(self, u)

    # ------------------------------------------------------------------ #
    # extras used by diagnostics and by coordinate recovery              #
    # ------------------------------------------------------------------ #
    def hessian_blocks(self) -> torch.Tensor:
        """Return ``H_zz`` as ``[G, k, k]``."""
        return self._M

    def penalty_gradient(self) -> Optional[torch.Tensor]:
        """Return ``Lambda z`` ``[G, k]``, or ``None`` when the block is at zero."""
        if not bool(self._z.any()):
            return None
        return torch.einsum("gij,gj->gi", self._lam, self._z)

    @property
    def has_diagonal_reduced_weight(self) -> bool:
        """Whether the reduced row weighting is diagonal (one row per group)."""
        return self._diag_weight is not None

    @property
    def reduced_weight_is_exact(self) -> bool:
        """Whether the cached diagonal weight uses the cancellation-free form."""
        return bool(self._diag_is_stable)

    def reduced_weight_vector(self) -> Optional[torch.Tensor]:
        """Return the diagonal reduced weights, or ``None`` for multi-row groups."""
        return self._diag_weight

    def effective_row_weights(self) -> Optional[torch.Tensor]:
        """Backward-compatible alias of :meth:`reduced_weight_vector`."""
        return self._diag_weight

    def lift(self, r0: torch.Tensor, u_retained: torch.Tensor) -> torch.Tensor:
        """Recover the eliminated coordinate step.

        ``u_retained`` is the row image ``J_k dtheta`` of the accepted step in
        the retained coordinates, so the returned update is
        ``H_zz^{-1} (g_z - H_zk dtheta)``.
        """
        return self.apply_inverse(self.block_rhs(r0) - self.project_rows(u_retained))


class LatentInputBlock(BlockDiagonalBlock):
    """Per-datum latent inputs for errors-in-variables fitting.

    Each observation gets its own latent true input, penalised by the declared
    input covariance.  The covariance must come from outside the fit: it is the
    only thing preventing the model from driving the residual to zero by
    sliding every observation onto the curve.

    Parameters
    ----------
    grad_x : Tensor ``[B, Nx]``
        Model input gradient at the current corrected inputs.
    weights : Tensor ``[B]``
        ``1 / sigma_y_i^2``.
    x_cov : Tensor ``[B, Nx, Nx]``
        Declared per-observation input covariance.  A zero covariance pins that
        observation, recovering ordinary weighted least squares for it.
    delta_x : Tensor ``[B, Nx]``, optional
        Current input corrections.  Defaults to zero.
    cov_floor_rel : float
        Relative floor added to the covariance diagonal before inversion, so
        that an exactly zero input variance is representable as an effectively
        infinite precision rather than a singular matrix.
    """

    __slots__ = ("_x_cov",)

    def __init__(
        self,
        *,
        grad_x: torch.Tensor,
        weights: torch.Tensor,
        x_cov: torch.Tensor,
        delta_x: Optional[torch.Tensor] = None,
        cov_floor_rel: float = 1.0e-12,
    ):
        grad_x = torch.as_tensor(grad_x)
        cov = torch.as_tensor(x_cov, device=grad_x.device, dtype=grad_x.dtype)
        if cov.dim() == 2:
            cov = cov.expand(grad_x.shape[0], grad_x.shape[1], grad_x.shape[1])
        cov = cov.contiguous()

        nx = int(grad_x.shape[1])
        eye = torch.eye(nx, device=grad_x.device, dtype=grad_x.dtype)
        mean_variance = float(cov.diagonal(dim1=-2, dim2=-1).clamp(min=0).mean())
        floor = max(1.0e-30, float(cov_floor_rel) * mean_variance)
        precision = torch.linalg.inv(cov + floor * eye)

        super().__init__(
            jz=grad_x,
            weights=weights,
            prior_precision=precision,
            group_index=None,
            current_z=delta_x,
            prior_covariance=cov,
        )
        self._x_cov = cov

    @property
    def x_cov(self) -> torch.Tensor:
        """Declared per-observation input covariance."""
        return self._x_cov


class GroupNuisanceBlock(BlockDiagonalBlock):
    """Per-group nuisance parameters eliminated from the retained fit.

    Typical groups are datasets, observing nights, detectors or experiments,
    and typical nuisance coordinates are additive offsets, multiplicative zero
    points or per-experiment constants.  Eliminating them exactly gives the
    retained parameters a covariance that is marginal over the nuisances rather
    than conditional on a particular fitted value for them.

    Parameters
    ----------
    grad_nuisance : Tensor ``[B, k]``
        Derivative of the model output with respect to that row's group
        nuisance coordinates.
    weights : Tensor ``[B]``
        ``1 / sigma_i^2``.
    group_index : Tensor ``[B]``
        Group membership of each row.
    prior_precision : Tensor ``[k, k]`` or ``[G, k, k]``
        Precision of the nuisance prior.  Use a small positive value for a
        weak prior; an exactly zero precision leaves an unconstrained nuisance
        direction whenever a group has fewer rows than nuisance coordinates.
    n_groups : int, optional
        Number of groups, inferred from ``group_index`` when omitted.
    current_values : Tensor ``[G, k]``, optional
        Current nuisance values, used for the prior gradient.
    """

    def __init__(
        self,
        *,
        grad_nuisance: torch.Tensor,
        weights: torch.Tensor,
        group_index: torch.Tensor,
        prior_precision: torch.Tensor,
        n_groups: Optional[int] = None,
        current_values: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            jz=grad_nuisance,
            weights=weights,
            prior_precision=prior_precision,
            group_index=group_index,
            n_groups=n_groups,
            current_z=current_values,
        )
