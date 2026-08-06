# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Structural contract for Schur-marginalized variable blocks.

This contract covers blocks whose eliminated variables are *nuisances*: they
couple to the retained parameters through the residual rows, they never rejoin
the parameter vector, and the reduced curvature is the curvature to report.
Per-datum latent inputs and per-group nuisance parameters are the two cases.

It deliberately does **not** cover the solver eliminations in ``SchurJTJ`` and
``predictive_lm.hard_schur``.  Those compute the same algebraic object,

    S = H_kk - H_kz (H_zz)^{-1} H_zk ,

but partition a single parameter vector by index rather than coupling through
rows, and their eliminated coordinates are parameters of interest that get
recovered and reported.  A shared contract would make it natural to hand one of
them to ``SisterModel``, which is statistically wrong and would raise no type
error.  ``docs/elimination.md`` records that decision and the five-primitive
contract that a unification would need.

Within this family the reduced operator, the reduced right-hand side and the
recovery of the eliminated coordinates are written a single time.

A block is expressed through four primitives rather than through explicit
``H_kz`` / ``H_zz`` matrices, because neither case wants to materialise those:

``project_rows``
    Map a row-space vector ``u`` (one entry per residual row) into the
    eliminated block's coordinates, i.e. apply ``H_zk`` composed with the
    residual weighting.
``apply_inverse``
    Apply ``(H_zz + damping)^{-1}``.  This is the only primitive that must be
    cheap, and it is where the four cases differ.
``expand_groups``
    The adjoint of ``project_rows`` up to the row weights, mapping block
    coordinates back to row space.
``block_rhs``
    The eliminated block's own gradient contribution, including any prior or
    penalty term attached to the block variables.

Implementations must satisfy the structural interface *without inheriting from
it*.  ``JTJOperator`` in ``nestynet.optimizer._protocols`` carries the same
warning, and inheriting a ``Protocol`` whose method bodies are ``...`` silently
yields ``None`` from every unoverridden stub.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class EliminableBlock(Protocol):
    """A block of variables that can be profiled out of a Gauss-Newton step.

    Shapes follow the convention ``B`` residual rows, ``G`` groups and ``k``
    eliminated coordinates per group.  For per-datum latent inputs ``G == B``
    and ``k`` is the input dimension; for per-group nuisance parameters ``G``
    is the number of groups and ``k`` the nuisance dimension.
    """

    @property
    def n_rows(self) -> int:
        """Number of residual rows ``B``."""
        ...

    @property
    def n_groups(self) -> int:
        """Number of independent eliminated blocks ``G``."""
        ...

    @property
    def block_size(self) -> int:
        """Eliminated coordinates per group ``k``."""
        ...

    def row_weights(self) -> torch.Tensor:
        """Residual weights ``w`` with shape ``[B]`` (typically ``1/sigma^2``)."""
        ...

    def project_rows(self, u: torch.Tensor) -> torch.Tensor:
        """Map row-space ``u`` ``[B]`` to block coordinates ``[G, k]``."""
        ...

    def expand_groups(self, s: torch.Tensor) -> torch.Tensor:
        """Map block coordinates ``s`` ``[G, k]`` back to row space ``[B]``."""
        ...

    def apply_inverse(self, rhs: torch.Tensor) -> torch.Tensor:
        """Apply ``(H_zz + damping)^{-1}`` to ``rhs`` ``[G, k]``."""
        ...

    def block_rhs(self, r0: torch.Tensor) -> torch.Tensor:
        """Return the eliminated block's gradient ``g_z`` ``[G, k]``.

        ``r0`` is the current unweighted residual ``[B]``.  Implementations
        fold in any prior or penalty attached to the block variables.
        """
        ...

    def apply_reduced_weight(self, u: torch.Tensor) -> torch.Tensor:
        """Apply the Schur-reduced row weighting to ``u`` ``[B]``.

        The generic form is ``w * (u - schur_row_correction(self, u))``; see
        :func:`default_reduced_weight`.  Implementations may override it with
        an algebraically equivalent but numerically stabler expression.
        """
        ...


def schur_row_correction(block: EliminableBlock, u: torch.Tensor) -> torch.Tensor:
    """Return the row-space Schur correction ``expand(inv(project(u)))``.

    This is the single expression that all eliminated blocks share.  Applying
    it to the Gauss-Newton row image ``u = J_k v`` gives the correction that
    turns the unreduced normal operator into the Schur complement; applying it
    to the block right-hand side gives the reduced right-hand side.
    """
    return block.expand_groups(block.apply_inverse(block.project_rows(u)))


def default_reduced_weight(block: EliminableBlock, u: torch.Tensor) -> torch.Tensor:
    """Generic Schur-reduced row weighting ``w * (u - correction)``.

    This is correct for every block but loses precision when the eliminated
    variables absorb nearly all of a row's residual freedom: the correction
    then approaches ``u`` and the subtraction cancels.  Blocks whose groups
    hold a single row should prefer the equivalent Woodbury form

        w_eff = 1 / (1/w + J_z Lambda^{-1} J_z^T) ,

    which is a sum of positive quantities and therefore cannot cancel.
    """
    return block.row_weights() * (u - schur_row_correction(block, u))
