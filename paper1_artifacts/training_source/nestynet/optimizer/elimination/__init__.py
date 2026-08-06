# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Schur elimination of *marginalized* variable blocks.

NestyNet eliminates variables in four places, and all four compute the same
algebraic object ``S = H_kk - H_kz H_zz^-1 H_zk``.  They nevertheless fall into
two families that are deliberately **not** merged:

*Solver eliminations* -- ``SchurJTJ`` (linear substructure) and
``predictive_lm.hard_schur`` (hard coordinates).  The eliminated variables are
parameters of interest; ``recover_full_step`` and ``harmonic_lift`` put them
back into the parameter vector and their uncertainty is reported.

*Statistical marginalizations* -- per-datum latent inputs and per-group
nuisance parameters.  The eliminated variables are nuisances that never rejoin
the parameter vector, so the reduced curvature is the curvature to report.

**This package covers the second family only.**  Sharing a contract with the
first would make it natural to hand a solver-reduced operator to
``SisterModel``, which understates every derived uncertainty with no type error
to catch it.  See ``docs/elimination.md`` for the full argument before
attempting to unify them.

Contents: the contract (:mod:`.protocol`), the reduced operator and coordinate
recovery written once (:mod:`.reduced`), and the block-diagonal implementations
that were previously missing (:mod:`.blockdiag`).
"""
from .blockdiag import BlockDiagonalBlock, GroupNuisanceBlock, LatentInputBlock
from .protocol import EliminableBlock, default_reduced_weight, schur_row_correction
from .reduced import ReducedOperator, reduced_rhs_rows

__all__ = [
    "EliminableBlock",
    "schur_row_correction",
    "default_reduced_weight",
    "BlockDiagonalBlock",
    "LatentInputBlock",
    "GroupNuisanceBlock",
    "ReducedOperator",
    "reduced_rhs_rows",
]
