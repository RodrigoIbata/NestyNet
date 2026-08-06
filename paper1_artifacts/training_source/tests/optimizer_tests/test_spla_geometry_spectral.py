# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
from dataclasses import fields

import pytest
import torch

from nestynet.adaptors._protocols import (
    SPLAAtomicHingeProvider,
    SPLACacheSemanticsProvider,
    SPLADiagJTJProvider,
    SPLADirectPriorCurvatureProvider,
    SPLANormalMatmatProvider,
    SPLAParameterBlockProvider,
    SPLAResidualProductProvider,
    SPLASelectedNormalProvider,
    SPLASolverBlockProvider,
)
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.concatenation_adaptors import CatAdaptor, ConcatAdaptor, IdentityAdaptor
from nestynet.adaptors.loss_adaptors import LossAdaptor
from nestynet.adaptors.masked_adaptor import MaskedProviderAdaptor
from nestynet.adaptors.patch_residuals import PatchResidualProvider
from nestynet.adaptors.PDE_adaptors import PDESegmentedAdaptor
from nestynet.adaptors.prior_adaptors import PriorResidualProvider
from nestynet.adaptors.sequential_adaptors import SequentialAdaptor
from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor
from nestynet.default_setup import initialize_environment
from nestynet.nets import G_Model
from nestynet.optimizer.config import LMConfig
from nestynet.optimizer.gauge import GaugeController
from nestynet.optimizer.gauss_newton_ops import ResidualsModule
from nestynet.optimizer.predictive_lm.constraints import _Constraints
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin
from nestynet.optimizer.predictive_lm.main import Predictive_LM_Optimizer
from nestynet.optimizer.predictive_lm.spla import CoarseSpace, SPLACandidateSpace, SPLAMixin
from nestynet.optimizer.predictive_lm.spla_geometry import (
    AtomicHingeDescriptor,
    CollisionCluster,
    HingeChannelGeometry,
    _budgeted_neighbor_sets,
    _radius_neighbor_sets,
    atomic_hinge_activity_from_geometry,
    build_collision_candidates,
    detect_collision_clusters,
    opposed_softplus_near_bound_diagnostics,
)
from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock
from nestynet.optimizer.predictive_lm.spla_preconditioners import (
    balancing_diagnostics,
    build_fixed_balancing_preconditioner,
)
from nestynet.optimizer.predictive_lm.spla_products import (
    SPLAProductContext,
    SPLAWeightedJacobianBatch,
    SPLAWeightedProductBatch,
)
from nestynet.optimizer.predictive_lm.spla_spectral import (
    block_metric_from_dense,
    block_metric_from_parameter_blocks,
    build_projected_candidate_cache,
    certify_coarse_candidates,
    projected_candidate_screen_from_cache,
    projected_jz0_candidate_screen,
    projected_outlier_rank_from_cache,
    projected_ritz_values_from_cache,
    select_budgeted_modes,
)
from nestynet.optimizer.sparse_row_operator import SparseRowOperator

initialize_environment(123)


def _design(batch: int = 12, nx: int = 2, *, dtype=torch.float64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(batch, nx, dtype=dtype, generator=gen)
    return torch.cat([torch.ones(batch, 1, dtype=dtype), x], dim=1)


def _softplus_jacobian(X_aug: torch.Tensor, amplitude: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
    z = X_aug @ affine
    phi = torch.nn.functional.softplus(z)
    gate = torch.sigmoid(z)
    return torch.cat([phi.reshape(-1, 1), amplitude.reshape(()) * gate.reshape(-1, 1) * X_aug], dim=1)


def _cluster_matrices(X_aug: torch.Tensor, amplitudes: torch.Tensor, affines: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = [_softplus_jacobian(X_aug, amplitudes[i], affines[i]) for i in range(int(amplitudes.numel()))]
    J = torch.cat(blocks, dim=1)
    p = int(blocks[0].shape[1])
    B = torch.zeros(J.shape[1], J.shape[1], dtype=J.dtype)
    for i, Js in enumerate(blocks):
        B[i * p : (i + 1) * p, i * p : (i + 1) * p] = Js.T @ Js
    A = J.T @ J
    return J, A, B


def _generalized_eigvals(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    L = torch.linalg.cholesky(B)
    eye = torch.eye(B.shape[0], dtype=B.dtype)
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)
    T = Linv @ A @ Linv.T
    return torch.linalg.eigvalsh(0.5 * (T + T.T))


def _descriptors(amplitudes: torch.Tensor, affines: torch.Tensor, *, same_block: bool = False) -> list[AtomicHingeDescriptor]:
    p = int(affines.shape[1]) + 1
    out = []
    for s in range(int(amplitudes.numel())):
        block = ("block", 0 if same_block else s)
        out.append(
            AtomicHingeDescriptor(
                key=("h", s),
                channel_key=("channel", 0),
                stage_key=("stage", 0),
                coordinate_key=("out", 0),
                segment_index=s,
                width_index=0,
                parameter_indices=torch.arange(s * p, (s + 1) * p, dtype=torch.long),
                amplitude=amplitudes[s],
                affine=affines[s],
                active=True,
                block_key=block,
                dtype=amplitudes.dtype,
                device=amplitudes.device,
            )
        )
    return out


class _GaugeProvider:
    def __init__(self, descriptors):
        self._descriptors = list(descriptors)

    def num_parameters(self):
        if not self._descriptors:
            return 0
        max_idx = max(int(d.parameter_indices.max().item()) for d in self._descriptors)
        return max_idx + 1

    def spla_atomic_hinges(self, cache, context):
        del cache, context
        return list(self._descriptors), {}


class _GaugeDummy:
    def __init__(self, theta: torch.Tensor, descriptors, *, base_A=None, base_b=None):
        self.theta = theta.detach().clone()
        self.params = [torch.nn.Parameter(self.theta.clone())]
        self.device = theta.device
        self.total_parameters = int(theta.numel())
        self.state = {}
        self.constraints = _Constraints()
        self.constraint_tol = 1e-10
        self.spla_gauge_policy_enable = True
        self.spla_gauge_policy = "fixed_constraints"
        self.spla_gauge_exact_tol = 1e-12
        self.spla_gauge_min_amplitude = 1e-12
        self.spla_gauge_constraint_rank_tol = 1e-12
        self.spla_gauge_refresh_each_accept = True
        self.spla_gauge_refresh_plain_pcg = False
        self._provider = _GaugeProvider(descriptors)
        if base_A is not None and base_b is not None:
            self.set_linear_constraints(base_A, base_b, method="range_space", tol=self.constraint_tol)

    def _flat_params(self):
        return self.params[0].detach().reshape(-1)

    def set_linear_constraints(self, A=None, b=None, *, method=None, tol=None, **_kwargs):
        if A is None or b is None:
            self.constraints.A_eq = None
            self.constraints.b_eq = None
        else:
            self.constraints.A_eq = torch.as_tensor(A, device=self.device, dtype=self.theta.dtype)
            self.constraints.b_eq = torch.as_tensor(b, device=self.device, dtype=self.theta.dtype).reshape(-1)
        if method is not None:
            self.constraints.method = str(method)
        if tol is not None:
            self.constraints.tol = float(tol)

    def _spla_collect_provider_caches(self):
        return [self._provider], [None], [1.0]

    def _spla_provider_offset(self, _provider, _fallback_offsets):
        return 0

    def _spla_clear_projected_candidate_cache(self, reason=None):
        self.state["projected_cache_clear_reason"] = reason

    def _spla_clear_accepted_recycle(self, reason=None):
        self.state["accepted_recycle_clear_reason"] = reason

    def _spla_clear_pending_recycle(self):
        self.state["pending_recycle_cleared"] = True


def test_radius_neighbor_sets_match_bruteforce_for_coincident_and_opposed():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(41)
    Y = torch.randn(24, 3, dtype=dtype, generator=gen)
    radius = 1.35

    for opposed in (False, True):
        neighbors, info = _radius_neighbor_sets(
            Y,
            radius,
            opposed=opposed,
            chunk_size=7,
            max_grid_dim=8,
            max_grid_neighbor_cells=6561,
        )
        D = torch.cdist(Y, -Y if opposed else Y)
        expected = []
        for i in range(int(Y.shape[0])):
            row = {
                int(j)
                for j in range(int(Y.shape[0]))
                if (opposed or i != j) and float(D[i, j].item()) <= radius
            }
            expected.append(row)

        assert info["method"] == "grid_radius"
        assert neighbors == expected


def test_budgeted_neighbor_sets_exact_small_matches_radius_bruteforce():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(42)
    Y = torch.randn(18, 3, dtype=dtype, generator=gen)
    radius = 1.10

    for opposed in (False, True):
        neighbors, info = _budgeted_neighbor_sets(
            Y,
            opposed=opposed,
            topk=32,
            budget=0,
            exact_nmax=64,
            radius_guard=radius,
        )
        D = torch.cdist(Y, -Y if opposed else Y)
        expected = []
        for i in range(int(Y.shape[0])):
            row = {
                int(j)
                for j in range(int(Y.shape[0]))
                if (opposed or i != j) and float(D[i, j].item()) <= radius
            }
            expected.append(row)

        assert info["method"] == "exact_topk"
        assert neighbors == expected


def test_budgeted_neighbor_sets_projection_search_respects_budget_and_subquadratic_checks():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(43)
    n = 420
    Y = torch.randn(n, 4, dtype=dtype, generator=gen)

    neighbors, info = _budgeted_neighbor_sets(
        Y,
        opposed=False,
        topk=4,
        budget=96,
        exact_nmax=16,
        projection_count=3,
        projection_window=5,
    )

    assert info["method"] == "projection_sort"
    assert info["edge_count"] <= 96
    assert info["candidate_checks"] < n * n // 8
    assert sum(len(row) for row in neighbors) <= 2 * 96


def test_budgeted_collision_proposals_apply_full_and_hard_schur_filters():
    dtype = torch.float64
    amplitudes = torch.ones(2, dtype=dtype)
    affines = torch.stack(
        [
            torch.tensor([0.0, 0.2, -0.1], dtype=dtype),
            torch.tensor([1e-8, 0.2, -0.1], dtype=dtype),
        ],
        dim=0,
    )
    same_block = _descriptors(amplitudes, affines, same_block=True)
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype))

    full_diag: dict[str, object] = {}
    clusters, pairs = detect_collision_clusters(
        same_block,
        {("channel", 0): geometry},
        radius=1e-6,
        activity_floor=0.0,
        amplitude_floor=0.0,
        opposed_enable=False,
        proposal_enable=True,
        proposal_topk=2,
        proposal_budget=8,
        proposal_exact_nmax=0,
        proposal_projection_count=2,
        proposal_projection_window=2,
        proposal_pair_policy="cross_block",
        theta_target=1e6,
        diagnostics=full_diag,
    )
    assert clusters == []
    assert pairs == []
    assert full_diag["coincident_proposal_filter_pruned_counts"]["same_block"] > 0

    hard_diag: dict[str, object] = {}
    clusters, pairs = detect_collision_clusters(
        same_block,
        {("channel", 0): geometry},
        radius=1e-6,
        activity_floor=0.0,
        amplitude_floor=0.0,
        opposed_enable=False,
        proposal_enable=True,
        proposal_topk=2,
        proposal_budget=8,
        proposal_exact_nmax=0,
        proposal_projection_count=2,
        proposal_projection_window=2,
        proposal_pair_policy="hard_schur",
        proposal_hard_indices=torch.tensor([], dtype=torch.long),
        theta_target=1e6,
        diagnostics=hard_diag,
    )
    assert len(clusters) == 1
    assert pairs == []
    assert "same_block" not in hard_diag.get("coincident_proposal_filter_pruned_counts", {})

    hard_indices = torch.cat([d.parameter_indices for d in same_block])
    inside_hard_diag: dict[str, object] = {}
    clusters, pairs = detect_collision_clusters(
        same_block,
        {("channel", 0): geometry},
        radius=1e-6,
        activity_floor=0.0,
        amplitude_floor=0.0,
        opposed_enable=False,
        proposal_enable=True,
        proposal_topk=2,
        proposal_budget=8,
        proposal_exact_nmax=0,
        proposal_projection_count=2,
        proposal_projection_window=2,
        proposal_pair_policy="hard_schur",
        proposal_hard_indices=hard_indices,
        theta_target=1e6,
        diagnostics=inside_hard_diag,
    )
    assert clusters == []
    assert pairs == []
    assert inside_hard_diag["coincident_proposal_filter_pruned_counts"]["inside_hard"] > 0


def test_collision_distance_diagnostics_are_bounded_when_requested():
    dtype = torch.float64
    amplitudes = torch.ones(12, dtype=dtype)
    affines = torch.stack(
        [torch.tensor([0.1 * i, 0.2, -0.3], dtype=dtype) for i in range(12)],
        dim=0,
    )
    descriptors = _descriptors(amplitudes, affines)
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype))
    diagnostics: dict[str, object] = {}

    clusters, pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-9,
        amplitude_floor=0.0,
        opposed_enable=False,
        diagnostic_pair_cap=7,
        diagnostics=diagnostics,
    )

    assert clusters == []
    assert pairs == []
    assert diagnostics["coincident_diagnostic_pair_count_total"] == 66
    assert diagnostics["coincident_diagnostic_pairs_sampled"] is True
    assert diagnostics["coincident_diagnostic_pair_count_inspected"] == 7
    assert diagnostics["coincident_pair_count"] == 7


def test_exact_coincident_spectrum_and_candidates():
    dtype = torch.float64
    X = _design(dtype=dtype)
    k = 3
    p = X.shape[1] + 1
    amplitudes = torch.tensor([0.7, -1.3, 1.9], dtype=dtype)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype)
    affines = affine.repeat(k, 1)
    J, A, B = _cluster_matrices(X, amplitudes, affines)

    evals = _generalized_eigvals(A, B)
    torch.testing.assert_close(evals[: (k - 1) * p], torch.zeros((k - 1) * p, dtype=dtype), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(evals[(k - 1) * p :], torch.full((p,), float(k), dtype=dtype), atol=1e-9, rtol=1e-9)

    cluster = CollisionCluster(
        kind="coincident",
        channel_key=("channel", 0),
        members=tuple(("h", s) for s in range(k)),
        member_indices=tuple(range(k)),
        radius=0.0,
        max_pair_distance=0.0,
        activity_floor=0.0,
        amplitude_floor=0.0,
    )
    candidates = build_collision_candidates(
        _descriptors(amplitudes, affines),
        [cluster],
        [],
        n_parameters=k * p,
        lower_enable=True,
        upper_enable=True,
        dtype=dtype,
        amplitude_floor=1e-12,
    )
    lower = torch.stack([c.vector for c in candidates.columns if c.tail == "lower"], dim=1)
    upper = torch.stack([c.vector for c in candidates.columns if c.tail == "upper"], dim=1)
    assert lower.shape[1] == (k - 1) * p
    assert upper.shape[1] == p
    torch.testing.assert_close(J @ lower, torch.zeros(J.shape[0], lower.shape[1], dtype=dtype), atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(A @ upper, float(k) * (B @ upper), atol=1e-9, rtol=1e-9)
    assert all(c.metadata.get("exact_duplicate") is True for c in candidates.columns)
    assert candidates.diagnostics["exact_duplicate_marked"] == 1


def test_collision_candidate_rank_cap_trims_raw_geometry_space_before_screening():
    dtype = torch.float64
    k = 5
    p = 4
    amplitudes = torch.tensor([0.7, -1.3, 1.9, -0.8, 1.1], dtype=dtype)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype)
    affines = affine.repeat(k, 1)
    cluster = CollisionCluster(
        kind="coincident",
        channel_key=("channel", 0),
        members=tuple(("h", s) for s in range(k)),
        member_indices=tuple(range(k)),
        radius=0.0,
        max_pair_distance=0.0,
        activity_floor=0.0,
        amplitude_floor=0.0,
    )

    candidates = build_collision_candidates(
        _descriptors(amplitudes, affines),
        [cluster],
        [],
        n_parameters=k * p,
        lower_enable=True,
        upper_enable=True,
        rank_cap=3,
        dtype=dtype,
        amplitude_floor=1e-12,
    )

    assert candidates.Z.shape == (k * p, 3)
    assert len(candidates.columns) == 3
    assert candidates.diagnostics["candidate_rank_uncapped"] > 3
    assert candidates.diagnostics["candidate_rank_cap"] == 3
    assert candidates.diagnostics["candidate_rank_cap_pruned"] == candidates.diagnostics["candidate_rank_uncapped"] - 3
    assert candidates.diagnostics["candidate_rank_cap_applied_before_stack"] is True
    assert candidates.diagnostics["candidate_rank_raw"] == 3
    assert candidates.diagnostics["lower_candidate_rank"] == 3
    assert candidates.diagnostics["upper_candidate_rank"] == 0
    assert all(col.tail == "lower" for col in candidates.columns)


def test_exact_duplicate_policy_prunes_unstable_exact_collision_proposals():
    dtype = torch.float64
    amplitudes = torch.tensor([0.7, -1.3, 1.9], dtype=dtype)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype)
    affines = affine.repeat(3, 1)
    cluster = CollisionCluster(
        kind="coincident",
        channel_key=("channel", 0),
        members=(("h", 0), ("h", 1), ("h", 2)),
        member_indices=(0, 1, 2),
        radius=0.0,
        max_pair_distance=0.0,
        activity_floor=0.0,
        amplitude_floor=0.0,
    )

    candidates = build_collision_candidates(
        _descriptors(amplitudes, affines),
        [cluster],
        [],
        n_parameters=12,
        lower_enable=True,
        upper_enable=True,
        exact_duplicate_policy="prune",
        dtype=dtype,
    )

    assert candidates.Z.shape == (12, 0)
    assert candidates.diagnostics["exact_duplicate_pruned"] == 1
    assert candidates.diagnostics["exact_gauge_pruned"] == 1
    assert candidates.diagnostics["exact_gauge_pruned_reason"] == "exact_duplicate_gauge_redundant"


def test_certification_rejects_marked_exact_coincident_gauge_modes():
    dtype = torch.float64
    X = _design(batch=18, nx=2, dtype=dtype)
    amplitudes = torch.tensor([0.7, -1.3, 1.9], dtype=dtype)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype)
    affines = affine.repeat(3, 1)
    _J, A, B = _cluster_matrices(X, amplitudes, affines)
    cluster = CollisionCluster(
        kind="coincident",
        channel_key=("channel", 0),
        members=(("h", 0), ("h", 1), ("h", 2)),
        member_indices=(0, 1, 2),
        radius=0.0,
        max_pair_distance=0.0,
        activity_floor=0.0,
        amplitude_floor=0.0,
    )
    candidates = build_collision_candidates(
        _descriptors(amplitudes, affines),
        [cluster],
        [],
        n_parameters=12,
        lower_enable=True,
        upper_enable=False,
        exact_duplicate_policy="mark",
        dtype=dtype,
    )
    lower = torch.stack([c.vector for c in candidates.columns if c.tail == "lower"], dim=1)
    quotient = _generalized_eigvals(lower.T @ A @ lower, lower.T @ B @ lower)
    torch.testing.assert_close(quotient, torch.zeros_like(quotient), atol=1e-9, rtol=1e-9)

    metric = block_metric_from_dense(B, [(0, 4), (4, 8), (8, 12)])
    certified = certify_coarse_candidates(
        A,
        metric,
        lower,
        theta_low=0.5,
        theta_high=2.0,
        residual_tol=1e-10,
        rank_tol=1e-12,
        candidate_metadata=[dict(c.metadata, source_kind=c.source_kind) for c in candidates.columns if c.tail == "lower"],
    )
    assert certified.diagnostics["rank_after_B"] == lower.shape[1]
    assert abs(float(certified.diagnostics["theta_max"])) <= 1e-9
    assert certified.diagnostics["admitted_rank"] == 0
    assert certified.rejection_counts["exact_gauge_redundant"] == lower.shape[1]


def test_near_coincident_rayleigh_scales_quadratically():
    dtype = torch.float64
    X = _design(batch=20, nx=2, dtype=dtype)
    amplitudes = torch.tensor([0.8, -1.1, 1.4], dtype=dtype)
    base_affine = torch.tensor([0.1, 0.3, -0.6], dtype=dtype)
    direction = torch.tensor([[0.0, 0.2, -0.1], [0.1, -0.1, 0.05], [-0.1, -0.1, 0.05]], dtype=dtype)
    quotients = []
    for eps in (1e-2, 5e-3, 2.5e-3):
        affines = base_affine.reshape(1, -1) + eps * direction
        _J, A, B = _cluster_matrices(X, amplitudes, affines)
        cluster = CollisionCluster(
            kind="coincident",
            channel_key=("channel", 0),
            members=tuple(("h", s) for s in range(3)),
            member_indices=(0, 1, 2),
            radius=float(eps),
            max_pair_distance=float(eps),
            activity_floor=0.0,
            amplitude_floor=0.0,
        )
        candidates = build_collision_candidates(_descriptors(amplitudes, affines), [cluster], [], n_parameters=12, dtype=dtype)
        Z = torch.stack([c.vector for c in candidates.columns if c.tail == "lower"], dim=1)
        vals = _generalized_eigvals(Z.T @ A @ Z, Z.T @ B @ Z)
        quotients.append(float(vals.max().item()))
    assert quotients[1] < 0.35 * quotients[0]
    assert quotients[2] < 0.35 * quotients[1]


def test_exact_opposed_softplus_pair_candidate_is_model_null():
    dtype = torch.float64
    X = _design(batch=16, nx=2, dtype=dtype)
    amplitudes = torch.tensor([0.4, -1.7], dtype=dtype)
    affine = torch.tensor([0.3, -0.5, 1.2], dtype=dtype)
    affines = torch.stack([affine, -affine])
    J, _A, _B = _cluster_matrices(X, amplitudes, affines)
    c0 = CollisionCluster("coincident", ("channel", 0), (("h", 0),), (0,), 0.0, 0.0, 0.0, 0.0)
    c1 = CollisionCluster("coincident", ("channel", 0), (("h", 1),), (1,), 0.0, 0.0, 0.0, 0.0)
    candidates = build_collision_candidates(_descriptors(amplitudes, affines), [], [(c0, c1)], n_parameters=8, dtype=dtype)
    assert len(candidates.columns) == 1
    v = candidates.columns[0].vector
    torch.testing.assert_close(J @ v, torch.zeros(J.shape[0], dtype=dtype), atol=1e-10, rtol=1e-10)
    assert torch.linalg.matrix_rank(J, tol=1e-10).item() == 2 * (X.shape[1] + 1) - 1


def test_certification_rejects_marked_exact_opposed_affine_initializer_gauge():
    dtype = torch.float64
    X = _design(batch=18, nx=2, dtype=dtype)
    amplitude = torch.tensor(0.8, dtype=dtype)
    amplitudes = torch.stack([amplitude, -amplitude])
    affine = torch.tensor([0.3, -0.5, 1.2], dtype=dtype)
    affines = torch.stack([affine, -affine])
    J, A, B = _cluster_matrices(X, amplitudes, affines)
    c0 = CollisionCluster("coincident", ("channel", 0), (("h", 0),), (0,), 0.0, 0.0, 0.0, 0.0)
    c1 = CollisionCluster("coincident", ("channel", 0), (("h", 1),), (1,), 0.0, 0.0, 0.0, 0.0)
    candidates = build_collision_candidates(
        _descriptors(amplitudes, affines),
        [],
        [(c0, c1)],
        n_parameters=8,
        exact_duplicate_policy="mark",
        dtype=dtype,
    )
    assert len(candidates.columns) == 1
    assert candidates.columns[0].metadata["exact_mirror"] is True
    v = candidates.columns[0].vector.reshape(-1, 1)
    torch.testing.assert_close(J @ v, torch.zeros(J.shape[0], 1, dtype=dtype), atol=1e-10, rtol=1e-10)

    metric = block_metric_from_dense(B, [(0, 4), (4, 8)])
    certified = certify_coarse_candidates(
        A,
        metric,
        v,
        theta_low=0.5,
        theta_high=2.0,
        residual_tol=1e-10,
        rank_tol=1e-12,
        candidate_metadata=[dict(candidates.columns[0].metadata, source_kind="opposed_softplus")],
    )
    assert certified.diagnostics["rank_after_B"] == 1
    assert abs(float(certified.diagnostics["theta_min"])) <= 1e-10
    assert certified.diagnostics["admitted_rank"] == 0
    assert certified.rejection_counts["exact_gauge_redundant"] == 1


def test_opposed_detection_includes_singleton_mirror_pairs():
    dtype = torch.float64
    amplitudes = torch.tensor([0.5, -0.9], dtype=dtype)
    affine = torch.tensor([0.2, 1.0, -0.4], dtype=dtype)
    affines = torch.stack([affine, -affine])
    descriptors = _descriptors(amplitudes, affines)
    geometry = HingeChannelGeometry(
        channel_key=("channel", 0),
        design_metric=torch.eye(3, dtype=dtype),
    )
    diagnostics: dict[str, object] = {}
    clusters, mirror_pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-12,
        amplitude_floor=0.0,
        opposed_enable=True,
        diagnostics=diagnostics,
    )
    assert clusters == []
    assert len(mirror_pairs) == 1
    assert mirror_pairs[0][0].metadata["signed_augmented"] is True
    assert mirror_pairs[0][0].metadata["direct_mirror_search"] is True
    assert diagnostics["opposed_neighbor_search_method"] in {"grid_radius", "chunked_cdist"}


def test_activity_floor_suppresses_clusters():
    dtype = torch.float64
    amplitudes = torch.tensor([0.5, 0.7], dtype=dtype)
    affine = torch.tensor([0.2, 1.0, -0.4], dtype=dtype)
    descriptors = _descriptors(amplitudes, affine.repeat(2, 1))
    descriptors = [
        AtomicHingeDescriptor(**{**d.__dict__, "metadata": {"block_activity_floor": 1.0}})
        for d in descriptors
    ]
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype))
    clusters, _pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-12,
        activity_floor=2.0,
        amplitude_floor=0.0,
    )
    assert clusters == []


def test_activity_floor_prefers_weighted_atomic_gram_over_metadata():
    dtype = torch.float64
    amplitudes = torch.tensor([1.0, 1.0], dtype=dtype)
    affine = torch.tensor([0.0, 0.0], dtype=dtype)
    descriptors = [
        AtomicHingeDescriptor(**{**d.__dict__, "metadata": {"block_activity_floor": 100.0}})
        for d in _descriptors(amplitudes, affine.repeat(2, 1))
    ]
    X_aug = torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=dtype)
    w_geom = torch.tensor([1.0, 0.0], dtype=dtype)
    geometry = HingeChannelGeometry(
        ("channel", 0),
        X_aug.T @ (w_geom.reshape(-1, 1) * X_aug),
        row_weights=w_geom,
        metadata={
            "design_rows": X_aug,
            "weight_space": "geometry_normalized_atomic_output",
            "geometry_weight_valid": True,
        },
    )
    diagnostics: dict[str, object] = {}

    activity = atomic_hinge_activity_from_geometry(descriptors[0], geometry)
    clusters, pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-12,
        activity_floor=0.1,
        amplitude_floor=0.0,
        opposed_enable=False,
        diagnostics=diagnostics,
    )

    assert activity["source"] == "weighted_atomic_gram"
    assert activity["rank"] < activity["parameter_count"]
    assert activity["beta_h"] == 0.0
    assert clusters == []
    assert pairs == []
    assert diagnostics["activity_source_counts"]["weighted_atomic_gram"] == 2
    assert diagnostics["activity_failure_counts"]["low_activity_floor"] == 2


def test_invalid_geometry_weight_marks_radius_bound_unavailable():
    dtype = torch.float64
    amplitudes = torch.ones(2, dtype=dtype)
    affines = torch.zeros(2, 2, dtype=dtype)
    descriptors = _descriptors(amplitudes, affines)
    X_aug = torch.eye(2, dtype=dtype)
    geometry = HingeChannelGeometry(
        ("channel", 0),
        torch.eye(2, dtype=dtype),
        row_weights=torch.ones(2, dtype=dtype) / 2.0,
        metadata={
            "design_rows": X_aug,
            "geometry_weight_valid": False,
            "geometry_weight_unavailable_reason": "coupled_residual_transform",
        },
    )

    clusters, _pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-12,
        theta_target=0.5,
        amplitude_floor=0.0,
        opposed_enable=False,
    )

    assert len(clusters) == 1
    assert clusters[0].metadata["radius_threshold_pass"] is None
    assert "coupled_residual_transform" in clusters[0].metadata["radius_threshold_unavailable"]


def test_activity_failure_diagnostics_classify_three_within_block_failures():
    dtype = torch.float64
    amplitudes = torch.tensor([1.0, 1.0, 1e-12], dtype=dtype)
    affines = torch.tensor(
        [
            [-80.0, 0.0, 0.0],
            [80.0, 0.0, 0.0],
            [0.0, 1.0, -1.0],
        ],
        dtype=dtype,
    )
    descriptors = [
        AtomicHingeDescriptor(**{**d.__dict__, "metadata": {"block_activity_floor": 0.0}})
        for d in _descriptors(amplitudes, affines)
    ]
    X_aug = torch.tensor([[1.0, -1.0, 0.5], [1.0, 0.25, 2.0]], dtype=dtype)
    geometry = HingeChannelGeometry(
        ("channel", 0),
        X_aug.T @ X_aug,
        row_weights=torch.ones(2, dtype=dtype) / 2.0,
        metadata={"design_rows": X_aug},
    )
    diagnostics: dict[str, object] = {}

    clusters, pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1.0,
        activity_floor=0.1,
        amplitude_floor=1e-6,
        gate_saturation_tol=1e-8,
        diagnostics=diagnostics,
    )

    assert clusters == []
    assert pairs == []
    counts = diagnostics["activity_failure_counts"]
    assert counts["negative_saturation"] == 1
    assert counts["positive_saturation"] == 1
    assert counts["tiny_amplitude"] == 1


def test_complete_linkage_rejects_single_linkage_chain():
    dtype = torch.float64
    amplitudes = torch.ones(3, dtype=dtype)
    affines = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.75, 0.0, 0.0],
            [1.50, 0.0, 0.0],
        ],
        dtype=dtype,
    )
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype))

    clusters, _pairs = detect_collision_clusters(
        _descriptors(amplitudes, affines),
        {("channel", 0): geometry},
        radius=1.0,
        amplitude_floor=0.0,
        opposed_enable=False,
    )

    assert clusters
    assert all(len(c.member_indices) < 3 for c in clusters)
    assert all(c.max_pair_distance <= 1.0 for c in clusters)


def test_design_threshold_rejects_low_beta_large_radius_cluster():
    dtype = torch.float64
    amplitudes = torch.ones(2, dtype=dtype)
    affines = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=dtype)
    descriptors = [
        AtomicHingeDescriptor(**{**d.__dict__, "metadata": {"block_activity_floor": 1e-6}})
        for d in _descriptors(amplitudes, affines)
    ]
    X_aug = torch.eye(3, dtype=dtype)
    geometry = HingeChannelGeometry(
        ("channel", 0),
        X_aug.T @ X_aug,
        row_weights=torch.ones(3, dtype=dtype) / 3.0,
        metadata={"design_rows": X_aug},
    )
    diagnostics: dict[str, object] = {}

    clusters, pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1.0,
        amplitude_floor=0.0,
        theta_target=0.5,
        diagnostics=diagnostics,
        opposed_enable=False,
    )

    assert clusters == []
    assert pairs == []
    assert diagnostics["coincident_threshold_rejected"] == 1

    descriptors_active = [
        AtomicHingeDescriptor(**{**d.__dict__, "metadata": {"block_activity_floor": 100.0}})
        for d in _descriptors(amplitudes, affines)
    ]
    X_aug_active = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=dtype,
    )
    w_active = torch.ones(4, dtype=dtype) / 4.0
    geometry_active = HingeChannelGeometry(
        ("channel", 0),
        X_aug_active.T @ (w_active.reshape(-1, 1) * X_aug_active),
        row_weights=w_active,
        metadata={"design_rows": X_aug_active},
    )
    accepted, _pairs = detect_collision_clusters(
        descriptors_active,
        {("channel", 0): geometry_active},
        radius=1.0,
        amplitude_floor=0.0,
        theta_target=1e6,
        opposed_enable=False,
    )
    assert len(accepted) == 1
    assert accepted[0].metadata["radius_threshold_pass"] is True


def test_mirror_clusters_emit_one_opposed_candidate_for_two_by_two_cluster():
    dtype = torch.float64
    amplitudes = torch.tensor([0.5, 0.7, -0.9, -1.1], dtype=dtype)
    w = torch.tensor([0.2, 1.0, -0.4], dtype=dtype)
    affines = torch.stack([w, w, -w, -w])
    descriptors = _descriptors(amplitudes, affines)
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype))
    clusters, mirror_pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-12,
        activity_floor=0.0,
        amplitude_floor=0.0,
        opposed_enable=True,
    )
    assert len(clusters) == 2
    assert len(mirror_pairs) == 1
    assert mirror_pairs[0][0].metadata["signed_augmented"] is True
    assert mirror_pairs[0][0].metadata["direct_mirror_search"] is True
    candidates = build_collision_candidates(
        descriptors,
        clusters,
        mirror_pairs,
        n_parameters=16,
        lower_enable=True,
        upper_enable=False,
        opposed_enable=True,
        dtype=dtype,
    )
    opposed = [c for c in candidates.columns if c.source_kind == "opposed_softplus"]
    assert len(opposed) == 1


def test_near_mirror_singletons_are_not_marked_exact():
    dtype = torch.float64
    amplitudes = torch.tensor([0.5, -0.9], dtype=dtype)
    w = torch.tensor([0.2, 1.0, -0.4], dtype=dtype)
    affines = torch.stack([w, -w + torch.tensor([1e-4, 0.0, 0.0], dtype=dtype)])
    descriptors = _descriptors(amplitudes, affines)
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype))
    clusters, mirror_pairs = detect_collision_clusters(
        descriptors,
        {("channel", 0): geometry},
        radius=1e-3,
        activity_floor=0.0,
        amplitude_floor=0.0,
        opposed_enable=True,
    )

    candidates = build_collision_candidates(
        descriptors,
        clusters,
        mirror_pairs,
        n_parameters=8,
        lower_enable=False,
        upper_enable=False,
        opposed_enable=True,
        dtype=dtype,
    )

    opposed = [c for c in candidates.columns if c.source_kind == "opposed_softplus"]
    assert len(opposed) == 1
    assert opposed[0].exact is False
    assert opposed[0].metadata["exact_mirror"] is False


def test_opposed_softplus_near_bound_diagnostics_cover_exact_near_and_unavailable_cases():
    dtype = torch.float64
    X_aug = _design(batch=16, nx=2, dtype=dtype)
    weights = torch.ones(int(X_aug.shape[0]), dtype=dtype) / float(X_aug.shape[0])
    geometry = HingeChannelGeometry(
        ("channel", 0),
        X_aug.T @ (weights.reshape(-1, 1) * X_aug),
        row_weights=weights,
        metadata={"design_rows": X_aug},
    )
    w = torch.tensor([0.25, -0.5, 0.8], dtype=dtype)

    exact = _descriptors(torch.tensor([0.7, -1.1], dtype=dtype), torch.stack([w, -w]))
    exact_info = opposed_softplus_near_bound_diagnostics(exact[0], exact[1], geometry, amplitude_floor=0.0)
    assert exact_info["bound_available"] is True
    assert exact_info["bound_pass"] is True
    assert exact_info["delta_opp"] <= 1e-12
    assert exact_info["lhs_ratio"] <= 1e-12

    near = _descriptors(
        torch.tensor([0.7, -1.1], dtype=dtype),
        torch.stack([w, -w + torch.tensor([1e-6, -2e-6, 1e-6], dtype=dtype)]),
    )
    near_info = opposed_softplus_near_bound_diagnostics(near[0], near[1], geometry, amplitude_floor=0.0)
    assert near_info["bound_available"] is True
    assert near_info["bound_pass"] is True
    assert near_info["rhs_bound"] > 0.0

    inactive = _descriptors(torch.tensor([0.7, 0.0], dtype=dtype), torch.stack([w, -w]))
    inactive_info = opposed_softplus_near_bound_diagnostics(inactive[0], inactive[1], geometry, amplitude_floor=1e-12)
    assert inactive_info["bound_available"] is False
    assert inactive_info["reason"] == "inactive_amplitude"

    rank_def_rows = X_aug[:1]
    rank_def_weights = torch.ones(1, dtype=dtype)
    rank_def_geometry = HingeChannelGeometry(
        ("channel", 0),
        rank_def_rows.T @ rank_def_rows,
        row_weights=rank_def_weights,
        metadata={"design_rows": rank_def_rows},
    )
    rank_def_info = opposed_softplus_near_bound_diagnostics(exact[0], exact[1], rank_def_geometry, amplitude_floor=0.0)
    assert rank_def_info["bound_available"] is False
    assert rank_def_info["reason"] == "rank_deficient"


def test_unknown_block_keys_do_not_suppress_collision_candidates():
    dtype = torch.float64
    amplitudes = torch.tensor([0.5, 0.7], dtype=dtype)
    affine = torch.tensor([0.2, 1.0, -0.4], dtype=dtype)
    descriptors = _descriptors(amplitudes, affine.repeat(2, 1))
    descriptors = [
        AtomicHingeDescriptor(**{**d.__dict__, "block_key": None})
        for d in descriptors
    ]
    cluster = CollisionCluster(
        kind="coincident",
        channel_key=("channel", 0),
        members=(("h", 0), ("h", 1)),
        member_indices=(0, 1),
        radius=0.0,
        max_pair_distance=0.0,
        activity_floor=0.0,
        amplitude_floor=0.0,
    )
    candidates = build_collision_candidates(descriptors, [cluster], [], n_parameters=8, dtype=dtype)
    assert candidates.Z.shape[1] > 0
    assert candidates.diagnostics["same_block_suppressed"] == 0


def test_projected_certification_and_rank_cap_prefers_lower_tail():
    dtype = torch.float64
    theta = torch.tensor([0.01, 2.0, 100.0], dtype=dtype)
    A = torch.diag(theta)
    B = torch.eye(3, dtype=dtype)
    metric = block_metric_from_dense(B, [(0, 1), (1, 2), (2, 3)])
    Z0 = torch.eye(3, dtype=dtype)
    certified = certify_coarse_candidates(
        A,
        metric,
        Z0,
        theta_low=0.5,
        theta_high=1.5,
        residual_tol=1e-12,
        rank_tol=1e-12,
    )
    assert certified.diagnostics["rank_after_B"] == 3
    assert certified.diagnostics["admitted_rank"] == 3
    assert certified.diagnostics["B_orthogonality_error"] < 1e-12
    selected = select_budgeted_modes(certified, rank_cap=1)
    assert selected.selected_rank == 1
    assert selected.selected_modes[0].tail == "lower"
    assert abs(selected.selected_modes[0].theta - 0.01) < 1e-12


def test_balancing_preconditioner_identities():
    dtype = torch.float64
    gen = torch.Generator().manual_seed(91)
    n, r = 8, 2
    M = torch.randn(n, n, dtype=dtype, generator=gen)
    A = M.T @ M + 0.5 * torch.eye(n, dtype=dtype)
    Z, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, generator=gen), mode="reduced")
    precond = build_fixed_balancing_preconditioner(None, A, Z)
    diag = balancing_diagnostics(precond, A)
    assert diag.symmetry_relerr < 1e-10
    assert diag.coarse_exactness_relerr < 1e-10
    torch.testing.assert_close(precond.matvec(A @ Z), Z, atol=1e-10, rtol=1e-10)


def test_stabilized_runtime_block_metric_is_self_consistent():
    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-30
    H = torch.zeros(2, 2, dtype=torch.float64)
    stabilized = opt._spla_cholesky_runtime_block(H)
    assert stabilized is not None
    H_reg, L = stabilized
    assert opt.state["spla_runtime_block_stabilization_reason"] in {"jitter", "eigenvalue_floor"}
    block = SPLAParameterBlock(
        indices=torch.arange(2, dtype=torch.long),
        identity=("block", 0),
        normal=H_reg,
        chol=L,
    )
    metric = block_metric_from_parameter_blocks([block], n=2, dtype=torch.float64, device=torch.device("cpu"))
    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    torch.testing.assert_close(metric.matvec(metric.solve(x)), x, rtol=1e-10, atol=1e-10)


def test_high_rho_coarse_space_respects_coarse_rank_cap():
    class _Dummy(SPLAMixin):
        def _spla_is_high_rho(self):
            return True

        def _spla_build_gate_graph_basis(self, *args, **kwargs):
            return None

        def _spla_build_residual_krylov(self, *args, **kwargs):
            return None

        def _linop_matmat(self, A_mv, Z):
            return torch.stack([A_mv(Z[:, j]) for j in range(Z.shape[1])], dim=1)

    dtype = torch.float64
    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_rank = 16
    opt.spla_rmin = 8
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 16
    opt.spla_prune_metric = "Euclid"
    n = 10
    extra = torch.eye(n, 6, dtype=dtype)
    b = torch.ones(n, dtype=dtype)
    coarse = opt._spla_build_high_rho_coarse_space(
        lambda x: x,
        b,
        None,
        force=True,
        extra_cols=extra,
        reason="audit",
    )
    assert coarse is not None
    assert coarse.Z.shape[1] <= 2


def test_certified_controller_uses_collision_balancing_before_legacy_woodbury():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 8
    A = torch.diag(torch.tensor([50.0] + [1.0] * (n - 1), dtype=dtype))
    b = torch.linspace(1.0, 2.0, n, dtype=dtype)
    Z = torch.eye(n, 1, dtype=dtype)
    coarse = CoarseSpace(Z=Z, AZ=A @ Z, theta=torch.tensor([50.0], dtype=dtype), source="collision_balancing")

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=torch.device("cpu"))}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_broad_ritz_proposal_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_coarse_rank_cap = 4
    opt.spla_coarse_rank = 4
    opt.spla_coarse_condition_max = 1e12
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: coarse

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda v: A @ v,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=100,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )
    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_certified_controller_used"] is True
    assert opt.state["spla_balancing_used"] is True
    assert opt.state["spla_branch"].startswith("certified_balancing")
    assert opt.state["spla_route_label"] == "analytic_collision_balancing"
    assert opt.state["spla_route_certified"] is True
    assert opt.state["spla_spectral_status"] == "represented_modes_certified"
    assert opt.state["spla_route_status"] == "optimistic_balancing"
    assert opt.state["spla_solve_status"] == "final_residual_certified"
    assert opt.state["spla_linear_status"] == "residual_certified"
    assert opt.state["spla_controller_decision"] in {"build_spla", "use_optimistic"}
    assert any(d["stage"] == "cost_pre_certification" and d["decision"] == "continue" for d in opt.state["spla_controller_decisions"])


def test_spla_final_residual_tracks_requested_and_internal_tolerances():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "lam": 0.125,
        "spla_requested_rtol": 1.0e-6,
        "spla_internal_rtol_eff": 1.0e-2,
        "spla_operator_prior_status": "fixed_priors_in_A0",
    }
    opt.vtiny = 1.0e-30
    b = torch.tensor([1.0, 0.0], dtype=dtype)
    x = torch.tensor([0.999, 0.0], dtype=dtype)

    relres, ok = opt._spla_record_final_residual(
        lambda v: v,
        b,
        x,
        rtol=1.0e-2,
        atol=0.0,
        route="legacy_optimistic_low_rank_balancing",
    )

    assert abs(relres - 1.0e-3) < 1.0e-12
    assert ok is False
    assert opt.state["spla_final_residual_certified"] is False
    assert opt.state["spla_final_pass_requested_tolerance"] is False
    assert opt.state["spla_final_pass_internal_tolerance"] is True
    assert opt.state["spla_solve_status"] == "final_residual_failed"
    assert opt.state["spla_linear_status"] == "residual_failed"
    assert opt.state["spla_final_requested_rtol"] == 1.0e-6
    assert opt.state["spla_final_internal_rtol_eff"] == 1.0e-2
    assert opt.state["spla_final_operator_lambda"] == 0.125
    assert opt.state["spla_final_operator_prior_status"] == "fixed_priors_in_A0"
    assert "lambda=0.125" in opt.state["spla_final_operator_identity"]
    assert opt.state["spla_residual_debt_requested"] == pytest.approx(3.0)
    assert opt.state["spla_residual_debt_internal"] == pytest.approx(0.0)
    assert opt.state["spla_model_decrease_lambda_hDh"] == pytest.approx(0.125 * 0.999 * 0.999)
    assert opt.state["spla_model_decrease_minus_g_dot_h"] == pytest.approx(0.999)
    assert opt.state["spla_reference_decrease"] == pytest.approx(0.5 * (0.125 * 0.999 * 0.999 + 0.999))
    assert opt.state["spla_model_decrease_residual_correction"] == pytest.approx(0.5 * 0.999 * 0.001)
    assert opt.state["spla_model_decrease_inexact_corrected"] == pytest.approx(
        0.5 * (0.125 * 0.999 * 0.999 + 0.999) + 0.5 * 0.999 * 0.001
    )

    relres2, ok2 = opt._spla_record_final_residual(
        lambda v: v,
        b,
        x,
        rtol=1.0e-2,
        atol=0.0,
        route="legacy_optimistic_low_rank_balancing",
        inexact_lm_forcing=True,
    )

    assert relres2 == relres
    assert ok2 is False
    assert opt.state["spla_solve_status"] == "inexact_lm_forcing_accepted"
    assert opt.state["spla_linear_status"] == "forcing_satisfied"
    assert opt.state["spla_final_residual_certified"] is False


def test_certified_controller_can_build_balancing_on_diagonal_base():
    from nestynet.optimizer.predictive_lm.spla import SPLACandidateSpace

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 8
    A = torch.diag(torch.tensor([50.0] + [1.0] * (n - 1), dtype=dtype))
    b = torch.linspace(1.0, 2.0, n, dtype=dtype)
    candidate = SPLACandidateSpace(
        Z=torch.eye(n, 1, dtype=dtype),
        source="collision_candidate",
        column_metadata=({"source_kind": "collision_candidate"},),
    )

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "spla_base": "jacobi",
        "spla_diag_source": "assembled",
        "_spla_diag_base": torch.ones(n, dtype=dtype),
    }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_broad_ritz_proposal_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_coarse_rank_cap = 4
    opt.spla_coarse_rank = 4
    opt.spla_coarse_condition_max = 1e12
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: candidate

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda v: A @ v,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=100,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_balancing_used"] is True
    assert opt.state["spla_balancing_base_kind"] == "diagonal"
    assert opt.state["spla_joint_projected_metric_source"] == "diagonal_base_metric"
    assert opt.state["spla_controller_base_kind"] == "diagonal"
    assert opt.state["spla_route_label"] == "analytic_collision_balancing"


def test_certified_controller_uses_rho_certificate_for_base_only_branch():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 6
    A = torch.eye(n, dtype=dtype)
    b = torch.linspace(1.0, 2.0, n, dtype=dtype)

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "spla_certificate_available": True,
        "spla_certificate_kind": "damping_only",
        "spla_rho_lev": 0.05,
    }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_certified_base_enable = True
    opt.spla_certified_base_tau = 0.10
    opt.spla_direct_predictor_enable = False
    opt._spla_build_collision_candidate_space = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("collision setup should be skipped by the certificate")
    )

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=20,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    torch.testing.assert_close(x, b, rtol=1e-10, atol=1e-10)
    assert opt.state["spla_route_label"] == "certified_block_base"
    assert opt.state["spla_route_certified"] is True
    assert opt.state["spla_branch"].startswith("certified_base")
    assert opt.state["spla_coarse_rank"] == 0
    first = opt.state["spla_controller_decisions"][0]
    assert first["stage"] == "certified_base"
    assert first["decision"] == "skip_spla"
    assert first["rho_lev"] == 0.05


def test_certified_controller_cost_model_skips_expensive_candidates_before_full_AZ():
    from nestynet.optimizer.predictive_lm.spla import SPLACandidateSpace

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 6
    A = torch.eye(n, dtype=dtype)
    b = torch.linspace(1.0, 2.0, n, dtype=dtype)
    candidate = SPLACandidateSpace(
        Z=torch.eye(n, 2, dtype=dtype),
        source="collision_candidate",
        column_metadata=({"source_kind": "collision_candidate"}, {"source_kind": "collision_candidate"}),
    )

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        **_identity_block_metric_state(n, dtype=dtype, device=torch.device("cpu")),
    }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_certified_base_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_cost_model_enable = True
    opt.spla_cost_base_iters = 1
    opt.spla_cost_spla_iters = 1
    opt.spla_cost_hysteresis = 0.0
    opt.spla_cost_TAZ_ms_per_col = 1e6
    opt.spla_cost_force = False
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: candidate
    opt._spla_joint_certify_coarse_candidates = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("full AZ certification should be skipped by the cost model")
    )

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=20,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    torch.testing.assert_close(x, b, rtol=1e-10, atol=1e-10)
    assert opt.state["spla_route_label"] == "cost_skipped_plain_pcg"
    assert opt.state["spla_cost_model_pre_certification_build"] is False
    assert opt.state["spla_cost_model_stage"] == "pre_certification"
    assert opt.state["spla_cost_model_reason"] == "predicted_setup_too_expensive"
    assert any(
        d["stage"] == "cost_pre_certification" and d["decision"] == "skip_spla"
        for d in opt.state["spla_controller_decisions"]
    )


def test_spla_cost_model_treats_pilot_time_as_sunk_cost():
    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {
        "spla_base": "jacobi",
        "spla_pilot_pcg_ms_last": 1000.0,
        "spla_pcg_ms_last": 7.0,
        "spla_precond_apply_ms_last": 2.0,
    }
    opt.spla_cost_model_enable = True
    opt.spla_cost_force = False
    opt.spla_cost_base_iters = 10
    opt.spla_cost_spla_iters = 1
    opt.spla_cost_CA_ms = 1.0
    opt.spla_cost_CB_ms = 0.0
    opt.spla_cost_CZ_ms_per_rank = 0.0
    opt.spla_cost_Tgeom_ms = 0.0
    opt.spla_cost_TJZ_ms_per_col = 0.0
    opt.spla_cost_TAZ_ms_per_col = 0.0
    opt.spla_cost_Tcoarse_ms_per_rank3 = 0.0
    opt.spla_cost_hysteresis = 0.0
    opt.spla_cost_min_savings_ms = 0.0

    build, details = opt._spla_controller_cost_decision(
        stage="post_certification",
        candidate_rank=1,
        provisional_rank=1,
        admitted_rank=1,
        maxit_eff=20,
        eta_base_score=None,
    )

    assert build is True
    assert details["T_pilot_ms"] == 1000.0
    assert details["T_base_ms"] == 10.0
    assert details["T_spla_ms"] == 1.0
    assert details["T_base_total_ms"] == 1010.0
    assert details["T_spla_total_ms"] == 1001.0
    assert details["base_kind"] == "diagonal"
    assert details["observed_pcg_ms"] == 7.0
    assert details["observed_precond_apply_ms"] == 2.0
    assert opt.state["spla_cost_model_T_spla_ms"] == 1.0
    assert opt.state["spla_cost_model_base_kind"] == "diagonal"


def _identity_block_metric_state(n: int, *, dtype, device):
    I = torch.eye(n, dtype=dtype, device=device)
    return {
        "spla_segment_block_exact": True,
        "_spla_segment_parameter_blocks": [
            SPLAParameterBlock(
                indices=torch.arange(n, dtype=torch.long, device=device),
                identity=("all", 0),
                normal=I,
                chol=torch.linalg.cholesky(I),
            )
        ],
    }


def test_lmconfig_wires_generic_ritz_controls_to_optimizer():
    dtype = torch.float64
    device = torch.device("cpu")
    model = G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1)
    x = torch.zeros(2, 1, dtype=dtype, device=device)
    y = torch.zeros(2, 1, dtype=dtype, device=device)

    def factory(_opt):
        return ResidualsModule(
            [SegmentedAdaptor(model, segments=torch.zeros(2, dtype=torch.long, device=device))],
            [(x, y)],
            device=device,
        )

    cfg = LMConfig(
        spla_generic_ritz_krylov_dim=37,
        spla_generic_ritz_block_cols=5,
        spla_generic_ritz_inverse_probe_cols=6,
        spla_generic_ritz_inverse_sweeps=2,
        spla_generic_ritz_sweeps=3,
        spla_generic_ritz_inverse_cg_maxit=77,
        spla_generic_ritz_inverse_cg_rtol=3e-7,
        spla_generic_ritz_dense_nmax=11,
        spla_generic_ritz_harmonic_enable=False,
        spla_generic_ritz_max_A_apps=123,
        spla_generic_ritz_setup_ms_budget=45.0,
        spla_global_candidate_rank_cap=29,
    )
    opt = Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)

    assert opt.spla_generic_ritz_krylov_dim == 37
    assert opt.spla_generic_ritz_block_cols == 5
    assert opt.spla_generic_ritz_inverse_probe_cols == 6
    assert opt.spla_generic_ritz_inverse_sweeps == 2
    assert opt.spla_generic_ritz_sweeps == 3
    assert opt.spla_generic_ritz_inverse_cg_maxit == 77
    assert opt.spla_generic_ritz_inverse_cg_rtol == 3e-7
    assert opt.spla_generic_ritz_dense_nmax == 11
    assert opt.spla_generic_ritz_harmonic_enable is False
    assert opt.spla_generic_ritz_max_A_apps == 123
    assert opt.spla_generic_ritz_setup_ms_budget == 45.0
    assert opt.spla_global_candidate_rank_cap == 29


def test_lmconfig_wires_all_spla_controls_to_optimizer():
    dtype = torch.float64
    device = torch.device("cpu")
    model = G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1)
    x = torch.zeros(2, 1, dtype=dtype, device=device)
    y = torch.zeros(2, 1, dtype=dtype, device=device)

    def factory(_opt):
        return ResidualsModule(
            [SegmentedAdaptor(model, segments=torch.zeros(2, dtype=torch.long, device=device))],
            [(x, y)],
            device=device,
        )

    def override_value(default):
        if default is None:
            return True
        if isinstance(default, bool):
            return not default
        if isinstance(default, int) and not isinstance(default, bool):
            return int(default) + 7 if int(default) >= 0 else 7
        if isinstance(default, float):
            return float(default) + 0.125 if abs(float(default)) < 1e6 else float(default) * 0.5
        if isinstance(default, str):
            return default + "_cfgtest"
        raise AssertionError(f"Unsupported SPLA config default {default!r}")

    overrides = {
        item.name: override_value(item.default)
        for item in fields(LMConfig)
        if item.name.startswith("spla_")
    }
    assert overrides
    cfg = LMConfig(**overrides)
    opt = Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)

    for name, expected in overrides.items():
        assert hasattr(opt, name), f"optimizer missing {name}"
        assert getattr(opt, name) == expected, f"{name} did not propagate from LMConfig"


def test_timed_preconditioner_does_not_double_count_via_timed_apply():
    class _Dummy(SPLAMixin):
        def _precond_apply(self, M, v):  # pragma: no cover - must not be called here
            raise AssertionError("_spla_timed_precond must use the raw preconditioner apply")

    opt = _Dummy()
    opt.state = {}
    b = torch.ones(4, dtype=torch.float64)
    wrapped = opt._spla_timed_precond(lambda x: 2.0 * x)

    out = wrapped(b)

    assert torch.allclose(out, 2.0 * b)
    assert opt.state["spla_precond_apply_ms_total"] >= 0.0


def test_spla_product_context_dense_oracle_products_match_explicit_algebra():
    dtype = torch.float64
    device = torch.device("cpu")
    J = torch.tensor(
        [
            [1.0, 2.0, 0.0],
            [0.0, -1.0, 3.0],
            [2.0, 0.0, 1.0],
        ],
        dtype=dtype,
        device=device,
    )
    D = torch.tensor([0.5, 2.0, 4.0], dtype=dtype, device=device)
    Z = torch.tensor([[1.0, 0.0], [0.5, -1.0], [2.0, 1.5]], dtype=dtype, device=device)
    lam = 0.25

    ctx = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=lam,
        damping_diag=D,
        dense_rows=J,
    )

    expected_AZ = J.mT @ (J @ Z) + lam * D.reshape(-1, 1) * Z
    assert ctx.row_count == 3
    assert ctx.source == "dense_weighted_residual_rows"
    assert ctx.dense_oracle is True
    assert torch.allclose(ctx.JZ(Z), J @ Z)
    assert torch.allclose(ctx.A_lambda(Z), expected_AZ)
    assert torch.allclose(ctx.projected_jtj(Z), Z.mT @ (J.mT @ (J @ Z)))
    assert torch.allclose(ctx.projected_A_lambda(Z), Z.mT @ expected_AZ)


def test_spla_product_context_full_operator_weights_and_direct_prior_identity():
    dtype = torch.float64
    device = torch.device("cpu")
    J_raw = torch.tensor(
        [
            [1.0, -2.0, 0.5],
            [0.0, 1.5, -1.0],
            [2.0, 0.25, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    row_weight = torch.tensor([0.25, 4.0, 1.0], dtype=dtype, device=device)
    module_scale = 0.3
    J_tilde = (module_scale**0.5) * row_weight.sqrt().reshape(-1, 1) * J_raw
    P = torch.tensor(
        [
            [2.0, 0.2, 0.0],
            [0.2, 1.5, -0.1],
            [0.0, -0.1, 0.7],
        ],
        dtype=dtype,
        device=device,
    )
    D = torch.tensor([0.5, 1.0, 3.0], dtype=dtype, device=device)
    v = torch.tensor([0.4, -1.2, 0.7], dtype=dtype, device=device)
    z = torch.tensor([-0.3, 0.8, 1.1], dtype=dtype, device=device)
    y = torch.tensor([1.5, -0.5, 0.25], dtype=dtype, device=device)

    ctx1 = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=0.1,
        damping_diag=D,
        dense_rows=J_tilde,
        prior_matrix=P,
    )
    ctx2 = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=0.7,
        damping_diag=D,
        dense_rows=J_tilde,
        prior_matrix=P,
    )

    assert ctx1.weight_space == "full_lm_operator"
    assert ctx1.rows_are_sqrt_weighted is True
    torch.testing.assert_close(torch.dot(ctx1.JZ(v), y), torch.dot(v, ctx1.JT(y)))
    expected_a0_z = J_tilde.mT @ (J_tilde @ z) + P @ z
    torch.testing.assert_close(ctx1.A0(z), expected_a0_z)
    torch.testing.assert_close(torch.dot(v, ctx1.A0(z)), torch.dot(ctx1.JZ(v), ctx1.JZ(z)) + torch.dot(v, P @ z))
    torch.testing.assert_close(ctx2.A_lambda(z) - ctx1.A_lambda(z), 0.6 * D * z)
    blocks = [
        SPLAParameterBlock(indices=torch.tensor([0, 1], dtype=torch.long, device=device), identity=("b", 0)),
        SPLAParameterBlock(indices=torch.tensor([2], dtype=torch.long, device=device), identity=("b", 1)),
    ]
    _diag, normals = ctx1.accumulate_block_normals(blocks, include_damping=False)
    for block, normal in zip(blocks, normals):
        idx = block.indices
        expected = J_tilde.index_select(1, idx).mT @ J_tilde.index_select(1, idx)
        expected = expected + P.index_select(0, idx).index_select(1, idx)
        torch.testing.assert_close(normal, expected)


def test_spla_product_context_streaming_batches_match_dense_oracle():
    dtype = torch.float64
    device = torch.device("cpu")
    J0 = torch.tensor([[1.0, 2.0], [0.0, -1.0]], dtype=dtype, device=device)
    J1 = torch.tensor([[3.0, 0.5]], dtype=dtype, device=device)
    scale0 = torch.tensor([2.0, 0.5], dtype=dtype, device=device)
    scale1 = torch.tensor([1.5], dtype=dtype, device=device)
    dense = torch.tensor(
        [
            [2.0, 1.0, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 4.5],
        ],
        dtype=dtype,
        device=device,
    )
    D = torch.tensor([0.25, 2.0, 3.0], dtype=dtype, device=device)
    Z = torch.tensor([[1.0, -2.0], [0.5, 1.0], [2.0, 0.25]], dtype=dtype, device=device)
    lam = 0.4
    batches = (
        SPLAWeightedJacobianBatch(
            local_jacobian=J0,
            local_cols=torch.tensor([0, 1], dtype=torch.long, device=device),
            solve_cols=torch.tensor([0, 1], dtype=torch.long, device=device),
            col_scale=scale0,
        ),
        SPLAWeightedJacobianBatch(
            local_jacobian=J1,
            local_cols=torch.tensor([0], dtype=torch.long, device=device),
            solve_cols=torch.tensor([2], dtype=torch.long, device=device),
            col_scale=scale1,
        ),
    )
    ctx = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=lam,
        damping_diag=D,
        batches=batches,
        source="streamed_weighted_residual_products",
        dense_oracle=False,
    )

    assert ctx.row_count == 3
    assert ctx.dense_oracle is False
    torch.testing.assert_close(ctx.dense_oracle_rows(), dense)
    torch.testing.assert_close(ctx.JZ(Z), dense @ Z)
    Y = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.25, -0.75]], dtype=dtype, device=device)
    torch.testing.assert_close(ctx.JT(Y), dense.mT @ Y)
    expected_AZ = dense.mT @ (dense @ Z) + lam * D.reshape(-1, 1) * Z
    torch.testing.assert_close(ctx.A_lambda(Z), expected_AZ)

    blocks = [
        SPLAParameterBlock(indices=torch.tensor([0, 1], dtype=torch.long, device=device), identity=("b", 0)),
        SPLAParameterBlock(indices=torch.tensor([2], dtype=torch.long, device=device), identity=("b", 1)),
    ]
    diag, normals = ctx.accumulate_block_normals(blocks, include_damping=True)
    expected_diag = (dense.abs() * dense.abs()).sum(dim=0).real + lam * D
    torch.testing.assert_close(diag, expected_diag)
    for block, normal in zip(blocks, normals):
        idx = block.indices
        expected = dense.index_select(1, idx).mT @ dense.index_select(1, idx)
        expected = expected + torch.diag((lam * D.index_select(0, idx)).to(dtype=dtype))
        torch.testing.assert_close(normal, expected)

    rhs = torch.tensor([[1.0, -2.0], [0.5, 1.0], [2.0, -0.25]], dtype=dtype, device=device)
    expected_B_rhs = torch.empty_like(rhs)
    expected_B_solve = torch.empty_like(rhs)
    for block in blocks:
        idx = block.indices
        H = dense.index_select(1, idx).mT @ dense.index_select(1, idx)
        H = H + torch.diag((lam * D.index_select(0, idx)).to(dtype=dtype))
        expected_B_rhs.index_copy_(0, idx, H @ rhs.index_select(0, idx))
        expected_B_solve.index_copy_(0, idx, torch.linalg.solve(H, rhs.index_select(0, idx)))
    torch.testing.assert_close(ctx.B_lambda_matvec(rhs, blocks), expected_B_rhs)
    torch.testing.assert_close(ctx.B_lambda_solve(rhs, blocks), expected_B_solve)


def test_spla_product_context_product_batches_match_dense_oracle():
    dtype = torch.float64
    device = torch.device("cpu")
    dense0 = torch.tensor([[1.0, 2.0, 0.0], [0.0, -1.0, 0.0]], dtype=dtype, device=device)
    dense1 = torch.tensor([[0.0, 0.0, 3.0]], dtype=dtype, device=device)
    dense = torch.cat([dense0, dense1], dim=0)
    D = torch.tensor([0.25, 2.0, 3.0], dtype=dtype, device=device)
    lam = 0.4
    Z = torch.tensor([[1.0, -2.0], [0.5, 1.0], [2.0, 0.25]], dtype=dtype, device=device)

    def batch0_jz(Zm):
        return dense0 @ Zm

    def batch0_jt(Ym):
        return dense0.mT @ Ym

    def batch1_jz(Zm):
        return dense1 @ Zm

    def batch1_jt(Ym):
        return dense1.mT @ Ym

    ctx = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=lam,
        damping_diag=D,
        product_batches=(
            SPLAWeightedProductBatch(
                n=3,
                row_count=2,
                solve_cols=torch.tensor([0, 1], dtype=torch.long, device=device),
                col_scale=torch.ones(2, dtype=dtype, device=device),
                apply_jz=batch0_jz,
                apply_jt=batch0_jt,
            ),
            SPLAWeightedProductBatch(
                n=3,
                row_count=1,
                solve_cols=torch.tensor([2], dtype=torch.long, device=device),
                col_scale=torch.ones(1, dtype=dtype, device=device),
                apply_jz=batch1_jz,
                apply_jt=batch1_jt,
            ),
        ),
        source="streamed_weighted_residual_products",
        dense_oracle=False,
    )

    torch.testing.assert_close(ctx.dense_oracle_rows(), dense)
    torch.testing.assert_close(ctx.JZ(Z), dense @ Z)
    Y = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.25, -0.75]], dtype=dtype, device=device)
    torch.testing.assert_close(ctx.JT(Y), dense.mT @ Y)
    expected_AZ = dense.mT @ (dense @ Z) + lam * D.reshape(-1, 1) * Z
    torch.testing.assert_close(ctx.A_lambda(Z), expected_AZ)

    blocks = [
        SPLAParameterBlock(indices=torch.tensor([0, 1], dtype=torch.long, device=device), identity=("b", 0)),
        SPLAParameterBlock(indices=torch.tensor([2], dtype=torch.long, device=device), identity=("b", 1)),
    ]
    diag, normals = ctx.accumulate_block_normals(blocks, include_damping=True)
    torch.testing.assert_close(diag, (dense.abs() * dense.abs()).sum(dim=0).real + lam * D)
    for block, normal in zip(blocks, normals):
        idx = block.indices
        expected = dense.index_select(1, idx).mT @ dense.index_select(1, idx)
        expected = expected + torch.diag((lam * D.index_select(0, idx)).to(dtype=dtype))
        torch.testing.assert_close(normal, expected)


def test_spla_product_context_keeps_fixed_prior_out_of_damping_split():
    dtype = torch.float64
    device = torch.device("cpu")
    J = torch.tensor(
        [
            [1.0, -0.5, 0.0],
            [0.25, 0.0, 2.0],
            [0.0, 1.5, -1.0],
        ],
        dtype=dtype,
        device=device,
    )
    P = torch.tensor(
        [
            [2.0, 0.1, 0.0],
            [0.1, 3.0, -0.2],
            [0.0, -0.2, 1.5],
        ],
        dtype=dtype,
        device=device,
    )
    D = torch.tensor([0.5, 1.25, 2.0], dtype=dtype, device=device)
    Z = torch.tensor(
        [
            [1.0, -0.5],
            [0.25, 2.0],
            [-1.0, 0.75],
        ],
        dtype=dtype,
        device=device,
    )
    lam1 = 0.2
    lam2 = 1.7
    ctx1 = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=lam1,
        damping_diag=D,
        dense_rows=J,
        prior_matrix=P,
    )
    ctx2 = SPLAProductContext(
        n=3,
        dtype=dtype,
        device=device,
        lam=lam2,
        damping_diag=D,
        dense_rows=J,
        prior_matrix=P,
    )

    expected_delta = (lam2 - lam1) * D.reshape(-1, 1) * Z
    torch.testing.assert_close(ctx2.A_lambda(Z) - ctx1.A_lambda(Z), expected_delta, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        ctx2.projected_A_lambda(Z) - ctx1.projected_A_lambda(Z),
        Z.mT @ expected_delta,
        atol=1e-12,
        rtol=1e-12,
    )


def test_jz0_projected_screen_matches_dense_projected_generalized_eigensolve():
    dtype = torch.float64
    device = torch.device("cpu")
    J = torch.tensor(
        [
            [1.0, 0.2, 0.0, -0.3],
            [0.0, 1.5, 0.4, 0.0],
            [0.3, 0.0, 1.2, 0.5],
            [-0.2, 0.1, 0.0, 0.8],
            [0.0, 0.4, -0.7, 0.2],
        ],
        dtype=dtype,
        device=device,
    )
    D = torch.tensor([0.2, 1.0, 0.7, 1.4], dtype=dtype, device=device)
    lam = 0.35
    B0 = torch.diag(torch.tensor([1.7, 2.5, 1.3, 2.1], dtype=dtype, device=device))
    B_lam = B0 + lam * torch.diag(D)
    Z = torch.tensor(
        [
            [1.0, 0.0, 0.5],
            [0.2, 1.0, -0.3],
            [-0.4, 0.7, 1.0],
            [0.8, -0.2, 0.1],
        ],
        dtype=dtype,
        device=device,
    )
    ctx = SPLAProductContext(
        n=4,
        dtype=dtype,
        device=device,
        lam=lam,
        damping_diag=D,
        dense_rows=J,
    )
    metric = block_metric_from_dense(B_lam, [(0, 4)])

    screen = projected_jz0_candidate_screen(
        ctx,
        metric,
        Z,
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
    )

    expected_A = Z.mT @ (J.mT @ (J @ Z) + lam * D.reshape(-1, 1) * Z)
    expected_B = Z.mT @ (B_lam @ Z)
    expected = _generalized_eigvals(expected_A, expected_B)
    torch.testing.assert_close(screen.theta, expected, atol=1e-10, rtol=1e-10)
    cached = projected_ritz_values_from_cache(
        screen.A0_projected,
        screen.B0_projected,
        screen.D_projected,
        lam=lam,
        rank_tol=1e-12,
    )
    torch.testing.assert_close(cached, expected, atol=1e-10, rtol=1e-10)


def test_projected_release_rank_is_nonincreasing_for_fixed_linearization():
    dtype = torch.float64
    device = torch.device("cpu")
    a0_diag = torch.tensor([0.01, 0.25, 1.0, 4.0], dtype=dtype, device=device)
    J = torch.diag(a0_diag.sqrt())
    D = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=dtype, device=device)
    B0 = torch.eye(4, dtype=dtype, device=device)
    Z = torch.eye(4, dtype=dtype, device=device)
    ctx = SPLAProductContext(
        n=4,
        dtype=dtype,
        device=device,
        lam=0.0,
        damping_diag=D,
        dense_rows=J,
    )
    metric = block_metric_from_dense(B0, [(0, 4)])
    screen = projected_jz0_candidate_screen(
        ctx,
        metric,
        Z,
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
    )

    ranks = [
        projected_outlier_rank_from_cache(
            screen.A0_projected,
            screen.B0_projected,
            screen.D_projected,
            lam=lam,
            theta_low=0.5,
            theta_high=2.0,
            rank_tol=1e-12,
        )
        for lam in (0.0, 0.1, 1.0, 10.0, 100.0)
    ]

    assert ranks == sorted(ranks, reverse=True)
    assert ranks[0] > ranks[-1]
    assert screen.diagnostics["release_lower_crossings"]
    assert screen.diagnostics["release_upper_crossings"]


def test_projected_candidate_cache_reuses_products_across_lambda_evaluations():
    class _CountingContext:
        def __init__(self, J, D, lam):
            self.J = J
            self.damping_diag = D
            self.lam = float(lam)
            self.n = int(J.shape[1])
            self.dtype = J.dtype
            self.device = J.device
            self.row_count = int(J.shape[0])
            self.source = "counting_context"
            self.weight_space = "full_lm_operator"
            self.rows_are_sqrt_weighted = True
            self.dense_oracle = False
            self.calls = 0

        def JZ(self, Z):
            self.calls += 1
            return self.J @ Z

        def projected_jtj(self, Z):
            return Z.mT @ (self.J.mT @ (self.J @ Z))

        def projected_damping(self, Z):
            return Z.mT @ (self.damping_diag.reshape(-1, 1) * Z)

    dtype = torch.float64
    device = torch.device("cpu")
    J = torch.diag(torch.tensor([0.1, 0.8, 2.5], dtype=dtype, device=device).sqrt())
    D = torch.tensor([0.5, 1.0, 2.0], dtype=dtype, device=device)
    Z = torch.eye(3, dtype=dtype, device=device)
    metric = block_metric_from_dense(torch.eye(3, dtype=dtype, device=device), [(0, 3)])
    ctx = _CountingContext(J, D, lam=0.0)

    cache = build_projected_candidate_cache(ctx, metric, Z, candidate_metadata=[{"col": i} for i in range(3)])
    screen0 = projected_candidate_screen_from_cache(
        cache,
        lam=0.0,
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
        B_metric=metric,
    )
    screen1 = projected_candidate_screen_from_cache(
        cache,
        lam=10.0,
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
        B_metric=block_metric_from_dense(torch.eye(3, dtype=dtype, device=device) + 10.0 * torch.diag(D), [(0, 3)]),
        cache_hit=True,
    )

    expected0 = projected_ritz_values_from_cache(cache.A0_projected, cache.B0_projected, cache.D_projected, lam=0.0, rank_tol=1e-12)
    expected1 = projected_ritz_values_from_cache(cache.A0_projected, cache.B0_projected, cache.D_projected, lam=10.0, rank_tol=1e-12)
    assert ctx.calls == 1
    torch.testing.assert_close(screen0.theta, expected0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(screen1.theta, expected1, atol=1e-12, rtol=1e-12)
    assert screen1.diagnostics["cache_hit"] is True


def test_optimizer_projected_cache_key_excludes_lambda_but_tracks_damping_metric():
    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 3
    J = torch.diag(torch.tensor([0.1, 0.8, 2.5], dtype=dtype, device=device).sqrt())
    D = torch.tensor([0.5, 1.0, 2.0], dtype=dtype, device=device)
    Z = torch.eye(n, dtype=dtype, device=device)
    opt = _Dummy()
    opt.state = {"naccept": 0}
    opt.total_parameters = n
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt._last_S_diag = torch.ones(n, dtype=dtype, device=device)

    ctx0 = SPLAProductContext(n=n, dtype=dtype, device=device, lam=0.0, damping_diag=D, dense_rows=J)
    metric0 = block_metric_from_dense(torch.eye(n, dtype=dtype, device=device), [(0, n)])
    screen0 = opt._spla_projected_screen_with_cache(
        source="unit",
        state_prefix="spla_unit_projected",
        product_ctx=ctx0,
        B_metric=metric0,
        Z0=Z,
        candidate_metadata=[{"col": i} for i in range(n)],
        rhs=torch.ones(n, dtype=dtype, device=device),
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
    )

    ctx1 = SPLAProductContext(n=n, dtype=dtype, device=device, lam=10.0, damping_diag=D, dense_rows=J)
    metric1 = block_metric_from_dense(torch.eye(n, dtype=dtype, device=device) + 10.0 * torch.diag(D), [(0, n)])
    screen1 = opt._spla_projected_screen_with_cache(
        source="unit",
        state_prefix="spla_unit_projected",
        product_ctx=ctx1,
        B_metric=metric1,
        Z0=Z,
        candidate_metadata=[{"col": i} for i in range(n)],
        rhs=torch.ones(n, dtype=dtype, device=device),
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
    )
    D2 = D + 0.25
    ctx2 = SPLAProductContext(n=n, dtype=dtype, device=device, lam=10.0, damping_diag=D2, dense_rows=J)
    metric2 = block_metric_from_dense(torch.eye(n, dtype=dtype, device=device) + 10.0 * torch.diag(D2), [(0, n)])
    _screen2 = opt._spla_projected_screen_with_cache(
        source="unit",
        state_prefix="spla_unit_projected",
        product_ctx=ctx2,
        B_metric=metric2,
        Z0=Z,
        candidate_metadata=[{"col": i} for i in range(n)],
        rhs=torch.ones(n, dtype=dtype, device=device),
        theta_low=0.5,
        theta_high=2.0,
        rank_tol=1e-12,
    )

    assert opt.state["spla_projected_cache_misses_total"] == 2
    assert opt.state["spla_projected_cache_hits_total"] == 1
    assert screen0.diagnostics["cache_hit"] is False
    assert screen1.diagnostics["cache_hit"] is True
    assert opt.state["spla_unit_projected_cache_hit"] is False
    expected = projected_ritz_values_from_cache(
        screen0.A0_projected,
        screen0.B0_projected,
        screen0.D_projected,
        lam=10.0,
        rank_tol=1e-12,
    )
    torch.testing.assert_close(screen1.theta, expected, atol=1e-12, rtol=1e-12)


def test_full_certification_rejects_outlier_interval_overlapping_target_band():
    dtype = torch.float64
    device = torch.device("cpu")
    A = torch.diag(torch.tensor([0.49, 0.90], dtype=dtype, device=device))
    B_metric = block_metric_from_dense(torch.eye(2, dtype=dtype, device=device), [(0, 2)])
    z = torch.tensor([[1.0], [0.03]], dtype=dtype, device=device)
    z = z / torch.linalg.vector_norm(z)

    result = certify_coarse_candidates(
        lambda V: A @ V,
        B_metric,
        z,
        theta_low=0.5,
        theta_high=2.0,
        residual_tol=0.05,
        rank_tol=1e-12,
    )

    assert result.diagnostics["candidate_rank"] == 1
    assert result.diagnostics["admitted_rank"] == 0
    assert result.rejection_counts["outlier_interval_overlaps_band"] == 1
    assert result.modes[0].theta < 0.5
    assert result.modes[0].theta + result.modes[0].residual > 0.5


def test_full_certification_admits_interval_outlier_with_large_residual_hygiene():
    dtype = torch.float64
    device = torch.device("cpu")
    A = torch.diag(torch.tensor([0.10, 0.20], dtype=dtype, device=device))
    B_metric = block_metric_from_dense(torch.eye(2, dtype=dtype, device=device), [(0, 2)])
    z = torch.tensor([[math.sqrt(0.9)], [math.sqrt(0.1)]], dtype=dtype, device=device)

    result = certify_coarse_candidates(
        lambda V: A @ V,
        B_metric,
        z,
        theta_low=0.5,
        theta_high=2.0,
        residual_tol=1e-6,
        rank_tol=1e-12,
    )

    assert result.diagnostics["candidate_rank"] == 1
    assert result.diagnostics["admitted_rank"] == 1
    assert result.diagnostics["interval_certified_rank"] == 1
    assert result.diagnostics["admitted_residual_hygiene_large_count"] == 1
    assert result.rejection_counts["interval_certified_residual_hygiene_large"] == 1
    assert result.selected_modes[0].theta + result.selected_modes[0].residual < 0.5
    assert result.selected_modes[0].residual > 1e-6


def test_active_certification_metric_uses_sampled_block_with_diagonal_fallback():
    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    opt = _Dummy()
    opt.state = {
        "spla_base": "segment_block",
        "spla_segment_block_exact": False,
        "_spla_diag_base": torch.tensor([2.0, 3.0, 7.0], dtype=dtype, device=device),
        "_spla_segment_parameter_blocks": (
            SPLAParameterBlock(
                indices=torch.tensor([0, 1], dtype=torch.long, device=device),
                identity=("segment", 0, 2),
                normal=torch.tensor([[4.0, 1.0], [1.0, 5.0]], dtype=dtype, device=device),
                chol=torch.linalg.cholesky(torch.tensor([[4.0, 1.0], [1.0, 5.0]], dtype=dtype, device=device)),
            ),
        ),
    }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    b = torch.ones(3, dtype=dtype, device=device)

    metric, metric_source, base_kind = opt._spla_active_certification_metric(
        b,
        reason_key="metric_reason",
        allow_diagonal=True,
    )

    assert metric is not None
    assert metric_source == "sampled_segment_block_metric"
    assert base_kind == "sampled_segment_block"
    assert metric.B_source == "sampled_segment_block_metric"
    assert metric.B_is_exact_for_active_preconditioner is True
    E = torch.eye(3, dtype=dtype, device=device)
    BE = metric.B_apply(E)
    expected = torch.tensor([[4.0, 1.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 7.0]], dtype=dtype)
    torch.testing.assert_close(BE, expected)
    inner = metric.B_inner(E[:, 0], E[:, 1])
    torch.testing.assert_close(inner, torch.tensor(1.0, dtype=dtype))
    norms = metric.B_norm(E)
    torch.testing.assert_close(norms, torch.sqrt(torch.diag(expected)))


def test_joint_certification_records_sampled_block_metric_source():
    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    B = torch.tensor([[4.0, 1.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 7.0]], dtype=dtype, device=device)
    opt = _Dummy()
    opt.state = {
        "spla_base": "segment_block",
        "spla_segment_block_exact": False,
        "_spla_diag_base": torch.diag(B).clone(),
        "_spla_segment_parameter_blocks": (
            SPLAParameterBlock(
                indices=torch.tensor([0, 1], dtype=torch.long, device=device),
                identity=("segment", 0, 2),
                normal=B[:2, :2],
                chol=torch.linalg.cholesky(B[:2, :2]),
            ),
        ),
    }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_coarse_selection = "predicted_time"
    candidate = SPLACandidateSpace(
        Z=torch.eye(3, 1, dtype=dtype, device=device),
        source="sampled_metric_test",
        column_metadata=({"source_kind": "sampled_metric_test"},),
    )

    coarse = opt._spla_joint_certify_coarse_candidates(
        0.1 * B,
        torch.ones(3, dtype=dtype, device=device),
        [candidate],
        rank_cap=1,
        source="sampled_metric_certification",
    )

    assert coarse is not None
    assert opt.state["spla_joint_projected_metric_source"] == "sampled_segment_block_metric"
    assert opt.state["spla_joint_projected_metric_B_source"] == "sampled_segment_block_metric"
    assert opt.state["spla_joint_projected_metric_exact_for_active_preconditioner"] is True
    assert opt.state["spla_joint_projected_admitted_rank"] == 1


def test_collision_projected_screen_skips_full_A_for_released_candidates():
    class _Provider:
        def __init__(self, descriptors, geometries):
            self._descriptors = descriptors
            self._geometries = geometries

        def num_parameters(self):
            return 8

        def spla_atomic_hinges(self, cache, context):
            return self._descriptors, self._geometries

    class _Dummy(SPLAMixin):
        def __init__(self, ctx):
            self._ctx = ctx
            self.A_calls = 0

        def _spla_streaming_product_context(self, *, n, dtype, device, enforce_row_cap=True):
            return self._ctx

        def _spla_provider_offset(self, pr, fallback_offsets):
            return 0

        def _spla_localize_and_scale_Z(self, Z, n, *, Z_in_solve_space=False):
            return Z[:n].contiguous()

        def _linop_matmat(self, Aop, V):
            self.A_calls += 1
            raise AssertionError("full A must not be called for released projected candidates")

    dtype = torch.float64
    device = torch.device("cpu")
    amplitudes = torch.tensor([1.0, -1.0], dtype=dtype, device=device)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype, device=device)
    descriptors = _descriptors(amplitudes, affine.repeat(2, 1))
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype, device=device))
    provider = _Provider(descriptors, {("channel", 0): geometry})
    ctx = SPLAProductContext(
        n=8,
        dtype=dtype,
        device=device,
        lam=0.0,
        damping_diag=torch.zeros(8, dtype=dtype, device=device),
        dense_rows=torch.eye(8, dtype=dtype, device=device),
    )
    blocks = (
        SPLAParameterBlock(
            indices=torch.arange(0, 4, dtype=torch.long, device=device),
            identity=("block", 0),
            normal=torch.eye(4, dtype=dtype, device=device),
            chol=torch.eye(4, dtype=dtype, device=device),
        ),
        SPLAParameterBlock(
            indices=torch.arange(4, 8, dtype=torch.long, device=device),
            identity=("block", 1),
            normal=torch.eye(4, dtype=dtype, device=device),
            chol=torch.eye(4, dtype=dtype, device=device),
        ),
    )
    opt = _Dummy(ctx)
    opt.state = {
            "iter": 0,
            "spla_segment_block_exact": True,
            "_spla_segment_parameter_blocks": blocks,
            "lam": 0.0,
        }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_collision_enable = True
    opt.spla_gate_heuristic_enable = False
    opt.spla_collision_radius = 1e-12
    opt.spla_collision_activity_floor = 0.0
    opt.spla_collision_amplitude_floor = 0.0
    opt.spla_collision_theta_target = 0.0
    opt.spla_collision_gate_saturation_tol = 0.0
    opt.spla_collision_exact_duplicate_policy = "mark"
    opt.spla_collision_lower_enable = True
    opt.spla_collision_upper_enable = False
    opt.spla_collision_opposed_enable = False
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_projected_screen_enable = True
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_coarse_rank_cap = 4
    opt.spla_coarse_rank = 4
    opt.spla_coarse_selection = "condition"
    opt.total_parameters = 8
    opt.provider_offsets = None

    coarse = opt._spla_build_collision_coarse_space(
        lambda V: V,
        torch.ones(8, dtype=dtype, device=device),
        [provider],
        [{}],
        force=True,
        rank_cap=4,
    )

    assert coarse is None
    assert opt.A_calls == 0
    assert opt.state["spla_projected_screen_used"] is True
    assert opt.state["spla_projected_provisional_rank"] == 0
    assert opt.state["spla_collision_unavailable_reason"] == "projected_screen_released_all_candidates"


def test_collision_candidate_space_forwards_global_candidate_rank_cap():
    class _Provider:
        def __init__(self, descriptors, geometries):
            self._descriptors = descriptors
            self._geometries = geometries

        def num_parameters(self):
            return len(self._descriptors) * int(self._descriptors[0].parameter_count)

        def spla_atomic_hinges(self, cache, context):
            return self._descriptors, self._geometries

    class _Dummy(SPLAMixin):
        def _spla_provider_offset(self, pr, fallback_offsets):
            return 0

        def _spla_localize_and_scale_Z(self, Z, n, *, Z_in_solve_space=False):
            return Z[:n].contiguous()

    dtype = torch.float64
    device = torch.device("cpu")
    k = 5
    p = 4
    n = k * p
    amplitudes = torch.tensor([0.7, -1.3, 1.9, -0.8, 1.1], dtype=dtype, device=device)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype, device=device)
    descriptors = _descriptors(amplitudes, affine.repeat(k, 1))
    geometry = HingeChannelGeometry(("channel", 0), torch.eye(3, dtype=dtype, device=device))
    provider = _Provider(descriptors, {("channel", 0): geometry})
    blocks = tuple(
        SPLAParameterBlock(
            indices=torch.tensor([j], dtype=torch.long, device=device),
            identity=("param", j),
            normal=torch.ones(1, 1, dtype=dtype, device=device),
            chol=torch.ones(1, 1, dtype=dtype, device=device),
        )
        for j in range(n)
    )

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "spla_segment_block_exact": True,
        "_spla_segment_parameter_blocks": blocks,
    }
    opt.total_parameters = n
    opt.provider_offsets = None
    opt.tiny = 1e-30
    opt.spla_collision_enable = True
    opt.spla_gate_heuristic_enable = False
    opt.spla_collision_radius = 1e-12
    opt.spla_collision_activity_floor = 0.0
    opt.spla_collision_amplitude_floor = 1e-12
    opt.spla_collision_theta_target = 0.0
    opt.spla_collision_gate_saturation_tol = 0.0
    opt.spla_collision_exact_duplicate_policy = "mark"
    opt.spla_collision_lower_enable = True
    opt.spla_collision_upper_enable = True
    opt.spla_collision_opposed_enable = False
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_projected_screen_enable = False

    out = opt._spla_build_collision_candidate_space(
        lambda X: X,
        torch.ones(n, dtype=dtype, device=device),
        [provider],
        [{}],
        force=True,
        rank_cap=3,
    )

    assert out is not None
    assert out.Z.shape[1] == 3
    assert opt.state["spla_collision_candidate_rank"] == 3
    assert opt.state["spla_collision_candidate_rank_uncapped"] > 3
    assert opt.state["spla_collision_candidate_rank_cap"] == 3
    assert opt.state["spla_collision_candidate_rank_cap_pruned"] == opt.state["spla_collision_candidate_rank_uncapped"] - 3
    assert opt.state["spla_collision_upper_candidate_rank"] == 0
    assert all(md["tail"] == "lower" for md in out.column_metadata)


def test_collision_candidates_internal_to_actual_solver_block_are_dropped_after_localization():
    class _Provider:
        def __init__(self, descriptors, geometries):
            self._descriptors = descriptors
            self._geometries = geometries

        def num_parameters(self):
            return 8

        def spla_atomic_hinges(self, cache, context):
            return self._descriptors, self._geometries

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    amplitudes = torch.tensor([1.0, -1.0], dtype=dtype, device=device)
    base = torch.tensor([0.2, -0.4, 0.9], dtype=dtype, device=device)
    affines = torch.stack([base, base + torch.tensor([1e-7, 0.0, 0.0], dtype=dtype, device=device)])
    descriptors = _descriptors(amplitudes, affines)
    geometry = HingeChannelGeometry(
        channel_key=("channel", 0),
        design_metric=torch.eye(3, dtype=dtype, device=device),
    )
    provider = _Provider(descriptors, {("channel", 0): geometry})

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(8, dtype=dtype, device=device)}
    opt.total_parameters = 8
    opt.spla_collision_radius = 1e-4
    opt.spla_collision_activity_floor = 0.0
    opt.spla_collision_amplitude_floor = 1e-12
    opt.spla_collision_theta_target = 0.0
    opt.spla_collision_gate_saturation_tol = 1e-8
    opt.spla_collision_exact_duplicate_policy = "mark"
    opt.spla_collision_lower_enable = True
    opt.spla_collision_upper_enable = False
    opt.spla_collision_opposed_enable = False
    opt.spla_projected_screen_enable = False
    opt.tiny = 1e-30

    out = opt._spla_build_collision_candidate_space(
        lambda X: X,
        torch.ones(8, dtype=dtype, device=device),
        [provider],
        [None],
        force=True,
        rank_cap=8,
    )

    assert out is None
    assert opt.state["spla_collision_actual_block_suppressed"] > 0
    assert opt.state["spla_collision_unavailable_reason"] == "all_candidates_internal_to_solver_blocks"


def test_collision_candidate_pruning_respects_diagonal_base_granularity():
    class _Provider:
        def __init__(self, descriptors, geometries):
            self._descriptors = descriptors
            self._geometries = geometries

        def num_parameters(self):
            return 8

        def spla_atomic_hinges(self, cache, context):
            return self._descriptors, self._geometries

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    amplitudes = torch.tensor([1.0, -1.0], dtype=dtype, device=device)
    base = torch.tensor([0.2, -0.4, 0.9], dtype=dtype, device=device)
    affines = torch.stack([base, base + torch.tensor([1e-7, 0.0, 0.0], dtype=dtype, device=device)])
    descriptors = _descriptors(amplitudes, affines)
    geometry = HingeChannelGeometry(
        channel_key=("channel", 0),
        design_metric=torch.eye(3, dtype=dtype, device=device),
    )
    provider = _Provider(descriptors, {("channel", 0): geometry})

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "spla_base": "jacobi",
        "spla_diag_source": "assembled",
        "_spla_diag_base": torch.ones(8, dtype=dtype, device=device),
    }
    opt.total_parameters = 8
    opt.spla_collision_radius = 1e-4
    opt.spla_collision_activity_floor = 0.0
    opt.spla_collision_amplitude_floor = 1e-12
    opt.spla_collision_theta_target = 0.0
    opt.spla_collision_gate_saturation_tol = 1e-8
    opt.spla_collision_exact_duplicate_policy = "mark"
    opt.spla_collision_lower_enable = True
    opt.spla_collision_upper_enable = False
    opt.spla_collision_opposed_enable = False
    opt.spla_projected_screen_enable = False
    opt.tiny = 1e-30

    out = opt._spla_build_collision_candidate_space(
        lambda X: X,
        torch.ones(8, dtype=dtype, device=device),
        [provider],
        [None],
        force=True,
        rank_cap=8,
    )

    assert out is not None
    assert out.Z.shape[1] > 0
    assert opt.state["spla_collision_metric_source"] == "diagonal_base_metric"
    assert opt.state["spla_collision_actual_block_suppression_enabled"] is False
    assert opt.state["spla_collision_actual_block_suppressed"] == 0


def test_runtime_exact_opposed_affine_initializer_is_pruned_with_gauge_reason():
    class _Provider:
        def __init__(self, descriptors, geometries):
            self._descriptors = descriptors
            self._geometries = geometries

        def num_parameters(self):
            return 8

        def spla_atomic_hinges(self, cache, context):
            return self._descriptors, self._geometries

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    amplitude = torch.tensor(0.8, dtype=dtype, device=device)
    affine = torch.tensor([0.3, -0.5, 1.2], dtype=dtype, device=device)
    descriptors = _descriptors(torch.stack([amplitude, -amplitude]), torch.stack([affine, -affine]))
    geometry = HingeChannelGeometry(
        channel_key=("channel", 0),
        design_metric=torch.eye(3, dtype=dtype, device=device),
    )
    provider = _Provider(descriptors, {("channel", 0): geometry})

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "spla_base": "jacobi",
        "spla_diag_source": "assembled",
        "_spla_diag_base": torch.ones(8, dtype=dtype, device=device),
    }
    opt.total_parameters = 8
    opt.spla_collision_radius = 1e-12
    opt.spla_collision_activity_floor = 0.0
    opt.spla_collision_amplitude_floor = 0.0
    opt.spla_collision_theta_target = 0.0
    opt.spla_collision_gate_saturation_tol = 1e-8
    opt.spla_collision_exact_duplicate_policy = "prune"
    opt.spla_collision_lower_enable = True
    opt.spla_collision_upper_enable = False
    opt.spla_collision_opposed_enable = True
    opt.spla_projected_screen_enable = False
    opt.tiny = 1e-30

    out = opt._spla_build_collision_candidate_space(
        lambda X: X,
        torch.ones(8, dtype=dtype, device=device),
        [provider],
        [None],
        force=True,
        rank_cap=8,
    )

    assert out is None
    assert opt.state["spla_collision_exact_opposed_pruned"] == 1
    assert opt.state["spla_collision_exact_gauge_pruned"] == 1
    assert opt.state["spla_collision_unavailable_reason"] == "exact_opposed_gauge_redundant"


def test_gauge_controller_installs_exact_opposed_fixed_constraints():
    dtype = torch.float64
    amplitude = torch.tensor(0.8, dtype=dtype)
    affine = torch.tensor([0.3, -0.5, 1.2], dtype=dtype)
    amplitudes = torch.stack([amplitude, -amplitude])
    affines = torch.stack([affine, -affine])
    descriptors = _descriptors(amplitudes, affines)
    theta = torch.cat([torch.stack([amplitudes[i], *affines[i]]) for i in range(2)])
    opt = _GaugeDummy(theta, descriptors)
    gauge = GaugeController(opt)

    changed = gauge.refresh_spla_gauge_constraints()

    assert changed is True
    assert opt.constraints.has_eq()
    assert opt.state["spla_gauge_active"] is True
    assert opt.state["spla_gauge_opposed_pairs"] == 1
    assert opt.state["spla_gauge_duplicate_groups"] == 0
    assert opt.state["spla_gauge_constraint_rows_raw"] == 4
    assert opt.state["spla_gauge_constraint_rows_rank"] == 4
    torch.testing.assert_close(opt.constraints.A_eq @ theta, opt.constraints.b_eq, atol=1e-12, rtol=1e-12)
    assert opt.state["accepted_recycle_clear_reason"] == "gauge_constraints"
    assert opt.state["projected_cache_clear_reason"] == "gauge_constraints"

    c0 = CollisionCluster("coincident", ("channel", 0), (("h", 0),), (0,), 0.0, 0.0, 0.0, 0.0)
    c1 = CollisionCluster("coincident", ("channel", 0), (("h", 1),), (1,), 0.0, 0.0, 0.0, 0.0)
    candidates = build_collision_candidates(descriptors, [], [(c0, c1)], n_parameters=8, dtype=dtype)
    assert len(candidates.columns) == 1
    v = candidates.columns[0].vector
    assert float(torch.linalg.vector_norm(opt.constraints.A_eq @ v).item()) > 1e-8
    assert gauge.refresh_spla_gauge_constraints() is False


def test_gauge_controller_installs_duplicate_constraints_and_keeps_base_rows():
    dtype = torch.float64
    amplitudes = torch.tensor([0.7, -1.3, 1.9], dtype=dtype)
    affine = torch.tensor([0.2, -0.4, 0.9], dtype=dtype)
    affines = affine.repeat(3, 1)
    descriptors = _descriptors(amplitudes, affines)
    theta = torch.cat([torch.stack([amplitudes[i], *affines[i]]) for i in range(3)])
    base_A = torch.zeros(1, theta.numel(), dtype=dtype)
    base_A[0, 0] = 1.0
    base_b = theta[:1].clone()
    opt = _GaugeDummy(theta, descriptors, base_A=base_A, base_b=base_b)
    gauge = GaugeController(opt)

    changed = gauge.refresh_spla_gauge_constraints()

    assert changed is True
    assert opt.constraints.has_eq()
    assert opt.state["spla_gauge_active"] is True
    assert opt.state["spla_gauge_duplicate_groups"] == 1
    assert opt.state["spla_gauge_opposed_pairs"] == 0
    assert opt.state["spla_gauge_base_constraint_rows"] == 1
    assert opt.state["spla_gauge_constraint_rows_raw"] == 8
    assert opt.state["spla_gauge_constraint_rows_rank"] == 8
    torch.testing.assert_close(opt.constraints.A_eq[:1], base_A, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(opt.constraints.b_eq[:1], base_b, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(opt.constraints.A_eq @ theta, opt.constraints.b_eq, atol=1e-12, rtol=1e-12)

    cluster = CollisionCluster(
        kind="coincident",
        channel_key=("channel", 0),
        members=(("h", 0), ("h", 1), ("h", 2)),
        member_indices=(0, 1, 2),
        radius=0.0,
        max_pair_distance=0.0,
        activity_floor=0.0,
        amplitude_floor=0.0,
    )
    candidates = build_collision_candidates(
        descriptors,
        [cluster],
        [],
        n_parameters=12,
        lower_enable=True,
        upper_enable=False,
        exact_duplicate_policy="mark",
        dtype=dtype,
    )
    lower = torch.stack([c.vector for c in candidates.columns if c.tail == "lower"], dim=1)
    assert int(torch.linalg.matrix_rank(opt.constraints.A_eq @ lower, tol=1e-10).item()) == int(lower.shape[1])


def test_gauge_controller_reports_inactive_opposed_gauge_without_constraints():
    dtype = torch.float64
    amplitudes = torch.zeros(2, dtype=dtype)
    affine = torch.tensor([0.3, -0.5, 1.2], dtype=dtype)
    descriptors = _descriptors(amplitudes, torch.stack([affine, -affine]))
    theta = torch.cat([torch.stack([amplitudes[i], *descriptors[i].affine]) for i in range(2)])
    opt = _GaugeDummy(theta, descriptors)
    opt.spla_gauge_min_amplitude = 1e-6
    opt.state["spla_collision_exact_gauge_pruned"] = 1
    gauge = GaugeController(opt)

    changed = gauge.refresh_after_accepted_update()

    assert changed is False
    assert not opt.constraints.has_eq()
    assert opt.state["spla_gauge_active"] is False
    assert opt.state["spla_gauge_reason"] == "no_exact_gauge_pairs"
    assert opt.state["spla_gauge_unsupported_reasons"]["inactive_opposed_amplitude"] == 1


def test_gauge_controller_skips_no_candidate_plain_pcg_refresh():
    class _ExplodingGaugeProvider:
        def num_parameters(self):
            return 4

        def spla_atomic_hinges(self, cache, context):
            del cache, context
            raise AssertionError("plain-PCG no-candidate route should not scan gauge descriptors")

    theta = torch.zeros(4, dtype=torch.float64)
    opt = _GaugeDummy(theta, [])
    opt._provider = _ExplodingGaugeProvider()
    opt.state.update(
        {
            "spla_route_label": "geometry_preflight_plain_pcg",
            "spla_route_certified": False,
            "spla_controller_skip_reason": "no_collision_candidates",
        }
    )
    gauge = GaugeController(opt)

    should_refresh, reason = gauge.should_refresh_after_accepted_update()
    assert should_refresh is False
    assert "geometry_preflight_plain_pcg" in reason
    assert gauge.refresh_after_accepted_update() is False
    assert opt.state["spla_gauge_refresh_last_skipped"] is True
    assert "no_collision_candidates" in opt.state["spla_gauge_refresh_last_skip_reason"]
    assert not opt.constraints.has_eq()


def test_gauge_controller_skips_declined_non_geometry_routes_before_gauge_prune_scan():
    class _ExplodingGaugeProvider:
        def num_parameters(self):
            return 4

        def spla_atomic_hinges(self, cache, context):
            del cache, context
            raise AssertionError("declined fallback routes should not scan gauge descriptors")

    cases = (
        ("cost_skipped_plain_pcg", "predicted_setup_too_expensive"),
        ("base_pilot_plain_pcg", "plain_base_pilot_predicted_easy"),
        ("base_pilot_block_pcg", "exact_duplicate_gauge_redundant"),
        ("hard_schur_base_pilot_plain_pcg", "base_pilot_converged"),
    )
    for route, reason in cases:
        theta = torch.zeros(4, dtype=torch.float64)
        opt = _GaugeDummy(theta, [])
        opt._provider = _ExplodingGaugeProvider()
        opt.state.update(
            {
                "spla_route_label": route,
                "spla_route_certified": False,
                "spla_controller_skip_reason": reason,
                "spla_collision_exact_gauge_pruned": 1,
                "spla_collision_preflight_exact_gauge_pruned": 1,
            }
        )
        gauge = GaugeController(opt)

        should_refresh, skip_reason = gauge.should_refresh_after_accepted_update()

        assert should_refresh is False
        assert route in skip_reason
        assert gauge.refresh_after_accepted_update() is False
        assert opt.state["spla_gauge_refresh_last_skipped"] is True
        assert route in opt.state["spla_gauge_refresh_last_skip_reason"]
        assert not opt.constraints.has_eq()


def test_B_orthonormalize_cap_keeps_largest_accepted_gram_directions():
    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    opt = _Dummy()
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_collision_rank_tol = 1e-14
    B_metric = block_metric_from_dense(torch.eye(3, dtype=dtype, device=device))
    Z = torch.zeros(3, 3, dtype=dtype, device=device)
    Z[:, 0] = torch.tensor([1e-3, 0.0, 0.0], dtype=dtype)
    Z[:, 1] = torch.tensor([0.0, 3.0, 0.0], dtype=dtype)
    Z[:, 2] = torch.tensor([0.0, 0.0, 2.0], dtype=dtype)

    Q = opt._spla_B_orthonormalize(B_metric, Z, max_cols=1)

    assert Q is not None
    assert Q.shape == (3, 1)
    assert int(torch.argmax(Q[:, 0].abs()).item()) == 1


def test_exact_metric_ritz_fallback_admits_lower_and_upper_exact_B_modes():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    for n in (8, 16, 32):
        spectrum = torch.tensor([1e-3] + [1.0] * (n - 2) + [100.0], dtype=dtype, device=device)
        A = torch.diag(spectrum)
        b = torch.ones(n, dtype=dtype, device=device)

        opt = _Dummy()
        opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
        opt.tiny = 1e-30
        opt.vtiny = 1e-30
        opt.spla_generic_ritz_fallback = True
        opt.spla_generic_ritz_dense_nmax = 64
        opt.spla_coarse_rank_cap = 2
        opt.spla_coarse_rank = 2
        opt.spla_coarse_selection = "condition"
        opt.spla_projected_theta_low = 0.5
        opt.spla_projected_theta_high = 2.0
        opt.spla_projected_residual_tol = 1e-10
        opt.spla_collision_rank_tol = 1e-12

        coarse = opt._spla_build_certified_ritz_fallback(
            lambda X, A=A: A @ X,
            b,
            n,
            provs=[],
            caches=[],
            used_rank=0,
            reason="unit",
        )

        assert isinstance(coarse, CoarseSpace)
        assert coarse.Z.shape[1] == 2
        assert float(coarse.theta.min().item()) < 0.5
        assert float(coarse.theta.max().item()) > 2.0
        assert opt.state["spla_ritz_fallback_metric_source"] == "exact_block_metric"
        assert opt.state["spla_ritz_fallback_full_basis"] is True


def test_ritz_dense_basis_is_projected_screened_before_full_certification_AZ():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin):
        def __init__(self, J):
            self._J = J

        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

        def _spla_streaming_product_context(self, *, n, dtype, device, enforce_row_cap=True):
            del enforce_row_cap
            return SPLAProductContext(
                n=n,
                dtype=dtype,
                device=device,
                lam=0.0,
                damping_diag=torch.zeros(n, dtype=dtype, device=device),
                dense_rows=self._J.to(device=device, dtype=dtype),
            )

    dtype = torch.float64
    device = torch.device("cpu")
    n = 6
    spectrum = torch.tensor([0.1, 1.0, 1.0, 1.0, 1.0, 4.0], dtype=dtype, device=device)
    A = torch.diag(spectrum)
    J = torch.diag(spectrum.sqrt())
    b = torch.ones(n, dtype=dtype, device=device)
    seen_A_cols: list[int] = []

    def A_checked(V):
        if torch.is_tensor(V) and V.dim() == 2:
            seen_A_cols.append(int(V.shape[1]))
            assert int(V.shape[1]) <= 2
        return A @ V

    opt = _Dummy(J)
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_generic_ritz_fallback = True
    opt.spla_generic_ritz_dense_nmax = 64
    opt.spla_projected_screen_enable = True
    opt.spla_projected_release_enable = True
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_coarse_selection = "distance"
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-10
    opt.spla_collision_rank_tol = 1e-12

    coarse = opt._spla_build_certified_ritz_fallback(
        A_checked,
        b,
        n,
        provs=[],
        caches=[],
        used_rank=0,
        reason="screened_dense_basis",
    )

    assert isinstance(coarse, CoarseSpace)
    assert coarse.Z.shape[1] == 2
    assert seen_A_cols and max(seen_A_cols) <= 2
    assert opt.state["spla_ritz_projected_screen_used"] is True
    assert opt.state["spla_ritz_projected_provisional_rank"] == 2
    assert opt.state["spla_ritz_fallback_candidate_rank_raw"] == n + 1
    assert opt.state["spla_ritz_fallback_candidate_rank"] == 2


def test_exact_metric_ritz_fallback_uses_krylov_branch_above_dense_cap():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 256
    spectrum = torch.ones(n, dtype=dtype, device=device)
    spectrum[0] = 1e-4
    spectrum[-1] = 10.0
    A = torch.diag(spectrum)
    b = torch.zeros(n, dtype=dtype, device=device)
    b[0] = 1.0
    b[-1] = 1.0

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_generic_ritz_fallback = True
    opt.spla_generic_ritz_dense_nmax = 0
    opt.spla_generic_ritz_pilot_iters = 16
    opt.spla_generic_ritz_random_cols = 0
    opt.spla_generic_ritz_oversample = 8
    opt.spla_generic_ritz_krylov_dim = 64
    opt.spla_generic_ritz_block_cols = 8
    opt.spla_generic_ritz_inverse_probe_cols = 8
    opt.spla_generic_ritz_inverse_sweeps = 3
    opt.spla_generic_ritz_inverse_cg_maxit = 200
    opt.spla_generic_ritz_inverse_cg_rtol = 1e-12
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_coarse_selection = "distance"
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-8
    opt.spla_collision_rank_tol = 1e-12

    coarse = opt._spla_build_certified_ritz_fallback(
        lambda X: A @ X,
        b,
        n,
        provs=[],
        caches=[],
        used_rank=0,
        reason="unit_large",
    )

    assert isinstance(coarse, CoarseSpace)
    assert coarse.Z.shape[1] >= 1
    assert opt.state["spla_ritz_fallback_full_basis"] is False


def test_exact_metric_ritz_fallback_admits_broad_random_spectrum_without_dense_basis():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 256
    gen = torch.Generator(device=device).manual_seed(20260623)
    Q, _ = torch.linalg.qr(torch.randn(n, n, dtype=dtype, device=device, generator=gen))
    lo = torch.tensor(1.12e-4, dtype=dtype, device=device)
    hi = torch.tensor(10.75, dtype=dtype, device=device)
    spectrum = torch.logspace(
        float(torch.log10(lo).item()),
        float(torch.log10(hi).item()),
        n,
        dtype=dtype,
        device=device,
    )
    A = Q @ torch.diag(spectrum) @ Q.mT
    A = 0.5 * (A + A.mT)
    b = torch.randn(n, dtype=dtype, device=device, generator=gen)

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_generic_ritz_fallback = True
    opt.spla_generic_ritz_dense_nmax = 0
    opt.spla_generic_ritz_pilot_iters = 16
    opt.spla_generic_ritz_random_cols = 0
    opt.spla_generic_ritz_oversample = 8
    opt.spla_generic_ritz_krylov_dim = 96
    opt.spla_generic_ritz_block_cols = 8
    opt.spla_generic_ritz_sweeps = 12
    opt.spla_generic_ritz_harmonic_enable = True
    opt.spla_generic_ritz_inverse_probe_cols = 0
    opt.spla_generic_ritz_max_A_apps = 512
    opt.spla_coarse_rank_cap = 6
    opt.spla_coarse_rank = 6
    opt.spla_coarse_selection = "distance"
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-6
    opt.spla_collision_rank_tol = 1e-12

    coarse = opt._spla_build_certified_ritz_fallback(
        lambda X: A @ X,
        b,
        n,
        provs=[],
        caches=[],
        used_rank=0,
        reason="broad_random",
    )

    assert isinstance(coarse, CoarseSpace)
    assert coarse.Z.shape[1] == 6
    assert opt.state["spla_ritz_fallback_full_basis"] is False
    assert opt.state["spla_ritz_fallback_trial_rank"] == 96
    assert opt.state["spla_ritz_fallback_A_apps"] <= 512
    assert opt.state["spla_ritz_fallback_harmonic_candidate_rank"] > 0
    assert opt.state["spla_joint_projected_admitted_rank"] >= 6
    assert float(coarse.theta.max().item()) > 2.0
    assert opt.state["spla_joint_projected_selected_source_counts"]


def test_exact_metric_ritz_fallback_honors_A_application_budget():
    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 32
    A = torch.diag(torch.linspace(0.1, 10.0, n, dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_generic_ritz_fallback = True
    opt.spla_generic_ritz_dense_nmax = 0
    opt.spla_generic_ritz_max_A_apps = 1
    opt.spla_generic_ritz_krylov_dim = 16
    opt.spla_generic_ritz_block_cols = 8
    opt.spla_generic_ritz_inverse_probe_cols = 4
    opt.spla_generic_ritz_inverse_sweeps = 2
    opt.spla_generic_ritz_inverse_cg_maxit = 50
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-8
    opt.spla_collision_rank_tol = 1e-12

    coarse = opt._spla_build_certified_ritz_fallback(
        lambda X: A @ X,
        b,
        n,
        provs=[],
        caches=[],
        used_rank=0,
        reason="budget",
    )

    assert coarse is None
    assert opt.state["spla_ritz_fallback_budget_hit"] is True
    assert opt.state["spla_ritz_fallback_budget_reason"] == "A_application_budget"
    assert opt.state["spla_ritz_fallback_A_apps"] <= 1


def test_certified_controller_uses_ritz_only_after_base_pcg_stalls_without_collisions():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 64
    A = torch.eye(n, dtype=dtype, device=device)
    A[0, 0] = 1e-4
    A[-1, -1] = 100.0
    b = torch.zeros(n, dtype=dtype, device=device)
    b[0] = 1.0
    b[-1] = 1.0

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_retry_on_stall = True
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_certified_base_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_global_candidate_rank_cap = 8
    opt.spla_coarse_selection = "distance"
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-8
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_generic_ritz_fallback = True
    opt.spla_generic_ritz_dense_nmax = 0
    opt.spla_generic_ritz_krylov_dim = 16
    opt.spla_generic_ritz_block_cols = 4
    opt.spla_generic_ritz_sweeps = 4
    opt.spla_generic_ritz_random_cols = 0
    opt.spla_generic_ritz_oversample = 4
    opt.spla_generic_ritz_harmonic_enable = True
    opt.spla_generic_ritz_inverse_probe_cols = 0
    opt.spla_generic_ritz_max_A_apps = 256
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: None

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-10,
        atol=0.0,
        minit=1,
        maxit_eff=1,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_controller_candidate_rank"] == 0
    assert opt.state["spla_pcg_retry_reason"] == "certified_post_pcg_ritz"
    assert opt.state["spla_route_label"] == "generic_ritz_balancing_retry"
    assert opt.state["spla_ritz_retry_initial_relres"] > 1e-2
    assert opt.state["spla_ritz_retry_final_relres"] < 1e-10
    assert opt.state["spla_ritz_fallback_full_basis"] is False
    assert opt.state["spla_ritz_fallback_failed_pcg_seed_rank"] == 1
    assert opt.state["spla_joint_projected_selected_rank"] == 2
    assert opt.state["spla_joint_projected_lower_rank"] == 1
    assert opt.state["spla_joint_projected_upper_rank"] == 1
    assert any(
        d["stage"] == "post_stall_ritz" and d["decision"] == "build_spla"
        for d in opt.state["spla_controller_decisions"]
    )


def test_joint_certification_removes_duplicate_valid_modes_before_balancing():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 6
    A = torch.diag(torch.tensor([12.0] + [1.0] * (n - 1), dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)
    Z = torch.eye(n, 1, dtype=dtype, device=device)
    duplicate_a = CoarseSpace(Z=Z, AZ=A @ Z, theta=torch.tensor([12.0], dtype=dtype), source="collision_balancing")
    duplicate_b = CoarseSpace(Z=Z.clone(), AZ=A @ Z, theta=torch.tensor([12.0], dtype=dtype), source="certified_ritz_fallback")

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_balance_enable = True
    opt.spla_coarse_rank_cap = 4
    opt.spla_coarse_rank = 4
    opt.spla_coarse_condition_max = 1e12
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-10
    opt.spla_collision_rank_tol = 1e-12

    combined = opt._spla_joint_certify_coarse_candidates(
        lambda X: A @ X,
        b,
        [duplicate_a, duplicate_b],
        rank_cap=4,
        source="collision_plus_certified_ritz",
    )
    assert combined is not None
    assert combined.Z.shape[1] == 1
    assert opt.state["spla_joint_projected_rank_after_B"] == 1
    precond = opt._spla_make_balancing_precond(lambda X: A @ X, lambda X: X, combined)
    assert precond is not None


def test_joint_candidate_union_prefilters_duplicates_before_full_AZ():
    from nestynet.optimizer.predictive_lm.spla import SPLACandidateSpace

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 4
    A = torch.diag(torch.tensor([12.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)
    z = torch.eye(n, 1, dtype=dtype, device=device)
    collision = SPLACandidateSpace(
        Z=z,
        source="collision_candidate",
        column_metadata=({"source_kind": "collision_candidate"},),
    )
    recycled_duplicate = SPLACandidateSpace(
        Z=z.clone(),
        source="recycled_candidate",
        column_metadata=({"source_kind": "recycled_candidate"},),
    )
    seen_A_cols: list[int] = []

    def A_checked(V):
        if torch.is_tensor(V) and V.dim() == 2:
            seen_A_cols.append(int(V.shape[1]))
            assert int(V.shape[1]) == 1
        elif torch.is_tensor(V) and V.dim() == 1:
            seen_A_cols.append(1)
        return A @ V

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_selection = "distance"

    combined = opt._spla_joint_certify_coarse_candidates(
        A_checked,
        b,
        [collision, recycled_duplicate],
        rank_cap=2,
        source="collision_plus_recycled",
    )

    assert combined is not None
    assert combined.Z.shape[1] == 1
    assert seen_A_cols == [1]
    assert opt.state["spla_joint_projected_candidate_rank_raw"] == 2
    assert opt.state["spla_joint_projected_candidate_rank_prefiltered"] == 1
    assert opt.state["spla_joint_projected_candidate_rank_prefilter_pruned"] == 1
    assert opt.state["spla_proposal_source_hygiene_cols_by_source"] == {
        "collision": 1,
        "recycled": 1,
    }
    assert opt.state["spla_proposal_union_raw_rank"] == 2
    assert opt.state["spla_proposal_joint_rank_after_B"] == 1
    assert opt.state["spla_proposal_retained_rank"] == 1


def test_joint_budget_is_global_across_collision_recycled_and_ritz_candidates():
    from nestynet.optimizer.predictive_lm.spla import SPLACandidateSpace

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 6
    A = torch.diag(torch.tensor([0.01, 0.02, 200.0, 100.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)
    collision = SPLACandidateSpace(
        Z=torch.eye(n, 1, dtype=dtype, device=device),
        source="collision_candidate",
        column_metadata=({"source_kind": "collision_candidate"},),
    )
    recycled = SPLACandidateSpace(
        Z=torch.eye(n, 1, dtype=dtype, device=device).roll(1, dims=0),
        source="recycled_candidate",
        column_metadata=({"source_kind": "recycled_candidate"},),
    )
    ritz = SPLACandidateSpace(
        Z=torch.eye(n, 1, dtype=dtype, device=device).roll(2, dims=0),
        source="ritz_fallback_candidate",
        column_metadata=({"source_kind": "ritz_fallback_candidate"},),
    )

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_selection = "distance"

    combined = opt._spla_joint_certify_coarse_candidates(
        lambda X: A @ X,
        b,
        [collision, recycled, ritz],
        rank_cap=2,
        source="global_union",
    )

    assert combined is not None
    assert combined.Z.shape[1] == 2
    counts = opt.state["spla_joint_projected_selected_source_counts"]
    assert counts == {"collision": 1, "ritz_fallback_candidate": 1}
    assert opt.state["spla_joint_projected_selected_rank"] == 2
    assert opt.state["spla_joint_projected_rejection_counts"]["rank_cap_eviction"] == 1
    assert opt.state["spla_proposal_retained_rank_by_source"] == counts


def test_full_projected_certification_reuses_AZ_across_lambda_retries():
    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 3
    A0 = torch.diag(torch.tensor([0.02, 0.03, 1.0], dtype=dtype, device=device))
    D = torch.tensor([0.01, 0.02, 0.03], dtype=dtype, device=device)
    Z = torch.eye(n, 2, dtype=dtype, device=device)
    b = torch.ones(n, dtype=dtype, device=device)
    B_metric = block_metric_from_dense(torch.eye(n, dtype=dtype, device=device))

    opt = _Dummy()
    opt.state = {"iter": 0, "naccept": 0, "lam": 0.1, "_diag_Dlm": D.clone()}
    opt.total_parameters = n
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_selection = "distance"
    calls = {"A": 0}

    def A_lambda(V):
        calls["A"] += 1
        V2 = V.reshape(-1, 1) if V.dim() == 1 else V
        Y = A0 @ V2 + float(opt.state["lam"]) * D.reshape(-1, 1).to(dtype=V2.dtype) * V2
        return Y.reshape(-1) if V.dim() == 1 else Y

    coarse1 = opt._spla_certify_candidate_matrix(
        A_lambda,
        b,
        Z,
        candidate_metadata=(
            {"source_kind": "accepted_step"},
            {"source_kind": "preconditioned_residual"},
        ),
        rank_cap=2,
        source="retry_cache_test",
        state_prefix="spla_retry_cache_test",
        unavailable_key="spla_retry_cache_unavailable_reason",
        B_metric=B_metric,
        metric_source="identity",
    )
    assert coarse1 is not None
    assert calls["A"] == 1
    assert opt.state["spla_retry_cache_test_full_AZ_cache_hit"] is False

    opt.state["lam"] = 0.2
    coarse2 = opt._spla_certify_candidate_matrix(
        A_lambda,
        b,
        Z,
        candidate_metadata=(
            {"source_kind": "accepted_step"},
            {"source_kind": "preconditioned_residual"},
        ),
        rank_cap=2,
        source="retry_cache_test",
        state_prefix="spla_retry_cache_test",
        unavailable_key="spla_retry_cache_unavailable_reason",
        B_metric=B_metric,
        metric_source="identity",
    )
    assert coarse2 is not None
    assert calls["A"] == 1
    assert opt.state["spla_retry_cache_test_full_AZ_cache_hit"] is True
    assert opt.state["spla_projected_product_cache_hits_total"] == 1

    opt.state["naccept"] = 1
    opt.state["lam"] = 0.3
    coarse3 = opt._spla_certify_candidate_matrix(
        A_lambda,
        b,
        Z,
        candidate_metadata=(
            {"source_kind": "accepted_step"},
            {"source_kind": "preconditioned_residual"},
        ),
        rank_cap=2,
        source="retry_cache_test",
        state_prefix="spla_retry_cache_test",
        unavailable_key="spla_retry_cache_unavailable_reason",
        B_metric=B_metric,
        metric_source="identity",
    )
    assert coarse3 is not None
    assert calls["A"] == 2
    assert opt.state["spla_projected_cache_invalidation_reason"] == "accepted_linearization_changed"


def test_unified_proposal_bank_reports_all_source_types_after_rank_reveal():
    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 5
    A = torch.diag(torch.tensor([0.02, 0.03, 0.04, 0.05, 0.06], dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)
    eye = torch.eye(n, dtype=dtype, device=device)

    sources = [
        ("broad_ritz_recycle_candidate", "broad_ritz_recycle"),
        ("collision_candidate", "collision_candidate"),
        ("current_pilot_candidate", "pilot"),
        ("accepted_step_candidate", "accepted_step"),
        ("preconditioned_residual_candidate", "preconditioned_residual"),
    ]
    spaces = [
        SPLACandidateSpace(
            Z=eye[:, i : i + 1].contiguous(),
            source=component,
            column_metadata=({"source_kind": source_kind, "source": source_kind},),
        )
        for i, (component, source_kind) in enumerate(sources)
    ]

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_selection = "distance"

    coarse = opt._spla_joint_certify_coarse_candidates(
        lambda X: A @ X,
        b,
        spaces,
        rank_cap=5,
        source="mixed_bank",
    )

    expected = {
        "broad_ritz_recycle": 1,
        "collision": 1,
        "pilot": 1,
        "accepted_step": 1,
        "preconditioned_residual": 1,
    }
    assert coarse is not None
    assert coarse.Z.shape[1] == 5
    assert opt.state["spla_proposal_raw_cols_by_source"] == expected
    assert opt.state["spla_proposal_retained_rank_by_source"] == expected
    assert opt.state["spla_proposal_dropped_rank_by_source"] == {
        key: 0 for key in expected
    }


def test_certified_controller_uses_broad_ritz_proposal_bank_without_collisions():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 6
    A = torch.diag(torch.tensor([30.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.linspace(1.0, 2.0, n, dtype=dtype, device=device)
    Z = torch.eye(n, 1, dtype=dtype, device=device)

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_unified_controller_enable = False
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_broad_ritz_proposal_enable = True
    opt.spla_certified_base_enable = False
    opt.spla_cost_model_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_projected_screen_enable = False
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_condition_max = 1e12
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: None

    def fake_ritz(*_args, **_kwargs):
        return (
            None,
            lambda X: X,
            {
                "source": "ritz_curvature",
                "coarse_rank": 1,
                "coarse_source": "ritz_curvature",
                "coarse_theta_min": 30.0,
                "coarse_theta_max": 30.0,
                "ritz_dim": 1,
                "ritz_pos_modes": 1,
                "ritz_theta_min": 30.0,
                "ritz_theta_max": 30.0,
            },
            CoarseSpace(
                Z=Z,
                AZ=A @ Z,
                theta=torch.tensor([30.0], dtype=dtype, device=device),
                source="ritz_curvature",
                metadata={
                    "recycle_sources": ("ritz_Q", "accepted_coarse", "accepted_pcg", "accepted_step"),
                },
            ),
        )

    opt._spla_build_ritz_curvature_U = fake_ritz

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=100,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_broad_ritz_candidate_rank"] == 1
    assert opt.state["spla_broad_ritz_recycle_sources"] == (
        "ritz_Q",
        "accepted_coarse",
        "accepted_pcg",
        "accepted_step",
    )
    assert opt.state["spla_proposal_candidate_cols_by_source"] == {
        "broad_ritz_recycle": 1,
        "preconditioned_residual": 1,
    }
    assert opt.state["spla_joint_candidate_components"] == (
        "broad_ritz_recycle_candidate",
        "preconditioned_residual_candidate",
    )
    assert opt.state["spla_coarse_source"] == "unified_proposal_bank"
    assert opt.state["spla_route_label"] == "generic_ritz_balancing"
    assert opt.state["spla_spectral_status"] == "represented_modes_certified"


def test_collision_preflight_no_candidates_does_not_suppress_broad_ritz_proposals():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 6
    A = torch.diag(torch.tensor([40.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.linspace(1.0, 2.0, n, dtype=dtype, device=device)
    Z = torch.eye(n, 1, dtype=dtype, device=device)

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.total_parameters = n
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_mode = "certified"
    opt.spla_enable = True
    opt.spla_controller_enable = True
    opt.spla_unified_controller_enable = False
    opt.spla_balance_enable = True
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_generic_ritz_fallback = False
    opt.spla_broad_ritz_proposal_enable = True
    opt.spla_collision_preflight_enable = True
    opt.spla_collision_preflight_no_candidate_cooldown = 2
    opt.spla_certified_base_enable = False
    opt.spla_cost_model_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_direct_factorization_enable = False
    opt.spla_base_pilot_enable = False
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_projected_screen_enable = False
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-12
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_condition_max = 1e12

    class _Provider:
        def num_parameters(self):
            return n

    opt._spla_compute_rho = lambda: ([_Provider()], [{}], [1.0], 0.0, 0.0)
    opt._spla_geometry_preflight_should_skip = lambda **_kwargs: (True, "no_collision_candidates")
    opt._spla_build_collision_candidate_space = lambda *_args, **_kwargs: pytest.fail(
        "rank-zero collision preflight must not rebuild collision candidates"
    )
    opt._spla_canonicalize_M_inv = lambda *_args, **_kwargs: (lambda X: X)

    def fake_ritz(*_args, **_kwargs):
        return (
            None,
            lambda X: X,
            {
                "source": "ritz_curvature",
                "coarse_rank": 1,
                "coarse_source": "ritz_curvature",
                "coarse_theta_min": 40.0,
                "coarse_theta_max": 40.0,
                "ritz_dim": 1,
                "ritz_pos_modes": 1,
                "ritz_theta_min": 40.0,
                "ritz_theta_max": 40.0,
            },
            CoarseSpace(
                Z=Z,
                AZ=A @ Z,
                theta=torch.tensor([40.0], dtype=dtype, device=device),
                source="ritz_curvature",
                metadata={"recycle_sources": ("ritz_Q",)},
            ),
        )

    opt._spla_build_ritz_curvature_U = fake_ritz

    x, _ = opt._pcg_solve_SPLA(
        b,
        matvec=lambda X: A @ X,
        n=n,
        rtol=1e-12,
        maxit=80,
        minit=1,
        track=True,
    )

    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_collision_preflight_reason"] == "no_collision_candidates"
    assert opt.state["spla_collision_preflight_rank_zero_base_requested"] is True
    assert opt.state["spla_broad_ritz_candidate_rank"] == 1
    assert opt.state["spla_route_label"] == "generic_ritz_balancing"
    assert opt.state["spla_spectral_status"] == "represented_modes_certified"


def test_heuristic_optimistic_route_reports_uncertified_spectral_status():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 4
    A = torch.diag(torch.tensor([100.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)

    def A_mv(X):
        return A @ X

    def exact_precond(X):
        return torch.linalg.solve(A, X.reshape(n, -1)).reshape_as(X)

    opt = _Dummy()
    opt.state = {"iter": 0}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_flexible = False
    opt.spla_optimistic_enable = True
    opt.spla_optimistic_one_step_enable = True
    opt.spla_optimistic_race_enable = False
    opt.spla_optimistic_hysteresis = 0.0
    opt.spla_optimistic_on_lease = 0
    opt.spla_optimistic_off_cooldown = 0
    opt.spla_optimistic_off_cooldown_max = 0
    opt.spla_optimistic_cooldown_break_base_iters = 0

    out = opt._spla_run_optimistic_route_selection(
        A_mv,
        b,
        n=n,
        x0=None,
        base_precond=lambda X: X,
        optimistic_precond=exact_precond,
        base_pilot=None,
        rtol=1e-12,
        atol=0.0,
        maxit_eff=20,
        track=True,
        verbose=False,
        optimistic_route="optimistic_ritz_recycle_balancing",
        optimistic_certified=False,
    )

    assert out is not None
    x, (_its, _res) = out
    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_route_label"] == "optimistic_ritz_recycle_balancing"
    assert opt.state["spla_route_certified"] is False
    assert opt.state["spla_spectral_status"] == "none"
    assert opt.state["spla_route_status"] == "optimistic_balancing"
    assert opt.state["spla_solve_status"] == "final_residual_certified"
    assert opt.state["spla_linear_status"] == "residual_certified"


def test_optimistic_bootstrap_overrides_cooldown_for_bounded_probe():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 4
    A = torch.diag(torch.tensor([20.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)

    def A_mv(X):
        return A @ X

    def exact_precond(X):
        return torch.linalg.solve(A, X.reshape(n, -1)).reshape_as(X)

    opt = _Dummy()
    opt.state = {"iter": 0}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_flexible = False
    opt.spla_optimistic_enable = True
    opt.spla_optimistic_cheap_first_line_enable = True
    opt.spla_optimistic_proposal_recycle_enable = True
    opt.spla_optimistic_bootstrap_steps = 2
    opt.spla_optimistic_one_step_enable = True
    opt.spla_optimistic_race_enable = False
    opt.spla_optimistic_watchdog_enable = False
    opt.spla_optimistic_hysteresis = 0.0
    opt.spla_optimistic_on_lease = 0
    opt.spla_optimistic_off_cooldown = 5
    opt.spla_optimistic_off_cooldown_max = 5
    opt._spla_optimistic_off_cooldown_remaining = 5

    out = opt._spla_run_optimistic_route_selection(
        A_mv,
        b,
        n=n,
        x0=None,
        base_precond=lambda X: X,
        optimistic_precond=exact_precond,
        base_pilot=None,
        rtol=1e-12,
        atol=0.0,
        maxit_eff=20,
        track=True,
        verbose=False,
        optimistic_route="optimistic_ritz_recycle_balancing",
        optimistic_certified=False,
    )

    assert out is not None
    assert opt.state["spla_optimistic_bootstrap_active"] is True
    assert opt.state["spla_optimistic_decision"].startswith("use_")
    assert opt.state["spla_route_label"] == "optimistic_ritz_recycle_balancing"


def test_recycled_parameter_step_is_scaled_into_solve_coordinates():
    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 5
    A = torch.eye(n, dtype=dtype, device=device)
    b = torch.ones(n, dtype=dtype, device=device)
    h_parameter = torch.zeros(n, dtype=dtype, device=device)
    h_parameter[0] = 2.0

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "_spla_recycle_h_prev": h_parameter,
        "_spla_recycle_h_prev_space": "parameter",
    }
    opt._last_S_diag = torch.full((n,), 2.0, dtype=dtype, device=device)
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4

    recycled = opt._spla_recycled_candidate_space(lambda X: A @ X, b, n)

    assert recycled is not None
    torch.testing.assert_close(recycled.Z[:, 0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=dtype))
    assert opt.state["spla_recycle_sources"] == ("accepted_step",)


def test_recycled_candidate_space_does_not_apply_A_before_joint_certification():
    from nestynet.optimizer.predictive_lm.spla import SPLACandidateSpace

    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    n = 4
    b = torch.ones(n, dtype=dtype)
    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "_spla_recycle_h_prev": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype),
        "_spla_recycle_h_prev_space": "solve",
    }
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4

    recycled = opt._spla_recycled_candidate_space(
        lambda _X: (_ for _ in ()).throw(AssertionError("A should not be applied")),
        b,
        n,
    )

    assert isinstance(recycled, SPLACandidateSpace)
    assert recycled.Z.shape == (n, 1)
    assert recycled.source == "recycled_candidate"


def test_optimistic_proposal_recycle_seeds_broad_ritz_without_certified_recycle():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 5
    A = torch.diag(torch.tensor([20.0, 7.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.ones(n, dtype=dtype, device=device)
    h_parameter = torch.zeros(n, dtype=dtype, device=device)
    h_parameter[1] = 1.0

    opt = _Dummy()
    opt.state = {"iter": 0, "_spla_diag_base": torch.diag(A).clone()}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_recycle_enable = False
    opt.spla_optimistic_proposal_recycle_enable = True
    opt.spla_recycle_k = 4
    opt.spla_ritz_recycle = 0
    opt.spla_ritz_random_cols = 0
    opt.spla_ritz_hinge_cols = 0
    opt.spla_ritz_oversample = 2
    opt.spla_ritz_sweeps = 0
    opt.spla_coarse_rank_cap = 3
    opt.spla_base_scale = 0.5
    opt.spla_ritz_eig_floor = 0.0

    opt._spla_publish_accepted_recycle(h_parameter)
    assert opt.state["_spla_recycle_h_prev_space"] == "parameter"

    recycled = opt._spla_recycled_candidate_space(lambda X: A @ X, b, n)
    assert recycled is None

    _U, _base, info, coarse = opt._spla_build_ritz_curvature_U(
        lambda X: A @ X,
        b,
        n,
        r_target=3,
        return_coarse=True,
        coarse_rank_cap_override=3,
    )

    assert info["accepted_recycle_sources_enabled"] is True
    assert opt.state["spla_ritz_seed_cols_by_source"]["accepted_step"] == 1
    assert "accepted_step" in opt.state["spla_recycle_sources"]
    assert coarse is not None
    assert int(coarse.Z.shape[1]) > 0


def test_recycled_coarse_basis_is_stored_in_parameter_coordinates():
    class _Dummy(SPLAMixin):
        def _linop_matmat(self, A_mv, Z):
            return A_mv(Z)

    dtype = torch.float64
    device = torch.device("cpu")
    n = 3
    total = 5
    A = torch.eye(n, dtype=dtype, device=device)
    b = torch.ones(n, dtype=dtype, device=device)
    Z_solve = torch.zeros(n, 1, dtype=dtype, device=device)
    Z_solve[0, 0] = 1.0
    coarse = CoarseSpace(
        Z=Z_solve,
        AZ=Z_solve.clone(),
        theta=torch.ones(1, dtype=dtype, device=device),
        source="collision_balancing",
    )

    opt = _Dummy()
    opt.state = {"iter": 0}
    opt.total_parameters = total
    opt._blocks_current = [(None, torch.tensor([2, 3, 4], dtype=torch.long, device=device))]
    opt._last_S_diag = torch.ones(total, dtype=dtype, device=device)
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4
    opt.spla_coarse_rank = 4

    opt._spla_stage_recycle_from_coarse(coarse)
    opt._spla_publish_accepted_recycle(None)

    assert opt.state["_spla_recycle_Z_space"] == "parameter"
    opt._blocks_current = [(None, torch.tensor([3, 2, 4], dtype=torch.long, device=device))]
    recycled = opt._spla_recycled_candidate_space(lambda X: A @ X, b, n)

    assert recycled is not None
    assert int(torch.argmax(recycled.Z[:, 0].abs()).item()) == 1


def test_global_parameter_directions_round_trip_through_active_solve_scaling():
    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    opt = _Dummy()
    opt.state = {"last_bucket_amap": torch.tensor([4, 1, 3], dtype=torch.long, device=device)}
    opt.total_parameters = 6
    opt._last_S_diag = torch.tensor([10.0, 2.0, 5.0, 4.0, 3.0, 7.0], dtype=dtype, device=device)
    opt.tiny = 1e-30

    Z_param = torch.zeros(6, 2, dtype=dtype, device=device)
    Z_param[4, 0] = 9.0
    Z_param[1, 1] = 8.0
    Z_param[3, :] = torch.tensor([4.0, 12.0], dtype=dtype, device=device)

    Z_solve = opt._spla_localize_and_scale_Z(Z_param, 3, Z_in_solve_space=False)
    expected_solve = Z_param.index_select(0, opt.state["last_bucket_amap"]) / opt._last_S_diag.index_select(
        0, opt.state["last_bucket_amap"]
    ).reshape(-1, 1)
    torch.testing.assert_close(Z_solve, expected_solve)

    Z_round_trip = opt._spla_solve_to_parameter_Z(Z_solve)
    expected_param = torch.zeros_like(Z_param)
    expected_param.index_copy_(0, opt.state["last_bucket_amap"], Z_param.index_select(0, opt.state["last_bucket_amap"]))
    torch.testing.assert_close(Z_round_trip, expected_param)


def test_recycled_parameter_modes_drop_when_active_map_no_longer_contains_them():
    class _Dummy(SPLAMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 3
    b = torch.ones(n, dtype=dtype, device=device)
    Z_param = torch.zeros(6, 1, dtype=dtype, device=device)
    Z_param[5, 0] = 1.0

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "last_bucket_amap": torch.tensor([1, 2, 3], dtype=torch.long, device=device),
        "_spla_recycle_Z": Z_param,
        "_spla_recycle_Z_space": "parameter",
        "_spla_recycle_n": 6,
        "_spla_recycle_total_parameters": 6,
    }
    opt.total_parameters = 6
    opt._last_S_diag = torch.ones(6, dtype=dtype, device=device)
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4

    recycled = opt._spla_recycled_candidate_space(lambda X: X, b, n)

    assert recycled is None
    assert opt.state["spla_recycle_stale_rank"] == 1
    assert opt.state["spla_recycle_incompatible"] is True
    assert opt.state["spla_recycle_quarantine_reason"] == "no_live_active_coordinates"


def test_recycled_projected_screen_recomputes_current_damping_release():
    class _Dummy(SPLAMixin):
        def _spla_streaming_product_context(self, *, n, dtype, device, enforce_row_cap=True):
            del enforce_row_cap
            return SPLAProductContext(
                n=n,
                dtype=dtype,
                device=device,
                lam=1.0,
                damping_diag=torch.ones(n, dtype=dtype, device=device),
                dense_rows=torch.zeros(1, n, dtype=dtype, device=device),
            )

    dtype = torch.float64
    device = torch.device("cpu")
    n = 4
    b = torch.ones(n, dtype=dtype, device=device)
    opt = _Dummy()
    opt.state = {
        "iter": 0,
        **_identity_block_metric_state(n, dtype=dtype, device=device),
        "_spla_recycle_Z": torch.eye(n, 1, dtype=dtype, device=device),
        "_spla_recycle_Z_space": "parameter",
        "_spla_recycle_n": n,
        "_spla_recycle_total_parameters": n,
    }
    opt.total_parameters = n
    opt._last_S_diag = torch.ones(n, dtype=dtype, device=device)
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4
    opt.spla_projected_screen_enable = True
    opt.spla_projected_release_enable = True
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_collision_rank_tol = 1e-12

    recycled = opt._spla_recycled_candidate_space(
        lambda _X: (_ for _ in ()).throw(AssertionError("recycled screen must not call full A")),
        b,
        n,
    )

    assert recycled is None
    assert opt.state["spla_recycled_projected_screen_used"] is True
    assert opt.state["spla_recycled_projected_provisional_rank"] == 0
    assert opt.state["spla_recycled_projected_r_tau_Z_lambda"] == 0
    assert opt.state["spla_recycle_quarantine_reason"] == "projected_screen_released_all_candidates"


def test_certified_controller_uses_recycled_parameter_mode_after_active_map_change():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 4
    total = 6
    active = torch.tensor([2, 3, 4, 5], dtype=torch.long, device=device)
    A = torch.diag(torch.tensor([25.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    b = torch.linspace(1.0, 2.0, n, dtype=dtype, device=device)
    Z_param = torch.zeros(total, 1, dtype=dtype, device=device)
    Z_param[2, 0] = 1.0

    opt = _Dummy()
    opt.state = {
        "iter": 0,
        "last_bucket_amap": active,
        **_identity_block_metric_state(n, dtype=dtype, device=device),
        "_spla_recycle_Z": Z_param,
        "_spla_recycle_Z_space": "parameter",
        "_spla_recycle_n": total,
        "_spla_recycle_total_parameters": total,
    }
    opt.total_parameters = total
    opt._last_S_diag = torch.ones(total, dtype=dtype, device=device)
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4
    opt.spla_certified_base_enable = False
    opt.spla_cost_model_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2
    opt.spla_projected_screen_enable = False
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-10
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_condition_max = 1e12
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: None

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=100,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_recycle_used"] is True
    assert opt.state["spla_recycle_sources"] == ("accepted_pcg",)
    assert opt.state["spla_recycled_input_rank"] == 1
    assert opt.state["spla_recycled_retained_rank"] == 1
    assert opt.state["spla_joint_projected_selected_source_counts"] == {"accepted_pcg": 1}


def test_certified_controller_recovers_recycled_space_by_joint_recertification():
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    device = torch.device("cpu")
    n = 8
    A = torch.diag(torch.tensor([25.0] + [1.0] * (n - 1), dtype=dtype, device=device))
    b = torch.linspace(1.0, 2.0, n, dtype=dtype, device=device)
    Z = torch.eye(n, 1, dtype=dtype, device=device)

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=device)}
    opt.state["_spla_recycled_coarse_space"] = CoarseSpace(
        Z=Z,
        AZ=A @ Z,
        theta=None,
        source="accepted_previous",
    )
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = True
    opt.spla_recycle_k = 4
    opt.spla_coarse_rank_cap = 4
    opt.spla_coarse_rank = 4
    opt.spla_coarse_condition_max = 1e12
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-10
    opt.spla_collision_rank_tol = 1e-12
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: None

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=100,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
    )

    rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
    assert rel < 1e-10
    assert opt.state["spla_recycled_input_rank"] == 1
    assert opt.state["spla_recycled_retained_rank"] == 1
    assert opt.state["spla_coarse_source"] == "unified_proposal_bank"


def test_provider_cache_collector_accepts_spla_atomic_hinges_protocol():
    class _Provider:
        def pre_block(self, block=None):
            self.block = block

        def build_cache(self, data):
            x, y, y_sigma = data
            return {"x": x, "y": y, "y_sigma": y_sigma}

        def spla_atomic_hinges(self, cache, context):
            del cache, context
            return [], {}

    class _ResidualModule:
        weight = 3.0

        def __init__(self, provider):
            self.providers = [provider]
            self.dataloader = [(torch.ones(2, 1, dtype=torch.float64),)]

        def get_data_batch(self, batch, device):
            del batch
            x = torch.ones(2, 1, dtype=torch.float64, device=device)
            y = torch.zeros(2, 1, dtype=torch.float64, device=device)
            return x, y, None

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {}
    opt.device = torch.device("cpu")
    opt.provider_offsets = {}
    opt.residual_modules = [_ResidualModule(_Provider())]

    provs, caches, weights = opt._spla_collect_provider_caches()

    assert len(provs) == 1
    assert len(caches) == 1
    assert weights == [3.0]
    assert opt.state["spla_provider_geometry_count"] == 1


def test_spla_provider_protocols_are_runtime_checkable():
    dtype = torch.float64
    device = torch.device("cpu")
    base = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=torch.arange(1, device=device),
    )

    class _PriorBase(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=dtype, device=device))
            self.device = device
            self.dtype = dtype

        def get_parameters(self):
            return [self.theta], [], [], []

    class _PriorProvider(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = _PriorBase()

        def parameters(self):
            return self.base_model.parameters()

        def num_parameters(self):
            return 3

    prior = PriorResidualProvider(
        _PriorProvider(),
        segment_maps={0: torch.tensor([0, 1, 2], dtype=torch.long, device=device)},
        alpha_getter=lambda _seg: 1.0,
        center_getter=lambda _seg: torch.zeros(3, dtype=dtype, device=device),
        scale_diag_getter=lambda _seg: torch.ones(3, dtype=dtype, device=device),
        active_segments_getter=lambda: [0],
    )

    assert isinstance(base, SPLAAtomicHingeProvider)
    assert isinstance(base, SPLAParameterBlockProvider)
    assert isinstance(base, SPLASolverBlockProvider)
    assert isinstance(base, SPLANormalMatmatProvider)
    assert isinstance(base, SPLASelectedNormalProvider)
    assert isinstance(base, SPLADiagJTJProvider)
    assert isinstance(base, SPLACacheSemanticsProvider)
    assert isinstance(base, SPLAResidualProductProvider)
    assert isinstance(prior, SPLADirectPriorCurvatureProvider)


def test_prior_residual_provider_dense_jacobian_rows():
    class _Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
            self.device = torch.device("cpu")
            self.dtype = torch.float64

        def get_parameters(self):
            return [self.theta], [], [], []

    class _Provider(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = _Base()

        def parameters(self):
            return self.base_model.parameters()

        def num_parameters(self):
            return 3

    provider = _Provider()
    prior = PriorResidualProvider(
        provider,
        segment_maps={0: torch.tensor([0, 2]), 1: torch.tensor([1])},
        alpha_getter=lambda seg: 4.0 if int(seg) == 0 else 1.0,
        center_getter=lambda seg: torch.zeros(2 if int(seg) == 0 else 1, dtype=torch.float64),
        scale_diag_getter=lambda seg: torch.tensor([1.0, 9.0], dtype=torch.float64) if int(seg) == 0 else torch.tensor([4.0], dtype=torch.float64),
        active_segments_getter=lambda: [0, 1],
    )
    cache = prior.build_cache(None)
    J = prior.dense_jacobian(cache)
    expected = torch.tensor(
        [
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 6.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(J, expected)


def test_patch_residual_provider_dense_jacobian_applies_operator_rows():
    class _Provider(torch.nn.Module):
        n_outputs = 1

        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))

        def parameters(self):
            return iter([self.theta])

        def num_parameters(self):
            return 2

        def build_cache(self, data, **_kw):
            x, y, y_sigma = data
            return {"x": x, "y": y, "y_sigma": y_sigma, "f": torch.zeros(x.shape[0], 1, dtype=x.dtype)}

        def residuals(self, cache, data, track_grad=False):
            return torch.zeros(cache["x"].shape[0], 1, dtype=cache["x"].dtype)

        def jacobian(self, cache, out_dim=None):
            del out_dim
            return torch.tensor(
                [
                    [[1.0, 0.0]],
                    [[0.0, 2.0]],
                ],
                dtype=cache["x"].dtype,
            )

    x = torch.zeros(2, 1, dtype=torch.float64)
    y = torch.zeros(2, 1, dtype=torch.float64)
    op = SparseRowOperator.from_rows([([0, 1], [1.0, -1.0])], num_cols=2, dtype=torch.float64)
    patch = PatchResidualProvider(
        _Provider(),
        operator=op,
        family="diff",
        full_data=(x, y, None),
        lambda_getter=lambda _family: 4.0,
    )
    cache = patch.build_cache(None)
    J = patch.dense_jacobian(cache)
    torch.testing.assert_close(J, torch.tensor([[2.0, -4.0]], dtype=torch.float64))


def test_dual_segmented_adaptor_atomic_hinges_include_inner_and_outer_layers():
    dtype = torch.float64
    device = torch.device("cpu")
    stage0 = SegmentedAdaptor(
        G_Model(Nout_size=2, Nx_size=1, num_segments=2, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=torch.arange(2, device=device),
    )
    stage1 = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=2, num_segments=2, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=torch.arange(2, device=device),
    )
    dual = DualSegmentedAdaptor(stage0, stage1)
    x = torch.randn(4, 1, dtype=dtype, device=device)
    y = torch.zeros(4, 1, dtype=dtype, device=device)
    seg = torch.arange(2, device=device)
    c0 = stage0.base_model.build_cache((x, torch.zeros(4, 2, dtype=dtype, device=device)), seg)
    c1 = stage1.base_model.build_cache((c0["f"], y), seg)
    cache = {"stage0": c0, "stage1": c1}
    descriptors, geometries = dual.spla_atomic_hinges(cache, {"provider_offset": 5, "stage_key": "dual0"})
    layers = {d.metadata.get("layer") for d in descriptors}
    assert layers == {"inner", "outer"}
    assert len(geometries) >= 3
    assert min(int(d.parameter_indices.min().item()) for d in descriptors if d.metadata.get("layer") == "inner") >= 5
    assert min(int(d.parameter_indices.min().item()) for d in descriptors if d.metadata.get("layer") == "outer") >= 5 + dual.P0


def test_dual_segmented_parameter_blocks_do_not_cross_stage_boundary():
    dtype = torch.float64
    device = torch.device("cpu")
    stage0 = SegmentedAdaptor(
        G_Model(Nout_size=2, Nx_size=1, num_segments=2, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=torch.arange(2, device=device),
    )
    stage1 = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=2, num_segments=2, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=torch.arange(2, device=device),
    )
    dual = DualSegmentedAdaptor(stage0, stage1)
    x = torch.randn(4, 1, dtype=dtype, device=device)
    y = torch.zeros(4, 1, dtype=dtype, device=device)
    c0 = stage0.base_model.build_cache((x, torch.zeros(4, 2, dtype=dtype, device=device)), torch.arange(2, device=device))
    c1 = stage1.base_model.build_cache((c0["f"], y), torch.arange(2, device=device))
    blocks = dual.spla_parameter_blocks({"stage0": c0, "stage1": c1}, {"provider_offset": 0})
    spans = []
    for block in blocks:
        idx = torch.as_tensor(block["indices"]).reshape(-1)
        spans.append((int(idx.min().item()), int(idx.max().item()) + 1))
    assert spans
    assert any(start >= dual.P0 for start, _stop in spans)
    assert all(not (start < dual.P0 < stop) for start, stop in spans)


def test_masked_provider_spla_hooks_preserve_nonprefix_global_indices():
    dtype = torch.float64
    device = torch.device("cpu")
    base = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=2, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=torch.arange(2, device=device),
    )
    x = torch.randn(5, 1, dtype=dtype, device=device)
    y = torch.zeros(5, 1, dtype=dtype, device=device)
    cache = base.base_model.build_cache((x, y), torch.arange(2, device=device))
    masked = MaskedProviderAdaptor(base, torch.tensor([3, 4, 5], dtype=torch.long, device=device))

    descriptors, _geometries = masked.spla_atomic_hinges(cache, {"provider_offset": 0})
    blocks = masked.spla_parameter_blocks(cache, {"provider_offset": 0})
    solver_blocks = masked.spla_solver_blocks(cache, {"provider_offset": 0})
    selected = torch.tensor([3, 4, 5], dtype=torch.long, device=device)
    H_masked = masked.spla_selected_normal(cache, selected, row_weight=torch.ones(5, dtype=dtype, device=device))
    H_base = base.spla_selected_normal(cache, selected, row_weight=torch.ones(5, dtype=dtype, device=device))
    sem = masked.spla_cache_semantics(cache)

    assert len(descriptors) == 1
    torch.testing.assert_close(descriptors[0].parameter_indices.cpu(), torch.tensor([3, 4, 5], dtype=torch.long))
    assert len(blocks) == 1
    torch.testing.assert_close(torch.as_tensor(blocks[0]["indices"]).cpu(), torch.tensor([3, 4, 5], dtype=torch.long))
    assert len(solver_blocks) == 1
    torch.testing.assert_close(torch.as_tensor(solver_blocks[0]["indices"]).cpu(), torch.tensor([3, 4, 5], dtype=torch.long))
    torch.testing.assert_close(H_masked, H_base, rtol=1e-12, atol=1e-12)
    assert sem["hooks"]["spla_selected_normal"] is True
    assert sem["mask_free_indices"] == (3, 4, 5)


def test_pde_segmented_spla_hooks_read_model_cache_pde_metadata():
    class _ZeroPDE(PDESegmentedAdaptor):
        def pde_residual(self, x, model_cache):
            return x.new_zeros(int(x.shape[0]), int(model_cache["O"]))

    dtype = torch.float64
    device = torch.device("cpu")
    model = G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1)
    pde = _ZeroPDE(model, n_collocation=2, dtype=dtype)
    x = torch.randn(4, 1, dtype=dtype, device=device)
    y = torch.zeros(4, 1, dtype=dtype, device=device)
    segments = torch.arange(1, device=device)
    mc_pde = model.build_cache((x, y), segments)
    cache = {"x": x, "model_cache_pde": mc_pde}

    descriptors, geometries = pde.spla_atomic_hinges(cache, {"provider_offset": 9})
    blocks = pde.spla_parameter_blocks(cache, {"provider_offset": 9})

    assert len(descriptors) == 1
    assert len(geometries) == 1
    torch.testing.assert_close(descriptors[0].parameter_indices.cpu(), torch.tensor([9, 10, 11], dtype=torch.long))
    torch.testing.assert_close(torch.as_tensor(blocks[0]["indices"]).cpu(), torch.tensor([9, 10, 11], dtype=torch.long))


def test_loss_and_concat_spla_hooks_preserve_provider_global_indices():
    dtype = torch.float64
    device = torch.device("cpu")
    x = torch.randn(5, 1, dtype=dtype, device=device)
    y = torch.zeros(5, 1, dtype=dtype, device=device)
    segments = torch.arange(1, device=device)

    loss_base = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=segments,
    )
    loss = LossAdaptor(loss_base, phi=lambda f, yy: yy - f, dphi_df=lambda f, _yy: torch.ones_like(f))
    loss_cache = loss_base.base_model.build_cache((x, y), segments)
    loss_cache["sample_weights"] = torch.ones_like(loss_cache["f"])
    loss_descs, _ = loss.spla_atomic_hinges(loss_cache, {"provider_offset": 5})
    loss_blocks = loss.spla_parameter_blocks(loss_cache, {"provider_offset": 5})
    torch.testing.assert_close(loss_descs[0].parameter_indices.cpu(), torch.tensor([5, 6, 7], dtype=torch.long))
    torch.testing.assert_close(torch.as_tensor(loss_blocks[0]["indices"]).cpu(), torch.tensor([5, 6, 7], dtype=torch.long))

    identity = IdentityAdaptor()
    main = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=segments,
    )
    concat = ConcatAdaptor([identity, main], param_leaf=1)
    id_cache = identity.build_cache((x, y))
    main_cache = main.base_model.build_cache((x, y), segments)
    concat_cache = {
        "x": x,
        "y": torch.zeros(5, 2, dtype=dtype, device=device),
        "f": torch.cat([id_cache["f"], main_cache["f"]], dim=1),
        "leaves": [id_cache, main_cache],
        "O_parts": [1, 1],
        "O_main": 1,
        "O": 2,
        "param_out_start": 1,
        "SegmentedModel": True,
        "S": 1,
        "Pseg": 3,
    }
    concat_descs, _ = concat.spla_atomic_hinges(concat_cache, {"provider_offset": 11})
    concat_blocks = concat.spla_parameter_blocks(concat_cache, {"provider_offset": 11})
    torch.testing.assert_close(concat_descs[0].parameter_indices.cpu(), torch.tensor([11, 12, 13], dtype=torch.long))
    torch.testing.assert_close(torch.as_tensor(concat_blocks[0]["indices"]).cpu(), torch.tensor([11, 12, 13], dtype=torch.long))
    assert concat_descs[0].metadata["wrapper"] == "ConcatAdaptor"
    assert concat_descs[0].metadata["output_offset"] == 1


def test_cat_and_sequential_spla_hooks_keep_stage_blocks_disjoint():
    dtype = torch.float64
    device = torch.device("cpu")
    x = torch.randn(5, 1, dtype=dtype, device=device)
    y1 = torch.zeros(5, 1, dtype=dtype, device=device)
    segments = torch.arange(1, device=device)

    left = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=segments,
    )
    right = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=segments,
    )
    cat = CatAdaptor([left, right])
    c0 = left.base_model.build_cache((x, y1), segments)
    c1 = right.base_model.build_cache((x, y1), segments)
    cat_cache = {
        "leaves": [c0, c1],
        "x": x,
        "y": torch.zeros(5, 2, dtype=dtype, device=device),
        "SegmentedModel": False,
        "S": 1,
        "Pseg": cat.num_parameters(),
        "O": 2,
        "f": torch.cat([c0["f"], c1["f"]], dim=1),
    }
    cat_descs, _ = cat.spla_atomic_hinges(cat_cache, {"provider_offset": 20})
    cat_blocks = cat.spla_parameter_blocks(cat_cache, {"provider_offset": 20})
    cat_mins = sorted(int(desc.parameter_indices.min().item()) for desc in cat_descs)
    assert cat_mins == [20, 23]
    for block in cat_blocks:
        idx = torch.as_tensor(block["indices"]).reshape(-1)
        start, stop = int(idx.min().item()), int(idx.max().item()) + 1
        assert not (start < 23 < stop)

    stage0 = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=segments,
    )
    stage1 = SegmentedAdaptor(
        G_Model(Nout_size=1, Nx_size=1, num_segments=1, model_scale=1.0, dtype=dtype, device=device, seg_width=1),
        segments=segments,
    )
    seq = SequentialAdaptor(stage0, stage1)
    s0 = stage0.base_model.build_cache((x, y1), segments)
    s1 = stage1.base_model.build_cache((s0["f"], y1), segments)
    seq_cache = {"stage_caches": [s0, s1]}
    seq_descs, _ = seq.spla_atomic_hinges(seq_cache, {"provider_offset": 30})
    seq_blocks = seq.spla_parameter_blocks(seq_cache, {"provider_offset": 30})
    assert sorted(int(desc.parameter_indices.min().item()) for desc in seq_descs) == [30, 33]
    assert {desc.metadata["stage"] for desc in seq_descs} == {0, 1}
    for block in seq_blocks:
        idx = torch.as_tensor(block["indices"]).reshape(-1)
        start, stop = int(idx.min().item()), int(idx.max().item()) + 1
        assert not (start < 33 < stop)


def test_segmented_adaptor_atomic_hinge_hook_indexes_width_and_output():
    dtype = torch.float64
    device = torch.device("cpu")
    model = G_Model(Nout_size=2, Nx_size=2, num_segments=3, model_scale=1.0, dtype=dtype, device=device, seg_width=2)
    adaptor = SegmentedAdaptor(model, segments=torch.arange(3, device=device))
    x = torch.randn(5, 2, dtype=dtype, device=device)
    y = torch.zeros(5, 2, dtype=dtype, device=device)
    cache = model.build_cache((x, y), torch.arange(3, device=device))
    descriptors, geometries = adaptor.spla_atomic_hinges(cache, {"provider_offset": 10, "stage_key": "stage0"})
    assert len(descriptors) == 2 * 3 * 2
    assert len(geometries) == 2
    # Output 1, segment 2, width 1 in provider-global OSTP plus offset.
    desc = next(d for d in descriptors if d.coordinate_key == ("output", 1) and d.segment_index == 2 and d.width_index == 1)
    pseg = 2 * (2 + 2)
    p_o = 3 * pseg
    seg_off = 10 + p_o + 2 * pseg
    expected = torch.tensor([seg_off + 1, seg_off + 2 + 1, seg_off + 4 + 1, seg_off + 4 + 2 + 1], dtype=torch.long)
    torch.testing.assert_close(desc.parameter_indices.cpu(), expected)
    assert desc.affine.numel() == 3


def test_projected_salvage_applies_verified_galerkin_correction():
    dtype = torch.float64
    A = torch.diag(torch.tensor([4.0, 9.0, 16.0], dtype=dtype))
    b = torch.tensor([4.0, 0.0, 0.0], dtype=dtype)
    Z = torch.eye(3, 1, dtype=dtype)
    coarse = CoarseSpace(Z=Z, AZ=A @ Z, theta=None, source="unit_salvage")

    class _AOp:
        def matvec(self, v):
            return A @ v

        def matmat(self, V):
            return A @ V

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-12
    opt.vtiny = 1e-30
    opt.spla_projected_salvage_enable = True
    opt.spla_projected_salvage_min_rel_decrease = 0.0

    salvage = opt._spla_try_projected_salvage(
        _AOp(),
        b,
        coarse,
        x_checkpoint=torch.zeros_like(b),
        rtol=1e-12,
        atol=0.0,
        max_rank=4,
        source="unit",
    )

    assert salvage is not None
    assert salvage.rank == 1
    assert torch.allclose(salvage.x, torch.tensor([1.0, 0.0, 0.0], dtype=dtype))
    assert salvage.residual_norm <= 1e-12
    assert opt.state["spla_projected_salvage_used"] is True
    assert opt.state["spla_projected_salvage_reason"] == "accepted"


def test_projected_salvage_rejects_non_spd_projected_gram():
    dtype = torch.float64
    A = torch.eye(2, dtype=dtype)
    b = torch.tensor([1.0, 0.0], dtype=dtype)
    Z = torch.eye(2, 1, dtype=dtype)
    coarse = CoarseSpace(Z=Z, AZ=-Z, theta=None, source="stale_bad_salvage")

    class _AOp:
        def matvec(self, v):
            return A @ v

        def matmat(self, V):
            return A @ V

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-12
    opt.vtiny = 1e-30
    opt.spla_projected_salvage_enable = True

    salvage = opt._spla_try_projected_salvage(
        _AOp(),
        b,
        coarse,
        x_checkpoint=torch.zeros_like(b),
        rtol=1e-12,
        atol=0.0,
        max_rank=4,
        source="unit_bad",
    )

    assert salvage is None
    assert opt.state["spla_projected_salvage_used"] is False
    assert opt.state["spla_projected_salvage_reason"] == "non_spd_projected_gram"


def test_projected_salvage_rejects_stale_generation_before_products():
    dtype = torch.float64
    b = torch.tensor([1.0, 0.0], dtype=dtype)
    Z = torch.eye(2, 1, dtype=dtype)
    coarse = CoarseSpace(
        Z=Z,
        AZ=Z.clone(),
        theta=None,
        source="stale_salvage",
        metadata={"projected_generation_token": "old-generation"},
    )

    class _AOp:
        def matvec(self, _v):
            raise AssertionError("stale salvage must not apply A")

        def matmat(self, _V):
            raise AssertionError("stale salvage must not apply A")

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {"naccept": 1}
    opt.total_parameters = 2
    opt.tiny = 1e-12
    opt.vtiny = 1e-30
    opt.spla_projected_salvage_enable = True

    salvage = opt._spla_try_projected_salvage(
        _AOp(),
        b,
        coarse,
        x_checkpoint=torch.zeros_like(b),
        rtol=1e-12,
        atol=0.0,
        max_rank=4,
        source="stale",
    )

    assert salvage is None
    assert opt.state["spla_projected_salvage_used"] is False
    assert opt.state["spla_projected_salvage_reason"] == "stale_generation"


def test_projected_salvage_rejects_fresh_residual_increase_from_stale_AZ():
    dtype = torch.float64
    A = torch.eye(2, dtype=dtype)
    b = torch.tensor([1.0, 0.0], dtype=dtype)
    Z = torch.eye(2, 1, dtype=dtype)
    coarse = CoarseSpace(Z=Z, AZ=0.1 * Z, theta=None, source="bad_AZ_salvage")

    class _AOp:
        def matvec(self, v):
            return A @ v

        def matmat(self, V):
            return A @ V

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-12
    opt.vtiny = 1e-30
    opt.spla_projected_salvage_enable = True
    opt.spla_projected_salvage_min_rel_decrease = 0.0

    salvage = opt._spla_try_projected_salvage(
        _AOp(),
        b,
        coarse,
        x_checkpoint=torch.zeros_like(b),
        rtol=1e-12,
        atol=0.0,
        max_rank=4,
        source="bad_AZ",
    )

    assert salvage is None
    assert opt.state["spla_projected_salvage_used"] is False
    assert opt.state["spla_projected_salvage_reason"] == "residual_increased"
    assert opt.state["spla_projected_salvage_residual_decrease"] < 0.0


def test_projected_salvage_updates_controller_checkpoint_before_route_selection():
    from nestynet.optimizer.predictive_lm.spla import _HardSchurBasePilot

    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 3
    A = torch.diag(torch.tensor([4.0, 9.0, 16.0], dtype=dtype))
    b = torch.tensor([4.0, 0.0, 0.0], dtype=dtype)
    Z = torch.eye(n, 1, dtype=dtype)
    coarse = CoarseSpace(
        Z=Z,
        AZ=A @ Z,
        theta=torch.tensor([4.0], dtype=dtype),
        source="ritz_curvature",
    )

    opt = _Dummy()
    opt.state = {"iter": 0, **_identity_block_metric_state(n, dtype=dtype, device=torch.device("cpu"))}
    opt.tiny = 1e-12
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_balance_enable = True
    opt.spla_unified_controller_enable = True
    opt.spla_optimistic_cheap_first_line_enable = True
    opt.spla_retry_on_stall = False
    opt.spla_flexible = False
    opt.spla_recycle_enable = False
    opt.spla_broad_ritz_proposal_enable = True
    opt.spla_certified_base_enable = False
    opt.spla_cost_model_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_projected_salvage_enable = True
    opt.spla_projected_salvage_min_rel_decrease = 0.0
    opt.spla_projected_salvage_rank_cap = 4
    opt.spla_coarse_rank_cap = 2
    opt.spla_coarse_rank = 2

    def fake_broad_ritz(_A_mv, _b, _n, *, provs, caches, rank_cap):
        del provs, caches, rank_cap
        opt.state["_spla_broad_ritz_last_coarse_space"] = coarse
        return SPLACandidateSpace(
            Z=Z,
            source="broad_ritz_recycle_candidate",
            column_metadata=({"source_kind": "broad_ritz_recycle"},),
        )

    captured = {}

    def fake_route_selection(*_args, base_pilot=None, x0=None, **_kwargs):
        captured["base_pilot_x"] = base_pilot.x.detach().clone()
        captured["x0"] = x0.detach().clone()
        return base_pilot.x, (0, [])

    opt._spla_broad_ritz_candidate_space = fake_broad_ritz
    opt._spla_make_balancing_precond = lambda *_args, **_kwargs: (lambda X: X)
    opt._spla_run_optimistic_route_selection = fake_route_selection
    opt._spla_build_collision_coarse_space = lambda *args, **kwargs: None

    base_pilot = _HardSchurBasePilot(
        x=torch.zeros(n, dtype=dtype),
        iterations=2,
        residual_norm=float(torch.linalg.vector_norm(b).item()),
        initial_residual_norm=float(torch.linalg.vector_norm(b).item()),
        target_norm=1e-12,
        estimated_total_iterations=10,
        converged=False,
        elapsed_ms=0.0,
    )

    x, (_its, _res) = opt._spla_certified_balancing_solve(
        lambda X: A @ X,
        b,
        n=n,
        x0=None,
        rtol_true=1e-12,
        atol=0.0,
        minit=1,
        maxit_eff=100,
        track=True,
        verbose=False,
        provs=[],
        caches=[],
        base_M_inv=lambda X: X,
        eta_base_score=None,
        base_pilot=base_pilot,
    )

    expected = torch.tensor([1.0, 0.0, 0.0], dtype=dtype)
    torch.testing.assert_close(x, expected)
    torch.testing.assert_close(captured["base_pilot_x"], expected)
    torch.testing.assert_close(captured["x0"], expected)
    assert opt.state["spla_projected_salvage_used"] is True
    assert opt.state["spla_projected_salvage_checkpoint_updated"] is True


def test_heuristic_optimistic_continuation_uses_legacy_eta_budget():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 12
    vals = torch.logspace(0.0, 6.0, n, dtype=dtype)
    A = torch.diag(vals)
    b = torch.ones(n, dtype=dtype)

    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_flexible = False
    opt.spla_optimistic_watchdog_enable = False
    opt.spla_optimistic_legacy_budget_enable = True
    opt.spla_optimistic_inexact_forcing_enable = True
    opt.spla_optimistic_inexact_rtol = 1.0
    opt.spla_eta_maxit_safety = 1.0

    raw_maxit = 200
    eta_score = 0.01
    budget = opt._spla_pcg_maxit_from_eta(eta_score, raw_maxit, 0.1, 0)
    assert budget < raw_maxit

    out = opt._spla_continue_optimistic_with_watchdog(
        lambda X: A @ X,
        b,
        n=n,
        optimistic_precond=lambda X: X,
        base_precond=lambda X: X,
        base_pilot=None,
        base_probe=None,
        x_start=torch.zeros_like(b),
        already_iterations=0,
        rtol=0.1,
        atol=0.0,
        maxit_eff=raw_maxit,
        track=True,
        verbose=False,
        optimistic_route="optimistic_ritz_recycle_balancing",
        optimistic_certified=False,
        optimistic_branch="optimistic_ritz_recycle_balancing",
        selected_reason="unit_budget",
        actual_base_hist=0,
        base_est=0,
        trustworthy_base_easy=False,
        eta_score=eta_score,
    )

    _x, (its, _res) = out
    assert int(its.item()) <= int(budget)
    assert opt.state["spla_optimistic_budget_truncated"] is True
    assert opt.state["spla_optimistic_budget_cap"] == int(budget)
    assert opt.state["spla_optimistic_inexact_forcing_enable"] is True


def test_optimistic_internal_residual_requirement_resumes_with_base_pcg():
    class _Dummy(SPLAMixin, LinearAlgebraMixin):
        pass

    dtype = torch.float64
    n = 5
    A = torch.eye(n, dtype=dtype)
    b = torch.ones(n, dtype=dtype)

    opt = _Dummy()
    opt.state = {}
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_flexible = False

    out = opt._spla_continue_pcg_from_checkpoint(
        lambda X: A @ X,
        b,
        precond=lambda X: X,
        n=n,
        x_start=torch.zeros_like(b),
        already_iterations=0,
        rtol=1e-12,
        atol=0.0,
        maxit_eff=0,
        branch="optimistic_ritz_recycle_balancing",
        route="optimistic_ritz_recycle_balancing",
        certified=False,
        reason="unit_budget",
        track=True,
        verbose=False,
        requested_rtol=1e-12,
        internal_rtol_eff=0.1,
        inexact_lm_forcing=True,
        require_internal_residual=True,
        internal_residual_fallback_precond=lambda X: X,
        internal_residual_fallback_maxit_eff=2,
        internal_residual_fallback_branch="optimistic_internal_residual_base_fallback",
        internal_residual_fallback_route="optimistic_internal_residual_base_pcg",
        internal_residual_fallback_reason="unit_internal_required",
    )

    x, (its, _res) = out
    assert torch.allclose(x, b)
    assert int(its.item()) > 0
    assert opt.state["spla_optimistic_internal_residual_fallback_used"] is True
    assert opt.state["spla_optimistic_internal_residual_fallback_iterations"] > 0
    assert opt.state["spla_final_pass_internal_tolerance"] is True
    assert opt.state["spla_solve_status"] in {"final_residual_certified", "inexact_lm_forcing_accepted"}
    assert opt.state["spla_route_label"] == "optimistic_internal_residual_base_pcg"


def test_default_theta_mode_proposals_detect_pairs_among_background_hinges():
    """Regression: with the LMConfig defaults (proposal_enable=True,
    theta_target=0.5, proposal_radius_guard=0), unbounded top-k proposal
    edges used to let greedy complete linkage swallow genuine
    coincident/opposed pairs into sprawling background clusters that the
    theta threshold then rejected, yielding zero candidate columns.  The
    proposal graph must stay within the collision radius."""
    dtype = torch.float64
    torch.manual_seed(0)
    n_rows, nx = 400, 2
    x = torch.randn(n_rows, nx, dtype=dtype)
    x_aug = torch.cat([torch.ones(n_rows, 1, dtype=dtype), x], dim=1)
    w_rows = torch.rand(n_rows, dtype=dtype) + 0.1
    w_rows = w_rows / w_rows.sum()
    g_x = x_aug.T @ (w_rows.reshape(-1, 1) * x_aug)
    g_x = 0.5 * (g_x + g_x.T)
    ck = ("stage", "output", 0, "std")
    geom = HingeChannelGeometry(
        channel_key=ck,
        design_metric=g_x,
        row_weights=w_rows,
        metadata={"design_rows": x_aug, "row_weights": w_rows},
    )

    hinges = []
    offset = 0

    def _make(key, amp, aff):
        nonlocal offset
        hinges.append(
            AtomicHingeDescriptor(
                key=key,
                channel_key=ck,
                stage_key="stage",
                coordinate_key=("output", 0),
                segment_index=key,
                width_index=0,
                parameter_indices=torch.arange(offset, offset + 4, dtype=torch.long),
                amplitude=torch.tensor(float(amp), dtype=dtype),
                affine=aff.clone(),
                active=True,
                block_key=("blk", key),
            )
        )
        offset += 4

    gen = torch.Generator().manual_seed(7)
    for k in range(30):
        _make(k, 1.0 + 0.1 * k, torch.randn(3, generator=gen, dtype=dtype) * 2.0)
    w_opp = torch.tensor([0.4, -1.1, 0.8], dtype=dtype)
    _make(100, 1.3, w_opp)
    _make(101, -0.7, -w_opp)
    w_co = torch.tensor([-0.9, 0.6, 1.4], dtype=dtype)
    _make(200, 0.8, w_co)
    _make(201, 0.5, w_co + 1e-9 * torch.tensor([1.0, 1.0, -1.0], dtype=dtype))

    diag: dict[str, object] = {}
    clusters, mirrors = detect_collision_clusters(
        hinges,
        {ck: geom},
        radius=1e-6,
        opposed_enable=True,
        theta_target=0.5,
        proposal_enable=True,
        proposal_topk=8,
        proposal_budget=4096,
        proposal_exact_nmax=256,
        proposal_projection_count=4,
        proposal_projection_window=16,
        proposal_radius_guard=0.0,
        diagnostics=diag,
    )
    coincident_members = [set(c.members) for c in clusters if c.kind == "coincident"]
    assert {200, 201} in coincident_members, (coincident_members, diag)
    mirror_members = [set(a.members) | set(b.members) for a, b in mirrors]
    assert {100, 101} in mirror_members, (mirror_members, diag)

    candidates = build_collision_candidates(
        hinges, clusters, mirrors, n_parameters=offset, exact_duplicate_policy="prune"
    )
    assert any(c.source_kind.startswith("coincident") for c in candidates.columns), diag
