# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Dense complex oracles for the small SPLA support modules."""

import torch

from nestynet.optimizer.predictive_lm.spla_geometry import (
    _pairwise_distances,
    _radius_neighbor_sets,
)
from nestynet.optimizer.predictive_lm.spla_math import compute_overlap_diagnostics
from nestynet.optimizer.predictive_lm.spla_preconditioners import (
    balancing_diagnostics,
    build_fixed_balancing_preconditioner,
)


def test_complex_overlap_certificate_matches_a_dense_whitened_oracle():
    generator = torch.Generator().manual_seed(101)
    jacobian = torch.randn(9, 4, dtype=torch.complex128, generator=generator)
    blocks = (torch.tensor([0, 2]), torch.tensor([1, 3]))
    damping = torch.tensor([0.7, 1.1, 0.9, 1.4], dtype=torch.float64)
    lam = 0.3

    diagnostics = compute_overlap_diagnostics(
        jacobian,
        blocks,
        damping_diag=damping,
        lam=lam,
        row_batch_size=3,
    )

    normal = jacobian.mH @ jacobian + lam * torch.diag(damping).to(jacobian)
    block_cholesky = torch.zeros_like(normal)
    for indices in blocks:
        block = normal.index_select(0, indices).index_select(1, indices)
        block_cholesky[indices[:, None], indices[None, :]] = torch.linalg.cholesky(block)
    inverse_cholesky = torch.linalg.solve_triangular(
        block_cholesky,
        torch.eye(4, dtype=jacobian.dtype),
        upper=False,
    )
    whitened = inverse_cholesky @ normal @ inverse_cholesky.mH
    whitened = 0.5 * (whitened + whitened.mH)
    eigenvalues = torch.linalg.eigvalsh(whitened)
    defect = torch.linalg.matrix_norm(
        whitened - torch.eye(4, dtype=jacobian.dtype),
        ord=2,
    )

    assert diagnostics.certified
    torch.testing.assert_close(
        torch.tensor(diagnostics.defect_exact), defect, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        torch.tensor(diagnostics.eig_min_exact), eigenvalues.min(), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        torch.tensor(diagnostics.eig_max_exact), eigenvalues.max(), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(diagnostics.gamma_lev, diagnostics.gamma_lev.mT)


def test_complex_balancing_inverse_matches_the_explicit_hermitian_formula():
    generator = torch.Generator().manual_seed(102)
    raw = torch.randn(7, 7, dtype=torch.complex128, generator=generator)
    normal = raw.mH @ raw + torch.eye(7, dtype=torch.complex128)
    basis, _ = torch.linalg.qr(
        torch.randn(7, 2, dtype=torch.complex128, generator=generator),
        mode="reduced",
    )
    base_inverse = torch.diag(torch.linspace(0.5, 1.2, 7)).to(normal)
    preconditioner = build_fixed_balancing_preconditioner(
        base_inverse,
        normal,
        basis,
    )

    coarse = basis.mH @ normal @ basis
    coarse_projection = torch.linalg.solve(coarse, basis.mH)
    projector = torch.eye(7, dtype=normal.dtype) - normal @ basis @ coarse_projection
    expected = (
        projector.mH @ base_inverse @ projector
        + basis @ coarse_projection
    )
    actual = preconditioner.matvec(torch.eye(7, dtype=normal.dtype))
    diagnostics = balancing_diagnostics(preconditioner, normal)

    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(actual, actual.mH, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(actual @ normal @ basis, basis, rtol=1e-10, atol=1e-10)
    assert diagnostics.symmetry_relerr < 1e-11
    assert diagnostics.coarse_exactness_relerr < 1e-11


def test_complex_collision_geometry_matches_euclidean_norms_of_complex_rows():
    points = torch.tensor(
        [
            [0.1 + 0.2j, -0.3 + 0.4j],
            [0.15 + 0.18j, -0.28 + 0.42j],
            [1.0 - 0.5j, 0.7 + 0.1j],
            [-0.4 + 0.9j, 0.2 - 0.8j],
        ],
        dtype=torch.complex128,
    )
    expected = (
        (points[:, None, :] - points[None, :, :]).abs().square().sum(dim=-1)
    ).sqrt()
    expected.fill_diagonal_(0.0)

    distances = _pairwise_distances(points)
    neighbors, info = _radius_neighbor_sets(points, radius=0.1)
    expected_neighbors = [
        {
            int(j)
            for j in range(points.shape[0])
            if i != j and float(expected[i, j]) <= 0.1
        }
        for i in range(points.shape[0])
    ]

    torch.testing.assert_close(distances, expected)
    assert neighbors == expected_neighbors
    assert info["method"] == "grid_radius"
