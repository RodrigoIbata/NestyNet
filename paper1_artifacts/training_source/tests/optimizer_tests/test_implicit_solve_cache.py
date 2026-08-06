# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Tests for ImplicitSolveCache in nestynet_extras.root_utils.

These tests verify that:
1. solve() correctly computes (∂F/∂z)^{-1} @ rhs
2. solve_T() correctly computes (∂F/∂z)^{-T} @ rhs
3. Both methods handle batched and unbatched inputs
4. Both methods handle single vectors and multi-column matrices
5. to_dense() correctly reconstructs the full inverse
"""

import pytest
import torch

from nestynet_extras.root_utils import (
    construct_identity_matrix,
    make_implicit_solve_cache,
    udl_inv_decomposition_3D_optimized,
)


@pytest.fixture
def dtype():
    return torch.float64


@pytest.fixture
def device():
    return torch.device('cpu')


@pytest.fixture
def random_3x3_matrix(dtype, device):
    """Generate a random invertible 3x3 matrix."""
    torch.manual_seed(42)
    A = torch.randn(3, 3, dtype=dtype, device=device)
    # Make it diagonally dominant to ensure invertibility
    A = A + 3.0 * torch.eye(3, dtype=dtype, device=device)
    return A


@pytest.fixture
def random_batched_3x3_matrix(dtype, device):
    """Generate a batch of random invertible 3x3 matrices."""
    torch.manual_seed(42)
    B = 10
    A = torch.randn(B, 3, 3, dtype=dtype, device=device)
    # Make diagonally dominant
    I = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(B, -1, -1)
    A = A + 3.0 * I
    return A


class TestImplicitSolveCacheUnbatched:
    """Tests for unbatched (single matrix) case."""

    def test_solve_vector(self, random_3x3_matrix, dtype, device):
        """Test solve() with a single vector rhs."""
        A = random_3x3_matrix
        I = torch.eye(3, dtype=dtype, device=device)

        # Get UDL factorization
        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        # Test solve
        rhs = torch.randn(3, dtype=dtype, device=device)
        result = cache.solve(rhs)

        # Compare with direct matrix solve
        A_inv = torch.linalg.inv(A)
        expected = A_inv @ rhs

        assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)

    def test_solve_T_vector(self, random_3x3_matrix, dtype, device):
        """Test solve_T() with a single vector rhs."""
        A = random_3x3_matrix
        I = torch.eye(3, dtype=dtype, device=device)

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        rhs = torch.randn(3, dtype=dtype, device=device)
        result = cache.solve_T(rhs)

        # Compare with direct transpose solve
        A_inv_T = torch.linalg.inv(A).T
        expected = A_inv_T @ rhs

        assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)

    def test_to_dense(self, random_3x3_matrix, dtype, device):
        """Test to_dense() reconstructs the inverse correctly."""
        A = random_3x3_matrix
        I = torch.eye(3, dtype=dtype, device=device)

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        dense = cache.to_dense()
        expected = torch.linalg.inv(A)

        assert torch.allclose(dense, expected, atol=1e-10, rtol=1e-10)


class TestImplicitSolveCacheBatched:
    """Tests for batched case."""

    def test_solve_batched_vectors(self, random_batched_3x3_matrix, dtype, device):
        """Test solve() with batched vector rhs [B, 3]."""
        A = random_batched_3x3_matrix
        B = A.shape[0]
        I = construct_identity_matrix(A[:, 0, :])  # [B, 3, 3]

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        rhs = torch.randn(B, 3, dtype=dtype, device=device)
        result = cache.solve(rhs)

        # Compare with batched direct solve
        A_inv = torch.linalg.inv(A)
        expected = torch.einsum('bij,bj->bi', A_inv, rhs)

        assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)

    def test_solve_batched_matrices(self, random_batched_3x3_matrix, dtype, device):
        """Test solve() with batched matrix rhs [B, 3, K]."""
        A = random_batched_3x3_matrix
        B = A.shape[0]
        K = 5  # number of columns
        I = construct_identity_matrix(A[:, 0, :])

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        rhs = torch.randn(B, 3, K, dtype=dtype, device=device)
        result = cache.solve(rhs)

        # Compare with batched direct solve
        A_inv = torch.linalg.inv(A)
        expected = torch.einsum('bij,bjk->bik', A_inv, rhs)

        assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)

    def test_solve_T_batched_vectors(self, random_batched_3x3_matrix, dtype, device):
        """Test solve_T() with batched vector rhs [B, 3]."""
        A = random_batched_3x3_matrix
        B = A.shape[0]
        I = construct_identity_matrix(A[:, 0, :])

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        rhs = torch.randn(B, 3, dtype=dtype, device=device)
        result = cache.solve_T(rhs)

        # Compare with batched transpose solve
        A_inv_T = torch.linalg.inv(A).transpose(-1, -2)
        expected = torch.einsum('bij,bj->bi', A_inv_T, rhs)

        assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)

    def test_solve_T_batched_matrices(self, random_batched_3x3_matrix, dtype, device):
        """Test solve_T() with batched matrix rhs [B, 3, K]."""
        A = random_batched_3x3_matrix
        B = A.shape[0]
        K = 5
        I = construct_identity_matrix(A[:, 0, :])

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        rhs = torch.randn(B, 3, K, dtype=dtype, device=device)
        result = cache.solve_T(rhs)

        # Compare with batched transpose solve
        A_inv_T = torch.linalg.inv(A).transpose(-1, -2)
        expected = torch.einsum('bij,bjk->bik', A_inv_T, rhs)

        assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)

    def test_to_dense_batched(self, random_batched_3x3_matrix, dtype, device):
        """Test to_dense() with batched matrices."""
        A = random_batched_3x3_matrix
        I = construct_identity_matrix(A[:, 0, :])

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        dense = cache.to_dense()
        expected = torch.linalg.inv(A)

        assert torch.allclose(dense, expected, atol=1e-10, rtol=1e-10)


class TestImplicitSolveCacheProperties:
    """Tests for cache properties."""

    def test_shape_unbatched(self, random_3x3_matrix, dtype, device):
        A = random_3x3_matrix
        I = torch.eye(3, dtype=dtype, device=device)

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        assert cache.shape == (3, 3)
        assert cache.n == 3
        assert cache.batch_size is None

    def test_shape_batched(self, random_batched_3x3_matrix, dtype, device):
        A = random_batched_3x3_matrix
        B = A.shape[0]
        I = construct_identity_matrix(A[:, 0, :])

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        assert cache.shape == (B, 3, 3)
        assert cache.n == 3
        assert cache.batch_size == B


class TestImplicitSolveCacheEdgeCases:
    """Tests for edge cases and error handling."""

    def test_invalid_rhs_shape(self, random_3x3_matrix, dtype, device):
        """Test that invalid rhs shapes raise appropriate errors."""
        A = random_3x3_matrix
        I = torch.eye(3, dtype=dtype, device=device)

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        # 4D tensor should fail
        rhs_4d = torch.randn(2, 3, 3, 3, dtype=dtype, device=device)
        with pytest.raises(ValueError, match="rhs must be"):
            cache.solve(rhs_4d)

        with pytest.raises(ValueError, match="rhs must be"):
            cache.solve_T(rhs_4d)

    def test_solve_transpose_identity(self, random_3x3_matrix, dtype, device):
        """Test that solve(A^T @ x) == solve_T(x)^T for symmetric properties."""
        A = random_3x3_matrix
        I = torch.eye(3, dtype=dtype, device=device)

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        # For a vector x, A^{-T} x should equal (A^{-1})^T x
        x = torch.randn(3, dtype=dtype, device=device)

        # Two ways to compute the same thing
        result1 = cache.solve_T(x)
        result2 = cache.to_dense().T @ x

        assert torch.allclose(result1, result2, atol=1e-10, rtol=1e-10)


class TestImplicitSolveCacheIntegration:
    """Integration tests showing typical usage patterns."""

    def test_implicit_differentiation_pattern(self, random_batched_3x3_matrix, dtype, device):
        """
        Test the pattern used in implicit differentiation:

        For F(z; θ) = 0, the implicit derivative is:
            dz/dθ = -solve(dF/dθ)
            (dz/dθ)^T = -(dF/dθ)^T @ solve_T(I)
        """
        A = random_batched_3x3_matrix  # This represents ∂F/∂z
        B = A.shape[0]
        I = construct_identity_matrix(A[:, 0, :])

        U_inv, D_inv, L_inv = udl_inv_decomposition_3D_optimized(A, I)
        cache = make_implicit_solve_cache(U_inv, D_inv, L_inv)

        # Simulate ∂F/∂θ (a batched matrix)
        P = 7  # number of parameters
        dF_dtheta = torch.randn(B, 3, P, dtype=dtype, device=device)

        # Compute implicit JVP: dz/dθ @ v = -solve(dF/dθ @ v)
        v = torch.randn(P, dtype=dtype, device=device)
        dF_dtheta_v = torch.einsum('bnp,p->bn', dF_dtheta, v)
        dz_v = -cache.solve(dF_dtheta_v)

        # Verify against direct computation
        A_inv = torch.linalg.inv(A)
        expected_dz_v = -torch.einsum('bij,bj->bi', A_inv, dF_dtheta_v)

        assert torch.allclose(dz_v, expected_dz_v, atol=1e-10, rtol=1e-10)

        # Compute implicit VJP: (dz/dθ)^T @ w = -(dF/dθ)^T @ solve_T(w)
        w = torch.randn(B, 3, dtype=dtype, device=device)
        lambda_w = cache.solve_T(w)  # [B, 3]
        vjp = -torch.einsum('bnp,bn->p', dF_dtheta, lambda_w)

        # Verify against direct computation
        A_inv_T = A_inv.transpose(-1, -2)
        expected_lambda = torch.einsum('bij,bj->bi', A_inv_T, w)
        expected_vjp = -torch.einsum('bnp,bn->p', dF_dtheta, expected_lambda)

        assert torch.allclose(vjp, expected_vjp, atol=1e-10, rtol=1e-10)
