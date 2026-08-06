# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Unit tests for SPLA (Segment-Native Preconditioning Linear Algebra).

These tests verify implementation properties of the SPLA preconditioners:
- Woodbury identity for preconditioners
- Gate-participation heuristic rho_gate
- Toy Gram decompositions used by older policy tests
- Balancing and legacy projected-deflation solver correctness
"""

import math

import pytest
import torch

from nestynet.default_setup import initialize_environment

# Initialize environment once
initialize_environment(42)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def device():
    return torch.device("cpu")


@pytest.fixture(scope="module")
def dtype():
    return torch.float64


@pytest.fixture
def rng():
    return torch.Generator().manual_seed(12345)


# =============================================================================
# Tests for _WoodburyPrecond
# =============================================================================

class TestWoodburyPrecond:
    """Test the Woodbury identity implementation: (B + UU^T)^{-1}."""

    def test_woodbury_diagonal_base_identity(self, device, dtype, rng):
        """
        Verify that _WoodburyPrecond correctly computes (D + UU^T)^{-1} v
        where D is diagonal.
        """
        from nestynet.optimizer.predictive_lm.spla import _WoodburyPrecond

        n, r = 50, 5
        # Positive diagonal
        d = torch.rand(n, dtype=dtype, device=device, generator=rng) + 0.1
        U = torch.randn(n, r, dtype=dtype, device=device, generator=rng)

        # Build M = D + UU^T explicitly
        D = torch.diag(d)
        M_explicit = D + U @ U.T

        # Build Woodbury preconditioner with D^{-1} as base
        d_inv = 1.0 / d
        # Compute L = cholesky(I + U^T D^{-1} U)
        G = torch.eye(r, dtype=dtype, device=device) + U.T @ (d_inv.unsqueeze(1) * U)
        L = torch.linalg.cholesky(G)
        precond = _WoodburyPrecond(d_inv, U, L)

        # Test on random vector
        v = torch.randn(n, dtype=dtype, device=device, generator=rng)

        # Ground truth: M^{-1} v
        M_inv_v_true = torch.linalg.solve(M_explicit, v)

        # Woodbury result
        M_inv_v_wood = precond.mv(v)

        torch.testing.assert_close(M_inv_v_wood, M_inv_v_true, rtol=1e-10, atol=1e-12)

    def test_woodbury_dense_base_identity(self, device, dtype, rng):
        """
        Verify Woodbury with a dense SPD base B^{-1}.
        """
        from nestynet.optimizer.predictive_lm.spla import _WoodburyPrecond

        n, r = 30, 4
        # Create SPD matrix B
        A = torch.randn(n, n, dtype=dtype, device=device, generator=rng)
        B = A @ A.T + 0.1 * torch.eye(n, dtype=dtype, device=device)
        B_inv = torch.linalg.inv(B)

        U = torch.randn(n, r, dtype=dtype, device=device, generator=rng)

        # M = B + UU^T
        M_explicit = B + U @ U.T

        # Build Woodbury with B^{-1}
        G = torch.eye(r, dtype=dtype, device=device) + U.T @ B_inv @ U
        L = torch.linalg.cholesky(G)
        precond = _WoodburyPrecond(B_inv, U, L)

        v = torch.randn(n, dtype=dtype, device=device, generator=rng)
        M_inv_v_true = torch.linalg.solve(M_explicit, v)
        M_inv_v_wood = precond.mv(v)

        torch.testing.assert_close(M_inv_v_wood, M_inv_v_true, rtol=1e-9, atol=1e-11)

    def test_woodbury_callable_base(self, device, dtype, rng):
        """
        Verify Woodbury with a callable B^{-1}.
        """
        from nestynet.optimizer.predictive_lm.spla import _WoodburyPrecond

        n, r = 40, 3
        d = torch.rand(n, dtype=dtype, device=device, generator=rng) + 0.1
        d_inv = 1.0 / d

        # Callable that applies D^{-1}
        def Binv_callable(X):
            if X.dim() == 1:
                return d_inv * X
            return d_inv.unsqueeze(1) * X

        U = torch.randn(n, r, dtype=dtype, device=device, generator=rng)

        # Build M explicitly
        D = torch.diag(d)
        M_explicit = D + U @ U.T

        # Build Woodbury
        G = torch.eye(r, dtype=dtype, device=device) + U.T @ (d_inv.unsqueeze(1) * U)
        L = torch.linalg.cholesky(G)
        precond = _WoodburyPrecond(Binv_callable, U, L)

        v = torch.randn(n, dtype=dtype, device=device, generator=rng)
        M_inv_v_true = torch.linalg.solve(M_explicit, v)
        M_inv_v_wood = precond.mv(v)

        torch.testing.assert_close(M_inv_v_wood, M_inv_v_true, rtol=1e-10, atol=1e-12)

    def test_woodbury_batch_vectors(self, device, dtype, rng):
        """
        Test Woodbury preconditioner on a batch of vectors (n, k) input.
        """
        from nestynet.optimizer.predictive_lm.spla import _WoodburyPrecond

        n, r, k = 25, 4, 3
        d = torch.rand(n, dtype=dtype, device=device, generator=rng) + 0.1
        d_inv = 1.0 / d
        U = torch.randn(n, r, dtype=dtype, device=device, generator=rng)

        D = torch.diag(d)
        M_explicit = D + U @ U.T

        G = torch.eye(r, dtype=dtype, device=device) + U.T @ (d_inv.unsqueeze(1) * U)
        L = torch.linalg.cholesky(G)
        precond = _WoodburyPrecond(d_inv, U, L)

        # Batch of vectors
        V = torch.randn(n, k, dtype=dtype, device=device, generator=rng)

        M_inv_V_true = torch.linalg.solve(M_explicit, V)
        M_inv_V_wood = precond.mv(V)

        torch.testing.assert_close(M_inv_V_wood, M_inv_V_true, rtol=1e-10, atol=1e-12)

    def test_woodbury_complex_diagonal_base_identity(self, device, rng):
        """
        Complex Hermitian Woodbury should compute (D + U U^H)^{-1} v.
        """
        from nestynet.optimizer.predictive_lm.spla import _WoodburyPrecond

        dtype_c = torch.complex128
        dtype_r = torch.float64
        n, r = 32, 4
        d = torch.rand(n, dtype=dtype_r, device=device, generator=rng) + 0.5
        d_inv = 1.0 / d
        U = (
            torch.randn(n, r, dtype=dtype_r, device=device, generator=rng)
            + 1j * torch.randn(n, r, dtype=dtype_r, device=device, generator=rng)
        ).to(dtype_c) / math.sqrt(2.0)

        M_explicit = torch.diag(d).to(dtype_c) + U @ U.mH
        G = torch.eye(r, dtype=dtype_c, device=device) + U.mH @ (d_inv.to(dtype_c).view(-1, 1) * U)
        L = torch.linalg.cholesky(G)
        precond = _WoodburyPrecond(d_inv, U, L)

        v = (
            torch.randn(n, dtype=dtype_r, device=device, generator=rng)
            + 1j * torch.randn(n, dtype=dtype_r, device=device, generator=rng)
        ).to(dtype_c) / math.sqrt(2.0)

        M_inv_v_true = torch.linalg.solve(M_explicit, v)
        M_inv_v_wood = precond.mv(v)

        torch.testing.assert_close(M_inv_v_wood, M_inv_v_true, rtol=1e-10, atol=1e-12)
        q_true = torch.vdot(v, M_inv_v_true).real
        q_wood = torch.vdot(v, M_inv_v_wood).real
        torch.testing.assert_close(q_wood, q_true, rtol=1e-10, atol=1e-12)


# =============================================================================
# Tests for a synthetic Gram decomposition identity
# =============================================================================

class TestGramDecomposition:
    """
    Verify the synthetic identity u^T J^T J u = u^T G u + u^T E u
    where G = Σ_s K_s^T D_s^2 K_s and E = Σ_{s≠t} K_s^T D_s D_t K_t.
    """

    def test_gram_decomposition_synthetic(self, device, dtype, rng):
        """
        For a synthetic segmented Jacobian J = Σ_s D_s K_s,
        verify that J^T J = G + E.
        """
        m, n, S = 20, 15, 4  # m outputs, n parameters, S segments

        # Create segment Jacobians: D_s K_s
        Ks = [torch.randn(m, n, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        # Gate activations: d_s = a_s * g_s, as diagonal
        ds = [torch.rand(m, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        Ds = [torch.diag(d) for d in ds]

        # Full Jacobian: J = Σ_s D_s K_s
        J = sum(D @ K for D, K in zip(Ds, Ks))

        # Compute J^T J directly
        JtJ = J.T @ J

        # Compute G = Σ_s K_s^T D_s^2 K_s
        G = sum(K.T @ (D @ D) @ K for D, K in zip(Ds, Ks))

        # Compute E = Σ_{s≠t} K_s^T D_s D_t K_t
        E = torch.zeros(n, n, dtype=dtype, device=device)
        for s in range(S):
            for t in range(S):
                if s != t:
                    E += Ks[s].T @ Ds[s] @ Ds[t] @ Ks[t]

        # Verify: J^T J = G + E
        torch.testing.assert_close(JtJ, G + E, rtol=1e-10, atol=1e-12)

    def test_gram_quadratic_form(self, device, dtype, rng):
        """
        Verify that for any u: u^T J^T J u = Σ_s ||D_s K_s u||^2 + Σ_{s≠t} <D_s K_s u, D_t K_t u>.
        """
        m, n, S = 15, 10, 3

        Ks = [torch.randn(m, n, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        ds = [torch.rand(m, dtype=dtype, device=device, generator=rng) for _ in range(S)]

        u = torch.randn(n, dtype=dtype, device=device, generator=rng)

        # Compute y_s = D_s K_s u for each segment
        ys = [d * (K @ u) for d, K in zip(ds, Ks)]

        # LHS: ||J u||^2 where J = Σ_s D_s K_s
        J_u = sum(d.unsqueeze(1) * K for d, K in zip(ds, Ks)) @ u
        lhs = torch.dot(J_u, J_u)

        # RHS: Σ_s ||y_s||^2 + Σ_{s≠t} <y_s, y_t>
        sum_sq = sum(torch.dot(y, y) for y in ys)
        sum_cross = sum(torch.dot(ys[s], ys[t]) for s in range(S) for t in range(S) if s != t)
        rhs = sum_sq + sum_cross

        torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-12)


# =============================================================================
# Tests for historical toy gate algebra
# =============================================================================

class TestOverlapInequality:
    """
    Verify a toy active-count algebra identity. This is not the rigorous SPLA
    leverage certificate used by the implementation.
    """

    def test_overlap_bound_exclusive_gates(self, device, dtype, rng):
        """
        When each output has only one active segment (L_o = 1), ρ_L = 0.
        Therefore E should be zero (no cross terms).
        """
        m, n, S = 10, 8, 5

        # Create exclusive gates: only one segment active per output
        Ks = [torch.randn(m, n, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        ds = [torch.zeros(m, dtype=dtype, device=device) for _ in range(S)]

        # Activate only segment s for output s (mod S)
        for o in range(m):
            s = o % S
            ds[s][o] = torch.rand(1, dtype=dtype, device=device, generator=rng).item() + 0.1

        Ds = [torch.diag(d) for d in ds]

        # Compute E
        E = torch.zeros(n, n, dtype=dtype, device=device)
        for s in range(S):
            for t in range(S):
                if s != t:
                    E += Ks[s].T @ Ds[s] @ Ds[t] @ Ks[t]

        # E should be essentially zero
        assert E.abs().max() < 1e-12, f"E should be zero for exclusive gates, got max |E| = {E.abs().max()}"

    def test_overlap_bound_all_active(self, device, dtype, rng):
        """
        When all S segments are equally active for each output (L_o = S),
        verify the toy active-count inequality.
        """
        m, n, S = 8, 6, 4

        Ks = [torch.randn(m, n, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        # All segments equally active
        ds = [torch.ones(m, dtype=dtype, device=device) for _ in range(S)]
        Ds = [torch.diag(d) for d in ds]

        # Compute G and E
        G = sum(K.T @ (D @ D) @ K for D, K in zip(Ds, Ks))
        E = torch.zeros(n, n, dtype=dtype, device=device)
        for s in range(S):
            for t in range(S):
                if s != t:
                    E += Ks[s].T @ Ds[s] @ Ds[t] @ Ks[t]

        # Test the toy proxy for random u
        rho_L = S - 1
        for _ in range(10):
            u = torch.randn(n, dtype=dtype, device=device, generator=rng)
            uGu = u @ G @ u
            uEu = u @ E @ u

            assert abs(uEu) <= rho_L * uGu + 1e-10, \
                f"|u^T E u| = {abs(uEu):.6f} > ρ_L · u^T G u = {rho_L * uGu:.6f}"


# =============================================================================
# Tests for a historical toy active-count proxy
# =============================================================================

class TestSpectralEnclosure:
    """
    Historical toy checks for active-count proxies. Rigorous block-overlap
    bounds are tested in test_spla_math.py.
    """

    def test_toy_proxy_low_overlap(self, device, dtype, rng):
        """
        With low toy active-count overlap, eigenvalues of M_0^{-1} A should be near 1.
        """
        m, n, S = 12, 8, 4
        lam = 0.01  # regularization

        # Create near-exclusive gates (low overlap)
        Ks = [torch.randn(m, n, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        ds = [torch.zeros(m, dtype=dtype, device=device) for _ in range(S)]

        # Each output dominated by one segment, small leakage to others
        for o in range(m):
            primary_s = o % S
            ds[primary_s][o] = 1.0
            for s in range(S):
                if s != primary_s:
                    ds[s][o] = 0.05  # small overlap

        Ds = [torch.diag(d) for d in ds]

        # J = Σ_s D_s K_s
        J = sum(D @ K for D, K in zip(Ds, Ks))

        # A = J^T J + λ I
        A = J.T @ J + lam * torch.eye(n, dtype=dtype, device=device)

        # M_0 = G + λ I
        G = sum(K.T @ (D @ D) @ K for D, K in zip(Ds, Ks))
        M_0 = G + lam * torch.eye(n, dtype=dtype, device=device)

        # Compute eigenvalues of M_0^{-1} A
        M_0_inv = torch.linalg.inv(M_0)
        M_0_inv_A = M_0_inv @ A
        eigvals = torch.linalg.eigvalsh(0.5 * (M_0_inv_A + M_0_inv_A.T))  # symmetrize

        # Compute ρ_L
        L_o = [(sum(1 for d in ds if d[o] > 0.01)) for o in range(m)]
        rho_L = max(L - 1 for L in L_o)

        # Check the historical toy enclosure for this setup.
        assert eigvals.min() >= 1 - rho_L - 0.1, f"min eigval {eigvals.min():.4f} < 1-ρ_L = {1-rho_L:.4f}"
        assert eigvals.max() <= 1 + rho_L + 0.1, f"max eigval {eigvals.max():.4f} > 1+ρ_L = {1+rho_L:.4f}"

    def test_toy_condition_proxy_when_less_than_one(self, device, dtype, rng):
        """
        Verify the toy condition proxy remains conservative in this narrow setup
        when the active-count proxy is less than one.
        """
        m, n, S = 10, 6, 3
        lam = 0.1

        # Create gates with moderate overlap (ρ_L < 1)
        Ks = [torch.randn(m, n, dtype=dtype, device=device, generator=rng) for _ in range(S)]
        ds = []
        for s in range(S):
            d = torch.zeros(m, dtype=dtype, device=device)
            for o in range(m):
                # Each output has 1-2 active segments
                if (o + s) % S < 2:
                    d[o] = torch.rand(1, generator=rng).item() + 0.5
            ds.append(d)

        Ds = [torch.diag(d) for d in ds]

        J = sum(D @ K for D, K in zip(Ds, Ks))
        A = J.T @ J + lam * torch.eye(n, dtype=dtype, device=device)
        G = sum(K.T @ (D @ D) @ K for D, K in zip(Ds, Ks))
        M_0 = G + lam * torch.eye(n, dtype=dtype, device=device)

        M_0_inv = torch.linalg.inv(M_0)
        M_0_inv_A = M_0_inv @ A
        eigvals = torch.linalg.eigvalsh(0.5 * (M_0_inv_A + M_0_inv_A.T))

        kappa_actual = eigvals.max() / eigvals.min()

        # Compute ρ_L
        L_o = [(sum(1 for d in ds if d[o] > 0.01)) for o in range(m)]
        rho_L = max(L - 1 for L in L_o)

        if rho_L < 1:
            kappa_proxy = (1 + rho_L) / (1 - rho_L)
            # Allow some numerical slack
            assert kappa_actual <= kappa_proxy * 1.5, \
                f"kappa = {kappa_actual:.4f} exceeds toy proxy {kappa_proxy:.4f}"


# =============================================================================
# Tests for rho_gate (Gate Participation Heuristic)
# =============================================================================

class TestRhoGateHeuristic:
    """
    Test the gate-participation heuristic rho_gate computation.
    """

    def test_rho_gate_exclusive_gates(self, device, dtype):
        """
        When gates are exclusive (one segment per row), rho_gate is near 0.
        """
        import nestynet
        from nestynet.optimizer.predictive_lm.spla import _rho_gate_from_cache

        # Create a model and adaptor
        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=2,
            Nx_size=3,
            num_segments=8,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        # Create input that activates different segments for different points
        B = 16
        x = torch.randn(B, 3, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)

        cache = adaptor.build_cache((x, y, None))

        # rho_gate should be computed without error
        rho = _rho_gate_from_cache(adaptor, cache, use_h=True)

        assert isinstance(rho, float), f"rho_gate should be float, got {type(rho)}"
        assert rho >= 0, f"rho_gate should be non-negative, got {rho}"

    def test_rho_gate_bounds(self, device, dtype):
        """
        rho_gate should be in [0, S-1] where S is the number of segments.
        """
        import nestynet
        from nestynet.optimizer.predictive_lm.spla import _rho_gate_from_cache

        S = 12
        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=2,
            num_segments=S,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        x = torch.randn(32, 2, dtype=dtype, device=device)
        y = torch.randn(32, 1, dtype=dtype, device=device)
        cache = adaptor.build_cache((x, y, None))

        rho = _rho_gate_from_cache(adaptor, cache, use_h=True)

        assert 0 <= rho <= S - 1, f"rho_gate = {rho} not in [0, {S-1}]"


# =============================================================================
# Tests for PCG convergence on a benign preconditioned system
# =============================================================================

class TestPCGConvergence:
    """
    Test that a benign well-conditioned system converges quickly under PCG.
    """

    def test_pcg_convergence_low_overlap(self, device, dtype, rng):
        """
        With low overlap, PCG should converge in few iterations.
        """
        n = 50
        lam = 0.01

        # Create a well-conditioned system (low overlap analogue)
        A = torch.eye(n, dtype=dtype, device=device)
        # Add small off-diagonal perturbation
        P = torch.randn(n, n, dtype=dtype, device=device, generator=rng) * 0.05
        A = A + P @ P.T + lam * torch.eye(n, dtype=dtype, device=device)

        b = torch.randn(n, dtype=dtype, device=device, generator=rng)

        # Simple Jacobi preconditioner
        d_inv = 1.0 / torch.diag(A)

        # PCG
        x = torch.zeros(n, dtype=dtype, device=device)
        r = b - A @ x
        z = d_inv * r
        p = z.clone()

        max_iter = 100
        tol = 1e-8
        converged_iter = max_iter

        for k in range(max_iter):
            Ap = A @ p
            alpha = torch.dot(r, z) / torch.dot(p, Ap)
            x = x + alpha * p
            r_new = r - alpha * Ap

            if torch.linalg.norm(r_new) / torch.linalg.norm(b) < tol:
                converged_iter = k + 1
                break

            z_new = d_inv * r_new
            beta = torch.dot(r_new, z_new) / torch.dot(r, z)
            p = z_new + beta * p
            r, z = r_new, z_new

        # Should converge quickly for well-conditioned system
        assert converged_iter < 30, f"PCG took {converged_iter} iterations, expected < 30 for low overlap"


# =============================================================================
# Tests for direct-predictor directional diagnostics
# =============================================================================

class TestDirectPredictorCertificate:
    """Test the directional M^{-1} residual gate for the direct predictor."""

    class _DenseLinOp:
        def __init__(self, A):
            self.A = A

        def matvec(self, v):
            return self.A @ v

        def matmat(self, V):
            return self.A @ V

        def diag(self):
            return torch.diag(self.A)

    @staticmethod
    def _make_dummy(validation: str, *, dtype, device):
        from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin
        from nestynet.optimizer.predictive_lm.spla import SPLAMixin

        class _Dummy(SPLAMixin, LinearAlgebraMixin):
            pass

        opt = _Dummy()
        opt.state = {"iter": 0, "lam_over_medJ_alg": 1.0}
        opt.device = device
        opt.tiny = 1e-12
        opt.vtiny = 1e-30
        opt.direct_predictor_enable = True
        opt.direct_predictor_min_n = 0
        opt.direct_predictor_tau_c = 0.0
        opt.direct_predictor_validation = validation
        opt.direct_predictor_kappa_target = 100.0
        opt.direct_predictor_tau_eff = None
        opt.direct_predictor_use_U = "never"
        opt.direct_predictor_u_source = "spla"
        opt.direct_predictor_base_scale = 1.0
        opt.direct_predictor_base_scale_auto = False
        opt.direct_predictor_ritz_oversample = 0
        opt.direct_predictor_ritz_sweeps = 1
        opt.direct_predictor_ritz_random_cols = 0
        opt.direct_predictor_ritz_hinge_cols = 0
        opt.direct_predictor_ritz_recycle = 0
        opt.direct_predictor_rank = 0
        opt.direct_predictor_rank_policy = "fixed"
        opt.direct_predictor_rank_step = 1
        opt.direct_predictor_rank_max = 1
        opt.direct_predictor_disable_after = 100
        opt.direct_predictor_cooldown = 50
        opt.direct_predictor_reprobe_every = 50
        opt.direct_predictor_near_miss_factor = 1.25
        opt.spla_enable = False
        opt.spla_allow_explicit = False
        opt.spla_u_source = "spla"
        opt.spla_rank = 4
        opt.spla_base_scale = 0.5
        opt.spla_ritz_oversample = 2
        opt.spla_ritz_sweeps = 1
        opt.spla_ritz_random_cols = 4
        opt.spla_ritz_hinge_cols = 0
        opt.spla_ritz_recycle = 0
        opt.spla_recycle_enable = True
        opt.spla_recycle_k = 16
        opt.spla_rtol_base = 1e-8
        opt.spla_maxit = None
        opt.spla_flexible = False
        opt.spla_controller_enable = True
        opt.spla_rank_start = 0
        opt.spla_rank_max = 0
        opt.spla_rank_grow_on_eta = True
        opt.spla_rank_grow_on_stall = True
        opt.spla_eta_target = 0.35
        opt.spla_eta_pcg_ok = 0.65
        opt.spla_eta_base_ok = 0.75
        opt.spla_eta_deflate = 0.80
        opt.spla_eta_maxit_safety = 6.0
        opt.spla_probe_samples = 0
        opt.spla_retry_on_stall = True
        opt.spla_retry_maxit_factor = 4.0
        opt.spla_deflate_on_eta = False
        opt.spla_direct_predictor_enable = False
        opt.spla_direct_predictor_eta = 0.20
        opt.spla_direct_predictor_relres = 0.10
        opt.spla_model_family = "auto"
        opt.spla_overlap_source = "auto"
        opt.spla_base = "auto"
        opt.spla_mixture_trim = 1e-4
        opt.spla_mixture_graph_cols = 16
        opt.spla_high_rho_mode = False
        opt.spla_use_highrho_preU = False
        opt.spla_use_highrho_postU = False
        opt.spla_mode = "woodbury"
        opt.use_cpp_pcg = False
        opt.residual_modules = []
        opt.provider_offsets = {}
        opt.params = [torch.zeros(1, dtype=dtype, device=device)]
        opt.total_parameters = 2
        return opt

    def test_minv_validation_accepts_when_legacy_euclidean_gate_fails(self, device, dtype):
        A = torch.tensor([[2.0, 0.5], [0.5, 2.0]], dtype=dtype, device=device)
        g = torch.ones(2, dtype=dtype, device=device)
        D_lm = torch.ones_like(g)
        Aop = self._DenseLinOp(A)

        opt_minv = self._make_dummy("minv", dtype=dtype, device=device)
        out_minv = opt_minv._try_direct_predictor(
            Aop_unscaled=Aop,
            Aop_scaled=Aop,
            g_scaled=g,
            g_unscaled=g,
            S_diag=None,
            D_lm=D_lm,
            lam=0.0,
            diag_A=torch.diag(A),
            schur_base=None,
            amap_union=None,
        )

        assert out_minv is not None
        assert opt_minv.state["direct_pred_relres"] == pytest.approx(opt_minv.state["direct_pred_relres_minv"])
        assert opt_minv.state["direct_pred_relres_minv"] <= opt_minv.state["direct_pred_tau_eff"]
        assert opt_minv.state["direct_pred_relres_euclid"] > opt_minv.state["direct_pred_tau_legacy"]
        assert opt_minv.state["direct_pred_lm_decrease"] > 0.0
        assert opt_minv.state["direct_pred_gn_decrease"] > 0.0

        opt_both = self._make_dummy("both", dtype=dtype, device=device)
        out_both = opt_both._try_direct_predictor(
            Aop_unscaled=Aop,
            Aop_scaled=Aop,
            g_scaled=g,
            g_unscaled=g,
            S_diag=None,
            D_lm=D_lm,
            lam=0.0,
            diag_A=torch.diag(A),
            schur_base=None,
            amap_union=None,
        )

        assert out_both is None
        assert opt_both.state["direct_pred_relres_minv"] <= opt_both.state["direct_pred_tau_eff"]
        assert opt_both.state["direct_pred_relres_euclid"] > opt_both.state["direct_pred_tau_legacy"]

    def test_residual_growth_sorts_columns_before_prefix_testing(self, device, dtype):
        good = torch.tensor([2.0, 0.0], dtype=dtype, device=device)
        bad = torch.tensor([0.0, 0.1], dtype=dtype, device=device)
        U_raw = torch.stack([bad, good], dim=1)
        A = torch.eye(2, dtype=dtype, device=device) + good.view(-1, 1) @ good.view(1, -1)
        g = torch.ones(2, dtype=dtype, device=device)
        D_lm = torch.ones_like(g)
        Aop = self._DenseLinOp(A)

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.direct_predictor_kappa_target = 1.2
        opt.direct_predictor_use_U = "auto"
        opt.direct_predictor_rank_policy = "residual_grow"
        opt.direct_predictor_rank_step = 1
        opt.direct_predictor_rank_max = 2
        opt._spla_collect_provider_caches = lambda: ([], [], [])
        opt._spla_build_U = lambda _r, provs_caches=None: U_raw

        out = opt._try_direct_predictor(
            Aop_unscaled=Aop,
            Aop_scaled=Aop,
            g_scaled=g,
            g_unscaled=g,
            S_diag=None,
            D_lm=D_lm,
            lam=0.0,
            diag_A=torch.ones(2, dtype=dtype, device=device),
            schur_base=None,
            amap_union=None,
        )

        assert out is not None
        assert int(opt.state["direct_pred_r"]) == 1
        assert opt.state["direct_pred_relres_minv"] <= 1e-10
        assert opt.state["direct_pred_lm_decrease"] > 0.0

    def test_ritz_curvature_source_builds_positive_residual_mode(self, device, dtype):
        A = torch.diag(torch.tensor([1.0, 3.0, 9.0], dtype=dtype, device=device))
        g = torch.tensor([1.0, -2.0, 0.5], dtype=dtype, device=device)
        D_lm = torch.ones_like(g)
        Aop = self._DenseLinOp(A)

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 3
        opt.direct_predictor_kappa_target = 20.0
        opt.direct_predictor_use_U = "auto"
        opt.direct_predictor_u_source = "ritz_curvature"
        opt.direct_predictor_base_scale = 0.5
        opt.direct_predictor_rank = 1
        opt.direct_predictor_rank_policy = "fixed"
        opt.direct_predictor_ritz_oversample = 1
        opt.direct_predictor_ritz_sweeps = 1
        opt.direct_predictor_ritz_random_cols = 0
        opt.direct_predictor_ritz_hinge_cols = 0
        opt.direct_predictor_ritz_recycle = 0

        out = opt._try_direct_predictor(
            Aop_unscaled=Aop,
            Aop_scaled=Aop,
            g_scaled=g,
            g_unscaled=g,
            S_diag=None,
            D_lm=D_lm,
            lam=0.0,
            diag_A=torch.diag(A),
            schur_base=None,
            amap_union=None,
        )

        assert out is not None
        assert opt.state["direct_pred_u_source"] == "ritz_curvature"
        assert int(opt.state["direct_pred_r"]) == 1
        assert int(opt.state["direct_pred_ritz_pos_modes"]) >= 1
        assert opt.state["direct_pred_relres_minv"] <= opt.state["direct_pred_tau_eff"]
        assert opt.state["direct_pred_lm_decrease"] > 0.0

    def test_spla_ritz_curvature_preconditioner_is_used_by_matfree_pcg(self, device, dtype):
        n = 24
        idx = torch.arange(n, dtype=dtype, device=device)
        d = 1.0 + 0.05 * idx
        V = torch.zeros(n, 4, dtype=dtype, device=device)
        V[:8, 0] = 1.0
        V[4:14, 1] = torch.linspace(0.2, 1.0, 10, dtype=dtype, device=device)
        V[10:20, 2] = torch.linspace(1.0, 0.2, 10, dtype=dtype, device=device)
        V[::3, 3] = 1.0
        A = torch.diag(d) + 20.0 * (V @ V.mT)
        A = 0.5 * (A + A.mT)
        b = torch.sin(torch.arange(1, n + 1, dtype=dtype, device=device))
        diag_A = torch.diag(A).contiguous()

        opt_plain = self._make_dummy("minv", dtype=dtype, device=device)
        opt_plain.total_parameters = n
        opt_plain.spla_enable = False
        diag_inv = 1.0 / diag_A
        _, (its_plain, res_plain) = opt_plain._pcg(
            b,
            A=None,
            matvec=lambda x: A @ x,
            M_inv=lambda x, d=diag_inv: d.view(-1, 1) * x if x.dim() == 2 else d * x,
            n=n,
            rtol=1e-10,
            maxit=100,
            track=True,
        )

        opt_ritz = self._make_dummy("minv", dtype=dtype, device=device)
        opt_ritz.total_parameters = n
        opt_ritz.state["_spla_diag_base"] = diag_A.detach().clone()
        opt_ritz.spla_enable = True
        opt_ritz.spla_controller_enable = False
        opt_ritz.spla_u_source = "ritz_curvature"
        opt_ritz.spla_rank = 4
        opt_ritz.spla_base_scale = 0.5
        opt_ritz.spla_ritz_oversample = 8
        opt_ritz.spla_ritz_sweeps = 2
        opt_ritz.spla_ritz_random_cols = 12
        opt_ritz.spla_ritz_hinge_cols = 0
        opt_ritz.spla_ritz_recycle = 0
        _, (its_ritz, res_ritz) = opt_ritz._pcg(
            b,
            A=None,
            matvec=lambda x: A @ x,
            M_inv=None,
            n=n,
            rtol=1e-10,
            maxit=100,
            track=True,
        )

        assert opt_ritz.state["spla_u_source"] == "ritz_curvature"
        assert opt_ritz.state["spla_branch"] == "woodbury_only"
        assert int(opt_ritz.state["spla_r_used"]) > 0
        assert int(opt_ritz.state["spla_ritz_pos_modes"]) >= int(opt_ritz.state["spla_r_used"])
        assert float(res_ritz) <= max(1e-7, float(res_plain) * 100.0)
        assert int(its_ritz) < int(its_plain)

    def test_ritz_builder_returns_two_tail_coarse_space(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        A = torch.tensor(
            [
                [1.0, 0.8, 0.0, 0.0],
                [0.8, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.6],
                [0.0, 0.0, 0.6, 1.0],
            ],
            dtype=dtype,
            device=device,
        )
        n = int(A.shape[0])
        b = torch.ones(n, dtype=dtype, device=device)

        class _Aop:
            def __init__(self, M):
                self.M = M

            def __call__(self, x):
                return self.M @ x

            def matmat(self, X):
                return self.M @ X

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = n
        opt.state["_spla_diag_base"] = torch.diag(A).contiguous()
        opt.spla_base_scale = 1.0
        opt.spla_ritz_random_cols = n
        opt.spla_ritz_oversample = n
        opt.spla_ritz_sweeps = 1
        opt.spla_ritz_hinge_cols = 0
        opt.spla_ritz_recycle = 0
        opt.spla_coarse_rank = 2

        U, _base, info, coarse = opt._spla_build_ritz_curvature_U(
            _Aop(A), b, n, r_target=1, provs_caches=([], []), return_coarse=True
        )

        assert U is not None and U.shape == (n, 1)
        assert isinstance(coarse, CoarseSpace)
        assert coarse.Z.shape == (n, 2)
        assert coarse.AZ.shape == (n, 2)
        assert coarse.theta is not None and int(coarse.theta.numel()) == 2
        assert bool((coarse.theta < 1.0).all())
        E = coarse.Z.T @ coarse.AZ
        torch.testing.assert_close(E, E.T, rtol=1e-10, atol=1e-12)
        assert info["coarse_rank"] == 2
        assert info["coarse_source"] == "ritz_curvature"

    def test_ritz_compression_preserves_low_tail_for_coarse_space(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        A = torch.tensor(
            [
                [1.0, 0.99, 0.0, 0.0],
                [0.99, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.2],
                [0.0, 0.0, 0.2, 1.0],
            ],
            dtype=dtype,
            device=device,
        )
        n = int(A.shape[0])
        b = torch.ones(n, dtype=dtype, device=device)

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = n
        opt.state["_spla_diag_base"] = torch.ones(n, dtype=dtype, device=device)
        opt.spla_base_scale = 1.0
        opt.spla_ritz_random_cols = n
        opt.spla_ritz_oversample = 0
        opt.spla_ritz_sweeps = 0
        opt.spla_ritz_hinge_cols = 0
        opt.spla_ritz_recycle = 0
        opt.spla_coarse_rank = 1

        _U, _base, info, coarse = opt._spla_build_ritz_curvature_U(
            self._DenseLinOp(A), b, n, r_target=1, provs_caches=([], []), return_coarse=True
        )

        assert isinstance(coarse, CoarseSpace)
        assert info["coarse_rank"] == 1
        assert float(coarse.theta.real.item()) < 0.05

    def test_ritz_coarse_rank_cap_is_respected(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        n = 20
        A = torch.eye(n, dtype=dtype, device=device)
        for j, rho in enumerate(torch.linspace(0.1, 0.9, n // 2, dtype=dtype, device=device)):
            i = 2 * j
            A[i, i + 1] = rho
            A[i + 1, i] = rho
        b = torch.linspace(0.2, 1.0, n, dtype=dtype, device=device)

        class _Aop:
            def __init__(self, M):
                self.M = M

            def __call__(self, x):
                return self.M @ x

            def matmat(self, X):
                return self.M @ X

        for cap in (4, 8, 16):
            opt = self._make_dummy("minv", dtype=dtype, device=device)
            opt.total_parameters = n
            opt.state["_spla_diag_base"] = torch.diag(A).contiguous()
            opt.spla_base_scale = 1.0
            opt.spla_ritz_random_cols = n
            opt.spla_ritz_oversample = n
            opt.spla_ritz_sweeps = 1
            opt.spla_ritz_hinge_cols = 0
            opt.spla_ritz_recycle = 0
            opt.spla_coarse_rank = cap

            _U, _base, info, coarse = opt._spla_build_ritz_curvature_U(
                _Aop(A), b, n, r_target=2, provs_caches=([], []), return_coarse=True
            )

            assert isinstance(coarse, CoarseSpace)
            assert coarse.Z.shape[1] == cap
            assert coarse.AZ.shape[1] == cap
            assert info["coarse_rank"] == cap

    def test_balancing_preconditioner_matches_dense_formula(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        n, r = 8, 3
        torch.manual_seed(41)
        M = torch.randn(n, n, dtype=dtype, device=device)
        A = M.T @ M + 0.75 * torch.eye(n, dtype=dtype, device=device)
        Z, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, device=device), mode="reduced")
        AZ = A @ Z
        diag_inv = 1.0 / torch.diag(A)
        base = lambda X: diag_inv.view(-1, 1) * X if X.dim() == 2 else diag_inv * X

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        pre = opt._spla_make_balancing_precond(
            lambda X: A @ X,
            base,
            CoarseSpace(Z=Z, AZ=AZ, theta=None, source="unit"),
        )

        assert pre is not None
        assert opt.state["spla_balancing_used"] is True
        assert opt.state["spla_balancing_rank"] == r

        E = 0.5 * (Z.T @ AZ + AZ.T @ Z)
        L = torch.linalg.cholesky(E)

        def solve_E(T):
            return torch.cholesky_solve(T, L, upper=False)

        R = torch.randn(n, 4, dtype=dtype, device=device)
        c = solve_E(Z.T @ R)
        Y = base(R - AZ @ c)
        expected = Y - Z @ solve_E(AZ.T @ Y) + Z @ c
        torch.testing.assert_close(pre(R), expected, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(pre(R[:, 0]), expected[:, 0], rtol=1e-10, atol=1e-12)

    def test_balancing_preconditioner_rejects_rank_deficient_coarse_space(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        n = 6
        A = torch.eye(n, dtype=dtype, device=device)
        z = torch.randn(n, 1, dtype=dtype, device=device)
        Z = torch.cat([z, z], dim=1)
        AZ = A @ Z

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        pre = opt._spla_make_balancing_precond(
            lambda X: A @ X,
            lambda X: X,
            CoarseSpace(Z=Z, AZ=AZ, theta=None, source="unit"),
        )

        assert pre is None
        assert opt.state["spla_balancing_fallback"] == "rank_deficient_coarse"

    def test_balancing_preconditioner_reduces_pcg_iterations(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        n, r = 40, 4
        torch.manual_seed(43)
        Q, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, device=device), mode="reduced")
        spikes = torch.tensor([60.0, 80.0, 100.0, 120.0], dtype=dtype, device=device)
        A = torch.eye(n, dtype=dtype, device=device) + Q @ torch.diag(spikes) @ Q.T
        A = 0.5 * (A + A.T)
        b = torch.sin(torch.arange(1, n + 1, dtype=dtype, device=device))
        diag_inv = 1.0 / torch.diag(A)
        base = lambda X: diag_inv.view(-1, 1) * X if X.dim() == 2 else diag_inv * X

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        pre = opt._spla_make_balancing_precond(
            lambda X: A @ X,
            base,
            CoarseSpace(Z=Q, AZ=A @ Q, theta=None, source="unit"),
        )
        assert pre is not None

        _x_base, (its_base, _res_base) = opt._pcg_solve(
            b, A=A, M_inv=base, rtol=1e-11, minit=1, maxit=100, track=True
        )
        _x_bal, (its_bal, _res_bal) = opt._pcg_solve(
            b, A=A, M_inv=pre, rtol=1e-11, minit=1, maxit=100, track=True
        )

        assert int(its_bal.item()) < int(its_base.item())

    def test_spla_controller_uses_balancing_preconditioner(self, device, dtype):
        n, r = 32, 3
        torch.manual_seed(47)
        Q, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, device=device), mode="reduced")
        A = torch.eye(n, dtype=dtype, device=device) + 50.0 * (Q @ Q.T)
        A = 0.5 * (A + A.T)
        b = torch.cos(torch.arange(1, n + 1, dtype=dtype, device=device))

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = n
        opt.state["_spla_diag_base"] = torch.diag(A).contiguous()
        opt.spla_enable = True
        opt.spla_controller_enable = True
        opt.spla_direct_predictor_enable = False
        opt.spla_deflate_on_eta = False
        opt.spla_mode = "hybrid"
        opt.spla_u_source = "ritz_curvature"
        opt.spla_rank = 3
        opt.spla_rank_start = 3
        opt.spla_rank_max = 3
        opt.spla_base_scale = 1.0
        opt.spla_probe_samples = 0
        opt.spla_ritz_random_cols = n
        opt.spla_ritz_oversample = n
        opt.spla_ritz_sweeps = 1
        opt.spla_ritz_hinge_cols = 0
        opt.spla_ritz_recycle = 0
        opt.spla_coarse_rank = 4

        x, (_its, _res) = opt._pcg(
            b,
            A=None,
            matvec=lambda y: A @ y,
            M_inv=None,
            n=n,
            rtol=1e-9,
            maxit=100,
            track=True,
        )

        rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
        assert opt.state["spla_balancing_used"] is True
        assert int(opt.state["spla_balancing_rank"]) > 0
        assert opt.state["spla_branch"].startswith("balancing")
        assert float(rel) <= 1e-8

    def test_spla_recycle_publish_requires_accepted_step(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        n, r = 10, 3
        torch.manual_seed(53)
        Z, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, device=device), mode="reduced")
        A = torch.eye(n, dtype=dtype, device=device) + 0.25 * (Z @ Z.T)
        coarse = CoarseSpace(Z=Z, AZ=A @ Z, theta=None, source="unit")

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.spla_recycle_k = 4
        opt._spla_record_coarse_space(coarse)

        assert "_spla_pending_coarse_space" in opt.state
        assert "_spla_recycled_coarse_space" not in opt.state
        assert "_spla_recycle_Z" not in opt.state

        opt._spla_clear_pending_recycle()
        assert "_spla_pending_coarse_space" not in opt.state
        assert "_spla_recycle_Z" not in opt.state

        h_prev = torch.linspace(-0.2, 0.2, n, dtype=dtype, device=device)
        opt._spla_record_coarse_space(coarse)
        opt._spla_publish_accepted_recycle(h_prev)

        assert "_spla_pending_coarse_space" not in opt.state
        assert isinstance(opt.state["_spla_recycled_coarse_space"], CoarseSpace)
        assert opt.state["_spla_recycle_Z"].shape == (n, r)
        assert opt.state["_spla_recycle_n"] == n
        assert opt.state["spla_recycle_stored_rank"] == r
        torch.testing.assert_close(opt.state["_spla_recycle_h_prev"], h_prev)

    def test_ritz_builder_uses_accepted_recycled_coarse_columns(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import CoarseSpace

        n, r = 12, 2
        torch.manual_seed(59)
        M = torch.randn(n, n, dtype=dtype, device=device)
        A = M.T @ M + 0.5 * torch.eye(n, dtype=dtype, device=device)
        b = torch.zeros(n, dtype=dtype, device=device)
        b[0] = 1.0
        Z_prev, _ = torch.linalg.qr(torch.randn(n, r, dtype=dtype, device=device), mode="reduced")

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = n
        opt.state["_spla_diag_base"] = torch.diag(A).contiguous()
        opt.state["_spla_recycled_coarse_space"] = CoarseSpace(
            Z=Z_prev,
            AZ=A @ Z_prev,
            theta=None,
            source="accepted",
            metadata={"n": n},
        )
        opt.spla_base_scale = 1.0
        opt.spla_ritz_random_cols = 0
        opt.spla_ritz_recycle = 0
        opt.spla_ritz_oversample = 4
        opt.spla_ritz_sweeps = 0
        opt.spla_coarse_rank = 4
        opt.spla_recycle_k = 4

        _U, _base, info, coarse = opt._spla_build_ritz_curvature_U(
            self._DenseLinOp(A), b, n, r_target=1, provs_caches=([], []), return_coarse=True
        )

        assert opt.state["spla_recycle_used"] is True
        assert "accepted_coarse" in opt.state["spla_recycle_sources"]
        assert opt.state["spla_recycle_candidate_cols"] >= r + 1
        assert isinstance(coarse, CoarseSpace)
        assert int(coarse.Z.shape[1]) >= 2
        assert info["coarse_rank"] == int(coarse.Z.shape[1])

    def test_pcg_recycle_columns_are_pending_until_acceptance(self, device, dtype):
        n = 8
        A = torch.eye(n, dtype=dtype, device=device)
        b = torch.linspace(0.1, 0.8, n, dtype=dtype, device=device)

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.spla_recycle_k = 3
        opt.spla_enable = True

        _x, (_its, _res) = opt._pcg_solve(
            b, A=A, M_inv=None, rtol=1e-12, minit=1, maxit=5, track=True
        )

        assert "_spla_recycle_Z_pending" in opt.state
        assert "_spla_recycle_Z" not in opt.state
        opt._spla_publish_accepted_recycle(torch.ones(n, dtype=dtype, device=device))
        assert "_spla_recycle_Z_pending" not in opt.state
        assert opt.state["_spla_recycle_Z"].shape[0] == n
        assert opt.state["spla_recycle_stored_rank"] > 0

    def test_spla_controller_grows_rank_from_eta(self, device, dtype):
        n = 64
        r_true = 5
        torch.manual_seed(19)
        diag = torch.exp(torch.linspace(0.0, 1.0, n, dtype=dtype, device=device))
        Q, _ = torch.linalg.qr(torch.randn(n, r_true, dtype=dtype, device=device), mode="reduced")
        spikes = torch.linspace(10.0, 40.0, r_true, dtype=dtype, device=device)
        A = torch.diag(diag) + Q @ torch.diag(spikes) @ Q.T
        A = 0.5 * (A + A.T)
        b = torch.randn(n, dtype=dtype, device=device)
        diag_A = torch.diag(A).contiguous()

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = n
        opt.state["_spla_diag_base"] = diag_A.detach().clone()
        opt.spla_enable = True
        opt.spla_controller_enable = True
        opt.spla_deflate_on_eta = False
        opt.spla_mode = "woodbury"
        opt.spla_u_source = "ritz_curvature"
        opt.spla_rank = 1
        opt.spla_rank_start = 1
        opt.spla_rank_max = 5
        opt.spla_grow_delta = 1
        opt.spla_eta_target = 0.30
        opt.spla_probe_samples = 0
        opt.spla_ritz_random_cols = 10
        opt.spla_ritz_oversample = 8
        opt.spla_ritz_sweeps = 2
        opt.spla_ritz_recycle = 0

        _, (its, res) = opt._pcg(
            b,
            A=None,
            matvec=lambda x: A @ x,
            M_inv=None,
            n=n,
            rtol=1e-8,
            maxit=200,
            track=True,
        )

        trials = opt.state["spla_controller_rank_trials"]
        assert len(trials) > 1
        assert int(opt.state["spla_controller_rank_selected"]) > 1
        assert opt.state["spla_branch"].startswith("woodbury_controller")
        assert float(res) / float(torch.linalg.vector_norm(b)) <= 1e-7
        assert int(its) < 200

    def test_spla_high_eta_forces_balancing_without_high_rho(self, device, dtype):
        n = 32
        torch.manual_seed(23)
        diag = 1.0 + 0.01 * torch.arange(n, dtype=dtype, device=device)
        Q, _ = torch.linalg.qr(torch.randn(n, 6, dtype=dtype, device=device), mode="reduced")
        spikes = torch.linspace(15.0, 80.0, 6, dtype=dtype, device=device)
        A = torch.diag(diag) + Q @ torch.diag(spikes) @ Q.T
        A = 0.5 * (A + A.T)
        b = torch.randn(n, dtype=dtype, device=device)

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = n
        opt.state["_spla_diag_base"] = torch.diag(A).contiguous()
        opt.spla_enable = True
        opt.spla_controller_enable = True
        opt.spla_high_rho_mode = False
        opt.spla_deflate_on_eta = True
        opt.spla_use_highrho_postU = True
        opt.spla_mode = "hybrid"
        opt.spla_u_source = "ritz_curvature"
        opt.spla_rank = 1
        opt.spla_rank_start = 1
        opt.spla_rank_max = 1
        opt.spla_eta_target = 1e-6
        opt.spla_eta_pcg_ok = 1e-6
        opt.spla_eta_deflate = 0.05
        opt.spla_probe_samples = 0
        opt.spla_krylov_cols = 6
        opt.spla_krylov_sweeps = 2
        opt.spla_krylov_inner_cg = 2
        opt.spla_ritz_random_cols = 10
        opt.spla_ritz_oversample = 8
        opt.spla_ritz_sweeps = 2
        opt.spla_ritz_recycle = 0

        x, (_its, _res) = opt._pcg(
            b,
            A=None,
            matvec=lambda y: A @ y,
            M_inv=None,
            n=n,
            rtol=1e-8,
            maxit=200,
            track=True,
        )

        rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
        assert opt.state["spla_branch"] == "balancing_controller"
        assert opt.state["spla_balancing_used"] is True
        assert opt.state["spla_balancing_source"] == "high_participation_eta"
        assert opt.state["spla_deflated_used"] is False
        assert opt.state["spla_coarse_reason"] == "eta"
        assert float(rel) <= 1e-6

    def test_spla_eta_budget_retries_conservatively_on_stall(self, device, dtype):
        n = 30
        vals = torch.logspace(0.0, 3.0, n, dtype=dtype, device=device)
        A = torch.diag(vals)
        b = torch.ones(n, dtype=dtype, device=device)
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.spla_controller_enable = True
        opt.spla_retry_on_stall = True
        opt.spla_rank_grow_on_stall = True
        opt.spla_eta_maxit_safety = 1.0
        opt.spla_stall_relres_factor = 1.0

        x, (_its, _res) = opt._spla_pcg_with_retry(
            lambda y: A @ y,
            b,
            None,
            n=n,
            x0=None,
            rtol_eff=1e-10,
            atol=0.0,
            minit=1,
            maxit_eff=80,
            eta_score=0.01,
            branch="unit_test",
            track=True,
            verbose=False,
        )

        rel = torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b)
        assert opt.state["spla_pcg_retry_used"] is True
        assert opt.state["spla_pcg_retry_reason"] == "eta_budget_stall"
        assert float(rel) <= 1e-8

    def test_spla_eta_budget_retry_restarts_from_first_iterate(self, device, dtype):
        n = 4
        b = torch.ones(n, dtype=dtype, device=device)
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.spla_controller_enable = True
        opt.spla_retry_on_stall = True
        opt.spla_rank_grow_on_stall = True
        opt.spla_stall_relres_factor = 1.0
        opt._spla_pcg_maxit_from_eta = lambda *_args, **_kwargs: 2
        first_x = torch.full((n,), 0.25, dtype=dtype, device=device)
        second_x = b.clone()
        seen_x0 = []

        def fake_pcg(_b, A=None, matvec=None, M_inv=None, n=None, x0=None, **_kwargs):
            seen_x0.append(None if x0 is None else x0.detach().clone())
            if len(seen_x0) == 1:
                return first_x.clone(), (
                    torch.tensor(2, dtype=torch.long, device=device),
                    torch.tensor(1.0, dtype=dtype, device=device),
                )
            return second_x.clone(), (
                torch.tensor(1, dtype=torch.long, device=device),
                torch.tensor(0.0, dtype=dtype, device=device),
            )

        opt._pcg_solve = fake_pcg
        x, (_its, _res) = opt._spla_pcg_with_retry(
            lambda y: y,
            b,
            None,
            n=n,
            x0=None,
            rtol_eff=1e-10,
            atol=0.0,
            minit=1,
            maxit_eff=10,
            eta_score=1.0,
            branch="unit_test",
            track=True,
            verbose=False,
        )

        assert len(seen_x0) == 2
        assert seen_x0[0] is None
        assert torch.allclose(seen_x0[1], first_x)
        assert torch.allclose(x, second_x)
        assert opt.state["spla_pcg_retry_used"] is True
        assert opt.state["spla_pcg_retry_warm_start"] is True

    def test_spla_mixture_responsibility_rho(self, device, dtype):
        from nestynet.optimizer.predictive_lm.spla import _rho_gate_mixture_from_cache

        gamma = torch.tensor(
            [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 0.0]],
            dtype=dtype,
            device=device,
        )
        alpha = torch.full((3,), 1.0 / 3.0, dtype=dtype, device=device)
        cache = {
            "alpha": alpha,
            "G": gamma / alpha.view(1, -1),
            "f": torch.ones(3, 1, dtype=dtype, device=device),
            "S": 3,
            "Pseg": 2,
        }

        rho = _rho_gate_mixture_from_cache(cache, trim=0.0, q=0.95)
        assert rho == pytest.approx(1.0, abs=1e-12)

    def test_spla_mixture_component_block_preconditioner_matches_blocks(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 4
        opt.spla_base = "component_block"
        opt.state["lam"] = 0.25
        opt.state["_diag_Dlm"] = torch.ones(4, dtype=dtype, device=device)
        opt.state["_spla_diag_base"] = torch.ones(4, dtype=dtype, device=device)

        J = torch.tensor(
            [
                [[1.0, 0.0, 0.5, 0.0]],
                [[0.0, 2.0, 0.0, 1.0]],
                [[1.0, 1.0, 1.0, 1.0]],
            ],
            dtype=dtype,
            device=device,
        )
        cache = {
            "alpha": torch.tensor([0.5, 0.5], dtype=dtype, device=device),
            "G": torch.ones(3, 2, dtype=dtype, device=device),
            "f": torch.ones(3, 1, dtype=dtype, device=device),
            "S": 2,
            "Pseg": 2,
        }

        class _Provider:
            base_model = type("_Base", (), {"num_segments": 2})()

            def num_parameters(self):
                return 4

            def jacobian(self, _cache, out_dim=None):
                return J

            def _row_weights_from_cache(self, _cache):
                return None

        pre = opt._spla_build_mixture_component_block_precond(
            lambda x: x, 4, dtype, device, [_Provider()], [cache], [1.0]
        )

        assert pre is not None
        assert opt.state["spla_diag_source"] == "mixture_component_block"
        H0 = J[:, 0, 0:2].T @ J[:, 0, 0:2] / 3.0 + 0.25 * torch.eye(2, dtype=dtype, device=device)
        H1 = J[:, 0, 2:4].T @ J[:, 0, 2:4] / 3.0 + 0.25 * torch.eye(2, dtype=dtype, device=device)
        rhs = torch.tensor([1.0, -0.5, 0.75, 2.0], dtype=dtype, device=device)
        expected = torch.cat([
            torch.linalg.solve(H0, rhs[:2]),
            torch.linalg.solve(H1, rhs[2:]),
        ])
        torch.testing.assert_close(pre(rhs), expected, rtol=1e-10, atol=1e-12)

    def test_g_model_segment_block_normal_matches_dense_blocks(self, device, dtype):
        import nestynet

        B, Nx, O, S_full = 7, 2, 2, 4
        model = nestynet.nets.NestyNet_Model(
            "G_Model", O, Nx, S_full, 0.1, dtype, device, seg_width=2
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        x = torch.randn(B, Nx, dtype=dtype, device=device)
        y = torch.zeros(B, O, dtype=dtype, device=device)
        y_sigma = torch.linspace(0.7, 1.3, B * O, dtype=dtype, device=device).reshape(B, O)
        segments = torch.tensor([3, 1], dtype=torch.long, device=device)
        cache = adaptor.build_cache((x, y, y_sigma), segments=segments)

        out = adaptor.segment_block_normal(cache)

        assert isinstance(out, dict)
        Hblocks = out["blocks"]
        Pseg = int(out["Pseg"])
        assert Hblocks.shape == (O, int(segments.numel()), Pseg, Pseg)
        torch.testing.assert_close(out["segments"], segments)

        J = adaptor.jacobian(cache, out_dim=None).reshape(B, O, int(segments.numel()), Pseg)
        w = cache["sample_weights"].to(device=device, dtype=dtype)
        expected = torch.einsum("bo,bosp,bosq->ospq", w, J, J) / float(B * O)
        torch.testing.assert_close(Hblocks, expected, rtol=1e-10, atol=1e-12)

    def test_g_model_selected_normal_matches_dense_cross_segment_reference(self, device, dtype):
        import nestynet

        B, Nx, O, S_full = 8, 2, 2, 4
        model = nestynet.nets.NestyNet_Model(
            "G_Model", O, Nx, S_full, 0.1, dtype, device, seg_width=2
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        x = torch.randn(B, Nx, dtype=dtype, device=device)
        y = torch.zeros(B, O, dtype=dtype, device=device)
        y_sigma = torch.linspace(0.75, 1.55, B * O, dtype=dtype, device=device).reshape(B, O)
        cache = adaptor.build_cache((x, y, y_sigma), segments=torch.arange(S_full, device=device))
        Pseg = int(cache["Pseg"])
        P_o = S_full * Pseg
        selected = torch.tensor(
            [
                0,
                Pseg + 1,
                2 * Pseg + 2 + Nx,
                P_o + 1,
                P_o + 3 * Pseg + 2,
            ],
            dtype=torch.long,
            device=device,
        )

        got = adaptor.spla_selected_normal(cache, selected, row_weight=cache["sample_weights"])

        J = adaptor.jacobian(cache, out_dim=None)
        w = cache["sample_weights"].to(device=device, dtype=dtype)
        expected = torch.zeros(int(selected.numel()), int(selected.numel()), dtype=dtype, device=device)
        for o in range(O):
            lo = o * P_o
            hi = lo + P_o
            mask = (selected >= lo) & (selected < hi)
            if not bool(mask.any().item()):
                continue
            pos = torch.nonzero(mask, as_tuple=False).flatten()
            local = selected.index_select(0, pos) - lo
            Js = J[:, o].index_select(1, local)
            block = Js.mT @ (w[:, o:o + 1] * Js)
            expected.index_put_((pos[:, None], pos[None, :]), block)
        torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-12)

    def test_zero_at_origin_selected_normal_matches_anchored_dense_reference(self, device, dtype):
        import nestynet

        B, Nx, O, S_full = 6, 3, 1, 3
        model = nestynet.nets.G_Model_ZeroAtOrigin(
            Nout_size=O,
            Nx_size=Nx,
            num_segments=S_full,
            model_scale=0.1,
            dtype=dtype,
            device=device,
            seg_width=2,
        )
        x = torch.randn(B, Nx, dtype=dtype, device=device)
        y = torch.zeros(B, O, dtype=dtype, device=device)
        cache = model.build_cache((x, y, None), torch.arange(S_full, device=device))
        Pseg = int(cache["Pseg"])
        selected = torch.tensor([0, Pseg + 1, 2 * Pseg + 3, 2 * Pseg + 2 + Nx], dtype=torch.long, device=device)
        row_weight = torch.linspace(0.5, 1.5, B, dtype=dtype, device=device)

        got = model.selected_normal_from_cache(cache, selected, out_dim=0, row_weight=row_weight)

        J = model.analytic_jacobian_from_cache(cache, out_dim=0)
        Js = J.index_select(1, selected)
        expected = Js.mT @ (row_weight.reshape(-1, 1) * Js)
        torch.testing.assert_close(got, expected, rtol=1e-10, atol=1e-12)

    def test_segmented_adaptor_dense_jacobian_real_g_model(self, device, dtype):
        import nestynet

        B, Nx, O, S_full = 3, 2, 1, 2
        model = nestynet.nets.NestyNet_Model(
            "G_Model", O, Nx, S_full, 0.1, dtype, device, seg_width=1
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        x = torch.randn(B, Nx, dtype=dtype, device=device)
        y = torch.zeros(B, O, dtype=dtype, device=device)

        J = adaptor.dense_jacobian((x, y, None), dtype=dtype, device=device)

        assert J.shape == (B * O, adaptor.num_parameters())
        assert bool(torch.isfinite(J).all().item())

    def test_spla_exact_segment_block_preconditioner_uses_weighted_full_rows(self, device, dtype):
        import nestynet

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        B, Nx, O, S_full = 4, 2, 1, 2
        model = nestynet.nets.NestyNet_Model(
            "G_Model", O, Nx, S_full, 0.1, dtype, device, seg_width=1
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        n = adaptor.num_parameters()
        x = torch.randn(B, Nx, dtype=dtype, device=device)
        y = torch.zeros(B, O, dtype=dtype, device=device)
        opt.total_parameters = n
        opt.params = list(model.parameters())
        opt.provider_offsets = {id(adaptor): 0}
        opt.spla_base = "segment_block"
        opt.spla_segment_block_exact_enable = True
        opt.spla_dense_oracle_enable = False
        opt.spla_certificate_max_rows = 1
        opt.state["lam"] = 0.25
        opt.state["_diag_Dlm"] = torch.ones(n, dtype=dtype, device=device)

        class _RM:
            providers = [adaptor]
            dataloader = None
            weight = 1.0

            def batch_iter(self, _device):
                yield (x, y, None)

            def _normalization_denominator(self, nres_total):
                return float(nres_total)

        opt.residual_modules = [_RM()]
        cache = adaptor.build_cache((x, y, None))
        J_dense = adaptor.dense_jacobian((x, y, None), dtype=dtype, device=device)

        def _dense_jacobian_must_not_be_called(*_args, **_kwargs):
            raise AssertionError("native exact segment blocks must not call dense_jacobian")

        adaptor.dense_jacobian = _dense_jacobian_must_not_be_called
        pre = opt._spla_build_segment_block_precond(
            lambda z: z, n, dtype, device, [adaptor], [cache], [1.0]
        )

        assert pre is not None
        assert opt.state["spla_segment_block_exact"] is True
        assert opt.state["spla_segment_block_source"] == "provider_native_segment_block_normal"
        assert opt.state["spla_product_context_dense_oracle"] is False
        assert opt.state["spla_segment_block_exact_row_count"] == B * O
        assert opt.state["spla_native_exact_products_unavailable_reason"] is None

        J = J_dense / math.sqrt(float(B * O))
        rhs = torch.randn(n, dtype=dtype, device=device)
        expected_parts = []
        for block in opt.state["_spla_segment_parameter_blocks"]:
            idx = block.indices
            H = J.index_select(1, idx).mT @ J.index_select(1, idx)
            H = H + 0.25 * torch.eye(int(idx.numel()), dtype=dtype, device=device)
            torch.testing.assert_close(block.normal, H, rtol=1e-8, atol=1e-10)
            expected_parts.append(torch.linalg.solve(H, rhs.index_select(0, idx)))
        expected = torch.cat(expected_parts)
        torch.testing.assert_close(pre(rhs), expected, rtol=1e-8, atol=1e-10)
        assert len(opt.state["spla_segment_block_activity"]) == len(opt.state["_spla_segment_parameter_blocks"])
        assert len(opt.state["spla_segment_block_local_rank"]) == len(opt.state["_spla_segment_parameter_blocks"])
        assert len(opt.state["spla_segment_block_condition"]) == len(opt.state["_spla_segment_parameter_blocks"])
        assert opt.state["spla_segment_block_stabilized_count"] == 0

    def test_spla_exact_segment_block_streams_scaled_robust_data_and_direct_prior_once(self, device, dtype):
        import nestynet

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        B, Nx, O, S_full = 3, 1, 1, 1
        model = nestynet.nets.NestyNet_Model(
            "G_Model", O, Nx, S_full, 0.1, dtype, device, seg_width=1
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        n = adaptor.num_parameters()
        x = torch.tensor([[-1.0], [0.25], [1.5]], dtype=dtype, device=device)
        y = torch.tensor([[3.0], [-2.0], [0.5]], dtype=dtype, device=device)
        scale_diag = torch.tensor([2.0, 0.5, 1.5], dtype=dtype, device=device)
        damping_diag = torch.tensor([1.0, 2.0, 3.0], dtype=dtype, device=device)
        opt.total_parameters = n
        opt.params = list(model.parameters())
        opt.provider_offsets = {id(adaptor): 0}
        opt.spla_base = "segment_block"
        opt.spla_segment_block_exact_enable = True
        opt.spla_dense_oracle_enable = False
        opt.robust_loss = "huber"
        opt.robust_scale = "none"
        opt.robust_c = 0.75
        opt._last_S_diag = scale_diag
        opt.state["lam"] = 0.4
        opt.state["_diag_Dlm"] = damping_diag

        prior = nestynet.adaptors.PriorResidualProvider(
            adaptor,
            segment_maps={0: torch.arange(n, dtype=torch.long, device=device)},
            alpha_getter=lambda _seg: 2.0,
            center_getter=lambda _seg: torch.zeros(n, dtype=dtype, device=device),
            scale_diag_getter=lambda _seg: torch.tensor([1.0, 4.0, 9.0], dtype=dtype, device=device),
            active_segments_getter=lambda: [0],
        )
        opt.provider_offsets[id(prior)] = 0

        class _DataRM:
            providers = [adaptor]
            dataloader = None
            weight = 1.5

            def batch_iter(self, _device):
                yield (x, y, None)

            def _normalization_denominator(self, nres_total):
                return float(nres_total)

        class _PriorRM:
            providers = [prior]
            dataloader = None
            weight = 1.0

            def batch_iter(self, _device):
                yield None

            def _normalization_denominator(self, _nres_total):
                return 1.0

        opt.residual_modules = [_DataRM(), _PriorRM()]
        cache = adaptor.build_cache((x, y, None))
        data_dense_jacobian = adaptor.dense_jacobian
        prior_dense_jacobian = prior.dense_jacobian

        def _dense_jacobian_must_not_be_called(*_args, **_kwargs):
            raise AssertionError("streaming SPLA products must not call dense_jacobian when dense oracle is disabled")

        adaptor.dense_jacobian = _dense_jacobian_must_not_be_called
        prior.dense_jacobian = _dense_jacobian_must_not_be_called
        pre = opt._spla_build_segment_block_precond(
            lambda z: z, n, dtype, device, [adaptor], [cache], [1.0]
        )

        assert pre is not None
        assert opt.state["spla_segment_block_exact"] is True
        assert opt.state["spla_segment_block_source"] == "streamed_weighted_residual_products"
        assert opt.state["spla_product_context_dense_oracle"] is False

        J_data = data_dense_jacobian((x, y, None), dtype=dtype, device=device)
        r = adaptor.residuals(cache, (x, y, None)).reshape(-1)
        robust_w = torch.where(r.abs() <= opt.robust_c, torch.ones_like(r), opt.robust_c / r.abs().clamp_min(opt.vtiny))
        J_data_w = torch.sqrt(torch.tensor(1.5 / float(B * O), dtype=dtype, device=device)) * robust_w.sqrt().reshape(-1, 1) * J_data
        J_data_w = J_data_w * scale_diag.reshape(1, -1)
        prior_cache = prior.build_cache(None)
        J_prior = prior_dense_jacobian(prior_cache, dtype=dtype, device=device) * scale_diag.reshape(1, -1)
        expected = J_data_w.mT @ J_data_w + J_prior.mT @ J_prior + 0.4 * torch.diag(damping_diag)

        block = opt.state["_spla_segment_parameter_blocks"][0]
        torch.testing.assert_close(block.normal, expected, rtol=1e-8, atol=1e-10)
        rhs = torch.tensor([1.0, -0.25, 0.5], dtype=dtype, device=device)
        torch.testing.assert_close(pre(rhs), torch.linalg.solve(expected, rhs), rtol=1e-8, atol=1e-10)
        assert opt.state["spla_streaming_batch_max_observed_bytes"] == 0
        assert opt.state["spla_product_context_batch_count"] > 0
        assert opt.state["spla_segment_block_local_rank"][0] == n

    def test_spla_dense_oracle_byte_cap_blocks_global_row_materialization(self, device, dtype):
        import nestynet

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        B, Nx, O, S_full = 4, 1, 1, 1
        model = nestynet.nets.NestyNet_Model(
            "G_Model", O, Nx, S_full, 0.1, dtype, device, seg_width=1
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        n = adaptor.num_parameters()
        x = torch.randn(B, Nx, dtype=dtype, device=device)
        y = torch.zeros(B, O, dtype=dtype, device=device)
        opt.total_parameters = n
        opt.params = list(model.parameters())
        opt.provider_offsets = {id(adaptor): 0}
        opt.spla_dense_oracle_enable = True
        opt.spla_dense_oracle_max_n = 0
        opt.spla_dense_oracle_max_rows = 0
        opt.spla_dense_oracle_max_bytes = 1
        opt.state["lam"] = 0.0
        opt.state["_diag_Dlm"] = torch.ones(n, dtype=dtype, device=device)

        class _RM:
            providers = [adaptor]
            dataloader = None
            weight = 1.0

            def batch_iter(self, _device):
                yield (x, y, None)

            def _normalization_denominator(self, nres_total):
                return float(nres_total)

        opt.residual_modules = [_RM()]
        with pytest.raises(RuntimeError, match="dense SPLA oracle byte cap exceeded"):
            opt._spla_dense_product_context(n=n, dtype=dtype, device=device, enforce_row_cap=True)
        opt.spla_dense_oracle_max_bytes = 0
        opt.spla_streaming_batch_max_bytes = 1
        with pytest.raises(RuntimeError, match="streaming SPLA batch byte cap exceeded"):
            opt._spla_streaming_product_context(n=n, dtype=dtype, device=device, enforce_row_cap=True)
        assert "streaming SPLA batch byte cap exceeded" in opt.state["spla_product_context_unavailable_reason"]
        assert opt.state["spla_product_context_dense_oracle"] is False
        assert opt.state["spla_product_context_row_count"] == 0

    def test_spla_disabled_dense_oracle_does_not_precheck_skip_streaming_products(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 2
        opt.spla_dense_oracle_enable = False
        opt.spla_segment_block_exact_enable = True

        class _Provider:
            def num_parameters(self):
                return 2

            def build_cache(self, _data, segments=None):
                return {}

            def residuals(self, _cache, _data, track_grad=True):
                return torch.zeros(1, dtype=dtype, device=device)

            def dense_jacobian(self, _data, *, dtype=None, device=None):
                return torch.ones(1, 2, dtype=dtype or torch.float64, device=device or torch.device("cpu"))

            def jvp(self, _cache, _v, out_dim=None):
                return torch.zeros(1, dtype=dtype, device=device)

            def vjp(self, _cache, _w, out_dim=None):
                return torch.zeros(2, dtype=dtype, device=device)

        provider = _Provider()

        class _RM:
            providers = [provider]
            dataloader = None
            weight = 1.0

            def batch_iter(self, _device):
                yield "batch"

            def _normalization_denominator(self, nres_total):
                return float(nres_total)

        opt.residual_modules = [_RM()]

        skip, reason = opt._spla_exact_block_precheck_should_skip(n=2, provs=[provider])

        assert skip is False
        assert reason == "ok"
        assert opt.state["spla_exact_block_precheck_native_unavailable_reason"].startswith(
            "provider_lacks_segment_block_normal"
        )
        assert opt.state["spla_exact_block_precheck_streaming_unavailable_reason"] is None

    def test_spla_product_context_failure_records_precise_reason(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 2
        opt.spla_dense_oracle_enable = False
        opt.state["lam"] = 0.0
        opt.state["_diag_Dlm"] = torch.ones(2, dtype=dtype, device=device)
        opt.state["spla_product_context_source"] = "stale_success"
        opt.state["spla_product_context_dense_oracle"] = True
        opt.state["spla_product_context_row_count"] = 123
        opt.state["spla_product_context_batch_count"] = 4

        class _Provider:
            def num_parameters(self):
                return 2

            def build_cache(self, _data, segments=None):
                return {}

            def residuals(self, _cache, _data, track_grad=True):
                return torch.zeros(1, dtype=dtype, device=device)

        provider = _Provider()

        class _RM:
            providers = [provider]
            dataloader = None
            weight = 1.0

            def batch_iter(self, _device):
                yield "batch"

            def _normalization_denominator(self, nres_total):
                return float(nres_total)

        opt.residual_modules = [_RM()]
        opt.provider_offsets = {id(provider): 0}

        with pytest.raises(RuntimeError, match="dense SPLA oracle disabled"):
            opt._spla_dense_product_context(n=2, dtype=dtype, device=device, enforce_row_cap=True)
        assert opt.state["spla_product_context_source"] == ""
        assert opt.state["spla_product_context_dense_oracle"] is False
        assert opt.state["spla_product_context_row_count"] == 0
        assert "dense SPLA oracle disabled" in opt.state["spla_product_context_unavailable_reason"]

        opt.state["spla_product_context_source"] = "stale_success"
        opt.state["spla_product_context_dense_oracle"] = True
        opt.state["spla_product_context_row_count"] = 123
        opt.state["spla_product_context_batch_count"] = 4
        with pytest.raises(RuntimeError, match="does not expose jvp/vjp streaming products"):
            opt._spla_streaming_product_context(n=2, dtype=dtype, device=device, enforce_row_cap=True)

        assert opt.state["spla_product_context_source"] == ""
        assert opt.state["spla_product_context_dense_oracle"] is False
        assert opt.state["spla_product_context_row_count"] == 0
        assert opt.state["spla_product_context_batch_count"] == 0
        assert "does not expose jvp/vjp streaming products" in opt.state["spla_product_context_unavailable_reason"]

        skip, reason = opt._spla_exact_block_precheck_should_skip(n=2, provs=[provider])
        assert skip is True
        assert "exact_products_unavailable" in reason
        assert "provider_lacks_jvp_vjp" in reason

    def test_spla_segment_block_preconditioner_matches_blocks_and_improves_pcg(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 4
        opt.spla_base = "segment_block"
        opt.state["lam"] = 0.25
        opt.state["_diag_Dlm"] = torch.ones(4, dtype=dtype, device=device)
        opt.state["_spla_diag_base"] = torch.tensor([3.25, 3.25, 4.25, 4.25], dtype=dtype, device=device)

        H0 = torch.tensor([[3.0, 2.4], [2.4, 3.0]], dtype=dtype, device=device)
        H1 = torch.tensor([[4.0, -3.2], [-3.2, 4.0]], dtype=dtype, device=device)
        Hblocks = torch.stack([H0, H1], dim=0).unsqueeze(0)
        cache = {"unit": True}

        class _Provider:
            def num_parameters(self):
                return 4

            def segment_block_normal(self, _cache, *, normalize=True):
                assert normalize is True
                return {
                    "blocks": Hblocks,
                    "segments": torch.tensor([0, 1], dtype=torch.long, device=device),
                    "Pseg": 2,
                    "num_outputs": 1,
                    "normalized": True,
                }

        pre = opt._spla_build_segment_block_precond(
            lambda x: x, 4, dtype, device, [_Provider()], [cache], [1.0]
        )

        assert pre is not None
        assert opt.state["spla_diag_source"] == "segment_block"
        assert opt.state["spla_base"] == "segment_block"

        rhs = torch.tensor([1.0, -0.5, 0.75, 2.0], dtype=dtype, device=device)
        H0d = H0 + 0.25 * torch.eye(2, dtype=dtype, device=device)
        H1d = H1 + 0.25 * torch.eye(2, dtype=dtype, device=device)
        expected = torch.cat([
            torch.linalg.solve(H0d, rhs[:2]),
            torch.linalg.solve(H1d, rhs[2:]),
        ])
        torch.testing.assert_close(pre(rhs), expected, rtol=1e-10, atol=1e-12)

        rhs_mat = torch.stack([rhs, 2.0 * rhs], dim=1)
        torch.testing.assert_close(pre(rhs_mat), torch.stack([expected, 2.0 * expected], dim=1), rtol=1e-10, atol=1e-12)

        opt.spla_base = "auto"
        pre_from_caller_diag = opt._spla_canonicalize_M_inv(
            torch.ones(4, dtype=dtype, device=device),
            lambda x: x,
            4,
            rhs,
            [_Provider()],
            [cache],
            [1.0],
        )
        assert opt.state["spla_base"] == "segment_block"
        torch.testing.assert_close(pre_from_caller_diag(rhs), expected, rtol=1e-10, atol=1e-12)

        A = torch.block_diag(H0d, H1d)
        b = torch.ones(4, dtype=dtype, device=device)
        jacobi = lambda X: (1.0 / torch.diag(A)).view(-1, 1) * X if X.dim() == 2 else (1.0 / torch.diag(A)) * X
        _x_jac, (its_jac, _res_jac) = opt._pcg_solve(
            b, A=A, M_inv=jacobi, rtol=1e-12, minit=1, maxit=20, track=True
        )
        _x_blk, (its_blk, _res_blk) = opt._pcg_solve(
            b, A=A, M_inv=pre, rtol=1e-12, minit=1, maxit=20, track=True
        )
        assert int(its_blk.item()) < int(its_jac.item())

    def test_spla_segment_block_preconditioner_sums_shared_provider_blocks_once(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 2
        opt.spla_base = "segment_block"
        opt.state["lam"] = 0.5
        opt.state["_diag_Dlm"] = torch.tensor([2.0, 3.0], dtype=dtype, device=device)
        opt.state["_spla_diag_base"] = torch.tensor([10.0, 12.0], dtype=dtype, device=device)

        H_a = torch.tensor([[2.0, 0.25], [0.25, 1.0]], dtype=dtype, device=device)
        H_b = torch.tensor([[1.5, -0.10], [-0.10, 3.0]], dtype=dtype, device=device)

        class _Provider:
            def num_parameters(self):
                return 2

            def segment_block_normal(self, cache, *, normalize=True):
                assert normalize is True
                H = cache["H"].reshape(1, 1, 2, 2)
                return {
                    "blocks": H,
                    "segments": torch.tensor([0], dtype=torch.long, device=device),
                    "Pseg": 2,
                    "num_outputs": 1,
                    "normalized": True,
                }

        provider = _Provider()
        opt.provider_offsets = {id(provider): 0}
        pre = opt._spla_build_segment_block_precond(
            lambda x: x,
            2,
            dtype,
            device,
            [provider, provider],
            [{"H": H_a}, {"H": H_b}],
            [1.0, 2.0],
        )

        assert pre is not None
        rhs = torch.tensor([0.75, -1.25], dtype=dtype, device=device)
        expected_block = H_a + 2.0 * H_b + torch.diag(0.5 * opt.state["_diag_Dlm"])
        expected = torch.linalg.solve(expected_block, rhs)
        torch.testing.assert_close(pre(rhs), expected, rtol=1e-10, atol=1e-12)
        assert opt.state["spla_segment_blocks"] == 1
        stored = opt.state["_spla_segment_parameter_blocks"][0]
        assert stored.metadata["provider_count"] == 2

    def test_spla_probe_directional_defect_uses_batched_matmat(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.spla_probe_samples = 4
        opt.uq_seed = 123
        opt.state["iter"] = 5

        n = 8
        Q = torch.randn(n, n, dtype=dtype, device=device)
        A = Q.T @ Q + 0.5 * torch.eye(n, dtype=dtype, device=device)
        diag_inv = 1.0 / torch.diag(A)

        class _Aop:
            def __init__(self, M):
                self.M = M
                self.matvec_calls = 0
                self.matmat_calls = 0

            def __call__(self, x):
                return self.matvec(x)

            def matvec(self, x):
                self.matvec_calls += 1
                return self.M @ x

            def matmat(self, X):
                self.matmat_calls += 1
                return self.M @ X

        Aop = _Aop(A)
        precond = lambda X: diag_inv.view(-1, 1) * X if X.dim() == 2 else diag_inv * X

        eta = opt._spla_probe_directional_defect_from_precond(
            Aop, precond, n=n, device=device, dtype=dtype, label="unit"
        )

        gen = torch.Generator(device=device)
        gen.manual_seed(int(opt.uq_seed) + 2654435761 * int(opt.state["iter"]) + 97)
        R = torch.randn(opt.spla_probe_samples, n, dtype=dtype, device=device, generator=gen).T.contiguous()
        X = diag_inv.view(-1, 1) * R
        D = R - A @ X
        MD = diag_inv.view(-1, 1) * D
        expected = torch.sqrt(
            ((D * MD).sum(dim=0)).clamp_min(0.0)
            / ((R * X).sum(dim=0)).clamp_min(opt.vtiny)
        ).max()

        assert eta == pytest.approx(float(expected.item()), rel=1e-12, abs=1e-12)
        assert Aop.matmat_calls == 1
        assert Aop.matvec_calls == 0
        assert opt.state["spla_unit_eta_dir_probe_batched"] is True
        assert opt.state["spla_unit_eta_dir_probe_samples"] == opt.spla_probe_samples

    def test_spla_probe_directional_defect_falls_back_for_vector_only_precond(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.spla_probe_samples = 3
        opt.uq_seed = 321
        opt.state["iter"] = 2

        n = 6
        A = torch.diag(torch.linspace(1.0, 2.0, n, dtype=dtype, device=device))
        A = A + 0.2 * torch.ones(n, n, dtype=dtype, device=device)
        diag_inv = 1.0 / torch.diag(A)

        class _Aop:
            def __init__(self, M):
                self.M = M
                self.matvec_calls = 0
                self.matmat_calls = 0

            def __call__(self, x):
                self.matvec_calls += 1
                return self.M @ x

            def matmat(self, X):
                self.matmat_calls += 1
                return self.M @ X

        class _VectorOnlyPrecond:
            def __call__(self, x):
                if x.dim() != 1:
                    raise RuntimeError("vector-only preconditioner")
                return diag_inv * x

        Aop = _Aop(A)
        eta = opt._spla_probe_directional_defect_from_precond(
            Aop, _VectorOnlyPrecond(), n=n, device=device, dtype=dtype, label="fallback"
        )

        gen = torch.Generator(device=device)
        gen.manual_seed(int(opt.uq_seed) + 2654435761 * int(opt.state["iter"]) + 97)
        R = torch.randn(opt.spla_probe_samples, n, dtype=dtype, device=device, generator=gen).T.contiguous()
        vals = []
        for j in range(opt.spla_probe_samples):
            rj = R[:, j]
            xj = diag_inv * rj
            dj = rj - A @ xj
            mdj = diag_inv * dj
            vals.append(torch.sqrt((dj * mdj).sum().clamp_min(0.0) / (rj * xj).sum().clamp_min(opt.vtiny)))
        expected = torch.stack(vals).max()

        assert eta == pytest.approx(float(expected.item()), rel=1e-12, abs=1e-12)
        assert Aop.matmat_calls == 0
        assert Aop.matvec_calls == opt.spla_probe_samples
        assert opt.state["spla_fallback_eta_dir_probe_batched"] is False

    def test_spla_responsibility_graph_basis_uses_mixture_cache(self, device, dtype):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 6
        opt.spla_model_family = "mixture"
        opt.spla_mixture_trim = 0.0
        opt.provider_offsets = {}

        gamma = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.8, 0.2, 0.0],
                [0.0, 0.2, 0.8],
                [0.0, 0.1, 0.9],
            ],
            dtype=dtype,
            device=device,
        )
        alpha = torch.full((3,), 1.0 / 3.0, dtype=dtype, device=device)
        J = torch.randn(4, 6, dtype=dtype, device=device)
        cache = {
            "alpha": alpha,
            "G": gamma / alpha.view(1, -1),
            "f": torch.ones(4, 1, dtype=dtype, device=device),
            "S": 3,
            "Pseg": 2,
        }

        class _Provider:
            base_model = type("_Base", (), {"num_segments": 3})()

            def num_parameters(self):
                return 6

            def vjp(self, _cache, row, out_dim=None):
                return (row.reshape(-1, 1).to(J) * J).sum(dim=0, keepdim=True)

        U = opt._spla_build_responsibility_graph_basis(
            2, device, dtype, provs_caches=([_Provider()], [cache])
        )

        assert U is not None
        assert U.shape == (6, 2)
        assert opt.state["spla_mixture_graph_cols"] == 2

    def test_spla_responsibility_graph_basis_rejects_multi_output_weights(self, device, dtype, capsys):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 6
        opt.spla_model_family = "mixture"
        opt.spla_mixture_trim = 0.0
        opt.provider_offsets = {}

        gamma = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.8, 0.2, 0.0],
                [0.0, 0.2, 0.8],
                [0.0, 0.1, 0.9],
            ],
            dtype=dtype,
            device=device,
        )
        alpha = torch.full((3,), 1.0 / 3.0, dtype=dtype, device=device)
        cache = {
            "alpha": alpha,
            "G": gamma / alpha.view(1, -1),
            "f": torch.ones(4, 1, dtype=dtype, device=device),
            "S": 3,
            "Pseg": 2,
        }

        class _Provider:
            base_model = type("_Base", (), {"num_segments": 3})()

            def num_parameters(self):
                return 6

            def _row_weights_from_cache(self, _cache):
                return torch.ones(4, 2, dtype=dtype, device=device)

            def vjp(self, _cache, row, out_dim=None):
                raise AssertionError("multi-output mixture graph basis should be skipped")

        U = opt._spla_build_responsibility_graph_basis(
            2, device, dtype, provs_caches=([_Provider()], [cache])
        )
        out = capsys.readouterr().out

        assert U is None
        assert "scalar-output PDF residuals only" in out
        assert "responsibility graph basis" in opt.state["spla_mixture_scalar_output_guard"]

    def test_spla_mixture_component_block_preconditioner_rejects_multi_output_jacobian(
        self,
        device,
        dtype,
        capsys,
    ):
        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = 4
        opt.spla_base = "component_block"
        opt.state["lam"] = 0.25
        opt.state["_diag_Dlm"] = torch.ones(4, dtype=dtype, device=device)
        opt.state["_spla_diag_base"] = torch.ones(4, dtype=dtype, device=device)

        J = torch.randn(3, 2, 4, dtype=dtype, device=device)
        cache = {
            "alpha": torch.tensor([0.5, 0.5], dtype=dtype, device=device),
            "G": torch.ones(3, 2, dtype=dtype, device=device),
            "f": torch.ones(3, 1, dtype=dtype, device=device),
            "S": 2,
            "Pseg": 2,
        }

        class _Provider:
            base_model = type("_Base", (), {"num_segments": 2})()

            def num_parameters(self):
                return 4

            def jacobian(self, _cache, out_dim=None):
                return J

            def _row_weights_from_cache(self, _cache):
                return None

        pre = opt._spla_build_mixture_component_block_precond(
            lambda x: x, 4, dtype, device, [_Provider()], [cache], [1.0]
        )
        out = capsys.readouterr().out

        assert pre is None
        assert "scalar-output PDF residuals only" in out
        assert "component-block preconditioner" in opt.state["spla_mixture_scalar_output_guard"]

    @pytest.mark.parametrize("model_name", ["P_Model", "T_Model"])
    def test_spla_mixture_helpers_accept_pdf_model_caches(self, model_name, device, dtype):
        from nestynet.adaptors.adaptors import SegmentedAdaptor
        from nestynet.nets.nestynet import NestyNet_Model

        model = NestyNet_Model(model_name, 1, 2, 3, 1.0, dtype, device, seg_width=1)
        provider = SegmentedAdaptor(model)
        provider.pre_block({"segments": provider._active_segments()})
        x = torch.randn(8, 2, dtype=dtype, device=device)
        y = torch.zeros(8, 1, dtype=dtype, device=device)
        cache = provider.build_cache((x, y))

        opt = self._make_dummy("minv", dtype=dtype, device=device)
        opt.total_parameters = provider.num_parameters()
        opt.spla_model_family = "mixture"
        opt.spla_base = "component_block"
        opt.spla_mixture_graph_cols = 2
        opt.state["lam"] = 0.1
        opt.state["_diag_Dlm"] = torch.ones(provider.num_parameters(), dtype=dtype, device=device)
        opt.state["_spla_diag_base"] = torch.ones(provider.num_parameters(), dtype=dtype, device=device)

        pre = opt._spla_build_mixture_component_block_precond(
            lambda z: z,
            provider.num_parameters(),
            dtype,
            device,
            [provider],
            [cache],
            [1.0],
        )
        U = opt._spla_build_responsibility_graph_basis(
            2, device, dtype, provs_caches=([provider], [cache])
        )

        assert pre is not None
        assert opt.state["spla_mixture_blocks"] == 3
        assert U is not None
        assert U.shape == (provider.num_parameters(), 2)


# =============================================================================
# Integration Tests with Full SPLA Pipeline
# =============================================================================

class TestSPLAIntegration:
    """
    Integration tests for the full SPLA preconditioning pipeline.
    """

    @pytest.mark.slow
    def test_spla_fitting_simple(self, device, dtype):
        """
        Test SPLA in a simple fitting problem.
        """
        import nestynet
        from nestynet.dataloader import PhysDataset
        from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

        # Generate synthetic data: y = sin(x)
        x = torch.linspace(-2, 2, 100, dtype=dtype, device=device).unsqueeze(1)
        y = torch.sin(x)

        dataset = PhysDataset(X_data=x.numpy(), y_data=y.numpy())
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=100, shuffle=False)

        # Create model
        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=1,
            Nx_size=1,
            num_segments=16,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        # Create a factory function that returns the ResidualsModule
        def residuals_factory(_):
            return ResidualsModule([adaptor], dataloader=dataloader, device=device)

        # Configure optimizer with SPLA
        cfg = LMConfig(
            LM_strategy='explicit',
            max_iter=50,
            verbose=False
        )
        opt = Predictive_LM_Optimizer(model.parameters(), [residuals_factory], cfg=cfg)
        opt.spla_enable = True
        opt.spla_rank = 32

        # Run optimization
        initial_loss = None
        final_loss = None
        for epoch in range(50):
            result = opt.step()
            # step() may return (loss, info) tuple or just loss
            loss = result[0] if isinstance(result, tuple) else result
            if torch.is_tensor(loss):
                loss = float(loss.item())
            else:
                loss = float(loss)

            if epoch == 0:
                initial_loss = loss
            final_loss = loss
            if opt.state.get('halt'):
                break

        # Should improve
        assert final_loss < initial_loss * 0.5, \
            f"SPLA fitting did not improve: {initial_loss:.6f} -> {final_loss:.6f}"

    def test_spla_hinge_columns_shape(self, device, dtype):
        """
        Test that spla_hinge_columns returns correct shape.
        """
        import nestynet

        model = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=2,
            Nx_size=3,
            num_segments=8,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )
        adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        x = torch.randn(16, 3, dtype=dtype, device=device)
        y = torch.randn(16, 2, dtype=dtype, device=device)
        cache = adaptor.build_cache((x, y, None))

        # Get hinge columns
        result = adaptor.spla_hinge_columns(cache, r=10, mode='curv')

        if result is not None:
            U = result[0] if isinstance(result, tuple) else result
            n_params = adaptor.num_parameters()

            assert U.shape[0] == n_params, \
                f"U should have {n_params} rows, got {U.shape[0]}"
            assert U.shape[1] <= 10, \
                f"U should have at most 10 columns, got {U.shape[1]}"


# =============================================================================
# Tests for legacy projected deflation
# =============================================================================

class TestLegacyProjectedDeflation:
    """
    Test the old private projected-deflation solver directly. The default SPLA
    coarse route uses fixed SPD balancing instead.
    """

    def test_legacy_projected_deflation_exact_solution(self, device, dtype, rng):
        """
        Legacy projected deflation should find the exact solution for a small system.
        """
        n, r = 20, 5

        # Create SPD matrix A
        H = torch.randn(n, n, dtype=dtype, device=device, generator=rng)
        A = H @ H.T + 0.1 * torch.eye(n, dtype=dtype, device=device)

        b = torch.randn(n, dtype=dtype, device=device, generator=rng)
        x_true = torch.linalg.solve(A, b)

        # Create deflation space from eigenvectors
        _, V = torch.linalg.eigh(A)
        Z = V[:, -r:]  # top r eigenvectors

        # Compute E_c = Z^T A Z and its Cholesky
        AZ = A @ Z
        E_c = Z.T @ AZ
        L = torch.linalg.cholesky(E_c)

        def solve_Ec(v):
            return torch.cholesky_solve(v.unsqueeze(1), L).squeeze(1)

        # Projectors
        def P(v):
            return v - AZ @ solve_Ec(Z.T @ v)

        def Q(v):
            return v - Z @ solve_Ec(Z.T @ (A @ v))

        # Solve projected system
        b_proj = P(b)

        # Simple CG on P A x = P b
        x = torch.zeros(n, dtype=dtype, device=device)
        r_vec = b_proj.clone()
        p = r_vec.clone()

        for _ in range(n):
            Ap = P(A @ p)
            alpha = torch.dot(r_vec, r_vec) / torch.dot(p, Ap)
            x = x + alpha * p
            r_new = r_vec - alpha * Ap
            if torch.linalg.norm(r_new) < 1e-10:
                break
            beta = torch.dot(r_new, r_new) / torch.dot(r_vec, r_vec)
            p = r_new + beta * p
            r_vec = r_new

        # Coarse correction
        x = Q(x) + Z @ solve_Ec(Z.T @ b)

        torch.testing.assert_close(x, x_true, rtol=1e-6, atol=1e-8)


def _make_spla_dummy(dtype, device):
    return TestDirectPredictorCertificate._make_dummy("minv", dtype=dtype, device=device)


def test_spla_mixin_has_class_docstring():
    from nestynet.optimizer.predictive_lm.spla import SPLAMixin

    assert SPLAMixin.__doc__
    assert "SPLA" in SPLAMixin.__doc__


def test_spla_legacy_aliases_override_default_canonical_values(device, dtype):
    opt = _make_spla_dummy(dtype, device)

    opt.spla_directional_probe_samples = 2
    opt.spla_probe_samples = 9
    assert opt._spla_cfg_alias_value("spla_directional_probe_samples", "spla_probe_samples", 2) == 9
    assert opt.state["spla_directional_probe_samples_source"] == "spla_probe_samples"

    opt.spla_gate_row_tol = 0.03
    opt.spla_rho_row_tol = 0.77
    assert opt._spla_cfg_alias_value("spla_gate_row_tol", "spla_rho_row_tol", 0.03) == pytest.approx(0.77)

    opt.spla_rank_grow_on_stall = True
    opt.spla_adapt_grow_on_stall = False
    assert opt._spla_cfg_alias_value("spla_rank_grow_on_stall", "spla_adapt_grow_on_stall", True) is False


def test_spla_build_u_accepts_collect_cache_triple(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 2
    opt.provider_offsets = {}
    opt.spla_eta = 0.0

    class _Provider:
        def num_parameters(self):
            return 2

        def spla_hinge_columns(self, _cache, r, mode="curv", weight_residual=True):
            return torch.eye(2, max(1, int(r)), dtype=dtype, device=device)[:, : int(r)]

    provider = _Provider()
    opt._spla_collect_provider_caches = lambda: ([provider], [{"cache": True}], [1.0])

    U = opt._spla_build_U(1)

    assert U is not None
    assert U.shape == (2, 1)
    torch.testing.assert_close(U[:, 0], torch.tensor([1.0, 0.0], dtype=dtype, device=device))


def test_spla_mode_base_does_not_enter_woodbury(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    n = 4
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device))
    b = torch.arange(1, n + 1, dtype=dtype, device=device)
    opt.total_parameters = n
    opt.spla_mode = "base"
    opt.spla_enable = True
    opt.spla_controller_enable = True
    opt.spla_direct_predictor_enable = False
    opt.spla_probe_samples = 0

    class _Provider:
        def num_parameters(self):
            return n

    provider = _Provider()
    opt._spla_compute_rho = lambda: ([provider], [{}], [1.0], 10.0, 10.0)
    opt._spla_canonicalize_M_inv = lambda *_args, **_kwargs: (lambda X: X)
    opt._spla_build_U = lambda *_args, **_kwargs: pytest.fail("base mode must not build Woodbury columns")

    x, (_its, _res) = opt._pcg_solve_SPLA(
        b,
        matvec=lambda y: A @ y,
        n=n,
        rtol=1e-12,
        maxit=20,
        minit=1,
        track=True,
    )

    torch.testing.assert_close(A @ x, b, rtol=1e-10, atol=1e-12)
    assert opt.state["spla_branch"] == "base"
    assert opt.state["spla_r_used"] == 0


def test_spla_exact_block_parameter_cap_routes_to_plain_pcg(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    n = 4
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device))
    b = torch.arange(1, n + 1, dtype=dtype, device=device)
    opt.total_parameters = n
    opt.spla_mode = "certified"
    opt.spla_enable = True
    opt.spla_controller_enable = True
    opt.spla_collision_preflight_enable = False
    opt.spla_exact_block_max_parameters = 3
    opt.spla_direct_predictor_enable = False
    opt.spla_probe_samples = 0

    class _Provider:
        def num_parameters(self):
            return n

    provider = _Provider()
    opt._spla_compute_rho = lambda: ([provider], [{}], [1.0], 0.0, 0.0)
    opt._spla_canonicalize_M_inv = lambda *_args, **_kwargs: pytest.fail("exact-block precheck must skip setup")

    x, (_its, _res) = opt._pcg_solve_SPLA(
        b,
        matvec=lambda y: A @ y,
        n=n,
        rtol=1e-12,
        maxit=20,
        minit=1,
        track=True,
    )

    torch.testing.assert_close(A @ x, b, rtol=1e-10, atol=1e-12)
    assert opt.state["spla_branch"] == "exact_block_precheck_plain_pcg"
    assert opt.state["spla_route_label"] == "exact_block_precheck_plain_pcg"
    assert opt.state["spla_controller_decision"] == "skip_spla"
    assert "parameter_cap_exceeded" in opt.state["spla_exact_block_precheck_reason"]


def test_spla_no_candidate_preflight_cooldown_routes_to_plain_pcg(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    n = 4
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device))
    b = torch.arange(1, n + 1, dtype=dtype, device=device)
    opt.total_parameters = n
    opt.spla_mode = "certified"
    opt.spla_enable = True
    opt.spla_controller_enable = True
    opt.spla_collision_preflight_enable = True
    opt.spla_collision_preflight_no_candidate_cooldown = 2
    opt.spla_generic_ritz_fallback = False
    opt.spla_recycle_enable = False
    opt.spla_broad_ritz_proposal_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_probe_samples = 0

    class _Provider:
        def num_parameters(self):
            return n

    calls = {"rho": 0, "preflight": 0, "base": 0}
    provider = _Provider()

    def compute_rho():
        calls["rho"] += 1
        return [provider], [{}], [1.0], 0.0, 0.0

    def preflight(**_kwargs):
        calls["preflight"] += 1
        return True, "no_collision_candidates"

    opt._spla_compute_rho = compute_rho
    opt._spla_geometry_preflight_should_skip = preflight
    opt._spla_build_collision_candidate_space = lambda *_args, **_kwargs: pytest.fail(
        "preflight no-candidate result should not rebuild collision geometry"
    )

    def exact_base(*_args, **_kwargs):
        calls["base"] += 1
        opt.state["spla_base"] = "segment_block"
        opt.state["spla_segment_block_exact"] = True
        opt.state["spla_active_base_kind"] = "exact_segment_block"
        return lambda X: X

    opt._spla_canonicalize_M_inv = exact_base

    x1, _ = opt._pcg_solve_SPLA(
        b,
        matvec=lambda y: A @ y,
        n=n,
        rtol=1e-12,
        maxit=20,
        minit=1,
        track=True,
    )
    torch.testing.assert_close(A @ x1, b, rtol=1e-10, atol=1e-12)
    assert calls == {"rho": 1, "preflight": 1, "base": 0}
    assert opt.state["spla_collision_preflight_reason"] == "no_collision_candidates"
    assert opt.state["spla_route_label"] == "geometry_preflight_plain_pcg"
    assert opt.state["spla_collision_preflight_no_candidate_cooldown_remaining"] == 2

    x2, _ = opt._pcg_solve_SPLA(
        b,
        matvec=lambda y: A @ y,
        n=n,
        rtol=1e-12,
        maxit=20,
        minit=1,
        track=True,
    )
    torch.testing.assert_close(A @ x2, b, rtol=1e-10, atol=1e-12)
    assert calls == {"rho": 1, "preflight": 1, "base": 0}
    assert opt.state["spla_collision_preflight_cooldown_used"] is True
    assert opt.state["spla_collision_preflight_reason"] == "no_collision_candidates_cooldown"
    assert opt.state["spla_route_label"] == "geometry_preflight_plain_pcg"
    assert opt.state["spla_collision_preflight_no_candidate_cooldown_remaining"] == 1


def test_spla_hard_schur_decline_then_no_candidate_preflight_routes_to_plain_pcg(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    n = 4
    A = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device))
    b = torch.arange(1, n + 1, dtype=dtype, device=device)
    opt.total_parameters = n
    opt.spla_mode = "certified"
    opt.spla_enable = True
    opt.spla_controller_enable = True
    opt.spla_unified_controller_enable = False
    opt.spla_hard_schur_enable = True
    opt.spla_hard_schur_base_pilot_enable = False
    opt.spla_collision_preflight_enable = True
    opt.spla_collision_preflight_no_candidate_cooldown = 2
    opt.spla_generic_ritz_fallback = False
    opt.spla_recycle_enable = False
    opt.spla_broad_ritz_proposal_enable = False
    opt.spla_direct_predictor_enable = False
    opt.spla_probe_samples = 0

    class _Provider:
        def num_parameters(self):
            return n

    provider = _Provider()
    calls = {"base": 0, "hard": 0, "preflight": 0}
    opt._spla_compute_rho = lambda: ([provider], [{}], [1.0], 0.0, 0.0)

    def canonicalize(*_args, **_kwargs):
        calls["base"] += 1
        opt.state["spla_base"] = "segment_block"
        opt.state["spla_segment_block_exact"] = True
        opt.state["spla_active_base_kind"] = "exact_segment_block"
        return lambda X: X

    def decline_hard(*_args, **_kwargs):
        calls["hard"] += 1
        reason = "cost_model_declined:predicted_base_cheaper"
        opt.state["spla_hard_schur_fallback_reason"] = reason
        opt._spla_arm_hard_schur_decline_cooldown(n=n, reason=reason)
        return None

    def preflight(**_kwargs):
        calls["preflight"] += 1
        return True, "no_collision_candidates"

    opt._spla_canonicalize_M_inv = canonicalize
    opt._spla_try_hard_schur_solve = decline_hard
    opt._spla_geometry_preflight_should_skip = preflight
    opt._spla_pcg_with_retry = lambda *_args, **_kwargs: pytest.fail(
        "hard-Schur decline with no candidates should not route through SPLA retry/base PCG"
    )

    x, _ = opt._pcg_solve_SPLA(
        b,
        matvec=lambda y: A @ y,
        n=n,
        rtol=1e-12,
        maxit=20,
        minit=1,
        track=True,
    )

    torch.testing.assert_close(A @ x, b, rtol=1e-10, atol=1e-12)
    assert calls == {"base": 1, "hard": 1, "preflight": 1}
    assert opt.state["spla_route_label"] == "geometry_preflight_plain_pcg"
    assert opt.state["spla_branch"] == "geometry_preflight_plain_pcg"
    assert opt.state["spla_hard_schur_fallback_reason"].startswith("cost_model_declined:")
    assert opt.state["spla_hard_schur_decline_cooldown_remaining"] == 2

    x2, _ = opt._pcg_solve_SPLA(
        b,
        matvec=lambda y: A @ y,
        n=n,
        rtol=1e-12,
        maxit=20,
        minit=1,
        track=True,
    )

    torch.testing.assert_close(A @ x2, b, rtol=1e-10, atol=1e-12)
    assert calls == {"base": 1, "hard": 1, "preflight": 1}
    assert opt.state["spla_route_label"] == "geometry_preflight_plain_pcg"
    assert opt.state["spla_route_reason"] == "no_collision_candidates_cooldown"
    assert opt.state["spla_hard_schur_fallback_reason"] == "cost_model_decline_cooldown"
    assert opt.state["spla_hard_schur_decline_cooldown_remaining"] == 1


def test_spla_dense_oracle_route_labels_are_explicit():
    from nestynet.optimizer.predictive_lm.spla import SPLAMixin

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {"spla_product_context_dense_oracle": True}

    opt._spla_set_route_label("analytic_collision_balancing", certified=True, reason="unit")

    assert opt.state["spla_route_label"] == "dense_oracle_analytic_collision_balancing"
    assert opt.state["spla_route_certified"] is True
    assert opt.state["spla_route_reason"] == "unit"


def test_spla_balancing_apply_timing_does_not_double_count_generic_precond(device, dtype):
    from nestynet.optimizer.predictive_lm.spla import SPLAMixin, _BalancingPrecond

    class _Dummy(SPLAMixin):
        pass

    opt = _Dummy()
    opt.state = {}
    opt._spla_timing_reset_last()

    base_wrapped = opt._spla_timed_precond(lambda X: X)
    _ = base_wrapped(torch.arange(1, 4, dtype=dtype, device=device))
    assert opt.state["spla_precond_apply_ms_last"] > 0.0
    assert opt.state["spla_base_precond_apply_ms_last"] > 0.0
    assert opt.state["spla_balancing_apply_ms_last"] == 0.0

    opt._spla_timing_reset_last()
    Z = torch.eye(3, 1, dtype=dtype, device=device)
    AZ = Z.clone()
    L = torch.ones(1, 1, dtype=dtype, device=device)
    precond = _BalancingPrecond(lambda X: X, Z, AZ, L)
    precond._timing_add = opt._spla_timing_add

    assert opt._spla_timed_precond(precond) is precond
    _ = opt._spla_timed_precond(precond)(torch.arange(1, 4, dtype=dtype, device=device))

    assert opt.state["spla_balancing_apply_ms_last"] > 0.0
    assert opt.state["spla_base_precond_apply_ms_last"] > 0.0
    assert opt.state["spla_precond_apply_ms_last"] == 0.0


def test_spla_collect_provider_caches_keeps_shared_provider_per_residual(device, dtype):
    import nestynet

    opt = _make_spla_dummy(dtype, device)
    opt.spla_batch_cap = 8
    opt.spla_synth_batch = 4
    opt.params = [torch.zeros(1, dtype=dtype, device=device)]

    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=1,
        Nx_size=1,
        num_segments=2,
        model_scale=0.1,
        dtype=dtype,
        device=device,
    )
    provider = nestynet.adaptors.SegmentedAdaptor(model)

    class _RM:
        def __init__(self, weight):
            self.providers = [provider]
            self.weight = weight
            self.dataloader = None

    opt.residual_modules = [_RM(1.0), _RM(2.5)]

    provs, caches, weights = opt._spla_collect_provider_caches()

    assert len(provs) == 2
    assert provs[0] is provider and provs[1] is provider
    assert len(caches) == 2
    assert weights == [1.0, 2.5]


def test_spla_high_rho_coarse_space_rank_prunes_duplicate_columns(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 4
    opt.spla_rank = 4
    opt.spla_rmin = 1
    opt.spla_prune_metric = "euclid"
    opt.spla_krylov_cols = 0
    opt.spla_coarse_rank_tol = 1e-12
    opt._spla_build_gate_graph_basis = lambda *args, **kwargs: None
    opt._spla_build_residual_krylov = lambda *args, **kwargs: None

    A = torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, device=device))
    b = torch.ones(4, dtype=dtype, device=device)
    v = torch.tensor([1.0, 2.0, 0.0, 0.0], dtype=dtype, device=device)
    extra = torch.stack([v, v], dim=1)

    coarse = opt._spla_build_high_rho_coarse_space(
        lambda X: A @ X,
        b,
        lambda X: X,
        force=True,
        extra_cols=extra,
        reason="unit",
    )

    assert coarse is not None
    assert coarse.Z.shape[1] == 1
    assert opt.state["spla_coarse_input_cols"] == 2
    assert opt.state["spla_coarse_input_rank"] == 1
    assert opt.state["spla_coarse_dependent_pruned"] == 1


def test_spla_balancing_uses_exact_coarse_cholesky_first(device, dtype):
    from nestynet.optimizer.predictive_lm.spla import CoarseSpace

    opt = _make_spla_dummy(dtype, device)
    A = torch.diag(torch.tensor([1.0, 3.0, 5.0], dtype=dtype, device=device))
    Z = torch.eye(3, 2, dtype=dtype, device=device)
    AZ = A @ Z
    coarse = CoarseSpace(Z=Z, AZ=AZ, theta=None, source="unit")

    pre = opt._spla_make_balancing_precond_impl(lambda X: A @ X, lambda X: X, coarse)

    assert pre is not None
    assert opt.state["spla_balancing_regularized_coarse_solve"] is False
    torch.testing.assert_close(pre(AZ), Z, rtol=1e-10, atol=1e-12)


def test_spla_certificate_mode_records_unavailable_not_certified(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.spla_certificate_mode = "full"

    opt._spla_record_overlap_certificate_status(rho_gate=1.25, block_count=3)

    assert opt.state["spla_certificate_available"] is False
    assert opt.state["spla_certificate_kind"] == "none"
    assert opt.state["spla_certificate_requested_kind"] == "full"
    assert "exact weighted residual-row Jacobian" in opt.state["spla_certificate_unavailable_reason"]


def test_spla_runtime_overlap_certificate_uses_exact_weighted_rows(device, dtype):
    from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 2
    opt.spla_certificate_mode = "full"
    opt.spla_certificate_build_graph = True
    opt.spla_exact_diagnostics_max_n = 10
    opt.state["lam"] = 0.25
    opt.state["_diag_Dlm"] = torch.ones(2, dtype=dtype, device=device)
    J = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=dtype, device=device)
    r = torch.tensor([0.2, -0.3, 0.4], dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False

        def num_parameters(self):
            return 2

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return J.to(dtype=dtype or J.dtype, device=device or J.device)

    class _RM:
        providers = [_Provider()]
        dataloader = None
        weight = 3.0

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return float(nres_total)

    opt.residual_modules = [_RM()]
    opt.provider_offsets = {id(opt.residual_modules[0].providers[0]): 0}
    opt.state["spla_base"] = "segment_block"
    opt.state["spla_segment_block_source"] = "exact_weighted_residual_rows"
    opt.state["_spla_segment_parameter_blocks"] = (
        SPLAParameterBlock(indices=torch.tensor([0], dtype=torch.long, device=device), identity=("s0",)),
        SPLAParameterBlock(indices=torch.tensor([1], dtype=torch.long, device=device), identity=("s1",)),
    )

    opt._spla_record_overlap_certificate_status(rho_gate=0.0, block_count=0)
    opt._spla_maybe_compute_overlap_certificate(n=2, dtype=dtype, device=device)

    assert opt.state["spla_certificate_available"] is True
    assert opt.state["spla_certificate_kind"] == "full"
    assert opt.state["spla_certificate_row_count"] == 3
    assert opt.state["spla_certificate_block_count"] == 2
    assert opt.state["spla_certificate_graph_available"] is True
    assert opt.state["spla_certificate_aggregate_available"] is True
    assert opt.state["spla_certificate_aggregate_block_count"] == 1
    assert opt.state["spla_rho_lev"] is not None
    assert opt.state["spla_defect_exact"] is not None
    assert opt.state["spla_certificate_unavailable_reason"] is None


def test_spla_runtime_overlap_certificate_respects_row_cap(device, dtype):
    from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 2
    opt.spla_certificate_mode = "full"
    opt.spla_certificate_max_rows = 2
    opt.state["lam"] = 0.25
    opt.state["_diag_Dlm"] = torch.ones(2, dtype=dtype, device=device)
    J = torch.eye(3, 2, dtype=dtype, device=device)
    r = torch.ones(3, dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False

        def num_parameters(self):
            return 2

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return J.to(dtype=dtype or J.dtype, device=device or J.device)

    class _RM:
        providers = [_Provider()]
        dataloader = None
        weight = 1.0

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return float(nres_total)

    opt.residual_modules = [_RM()]
    opt.provider_offsets = {id(opt.residual_modules[0].providers[0]): 0}
    opt.state["spla_base"] = "segment_block"
    opt.state["spla_segment_block_source"] = "exact_weighted_residual_rows"
    opt.state["_spla_segment_parameter_blocks"] = (
        SPLAParameterBlock(indices=torch.tensor([0], dtype=torch.long, device=device), identity=("s0",)),
        SPLAParameterBlock(indices=torch.tensor([1], dtype=torch.long, device=device), identity=("s1",)),
    )

    opt._spla_maybe_compute_overlap_certificate(n=2, dtype=dtype, device=device)

    assert opt.state["spla_certificate_available"] is False
    assert "row cap exceeded" in opt.state["spla_certificate_unavailable_reason"]


def test_spla_linearization_snapshot_writes_json_and_tensors(device, dtype, tmp_path):
    import json

    from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 2
    opt.state["lam"] = 0.25
    opt.state["_diag_Dlm"] = torch.ones(2, dtype=dtype, device=device)
    J = torch.tensor([[1.0, 0.0], [0.5, 2.0]], dtype=dtype, device=device)
    r = torch.zeros(2, dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False

        def num_parameters(self):
            return 2

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return J.to(dtype=dtype or J.dtype, device=device or J.device)

    provider = _Provider()

    class _RM:
        providers = [provider]
        dataloader = None
        weight = 1.0

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return 1.0

    opt.residual_modules = [_RM()]
    opt.provider_offsets = {id(provider): 0}
    opt.state["spla_base"] = "segment_block"
    opt.state["spla_segment_block_source"] = "exact_weighted_residual_rows"
    opt.state["_spla_segment_parameter_blocks"] = (
        SPLAParameterBlock(indices=torch.tensor([0], dtype=torch.long, device=device), identity=("s0",)),
        SPLAParameterBlock(indices=torch.tensor([1], dtype=torch.long, device=device), identity=("s1",)),
    )

    json_path, tensor_path = opt.save_spla_linearization_snapshot(tmp_path / "spla_snapshot", n=2, dtype=dtype, device=device)

    with open(json_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    tensors = torch.load(tensor_path, map_location="cpu")
    assert meta["n"] == 2
    assert meta["row_count"] == 2
    assert len(tensors["blocks"]) == 2
    torch.testing.assert_close(tensors["J_weighted"], J.cpu())


def test_spla_segment_certificate_partition_fails_closed_on_overlap(device, dtype):
    from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 3
    opt.state["spla_base"] = "segment_block"
    opt.state["_spla_segment_parameter_blocks"] = (
        SPLAParameterBlock(
            indices=torch.tensor([0, 1], dtype=torch.long, device=device),
            identity=("a",),
        ),
        SPLAParameterBlock(
            indices=torch.tensor([1, 2], dtype=torch.long, device=device),
            identity=("b",),
        ),
    )

    with pytest.raises(RuntimeError, match="overlap"):
        opt._spla_certificate_blocks(3, device)


def test_spla_certificate_refuses_sampled_segment_base(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 2
    opt.spla_certificate_mode = "full"
    opt.state["spla_base"] = "segment_block"
    opt.state["spla_segment_block_source"] = "provider_cache_sampled"
    opt.state["spla_segment_blocks"] = 1

    opt._spla_maybe_compute_overlap_certificate(n=2, dtype=dtype, device=device)

    assert opt.state["spla_certificate_available"] is False
    assert opt.state["spla_certificate_unavailable_reason"] == "active_base_is_not_exact_certificate_matrix"


def test_spla_certificate_refuses_caller_base(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 2
    opt.spla_certificate_mode = "full"
    opt.state["spla_base"] = "caller"

    opt._spla_maybe_compute_overlap_certificate(n=2, dtype=dtype, device=device)

    assert opt.state["spla_certificate_available"] is False
    assert opt.state["spla_certificate_unavailable_reason"] == "active_base_is_not_exact_certificate_matrix"


def test_spla_runtime_certificate_localizes_global_damping(device, dtype):
    from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock

    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 3
    opt.spla_certificate_mode = "full"
    opt.spla_exact_diagnostics_max_n = 4
    opt.state["last_bucket_amap"] = torch.tensor([0, 2], dtype=torch.long, device=device)
    opt.state["lam"] = 1.0
    opt.state["_diag_Dlm"] = torch.tensor([1e-6, 1.0, 1e-6], dtype=dtype, device=device)
    opt.state["spla_base"] = "segment_block"
    opt.state["spla_segment_block_source"] = "exact_weighted_residual_rows"
    opt.state["_spla_segment_parameter_blocks"] = (
        SPLAParameterBlock(indices=torch.tensor([0], dtype=torch.long, device=device), identity=("s0",)),
        SPLAParameterBlock(indices=torch.tensor([1], dtype=torch.long, device=device), identity=("s1",)),
    )
    J = torch.tensor([[1.0, 0.0, 1.0]], dtype=dtype, device=device)
    r = torch.zeros(1, dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False

        def num_parameters(self):
            return 3

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return J.to(dtype=dtype or J.dtype, device=device or J.device)

    provider = _Provider()

    class _RM:
        providers = [provider]
        dataloader = None
        weight = 1.0

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return 1.0

    opt.residual_modules = [_RM()]
    opt.provider_offsets = {id(provider): 0}

    opt._spla_maybe_compute_overlap_certificate(n=2, dtype=dtype, device=device)

    assert opt.state["spla_certificate_available"] is True
    assert opt.state["spla_defect_exact"] > 0.99


def test_spla_exact_segment_block_dedupes_distinct_shared_provider_spans(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 4
    opt.spla_base = "segment_block"
    opt.spla_segment_block_exact_enable = True
    opt.spla_segment_block_graph_aggregate_enable = False
    opt.state["lam"] = 0.25
    opt.state["_diag_Dlm"] = torch.ones(4, dtype=dtype, device=device)
    base = type("_Base", (), {"Nout_size": 1, "num_segments": 2})()
    J1 = torch.tensor([[1.0, 0.0, 0.5, 0.0]], dtype=dtype, device=device)
    J2 = torch.tensor([[0.0, 2.0, 0.0, -1.0]], dtype=dtype, device=device)
    r = torch.zeros(1, dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False
        base_model = base

        def __init__(self, J):
            self.J = J

        def num_parameters(self):
            return 4

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return self.J.to(dtype=dtype or self.J.dtype, device=device or self.J.device)

    p1 = _Provider(J1)
    p2 = _Provider(J2)

    class _RM:
        dataloader = None
        weight = 1.0

        def __init__(self, provider):
            self.providers = [provider]

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return 1.0

    opt.residual_modules = [_RM(p1), _RM(p2)]
    opt.provider_offsets = {id(p1): 0, id(p2): 0}

    pre = opt._spla_build_segment_block_precond(
        lambda z: z, 4, dtype, device, [p1, p2], [{}, {}], [1.0, 1.0]
    )

    assert pre is not None
    assert opt.state["spla_segment_block_exact"] is True
    assert opt.state["spla_segment_blocks"] == 2
    assert opt.state["spla_segment_block_exact_unavailable_reason"] is None
    rhs = torch.tensor([1.0, -1.0, 0.5, 2.0], dtype=dtype, device=device)
    J = torch.cat([J1, J2], dim=0)
    expected = torch.empty_like(rhs)
    for idx in (torch.tensor([0, 1], device=device), torch.tensor([2, 3], device=device)):
        H = J.index_select(1, idx).mT @ J.index_select(1, idx)
        H = H + 0.25 * torch.eye(2, dtype=dtype, device=device)
        expected.index_copy_(0, idx, torch.linalg.solve(H, rhs.index_select(0, idx)))
    torch.testing.assert_close(pre(rhs), expected, rtol=1e-10, atol=1e-12)


def test_spla_exact_segment_block_supports_local_solve_coordinates(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 4
    opt.spla_base = "segment_block"
    opt.spla_segment_block_exact_enable = True
    opt.spla_segment_block_graph_aggregate_enable = False
    opt.state["last_bucket_amap"] = torch.tensor([1, 2], dtype=torch.long, device=device)
    opt.state["lam"] = 0.5
    opt.state["_diag_Dlm"] = torch.ones(4, dtype=dtype, device=device)
    Jfull = torch.tensor(
        [[1.0, 2.0, 3.0, 0.0], [0.5, 1.0, 0.0, -2.0]],
        dtype=dtype,
        device=device,
    )
    r = torch.zeros(2, dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False
        base_model = type("_Base", (), {"Nout_size": 1, "num_segments": 2})()

        def num_parameters(self):
            return 4

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return Jfull.to(dtype=dtype or Jfull.dtype, device=device or Jfull.device)

    provider = _Provider()

    class _RM:
        providers = [provider]
        dataloader = None
        weight = 1.0

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return 1.0

    opt.residual_modules = [_RM()]
    opt.provider_offsets = {id(provider): 0}

    pre = opt._spla_build_segment_block_precond(
        lambda z: z, 2, dtype, device, [provider], [{}], [1.0]
    )

    assert pre is not None
    assert opt.state["spla_segment_block_exact"] is True
    assert opt.state["spla_segment_blocks"] == 2
    torch.testing.assert_close(
        opt.state["_spla_segment_parameter_blocks"][0].indices,
        torch.tensor([0], dtype=torch.long, device=device),
    )
    torch.testing.assert_close(
        opt.state["_spla_segment_parameter_blocks"][1].indices,
        torch.tensor([1], dtype=torch.long, device=device),
    )
    rhs = torch.tensor([1.25, -0.75], dtype=dtype, device=device)
    Jloc = Jfull[:, [1, 2]]
    expected = torch.empty_like(rhs)
    for idx in (torch.tensor([0], device=device), torch.tensor([1], device=device)):
        H = Jloc.index_select(1, idx).mT @ Jloc.index_select(1, idx)
        H = H + 0.5 * torch.eye(1, dtype=dtype, device=device)
        expected.index_copy_(0, idx, torch.linalg.solve(H, rhs.index_select(0, idx)))
    torch.testing.assert_close(pre(rhs), expected, rtol=1e-10, atol=1e-12)


def test_spla_exact_segment_block_preconditioner_uses_gamma_aggregates(device, dtype):
    opt = _make_spla_dummy(dtype, device)
    opt.total_parameters = 6
    opt.spla_base = "segment_block"
    opt.spla_segment_block_exact_enable = True
    opt.spla_segment_block_graph_aggregate_enable = True
    opt.spla_certificate_graph_aggregate_threshold = 0.0
    opt.state["lam"] = 0.5
    opt.state["_diag_Dlm"] = torch.ones(6, dtype=dtype, device=device)
    J = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    r = torch.zeros(2, dtype=dtype, device=device)

    class _Provider:
        uses_dataloader = False
        base_model = type("_Base", (), {"Nout_size": 1, "num_segments": 3})()

        def num_parameters(self):
            return 6

        def build_cache(self, _data, segments=None):
            return {}

        def residuals(self, _cache, _data, track_grad=True):
            return r

        def dense_jacobian(self, _data, *, dtype=None, device=None):
            return J.to(dtype=dtype or J.dtype, device=device or J.device)

    provider = _Provider()

    class _RM:
        providers = [provider]
        dataloader = None
        weight = 1.0

        def batch_iter(self, _device):
            yield "batch"

        def _normalization_denominator(self, nres_total):
            return 1.0

    opt.residual_modules = [_RM()]
    opt.provider_offsets = {id(provider): 0}

    pre = opt._spla_build_segment_block_precond(
        lambda z: z, 6, dtype, device, [provider], [{}], [1.0]
    )

    assert pre is not None
    assert opt.state["spla_segment_block_exact"] is True
    assert opt.state["spla_segment_block_graph_aggregate_used"] is True
    assert opt.state["spla_segment_blocks"] == 2
    assert opt.state["spla_segment_block_indexed"] is True
    block = opt.state["_spla_segment_parameter_blocks"][0]
    torch.testing.assert_close(
        block.indices,
        torch.tensor([0, 1, 4, 5], dtype=torch.long, device=device),
    )
    rhs = torch.tensor([1.0, -2.0, 3.0, 0.5, -0.25, 2.0], dtype=dtype, device=device)
    expected = torch.empty_like(rhs)
    for block in opt.state["_spla_segment_parameter_blocks"]:
        idx = block.indices
        H = J.index_select(1, idx).mT @ J.index_select(1, idx)
        H = H + 0.5 * torch.eye(int(idx.numel()), dtype=dtype, device=device)
        expected.index_copy_(0, idx, torch.linalg.solve(H, rhs.index_select(0, idx)))
    torch.testing.assert_close(pre(rhs), expected, rtol=1e-10, atol=1e-12)


# =============================================================================
# Run with: pytest tests/test_spla.py -v
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
