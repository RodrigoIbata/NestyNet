# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Tests for ActionAnglesAdaptor and ActionAngleResidualTransform.

These tests verify:
1. ActionAngleResidualTransform correctly computes residuals and derivatives
2. ActionAnglesAdaptor correctly integrates with the transform
3. JVP/VJP consistency for both fit_Js_only=True and fit_Js_only=False
"""

import pytest
import torch

import nestynet
from nestynet.adaptors.Hamiltonian_adaptors import (
    ActionAngleResidualTransform,
    ActionAnglesAdaptor,
)
from nestynet.default_setup import dtype, initialize_environment

initialize_environment(seed=42)


# ---------------------------------------------------------------------------
# ActionFinder mock for testing
# ---------------------------------------------------------------------------

class ActionFinderMock(torch.nn.Module):
    """Minimal ActionFinder for testing ActionAnglesAdaptor."""

    def __init__(self, num_segments=8, scale=0.1, device='cpu'):
        super().__init__()
        NPhase = 6
        Nout = 1

        self.tJ_model = nestynet.nets.NestyNet_Model(
            'tJ_Model', Nout, NPhase + NPhase // 2, num_segments, scale, dtype, device
        )
        self.base_model = self.tJ_model.tJ_Model
        self.num_segments = num_segments
        self.tJmodel_scale = 0.01
        self.iter_max = 100
        self.root_tolerance = 1.0e-8

    def forward(self, x):
        """
        Mock forward: given x = (θ', J'), return (θ, J).
        For testing, use a simplified Newton iteration.
        """
        td = x[..., :3]  # θ'
        Jp = x[..., 3:6]  # J'

        # Initial guess for J
        J = Jp.clone()

        for _ in range(self.iter_max):
            tdJ = torch.cat([td, J], -1)
            dG = self.base_model.grad(tdJ) * self.tJmodel_scale
            dG_dtd = dG[:, 0, :3]  # (B, 3)

            # F = J' - dG/dθ' - J = 0 => J' = dG/dθ' + J
            F = Jp - dG_dtd - J  # (B, 3)

            if F.abs().max() < self.root_tolerance:
                break

            # Newton step: J_new = J - (∂F/∂J)^{-1} F
            # ∂F/∂J = -d²G/dθ'dJ - I
            H = self.base_model.grad_grad(tdJ)[:, 0, :, :] * self.tJmodel_scale
            dF_dJ = -H[..., :3, 3:6] - torch.eye(3, device=x.device, dtype=x.dtype)

            # Solve dF_dJ @ dJ = -F
            dJ = torch.linalg.solve(dF_dJ, -F.unsqueeze(-1)).squeeze(-1)
            J = J + dJ

        # θ = dG/dJ
        tdJ = torch.cat([td, J], -1)
        dG = self.base_model.grad(tdJ) * self.tJmodel_scale
        theta = dG[:, 0, 3:6]  # (B, 3)

        return torch.cat([theta, J], -1)  # (B, 6)


@pytest.fixture
def device():
    return torch.device('cpu')


class TestActionAngleResidualTransform:
    """Tests for ActionAngleResidualTransform."""

    def test_fit_js_only_residuals(self, device):
        """Test residuals with fit_Js_only=True."""
        transform = ActionAngleResidualTransform(fit_Js_only=True)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device)

        r = transform.residuals(y, f)

        assert r.shape == (B, 3)
        assert transform.n_outputs == 3
        expected = y[..., 3:6] - f[..., 3:6]
        assert torch.allclose(r, expected)

    def test_full_residuals(self, device):
        """Test residuals with fit_Js_only=False."""
        transform = ActionAngleResidualTransform(fit_Js_only=False)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device)

        r = transform.residuals(y, f)

        assert r.shape == (B, 9)
        assert transform.n_outputs == 9

        expected_cos = torch.cos(y[..., :3]) - torch.cos(f[..., :3])
        expected_sin = torch.sin(y[..., :3]) - torch.sin(f[..., :3])
        expected_J = y[..., 3:6] - f[..., 3:6]
        expected = torch.cat([expected_cos, expected_sin, expected_J], dim=-1)

        assert torch.allclose(r, expected)

    def test_fit_js_only_jvp(self, device):
        """Test JVP with fit_Js_only=True."""
        transform = ActionAngleResidualTransform(fit_Js_only=True)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device)
        df = torch.randn(B, 6, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)
        jvp = transform.jvp(cache, df, None)

        assert jvp.shape == (B, 3)
        expected = -df[..., 3:6]
        assert torch.allclose(jvp, expected)

    def test_full_jvp(self, device):
        """Test JVP with fit_Js_only=False."""
        transform = ActionAngleResidualTransform(fit_Js_only=False)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device, requires_grad=True)
        df = torch.randn(B, 6, dtype=dtype, device=device)

        cache = transform.build_cache(y, f.detach())
        jvp_analytic = transform.jvp(cache, df, None)

        assert jvp_analytic.shape == (B, 9)

        # Verify against expected values
        sin_f = torch.sin(f[:, :3].detach())
        cos_f = torch.cos(f[:, :3].detach())
        expected_cos = sin_f * df[:, :3]
        expected_sin = -cos_f * df[:, :3]
        expected_J = -df[:, 3:6]
        expected = torch.cat([expected_cos, expected_sin, expected_J], dim=-1)

        assert torch.allclose(jvp_analytic, expected)

    def test_full_vjp_autograd_consistency(self, device):
        """Test VJP against autograd for full mode."""
        transform = ActionAngleResidualTransform(fit_Js_only=False)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device, requires_grad=True)
        w = torch.randn(B, 9, dtype=dtype, device=device)

        cache = transform.build_cache(y, f.detach())
        vjp_analytic = transform.vjp(cache, w, None)

        # Compute VJP via autograd
        r = transform.residuals(y, f)
        vjp_autograd = torch.autograd.grad(r, f, grad_outputs=w)[0]

        assert torch.allclose(vjp_analytic, vjp_autograd, atol=1e-10, rtol=1e-10)

    def test_fit_js_only_vjp_autograd_consistency(self, device):
        """Test VJP against autograd for fit_Js_only mode."""
        transform = ActionAngleResidualTransform(fit_Js_only=True)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device, requires_grad=True)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f.detach())
        vjp_analytic = transform.vjp(cache, w, None)

        # Compute VJP via autograd
        r = transform.residuals(y, f)
        vjp_autograd = torch.autograd.grad(r, f, grad_outputs=w)[0]

        assert torch.allclose(vjp_analytic, vjp_autograd, atol=1e-10, rtol=1e-10)

    def test_jvp_single_output(self, device):
        """Test JVP for individual output dimensions."""
        transform = ActionAngleResidualTransform(fit_Js_only=False)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device)
        df = torch.randn(B, 6, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)
        jvp_full = transform.jvp(cache, df, None)

        for k in range(9):
            jvp_k = transform.jvp(cache, df, out_dim=k)
            assert torch.allclose(jvp_k, jvp_full[:, k])

    def test_vjp_single_output(self, device):
        """Test VJP for individual output dimensions."""
        transform = ActionAngleResidualTransform(fit_Js_only=False)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device, requires_grad=True)

        cache = transform.build_cache(y, f.detach())

        for k in range(9):
            w_k = torch.randn(B, dtype=dtype, device=device)

            vjp_k = transform.vjp(cache, w_k, out_dim=k)

            # Compare with full VJP
            w_full = torch.zeros(B, 9, dtype=dtype, device=device)
            w_full[:, k] = w_k
            vjp_full = transform.vjp(cache, w_full, None)

            assert torch.allclose(vjp_k, vjp_full, atol=1e-10)

    def test_jvp_vjp_adjoint(self, device):
        """Test that <jvp(df), w> = <df, vjp(w)> (adjoint property)."""
        transform = ActionAngleResidualTransform(fit_Js_only=False)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device)
        df = torch.randn(B, 6, dtype=dtype, device=device)
        w = torch.randn(B, 9, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)

        jvp_result = transform.jvp(cache, df, None)  # (B, 9)
        vjp_result = transform.vjp(cache, w, None)    # (B, 6)

        # <jvp(df), w> should equal <df, vjp(w)>
        lhs = (jvp_result * w).sum()
        rhs = (df * vjp_result).sum()

        assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)

    def test_fit_js_only_jvp_vjp_adjoint(self, device):
        """Test adjoint property for fit_Js_only mode."""
        transform = ActionAngleResidualTransform(fit_Js_only=True)

        B = 16
        y = torch.randn(B, 6, dtype=dtype, device=device)
        f = torch.randn(B, 6, dtype=dtype, device=device)
        df = torch.randn(B, 6, dtype=dtype, device=device)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)

        jvp_result = transform.jvp(cache, df, None)  # (B, 3)
        vjp_result = transform.vjp(cache, w, None)    # (B, 6)

        lhs = (jvp_result * w).sum()
        rhs = (df * vjp_result).sum()

        assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10)


# ---------------------------------------------------------------------------
# ActionAnglesAdaptor JVP/Jacobian Consistency Tests
# ---------------------------------------------------------------------------

class TestActionAnglesAdaptorJVPJacobianConsistency:
    """
    Tests that verify JVP computed via analytic path matches J_r @ v
    (the explicit Jacobian stored in cache for direct_solve).
    """

    @pytest.fixture
    def action_finder(self, device):
        """Create an ActionFinder mock for testing."""
        return ActionFinderMock(num_segments=8, scale=0.1, device=device)

    @pytest.fixture
    def segments(self, action_finder):
        """Get all segments."""
        return torch.arange(action_finder.num_segments)

    def test_jvp_jacobian_consistency_fit_js_only(self, device, action_finder, segments):
        """Test JVP matches J_r @ v for fit_Js_only=True."""
        adaptor = ActionAnglesAdaptor(action_finder, fit_Js_only=True)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)
        data = (x, y)

        # Build cache with segments to get J_r
        cache = adaptor.build_cache(data, segments=segments)

        # Get the explicit Jacobian via adaptor method
        J_r = adaptor.jacobian(cache)  # (B, 3, P)
        P = J_r.size(-1)

        # Random tangent vector
        v = torch.randn(P, dtype=dtype, device=device)

        # Compute JVP via adaptor
        jvp_analytic = adaptor.jvp(cache, v, out_dim=None)  # (B, 3)

        # Compute JVP via explicit Jacobian: J_r @ v
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)  # (B, 3)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            f"JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_jvp_jacobian_consistency_full(self, device, action_finder, segments):
        """Test JVP matches J_r @ v for fit_Js_only=False."""
        adaptor = ActionAnglesAdaptor(action_finder, fit_Js_only=False)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)
        data = (x, y)

        # Build cache with segments to get J_r
        cache = adaptor.build_cache(data, segments=segments)

        # Get the explicit Jacobian via adaptor method
        J_r = adaptor.jacobian(cache)  # (B, 9, P)
        P = J_r.size(-1)

        # Random tangent vector
        v = torch.randn(P, dtype=dtype, device=device)

        # Compute JVP via adaptor
        jvp_analytic = adaptor.jvp(cache, v, out_dim=None)  # (B, 9)

        # Compute JVP via explicit Jacobian: J_r @ v
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)  # (B, 9)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            f"JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_vjp_jacobian_consistency_fit_js_only(self, device, action_finder, segments):
        """Test VJP matches J_r^T @ w for fit_Js_only=True via adjoint property."""
        adaptor = ActionAnglesAdaptor(action_finder, fit_Js_only=True)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)
        data = (x, y)

        # Build cache with segments to get J_r
        cache = adaptor.build_cache(data, segments=segments)

        # Get the explicit Jacobian via adaptor method
        J_r = adaptor.jacobian(cache)  # (B, 3, P)
        P = J_r.size(-1)

        # Random vectors
        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        # The adaptor returns VJP in OSTP format (O, P_per_output)
        # Verify adjoint property: <Jv, w> = <v, J^T w>
        # LHS: use JVP via adaptor
        jvp_result = adaptor.jvp(cache, v, out_dim=None)  # (B, 3)
        lhs = (jvp_result * w).sum()

        # RHS: use VJP via adaptor then flatten and dot with v
        vjp_result = adaptor.vjp(cache, w, out_dim=None)  # (O, P_per_output) in OSTP
        # Convert OSTP to flat by summing over outputs (the VJP accumulates gradients)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs)}"

    def test_vjp_jacobian_consistency_full(self, device, action_finder, segments):
        """Test VJP matches J_r^T @ w for fit_Js_only=False via adjoint property."""
        adaptor = ActionAnglesAdaptor(action_finder, fit_Js_only=False)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)
        data = (x, y)

        # Build cache with segments to get J_r
        cache = adaptor.build_cache(data, segments=segments)

        # Get the explicit Jacobian via adaptor method
        J_r = adaptor.jacobian(cache)  # (B, 9, P)
        P = J_r.size(-1)

        # Random vectors
        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 9, dtype=dtype, device=device)

        # Verify adjoint property: <Jv, w> = <v, J^T w>
        # LHS: use JVP via adaptor
        jvp_result = adaptor.jvp(cache, v, out_dim=None)  # (B, 9)
        lhs = (jvp_result * w).sum()

        # RHS: use VJP via adaptor
        vjp_result = adaptor.vjp(cache, w, out_dim=None)  # (O, P_per_output) in OSTP
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs)}"

    def test_jvp_per_output_consistency(self, device, action_finder, segments):
        """Test that per-output JVP matches full JVP slicing."""
        adaptor = ActionAnglesAdaptor(action_finder, fit_Js_only=False)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)
        data = (x, y)

        cache = adaptor.build_cache(data, segments=segments)
        J_r = adaptor.jacobian(cache)
        P = J_r.size(-1)
        v = torch.randn(P, dtype=dtype, device=device)

        # Full JVP
        jvp_full = adaptor.jvp(cache, v, out_dim=None)  # (B, 9)

        # Per-output JVP should match
        for k in range(9):
            jvp_k = adaptor.jvp(cache, v, out_dim=k)  # (B,)
            assert torch.allclose(jvp_k, jvp_full[:, k], atol=1e-10), \
                f"Per-output JVP mismatch at k={k}"

    def test_adjoint_property_with_jacobian(self, device, action_finder, segments):
        """Test <Jv, w> = <v, J^T w> using explicit Jacobian."""
        adaptor = ActionAnglesAdaptor(action_finder, fit_Js_only=False)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)
        data = (x, y)

        cache = adaptor.build_cache(data, segments=segments)
        J_r = adaptor.jacobian(cache)  # (B, 9, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 9, dtype=dtype, device=device)

        # <Jv, w>
        Jv = torch.einsum('bop,p->bo', J_r, v)
        lhs = (Jv * w).sum()

        # <v, J^T w>
        JTw = torch.einsum('bo,bop->p', w, J_r)
        rhs = (v * JTw).sum()

        assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10), \
            f"Adjoint property violation: {lhs} != {rhs}"
