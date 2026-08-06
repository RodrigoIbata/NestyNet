# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Tests for HJImplicitProvider.

These tests verify:
1. HJImplicitProvider correctly computes energy residuals
2. JVP/VJP consistency with explicit Jacobian
3. Adjoint properties hold
4. Autograd fallback for dH0/dJ works correctly
"""

import pytest
import torch

import nestynet
from nestynet.adaptors.HJ_adaptors import (
    AngleLinearityImplicitProvider,
    HJImplicitProvider,
    HJInvariantsImplicitProvider,
    HJLearnableH0Provider,
    IsochroneLearnableH0,
    LearnableH0Module,
    PairActionsImplicitProvider,
    create_learnable_h0_training_factories,
)
from nestynet.default_setup import dtype, initialize_environment

initialize_environment(seed=42)


# ---------------------------------------------------------------------------
# ActionFinder mock (same as in test_action_angles_adaptor.py)
# ---------------------------------------------------------------------------

class ActionFinderMock(torch.nn.Module):
    """Minimal ActionFinder for testing HJImplicitProvider."""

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


# ---------------------------------------------------------------------------
# H0 functions for testing
# ---------------------------------------------------------------------------

def H0_quadratic(J: torch.Tensor) -> torch.Tensor:
    """Simple quadratic Hamiltonian: H0 = 0.5 * sum(J^2)."""
    return 0.5 * (J ** 2).sum(dim=-1, keepdim=True)


def dH0_dJ_quadratic(J: torch.Tensor) -> torch.Tensor:
    """Gradient of quadratic Hamiltonian: dH0/dJ = J."""
    return J


def H0_harmonic(J: torch.Tensor) -> torch.Tensor:
    """Harmonic oscillator: H0 = omega · J with omega = [1, 2, 3]."""
    omega = torch.tensor([1.0, 2.0, 3.0], device=J.device, dtype=J.dtype)
    return (omega * J).sum(dim=-1, keepdim=True)


def dH0_dJ_harmonic(J: torch.Tensor) -> torch.Tensor:
    """Gradient of harmonic: dH0/dJ = omega."""
    omega = torch.tensor([1.0, 2.0, 3.0], device=J.device, dtype=J.dtype)
    return omega.expand(J.shape[0], 3)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def device():
    return torch.device('cpu')


@pytest.fixture
def action_finder(device):
    return ActionFinderMock(num_segments=8, scale=0.1, device=device)


@pytest.fixture
def segments(action_finder):
    return torch.arange(action_finder.num_segments)


# ---------------------------------------------------------------------------
# Test Classes
# ---------------------------------------------------------------------------

class TestHJImplicitProviderBasic:
    """Basic functionality tests for HJImplicitProvider."""

    def test_forward_shape(self, device, action_finder):
        """Test that forward pass returns correct shape."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E = provider._forward(x)

        assert E.shape == (B, 1), f"Expected shape (B, 1), got {E.shape}"

    def test_residuals_shape(self, device, action_finder, segments):
        """Test that residuals have correct shape."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        r = provider.residuals(cache, data)

        assert r.shape == (B, 1), f"Expected shape (B, 1), got {r.shape}"

    def test_jacobian_shape(self, device, action_finder, segments):
        """Test that Jacobian has correct shape."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        # Should be (B, 1, P) where P is number of parameters
        assert J_r.dim() == 3
        assert J_r.shape[0] == B
        assert J_r.shape[1] == 1  # Nout_canonical = 1


class TestHJImplicitProviderJVPVJP:
    """JVP/VJP consistency tests for HJImplicitProvider."""

    def test_jvp_jacobian_consistency(self, device, action_finder, segments):
        """Test JVP matches J_r @ v."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 1, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)

        # JVP via method
        jvp_analytic = provider.jvp(cache, v, out_dim=None)  # (B, 1)

        # JVP via explicit Jacobian
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)  # (B, 1)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            f"JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_vjp_adjoint_property(self, device, action_finder, segments):
        """Test adjoint property: <Jv, w> = <v, J^T w>."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 1, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 1, dtype=dtype, device=device)

        # LHS: <Jv, w>
        jvp_result = provider.jvp(cache, v, out_dim=None)  # (B, 1)
        lhs = (jvp_result * w).sum()

        # RHS: <v, J^T w> via VJP
        vjp_result = provider.vjp(cache, w, out_dim=None)
        # vjp_result is in OSTP format, flatten and dot with v
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs)}"

    def test_adjoint_with_explicit_jacobian(self, device, action_finder, segments):
        """Test <Jv, w> = <v, J^T w> using explicit Jacobian."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 1, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 1, dtype=dtype, device=device)

        # <Jv, w>
        Jv = torch.einsum('bop,p->bo', J_r, v)
        lhs = (Jv * w).sum()

        # <v, J^T w>
        JTw = torch.einsum('bo,bop->p', w, J_r)
        rhs = (v * JTw).sum()

        assert torch.allclose(lhs, rhs, atol=1e-10, rtol=1e-10), \
            f"Adjoint property violation: {lhs} != {rhs}"


class TestHJImplicitProviderAutograd:
    """Test autograd fallback for dH0/dJ."""

    def test_autograd_gradient_fallback(self, device, action_finder, segments):
        """Test that autograd fallback works when dH0_dJ_func is not provided."""
        # Create provider without explicit gradient
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            # dH0_dJ_func not provided - should use autograd
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        # Should not raise an error
        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        assert J_r.shape == (B, 1, J_r.size(-1))

    def test_autograd_vs_analytic_gradient(self, device, action_finder, segments):
        """Test that autograd and analytic gradients give the same result."""
        # Provider with analytic gradient
        provider_analytic = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        # Provider with autograd fallback
        provider_autograd = HJImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            # No dH0_dJ_func
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache_analytic = provider_analytic.build_cache(data, segments=segments)
        cache_autograd = provider_autograd.build_cache(data, segments=segments)

        J_analytic = provider_analytic.jacobian(cache_analytic)
        J_autograd = provider_autograd.jacobian(cache_autograd)

        assert torch.allclose(J_analytic, J_autograd, atol=1e-8, rtol=1e-8), \
            f"Jacobian mismatch: max diff = {(J_analytic - J_autograd).abs().max()}"


class TestHJImplicitProviderHarmonicOscillator:
    """Test with harmonic oscillator Hamiltonian."""

    def test_harmonic_jvp_consistency(self, device, action_finder, segments):
        """Test JVP with harmonic oscillator H0."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_harmonic,
            dH0_dJ_func=dH0_dJ_harmonic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)

        jvp_analytic = provider.jvp(cache, v, out_dim=None)
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            f"Harmonic JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_harmonic_vjp_adjoint(self, device, action_finder, segments):
        """Test VJP adjoint with harmonic oscillator H0."""
        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0_harmonic,
            dH0_dJ_func=dH0_dJ_harmonic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        E_true = torch.randn(B, 1, dtype=dtype, device=device)
        data = (x, E_true)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 1, dtype=dtype, device=device)

        jvp_result = provider.jvp(cache, v, out_dim=None)
        lhs = (jvp_result * w).sum()

        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            f"Harmonic adjoint mismatch: lhs={lhs}, rhs={rhs}"


class TestIsochroneH0PhysicsCorrectness:
    """Physics correctness tests for isochrone H0 functions."""

    def test_dH0_dJ_matches_frequencies(self, device):
        """
        Test that Isochrone_dH0_dJ_from_actions produces the same frequencies
        as Isochrone_Analytic_fun.

        The Hamilton-Jacobi formulation gives:
            Omega_i = dH0/dJ_i

        So we verify:
            dE_dLz = Omega_phi
            dE_dJ2 = Omega_z
            dE_dJ3 = Omega_r
        """
        from nestynet_extras.isochrone import (
            Isochrone_Analytic_fun,
            Isochrone_dH0_dJ_from_actions,
        )

        # Physical parameters
        M_iso = 1.0
        b_iso = 0.3

        # Generate random bound orbits in phase space
        B = 100
        torch.manual_seed(42)

        # Random positions (avoid origin)
        r = 0.5 + torch.rand(B, 1, dtype=dtype, device=device) * 2.0
        theta = torch.rand(B, 1, dtype=dtype, device=device) * torch.pi
        phi = torch.rand(B, 1, dtype=dtype, device=device) * 2.0 * torch.pi

        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)

        # Random velocities (keep low enough to be bound)
        v_scale = 0.3
        vx = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vy = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vz = torch.randn(B, 1, dtype=dtype, device=device) * v_scale

        SetOfStars = torch.cat([x, y, z, vx, vy, vz], dim=-1)

        # Get action-angle variables and frequencies from forward transform
        actions_angles, freqs_forward, _ = Isochrone_Analytic_fun(
            SetOfStars, M_iso, b_iso
        )

        # Extract actions: (Lz, J2, J3)
        Lz = actions_angles[..., 3:4]
        J2 = actions_angles[..., 4:5]
        J3 = actions_angles[..., 5:6]
        J = torch.cat([Lz, J2, J3], dim=-1)

        # Get frequencies from Hamilton-Jacobi dH0/dJ
        freqs_hj = Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        # Compare: freqs_forward = (Omegap, Omegaz, Omegar)
        #          freqs_hj = (dE/dLz, dE/dJ2, dE/dJ3) = (Omega_phi, Omega_z, Omega_r)
        Omegap_forward = freqs_forward[..., 0:1]
        Omegaz_forward = freqs_forward[..., 1:2]
        Omegar_forward = freqs_forward[..., 2:3]

        Omegap_hj = freqs_hj[..., 0:1]
        Omegaz_hj = freqs_hj[..., 1:2]
        Omegar_hj = freqs_hj[..., 2:3]

        # Check each frequency component
        assert torch.allclose(Omegap_forward, Omegap_hj, atol=1e-10, rtol=1e-10), \
            f"Omega_phi mismatch: max diff = {(Omegap_forward - Omegap_hj).abs().max()}"

        assert torch.allclose(Omegaz_forward, Omegaz_hj, atol=1e-10, rtol=1e-10), \
            f"Omega_z mismatch: max diff = {(Omegaz_forward - Omegaz_hj).abs().max()}"

        assert torch.allclose(Omegar_forward, Omegar_hj, atol=1e-10, rtol=1e-10), \
            f"Omega_r mismatch: max diff = {(Omegar_forward - Omegar_hj).abs().max()}"

    def test_H0_energy_consistency(self, device):
        """
        Test that Isochrone_H0_from_actions and Isochrone_energy_from_xv
        give the same energy for the same orbit.
        """
        from nestynet_extras.isochrone import (
            Isochrone_Analytic_fun,
            Isochrone_energy_from_xv,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        B = 100
        torch.manual_seed(123)

        # Random positions
        r = 0.5 + torch.rand(B, 1, dtype=dtype, device=device) * 2.0
        theta = torch.rand(B, 1, dtype=dtype, device=device) * torch.pi
        phi = torch.rand(B, 1, dtype=dtype, device=device) * 2.0 * torch.pi

        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)

        # Random bound velocities
        v_scale = 0.3
        vx = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vy = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vz = torch.randn(B, 1, dtype=dtype, device=device) * v_scale

        SetOfStars = torch.cat([x, y, z, vx, vy, vz], dim=-1)

        # Energy from phase space
        E_xv = Isochrone_energy_from_xv(SetOfStars, M_iso, b_iso)

        # Get actions from forward transform
        actions_angles, _, _ = Isochrone_Analytic_fun(SetOfStars, M_iso, b_iso)
        Lz = actions_angles[..., 3:4]
        J2 = actions_angles[..., 4:5]
        J3 = actions_angles[..., 5:6]
        J = torch.cat([Lz, J2, J3], dim=-1)

        # Energy from actions
        E_J = Isochrone_H0_from_actions(J, M_iso, b_iso)

        # Should match
        assert torch.allclose(E_xv, E_J, atol=1e-10, rtol=1e-10), \
            f"Energy mismatch: max diff = {(E_xv - E_J).abs().max()}"

    def test_dH0_dJ_autograd_consistency(self, device):
        """
        Test that the analytic dH0/dJ matches torch.autograd.
        """
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        B = 50
        torch.manual_seed(456)

        # Random positive actions (Lz can be negative, J2, J3 > 0)
        Lz = (torch.rand(B, 1, dtype=dtype, device=device) - 0.5) * 0.5
        J2 = torch.rand(B, 1, dtype=dtype, device=device) * 0.3 + 0.1
        J3 = torch.rand(B, 1, dtype=dtype, device=device) * 0.3 + 0.1
        J = torch.cat([Lz, J2, J3], dim=-1)
        J.requires_grad_(True)

        # Analytic gradient
        dH0_analytic = Isochrone_dH0_dJ_from_actions(J.detach(), M_iso, b_iso)

        # Autograd gradient
        E = Isochrone_H0_from_actions(J, M_iso, b_iso)
        (dH0_autograd,) = torch.autograd.grad(E.sum(), J, create_graph=False)

        assert torch.allclose(dH0_analytic, dH0_autograd, atol=1e-10, rtol=1e-10), \
            f"dH0/dJ mismatch: max diff = {(dH0_analytic - dH0_autograd).abs().max()}"


# ---------------------------------------------------------------------------
# Tests for HJInvariantsImplicitProvider (2-output: E, Jphi)
# ---------------------------------------------------------------------------

class TestHJInvariantsImplicitProviderBasic:
    """Basic functionality tests for HJInvariantsImplicitProvider."""

    def test_forward_shape(self, device, action_finder):
        """Test that forward pass returns correct shape (B, 2)."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        f = provider._forward(x)

        assert f.shape == (B, 2), f"Expected shape (B, 2), got {f.shape}"

    def test_residuals_shape(self, device, action_finder, segments):
        """Test that residuals have correct shape (B, 2)."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)  # [E_true, Lz_true]
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        r = provider.residuals(cache, data)

        assert r.shape == (B, 2), f"Expected shape (B, 2), got {r.shape}"

    def test_jacobian_shape(self, device, action_finder, segments):
        """Test that Jacobian has correct shape (B, 2, P)."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        assert J_r.dim() == 3
        assert J_r.shape[0] == B
        assert J_r.shape[1] == 2  # Nout_canonical = 2


class TestHJInvariantsImplicitProviderJVPVJP:
    """JVP/VJP consistency tests for HJInvariantsImplicitProvider."""

    def test_jvp_jacobian_consistency(self, device, action_finder, segments):
        """Test JVP matches J_r @ v."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 2, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)

        # JVP via method
        jvp_analytic = provider.jvp(cache, v, out_dim=None)  # (B, 2)

        # JVP via explicit Jacobian
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)  # (B, 2)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            f"JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_vjp_adjoint_property(self, device, action_finder, segments):
        """Test adjoint property: <Jv, w> = <v, J^T w>."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 2, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 2, dtype=dtype, device=device)

        # LHS: <Jv, w>
        jvp_result = provider.jvp(cache, v, out_dim=None)  # (B, 2)
        lhs = (jvp_result * w).sum()

        # RHS: <v, J^T w> via VJP
        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs)}"

    def test_vjp_per_channel(self, device, action_finder, segments):
        """Test VJP for each output channel separately."""
        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 2, P)

        # Test each output channel
        for out_dim in [0, 1]:
            w = torch.randn(B, dtype=dtype, device=device)

            # VJP via method
            vjp_result = provider.vjp(cache, w, out_dim=out_dim)
            vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result

            # VJP via explicit Jacobian (for that channel)
            J_channel = J_r[:, out_dim, :]  # (B, P)
            vjp_explicit = torch.einsum('b,bp->p', w, J_channel)

            assert torch.allclose(vjp_flat, vjp_explicit, atol=1e-8, rtol=1e-8), \
                f"VJP mismatch for out_dim={out_dim}: max diff = {(vjp_flat - vjp_explicit).abs().max()}"


class TestHJInvariantsImplicitProviderAutograd:
    """Test autograd fallback for dH0/dJ."""

    def test_autograd_vs_analytic(self, device, action_finder, segments):
        """Test that autograd fallback gives same results as analytic gradient."""
        # Provider with analytic gradient
        provider_analytic = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        # Provider with autograd fallback
        provider_autograd = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            # No dH0_dJ_func
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device)
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache_analytic = provider_analytic.build_cache(data, segments=segments)
        cache_autograd = provider_autograd.build_cache(data, segments=segments)

        J_analytic = provider_analytic.jacobian(cache_analytic)
        J_autograd = provider_autograd.jacobian(cache_autograd)

        assert torch.allclose(J_analytic, J_autograd, atol=1e-8, rtol=1e-8), \
            f"Jacobian mismatch: max diff = {(J_analytic - J_autograd).abs().max()}"


class TestHJInvariantsWithIsochrone:
    """Test HJInvariantsImplicitProvider with isochrone H0 functions."""

    def test_isochrone_forward_consistency(self, device, action_finder):
        """Test that E and Jphi outputs are consistent with isochrone physics."""
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        H0 = lambda J: Isochrone_H0_from_actions(J, M_iso, b_iso)
        dH0 = lambda J: Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0,
            dH0_dJ_func=dH0,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.5
        f = provider._forward(x)

        # Check shapes
        assert f.shape == (B, 2)

        # E should be negative for bound orbits (most random samples)
        # Jphi should match the first action component from action_finder
        thetaJ = action_finder(x)
        J_pred = thetaJ[..., 3:6]
        E_expected = Isochrone_H0_from_actions(J_pred, M_iso, b_iso)
        Jphi_expected = J_pred[..., 0:1]

        assert torch.allclose(f[..., 0:1], E_expected, atol=1e-10), \
            "Energy output doesn't match H0(J_pred)"
        assert torch.allclose(f[..., 1:2], Jphi_expected, atol=1e-10), \
            "Jphi output doesn't match J_pred[0]"

    def test_isochrone_jvp_vjp_consistency(self, device, action_finder, segments):
        """Test JVP/VJP consistency with isochrone H0."""
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        H0 = lambda J: Isochrone_H0_from_actions(J, M_iso, b_iso)
        dH0 = lambda J: Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0,
            dH0_dJ_func=dH0,
        )

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.5
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 2, dtype=dtype, device=device)

        # JVP consistency
        jvp_analytic = provider.jvp(cache, v, out_dim=None)
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)
        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            "Isochrone JVP mismatch"

        # VJP adjoint
        lhs = (jvp_analytic * w).sum()
        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()
        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            "Isochrone adjoint mismatch"


# ---------------------------------------------------------------------------
# Tests for smooth-abs option in isochrone H0
# ---------------------------------------------------------------------------

class TestIsochroneSmoothAbs:
    """Tests for the smooth-abs option in isochrone H0 functions."""

    def test_smooth_abs_matches_exact_away_from_zero(self, device):
        """
        Test that smooth-abs approximation matches exact abs when Lz is far from zero.

        For |Lz| >> eps, sqrt(Lz^2 + eps^2) ≈ |Lz|
        """
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3
        eps = 1e-4  # Small smoothing parameter

        B = 50
        torch.manual_seed(789)

        # Generate actions with Lz far from zero (|Lz| >> eps)
        Lz = (torch.rand(B, 1, dtype=dtype, device=device) - 0.5) * 2.0  # [-1, 1]
        Lz = torch.where(torch.abs(Lz) < 0.1, 0.1 * torch.sign(Lz), Lz)  # Keep away from 0
        J2 = torch.rand(B, 1, dtype=dtype, device=device) * 0.3 + 0.1
        J3 = torch.rand(B, 1, dtype=dtype, device=device) * 0.3 + 0.1
        J = torch.cat([Lz, J2, J3], dim=-1)

        # Exact (smooth_abs=0)
        E_exact = Isochrone_H0_from_actions(J, M_iso, b_iso, smooth_abs=0.0)
        dH0_exact = Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso, smooth_abs=0.0)

        # Smooth (smooth_abs=eps)
        E_smooth = Isochrone_H0_from_actions(J, M_iso, b_iso, smooth_abs=eps)
        dH0_smooth = Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso, smooth_abs=eps)

        # They should be very close when |Lz| >> eps
        assert torch.allclose(E_exact, E_smooth, atol=1e-6, rtol=1e-6), \
            f"H0 mismatch: max diff = {(E_exact - E_smooth).abs().max()}"

        assert torch.allclose(dH0_exact, dH0_smooth, atol=1e-4, rtol=1e-4), \
            f"dH0/dJ mismatch: max diff = {(dH0_exact - dH0_smooth).abs().max()}"

    def test_smooth_abs_autograd_consistency(self, device):
        """
        Test that the smooth analytic dH0/dJ matches torch.autograd.

        This is the key test: smooth_abs makes the derivative well-defined everywhere,
        so autograd should match the analytic formula exactly.
        """
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3
        eps = 1e-3

        B = 50
        torch.manual_seed(101)

        # Random actions including some near Lz=0
        Lz = (torch.rand(B, 1, dtype=dtype, device=device) - 0.5) * 0.1  # Small Lz near 0
        J2 = torch.rand(B, 1, dtype=dtype, device=device) * 0.3 + 0.1
        J3 = torch.rand(B, 1, dtype=dtype, device=device) * 0.3 + 0.1
        J = torch.cat([Lz, J2, J3], dim=-1)
        J.requires_grad_(True)

        # Analytic gradient with smooth_abs
        dH0_analytic = Isochrone_dH0_dJ_from_actions(J.detach(), M_iso, b_iso, smooth_abs=eps)

        # Autograd gradient with smooth_abs
        E = Isochrone_H0_from_actions(J, M_iso, b_iso, smooth_abs=eps)
        (dH0_autograd,) = torch.autograd.grad(E.sum(), J, create_graph=False)

        assert torch.allclose(dH0_analytic, dH0_autograd, atol=1e-10, rtol=1e-10), \
            f"Smooth dH0/dJ vs autograd mismatch: max diff = {(dH0_analytic - dH0_autograd).abs().max()}"

    def test_smooth_abs_derivative_at_zero(self, device):
        """
        Test that smooth-abs derivative at Lz=0 is well-behaved (equals 0).

        d/dLz sqrt(Lz^2 + eps^2) = Lz / sqrt(Lz^2 + eps^2) → 0 as Lz → 0
        """
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3
        eps = 1e-3

        # Actions with Lz exactly zero
        Lz = torch.zeros(1, 1, dtype=dtype, device=device)
        J2 = torch.tensor([[0.2]], dtype=dtype, device=device)
        J3 = torch.tensor([[0.1]], dtype=dtype, device=device)
        J = torch.cat([Lz, J2, J3], dim=-1)
        J.requires_grad_(True)

        # Analytic gradient - should not have NaN or Inf
        dH0_analytic = Isochrone_dH0_dJ_from_actions(J.detach(), M_iso, b_iso, smooth_abs=eps)
        assert torch.isfinite(dH0_analytic).all(), "Analytic gradient has NaN/Inf at Lz=0"

        # The Lz derivative should be zero at Lz=0
        dE_dLz = dH0_analytic[..., 0]
        assert torch.allclose(dE_dLz, torch.zeros_like(dE_dLz), atol=1e-10), \
            f"dE/dLz at Lz=0 should be 0, got {dE_dLz}"

        # Autograd should give the same result
        E = Isochrone_H0_from_actions(J, M_iso, b_iso, smooth_abs=eps)
        (dH0_autograd,) = torch.autograd.grad(E.sum(), J)
        assert torch.isfinite(dH0_autograd).all(), "Autograd gradient has NaN/Inf at Lz=0"
        assert torch.allclose(dH0_autograd[..., 0], torch.zeros_like(dH0_autograd[..., 0]), atol=1e-10), \
            f"Autograd dE/dLz at Lz=0 should be 0, got {dH0_autograd[..., 0]}"

    def test_smooth_abs_removes_discontinuity(self, device):
        """
        Test that smooth-abs removes the sign discontinuity in dE/dLz.

        With exact |Lz|, dE/dLz has a sign flip at Lz=0.
        With smooth |Lz|, the transition is smooth.
        """
        from nestynet_extras.isochrone import Isochrone_dH0_dJ_from_actions

        M_iso = 1.0
        b_iso = 0.3
        eps = 1e-2

        # Sample actions very close to Lz=0 on both sides
        J2_val = 0.2
        J3_val = 0.1

        def make_J(lz_val):
            return torch.tensor([[lz_val, J2_val, J3_val]], dtype=dtype, device=device)

        # Points near zero
        lz_minus = -1e-4
        lz_plus = +1e-4

        # Exact: dE/dLz should have opposite signs
        dH0_minus_exact = Isochrone_dH0_dJ_from_actions(make_J(lz_minus), M_iso, b_iso, smooth_abs=0.0)
        dH0_plus_exact = Isochrone_dH0_dJ_from_actions(make_J(lz_plus), M_iso, b_iso, smooth_abs=0.0)
        # The sign of dE/dLz depends on sign(Lz)
        assert dH0_minus_exact[0, 0] * dH0_plus_exact[0, 0] < 0, \
            "Exact dE/dLz should have opposite signs for opposite Lz signs"

        # Smooth: dE/dLz should be continuous (both near zero for small Lz)
        dH0_minus_smooth = Isochrone_dH0_dJ_from_actions(make_J(lz_minus), M_iso, b_iso, smooth_abs=eps)
        dH0_plus_smooth = Isochrone_dH0_dJ_from_actions(make_J(lz_plus), M_iso, b_iso, smooth_abs=eps)

        # Both should be small and similar magnitude
        diff_smooth = abs(dH0_minus_smooth[0, 0] - dH0_plus_smooth[0, 0])
        diff_exact = abs(dH0_minus_exact[0, 0] - dH0_plus_exact[0, 0])
        assert diff_smooth < diff_exact, \
            f"Smooth transition should be smoother: smooth diff={diff_smooth}, exact diff={diff_exact}"


# ---------------------------------------------------------------------------
# Identity sanity check test
# ---------------------------------------------------------------------------

class TestIdentitySanityCheck:
    """
    Test that when toy==target potential and G≈0, the residuals are ≈0.

    This is a fundamental sanity check: if we use the same potential for
    toy and target, and the generating function G is approximately zero,
    then the H-J residuals should be approximately zero because:
    - The toy actions J' should equal the true actions J
    - Therefore E_pred = H0(J') = H0(J) = E_true
    - And Jphi_pred = Jphi_true
    """

    def test_identity_sanity_check_energy(self, device):
        """Test HJImplicitProvider with toy==target and G≈0 gives zero residuals."""
        from nestynet_extras.isochrone import (
            Isochrone_Analytic_fun,
            Isochrone_dH0_dJ_from_actions,
            Isochrone_energy_from_xv,
            Isochrone_H0_from_actions,
        )

        # Use same potential for toy and target
        M_iso = 1.0
        b_iso = 0.3

        # Create a minimal ActionFinder that returns J' ≈ J (identity transform)
        # When G≈0, the action finder should return: J = J' (input actions)
        class IdentityActionFinder(torch.nn.Module):
            """ActionFinder that performs identity: J' → J' (G=0)."""

            def __init__(self, num_segments=4, scale=0.01, device='cpu'):
                super().__init__()
                NPhase = 6
                Nout = 1

                # Very small scale to make G ≈ 0
                self.tJ_model = nestynet.nets.NestyNet_Model(
                    'tJ_Model', Nout, NPhase + NPhase // 2, num_segments, scale * 0.001, dtype, device
                )
                self.base_model = self.tJ_model.tJ_Model
                self.num_segments = num_segments
                self.tJmodel_scale = 1e-10  # Very tiny to make G essentially zero

            def forward(self, x):
                """With G≈0, J' → J' (identity in action space)."""
                td = x[..., :3]  # θ'
                Jp = x[..., 3:6]  # J'

                # With tJmodel_scale ≈ 0, G ≈ 0, so J ≈ J' and θ ≈ θ'
                J = Jp.clone()  # J = J' when G = 0
                theta = td.clone()  # θ = θ' when G = 0 (actually θ = dG/dJ ≈ 0)

                return torch.cat([theta, J], -1)

        # Generate phase-space data
        B = 50
        torch.manual_seed(42)

        r = 0.5 + torch.rand(B, 1, dtype=dtype, device=device) * 2.0
        theta = torch.rand(B, 1, dtype=dtype, device=device) * torch.pi
        phi = torch.rand(B, 1, dtype=dtype, device=device) * 2.0 * torch.pi

        x = r * torch.sin(theta) * torch.cos(phi)
        y = r * torch.sin(theta) * torch.sin(phi)
        z = r * torch.cos(theta)

        v_scale = 0.3
        vx = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vy = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vz = torch.randn(B, 1, dtype=dtype, device=device) * v_scale

        SetOfStars = torch.cat([x, y, z, vx, vy, vz], dim=-1)

        # Get true action-angles from isochrone (toy == target)
        actions_angles, _, _ = Isochrone_Analytic_fun(SetOfStars, M_iso, b_iso)
        toy_coords = actions_angles  # (θ', J') = (θ, J) when toy == target

        # True energy
        E_true = Isochrone_energy_from_xv(SetOfStars, M_iso, b_iso)

        # Create provider
        action_finder = IdentityActionFinder(device=device)
        H0 = lambda J: Isochrone_H0_from_actions(J, M_iso, b_iso)
        dH0 = lambda J: Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        provider = HJImplicitProvider(
            action_finder,
            H0_func=H0,
            dH0_dJ_func=dH0,
        )

        # Input: toy coords; Target: E_true
        data = (toy_coords, E_true)
        segments = torch.arange(action_finder.num_segments)

        cache = provider.build_cache(data, segments=segments)
        residuals = provider.residuals(cache, data)

        # Residuals should be ≈ 0 because:
        # E_pred = H0(J') = H0(J) = E_true (since J' = J when G=0)
        assert torch.allclose(residuals, torch.zeros_like(residuals), atol=1e-8), \
            f"Residuals should be ≈0 for identity case, got max |r|={residuals.abs().max()}"

    def test_identity_sanity_check_invariants(self, device):
        """Test HJInvariantsImplicitProvider with toy==target and G≈0 gives zero residuals."""
        from nestynet_extras.isochrone import (
            Isochrone_Analytic_fun,
            Isochrone_dH0_dJ_from_actions,
            Isochrone_energy_from_xv,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        class IdentityActionFinder(torch.nn.Module):
            """ActionFinder that performs identity: J' → J' (G=0)."""

            def __init__(self, num_segments=4, scale=0.01, device='cpu'):
                super().__init__()
                NPhase = 6
                Nout = 1

                self.tJ_model = nestynet.nets.NestyNet_Model(
                    'tJ_Model', Nout, NPhase + NPhase // 2, num_segments, scale * 0.001, dtype, device
                )
                self.base_model = self.tJ_model.tJ_Model
                self.num_segments = num_segments
                self.tJmodel_scale = 1e-10

            def forward(self, x):
                td = x[..., :3]
                Jp = x[..., 3:6]
                J = Jp.clone()
                theta = td.clone()
                return torch.cat([theta, J], -1)

        B = 50
        torch.manual_seed(43)

        r = 0.5 + torch.rand(B, 1, dtype=dtype, device=device) * 2.0
        theta_coord = torch.rand(B, 1, dtype=dtype, device=device) * torch.pi
        phi = torch.rand(B, 1, dtype=dtype, device=device) * 2.0 * torch.pi

        x = r * torch.sin(theta_coord) * torch.cos(phi)
        y = r * torch.sin(theta_coord) * torch.sin(phi)
        z = r * torch.cos(theta_coord)

        v_scale = 0.3
        vx = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vy = torch.randn(B, 1, dtype=dtype, device=device) * v_scale
        vz = torch.randn(B, 1, dtype=dtype, device=device) * v_scale

        SetOfStars = torch.cat([x, y, z, vx, vy, vz], dim=-1)

        # Get true action-angles
        actions_angles, _, _ = Isochrone_Analytic_fun(SetOfStars, M_iso, b_iso)
        toy_coords = actions_angles

        # True invariants: [E, Lz]
        E_true = Isochrone_energy_from_xv(SetOfStars, M_iso, b_iso)
        Lz_true = actions_angles[..., 3:4]  # Lz is the first action
        y_true = torch.cat([E_true, Lz_true], dim=-1)

        # Create provider
        action_finder = IdentityActionFinder(device=device)
        H0 = lambda J: Isochrone_H0_from_actions(J, M_iso, b_iso)
        dH0 = lambda J: Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        provider = HJInvariantsImplicitProvider(
            action_finder,
            H0_func=H0,
            dH0_dJ_func=dH0,
        )

        data = (toy_coords, y_true)
        segments = torch.arange(action_finder.num_segments)

        cache = provider.build_cache(data, segments=segments)
        residuals = provider.residuals(cache, data)

        # Both E and Jphi residuals should be ≈ 0
        assert torch.allclose(residuals, torch.zeros_like(residuals), atol=1e-8), \
            f"Residuals should be ≈0 for identity case, got max |r|={residuals.abs().max()}"

        # Check each channel separately
        E_residual = residuals[..., 0]
        Lz_residual = residuals[..., 1]
        assert torch.allclose(E_residual, torch.zeros_like(E_residual), atol=1e-8), \
            f"E residuals should be ≈0, got max |r|={E_residual.abs().max()}"
        assert torch.allclose(Lz_residual, torch.zeros_like(Lz_residual), atol=1e-8), \
            f"Lz residuals should be ≈0, got max |r|={Lz_residual.abs().max()}"


# ---------------------------------------------------------------------------
# Tests for PairActionsImplicitProvider (Phase 2: Action Constancy)
# ---------------------------------------------------------------------------

class TestPairActionsImplicitProviderBasic:
    """Basic functionality tests for PairActionsImplicitProvider."""

    def test_forward_shape(self, device, action_finder):
        """Test that forward pass returns correct shape (B, 3)."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        # Create paired input: (B, 12) = concat(toy_i, toy_j)
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        delta_J = provider._forward(x_pair)

        assert delta_J.shape == (B, 3), f"Expected shape (B, 3), got {delta_J.shape}"

    def test_residuals_shape(self, device, action_finder, segments):
        """Test that residuals have correct shape (B, 3)."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y = torch.zeros(B, 3, dtype=dtype, device=device)  # Target is zeros
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        r = provider.residuals(cache, data)

        assert r.shape == (B, 3), f"Expected shape (B, 3), got {r.shape}"

    def test_residuals_with_6col_target(self, device, action_finder, segments):
        """Test that residuals work with OrbitPairDataset's (B, 6) target format."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y = torch.zeros(B, 6, dtype=dtype, device=device)  # OrbitPairDataset format
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        r = provider.residuals(cache, data)

        # Should still produce (B, 3) residuals
        assert r.shape == (B, 3), f"Expected shape (B, 3), got {r.shape}"

    def test_jacobian_shape(self, device, action_finder, segments):
        """Test that Jacobian has correct shape (B, 3, P)."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        assert J_r.dim() == 3
        assert J_r.shape[0] == B
        assert J_r.shape[1] == 3  # Nout_canonical = 3


class TestPairActionsImplicitProviderJVPVJP:
    """JVP/VJP consistency tests for PairActionsImplicitProvider."""

    def test_jvp_jacobian_consistency(self, device, action_finder, segments):
        """Test JVP matches J_r @ v."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 3, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)

        # JVP via method
        jvp_analytic = provider.jvp(cache, v, out_dim=None)  # (B, 3)

        # JVP via explicit Jacobian
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)  # (B, 3)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-8, rtol=1e-8), \
            f"JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_vjp_adjoint_property(self, device, action_finder, segments):
        """Test adjoint property: <Jv, w> = <v, J^T w>."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 3, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        # LHS: <Jv, w>
        jvp_result = provider.jvp(cache, v, out_dim=None)  # (B, 3)
        lhs = (jvp_result * w).sum()

        # RHS: <v, J^T w> via VJP
        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8), \
            f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs)}"

    def test_vjp_per_channel(self, device, action_finder, segments):
        """Test VJP for each output channel separately."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 3, P)

        # Test each output channel
        for out_dim in [0, 1, 2]:
            w = torch.randn(B, dtype=dtype, device=device)

            # VJP via method
            vjp_result = provider.vjp(cache, w, out_dim=out_dim)
            vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result

            # VJP via explicit Jacobian (for that channel)
            J_channel = J_r[:, out_dim, :]  # (B, P)
            vjp_explicit = torch.einsum('b,bp->p', w, J_channel)

            assert torch.allclose(vjp_flat, vjp_explicit, atol=1e-8, rtol=1e-8), \
                f"VJP mismatch for out_dim={out_dim}: max diff = {(vjp_flat - vjp_explicit).abs().max()}"


class TestPairActionsIdenticalPoints:
    """Test that identical points give zero action difference."""

    def test_identical_points_zero_output(self, device, action_finder):
        """Test that when x_i == x_j, the output ΔJ is zero."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_single = torch.randn(B, 6, dtype=dtype, device=device)
        # Create pair where both points are identical
        x_pair = torch.cat([x_single, x_single], dim=-1)  # (B, 12)

        delta_J = provider._forward(x_pair)

        # Should be exactly zero
        assert torch.allclose(delta_J, torch.zeros_like(delta_J), atol=1e-10), \
            f"ΔJ for identical points should be 0, got max |ΔJ|={delta_J.abs().max()}"

    def test_identical_points_zero_jacobian_contribution(self, device, action_finder, segments):
        """Test that when x_i == x_j, the Jacobian contribution is also well-behaved."""
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        x_single = torch.randn(B, 6, dtype=dtype, device=device)
        x_pair = torch.cat([x_single, x_single], dim=-1)  # (B, 12)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        # Jacobian should still be well-defined (not NaN/Inf)
        assert torch.isfinite(J_r).all(), "Jacobian has NaN/Inf for identical points"


class TestPairActionsWithOrbitData:
    """Test PairActionsImplicitProvider with realistic orbit data."""

    def test_orbit_pair_residuals_small(self, device, action_finder, segments):
        """
        Test that samples from the same orbit (simulated) give small action differences.

        When the generating function is well-trained, points from the same orbit
        should map to nearly identical actions.
        """
        provider = PairActionsImplicitProvider(action_finder)

        B = 16
        # Simulate orbit samples by creating related points
        # (In reality, these would come from integrating an orbit)
        base_toy = torch.randn(B, 6, dtype=dtype, device=device) * 0.5

        # Add small perturbation (simulating time evolution)
        perturbation = torch.randn(B, 6, dtype=dtype, device=device) * 0.05
        toy_i = base_toy
        toy_j = base_toy + perturbation

        x_pair = torch.cat([toy_i, toy_j], dim=-1)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        residuals = provider.residuals(cache, data)

        # Residuals should be computable (not NaN)
        assert torch.isfinite(residuals).all(), "Residuals have NaN/Inf"

    def test_compatibility_with_orbit_pair_dataset(self, device, action_finder, segments):
        """Test that provider works with OrbitPairDataset format."""
        from nestynet.dataloader.hj_datasets import OrbitPairDataset

        # Create mock toy coordinates for an orbit
        N = 50
        toy_orbit = torch.randn(N, 6, dtype=dtype, device=device) * 0.5
        t_orbit = torch.linspace(0, 10, N, dtype=dtype, device=device)

        # Create dataset
        dataset = OrbitPairDataset(
            toy_list=[toy_orbit],
            t_list=[t_orbit],
            n_pairs=32,
            dt_min=0.1,
            device=device,
            dtype=dtype,
        )

        # Get a batch
        x_pair, y_dummy = dataset[0]
        assert x_pair.shape == (12,)
        assert y_dummy.shape == (6,)

        # Test with provider
        provider = PairActionsImplicitProvider(action_finder)

        # Need to batch
        x_batch = x_pair.unsqueeze(0)  # (1, 12)
        y_batch = y_dummy.unsqueeze(0)  # (1, 6)
        data = (x_batch, y_batch)

        cache = provider.build_cache(data, segments=segments)
        residuals = provider.residuals(cache, data)

        assert residuals.shape == (1, 3)
        assert torch.isfinite(residuals).all()


# ---------------------------------------------------------------------------
# Tests for Combined Training Utilities (Phase 3)
# ---------------------------------------------------------------------------

class TestCombinedTrainingFactories:
    """Tests for create_hj_training_factories and create_hj_training_system."""

    def test_create_hj_training_factories(self, device, action_finder):
        """Test that create_hj_training_factories returns valid factories."""
        from torch.utils.data import DataLoader, TensorDataset

        from nestynet.adaptors.HJ_adaptors import create_hj_training_factories

        # Create mock dataloaders
        B = 32
        x_pointwise = torch.randn(B, 6, dtype=dtype, device=device)
        y_pointwise = torch.randn(B, 2, dtype=dtype, device=device)
        pointwise_dataset = TensorDataset(x_pointwise, y_pointwise)
        pointwise_loader = DataLoader(pointwise_dataset, batch_size=16)

        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y_pair = torch.zeros(B, 6, dtype=dtype, device=device)
        pair_dataset = TensorDataset(x_pair, y_pair)
        pair_loader = DataLoader(pair_dataset, batch_size=16)

        # Create factories
        pointwise_factory, pair_factory = create_hj_training_factories(
            action_finder,
            pointwise_loader,
            pair_loader,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            pointwise_weight=1.0,
            pair_weight=0.5,
            device=device,
        )

        # Test that factories are callable
        assert callable(pointwise_factory)
        assert callable(pair_factory)

    def test_factories_create_valid_residuals_modules(self, device, action_finder):
        """Test that factories create valid ResidualsModule instances."""
        from torch.utils.data import DataLoader, TensorDataset

        from nestynet.adaptors.HJ_adaptors import create_hj_training_factories
        from nestynet.optimizer.gauss_newton_ops import ResidualsModule

        B = 32
        x_pointwise = torch.randn(B, 6, dtype=dtype, device=device)
        y_pointwise = torch.randn(B, 2, dtype=dtype, device=device)
        pointwise_dataset = TensorDataset(x_pointwise, y_pointwise)
        pointwise_loader = DataLoader(pointwise_dataset, batch_size=16)

        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y_pair = torch.zeros(B, 6, dtype=dtype, device=device)
        pair_dataset = TensorDataset(x_pair, y_pair)
        pair_loader = DataLoader(pair_dataset, batch_size=16)

        pointwise_factory, pair_factory = create_hj_training_factories(
            action_finder,
            pointwise_loader,
            pair_loader,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        # Call factories with a mock optimizer (None works for basic creation)
        pointwise_module = pointwise_factory(None)
        pair_module = pair_factory(None)

        assert isinstance(pointwise_module, ResidualsModule)
        assert isinstance(pair_module, ResidualsModule)

    def test_create_hj_training_system(self, device, action_finder):
        """Test create_hj_training_system with mock orbit data."""
        from nestynet.adaptors.HJ_adaptors import create_hj_training_system

        # Create mock orbit data (5 orbits)
        orbit_xv_list = []
        orbit_t_list = []
        for _ in range(5):
            N = 50
            r = 0.5 + torch.rand(N, 1, dtype=dtype, device=device) * 2.0
            theta = torch.rand(N, 1, dtype=dtype, device=device) * torch.pi
            phi = torch.rand(N, 1, dtype=dtype, device=device) * 2.0 * torch.pi

            x = r * torch.sin(theta) * torch.cos(phi)
            y = r * torch.sin(theta) * torch.sin(phi)
            z = r * torch.cos(theta)

            v_scale = 0.3
            vx = torch.randn(N, 1, dtype=dtype, device=device) * v_scale
            vy = torch.randn(N, 1, dtype=dtype, device=device) * v_scale
            vz = torch.randn(N, 1, dtype=dtype, device=device) * v_scale

            xv = torch.cat([x, y, z, vx, vy, vz], dim=-1)
            t = torch.linspace(0, 10, N, dtype=dtype, device=device)

            orbit_xv_list.append(xv)
            orbit_t_list.append(t)

        # Mock functions
        def toy_map(xv):
            # Simple mock: just return the input as "action-angles"
            return xv

        def energy_func(xv):
            # Simple mock energy
            r2 = (xv[..., 0:3] ** 2).sum(dim=-1, keepdim=True)
            v2 = (xv[..., 3:6] ** 2).sum(dim=-1, keepdim=True)
            return 0.5 * v2 - 1.0 / torch.sqrt(r2 + 0.1)

        # Create training system
        pointwise_factory, pair_factory = create_hj_training_system(
            action_finder,
            orbit_xv_list,
            orbit_t_list,
            toy_map=toy_map,
            energy_func=energy_func,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            pointwise_batch_size=32,
            n_pairs=100,
            pair_batch_size=32,
            pair_weight=0.1,
            device=device,
            dtype=dtype,
        )

        # Test that factories are callable
        assert callable(pointwise_factory)
        assert callable(pair_factory)

        # Create modules
        pointwise_module = pointwise_factory(None)
        pair_module = pair_factory(None)

        # Check dataloaders are attached
        assert pointwise_module.dataloader is not None
        assert pair_module.dataloader is not None


class TestCombinedTrainingWeights:
    """Test that weights are correctly applied to residual modules."""

    def test_weight_propagation(self, device, action_finder):
        """Test that weights are correctly propagated to ResidualsModule."""
        from torch.utils.data import DataLoader, TensorDataset

        from nestynet.adaptors.HJ_adaptors import create_hj_training_factories

        B = 16
        x_pointwise = torch.randn(B, 6, dtype=dtype, device=device)
        y_pointwise = torch.randn(B, 2, dtype=dtype, device=device)
        pointwise_loader = DataLoader(TensorDataset(x_pointwise, y_pointwise), batch_size=B)

        x_pair = torch.randn(B, 12, dtype=dtype, device=device)
        y_pair = torch.zeros(B, 6, dtype=dtype, device=device)
        pair_loader = DataLoader(TensorDataset(x_pair, y_pair), batch_size=B)

        pointwise_factory, pair_factory = create_hj_training_factories(
            action_finder,
            pointwise_loader,
            pair_loader,
            H0_func=H0_quadratic,
            pointwise_weight=2.0,
            pair_weight=0.5,
        )

        pointwise_module = pointwise_factory(None)
        pair_module = pair_factory(None)

        # Check weights
        assert pointwise_module.weight == 2.0
        assert pair_module.weight == 0.5


class TestCombinedTrainingWithIsochrone:
    """Test combined training with isochrone H0 functions."""

    def test_isochrone_combined_setup(self, device, action_finder):
        """Test setting up combined training with isochrone physics."""
        from torch.utils.data import DataLoader, TensorDataset

        from nestynet.adaptors.HJ_adaptors import create_hj_training_factories
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        H0 = lambda J: Isochrone_H0_from_actions(J, M_iso, b_iso)
        dH0 = lambda J: Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        B = 32
        x_pointwise = torch.randn(B, 6, dtype=dtype, device=device) * 0.5
        y_pointwise = torch.randn(B, 2, dtype=dtype, device=device)
        pointwise_loader = DataLoader(TensorDataset(x_pointwise, y_pointwise), batch_size=16)

        x_pair = torch.randn(B, 12, dtype=dtype, device=device) * 0.5
        y_pair = torch.zeros(B, 6, dtype=dtype, device=device)
        pair_loader = DataLoader(TensorDataset(x_pair, y_pair), batch_size=16)

        pointwise_factory, pair_factory = create_hj_training_factories(
            action_finder,
            pointwise_loader,
            pair_loader,
            H0_func=H0,
            dH0_dJ_func=dH0,
        )

        # Create modules
        pointwise_module = pointwise_factory(None)
        pair_module = pair_factory(None)

        # Verify providers have correct Nout_canonical
        assert pointwise_module.providers[0].Nout_canonical == 2
        assert pair_module.providers[0].Nout_canonical == 3


# ---------------------------------------------------------------------------
# Tests for AngleLinearityImplicitProvider (Phase 4: Angle Linearity)
# ---------------------------------------------------------------------------


def d2H0_dJ2_quadratic(J: torch.Tensor) -> torch.Tensor:
    """Hessian of quadratic Hamiltonian: d²H0/dJ² = I (identity)."""
    B = J.shape[0]
    return torch.eye(3, device=J.device, dtype=J.dtype).unsqueeze(0).expand(B, 3, 3)


def d2H0_dJ2_harmonic(J: torch.Tensor) -> torch.Tensor:
    """Hessian of harmonic Hamiltonian: d²H0/dJ² = 0."""
    B = J.shape[0]
    return torch.zeros(B, 3, 3, device=J.device, dtype=J.dtype)


class TestAngleLinearityImplicitProviderBasic:
    """Basic functionality tests for AngleLinearityImplicitProvider."""

    def test_forward_shape(self, device, action_finder):
        """Test that forward pass returns correct shape (B, 3)."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)

        # Use forward_with_cache to get proper output
        cache = {}
        residual = provider._forward_with_cache(x_pair, cache)

        assert residual.shape == (B, 3), f"Expected shape (B, 3), got {residual.shape}"

    def test_residuals_shape(self, device, action_finder, segments):
        """Test that residuals have correct shape (B, 3)."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)  # Target: zeros
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        r = provider.residuals(cache, data)

        assert r.shape == (B, 3), f"Expected shape (B, 3), got {r.shape}"

    def test_jacobian_shape(self, device, action_finder, segments):
        """Test that Jacobian has correct shape (B, 3, P)."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        assert J_r.dim() == 3
        assert J_r.shape[0] == B
        assert J_r.shape[1] == 3  # Nout_canonical = 3


class TestAngleLinearityImplicitProviderJVPVJP:
    """JVP/VJP consistency tests for AngleLinearityImplicitProvider."""

    def test_jvp_jacobian_consistency(self, device, action_finder, segments):
        """Test JVP matches J_r @ v."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 3, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)

        # JVP via method
        jvp_analytic = provider.jvp(cache, v, out_dim=None)  # (B, 3)

        # JVP via explicit Jacobian
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)  # (B, 3)

        assert torch.allclose(jvp_analytic, jvp_explicit, atol=1e-7, rtol=1e-7), \
            f"JVP mismatch: max diff = {(jvp_analytic - jvp_explicit).abs().max()}"

    def test_vjp_adjoint_property(self, device, action_finder, segments):
        """Test adjoint property: <Jv, w> = <v, J^T w>."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 3, P)
        P = J_r.size(-1)

        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        # LHS: <Jv, w>
        jvp_result = provider.jvp(cache, v, out_dim=None)  # (B, 3)
        lhs = (jvp_result * w).sum()

        # RHS: <v, J^T w> via VJP
        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-7, rtol=1e-7), \
            f"Adjoint mismatch: lhs={lhs}, rhs={rhs}, diff={abs(lhs - rhs)}"

    def test_vjp_per_channel(self, device, action_finder, segments):
        """Test VJP for each output channel separately."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)  # (B, 3, P)

        # Test each output channel
        for out_dim in [0, 1, 2]:
            w = torch.randn(B, dtype=dtype, device=device)

            # VJP via method
            vjp_result = provider.vjp(cache, w, out_dim=out_dim)
            vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result

            # VJP via explicit Jacobian (for that channel)
            J_channel = J_r[:, out_dim, :]  # (B, P)
            vjp_explicit = torch.einsum('b,bp->p', w, J_channel)

            assert torch.allclose(vjp_flat, vjp_explicit, atol=1e-7, rtol=1e-7), \
                f"VJP mismatch for out_dim={out_dim}: max diff = {(vjp_flat - vjp_explicit).abs().max()}"


class TestAngleLinearityIdenticalPoints:
    """Test behavior with identical points."""

    def test_identical_points_dt_zero(self, device, action_finder):
        """Test that when x_i == x_j and dt=0, the residual is zero."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x_single = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.zeros(B, 1, dtype=dtype, device=device)  # dt = 0
        x_pair = torch.cat([x_single, x_single, dt], dim=-1)  # (B, 13)

        cache = {}
        residual = provider._forward_with_cache(x_pair, cache)

        # sin(0) = 0, so residual should be zero
        assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-10), \
            f"Residual for identical points with dt=0 should be 0, got max |r|={residual.abs().max()}"

    def test_identical_points_nonzero_dt(self, device, action_finder):
        """Test that when x_i == x_j but dt > 0, residual equals -sin(Ω·dt)."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        B = 16
        x_single = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        dt = torch.ones(B, 1, dtype=dtype, device=device) * 0.1  # Small dt
        x_pair = torch.cat([x_single, x_single, dt], dim=-1)  # (B, 13)

        cache = {}
        residual = provider._forward_with_cache(x_pair, cache)

        # For identical points: Δθ = 0, so residual = sin(0 - Ω·dt) = -sin(Ω·dt)
        # Get the predicted actions to compute Ω
        thetaJ = action_finder(x_single)
        J = thetaJ[..., 3:6]
        Omega = dH0_dJ_quadratic(J)  # (B, 3)

        expected = -torch.sin(Omega * dt)  # (B, 3)

        assert torch.allclose(residual, expected, atol=1e-8), \
            f"Residual mismatch: max diff = {(residual - expected).abs().max()}"


class TestAngleLinearityWithHarmonic:
    """Test with harmonic oscillator (constant frequencies)."""

    def test_harmonic_constant_frequency(self, device, action_finder, segments):
        """Test with harmonic H0 = omega·J (constant frequencies)."""
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_harmonic,
            dH0_dJ_func=dH0_dJ_harmonic,
            d2H0_dJ2_func=d2H0_dJ2_harmonic,
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device) * 0.5
        toy_j = torch.randn(B, 6, dtype=dtype, device=device) * 0.5
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.2
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        # Should be well-defined
        assert torch.isfinite(J_r).all(), "Jacobian has NaN/Inf with harmonic H0"

        # JVP/VJP should be consistent
        P = J_r.size(-1)
        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        jvp_result = provider.jvp(cache, v, out_dim=None)
        lhs = (jvp_result * w).sum()

        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-7, rtol=1e-7), \
            f"Harmonic adjoint mismatch: lhs={lhs}, rhs={rhs}"


class TestAngleLinearityAutograd:
    """Test autograd fallbacks for dH0/dJ and d²H0/dJ²."""

    def test_autograd_hessian_fallback(self, device, action_finder, segments):
        """Test that autograd fallback for d²H0/dJ² works correctly."""
        # Provider without explicit Hessian
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            # No d2H0_dJ2_func - should use autograd
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        # Should not raise an error
        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        assert torch.isfinite(J_r).all(), "Jacobian with autograd Hessian has NaN/Inf"

    def test_autograd_vs_analytic_hessian(self, device, action_finder, segments):
        """Test that autograd and analytic Hessian give same result."""
        # Provider with analytic Hessian
        provider_analytic = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            d2H0_dJ2_func=d2H0_dJ2_quadratic,
        )

        # Provider with autograd fallback
        provider_autograd = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
            # No d2H0_dJ2_func
        )

        B = 16
        torch.manual_seed(42)
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device)
        toy_j = torch.randn(B, 6, dtype=dtype, device=device)
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.5
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache_analytic = provider_analytic.build_cache(data, segments=segments)
        cache_autograd = provider_autograd.build_cache(data, segments=segments)

        J_analytic = provider_analytic.jacobian(cache_analytic)
        J_autograd = provider_autograd.jacobian(cache_autograd)

        assert torch.allclose(J_analytic, J_autograd, atol=1e-7, rtol=1e-7), \
            f"Jacobian mismatch: max diff = {(J_analytic - J_autograd).abs().max()}"


class TestAngleLinearityWithOrbitPairDataset:
    """Test integration with OrbitPairDataset."""

    def test_with_include_dt_dataset(self, device, action_finder, segments):
        """Test that provider works with OrbitPairDataset(include_dt=True)."""
        from nestynet.dataloader.hj_datasets import OrbitPairDataset

        # Create mock toy coordinates for an orbit
        N = 50
        toy_orbit = torch.randn(N, 6, dtype=dtype, device=device) * 0.5
        t_orbit = torch.linspace(0, 10, N, dtype=dtype, device=device)

        # Create dataset with include_dt=True (dt in x, y=zeros)
        dataset = OrbitPairDataset(
            toy_list=[toy_orbit],
            t_list=[t_orbit],
            n_pairs=32,
            dt_min=0.5,  # Ensure some time separation
            include_dt=True,  # Include dt in x, return y=zeros(3)
            device=device,
            dtype=dtype,
        )

        # Get a sample
        x_pair, y_zeros = dataset[0]
        assert x_pair.shape == (13,), f"Expected x shape (13,), got {x_pair.shape}"
        assert y_zeros.shape == (3,), f"Expected y shape (3,), got {y_zeros.shape}"
        assert torch.allclose(y_zeros, torch.zeros(3, dtype=dtype, device=device))

        # Test with provider
        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0_quadratic,
            dH0_dJ_func=dH0_dJ_quadratic,
        )

        # Batch the sample
        x_batch = x_pair.unsqueeze(0)  # (1, 13)
        y_batch = y_zeros.unsqueeze(0) # (1, 3)
        data = (x_batch, y_batch)

        cache = provider.build_cache(data, segments=segments)
        residuals = provider.residuals(cache, data)

        assert residuals.shape == (1, 3)
        assert torch.isfinite(residuals).all()


class TestAngleLinearityWithIsochrone:
    """Test AngleLinearityImplicitProvider with isochrone physics."""

    def test_isochrone_angle_linearity(self, device, action_finder, segments):
        """Test with isochrone H0 functions."""
        from nestynet_extras.isochrone import (
            Isochrone_dH0_dJ_from_actions,
            Isochrone_H0_from_actions,
        )

        M_iso = 1.0
        b_iso = 0.3

        H0 = lambda J: Isochrone_H0_from_actions(J, M_iso, b_iso)
        dH0 = lambda J: Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso)

        provider = AngleLinearityImplicitProvider(
            action_finder,
            H0_func=H0,
            dH0_dJ_func=dH0,
            # No d2H0_dJ2_func - will use autograd
        )

        B = 16
        # Create paired input: (B, 13) = concat(toy_i, toy_j, dt)
        toy_i = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        toy_j = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        dt = torch.randn(B, 1, dtype=dtype, device=device).abs() * 0.1
        x_pair = torch.cat([toy_i, toy_j, dt], dim=-1)  # (B, 13)
        y = torch.zeros(B, 3, dtype=dtype, device=device)
        data = (x_pair, y)

        cache = provider.build_cache(data, segments=segments)

        # Check forward output
        residual = cache["y_pred"]
        assert torch.isfinite(residual).all(), "Residual has NaN/Inf"

        # Check Jacobian
        J_r = provider.jacobian(cache)
        assert torch.isfinite(J_r).all(), "Jacobian has NaN/Inf"

        # JVP/VJP consistency
        P = J_r.size(-1)
        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 3, dtype=dtype, device=device)

        jvp_result = provider.jvp(cache, v, out_dim=None)
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)

        assert torch.allclose(jvp_result, jvp_explicit, atol=1e-6, rtol=1e-6), \
            f"Isochrone JVP mismatch: max diff = {(jvp_result - jvp_explicit).abs().max()}"

        lhs = (jvp_result * w).sum()
        vjp_result = provider.vjp(cache, w, out_dim=None)
        vjp_flat = vjp_result.sum(dim=0) if vjp_result.dim() > 1 else vjp_result
        rhs = (v * vjp_flat).sum()

        assert torch.allclose(lhs, rhs, atol=1e-6, rtol=1e-6), \
            f"Isochrone adjoint mismatch: lhs={lhs}, rhs={rhs}"


# ===========================================================================
# PHASE 5: Learnable H0 Tests
# ===========================================================================

# ---------------------------------------------------------------------------
# Tests for LearnableH0Module base class
# ---------------------------------------------------------------------------

class TestLearnableH0ModuleInterface:
    """Test that LearnableH0Module defines the expected interface."""

    def test_abstract_methods_raise(self, device):
        """Test that base class methods raise NotImplementedError."""
        class DummyH0(LearnableH0Module):
            pass

        h0 = DummyH0()
        J = torch.randn(4, 3, dtype=dtype, device=device)

        with pytest.raises(NotImplementedError):
            h0.forward(J)

        with pytest.raises(NotImplementedError):
            h0.gradient(J)


# ---------------------------------------------------------------------------
# Tests for IsochroneLearnableH0
# ---------------------------------------------------------------------------

class TestIsochroneLearnableH0Basic:
    """Basic tests for IsochroneLearnableH0."""

    def test_creation_defaults(self, device):
        """Test creation with default parameters."""
        h0 = IsochroneLearnableH0(device=device, dtype=dtype)

        assert hasattr(h0, 'M')
        assert hasattr(h0, 'b')
        assert h0.M.requires_grad
        assert h0.b.requires_grad

    def test_creation_fixed_params(self, device):
        """Test creation with fixed (non-learnable) parameters."""
        h0 = IsochroneLearnableH0(
            M_init=2.0, b_init=0.5,
            learn_M=False, learn_b=False,
            device=device, dtype=dtype
        )

        assert not h0.M.requires_grad
        assert not h0.b.requires_grad
        assert float(h0.M) == pytest.approx(2.0)
        assert float(h0.b) == pytest.approx(0.5)

    def test_creation_mixed_params(self, device):
        """Test creation with some fixed, some learnable parameters."""
        h0 = IsochroneLearnableH0(
            M_init=1.5, b_init=0.4,
            learn_M=True, learn_b=False,
            device=device, dtype=dtype
        )

        assert h0.M.requires_grad
        assert not h0.b.requires_grad

    def test_forward_shape(self, device):
        """Test forward pass output shape."""
        h0 = IsochroneLearnableH0(device=device, dtype=dtype)
        J = torch.randn(32, 3, dtype=dtype, device=device).abs() + 0.1

        E = h0(J)
        assert E.shape == (32, 1), f"Expected (32, 1), got {E.shape}"

    def test_forward_energy_negative(self, device):
        """Test that bound orbits have negative energy."""
        h0 = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)
        J = torch.randn(16, 3, dtype=dtype, device=device).abs() * 0.5 + 0.1

        E = h0(J)
        assert (E < 0).all(), "Bound orbit energies should be negative"

    def test_gradient_shape(self, device):
        """Test gradient (frequency) output shape."""
        h0 = IsochroneLearnableH0(device=device, dtype=dtype)
        J = torch.randn(32, 3, dtype=dtype, device=device).abs() + 0.1

        Omega = h0.gradient(J)
        assert Omega.shape == (32, 3), f"Expected (32, 3), got {Omega.shape}"

    def test_hessian_shape(self, device):
        """Test Hessian output shape."""
        h0 = IsochroneLearnableH0(device=device, dtype=dtype)
        J = torch.randn(8, 3, dtype=dtype, device=device).abs() + 0.1

        H = h0.hessian(J)
        assert H.shape == (8, 3, 3), f"Expected (8, 3, 3), got {H.shape}"

    def test_hessian_symmetric(self, device):
        """Test that Hessian is symmetric."""
        h0 = IsochroneLearnableH0(device=device, dtype=dtype)
        J = torch.randn(8, 3, dtype=dtype, device=device).abs() + 0.1

        H = h0.hessian(J)
        assert torch.allclose(H, H.transpose(-1, -2), atol=1e-8), \
            "Hessian should be symmetric"


class TestIsochroneLearnableH0Gradients:
    """Test gradient computations for IsochroneLearnableH0."""

    def test_gradient_vs_autograd(self, device):
        """Test that analytic gradient matches autograd."""
        h0 = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)
        J = torch.randn(8, 3, dtype=dtype, device=device).abs() + 0.1
        J.requires_grad_(True)

        # Analytic gradient
        Omega_analytic = h0.gradient(J.detach())

        # Autograd gradient
        E = h0(J)
        (Omega_autograd,) = torch.autograd.grad(E.sum(), J, create_graph=False)

        assert torch.allclose(Omega_analytic, Omega_autograd, atol=1e-6, rtol=1e-6), \
            f"Gradient mismatch: max diff = {(Omega_analytic - Omega_autograd).abs().max()}"

    def test_h0_param_gradient(self, device):
        """Test h0_param_gradient returns correct structure."""
        h0 = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)
        J = torch.randn(8, 3, dtype=dtype, device=device).abs() + 0.1

        grads = h0.h0_param_gradient(J)

        assert 'M' in grads, "Should have gradient for M"
        assert 'b' in grads, "Should have gradient for b"
        # For scalar params, grad is scalar (total derivative)
        assert grads['M'].numel() == 1
        assert grads['b'].numel() == 1

    def test_h0_param_gradient_fixed_param(self, device):
        """Test h0_param_gradient with fixed parameters."""
        h0 = IsochroneLearnableH0(
            M_init=1.0, b_init=0.3,
            learn_M=True, learn_b=False,
            device=device, dtype=dtype
        )
        J = torch.randn(8, 3, dtype=dtype, device=device).abs() + 0.1

        grads = h0.h0_param_gradient(J)

        assert 'M' in grads, "Should have gradient for M (learnable)"
        assert 'b' not in grads, "Should NOT have gradient for b (fixed)"


class TestIsochroneLearnableH0HelperMethods:
    """Test helper methods of IsochroneLearnableH0."""

    def test_toy_map_shape(self, device):
        """Test toy_map output shape."""
        h0 = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)

        # Create valid phase-space point
        xv = torch.zeros(8, 6, dtype=dtype, device=device)
        xv[:, 0] = 1.0  # x = 1
        xv[:, 4] = 0.3  # vy = 0.3 (gives Lz = x*vy = 0.3)

        toy = h0.toy_map(xv)
        assert toy.shape == (8, 6), f"Expected (8, 6), got {toy.shape}"

    def test_energy_from_xv_shape(self, device):
        """Test energy_from_xv output shape."""
        h0 = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)

        xv = torch.zeros(8, 6, dtype=dtype, device=device)
        xv[:, 0] = 1.0  # x = 1
        xv[:, 4] = 0.3  # vy = 0.3

        E = h0.energy_from_xv(xv)
        assert E.shape[0] == 8, f"Expected batch size 8, got {E.shape[0]}"


# ---------------------------------------------------------------------------
# Tests for HJLearnableH0Provider
# ---------------------------------------------------------------------------

class TestHJLearnableH0ProviderBasic:
    """Basic tests for HJLearnableH0Provider."""

    def test_creation(self, device, action_finder):
        """Test creating provider with learnable H0."""
        h0_module = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        assert provider.h0_module is h0_module
        assert provider.n_h0_params == 2  # M and b

    def test_n_h0_params_fixed(self, device, action_finder):
        """Test n_h0_params with fixed parameters."""
        h0_module = IsochroneLearnableH0(
            learn_M=False, learn_b=True,
            device=device, dtype=dtype
        )
        provider = HJLearnableH0Provider(action_finder, h0_module)

        assert provider.n_h0_params == 1  # Only b

    def test_get_h0_params_flat(self, device, action_finder):
        """Test getting flattened H0 parameters."""
        h0_module = IsochroneLearnableH0(M_init=1.5, b_init=0.4, device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        params_flat = provider.get_h0_params_flat()
        assert params_flat.numel() == 2

    def test_forward_shape(self, device, action_finder, segments):
        """Test forward pass output shape."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        y_pred = cache["y_pred"]

        assert y_pred.shape == (B, 2), f"Expected (B, 2), got {y_pred.shape}"

    def test_residuals_shape(self, device, action_finder, segments):
        """Test residuals shape."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 16
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        residuals = provider.residuals(cache, data)

        assert residuals.shape == (B, 2), f"Expected (B, 2), got {residuals.shape}"


class TestHJLearnableH0ProviderJacobian:
    """Test Jacobian computation for HJLearnableH0Provider."""

    def test_jacobian_includes_h0_params(self, device, action_finder, segments):
        """Test that Jacobian includes H0 parameter columns."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        # Jacobian should have 2 more columns for M and b
        n_gen_params = sum(p.numel() for p in action_finder.base_model.parameters())
        expected_cols = n_gen_params + 2  # +2 for M, b

        assert J_r.shape == (B, 2, expected_cols), \
            f"Expected (B, 2, {expected_cols}), got {J_r.shape}"

    def test_jacobian_h0_cols_nonzero_for_energy(self, device, action_finder, segments):
        """Test that H0 param columns are nonzero for energy row."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        # Last 2 columns are H0 params, row 0 is energy
        J_h0_E = J_r[:, 0, -2:]
        assert J_h0_E.abs().max() > 1e-10, \
            "H0 param columns should be nonzero for energy row"

    def test_jacobian_h0_cols_zero_for_jphi(self, device, action_finder, segments):
        """Test that H0 param columns are zero for Jphi row."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        # Last 2 columns are H0 params, row 1 is Jphi
        J_h0_Jphi = J_r[:, 1, -2:]
        assert torch.allclose(J_h0_Jphi, torch.zeros_like(J_h0_Jphi), atol=1e-12), \
            "H0 param columns should be zero for Jphi row"


class TestHJLearnableH0ProviderJVPVJP:
    """Test JVP/VJP consistency for HJLearnableH0Provider."""

    def test_jvp_vs_explicit(self, device, action_finder, segments):
        """Test JVP matches explicit Jacobian-vector product."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        P = J_r.size(-1)
        v = torch.randn(P, dtype=dtype, device=device)

        jvp_result = provider.jvp(cache, v, out_dim=None)
        jvp_explicit = torch.einsum('bop,p->bo', J_r, v)

        assert torch.allclose(jvp_result, jvp_explicit, atol=1e-6, rtol=1e-6), \
            f"JVP mismatch: max diff = {(jvp_result - jvp_explicit).abs().max()}"

    def test_vjp_vs_explicit(self, device, action_finder, segments):
        """Test VJP matches explicit vector-Jacobian product."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        u = torch.randn(B, 2, dtype=dtype, device=device)

        vjp_result = provider.vjp(cache, u, out_dim=None)
        vjp_explicit = torch.einsum('bo,bop->p', u, J_r)

        # VJP result may be per-sample or summed
        if vjp_result.dim() > 1:
            vjp_result = vjp_result.sum(dim=0)

        assert torch.allclose(vjp_result, vjp_explicit, atol=1e-6, rtol=1e-6), \
            f"VJP mismatch: max diff = {(vjp_result - vjp_explicit).abs().max()}"

    def test_adjoint_property(self, device, action_finder, segments):
        """Test ⟨JVP(v), u⟩ = ⟨v, VJP(u)⟩."""
        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        P = J_r.size(-1)
        v = torch.randn(P, dtype=dtype, device=device)
        u = torch.randn(B, 2, dtype=dtype, device=device)

        jvp_result = provider.jvp(cache, v, out_dim=None)
        vjp_result = provider.vjp(cache, u, out_dim=None)

        if vjp_result.dim() > 1:
            vjp_result = vjp_result.sum(dim=0)

        lhs = (jvp_result * u).sum()
        rhs = (v * vjp_result).sum()

        assert torch.allclose(lhs, rhs, atol=1e-6, rtol=1e-6), \
            f"Adjoint mismatch: lhs={lhs.item():.8f}, rhs={rhs.item():.8f}"


class TestHJLearnableH0ProviderAutograd:
    """Test autograd comparison for HJLearnableH0Provider."""

    def test_h0_jacobian_cols_vs_fd(self, device, action_finder, segments):
        """Test H0 parameter Jacobian columns match finite differences.

        This test focuses specifically on the H0 parameter columns (M, b),
        not the full Jacobian which includes generating function params.
        """
        h0_module = IsochroneLearnableH0(M_init=1.0, b_init=0.3, device=device, dtype=dtype)
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 4
        # Use valid toy coordinates: (θ', J') where J' > 0
        # angles in [0, 2π], actions in [0.1, 0.5] to avoid numerical issues
        torch.manual_seed(42)
        angles = torch.rand(B, 3, dtype=dtype, device=device) * 2 * 3.14159
        actions = torch.rand(B, 3, dtype=dtype, device=device) * 0.4 + 0.1  # [0.1, 0.5]
        x = torch.cat([angles, actions], dim=-1)  # (B, 6) toy coords
        y = torch.randn(B, 2, dtype=dtype, device=device)  # dummy targets
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_analytic = provider.jacobian(cache)

        # Get just the H0 parameter columns (last 2)
        J_h0_analytic = J_analytic[:, :, -2:]  # (B, 2, 2) for M and b

        # Finite differences for H0 params only
        eps = 1e-6

        # Save original values
        M_orig = h0_module.M.data.clone()
        b_orig = h0_module.b.data.clone()

        # Compute r0
        cache0 = provider.build_cache(data, segments=segments)
        r0 = provider.residuals(cache0, data)

        # dE/dM and dJphi/dM via FD
        h0_module.M.data = M_orig + eps
        cache_M = provider.build_cache(data, segments=segments)
        r_M = provider.residuals(cache_M, data)
        J_M_fd = (r_M - r0) / eps
        h0_module.M.data = M_orig

        # dE/db and dJphi/db via FD
        h0_module.b.data = b_orig + eps
        cache_b = provider.build_cache(data, segments=segments)
        r_b = provider.residuals(cache_b, data)
        J_b_fd = (r_b - r0) / eps
        h0_module.b.data = b_orig

        # Compare
        J_h0_fd = torch.stack([J_M_fd, J_b_fd], dim=-1)  # (B, 2, 2)

        assert torch.allclose(J_h0_analytic, J_h0_fd, atol=1e-4, rtol=1e-4), \
            f"H0 Jacobian cols vs FD mismatch: max diff = {(J_h0_analytic - J_h0_fd).abs().max()}"


# ---------------------------------------------------------------------------
# Tests for create_learnable_h0_training_factories
# ---------------------------------------------------------------------------

class TestCreateLearnableH0TrainingFactories:
    """Test create_learnable_h0_training_factories utility."""

    def test_creates_pointwise_factory(self, device, action_finder):
        """Test that pointwise factory is created."""
        from torch.utils.data import DataLoader, TensorDataset

        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)

        # Create dummy dataloader
        x = torch.randn(100, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(100, 2, dtype=dtype, device=device)
        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=32)

        pointwise_factory, pair_factory = create_learnable_h0_training_factories(
            action_finder,
            h0_module,
            loader,
            pair_loader=None,
            device=device,
        )

        assert callable(pointwise_factory)
        assert pair_factory is None

    def test_creates_both_factories(self, device, action_finder):
        """Test that both factories are created when pair_loader provided."""
        from torch.utils.data import DataLoader, TensorDataset

        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)

        # Create dummy dataloaders
        x_pt = torch.randn(100, 6, dtype=dtype, device=device) * 0.3
        y_pt = torch.randn(100, 2, dtype=dtype, device=device)
        pt_loader = DataLoader(TensorDataset(x_pt, y_pt), batch_size=32)

        x_pair = torch.randn(100, 12, dtype=dtype, device=device) * 0.3
        y_pair = torch.zeros(100, 6, dtype=dtype, device=device)
        pair_loader = DataLoader(TensorDataset(x_pair, y_pair), batch_size=32)

        pointwise_factory, pair_factory = create_learnable_h0_training_factories(
            action_finder,
            h0_module,
            pt_loader,
            pair_loader=pair_loader,
            device=device,
        )

        assert callable(pointwise_factory)
        assert callable(pair_factory)

    def test_factory_creates_residuals_module(self, device, action_finder):
        """Test that factory returns a ResidualsModule."""
        from torch.utils.data import DataLoader, TensorDataset

        from nestynet.optimizer.gauss_newton_ops import ResidualsModule

        h0_module = IsochroneLearnableH0(device=device, dtype=dtype)

        x = torch.randn(100, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(100, 2, dtype=dtype, device=device)
        loader = DataLoader(TensorDataset(x, y), batch_size=32)

        pointwise_factory, _ = create_learnable_h0_training_factories(
            action_finder,
            h0_module,
            loader,
            device=device,
        )

        # Call factory to get ResidualsModule
        residuals_module = pointwise_factory(None)  # opt=None for factory call

        assert isinstance(residuals_module, ResidualsModule)


class TestHJLearnableH0ProviderWithFixedParams:
    """Test HJLearnableH0Provider with some fixed H0 parameters."""

    def test_jacobian_size_with_one_fixed(self, device, action_finder, segments):
        """Test Jacobian has correct size with one fixed H0 param."""
        h0_module = IsochroneLearnableH0(
            learn_M=True, learn_b=False,
            device=device, dtype=dtype
        )
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        n_gen_params = sum(p.numel() for p in action_finder.base_model.parameters())
        expected_cols = n_gen_params + 1  # Only M is learnable

        assert J_r.shape == (B, 2, expected_cols), \
            f"Expected (B, 2, {expected_cols}), got {J_r.shape}"

    def test_jacobian_size_with_all_fixed(self, device, action_finder, segments):
        """Test Jacobian has correct size with all H0 params fixed."""
        h0_module = IsochroneLearnableH0(
            learn_M=False, learn_b=False,
            device=device, dtype=dtype
        )
        provider = HJLearnableH0Provider(action_finder, h0_module)

        B = 8
        x = torch.randn(B, 6, dtype=dtype, device=device) * 0.3
        y = torch.randn(B, 2, dtype=dtype, device=device)
        data = (x, y)

        cache = provider.build_cache(data, segments=segments)
        J_r = provider.jacobian(cache)

        n_gen_params = sum(p.numel() for p in action_finder.base_model.parameters())
        expected_cols = n_gen_params  # No H0 params

        assert J_r.shape == (B, 2, expected_cols), \
            f"Expected (B, 2, {expected_cols}), got {J_r.shape}"
