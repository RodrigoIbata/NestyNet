# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Tests for ResidualTransformAdaptor in nestynet.adaptors.residuals_adaptor.

These tests verify:
1. Basic residual transforms (identity, elementwise, cos/sin)
2. Chain rule correctness for JVP/VJP through transforms
3. Concatenated transforms for mixed residual types
4. Integration with SegmentedAdaptor
"""


import pytest
import torch

import nestynet
from nestynet.adaptors.residuals_adaptor import (
    ConcatenatedResidualTransform,
    CosSinResidualTransform,
    ElementwiseResidualTransform,
    IdentityResidualTransform,
    ResidualTransformAdaptor,
)
from nestynet.default_setup import dtype, initialize_environment

initialize_environment(seed=42)


@pytest.fixture
def device():
    return torch.device('cpu')


@pytest.fixture
def small_model(device):
    """Create a small G_Model for testing."""
    Nout = 3
    Nx = 2
    num_segments = 4
    scale = 0.1
    model = nestynet.nets.NestyNet_Model(
        'G_Model', Nout, Nx, num_segments, scale, dtype, device
    )
    return model


@pytest.fixture
def segmented_adaptor(small_model):
    """Create a SegmentedAdaptor wrapping the small model."""
    return nestynet.adaptors.SegmentedAdaptor(small_model)


@pytest.fixture
def toy_batch(device):
    """Create a toy batch of data."""
    B = 16
    x = torch.randn(B, 2, dtype=dtype, device=device)
    y = torch.randn(B, 3, dtype=dtype, device=device)
    return x, y


class TestIdentityResidualTransform:
    """Tests for IdentityResidualTransform."""

    def test_residuals(self, device):
        """Test that identity transform gives y - f."""
        transform = IdentityResidualTransform(n_out=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)

        r = transform.residuals(y, f)
        expected = y - f

        assert torch.allclose(r, expected)

    def test_jvp(self, device):
        """Test JVP: d(y-f)/df · df = -df."""
        transform = IdentityResidualTransform(n_out=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)
        df = torch.randn(10, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)
        jvp = transform.jvp(cache, df, None)

        assert torch.allclose(jvp, -df)

    def test_jvp_single_output(self, device):
        """Test JVP for a single output dimension."""
        transform = IdentityResidualTransform(n_out=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)
        df = torch.randn(10, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)

        for k in range(3):
            jvp_k = transform.jvp(cache, df, out_dim=k)
            assert torch.allclose(jvp_k, -df[:, k])

    def test_vjp(self, device):
        """Test VJP: (d(y-f)/df)^T · w = -w."""
        transform = IdentityResidualTransform(n_out=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)
        w = torch.randn(10, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)
        vjp = transform.vjp(cache, w, None)

        assert torch.allclose(vjp, -w)


class TestCosSinResidualTransform:
    """Tests for CosSinResidualTransform."""

    def test_residuals_shape(self, device):
        """Test that cos/sin transform doubles the output dimension."""
        transform = CosSinResidualTransform(n_angles=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)

        r = transform.residuals(y, f)

        assert r.shape == (10, 6)  # 3 cos + 3 sin
        assert transform.n_outputs == 6

    def test_residuals_values(self, device):
        """Test that residuals are correctly computed."""
        transform = CosSinResidualTransform(n_angles=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)

        r = transform.residuals(y, f)

        expected_cos = torch.cos(y) - torch.cos(f)
        expected_sin = torch.sin(y) - torch.sin(f)
        expected = torch.cat([expected_cos, expected_sin], dim=-1)

        assert torch.allclose(r, expected)

    def test_jvp_autograd_consistency(self, device):
        """Test JVP against autograd for cos/sin transform."""
        transform = CosSinResidualTransform(n_angles=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device, requires_grad=True)
        df = torch.randn(10, 3, dtype=dtype, device=device)

        # Analytic JVP
        cache = transform.build_cache(y, f.detach())
        jvp_analytic = transform.jvp(cache, df, None)

        # Autograd JVP
        _, jvp_autograd = torch.autograd.functional.jvp(
            lambda f_value: transform.residuals(y, f_value),
            f.detach(),
            df,
        )
        assert torch.allclose(jvp_analytic, jvp_autograd)

        # Also verify the closed-form entries:
        # d(r_cos_k)/df_k = sin(f_k), d(r_sin_k)/df_k = -cos(f_k)
        sin_f = torch.sin(f.detach())
        cos_f = torch.cos(f.detach())

        expected_jvp_cos = sin_f * df
        expected_jvp_sin = -cos_f * df
        expected = torch.cat([expected_jvp_cos, expected_jvp_sin], dim=-1)

        assert torch.allclose(jvp_analytic, expected)

    def test_vjp_autograd_consistency(self, device):
        """Test VJP against autograd for cos/sin transform."""
        transform = CosSinResidualTransform(n_angles=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device, requires_grad=True)
        w = torch.randn(10, 6, dtype=dtype, device=device)

        # Analytic VJP
        cache = transform.build_cache(y, f.detach())
        vjp_analytic = transform.vjp(cache, w, None)

        # Autograd VJP
        r = transform.residuals(y, f)
        vjp_autograd = torch.autograd.grad(r, f, grad_outputs=w)[0]

        assert torch.allclose(vjp_analytic, vjp_autograd, atol=1e-10, rtol=1e-10)

    def test_jvp_single_output(self, device):
        """Test JVP for individual output dimensions."""
        transform = CosSinResidualTransform(n_angles=3)
        y = torch.randn(10, 3, dtype=dtype, device=device)
        f = torch.randn(10, 3, dtype=dtype, device=device)
        df = torch.randn(10, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)
        jvp_full = transform.jvp(cache, df, None)

        for k in range(6):
            jvp_k = transform.jvp(cache, df, out_dim=k)
            assert torch.allclose(jvp_k, jvp_full[:, k])


class TestElementwiseResidualTransform:
    """Tests for ElementwiseResidualTransform."""

    def test_log_transform(self, device):
        """Test log transform: r = log(y) - log(f)."""
        transform = ElementwiseResidualTransform(
            n_out=3,
            t_func=torch.log,
            t_prime_func=lambda z: 1.0 / z,
        )
        y = torch.rand(10, 3, dtype=dtype, device=device) + 0.1
        f = torch.rand(10, 3, dtype=dtype, device=device) + 0.1

        r = transform.residuals(y, f)
        expected = torch.log(y) - torch.log(f)

        assert torch.allclose(r, expected)

    def test_log_transform_jvp(self, device):
        """Test JVP for log transform: dr/df · df = -df/f."""
        transform = ElementwiseResidualTransform(
            n_out=3,
            t_func=torch.log,
            t_prime_func=lambda z: 1.0 / z,
        )
        y = torch.rand(10, 3, dtype=dtype, device=device) + 0.1
        f = torch.rand(10, 3, dtype=dtype, device=device) + 0.1
        df = torch.randn(10, 3, dtype=dtype, device=device)

        cache = transform.build_cache(y, f)
        jvp = transform.jvp(cache, df, None)

        expected = -df / f

        assert torch.allclose(jvp, expected)


class TestConcatenatedResidualTransform:
    """Tests for ConcatenatedResidualTransform."""

    def test_mixed_transform(self, device):
        """Test concatenation of cos/sin (angles) and identity (actions)."""
        # 3 angles -> 6 cos/sin, 3 actions -> 3 identity
        transform = ConcatenatedResidualTransform([
            (slice(0, 3), CosSinResidualTransform(3)),
            (slice(3, 6), IdentityResidualTransform(3)),
        ])

        assert transform.n_outputs == 9  # 6 + 3

        y = torch.randn(10, 6, dtype=dtype, device=device)
        f = torch.randn(10, 6, dtype=dtype, device=device)

        r = transform.residuals(y, f)
        assert r.shape == (10, 9)

        # Verify individual parts
        r_cos_sin = r[:, :6]
        r_identity = r[:, 6:9]

        expected_cos = torch.cos(y[:, :3]) - torch.cos(f[:, :3])
        expected_sin = torch.sin(y[:, :3]) - torch.sin(f[:, :3])
        expected_cos_sin = torch.cat([expected_cos, expected_sin], dim=-1)
        expected_identity = y[:, 3:6] - f[:, 3:6]

        assert torch.allclose(r_cos_sin, expected_cos_sin)
        assert torch.allclose(r_identity, expected_identity)

    def test_mixed_transform_jvp(self, device):
        """Test JVP through concatenated transform."""
        transform = ConcatenatedResidualTransform([
            (slice(0, 3), CosSinResidualTransform(3)),
            (slice(3, 6), IdentityResidualTransform(3)),
        ])

        y = torch.randn(10, 6, dtype=dtype, device=device)
        f = torch.randn(10, 6, dtype=dtype, device=device, requires_grad=True)
        df = torch.randn(10, 6, dtype=dtype, device=device)

        cache = transform.build_cache(y, f.detach())
        jvp_analytic = transform.jvp(cache, df, None)

        # Verify against autograd
        _, jvp_autograd = torch.autograd.functional.jvp(
            lambda f_value: transform.residuals(y, f_value),
            f.detach(),
            df,
        )
        assert torch.allclose(jvp_analytic, jvp_autograd)

        # Also verify the expected block structure.
        # First 6 outputs: cos/sin of angles
        sin_f = torch.sin(f[:, :3].detach())
        cos_f = torch.cos(f[:, :3].detach())
        expected_cos_jvp = sin_f * df[:, :3]
        expected_sin_jvp = -cos_f * df[:, :3]
        expected_action_jvp = -df[:, 3:6]

        expected = torch.cat([expected_cos_jvp, expected_sin_jvp, expected_action_jvp], dim=-1)
        assert torch.allclose(jvp_analytic, expected)

    def test_mixed_transform_vjp(self, device):
        """Test VJP through concatenated transform."""
        transform = ConcatenatedResidualTransform([
            (slice(0, 3), CosSinResidualTransform(3)),
            (slice(3, 6), IdentityResidualTransform(3)),
        ])

        y = torch.randn(10, 6, dtype=dtype, device=device)
        f = torch.randn(10, 6, dtype=dtype, device=device, requires_grad=True)
        w = torch.randn(10, 9, dtype=dtype, device=device)

        cache = transform.build_cache(y, f.detach())
        vjp_analytic = transform.vjp(cache, w, None)

        # Verify against autograd
        r = transform.residuals(y, f)
        vjp_autograd = torch.autograd.grad(r, f, grad_outputs=w)[0]

        assert torch.allclose(vjp_analytic, vjp_autograd, atol=1e-10, rtol=1e-10)


class TestResidualTransformAdaptor:
    """Tests for ResidualTransformAdaptor with SegmentedAdaptor."""

    def test_basic_construction(self, segmented_adaptor):
        """Test that adaptor can be constructed."""
        transform = IdentityResidualTransform(n_out=3)
        adaptor = ResidualTransformAdaptor(segmented_adaptor, transform)

        assert adaptor.transform is transform
        assert adaptor.provider is segmented_adaptor

    def test_residuals(self, segmented_adaptor, toy_batch, device):
        """Test residual computation through the adaptor."""
        transform = IdentityResidualTransform(n_out=3)
        adaptor = ResidualTransformAdaptor(segmented_adaptor, transform)

        x, y = toy_batch
        segments = torch.arange(4, device=device)
        segmented_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)
        r = adaptor.residuals(cache)

        # For identity transform, r = y - f
        f = segmented_adaptor(x)
        expected = y - f

        assert torch.allclose(r, expected, atol=1e-10)

    def test_jvp_chain_rule(self, segmented_adaptor, toy_batch, device):
        """Test that JVP correctly chains through transform and provider."""
        transform = IdentityResidualTransform(n_out=3)
        adaptor = ResidualTransformAdaptor(segmented_adaptor, transform)

        x, y = toy_batch
        segments = torch.arange(4, device=device)
        segmented_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)

        # Get parameter count for this block
        P = segmented_adaptor.num_parameters_active()
        v = torch.randn(P, dtype=dtype, device=device)

        # Adaptor JVP
        jvp_adaptor = adaptor.jvp(cache, v, None)

        # For identity transform, JVP should equal provider's JVP
        # (since identity transform has Jacobian = -I w.r.t. f)
        jvp_provider = segmented_adaptor.jvp(cache["provider"], v, None)

        # Provider returns -(df/dθ · v), adaptor should return same for identity
        assert torch.allclose(jvp_adaptor, jvp_provider, atol=1e-10)

    def test_vjp_chain_rule(self, segmented_adaptor, toy_batch, device):
        """Test that VJP correctly chains through transform and provider."""
        transform = IdentityResidualTransform(n_out=3)
        adaptor = ResidualTransformAdaptor(segmented_adaptor, transform)

        x, y = toy_batch
        segments = torch.arange(4, device=device)
        segmented_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)

        B, O = y.shape
        w = torch.randn(B, O, dtype=dtype, device=device)

        # Adaptor VJP (returns flattened (P,))
        vjp_adaptor = adaptor.vjp(cache, w, None)

        # For identity transform, VJP should equal provider's VJP
        # Provider returns (O, P_per_output) in OSTP order, flatten to compare
        vjp_provider = segmented_adaptor.vjp(cache["provider"], w, None).flatten()

        assert torch.allclose(vjp_adaptor, vjp_provider, atol=1e-10)

    def test_cossin_transform_integration(self, device):
        """Test ResidualTransformAdaptor with CosSinResidualTransform."""
        # Create model with 3 outputs (angles)
        model = nestynet.nets.NestyNet_Model(
            'G_Model', 3, 2, 4, 0.1, dtype, device
        )
        base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        # Wrap with cos/sin transform
        transform = CosSinResidualTransform(n_angles=3)
        adaptor = ResidualTransformAdaptor(base_adaptor, transform)

        # Create data
        B = 16
        x = torch.randn(B, 2, dtype=dtype, device=device)
        y = torch.randn(B, 3, dtype=dtype, device=device)

        segments = torch.arange(4, device=device)
        base_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)

        # Check output dimension
        assert cache["O"] == 6

        # Check residuals
        r = adaptor.residuals(cache)
        assert r.shape == (B, 6)

        f = base_adaptor(x)
        expected_cos = torch.cos(y) - torch.cos(f)
        expected_sin = torch.sin(y) - torch.sin(f)
        expected = torch.cat([expected_cos, expected_sin], dim=-1)
        assert torch.allclose(r, expected, atol=1e-10)

    def test_jvp_vjp_adjoint_consistency(self, segmented_adaptor, toy_batch, device):
        """Test that <jvp(v), w> = <v, vjp(w)> (adjoint property)."""
        transform = CosSinResidualTransform(n_angles=3)

        # Need a model with 3 outputs for cos/sin
        model = nestynet.nets.NestyNet_Model(
            'G_Model', 3, 2, 4, 0.1, dtype, device
        )
        base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)
        adaptor = ResidualTransformAdaptor(base_adaptor, transform)

        B = 16
        x = torch.randn(B, 2, dtype=dtype, device=device)
        y = torch.randn(B, 3, dtype=dtype, device=device)

        segments = torch.arange(4, device=device)
        base_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)

        P = base_adaptor.num_parameters_active()
        v = torch.randn(P, dtype=dtype, device=device)
        w = torch.randn(B, 6, dtype=dtype, device=device)  # 6 = 2 * 3 angles

        jvp_result = adaptor.jvp(cache, v, None)  # (B, 6)
        vjp_result = adaptor.vjp(cache, w, None)  # (P,)

        # <jvp(v), w> should equal <v, vjp(w)>
        lhs = (jvp_result * w).sum()
        rhs = (v * vjp_result).sum()

        assert torch.allclose(lhs, rhs, atol=1e-8, rtol=1e-8)


class TestActionAngleLikeResiduals:
    """
    Tests for action-angle-like residual patterns.

    This verifies the pattern used in ActionAnglesAdaptor where:
    - 3 angles -> 6 cos/sin residuals
    - 3 actions -> 3 identity residuals
    - Total: 6 inputs -> 9 outputs
    """

    def test_action_angle_pattern(self, device):
        """Test the full action-angle residual pattern."""
        # Create model with 6 outputs (3 angles + 3 actions)
        model = nestynet.nets.NestyNet_Model(
            'G_Model', 6, 2, 4, 0.1, dtype, device
        )
        base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        # Create concatenated transform: angles -> cos/sin, actions -> identity
        transform = ConcatenatedResidualTransform([
            (slice(0, 3), CosSinResidualTransform(3)),  # 3 angles -> 6
            (slice(3, 6), IdentityResidualTransform(3)),  # 3 actions -> 3
        ])
        adaptor = ResidualTransformAdaptor(base_adaptor, transform)

        # Create data
        B = 16
        x = torch.randn(B, 2, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)

        segments = torch.arange(4, device=device)
        base_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)

        # Verify output dimension
        assert cache["O"] == 9

        # Verify residuals
        r = adaptor.residuals(cache)
        assert r.shape == (B, 9)

        f = base_adaptor(x)
        y_angles, y_actions = y[:, :3], y[:, 3:]
        f_angles, f_actions = f[:, :3], f[:, 3:]

        expected = torch.cat([
            torch.cos(y_angles) - torch.cos(f_angles),
            torch.sin(y_angles) - torch.sin(f_angles),
            y_actions - f_actions,
        ], dim=-1)

        assert torch.allclose(r, expected, atol=1e-10)

    def test_fit_js_only_pattern(self, device):
        """Test the fit_Js_only pattern (actions only, no angles)."""
        model = nestynet.nets.NestyNet_Model(
            'G_Model', 6, 2, 4, 0.1, dtype, device
        )
        base_adaptor = nestynet.adaptors.SegmentedAdaptor(model)

        # Only use identity transform on actions (skip angles)
        # This is like fit_Js_only=True in ActionAnglesAdaptor
        class ActionsOnlyResidualTransform(IdentityResidualTransform):
            """Extract only actions (indices 3:6) for residuals."""

            def residuals(self, y, f):
                return y[..., 3:6] - f[..., 3:6]

            def build_cache(self, y, f):
                return {"y": y, "f": f, "y_actions": y[..., 3:6], "f_actions": f[..., 3:6]}

            def jvp(self, cache, df, out_dim=None):
                df_actions = df[..., 3:6]
                if out_dim is None:
                    return -df_actions
                return -df_actions[..., out_dim]

            def vjp(self, cache, w, out_dim=None):
                f = cache["f"]
                if out_dim is None:
                    result = torch.zeros_like(f)
                    result[..., 3:6] = -w
                    return result
                result = torch.zeros_like(f)
                result[..., 3 + out_dim] = -w
                return result

        transform = ActionsOnlyResidualTransform(n_out=3)
        adaptor = ResidualTransformAdaptor(base_adaptor, transform)

        B = 16
        x = torch.randn(B, 2, dtype=dtype, device=device)
        y = torch.randn(B, 6, dtype=dtype, device=device)

        segments = torch.arange(4, device=device)
        base_adaptor.pre_block({"segments": segments})

        cache = adaptor.build_cache((x, y), segments=segments)

        # Verify output dimension is 3 (actions only)
        assert cache["O"] == 3

        r = adaptor.residuals(cache)
        assert r.shape == (B, 3)

        f = base_adaptor(x)
        expected = y[:, 3:6] - f[:, 3:6]
        assert torch.allclose(r, expected, atol=1e-10)
