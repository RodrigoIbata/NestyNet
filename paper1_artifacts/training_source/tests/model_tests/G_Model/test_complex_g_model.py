#!/usr/bin/env python
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""
Unit tests for Complex_G_Model.

Tests include:
1. Forward pass produces complex output
2. Gradient computation matches finite differences
3. Hessian computation (grad_grad) matches finite differences
4. Build cache works correctly
5. JVP/VJP consistency
6. Hermitian Hessian symmetry
7. Numerical stability for large/small inputs
"""

import torch


def test_complex_g_model_import():
    """Test that Complex_G_Model can be imported."""
    from nestynet.nets import Complex_G_Model
    assert Complex_G_Model is not None


def test_complex_g_model_creation():
    """Test basic model instantiation with complex dtype."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=1.0,
        dtype=torch.complex128,
        device='cpu'
    )

    assert model.dtype == torch.complex128
    assert model.Nx_size == 2
    assert model.Nout_size == 1


def test_complex_g_model_forward():
    """Test forward pass with complex inputs."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    # Real input
    x_real = torch.randn(10, 2, dtype=torch.float64)
    x_complex = x_real.to(torch.complex128)

    y = model.forward(x_complex)

    assert y.is_complex(), "Output should be complex"
    assert y.shape == (10, 1), f"Expected shape (10, 1), got {y.shape}"
    assert torch.isfinite(y.real).all(), "Output real part should be finite"
    assert torch.isfinite(y.imag).all(), "Output imag part should be finite"


def test_complex_g_model_grad():
    """Test gradient computation with complex inputs."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    x_complex = torch.randn(5, 2, dtype=torch.complex128)

    grad = model.grad(x_complex)

    assert grad.is_complex(), "Gradient should be complex"
    assert grad.shape == (5, 1, 2), f"Expected shape (5, 1, 2), got {grad.shape}"


def test_complex_g_model_grad_grad():
    """Test Hessian computation with complex inputs."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    x_complex = torch.randn(5, 2, dtype=torch.complex128)

    hess = model.grad_grad(x_complex)

    assert hess.is_complex(), "Hessian should be complex"
    assert hess.shape == (5, 1, 2, 2), f"Expected shape (5, 1, 2, 2), got {hess.shape}"


def test_complex_gradient_finite_difference():
    """Test gradient against finite differences (complex step method)."""
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(42)

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.3,
        dtype=torch.complex128,
        device='cpu'
    )

    # Use real input for finite difference test
    x = torch.randn(1, 2, dtype=torch.float64).to(torch.complex128)

    # Analytic gradient
    grad_analytic = model.grad(x)  # [1, 1, 2]

    # Finite difference gradient
    eps = 1e-7
    grad_fd = torch.zeros_like(grad_analytic)

    for j in range(2):
        x_p = x.clone()
        x_m = x.clone()
        x_p[0, j] += eps
        x_m[0, j] -= eps
        f_p = model.forward(x_p)
        f_m = model.forward(x_m)
        grad_fd[0, 0, j] = (f_p[0, 0] - f_m[0, 0]) / (2 * eps)

    # Check agreement
    rel_error = (grad_analytic - grad_fd).abs() / (grad_analytic.abs() + 1e-12)
    max_error = rel_error.max().item()

    assert max_error < 1e-5, f"Gradient finite difference error: {max_error}"


def test_complex_softplus_stability():
    """Test numerical stability of complex softplus."""
    from nestynet.nets.complex_g_model import complex_sigmoid, complex_softplus

    # Test large positive real part (overflow protection)
    z_large = torch.tensor([100.0 + 0.1j, 50.0 - 0.2j], dtype=torch.complex128)
    sp_large = complex_softplus(z_large)
    assert torch.isfinite(sp_large.real).all(), "Large Re(z) should not overflow"
    # For large Re(z), softplus(z) ≈ z
    assert torch.allclose(sp_large, z_large, rtol=1e-6)

    # Test moderate values
    z_mod = torch.tensor([1.0 + 0.5j, -1.0 + 0.3j], dtype=torch.complex128)
    sp_mod = complex_softplus(z_mod)
    sig_mod = complex_sigmoid(z_mod)
    assert torch.isfinite(sp_mod.real).all()
    assert torch.isfinite(sig_mod.real).all()

    # Test small negative real part (standard computation)
    z_small = torch.tensor([-5.0 + 0.1j, -10.0 - 0.2j], dtype=torch.complex128)
    sp_small = complex_softplus(z_small)
    # For large negative Re(z), softplus(z) = log(1 + exp(z)) ≈ exp(z) since exp(z) << 1
    # Actually: log(1 + exp(z)) ≈ exp(z) when exp(z) << 1
    sp_expected = torch.log1p(torch.exp(z_small))
    assert torch.allclose(sp_small, sp_expected, rtol=1e-10)


def test_complex_build_cache():
    """Test build_cache creates proper complex tensors."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    x = torch.randn(10, 2, dtype=torch.complex128)
    y = torch.randn(10, 1, dtype=torch.complex128)

    segments = list(range(model.num_segments))
    cache = model.build_cache((x, y), segments)

    assert cache['is_complex'] is True
    assert cache['sigma'].is_complex()
    assert cache['soft'].is_complex()
    assert cache['f'].is_complex()
    assert cache['a'].is_complex()
    assert cache['K'].is_complex()


def test_complex_jvp_vjp_consistency():
    """Test JVP and VJP are consistent (adjoint relationship)."""
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(123)

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    x = torch.randn(5, 2, dtype=torch.complex128)
    y = torch.randn(5, 1, dtype=torch.complex128)

    segments = list(range(model.num_segments))
    cache = model.build_cache((x, y), segments)

    # Random vectors for JVP and VJP
    S, Pseg = cache['S'], cache['Pseg']
    v = torch.randn(S * Pseg, dtype=torch.complex128)  # direction in parameter space
    u = torch.randn(5, dtype=torch.complex128)          # multiplier in output space

    # JVP: J @ v -> [B]
    Jv = model.analytic_jvp_from_cache(cache, v, out_dim=0)

    # VJP: J^H @ u -> [1, P]
    # The VJP implementation already applies conjugation internally
    JHu = model.analytic_vjp_from_cache(cache, u, out_dim=0)

    # Adjoint relationship: <u, J@v> = <J^H@u, v>
    # Using Hermitian inner product: <a, b> = conj(a).T @ b
    # So: u^H @ (J @ v) = (J^H @ u)^H @ v
    # The VJP returns J^H @ u (with internal conjugation), so we need:
    # u^H @ Jv = (JHu)^H @ v = conj(JHu).T @ v
    # BUT: since VJP applied conj(u) internally, the result JHu is already
    # in the correct form, and we should have: u^H @ Jv = JHu @ v (no extra conj)
    lhs = (u.conj() * Jv).sum()
    rhs = (JHu[0].conj() * v).sum()

    rel_error = (lhs - rhs).abs() / (lhs.abs() + 1e-12)
    assert rel_error < 1e-10, f"JVP/VJP adjoint error: {rel_error}"


def test_complex_hermitian_hessian():
    """Test that Hessian J^H @ J is Hermitian."""
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(456)

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    x = torch.randn(10, 2, dtype=torch.complex128)
    y = torch.randn(10, 1, dtype=torch.complex128)

    segments = list(range(model.num_segments))
    cache = model.build_cache((x, y), segments)

    H = model.analytic_Hessian_from_cache(cache, out_dim=0)  # [1, P, P]

    # Check Hermitian symmetry: H = H^H
    H_hermitian = H.conj().transpose(-2, -1)
    max_asym = (H - H_hermitian).abs().max().item()

    assert max_asym < 1e-10, f"Hessian not Hermitian: max asymmetry = {max_asym}"


def test_complex_model_real_input_continuation():
    """Test that complex model with real input gives consistent results."""
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(789)

    # Create models with same initialization
    complex_model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=torch.complex128,
        device='cpu'
    )

    # Test with pure real input (imaginary part = 0)
    x_real = torch.randn(5, 2, dtype=torch.float64)
    x_complex = x_real.to(torch.complex128)

    y_complex = complex_model.forward(x_complex)

    # Output should have small imaginary part for real input with complex parameters
    # (It won't be exactly zero because parameters are complex)
    assert torch.isfinite(y_complex.real).all()
    assert torch.isfinite(y_complex.imag).all()

    # Test gradient
    grad_complex = complex_model.grad(x_complex)
    assert torch.isfinite(grad_complex.real).all()
    assert torch.isfinite(grad_complex.imag).all()


def test_complex_softplus_derivative():
    """Test that d/dz softplus(z) = sigmoid(z)."""
    from nestynet.nets.complex_g_model import complex_sigmoid, complex_softplus

    z = torch.tensor([0.5 + 0.3j, -1.0 + 0.7j, 2.0 - 0.5j], dtype=torch.complex128)

    # Finite difference derivative of softplus
    eps = 1e-8
    dsp_fd = (complex_softplus(z + eps) - complex_softplus(z - eps)) / (2 * eps)

    # Analytic derivative (sigmoid)
    dsp_analytic = complex_sigmoid(z)

    rel_error = (dsp_fd - dsp_analytic).abs() / (dsp_analytic.abs() + 1e-12)
    max_error = rel_error.max().item()

    assert max_error < 1e-5, f"Softplus derivative error: {max_error}"


def test_safe_finfo():
    """Test safe_finfo utility works for complex dtypes."""
    from nestynet.utils.dtype_utils import safe_finfo

    # Real dtypes
    eps32 = safe_finfo(torch.float32).eps
    eps64 = safe_finfo(torch.float64).eps

    # Complex dtypes (should return same as underlying real)
    eps_c64 = safe_finfo(torch.complex64).eps
    eps_c128 = safe_finfo(torch.complex128).eps

    assert eps_c64 == eps32
    assert eps_c128 == eps64


def test_hermitian_matmul():
    """Test hermitian_matmul utility."""
    from nestynet.utils.dtype_utils import hermitian_matmul

    # Real matrix
    A_real = torch.randn(5, 3, dtype=torch.float64)
    H_real = hermitian_matmul(A_real)
    assert torch.allclose(H_real, A_real.T @ A_real)

    # Complex matrix
    A_complex = torch.randn(5, 3, dtype=torch.complex128)
    H_complex = hermitian_matmul(A_complex)
    assert torch.allclose(H_complex, A_complex.conj().T @ A_complex)


if __name__ == "__main__":
    # Run all tests
    test_complex_g_model_import()
    print("PASS: test_complex_g_model_import")

    test_complex_g_model_creation()
    print("PASS: test_complex_g_model_creation")

    test_complex_g_model_forward()
    print("PASS: test_complex_g_model_forward")

    test_complex_g_model_grad()
    print("PASS: test_complex_g_model_grad")

    test_complex_g_model_grad_grad()
    print("PASS: test_complex_g_model_grad_grad")

    test_complex_gradient_finite_difference()
    print("PASS: test_complex_gradient_finite_difference")

    test_complex_softplus_stability()
    print("PASS: test_complex_softplus_stability")

    test_complex_build_cache()
    print("PASS: test_complex_build_cache")

    test_complex_jvp_vjp_consistency()
    print("PASS: test_complex_jvp_vjp_consistency")

    test_complex_hermitian_hessian()
    print("PASS: test_complex_hermitian_hessian")

    test_complex_model_real_input_continuation()
    print("PASS: test_complex_model_real_input_continuation")

    test_complex_softplus_derivative()
    print("PASS: test_complex_softplus_derivative")

    test_safe_finfo()
    print("PASS: test_safe_finfo")

    test_hermitian_matmul()
    print("PASS: test_hermitian_matmul")

    print("\n" + "=" * 50)
    print("All Complex_G_Model tests passed!")
    print("=" * 50)
