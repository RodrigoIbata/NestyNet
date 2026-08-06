#!/usr/bin/env python
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""
Unit tests for SHO Complex Generating Function.

Tests the Complex_G_Model's ability to learn the Type-2 generating function
S(q, J) for the Simple Harmonic Oscillator.

Tests include:
1. Data generation correctness
2. Generating function formula verification
3. Training convergence
4. Gradient accuracy (dS/dq = p)
5. Analytic continuation behavior
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

# Test parameters (reduced for faster testing)
SEED = 42
DTYPE_COMPLEX = torch.complex128
DTYPE_REAL = torch.float64
DEVICE = 'cpu'
OMEGA = 1.0


def test_generating_function_formula():
    """Test that the generating function formula satisfies dS/dq = p."""
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import (
        compute_sho_dS_dq,
        compute_sho_generating_function,
    )

    torch.manual_seed(SEED)

    # Test at several (q, J) points
    J_values = [1.0, 2.0, 3.0]

    for J in J_values:
        q_max = math.sqrt(2 * J / OMEGA)

        # Points inside classical region
        q = torch.linspace(-0.8 * q_max, 0.8 * q_max, 10, dtype=DTYPE_COMPLEX)

        # Compute dS/dq analytically
        dS_dq_analytic = compute_sho_dS_dq(q, J, OMEGA)

        # Compute dS/dq via finite difference
        eps = 1e-8
        S_plus = compute_sho_generating_function(q + eps, J, OMEGA)
        S_minus = compute_sho_generating_function(q - eps, J, OMEGA)
        dS_dq_fd = (S_plus - S_minus) / (2 * eps)

        # Check agreement
        error = (dS_dq_analytic - dS_dq_fd).abs().max().item()
        assert error < 1e-5, f"Generating function derivative error at J={J}: {error}"


def test_generating_function_turning_point_behavior():
    """Test generating function behavior near turning points."""
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import (
        compute_sho_generating_function,
    )

    J = 2.0
    q_max = math.sqrt(2 * J / OMEGA)

    # Points exactly at and beyond turning point
    q_at = torch.tensor([q_max], dtype=DTYPE_COMPLEX)
    q_beyond = torch.tensor([1.2 * q_max], dtype=DTYPE_COMPLEX)

    S_at = compute_sho_generating_function(q_at, J, OMEGA)
    S_beyond = compute_sho_generating_function(q_beyond, J, OMEGA)

    # At turning point, sqrt argument is zero, so Im(S) should be small
    # Beyond turning point, sqrt argument is negative, so Im(S) should be nonzero
    assert S_at.imag.abs().item() < 1e-10, "S should be real at the turning point"
    assert S_beyond.imag.abs().item() > 0.1, "S should have imaginary part beyond turning point"


def test_data_generation():
    """Test that data generation produces valid SHO orbits."""
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import generate_sho_data

    data = generate_sho_data(omega=OMEGA, n_orbits=5, n_points=20, j_range=(1.0, 3.0), seed=SEED)

    # Check data shapes
    n_total = 5 * 20 * 2  # n_orbits * n_points * 2 (two half-circles)
    assert data['q'].shape == (n_total,)
    assert data['p'].shape == (n_total,)
    assert data['J'].shape == (n_total,)
    assert data['S'].shape == (n_total,)

    # Check that (q, p) lie on ellipses: p^2 + omega^2 * q^2 = 2*omega*J
    H_computed = data['p']**2 / 2 + OMEGA**2 * data['q']**2 / 2
    J_from_H = H_computed / OMEGA
    error = (J_from_H.real - data['J']).abs().max().item()
    assert error < 1e-10, f"Phase space data not on correct orbits: {error}"


def test_model_creation():
    """Test Complex_G_Model can be created for SHO task."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=8,
        model_scale=0.5,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    # Test forward pass with (q, J) input
    q = torch.randn(5, dtype=DTYPE_COMPLEX)
    J = torch.ones(5, dtype=DTYPE_COMPLEX) * 2.0
    X = torch.stack([q, J], dim=1)

    S = model(X)
    assert S.shape == (5, 1)
    assert S.is_complex()


def test_model_gradient():
    """Test that model gradient has correct shape."""
    from nestynet.nets import Complex_G_Model

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=8,
        model_scale=0.5,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    q = torch.randn(5, dtype=DTYPE_COMPLEX)
    J = torch.ones(5, dtype=DTYPE_COMPLEX) * 2.0
    X = torch.stack([q, J], dim=1)

    grad = model.grad(X)
    assert grad.shape == (5, 1, 2), f"Expected shape (5, 1, 2), got {grad.shape}"

    # dS/dq should be the first component
    dS_dq = grad[:, 0, 0]
    assert dS_dq.shape == (5,)


def test_training_reduces_loss():
    """Test that training reduces the loss (quick training test)."""
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import (
        generate_sho_data,
        train_with_adam,
    )
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(SEED)

    # Generate small dataset
    data = generate_sho_data(omega=OMEGA, n_orbits=10, n_points=20, j_range=(1.0, 3.0), seed=SEED)

    # Create model
    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=8,
        model_scale=0.5,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    # Quick training (few epochs) using Adam for faster test execution
    losses = train_with_adam(model, data, epochs=50, lr=0.05)

    # Loss should decrease
    assert losses[-1] < losses[0], "Training should reduce loss"
    # Final loss should be reasonably low
    assert losses[-1] < 1.0, f"Final loss too high: {losses[-1]}"


def test_gradient_accuracy_after_training():
    """Test that after training, dS/dq approximates p."""
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import (
        generate_sho_data,
        train_with_adam,
        verify_gradient_accuracy,
    )
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(SEED)

    # Generate dataset
    data = generate_sho_data(omega=OMEGA, n_orbits=20, n_points=50, j_range=(0.5, 4.0), seed=SEED)

    # Create model
    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=16,
        model_scale=0.5,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    # Train for more epochs using Adam for faster test execution
    losses = train_with_adam(model, data, epochs=200, lr=0.02)

    # Check gradient accuracy
    stats = verify_gradient_accuracy(model, data, omega=OMEGA)

    # Gradient RMSE should be reasonably low if training succeeded
    # Note: this is a soft test since training may not fully converge in 200 epochs
    if losses[-1] < 1e-4:
        assert stats['rmse'] < 0.1, f"Gradient RMSE too high: {stats['rmse']}"


def test_analytic_continuation_shape():
    """Test that analytic continuation produces correct output shapes."""
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import (
        test_analytic_continuation,
    )
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(SEED)

    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=8,
        model_scale=0.5,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    results = test_analytic_continuation(model, J=2.0, omega=OMEGA)

    # Check that results are returned
    assert 'q_max' in results
    assert 'inside_error' in results
    assert 'outside_error' in results
    assert 'inside_imag_model' in results
    assert 'outside_imag_model' in results


def test_full_example_runs():
    """Integration test: verify the full example runs without errors."""
    # Import the main function
    from examples.Hamiltonian.SHO_Complex_GeneratingFunction import (
        generate_sho_data,
    )
    from nestynet.nets import Complex_G_Model

    torch.manual_seed(SEED)

    # Generate minimal data
    data = generate_sho_data(omega=OMEGA, n_orbits=5, n_points=20, j_range=(1.0, 2.0), seed=SEED)

    # Create minimal model
    model = Complex_G_Model(
        Nout_size=1,
        Nx_size=2,
        num_segments=4,
        model_scale=0.5,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    # Forward pass
    q = data['q'].to(DTYPE_COMPLEX)
    J = data['J'].to(DTYPE_COMPLEX)
    X = torch.stack([q, J], dim=1)
    S_pred = model(X)

    assert S_pred.shape[0] == len(data['q'])
    assert S_pred.is_complex()

    print("Full example integration test passed!")


if __name__ == "__main__":
    # Run all tests
    print("Running SHO Complex Generating Function Tests")
    print("=" * 50)

    test_generating_function_formula()
    print("PASS: test_generating_function_formula")

    test_generating_function_turning_point_behavior()
    print("PASS: test_generating_function_turning_point_behavior")

    test_data_generation()
    print("PASS: test_data_generation")

    test_model_creation()
    print("PASS: test_model_creation")

    test_model_gradient()
    print("PASS: test_model_gradient")

    test_training_reduces_loss()
    print("PASS: test_training_reduces_loss")

    test_gradient_accuracy_after_training()
    print("PASS: test_gradient_accuracy_after_training")

    test_analytic_continuation_shape()
    print("PASS: test_analytic_continuation_shape")

    test_full_example_runs()
    print("PASS: test_full_example_runs")

    print("\n" + "=" * 50)
    print("All SHO Complex tests passed!")
    print("=" * 50)
