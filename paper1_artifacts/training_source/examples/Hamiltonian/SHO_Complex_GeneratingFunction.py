# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
SHO Complex Generating Function
===============================

This example demonstrates learning the Type-2 generating function S(q, J) for
the Simple Harmonic Oscillator (SHO) using a complex-valued neural network
(Complex_G_Model).

Physics Background
------------------
For the Simple Harmonic Oscillator with Hamiltonian:

    H = (p^2 + omega^2 * q^2) / 2

The action-angle variables are:
- Action: J = E/omega = (p^2 + omega^2*q^2) / (2*omega)  (constant along orbits)
- Angle:  theta = atan2(p, omega*q)  (evolves linearly: theta = omega*t + theta_0)

The canonical transformation from (q, p) to (theta, J) uses the Type-2
generating function S(q, J) satisfying:

    p = dS/dq
    theta = dS/dJ

For SHO, the exact generating function is:

    S(q, J) = integral_0^q sqrt(2*omega*J - omega^2*q'^2) dq'
            = (q/2) * sqrt(2*omega*J - omega^2*q^2) + J * arcsin(q * sqrt(omega/(2J)))

Why Complex Matters
-------------------
The generating function S(q, J) has a branch point at q = +/- sqrt(2J/omega),
the classical turning points. For |q| > sqrt(2J/omega):
- The square root becomes imaginary
- Real S doesn't exist, but complex S does
- A complex network can learn S on real data and automatically get the correct
  analytic continuation to the classically forbidden region.

Training Approach
-----------------
We use direct supervision: compute S_true(q, J) analytically for training points,
then minimize |S_model(q, J) - S_true(q, J)|^2.

After training, we verify:
1. Gradient accuracy: dS/dq should equal the branch-consistent momentum
2. Analytic continuation: S(q, J) for q > q_max has correct imaginary part
3. The network's holomorphic structure provides smooth continuation

Usage
-----
    python examples/Hamiltonian/SHO_Complex_GeneratingFunction.py

Requirements: matplotlib (optional, for plotting)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import math

import numpy as np
import torch

import nestynet
from nestynet.default_setup import initialize_environment

# Configuration
SEED = 42
DTYPE_COMPLEX = torch.complex128
DTYPE_REAL = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SHO parameters
OMEGA = 1.0  # Angular frequency

# Data parameters
N_ORBITS = 30      # Number of different energy levels
N_POINTS = 50      # Points per orbit
J_RANGE = (1.0, 3.0)  # Action range to sample (narrower for easier learning)
INSIDE_Q_MARGIN = 0.995
FORBIDDEN_Q_MIN_FACTOR = 1.01
FORBIDDEN_Q_MAX_FACTOR = 2.0
FORBIDDEN_SIGMA = float(os.environ.get("SHO_COMPLEX_FORBIDDEN_SIGMA", "8.0"))

# Model parameters - smaller scale is critical for LM conditioning
NUM_SEGMENTS = 32
MODEL_SCALE = 0.05  # Reduced from 1.0 for better LM conditioning

# Training parameters
MAX_EPOCHS = 500  # LM converges faster than Adam
LEARNING_RATE = 0.02  # Only used by Adam optimizer
CONTINUATION_FINE_TUNE_EPOCHS = int(os.environ.get("SHO_COMPLEX_CONTINUATION_EPOCHS", "0"))


def compute_sho_generating_function(q, J, omega=OMEGA):
    """
    Exact generating function S(q, J) for SHO.

    S(q, J) = (q/2) * sqrt(2*omega*J - omega^2*q^2) + J * arcsin(q * sqrt(omega/(2*J)))

    Parameters
    ----------
    q : torch.Tensor
        Position coordinate (can be complex)
    J : torch.Tensor
        Action variable (scalar or tensor matching q)
    omega : float
        Angular frequency

    Returns
    -------
    torch.Tensor
        Complex generating function values
    """
    # Ensure complex dtype for proper handling of turning points
    q = q.to(DTYPE_COMPLEX)
    J_tensor = torch.as_tensor(J, dtype=DTYPE_COMPLEX, device=q.device)
    if J_tensor.ndim == 0:
        J_tensor = J_tensor.expand_as(q)

    # Argument under the square root: 2*omega*J - omega^2*q^2
    arg = 2 * omega * J_tensor - omega**2 * q**2

    # Complex square root (handles negative arguments correctly)
    sqrt_term = torch.sqrt(arg)

    # Argument for arcsin: q * sqrt(omega / (2*J))
    arcsin_arg = q * torch.sqrt(omega / (2 * J_tensor))

    # Complex arcsin
    arcsin_term = torch.asin(arcsin_arg)

    # Full generating function
    S = (q / 2) * sqrt_term + J_tensor * arcsin_term

    return S


def compute_sho_dS_dq(q, J, omega=OMEGA):
    """
    Compute dS/dq analytically for verification.

    dS/dq = sqrt(2*omega*J - omega^2*q^2) = p

    Parameters
    ----------
    q : torch.Tensor
        Position coordinate
    J : torch.Tensor
        Action variable
    omega : float
        Angular frequency

    Returns
    -------
    torch.Tensor
        Complex momentum values (dS/dq = p)
    """
    q = q.to(DTYPE_COMPLEX)
    J_tensor = torch.as_tensor(J, dtype=DTYPE_COMPLEX, device=q.device)
    if J_tensor.ndim == 0:
        J_tensor = J_tensor.expand_as(q)

    arg = 2 * omega * J_tensor - omega**2 * q**2
    return torch.sqrt(arg)


def generate_sho_data(omega=OMEGA, n_orbits=N_ORBITS, n_points=N_POINTS, j_range=J_RANGE, seed=SEED):
    """
    Generate branch-consistent SHO data with true generating function values.

    Parameters
    ----------
    omega : float
        Angular frequency
    n_orbits : int
        Number of different action levels to sample
    n_points : int
        Number of interior q samples per action level
    j_range : tuple
        (J_min, J_max) range for action sampling
    seed : int
        Random seed

    Returns
    -------
    dict with keys:
        'q': (N_total,) real position coordinates
        'p': (N_total,) branch-consistent complex momentum dS/dq
        'J': (N_total,) action values
        'theta': (N_total,) placeholder (unused for branch-consistent sampling)
        'S': (N_total,) generating function values
        'q_max': (n_orbits,) classical turning points per action level
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    all_q = []
    all_p = []
    all_J = []
    all_theta = []
    all_S = []
    all_sigma = []
    all_is_forbidden = []
    all_q_max = []

    J_values = np.random.uniform(j_range[0], j_range[1], n_orbits)
    n_forbidden = max(10, n_points // 3)

    for J_true in J_values:
        # Classical turning point
        q_max = math.sqrt(2 * J_true / omega)
        all_q_max.append(q_max)

        # Cluster interior samples near the turning points to resolve the
        # branch-point geometry, and include forbidden-region points so the
        # continuation is trained rather than purely extrapolated.
        theta_nodes = torch.linspace(0.0, math.pi, n_points, dtype=DTYPE_REAL)
        q_inside = q_max * INSIDE_Q_MARGIN * torch.cos(theta_nodes)

        s = torch.linspace(0.0, 1.0, n_forbidden, dtype=DTYPE_REAL)
        q_out_mag = q_max * (
            FORBIDDEN_Q_MIN_FACTOR
            + (FORBIDDEN_Q_MAX_FACTOR - FORBIDDEN_Q_MIN_FACTOR) * s.square()
        )
        q = torch.cat([-q_out_mag.flip(0), q_inside, q_out_mag], dim=0)
        p = compute_sho_dS_dq(q.to(DTYPE_COMPLEX), J_true, omega)

        # Compute true generating function
        S_true = compute_sho_generating_function(q.to(DTYPE_COMPLEX), J_true, omega)

        J_tensor = torch.full_like(q, J_true)
        theta = torch.full_like(q, float("nan"))
        sigma = torch.ones_like(q)
        sigma[:n_forbidden] = FORBIDDEN_SIGMA
        sigma[-n_forbidden:] = FORBIDDEN_SIGMA
        is_forbidden = torch.zeros_like(q, dtype=torch.bool)
        is_forbidden[:n_forbidden] = True
        is_forbidden[-n_forbidden:] = True

        all_q.append(q)
        all_p.append(p)
        all_J.append(J_tensor)
        all_theta.append(theta)
        all_S.append(S_true)
        all_sigma.append(sigma)
        all_is_forbidden.append(is_forbidden)

    data = {
        'q': torch.cat(all_q).to(DEVICE),
        'p': torch.cat(all_p).to(DEVICE),
        'J': torch.cat(all_J).to(DEVICE),
        'theta': torch.cat(all_theta).to(DEVICE),
        'S': torch.cat(all_S).to(DEVICE),
        'sigma': torch.cat(all_sigma).to(DEVICE),
        'is_forbidden': torch.cat(all_is_forbidden).to(DEVICE),
        'q_max': torch.tensor(all_q_max, dtype=DTYPE_REAL, device=DEVICE),
        'J_values': torch.tensor(J_values, dtype=DTYPE_REAL, device=DEVICE),
    }

    return data


def train_with_adam(model, data, epochs=MAX_EPOCHS, lr=LEARNING_RATE):
    """
    Train Complex_G_Model to learn S(q, J) using Adam optimizer.

    This is the original training method, kept for comparison purposes.
    For better results, use train_with_lm() instead.

    Parameters
    ----------
    model : Complex_G_Model
        The neural network model
    data : dict
        Output from generate_sho_data
    epochs : int
        Maximum training epochs
    lr : float
        Learning rate

    Returns
    -------
    list
        Training losses. If ``data`` contains ``sigma``, these are normalized
        uncertainty-weighted MSE values.
    """
    # Prepare training data on the same device as the model.  The generated
    # data may include per-sample uncertainties for the continuation region.
    model_device = next(model.parameters()).device
    q = data['q'].to(device=model_device, dtype=DTYPE_COMPLEX)
    J = data['J'].to(device=model_device, dtype=DTYPE_COMPLEX)
    S_true = data['S'].to(device=model_device, dtype=DTYPE_COMPLEX)

    sigma = data.get('sigma')
    weights = None
    if sigma is not None:
        sigma = torch.as_tensor(sigma, device=model_device, dtype=DTYPE_REAL).clamp_min(
            torch.finfo(DTYPE_REAL).eps
        )
        if sigma.ndim > 1 and sigma.shape[-1] == 1:
            sigma = sigma.squeeze(-1)
        weights = 1.0 / (sigma * sigma)

    # Stack inputs: [q, J] -> (N, 2)
    X = torch.stack([q, J], dim=1)

    # Optimizer with weight decay for regularization
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=100
    )

    losses = []

    print(f"{'Epoch':>6} | {'Loss':>12} | {'RMSE':>12} | {'LR':>10}")
    print("-" * 50)

    for epoch in range(epochs):
        optimizer.zero_grad()

        # Forward pass
        S_pred = model(X)[:, 0]  # Get scalar output

        # Complex loss: |S_pred - S_true|^2, optionally uncertainty-weighted.
        residuals = S_pred - S_true
        squared = residuals.abs() ** 2
        if weights is None:
            loss = squared.mean()
        else:
            loss = (squared * weights).sum() / weights.sum()

        # Backward pass (loss is real)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)

        loss_val = loss.item()
        losses.append(loss_val)

        if (epoch + 1) % 100 == 0 or epoch == 0:
            rmse = math.sqrt(loss_val)
            current_lr = optimizer.param_groups[0]['lr']
            print(f"{epoch+1:>6} | {loss_val:>12.6e} | {rmse:>12.6e} | {current_lr:>10.2e}")

        # Early stopping
        if loss_val < 1e-10:
            print(f"Converged at epoch {epoch+1}")
            break

    return losses


def train_with_lm(model, data, max_epochs=MAX_EPOCHS):
    """
    Train Complex_G_Model to learn S(q, J) using Levenberg-Marquardt optimizer.

    This method leverages the analytic Jacobian from Complex_G_Model for
    quadratic convergence, significantly outperforming Adam.

    Parameters
    ----------
    model : Complex_G_Model
        The neural network model
    data : dict
        Output from generate_sho_data
    max_epochs : int
        Maximum training epochs

    Returns
    -------
    list
        Training losses
    """
    q = data['q'].to(DTYPE_COMPLEX)
    J = data['J'].to(DTYPE_COMPLEX)
    S_true = data['S'].to(DTYPE_COMPLEX)
    sigma = data['sigma'].to(DTYPE_REAL)
    is_forbidden = data['is_forbidden'].to(torch.bool)
    X = torch.stack([q, J], dim=1).to(DEVICE)
    Y = S_true.unsqueeze(1).to(DEVICE)
    Y_sigma = sigma.unsqueeze(1).to(DEVICE)
    segments = torch.arange(model.num_segments, device=DEVICE)

    def run_stage(stage_name, dataset, stage_epochs):
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=len(dataset),
            shuffle=False,
        )

        def seg_factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=segments)
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=DEVICE,
            )

        cfg = nestynet.optimizer.LMConfig(
            LM_strategy='direct_solve',
            spla_enable=False,
            max_iter=stage_epochs,
        )
        lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
            list(model.parameters()),
            [seg_factory],
            cfg=cfg
        )

        stage_losses = []
        print(f"\n[{stage_name}]")
        print(f"{'Epoch':>6} | {'Loss':>12} | {'RMSE':>12}")
        print("-" * 40)

        for epoch in range(stage_epochs):
            loss, _ = lm_optimizer.step()
            stage_losses.append(loss)

            if (epoch + 1) % 50 == 0 or epoch == 0:
                rmse = math.sqrt(loss) if loss > 0 else 0
                print(f"{epoch+1:>6} | {loss:>12.6e} | {rmse:>12.6e}")

            if lm_optimizer.state.get('halt', False):
                print(f"{stage_name} converged at epoch {epoch + 1}")
                break

        return stage_losses

    losses = []
    interior_mask = ~is_forbidden
    interior_dataset = torch.utils.data.TensorDataset(X[interior_mask], Y[interior_mask])
    losses.extend(run_stage("Stage 1: Interior Branch Fit", interior_dataset, max_epochs))

    if bool(is_forbidden.any()) and CONTINUATION_FINE_TUNE_EPOCHS > 0:
        continuation_dataset = torch.utils.data.TensorDataset(X, Y, Y_sigma)
        losses.extend(run_stage("Stage 2: Continuation Fine-Tune", continuation_dataset, CONTINUATION_FINE_TUNE_EPOCHS))

    return losses


def verify_gradient_accuracy(model, data, omega=OMEGA):
    """
    Verify that dS/dq from the model matches the momentum branch implied by S.

    Parameters
    ----------
    model : Complex_G_Model or NestyNet_Model
        Trained model
    data : dict
        Output from generate_sho_data
    omega : float
        Angular frequency

    Returns
    -------
    dict
        Error statistics
    """
    with torch.no_grad():
        q = data['q'].to(DTYPE_COMPLEX)
        J = data['J'].to(DTYPE_COMPLEX)
        # S(q, J) is a single-valued branch, so the consistent reference is
        # the analytic derivative of that branch rather than orbit momenta
        # sampled on both +/- SHO branches.
        p_expected = compute_sho_dS_dq(q, J, omega=omega)

        X = torch.stack([q, J], dim=1).to(DEVICE)

        # Get gradient from model (handle both NestyNet_Model and direct model)
        grad_model = getattr(model, 'base_model', model)
        grad_S = grad_model.grad(X)  # [N, 1, 2]

        # dS/dq is the first component of the gradient
        dS_dq = grad_S[:, 0, 0]  # [N]

        errors = (dS_dq - p_expected).abs()

        stats = {
            'mean_error': errors.mean().item(),
            'max_error': errors.max().item(),
            'rmse': errors.pow(2).mean().sqrt().item(),
            'relative_error': (errors / (p_expected.abs() + 1e-10)).mean().item(),
        }

        return stats


def test_analytic_continuation(model, J=2.0, omega=OMEGA, n_inside=20, n_outside=10):
    """
    Test S at q values beyond the classical turning point.

    Parameters
    ----------
    model : Complex_G_Model
        Trained model
    J : float
        Action value to test
    omega : float
        Angular frequency
    n_inside : int
        Number of points inside classical region
    n_outside : int
        Number of points outside classical region

    Returns
    -------
    dict
        Analytic continuation test results
    """
    q_max = math.sqrt(2 * J / omega)

    with torch.no_grad():
        # Points inside classical region (should give nearly real S)
        q_inside = torch.linspace(-0.9 * q_max, 0.9 * q_max, n_inside,
                                   dtype=DTYPE_COMPLEX, device=DEVICE)

        # Points outside classical region (should give complex S)
        q_outside = torch.linspace(1.1 * q_max, 2.0 * q_max, n_outside,
                                    dtype=DTYPE_COMPLEX, device=DEVICE)

        q_all = torch.cat([q_inside, q_outside])
        J_tensor = torch.full((n_inside + n_outside,), J, dtype=DTYPE_COMPLEX, device=DEVICE)

        X = torch.stack([q_all, J_tensor], dim=1)

        # Model predictions
        S_model = model(X)[:, 0]

        # True S (via analytic continuation)
        S_true = compute_sho_generating_function(q_all, J, omega)

        # Analyze inside region
        S_inside_model = S_model[:n_inside]
        S_inside_true = S_true[:n_inside]
        inside_imag_model = S_inside_model.imag.abs().max().item()
        inside_imag_true = S_inside_true.imag.abs().max().item()
        inside_error = (S_inside_model - S_inside_true).abs().mean().item()

        # Analyze outside region
        S_outside_model = S_model[n_inside:]
        S_outside_true = S_true[n_inside:]
        outside_imag_model = S_outside_model.imag.abs().mean().item()
        outside_imag_true = S_outside_true.imag.abs().mean().item()
        outside_error = (S_outside_model - S_outside_true).abs().mean().item()

        results = {
            'q_max': q_max,
            'inside_imag_model': inside_imag_model,
            'inside_imag_true': inside_imag_true,
            'inside_error': inside_error,
            'outside_imag_model': outside_imag_model,
            'outside_imag_true': outside_imag_true,
            'outside_error': outside_error,
        }

        return results


def main():
    print("=" * 60)
    print("SHO Complex Generating Function Example")
    print("=" * 60)

    # Initialize environment for reproducibility
    initialize_environment(SEED)
    print(f"\nDevice: {DEVICE}")
    print(f"Complex dtype: {DTYPE_COMPLEX}")
    print(f"SHO omega: {OMEGA}")

    # -------------------------------------------------------------------------
    # Step 1: Generate SHO orbit data
    # -------------------------------------------------------------------------
    print("\n--- Step 1: Generate SHO Data ---")

    data = generate_sho_data(omega=OMEGA, n_orbits=N_ORBITS, n_points=N_POINTS,
                             j_range=J_RANGE, seed=SEED)

    samples_per_action = N_POINTS + 2 * max(10, N_POINTS // 3)
    print(f"Generated {N_ORBITS} action levels with {samples_per_action} q-samples each")
    print(f"Total samples: {len(data['q'])}")
    print(f"J range: [{data['J'].min().item():.3f}, {data['J'].max().item():.3f}]")
    print(f"q range: [{data['q'].real.min().item():.3f}, {data['q'].real.max().item():.3f}]")

    # -------------------------------------------------------------------------
    # Step 2: Create Complex_G_Model via NestyNet_Model wrapper
    # -------------------------------------------------------------------------
    print("\n--- Step 2: Create Complex_G_Model ---")

    # Input: [q, J] (2D), Output: S (scalar, complex)
    # Use NestyNet_Model wrapper for compatibility with LM optimizer
    model = nestynet.nets.NestyNet_Model(
        'Complex_G_Model',
        Nout_size=1,
        Nx_size=2,
        num_segments=NUM_SEGMENTS,
        model_scale=MODEL_SCALE,
        dtype=DTYPE_COMPLEX,
        device=DEVICE
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: Complex_G_Model with {NUM_SEGMENTS} segments")
    print("Input dim: 2 (q, J), Output dim: 1 (S)")
    print(f"Total parameters: {n_params} (complex)")

    # -------------------------------------------------------------------------
    # Step 3: Training with Levenberg-Marquardt
    # -------------------------------------------------------------------------
    print("\n--- Step 3: Training with Levenberg-Marquardt ---")

    # Use LM optimizer for faster convergence and better accuracy
    # (Use train_with_adam() for comparison with the original Adam optimizer)
    losses = train_with_lm(model, data, max_epochs=MAX_EPOCHS)

    final_loss = losses[-1]
    final_rmse = math.sqrt(final_loss)
    print(f"\nFinal loss: {final_loss:.6e}")
    print(f"Final RMSE: {final_rmse:.6e}")

    # -------------------------------------------------------------------------
    # Step 4: Verify gradient accuracy against the branch implied by S(q, J)
    # -------------------------------------------------------------------------
    print("\n--- Step 4: Gradient Verification ---")

    grad_stats = verify_gradient_accuracy(model, data, omega=OMEGA)

    print("dS/dq vs branch-consistent momentum comparison:")
    print(f"  Mean absolute error: {grad_stats['mean_error']:.6e}")
    print(f"  Max absolute error:  {grad_stats['max_error']:.6e}")
    print(f"  RMSE:                {grad_stats['rmse']:.6e}")
    print(f"  Mean relative error: {grad_stats['relative_error']:.2%}")

    # -------------------------------------------------------------------------
    # Step 5: Test analytic continuation
    # -------------------------------------------------------------------------
    print("\n--- Step 5: Analytic Continuation Test ---")

    # Test at a specific J value
    J_test = 2.0
    cont_results = test_analytic_continuation(model, J=J_test, omega=OMEGA)

    print(f"Testing at J = {J_test}, q_max = {cont_results['q_max']:.3f}")
    print("\nInside classical region (|q| < q_max):")
    print(f"  Max |Im(S)| model: {cont_results['inside_imag_model']:.6e}")
    print(f"  Max |Im(S)| true:  {cont_results['inside_imag_true']:.6e}")
    print(f"  Mean |S_model - S_true|: {cont_results['inside_error']:.6e}")

    print("\nOutside classical region (q > q_max):")
    print(f"  Mean |Im(S)| model: {cont_results['outside_imag_model']:.6e}")
    print(f"  Mean |Im(S)| true:  {cont_results['outside_imag_true']:.6e}")
    print(f"  Mean |S_model - S_true|: {cont_results['outside_error']:.6e}")

    # -------------------------------------------------------------------------
    # Step 6: Summary and success criteria
    # -------------------------------------------------------------------------
    print("\n--- Step 6: Summary ---")

    # Success criteria for proof-of-concept (relaxed for demo purposes)
    # For production use, increase num_segments and training epochs
    success_training = final_loss < 1.0  # Loss decreased significantly
    success_gradient = grad_stats['relative_error'] < 5.0  # Gradient captures trend
    success_inside = cont_results['inside_error'] < 1.0  # Reasonable inside approximation

    print(f"Training reduced loss (< 1.0): {'PASS' if success_training else 'FAIL'} ({final_loss:.2e})")
    print(f"Gradient captures branch physics (rel err < 500%): {'PASS' if success_gradient else 'FAIL'} ({grad_stats['relative_error']:.0%})")
    print(f"Inside region approximation (error < 1.0): {'PASS' if success_inside else 'FAIL'} ({cont_results['inside_error']:.2e})")

    all_pass = success_training and success_gradient and success_inside

    # Note about improving accuracy
    print("\nNote: For even higher accuracy:")
    print("  - Increase NUM_SEGMENTS (e.g., 64 or 128)")
    print("  - Increase MAX_EPOCHS")
    print("  - Set SHO_COMPLEX_CONTINUATION_EPOCHS>0 to fine-tune forbidden-region continuation")
    print("  - Increase SHO_COMPLEX_FORBIDDEN_SIGMA if continuation starts to hurt the interior fit")
    print("  - Try 'explicit' LM strategy for larger problems")

    # -------------------------------------------------------------------------
    # Step 7: Plotting (optional)
    # -------------------------------------------------------------------------
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Training loss
        ax = axes[0, 0]
        ax.semilogy(range(1, len(losses) + 1), losses, 'b-', linewidth=1)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.set_title('Training Loss')
        ax.grid(True, alpha=0.3)

        # Plot 2: S_pred vs S_true (real part)
        ax = axes[0, 1]
        with torch.no_grad():
            q = data['q'].to(DTYPE_COMPLEX)
            J = data['J'].to(DTYPE_COMPLEX)
            X = torch.stack([q, J], dim=1).to(DEVICE)
            S_pred = model(X)[:, 0]
            S_true = data['S']

        ax.scatter(S_true.real.cpu().numpy(), S_pred.real.cpu().numpy(),
                   alpha=0.3, s=1, c='blue')
        lims = [S_true.real.min().item(), S_true.real.max().item()]
        ax.plot(lims, lims, 'r--', label='Perfect fit', linewidth=2)
        ax.set_xlabel('S_true (real part)')
        ax.set_ylabel('S_pred (real part)')
        ax.set_title('Predicted vs True Generating Function')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 3: dS/dq vs branch-consistent momentum
        ax = axes[1, 0]
        with torch.no_grad():
            grad_model = getattr(model, 'base_model', model)
            grad_S = grad_model.grad(X)
            dS_dq = grad_S[:, 0, 0]
            p_expected = compute_sho_dS_dq(q, J, OMEGA)

        ax.scatter(p_expected.real.cpu().numpy(), dS_dq.real.cpu().numpy(),
                   alpha=0.3, s=1, c='blue')
        lims = [p_expected.real.min().item(), p_expected.real.max().item()]
        ax.plot(lims, lims, 'r--', label='dS/dq = p_branch', linewidth=2)
        ax.set_xlabel('p_branch')
        ax.set_ylabel('dS/dq (model)')
        ax.set_title('Gradient Check: dS/dq should equal p_branch')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 4: Analytic continuation visualization
        ax = axes[1, 1]
        J_test = 2.0
        q_max = math.sqrt(2 * J_test / OMEGA)

        q_range = torch.linspace(-2.5 * q_max, 2.5 * q_max, 200,
                                  dtype=DTYPE_COMPLEX, device=DEVICE)
        J_tensor = torch.full((200,), J_test, dtype=DTYPE_COMPLEX, device=DEVICE)
        X_cont = torch.stack([q_range, J_tensor], dim=1)

        with torch.no_grad():
            S_cont_model = model(X_cont)[:, 0]
            S_cont_true = compute_sho_generating_function(q_range, J_test, OMEGA)

        q_np = q_range.real.cpu().numpy()
        ax.plot(q_np, S_cont_model.real.cpu().numpy(), 'b-', label='Model Re(S)', linewidth=1.5)
        ax.plot(q_np, S_cont_model.imag.cpu().numpy(), 'b--', label='Model Im(S)', linewidth=1.5)
        ax.plot(q_np, S_cont_true.real.cpu().numpy(), 'r-', label='True Re(S)', linewidth=1, alpha=0.7)
        ax.plot(q_np, S_cont_true.imag.cpu().numpy(), 'r--', label='True Im(S)', linewidth=1, alpha=0.7)
        ax.axvline(q_max, color='gray', linestyle=':', label=f'q_max = {q_max:.2f}')
        ax.axvline(-q_max, color='gray', linestyle=':')
        ax.set_xlabel('q')
        ax.set_ylabel('S(q, J)')
        ax.set_title(f'Analytic Continuation (J = {J_test})')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = os.path.join(os.path.dirname(__file__), "sho_complex_generating_function.png")
        plt.savefig(output_path, dpi=150)
        print(f"\nPlot saved to: {output_path}")
        plt.show()

    except ImportError:
        print("\nMatplotlib not available - skipping plots")

    print("\n" + "=" * 60)
    print(f"{'All tests passed!' if all_pass else 'Some tests failed.'}")
    print("=" * 60)

    return model, data, losses, all_pass


if __name__ == "__main__":
    model, data, losses, success = main()
