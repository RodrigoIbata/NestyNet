# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Pendulum Hamilton-Jacobi from Data
==================================

This example demonstrates learning action-angle coordinates for the simple
pendulum from simulated data, using NestyNet's implicit differentiation
framework.

The pendulum is an ideal test case because:
- 1D simplifies everything (scalar implicit solves)
- Analytic action J(E) and frequency Omega(E) are known for validation
- It provides a genuine HJ-from-data problem with interesting physics

Physics Background
------------------
The dimensionless pendulum Hamiltonian is:

    H(q, p) = p^2/2 + (1 - cos(q))

where:
- q is the angle from vertical (q=0 is down)
- p is the angular momentum
- Energy E in [0, 2) for librations (oscillations)
- Energy E > 2 for rotations (full circles)
- Separatrix at E = 2

We use a harmonic oscillator as the "toy" system:

    H_toy = p^2/2 + omega^2 q^2/2

with action-angle variables:
    J' = H_toy / omega
    theta' = atan2(p, omega*q)

Training Objective
------------------
We train a generating function G(theta', J) to recover the true pendulum
action J from toy coordinates (theta', J'). The training minimizes:

    ||J_true(E_true) - J_pred(theta', J'; params)||^2

where J_true(E) is computed analytically via quadrature.

Usage
-----
    python examples/Hamiltonian/Pendulum_HJ_from_data.py

The script will:
1. Generate pendulum orbit data
2. Create datasets using the generalized HJ dataset classes
3. Train the generating function using Levenberg-Marquardt
4. Report validation metrics and optionally plot results

Requirements: matplotlib (optional, for plotting)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import math

import torch

import nestynet
import nestynet.nets
import nestynet.optimizer
from nestynet.adaptors.pendulum_adaptors import (
    PendulumActionFinder1D,
    PendulumActionsImplicitProvider,
)
from nestynet.dataloader import PointwiseHJDataset
from nestynet_extras.pendulum import (
    generate_pendulum_orbits,
    harmonic_toy_from_xv,
    pendulum_action_from_energy,
    pendulum_energy_from_xv,
)

# Configuration
SEED = 42
DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data parameters
N_ORBITS = 20
N_STEPS = 200
E_RANGE = (0.2, 1.6)  # Stay away from separatrix at E=2
T_SPAN = (0.0, 30.0)
OMEGA_TOY = 1.0

# Model parameters
NUM_SEGMENTS = 32
MODEL_SCALE = 0.1
GEN_FUNC_SCALE = 0.1  # Scale for generating function output

# Training parameters
MAX_EPOCHS = 500
BATCH_SIZE = 4096  # Use full batch for stable LM optimization


def main():
    print("=" * 60)
    print("Pendulum HJ from Data - Supervised Action Learning")
    print("=" * 60)

    # Set random seed
    torch.manual_seed(SEED)
    print(f"\nDevice: {DEVICE}")
    print(f"Dtype: {DTYPE}")

    # -------------------------------------------------------------------------
    # Step 1: Generate pendulum orbit data
    # -------------------------------------------------------------------------
    print("\n--- Step 1: Generate Orbit Data ---")

    xv_list, t_list, toy_list, E_list = generate_pendulum_orbits(
        n_orbits=N_ORBITS,
        n_steps=N_STEPS,
        E_range=E_RANGE,
        t_span=T_SPAN,
        omega_toy=OMEGA_TOY,
        seed=SEED,
        dtype=DTYPE,
        device=DEVICE,
    )

    print(f"Generated {N_ORBITS} orbits with {N_STEPS} steps each")
    print(f"Energy range: [{E_RANGE[0]:.2f}, {E_RANGE[1]:.2f}]")

    # Pool raw data for later use
    E_all = torch.cat(E_list, dim=0)  # (N_total,)
    print(f"Total samples: {sum(xv.shape[0] for xv in xv_list)}")

    # -------------------------------------------------------------------------
    # Step 2: Create HJ dataset using generalized PointwiseHJDataset
    # -------------------------------------------------------------------------
    print("\n--- Step 2: Create HJ Dataset ---")

    # Define the target function: xv -> J_true
    def pendulum_target_func(xv):
        """Compute true pendulum action J from phase-space (q, p)."""
        E = pendulum_energy_from_xv(xv)
        J = pendulum_action_from_energy(E)
        return J

    # Create dataset using the generalized HJ dataset class
    dataset = PointwiseHJDataset(
        xv_data=xv_list,
        toy_map=harmonic_toy_from_xv,
        target_func=pendulum_target_func,
        device=DEVICE,
        dtype=DTYPE,
    )

    # Get all data for later evaluation
    x_data, y_data = dataset.get_all_data()
    J_true = y_data.squeeze(-1)

    print(f"Dataset: {len(dataset)} samples")
    print(f"  phase_dim={dataset.phase_dim}, toy_dim={dataset.toy_dim}, target_dim={dataset.target_dim}")
    print("Toy coordinate range:")
    print(f"  theta' in [{x_data[:, 0].min():.3f}, {x_data[:, 0].max():.3f}]")
    print(f"  J' in [{x_data[:, 1].min():.3f}, {x_data[:, 1].max():.3f}]")
    print(f"J_true range: [{J_true.min():.4f}, {J_true.max():.4f}]")

    # -------------------------------------------------------------------------
    # Step 3: Build model and provider
    # -------------------------------------------------------------------------
    print("\n--- Step 3: Build Model ---")

    # Create G_Model: input (cos(theta'), sin(theta'), J) -> output G
    # Nout=1 (scalar generating function), Nin=3 (features)
    wrapper = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 3, NUM_SEGMENTS, MODEL_SCALE, DTYPE, DEVICE
    )
    inner_model = wrapper.G_Model

    # Create action finder
    # PendulumActionFinder1D expects the base model directly
    finder = PendulumActionFinder1D(inner_model, scale=GEN_FUNC_SCALE)

    # Create provider
    provider = PendulumActionsImplicitProvider(finder)

    # Count parameters
    n_params = sum(p.numel() for p in inner_model.parameters())
    print(f"Model: G_Model with {NUM_SEGMENTS} segments")
    print(f"Total parameters: {n_params}")

    # -------------------------------------------------------------------------
    # Step 4: Create dataloader and optimizer
    # -------------------------------------------------------------------------
    print("\n--- Step 4: Setup Training ---")

    # Create dataloader directly from the PointwiseHJDataset
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=min(BATCH_SIZE, len(dataset)), shuffle=True
    )

    # Create residuals module factory - pass dataloader to ResidualsModule
    def provider_factory(_):
        return nestynet.optimizer.ResidualsModule(
            [provider], dataloader=dataloader, device=DEVICE
        )

    # Create optimizer
    # Note: chisq_tol=0.0 allows convergence to machine precision
    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=MAX_EPOCHS,
        iter_info=10,
        chisq_tol=0.0,
        verbose=True,
    )

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        inner_model.parameters(),
        [provider_factory],
        cfg=cfg,
    )

    print(f"Batch size: {min(BATCH_SIZE, len(dataset))}")
    print(f"Batches per epoch: {len(dataloader)}")

    # -------------------------------------------------------------------------
    # Step 5: Training loop
    # -------------------------------------------------------------------------
    print("\n--- Step 5: Training ---")
    print(f"{'Epoch':>6} | {'Loss':>12} | {'RMSE':>12}")
    print("-" * 40)

    losses = []

    for epoch in range(MAX_EPOCHS):
        # Single step processes all batches in the dataloader
        result = opt.step()
        loss = result[0] if isinstance(result, tuple) else result

        rmse = math.sqrt(abs(loss)) if loss > 0 else 0.0
        losses.append(loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"{epoch+1:>6} | {loss:>12.6e} | {rmse:>12.6f}")

        if opt.state.get("halt"):
            print(f"Converged at epoch {epoch+1}")
            break

    # -------------------------------------------------------------------------
    # Step 6: Evaluation
    # -------------------------------------------------------------------------
    print("\n--- Step 6: Evaluation ---")

    with torch.no_grad():
        # Predict actions for all data
        theta_J_pred = finder(x_data)  # (N, 2) = (theta, J)
        J_pred = theta_J_pred[:, 1]  # Get just the action

        # Compute errors
        errors = J_pred - J_true
        rmse = errors.pow(2).mean().sqrt().item()
        max_err = errors.abs().max().item()
        rel_err = (errors.abs() / J_true.abs().clamp(min=1e-8)).mean().item()

    print(f"Final RMSE: {rmse:.6f}")
    print(f"Max absolute error: {max_err:.6f}")
    print(f"Mean relative error: {rel_err:.2%}")

    # -------------------------------------------------------------------------
    # Step 7: Check action constancy along orbits
    # -------------------------------------------------------------------------
    print("\n--- Step 7: Action Constancy Check ---")

    with torch.no_grad():
        J_stds = []
        for i, toy_orbit in enumerate(toy_list[:5]):  # Check first 5 orbits
            theta_J_orbit = finder(toy_orbit)
            J_orbit = theta_J_orbit[:, 1]
            J_std = J_orbit.std().item()
            J_mean = J_orbit.mean().item()
            J_stds.append(J_std)
            print(f"  Orbit {i+1}: J_mean = {J_mean:.4f}, J_std = {J_std:.6f}")

        print(f"\nMean action std across orbits: {sum(J_stds)/len(J_stds):.6f}")

    # -------------------------------------------------------------------------
    # Step 8: Plotting (optional)
    # -------------------------------------------------------------------------
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Plot 1: J_pred vs J_true
        ax = axes[0]
        ax.scatter(
            J_true.cpu().numpy(), J_pred.cpu().numpy(), alpha=0.3, s=1, c="blue"
        )
        lims = [J_true.min().item(), J_true.max().item()]
        ax.plot(lims, lims, "r--", label="Perfect fit", linewidth=2)
        ax.set_xlabel("J_true")
        ax.set_ylabel("J_pred")
        ax.set_title("Predicted vs True Action")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 2: Error vs Energy
        ax = axes[1]
        ax.scatter(E_all.cpu().numpy(), errors.cpu().numpy(), alpha=0.3, s=1, c="blue")
        ax.axhline(0, color="r", linestyle="--", linewidth=2)
        ax.set_xlabel("Energy E")
        ax.set_ylabel("J_pred - J_true")
        ax.set_title("Prediction Error vs Energy")
        ax.grid(True, alpha=0.3)

        # Plot 3: Training loss
        ax = axes[2]
        ax.semilogy(range(1, len(losses) + 1), losses, "b-", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (chi-squared)")
        ax.set_title("Training Loss")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = os.path.join(os.path.dirname(__file__), "pendulum_hj_training.png")
        plt.savefig(output_path, dpi=150)
        print(f"\nPlot saved to: {output_path}")
        plt.show()

    except ImportError:
        print("\nMatplotlib not available - skipping plots")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)

    return finder, J_pred, J_true, losses


if __name__ == "__main__":
    main()
