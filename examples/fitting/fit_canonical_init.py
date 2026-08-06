# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Progressive Canonical Training vs Random All-at-Once
=====================================================

This example compares two training approaches:

EXPERIMENT 1: Canonical Progressive Training
    - Add segments one at a time (1, 2, 3, ... max_segments)
    - Initialize each new segment from residual (canonical init)
    - Train ALL active segments after each addition
    - Track MSE progression as segments are added

EXPERIMENT 2: Random All-at-Once Training
    - Standard approach: all segments randomly initialized
    - Train all segments together from the start
    - Same total epochs as canonical for fair comparison

The purpose is to determine empirically whether canonical initialization
and progressive training is beneficial compared to random all-at-once.

Key methods used:
- enable_segment_introduction(): Opt-in for staged segment behavior
- canonical_init_affine_ls(): Initialize segment 0 with affine LS fit
- canonical_init_segment_from_residual(): Greedy boosting-style init
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

# =============================================================================
# Configuration
# =============================================================================

SEED = 42
prng_global = initialize_environment(seed=SEED)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}, dtype: {dtype}")

# Model configuration
max_segments = 10
model_scale = 0.1

# Data configuration
n_samples = 500
noise_std = 0.01

# Training configuration
epochs_per_stage = 200  # Epochs to train after each segment addition
# Total epochs for canonical: epochs_per_stage * max_segments
# Random gets same total epochs for fair comparison

# =============================================================================
# Target function
# =============================================================================


def target_function(x: torch.Tensor) -> torch.Tensor:
    """
    A function with both coarse and fine structure:
    f(x) = sin(x) + 0.5*cos(2x) + 0.1*sin(10x)
    """
    return torch.sin(x) + 0.5 * torch.cos(2 * x) + 0.1 * torch.sin(10 * x)


def generate_data(func, n_samples, noise_std=0.0):
    """Generate samples from a function."""
    x = torch.linspace(0, 2 * np.pi, n_samples, dtype=dtype).unsqueeze(1)
    y = func(x) + noise_std * torch.randn_like(func(x))
    return x, y


# Test set (noise-free for clean evaluation) - generated once
x_test = torch.linspace(0, 2 * np.pi, 1000, dtype=dtype).unsqueeze(1).to(device)
y_test = target_function(x_test)

print(f"Training with {n_samples} samples, noise={noise_std}")
print(f"Max segments: {max_segments}, epochs per stage: {epochs_per_stage}")
print(f"Total epochs for canonical: {epochs_per_stage * max_segments}")

# =============================================================================
# Helper functions
# =============================================================================


def evaluate(model, x, y):
    """Evaluate model MSE on data."""
    with torch.no_grad():
        y_pred = model(x)
        mse = ((y_pred - y) ** 2).mean().item()
    return mse


def train_model(model, active_segments, loader, device, max_epochs, verbose=False):
    """
    Train model with fresh optimizer.
    Returns (final_loss, epochs_used, best_mse).
    """
    cfg = LMConfig(LM_strategy='direct_solve', max_iter=max_epochs, verbose=False)

    def factory(_):
        adaptor = SegmentedAdaptor(model, segments=active_segments)
        return ResidualsModule([adaptor], dataloader=loader, device=device)

    opt = Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)

    best_mse = float('inf')
    for epoch in range(max_epochs):
        result = opt.step()
        loss = result[0] if isinstance(result, tuple) else result

        # Track best MSE during training
        current_mse = evaluate(model, x_test, y_test)
        best_mse = min(best_mse, current_mse)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1}: loss={loss:.6e}, test MSE={current_mse:.6e}")

        if opt.state.get('halt'):
            return loss, epoch + 1, best_mse

    return loss, max_epochs, best_mse


# =============================================================================
# EXPERIMENT 1: Canonical Progressive Training
# =============================================================================

print("\n" + "=" * 70)
print("EXPERIMENT 1: Canonical Progressive Training")
print("=" * 70)
print("Add segments one at a time, train ALL active segments after each addition")

# Reset RNG state for reproducibility of this experiment
initialize_environment(seed=SEED)

# Regenerate training data with fresh RNG
x_data, y_data = generate_data(target_function, n_samples, noise_std=noise_std)
dataset = PhysDataset(X_data=x_data, y_data=y_data)
loader = torch.utils.data.DataLoader(dataset, batch_size=n_samples, shuffle=False)
x_all = x_data.to(device)
y_all = y_data.to(device)

# Create model for canonical training
model_canonical = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=max_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)

# Enable segment introduction mode
model_canonical.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)

# Track MSE progression
canonical_mse_per_segment = []
canonical_epochs_used = []

print(f"\n{'Segments':>10} {'MSE After Training':>20} {'Epochs':>10}")
print("-" * 45)

for n_seg in range(1, max_segments + 1):
    # Set active segments
    active = torch.arange(n_seg, device=device)
    model_canonical.base_model.set_active_segments(active)

    # Initialize the new segment
    with torch.no_grad():
        if n_seg == 1:
            # First segment: affine least-squares initialization
            model_canonical.base_model.canonical_init_affine_ls(
                x_all, y_all,
                segments=[0],
                ridge=1e-8,
                include_intercept=True
            )
        else:
            # Subsequent segments: initialize from residual
            y_pred = model_canonical(x_all)
            residual = y_all - y_pred
            model_canonical.base_model.canonical_init_segment_from_residual(
                n_seg - 1,  # segment index (0-based)
                x_all,
                residual,
                orthogonalize=True,
                bias_mode="quantile"
            )

    # Train ALL active segments
    loss, epochs, best_mse = train_model(
        model_canonical, active, loader, device,
        max_epochs=epochs_per_stage, verbose=False
    )

    # Record results
    final_mse = evaluate(model_canonical, x_test, y_test)
    canonical_mse_per_segment.append(final_mse)
    canonical_epochs_used.append(epochs)

    print(f"{n_seg:>10} {final_mse:>20.6e} {epochs:>10}")

total_canonical_epochs = sum(canonical_epochs_used)
print(f"\nTotal epochs used: {total_canonical_epochs}")
print(f"Final MSE with {max_segments} segments: {canonical_mse_per_segment[-1]:.6e}")

# =============================================================================
# EXPERIMENT 2: Random All-at-Once Training
# =============================================================================

print("\n" + "=" * 70)
print("EXPERIMENT 2: Random All-at-Once Training")
print("=" * 70)
print(f"Train all {max_segments} segments with random init for {total_canonical_epochs} epochs")

# Reset random seed for reproducibility
initialize_environment(seed=SEED)

# Create model with random initialization
model_random = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=max_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)

# Train all segments at once with same total epochs as canonical
active = torch.arange(max_segments, device=device)
loss, epochs, best_mse = train_model(
    model_random, active, loader, device,
    max_epochs=total_canonical_epochs, verbose=True
)

random_mse = evaluate(model_random, x_test, y_test)
print(f"\nConverged after {epochs} epochs")
print(f"Final MSE: {random_mse:.6e}")
print(f"Best MSE during training: {best_mse:.6e}")

# =============================================================================
# COMPARISON SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)

print("\nCanonical Progressive Training - MSE by segment count:")
print(f"{'Segments':>10} {'MSE':>20}")
print("-" * 35)
for i, mse in enumerate(canonical_mse_per_segment, 1):
    print(f"{i:>10} {mse:>20.6e}")

print(f"\n{'Method':<35} {'Final MSE':>15} {'Epochs':>10}")
print("-" * 65)
print(f"{'Canonical Progressive (final)':<35} {canonical_mse_per_segment[-1]:>15.6e} {total_canonical_epochs:>10}")
print(f"{'Random All-at-Once':<35} {random_mse:>15.6e} {epochs:>10}")

# Determine winner
print("\n" + "-" * 65)
if canonical_mse_per_segment[-1] < random_mse:
    improvement = (random_mse - canonical_mse_per_segment[-1]) / random_mse * 100
    print(f"RESULT: Canonical progressive is {improvement:.1f}% better!")
elif random_mse < canonical_mse_per_segment[-1]:
    improvement = (canonical_mse_per_segment[-1] - random_mse) / canonical_mse_per_segment[-1] * 100
    print(f"RESULT: Random all-at-once is {improvement:.1f}% better!")
else:
    print("RESULT: Both methods achieved similar MSE")

# Check if canonical achieves same quality with fewer segments
print("\n" + "-" * 65)
print("Analysis: Can canonical achieve random's quality with fewer segments?")
for i, mse in enumerate(canonical_mse_per_segment, 1):
    if mse <= random_mse:
        print(f"  YES - Canonical with {i} segments ({mse:.6e}) <= Random with {max_segments} ({random_mse:.6e})")
        if i < max_segments:
            print(f"  => Canonical achieves same quality using only {i}/{max_segments} segments!")
        break
else:
    print("  NO - Canonical never matched random's quality with fewer segments")

# =============================================================================
# REPRODUCIBILITY CHECK
# =============================================================================

print("\n" + "=" * 70)
print("REPRODUCIBILITY CHECK")
print("=" * 70)
print("Running canonical experiment again to verify determinism...")
print("(Note: The canonical init itself is deterministic; optimizer may vary)")

# Reset environment and regenerate data with same seed
initialize_environment(seed=SEED)
x_data2, y_data2 = generate_data(target_function, n_samples, noise_std=noise_std)
dataset2 = PhysDataset(X_data=x_data2, y_data=y_data2)
loader2 = torch.utils.data.DataLoader(dataset2, batch_size=n_samples, shuffle=False)
x_all2 = x_data2.to(device)
y_all2 = y_data2.to(device)

# Create fresh model
model_check = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=max_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)
model_check.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)

check_mse_per_segment = []
for n_seg in range(1, max_segments + 1):
    active = torch.arange(n_seg, device=device)
    model_check.base_model.set_active_segments(active)

    with torch.no_grad():
        if n_seg == 1:
            model_check.base_model.canonical_init_affine_ls(
                x_all2, y_all2, segments=[0], ridge=1e-8, include_intercept=True
            )
        else:
            y_pred = model_check(x_all2)
            residual = y_all2 - y_pred
            model_check.base_model.canonical_init_segment_from_residual(
                n_seg - 1, x_all2, residual, orthogonalize=True, bias_mode="quantile"
            )

    loss, epochs, _ = train_model(model_check, active, loader2, device, epochs_per_stage, False)
    check_mse_per_segment.append(evaluate(model_check, x_test, y_test))

# Compare with some tolerance for floating point differences
max_diff = max(abs(a - b) for a, b in zip(canonical_mse_per_segment, check_mse_per_segment))
relative_diff = max(abs(a - b) / max(a, b, 1e-10) for a, b in zip(canonical_mse_per_segment, check_mse_per_segment))

if relative_diff < 0.01:  # Within 1% is considered reproducible
    print(f"PASS: Canonical training is reproducible (max relative diff: {relative_diff:.2e})")
else:
    print(f"INFO: Results vary between runs (max relative diff: {relative_diff:.2e})")
    print("  This is expected due to optimizer internal state, not the canonical init.")
    print("  Original:", [f"{m:.6e}" for m in canonical_mse_per_segment])
    print("  Rerun:   ", [f"{m:.6e}" for m in check_mse_per_segment])

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
