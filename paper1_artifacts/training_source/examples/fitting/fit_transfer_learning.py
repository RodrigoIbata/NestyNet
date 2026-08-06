# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Transfer Learning with MaskedProviderAdaptor
============================================

This example demonstrates a realistic transfer learning scenario:

1. STAGE 1 - Learn basis functions:
   Train on a "source" function to learn good feature representations (K parameters).
   The K parameters encode the nonlinear basis functions.

2. STAGE 2 - Transfer to target:
   Freeze the learned K parameters and only train amplitudes (a, b, c) on a
   "target" function that shares similar structure but different coefficients.

This mimics how neural networks are often pre-trained on large datasets and
then fine-tuned on smaller task-specific data with frozen early layers.

Physical analogy: Learning a set of basis functions (like Fourier modes or
wavelets) from one signal, then using those same bases to represent a
different but related signal.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor, freeze_types
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

prng_global = initialize_environment(seed=42)

# =============================================================================
# Define source and target functions
# =============================================================================

def source_function(x: torch.Tensor) -> torch.Tensor:
    """
    Source function: a smooth nonlinear function.
    Training on MANY samples teaches good basis functions.

    f(x) = exp(-x²) * sin(3πx)
    """
    return torch.exp(-x**2) * torch.sin(3 * np.pi * x)


def target_function(x: torch.Tensor) -> torch.Tensor:
    """
    Target function: same shape, different amplitude and slight shift.
    Uses similar nonlinear structure.

    f(x) = 1.5 * exp(-(x-0.2)²) * sin(3πx)
    """
    return 1.5 * torch.exp(-(x - 0.2)**2) * torch.sin(3 * np.pi * x)


def generate_data(func, n_samples, noise_std=0.05, x_range=(-2, 2)):
    """Generate noisy samples from a function."""
    x = torch.linspace(x_range[0], x_range[1], n_samples, dtype=dtype).unsqueeze(1)
    y = func(x) + noise_std * torch.randn_like(func(x))
    return x, y


# =============================================================================
# Training configuration
# =============================================================================

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}, dtype: {dtype}")

num_segments = 16
model_scale = 0.1

# Key transfer learning scenario:
# - Abundant source data (1000 samples, low noise)
# - Scarce target data (50 samples, higher noise)
n_source_samples = 1000
n_target_samples = 50
source_noise = 0.02
target_noise = 0.1

# =============================================================================
# STAGE 1: Train on source function (learn basis functions)
# =============================================================================

print("\n" + "="*70)
print("STAGE 1: Training on SOURCE function (learning basis functions)")
print("="*70)

# Create model
model = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=num_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)

# Generate source data (abundant, low noise)
x_source, y_source = generate_data(source_function, n_source_samples, noise_std=source_noise)
dataset_source = PhysDataset(X_data=x_source, y_data=y_source)
loader_source = torch.utils.data.DataLoader(dataset_source, batch_size=n_source_samples, shuffle=False)
print(f"Source data: {n_source_samples} samples, noise={source_noise}")

# Create adaptor and optimizer for Stage 1 (train ALL parameters)
def factory_stage1(_):
    adaptor = SegmentedAdaptor(model)
    return ResidualsModule([adaptor], dataloader=loader_source, device=device)

cfg = LMConfig(LM_strategy='direct_solve', max_iter=200, verbose=False)
opt1 = Predictive_LM_Optimizer(model.parameters(), [factory_stage1], cfg=cfg)

# Train Stage 1
print(f"Training on source function with {sum(p.numel() for p in model.parameters())} parameters...")
for epoch in range(200):
    result = opt1.step()
    loss = result[0] if isinstance(result, tuple) else result
    if epoch % 50 == 0:
        print(f"  Epoch {epoch:3d}: loss = {loss:.6f}")
    if opt1.state.get('halt'):
        print(f"  Converged at epoch {epoch}")
        break

# Evaluate on source
with torch.no_grad():
    y_pred_source = model(x_source.to(device))
    mse_source = ((y_pred_source.cpu() - y_source)**2).mean().item()
print(f"Final source MSE: {mse_source:.6f}")

# Store K parameters for comparison
K_after_stage1 = model.base_model.K_fit.data.clone()

# =============================================================================
# STAGE 2: Transfer to target function (freeze K, train only a, b, c)
# =============================================================================

print("\n" + "="*70)
print("STAGE 2: Transfer learning to TARGET function")
print("="*70)
print("Freezing K parameters (basis functions), training only amplitudes (a, b, c)")

# Generate target data (scarce, noisy - typical transfer learning scenario)
x_target, y_target = generate_data(target_function, n_target_samples, noise_std=target_noise)
dataset_target = PhysDataset(X_data=x_target, y_data=y_target)
loader_target = torch.utils.data.DataLoader(dataset_target, batch_size=n_target_samples, shuffle=False)
print(f"Target data: {n_target_samples} samples, noise={target_noise}")

# Generate clean test set for fair evaluation
x_test, y_test = generate_data(target_function, 500, noise_std=0.0)
print("Test data: 500 clean samples for evaluation")

# Create masked adaptor that freezes K parameters
def factory_stage2(_):
    adaptor = SegmentedAdaptor(model)
    # Freeze K parameters (the learned basis functions)
    masked = freeze_types(adaptor, ['K'])
    return ResidualsModule([masked], dataloader=loader_target, device=device)

# Get parameter counts
base_adaptor = SegmentedAdaptor(model)
masked_adaptor = freeze_types(base_adaptor, ['K'])
n_total = base_adaptor.num_parameters()
n_free = masked_adaptor.n_free
n_frozen = n_total - n_free
print(f"Total parameters: {n_total}")
print(f"Frozen (K):       {n_frozen} ({100*n_frozen/n_total:.1f}%)")
print(f"Free (a,b,c):     {n_free} ({100*n_free/n_total:.1f}%)")

# Create new optimizer for Stage 2
opt2 = Predictive_LM_Optimizer(model.parameters(), [factory_stage2], cfg=cfg)

# Train Stage 2
print(f"\nTraining on target function with {n_free} free parameters...")
for epoch in range(200):
    result = opt2.step()
    loss = result[0] if isinstance(result, tuple) else result
    if epoch % 50 == 0:
        print(f"  Epoch {epoch:3d}: loss = {loss:.6f}")
    if opt2.state.get('halt'):
        print(f"  Converged at epoch {epoch}")
        break

# Evaluate on clean test set (generalization performance)
with torch.no_grad():
    y_pred_transfer = model(x_test.to(device))
    mse_transfer = ((y_pred_transfer.cpu() - y_test)**2).mean().item()
print(f"Test MSE (transfer): {mse_transfer:.6f}")

# Verify K parameters didn't change
K_after_stage2 = model.base_model.K_fit.data.clone()
K_diff = (K_after_stage1 - K_after_stage2).abs().max().item()
print(f"\nK parameter max change: {K_diff:.2e}")
if K_diff < 1e-10:
    print("✓ SUCCESS: Basis functions (K) remained frozen during transfer!")
else:
    print("✗ WARNING: K parameters changed!")

# =============================================================================
# Compare with training from scratch
# =============================================================================

print("\n" + "="*70)
print("COMPARISON: Training from scratch on target function")
print("="*70)

# Create fresh model
model_scratch = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=num_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)

def factory_scratch(_):
    adaptor = SegmentedAdaptor(model_scratch)
    return ResidualsModule([adaptor], dataloader=loader_target, device=device)

opt_scratch = Predictive_LM_Optimizer(model_scratch.parameters(), [factory_scratch], cfg=cfg)

print(f"Training from scratch with {sum(p.numel() for p in model_scratch.parameters())} parameters...")
for epoch in range(200):
    result = opt_scratch.step()
    loss = result[0] if isinstance(result, tuple) else result
    if epoch % 50 == 0:
        print(f"  Epoch {epoch:3d}: loss = {loss:.6f}")
    if opt_scratch.state.get('halt'):
        print(f"  Converged at epoch {epoch}")
        break

with torch.no_grad():
    y_pred_scratch = model_scratch(x_test.to(device))
    mse_scratch = ((y_pred_scratch.cpu() - y_test)**2).mean().item()
print(f"Test MSE (scratch): {mse_scratch:.6f}")

# =============================================================================
# Summary
# =============================================================================

print("\n" + "="*70)
print("SUMMARY: Generalization on Clean Test Data")
print("="*70)
print(f"Source function training MSE:  {mse_source:.6f}")
print("")
print("Target function TEST MSE:")
print(f"  • Transfer (frozen K):       {mse_transfer:.6f}  ({n_free} free params)")
print(f"  • From scratch:              {mse_scratch:.6f}  ({n_total} free params)")
print("")
improvement = (mse_scratch - mse_transfer) / mse_scratch * 100
if improvement > 0:
    print(f"Transfer learning IMPROVED generalization by {improvement:.1f}%")
    print()
    print("Key insight: With limited noisy data, constraining the model to")
    print("use pre-learned basis functions prevents overfitting and improves")
    print("generalization to the true underlying function.")
else:
    print(f"Transfer learning HURT generalization by {-improvement:.1f}%")
    print()
    print("This can happen when source and target are too different,")
    print("or when there's enough target data to learn from scratch.")
