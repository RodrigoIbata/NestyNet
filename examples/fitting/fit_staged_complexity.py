# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Staged Complexity Training with MaskedProviderAdaptor
=====================================================

This example demonstrates progressive training where we:

1. STAGE 1: Train a small number of segments on the data
2. STAGE 2: Freeze the initial segments and add more segments to capture finer details
3. STAGE 3: Optionally refine specific parameter types

This mimics a multi-resolution approach where:
- Early segments learn the coarse/global structure
- Later segments capture fine details and corrections
- Freezing prevents "catastrophic forgetting" of learned structure

This is particularly useful for:
- Complex functions with multi-scale features
- Limited computational budget (smaller effective models per stage)
- Interpretability (separate contributions from different segments)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np
import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor, freeze_segments, freeze_types
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

prng_global = initialize_environment(seed=42)

# =============================================================================
# Define a multi-scale target function
# =============================================================================

def target_function(x: torch.Tensor) -> torch.Tensor:
    """
    A function with both coarse and fine structure:

    f(x) = coarse(x) + fine(x)

    coarse(x) = sin(x) + 0.5*cos(2x)         # Low frequency, large amplitude
    fine(x)   = 0.1*sin(10x) + 0.05*cos(15x) # High frequency, small amplitude
    """
    coarse = torch.sin(x) + 0.5 * torch.cos(2 * x)
    fine = 0.1 * torch.sin(10 * x) + 0.05 * torch.cos(15 * x)
    return coarse + fine


def generate_data(func, n_samples, noise_std=0.0):
    """Generate samples from a function."""
    x = torch.linspace(0, 2 * np.pi, n_samples, dtype=dtype).unsqueeze(1)
    y = func(x) + noise_std * torch.randn_like(func(x))
    return x, y


# =============================================================================
# Configuration
# =============================================================================

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}, dtype: {dtype}")

total_segments = 16  # Total segments in model
stage1_segments = 4   # Segments to train in stage 1
stage2_segments = 12  # Segments to train in stage 2 (stage1 frozen)
model_scale = 0.1
n_samples = 500
noise_std = 0.02

# Generate data
x_data, y_data = generate_data(target_function, n_samples, noise_std=noise_std)
dataset = PhysDataset(X_data=x_data, y_data=y_data)
loader = torch.utils.data.DataLoader(dataset, batch_size=n_samples, shuffle=False)

# Clean test set
x_test, y_test = generate_data(target_function, 1000, noise_std=0.0)

print(f"Training with {n_samples} samples, noise={noise_std}")

# =============================================================================
# Create model
# =============================================================================

model = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=total_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)

cfg = LMConfig(LM_strategy='direct_solve', max_iter=200, verbose=False)

def train_stage(optimizer, max_epochs, stage_name):
    """Train for max_epochs and return final loss."""
    for epoch in range(max_epochs):
        result = optimizer.step()
        loss = result[0] if isinstance(result, tuple) else result
        if epoch % 25 == 0:
            print(f"  Epoch {epoch:3d}: loss = {loss:.6f}")
        if optimizer.state.get('halt'):
            print(f"  Converged at epoch {epoch}")
            return loss
    return loss


def evaluate(model, x, y, name=""):
    """Evaluate model on data."""
    with torch.no_grad():
        y_pred = model(x.to(device))
        mse = ((y_pred.cpu() - y)**2).mean().item()
    if name:
        print(f"{name} MSE: {mse:.6f}")
    return mse

# =============================================================================
# STAGE 1: Train first 8 segments (learn coarse structure)
# =============================================================================

print("\n" + "="*70)
print(f"STAGE 1: Training segments 0-{stage1_segments-1} (coarse structure)")
print("="*70)

# Activate only first segments
model.base_model.set_active_segments(torch.arange(stage1_segments))

def factory_stage1(_):
    adaptor = SegmentedAdaptor(model, segments=torch.arange(stage1_segments))
    return ResidualsModule([adaptor], dataloader=loader, device=device)

n_params_stage1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Active parameters: {n_params_stage1}")

opt1 = Predictive_LM_Optimizer(model.parameters(), [factory_stage1], cfg=cfg)
train_stage(opt1, 100, "Stage 1")

mse_stage1 = evaluate(model, x_test, y_test, "Stage 1 test")

# Store stage 1 segment values
stage1_params = {
    'a': model.base_model.a_fit[:stage1_segments].data.clone(),
    'b': model.base_model.b_fit[:stage1_segments].data.clone(),
    'K': model.base_model.K_fit[:stage1_segments].data.clone(),
}

# =============================================================================
# STAGE 2: Freeze first 8 segments, train segments 8-23 (learn fine details)
# =============================================================================

print("\n" + "="*70)
print(f"STAGE 2: Freeze segments 0-{stage1_segments-1}, train segments {stage1_segments}-{stage2_segments-1}")
print("="*70)
print("(Early segments capture coarse structure, new segments add fine details)")

# Activate more segments
model.base_model.set_active_segments(torch.arange(stage2_segments))

def factory_stage2(_):
    # Create adaptor with all active segments
    adaptor = SegmentedAdaptor(model, segments=torch.arange(stage2_segments))
    # Freeze the first stage1_segments segments
    masked = freeze_segments(adaptor, range(stage1_segments))
    return ResidualsModule([masked], dataloader=loader, device=device)

# Get parameter counts
base_adaptor = SegmentedAdaptor(model, segments=torch.arange(stage2_segments))
masked_adaptor = freeze_segments(base_adaptor, range(stage1_segments))
n_total = base_adaptor.num_parameters()
n_free = masked_adaptor.n_free
n_frozen = n_total - n_free
print(f"Total parameters: {n_total}")
print(f"Frozen (seg 0-{stage1_segments-1}): {n_frozen}")
print(f"Free (seg {stage1_segments}-{stage2_segments-1}): {n_free}")

opt2 = Predictive_LM_Optimizer(model.parameters(), [factory_stage2], cfg=cfg)
train_stage(opt2, 100, "Stage 2")

mse_stage2 = evaluate(model, x_test, y_test, "Stage 2 test")

# Verify frozen segments didn't change
frozen_unchanged = True
for name in ['a', 'b', 'K']:
    param = getattr(model.base_model, f'{name}_fit')[:stage1_segments].data
    diff = (param - stage1_params[name]).abs().max().item()
    if diff > 1e-10:
        print(f"WARNING: {name} params changed by {diff:.2e}")
        frozen_unchanged = False

if frozen_unchanged:
    print(f"✓ Segments 0-{stage1_segments-1} remained frozen!")

# =============================================================================
# STAGE 3: Activate all segments, freeze K, fine-tune a and b only
# =============================================================================

print("\n" + "="*70)
print(f"STAGE 3: Activate all {total_segments} segments, freeze K, fine-tune amplitudes")
print("="*70)
print("(Final polish: adjust amplitudes while keeping basis functions fixed)")

# Activate all segments
model.base_model.set_active_segments(torch.arange(total_segments))

def factory_stage3(_):
    adaptor = SegmentedAdaptor(model, segments=torch.arange(total_segments))
    # Freeze K parameters (basis functions)
    masked = freeze_types(adaptor, ['K'])
    return ResidualsModule([masked], dataloader=loader, device=device)

# Get parameter counts
base_adaptor = SegmentedAdaptor(model, segments=torch.arange(total_segments))
masked_adaptor = freeze_types(base_adaptor, ['K'])
n_total = base_adaptor.num_parameters()
n_free = masked_adaptor.n_free
print(f"Total parameters: {n_total}")
print(f"Frozen (K): {n_total - n_free}")
print(f"Free (a,b,c): {n_free}")

opt3 = Predictive_LM_Optimizer(model.parameters(), [factory_stage3], cfg=cfg)
train_stage(opt3, 100, "Stage 3")

mse_stage3 = evaluate(model, x_test, y_test, "Stage 3 test")

# =============================================================================
# Comparison: Train all at once
# =============================================================================

print("\n" + "="*70)
print(f"COMPARISON: Train all {total_segments} segments from scratch")
print("="*70)

model_scratch = nestynet.nets.NestyNet_Model(
    model_base_name='G_Model',
    Nout_size=1,
    Nx_size=1,
    num_segments=total_segments,
    model_scale=model_scale,
    dtype=dtype,
    device=device
)

def factory_scratch(_):
    adaptor = SegmentedAdaptor(model_scratch, segments=torch.arange(total_segments))
    return ResidualsModule([adaptor], dataloader=loader, device=device)

print(f"Training all {total_segments} segments jointly...")
opt_scratch = Predictive_LM_Optimizer(model_scratch.parameters(), [factory_scratch], cfg=cfg)
train_stage(opt_scratch, 200, "Scratch")

mse_scratch = evaluate(model_scratch, x_test, y_test, "Scratch test")

# =============================================================================
# Summary
# =============================================================================

print("\n" + "="*70)
print("SUMMARY: Test MSE at Each Stage")
print("="*70)
print(f"Stage 1 (segs 0-{stage1_segments-1} only):           {mse_stage1:.6f}")
print(f"Stage 2 (+ segs {stage1_segments}-{stage2_segments-1}, freeze 0-{stage1_segments-1}): {mse_stage2:.6f}")
print(f"Stage 3 (all segs, freeze K):        {mse_stage3:.6f}")
print("")
print(f"Train all at once:                   {mse_scratch:.6f}")
print("")

staged_better = mse_stage3 < mse_scratch
improvement = (mse_scratch - mse_stage3) / mse_scratch * 100

if staged_better:
    print(f"Staged training achieved {improvement:.1f}% better MSE!")
else:
    print(f"Training all at once was {-improvement:.1f}% better")
    print("(This is expected for simple functions)")

print()
print("Key insight: Staged training can help with:")
print("  • Complex multi-scale functions")
print("  • Limited compute (smaller problems per stage)")
print("  • Interpretability (separate coarse vs fine contributions)")
print("  • Preventing later segments from 'stealing' work from early ones")
