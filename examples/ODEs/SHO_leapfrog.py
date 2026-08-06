# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Simple Harmonic Oscillator example using DynamicsSequentialAdaptor.

This demonstrates the dynamics adaptor that follows the SequentialAdaptor pattern:
- Uses _Composite pattern for base_model (no self-managed parameters)
- Delegates parameter ownership to the underlying SegmentedAdaptor
- blocks() yields LOCAL maps (optimizer lifts them to global)
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.adaptors import DynamicsSequentialAdaptor, LeapfrogStepAdaptor, SegmentedAdaptor
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Using device: {device}")
print("-" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 0. Problem setup
# ══════════════════════════════════════════════════════════════════════════════
k_true = float(os.environ.get("SHO_LEAP_K", "4.0"))        # true spring constant (V = 0.5 * k * x^2)
dt = float(os.environ.get("SHO_LEAP_DT", "1e-2"))          # time step
N_steps = int(os.environ.get("SHO_LEAP_STEPS", "1"))       # number of leapfrog steps in the chain
num_segments = int(os.environ.get("SHO_LEAP_NUM_SEGMENTS", "32"))
model_scale = float(os.environ.get("SHO_LEAP_MODEL_SCALE", "0.1"))
max_iter = int(os.environ.get("SHO_LEAP_MAX_ITER", "500"))
N_samples = int(os.environ.get("SHO_LEAP_NSAMPLES", "512"))
init_sigma = float(os.environ.get("SHO_LEAP_INIT_SIGMA", "1.0"))
use_zero_anchor_model = os.environ.get("SHO_LEAP_USE_G_ZERO_ANCHOR", "1") == "1"
g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor_model else "G_Model"
max_lam_cap_rejects = int(os.environ.get("SHO_LEAP_MAX_LAM_CAP_REJECTS", "50"))

print(f"True spring constant k = {k_true}")
print(f"True potential: V(x) = 0.5 * {k_true} * x^2 = {0.5*k_true} * x^2")
print(f"Time step dt = {dt}")
print(f"Number of leapfrog steps = {N_steps}")
print(f"Number of segments = {num_segments}")
print(f"Model base = {g_model_name}")
print(f"Model scale = {model_scale}")
print(f"Training samples = {N_samples}")
print(f"Initial-condition sigma = {init_sigma}")
print(f"Max LM iterations = {max_iter}")
print("-" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Build the segmented potential network
# ══════════════════════════════════════════════════════════════════════════════
torch.manual_seed(2)  # stable initializer for this example
net = nestynet.nets.NestyNet_Model(
    g_model_name,
    Nout_size    = 1,
    Nx_size      = 1,
    num_segments = num_segments,
    model_scale  = model_scale,
    dtype        = torch.float64,
    device       = device
).to(device)

pot = SegmentedAdaptor(net, segments=torch.arange(num_segments, device=device))

print(f"Potential network parameters: {pot.num_parameters()}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Build the dynamics conveyor using DynamicsSequentialAdaptor
# ══════════════════════════════════════════════════════════════════════════════
# Stage 0: trainable=True (carries all parameters)
# Stages 1+: trainable=False (frozen, share the same potential)
steps = []
for i in range(N_steps):
    steps.append(LeapfrogStepAdaptor(pot, dt, trainable=(i == 0)))

model = DynamicsSequentialAdaptor(*steps)

print(f"Total trainable parameters = {model.num_parameters()}")
print(f"Model structure: {model}")
print("-" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 3. Generate synthetic data (true leapfrog evolution)
# ══════════════════════════════════════════════════════════════════════════════
def true_multi_step(z, n_steps):
    """Apply n_steps of leapfrog with the true potential."""
    for _ in range(n_steps):
        x, v = z[..., 0:1], z[..., 1:2]
        a = -k_true * x
        v_h = v + 0.5 * dt * a
        x_n = x + dt * v_h
        a_n = -k_true * x_n
        v_n = v_h + 0.5 * dt * a_n
        z = torch.cat((x_n, v_n), -1)
    return z

torch.manual_seed(42)
z0 = init_sigma * torch.randn(N_samples, 2, dtype=torch.float64, device=device)
zT = true_multi_step(z0, N_steps)

loader = DataLoader(TensorDataset(z0, zT), batch_size=N_samples, shuffle=False)

print(f"Training samples: {N_samples}")
print(f"Initial state z0 shape: {z0.shape}")
print(f"Target state zT shape: {zT.shape}")
print("-" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 4. Set up the optimizer
# ══════════════════════════════════════════════════════════════════════════════
resmods_factory = lambda _: ResidualsModule([model], loader, device)
cfg = LMConfig(
    verbose=True,
    iter_info=10,
    LM_strategy='direct_solve',
    max_iter=max_iter,
    chisq_tol=1e-20,
    max_lam_at_cap_rejects=max_lam_cap_rejects,
)
opt = Predictive_LM_Optimizer(
    model.parameters(),
    [resmods_factory],
    cfg=cfg
)

print("Starting optimization...")
print("=" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# 5. Training loop
# ══════════════════════════════════════════════════════════════════════════════
for epoch in range(max_iter):
    loss_train, _ = opt.step()

    if opt.state.get('halt', False):
        print(f"\nOptimization halted at epoch {epoch}")
        break

print("=" * 60)
print("Optimization complete!")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Evaluate final model
# ══════════════════════════════════════════════════════════════════════════════
with torch.no_grad():
    z_pred = model(z0)
    mse = ((z_pred - zT) ** 2).mean().item()
    print(f"\nFinal MSE: {mse:.2e}")

    # Compare a few samples
    print("\nSample predictions vs targets:")
    for i in range(min(3, N_samples)):
        print(f"  z0[{i}] = {z0[i].tolist()}")
        print(f"  pred  = {z_pred[i].tolist()}")
        print(f"  true  = {zT[i].tolist()}")
        print()
