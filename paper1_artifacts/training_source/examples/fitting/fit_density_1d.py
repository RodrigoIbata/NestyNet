# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet: Simple 1D Distribution Fit using P_Model
# ==================================================
# This example demonstrates how to fit a 1D probability density function (PDF)
# to a synthetic dataset drawn from a Mixture of Gaussians.

# region Imports
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

# Add NestyNet root to path (assuming this script is in examples/fitting/)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import nestynet
from nestynet.default_setup import dtype, initialize_environment

# Initialize environment for reproducibility
prng_global = initialize_environment(seed=42)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# endregion

# region Configuration
# -----------------------------------------------------------------------------
# Data Generation
num_samples = 2000
true_means  = [-3.0, 0.0, 3.0]
true_stds   = [0.5,  0.8, 0.5]
true_weights= [0.3,  0.4, 0.3]

# Model Configuration
model_base_name = 'P_Model' # Gaussian Mixture Model
num_segments    = 5         # Number of Gaussian components to use for fitting
model_scale     = 1.0       # Scale of initial random weights

# Optimization
epochs_lm = 20
# endregion

# region 1. Generate Synthetic Data
# -----------------------------------------------------------------------------
print("Generating synthetic 1D data...")
data_list = []
for m, s, w in zip(true_means, true_stds, true_weights):
    n = int(num_samples * w)
    # Generate Gaussian data
    samples = torch.randn(n, dtype=dtype, device=device) * s + m
    data_list.append(samples)

# Concatenate and shuffle
x_data = torch.cat(data_list)
perm = torch.randperm(len(x_data))
x_data = x_data[perm]

# P_Model expects input shape [B, Nx]
x_data = x_data.unsqueeze(1) # [B, 1]

print(f"Data shape: {x_data.shape}")
# endregion

# region 2. Define Model
# -----------------------------------------------------------------------------
print("Setting up P_Model...")

# P_Model parameters:
# Nout_size=1 (PDF value), Nx_size=1 (1D input)
Nout_size = 1
Nx_size   = 1

model = nestynet.nets.NestyNet_Model(
    model_base_name,
    Nout_size,
    Nx_size,
    num_segments,
    model_scale,
    dtype,
    device
).to(device).to(dtype)

# Better Initialization: Spread means (b) across the data range
# By default, P_Model initializes means ~ N(0,1), which might miss peaks at +/- 3.
with torch.no_grad():
    # Access fixed parameter lists (before setup_parameter_blocks converts them)
    b_list = model.base_model.b_pieces_fixed
    # Spread means linearly from -3 to 3
    init_means = torch.linspace(min(true_means), max(true_means), num_segments, dtype=dtype, device=device)
    for i, b_tensor in enumerate(b_list):
        # b_tensor shape is [Nout*Nx] = [1]
        b_tensor.fill_(init_means[i])
    print(f"Initialized Means to: {init_means.cpu().numpy()}")

# Set up parameter blocks for optimizer interactions.
model.setup_parameter_blocks()

# endregion

# region 3. Define Metric Adaptor and Histogram Data
# -----------------------------------------------------------------------------
# We use SegmentedAdaptor which connects the model to the optimizer.
seg_adapt = nestynet.adaptors.SegmentedAdaptor(model)

def residuals_factory(loader):
    def factory(optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=loader,
            device=device
        )
    return factory

# Bin the data to create a histogram fit (Regression)
# This is robust and works well with Levenberg-Marquardt (Least Squares)
hist_y, bin_edges = np.histogram(x_data.cpu().numpy(), bins=50, density=True)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
x_hist = torch.tensor(bin_centers, dtype=dtype, device=device).unsqueeze(1) # [Bins, 1]
y_hist = torch.tensor(hist_y, dtype=dtype, device=device).unsqueeze(1)      # [Bins, 1]

# Create dataset/loader for histogram data
dataset_hist = torch.utils.data.TensorDataset(x_hist, y_hist)
dataloader_hist = torch.utils.data.DataLoader(dataset_hist, batch_size=len(dataset_hist), shuffle=False)
factories_hist = [residuals_factory(dataloader_hist)]
# endregion

# region 4. Optimization Loop
# -----------------------------------------------------------------------------
# We use the Levenberg-Marquardt optimizer
params = list(model.parameters())
cfg = nestynet.optimizer.LMConfig(verbose=True, LM_strategy='direct_solve')
# Initialize optimizer with histogram data
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, factories_hist, cfg=cfg)

print("Starting histogram fit (Levenberg-Marquardt)...")
losses = []

for epoch in range(1, epochs_lm + 1):
    loss, val_loss = lm_optimizer.step()
    losses.append(loss)
    if epoch % 5 == 0:
        print(f"Epoch {epoch}/{epochs_lm}, Loss (ChiSq): {loss:.6e}")

    if lm_optimizer.state['halt']:
        print("Optimizer halted early.")
        break
# endregion

# region 5. Visualization
# -----------------------------------------------------------------------------
print("Plotting results...")
# Evaluate model on a dense grid for smooth plotting
x_plot = torch.linspace(min(true_means)-2, max(true_means)+2, 200, dtype=dtype, device=device).unsqueeze(1)
with torch.no_grad():
    # Model forward returns PDF values
    y_pred = model(x_plot)

x_plot_np = x_plot.cpu().numpy()
y_pred_np = y_pred.cpu().numpy()

plt.figure(figsize=(10, 6))
# Plot data histogram
plt.hist(x_data.cpu().numpy(), bins=50, density=True, alpha=0.5, color='gray', label='Data Histogram')
# Plot Model PDF
plt.plot(x_plot_np, y_pred_np, color='red', linewidth=2, label='P_Model Fit')
# Plot True Generating PDF (for reference)
y_true = np.zeros_like(x_plot_np)
for m, s, w in zip(true_means, true_stds, true_weights):
    y_true += w * (1/(s * np.sqrt(2*np.pi))) * np.exp(-0.5 * ((x_plot_np - m)/s)**2)
plt.plot(x_plot_np, y_true, 'k--', alpha=0.6, label='True Distribution')

plt.title(f'1D P_Model Fit (N={num_samples}, Segments={num_segments})')
plt.xlabel('x')
plt.ylabel('Density Probability')
plt.legend()
plt.grid(True, alpha=0.3)

# Save plot
plot_path = '1d_p_model_fit.png'
plt.savefig(plot_path)
print(f"Plot saved to {plot_path}")

# region 6. Numerical Verification
# -----------------------------------------------------------------------------
print("\n--- Parameter Verification ---")
print(f"True Means:   {true_means}")
print(f"True Stds:    {true_stds}")
print(f"True Weights: {true_weights}")

# Extract parameters from P_Model
p_net = model.base_model
with torch.no_grad():
    a_list, b_list, _, K_list = p_net.get_parameters()

    # Weights (alpha)
    a_logits = torch.stack([ap.view(-1) for ap in a_list], dim=-1)
    alpha = torch.softmax(a_logits, dim=-1).squeeze().cpu().numpy()

    # Means (b)
    b_all = torch.stack([bp.view(-1) for bp in b_list], dim=0)
    means = b_all.squeeze().cpu().numpy()

    # Stds (1/|K|)
    K_all = torch.stack([kp.view(-1) for kp in K_list], dim=0)
    stds = (1.0 / (K_all.abs() + 1e-9)).squeeze().cpu().numpy()

    # Sort learned parameters by mean to align with ground truth for comparison
    sort_idx = np.argsort(means)
    sorted_means = means[sort_idx]
    sorted_stds  = stds[sort_idx]
    sorted_alpha = alpha[sort_idx]

    # Filter for significant weights (> 0.05) to show dominant modes
    mask = sorted_alpha > 0.05

    print("\nLearned Dominant Modes (>5% weight):")
    print(f"Means:   {np.round(sorted_means[mask], 3)}")
    print(f"Stds:    {np.round(sorted_stds[mask], 3)}")
    print(f"Weights: {np.round(sorted_alpha[mask], 3)}")

    # Check predictions at the true component centers
    test_points = torch.tensor(true_means, dtype=dtype, device=device).unsqueeze(1)
    y_test = model(test_points)
    print(f"\nModel Density at True Centers {true_means}: {np.round(y_test.flatten().cpu().numpy(), 4)}")

# endregion
