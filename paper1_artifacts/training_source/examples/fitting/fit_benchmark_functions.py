# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet Benchmark: Standard Optimization Test Functions
# =========================================================
# This example validates NestyNet's optimization capabilities on standard
# test problems: Rosenbrock and Himmelblau functions.
#
# These are classic benchmarks used to validate optimization algorithms:
# - Rosenbrock: Narrow valley, tests ability to navigate ill-conditioned problems
# - Himmelblau: Four local minima, tests multi-modal optimization

# region Imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import cm

import nestynet
from nestynet.default_setup import dtype, initialize_environment

# Initialize environment for reproducibility
prng_global = initialize_environment(seed=42)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# endregion

# region Benchmark Function Definitions
# -----------------------------------------------------------------------------

def rosenbrock_function(x1, x2, a=1.0, b=100.0):
    """
    Rosenbrock function (banana function).

    f(x1, x2) = (a - x1)^2 + b*(x2 - x1^2)^2

    Global minimum: f(a, a^2) = 0
    Default: f(1, 1) = 0

    Properties:
    - Narrow curved valley makes it difficult for gradient-based methods
    - Well-conditioned far from minimum, ill-conditioned near minimum
    - Standard test for optimization algorithms

    Args:
        x1, x2: Input coordinates (can be tensors)
        a, b: Function parameters (default a=1, b=100)

    Returns:
        Function value
    """
    return (a - x1)**2 + b * (x2 - x1**2)**2


def himmelblau_function(x1, x2):
    """
    Himmelblau function.

    f(x1, x2) = (x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2

    Four global minima (all with f = 0):
    - (3.0, 2.0)
    - (-2.805118, 3.131312)
    - (-3.779310, -3.283186)
    - (3.584428, -1.848126)

    Properties:
    - Multi-modal with four equivalent global minima
    - Tests ability to find global optimum
    - Symmetric structure

    Args:
        x1, x2: Input coordinates (can be tensors)

    Returns:
        Function value
    """
    return (x1**2 + x2 - 11)**2 + (x1 + x2**2 - 7)**2


def generate_benchmark_data(func_name, num_samples=2000, noise_level=0.1,
                           x1_range=(-5, 5), x2_range=(-5, 5), stratified=True):
    """
    Generate synthetic training data for benchmark functions.

    Args:
        func_name: 'rosenbrock' or 'himmelblau'
        num_samples: Number of training samples
        noise_level: Absolute noise level (std of Gaussian noise)
        x1_range, x2_range: Input domain ranges
        stratified: If True, ensure samples near global minima (recommended)

    Returns:
        x_data: [N, 2] input tensor
        y_data: [N, 1] output tensor
        y_clean: [N, 1] clean output without noise
    """
    # Get known minima locations
    if func_name == 'rosenbrock':
        minima = [(1.0, 1.0)]
    elif func_name == 'himmelblau':
        minima = [(3.0, 2.0), (-2.805118, 3.131312),
                  (-3.779310, -3.283186), (3.584428, -1.848126)]
    else:
        raise ValueError(f"Unknown function: {func_name}")

    if stratified and len(minima) > 0:
        # Use 70% uniform sampling + 30% stratified sampling near minima
        n_uniform = int(num_samples * 0.7)
        n_stratified = num_samples - n_uniform
        n_per_minimum = n_stratified // len(minima)

        # Uniform samples across domain
        x1_uniform = torch.rand(n_uniform, dtype=dtype, device=device) * (x1_range[1] - x1_range[0]) + x1_range[0]
        x2_uniform = torch.rand(n_uniform, dtype=dtype, device=device) * (x2_range[1] - x2_range[0]) + x2_range[0]

        # Stratified samples near each minimum (Gaussian around minimum)
        x1_strat_list = []
        x2_strat_list = []
        sigma = 0.5  # Standard deviation for sampling near minima

        for min_x1, min_x2 in minima:
            x1_local = torch.randn(n_per_minimum, dtype=dtype, device=device) * sigma + min_x1
            x2_local = torch.randn(n_per_minimum, dtype=dtype, device=device) * sigma + min_x2
            # Clip to domain
            x1_local = torch.clamp(x1_local, x1_range[0], x1_range[1])
            x2_local = torch.clamp(x2_local, x2_range[0], x2_range[1])
            x1_strat_list.append(x1_local)
            x2_strat_list.append(x2_local)

        # Combine uniform and stratified samples
        x1 = torch.cat([x1_uniform] + x1_strat_list)
        x2 = torch.cat([x2_uniform] + x2_strat_list)

        # Shuffle to mix uniform and stratified
        perm = torch.randperm(len(x1))
        x1 = x1[perm]
        x2 = x2[perm]
    else:
        # Pure uniform sampling
        x1 = torch.rand(num_samples, dtype=dtype, device=device) * (x1_range[1] - x1_range[0]) + x1_range[0]
        x2 = torch.rand(num_samples, dtype=dtype, device=device) * (x2_range[1] - x2_range[0]) + x2_range[0]

    # Compute function values
    if func_name == 'rosenbrock':
        y_clean = rosenbrock_function(x1, x2)
    elif func_name == 'himmelblau':
        y_clean = himmelblau_function(x1, x2)

    # Add absolute Gaussian noise (not relative to range)
    noise = torch.randn_like(y_clean) * noise_level
    y_noisy = y_clean + noise

    # Stack inputs
    x_data = torch.stack([x1, x2], dim=1)  # [N, 2]
    y_data = y_noisy.unsqueeze(1)          # [N, 1]
    y_clean = y_clean.unsqueeze(1)         # [N, 1]

    return x_data, y_data, y_clean

# endregion

# region Configuration
# -----------------------------------------------------------------------------
# Choose benchmark function: 'rosenbrock' or 'himmelblau'
BENCHMARK_FUNCTION = 'rosenbrock'  # Change to 'himmelblau' to test the other function

# Data Configuration
num_train_samples = 2000
num_val_samples = 500
noise_level = 0.1  # Absolute Gaussian noise std (not relative)
batch_size = 2000

# Model Configuration
model_base_name = 'G_Model'
num_segments = 64  # Increased from 32 for better accuracy
model_scale = 0.1
block_size_target = None

# Optimization Configuration
epochs_lm = 1000  # Increased for better convergence
LM_strategy = 'direct_solve'  # 'direct_solve', 'explicit', or 'matfree'
spla_enable = False

# Evaluation Grid (for visualization)
eval_grid_size = 100
# endregion

# region 1. Generate Benchmark Data
# -----------------------------------------------------------------------------
print("="*70)
print(f"NestyNet Benchmark: {BENCHMARK_FUNCTION.upper()} Function")
print("="*70)

if BENCHMARK_FUNCTION == 'rosenbrock':
    x1_range, x2_range = (-2, 2), (-1, 3)
    true_minimum = (1.0, 1.0)
    true_min_value = 0.0
    print("Function: Rosenbrock (banana function)")
    print(f"Global minimum: f{true_minimum} = {true_min_value}")
elif BENCHMARK_FUNCTION == 'himmelblau':
    x1_range, x2_range = (-5, 5), (-5, 5)
    true_minima = [(3.0, 2.0), (-2.805118, 3.131312),
                   (-3.779310, -3.283186), (3.584428, -1.848126)]
    true_min_value = 0.0
    print("Function: Himmelblau")
    print("Four global minima at:")
    for i, min_loc in enumerate(true_minima):
        print(f"  {i+1}. f{min_loc} = {true_min_value}")

print("\nGenerating training data...")
x_train, y_train, y_train_clean = generate_benchmark_data(
    BENCHMARK_FUNCTION, num_train_samples, noise_level, x1_range, x2_range
)

print("Generating validation data...")
x_val, y_val, y_val_clean = generate_benchmark_data(
    BENCHMARK_FUNCTION, num_val_samples, noise_level, x1_range, x2_range
)

print("\nData shapes:")
print(f"  Training:   x={x_train.shape}, y={y_train.shape}")
print(f"  Validation: x={x_val.shape}, y={y_val.shape}")
print(f"  Noise level: {noise_level*100:.1f}% of signal range")
# endregion

# region 2. Create Datasets and Dataloaders
# -----------------------------------------------------------------------------
dataset_train = torch.utils.data.TensorDataset(x_train, y_train)
dataset_val = torch.utils.data.TensorDataset(x_val, y_val)

dataloader_train = torch.utils.data.DataLoader(
    dataset_train, batch_size=batch_size, shuffle=False, drop_last=False
)
dataloader_val = torch.utils.data.DataLoader(
    dataset_val, batch_size=batch_size, shuffle=False, drop_last=False
)
# endregion

# region 3. Define Model
# -----------------------------------------------------------------------------
print("\nSetting up model...")
Nx_size = 2  # 2D input (x1, x2)
Nout_size = 1  # 1D output (function value)

model = nestynet.nets.NestyNet_Model(
    model_base_name,
    Nout_size,
    Nx_size,
    num_segments,
    model_scale,
    dtype,
    device
).to(device).to(dtype)

print(f"Model: {model_base_name}")
print(f"  Segments: {num_segments}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters())}")
# endregion

# region 4. Setup Optimizer
# -----------------------------------------------------------------------------
def seg_factory(dataloader):
    def factory(_optim):
        seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(num_segments),
            block_size_target=block_size_target
        )
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dataloader,
            device=device,
        )
    return factory

residual_module_factories = [seg_factory(dataloader_train)]
residual_module_factories_val = [seg_factory(dataloader_val)]

cfg = nestynet.optimizer.LMConfig(
    LM_strategy=LM_strategy,
    spla_enable=spla_enable,
    verbose=True,
    max_iter=epochs_lm,
    chisq_tol=1e-10,
)

params = list(model.parameters())
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
    params,
    residual_module_factories,
    residual_module_factories_val=residual_module_factories_val,
    cfg=cfg
)

print("\nOptimizer Configuration:")
print(f"  Strategy: {LM_strategy}")
print(f"  Max epochs: {epochs_lm}")
print(f"  SPLA enabled: {spla_enable}")
# endregion

# region 5. Training Loop
# -----------------------------------------------------------------------------
print("\nStarting optimization...")
print("-"*70)

training_losses = []
validation_losses = []

for epoch in range(epochs_lm):
    loss, loss_val = lm_optimizer.step()
    training_losses.append(loss)
    validation_losses.append(loss_val)

    if epoch % 50 == 0 or epoch < 10:
        print(f"Epoch {epoch:4d}: Train Loss={loss:.6e}, Val Loss={loss_val:.6e}")

    if lm_optimizer.state['halt']:
        print(f"\nOptimizer halted at epoch {epoch}")
        break

print("-"*70)
print(f"Final Training Loss:   {training_losses[-1]:.6e}")
print(f"Final Validation Loss: {validation_losses[-1]:.6e}")
# endregion

# region 6. Evaluation and Error Analysis
# -----------------------------------------------------------------------------
print("\n" + "="*70)
print("EVALUATION METRICS")
print("="*70)

# Evaluate on validation set
with torch.no_grad():
    y_pred_val = model(x_val)

    # Compute error metrics
    mse = torch.mean((y_pred_val - y_val)**2).item()
    rmse = np.sqrt(mse)
    mae = torch.mean(torch.abs(y_pred_val - y_val)).item()

    # Compute metrics against clean data
    mse_clean = torch.mean((y_pred_val - y_val_clean)**2).item()
    rmse_clean = np.sqrt(mse_clean)
    mae_clean = torch.mean(torch.abs(y_pred_val - y_val_clean)).item()

    # R-squared
    ss_res = torch.sum((y_val - y_pred_val)**2).item()
    ss_tot = torch.sum((y_val - y_val.mean())**2).item()
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    # Maximum error
    max_error = torch.max(torch.abs(y_pred_val - y_val)).item()
    max_error_clean = torch.max(torch.abs(y_pred_val - y_val_clean)).item()

print("\nError Metrics (vs noisy data):")
print(f"  RMSE:      {rmse:.6e}")
print(f"  MAE:       {mae:.6e}")
print(f"  Max Error: {max_error:.6e}")
print(f"  R²:        {r2:.6f}")

print("\nError Metrics (vs clean function):")
print(f"  RMSE:      {rmse_clean:.6e}")
print(f"  MAE:       {mae_clean:.6e}")
print(f"  Max Error: {max_error_clean:.6e}")

# Test at known minimum
if BENCHMARK_FUNCTION == 'rosenbrock':
    test_point = torch.tensor([[true_minimum[0], true_minimum[1]]], dtype=dtype, device=device)
    with torch.no_grad():
        pred_at_min = model(test_point).item()
        true_at_min = rosenbrock_function(
            torch.tensor(true_minimum[0]),
            torch.tensor(true_minimum[1])
        ).item()

    print(f"\nPrediction at global minimum {true_minimum}:")
    print(f"  True value:      {true_at_min:.6e}")
    print(f"  Predicted value: {pred_at_min:.6e}")
    print(f"  Error:           {abs(pred_at_min - true_at_min):.6e}")

elif BENCHMARK_FUNCTION == 'himmelblau':
    print("\nPredictions at global minima:")
    for i, min_loc in enumerate(true_minima):
        test_point = torch.tensor([[min_loc[0], min_loc[1]]], dtype=dtype, device=device)
        with torch.no_grad():
            pred_at_min = model(test_point).item()
            true_at_min = himmelblau_function(
                torch.tensor(min_loc[0]),
                torch.tensor(min_loc[1])
            ).item()

        print(f"  {i+1}. At {min_loc}:")
        print(f"     True: {true_at_min:.6e}, Pred: {pred_at_min:.6e}, Error: {abs(pred_at_min - true_at_min):.6e}")
# endregion

# region 7. Visualization
# -----------------------------------------------------------------------------
print("\nGenerating visualizations...")

# Create evaluation grid
x1_grid = np.linspace(x1_range[0], x1_range[1], eval_grid_size)
x2_grid = np.linspace(x2_range[0], x2_range[1], eval_grid_size)
X1, X2 = np.meshgrid(x1_grid, x2_grid)

# Compute true function values
if BENCHMARK_FUNCTION == 'rosenbrock':
    Z_true = rosenbrock_function(
        torch.tensor(X1, dtype=dtype),
        torch.tensor(X2, dtype=dtype)
    ).numpy()
else:  # himmelblau
    Z_true = himmelblau_function(
        torch.tensor(X1, dtype=dtype),
        torch.tensor(X2, dtype=dtype)
    ).numpy()

# Compute predicted values
x1_flat = torch.tensor(X1.flatten(), dtype=dtype, device=device)
x2_flat = torch.tensor(X2.flatten(), dtype=dtype, device=device)
x_grid = torch.stack([x1_flat, x2_flat], dim=1)

with torch.no_grad():
    y_pred_grid = model(x_grid)

Z_pred = y_pred_grid.cpu().numpy().reshape(eval_grid_size, eval_grid_size)

# Compute error
Z_error = np.abs(Z_pred - Z_true)

# Create 2x2 subplot
fig = plt.figure(figsize=(16, 12))

# Plot 1: True Function (Contour)
ax1 = fig.add_subplot(2, 2, 1)
levels = np.logspace(np.log10(np.min(Z_true)+1e-6), np.log10(np.max(Z_true)+1), 20)
cs1 = ax1.contour(X1, X2, Z_true, levels=levels, cmap='viridis')
ax1.clabel(cs1, inline=True, fontsize=8)
if BENCHMARK_FUNCTION == 'rosenbrock':
    ax1.plot(true_minimum[0], true_minimum[1], 'r*', markersize=15, label='Global Min')
else:
    for min_loc in true_minima:
        ax1.plot(min_loc[0], min_loc[1], 'r*', markersize=12)
ax1.set_xlabel('x1')
ax1.set_ylabel('x2')
ax1.set_title(f'True {BENCHMARK_FUNCTION.capitalize()} Function')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Predicted Function (Contour)
ax2 = fig.add_subplot(2, 2, 2)
cs2 = ax2.contour(X1, X2, Z_pred, levels=levels, cmap='viridis')
ax2.clabel(cs2, inline=True, fontsize=8)
if BENCHMARK_FUNCTION == 'rosenbrock':
    ax2.plot(true_minimum[0], true_minimum[1], 'r*', markersize=15, label='Global Min')
else:
    for min_loc in true_minima:
        ax2.plot(min_loc[0], min_loc[1], 'r*', markersize=12)
ax2.set_xlabel('x1')
ax2.set_ylabel('x2')
ax2.set_title(f'NestyNet Prediction ({num_segments} segments)')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Absolute Error (Contour)
ax3 = fig.add_subplot(2, 2, 3)
cs3 = ax3.contourf(X1, X2, Z_error, levels=20, cmap='Reds')
plt.colorbar(cs3, ax=ax3, label='|Error|')
ax3.set_xlabel('x1')
ax3.set_ylabel('x2')
ax3.set_title('Absolute Error |Predicted - True|')
ax3.grid(True, alpha=0.3)

# Plot 4: Training History
ax4 = fig.add_subplot(2, 2, 4)
epochs_plot = range(len(training_losses))
ax4.semilogy(epochs_plot, training_losses, 'b-', label='Training Loss', linewidth=2)
ax4.semilogy(epochs_plot, validation_losses, 'r--', label='Validation Loss', linewidth=2)
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Loss (Chi-squared)')
ax4.set_title('Optimization Convergence')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()

# Save figure
output_filename = f'benchmark_{BENCHMARK_FUNCTION}_fit.png'
plt.savefig(output_filename, dpi=150)
print(f"Visualization saved to: {output_filename}")

# Create 3D surface plot
fig2 = plt.figure(figsize=(16, 6))

# 3D plot: True function
ax5 = fig2.add_subplot(1, 2, 1, projection='3d')
surf1 = ax5.plot_surface(X1, X2, Z_true, cmap=cm.viridis, alpha=0.8,
                         linewidth=0, antialiased=True)
ax5.set_xlabel('x1')
ax5.set_ylabel('x2')
ax5.set_zlabel('f(x1, x2)')
ax5.set_title(f'True {BENCHMARK_FUNCTION.capitalize()} Function')
fig2.colorbar(surf1, ax=ax5, shrink=0.5)

# 3D plot: Predicted function
ax6 = fig2.add_subplot(1, 2, 2, projection='3d')
surf2 = ax6.plot_surface(X1, X2, Z_pred, cmap=cm.viridis, alpha=0.8,
                         linewidth=0, antialiased=True)
ax6.set_xlabel('x1')
ax6.set_ylabel('x2')
ax6.set_zlabel('f(x1, x2)')
ax6.set_title(f'NestyNet Prediction ({num_segments} segments)')
fig2.colorbar(surf2, ax=ax6, shrink=0.5)

plt.tight_layout()

output_filename_3d = f'benchmark_{BENCHMARK_FUNCTION}_fit_3d.png'
plt.savefig(output_filename_3d, dpi=150)
print(f"3D visualization saved to: {output_filename_3d}")

print("\n" + "="*70)
print("Benchmark complete!")
print("="*70)
# endregion
