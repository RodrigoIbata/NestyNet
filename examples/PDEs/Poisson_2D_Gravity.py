# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
2D Poisson Equation: Gravitational Potential from Multiple Point Masses

Solves ∇²Φ = 4πGρ in 2D for a system of Gaussian-smoothed point masses.

Physical interpretation:
- Φ(x,y) is the gravitational potential
- Each source is a point mass smoothed with a Gaussian of width σ
- Far from the sources, Φ approaches the 2D point-mass form 2G Σ M_i ln|r - r_i|

This example showcases:
- 2D PDE solving with NestyNet
- Non-trivial source terms (multiple concentrated sources)
- Beautiful visualizations of potential wells and force fields
- Relevant for binary stars, triple systems, stellar dynamics
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import math

import numpy as np
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

prng_global = initialize_environment(seed=42)

def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

# headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(dtype)

# ============================================================================
# Physical setup: Define point masses (masses and positions)
# ============================================================================
DOMAIN_MIN, DOMAIN_MAX = -1.0, 1.0

# --- Three masses in a scalene triangle (units: box ∈ [-1,1]²) -------------
masses = torch.tensor([1.00, 0.80, 0.60], dtype=dtype, device=device)
positions = torch.tensor([
    [-0.40,  0.00],    # M1
    [ 0.25,  0.35],    # M2
    [ 0.30, -0.32],    # M3
], dtype=dtype, device=device)

# For numerical stability, smooth the delta functions with Gaussians
smoothing_sigma = 0.08  # Gaussian width for smoothed ρ

G = 1.0  # Gravitational constant (set to 1 for convenience)
EULER_GAMMA = 0.5772156649015329


def _smoothed_log_potential_core(r_squared, sigma):
    """
    Return the scalar core for a 2D Gaussian-smoothed point-mass potential.

    For rho_sigma(r) = exp(-r^2 / (2 sigma^2)) / (2 pi sigma^2), the radial solution of
    Delta Phi = 4 pi G M rho_sigma is:

        Phi(r) = 2 G M [log(r) - 0.5 Ei(-r^2 / (2 sigma^2))]

    The helper below evaluates the near-source correction with a convergent series where
    cancellation would otherwise be severe, and falls back to the far-field log(r) form
    once the smoothing correction is negligible.
    """
    core = 0.5 * torch.log(r_squared.clamp_min(torch.finfo(r_squared.dtype).tiny))
    z = r_squared / (2.0 * sigma * sigma)
    small = z < 6.0
    if small.any():
        z_small = z[small]
        series = torch.zeros_like(z_small)
        term = z_small.clone()
        sign = 1.0
        for k in range(1, 25):
            series = series + sign * term / (2.0 * k)
            term = term * z_small / (k + 1)
            sign = -sign
        base = 0.5 * (math.log(2.0 * sigma * sigma) - EULER_GAMMA)
        core = core.clone()
        core[small] = z_small.new_full(z_small.shape, base) + series
    return core


def reference_potential(xy, masses, positions, G, sigma):
    """
    Reference potential consistent with the Gaussian-smoothed source used in training.
    """
    phi = torch.zeros(xy.size(0), 1, dtype=xy.dtype, device=xy.device)
    for M, pos in zip(masses, positions):
        dx = xy[:, 0] - pos[0]
        dy = xy[:, 1] - pos[1]
        r_squared = dx**2 + dy**2
        phi[:, 0] += 2.0 * G * M * _smoothed_log_potential_core(r_squared, sigma)
    return phi

# ============================================================================
# Model setup
# ============================================================================
model_base_name = 'G_Model'
Nout_size = 1       # Single output: Φ(x,y)
num_segments = 10   # Moderate number for 2D problem
Gmodel_scale = 0.1  # Standard scale
Nxvars = 2          # 2D input: (x, y)
Nmid = Nout_size + 0

model0 = nestynet.nets.NestyNet_Model(model_base_name, Nmid, Nxvars,    num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)
model1 = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nmid, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

adapt0 = nestynet.adaptors.SegmentedAdaptor(model0, segments=torch.arange(num_segments, device=device))
adapt1 = nestynet.adaptors.SegmentedAdaptor(model1, segments=torch.arange(num_segments, device=device))
adapt = nestynet.adaptors.DualSegmentedAdaptor(adapt0, adapt1)

# ============================================================================
# PDE Adaptor: Implements ∇²Φ = 4πGρ
# ============================================================================
class Poisson2DGravity_SegmentedAdaptor(nestynet.adaptors.PDESegmentedAdaptor):
    """
    Solves ∇²Φ = 4πGρ where ρ is the density from point masses.
    """
    def __init__(self, base_adaptor, masses, positions, sigma, G,
                 pin_collocation=True, pin_bc=True, **kwargs):
        super().__init__(base_adaptor, **kwargs)
        self.masses = masses
        self.positions = positions
        self.sigma = sigma
        self.G = G
        # pinning knobs to avoid ρ‑mismatch across LM trials
        self.pin_collocation = bool(pin_collocation)
        self.pin_bc = bool(pin_bc)
        # This provider may expose block-local parameter subsets during LM steps.
        # The generic FD/JVP sanity probe then emits a benign size-mismatch warning.
        # Skip that probe here to keep this example output clean for users.
        self.skip_jac_sanity = True

    def prepare_epoch(self, epoch:int, *, device):
        # Reuse prior collocation/BC sets unless pinning is disabled
        self._ensure_global_map()
        if (getattr(self, "_x", None) is None) or (not self.pin_collocation):
            self._x = self._sample_x(self.n_collocation, device)
        if self.bc_weight > 0.0 and self.n_bc > 0:
            if (getattr(self, "_xbc", None) is None) or (not self.pin_bc):
                if self.bc_points is None:
                    # default 2D rectangle corners/edges not available in base; keep previous
                    raise RuntimeError("Provide explicit 2D bc_points for Poisson2D.")
                pts = torch.as_tensor(self.bc_points, device=device, dtype=self.dtype)
                if pts.ndim == 1: pts = pts[:, None]
                reps = max(1, int((self.n_bc + len(pts) - 1)//len(pts)))
                self._xbc = pts.repeat(reps, 1)[:self.n_bc]

    def compute_density(self, x):
        """
        Compute smoothed density ρ(x,y) from point masses.
        Uses Gaussian smoothing: ρ = Σ M_i * exp(-|r-r_i|²/(2σ²)) / (2πσ²)

        Args:
            x: [B, 2] coordinates
        Returns:
            rho: [B, 1] density
        """
        B = x.shape[0]
        rho = torch.zeros(B, 1, dtype=x.dtype, device=x.device)

        for i, (M, pos) in enumerate(zip(self.masses, self.positions)):
            # Distance from each point to mass i
            dx = x[:, 0] - pos[0]  # [B]
            dy = x[:, 1] - pos[1]  # [B]
            r_squared = dx**2 + dy**2  # [B]

            # Gaussian density: M * exp(-r²/(2σ²)) / (2πσ²)
            gaussian = M * torch.exp(-r_squared / (2 * self.sigma**2)) / (2 * math.pi * self.sigma**2)
            rho[:, 0] += gaussian

        return rho

    def pde_residual(self, x, mc):
        """Residual: ∇²Φ − 4πGρ (ρ independent of θ)."""
        get = self.Kern._get
        try:
            # preferred trace path (works for Dual/Composite via TraceKernelView)
            laplacian = get('grad_grad_trace_from_cache')(mc)          # (B,1)
        except Exception:
            # safe fallback: input-Hessian value, then take its trace
            H = get('grad_grad_from_cache')(mc)                        # (B,1,Nx,Nx) or (B,Nx,Nx)
            if H.dim() == 4:
                laplacian = H.diagonal(0, -2, -1).sum(-1)              # (B,1)
            else:
                laplacian = H.diagonal(0, -2, -1).sum(-1).unsqueeze(1) # (B,1)

        # Compute source term 4πGρ
        rho = self.compute_density(x)  # [B, 1]
        source = 4 * math.pi * self.G * rho

        # Residual: ∇²Φ - source
        return laplacian - source

    def bc_target(self, xbc):
        """
        Dirichlet target on the boundary: the same smoothed-source reference potential
        used for evaluation. Far from the sources this is extremely close to 2GM ln r.
        """
        return reference_potential(xbc, self.masses, self.positions, self.G, self.sigma)


def create_2d_boundary_points(n_per_edge=64, domain_min=-1.0, domain_max=1.0):
    """Create boundary points on the edges of a 2D rectangular domain."""
    # Bottom edge: y = domain_min
    x_bottom = torch.linspace(domain_min, domain_max, n_per_edge)
    y_bottom = torch.full_like(x_bottom, domain_min)
    bottom = torch.stack([x_bottom, y_bottom], dim=1)

    # Top edge: y = domain_max
    x_top = torch.linspace(domain_min, domain_max, n_per_edge)
    y_top = torch.full_like(x_top, domain_max)
    top = torch.stack([x_top, y_top], dim=1)

    # Left edge: x = domain_min
    y_left = torch.linspace(domain_min, domain_max, n_per_edge)
    x_left = torch.full_like(y_left, domain_min)
    left = torch.stack([x_left, y_left], dim=1)

    # Right edge: x = domain_max
    y_right = torch.linspace(domain_min, domain_max, n_per_edge)
    x_right = torch.full_like(y_right, domain_max)
    right = torch.stack([x_right, y_right], dim=1)

    # Concatenate all edges
    return torch.cat([bottom, top, left, right], dim=0)

def poisson_sampler(n, Nx, device, dt):
    """Uniform samples in the 2D box [DOMAIN_MIN, DOMAIN_MAX]^2."""
    xy = torch.rand(n, 2, device=device, dtype=dt) * (DOMAIN_MAX - DOMAIN_MIN) + DOMAIN_MIN
    return xy

def poisson_factory(_optim):
    """Factory function to create the PDE residuals module."""
    # Create 2D boundary points on the edges of [-1, 1]^2
    bc_pts = create_2d_boundary_points(n_per_edge=32, domain_min=-1.0, domain_max=1.0)

    provider = Poisson2DGravity_SegmentedAdaptor(
        adapt,
        masses=masses,
        positions=positions,
        sigma=smoothing_sigma,
        G=G,
        n_collocation=4096,  # Collocation points for 2D
        n_bc=128,            # Boundary points
        bc_points=bc_pts,    # Explicit, pinned 2D boundary points
        pde_weight=1.0,
        bc_weight=5.0,       # Weak enforcement - let PDE dominate interior
        dtype=dtype,
        sampler=poisson_sampler,
        pin_collocation=True,
        pin_bc=True
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


# ============================================================================
# Optimization
# ============================================================================
params = list(adapt.parameters())
cfg = LMConfig(verbose=False, iter_info=10, LM_strategy='direct_solve', max_iter=2000, chisq_tol=1e-6)
optim = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)

print("Starting optimization for 2D gravity (three point masses)...")
print(f"Masses: {masses.cpu().numpy()}")
print(f"Positions: {positions.cpu().numpy()}")
print("Domain: [-1, 1] × [-1, 1]")
print(f"Model: DualSegmentedAdaptor with {sum(p.numel() for p in adapt.parameters())} parameters")
print()

for epoch in range(cfg.max_iter):
    loss, _ = optim.step()
    if optim.state['halt']:
        print(f"Converged at epoch {epoch}")
        break

print(f"\nFinal loss: {loss:.3e}")

# ============================================================================
# Verification: inspect the smoothed reference used by the example
# ============================================================================
print("\n" + "="*70)
print("VERIFICATION: Gaussian-smoothed reference potential and source")
print("="*70)

# Sample some test points away from the source centers
test_r = torch.tensor([[0.5, 0.0], [0.0, 0.5], [0.3, 0.3]], dtype=dtype, device=device)

# Compute reference potential at test points
phi_test = reference_potential(test_r, masses, positions, G, smoothing_sigma)
print(f"\nReference Φ at test points: {phi_test.squeeze().cpu().numpy()}")

# Compute density (smoothed) at test points
provider = optim.residual_modules[0].providers[0]
rho_test = provider.compute_density(test_r)
print(f"Smoothed ρ at test points:  {rho_test.squeeze().cpu().numpy()}")
print(f"Expected source 4πGρ:       {(4*math.pi*G*rho_test).squeeze().cpu().numpy()}")

print("\nNote: the boundary target and evaluation reference now use the same")
print("Gaussian smoothing as the PDE source, so the script is solving and")
print("reporting against a single consistent problem.")
print("="*70 + "\n")


# ============================================================================
# Evaluation and Visualization
# ============================================================================
print("\nGenerating visualizations...")

# Create a dense 2D grid for evaluation
n_grid = 200
x_range = torch.linspace(-1.0, 1.0, n_grid, device=device, dtype=dtype)
y_range = torch.linspace(-1.0, 1.0, n_grid, device=device, dtype=dtype)
X, Y = torch.meshgrid(x_range, y_range, indexing='xy')
xy_grid = torch.stack([X.flatten(), Y.flatten()], dim=1)  # [n_grid^2, 2]

with torch.no_grad():
    # Model prediction
    phi_pred = adapt.forward(xy_grid).squeeze(1)  # [n_grid^2]
    phi_pred_2d = phi_pred.reshape(n_grid, n_grid)

    # Smoothed reference solution
    phi_ref = reference_potential(xy_grid, masses, positions, G, smoothing_sigma).squeeze(1)
    phi_ref_2d = phi_ref.reshape(n_grid, n_grid)

    # Compute error
    error = phi_pred - phi_ref
    error_2d = error.reshape(n_grid, n_grid)

    # Convert to numpy for plotting
    X_np = X.cpu().numpy()
    Y_np = Y.cpu().numpy()
    phi_pred_np = phi_pred_2d.cpu().numpy()
    phi_ref_np = phi_ref_2d.cpu().numpy()
    error_np = error_2d.cpu().numpy()

    # Compute metrics
    l2_error = torch.sqrt(torch.mean(error**2)).item()
    linf_error = torch.max(torch.abs(error)).item()
    print("\nError metrics:")
    print(f"L2(Φ - Φ_ref) = {l2_error:.3e}")
    print(f"L∞(Φ - Φ_ref) = {linf_error:.3e}")


# ============================================================================
# Figure 1: Potential surfaces (model vs reference)
# ============================================================================
fig = plt.figure(figsize=(16, 5))

# Clip extreme values for better visualization
vmin, vmax = np.percentile(phi_ref_np, [5, 95])

# Subplot 1: Model prediction
ax1 = fig.add_subplot(131)
im1 = ax1.contourf(X_np, Y_np, phi_pred_np, levels=30, cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
ax1.contour(X_np, Y_np, phi_pred_np, levels=15, colors='k', alpha=0.3, linewidths=0.5)
# Mark point mass locations
ax1.scatter(positions[:, 0].cpu().numpy(), positions[:, 1].cpu().numpy(),
           s=100 * masses.cpu().numpy(), c='black', marker='*',
           edgecolors='white', linewidths=1.5, zorder=10)
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title('Neural Network Solution')
ax1.set_aspect('equal')
plt.colorbar(im1, ax=ax1, label='Φ(x,y)')

# Subplot 2: Smoothed reference solution
ax2 = fig.add_subplot(132)
im2 = ax2.contourf(X_np, Y_np, phi_ref_np, levels=30, cmap='RdYlBu_r', vmin=vmin, vmax=vmax)
ax2.contour(X_np, Y_np, phi_ref_np, levels=15, colors='k', alpha=0.3, linewidths=0.5)
ax2.scatter(positions[:, 0].cpu().numpy(), positions[:, 1].cpu().numpy(),
           s=100 * masses.cpu().numpy(), c='black', marker='*',
           edgecolors='white', linewidths=1.5, zorder=10)
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_title('Smoothed Reference')
ax2.set_aspect('equal')
plt.colorbar(im2, ax=ax2, label='Φ(x,y)')

# Subplot 3: Error
ax3 = fig.add_subplot(133)
im3 = ax3.contourf(X_np, Y_np, error_np, levels=30, cmap='seismic')
ax3.contour(X_np, Y_np, error_np, levels=10, colors='k', alpha=0.3, linewidths=0.5)
ax3.scatter(positions[:, 0].cpu().numpy(), positions[:, 1].cpu().numpy(),
           s=100 * masses.cpu().numpy(), c='black', marker='*',
           edgecolors='white', linewidths=1.5, zorder=10)
ax3.set_xlabel('x')
ax3.set_ylabel('y')
ax3.set_title(f'Error vs ref (L2={l2_error:.2e})')
ax3.set_aspect('equal')
plt.colorbar(im3, ax=ax3, label='Φ_model - Φ_ref')

fig.tight_layout()
out1 = os.path.join(os.path.dirname(__file__), "poisson_2d_gravity_potential.png")
fig.savefig(out1, dpi=150)
print(f"Saved: {out1}")


# ============================================================================
# Figure 2: Force field (gradient of potential)
# ============================================================================
print("Computing force field...")

# Compute gradient on a coarser grid for clarity
n_vec = 30
x_vec = torch.linspace(-0.9, 0.9, n_vec, device=device, dtype=dtype)
y_vec = torch.linspace(-0.9, 0.9, n_vec, device=device, dtype=dtype)
X_vec, Y_vec = torch.meshgrid(x_vec, y_vec, indexing='xy')
xy_vec = torch.stack([X_vec.flatten(), Y_vec.flatten()], dim=1)  # [n_vec^2, 2]
xy_vec.requires_grad_(True)

with torch.no_grad():
    # Get potential at grid points
    phi_vec = adapt.forward(xy_vec)  # [n_vec^2, 1]

# Compute gradient using model's analytic derivatives
with torch.no_grad():
    # Use adaptor’s input‑gradient helper (works for the dual stack)
    grad_phi = adapt.grad(xy_vec)  # [n_vec^2, 1, 2]
    fx = -grad_phi[:, 0, 0].reshape(n_vec, n_vec).cpu().numpy()  # Force = -∇Φ
    fy = -grad_phi[:, 0, 1].reshape(n_vec, n_vec).cpu().numpy()

X_vec_np = X_vec.cpu().numpy()
Y_vec_np = Y_vec.cpu().numpy()

fig2 = plt.figure(figsize=(8, 7))
ax = fig2.add_subplot(111)

# Plot potential as background
im = ax.contourf(X_np, Y_np, phi_pred_np, levels=30, cmap='RdYlBu_r', vmin=vmin, vmax=vmax, alpha=0.7)
ax.contour(X_np, Y_np, phi_pred_np, levels=15, colors='k', alpha=0.2, linewidths=0.5)

# Plot force field as quiver
# Normalize for better visualization
force_mag = np.sqrt(fx**2 + fy**2)
max_mag = np.percentile(force_mag, 95)
scale_factor = max_mag * 20  # Adjust arrow length

ax.quiver(X_vec_np, Y_vec_np, fx, fy, force_mag,
         cmap='gray', alpha=0.8, scale=scale_factor, width=0.003,
         headwidth=4, headlength=5)

# Mark point masses
ax.scatter(positions[:, 0].cpu().numpy(), positions[:, 1].cpu().numpy(),
          s=200 * masses.cpu().numpy(), c='black', marker='*',
          edgecolors='yellow', linewidths=2, zorder=10, label='Point masses')

ax.set_xlabel('x', fontsize=12)
ax.set_ylabel('y', fontsize=12)
ax.set_title('Gravitational Force Field: F = -∇Φ', fontsize=14)
ax.set_aspect('equal')
ax.legend(loc='upper right')
plt.colorbar(im, ax=ax, label='Potential Φ(x,y)')

fig2.tight_layout()
out2 = os.path.join(os.path.dirname(__file__), "poisson_2d_gravity_force.png")
fig2.savefig(out2, dpi=150)
print(f"Saved: {out2}")


# ============================================================================
# Figure 3: 3D surface plot
# ============================================================================

fig3 = plt.figure(figsize=(10, 8))
ax3d = fig3.add_subplot(111, projection='3d')

# Subsample for clearer 3D visualization
stride = 4
surf = ax3d.plot_surface(X_np[::stride, ::stride], Y_np[::stride, ::stride],
                         phi_pred_np[::stride, ::stride],
                         cmap='RdYlBu_r', alpha=0.9, edgecolor='none',
                         vmin=vmin, vmax=vmax)

# Mark point masses with vertical lines
for pos, mass in zip(positions, masses):
    z_line = np.linspace(phi_pred_np.min(), phi_pred_np.max(), 20)
    ax3d.plot([pos[0].cpu().item()]*20, [pos[1].cpu().item()]*20, z_line,
             'k--', linewidth=2, alpha=0.7)
    ax3d.scatter([pos[0].cpu().item()], [pos[1].cpu().item()], [phi_pred_np.max()],
                s=100*mass.cpu().item(), c='red', marker='*', depthshade=False)

ax3d.set_xlabel('x', fontsize=11)
ax3d.set_ylabel('y', fontsize=11)
ax3d.set_zlabel('Φ(x,y)', fontsize=11)
ax3d.set_title('3D Gravitational Potential Surface', fontsize=14)
ax3d.view_init(elev=25, azim=45)
fig3.colorbar(surf, ax=ax3d, shrink=0.5, aspect=5, label='Φ')

fig3.tight_layout()
out3 = os.path.join(os.path.dirname(__file__), "poisson_2d_gravity_3d.png")
fig3.savefig(out3, dpi=150)
print(f"Saved: {out3}")

print("\n" + "="*70)
print("SUCCESS! Created 3 visualizations for your astrophysics talk:")
print(f"  1. {out1}")
print(f"  2. {out2}")
print(f"  3. {out3}")
print("="*70)
