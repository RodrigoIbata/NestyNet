# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Conditional density forecasting with a 2D P_Time_Model + 2D Fokker-Planck constraints.

This example demonstrates that learning the **joint** density P(x, Q | t) for
two correlated Ornstein-Uhlenbeck processes allows conditioning on an observed
Q value to produce sharper forecasts of x compared to the marginal P(x | t).

What this example does:
1. Generates synthetic trajectories from a 2D correlated OU system.
2. Builds 2D histogram snapshots P(x, Q, t_k) at several training times.
3. Trains P_Time_Model (Nx=2) with:
   - data constraints at selected snapshots
   - 2D Fokker-Planck PDE / BC / optional IC constraints over space-time
4. At held-out times, derives:
   - Marginal P(x | t) by integrating the joint over Q.
   - Conditional P(x | t, Q_obs) by slicing the joint at Q_obs and normalizing.
5. Compares both against closed-form analytic OU solutions.
6. Produces three diagnostic figures.

The key result: conditioning on Q narrows the density for x, giving lower L1/L2
error versus the analytic conditional; PDE regularization improves temporal
smoothness and forecasting stability.
"""

import math
import os
import sys
from typing import Iterable, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import FokkerPlanck2D_SegmentedAdaptor, SegmentedAdaptor
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def getenv_str(name: str, default: str) -> str:
    return str(os.environ.get(name, default))


def parse_float_list(text: str) -> List[float]:
    vals = [v.strip() for v in text.split(",") if v.strip()]
    return [float(v) for v in vals]


def to_snapshot_indices(fracs: Iterable[float], n_steps: int) -> List[int]:
    out = []
    for f in fracs:
        ff = min(1.0, max(0.0, float(f)))
        out.append(int(round(ff * n_steps)))
    out = sorted(set(out))
    return out


# ---------------------------------------------------------------------------
# Synthetic data: correlated 2D Ornstein-Uhlenbeck system
# ---------------------------------------------------------------------------

def generate_ou_2d_trajectories(
    n_paths: int,
    n_steps: int,
    dt: float,
    mu_x: float,
    mu_q: float,
    sigma_x: float,
    sigma_q: float,
    rho: float,
    x0: float,
    q0: float,
    seed: int,
):
    """
    Simulate correlated 2D OU:
        dX = mu_x * X * dt + sigma_x * dW_X
        dQ = mu_q * Q * dt + sigma_q * (rho * dW_X + sqrt(1 - rho^2) * dW_Q)
    """
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, n_steps * dt, n_steps + 1)
    trj_x = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    trj_q = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    trj_x[:, 0] = x0
    trj_q[:, 0] = q0

    sqrt_dt = math.sqrt(dt)
    sqrt_1_rho2 = math.sqrt(max(1.0 - rho**2, 0.0))
    for i in range(n_steps):
        dW_X = rng.normal(0.0, 1.0, n_paths)
        dW_Q = rng.normal(0.0, 1.0, n_paths)
        trj_x[:, i + 1] = trj_x[:, i] + mu_x * trj_x[:, i] * dt + sigma_x * sqrt_dt * dW_X
        trj_q[:, i + 1] = (
            trj_q[:, i]
            + mu_q * trj_q[:, i] * dt
            + sigma_q * sqrt_dt * (rho * dW_X + sqrt_1_rho2 * dW_Q)
        )
    return times, trj_x, trj_q


# ---------------------------------------------------------------------------
# Analytic 2D OU moments and densities
# ---------------------------------------------------------------------------

def ou_2d_moments(t, mu_x, mu_q, sigma_x, sigma_q, rho, x0, q0):
    """Closed-form moments for the correlated 2D OU system (starting from deterministic IC)."""
    mean_x = x0 * np.exp(mu_x * t)
    mean_q = q0 * np.exp(mu_q * t)

    # Var[X] = sigma_x^2 / (2*mu_x) * (exp(2*mu_x*t) - 1)
    var_x = (sigma_x**2 / (2.0 * mu_x)) * (np.exp(2.0 * mu_x * t) - 1.0)
    var_x = np.maximum(var_x, 1e-14)

    # Var[Q] = sigma_q^2 / (2*mu_q) * (exp(2*mu_q*t) - 1)
    var_q = (sigma_q**2 / (2.0 * mu_q)) * (np.exp(2.0 * mu_q * t) - 1.0)
    var_q = np.maximum(var_q, 1e-14)

    # Cov[X,Q] = rho * sigma_x * sigma_q / (mu_x + mu_q) * (exp((mu_x + mu_q)*t) - 1)
    cov_xq = rho * sigma_x * sigma_q / (mu_x + mu_q) * (np.exp((mu_x + mu_q) * t) - 1.0)

    return mean_x, mean_q, var_x, var_q, cov_xq


def ou_marginal_density_x(x, t, mu_x, mu_q, sigma_x, sigma_q, rho, x0, q0):
    """P(x | t) = N(mean_x(t), var_x(t))."""
    mean_x, _, var_x, _, _ = ou_2d_moments(t, mu_x, mu_q, sigma_x, sigma_q, rho, x0, q0)
    return (1.0 / np.sqrt(2.0 * np.pi * var_x)) * np.exp(-0.5 * (x - mean_x) ** 2 / var_x)


def ou_conditional_density_x_given_q(x, t, q_obs, mu_x, mu_q, sigma_x, sigma_q, rho, x0, q0):
    """P(x | t, Q=q_obs) = N(mean_cond, var_cond) from bivariate Gaussian conditioning."""
    mean_x, mean_q, var_x, var_q, cov_xq = ou_2d_moments(
        t, mu_x, mu_q, sigma_x, sigma_q, rho, x0, q0
    )
    mean_cond = mean_x + cov_xq / var_q * (q_obs - mean_q)
    var_cond = var_x - cov_xq**2 / var_q
    var_cond = np.maximum(var_cond, 1e-14)
    return (1.0 / np.sqrt(2.0 * np.pi * var_cond)) * np.exp(
        -0.5 * (x - mean_cond) ** 2 / var_cond
    )


def ou_joint_density(x, q, t, mu_x, mu_q, sigma_x, sigma_q, rho_param, x0, q0):
    """P(x, Q | t) — bivariate Gaussian."""
    mean_x, mean_q, var_x, var_q, cov_xq = ou_2d_moments(
        t, mu_x, mu_q, sigma_x, sigma_q, rho_param, x0, q0
    )
    rho_t = cov_xq / np.sqrt(var_x * var_q)
    rho_t = np.clip(rho_t, -0.9999, 0.9999)
    det = 1.0 - rho_t**2
    zx = (x - mean_x) / np.sqrt(var_x)
    zq = (q - mean_q) / np.sqrt(var_q)
    exponent = -0.5 / det * (zx**2 - 2.0 * rho_t * zx * zq + zq**2)
    norm = 1.0 / (2.0 * np.pi * np.sqrt(var_x * var_q * det))
    return norm * np.exp(exponent)


# ---------------------------------------------------------------------------
# Dataset: 2D histogram snapshots (x, Q, t) → density
# ---------------------------------------------------------------------------

class HistogramDataset2D(Dataset):
    def __init__(
        self,
        x_centers: np.ndarray,
        q_centers: np.ndarray,
        histograms: np.ndarray,
        times: np.ndarray,
        snapshot_indices: List[int],
        dt: torch.dtype,
    ):
        """
        histograms: [n_snap, n_bins_x, n_bins_q]
        """
        self.x_centers = torch.tensor(x_centers, dtype=dt)
        self.q_centers = torch.tensor(q_centers, dtype=dt)
        self.histograms = torch.tensor(histograms, dtype=dt)
        self.times = torch.tensor([times[i] for i in snapshot_indices], dtype=dt)
        self.n_bins_x = len(x_centers)
        self.n_bins_q = len(q_centers)
        self.n_snap = len(snapshot_indices)

    def __len__(self):
        return self.n_bins_x * self.n_bins_q * self.n_snap

    def __getitem__(self, idx):
        s = idx // (self.n_bins_x * self.n_bins_q)
        rem = idx % (self.n_bins_x * self.n_bins_q)
        bx = rem // self.n_bins_q
        bq = rem % self.n_bins_q
        x_2d = torch.stack([self.x_centers[bx], self.q_centers[bq]])  # [2]
        t = self.times[s].unsqueeze(0)  # [1]
        y = self.histograms[s, bx, bq].unsqueeze(0)  # [1]
        return x_2d, t, y


def extract_histograms_2d(
    trj_x: np.ndarray,
    trj_q: np.ndarray,
    snapshot_indices: List[int],
    n_bins_x: int,
    n_bins_q: int,
    x_min: float,
    x_max: float,
    q_min: float,
    q_max: float,
):
    x_edges = np.linspace(x_min, x_max, n_bins_x + 1)
    q_edges = np.linspace(q_min, q_max, n_bins_q + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    q_centers = 0.5 * (q_edges[:-1] + q_edges[1:])
    dx = x_edges[1] - x_edges[0]
    dq = q_edges[1] - q_edges[0]
    histograms = []
    for idx in snapshot_indices:
        h, _, _ = np.histogram2d(
            trj_x[:, idx], trj_q[:, idx], bins=[x_edges, q_edges], density=False
        )
        # Normalize to density
        n_total = trj_x.shape[0]
        h = h / (n_total * dx * dq)
        histograms.append(h)
    return x_centers, q_centers, np.asarray(histograms, dtype=np.float64)


def build_fp2d_boundary_points(
    x_min: float,
    x_max: float,
    q_min: float,
    q_max: float,
    t_max: float,
    n_line: int = 8,
    n_time: int = 8,
):
    x_line = np.linspace(x_min, x_max, max(2, int(n_line)))
    q_line = np.linspace(q_min, q_max, max(2, int(n_line)))
    t_line = np.linspace(0.0, t_max, max(2, int(n_time)))
    pts = []
    for q in q_line:
        for t in t_line:
            pts.append([x_min, q, t])
            pts.append([x_max, q, t])
    for x in x_line:
        for t in t_line:
            pts.append([x, q_min, t])
            pts.append([x, q_max, t])
    return pts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    seed = getenv_int("FP2D_SEED", 42)
    initialize_environment(seed=seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(dtype)

    # Physics parameters
    MU_X = getenv_float("FP2D_MU_X", -0.5)
    MU_Q = getenv_float("FP2D_MU_Q", -0.3)
    SIGMA_X = getenv_float("FP2D_SIGMA_X", 0.45)
    SIGMA_Q = getenv_float("FP2D_SIGMA_Q", 0.40)
    RHO = getenv_float("FP2D_RHO", 0.9)
    X0 = getenv_float("FP2D_X0", 1.0)
    Q0 = getenv_float("FP2D_Q0", 0.5)

    # Domain
    X_MIN = getenv_float("FP2D_X_MIN", -2.5)
    X_MAX = getenv_float("FP2D_X_MAX", 2.5)
    Q_MIN = getenv_float("FP2D_Q_MIN", -2.0)
    Q_MAX = getenv_float("FP2D_Q_MAX", 2.0)
    T_MAX = getenv_float("FP2D_T_MAX", 1.0)

    # Synthetic data
    N_PATHS = getenv_int("FP2D_PATHS", 8000)
    N_TIMESTEPS = getenv_int("FP2D_STEPS", 60)
    DT = T_MAX / float(N_TIMESTEPS)
    # Defaults chosen so base training datapoints are ~2000:
    # n_data_base = N_BINS_X * N_BINS_Q * len(train_snapshots) = 20*20*5 = 2000
    N_BINS_X = getenv_int("FP2D_BINS_X", 20)
    N_BINS_Q = getenv_int("FP2D_BINS_Q", 20)
    # Prefer explicit module weighting over physically repeating rows.
    data_weight = getenv_float("FP2D_DATA_WEIGHT", math.sqrt(6.0))

    # Snapshots
    train_fracs = parse_float_list(getenv_str("FP2D_TRAIN_FRACS", "0.05,0.20,0.40,0.60,0.80,1.0"))
    holdout_fracs = parse_float_list(getenv_str("FP2D_HOLDOUT_FRACS", "0.30,0.50,0.90"))

    train_snapshots = to_snapshot_indices(train_fracs, N_TIMESTEPS)
    holdout_snapshots = [
        i for i in to_snapshot_indices(holdout_fracs, N_TIMESTEPS) if i not in train_snapshots
    ]

    if not train_snapshots:
        raise ValueError("FP2D_TRAIN_FRACS yielded no snapshots.")
    if not holdout_snapshots:
        raise ValueError("FP2D_HOLDOUT_FRACS yielded no held-out snapshots.")

    # Model settings
    num_segments = getenv_int("FP2D_NUM_SEGMENTS", 16)
    model_scale = getenv_float("FP2D_MODEL_SCALE", 0.05)
    time_basis_dim = getenv_int("FP2D_TIME_BASIS_DIM", 5)
    max_epochs = getenv_int("FP2D_EPOCHS", 80)
    print_every = getenv_int("FP2D_PRINT_EVERY", 10)

    # PDE constraints
    collocation = getenv_int("FP2D_COLL", 128)
    pde_weight = getenv_float("FP2D_PDE_WEIGHT", 0.05)
    bc_weight = getenv_float("FP2D_BC_WEIGHT", 0.03)
    n_bc_line = getenv_int("FP2D_BC_LINE_POINTS", 5)
    n_bc_time = getenv_int("FP2D_BC_TIME_POINTS", 5)

    ic_weight = getenv_float("FP2D_IC_WEIGHT", 0.0)
    n_ic = getenv_int("FP2D_N_IC", 256)
    ic_sigma_x = getenv_float("FP2D_IC_SIGMA_X", 0.2)
    ic_sigma_q = getenv_float("FP2D_IC_SIGMA_Q", 0.2)
    ic_rho = getenv_float("FP2D_IC_RHO", 0.0)

    print("=" * 72)
    print("Conditional Density Forecasting: 2D Correlated OU + P_Time_Model + FP2D")
    print("=" * 72)
    print(f"device = {device}")
    print(f"mu_x={MU_X}, mu_q={MU_Q}, sigma_x={SIGMA_X}, sigma_q={SIGMA_Q}, rho={RHO}")
    print(f"x0={X0}, q0={Q0}")
    print(f"x in [{X_MIN}, {X_MAX}], q in [{Q_MIN}, {Q_MAX}], t in [0, {T_MAX}]")
    print(f"paths={N_PATHS}, steps={N_TIMESTEPS}, bins=({N_BINS_X},{N_BINS_Q})")
    print(f"segments={num_segments}, time_basis_dim={time_basis_dim}")
    print(f"PDE: collocation={collocation}, pde_weight={pde_weight}, bc_weight={bc_weight}")
    print(f"IC : ic_weight={ic_weight}, n_ic={n_ic}")
    print(f"train snapshots  = {train_snapshots}")
    print(f"holdout snapshots = {holdout_snapshots}")
    print("-" * 72)

    # ------------------------------------------------------------------
    # Generate synthetic trajectories
    # ------------------------------------------------------------------
    times_np, trj_x_np, trj_q_np = generate_ou_2d_trajectories(
        n_paths=N_PATHS,
        n_steps=N_TIMESTEPS,
        dt=DT,
        mu_x=MU_X,
        mu_q=MU_Q,
        sigma_x=SIGMA_X,
        sigma_q=SIGMA_Q,
        rho=RHO,
        x0=X0,
        q0=Q0,
        seed=seed,
    )

    # Build 2D histograms
    x_centers_np, q_centers_np, train_hist_np = extract_histograms_2d(
        trj_x_np, trj_q_np, train_snapshots,
        N_BINS_X, N_BINS_Q, X_MIN, X_MAX, Q_MIN, Q_MAX,
    )
    _, _, holdout_hist_np = extract_histograms_2d(
        trj_x_np, trj_q_np, holdout_snapshots,
        N_BINS_X, N_BINS_Q, X_MIN, X_MAX, Q_MIN, Q_MAX,
    )

    dataset = HistogramDataset2D(
        x_centers=x_centers_np,
        q_centers=q_centers_np,
        histograms=train_hist_np,
        times=times_np,
        snapshot_indices=train_snapshots,
        dt=dtype,
    )
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    print(f"training datapoints = {len(dataset)}")
    print(f"data_weight={data_weight:.3g} (set via FP2D_DATA_WEIGHT)")
    print("-" * 72)

    # ------------------------------------------------------------------
    # P_Time_Model: Nx=2 for joint P(x, Q | t)
    # ------------------------------------------------------------------
    model = nestynet.nets.NestyNet_Model(
        "P_Time_Model",
        1,               # Nout = 1 (scalar density)
        2,               # Nx = 2  (x and Q)
        num_segments,
        model_scale,
        dtype,
        device,
        time_basis_dim=time_basis_dim,
        t_center=0.5 * T_MAX,
        t_scale=max(T_MAX, 1e-9),
        init_slope_scale=0.15,
        diag_softplus_eps=1e-9,
    ).to(device).to(dtype)

    if hasattr(model, "base_model") and hasattr(model.base_model, "_softmax_temp"):
        model.base_model._softmax_temp = 2.0

    n_params = sum(p.numel() for p in model.parameters())
    print(f"P_Time_Model: Nx=2, segments={num_segments}, time_basis_dim={time_basis_dim}")
    print(f"total parameters = {n_params}")
    print("-" * 72)

    # ------------------------------------------------------------------
    # Training: data + 2D Fokker-Planck constraints
    # ------------------------------------------------------------------
    bc_points = build_fp2d_boundary_points(
        x_min=X_MIN,
        x_max=X_MAX,
        q_min=Q_MIN,
        q_max=Q_MAX,
        t_max=T_MAX,
        n_line=n_bc_line,
        n_time=n_bc_time,
    )
    n_bc = len(bc_points)

    def fp2d_sampler(n, Nx, dev, dt_):
        x = torch.rand(n, device=dev, dtype=dt_) * (X_MAX - X_MIN) + X_MIN
        q = torch.rand(n, device=dev, dtype=dt_) * (Q_MAX - Q_MIN) + Q_MIN
        t = torch.rand(n, device=dev, dtype=dt_) * T_MAX
        return torch.stack((x, q, t), dim=1)

    def residual_factory_data(_optim):
        data_adapt = SegmentedAdaptor(model).to(device)
        data_adapt.skip_jac_sanity = True
        return ResidualsModule(
            providers=[data_adapt],
            dataloader=dataloader,
            device=device,
            weight=float(data_weight),
        )

    def residual_factory_pde(_optim):
        pde_adapt = SegmentedAdaptor(model)
        pde_provider = FokkerPlanck2D_SegmentedAdaptor(
            pde_adapt,
            mode="ou",
            mu_x=MU_X,
            mu_q=MU_Q,
            sigma_x=SIGMA_X,
            sigma_q=SIGMA_Q,
            rho=RHO,
            x_bounds=(X_MIN, X_MAX),
            q_bounds=(Q_MIN, Q_MAX),
            t_ic=0.0,
            ic_params=(X0, Q0, ic_sigma_x, ic_sigma_q, ic_rho),
            n_collocation=collocation,
            n_bc=n_bc,
            bc_points=bc_points,
            n_ic=n_ic,
            ic_weight=ic_weight,
            pde_weight=pde_weight,
            bc_weight=bc_weight,
            sampler=fp2d_sampler,
            dtype=dtype,
        ).to(device)
        pde_provider.skip_jac_sanity = True
        return ResidualsModule(
            providers=[pde_provider],
            dataloader=None,
            device=device,
        )

    cfg = LMConfig(
        verbose=True,
        iter_info=print_every,
        max_iter=max_epochs,
        LM_strategy="direct_solve",
        chisq_tol=1e-12,
        max_lam_at_cap_rejects=120,
        use_rho_with_marquardt=True,
        rho_hi=0.6,
        rho_lo=0.1,
    )
    optim = Predictive_LM_Optimizer(
        list(model.parameters()),
        [residual_factory_data, residual_factory_pde],
        cfg=cfg,
    )

    print("Starting optimization (data + FP2D PDE constraints)...")
    for epoch in range(max_epochs + 1):
        loss, _ = optim.step()
        if epoch % print_every == 0:
            print(f"epoch={epoch:4d}  chi2={loss:.6e}")
        if optim.state.get("halt", False):
            print(f"halted at epoch={epoch}")
            break
    print(f"final chi2={float(loss):.6e}")
    print("-" * 72)

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------
    base = getattr(model, getattr(model, "model_attr_name", ""), model)

    # Fine grids for integration / conditioning
    n_fine_x = 120
    n_fine_q = 120
    x_fine = np.linspace(X_MIN, X_MAX, n_fine_x)
    q_fine = np.linspace(Q_MIN, Q_MAX, n_fine_q)

    def predict_joint_grid(t_val: float, x_grid: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
        """Evaluate learned P(x, Q | t) on a 2D grid. Returns [len(x_grid), len(q_grid)]."""
        Xg, Qg = np.meshgrid(x_grid, q_grid, indexing="ij")
        xq = np.stack([Xg.ravel(), Qg.ravel()], axis=1)
        xq_t = torch.tensor(xq, device=device, dtype=dtype)
        t_t = torch.full((xq_t.shape[0], 1), t_val, device=device, dtype=dtype)
        with torch.no_grad():
            p = base(xq_t, t_t).squeeze(-1)
        return p.detach().cpu().numpy().reshape(len(x_grid), len(q_grid))

    def marginal_x_from_joint(joint_grid: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
        """Integrate joint over Q to get marginal P(x | t)."""
        return np.trapezoid(joint_grid, q_grid, axis=1)

    def conditional_x_given_q(joint_grid: np.ndarray, x_grid: np.ndarray, q_grid: np.ndarray, q_obs: float) -> np.ndarray:
        """Slice joint at Q=q_obs, normalize over x."""
        # Interpolate joint at q_obs for each x using numpy (no scipy dependency).
        n_x = joint_grid.shape[0]
        p_slice = np.zeros(n_x, dtype=np.float64)
        for i in range(n_x):
            p_slice[i] = max(
                float(np.interp(q_obs, q_grid, joint_grid[i, :], left=0.0, right=0.0)),
                0.0,
            )
        # Normalize
        mass = np.trapezoid(p_slice, x_grid)
        if mass > 1e-15:
            p_slice /= mass
        return p_slice

    def l1_l2(p_pred: np.ndarray, p_true: np.ndarray):
        l1 = float(np.mean(np.abs(p_pred - p_true)))
        l2 = float(np.sqrt(np.mean((p_pred - p_true) ** 2)))
        return l1, l2

    # ------------------------------------------------------------------
    # Determine Q_obs values: 75th percentile of Q at each holdout time
    # (offset from mean to make the conditioning effect visible)
    # ------------------------------------------------------------------
    q_obs_values = []
    for snap in holdout_snapshots:
        q_obs_values.append(float(np.percentile(trj_q_np[:, snap], 75)))
    print("Q_obs values (75th percentile Q at holdout times):")
    for i, snap in enumerate(holdout_snapshots):
        print(f"  t={times_np[snap]:.3f}: Q_obs={q_obs_values[i]:.4f}")

    def density_variance(x_grid, p):
        """Compute variance of a 1D density p(x) on a grid."""
        mass = np.trapezoid(p, x_grid)
        if mass < 1e-15:
            return float("inf")
        p_norm = p / mass
        mean = np.trapezoid(x_grid * p_norm, x_grid)
        return float(np.trapezoid((x_grid - mean) ** 2 * p_norm, x_grid))

    # ------------------------------------------------------------------
    # Evaluate at holdout times
    # ------------------------------------------------------------------
    print("\nHoldout evaluation:")
    print(f"{'time':>6s}  {'Q_obs':>7s}  {'marg var':>9s}  {'cond var':>9s}  "
          f"{'var redn':>9s}  {'marg→cref':>10s}  {'cond→cref':>10s}  {'L2 improv':>10s}")

    holdout_results = []
    for i, snap in enumerate(holdout_snapshots):
        t_val = float(times_np[snap])
        q_obs = q_obs_values[i]

        joint_grid = predict_joint_grid(t_val, x_fine, q_fine)
        joint_grid = np.maximum(joint_grid, 0.0)
        joint_mass = np.trapezoid(np.trapezoid(joint_grid, q_fine, axis=1), x_fine)
        if joint_mass > 1e-15:
            joint_grid /= joint_mass

        # Marginal P(x|t)
        marg_learned = marginal_x_from_joint(joint_grid, q_fine)
        marg_mass = np.trapezoid(marg_learned, x_fine)
        if marg_mass > 1e-15:
            marg_learned /= marg_mass
        marg_analytic = ou_marginal_density_x(
            x_fine, t_val, MU_X, MU_Q, SIGMA_X, SIGMA_Q, RHO, X0, Q0
        )

        # Conditional P(x|t,Q_obs)
        cond_learned = conditional_x_given_q(joint_grid, x_fine, q_fine, q_obs)
        cond_analytic = ou_conditional_density_x_given_q(
            x_fine, t_val, q_obs, MU_X, MU_Q, SIGMA_X, SIGMA_Q, RHO, X0, Q0
        )

        # Variance reduction (the key result)
        var_marg = density_variance(x_fine, marg_learned)
        var_cond = density_variance(x_fine, cond_learned)
        var_reduction = (1.0 - var_cond / var_marg) * 100.0 if var_marg > 1e-15 else 0.0

        # Compare both against the analytic conditional (the true answer given Q_obs)
        _, marg_vs_cref = l1_l2(marg_learned, cond_analytic)
        _, cond_vs_cref = l1_l2(cond_learned, cond_analytic)

        l2_improvement = (marg_vs_cref - cond_vs_cref) / marg_vs_cref * 100.0 if marg_vs_cref > 1e-15 else 0.0
        holdout_results.append({
            "snap": snap, "t": t_val, "q_obs": q_obs,
            "marg_learned": marg_learned, "marg_analytic": marg_analytic,
            "cond_learned": cond_learned, "cond_analytic": cond_analytic,
            "joint_grid": joint_grid,
            "var_marg": var_marg, "var_cond": var_cond,
            "var_reduction": var_reduction,
            "marg_vs_cref": marg_vs_cref, "cond_vs_cref": cond_vs_cref,
            "l2_improvement": l2_improvement,
        })
        print(f"{t_val:6.3f}  {q_obs:7.4f}  {var_marg:9.4f}  {var_cond:9.4f}  "
              f"{var_reduction:+8.1f}%  {marg_vs_cref:10.3e}  {cond_vs_cref:10.3e}  "
              f"{l2_improvement:+9.1f}%")

    print("-" * 72)

    # ------------------------------------------------------------------
    # Figure 1: Joint heatmaps — learned vs analytic
    # ------------------------------------------------------------------
    n_ho = len(holdout_snapshots)
    fig1, axes1 = plt.subplots(2, n_ho, figsize=(6 * n_ho, 10))
    if n_ho == 1:
        axes1 = axes1.reshape(2, 1)

    for j, res in enumerate(holdout_results):
        t_val = res["t"]
        q_obs = res["q_obs"]
        joint_learned = res["joint_grid"]

        # Analytic joint
        Xg, Qg = np.meshgrid(x_fine, q_fine, indexing="ij")
        joint_analytic = ou_joint_density(
            Xg, Qg, t_val, MU_X, MU_Q, SIGMA_X, SIGMA_Q, RHO, X0, Q0
        )

        vmax = max(joint_learned.max(), joint_analytic.max()) * 1.05

        im0 = axes1[0, j].contourf(
            x_fine, q_fine, joint_learned.T, levels=32, cmap="viridis", vmin=0, vmax=vmax
        )
        axes1[0, j].axhline(q_obs, color="red", linestyle="--", linewidth=1.5, alpha=0.8)
        axes1[0, j].set_title(f"Learned  t={t_val:.2f}")
        axes1[0, j].set_xlabel("x")
        axes1[0, j].set_ylabel("Q")
        fig1.colorbar(im0, ax=axes1[0, j])

        im1 = axes1[1, j].contourf(
            x_fine, q_fine, joint_analytic.T, levels=32, cmap="viridis", vmin=0, vmax=vmax
        )
        axes1[1, j].axhline(q_obs, color="red", linestyle="--", linewidth=1.5, alpha=0.8)
        axes1[1, j].set_title(f"Analytic  t={t_val:.2f}")
        axes1[1, j].set_xlabel("x")
        axes1[1, j].set_ylabel("Q")
        fig1.colorbar(im1, ax=axes1[1, j])

    fig1.suptitle(
        "Joint P(x, Q | t): Learned (top) vs Analytic (bottom)\n"
        "Model trained with data + FP2D constraints, red dashed = Q_obs",
        fontsize=12,
    )
    fig1.tight_layout()
    out1 = os.path.join(os.path.dirname(__file__), "fokker_planck_2dconditional_joint.png")
    fig1.savefig(out1, dpi=160)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # Figure 2: Marginal vs conditional density snapshots
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, n_ho, figsize=(6 * n_ho, 5))
    if n_ho == 1:
        axes2 = [axes2]

    for j, res in enumerate(holdout_results):
        ax = axes2[j]
        t_val = res["t"]
        q_obs = res["q_obs"]

        # Analytic references
        ax.plot(x_fine, res["marg_analytic"], "k-.", linewidth=2.0, alpha=0.6,
                label="analytic marginal")
        ax.plot(x_fine, res["cond_analytic"], "k--", linewidth=2.0, alpha=0.6,
                label=f"analytic cond (Q={q_obs:.2f})")

        # Learned
        ax.plot(x_fine, res["marg_learned"], "b-", linewidth=1.8, alpha=0.9,
                label=f"learned marginal (var={res['var_marg']:.3f})")
        ax.plot(x_fine, res["cond_learned"], "r-", linewidth=1.8, alpha=0.9,
                label=f"learned cond (var={res['var_cond']:.3f})")

        ax.set_title(f"t={t_val:.2f} | Q_obs={q_obs:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    mean_var_redn = np.mean([r["var_reduction"] for r in holdout_results])
    fig2.suptitle(
        "Marginal vs Conditional density of x at holdout times\n"
        f"(FP2D-regularized; mean var reduction: {mean_var_redn:+.1f}%)",
        fontsize=11,
    )
    fig2.tight_layout()
    out2 = os.path.join(os.path.dirname(__file__), "fokker_planck_2dconditional_snapshots.png")
    fig2.savefig(out2, dpi=160)
    plt.close(fig2)

    # ------------------------------------------------------------------
    # Figure 3: Trajectories + scatter
    # ------------------------------------------------------------------
    fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5.5))

    n_trj_show = min(80, N_PATHS)
    # Left: X(t) trajectories
    for k in range(n_trj_show):
        axes3[0].plot(times_np, trj_x_np[k, :], color="C0", alpha=0.06, linewidth=0.8)
    for s in train_snapshots:
        axes3[0].axvline(times_np[s], color="black", linestyle="-", alpha=0.3, linewidth=1.0)
    for s in holdout_snapshots:
        axes3[0].axvline(times_np[s], color="red", linestyle="--", alpha=0.5, linewidth=1.0)
    axes3[0].set_xlabel("time t")
    axes3[0].set_ylabel("X")
    axes3[0].set_title("X(t) trajectories")
    axes3[0].grid(True, alpha=0.25)

    # Middle: Q(t) trajectories
    for k in range(n_trj_show):
        axes3[1].plot(times_np, trj_q_np[k, :], color="C1", alpha=0.06, linewidth=0.8)
    for s in train_snapshots:
        axes3[1].axvline(times_np[s], color="black", linestyle="-", alpha=0.3, linewidth=1.0)
    for s in holdout_snapshots:
        axes3[1].axvline(times_np[s], color="red", linestyle="--", alpha=0.5, linewidth=1.0)
    axes3[1].set_xlabel("time t")
    axes3[1].set_ylabel("Q")
    axes3[1].set_title("Q(t) trajectories")
    axes3[1].grid(True, alpha=0.25)

    # Right: (X,Q) scatter at the last holdout time
    last_snap = holdout_snapshots[-1]
    q_obs_last = q_obs_values[-1]
    n_scatter = min(2000, N_PATHS)
    axes3[2].scatter(
        trj_x_np[:n_scatter, last_snap], trj_q_np[:n_scatter, last_snap],
        s=3, alpha=0.25, color="C2",
    )
    axes3[2].axhline(q_obs_last, color="red", linestyle="--", linewidth=1.5,
                     label=f"Q_obs={q_obs_last:.2f}")
    axes3[2].set_xlabel("X")
    axes3[2].set_ylabel("Q")
    axes3[2].set_title(f"(X, Q) scatter at t={times_np[last_snap]:.2f}")
    axes3[2].legend(fontsize=9)
    axes3[2].grid(True, alpha=0.25)

    fig3.suptitle("2D correlated OU trajectories (black=train, red dashed=holdout)", fontsize=11)
    fig3.tight_layout()
    out3 = os.path.join(os.path.dirname(__file__), "fokker_planck_2dconditional_trajectories.png")
    fig3.savefig(out3, dpi=160)
    plt.close(fig3)

    print(f"Saved: {out1}")
    print(f"Saved: {out2}")
    print(f"Saved: {out3}")
    print("=" * 72)


if __name__ == "__main__":
    main()
