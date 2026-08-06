# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Fokker-Planck forecasting with P_Time_Model + FP PDE constraints.

P_Time_Model represents P(x,t) as a time-varying Gaussian mixture:

    P(x,t) = Σ_s  α_s(t) · N(x | b_s(t), Ω_s(t)^{-1})

where α_s(t), b_s(t), Ω_s(t) are all polynomial functions of t.  This
gives a smooth, non-negative density that evolves continuously in time.

What this example does:
1. Generates synthetic trajectories from a 1D Ornstein-Uhlenbeck SDE.
2. Builds empirical histogram snapshots P(x, t_k) at several times.
3. Trains P_Time_Model with:
   - data constraints at early-time snapshots
   - Fokker-Planck PDE / BC / IC constraints over the whole space-time domain
4. Forecasts density at later (held-out) times.
5. Also evaluates at intermediate times to show smooth interpolation.
6. Compares with the analytic OU solution.

The FP PDE constraint regularizes the time evolution so P_Time_Model
can extrapolate reliably beyond the training window.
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
from nestynet.adaptors import FokkerPlanck1D_SegmentedAdaptor, SegmentedAdaptor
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
# Synthetic data: 1D Ornstein-Uhlenbeck process
# ---------------------------------------------------------------------------

def generate_ou_trajectories(
    n_paths: int,
    n_steps: int,
    dt: float,
    mu: float,
    D: float,
    x0: float,
    sigma0: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    times = np.linspace(0.0, n_steps * dt, n_steps + 1)
    trj = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    trj[:, 0] = rng.normal(x0, sigma0, n_paths)

    sqrt_dt = math.sqrt(dt)
    sqrt_D = math.sqrt(D)
    for i in range(n_steps):
        dW = rng.normal(0.0, 1.0, n_paths)
        trj[:, i + 1] = trj[:, i] + mu * trj[:, i] * dt + sqrt_D * sqrt_dt * dW
    return times, trj


def extract_histograms(
    trajectories: np.ndarray,
    snapshot_indices: List[int],
    n_bins: int,
    x_min: float,
    x_max: float,
):
    x_edges = np.linspace(x_min, x_max, n_bins + 1)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    histograms = []
    for idx in snapshot_indices:
        h, _ = np.histogram(trajectories[:, idx], bins=x_edges, density=True)
        histograms.append(h)
    return x_centers, np.asarray(histograms, dtype=np.float64)


def ou_analytic_density(x, t, mu, D, x0, sigma0):
    """Exact OU density: N(mean(t), var(t)) with mean=x0*exp(mu*t), var=sigma0^2*exp(2*mu*t)+D/(2*mu)*(exp(2*mu*t)-1)."""
    mean = x0 * np.exp(mu * t)
    var = sigma0**2 * np.exp(2 * mu * t) + (D / (2 * mu)) * (np.exp(2 * mu * t) - 1.0)
    var = np.maximum(var, 1e-12)
    return (1.0 / np.sqrt(2 * np.pi * var)) * np.exp(-0.5 * (x - mean)**2 / var)


# ---------------------------------------------------------------------------
# Dataset: (x, t, y) rows from histogram snapshots
# ---------------------------------------------------------------------------

class HistogramDataset(Dataset):
    def __init__(
        self,
        x_centers: np.ndarray,
        histograms: np.ndarray,
        times: np.ndarray,
        snapshot_indices: List[int],
        dt: torch.dtype,
    ):
        self.x_centers = torch.tensor(x_centers, dtype=dt)
        self.histograms = torch.tensor(histograms, dtype=dt)
        self.times = torch.tensor([times[i] for i in snapshot_indices], dtype=dt)
        self.n_bins = int(len(x_centers))
        self.n_snap = int(len(snapshot_indices))

    def __len__(self):
        return self.n_bins * self.n_snap

    def __getitem__(self, idx):
        s = idx // self.n_bins
        b = idx % self.n_bins
        x = self.x_centers[b].unsqueeze(0)
        t = self.times[s].unsqueeze(0)
        y = self.histograms[s, b].unsqueeze(0)
        return x, t, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    seed = getenv_int("FP_FORECAST_SEED", 42)
    initialize_environment(seed=seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(dtype)

    # Physics / domain
    MU_TRUE = getenv_float("FP_FORECAST_MU", -0.5)
    D_TRUE = getenv_float("FP_FORECAST_D", 0.2)
    X_MIN = getenv_float("FP_FORECAST_X_MIN", -3.0)
    X_MAX = getenv_float("FP_FORECAST_X_MAX", 3.0)
    T_MAX = getenv_float("FP_FORECAST_T_MAX", 1.0)
    X0 = getenv_float("FP_FORECAST_X0", 1.5)
    SIGMA0 = getenv_float("FP_FORECAST_SIGMA0", 0.3)

    # Synthetic data
    N_PATHS = getenv_int("FP_FORECAST_PATHS", 3000)
    N_TIMESTEPS = getenv_int("FP_FORECAST_STEPS", 60)
    DT = T_MAX / float(N_TIMESTEPS)
    N_BINS = getenv_int("FP_FORECAST_BINS", 50)
    # Prefer explicit module weighting over physically repeating rows.
    # Keep FP_FORECAST_DATA_REPEAT as a legacy compatibility fallback.
    data_weight = getenv_float("FP_FORECAST_DATA_WEIGHT", float(getenv_int("FP_FORECAST_DATA_REPEAT", 4)))

    # Training: snapshots at 0%, 15%, 30%, 50% of the time range
    train_fracs = parse_float_list(getenv_str("FP_FORECAST_TRAIN_FRACS", "0.0,0.15,0.30,0.50"))
    # Holdout: snapshots at 70%, 85%, 100% (pure forecasting)
    holdout_fracs = parse_float_list(getenv_str("FP_FORECAST_HOLDOUT_FRACS", "0.70,0.85,1.0"))
    # Interpolation: snapshots between training points
    interp_fracs = parse_float_list(getenv_str("FP_FORECAST_INTERP_FRACS", "0.08,0.22,0.40"))

    train_snapshots = to_snapshot_indices(train_fracs, N_TIMESTEPS)
    holdout_snapshots = [i for i in to_snapshot_indices(holdout_fracs, N_TIMESTEPS) if i not in train_snapshots]
    interp_snapshots = [i for i in to_snapshot_indices(interp_fracs, N_TIMESTEPS)
                        if i not in train_snapshots and i not in holdout_snapshots]

    if not train_snapshots:
        raise ValueError("FP_FORECAST_TRAIN_FRACS yielded no snapshots.")
    if not holdout_snapshots:
        raise ValueError("FP_FORECAST_HOLDOUT_FRACS yielded no held-out snapshots.")

    # Model settings
    num_segments = getenv_int("FP_FORECAST_NUM_SEGMENTS", 12)
    model_scale = getenv_float("FP_FORECAST_MODEL_SCALE", 0.1)
    time_basis_dim = getenv_int("FP_FORECAST_TIME_BASIS_DIM", 5)
    max_epochs = getenv_int("FP_FORECAST_EPOCHS", 150)
    print_every = getenv_int("FP_FORECAST_PRINT_EVERY", 15)

    # PDE constraint settings
    collocation = getenv_int("FP_FORECAST_COLL", 512)
    n_bc = getenv_int("FP_FORECAST_N_BC", 40)
    n_ic = getenv_int("FP_FORECAST_N_IC", 128)
    pde_weight = getenv_float("FP_FORECAST_PDE_WEIGHT", 0.05)
    bc_weight = getenv_float("FP_FORECAST_BC_WEIGHT", 0.05)
    ic_weight = getenv_float("FP_FORECAST_IC_WEIGHT", 0.05)

    print("=" * 72)
    print("Fokker-Planck Forecasting with P_Time_Model + FP PDE constraints")
    print("=" * 72)
    print(f"device = {device}")
    print(f"mu={MU_TRUE}, D={D_TRUE}, x in [{X_MIN}, {X_MAX}], t in [0, {T_MAX}]")
    print(f"paths={N_PATHS}, steps={N_TIMESTEPS}, bins={N_BINS}")
    print(f"segments={num_segments}, time_basis_dim={time_basis_dim}")
    print(f"PDE: collocation={collocation}, n_bc={n_bc}, n_ic={n_ic}")
    print(f"     pde_weight={pde_weight}, bc_weight={bc_weight}, ic_weight={ic_weight}")
    print(f"train snapshots     = {train_snapshots}")
    print(f"interpolation check = {interp_snapshots}")
    print(f"holdout (forecast)  = {holdout_snapshots}")
    print("-" * 72)

    # Generate synthetic trajectories and histograms
    times_np, trajectories_np = generate_ou_trajectories(
        n_paths=N_PATHS,
        n_steps=N_TIMESTEPS,
        dt=DT,
        mu=MU_TRUE,
        D=D_TRUE,
        x0=X0,
        sigma0=SIGMA0,
        seed=seed,
    )

    x_centers_np, train_hist_np = extract_histograms(
        trajectories_np, train_snapshots, N_BINS, X_MIN, X_MAX
    )
    _, holdout_hist_np = extract_histograms(
        trajectories_np, holdout_snapshots, N_BINS, X_MIN, X_MAX
    )
    _, interp_hist_np = extract_histograms(
        trajectories_np, interp_snapshots, N_BINS, X_MIN, X_MAX
    )

    # Build training dataset: (x, t, y) tuples from histogram snapshots
    dataset = HistogramDataset(
        x_centers=x_centers_np,
        histograms=train_hist_np,
        times=times_np,
        snapshot_indices=train_snapshots,
        dt=dtype,
    )
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    print(f"training datapoints = {len(dataset)}")
    print(f"data_weight={data_weight:.3g} (set via FP_FORECAST_DATA_WEIGHT; legacy fallback FP_FORECAST_DATA_REPEAT)")
    print("-" * 72)

    # ------------------------------------------------------------------
    # P_Time_Model: time-varying Gaussian mixture P(x,t)
    #
    # Each segment s contributes a Gaussian component with:
    #   - weight α_s(t) via softmax of polynomial logits
    #   - mean b_s(t) as polynomial in t
    #   - precision Ω_s(t) = A_s(t) A_s(t)^T with A(t) polynomial
    #
    # The polynomial time basis (degree = time_basis_dim - 1) gives smooth
    # time evolution and enables extrapolation beyond the training window.
    # ------------------------------------------------------------------

    model = nestynet.nets.NestyNet_Model(
        "P_Time_Model",
        1,                      # Nout = 1 (scalar density)
        1,                      # Nx = 1 (1D spatial)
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

    # Collocation sampler: random (x, t) points over the space-time domain
    def fp_sampler(n, Nx, dev, dt_):
        x = torch.rand(n, device=dev, dtype=dt_) * (X_MAX - X_MIN) + X_MIN
        t = torch.rand(n, device=dev, dtype=dt_) * T_MAX
        return torch.stack((x, t), dim=1)

    # Data + FP PDE constraints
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
        # PDE provider: enforces Fokker-Planck equation + boundary/initial conditions
        pde_adapt = SegmentedAdaptor(model)
        pde_provider = FokkerPlanck1D_SegmentedAdaptor(
            pde_adapt,
            mu=MU_TRUE,
            D=D_TRUE,
            mode="ou",
            x_bounds=(X_MIN, X_MAX),
            t_ic=0.0,
            ic_params=(X0, SIGMA0),
            n_collocation=collocation,
            n_bc=n_bc,
            n_ic=n_ic,
            bc_points=[
                [X_MIN, 0.0],
                [X_MIN, 0.5 * T_MAX],
                [X_MIN, T_MAX],
                [X_MAX, 0.0],
                [X_MAX, 0.5 * T_MAX],
                [X_MAX, T_MAX],
            ],
            pde_weight=pde_weight,
            bc_weight=bc_weight,
            ic_weight=ic_weight,
            sampler=fp_sampler,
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

    print("Starting optimization (data + FP PDE constraints)...")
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
    # Evaluation
    # ------------------------------------------------------------------

    x_centers_t = torch.tensor(x_centers_np, device=device, dtype=dtype).unsqueeze(1)
    base = getattr(model, getattr(model, "model_attr_name", ""), model)

    def predict_snapshot(snapshot_idx: int) -> np.ndarray:
        t_val = float(times_np[snapshot_idx])
        t_col = torch.full_like(x_centers_t, t_val)
        with torch.no_grad():
            p = base(x_centers_t, t_col).squeeze(1)
        return p.detach().cpu().numpy()

    def snapshot_metrics(snapshot_idx: int, hist: np.ndarray):
        p_pred = predict_snapshot(snapshot_idx)
        dx = float((X_MAX - X_MIN) / N_BINS)
        l1 = float(np.mean(np.abs(p_pred - hist)))
        l2 = float(np.sqrt(np.mean((p_pred - hist) ** 2)))
        mass = float(np.sum(p_pred) * dx)
        return l1, l2, abs(mass - 1.0), p_pred

    train_metrics, holdout_metrics, interp_metrics = [], [], []
    train_preds, holdout_preds, interp_preds = [], [], []

    for i, snap in enumerate(train_snapshots):
        l1, l2, me, pp = snapshot_metrics(snap, train_hist_np[i])
        train_metrics.append((snap, l1, l2, me))
        train_preds.append(pp)
    for i, snap in enumerate(holdout_snapshots):
        l1, l2, me, pp = snapshot_metrics(snap, holdout_hist_np[i])
        holdout_metrics.append((snap, l1, l2, me))
        holdout_preds.append(pp)
    for i, snap in enumerate(interp_snapshots):
        l1, l2, me, pp = snapshot_metrics(snap, interp_hist_np[i])
        interp_metrics.append((snap, l1, l2, me))
        interp_preds.append(pp)

    def mean_triplet(rows):
        arr = np.asarray([[r[1], r[2], r[3]] for r in rows], dtype=np.float64)
        return arr.mean(axis=0)

    tr_l1, tr_l2, tr_me = mean_triplet(train_metrics)
    ho_l1, ho_l2, ho_me = mean_triplet(holdout_metrics)

    print("Snapshot metrics (idx, t, L1, L2, |mass-1|)")
    for snap, l1, l2, me in train_metrics:
        print(f"  train   idx={snap:3d} t={times_np[snap]:.3f}  L1={l1:.3e}  L2={l2:.3e}  |m-1|={me:.3e}")
    for snap, l1, l2, me in interp_metrics:
        print(f"  interp  idx={snap:3d} t={times_np[snap]:.3f}  L1={l1:.3e}  L2={l2:.3e}  |m-1|={me:.3e}")
    for snap, l1, l2, me in holdout_metrics:
        print(f"  holdout idx={snap:3d} t={times_np[snap]:.3f}  L1={l1:.3e}  L2={l2:.3e}  |m-1|={me:.3e}")
    print(f"  mean train   : L1={tr_l1:.3e}  L2={tr_l2:.3e}  |mass-1|={tr_me:.3e}")
    print(f"  mean holdout : L1={ho_l1:.3e}  L2={ho_l2:.3e}  |mass-1|={ho_me:.3e}")
    if interp_metrics:
        ip_l1, ip_l2, ip_me = mean_triplet(interp_metrics)
        print(f"  mean interp  : L1={ip_l1:.3e}  L2={ip_l2:.3e}  |mass-1|={ip_me:.3e}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    # Dense heatmap P(x,t) over the full domain
    nx_plot = getenv_int("FP_FORECAST_PLOT_NX", 220)
    nt_plot = getenv_int("FP_FORECAST_PLOT_NT", 120)
    x_vals = torch.linspace(X_MIN, X_MAX, nx_plot, device=device, dtype=dtype)
    t_vals = torch.linspace(0.0, T_MAX, nt_plot, device=device, dtype=dtype)
    Xg, Tg = torch.meshgrid(x_vals, t_vals, indexing="ij")
    x_flat = Xg.reshape(-1, 1)
    t_flat = Tg.reshape(-1, 1)
    with torch.no_grad():
        p_grid = base(x_flat, t_flat).reshape(nx_plot, nt_plot)

    Xg_np = Xg.detach().cpu().numpy()
    Tg_np = Tg.detach().cpu().numpy()
    p_grid_np = p_grid.detach().cpu().numpy()

    # Also compute analytic OU density on the same grid
    p_analytic_np = ou_analytic_density(Xg_np, Tg_np, MU_TRUE, D_TRUE, X0, SIGMA0)

    # Figure 1: heatmap + trajectories
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5.5))

    im0 = axes1[0].contourf(Tg_np, Xg_np, p_grid_np, levels=32, cmap="viridis")
    for s in train_snapshots:
        axes1[0].axvline(times_np[s], color="white", linestyle="-", alpha=0.4, linewidth=1.0)
    for s in holdout_snapshots:
        axes1[0].axvline(times_np[s], color="red", linestyle="--", alpha=0.6, linewidth=1.0)
    axes1[0].set_xlabel("time t")
    axes1[0].set_ylabel("position x")
    axes1[0].set_title("Learned P(x,t)")
    fig1.colorbar(im0, ax=axes1[0], label="density")

    im1 = axes1[1].contourf(Tg_np, Xg_np, p_analytic_np, levels=32, cmap="viridis")
    for s in train_snapshots:
        axes1[1].axvline(times_np[s], color="white", linestyle="-", alpha=0.4, linewidth=1.0)
    for s in holdout_snapshots:
        axes1[1].axvline(times_np[s], color="red", linestyle="--", alpha=0.6, linewidth=1.0)
    axes1[1].set_xlabel("time t")
    axes1[1].set_ylabel("position x")
    axes1[1].set_title("Analytic OU P(x,t)")
    fig1.colorbar(im1, ax=axes1[1], label="density")

    n_trj_show = min(80, N_PATHS)
    for i in range(n_trj_show):
        axes1[2].plot(times_np, trajectories_np[i, :], color="C0", alpha=0.08, linewidth=0.8)
    for s in train_snapshots:
        axes1[2].axvline(times_np[s], color="black", linestyle="-", alpha=0.30, linewidth=1.0)
    for s in holdout_snapshots:
        axes1[2].axvline(times_np[s], color="red", linestyle="--", alpha=0.55, linewidth=1.0)
    axes1[2].set_xlabel("time t")
    axes1[2].set_ylabel("position x")
    axes1[2].set_title("Synthetic trajectories (sample)")
    axes1[2].grid(True, alpha=0.25)

    fig1.suptitle("P_Time_Model + Fokker-Planck PDE constraints", fontsize=12)
    fig1.tight_layout()
    out1 = os.path.join(os.path.dirname(__file__), "fokker_planck_forecasting_heatmap.png")
    fig1.savefig(out1, dpi=160)
    plt.close(fig1)

    # Figure 2: snapshot overlays — train, interpolation, holdout
    n_panels = 2 + (1 if interp_snapshots else 0)
    fig2, axes2 = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes2 = [axes2]

    # Training snapshots
    ax_tr = axes2[0]
    cmap_tr = plt.cm.Blues(np.linspace(0.45, 0.95, len(train_snapshots)))
    for i, snap in enumerate(train_snapshots):
        t_snap = times_np[snap]
        ax_tr.plot(x_centers_np, train_hist_np[i], "--", color=cmap_tr[i],
                   linewidth=1.3, alpha=0.9, label=f"hist t={t_snap:.2f}")
        ax_tr.plot(x_centers_np, train_preds[i], "-", color=cmap_tr[i],
                   linewidth=1.8, alpha=0.95, label=f"model t={t_snap:.2f}")
        # analytic
        p_an = ou_analytic_density(x_centers_np, t_snap, MU_TRUE, D_TRUE, X0, SIGMA0)
        ax_tr.plot(x_centers_np, p_an, "-.", color="k", linewidth=1.5, alpha=0.5,
                   label="analytic" if i == 0 else None)
    ax_tr.set_title("Training snapshots")
    ax_tr.set_xlabel("x")
    ax_tr.set_ylabel("density")
    ax_tr.grid(True, alpha=0.3)
    ax_tr.legend(fontsize=7)

    # Interpolation snapshots (if any)
    panel_idx = 1
    if interp_snapshots:
        ax_ip = axes2[panel_idx]
        cmap_ip = plt.cm.Greens(np.linspace(0.45, 0.95, len(interp_snapshots)))
        for i, snap in enumerate(interp_snapshots):
            t_snap = times_np[snap]
            ax_ip.plot(x_centers_np, interp_hist_np[i], "--", color=cmap_ip[i],
                       linewidth=1.3, alpha=0.9, label=f"hist t={t_snap:.2f}")
            ax_ip.plot(x_centers_np, interp_preds[i], "-", color=cmap_ip[i],
                       linewidth=1.8, alpha=0.95, label=f"model t={t_snap:.2f}")
            p_an = ou_analytic_density(x_centers_np, t_snap, MU_TRUE, D_TRUE, X0, SIGMA0)
            ax_ip.plot(x_centers_np, p_an, "-.", color="k", linewidth=1.5, alpha=0.5,
                       label="analytic" if i == 0 else None)
        ax_ip.set_title("Interpolation (unseen times)")
        ax_ip.set_xlabel("x")
        ax_ip.set_ylabel("density")
        ax_ip.grid(True, alpha=0.3)
        ax_ip.legend(fontsize=7)
        panel_idx += 1

    # Holdout forecast snapshots
    ax_ho = axes2[panel_idx]
    cmap_ho = plt.cm.Oranges(np.linspace(0.45, 0.95, len(holdout_snapshots)))
    for i, snap in enumerate(holdout_snapshots):
        t_snap = times_np[snap]
        ax_ho.plot(x_centers_np, holdout_hist_np[i], "--", color=cmap_ho[i],
                   linewidth=1.3, alpha=0.9, label=f"hist t={t_snap:.2f}")
        ax_ho.plot(x_centers_np, holdout_preds[i], "-", color=cmap_ho[i],
                   linewidth=1.8, alpha=0.95, label=f"forecast t={t_snap:.2f}")
        p_an = ou_analytic_density(x_centers_np, t_snap, MU_TRUE, D_TRUE, X0, SIGMA0)
        ax_ho.plot(x_centers_np, p_an, "-.", color="k", linewidth=1.5, alpha=0.5,
                   label="analytic" if i == 0 else None)
    ax_ho.set_title("Held-out forecast (extrapolation)")
    ax_ho.set_xlabel("x")
    ax_ho.set_ylabel("density")
    ax_ho.grid(True, alpha=0.3)
    ax_ho.legend(fontsize=7)

    fig2.suptitle(
        f"P_Time_Model + FP PDE | holdout L2={ho_l2:.2e}, |mass-1|={ho_me:.2e}  "
        f"(dashed=histogram, solid=model, dash-dot black=analytic)",
        fontsize=10,
    )
    fig2.tight_layout()
    out2 = os.path.join(os.path.dirname(__file__), "fokker_planck_forecasting_snapshots.png")
    fig2.savefig(out2, dpi=160)
    plt.close(fig2)

    print(f"Saved: {out1}")
    print(f"Saved: {out2}")
    print("=" * 72)


if __name__ == "__main__":
    main()
