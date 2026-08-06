# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
# ruff: noqa: E402, I001

"""
Duffing oscillator Lagrangian demo.

This mirrors the SHO exact-curvature testbed, but replaces the quadratic
potential with a harder nonlinear Duffing potential

    V(q) = 0.5 * k * q^2 + 0.25 * beta * q^4

so the learned dynamics have stronger residual-Hessian curvature while keeping
the same clean one-dimensional potential-learning architecture.
"""

from __future__ import annotations

import math
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import LagrangianStepAdaptor, SegmentedAdaptor
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

from SHO_lagrangian import (
    PLOT_IMPORT_ERROR,
    PotentialOnlyLagrangian,
    configure_runtime_caches,
    device,
    plt,
)


torch.set_default_dtype(torch.float64)
configure_runtime_caches()


def _finite_float_or_none(value):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _finite_int_or_none(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _last_or_none(values):
    return None if not values else values[-1]


def _max_or_none(values):
    return None if not values else max(values)


def duffing_potential(q, k_true, beta_true):
    return 0.5 * float(k_true) * q.square() + 0.25 * float(beta_true) * q.pow(4)


def duffing_acceleration(q, k_true, beta_true):
    return -(float(k_true) * q + float(beta_true) * q.pow(3))


def true_step(z, k_true, beta_true, dt):
    q = z[:, 0:1]
    v = z[:, 1:2]
    acc = duffing_acceleration(q, k_true, beta_true)
    v_n = v + float(dt) * acc
    q_n = q + float(dt) * v_n
    return torch.cat((q_n, v_n), dim=1)


def true_multi_step(z, n_steps, k_true, beta_true, dt):
    for _ in range(int(n_steps)):
        z = true_step(z, k_true, beta_true, dt)
    return z


def model_multi_step(step_model, z, n_steps):
    for _ in range(int(n_steps)):
        z = step_model(z)
    return z


def rollout(step_model, z0, n_steps, k_true, beta_true, dt):
    z_true = z0.clone()
    z_pred = z0.clone()
    tr_true = [z_true[0].detach().cpu()]
    tr_pred = [z_pred[0].detach().cpu()]
    with torch.no_grad():
        for _ in range(int(n_steps)):
            z_true = true_step(z_true, k_true, beta_true, dt)
            z_pred = step_model(z_pred)
            tr_true.append(z_true[0].detach().cpu())
            tr_pred.append(z_pred[0].detach().cpu())
    tr_true = torch.stack(tr_true, dim=0)
    tr_pred = torch.stack(tr_pred, dim=0)
    return tr_true, tr_pred


def duffing_energy(z, k_true, beta_true):
    q = z[..., 0]
    v = z[..., 1]
    return 0.5 * v.square() + 0.5 * float(k_true) * q.square() + 0.25 * float(beta_true) * q.pow(4)


def run_duffing_lagrangian_experiment(
    *,
    k_true=1.0,
    beta_true=8.0,
    dt=2.0e-2,
    N_steps_val=50,
    plot_steps=300,
    num_segments=20,
    max_iter=32,
    N_samples=128,
    model_scale_V=0.12,
    q_init_scale=1.75,
    v_init_scale=1.25,
    q_grid_max=2.2,
    use_zero_anchor=True,
    plot_path=None,
    show_plot=False,
    exact_curvature_enable=False,
    local_manifold_enable=True,
    local_manifold_warmup_iters=0,
    lm_subspace_min_n=1,
    lm_subspace_rank=8,
    exact_curvature_max_batches=1,
    exact_curvature_min_stable_accepts=0,
    exact_curvature_min_lomj=1e-12,
    exact_curvature_max_lomj=1e12,
    exact_curvature_eig_floor_rel=1e-8,
    exact_curvature_shift_rel=1e-8,
    direct_predictor_enable=False,
    model_seed=2,
    data_seed=42,
    lm_verbose=True,
    iter_info=25,
    save_plot=True,
):
    k_true = float(k_true)
    beta_true = float(beta_true)
    dt = float(dt)
    N_steps_val = int(N_steps_val)
    plot_steps = int(plot_steps)
    num_segments = int(num_segments)
    max_iter = int(max_iter)
    N_samples = int(N_samples)
    model_scale_V = float(model_scale_V)
    q_init_scale = float(q_init_scale)
    v_init_scale = float(v_init_scale)
    q_grid_max = float(q_grid_max)
    use_zero_anchor = bool(use_zero_anchor)
    show_plot = bool(show_plot)
    exact_curvature_enable = bool(exact_curvature_enable)
    local_manifold_enable = bool(local_manifold_enable)
    local_manifold_warmup_iters = int(local_manifold_warmup_iters)
    lm_subspace_min_n = int(lm_subspace_min_n)
    lm_subspace_rank = int(lm_subspace_rank)
    exact_curvature_max_batches = int(exact_curvature_max_batches)
    exact_curvature_min_stable_accepts = int(exact_curvature_min_stable_accepts)
    exact_curvature_min_lomj = float(exact_curvature_min_lomj)
    exact_curvature_max_lomj = float(exact_curvature_max_lomj)
    exact_curvature_eig_floor_rel = float(exact_curvature_eig_floor_rel)
    exact_curvature_shift_rel = float(exact_curvature_shift_rel)
    direct_predictor_enable = bool(direct_predictor_enable)
    model_seed = int(model_seed)
    data_seed = int(data_seed)
    lm_verbose = bool(lm_verbose)
    iter_info = int(iter_info)
    save_plot = bool(save_plot)

    g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor else "G_Model"
    if plot_path is None:
        plot_path = os.path.join(os.path.dirname(__file__), "Duffing_lagrangian_plot.png")

    if lm_verbose:
        print(f"Using device: {device}")
        print("-" * 60)
        print("Duffing Lagrangian demo")
        print(f"k_true = {k_true}")
        print(f"beta_true = {beta_true}")
        print(f"dt = {dt}")
        print(f"num_segments = {num_segments}")
        print(f"samples = {N_samples}")
        print(f"q_init_scale = {q_init_scale}, v_init_scale = {v_init_scale}")
        print(f"model_seed = {model_seed}")
        print(f"data_seed = {data_seed}")
        print(f"model V = {g_model_name}, scale={model_scale_V}")
        print("Architecture: L = 0.5*v^2 - V(q)")
        print("True potential: V(q) = 0.5*k*q^2 + 0.25*beta*q^4")
        print(
            "Exact Curvature: "
            f"{'enabled' if exact_curvature_enable else 'disabled'}"
        )
        if exact_curvature_enable:
            print(
                f"local manifold warmup={local_manifold_warmup_iters}, "
                f"lm_subspace_min_n={lm_subspace_min_n}, rank={lm_subspace_rank}, "
                f"stable_accepts={exact_curvature_min_stable_accepts}, "
                f"max_batches={exact_curvature_max_batches}"
            )
        print("-" * 60)

    torch.manual_seed(model_seed)
    net_V = nestynet.nets.NestyNet_Model(
        g_model_name,
        Nout_size=1,
        Nx_size=1,
        num_segments=num_segments,
        model_scale=model_scale_V,
        dtype=torch.float64,
        device=device,
    ).to(device)

    pot = SegmentedAdaptor(net_V, segments=torch.arange(num_segments, device=device))
    lag = PotentialOnlyLagrangian(pot, mass_coeff=1.0)
    step = LagrangianStepAdaptor(
        lag,
        dt,
        trainable=True,
        add_kinetic_energy=False,
        reg_M=0.0,
        reg_Hvq=0.0,
    )

    if lm_verbose:
        print(f"V parameters: {pot.num_parameters()}")
        print(f"Total trainable parameters: {step.num_parameters()}")
        print("-" * 60)

    torch.manual_seed(data_seed)
    q0 = (2.0 * torch.rand(N_samples, 1, dtype=torch.float64, device=device) - 1.0) * q_init_scale
    v0 = (2.0 * torch.rand(N_samples, 1, dtype=torch.float64, device=device) - 1.0) * v_init_scale
    z0 = torch.cat((q0, v0), dim=1)
    zT = true_step(z0, k_true, beta_true, dt)
    loader = DataLoader(TensorDataset(z0, zT), batch_size=N_samples, shuffle=False)

    resmods_factory = lambda _: ResidualsModule([step], loader, device)
    cfg = LMConfig(
        verbose=lm_verbose,
        iter_info=iter_info,
        LM_strategy="direct_solve",
        max_iter=max_iter,
        chisq_tol=1e-20,
        max_lam_at_cap_rejects=20,
        direct_predictor_enable=direct_predictor_enable,
        local_manifold_enable=local_manifold_enable,
        local_manifold_warmup_iters=local_manifold_warmup_iters,
        lm_subspace_min_n=lm_subspace_min_n,
        lm_subspace_rank=lm_subspace_rank,
        exact_curvature_enable=exact_curvature_enable,
        exact_curvature_max_batches=exact_curvature_max_batches,
        exact_curvature_min_stable_accepts=exact_curvature_min_stable_accepts,
        exact_curvature_min_lomj=exact_curvature_min_lomj,
        exact_curvature_max_lomj=exact_curvature_max_lomj,
        exact_curvature_eig_floor_rel=exact_curvature_eig_floor_rel,
        exact_curvature_shift_rel=exact_curvature_shift_rel,
    )
    opt = Predictive_LM_Optimizer(step.parameters(), [resmods_factory], cfg=cfg)

    if lm_verbose:
        print("Starting optimization...")
        print("=" * 60)
    exact_assembled_hits = 0
    exact_accepted_hits = 0
    exact_assembled_iters = []
    exact_accepted_iters = []
    exact_eta_corr_assembled = []
    exact_eta_corr_accepted = []
    exact_eta_step_assembled = []
    exact_eta_step_accepted = []
    exact_negative_eig_count_assembled = []
    exact_negative_eig_count_accepted = []
    exact_applied_lift_assembled = []
    exact_applied_lift_accepted = []
    exact_reasons = {}
    last = (None, None)
    halt_epoch = None
    t0 = time.perf_counter()
    for epoch in range(max_iter):
        last = opt.step()
        reason = str(opt.state.get("exact_curvature_last_reason", "n/a"))
        exact_reasons[reason] = 1 + int(exact_reasons.get(reason, 0))
        if bool(opt.state.get("local_subspace_exact_correction_used", False)):
            exact_assembled_hits += 1
            exact_assembled_iters.append(int(epoch))
            eta_corr = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_eta_corr", None))
            eta_step = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_eta_step", None))
            negative_eig_count = _finite_int_or_none(
                opt.state.get("local_subspace_exact_correction_negative_eig_count", None)
            )
            applied_lift = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_lift", None))
            if eta_corr is not None:
                exact_eta_corr_assembled.append(float(eta_corr))
            if eta_step is not None:
                exact_eta_step_assembled.append(float(eta_step))
            if negative_eig_count is not None:
                exact_negative_eig_count_assembled.append(int(negative_eig_count))
            if applied_lift is not None:
                exact_applied_lift_assembled.append(float(applied_lift))
            if bool(opt.state.get("local_subspace_used", False)):
                exact_accepted_hits += 1
                exact_accepted_iters.append(int(epoch))
                if eta_corr is not None:
                    exact_eta_corr_accepted.append(float(eta_corr))
                if eta_step is not None:
                    exact_eta_step_accepted.append(float(eta_step))
                if negative_eig_count is not None:
                    exact_negative_eig_count_accepted.append(int(negative_eig_count))
                if applied_lift is not None:
                    exact_applied_lift_accepted.append(float(applied_lift))
        if opt.state.get("halt", False):
            halt_epoch = int(epoch)
            if lm_verbose:
                print(f"Optimization halted at epoch {epoch}")
            break
    elapsed = time.perf_counter() - t0
    if lm_verbose:
        print("=" * 60)
    if exact_curvature_enable and lm_verbose:
        info = opt.state.get("exact_curvature_last_info", {}) or {}
        print(
            "Exact-curvature summary: "
            f"assembled={exact_assembled_hits}, "
            f"accepted={exact_accepted_hits}, "
            f"local_subspace_success={int(opt.state.get('lm_subspace_success', 0) or 0)}/"
            f"{int(opt.state.get('lm_subspace_attempts', 0) or 0)}, "
            f"last_reason={opt.state.get('exact_curvature_last_reason', 'n/a')}, "
            f"last_provider_hits={info.get('provider_hits', 0)}, "
            f"last_batch_hits={info.get('batch_hits', 0)}"
        )

    with torch.no_grad():
        z_pred_1 = step(z0)
        mse_1 = ((z_pred_1 - zT) ** 2).mean().item()
        if lm_verbose:
            print(f"1-step MSE: {mse_1:.3e}")

        zT_val = true_multi_step(z0, N_steps_val, k_true, beta_true, dt)
        z_pred_val = model_multi_step(step, z0, N_steps_val)
        mse_val = ((z_pred_val - zT_val) ** 2).mean().item()
        if lm_verbose:
            print(f"{N_steps_val}-step MSE: {mse_val:.3e}")

        q_grid = torch.linspace(-q_grid_max, q_grid_max, 401, dtype=torch.float64, device=device).unsqueeze(1)
        V_pred = pot(q_grid).squeeze(-1)
        V_true = duffing_potential(q_grid.squeeze(-1), k_true, beta_true)
        V_mse_abs = ((V_pred - V_true) ** 2).mean().item()
        V_pred_c = V_pred - V_pred.mean()
        V_true_c = V_true - V_true.mean()
        V_mse_centered = ((V_pred_c - V_true_c) ** 2).mean().item()

        pred_energy = duffing_energy(z_pred_val, k_true, beta_true)
        true_energy0 = duffing_energy(z0, k_true, beta_true)
        energy_drift_rms = torch.sqrt(((pred_energy - true_energy0) ** 2).mean()).item()
        if lm_verbose:
            print(f"V(q) MSE (absolute): {V_mse_abs:.3e}")
            print(f"V(q) MSE (centered): {V_mse_centered:.3e}")
            print(f"rollout energy drift RMS: {energy_drift_rms:.3e}")

    plot_saved = False
    if save_plot:
        if plt is None:
            if lm_verbose:
                print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
        else:
            z0_plot = torch.tensor([[0.8 * q_init_scale, 0.0]], dtype=torch.float64, device=device)
            tr_true, tr_pred = rollout(step, z0_plot, plot_steps, k_true, beta_true, dt)

            t = dt * torch.arange(plot_steps + 1, dtype=torch.float64).numpy()
            q_true = tr_true[:, 0].numpy()
            q_pred = tr_pred[:, 0].numpy()
            q_plot = q_grid.squeeze(-1).detach().cpu().numpy()
            V_true_plot = V_true.detach().cpu().numpy()
            V_pred_plot = V_pred.detach().cpu().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
            axes[0].plot(t, q_true, color="#0b3c5d", linewidth=2.2, label="True q(t)")
            axes[0].plot(t, q_pred, color="#e76f51", linestyle="--", linewidth=2.0, label="Predicted q(t)")
            axes[0].set_title("Duffing Rollout")
            axes[0].set_xlabel("time")
            axes[0].set_ylabel("q")
            axes[0].grid(alpha=0.25)
            axes[0].legend()

            axes[1].plot(q_plot, V_true_plot, color="#0b3c5d", linewidth=2.2, label="True V(q)")
            axes[1].plot(q_plot, V_pred_plot, color="#e76f51", linestyle="--", linewidth=2.0, label="Learned V(q)")
            axes[1].set_title("Duffing Potential Recovery")
            axes[1].set_xlabel("q")
            axes[1].set_ylabel("V(q)")
            axes[1].grid(alpha=0.25)
            axes[1].legend()

            fig.suptitle(
                f"Duffing Lagrangian Demo | 1-step MSE={mse_1:.2e}, {N_steps_val}-step MSE={mse_val:.2e}",
                fontsize=11,
            )
            out_dir = os.path.dirname(plot_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(plot_path, dpi=160)
            plot_saved = True
            if lm_verbose:
                print(f"Saved plot: {plot_path}")
            if show_plot:
                plt.show()
            else:
                plt.close(fig)

    info = opt.state.get("exact_curvature_last_info", {}) or {}
    return {
        "k_true": k_true,
        "beta_true": beta_true,
        "dt": dt,
        "num_segments": num_segments,
        "n_samples": N_samples,
        "model_scale_V": model_scale_V,
        "q_init_scale": q_init_scale,
        "v_init_scale": v_init_scale,
        "use_zero_anchor": use_zero_anchor,
        "model_seed": model_seed,
        "data_seed": data_seed,
        "exact_curvature_enable": exact_curvature_enable,
        "elapsed_sec": float(elapsed),
        "halt_epoch": halt_epoch,
        "train_loss": None if last[0] is None else float(last[0]),
        "val_loss": None if last[1] is None else float(last[1]),
        "step1_mse": float(mse_1),
        "multi_step_mse": float(mse_val),
        "multi_step_horizon": int(N_steps_val),
        "V_mse_absolute": float(V_mse_abs),
        "V_mse_centered": float(V_mse_centered),
        "energy_drift_rms": float(energy_drift_rms),
        "exact_assembled_hits": int(exact_assembled_hits),
        "exact_accepted_hits": int(exact_accepted_hits),
        "exact_assembled_iters": [int(x) for x in exact_assembled_iters],
        "exact_accepted_iters": [int(x) for x in exact_accepted_iters],
        "exact_reasons": {str(k): int(v) for k, v in exact_reasons.items()},
        "exact_last_reason": str(opt.state.get("exact_curvature_last_reason", "n/a")),
        "exact_last_provider_hits": int(info.get("provider_hits", 0) or 0),
        "exact_last_batch_hits": int(info.get("batch_hits", 0) or 0),
        "exact_last_local_norm": None if info.get("local_norm", None) is None else float(info.get("local_norm")),
        "exact_last_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_correction_rank_last": int(opt.state.get("local_subspace_exact_correction_rank", 0) or 0),
        "exact_correction_norm_last": (
            None
            if opt.state.get("local_subspace_exact_correction_norm", None) is None
            else float(opt.state.get("local_subspace_exact_correction_norm"))
        ),
        "exact_eta_corr_last_assembled": _last_or_none(exact_eta_corr_assembled),
        "exact_eta_corr_last_accepted": _last_or_none(exact_eta_corr_accepted),
        "exact_eta_corr_max_assembled": _max_or_none(exact_eta_corr_assembled),
        "exact_eta_corr_max_accepted": _max_or_none(exact_eta_corr_accepted),
        "exact_eta_step_last_assembled": _last_or_none(exact_eta_step_assembled),
        "exact_eta_step_last_accepted": _last_or_none(exact_eta_step_accepted),
        "exact_eta_step_max_assembled": _max_or_none(exact_eta_step_assembled),
        "exact_eta_step_max_accepted": _max_or_none(exact_eta_step_accepted),
        "exact_negative_eig_count_last_assembled": _last_or_none(exact_negative_eig_count_assembled),
        "exact_negative_eig_count_last_accepted": _last_or_none(exact_negative_eig_count_accepted),
        "exact_negative_eig_count_max_assembled": _max_or_none(exact_negative_eig_count_assembled),
        "exact_negative_eig_count_max_accepted": _max_or_none(exact_negative_eig_count_accepted),
        "exact_applied_lift_last_assembled": _last_or_none(exact_applied_lift_assembled),
        "exact_applied_lift_last_accepted": _last_or_none(exact_applied_lift_accepted),
        "exact_applied_lift_max_assembled": _max_or_none(exact_applied_lift_assembled),
        "exact_applied_lift_max_accepted": _max_or_none(exact_applied_lift_accepted),
        "lm_subspace_attempts": int(opt.state.get("lm_subspace_attempts", 0) or 0),
        "lm_subspace_success": int(opt.state.get("lm_subspace_success", 0) or 0),
        "lm_strategy_last": opt.state.get("lm_strategy_last", None),
        "plot_saved": bool(plot_saved),
        "plot_path": plot_path,
    }


def main():
    return run_duffing_lagrangian_experiment(
        k_true=float(os.environ.get("DUFFING_K", "1.0")),
        beta_true=float(os.environ.get("DUFFING_BETA", "8.0")),
        dt=float(os.environ.get("DUFFING_DT", "2e-2")),
        N_steps_val=int(os.environ.get("DUFFING_VAL_STEPS", "50")),
        plot_steps=int(os.environ.get("DUFFING_PLOT_STEPS", "300")),
        num_segments=int(os.environ.get("DUFFING_NUM_SEGMENTS", "20")),
        max_iter=int(os.environ.get("DUFFING_MAX_ITER", "32")),
        N_samples=int(os.environ.get("DUFFING_NSAMPLES", "128")),
        model_scale_V=float(os.environ.get("DUFFING_MODEL_SCALE_V", "0.12")),
        q_init_scale=float(os.environ.get("DUFFING_Q_INIT_SCALE", "1.75")),
        v_init_scale=float(os.environ.get("DUFFING_V_INIT_SCALE", "1.25")),
        q_grid_max=float(os.environ.get("DUFFING_Q_GRID_MAX", "2.2")),
        use_zero_anchor=os.environ.get("DUFFING_USE_G_ZERO_ANCHOR", "1") == "1",
        plot_path=os.environ.get(
            "DUFFING_PLOT_PATH",
            os.path.join(os.path.dirname(__file__), "Duffing_lagrangian_plot.png"),
        ),
        show_plot=os.environ.get("DUFFING_SHOW_PLOT", "0") == "1",
        exact_curvature_enable=os.environ.get("DUFFING_EXACT_CURVATURE", "0") == "1",
        local_manifold_enable=os.environ.get("DUFFING_LOCAL_MANIFOLD_ENABLE", "1") == "1",
        local_manifold_warmup_iters=int(os.environ.get("DUFFING_LOCAL_MANIFOLD_WARMUP_ITERS", "0")),
        lm_subspace_min_n=int(os.environ.get("DUFFING_LM_SUBSPACE_MIN_N", "1")),
        lm_subspace_rank=int(os.environ.get("DUFFING_LM_SUBSPACE_RANK", "8")),
        exact_curvature_max_batches=int(os.environ.get("DUFFING_EXACT_CURVATURE_MAX_BATCHES", "1")),
        exact_curvature_min_stable_accepts=int(os.environ.get("DUFFING_EXACT_CURVATURE_MIN_STABLE_ACCEPTS", "0")),
        exact_curvature_min_lomj=float(os.environ.get("DUFFING_EXACT_CURVATURE_MIN_LOMJ", "1e-12")),
        exact_curvature_max_lomj=float(os.environ.get("DUFFING_EXACT_CURVATURE_MAX_LOMJ", "1e12")),
        exact_curvature_eig_floor_rel=float(os.environ.get("DUFFING_EXACT_CURVATURE_EIG_FLOOR_REL", "1e-8")),
        exact_curvature_shift_rel=float(os.environ.get("DUFFING_EXACT_CURVATURE_SHIFT_REL", "1e-8")),
        direct_predictor_enable=os.environ.get("DUFFING_DIRECT_PREDICTOR_ENABLE", "0") == "1",
        model_seed=int(os.environ.get("DUFFING_MODEL_SEED", "2")),
        data_seed=int(os.environ.get("DUFFING_DATA_SEED", "42")),
        lm_verbose=True,
        iter_info=25,
        save_plot=True,
    )


if __name__ == "__main__":
    main()
