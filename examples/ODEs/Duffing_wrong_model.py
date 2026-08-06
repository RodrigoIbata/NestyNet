# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
# ruff: noqa: E402, I001

"""
Wrong-model Duffing benchmark for Exact Curvature.

Teacher dynamics are intentionally dissipative,

    q'' + damping * q' + k * q + beta * q^3 = 0

while the fitted model remains the same conservative Lagrangian form used by
the standard Duffing demo,

    L(q, v) = 0.5 * v^2 - V(q).

This creates an irreducible residual regime where Gauss-Newton's small-residual
approximation is no longer expected to be exact near the optimum.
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
from nestynet.adaptors.dynamics_adaptors import DynamicsStageSequentialAdaptor as DSSA
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

from Duffing_lagrangian import (
    PLOT_IMPORT_ERROR,
    PotentialOnlyLagrangian,
    _finite_float_or_none,
    _finite_int_or_none,
    _last_or_none,
    _max_or_none,
    configure_runtime_caches,
    device,
    duffing_energy,
    duffing_potential,
    plt,
)


torch.set_default_dtype(torch.float64)
configure_runtime_caches()


_EXACT_METRIC_KEYS = (
    "eta_corr",
    "eta_step_guard",
    "eta_step_corr",
    "eta_omega",
    "beta_blind",
    "eta_cross",
    "negative_eig_count",
    "applied_lift",
)


def _empty_exact_metric_bucket():
    return {key: [] for key in _EXACT_METRIC_KEYS}


def _append_exact_metrics(
    bucket,
    *,
    eta_corr,
    eta_step_guard,
    eta_step_corr,
    eta_omega,
    beta_blind,
    eta_cross,
    negative_eig_count,
    applied_lift,
):
    if eta_corr is not None:
        bucket["eta_corr"].append(float(eta_corr))
    if eta_step_guard is not None:
        bucket["eta_step_guard"].append(float(eta_step_guard))
    if eta_step_corr is not None:
        bucket["eta_step_corr"].append(float(eta_step_corr))
    if eta_omega is not None:
        bucket["eta_omega"].append(float(eta_omega))
    if beta_blind is not None:
        bucket["beta_blind"].append(float(beta_blind))
    if eta_cross is not None:
        bucket["eta_cross"].append(float(eta_cross))
    if negative_eig_count is not None:
        bucket["negative_eig_count"].append(int(negative_eig_count))
    if applied_lift is not None:
        bucket["applied_lift"].append(float(applied_lift))


def damped_duffing_acceleration(q, v, k_true, beta_true, damping_true):
    return -(float(k_true) * q + float(beta_true) * q.pow(3) + float(damping_true) * v)


def damped_true_step(z, k_true, beta_true, damping_true, dt):
    q = z[:, 0:1]
    v = z[:, 1:2]
    acc = damped_duffing_acceleration(q, v, k_true, beta_true, damping_true)
    v_n = v + float(dt) * acc
    q_n = q + float(dt) * v_n
    return torch.cat((q_n, v_n), dim=1)


def _duffing_reference_frequency(amplitude, k_true, beta_true):
    stiff = float(k_true) + 0.75 * float(beta_true) * float(amplitude) * float(amplitude)
    return math.sqrt(max(stiff, 1.0e-12))


def _make_duffing_initial_conditions(
    *,
    k_true,
    beta_true,
    amplitude_min,
    amplitude_max,
    amplitude_count,
    phase_count,
    phase_half_shift,
    interior_amplitudes,
    jitter_frac,
    seed,
    dev,
    dtype,
):
    amplitude_count = int(amplitude_count)
    phase_count = int(phase_count)
    if amplitude_count <= 0 or phase_count <= 0:
        raise ValueError("amplitude_count and phase_count must be positive")

    if amplitude_count == 1:
        amplitudes = torch.tensor(
            [0.5 * (float(amplitude_min) + float(amplitude_max))],
            dtype=dtype,
        )
    elif interior_amplitudes:
        step = (float(amplitude_max) - float(amplitude_min)) / float(amplitude_count + 1)
        amplitudes = torch.linspace(
            float(amplitude_min) + step,
            float(amplitude_max) - step,
            amplitude_count,
            dtype=dtype,
        )
    else:
        amplitudes = torch.linspace(float(amplitude_min), float(amplitude_max), amplitude_count, dtype=dtype)

    phase_idx = torch.arange(phase_count, dtype=dtype)
    phase_shift = 0.5 if bool(phase_half_shift) else 0.0
    phases = (2.0 * math.pi / float(phase_count)) * (phase_idx + phase_shift)

    jitter_frac = float(max(0.0, jitter_frac))
    if jitter_frac > 0.0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        if amplitude_count > 1:
            amp_step = float(amplitudes[1] - amplitudes[0])
        else:
            amp_step = max(1.0e-12, float(amplitude_max) - float(amplitude_min))
        amplitudes = amplitudes + (torch.rand(amplitudes.shape, generator=gen, dtype=dtype) - 0.5) * amp_step * jitter_frac
        amplitudes = amplitudes.clamp(float(amplitude_min), float(amplitude_max))
        phase_step = 2.0 * math.pi / float(phase_count)
        phases = phases + (torch.rand(phases.shape, generator=gen, dtype=dtype) - 0.5) * phase_step * jitter_frac

    rows = []
    for amp in amplitudes.tolist():
        omega = _duffing_reference_frequency(amp, k_true, beta_true)
        for phase in phases.tolist():
            q0 = float(amp) * math.cos(float(phase))
            v0 = -float(amp) * float(omega) * math.sin(float(phase))
            rows.append((q0, v0))
    return torch.tensor(rows, dtype=dtype, device=dev)


def _teacher_rollout(z0, n_steps, teacher_step):
    z = z0.clone()
    traj = [z]
    with torch.no_grad():
        for _ in range(int(n_steps)):
            z = teacher_step(z)
            traj.append(z)
    return torch.stack(traj, dim=1)


def _teacher_prefix_targets(z0, n_steps, teacher_step):
    z = z0.clone()
    seq = []
    with torch.no_grad():
        for _ in range(int(n_steps)):
            z = teacher_step(z)
            seq.append(z)
    return torch.stack(seq, dim=1)


def _model_rollout(step_model, z0, n_steps):
    prev_active = getattr(step_model, "_N_active", None)
    if prev_active is not None and hasattr(step_model, "set_active_steps"):
        step_model.set_active_steps(1)
    z = z0.clone()
    traj = [z]
    with torch.no_grad():
        for _ in range(int(n_steps)):
            z = step_model(z)
            traj.append(z)
    if prev_active is not None and hasattr(step_model, "set_active_steps"):
        step_model.set_active_steps(prev_active)
    return torch.stack(traj, dim=1)


def _prefix_residual_mse(model, z0, y_seq):
    with torch.no_grad():
        cache = model.build_cache((z0, y_seq))
        r = model.residuals(cache)
        return float((r * r).mean().item())


def _evaluate_holdout_metrics(
    step_model,
    z_holdout,
    *,
    teacher_step,
    prefix_targets,
    rollout_steps,
    k_true,
    beta_true,
):
    with torch.no_grad():
        z1_true = prefix_targets[:, 0, :]
        z1_pred = _model_rollout(step_model, z_holdout, 1)[:, 1, :]
        step1_mse = ((z1_pred - z1_true) ** 2).mean().item()
        prefix_mse = _prefix_residual_mse(step_model, z_holdout, prefix_targets)

        true_rollout = _teacher_rollout(z_holdout, rollout_steps, teacher_step)
        pred_rollout = _model_rollout(step_model, z_holdout, rollout_steps)
        rollout_mse = ((pred_rollout - true_rollout) ** 2).mean().item()
        denom = max(float(true_rollout.square().mean().item()), 1.0e-30)
        rollout_rel_mse = float(rollout_mse) / denom

        true_energy = duffing_energy(true_rollout, k_true, beta_true)
        pred_energy = duffing_energy(pred_rollout, k_true, beta_true)
        energy_rms = torch.sqrt(((pred_energy - true_energy) ** 2).mean()).item()

    return {
        "holdout_step1_mse": float(step1_mse),
        "holdout_prefix_mse": float(prefix_mse),
        "holdout_rollout_mse": float(rollout_mse),
        "holdout_rollout_rel_mse": float(rollout_rel_mse),
        "holdout_energy_rms": float(energy_rms),
    }


def run_duffing_wrong_model_experiment(
    *,
    k_true=1.0,
    beta_true=20.0,
    damping_true=0.18,
    dt=3.0e-2,
    train_rollout_steps=8,
    holdout_rollout_steps=80,
    rollout_threshold_rel_mse=0.25,
    train_amplitudes=8,
    train_phases=12,
    holdout_amplitudes=6,
    holdout_phases=12,
    amplitude_min=0.35,
    amplitude_max=1.6,
    grid_jitter_frac=0.1,
    num_segments=20,
    max_iter=24,
    model_scale_V=0.12,
    q_grid_max=2.2,
    use_zero_anchor=True,
    plot_path=None,
    show_plot=False,
    exact_curvature_enable=False,
    exact_curvature_apply_correction=True,
    exact_curvature_probe_cols=0,
    local_manifold_enable=True,
    local_manifold_warmup_iters=0,
    lm_subspace_min_n=1,
    lm_subspace_rank=8,
    lm_subspace_random_cols=0,
    lm_subspace_use_secant_global=True,
    lm_subspace_use_secant_top=2,
    lm_subspace_secant_min_mismatch=0.0,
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
    save_plot=False,
):
    k_true = float(k_true)
    beta_true = float(beta_true)
    damping_true = float(damping_true)
    dt = float(dt)
    train_rollout_steps = int(train_rollout_steps)
    holdout_rollout_steps = int(holdout_rollout_steps)
    rollout_threshold_rel_mse = float(rollout_threshold_rel_mse)
    train_amplitudes = int(train_amplitudes)
    train_phases = int(train_phases)
    holdout_amplitudes = int(holdout_amplitudes)
    holdout_phases = int(holdout_phases)
    amplitude_min = float(amplitude_min)
    amplitude_max = float(amplitude_max)
    grid_jitter_frac = float(grid_jitter_frac)
    num_segments = int(num_segments)
    max_iter = int(max_iter)
    model_scale_V = float(model_scale_V)
    q_grid_max = float(q_grid_max)
    use_zero_anchor = bool(use_zero_anchor)
    show_plot = bool(show_plot)
    exact_curvature_enable = bool(exact_curvature_enable)
    exact_curvature_apply_correction = bool(exact_curvature_apply_correction)
    exact_curvature_probe_cols = int(exact_curvature_probe_cols)
    local_manifold_enable = bool(local_manifold_enable)
    local_manifold_warmup_iters = int(local_manifold_warmup_iters)
    lm_subspace_min_n = int(lm_subspace_min_n)
    lm_subspace_rank = int(lm_subspace_rank)
    lm_subspace_random_cols = int(lm_subspace_random_cols)
    lm_subspace_use_secant_global = bool(lm_subspace_use_secant_global)
    lm_subspace_use_secant_top = int(lm_subspace_use_secant_top)
    lm_subspace_secant_min_mismatch = float(lm_subspace_secant_min_mismatch)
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
        plot_path = os.path.join(os.path.dirname(__file__), "Duffing_wrong_model_plot.png")

    if lm_verbose:
        print(f"Using device: {device}")
        print("-" * 60)
        print("Duffing wrong-model benchmark")
        print("Teacher dynamics: damped Duffing")
        print("Fitted model: conservative L(q, v) = 0.5*v^2 - V(q)")
        print(f"k_true = {k_true}")
        print(f"beta_true = {beta_true}")
        print(f"damping_true = {damping_true}")
        print(f"dt = {dt}")
        print(f"train_rollout_steps = {train_rollout_steps}")
        print(f"holdout_rollout_steps = {holdout_rollout_steps}")
        print(f"rollout_threshold_rel_mse = {rollout_threshold_rel_mse}")
        print(f"num_segments = {num_segments}")
        print(f"train grid = {train_amplitudes} amplitudes x {train_phases} phases")
        print(f"holdout grid = {holdout_amplitudes} amplitudes x {holdout_phases} phases")
        print(f"amplitude range = [{amplitude_min}, {amplitude_max}]")
        print(f"model_seed = {model_seed}")
        print(f"data_seed = {data_seed}")
        print(f"model V = {g_model_name}, scale={model_scale_V}")
        print(f"Exact Curvature: {'enabled' if exact_curvature_enable else 'disabled'}")
        if exact_curvature_enable:
            lane_mode = "full_exact" if exact_curvature_apply_correction else "sketch_only"
            print(
                f"lane_mode={lane_mode}, "
                f"local manifold warmup={local_manifold_warmup_iters}, "
                f"lm_subspace_min_n={lm_subspace_min_n}, rank={lm_subspace_rank}, "
                f"random_cols={lm_subspace_random_cols}, "
                f"secant_global={lm_subspace_use_secant_global}, "
                f"exact_sketch_cols={exact_curvature_probe_cols}, "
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
    stages = [
        LagrangianStepAdaptor(
            lag,
            dt,
            trainable=(i == 0),
            add_kinetic_energy=False,
            reg_M=0.0,
            reg_Hvq=0.0,
        )
        for i in range(train_rollout_steps)
    ]
    model = DSSA(*stages, loss_mode="prefix").to(device)
    model.set_loss_mode("prefix")
    model.set_active_steps(train_rollout_steps)

    train_z0 = _make_duffing_initial_conditions(
        k_true=k_true,
        beta_true=beta_true,
        amplitude_min=amplitude_min,
        amplitude_max=amplitude_max,
        amplitude_count=train_amplitudes,
        phase_count=train_phases,
        phase_half_shift=False,
        interior_amplitudes=False,
        jitter_frac=grid_jitter_frac,
        seed=data_seed,
        dev=device,
        dtype=torch.float64,
    )
    holdout_z0 = _make_duffing_initial_conditions(
        k_true=k_true,
        beta_true=beta_true,
        amplitude_min=amplitude_min,
        amplitude_max=amplitude_max,
        amplitude_count=holdout_amplitudes,
        phase_count=holdout_phases,
        phase_half_shift=True,
        interior_amplitudes=True,
        jitter_frac=0.5 * grid_jitter_frac,
        seed=data_seed + 1,
        dev=device,
        dtype=torch.float64,
    )

    teacher_step = lambda z: damped_true_step(z, k_true, beta_true, damping_true, dt)
    train_y_seq = _teacher_prefix_targets(train_z0, train_rollout_steps, teacher_step)
    holdout_y_seq = _teacher_prefix_targets(holdout_z0, train_rollout_steps, teacher_step)
    loader = DataLoader(TensorDataset(train_z0, train_y_seq), batch_size=int(train_z0.shape[0]), shuffle=False)

    resmods_factory = lambda _: ResidualsModule([model], loader, device)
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
        lm_subspace_random_cols=lm_subspace_random_cols,
        lm_subspace_use_secant_global=lm_subspace_use_secant_global,
        lm_subspace_use_secant_top=lm_subspace_use_secant_top,
        lm_subspace_secant_min_mismatch=lm_subspace_secant_min_mismatch,
        exact_curvature_enable=exact_curvature_enable,
        exact_curvature_apply_correction=exact_curvature_apply_correction,
        exact_curvature_probe_cols=exact_curvature_probe_cols,
        exact_curvature_max_batches=exact_curvature_max_batches,
        exact_curvature_min_stable_accepts=exact_curvature_min_stable_accepts,
        exact_curvature_min_lomj=exact_curvature_min_lomj,
        exact_curvature_max_lomj=exact_curvature_max_lomj,
        exact_curvature_eig_floor_rel=exact_curvature_eig_floor_rel,
        exact_curvature_shift_rel=exact_curvature_shift_rel,
    )
    opt = Predictive_LM_Optimizer(model.parameters(), [resmods_factory], cfg=cfg)

    if lm_verbose:
        print("Starting optimization...")
        print("=" * 60)
    exact_assembled_hits = 0
    exact_proposal_selected_hits = 0
    exact_outer_accepted_hits = 0
    exact_assembled_iters = []
    exact_proposal_selected_iters = []
    exact_outer_accepted_iters = []
    exact_metrics_assembled = _empty_exact_metric_bucket()
    exact_metrics_proposal_selected = _empty_exact_metric_bucket()
    exact_metrics_outer_accepted = _empty_exact_metric_bucket()
    exact_reasons = {}
    best_holdout_rollout_rel_mse = None
    best_holdout_iter = None
    best_holdout_rollout_mse = None
    best_holdout_energy_rms = None
    iter_to_rollout_threshold = None
    time_to_rollout_threshold_sec = None
    holdout_metrics = None
    last = (None, None)
    halt_epoch = None
    t0 = time.perf_counter()
    for epoch in range(max_iter):
        naccept_before = int(opt.state.get("naccept", 0) or 0)
        last = opt.step()
        outer_accepted = int(opt.state.get("naccept", 0) or 0) > naccept_before
        reason = str(opt.state.get("exact_curvature_last_reason", "n/a"))
        exact_reasons[reason] = 1 + int(exact_reasons.get(reason, 0))
        if bool(opt.state.get("local_subspace_exact_correction_used", False)):
            exact_assembled_hits += 1
            exact_assembled_iters.append(int(epoch))
            eta_corr = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_eta_corr", None))
            eta_step_guard = _finite_float_or_none(
                opt.state.get("local_subspace_exact_correction_eta_step_guard", None)
            )
            eta_step_corr = _finite_float_or_none(
                opt.state.get("local_subspace_exact_correction_eta_step_corr", None)
            )
            eta_omega = _finite_float_or_none(
                opt.state.get("local_subspace_exact_correction_eta_omega", None)
            )
            beta_blind = _finite_float_or_none(
                opt.state.get("local_subspace_exact_correction_beta_blind", None)
            )
            eta_cross = _finite_float_or_none(
                opt.state.get("local_subspace_exact_correction_eta_cross", None)
            )
            negative_eig_count = _finite_int_or_none(
                opt.state.get("local_subspace_exact_correction_negative_eig_count", None)
            )
            applied_lift = _finite_float_or_none(opt.state.get("local_subspace_exact_correction_lift", None))
            _append_exact_metrics(
                exact_metrics_assembled,
                eta_corr=eta_corr,
                eta_step_guard=eta_step_guard,
                eta_step_corr=eta_step_corr,
                eta_omega=eta_omega,
                beta_blind=beta_blind,
                eta_cross=eta_cross,
                negative_eig_count=negative_eig_count,
                applied_lift=applied_lift,
            )
            if bool(opt.state.get("local_subspace_used", False)):
                exact_proposal_selected_hits += 1
                exact_proposal_selected_iters.append(int(epoch))
                _append_exact_metrics(
                    exact_metrics_proposal_selected,
                    eta_corr=eta_corr,
                    eta_step_guard=eta_step_guard,
                    eta_step_corr=eta_step_corr,
                    eta_omega=eta_omega,
                    beta_blind=beta_blind,
                    eta_cross=eta_cross,
                    negative_eig_count=negative_eig_count,
                    applied_lift=applied_lift,
                )
            if outer_accepted:
                exact_outer_accepted_hits += 1
                exact_outer_accepted_iters.append(int(epoch))
                _append_exact_metrics(
                    exact_metrics_outer_accepted,
                    eta_corr=eta_corr,
                    eta_step_guard=eta_step_guard,
                    eta_step_corr=eta_step_corr,
                    eta_omega=eta_omega,
                    beta_blind=beta_blind,
                    eta_cross=eta_cross,
                    negative_eig_count=negative_eig_count,
                    applied_lift=applied_lift,
                )

        holdout_metrics = _evaluate_holdout_metrics(
            model,
            holdout_z0,
            teacher_step=teacher_step,
            prefix_targets=holdout_y_seq,
            rollout_steps=holdout_rollout_steps,
            k_true=k_true,
            beta_true=beta_true,
        )
        rel_mse = float(holdout_metrics["holdout_rollout_rel_mse"])
        if best_holdout_rollout_rel_mse is None or rel_mse < best_holdout_rollout_rel_mse:
            best_holdout_rollout_rel_mse = rel_mse
            best_holdout_iter = int(epoch)
            best_holdout_rollout_mse = float(holdout_metrics["holdout_rollout_mse"])
            best_holdout_energy_rms = float(holdout_metrics["holdout_energy_rms"])
        if (
            iter_to_rollout_threshold is None
            and rollout_threshold_rel_mse > 0.0
            and rel_mse <= rollout_threshold_rel_mse
        ):
            iter_to_rollout_threshold = int(epoch)
            time_to_rollout_threshold_sec = float(time.perf_counter() - t0)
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
            f"proposal_selected={exact_proposal_selected_hits}, "
            f"outer_accepted={exact_outer_accepted_hits}, "
            f"local_subspace_success={int(opt.state.get('lm_subspace_success', 0) or 0)}/"
            f"{int(opt.state.get('lm_subspace_attempts', 0) or 0)}, "
            f"last_reason={opt.state.get('exact_curvature_last_reason', 'n/a')}, "
            f"last_provider_hits={info.get('provider_hits', 0)}, "
            f"last_batch_hits={info.get('batch_hits', 0)}"
        )

    with torch.no_grad():
        train_roll = _model_rollout(model, train_z0, 1)
        train_pred_1 = train_roll[:, 1, :]
        train_step1_mse = ((train_pred_1 - train_y_seq[:, 0, :]) ** 2).mean().item()
        train_prefix_mse = _prefix_residual_mse(model, train_z0, train_y_seq)
        if holdout_metrics is None:
            holdout_metrics = _evaluate_holdout_metrics(
                model,
                holdout_z0,
                teacher_step=teacher_step,
                prefix_targets=holdout_y_seq,
                rollout_steps=holdout_rollout_steps,
                k_true=k_true,
                beta_true=beta_true,
            )
        holdout_step1_mse = float(holdout_metrics["holdout_step1_mse"])
        holdout_prefix_mse = float(holdout_metrics["holdout_prefix_mse"])
        holdout_rollout_mse = float(holdout_metrics["holdout_rollout_mse"])
        holdout_rollout_rel_mse = float(holdout_metrics["holdout_rollout_rel_mse"])
        holdout_energy_rms = float(holdout_metrics["holdout_energy_rms"])

        q_grid = torch.linspace(-q_grid_max, q_grid_max, 401, dtype=torch.float64, device=device).unsqueeze(1)
        V_pred = pot(q_grid).squeeze(-1)
        V_true = duffing_potential(q_grid.squeeze(-1), k_true, beta_true)
        V_mse_abs = ((V_pred - V_true) ** 2).mean().item()
        V_pred_c = V_pred - V_pred.mean()
        V_true_c = V_true - V_true.mean()
        V_mse_centered = ((V_pred_c - V_true_c) ** 2).mean().item()

    steps_run = int((halt_epoch + 1) if halt_epoch is not None else max_iter)
    accepted_total = int(opt.state.get("naccept", 0) or 0)
    accepted_fraction = float(accepted_total) / max(1, steps_run)
    accepted_linear_total = int(opt.state.get("naccept_lin", 0) or 0)
    accepted_linear_fraction = float(accepted_linear_total) / max(1, steps_run)

    plot_saved = False
    if save_plot:
        if plt is None:
            if lm_verbose:
                print(f"Plot skipped: matplotlib unavailable ({PLOT_IMPORT_ERROR})")
        else:
            z0_plot = holdout_z0[:1]
            tr_true = _teacher_rollout(z0_plot, holdout_rollout_steps, teacher_step)
            tr_pred = _model_rollout(model, z0_plot, holdout_rollout_steps)
            t = dt * torch.arange(holdout_rollout_steps + 1, dtype=torch.float64).numpy()
            q_true = tr_true[0, :, 0].detach().cpu().numpy()
            q_pred = tr_pred[0, :, 0].detach().cpu().numpy()
            q_plot = q_grid.squeeze(-1).detach().cpu().numpy()
            V_true_plot = V_true.detach().cpu().numpy()
            V_pred_plot = V_pred.detach().cpu().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
            axes[0].plot(t, q_true, color="#0b3c5d", linewidth=2.2, label="Teacher q(t)")
            axes[0].plot(t, q_pred, color="#e76f51", linestyle="--", linewidth=2.0, label="Conservative fit q(t)")
            axes[0].set_title("Wrong-Model Holdout Rollout")
            axes[0].set_xlabel("time")
            axes[0].set_ylabel("q")
            axes[0].grid(alpha=0.25)
            axes[0].legend()

            axes[1].plot(q_plot, V_true_plot, color="#0b3c5d", linewidth=2.2, label="True conservative V(q)")
            axes[1].plot(q_plot, V_pred_plot, color="#e76f51", linestyle="--", linewidth=2.0, label="Learned V(q)")
            axes[1].set_title("Potential Recovery Under Model Mismatch")
            axes[1].set_xlabel("q")
            axes[1].set_ylabel("V(q)")
            axes[1].grid(alpha=0.25)
            axes[1].legend()

            fig.suptitle(
                "Wrong-Model Duffing | "
                f"rollout rel-MSE={holdout_rollout_rel_mse:.2e}, "
                f"energy RMS={holdout_energy_rms:.2e}",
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
    exact_lane_mode = (
        "full_exact"
        if exact_curvature_enable and exact_curvature_apply_correction
        else ("sketch_only" if exact_curvature_enable else "baseline")
    )
    return {
        "teacher_mode": "damped_duffing",
        "model_mode": "conservative_lagrangian_duffing_dssa_prefix",
        "k_true": k_true,
        "beta_true": beta_true,
        "damping_true": damping_true,
        "dt": dt,
        "train_rollout_steps": int(train_rollout_steps),
        "num_segments": num_segments,
        "model_scale_V": model_scale_V,
        "q_grid_max": q_grid_max,
        "train_amplitudes": train_amplitudes,
        "train_phases": train_phases,
        "holdout_amplitudes": holdout_amplitudes,
        "holdout_phases": holdout_phases,
        "amplitude_min": amplitude_min,
        "amplitude_max": amplitude_max,
        "train_n_samples": int(train_z0.shape[0]),
        "holdout_n_samples": int(holdout_z0.shape[0]),
        "holdout_rollout_steps": int(holdout_rollout_steps),
        "rollout_threshold_rel_mse": float(rollout_threshold_rel_mse),
        "use_zero_anchor": use_zero_anchor,
        "model_seed": model_seed,
        "data_seed": data_seed,
        "exact_curvature_enable": exact_curvature_enable,
        "exact_curvature_apply_correction": exact_curvature_apply_correction,
        "exact_lane_mode": exact_lane_mode,
        "elapsed_sec": float(elapsed),
        "halt_epoch": halt_epoch,
        "steps_run": int(steps_run),
        "accepted_total": int(accepted_total),
        "accepted_fraction": float(accepted_fraction),
        "accepted_linear_total": int(accepted_linear_total),
        "accepted_linear_fraction": float(accepted_linear_fraction),
        "train_loss": None if last[0] is None else float(last[0]),
        "val_loss": None if last[1] is None else float(last[1]),
        "train_step1_mse": float(train_step1_mse),
        "train_prefix_mse": float(train_prefix_mse),
        "holdout_step1_mse": float(holdout_step1_mse),
        "holdout_prefix_mse": float(holdout_prefix_mse),
        "holdout_rollout_mse": float(holdout_rollout_mse),
        "holdout_rollout_rel_mse": float(holdout_rollout_rel_mse),
        "holdout_energy_rms": float(holdout_energy_rms),
        "best_holdout_rollout_mse": None if best_holdout_rollout_mse is None else float(best_holdout_rollout_mse),
        "best_holdout_rollout_rel_mse": (
            None if best_holdout_rollout_rel_mse is None else float(best_holdout_rollout_rel_mse)
        ),
        "best_holdout_energy_rms": None if best_holdout_energy_rms is None else float(best_holdout_energy_rms),
        "best_holdout_iter": None if best_holdout_iter is None else int(best_holdout_iter),
        "iter_to_rollout_threshold": None if iter_to_rollout_threshold is None else int(iter_to_rollout_threshold),
        "time_to_rollout_threshold_sec": (
            None if time_to_rollout_threshold_sec is None else float(time_to_rollout_threshold_sec)
        ),
        "rollout_threshold_hit": bool(iter_to_rollout_threshold is not None),
        "V_mse_absolute": float(V_mse_abs),
        "V_mse_centered": float(V_mse_centered),
        "exact_assembled_hits": int(exact_assembled_hits),
        "exact_proposal_selected_hits": int(exact_proposal_selected_hits),
        "exact_outer_accepted_hits": int(exact_outer_accepted_hits),
        "exact_assembled_iters": [int(x) for x in exact_assembled_iters],
        "exact_proposal_selected_iters": [int(x) for x in exact_proposal_selected_iters],
        "exact_outer_accepted_iters": [int(x) for x in exact_outer_accepted_iters],
        "exact_reasons": {str(k): int(v) for k, v in exact_reasons.items()},
        "exact_last_reason": str(opt.state.get("exact_curvature_last_reason", "n/a")),
        "exact_last_provider_hits": int(info.get("provider_hits", 0) or 0),
        "exact_last_batch_hits": int(info.get("batch_hits", 0) or 0),
        "exact_last_local_norm": None if info.get("local_norm", None) is None else float(info.get("local_norm")),
        "exact_last_basis_source": info.get("basis_source", None),
        "exact_response_rank_last": int(info.get("response_rank", 0) or 0),
        "exact_last_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_correction_rank_last": int(opt.state.get("local_subspace_exact_correction_rank", 0) or 0),
        "exact_correction_norm_last": (
            None
            if opt.state.get("local_subspace_exact_correction_norm", None) is None
            else float(opt.state.get("local_subspace_exact_correction_norm"))
        ),
        "exact_eta_corr_last_assembled": _last_or_none(exact_metrics_assembled["eta_corr"]),
        "exact_eta_corr_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["eta_corr"]),
        "exact_eta_corr_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["eta_corr"]),
        "exact_eta_corr_max_assembled": _max_or_none(exact_metrics_assembled["eta_corr"]),
        "exact_eta_corr_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["eta_corr"]),
        "exact_eta_corr_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["eta_corr"]),
        "exact_eta_step_guard_last_assembled": _last_or_none(exact_metrics_assembled["eta_step_guard"]),
        "exact_eta_step_guard_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["eta_step_guard"]),
        "exact_eta_step_guard_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["eta_step_guard"]),
        "exact_eta_step_guard_max_assembled": _max_or_none(exact_metrics_assembled["eta_step_guard"]),
        "exact_eta_step_guard_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["eta_step_guard"]),
        "exact_eta_step_guard_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["eta_step_guard"]),
        "exact_eta_step_corr_last_assembled": _last_or_none(exact_metrics_assembled["eta_step_corr"]),
        "exact_eta_step_corr_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_step_corr_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["eta_step_corr"]),
        "exact_eta_step_corr_max_assembled": _max_or_none(exact_metrics_assembled["eta_step_corr"]),
        "exact_eta_step_corr_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_step_corr_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["eta_step_corr"]),
        "exact_eta_omega_last_assembled": _last_or_none(exact_metrics_assembled["eta_omega"]),
        "exact_eta_omega_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["eta_omega"]),
        "exact_eta_omega_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["eta_omega"]),
        "exact_eta_omega_max_assembled": _max_or_none(exact_metrics_assembled["eta_omega"]),
        "exact_eta_omega_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["eta_omega"]),
        "exact_eta_omega_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["eta_omega"]),
        "exact_beta_blind_last_assembled": _last_or_none(exact_metrics_assembled["beta_blind"]),
        "exact_beta_blind_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["beta_blind"]),
        "exact_beta_blind_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["beta_blind"]),
        "exact_beta_blind_max_assembled": _max_or_none(exact_metrics_assembled["beta_blind"]),
        "exact_beta_blind_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["beta_blind"]),
        "exact_beta_blind_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["beta_blind"]),
        "exact_eta_cross_last_assembled": _last_or_none(exact_metrics_assembled["eta_cross"]),
        "exact_eta_cross_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["eta_cross"]),
        "exact_eta_cross_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["eta_cross"]),
        "exact_eta_cross_max_assembled": _max_or_none(exact_metrics_assembled["eta_cross"]),
        "exact_eta_cross_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["eta_cross"]),
        "exact_eta_cross_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["eta_cross"]),
        "exact_eta_step_last_assembled": _last_or_none(exact_metrics_assembled["eta_step_corr"]),
        "exact_eta_step_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_step_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["eta_step_corr"]),
        "exact_eta_step_max_assembled": _max_or_none(exact_metrics_assembled["eta_step_corr"]),
        "exact_eta_step_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_step_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["eta_step_corr"]),
        "exact_negative_eig_count_last_assembled": _last_or_none(exact_metrics_assembled["negative_eig_count"]),
        "exact_negative_eig_count_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["negative_eig_count"]),
        "exact_negative_eig_count_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["negative_eig_count"]),
        "exact_negative_eig_count_max_assembled": _max_or_none(exact_metrics_assembled["negative_eig_count"]),
        "exact_negative_eig_count_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["negative_eig_count"]),
        "exact_negative_eig_count_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["negative_eig_count"]),
        "exact_applied_lift_last_assembled": _last_or_none(exact_metrics_assembled["applied_lift"]),
        "exact_applied_lift_last_proposal_selected": _last_or_none(exact_metrics_proposal_selected["applied_lift"]),
        "exact_applied_lift_last_outer_accepted": _last_or_none(exact_metrics_outer_accepted["applied_lift"]),
        "exact_applied_lift_max_assembled": _max_or_none(exact_metrics_assembled["applied_lift"]),
        "exact_applied_lift_max_proposal_selected": _max_or_none(exact_metrics_proposal_selected["applied_lift"]),
        "exact_applied_lift_max_outer_accepted": _max_or_none(exact_metrics_outer_accepted["applied_lift"]),
        "exact_accepted_hits": int(exact_proposal_selected_hits),
        "exact_accepted_iters": [int(x) for x in exact_proposal_selected_iters],
        "exact_eta_corr_last_accepted": _last_or_none(exact_metrics_proposal_selected["eta_corr"]),
        "exact_eta_corr_max_accepted": _max_or_none(exact_metrics_proposal_selected["eta_corr"]),
        "exact_eta_step_guard_last_accepted": _last_or_none(exact_metrics_proposal_selected["eta_step_guard"]),
        "exact_eta_step_guard_max_accepted": _max_or_none(exact_metrics_proposal_selected["eta_step_guard"]),
        "exact_eta_step_corr_last_accepted": _last_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_step_corr_max_accepted": _max_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_omega_last_accepted": _last_or_none(exact_metrics_proposal_selected["eta_omega"]),
        "exact_eta_omega_max_accepted": _max_or_none(exact_metrics_proposal_selected["eta_omega"]),
        "exact_beta_blind_last_accepted": _last_or_none(exact_metrics_proposal_selected["beta_blind"]),
        "exact_beta_blind_max_accepted": _max_or_none(exact_metrics_proposal_selected["beta_blind"]),
        "exact_eta_cross_last_accepted": _last_or_none(exact_metrics_proposal_selected["eta_cross"]),
        "exact_eta_cross_max_accepted": _max_or_none(exact_metrics_proposal_selected["eta_cross"]),
        "exact_eta_step_last_accepted": _last_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_eta_step_max_accepted": _max_or_none(exact_metrics_proposal_selected["eta_step_corr"]),
        "exact_negative_eig_count_last_accepted": _last_or_none(exact_metrics_proposal_selected["negative_eig_count"]),
        "exact_negative_eig_count_max_accepted": _max_or_none(exact_metrics_proposal_selected["negative_eig_count"]),
        "exact_applied_lift_last_accepted": _last_or_none(exact_metrics_proposal_selected["applied_lift"]),
        "exact_applied_lift_max_accepted": _max_or_none(exact_metrics_proposal_selected["applied_lift"]),
        "lm_subspace_attempts": int(opt.state.get("lm_subspace_attempts", 0) or 0),
        "lm_subspace_success": int(opt.state.get("lm_subspace_success", 0) or 0),
        "lm_strategy_last": opt.state.get("lm_strategy_last", None),
        "plot_saved": bool(plot_saved),
        "plot_path": plot_path,
    }


def probe_duffing_wrong_model_exact_blindness(
    *,
    k_true=1.0,
    beta_true=20.0,
    damping_true=0.18,
    dt=3.0e-2,
    train_rollout_steps=8,
    train_amplitudes=8,
    train_phases=12,
    amplitude_min=0.35,
    amplitude_max=1.6,
    grid_jitter_frac=0.1,
    num_segments=20,
    max_iter=24,
    model_scale_V=0.12,
    use_zero_anchor=True,
    exact_curvature_probe_cols=2,
    local_manifold_warmup_iters=0,
    lm_subspace_min_n=1,
    lm_subspace_rank=8,
    lm_subspace_random_cols=0,
    lm_subspace_use_secant_global=True,
    lm_subspace_use_secant_top=2,
    lm_subspace_secant_min_mismatch=0.0,
    exact_curvature_max_batches=1,
    exact_curvature_min_stable_accepts=0,
    exact_curvature_min_lomj=1e-12,
    exact_curvature_max_lomj=1e12,
    exact_curvature_eig_floor_rel=1e-8,
    exact_curvature_shift_rel=1e-8,
    model_seed=2,
    data_seed=42,
    freeze_on_reason="ready",
    freeze_require_provider_hit=True,
):
    from nestynet.optimizer.gauss_newton_ops import ScaledJTJ, _assemble_reduced_exact_correction_columns

    k_true = float(k_true)
    beta_true = float(beta_true)
    damping_true = float(damping_true)
    dt = float(dt)
    train_rollout_steps = int(train_rollout_steps)
    train_amplitudes = int(train_amplitudes)
    train_phases = int(train_phases)
    amplitude_min = float(amplitude_min)
    amplitude_max = float(amplitude_max)
    grid_jitter_frac = float(grid_jitter_frac)
    num_segments = int(num_segments)
    max_iter = int(max_iter)
    model_scale_V = float(model_scale_V)
    use_zero_anchor = bool(use_zero_anchor)
    exact_curvature_probe_cols = max(1, int(exact_curvature_probe_cols))
    local_manifold_warmup_iters = int(local_manifold_warmup_iters)
    lm_subspace_min_n = int(lm_subspace_min_n)
    lm_subspace_rank = int(lm_subspace_rank)
    lm_subspace_random_cols = int(lm_subspace_random_cols)
    lm_subspace_use_secant_global = bool(lm_subspace_use_secant_global)
    lm_subspace_use_secant_top = int(lm_subspace_use_secant_top)
    lm_subspace_secant_min_mismatch = float(lm_subspace_secant_min_mismatch)
    exact_curvature_max_batches = int(exact_curvature_max_batches)
    exact_curvature_min_stable_accepts = int(exact_curvature_min_stable_accepts)
    exact_curvature_min_lomj = float(exact_curvature_min_lomj)
    exact_curvature_max_lomj = float(exact_curvature_max_lomj)
    exact_curvature_eig_floor_rel = float(exact_curvature_eig_floor_rel)
    exact_curvature_shift_rel = float(exact_curvature_shift_rel)
    model_seed = int(model_seed)
    data_seed = int(data_seed)
    freeze_on_reason = str(freeze_on_reason or "ready")
    freeze_require_provider_hit = bool(freeze_require_provider_hit)

    g_model_name = "G_Model_ZeroAtOrigin" if use_zero_anchor else "G_Model"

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
    stages = [
        LagrangianStepAdaptor(
            lag,
            dt,
            trainable=(i == 0),
            add_kinetic_energy=False,
            reg_M=0.0,
            reg_Hvq=0.0,
        )
        for i in range(train_rollout_steps)
    ]
    model = DSSA(*stages, loss_mode="prefix").to(device)
    model.set_loss_mode("prefix")
    model.set_active_steps(train_rollout_steps)

    train_z0 = _make_duffing_initial_conditions(
        k_true=k_true,
        beta_true=beta_true,
        amplitude_min=amplitude_min,
        amplitude_max=amplitude_max,
        amplitude_count=train_amplitudes,
        phase_count=train_phases,
        phase_half_shift=False,
        interior_amplitudes=False,
        jitter_frac=grid_jitter_frac,
        seed=data_seed,
        dev=device,
        dtype=torch.float64,
    )
    teacher_step = lambda z: damped_true_step(z, k_true, beta_true, damping_true, dt)
    train_y_seq = _teacher_prefix_targets(train_z0, train_rollout_steps, teacher_step)
    loader = DataLoader(TensorDataset(train_z0, train_y_seq), batch_size=int(train_z0.shape[0]), shuffle=False)
    resmods_factory = lambda _: ResidualsModule([model], loader, device)

    cfg = LMConfig(
        verbose=False,
        iter_info=1000000,
        LM_strategy="direct_solve",
        max_iter=max_iter,
        chisq_tol=1e-20,
        max_lam_at_cap_rejects=20,
        direct_predictor_enable=False,
        local_manifold_enable=True,
        local_manifold_warmup_iters=local_manifold_warmup_iters,
        lm_subspace_min_n=lm_subspace_min_n,
        lm_subspace_rank=lm_subspace_rank,
        lm_subspace_random_cols=lm_subspace_random_cols,
        lm_subspace_use_secant_global=lm_subspace_use_secant_global,
        lm_subspace_use_secant_top=lm_subspace_use_secant_top,
        lm_subspace_secant_min_mismatch=lm_subspace_secant_min_mismatch,
        exact_curvature_enable=True,
        exact_curvature_probe_cols=exact_curvature_probe_cols,
        exact_curvature_max_batches=exact_curvature_max_batches,
        exact_curvature_min_stable_accepts=exact_curvature_min_stable_accepts,
        exact_curvature_min_lomj=exact_curvature_min_lomj,
        exact_curvature_max_lomj=exact_curvature_max_lomj,
        exact_curvature_eig_floor_rel=exact_curvature_eig_floor_rel,
        exact_curvature_shift_rel=exact_curvature_shift_rel,
    )
    opt = Predictive_LM_Optimizer(model.parameters(), [resmods_factory], cfg=cfg)

    freeze_epoch = None
    freeze_reason = None
    freeze_info = None
    for epoch in range(max_iter):
        opt.step()
        info = dict(opt.state.get("exact_curvature_last_info", {}) or {})
        reason = str(opt.state.get("exact_curvature_last_reason", "n/a"))
        provider_hits = int(info.get("provider_hits", 0) or 0)
        reason_match = (freeze_on_reason == "*") or (reason == freeze_on_reason)
        provider_match = (not freeze_require_provider_hit) or (provider_hits > 0)
        if reason_match and provider_match:
            freeze_epoch = int(epoch)
            freeze_reason = reason
            freeze_info = info
            break

    if freeze_epoch is None:
        freeze_epoch = max(0, int(max_iter) - 1)
        freeze_reason = str(opt.state.get("exact_curvature_last_reason", "n/a"))
        freeze_info = dict(opt.state.get("exact_curvature_last_info", {}) or {})

    g_scaled = opt.state.get("_last_g_scaled", None)
    S_diag = opt.state.get("_last_S_diag", None)
    amap_union = opt.state.get("last_bucket_amap", None)
    Aop_unscaled = opt.state.get("_Aop_unscaled_sum", None)
    p_linearization = opt.state.get("_p_linearization", None)
    if not torch.is_tensor(g_scaled):
        return {
            "status": "missing_g_scaled",
            "freeze_epoch": int(freeze_epoch),
            "freeze_reason": freeze_reason,
            "freeze_info": freeze_info,
        }
    if not torch.is_tensor(amap_union):
        return {
            "status": "missing_union_map",
            "freeze_epoch": int(freeze_epoch),
            "freeze_reason": freeze_reason,
            "freeze_info": freeze_info,
        }
    if Aop_unscaled is None:
        return {
            "status": "missing_unscaled_operator",
            "freeze_epoch": int(freeze_epoch),
            "freeze_reason": freeze_reason,
            "freeze_info": freeze_info,
        }
    if not torch.is_tensor(p_linearization):
        return {
            "status": "missing_linearization_params",
            "freeze_epoch": int(freeze_epoch),
            "freeze_reason": freeze_reason,
            "freeze_info": freeze_info,
        }

    n = int(g_scaled.numel())
    S_used = S_diag if torch.is_tensor(S_diag) and int(S_diag.numel()) == n else None
    Aop_scaled = Aop_unscaled if S_used is None else ScaledJTJ(Aop_unscaled, S=S_used)

    p_current = opt._flat_params().detach().clone()
    iter_current = int(opt.state.get("iter", 0) or 0)
    iter_linearization = int(opt.state.get("_p_linearization_iter", freeze_epoch) or freeze_epoch)
    probe_cols_saved = int(getattr(opt, "exact_curvature_probe_cols", 0) or 0)
    live_probe_basis = opt.state.get("exact_curvature_live_probe_basis", None)
    live_probe_EZ = opt.state.get("exact_curvature_live_probe_EZ", None)
    live_probe_info = dict(opt.state.get("exact_curvature_live_probe_info", {}) or {})
    live_probe_iter = opt.state.get("exact_curvature_live_probe_iter", None)
    basis_meta_replay = None
    probe_basis = None
    probe_EZ = None
    probe_info = {}
    try:
        opt._copy_into_params(opt.params, p_linearization)
        opt.state["iter"] = int(iter_linearization)
        opt.exact_curvature_probe_cols = int(exact_curvature_probe_cols)
        _Z_aug, basis_meta_replay = opt._build_local_subspace_basis(
            g_scaled=g_scaled,
            S_diag=S_used,
            amap_union=amap_union,
        )
        opt.exact_curvature_probe_cols = 0
        Z0, basis_meta = opt._build_local_subspace_basis(
            g_scaled=g_scaled,
            S_diag=S_used,
            amap_union=amap_union,
        )
        probe_basis = opt._exact_curvature_probe_basis(
            n=n,
            r_probe=min(
                exact_curvature_probe_cols,
                max(1, int(getattr(opt, "lm_subspace_rank", exact_curvature_probe_cols) or exact_curvature_probe_cols)),
            ),
            dtype=g_scaled.dtype,
            device=g_scaled.device,
        )
        if torch.is_tensor(probe_basis):
            probe_EZ, probe_info = _assemble_reduced_exact_correction_columns(
                opt,
                probe_basis,
                union_amap=amap_union,
                S_diag_local=S_used,
                max_batches=exact_curvature_max_batches,
            )
    finally:
        opt.exact_curvature_probe_cols = probe_cols_saved
        opt.state["iter"] = int(iter_current)
        opt._copy_into_params(opt.params, p_current)
    if not torch.is_tensor(probe_basis):
        return {
            "status": "missing_probe_basis",
            "freeze_epoch": int(freeze_epoch),
            "freeze_reason": freeze_reason,
            "freeze_info": freeze_info,
        }
    if not torch.is_tensor(probe_EZ):
        return {
            "status": str(probe_info.get("reason", "no_probe_signal")),
            "freeze_epoch": int(freeze_epoch),
            "freeze_reason": freeze_reason,
            "freeze_info": freeze_info,
            "probe_info": dict(probe_info or {}),
        }

    A0Omega = opt._linop_matmat(Aop_scaled, probe_basis)
    probe_norm = float(probe_EZ.norm().item()) if probe_EZ.numel() else 0.0
    A0_norm = float(A0Omega.norm().item()) if A0Omega.numel() else 0.0
    eta_omega = probe_norm / max(A0_norm, float(getattr(opt, "vtiny", 1e-16)))

    beta_blind = None
    if torch.is_tensor(Z0) and int(Z0.numel()) and probe_norm > 0.0:
        proj = Z0 @ (Z0.T @ probe_EZ)
        beta_blind = float((probe_EZ - proj).norm().item()) / max(probe_norm, float(getattr(opt, "vtiny", 1e-16)))
    replay_probe_EZ = None if basis_meta_replay is None else basis_meta_replay.get("probe_exact_EZ", None)
    replay_probe_basis = None if basis_meta_replay is None else basis_meta_replay.get("probe_basis", None)

    return {
        "status": "ok",
        "freeze_epoch": int(freeze_epoch),
        "freeze_reason": freeze_reason,
        "freeze_info": dict(freeze_info or {}),
        "eta_omega": float(eta_omega),
        "beta_blind": None if beta_blind is None else float(beta_blind),
        "probe_norm": float(probe_norm),
        "A0_probe_norm": float(A0_norm),
        "probe_cols": int(probe_basis.shape[1]),
        "probe_provider_hits": int(probe_info.get("provider_hits", 0) or 0),
        "probe_batch_hits": int(probe_info.get("batch_hits", 0) or 0),
        "probe_local_norm": None if probe_info.get("local_norm", None) is None else float(probe_info.get("local_norm")),
        "live_probe_iter": None if live_probe_iter is None else int(live_probe_iter),
        "live_probe_norm": None if not torch.is_tensor(live_probe_EZ) else float(live_probe_EZ.norm().item()),
        "live_probe_provider_hits": int(live_probe_info.get("provider_hits", 0) or 0),
        "live_probe_batch_hits": int(live_probe_info.get("batch_hits", 0) or 0),
        "live_probe_local_norm": None
        if live_probe_info.get("local_norm", None) is None
        else float(live_probe_info.get("local_norm")),
        "live_probe_basis_matches_direct": (
            None
            if (not torch.is_tensor(live_probe_basis))
            else bool(torch.allclose(live_probe_basis, probe_basis, atol=1e-12, rtol=1e-10))
        ),
        "live_probe_ez_matches_direct": (
            None
            if ((not torch.is_tensor(live_probe_EZ)) or (not torch.is_tensor(probe_EZ)))
            else bool(torch.allclose(live_probe_EZ, probe_EZ, atol=1e-12, rtol=1e-10))
        ),
        "replay_basis_source": None if basis_meta_replay is None else basis_meta_replay.get("basis_source", None),
        "replay_response_rank": int(0 if basis_meta_replay is None else basis_meta_replay.get("response_rank", 0) or 0),
        "replay_beta_blind": None if basis_meta_replay is None else basis_meta_replay.get("beta_blind", None),
        "replay_probe_norm": (
            None
            if not torch.is_tensor(replay_probe_EZ)
            else float(replay_probe_EZ.norm().item())
        ),
        "replay_probe_basis_matches_direct": (
            None
            if (not torch.is_tensor(replay_probe_basis))
            else bool(torch.allclose(replay_probe_basis, probe_basis, atol=1e-12, rtol=1e-10))
        ),
        "replay_probe_ez_matches_direct": (
            None
            if ((not torch.is_tensor(replay_probe_EZ)) or (not torch.is_tensor(probe_EZ)))
            else bool(torch.allclose(replay_probe_EZ, probe_EZ, atol=1e-12, rtol=1e-10))
        ),
        "heuristic_rank": int(0 if Z0 is None else Z0.shape[1]),
        "heuristic_basis_source": None if basis_meta is None else basis_meta.get("basis_source", None),
        "lm_strategy_last": opt.state.get("lm_strategy_last", None),
        "local_subspace_used": bool(opt.state.get("local_subspace_used", False)),
        "exact_correction_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_correction_norm_last": (
            None
            if opt.state.get("local_subspace_exact_correction_norm", None) is None
            else float(opt.state.get("local_subspace_exact_correction_norm"))
        ),
        "secant_pairs": int(opt.state.get("exact_curvature_secant_pairs", 0) or 0),
        "lam_over_medJ_alg": None
        if opt.state.get("lam_over_medJ_alg", None) is None
        else float(opt.state.get("lam_over_medJ_alg")),
        "linearization_iter": int(iter_linearization),
        "model_seed": int(model_seed),
        "data_seed": int(data_seed),
        "num_segments": int(num_segments),
        "damping_true": float(damping_true),
        "train_rollout_steps": int(train_rollout_steps),
    }


def main():
    return run_duffing_wrong_model_experiment(
        k_true=float(os.environ.get("DUFFING_WRONG_MODEL_K", "1.0")),
        beta_true=float(os.environ.get("DUFFING_WRONG_MODEL_BETA", "20.0")),
        damping_true=float(os.environ.get("DUFFING_WRONG_MODEL_DAMPING", "0.18")),
        dt=float(os.environ.get("DUFFING_WRONG_MODEL_DT", "0.03")),
        train_rollout_steps=int(os.environ.get("DUFFING_WRONG_MODEL_TRAIN_ROLLOUT_STEPS", "8")),
        holdout_rollout_steps=int(os.environ.get("DUFFING_WRONG_MODEL_HOLDOUT_ROLLOUT_STEPS", "80")),
        rollout_threshold_rel_mse=float(os.environ.get("DUFFING_WRONG_MODEL_ROLLOUT_THRESHOLD_REL_MSE", "0.25")),
        train_amplitudes=int(os.environ.get("DUFFING_WRONG_MODEL_TRAIN_AMPLITUDES", "8")),
        train_phases=int(os.environ.get("DUFFING_WRONG_MODEL_TRAIN_PHASES", "12")),
        holdout_amplitudes=int(os.environ.get("DUFFING_WRONG_MODEL_HOLDOUT_AMPLITUDES", "6")),
        holdout_phases=int(os.environ.get("DUFFING_WRONG_MODEL_HOLDOUT_PHASES", "12")),
        amplitude_min=float(os.environ.get("DUFFING_WRONG_MODEL_AMPLITUDE_MIN", "0.35")),
        amplitude_max=float(os.environ.get("DUFFING_WRONG_MODEL_AMPLITUDE_MAX", "1.6")),
        grid_jitter_frac=float(os.environ.get("DUFFING_WRONG_MODEL_GRID_JITTER_FRAC", "0.1")),
        num_segments=int(os.environ.get("DUFFING_WRONG_MODEL_NUM_SEGMENTS", "20")),
        max_iter=int(os.environ.get("DUFFING_WRONG_MODEL_MAX_ITER", "24")),
        model_scale_V=float(os.environ.get("DUFFING_WRONG_MODEL_MODEL_SCALE_V", "0.12")),
        q_grid_max=float(os.environ.get("DUFFING_WRONG_MODEL_Q_GRID_MAX", "2.2")),
        use_zero_anchor=os.environ.get("DUFFING_WRONG_MODEL_USE_G_ZERO_ANCHOR", "1") == "1",
        plot_path=os.environ.get(
            "DUFFING_WRONG_MODEL_PLOT_PATH",
            os.path.join(os.path.dirname(__file__), "Duffing_wrong_model_plot.png"),
        ),
        show_plot=os.environ.get("DUFFING_WRONG_MODEL_SHOW_PLOT", "0") == "1",
        exact_curvature_enable=os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE", "0") == "1",
        exact_curvature_apply_correction=os.environ.get(
            "DUFFING_WRONG_MODEL_EXACT_CURVATURE_APPLY_CORRECTION", "1"
        ) == "1",
        exact_curvature_probe_cols=int(os.environ.get("DUFFING_WRONG_MODEL_EXACT_PROBE_COLS", "0")),
        local_manifold_enable=os.environ.get("DUFFING_WRONG_MODEL_LOCAL_MANIFOLD_ENABLE", "1") == "1",
        local_manifold_warmup_iters=int(os.environ.get("DUFFING_WRONG_MODEL_LOCAL_MANIFOLD_WARMUP_ITERS", "0")),
        lm_subspace_min_n=int(os.environ.get("DUFFING_WRONG_MODEL_LM_SUBSPACE_MIN_N", "1")),
        lm_subspace_rank=int(os.environ.get("DUFFING_WRONG_MODEL_LM_SUBSPACE_RANK", "8")),
        lm_subspace_random_cols=int(os.environ.get("DUFFING_WRONG_MODEL_LM_SUBSPACE_RANDOM_COLS", "0")),
        lm_subspace_use_secant_global=os.environ.get("DUFFING_WRONG_MODEL_LM_SUBSPACE_USE_SECANT_GLOBAL", "1") == "1",
        lm_subspace_use_secant_top=int(os.environ.get("DUFFING_WRONG_MODEL_LM_SUBSPACE_SECANT_TOP_K", "2")),
        lm_subspace_secant_min_mismatch=float(
            os.environ.get("DUFFING_WRONG_MODEL_LM_SUBSPACE_SECANT_MIN_MISMATCH", "0.0")
        ),
        exact_curvature_max_batches=int(os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE_MAX_BATCHES", "1")),
        exact_curvature_min_stable_accepts=int(
            os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE_MIN_STABLE_ACCEPTS", "0")
        ),
        exact_curvature_min_lomj=float(os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE_MIN_LOMJ", "1e-12")),
        exact_curvature_max_lomj=float(os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE_MAX_LOMJ", "1e12")),
        exact_curvature_eig_floor_rel=float(
            os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE_EIG_FLOOR_REL", "1e-8")
        ),
        exact_curvature_shift_rel=float(os.environ.get("DUFFING_WRONG_MODEL_EXACT_CURVATURE_SHIFT_REL", "1e-8")),
        direct_predictor_enable=os.environ.get("DUFFING_WRONG_MODEL_DIRECT_PREDICTOR_ENABLE", "0") == "1",
        model_seed=int(os.environ.get("DUFFING_WRONG_MODEL_MODEL_SEED", "2")),
        data_seed=int(os.environ.get("DUFFING_WRONG_MODEL_DATA_SEED", "42")),
        lm_verbose=True,
        iter_info=int(os.environ.get("DUFFING_WRONG_MODEL_ITER_INFO", "25")),
        save_plot=os.environ.get("DUFFING_WRONG_MODEL_SAVE_PLOT", "1") == "1",
    )


if __name__ == "__main__":
    main()
