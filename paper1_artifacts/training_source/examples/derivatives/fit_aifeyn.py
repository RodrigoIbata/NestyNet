# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fit one AI Feynman problem with the dual-layer NestyNet Paper-I model.

The physical architecture uses the same dual-stage construction demonstrated
by ``examples/fitting/fit_dual.py``, with the Paper I segment count declared
below. LM sees the native dual model through NestyNet's transformed-target
adaptor, preserving the declared fitting-coordinate contract without a Paper
III code dependency. The validation-best physical model is saved for the
derivative metric builders.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import nestynet  # noqa: E402
from nestynet.default_setup import dtype, initialize_environment, np_dtype  # noqa: E402
from scripts.paper1_source_identity import (  # noqa: E402
    build_training_source_identity,
    validate_training_source_identity,
)

DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results" / "nestynet_models"
DEFAULT_DYNAMIC_RANGE_THRESHOLD = 4.0
DEFAULT_ASINH_LOSS_CONCENTRATION_FRACTION = 0.01
DEFAULT_ASINH_LOSS_CONCENTRATION_THRESHOLD = 0.50
DEFAULT_ASINH_PROBE_EPOCHS = 300
DEFAULT_LOSS_TARGET_MAD = 1.0e-7
DEFAULT_LOSS_ACCEPTABLE_MAD = 1.0e-3
DEFAULT_EPOCHS = 2500
DEFAULT_EPOCHS_MIN = 1000
DEFAULT_EPOCHS_AWFUL_CHECK = 300
DEFAULT_AWFUL_THRESHOLD = 10.0
DEFAULT_SEED = 1234
DEFAULT_SPLIT_POLICY = "contiguous"
DEFAULT_NUM_SEGMENTS = 20
DEFAULT_EVIDENCE_DECAY_START = 800
DEFAULT_EVIDENCE_DECAY_END = 900


def infer_fit_link_candidate(
    y_data,
    *,
    dynamic_range_threshold: float = DEFAULT_DYNAMIC_RANGE_THRESHOLD,
    loss_concentration_fraction: float = DEFAULT_ASINH_LOSS_CONCENTRATION_FRACTION,
    loss_concentration_threshold: float = DEFAULT_ASINH_LOSS_CONCENTRATION_THRESHOLD,
) -> Dict[str, Any]:
    """Propose asinh when a small training subset dominates identity MSE."""
    values = np.asarray(y_data, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Target data must be non-empty and finite")
    fraction = float(loss_concentration_fraction)
    threshold = float(loss_concentration_threshold)
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(
            "loss_concentration_fraction must be finite and in (0, 1], "
            f"got {loss_concentration_fraction}"
        )
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "loss_concentration_threshold must be finite and in [0, 1], "
            f"got {loss_concentration_threshold}"
        )

    absolute = np.abs(values)
    nonzero = absolute[absolute > 0.0]
    if nonzero.size == 0 or float(absolute.max()) == 0.0:
        log_dynamic_range = 0.0
        robust_log_dynamic_range = 0.0
    else:
        log_dynamic_range = float(np.log10(float(absolute.max())) - np.log10(float(nonzero.min())))
        q_low, q_high = np.quantile(nonzero, [0.005, 0.995])
        robust_log_dynamic_range = (
            float(np.log10(float(q_high)) - np.log10(float(q_low)))
            if float(q_low) > 0.0
            else math.inf
        )

    top_count = max(1, int(math.ceil(fraction * values.size)))
    max_absolute = float(absolute.max())
    if max_absolute <= 0.0:
        top_squared_y_fraction = 0.0
    else:
        # Scaling before squaring avoids overflow without changing the share.
        scaled_energy = np.square(absolute / max_absolute)
        energy_total = float(scaled_energy.sum())
        split_at = int(scaled_energy.size - top_count)
        top_energy = float(np.partition(scaled_energy, split_at)[split_at:].sum())
        top_squared_y_fraction = top_energy / energy_total if energy_total > 0.0 else 0.0

    median_absolute = float(np.median(absolute))
    asinh_scale = median_absolute if median_absolute > 1.0e-30 else 1.0
    loss_concentrated = bool(top_squared_y_fraction >= threshold)
    return {
        "log_dynamic_range": log_dynamic_range,
        "robust_log_dynamic_range_q005_q995": robust_log_dynamic_range,
        "dynamic_range_threshold": float(dynamic_range_threshold),
        "dynamic_range_candidate": bool(log_dynamic_range > float(dynamic_range_threshold)),
        "loss_concentration_fraction": fraction,
        "loss_concentration_threshold": threshold,
        "loss_concentration_top_count": top_count,
        "top_squared_y_fraction": top_squared_y_fraction,
        "asinh_candidate": loss_concentrated,
        "asinh_candidate_reason": (
            "identity_mse_loss_concentrated"
            if loss_concentrated
            else "identity_mse_not_loss_concentrated"
        ),
        "asinh_scale": asinh_scale,
        "asinh_scale_source": "training_split_median_abs_y",
    }


def _clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _complete_state_dict(
    state_dict: Dict[str, torch.Tensor],
    template: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Restore entries omitted while LM has a parameter block deactivated."""
    complete = {
        key: state_dict.get(key, template_value).detach().cpu().clone()
        for key, template_value in template.items()
    }
    for key, value in state_dict.items():
        if key not in complete:
            complete[key] = value.detach().cpu().clone()
    return complete


def _resolve_device(name: str) -> torch.device:
    requested = str(name).strip().lower()
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {name}")
    return device


def _build_dataloaders(
    filepath: Path,
    *,
    batch_size: int,
    ndata_train: int,
    ndata_val: int,
    nxvars: int,
    split_policy: str,
    split_seed: int,
):
    common = dict(
        filepath=str(filepath),
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=int(ndata_train),
        ndata_select_val=int(ndata_val),
        Nxvars=int(nxvars),
        np_dtype=np_dtype,
        split_policy=str(split_policy),
        split_seed=int(split_seed),
    )
    dataset_train = nestynet.dataloader.PhysDataset(mode="train", **common)
    dataset_val = nestynet.dataloader.PhysDataset(mode="validation", **common)
    train_loader = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=False,
    )
    return dataset_train, dataset_val, train_loader, val_loader


def _make_lm_optimizer(
    adaptor: torch.nn.Module,
    train_loader,
    val_loader,
    *,
    device: torch.device,
    lm_strategy: str,
    chisq_tol: float,
    iter_info: Optional[int],
    evidence_cfg=None,
):
    def residual_factory(dataloader):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[adaptor],
                dataloader=dataloader,
                device=device,
            )

        return factory

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy=str(lm_strategy),
        iter_info=iter_info,
        chisq_tol=float(chisq_tol),
        # Project-wide overrides used by every SR Stage-A LM fit.
        lbfgs_escape_enable=True,
        lbfgs_warm_enable=True,
        direct_predictor_enable=True,
        local_manifold_enable=True,
    )
    return nestynet.optimizer.Predictive_LM_Optimizer(
        list(adaptor.parameters()),
        [residual_factory(train_loader)],
        residual_module_factories_val=[residual_factory(val_loader)],
        cfg=cfg,
        evidence_cfg=evidence_cfg,
    )


def _make_stagea_evidence_config(
    *,
    enabled: bool,
    decay_start: int = DEFAULT_EVIDENCE_DECAY_START,
    decay_end: int = DEFAULT_EVIDENCE_DECAY_END,
    chisq_tol: float = 1.0e-10,
):
    """Build the prior-only evidence configuration used by current SR Stage A."""
    if not enabled:
        return None
    if int(decay_start) < 0 or int(decay_end) < int(decay_start):
        raise ValueError(
            f"Evidence decay must satisfy 0 <= start <= end, got {decay_start}, {decay_end}"
        )
    cfg = nestynet.optimizer.EvidenceConfig(
        enabled=True,
        objective_normalization="data_mean",
        patch_include_mean=False,
        patch_include_slope=False,
        patch_include_quad=False,
        lambda_patch=0.0,
        lambda_mean=0.0,
        lambda_slope=0.0,
        lambda_quad=0.0,
        segment_alpha_init=1.0,
        prior_rel_scale=0.25,
        prior_abs_scale=1.0e-3,
        prior_decay_start_iter=int(decay_start),
        prior_decay_end_iter=int(decay_end),
        prior_decay_shape="cosine",
        prior_decay_final_scale=0.0,
        prior_anchor_mode="canonical",
        log_every_accepted=0,
        update_alpha_every_accepted=0,
        allow_linear_refinement=True,
        allow_geodesic_acceleration=False,
    )
    # These SR loop hints are intentionally attached to EvidenceConfig rather
    # than implemented in the optimizer core.  Predictive LM consults the halt
    # flag; the local loop below consults the metric gate.
    cfg.sr_gate_metrics_until_prior_decay = True
    cfg.sr_prior_cutoff_tol = max(1.0e-8, float(chisq_tol))
    cfg.sr_suppress_pre_decay_convergence_halt = True
    cfg.sr_prior_decay_duration = int(decay_end) - int(decay_start)
    return cfg


def _evidence_metrics_ready(lm_optimizer) -> bool:
    cfg = getattr(lm_optimizer, "evidence_cfg", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return True
    controller = getattr(lm_optimizer, "evidence_controller", None)
    if controller is None or not hasattr(controller, "prior_decay_enabled"):
        return True
    try:
        if not bool(controller.prior_decay_enabled()):
            return True
        return bool(controller.prior_decay_complete())
    except Exception:
        return True


def _validation_fresh_after_step(lm_optimizer) -> bool:
    """Match Stage A's validation cadence rather than reusing a stale value."""
    state = getattr(lm_optimizer, "state", {}) or {}
    if bool(state.get("halt", False)):
        return True
    iter_check = max(1, int(getattr(lm_optimizer, "iter_check", 100)))
    iteration_after_step = int(state.get("iter", 0))
    iteration_evaluated = iteration_after_step - 1
    return bool(
        iteration_evaluated == 0
        or (iteration_evaluated > 0 and iteration_evaluated % iter_check == 0)
    )


def _halt_is_lam_max_rejects(lm_optimizer) -> bool:
    state = getattr(lm_optimizer, "state", {}) or {}
    cap_rejects = int(state.get("lam_at_cap_rejects", 0) or 0)
    max_cap_rejects = int(getattr(lm_optimizer, "max_lam_at_cap_rejects", 0) or 0)
    if max_cap_rejects <= 0 or cap_rejects < max_cap_rejects:
        return False
    lam = float(state.get("lam", 0.0) or 0.0)
    lam_max = float(getattr(lm_optimizer, "lam_max", math.inf))
    return bool(math.isfinite(lam) and lam >= (1.0 - 1.0e-12) * lam_max)


def _target_median_mad(
    dataloader,
    *,
    fit_y_link: Optional[str],
    fit_y_link_scale: float,
) -> Tuple[float, float]:
    """Return Stage-A's training-split median and MAD in residual space."""
    targets = []
    for batch in dataloader:
        y = batch[1].detach().reshape(-1).cpu()
        if fit_y_link == "asinh":
            y = torch.asinh(y / float(fit_y_link_scale))
        targets.append(y)
    if not targets:
        raise ValueError("Cannot calculate target loss scale from an empty dataloader")
    values = torch.cat(targets)
    median = torch.median(values)
    mad = torch.median(torch.abs(values - median))
    return float(median), float(mad)


def _make_fit_adaptor(
    base_adaptor: torch.nn.Module,
    *,
    nyvars: int,
    fit_y_link: Optional[str],
    fit_y_link_scale: float,
) -> torch.nn.Module:
    """Build the native optimizer view for identity or scaled-asinh residuals."""
    if int(nyvars) != 1:
        raise ValueError("The Paper I derivative suite requires one output")
    if fit_y_link not in {None, "asinh"}:
        raise ValueError(f"Unsupported fit_y_link: {fit_y_link!r}")
    scale = float(fit_y_link_scale)
    if fit_y_link == "asinh" and (not math.isfinite(scale) or scale <= 0.0):
        raise ValueError(f"asinh fit-link scale must be positive, got {scale}")
    if fit_y_link is None:
        provider = nestynet.adaptors.IdentityTransformAdaptor(base_adaptor)
    else:
        provider = nestynet.adaptors.AsinhTransformAdaptor(base_adaptor, tau=scale)
    provider.fit_y_link = fit_y_link
    provider.fit_y_link_scale = scale
    return provider


def _evaluate_fit_mse(
    model: torch.nn.Module,
    dataloader,
    *,
    device: torch.device,
    fit_y_link: Optional[str],
    fit_y_link_scale: float,
    preserve_rng: bool = False,
) -> float:
    """Evaluate predictions and targets in one explicitly selected coordinate."""
    if fit_y_link not in {None, "asinh"}:
        raise ValueError(f"Unsupported fit_y_link: {fit_y_link!r}")
    scale = float(fit_y_link_scale)
    if fit_y_link == "asinh" and (not math.isfinite(scale) or scale <= 0.0):
        raise ValueError(f"asinh fit-link scale must be positive, got {scale}")
    cpu_rng_state = torch.random.get_rng_state() if preserve_rng else None
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if preserve_rng and torch.cuda.is_available() else None
    )
    squared_error = 0.0
    count = 0
    model.eval()
    try:
        with torch.no_grad():
            for batch in dataloader:
                x, y = batch[0].to(device), batch[1].to(device)
                prediction = model(x)
                if fit_y_link == "asinh":
                    prediction = torch.asinh(prediction / scale)
                    y = torch.asinh(y / scale)
                difference = prediction - y
                squared_error += float(torch.sum(difference * difference).cpu())
                count += int(difference.numel())
    finally:
        if cpu_rng_state is not None:
            torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
    return squared_error / count if count else math.inf


def _evaluate_y_mse(
    model: torch.nn.Module,
    dataloader,
    *,
    device: torch.device,
    preserve_rng: bool = False,
) -> float:
    """Evaluate a fitted branch in the original physical target coordinate."""
    return _evaluate_fit_mse(
        model,
        dataloader,
        device=device,
        fit_y_link=None,
        fit_y_link_scale=1.0,
        preserve_rng=preserve_rng,
    )


def _validation_asinh_scale(
    dataloader,
    *,
    fit_y_link_scale: float,
    quantile: float = 0.90,
) -> float:
    values = [batch[1].detach().reshape(-1).cpu() for batch in dataloader]
    if not values:
        return math.nan
    y = torch.cat(values)
    denominator = float(fit_y_link_scale) ** 2 + y * y
    return float(torch.quantile(denominator, float(quantile)))


def _build_dual_model(
    *,
    nxvars: int,
    nyvars: int,
    num_segments: int,
    model_scale: float,
    device: torch.device,
):
    nout_mid = int(nxvars) + 2
    model1 = (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            nout_mid,
            int(nxvars),
            int(num_segments),
            float(model_scale),
            dtype,
            device,
            seg_width=1,
        )
        .to(device)
        .to(dtype)
    )
    model2 = (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            int(nyvars),
            nout_mid,
            int(num_segments),
            float(model_scale),
            dtype,
            device,
        )
        .to(device)
        .to(dtype)
    )
    segments = torch.arange(int(num_segments), device=device)
    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=segments,
        block_size_target=None,
        shuffle_parameters=False,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=segments,
        block_size_target=None,
        shuffle_parameters=False,
    )
    base_adaptor = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    return model1, model2, base_adaptor, nout_mid


def _build_single_model(
    *,
    nxvars: int,
    nyvars: int,
    num_segments: int,
    model_scale: float,
    device: torch.device,
):
    """Construct the single-layer candidate used by the Stage-A build path."""
    model = (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            int(nyvars),
            int(nxvars),
            int(num_segments),
            float(model_scale),
            dtype,
            device,
        )
        .to(device)
        .to(dtype)
    )
    adaptor = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(int(num_segments), device=device),
        block_size_target=None,
        shuffle_parameters=False,
    )
    return model, adaptor


def _consume_stagea_identity_prebuilds(
    *,
    nxvars: int,
    nyvars: int,
    num_segments: int,
    model_scale: float,
    device: torch.device,
) -> None:
    """Mirror the two sizing builds made before SR fits its identity model.

    ``run_separability_for_transform`` first builds a single-layer baseline,
    then constructs a dual-layer model to estimate its size, and only then
    constructs the dual-layer trial that is trained.  All three constructions
    draw neural weights from the global Torch generator.  Reproducing those
    two discarded builds is therefore part of reproducing a Stage-A reference
    fit; resetting the seed immediately before the trained model selects a
    different optimizer basin.
    """
    _build_single_model(
        nxvars=int(nxvars),
        nyvars=int(nyvars),
        num_segments=int(num_segments),
        model_scale=float(model_scale),
        device=device,
    )
    _build_dual_model(
        nxvars=int(nxvars),
        nyvars=int(nyvars),
        num_segments=int(num_segments),
        model_scale=float(model_scale),
        device=device,
    )


def _asinh_probe_is_promising(
    *,
    probe_best_val_loss: float,
    identity_asinh_val_loss: float,
) -> bool:
    """Require the probe to beat identity in their common asinh coordinate."""
    probe_loss = float(probe_best_val_loss)
    identity_loss = float(identity_asinh_val_loss)
    return bool(
        math.isfinite(probe_loss)
        and (not math.isfinite(identity_loss) or probe_loss < identity_loss)
    )


def _effective_asinh_probe_epoch(
    *,
    configured_probe_epochs: int,
    epochs_min: int,
    evidence: bool,
    evidence_decay_end: int,
) -> int:
    """Delay rescue rejection until the branch has received its minimum fit."""
    probe_epoch = max(int(configured_probe_epochs), int(epochs_min))
    if evidence:
        probe_epoch = max(probe_epoch, int(evidence_decay_end))
    return probe_epoch


def _train_branch(
    *,
    branch_name: str,
    fit_y_link: Optional[str],
    fit_y_link_scale: float,
    comparison_asinh_scale: float,
    nxvars: int,
    nyvars: int,
    num_segments: int,
    model_scale: float,
    seed: int,
    reset_environment: bool,
    consume_stagea_prebuilds: bool,
    train_loader,
    val_loader,
    device: torch.device,
    lm_strategy: str,
    chisq_tol: float,
    iter_info: Optional[int],
    epochs: int,
    epochs_min: int,
    epochs_awful_check: int,
    awful_threshold: float,
    val_patience: int,
    canonical_init: bool,
    evidence: bool,
    evidence_decay_start: int,
    evidence_decay_end: int,
    loss_target_stop: bool,
    stop_loss_target: Optional[float],
    probe_epoch: Optional[int],
    probe_val_loss_reference: Optional[float],
    time_max: Optional[float],
    verbose: bool,
) -> Dict[str, Any]:
    """Fit one identity or scaled-asinh branch on the active RNG stream."""
    if reset_environment:
        initialize_environment(seed=int(seed))
    # Stage A computes the transformed-target MAD before constructing the
    # model.  Even an unshuffled DataLoader advances Torch's global generator
    # when its iterator is created, so the ordering is material to the exact
    # neural initialization that follows.
    target_median, target_mad = _target_median_mad(
        train_loader,
        fit_y_link=fit_y_link,
        fit_y_link_scale=float(fit_y_link_scale),
    )
    loss_mad_scale = target_mad * target_mad if target_mad > 0.0 else 1.0
    branch_loss_target = float(DEFAULT_LOSS_TARGET_MAD * loss_mad_scale)
    effective_stop_loss_target = (
        branch_loss_target if stop_loss_target is None else float(stop_loss_target)
    )
    if consume_stagea_prebuilds:
        _consume_stagea_identity_prebuilds(
            nxvars=int(nxvars),
            nyvars=int(nyvars),
            num_segments=int(num_segments),
            model_scale=float(model_scale),
            device=device,
        )
    model1, model2, base_adaptor, nout_mid = _build_dual_model(
        nxvars=int(nxvars),
        nyvars=int(nyvars),
        num_segments=int(num_segments),
        model_scale=float(model_scale),
        device=device,
    )
    model1_state_template = _clone_state_dict(model1)
    model2_state_template = _clone_state_dict(model2)
    fit_adaptor = _make_fit_adaptor(
        base_adaptor,
        nyvars=int(nyvars),
        fit_y_link=fit_y_link,
        fit_y_link_scale=float(fit_y_link_scale),
    )
    evidence_cfg = _make_stagea_evidence_config(
        enabled=bool(evidence),
        decay_start=int(evidence_decay_start),
        decay_end=int(evidence_decay_end),
        chisq_tol=float(chisq_tol),
    )
    lm_optimizer = _make_lm_optimizer(
        fit_adaptor,
        train_loader,
        val_loader,
        device=device,
        lm_strategy=str(lm_strategy),
        chisq_tol=float(chisq_tol),
        iter_info=iter_info if verbose else None,
        evidence_cfg=evidence_cfg,
    )
    canonical_info = None
    if canonical_init:
        if verbose:
            print("[canonical_init] initialising pure NN model before LM.")
        canonical_info = nestynet.training_utils.canonical_initialize_model(
            base_adaptor,
            lm_optimizer,
            dataloader=train_loader,
            device=device,
            config={
                "canonical_init_affine_first": True,
                "canonical_init_ridge": 1.0e-6,
                "canonical_init_bias_mode": "quantile",
                "canonical_init_orthogonalize": True,
            },
        )
    if verbose:
        link_description = "identity" if fit_y_link is None else f"asinh(y/{fit_y_link_scale:.8g})"
        print(f"\nFitting {branch_name} branch: residual link={link_description}")
        print(
            f"Training target MAD={target_mad:.6e}; loss decision scale MAD^2={loss_mad_scale:.6e}"
        )
        print(
            "Stage-A controls: "
            f"canonical_init={bool(canonical_init)}, evidence={bool(evidence)}, "
            f"minimum steps={int(epochs_min)}, "
            f"loss-target stop={bool(loss_target_stop)}, "
            f"stop target={effective_stop_loss_target:.6e}"
        )
        if probe_epoch is not None and probe_val_loss_reference is not None:
            print(
                "Asinh probe: "
                f"decision step={int(probe_epoch)}, "
                f"identity common-coordinate val={float(probe_val_loss_reference):.6e}"
            )

    start = time.monotonic()
    train_losses = []
    val_losses = []
    best_epoch = -1
    best_train_loss = math.inf
    best_val_loss = math.inf
    best_model1_state = None
    best_model2_state = None
    steps_without_val_improvement = 0
    halt_reason = "epoch_budget"
    pending_optimizer_halt_reason: Optional[str] = None
    awful_checked = False
    probe_checked = False
    probe_promising: Optional[bool] = None
    probe_best_val_loss: Optional[float] = None

    for epoch in range(int(epochs) + 1):
        loss_obj, loss_val_obj = lm_optimizer.step()
        metrics = lm_optimizer.latest_loss_metrics()
        train_metric = metrics.get("train_data_mean_loss")
        val_metric = metrics.get("val_data_mean_loss")
        train_loss = float(loss_obj if train_metric is None else train_metric)
        val_loss = float(loss_val_obj if val_metric is None else val_metric)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_fresh = _validation_fresh_after_step(lm_optimizer)
        if val_fresh and math.isfinite(val_loss) and val_loss < best_val_loss:
            steps_without_val_improvement = 0
            best_epoch = int(epoch)
            best_train_loss = train_loss
            best_val_loss = val_loss
            best_model1_state = _complete_state_dict(
                _clone_state_dict(model1), model1_state_template
            )
            best_model2_state = _complete_state_dict(
                _clone_state_dict(model2), model2_state_template
            )
        elif val_fresh:
            steps_without_val_improvement += max(1, int(getattr(lm_optimizer, "iter_check", 100)))

        metrics_ready = _evidence_metrics_ready(lm_optimizer)
        halt_now = bool(lm_optimizer.state.get("halt", False))
        if halt_now and not metrics_ready and not _halt_is_lam_max_rejects(lm_optimizer):
            # Stage A does not allow a numerical halt to freeze a model while
            # the temporary segment prior is still active.
            lm_optimizer.state["halt"] = False
            halt_now = False
        if halt_now:
            halt_reason = pending_optimizer_halt_reason or "lm_halt"
            break
        if (
            probe_epoch is not None
            and probe_val_loss_reference is not None
            and not probe_checked
            and val_fresh
            and int(epoch) >= int(probe_epoch)
        ):
            probe_checked = True
            probe_best_val_loss = float(best_val_loss)
            probe_promising = _asinh_probe_is_promising(
                probe_best_val_loss=probe_best_val_loss,
                identity_asinh_val_loss=float(probe_val_loss_reference),
            )
            if verbose:
                outcome = "continue" if probe_promising else "stop"
                print(
                    "Asinh probe decision: "
                    f"best val={probe_best_val_loss:.6e}, "
                    f"identity common-coordinate val={float(probe_val_loss_reference):.6e}; "
                    f"{outcome}"
                )
            if not probe_promising:
                halt_reason = "asinh_probe_not_promising"
                break
        if (
            bool(loss_target_stop)
            and metrics_ready
            and int(epoch) > int(epochs_min)
            and math.isfinite(train_loss)
            and train_loss < effective_stop_loss_target
        ):
            # Let Predictive LM perform its final fresh validation evaluation
            # on the next call, but preserve the external reason instead of
            # reporting that deliberate stop as a generic optimizer halt.
            halt_reason = "loss_target"
            pending_optimizer_halt_reason = "loss_target"
            lm_optimizer.state["halt"] = True
        if (
            val_fresh
            and metrics_ready
            and int(val_patience) > 0
            and steps_without_val_improvement >= int(val_patience)
        ):
            halt_reason = "validation_patience"
            break
        if (
            val_fresh
            and metrics_ready
            and probe_epoch is None
            and not awful_checked
            and int(epoch) >= int(epochs_awful_check)
        ):
            awful_checked = True
            if best_val_loss > float(awful_threshold):
                halt_reason = "awful_fit"
                break
        if time_max is not None and (time.monotonic() - start) >= float(time_max):
            halt_reason = "time_limit"
            break

    final_model1_state = _complete_state_dict(_clone_state_dict(model1), model1_state_template)
    final_model2_state = _complete_state_dict(_clone_state_dict(model2), model2_state_template)
    final_epoch = len(train_losses) - 1
    final_train_loss = train_losses[-1]
    final_val_loss = val_losses[-1]
    if best_model1_state is None or best_model2_state is None:
        best_epoch = final_epoch
        best_train_loss = final_train_loss
        best_val_loss = final_val_loss
        best_model1_state = final_model1_state
        best_model2_state = final_model2_state

    # Predictive LM may attach compatibility aliases (for example ``c_fit``)
    # to the state dict while a parameter block is active.  The canonical
    # model tensors are all present; ignore only those optimizer-side aliases
    # when restoring the validation-best state for physical-space scoring.
    model1.load_state_dict(best_model1_state, strict=False)
    model2.load_state_dict(best_model2_state, strict=False)
    # These are standalone-runner audits, not part of the SR fit path.  Keep
    # them from changing the RNG stream used to initialize a subsequent asinh
    # rescue branch.
    raw_train_y_mse = _evaluate_y_mse(base_adaptor, train_loader, device=device, preserve_rng=True)
    raw_val_y_mse = _evaluate_y_mse(base_adaptor, val_loader, device=device, preserve_rng=True)
    comparison_asinh_val_mse = _evaluate_fit_mse(
        base_adaptor,
        val_loader,
        device=device,
        fit_y_link="asinh",
        fit_y_link_scale=float(comparison_asinh_scale),
        preserve_rng=True,
    )
    elapsed = time.monotonic() - start
    return {
        "name": str(branch_name),
        "fit_y_link": fit_y_link,
        "fit_y_link_scale": float(fit_y_link_scale),
        "target_median_fit_space": float(target_median),
        "target_mad_fit_space": float(target_mad),
        "loss_mad_scale": float(loss_mad_scale),
        "loss_target": branch_loss_target,
        "stop_loss_target": effective_stop_loss_target,
        "loss_target_stop": bool(loss_target_stop),
        "loss_acceptable": float(DEFAULT_LOSS_ACCEPTABLE_MAD * loss_mad_scale),
        "model1_state_dict": best_model1_state,
        "model2_state_dict": best_model2_state,
        "final_model1_state_dict": final_model1_state,
        "final_model2_state_dict": final_model2_state,
        "best_train_loss": float(best_train_loss),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "final_train_loss": float(final_train_loss),
        "final_val_loss": float(final_val_loss),
        "final_epoch": int(final_epoch),
        "halt_reason": halt_reason,
        "steps_without_val_improvement": int(steps_without_val_improvement),
        "raw_train_y_mse": float(raw_train_y_mse),
        "raw_val_y_mse": float(raw_val_y_mse),
        "comparison_asinh_scale": float(comparison_asinh_scale),
        "comparison_asinh_val_mse": float(comparison_asinh_val_mse),
        "probe_epoch": None if probe_epoch is None else int(probe_epoch),
        "probe_val_loss_reference": (
            None if probe_val_loss_reference is None else float(probe_val_loss_reference)
        ),
        "probe_checked": bool(probe_checked),
        "probe_promising": probe_promising,
        "probe_best_val_loss": probe_best_val_loss,
        "walltime_seconds": float(elapsed),
        "reset_environment": bool(reset_environment),
        "consumed_stagea_prebuilds": bool(consume_stagea_prebuilds),
        "canonical_init": bool(canonical_init),
        "canonical_init_info": canonical_info,
        "evidence": bool(evidence),
        "evidence_decay_start": int(evidence_decay_start),
        "evidence_decay_end": int(evidence_decay_end),
        "train_history": {"train_loss": train_losses, "val_loss": val_losses},
        "Nout_mid": int(nout_mid),
        "total_parameters": int(sum(p.numel() for p in base_adaptor.parameters())),
    }


def _select_auto_branch(
    identity: Dict[str, Any],
    asinh: Dict[str, Any],
    *,
    val_loader,
) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """Choose a high-range fit-link using common-coordinate validation losses."""
    identity_reached_target = bool(
        float(identity["best_val_loss"]) <= float(identity["loss_target"])
    )
    identity_awful_fit = bool(str(identity.get("halt_reason", "")) == "awful_fit")
    identity_target_good = bool(identity_reached_target and not identity_awful_fit)
    identity_acceptable = bool(
        float(identity["best_val_loss"]) < float(identity["loss_acceptable"])
    )
    identity_asinh_val_mse = float(identity["comparison_asinh_val_mse"])
    asinh_asinh_val_mse = float(asinh["comparison_asinh_val_mse"])
    asinh_improves_common_coordinate = bool(
        math.isfinite(asinh_asinh_val_mse)
        and (
            not math.isfinite(identity_asinh_val_mse)
            or asinh_asinh_val_mse < identity_asinh_val_mse
        )
    )
    d_ref = _validation_asinh_scale(val_loader, fit_y_link_scale=float(asinh["fit_y_link_scale"]))
    allowed_from_link = (
        20.0 * max(asinh_asinh_val_mse, 1.0e-30) * max(d_ref, 1.0e-30)
    )
    allowed_from_identity = 5.0 * max(float(identity["raw_val_y_mse"]), 1.0e-30)
    y_mse_allowed = max(allowed_from_link, allowed_from_identity)
    yspace_sane = bool(
        math.isfinite(float(asinh["raw_val_y_mse"]))
        and math.isfinite(y_mse_allowed)
        and float(asinh["raw_val_y_mse"]) <= y_mse_allowed
    )
    audit = {
        "identity_reached_target": identity_reached_target,
        "identity_awful_fit": identity_awful_fit,
        "identity_target_good": identity_target_good,
        "identity_acceptable": identity_acceptable,
        "identity_comparison_asinh_val_mse": identity_asinh_val_mse,
        "asinh_comparison_asinh_val_mse": asinh_asinh_val_mse,
        "asinh_improves_common_coordinate": asinh_improves_common_coordinate,
        "asinh_yspace_sane": yspace_sane,
        "asinh_raw_val_y_mse": float(asinh["raw_val_y_mse"]),
        "asinh_raw_val_y_mse_allowed": float(y_mse_allowed),
        "asinh_yspace_D_ref_q90": float(d_ref),
    }
    if identity_target_good:
        return identity, "identity_target_good", audit

    if not yspace_sane:
        return identity, "asinh_failed_yspace_sanity", audit

    if asinh_improves_common_coordinate:
        reason = (
            "asinh_improved_acceptable_identity"
            if identity_acceptable
            else "asinh_rescued_rejected_identity"
        )
        return asinh, reason, audit
    return identity, "identity_lower_asinh_validation_loss", audit


def _auto_should_fit_asinh(
    identity: Dict[str, Any],
    *,
    asinh_candidate: bool,
) -> bool:
    """Return whether auto mode should test a loss-concentrated fit-link."""
    if not bool(asinh_candidate):
        return False
    identity_target_good = bool(
        math.isfinite(float(identity["best_val_loss"]))
        and float(identity["best_val_loss"]) <= float(identity["loss_target"])
    )
    return bool(str(identity.get("halt_reason", "")) == "awful_fit" or not identity_target_good)


def fit_aifeyn(
    data_path: Path | str,
    output_path: Path | str,
    *,
    epochs: int = DEFAULT_EPOCHS,
    epochs_min: int = DEFAULT_EPOCHS_MIN,
    epochs_awful_check: int = DEFAULT_EPOCHS_AWFUL_CHECK,
    awful_threshold: float = DEFAULT_AWFUL_THRESHOLD,
    ndata_train: int = 15000,
    ndata_val: int = 5000,
    batch_size: int = 5000,
    num_segments: int = DEFAULT_NUM_SEGMENTS,
    model_scale: float = 0.1,
    seed: int = DEFAULT_SEED,
    split_policy: str = DEFAULT_SPLIT_POLICY,
    device_name: str = "auto",
    lm_strategy: str = "direct_solve",
    chisq_tol: float = 1e-10,
    iter_info: Optional[int] = 10,
    val_patience: int = 500,
    canonical_init: bool = True,
    evidence: bool = True,
    evidence_decay_start: int = DEFAULT_EVIDENCE_DECAY_START,
    evidence_decay_end: int = DEFAULT_EVIDENCE_DECAY_END,
    loss_target_stop: bool = False,
    fit_link_mode: str = "auto",
    dynamic_range_threshold: float = DEFAULT_DYNAMIC_RANGE_THRESHOLD,
    asinh_loss_concentration_fraction: float = DEFAULT_ASINH_LOSS_CONCENTRATION_FRACTION,
    asinh_loss_concentration_threshold: float = DEFAULT_ASINH_LOSS_CONCENTRATION_THRESHOLD,
    asinh_probe_epochs: int = DEFAULT_ASINH_PROBE_EPOCHS,
    time_max: Optional[float] = None,
    threads: Optional[int] = None,
    force: bool = False,
    verbose: bool = True,
    training_source_identity: Optional[Dict[str, object]] = None,
) -> Dict[str, Any]:
    """Train one dual-layer model and atomically save its validation-best state."""
    data_path = Path(data_path).resolve()
    output_path = Path(output_path).resolve()
    current_training_source_identity = build_training_source_identity(PROJECT_ROOT)
    if (
        training_source_identity is not None
        and training_source_identity != current_training_source_identity
    ):
        raise RuntimeError(
            "Requested Paper I training-source identity does not match the "
            "executable training tree: "
            f"requested={training_source_identity!r}, "
            f"current={current_training_source_identity!r}"
        )
    training_source_identity = current_training_source_identity
    portable_data_path = f"data/{data_path.name}"
    portable_checkpoint_path = f"nestynet_models/{output_path.name}"
    result: Dict[str, Any] = {
        "equation": data_path.stem.removesuffix("_data"),
        "data_path": portable_data_path,
        "checkpoint_path": portable_checkpoint_path,
        "success": False,
        "skipped": False,
        "error": None,
        "training_source_identity": training_source_identity,
    }

    if output_path.exists() and not force:
        existing = torch.load(output_path, map_location="cpu", weights_only=False)
        if not isinstance(existing, dict):
            raise TypeError(f"Existing checkpoint is not a mapping: {output_path}")
        if existing.get("training_source_identity") != training_source_identity:
            raise RuntimeError(
                "Existing checkpoint was not trained by the current Paper I "
                f"training-source identity; rerun with --force: {output_path}"
            )
        resumable_keys = (
            "best_train_loss",
            "best_val_loss",
            "best_epoch",
            "final_epoch",
            "halt_reason",
            "val_patience",
            "loss_target_stop",
            "steps_without_val_improvement",
            "walltime_seconds",
            "ndata_train",
            "ndata_val",
            "num_segments",
            "total_parameters",
            "fit_y_link",
            "fit_y_link_scale",
            "fit_link_selection_reason",
        )
        result.update(
            {key: existing[key] for key in resumable_keys if key in existing},
            success=True,
            skipped=True,
        )
        if verbose:
            print(f"Checkpoint already exists; skipping: {output_path}")
        return result
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if output_path.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError("Native checkpoints must use a .pt or .pth suffix")
    for name, value in (
        ("epochs", epochs),
        ("epochs_min", epochs_min),
        ("ndata_train", ndata_train),
        ("ndata_val", ndata_val),
        ("batch_size", batch_size),
        ("num_segments", num_segments),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if int(val_patience) < 0:
        raise ValueError(f"val_patience must be non-negative, got {val_patience}")
    if int(epochs_awful_check) < 0:
        raise ValueError("epochs_awful_check must be non-negative")
    if not math.isfinite(float(awful_threshold)):
        raise ValueError("awful_threshold must be finite")
    fit_link_mode = str(fit_link_mode).strip().lower()
    if fit_link_mode not in {"auto", "identity", "asinh"}:
        raise ValueError(f"fit_link_mode must be auto, identity, or asinh; got {fit_link_mode!r}")
    if not math.isfinite(float(dynamic_range_threshold)):
        raise ValueError("dynamic_range_threshold must be finite")
    if int(asinh_probe_epochs) < 0:
        raise ValueError("asinh_probe_epochs must be non-negative")

    initialize_environment(seed=int(seed))
    if threads is not None:
        torch.set_num_threads(max(1, int(threads)))
    device = _resolve_device(device_name)

    x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(str(data_path))
    nyvars = int(y_data.shape[1])
    if nyvars != 1:
        raise ValueError(f"Expected one output column, got {nyvars}")
    if int(ndata_train) + int(ndata_val) > len(x_data):
        raise ValueError(
            "Requested disjoint training/validation split exceeds the data: "
            f"{ndata_train} + {ndata_val} > {len(x_data)}"
        )

    dataset_train, dataset_val, train_loader, val_loader = _build_dataloaders(
        data_path,
        batch_size=int(batch_size),
        ndata_train=int(ndata_train),
        ndata_val=int(ndata_val),
        nxvars=int(nxvars),
        split_policy=str(split_policy),
        split_seed=int(seed),
    )
    fit_link_proposal = infer_fit_link_candidate(
        dataset_train.y_ref_arr,
        dynamic_range_threshold=float(dynamic_range_threshold),
        loss_concentration_fraction=float(asinh_loss_concentration_fraction),
        loss_concentration_threshold=float(asinh_loss_concentration_threshold),
    )

    if verbose:
        print(f"Data: {data_path}")
        print(f"Device: {device}; dtype: {dtype}")
        print(f"Dual model: Nx={nxvars}, Nmid={int(nxvars) + 2}, segments={num_segments}")
        print(
            f"Split: {len(dataset_train)} train + {len(dataset_val)} validation "
            f"({split_policy}, seed={seed}); batch={batch_size}"
        )
        if int(val_patience) > 0:
            print(f"Validation patience: {val_patience} steps")
        print(
            "Fit-link policy: "
            f"{fit_link_mode}; top "
            f"{100.0 * fit_link_proposal['loss_concentration_fraction']:.3g}% of training |y| "
            f"contributes {100.0 * fit_link_proposal['top_squared_y_fraction']:.3f}% "
            "of identity-MSE target energy "
            f"(gate={100.0 * fit_link_proposal['loss_concentration_threshold']:.3f}%)"
        )
        print(
            "Fit-link diagnostics: "
            f"nonzero max/min span={fit_link_proposal['log_dynamic_range']:.3f} decades; "
            "robust q0.5%/q99.5% span="
            f"{fit_link_proposal['robust_log_dynamic_range_q005_q995']:.3f} decades"
        )
        print(
            "Reference-fit policy: "
            f"canonical_init={bool(canonical_init)}, evidence={bool(evidence)}, "
            f"seed={int(seed)}"
        )

    branch_start = time.monotonic()
    branch_common = dict(
        nxvars=int(nxvars),
        nyvars=int(nyvars),
        num_segments=int(num_segments),
        model_scale=float(model_scale),
        seed=int(seed),
        reset_environment=False,
        comparison_asinh_scale=float(fit_link_proposal["asinh_scale"]),
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lm_strategy=str(lm_strategy),
        chisq_tol=float(chisq_tol),
        iter_info=iter_info,
        epochs=int(epochs),
        epochs_min=int(epochs_min),
        epochs_awful_check=int(epochs_awful_check),
        awful_threshold=float(awful_threshold),
        val_patience=int(val_patience),
        canonical_init=bool(canonical_init),
        evidence=bool(evidence),
        evidence_decay_start=int(evidence_decay_start),
        evidence_decay_end=int(evidence_decay_end),
        loss_target_stop=bool(loss_target_stop),
        time_max=time_max,
        verbose=bool(verbose),
    )
    branches: Dict[str, Dict[str, Any]] = {}
    decision_audit: Dict[str, Any] = {}

    if fit_link_mode in {"auto", "identity"}:
        branches["identity"] = _train_branch(
            branch_name="identity",
            fit_y_link=None,
            fit_y_link_scale=1.0,
            consume_stagea_prebuilds=True,
            stop_loss_target=None,
            probe_epoch=None,
            probe_val_loss_reference=None,
            **branch_common,
        )

    should_fit_asinh = bool(
        fit_link_mode == "asinh"
        or (
            fit_link_mode == "auto"
            and _auto_should_fit_asinh(
                branches["identity"],
                asinh_candidate=bool(fit_link_proposal["asinh_candidate"]),
            )
        )
    )
    if should_fit_asinh:
        auto_probe_epoch = None
        auto_probe_reference = None
        if fit_link_mode == "auto":
            auto_probe_epoch = _effective_asinh_probe_epoch(
                configured_probe_epochs=int(asinh_probe_epochs),
                epochs_min=int(epochs_min),
                evidence=bool(evidence),
                evidence_decay_end=int(evidence_decay_end),
            )
            auto_probe_reference = float(
                branches["identity"]["comparison_asinh_val_mse"]
            )
        branches["asinh"] = _train_branch(
            branch_name="asinh",
            fit_y_link="asinh",
            fit_y_link_scale=float(fit_link_proposal["asinh_scale"]),
            # Stage A builds this rescue model on the RNG stream left by the
            # identity fit; it does not restart the seed or repeat the sizing
            # constructions above.
            consume_stagea_prebuilds=bool("identity" not in branches),
            stop_loss_target=(
                float(branches["identity"]["loss_target"]) if "identity" in branches else None
            ),
            probe_epoch=auto_probe_epoch,
            probe_val_loss_reference=auto_probe_reference,
            **branch_common,
        )

    if fit_link_mode == "identity":
        selected = branches["identity"]
        selection_reason = "identity_forced"
    elif fit_link_mode == "asinh":
        selected = branches["asinh"]
        selection_reason = "asinh_forced"
    elif "asinh" not in branches:
        selected = branches["identity"]
        selection_reason = (
            "loss_concentration_below_threshold"
            if not fit_link_proposal["asinh_candidate"]
            else "identity_target_good"
        )
    else:
        selected, selection_reason, decision_audit = _select_auto_branch(
            branches["identity"], branches["asinh"], val_loader=val_loader
        )

    elapsed = time.monotonic() - branch_start
    best_model1_state = selected["model1_state_dict"]
    best_model2_state = selected["model2_state_dict"]
    final_model1_state = selected["final_model1_state_dict"]
    final_model2_state = selected["final_model2_state_dict"]
    best_train_loss = float(selected["best_train_loss"])
    best_val_loss = float(selected["best_val_loss"])
    final_train_loss = float(selected["final_train_loss"])
    final_val_loss = float(selected["final_val_loss"])
    best_epoch = int(selected["best_epoch"])
    final_epoch = int(selected["final_epoch"])
    halt_reason = str(selected["halt_reason"])
    steps_without_val_improvement = int(selected["steps_without_val_improvement"])
    nout_mid = int(selected["Nout_mid"])
    nparams = int(selected["total_parameters"])

    def branch_metadata(branch: Dict[str, Any]) -> Dict[str, Any]:
        omitted = {
            "model1_state_dict",
            "model2_state_dict",
            "final_model1_state_dict",
            "final_model2_state_dict",
        }
        return {key: value for key, value in branch.items() if key not in omitted}

    checkpoint = {
        "format_version": 3,
        "optimizer_type": "NestyNet_LM_DualSegmented",
        "source": "examples.derivatives.fit_aifeyn",
        "training_source_identity": training_source_identity,
        "data_path": portable_data_path,
        "data_stem": data_path.stem,
        "Nxvars": int(nxvars),
        "Nyvars": int(nyvars),
        "Nout_mid": int(nout_mid),
        "num_segments": int(num_segments),
        "model_base_name": "G_Model",
        "model_scale": float(model_scale),
        "model1_seg_width": 1,
        "model2_seg_width": None,
        "model1_block_size_target": None,
        "model2_block_size_target": None,
        "model1_state_dict": best_model1_state,
        "model2_state_dict": best_model2_state,
        "best_model1_state_dict": best_model1_state,
        "best_model2_state_dict": best_model2_state,
        "final_model1_state_dict": final_model1_state,
        "final_model2_state_dict": final_model2_state,
        "train_loss": float(best_train_loss),
        "val_loss": float(best_val_loss),
        "best_train_loss": float(best_train_loss),
        "best_val_loss": float(best_val_loss),
        "final_train_loss": float(final_train_loss),
        "final_val_loss": float(final_val_loss),
        "best_epoch": int(best_epoch),
        "final_epoch": int(final_epoch),
        "epochs_requested": int(epochs),
        "epochs_min": int(epochs_min),
        "epochs_awful_check": int(epochs_awful_check),
        "awful_threshold": float(awful_threshold),
        "halt_reason": halt_reason,
        "walltime_seconds": float(elapsed),
        "total_parameters": int(nparams),
        "ndata_train": int(ndata_train),
        "ndata_val": int(ndata_val),
        "batch_size": int(batch_size),
        "split_policy": str(split_policy),
        "split_seed": int(seed),
        "seed": int(seed),
        "initialization_policy": "sr_stagea_construction_sequence",
        "lm_strategy": str(lm_strategy),
        "chisq_tol": float(chisq_tol),
        "val_patience": int(val_patience),
        "canonical_init": bool(canonical_init),
        "evidence": bool(evidence),
        "evidence_decay_start": int(evidence_decay_start),
        "evidence_decay_end": int(evidence_decay_end),
        "loss_target_stop": bool(loss_target_stop),
        "steps_without_val_improvement": int(steps_without_val_improvement),
        "transform_name": "identity",
        "y_op_name": "identity",
        "fit_y_link": selected["fit_y_link"],
        "fit_y_link_scale": float(selected["fit_y_link_scale"]),
        "fit_link_mode": fit_link_mode,
        "fit_link_selection_reason": selection_reason,
        "fit_link_proposal": fit_link_proposal,
        "fit_link_decision_audit": decision_audit,
        "asinh_loss_concentration_fraction": float(
            asinh_loss_concentration_fraction
        ),
        "asinh_loss_concentration_threshold": float(
            asinh_loss_concentration_threshold
        ),
        "asinh_probe_epochs": int(asinh_probe_epochs),
        "loss_mad_scale": float(selected["loss_mad_scale"]),
        "loss_target": float(selected["loss_target"]),
        "loss_acceptable": float(selected["loss_acceptable"]),
        "raw_train_y_mse": float(selected["raw_train_y_mse"]),
        "raw_val_y_mse": float(selected["raw_val_y_mse"]),
        "branch_results": {name: branch_metadata(branch) for name, branch in branches.items()},
        "train_history": selected["train_history"],
    }

    validate_training_source_identity(
        training_source_identity,
        project_root=PROJECT_ROOT,
        context=f"Paper I training-source identity at completion of {data_path.stem}",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    result.update(
        success=True,
        best_train_loss=float(best_train_loss),
        best_val_loss=float(best_val_loss),
        best_epoch=int(best_epoch),
        final_epoch=int(final_epoch),
        halt_reason=halt_reason,
        val_patience=int(val_patience),
        loss_target_stop=bool(loss_target_stop),
        steps_without_val_improvement=int(steps_without_val_improvement),
        walltime_seconds=float(elapsed),
        ndata_train=int(ndata_train),
        ndata_val=int(ndata_val),
        num_segments=int(num_segments),
        total_parameters=int(nparams),
        fit_y_link=selected["fit_y_link"],
        fit_y_link_scale=float(selected["fit_y_link_scale"]),
        fit_link_selection_reason=selection_reason,
        log_dynamic_range=float(fit_link_proposal["log_dynamic_range"]),
        top_squared_y_fraction=float(
            fit_link_proposal["top_squared_y_fraction"]
        ),
    )
    if verbose:
        selected_link = selected["fit_y_link"] or "identity"
        print(f"Selected fit-link: {selected_link} ({selection_reason})")
        print(f"Best train loss: {best_train_loss:.6e}")
        print(f"Best validation loss: {best_val_loss:.6e} (step {best_epoch})")
        print(f"Saved native reference checkpoint: {output_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit one AI Feynman problem with a dual-layer NestyNet model."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .pth path (default: results/nestynet_models/<data-stem>.pth).",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--epochs-min", type=int, default=DEFAULT_EPOCHS_MIN)
    parser.add_argument("--epochs-awful-check", type=int, default=DEFAULT_EPOCHS_AWFUL_CHECK)
    parser.add_argument("--awful-threshold", type=float, default=DEFAULT_AWFUL_THRESHOLD)
    parser.add_argument(
        "--ndata-train", "--ndata_train", dest="ndata_train", type=int, default=15000
    )
    parser.add_argument("--ndata-val", "--ndata_val", dest="ndata_val", type=int, default=5000)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=5000)
    parser.add_argument(
        "--num-segments",
        "--num_segments",
        dest="num_segments",
        type=int,
        default=DEFAULT_NUM_SEGMENTS,
    )
    parser.add_argument(
        "--model-scale", "--model_scale", dest="model_scale", type=float, default=0.1
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--split-policy",
        choices=("random", "contiguous"),
        default=DEFAULT_SPLIT_POLICY,
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--lm-strategy", "--lm_strategy", dest="lm_strategy", default="direct_solve"
    )
    parser.add_argument("--chisq-tol", "--chisq_tol", dest="chisq_tol", type=float, default=1e-10)
    parser.add_argument("--iter-info", "--iter_info", dest="iter_info", type=int, default=10)
    parser.add_argument(
        "--val-patience",
        "--val_patience",
        dest="val_patience",
        type=int,
        default=500,
        help="Stop after this many steps without validation improvement; 0 disables.",
    )
    parser.add_argument(
        "--canonical-init",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the canonical pure-NN initialization used for SR reference fits.",
    )
    parser.add_argument(
        "--evidence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the archived Stage-A segment-prior LM guidance.",
    )
    parser.add_argument("--evidence-decay-start", type=int, default=DEFAULT_EVIDENCE_DECAY_START)
    parser.add_argument("--evidence-decay-end", type=int, default=DEFAULT_EVIDENCE_DECAY_END)
    parser.add_argument(
        "--loss-target-stop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Stop after the Stage-A normalized training-loss target is reached "
            "(disabled by default for high-accuracy derivative references)."
        ),
    )
    parser.add_argument(
        "--fit-link",
        dest="fit_link_mode",
        choices=("auto", "identity", "asinh"),
        default="auto",
        help=(
            "Fit-only output link. Auto mode probes asinh when identity is not "
            "target-good and identity MSE is concentrated in the largest targets."
        ),
    )
    parser.add_argument(
        "--dynamic-range-threshold",
        type=float,
        default=DEFAULT_DYNAMIC_RANGE_THRESHOLD,
        help="Legacy max/min span threshold retained as a checkpoint diagnostic.",
    )
    parser.add_argument(
        "--asinh-loss-concentration-fraction",
        type=float,
        default=DEFAULT_ASINH_LOSS_CONCENTRATION_FRACTION,
        help="Largest training-target fraction used to measure identity-MSE concentration.",
    )
    parser.add_argument(
        "--asinh-loss-concentration-threshold",
        type=float,
        default=DEFAULT_ASINH_LOSS_CONCENTRATION_THRESHOLD,
        help="Minimum squared-y energy share required to probe asinh in auto mode.",
    )
    parser.add_argument(
        "--asinh-probe-epochs",
        type=int,
        default=DEFAULT_ASINH_PROBE_EPOCHS,
        help="Stop an auto-asinh branch here unless it already beats identity in asinh space.",
    )
    parser.add_argument("--time-max", "--time_max", dest="time_max", type=float, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_path = Path(args.data).resolve()
    output_path = (
        Path(args.output).resolve()
        if args.output is not None
        else (DEFAULT_OUTPUT_DIR / f"{data_path.stem}.pth").resolve()
    )
    try:
        fit_aifeyn(
            data_path,
            output_path,
            epochs=args.epochs,
            epochs_min=args.epochs_min,
            epochs_awful_check=args.epochs_awful_check,
            awful_threshold=args.awful_threshold,
            ndata_train=args.ndata_train,
            ndata_val=args.ndata_val,
            batch_size=args.batch_size,
            num_segments=args.num_segments,
            model_scale=args.model_scale,
            seed=args.seed,
            split_policy=args.split_policy,
            device_name=args.device,
            lm_strategy=args.lm_strategy,
            chisq_tol=args.chisq_tol,
            iter_info=args.iter_info,
            val_patience=args.val_patience,
            canonical_init=args.canonical_init,
            evidence=args.evidence,
            evidence_decay_start=args.evidence_decay_start,
            evidence_decay_end=args.evidence_decay_end,
            loss_target_stop=args.loss_target_stop,
            fit_link_mode=args.fit_link_mode,
            dynamic_range_threshold=args.dynamic_range_threshold,
            asinh_loss_concentration_fraction=args.asinh_loss_concentration_fraction,
            asinh_loss_concentration_threshold=args.asinh_loss_concentration_threshold,
            asinh_probe_epochs=args.asinh_probe_epochs,
            time_max=args.time_max,
            threads=args.threads,
            force=args.force,
            verbose=not args.quiet,
        )
    except Exception as exc:
        print(f"fit_aifeyn failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
