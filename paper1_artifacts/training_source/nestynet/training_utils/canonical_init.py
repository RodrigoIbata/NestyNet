# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor
from nestynet.utils.dtype_utils import get_real_dtype, safe_finfo


def _cfg(config: Mapping[str, Any] | None, key: str, default: Any) -> Any:
    if config is None:
        return default
    return config.get(key, default)


def _infer_device_dtype(module_or_optimizer, *, fallback_device=None, fallback_dtype=None):
    params = None
    if hasattr(module_or_optimizer, "parameters"):
        try:
            params = list(module_or_optimizer.parameters())
        except Exception:
            params = None
    if not params and hasattr(module_or_optimizer, "params"):
        try:
            params = list(module_or_optimizer.params)
        except Exception:
            params = None
    if params:
        return params[0].device, params[0].dtype
    return fallback_device, fallback_dtype


def _collect_loader_data(loader, device: torch.device, dtype: torch.dtype):
    xs, ys, sigmas = [], [], []
    any_sigma = False
    for batch in loader:
        if len(batch) == 2:
            x_b, y_b = batch
            sigma_b = None
        else:
            x_b, y_b, sigma_b = batch
        xs.append(torch.as_tensor(x_b, device=device, dtype=dtype))
        ys.append(torch.as_tensor(y_b, device=device, dtype=dtype))
        if sigma_b is None:
            sigmas.append(None)
        else:
            any_sigma = True
            sigma_t = torch.as_tensor(sigma_b, device=device)
            if sigma_t.is_complex():
                sigma_t = sigma_t.abs()
            sigmas.append(sigma_t.to(dtype=get_real_dtype(dtype)))

    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    sigma = None
    if any_sigma:
        sigma = torch.cat(
            [torch.as_tensor(s, device=device, dtype=get_real_dtype(dtype)) for s in sigmas if s is not None],
            dim=0,
        )
    return x, y, sigma


def _weighted_objective_sum(pred, target, sigma=None, *, dtype: torch.dtype) -> float:
    residual = torch.as_tensor(pred, dtype=dtype, device=target.device) - target
    if sigma is not None:
        residual = residual / sigma
    return float(residual.abs().square().sum().detach().cpu().item())


def _feature_lift_target(x, nout_mid: int) -> torch.Tensor:
    if int(nout_mid) < int(x.shape[1]):
        raise ValueError(f"Feature lift output dimension {nout_mid} is smaller than input dimension {x.shape[1]}")
    target = x.new_zeros((x.shape[0], int(nout_mid)))
    target[:, : x.shape[1]] = x
    return target


def _live_feature_mask(h, *, rel_eps: float = 1.0e-8, abs_eps: float = 1.0e-12) -> torch.Tensor:
    h_t = torch.as_tensor(h)
    if h_t.ndim == 1:
        h_t = h_t.unsqueeze(1)
    h_t = h_t.reshape(h_t.shape[0], -1)
    if int(h_t.shape[1]) == 0:
        return torch.zeros(0, device=h_t.device, dtype=torch.bool)
    std = h_t.std(dim=0, unbiased=False)
    ref = float(std.max().detach().cpu().item()) if int(std.numel()) else 0.0
    thresh = max(float(abs_eps), float(rel_eps) * max(ref, 1.0))
    return torch.isfinite(std) & (std > thresh)


def _inverse_variance_weighted_residual(residual, sigma=None, *, dtype: torch.dtype) -> torch.Tensor:
    device = residual.device if torch.is_tensor(residual) else None
    res = torch.as_tensor(residual, dtype=dtype, device=device)
    if res.ndim == 1:
        res = res.unsqueeze(1)
    if sigma is None:
        return res
    sig = torch.as_tensor(sigma, device=res.device)
    if sig.is_complex():
        sig = sig.abs()
    sig = sig.to(dtype=get_real_dtype(res.dtype))
    if sig.ndim == 1:
        sig = sig.unsqueeze(1)
    eps = safe_finfo(res.dtype).eps
    return res / sig.clamp_min(eps).square()


def _linear_residualize(features, x, *, ridge: float = 1.0e-6) -> torch.Tensor:
    feats = torch.as_tensor(features)
    if feats.ndim == 1:
        feats = feats.unsqueeze(1)
    if int(feats.numel()) == 0:
        return feats
    X = torch.as_tensor(x, device=feats.device, dtype=feats.dtype).reshape(feats.shape[0], -1)
    ones = torch.ones(X.shape[0], 1, device=X.device, dtype=X.dtype)
    X1 = torch.cat([X, ones], dim=1)
    I = torch.eye(X1.shape[1], device=X1.device, dtype=X1.dtype)
    theta = torch.linalg.solve(X1.mH @ X1 + ridge * I, X1.mH @ feats)
    return feats - X1 @ theta


def _hidden_residual_pullback(jacobian: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Return the Hermitian hidden-space pullback ``J_h^H r``."""
    J_h = torch.as_tensor(jacobian)
    rw = torch.as_tensor(residual, device=J_h.device, dtype=J_h.dtype)
    if J_h.ndim == 2:
        J_h = J_h.unsqueeze(1)
    if rw.ndim == 1:
        rw = rw.unsqueeze(1)
    return torch.einsum("boi,bo->bi", J_h.conj(), rw)


def _extract_hidden_residual_features(
    x,
    h,
    output_residual,
    sigma,
    model2,
    n_extra: int,
    *,
    ridge: float,
    dtype: torch.dtype,
    residualize_before_svd: bool = False,
) -> torch.Tensor:
    x_t = torch.as_tensor(x)
    if int(n_extra) <= 0:
        return x_t.new_zeros((x_t.shape[0], 0))

    h_t = torch.as_tensor(h, device=x_t.device, dtype=x_t.dtype)
    J_h = torch.as_tensor(model2.grad(h_t), device=h_t.device, dtype=h_t.dtype)
    rw = _inverse_variance_weighted_residual(output_residual, sigma, dtype=dtype).to(device=h_t.device, dtype=h_t.dtype)
    hidden_signal = _hidden_residual_pullback(J_h, rw)

    live = _live_feature_mask(h_t)
    if int(live.numel()) == int(hidden_signal.shape[1]) and bool(live.any().item()):
        hidden_signal = hidden_signal[:, live]

    if int(hidden_signal.numel()) == 0:
        return x_t.new_zeros((x_t.shape[0], int(n_extra)))

    hidden_signal = hidden_signal - hidden_signal.mean(dim=0, keepdim=True)
    col_std = hidden_signal.std(dim=0, unbiased=False)
    ref = float(col_std.max().detach().cpu().item()) if int(col_std.numel()) else 0.0
    good = torch.isfinite(col_std) & (col_std > max(1.0e-12, 1.0e-8 * max(ref, 1.0)))
    if bool(good.any().item()):
        hidden_signal = hidden_signal[:, good]
    else:
        return x_t.new_zeros((x_t.shape[0], int(n_extra)))

    if residualize_before_svd:
        hidden_signal = _linear_residualize(hidden_signal, x_t, ridge=ridge)
        hidden_signal = hidden_signal - hidden_signal.mean(dim=0, keepdim=True)
        col_std = hidden_signal.std(dim=0, unbiased=False)
        ref = float(col_std.max().detach().cpu().item()) if int(col_std.numel()) else 0.0
        good = torch.isfinite(col_std) & (col_std > max(1.0e-12, 1.0e-8 * max(ref, 1.0)))
        if bool(good.any().item()):
            hidden_signal = hidden_signal[:, good]
        else:
            return x_t.new_zeros((x_t.shape[0], int(n_extra)))

    U, S, _Vh = torch.linalg.svd(hidden_signal, full_matrices=False)
    if int(S.numel()) == 0:
        return x_t.new_zeros((x_t.shape[0], int(n_extra)))

    s_ref = float(S.max().detach().cpu().item())
    keep = torch.isfinite(S) & (S > max(1.0e-12, 1.0e-8 * max(s_ref, 1.0)))
    k = min(int(n_extra), int(keep.sum().item()))
    if k <= 0:
        return x_t.new_zeros((x_t.shape[0], int(n_extra)))

    scores = U[:, :k] * S[:k]
    if not residualize_before_svd:
        scores = _linear_residualize(scores, x_t, ridge=ridge)
    scores = scores - scores.mean(dim=0, keepdim=True)
    score_std = scores.std(dim=0, unbiased=False)
    stable = torch.isfinite(score_std) & (score_std > 1.0e-6)
    if bool(stable.any().item()):
        scores[:, stable] = scores[:, stable] / score_std[stable]
    if bool((~stable).any().item()):
        scores[:, ~stable] = 0.0

    out = x_t.new_zeros((x_t.shape[0], int(n_extra)))
    out[:, :k] = scores[:, :k].to(device=out.device, dtype=out.dtype)
    return out


def _iter_search_roots(root, lm_optimizer=None):
    if root is not None:
        yield root
    if lm_optimizer is None:
        return
    for rms in (getattr(lm_optimizer, "residual_modules", None), getattr(lm_optimizer, "residual_modules_val", None)):
        if not rms:
            continue
        for rm in rms:
            for pr in getattr(rm, "providers", ()):
                if pr is not None:
                    yield pr


def _walk_object_graph(root):
    stack = [root]
    seen: set[int] = set()
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        yield obj
        for name in ("provider", "pot", "model", "module", "_model", "inner", "base_model", "stage0", "stage1", "up", "down"):
            child = getattr(obj, name, None)
            if child is not None:
                stack.append(child)
        for name in ("_stages", "leaf"):
            vals = getattr(obj, name, None)
            if vals is not None:
                try:
                    stack.extend(list(vals))
                except Exception:
                    pass


def _find_dual_segmented_adaptor(root, lm_optimizer=None) -> DualSegmentedAdaptor | None:
    for start in _iter_search_roots(root, lm_optimizer):
        for obj in _walk_object_graph(start):
            if isinstance(obj, DualSegmentedAdaptor):
                return obj
    return None


def _find_canonical_base_model(root, lm_optimizer=None):
    for start in _iter_search_roots(root, lm_optimizer):
        for obj in _walk_object_graph(start):
            if hasattr(obj, "canonical_init_greedy"):
                return obj
            bm = getattr(obj, "base_model", None)
            if bm is not None and hasattr(bm, "canonical_init_greedy"):
                return bm
    return None


def _find_priority_canonical_provider(root, lm_optimizer=None):
    best = None
    best_pri = None
    for start in _iter_search_roots(root, lm_optimizer):
        for obj in _walk_object_graph(start):
            pri = getattr(obj, "canonical_init_dispatch_priority", None)
            fn = getattr(obj, "canonical_initialize", None)
            if pri is None or not callable(fn):
                continue
            pri_i = int(pri)
            if best is None or pri_i > best_pri:
                best = obj
                best_pri = pri_i
    return best


def _finalize_canonical_init(lm_optimizer, segments, canonical_info: dict[str, Any]) -> dict[str, Any]:
    ctrl = getattr(lm_optimizer, "gauge_controller", None)
    if ctrl is not None:
        ctrl.on_segments_initialized(segments, canonical_info=canonical_info)
    elif hasattr(lm_optimizer, "capture_evidence_anchors"):
        try:
            lm_optimizer.capture_evidence_anchors(segments, canonical_info=canonical_info, source="current", overwrite=True)
        except Exception:
            legacy_ctrl = getattr(lm_optimizer, "evidence_controller", None)
            if legacy_ctrl is not None:
                legacy_ctrl.on_segments_initialized(segments, canonical_info=canonical_info)
    else:
        legacy_ctrl = getattr(lm_optimizer, "evidence_controller", None)
        if legacy_ctrl is not None:
            legacy_ctrl.on_segments_initialized(segments, canonical_info=canonical_info)
    if hasattr(lm_optimizer, "soft_reset"):
        lm_optimizer.soft_reset()
    lm_optimizer.state["canonical_init_info"] = canonical_info

    metrics = canonical_info.get("_canonical_metrics", {}) if isinstance(canonical_info, dict) else {}
    if not isinstance(metrics, dict):
        return canonical_info
    kind = str(metrics.get("kind", canonical_info.get("kind", "")))
    if kind.startswith("dual_"):
        print(
            "[dual_canonical_init] "
            f"segments={metrics.get('segment_count', len(list(segments)))}, "
            f"delta_total={float(metrics.get('delta_total', 0.0) or 0.0):.6e}, "
            f"objective_post={float(metrics.get('objective_post', 0.0) or 0.0):.6e}, "
            f"stage0_hidden_delta={float(metrics.get('stage0_hidden_target_delta', 0.0) or 0.0):.6e}, "
            f"live_stage1={int(metrics.get('stage1_live_inputs_initial', 0) or 0)}->{int(metrics.get('stage1_live_inputs_final', 0) or 0)}"
        )
    else:
        print(
            "[canonical_init] "
            f"segments={metrics.get('segment_count', len(list(segments)))}, "
            f"delta_total={float(metrics.get('delta_total', 0.0) or 0.0):.6e}, "
            f"objective_post={float(metrics.get('objective_post', 0.0) or 0.0):.6e}"
        )
    return canonical_info


@torch.no_grad()
def _canonical_init_single(model_or_base, lm_optimizer, *, x_train, y_train, y_sigma, segments, config: Mapping[str, Any] | None, device, dtype):
    base_model = getattr(model_or_base, "base_model", model_or_base)
    if not hasattr(base_model, "canonical_init_greedy"):
        raise AttributeError(f"{type(base_model).__name__} does not support canonical_init_greedy")

    affine_first = bool(_cfg(config, "canonical_init_affine_first", True))
    ridge = float(_cfg(config, "canonical_init_ridge", 1.0e-6))
    bias_mode = str(_cfg(config, "canonical_init_bias_mode", "quantile"))
    orthogonalize = bool(_cfg(config, "canonical_init_orthogonalize", True))
    complex_branch_fraction = float(_cfg(config, "canonical_complex_branch_fraction", 0.5))

    del device, dtype
    return base_model.canonical_init_greedy(
        x_train,
        y_train,
        y_sigma,
        segments=list(segments),
        affine_first=affine_first,
        ridge=ridge,
        bias_mode=bias_mode,
        orthogonalize=orthogonalize,
        complex_branch_fraction=complex_branch_fraction,
        update_seed=False,
        collect_metrics=True,
    )


@torch.no_grad()
def _canonical_init_dual(adapt: DualSegmentedAdaptor, lm_optimizer, *, x_train, y_train, y_sigma, segments, config: Mapping[str, Any] | None, device, dtype):
    model1 = adapt.stage0
    model2 = adapt.stage1
    base1 = getattr(model1, "base_model", model1)
    base2 = getattr(model2, "base_model", model2)
    if not hasattr(base1, "canonical_init_affine_ls"):
        raise AttributeError(f"{type(base1).__name__} does not support canonical_init_affine_ls")
    if not hasattr(base1, "canonical_init_segment_from_residual"):
        raise AttributeError(f"{type(base1).__name__} does not support canonical_init_segment_from_residual")
    if not hasattr(base2, "canonical_init_greedy"):
        raise AttributeError(f"{type(base2).__name__} does not support canonical_init_greedy")

    active_segments = [int(seg) for seg in segments]
    if not active_segments:
        raise ValueError("dual canonical initialization requires at least one segment")
    active_t = torch.as_tensor(active_segments, device=device, dtype=torch.long)

    ridge = float(_cfg(config, "canonical_init_ridge", 1.0e-6))
    hidden_ridge = float(_cfg(config, "canonical_dual_hidden_ridge", ridge))
    bias_mode = str(_cfg(config, "canonical_init_bias_mode", "quantile"))
    affine_first = bool(_cfg(config, "canonical_init_affine_first", True))
    stage0_prior_alpha_scale = float(_cfg(config, "canonical_dual_stage0_prior_alpha_scale", 0.1))
    stage0_prior_enable_after = int(_cfg(config, "canonical_dual_stage0_prior_enable_after_accepted", 25))
    stage0_residual_orthogonalize = bool(_cfg(config, "canonical_dual_stage0_residual_orthogonalize", False))
    stage1_initial_orthogonalize = bool(_cfg(config, "canonical_dual_stage1_initial_orthogonalize", False))
    stage1_final_orthogonalize = bool(_cfg(config, "canonical_dual_stage1_final_orthogonalize", False))
    hidden_signal_residualize_before_svd = bool(
        _cfg(config, "canonical_dual_hidden_signal_residualize_before_svd", False)
    )
    complex_branch_fraction = float(_cfg(config, "canonical_complex_branch_fraction", 0.5))

    objective_pre = _weighted_objective_sum(adapt(x_train), y_train, y_sigma, dtype=dtype)

    lift_target = _feature_lift_target(x_train, int(base2.Nx_size))
    if hasattr(base1, "_zero_segments"):
        base1._zero_segments(active_t)
    commit_fixed = getattr(base1, "commit_fixed_parameters_to_fit_", None)
    if callable(commit_fixed):
        commit_fixed()
    elif hasattr(base1, "_refresh_parameters_from_fixed"):
        base1._refresh_parameters_from_fixed()

    stage0_feature_lift = base1.canonical_init_affine_ls(
        x_train,
        lift_target,
        y_sigma=None,
        segments=active_segments,
        ridge=ridge,
        include_intercept=False,
        complex_branch_fraction=complex_branch_fraction,
        update_seed=False,
    )
    h_lift = model1(x_train)
    stage0_lift_objective = _weighted_objective_sum(h_lift, lift_target, None, dtype=dtype)

    live_mask_initial = _live_feature_mask(h_lift)
    stage1_initial = base2.canonical_init_greedy(
        h_lift,
        y_train,
        y_sigma,
        segments=active_segments,
        affine_first=affine_first,
        ridge=ridge,
        bias_mode=bias_mode,
        orthogonalize=stage1_initial_orthogonalize,
        live_input_mask=live_mask_initial,
        complex_branch_fraction=complex_branch_fraction,
        update_seed=False,
        collect_metrics=True,
    )

    y_pred_initial = adapt(x_train)
    objective_after_stage1_initial = _weighted_objective_sum(y_pred_initial, y_train, y_sigma, dtype=dtype)
    y_residual_initial = y_train - y_pred_initial

    n_extra = max(0, int(base2.Nx_size) - int(x_train.shape[1]))
    extra_features = _extract_hidden_residual_features(
        x_train,
        h_lift,
        y_residual_initial,
        y_sigma,
        base2,
        n_extra,
        ridge=hidden_ridge,
        dtype=dtype,
        residualize_before_svd=hidden_signal_residualize_before_svd,
    )
    extra_feature_energy = float(extra_features.abs().square().sum().detach().cpu().item()) if int(extra_features.numel()) else 0.0

    hidden_target = h_lift.detach().clone()
    if n_extra > 0:
        hidden_target[:, int(x_train.shape[1]) : int(base2.Nx_size)] = extra_features[:, :n_extra]

    used_slots = stage0_feature_lift.get("used_slots", {}) if isinstance(stage0_feature_lift, dict) else {}
    reserved_stage0_segments = sorted({int(slot[0]) for slot in used_slots.values()})
    stage0_residual_segments = [int(seg) for seg in active_segments if int(seg) not in reserved_stage0_segments]

    stage0_hidden_objective_pre = _weighted_objective_sum(model1(x_train), hidden_target, None, dtype=dtype)
    hidden_target_norm = float(hidden_target.abs().square().sum().detach().cpu().item())
    hidden_objective_tol = 1.0e-12 * max(1.0, hidden_target_norm)
    stage0_hidden_enrichment_rows = []
    stage0_hidden_enrichment_info = {}

    if stage0_residual_segments and extra_feature_energy > hidden_objective_tol:
        if hasattr(base1, "_zero_segments"):
            base1._zero_segments(torch.as_tensor(stage0_residual_segments, device=device, dtype=torch.long))
        commit_fixed = getattr(base1, "commit_fixed_parameters_to_fit_", None)
        if callable(commit_fixed):
            commit_fixed()
        elif hasattr(base1, "_refresh_parameters_from_fixed"):
            base1._refresh_parameters_from_fixed()

        input_live_mask = torch.ones(int(x_train.shape[1]), device=device, dtype=torch.bool)
        for seg in stage0_residual_segments:
            before = _weighted_objective_sum(model1(x_train), hidden_target, None, dtype=dtype)
            if before <= hidden_objective_tol:
                break
            hidden_residual = hidden_target - model1(x_train)
            seg_info = base1.canonical_init_segment_from_residual(
                seg,
                x_train,
                hidden_residual,
                y_sigma=None,
                ridge=hidden_ridge,
                bias_mode=bias_mode,
                orthogonalize=stage0_residual_orthogonalize,
                live_input_mask=input_live_mask,
                complex_branch_fraction=complex_branch_fraction,
                update_seed=False,
            )
            after = _weighted_objective_sum(model1(x_train), hidden_target, None, dtype=dtype)
            row = {
                "segment": int(seg),
                "objective_before": before,
                "objective_after": after,
                "delta_s": float(before - after),
            }
            if hasattr(base1, "_canonical_segment_energy_proxy"):
                e_row = base1._canonical_segment_energy_proxy(int(seg), x_train)
                row.update(
                    {
                        "E_s": e_row.get("E_s", None),
                        "gate_rms_mean": e_row.get("gate_rms_mean", None),
                        "k_norm_mean": e_row.get("k_norm_mean", None),
                    }
                )
            stage0_hidden_enrichment_rows.append(row)
            stage0_hidden_enrichment_info[int(seg)] = seg_info

    h_enriched = model1(x_train)
    stage0_hidden_objective_post = _weighted_objective_sum(h_enriched, hidden_target, None, dtype=dtype)
    objective_after_stage0_enrichment = _weighted_objective_sum(adapt(x_train), y_train, y_sigma, dtype=dtype)

    stage0_enrichment_performed = bool(stage0_hidden_enrichment_rows)
    live_mask_final = _live_feature_mask(h_enriched)
    if stage0_enrichment_performed:
        stage1_final = base2.canonical_init_greedy(
            h_enriched,
            y_train,
            y_sigma,
            segments=active_segments,
            affine_first=affine_first,
            ridge=ridge,
            bias_mode=bias_mode,
            orthogonalize=stage1_final_orthogonalize,
            live_input_mask=live_mask_final,
            complex_branch_fraction=complex_branch_fraction,
            update_seed=False,
            collect_metrics=True,
        )
        objective_post = _weighted_objective_sum(adapt(x_train), y_train, y_sigma, dtype=dtype)
    else:
        stage1_final = stage1_initial
        objective_post = objective_after_stage1_initial
        objective_after_stage0_enrichment = objective_after_stage1_initial
        live_mask_final = live_mask_initial

    # Canonical construction fixes the function, then this optional exact
    # retraction selects a balanced representative of the inter-stage
    # a0[m] <-> K1[:,m] complex scaling/phase gauge before anchors are captured.
    gauge_retracted = bool(adapt.retract_hidden_scaling_gauge_())
    if gauge_retracted:
        objective_post = _weighted_objective_sum(adapt(x_train), y_train, y_sigma, dtype=dtype)

    stage1_initial_metrics = stage1_initial.get("_canonical_metrics", {}) if isinstance(stage1_initial, dict) else {}
    stage1_final_metrics = stage1_final.get("_canonical_metrics", {}) if isinstance(stage1_final, dict) else {}
    total_model_segments = int(base1.num_segments)
    enriched_stage0_segments = [int(row["segment"]) for row in stage0_hidden_enrichment_rows]
    reserved_stage0_set = set(int(v) for v in reserved_stage0_segments)
    enriched_stage0_set = set(int(v) for v in enriched_stage0_segments)
    active_stage0_set = set(int(v) for v in active_segments)
    uninitialized_stage0_segments = sorted(active_stage0_set - reserved_stage0_set - enriched_stage0_set)

    prior_alpha_scale_by_segment: dict[int, float] = {}
    prior_enable_after_by_segment: dict[int, int] = {}
    prior_family_group: dict[int, str] = {}
    prior_recapture_on_enable: list[int] = []

    for seg in active_segments:
        seg_idx = int(seg)
        stage1_prior_idx = total_model_segments + seg_idx
        prior_alpha_scale_by_segment[stage1_prior_idx] = 1.0
        prior_enable_after_by_segment[stage1_prior_idx] = 0
        prior_family_group[stage1_prior_idx] = "stage1"

    for seg_idx in reserved_stage0_segments:
        seg_idx = int(seg_idx)
        prior_alpha_scale_by_segment[seg_idx] = float(stage0_prior_alpha_scale)
        prior_enable_after_by_segment[seg_idx] = 0
        prior_family_group[seg_idx] = "stage0_lift"

    for seg_idx in enriched_stage0_segments:
        seg_idx = int(seg_idx)
        prior_alpha_scale_by_segment[seg_idx] = float(stage0_prior_alpha_scale)
        prior_enable_after_by_segment[seg_idx] = int(stage0_prior_enable_after)
        prior_family_group[seg_idx] = "stage0_enriched"
        prior_recapture_on_enable.append(seg_idx)

    for seg_idx in uninitialized_stage0_segments:
        seg_idx = int(seg_idx)
        prior_alpha_scale_by_segment[seg_idx] = 0.0
        prior_enable_after_by_segment[seg_idx] = int(stage0_prior_enable_after)
        prior_family_group[seg_idx] = "stage0_uninitialized"

    return {
        "kind": "dual_feature_lift_hidden_enrichment_then_stage1_canonical",
        "stage0_feature_lift": stage0_feature_lift,
        "stage1_canonical_initial": stage1_initial,
        "stage0_hidden_enrichment": {
            "reserved_segments": reserved_stage0_segments,
            "residual_segments": stage0_residual_segments,
            "n_extra": int(n_extra),
            "extra_feature_energy": extra_feature_energy,
            "objective_pre": stage0_hidden_objective_pre,
            "objective_post": stage0_hidden_objective_post,
            "delta_total": float(stage0_hidden_objective_pre - stage0_hidden_objective_post),
            "segments": stage0_hidden_enrichment_rows,
            "segment_info": stage0_hidden_enrichment_info,
        },
        "stage1_canonical": stage1_final,
        "hidden_scaling_gauge_retracted": gauge_retracted,
        "evidence_stage_alpha_scale": {
            "stage0": float(stage0_prior_alpha_scale),
            "stage1": 1.0,
        },
        "evidence_stage_enable_after_step": {
            "stage0": int(stage0_prior_enable_after),
            "stage1": 0,
        },
        "evidence_prior_alpha_scale_by_segment": prior_alpha_scale_by_segment,
        "evidence_prior_enable_after_step_by_segment": prior_enable_after_by_segment,
        "evidence_prior_family_group": prior_family_group,
        "evidence_prior_recapture_on_enable": prior_recapture_on_enable,
        "_canonical_metrics": {
            "kind": "dual_feature_lift_hidden_enrichment_then_stage1_canonical",
            "segment_count": int(len(active_segments)),
            "objective_pre": objective_pre,
            "objective_after_stage1_initial": objective_after_stage1_initial,
            "objective_after_stage0_enrichment": objective_after_stage0_enrichment,
            "objective_post": objective_post,
            "delta_total": float(objective_pre - objective_post),
            "stage0_feature_lift_objective": stage0_lift_objective,
            "stage0_hidden_target_objective_pre": stage0_hidden_objective_pre,
            "stage0_hidden_target_objective_post": stage0_hidden_objective_post,
            "stage0_hidden_target_delta": float(stage0_hidden_objective_pre - stage0_hidden_objective_post),
            "stage1_initial_objective_post": float(stage1_initial_metrics.get("objective_post", objective_after_stage1_initial) or objective_after_stage1_initial),
            "stage1_initial_delta_total": float(stage1_initial_metrics.get("delta_total", 0.0) or 0.0),
            "stage1_final_objective_post": float(stage1_final_metrics.get("objective_post", objective_post) or objective_post),
            "stage1_final_delta_total": float(stage1_final_metrics.get("delta_total", 0.0) or 0.0),
            "stage1_live_inputs_initial": int(live_mask_initial.sum().item()) if int(live_mask_initial.numel()) else 0,
            "stage1_live_inputs_final": int(live_mask_final.sum().item()) if int(live_mask_final.numel()) else 0,
            "stage0_reserved_segments": reserved_stage0_segments,
            "stage0_enrichment_segments": enriched_stage0_segments,
            "stage0_uninitialized_segments": uninitialized_stage0_segments,
            "stage0_extra_feature_energy": extra_feature_energy,
            "stage0_prior_alpha_scale": float(stage0_prior_alpha_scale),
            "stage0_prior_enable_after_accepted": int(stage0_prior_enable_after),
            "stage0_stage1_initial_orthogonalize": bool(stage1_initial_orthogonalize),
            "stage0_stage1_final_orthogonalize": bool(stage1_final_orthogonalize),
            "stage0_hidden_signal_residualize_before_svd": bool(hidden_signal_residualize_before_svd),
            "hidden_scaling_gauge_retracted": gauge_retracted,
        },
    }


@torch.no_grad()
def canonical_initialize_model(
    model_or_provider,
    lm_optimizer,
    *,
    dataloader=None,
    data=None,
    device=None,
    segments: Sequence[int] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if data is None and dataloader is None:
        raise ValueError("canonical initialization requires either data=(x,y[,sigma]) or dataloader=...")

    dev0, dt0 = _infer_device_dtype(model_or_provider, fallback_device=device, fallback_dtype=None)
    dev1, dt1 = _infer_device_dtype(lm_optimizer, fallback_device=dev0, fallback_dtype=dt0)
    device = dev1 if dev1 is not None else dev0
    dtype = dt1 if dt1 is not None else dt0
    if device is None or dtype is None:
        raise ValueError("Could not infer device/dtype for canonical initialization")

    if data is None:
        x_train, y_train, y_sigma = _collect_loader_data(dataloader, device, dtype)
    else:
        if len(data) == 2:
            x_train, y_train = data
            y_sigma = None
        else:
            x_train, y_train, y_sigma = data
        x_train = torch.as_tensor(x_train, device=device, dtype=dtype)
        y_train = torch.as_tensor(y_train, device=device, dtype=dtype)
        if y_sigma is not None:
            y_sigma = torch.as_tensor(y_sigma, device=device)
            if y_sigma.is_complex():
                y_sigma = y_sigma.abs()
            y_sigma = y_sigma.to(dtype=get_real_dtype(dtype))

    dispatch = _find_priority_canonical_provider(model_or_provider, lm_optimizer)
    if dispatch is not None:
        if segments is None:
            if hasattr(dispatch, "canonical_default_segments"):
                segments = list(dispatch.canonical_default_segments())
            else:
                raise AttributeError(
                    f"{type(dispatch).__name__} requires explicit segments for canonical initialization"
                )
        canonical_info = dispatch.canonical_initialize(
            lm_optimizer,
            x_train=x_train,
            y_train=y_train,
            y_sigma=y_sigma,
            segments=segments,
            config=config,
            device=device,
            dtype=dtype,
        )
        return _finalize_canonical_init(lm_optimizer, segments, canonical_info)

    dual = _find_dual_segmented_adaptor(model_or_provider, lm_optimizer)
    if dual is not None:
        base1 = getattr(dual.stage0, "base_model", dual.stage0)
        if segments is None:
            segments = list(range(int(base1.num_segments)))
        canonical_info = _canonical_init_dual(
            dual,
            lm_optimizer,
            x_train=x_train,
            y_train=y_train,
            y_sigma=y_sigma,
            segments=segments,
            config=config,
            device=device,
            dtype=dtype,
        )
        return _finalize_canonical_init(lm_optimizer, segments, canonical_info)

    base_model = _find_canonical_base_model(model_or_provider, lm_optimizer)
    if base_model is None:
        raise AttributeError("No canonical-initializable model or dual adaptor was found in the supplied object graph")
    if segments is None:
        base_model_inner = getattr(base_model, "base_model", base_model)
        segments = list(range(int(base_model_inner.num_segments)))
    canonical_info = _canonical_init_single(
        base_model,
        lm_optimizer,
        x_train=x_train,
        y_train=y_train,
        y_sigma=y_sigma,
        segments=segments,
        config=config,
        device=device,
        dtype=dtype,
    )
    return _finalize_canonical_init(lm_optimizer, segments, canonical_info)
