# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from nestynet.adaptors.patch_residuals import (
    PatchResidualProvider,
    PatchStencilBuilder,
    _normalize_sigma_like,
)
from nestynet.adaptors.prior_adaptors import (
    PriorResidualProvider,
    _current_full_parameter_vector,
    _flatten_piece_list,
)
from nestynet.optimizer.gauss_newton_ops import ResidualsModule, SelectJTJ
from nestynet.optimizer.logdet import logdet_spd_operator, operator_to_dense


@dataclass
class EvidenceConfig:
    enabled: bool = False
    target_module_index: int = 0
    # Optimizer-side scale for the augmented evidence objective. ``data_sum``
    # is the historical Evidence behaviour; ``data_mean`` divides the same
    # augmented objective by the number of data residuals so LM reports and
    # convergence tolerances stay on ordinary mean-loss scale.
    objective_normalization: str = "data_sum"
    patch_k: int = 16
    patch_include_mean: bool = True
    patch_include_slope: bool = True
    patch_include_quad: bool = False
    patch_coverage_normalize: bool = True
    lambda_patch: float = 0.0
    lambda_mean: float | None = None
    lambda_slope: float | None = None
    lambda_quad: float | None = None
    segment_alpha_init: float = 1.0
    prior_rel_scale: float = 0.25
    prior_abs_scale: float = 1e-3
    # Optional deterministic anneal of the global segment-prior strength.
    # With both iteration bounds unset, evidence behaviour is unchanged.
    # If only start is set, the prior switches to final_scale at that iteration.
    # If only end is set, decay runs from iteration 0 to end.
    prior_decay_start_iter: int | None = None
    prior_decay_end_iter: int | None = None
    prior_decay_shape: str = "cosine"
    prior_decay_final_scale: float = 0.0
    prior_anchor_mode: str = "seed"
    prior_scale_mode: str = "family_rms"
    dense_logdet_max: int = 2048
    slq_num_probes: int = 16
    slq_num_iters: int = 32
    local_gamma_mode: str = "auto"
    local_gamma_dense_max: int = 256
    local_gamma_hutch_probes: int = 16
    local_gamma_hutch_maxit: int = 200
    local_gamma_hutch_rtol: float = 1e-6
    log_every_accepted: int = 1
    update_alpha_every_accepted: int = 0
    alpha_update_log_damping: float = 0.25
    alpha_update_min_accepted_steps: int = 0
    alpha_min: float = 1e-8
    alpha_max: float = 1e8
    float64_logdet: bool = True
    seed: int = 0
    activation_ranking_enabled: bool = True
    candidate_pool_mode: str = "never_active"
    candidate_min_gain: float = float("-inf")
    candidate_max_evaluations: int = 0
    prune_enabled: bool = True
    prune_eval_delta: bool = True
    prune_gain_threshold: float = 0.0
    prune_alpha_threshold: float | None = None
    prune_gamma_threshold: float | None = None
    prune_max_per_phase: int = 1
    prune_min_active: int = 1
    protect_newly_added_from_prune: bool = True
    update_during_anneal: bool = False
    update_only_in_normal_subphase: bool = True
    allow_linear_refinement: bool = False
    allow_geodesic_acceleration: bool = False


def evidence_objective_normalization_mode(cfg: EvidenceConfig | Any | None) -> str:
    """Normalize EvidenceConfig.objective_normalization aliases."""
    raw = "data_sum" if cfg is None else getattr(cfg, "objective_normalization", "data_sum")
    mode = str(raw or "data_sum").strip().lower().replace("-", "_")
    if mode in {"sum", "data_sum", "chisq", "chi_square", "chi2"}:
        return "data_sum"
    if mode in {"mean", "data_mean", "mse", "per_residual_mean"}:
        return "data_mean"
    raise ValueError(
        "EvidenceConfig.objective_normalization must be 'data_sum' or 'data_mean', "
        f"got {raw!r}."
    )


@dataclass
class EvidenceState:
    patch_lambdas: dict[str, float] = field(default_factory=dict)
    segment_alphas: dict[int, float] = field(default_factory=dict)
    prior_centers: dict[int, torch.Tensor] = field(default_factory=dict)
    prior_scale_diag: dict[int, torch.Tensor] = field(default_factory=dict)
    prior_global_alpha_scale: float = 1.0
    prior_decay_iteration: int | None = None
    prior_decay_scale: float = 1.0
    prior_stage_alpha_scale: dict[str, float] = field(default_factory=dict)
    prior_stage_enable_after_step: dict[str, int] = field(default_factory=dict)
    prior_segment_alpha_scale: dict[int, float] = field(default_factory=dict)
    prior_segment_enable_after_step: dict[int, int] = field(default_factory=dict)
    prior_segment_family_group: dict[int, str] = field(default_factory=dict)
    prior_segment_recapture_on_enable: set[int] = field(default_factory=set)
    prior_segment_recaptured_on_enable: set[int] = field(default_factory=set)
    accepted_steps: int = 0
    last_metrics: dict[str, Any] | None = None


class EvidenceController:
    def __init__(self, optimizer, cfg: EvidenceConfig, residual_modules) -> None:
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = optimizer.device
        self.dtype = torch.float64 if bool(cfg.float64_logdet) else optimizer.params[0].dtype
        self.state = EvidenceState()
        self._logdet_q_cache_key: tuple[Any, ...] | None = None
        self._logdet_q_cache_value: tuple[float, str] | None = None
        self._logdet_p_cache_key: tuple[Any, ...] | None = None
        self._logdet_p_cache_value: float | None = None
        self._objective_terms_cache_key: tuple[Any, ...] | None = None
        self._objective_terms_cache_value: dict[str, Any] | None = None
        self._local_gamma_cache_key: tuple[Any, ...] | None = None
        self._local_gamma_cache_value: dict[str, Any] | None = None
        self._prior_scale_version: int = 0

        if not residual_modules:
            raise ValueError("EvidenceController requires at least one residual module")
        idx = int(cfg.target_module_index)
        if idx < 0 or idx >= len(residual_modules):
            raise IndexError(f"Evidence target_module_index={idx} is out of range")
        self.target_module = residual_modules[idx]
        self.objective_normalization = evidence_objective_normalization_mode(cfg)
        if self.objective_normalization == "data_sum":
            self.target_module.normalization = "sum"
        else:
            self.target_module.normalization = "mean"
        if getattr(self.target_module, "dataloader", None) is None:
            raise ValueError("Evidence mode requires a dataloader-backed target residual module")
        providers = list(getattr(self.target_module, "providers", ()))
        if len(providers) != 1:
            raise ValueError("Evidence mode currently requires exactly one provider in the target module")
        self.data_provider = providers[0]
        self.base_model = getattr(self.data_provider, "base_model", None)
        if self.base_model is None or not hasattr(self.base_model, "num_segments"):
            raise ValueError("Evidence mode currently requires a segmented provider with base_model")

        self.full_data = self._collect_full_data(self.target_module)
        self.objective_n_residuals = self._infer_objective_n_residuals()
        self.objective_scale = (
            1.0 / float(max(1, int(self.objective_n_residuals)))
            if self.objective_normalization == "data_mean" else 1.0
        )
        self.segmented_providers = self._collect_segmented_providers(residual_modules)
        self._seed_family_rms = self._compute_seed_family_rms()
        self.model_segment_maps = {
            seg_idx: self._model_segment_global_map(seg_idx)
            for seg_idx in self._all_model_segment_ids()
        }
        self.segment_maps = {
            seg_idx: self._prior_segment_global_map(seg_idx)
            for seg_idx in self._all_prior_segment_ids()
        }

        self._init_patch_lambdas()
        self._init_segment_priors()
        self._restore_state_from_optimizer()
        self.evidence_modules = self._build_modules()
        self._sync_state_to_optimizer()

    def _export_state(self) -> dict[str, Any]:
        def _clone_map(src: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
            return {int(k): v.detach().clone() for k, v in src.items()}

        payload = {
            "patch_lambdas": {str(k): float(v) for k, v in self.state.patch_lambdas.items()},
            "segment_alphas": {int(k): float(v) for k, v in self.state.segment_alphas.items()},
            "prior_centers": _clone_map(self.state.prior_centers),
            "prior_scale_diag": _clone_map(self.state.prior_scale_diag),
            "prior_global_alpha_scale": float(self.state.prior_global_alpha_scale),
            "prior_decay_iteration": self.state.prior_decay_iteration,
            "prior_decay_scale": float(self.state.prior_decay_scale),
            "prior_stage_alpha_scale": {str(k): float(v) for k, v in self.state.prior_stage_alpha_scale.items()},
            "prior_stage_enable_after_step": {str(k): int(v) for k, v in self.state.prior_stage_enable_after_step.items()},
            "prior_segment_alpha_scale": {int(k): float(v) for k, v in self.state.prior_segment_alpha_scale.items()},
            "prior_segment_enable_after_step": {int(k): int(v) for k, v in self.state.prior_segment_enable_after_step.items()},
            "prior_segment_family_group": {int(k): str(v) for k, v in self.state.prior_segment_family_group.items()},
            "prior_segment_recapture_on_enable": [int(v) for v in sorted(self.state.prior_segment_recapture_on_enable)],
            "prior_segment_recaptured_on_enable": [int(v) for v in sorted(self.state.prior_segment_recaptured_on_enable)],
            "accepted_steps": int(self.state.accepted_steps),
        }
        if self.state.last_metrics is not None:
            payload["last_metrics"] = self.state.last_metrics
        return payload

    def _restore_state_from_optimizer(self) -> None:
        payload = self.optimizer.state.get("evidence_controller_state", None)
        if not isinstance(payload, dict):
            return

        patch_lambdas = payload.get("patch_lambdas", None)
        if isinstance(patch_lambdas, dict):
            self.state.patch_lambdas.update({str(k): float(v) for k, v in patch_lambdas.items()})

        segment_alphas = payload.get("segment_alphas", None)
        if isinstance(segment_alphas, dict):
            for seg_idx, alpha in segment_alphas.items():
                self.state.segment_alphas[int(seg_idx)] = float(alpha)

        for field_name in ("prior_centers", "prior_scale_diag"):
            src = payload.get(field_name, None)
            if not isinstance(src, dict):
                continue
            dst = getattr(self.state, field_name)
            for seg_idx, tensor in src.items():
                dst[int(seg_idx)] = torch.as_tensor(tensor, device=self.device, dtype=torch.float64).detach().clone()

        prior_global_alpha_scale = payload.get("prior_global_alpha_scale", None)
        if prior_global_alpha_scale is not None:
            self.state.prior_global_alpha_scale = float(prior_global_alpha_scale)

        prior_decay_iteration = payload.get("prior_decay_iteration", None)
        if prior_decay_iteration is not None:
            self.state.prior_decay_iteration = int(prior_decay_iteration)
        prior_decay_scale = payload.get("prior_decay_scale", None)
        if prior_decay_scale is not None:
            self.state.prior_decay_scale = float(prior_decay_scale)

        prior_stage_alpha_scale = payload.get("prior_stage_alpha_scale", None)
        if isinstance(prior_stage_alpha_scale, dict):
            self.state.prior_stage_alpha_scale.update({str(k): float(v) for k, v in prior_stage_alpha_scale.items()})

        prior_stage_enable_after_step = payload.get("prior_stage_enable_after_step", None)
        if isinstance(prior_stage_enable_after_step, dict):
            self.state.prior_stage_enable_after_step.update({str(k): int(v) for k, v in prior_stage_enable_after_step.items()})

        prior_segment_alpha_scale = payload.get("prior_segment_alpha_scale", None)
        if isinstance(prior_segment_alpha_scale, dict):
            self.state.prior_segment_alpha_scale.update({int(k): float(v) for k, v in prior_segment_alpha_scale.items()})

        prior_segment_enable_after_step = payload.get("prior_segment_enable_after_step", None)
        if isinstance(prior_segment_enable_after_step, dict):
            self.state.prior_segment_enable_after_step.update({int(k): int(v) for k, v in prior_segment_enable_after_step.items()})

        prior_segment_family_group = payload.get("prior_segment_family_group", None)
        if isinstance(prior_segment_family_group, dict):
            self.state.prior_segment_family_group.update({int(k): str(v) for k, v in prior_segment_family_group.items()})

        prior_segment_recapture_on_enable = payload.get("prior_segment_recapture_on_enable", None)
        if isinstance(prior_segment_recapture_on_enable, (list, tuple, set)):
            self.state.prior_segment_recapture_on_enable.update(int(v) for v in prior_segment_recapture_on_enable)

        prior_segment_recaptured_on_enable = payload.get("prior_segment_recaptured_on_enable", None)
        if isinstance(prior_segment_recaptured_on_enable, (list, tuple, set)):
            self.state.prior_segment_recaptured_on_enable.update(int(v) for v in prior_segment_recaptured_on_enable)

        self.state.accepted_steps = int(payload.get("accepted_steps", self.state.accepted_steps))
        last_metrics = payload.get("last_metrics", None)
        if isinstance(last_metrics, dict):
            self.state.last_metrics = last_metrics

    def _sync_state_to_optimizer(self) -> None:
        self.optimizer.state["evidence_controller_state"] = self._export_state()

    def _collect_segmented_providers(self, residual_modules) -> list[Any]:
        providers: list[Any] = []
        seen: set[int] = set()
        for rm in residual_modules:
            for pr in getattr(rm, "providers", ()):
                if getattr(pr, "is_evidence_provider", False):
                    continue
                if getattr(pr, "base_model", None) is not self.base_model:
                    continue
                if not hasattr(pr, "segments"):
                    continue
                pid = id(pr)
                if pid in seen:
                    continue
                providers.append(pr)
                seen.add(pid)
        return providers

    def _collect_full_data(self, rm) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xs, ys, sigs = [], [], []
        any_sigma = False
        for x, y, y_sigma in rm.prepared_batches(self.device, force_cache=True):
            if x is None or y is None:
                raise ValueError("Evidence mode requires explicit (x, y[, y_sigma]) data")
            xs.append(x.detach())
            ys.append(y.detach())
            if y_sigma is None:
                sigs.append(None)
            else:
                any_sigma = True
                sigs.append(torch.as_tensor(y_sigma, device=self.device).detach())
        if not xs:
            raise ValueError("Evidence mode received an empty training dataset")
        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        if not any_sigma:
            Sigma = None
        else:
            sig_parts = []
            for s in sigs:
                if s is None:
                    raise ValueError("Evidence mode requires consistent y_sigma across the target dataset")
                sig_parts.append(s)
            Sigma = torch.cat(sig_parts, dim=0)
        return X, Y, Sigma

    def _infer_objective_n_residuals(self) -> int:
        try:
            cache = self._build_data_cache()
            x, y, _ = self.full_data
            r = self.data_provider.residuals(cache, (x, y), track_grad=False)
            nres = int(torch.as_tensor(r).numel())
            if nres > 0:
                return nres
        except Exception:
            pass
        return int(torch.as_tensor(self.full_data[1]).numel())

    def _evidence_module_weight(self) -> float:
        return float(getattr(self, "objective_scale", 1.0))

    def _num_model_segments(self) -> int:
        return int(self.base_model.num_segments)

    def _all_model_segment_ids(self) -> list[int]:
        return list(range(self._num_model_segments()))

    def _num_prior_segments(self) -> int:
        if self._is_stacked_composite_base_model():
            return 2 * self._num_model_segments()
        return self._num_model_segments()

    def _all_prior_segment_ids(self) -> list[int]:
        return list(range(self._num_prior_segments()))

    def _single_model_segment_global_map(self, bm, seg_idx: int, *, base_offset: int = 0) -> torch.Tensor:
        s = int(seg_idx)
        Nout = int(bm.Nout_size)
        Ns = int(bm.num_segments)
        Na = int(bm.Na)
        Nb = int(bm.Nb)
        Nc = int(bm.Nc)
        NK = int(bm.NK)
        rows = []
        for d in range(Nout):
            if Na:
                rows.append(torch.arange(s * (Nout * Na) + d * Na, s * (Nout * Na) + (d + 1) * Na, device=self.device))
            if Nb:
                off = Ns * Nout * Na
                rows.append(torch.arange(off + s * (Nout * Nb) + d * Nb, off + s * (Nout * Nb) + (d + 1) * Nb, device=self.device))
            if Nc:
                off = Ns * Nout * (Na + Nb)
                rows.append(torch.arange(off + s * (Nout * Nc) + d * Nc, off + s * (Nout * Nc) + (d + 1) * Nc, device=self.device))
            if NK:
                off = Ns * Nout * (Na + Nb + Nc)
                rows.append(torch.arange(off + s * (Nout * NK) + d * NK, off + s * (Nout * NK) + (d + 1) * NK, device=self.device))
        if not rows:
            return torch.empty(0, device=self.device, dtype=torch.long)
        return (torch.cat(rows) + int(base_offset)).long()

    def _is_stacked_composite_base_model(self) -> bool:
        outer = getattr(self.base_model, "_o", None)
        return outer is not None and hasattr(outer, "_stage0") and hasattr(outer, "_stage1")

    def _stage_models(self) -> list[tuple[str, Any]]:
        if not self._is_stacked_composite_base_model():
            return [("base", self.base_model)]
        outer = getattr(self.base_model, "_o", None)
        return [
            ("stage0", outer._stage0.base_model),
            ("stage1", outer._stage1.base_model),
        ]

    def _prior_segment_meta(self, seg_idx: int) -> dict[str, Any]:
        seg = int(seg_idx)
        if not self._is_stacked_composite_base_model():
            if not (0 <= seg < self._num_model_segments()):
                raise IndexError(f"prior segment index out of range: {seg}")
            return {"prior_segment": seg, "model_segment": seg, "stage": "base", "base_model": self.base_model}

        S = self._num_model_segments()
        if not (0 <= seg < 2 * S):
            raise IndexError(f"prior segment index out of range: {seg}")
        outer = getattr(self.base_model, "_o", None)
        if seg < S:
            return {"prior_segment": seg, "model_segment": seg, "stage": "stage0", "base_model": outer._stage0.base_model}
        return {"prior_segment": seg, "model_segment": seg - S, "stage": "stage1", "base_model": outer._stage1.base_model}

    def _prior_segment_stage(self, seg_idx: int) -> str:
        return str(self._prior_segment_meta(seg_idx)["stage"])

    def _prior_segment_model_segment(self, seg_idx: int) -> int:
        return int(self._prior_segment_meta(seg_idx)["model_segment"])

    def _prior_segment_ids_for_model_segment(self, model_seg_idx: int) -> list[int]:
        seg = int(model_seg_idx)
        if not self._is_stacked_composite_base_model():
            return [seg]
        S = self._num_model_segments()
        return [seg, S + seg]

    def _model_segment_global_map(self, seg_idx: int) -> torch.Tensor:
        s = int(seg_idx)
        if not self._is_stacked_composite_base_model():
            return self._single_model_segment_global_map(self.base_model, s, base_offset=0)

        outer = getattr(self.base_model, "_o", None)
        bm0 = outer._stage0.base_model
        bm1 = outer._stage1.base_model
        p0 = int(_current_full_parameter_vector(bm0).numel())
        rows = [
            self._single_model_segment_global_map(bm0, s, base_offset=0),
            self._single_model_segment_global_map(bm1, s, base_offset=p0),
        ]
        rows = [row for row in rows if row.numel()]
        if not rows:
            return torch.empty(0, device=self.device, dtype=torch.long)
        return torch.cat(rows).long()

    def _prior_segment_global_map(self, seg_idx: int) -> torch.Tensor:
        meta = self._prior_segment_meta(seg_idx)
        stage = str(meta["stage"])
        bm = meta["base_model"]
        base_offset = 0
        if stage == "stage1":
            outer = getattr(self.base_model, "_o", None)
            base_offset = int(_current_full_parameter_vector(outer._stage0.base_model).numel())
        return self._single_model_segment_global_map(bm, int(meta["model_segment"]), base_offset=base_offset)

    def _init_patch_lambdas(self) -> None:
        base = float(self.cfg.lambda_patch)
        self.state.patch_lambdas = {
            "mean": float(self.cfg.lambda_mean if self.cfg.lambda_mean is not None else base),
            "slope": float(self.cfg.lambda_slope if self.cfg.lambda_slope is not None else base),
            "quad": float(self.cfg.lambda_quad if self.cfg.lambda_quad is not None else base),
        }

    def _active_segments(self):
        segs = getattr(self.base_model, "_active_segment_indices", None)
        if segs is None:
            return torch.arange(self._num_model_segments(), device=self.device, dtype=torch.long)
        return segs.to(device=self.device, dtype=torch.long)

    def _active_list(self) -> list[int]:
        return [int(v) for v in self._active_segments().detach().cpu().tolist()]

    def _active_prior_segments(self) -> list[int]:
        active_model = self._active_list()
        active_prior: list[int] = []
        for model_seg in active_model:
            for prior_seg in self._prior_segment_ids_for_model_segment(model_seg):
                if int(self.state.accepted_steps) >= self._prior_segment_enabled_after(int(prior_seg)):
                    active_prior.append(int(prior_seg))
        return active_prior

    def _current_theta_full(self) -> torch.Tensor:
        if self._is_stacked_composite_base_model():
            outer = getattr(self.base_model, "_o", None)
            parts = [
                _current_full_parameter_vector(outer._stage0.base_model),
                _current_full_parameter_vector(outer._stage1.base_model),
            ]
            parts = [p.to(device=self.device, dtype=self.optimizer.params[0].dtype) for p in parts if p.numel()]
            if parts:
                return torch.cat(parts, dim=0)
            return torch.empty(0, device=self.device, dtype=self.optimizer.params[0].dtype)
        return _current_full_parameter_vector(self.base_model)

    def _prior_anchor_mode(self) -> str:
        mode = str(getattr(self.cfg, "prior_anchor_mode", "seed") or "seed").strip().lower()
        if mode not in {"seed", "live", "canonical"}:
            raise ValueError(f"Unknown evidence prior_anchor_mode={mode!r}")
        return mode

    def _prior_scale_mode(self) -> str:
        mode = str(getattr(self.cfg, "prior_scale_mode", "family_rms") or "family_rms").strip().lower()
        aliases = {
            "family_rms": "anchor_family_rms",
            "anchor_family_rms": "anchor_family_rms",
            "seed_family_rms": "seed_family_rms",
            "anchor_abs": "anchor_abs",
        }
        try:
            return aliases[mode]
        except KeyError as exc:
            raise ValueError(f"Unknown evidence prior_scale_mode={mode!r}") from exc

    def _flatten_seed_theta_from_base_model(self, bm) -> torch.Tensor:
        parts = [
            _flatten_piece_list(getattr(bm, "_seed_a", ())),
            _flatten_piece_list(getattr(bm, "_seed_b", ())),
            _flatten_piece_list(getattr(bm, "_seed_c", ())),
            _flatten_piece_list(getattr(bm, "_seed_K", ())),
        ]
        parts = [p.to(device=self.device, dtype=self.optimizer.params[0].dtype) for p in parts if p.numel()]
        if not parts:
            return torch.empty(0, device=self.device, dtype=self.optimizer.params[0].dtype)
        return torch.cat(parts, dim=0)

    def _seed_theta_full(self) -> torch.Tensor:
        if self._is_stacked_composite_base_model():
            outer = getattr(self.base_model, "_o", None)
            parts = [
                self._flatten_seed_theta_from_base_model(outer._stage0.base_model),
                self._flatten_seed_theta_from_base_model(outer._stage1.base_model),
            ]
            parts = [p for p in parts if p.numel()]
            if parts:
                return torch.cat(parts, dim=0)
            return torch.empty(0, device=self.device, dtype=self.optimizer.params[0].dtype)
        return self._flatten_seed_theta_from_base_model(self.base_model)

    def _prior_reference_theta(self) -> torch.Tensor:
        mode = self._prior_anchor_mode()
        if mode == "live":
            return self._current_theta_full().detach()
        if mode == "seed":
            return self._seed_theta_full().detach()
        raise RuntimeError(
            "Evidence prior_anchor_mode='canonical' requires explicit canonical anchors via "
            "on_segments_initialized(..., canonical_info=...)."
        )

    def _apply_canonical_prior_controls(self, canonical_info: dict[str, Any] | None) -> None:
        if not isinstance(canonical_info, dict):
            return

        changed = False
        for key in ("evidence_stage_alpha_scale", "prior_stage_alpha_scale", "_evidence_stage_alpha_scale"):
            raw = canonical_info.get(key, None)
            if isinstance(raw, dict):
                for stage, value in raw.items():
                    self.state.prior_stage_alpha_scale[str(stage)] = float(value)
                changed = True
                break
        for key in ("evidence_stage_enable_after_step", "prior_stage_enable_after_step", "_evidence_stage_enable_after_step"):
            raw = canonical_info.get(key, None)
            if isinstance(raw, dict):
                for stage, value in raw.items():
                    self.state.prior_stage_enable_after_step[str(stage)] = int(value)
                changed = True
                break

        for key in (
            "evidence_prior_alpha_scale_by_segment",
            "prior_alpha_scale_by_segment",
            "_evidence_prior_alpha_scale_by_segment",
        ):
            raw = canonical_info.get(key, None)
            if isinstance(raw, dict):
                for seg_idx, value in raw.items():
                    self.state.prior_segment_alpha_scale[int(seg_idx)] = float(value)
                changed = True
                break
        for key in (
            "evidence_prior_enable_after_step_by_segment",
            "prior_enable_after_step_by_segment",
            "_evidence_prior_enable_after_step_by_segment",
        ):
            raw = canonical_info.get(key, None)
            if isinstance(raw, dict):
                for seg_idx, value in raw.items():
                    self.state.prior_segment_enable_after_step[int(seg_idx)] = int(value)
                changed = True
                break
        for key in ("evidence_prior_family_group", "prior_family_group", "_evidence_prior_family_group"):
            raw = canonical_info.get(key, None)
            if isinstance(raw, dict):
                for seg_idx, value in raw.items():
                    self.state.prior_segment_family_group[int(seg_idx)] = str(value)
                changed = True
                break
        for key in ("evidence_prior_recapture_on_enable", "prior_recapture_on_enable", "_evidence_prior_recapture_on_enable"):
            raw = canonical_info.get(key, None)
            if isinstance(raw, (list, tuple, set)):
                for seg_idx in raw:
                    seg = int(seg_idx)
                    self.state.prior_segment_recapture_on_enable.add(seg)
                    self.state.prior_segment_recaptured_on_enable.discard(seg)
                changed = True
                break
        if changed:
            if self.state.prior_centers:
                self._refresh_prior_scale_diags()
            else:
                self._invalidate_prior_scale_caches()

    def _prior_stage_scale(self, stage: str) -> float:
        return float(self.state.prior_stage_alpha_scale.get(str(stage), 1.0))

    def _prior_stage_enabled_after(self, stage: str) -> int:
        return int(self.state.prior_stage_enable_after_step.get(str(stage), 0))

    def _prior_stage_enabled(self, stage: str) -> bool:
        return int(self.state.accepted_steps) >= self._prior_stage_enabled_after(stage)

    def _prior_segment_scale(self, seg_idx: int) -> float:
        seg = int(seg_idx)
        if seg in self.state.prior_segment_alpha_scale:
            return float(self.state.prior_segment_alpha_scale[seg])
        return self._prior_stage_scale(self._prior_segment_stage(seg))

    def _prior_segment_enabled_after(self, seg_idx: int) -> int:
        seg = int(seg_idx)
        if seg in self.state.prior_segment_enable_after_step:
            return int(self.state.prior_segment_enable_after_step[seg])
        return self._prior_stage_enabled_after(self._prior_segment_stage(seg))

    def _prior_segment_family_prefix(self, seg_idx: int) -> str | None:
        seg = int(seg_idx)
        if seg in self.state.prior_segment_family_group:
            return str(self.state.prior_segment_family_group[seg])
        stage = self._prior_segment_stage(seg)
        return None if stage == "base" else stage

    def _model_segment_alpha(self, seg_idx: int) -> float:
        vals = [float(self.segment_alpha(prior_seg)) for prior_seg in self._prior_segment_ids_for_model_segment(seg_idx)]
        return max(vals) if vals else 0.0

    def _single_model_segment_family_layout(self, bm, *, family_prefix: str | None = None) -> list[tuple[str, int]]:
        family_specs = []
        if int(getattr(bm, "Na", 0)) > 0:
            family_specs.append(((f"{family_prefix}.a" if family_prefix else "a"), int(bm.Na)))
        if int(getattr(bm, "Nb", 0)) > 0:
            family_specs.append(((f"{family_prefix}.b" if family_prefix else "b"), int(bm.Nb)))
        if int(getattr(bm, "Nc", 0)) > 0:
            family_specs.append(((f"{family_prefix}.c" if family_prefix else "c"), int(bm.Nc)))
        if int(getattr(bm, "NK", 0)) > 0:
            family_specs.append(((f"{family_prefix}.K" if family_prefix else "K"), int(bm.NK)))
        layout: list[tuple[str, int]] = []
        for _ in range(int(bm.Nout_size)):
            layout.extend(family_specs)
        return layout

    def _segment_local_family_layout(self, seg_idx: int) -> list[tuple[str, int]]:
        meta = self._prior_segment_meta(seg_idx)
        prefix = self._prior_segment_family_prefix(int(seg_idx))
        return self._single_model_segment_family_layout(meta["base_model"], family_prefix=prefix)

    def _family_rms_from_local_vectors(self, local_vectors) -> dict[str, float]:
        accum: dict[str, list[torch.Tensor]] = {}
        items = local_vectors.items() if isinstance(local_vectors, dict) else local_vectors
        for seg_idx, vec in items:
            layout = self._segment_local_family_layout(int(seg_idx))
            if not layout:
                continue
            local = torch.as_tensor(vec, device=self.device, dtype=torch.float64).flatten()
            off = 0
            for family, width in layout:
                if width > 0:
                    accum.setdefault(family, []).append(local[off:off + width])
                off += width
        family_rms: dict[str, float] = {}
        for family, chunks in accum.items():
            flats = [chunk.reshape(-1) for chunk in chunks if int(chunk.numel()) > 0]
            if not flats:
                continue
            vec = torch.cat(flats, dim=0)
            family_rms[family] = float(torch.sqrt(torch.mean(vec.square())).item())
        return family_rms

    def _compute_seed_family_rms(self) -> dict[str, float]:
        family_rms: dict[str, float] = {}
        for stage_name, bm in self._stage_models():
            prefix = None if stage_name == "base" else stage_name
            for family, attr in (("a", "_seed_a"), ("b", "_seed_b"), ("c", "_seed_c"), ("K", "_seed_K")):
                flats = [
                    torch.as_tensor(piece, device=self.device, dtype=torch.float64).reshape(-1)
                    for piece in getattr(bm, attr, ())
                    if torch.is_tensor(piece) and piece.numel()
                ]
                if not flats:
                    continue
                vec = torch.cat(flats, dim=0)
                key = family if prefix is None else f"{prefix}.{family}"
                family_rms[key] = float(torch.sqrt(torch.mean(vec.square())).item())
        return family_rms

    def _current_anchor_family_rms(self) -> dict[str, float]:
        mode = self._prior_scale_mode()
        if mode == "seed_family_rms":
            return dict(self._seed_family_rms)
        if mode == "anchor_family_rms":
            family_rms = self._family_rms_from_local_vectors(self.state.prior_centers.items())
            if family_rms:
                return family_rms
            if self._prior_anchor_mode() == "canonical":
                raise ValueError(
                    "Evidence prior_anchor_mode='canonical' requires canonical anchors before "
                    "anchor-based prior scales can be computed."
                )
            return dict(self._seed_family_rms)
        return {}

    def _segment_precision_diag(
        self,
        seg_idx: int,
        center: torch.Tensor,
        *,
        family_rms: dict[str, float] | None = None,
    ) -> torch.Tensor:
        rel = float(self.cfg.prior_rel_scale)
        abs_scale = float(self.cfg.prior_abs_scale)
        eps = torch.finfo(torch.float64).eps
        mode = self._prior_scale_mode()

        if mode == "anchor_abs":
            scale_sq = (rel * center.abs()).square() + abs_scale * abs_scale
            return scale_sq.clamp_min(eps).reciprocal()

        layout = self._segment_local_family_layout(int(seg_idx))
        if not layout:
            return torch.empty(0, device=self.device, dtype=torch.float64)

        if family_rms is None:
            family_rms = self._current_anchor_family_rms()

        pieces = []
        for family, width in layout:
            rms = float(family_rms.get(family, 0.0))
            scale_sq = (rel * rms) ** 2 + abs_scale * abs_scale
            precision = 1.0 / max(scale_sq, eps)
            pieces.append(torch.full((width,), precision, device=self.device, dtype=torch.float64))
        return torch.cat(pieces, dim=0)

    def _local_vec_from_theta(self, theta_full: torch.Tensor, gmap: torch.Tensor) -> torch.Tensor:
        return theta_full.index_select(0, gmap.to(theta_full.device, dtype=torch.long))

    def _segment_local_vec_from_theta(self, theta_full: torch.Tensor, seg_idx: int) -> torch.Tensor:
        return self._local_vec_from_theta(theta_full, self.segment_maps[int(seg_idx)])

    def _model_segment_local_vec_from_theta(self, theta_full: torch.Tensor, seg_idx: int) -> torch.Tensor:
        return self._local_vec_from_theta(theta_full, self.model_segment_maps[int(seg_idx)])

    def _concat_prior_block_tensors_for_model_segment(self, model_seg_idx: int, getter, *, dtype=None, device=None) -> torch.Tensor:
        parts = []
        for prior_seg in self._prior_segment_ids_for_model_segment(int(model_seg_idx)):
            val = getter(int(prior_seg))
            ten = torch.as_tensor(val)
            if device is not None or dtype is not None:
                ten = ten.to(device=device if device is not None else ten.device, dtype=dtype if dtype is not None else ten.dtype)
            parts.append(ten.reshape(-1))
        if not parts:
            dev = self.device if device is None else device
            dt = torch.float64 if dtype is None else dtype
            return torch.empty(0, device=dev, dtype=dt)
        return torch.cat(parts, dim=0)

    def _model_segment_prior_center(self, model_seg_idx: int, *, dtype=None, device=None) -> torch.Tensor:
        return self._concat_prior_block_tensors_for_model_segment(int(model_seg_idx), self.prior_center, dtype=dtype, device=device)

    def _model_segment_prior_scale_diag(self, model_seg_idx: int, *, dtype=None, device=None) -> torch.Tensor:
        return self._concat_prior_block_tensors_for_model_segment(int(model_seg_idx), self.prior_scale_diag, dtype=dtype, device=device)

    def _model_segment_prior_precision_diag(self, model_seg_idx: int, *, clamp_alpha: bool = False, dtype=None, device=None) -> torch.Tensor:
        parts = []
        dt = torch.float64 if dtype is None else dtype
        dev = self.device if device is None else device
        for prior_seg in self._prior_segment_ids_for_model_segment(int(model_seg_idx)):
            alpha = float(self.segment_alpha(int(prior_seg)))
            if clamp_alpha:
                alpha = max(alpha, float(self.cfg.alpha_min))
            scale_diag = self.prior_scale_diag(int(prior_seg)).to(device=dev, dtype=dt)
            parts.append(scale_diag * alpha)
        if not parts:
            return torch.empty(0, device=dev, dtype=dt)
        return torch.cat(parts, dim=0)

    def _invalidate_prior_scale_caches(self) -> None:
        self._prior_scale_version += 1
        self._logdet_p_cache_key = None
        self._logdet_p_cache_value = None
        self._objective_terms_cache_key = None
        self._objective_terms_cache_value = None
        self._local_gamma_cache_key = None
        self._local_gamma_cache_value = None

    def _refresh_prior_scale_diags(self) -> None:
        family_rms = self._current_anchor_family_rms()
        self.state.prior_scale_diag = {
            int(seg_idx): self._segment_precision_diag(int(seg_idx), center, family_rms=family_rms).clamp_min(
                torch.finfo(torch.float64).eps
            )
            for seg_idx, center in self.state.prior_centers.items()
        }
        self._invalidate_prior_scale_caches()

    def _set_prior_anchors_from_theta(self, prior_indices, theta_full: torch.Tensor, *, overwrite: bool = False) -> None:
        theta_ref = torch.as_tensor(theta_full, device=self.device, dtype=self.optimizer.params[0].dtype)
        changed = False
        for seg_idx in prior_indices:
            seg = int(seg_idx)
            if (not overwrite) and (seg in self.state.prior_centers):
                continue
            center = self._segment_local_vec_from_theta(theta_ref.detach(), seg).to(dtype=torch.float64).clone()
            self.state.prior_centers[seg] = center
            changed = True
        if changed:
            self._refresh_prior_scale_diags()

    def _set_prior_anchor_from_theta(self, seg_idx: int, theta_full: torch.Tensor, *, overwrite: bool = False) -> None:
        self._set_prior_anchors_from_theta([int(seg_idx)], theta_full, overwrite=overwrite)

    def _record_prior_anchor(self, seg_idx: int, *, overwrite: bool = False) -> None:
        theta_full = self._prior_reference_theta()
        self._set_prior_anchor_from_theta(int(seg_idx), theta_full, overwrite=overwrite)

    def _expand_model_indices_to_prior_indices(self, indices) -> list[int]:
        if torch.is_tensor(indices):
            model_idxs = [int(v) for v in indices.detach().cpu().tolist()]
        else:
            model_idxs = [int(v) for v in indices]
        prior_idxs: list[int] = []
        for seg_idx in model_idxs:
            prior_idxs.extend(int(v) for v in self._prior_segment_ids_for_model_segment(seg_idx))
        return prior_idxs

    def _missing_canonical_anchor_message(self, seg_idx: int) -> str:
        return (
            "Evidence prior_anchor_mode='canonical' has no captured anchor for "
            f"prior segment {int(seg_idx)}. Run canonical initialization first and call "
            "evidence_controller.on_segments_initialized(..., canonical_info=...)."
        )

    def _init_segment_priors(self) -> None:
        for seg_idx in self._all_prior_segment_ids():
            self.state.segment_alphas[int(seg_idx)] = float(self.cfg.segment_alpha_init)
        if self._prior_anchor_mode() == "canonical":
            return
        seed_theta = self._prior_reference_theta()
        self._set_prior_anchors_from_theta(self._all_prior_segment_ids(), seed_theta, overwrite=True)

    def _build_patch_operators(self):
        builder = PatchStencilBuilder(
            k=int(self.cfg.patch_k),
            include_mean=bool(self.cfg.patch_include_mean),
            include_slope=bool(self.cfg.patch_include_slope),
            include_quad=bool(self.cfg.patch_include_quad),
            coverage_normalize=bool(self.cfg.patch_coverage_normalize),
        )
        cache = self._build_data_cache()
        x_geom = cache.get("x", None)
        if x_geom is None and isinstance(cache.get("provider", None), dict):
            x_geom = cache["provider"].get("x", None)
        if x_geom is None:
            x_geom = self.full_data[0]
        x_geom = torch.as_tensor(x_geom, device=self.device)
        if x_geom.ndim == 1:
            x_geom = x_geom.unsqueeze(-1)
        elif x_geom.ndim > 2:
            x_geom = x_geom.reshape(-1, x_geom.shape[-1])
        if int(x_geom.shape[0]) != int(self.full_data[0].shape[0]):
            raise ValueError(
                "Evidence patch geometry must preserve dataset row order. "
                f"Got transformed x with {int(x_geom.shape[0])} rows for "
                f"{int(self.full_data[0].shape[0])} observations."
            )
        return builder.build(x_geom.detach().to(dtype=torch.float64))

    def _build_modules(self):
        modules = []
        shared_patch_cache: dict[str, Any] = {}
        self.patch_operators = self._build_patch_operators()
        if self.patch_operators:
            provider = PatchResidualProvider(
                self.data_provider,
                operators={family: op.to(device=self.device) for family, op in self.patch_operators.items()},
                full_data=self.full_data,
                lambda_getter=self.patch_lambda,
                shared_base_cache=shared_patch_cache,
            )
            modules.append(
                ResidualsModule(
                    [provider],
                    dataloader=None,
                    device=self.device,
                    normalization="sum",
                    weight=self._evidence_module_weight(),
                )
            )
        prior_provider = PriorResidualProvider(
            self.data_provider,
            segment_maps=self.segment_maps,
            alpha_getter=self.segment_alpha,
            center_getter=self.prior_center,
            scale_diag_getter=self.prior_scale_diag,
            active_segments_getter=self._active_prior_segments,
            block_segments_expander=self._expand_model_indices_to_prior_indices,
        )
        modules.append(
            ResidualsModule(
                [prior_provider],
                dataloader=None,
                device=self.device,
                normalization="sum",
                weight=self._evidence_module_weight(),
            )
        )
        return modules

    def augmented_modules(self, residual_modules):
        return list(residual_modules) + list(self.evidence_modules)

    def patch_lambda(self, family: str) -> float:
        return float(self.state.patch_lambdas.get(str(family), 0.0))

    def global_prior_alpha_scale(self) -> float:
        return max(0.0, float(self.state.prior_global_alpha_scale))

    def set_global_prior_alpha_scale(self, value: float, *, sync: bool = True) -> None:
        value_f = max(0.0, float(value))
        old = float(self.state.prior_global_alpha_scale)
        if abs(value_f - old) <= 1e-12 * max(1.0, abs(old), abs(value_f)):
            return
        self.state.prior_global_alpha_scale = value_f
        self.state.prior_decay_scale = value_f
        try:
            self.optimizer.state["evidence_prior_alpha_scale_changed"] = True
        except Exception:
            pass
        if sync:
            self._sync_state_to_optimizer()

    def _prior_decay_bounds(self) -> tuple[int, int] | None:
        start = getattr(self.cfg, "prior_decay_start_iter", None)
        end = getattr(self.cfg, "prior_decay_end_iter", None)
        if start is None and end is None:
            return None
        start_i = 0 if start is None else max(0, int(start))
        end_i = start_i if end is None else max(0, int(end))
        if end_i < start_i:
            raise ValueError(
                "Evidence prior decay requires prior_decay_end_iter >= "
                f"prior_decay_start_iter, got {end_i} < {start_i}."
            )
        return start_i, end_i

    def prior_decay_enabled(self) -> bool:
        return self._prior_decay_bounds() is not None

    def prior_decay_scale_at(self, iteration: int) -> float:
        bounds = self._prior_decay_bounds()
        if bounds is None:
            return self.global_prior_alpha_scale()
        start, end = bounds
        it = int(iteration)
        final = max(0.0, float(getattr(self.cfg, "prior_decay_final_scale", 0.0)))
        if it < start:
            return 1.0
        if end <= start or it >= end:
            return final
        t = min(1.0, max(0.0, float(it - start) / float(end - start)))
        shape = str(getattr(self.cfg, "prior_decay_shape", "cosine") or "cosine").strip().lower()
        if shape == "linear":
            mult = 1.0 - t
        elif shape == "smoothstep":
            mult = 1.0 - t * t * (3.0 - 2.0 * t)
        elif shape == "cosine":
            mult = 0.5 * (1.0 + math.cos(math.pi * t))
        else:
            raise ValueError(f"Unknown evidence prior_decay_shape={shape!r}")
        return final + (1.0 - final) * mult

    def apply_prior_decay_schedule(self, iteration: int, *, sync: bool = True) -> bool:
        if not self.prior_decay_enabled():
            return False
        value = self.prior_decay_scale_at(int(iteration))
        old = self.global_prior_alpha_scale()
        self.state.prior_decay_iteration = int(iteration)
        self.state.prior_decay_scale = float(value)
        changed = abs(float(value) - old) > 1e-12 * max(1.0, abs(old), abs(float(value)))
        if changed:
            self.set_global_prior_alpha_scale(value, sync=False)
        if sync:
            self._sync_state_to_optimizer()
        self.optimizer.state["evidence_prior_decay"] = {
            "iteration": int(iteration),
            "scale": float(value),
            "changed": bool(changed),
            "complete": bool(self.prior_decay_complete()),
        }
        return bool(changed)

    def prior_decay_complete(self) -> bool:
        bounds = self._prior_decay_bounds()
        if bounds is None:
            return True
        _start, end = bounds
        if self.state.prior_decay_iteration is None:
            return False
        return int(self.state.prior_decay_iteration) >= int(end)

    def segment_alpha(self, seg_idx: int) -> float:
        seg = int(seg_idx)
        base_alpha = float(self.state.segment_alphas.get(seg, self.cfg.segment_alpha_init))
        if int(self.state.accepted_steps) < self._prior_segment_enabled_after(seg):
            return 0.0
        return base_alpha * self._prior_segment_scale(seg) * self.global_prior_alpha_scale()

    def prior_center(self, seg_idx: int) -> torch.Tensor:
        if int(seg_idx) not in self.state.prior_centers:
            if self._prior_anchor_mode() == "canonical":
                raise ValueError(self._missing_canonical_anchor_message(seg_idx))
            self._record_prior_anchor(int(seg_idx), overwrite=True)
        return self.state.prior_centers[int(seg_idx)]

    def prior_scale_diag(self, seg_idx: int) -> torch.Tensor:
        if int(seg_idx) not in self.state.prior_scale_diag:
            if self._prior_anchor_mode() == "canonical":
                raise ValueError(self._missing_canonical_anchor_message(seg_idx))
            self._record_prior_anchor(int(seg_idx), overwrite=True)
        return self.state.prior_scale_diag[int(seg_idx)]

    def on_active_segments_changed(self, active_indices) -> None:
        if self._prior_anchor_mode() == "live":
            for seg_idx in self._expand_model_indices_to_prior_indices(active_indices):
                self._record_prior_anchor(seg_idx, overwrite=False)
        self._sync_state_to_optimizer()

    def capture_prior_anchors(
        self,
        indices=None,
        *,
        canonical_info: dict[str, Any] | None = None,
        source: str = "current",
        overwrite: bool = True,
    ) -> None:
        if canonical_info is not None:
            self.optimizer.state["evidence_last_canonical_info"] = canonical_info
            self._apply_canonical_prior_controls(canonical_info)

        if indices is None:
            prior_indices = self._all_prior_segment_ids()
        else:
            prior_indices = self._expand_model_indices_to_prior_indices(indices)

        source_mode = str(source or "current").strip().lower()
        if source_mode in {"current", "live"}:
            theta_ref = self._current_theta_full().detach()
        elif source_mode == "seed":
            theta_ref = self._seed_theta_full().detach()
        elif source_mode == "reference":
            theta_ref = self._prior_reference_theta()
        else:
            raise ValueError(f"Unknown evidence anchor capture source={source!r}")

        self._set_prior_anchors_from_theta(prior_indices, theta_ref, overwrite=overwrite)
        self._sync_state_to_optimizer()

    def on_segments_initialized(self, indices, canonical_info: dict[str, Any] | None = None) -> None:
        if self._prior_anchor_mode() in {"live", "canonical"}:
            self.capture_prior_anchors(indices, canonical_info=canonical_info, source="current", overwrite=True)
            return
        if canonical_info is not None:
            self.optimizer.state["evidence_last_canonical_info"] = canonical_info
            self._apply_canonical_prior_controls(canonical_info)
        self._sync_state_to_optimizer()

    def on_segment_reseeded(self, seg_idx: int) -> None:
        if self._prior_anchor_mode() == "live":
            self.capture_prior_anchors([int(seg_idx)], source="current", overwrite=True)
            return
        self._sync_state_to_optimizer()

    def _build_data_cache(self):
        x, y, y_sigma = self.full_data
        return self.data_provider.build_cache((x, y, y_sigma))

    def _standardized_residual_from_cache(self, cache) -> tuple[torch.Tensor, torch.Tensor]:
        x, y, _ = self.full_data
        r = self.data_provider.residuals(cache, (x, y), track_grad=False)
        if r.ndim == 1:
            r = r.unsqueeze(-1)
        sigma = _normalize_sigma_like(cache, r)
        return (r / sigma).to(dtype=torch.float64), sigma

    def _base_standardized_residual(self) -> torch.Tensor:
        return self.objective_terms(include_private=True)["_z"]

    def _set_active_segments_direct(self, active_indices) -> torch.Tensor:
        active_t = torch.as_tensor(active_indices, device=self.device, dtype=torch.long)
        self.base_model._active_segment_indices = active_t
        for pr in self.segmented_providers:
            pr.segments = active_t
        return active_t

    @torch.no_grad()
    def _load_segment_local_vec(self, seg_idx: int, local_vec: torch.Tensor) -> None:
        if self._is_stacked_composite_base_model():
            self._load_composite_segment_local_vec(seg_idx, local_vec)
            return

        bm = self.base_model
        seg = int(seg_idx)
        vec = torch.as_tensor(local_vec, device=self.device, dtype=self.optimizer.params[0].dtype).flatten()
        Nout = int(bm.Nout_size)
        Na = int(getattr(bm, "Na", 0))
        Nb = int(getattr(bm, "Nb", 0))
        Nc = int(getattr(bm, "Nc", 0))
        NK = int(getattr(bm, "NK", 0))
        off = 0

        piece_specs = []
        if getattr(bm, "a_size", 0):
            piece_specs.append(("a_pieces_fixed", Na))
        if getattr(bm, "b_size", 0):
            piece_specs.append(("b_pieces_fixed", Nb))
        if getattr(bm, "c_size", 0):
            piece_specs.append(("c_pieces_fixed", Nc))
        if getattr(bm, "K_size", 0):
            piece_specs.append(("K_pieces_fixed", NK))

        flat_pieces = {}
        for piece_attr, _size_per_out in piece_specs:
            piece = getattr(bm, piece_attr)[seg]
            flat_pieces[piece_attr] = piece.detach().flatten().clone()

        # Consume the local vector in the same output-major ordering used by
        # _segment_global_map() and _segment_local_vec_from_theta().
        for d in range(Nout):
            for piece_attr, size_per_out in piece_specs:
                if size_per_out <= 0:
                    continue
                n = int(size_per_out)
                flat = flat_pieces[piece_attr]
                flat[d * n : (d + 1) * n] = vec[off : off + n].to(device=flat.device, dtype=flat.dtype)
                off += n

        for piece_attr, _size_per_out in piece_specs:
            piece = getattr(bm, piece_attr)[seg]
            piece.copy_(flat_pieces[piece_attr].view_as(piece))

        if off != int(vec.numel()):
            raise ValueError(
                f"Segment {seg} local vector length mismatch: consumed {off}, expected {int(vec.numel())}"
            )
        commit_fixed = getattr(bm, "commit_fixed_parameters_to_fit_", None)
        if callable(commit_fixed):
            commit_fixed()
        elif hasattr(bm, "_refresh_parameters_from_fixed"):
            bm._refresh_parameters_from_fixed()

    @torch.no_grad()
    def _load_composite_segment_local_vec(self, seg_idx: int, local_vec: torch.Tensor) -> None:
        outer = getattr(self.base_model, "_o", None)
        if outer is None:
            raise RuntimeError("Composite segment load requested for a non-composite base model")
        stage_models = [outer._stage0.base_model, outer._stage1.base_model]
        seg = int(seg_idx)
        vec = torch.as_tensor(local_vec, device=self.device, dtype=self.optimizer.params[0].dtype).flatten()
        off = 0

        for stage_bm in stage_models:
            piece_specs = []
            if getattr(stage_bm, "a_size", 0):
                piece_specs.append(("a_pieces_fixed", int(getattr(stage_bm, "Na", 0))))
            if getattr(stage_bm, "b_size", 0):
                piece_specs.append(("b_pieces_fixed", int(getattr(stage_bm, "Nb", 0))))
            if getattr(stage_bm, "c_size", 0):
                piece_specs.append(("c_pieces_fixed", int(getattr(stage_bm, "Nc", 0))))
            if getattr(stage_bm, "K_size", 0):
                piece_specs.append(("K_pieces_fixed", int(getattr(stage_bm, "NK", 0))))

            flat_pieces = {}
            for piece_attr, _size_per_out in piece_specs:
                piece = getattr(stage_bm, piece_attr)[seg]
                flat_pieces[piece_attr] = piece.detach().flatten().clone()

            for d in range(int(stage_bm.Nout_size)):
                for piece_attr, size_per_out in piece_specs:
                    if size_per_out <= 0:
                        continue
                    n = int(size_per_out)
                    flat = flat_pieces[piece_attr]
                    flat[d * n : (d + 1) * n] = vec[off : off + n].to(
                        device=flat.device,
                        dtype=flat.dtype,
                    )
                    off += n

            for piece_attr, _size_per_out in piece_specs:
                piece = getattr(stage_bm, piece_attr)[seg]
                piece.copy_(flat_pieces[piece_attr].view_as(piece))

        if off != int(vec.numel()):
            raise ValueError(
                f"Composite segment {seg} local vector length mismatch: consumed {off}, "
                f"expected {int(vec.numel())}"
            )
        for stage_bm in stage_models:
            commit_fixed = getattr(stage_bm, "commit_fixed_parameters_to_fit_", None)
            if callable(commit_fixed):
                commit_fixed()
            elif hasattr(stage_bm, "_refresh_parameters_from_fixed"):
                stage_bm._refresh_parameters_from_fixed()
        commit_composite = getattr(self.base_model, "commit_fixed_parameters_to_fit_", None)
        if callable(commit_composite):
            commit_composite()
        elif hasattr(self.base_model, "_refresh_parameters_from_fixed"):
            self.base_model._refresh_parameters_from_fixed()

    @contextmanager
    def _temporary_segment_scope(
        self,
        *,
        active_indices=None,
        segment_overrides: dict[int, torch.Tensor] | None = None,
    ):
        prev_active = self._active_segments().detach().clone()
        prev_provider_segments = {
            id(pr): None if getattr(pr, "segments", None) is None else pr.segments.detach().clone()
            for pr in self.segmented_providers
        }
        segment_overrides = {int(k): v for k, v in (segment_overrides or {}).items()}
        prev_vectors = {}
        if segment_overrides:
            theta_prev = self._current_theta_full().detach()
            for seg_idx in segment_overrides:
                prev_vectors[int(seg_idx)] = self._model_segment_local_vec_from_theta(theta_prev, int(seg_idx)).clone()

        try:
            if active_indices is not None:
                self._set_active_segments_direct(active_indices)
            for seg_idx, local_vec in segment_overrides.items():
                self._load_segment_local_vec(int(seg_idx), local_vec)
            commit_fixed = getattr(self.base_model, "commit_fixed_parameters_to_fit_", None)
            if segment_overrides and callable(commit_fixed):
                commit_fixed()
            elif segment_overrides and hasattr(self.base_model, "_refresh_parameters_from_fixed"):
                self.base_model._refresh_parameters_from_fixed()
            yield
        finally:
            self.base_model._active_segment_indices = prev_active.to(device=self.device, dtype=torch.long)
            for pr in self.segmented_providers:
                prev_seg = prev_provider_segments[id(pr)]
                pr.segments = None if prev_seg is None else prev_seg.to(device=self.device, dtype=torch.long)
            for seg_idx, local_vec in prev_vectors.items():
                self._load_segment_local_vec(int(seg_idx), local_vec)
            commit_fixed = getattr(self.base_model, "commit_fixed_parameters_to_fit_", None)
            if callable(commit_fixed):
                commit_fixed()
            elif hasattr(self.base_model, "_refresh_parameters_from_fixed"):
                self.base_model._refresh_parameters_from_fixed()

    @contextmanager
    def _preserve_metrics_state(self):
        had_metrics = "evidence_metrics" in self.optimizer.state
        prev_metrics = self.optimizer.state.get("evidence_metrics")
        prev_last = self.state.last_metrics
        prev_ctrl_state = self.optimizer.state.get("evidence_controller_state")
        try:
            yield
        finally:
            self.state.last_metrics = prev_last
            if had_metrics:
                self.optimizer.state["evidence_metrics"] = prev_metrics
            else:
                self.optimizer.state.pop("evidence_metrics", None)
            if prev_ctrl_state is not None:
                self.optimizer.state["evidence_controller_state"] = prev_ctrl_state
            else:
                self._sync_state_to_optimizer()

    def _apply_Q(self, v: torch.Tensor) -> torch.Tensor:
        base = v.to(device=self.device, dtype=torch.float64)
        out = base.clone()
        for family, op in self.patch_operators.items():
            lam = float(self.patch_lambda(family))
            if lam <= 0.0:
                continue
            out = out + lam * op.to(device=base.device, dtype=torch.float64).gram_matvec(base)
        return out

    def _segment_standardized_jacobian(self, cache, sigma: torch.Tensor, seg_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        gmap = self.model_segment_maps[int(seg_idx)].to(device=self.device)
        n_params = int(self.data_provider.num_parameters())
        sigma = sigma.to(device=self.device, dtype=self.optimizer.params[0].dtype)
        cols = []
        qcols = []
        for param_idx in gmap.tolist():
            v = torch.zeros(n_params, device=self.device, dtype=self.optimizer.params[0].dtype)
            v[int(param_idx)] = 1.0
            jv = self.data_provider.jvp(cache, v, out_dim=None)
            if jv.ndim == 1:
                jv = jv.unsqueeze(-1)
            jstd = (jv / sigma).to(dtype=torch.float64)
            cols.append(jstd.reshape(-1))
            qcols.append(self._apply_Q(jstd).reshape(-1))
        if not cols:
            empty = torch.empty(0, 0, device=self.device, dtype=torch.float64)
            return empty, empty
        return torch.stack(cols, dim=1), torch.stack(qcols, dim=1)

    def _solve_spd(self, H: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        eye = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
        scale = max(1.0, float(torch.diagonal(H).abs().max().item()))
        for mult in (0.0, 1e-10, 1e-8, 1e-6):
            H_try = H if mult == 0.0 else H + (mult * scale) * eye
            chol, info = torch.linalg.cholesky_ex(H_try)
            if int(info.item()) == 0:
                sol = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
                return sol, chol
        raise RuntimeError("Unable to stabilize local SPD solve for evidence scoring")

    def segment_local_evidence(self, seg_idx: int, *, use_live_state: bool | None = None) -> dict[str, Any]:
        seg = int(seg_idx)
        active = self._active_list()
        is_active = seg in set(active)
        if use_live_state is None:
            use_live_state = is_active

        active_eval = sorted(set(active) | {seg})
        overrides = None
        if not bool(use_live_state):
            overrides = {
                seg: self._model_segment_prior_center(seg, device=self.device, dtype=self.optimizer.params[0].dtype)
            }

        with self._temporary_segment_scope(active_indices=active_eval, segment_overrides=overrides):
            cache = self._build_data_cache()
            z, sigma = self._standardized_residual_from_cache(cache)
            zq = self._apply_Q(z).reshape(-1)
            J, QJ = self._segment_standardized_jacobian(cache, sigma, seg)
            d_local = int(J.shape[1])
            if d_local <= 0:
                return {
                    "segment": seg,
                    "gain": 0.0,
                    "quad_gain": 0.0,
                    "logdet_ratio": 0.0,
                    "alpha": float(self._model_segment_alpha(seg)),
                    "gamma": 0.0,
                    "n_params": 0,
                    "used_live_state": bool(use_live_state),
                    "active_context": active_eval,
                }

            g = J.mT @ zq
            B = J.mT @ QJ
            prior_prec_diag = self._model_segment_prior_precision_diag(seg, clamp_alpha=True, device=self.device, dtype=torch.float64)
            H = B + torch.diag(prior_prec_diag)
            step, chol = self._solve_spd(H, g)
            quad_gain = 0.5 * float(torch.dot(g, step).item())
            logdet_H = float(2.0 * torch.log(torch.diagonal(chol)).sum().item())
            logdet_P = float(torch.log(prior_prec_diag.clamp_min(torch.finfo(prior_prec_diag.dtype).eps)).sum().item())
            logdet_ratio = logdet_H - logdet_P
            H_inv = torch.cholesky_inverse(chol)
            gamma = float(d_local - torch.dot(prior_prec_diag, torch.diagonal(H_inv)).item())

            theta_local = self._model_segment_local_vec_from_theta(self._current_theta_full().detach(), seg).to(dtype=torch.float64)
            center = self._model_segment_prior_center(seg, device=theta_local.device, dtype=theta_local.dtype)
            delta = theta_local - center
            prior_quad = 0.5 * float(torch.dot(prior_prec_diag, delta.square()).item())
            alpha_by_prior = {
                int(prior_seg): float(self.segment_alpha(int(prior_seg)))
                for prior_seg in self._prior_segment_ids_for_model_segment(seg)
            }

            return {
                "segment": seg,
                "gain": quad_gain - 0.5 * logdet_ratio,
                "quad_gain": quad_gain,
                "logdet_ratio": logdet_ratio,
                "logdet_H_local": logdet_H,
                "logdet_P_local": logdet_P,
                "alpha": float(self._model_segment_alpha(seg)),
                "alpha_by_prior_segment": alpha_by_prior,
                "gamma": gamma,
                "prior_quad": prior_quad,
                "n_params": d_local,
                "used_live_state": bool(use_live_state),
                "active_context": active_eval,
            }

    def _default_candidate_pool(self) -> list[int]:
        active = set(self._active_list())
        mode = str(getattr(self.cfg, "candidate_pool_mode", "never_active")).strip().lower()
        if mode == "dormant":
            return [seg for seg in range(self._num_model_segments()) if seg not in active]
        if mode in {"phase_window", "default", "contiguous"}:
            return []
        ever = getattr(self.base_model, "_ever_active", None)
        if ever is None:
            return [seg for seg in range(self._num_model_segments()) if seg not in active]
        return [
            seg
            for seg in range(self._num_model_segments())
            if seg not in active and not bool(ever[int(seg)].item())
        ]

    def rank_candidate_segments(self, candidate_indices=None, top_k: int | None = None) -> list[dict[str, Any]]:
        candidates = self._default_candidate_pool() if candidate_indices is None else [int(v) for v in candidate_indices]
        active = set(self._active_list())
        candidates = [seg for seg in candidates if seg not in active]
        max_eval = int(getattr(self.cfg, "candidate_max_evaluations", 0) or 0)
        if max_eval > 0:
            candidates = candidates[:max_eval]

        ranked: list[dict[str, Any]] = []
        for seg_idx in candidates:
            try:
                ranked.append(self.segment_local_evidence(int(seg_idx), use_live_state=False))
            except Exception as exc:
                ranked.append(
                    {
                        "segment": int(seg_idx),
                        "gain": float("-inf"),
                        "error": str(exc),
                    }
                )

        ranked.sort(key=lambda item: (-float(item.get("gain", float("-inf"))), int(item["segment"])))
        if top_k is not None:
            ranked = ranked[: int(top_k)]
        self.optimizer.state["evidence_candidate_ranking"] = ranked
        return ranked

    def suggest_activation_segments(self, candidate_indices=None, k: int | None = None) -> list[int]:
        ranked = self.rank_candidate_segments(candidate_indices=candidate_indices, top_k=None)
        k = len(ranked) if k is None else max(0, int(k))
        min_gain = float(getattr(self.cfg, "candidate_min_gain", float("-inf")))
        selected = [int(item["segment"]) for item in ranked if float(item.get("gain", float("-inf"))) >= min_gain][:k]
        if len(selected) < k:
            for item in ranked:
                seg = int(item["segment"])
                if seg in selected:
                    continue
                selected.append(seg)
                if len(selected) >= k:
                    break
        self.optimizer.state["evidence_activation_suggestions"] = {
            "selected": selected,
            "ranking": ranked,
        }
        return selected

    def _prior_quad(self) -> tuple[float, dict[int, float]]:
        theta = self._current_theta_full().detach().to(dtype=torch.float64)
        total = 0.0
        by_seg: dict[int, float] = {}
        for seg_idx in self._active_prior_segments():
            alpha = float(self.segment_alpha(seg_idx))
            if alpha <= 0.0:
                continue
            gmap = self.segment_maps[int(seg_idx)].to(theta.device)
            center = self.prior_center(int(seg_idx)).to(theta.device)
            scale_diag = self.prior_scale_diag(int(seg_idx)).to(theta.device)
            delta = theta.index_select(0, gmap) - center
            quad = float((scale_diag * (delta * delta)).sum().item())
            val = alpha * quad
            total += val
            model_seg = int(self._prior_segment_model_segment(int(seg_idx)))
            by_seg[model_seg] = float(by_seg.get(model_seg, 0.0) + val)
        return total, by_seg

    def _logdet_P(self) -> float:
        active_list = tuple(sorted(int(seg) for seg in self._active_prior_segments() if float(self.segment_alpha(seg)) > 0.0))
        if not active_list:
            return 0.0
        alpha_key = tuple(
            (seg_idx, max(float(self.segment_alpha(seg_idx)), float(self.cfg.alpha_min)))
            for seg_idx in active_list
        )
        cache_key = (self._prior_scale_version, active_list, alpha_key)
        if self._logdet_p_cache_key == cache_key and self._logdet_p_cache_value is not None:
            return self._logdet_p_cache_value
        total = 0.0
        for seg_idx in active_list:
            alpha = max(float(self.segment_alpha(seg_idx)), float(self.cfg.alpha_min))
            scale_diag = self.prior_scale_diag(seg_idx).to(dtype=torch.float64)
            total += float(torch.log(alpha * scale_diag).sum().item())
        self._logdet_p_cache_key = cache_key
        self._logdet_p_cache_value = total
        return total

    def _logdet_Q(self, z: torch.Tensor) -> tuple[float, str]:
        n_pts = int(z.shape[0])
        n_out = int(z.shape[1]) if z.ndim > 1 else 1
        patch_key = tuple(
            (
                family,
                float(self.patch_lambda(family)),
                id(op),
                int(op.num_rows),
                int(op.num_cols),
            )
            for family, op in sorted(self.patch_operators.items())
        )
        cache_key = (
            n_pts,
            n_out,
            int(self.cfg.dense_logdet_max),
            int(self.cfg.slq_num_probes),
            int(self.cfg.slq_num_iters),
            int(self.cfg.seed),
            patch_key,
        )
        if self._logdet_q_cache_key == cache_key and self._logdet_q_cache_value is not None:
            return self._logdet_q_cache_value

        def point_mv(v: torch.Tensor) -> torch.Tensor:
            return self._apply_Q(v)

        logdet_point, mode = logdet_spd_operator(
            point_mv,
            n_pts,
            device=self.device,
            dtype=torch.float64,
            dense_max=int(self.cfg.dense_logdet_max),
            num_probes=int(self.cfg.slq_num_probes),
            num_iters=int(self.cfg.slq_num_iters),
            seed=int(self.cfg.seed),
        )
        out = (float(n_out * logdet_point.item()), mode)
        self._logdet_q_cache_key = cache_key
        self._logdet_q_cache_value = out
        return out

    def _parameter_state_key(self) -> tuple[int, ...]:
        return tuple(int(getattr(p, "_version", 0)) for p in self.optimizer.params)

    def _objective_terms_key(self) -> tuple[Any, ...]:
        active_model = tuple(self._active_list())
        active_prior = tuple(int(v) for v in self._active_prior_segments())
        alpha_key = tuple(
            (seg_idx, float(self.segment_alpha(seg_idx)))
            for seg_idx in active_prior
        )
        patch_key = tuple(
            (family, float(self.patch_lambda(family)))
            for family in sorted(self.patch_operators)
        )
        return (
            self._parameter_state_key(),
            active_model,
            active_prior,
            patch_key,
            alpha_key,
            self._prior_scale_version,
        )

    def _copy_objective_terms(self, terms: dict[str, Any], *, include_private: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in terms.items():
            if (not include_private) and str(key).startswith("_"):
                continue
            out[key] = dict(value) if isinstance(value, dict) else value
        return out

    def objective_terms(self, *, include_private: bool = False) -> dict[str, Any]:
        cache_key = self._objective_terms_key()
        if self._objective_terms_cache_key == cache_key and self._objective_terms_cache_value is not None:
            return self._copy_objective_terms(self._objective_terms_cache_value, include_private=include_private)

        cache = self._build_data_cache()
        z, sigma = self._standardized_residual_from_cache(cache)
        chisq_data = float((z.square()).sum().item())
        n_rows = int(z.shape[0])
        n_residuals = int(z.numel())

        patch_energy = {}
        for family, op in self.patch_operators.items():
            lam = float(self.patch_lambda(family))
            if lam <= 0.0:
                patch_energy[family] = 0.0
                continue
            az = op.to(device=z.device, dtype=torch.float64).matvec(z)
            patch_energy[family] = float(lam * (az.square()).sum().item())

        prior_quad, prior_quad_by_seg = self._prior_quad()
        patch_total = float(sum(patch_energy.values()))
        objective_sum = float(chisq_data + patch_total + prior_quad)
        objective_scale = float(getattr(self, "objective_scale", 1.0))
        terms = {
            "chisq_data": chisq_data,
            "chisq_data_mean": chisq_data / float(max(1, n_residuals)),
            "patch_energy": patch_energy,
            "patch_energy_total": patch_total,
            "prior_quad": prior_quad,
            "prior_quad_by_segment": prior_quad_by_seg,
            "objective_sum": objective_sum,
            "objective_scaled": float(objective_scale * objective_sum),
            "objective_scale": objective_scale,
            "objective_normalization": str(getattr(self, "objective_normalization", "data_sum")),
            "objective_n_residuals": int(getattr(self, "objective_n_residuals", n_residuals)),
            "n_rows": n_rows,
            "n_residuals": n_residuals,
            "_z": z,
            "_sigma": sigma,
            "_data_cache": cache,
        }
        self._objective_terms_cache_key = cache_key
        self._objective_terms_cache_value = terms
        return self._copy_objective_terms(terms, include_private=include_private)

    def _cached_hessian_operator(self):
        getter = getattr(self.optimizer, "_uq_get_jtj_operator", None)
        if callable(getter):
            return getter(prefer_global=True)
        legacy = getattr(self.optimizer, "_global_normal_operator", None)
        if callable(legacy):
            return legacy(prefer_global=True)
        return None, None

    def _base_model_global_offset(self) -> int:
        holder = getattr(self.optimizer, "provider_offsets", None)
        registry = getattr(holder, "param_registry", None)
        if registry is None or not hasattr(registry, "slice_for"):
            return 0
        try:
            off, _n, _om, _map = registry.slice_for(self.base_model)
        except Exception:
            return 0
        return int(off)

    def _prior_segment_dimension(self, seg_idx: int) -> int:
        gmap = self.segment_maps.get(int(seg_idx), None)
        return 0 if gmap is None else int(gmap.numel())

    def _prior_segment_normalized_excursion(
        self,
        seg_idx: int,
        *,
        theta_full: torch.Tensor | None = None,
    ) -> float:
        seg = int(seg_idx)
        if theta_full is None:
            theta_full = self._current_theta_full().detach().to(dtype=torch.float64)
        gmap = self.segment_maps[seg].to(theta_full.device)
        d_s = max(1, int(gmap.numel()))
        center = self.prior_center(seg).to(theta_full.device)
        scale_diag = self.prior_scale_diag(seg).to(theta_full.device)
        delta = theta_full.index_select(0, gmap) - center
        quad = float(torch.dot(scale_diag, delta.square()).item())
        return quad / float(d_s)

    def _segment_overlap_scores(self) -> dict[int, float]:
        state = getattr(self.optimizer, "state", {})
        scores: dict[int, float] = {int(seg): 0.0 for seg in self._all_model_segment_ids()}

        edge_index = state.get("segment_overlap_edge_index", None)
        edge_weight = state.get("segment_overlap_edge_weight", None)
        if torch.is_tensor(edge_index) and torch.is_tensor(edge_weight):
            try:
                ei = edge_index.detach().cpu().to(dtype=torch.long)
                ew = edge_weight.detach().cpu().to(dtype=torch.float64).flatten()
                if ei.ndim == 2 and int(ei.shape[0]) == 2 and int(ei.shape[1]) == int(ew.numel()):
                    for j in range(int(ew.numel())):
                        s0 = int(ei[0, j].item())
                        s1 = int(ei[1, j].item())
                        w = float(ew[j].item())
                        scores[s0] = max(float(scores.get(s0, 0.0)), w)
                        scores[s1] = max(float(scores.get(s1, 0.0)), w)
                    return scores
            except Exception:
                pass

        rho_gate = state.get("spla_rho_gate", state.get("spla_rho_hat", None))
        if isinstance(rho_gate, (int, float)) and math.isfinite(float(rho_gate)):
            val = max(0.0, float(math.log1p(max(0.0, float(rho_gate)))))
            for seg in list(scores.keys()):
                scores[seg] = val
        return scores

    def _block_damping_dual_pairwise_enabled(self) -> bool:
        if not self._is_stacked_composite_base_model():
            return False
        return bool(getattr(self.optimizer, "block_damping_dual_pairwise", True))

    def _block_damping_center_mode(self) -> str:
        mode = str(getattr(self.optimizer, "block_damping_center_mode", "auto") or "auto").strip().lower()
        aliases = {
            "median_relu": "median_positive",
            "positive": "median_positive",
            "centered": "median_positive",
        }
        mode = aliases.get(mode, mode)
        if mode == "auto":
            return "median_positive" if self._block_damping_dual_pairwise_enabled() else "none"
        if mode not in {"none", "median_positive", "median_signed"}:
            raise ValueError(f"Unknown block_damping_center_mode={mode!r}")
        return mode

    def _block_damping_prior_quad_mode(self) -> str:
        mode = str(getattr(self.optimizer, "block_damping_prior_quad_mode", "auto") or "auto").strip().lower()
        aliases = {
            "off": "none",
            "disabled": "none",
            "alpha_gated": "alpha_gated_log1p",
            "alpha_gated_log": "alpha_gated_log1p",
        }
        mode = aliases.get(mode, mode)
        if mode == "auto":
            return "alpha_gated_log1p" if self._block_damping_dual_pairwise_enabled() else "raw"
        if mode not in {"none", "raw", "log1p", "alpha_gated_log1p"}:
            raise ValueError(f"Unknown block_damping_prior_quad_mode={mode!r}")
        return mode

    def block_damping_cache_signature(self) -> tuple[str, tuple[int, ...]]:
        if self._block_damping_dual_pairwise_enabled():
            return ("model", tuple(int(v) for v in self._active_list()))
        return ("prior", tuple(int(v) for v in self._active_prior_segments()))

    def _block_damping_prior_quad_details(self, q_value: float, *, alpha: float, alpha_ref: float) -> dict[str, float]:
        q = max(0.0, float(q_value))
        mode = self._block_damping_prior_quad_mode()
        if mode == "none":
            return {"alpha_eff": 0.0, "q_effective": 0.0}
        if mode == "raw":
            return {"alpha_eff": 1.0, "q_effective": float(q)}
        if mode == "log1p":
            return {"alpha_eff": 1.0, "q_effective": float(math.log1p(q))}
        if mode == "alpha_gated_log1p":
            aref = max(float(self.cfg.alpha_min), float(alpha_ref))
            alpha_eff = max(0.0, float(alpha)) / (max(0.0, float(alpha)) + aref)
            return {
                "alpha_eff": float(alpha_eff),
                "q_effective": float(alpha_eff * math.log1p(q)),
            }
        raise RuntimeError(f"Unhandled block_damping_prior_quad_mode={mode!r}")

    def _block_damping_prior_quad_signal(self, q_value: float, *, alpha: float, alpha_ref: float) -> float:
        return float(
            self._block_damping_prior_quad_details(
                q_value,
                alpha=alpha,
                alpha_ref=alpha_ref,
            )["q_effective"]
        )

    def _center_block_damping_signal(self, values: dict[int, float]) -> tuple[dict[int, float], float]:
        cleaned = {
            int(k): (float(v) if math.isfinite(float(v)) else 0.0)
            for k, v in values.items()
        }
        mode = self._block_damping_center_mode()
        if not cleaned or mode == "none":
            return cleaned, 0.0
        vals = torch.tensor(list(cleaned.values()), dtype=torch.float64)
        center = float(torch.quantile(vals, 0.5).item()) if int(vals.numel()) else 0.0
        if mode == "median_positive":
            return ({int(k): max(0.0, float(v) - center) for k, v in cleaned.items()}, center)
        if mode == "median_signed":
            return ({int(k): float(v) - center for k, v in cleaned.items()}, center)
        raise RuntimeError(f"Unhandled block_damping_center_mode={mode!r}")

    def _model_segment_pair_normalized_excursion(
        self,
        seg_idx: int,
        *,
        theta_full: torch.Tensor | None = None,
        enabled_only: bool = False,
    ) -> float:
        seg = int(seg_idx)
        if theta_full is None:
            theta_full = self._current_theta_full().detach().to(dtype=torch.float64)
        total_quad = 0.0
        total_dim = 0
        prior_ids = [int(v) for v in self._prior_segment_ids_for_model_segment(seg)]
        if enabled_only:
            prior_ids = [prior_seg for prior_seg in prior_ids if float(self.segment_alpha(int(prior_seg))) > 0.0]
        for prior_seg in prior_ids:
            gmap = self.segment_maps[int(prior_seg)].to(theta_full.device)
            if int(gmap.numel()) <= 0:
                continue
            center = self.prior_center(int(prior_seg)).to(theta_full.device)
            scale_diag = self.prior_scale_diag(int(prior_seg)).to(theta_full.device)
            delta = theta_full.index_select(0, gmap) - center
            total_quad += float(torch.dot(scale_diag, delta.square()).item())
            total_dim += int(gmap.numel())
        return total_quad / float(max(1, total_dim))

    def canonical_drift_metrics(self, *, theta_full: torch.Tensor | None = None) -> dict[str, Any]:
        if theta_full is None:
            theta_full = self._current_theta_full().detach().to(dtype=torch.float64)

        prior_segments = [int(seg) for seg in self._active_prior_segments()]
        model_segments = [int(seg) for seg in self._active_list()]

        prior_exc = {
            int(seg): float(self._prior_segment_normalized_excursion(int(seg), theta_full=theta_full))
            for seg in prior_segments
        }
        model_exc = {
            int(seg): float(self._model_segment_pair_normalized_excursion(int(seg), theta_full=theta_full))
            for seg in model_segments
        }

        stage_values: dict[str, list[float]] = {}
        for seg, q in prior_exc.items():
            stage_values.setdefault(str(self._prior_segment_stage(int(seg))), []).append(float(q))

        stage_mean = {
            stage: float(sum(vals) / max(1, len(vals)))
            for stage, vals in stage_values.items()
        }
        stage_max = {
            stage: float(max(vals)) if vals else 0.0
            for stage, vals in stage_values.items()
        }

        gauge_balance_model: dict[int, float] = {}
        for model_seg in model_segments:
            vals = [
                float(prior_exc.get(int(prior_seg), 0.0))
                for prior_seg in self._prior_segment_ids_for_model_segment(int(model_seg))
                if int(prior_seg) in prior_exc
            ]
            if len(vals) >= 2:
                gauge_balance_model[int(model_seg)] = float(max(vals) - min(vals))

        total_mean = float(sum(prior_exc.values()) / max(1, len(prior_exc))) if prior_exc else 0.0
        total_max = float(max(prior_exc.values())) if prior_exc else 0.0
        gauge_balance_mean = (
            float(sum(gauge_balance_model.values()) / max(1, len(gauge_balance_model)))
            if gauge_balance_model else 0.0
        )
        gauge_balance_max = float(max(gauge_balance_model.values())) if gauge_balance_model else 0.0

        return {
            "canonical_drift_prior_segment": prior_exc,
            "canonical_drift_model_segment": model_exc,
            "canonical_drift_stage_mean": stage_mean,
            "canonical_drift_stage_max": stage_max,
            "canonical_drift_total_mean": total_mean,
            "canonical_drift_total_max": total_max,
            "gauge_drift_balance_model_segment": gauge_balance_model,
            "gauge_drift_balance_mean": gauge_balance_mean,
            "gauge_drift_balance_max": gauge_balance_max,
        }

    def observability_summary(self) -> dict[str, Any]:
        active_prior = [
            int(seg) for seg in self._active_prior_segments()
            if float(self.segment_alpha(int(seg))) > 0.0
        ]
        active_model = [int(seg) for seg in self._active_list()]
        alpha_vals = [float(self.segment_alpha(seg)) for seg in active_prior]
        model_alpha_vals = [float(self._model_segment_alpha(seg)) for seg in active_model]
        metrics = self.state.last_metrics if isinstance(self.state.last_metrics, dict) else {}
        gamma_source = metrics.get("gamma_source", None) if isinstance(metrics, dict) else None
        gamma_prior_map = metrics.get("gamma_prior_segment", None) if isinstance(metrics, dict) else None
        if not isinstance(gamma_prior_map, dict):
            gamma_prior_map = {}
        gamma_vals = [
            float(gamma_prior_map[int(seg)])
            for seg in active_prior
            if int(seg) in gamma_prior_map and math.isfinite(float(gamma_prior_map[int(seg)]))
        ]
        drift = self.canonical_drift_metrics()

        def _stats(values):
            vals = [float(v) for v in values if math.isfinite(float(v))]
            if not vals:
                return None, None, None
            arr = torch.tensor(vals, device=self.device, dtype=torch.float64)
            return float(arr.min().item()), float(arr.mean().item()), float(arr.max().item())

        alpha_min, alpha_mean, alpha_max = _stats(alpha_vals)
        model_alpha_min, model_alpha_mean, model_alpha_max = _stats(model_alpha_vals)
        gamma_min, gamma_mean, gamma_max = _stats(gamma_vals)

        return {
            "enabled": True,
            "active_prior_blocks": int(len(active_prior)),
            "active_model_segments": int(len(active_model)),
            "alpha_min": alpha_min,
            "alpha_mean": alpha_mean,
            "alpha_max": alpha_max,
            "model_alpha_min": model_alpha_min,
            "model_alpha_mean": model_alpha_mean,
            "model_alpha_max": model_alpha_max,
            "gamma_count": int(len(gamma_vals)),
            "gamma_min": gamma_min,
            "gamma_mean": gamma_mean,
            "gamma_max": gamma_max,
            "gamma_source": gamma_source,
            "canonical_drift_total_mean": float(drift.get("canonical_drift_total_mean", float("nan"))),
            "canonical_drift_total_max": float(drift.get("canonical_drift_total_max", float("nan"))),
            "canonical_drift_stage_mean": {
                str(k): float(v) for k, v in (drift.get("canonical_drift_stage_mean", {}) or {}).items()
            },
            "canonical_drift_stage_max": {
                str(k): float(v) for k, v in (drift.get("canonical_drift_stage_max", {}) or {}).items()
            },
            "gauge_drift_balance_mean": float(drift.get("gauge_drift_balance_mean", float("nan"))),
            "gauge_drift_balance_max": float(drift.get("gauge_drift_balance_max", float("nan"))),
        }

    def prior_block_damping_targets(self) -> dict[int, dict[str, Any]]:
        active_prior = [int(seg) for seg in self._active_prior_segments()]
        if not active_prior:
            return {}

        alpha_weight = float(getattr(self.optimizer, "block_damping_alpha_weight", 0.0) or 0.0)
        gamma_weight = float(getattr(self.optimizer, "block_damping_gamma_weight", 0.0) or 0.0)
        prior_quad_weight = float(getattr(self.optimizer, "block_damping_prior_quad_weight", 0.0) or 0.0)
        overlap_weight = float(getattr(self.optimizer, "block_damping_overlap_weight", 0.0) or 0.0)
        alpha_ref_cfg = float(getattr(self.optimizer, "block_damping_alpha_ref", 1.0) or 1.0)
        mult_min = float(getattr(self.optimizer, "block_damping_min", 1.0) or 1.0)
        mult_max = float(getattr(self.optimizer, "block_damping_max", 1e3) or 1e3)

        theta_full = self._current_theta_full().detach().to(dtype=torch.float64)
        metrics = self.state.last_metrics if isinstance(self.state.last_metrics, dict) else None
        gamma_prior: dict[int, float] = {}
        if isinstance(metrics, dict):
            raw = metrics.get("gamma_prior_segment", None)
            if isinstance(raw, dict):
                gamma_prior = {int(k): float(v) for k, v in raw.items()}

        overlap_model = self._segment_overlap_scores() if overlap_weight != 0.0 else {}

        active_alpha = [float(self.segment_alpha(seg)) for seg in active_prior if float(self.segment_alpha(seg)) > 0.0]
        if active_alpha:
            alpha_ref = max(float(self.cfg.alpha_min), float(alpha_ref_cfg), float(torch.tensor(active_alpha, dtype=torch.float64).median().item()))
        else:
            alpha_ref = max(float(self.cfg.alpha_min), float(alpha_ref_cfg))

        raw_alpha_signal: dict[int, float] = {}
        raw_gamma_signal: dict[int, float] = {}
        raw_q_signal: dict[int, float] = {}
        raw_overlap_signal: dict[int, float] = {}
        raw_meta: dict[int, dict[str, Any]] = {}

        for seg in active_prior:
            alpha = max(float(self.segment_alpha(seg)), 0.0)
            d_s = max(1, self._prior_segment_dimension(seg))
            q_b = self._prior_segment_normalized_excursion(seg, theta_full=theta_full)

            gamma_s = gamma_prior.get(seg, None)
            if gamma_s is None or not math.isfinite(float(gamma_s)):
                nu_b = 1.0
                gamma_signal = 0.0
            else:
                nu_b = float(gamma_s) / float(d_s)
                nu_b = min(max(nu_b, 0.0), 1.0)
                gamma_signal = 1.0 - nu_b

            model_seg = int(self._prior_segment_model_segment(seg))
            overlap_b = float(overlap_model.get(model_seg, 0.0))
            alpha_signal = math.log1p(alpha / max(alpha_ref, float(self.cfg.alpha_min))) if alpha > 0.0 else 0.0
            q_details = self._block_damping_prior_quad_details(q_b, alpha=alpha, alpha_ref=alpha_ref)
            q_signal = float(q_details["q_effective"])

            raw_alpha_signal[seg] = float(alpha_signal)
            raw_gamma_signal[seg] = float(gamma_signal)
            raw_q_signal[seg] = float(q_signal)
            raw_overlap_signal[seg] = float(overlap_b)
            raw_meta[seg] = {
                "alpha": float(alpha),
                "gamma": None if gamma_s is None else float(gamma_s),
                "nu": float(nu_b),
                "q": float(q_b),
                "alpha_eff": float(q_details["alpha_eff"]),
                "q_effective": float(q_details["q_effective"]),
                "overlap": float(overlap_b),
                "dimension": int(d_s),
                "stage": str(self._prior_segment_stage(seg)),
                "model_segment": int(model_seg),
            }

        alpha_signal, alpha_center = self._center_block_damping_signal(raw_alpha_signal)
        gamma_signal, gamma_center = self._center_block_damping_signal(raw_gamma_signal)
        q_signal, q_center = self._center_block_damping_signal(raw_q_signal)
        overlap_signal, overlap_center = self._center_block_damping_signal(raw_overlap_signal)

        targets: dict[int, dict[str, Any]] = {}
        for seg in active_prior:
            meta = raw_meta[seg]
            alpha_term = alpha_weight * float(alpha_signal.get(seg, 0.0))
            gamma_term = gamma_weight * float(gamma_signal.get(seg, 0.0))
            prior_quad_term = prior_quad_weight * float(q_signal.get(seg, 0.0))
            overlap_term = overlap_weight * float(overlap_signal.get(seg, 0.0))

            target = 1.0 + alpha_term + gamma_term + prior_quad_term + overlap_term
            target = min(max(target, mult_min), mult_max)

            targets[seg] = {
                "multiplier": float(target),
                "alpha": float(meta["alpha"]),
                "alpha_signal_raw": float(raw_alpha_signal.get(seg, 0.0)),
                "alpha_signal_centered": float(alpha_signal.get(seg, 0.0)),
                "alpha_center": float(alpha_center),
                "alpha_term": float(alpha_term),
                "gamma": meta["gamma"],
                "nu": float(meta["nu"]),
                "gamma_signal_raw": float(raw_gamma_signal.get(seg, 0.0)),
                "gamma_signal_centered": float(gamma_signal.get(seg, 0.0)),
                "gamma_center": float(gamma_center),
                "gamma_term": float(gamma_term),
                "q": float(meta["q"]),
                "alpha_eff": float(meta["alpha_eff"]),
                "q_effective": float(meta["q_effective"]),
                "prior_quad_signal_raw": float(raw_q_signal.get(seg, 0.0)),
                "prior_quad_signal_centered": float(q_signal.get(seg, 0.0)),
                "prior_quad_center": float(q_center),
                "prior_quad_term": float(prior_quad_term),
                "overlap": float(meta["overlap"]),
                "overlap_signal_raw": float(raw_overlap_signal.get(seg, 0.0)),
                "overlap_signal_centered": float(overlap_signal.get(seg, 0.0)),
                "overlap_center": float(overlap_center),
                "overlap_term": float(overlap_term),
                "dimension": int(meta["dimension"]),
                "stage": str(meta["stage"]),
                "model_segment": int(meta["model_segment"]),
                "center_mode": str(self._block_damping_center_mode()),
                "prior_quad_mode": str(self._block_damping_prior_quad_mode()),
                "pairwise": False,
                "scope": "prior_segment",
            }
        return targets

    def model_segment_damping_targets(self) -> dict[int, dict[str, Any]]:
        active_model = [int(seg) for seg in self._active_list()]
        if not active_model:
            return {}

        alpha_weight = float(getattr(self.optimizer, "block_damping_alpha_weight", 0.0) or 0.0)
        gamma_weight = float(getattr(self.optimizer, "block_damping_gamma_weight", 0.0) or 0.0)
        prior_quad_weight = float(getattr(self.optimizer, "block_damping_prior_quad_weight", 0.0) or 0.0)
        overlap_weight = float(getattr(self.optimizer, "block_damping_overlap_weight", 0.0) or 0.0)
        alpha_ref_cfg = float(getattr(self.optimizer, "block_damping_alpha_ref", 1.0) or 1.0)
        mult_min = float(getattr(self.optimizer, "block_damping_min", 1.0) or 1.0)
        mult_max = float(getattr(self.optimizer, "block_damping_max", 1e3) or 1e3)

        theta_full = self._current_theta_full().detach().to(dtype=torch.float64)
        metrics = self.state.last_metrics if isinstance(self.state.last_metrics, dict) else None
        gamma_prior: dict[int, float] = {}
        if isinstance(metrics, dict):
            raw = metrics.get("gamma_prior_segment", None)
            if isinstance(raw, dict):
                gamma_prior = {int(k): float(v) for k, v in raw.items()}

        overlap_model = self._segment_overlap_scores() if overlap_weight != 0.0 else {}

        active_alpha = [float(self._model_segment_alpha(seg)) for seg in active_model if float(self._model_segment_alpha(seg)) > 0.0]
        if active_alpha:
            alpha_ref = max(float(self.cfg.alpha_min), float(alpha_ref_cfg), float(torch.tensor(active_alpha, dtype=torch.float64).median().item()))
        else:
            alpha_ref = max(float(self.cfg.alpha_min), float(alpha_ref_cfg))

        raw_alpha_signal: dict[int, float] = {}
        raw_gamma_signal: dict[int, float] = {}
        raw_q_signal: dict[int, float] = {}
        raw_overlap_signal: dict[int, float] = {}
        raw_meta: dict[int, dict[str, Any]] = {}

        for model_seg in active_model:
            prior_ids = [int(v) for v in self._prior_segment_ids_for_model_segment(model_seg)]
            enabled_ids = [seg for seg in prior_ids if float(self.segment_alpha(seg)) > 0.0]
            alpha_vals = [float(self.segment_alpha(seg)) for seg in enabled_ids if float(self.segment_alpha(seg)) > 0.0]
            alpha = max(alpha_vals) if alpha_vals else 0.0
            dim_pair = max(1, int(self._model_segment_global_map(model_seg).numel()))
            q_pair = self._model_segment_pair_normalized_excursion(model_seg, theta_full=theta_full, enabled_only=True)
            q_details = self._block_damping_prior_quad_details(q_pair, alpha=alpha, alpha_ref=alpha_ref)
            q_signal_val = float(q_details["q_effective"])

            gamma_complete = bool(prior_ids) and all(int(seg) in gamma_prior and math.isfinite(float(gamma_prior[int(seg)])) for seg in prior_ids)
            gamma_pair = None
            if gamma_complete:
                gamma_pair = float(sum(float(gamma_prior[int(seg)]) for seg in prior_ids))
                nu_pair = min(max(gamma_pair / float(dim_pair), 0.0), 1.0)
                gamma_signal_val = 1.0 - nu_pair
            else:
                nu_pair = 1.0
                gamma_signal_val = 0.0

            overlap_val = float(overlap_model.get(model_seg, 0.0))
            alpha_signal_val = math.log1p(alpha / max(alpha_ref, float(self.cfg.alpha_min))) if alpha > 0.0 else 0.0

            raw_alpha_signal[model_seg] = float(alpha_signal_val)
            raw_gamma_signal[model_seg] = float(gamma_signal_val)
            raw_q_signal[model_seg] = float(q_signal_val)
            raw_overlap_signal[model_seg] = float(overlap_val)
            raw_meta[model_seg] = {
                "alpha": float(alpha),
                "gamma": None if gamma_pair is None else float(gamma_pair),
                "nu": float(nu_pair),
                "q": float(q_pair),
                "alpha_eff": float(q_details["alpha_eff"]),
                "q_effective": float(q_details["q_effective"]),
                "overlap": float(overlap_val),
                "dimension": int(dim_pair),
                "model_segment": int(model_seg),
                "prior_segments": [int(v) for v in prior_ids],
                "enabled_prior_segments": [int(v) for v in enabled_ids],
                "gamma_complete": bool(gamma_complete),
            }

        alpha_signal, alpha_center = self._center_block_damping_signal(raw_alpha_signal)
        gamma_signal, gamma_center = self._center_block_damping_signal(raw_gamma_signal)
        q_signal, q_center = self._center_block_damping_signal(raw_q_signal)
        overlap_signal, overlap_center = self._center_block_damping_signal(raw_overlap_signal)

        targets: dict[int, dict[str, Any]] = {}
        for model_seg in active_model:
            meta = raw_meta[model_seg]
            alpha_term = alpha_weight * float(alpha_signal.get(model_seg, 0.0))
            gamma_term = gamma_weight * float(gamma_signal.get(model_seg, 0.0))
            prior_quad_term = prior_quad_weight * float(q_signal.get(model_seg, 0.0))
            overlap_term = overlap_weight * float(overlap_signal.get(model_seg, 0.0))

            target = 1.0 + alpha_term + gamma_term + prior_quad_term + overlap_term
            target = min(max(target, mult_min), mult_max)

            targets[model_seg] = {
                "multiplier": float(target),
                "alpha": float(meta["alpha"]),
                "alpha_signal_raw": float(raw_alpha_signal.get(model_seg, 0.0)),
                "alpha_signal_centered": float(alpha_signal.get(model_seg, 0.0)),
                "alpha_center": float(alpha_center),
                "alpha_term": float(alpha_term),
                "gamma": meta["gamma"],
                "nu": float(meta["nu"]),
                "gamma_complete": bool(meta["gamma_complete"]),
                "gamma_signal_raw": float(raw_gamma_signal.get(model_seg, 0.0)),
                "gamma_signal_centered": float(gamma_signal.get(model_seg, 0.0)),
                "gamma_center": float(gamma_center),
                "gamma_term": float(gamma_term),
                "q": float(meta["q"]),
                "alpha_eff": float(meta["alpha_eff"]),
                "q_effective": float(meta["q_effective"]),
                "prior_quad_signal_raw": float(raw_q_signal.get(model_seg, 0.0)),
                "prior_quad_signal_centered": float(q_signal.get(model_seg, 0.0)),
                "prior_quad_center": float(q_center),
                "prior_quad_term": float(prior_quad_term),
                "overlap": float(meta["overlap"]),
                "overlap_signal_raw": float(raw_overlap_signal.get(model_seg, 0.0)),
                "overlap_signal_centered": float(overlap_signal.get(model_seg, 0.0)),
                "overlap_center": float(overlap_center),
                "overlap_term": float(overlap_term),
                "dimension": int(meta["dimension"]),
                "model_segment": int(meta["model_segment"]),
                "prior_segments": [int(v) for v in meta["prior_segments"]],
                "enabled_prior_segments": [int(v) for v in meta["enabled_prior_segments"]],
                "center_mode": str(self._block_damping_center_mode()),
                "prior_quad_mode": str(self._block_damping_prior_quad_mode()),
                "pairwise": True,
                "scope": "model_segment_pair",
            }
        return targets

    def parameterwise_damping_multiplier(
        self,
        total_parameters: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        dev = self.device if device is None else device
        dt = self.optimizer.params[0].dtype if dtype is None else dtype
        total = int(total_parameters)
        if total <= 0:
            return torch.empty(0, device=dev, dtype=dt)

        scatter_mode = str(getattr(self.optimizer, "block_damping_scatter", "mean") or "mean").strip().lower()
        if scatter_mode not in {"mean", "max"}:
            raise ValueError(f"Unknown block_damping_scatter={scatter_mode!r}")

        if self._block_damping_dual_pairwise_enabled():
            scope = "model_segment_pair"
            targets = self.model_segment_damping_targets()
        else:
            scope = "prior_segment"
            targets = self.prior_block_damping_targets()
        full = torch.ones(total, device=dev, dtype=torch.float64)
        self.optimizer.state["block_damping_scope_last"] = scope
        if not targets:
            self.optimizer.state["block_damping_prior_segments"] = {}
            self.optimizer.state["block_damping_model_segments"] = {}
            self.optimizer.state["block_damping_model_segment_info"] = {}
            return full.to(dtype=dt)

        offset = self._base_model_global_offset()
        if scatter_mode == "mean":
            sums = torch.zeros(total, device=dev, dtype=torch.float64)
            counts = torch.zeros(total, device=dev, dtype=torch.float64)
            if scope == "model_segment_pair":
                for seg, info in targets.items():
                    gmap = self._model_segment_global_map(int(seg)).to(device=dev, dtype=torch.long) + int(offset)
                    val = float(info["multiplier"])
                    sums.index_add_(0, gmap, torch.full((int(gmap.numel()),), val, device=dev, dtype=torch.float64))
                    counts.index_add_(0, gmap, torch.ones(int(gmap.numel()), device=dev, dtype=torch.float64))
            else:
                for seg, info in targets.items():
                    gmap = self.segment_maps[int(seg)].to(device=dev, dtype=torch.long) + int(offset)
                    val = float(info["multiplier"])
                    sums.index_add_(0, gmap, torch.full((int(gmap.numel()),), val, device=dev, dtype=torch.float64))
                    counts.index_add_(0, gmap, torch.ones(int(gmap.numel()), device=dev, dtype=torch.float64))
            mask = counts > 0
            full[mask] = sums[mask] / counts[mask]
        else:
            if scope == "model_segment_pair":
                for seg, info in targets.items():
                    gmap = self._model_segment_global_map(int(seg)).to(device=dev, dtype=torch.long) + int(offset)
                    full[gmap] = torch.maximum(full[gmap], torch.full((int(gmap.numel()),), float(info["multiplier"]), device=dev, dtype=torch.float64))
            else:
                for seg, info in targets.items():
                    gmap = self.segment_maps[int(seg)].to(device=dev, dtype=torch.long) + int(offset)
                    full[gmap] = torch.maximum(full[gmap], torch.full((int(gmap.numel()),), float(info["multiplier"]), device=dev, dtype=torch.float64))

        if scope == "model_segment_pair":
            self.optimizer.state["block_damping_model_segments"] = {int(seg): float(info["multiplier"]) for seg, info in targets.items()}
            self.optimizer.state["block_damping_model_segment_info"] = {int(seg): dict(info) for seg, info in targets.items()}
            mirrored_prior: dict[int, dict[str, Any]] = {}
            for model_seg, info in targets.items():
                for prior_seg in info.get("prior_segments", self._prior_segment_ids_for_model_segment(int(model_seg))):
                    mirrored_prior[int(prior_seg)] = {
                        "multiplier": float(info["multiplier"]),
                        "model_segment": int(model_seg),
                        "stage": str(self._prior_segment_stage(int(prior_seg))),
                        "pairwise": True,
                        "scope": "model_segment_pair",
                    }
            self.optimizer.state["block_damping_prior_segments"] = mirrored_prior
        else:
            by_model: dict[int, float] = {}
            for seg, info in targets.items():
                model_seg = int(info["model_segment"])
                by_model[model_seg] = max(float(by_model.get(model_seg, 1.0)), float(info["multiplier"]))
            self.optimizer.state["block_damping_prior_segments"] = {int(seg): dict(info) for seg, info in targets.items()}
            self.optimizer.state["block_damping_model_segments"] = {int(k): float(v) for k, v in by_model.items()}
            self.optimizer.state["block_damping_model_segment_info"] = {}
        return full.to(dtype=dt)

    def _active_global_parameter_indices(self) -> torch.Tensor:
        active = self._active_list()
        if not active:
            return torch.empty(0, device=self.device, dtype=torch.long)
        offset = self._base_model_global_offset()
        return torch.cat(
            [
                self.model_segment_maps[int(seg_idx)].to(device=self.device, dtype=torch.long) + offset
                for seg_idx in active
            ],
            dim=0,
        )

    def _local_gamma_mode(self, block_dim: int) -> str:
        mode = str(getattr(self.cfg, "local_gamma_mode", "auto") or "auto").strip().lower()
        aliases = {
            "stochastic": "hutch",
            "hutchinson": "hutch",
            "dense": "exact",
        }
        mode = aliases.get(mode, mode)
        if mode == "auto":
            dense_max = max(0, int(getattr(self.cfg, "local_gamma_dense_max", 256)))
            return "exact" if int(block_dim) <= dense_max else "hutch"
        if mode not in {"exact", "hutch"}:
            raise ValueError(f"Unknown evidence local_gamma_mode={mode!r}")
        return mode

    def _local_gamma_cache_signature(self) -> tuple[Any, ...]:
        return (
            str(getattr(self.cfg, "local_gamma_mode", "auto") or "auto"),
            int(getattr(self.cfg, "local_gamma_dense_max", 256)),
            int(getattr(self.cfg, "local_gamma_hutch_probes", 16)),
            int(getattr(self.cfg, "local_gamma_hutch_maxit", 200)),
            float(getattr(self.cfg, "local_gamma_hutch_rtol", 1e-6)),
        )

    def _local_linear_solve(
        self,
        matvec,
        rhs: torch.Tensor,
        *,
        diag_pre: torch.Tensor | None = None,
        rtol: float,
        maxit: int,
    ) -> torch.Tensor:
        solver = getattr(self.optimizer, "_pcg", None)
        if callable(solver):
            try:
                M_inv = None if diag_pre is None else diag_pre.reciprocal().to(device=rhs.device, dtype=rhs.dtype)
                return solver(
                    b=rhs,
                    matvec=matvec,
                    n=int(rhs.numel()),
                    M_inv=M_inv,
                    rtol=float(rtol),
                    maxit=int(maxit),
                    verbose=False,
                )
            except Exception:
                pass

        x = torch.zeros_like(rhs)
        r = rhs.clone()
        if diag_pre is None:
            z = r.clone()
        else:
            z = r / diag_pre.to(device=rhs.device, dtype=rhs.dtype).clamp_min(torch.finfo(rhs.dtype).eps)
        p = z.clone()
        rz_old = torch.dot(r, z)
        b_norm = float(rhs.norm().clamp_min(torch.finfo(rhs.dtype).eps).item())
        tol = max(float(rtol) * b_norm, torch.finfo(rhs.dtype).eps)

        for _ in range(max(1, int(maxit))):
            Ap = matvec(p)
            denom = torch.dot(p, Ap).clamp_min(torch.finfo(rhs.dtype).eps)
            alpha = rz_old / denom
            x = x + alpha * p
            r = r - alpha * Ap
            if float(r.norm().item()) <= tol:
                break
            if diag_pre is None:
                z = r.clone()
            else:
                z = r / diag_pre.to(device=rhs.device, dtype=rhs.dtype).clamp_min(torch.finfo(rhs.dtype).eps)
            rz_new = torch.dot(r, z)
            beta = rz_new / rz_old.clamp_min(torch.finfo(rhs.dtype).eps)
            p = z + beta * p
            rz_old = rz_new
        return x

    def _estimate_local_gamma_blocks(
        self,
        J: torch.Tensor,
        QJ: torch.Tensor,
        block_meta: list[tuple[int, int, float, torch.Tensor]],
    ) -> tuple[dict[int, float], str]:
        d_local = int(J.shape[1])
        if d_local <= 0:
            return {}, "local_empty"

        mode = self._local_gamma_mode(d_local)
        prior_prec_diag = torch.cat(
            [
                (scale_diag.to(device=self.device, dtype=torch.float64) * float(alpha))
                for _seg, _width, alpha, scale_diag in block_meta
            ],
            dim=0,
        )

        if mode == "exact":
            B = J.mT @ QJ
            H = B + torch.diag(prior_prec_diag)
            _zero, chol = self._solve_spd(
                H,
                torch.zeros(d_local, device=self.device, dtype=torch.float64),
            )
            diag_inv = torch.diagonal(torch.cholesky_inverse(chol))
            gamma_prior: dict[int, float] = {}
            offset = 0
            for prior_seg, width, alpha, scale_diag in block_meta:
                block_diag_inv = diag_inv[offset:offset + width]
                offset += width
                if alpha <= 0.0:
                    continue
                gamma_s = float(
                    width
                    - float(alpha)
                    * torch.dot(
                        scale_diag.to(device=self.device, dtype=torch.float64),
                        block_diag_inv,
                    ).item()
                )
                gamma_prior[int(prior_seg)] = gamma_s
            return gamma_prior, "local_exact"

        diag_B = (J * QJ).sum(dim=0)
        diag_H = (diag_B + prior_prec_diag).clamp_min(torch.finfo(torch.float64).eps)

        def _mv(v: torch.Tensor) -> torch.Tensor:
            return J.mT @ (QJ @ v) + prior_prec_diag * v

        probes = max(1, int(getattr(self.cfg, "local_gamma_hutch_probes", 16)))
        maxit = max(1, int(getattr(self.cfg, "local_gamma_hutch_maxit", 200)))
        rtol = float(getattr(self.cfg, "local_gamma_hutch_rtol", 1e-6))
        seed = int(getattr(self.cfg, "seed", 0)) + 211

        trace_acc = {
            int(prior_seg): 0.0
            for prior_seg, _width, alpha, _scale_diag in block_meta
            if float(alpha) > 0.0
        }

        devices = [self.device.index] if self.device.type == "cuda" and self.device.index is not None else []
        with torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(seed + d_local)
            if self.device.type == "cuda":
                try:
                    torch.cuda.manual_seed_all(seed + d_local)
                except Exception:
                    pass

            for _ in range(probes):
                z = torch.empty(d_local, device=self.device, dtype=torch.float64).bernoulli_(0.5)
                z = 2.0 * z - 1.0
                x = self._local_linear_solve(
                    _mv,
                    z,
                    diag_pre=diag_H,
                    rtol=rtol,
                    maxit=maxit,
                )
                offset = 0
                for prior_seg, width, alpha, scale_diag in block_meta:
                    z_block = z[offset:offset + width]
                    x_block = x[offset:offset + width]
                    offset += width
                    if alpha <= 0.0:
                        continue
                    precision_block = float(alpha) * scale_diag.to(device=self.device, dtype=torch.float64)
                    trace_acc[int(prior_seg)] += float(torch.dot(precision_block, z_block * x_block).item())

        gamma_prior = {}
        for prior_seg, width, alpha, _scale_diag in block_meta:
            if alpha <= 0.0:
                continue
            trace_est = trace_acc[int(prior_seg)] / float(probes)
            gamma_s = float(width - trace_est)
            gamma_prior[int(prior_seg)] = min(max(gamma_s, 0.0), float(width))
        return gamma_prior, "local_hutch"

    def _local_gamma_fallback(self) -> dict[str, Any]:
        cache_key = ("local_gamma",) + self._objective_terms_key() + self._local_gamma_cache_signature()
        if self._local_gamma_cache_key == cache_key and self._local_gamma_cache_value is not None:
            return {
                "segment": dict(self._local_gamma_cache_value.get("segment", {})),
                "prior_segment": dict(self._local_gamma_cache_value.get("prior_segment", {})),
                "source": str(self._local_gamma_cache_value.get("source", "local_exact")),
            }

        terms = self.objective_terms(include_private=True)
        cache = terms["_data_cache"]
        sigma = terms["_sigma"]

        gamma_prior: dict[int, float] = {}
        gamma_model: dict[int, float] = {}
        source = "local_exact"

        for model_seg in self._active_list():
            J, QJ = self._segment_standardized_jacobian(cache, sigma, int(model_seg))
            d_local = int(J.shape[1])
            if d_local <= 0:
                continue

            prior_ids = [int(v) for v in self._prior_segment_ids_for_model_segment(int(model_seg))]
            if not prior_ids:
                continue

            precision_parts = []
            block_meta: list[tuple[int, int, float, torch.Tensor]] = []
            for prior_seg in prior_ids:
                scale_diag = self.prior_scale_diag(int(prior_seg)).to(device=self.device, dtype=torch.float64)
                width = int(scale_diag.numel())
                alpha = max(0.0, float(self.segment_alpha(int(prior_seg))))
                precision_parts.append(scale_diag * alpha)
                block_meta.append((int(prior_seg), width, alpha, scale_diag))

            gamma_local, source_local = self._estimate_local_gamma_blocks(J, QJ, block_meta)
            source = source_local

            gamma_sum = 0.0
            for prior_seg, width, alpha, _scale_diag in block_meta:
                if alpha <= 0.0:
                    continue
                gamma_s = float(gamma_local.get(int(prior_seg), float(width)))
                gamma_prior[int(prior_seg)] = gamma_s
                gamma_sum += gamma_s
            if gamma_sum or any(alpha > 0.0 for _seg, _width, alpha, _diag in block_meta):
                gamma_model[int(model_seg)] = float(gamma_sum)

        payload = {
            "segment": gamma_model,
            "prior_segment": gamma_prior,
            "source": source,
        }
        self._local_gamma_cache_key = cache_key
        self._local_gamma_cache_value = payload
        return {
            "segment": dict(gamma_model),
            "prior_segment": dict(gamma_prior),
            "source": source,
        }

    def _hessian_metrics(self) -> tuple[float | None, str | None, dict[str, dict[int, float]] | None]:
        active_global = self._active_global_parameter_indices()
        if int(active_global.numel()) == 0:
            return 0.0, "empty", {"segment": {}, "prior_segment": {}, "source": "empty"}

        Aop, amap = self._cached_hessian_operator()
        if Aop is None:
            return None, None, None

        if (amap is not None) and (int(Aop.shape[0]) == int(amap.numel())):
            amap_t = amap.to(device=self.device, dtype=torch.long).flatten()
            lookup = {int(idx): pos for pos, idx in enumerate(amap_t.tolist())}
            sel_list = [lookup[int(idx)] for idx in active_global.tolist() if int(idx) in lookup]
            if len(sel_list) != int(active_global.numel()):
                return None, "missing_active_subspace", None
            sel = torch.tensor(sel_list, device=self.device, dtype=torch.long)
        else:
            if int(Aop.shape[0]) <= int(active_global.max().item()):
                return None, "missing_active_subspace", None
            sel = active_global

        Ause = SelectJTJ(Aop, sel)
        n = int(Ause.shape[0])

        def matvec(v: torch.Tensor) -> torch.Tensor:
            return Ause.matvec(v.to(device=self.device, dtype=self.optimizer.params[0].dtype)).to(dtype=torch.float64)

        dense_mode = n <= int(self.cfg.dense_logdet_max)
        if dense_mode:
            H = operator_to_dense(matvec, n, device=self.device, dtype=torch.float64)
            H = 0.5 * (H + H.mT)
            evals, evecs = torch.linalg.eigh(H)
            eps = torch.finfo(evals.dtype).eps
            evals_clip = evals.clamp_min(eps)
            logdet = float(torch.log(evals_clip).sum().item())
            diag_inv = (evecs.square() * evals_clip.reciprocal().unsqueeze(0)).sum(dim=1)
            active_lookup = {int(idx): pos for pos, idx in enumerate(active_global.tolist())}
            offset = self._base_model_global_offset()
            gamma_prior: dict[int, float] = {}
            gamma_model: dict[int, float] = {}
            for seg_idx in self._active_prior_segments():
                alpha = float(self.segment_alpha(seg_idx))
                if alpha <= 0.0:
                    continue
                gmap = self.segment_maps[int(seg_idx)].to(device=self.device, dtype=torch.long) + offset
                pos = torch.tensor(
                    [active_lookup[int(idx)] for idx in gmap.tolist()],
                    device=diag_inv.device,
                    dtype=torch.long,
                )
                scale_diag = self.prior_scale_diag(int(seg_idx)).to(diag_inv.device)
                d_s = int(pos.numel())
                gamma_s = float(d_s - alpha * (scale_diag * diag_inv.index_select(0, pos)).sum().item())
                gamma_prior[int(seg_idx)] = gamma_s
                model_seg = int(self._prior_segment_model_segment(int(seg_idx)))
                gamma_model[model_seg] = float(gamma_model.get(model_seg, 0.0) + gamma_s)
            return logdet, "dense_active", {"segment": gamma_model, "prior_segment": gamma_prior, "source": "dense_active"}

        logdet, mode = logdet_spd_operator(
            matvec,
            n,
            device=self.device,
            dtype=torch.float64,
            dense_max=int(self.cfg.dense_logdet_max),
            num_probes=int(self.cfg.slq_num_probes),
            num_iters=int(self.cfg.slq_num_iters),
            seed=int(self.cfg.seed) + 101,
        )
        gamma = None
        try:
            gamma = self._local_gamma_fallback()
        except Exception:
            gamma = None
        return float(logdet.item()), f"{mode}_active", gamma

    def evaluate(self) -> dict[str, Any]:
        terms = self.objective_terms(include_private=True)
        chisq_data = float(terms["chisq_data"])
        patch_energy = dict(terms["patch_energy"])
        prior_quad = float(terms["prior_quad"])
        prior_quad_by_seg = dict(terms["prior_quad_by_segment"])
        z = terms["_z"]
        theta_full = self._current_theta_full().detach().to(dtype=torch.float64)
        logdet_Q, logdet_Q_mode = self._logdet_Q(z)
        logdet_P = self._logdet_P()
        logdet_H, logdet_H_mode, gamma = self._hessian_metrics()
        drift = self.canonical_drift_metrics(theta_full=theta_full)

        total_patch = float(sum(patch_energy.values()))
        if logdet_H is None:
            log_evidence = None
        else:
            log_evidence = (
                -0.5 * (chisq_data + total_patch)
                + 0.5 * logdet_Q
                - 0.5 * prior_quad
                + 0.5 * logdet_P
                - 0.5 * logdet_H
            )

        gamma_segment = None if not isinstance(gamma, dict) else dict(gamma.get("segment", {}))
        gamma_prior_segment = None if not isinstance(gamma, dict) else dict(gamma.get("prior_segment", {}))
        gamma_source = None if not isinstance(gamma, dict) else gamma.get("source", None)
        metrics = {
            "chisq_data": chisq_data,
            "patch_energy": patch_energy,
            "prior_quad": prior_quad,
            "prior_quad_by_segment": prior_quad_by_seg,
            "logdet_Q": logdet_Q,
            "logdet_Q_mode": logdet_Q_mode,
            "logdet_P": logdet_P,
            "logdet_H": logdet_H,
            "logdet_H_mode": logdet_H_mode,
            "log_evidence": log_evidence,
            "segment_alpha": {int(seg): float(self.segment_alpha(seg)) for seg in self._all_prior_segment_ids()},
            "model_segment_alpha": {int(seg): float(self._model_segment_alpha(seg)) for seg in self._all_model_segment_ids()},
            "gamma_segment": gamma_segment,
            "gamma_prior_segment": gamma_prior_segment,
            "gamma_source": gamma_source,
        }
        metrics.update(drift)
        self.state.last_metrics = metrics
        self.optimizer.state["evidence_metrics"] = metrics
        self.optimizer.state["evidence_canonical_drift"] = drift
        self._sync_state_to_optimizer()
        return metrics

    def prune_segment_delta(self, seg_idx: int, *, base_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        seg = int(seg_idx)
        active = self._active_list()
        if seg not in set(active):
            return {"segment": seg, "prune_delta": None}
        if len(active) <= int(self.cfg.prune_min_active):
            return {"segment": seg, "prune_delta": None}

        with self._preserve_metrics_state():
            base = base_metrics if base_metrics is not None else self.evaluate()
            base_log_evidence = base.get("log_evidence", None)
            if base_log_evidence is None:
                return {"segment": seg, "prune_delta": None}
            active_wo = [idx for idx in active if idx != seg]
            with self._temporary_segment_scope(active_indices=active_wo):
                pruned = self.evaluate()
            pruned_log_evidence = pruned.get("log_evidence", None)
            if pruned_log_evidence is None:
                return {"segment": seg, "prune_delta": None}
            return {
                "segment": seg,
                "prune_delta": float(pruned_log_evidence - base_log_evidence),
                "base_log_evidence": float(base_log_evidence),
                "pruned_log_evidence": float(pruned_log_evidence),
            }

    def suggest_prune_segments(
        self,
        *,
        active_indices=None,
        protected_indices=None,
    ) -> list[dict[str, Any]]:
        if not bool(getattr(self.cfg, "prune_enabled", True)):
            return []

        active = self._active_list() if active_indices is None else [int(v) for v in active_indices]
        protected = set(int(v) for v in (protected_indices or ()))
        remaining_floor = max(1, int(getattr(self.cfg, "prune_min_active", 1)))
        candidates = [seg for seg in active if seg not in protected]
        if len(active) <= remaining_floor or not candidates:
            return []

        with self._preserve_metrics_state():
            base_metrics = self.state.last_metrics if self.state.last_metrics is not None else self.evaluate()
            gamma_map = base_metrics.get("gamma_segment", None) or {}
            alpha_thr = getattr(self.cfg, "prune_alpha_threshold", None)
            gamma_thr = getattr(self.cfg, "prune_gamma_threshold", None)
            use_delta = bool(getattr(self.cfg, "prune_eval_delta", True))
            gain_thr = float(getattr(self.cfg, "prune_gain_threshold", 0.0))

            ranked: list[dict[str, Any]] = []
            for seg in candidates:
                alpha = float(self._model_segment_alpha(seg))
                gamma = gamma_map.get(int(seg), None)
                local = self.segment_local_evidence(seg, use_live_state=True)
                delta_info = self.prune_segment_delta(seg, base_metrics=base_metrics) if use_delta else {"prune_delta": None}
                prune_delta = delta_info.get("prune_delta", None)

                should_prune = False
                if alpha_thr is not None and alpha >= float(alpha_thr):
                    should_prune = True
                if gamma_thr is not None and gamma is not None and float(gamma) <= float(gamma_thr):
                    should_prune = True
                if prune_delta is not None and float(prune_delta) >= gain_thr:
                    should_prune = True

                if not should_prune:
                    continue

                ranked.append(
                    {
                        "segment": int(seg),
                        "alpha": alpha,
                        "gamma": None if gamma is None else float(gamma),
                        "local_gain": float(local.get("gain", 0.0)),
                        "prune_delta": None if prune_delta is None else float(prune_delta),
                    }
                )

        ranked.sort(
            key=lambda item: (
                -(float(item["prune_delta"]) if item["prune_delta"] is not None else float("-inf")),
                -float(item["alpha"]),
                float(item["gamma"]) if item["gamma"] is not None else float("inf"),
                int(item["segment"]),
            )
        )

        max_per_phase = max(0, int(getattr(self.cfg, "prune_max_per_phase", 1)))
        selected: list[dict[str, Any]] = []
        active_remaining = len(active)
        for item in ranked:
            if max_per_phase and len(selected) >= max_per_phase:
                break
            if (active_remaining - 1) < remaining_floor:
                break
            selected.append(item)
            active_remaining -= 1

        self.optimizer.state["evidence_prune_suggestions"] = {
            "selected": selected,
            "ranking": ranked,
        }
        return selected

    def maybe_update_segment_alphas(self, metrics: dict[str, Any]) -> bool:
        every = int(self.cfg.update_alpha_every_accepted)
        gamma = metrics.get("gamma_prior_segment", None)
        if gamma is None and (not self._is_stacked_composite_base_model()):
            gamma = metrics.get("gamma_segment", None)
        if every <= 0 or gamma is None:
            return False
        if (self.state.accepted_steps % every) != 0:
            return False
        if self.state.accepted_steps < int(getattr(self.cfg, "alpha_update_min_accepted_steps", 0)):
            return False

        theta = self._current_theta_full().detach().to(dtype=torch.float64)
        changed = False
        log_damping = float(getattr(self.cfg, "alpha_update_log_damping", 1.0))
        log_damping = min(max(log_damping, 0.0), 1.0)
        for seg_idx, gamma_s in gamma.items():
            seg_idx = int(seg_idx)
            if self.state.accepted_steps < self._prior_segment_enabled_after(seg_idx):
                continue
            if self._prior_segment_scale(seg_idx) <= 0.0:
                continue
            gmap = self.segment_maps[int(seg_idx)].to(theta.device)
            scale_diag = self.prior_scale_diag(int(seg_idx)).to(theta.device)
            center = self.prior_center(int(seg_idx)).to(theta.device)
            delta = theta.index_select(0, gmap) - center
            quad = float((scale_diag * (delta * delta)).sum().item())
            alpha_raw = float(gamma_s) / max(quad, 1e-12)
            alpha_raw = min(max(alpha_raw, float(self.cfg.alpha_min)), float(self.cfg.alpha_max))
            alpha_old = float(self.state.segment_alphas.get(seg_idx, self.cfg.segment_alpha_init))
            if log_damping < 1.0:
                log_old = math.log(max(alpha_old, float(self.cfg.alpha_min)))
                log_raw = math.log(max(alpha_raw, float(self.cfg.alpha_min)))
                alpha_new = math.exp((1.0 - log_damping) * log_old + log_damping * log_raw)
            else:
                alpha_new = alpha_raw
            alpha_new = min(max(alpha_new, float(self.cfg.alpha_min)), float(self.cfg.alpha_max))
            self.state.segment_alphas[seg_idx] = alpha_new
            if abs(alpha_new - alpha_old) > 1e-12 * max(1.0, abs(alpha_old), abs(alpha_new)):
                changed = True
        if changed:
            self._sync_state_to_optimizer()
        return changed

    def _maybe_recapture_prior_anchors_on_enable(self) -> bool:
        if not self.state.prior_segment_recapture_on_enable:
            return False
        target_step = int(self.state.accepted_steps)
        just_enabled = [
            int(seg_idx)
            for seg_idx in sorted(self.state.prior_segment_recapture_on_enable)
            if int(seg_idx) not in self.state.prior_segment_recaptured_on_enable
            and self._prior_segment_enabled_after(int(seg_idx)) == target_step
        ]
        if not just_enabled:
            return False
        theta_ref = self._current_theta_full().detach()
        self._set_prior_anchors_from_theta(just_enabled, theta_ref, overwrite=True)
        for seg_idx in just_enabled:
            self.state.segment_alphas[int(seg_idx)] = float(self.cfg.segment_alpha_init)
        self.state.prior_segment_recaptured_on_enable.update(just_enabled)
        return True

    def after_step(self, *, accepted: bool) -> bool:
        if not accepted:
            return False
        if bool(getattr(self.cfg, "update_only_in_normal_subphase", True)):
            subphase = str(self.optimizer.state.get("trainer_subphase", "Normal") or "Normal")
            if subphase != "Normal":
                return False
        if (not bool(getattr(self.cfg, "update_during_anneal", False))) and bool(self.optimizer.state.get("is_anneal", False)):
            return False
        self.state.accepted_steps += 1
        recaptured = self._maybe_recapture_prior_anchors_on_enable()
        every = int(getattr(self.cfg, "log_every_accepted", 1))
        alpha_every = int(self.cfg.update_alpha_every_accepted)
        need_log = every > 0 and (self.state.accepted_steps % every) == 0
        need_alpha = alpha_every > 0 and (self.state.accepted_steps % alpha_every) == 0
        if not (need_log or need_alpha):
            self._sync_state_to_optimizer()
            return recaptured
        metrics = self.evaluate()
        changed = self.maybe_update_segment_alphas(metrics) if need_alpha else False
        self._sync_state_to_optimizer()
        return bool(changed or recaptured)
