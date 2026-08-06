# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
import timeit
from typing import Any, Optional, Sequence, Tuple

# region imports
import torch

from nestynet.adaptors.param_refresh import _refresh_NestyNet_params, _refresh_NestyNet_params_many
from nestynet.optimizer import registry
from nestynet.optimizer.gauss_newton_ops import (
    JTJOperator,
    ResidualsModule,
    ScaledJTJ,
    SumJTJ,
    compute_total_loss,
)
from nestynet.utils.dtype_utils import get_real_dtype, real_scalar, safe_finfo

Tensor = torch.Tensor
# endregion


def _real_vdot(left: Tensor, right: Tensor) -> float:
    """Return the real Hermitian inner product of two parameter vectors."""
    return real_scalar(torch.vdot(left.reshape(-1), right.reshape(-1)))

class LMCoreMixin:
    def step(self, *args, **kwargs):
        """
        Optimizer entrypoint that activates this instance's provider-offsets scope,
        then delegates to the implementation.
        """
        # self.provider_offsets is created/finalized in Predictive_LM_Optimizer.__init__
        with registry.use_active_registry(self.provider_offsets):
            return self._step_implementation(*args, **kwargs)

    def _timing_record(self, key: str, ms: float) -> None:
        """Record lightweight timing telemetry for one optimizer component."""
        if not getattr(self, "timing_profile_enable", False):
            return
        if not math.isfinite(ms):
            return
        s = self.state
        s[f"timing_{key}_ms_total"] = float(s.get(f"timing_{key}_ms_total", 0.0)) + float(ms)
        s[f"timing_{key}_calls_total"] = int(s.get(f"timing_{key}_calls_total", 0)) + 1
        s[f"timing_iter_{key}_ms"] = float(s.get(f"timing_iter_{key}_ms", 0.0)) + float(ms)
        s[f"timing_iter_{key}_calls"] = int(s.get(f"timing_iter_{key}_calls", 0)) + 1

    def _timing_reset_iter(self) -> None:
        """Reset per-iteration timing counters."""
        if not getattr(self, "timing_profile_enable", False):
            return
        s = self.state
        for key in ("accum_f_sq", "block_assembly", "lm_linear_step"):
            s[f"timing_iter_{key}_ms"] = 0.0
            s[f"timing_iter_{key}_calls"] = 0

    def _observability_reset_iter(self) -> None:
        """Reset per-iteration observability counters without touching totals."""
        s = self.state
        for key in ("direct_predictor", "lm_subspace"):
            s[f"{key}_attempts_iter"] = 0
            s[f"{key}_success_iter"] = 0
        for key, value in (
            ("direct_pred_used", False),
            ("direct_pred_relres", None),
            ("direct_pred_tau", None),
            ("direct_pred_relres_euclid", None),
            ("direct_pred_tau_legacy", None),
            ("direct_pred_relres_minv", None),
            ("direct_pred_eta_dir", None),
            ("direct_pred_directional_defect", None),
            ("direct_pred_kappa_proxy", None),
            ("direct_pred_eta_eff", None),
            ("direct_pred_kappa_bound", None),
            ("direct_pred_tau_eff", None),
            ("direct_pred_kappa_target", None),
            ("direct_pred_gn_decrease", None),
            ("direct_pred_lm_decrease", None),
            ("direct_pred_validation", None),
            ("direct_pred_u_source", None),
            ("direct_pred_base_scale", None),
            ("direct_pred_base_scale_auto_min_norm_eig", None),
            ("direct_pred_dense_pos_modes", None),
            ("direct_pred_ritz_dim", None),
            ("direct_pred_ritz_pos_modes", None),
            ("direct_pred_ritz_theta_max", None),
            ("direct_pred_ritz_theta_min", None),
            ("direct_pred_ritz_eta_subspace", None),
            ("direct_pred_ritz_condition_proxy_subspace", None),
            ("direct_pred_ritz_kappa_bound_subspace", None),
            ("direct_pred_r", 0),
            ("spla_branch", None),
            ("spla_r_used", 0),
            ("spla_rho_gate", None),
            ("spla_rho_gate_quantile", None),
            ("spla_rho_gate_source", None),
            ("spla_rho_gate_row_tol", None),
            ("spla_rho_norm", None),
            ("spla_low_rho_reason", None),
            ("spla_base_rhs_relres_minv", None),
            ("spla_base_rhs_eta_dir", None),
            ("spla_base_rhs_directional_defect", None),
            ("spla_base_rhs_kappa_proxy", None),
            ("spla_base_rhs_eta_eff", None),
            ("spla_base_rhs_kappa_bound", None),
            ("spla_rhs_relres_minv", None),
            ("spla_rhs_eta_dir", None),
            ("spla_rhs_directional_defect", None),
            ("spla_rhs_kappa_proxy", None),
            ("spla_rhs_eta_eff", None),
            ("spla_rhs_kappa_bound", None),
            ("spla_controller_enabled", False),
            ("spla_controller_rank_schedule", None),
            ("spla_controller_rank_trials", None),
            ("spla_controller_rank_selected", 0),
            ("spla_controller_eta_target", None),
            ("spla_controller_eta_base", None),
            ("spla_controller_eta_selected", None),
            ("spla_controller_eta_probe_selected", None),
            ("spla_controller_eta_score_selected", None),
            ("spla_one_shot_used", False),
            ("spla_one_shot_label", None),
            ("spla_pcg_maxit_alg", None),
            ("spla_pcg_retry_used", False),
            ("spla_pcg_retry_reason", None),
            ("spla_model_family", None),
            ("spla_overlap_source", None),
            ("spla_base", None),
            ("spla_mixture_rho_gate", None),
            ("spla_mixture_rho_hat", None),
            ("spla_mixture_blocks", 0),
            ("spla_mixture_block_size", 0),
            ("spla_mixture_graph_cols", 0),
            ("spla_certificate_available", False),
            ("spla_certificate_kind", "none"),
            ("spla_certificate_requested_kind", None),
            ("spla_certificate_rho_gate", None),
            ("spla_certificate_block_count", 0),
            ("spla_certificate_row_count", 0),
            ("spla_certificate_graph_available", False),
            ("spla_certificate_graph_edges", 0),
            ("spla_certificate_aggregate_available", False),
            ("spla_certificate_aggregate_block_count", 0),
            ("spla_certificate_unavailable_reason", None),
            ("spla_rho_lev", None),
            ("spla_rho_gamma", None),
            ("spla_rho_coherence", None),
            ("spla_defect_exact", None),
            ("spla_u_source", None),
            ("spla_base_scale", None),
            ("spla_ritz_dim", None),
            ("spla_ritz_pos_modes", None),
            ("spla_ritz_theta_max", None),
            ("spla_ritz_theta_min", None),
            ("spla_ritz_eta_subspace", None),
            ("spla_ritz_condition_proxy_subspace", None),
            ("spla_ritz_kappa_bound_subspace", None),
            ("spla_coarse_rank", None),
            ("spla_coarse_source", None),
            ("spla_coarse_theta_max", None),
            ("spla_coarse_theta_min", None),
            ("spla_recycle_used", False),
            ("spla_recycle_candidate_cols", 0),
            ("spla_recycle_sources", ()),
            ("spla_recycle_incompatible", False),
            ("spla_balancing_used", False),
            ("spla_balancing_rank", 0),
            ("spla_balancing_source", None),
            ("spla_balancing_fallback", None),
            ("spla_balancing_condition", None),
            ("spla_balancing_coarse_exactness_relerr", None),
            ("spla_balancing_symmetry_relerr", None),
            ("spla_projected_deflated_used", False),
            ("local_subspace_used", False),
            ("local_subspace_dim", 0),
            ("local_subspace_relres", None),
            ("local_subspace_tau", None),
            ("local_subspace_components", None),
            ("local_subspace_basis_source", None),
            ("exact_curvature_last_info", None),
            ("local_subspace_exact_correction_used", False),
            ("local_subspace_exact_correction_rank", 0),
            ("local_subspace_exact_correction_shift", None),
            ("local_subspace_exact_correction_lift", None),
            ("local_subspace_exact_correction_eigmin", None),
            ("local_subspace_exact_correction_norm", None),
            ("local_subspace_exact_correction_eta_corr", None),
            ("local_subspace_exact_correction_eta_step", None),
            ("local_subspace_exact_correction_eta_step_guard", None),
            ("local_subspace_exact_correction_eta_step_corr", None),
            ("local_subspace_exact_correction_eta_omega", None),
            ("local_subspace_exact_correction_beta_blind", None),
            ("local_subspace_exact_correction_eta_cross", None),
            ("local_subspace_exact_response_rank", 0),
            ("local_subspace_exact_correction_negative_eig_count", 0),
            ("exact_curvature_live_probe_basis", None),
            ("exact_curvature_live_probe_EZ", None),
            ("exact_curvature_live_probe_info", None),
            ("exact_curvature_live_probe_amap_union", None),
            ("exact_curvature_live_probe_iter", None),
        ):
            s[key] = value
        s["bucket_solve_scope_last"] = None
        s["union_count_last"] = 0
        s["union_size_min_last"] = None
        s["union_size_mean_last"] = None
        s["union_size_max_last"] = None
        s["union_solver_modes_last"] = {}
        s["segment_cluster_active_last"] = False
        s["segment_cluster_summary_last"] = {}

    def _acceptance_mode(self) -> str:
        return str(getattr(self, "acceptance_eval_mode", "full") or "full").lower()

    def _active_evidence_controller(self):
        ctrl = getattr(self, "gauge_controller", None)
        if ctrl is not None and hasattr(ctrl, "evidence_controller"):
            ctrl = getattr(ctrl, "evidence_controller", None)
        if ctrl is None:
            ctrl = getattr(self, "evidence_controller", None)
        if ctrl is None or not hasattr(ctrl, "apply_prior_decay_schedule"):
            return None
        return ctrl

    def _apply_evidence_prior_decay_for_iter(self, it: int, p: Tensor) -> tuple[Tensor | None, Tensor | None]:
        ctrl = self._active_evidence_controller()
        if ctrl is None:
            return None, None
        try:
            changed = bool(ctrl.apply_prior_decay_schedule(int(it), sync=True))
        except Exception as exc:
            self.logger.warning(f"[LM] evidence prior-decay schedule failed: {exc}")
            changed = False
        manual_changed = bool(self.state.pop("evidence_prior_alpha_scale_changed", False))
        if not (changed or manual_changed):
            return None, None

        self.soft_reset()
        self._loss_cache_reset_iter()
        f_sq = self.accum_f_sq(self.residual_modules, p)
        fval_sq = None
        if self.residual_modules_val is not None:
            fval_sq = self.accum_f_sq(self.residual_modules_val, p)
        self.state["f_sq"] = f_sq
        self.state["chisq"] = float(f_sq.item())
        if fval_sq is not None:
            self.state["fval_sq"] = fval_sq
        self.state["evidence_prior_decay_recomputed_objective_iter"] = int(it)
        return f_sq, fval_sq

    def _acceptance_adaptive_enabled(self) -> bool:
        return (
            self._acceptance_mode() == "staged"
            and bool(getattr(self, "acceptance_adaptive_batches_enable", True))
        )

    def _distributed_is_initialized(self) -> bool:
        """Return True when distributed reductions should be active.

        Modes:
        - ``distributed_mode="none"``: always False (force single-process semantics).
        - ``distributed_mode="data"``: True only when torch.distributed is initialized.
        - missing/unknown mode: backward-compatible fallback to torch.distributed state.
        """
        mode = str(getattr(self, "distributed_mode", "auto") or "auto").lower()
        if mode == "none":
            return False
        try:
            dist_ready = bool(torch.distributed.is_available() and torch.distributed.is_initialized())
        except Exception:
            dist_ready = False

        if mode == "data":
            if not dist_ready:
                st = getattr(self, "state", None)
                already_noted = bool(st.get("distributed_mode_data_not_initialized_noted", False)) if isinstance(st, dict) else False
                if isinstance(st, dict) and (not already_noted):
                    st["distributed_mode_data_not_initialized_noted"] = True
                    logger = getattr(self, "logger", None)
                    if logger is not None:
                        try:
                            logger.info(
                                "[LM] distributed_mode='data' configured but torch.distributed is not initialized; "
                                "running without distributed reductions."
                            )
                        except Exception:
                            pass
            return dist_ready

        # Backward compatibility for callers that don't set distributed_mode.
        if mode not in ("auto", "data", "none"):
            logger = getattr(self, "logger", None)
            if logger is not None:
                try:
                    logger.warning(
                        f"[LM] Unknown distributed_mode='{mode}'; falling back to torch.distributed runtime state."
                    )
                except Exception:
                    pass
        return dist_ready

    def _distributed_reduce_enabled(self) -> bool:
        """Alias used by helper routines outside acceptance logic."""
        try:
            return bool(self._distributed_is_initialized())
        except Exception:
            return False

    def _distributed_world_size(self) -> int:
        """Return distributed world size when reductions are active, else 1."""
        if not self._distributed_reduce_enabled():
            return 1
        try:
            ws = int(torch.distributed.get_world_size())
        except Exception:
            ws = 1
        return max(1, ws)

    def _distributed_provider_scale(self, provider=None, *, uses_dataloader: bool | None = None) -> float:
        """Scale factor for provider contributions under data-parallel reduction.

        In data-parallel runs we all-reduce (SUM) gradients/operators/objective values.
        Providers that do not consume per-rank dataloader shards (analytic/global terms)
        would otherwise be over-counted by ``world_size`` because each rank contributes
        the same term. When ``scale_stateless_providers=True``, such providers are
        normalized by ``1/world_size``.
        """
        if not self._distributed_reduce_enabled():
            return 1.0
        if not bool(getattr(self, "scale_stateless_providers", True)):
            return 1.0

        if uses_dataloader is None:
            uses_dataloader = bool(getattr(provider, "uses_dataloader", True))
        if bool(uses_dataloader):
            return 1.0
        return 1.0 / float(self._distributed_world_size())

    def _acceptance_early_stop_runtime_enabled(self, early_stop_above: float | None) -> bool:
        """
        Runtime gate for early-stop objective evaluation.
        Early-stop is disabled under distributed execution to keep collectives aligned.
        """
        if (early_stop_above is None) or (not bool(getattr(self, "acceptance_early_stop_enable", True))):
            return False
        if not self._distributed_is_initialized():
            return True

        st = getattr(self, "state", None)
        already_noted = bool(st.get("acceptance_early_stop_disabled_distributed_noted", False)) if isinstance(st, dict) else False
        if isinstance(st, dict) and (not already_noted):
            st["acceptance_early_stop_disabled_distributed_noted"] = True
            logger = getattr(self, "logger", None)
            if logger is not None:
                try:
                    logger.info(
                        "[LM] acceptance early-stop disabled under distributed mode; "
                        "falling back to full objective evaluation (cache remains active)."
                    )
                except Exception:
                    pass
        return False

    def _acceptance_probe_batches(self) -> Optional[int]:
        n_cfg = int(getattr(self, "acceptance_probe_batches", 0) or 0)
        if n_cfg <= 0:
            return None
        if self._acceptance_adaptive_enabled():
            n_dyn = int(self.state.get("acceptance_probe_batches_dyn", n_cfg))
            return max(1, n_dyn)
        return n_cfg

    def _acceptance_confirm_batches(self, probe_batches: Optional[int]) -> Optional[int]:
        n_cfg = int(getattr(self, "acceptance_confirm_batches", 0) or 0)
        if n_cfg <= 0:
            return None
        n = n_cfg
        if self._acceptance_adaptive_enabled():
            n = int(self.state.get("acceptance_confirm_batches_dyn", n_cfg))
        if probe_batches is None:
            return max(1, n)
        return max(n, probe_batches)

    def _acceptance_adjust_dynamic_batches(self, delta: int, *, reason: str) -> None:
        """Apply an integer up/down adjustment to staged probe/confirm budgets."""
        if delta == 0:
            return
        probe_cfg = int(getattr(self, "acceptance_probe_batches", 0) or 0)
        if probe_cfg <= 0:
            return
        s = self.state
        probe_cur = int(s.get("acceptance_probe_batches_dyn", probe_cfg))
        min_probe = max(1, int(getattr(self, "acceptance_probe_batches_min", 1) or 1))
        probe_cap_cfg = int(getattr(self, "acceptance_probe_batches_max", 0) or 0)
        max_probe = max(min_probe, probe_cap_cfg if probe_cap_cfg > 0 else max(probe_cfg * 8, min_probe))
        probe_new = min(max_probe, max(min_probe, probe_cur + int(delta)))

        confirm_cfg = int(getattr(self, "acceptance_confirm_batches", 0) or 0)
        if confirm_cfg > 0:
            confirm_cur = int(s.get("acceptance_confirm_batches_dyn", max(confirm_cfg, probe_cfg)))
            confirm_cap_cfg = int(getattr(self, "acceptance_confirm_batches_max", 0) or 0)
            max_confirm = max(
                max_probe,
                confirm_cap_cfg if confirm_cap_cfg > 0 else max(max(confirm_cfg, probe_cfg) * 8, max_probe),
            )
            confirm_floor = max(probe_new, confirm_cfg)
            confirm_new = min(max_confirm, max(confirm_floor, confirm_cur + int(delta)))
        else:
            confirm_new = int(s.get("acceptance_confirm_batches_dyn", 0))

        changed = (probe_new != probe_cur) or (confirm_cfg > 0 and confirm_new != confirm_cur)
        if not changed:
            return
        s["acceptance_probe_batches_dyn"] = probe_new
        if confirm_cfg > 0:
            s["acceptance_confirm_batches_dyn"] = confirm_new
        s["acceptance_adaptive_updates_iter"] = 1 + int(s.get("acceptance_adaptive_updates_iter", 0))
        s["acceptance_adaptive_updates_total"] = 1 + int(s.get("acceptance_adaptive_updates_total", 0))
        s["acceptance_adaptive_last_reason"] = str(reason)
        s["acceptance_adaptive_last_delta"] = int(delta)

    def _acceptance_adapt_from_stage(self, stage: str | None = None) -> None:
        """
        Adapt staged probe/confirm batch budgets using latest stage margins.
        Increases budget near decision boundaries; decreases on decisive outcomes.
        """
        if not self._acceptance_adaptive_enabled():
            return
        rel_band = float(max(0.0, getattr(self, "acceptance_stage_rel_band", 0.02)))
        if rel_band <= 0.0:
            return

        stage_l = str(stage or self.state.get("accept_stage_last", "")).lower()
        if not stage_l:
            return

        lo_frac = float(max(0.0, getattr(self, "acceptance_adaptive_margin_lo", 0.15)))
        hi_frac = float(max(lo_frac, getattr(self, "acceptance_adaptive_margin_hi", 0.50)))
        lo = rel_band * lo_frac
        hi = rel_band * hi_frac

        def _delta_from_rel(rel_val: Any, *, rejected: bool) -> int:
            try:
                r = float(rel_val)
            except Exception:
                return 0
            if not math.isfinite(r):
                return 0
            margin = (r - rel_band) if rejected else (rel_band - r)
            if margin < lo:
                return +1
            if margin > hi:
                return -1
            return 0

        rel_probe = self.state.get("accept_stage_probe_rel", None)
        rel_confirm = self.state.get("accept_stage_confirm_rel", None)

        delta = 0
        if stage_l == "probe_reject":
            delta = _delta_from_rel(rel_probe, rejected=True)
        elif stage_l == "confirm_reject":
            delta = _delta_from_rel(rel_confirm, rejected=True)
        elif stage_l in ("confirm_accept", "full_accept"):
            rel_ref = rel_confirm if rel_confirm is not None else rel_probe
            delta = _delta_from_rel(rel_ref, rejected=False)
        elif stage_l in ("confirm_reject_band",):
            delta = +1
        elif stage_l in ("full_reject",):
            # Most conservative response: staged gate passed, full objective rejected.
            delta = +2

        self._acceptance_adjust_dynamic_batches(delta, reason=stage_l)

    def _sync_eval_params(self, modules: Sequence["ResidualsModule"], p_vec: torch.Tensor) -> None:
        """Keep model/provider params synchronized with p_vec for objective calls."""
        # _copy_into_params already refreshes every provider of the training and
        # validation modules; only refresh providers outside that set (rare:
        # custom module lists passed directly to accum_f_sq).
        self._copy_into_params(self.params, p_vec)
        known = {
            id(pr)
            for rm in self.residual_modules
            for pr in getattr(rm, "providers", [])
        }
        if self.residual_modules_val is not None:
            known.update(
                id(pr)
                for rm in self.residual_modules_val
                for pr in getattr(rm, "providers", [])
            )
        extra = [
            pr
            for rm in modules
            for pr in getattr(rm, "providers", [])
            if id(pr) not in known
        ]
        if extra:
            _refresh_NestyNet_params_many(extra, p_vec)

    def _adaptive_group_mode(self) -> str:
        return str(getattr(self, "adaptive_group_weights", "none") or "none").lower()

    def _set_adaptive_module_weight(self, rm: "ResidualsModule", scale: float) -> None:
        base = float(getattr(rm, "adaptive_base_weight", getattr(rm, "weight", 1.0)))
        rm.adaptive_base_weight = base
        rm.adaptive_weight = float(scale)
        rm.weight = base * float(scale)

    def _update_adaptive_group_weights(self, p_vec: torch.Tensor, it: int) -> None:
        mode = self._adaptive_group_mode()
        if mode not in {"ntk", "lra"}:
            return

        pde_modules: list[ResidualsModule] = []
        constraint_modules: list[ResidualsModule] = []
        for rm in self.residual_modules:
            role = str(getattr(rm, "adaptive_role", "") or "").lower()
            if role == "pde":
                pde_modules.append(rm)
            elif role == "constraint":
                constraint_modules.append(rm)
        if not pde_modules or not constraint_modules:
            return

        tracked_modules = list(dict.fromkeys(pde_modules + constraint_modules))
        saved: list[tuple[ResidualsModule, float, float, float]] = []
        for rm in tracked_modules:
            base = float(getattr(rm, "adaptive_base_weight", getattr(rm, "weight", 1.0)))
            scale = float(getattr(rm, "adaptive_weight", 1.0))
            saved.append((rm, float(getattr(rm, "weight", base * scale)), base, scale))
            rm.adaptive_base_weight = base
            rm.adaptive_weight = scale
            rm.weight = base

        try:
            self._sync_eval_params(self.residual_modules, p_vec)

            g_pde = self._accum_gradient(pde_modules, p_vec)
            g_pde_abs = g_pde.detach().abs()
            pde_max = max(float(g_pde_abs.max().item()), 1e-30)

            if mode == "ntk":
                g_constraint = self._accum_gradient(constraint_modules, p_vec)
                grad_r = max(float(g_pde.square().sum().item()), 1e-30)
                grad_b = max(float(g_constraint.square().sum().item()), 1e-30)
                pde_scale = (grad_r + grad_b) / grad_r
                constraint_scale = (grad_r + grad_b) / grad_b
                for rm in pde_modules:
                    self._set_adaptive_module_weight(rm, pde_scale)
                for rm in constraint_modules:
                    self._set_adaptive_module_weight(rm, constraint_scale)
            else:
                alpha = float(getattr(self, "adaptive_group_alpha", 0.1))
                alpha = min(max(alpha, 0.0), 1.0)
                for rm in pde_modules:
                    self._set_adaptive_module_weight(rm, 1.0)
                for rm in constraint_modules:
                    g_rm = self._accum_gradient([rm], p_vec)
                    mean_abs = max(float(g_rm.detach().abs().mean().item()), 1e-30)
                    scale_prev = float(getattr(rm, "adaptive_weight", 1.0))
                    lam_hat = pde_max / mean_abs
                    self._set_adaptive_module_weight(rm, (1.0 - alpha) * scale_prev + alpha * lam_hat)
        except Exception as exc:
            for rm, weight_old, base, scale in saved:
                rm.weight = weight_old
                rm.adaptive_base_weight = base
                rm.adaptive_weight = scale
            st = getattr(self, "state", None)
            if isinstance(st, dict):
                st["adaptive_group_update_error"] = type(exc).__name__
                st["adaptive_group_update_failed_iter"] = 1 + int(st.get("adaptive_group_update_failed_iter", 0))
                st["adaptive_group_update_failed_total"] = 1 + int(st.get("adaptive_group_update_failed_total", 0))
            logger = getattr(self, "logger", None)
            if logger is not None:
                try:
                    logger.warning(
                        f"[LM] adaptive_group_weights='{mode}' update failed at iter={it}: "
                        f"{type(exc).__name__}; keeping previous module weights."
                    )
                except Exception:
                    pass
            return

        st = getattr(self, "state", None)
        if isinstance(st, dict):
            st["adaptive_group_mode"] = mode
            st["adaptive_group_update_iter"] = int(it)
            st["adaptive_group_updates_iter"] = 1 + int(st.get("adaptive_group_updates_iter", 0))
            st["adaptive_group_updates_total"] = 1 + int(st.get("adaptive_group_updates_total", 0))
            weight_snapshot: dict[str, float] = {}
            effective_snapshot: dict[str, float] = {}
            for idx, rm in enumerate(tracked_modules):
                label = str(getattr(rm, "adaptive_label", "") or "").strip().lower()
                if not label:
                    label = f"{str(getattr(rm, 'adaptive_role', 'group') or 'group').lower()}_{idx}"
                if label in weight_snapshot:
                    label = f"{label}_{idx}"
                weight_snapshot[label] = float(getattr(rm, "adaptive_weight", 1.0))
                effective_snapshot[label] = float(getattr(rm, "weight", 1.0))
            st["adaptive_group_weights_snapshot"] = weight_snapshot
            st["adaptive_group_effective_weights_snapshot"] = effective_snapshot

    def _prox_aux_units(self) -> list[tuple["ResidualsModule", Any]]:
        """Return active proximal auxiliary providers paired with their modules."""
        units: list[tuple["ResidualsModule", Any]] = []
        for rm in getattr(self, "residual_modules", []) or []:
            for pr in getattr(rm, "providers", ()) or ():
                if bool(getattr(pr, "is_prox_aux_block", False)) and bool(getattr(pr, "enabled", True)):
                    units.append((rm, pr))
        return units

    def _prox_aux_after_iteration(
        self,
        *,
        accepted: bool,
        p_vec: torch.Tensor,
        accepted_count: int,
        damping: float | None,
    ) -> bool:
        """Update proximal auxiliary state only after accepted LM steps.

        Returns True when Z/u/rho changed and the augmented baseline should be
        recomputed before the next LM iteration.
        """
        units = self._prox_aux_units()
        if not units:
            return False

        if not accepted:
            for _, pr in units:
                note = getattr(pr, "note_lm_result", None)
                if callable(note):
                    note(accepted=False, damping=damping)
            self.state["prox_aux_last_accepted"] = False
            return False

        # Ensure wrapped providers observe the final accepted parameter vector,
        # including possible quadratic extrapolation, L-BFGS, or reseeding.
        self._sync_eval_params(self.residual_modules, p_vec)

        diagnostics: dict[str, Any] = {}
        for rm, pr in units:
            updater = getattr(pr, "update_from_module", None)
            if not callable(updater):
                continue
            try:
                block_diags = updater(
                    rm,
                    device=self.device,
                    accepted_count=int(accepted_count),
                    damping=damping,
                )
                diagnostics[getattr(pr, "name", f"prox_aux_{id(pr)}")] = block_diags
            except Exception as exc:
                self.logger.warning(
                    f"[LM] proximal auxiliary block {getattr(pr, 'name', type(pr).__name__)} update failed: {exc}"
                )
                raise

        self.state["prox_aux_last_accepted"] = True
        self.state["prox_aux_last"] = diagnostics
        self.state["prox_aux_updates_total"] = 1 + int(self.state.get("prox_aux_updates_total", 0))
        return True

    def _loss_cache_reset_iter(self) -> None:
        """Reset acceptance objective cache at LM-iteration boundaries."""
        self.state["acceptance_loss_cache_hits_iter"] = 0
        self.state["acceptance_loss_cache_miss_iter"] = 0
        self.state["acceptance_early_stop_hits_iter"] = 0
        self.state["acceptance_eval_reorder_changed_iter"] = 0
        self.state["acceptance_adaptive_updates_iter"] = 0
        if not bool(getattr(self, "acceptance_loss_cache_enable", True)):
            self._acceptance_loss_cache = {}
            return
        self._acceptance_loss_cache = {}

    def _loss_cache_key(
        self,
        modules: Sequence["ResidualsModule"],
        p_vec: torch.Tensor,
        max_batches: int | None,
    ) -> tuple:
        """Build a stable cache key for acceptance objective evaluations."""
        try:
            ptr = int(p_vec.untyped_storage().data_ptr())
        except Exception:
            ptr = int(id(p_vec))
        ver = int(getattr(p_vec, "_version", 0))
        b = -1 if max_batches is None else int(max_batches)
        return (
            int(id(modules)),
            int(id(p_vec)),
            ptr,
            ver,
            int(p_vec.numel()),
            str(p_vec.device),
            str(p_vec.dtype),
            b,
        )

    def _accum_f_sq_cached(
        self,
        modules: Sequence["ResidualsModule"],
        p_vec: torch.Tensor,
        *,
        max_batches: int | None = None,
        early_stop_above: float | None = None,
    ) -> torch.Tensor:
        """
        Cached objective evaluation for acceptance plumbing.
        Cache scope is one outer LM iteration and key includes tensor storage+version.
        """
        use_early_stop = self._acceptance_early_stop_runtime_enabled(early_stop_above)
        if use_early_stop:
            return self.accum_f_sq(
                modules, p_vec, max_batches=max_batches, early_stop_above=float(early_stop_above)
            )

        if not bool(getattr(self, "acceptance_loss_cache_enable", True)):
            return self.accum_f_sq(modules, p_vec, max_batches=max_batches)

        cache = getattr(self, "_acceptance_loss_cache", None)
        if cache is None:
            cache = {}
            self._acceptance_loss_cache = cache

        key = self._loss_cache_key(modules, p_vec, max_batches)
        out = cache.get(key, None)
        if out is not None:
            # Preserve side-effect semantics: model/provider params track p_vec.
            self._sync_eval_params(modules, p_vec)
            self.state["acceptance_loss_cache_hits_iter"] = 1 + int(self.state.get("acceptance_loss_cache_hits_iter", 0))
            self.state["acceptance_loss_cache_hits_total"] = 1 + int(self.state.get("acceptance_loss_cache_hits_total", 0))
            return out

        out = self.accum_f_sq(modules, p_vec, max_batches=max_batches)
        cap = max(1, int(getattr(self, "acceptance_loss_cache_max_entries", 256)))
        if len(cache) >= cap:
            cache.clear()
        cache[key] = out
        self.state["acceptance_loss_cache_miss_iter"] = 1 + int(self.state.get("acceptance_loss_cache_miss_iter", 0))
        self.state["acceptance_loss_cache_miss_total"] = 1 + int(self.state.get("acceptance_loss_cache_miss_total", 0))
        return out

    def _candidate_loss(self, p_vec: torch.Tensor) -> torch.Tensor:
        """
        Candidate objective for acceptance logic.
        `full` mode -> full dataset loss (legacy behavior).
        `staged` mode -> probe-batch loss for cheap first-pass comparisons.
        """
        if self._acceptance_mode() != "staged":
            return self._accum_f_sq_cached(self.residual_modules, p_vec)
        probe_batches = self._acceptance_probe_batches()
        return self._accum_f_sq_cached(self.residual_modules, p_vec, max_batches=probe_batches)

    def _staged_accept_candidate(
        self,
        p_base: torch.Tensor,
        p_candidate: torch.Tensor,
        f_base_full: torch.Tensor,
        *,
        candidate_hint: Optional[torch.Tensor] = None,
        base_probe: Optional[torch.Tensor] = None,
        base_confirm: Optional[torch.Tensor] = None,
    ) -> tuple[bool, torch.Tensor, bool, str]:
        """
        Multi-fidelity acceptance gate.
        Returns: (accepted, candidate_loss_used, candidate_loss_is_full, decision_stage)
        """
        mode = self._acceptance_mode()
        full_threshold = float(f_base_full)
        if mode != "staged":
            f_cand = candidate_hint if candidate_hint is not None else self._accum_f_sq_cached(
                self.residual_modules, p_candidate, early_stop_above=full_threshold
            )
            return bool(f_cand < f_base_full), f_cand, True, "full"

        probe_batches = self._acceptance_probe_batches()
        if probe_batches is None:
            # Degenerate staged config -> full fallback
            f_cand = candidate_hint if candidate_hint is not None else self._accum_f_sq_cached(
                self.residual_modules, p_candidate, early_stop_above=full_threshold
            )
            return bool(f_cand < f_base_full), f_cand, True, "full_fallback"

        confirm_batches = self._acceptance_confirm_batches(probe_batches)
        rel_band = float(max(0.0, getattr(self, "acceptance_stage_rel_band", 0.02)))

        f_base_probe = base_probe if base_probe is not None else self._accum_f_sq_cached(
            self.residual_modules, p_base, max_batches=probe_batches
        )
        probe_threshold = float(f_base_probe) * (1.0 + rel_band)
        if candidate_hint is not None and float(candidate_hint) > probe_threshold:
            f_cand_probe = candidate_hint
        else:
            f_cand_probe = candidate_hint if candidate_hint is not None else self._accum_f_sq_cached(
                self.residual_modules, p_candidate, max_batches=probe_batches,
                early_stop_above=probe_threshold,
            )
        denom_probe = abs(float(f_base_probe)) + self.vtiny
        rel_probe = (float(f_cand_probe) - float(f_base_probe)) / denom_probe
        if rel_probe > rel_band:
            self.state["accept_stage_last"] = "probe_reject"
            self.state["accept_stage_probe_rel"] = rel_probe
            return False, f_cand_probe, False, "probe_reject"

        f_base_accept = f_base_probe
        if confirm_batches is not None and confirm_batches > probe_batches:
            f_base_confirm = base_confirm if base_confirm is not None else self._accum_f_sq_cached(
                self.residual_modules, p_base, max_batches=confirm_batches
            )
            confirm_threshold = float(f_base_confirm) * (1.0 + rel_band)
            f_cand_confirm = self._accum_f_sq_cached(
                self.residual_modules, p_candidate, max_batches=confirm_batches,
                early_stop_above=confirm_threshold,
            )
            denom_confirm = abs(float(f_base_confirm)) + self.vtiny
            rel_confirm = (float(f_cand_confirm) - float(f_base_confirm)) / denom_confirm
            if rel_confirm > rel_band:
                self.state["accept_stage_last"] = "confirm_reject"
                self.state["accept_stage_confirm_rel"] = rel_confirm
                return False, f_cand_confirm, False, "confirm_reject"
            f_base_accept = f_base_confirm
        else:
            f_cand_confirm = f_cand_probe

        if bool(getattr(self, "acceptance_full_on_accept", True)):
            f_cand_full = self._accum_f_sq_cached(
                self.residual_modules, p_candidate, early_stop_above=full_threshold
            )
            accepted = bool(f_cand_full < f_base_full)
            self.state["accept_stage_last"] = "full_accept" if accepted else "full_reject"
            return accepted, f_cand_full, True, self.state["accept_stage_last"]

        accepted = bool(f_cand_confirm < f_base_accept)
        self.state["accept_stage_last"] = "confirm_accept" if accepted else "confirm_reject_band"
        return accepted, f_cand_confirm, False, self.state["accept_stage_last"]

    def accum_f_sq(
        self,
        modules: Sequence["ResidualsModule"],
        p_vec: torch.Tensor,
        *,
        max_batches: int | None = None,
        early_stop_above: float | None = None,
    ) -> torch.Tensor:
        """
        Evaluate and return the total loss used for acceptance in LM, writing `p_vec` back
        into the model before evaluation.

        **Definition of the loss.**
        For each dataloader-backed provider contribution, we compute a true
        dataset-wide mean of the robust penalty over all scalar residuals seen
        across the consumed batches, then weight by the module's scalar weight.
        Analytic/PDE modules without a dataloader are treated as a single batch.
        Formally,

            L(θ) = Σ_u  w_u  (1 / N_u) Σ_i ρ(t_{u,i}(θ)),

        where `u` ranges over provider evaluation units, `w_u` is the effective
        module/provider weight, `N_u` is the total number of scalar residuals
        consumed for that unit, and `i` indexes those scalar residuals.

        This routine mirrors `compute_total_loss(...)` and the Gauss-Newton
        assembly: during accumulation we sum unnormalized Jᵀr and JᵀJ
        contributions over batches and divide once by the total residual count
        for the provider contribution, so repartitioning the same data across
        batches leaves the solved objective unchanged up to floating-point
        roundoff.

        Parameters
        ----------
        modules : Sequence[ResidualsModule]
            Residual-module instances whose contributions will be accumulated.
        p_vec : torch.Tensor
            Flattened parameter vector, shape (P,). It is written into the model prior
            to evaluation.
        max_batches : int | None
            Optional cap on the number of batches consumed per dataloader-backed module.
            ``None`` means full-dataset evaluation (legacy behavior).
        early_stop_above : float | None
            Optional rejection threshold for short-circuit objective evaluation.
            When provided, the kernel may return as soon as the partial objective
            provably exceeds this threshold.

        Returns
        -------
        torch.Tensor
            A scalar tensor on the optimizer's device equal to the
            module/provider-weighted dataset-wide mean objective as defined above.
        """
        t0 = timeit.default_timer() if getattr(self, "timing_profile_enable", False) else None
        self._sync_eval_params(modules, p_vec)

        # Cosmetic: pass temperature so printed loss reflects anneal
        with registry.use_active_registry(self.provider_offsets):
            out = compute_total_loss(
                modules, get_real_dtype(p_vec.dtype), p_vec.device,
                temperature=float(self.state.get("obs_temperature", 0.0)),
                max_batches=max_batches,
                early_stop_above=early_stop_above,
            )
        if t0 is not None:
            self._timing_record("accum_f_sq", (timeit.default_timer() - t0) * 1e3)
        return out

    # -------------------------------------------------------------------------
    # region Core LM orchestration
    # -------------------------------------------------------------------------
    def _step_implementation(self, *args: Any, **kwargs: Any) -> Tuple[float, Optional[float]]:
        """
        Perform a single Predictive LM iteration: block-wise solves, quadratic extrapolation,
        damping update, and convergence checks.

        Returns
        -------
        loss : float
            Current training sum-of-squares, or other loss function.
        loss_val : float or None
            Validation loss if `datagen_val` is active, otherwise None.
        """
        state = self.state

        p: Tensor = self._flat_params()
        num_params: int = p.size(0)
        try:
            state["_p_linearization"] = p.detach().clone()
            state["_p_linearization_iter"] = int(state.get("iter", 0) or 0)
        except Exception:
            pass

        if state['init']:
            if self.verbose:
                prefix = f"[LM {getattr(self,'tag','main')}]" if hasattr(self,'tag') else "[LM]"
                self.logger.info(f"{prefix} num_params: {num_params}")
            state['start_time'] = timeit.default_timer()

        # region Get state variables
        lam: float = state['lam']
        it: int = state['iter']
        iter_old: int = state['iter_old']
        chisq: float = state['chisq']
        chisq_old: Optional[float] = state['chisq_old']
        iaccept: int = state['iaccept']
        iaccept_Quad: int = state['iaccept_Quad']
        naccept: int = state['naccept']
        naccept_Quad: int = state['naccept_Quad']
        naccept_lin: int = state['naccept_lin']
        naccept_lbfgs: int = state.get('naccept_lbfgs', 0)
        last_lin: int = state['last_lin']
        f_sq: Tensor = state['f_sq']
        fval_sq: Optional[Tensor] = state['fval_sq']
        h_prev: Optional[Tensor] = state['h_prev']
        its_prev: int = state['its_prev']
        quad_jump: float = state['quad_jump']
        quad_attempts: int = state['quad_attempts']
        quad_skipped: int = state['quad_skipped']
        quad_prev_metric: float = state['quad_prev_metric']
        total_skipped_Quad: int = state['total_skipped_Quad']
        self.lambda_scheme = state['lambda_scheme']
        accepted_linear: bool = False
        # endregion

        self._timing_reset_iter()
        self._loss_cache_reset_iter()
        self._observability_reset_iter()

        scheduled_f_sq, scheduled_fval_sq = self._apply_evidence_prior_decay_for_iter(it, p)
        if scheduled_f_sq is not None:
            f_sq = scheduled_f_sq
            chisq = float(f_sq.item())
            if scheduled_fval_sq is not None:
                fval_sq = scheduled_fval_sq

        # Per-step baseline (used by forced reporting paths to show local improvement).
        try:
            self.state["_f_sq_pre_step"] = float(f_sq.item())
        except Exception:
            pass

        # ---- Optional external RHS gradient (from trainer) -------------------------
        g_extra_full: Optional[Tensor] = self._ext_rhs_vector(p, num_params)

        # region The Levenberg-Marquardt part
        with torch.no_grad():

            # The convention we're adopting throughout is that residuals are
            #   r = y - f(x, p)
            # also, that Jacobians are
            #   J = dr/dp = -df/dp

            p_h: Tensor
            p_h_lin: Tensor

            self._maybe_reprobe_sparsity(it)
            residual_rows_changed = self._prepare_epoch(it)
            self._update_adaptive_group_weights(p, it)

            # LM acceptance is meaningful only when the baseline and candidate
            # use the same residual rows.  PDE providers may refresh collocation,
            # boundary, or initial-condition points in ``prepare_epoch``; the
            # previous iteration's objective is then no longer a valid baseline.
            # The initial state also carries a sentinel f_sq=1e30, so initialize
            # it on the prepared rows before constructing the first candidate.
            if bool(state.get('init', False)) or residual_rows_changed:
                self._loss_cache_reset_iter()
                f_sq = self.accum_f_sq(self.residual_modules, p)
                chisq = float(f_sq.item())
                self.state['f_sq'] = f_sq
                self.state['chisq'] = chisq
                self.state['_f_sq_pre_step'] = chisq
                # Only (re)establish the convergence baseline (chisq_old) when the
                # residual ROWS changed mid-fit (PDE collocation/BC/IC refresh), where
                # the previous objective genuinely is no longer a valid baseline. On the
                # FIRST iteration, leave chisq_old at its None sentinel: the convergence
                # check refuses to fire without a real prior baseline, so an already-good
                # init (e.g. a plain-module leaf polish seeded from the surrogate) is not
                # frozen at its starting values by a spurious chisq_diff ~= 0 halt.
                if residual_rows_changed and not bool(state.get('init', False)):
                    chisq_old = chisq
                    self.state['chisq_old'] = chisq_old

            lam_eff, is_anneal = self._effective_lambda(lam, has_ext_rhs=(g_extra_full is not None))

            # 1) LM linear candidates (p+h, and linearized seed)
            p_h, p_h_lin, its_prev, pred_reduction, f_h_sq = self._lm_candidates(
                p, lam_eff, h_prev, it, g_extra_full
            )
            # Geometry for this linearization is now live: record the canonical medJ_op
            # This writes state["medJ_op"] and state["lam_over_medJ"].
            self._update_medJ_from_current_operator()

            # Decide whether to flip parameter scaling ON (affects the next iter).
            self._maybe_enable_parameter_scaling(p, lam, it)

            # 2a) enforce box constraints
            p_h, p_h_lin, lam_eff, box_changed = self._apply_box_constraints(p, p_h, p_h_lin, lam_eff)
            self.state["lambda_eff"] = float(lam_eff)  # box constraints may boost lambda
            if box_changed:
                f_h_sq = self._candidate_loss(p_h)  # loss at the projected candidate

            # 2b) enforce inequality constraints
            if self.constraints.has_ineq():
                p_h2, active_idx = self._apply_inequality_constraints(p, p_h, lam_eff)
                if active_idx:
                    p_h = p_h2
                    f_h_sq = self._candidate_loss(p_h)

            # 3) geodesic acceleration (optional)
            p_h, p_h_lin, f_h_sq, ga_applied = self._maybe_apply_ga(p, p_h, p_h_lin, f_h_sq, lam_eff, it)

            # 4) linear refinement (optional)
            p_h, f_h_sq, accepted_linear = self._maybe_linear_refine(p_h, p_h_lin, f_h_sq)

            # 5) accept + λ update
            accepted: bool = False
            lam_before_accept = float(lam)
            if self.lambda_scheme == "marquardt":  # The original and best !
                if is_anneal:
                    accepted, p_h, f_h_sq = self._accept_anneal(p, p_h, f_sq)
                    # λ unchanged by design during anneal
                else:
                    accepted, p_h, f_h_sq, lam = self._accept_marquardt(
                        p, p_h, f_sq, f_h_sq, lam, it, ga_applied, accepted_linear, pred_reduction)
                    # If we had disabled linear refinement earlier, turn it back on
                    # once damping is no longer dominating the geometry.
                    if accepted and (not self.linear_refinement) and self.auto_enable_linear_refinement:
                        lomj = self._lam_over_medJ_control_value()
                        if math.isfinite(lomj) and lomj < self.linref_lam_over_medJ_thresh:
                            self.linear_refinement = True
                            last_lin = it

            elif self.lambda_scheme == "dennis_more":  # very disappointing for highly non-linear problems
                accepted, lam, switched = self._accept_dennis_more(lam, pred_reduction, f_sq, f_h_sq, it)
                if switched:
                    if self.auto_enable_linear_refinement:
                        self.linear_refinement = True    # re-enable linear refinement if switching to Marquardt
                        last_lin = it
            else:
                raise ValueError(f"Unknown lambda_scheme: {self.lambda_scheme}")

            # 5b) L-BFGS escape hatch (when LM stalls on consecutive rejections)
            # NOTE: L-BFGS escape is disabled for complex parameters because
            # Wirtinger calculus (J^H vs J^T, conjugate inner products) is not
            # yet implemented in the L-BFGS code paths.
            _lbfgs_fired = False
            if getattr(self, 'lbfgs_escape_enable', False) and not is_anneal and not p.is_complex():
                if not accepted:
                    lam_increased = bool(float(lam) > (lam_before_accept + max(self.vtiny, 1e-15 * max(1.0, abs(lam_before_accept)))))
                    if lam_increased:
                        state['lbfgs_lambda_increase_count'] = state.get('lbfgs_lambda_increase_count', 0) + 1
                    state['lbfgs_consecutive_rejects'] = state.get('lbfgs_consecutive_rejects', 0) + 1
                    n_rej = state['lbfgs_consecutive_rejects']
                    i_lam = int(state.get('lbfgs_lambda_increase_count', 0))
                    max_att = int(getattr(self, 'lbfgs_escape_max_attempts', 3))
                    lam_stride = max(1, int(getattr(self, 'lbfgs_escape_lambda_increases_per_attempt', 1)))
                    if lam_stride <= 1:
                        lbfgs_cadence_ok = True
                    else:
                        lbfgs_cadence_ok = lam_increased and (i_lam > 0) and (i_lam % lam_stride == 0)

                    # --- Tier 1: warm one-shot L-BFGS probe (cheap, fires on every rejection with lambda increase) ---
                    warm_enable = bool(getattr(self, 'lbfgs_warm_enable', False))
                    warm_secant_gate_ready = True
                    if warm_enable:
                        warm_secant_gate_ready = self._lbfgs_warm_secant_gate_ready(
                            lam_increased=lam_increased,
                            n_rej=n_rej,
                        )
                    if warm_enable and lam_increased and warm_secant_gate_ready and not _lbfgs_fired:
                        # Compute trust radius from the rejected LM step (in scaled coords if scaling is active)
                        h_lm = p_h - p
                        S_diag = state.get("_last_S_diag", None)
                        if S_diag is not None and S_diag.numel() == h_lm.numel():
                            h_lm_norm = float(torch.linalg.norm(h_lm / S_diag)) + self.vtiny
                        else:
                            h_lm_norm = float(torch.linalg.norm(h_lm)) + self.vtiny
                        ok_warm, p_warm, f_warm, rho_warm = self._lbfgs_warm_probe(p, f_sq, h_lm_norm)
                        if ok_warm:
                            _lbfgs_fired = True
                            accepted = True
                            p_h = p_warm
                            f_h_sq = f_warm
                            naccept_lbfgs += 1
                            state['lam_at_cap_rejects'] = 0
                            state['halt'] = False
                            lam = self._update_lambda_TrustRegion(lam, rho_warm, accepted=True)
                            state['lbfgs_consecutive_rejects'] = 0
                            state['lbfgs_warm_consecutive_failures'] = 0
                        else:
                            state['lbfgs_warm_consecutive_failures'] = state.get('lbfgs_warm_consecutive_failures', 0) + 1

                    # --- Tier 2: full L-BFGS interlude (expensive, gated by consecutive failures) ---
                    if not _lbfgs_fired:
                        if warm_enable and warm_secant_gate_ready:
                            # When warm is active, gate full interlude on consecutive warm failures
                            warm_full_gate = int(getattr(self, 'lbfgs_warm_full_gate', 5))
                            full_interlude_ready = (
                                state.get('lbfgs_warm_consecutive_failures', 0) >= warm_full_gate
                                and n_rej >= self.lbfgs_escape_gate
                            )
                        else:
                            # Classic behavior: gate on consecutive rejections alone
                            full_interlude_ready = n_rej >= self.lbfgs_escape_gate

                        if full_interlude_ready and state.get('lbfgs_escape_attempts', 0) < max_att and lbfgs_cadence_ok:
                            self.logger.debug(
                                "[LM] %d consecutive rejections (lam=%.3g); triggering L-BFGS escape (attempt %d/%d)",
                                n_rej, lam, state.get('lbfgs_escape_attempts', 0) + 1, max_att,
                            )
                            ok, p_lbfgs, f_lbfgs = self._lbfgs_interlude(p, f_sq)
                            state['lbfgs_escape_attempts'] = state.get('lbfgs_escape_attempts', 0) + 1
                            # Reset after any attempt to avoid hammering L-BFGS back-to-back.
                            state['lbfgs_consecutive_rejects'] = 0
                            state['lbfgs_warm_consecutive_failures'] = 0
                            if ok:
                                _lbfgs_fired = True
                                accepted = True
                                p_h = p_lbfgs
                                f_h_sq = f_lbfgs
                                naccept_lbfgs += 1
                                state['lam_at_cap_rejects'] = 0
                                state['halt'] = False
                                if lam > self.lam0:
                                    self._reset_lambda()
                                lam = self.state['lam']
                else:
                    state['lbfgs_consecutive_rejects'] = 0

            mark_spla_step = getattr(self, "_spla_set_step_status", None)
            if callable(mark_spla_step) and str(state.get("spla_route_label", "") or ""):
                if accepted and not _lbfgs_fired:
                    mark_spla_step("nonlinear_decrease_accepted")
                    state["spla_objective_verified_inexact_step"] = bool(
                        str(state.get("spla_linear_status", "") or "") == "inexact_unenforced"
                    )
                else:
                    mark_spla_step("rejected")
                    state["spla_objective_verified_inexact_step"] = False

            # 6) upon acceptance
            if accepted:
                if self.use_quadratic_extrapolation and not _lbfgs_fired:
                    p_h, f_h_sq, quad_jump, quad_attempts, quad_skipped, quad_prev_metric, total_skipped_Quad, iaccept_Quad, naccept_Quad = \
                        self._maybe_quad_extrapolate(
                            p_h, f_h_sq, quad_jump, quad_attempts, quad_skipped, quad_prev_metric,
                            total_skipped_Quad, iaccept_Quad, naccept_Quad
                        )

                h_prev = p_h - p  # the accepted update vector
                if _lbfgs_fired:
                    clear_pending = getattr(self, "_spla_clear_pending_recycle", None)
                    if callable(clear_pending):
                        clear_pending()
                else:
                    publish_recycle = getattr(self, "_spla_publish_accepted_recycle", None)
                    if callable(publish_recycle):
                        publish_recycle(h_prev)
                p = p_h.clone()
                f_sq = f_h_sq.clone()

                # 6a) warm L-BFGS buffer push (harvest curvature from accepted LM steps)
                #
                # Use a one-iteration delay so (s, y) are correctly paired:
                #   s_prev  = p_k - p_{k-1}        (stashed last accepted iter)
                #   g_old   = g(p_{k-1})            (stashed last accepted iter)
                #   g_new   = g(p_k) = last_g_pure  (computed this iter by _lm_candidates)
                #   y       = g(p_k) - g(p_{k-1})   (matches s_prev)
                # Then stash the current step h_prev = p_{k+1} - p_k and g(p_k)
                # for next iteration's pair.
                if getattr(self, 'lbfgs_warm_enable', False) and self.subsample_batches is None and not _lbfgs_fired and not p.is_complex():
                    s_prev_warm = state.get('_lbfgs_warm_s_prev', None)
                    g_old_warm = state.get('_lbfgs_warm_g_prev', None)
                    g_new_warm = state.get('last_g_pure', None)
                    if s_prev_warm is not None and g_old_warm is not None and g_new_warm is not None:
                        y_warm = self._lbfgs_project_gradient(g_new_warm) - self._lbfgs_project_gradient(g_old_warm)
                        self._lbfgs_warm_push(s_prev_warm, y_warm)
                    # Stash current step and gradient for next iteration's pair.
                    if h_prev is not None:
                        state['_lbfgs_warm_s_prev'] = h_prev.detach().clone()
                    else:
                        state.pop('_lbfgs_warm_s_prev', None)
                    if g_new_warm is not None:
                        state['_lbfgs_warm_g_prev'] = g_new_warm.detach().clone()
                    state['lbfgs_warm_consecutive_failures'] = 0

                g_new_secant = state.get("last_g_pure", state.get("last_g", None))
                self._secant_diag_finalize_previous(g_new_secant)
                if not _lbfgs_fired:
                    self._secant_diag_stash_current(h_prev, g_new_secant)
                clear_projected = getattr(self, "_spla_clear_projected_candidate_cache", None)
                if callable(clear_projected):
                    clear_projected("accepted_step")
                try:
                    state["spla_linearization_epoch"] = int(state.get("spla_linearization_epoch", 0) or 0) + 1
                except Exception:
                    state["spla_linearization_epoch"] = 1
                # Keep SPLA no-candidate cooldown across accepted LM updates.
                # The cooldown is an explicit budget over subsequent linear solves;
                # clearing it here forced every accepted step to repeat the
                # expensive geometry preflight that had just found no candidates.
                gauge_ctrl = getattr(self, "gauge_controller", None)
                refresh_gauge = getattr(gauge_ctrl, "refresh_after_accepted_update", None)
                if callable(refresh_gauge):
                    should_refresh = True
                    should_refresh_reason = "legacy_refresh_hook"
                    should_refresh_gauge = getattr(gauge_ctrl, "should_refresh_after_accepted_update", None)
                    if callable(should_refresh_gauge):
                        try:
                            should_refresh, should_refresh_reason = should_refresh_gauge()
                        except Exception as exc:
                            should_refresh = True
                            should_refresh_reason = f"guard_error:{exc}"
                    try:
                        if not bool(should_refresh):
                            state["spla_gauge_refresh_last_accepted_iter"] = int(it)
                            state["spla_gauge_refresh_last_changed"] = False
                            state["spla_gauge_refresh_last_skipped"] = True
                            state["spla_gauge_refresh_last_skip_reason"] = str(should_refresh_reason)
                            state["spla_gauge_refresh_last_ms"] = 0.0
                        else:
                            t_gauge = timeit.default_timer()
                            try:
                                self._copy_into_params(self.params, p)
                                gauge_changed = bool(refresh_gauge())
                            finally:
                                gauge_ms = 1e3 * (timeit.default_timer() - t_gauge)
                                self._timing_record("spla_gauge_refresh", gauge_ms)
                                state["spla_gauge_refresh_last_ms"] = float(gauge_ms)
                            state["spla_gauge_refresh_last_accepted_iter"] = int(it)
                            state["spla_gauge_refresh_last_changed"] = bool(gauge_changed)
                            state["spla_gauge_refresh_last_skipped"] = False
                            state["spla_gauge_refresh_last_skip_reason"] = None
                    except Exception as exc:
                        state["spla_gauge_refresh_error"] = str(exc)
                        self.logger.warning(f"[LM] spla gauge refresh failed: {exc}")

                iaccept += 1; naccept += 1
                if accepted_linear:
                    naccept_lin += 1
                    last_lin = it
                # keep linear refinement's seed aligned with accepted p
                if self.linear_refinement:
                    p_h_lin.copy_(p_h)

            # 6b) post-L-BFGS cleanup: clear trajectory history since L-BFGS
            #     made a discontinuous jump in parameter space.
            if _lbfgs_fired:
                h_prev = None
                its_prev = 0
                self.quadratic_p_buffer.clear()
                self._lbfgs_warm_clear()
                self._secant_diag_clear_stash()
                clear_recycle = getattr(self, "_spla_clear_accepted_recycle", None)
                if callable(clear_recycle):
                    clear_recycle("lbfgs")
                clear_projected = getattr(self, "_spla_clear_projected_candidate_cache", None)
                if callable(clear_projected):
                    clear_projected("lbfgs")
            elif not accepted:
                clear_pending = getattr(self, "_spla_clear_pending_recycle", None)
                if callable(clear_pending):
                    clear_pending()

            # 7) opportunistic reseeding (after acceptance)
            if accepted and self.enable_reseeding and it < self.reseed_iter_cutoff:
                p, f_sq, fval_sq_new, chisq_new, h_prev_new, its_prev_new, did = self._maybe_reseed(p, f_sq, it)
                if did:
                    fval_sq = fval_sq_new if fval_sq_new is not None else fval_sq
                    chisq = chisq_new
                    chisq_old = chisq          # new baseline
                    h_prev = h_prev_new        # None
                    its_prev = its_prev_new or 0
                    self.quadratic_p_buffer.clear()
                    self._lbfgs_warm_clear()
                    self._secant_diag_clear_stash()
                    clear_recycle = getattr(self, "_spla_clear_accepted_recycle", None)
                    if callable(clear_recycle):
                        clear_recycle("reseed")
                    clear_projected = getattr(self, "_spla_clear_projected_candidate_cache", None)
                    if callable(clear_projected):
                        clear_projected("reseed")
                    self._reset_lambda()
                    lam =self.state['lam']

            aux_changed = self._prox_aux_after_iteration(
                accepted=accepted,
                p_vec=p,
                accepted_count=naccept,
                damping=float(lam),
            )
            if aux_changed:
                self._loss_cache_reset_iter()
                f_sq = self.accum_f_sq(self.residual_modules, p)
                chisq = float(f_sq.item())

            if it + 1 >= self.max_iter:
                self.logger.warning(f"[LM] Maximum iterations reached ({self.max_iter}); halting.")
                self.state['halt'] = True

            # 8) periodic reporting & convergence checks
            chisq_old, iaccept, iter_old, fval_sq = self._periodic_reporting(
                it, p, f_sq, chisq_old, naccept, naccept_lin, total_skipped_Quad,
                lam, iaccept, self.iter_check, iter_old, fval_sq, f_h_sq,
                naccept_lbfgs=naccept_lbfgs,
            )

            it += 1

        # endregion The main Levenberg-Marquardt part

        # 9) adaptive ridge floor for linear refinement
        last_lin = self._update_linear_refinement_ridge(it, last_lin, lam)

        # region Update optimizer state
        self._commit_state(
            lam=lam,
            iter=it,
            iter_old=iter_old,
            chisq=chisq,
            chisq_old=chisq_old,
            iaccept=iaccept,
            iaccept_Quad=iaccept_Quad,
            naccept=naccept,
            naccept_Quad=naccept_Quad,
            naccept_lin=naccept_lin,
            naccept_lbfgs=naccept_lbfgs,
            last_lin=last_lin,
            f_sq=f_sq,
            fval_sq=fval_sq,
            h_prev=h_prev,
            its_prev=its_prev,
            quad_jump=quad_jump,
            quad_attempts=quad_attempts,
            quad_skipped=quad_skipped,
            quad_prev_metric=quad_prev_metric,
            total_skipped_Quad=total_skipped_Quad,
            lambda_scheme=self.lambda_scheme,
        )
        # Keep nn.Parameters and provider-side cached/internal parameter views in
        # lockstep at the accepted point before returning from step().
        self._copy_into_params(self.params, p)
        # endregion

        if self.force_provider_sync:
            for rm in self.residual_modules:
                for pr in getattr(rm, "providers", ()):
                    _refresh_NestyNet_params(pr, p)   # cheap, cached permutation

        gauge_ctrl = getattr(self, "gauge_controller", None)
        if gauge_ctrl is None:
            gauge_ctrl = getattr(self, "evidence_controller", None)
        if gauge_ctrl is not None:
            try:
                evidence_changed = bool(gauge_ctrl.after_step(accepted=bool(accepted)))
            except Exception as exc:
                self.logger.warning(f"[LM] gauge_controller.after_step failed: {exc}")
                evidence_changed = False
            if evidence_changed:
                self.soft_reset()
                with registry.use_active_registry(self.provider_offsets):
                    f_sq = compute_total_loss(
                        self.residual_modules,
                        get_real_dtype(p.dtype),
                        p.device,
                        temperature=float(self.state.get("obs_temperature", 0.0)),
                    )
                self.state["f_sq"] = f_sq
                self.state["chisq"] = float(f_sq.item())
                self.state["chisq_old"] = float(f_sq.item())

        loss: float = f_sq.item()
        loss_val: Optional[float] = fval_sq.item() if self.datagen_val is not None and fval_sq is not None else None
        return loss, loss_val
    # endregion Core LM orchestration

    # -------------------------------------------------------------------------
    # region Per-iteration helpers (order mirrors _step_implementation)
    # -------------------------------------------------------------------------
    def _ext_rhs_vector(self, p: Tensor, num_params: int) -> Optional[Tensor]:
        """Optional external RHS gradient (from trainer).
        Returns a flat vector on the same device/dtype as `p`, or None if not provided/failed.
        """
        if self._ext_rhs_callback is None:
            return None
        try:
            g_extra = self._ext_rhs_callback(self.state)
            if g_extra is None:
                return None
            t = torch.as_tensor(g_extra, device=p.device, dtype=p.dtype).view(-1)
            if t.numel() != num_params:
                raise ValueError(f"external RHS callback returned {t.numel()} elements, expected {num_params}")
            return t
        except Exception as e:
            self.logger.warning(f"[LM] external RHS callback failed: {e}")
            return None

    def _update_medJ_from_current_operator(self) -> bool:
        """
        Compute the canonical geometry metric for this linearization:
            medJ_op := median(diag( (1/R) * J^T W J ))
        using the live global Gauss–Newton operator if available.
        Side effects:
            state["medJ_op"], state["lam_over_medJ"], state["lam_over_medJ_src"]
        Returns True if updated, False otherwise.
        """
        try:
            ops = getattr(self, "_A_ops_global", None)
            if not ops:
                return False
            Bglob = SumJTJ(ops)                  # fused global JTJ in operator geometry
            d = Bglob.diag()
            if d is None or d.numel() == 0:
                return False
            med = float(torch.median(d).item())
            if not math.isfinite(med) or med <= 0.0:
                return False
            self.state["medJ_op"] = med
            # Use the caller's λ (not λ_eff) for the objective, dimensionless ratio
            lam_now = float(self.state.get("lam", float("nan")))
            if math.isfinite(lam_now):
                self.state["lam_over_medJ"] = float(lam_now / max(med, self.vtiny))
                self.state["lam_over_medJ_src"] = "mean_weighted_op"
            return True
        except Exception:
            # Leave state unchanged on failure; gate code will skip if missing
            return False

    def _lam_over_medJ_control_value(self) -> float:
        """
        Return the geometry ratio used by control heuristics.

        ``lam_over_medJ_alg`` is the scale-invariant ratio derived from the
        actual LM system assembled in ``linalg.py``. Keep the older
        ``lam_over_medJ`` state value for diagnostics, but prefer the
        algorithmic quantity whenever it is available.
        """
        raw = self.state.get("lam_over_medJ_alg", None)
        if raw is None:
            raw = self.state.get("lam_over_medJ", None)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return float("inf")
        return val if math.isfinite(val) else float("inf")

    def _maybe_enable_parameter_scaling(self, p: Tensor, lam: float, it: int) -> None:
        """Simple, geometry-only policy for enabling column scaling.
        Turn it on exactly once when:
          (i) all segments have ever been active (if available),
          (ii) it >= parameter_scaling_iter_min,
          (iii) λ / median(diag(JᵀJ)) ≤ τ  (τ defaults to √ε of the working dtype),
          (iv) naccept ≥ scaling_min_accepted_steps (optional).
        No EMA/noise gate. Once enabled, it stays on."""
        if not self.enable_parameter_scaling or self.parameter_scaling:
            return
        # (i) wait until all segments have fired at least once (if model exposes it)
        bm = self._find_base_model()
        if bm is not None and hasattr(bm, "all_segments_ever_active") and not bm.all_segments_ever_active():
            return
        # (ii) iteration floor
        if it < int(getattr(self, "parameter_scaling_iter_min", 0)):
            return
        # (iii) curvature-dominated regime test (point 3)
        lomj = self._lam_over_medJ_control_value()
        if not math.isfinite(lomj):
            return
        tau_default = (safe_finfo(self.params[0].dtype).eps) ** 0.5  # ~1.5e-8 for float64
        tau = float(getattr(self, "scaling_lam_over_medJ_thresh", None) or tau_default)
        if lomj > tau:
            return
        # (iv) accepted-steps floor (optional)
        if int(self.state.get("naccept", 0)) < int(getattr(self, "scaling_min_accepted_steps", 0)):
            return
        # Enable once, record, and notify
        self.parameter_scaling = True
        self.state["parameter_scaling_ever_enabled"] = True
        self.state["scaling_enabled_iter"] = it
        self.state["scaling_enabled_lomj"] = lomj
        self.state["scaling_freeze_until"] = it + int(getattr(self, "scaling_freeze_iters", 0))
        if hasattr(self, "_lbfgs_warm_clear"):
            self._lbfgs_warm_clear()
        if hasattr(self, "_secant_diag_clear_stash"):
            self._secant_diag_clear_stash()
        self.logger.info(f"[LM] Parameter scaling ENABLED at iter={it} (λ/medJ_op≈{lomj:.3g} ≤ τ={tau:.3g})")
        # Let external reporters see the event
        try:
            for rep in getattr(self, "_reporters", []):
                rep(self, {"event":"scaling_enabled", "it":it, "lam":lam, "lomj":lomj, "tau":tau})
        except Exception:
            pass

    def _maybe_reprobe_sparsity(self, it: int) -> None:
        """Optional periodic sparsity re-probe for separable structure."""
        # region optional periodic sparsity re-probe
        if (self._separable_groups is not None and
            self._reprobe_separable_every is not None and
            it > 0 and it % self._reprobe_separable_every == 0):
            # Lazy import to avoid circular dependency
            from nestynet.optimizer.predictive_lm.sparsity import (
                incidence_to_groups,
                probe_jacobian_sparsity,
            )
            Sep = probe_jacobian_sparsity(self.residual_modules, batches_per_rm=2, device=self.device)
            self._separable_groups, self._dimension_map_full = incidence_to_groups(Sep)
        # endregion

    def _prepare_epoch(self, it: int) -> bool:
        """Let every provider get ready and report whether residual rows changed."""
        # let every provider get ready for this epoch:
        residual_rows_changed = False
        for rm in self.residual_modules:
            for pr in getattr(rm, "providers", []):
                if hasattr(pr, "prepare_epoch"):
                    changed = pr.prepare_epoch(it, device=self.device)
                    residual_rows_changed = residual_rows_changed or (
                        registry.provider_residual_rows_changed(pr, changed)
                    )
        return residual_rows_changed

    def _effective_lambda(self, lam: float, has_ext_rhs: bool) -> Tuple[float, bool]:
        """Apply observation temperature to produce an *effective* damping and flag anneal mode."""
        # Apply observation temperature by using an *effective* damping
        T_obs = float(self.state.get("obs_temperature", 0.0))
        is_anneal = has_ext_rhs or (T_obs > 0.0)
        self.state["is_anneal"] = bool(is_anneal)
        lam_eff = lam * (1.0 + T_obs)
        # Keep SPLA's lambda view in sync with the damping actually used to
        # build the operator: cached A_lambda products are reassembled from
        # lambda-independent parts using _spla_current_lambda, which prefers
        # this key over the base "lam".
        self.state["lambda_eff"] = float(lam_eff)
        return lam_eff, is_anneal

    def _lm_candidates(
        self, p: Tensor, lam_eff: float, h_prev: Optional[Tensor], it: int, g_extra_full: Optional[Tensor]
    ) -> Tuple[Tensor, Tensor, int, Optional[Tensor], Tensor]:
        """Run the block-wise LM update to produce linear candidates p+h and (optionally) a linearized seed.
        Returns (p_h, p_h_lin, its_prev, pred_reduction, f_h_sq).
        """
        p_h     = p.clone()
        p_h_lin = p.clone()
        its_prev, pred_reduction = self._blockwise_lm_update(
            p_h, p_h_lin, lam_eff,
            h_prev=h_prev, allow_gauss_seidel=True,
            iteration=it, lam_LM=lam_eff, g_extra_full=g_extra_full
        )
        # NOTE - p_h and p_h_lin have been updated in-place by _blockwise_lm_update()

        if str(getattr(self, "lambda_scheme", "marquardt")).lower() == "dennis_more":
            f_h_sq = self._accum_f_sq_cached(self.residual_modules, p_h)
        else:
            f_h_sq = self._candidate_loss(p_h)
        return p_h, p_h_lin, its_prev, pred_reduction, f_h_sq

    def _maybe_apply_ga(
        self, p: Tensor, p_h: Tensor, p_h_lin: Tensor, f_h_sq: Tensor, lam: float, it: int
    ) -> Tuple[Tensor, Tensor, Tensor, bool]:
        """Geodesic acceleration (GA): try a short correction along a = (JᵀJ + λI)⁻¹ d/d‖h‖ (Jᵀr)."""
        # region geodesic acceleration
        ga_applied = False
        # The GA correction 'a' solves an unconstrained auxiliary system, so
        # adding it breaks equality feasibility (A p != b).  Skip GA under
        # equality constraints (dogleg/quad-extrapolation are guarded likewise).
        if self.use_geodesic_acceleration and not self.constraints.has_eq():
            if it > 0 and lam > self.ga_lam_min:  # GA is rarely useful for small λ
                # g_old was saved by _blockwise_lm_update; fall back if missing
                g_old = self.state.get("last_g_pure", self.state.get("last_g", None))
                if g_old is None:
                    g_old = self._accum_gradient(self.residual_modules, p)  # pure Jᵀr

                # g_new at p + h  (p_h already contains p+h)
                g_new = self._accum_gradient(self.residual_modules, p_h)

                dg_dir = (g_new - g_old)
                norm_h = torch.linalg.norm(p_h - p) + self.vtiny
                dg_dir /= norm_h  # directional derivative

                # reuse the *same* linear solver we just used for h
                # JTJ operator list is still live in `its_prev` scope
                # NOTE: GA solves a *global* auxiliary system. Multiple Schur blocks
                # may coexist so we ignore any local recovery and just use 'a'.
                a, _, _, _ = self._lm_linear_step(
                    operators_nested=[self._last_JTJ_ops],
                    g_total=dg_dir,
                    n=p.numel(),
                    lam=lam,
                    x_prev=None,
                    tiny=self.tiny,
                    verbose=False,
                    verbose_chosen=False,
                )

                # safety-cap
                max_norm = self.ga_max_ratio * norm_h  # ga_max_ratio ~ 0.3
                an = torch.linalg.norm(a)
                if an > max_norm:
                    a = a * (max_norm / (an + self.vtiny))

                # back-tracking on alpha
                alpha = self.ga_alpha  # e.g. 0.5
                for _ in range(5):  # try up to 5 times
                    p_ga   = p + (p_h - p) + alpha * a
                    f_ga_sq= self._candidate_loss(p_ga)
                    if f_ga_sq < f_h_sq:
                        ga_applied = True  # mark GA acceptance
                        p_h, f_h_sq = p_ga, f_ga_sq  # accept GA
                        p_h_lin.copy_(p_h)  # start linear LS *from* GA
                        self.quadratic_p_buffer.appendleft(p_h.clone())
                        if self.verbose:
                            self.logger.debug(f"[LM] GA accepted: iter={it}, alpha={alpha:.3f},  ‖a‖/‖h‖={(an/(norm_h+self.vtiny)):.2f}")
                        break
                    alpha *= 0.5  # else shrink α
        # endregion
        return p_h, p_h_lin, f_h_sq, ga_applied

    def _maybe_linear_refine(self, p_h: Tensor, p_h_lin: Tensor, f_h_sq: Tensor) -> Tuple[Tensor, Tensor, bool]:
        """Optionally accept the linearized step if it reduces the objective further."""
        # The linearized step p_h_lin is the *unconstrained* LM step; swapping it
        # in would break equality feasibility (A p != b).  Keep the feasible
        # range-space step when equality constraints are active.
        if self.constraints.has_eq():
            return p_h, f_h_sq, False
        if self.linear_refinement:
            f_h_lin_sq = self._candidate_loss(p_h_lin)
            if f_h_lin_sq < f_h_sq:
                # if the linearized step is better, use it
                return p_h_lin.clone(), f_h_lin_sq.clone(), True
        return p_h, f_h_sq, False

    # Acceptance / backtracking / λ update
    def _accept_anneal(self, p: Tensor, p_h: Tensor, f_sq: Tensor) -> Tuple[bool, Tensor, Tensor]:
        """Anneal mode: keep λ unchanged; guard the step for finiteness/stability with a norm budget and backtracking."""
        # Anneal: keep λ unchanged, but guard the step for finiteness/stability.
        h_full = (p_h - p).clone()
        s = 1.0
        # optional norm budget specific to anneal
        anneal_max_step = getattr(self, "anneal_max_step_norm", None)
        if anneal_max_step is not None:
            hn = torch.linalg.norm(h_full) + 1e-16
            if bool(torch.isfinite(hn).item()) and hn > anneal_max_step:
                s = float(anneal_max_step / hn)

        allow_rise = float(getattr(self, "anneal_allow_rise", 1.0))   # e.g. 100% rise allowed
        shrink     = float(getattr(self, "anneal_backtrack_shrink", 0.5))
        max_tries  = int(getattr(self, "anneal_backtrack_max_tries", 6))

        accepted = False
        phi0 = f_sq
        anneal_threshold = (1.0 + allow_rise) * float(phi0)
        for _ in range(max_tries):
            p_try = p + s * h_full
            f_try = self._accum_f_sq_cached(
                self.residual_modules, p_try, early_stop_above=anneal_threshold
            )
            if bool(torch.isfinite(f_try).item()) and (f_try <= (1.0 + allow_rise) * phi0):
                p_h, f_h_sq = p_try, f_try
                accepted = True
                break
            s *= shrink

        if not accepted:
            # last resort: reject the step to keep anneal moving without crashing
            p_h.copy_(p)
            f_h_sq = f_sq.clone()
            accepted = True
        return accepted, p_h, f_h_sq

    def _marquardt_backtrack(
        self,
        p: Tensor,
        f_sq: Tensor,
        h_full: Tensor,
        g_full: Optional[Tensor],
        pred_reduction: Optional[Tensor],
        c1: float,
        max_tries: int,
        shrink: float,
        s_hint: Optional[float] = None,
        phi1_cached: Optional[float] = None,
        staged_base_probe: Optional[Tensor] = None,
        staged_base_confirm: Optional[Tensor] = None,
    ) -> Tuple[bool, Optional[Tensor], Optional[Tensor], Optional[float]]:
        """
        Back-tracking Armijo line-search along `h_full` (LM direction).
        Also computes a trust-ratio ρ(s) using the *actual* direction by evaluating
        g·h and hᵀ(JᵀJ)h directly. Optionally reuse `phi1_cached = φ(p + h)` to
        avoid an extra φ(1) evaluation.
        Returns: (accepted, p_try, f_try, rho).
        """
        # φ(p) = 0.5 * ||r(p)||^2
        phi0 = 0.5 * float(f_sq)
        staged_mode = (self._acceptance_mode() == "staged")

        # Directional derivative φ'(0) = g^T h (if available)
        phi_prime0: Optional[float] = None
        if g_full is not None and g_full.numel() == h_full.numel():
            phi_prime0 = _real_vdot(h_full, g_full)

        # Try to form h^T (J^T J) h for the *current* direction using cached global ops.
        hJTh: Optional[float] = None
        try:
            ops = getattr(self, "_A_ops_global", None)
            if ops:
                JTJ_h = None
                for op in ops:
                    v = op.matvec(h_full)
                    JTJ_h = v if JTJ_h is None else (JTJ_h + v)
                hJTh = _real_vdot(h_full, JTJ_h)
        except Exception:
            hJTh = None

        # Fallback: derive hJTh from an existing prediction only if consistent
        if hJTh is None and phi_prime0 is not None:
            pred_src = self.state.get("last_pred_reduction_pure", None)
            if pred_src is None:
                pred_src = pred_reduction
            if pred_src is not None:
                try:
                    pred1 = float(pred_src)
                    hJTh  = float(max(self.vtiny, -2.0 * (pred1 + phi_prime0)))
                except Exception:
                    hJTh = None

        def _rho_for_scale(s_val: float, phi_try: float) -> Optional[float]:
            # ρ(s) = (φ(0) - φ(sh)) / [ -s g·h - 0.5 s² hᵀ(JᵀJ)h ]
            if (phi_prime0 is None) or (hJTh is None):
                return None
            pred_s = (-s_val * phi_prime0) - 0.5 * (s_val * s_val) * hJTh
            if (not math.isfinite(pred_s)) or (pred_s <= self.vtiny):
                return None
            return (phi0 - phi_try) / pred_s

        # Initial step size
        s = float(s_hint if s_hint is not None else getattr(self, "backtrack_shrink", 0.5))

        # Quadratic guess: prefer exact GN quadratic if available; else finite-diff with cached φ(1)
        if phi_prime0 is not None and phi_prime0 < 0.0 and hJTh is not None and hJTh > self.vtiny:
            s_quad = -phi_prime0 / hJTh
            lo, hi = getattr(self, "backtrack_quad_clip", (0.1, 0.5))
            s = float(max(lo, min(hi, s_quad)))
        elif (not staged_mode) and phi_prime0 is not None and phi_prime0 < 0.0 and phi1_cached is not None:
            c = phi1_cached - phi0 - phi_prime0
            if c > 0.0:
                s_quad = -phi_prime0 / (2.0 * c)
                lo, hi = getattr(self, "backtrack_quad_clip", (0.1, 0.5))
                s = float(max(lo, min(hi, s_quad)))

        # Backtracking loop
        tries = 0
        for _ in range(max_tries):
            tries += 1
            p_try = p + s * h_full
            if staged_mode:
                ok_stage, f_try, f_try_is_full, _ = self._staged_accept_candidate(
                    p, p_try, f_sq,
                    base_probe=staged_base_probe,
                    base_confirm=staged_base_confirm,
                )
                if not ok_stage:
                    s *= shrink
                    continue
                finite = bool(torch.isfinite(f_try).item())
                if not finite:
                    s *= shrink
                    continue
                if f_try_is_full:
                    phi_try = 0.5 * float(f_try)
                    armijo_ok = True if phi_prime0 is None else (phi_try <= (phi0 + c1 * s * phi_prime0))
                    improve_ok = (phi_try < phi0)
                    rho = _rho_for_scale(s, phi_try) if (armijo_ok and improve_ok) else None
                    if improve_ok and armijo_ok:
                        self.state['last_bt_tries'] = tries
                        self.state['last_bt_s'] = s
                        return True, p_try, f_try, rho
                else:
                    # If full confirmation was disabled by config, accept the staged decision.
                    self.state['last_bt_tries'] = tries
                    self.state['last_bt_s'] = s
                    return True, p_try, f_try, None
            else:
                f_try = self._accum_f_sq_cached(
                    self.residual_modules, p_try, early_stop_above=float(f_sq)
                )
                phi_try = 0.5 * float(f_try)

                armijo_ok = True if phi_prime0 is None else (phi_try <= (phi0 + c1 * s * phi_prime0))
                finite = bool(torch.isfinite(f_try).item())
                if finite and (phi_try < phi0) and armijo_ok:
                    rho = _rho_for_scale(s, phi_try)
                    # diagnostics only
                    self.state['last_bt_tries'] = tries
                    self.state['last_bt_s'] = s
                    return True, p_try, f_try, rho
            s *= shrink

        # diagnostics on failure
        self.state['last_bt_tries'] = tries
        self.state['last_bt_s'] = 0.0
        return False, None, None, None

    def _try_dogleg(self, p: torch.Tensor, p_h_lm: torch.Tensor, f_sq: torch.Tensor) -> tuple[bool, torch.Tensor | None, torch.Tensor | None, float | None]:
        if not getattr(self, "use_dogleg_hybrid", False): return False, None, None, None
        if self.state.get("is_anneal", False):           return False, None, None, None
        if self.constraints.has_eq():                    return False, None, None, None
        if not getattr(self, "_A_ops_global", None):     return False, None, None, None

        Bglob = SumJTJ(self._A_ops_global)          # global Gauss–Newton operator
        g = self.state.get("last_g_pure", None)     # consistent with ρ prediction
        if g is None or g.numel() != p.numel():
            g = self._accum_gradient(self.residual_modules, p)

        # Column scaling as in _lm_linear_step (unscaled geometry remains the predictor)
        S_diag = None
        if self.parameter_scaling:
            dJ = Bglob.diag().clamp_min(self.tiny)
            s_raw = 1.0 / dJ.sqrt().clamp_min(1e-12)
            lo, hi = torch.quantile(s_raw, torch.tensor([0.05, 0.95], dtype=s_raw.dtype, device=s_raw.device))
            S_diag = s_raw.clamp(lo, hi)

        # Trust radius Δ: by default reuse the norm of the LM proposal (in the same norm)
        h_lm = (p_h_lm - p)
        if S_diag is not None:
            delta = torch.linalg.norm(h_lm / S_diag) + self.vtiny
        else:
            delta = torch.linalg.norm(h_lm) + self.vtiny

        # Compute dogleg step (in scaled coords if S_diag provided), then unscale
        h_dog = self._dogleg_step(Bglob, g, float(delta), S_diag)

        if h_dog is None: return False, None, None, None
        p_try = p + h_dog
        f_try = self._accum_f_sq_cached(
            self.residual_modules, p_try, early_stop_above=float(f_sq)
        )
        if not bool(torch.isfinite(f_try).item()) or not (f_try < f_sq):
            return False, None, None, None

        # ρ for the accepted step (same formula as used elsewhere)
        rho = None
        try:
            JTJ_h = Bglob.matvec(h_dog)
            phi0  = 0.5 * real_scalar(f_sq)
            phi1  = 0.5 * real_scalar(f_try)
            gh    = _real_vdot(g, h_dog)
            pred1 = -gh - 0.5 * _real_vdot(h_dog, JTJ_h)
            if math.isfinite(pred1) and pred1 > self.vtiny:
                rho = (phi0 - phi1) / pred1
        except Exception:
            rho = None
        return True, p_try, f_try, rho

    def _dogleg_step(self, Bop: JTJOperator, g_unscaled: torch.Tensor, delta: float, S_diag: torch.Tensor | None) -> torch.Tensor | None:
        # scale geometry if parameter_scaling is on
        if S_diag is not None:
            g = S_diag * g_unscaled
            B = ScaledJTJ(Bop, S=S_diag)
        else:
            g = g_unscaled
            B = Bop

        delta = max(float(delta), 0.0)
        delta2 = delta * delta
        g2 = max(_real_vdot(g, g), 0.0)
        if g2 <= self.vtiny:
            return torch.zeros_like(g_unscaled)

        def boundary_distance(point: Tensor, direction: Tensor) -> float:
            """Positive root of ||point + tau * direction|| = delta."""
            point_direction = _real_vdot(point, direction)
            direction2 = max(_real_vdot(direction, direction), self.vtiny)
            point2 = max(_real_vdot(point, point), 0.0)
            discriminant = max(
                point_direction * point_direction + direction2 * (delta2 - point2),
                0.0,
            )
            return (-point_direction + math.sqrt(discriminant)) / direction2

        # Cauchy point
        Bg = B.matvec(g)
        curvature = max(_real_vdot(g, Bg), self.vtiny)
        alpha = min(g2 / curvature, 1e12)
        h_sd = -alpha * g
        if _real_vdot(h_sd, h_sd) >= delta2:  # outside: return boundary along -g
            h = -(delta / math.sqrt(g2)) * g
            return S_diag * h if S_diag is not None else h

        if getattr(self, "dogleg_variant", "steihaug") != "steihaug":
            # --- Powell dogleg using coarse GN via PCG (older behavior) ---
            diagB = B.diag().real.clamp_min(self.tiny)
            M_inv = 1.0 / diagB
            h_gn, _ = self._pcg(
                -g,
                A=None,
                matvec=B.matvec,
                M_inv=M_inv,
                n=g.numel(),
                x0=None,
                rtol=float(getattr(self, "dogleg_rtol", 3e-3)),
                atol=0.0,
                maxit=int(getattr(self, "dogleg_max_cg_iters", 30)),
                track=False,
                verbose=False,
            )
            if _real_vdot(h_gn, h_gn) <= delta2:
                return S_diag * h_gn if S_diag is not None else h_gn
            q = h_gn - h_sd
            h = h_sd + boundary_distance(h_sd, q) * q
            return S_diag * h if S_diag is not None else h

        # --- Steihaug–Toint truncated CG (preferred) ---
        diagB = B.diag().real.clamp_min(self.tiny)
        inverse_diagonal = 1.0 / diagB

        def precond(vector):
            return inverse_diagonal * vector

        h = torch.zeros_like(g)
        r = g.clone()
        z = precond(r)
        direction = -z
        rz = max(_real_vdot(r, z), 0.0)
        rz0 = rz
        maxit = int(getattr(self, "dogleg_max_cg_iters", 30))
        rtol = float(getattr(self, "dogleg_rtol", 3e-3))
        for _ in range(maxit):
            B_direction = B.matvec(direction)
            directional_curvature = _real_vdot(direction, B_direction)
            if directional_curvature <= self.vtiny:
                h = h + boundary_distance(h, direction) * direction
                break
            step_size = rz / directional_curvature
            h_next = h + step_size * direction
            if _real_vdot(h_next, h_next) >= delta2:
                h = h + boundary_distance(h, direction) * direction
                break
            # standard CG update
            h = h_next
            r = r + step_size * B_direction
            z = precond(r)
            rz_new = max(_real_vdot(r, z), 0.0)
            if math.sqrt(rz_new) <= rtol * math.sqrt(rz0 + self.vtiny):
                break
            beta = rz_new / rz
            direction = -z + beta * direction
            rz = rz_new
        return S_diag * h if S_diag is not None else h

    def _accept_marquardt(
        self,
        p: Tensor,
        p_h: Tensor,
        f_sq: Tensor,
        f_h_sq: Tensor,
        lam: float,
        it: int,
        ga_applied: bool,
        accepted_linear: bool,
        pred_reduction: Optional[Tensor],
    ) -> Tuple[bool, Tensor, Tensor, float]:
        """Marquardt (normal phase): accept full step if improving; otherwise try Armijo backtracking; update λ via trust-ratio when available."""
        # ---------- Marquardt (Normal phase) ----------
        # Use the actual outer-loop iteration index for logging (avoids interleaving confusion).
        it_disp = int(it)
        # Freeze the trust-region λ for this *outer iteration* from the caller's value.
        # Line-search must not change λ; we only update it after accept/fail.
        lam_pre = float(lam)
        # Optional guard: warn if caller's λ and state λ disagree (helpful at sub-phase boundaries).
        if getattr(self, "debug_strict_lambda", False):
            try:
                lam_state = float(self.state.get("lam", lam_pre))
                if not math.isclose(lam_state, lam_pre, rel_tol=1e-12, abs_tol=0.0):
                    self.logger.debug(f"[LM][warn] outer_iter={it_disp} lam mismatch: arg={lam_pre} state={lam_state}")
            except Exception: pass

        # Case 1: full step already improves φ
        phi0 = 0.5 * float(f_sq)
        staged_mode = (self._acceptance_mode() == "staged")
        if staged_mode:
            self.state["accept_stage_last"] = "iter_start"
            self.state.pop("accept_stage_probe_rel", None)
            self.state.pop("accept_stage_confirm_rel", None)
        staged_base_probe: Optional[Tensor] = None
        staged_base_confirm: Optional[Tensor] = None
        if staged_mode:
            probe_batches = self._acceptance_probe_batches()
            if probe_batches is not None:
                staged_base_probe = self._accum_f_sq_cached(self.residual_modules, p, max_batches=probe_batches)
                confirm_batches = self._acceptance_confirm_batches(probe_batches)
                if confirm_batches is not None and confirm_batches > probe_batches:
                    staged_base_confirm = self._accum_f_sq_cached(self.residual_modules, p, max_batches=confirm_batches)

        full_step_accepted = False
        full_step_has_full_obj = True
        if staged_mode:
            full_step_accepted, f_h_sq, full_step_has_full_obj, _ = self._staged_accept_candidate(
                p, p_h, f_sq,
                candidate_hint=f_h_sq,
                base_probe=staged_base_probe,
                base_confirm=staged_base_confirm,
            )
        else:
            phi1 = 0.5 * float(f_h_sq)
            full_step_accepted = (phi1 < phi0) and bool(torch.isfinite(f_h_sq).item())

        if full_step_accepted:
            # ---- ρ for the full step (s=1), computed in the SAME geometry as the solve ----
            rho: Optional[float] = None
            if getattr(self, "use_rho_with_marquardt", False) and full_step_has_full_obj:
                h_full = (p_h - p)
                g_full = self.state.get("last_g_pure", self.state.get("last_g", None))
                phi1 = 0.5 * float(f_h_sq)

                def _pred_unscaled(h: Tensor, g: Optional[Tensor]) -> Optional[float]:
                    """Prediction using unscaled JᵀJ; prefer fused SumJTJ if available."""
                    try:
                        if g is None or g.numel() != h.numel():
                            return None
                        Aop_unscaled = self.state.get("_Aop_unscaled_sum", None)
                        if Aop_unscaled is not None:
                            JTJ_h = Aop_unscaled.matvec(h)
                        else:
                            ops = self.state.get("_A_ops_unscaled", None) or getattr(self, "_A_ops_global", None)
                            if not ops:
                                return None
                            JTJ_h = None
                            for op in ops:
                                v = op.matvec(h)
                                JTJ_h = v if JTJ_h is None else (JTJ_h + v)
                        val = -_real_vdot(h, g) - 0.5 * _real_vdot(h, JTJ_h)
                        return val if math.isfinite(val) else None
                    except Exception:
                        return None

                def _pred_via_lambda(h: Tensor) -> Optional[float]:
                    # Coordinate-invariant fallback in the SAME geometry as the solve:
                    # pred = 0.5 * ( λ · h'ᵀ D' h' - h'ᵀ g' ),  where (H' + λD') h' = -g'
                    try:
                        lam_here = float(lam)
                        if not math.isfinite(lam_here):
                            return None
                        D_cached = self.state.get("_diag_Dlm", None)
                        if not (torch.is_tensor(D_cached) and D_cached.numel() == h.numel()):
                            return None

                        # Get g' (gradient in solved geometry). Prefer cached; otherwise derive g' = S · g.
                        g_scaled = self.state.get("_last_g_scaled", None)
                        if not (torch.is_tensor(g_scaled) and g_scaled.numel() == h.numel()):
                            g_unscaled = self.state.get("last_g_pure", self.state.get("last_g", None))
                            S_try = self.state.get("_last_S_diag", None)
                            if torch.is_tensor(S_try) and torch.is_tensor(g_unscaled) \
                               and S_try.numel() == h.numel() and g_unscaled.numel() == h.numel():
                                g_scaled = S_try * g_unscaled
                            else:
                                return None

                        # Ensure step is expressed in the same coords as D' and g'.
                        S = self.state.get("_last_S_diag", None)
                        h_prime = (h / S) if (torch.is_tensor(S) and S.numel() == h.numel()) else h
                        Dh = D_cached * h_prime
                        val = 0.5 * (
                            lam_here * _real_vdot(h_prime, Dh)
                            - _real_vdot(h_prime, g_scaled)
                        )
                        return val if math.isfinite(val) else None
                    except Exception:
                        return None

                # Prefer the already-computed prediction (unscaled) when the step wasn't altered.
                pred1: Optional[float] = None
                if (not ga_applied) and (not accepted_linear) and (pred_reduction is not None):
                    try:
                        v = float(pred_reduction)
                        pred1 = v if math.isfinite(v) and v > self.vtiny else None
                    except Exception:
                        pred1 = None
                # Otherwise compute in unscaled coords; if unavailable, fall back to λ·D form.
                if pred1 is None:
                    pred1 = _pred_unscaled(h_full, g_full)
                if pred1 is None or not (math.isfinite(pred1) and pred1 > self.vtiny):
                    pred1 = _pred_via_lambda(h_full)
                if pred1 is not None and math.isfinite(pred1) and pred1 > self.vtiny:
                    rho = (phi0 - phi1) / pred1
                else:
                    rho = None
            self.state["last_rho"] = rho
            lam = self._update_lambda_TrustRegion(lam, rho, accepted=True) if self.use_rho_with_marquardt \
                  else self._update_lambda_TrustRegion(lam, None, accepted=True)
            if staged_mode:
                self._acceptance_adapt_from_stage(self.state.get("accept_stage_last", ""))
            return True, p_h, f_h_sq, lam

        # Case 2: try a dogleg fallback before Armijo (optional)
        if getattr(self, "use_dogleg_hybrid", False):
            if (getattr(self, "dogleg_when", "on_reject") == "on_reject") or (getattr(self, "dogleg_when") == "always"):
                ok_dog, p_dog, f_dog, rho_dog = self._try_dogleg(p, p_h, f_sq)
                if ok_dog:
                    self.state["last_rho"] = rho_dog
                    lam_post = self._update_lambda_TrustRegion(lam, rho_dog if self.use_rho_with_marquardt else None, accepted=True)
                    if self.verbose:
                        prefix = f"[LM {getattr(self,'tag','main')}]" if hasattr(self,'tag') else "[LM]"
                        self.logger.debug(f"{prefix} iter={it_disp}: dogleg ACCEPT (λ→{lam_post:.6g})")
                    if staged_mode:
                        self._acceptance_adapt_from_stage(self.state.get("accept_stage_last", ""))
                    return True, p_dog, f_dog, lam_post

        # Case 3: otherwise, backtrack along h with Armijo.  Scaling a
        # range-space step from an infeasible base point destroys affine
        # equality feasibility (A(p+s*h) != b for s != 1).  Backtracking remains
        # valid when both endpoints are feasible, since every point on that
        # line is feasible, and for non-exact penalty constraints.
        if getattr(self, "use_backtracking", True) and self._equality_backtracking_allowed(p, p_h):
            g_full = self.state.get("last_g_pure", self.state.get("last_g", None))   # Jᵀr at the baseline (if available)
            h_full = (p_h - p).clone()
            c1        = float(getattr(self, "backtrack_c1", 1e-4))
            max_tries = int(getattr(self, "backtrack_max_tries", 5))
            shrink    = float(getattr(self, "backtrack_shrink", 0.5))

            # Avoid mixing predictions if GA or linear refinement altered the direction
            pred_red_for_bt = None if (ga_applied or accepted_linear) else pred_reduction
            phi1_cached = None if staged_mode else (0.5 * float(f_h_sq))

            # Compute ρ for s=1 in case backtracking fails (guides λ update on rejection)
            rho_full: Optional[float] = None
            if (not staged_mode) and getattr(self, "use_rho_with_marquardt", False):
                try:
                    phi_prime0 = None
                    if g_full is not None and g_full.numel() == h_full.numel():
                        phi_prime0 = _real_vdot(h_full, g_full)
                    # Always use the *unscaled* JTJ to avoid mixing geometries
                    Aop_unscaled = self.state.get("_Aop_unscaled_sum", None)
                    if (phi_prime0 is not None) and (Aop_unscaled is not None):
                        JTJ_h = Aop_unscaled.matvec(h_full)
                        hJTh = _real_vdot(h_full, JTJ_h)
                        pred1 = -phi_prime0 - 0.5 * hJTh
                        if math.isfinite(pred1) and pred1 > self.vtiny:
                            rho_full = (phi0 - phi1) / pred1
                        # --- Invariant fallback in solved geometry (no JTJ needed) ---
                        if (rho_full is None) or (not math.isfinite(rho_full)):
                            try:
                                lam_here = float(lam)
                                if math.isfinite(lam_here):
                                    D_cached = self.state.get("_diag_Dlm", None)
                                    if torch.is_tensor(D_cached) and D_cached.numel() == h_full.numel():
                                        # Get g' (scaled) to match solved geometry.
                                        g_scaled = self.state.get("_last_g_scaled", None)
                                        S = self.state.get("_last_S_diag", None)
                                        if not (torch.is_tensor(g_scaled) and g_scaled.numel() == h_full.numel()):
                                            if torch.is_tensor(S) and torch.is_tensor(g_full) \
                                               and S.numel() == h_full.numel() and g_full.numel() == h_full.numel():
                                                g_scaled = S * g_full
                                        if torch.is_tensor(g_scaled) and g_scaled.numel() == h_full.numel():
                                            h_prime = (h_full / S) if (torch.is_tensor(S) and S.numel() == h_full.numel()) else h_full
                                            Dh = D_cached * h_prime
                                            pred1 = 0.5 * (
                                                lam_here * _real_vdot(h_prime, Dh)
                                                - _real_vdot(h_prime, g_scaled)
                                            )
                                            if math.isfinite(pred1) and pred1 > self.vtiny:
                                                rho_full = (phi0 - phi1) / pred1
                            except Exception:
                                pass
                except Exception:
                    rho_full = None

            if self.verbose:
                prefix = f"[LM {getattr(self,'tag','main')}]" if hasattr(self,'tag') else "[LM]"
                self.logger.debug(f"{prefix} iter={it_disp}: full-step rejected → Armijo (λ={lam_pre:.6g})")
            ok, p_try, f_try, rho = self._marquardt_backtrack(
                p, f_sq, h_full, g_full, pred_red_for_bt, c1, max_tries, shrink,
                s_hint=None, phi1_cached=phi1_cached,
                staged_base_probe=staged_base_probe, staged_base_confirm=staged_base_confirm,
            )
            if ok:
                self.state["last_rho"] = rho  # keep for logging
                # If we're not using ρ with Marquardt, ignore it for the λ update.
                rho_for_update = rho if self.use_rho_with_marquardt else None
                lam_post = self._update_lambda_TrustRegion(lam, rho_for_update, accepted=True)
                if self.verbose:
                    prefix = f"[LM {getattr(self,'tag','main')}]" if hasattr(self,'tag') else "[LM]"
                    s = self.state.get('last_bt_s','?'); k = self.state.get('last_bt_tries','?')
                    self.logger.debug(f"{prefix} iter={it_disp}: Armijo ACCEPT s={s} (tries={k}), λ→{lam_post:.6g}")
                if staged_mode:
                    self._acceptance_adapt_from_stage(self.state.get("accept_stage_last", ""))
                return True, p_try, f_try, lam_post

            # reject: update λ using ρ_full if available; be gentle when over-damped
            lam_new = self._update_lambda_TrustRegion(lam, rho_full if self.use_rho_with_marquardt else None, accepted=False)
            if lam_new >= self.lam_max:
                self.state['lam_at_cap_rejects'] = 1 + int(self.state.get('lam_at_cap_rejects', 0))
                if self.state['lam_at_cap_rejects'] >= self.max_lam_at_cap_rejects:
                    self.logger.error(f"[LM] **** Too many rejects at lam_max; halting. {self.lam_max=} {lam_new=}, iteration {it}")
                    # Force an immediate full iter-info line before this step exits.
                    # This preserves visibility into the final chisq/lambda state even
                    # when halting happens off the regular iter_info cadence.
                    self.state['_force_iter_report'] = True
                    self.state['halt'] = True
            else:
                self.state['lam_at_cap_rejects'] = 0
            if self.verbose:
                prefix = f"[LM {getattr(self,'tag','main')}]" if hasattr(self,'tag') else "[LM]"
                k = self.state.get('last_bt_tries','?')
                self.logger.debug(f"{prefix} iter={it_disp}: Armijo FAIL (tries={k}), λ→{lam_new:.6g}")

            if staged_mode:
                self._acceptance_adapt_from_stage(self.state.get("accept_stage_last", ""))
            return False, p_h, f_h_sq, lam_new

        # Case 4: backtracking disabled -> standard reject/increase
        lam_new = self._update_lambda_TrustRegion(lam, None, accepted=False)
        if lam_new >= self.lam_max:
            self.state['lam_at_cap_rejects'] = 1 + int(self.state.get('lam_at_cap_rejects', 0))
            if self.state['lam_at_cap_rejects'] >= self.max_lam_at_cap_rejects:
                self.logger.error(f"[LM] Too many rejects at lam_max; halting. {self.lam_max=} {lam_new=}, iteration {it}")
                # Force an immediate full iter-info line before this step exits.
                self.state['_force_iter_report'] = True
                self.state['halt'] = True
        else:
            self.state['lam_at_cap_rejects'] = 0

        if staged_mode:
            self._acceptance_adapt_from_stage(self.state.get("accept_stage_last", ""))
        return False, p_h, f_h_sq, lam_new

    def _equality_backtracking_allowed(self, p: Tensor, p_h: Tensor) -> bool:
        """Whether scaling the candidate line preserves exact equalities."""
        constraints = self.constraints
        if not constraints.has_eq():
            return True
        if str(getattr(constraints, "method", "range_space")).strip().lower() != "range_space":
            return True

        A_eq = constraints.A_eq.to(device=p.device, dtype=p.dtype)
        b_eq = constraints.b_eq.to(device=p.device, dtype=p.dtype)
        tol = max(
            float(getattr(constraints, "tol", 0.0)),
            32.0 * torch.finfo(get_real_dtype(p.dtype)).eps,
        )
        base_residual = A_eq @ p - b_eq
        candidate_residual = A_eq @ p_h - b_eq
        return bool(
            torch.all(base_residual.abs() <= tol).item()
            and torch.all(candidate_residual.abs() <= tol).item()
        )

    def _accept_dennis_more(
        self, lam: float, pred_reduction: Optional[Tensor], f_sq: Tensor, f_h_sq: Tensor, it: int
    ) -> Tuple[bool, float, bool]:
        """Dennis-Moré λ update. Returns (accepted, lam, switched_to_marquardt)."""
        if pred_reduction is None:
            pred_reduction = torch.tensor(0., dtype=f_h_sq.dtype, device=f_h_sq.device)
        actual_reduction = 0.5 * (f_sq - f_h_sq)  # note the 0.5 so it matches theory
        pred_reduction_f = pred_reduction.item()
        actual_reduction_f = actual_reduction.item()
        self.logger.debug(f"[LM] iter={it}, actual_reduction: {actual_reduction_f:.4e}, pred_reduction: {pred_reduction_f:.4e}, lam: {lam:.4e}")

        # guard against tiny / negative predictions
        if pred_reduction_f <= 0:
            rho = -float('inf')  # force rejection and increase lam
        else:
            rho = actual_reduction_f / pred_reduction_f

        if rho > self.rho_hi:          # strong success
            accepted = True
            shrink = max(1/3, 1 - (2*rho - 1)**3)
            lam    = max(lam * shrink, self.lam_min)
        elif rho < self.rho_lo:        # failure
            accepted = False
            lam    = lam * 2
        else:                           # mediocre - accept but keep lam
            accepted = True

        if (not accepted and lam >= self.lam_max):
            self.logger.warning(f"[LM] iter={it}, Dennis-More degenerate, switching to marquardt and resetting lambda")
            self.lambda_scheme = "marquardt"
            lam = self.lam0                 # reset trust-region size
            if self.auto_enable_linear_refinement:
                self.linear_refinement = True   # re-enable linear refinement
            return accepted, lam, True

        lam = min(lam, self.lam_max)
        return accepted, lam, False

    def _maybe_quad_extrapolate(
        self,
        p_h: Tensor,
        f_h_sq: Tensor,
        quad_jump: float,
        quad_attempts: int,
        quad_skipped: int,
        quad_prev_metric: float,
        total_skipped_Quad: int,
        iaccept_Quad: int,
        naccept_Quad: int,
    ) -> Tuple[Tensor, Tensor, float, int, int, float, int, int, int]:
        """Quadratic extrapolation acceptance logic; retunes jump size every window."""
        # region Quadratic extrapolation acceptance logic
        if self.use_quadratic_extrapolation:
            self.quadratic_p_buffer.appendleft(p_h.clone())  # push onto the deque
            coeffs = self._compute_quadratic_coeffs()
            if coeffs is not None:
                quad_attempts += 1
                raw   = int(math.floor(quad_jump + 0.5))
                t_int = max(self.quad_min, min(raw, self.quad_max))
                t_fit = -t_int  # future is negative
                p_fit = coeffs[0] + coeffs[1]*t_fit + coeffs[2]*t_fit**2
                f_fit_sq = self._candidate_loss(p_fit)
                f_fit_used = f_fit_sq
                if self._acceptance_mode() == "staged":
                    # Keep post-acceptance extrapolation on the same staged/full policy as main LM acceptance.
                    quad_accept, f_fit_used, _, _ = self._staged_accept_candidate(
                        p_h, p_fit, f_h_sq, candidate_hint=f_fit_sq
                    )
                else:
                    quad_accept = bool(f_fit_sq < f_h_sq)

                if quad_accept:
                    # fill in the steps we've jumped over with our quadratic fit
                    for t_fill in range(-1, t_fit, -1):
                        self.quadratic_p_buffer.appendleft(coeffs[0] + coeffs[1]*t_fill + coeffs[2]*t_fill**2)
                    self.quadratic_p_buffer.appendleft(p_fit)  # add the final step
                    p_h, f_h_sq = p_fit.clone(), f_fit_used.clone()
                    iaccept_Quad += 1
                    naccept_Quad += 1
                    quad_skipped += t_int
                    total_skipped_Quad += t_int  # like quad_skipped, but cumulative

            # Every quad_window attempts, retune jump size
            if quad_attempts >= self.quad_window:
                metric = quad_skipped / max(1, quad_attempts)  # = J · p_success
                if metric > quad_prev_metric:
                    # we improved: try a slightly bigger float jump
                    quad_jump = min(self.quad_max, quad_jump * 1.1)
                else:
                    # it got worse: tone it down
                    quad_jump = max(self.quad_min, quad_jump * 0.9)

                if self.verbose:
                    self.logger.debug(f"Quadratic jump size: {quad_jump:.2f}, metric: {metric:.2f}, prev_metric: {quad_prev_metric:.2f}, skipped: {quad_skipped}, attempts: {quad_attempts}")
                # prepare for next window
                quad_prev_metric = metric
                quad_attempts    = 0
                quad_skipped     = 0
        # endregion
        return p_h, f_h_sq, quad_jump, quad_attempts, quad_skipped, quad_prev_metric, total_skipped_Quad, iaccept_Quad, naccept_Quad

    def _maybe_reseed(
        self, p: Tensor, f_sq: Tensor, it: int
    ) -> Tuple[Tensor, Tensor, Optional[Tensor], float, Optional[Tensor], Optional[int], bool]:
        """Opportunistic reseeding of weak/correlated segments (after acceptance).
        Returns updated (p, f_sq, fval_sq, chisq, h_prev=None, its_prev=0, did_reseed).
        """
        if not self.enable_reseeding or it >= self.reseed_iter_cutoff:
            return p, f_sq, None, f_sq.item(), None, None, False

        offenders_all = []
        for rm in self.residual_modules:
            for pr in rm.providers:
                if getattr(pr, "is_evidence_provider", False):
                    continue
                offenders_all.extend(pr.base_model.report_K_colinearity(tau=0.99, silent=True))

        if not offenders_all:
            return p, f_sq, None, f_sq.item(), None, None, False

        # fresh batch at *accepted* params p
        x_b, r_b = self._sample_residual_batch(p)

        # --- pick *any* provider that owns a base_model -------------
        target_pr = next(pr
            for rm in self.residual_modules
            for pr in rm.providers
            if hasattr(pr, "base_model") and not getattr(pr, "is_evidence_provider", False))

        offenders_all.sort(key=lambda d: -abs(d["cos"]))
        worst = offenders_all[0]

        # --- Get the live model parameters to calculate strengths ---
        a_pieces, _, _, _ = target_pr.base_model.get_parameters()
        O = target_pr.base_model.Nout_size
        W = target_pr.base_model.seg_width

        s_i, o_i = worst['seg_i'], worst['out_i']
        a_block_i = a_pieces[s_i].view(O, W)
        strength_i = torch.linalg.norm(a_block_i[o_i, :])

        s_j, o_j = worst['seg_j'], worst['out_j']
        a_block_j = a_pieces[s_j].view(O, W)
        strength_j = torch.linalg.norm(a_block_j[o_j, :])

        # --- Choose the weaker one to reseed ---
        seg_to_fix = s_i if strength_i < strength_j else s_j

        ret = target_pr.base_model.reseed_segment(
            seg_to_fix,                 # which segment
            x_b,                        # the fresh batch of inputs
            r_b,                        # the fresh batch of residuals
            self.residual_modules,      # full training residual-modules (for LS)
            iter_now=it,                # iteration stamp
            cooldown=20,
            max_tries=5,
        )

        if ret is None:                     # nothing reseeded
            return p, f_sq, None, f_sq.item(), None, None, False

        # we really reseeded
        idx, new_vals = ret                 # 1-D tensors on same device / dtype
        chisq_pre_reseed = f_sq.item()
        cos_bad = worst["cos"]              # offending similarity

        # update the flat parameter vector that LM owns
        p[idx] = new_vals                   # p is the live clone in this step
        self._copy_into_params(self.params, p)   # scatter into nn.Parameters

        # reset bookkeeping and recompute losses
        f_sq      = self.accum_f_sq(self.residual_modules,       p)
        fval_sq   = self.accum_f_sq(self.residual_modules_val, p) if self.residual_modules_val is not None else None
        chisq     = f_sq.item()
        self.logger.info(f"[LM] Reseeding segment {seg_to_fix} at iter {it}, |cos|={abs(cos_bad):.4f}, chisq {chisq_pre_reseed} -> {chisq}")
        self.quadratic_p_buffer.clear()
        self._reset_lambda()
        gauge_ctrl = getattr(self, "gauge_controller", None)
        if gauge_ctrl is None:
            gauge_ctrl = getattr(self, "evidence_controller", None)
        if gauge_ctrl is not None:
            try:
                gauge_ctrl.on_segment_reseeded(int(seg_to_fix))
            except Exception as exc:
                self.logger.warning(f"[LM] gauge_controller.on_segment_reseeded failed: {exc}")

        return p, f_sq, fval_sq, chisq, None, 0, True

    def _update_linear_refinement_ridge(self, it: int, last_lin: int, lam: float) -> int:
        """Adaptive ridge floor schedule for linear refinement."""
        # adaptive ridge floor for linear refinement
        if self.linear_refinement:
            if (it - last_lin) >= self.lin_ridge_halflife:
                self.lin_ridge_floor *= 0.5
                last_lin = it        # avoid multiple hits
                if self.verbose:
                    self.logger.debug(f"[linear refinement] ridge floor reduced to {self.lin_ridge_floor:.1e}")
            if lam > 1.0e6:
                self.logger.info(f"[INFO]: Levenberg-Marquardt damping is now too large, stopping linear refinement, iteration {it}.")
                self.linear_refinement = False
                self.state['lin_ref_disabled_by_lam'] = True
        return last_lin

    def _commit_state(self, **kw: Any) -> None:
        """Write a batch of fields into `self.state` and clear the init flag."""
        s = self.state
        s.update(kw)
        s['init'] = False

    def _update_lambda_TrustRegion(self, lam, rho, *, accepted: bool):
        """
        Trust-region style λ update that tolerates missing/invalid ρ.

        The logic here is to use a "rho" approach on the "marquardt" branch
        (when requested with the "use_rho_with_marquardt" option in cfg)
        but ONLY on the accepted branch so as to be a bit gentler when in anneal mode.
        """
        # If explicit vanilla is requested and we're not in an anneal phase, enforce the classic LM rule.
        if not getattr(self, "use_rho_with_marquardt", True) and not self.state.get("is_anneal", False):
            return (max(lam / self.lam_decrease_factor, self.lam_min)
            if accepted else
            min(lam * self.lam_increase_factor, self.lam_max))

        # ρ might be a torch scalar, None, NaN, ±inf, etc.
        if rho is not None:
            try:
                rho = float(rho)
            except (TypeError, ValueError):
                rho = None
        # Over-damping guard computed *before* any early returns so it also
        # applies when ρ is unavailable.
        overdamped = False
        try:
            # prefer canonical geometry (point 3)
            lomj = self._lam_over_medJ_control_value()
            thr  = float(getattr(self, "overdamped_ratio",
                                  getattr(self, "overdamped_grad_ratio", 1e6)))
            overdamped = math.isfinite(lomj) and (lomj > thr)
        except Exception:
            overdamped = False

        if (rho is None) or (not math.isfinite(rho)):
            # Fallback when ρ is missing: still respect over-damping.
            if accepted:
                dec = self.lam_decrease_factor
                if overdamped:
                    mid = float(getattr(self, "lam_mid_decrease_factor", 1.5))
                    dec = max(1.0, mid)  # gentler decrease under heavy damping
                return max(lam / dec, self.lam_min)
            else:
                if overdamped:
                    mid = float(getattr(self, "lam_mid_decrease_factor", 1.5))
                    return max(lam / max(1.0, mid), self.lam_min)
                return min(lam * self.lam_increase_factor, self.lam_max)

        # Normal trust-region update
        s_last = float(self.state.get("last_bt_s", 1.0)) # step size from last backtrack
        if accepted:
            if s_last < 0.25 and (rho is None or not math.isfinite(rho) or rho < self.rho_hi):
                return lam  # avoid shrinking λ if we only accepted after a tiny step
            if rho > self.rho_hi:
                return max(lam / self.lam_decrease_factor, self.lam_min)
            # Gentle relaxation when clearly over-damped, even if ρ is modest
            if overdamped:
                mid = float(getattr(self, "lam_mid_decrease_factor", 1.5))
                return max(lam / max(1.0, mid), self.lam_min)
            # Otherwise: keep λ on accepted steps unless ρ is strong
            return lam
        else:
            # Rejection path: when already over-damped, don't escalate λ further.
            if overdamped:
                mid = float(getattr(self, "lam_mid_decrease_factor", 1.5))
                return max(lam / max(1.0, mid), self.lam_min)
            return min(lam * self.lam_increase_factor, self.lam_max)    # endregion Per-iteration helpers
    # endregion Per-iteration helpers
