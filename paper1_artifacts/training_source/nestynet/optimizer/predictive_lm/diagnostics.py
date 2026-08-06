# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import json
import math
import os

# region imports
import torch

try: from IPython.display import display, clear_output  # noqa: I001
except Exception:
    def display(*a,**k): pass
    def clear_output(*a,**k): pass
import timeit
from typing import Any, Optional, Tuple

from nestynet.adaptors.prior_adaptors import _current_full_parameter_vector
from nestynet.optimizer._protocols import materialize_dense
from nestynet.utils.notebook import in_notebook

Tensor = torch.Tensor
# endregion

class DiagnosticsMixin:
    def _observability_enabled(self) -> bool:
        return bool(getattr(self, "observability_enable", False))

    def _secant_diag_tracking_enabled(self) -> bool:
        return bool(
            self._observability_enabled()
            or (
                bool(getattr(self, "lbfgs_warm_enable", False))
                and bool(getattr(self, "lbfgs_warm_secant_gate_enable", False))
            )
        )

    def _observability_float(self, value) -> float | None:
        try:
            out = float(value)
        except Exception:
            return None
        return out if math.isfinite(out) else None

    def _observability_rate(self, num: int, den: int) -> float | None:
        if den <= 0:
            return None
        return float(num) / float(den)

    def _observability_real_dot(self, a: Tensor, b: Tensor) -> float | None:
        try:
            aa = a.reshape(-1)
            bb = b.reshape(-1)
            if aa.numel() != bb.numel():
                return None
            if aa.is_complex() or bb.is_complex():
                return float(torch.vdot(aa, bb).real)
            return float(aa.dot(bb))
        except Exception:
            return None

    def _observability_is_stacked_composite_base_model(self, bm) -> bool:
        outer = getattr(bm, "_o", None)
        return outer is not None and hasattr(outer, "_stage0") and hasattr(outer, "_stage1")

    def _observability_single_model_segment_global_map(
        self,
        bm,
        seg_idx: int,
        *,
        base_offset: int = 0,
    ) -> torch.Tensor:
        s = int(seg_idx)
        Nout = int(getattr(bm, "Nout_size", 0))
        Ns = int(getattr(bm, "num_segments", 0))
        Na = int(getattr(bm, "Na", 0))
        Nb = int(getattr(bm, "Nb", 0))
        Nc = int(getattr(bm, "Nc", 0))
        NK = int(getattr(bm, "NK", 0))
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

    def _observability_primary_segmented_base_model(self):
        ctrl = getattr(self, "evidence_controller", None)
        if ctrl is not None:
            return getattr(ctrl, "base_model", None)
        models: dict[int, Any] = {}
        rms = getattr(self, "base_residual_modules", None) or getattr(self, "residual_modules", None) or []
        for rm in rms:
            for pr in getattr(rm, "providers", ()):
                bm = getattr(pr, "base_model", None)
                if bm is None or not hasattr(bm, "num_segments"):
                    continue
                models[id(bm)] = bm
        if len(models) == 1:
            return next(iter(models.values()))
        return None

    def _observability_model_segment_maps(self) -> dict[str, torch.Tensor]:
        ctrl = getattr(self, "evidence_controller", None)
        if ctrl is not None:
            maps: dict[str, torch.Tensor] = {}
            try:
                for seg in ctrl._active_list():
                    maps[str(int(seg))] = ctrl._model_segment_global_map(int(seg)).to(device=self.device, dtype=torch.long)
            except Exception:
                return {}
            return maps

        bm = self._observability_primary_segmented_base_model()
        if bm is None:
            return {}

        active = getattr(bm, "_active_segment_indices", None)
        if active is None:
            seg_ids = list(range(int(getattr(bm, "num_segments", 0))))
        else:
            seg_ids = [int(v) for v in active.detach().to(device=self.device, dtype=torch.long).cpu().tolist()]

        maps = {}
        if self._observability_is_stacked_composite_base_model(bm):
            outer = getattr(bm, "_o", None)
            bm0 = outer._stage0.base_model
            bm1 = outer._stage1.base_model
            p0 = int(_current_full_parameter_vector(bm0).numel())
            for seg in seg_ids:
                rows = [
                    self._observability_single_model_segment_global_map(bm0, seg, base_offset=0),
                    self._observability_single_model_segment_global_map(bm1, seg, base_offset=p0),
                ]
                rows = [row for row in rows if row.numel()]
                if rows:
                    maps[str(int(seg))] = torch.cat(rows).long()
        else:
            for seg in seg_ids:
                rows = self._observability_single_model_segment_global_map(bm, seg, base_offset=0)
                if rows.numel():
                    maps[str(int(seg))] = rows.long()
        return maps

    def _secant_diag_clear_stash(self) -> None:
        for key in ("_secant_diag_step_prev", "_secant_diag_grad_prev", "_secant_diag_gn_prev", "_secant_diag_mismatch_prev"):
            self.state.pop(key, None)
        self.state["secant_metrics_last"] = None
        self.state["secant_segment_metrics_last"] = {}
        self.state["secant_top_segments_last"] = []
        self.state["secant_mismatch_window"] = []
        self.state["secant_cosine_window"] = []
        self.state["secant_dir_curv_mismatch_window"] = []
        self.state["secant_accept_count_since_reset"] = 0
        self.state["exact_curvature_secant_gate_last_ready"] = None
        self.state["exact_curvature_secant_gate_last_reason"] = None
        self.state["exact_curvature_secant_pairs"] = 0
        self.state["exact_curvature_secant_median_mismatch"] = None
        self.state["exact_curvature_secant_median_cosine"] = None
        self.state["exact_curvature_secant_median_dir_curv_mismatch"] = None

    def _secant_diag_apply_global(self, step: Tensor) -> Tensor | None:
        try:
            Aop = self.state.get("_Aop_unscaled_sum", None)
            if Aop is not None:
                return self._mv_op(Aop, step)
            ops = getattr(self, "_A_ops_global", None)
            if not ops:
                ops = self.state.get("_A_ops_unscaled", None)
            if not ops:
                return None
            z = None
            for op in ops:
                zz = self._mv_op(op, step)
                z = zz if z is None else (z + zz)
            return z
        except Exception:
            return None

    def _secant_diag_metrics(
        self,
        *,
        step: Tensor,
        actual: Tensor,
        gn_pred: Tensor,
    ) -> dict[str, Any]:
        eps = float(getattr(self, "vtiny", getattr(self, "tiny", 1e-30)))
        step_norm = self._observability_float(torch.linalg.norm(step))
        actual_norm = self._observability_float(torch.linalg.norm(actual))
        gn_norm = self._observability_float(torch.linalg.norm(gn_pred))
        dot_ag = self._observability_real_dot(actual, gn_pred)
        dot_sa = self._observability_real_dot(step, actual)
        dot_sg = self._observability_real_dot(step, gn_pred)
        mismatch_vec = actual - gn_pred
        mismatch_num = self._observability_float(torch.linalg.norm(mismatch_vec))
        den = max(actual_norm or 0.0, gn_norm or 0.0, eps)
        mismatch = None if mismatch_num is None else float(mismatch_num) / float(den)
        cosine = None
        if dot_ag is not None and actual_norm is not None and gn_norm is not None:
            den_cos = max(float(actual_norm) * float(gn_norm), eps)
            cosine = max(-1.0, min(1.0, float(dot_ag) / den_cos))
        dir_curv_actual = None
        if dot_sa is not None and step_norm is not None:
            dir_curv_actual = float(dot_sa) / max(float(step_norm) ** 2, eps)
        dir_curv_gn = None
        if dot_sg is not None and step_norm is not None:
            dir_curv_gn = float(dot_sg) / max(float(step_norm) ** 2, eps)
        dir_curv_mismatch = None
        if dir_curv_actual is not None and dir_curv_gn is not None:
            dir_curv_mismatch = abs(float(dir_curv_actual) - float(dir_curv_gn)) / max(
                abs(float(dir_curv_actual)),
                abs(float(dir_curv_gn)),
                eps,
            )
        return {
            "parameter_count": int(step.numel()),
            "step_norm": step_norm,
            "actual_norm": actual_norm,
            "gn_norm": gn_norm,
            "mismatch": mismatch,
            "cosine": cosine,
            "dir_curv_actual": dir_curv_actual,
            "dir_curv_gn": dir_curv_gn,
            "dir_curv_mismatch": dir_curv_mismatch,
        }

    def _secant_diag_segment_metrics(
        self,
        *,
        step: Tensor,
        actual: Tensor,
        gn_pred: Tensor,
    ) -> dict[str, dict[str, Any]]:
        if not self._observability_enabled():
            return {}
        seg_metrics: dict[str, dict[str, Any]] = {}
        seg_maps = self._observability_model_segment_maps()
        for seg_key, idx in seg_maps.items():
            try:
                ii = idx.to(device=step.device, dtype=torch.long)
                if ii.numel() == 0:
                    continue
                seg_metrics[str(seg_key)] = self._secant_diag_metrics(
                    step=step.index_select(0, ii),
                    actual=actual.index_select(0, ii),
                    gn_pred=gn_pred.index_select(0, ii),
                )
            except Exception:
                continue
        return seg_metrics

    def _secant_diag_top_segments(
        self,
        seg_metrics: dict[str, dict[str, Any]],
        *,
        topk: int = 3,
    ) -> list[dict[str, Any]]:
        ranked: list[tuple[float, str, dict[str, Any]]] = []
        for seg_key, metrics in seg_metrics.items():
            mismatch = self._observability_float(metrics.get("mismatch", None))
            if mismatch is None:
                continue
            ranked.append((float(mismatch), str(seg_key), metrics))
        ranked.sort(key=lambda item: item[0], reverse=True)
        top = []
        for mismatch, seg_key, metrics in ranked[:max(0, int(topk))]:
            top.append({
                "segment": seg_key,
                "mismatch": mismatch,
                "cosine": self._observability_float(metrics.get("cosine", None)),
                "step_norm": self._observability_float(metrics.get("step_norm", None)),
                "dir_curv_actual": self._observability_float(metrics.get("dir_curv_actual", None)),
                "dir_curv_gn": self._observability_float(metrics.get("dir_curv_gn", None)),
                "dir_curv_mismatch": self._observability_float(metrics.get("dir_curv_mismatch", None)),
            })
        return top

    def _secant_diag_append_window(self, key: str, value: float | None) -> None:
        if value is None:
            return
        try:
            val = float(value)
        except Exception:
            return
        if not math.isfinite(val):
            return
        keep = max(1, int(getattr(self, "lbfgs_warm_secant_window", 5) or 5))
        hist = self.state.get(key, None)
        if not isinstance(hist, list):
            hist = []
            self.state[key] = hist
        hist.append(val)
        if len(hist) > keep:
            del hist[:-keep]

    def _secant_diag_median(self, key: str) -> float | None:
        hist = self.state.get(key, None)
        if not isinstance(hist, list) or not hist:
            return None
        vals: list[float] = []
        for item in hist:
            try:
                val = float(item)
            except Exception:
                continue
            if math.isfinite(val):
                vals.append(val)
        if not vals:
            return None
        vals.sort()
        n = len(vals)
        mid = n // 2
        if n % 2:
            return float(vals[mid])
        return float(0.5 * (vals[mid - 1] + vals[mid]))

    def _secant_diag_recent_summary(self) -> dict[str, float | int | None]:
        mismatch_hist = self.state.get("secant_mismatch_window", None)
        pair_count = len(mismatch_hist) if isinstance(mismatch_hist, list) else 0
        return {
            "pair_count": int(pair_count),
            "median_mismatch": self._secant_diag_median("secant_mismatch_window"),
            "median_cosine": self._secant_diag_median("secant_cosine_window"),
            "median_dir_curv_mismatch": self._secant_diag_median("secant_dir_curv_mismatch_window"),
        }

    def _secant_diag_finalize_previous(self, g_new: Tensor | None) -> None:
        if not self._secant_diag_tracking_enabled() or g_new is None:
            return
        s_prev = self.state.get("_secant_diag_step_prev", None)
        g_prev = self.state.get("_secant_diag_grad_prev", None)
        gn_prev = self.state.get("_secant_diag_gn_prev", None)
        if s_prev is None or g_prev is None or gn_prev is None:
            return
        try:
            y = g_new.detach() - g_prev
            mismatch_vec = y - gn_prev
            metrics = self._secant_diag_metrics(step=s_prev, actual=y, gn_pred=gn_prev)
            self.state["secant_metrics_last"] = metrics
            self.state["_secant_diag_mismatch_prev"] = mismatch_vec.detach().clone()
            self._secant_diag_append_window("secant_mismatch_window", metrics.get("mismatch", None))
            self._secant_diag_append_window("secant_cosine_window", metrics.get("cosine", None))
            self._secant_diag_append_window("secant_dir_curv_mismatch_window", metrics.get("dir_curv_mismatch", None))
            if self._observability_enabled():
                seg_metrics = self._secant_diag_segment_metrics(step=s_prev, actual=y, gn_pred=gn_prev)
                self.state["secant_segment_metrics_last"] = seg_metrics
                self.state["secant_top_segments_last"] = self._secant_diag_top_segments(seg_metrics)
            else:
                self.state["secant_segment_metrics_last"] = {}
                self.state["secant_top_segments_last"] = []
        except Exception:
            pass

    def _secant_diag_stash_current(self, step: Tensor | None, g_new: Tensor | None) -> None:
        if not self._secant_diag_tracking_enabled() or step is None or g_new is None:
            return
        try:
            step_t = step.detach().clone()
            g_t = g_new.detach().clone()
            gn_t = self._secant_diag_apply_global(step_t)
            if gn_t is None or gn_t.numel() != step_t.numel():
                self._secant_diag_clear_stash()
                return
            self.state["_secant_diag_step_prev"] = step_t
            self.state["_secant_diag_grad_prev"] = g_t
            self.state["_secant_diag_gn_prev"] = gn_t.detach().clone()
            self.state["secant_accept_count_since_reset"] = 1 + int(self.state.get("secant_accept_count_since_reset", 0) or 0)
        except Exception:
            self._secant_diag_clear_stash()

    def _observability_evidence_summary(self) -> dict[str, Any]:
        ctrl = getattr(self, "evidence_controller", None)
        if ctrl is None:
            return {
                "enabled": False,
                "active_prior_blocks": 0,
                "active_model_segments": 0,
                "alpha_min": None,
                "alpha_mean": None,
                "alpha_max": None,
                "model_alpha_min": None,
                "model_alpha_mean": None,
                "model_alpha_max": None,
                "gamma_count": 0,
                "gamma_min": None,
                "gamma_mean": None,
                "gamma_max": None,
                "gamma_source": None,
                "canonical_drift_total_mean": None,
                "canonical_drift_total_max": None,
                "canonical_drift_stage_mean": {},
                "canonical_drift_stage_max": {},
                "gauge_drift_balance_mean": None,
                "gauge_drift_balance_max": None,
            }
        try:
            return dict(ctrl.observability_summary())
        except Exception as exc:
            return {
                "enabled": True,
                "error": f"{type(exc).__name__}: {exc}",
                "active_prior_blocks": 0,
                "active_model_segments": 0,
            }

    def _build_observability_snapshot(
        self,
        *,
        it: int,
        chisq: float,
        chisq_diff: float,
        val_chisq: float | None,
        lam: float,
        naccept: int,
        naccept_lin: int,
        naccept_lbfgs: int,
        total_skipped_Quad: int,
        acc_frac: float,
        reported_kind: str,
    ) -> dict[str, Any]:
        state = self.state
        evidence = self._observability_evidence_summary()
        solve = {
            "bucket_scope": state.get("bucket_solve_scope_last", None),
            "union_count": int(state.get("union_count_last", 0) or 0),
            "union_size_min": state.get("union_size_min_last", None),
            "union_size_mean": self._observability_float(state.get("union_size_mean_last", None)),
            "union_size_max": state.get("union_size_max_last", None),
            "union_solver_modes": dict(state.get("union_solver_modes_last", {}) or {}),
            "segment_cluster_active": bool(state.get("segment_cluster_active_last", False)),
            "segment_cluster_summary": dict(state.get("segment_cluster_summary_last", {}) or {}),
            "lm_strategy": state.get("lm_strategy_last", None),
            "lm_strategy_quality_ok": (
                None if state.get("lm_strategy_quality_ok", None) is None
                else bool(state.get("lm_strategy_quality_ok"))
            ),
            "lm_strategy_relres": self._observability_float(state.get("lm_strategy_relres_last", None)),
            "lm_symmetry_relerr": self._observability_float(state.get("lm_symmetry_relerr_last", None)),
            "pcg_its": int(state.get("_last_pcg_its", state.get("_pcg_last_its", -1)) or -1),
            "pcg_relres": self._observability_float(state.get("pcg_relres", None)),
            "rho_gate": self._observability_float(state.get("spla_rho_gate", state.get("spla_rho_hat", None))),
            "rho_hat": self._observability_float(state.get("spla_rho_hat", None)),
            "rho_norm": self._observability_float(state.get("spla_rho_norm", None)),
            "rho": self._observability_float(state.get("last_rho", None)),
            "lam_over_medJ": self._observability_float(
                state.get("lam_over_medJ_alg", state.get("lam_over_medJ", None))
            ),
            "spla_r_used": int(state.get("spla_r_used", 0) or 0),
            "spla_branch": state.get("spla_branch", None),
            "spla_low_rho_reason": state.get("spla_low_rho_reason", None),
            "spla_base_eta_dir": self._observability_float(state.get("spla_base_rhs_eta_dir", None)),
            "spla_base_kappa_proxy": self._observability_float(state.get("spla_base_rhs_kappa_proxy", None)),
            "spla_eta_dir": self._observability_float(state.get("spla_rhs_eta_dir", None)),
            "spla_kappa_proxy": self._observability_float(state.get("spla_rhs_kappa_proxy", None)),
            "spla_controller_rank_selected": int(state.get("spla_controller_rank_selected", 0) or 0),
            "spla_controller_eta_target": self._observability_float(state.get("spla_controller_eta_target", None)),
            "spla_controller_eta_selected": self._observability_float(state.get("spla_controller_eta_selected", None)),
            "spla_controller_eta_probe_selected": self._observability_float(state.get("spla_controller_eta_probe_selected", None)),
            "spla_controller_eta_score_selected": self._observability_float(state.get("spla_controller_eta_score_selected", None)),
            "spla_one_shot_used": bool(state.get("spla_one_shot_used", False)),
            "spla_one_shot_label": state.get("spla_one_shot_label", None),
            "spla_pcg_maxit_alg": (
                None if state.get("spla_pcg_maxit_alg", None) is None
                else int(state.get("spla_pcg_maxit_alg", 0) or 0)
            ),
            "spla_pcg_retry_used": bool(state.get("spla_pcg_retry_used", False)),
            "spla_pcg_retry_reason": state.get("spla_pcg_retry_reason", None),
            "spla_model_family": state.get("spla_model_family", None),
            "spla_overlap_source": state.get("spla_overlap_source", None),
            "spla_base": state.get("spla_base", None),
            "spla_mixture_rho_gate": self._observability_float(state.get("spla_mixture_rho_gate", None)),
            "spla_mixture_rho_hat": self._observability_float(state.get("spla_mixture_rho_hat", None)),
            "spla_mixture_blocks": int(state.get("spla_mixture_blocks", 0) or 0),
            "spla_mixture_block_size": int(state.get("spla_mixture_block_size", 0) or 0),
            "spla_mixture_graph_cols": int(state.get("spla_mixture_graph_cols", 0) or 0),
            "spla_certificate_available": bool(state.get("spla_certificate_available", False)),
            "spla_certificate_kind": state.get("spla_certificate_kind", None),
            "spla_certificate_requested_kind": state.get("spla_certificate_requested_kind", None),
            "spla_certificate_rho_gate": self._observability_float(state.get("spla_certificate_rho_gate", None)),
            "spla_certificate_block_count": int(state.get("spla_certificate_block_count", 0) or 0),
            "spla_certificate_row_count": int(state.get("spla_certificate_row_count", 0) or 0),
            "spla_certificate_graph_available": bool(state.get("spla_certificate_graph_available", False)),
            "spla_certificate_graph_edges": int(state.get("spla_certificate_graph_edges", 0) or 0),
            "spla_certificate_aggregate_available": bool(state.get("spla_certificate_aggregate_available", False)),
            "spla_certificate_aggregate_block_count": int(state.get("spla_certificate_aggregate_block_count", 0) or 0),
            "spla_certificate_unavailable_reason": state.get("spla_certificate_unavailable_reason", None),
            "spla_rho_lev": self._observability_float(state.get("spla_rho_lev", None)),
            "spla_rho_gamma": self._observability_float(state.get("spla_rho_gamma", None)),
            "spla_rho_coherence": self._observability_float(state.get("spla_rho_coherence", None)),
            "spla_defect_exact": self._observability_float(state.get("spla_defect_exact", None)),
            "spla_u_source": state.get("spla_u_source", None),
            "spla_base_scale": self._observability_float(state.get("spla_base_scale", None)),
            "spla_ritz_dim": (
                None if state.get("spla_ritz_dim", None) is None
                else int(state.get("spla_ritz_dim", 0) or 0)
            ),
            "spla_ritz_pos_modes": (
                None if state.get("spla_ritz_pos_modes", None) is None
                else int(state.get("spla_ritz_pos_modes", 0) or 0)
            ),
            "spla_ritz_theta_max": self._observability_float(state.get("spla_ritz_theta_max", None)),
            "spla_ritz_theta_min": self._observability_float(state.get("spla_ritz_theta_min", None)),
            "spla_ritz_eta_subspace": self._observability_float(state.get("spla_ritz_eta_subspace", None)),
            "spla_ritz_condition_proxy_subspace": self._observability_float(
                state.get("spla_ritz_condition_proxy_subspace", None)
            ),
            "spla_coarse_rank": (
                None if state.get("spla_coarse_rank", None) is None
                else int(state.get("spla_coarse_rank", 0) or 0)
            ),
            "spla_coarse_source": state.get("spla_coarse_source", None),
            "spla_coarse_theta_max": self._observability_float(state.get("spla_coarse_theta_max", None)),
            "spla_coarse_theta_min": self._observability_float(state.get("spla_coarse_theta_min", None)),
            "spla_recycle_used": bool(state.get("spla_recycle_used", False)),
            "spla_recycle_candidate_cols": int(state.get("spla_recycle_candidate_cols", 0) or 0),
            "spla_recycle_sources": state.get("spla_recycle_sources", ()),
            "spla_recycle_stored_rank": int(state.get("spla_recycle_stored_rank", 0) or 0),
            "spla_recycle_incompatible": bool(state.get("spla_recycle_incompatible", False)),
            "spla_balancing_used": bool(state.get("spla_balancing_used", False)),
            "spla_balancing_rank": int(state.get("spla_balancing_rank", 0) or 0),
            "spla_balancing_source": state.get("spla_balancing_source", None),
            "spla_balancing_fallback": state.get("spla_balancing_fallback", None),
            "spla_balancing_condition": self._observability_float(state.get("spla_balancing_condition", None)),
            "spla_balancing_coarse_exactness_relerr": self._observability_float(
                state.get("spla_balancing_coarse_exactness_relerr", None)
            ),
            "spla_balancing_symmetry_relerr": self._observability_float(
                state.get("spla_balancing_symmetry_relerr", None)
            ),
            "spla_deflated_used": bool(state.get("spla_deflated_used", False)),
            "spla_projected_deflated_used": bool(state.get("spla_projected_deflated_used", False)),
            "block_damping_mean": self._observability_float(state.get("block_damping_mean_last", None)),
            "block_damping_max": self._observability_float(state.get("block_damping_max_last", None)),
        }
        predictor = {
            "direct_attempts_total": int(state.get("direct_predictor_attempts", 0) or 0),
            "direct_success_total": int(state.get("direct_predictor_success", 0) or 0),
            "direct_attempts_iter": int(state.get("direct_predictor_attempts_iter", 0) or 0),
            "direct_success_iter": int(state.get("direct_predictor_success_iter", 0) or 0),
            "direct_success_rate_total": self._observability_rate(
                int(state.get("direct_predictor_success", 0) or 0),
                int(state.get("direct_predictor_attempts", 0) or 0),
            ),
            "direct_relres": self._observability_float(state.get("direct_pred_relres", None)),
            "direct_tau": self._observability_float(state.get("direct_pred_tau", None)),
            "direct_relres_euclid": self._observability_float(state.get("direct_pred_relres_euclid", None)),
            "direct_tau_legacy": self._observability_float(state.get("direct_pred_tau_legacy", None)),
            "direct_relres_minv": self._observability_float(state.get("direct_pred_relres_minv", None)),
            "direct_eta_dir": self._observability_float(state.get("direct_pred_eta_dir", None)),
            "direct_kappa_proxy": self._observability_float(state.get("direct_pred_kappa_proxy", None)),
            "direct_tau_eff": self._observability_float(state.get("direct_pred_tau_eff", None)),
            "direct_kappa_target": self._observability_float(state.get("direct_pred_kappa_target", None)),
            "direct_gn_decrease": self._observability_float(state.get("direct_pred_gn_decrease", None)),
            "direct_lm_decrease": self._observability_float(state.get("direct_pred_lm_decrease", None)),
            "direct_validation": state.get("direct_pred_validation", None),
            "direct_u_source": state.get("direct_pred_u_source", None),
            "direct_base_scale": self._observability_float(state.get("direct_pred_base_scale", None)),
            "direct_dense_pos_modes": (
                None if state.get("direct_pred_dense_pos_modes", None) is None
                else int(state.get("direct_pred_dense_pos_modes", 0) or 0)
            ),
            "direct_ritz_dim": (
                None if state.get("direct_pred_ritz_dim", None) is None
                else int(state.get("direct_pred_ritz_dim", 0) or 0)
            ),
            "direct_ritz_pos_modes": (
                None if state.get("direct_pred_ritz_pos_modes", None) is None
                else int(state.get("direct_pred_ritz_pos_modes", 0) or 0)
            ),
            "direct_ritz_theta_max": self._observability_float(state.get("direct_pred_ritz_theta_max", None)),
            "direct_ritz_theta_min": self._observability_float(state.get("direct_pred_ritz_theta_min", None)),
            "direct_ritz_eta_subspace": self._observability_float(state.get("direct_pred_ritz_eta_subspace", None)),
            "direct_ritz_condition_proxy_subspace": self._observability_float(
                state.get("direct_pred_ritz_condition_proxy_subspace", None)
            ),
            "direct_rank": int(state.get("direct_pred_r", 0) or 0),
            "local_attempts_total": int(state.get("lm_subspace_attempts", 0) or 0),
            "local_success_total": int(state.get("lm_subspace_success", 0) or 0),
            "local_attempts_iter": int(state.get("lm_subspace_attempts_iter", 0) or 0),
            "local_success_iter": int(state.get("lm_subspace_success_iter", 0) or 0),
            "local_success_rate_total": self._observability_rate(
                int(state.get("lm_subspace_success", 0) or 0),
                int(state.get("lm_subspace_attempts", 0) or 0),
            ),
            "lbfgs_warm_secant_gate_ready": (
                None if state.get("lbfgs_warm_secant_gate_last_ready", None) is None
                else bool(state.get("lbfgs_warm_secant_gate_last_ready"))
            ),
            "lbfgs_warm_secant_gate_reason": state.get("lbfgs_warm_secant_gate_last_reason", None),
            "lbfgs_warm_secant_median_mismatch": self._observability_float(state.get("lbfgs_warm_secant_median_mismatch", None)),
            "lbfgs_warm_secant_median_cosine": self._observability_float(state.get("lbfgs_warm_secant_median_cosine", None)),
            "lbfgs_warm_secant_median_dir_curv_mismatch": self._observability_float(
                state.get("lbfgs_warm_secant_median_dir_curv_mismatch", None)
            ),
        }
        exact_info_raw = state.get("exact_curvature_last_info", None)
        exact_info = dict(exact_info_raw) if isinstance(exact_info_raw, dict) else {}
        exact_pair_count = int(state.get("exact_curvature_secant_pairs", 0) or 0)
        exact_med_mismatch = state.get("exact_curvature_secant_median_mismatch", None)
        exact_med_cosine = state.get("exact_curvature_secant_median_cosine", None)
        exact_med_dir_curv = state.get("exact_curvature_secant_median_dir_curv_mismatch", None)
        if exact_pair_count <= 0:
            try:
                secant_summary = self._secant_diag_recent_summary()
            except Exception:
                secant_summary = {}
            exact_pair_count = int(secant_summary.get("pair_count", 0) or 0)
            if exact_med_mismatch is None:
                exact_med_mismatch = secant_summary.get("median_mismatch", None)
            if exact_med_cosine is None:
                exact_med_cosine = secant_summary.get("median_cosine", None)
            if exact_med_dir_curv is None:
                exact_med_dir_curv = secant_summary.get("median_dir_curv_mismatch", None)
        exact_curvature = {
            "enabled": bool(getattr(self, "exact_curvature_enable", False)),
            "mode": str(getattr(self, "exact_curvature_mode", "reduced_subspace")),
            "max_batches": int(getattr(self, "exact_curvature_max_batches", 0) or 0),
            "gate_reason": state.get("exact_curvature_last_reason", None),
            "gate_ready": state.get("exact_curvature_last_reason", None) == "ready",
            "secant_gate_enabled": bool(getattr(self, "exact_curvature_secant_gate_enable", False)),
            "secant_gate_ready": (
                None if state.get("exact_curvature_secant_gate_last_ready", None) is None
                else bool(state.get("exact_curvature_secant_gate_last_ready"))
            ),
            "secant_gate_reason": state.get("exact_curvature_secant_gate_last_reason", None),
            "secant_pairs": int(exact_pair_count),
            "secant_median_mismatch": self._observability_float(exact_med_mismatch),
            "secant_median_cosine": self._observability_float(exact_med_cosine),
            "secant_median_dir_curv_mismatch": self._observability_float(exact_med_dir_curv),
            "assembled": (
                None
                if exact_info_raw is None
                else bool(exact_info.get("used", False))
            ),
            "assembly_reason": exact_info.get("reason", None),
            "provider_candidates": int(exact_info.get("provider_candidates", 0) or 0),
            "provider_hits": int(exact_info.get("provider_hits", 0) or 0),
            "batch_hits": int(exact_info.get("batch_hits", 0) or 0),
            "column_count": int(exact_info.get("col_count", 0) or 0),
            "local_norm": self._observability_float(exact_info.get("local_norm", None)),
            "basis_source": exact_info.get("basis_source", None),
            "heuristic_rank": int(exact_info.get("heuristic_rank", 0) or 0),
            "response_rank": int(exact_info.get("response_rank", 0) or 0),
            "probe_cols": int(exact_info.get("probe_cols", 0) or 0),
            "beta_blind": self._observability_float(
                state.get("local_subspace_exact_correction_beta_blind", exact_info.get("beta_blind", None))
            ),
            "eta_omega": self._observability_float(
                state.get("local_subspace_exact_correction_eta_omega", exact_info.get("eta_omega", None))
            ),
            "eta_cross": self._observability_float(
                state.get("local_subspace_exact_correction_eta_cross", exact_info.get("eta_cross", None))
            ),
            "used": bool(state.get("local_subspace_exact_correction_used", False)),
            "correction_rank": int(state.get("local_subspace_exact_correction_rank", 0) or 0),
            "correction_shift": self._observability_float(state.get("local_subspace_exact_correction_shift", None)),
            "applied_lift": self._observability_float(state.get("local_subspace_exact_correction_lift", None)),
            "correction_eigmin": self._observability_float(state.get("local_subspace_exact_correction_eigmin", None)),
            "correction_norm": self._observability_float(state.get("local_subspace_exact_correction_norm", None)),
            "eta_corr": self._observability_float(state.get("local_subspace_exact_correction_eta_corr", None)),
            "eta_step": self._observability_float(state.get("local_subspace_exact_correction_eta_step", None)),
            "eta_step_guard": self._observability_float(
                state.get("local_subspace_exact_correction_eta_step_guard", None)
            ),
            "eta_step_corr": self._observability_float(
                state.get("local_subspace_exact_correction_eta_step_corr", None)
            ),
            "negative_eig_count": int(state.get("local_subspace_exact_correction_negative_eig_count", 0) or 0),
        }
        trainer = {
            "phase": int(state.get("trainer_phase", 0) or 0),
            "epoch_global": int(state.get("trainer_epoch_global", 0) or 0),
            "subphase": state.get("trainer_subphase", None),
            "incremental": bool(state.get("trainer_incremental", False)),
            "active_segment_count": int(state.get("trainer_active_segment_count", 0) or 0),
            "ever_active_segment_count": int(state.get("trainer_ever_active_segment_count", 0) or 0),
        }
        secant_last = dict(state.get("secant_metrics_last", {}) or {})
        seg_last = dict(state.get("secant_segment_metrics_last", {}) or {})
        secant = {
            "global_mismatch": self._observability_float(secant_last.get("mismatch", None)),
            "global_cosine": self._observability_float(secant_last.get("cosine", None)),
            "global_step_norm": self._observability_float(secant_last.get("step_norm", None)),
            "global_actual_norm": self._observability_float(secant_last.get("actual_norm", None)),
            "global_gn_norm": self._observability_float(secant_last.get("gn_norm", None)),
            "global_dir_curv_actual": self._observability_float(secant_last.get("dir_curv_actual", None)),
            "global_dir_curv_gn": self._observability_float(secant_last.get("dir_curv_gn", None)),
            "global_dir_curv_mismatch": self._observability_float(secant_last.get("dir_curv_mismatch", None)),
            "pair_parameter_count": secant_last.get("parameter_count", None),
            "segment_count": int(len(seg_last)),
            "segment_metrics": {},
            "top_segments": list(state.get("secant_top_segments_last", []) or []),
        }
        for seg_key, metrics in seg_last.items():
            secant["segment_metrics"][str(seg_key)] = {
                "parameter_count": metrics.get("parameter_count", None),
                "step_norm": self._observability_float(metrics.get("step_norm", None)),
                "actual_norm": self._observability_float(metrics.get("actual_norm", None)),
                "gn_norm": self._observability_float(metrics.get("gn_norm", None)),
                "mismatch": self._observability_float(metrics.get("mismatch", None)),
                "cosine": self._observability_float(metrics.get("cosine", None)),
                "dir_curv_actual": self._observability_float(metrics.get("dir_curv_actual", None)),
                "dir_curv_gn": self._observability_float(metrics.get("dir_curv_gn", None)),
                "dir_curv_mismatch": self._observability_float(metrics.get("dir_curv_mismatch", None)),
            }
        for item in secant["top_segments"]:
            if not isinstance(item, dict):
                continue
            if "mismatch" in item:
                item["mismatch"] = self._observability_float(item.get("mismatch", None))
            if "cosine" in item:
                item["cosine"] = self._observability_float(item.get("cosine", None))
            if "step_norm" in item:
                item["step_norm"] = self._observability_float(item.get("step_norm", None))
            if "dir_curv_actual" in item:
                item["dir_curv_actual"] = self._observability_float(item.get("dir_curv_actual", None))
            if "dir_curv_gn" in item:
                item["dir_curv_gn"] = self._observability_float(item.get("dir_curv_gn", None))
            if "dir_curv_mismatch" in item:
                item["dir_curv_mismatch"] = self._observability_float(item.get("dir_curv_mismatch", None))

        history = self.state.get("observability_history", [])
        prev = history[-1] if isinstance(history, list) and history else None
        prev_ev = prev.get("evidence", {}) if isinstance(prev, dict) else {}
        evidence["alpha_mean_delta"] = None
        evidence["gamma_mean_delta"] = None
        cur_alpha_mean = self._observability_float(evidence.get("alpha_mean", None))
        prev_alpha_mean = self._observability_float(prev_ev.get("alpha_mean", None)) if isinstance(prev_ev, dict) else None
        if cur_alpha_mean is not None and prev_alpha_mean is not None:
            evidence["alpha_mean_delta"] = float(cur_alpha_mean - prev_alpha_mean)
        cur_gamma_mean = self._observability_float(evidence.get("gamma_mean", None))
        prev_gamma_mean = self._observability_float(prev_ev.get("gamma_mean", None)) if isinstance(prev_ev, dict) else None
        if cur_gamma_mean is not None and prev_gamma_mean is not None:
            evidence["gamma_mean_delta"] = float(cur_gamma_mean - prev_gamma_mean)

        return {
            "iter": int(it),
            "reported_kind": str(reported_kind),
            "chisq": float(chisq),
            "chisq_improvement": float(chisq_diff),
            "val_chisq": None if val_chisq is None else float(val_chisq),
            "lambda": float(lam),
            "accepted_total": int(naccept),
            "accepted_linear_total": int(naccept_lin),
            "accepted_lbfgs_total": int(naccept_lbfgs),
            "skipped_quad_total": int(total_skipped_Quad),
            "accept_fraction_window": float(acc_frac),
            "solve": solve,
            "evidence": evidence,
            "predictor": predictor,
            "exact_curvature": exact_curvature,
            "secant": secant,
            "trainer": trainer,
        }

    def _record_observability_snapshot(self, snapshot: dict[str, Any]) -> None:
        if not self._observability_enabled():
            return
        every = max(1, int(getattr(self, "observability_every", 1) or 1))
        if (int(snapshot.get("iter", 0)) % every) != 0:
            return
        hist = self.state.get("observability_history", None)
        if not isinstance(hist, list):
            hist = []
            self.state["observability_history"] = hist
        hist.append(snapshot)
        keep = max(1, int(getattr(self, "observability_history_max", 512) or 512))
        if len(hist) > keep:
            del hist[:-keep]
        self.state["observability_last"] = snapshot

        path = getattr(self, "observability_jsonl", None)
        if path is None:
            return
        try:
            path_str = os.path.abspath(os.path.expanduser(str(path)))
            os.makedirs(os.path.dirname(path_str) or ".", exist_ok=True)
            with open(path_str, "a", encoding="utf-8") as f:
                json.dump(snapshot, f, sort_keys=True)
                f.write("\n")
            self.state["observability_jsonl"] = path_str
        except Exception as exc:
            if not bool(self.state.get("_observability_jsonl_warned", False)):
                self.state["_observability_jsonl_warned"] = True
                self.logger.warning(f"[LM] observability JSONL write failed: {exc}")

    def _observability_report_suffix(self, snapshot: dict[str, Any]) -> str:
        if not self._observability_enabled():
            return ""
        solve = snapshot.get("solve", {})
        evidence = snapshot.get("evidence", {})
        predictor = snapshot.get("predictor", {})
        parts = []
        mode = solve.get("lm_strategy", None)
        if mode:
            parts.append(f"solve={mode}")
        union_count = int(solve.get("union_count", 0) or 0)
        union_mean = self._observability_float(solve.get("union_size_mean", None))
        if union_count > 0:
            umin = solve.get("union_size_min", None)
            umax = solve.get("union_size_max", None)
            if union_mean is not None and umin is not None and umax is not None:
                parts.append(f"unions={union_count}[{umin}/{union_mean:.1f}/{umax}]")
            else:
                parts.append(f"unions={union_count}")
        rho_gate = self._observability_float(solve.get("rho_gate", solve.get("rho_hat", None)))
        if rho_gate is not None:
            parts.append(f"rho_gate={rho_gate:.3g}")
        active_prior = int(evidence.get("active_prior_blocks", 0) or 0)
        if active_prior > 0:
            ev = f"priors={active_prior}"
            alpha_mean = self._observability_float(evidence.get("alpha_mean", None))
            alpha_delta = self._observability_float(evidence.get("alpha_mean_delta", None))
            gamma_mean = self._observability_float(evidence.get("gamma_mean", None))
            gamma_delta = self._observability_float(evidence.get("gamma_mean_delta", None))
            if alpha_mean is not None:
                ev += f" alpha={alpha_mean:.2e}"
            if alpha_delta is not None:
                ev += f" d_alpha={alpha_delta:+.1e}"
            if gamma_mean is not None:
                ev += f" gamma={gamma_mean:.2f}"
            if gamma_delta is not None:
                ev += f" d_gamma={gamma_delta:+.1e}"
            parts.append(ev)
            cdrift = self._observability_float(evidence.get("canonical_drift_total_mean", None))
            gdrift = self._observability_float(evidence.get("gauge_drift_balance_mean", None))
            drift_parts = []
            if cdrift is not None:
                drift_parts.append(f"canon={cdrift:.2e}")
            if gdrift is not None:
                drift_parts.append(f"gauge={gdrift:.2e}")
            if drift_parts:
                parts.append("drift=" + "/".join(drift_parts))
        direct_att = int(predictor.get("direct_attempts_iter", 0) or 0)
        local_att = int(predictor.get("local_attempts_iter", 0) or 0)
        if direct_att > 0 or local_att > 0:
            parts.append(
                "hits="
                + f"pred {int(predictor.get('direct_success_iter', 0) or 0)}/{direct_att}"
                + f", sub {int(predictor.get('local_success_iter', 0) or 0)}/{local_att}"
            )
        gate_ready = predictor.get("lbfgs_warm_secant_gate_ready", None)
        gate_reason = predictor.get("lbfgs_warm_secant_gate_reason", None)
        if gate_ready is not None:
            gate = "lbfgs_gate=on" if bool(gate_ready) else "lbfgs_gate=off"
            if gate_reason:
                gate += f":{gate_reason}"
            parts.append(gate)
        exact = snapshot.get("exact_curvature", {})
        if isinstance(exact, dict) and bool(exact.get("enabled", False)):
            exact_part = None
            if bool(exact.get("used", False)):
                exact_part = "exact=used"
                provider_hits = int(exact.get("provider_hits", 0) or 0)
                corr_rank = int(exact.get("correction_rank", 0) or 0)
                if provider_hits > 0:
                    exact_part += f"/p{provider_hits}"
                if corr_rank > 0:
                    exact_part += f"/r{corr_rank}"
                eta_corr = self._observability_float(exact.get("eta_corr", None))
                eta_omega = self._observability_float(exact.get("eta_omega", None))
                beta_blind = self._observability_float(exact.get("beta_blind", None))
                eta_step_guard = self._observability_float(exact.get("eta_step_guard", None))
                eta_step_corr = self._observability_float(exact.get("eta_step_corr", None))
                eta_cross = self._observability_float(exact.get("eta_cross", None))
                neg_count = int(exact.get("negative_eig_count", 0) or 0)
                applied_lift = self._observability_float(exact.get("applied_lift", None))
                if eta_corr is not None:
                    exact_part += f"/ec={eta_corr:.2e}"
                if eta_omega is not None:
                    exact_part += f"/eo={eta_omega:.2e}"
                if beta_blind is not None:
                    exact_part += f"/bb={beta_blind:.2e}"
                if eta_step_guard is not None:
                    exact_part += f"/sg={eta_step_guard:.2e}"
                if eta_step_corr is not None:
                    exact_part += f"/sc={eta_step_corr:.2e}"
                if eta_cross is not None:
                    exact_part += f"/xc={eta_cross:.2e}"
                exact_part += f"/neg={neg_count}"
                if applied_lift is not None:
                    exact_part += f"/lf={applied_lift:.1e}"
            elif exact.get("assembled", None) is True:
                exact_part = "exact=asm"
                provider_hits = int(exact.get("provider_hits", 0) or 0)
                if provider_hits > 0:
                    exact_part += f"/p{provider_hits}"
            else:
                reason = exact.get("gate_reason", None) or exact.get("assembly_reason", None)
                if reason:
                    exact_part = f"exact={reason}"
            if exact_part:
                parts.append(exact_part)
        secant = snapshot.get("secant", {})
        sec_mismatch = self._observability_float(secant.get("global_mismatch", None))
        if sec_mismatch is not None:
            sec = f"sec={sec_mismatch:.2e}"
            sec_cos = self._observability_float(secant.get("global_cosine", None))
            if sec_cos is not None:
                sec += f"/cos={sec_cos:.2f}"
            sec_curv = self._observability_float(secant.get("global_dir_curv_mismatch", None))
            if sec_curv is not None:
                sec += f"/curv={sec_curv:.2e}"
            top = secant.get("top_segments", [])
            if isinstance(top, list) and top:
                top0 = top[0] if isinstance(top[0], dict) else None
                if top0 is not None:
                    top_seg = top0.get("segment", None)
                    top_mis = self._observability_float(top0.get("mismatch", None))
                    if top_seg is not None and top_mis is not None:
                        sec += f" seg{top_seg}={top_mis:.2e}"
            parts.append(sec)
        return "" if not parts else ", obs[" + "; ".join(parts) + "]"

    def _objective_breakdown_suffix(self, *, chisq_val: float | None = None) -> str:
        ctrl = getattr(self, "evidence_controller", None)
        if ctrl is None:
            return ""
        try:
            terms = ctrl.objective_terms()
            data_sum = float(terms.get("chisq_data", float("nan")))
            data_mean = float(terms.get("chisq_data_mean", float("nan")))
            patch = float(terms.get("patch_energy_total", float("nan")))
            prior = float(terms.get("prior_quad", float("nan")))
            aug = float(terms.get("objective_sum", float("nan")))
            aug_scaled = float(terms.get("objective_scaled", aug))
            obj_mode = str(terms.get("objective_normalization", "data_sum"))
            suffix = (
                f", evidence[data_sum={data_sum:.6g}, data_mean={data_mean:.6g}, "
                f"patch={patch:.6g}, prior={prior:.6g}, aug_sum={aug:.6g}, "
                f"aug_scaled={aug_scaled:.6g}, norm={obj_mode}]"
            )
            nres_val = self.state.get("_evidence_val_nres", None)
            if chisq_val is not None and nres_val is not None:
                try:
                    nrv = max(1, int(nres_val))
                    val_mean = float(chisq_val) if obj_mode == "data_mean" else float(chisq_val) / float(nrv)
                    suffix += f", plain_val[data_mean={val_mean:.6g}]"
                except Exception:
                    pass
            return suffix
        except Exception:
            return ""

    def _objective_log_labels(self) -> tuple[str, str, str]:
        evidence_cfg = getattr(self, "evidence_cfg", None)
        if evidence_cfg is not None and bool(getattr(evidence_cfg, "enabled", False)):
            return "lm_obj", "val_obj", "LM objective"
        return "chisq", "val-set chisq", "chisq"

    def _append_conditioning_operator_parts(self, parts: list[str], opA: Any, lam: float) -> None:
        """Append operator conditioning diagnostics when the needed vectors exist.

        Bucketed or zero-parameter runs can expose empty diagonal vectors.  Those
        are not diagnostic failures; they just mean no condition estimate is
        available for this report.
        """
        def get_first(o, names):
            for nm in names:
                if hasattr(o, nm):
                    val = getattr(o, nm)
                    return val() if callable(val) else val
            return None

        dA_raw = opA.diag() if hasattr(opA, "diag") else None
        if not torch.is_tensor(dA_raw) or int(dA_raw.numel()) == 0:
            parts.append("condA≈-")
            return

        # Hermitian diagonals and all ordering statistics are real even when
        # the operator retains a complex working dtype.
        dA = dA_raw.view(-1).real.clamp_min(self.tiny)
        n = int(dA.numel())
        if n <= 0:
            parts.append("condA≈-")
            return
        dev, dt = dA.device, dA.dtype
        params = getattr(self, "params", ())
        operator_dtype = params[0].dtype if params else dA_raw.dtype
        Tobs = float(self.state.get("obs_temperature", 0.0))
        lam_eff = float(lam) * (1.0 + Tobs)

        idx = self.state.get("last_bucket_amap", None)
        if isinstance(idx, torch.Tensor):
            idx = idx.to(device=dev, dtype=torch.long).view(-1)
            if int(idx.numel()) == 0:
                idx = None
        n_full = int(self.state.get("last_bucket_total_dim", n))

        def embed(op, v):
            if isinstance(idx, torch.Tensor) and n_full > v.numel():
                vf = torch.zeros(n_full, device=v.device, dtype=v.dtype)
                vf[idx] = v
                y = self._mv_op(op, vf).view(-1)
                return y[idx]
            return self._mv_op(op, v).view(-1)

        opJ = get_first(opA, ("op","base","jtj","inner","core","unshifted","raw","A","jtj_op","operand"))
        opJ = opJ if hasattr(opJ, "diag") else None
        is_shifted = ("Shift" in type(opA).__name__) or (opJ is not None and opJ is not opA)

        shift = 0.0
        if is_shifted:
            s = get_first(opA, ("shift","lam","lambda_","lambda","alpha","tau","damping","damp"))
            if isinstance(s, (int, float)):
                shift = float(s)
            elif torch.is_tensor(s):
                shift = float(s.detach().cpu().item())
            else:
                shift = lam_eff

        Dshift = None
        if is_shifted:
            Dshift = get_first(opA, ("D","Dvec","diag_D","damp_diag","ridge_diag","scale","scales","M","precond","W"))
            if torch.is_tensor(Dshift):
                Dshift = Dshift.to(device=dev).real.to(dtype=dt).view(-1)
            if not (torch.is_tensor(Dshift) and int(Dshift.numel()) == n):
                fn = get_first(opA, ("apply_D","mul_D","D_matvec"))
                if callable(fn):
                    e = torch.ones(n, device=dev, dtype=operator_dtype)
                    Dshift = fn(e).view(-1).real.to(dtype=dt)
            if not (torch.is_tensor(Dshift) and int(Dshift.numel()) == n):
                Dshift = None

        if opJ is not None:
            dJ_raw = opJ.diag()
            dJ = None
            if torch.is_tensor(dJ_raw) and int(dJ_raw.numel()) > 0:
                dJ_full = dJ_raw.view(-1).real.clamp_min(self.tiny)
                if isinstance(idx, torch.Tensor) and int(dJ_full.numel()) != n:
                    if int(idx.numel()) > 0 and int(idx.max().item()) < int(dJ_full.numel()):
                        dJ = dJ_full.index_select(0, idx)
                else:
                    dJ = dJ_full
        elif is_shifted and torch.is_tensor(Dshift):
            dJ = (dA - shift * Dshift).clamp_min(self.tiny)
        elif not is_shifted:
            dJ = dA
        else:
            dJ = None

        if torch.is_tensor(dJ):
            dJ = dJ.view(-1)
            if int(dJ.numel()) == 0 or int(dJ.numel()) != n:
                dJ = None

        base_diag = dJ if dJ is not None else dA
        Dvec = torch.ones_like(dA) if self.parameter_scaling else base_diag.clamp_min(base_diag.median())
        if dJ is not None:
            kd = float(dJ.max() / dJ.min().clamp_min(self.tiny))
            parts.append(f"κdiagJ≈{kd:.2e}")
            lomj_state = self.state.get("lam_over_medJ", None)
            if isinstance(lomj_state, (int, float)) and math.isfinite(lomj_state):
                parts.append(f"λ/medJ_op≈{float(lomj_state):.2e}")
            else:
                lam_over_medJ_fb = float(lam_eff / float(dJ.median().clamp_min(self.tiny)))
                if math.isfinite(lam_over_medJ_fb):
                    parts.append(f"λ/medJ≈{lam_over_medJ_fb:.2e}")
                    self.state["lam_over_medJ_info"] = lam_over_medJ_fb
                else:
                    parts.append("λ/medJ≈n/a")
        else:
            lomj_state = self.state.get("lam_over_medJ", None)
            parts.append("κdiagJ≈-")
            if isinstance(lomj_state, (int, float)) and math.isfinite(lomj_state):
                parts.append(f"λ/medJ_op≈{float(lomj_state):.2e}")
            else:
                parts.append("λ/medJ_op≈-")

        mvA = (lambda v: embed(opA, v)) if is_shifted else (lambda v: embed(opA, v) + lam_eff * (Dvec * v))
        if opJ is not None and dJ is not None:
            mvJ = lambda v: embed(opJ, v)
        elif is_shifted and torch.is_tensor(Dshift):
            mvJ = lambda v: embed(opA, v) - shift * (Dshift * v)
        elif not is_shifted:
            mvJ = lambda v: embed(opA, v)
        else:
            mvJ = None

        iters = int(getattr(self, "condition_lanczos_iters", 24))
        kappa1 = float(getattr(self, "condition_kappa1_threshold", 1e3))
        prec = int(getattr(self, "condition_small_kappa_precision", 3))
        dense_ok = bool(getattr(self, "condition_dense_check", False))
        cutoff = int(getattr(self, "condition_dense_cutoff", 1536))

        if mvJ is not None and dJ is not None:
            _, _, kJ = self._lanczos_cond(
                mvJ,
                n,
                it=iters,
                device=dev,
                dtype=operator_dtype,
                tiny=self.tiny,
            )
            parts.append(f"condJ≈{kJ:.2e}" if math.isfinite(kJ) else "condJ≈-")
        else:
            parts.append("condJ≈-")
        _, _, kA = self._lanczos_cond(
            mvA,
            n,
            it=iters,
            device=dev,
            dtype=operator_dtype,
            tiny=self.tiny,
        )
        if math.isfinite(kA):
            parts.append("condA≈" + (f"1+{(kA-1):.{prec}e}" if kA < kappa1 else f"{kA:.2e}"))
        else:
            parts.append("condA≈-")

        rho_last = self.state.get("last_rho", None)
        if isinstance(rho_last, (int, float)) and math.isfinite(rho_last):
            parts.append(f"ρ≈{rho_last:.2f}")
        bd_mean = self.state.get("block_damping_mean_last", None)
        bd_max = self.state.get("block_damping_max_last", None)
        if isinstance(bd_mean, (int, float)) and math.isfinite(float(bd_mean)):
            if isinstance(bd_max, (int, float)) and math.isfinite(float(bd_max)):
                parts.append(f"Dblk≈{float(bd_mean):.2f}/{float(bd_max):.2f}")
            else:
                parts.append(f"Dblk≈{float(bd_mean):.2f}")
        if dense_ok and getattr(opA, "has_dense", False) and n <= cutoff:
            Ab = materialize_dense(opA)
            if torch.is_tensor(Ab):
                if isinstance(idx, torch.Tensor) and Ab.shape[0] != n:
                    Ab = Ab.index_select(0, idx).index_select(1, idx)
                if int(Ab.numel()) > 0:
                    e = torch.linalg.eigvalsh(Ab)
                    if int(e.numel()) > 0:
                        kAd = float(e.max() / e.min().clamp_min(self.tiny))
                        parts.append(f"[chk condAd≈{kAd:.2e}]")

    # -------------------------------------------------------------------------
    # region Diagnostics & reporting (conditioning, iteration log, separability)
    # -------------------------------------------------------------------------
    def _periodic_reporting(
        self,
        it: int,
        p: Tensor,
        f_sq: Tensor,
        chisq_old: Optional[float],
        naccept: int,
        naccept_lin: int,
        total_skipped_Quad: int,
        lam: float,
        iaccept: int,
        iter_check: int,
        iter_old: int,
        fval_sq: Optional[Tensor],
        f_h_sq: Optional[Tensor] = None,
        naccept_lbfgs: int = 0,
    ) -> Tuple[float, int, int, Optional[Tensor]]:
        """Check for convergence from time to time; print progress, optionally recompute val loss,
        and (when requested) append conditioning diagnostics."""
        force_main = bool(self.state.pop("_force_iter_report", False))
        show_cond = (getattr(self, "iter_info", None) is not None
                     and isinstance(self.iter_info, int)
                     and self.iter_info > 0
                     and (it % self.iter_info == 0))
        if force_main:
            show_cond = True

        just_calculated_fval_sq = False
        # Prepare conditioning/geometry diagnostics.
        cond_suffix = ""
        if show_cond:
            parts = []
            try:
                Aops = getattr(self, "_A_ops_global", [])
                if Aops:
                    self._append_conditioning_operator_parts(parts, Aops[0], float(lam))
                # PCG relative residual (cached); add even if no ops are present
                try:
                    rr = self.state.get("pcg_relres", getattr(self, "_last_pcg_relres", float("nan")))
                    rr = float(rr)
                    if math.isfinite(rr):
                        parts.append(f"pcg_relres≈{rr:.2e}")
                except Exception:
                    pass
                # else: if nothing was added to `parts`, suffix remains empty and
                # standard message prints as before.
            except Exception as e:
                if bool(getattr(self, "condition_debug_errors", False)):
                    parts.append(f"[cond err:{type(e).__name__}:{str(e).splitlines()[0][:80]}]")
                else:
                    parts.append("cond≈-")
            if parts:
                cond_suffix = ", " + ", ".join(parts)

            # Call any registered reporters
            self._emit_report(
                it=it,
                lam=float(lam),
                f_sq=float(f_sq),
                fval_sq=None,
                model=self._functional_model,
                residual_modules=self.residual_modules,
                device=p.device,
            )

        did_main = force_main or (it == 0 or it % iter_check == 0)
        timing_suffix = self._timing_report_suffix(commit=did_main)
        obs_chisq = float(f_sq.item()) if torch.is_tensor(f_sq) else float(f_sq)
        # chisq_old is None until a genuine prior baseline exists. Capture whether we
        # have one *before* it is (re)assigned below, so the convergence guard can
        # refuse to fire on the very first report. For observability, fall back to the
        # pre-step objective to still show a meaningful local improvement.
        have_baseline = chisq_old is not None
        _pre_obs = self.state.get("_f_sq_pre_step", None)
        _pre_finite = _pre_obs is not None and math.isfinite(float(_pre_obs))
        if have_baseline:
            obs_chisq_diff = float(chisq_old - obs_chisq)
        elif _pre_finite:
            obs_chisq_diff = float(_pre_obs) - obs_chisq
        else:
            obs_chisq_diff = 0.0
        obs_acc_frac = 0.0
        if did_main:
            if in_notebook(): clear_output(wait=True)

            chisq = f_sq.item()             # chi^2-like (ignoring uncertainties)
            if have_baseline:
                chisq_diff = chisq_old - chisq
            else:
                # No accumulated baseline yet: report the local per-step improvement,
                # but never declare convergence here (guarded by have_baseline below).
                chisq_diff = (float(_pre_obs) - chisq) if _pre_finite else 0.0
            # Forced reports (e.g., λ-cap halt) should present local per-step
            # improvement rather than accumulated improvement since the last
            # scheduled report tick.
            if force_main:
                pre = self.state.get("_f_sq_pre_step", None)
                try:
                    pre_f = float(pre) if pre is not None else None
                except Exception:
                    pre_f = None
                if pre_f is not None and math.isfinite(pre_f):
                    chisq_diff = pre_f - chisq
            obs_chisq = float(chisq)
            obs_chisq_diff = float(chisq_diff)
            obs_acc_frac = float(iaccept / max(1, (it - iter_old)))
            chisq_old = chisq
            chisq_val = None
            train_label, val_label, improve_label = self._objective_log_labels()
            lin_prior_suffix = ""
            try:
                lin_prior_terms = int(self.state.get("linear_refinement_prior_terms", 0) or 0)
            except Exception:
                lin_prior_terms = 0
            if lin_prior_terms > 0:
                lin_prior_suffix = f", lin_prior_terms: {lin_prior_terms}"

            prefix = f"[LM {getattr(self,'tag','main')}]" if hasattr(self,'tag') else "[LM]"
            if self.datagen_val is not None:
                fval_sq = self.accum_f_sq(self.residual_modules_val, p)
                just_calculated_fval_sq = True
                chisq_val = fval_sq.item()
                obj_suffix = self._objective_breakdown_suffix(chisq_val=chisq_val)
                obs_snapshot = self._build_observability_snapshot(
                    it=it,
                    chisq=float(chisq),
                    chisq_diff=float(chisq_diff),
                    val_chisq=float(chisq_val),
                    lam=float(lam),
                    naccept=int(naccept),
                    naccept_lin=int(naccept_lin),
                    naccept_lbfgs=int(naccept_lbfgs),
                    total_skipped_Quad=int(total_skipped_Quad),
                    acc_frac=obs_acc_frac,
                    reported_kind="main",
                )
                obs_suffix = self._observability_report_suffix(obs_snapshot)
                if in_notebook():
                    display(f"{prefix} Iter {it}, {train_label}: {chisq}, improvement: {chisq_diff}, {val_label}: {chisq_val}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/max(1,(it-iter_old))}, lambda: {lam}, lbfgs: {naccept_lbfgs}{lin_prior_suffix}{obj_suffix}{cond_suffix}{timing_suffix}{obs_suffix}")
                else:
                    self.logger.info(f"{prefix} Iter {it}, {train_label}: {chisq}, improvement: {chisq_diff}, {val_label}: {chisq_val}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/max(1,(it-iter_old))}, lambda: {lam}, lbfgs: {naccept_lbfgs}{lin_prior_suffix}{obj_suffix}{cond_suffix}{timing_suffix}{obs_suffix}")
            else:
                obj_suffix = self._objective_breakdown_suffix(chisq_val=None)
                obs_snapshot = self._build_observability_snapshot(
                    it=it,
                    chisq=float(chisq),
                    chisq_diff=float(chisq_diff),
                    val_chisq=None,
                    lam=float(lam),
                    naccept=int(naccept),
                    naccept_lin=int(naccept_lin),
                    naccept_lbfgs=int(naccept_lbfgs),
                    total_skipped_Quad=int(total_skipped_Quad),
                    acc_frac=obs_acc_frac,
                    reported_kind="main",
                )
                obs_suffix = self._observability_report_suffix(obs_snapshot)
                if in_notebook():
                    display(f"{prefix} Iter {it}, {train_label}: {chisq}, improvement: {chisq_diff}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/max(1,(it-iter_old))}, lambda: {lam}, lbfgs: {naccept_lbfgs}{lin_prior_suffix}{obj_suffix}{cond_suffix}{timing_suffix}{obs_suffix}")
                else:
                    self.logger.info(f"{prefix} Iter {it}, {train_label}: {chisq}, improvement: {chisq_diff}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/max(1,(it-iter_old))}, lambda: {lam}, lbfgs: {naccept_lbfgs}{lin_prior_suffix}{obj_suffix}{cond_suffix}{timing_suffix}{obs_suffix}")

            if self.verbose:
                time_now = timeit.default_timer()
                elapsed_time = (time_now - self.state['start_time'])/3600.0
                frac_done = (it+1) / (self.max_iter+1)
                self.logger.debug("elapsed time, time left, total", elapsed_time, elapsed_time/frac_done - elapsed_time, elapsed_time/frac_done)

            iter_old = it
            iaccept  = 0

            # Convergence guard (only when not annealing).
            #   have_baseline: never converge before a real prior objective exists
            #     (closes the first-iteration premature-halt and the objective>1e30
            #     sentinel-inversion holes).
            #   0.0 <= chisq_diff: a negative "improvement" (objective got worse, e.g.
            #     after an evidence-prior recompute) is not convergence.
            if (not self.state.get('halt', False)) and (not self.state.get("is_anneal", False)) and have_baseline and (0.0 <= chisq_diff < self.chisq_tol):
                suppress_pre_decay_halt = False
                evidence_cfg = getattr(self, "evidence_cfg", None)
                if evidence_cfg is not None and bool(getattr(evidence_cfg, "enabled", False)):
                    if bool(getattr(evidence_cfg, "sr_suppress_pre_decay_convergence_halt", False)):
                        ctrl = getattr(self, "evidence_controller", None)
                        if ctrl is None:
                            gauge_ctrl = getattr(self, "gauge_controller", None)
                            if gauge_ctrl is not None and hasattr(gauge_ctrl, "evidence_controller"):
                                ctrl = getattr(gauge_ctrl, "evidence_controller", None)
                        if ctrl is not None and hasattr(ctrl, "prior_decay_enabled"):
                            try:
                                suppress_pre_decay_halt = bool(ctrl.prior_decay_enabled()) and (
                                    not bool(ctrl.prior_decay_complete())
                                )
                            except Exception:
                                suppress_pre_decay_halt = False
                if suppress_pre_decay_halt:
                    self.state["sr_pre_decay_convergence_pending"] = {
                        "chisq_diff": float(chisq_diff),
                        "chisq_tol": float(self.chisq_tol),
                        "iter": int(it),
                    }
                else:
                    self.logger.info(f"[LM] Convergence achieved: {improve_label} improvement ({chisq_diff:.6e}) < tolerance ({self.chisq_tol:.6e}); halting.")
                    self.state['halt'] = True

            # Time limit
            if self.Time_max is not None:
                time_now = timeit.default_timer()
                elapsed_time = (time_now - self.state['start_time'])/3600.0
                if elapsed_time*3600.0 > self.Time_max:
                    self.state['halt'] = True
                    self.logger.warning("Halting - time limit reached")
        # If we didn't do the main report but diagnostics are requested, emit a concise info line.
        elif show_cond:
            fhs = f_h_sq.item() if (f_h_sq is not None and torch.is_tensor(f_h_sq)) else (float(f_sq) if torch.is_tensor(f_sq) else f_sq)
            fsq = f_sq.item() if torch.is_tensor(f_sq) else f_sq
            obs_snapshot = self._build_observability_snapshot(
                it=it,
                chisq=float(fsq),
                chisq_diff=0.0,
                val_chisq=self._observability_float(fval_sq.item() if torch.is_tensor(fval_sq) else fval_sq) if fval_sq is not None else None,
                lam=float(lam),
                naccept=int(naccept),
                naccept_lin=int(naccept_lin),
                naccept_lbfgs=int(naccept_lbfgs),
                total_skipped_Quad=int(total_skipped_Quad),
                acc_frac=0.0,
                reported_kind="info",
            )
            self.logger.debug(f"[Info] iter: {it}, f_h_sq: {fhs}, f_sq: {fsq}, lam: {lam}{cond_suffix}{timing_suffix}{self._observability_report_suffix(obs_snapshot)}")

        # If an external halt signal arrives between main reporting steps, ensure
        # we still have a fresh validation chisq for downstream consumers.
        if (self.state.get('halt') and self.datagen_val is not None and not just_calculated_fval_sq):
            fval_sq = self.accum_f_sq(self.residual_modules_val, p)

        obs_val = None
        if fval_sq is not None:
            try:
                obs_val = float(fval_sq.item()) if torch.is_tensor(fval_sq) else float(fval_sq)
            except Exception:
                obs_val = None
        snapshot = self._build_observability_snapshot(
            it=it,
            chisq=obs_chisq,
            chisq_diff=obs_chisq_diff,
            val_chisq=obs_val,
            lam=float(lam),
            naccept=int(naccept),
            naccept_lin=int(naccept_lin),
            naccept_lbfgs=int(naccept_lbfgs),
            total_skipped_Quad=int(total_skipped_Quad),
            acc_frac=obs_acc_frac,
            reported_kind="main" if did_main else ("info" if show_cond else "silent"),
        )
        self._record_observability_snapshot(snapshot)

        return chisq_old, iaccept, iter_old, fval_sq

    def _timing_report_suffix(self, *, commit: bool) -> str:
        """Format timing percentages for LM subcomponents over the report window."""
        if not getattr(self, "timing_profile_enable", False):
            return ""
        s = self.state
        tot_a = float(s.get("timing_accum_f_sq_ms_total", 0.0))
        tot_b = float(s.get("timing_block_assembly_ms_total", 0.0))
        tot_l = float(s.get("timing_lm_linear_step_ms_total", 0.0))
        prev_a = float(s.get("timing_accum_f_sq_ms_report_prev", 0.0))
        prev_b = float(s.get("timing_block_assembly_ms_report_prev", 0.0))
        prev_l = float(s.get("timing_lm_linear_step_ms_report_prev", 0.0))
        d_a = max(0.0, tot_a - prev_a)
        d_b = max(0.0, tot_b - prev_b)
        d_l = max(0.0, tot_l - prev_l)
        d_tot = d_a + d_b + d_l
        if commit:
            s["timing_accum_f_sq_ms_report_prev"] = tot_a
            s["timing_block_assembly_ms_report_prev"] = tot_b
            s["timing_lm_linear_step_ms_report_prev"] = tot_l
        suffix = ""
        if d_tot > 0.0:
            p_a = 100.0 * d_a / d_tot
            p_b = 100.0 * d_b / d_tot
            p_l = 100.0 * d_l / d_tot
            suffix += (f", time% accum={p_a:.1f} block={p_b:.1f} solve={p_l:.1f}"
                       f" [ms: {d_a:.1f}/{d_b:.1f}/{d_l:.1f}]")

        # Phase-2 cache diagnostics (lightweight, best-effort)
        h_acc = int(s.get("acceptance_loss_cache_hits_iter", 0))
        m_acc = int(s.get("acceptance_loss_cache_miss_iter", 0))
        n_acc = h_acc + m_acc
        if n_acc > 0:
            suffix += f", cache(acc)={100.0 * h_acc / n_acc:.0f}%[{h_acc}/{n_acc}]"
        h_top = int(s.get("block_topology_cache_hits_total", 0))
        m_top = int(s.get("block_topology_cache_miss_total", 0))
        n_top = h_top + m_top
        if n_top > 0:
            suffix += f", cache(topo)={100.0 * h_top / n_top:.0f}%[{h_top}/{n_top}]"
        h_es = int(s.get("acceptance_early_stop_hits_iter", 0))
        if h_es > 0:
            suffix += f", es={h_es}"
        h_ord = int(s.get("acceptance_eval_reorder_changed_iter", 0))
        if h_ord > 0:
            suffix += f", ord={h_ord}"
        h_ad = int(s.get("acceptance_adaptive_updates_iter", 0))
        if h_ad > 0:
            pb = s.get("acceptance_probe_batches_dyn", None)
            cb = s.get("acceptance_confirm_batches_dyn", None)
            if pb is None:
                suffix += f", ab={h_ad}"
            elif cb is None:
                suffix += f", ab={h_ad}@{int(pb)}"
            else:
                suffix += f", ab={h_ad}@{int(pb)}/{int(cb)}"
        return suffix

    def add_reporter(self, fn):
        self._reporters.append(fn)

    def _emit_report(self, **ctx):
        for fn in tuple(self._reporters):
            try: fn(self, ctx)
            except Exception as e: self.logger.warning(f"[LM] reporter failed: {e}")

    def _lanczos_cond(self, mv, n, it=24, device=None, dtype=None, tiny=1e-12):
        if int(n) <= 0:
            nan = float("nan")
            return nan, nan, nan
        def run(use_grad):
            q=torch.randn(n,device=device,dtype=dtype); q/=q.norm().clamp_min(tiny)
            al,be,qp,bp=[],[],None,0.0
            ctx=torch.enable_grad() if use_grad else torch.no_grad()
            with ctx:
                for k in range(int(it)):
                    z=mv(q).view(-1).to(q.device)
                    work_dtype = torch.promote_types(q.dtype, z.dtype)
                    if q.dtype != work_dtype:
                        q = q.to(work_dtype)
                        if qp is not None:
                            qp = qp.to(work_dtype)
                    z = z.to(work_dtype)

                    # For complex Hermitian operators, Lanczos needs the
                    # Hermitian inner product rather than torch.dot().
                    a=torch.vdot(q,z).real
                    z=z-a*q-(bp*qp if qp is not None else 0.0)
                    b=z.norm().real
                    al.append(a.to(q.real.dtype))
                    if float(b)<=tiny: break
                    if k+1<int(it): be.append(b.to(q.real.dtype))
                    qp,q,bp=q,z/b,float(b)
            if not al:
                nan = float("nan")
                return nan, nan, nan
            T=torch.diag(torch.stack(al))
            if be:
                b=torch.stack(be); T=T+torch.diag(b,1)+torch.diag(b,-1)
            e=torch.linalg.eigvalsh(T)
            m=float(e.min().clamp_min(tiny)); M=float(e.max().clamp_min(m))
            return m,M,M/m
        try: return run(False)
        except Exception: return run(True)

    def _mv_op(self, op, v):
        try: z=op.mv(v)
        except Exception:
            try: z=op.matvec(v)
            except Exception:
                try: z=op.matmul(v)
                except Exception:
                    try: z=op@v
                    except Exception:
                        if hasattr(op,"mm"): z=(op.mm(v.view(-1,1))).view(-1)
                        elif getattr(op,"ops",None) is not None:
                            z=None
                            for t in op.ops: zz=self._mv_op(t,v); z=zz if z is None else z+zz
                        elif getattr(op,"components",None) is not None:
                            z=None
                            for t in op.components: zz=self._mv_op(t,v); z=zz if z is None else z+zz
                        elif getattr(op,"terms",None) is not None:
                            z=None
                            for t in op.terms: zz=self._mv_op(t,v); z=zz if z is None else z+zz
                        elif getattr(op,"_ops",None) is not None:
                            z=None
                            for t in op._ops: zz=self._mv_op(t,v); z=zz if z is None else z+zz
                        elif hasattr(op,"apply"): z=op.apply(v)
                        elif bool(getattr(op,"has_dense",False)) and int(v.numel())<=int(getattr(self,"condition_dense_cutoff",1536)):
                            M=materialize_dense(op).to(v.device)
                            work_dtype = torch.promote_types(M.dtype, v.dtype)
                            M = M.to(work_dtype)
                            z=(M@v.to(work_dtype).view(-1,1)).view(-1)
                        else: raise
        return z.to(device=v.device, dtype=torch.promote_types(z.dtype, v.dtype))

    def _print_separability_summary(self, S: torch.Tensor) -> None:
        """
        Pretty-print the groups found by *incidence_to_groups*.

        Parameters
        ----------
        S : Bool (O, P) sparsity incidence that was just probed.
        """
        if self._separable_groups is None:
            return

        O, _ = S.shape
        header = (f"[separability] {len(self._separable_groups)} parameter-groups "
                f"found across {O} output dimensions:")
        self.logger.info(header)

        # order: single-output groups first (by output index), then mixed
        singles, mixed = [], []
        for outs, idxs in self._separable_groups.items():
            (singles if len(outs) == 1 else mixed).append((outs, idxs))

        def _fmt(outs: frozenset[int]) -> str:
            return f"{next(iter(outs))}" if len(outs) == 1 else "mixed"

        for outs, idxs in sorted(singles, key=lambda t: next(iter(t[0]))):
            self.logger.info(f"  * output { _fmt(outs):>4} : {len(idxs):7,d} parameters")
        if mixed:
            total_mixed = sum(len(idxs) for _, idxs in mixed)
            self.logger.info(f"  * mixed-output : {total_mixed:7,d} parameters "
                f"({len(mixed)} distinct groups)")
    # endregion Diagnostics & reporting (conditioning, iteration log, separability)
