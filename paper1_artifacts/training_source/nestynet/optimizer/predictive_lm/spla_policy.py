# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""SPLA entry-point policy, hard-route selection, and solver orchestration."""

from __future__ import annotations

import contextlib
import hashlib
import math
import time
from dataclasses import replace
from typing import Mapping, Optional, Sequence

import torch

from nestynet.optimizer import registry
from nestynet.optimizer.predictive_lm.hard_schur import (
    HardSchurReducedCandidateSet,
    HardSchurRitzConfig,
    HardSchurSelection,
    complement_block_preconditioner,
    default_validation_tol,
    select_hard_parameter_blocks,
    solve_hard_schur_system,
)
from nestynet.optimizer.predictive_lm.spla_geometry import (
    build_collision_candidates,
    detect_collision_clusters,
)
from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock
from nestynet.optimizer.predictive_lm.spla_preconditioners import (
    _BalancingPrecond,
    _HardBlockPrecond,
)
from nestynet.optimizer.predictive_lm.spla_types import (
    CoarseSpace,
    _HardSchurBasePilot,
    _HardSchurPrincipalCache,
)

Tensor = torch.Tensor


class _SPLAPolicyMixin:
    """Private implementation mixin for SPLA entry-point and hard-route policy."""

    @contextlib.contextmanager
    def _spla_off(self):
        # NOTE: no bool() coercion — spla_enable=None means "auto" and must
        # be restored as None, not collapsed to False.
        old = getattr(self, "spla_enable", False)
        self.spla_enable = False
        try: yield
        finally: self.spla_enable = old

    def _spla_store_collision_distance_diagnostics(
        self,
        diagnostics: Mapping[str, object],
        *,
        prefix: str = "spla_collision",
    ) -> None:
        float_keys = {
            "coincident_min_distance": "min_distance",
            "coincident_same_block_min_distance": "min_same_block_distance",
            "coincident_cross_block_min_distance": "min_cross_block_distance",
        }
        count_keys = {
            "coincident_pair_count": "pair_count",
            "coincident_pairs_within_radius": "pairs_within_radius",
            "coincident_pairs_within_10x_radius": "pairs_within_10x_radius",
            "coincident_pairs_within_100x_radius": "pairs_within_100x_radius",
            "coincident_pairs_within_1000x_radius": "pairs_within_1000x_radius",
            "coincident_diagnostic_pair_count_total": "diagnostic_pair_count_total",
            "coincident_diagnostic_pair_count_inspected": "diagnostic_pair_count_inspected",
            "coincident_neighbor_candidate_checks": "neighbor_candidate_checks",
            "coincident_neighbor_edge_count": "neighbor_edge_count",
            "opposed_neighbor_candidate_checks": "opposed_neighbor_candidate_checks",
            "opposed_neighbor_edge_count": "opposed_neighbor_edge_count",
            "opposed_mirror_group_pair_checks": "opposed_mirror_group_pair_checks",
            "coincident_proposal_pair_count_uncapped": "proposal_pair_count_uncapped",
            "coincident_proposal_budget_pruned": "proposal_budget_pruned",
            "coincident_proposal_radius_guard_pruned": "proposal_radius_guard_pruned",
            "coincident_proposal_filter_pruned": "proposal_filter_pruned",
            "coincident_proposal_duplicate_checks": "proposal_duplicate_checks",
            "coincident_radius_guard_rejected": "radius_guard_rejected",
            "opposed_proposal_pair_count_uncapped": "opposed_proposal_pair_count_uncapped",
            "opposed_proposal_budget_pruned": "opposed_proposal_budget_pruned",
            "opposed_proposal_radius_guard_pruned": "opposed_proposal_radius_guard_pruned",
            "opposed_proposal_filter_pruned": "opposed_proposal_filter_pruned",
            "opposed_proposal_duplicate_checks": "opposed_proposal_duplicate_checks",
            "coincident_same_block_pair_count": "same_block_pair_count",
            "coincident_same_block_pairs_within_radius": "same_block_pairs_within_radius",
            "coincident_cross_block_pair_count": "cross_block_pair_count",
            "coincident_cross_block_pairs_within_radius": "cross_block_pairs_within_radius",
            "coincident_cross_block_pairs_within_10x_radius": "cross_block_pairs_within_10x_radius",
            "coincident_cross_block_pairs_within_100x_radius": "cross_block_pairs_within_100x_radius",
            "coincident_cross_block_pairs_within_1000x_radius": "cross_block_pairs_within_1000x_radius",
        }
        for raw_key, out_key in float_keys.items():
            value = diagnostics.get(raw_key, None)
            try:
                self.state[f"{prefix}_{out_key}"] = None if value is None else float(value)
            except Exception:
                self.state[f"{prefix}_{out_key}"] = None
        for raw_key, out_key in count_keys.items():
            try:
                self.state[f"{prefix}_{out_key}"] = int(diagnostics.get(raw_key, 0) or 0)
            except Exception:
                self.state[f"{prefix}_{out_key}"] = 0
        self.state[f"{prefix}_diagnostic_pairs_sampled"] = bool(
            diagnostics.get("coincident_diagnostic_pairs_sampled", False)
        )
        self.state[f"{prefix}_neighbor_search_method"] = diagnostics.get("coincident_neighbor_search_method", None)
        self.state[f"{prefix}_opposed_neighbor_search_method"] = diagnostics.get("opposed_neighbor_search_method", None)
        self.state[f"{prefix}_proposal_enable"] = bool(diagnostics.get("collision_proposal_enable", False))
        self.state[f"{prefix}_proposal_pair_policy"] = diagnostics.get("collision_proposal_pair_policy", None)
        for raw_key, out_key in (
            ("collision_proposal_topk", "proposal_topk"),
            ("collision_proposal_budget", "proposal_budget"),
            ("collision_proposal_exact_nmax", "proposal_exact_nmax"),
            ("collision_proposal_projection_count", "proposal_projection_count"),
            ("collision_proposal_projection_window", "proposal_projection_window"),
        ):
            try:
                self.state[f"{prefix}_{out_key}"] = int(diagnostics.get(raw_key, 0) or 0)
            except Exception:
                self.state[f"{prefix}_{out_key}"] = 0
        try:
            self.state[f"{prefix}_proposal_radius_guard"] = float(
                diagnostics.get("collision_proposal_radius_guard", 0.0) or 0.0
            )
        except Exception:
            self.state[f"{prefix}_proposal_radius_guard"] = 0.0
        self.state[f"{prefix}_proposal_filter_pruned_counts"] = dict(
            diagnostics.get("coincident_proposal_filter_pruned_counts", {}) or {}
        )
        self.state[f"{prefix}_opposed_proposal_filter_pruned_counts"] = dict(
            diagnostics.get("opposed_proposal_filter_pruned_counts", {}) or {}
        )

    def _spla_collision_proposal_kwargs(self, *, pair_policy: str, hard_idx: Optional[Tensor] = None) -> dict[str, object]:
        return {
            "proposal_enable": bool(getattr(self, "spla_collision_proposal_enable", True)),
            "proposal_topk": max(0, int(getattr(self, "spla_collision_proposal_topk", 8) or 0)),
            "proposal_budget": max(0, int(getattr(self, "spla_collision_proposal_budget", 4096) or 0)),
            "proposal_exact_nmax": max(0, int(getattr(self, "spla_collision_proposal_exact_nmax", 256) or 0)),
            "proposal_projection_count": max(0, int(getattr(self, "spla_collision_proposal_projection_count", 4) or 0)),
            "proposal_projection_window": max(0, int(getattr(self, "spla_collision_proposal_projection_window", 16) or 0)),
            "proposal_radius_guard": max(0.0, float(getattr(self, "spla_collision_proposal_radius_guard", 0.0) or 0.0)),
            "proposal_pair_policy": str(pair_policy or "all"),
            "proposal_hard_indices": hard_idx,
        }

    def _spla_geometry_preflight_should_skip(
        self,
        *,
        n: int,
        dtype,
        device,
        provs,
        caches,
    ) -> tuple[bool, str]:
        """Cheap analytic-collision preflight before exact block assembly.

        This only answers the narrow question "are there any cross-solver-block
        analytic collision candidates worth paying exact-B setup for?"  It does
        not certify modes and deliberately stays disabled when generic Ritz or
        recycling could provide non-geometric candidates.
        """

        self.state["spla_collision_preflight_used"] = True
        self.state["spla_collision_preflight_reason"] = None
        self.state["spla_collision_preflight_candidate_rank"] = 0
        self.state["spla_collision_preflight_cluster_count"] = 0
        self.state["spla_collision_preflight_opposed_count"] = 0
        self.state["spla_collision_preflight_internal_suppressed"] = 0
        self._spla_store_collision_distance_diagnostics({}, prefix="spla_collision_preflight")
        if not bool(getattr(self, "spla_collision_enable", True)):
            self.state["spla_collision_preflight_reason"] = "collision_disabled"
            return True, "collision_disabled"
        if bool(getattr(self, "spla_generic_ritz_fallback", True)):
            self.state["spla_collision_preflight_reason"] = "generic_ritz_enabled"
            return False, "generic_ritz_enabled"
        if bool(getattr(self, "spla_recycle_enable", False)):
            self.state["spla_collision_preflight_reason"] = "recycle_enabled"
            return False, "recycle_enabled"
        if not provs:
            self.state["spla_collision_preflight_reason"] = "no_segmented_providers"
            return True, "no_segmented_providers"

        try:
            parameter_blocks = self._spla_segment_blocks_from_provider_layout(
                int(n),
                device,
                provs,
                caches=caches,
            )
        except Exception as exc:
            reason = f"block_layout:{exc}"
            self.state["spla_collision_preflight_reason"] = reason
            return False, reason

        fallback_offsets: dict[int, int] = {}
        cur = 0
        for pr in provs:
            if id(pr) not in fallback_offsets:
                try:
                    P = int(pr.num_parameters())
                except Exception:
                    P = int(getattr(pr, "n_params", 0) or 0)
                fallback_offsets[id(pr)] = cur
                cur += P

        total = int(getattr(self, "total_parameters", n) or n)
        descriptors_by_key = {}
        geometries = {}
        holder = getattr(self, "provider_offsets", None)
        use_registry_context = holder is not None and not isinstance(holder, dict)
        ctx = registry.use_provider_offsets(holder) if use_registry_context else contextlib.nullcontext()
        with ctx:
            for pr, cache in zip(provs, caches):
                hook = getattr(pr, "spla_atomic_hinges", None)
                if not callable(hook):
                    continue
                try:
                    off = self._spla_provider_offset(pr, fallback_offsets)
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))
                try:
                    descs, geoms = hook(
                        cache,
                        {
                            "provider_offset": int(off),
                            "total_parameters": int(total),
                            "solve_n": int(n),
                            "stage_key": ("provider", id(pr)),
                            "block_key_prefix": ("segment", int(off)),
                        },
                    )
                except Exception as exc:
                    reason = f"provider_hook:{exc}"
                    self.state["spla_collision_preflight_reason"] = reason
                    return False, reason
                for desc in list(descs or []):
                    descriptors_by_key.setdefault(desc.key, desc)
                for key, geom in dict(geoms or {}).items():
                    if key in geometries:
                        old = geometries[key]
                        try:
                            geometries[key] = replace(
                                old,
                                design_metric=old.design_metric.to(
                                    device=geom.design_metric.device,
                                    dtype=geom.design_metric.dtype,
                                )
                                + geom.design_metric,
                                row_weights=None,
                                metadata={**old.metadata, "combined_residual_modules": True},
                            )
                        except Exception:
                            pass
                    else:
                        geometries[key] = geom

        descriptors = list(descriptors_by_key.values())
        if not descriptors:
            self.state["spla_collision_preflight_reason"] = "no_atomic_hinges"
            return True, "no_atomic_hinges"

        try:
            detection_diagnostics: dict[str, object] = {}
            clusters, mirror_pairs = detect_collision_clusters(
                descriptors,
                geometries,
                radius=float(getattr(self, "spla_collision_radius", 1e-6) or 0.0),
                live_tol=float(getattr(self, "spla_collision_rank_tol", 1e-12) or 1e-12),
                activity_floor=float(getattr(self, "spla_collision_activity_floor", 0.0) or 0.0),
                amplitude_floor=float(getattr(self, "spla_collision_amplitude_floor", 1e-12) or 1e-12),
                opposed_enable=bool(getattr(self, "spla_collision_opposed_enable", True)),
                theta_target=float(getattr(self, "spla_collision_theta_target", 0.5) or 0.0),
                gate_saturation_tol=float(getattr(self, "spla_collision_gate_saturation_tol", 1e-8) or 0.0),
                diagnostic_pair_cap=int(getattr(self, "spla_collision_diagnostic_pair_cap", 200_000) or 0),
                neighbor_chunk_size=int(getattr(self, "spla_collision_neighbor_chunk_size", 1024) or 1024),
                neighbor_max_grid_dim=int(getattr(self, "spla_collision_neighbor_max_grid_dim", 8) or 0),
                neighbor_max_grid_cells=int(getattr(self, "spla_collision_neighbor_max_grid_cells", 6561) or 0),
                **self._spla_collision_proposal_kwargs(pair_policy="cross_block"),
                diagnostics=detection_diagnostics,
            )
            candidates = build_collision_candidates(
                descriptors,
                clusters,
                mirror_pairs,
                n_parameters=total,
                lower_enable=bool(getattr(self, "spla_collision_lower_enable", True)),
                upper_enable=bool(getattr(self, "spla_collision_upper_enable", True)),
                opposed_enable=bool(getattr(self, "spla_collision_opposed_enable", True)),
                amplitude_floor=float(getattr(self, "spla_collision_amplitude_floor", 1e-12) or 1e-12),
                exact_duplicate_policy=str(getattr(self, "spla_collision_exact_duplicate_policy", "prune") or "prune"),
                exact_tol=float(getattr(self, "spla_collision_radius", 1e-6) or 0.0) * 0.0,
                dtype=dtype,
                device=device,
            )
            self._spla_store_collision_distance_diagnostics(
                detection_diagnostics,
                prefix="spla_collision_preflight",
            )
        except Exception as exc:
            reason = f"collision_detection:{exc}"
            self.state["spla_collision_preflight_reason"] = reason
            return False, reason

        self.state["spla_collision_preflight_cluster_count"] = int(
            candidates.diagnostics.get("coincident_cluster_count", 0) or 0
        )
        self.state["spla_collision_preflight_opposed_count"] = int(
            candidates.diagnostics.get("opposed_pair_count", 0) or 0
        )
        raw_rank = int(candidates.Z.shape[1])
        if raw_rank <= 0:
            gauge_reason = candidates.diagnostics.get("exact_gauge_pruned_reason", None)
            reason = str(gauge_reason) if gauge_reason is not None else "no_collision_candidates"
            self.state["spla_collision_preflight_reason"] = reason
            self.state["spla_collision_preflight_exact_gauge_pruned"] = int(
                candidates.diagnostics.get("exact_gauge_pruned", 0) or 0
            )
            return True, reason

        Z0 = self._spla_localize_and_scale_Z(candidates.Z, int(n), Z_in_solve_space=False)
        if Z0 is None or Z0.numel() == 0:
            self.state["spla_collision_preflight_reason"] = "candidate_localization_failed"
            return True, "candidate_localization_failed"

        block_index_sets = [
            set(int(v) for v in block.indices.detach().cpu().reshape(-1).tolist())
            for block in parameter_blocks
        ]
        keep = 0
        internal = 0
        for j in range(int(Z0.shape[1])):
            col = Z0[:, j]
            norm = torch.linalg.vector_norm(col).real
            scale = float(norm.item()) if bool(torch.isfinite(norm).item()) else 0.0
            tol = max(float(getattr(self, "tiny", 1e-30)), 1e-14 * scale)
            support = set(
                int(v)
                for v in torch.nonzero(col.abs().real > tol, as_tuple=False).flatten().detach().cpu().tolist()
            )
            if bool(support) and any(support.issubset(block_set) for block_set in block_index_sets):
                internal += 1
            else:
                keep += 1
        self.state["spla_collision_preflight_internal_suppressed"] = int(internal)
        self.state["spla_collision_preflight_candidate_rank"] = int(keep)
        if keep <= 0:
            self.state["spla_collision_preflight_reason"] = "all_candidates_internal_to_solver_blocks"
            return True, "all_candidates_internal_to_solver_blocks"
        self.state["spla_collision_preflight_reason"] = "candidate_geometry_available"
        return False, "candidate_geometry_available"

    def _spla_no_candidate_cooldown_limit(self) -> int:
        try:
            value = int(getattr(self, "spla_collision_preflight_no_candidate_cooldown", 0) or 0)
        except Exception:
            value = 0
        return max(0, value)

    def _spla_clear_no_candidate_cooldown(self) -> None:
        self._spla_no_candidate_cooldown_remaining = 0
        self._spla_no_candidate_cooldown_n = None
        self.state["spla_collision_preflight_no_candidate_cooldown_remaining"] = 0

    def _spla_arm_no_candidate_cooldown(self, *, n: int, reason: str) -> None:
        cooldown_reasons = {
            "no_collision_candidates",
            "all_candidates_internal_to_solver_blocks",
            "no_atomic_hinges",
            "no_segmented_providers",
            "collision_disabled",
        }
        if str(reason) not in cooldown_reasons:
            self._spla_clear_no_candidate_cooldown()
            return
        limit = self._spla_no_candidate_cooldown_limit()
        if limit <= 0:
            self._spla_clear_no_candidate_cooldown()
            return
        self._spla_no_candidate_cooldown_remaining = int(limit)
        self._spla_no_candidate_cooldown_n = int(n)
        self.state["spla_collision_preflight_no_candidate_cooldown_remaining"] = int(limit)

    def _spla_consume_no_candidate_cooldown(self, *, n: int) -> bool:
        limit = self._spla_no_candidate_cooldown_limit()
        if limit <= 0:
            self._spla_clear_no_candidate_cooldown()
            return False
        try:
            remaining = int(getattr(self, "_spla_no_candidate_cooldown_remaining", 0) or 0)
        except Exception:
            remaining = 0
        if remaining <= 0:
            self.state["spla_collision_preflight_no_candidate_cooldown_remaining"] = 0
            return False
        last_n = getattr(self, "_spla_no_candidate_cooldown_n", None)
        if last_n is not None and int(last_n) != int(n):
            self._spla_clear_no_candidate_cooldown()
            return False
        remaining_after = max(0, remaining - 1)
        self._spla_no_candidate_cooldown_remaining = int(remaining_after)
        self._spla_no_candidate_cooldown_n = int(n)
        self.state["spla_collision_preflight_no_candidate_cooldown_remaining"] = int(remaining_after)
        return True

    def _spla_hard_schur_decline_cooldown_limit(self) -> int:
        if hasattr(self, "spla_hard_schur_cost_decline_cooldown"):
            try:
                return max(0, int(getattr(self, "spla_hard_schur_cost_decline_cooldown", 0) or 0))
            except Exception:
                return 0
        return self._spla_no_candidate_cooldown_limit()

    def _spla_clear_hard_schur_decline_cooldown(self) -> None:
        self._spla_hard_schur_decline_cooldown_remaining = 0
        self._spla_hard_schur_decline_cooldown_n = None
        self.state["spla_hard_schur_decline_cooldown_remaining"] = 0

    def _spla_arm_hard_schur_decline_cooldown(self, *, n: int, reason: str) -> None:
        if not str(reason).startswith("cost_model_declined:"):
            self._spla_clear_hard_schur_decline_cooldown()
            return
        limit = self._spla_hard_schur_decline_cooldown_limit()
        if limit <= 0:
            self._spla_clear_hard_schur_decline_cooldown()
            return
        self._spla_hard_schur_decline_cooldown_remaining = int(limit)
        self._spla_hard_schur_decline_cooldown_n = int(n)
        self.state["spla_hard_schur_decline_cooldown_remaining"] = int(limit)

    def _spla_consume_hard_schur_decline_cooldown(self, *, n: int) -> bool:
        limit = self._spla_hard_schur_decline_cooldown_limit()
        if limit <= 0:
            self._spla_clear_hard_schur_decline_cooldown()
            return False
        try:
            remaining = int(getattr(self, "_spla_hard_schur_decline_cooldown_remaining", 0) or 0)
        except Exception:
            remaining = 0
        if remaining <= 0:
            self.state["spla_hard_schur_decline_cooldown_remaining"] = 0
            return False
        last_n = getattr(self, "_spla_hard_schur_decline_cooldown_n", None)
        if last_n is not None and int(last_n) != int(n):
            self._spla_clear_hard_schur_decline_cooldown()
            return False
        remaining_after = max(0, remaining - 1)
        self._spla_hard_schur_decline_cooldown_remaining = int(remaining_after)
        self._spla_hard_schur_decline_cooldown_n = int(n)
        self.state["spla_hard_schur_decline_cooldown_remaining"] = int(remaining_after)
        return True

    def _spla_cost_skip_cooldown_limit(self) -> int:
        if hasattr(self, "spla_cost_skip_cooldown"):
            try:
                return max(0, int(getattr(self, "spla_cost_skip_cooldown", 0) or 0))
            except Exception:
                return 0
        return self._spla_no_candidate_cooldown_limit()

    def _spla_clear_cost_skip_cooldown(self) -> None:
        self._spla_cost_skip_cooldown_remaining = 0
        self._spla_cost_skip_cooldown_n = None
        self.state["spla_cost_skip_cooldown_remaining"] = 0

    def _spla_arm_cost_skip_cooldown(self, *, n: int, reason: str) -> None:
        if str(reason) not in {"predicted_setup_too_expensive", "predicted_base_cheaper"}:
            self._spla_clear_cost_skip_cooldown()
            return
        limit = self._spla_cost_skip_cooldown_limit()
        if limit <= 0:
            self._spla_clear_cost_skip_cooldown()
            return
        self._spla_cost_skip_cooldown_remaining = int(limit)
        self._spla_cost_skip_cooldown_n = int(n)
        self.state["spla_cost_skip_cooldown_remaining"] = int(limit)

    def _spla_consume_cost_skip_cooldown(self, *, n: int) -> bool:
        limit = self._spla_cost_skip_cooldown_limit()
        if limit <= 0:
            self._spla_clear_cost_skip_cooldown()
            return False
        try:
            remaining = int(getattr(self, "_spla_cost_skip_cooldown_remaining", 0) or 0)
        except Exception:
            remaining = 0
        if remaining <= 0:
            self.state["spla_cost_skip_cooldown_remaining"] = 0
            return False
        last_n = getattr(self, "_spla_cost_skip_cooldown_n", None)
        if last_n is not None and int(last_n) != int(n):
            self._spla_clear_cost_skip_cooldown()
            return False
        remaining_after = max(0, remaining - 1)
        self._spla_cost_skip_cooldown_remaining = int(remaining_after)
        self._spla_cost_skip_cooldown_n = int(n)
        self.state["spla_cost_skip_cooldown_remaining"] = int(remaining_after)
        return True

    def _spla_exact_block_precheck_should_skip(
        self,
        *,
        n: int,
        provs,
    ) -> tuple[bool, str]:
        """Cheap setup-budget gate before exact segment-block construction."""

        self.state["spla_exact_block_precheck_used"] = True
        self.state["spla_exact_block_precheck_reason"] = None
        self.state["spla_exact_block_precheck_n"] = int(n)
        if not bool(getattr(self, "spla_segment_block_exact_enable", True)):
            self.state["spla_exact_block_precheck_reason"] = "exact_segment_blocks_disabled"
            return False, "exact_segment_blocks_disabled"
        cap = int(getattr(self, "spla_exact_block_max_parameters", 0) or 0)
        if cap > 0 and int(n) > cap:
            reason = f"exact_block_parameter_cap_exceeded:{int(n)}>{cap}"
            self.state["spla_exact_block_precheck_reason"] = reason
            self.state["spla_exact_block_precheck_parameter_cap"] = int(cap)
            return True, reason
        budget = float(getattr(self, "spla_exact_block_setup_ms_budget", 0.0) or 0.0)
        observed = float(self.state.get("spla_exact_block_setup_ms_observed_last", 0.0) or 0.0)
        self.state["spla_exact_block_precheck_setup_ms_budget"] = float(budget)
        self.state["spla_exact_block_precheck_observed_setup_ms"] = float(observed)
        if budget > 0.0 and observed > budget:
            reason = f"exact_block_previous_setup_over_budget:{observed:.3f}>{budget:.3f}"
            self.state["spla_exact_block_precheck_reason"] = reason
            return True, reason
        if not bool(getattr(self, "spla_dense_oracle_enable", True)):
            native_reason = self._spla_native_exact_products_skip_reason(provs)
            self.state["spla_exact_block_precheck_native_unavailable_reason"] = native_reason
            streaming_reason = self._spla_streaming_products_skip_reason(n=int(n), provs=provs)
            self.state["spla_exact_block_precheck_streaming_unavailable_reason"] = streaming_reason
            if native_reason is not None and streaming_reason is not None:
                reason = f"exact_products_unavailable:native={native_reason};streaming={streaming_reason}"
                self.state["spla_exact_block_precheck_reason"] = reason
                return True, reason
        self.state["spla_exact_block_precheck_reason"] = "ok"
        return False, "ok"

    def _spla_reset_hard_schur_state(self) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        defaults = {
            "spla_hard_schur_used": False,
            "spla_hard_schur_selector": str(getattr(self, "spla_hard_schur_selector", "hybrid_trace_rhs") or "hybrid_trace_rhs"),
            "spla_hard_schur_budget": int(getattr(self, "spla_hard_schur_budget", 2048) or 0),
            "spla_hard_schur_hard_parameters": 0,
            "spla_hard_schur_hard_blocks": 0,
            "spla_hard_schur_complement_parameters": 0,
            "spla_hard_schur_requested_budget": int(getattr(self, "spla_hard_schur_budget", 2048) or 0),
            "spla_hard_schur_effective_budget": int(getattr(self, "spla_hard_schur_budget", 2048) or 0),
            "spla_hard_schur_max_hard_fraction": float(
                getattr(self, "spla_hard_schur_max_hard_fraction", 0.75) or 0.0
            ),
            "spla_hard_schur_min_complement_parameters": int(
                getattr(self, "spla_hard_schur_min_complement_parameters", 256) or 0
            ),
            "spla_hard_schur_selected_block_ids": (),
            "spla_hard_schur_selected_block_scores": (),
            "spla_hard_schur_selected_block_sizes": (),
            "spla_hard_schur_schur_matvecs": 0,
            "spla_hard_schur_schur_matvec_columns": 0,
            "spla_hard_schur_full_A_apps": 0,
            "spla_hard_schur_iterations": 0,
            "spla_hard_schur_principal_probe_relerr": float("nan"),
            "spla_hard_schur_condition": float("nan"),
            "spla_hard_schur_condition_diagnostics_enable": bool(
                getattr(self, "spla_hard_schur_condition_diagnostics_enable", False)
            ),
            "spla_hard_schur_product_chunk_cols": int(
                getattr(self, "spla_hard_schur_product_chunk_cols", 16) or 1
            ),
            "spla_hard_route_allow_generic_products": bool(
                getattr(self, "spla_hard_route_allow_generic_products", False)
            ),
            "spla_hard_route_allow_dense_oracle": bool(
                getattr(self, "spla_hard_route_allow_dense_oracle", False)
            ),
            "spla_hard_route_backend_kind": None,
            "spla_hard_route_backend_available": False,
            "spla_hard_route_backend_allowed": False,
            "spla_hard_route_backend_production": False,
            "spla_hard_route_backend_validation": False,
            "spla_hard_route_backend_reason": None,
            "spla_hard_route_backend_product_batches": 0,
            "spla_hard_route_backend_materialized_batches": 0,
            "spla_hard_route_backend_selected_normal_batches": 0,
            "spla_hard_route_backend_normal_matmat_batches": 0,
            "spla_hard_route_backend_jvp_vjp_batches": 0,
            "spla_hard_route_backend_row_count": 0,
            "spla_hard_schur_base_pilot_enable": bool(
                getattr(self, "spla_hard_schur_base_pilot_enable", True)
            ),
            "spla_hard_schur_base_pilot_iters": int(
                getattr(self, "spla_hard_schur_base_pilot_iters", 32) or 0
            ),
            "spla_hard_schur_base_pilot_used": False,
            "spla_hard_schur_base_pilot_converged": False,
            "spla_hard_schur_base_pilot_iterations": 0,
            "spla_hard_schur_base_pilot_estimated_total_iterations": 0,
            "spla_hard_schur_base_pilot_residual_norm": float("nan"),
            "spla_hard_schur_base_pilot_initial_residual_norm": float("nan"),
            "spla_hard_schur_base_pilot_target_norm": float("nan"),
            "spla_hard_schur_base_pilot_ms": 0.0,
            "spla_hard_schur_base_pilot_reason": "",
            "spla_hard_schur_pilot_continuation_used": False,
            "spla_hard_schur_pilot_continuation_iterations": 0,
            "spla_hard_block_enable": bool(getattr(self, "spla_hard_block_enable", True)),
            "spla_hard_block_used": False,
            "spla_hard_block_pilot_used": False,
            "spla_hard_block_pilot_iterations": 0,
            "spla_hard_block_pilot_estimated_total_iterations": 0,
            "spla_hard_block_pilot_residual_norm": float("nan"),
            "spla_hard_block_pilot_ms": 0.0,
            "spla_hard_block_iterations": 0,
            "spla_hard_block_full_relres": float("nan"),
            "spla_hard_block_predicted_ms": float("nan"),
            "spla_hard_block_schur_predicted_ms": float("nan"),
            "spla_hard_block_decision": "not_considered",
            "spla_hard_block_final_certified": False,
            "spla_hard_schur_reduced_maxit": 0,
            "spla_hard_schur_solve_iter_slack": float(
                getattr(self, "spla_hard_schur_solve_iter_slack", 1.5) or 1.0
            ),
            "spla_hard_schur_cost_model_base_pilot_used": False,
            "spla_hard_schur_cost_model_base_pilot_iterations": 0,
            "spla_hard_schur_cost_model_base_pilot_estimated_total_iterations": 0,
            "spla_hard_schur_recursive_relres": float("nan"),
            "spla_hard_schur_true_schur_relres": float("nan"),
            "spla_hard_schur_full_relres": float("nan"),
            "spla_hard_schur_hard_relres": float("nan"),
            "spla_hard_schur_fallback_reason": None,
            "spla_hard_schur_ritz_enable": bool(getattr(self, "spla_hard_schur_ritz_enable", False)),
            "spla_hard_schur_ritz_rank_cap": int(getattr(self, "spla_hard_schur_ritz_rank_cap", 32) or 0),
            "spla_hard_schur_ritz_cost_gate_enable": bool(
                getattr(self, "spla_hard_schur_ritz_cost_gate_enable", True)
            ),
            "spla_hard_schur_ritz_cost_gate_build": False,
            "spla_hard_schur_ritz_cost_gate_reason": None,
            "spla_hard_schur_ritz_min_predicted_schur_iters": int(
                getattr(self, "spla_hard_schur_ritz_min_predicted_schur_iters", 128) or 0
            ),
            "spla_hard_schur_ritz_max_setup_fraction": float(
                getattr(self, "spla_hard_schur_ritz_max_setup_fraction", 0.25) or 0.0
            ),
            "spla_hard_schur_ritz_rank": 0,
            "spla_hard_schur_ritz_candidate_rank": 0,
            "spla_hard_schur_ritz_rank_after_B": 0,
            "spla_hard_schur_ritz_admitted_rank": 0,
            "spla_hard_schur_ritz_theta_min": None,
            "spla_hard_schur_ritz_theta_max": None,
            "spla_hard_schur_ritz_residual_max": None,
            "spla_hard_schur_ritz_reason": None,
            "spla_hard_schur_ritz_schur_matvecs": 0,
            "spla_hard_schur_ritz_schur_matvec_columns": 0,
            "spla_hard_schur_ritz_full_A_apps": 0,
            "spla_hard_schur_sidecar_rank": 0,
            "spla_hard_schur_collision_enable": bool(getattr(self, "spla_collision_enable", True)),
            "spla_hard_schur_collision_candidate_rank_raw": 0,
            "spla_hard_schur_collision_candidate_rank_reduced": 0,
            "spla_hard_schur_collision_rank_after_B": 0,
            "spla_hard_schur_collision_admitted_rank": 0,
            "spla_hard_schur_collision_selected_rank": 0,
            "spla_hard_schur_collision_dropped_inside_hard": 0,
            "spla_hard_schur_collision_projected_from_mixed": 0,
            "spla_hard_schur_collision_same_block_suppressed": 0,
            "spla_hard_schur_collision_theta_min": None,
            "spla_hard_schur_collision_theta_max": None,
            "spla_hard_schur_collision_residual_max": None,
            "spla_hard_schur_collision_reason": None,
            "spla_hard_schur_collision_lifted_rank": 0,
            "spla_hard_schur_recursive_drift_restarts": 0,
            "spla_hard_schur_product_source": None,
            "spla_hard_schur_selection_rhs_source": None,
            "spla_hard_schur_selection_rhs_norm": float("nan"),
            "spla_hard_schur_selection_rhs_A_apps": 0,
            "spla_hard_schur_decline_cooldown_remaining": int(
                getattr(self, "_spla_hard_schur_decline_cooldown_remaining", 0) or 0
            ),
            "spla_hard_schur_cooldown_break_base_iters": int(self._spla_cooldown_break_base_iters()),
            "spla_hard_schur_cooldown_break_last_base_iters": int(self._spla_last_base_pcg_iterations()),
            "spla_hard_schur_cooldown_broken": False,
            "spla_hard_schur_cooldown_break_reason": None,
            "spla_hard_schur_cache_reuse_enabled": False,
            "spla_hard_schur_cache_key": None,
            "spla_hard_schur_cache_previous_key": None,
            "spla_hard_schur_cache_status": "not_built",
            "spla_hard_schur_cache_invalidated": False,
            "spla_hard_schur_cache_invalidation_reason": None,
            "spla_hard_schur_cache_linearization_token": None,
            "spla_hard_schur_cache_selection_hit": False,
            "spla_hard_schur_cache_principal_hit": False,
            "spla_hard_schur_cache_hits": 0,
            "spla_hard_schur_cache_misses": 0,
            "spla_hard_schur_cache_invalidations": 0,
            "spla_hard_schur_cache_hits_total": int(getattr(self, "_spla_hard_schur_cache_hits_total", 0) or 0),
            "spla_hard_schur_cache_misses_total": int(getattr(self, "_spla_hard_schur_cache_misses_total", 0) or 0),
            "spla_hard_schur_cache_invalidations_total": int(getattr(self, "_spla_hard_schur_cache_invalidations_total", 0) or 0),
            "spla_hard_schur_principal_assembly_count": 0,
            "spla_hard_schur_principal_reuse_count": 0,
            "spla_hard_schur_principal_assembly_source": None,
            "spla_hard_schur_principal_assembly_columns": 0,
            "spla_hard_schur_principal_assembly_batches": 0,
            "spla_hard_schur_principal_column_equivalent_products": 0.0,
            "spla_hard_schur_selected_normal_ms_per_column": float("nan"),
            "spla_hard_schur_selected_normal_ms_per_column_ema": float(
                getattr(self, "_spla_hard_schur_selected_normal_ms_per_column_ema", float("nan"))
            ),
            "spla_hard_schur_damping_refactor_count": 0,
            "spla_hard_schur_undamped_principal_cached": False,
            "spla_hard_schur_undamped_principal_shape": (),
            "spla_hard_schur_cost_model_enabled": bool(
                getattr(self, "spla_hard_schur_cost_model_enable", True)
            ),
            "spla_hard_schur_cost_model_force": bool(
                getattr(self, "spla_hard_schur_cost_force", False)
                or getattr(self, "spla_cost_force", False)
            ),
            "spla_hard_schur_cost_model_build": None,
            "spla_hard_schur_cost_model_reason": None,
            "spla_hard_schur_cost_model_base_kind": None,
            "spla_hard_schur_cost_model_T_base_ms": float("nan"),
            "spla_hard_schur_cost_model_T_hard_schur_ms": float("nan"),
            "spla_hard_schur_cost_model_T_base_total_ms": float("nan"),
            "spla_hard_schur_cost_model_T_hard_schur_total_ms": float("nan"),
            "spla_hard_schur_cost_model_sunk_base_setup_ms": float("nan"),
            "spla_hard_schur_cost_model_base_iters": 0,
            "spla_hard_schur_cost_model_base_history_iters": int(self._spla_last_base_pcg_iterations()),
            "spla_hard_schur_cost_model_min_base_iters": int(
                getattr(self, "spla_hard_schur_min_base_pcg_iters", 64) or 0
            ),
            "spla_hard_schur_cost_model_schur_iters": 0,
            "spla_hard_schur_cost_model_schur_history_iters": int(self._spla_last_schur_pcg_iterations()),
            "spla_hard_schur_cost_model_schur_iter_forecast_conservative": False,
            "spla_hard_schur_cost_model_hysteresis": float("nan"),
            "spla_hard_schur_cost_model_min_savings_ms": float("nan"),
            "spla_hard_schur_cost_model_assembly_ms": float("nan"),
            "spla_hard_schur_cost_model_assembly_floor_ms": float("nan"),
            "spla_hard_schur_cost_model_assembly_floor_used": False,
            "spla_hard_schur_cost_model_assembly_source": None,
            "spla_hard_schur_cost_model_damping_refactor_ms": float("nan"),
            "spla_hard_schur_cost_model_factor_ms": float("nan"),
            "spla_hard_schur_cost_model_complement_precond_ms": float("nan"),
            "spla_hard_schur_cost_model_complement_apply_ms": float("nan"),
            "spla_hard_schur_cost_model_rhs_reduction_ms": float("nan"),
            "spla_hard_schur_cost_model_ritz_setup_ms": float("nan"),
            "spla_hard_schur_cost_model_ritz_setup_raw_ms": float("nan"),
            "spla_hard_schur_cost_model_ritz_cols_est": 0,
            "spla_hard_schur_cost_model_schur_matvec_ms": float("nan"),
            "spla_hard_schur_cost_model_hard_solve_ms": float("nan"),
            "spla_hard_schur_cost_model_reconstruction_ms": float("nan"),
            "spla_hard_schur_cost_model_full_residual_ms": float("nan"),
            "spla_hard_schur_cost_model_validation_ms": float("nan"),
            "spla_hard_schur_cost_model_used_history": False,
        }
        state.update(defaults)

    def _spla_hard_schur_fail(self, reason: str) -> None:
        self.state["spla_hard_schur_used"] = False
        self.state["spla_hard_schur_fallback_reason"] = str(reason)

    def _spla_hard_schur_unsupported_reason(self, *, provs) -> Optional[str]:
        if self._distributed_reduce_enabled():
            return "distributed_hard_schur_unsupported"
        residual_modules = list(getattr(self, "residual_modules", []) or [])
        if not residual_modules:
            return "no_residual_modules"
        provider_ids = {id(pr) for pr in provs or []}
        if not provider_ids:
            return "no_segmented_providers"
        for i, rm in enumerate(residual_modules):
            providers = [
                pr for pr in (getattr(rm, "providers", None) or ([getattr(rm, "adaptor", None)] if hasattr(rm, "adaptor") else []))
                if pr is not None
            ]
            if len(providers) != 1:
                return f"multi_provider_residual_module_unsupported:{type(rm).__name__}:{i}"
            pr = providers[0]
            if id(pr) not in provider_ids:
                return f"residual_provider_not_in_spla_cache:{type(pr).__name__}:{i}"
            if not (callable(getattr(pr, "jvp", None)) and callable(getattr(pr, "vjp", None))):
                return f"provider_lacks_jvp_vjp:{type(pr).__name__}:{i}"
        return None

    def _spla_hard_schur_product_context(self, *, n: int, dtype, device):
        old_dense_oracle = getattr(self, "spla_dense_oracle_enable", True)
        try:
            setattr(self, "spla_dense_oracle_enable", False)
            return self._spla_streaming_product_context(
                n=int(n),
                dtype=dtype,
                device=device,
                enforce_row_cap=False,
            )
        finally:
            setattr(self, "spla_dense_oracle_enable", old_dense_oracle)

    def _spla_hard_route_backend_summary(self, product_ctx) -> dict[str, object]:
        batches = tuple(getattr(product_ctx, "batches", ()) or ())
        product_batches = tuple(getattr(product_ctx, "product_batches", ()) or ())
        dense_rows = getattr(product_ctx, "dense_rows", None)
        dense_oracle = bool(getattr(product_ctx, "dense_oracle", False)) or torch.is_tensor(dense_rows)
        selected_count = int(
            sum(1 for batch in product_batches if callable(getattr(batch, "apply_selected_normal", None)))
        )
        normal_count = int(sum(1 for batch in product_batches if callable(getattr(batch, "apply_normal", None))))
        product_count = int(len(product_batches))
        materialized_count = int(len(batches))
        jvp_count = int(product_count)
        row_count = int(getattr(product_ctx, "row_count", 0) or 0)
        if dense_oracle:
            kind = "dense_oracle"
            available = True
            production = False
            validation = True
            reason = "dense_oracle_requires_opt_in"
        elif product_count > 0 and materialized_count == 0 and selected_count == product_count:
            kind = "provider_selected_normal"
            available = True
            production = True
            validation = False
            reason = "production_selected_normal"
        elif product_count > 0 and selected_count > 0:
            kind = "mixed_selected_normal"
            available = True
            production = False
            validation = True
            reason = "mixed_selected_normal_requires_generic_opt_in"
        elif product_count > 0 and materialized_count > 0:
            kind = "mixed_product_rows"
            available = True
            production = False
            validation = True
            reason = "mixed_product_rows_require_generic_opt_in"
        elif product_count > 0 and normal_count == product_count:
            kind = "provider_normal_matmat"
            available = True
            production = False
            validation = True
            reason = "generic_normal_matmat_requires_opt_in"
        elif product_count > 0:
            kind = "provider_jvp_vjp"
            available = True
            production = False
            validation = True
            reason = "generic_jvp_vjp_requires_opt_in"
        elif materialized_count > 0:
            kind = "streamed_weighted_residual_rows"
            available = True
            production = False
            validation = True
            reason = "materialized_rows_require_generic_opt_in"
        else:
            kind = "unavailable"
            available = False
            production = False
            validation = False
            reason = "no_weighted_products"

        allow_generic = bool(getattr(self, "spla_hard_route_allow_generic_products", False))
        allow_dense = bool(getattr(self, "spla_hard_route_allow_dense_oracle", False))
        if production:
            allowed = True
            allowed_reason = "production_selected_normal"
        elif kind == "dense_oracle":
            allowed = bool(allow_dense)
            allowed_reason = "dense_oracle_opt_in" if allowed else "dense_oracle_disabled_for_hard_route"
        elif kind in {
            "mixed_selected_normal",
            "mixed_product_rows",
            "provider_normal_matmat",
            "provider_jvp_vjp",
            "streamed_weighted_residual_rows",
        }:
            allowed = bool(allow_generic)
            allowed_reason = "generic_products_opt_in" if allowed else "generic_products_disabled_for_hard_route"
        else:
            allowed = False
            allowed_reason = str(reason)

        return {
            "kind": str(kind),
            "available": bool(available),
            "allowed": bool(allowed),
            "production": bool(production),
            "validation": bool(validation),
            "reason": str(allowed_reason),
            "source": str(getattr(product_ctx, "source", "")),
            "row_count": int(row_count),
            "product_batches": int(product_count),
            "materialized_batches": int(materialized_count),
            "selected_normal_batches": int(selected_count),
            "normal_matmat_batches": int(normal_count),
            "jvp_vjp_batches": int(jvp_count),
            "allow_generic_products": bool(allow_generic),
            "allow_dense_oracle": bool(allow_dense),
        }

    def _spla_record_hard_route_backend_summary(self, summary: Mapping[str, object]) -> None:
        self.state["spla_hard_route_backend_kind"] = str(summary.get("kind", "unavailable"))
        self.state["spla_hard_route_backend_available"] = bool(summary.get("available", False))
        self.state["spla_hard_route_backend_allowed"] = bool(summary.get("allowed", False))
        self.state["spla_hard_route_backend_production"] = bool(summary.get("production", False))
        self.state["spla_hard_route_backend_validation"] = bool(summary.get("validation", False))
        self.state["spla_hard_route_backend_reason"] = str(summary.get("reason", ""))
        self.state["spla_hard_route_backend_product_batches"] = int(summary.get("product_batches", 0) or 0)
        self.state["spla_hard_route_backend_materialized_batches"] = int(
            summary.get("materialized_batches", 0) or 0
        )
        self.state["spla_hard_route_backend_selected_normal_batches"] = int(
            summary.get("selected_normal_batches", 0) or 0
        )
        self.state["spla_hard_route_backend_normal_matmat_batches"] = int(
            summary.get("normal_matmat_batches", 0) or 0
        )
        self.state["spla_hard_route_backend_jvp_vjp_batches"] = int(summary.get("jvp_vjp_batches", 0) or 0)
        self.state["spla_hard_route_backend_row_count"] = int(summary.get("row_count", 0) or 0)
        self.state["spla_hard_route_allow_generic_products"] = bool(
            summary.get("allow_generic_products", False)
        )
        self.state["spla_hard_route_allow_dense_oracle"] = bool(summary.get("allow_dense_oracle", False))

    def _spla_hard_route_column_equivalent_products(
        self,
        *,
        backend_kind: str,
        source: str,
        hard_parameters: int,
        selected_normal_batches: int,
        product_batches: int,
        materialized_batches: int,
    ) -> float:
        h = max(0, int(hard_parameters))
        kind = str(backend_kind or "")
        src = str(source or "")
        if src == "provider_selected_normal" or kind == "provider_selected_normal":
            return float(max(1, int(selected_normal_batches)) if h > 0 else 0)
        if src in {"provider_normal_product", "provider_jz_products"} or kind in {
            "provider_normal_matmat",
            "provider_jvp_vjp",
            "mixed_selected_normal",
            "mixed_product_rows",
        }:
            return float(h * max(1, int(product_batches)))
        if src in {"streamed_weighted_residual_rows", "dense_weighted_residual_rows"} or kind in {
            "streamed_weighted_residual_rows",
            "dense_oracle",
        }:
            return float(h * max(1, int(materialized_batches)))
        return 0.0

    def _spla_update_selected_normal_assembly_history(self, *, elapsed_ms: float, hard_parameters: int) -> None:
        h = max(1, int(hard_parameters))
        try:
            value = float(elapsed_ms) / float(h)
        except Exception:
            return
        if not math.isfinite(value) or value <= 0.0:
            return
        alpha = self._spla_hard_schur_cost_float("spla_hard_schur_cost_history_weight", 0.35)
        alpha = max(0.0, min(1.0, float(alpha)))
        old = getattr(self, "_spla_hard_schur_selected_normal_ms_per_column_ema", None)
        try:
            old_f = float(old)
        except Exception:
            old_f = float("nan")
        if math.isfinite(old_f) and old_f > 0.0 and alpha > 0.0:
            new_f = (1.0 - alpha) * old_f + alpha * value
        else:
            new_f = value
        setattr(self, "_spla_hard_schur_selected_normal_ms_per_column_ema", float(new_f))
        self.state["spla_hard_schur_selected_normal_ms_per_column"] = float(value)
        self.state["spla_hard_schur_selected_normal_ms_per_column_ema"] = float(new_f)

    def _spla_hard_schur_product_signature(self, product_ctx) -> tuple[object, ...]:
        def tensor_meta(value: object) -> object:
            if not torch.is_tensor(value):
                return None
            T = value.detach()
            return (tuple(int(v) for v in T.shape), str(T.dtype), str(T.device))

        batches = tuple(getattr(product_ctx, "batches", ()) or ())
        product_batches = tuple(getattr(product_ctx, "product_batches", ()) or ())
        batch_sig = tuple(
            (
                int(getattr(batch, "row_count", 0) or 0),
                tensor_meta(getattr(batch, "local_jacobian", None)),
                self._spla_tensor_digest(getattr(batch, "solve_cols", None), exact=True),
                self._spla_tensor_digest(getattr(batch, "col_scale", None), exact=True),
                repr(getattr(batch, "metadata", {}) or {}),
            )
            for batch in batches
        )
        product_batch_sig = tuple(
            (
                int(getattr(batch, "row_count", 0) or 0),
                self._spla_tensor_digest(getattr(batch, "solve_cols", None), exact=True),
                self._spla_tensor_digest(getattr(batch, "col_scale", None), exact=True),
                repr(getattr(batch, "metadata", {}) or {}),
            )
            for batch in product_batches
        )
        return (
            str(getattr(product_ctx, "source", "")),
            str(getattr(product_ctx, "weight_space", "")),
            bool(getattr(product_ctx, "rows_are_sqrt_weighted", True)),
            bool(getattr(product_ctx, "dense_oracle", False)),
            int(getattr(product_ctx, "row_count", 0) or 0),
            tensor_meta(getattr(product_ctx, "dense_rows", None)),
            tensor_meta(getattr(product_ctx, "prior_matrix", None)),
            self._spla_tensor_digest(getattr(product_ctx, "damping_diag", None), exact=True),
            batch_sig,
            product_batch_sig,
        )

    def _spla_hard_schur_block_signature(self, blocks: Sequence[SPLAParameterBlock]) -> tuple[object, ...]:
        return tuple(
            (
                repr(getattr(block, "identity", None)),
                self._spla_tensor_digest(getattr(block, "indices", None), exact=True),
                int(getattr(block, "indices", torch.empty(0)).numel()),
            )
            for block in blocks
        )

    def _spla_hard_schur_linearization_token(
        self,
        *,
        product_ctx,
        n: int,
    ) -> tuple[object, ...]:
        amap = self._spla_current_solve_amap(int(n), getattr(product_ctx, "device", None))
        state = getattr(self, "state", {})
        return (
            int(state.get("spla_linearization_epoch", state.get("naccept", 0)) or 0),
            int(state.get("naccept", 0) or 0),
            self._spla_tensor_digest(amap, exact=True),
            self._spla_tensor_digest(getattr(self, "_last_S_diag", None), exact=True),
        )

    def _spla_hard_schur_selection_cache_key(
        self,
        *,
        product_ctx,
        blocks: Sequence[SPLAParameterBlock],
        selection_rhs: Tensor,
        n: int,
    ) -> tuple[str, str]:
        linearization_token = self._spla_hard_schur_linearization_token(product_ctx=product_ctx, n=int(n))
        payload = (
            "hard_schur_selection_cache_v1",
            int(n),
            str(getattr(product_ctx, "dtype", None)),
            str(getattr(product_ctx, "device", None)),
            int(getattr(self, "total_parameters", int(n)) or int(n)),
            str(getattr(self, "spla_hard_schur_selector", "hybrid_trace_rhs") or "hybrid_trace_rhs"),
            int(getattr(self, "spla_hard_schur_budget", 2048) or 0),
            float(getattr(self, "spla_hard_schur_max_hard_fraction", 0.75) or 0.0),
            int(getattr(self, "spla_hard_schur_min_complement_parameters", 256) or 0),
            self._spla_tensor_digest(selection_rhs, exact=True),
            linearization_token,
            self._spla_hard_schur_product_signature(product_ctx),
            self._spla_hard_schur_block_signature(blocks),
        )
        key = hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=16).hexdigest()
        token = hashlib.blake2b(repr(linearization_token).encode("utf-8"), digest_size=12).hexdigest()
        return key, token

    def _spla_hard_schur_cache_key(
        self,
        *,
        product_ctx,
        blocks: Sequence[SPLAParameterBlock],
        selection,
        n: int,
    ) -> tuple[str, str]:
        linearization_token = self._spla_hard_schur_linearization_token(product_ctx=product_ctx, n=int(n))
        payload = (
            "hard_schur_principal_cache_v2",
            int(n),
            str(getattr(product_ctx, "dtype", None)),
            str(getattr(product_ctx, "device", None)),
            int(getattr(self, "total_parameters", int(n)) or int(n)),
            str(getattr(self, "spla_hard_schur_selector", "hybrid_trace_rhs") or "hybrid_trace_rhs"),
            int(getattr(self, "spla_hard_schur_budget", 2048) or 0),
            float(getattr(self, "spla_hard_schur_max_hard_fraction", 0.75) or 0.0),
            int(getattr(self, "spla_hard_schur_min_complement_parameters", 256) or 0),
            tuple(int(i) for i in getattr(selection, "selected_block_indices", ()) or ()),
            tuple(str(v) for v in getattr(selection, "selected_block_ids", ()) or ()),
            tuple(int(v) for v in getattr(selection, "selected_block_sizes", ()) or ()),
            self._spla_tensor_digest(getattr(selection, "hard_indices", None), exact=True),
            self._spla_tensor_digest(getattr(selection, "complement_indices", None), exact=True),
            linearization_token,
            self._spla_hard_schur_product_signature(product_ctx),
            self._spla_hard_schur_block_signature(blocks),
        )
        key = hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=16).hexdigest()
        token = hashlib.blake2b(repr(linearization_token).encode("utf-8"), digest_size=12).hexdigest()
        return key, token

    def _spla_hard_schur_clone_selection(self, selection: HardSchurSelection, *, device) -> HardSchurSelection:
        return HardSchurSelection(
            hard_indices=selection.hard_indices.to(device=device, dtype=torch.long).detach().clone().contiguous(),
            complement_indices=selection.complement_indices.to(device=device, dtype=torch.long).detach().clone().contiguous(),
            selected_block_indices=tuple(int(v) for v in selection.selected_block_indices),
            complement_block_indices=tuple(int(v) for v in selection.complement_block_indices),
            selected_block_ids=tuple(str(v) for v in selection.selected_block_ids),
            selected_block_scores=tuple(float(v) for v in selection.selected_block_scores),
            selected_block_sizes=tuple(int(v) for v in selection.selected_block_sizes),
            selector=str(selection.selector),
            budget=int(selection.budget),
            reason=selection.reason,
        )

    def _spla_hard_schur_record_cache_event(
        self,
        *,
        key: str,
        linearization_token: str,
        status: str,
        invalidated: bool,
        invalidation_reason: Optional[str],
        selection_hit: bool,
        principal_hit: bool,
    ) -> None:
        prev = getattr(self, "_spla_hard_schur_last_cache_key", None)
        self.state["spla_hard_schur_cache_reuse_enabled"] = True
        self.state["spla_hard_schur_cache_key"] = str(key)
        self.state["spla_hard_schur_cache_previous_key"] = prev
        self.state["spla_hard_schur_cache_linearization_token"] = str(linearization_token)
        self.state["spla_hard_schur_cache_status"] = str(status)
        self.state["spla_hard_schur_cache_invalidated"] = bool(invalidated)
        self.state["spla_hard_schur_cache_invalidation_reason"] = invalidation_reason
        self.state["spla_hard_schur_cache_selection_hit"] = bool(selection_hit)
        self.state["spla_hard_schur_cache_principal_hit"] = bool(principal_hit)
        if principal_hit:
            self._spla_hard_schur_cache_hits_total = int(getattr(self, "_spla_hard_schur_cache_hits_total", 0) or 0) + 1
            self.state["spla_hard_schur_cache_hits"] = 1
            self.state["spla_hard_schur_cache_hits_total"] = int(self._spla_hard_schur_cache_hits_total)
        else:
            self._spla_hard_schur_cache_misses_total = int(getattr(self, "_spla_hard_schur_cache_misses_total", 0) or 0) + 1
            self.state["spla_hard_schur_cache_misses"] = 1
            self.state["spla_hard_schur_cache_misses_total"] = int(self._spla_hard_schur_cache_misses_total)
        if invalidated:
            self._spla_hard_schur_cache_invalidations_total = (
                int(getattr(self, "_spla_hard_schur_cache_invalidations_total", 0) or 0) + 1
            )
            self.state["spla_hard_schur_cache_invalidations"] = 1
            self.state["spla_hard_schur_cache_invalidations_total"] = int(
                self._spla_hard_schur_cache_invalidations_total
            )
        self._spla_hard_schur_last_cache_key = str(key)

    def _spla_hard_schur_cost_float(self, name: str, default: float) -> float:
        try:
            value = float(getattr(self, name, default) or 0.0)
        except Exception:
            value = float(default)
        if not math.isfinite(value) or value < 0.0:
            return float(default)
        return float(value)

    def _spla_hard_schur_cost_component(
        self,
        key: str,
        cfg_name: str,
        default: float,
    ) -> tuple[float, bool]:
        hist = getattr(self, f"_spla_hard_schur_cost_{key}_ema", None)
        try:
            hist_f = float(hist)
        except Exception:
            hist_f = 0.0
        if math.isfinite(hist_f) and hist_f > 0.0:
            return hist_f, True
        cfg = self._spla_hard_schur_cost_float(cfg_name, 0.0)
        if cfg > 0.0:
            return cfg, False
        return max(0.0, float(default)), False

    def _spla_hard_schur_cost_decision(
        self,
        *,
        n: int,
        selection: HardSchurSelection,
        principal_hit: bool,
        maxit_eff: int,
        base_precond_available: bool,
        validation_probes: int,
        product_backend: Optional[Mapping[str, object]] = None,
    ) -> tuple[bool, dict[str, object]]:
        global_enabled = bool(getattr(self, "spla_cost_model_enable", True))
        enabled = global_enabled and bool(getattr(self, "spla_hard_schur_cost_model_enable", True))
        force = bool(getattr(self, "spla_hard_schur_cost_force", False) or getattr(self, "spla_cost_force", False))
        h = max(0, int(getattr(selection, "hard_indices", torch.empty(0)).numel()))
        c = max(0, int(getattr(selection, "complement_indices", torch.empty(0)).numel()))
        maxit_i = max(1, int(maxit_eff))
        details: dict[str, object] = {
            "enabled": bool(enabled),
            "force": bool(force),
            "hard_parameters": int(h),
            "complement_parameters": int(c),
            "principal_hit": bool(principal_hit),
        }
        self.state["spla_localization_score"] = float(1.0 - (float(h) / max(1.0, float(n))))
        self.state["spla_hard_route_predicted_build_cost"] = float("nan")
        self.state["spla_hard_route_predicted_remaining_cost"] = float("nan")
        if force:
            details.update({"build": True, "reason": "forced"})
            self.state["spla_hard_schur_cost_model_build"] = True
            self.state["spla_hard_schur_cost_model_reason"] = "forced"
            return True, details
        if not enabled:
            details.update({"build": True, "reason": "disabled"})
            self.state["spla_hard_schur_cost_model_build"] = True
            self.state["spla_hard_schur_cost_model_reason"] = "disabled"
            return True, details
        if h <= 0 or c <= 0:
            details.update({"build": False, "reason": "empty_hard_or_complement"})
            self.state["spla_hard_schur_cost_model_build"] = False
            self.state["spla_hard_schur_cost_model_reason"] = "empty_hard_or_complement"
            return False, details

        C_A = self._spla_hard_schur_cost_float("spla_cost_CA_ms", 1.0)
        C_B = self._spla_hard_schur_cost_float("spla_cost_CB_ms", 0.2) if bool(base_precond_available) else 0.0
        hard_solve_cfg = self._spla_hard_schur_cost_float("spla_hard_schur_cost_hard_solve_ms", 0.0)

        base_override = int(getattr(self, "spla_hard_schur_cost_base_iters", 0) or 0)
        if base_override <= 0:
            base_override = int(getattr(self, "spla_cost_base_iters", 0) or 0)
        base_hist = int(self._spla_last_base_pcg_iterations())
        pilot_est = int(self.state.get("spla_hard_schur_base_pilot_estimated_total_iterations", 0) or 0)
        pilot_iters = int(self.state.get("spla_hard_schur_base_pilot_iterations", 0) or 0)
        pilot_used = bool(self.state.get("spla_hard_schur_base_pilot_used", False)) and pilot_est > 0
        min_base_iters = max(0, int(getattr(self, "spla_hard_schur_min_base_pcg_iters", 64) or 0))
        if base_override <= 0 and base_hist <= 0 and not bool(pilot_used):
            details.update(
                {
                    "build": False,
                    "reason": "missing_base_pcg_history",
                    "base_iters": 0,
                    "base_history_iters": 0,
                    "min_base_iters": int(min_base_iters),
                }
            )
            self.state["spla_hard_schur_cost_model_build"] = False
            self.state["spla_hard_schur_cost_model_reason"] = "missing_base_pcg_history"
            self.state["spla_hard_schur_cost_model_base_iters"] = 0
            self.state["spla_hard_schur_cost_model_base_history_iters"] = 0
            self.state["spla_hard_schur_cost_model_min_base_iters"] = int(min_base_iters)
            return False, details
        if base_override > 0:
            base_iters = max(1, min(maxit_i, int(base_override)))
        elif pilot_used:
            base_iters = max(1, min(maxit_i, int(pilot_est)))
        else:
            base_iters = base_hist if base_hist > 0 else maxit_i
            base_iters = max(1, min(maxit_i, int(base_iters)))
        if base_override <= 0 and min_base_iters > 0 and int(base_iters) < int(min_base_iters):
            details.update(
                {
                    "build": False,
                    "reason": "insufficient_base_pcg_iterations",
                    "base_iters": int(base_iters),
                    "base_history_iters": int(base_hist),
                    "min_base_iters": int(min_base_iters),
                }
            )
            self.state["spla_hard_schur_cost_model_build"] = False
            self.state["spla_hard_schur_cost_model_reason"] = "insufficient_base_pcg_iterations"
            self.state["spla_hard_schur_cost_model_base_iters"] = int(base_iters)
            self.state["spla_hard_schur_cost_model_base_history_iters"] = int(base_hist)
            self.state["spla_hard_schur_cost_model_min_base_iters"] = int(min_base_iters)
            return False, details

        schur_override = int(getattr(self, "spla_hard_schur_cost_schur_iters", 0) or 0)
        if schur_override > 0:
            schur_iters = max(1, min(maxit_i, int(schur_override)))
        else:
            frac = self._spla_hard_schur_cost_float("spla_hard_schur_cost_schur_iter_fraction", 0.30)
            frac = max(0.05, min(1.0, frac))
            schur_iters = max(1, min(maxit_i, int(math.ceil(float(base_iters) * frac))))

        backend_kind = str((product_backend or {}).get("kind", self.state.get("spla_hard_route_backend_kind", "")) or "")
        assembly_ms, assembly_hist = self._spla_hard_schur_cost_component(
            "assembly", "spla_hard_schur_cost_assembly_ms", 0.0
        )
        assembly_floor_ms = 0.0
        assembly_floor_used = False
        assembly_source = "history" if bool(assembly_hist) else ("configured" if assembly_ms > 0.0 else "none")
        if bool(principal_hit):
            assembly_ms = 0.0
            assembly_source = "cached_principal"
        elif backend_kind == "provider_selected_normal":
            hist = getattr(self, "_spla_hard_schur_selected_normal_ms_per_column_ema", None)
            try:
                hist_per_col = float(hist)
            except Exception:
                hist_per_col = 0.0
            if math.isfinite(hist_per_col) and hist_per_col > 0.0:
                assembly_ms = float(hist_per_col) * float(h)
                assembly_hist = True
                assembly_source = "selected_normal_throughput"
            elif not bool(assembly_hist) and assembly_ms <= 0.0:
                assembly_floor_ms = float(h) * float(C_A)
                assembly_ms = max(float(assembly_ms), float(assembly_floor_ms))
                assembly_floor_used = True
                assembly_source = "selected_normal_floor"
        elif not bool(assembly_hist) and assembly_ms <= 0.0:
            # Building A_HH,0 streams one product column per selected hard
            # coordinate. Treating the first build as free made the controller
            # accept large hard sets blindly before any timing history existed.
            assembly_floor_ms = float(h) * float(C_A)
            assembly_ms = max(float(assembly_ms), float(assembly_floor_ms))
            assembly_floor_used = True
            assembly_source = "column_product_floor"
        damping_ms, damping_hist = self._spla_hard_schur_cost_component(
            "damping_refactor", "spla_hard_schur_cost_damping_refactor_ms", 0.0
        )
        factor_ms, factor_hist = self._spla_hard_schur_cost_component(
            "factor", "spla_hard_schur_cost_factor_ms", 0.0
        )
        comp_setup_ms, comp_hist = self._spla_hard_schur_cost_component(
            "complement_precond", "spla_hard_schur_cost_complement_precond_ms", 0.0
        )
        comp_apply_ms = self._spla_hard_schur_cost_float("spla_hard_schur_cost_complement_apply_ms", C_B)
        rhs_ms, rhs_hist = self._spla_hard_schur_cost_component(
            "rhs_reduction", "spla_hard_schur_cost_rhs_reduction_ms", C_A
        )
        schur_mv_ms, schur_mv_hist = self._spla_hard_schur_cost_component(
            "schur_matvec", "spla_hard_schur_cost_schur_matvec_ms", 2.0 * C_A + hard_solve_cfg + comp_apply_ms
        )
        schur_hist_iters = int(self._spla_last_schur_pcg_iterations())
        schur_iter_forecast_conservative = False
        if schur_override <= 0 and not bool(schur_mv_hist) and schur_hist_iters <= 0 and not bool(pilot_used):
            # Without either observed reduced-Schur timing or observed reduced
            # iterations, the nominal fraction is only a hope.  Price the
            # first non-forced launch as no better than full-space PCG; a user
            # can still override/force algebra canaries explicitly.
            schur_iters = max(int(schur_iters), int(base_iters))
            schur_iter_forecast_conservative = True
        recon_ms, recon_hist = self._spla_hard_schur_cost_component(
            "reconstruction", "spla_hard_schur_cost_reconstruction_ms", 0.0
        )
        full_resid_ms, full_resid_hist = self._spla_hard_schur_cost_component(
            "full_residual", "spla_hard_schur_cost_full_residual_ms", C_A
        )
        ritz_setup_ms, ritz_hist = self._spla_hard_schur_cost_component(
            "ritz_setup", "spla_hard_schur_cost_ritz_setup_ms", 0.0
        )
        ritz_cols_est = 0
        ritz_requested = bool(getattr(self, "spla_hard_schur_ritz_enable", False))
        ritz_gate_enabled = bool(getattr(self, "spla_hard_schur_ritz_cost_gate_enable", True))
        ritz_gate_build = bool(ritz_requested)
        ritz_gate_reason = "disabled" if not ritz_requested else "requested"
        ritz_setup_raw_ms = float(ritz_setup_ms)
        if ritz_requested:
            ritz_cap = max(0, int(getattr(self, "spla_hard_schur_ritz_rank_cap", 0) or 0))
            if ritz_cap > 0 and c > 0:
                dense_nmax = max(0, int(getattr(self, "spla_generic_ritz_dense_nmax", 128) or 0))
                if dense_nmax > 0 and c <= dense_nmax:
                    ritz_cols_est = int(c)
                else:
                    oversample = max(0, int(getattr(self, "spla_generic_ritz_oversample", 8) or 0))
                    krylov_dim = max(1, int(getattr(self, "spla_generic_ritz_krylov_dim", 64) or 64))
                    ritz_cols_est = min(int(c), max(krylov_dim, ritz_cap + oversample, ritz_cap))
                if not bool(ritz_hist) and ritz_setup_ms <= 0.0:
                    # The reduced sidecar forms Schur products for a trial
                    # space; price this conservatively before history exists.
                    ritz_setup_ms = float(ritz_cols_est) * float(schur_mv_ms)
                ritz_setup_raw_ms = float(ritz_setup_ms)
                if ritz_gate_enabled:
                    min_ritz_iters = max(
                        0,
                        int(getattr(self, "spla_hard_schur_ritz_min_predicted_schur_iters", 128) or 0),
                    )
                    max_setup_fraction = self._spla_hard_schur_cost_float(
                        "spla_hard_schur_ritz_max_setup_fraction",
                        0.25,
                    )
                    reduced_work_ms = float(schur_iters) * float(schur_mv_ms)
                    setup_limit_ms = (
                        float("inf")
                        if max_setup_fraction <= 0.0
                        else float(max_setup_fraction) * max(float(reduced_work_ms), 0.0)
                    )
                    if int(schur_iters) < int(min_ritz_iters):
                        ritz_gate_build = False
                        ritz_gate_reason = "predicted_schur_iters_too_small"
                    elif float(ritz_setup_ms) > float(setup_limit_ms):
                        ritz_gate_build = False
                        ritz_gate_reason = "predicted_setup_too_expensive"
                    else:
                        ritz_gate_build = True
                        ritz_gate_reason = "predicted_affordable"
                else:
                    ritz_gate_build = True
                    ritz_gate_reason = "gate_disabled"
            else:
                ritz_gate_build = False
                ritz_gate_reason = "rank_cap_zero_or_empty_complement"
        if not bool(ritz_gate_build):
            ritz_setup_ms = 0.0
        validation_ms = max(0, int(validation_probes)) * C_A
        sunk_base_setup_ms = 0.0
        try:
            sunk_base_setup_ms = float(self.state.get("spla_base_precond_setup_ms_last", 0.0) or 0.0)
        except Exception:
            sunk_base_setup_ms = 0.0
        if not math.isfinite(sunk_base_setup_ms) or sunk_base_setup_ms < 0.0:
            sunk_base_setup_ms = 0.0

        T_base = float(base_iters) * (C_A + C_B)
        T_hard = (
            assembly_ms
            + damping_ms
            + factor_ms
            + comp_setup_ms
            + rhs_ms
            + ritz_setup_ms
            + validation_ms
            + float(schur_iters) * schur_mv_ms
            + recon_ms
            + full_resid_ms
        )
        T_hard_build = (
            assembly_ms
            + damping_ms
            + factor_ms
            + comp_setup_ms
            + rhs_ms
            + ritz_setup_ms
            + validation_ms
            + recon_ms
            + full_resid_ms
        )
        hysteresis = self._spla_hard_schur_cost_float(
            "spla_hard_schur_cost_hysteresis",
            self._spla_hard_schur_cost_float("spla_cost_hysteresis", 0.20),
        )
        min_savings = self._spla_hard_schur_cost_float(
            "spla_hard_schur_cost_min_savings_ms",
            self._spla_hard_schur_cost_float("spla_cost_min_savings_ms", 0.0),
        )
        build = bool(T_hard * (1.0 + hysteresis) + min_savings <= T_base)
        reason = "predicted_speedup" if build else "predicted_base_cheaper"
        base_kind = self._spla_record_active_base_kind()
        used_history = any(
            (
                assembly_hist,
                damping_hist,
                factor_hist,
                comp_hist,
                rhs_hist,
                schur_mv_hist,
                recon_hist,
                full_resid_hist,
                ritz_hist,
            )
        )
        details.update(
            {
                "build": bool(build),
                "reason": reason,
                "base_kind": str(base_kind),
                "C_A_ms": float(C_A),
                "C_B_ms": float(C_B),
                "base_iters": int(base_iters),
                "base_history_iters": int(base_hist),
                "base_pilot_used": bool(pilot_used),
                "base_pilot_iterations": int(pilot_iters),
                "base_pilot_estimated_total_iterations": int(pilot_est),
                "min_base_iters": int(min_base_iters),
                "schur_iters": int(schur_iters),
                "schur_history_iters": int(schur_hist_iters),
                "schur_iter_forecast_conservative": bool(schur_iter_forecast_conservative),
                "T_base_ms": float(T_base),
                "T_hard_schur_ms": float(T_hard),
                "T_hard_schur_build_ms": float(T_hard_build),
                "T_base_total_ms": float(sunk_base_setup_ms + T_base),
                "T_hard_schur_total_ms": float(sunk_base_setup_ms + T_hard),
                "sunk_base_setup_ms": float(sunk_base_setup_ms),
                "hysteresis": float(hysteresis),
                "min_savings_ms": float(min_savings),
                "assembly_ms": float(assembly_ms),
                "assembly_floor_ms": float(assembly_floor_ms),
                "assembly_floor_used": bool(assembly_floor_used),
                "assembly_source": str(assembly_source),
                "damping_refactor_ms": float(damping_ms),
                "factor_ms": float(factor_ms),
                "complement_precond_ms": float(comp_setup_ms),
                "complement_apply_ms": float(comp_apply_ms),
                "rhs_reduction_ms": float(rhs_ms),
                "ritz_setup_ms": float(ritz_setup_ms),
                "ritz_setup_raw_ms": float(ritz_setup_raw_ms),
                "ritz_cols_est": int(ritz_cols_est),
                "ritz_cost_gate_enable": bool(ritz_gate_enabled),
                "ritz_cost_gate_build": bool(ritz_gate_build),
                "ritz_cost_gate_reason": str(ritz_gate_reason),
                "schur_matvec_ms": float(schur_mv_ms),
                "hard_solve_ms": float(hard_solve_cfg),
                "reconstruction_ms": float(recon_ms),
                "full_residual_ms": float(full_resid_ms),
                "validation_ms": float(validation_ms),
                "used_history": bool(used_history),
            }
        )
        self.state["spla_hard_schur_cost_model_enabled"] = bool(enabled)
        self.state["spla_hard_schur_cost_model_force"] = bool(force)
        self.state["spla_hard_schur_cost_model_build"] = bool(build)
        self.state["spla_hard_schur_cost_model_reason"] = str(reason)
        self.state["spla_hard_schur_cost_model_base_kind"] = str(base_kind)
        self.state["spla_hard_schur_cost_model_T_base_ms"] = float(T_base)
        self.state["spla_hard_schur_cost_model_T_hard_schur_ms"] = float(T_hard)
        self.state["spla_hard_schur_cost_model_T_hard_schur_build_ms"] = float(T_hard_build)
        self.state["spla_hard_schur_cost_model_T_base_total_ms"] = float(sunk_base_setup_ms + T_base)
        self.state["spla_hard_schur_cost_model_T_hard_schur_total_ms"] = float(sunk_base_setup_ms + T_hard)
        self.state["spla_hard_route_predicted_build_cost"] = float(T_hard_build)
        self.state["spla_hard_route_predicted_remaining_cost"] = float(T_hard)
        self.state["spla_hard_schur_cost_model_sunk_base_setup_ms"] = float(sunk_base_setup_ms)
        self.state["spla_hard_schur_cost_model_base_iters"] = int(base_iters)
        self.state["spla_hard_schur_cost_model_base_history_iters"] = int(base_hist)
        self.state["spla_hard_schur_cost_model_base_pilot_used"] = bool(pilot_used)
        self.state["spla_hard_schur_cost_model_base_pilot_iterations"] = int(pilot_iters)
        self.state["spla_hard_schur_cost_model_base_pilot_estimated_total_iterations"] = int(pilot_est)
        self.state["spla_hard_schur_cost_model_min_base_iters"] = int(min_base_iters)
        self.state["spla_hard_schur_cost_model_schur_iters"] = int(schur_iters)
        self.state["spla_hard_schur_cost_model_schur_history_iters"] = int(schur_hist_iters)
        self.state["spla_hard_schur_cost_model_schur_iter_forecast_conservative"] = bool(
            schur_iter_forecast_conservative
        )
        self.state["spla_hard_schur_cost_model_hysteresis"] = float(hysteresis)
        self.state["spla_hard_schur_cost_model_min_savings_ms"] = float(min_savings)
        self.state["spla_hard_schur_cost_model_assembly_ms"] = float(assembly_ms)
        self.state["spla_hard_schur_cost_model_assembly_floor_ms"] = float(assembly_floor_ms)
        self.state["spla_hard_schur_cost_model_assembly_floor_used"] = bool(assembly_floor_used)
        self.state["spla_hard_schur_cost_model_assembly_source"] = str(assembly_source)
        self.state["spla_hard_schur_cost_model_damping_refactor_ms"] = float(damping_ms)
        self.state["spla_hard_schur_cost_model_factor_ms"] = float(factor_ms)
        self.state["spla_hard_schur_cost_model_complement_precond_ms"] = float(comp_setup_ms)
        self.state["spla_hard_schur_cost_model_complement_apply_ms"] = float(comp_apply_ms)
        self.state["spla_hard_schur_cost_model_rhs_reduction_ms"] = float(rhs_ms)
        self.state["spla_hard_schur_cost_model_ritz_setup_ms"] = float(ritz_setup_ms)
        self.state["spla_hard_schur_cost_model_ritz_setup_raw_ms"] = float(ritz_setup_raw_ms)
        self.state["spla_hard_schur_cost_model_ritz_cols_est"] = int(ritz_cols_est)
        self.state["spla_hard_schur_ritz_cost_gate_enable"] = bool(ritz_gate_enabled)
        self.state["spla_hard_schur_ritz_cost_gate_build"] = bool(ritz_gate_build)
        self.state["spla_hard_schur_ritz_cost_gate_reason"] = str(ritz_gate_reason)
        self.state["spla_hard_schur_ritz_min_predicted_schur_iters"] = int(
            getattr(self, "spla_hard_schur_ritz_min_predicted_schur_iters", 128) or 0
        )
        self.state["spla_hard_schur_ritz_max_setup_fraction"] = float(
            getattr(self, "spla_hard_schur_ritz_max_setup_fraction", 0.25) or 0.0
        )
        self.state["spla_hard_schur_cost_model_schur_matvec_ms"] = float(schur_mv_ms)
        self.state["spla_hard_schur_cost_model_hard_solve_ms"] = float(hard_solve_cfg)
        self.state["spla_hard_schur_cost_model_reconstruction_ms"] = float(recon_ms)
        self.state["spla_hard_schur_cost_model_full_residual_ms"] = float(full_resid_ms)
        self.state["spla_hard_schur_cost_model_validation_ms"] = float(validation_ms)
        self.state["spla_hard_schur_cost_model_used_history"] = bool(used_history)
        return bool(build), details

    def _spla_last_base_pcg_iterations(self) -> int:
        for source in (
            getattr(self, "_last_base_pcg_its", None),
            self.state.get("spla_last_base_pcg_iterations", None),
        ):
            try:
                value = int(source)
            except Exception:
                continue
            if value > 0:
                return int(value)
        return 0

    def _spla_plain_pilot_trustworthy_easy(
        self,
        pilot: Optional[_HardSchurBasePilot],
        *,
        easy_threshold: int,
        maxit_eff: int,
    ) -> tuple[bool, str, dict[str, object]]:
        details: dict[str, object] = {
            "easy_threshold": int(easy_threshold),
            "maxit_eff": int(maxit_eff),
        }
        if pilot is None:
            return False, "no_pilot", details
        details["pilot_iterations"] = int(pilot.iterations)
        details["pilot_estimated_total_iterations"] = int(pilot.estimated_total_iterations)
        details["pilot_converged"] = bool(pilot.converged)
        if bool(pilot.converged):
            return True, "pilot_converged", details
        if int(easy_threshold) <= 0:
            return False, "easy_gate_disabled", details
        if int(pilot.estimated_total_iterations) >= int(easy_threshold):
            return False, "pilot_estimate_not_easy", details
        try:
            residual_to_target = float(pilot.residual_norm) / max(float(pilot.target_norm), float(getattr(self, "vtiny", 1e-30)))
        except Exception:
            residual_to_target = float("inf")
        try:
            residual_cap = float(getattr(self, "spla_base_pilot_trust_residual_to_target_max", 16.0) or 0.0)
        except Exception:
            residual_cap = 16.0
        details["pilot_residual_to_target"] = float(residual_to_target)
        details["pilot_residual_to_target_max"] = float(residual_cap)
        if residual_cap > 0.0 and (not math.isfinite(residual_to_target) or residual_to_target > residual_cap):
            return False, "pilot_residual_far_from_target", details

        if not bool(getattr(self, "spla_base_pilot_trust_actual_history", True)):
            return True, "pilot_estimate_easy_history_disabled", details

        actual_hist = int(self._spla_last_base_pcg_iterations())
        details["recent_actual_base_iterations"] = int(actual_hist)
        if actual_hist <= 0:
            return False, "no_recent_actual_base_history", details
        if actual_hist >= int(easy_threshold):
            return False, "recent_actual_base_not_easy", details
        if int(maxit_eff) > 0 and actual_hist >= max(1, int(0.95 * int(maxit_eff))):
            return False, "recent_base_maxit_hit", details

        lease = int(getattr(self, "_spla_optimistic_on_lease_remaining", 0) or 0)
        details["optimistic_lease_remaining"] = int(lease)
        if lease > 0:
            return False, "optimistic_lease_active", details

        reprobe = max(0, int(getattr(self, "spla_optimistic_periodic_reprobe", 8) or 0))
        details["optimistic_periodic_reprobe"] = int(reprobe)
        if reprobe > 0:
            try:
                naccept = int(self.state.get("naccept", 0) or 0)
            except Exception:
                naccept = 0
            details["naccept"] = int(naccept)
            if naccept > 0 and (naccept % reprobe) == 0:
                return False, "periodic_optimistic_reprobe_due", details

        return True, "pilot_and_recent_actual_base_easy", details

    def _spla_last_schur_pcg_iterations(self) -> int:
        for source in (
            getattr(self, "_last_schur_pcg_its", None),
            self.state.get("spla_last_schur_pcg_iterations", None),
        ):
            try:
                value = int(source)
            except Exception:
                continue
            if value > 0:
                return int(value)
        return 0

    def _spla_cooldown_break_base_iters(self) -> int:
        try:
            return max(0, int(getattr(self, "spla_hard_schur_cooldown_break_base_iters", 512) or 0))
        except Exception:
            return 512

    def _spla_hard_schur_base_pilot_iters(self, maxit_eff: int) -> int:
        if not bool(getattr(self, "spla_hard_schur_base_pilot_enable", True)):
            return 0
        try:
            configured = int(getattr(self, "spla_hard_schur_base_pilot_iters", 32) or 0)
        except Exception:
            configured = 32
        if configured <= 0:
            return 0
        return max(0, min(int(configured), max(1, int(maxit_eff))))

    def _spla_estimate_base_pcg_total_iterations(
        self,
        *,
        pilot_iterations: int,
        residual_norm: float,
        initial_residual_norm: float,
        target_norm: float,
        maxit_eff: int,
    ) -> int:
        pilot_iterations = max(0, int(pilot_iterations))
        maxit_eff = max(1, int(maxit_eff))
        if pilot_iterations <= 0:
            return maxit_eff
        if residual_norm <= max(float(target_norm), 0.0):
            return min(maxit_eff, pilot_iterations)
        r0 = max(float(initial_residual_norm), float(getattr(self, "tiny", 1e-30)))
        r1 = max(float(residual_norm), float(getattr(self, "tiny", 1e-30)))
        if not (math.isfinite(r0) and math.isfinite(r1) and r0 > 0.0 and 0.0 < r1 < r0):
            return maxit_eff
        q = (r1 / r0) ** (1.0 / float(pilot_iterations))
        if not (math.isfinite(q) and 0.0 < q < 1.0):
            return maxit_eff
        tgt = max(float(target_norm), float(getattr(self, "tiny", 1e-30)))
        if tgt >= r1:
            return min(maxit_eff, pilot_iterations)
        try:
            remaining = int(math.ceil(math.log(tgt / r1) / math.log(q)))
        except (ValueError, ZeroDivisionError, OverflowError):
            return maxit_eff
        if remaining < 0:
            remaining = 0
        return max(1, min(maxit_eff, pilot_iterations + remaining))

    def _spla_run_hard_schur_base_pilot(
        self,
        A_mv,
        b: Tensor,
        *,
        M_inv,
        n: int,
        x0,
        rtol: float,
        atol: float,
        minit: int,
        maxit_eff: int,
        verbose: bool,
    ) -> Optional[_HardSchurBasePilot]:
        pilot_maxit = self._spla_hard_schur_base_pilot_iters(int(maxit_eff))
        if pilot_maxit <= 0:
            return None
        self.state["spla_hard_schur_base_pilot_enable"] = True
        self.state["spla_hard_schur_base_pilot_iters"] = int(pilot_maxit)
        try:
            b_norm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            if x0 is None:
                initial_residual_norm = b_norm
            else:
                x0_vec = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
                if int(x0_vec.numel()) != int(n):
                    self.state["spla_hard_schur_base_pilot_reason"] = "initial_guess_shape_mismatch"
                    return None
                initial_residual_norm = float(
                    torch.linalg.vector_norm((b.reshape(-1) - self._linop_matvec(A_mv, x0_vec)).reshape(-1)).real.item()
                )
            target_norm = max(float(atol), float(rtol) * float(b_norm))
            t0 = time.perf_counter()
            with self._spla_off():
                x_pilot, stats = self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=M_inv,
                    n=int(n),
                    x0=x0,
                    rtol=float(rtol),
                    atol=float(atol),
                    minit=min(int(minit), int(pilot_maxit)),
                    maxit=int(pilot_maxit),
                    track=True,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            try:
                iterations = int(torch.as_tensor(stats[0]).reshape(-1)[0].item())
            except Exception:
                iterations = int(pilot_maxit)
            try:
                residual_norm = float(torch.as_tensor(stats[1]).reshape(-1)[0].real.item())
            except Exception:
                residual_norm = float("nan")
            if not math.isfinite(residual_norm):
                residual_norm = float(
                    torch.linalg.vector_norm((b.reshape(-1) - self._linop_matvec(A_mv, x_pilot.reshape(-1))).reshape(-1)).real.item()
                )
            converged = bool(residual_norm <= target_norm)
            estimated_total = self._spla_estimate_base_pcg_total_iterations(
                pilot_iterations=max(1, int(iterations)),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                maxit_eff=int(maxit_eff),
            )
            self.state["spla_hard_schur_base_pilot_used"] = True
            self.state["spla_hard_schur_base_pilot_converged"] = bool(converged)
            self.state["spla_hard_schur_base_pilot_iterations"] = int(iterations)
            self.state["spla_hard_schur_base_pilot_estimated_total_iterations"] = int(estimated_total)
            self.state["spla_hard_schur_base_pilot_residual_norm"] = float(residual_norm)
            self.state["spla_hard_schur_base_pilot_initial_residual_norm"] = float(initial_residual_norm)
            self.state["spla_hard_schur_base_pilot_target_norm"] = float(target_norm)
            self.state["spla_hard_schur_base_pilot_ms"] = float(elapsed_ms)
            self.state["spla_hard_schur_base_pilot_reason"] = "converged" if converged else "estimated"
            self.state["spla_last_base_pcg_pilot_estimate"] = int(estimated_total)
            return _HardSchurBasePilot(
                x=x_pilot.detach().clone().contiguous(),
                iterations=int(iterations),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                estimated_total_iterations=int(estimated_total),
                converged=bool(converged),
                elapsed_ms=float(elapsed_ms),
            )
        except Exception as exc:
            self.state["spla_hard_schur_base_pilot_reason"] = f"pilot_failed:{exc}"
            return None

    def _spla_return_from_hard_schur_pilot(
        self,
        pilot: _HardSchurBasePilot,
        A_mv,
        b: Tensor,
        *,
        M_inv,
        n: int,
        rtol: float,
        atol: float,
        maxit_eff: int,
        track: bool,
        verbose: bool,
        route: str,
        reason: str,
    ):
        self.state["spla_branch"] = str(route)
        self.state["spla_r_used"] = 0
        self._spla_record_coarse_space(None)
        self._spla_set_route_label(str(route), certified=False, reason=str(reason))
        if bool(pilot.converged) or int(pilot.iterations) >= int(maxit_eff):
            total_iterations = int(pilot.iterations)
            x_out = pilot.x
            residual_norm = float(pilot.residual_norm)
            continuation_iterations = 0
        else:
            remaining = max(1, int(maxit_eff) - max(0, int(pilot.iterations)))
            with self._spla_off():
                x_out, stats = self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=M_inv,
                    n=int(n),
                    x0=pilot.x,
                    rtol=float(rtol),
                    atol=float(atol),
                    minit=0,
                    maxit=int(remaining),
                    track=True,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )
            try:
                continuation_iterations = int(torch.as_tensor(stats[0]).reshape(-1)[0].item())
            except Exception:
                continuation_iterations = int(remaining)
            try:
                residual_norm = float(torch.as_tensor(stats[1]).reshape(-1)[0].real.item())
            except Exception:
                residual_norm = float("nan")
            total_iterations = int(pilot.iterations) + int(continuation_iterations)
            self.state["spla_hard_schur_pilot_continuation_used"] = True
            self.state["spla_hard_schur_pilot_continuation_iterations"] = int(continuation_iterations)
        self._last_base_pcg_its = int(total_iterations)
        self.state["spla_last_base_pcg_iterations"] = int(total_iterations)
        self.state["pcg_its"] = int(total_iterations)
        try:
            bnorm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
        except Exception:
            bnorm = float("nan")
        relres = (
            float(residual_norm) / max(float(bnorm), float(getattr(self, "vtiny", 1e-30)))
            if math.isfinite(float(residual_norm)) and math.isfinite(float(bnorm))
            else float("nan")
        )
        relres_cert, ok_cert = self._spla_record_final_residual(
            A_mv,
            b,
            x_out,
            rtol=float(rtol),
            atol=float(atol),
            route=str(route),
        )
        relres = float(relres_cert)
        residual_norm = float(relres) * max(float(bnorm), float(getattr(self, "vtiny", 1e-30)))
        self.state["spla_route_certified"] = False
        self.state["pcg_relres"] = float(relres)
        if track:
            return x_out, (
                torch.tensor(int(total_iterations), device=b.device),
                torch.tensor(float(residual_norm), dtype=b.real.dtype, device=b.device),
            )
        return x_out

    def _spla_hard_schur_update_cost_history(self, result) -> None:
        alpha = self._spla_hard_schur_cost_float("spla_hard_schur_cost_history_weight", 0.35)
        alpha = max(0.0, min(1.0, alpha))
        if alpha <= 0.0:
            return

        def update(key: str, value: float) -> None:
            try:
                v = float(value)
            except Exception:
                return
            if not math.isfinite(v) or v < 0.0:
                return
            attr = f"_spla_hard_schur_cost_{key}_ema"
            old = getattr(self, attr, None)
            try:
                old_f = float(old)
            except Exception:
                old_f = 0.0
            if math.isfinite(old_f) and old_f > 0.0:
                value_new = (1.0 - alpha) * old_f + alpha * v
            else:
                value_new = v
            setattr(self, attr, float(value_new))

        update("assembly", float(self.state.get("spla_hard_schur_undamped_assembly_ms_last", 0.0) or 0.0))
        update("damping_refactor", float(self.state.get("spla_hard_schur_damping_refactor_ms_last", 0.0) or 0.0))
        update("factor", float(self.state.get("spla_hard_schur_factor_ms_last", 0.0) or 0.0))
        update(
            "complement_precond",
            float(self.state.get("spla_hard_schur_complement_precond_setup_ms_last", 0.0) or 0.0),
        )
        update("rhs_reduction", float(getattr(result, "rhs_reduction_ms", 0.0) or 0.0))
        update("ritz_setup", float(getattr(result, "ritz_setup_ms", 0.0) or 0.0))
        schur_cols_total = max(
            1,
            int(getattr(result, "schur_matvec_columns", getattr(result, "schur_matvecs", 0)) or 0),
        )
        ritz_cols = max(
            0,
            int(getattr(result, "ritz_schur_matvec_columns", getattr(result, "ritz_schur_matvecs", 0)) or 0),
        )
        scalar_cols = max(1, int(schur_cols_total) - int(ritz_cols))
        scalar_matvec_ms = max(
            0.0,
            float(getattr(result, "matvec_ms", 0.0) or 0.0) - float(getattr(result, "ritz_setup_ms", 0.0) or 0.0),
        )
        update("schur_matvec", scalar_matvec_ms / float(scalar_cols))
        update("reconstruction", float(getattr(result, "reconstruction_ms", 0.0) or 0.0))
        update("full_residual", float(getattr(result, "full_residual_ms", 0.0) or 0.0))

    def _spla_validate_hard_principal(
        self,
        A_mv,
        AHH: Tensor,
        hard_idx: Tensor,
        *,
        n: int,
        dtype,
        device,
    ) -> tuple[float, int]:
        probes = max(0, int(getattr(self, "spla_hard_schur_validation_probes", 2) or 0))
        if probes <= 0:
            return 0.0, 0
        tol = float(getattr(self, "spla_hard_schur_validation_tol", 0.0) or 0.0)
        if tol <= 0.0 or not math.isfinite(tol):
            tol = default_validation_tol(dtype)
        h = int(hard_idx.numel())
        gen = torch.Generator(device=device)
        try:
            gen.manual_seed(20260624 + int(self.state.get("iter", 0) or 0))
        except Exception:
            gen = None
        max_rel = 0.0
        for _ in range(probes):
            if gen is None:
                v = torch.randn(h, dtype=dtype, device=device)
            else:
                v = torch.randn(h, dtype=dtype, device=device, generator=gen)
            full = torch.zeros(int(n), dtype=dtype, device=device)
            full.index_copy_(0, hard_idx.to(device=device, dtype=torch.long), v)
            qH = self._linop_matvec(A_mv, full).index_select(0, hard_idx.to(device=device, dtype=torch.long))
            Av = AHH @ v
            denom = torch.linalg.vector_norm(qH).clamp_min(float(getattr(self, "tiny", 1e-30)))
            rel = float((torch.linalg.vector_norm(Av - qH) / denom).real.item())
            max_rel = max(max_rel, rel)
        self.state["spla_hard_schur_validation_tol_used"] = float(tol)
        if max_rel > tol:
            raise RuntimeError(f"principal_probe_mismatch:{max_rel:.6e}>{tol:.6e}")
        return float(max_rel), int(probes)

    def _spla_build_hard_schur_collision_candidates(
        self,
        b: Tensor,
        *,
        n: int,
        provs,
        caches,
        hard_idx: Tensor,
        comp_idx: Tensor,
        rank_cap: int,
    ) -> Optional[HardSchurReducedCandidateSet]:
        """Build reduced collision candidates for the active hard-Schur complement."""

        if not bool(getattr(self, "spla_collision_enable", True)):
            self.state["spla_hard_schur_collision_reason"] = "disabled"
            return None
        prov_list = list(provs or [])
        if not prov_list:
            self.state["spla_hard_schur_collision_reason"] = "no_segmented_providers"
            return None
        cache_list = list(caches or [])
        if len(cache_list) < len(prov_list):
            cache_list.extend([None] * (len(prov_list) - len(cache_list)))

        fallback_offsets: dict[int, int] = {}
        cur = 0
        for pr in prov_list:
            if id(pr) in fallback_offsets:
                continue
            try:
                P = int(pr.num_parameters())
            except Exception:
                P = int(getattr(pr, "n_params", 0) or 0)
            fallback_offsets[id(pr)] = cur
            cur += P

        total = int(getattr(self, "total_parameters", n) or n)
        descriptors_by_key = {}
        geometries = {}
        holder = getattr(self, "provider_offsets", None)
        use_registry_context = holder is not None and not isinstance(holder, dict)
        ctx = registry.use_provider_offsets(holder) if use_registry_context else contextlib.nullcontext()
        with ctx:
            for pr, cache in zip(prov_list, cache_list):
                hook = getattr(pr, "spla_atomic_hinges", None)
                if not callable(hook):
                    continue
                try:
                    off = self._spla_provider_offset(pr, fallback_offsets)
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))
                try:
                    descs, geoms = hook(
                        cache,
                        {
                            "provider_offset": int(off),
                            "total_parameters": int(total),
                            "solve_n": int(n),
                            "stage_key": ("provider", id(pr)),
                            "block_key_prefix": ("segment", int(off)),
                        },
                    )
                except Exception as exc:
                    self.state["spla_hard_schur_collision_reason"] = f"provider_hook:{exc}"
                    continue
                for desc in list(descs or []):
                    descriptors_by_key.setdefault(desc.key, desc)
                for key, geom in dict(geoms or {}).items():
                    if key in geometries:
                        old = geometries[key]
                        try:
                            geometries[key] = replace(
                                old,
                                design_metric=old.design_metric.to(device=geom.design_metric.device, dtype=geom.design_metric.dtype)
                                + geom.design_metric,
                                row_weights=None,
                                metadata={**old.metadata, "combined_residual_modules": True},
                            )
                        except Exception:
                            pass
                    else:
                        geometries[key] = geom

        descriptors = list(descriptors_by_key.values())
        if not descriptors:
            self.state["spla_hard_schur_collision_reason"] = "no_atomic_hinges"
            return None

        with self._spla_timed("spla_collision_detection_ms"):
            try:
                detection_diagnostics: dict[str, object] = {}
                clusters, mirror_pairs = detect_collision_clusters(
                    descriptors,
                    geometries,
                    radius=float(getattr(self, "spla_collision_radius", 1e-6) or 0.0),
                    live_tol=float(getattr(self, "spla_collision_rank_tol", 1e-12) or 1e-12),
                    activity_floor=float(getattr(self, "spla_collision_activity_floor", 0.0) or 0.0),
                    amplitude_floor=float(getattr(self, "spla_collision_amplitude_floor", 1e-12) or 1e-12),
                    opposed_enable=bool(getattr(self, "spla_collision_opposed_enable", True)),
                    theta_target=float(getattr(self, "spla_collision_theta_target", 0.5) or 0.0),
                    gate_saturation_tol=float(getattr(self, "spla_collision_gate_saturation_tol", 1e-8) or 0.0),
                    diagnostic_pair_cap=int(getattr(self, "spla_collision_diagnostic_pair_cap", 200_000) or 0),
                    neighbor_chunk_size=int(getattr(self, "spla_collision_neighbor_chunk_size", 1024) or 1024),
                    neighbor_max_grid_dim=int(getattr(self, "spla_collision_neighbor_max_grid_dim", 8) or 0),
                    neighbor_max_grid_cells=int(getattr(self, "spla_collision_neighbor_max_grid_cells", 6561) or 0),
                    **self._spla_collision_proposal_kwargs(pair_policy="hard_schur", hard_idx=hard_idx),
                    diagnostics=detection_diagnostics,
                )
                candidate_rank_cap = max(0, int(rank_cap))
                candidates = build_collision_candidates(
                    descriptors,
                    clusters,
                    mirror_pairs,
                    n_parameters=total,
                    lower_enable=bool(getattr(self, "spla_collision_lower_enable", True)),
                    upper_enable=bool(getattr(self, "spla_collision_upper_enable", True)),
                    opposed_enable=bool(getattr(self, "spla_collision_opposed_enable", True)),
                    amplitude_floor=float(getattr(self, "spla_collision_amplitude_floor", 1e-12) or 1e-12),
                    suppress_same_block=False,
                    exact_duplicate_policy=str(getattr(self, "spla_collision_exact_duplicate_policy", "prune") or "prune"),
                    exact_tol=float(getattr(self, "spla_collision_radius", 1e-6) or 0.0) * 0.0,
                    rank_cap=candidate_rank_cap if candidate_rank_cap > 0 else None,
                    dtype=b.dtype,
                    device=b.device,
                )
            except Exception as exc:
                self.state["spla_hard_schur_collision_reason"] = f"collision_detection:{exc}"
                return None

        self.state["spla_hard_schur_collision_detection_diagnostics"] = dict(detection_diagnostics)
        self._spla_store_collision_distance_diagnostics(detection_diagnostics, prefix="spla_hard_schur_collision")
        self.state["spla_hard_schur_collision_cluster_count"] = int(candidates.diagnostics.get("coincident_cluster_count", 0) or 0)
        self.state["spla_hard_schur_collision_opposed_count"] = int(candidates.diagnostics.get("opposed_pair_count", 0) or 0)
        self.state["spla_hard_schur_collision_same_block_suppressed"] = int(candidates.diagnostics.get("same_block_suppressed", 0) or 0)
        proposal_inside_hard = 0
        try:
            proposal_inside_hard += int(
                dict(detection_diagnostics.get("coincident_proposal_filter_pruned_counts", {}) or {}).get("inside_hard", 0)
            )
            proposal_inside_hard += int(
                dict(detection_diagnostics.get("opposed_proposal_filter_pruned_counts", {}) or {}).get("inside_hard", 0)
            )
        except Exception:
            proposal_inside_hard = 0
        if proposal_inside_hard > 0:
            self.state["spla_hard_schur_collision_dropped_inside_hard"] = int(proposal_inside_hard)
        raw_rank = int(candidates.Z.shape[1]) if torch.is_tensor(candidates.Z) and candidates.Z.dim() == 2 else 0
        self.state["spla_hard_schur_collision_candidate_rank_raw"] = int(raw_rank)
        if raw_rank <= 0:
            gauge_reason = candidates.diagnostics.get("exact_gauge_pruned_reason", None)
            self.state["spla_hard_schur_collision_reason"] = (
                str(gauge_reason)
                if gauge_reason is not None
                else ("all_collision_proposals_inside_hard" if proposal_inside_hard > 0 else "no_collision_candidates")
            )
            return None
        Z0 = self._spla_localize_and_scale_Z(candidates.Z, int(n), Z_in_solve_space=False)
        if Z0 is None or Z0.numel() == 0:
            self.state["spla_hard_schur_collision_reason"] = "candidate_localization_failed"
            return None

        hard = hard_idx.to(device=Z0.device, dtype=torch.long).reshape(-1)
        comp = comp_idx.to(device=Z0.device, dtype=torch.long).reshape(-1)
        reduced_cols: list[Tensor] = []
        reduced_meta: list[dict[str, object]] = []
        dropped_inside_hard = 0
        projected_from_mixed = 0
        for j in range(int(Z0.shape[1])):
            col = Z0[:, j]
            norm = torch.linalg.vector_norm(col).real
            norm_f = float(norm.item()) if torch.isfinite(norm) else 0.0
            tol = max(float(getattr(self, "tiny", 1e-30)), 1e-14 * norm_f)
            ccol = col.index_select(0, comp)
            comp_norm = float(torch.linalg.vector_norm(ccol).real.item())
            hard_norm = float(torch.linalg.vector_norm(col.index_select(0, hard)).real.item()) if int(hard.numel()) else 0.0
            if comp_norm <= tol:
                dropped_inside_hard += 1
                continue
            if hard_norm > tol:
                projected_from_mixed += 1
            reduced_cols.append(ccol.reshape(-1, 1))
            src_col = candidates.columns[j] if j < len(candidates.columns) else None
            md = {
                "source_kind": getattr(src_col, "source_kind", "collision_candidate") if src_col is not None else "collision_candidate",
                "source": "hard_schur_collision_candidate",
                "tail": getattr(src_col, "tail", "unknown") if src_col is not None else "unknown",
                "hard_component_norm": float(hard_norm),
                "complement_component_norm": float(comp_norm),
            }
            if src_col is not None:
                md.update(dict(getattr(src_col, "metadata", {}) or {}))
            reduced_meta.append(md)

        self.state["spla_hard_schur_collision_dropped_inside_hard"] = int(dropped_inside_hard + proposal_inside_hard)
        self.state["spla_hard_schur_collision_projected_from_mixed"] = int(projected_from_mixed)
        if not reduced_cols:
            self.state["spla_hard_schur_collision_reason"] = "all_collision_candidates_inside_hard"
            return None
        Zred = torch.cat(reduced_cols, dim=1).contiguous()
        self.state["spla_hard_schur_collision_candidate_rank_reduced"] = int(Zred.shape[1])
        self.state["spla_hard_schur_collision_reason"] = None
        return HardSchurReducedCandidateSet(
            Z=torch.nan_to_num(Zred, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            source="hard_schur_collision",
            column_metadata=tuple(dict(md) for md in reduced_meta),
        )

    def _spla_try_hard_block_route_after_factor(
        self,
        A_mv,
        b: Tensor,
        *,
        n: int,
        x0,
        rtol_true: float,
        atol: float,
        maxit_eff: int,
        track: bool,
        verbose: bool,
        hard_idx: Tensor,
        comp_idx: Tensor,
        hard_cholesky: Tensor,
        comp_precond,
        hard_cost: Mapping[str, object],
    ):
        if not bool(getattr(self, "spla_hard_block_enable", True)):
            self.state["spla_hard_block_decision"] = "disabled"
            return None
        pilot_iters = max(0, int(getattr(self, "spla_hard_block_pilot_iters", 4) or 0))
        if pilot_iters <= 0:
            self.state["spla_hard_block_decision"] = "pilot_disabled"
            return None
        precond = _HardBlockPrecond(
            hard_idx=hard_idx,
            comp_idx=comp_idx,
            hard_chol=hard_cholesky,
            comp_precond=comp_precond,
        )
        try:
            b_norm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            if x0 is None:
                initial_residual_norm = b_norm
            else:
                x0_vec = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
                initial_residual_norm = float(
                    torch.linalg.vector_norm((b.reshape(-1) - self._linop_matvec(A_mv, x0_vec)).reshape(-1)).real.item()
                )
            target_norm = max(float(atol), float(rtol_true) * b_norm)
            t0 = time.perf_counter()
            with self._spla_off():
                x_pilot, stats = self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=self._spla_timed_precond(precond),
                    n=int(n),
                    x0=x0,
                    rtol=float(rtol_true),
                    atol=float(atol),
                    minit=0,
                    maxit=int(min(pilot_iters, max(1, int(maxit_eff)))),
                    track=True,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            self._spla_timing_add("spla_hard_block_pilot_ms", elapsed_ms)
            try:
                iterations = int(torch.as_tensor(stats[0]).reshape(-1)[0].item())
            except Exception:
                iterations = int(pilot_iters)
            try:
                residual_norm = float(torch.as_tensor(stats[1]).reshape(-1)[0].real.item())
            except Exception:
                residual_norm = float("nan")
            if not math.isfinite(residual_norm):
                residual_norm = float(
                    torch.linalg.vector_norm((b.reshape(-1) - self._linop_matvec(A_mv, x_pilot.reshape(-1))).reshape(-1)).real.item()
                )
            estimated_total = self._spla_estimate_base_pcg_total_iterations(
                pilot_iterations=max(1, int(iterations)),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                maxit_eff=int(maxit_eff),
            )
            ms_per_iter = float(elapsed_ms) / max(1, int(iterations))
            hard_block_pred = float(estimated_total) * max(ms_per_iter, 1e-9)
            schur_pred = float(hard_cost.get("T_hard_schur_ms", float("inf")) or float("inf"))
            hysteresis = max(0.0, float(getattr(self, "spla_hard_block_hysteresis", 0.15) or 0.0))
            converged = bool(residual_norm <= target_norm)
            use_hard_block = bool(converged or hard_block_pred * (1.0 + hysteresis) <= schur_pred)
            self.state["spla_hard_block_pilot_used"] = True
            self.state["spla_hard_block_pilot_iterations"] = int(iterations)
            self.state["spla_hard_block_pilot_estimated_total_iterations"] = int(estimated_total)
            self.state["spla_hard_block_pilot_residual_norm"] = float(residual_norm)
            self.state["spla_hard_block_pilot_ms"] = float(elapsed_ms)
            self.state["spla_hard_block_predicted_ms"] = float(hard_block_pred)
            self.state["spla_hard_block_schur_predicted_ms"] = float(schur_pred)
            self.state["spla_hard_block_decision"] = "use_hard_block" if use_hard_block else "escalate_to_schur"
            self._spla_controller_record_decision(
                "hard_block_sibling",
                "use_hard_block" if use_hard_block else "escalate_to_schur",
                hard_block_predicted_ms=float(hard_block_pred),
                schur_predicted_ms=float(schur_pred),
                pilot_iterations=int(iterations),
                estimated_total_iterations=int(estimated_total),
            )
            if not use_hard_block:
                return None
            out = self._spla_continue_pcg_from_checkpoint(
                A_mv,
                b,
                precond=precond,
                n=int(n),
                x_start=x_pilot.detach().clone().contiguous(),
                already_iterations=int(iterations),
                rtol=float(rtol_true),
                atol=float(atol),
                maxit_eff=int(maxit_eff),
                branch="hard_block_pcg",
                route="hard_block_pcg",
                certified=True,
                reason="hard_block_sibling_won" if not converged else "hard_block_pilot_converged",
                track=track,
                verbose=verbose,
                timing_key="spla_hard_block_pcg_ms",
            )
            if bool(self.state.get("spla_final_residual_certified", False)):
                self.state["spla_hard_block_used"] = True
                self.state["spla_hard_schur_used"] = False
                self.state["spla_r_used"] = 0
                self._spla_record_coarse_space(None)
                return out
            self.state["spla_hard_block_decision"] = "failed_final_residual"
            return None
        except Exception as exc:
            self.state["spla_hard_block_decision"] = "failed"
            self.state["spla_hard_block_reason"] = str(exc)
            self._spla_controller_record_decision("hard_block_sibling", "failed", reason=str(exc))
            return None

    def _spla_try_hard_schur_solve(
        self,
        A_mv,
        b: Tensor,
        *,
        n: int,
        x0,
        rtol_true: float,
        atol: float,
        minit: int,
        maxit_eff: int,
        track: bool,
        base_M_inv,
        provs,
        caches=None,
    ):
        if not bool(getattr(self, "spla_hard_schur_enable", False)):
            return None
        if int(n) < int(getattr(self, "spla_hard_schur_min_parameters", 0) or 0):
            self._spla_hard_schur_fail("below_min_parameters")
            return None
        unsupported = self._spla_hard_schur_unsupported_reason(provs=provs)
        if unsupported is not None:
            self._spla_hard_schur_fail(unsupported)
            return None
        blocks_raw = self.state.get("_spla_segment_parameter_blocks", None)
        if not (bool(self.state.get("spla_segment_block_exact", False)) and blocks_raw):
            self._spla_hard_schur_fail("exact_segment_blocks_unavailable")
            return None
        blocks = tuple(blocks_raw)
        selection_rhs = b
        initial_residual = None
        selection_rhs_source = "rhs"
        selection_rhs_A_apps = 0
        if x0 is not None:
            x0_vec = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
            if int(x0_vec.numel()) != int(n):
                self._spla_hard_schur_fail("initial_guess_shape_mismatch")
                return None
            initial_residual = b - self._linop_matvec(A_mv, x0_vec)
            selection_rhs = initial_residual
            selection_rhs_source = "initial_residual"
            selection_rhs_A_apps = 1
        self.state["spla_hard_schur_selection_rhs_source"] = str(selection_rhs_source)
        self.state["spla_hard_schur_selection_rhs_norm"] = float(torch.linalg.vector_norm(selection_rhs.reshape(-1)).real.item())
        self.state["spla_hard_schur_selection_rhs_A_apps"] = int(selection_rhs_A_apps)
        try:
            product_ctx = self._spla_hard_schur_product_context(n=int(n), dtype=b.dtype, device=b.device)
            self.state["spla_hard_schur_product_source"] = str(product_ctx.source)
            backend_summary = self._spla_hard_route_backend_summary(product_ctx)
            self._spla_record_hard_route_backend_summary(backend_summary)
            if not bool(backend_summary.get("allowed", False)):
                reason = f"hard_route_backend_declined:{backend_summary.get('reason', 'unavailable')}"
                self._spla_hard_schur_fail(reason)
                recorder = getattr(self, "_spla_controller_record_decision", None)
                if callable(recorder):
                    recorder("hard_route_backend", "decline", **backend_summary)
                self._spla_arm_hard_schur_decline_cooldown(n=int(n), reason=reason)
                return None
            damping_diag = product_ctx.damping_diag.to(device=b.device, dtype=b.real.dtype)
            selection_key, _ = self._spla_hard_schur_selection_cache_key(
                product_ctx=product_ctx,
                blocks=blocks,
                selection_rhs=selection_rhs,
                n=int(n),
            )
            cached = getattr(self, "_spla_hard_schur_principal_cache", None)
            selection_hit = isinstance(cached, _HardSchurPrincipalCache) and str(cached.selection_key) == str(selection_key)
            if selection_hit:
                selection = self._spla_hard_schur_clone_selection(cached.selection, device=b.device)
            else:
                requested_budget = int(getattr(self, "spla_hard_schur_budget", 2048) or 0)
                effective_budget = int(requested_budget)
                try:
                    max_frac = float(getattr(self, "spla_hard_schur_max_hard_fraction", 0.75) or 0.0)
                except Exception:
                    max_frac = 0.75
                if math.isfinite(max_frac) and max_frac > 0.0:
                    effective_budget = min(effective_budget, max(0, int(math.floor(float(n) * min(max_frac, 1.0)))))
                min_comp = max(0, int(getattr(self, "spla_hard_schur_min_complement_parameters", 256) or 0))
                if min_comp > 0:
                    max_hard_by_complement = max(0, int(n) - int(min_comp))
                    if max_hard_by_complement <= 0 and not bool(getattr(self, "spla_hard_schur_cost_force", False)):
                        self.state["spla_hard_schur_requested_budget"] = int(requested_budget)
                        self.state["spla_hard_schur_effective_budget"] = 0
                        self.state["spla_hard_schur_max_hard_fraction"] = float(max_frac)
                        self.state["spla_hard_schur_min_complement_parameters"] = int(min_comp)
                        raise RuntimeError("min_complement_parameters_exceeds_solve_size")
                    if max_hard_by_complement > 0:
                        effective_budget = min(effective_budget, int(max_hard_by_complement))
                effective_budget = max(0, int(effective_budget))
                self.state["spla_hard_schur_requested_budget"] = int(requested_budget)
                self.state["spla_hard_schur_effective_budget"] = int(effective_budget)
                self.state["spla_hard_schur_max_hard_fraction"] = float(max_frac)
                self.state["spla_hard_schur_min_complement_parameters"] = int(min_comp)
                selection = select_hard_parameter_blocks(
                    blocks,
                    selection_rhs,
                    budget=int(effective_budget),
                    selector=str(getattr(self, "spla_hard_schur_selector", "hybrid_trace_rhs") or "hybrid_trace_rhs"),
                    damping_diag=damping_diag,
                    lam=float(self.state.get("lam", 0.0) or 0.0),
                )
            self.state["spla_hard_schur_selector"] = selection.selector
            self.state["spla_hard_schur_budget"] = int(selection.budget)
            self.state["spla_hard_schur_selected_block_ids"] = tuple(selection.selected_block_ids)
            self.state["spla_hard_schur_selected_block_scores"] = tuple(selection.selected_block_scores)
            self.state["spla_hard_schur_selected_block_sizes"] = tuple(selection.selected_block_sizes)
            self.state["spla_hard_schur_hard_parameters"] = int(selection.hard_indices.numel())
            self.state["spla_hard_schur_hard_blocks"] = int(len(selection.selected_block_indices))
            self.state["spla_hard_schur_complement_parameters"] = int(selection.complement_indices.numel())
            cache_key, cache_token = self._spla_hard_schur_cache_key(
                product_ctx=product_ctx,
                blocks=blocks,
                selection=selection,
                n=int(n),
            )
            if selection.reason is not None:
                raise RuntimeError(selection.reason)
            hard_idx = selection.hard_indices.to(device=b.device, dtype=torch.long)
            comp_idx = selection.complement_indices.to(device=b.device, dtype=torch.long)
            if int(hard_idx.numel()) <= 0:
                raise RuntimeError("empty_hard_set")
            if int(comp_idx.numel()) <= 0:
                raise RuntimeError("empty_complement")

            cached = getattr(self, "_spla_hard_schur_principal_cache", None)
            principal_hit = isinstance(cached, _HardSchurPrincipalCache) and str(cached.cache_key) == str(cache_key)
            invalidated = isinstance(cached, _HardSchurPrincipalCache) and not principal_hit
            invalidation_reason = "cache_key_changed" if invalidated else None
            if cached is None:
                cache_status = "miss_initial"
                invalidation_reason = "no_previous_cache_key"
            elif principal_hit and selection_hit:
                cache_status = "hit"
            elif principal_hit:
                cache_status = "hit_principal_reselected"
            else:
                cache_status = "miss_key_changed"
            self._spla_hard_schur_record_cache_event(
                key=cache_key,
                linearization_token=cache_token,
                status=cache_status,
                invalidated=bool(invalidated),
                invalidation_reason=invalidation_reason,
                selection_hit=bool(selection_hit),
                principal_hit=bool(principal_hit),
            )
            build_hard, hard_cost = self._spla_hard_schur_cost_decision(
                n=int(n),
                selection=selection,
                principal_hit=bool(principal_hit),
                maxit_eff=int(maxit_eff),
                base_precond_available=base_M_inv is not None,
                validation_probes=max(0, int(getattr(self, "spla_hard_schur_validation_probes", 2) or 0)),
                product_backend=backend_summary,
            )
            recorder = getattr(self, "_spla_controller_record_decision", None)
            if callable(recorder):
                recorder(
                    "hard_schur_cost_model",
                    "continue" if build_hard else "decline",
                    **hard_cost,
                )
            if not build_hard:
                decline_reason = f"cost_model_declined:{hard_cost.get('reason', 'predicted_base_cheaper')}"
                self._spla_hard_schur_fail(decline_reason)
                decline_kind = str(hard_cost.get("reason", "predicted_base_cheaper"))
                if decline_kind not in {"missing_base_pcg_history", "insufficient_base_pcg_iterations"}:
                    self._spla_arm_hard_schur_decline_cooldown(n=int(n), reason=decline_reason)
                else:
                    self._spla_clear_hard_schur_decline_cooldown()
                return None
            self._spla_clear_hard_schur_decline_cooldown()
            predicted_schur_iters = int(hard_cost.get("schur_iters", maxit_eff) or maxit_eff)
            try:
                solve_iter_slack = float(getattr(self, "spla_hard_schur_solve_iter_slack", 1.5) or 1.5)
            except Exception:
                solve_iter_slack = 1.5
            solve_iter_slack = max(1.0, solve_iter_slack)
            reduced_maxit = max(
                1,
                min(int(maxit_eff), int(math.ceil(float(max(1, predicted_schur_iters)) * solve_iter_slack))),
            )
            self.state["spla_hard_schur_reduced_maxit"] = int(reduced_maxit)
            self.state["spla_hard_schur_solve_iter_slack"] = float(solve_iter_slack)

            if principal_hit:
                AHH0 = cached.undamped_principal.to(device=b.device, dtype=b.dtype).detach().clone().contiguous()
                damping_h = cached.damping_hard.to(device=b.device, dtype=b.real.dtype).detach().clone().contiguous()
                self.state["spla_hard_schur_principal_reuse_count"] = 1
                self.state["spla_hard_schur_undamped_principal_cached"] = True
                self.state["spla_hard_schur_principal_assembly_source"] = "cached_undamped_principal"
                self.state["spla_hard_schur_principal_assembly_columns"] = 0
                self.state["spla_hard_schur_principal_assembly_batches"] = 0
                self.state["spla_hard_schur_principal_column_equivalent_products"] = 0.0
            else:
                t0 = time.perf_counter()
                product_chunk_cols = max(1, int(getattr(self, "spla_hard_schur_product_chunk_cols", 16) or 1))
                self.state["spla_hard_schur_product_chunk_cols"] = int(product_chunk_cols)
                AHH0 = product_ctx.accumulate_principal_normal(
                    hard_idx,
                    include_damping=False,
                    product_chunk_cols=int(product_chunk_cols),
                )
                self.state["spla_hard_schur_product_source"] = str(
                    getattr(product_ctx, "_last_principal_normal_source", product_ctx.source)
                )
                principal_source = str(getattr(product_ctx, "_last_principal_normal_source", product_ctx.source))
                elapsed = 1e3 * (time.perf_counter() - t0)
                self._spla_timing_add("spla_hard_schur_assembly_ms", elapsed)
                self._spla_timing_add("spla_hard_schur_undamped_assembly_ms", elapsed)
                damping_h = damping_diag.index_select(0, hard_idx.to(device=b.device, dtype=torch.long)).contiguous()
                self.state["spla_hard_schur_principal_assembly_count"] = 1
                self.state["spla_hard_schur_undamped_principal_cached"] = False
                self.state["spla_hard_schur_principal_assembly_source"] = str(principal_source)
                self.state["spla_hard_schur_principal_assembly_columns"] = int(hard_idx.numel())
                self.state["spla_hard_schur_principal_assembly_batches"] = int(
                    backend_summary.get("selected_normal_batches", 0)
                    if principal_source == "provider_selected_normal"
                    else backend_summary.get("product_batches", 0)
                    or backend_summary.get("materialized_batches", 0)
                    or 0
                )
                self.state["spla_hard_schur_principal_column_equivalent_products"] = float(
                    self._spla_hard_route_column_equivalent_products(
                        backend_kind=str(backend_summary.get("kind", "")),
                        source=str(principal_source),
                        hard_parameters=int(hard_idx.numel()),
                        selected_normal_batches=int(backend_summary.get("selected_normal_batches", 0) or 0),
                        product_batches=int(backend_summary.get("product_batches", 0) or 0),
                        materialized_batches=int(backend_summary.get("materialized_batches", 0) or 0),
                    )
                )
                if principal_source == "provider_selected_normal":
                    self._spla_update_selected_normal_assembly_history(
                        elapsed_ms=float(elapsed),
                        hard_parameters=int(hard_idx.numel()),
                    )

            t0 = time.perf_counter()
            lam_now = float(self.state.get("lam", 0.0) or 0.0)
            AHH = AHH0
            if lam_now != 0.0:
                AHH = AHH + torch.diag((lam_now * damping_h).to(device=b.device, dtype=b.dtype))
            AHH = 0.5 * (AHH + AHH.mH)
            self.state["spla_hard_schur_damping_refactor_count"] = 1
            self.state["spla_hard_schur_undamped_principal_shape"] = tuple(int(v) for v in AHH0.shape)
            self._spla_timing_add("spla_hard_schur_damping_refactor_ms", 1e3 * (time.perf_counter() - t0))
            probe_relerr, probe_apps = self._spla_validate_hard_principal(
                A_mv,
                AHH,
                hard_idx,
                n=int(n),
                dtype=b.dtype,
                device=b.device,
            )
            self.state["spla_hard_schur_principal_probe_relerr"] = float(probe_relerr)

            t0 = time.perf_counter()
            AHH_sym = 0.5 * (AHH + AHH.mH)
            L, info = torch.linalg.cholesky_ex(AHH_sym)
            if int(info.max().item()) != 0:
                raise RuntimeError("hard_principal_cholesky_failed")
            condition_diag = bool(getattr(self, "spla_hard_schur_condition_diagnostics_enable", False))
            self.state["spla_hard_schur_condition_diagnostics_enable"] = bool(condition_diag)
            if condition_diag:
                evals = torch.linalg.eigvalsh(AHH_sym).real
                emin = float(evals.min().item()) if int(evals.numel()) else float("nan")
                emax = float(evals.max().item()) if int(evals.numel()) else float("nan")
                self.state["spla_hard_schur_condition"] = float(
                    emax / max(emin, float(getattr(self, "tiny", 1e-30)))
                )
            else:
                self.state["spla_hard_schur_condition"] = float("nan")
            self._spla_timing_add("spla_hard_schur_factor_ms", 1e3 * (time.perf_counter() - t0))
            if not principal_hit:
                self._spla_hard_schur_principal_cache = _HardSchurPrincipalCache(
                    cache_key=str(cache_key),
                    selection_key=str(selection_key),
                    linearization_token=str(cache_token),
                    selection=self._spla_hard_schur_clone_selection(selection, device=b.device),
                    hard_indices=hard_idx.detach().clone().contiguous(),
                    complement_indices=comp_idx.detach().clone().contiguous(),
                    undamped_principal=AHH0.detach().clone().contiguous(),
                    damping_hard=damping_h.detach().clone().contiguous(),
                )
                self.state["spla_hard_schur_undamped_principal_cached"] = True
            elif not selection_hit:
                self._spla_hard_schur_principal_cache = _HardSchurPrincipalCache(
                    cache_key=str(cache_key),
                    selection_key=str(selection_key),
                    linearization_token=str(cache_token),
                    selection=self._spla_hard_schur_clone_selection(selection, device=b.device),
                    hard_indices=hard_idx.detach().clone().contiguous(),
                    complement_indices=comp_idx.detach().clone().contiguous(),
                    undamped_principal=AHH0.detach().clone().contiguous(),
                    damping_hard=damping_h.detach().clone().contiguous(),
                )

            t0 = time.perf_counter()
            comp_precond = complement_block_preconditioner(
                blocks,
                selection.complement_block_indices,
                comp_idx,
                dtype=b.dtype,
                device=b.device,
                tiny=float(getattr(self, "tiny", 1e-30)),
            )
            self._spla_timing_add("spla_hard_schur_complement_precond_setup_ms", 1e3 * (time.perf_counter() - t0))

            hard_block_result = self._spla_try_hard_block_route_after_factor(
                A_mv,
                b,
                n=int(n),
                x0=x0,
                rtol_true=float(rtol_true),
                atol=float(atol),
                maxit_eff=int(maxit_eff),
                track=track,
                verbose=False,
                hard_idx=hard_idx,
                comp_idx=comp_idx,
                hard_cholesky=L.detach().contiguous(),
                comp_precond=comp_precond,
                hard_cost=hard_cost,
            )
            if hard_block_result is not None:
                return hard_block_result

            ritz_requested = bool(getattr(self, "spla_hard_schur_ritz_enable", False))
            ritz_build = bool(hard_cost.get("ritz_cost_gate_build", ritz_requested))
            self.state["spla_hard_schur_ritz_cost_gate_build"] = bool(ritz_build)
            self.state["spla_hard_schur_ritz_cost_gate_reason"] = str(
                hard_cost.get("ritz_cost_gate_reason", "not_requested" if not ritz_requested else "not_evaluated")
            )
            ritz_cfg = HardSchurRitzConfig(
                enable=bool(ritz_requested and ritz_build),
                rank_cap=max(0, int(getattr(self, "spla_hard_schur_ritz_rank_cap", 32) or 0)),
                dense_nmax=max(0, int(getattr(self, "spla_generic_ritz_dense_nmax", 128) or 0)),
                oversample=max(0, int(getattr(self, "spla_generic_ritz_oversample", 8) or 0)),
                random_cols=max(0, int(getattr(self, "spla_generic_ritz_random_cols", 0) or 0)),
                sweeps=max(0, int(getattr(self, "spla_generic_ritz_sweeps", 1) or 0)),
                krylov_dim=max(1, int(getattr(self, "spla_generic_ritz_krylov_dim", 64) or 64)),
                theta_low=float(getattr(self, "spla_projected_theta_low", 0.5) or 0.5),
                theta_high=float(getattr(self, "spla_projected_theta_high", 2.0) or 2.0),
                residual_tol=float(getattr(self, "spla_projected_residual_tol", 1e-6) or 1e-6),
                rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                seed=20260625 + int(self.state.get("iter", 0) or 0),
            )
            collision_sidecar = self._spla_build_hard_schur_collision_candidates(
                b,
                n=int(n),
                provs=provs,
                caches=caches,
                hard_idx=hard_idx,
                comp_idx=comp_idx,
                rank_cap=int(getattr(self, "spla_global_candidate_rank_cap", 0) or 0),
            )
            def hard_A(v):
                if torch.is_tensor(v) and v.dim() == 2:
                    return self._linop_matmat(A_mv, v)
                return self._linop_matvec(A_mv, v)

            result = solve_hard_schur_system(
                hard_A,
                b,
                hard_indices=hard_idx,
                complement_indices=comp_idx,
                hard_cholesky=L.detach().contiguous(),
                complement_precond=comp_precond,
                x0=x0,
                initial_residual=initial_residual,
                rtol=float(rtol_true),
                atol=float(atol),
                minit=min(int(minit), int(reduced_maxit)),
                maxit=int(reduced_maxit),
                true_residual_every=int(getattr(self, "spla_hard_schur_true_residual_every", 25) or 0),
                residual_safety_factor=max(
                    1.0,
                    float(getattr(self, "spla_hard_schur_residual_safety_factor", 1.0) or 1.0),
                ),
                tiny=float(getattr(self, "tiny", 1e-30)),
                ritz_config=ritz_cfg,
                collision_candidates=collision_sidecar,
            )
        except Exception as exc:
            self._spla_hard_schur_fail(str(exc))
            return None

        self._spla_timing_add("spla_hard_schur_rhs_reduction_ms", result.rhs_reduction_ms)
        self._spla_timing_add("spla_hard_schur_ritz_setup_ms", result.ritz_setup_ms)
        self._spla_timing_add("spla_hard_schur_matvec_ms", result.matvec_ms)
        self._spla_timing_add("spla_hard_schur_pcg_ms", result.pcg_ms)
        self._spla_timing_add("spla_hard_schur_reconstruction_ms", result.reconstruction_ms)
        self._spla_timing_add("spla_hard_schur_full_residual_ms", result.full_residual_ms)
        self._spla_hard_schur_update_cost_history(result)
        hard_setup_ms = (
            float(self.state.get("spla_hard_schur_assembly_ms_last", 0.0) or 0.0)
            + float(self.state.get("spla_hard_schur_damping_refactor_ms_last", 0.0) or 0.0)
            + float(self.state.get("spla_hard_schur_factor_ms_last", 0.0) or 0.0)
            + float(self.state.get("spla_hard_schur_complement_precond_setup_ms_last", 0.0) or 0.0)
            + float(self.state.get("spla_hard_schur_ritz_setup_ms_last", 0.0) or 0.0)
        )
        self._spla_timing_add("spla_total_setup_ms", hard_setup_ms)
        total_A_apps = int(result.full_A_apps + probe_apps + selection_rhs_A_apps)
        self.state["spla_hard_schur_used"] = True
        self.state["spla_hard_schur_fallback_reason"] = None
        self.state["spla_hard_schur_schur_matvecs"] = int(result.schur_matvecs)
        self.state["spla_hard_schur_schur_matvec_columns"] = int(
            getattr(result, "schur_matvec_columns", result.schur_matvecs)
        )
        self.state["spla_hard_schur_full_A_apps"] = int(total_A_apps)
        self.state["spla_hard_schur_iterations"] = int(result.iterations)
        self.state["spla_hard_schur_recursive_relres"] = float(result.recursive_relres)
        self.state["spla_hard_schur_true_schur_relres"] = float(result.true_schur_relres)
        self.state["spla_hard_schur_full_relres"] = float(result.full_relres)
        self.state["spla_hard_schur_hard_relres"] = float(result.hard_relres)
        self.state["spla_hard_schur_recursive_drift_restarts"] = int(result.recursive_drift_restarts)
        self.state["spla_hard_schur_ritz_enable"] = bool(getattr(self, "spla_hard_schur_ritz_enable", False))
        self.state["spla_hard_schur_ritz_rank_cap"] = int(getattr(self, "spla_hard_schur_ritz_rank_cap", 32) or 0)
        self.state["spla_hard_schur_ritz_rank"] = int(result.ritz_rank)
        self.state["spla_hard_schur_ritz_candidate_rank"] = int(result.ritz_candidate_rank)
        self.state["spla_hard_schur_ritz_rank_after_B"] = int(result.ritz_rank_after_B)
        self.state["spla_hard_schur_ritz_admitted_rank"] = int(result.ritz_admitted_rank)
        self.state["spla_hard_schur_ritz_theta_min"] = result.ritz_theta_min
        self.state["spla_hard_schur_ritz_theta_max"] = result.ritz_theta_max
        self.state["spla_hard_schur_ritz_residual_max"] = result.ritz_residual_max
        self.state["spla_hard_schur_ritz_reason"] = result.ritz_reason
        self.state["spla_hard_schur_ritz_schur_matvecs"] = int(result.ritz_schur_matvecs)
        self.state["spla_hard_schur_ritz_schur_matvec_columns"] = int(
            getattr(result, "ritz_schur_matvec_columns", result.ritz_schur_matvecs)
        )
        self.state["spla_hard_schur_ritz_full_A_apps"] = int(result.ritz_full_A_apps)
        self.state["spla_hard_schur_sidecar_rank"] = int(result.sidecar_rank)
        self.state["spla_hard_schur_collision_candidate_rank_reduced"] = int(result.collision_candidate_rank)
        self.state["spla_hard_schur_collision_rank_after_B"] = int(result.collision_rank_after_B)
        self.state["spla_hard_schur_collision_admitted_rank"] = int(result.collision_admitted_rank)
        self.state["spla_hard_schur_collision_selected_rank"] = int(result.collision_selected_rank)
        self.state["spla_hard_schur_collision_theta_min"] = result.collision_theta_min
        self.state["spla_hard_schur_collision_theta_max"] = result.collision_theta_max
        self.state["spla_hard_schur_collision_residual_max"] = result.collision_residual_max
        if result.collision_reason is not None:
            self.state["spla_hard_schur_collision_reason"] = result.collision_reason
        lifted = result.lifted_sidecar_basis
        if torch.is_tensor(lifted) and lifted.dim() == 2 and int(lifted.shape[1]) > 0:
            self.state["_spla_hard_schur_lifted_sidecar_basis"] = lifted.detach().clone().contiguous()
            self.state["spla_hard_schur_collision_lifted_rank"] = int(result.collision_selected_rank)
        else:
            self.state.pop("_spla_hard_schur_lifted_sidecar_basis", None)
            self.state["spla_hard_schur_collision_lifted_rank"] = 0
        if int(result.collision_selected_rank) > 0:
            branch = "hard_schur_reduced_collision_balancing"
        elif int(result.ritz_rank) > 0:
            branch = "hard_schur_reduced_ritz_balancing"
        else:
            branch = "hard_schur"
        self.state["spla_branch"] = branch
        self.state["spla_r_used"] = int(result.sidecar_rank)
        self.state["spla_balancing_used"] = bool(result.balancing_used)
        relres_cert, final_certified = self._spla_record_final_residual(
            A_mv,
            b,
            result.x,
            rtol=float(rtol_true),
            atol=float(atol),
            route=branch,
        )
        self.state["spla_hard_schur_full_relres"] = float(relres_cert)
        self.state["pcg_its"] = int(result.iterations)
        self.state["pcg_relres"] = float(relres_cert)
        self._last_schur_pcg_its = int(result.iterations)
        self.state["spla_last_schur_pcg_iterations"] = int(result.iterations)
        self._last_pcg_relres = float(relres_cert)
        sidecar_coarse = None
        if torch.is_tensor(lifted) and lifted.dim() == 2 and int(lifted.shape[1]) > 0:
            component_sources = []
            if int(result.collision_selected_rank) > 0:
                component_sources.append("hard_schur_collision")
            if int(result.ritz_rank) > 0:
                component_sources.append("hard_schur_reduced_ritz")
            sidecar_coarse = CoarseSpace(
                Z=lifted.detach().clone().contiguous(),
                AZ=torch.empty_like(lifted),
                theta=None,
                source=branch,
                metadata={
                    "hard_schur_sidecar": True,
                    "hard_parameters": int(self.state.get("spla_hard_schur_hard_parameters", 0) or 0),
                    "sidecar_rank": int(result.sidecar_rank),
                    "component_sources": tuple(component_sources),
                    "coordinate_space": "solve",
                },
            )
        self._spla_record_coarse_space(sidecar_coarse)
        self._spla_set_route_label(
            branch,
            certified=bool(final_certified),
            reason=(
                "hard_schur_reduced_collision"
                if int(result.collision_selected_rank) > 0
                else ("hard_schur_reduced_ritz" if int(result.ritz_rank) > 0 else "hard_schur")
            ),
        )
        self._spla_controller_record_decision(
            "hard_schur",
            "use_hard_schur",
            reason="certified_full_residual",
            hard_parameters=int(self.state.get("spla_hard_schur_hard_parameters", 0) or 0),
            hard_blocks=int(self.state.get("spla_hard_schur_hard_blocks", 0) or 0),
            complement_parameters=int(self.state.get("spla_hard_schur_complement_parameters", 0) or 0),
            ritz_rank=int(result.ritz_rank),
            collision_rank=int(result.collision_selected_rank),
            schur_matvecs=int(result.schur_matvecs),
            full_A_apps=int(total_A_apps),
        )
        if track:
            return result.x, (torch.tensor(int(result.iterations), device=b.device), torch.tensor(float(relres_cert), dtype=b.real.dtype, device=b.device))
        return result.x

    def _pcg_solve_SPLA(
        self, b, *, A=None, matvec=None, M_inv=None, n=None,
        x0=None, rtol=1e-10, atol=0.0, minit=3, maxit=None,
        track=False, verbose=False
    ):
        self._spla_timing_reset_last()
        # 0) Dimensions and operator closure
        if n is None:
            n = int(b.numel())
        A_mv = self._spla_mk_matvec(A, matvec)
        controller = bool(getattr(self, "spla_controller_enable", True))
        unified_controller = bool(getattr(self, "spla_unified_controller_enable", True))
        self.state["spla_controller_enabled"] = controller
        self.state["spla_unified_controller_enabled"] = bool(unified_controller)
        self.state["spla_controller_decisions"] = ()
        self.state["spla_controller_stage"] = None
        self.state["spla_controller_decision"] = None
        self.state["spla_controller_skip_reason"] = None
        self.state["spla_selected_route"] = ""
        self.state["spla_triage_selected_route"] = ""
        self.state["spla_declined_routes_and_reasons"] = ""
        self.state["spla_declined_routes_and_reasons_tuple"] = ()
        self.state["spla_declined_route_count"] = 0
        self.state["spla_proposal_raw_cols_by_source"] = {}
        self.state["spla_proposal_joint_rank"] = 0
        self.state["spla_proposal_retained_rank_by_source"] = {}
        self.state["spla_num_interval_certified_low"] = 0
        self.state["spla_num_interval_certified_high"] = 0
        self.state["spla_thinness_score"] = 0.0
        self.state["spla_localization_score"] = float("nan")
        self.state["spla_optimistic_probe_gain_per_sec"] = float("nan")
        self.state["spla_optimistic_proposal_recycle_enable"] = bool(
            getattr(self, "spla_optimistic_proposal_recycle_enable", False)
        )
        self.state["spla_optimistic_bootstrap_steps"] = int(
            getattr(self, "spla_optimistic_bootstrap_steps", 0) or 0
        )
        self.state["spla_optimistic_bootstrap_active"] = False
        self.state["spla_hard_route_predicted_build_cost"] = float("nan")
        self.state["spla_hard_route_predicted_remaining_cost"] = float("nan")
        self.state["spla_lease_state"] = "off:0"
        self.state["spla_cooldown_state"] = "off:0"
        self.state["spla_model_family"] = str(getattr(self, "spla_model_family", "auto") or "auto")
        self.state["spla_base"] = str(getattr(self, "spla_base", "auto") or "auto")
        self._spla_clear_pending_recycle()
        self.state["spla_one_shot_used"] = False
        self.state["spla_one_shot_label"] = None
        self.state["spla_direct_factorization_used"] = False
        self.state["spla_direct_factorization_eligible"] = False
        self.state["spla_base_pilot_used"] = False
        self.state["spla_base_pilot_converged"] = False
        self.state["spla_base_pilot_iterations"] = 0
        self.state["spla_base_pilot_actual_iters"] = 0
        self.state["spla_base_pilot_estimated_total_iterations"] = 0
        self.state["spla_base_pilot_ms"] = 0.0
        self.state["spla_base_pilot_seconds"] = 0.0
        self.state["spla_base_pilot_residual_slope"] = float("nan")
        self.state["spla_base_pilot_continuation_used"] = False
        self.state["spla_base_pilot_continuation_iterations"] = 0
        self.state["spla_base_pilot_restart_used"] = False
        self.state["spla_base_pilot_predicts_easy"] = False
        self.state["spla_base_pilot_trustworthy_easy"] = False
        self.state["spla_base_pilot_trust_reason"] = ""
        self.state["spla_last_base_pcg_pilot_estimate"] = 0
        self.state["spla_optimistic_decision"] = "not_considered"
        self.state["spla_optimistic_base_actual_history_iters"] = 0
        self.state["spla_optimistic_base_pilot_estimated_iters"] = 0
        self.state["spla_optimistic_trustworthy_base_easy"] = False
        self.state["spla_optimistic_preproposal_skip"] = False
        self.state["spla_optimistic_last_actual_iters"] = int(getattr(self, "_last_optimistic_pcg_its", 0) or 0)
        self.state["spla_optimistic_last_actual_ms"] = float(getattr(self, "_last_optimistic_route_ms", 0.0) or 0.0)
        self.state["spla_optimistic_last_base_ms"] = float(getattr(self, "_last_base_route_ms", 0.0) or 0.0)
        self.state["spla_optimistic_actual_iter_slack"] = float(getattr(self, "spla_optimistic_actual_iter_slack", 1.5) or 1.5)
        self.state["spla_optimistic_actual_win_margin"] = float(getattr(self, "spla_optimistic_actual_win_margin", 0.20) or 0.0)
        self.state["spla_optimistic_watchdog_used"] = False
        self.state["spla_optimistic_watchdog_iterations"] = 0
        self.state["spla_optimistic_watchdog_residual_norm"] = float("nan")
        self.state["spla_optimistic_watchdog_estimated_total_iterations"] = 0
        self.state["spla_optimistic_watchdog_base_predicted_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_optimistic_predicted_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_base_rate_per_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_optimistic_rate_per_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_decision"] = "not_run"
        self.state["spla_optimistic_watchdog_reason"] = ""
        self.state["spla_optimistic_watchdog_abort"] = False
        self.state["spla_optimistic_legacy_budget_enable"] = bool(
            getattr(self, "spla_optimistic_legacy_budget_enable", True)
        )
        self.state["spla_optimistic_budget_eta_score"] = float("nan")
        self.state["spla_optimistic_budget_raw_maxit"] = 0
        self.state["spla_optimistic_budget_cap"] = 0
        self.state["spla_optimistic_budget_effective_maxit"] = 0
        self.state["spla_optimistic_budget_already_iterations"] = 0
        self.state["spla_optimistic_budget_truncated"] = False
        self.state["spla_optimistic_inexact_forcing_enable"] = bool(
            getattr(self, "spla_optimistic_inexact_forcing_enable", True)
        )
        self.state["spla_optimistic_inexact_rtol"] = float(
            getattr(self, "spla_optimistic_inexact_rtol", 1.0) or 1.0
        )
        self.state["spla_optimistic_require_internal_residual"] = bool(
            getattr(self, "spla_optimistic_require_internal_residual", False)
        )
        self.state["spla_optimistic_internal_residual_fallback_used"] = False
        self.state["spla_optimistic_internal_residual_fallback_iterations"] = 0
        self.state["spla_optimistic_internal_residual_fallback_relres"] = float("nan")
        self.state["spla_optimistic_internal_residual_fallback_reason"] = ""
        self.state["spla_optimistic_on_lease_remaining"] = int(
            getattr(self, "_spla_optimistic_on_lease_remaining", 0) or 0
        )
        self.state["spla_optimistic_off_cooldown_remaining"] = int(
            getattr(self, "_spla_optimistic_off_cooldown_remaining", 0) or 0
        )
        self._spla_refresh_triage_lease_state()
        self.state["spla_hard_block_used"] = False
        self.state["spla_hard_block_pilot_used"] = False
        self.state["spla_hard_block_decision"] = "not_considered"
        self.state["spla_route_label"] = ""
        self.state["spla_route_certified"] = False
        self.state["spla_route_reason"] = ""
        self.state["spla_spectral_status"] = "none"
        self.state["spla_route_status"] = ""
        self._spla_set_linear_status("none")
        self._spla_set_step_status("not_evaluated")
        self.state["spla_requested_rtol"] = float(rtol)
        self.state["spla_internal_rtol_eff"] = float("nan")
        self.state["spla_final_requested_rtol"] = float("nan")
        self.state["spla_final_internal_rtol_eff"] = float("nan")
        self.state["spla_final_relative_residual_norm"] = float("nan")
        self.state["spla_final_pass_requested_tolerance"] = False
        self.state["spla_final_pass_internal_tolerance"] = False
        self.state["spla_final_operator_lambda"] = float("nan")
        self.state["spla_final_operator_identity"] = ""
        self.state["spla_final_operator_prior_status"] = "unknown"
        self.state["spla_residual_debt_requested"] = float("nan")
        self.state["spla_residual_debt_internal"] = float("nan")
        self.state["spla_objective_verified_inexact_step"] = False
        self.state["spla_reference_decrease"] = float("nan")
        self.state["spla_model_decrease_inexact_corrected"] = float("nan")
        self.state["spla_model_decrease_residual_correction"] = float("nan")
        self.state["spla_model_decrease_lambda_hDh"] = float("nan")
        self.state["spla_model_decrease_minus_g_dot_h"] = float("nan")
        self.state["spla_line_search_cuts"] = 0
        self.state["spla_product_context_source"] = ""
        self.state["spla_product_context_dense_oracle"] = False
        self.state["spla_product_context_row_count"] = 0
        self.state["spla_product_context_batch_count"] = 0
        self.state["spla_product_context_unavailable_reason"] = None
        self.state["spla_deflated_used"] = False
        self.state["spla_projected_deflated_used"] = False
        self.state["spla_pcg_retry_used"] = False
        self.state["spla_pcg_retry_reason"] = None
        self.state["spla_recycle_used"] = False
        self.state["spla_recycle_candidate_cols"] = 0
        self.state["spla_recycle_sources"] = ()
        self.state["spla_recycle_incompatible"] = False
        self.state["spla_ritz_seed_cols_by_source"] = {}
        self.state["spla_ritz_accepted_recycle_sources_enabled"] = False
        self.state["spla_broad_ritz_seed_cols_by_source"] = {}
        self.state["spla_broad_ritz_accepted_recycle_sources_enabled"] = False
        self.state.pop("_spla_broad_ritz_last_coarse_space", None)
        self.state.pop("_spla_broad_ritz_last_base_precond", None)
        self.state["spla_broad_ritz_base_precond_source"] = ""
        self.state["spla_collision_preflight_used"] = False
        self.state["spla_collision_preflight_reason"] = None
        self.state["spla_collision_preflight_candidate_rank"] = 0
        self.state["spla_collision_preflight_cluster_count"] = 0
        self.state["spla_collision_preflight_opposed_count"] = 0
        self.state["spla_collision_preflight_internal_suppressed"] = 0
        self.state["spla_collision_preflight_cooldown_used"] = False
        self.state["spla_collision_preflight_no_candidate_cooldown_remaining"] = int(
            getattr(self, "_spla_no_candidate_cooldown_remaining", 0) or 0
        )
        self.state["spla_cost_skip_cooldown_remaining"] = int(
            getattr(self, "_spla_cost_skip_cooldown_remaining", 0) or 0
        )
        self.state["spla_collision_preflight_rank_zero_base_requested"] = False
        self.state["spla_exact_block_precheck_used"] = False
        self.state["spla_exact_block_precheck_reason"] = None
        self._spla_reset_hard_schur_state()
        self._spla_store_collision_distance_diagnostics({}, prefix="spla_collision")
        self._spla_store_collision_distance_diagnostics({}, prefix="spla_collision_preflight")
        # Exact original-system relative residual of the returned solution,
        # written by whichever branch accepts a candidate.  _pcg prefers this
        # over the (its, res) stats, which legacy projected branches report
        # in projected sub-solve coordinates.
        self.state["spla_final_relres_exact"] = None

        # 1) Budgets (λ-sensitive)
        _lomj_raw = self.state.get("lam_over_medJ_alg", None)
        lomj = float(_lomj_raw) if _lomj_raw is not None and math.isfinite(float(_lomj_raw)) else 1.0
        tighten = 1.0 / (1.0 + lomj) ** 0.5
        rtol_eff  = float(getattr(self, "spla_rtol_base", 5e-3)) * max(0.25, min(1.0, tighten))
        maxit_cfg = getattr(self, "spla_maxit", None)
        maxit_eff = int(maxit_cfg if maxit_cfg is not None else (maxit if maxit is not None else min(n, 400)))
        balance_mode = self._spla_canonical_mode()
        if balance_mode == "certified":
            rtol_eff = float(rtol)
        self.state["pcg_rtol_alg"] = float(rtol_eff)
        self.state["spla_internal_rtol_eff"] = float(rtol_eff)
        self.state["spla_pcg_maxit_alg"] = int(maxit_eff)

        if balance_mode == "certified":
            direct_result = self._spla_try_direct_factorization_route(
                A_mv,
                b,
                n=int(n),
                x0=x0,
                rtol=float(rtol),
                atol=float(atol),
                track=track,
            )
            if direct_result is not None:
                return direct_result

        generic_enabled = bool(getattr(self, "spla_generic_ritz_fallback", True))
        recycle_enabled = bool(getattr(self, "spla_recycle_enable", False))
        broad_ritz_proposals_enabled = bool(getattr(self, "spla_broad_ritz_proposal_enable", True))
        non_collision_proposals_enabled = bool(
            generic_enabled or recycle_enabled or broad_ritz_proposals_enabled
        )
        hard_schur_enabled = bool(getattr(self, "spla_hard_schur_enable", False))
        hard_schur_pilot: Optional[_HardSchurBasePilot] = None
        plain_route_pilot: Optional[_HardSchurBasePilot] = None
        exact_block_parameter_cap = max(0, int(getattr(self, "spla_exact_block_max_parameters", 0) or 0))
        exact_block_parameter_cap_exceeded = (
            exact_block_parameter_cap > 0 and int(n) > int(exact_block_parameter_cap)
        )
        if (
            hard_schur_enabled
            and not bool(unified_controller)
            and int(n) >= int(getattr(self, "spla_hard_schur_min_parameters", 0) or 0)
        ):
            hard_schur_pilot = self._spla_run_hard_schur_base_pilot(
                A_mv,
                b,
                M_inv=M_inv,
                n=int(n),
                x0=x0,
                rtol=float(rtol),
                atol=float(atol),
                minit=int(minit),
                maxit_eff=int(maxit_eff),
                verbose=verbose,
            )
            if hard_schur_pilot is not None and bool(hard_schur_pilot.converged):
                self._spla_controller_record_decision(
                    "hard_schur_base_pilot",
                    "solved",
                    reason="base_pilot_converged",
                    pilot_iterations=int(hard_schur_pilot.iterations),
                    estimated_total_iterations=int(hard_schur_pilot.estimated_total_iterations),
                )
                return self._spla_return_from_hard_schur_pilot(
                    hard_schur_pilot,
                    A_mv,
                    b,
                    M_inv=M_inv,
                    n=int(n),
                    rtol=float(rtol),
                    atol=float(atol),
                    maxit_eff=int(maxit_eff),
                    track=track,
                    verbose=verbose,
                    route="hard_schur_base_pilot_plain_pcg",
                    reason="base_pilot_converged",
                )

        def _cooldown_ready(remaining_name: str, n_name: str) -> bool:
            try:
                remaining = int(getattr(self, remaining_name, 0) or 0)
            except Exception:
                remaining = 0
            if remaining <= 0:
                return False
            n_prev = getattr(self, n_name, None)
            return n_prev is None or int(n_prev) == int(n)

        no_candidate_ready = _cooldown_ready(
            "_spla_no_candidate_cooldown_remaining",
            "_spla_no_candidate_cooldown_n",
        )
        cost_skip_ready = _cooldown_ready(
            "_spla_cost_skip_cooldown_remaining",
            "_spla_cost_skip_cooldown_n",
        )
        hard_decline_ready = (not hard_schur_enabled) or _cooldown_ready(
            "_spla_hard_schur_decline_cooldown_remaining",
            "_spla_hard_schur_decline_cooldown_n",
        )
        base_hist_for_cooldown = int(self._spla_last_base_pcg_iterations())
        cooldown_break_iters = int(self._spla_cooldown_break_base_iters())
        hard_cooldown_break = (
            bool(hard_schur_enabled)
            and cooldown_break_iters > 0
            and base_hist_for_cooldown >= cooldown_break_iters
        )
        self.state["spla_hard_schur_cooldown_break_base_iters"] = int(cooldown_break_iters)
        self.state["spla_hard_schur_cooldown_break_last_base_iters"] = int(base_hist_for_cooldown)
        self.state["spla_hard_schur_cooldown_broken"] = bool(hard_cooldown_break)
        skip_cost_cooldown = bool(cost_skip_ready)
        skip_no_candidate_cooldown = bool(no_candidate_ready) and not bool(non_collision_proposals_enabled)
        if (
            balance_mode == "certified"
            and bool(getattr(self, "spla_collision_preflight_enable", False))
            and (bool(skip_cost_cooldown) or bool(skip_no_candidate_cooldown))
            and bool(hard_decline_ready)
            and not bool(hard_cooldown_break)
        ):
            if skip_no_candidate_cooldown:
                self._spla_consume_no_candidate_cooldown(n=int(n))
                cooldown_reason = "no_collision_candidates_cooldown"
                route = "geometry_preflight_plain_pcg"
                stage = "geometry_preflight_cooldown"
            else:
                self._spla_consume_cost_skip_cooldown(n=int(n))
                cooldown_reason = "cost_model_skip_cooldown"
                route = "cost_skipped_plain_pcg"
                stage = "cost_model_cooldown"
            if hard_schur_enabled:
                self._spla_consume_hard_schur_decline_cooldown(n=int(n))
                self._spla_hard_schur_fail("cost_model_decline_cooldown")
            self.state["spla_collision_preflight_used"] = True
            self.state["spla_collision_preflight_cooldown_used"] = bool(no_candidate_ready)
            self.state["spla_collision_preflight_reason"] = str(cooldown_reason)
            self.state["spla_collision_preflight_rank_zero_base_requested"] = bool(no_candidate_ready)
            self.state["spla_branch"] = str(route)
            self.state["spla_r_used"] = 0
            self._spla_record_coarse_space(None)
            self._spla_set_route_label(
                str(route),
                certified=False,
                reason=str(cooldown_reason),
            )
            self._spla_controller_record_decision(
                str(stage),
                "skip_spla",
                reason=str(cooldown_reason),
                candidate_rank=0,
                cluster_count=0,
                opposed_count=0,
            )
            if hard_schur_pilot is not None:
                return self._spla_return_from_hard_schur_pilot(
                    hard_schur_pilot,
                    A_mv,
                    b,
                    M_inv=M_inv,
                    n=int(n),
                    rtol=float(rtol),
                    atol=float(atol),
                    maxit_eff=int(maxit_eff),
                    track=track,
                    verbose=verbose,
                    route=str(route),
                    reason=str(cooldown_reason),
                )
            with self._spla_off():
                return self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=M_inv,
                    n=n,
                    x0=x0,
                    rtol=float(rtol),
                    atol=atol,
                    minit=minit,
                    maxit=maxit_eff,
                    track=track,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )

        # 2) Overdamped short-circuit
        M0 = self._spla_maybe_overdamped_precond(A_mv, M_inv, n, b)
        if M0 is not None:
            self.state["spla_branch"] = "overdamped_base"
            self.state["spla_r_used"] = 0
            eta0 = self._spla_directional_defect_from_precond(A_mv, b, M0, label="base_rhs")
            eta0_probe = self._spla_probe_directional_defect_from_precond(
                A_mv, M0, n=n, device=b.device, dtype=b.dtype, label="overdamped_base"
            )
            eta0_score = self._spla_directional_score(eta0, eta0_probe)
            pred0 = self._spla_try_precond_predictor(A_mv, b, M0, label="overdamped_base", eta=eta0, track=track)
            if pred0 is not None:
                return pred0
            return self._spla_pcg_with_retry(
                A_mv, b, M0, n=n, x0=x0, rtol_eff=rtol_eff, atol=atol,
                minit=minit, maxit_eff=maxit_eff, eta_score=eta0_score,
                branch="overdamped_base", track=track, verbose=verbose,
            )

        if (
            balance_mode == "certified"
            and bool(unified_controller)
            and bool(non_collision_proposals_enabled)
            and not bool(exact_block_parameter_cap_exceeded)
        ):
            plain_route_pilot = self._spla_run_base_route_pilot(
                A_mv,
                b,
                M_inv=M_inv,
                n=int(n),
                x0=x0,
                rtol=float(rtol),
                atol=float(atol),
                minit=int(minit),
                maxit_eff=int(maxit_eff),
                verbose=verbose,
            )
            try:
                easy_threshold = max(0, int(getattr(self, "spla_base_pilot_escalate_min_iters", 128) or 0))
            except Exception:
                easy_threshold = 128
            optimistic_bootstrap = bool(self._spla_optimistic_bootstrap_active())
            if plain_route_pilot is not None and bool(plain_route_pilot.converged):
                self._spla_controller_record_decision(
                    "base_pilot",
                    "continue" if optimistic_bootstrap else "solved",
                    reason=(
                        "plain_base_pilot_converged_bootstrap_optimistic"
                        if optimistic_bootstrap
                        else "plain_base_pilot_converged"
                    ),
                    pilot_iterations=int(plain_route_pilot.iterations),
                    estimated_total_iterations=int(plain_route_pilot.estimated_total_iterations),
                    escalate_min_iterations=int(easy_threshold),
                )
                if not optimistic_bootstrap:
                    return self._spla_return_from_base_route_pilot(
                        plain_route_pilot,
                        A_mv,
                        b,
                        M_inv=M_inv,
                        n=int(n),
                        rtol=float(rtol),
                        atol=float(atol),
                        minit=int(minit),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        route="base_pilot_plain_pcg",
                        reason="plain_base_pilot_converged",
                        x0=x0,
                    )
            if (
                plain_route_pilot is not None
                and easy_threshold > 0
                and int(plain_route_pilot.estimated_total_iterations) < int(easy_threshold)
            ):
                trust_easy, trust_reason, trust_details = self._spla_plain_pilot_trustworthy_easy(
                    plain_route_pilot,
                    easy_threshold=int(easy_threshold),
                    maxit_eff=int(maxit_eff),
                )
                self.state["spla_base_pilot_predicts_easy"] = True
                self.state["spla_base_pilot_trustworthy_easy"] = bool(trust_easy)
                self.state["spla_base_pilot_trust_reason"] = str(trust_reason)
                if bool(trust_easy) and not optimistic_bootstrap:
                    self._spla_controller_record_decision(
                        "base_pilot",
                        "skip_spla",
                        reason="plain_base_pilot_predicted_easy",
                        escalate_min_iterations=int(easy_threshold),
                        trust_reason=str(trust_reason),
                        **trust_details,
                    )
                    return self._spla_return_from_base_route_pilot(
                        plain_route_pilot,
                        A_mv,
                        b,
                        M_inv=M_inv,
                        n=int(n),
                        rtol=float(rtol),
                        atol=float(atol),
                        minit=int(minit),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        route="base_pilot_plain_pcg",
                        reason="plain_base_pilot_predicted_easy",
                        x0=x0,
                    )
                self._spla_controller_record_decision(
                    "base_pilot",
                    "continue",
                    reason=(
                        "plain_base_pilot_predicted_easy_bootstrap_optimistic"
                        if optimistic_bootstrap
                        else "plain_base_pilot_predicted_easy_untrusted"
                    ),
                    escalate_min_iterations=int(easy_threshold),
                    trust_reason=str(trust_reason),
                    **trust_details,
                )

        u_source = str(getattr(self, "spla_u_source", "spla") or "spla").lower()
        if u_source in {"auto", "controller"}:
            u_source = "ritz_curvature" if controller else "spla"
        use_ritz_U = u_source in {"ritz", "ritz_curvature", "curvature_ritz", "hybrid_ritz"}
        self.state["spla_u_source"] = "ritz_curvature" if use_ritz_U else "spla"
        use_balancing_precond = bool(getattr(self, "spla_balance_enable", True)) and (
            balance_mode in {"balancing", "balancing_always", "hybrid"}
        )

        # 3) Collect caches once and compute rho_gate (stored in state)
        provs, caches, weights, rho_gate, rho_scale = self._spla_compute_rho()
        prebuilt_base_M_inv = None
        if bool(getattr(self, "spla_hard_schur_enable", False)) and not bool(unified_controller):
            break_hard_decline_cooldown = (
                int(self._spla_cooldown_break_base_iters()) > 0
                and int(self._spla_last_base_pcg_iterations()) >= int(self._spla_cooldown_break_base_iters())
            )
            if (not bool(break_hard_decline_cooldown)) and self._spla_consume_hard_schur_decline_cooldown(n=int(n)):
                self._spla_hard_schur_fail("cost_model_decline_cooldown")
                self._spla_controller_record_decision(
                    "hard_schur",
                    "skip_cooldown",
                    reason="cost_model_decline_cooldown",
                    remaining=int(self.state.get("spla_hard_schur_decline_cooldown_remaining", 0) or 0),
                )
            else:
                if bool(break_hard_decline_cooldown):
                    self._spla_clear_hard_schur_decline_cooldown()
                    self.state["spla_hard_schur_cooldown_break_reason"] = "base_pcg_iterations"
                hard_base_M_inv = self._spla_canonicalize_M_inv(M_inv, A_mv, n, b, provs, caches, weights)
                prebuilt_base_M_inv = hard_base_M_inv
                hard_x0 = hard_schur_pilot.x if hard_schur_pilot is not None else x0
                hard_maxit_eff = int(maxit_eff)
                hard_minit = int(minit)
                if hard_schur_pilot is not None:
                    hard_maxit_eff = max(1, int(maxit_eff) - max(0, int(hard_schur_pilot.iterations)))
                    hard_minit = 0
                hard_result = self._spla_try_hard_schur_solve(
                    A_mv,
                    b,
                    n=int(n),
                    x0=hard_x0,
                    rtol_true=float(rtol),
                    atol=float(atol),
                    minit=int(hard_minit),
                    maxit_eff=int(hard_maxit_eff),
                    track=track,
                    base_M_inv=hard_base_M_inv,
                    provs=provs,
                    caches=caches,
                )
                if hard_result is not None:
                    return hard_result
                self._spla_controller_record_decision(
                    "hard_schur",
                    "continue_controller",
                    reason=str(self.state.get("spla_hard_schur_fallback_reason", "hard_schur_unavailable")),
                )
                if (
                    hard_schur_pilot is not None
                    and not bool(getattr(self, "spla_generic_ritz_fallback", True))
                    and not bool(getattr(self, "spla_recycle_enable", False))
                ):
                    return self._spla_return_from_hard_schur_pilot(
                        hard_schur_pilot,
                        A_mv,
                        b,
                        M_inv=M_inv,
                        n=int(n),
                        rtol=float(rtol),
                        atol=float(atol),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        route="hard_schur_pilot_plain_pcg",
                        reason=str(self.state.get("spla_hard_schur_fallback_reason", "hard_schur_unavailable")),
                    )
        if not provs and not use_ritz_U and balance_mode != "certified":  # nothing segmented and no matrix-free Ritz source
            return self._pcg_solve(b, A=None, matvec=A_mv, M_inv=M_inv, n=n, x0=x0,
                                   rtol=rtol_eff, atol=atol, minit=minit, maxit=maxit_eff,
                                   track=track, verbose=verbose,
                                   flexible=bool(getattr(self, "spla_flexible", False)))

        if (
            balance_mode == "certified"
            and bool(getattr(self, "spla_collision_preflight_enable", False))
            and not bool(non_collision_proposals_enabled)
        ):
            if self._spla_consume_no_candidate_cooldown(n=int(n)):
                skip_preflight, preflight_reason = True, "no_collision_candidates_cooldown"
                self.state["spla_collision_preflight_used"] = True
                self.state["spla_collision_preflight_cooldown_used"] = True
                self.state["spla_collision_preflight_reason"] = str(preflight_reason)
            else:
                with self._spla_timed("spla_collision_detection_ms"):
                    skip_preflight, preflight_reason = self._spla_geometry_preflight_should_skip(
                        n=int(n),
                        dtype=b.dtype,
                        device=b.device,
                        provs=provs,
                        caches=caches,
                    )
            self.state["spla_collision_preflight_reason"] = str(preflight_reason)
            if skip_preflight:
                if str(preflight_reason) != "no_collision_candidates_cooldown":
                    self._spla_arm_no_candidate_cooldown(n=int(n), reason=str(preflight_reason))
                self.state["spla_collision_preflight_rank_zero_base_requested"] = True
                self._spla_controller_record_decision(
                    "geometry_preflight_cooldown"
                    if str(preflight_reason) == "no_collision_candidates_cooldown"
                    else "geometry_preflight",
                    "skip_spla",
                    reason=str(preflight_reason),
                    candidate_rank=int(self.state.get("spla_collision_preflight_candidate_rank", 0) or 0),
                    cluster_count=int(self.state.get("spla_collision_preflight_cluster_count", 0) or 0),
                    opposed_count=int(self.state.get("spla_collision_preflight_opposed_count", 0) or 0),
                )
                self.state["spla_branch"] = "geometry_preflight_plain_pcg"
                self.state["spla_r_used"] = 0
                self._spla_record_coarse_space(None)
                self._spla_set_route_label(
                    "geometry_preflight_plain_pcg",
                    certified=False,
                    reason=str(preflight_reason),
                )
                with self._spla_off():
                    return self._pcg_solve(
                        b,
                        A=None,
                        matvec=A_mv,
                        M_inv=M_inv,
                        n=n,
                        x0=x0,
                        rtol=float(rtol),
                        atol=atol,
                        minit=minit,
                        maxit=maxit_eff,
                        track=track,
                        verbose=verbose,
                        flexible=bool(getattr(self, "spla_flexible", False)),
                    )
            else:
                self._spla_clear_no_candidate_cooldown()

        if balance_mode == "certified":
            skip_exact_setup, exact_setup_reason = self._spla_exact_block_precheck_should_skip(
                n=int(n),
                provs=provs,
            )
            if skip_exact_setup:
                self.state["spla_branch"] = "exact_block_precheck_plain_pcg"
                self.state["spla_r_used"] = 0
                self._spla_record_coarse_space(None)
                self._spla_set_route_label(
                    "exact_block_precheck_plain_pcg",
                    certified=False,
                    reason=str(exact_setup_reason),
                )
                self._spla_controller_record_decision(
                    "exact_block_precheck",
                    "skip_spla",
                    reason=str(exact_setup_reason),
                    n=int(n),
                    parameter_cap=int(getattr(self, "spla_exact_block_max_parameters", 0) or 0),
                    setup_ms_budget=float(getattr(self, "spla_exact_block_setup_ms_budget", 0.0) or 0.0),
                    observed_setup_ms=float(self.state.get("spla_exact_block_setup_ms_observed_last", 0.0) or 0.0),
                )
                return self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=M_inv,
                    n=n,
                    x0=x0,
                    rtol=float(rtol),
                    atol=atol,
                    minit=minit,
                    maxit=maxit_eff,
                    track=track,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )

        # 4) Base inverse B^{-1} (either canonicalized caller precond, or Jacobi).
        # In the unified controller this cheap route pilot is intentionally
        # before geometry/proposal setup; an easy base solve should not pay for
        # collision scans or Ritz candidate construction.
        base_M_inv = (
            prebuilt_base_M_inv
            if prebuilt_base_M_inv is not None
            else self._spla_canonicalize_M_inv(M_inv, A_mv, n, b, provs, caches, weights)
        )

        if balance_mode == "certified" and bool(unified_controller):
            hard_schur_pilot = self._spla_run_base_route_pilot(
                A_mv,
                b,
                M_inv=base_M_inv,
                n=int(n),
                x0=x0,
                rtol=float(rtol),
                atol=float(atol),
                minit=int(minit),
                maxit_eff=int(maxit_eff),
                verbose=verbose,
            )
            if hard_schur_pilot is not None and bool(hard_schur_pilot.converged):
                optimistic_bootstrap = bool(self._spla_optimistic_bootstrap_active())
                self._spla_controller_record_decision(
                    "base_pilot",
                    "continue" if optimistic_bootstrap else "solved",
                    reason=(
                        "base_pilot_converged_bootstrap_optimistic"
                        if optimistic_bootstrap
                        else "base_pilot_converged"
                    ),
                    pilot_iterations=int(hard_schur_pilot.iterations),
                    estimated_total_iterations=int(hard_schur_pilot.estimated_total_iterations),
                )
                if not optimistic_bootstrap:
                    return self._spla_return_from_base_route_pilot(
                        hard_schur_pilot,
                        A_mv,
                        b,
                        M_inv=base_M_inv,
                        n=int(n),
                        rtol=float(rtol),
                        atol=float(atol),
                        minit=int(minit),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        route="base_pilot_block_pcg",
                        reason="base_pilot_converged",
                        x0=x0,
                    )
            try:
                easy_threshold = max(0, int(getattr(self, "spla_base_pilot_escalate_min_iters", 128) or 0))
            except Exception:
                easy_threshold = 128
            optimistic_bootstrap = bool(self._spla_optimistic_bootstrap_active())
            if (
                hard_schur_pilot is not None
                and plain_route_pilot is None
                and easy_threshold > 0
                and int(hard_schur_pilot.estimated_total_iterations) < int(easy_threshold)
            ):
                self._spla_controller_record_decision(
                    "base_pilot",
                    "continue" if optimistic_bootstrap else "skip_spla",
                    reason=(
                        "base_pilot_predicted_easy_bootstrap_optimistic"
                        if optimistic_bootstrap
                        else "base_pilot_predicted_easy"
                    ),
                    pilot_iterations=int(hard_schur_pilot.iterations),
                    estimated_total_iterations=int(hard_schur_pilot.estimated_total_iterations),
                    escalate_min_iterations=int(easy_threshold),
                )
                if not optimistic_bootstrap:
                    return self._spla_return_from_base_route_pilot(
                        hard_schur_pilot,
                        A_mv,
                        b,
                        M_inv=base_M_inv,
                        n=int(n),
                        rtol=float(rtol),
                        atol=float(atol),
                        minit=int(minit),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        route="base_pilot_block_pcg",
                        reason="base_pilot_predicted_easy",
                        x0=x0,
                    )

        if (
            balance_mode == "certified"
            and bool(getattr(self, "spla_collision_preflight_enable", False))
            and bool(non_collision_proposals_enabled)
            and not bool(unified_controller)
        ):
            if (
                not bool(non_collision_proposals_enabled)
                and self._spla_consume_no_candidate_cooldown(n=int(n))
            ):
                skip_preflight, preflight_reason = True, "no_collision_candidates_cooldown"
                self.state["spla_collision_preflight_used"] = True
                self.state["spla_collision_preflight_cooldown_used"] = True
                self.state["spla_collision_preflight_reason"] = str(preflight_reason)
            else:
                with self._spla_timed("spla_collision_detection_ms"):
                    skip_preflight, preflight_reason = self._spla_geometry_preflight_should_skip(
                        n=int(n),
                        dtype=b.dtype,
                        device=b.device,
                        provs=provs,
                        caches=caches,
                    )
            self.state["spla_collision_preflight_reason"] = str(preflight_reason)
            if skip_preflight:
                if str(preflight_reason) != "no_collision_candidates_cooldown":
                    self._spla_arm_no_candidate_cooldown(n=int(n), reason=str(preflight_reason))
                self.state["spla_collision_preflight_rank_zero_base_requested"] = True
                self._spla_controller_record_decision(
                    "geometry_preflight_cooldown"
                    if str(preflight_reason) == "no_collision_candidates_cooldown"
                    else "geometry_preflight",
                    "skip_spla",
                    reason=str(preflight_reason),
                    candidate_rank=int(self.state.get("spla_collision_preflight_candidate_rank", 0) or 0),
                    cluster_count=int(self.state.get("spla_collision_preflight_cluster_count", 0) or 0),
                    opposed_count=int(self.state.get("spla_collision_preflight_opposed_count", 0) or 0),
                )
                if not bool(non_collision_proposals_enabled):
                    self.state["spla_branch"] = "geometry_preflight_plain_pcg"
                    self.state["spla_r_used"] = 0
                    self._spla_record_coarse_space(None)
                    self._spla_set_route_label(
                        "geometry_preflight_plain_pcg",
                        certified=False,
                        reason=str(preflight_reason),
                    )
                    if hard_schur_pilot is not None:
                        return self._spla_return_from_base_route_pilot(
                            hard_schur_pilot,
                            A_mv,
                            b,
                            M_inv=base_M_inv,
                            n=int(n),
                            rtol=float(rtol),
                            atol=float(atol),
                            minit=int(minit),
                            maxit_eff=int(maxit_eff),
                            track=track,
                            verbose=verbose,
                            route="geometry_preflight_plain_pcg",
                            reason=str(preflight_reason),
                            x0=x0,
                        )
                    with self._spla_off():
                        return self._pcg_solve(
                            b,
                            A=None,
                            matvec=A_mv,
                            M_inv=M_inv,
                            n=n,
                            x0=x0,
                            rtol=float(rtol),
                            atol=atol,
                            minit=minit,
                            maxit=maxit_eff,
                            track=track,
                            verbose=verbose,
                            flexible=bool(getattr(self, "spla_flexible", False)),
                        )
            else:
                self._spla_clear_no_candidate_cooldown()

        eta_base = self._spla_directional_defect_from_precond(A_mv, b, base_M_inv, label="base_rhs")
        eta_base_probe = self._spla_probe_directional_defect_from_precond(
            A_mv, base_M_inv, n=n, device=b.device, dtype=b.dtype, label="base"
        )
        eta_base_score = self._spla_directional_score(eta_base, eta_base_probe)
        if eta_base is not None:
            self.state["spla_controller_eta_base"] = float(eta_base)
        self.state["spla_controller_eta_base_probe"] = None if eta_base_probe is None else float(eta_base_probe)
        self.state["spla_controller_eta_base_score"] = eta_base_score if math.isfinite(eta_base_score) else None
        self._spla_maybe_compute_overlap_certificate(n=n, dtype=b.dtype, device=b.device)

        mode = balance_mode
        if mode == "certified":
            rtol_true = max(float(rtol), float(getattr(self, "vtiny", 1e-30)))
            return self._spla_certified_balancing_solve(
                A_mv,
                b,
                n=int(n),
                x0=x0,
                rtol_true=rtol_true,
                atol=atol,
                minit=minit,
                maxit_eff=maxit_eff,
                track=track,
                verbose=verbose,
                provs=provs,
                caches=caches,
                base_M_inv=base_M_inv,
                eta_base_score=eta_base_score,
                plain_M_inv=M_inv,
                base_pilot=hard_schur_pilot if bool(unified_controller) else None,
                plain_base_pilot=plain_route_pilot if bool(unified_controller) else None,
            )

        pred_base = self._spla_try_precond_predictor(A_mv, b, base_M_inv, label="base", eta=eta_base, track=track)
        if pred_base is not None:
            self.state["spla_r_used"] = 0
            return pred_base

        legacy_optimistic_low_rank = bool(getattr(self, "spla_legacy_optimistic_low_rank", False))
        collision_coarse_space = (
            self._spla_build_collision_coarse_space(
                A_mv,
                b,
                provs,
                caches,
                force=mode in {"balancing", "balancing_always"},
            )
            if (use_balancing_precond and not legacy_optimistic_low_rank) else None
        )
        if mode == "base":
            self.state["spla_r_used"] = 0
            return self._spla_pcg_with_retry(
                A_mv, b, base_M_inv, n=n, x0=x0, rtol_eff=rtol_eff, atol=atol,
                minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                branch="base", track=track, verbose=verbose,
            )

        if mode in {"balancing", "balancing_always"}:
            coarse_space = collision_coarse_space
            if coarse_space is None and use_ritz_U:
                with self._spla_timed("spla_ritz_setup_ms"):
                    _U_bal, base_M_inv_r, ritz_info, coarse_space = self._spla_build_ritz_curvature_U(
                        A_mv,
                        b,
                        n,
                        r_target=max(1, int(getattr(self, "spla_rank", 1) or 1)),
                        provs_caches=(provs, caches),
                        return_coarse=True,
                    )
                self._spla_record_ritz_info(ritz_info)
                if base_M_inv_r is not None:
                    base_M_inv = base_M_inv_r
            if coarse_space is None:
                coarse_space = self._spla_build_high_rho_coarse_space(
                    A_mv, b, base_M_inv, force=True, reason="mode"
                )
                coarse_space = self._spla_certify_existing_coarse_space(
                    A_mv, b, coarse_space, source="high_participation"
                )
            elif coarse_space is not collision_coarse_space:
                coarse_space = self._spla_certify_existing_coarse_space(
                    A_mv, b, coarse_space, source=str(coarse_space.source)
                )
            self._spla_record_coarse_space(coarse_space)
            balancing_precond = self._spla_make_balancing_precond(A_mv, base_M_inv, coarse_space)
            if balancing_precond is not None:
                if bool(getattr(self, "spla_legacy_optimistic_low_rank", False)):
                    self._spla_set_route_label(
                        "legacy_optimistic_low_rank_balancing",
                        certified=False,
                        reason=str(coarse_space.source if coarse_space is not None else "legacy_balancing"),
                    )
                x0_bal = self._spla_balancing_correct_x0(A_mv, b, x0, balancing_precond)
                self.state["spla_r_used"] = 0
                return self._spla_pcg_with_retry(
                    A_mv, b, balancing_precond, n=n, x0=x0_bal, rtol_eff=rtol_eff, atol=atol,
                    minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                    branch="balancing_mode", track=track, verbose=verbose,
                )
            self.state["spla_balancing_fallback"] = self.state.get("spla_balancing_fallback", "no_coarse_space")
            self.state["spla_r_used"] = 0
            return self._spla_pcg_with_retry(
                A_mv, b, base_M_inv, n=n, x0=x0, rtol_eff=rtol_eff, atol=atol,
                minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                branch="balancing_base_fallback", track=track, verbose=verbose,
            )

        # --- 5) Optional high-ρ/eta deflation before Woodbury
        use_highrho_preU  = bool(getattr(self, "spla_use_highrho_preU",  False))
        use_highrho_postU = bool(getattr(self, "spla_use_highrho_postU", True))
        hi_thr = float(getattr(self, "spla_rho_high_thresh", float("inf")))
        rho_gate = self.state.get("spla_rho_gate", self.state.get("spla_rho_hat", rho_gate))
        if rho_gate is not None:
            self.state["spla_rho_gate_pre"] = float(rho_gate)
            self.state["spla_rho_gate"] = float(rho_gate)
        eta_deflate = float(getattr(self, "spla_eta_deflate", 0.80) or 0.80)
        eta_pre_high = math.isfinite(eta_base_score) and eta_base_score >= eta_deflate
        high_rho_pre = rho_gate is not None and float(rho_gate) >= hi_thr
        if (use_highrho_preU and mode in {"balancing", "balancing_always", "hybrid"}
            and (high_rho_pre or (controller and bool(getattr(self, "spla_deflate_on_eta", True)) and eta_pre_high))):
            self.state["spla_branch"] = "high_rho_preU"
            if bool(getattr(self, "spla_legacy_projected_deflation", False)):
                x_try = self._spla_maybe_high_rho_deflation(
                    A_mv, b, base_M_inv, rtol_eff, maxit_eff, track,
                    verbose, force=bool(eta_pre_high), reason="pre_eta" if eta_pre_high else "pre_rho"
                )
                if x_try is not None:
                    x_val, stats = self._spla_unwrap_candidate(x_try, track=track)
                    relres, q = self._spla_candidate_metrics(A_mv, b, x_val)
                    self.state["spla_high_rho_q"] = q
                    self.state["spla_high_rho_relres"] = relres
                    if self._spla_candidate_is_acceptable(A_mv, b, x_val, rtol_eff):
                        return (x_val, stats) if track else x_val
                    self.state["spla_high_rho_rejected"] = True
                    self.state["spla_branch"] = "high_rho_preU_rejected"
                    self.state["spla_deflated_used"] = False
            else:
                coarse = self._spla_build_high_rho_coarse_space(
                    A_mv, b, base_M_inv, force=bool(eta_pre_high),
                    reason="pre_eta" if eta_pre_high else "pre_rho"
                )
                coarse = self._spla_certify_existing_coarse_space(
                    A_mv, b, coarse, source="high_participation"
                )
                balancing_precond = self._spla_make_balancing_precond(A_mv, base_M_inv, coarse)
                if balancing_precond is not None:
                    x0_bal = self._spla_balancing_correct_x0(A_mv, b, x0, balancing_precond)
                    return self._spla_pcg_with_retry(
                        A_mv, b, balancing_precond, n=n, x0=x0_bal, rtol_eff=rtol_eff, atol=atol,
                        minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                        branch="balancing_preU", track=track, verbose=verbose,
                    )

        # Low gate-participation heuristic: require directional diagnostics before using it.
        if provs and rho_gate is not None:
            try:
                rho = float(rho_gate)
                scale = max(1.0, float(rho_scale))
                rho_norm = rho / scale
                self.state["spla_rho_norm"] = float(rho_norm)
                rho_abs_thr = max(0.0, float(getattr(self, "spla_rho_thresh", 0.0) or 0.0))
                rho_rel_thr = max(0.0, float(getattr(self, "spla_rho_thresh_rel", 0.0) or 0.0))
                low_by_abs = rho_abs_thr > 0.0 and rho < rho_abs_thr
                low_by_rel = rho_rel_thr > 0.0 and rho_norm < rho_rel_thr
                eta_base_ok = float(getattr(self, "spla_eta_base_ok", 0.75) or 0.75)
                eta_ok = math.isfinite(float(eta_base_score)) and eta_base_score <= eta_base_ok
                if (low_by_abs or low_by_rel) and (eta_ok or not controller):
                    self.state["spla_branch"] = "low_rho_base"
                    self.state["spla_low_rho_reason"] = "abs" if low_by_abs else "rel"
                    self.state["spla_r_used"] = 0
                    return self._spla_pcg_with_retry(
                        A_mv, b, base_M_inv, n=n, x0=x0, rtol_eff=rtol_eff, atol=atol,
                        minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                        branch="low_rho_base", track=track, verbose=verbose,
                    )
                if (low_by_abs or low_by_rel) and controller and not eta_ok:
                    self.state["spla_low_rho_reason"] = "eta_base_high"
            except Exception:
                pass

        # --- 6) Grow Woodbury U until the measured defect is small enough or ranks saturate.
        eta_target = float(getattr(self, "spla_eta_target", 0.35) or 0.35)
        eta_pcg_ok = float(getattr(self, "spla_eta_pcg_ok", 0.65) or 0.65)
        ranks = self._spla_rank_schedule(n)
        best = None
        tried = []
        last_cols = -1
        coarse_only_space = None
        for r_target in ranks:
            U_in_solve_space = False
            coarse_space = None
            if use_ritz_U:
                with self._spla_timed("spla_ritz_setup_ms"):
                    U, base_M_inv_r, ritz_info, coarse_space = self._spla_build_ritz_curvature_U(
                        A_mv, b, n, r_target=int(r_target), provs_caches=(provs, caches),
                        return_coarse=True,
                    )
                self._spla_record_ritz_info(ritz_info)
                if base_M_inv_r is not None:
                    base_M_inv = base_M_inv_r
                U_in_solve_space = U is not None
                if collision_coarse_space is not None:
                    coarse_space = collision_coarse_space
            else:
                U = self._spla_build_U(int(r_target), provs_caches=(provs, caches))
                coarse_space = collision_coarse_space

            U = self._spla_localize_and_scale_U(U, n, U_in_solve_space=U_in_solve_space)
            if U is None or U.numel() == 0:
                if use_ritz_U and coarse_space is not None:
                    self._spla_record_coarse_space(coarse_space)
                    coarse_only_space = coarse_space
                tried.append((int(r_target), None, None, None))
                continue
            r_cols = int(U.shape[1])
            if controller and r_cols == last_cols:
                break
            last_cols = r_cols

            precond_try = self._spla_make_woodbury(base_M_inv, U)
            eta_rhs = self._spla_directional_defect_from_precond(A_mv, b, precond_try, label=f"rhs_r{r_cols}")
            eta_probe = self._spla_probe_directional_defect_from_precond(
                A_mv, precond_try, n=n, device=b.device, dtype=b.dtype, label=f"r{r_cols}"
            )
            eta_score = self._spla_directional_score(eta_rhs, eta_probe)
            tried.append((
                r_cols,
                None if eta_rhs is None else float(eta_rhs),
                None if eta_probe is None else float(eta_probe),
                None if not math.isfinite(eta_score) else float(eta_score),
            ))
            self.state["spla_controller_rank_trials"] = tuple(tried)
            cand = (eta_score, eta_rhs, eta_probe, U, precond_try, r_cols, coarse_space)
            if best is None or cand[0] < best[0]:
                best = cand

            pred_try = self._spla_try_precond_predictor(A_mv, b, precond_try, label=f"r{r_cols}", eta=eta_rhs, track=track)
            if pred_try is not None:
                self._spla_record_coarse_space(coarse_space)
                self.state["spla_r_used"] = r_cols
                self.state["spla_controller_rank_selected"] = r_cols
                self.state["spla_controller_eta_selected"] = None if eta_rhs is None else float(eta_rhs)
                self.state["spla_controller_eta_probe_selected"] = None if eta_probe is None else float(eta_probe)
                self.state["spla_controller_eta_score_selected"] = None if not math.isfinite(eta_score) else float(eta_score)
                return pred_try

            if (not controller) or eta_score <= eta_target:
                break

        self.state["spla_controller_rank_trials"] = tuple(tried)
        if best is None:
            if coarse_only_space is not None and coarse_only_space is not collision_coarse_space:
                coarse_only_space = self._spla_certify_existing_coarse_space(
                    A_mv, b, coarse_only_space, source=str(coarse_only_space.source)
                )
            self._spla_record_coarse_space(coarse_only_space)
            balancing_precond = (
                self._spla_make_balancing_precond(A_mv, base_M_inv, coarse_only_space)
                if use_balancing_precond else None
            )
            if balancing_precond is not None:
                x0_bal = self._spla_balancing_correct_x0(A_mv, b, x0, balancing_precond)
                self.state["spla_branch"] = "balancing_base"
                self.state["spla_r_used"] = 0
                return self._spla_pcg_with_retry(
                    A_mv, b, balancing_precond, n=n, x0=x0_bal, rtol_eff=rtol_eff, atol=atol,
                    minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                    branch="balancing_base", track=track, verbose=verbose,
                )
            self.state["spla_branch"] = "plain_pcg"
            self.state["spla_r_used"] = 0
            return self._spla_pcg_with_retry(
                A_mv, b, base_M_inv, n=n, x0=x0, rtol_eff=rtol_eff, atol=atol,
                minit=minit, maxit_eff=maxit_eff, eta_score=eta_base_score,
                branch="plain_pcg", track=track, verbose=verbose,
            )

        eta_score, eta_rhs, eta_probe, U, precond, r_selected, coarse_space = best
        if coarse_space is not None and coarse_space is not collision_coarse_space:
            coarse_space = self._spla_certify_existing_coarse_space(
                A_mv, b, coarse_space, source=str(coarse_space.source)
            )
        self._spla_record_coarse_space(coarse_space)
        balancing_precond = (
            self._spla_make_balancing_precond(A_mv, precond, coarse_space)
            if use_balancing_precond else None
        )
        if balancing_precond is not None:
            precond = balancing_precond
            x0 = self._spla_balancing_correct_x0(A_mv, b, x0, balancing_precond)
        self.state["spla_r_used"] = int(r_selected)
        self.state["spla_controller_rank_selected"] = int(r_selected)
        self.state["spla_controller_eta_target"] = float(eta_target)
        self.state["spla_controller_eta_selected"] = None if eta_rhs is None else float(eta_rhs)
        self.state["spla_controller_eta_probe_selected"] = None if eta_probe is None else float(eta_probe)
        self.state["spla_controller_eta_score_selected"] = None if not math.isfinite(eta_score) else float(eta_score)
        if eta_rhs is not None:
            self.state["spla_rhs_eta_dir"] = float(eta_rhs)
            self.state["spla_rhs_directional_defect"] = float(eta_rhs)
            self.state["spla_rhs_relres_minv"] = float(eta_rhs)
            self.state["spla_rhs_kappa_proxy"] = None
            self.state["spla_rhs_eta_eff"] = None
            self.state["spla_rhs_kappa_bound"] = None

        high_eta = math.isfinite(float(eta_score)) and float(eta_score) >= eta_deflate
        high_rho = self._spla_is_high_rho()
        attempted_deflate = False
        do_aug_deflate = (
            mode == "hybrid"
            and (
                high_eta
                or high_rho
                or (math.isfinite(float(eta_score)) and float(eta_score) > eta_pcg_ok)
                or (controller and bool(getattr(self, "spla_deflate_on_eta", True)) and high_eta)
            )
        )
        if do_aug_deflate and (use_highrho_postU or high_eta or high_rho):
            attempted_deflate = True
            self.state["spla_branch"] = "balancing_eta_postU" if high_eta else "balancing_rho_postU"
            if bool(getattr(self, "spla_legacy_projected_deflation", False)):
                res = self._spla_maybe_high_rho_deflation(
                    A_mv, b, precond, rtol_eff, maxit_eff, track, verbose,
                    force=bool(high_eta or mode in {"balancing", "balancing_always"}),
                    extra_cols=U,
                    reason="eta" if high_eta else "rho",
                )
                if res is not None:
                    x_val, stats = self._spla_unwrap_candidate(res, track=track)
                    relres, q = self._spla_candidate_metrics(A_mv, b, x_val)
                    self.state["spla_deflated_relres"] = relres
                    self.state["spla_deflated_q"] = q
                    if self._spla_candidate_is_acceptable(A_mv, b, x_val, rtol_eff):
                        return (x_val, stats) if track else x_val
                    self.state["spla_deflated_rejected"] = True
                    self.state["spla_deflated_used"] = False
            else:
                coarse = self._spla_build_high_rho_coarse_space(
                    A_mv,
                    b,
                    precond,
                    force=bool(high_eta or mode in {"balancing", "balancing_always"}),
                    extra_cols=U,
                    reason="eta" if high_eta else "rho",
                )
                coarse = self._spla_certify_existing_coarse_space(
                    A_mv, b, coarse, source="high_participation"
                )
                balancing_precond = self._spla_make_balancing_precond(A_mv, precond, coarse)
                if balancing_precond is not None:
                    precond = balancing_precond
                    x0 = self._spla_balancing_correct_x0(A_mv, b, x0, balancing_precond)

        # --- 7) Default PCG with the selected Woodbury preconditioner.
        pcg_result = self._spla_pcg_with_retry(
            A_mv, b, precond, n=n, x0=x0, rtol_eff=rtol_eff, atol=atol,
            minit=minit, maxit_eff=maxit_eff, eta_score=eta_score,
            branch=(
                "balancing_controller" if isinstance(precond, _BalancingPrecond)
                else ("woodbury_controller" if controller else "woodbury_only")
            ),
            track=True, verbose=verbose,
        )
        x_pcg, _stats_pcg = pcg_result
        relres_pcg, _q_pcg = self._spla_candidate_metrics(A_mv, b, x_pcg)
        self.state["spla_final_relres_exact"] = float(relres_pcg)
        fac = float(getattr(self, "spla_stall_relres_factor", 5.0) or 5.0)
        if (
            controller
            and mode == "hybrid"
            and not attempted_deflate
            and bool(getattr(self, "spla_retry_on_stall", True))
            and math.isfinite(relres_pcg)
            and relres_pcg > fac * float(rtol_eff)
        ):
            self.state["spla_pcg_retry_reason"] = "post_pcg_balancing"
            if bool(getattr(self, "spla_legacy_projected_deflation", False)):
                res = self._spla_maybe_high_rho_deflation(
                    A_mv, b, precond, rtol_eff, maxit_eff, track, verbose,
                    force=True, extra_cols=U, reason="stall",
                )
                if res is not None:
                    x_val, stats = self._spla_unwrap_candidate(res, track=track)
                    if self._spla_candidate_is_acceptable(A_mv, b, x_val, rtol_eff):
                        return (x_val, stats) if track else x_val
            else:
                coarse = self._spla_build_high_rho_coarse_space(
                    A_mv, b, precond, force=True, extra_cols=U, reason="stall"
                )
                coarse = self._spla_certify_existing_coarse_space(
                    A_mv, b, coarse, source="high_participation"
                )
                balancing_precond = self._spla_make_balancing_precond(A_mv, precond, coarse)
                if balancing_precond is not None:
                    x0_bal = self._spla_balancing_correct_x0(A_mv, b, x_pcg, balancing_precond)
                    return self._spla_pcg_with_retry(
                        A_mv, b, balancing_precond, n=n, x0=x0_bal, rtol_eff=rtol_eff, atol=atol,
                        minit=minit, maxit_eff=maxit_eff, eta_score=eta_score,
                        branch="balancing_stall_retry", track=track, verbose=verbose,
                    )

        return pcg_result if track else x_pcg

    def _spla_is_high_rho(self) -> bool:
        """Decide if high gate participation or stalling should trigger balancing."""
        st = self.state
        rho_gate = st.get("spla_rho_gate", st.get("spla_rho_hat", None))
        high_by_rho = (isinstance(rho_gate, (int, float)) and math.isfinite(rho_gate)
                       and (rho_gate >= float(getattr(self, "spla_rho_high_thresh", 8.0))))
        # Stall heuristic: hit maxit and relres >> rtol
        its = int(getattr(self, "_last_pcg_its", -1))
        relres = float(getattr(self, "_last_pcg_relres", float("nan")))
        rtol = float(st.get("pcg_rtol_alg", getattr(self, "spla_rtol_base", 1e-2)))
        fac = float(getattr(self, "spla_stall_relres_factor", 5.0))
        high_by_stall = (its > 0 and relres == relres and relres > fac * rtol)  # (relres==relres) checks finite
        return bool(getattr(self, "spla_high_rho_mode", True) and (high_by_rho or high_by_stall))
