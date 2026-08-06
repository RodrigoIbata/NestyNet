# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import contextlib
import hashlib
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import torch

from nestynet.optimizer import registry
from nestynet.optimizer.evidence import EvidenceController

if TYPE_CHECKING:
    from nestynet.optimizer.predictive_lm.spla_geometry import AtomicHingeDescriptor


class GaugeController:
    """First-class coordinator for canonical anchors and structural damping.

    This facade keeps the segment lifecycle hooks in one place while delegating
    evidence-specific work to ``EvidenceController`` when evidence mode is enabled.
    """

    def __init__(self, optimizer, *, evidence_controller: EvidenceController | None = None) -> None:
        self.optimizer = optimizer
        self.evidence_controller = evidence_controller
        self._spla_gauge_base_A_eq = None
        self._spla_gauge_base_b_eq = None
        self._spla_gauge_last_signature = None

    @property
    def cfg(self):
        ctrl = self.evidence_controller
        return None if ctrl is None else ctrl.cfg

    @property
    def state(self):
        ctrl = self.evidence_controller
        return None if ctrl is None else ctrl.state

    @property
    def enabled(self) -> bool:
        return self.evidence_controller is not None

    def augmented_modules(self, residual_modules):
        ctrl = self.evidence_controller
        if ctrl is None:
            return list(residual_modules)
        return ctrl.augmented_modules(residual_modules)

    def activation_ranking_enabled(self) -> bool:
        cfg = self.cfg
        return bool(cfg is not None and getattr(cfg, "activation_ranking_enabled", False))

    def prune_enabled(self) -> bool:
        cfg = self.cfg
        return bool(cfg is not None and getattr(cfg, "prune_enabled", False))

    def on_active_segments_changed(self, active_indices) -> None:
        ctrl = self.evidence_controller
        if ctrl is not None:
            ctrl.on_active_segments_changed(active_indices)

    def on_segments_initialized(self, indices, canonical_info: dict[str, Any] | None = None) -> None:
        if canonical_info is not None:
            self.optimizer.state["gauge_last_canonical_info"] = canonical_info
        ctrl = self.evidence_controller
        if ctrl is not None:
            ctrl.on_segments_initialized(indices, canonical_info=canonical_info)

    def capture_prior_anchors(self, indices=None, **kwargs) -> None:
        canonical_info = kwargs.get("canonical_info", None)
        if canonical_info is not None:
            self.optimizer.state["gauge_last_canonical_info"] = canonical_info
        ctrl = self.evidence_controller
        if ctrl is None:
            raise RuntimeError("capture_prior_anchors requires evidence mode to be enabled")
        ctrl.capture_prior_anchors(indices, **kwargs)

    def on_segment_reseeded(self, seg_idx: int) -> None:
        ctrl = self.evidence_controller
        if ctrl is not None:
            ctrl.on_segment_reseeded(int(seg_idx))

    def after_step(self, *, accepted: bool) -> bool:
        changed = False
        if bool(accepted):
            changed = bool(self._run_provider_post_accept_hooks())
            changed = bool(self.refresh_after_accepted_update()) or changed
        ctrl = self.evidence_controller
        if ctrl is not None:
            changed = bool(ctrl.after_step(accepted=bool(accepted))) or changed
        return changed

    def _run_provider_post_accept_hooks(self) -> bool:
        """Run exact provider retractions after an accepted nonlinear update."""
        opt = self.optimizer
        state = getattr(opt, "state", None)
        roots = []
        for rm in getattr(opt, "residual_modules", ()) or ():
            roots.extend(list(getattr(rm, "providers", ()) or ()))

        stack = list(roots)
        seen: set[int] = set()
        changed = False
        records = []
        while stack:
            obj = stack.pop()
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))

            hook = getattr(obj, "after_accepted_step_", None)
            if callable(hook):
                try:
                    hook_changed = bool(hook())
                    changed = hook_changed or changed
                    records.append({"provider": type(obj).__name__, "changed": hook_changed})
                except Exception as exc:
                    records.append({"provider": type(obj).__name__, "changed": False, "error": str(exc)})
                    raise

            for name in (
                "provider", "pot", "model", "module", "_model", "inner",
                "stage0", "stage1", "up", "down",
            ):
                child = getattr(obj, name, None)
                if child is not None:
                    stack.append(child)
            for name in ("_stages", "leaf"):
                children = getattr(obj, name, None)
                if children is not None:
                    try:
                        stack.extend(list(children))
                    except Exception:
                        pass

        if isinstance(state, dict):
            state["provider_post_accept_hooks"] = records
            state["provider_post_accept_changed"] = bool(changed)
        return bool(changed)

    def refresh_spla_gauge_constraints(self) -> bool:
        """Install exact softplus-gauge constraints at the current parameter point.

        The policy is deliberately conservative: only exact coincident affine
        duplicates and exact opposed affine pairs are constrained. The right
        hand side is computed from the current parameter vector, so installing
        the constraints preserves the represented function at the accepted
        nonlinear state while removing the structural tangent null directions
        from subsequent LM solves.
        """

        opt = self.optimizer
        state = getattr(opt, "state", None)
        if not isinstance(state, dict):
            return False
        if not self._spla_gauge_policy_enabled():
            state["spla_gauge_policy"] = "off"
            state["spla_gauge_active"] = False
            state["spla_gauge_reason"] = "disabled"
            return self._restore_base_constraints_if_needed()

        theta = self._current_theta()
        if not torch.is_tensor(theta) or theta.numel() == 0:
            state["spla_gauge_active"] = False
            state["spla_gauge_reason"] = "missing_current_parameters"
            return False

        descriptors, collection_reason = self._collect_spla_atomic_hinges()
        if not descriptors:
            state["spla_gauge_policy"] = "fixed_constraints"
            state["spla_gauge_active"] = False
            state["spla_gauge_reason"] = collection_reason or "no_atomic_hinges"
            state["spla_gauge_duplicate_groups"] = 0
            state["spla_gauge_opposed_pairs"] = 0
            return self._restore_base_constraints_if_needed()

        rows, rhs, records, unsupported = self._build_fixed_gauge_rows(descriptors, theta)
        state["spla_gauge_policy"] = "fixed_constraints"
        state["spla_gauge_unsupported_reasons"] = dict(unsupported)
        if not rows:
            state["spla_gauge_active"] = False
            state["spla_gauge_reason"] = "no_exact_gauge_pairs"
            state["spla_gauge_constraint_rows_raw"] = 0
            state["spla_gauge_constraint_rows_rank"] = 0
            state["spla_gauge_duplicate_groups"] = 0
            state["spla_gauge_opposed_pairs"] = 0
            state["spla_gauge_records"] = []
            return self._restore_base_constraints_if_needed()

        A_raw = torch.stack(rows, dim=0)
        b_raw = torch.stack(rhs, dim=0).reshape(-1)
        rank_tol = float(getattr(opt, "spla_gauge_constraint_rank_tol", 1e-12) or 1e-12)
        A_gauge, b_gauge = self._rank_reveal_constraints(A_raw, b_raw, rank_tol)
        if A_gauge is None or b_gauge is None or int(A_gauge.shape[0]) == 0:
            state["spla_gauge_active"] = False
            state["spla_gauge_reason"] = "rank_reveal_removed_all_constraints"
            state["spla_gauge_constraint_rows_raw"] = int(A_raw.shape[0])
            state["spla_gauge_constraint_rows_rank"] = 0
            state["spla_gauge_records"] = []
            return self._restore_base_constraints_if_needed()

        duplicate_groups = sum(1 for rec in records if rec.get("kind") == "exact_duplicate")
        opposed_pairs = sum(1 for rec in records if rec.get("kind") == "exact_opposed")
        return self._install_spla_gauge_constraints(
            A_gauge,
            b_gauge,
            raw_rows=int(A_raw.shape[0]),
            records=records,
            duplicate_groups=duplicate_groups,
            opposed_pairs=opposed_pairs,
        )

    def refresh_after_accepted_update(self) -> bool:
        """Fast lifecycle hook used inside the LM loop after an accepted update."""

        should_refresh, reason = self.should_refresh_after_accepted_update()
        state = getattr(self.optimizer, "state", None)
        if not should_refresh:
            if isinstance(state, dict):
                state["spla_gauge_refresh_last_skipped"] = True
                state["spla_gauge_refresh_last_skip_reason"] = str(reason)
            return False
        if isinstance(state, dict):
            state["spla_gauge_refresh_last_skipped"] = False
            state["spla_gauge_refresh_last_skip_reason"] = None
        return self.refresh_spla_gauge_constraints()

    def should_refresh_after_accepted_update(self) -> tuple[bool, str]:
        """Return whether the accepted-step lifecycle hook should scan gauges."""

        opt = self.optimizer
        state = getattr(opt, "state", None)
        if not bool(getattr(opt, "spla_gauge_refresh_each_accept", True)):
            return False, "refresh_each_accept_disabled"

        constraints_active = bool(
            isinstance(state, dict) and bool(state.get("spla_gauge_active", False))
        )
        if (
            constraints_active
            or self._spla_gauge_last_signature is not None
            or torch.is_tensor(self._spla_gauge_base_A_eq)
            or torch.is_tensor(self._spla_gauge_base_b_eq)
        ):
            return True, "existing_gauge_constraints"

        if not self._spla_gauge_policy_enabled():
            return False, "policy_disabled"

        if bool(getattr(opt, "spla_gauge_refresh_plain_pcg", False)):
            return True, "plain_pcg_refresh_forced"

        if not isinstance(state, dict):
            return True, "missing_state"

        route = str(state.get("spla_route_label", "") or "")
        route_key = route.removeprefix("dense_oracle_")
        certified = bool(state.get("spla_route_certified", False))
        certified_coarse_routes = {
            "analytic_collision_balancing",
            "analytic_collision_recycled_balancing",
            "generic_ritz_balancing",
            "generic_ritz_balancing_retry",
        }
        if certified and route_key in certified_coarse_routes:
            return True, "certified_coarse_route"

        reason = str(
            state.get(
                "spla_controller_skip_reason",
                state.get("spla_route_reason", state.get("spla_collision_preflight_reason", "")),
            )
            or ""
        )
        non_geometry_routes = {
            "geometry_preflight_plain_pcg",
            "exact_block_precheck_plain_pcg",
            "no_candidate_plain_pcg",
            "cost_skipped_plain_pcg",
            "cost_skipped_plain_pcg_after_certification",
            "plain_pcg",
            "hard_schur_base_pilot_plain_pcg",
            "hard_schur_pilot_plain_pcg",
            "base_pilot_plain_pcg",
            "base_pilot_block_pcg",
            "heuristic_block_base_fallback",
            "cost_skipped_block_base",
        }
        if route_key in non_geometry_routes:
            return False, f"{route_key}:{reason or 'non_geometry_route'}"
        if reason in {
            "no_collision_candidates",
            "no_collision_or_recycled_candidates",
            "no_collision_candidates_cooldown",
            "cost_model_skip_cooldown",
            "predicted_setup_too_expensive",
        }:
            return False, reason

        gauge_pruned = 0
        for key in (
            "spla_collision_exact_gauge_pruned",
            "spla_collision_preflight_exact_gauge_pruned",
            "spla_collision_exact_duplicate_pruned",
            "spla_collision_exact_opposed_pruned",
        ):
            try:
                gauge_pruned += int(state.get(key, 0) or 0)
            except Exception:
                pass
        if gauge_pruned > 0:
            return True, "exact_gauge_detected"

        return False, route_key or reason or "no_certified_spla_route"

    def _spla_gauge_policy_enabled(self) -> bool:
        opt = self.optimizer
        spla_enable = getattr(opt, "spla_enable", None)
        if spla_enable is False:
            return False
        if spla_enable is None and str(getattr(opt, "LM_strategy", "") or "").lower() == "direct_solve":
            return False
        if not bool(getattr(opt, "spla_gauge_policy_enable", True)):
            return False
        policy = str(getattr(opt, "spla_gauge_policy", "fixed_constraints") or "fixed_constraints").lower()
        return policy in {"fixed", "fixed_constraint", "fixed_constraints", "constraints"}

    def _current_theta(self) -> torch.Tensor | None:
        opt = self.optimizer
        flat = getattr(opt, "_flat_params", None)
        if callable(flat):
            try:
                return flat().detach().reshape(-1)
            except Exception:
                pass
        holder = getattr(opt, "provider_offsets", None)
        preg = getattr(holder, "param_registry", None)
        theta_flat = getattr(preg, "theta_flat", None)
        if callable(theta_flat):
            try:
                return theta_flat().detach().reshape(-1)
            except Exception:
                pass
        params = getattr(opt, "params", None)
        if params:
            try:
                return torch.cat([p.detach().reshape(-1) for p in params], dim=0)
            except Exception:
                return None
        return None

    def _collect_spla_atomic_hinges(self) -> tuple[list[AtomicHingeDescriptor], str | None]:
        opt = self.optimizer
        state = getattr(opt, "state", {})
        total = int(getattr(opt, "total_parameters", 0) or 0)
        collector = getattr(opt, "_spla_collect_provider_caches", None)
        if not callable(collector):
            return [], "missing_provider_cache_collector"
        try:
            provs, caches, _weights = collector()
        except Exception as exc:
            if isinstance(state, dict):
                state["spla_gauge_reason"] = f"provider_cache_collector:{exc}"
            return [], f"provider_cache_collector:{exc}"
        if not provs:
            return [], "no_provider_caches"

        fallback_offsets: dict[int, int] = {}
        cur = 0
        for pr in provs:
            try:
                npr = int(pr.num_parameters())
            except Exception:
                npr = int(getattr(pr, "n_params", 0) or 0)
            fallback_offsets[id(pr)] = cur
            cur += max(0, npr)

        descriptors_by_key: dict[Any, AtomicHingeDescriptor] = {}
        holder = getattr(opt, "provider_offsets", None)
        use_registry_context = holder is not None and not isinstance(holder, dict)
        ctx = registry.use_provider_offsets(holder) if use_registry_context else contextlib.nullcontext()
        reasons: dict[str, int] = {}
        with ctx:
            for pr, cache in zip(provs, caches):
                hook = getattr(pr, "spla_atomic_hinges", None)
                if not callable(hook):
                    reasons["missing_spla_atomic_hinges"] = reasons.get("missing_spla_atomic_hinges", 0) + 1
                    continue
                try:
                    off = int(opt._spla_provider_offset(pr, fallback_offsets))
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))
                try:
                    descs, _geoms = hook(
                        cache,
                        {
                            "provider_offset": int(off),
                            "total_parameters": int(total),
                            "solve_n": int(total),
                            "stage_key": ("provider", id(pr)),
                            "block_key_prefix": ("gauge", int(off)),
                        },
                    )
                except Exception as exc:
                    reason = f"provider_hook:{exc}"
                    reasons[reason] = reasons.get(reason, 0) + 1
                    continue
                for desc in list(descs or []):
                    if not self._looks_like_atomic_hinge(desc):
                        reasons["non_atomic_hinge_descriptor"] = reasons.get("non_atomic_hinge_descriptor", 0) + 1
                        continue
                    if not self._descriptor_indices_in_range(desc, total):
                        reasons["descriptor_indices_out_of_range"] = reasons.get("descriptor_indices_out_of_range", 0) + 1
                        continue
                    descriptors_by_key.setdefault(desc.key, desc)
        if isinstance(state, dict):
            state["spla_gauge_descriptor_count"] = int(len(descriptors_by_key))
            state["spla_gauge_collection_reasons"] = dict(reasons)
        if descriptors_by_key:
            return list(descriptors_by_key.values()), None
        if reasons:
            return [], next(iter(reasons))
        return [], "no_atomic_hinges"

    def _looks_like_atomic_hinge(self, desc: Any) -> bool:
        return all(
            hasattr(desc, name)
            for name in (
                "key",
                "stage_key",
                "channel_key",
                "coordinate_key",
                "parameter_indices",
                "amplitude",
                "affine",
            )
        )

    def _descriptor_indices_in_range(self, desc: AtomicHingeDescriptor, total: int) -> bool:
        idx = torch.as_tensor(desc.parameter_indices).detach().reshape(-1)
        if idx.numel() == 0:
            return False
        if total <= 0:
            return True
        return bool(torch.all((idx >= 0) & (idx < int(total))).item())

    def _build_fixed_gauge_rows(
        self,
        descriptors: Sequence[AtomicHingeDescriptor],
        theta: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]], dict[str, int]]:
        opt = self.optimizer
        total = int(getattr(opt, "total_parameters", theta.numel()) or theta.numel())
        dev = theta.device
        dtype = theta.dtype
        exact_tol = float(getattr(opt, "spla_gauge_exact_tol", 1e-12) or 0.0)
        amp_floor = float(getattr(opt, "spla_gauge_min_amplitude", 1e-12) or 0.0)

        active = [d for d in descriptors if bool(getattr(d, "active", True))]
        groups = self._exact_affine_groups(active, exact_tol)
        rows: list[torch.Tensor] = []
        rhs: list[torch.Tensor] = []
        records: list[dict[str, Any]] = []
        unsupported: dict[str, int] = {}

        for group in groups:
            members = list(group["members"])
            if len(members) < 2:
                continue
            if not self._parameter_shapes_compatible(members):
                unsupported["duplicate_parameter_shape_mismatch"] = unsupported.get("duplicate_parameter_shape_mismatch", 0) + 1
                continue
            anchor = members[0]
            anchor_idx = self._desc_indices(anchor, device=dev)
            for desc in members[1:]:
                idx = self._desc_indices(desc, device=dev)
                for local in range(1, int(idx.numel())):
                    row = torch.zeros(total, device=dev, dtype=dtype)
                    row[int(idx[local].item())] = 1.0
                    row[int(anchor_idx[local].item())] = -1.0
                    rows.append(row)
                    rhs.append((theta[idx[local]] - theta[anchor_idx[local]]).to(dtype=dtype))
                row = torch.zeros(total, device=dev, dtype=dtype)
                row[int(idx[0].item())] = 1.0
                rows.append(row)
                rhs.append(theta[idx[0]].to(dtype=dtype))
            records.append(
                {
                    "kind": "exact_duplicate",
                    "anchor": self._stable_key(anchor),
                    "members": [self._stable_key(d) for d in members],
                    "count": len(members),
                }
            )

        opposed_pairs = self._exact_opposed_group_pairs(groups, exact_tol)
        for left, right in opposed_pairs:
            left_anchor = left["members"][0]
            right_anchor = right["members"][0]
            if not self._parameter_shapes_compatible([left_anchor, right_anchor]):
                unsupported["opposed_parameter_shape_mismatch"] = unsupported.get("opposed_parameter_shape_mismatch", 0) + 1
                continue
            best = max(
                list(left["members"]) + list(right["members"]),
                key=lambda desc: float(torch.abs(torch.as_tensor(desc.amplitude)).detach().cpu().reshape(-1)[0].item()),
            )
            best_amp = float(torch.abs(torch.as_tensor(best.amplitude)).detach().cpu().reshape(-1)[0].item())
            if best_amp <= amp_floor:
                unsupported["inactive_opposed_amplitude"] = unsupported.get("inactive_opposed_amplitude", 0) + 1
                continue
            left_idx = self._desc_indices(left_anchor, device=dev)
            right_idx = self._desc_indices(right_anchor, device=dev)
            for local in range(1, int(left_idx.numel())):
                row = torch.zeros(total, device=dev, dtype=dtype)
                row[int(left_idx[local].item())] = 1.0
                row[int(right_idx[local].item())] = 1.0
                rows.append(row)
                rhs.append((theta[left_idx[local]] + theta[right_idx[local]]).to(dtype=dtype))
            best_idx = self._desc_indices(best, device=dev)
            row = torch.zeros(total, device=dev, dtype=dtype)
            row[int(best_idx[0].item())] = 1.0
            rows.append(row)
            rhs.append(theta[best_idx[0]].to(dtype=dtype))
            records.append(
                {
                    "kind": "exact_opposed",
                    "left": [self._stable_key(d) for d in left["members"]],
                    "right": [self._stable_key(d) for d in right["members"]],
                    "fixed_amplitude": self._stable_key(best),
                }
            )

        return rows, rhs, records, unsupported

    def _exact_affine_groups(
        self,
        descriptors: Sequence[AtomicHingeDescriptor],
        exact_tol: float,
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for desc in sorted(descriptors, key=self._descriptor_sort_key):
            placed = False
            for group in groups:
                anchor = group["members"][0]
                if self._same_affine_family(anchor, desc) and self._affines_close(anchor.affine, desc.affine, exact_tol):
                    group["members"].append(desc)
                    placed = True
                    break
            if not placed:
                groups.append({"members": [desc]})
        return groups

    def _exact_opposed_group_pairs(
        self,
        groups: Sequence[Mapping[str, Any]],
        exact_tol: float,
    ) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
        pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
        for i, left in enumerate(groups):
            left_anchor = left["members"][0]
            for right in groups[i + 1 :]:
                right_anchor = right["members"][0]
                if not self._same_affine_family(left_anchor, right_anchor):
                    continue
                if self._affines_close(left_anchor.affine, -right_anchor.affine, exact_tol):
                    pairs.append((left, right))
        return pairs

    def _same_affine_family(self, a: AtomicHingeDescriptor, b: AtomicHingeDescriptor) -> bool:
        return (
            a.stage_key == b.stage_key
            and a.channel_key == b.channel_key
            and a.coordinate_key == b.coordinate_key
            and getattr(a, "design_key", None) == getattr(b, "design_key", None)
            and int(a.affine_dim) == int(b.affine_dim)
        )

    def _affines_close(self, a_raw: torch.Tensor, b_raw: torch.Tensor, exact_tol: float) -> bool:
        a = torch.as_tensor(a_raw).detach().reshape(-1)
        b = torch.as_tensor(b_raw).detach().to(device=a.device, dtype=a.dtype).reshape(-1)
        if a.numel() != b.numel():
            return False
        err = torch.linalg.vector_norm(a - b).real
        scale = max(1.0, float(torch.linalg.vector_norm(a).real.item()), float(torch.linalg.vector_norm(b).real.item()))
        return bool(float(err.item()) <= float(exact_tol) * scale)

    def _parameter_shapes_compatible(self, descriptors: Sequence[AtomicHingeDescriptor]) -> bool:
        if not descriptors:
            return False
        count = int(descriptors[0].parameter_count)
        aff = int(descriptors[0].affine_dim)
        return all(int(d.parameter_count) == count and int(d.affine_dim) == aff and count == aff + 1 for d in descriptors)

    def _desc_indices(self, desc: AtomicHingeDescriptor, *, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(desc.parameter_indices, device=device, dtype=torch.long).reshape(-1)

    def _descriptor_sort_key(self, desc: AtomicHingeDescriptor) -> tuple[str, int, str]:
        idx = torch.as_tensor(desc.parameter_indices).detach().reshape(-1)
        first = int(idx.min().item()) if idx.numel() else -1
        return (repr((desc.stage_key, desc.channel_key, desc.coordinate_key, getattr(desc, "design_key", None))), first, repr(desc.key))

    def _stable_key(self, desc: AtomicHingeDescriptor) -> str:
        return repr(desc.key)

    def _rank_reveal_constraints(
        self,
        A: torch.Tensor,
        b: torch.Tensor,
        rank_tol: float,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if A.numel() == 0 or int(A.shape[0]) == 0:
            return None, None
        gram = A @ A.mH
        gram = 0.5 * (gram + gram.mH)
        try:
            evals, vecs = torch.linalg.eigh(gram)
        except RuntimeError:
            try:
                U, svals, _vh = torch.linalg.svd(A, full_matrices=False)
            except RuntimeError:
                return None, None
            if svals.numel() == 0:
                return None, None
            eps = torch.finfo(svals.real.dtype).eps
            threshold = max(
                float(rank_tol) * float(svals.real.max().item()),
                100.0 * float(eps) * max(1.0, float(svals.real.max().item())),
            )
            keep = torch.nonzero(svals.real > threshold, as_tuple=False).flatten()
            if keep.numel() == 0:
                return None, None
            U_keep = U.index_select(1, keep)
            return (U_keep.mH @ A).contiguous(), (U_keep.mH @ b).contiguous()
        emax = evals.real.max().clamp_min(0.0)
        eps = torch.finfo(evals.real.dtype).eps
        threshold = max(float(rank_tol) * float(emax.item()), 100.0 * float(eps) * max(1.0, float(emax.item())))
        keep = torch.nonzero(evals.real > threshold, as_tuple=False).flatten()
        if keep.numel() == 0:
            return None, None
        V = vecs.index_select(1, keep)
        A_red = V.mH @ A
        b_red = V.mH @ b
        return A_red.contiguous(), b_red.contiguous()

    def _install_spla_gauge_constraints(
        self,
        A_gauge: torch.Tensor,
        b_gauge: torch.Tensor,
        *,
        raw_rows: int,
        records: Sequence[Mapping[str, Any]],
        duplicate_groups: int,
        opposed_pairs: int,
    ) -> bool:
        opt = self.optimizer
        state = getattr(opt, "state", None)
        if not isinstance(state, dict):
            return False
        if not hasattr(opt, "constraints") or not callable(getattr(opt, "set_linear_constraints", None)):
            state["spla_gauge_active"] = False
            state["spla_gauge_reason"] = "linear_constraints_unavailable"
            return False

        self._capture_base_constraints_if_needed()
        base_A = self._spla_gauge_base_A_eq
        base_b = self._spla_gauge_base_b_eq
        if torch.is_tensor(base_A) and torch.is_tensor(base_b) and int(base_A.numel()) > 0:
            A_final = torch.cat([base_A.to(device=A_gauge.device, dtype=A_gauge.dtype), A_gauge], dim=0)
            b_final = torch.cat([base_b.to(device=b_gauge.device, dtype=b_gauge.dtype).reshape(-1), b_gauge], dim=0)
            base_rows = int(base_A.shape[0])
        else:
            A_final = A_gauge
            b_final = b_gauge
            base_rows = 0

        signature = self._constraint_signature(A_final, b_final)
        changed = signature != self._spla_gauge_last_signature
        if changed:
            opt.set_linear_constraints(
                A=A_final,
                b=b_final,
                method="range_space",
                tol=float(getattr(opt, "constraint_tol", 1e-8) or 1e-8),
            )
            self._spla_gauge_last_signature = signature
            self._invalidate_spla_state("gauge_constraints")

        state["spla_gauge_active"] = True
        state["spla_gauge_reason"] = None
        state["spla_gauge_base_constraint_rows"] = int(base_rows)
        state["spla_gauge_constraint_rows_raw"] = int(raw_rows)
        state["spla_gauge_constraint_rows_rank"] = int(A_gauge.shape[0])
        state["spla_gauge_duplicate_groups"] = int(duplicate_groups)
        state["spla_gauge_opposed_pairs"] = int(opposed_pairs)
        state["spla_gauge_records"] = [dict(rec) for rec in records]
        state["spla_gauge_constraints_signature"] = signature
        return changed

    def _capture_base_constraints_if_needed(self) -> None:
        if self._spla_gauge_base_A_eq is not None or self._spla_gauge_base_b_eq is not None:
            return
        constraints = getattr(self.optimizer, "constraints", None)
        A = getattr(constraints, "A_eq", None)
        b = getattr(constraints, "b_eq", None)
        signature = getattr(self.optimizer, "state", {}).get("spla_gauge_constraints_signature", None)
        if torch.is_tensor(A) and torch.is_tensor(b) and signature is None:
            self._spla_gauge_base_A_eq = A.detach().clone()
            self._spla_gauge_base_b_eq = b.detach().clone()
        else:
            self._spla_gauge_base_A_eq = None
            self._spla_gauge_base_b_eq = None

    def _restore_base_constraints_if_needed(self) -> bool:
        opt = self.optimizer
        if self._spla_gauge_last_signature is None:
            return False
        if not callable(getattr(opt, "set_linear_constraints", None)):
            return False
        if torch.is_tensor(self._spla_gauge_base_A_eq) and torch.is_tensor(self._spla_gauge_base_b_eq):
            opt.set_linear_constraints(
                A=self._spla_gauge_base_A_eq,
                b=self._spla_gauge_base_b_eq,
                method="range_space",
                tol=float(getattr(opt, "constraint_tol", 1e-8) or 1e-8),
            )
        else:
            opt.set_linear_constraints(A=None, b=None, method="range_space")
        self._spla_gauge_last_signature = None
        self._invalidate_spla_state("gauge_constraints_removed")
        return True

    def _constraint_signature(self, A: torch.Tensor, b: torch.Tensor) -> str:
        A_cpu = self._signature_tensor(A)
        b_cpu = self._signature_tensor(b)
        h = hashlib.blake2b(digest_size=16)
        h.update(str(tuple(A_cpu.shape)).encode("utf-8"))
        h.update(A_cpu.numpy().tobytes())
        h.update(str(tuple(b_cpu.shape)).encode("utf-8"))
        h.update(b_cpu.numpy().tobytes())
        return h.hexdigest()

    def _signature_tensor(self, t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to(device="cpu").contiguous()
        if out.is_complex():
            out = torch.view_as_real(out).contiguous()
        return out.to(dtype=torch.float64).contiguous()

    def _invalidate_spla_state(self, reason: str) -> None:
        for name in ("_spla_clear_projected_candidate_cache", "_spla_clear_accepted_recycle", "_spla_clear_pending_recycle"):
            fn = getattr(self.optimizer, name, None)
            if callable(fn):
                try:
                    if name == "_spla_clear_pending_recycle":
                        fn()
                    else:
                        fn(reason)
                except Exception:
                    pass

    def suggest_activation_segments(self, candidate_indices=None, k: int | None = None) -> list[int]:
        ctrl = self.evidence_controller
        if ctrl is None:
            raise RuntimeError("Activation ranking requires evidence mode to be enabled")
        return ctrl.suggest_activation_segments(candidate_indices=candidate_indices, k=k)

    def suggest_prune_segments(self, *, active_indices, protected_indices=None) -> list[int]:
        ctrl = self.evidence_controller
        if ctrl is None:
            raise RuntimeError("Pruning suggestions require evidence mode to be enabled")
        return ctrl.suggest_prune_segments(active_indices=active_indices, protected_indices=protected_indices)

    def block_damping_cache_signature(self) -> tuple[Any, ...]:
        ctrl = self.evidence_controller
        if ctrl is None:
            return ("none", ())
        return tuple(ctrl.block_damping_cache_signature())

    def parameterwise_damping_multiplier(
        self,
        total_parameters: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        ctrl = self.evidence_controller
        if ctrl is None:
            return None
        return ctrl.parameterwise_damping_multiplier(total_parameters, device=device, dtype=dtype)
