# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import itertools
import math

# region imports
import os
import sys
import timeit
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from nestynet.adaptors._types import as_block
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.optimizer._protocols import materialize_dense
from nestynet.optimizer.gauss_newton_ops import DiagAddedJTJ, ResidualsModule, ShiftedJTJ, SumJTJ
from nestynet.optimizer.predictive_lm.harmonic import (
    conflict_mask,
    harmonic_damped_gn_step,
    harmonic_direction,
    primal_cone_membership,
)
from nestynet.optimizer.registry import provider_offset

Tensor = torch.Tensor
# endregion

# Cache for deduplicating LM solve debug prints (only print on change)
_lm_solve_print_cache: dict[str, str] = {}

def _print_lm_solve_once(key: str, msg: str) -> None:
    """Print msg only if it differs from the last message for this key."""
    if _lm_solve_print_cache.get(key) != msg:
        _lm_solve_print_cache[key] = msg
        print(msg)


# -----------------------------------------------------------------------------
# Segment-cluster (RAS) support
# -----------------------------------------------------------------------------

@dataclass
class _SegmentClusterPlan:
    """Cached overlap graph + clustering plan for one segmented provider."""

    seg_ids: List[int]                      # active segments (global ids) used to build the plan
    core_clusters: List[List[int]]          # partition of seg_ids
    ext_clusters: List[List[int]]           # per-cluster halo-extended segment lists (ordered core+halo)
    color_groups: List[List[int]]           # cluster ids per color (parallel-safe groups)
    adjacency: Dict[int, List[Tuple[int, float]]]   # segment -> [(neighbor, overlap_weight), ...]
    diag: torch.Tensor                      # (S,) segment norms (CPU)
    edge_index: torch.Tensor                # (2,E) (CPU)
    edge_weight: torch.Tensor               # (E,) (CPU)
    built_iter: int                         # outer iteration when last built


@dataclass
class _ClusterCollected:
    """Collected linear system data for one cluster, ready for batched solve."""

    cid: int
    P_loc: int                                          # parameter count (post-Schur if applicable)
    # Per-system data (1 entry for non-sep, ny entries for sep)
    A_dense: List[Tensor] = field(default_factory=list) # (P_loc, P_loc) ready-to-solve matrices
    JTJ_dense: List[Tensor] = field(default_factory=list)  # (P_loc, P_loc) JTJ-only (no damping)
    g_vecs: List[Tensor] = field(default_factory=list)  # (P_loc,) RHS gradient vectors
    g_pure_vecs: List[Tensor] = field(default_factory=list)  # (P_loc,) pre-penalty gradient for diagnostics
    amap_rows: List[Tensor] = field(default_factory=list)  # per-system analytic map → global indices
    core_mask: Optional[Tensor] = None                  # (P_loc,) bool, True for core params
    # Filled by batch solve:
    h_solutions: List[Optional[Tensor]] = field(default_factory=list)
    pred_reductions: List[Optional[Tensor]] = field(default_factory=list)


def _wbos_from_cache(cache: dict, *, use_h: bool = False) -> torch.Tensor:
    """Compute w_{bos} from a segmented-provider cache.

    Expected cache keys for NestyNet segmented softplus models:
      - a:     (O,W,S)
      - sigma: (B,O,W,S)

    Returns:
      w_bos: (B,O,S)
    """
    a = cache.get("a", None)
    sigma = cache.get("sigma", None)
    if a is None or sigma is None:
        raise KeyError("cache must contain 'a' and 'sigma' to build w_bos")
    # g := σ  or  h := σ(1-σ)
    g = sigma * (1.0 - sigma) if use_h else sigma
    # w_{bos} = || a_{osw} * g_{bosw} ||_2 over w
    # shapes: a (O,W,S) -> (1,O,W,S)
    w = (a.abs().unsqueeze(0) * g).pow(2).sum(dim=2).sqrt()
    return w


def _build_overlap_graph_from_caches(
    caches: List[dict],
    seg_ids: List[int],
    *,
    use_h: bool,
    row_topk: int,
    row_tol: float,
    edge_topk: int,
    edge_tol: float,
) -> Tuple[Dict[int, List[Tuple[int, float]]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a sparse normalized overlap graph between segments.

    The construction approximates MᵀM where M stacks w_{bos} rows, using a
    sparse per-row top-k truncation. This keeps cost O(R·k²) where k=row_topk.
    """
    S = len(seg_ids)
    if S == 0:
        return {}, torch.zeros(0), torch.zeros((2, 0), dtype=torch.long), torch.zeros(0)

    # Accumulate on CPU for cheap Python-side updates.
    diag = torch.zeros(S, dtype=torch.float64)
    pair: Dict[Tuple[int, int], float] = {}

    for cache in caches:
        w = _wbos_from_cache(cache, use_h=use_h)                # (B,O,S)
        M = w.reshape(-1, w.shape[-1]).detach()                 # (R,S)
        if M.is_cuda:
            M = M.float().cpu()
        else:
            M = M.float()

        R = int(M.shape[0])
        k = min(int(row_topk), int(S))
        if k <= 0 or R <= 0:
            continue

        vals, idx = torch.topk(M, k, dim=1, largest=True, sorted=True)
        row_max = vals[:, 0]
        keep_mask = vals >= (row_tol * row_max.unsqueeze(1))

        # Python loop over rows (k is tiny).
        idx_np = idx.tolist()
        vals_np = vals.tolist()
        keep_np = keep_mask.tolist()
        for r in range(R):
            # active entries in this row
            ids = [idx_np[r][j] for j in range(k) if keep_np[r][j] and vals_np[r][j] > 0.0]
            if not ids:
                continue
            vs = [vals_np[r][j] for j in range(k) if keep_np[r][j] and vals_np[r][j] > 0.0]
            # diag
            for i, v in zip(ids, vs):
                diag[i] += float(v) * float(v)
            # pairs
            m = len(ids)
            for a_i in range(m):
                ia = ids[a_i]; va = vs[a_i]
                for b_i in range(a_i + 1, m):
                    ib = ids[b_i]; vb = vs[b_i]
                    if ia == ib:
                        continue
                    if ia < ib:
                        key = (ia, ib)
                    else:
                        key = (ib, ia)
                    pair[key] = pair.get(key, 0.0) + float(va) * float(vb)

    diag_f = diag.float()
    eps = 1e-12

    # Build adjacency lists.
    adjacency: Dict[int, List[Tuple[int, float]]] = {s: [] for s in seg_ids}
    edges_i: List[int] = []
    edges_j: List[int] = []
    edges_w: List[float] = []

    for (ia, ib), dot in pair.items():
        da = float(diag_f[ia])
        db = float(diag_f[ib])
        if da <= 0.0 or db <= 0.0:
            continue
        w = float(dot) / math.sqrt(max(da * db, eps))
        if not math.isfinite(w) or w < float(edge_tol):
            continue

        sa = seg_ids[ia]
        sb = seg_ids[ib]
        adjacency[sa].append((sb, w))
        adjacency[sb].append((sa, w))
        edges_i.append(sa)
        edges_j.append(sb)
        edges_w.append(w)

    # Keep only top neighbors per segment.
    for s in list(adjacency.keys()):
        nbrs = adjacency[s]
        nbrs.sort(key=lambda t: t[1], reverse=True)
        if edge_topk > 0 and len(nbrs) > edge_topk:
            nbrs = nbrs[:edge_topk]
        adjacency[s] = nbrs

    # Diagnostics: store edge list in segment-id space (not 0..S-1).
    if edges_i:
        edge_index = torch.tensor([edges_i, edges_j], dtype=torch.long)
        edge_weight = torch.tensor(edges_w, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros((0,), dtype=torch.float32)

    return adjacency, diag_f, edge_index, edge_weight


def _build_core_clusters(
    seg_ids: List[int],
    adjacency: Dict[int, List[Tuple[int, float]]],
    diag: torch.Tensor,
    core_size: int,
) -> List[List[int]]:
    """Greedy partition of segments into core clusters."""
    if core_size <= 0:
        return [seg_ids[:]]

    diag_map = {int(s): float(diag[i]) for i, s in enumerate(seg_ids)}
    remaining = set(int(s) for s in seg_ids)
    clusters: List[List[int]] = []

    while remaining:
        seed = max(remaining, key=lambda s: diag_map.get(s, 0.0))
        cluster = [seed]
        remaining.remove(seed)

        # greedy growth: pick the best-connected remaining segment to the current cluster
        while len(cluster) < core_size and remaining:
            scores: Dict[int, float] = {}
            for c in cluster:
                for nbr, w in adjacency.get(c, []):
                    if nbr in remaining:
                        scores[nbr] = scores.get(nbr, 0.0) + float(w)
            if not scores:
                break
            cand = max(scores.items(), key=lambda kv: kv[1])[0]
            cluster.append(cand)
            remaining.remove(cand)

        # If disconnected, fill by diag.
        if len(cluster) < core_size and remaining:
            fill = sorted(list(remaining), key=lambda s: diag_map.get(s, 0.0), reverse=True)
            for s in fill:
                cluster.append(s)
                remaining.remove(s)
                if len(cluster) >= core_size:
                    break

        clusters.append(cluster)

    return clusters


def _build_ext_clusters(
    core_clusters: List[List[int]],
    adjacency: Dict[int, List[Tuple[int, float]]],
    *,
    halo_hops: int,
    halo_topk: int,
) -> List[List[int]]:
    """Build halo-extended segment lists for each core cluster."""
    ext_clusters: List[List[int]] = []
    for core in core_clusters:
        core_set = set(core)
        ext_set = set(core)
        frontier = set(core)
        for _ in range(max(1, int(halo_hops))):
            new_frontier: set[int] = set()
            for s in list(frontier):
                nbrs = adjacency.get(s, [])
                if halo_topk > 0:
                    nbrs = nbrs[:halo_topk]
                for nbr, _w in nbrs:
                    if nbr not in ext_set:
                        ext_set.add(nbr)
                        new_frontier.add(nbr)
            frontier = new_frontier

        halo = [s for s in ext_set if s not in core_set]
        halo.sort()
        ext_clusters.append(list(core) + halo)
    return ext_clusters


def _color_clusters(core_clusters: List[List[int]], adjacency: Dict[int, List[Tuple[int, float]]]) -> List[List[int]]:
    """Greedy graph coloring of clusters based on core-core overlap edges."""
    n = len(core_clusters)
    if n == 0:
        return []
    seg_to_cluster: Dict[int, int] = {}
    for ci, core in enumerate(core_clusters):
        for s in core:
            seg_to_cluster[int(s)] = int(ci)

    nbr_clusters: List[set[int]] = [set() for _ in range(n)]
    for s, nbrs in adjacency.items():
        cs = seg_to_cluster.get(int(s), None)
        if cs is None:
            continue
        for t, _w in nbrs:
            ct = seg_to_cluster.get(int(t), None)
            if ct is None or ct == cs:
                continue
            nbr_clusters[cs].add(ct)

    order = sorted(range(n), key=lambda i: len(nbr_clusters[i]), reverse=True)
    colors = [-1] * n
    for ci in order:
        used = {colors[j] for j in nbr_clusters[ci] if colors[j] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[ci] = c

    ncol = max(colors) + 1 if colors else 0
    groups: List[List[int]] = [[] for _ in range(ncol)]
    for ci, c in enumerate(colors):
        groups[c].append(ci)
    return groups

class BlockwiseMixin:

    _CONE_HISTORY_MAX = 256

    @staticmethod
    def _cone_json_float(value) -> float | None:
        """Convert a scalar diagnostic to a strict JSON-safe primitive."""
        try:
            raw = value.item() if torch.is_tensor(value) else value
            if isinstance(raw, complex):
                if raw.imag != 0.0:
                    return None
                raw = raw.real
            out = float(raw)
        except (TypeError, ValueError, RuntimeError):
            return None
        return out if math.isfinite(out) else None

    @classmethod
    def _cone_json_tensor(cls, value: torch.Tensor) -> list:
        """Convert a real diagnostic tensor to nested JSON-safe lists."""
        raw = value.detach().to(device="cpu").tolist()

        def clean(item):
            if isinstance(item, list):
                return [clean(v) for v in item]
            return cls._cone_json_float(item)

        return clean(raw)

    def _cone_runtime_guard(self, *, g_extra_full: torch.Tensor | None) -> None:
        """Re-check assumptions that can change after optimizer construction."""
        mode = str(getattr(self, "cone_aware_mode", "none"))
        if mode not in {"harmonic_on_conflict", "harmonic_on_violation"}:
            return
        violations = []
        if str(getattr(self, "LM_strategy", "")) != "direct_solve":
            violations.append("LM_strategy='direct_solve'")
        if not bool(getattr(self, "force_simultaneous_solution", False)):
            violations.append("force_simultaneous_solution=True")
        if bool(getattr(self, "segment_cluster_enable", False)):
            violations.append("segment_cluster_enable=False")
        if bool(getattr(self, "use_schur", False)):
            violations.append("use_schur=False")
        if g_extra_full is not None:
            violations.append("no external RHS callback")
        if float(self.state.get("obs_temperature", 0.0) or 0.0) != 0.0:
            violations.append("obs_temperature=0")
        constraints = getattr(self, "constraints", None)
        if constraints is not None and (constraints.has_eq() or constraints.has_ineq()):
            violations.append("no active parameter constraints")
        if violations:
            raise RuntimeError(
                f"{mode} runtime guard failed; requires "
                + ", ".join(violations)
            )

    def _cone_global_damping_diagonal(
        self,
        global_operator: SumJTJ,
        *,
        damping_full: torch.Tensor | None,
    ) -> torch.Tensor:
        """Rebuild the physical-coordinate damping diagonal of the global solve."""
        diag_h = global_operator.diag()
        if diag_h.is_complex():
            diag_h = diag_h.real
        diag_floor = diag_h.clamp_min(float(self.tiny))
        if bool(getattr(self, "parameter_scaling", False)):
            if str(getattr(self, "lambda_scheme", "marquardt")).lower() == "dennis_more":
                damping_diag = torch.ones_like(diag_h)
            else:
                # With H'=S H S and D'=S^2 diag(H), transforming h'=S^-1 h
                # back to physical coordinates gives D=diag(H), independent of S.
                damping_diag = diag_floor
        else:
            damping_diag = diag_h.clamp_min(diag_floor.median())
        return self._lm_apply_damping_multiplier(damping_diag, damping_full)

    def _cone_record(self, entry: dict) -> None:
        """Append a bounded JSON-safe diagnostic record to optimizer state."""
        history = self.state.setdefault("cone_history", [])
        history.append(entry)
        if len(history) > int(self._CONE_HISTORY_MAX):
            del history[: len(history) - int(self._CONE_HISTORY_MAX)]
        self.state["cone_last"] = entry

    def _cone_diagnose_or_intervene(
        self,
        *,
        gradients: torch.Tensor,
        labels: Sequence[str],
        module_weights: Sequence[float],
        module_normalizations: Sequence[str],
        p_before: torch.Tensor,
        p_candidate: torch.Tensor,
        total_gradient: torch.Tensor,
        global_operator: SumJTJ | None,
        damping_full: torch.Tensor | None,
        lam: float,
        iteration: int,
        pred_reduction,
    ):
        """Diagnose the realized LM step and optionally replace a cone violation."""
        for key in (
            "cone_conflicts_total",
            "cone_infeasibilities_total",
            "cone_violations_total",
            "cone_interventions_total",
        ):
            self.state.setdefault(key, 0)

        mode = str(getattr(self, "cone_aware_mode", "none"))
        tol = float(getattr(self, "cone_feasibility_tol", 1.0e-10))
        ordinary_step = p_candidate - p_before
        cone = harmonic_direction(gradients, feasibility_tol=tol)
        ordinary_proj, ordinary_tol, ordinary_conflicts = conflict_mask(
            gradients,
            ordinary_step,
            feasibility_tol=tol,
            active_mask=cone.active_mask,
        )
        conflict_indices = torch.nonzero(ordinary_conflicts, as_tuple=True)[0]
        has_conflict = bool(conflict_indices.numel())
        ordinary_membership = primal_cone_membership(
            gradients,
            -ordinary_step,
            feasibility_tol=tol,
            active_mask=cone.active_mask,
        )
        has_infeasibility = not bool(ordinary_membership.feasible)
        has_violation = bool(has_conflict or has_infeasibility)
        if has_conflict:
            self.state["cone_conflicts_total"] = 1 + int(
                self.state.get("cone_conflicts_total", 0)
            )
        if has_infeasibility:
            self.state["cone_infeasibilities_total"] = 1 + int(
                self.state.get("cone_infeasibilities_total", 0)
            )
        if has_violation:
            self.state["cone_violations_total"] = 1 + int(
                self.state.get("cone_violations_total", 0)
            )

        pred_before = self._cone_json_float(pred_reduction)
        pred_after = pred_reduction
        final_step = ordinary_step
        final_proj = ordinary_proj
        final_conflicts = ordinary_conflicts
        final_membership = ordinary_membership
        intervention_applied = False
        intervention_reason = (
            "diagnostic_only"
            if mode == "diagnose"
            else (
                "ordinary_step_nonconflicting"
                if mode == "harmonic_on_conflict"
                else "ordinary_step_harmonized"
            )
        )
        safe = None
        damping_diag = None

        intervention_due = bool(
            (mode == "harmonic_on_conflict" and has_conflict)
            or (mode == "harmonic_on_violation" and has_violation)
        )
        if intervention_due:
            if global_operator is None:
                intervention_reason = "missing_global_jtj"
                p_candidate.copy_(p_before)
                final_step = torch.zeros_like(ordinary_step)
                pred_after = ordinary_step.new_zeros(())
            elif not cone.valid:
                intervention_reason = f"no_safe_harmonic_direction:{cone.reason}"
                p_candidate.copy_(p_before)
                final_step = torch.zeros_like(ordinary_step)
                pred_after = ordinary_step.new_zeros(())
            else:
                damping_diag = self._cone_global_damping_diagonal(
                    global_operator,
                    damping_full=damping_full,
                )
                hessian_direction = global_operator.matvec(cone.direction)
                safe = harmonic_damped_gn_step(
                    cone.direction,
                    total_gradient,
                    hessian_direction,
                    damping_diag,
                    damping=float(lam),
                    feasibility_tol=tol,
                )
                if not safe.valid:
                    intervention_reason = f"safe_line_step_failed:{safe.reason}"
                    p_candidate.copy_(p_before)
                    final_step = torch.zeros_like(ordinary_step)
                    pred_after = ordinary_step.new_zeros(())
                else:
                    safe_proj, _safe_tol, safe_conflicts = conflict_mask(
                        gradients,
                        safe.step,
                        feasibility_tol=tol,
                        active_mask=cone.active_mask,
                    )
                    safe_membership = primal_cone_membership(
                        gradients,
                        -safe.step,
                        feasibility_tol=tol,
                        active_mask=cone.active_mask,
                    )
                    if bool(safe_conflicts.any()) or not bool(safe_membership.feasible):
                        intervention_reason = "safe_step_failed_realized_feasibility_check"
                        p_candidate.copy_(p_before)
                        final_step = torch.zeros_like(ordinary_step)
                        pred_after = ordinary_step.new_zeros(())
                    else:
                        p_candidate.copy_(p_before + safe.step)
                        final_step = safe.step
                        final_proj = safe_proj
                        final_conflicts = safe_conflicts
                        final_membership = safe_membership
                        pred_after = safe.predicted_reduction
                        intervention_applied = True
                        intervention_reason = "harmonic_safe_line_step"
                        self.state["cone_interventions_total"] = 1 + int(
                            self.state.get("cone_interventions_total", 0)
                        )

            if not intervention_applied:
                final_proj, _final_tol, final_conflicts = conflict_mask(
                    gradients,
                    final_step,
                    feasibility_tol=tol,
                    active_mask=cone.active_mask,
                )
                final_membership = primal_cone_membership(
                    gradients,
                    -final_step,
                    feasibility_tol=tol,
                    active_mask=cone.active_mask,
                )

        final_conflict_indices = torch.nonzero(final_conflicts, as_tuple=True)[0]
        label_list = [str(v) for v in labels]
        selected_gradient_sum = gradients.sum(dim=0)
        unselected_gradient = total_gradient - selected_gradient_sum
        entry = {
            "iteration": int(iteration),
            "mode": mode,
            "labels": label_list,
            "gradient_capture": "existing_lm_survey_global_parameter_order",
            "parameter_count": int(gradients.shape[1]),
            "module_weights": [self._cone_json_float(v) for v in module_weights],
            "module_normalizations": [str(v) for v in module_normalizations],
            "gradient_norms": self._cone_json_tensor(cone.gradient_norms),
            "selected_gradient_sum_norm": self._cone_json_float(
                torch.linalg.vector_norm(selected_gradient_sum)
            ),
            "total_gradient_norm": self._cone_json_float(
                torch.linalg.vector_norm(total_gradient)
            ),
            "unselected_gradient_norm": self._cone_json_float(
                torch.linalg.vector_norm(unselected_gradient)
            ),
            "active_mask": [bool(v) for v in cone.active_mask.detach().cpu().tolist()],
            "gram": self._cone_json_tensor(cone.gram),
            "cosine_gram": self._cone_json_tensor(cone.cosine_gram),
            "harmonic_valid": bool(cone.valid),
            "harmonic_reason": str(cone.reason),
            "harmonic_coefficients": self._cone_json_tensor(cone.coefficients),
            "harmonic_projections": self._cone_json_tensor(cone.projections),
            "extreme_ray_count": int(cone.extreme_rays.shape[0]),
            "extreme_rays": self._cone_json_tensor(cone.extreme_rays),
            "ordinary_step_norm": self._cone_json_float(torch.linalg.vector_norm(ordinary_step)),
            "ordinary_directional_derivatives": self._cone_json_tensor(ordinary_proj),
            "ordinary_conflict_tolerances": self._cone_json_tensor(ordinary_tol),
            "conflict": bool(has_conflict),
            "conflict_indices": [int(v) for v in conflict_indices.detach().cpu().tolist()],
            "conflict_labels": [label_list[int(v)] for v in conflict_indices.detach().cpu().tolist()],
            "primal_feasible": bool(ordinary_membership.feasible),
            "primal_membership_reason": str(ordinary_membership.reason),
            "primal_coefficients": self._cone_json_tensor(
                ordinary_membership.coefficients
            ),
            "primal_reconstruction_residual_norm": self._cone_json_float(
                ordinary_membership.residual_norm
            ),
            "primal_reconstruction_tolerance": self._cone_json_float(
                ordinary_membership.residual_tolerance
            ),
            "violation": bool(has_violation),
            "intervention_applied": bool(intervention_applied),
            "intervention_reason": str(intervention_reason),
            "final_step_norm": self._cone_json_float(torch.linalg.vector_norm(final_step)),
            "final_directional_derivatives": self._cone_json_tensor(final_proj),
            "final_conflict_indices": [
                int(v) for v in final_conflict_indices.detach().cpu().tolist()
            ],
            "final_primal_feasible": bool(final_membership.feasible),
            "final_primal_membership_reason": str(final_membership.reason),
            "final_primal_coefficients": self._cone_json_tensor(
                final_membership.coefficients
            ),
            "final_primal_reconstruction_residual_norm": self._cone_json_float(
                final_membership.residual_norm
            ),
            "predicted_reduction_before": pred_before,
            "predicted_reduction_after": self._cone_json_float(pred_after),
            "lambda": self._cone_json_float(lam),
            "safe_alpha": None if safe is None else self._cone_json_float(safe.alpha),
            "safe_line_numerator": None if safe is None else self._cone_json_float(safe.numerator),
            "safe_gn_denominator": None if safe is None else self._cone_json_float(safe.gn_denominator),
            "safe_damping_denominator": (
                None if safe is None else self._cone_json_float(safe.damping_denominator)
            ),
            "damping_diagonal_min": (
                None if damping_diag is None else self._cone_json_float(damping_diag.min())
            ),
            "damping_diagonal_median": (
                None if damping_diag is None else self._cone_json_float(damping_diag.median())
            ),
            "damping_diagonal_max": (
                None if damping_diag is None else self._cone_json_float(damping_diag.max())
            ),
        }
        self._cone_record(entry)
        return pred_after

    # -------------------------------------------------------------------------
    # region Block assembly & accumulation
    # -------------------------------------------------------------------------
    def _blockwise_lm_update(
        self,
        p_h: torch.Tensor,
        p_h_lin: torch.Tensor,
        lam: float,
        *,
        h_prev: torch.Tensor | None = None,
        allow_gauss_seidel: bool = True,   # kept for API compat; not used in simultaneous path
        iteration: int = 0,
        lam_LM: float = 0.0,
        g_extra_full: torch.Tensor | None = None,
    ) -> Tuple[int, torch.Tensor | None]:
        """
        Assemble and apply a blockwise LM update across providers.

        This routine surveys all ``ResidualsModule`` providers, partitions their contributions
        into “buckets” keyed by (output-channel d, analytic_map pattern), groups buckets that
        share an identical parameter union, and then solves either:
            • one **global** LM system over all parameters (when forced or when equality
            constraints are present), or
            • multiple **per-union** LM systems, each solved either simultaneously across
            channels that share the union, or with a single Gauss–Seidel sweep
            (``strat == "sequential_channels"``).

        The function updates ``p_h`` in-place with the accepted LM step; it also fills
        ``p_h_lin`` with the same vector for an optional final linear refinement pass.

        Parameters
        ----------
        p_h : torch.Tensor
            Flattened parameter vector (live working copy). Modified in-place.
        p_h_lin : torch.Tensor
            Output buffer that receives the LM-updated parameters (keep == apply).
        lam : float
            LM damping parameter λ for all linear solves inside this call.
        h_prev : torch.Tensor | None, optional
            Optional warm-start slice for per-union solves (used when available).
        allow_gauss_seidel : bool, default=True
            If False, forces the simultaneous path even if ``coupled_bucket_strategy`` is
            set to ``"sequential_channels"``.
        iteration : int, default=0
            Outer LM iteration index; used for refinement and diagnostics gates.
        lam_LM : float, default=0.0
            Copy of the damping carried for downstream refinement utilities.
        g_extra_full : torch.Tensor | None, optional
            An extra right-hand side to be added (e.g. penalties/priors); it is norm-budgeted
            against the per-union gradient.

        Returns
        -------
        its_last : int
            Number of inner iterations used by the *last* union/global solve performed.
        pred_reduction_sum : torch.Tensor | None
            Sum of predicted reductions over all unions (None if not computed).

        Algorithm (sketch)
        ------------------
        1) Copy ``p_h`` into the live parameter tensors once.
        2) For each residual module and each emitted block:
            • call any provider ``pre_block`` hooks,
            • accumulate per-channel gradient parts and JTJ operators,
            • build buckets keyed by (output d, analytic_map pattern).
        3) Group buckets by their *union* of analytic_map indices (first-appearance order).
        For each union:
            • assemble local operators in union coordinates and global operators in full coords,
            • optionally add ``g_extra_full`` with norm budgeting,
            • dispatch to simultaneous or Gauss–Seidel channel strategy,
            • call ``_lm_linear_step`` and scatter the recovered step to ``p_h``.
        4) If a single ``SchurJTJ`` was used within a union, prefer the recovered full local step.
        5) Optionally perform a final linear least-squares refinement via provider hooks.
        6) Apply a global trust-region style clip to the full step (if anneal gating is active).
        7) Cache diagnostics (gradients, predicted reductions, last bucket map).

        Side effects / state
        --------------------
        • Populates ``self._A_ops_global`` for ρ / geodesic-acceleration diagnostics.
        • Records ``self.state['last_g_pure']``, ``self.state['last_g']``,
        ``self.state['last_pred_reduction']``, ``self.state['global_clip_scale']``,
        ``self.state['last_bucket_amap']``, and ``self.state['last_bucket_total_dim']``.
        • Honors ``self.subsample_batches`` and distributed settings:
        reductions on right-hand sides use ``torch.distributed.all_reduce`` when initialized.

        Notes
        -----
        • The “union coordinates” are compact parameter indices local to a group; global
        operators are mirrored for diagnostics and (if needed) global solves.
        • The diagonal used for LM damping inside unions matches ``_lm_linear_step``’s policy:
        ones when parameter-scaling is enabled; otherwise a median-floored diag(JᵀJ).
        • When SPLA is enabled, the inner solves invoked by this routine will use the
        current SPLA preconditioner policy (tier A/B/C) inside ``_lm_linear_step``.
        """

        device, dtype = p_h.device, p_h.dtype
        its_last = 0
        pred_reduction_sum = None
        max_batches = self.subsample_batches
        t_assembly0 = timeit.default_timer() if getattr(self, "timing_profile_enable", False) else None
        union_sizes: list[int] = []
        union_mode_counts: dict[str, int] = defaultdict(int)

        def _dist_active() -> bool:
            checker = getattr(self, "_distributed_is_initialized", None)
            if callable(checker):
                try:
                    return bool(checker())
                except Exception:
                    return False
            try:
                return bool(torch.distributed.is_initialized())
            except Exception:
                return False

        dist_active = _dist_active()

        cone_mode = str(getattr(self, "cone_aware_mode", "none") or "none")
        self._cone_runtime_guard(g_extra_full=g_extra_full)
        cone_every = max(1, int(getattr(self, "cone_diagnostic_every", 1) or 1))
        cone_due = (
            cone_mode in {"harmonic_on_conflict", "harmonic_on_violation"}
            or (cone_mode == "diagnose" and int(iteration) % cone_every == 0)
        )
        cone_indices = tuple(getattr(self, "_cone_objective_indices", ()) or ())
        cone_labels = tuple(getattr(self, "_cone_objective_labels", ()) or ())
        cone_module_weights = tuple(
            float(getattr(self.residual_modules[idx], "weight", 1.0))
            for idx in cone_indices
        )
        cone_module_normalizations = tuple(
            str(getattr(self.residual_modules[idx], "normalization", "mean"))
            for idx in cone_indices
        )
        cone_position = {int(rm_idx): pos for pos, rm_idx in enumerate(cone_indices)}
        cone_gradient_buffers = (
            [torch.zeros_like(p_h) for _ in cone_indices]
            if cone_due and cone_indices
            else None
        )

        # Baseline for global step clipping (anneal mode)
        p_before = p_h.clone()

        # Global operators used for ρ/GA and per-solve SPLA metadata
        self._A_ops_global   = []
        self._blocks_current = []
        if self.use_geodesic_acceleration:
            self._last_JTJ_ops = []

        # ---------------- First pass: survey providers -> buckets -----------------
        buckets: dict[tuple[int, tuple[int]], dict] = {}

        def _bucket(key, *, amap_ref: torch.Tensor | None = None):
            if key not in buckets:
                buckets[key] = dict(amap_ref=amap_ref, g_parts=[], ops_parts=[], separable=True)
            return buckets[key]

        # push current p_h into live tensors once
        self._copy_into_params(self.params, p_h)
        damping_full = self._evidence_damping_multiplier_full(device=device, dtype=dtype)

        # Optional: segment-cluster (RAS) sweep for segmented providers.
        # This updates p_h in-place and returns a set of ResidualModules that
        # should be skipped by the standard bucket path.
        cluster_skip_rm_ids: set[int] = set()
        g_cluster_pure: Optional[torch.Tensor] = None
        if bool(getattr(self, "segment_cluster_enable", False)):
            its_sc, pred_sc, cluster_skip_rm_ids, g_cluster_pure = self._segment_cluster_ras_update(
                p_h,
                lam=lam,
                iteration=iteration,
                lam_LM=lam_LM,
                max_batches=max_batches,
                g_extra_full=g_extra_full,
                h_prev=h_prev,
                damping_full=damping_full,
            )
            if its_sc is not None:
                its_last = int(its_sc)
            if pred_sc is not None:
                pred_reduction_sum = pred_sc if pred_reduction_sum is None else (pred_reduction_sum + pred_sc)

            # make the updated parameters visible to the remaining providers
            if cluster_skip_rm_ids:
                self._copy_into_params(self.params, p_h)

        for rm_index, rm in enumerate(self.residual_modules):
            if id(rm) in cluster_skip_rm_ids:
                continue
            for blk_orig in rm.blocks():
                for blk in self._maybe_split_block(blk_orig):
                    # blk = as_block(blk, device=device)
                    # gmap = blk.global_map
                    # if gmap.numel() == 0: continue
                    gmap = getattr(blk, "global_map", None)
                    # If a provider omits global_map (preferred in ParamPack),
                    # we still proceed; ResidualsModule.accumulate will canonicalize.
                    if isinstance(gmap, torch.Tensor) and gmap.numel() == 0:
                        continue

                    # Provider hook(s)
                    providers_list = getattr(rm, "providers", None) or (
                        [getattr(rm, "adaptor", None)] if hasattr(rm, "adaptor") else []
                    )
                    for pr in providers_list:
                        if pr is None or not hasattr(pr, "pre_block"): continue
                        try:
                            off = provider_offset[id(pr)]; npr = pr.num_parameters()
                            p_slice = p_h[off:off+npr]
                        except Exception:
                            p_slice = p_h
                        seg = blk.get("segments") if isinstance(blk, dict) else getattr(blk, "segments", None)
                        try:
                            pr.pre_block(block=blk, theta=None)
                        except TypeError:
                            try: pr.pre_block(block=blk)
                            except TypeError:
                                try: pr.pre_block(p_slice, segments=seg) if seg is not None else pr.pre_block(p_slice)
                                except TypeError:
                                    getattr(pr, "pre_block_hook", lambda *_: None)(p_slice)

                    g_blk, ops_blk, sep_blk, amap_blk = rm.accumulate(
                        p_h, device=device,
                        global_map=gmap,
                        analytic_map=blk.analytic_map,
                        segments=blk.segments,
                        dimension_map=blk.dimension_map,
                        param_mask=blk.param_mask,
                        weight=blk.weight,
                        max_batches=max_batches,
                        owner=getattr(blk, "owner", None),
                        prefer_dense_diag=(self.LM_strategy in ("explicit","direct_solve")),
                    )
                    if g_blk is None:
                        continue

                    ny, P_loc = g_blk.shape
                    # amap may be per-output tiled or single row
                    if amap_blk.numel() == P_loc:
                        amap_blk_reshaped = amap_blk.unsqueeze(0).expand(ny, -1).contiguous()
                    elif amap_blk.numel() == ny * P_loc:
                        amap_blk_reshaped = amap_blk.reshape(ny, P_loc)
                    else:
                        raise AssertionError(
                            f"analytic_map length {amap_blk.numel()} incompatible with gradient shape {tuple(g_blk.shape)}"
                        )

                    for d in range(ny):
                        g_d    = g_blk[d]
                        amap_d = amap_blk_reshaped[d]
                        assert amap_d.numel() == g_d.numel()

                        if cone_gradient_buffers is not None and rm_index in cone_position:
                            cone_gradient_buffers[cone_position[rm_index]].index_add_(
                                0, amap_d, g_d
                            )

                        key = (d, tuple(amap_d.tolist()))
                        b   = _bucket(key, amap_ref=amap_d)
                        b["g_parts"].append(g_d)
                        b["ops_parts"].append(ops_blk[d])
                        b["separable"] &= sep_blk

        if cone_gradient_buffers is not None and dist_active:
            for cone_gradient in cone_gradient_buffers:
                torch.distributed.all_reduce(
                    cone_gradient,
                    op=torch.distributed.ReduceOp.SUM,
                )

        # ---------------- Group buckets by identical union -----------------------
        topo_cache = getattr(self, "_bucket_topology_cache", None)
        if topo_cache is None:
            topo_cache = {}
            self._bucket_topology_cache = topo_cache
        use_topo_cache = bool(getattr(self, "block_topology_cache_enable", True))
        topo_cache_cap = max(1, int(getattr(self, "block_topology_cache_max_entries", 8192)))
        topo_hits = 0
        topo_misses = 0

        def _topology_from_amap_tuple(amap_key: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], int]:
            """
            Return cached topology for an analytic-map tuple:
                union_key : first-appearance unique parameter ids
                rev_key   : per-entry map into union_key coordinates
                offset0   : first coordinate index in union_key (for ShiftedJTJ)
            """
            nonlocal topo_hits, topo_misses
            if use_topo_cache:
                cached = topo_cache.get(amap_key, None)
                if cached is not None:
                    topo_hits += 1
                    return cached

            pos: dict[int, int] = {}
            union_list: list[int] = []
            rev_list: list[int] = []
            for raw_idx in amap_key:
                p_idx = int(raw_idx)
                j = pos.get(p_idx, None)
                if j is None:
                    j = len(union_list)
                    pos[p_idx] = j
                    union_list.append(p_idx)
                rev_list.append(j)

            entry = (tuple(union_list), tuple(rev_list), int(rev_list[0]) if rev_list else 0)
            topo_misses += 1
            if use_topo_cache:
                if len(topo_cache) >= topo_cache_cap:
                    topo_cache.clear()
                topo_cache[amap_key] = entry
            return entry

        bucket_topology: dict[tuple[int, tuple[int]], tuple[tuple[int, ...], tuple[int, ...], int]] = {}
        groups: dict[tuple, list[tuple[int, tuple[int]]]] = defaultdict(list)
        for key in buckets.keys():
            union_key, rev_key, offset0 = _topology_from_amap_tuple(key[1])
            bucket_topology[key] = (union_key, rev_key, offset0)
            groups[union_key].append(key)

        self.state["block_topology_cache_hits_total"] = int(self.state.get("block_topology_cache_hits_total", 0)) + int(topo_hits)
        self.state["block_topology_cache_miss_total"] = int(self.state.get("block_topology_cache_miss_total", 0)) + int(topo_misses)
        if t_assembly0 is not None:
            self._timing_record("block_assembly", (timeit.default_timer() - t_assembly0) * 1e3)

        last_union_tensor: torch.Tensor | None = None
        do_global = bool(self.force_simultaneous_solution or self.constraints.has_eq())

        # If global solve is requested, just build global ops during the group pass
        if do_global:
            self.state["bucket_solve_scope_last"] = "global"
            for ukey, keys in groups.items():
                amap_union = torch.tensor(list(ukey), device=device, dtype=torch.long)
                last_union_tensor = amap_union
                union_sizes.append(int(amap_union.numel()))

                # Collect ops for this group's global + local (union) operators
                ops_global_block = []
                ops_local_block  = []

                for key in keys:
                    b = buckets[key]
                    _, rev_key, offset = bucket_topology[key]
                    rev_len = len(rev_key)
                    for g_p, ops_p in zip(b["g_parts"], b["ops_parts"]):
                        if g_p.numel() != rev_len:
                            raise AssertionError(
                                f"gradient length {g_p.numel()} incompatible with cached rev length {rev_len}"
                            )
                        for op in ops_p:
                            # global operator lives in the full-parameter space
                            ops_global_block.append(
                                ShiftedJTJ(op, offset=amap_union[offset].item(), P_total=self.total_parameters)
                            )
                            # local operator lives in union coords (for preconditioning)
                            ops_local_block.append(
                                ShiftedJTJ(op, offset, int(amap_union.numel()))
                            )

                # register per-group sums
                if ops_global_block:
                    sum_global = SumJTJ(ops_global_block)
                    self._A_ops_global.append(sum_global)
                    if self.use_geodesic_acceleration and lam_LM > self.ga_lam_min:
                        self._last_JTJ_ops.append(sum_global)

                if ops_local_block:
                    self._blocks_current.append((SumJTJ(ops_local_block), amap_union))

            # Build the full gradient now (baseline J^T r at p)
            g_full = torch.zeros_like(p_h)
            for b in buckets.values():
                amap_ref = b["amap_ref"]
                for g_p in b["g_parts"]:
                    g_full.index_add_(0, amap_ref, g_p)
            if g_cluster_pure is not None:
                g_full = g_full + g_cluster_pure
                self.state["last_g_cluster_pure"] = g_cluster_pure.detach().clone()
            self.state["last_g_pure"] = g_full.clone()
            g_total = g_full
            if g_extra_full is not None:
                g_ext = g_extra_full
                ratio = getattr(self, "ext_rhs_budget_ratio", 0.5)
                if ratio is not None:
                    gn = g_total.norm() + self.vtiny
                    en = g_ext.norm()
                    if bool(torch.isfinite(en).item()) and en > 0:
                        gamma = min(1.0, float(ratio) * float(gn) / float(en))
                        g_ext = gamma * g_ext
                g_total = g_total + g_ext
            self.state["last_g"] = g_total

            # One global LM linear system across all parameters
            ops_nested = [*self._A_ops_global]  # list[JTJOperator]-like
            if dist_active:
                torch.distributed.all_reduce(g_total, op=torch.distributed.ReduceOp.SUM)
            _print_lm_solve_once("global", f"[LM][bucket] solving P={p_h.numel()} (global non-separable)")
            union_mode_counts["global"] += 1
            h_global, its, pred, h_global_full = self._lm_linear_step(
                operators_nested=ops_nested, g_total=g_total, n=p_h.numel(), lam=lam,
                x_prev=h_prev, damping_multiplier=damping_full,
                tiny=self.tiny, verbose=False, verbose_chosen=False,
                amap_union=torch.arange(p_h.numel(), device=device, dtype=torch.long),
            )
            # Prefer full (keep+elim) step when a *single* Schur was in play globally.
            # In typical global solves there are multiple Schur blocks → recovery None.
            h_apply = (h_global_full
                       if (h_global_full is not None and h_global_full.numel() == p_h.numel())
                       else h_global)
            p_h += h_apply
            its_last = int(its)
            pred_reduction_sum = pred

        else:
            self.state["bucket_solve_scope_last"] = "per_union"
            # ---------- Per-group solves (simultaneous on union) ----------
            for ukey, keys in groups.items():
                amap_union = torch.tensor(list(ukey), device=device, dtype=torch.long)
                last_union_tensor = amap_union
                P = int(amap_union.numel())
                union_sizes.append(P)

                # Trivial separable fast path: single member and separable=True
                group_is_trivially_separable = (len(keys) == 1) and buckets[keys[0]]["separable"]

                if group_is_trivially_separable:
                    (d, _), b = keys[0], buckets[keys[0]]
                    g = torch.zeros(P, device=device, dtype=dtype)
                    ops_local, ops_global = [], []
                    _, rev_key, offset = bucket_topology[keys[0]]
                    rev = torch.tensor(rev_key, device=device, dtype=torch.long)
                    for g_p, ops_p in zip(b["g_parts"], b["ops_parts"]):
                        if g_p.numel() != rev.numel():
                            raise AssertionError(
                                f"gradient length {g_p.numel()} incompatible with cached rev length {rev.numel()}"
                            )
                        g.index_add_(0, rev, g_p)
                        for op in ops_p:
                            ops_local.append(ShiftedJTJ(op, offset, P))
                            ops_global.append(ShiftedJTJ(op, offset=amap_union[offset].item(), P_total=self.total_parameters))

                    if dist_active:
                        torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.SUM)

                    # external RHS slice
                    if g_extra_full is not None:
                        g_ext = g_extra_full.index_select(0, amap_union)
                        ratio = getattr(self, "ext_rhs_budget_ratio", 0.5)
                        if ratio is not None:
                            gn = g.norm() + self.vtiny
                            en = g_ext.norm()
                            if bool(torch.isfinite(en).item()) and en > 0:
                                gamma = min(1.0, float(ratio) * float(gn) / float(en))
                                g_ext = gamma * g_ext
                        g = g + g_ext

                    sum_global = SumJTJ(ops_global)
                    self._A_ops_global.append(sum_global)
                    if self.use_geodesic_acceleration and lam_LM > self.ga_lam_min:
                        self._last_JTJ_ops.append(sum_global)

                    x_prev_slice = (h_prev[amap_union].clone() if (h_prev is not None and h_prev.numel() == p_h.numel()) else None)
                    # Register the union operator so SPLA can pick up the correct local map
                    A_loc = SumJTJ(ops_local)
                    self._blocks_current.append((A_loc, amap_union))
                    _print_lm_solve_once("trivial_sep", f"[LM][bucket] solving P={P} (trivially separable union)")
                    union_mode_counts["trivial_separable"] += 1
                    damping_union = None if damping_full is None else damping_full.index_select(0, amap_union)
                    h, its, pred_reduction, h_full_local = self._lm_linear_step(
                        [A_loc], g, P, lam, x_prev=x_prev_slice,
                        damping_multiplier=damping_union,
                        tiny=self.tiny,
                        amap_union=amap_union,
                    )
                    # If Schur was used inside this union, apply the recovered full local step.
                    h_apply = (h_full_local
                               if (h_full_local is not None and h_full_local.numel() == P)
                               else h)

                    # Debug output: trace update application
                    if os.environ.get("NESTYNET_DEBUG_MASK"):
                        print(f"[UPDATE] amap_union: min={amap_union.min().item()}, max={amap_union.max().item()}, len={amap_union.numel()}", file=sys.stderr)
                        print(f"[UPDATE] h_apply: numel={h_apply.numel()}, norm={h_apply.norm().item():.2e}", file=sys.stderr)

                    p_h[amap_union] += h_apply
                    its_last = int(its)
                    if pred_reduction is not None:
                        pred_reduction_sum = pred_reduction if pred_reduction_sum is None else pred_reduction_sum + pred_reduction
                    continue

                # ---- coupled path: channels share parameters in this union -------------------
                # strategy dispatch
                strat = getattr(self, "coupled_bucket_strategy", "simultaneous")
                # If Gauss-Seidel is not allowed, fall back to simultaneous
                if strat == "sequential_channels" and not allow_gauss_seidel:
                    strat = "simultaneous"

                # Build per-channel pieces once, in union coordinates
                channels: list[dict] = []
                ops_global_all, ops_local_all = [], []
                g_total = torch.zeros(P, device=device, dtype=dtype)

                for key in keys:
                    b   = buckets[key]
                    _, rev_key, offset = bucket_topology[key]
                    rev = torch.tensor(rev_key, device=device, dtype=torch.long)

                    # accumulate this channel's gradient and ops on the union
                    g_k = torch.zeros(P, device=device, dtype=dtype)
                    ops_local_k, ops_global_k = [], []

                    for g_p, ops_p in zip(b["g_parts"], b["ops_parts"]):
                        if g_p.numel() != rev.numel():
                            raise AssertionError(
                                f"gradient length {g_p.numel()} incompatible with cached rev length {rev.numel()}"
                            )
                        g_k.index_add_(0, rev, g_p)
                        for op in ops_p:
                            op_loc = ShiftedJTJ(op, offset, P)  # lives in union coords
                            ops_local_k.append(op_loc)
                            ops_local_all.append(op_loc)
                            op_glob = ShiftedJTJ(op, offset=amap_union[offset].item(), P_total=self.total_parameters)
                            ops_global_k.append(op_glob)
                            ops_global_all.append(op_glob)

                    A_k = SumJTJ(ops_local_k) if ops_local_k else None
                    channels.append({"A": A_k, "g": g_k})
                    g_total += g_k

                if dist_active:
                    for ch in channels:
                        torch.distributed.all_reduce(ch["g"], op=torch.distributed.ReduceOp.SUM)

                # use the reduced channel vectors to form a global g_total for budgeting
                g_total = torch.zeros(P, device=device, dtype=dtype)
                for ch in channels:
                    g_total += ch["g"]

                # External RHS slice (apply same norm-budgeting as used elsewhere)
                if g_extra_full is not None and P > 0:
                    g_ext = g_extra_full.index_select(0, amap_union)
                    ratio = getattr(self, "ext_rhs_budget_ratio", 0.5)
                    if ratio is not None:
                        gn = g_total.norm() + self.vtiny
                        en = g_ext.norm()
                        if bool(torch.isfinite(en).item()) and en > 0:
                            g_ext = g_ext * min(1.0, float(ratio) * float(gn) / float(en))

                    if strat == "sequential_channels" and len(channels) > 0:
                        # spread evenly so Σ_k b_k matches the simultaneous RHS
                        share = g_ext / float(len(channels))
                        for ch in channels:
                            ch["g"] = ch["g"] + share
                    else:
                        g_total = g_total + g_ext

                # Global operator (for ρ/GA) is always the sum across channels
                if len(ops_global_all) > 0 and P > 0:
                    sum_global = SumJTJ(ops_global_all)
                    self._A_ops_global.append(sum_global)
                    if self.use_geodesic_acceleration and lam_LM > self.ga_lam_min:
                        self._last_JTJ_ops.append(sum_global)

                x_prev_slice = (h_prev[amap_union].clone()
                                if (h_prev is not None and h_prev.numel() == p_h.numel()) else None)
                damping_union = None if damping_full is None else damping_full.index_select(0, amap_union)

                if strat == "sequential_channels":
                    # --------- one Gauss-Seidel sweep across channels on the union ----------
                    h_accum = (x_prev_slice.clone()
                            if x_prev_slice is not None
                            else torch.zeros(P, device=device, dtype=dtype))
                    omega = float(getattr(self, "gs_relaxation", 1.0))  # SOR factor (1.0 == GS)

                    # Optional heuristic: order by descending ||b_k|| (comment out to keep original order)
                    # order = sorted(range(len(channels)),
                    #                key=lambda i: float(channels[i]["g"].norm().item()),
                    #                reverse=True)
                    order = range(len(channels))

                    for i in order:
                        A_k = channels[i]["A"]
                        if A_k is None:
                            continue
                        # Ensure SPLA sees the right (A_k, amap_union) pair
                        self._blocks_current.append((A_k, amap_union))

                        b_k = channels[i]["g"]
                        # Build LM diagonal D to match _lm_linear_step's policy
                        # (I if parameter scaling is enabled, else median-floored diag(JᵀJ))
                        diagJ = A_k.diag()
                        if dist_active:
                            torch.distributed.all_reduce(diagJ, op=torch.distributed.ReduceOp.SUM)

                        if self.parameter_scaling:
                            D_lm_local = torch.ones_like(diagJ)
                        else:
                            med = diagJ.clamp_min(self.tiny).median()
                            D_lm_local = diagJ.clamp_min(med)
                        if damping_union is not None:
                            D_lm_local = self._lm_apply_damping_multiplier(D_lm_local, damping_union)

                        # RHS for this channel step:  b_k - (A_k + λ D) h
                        rhs = b_k - A_k.matvec(h_accum) - lam * (D_lm_local * h_accum)

                        # _lm_linear_step wraps A_k in DistributedJTJ when
                        # distributed reduction is active, so rhs must not be
                        # reduced a second time here.
                        _print_lm_solve_once(f"gs_ch{i}", f"[LM][bucket] solving P={P} (block Gauss-Seidel channel {i})")
                        delta, its, pred_k, delta_full = self._lm_linear_step(
                            [A_k], rhs, P, lam, x_prev=None,
                            damping_multiplier=damping_union,
                            tiny=self.tiny,
                            amap_union=amap_union,
                        )
                        # Prefer recovered full local correction when a single Schur is present.
                        delta_apply = (delta_full
                                       if (delta_full is not None and delta_full.numel() == P)
                                       else delta)
                        # SOR update
                        if omega != 1.0:
                            delta_apply = omega * delta_apply
                        h_accum += delta_apply
                        its_last = int(its)
                        if pred_k is not None:
                            pred_reduction_sum = (pred_k if pred_reduction_sum is None
                                                else pred_reduction_sum + pred_k)

                    p_h[amap_union] += h_accum
                    union_mode_counts["sequential_channels"] += 1

                else:
                    # ------------------------ simultaneous solution ------------------------
                    if len(ops_local_all) == 0 or P == 0:
                        h, its, pred_reduction, h_full_local = (
                            torch.zeros(P, device=device, dtype=dtype),
                            0,
                            None,
                            None,
                        )
                    else:
                        A_tot = SumJTJ(ops_local_all)
                        # Register the union operator for SPLA
                        self._blocks_current.append((A_tot, amap_union))
                        if dist_active:
                            torch.distributed.all_reduce(g_total, op=torch.distributed.ReduceOp.SUM)
                        _print_lm_solve_once("simul_union", f"[LM][bucket] solving P={P} (simultaneous union)")
                        union_mode_counts["simultaneous"] += 1
                        h, its, pred_reduction, h_full_local = self._lm_linear_step(
                            [A_tot], g_total, P, lam, x_prev=x_prev_slice,
                            damping_multiplier=damping_union,
                            tiny=self.tiny,
                            amap_union=amap_union,
                        )
                    # If Schur was used across this union, apply recovered full local step.
                    h_apply = (h_full_local
                               if (h_full_local is not None and h_full_local.numel() == P)
                               else h)
                    p_h[amap_union] += h_apply
                    its_last = int(its)
                    if pred_reduction is not None:
                        pred_reduction_sum = (pred_reduction if pred_reduction_sum is None
                                            else pred_reduction_sum + pred_reduction)


            # Build full baseline gradient for downstream (Armijo/ρ)
            g_full = torch.zeros_like(p_h)
            for b in buckets.values():
                amap_ref = b["amap_ref"]
                for g_p in b["g_parts"]:
                    g_full.index_add_(0, amap_ref, g_p)
            if g_cluster_pure is not None:
                g_full = g_full + g_cluster_pure
                self.state["last_g_cluster_pure"] = g_cluster_pure.detach().clone()
            self.state["last_g_pure"] = g_full.clone()
            if g_extra_full is not None:
                g_full = g_full + g_extra_full
            self.state["last_g"] = g_full

        if cone_gradient_buffers is not None:
            cone_gradients = torch.stack(cone_gradient_buffers, dim=0)
            cone_global_operator = (
                SumJTJ(self._A_ops_global)
                if getattr(self, "_A_ops_global", None)
                else None
            )
            pred_reduction_sum = self._cone_diagnose_or_intervene(
                gradients=cone_gradients,
                labels=cone_labels,
                module_weights=cone_module_weights,
                module_normalizations=cone_module_normalizations,
                p_before=p_before,
                p_candidate=p_h,
                total_gradient=g_full,
                global_operator=cone_global_operator,
                damping_full=damping_full,
                lam=lam,
                iteration=iteration,
                pred_reduction=pred_reduction_sum,
            )

        # --- Global step clip (trust-region style) ---------------------------------
        scale = 1.0
        if bool(self.state.get("is_anneal", False)) \
        and self.anneal_max_step_norm is not None and self.anneal_max_step_norm > 0.0:
            dh_full = p_h - p_before
            hn = torch.linalg.norm(dh_full)
            if bool(torch.isfinite(hn).item()) and hn > self.anneal_max_step_norm:
                scale = float(self.anneal_max_step_norm / (hn + 1e-16))
                p_h.copy_(p_before + dh_full * scale)
        self.state["last_pred_reduction_pure"] = None if pred_reduction_sum is None else pred_reduction_sum.clone()
        if pred_reduction_sum is not None and scale < 0.999:
            pred_reduction_sum = pred_reduction_sum * (scale * scale)
        self.state["last_pred_reduction"] = pred_reduction_sum
        self.state["global_clip_scale"] = scale

        # p_h_lin receives the LM-updated params for optional linear refinement
        p_h_lin[:] = p_h[:]

        # Final linear LS refinement across all residual-modules (unchanged)
        if self.linear_refinement and iteration > 0:
            self._copy_into_params(self.params, p_h)
            for rm in self.residual_modules:
                for pr in getattr(rm, "providers", []):
                    if not hasattr(pr, "linear_refinement"):
                        continue
                    idx, new_vals = pr.linear_refinement([rm], device=p_h.device, lam_LM=lam_LM, ridge_val=self.lin_ridge_floor)
                    if idx is None: continue
                    p_h_lin[idx] = new_vals

        # If segment-cluster ran but no bucket/union/global operator was assembled,
        # ensure we don't retain stale operator geometry from a previous iteration.
        if cluster_skip_rm_ids and last_union_tensor is None:
            try:
                self._A_ops_global = []
            except Exception:
                pass
            for _k in (
                "_Aop_unscaled_sum", "_A_ops_unscaled",
                "diag_JTJ_unscaled", "_last_g_scaled", "_last_S_diag",
                "_diag_Dlm", "lam_over_medJ_alg",
            ):
                try:
                    self.state.pop(_k, None)
                except Exception:
                    pass

        # Diagnostics
        if last_union_tensor is not None:
            self.state['last_bucket_amap'] = last_union_tensor.detach()
        else:
            # conservative: use global index range when no groups/buckets
            self.state['last_bucket_amap'] = torch.arange(self.total_parameters, device=device, dtype=torch.long)
        self.state['last_bucket_total_dim'] = int(self.total_parameters)
        self.state["union_count_last"] = int(len(union_sizes))
        self.state["union_solver_modes_last"] = {str(k): int(v) for k, v in union_mode_counts.items()}
        self.state["segment_cluster_active_last"] = bool(cluster_skip_rm_ids)
        if union_sizes:
            vals = torch.tensor(union_sizes, device=device, dtype=torch.float64)
            self.state["union_size_min_last"] = int(vals.min().item())
            self.state["union_size_mean_last"] = float(vals.mean().item())
            self.state["union_size_max_last"] = int(vals.max().item())
        else:
            self.state["union_size_min_last"] = None
            self.state["union_size_mean_last"] = None
            self.state["union_size_max_last"] = None

        return its_last, pred_reduction_sum


    # ------------------------------------------------------------------
    # Local LM solve wrapper for segment-cluster updates
    # ------------------------------------------------------------------
    def _lm_linear_step_local(
        self,
        operators_nested,
        g_total: torch.Tensor,
        n: int,
        lam: float,
        *,
        x_prev: torch.Tensor | None = None,
        damping_multiplier: torch.Tensor | None = None,
        tiny: float = 1e-8,
        amap_union: torch.Tensor | None = None,
    ):
        """Call _lm_linear_step without polluting global LM bookkeeping.

        Segment-cluster (RAS) mode may invoke many *local* LM solves per outer iteration.
        Those sub-solves must not overwrite global state used by acceptance logic,
        conditioning diagnostics, SPLA caches, or overdamped-gradient gates.

        This wrapper snapshots and restores the relevant global state and operator hooks,
        while still returning the local solution and predicted reduction.
        """
        # Shallow snapshot is sufficient: we only need to restore key->object bindings.
        state0 = dict(self.state)
        Aops0 = getattr(self, "_A_ops_global", None)
        blocks0 = getattr(self, "_blocks_current", None)
        lastS0 = getattr(self, "_last_S_diag", None)
        try:
            return self._lm_linear_step(
                operators_nested, g_total, n, lam,
                x_prev=x_prev, damping_multiplier=damping_multiplier, tiny=tiny,
                amap_union=amap_union,
            )
        finally:
            # Restore bookkeeping (local solves must not stomp global keys)
            try:
                self.state.clear()
                self.state.update(state0)
            except Exception:
                self.state = state0
            if Aops0 is not None:
                self._A_ops_global = Aops0
            if blocks0 is not None:
                self._blocks_current = blocks0
            self._last_S_diag = lastS0

    # ------------------------------------------------------------------
    # Batched cluster solve helpers (collect → batch-solve → scatter)
    # ------------------------------------------------------------------

    def _collect_cluster_system(
        self,
        cid: int,
        plan: _SegmentClusterPlan,
        pr: SegmentedAdaptor,
        rm: ResidualsModule,
        base,
        p_h: Tensor,
        *,
        lam: float,
        device: torch.device,
        dtype: torch.dtype,
        Psm: int,
        Na: int, Nb: int, Nc: int, NK: int,
        g_extra_full: Optional[Tensor],
        damping_full: Optional[Tensor],
        pen_enable: bool,
        mu: float,
        pen_curv_diag: bool,
        prepared_batches: list,
        lam_LM: float,
        baseline_f_total,
    ) -> Optional[_ClusterCollected]:
        """Collect the dense linear system for one cluster (Phase A+B+C).

        Returns a _ClusterCollected ready for batched solve, or None if
        accumulation yielded nothing.
        """
        tiny = float(getattr(self, "tiny", 1e-8))
        core = plan.core_clusters[cid]
        ext = plan.ext_clusters[cid]
        core_set = set(core)
        ext_t = torch.tensor(ext, device=device, dtype=torch.long)

        # Provider hook for this cluster
        try:
            pr.pre_block(block={"segments": ext_t}, theta=None)
        except TypeError:
            try:
                pr.pre_block(block={"segments": ext_t})
            except TypeError:
                pr.pre_block(p_h, segments=ext_t)

        # Build maps for this ext block.
        _, _, _, _, amap, dmap = base.block_indices_for_segments(
            int(ext_t.min().item()), int(ext_t.max().item()) + 1, segments=ext_t
        )
        linear_mask = pr._build_linear_mask_for_block(ext_t)

        g_blk, ops_blk, sep_blk, amap_univ = rm.accumulate(
            p_h,
            device=device,
            global_map=amap,
            analytic_map=amap,
            segments=ext_t,
            dimension_map=dmap,
            param_mask=None,
            weight=float(getattr(rm, "weight", 1.0)),
            max_batches=None,
            owner=id(pr),
            prefer_dense_diag=(self.LM_strategy in ("explicit", "direct_solve")),
            lam_LM=lam_LM,
            linear_mask=linear_mask,
            data_prepared_batches=prepared_batches,
            baseline_f_total_batches=baseline_f_total,
        )
        if g_blk is None:
            return None

        ny = int(g_blk.shape[0]) if g_blk.dim() > 1 else 1
        P_loc = int(g_blk.shape[-1])

        # Reshape analytic map to (ny, P_loc)
        if amap_univ is None or (not torch.is_tensor(amap_univ)):
            return None
        if int(amap_univ.numel()) == P_loc:
            amap2d = amap_univ.view(1, P_loc).expand(ny, P_loc).contiguous()
        elif int(amap_univ.numel()) == ny * P_loc:
            amap2d = amap_univ.view(ny, P_loc)
        else:
            raise RuntimeError(
                f"[segcluster] unexpected amap size {int(amap_univ.numel())} for ny={ny}, P={P_loc}"
            )

        # Full (pre-Schur) analytic map
        off = int(provider_offset.get(id(pr), 0))
        P_full = int(len(ext) * Psm)
        amap_full2d: Optional[Tensor] = None
        try:
            amap_full_univ = (off + amap).long().contiguous()
            if int(amap_full_univ.numel()) == ny * P_full:
                amap_full2d = amap_full_univ.view(ny, P_full)
        except Exception:
            amap_full2d = None

        # Local core mask
        is_core_seg = torch.tensor([int(s) in core_set for s in ext], device=device, dtype=torch.bool)
        core_mask_full = is_core_seg.repeat_interleave(Psm)
        core_mask = core_mask_full

        # Schur keep-index handling
        keep_idx: Optional[Tensor] = None
        if bool(getattr(self, "use_schur", False)) and isinstance(linear_mask, torch.Tensor) and linear_mask.numel():
            lm = linear_mask
            lm_row = None
            if int(lm.numel()) == ny * P_full:
                lm2d = lm.view(ny, P_full)
                lm_row = lm2d[0]
            elif int(lm.numel()) == P_full:
                lm_row = lm
            if lm_row is not None:
                keep_mask = ~lm_row
                if bool(keep_mask.any()) and bool(lm_row.any()):
                    keep_idx = torch.nonzero(keep_mask, as_tuple=True)[0]
                    core_mask = core_mask_full.index_select(0, keep_idx)

        if int(core_mask.numel()) != P_loc:
            core_mask = torch.ones(P_loc, device=device, dtype=torch.bool)
            keep_idx = None
            amap_full2d = None

        # Build the collected data
        info = _ClusterCollected(cid=cid, P_loc=P_loc, core_mask=core_mask)

        # Helper: build dense A (JTJ + lam*D_lm) and JTJ for one system
        def _build_system(A_loc, g_vec, g_pure_vec, amap_row, d_idx: int):
            damping_local = None if damping_full is None else damping_full.index_select(0, amap_row)
            # g_extra slice with norm budgeting
            if g_extra_full is not None:
                g_ext = g_extra_full.index_select(0, amap_row)
                ratio = getattr(self, "ext_rhs_budget_ratio", 0.5)
                if ratio is not None:
                    gn = g_vec.norm() + self.vtiny
                    en = g_ext.norm()
                    if bool(torch.isfinite(en).item()) and en > 0:
                        gamma = min(1.0, float(ratio) * float(gn) / float(en))
                        g_ext = gamma * g_ext
                g_vec = g_vec + g_ext

            # Penalty terms (K-only)
            if pen_enable and mu > 0.0 and amap_full2d is not None:
                theta_full = p_h.index_select(0, amap_full2d[d_idx])
                g_pen, diag_add = self._segment_cluster_overlap_penalty_terms(
                    theta_full, ext, core_set, plan.adjacency,
                    Na=Na, Nb=Nb, Nc=Nc, NK=NK, Psm=Psm,
                    mu=float(mu), curvature_diag=pen_curv_diag,
                    keep_idx=keep_idx,
                )
                g_vec = g_vec + g_pen
                if diag_add is not None:
                    A_loc = DiagAddedJTJ(A_loc, diag_add)

            # Densify
            JTJ = materialize_dense(A_loc)
            if JTJ is None:
                return None  # cannot batch if not densifiable
            diag_JTJ = JTJ.diag()

            # Build D_lm and form ready-to-solve matrix
            if self.parameter_scaling:
                # Column scaling
                diag_JTJ_raw = diag_JTJ.clamp_min(tiny)
                S_nom = diag_JTJ_raw.rsqrt()
                q05, q95 = torch.quantile(
                    S_nom,
                    torch.tensor([0.05, 0.95], dtype=S_nom.dtype, device=S_nom.device),
                )
                S_diag = S_nom.clamp(q05, q95)
                # Scale JTJ and g
                JTJ_s = S_diag.unsqueeze(0) * JTJ * S_diag.unsqueeze(1)
                g_s = S_diag * g_vec
                # D_lm in scaled coords (Marquardt style)
                scheme = str(getattr(self, "lambda_scheme", "marquardt"))
                if scheme == "dennis_more":
                    D_lm = S_diag.square()
                else:
                    D_lm = S_diag.square() * diag_JTJ_raw
                if damping_local is not None:
                    D_lm = self._lm_apply_damping_multiplier(D_lm, damping_local)
                A = JTJ_s.clone()
                A.diagonal().add_(lam * D_lm)
                # Store scaled versions — we need S_diag to unscale later
                info.A_dense.append(A)
                info.JTJ_dense.append(JTJ_s)
                info.g_vecs.append(g_s)
                info.g_pure_vecs.append(g_pure_vec)
                info.amap_rows.append(amap_row)
                # Stash S_diag for unscaling
                if not hasattr(info, '_S_diags'):
                    info._S_diags = []
                info._S_diags.append(S_diag)
            else:
                scale_D = diag_JTJ.clamp_min(tiny).median()
                D_lm = diag_JTJ.clamp_min(scale_D)
                if damping_local is not None:
                    D_lm = self._lm_apply_damping_multiplier(D_lm, damping_local)
                A = JTJ.clone()
                A.diagonal().add_(lam * D_lm)
                info.A_dense.append(A)
                info.JTJ_dense.append(JTJ)
                info.g_vecs.append(g_vec)
                info.g_pure_vecs.append(g_pure_vec)
                info.amap_rows.append(amap_row)

            return True

        # Collect systems
        if not sep_blk or ny == 1:
            A_loc = SumJTJ([op for sub in ops_blk for op in sub]) if isinstance(ops_blk, list) else SumJTJ([])
            g_vec = g_blk[0] if g_blk.dim() > 1 else g_blk
            g_pure_vec = g_vec.clone()
            amap_row = amap2d[0]
            ok = _build_system(A_loc, g_vec, g_pure_vec, amap_row, 0)
            if ok is None:
                return None
        else:
            for d in range(ny):
                amap_row = amap2d[d]
                g_vec = g_blk[d].clone()
                g_pure_vec = g_blk[d].clone()
                A_loc = SumJTJ(ops_blk[d]) if isinstance(ops_blk, list) else SumJTJ([])
                ok = _build_system(A_loc, g_vec, g_pure_vec, amap_row, d)
                if ok is None:
                    return None

        return info

    def _batched_direct_solve(
        self,
        collected: List[_ClusterCollected],
        lam: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Solve all collected cluster systems using batched torch.linalg.solve.

        Groups systems by P_loc (exact size match), stacks them into batches,
        solves, unscales, computes predicted reductions, and distributes
        solutions back into the collected objects.
        """
        if not collected:
            return

        # Flatten all systems across clusters into (A, JTJ, g, collected_idx, system_idx, S_diag_or_None)
        flat: List[Tuple[Tensor, Tensor, Tensor, int, int, Optional[Tensor]]] = []
        for ci, info in enumerate(collected):
            for si in range(len(info.A_dense)):
                S_diag = None
                if hasattr(info, '_S_diags') and info._S_diags:
                    S_diag = info._S_diags[si]
                flat.append((info.A_dense[si], info.JTJ_dense[si], info.g_vecs[si], ci, si, S_diag))
            # Pre-allocate solution slots
            info.h_solutions = [None] * len(info.A_dense)
            info.pred_reductions = [None] * len(info.A_dense)

        if not flat:
            return

        # Group by P_loc (exact match)
        from collections import defaultdict as _dd
        groups: Dict[int, List[int]] = _dd(list)  # P_loc -> list of indices into flat
        for fi, (A, JTJ, g, ci, si, S) in enumerate(flat):
            groups[int(A.shape[0])].append(fi)

        for P, indices in groups.items():
            K = len(indices)
            As = torch.stack([flat[i][0] for i in indices])          # (K, P, P)
            gs = torch.stack([flat[i][2] for i in indices])          # (K, P)

            # Batched solve: A h = -g
            try:
                h_batch = torch.linalg.solve(As, -gs.unsqueeze(-1)).squeeze(-1)  # (K, P)
            except torch.linalg.LinAlgError:
                # Fallback: solve each system individually, isolating the singular one
                h_batch = torch.zeros_like(gs)
                for k in range(K):
                    try:
                        h_batch[k] = torch.linalg.solve(As[k], -gs[k].unsqueeze(-1)).squeeze(-1)
                    except torch.linalg.LinAlgError:
                        h_batch[k] = torch.zeros(P, device=device, dtype=dtype)

            # Unscale and compute predicted reduction for each system
            for k, fi in enumerate(indices):
                A_k, JTJ_k, g_k, ci, si, S_diag = flat[fi]
                h_scaled = h_batch[k]
                used_overdamped_shortcut = False
                if bool(getattr(self, "enable_overdamped_grad_step", False)) and lam > 0.0:
                    D_lm = (A_k.diagonal() - JTJ_k.diagonal()) / lam
                    med_J = float(JTJ_k.diagonal().median().clamp_min(self.tiny))
                    med_D = float(D_lm.median().clamp_min(self.tiny))
                    ratio = lam * med_D / med_J if med_J > 0.0 else None
                    if ratio is not None and ratio > float(self.overdamped_grad_ratio):
                        h_scaled = -g_k / (lam * D_lm).clamp_min(self.tiny)
                        used_overdamped_shortcut = True

                # Unscale if parameter scaling was used
                h = h_scaled if S_diag is None else S_diag * h_scaled

                # Predicted reduction: pred = -g_unscaled . h - 0.5 * h . (JTJ_unscaled @ h)
                # When scaling: g_unscaled = g_scaled / S, JTJ_unscaled @ h = (S JTJ_s S) @ h = S * (JTJ_s @ (S * h))
                # But simpler: pred = -g_scaled . h_scaled - 0.5 * h_scaled . (JTJ_s @ h_scaled)
                # where h_scaled = h_batch[k] (before unscaling).
                # Use unscaled geometry for prediction to match reference code.
                if S_diag is not None:
                    # In scaled coords the gradient is g_k (already scaled)
                    JTJ_h_s = torch.mv(JTJ_k, h_scaled)
                    pred = (
                        -torch.vdot(g_k.reshape(-1), h_scaled.reshape(-1))
                        - 0.5
                        * torch.vdot(h_scaled.reshape(-1), JTJ_h_s.reshape(-1))
                    ).real
                else:
                    JTJ_h = torch.mv(JTJ_k, h)
                    pred = (
                        -torch.vdot(g_k.reshape(-1), h.reshape(-1))
                        - 0.5 * torch.vdot(h.reshape(-1), JTJ_h.reshape(-1))
                    ).real
                if used_overdamped_shortcut:
                    pred = pred.clamp_min(self.vtiny) if torch.isfinite(pred) else None

                collected[ci].h_solutions[si] = h
                collected[ci].pred_reductions[si] = pred

    def _scatter_cluster_solutions(
        self,
        info: _ClusterCollected,
        p_h: Tensor,
        g_cluster_pure: Tensor,
        pred_sum: Optional[Tensor],
    ) -> Tuple[int, Optional[Tensor]]:
        """Scatter solved cluster step into the global parameter vector.

        Returns (its_last, pred_sum).
        """
        idx_core = torch.nonzero(info.core_mask, as_tuple=True)[0]
        for j in range(len(info.h_solutions)):
            h = info.h_solutions[j]
            if h is None:
                continue
            amap_row = info.amap_rows[j]
            pred = info.pred_reductions[j]

            if idx_core.numel():
                p_h.index_add_(0, amap_row.index_select(0, idx_core), h.index_select(0, idx_core))
                g_cluster_pure.index_add_(0, amap_row.index_select(0, idx_core), info.g_pure_vecs[j].index_select(0, idx_core))

            if pred is not None:
                pred_sum = pred if pred_sum is None else (pred_sum + pred)

        return 0, pred_sum

    # ------------------------------------------------------------------
    # Segment-cluster (RAS) sweep for segmented providers
    # ------------------------------------------------------------------
    def _segment_cluster_ras_update(
        self,
        p_h: torch.Tensor,
        *,
        lam: float,
        iteration: int,
        lam_LM: float,
        max_batches: int | None,
        g_extra_full: torch.Tensor | None,
        h_prev: torch.Tensor | None,
        damping_full: torch.Tensor | None,
    ) -> Tuple[Optional[int], Optional[torch.Tensor], set[int], Optional[torch.Tensor]]:
        """Apply a restricted-additive-Schwarz style LM sweep over segment clusters.

        Returns
        -------
        its_last : Optional[int]
            Inner iterations from the last local solve (if any).
        pred_sum : Optional[Tensor]
            Sum of predicted reductions over the local solves.
        skip_rm_ids : set[int]
            ResidualModule ids handled here and therefore skippable in bucket assembly.
        g_cluster_pure : Optional[Tensor]
            A lightweight (core-only) gradient diagnostic accumulated from local blocks.
        """
        device = p_h.device
        dtype = p_h.dtype

        sweeps = int(getattr(self, "segment_cluster_sweeps", 1) or 1)
        rebuild_every = int(getattr(self, "segment_cluster_rebuild_every", 20) or 20)
        core_size = int(getattr(self, "segment_cluster_core_size", 8) or 8)
        halo_hops = int(getattr(self, "segment_cluster_halo_hops", 1) or 1)
        halo_topk = int(getattr(self, "segment_cluster_halo_topk", 12) or 12)
        graph_batches = int(getattr(self, "segment_cluster_graph_batches", 1) or 1)
        row_topk = int(getattr(self, "segment_cluster_row_topk", 8) or 8)
        row_tol = float(getattr(self, "segment_cluster_row_tol", 0.03) or 0.03)
        edge_topk = int(getattr(self, "segment_cluster_edge_topk", 24) or 24)
        edge_tol = float(getattr(self, "segment_cluster_edge_tol", 0.02) or 0.02)
        use_h = bool(getattr(self, "segment_cluster_use_h", False))

        pen_enable = bool(getattr(self, "segment_cluster_penalty_enable", True))
        mu0 = float(getattr(self, "segment_cluster_penalty_mu0", 0.0) or 0.0)
        mu_decay = float(getattr(self, "segment_cluster_penalty_mu_decay", 0.95) or 0.95)
        mu_min = float(getattr(self, "segment_cluster_penalty_mu_min", 0.0) or 0.0)
        pen_curv_diag = bool(getattr(self, "segment_cluster_penalty_curv_diag", True))
        do_log = bool(getattr(self, "segment_cluster_log", True))

        baseline_mode = str(getattr(self, "segment_cluster_baseline_mode", "incremental") or "incremental").lower()
        baseline_full = baseline_mode in ("full", "full_per_color", "recompute")
        baseline_cached_contrib = baseline_mode in (
            "incremental_cached_contrib",
            "cached_contrib",
            "cached",
            "cached_contributions",
        )

        # Per-optimizer cache of plans keyed by provider id.
        if not hasattr(self, "_segment_cluster_plans"):
            self._segment_cluster_plans = {}

        skip_rm_ids: set[int] = set()
        its_last: Optional[int] = None
        pred_sum: Optional[torch.Tensor] = None
        g_cluster_pure: Optional[torch.Tensor] = None
        summary = {
            "providers": 0,
            "segments": 0,
            "clusters": 0,
            "colors": 0,
            "edges": 0,
            "rebuilds": 0,
        }

        # Compute µ for this outer iteration.
        if mu0 <= 0.0:
            mu = 0.0
        else:
            try:
                mu = max(mu_min, mu0 * (mu_decay ** float(iteration)))
            except Exception:
                mu = max(mu_min, mu0)
        self.state["segment_cluster_mu"] = float(mu)

        for rm in self.residual_modules:
            providers = getattr(rm, "providers", None) or []
            if len(providers) != 1:
                continue
            pr = providers[0]
            if pr is None or not isinstance(pr, SegmentedAdaptor):
                continue

            # Prepare data batches once (on device) so cluster accumulation can reuse them.
            prepared_batches: List[tuple] = []
            if rm.dataloader is None or not getattr(pr, "uses_dataloader", True):
                prepared_batches = [(None, None, None)]
            else:
                it = rm.dataloader if max_batches is None else itertools.islice(rm.dataloader, max_batches)
                for batch in it:
                    prepared_batches.append(rm.get_data_batch(batch, device))
                if not prepared_batches:
                    # Empty dataloader: nothing to do.
                    continue

            # Active segments for this provider.
            seg_all_t = pr._active_segments().detach().to(device=device)
            seg_ids = [int(s) for s in seg_all_t.tolist()]
            if not seg_ids:
                continue
            summary["providers"] += 1
            summary["segments"] += int(len(seg_ids))

            # Build or reuse the overlap/cluster plan.
            plan_key = id(pr)
            plan: _SegmentClusterPlan | None = self._segment_cluster_plans.get(plan_key, None)
            need_rebuild = (
                plan is None
                or (rebuild_every > 0 and (iteration % rebuild_every) == 0)
                or (plan.seg_ids != seg_ids)
            )
            if need_rebuild:
                summary["rebuilds"] += 1
                # Estimate overlap graph from a few batches.
                nb = min(len(prepared_batches), max(1, graph_batches))
                caches: List[dict] = []
                try:
                    pr.pre_block(block={"segments": seg_all_t}, theta=None)
                except TypeError:
                    try:
                        pr.pre_block(block={"segments": seg_all_t})
                    except TypeError:
                        pr.pre_block(p_h, segments=seg_all_t)

                for i in range(nb):
                    cache_i = pr.build_cache(prepared_batches[i], segments=seg_all_t)
                    caches.append(cache_i)

                adjacency, diag, edge_index, edge_weight = _build_overlap_graph_from_caches(
                    caches,
                    seg_ids,
                    use_h=use_h,
                    row_topk=row_topk,
                    row_tol=row_tol,
                    edge_topk=edge_topk,
                    edge_tol=edge_tol,
                )
                core_clusters = _build_core_clusters(seg_ids, adjacency, diag, core_size)
                ext_clusters = _build_ext_clusters(
                    core_clusters,
                    adjacency,
                    halo_hops=halo_hops,
                    halo_topk=halo_topk,
                )
                color_groups = _color_clusters(core_clusters, adjacency)

                plan = _SegmentClusterPlan(
                    seg_ids=seg_ids,
                    core_clusters=core_clusters,
                    ext_clusters=ext_clusters,
                    color_groups=color_groups,
                    adjacency=adjacency,
                    diag=diag.detach().cpu(),
                    edge_index=edge_index.detach().cpu(),
                    edge_weight=edge_weight.detach().cpu(),
                    built_iter=int(iteration),
                )
                self._segment_cluster_plans[plan_key] = plan

                # Diagnostics
                self.state["segment_overlap_edge_index"] = plan.edge_index
                self.state["segment_overlap_edge_weight"] = plan.edge_weight
                self.state["segment_overlap_diag"] = plan.diag
                if do_log and bool(getattr(self, "verbose", False)):
                    msg = (
                        f"[LM][segcluster] rebuilt plan: S={len(seg_ids)} "
                        f"clusters={len(core_clusters)} colors={len(color_groups)} "
                        f"edges={int(plan.edge_weight.numel())} µ={mu:.3e}"
                    )
                    _print_lm_solve_once(f"segcluster_plan_{plan_key}", msg)

            if plan is None:
                continue
            summary["clusters"] += int(len(plan.core_clusters))
            summary["colors"] += int(len(plan.color_groups))
            summary["edges"] += int(plan.edge_weight.numel())

            base = pr.base_model
            Psm = int(getattr(base, "Psm", 0))
            Na = int(getattr(base, "Na", 0))
            Nb = int(getattr(base, "Nb", 0))
            Nc = int(getattr(base, "Nc", 0))
            NK = int(getattr(base, "NK", 0))
            if Psm <= 0:
                continue

            # Core-only gradient diagnostic accumulator
            if g_cluster_pure is None:
                g_cluster_pure = torch.zeros_like(p_h)

            baseline_f_total: Optional[List[torch.Tensor]] = None
            # Optional cache of per-color (core-union) contributions used by
            # baseline_mode == "incremental_cached_contrib".
            baseline_color_contrib: Optional[Dict[int, List[torch.Tensor]]] = None

            def _predict_segments(seg_t: torch.Tensor) -> List[torch.Tensor]:
                # Predict f for the given segment set over the prepared batches.
                try:
                    pr.pre_block(block={"segments": seg_t}, theta=None)
                except TypeError:
                    try:
                        pr.pre_block(block={"segments": seg_t})
                    except TypeError:
                        pr.pre_block(p_h, segments=seg_t)

                outs: List[torch.Tensor] = []
                for data in prepared_batches:
                    cache_p = pr.build_cache(data, segments=seg_t)
                    f_p = cache_p.get("f", None)
                    if f_p is None:
                        # fall back: compute forward
                        x0 = cache_p.get("x", None)
                        t0 = cache_p.get("t", None)
                        with torch.no_grad():
                            if t0 is not None and getattr(pr, "time_conditioned", False):
                                f_p = pr.model(x0, t0)
                            else:
                                try:
                                    f_p = pr.model(x0, y=cache_p.get("y", None))
                                except TypeError:
                                    f_p = pr.model(x0)
                    outs.append(f_p.detach())
                return outs

            # Precompute the union of core segments per color. Colors partition clusters,
            # and clusters partition segments (by construction), so these unions form a
            # disjoint partition of the active segments.
            color_core_union_ts: List[Optional[torch.Tensor]] = []
            for _cids in plan.color_groups:
                _core_union = sorted({int(s) for _cid in _cids for s in plan.core_clusters[_cid]})
                if _core_union:
                    color_core_union_ts.append(torch.tensor(_core_union, device=device, dtype=torch.long))
                else:
                    color_core_union_ts.append(None)

            # Baseline handling:
            #   - full_per_color: recompute f_total from all segments at each color (slow, robust).
            #   - incremental: compute f_total once, then update per color using f_core_old/f_core_new.
            #   - incremental_cached_contrib: compute baseline f_total as a sum of per-color
            #     (core-union) contributions, caching those contributions so we avoid the
            #     extra f_core_old evaluation inside each color.
            if not baseline_full:
                if baseline_cached_contrib:
                    baseline_color_contrib = {}
                    baseline_f_total = None
                    for _color, _seg_t in enumerate(color_core_union_ts):
                        if _seg_t is None:
                            continue
                        _f_c = _predict_segments(_seg_t)
                        baseline_color_contrib[_color] = _f_c
                        if baseline_f_total is None:
                            baseline_f_total = [t.clone() for t in _f_c]
                        else:
                            for _ib in range(len(baseline_f_total)):
                                baseline_f_total[_ib] = baseline_f_total[_ib] + _f_c[_ib]
                    if baseline_f_total is None:
                        # Degenerate fallback.
                        baseline_f_total = _predict_segments(seg_all_t)
                else:
                    baseline_f_total = _predict_segments(seg_all_t)

            # Run sweeps
            for _sweep in range(sweeps):
                for color, cids in enumerate(plan.color_groups):
                    # Baseline full prediction for frozen contribution (per batch).
                    if (baseline_f_total is None) or baseline_full:
                        baseline_f_total = _predict_segments(seg_all_t)

                    # If using cached baseline, precompute the (core-union) contribution for this color
                    # at the *current* parameters so we can update f_total cheaply after applying the
                    # color's core updates.
                    core_union_t: Optional[torch.Tensor] = color_core_union_ts[color] if color < len(color_core_union_ts) else None
                    f_core_old: Optional[List[torch.Tensor]] = None
                    if (not baseline_full) and (core_union_t is not None):
                        if baseline_cached_contrib:
                            # Use cached contribution for this color (avoids a pre-color eval).
                            if baseline_color_contrib is not None:
                                f_core_old = baseline_color_contrib.get(color, None)
                        else:
                            f_core_old = _predict_segments(core_union_t)
                    # Solve each cluster in this color (cores are disjoint)
                    _use_batch = (
                        bool(getattr(self, "segment_cluster_batch_solve", True))
                        and self.LM_strategy == "direct_solve"
                        and len(cids) > 1
                    )

                    if _use_batch:
                        # --- COLLECT phase (sequential: pre_block mutates state) ---
                        _collected: List[_ClusterCollected] = []
                        for cid in cids:
                            _info = self._collect_cluster_system(
                                cid, plan, pr, rm, base, p_h,
                                lam=lam, device=device, dtype=dtype,
                                Psm=Psm, Na=Na, Nb=Nb, Nc=Nc, NK=NK,
                                g_extra_full=g_extra_full,
                                damping_full=damping_full,
                                pen_enable=pen_enable, mu=mu, pen_curv_diag=pen_curv_diag,
                                prepared_batches=prepared_batches,
                                lam_LM=lam_LM,
                                baseline_f_total=baseline_f_total,
                            )
                            if _info is not None:
                                _collected.append(_info)

                        # --- BATCH SOLVE phase ---
                        if _collected:
                            self._batched_direct_solve(_collected, lam, device, dtype)

                        # --- SCATTER phase ---
                        for _info in _collected:
                            its_last, pred_sum = self._scatter_cluster_solutions(
                                _info, p_h, g_cluster_pure, pred_sum,
                            )
                        if not _collected:
                            its_last = 0

                    else:
                        # --- Existing sequential path (unchanged) ---
                        for cid in cids:
                            core = plan.core_clusters[cid]
                            ext = plan.ext_clusters[cid]
                            core_set = set(core)
                            ext_t = torch.tensor(ext, device=device, dtype=torch.long)

                            # Provider hook for this cluster
                            try:
                                pr.pre_block(block={"segments": ext_t}, theta=None)
                            except TypeError:
                                try:
                                    pr.pre_block(block={"segments": ext_t})
                                except TypeError:
                                    pr.pre_block(p_h, segments=ext_t)

                            # Build maps for this ext block.
                            _, _, _, _, amap, dmap = base.block_indices_for_segments(
                                int(ext_t.min().item()), int(ext_t.max().item()) + 1, segments=ext_t
                            )
                            linear_mask = pr._build_linear_mask_for_block(ext_t)

                            g_blk, ops_blk, sep_blk, amap_univ = rm.accumulate(
                                p_h,
                                device=device,
                                global_map=amap,
                                analytic_map=amap,
                                segments=ext_t,
                                dimension_map=dmap,
                                param_mask=None,
                                weight=float(getattr(rm, "weight", 1.0)),
                                max_batches=None,
                                owner=id(pr),
                                prefer_dense_diag=(self.LM_strategy in ("explicit", "direct_solve")),
                                lam_LM=lam_LM,
                                linear_mask=linear_mask,
                                data_prepared_batches=prepared_batches,
                                baseline_f_total_batches=baseline_f_total,
                            )
                            if g_blk is None:
                                continue

                            ny = int(g_blk.shape[0]) if g_blk.dim() > 1 else 1
                            P_loc = int(g_blk.shape[-1])

                            # Reshape analytic map to (ny, P_loc)
                            if amap_univ is None or (not torch.is_tensor(amap_univ)):
                                continue
                            if int(amap_univ.numel()) == P_loc:
                                amap2d = amap_univ.view(1, P_loc).expand(ny, P_loc).contiguous()
                            elif int(amap_univ.numel()) == ny * P_loc:
                                amap2d = amap_univ.view(ny, P_loc)
                            else:
                                raise RuntimeError(
                                    f"[segcluster] unexpected amap size {int(amap_univ.numel())} for ny={ny}, P={P_loc}"
                                )

                            # Full (pre-Schur) analytic map for this ext block (universal TSOP indices).
                            off = int(provider_offset.get(id(pr), 0))
                            P_full = int(len(ext) * Psm)
                            amap_full2d: Optional[torch.Tensor] = None
                            try:
                                amap_full_univ = (off + amap).long().contiguous()
                                if int(amap_full_univ.numel()) == ny * P_full:
                                    amap_full2d = amap_full_univ.view(ny, P_full)
                            except Exception:
                                amap_full2d = None

                            # Local core mask
                            is_core_seg = torch.tensor([int(s) in core_set for s in ext], device=device, dtype=torch.bool)
                            core_mask_full = is_core_seg.repeat_interleave(Psm)
                            core_mask = core_mask_full

                            # Schur keep-index handling
                            keep_idx: Optional[torch.Tensor] = None
                            if bool(getattr(self, "use_schur", False)) and isinstance(linear_mask, torch.Tensor) and linear_mask.numel():
                                lm = linear_mask
                                lm_row = None
                                if int(lm.numel()) == ny * P_full:
                                    lm2d = lm.view(ny, P_full)
                                    lm_row = lm2d[0]
                                elif int(lm.numel()) == P_full:
                                    lm_row = lm
                                if lm_row is not None:
                                    keep_mask = ~lm_row
                                    if bool(keep_mask.any()) and bool(lm_row.any()):
                                        keep_idx = torch.nonzero(keep_mask, as_tuple=True)[0]
                                        core_mask = core_mask_full.index_select(0, keep_idx)

                            if int(core_mask.numel()) != P_loc:
                                core_mask = torch.ones(P_loc, device=device, dtype=torch.bool)
                                keep_idx = None
                                amap_full2d = None

                            # Solve per output (separable) unless the provider reports coupled channels.
                            if not sep_blk or ny == 1:
                                A_loc = SumJTJ([op for sub in ops_blk for op in sub]) if isinstance(ops_blk, list) else SumJTJ([])
                                g_vec = g_blk[0] if g_blk.dim() > 1 else g_blk
                                amap_row = amap2d[0]
                                damping_local = None if damping_full is None else damping_full.index_select(0, amap_row)

                                if g_extra_full is not None:
                                    g_ext = g_extra_full.index_select(0, amap_row)
                                    ratio = getattr(self, "ext_rhs_budget_ratio", 0.5)
                                    if ratio is not None:
                                        gn = g_vec.norm() + self.vtiny
                                        en = g_ext.norm()
                                        if bool(torch.isfinite(en).item()) and en > 0:
                                            gamma = min(1.0, float(ratio) * float(gn) / float(en))
                                            g_ext = gamma * g_ext
                                    g_vec = g_vec + g_ext

                                if pen_enable and mu > 0.0 and amap_full2d is not None:
                                    theta_full = p_h.index_select(0, amap_full2d[0])
                                    g_pen, diag_add = self._segment_cluster_overlap_penalty_terms(
                                        theta_full, ext, core_set, plan.adjacency,
                                        Na=Na, Nb=Nb, Nc=Nc, NK=NK, Psm=Psm,
                                        mu=float(mu), curvature_diag=pen_curv_diag,
                                        keep_idx=keep_idx,
                                    )
                                    g_vec = g_vec + g_pen
                                    if diag_add is not None:
                                        A_loc = DiagAddedJTJ(A_loc, diag_add)

                                h, its, pred, _hfull = self._lm_linear_step_local(
                                    [A_loc], g_vec, P_loc, lam, x_prev=None,
                                    damping_multiplier=damping_local,
                                    tiny=self.tiny,
                                )
                                its_last = int(its)
                                if pred is not None:
                                    pred_sum = pred if pred_sum is None else (pred_sum + pred)

                                idx_core = torch.nonzero(core_mask, as_tuple=True)[0]
                                if idx_core.numel():
                                    p_h.index_add_(0, amap_row.index_select(0, idx_core), h.index_select(0, idx_core))
                                    g_cluster_pure.index_add_(0, amap_row.index_select(0, idx_core), g_vec.index_select(0, idx_core))

                            else:
                                for d in range(ny):
                                    amap_row = amap2d[d]
                                    g_vec = g_blk[d].clone()
                                    damping_local = None if damping_full is None else damping_full.index_select(0, amap_row)

                                    if g_extra_full is not None:
                                        g_ext = g_extra_full.index_select(0, amap_row)
                                        ratio = getattr(self, "ext_rhs_budget_ratio", 0.5)
                                        if ratio is not None:
                                            gn = g_vec.norm() + self.vtiny
                                            en = g_ext.norm()
                                            if bool(torch.isfinite(en).item()) and en > 0:
                                                gamma = min(1.0, float(ratio) * float(gn) / float(en))
                                                g_ext = gamma * g_ext
                                        g_vec = g_vec + g_ext

                                    A_loc = SumJTJ(ops_blk[d]) if isinstance(ops_blk, list) else SumJTJ([])

                                    if pen_enable and mu > 0.0 and amap_full2d is not None:
                                        theta_full = p_h.index_select(0, amap_full2d[d])
                                        g_pen, diag_add = self._segment_cluster_overlap_penalty_terms(
                                            theta_full, ext, core_set, plan.adjacency,
                                            Na=Na, Nb=Nb, Nc=Nc, NK=NK, Psm=Psm,
                                            mu=float(mu), curvature_diag=pen_curv_diag,
                                            keep_idx=keep_idx,
                                        )
                                        g_vec = g_vec + g_pen
                                        if diag_add is not None:
                                            A_loc = DiagAddedJTJ(A_loc, diag_add)

                                    h, its, pred, _hfull = self._lm_linear_step_local(
                                        [A_loc], g_vec, P_loc, lam, x_prev=None,
                                        damping_multiplier=damping_local,
                                        tiny=self.tiny,
                                    )
                                    its_last = int(its)
                                    if pred is not None:
                                        pred_sum = pred if pred_sum is None else (pred_sum + pred)

                                    idx_core = torch.nonzero(core_mask, as_tuple=True)[0]
                                    if idx_core.numel():
                                        p_h.index_add_(0, amap_row.index_select(0, idx_core), h.index_select(0, idx_core))
                                        g_cluster_pure.index_add_(0, amap_row.index_select(0, idx_core), g_blk[d].index_select(0, idx_core))

                    # end clusters in color

                    # After finishing this color group, make the updates visible to the next color.
                    self._copy_into_params(self.params, p_h)

                    # Incremental baseline update: refresh f_total for this color by only re-evaluating
                    # the segments that were *actually updated* (the union of cores in this color).
                    if (not baseline_full) and (core_union_t is not None) and (f_core_old is not None):
                        f_core_new = _predict_segments(core_union_t)
                        for _ib in range(len(baseline_f_total)):
                            baseline_f_total[_ib] = baseline_f_total[_ib] + (f_core_new[_ib] - f_core_old[_ib])
                        if baseline_cached_contrib and (baseline_color_contrib is not None):
                            baseline_color_contrib[color] = f_core_new

            # Completed this residual module
            skip_rm_ids.add(id(rm))

            # IMPORTANT: restore provider segment state to all active segments so that
            # subsequent global residual/validation evaluation uses the full model.
            #
            # In segcluster mode we call pr.pre_block(...) many times with ext-segment
            # subsets; SegmentedAdaptor defaults build_cache() to its internal _seg_arg
            # if segments are not explicitly passed, so leaving _seg_arg set to the last
            # cluster causes global chisq/val chisq and LM acceptance to be computed on
            # a *partial* model.
            try:
                pr.pre_block(block={"segments": seg_all_t}, theta=None)
            except TypeError:
                try:
                    pr.pre_block(block={"segments": seg_all_t})
                except TypeError:
                    pr.pre_block(p_h, segments=seg_all_t)

        self.state["segment_cluster_summary_last"] = {str(k): int(v) for k, v in summary.items()}
        return its_last, pred_sum, skip_rm_ids, g_cluster_pure

    def _segment_cluster_overlap_penalty_terms(
        self,
        theta_full: torch.Tensor,
        ext_segs: List[int],
        core_set: set[int],
        adjacency: Dict[int, List[Tuple[int, float]]],
        *,
        Na: int,
        Nb: int,
        Nc: int,
        NK: int,
        Psm: int,
        mu: float,
        curvature_diag: bool,
        keep_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Overlap penalty gradient + cheap diagonal curvature approximation.

        Penalizes dot-products between K-blocks of neighboring segments:
            Φ = (µ/2) Σ_{(s,t)} w_{st} (K_s · K_t)^2

        This helper computes the penalty in the *full* block-local per-output
        OSTP coordinate (length = Ns_ext * Psm), then (optionally) restricts the
        result to a Schur-kept subspace via `keep_idx`.

        We add the gradient contribution for *core* segments only, and (optionally)
        inject diag( µ w_{st} (K_t ⊙ K_t) ) into the JTJ side as a cheap curvature.
        """
        device = theta_full.device
        P_full = int(theta_full.numel())
        g_pen_full = torch.zeros(P_full, device=device, dtype=theta_full.dtype)
        diag_add_full = torch.zeros(P_full, device=device, dtype=theta_full.dtype) if curvature_diag else None

        if NK <= 0:
            return g_pen_full, diag_add_full
        k0 = Na + Nb + Nc
        if k0 < 0 or k0 + NK > Psm:
            return g_pen_full, diag_add_full

        pos = {int(s): i for i, s in enumerate(ext_segs)}

        for s in core_set:
            i = pos.get(int(s), None)
            if i is None:
                continue
            si0 = i * Psm + k0
            si1 = si0 + NK
            if si1 > P_full:
                continue
            ks = theta_full[si0:si1]
            nbrs = adjacency.get(int(s), [])
            if not nbrs:
                continue
            for t, w in nbrs:
                j = pos.get(int(t), None)
                if j is None:
                    continue
                tj0 = j * Psm + k0
                tj1 = tj0 + NK
                if tj1 > P_full:
                    continue
                kt = theta_full[tj0:tj1]

                dot = torch.sum(ks.conj() * kt) if (ks.is_complex() or kt.is_complex()) else torch.sum(ks * kt)
                dot_r = dot.real if hasattr(dot, "real") else dot
                ww = float(w)
                g_pen_full[si0:si1] = g_pen_full[si0:si1] + (mu * ww) * dot_r * kt
                if diag_add_full is not None:
                    diag_add_full[si0:si1] = diag_add_full[si0:si1] + (mu * ww) * (kt.abs() ** 2)

        if diag_add_full is not None:
            # Ensure real / non-negative for numerical stability
            if diag_add_full.is_complex():
                diag_add_full = diag_add_full.real
            diag_add_full = diag_add_full.clamp_min(0.0)

        # If a Schur-reduced coordinate is in use, restrict penalty terms to the
        # same kept index set. (No-op if keep_idx is None or selects everything.)
        if isinstance(keep_idx, torch.Tensor) and int(keep_idx.numel()) and int(keep_idx.numel()) < P_full:
            g_pen = g_pen_full.index_select(0, keep_idx)
            diag_add = diag_add_full.index_select(0, keep_idx) if diag_add_full is not None else None
            return g_pen, diag_add

        return g_pen_full, diag_add_full

    def _accum_gradient(
        self,
        modules: Sequence["ResidualsModule"],
        p_vec: torch.Tensor,
        *,
        max_batches: int | None = None,
    ) -> torch.Tensor:
        """Return g = Jᵀ r for *p_vec* without building JTJ."""
        g_full = torch.zeros_like(p_vec)
        if max_batches is None:
            max_batches = self.subsample_batches

        # identical scatter pattern to _blockwise_lm_update
        for rm in modules:
            for blk in rm.blocks():
                blk = as_block(blk, device=self.device)
                amap_in = blk.analytic_map
                if (not torch.is_tensor(amap_in)) or (amap_in.numel() == 0):
                    continue

                # Configure providers for this block (new or legacy hook)
                providers_list = getattr(rm, "providers", None) or (
                    [getattr(rm, "adaptor", None)] if hasattr(rm, "adaptor") else []
                )
                for pr in providers_list:
                    if pr is None or not hasattr(pr, "pre_block"):
                        continue
                    # Provider-local parameter slice for legacy adaptors
                    try:
                        off = provider_offset[id(pr)]
                        npr = pr.num_parameters()
                        p_slice = p_vec[off:off+npr]
                    except Exception:
                        p_slice = p_vec
                    seg = getattr(blk, "segments", None)
                    try:
                        pr.pre_block(block=blk, theta=None)    # new API
                    except TypeError:
                        try:
                            pr.pre_block(block=blk)            # some ignore theta
                        except TypeError:
                            try:
                                pr.pre_block(p_slice, segments=seg) if seg is not None else pr.pre_block(p_slice)
                            except TypeError:
                                getattr(pr, "pre_block_hook", lambda *_: None)(p_slice)

                g_blk, _, _, amap_out = rm.accumulate(
                    p_vec,
                    self.device,
                    weight=blk.weight,
                    analytic_map=amap_in,
                    global_map=blk.global_map,
                    segments=blk.segments,
                    dimension_map=blk.dimension_map,
                    param_mask=blk.param_mask,
                    max_batches=max_batches,
                    owner=getattr(blk, "owner", None),
                    need_ops=False,
                )
                if g_blk is None:
                    continue
                if amap_out is None:
                    raise RuntimeError("ResidualsModule.accumulate returned no analytic_map for gradient scatter.")

                if g_blk.dim() == 1:
                    g_blk = g_blk.unsqueeze(0)
                ny, P_loc = int(g_blk.shape[0]), int(g_blk.shape[1])
                amap_out = amap_out.to(device=g_full.device, dtype=torch.long).contiguous()

                # Support both per-output shared map (P_loc) and stacked maps (ny*P_loc).
                amap_len = int(amap_out.numel())
                if amap_len == P_loc:
                    g_full.index_add_(0, amap_out, g_blk.sum(dim=0))
                elif amap_len == ny * P_loc:
                    amap2d = amap_out.view(ny, P_loc)
                    for d in range(ny):
                        g_full.index_add_(0, amap2d[d], g_blk[d])
                else:
                    raise RuntimeError(
                        f"analytic_map length {amap_len} incompatible with gradient shape {tuple(g_blk.shape)}"
                    )

        # Keep objective/gradient fidelity aligned in distributed mode:
        # compute_total_loss uses all-reduce(sum), so do the same for J^T r.
        dist_active = False
        checker = getattr(self, "_distributed_reduce_enabled", None)
        if callable(checker):
            try:
                dist_active = bool(checker())
            except Exception:
                dist_active = False
        else:
            try:
                dist_active = bool(torch.distributed.is_available() and torch.distributed.is_initialized())
            except Exception:
                dist_active = False
        if dist_active:
            torch.distributed.all_reduce(g_full, op=torch.distributed.ReduceOp.SUM)

        return g_full

    def _maybe_split_block(self, blk):
        """
        If enforce_separable is on and the block mixes parameters from
        different separable groups, split it into several blocks that each
        contain parameters with the same output support.
        """
        if self._separable_groups is None:
            yield blk
            return

        amap = blk.get("analytic_map", None)  # may be None in new providers
        if (amap is None) or (not torch.is_tensor(amap)) or (amap.numel() == 0):
            yield blk
            return

        # invert : param idx -> output support key
        key_of = {}
        for outs, idxs in self._separable_groups.items():
            for p in idxs:
                key_of[p] = outs

        # partition amap
        buckets = defaultdict(list)
        # Parameters not seen during probing are sent to the "unknown" bucket and not split.
        default_key = frozenset({"_unknown_"})
        for p in amap.tolist():
            buckets[key_of.get(p, default_key)].append(p)

        for outs, idxs in buckets.items():
            new_blk = blk.copy()
            sub_idx = torch.tensor(sorted(idxs), device=amap.device)
            mask = torch.isin(amap, sub_idx)
            new_blk["param_mask"]   = mask            # remember the subset
            # keep the full maps so gradient lengths still agree
            new_blk["analytic_map"] = amap
            new_blk["global_map"]   = blk["global_map"]
            new_blk["dimension_map"]= blk["dimension_map"]
            yield new_blk
    # endregion Block assembly & accumulation
