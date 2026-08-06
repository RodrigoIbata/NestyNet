# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Candidate certification, coarse spaces, Ritz fallback, and balancing for SPLA."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Mapping, Optional, Sequence

import torch

from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock
from nestynet.optimizer.predictive_lm.spla_spectral import (
    block_metric_from_parameter_blocks,
    certify_coarse_candidates,
    select_budgeted_modes,
)
from nestynet.optimizer.predictive_lm.spla_types import (
    CoarseSpace,
    SPLACandidateSpace,
    _HardSchurBasePilot,
    _SPLAProjectedSalvage,
)
from nestynet.utils.dtype_utils import safe_finfo

Tensor = torch.Tensor


class _SPLACoarseMixin:
    """Private implementation mixin for SPLA coarse-space control."""

    def _spla_truncate_coarse_space(self, coarse: Optional[CoarseSpace], rank_cap: int) -> Optional[CoarseSpace]:
        if coarse is None or not torch.is_tensor(coarse.Z) or coarse.Z.numel() == 0:
            return None
        cap = max(0, int(rank_cap))
        rank = int(coarse.Z.shape[1])
        if cap <= 0:
            return None
        if rank <= cap:
            return coarse
        if torch.is_tensor(coarse.theta) and int(coarse.theta.numel()) == rank:
            theta = coarse.theta.real
            score = torch.abs(torch.log(theta.clamp_min(self.tiny)))
            order = torch.argsort(score, descending=True)[:cap]
            theta_keep = coarse.theta.index_select(0, order).contiguous()
        else:
            order = torch.arange(cap, device=coarse.Z.device, dtype=torch.long)
            theta_keep = None
        metadata = dict(coarse.metadata or {})
        metadata["truncated_from_rank"] = int(rank)
        metadata["rank_cap"] = int(cap)
        return CoarseSpace(
            Z=coarse.Z.index_select(1, order).contiguous(),
            AZ=coarse.AZ.index_select(1, order).contiguous(),
            theta=theta_keep,
            source=coarse.source,
            metadata=metadata,
        )

    def _spla_append_coarse_spaces(
        self,
        spaces: list[Optional[CoarseSpace]],
        *,
        rank_cap: Optional[int] = None,
        source: str = "combined",
    ) -> Optional[CoarseSpace]:
        valid = [
            c for c in spaces
            if isinstance(c, CoarseSpace)
            and torch.is_tensor(c.Z)
            and torch.is_tensor(c.AZ)
            and c.Z.dim() == 2
            and c.AZ.shape == c.Z.shape
            and c.Z.numel() > 0
        ]
        if not valid:
            return None
        if len(valid) == 1:
            coarse = valid[0]
        else:
            Z = torch.cat([c.Z for c in valid], dim=1).contiguous()
            AZ = torch.cat([c.AZ for c in valid], dim=1).contiguous()
            if all(torch.is_tensor(c.theta) and int(c.theta.numel()) == int(c.Z.shape[1]) for c in valid):
                theta = torch.cat([c.theta for c in valid], dim=0).contiguous()
            else:
                theta = None
            coarse = CoarseSpace(
                Z=Z,
                AZ=AZ,
                theta=theta,
                source=source,
                metadata={
                    "component_sources": tuple(str(c.source) for c in valid),
                    "component_ranks": tuple(int(c.Z.shape[1]) for c in valid),
                },
            )
        if rank_cap is not None:
            return self._spla_truncate_coarse_space(coarse, int(rank_cap))
        return coarse

    def _spla_metric_from_parameter_blocks_with_diag_fallback(
        self,
        b: Tensor,
        parameter_blocks,
        *,
        reason_key: str,
        source: str,
        exact_for_active_preconditioner: bool = True,
    ) -> Optional[object]:
        if not parameter_blocks:
            self.state[reason_key] = f"{source}_unavailable"
            return None
        try:
            blocks = []
            seen = torch.zeros(int(b.numel()), device=b.device, dtype=torch.bool)
            for block in tuple(parameter_blocks or ()):
                idx = block.indices.to(device=b.device, dtype=torch.long).reshape(-1)
                if int(idx.numel()) == 0:
                    continue
                if bool((idx < 0).any().item()) or bool((idx >= int(b.numel())).any().item()):
                    self.state[reason_key] = f"{source}:block_index_out_of_range"
                    return None
                if bool(seen.index_select(0, idx).any().item()):
                    self.state[reason_key] = f"{source}:overlapping_blocks"
                    return None
                seen.index_fill_(0, idx, True)
                blocks.append(block)
            missing = torch.nonzero(~seen, as_tuple=False).flatten()
            if int(missing.numel()) > 0:
                diag = self.state.get("_spla_diag_base", None)
                if torch.is_tensor(diag) and int(diag.numel()) == int(b.numel()):
                    diag_use = diag.to(device=b.device, dtype=b.dtype).real.clamp_min(self.tiny).to(dtype=b.dtype)
                else:
                    diag_use = torch.ones(int(b.numel()), device=b.device, dtype=b.dtype)
                for j in missing.tolist():
                    H = diag_use[int(j)].reshape(1, 1)
                    blocks.append(
                        SPLAParameterBlock(
                            indices=torch.tensor([int(j)], device=b.device, dtype=torch.long),
                            identity=("diag_fallback", int(j)),
                            metadata={"kind": "diag_fallback", "source": str(source)},
                            normal=H,
                            chol=torch.linalg.cholesky(H),
                        )
                    )
            return block_metric_from_parameter_blocks(
                blocks,
                n=int(b.numel()),
                dtype=b.dtype,
                device=b.device,
                source=str(source),
                exact_for_active_preconditioner=bool(exact_for_active_preconditioner),
            )
        except Exception as exc:
            self.state[reason_key] = f"{source}:{exc}"
            return None

    def _spla_exact_block_metric(self, b: Tensor, *, reason_key: str) -> Optional[object]:
        parameter_blocks = self.state.get("_spla_segment_parameter_blocks", None)
        if not (bool(self.state.get("spla_segment_block_exact", False)) and parameter_blocks):
            self.state[reason_key] = "exact_block_metric_unavailable"
            return None
        return self._spla_metric_from_parameter_blocks_with_diag_fallback(
            b,
            parameter_blocks,
            reason_key=reason_key,
            source="exact_block_metric",
            exact_for_active_preconditioner=True,
        )

    def _spla_sampled_segment_block_metric(self, b: Tensor, *, reason_key: str) -> Optional[object]:
        parameter_blocks = self.state.get("_spla_segment_parameter_blocks", None)
        if not parameter_blocks:
            self.state[reason_key] = "sampled_segment_block_metric_unavailable"
            return None
        return self._spla_metric_from_parameter_blocks_with_diag_fallback(
            b,
            parameter_blocks,
            reason_key=reason_key,
            source="sampled_segment_block_metric",
            exact_for_active_preconditioner=True,
        )

    def _spla_component_block_metric(self, b: Tensor, *, reason_key: str) -> Optional[object]:
        parameter_blocks = self.state.get("_spla_component_parameter_blocks", None)
        if not parameter_blocks:
            self.state[reason_key] = "component_block_metric_unavailable"
            return None
        return self._spla_metric_from_parameter_blocks_with_diag_fallback(
            b,
            parameter_blocks,
            reason_key=reason_key,
            source="component_block_metric",
            exact_for_active_preconditioner=True,
        )

    def _spla_active_base_kind(self) -> str:
        state = getattr(self, "state", {}) if isinstance(getattr(self, "state", None), dict) else {}
        base = str(state.get("spla_base", getattr(self, "spla_base", "auto")) or "auto").lower()
        diag_source = str(state.get("spla_diag_source", "") or "").lower()
        if base in {"segment_block", "segmented_block", "block_jacobi"}:
            return "exact_segment_block" if bool(state.get("spla_segment_block_exact", False)) else "sampled_segment_block"
        if base in {"component_block", "mixture_component", "mixture_block"}:
            return "component_block"
        if base in {"jacobi", "diagonal", "diag"}:
            return "diagonal"
        if base == "caller":
            return "caller"
        if diag_source in {"assembled", "caller"}:
            return "diagonal"
        if bool(state.get("spla_segment_block_exact", False)):
            return "exact_segment_block"
        return base

    def _spla_record_active_base_kind(self) -> str:
        kind = self._spla_active_base_kind()
        self.state["spla_active_base_kind"] = kind
        return kind

    def _spla_diagonal_block_metric(self, b: Tensor, *, reason_key: str) -> Optional[object]:
        diag = self.state.get("_spla_diag_base", None)
        if not (torch.is_tensor(diag) and int(diag.numel()) == int(b.numel())):
            self.state[reason_key] = "diagonal_metric_unavailable"
            return None
        try:
            diag_use = diag.to(device=b.device, dtype=b.dtype).real.clamp_min(self.tiny).to(dtype=b.dtype)
            blocks = []
            for i in range(int(b.numel())):
                H = diag_use[i].reshape(1, 1)
                blocks.append(
                    SPLAParameterBlock(
                        indices=torch.tensor([i], device=b.device, dtype=torch.long),
                        identity=("diag", i),
                        metadata={"kind": "diagonal_base_metric"},
                        normal=H,
                        chol=torch.linalg.cholesky(H),
                    )
                )
            return block_metric_from_parameter_blocks(
                blocks,
                n=int(b.numel()),
                dtype=b.dtype,
                device=b.device,
                source="diagonal_base_metric",
                exact_for_active_preconditioner=True,
            )
        except Exception as exc:
            self.state[reason_key] = f"diagonal_metric:{exc}"
            return None

    def _spla_active_certification_metric(
        self,
        b: Tensor,
        *,
        reason_key: str,
        allow_diagonal: bool = True,
    ) -> tuple[Optional[object], str, str]:
        """Return the metric matching the active base-preconditioner granularity."""

        base_kind = self._spla_record_active_base_kind()
        if base_kind == "exact_segment_block":
            metric = self._spla_exact_block_metric(b, reason_key=reason_key)
            if metric is not None:
                self.state["spla_active_metric_source"] = str(getattr(metric, "B_source", "exact_block_metric"))
                self.state["spla_active_metric_exact_for_active_preconditioner"] = bool(
                    getattr(metric, "B_is_exact_for_active_preconditioner", True)
                )
            return metric, "exact_block_metric", base_kind
        if base_kind == "sampled_segment_block":
            metric = self._spla_sampled_segment_block_metric(b, reason_key=reason_key)
            if metric is not None:
                self.state["spla_active_metric_source"] = str(getattr(metric, "B_source", "sampled_segment_block_metric"))
                self.state["spla_active_metric_exact_for_active_preconditioner"] = bool(
                    getattr(metric, "B_is_exact_for_active_preconditioner", True)
                )
                return metric, str(getattr(metric, "B_source", "sampled_segment_block_metric")), base_kind
        if base_kind == "component_block":
            metric = self._spla_component_block_metric(b, reason_key=reason_key)
            if metric is not None:
                self.state["spla_active_metric_source"] = str(getattr(metric, "B_source", "component_block_metric"))
                self.state["spla_active_metric_exact_for_active_preconditioner"] = bool(
                    getattr(metric, "B_is_exact_for_active_preconditioner", True)
                )
                return metric, str(getattr(metric, "B_source", "component_block_metric")), base_kind
        if base_kind == "diagonal" and allow_diagonal:
            metric = self._spla_diagonal_block_metric(b, reason_key=reason_key)
            if metric is not None:
                self.state["spla_active_metric_source"] = str(getattr(metric, "B_source", "diagonal_base_metric"))
                self.state["spla_active_metric_exact_for_active_preconditioner"] = bool(
                    getattr(metric, "B_is_exact_for_active_preconditioner", True)
                )
            return metric, "diagonal_base_metric", base_kind
        if bool(self.state.get("spla_segment_block_exact", False)):
            metric = self._spla_exact_block_metric(b, reason_key=reason_key)
            if metric is not None:
                self.state["spla_active_metric_source"] = str(getattr(metric, "B_source", "exact_block_metric"))
                self.state["spla_active_metric_exact_for_active_preconditioner"] = bool(
                    getattr(metric, "B_is_exact_for_active_preconditioner", True)
                )
                return metric, "exact_block_metric", base_kind
        self.state[reason_key] = f"active_base_metric_unavailable:{base_kind}"
        self.state["spla_active_metric_source"] = "unavailable"
        self.state["spla_active_metric_exact_for_active_preconditioner"] = False
        return None, "unavailable", base_kind

    def _spla_selection_to_coarse_space(
        self,
        selected,
        *,
        b: Tensor,
        source: str,
        metadata: Optional[dict[str, object]] = None,
        unavailable_key: str,
    ) -> Optional[CoarseSpace]:
        if selected.selected_rank <= 0:
            self.state[unavailable_key] = "no_projected_modes_admitted"
            return None
        Z = selected.selected_basis
        AZ = selected.selected_A_basis
        if Z is None or AZ is None:
            self.state[unavailable_key] = "selected_basis_empty"
            return None
        theta = torch.tensor([m.theta for m in selected.selected_modes], dtype=b.dtype, device=b.device)
        self.state[unavailable_key] = None
        return CoarseSpace(
            Z=torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            AZ=torch.nan_to_num(AZ, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            theta=theta,
            source=str(source),
            metadata=dict(
                metadata or {},
                selected_rank=int(selected.selected_rank),
                projected_generation_token=self._spla_projected_generation_token_for(
                    int(b.numel()),
                    device=b.device,
                    dtype=b.dtype,
                ),
            ),
        )

    def _spla_certify_candidate_matrix(
        self,
        A_mv,
        b: Tensor,
        Z0: Tensor,
        *,
        candidate_metadata: list[dict[str, object]],
        rank_cap: int,
        source: str,
        state_prefix: str,
        unavailable_key: str,
        B_metric=None,
        metric_source: Optional[str] = None,
    ) -> Optional[CoarseSpace]:
        if not torch.is_tensor(Z0) or Z0.dim() != 2 or Z0.numel() == 0:
            self.state[unavailable_key] = "empty_candidate_matrix"
            return None
        if B_metric is None:
            B_metric, metric_source, _base_kind = self._spla_active_certification_metric(
                b,
                reason_key=unavailable_key,
            )
        else:
            metric_source = str(metric_source or "exact_block_metric")
        if B_metric is None:
            return None
        def A_cert(V):
            return self._spla_A_lambda_matmat_cached(
                A_mv,
                V,
                source=str(source),
                state_prefix=str(state_prefix),
            )

        try:
            with self._spla_timed("spla_projected_certification_ms"):
                certified = certify_coarse_candidates(
                    A_cert,
                    B_metric,
                    Z0.to(device=b.device, dtype=b.dtype),
                    theta_low=float(getattr(self, "spla_projected_theta_low", 0.5) or 0.5),
                    theta_high=float(getattr(self, "spla_projected_theta_high", 2.0) or 2.0),
                    residual_tol=float(getattr(self, "spla_projected_residual_tol", 1e-6) or 1e-6),
                    rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                    candidate_metadata=candidate_metadata,
                )
                selected = select_budgeted_modes(
                    certified,
                    rank_cap=max(0, int(rank_cap)),
                    strategy=str(getattr(self, "spla_coarse_selection", "predicted_time") or "predicted_time"),
                )
        except Exception as exc:
            self.state[unavailable_key] = f"projected_certification:{exc}"
            return None

        diag = dict(selected.diagnostics)
        self.state[f"{state_prefix}_metric_source"] = str(metric_source or "unknown_metric")
        self.state[f"{state_prefix}_metric_B_source"] = str(getattr(B_metric, "B_source", metric_source or "unknown_metric"))
        self.state[f"{state_prefix}_metric_exact_for_active_preconditioner"] = bool(
            getattr(B_metric, "B_is_exact_for_active_preconditioner", True)
        )
        self.state[f"{state_prefix}_base_kind"] = self._spla_active_base_kind()
        self.state[f"{state_prefix}_candidate_rank"] = int(diag.get("candidate_rank", 0) or 0)
        self.state[f"{state_prefix}_rank_after_B"] = int(diag.get("rank_after_B", 0) or 0)
        self.state[f"{state_prefix}_admitted_rank"] = int(diag.get("admitted_rank", 0) or 0)
        self.state[f"{state_prefix}_interval_certified_rank"] = int(diag.get("interval_certified_rank", 0) or 0)
        self.state[f"{state_prefix}_residual_hygiene_large_count"] = int(diag.get("residual_hygiene_large_count", 0) or 0)
        self.state[f"{state_prefix}_admitted_residual_hygiene_large_count"] = int(
            diag.get("admitted_residual_hygiene_large_count", 0) or 0
        )
        self.state[f"{state_prefix}_selected_rank"] = int(diag.get("selected_rank", selected.selected_rank) or 0)
        self.state[f"{state_prefix}_lower_rank"] = int(diag.get("lower_rank", 0) or 0)
        self.state[f"{state_prefix}_upper_rank"] = int(diag.get("upper_rank", 0) or 0)
        if str(state_prefix) == "spla_joint_projected":
            self.state["spla_num_interval_certified_low"] = int(diag.get("lower_rank", 0) or 0)
            self.state["spla_num_interval_certified_high"] = int(diag.get("upper_rank", 0) or 0)
        self.state[f"{state_prefix}_theta_min"] = diag.get("theta_min", None)
        self.state[f"{state_prefix}_theta_max"] = diag.get("theta_max", None)
        self.state[f"{state_prefix}_residual_max"] = diag.get("residual_max", None)
        self.state[f"{state_prefix}_rejection_counts"] = dict(selected.rejection_counts)
        coarse = self._spla_selection_to_coarse_space(
            selected,
            b=b,
            source=source,
            metadata={
                "certified": True,
                "certification_source": source,
                "rejection_counts": dict(selected.rejection_counts),
                "diagnostics": diag,
            },
            unavailable_key=unavailable_key,
        )
        if coarse is not None:
            source_counts: dict[str, int] = {}
            for mode in selected.selected_modes:
                key = self._spla_normalize_proposal_source(getattr(mode, "source_kind", "projected") or "projected")
                source_counts[key] = source_counts.get(key, 0) + 1
            self.state[f"{state_prefix}_selected_source_counts"] = source_counts
        return coarse

    def _spla_normalize_proposal_source(self, source: object) -> str:
        raw = str(source or "projected")
        key = raw.lower()
        if key in {"current_pilot", "current_pilot_candidate", "pilot_candidate"}:
            return "pilot"
        if key in {
            "collision_candidate",
            "hard_schur_collision_candidate",
            "lower_coincident_softplus",
            "upper_coincident_softplus",
            "opposed_softplus",
            "mirror_opposed",
        }:
            return "collision"
        if "coincident" in key or "opposed" in key or "mirror" in key:
            return "collision"
        if key in {"recycled_candidate"}:
            return "recycled"
        return raw

    def _spla_proposal_source_from_metadata(self, md: Mapping[str, object] | None, default: object) -> str:
        data = dict(md or {})
        raw = data.get("source_kind", data.get("source", default))
        if str(raw or "").lower() == "recycled_candidate" and data.get("recycle_source", None) is not None:
            raw = data.get("recycle_source")
        return self._spla_normalize_proposal_source(raw)

    def _spla_source_count_delta(
        self,
        raw: Mapping[str, int],
        retained: Mapping[str, int],
    ) -> dict[str, int]:
        keys = set(str(k) for k in raw.keys()) | set(str(k) for k in retained.keys())
        out: dict[str, int] = {}
        for key in sorted(keys):
            out[key] = max(0, int(raw.get(key, 0) or 0) - int(retained.get(key, 0) or 0))
        return out

    def _spla_prefilter_candidate_union(
        self,
        B_metric,
        Z0: Tensor,
        metadata: list[dict[str, object]],
        *,
        rank_tol: float,
        state_prefix: str,
    ) -> tuple[Tensor, list[dict[str, object]]]:
        """Rank-reveal a raw candidate union before expensive full-A products."""

        raw_rank = int(Z0.shape[1]) if torch.is_tensor(Z0) and Z0.dim() == 2 else 0
        self.state[f"{state_prefix}_candidate_rank_raw"] = int(raw_rank)
        self.state[f"{state_prefix}_candidate_rank_prefiltered"] = 0
        self.state[f"{state_prefix}_candidate_rank_prefilter_pruned"] = 0
        self.state[f"{state_prefix}_prefilter_source_counts"] = {}
        raw_source_counts: dict[str, int] = {}
        for md in metadata or []:
            source = self._spla_proposal_source_from_metadata(md, "projected")
            raw_source_counts[source] = raw_source_counts.get(source, 0) + 1
        self.state[f"{state_prefix}_prefilter_raw_source_counts"] = dict(raw_source_counts)
        self.state[f"{state_prefix}_prefilter_dropped_source_counts"] = {}
        if raw_rank <= 0:
            return Z0, metadata
        Z = torch.nan_to_num(Z0.to(device=B_metric.device, dtype=B_metric.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        finite = torch.isfinite(Z).all(dim=0)
        norms = torch.linalg.vector_norm(Z, dim=0)
        keep0 = torch.nonzero(finite & (norms > 0.0), as_tuple=False).flatten()
        if int(keep0.numel()) == 0:
            self.state[f"{state_prefix}_candidate_rank_prefilter_pruned"] = int(raw_rank)
            self.state[f"{state_prefix}_prefilter_dropped_source_counts"] = dict(raw_source_counts)
            return Z.new_zeros((int(Z.shape[0]), 0)), []
        Z = Z.index_select(1, keep0)
        meta0 = [dict(metadata[int(i)]) for i in keep0.tolist()]
        try:
            BZ = B_metric.matvec(Z)
            KB = 0.5 * (Z.mH @ BZ + BZ.mH @ Z)
            evals, V = torch.linalg.eigh(KB)
        except Exception as exc:
            self.state[f"{state_prefix}_prefilter_reason"] = f"b_rank_reveal_failed:{type(exc).__name__}"
            self.state[f"{state_prefix}_candidate_rank_prefiltered"] = int(Z.shape[1])
            return Z, meta0
        emax = float(evals.real.max().clamp_min(0.0).item()) if int(evals.numel()) else 0.0
        tol = max(0.0, float(rank_tol) * emax)
        keep = torch.nonzero(evals.real > tol, as_tuple=False).flatten()
        if int(keep.numel()) == 0:
            self.state[f"{state_prefix}_prefilter_reason"] = "all_rank_dependent"
            self.state[f"{state_prefix}_candidate_rank_prefilter_pruned"] = int(raw_rank)
            self.state[f"{state_prefix}_prefilter_dropped_source_counts"] = dict(raw_source_counts)
            return Z.new_zeros((int(Z.shape[0]), 0)), []
        evals_k = evals.index_select(0, keep).real
        V_k = V.index_select(1, keep)
        coeff = V_k * evals_k.rsqrt().to(dtype=Z.dtype).reshape(1, -1)
        Zhat = Z @ coeff
        out_meta: list[dict[str, object]] = []
        source_counts: dict[str, int] = {}
        for j in range(int(coeff.shape[1])):
            src_col = int(torch.argmax(coeff[:, j].abs()).item()) if int(coeff.shape[0]) else 0
            md = dict(meta0[src_col] if src_col < len(meta0) else {})
            md["joint_prefilter"] = True
            md["joint_prefilter_source_col"] = int(src_col)
            md["joint_prefilter_eigenvalue"] = float(evals_k[j].real.item())
            source = self._spla_proposal_source_from_metadata(md, "projected")
            source_counts[source] = source_counts.get(source, 0) + 1
            out_meta.append(md)
        pruned = int(raw_rank - Zhat.shape[1])
        self.state[f"{state_prefix}_candidate_rank_prefiltered"] = int(Zhat.shape[1])
        self.state[f"{state_prefix}_candidate_rank_prefilter_pruned"] = int(pruned)
        self.state[f"{state_prefix}_rank_dependent_prefiltered"] = int(pruned)
        self.state[f"{state_prefix}_prefilter_source_counts"] = source_counts
        self.state[f"{state_prefix}_prefilter_dropped_source_counts"] = self._spla_source_count_delta(
            raw_source_counts,
            source_counts,
        )
        self.state[f"{state_prefix}_prefilter_reason"] = None
        return Zhat.contiguous(), out_meta

    def _spla_joint_certify_coarse_candidates(
        self,
        A_mv,
        b: Tensor,
        spaces: list[Optional[object]],
        *,
        rank_cap: int,
        source: str,
        B_metric=None,
        metric_source: Optional[str] = None,
    ) -> Optional[CoarseSpace]:
        source_hygiene_counts, component_hygiene_counts = self._spla_candidate_source_column_counts(spaces)
        self.state["spla_proposal_source_hygiene_cols_by_source"] = dict(source_hygiene_counts)
        self.state["spla_proposal_component_hygiene_cols_by_source"] = dict(component_hygiene_counts)
        self.state["spla_proposal_raw_cols_by_source"] = dict(source_hygiene_counts)
        self.state["spla_proposal_hygiene_cols"] = int(sum(source_hygiene_counts.values()))
        self.state["spla_proposal_global_rank_cap"] = int(rank_cap)
        self.state["spla_proposal_retained_rank"] = 0
        self.state["spla_proposal_retained_rank_by_source"] = {}
        self.state["spla_proposal_dropped_rank_by_source"] = dict(source_hygiene_counts)
        self.state["spla_proposal_joint_rank"] = 0
        self.state["spla_thinness_score"] = 0.0
        cols: list[Tensor] = []
        metadata: list[dict[str, object]] = []
        component_sources: list[str] = []
        component_ranks: list[int] = []
        for coarse in spaces:
            if isinstance(coarse, SPLACandidateSpace):
                Z_raw = coarse.Z
                coarse_source = str(coarse.source)
                md = dict(coarse.metadata or {})
                col_md = tuple(dict(m) for m in (coarse.column_metadata or ()))
            elif isinstance(coarse, CoarseSpace):
                Z_raw = coarse.Z
                coarse_source = str(coarse.source)
                md = dict(coarse.metadata or {})
                col_md = ()
            else:
                continue
            if not torch.is_tensor(Z_raw):
                continue
            if Z_raw.dim() != 2 or Z_raw.numel() == 0 or int(Z_raw.shape[0]) != int(b.numel()):
                continue
            Z = torch.nan_to_num(Z_raw.to(device=b.device, dtype=b.dtype), nan=0.0, posinf=0.0, neginf=0.0)
            cols.append(Z)
            rank = int(Z.shape[1])
            component_sources.append(coarse_source)
            component_ranks.append(rank)
            for j in range(rank):
                per_col = dict(col_md[j]) if j < len(col_md) else {}
                metadata.append(
                    {
                        "source_kind": str(per_col.get("source_kind", coarse_source)),
                        "source": str(per_col.get("source", coarse_source)),
                        "component_source": coarse_source,
                        "component_col": int(j),
                        **md,
                        **per_col,
                    }
                )
        self.state["spla_joint_candidate_components"] = tuple(component_sources)
        self.state["spla_joint_candidate_component_ranks"] = tuple(component_ranks)
        if not cols:
            self.state["spla_joint_certification_unavailable_reason"] = "empty_candidate_union"
            return None
        Z0 = torch.cat(cols, dim=1).contiguous()
        self.state["spla_proposal_union_raw_rank"] = int(Z0.shape[1])
        if B_metric is None:
            B_metric, metric_source, _base_kind = self._spla_active_certification_metric(
                b,
                reason_key="spla_joint_certification_unavailable_reason",
            )
        else:
            metric_source = str(metric_source or "exact_block_metric")
        if B_metric is None:
            return None
        Z0, metadata = self._spla_prefilter_candidate_union(
            B_metric,
            Z0,
            metadata,
            rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
            state_prefix="spla_joint_projected",
        )
        self.state["spla_proposal_joint_rank_after_B"] = int(Z0.shape[1]) if torch.is_tensor(Z0) and Z0.dim() == 2 else 0
        self.state["spla_proposal_joint_rank"] = int(self.state["spla_proposal_joint_rank_after_B"])
        self.state["spla_proposal_rank_pruned_by_B"] = int(
            self.state.get("spla_joint_projected_candidate_rank_prefilter_pruned", 0) or 0
        )
        self.state["spla_proposal_rank_pruned_by_B_by_source"] = dict(
            self.state.get("spla_joint_projected_prefilter_dropped_source_counts", {}) or {}
        )
        self.state["spla_thinness_score"] = float(
            int(self.state.get("spla_proposal_joint_rank_after_B", 0) or 0) / max(1, int(b.numel()))
        )
        if not torch.is_tensor(Z0) or Z0.dim() != 2 or Z0.numel() == 0:
            self.state["spla_joint_certification_unavailable_reason"] = "empty_after_joint_prefilter"
            return None
        coarse = self._spla_certify_candidate_matrix(
            A_mv,
            b,
            Z0,
            candidate_metadata=metadata,
            rank_cap=int(rank_cap),
            source=source,
            state_prefix="spla_joint_projected",
            unavailable_key="spla_joint_certification_unavailable_reason",
            B_metric=B_metric,
            metric_source=metric_source,
        )
        if coarse is None:
            return None
        self.state["spla_proposal_retained_rank"] = int(coarse.Z.shape[1])
        self.state["spla_proposal_retained_rank_by_source"] = dict(
            self.state.get("spla_joint_projected_selected_source_counts", {}) or {}
        )
        self.state["spla_proposal_dropped_rank_by_source"] = self._spla_source_count_delta(
            self.state.get("spla_proposal_raw_cols_by_source", {}) or {},
            self.state.get("spla_proposal_retained_rank_by_source", {}) or {},
        )
        self.state["spla_thinness_score"] = float(int(coarse.Z.shape[1]) / max(1, int(b.numel())))
        merged_md = dict(coarse.metadata or {})
        merged_md["component_sources"] = tuple(component_sources)
        merged_md["component_ranks"] = tuple(component_ranks)
        return CoarseSpace(
            Z=coarse.Z,
            AZ=coarse.AZ,
            theta=coarse.theta,
            source=source,
            metadata=merged_md,
        )

    def _spla_candidate_source_column_counts(
        self,
        spaces: Sequence[Optional[object]],
    ) -> tuple[dict[str, int], dict[str, int]]:
        source_counts: dict[str, int] = {}
        component_counts: dict[str, int] = {}
        for space in spaces or ():
            if isinstance(space, SPLACandidateSpace):
                Z = space.Z
                component = str(space.source)
                col_md = tuple(dict(m) for m in (space.column_metadata or ()))
            elif isinstance(space, CoarseSpace):
                Z = space.Z
                component = str(space.source)
                col_md = ()
            else:
                continue
            if not torch.is_tensor(Z) or Z.dim() != 2:
                continue
            rank = int(Z.shape[1])
            if rank <= 0:
                continue
            component_counts[component] = component_counts.get(component, 0) + rank
            for j in range(rank):
                md = dict(col_md[j]) if j < len(col_md) else {}
                source = self._spla_proposal_source_from_metadata(md, component)
                source_counts[source] = source_counts.get(source, 0) + 1
        return source_counts, component_counts

    def _spla_current_pilot_candidate_space(
        self,
        b: Tensor,
        n: int,
        *,
        x0,
        base_pilot: Optional[_HardSchurBasePilot],
    ) -> Optional[SPLACandidateSpace]:
        if base_pilot is None or not torch.is_tensor(base_pilot.x):
            self.state["spla_current_pilot_candidate_rank"] = 0
            return None
        try:
            x_pilot = base_pilot.x.to(device=b.device, dtype=b.dtype).reshape(-1)
            if int(x_pilot.numel()) != int(n):
                self.state["spla_current_pilot_candidate_rank"] = 0
                return None
            if torch.is_tensor(x0):
                x_start = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
                z = x_pilot - x_start if int(x_start.numel()) == int(n) else x_pilot
            else:
                z = x_pilot
            z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            if float(torch.linalg.vector_norm(z).real.item()) <= 10.0 * self.vtiny:
                self.state["spla_current_pilot_candidate_rank"] = 0
                return None
            self.state["spla_current_pilot_candidate_rank"] = 1
            self.state["spla_current_pilot_iterations"] = int(base_pilot.iterations)
            return SPLACandidateSpace(
                Z=z.reshape(int(n), 1).contiguous(),
                source="current_pilot_candidate",
                metadata={
                    "pilot_iterations": int(base_pilot.iterations),
                    "pilot_residual_norm": float(base_pilot.residual_norm),
                    "pilot_estimated_total_iterations": int(base_pilot.estimated_total_iterations),
                },
                column_metadata=(
                    {
                        "source_kind": "pilot",
                        "source": "pilot",
                        "pilot_col": 0,
                    },
                ),
            )
        except Exception as exc:
            self.state["spla_current_pilot_candidate_rank"] = 0
            self.state["spla_current_pilot_candidate_reason"] = str(exc)
            return None

    def _spla_preconditioned_residual_candidate_space(
        self,
        b: Tensor,
        n: int,
        *,
        base_M_inv,
    ) -> Optional[SPLACandidateSpace]:
        if not bool(getattr(self, "spla_preconditioned_residual_proposal_enable", True)):
            self.state["spla_preconditioned_residual_candidate_rank"] = 0
            self.state["spla_preconditioned_residual_candidate_reason"] = "disabled"
            return None
        if not callable(base_M_inv):
            self.state["spla_preconditioned_residual_candidate_rank"] = 0
            self.state["spla_preconditioned_residual_candidate_reason"] = "missing_base_preconditioner"
            return None
        try:
            r = b.to(device=b.device, dtype=b.dtype).reshape(-1)
            if int(r.numel()) != int(n):
                self.state["spla_preconditioned_residual_candidate_rank"] = 0
                self.state["spla_preconditioned_residual_candidate_reason"] = "incompatible_rhs"
                return None
            z = base_M_inv(r)
            if not torch.is_tensor(z):
                self.state["spla_preconditioned_residual_candidate_rank"] = 0
                self.state["spla_preconditioned_residual_candidate_reason"] = "non_tensor_preconditioner_output"
                return None
            z = torch.nan_to_num(z.to(device=b.device, dtype=b.dtype).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
            if int(z.numel()) != int(n):
                self.state["spla_preconditioned_residual_candidate_rank"] = 0
                self.state["spla_preconditioned_residual_candidate_reason"] = "incompatible_preconditioner_output"
                return None
            norm = float(torch.linalg.vector_norm(z).real.item())
            if not math.isfinite(norm) or norm <= 10.0 * float(getattr(self, "vtiny", 1e-30)):
                self.state["spla_preconditioned_residual_candidate_rank"] = 0
                self.state["spla_preconditioned_residual_candidate_reason"] = "zero_or_nonfinite"
                return None
            self.state["spla_preconditioned_residual_candidate_rank"] = 1
            self.state["spla_preconditioned_residual_candidate_norm"] = float(norm)
            self.state["spla_preconditioned_residual_candidate_reason"] = None
            return SPLACandidateSpace(
                Z=z.reshape(int(n), 1).contiguous(),
                source="preconditioned_residual_candidate",
                metadata={"rhs_source": "current_linear_rhs"},
                column_metadata=(
                    {
                        "source_kind": "preconditioned_residual",
                        "source": "preconditioned_residual",
                        "residual_col": 0,
                    },
                ),
            )
        except Exception as exc:
            self.state["spla_preconditioned_residual_candidate_rank"] = 0
            self.state["spla_preconditioned_residual_candidate_reason"] = str(exc)
            return None

    def _spla_broad_ritz_candidate_space(
        self,
        A_mv,
        b: Tensor,
        n: int,
        *,
        provs,
        caches,
        rank_cap: int,
    ) -> Optional[SPLACandidateSpace]:
        if not bool(getattr(self, "spla_broad_ritz_proposal_enable", True)):
            self.state["spla_broad_ritz_candidate_rank"] = 0
            self.state["spla_broad_ritz_reason"] = "disabled"
            return None
        r_target = max(1, min(int(n), int(rank_cap) if int(rank_cap) > 0 else int(getattr(self, "spla_coarse_rank_cap", 16) or 16)))
        try:
            with self._spla_timed("spla_ritz_setup_ms"):
                _U, ritz_base_M_inv, info, coarse = self._spla_build_ritz_curvature_U(
                    A_mv,
                    b,
                    int(n),
                    r_target=int(r_target),
                    provs_caches=(provs, caches),
                    return_coarse=True,
                    coarse_rank_cap_override=int(r_target),
                )
            self._spla_record_ritz_info(dict(info or {}))
        except Exception as exc:
            self.state["spla_broad_ritz_candidate_rank"] = 0
            self.state["spla_broad_ritz_reason"] = f"ritz_builder:{type(exc).__name__}"
            return None
        if not isinstance(coarse, CoarseSpace) or not torch.is_tensor(coarse.Z) or coarse.Z.dim() != 2 or coarse.Z.numel() == 0:
            self.state["spla_broad_ritz_candidate_rank"] = 0
            self.state["spla_broad_ritz_reason"] = "empty_ritz_coarse"
            self.state.pop("_spla_broad_ritz_last_coarse_space", None)
            self.state.pop("_spla_broad_ritz_last_base_precond", None)
            return None
        Z = torch.nan_to_num(coarse.Z.to(device=b.device, dtype=b.dtype), nan=0.0, posinf=0.0, neginf=0.0).contiguous()
        if int(Z.shape[0]) != int(n) or int(Z.shape[1]) <= 0:
            self.state["spla_broad_ritz_candidate_rank"] = 0
            self.state["spla_broad_ritz_reason"] = "incompatible_ritz_coarse"
            self.state.pop("_spla_broad_ritz_last_coarse_space", None)
            self.state.pop("_spla_broad_ritz_last_base_precond", None)
            return None
        coarse = CoarseSpace(
            Z=Z,
            AZ=torch.nan_to_num(coarse.AZ.to(device=b.device, dtype=b.dtype), nan=0.0, posinf=0.0, neginf=0.0).contiguous()
            if torch.is_tensor(coarse.AZ) and coarse.AZ.shape == Z.shape
            else torch.empty_like(Z),
            theta=coarse.theta.to(device=b.device, dtype=b.dtype).contiguous()
            if torch.is_tensor(coarse.theta)
            else None,
            source=coarse.source,
            metadata=dict(
                coarse.metadata or {},
                projected_generation_token=self._spla_projected_generation_token_for(
                    int(n),
                    device=b.device,
                    dtype=b.dtype,
                ),
            ),
        )
        self.state["_spla_broad_ritz_last_coarse_space"] = coarse
        if callable(ritz_base_M_inv):
            self.state["_spla_broad_ritz_last_base_precond"] = ritz_base_M_inv
            self.state["spla_broad_ritz_base_precond_source"] = "ritz_diagonal_base"
        else:
            self.state.pop("_spla_broad_ritz_last_base_precond", None)
            self.state["spla_broad_ritz_base_precond_source"] = "active_base"
        md = dict(coarse.metadata or {})
        recycle_sources = tuple(str(s) for s in (md.get("recycle_sources", ()) or ()))
        ritz_info = dict(info or {})
        seed_cols_by_source = dict(ritz_info.get("seed_cols_by_source", {}) or {})
        col_md: list[dict[str, object]] = []
        for j in range(int(Z.shape[1])):
            col_md.append(
                {
                    "source_kind": "broad_ritz_recycle",
                    "source": "broad_ritz_recycle",
                    "ritz_col": int(j),
                    "recycle_sources": recycle_sources,
                    "theta": None
                    if not torch.is_tensor(coarse.theta) or int(coarse.theta.numel()) <= j
                    else float(coarse.theta[j].real.item()),
                }
            )
        self.state["spla_broad_ritz_candidate_rank"] = int(Z.shape[1])
        self.state["spla_broad_ritz_recycle_sources"] = recycle_sources
        self.state["spla_broad_ritz_seed_cols_by_source"] = dict(seed_cols_by_source)
        self.state["spla_broad_ritz_accepted_recycle_sources_enabled"] = bool(
            ritz_info.get("accepted_recycle_sources_enabled", False)
        )
        self.state["spla_broad_ritz_theta_min"] = None
        self.state["spla_broad_ritz_theta_max"] = None
        if torch.is_tensor(coarse.theta) and coarse.theta.numel() > 0:
            self.state["spla_broad_ritz_theta_min"] = float(coarse.theta.real.min().item())
            self.state["spla_broad_ritz_theta_max"] = float(coarse.theta.real.max().item())
        self.state["spla_broad_ritz_reason"] = None
        return SPLACandidateSpace(
            Z=Z,
            source="broad_ritz_recycle_candidate",
            metadata={
                "uncertified_broad_ritz": True,
                "recycle_sources": recycle_sources,
                "seed_cols_by_source": dict(seed_cols_by_source),
                "ritz_info": ritz_info,
            },
            column_metadata=tuple(col_md),
        )

    def _spla_heuristic_proposal_coarse_space(
        self,
        A_mv,
        b: Tensor,
        spaces: list[Optional[object]],
        *,
        rank_cap: int,
        source: str = "optimistic_ritz_recycle_heuristic",
    ) -> Optional[CoarseSpace]:
        source_hygiene_counts, component_hygiene_counts = self._spla_candidate_source_column_counts(spaces)
        self.state["spla_heuristic_proposal_source_hygiene_cols_by_source"] = dict(source_hygiene_counts)
        self.state["spla_heuristic_proposal_component_hygiene_cols_by_source"] = dict(component_hygiene_counts)
        self.state["spla_heuristic_proposal_hygiene_cols"] = int(sum(source_hygiene_counts.values()))
        cols: list[Tensor] = []
        metadata: list[dict[str, object]] = []
        component_sources: list[str] = []
        component_ranks: list[int] = []
        n = int(b.numel())
        for space in spaces or ():
            if isinstance(space, SPLACandidateSpace):
                Z_raw = space.Z
                component = str(space.source)
                md = dict(space.metadata or {})
                col_md = tuple(dict(m) for m in (space.column_metadata or ()))
            elif isinstance(space, CoarseSpace):
                Z_raw = space.Z
                component = str(space.source)
                md = dict(space.metadata or {})
                col_md = ()
            else:
                continue
            if not torch.is_tensor(Z_raw) or Z_raw.dim() != 2 or int(Z_raw.shape[0]) != n:
                continue
            Z = torch.nan_to_num(Z_raw.to(device=b.device, dtype=b.dtype), nan=0.0, posinf=0.0, neginf=0.0)
            if Z.numel() == 0:
                continue
            cols.append(Z.contiguous())
            component_sources.append(component)
            component_ranks.append(int(Z.shape[1]))
            for j in range(int(Z.shape[1])):
                per_col = dict(col_md[j]) if j < len(col_md) else {}
                metadata.append(
                    {
                        "source_kind": str(per_col.get("source_kind", component)),
                        "source": str(per_col.get("source", component)),
                        "component_source": component,
                        "component_col": int(j),
                        **md,
                        **per_col,
                    }
                )
        if not cols:
            self.state["spla_heuristic_proposal_reason"] = "empty_candidate_union"
            self.state["spla_heuristic_proposal_retained_rank"] = 0
            return None
        B_metric, metric_source, base_kind = self._spla_active_certification_metric(
            b,
            reason_key="spla_heuristic_proposal_reason",
            allow_diagonal=True,
        )
        if B_metric is None:
            self.state["spla_heuristic_proposal_retained_rank"] = 0
            return None
        Z0 = torch.cat(cols, dim=1).contiguous()
        self.state["spla_heuristic_proposal_union_raw_rank"] = int(Z0.shape[1])
        Z, metadata = self._spla_prefilter_candidate_union(
            B_metric,
            Z0,
            metadata,
            rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
            state_prefix="spla_heuristic_proposal",
        )
        if not torch.is_tensor(Z) or Z.dim() != 2 or Z.numel() == 0:
            self.state["spla_heuristic_proposal_reason"] = "empty_after_joint_prefilter"
            self.state["spla_heuristic_proposal_retained_rank"] = 0
            return None
        if int(rank_cap) > 0 and int(Z.shape[1]) > int(rank_cap):
            scores = torch.tensor(
                [float(md.get("joint_prefilter_eigenvalue", 0.0) or 0.0) for md in metadata],
                dtype=Z.real.dtype,
                device=Z.device,
            )
            order = torch.argsort(scores, descending=True)[: int(rank_cap)]
            Z = Z.index_select(1, order).contiguous()
            metadata = [metadata[int(i)] for i in order.detach().cpu().tolist()]
        try:
            AZ = self._spla_A_lambda_matmat_cached(
                A_mv,
                Z,
                source=str(source),
                state_prefix="spla_heuristic_proposal",
            )
        except Exception as exc:
            self.state["spla_heuristic_proposal_reason"] = f"AZ:{type(exc).__name__}"
            self.state["spla_heuristic_proposal_retained_rank"] = 0
            return None
        source_counts: dict[str, int] = {}
        for md in metadata:
            key = self._spla_proposal_source_from_metadata(md, "projected")
            source_counts[key] = source_counts.get(key, 0) + 1
        self.state["spla_heuristic_proposal_retained_rank"] = int(Z.shape[1])
        self.state["spla_heuristic_proposal_retained_rank_by_source"] = source_counts
        self.state["spla_heuristic_proposal_dropped_rank_by_source"] = self._spla_source_count_delta(
            source_hygiene_counts,
            source_counts,
        )
        self.state["spla_heuristic_proposal_metric_source"] = str(metric_source)
        self.state["spla_heuristic_proposal_base_kind"] = str(base_kind)
        self.state["spla_heuristic_proposal_reason"] = None
        return CoarseSpace(
            Z=torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            AZ=torch.nan_to_num(AZ.to(device=b.device, dtype=b.dtype), nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            theta=None,
            source=str(source),
            metadata={
                "certified": False,
                "heuristic_proposal": True,
                "component_sources": tuple(component_sources),
                "component_ranks": tuple(component_ranks),
                "retained_rank_by_source": source_counts,
                "projected_generation_token": self._spla_projected_generation_token_for(
                    int(n),
                    device=b.device,
                    dtype=b.dtype,
                ),
            },
        )

    def _spla_try_projected_salvage(
        self,
        A_mv,
        b: Tensor,
        space: Optional[CoarseSpace],
        *,
        x_checkpoint,
        rtol: float,
        atol: float,
        max_rank: int,
        source: str,
    ) -> Optional[_SPLAProjectedSalvage]:
        t0 = time.perf_counter()
        state = getattr(self, "state", {})
        if not isinstance(state, dict):
            state = {}
        state["spla_projected_salvage_attempted"] = False
        state["spla_projected_salvage_used"] = False
        state["spla_projected_salvage_rank"] = 0
        state["spla_projected_salvage_raw_rank"] = 0
        state["spla_projected_salvage_model_decrease"] = float("nan")
        state["spla_projected_salvage_residual_before"] = float("nan")
        state["spla_projected_salvage_residual_after"] = float("nan")
        state["spla_projected_salvage_rel_decrease"] = float("nan")
        state["spla_projected_salvage_residual_decrease"] = float("nan")
        state["spla_projected_salvage_residual_decrease_rel"] = float("nan")
        state["spla_projected_salvage_checkpoint_updated"] = False
        state["spla_projected_salvage_nonfinite_columns"] = 0
        state["spla_projected_salvage_zero_columns"] = 0
        state["spla_projected_salvage_nonfinite_AZ_columns"] = 0
        state["spla_projected_salvage_rank_after_filter"] = 0
        state["spla_projected_salvage_source"] = str(source)
        state["spla_projected_salvage_reason"] = "not_attempted"

        def _finish(reason: str, *, add_timing: bool = True) -> None:
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            state["spla_projected_salvage_ms"] = float(elapsed_ms)
            state["spla_projected_salvage_reason"] = str(reason)
            if add_timing:
                self._spla_timing_add("spla_projected_salvage_ms", float(elapsed_ms))

        if not bool(getattr(self, "spla_projected_salvage_enable", True)):
            _finish("disabled")
            return None
        if space is None or not torch.is_tensor(getattr(space, "Z", None)) or space.Z.dim() != 2 or space.Z.numel() == 0:
            _finish("empty_space")
            return None
        b_vec = b.reshape(-1)
        n = int(b_vec.numel())
        Z_raw = space.Z
        if int(Z_raw.shape[0]) != n:
            _finish("incompatible_space")
            return None
        raw_rank = int(Z_raw.shape[1])
        state["spla_projected_salvage_attempted"] = True
        state["spla_projected_salvage_raw_rank"] = int(raw_rank)
        if int(max_rank) <= 0:
            _finish("rank_cap_zero")
            return None
        try:
            md_space = dict(getattr(space, "metadata", {}) or {})
            generation_token = md_space.get("projected_generation_token", None)
            current_generation_token = self._spla_projected_generation_token_for(
                int(n),
                device=b_vec.device,
                dtype=b_vec.dtype,
            )
            state["spla_projected_salvage_generation_token"] = generation_token
            state["spla_projected_salvage_current_generation_token"] = current_generation_token
            if generation_token is not None and str(generation_token) != str(current_generation_token):
                _finish("stale_generation")
                return None

            Z_in = Z_raw.to(device=b_vec.device, dtype=b_vec.dtype).contiguous()
            finite_cols = torch.isfinite(Z_in).all(dim=0)
            col_norms = torch.linalg.vector_norm(torch.nan_to_num(Z_in, nan=0.0, posinf=0.0, neginf=0.0), dim=0)
            live_cols = finite_cols & (col_norms > 10.0 * float(getattr(self, "vtiny", 1e-30)))
            state["spla_projected_salvage_nonfinite_columns"] = int((~finite_cols).sum().item())
            state["spla_projected_salvage_zero_columns"] = int((finite_cols & ~live_cols).sum().item())
            if not bool(live_cols.any().item()):
                _finish("nonfinite_or_zero_columns")
                return None
            if int(live_cols.sum().item()) < int(Z_in.shape[1]):
                keep_cols = torch.nonzero(live_cols, as_tuple=False).reshape(-1)
                Z = Z_in.index_select(1, keep_cols).contiguous()
            else:
                keep_cols = torch.arange(int(Z_in.shape[1]), device=Z_in.device, dtype=torch.long)
                Z = Z_in
            AZ_raw = getattr(space, "AZ", None)
            if torch.is_tensor(AZ_raw) and AZ_raw.shape == Z_raw.shape:
                AZ_in = AZ_raw.to(device=b_vec.device, dtype=b_vec.dtype).contiguous()
                AZ = AZ_in.index_select(1, keep_cols).contiguous()
            else:
                with self._spla_timed("spla_full_AZ_product_ms"):
                    AZ = self._linop_matmat(A_mv, Z).to(device=b_vec.device, dtype=b_vec.dtype).contiguous()
            finite_AZ_cols = torch.isfinite(AZ).all(dim=0)
            state["spla_projected_salvage_nonfinite_AZ_columns"] = int((~finite_AZ_cols).sum().item())
            if not bool(finite_AZ_cols.any().item()):
                _finish("nonfinite_AZ")
                return None
            if int(finite_AZ_cols.sum().item()) < int(AZ.shape[1]):
                keep_AZ = torch.nonzero(finite_AZ_cols, as_tuple=False).reshape(-1)
                Z = Z.index_select(1, keep_AZ).contiguous()
                AZ = AZ.index_select(1, keep_AZ).contiguous()
            state["spla_projected_salvage_rank_after_filter"] = int(Z.shape[1])
            G = Z.mH @ AZ
            G = 0.5 * (G + G.mH)
            try:
                evals, evecs = torch.linalg.eigh(G)
            except RuntimeError:
                _finish("projected_gram_eigh_failed")
                return None
            evals_real = evals.real
            finite = torch.isfinite(evals_real)
            if not bool(finite.any().item()):
                _finish("nonfinite_gram_spectrum")
                return None
            max_eval = float(evals_real[finite].max().item())
            eps = float(torch.finfo(evals_real.dtype).eps)
            floor = max(100.0 * eps * max(1.0, abs(max_eval)), 100.0 * float(getattr(self, "tiny", 1e-12)))
            keep = torch.nonzero(finite & (evals_real > floor), as_tuple=False).reshape(-1)
            if int(keep.numel()) <= 0:
                _finish("non_spd_projected_gram")
                return None
            order = torch.argsort(evals_real.index_select(0, keep), descending=True)
            keep = keep.index_select(0, order)
            V = evecs.index_select(1, keep)
            scales = torch.rsqrt(evals_real.index_select(0, keep).to(dtype=Z.real.dtype)).to(dtype=Z.dtype)
            W = V * scales.reshape(1, -1)
            U = Z @ W
            AU = AZ @ W
            x_base = (
                x_checkpoint.to(device=b_vec.device, dtype=b_vec.dtype).reshape(-1)
                if torch.is_tensor(x_checkpoint)
                else torch.zeros_like(b_vec)
            )
            if int(x_base.numel()) != n:
                _finish("incompatible_checkpoint")
                return None
            r0 = b_vec - self._linop_matvec(A_mv, x_base).to(device=b_vec.device, dtype=b_vec.dtype).reshape(-1)
            r0 = torch.nan_to_num(r0, nan=0.0, posinf=0.0, neginf=0.0)
            residual_before = float(torch.linalg.vector_norm(r0).real.item())
            bnorm = float(torch.linalg.vector_norm(b_vec).real.item())
            target_norm = max(float(atol), float(rtol) * max(float(bnorm), float(getattr(self, "vtiny", 1e-30))))
            state["spla_projected_salvage_residual_before"] = float(residual_before)
            state["spla_projected_salvage_target_norm"] = float(target_norm)
            if not math.isfinite(residual_before) or residual_before <= 10.0 * float(getattr(self, "vtiny", 1e-30)):
                _finish("checkpoint_already_zero")
                return None
            h = U.mH @ r0
            if int(max_rank) > 0 and int(h.numel()) > int(max_rank):
                scores = torch.abs(h)
                cap_order = torch.argsort(scores.real, descending=True)[: int(max_rank)]
                U = U.index_select(1, cap_order).contiguous()
                AU = AU.index_select(1, cap_order).contiguous()
                h = h.index_select(0, cap_order).contiguous()
            rank = int(h.numel())
            if rank <= 0:
                _finish("empty_after_rank_cap")
                return None
            dx = U @ h
            x_try = x_base + dx
            r_try_fast = r0 - AU @ h
            r_try = b_vec - self._linop_matvec(A_mv, x_try).to(device=b_vec.device, dtype=b_vec.dtype).reshape(-1)
            if not torch.isfinite(x_try).all() or not torch.isfinite(r_try).all():
                _finish("nonfinite_trial")
                return None
            residual_after = float(torch.linalg.vector_norm(r_try).real.item())
            residual_after_fast = float(torch.linalg.vector_norm(r_try_fast).real.item())
            rel_decrease = (float(residual_before) - float(residual_after)) / max(
                float(residual_before), float(getattr(self, "vtiny", 1e-30))
            )
            model_decrease = 0.5 * float(torch.vdot(h.reshape(-1), h.reshape(-1)).real.item())
            try:
                min_rel = max(0.0, float(getattr(self, "spla_projected_salvage_min_rel_decrease", 1e-6) or 0.0))
            except Exception:
                min_rel = 1e-6
            state["spla_projected_salvage_rank"] = int(rank)
            state["spla_projected_salvage_model_decrease"] = float(model_decrease)
            state["spla_projected_salvage_residual_after"] = float(residual_after)
            state["spla_projected_salvage_residual_after_fast"] = float(residual_after_fast)
            state["spla_projected_salvage_rel_decrease"] = float(rel_decrease)
            state["spla_projected_salvage_residual_decrease"] = float(residual_before - residual_after)
            state["spla_projected_salvage_residual_decrease_rel"] = float(rel_decrease)
            state["spla_projected_salvage_min_rel_decrease"] = float(min_rel)
            if not math.isfinite(residual_after) or not math.isfinite(model_decrease) or model_decrease <= 0.0:
                _finish("invalid_trial_decrease")
                return None
            if float(residual_after) > float(residual_before):
                _finish("residual_increased")
                return None
            if not (float(residual_after) < float(residual_before)):
                _finish("residual_not_decreased")
                return None
            if not (float(residual_after) <= float(target_norm) or float(rel_decrease) >= float(min_rel)):
                _finish("insufficient_verified_decrease")
                return None
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            state["spla_projected_salvage_used"] = True
            state["spla_projected_salvage_ms"] = float(elapsed_ms)
            state["spla_projected_salvage_reason"] = "accepted"
            self._spla_timing_add("spla_projected_salvage_ms", float(elapsed_ms))
            return _SPLAProjectedSalvage(
                x=torch.nan_to_num(x_try, nan=0.0, posinf=0.0, neginf=0.0).detach().clone().contiguous(),
                residual_norm=float(residual_after),
                initial_residual_norm=float(residual_before),
                target_norm=float(target_norm),
                rank=int(rank),
                raw_rank=int(raw_rank),
                model_decrease=float(model_decrease),
                rel_decrease=float(rel_decrease),
                elapsed_ms=float(elapsed_ms),
                source=str(source),
            )
        except Exception as exc:
            _finish(f"failed:{type(exc).__name__}")
            state["spla_projected_salvage_exception"] = str(exc)
            return None

    def _spla_recycled_candidate_space(self, A_mv, b: Tensor, n: int) -> Optional[SPLACandidateSpace]:
        del A_mv
        if not bool(getattr(self, "spla_recycle_enable", True)):
            return None
        recycled = self.state.get("_spla_recycled_coarse_space", None)
        cols: list[Tensor] = []
        sources_by_col: list[str] = []
        metadata_by_col: list[dict[str, object]] = []
        max_cols = max(0, int(getattr(self, "spla_recycle_k", 0) or 0))

        def append_cols(Z: Optional[Tensor], source: str, metadata: Optional[dict[str, object]] = None) -> None:
            if not torch.is_tensor(Z) or Z.dim() != 2 or Z.numel() == 0:
                return
            Z = torch.nan_to_num(Z.to(device=b.device, dtype=b.dtype), nan=0.0, posinf=0.0, neginf=0.0)
            if Z.numel() == 0:
                return
            cols.append(Z.contiguous())
            md = dict(metadata or {})
            for j in range(int(Z.shape[1])):
                sources_by_col.append(str(source))
                metadata_by_col.append(
                    {
                        "source_kind": str(source),
                        "source": str(source),
                        "recycle_source": str(source),
                        "recycle_col": int(j),
                        **md,
                    }
                )

        if isinstance(recycled, CoarseSpace) and torch.is_tensor(recycled.Z) and recycled.Z.dim() == 2:
            md = dict(recycled.metadata or {})
            coord_space = str(md.get("coordinate_space", "solve") or "solve")
            try:
                Z = self._spla_localize_and_scale_Z(
                    recycled.Z.to(device=b.device, dtype=b.dtype),
                    int(n),
                    Z_in_solve_space=(coord_space == "solve"),
                )
            except Exception:
                Z = None
            if Z is not None:
                source = str(md.get("recycle_source", recycled.source))
                append_cols(
                    Z,
                    source,
                    {
                        "accepted_coarse_source": source,
                        "component_sources": tuple(md.get("recycle_component_sources", ()) or ()),
                        "published_iter": md.get("published_iter", None),
                        "theta_min": md.get("theta_min", None),
                        "theta_max": md.get("theta_max", None),
                    },
                )
            else:
                self.state["spla_recycle_incompatible"] = True
        z_prev = self.state.get("_spla_recycle_Z", None)
        z_prev_n = self.state.get("_spla_recycle_n", None)
        if torch.is_tensor(z_prev) and z_prev.dim() == 2 and z_prev.numel() > 0:
            z_space = str(self.state.get("_spla_recycle_Z_space", "solve") or "solve")
            compatible = (
                (z_space == "parameter")
                or (int(z_prev.shape[0]) == int(n) and (z_prev_n is None or int(z_prev_n) == int(n)))
            )
            if compatible:
                try:
                    Z = self._spla_localize_and_scale_Z(
                        z_prev.to(device=b.device, dtype=b.dtype),
                        int(n),
                        Z_in_solve_space=(z_space == "solve"),
                    )
                except Exception:
                    Z = None
            else:
                Z = None
            if Z is not None:
                recycle_md = dict(self.state.get("_spla_recycle_metadata", {}) or {})
                append_cols(
                    Z,
                    "accepted_pcg",
                    {
                        "stored_coordinate_space": z_space,
                        "stored_total_parameters": self.state.get("_spla_recycle_total_parameters", None),
                        "published_iter": recycle_md.get("published_iter", None),
                        "source_records": tuple(recycle_md.get("records", ()) or ()),
                    },
                )
            else:
                self.state["spla_recycle_incompatible"] = True
        h_prev = self.state.get("_spla_recycle_h_prev", None)
        if torch.is_tensor(h_prev) and h_prev.dim() == 1 and h_prev.numel() > 0:
            h_space = str(self.state.get("_spla_recycle_h_prev_space", "parameter") or "parameter")
            try:
                Z_h = self._spla_localize_and_scale_Z(
                    h_prev.to(device=b.device, dtype=b.dtype).reshape(-1, 1),
                    int(n),
                    Z_in_solve_space=(h_space == "solve"),
                )
            except Exception:
                Z_h = None
            if Z_h is not None and Z_h.numel() > 0:
                append_cols(Z_h, "accepted_step", {"stored_coordinate_space": h_space})
            else:
                self.state["spla_recycle_incompatible"] = True
        if not cols:
            self.state["spla_recycled_input_rank"] = 0
            return None
        Z0 = torch.cat(cols, dim=1).contiguous()
        if metadata_by_col and len(metadata_by_col) != int(Z0.shape[1]):
            metadata_by_col = metadata_by_col[: int(Z0.shape[1])]
            sources_by_col = sources_by_col[: int(Z0.shape[1])]
        finite = torch.isfinite(Z0).all(dim=0)
        norms = torch.linalg.vector_norm(torch.nan_to_num(Z0), dim=0)
        live = torch.nonzero(finite & (norms > 10.0 * self.vtiny), as_tuple=False).flatten()
        stale = int(Z0.shape[1] - int(live.numel()))
        self.state["spla_recycle_stale_rank"] = stale
        if live.numel() == 0:
            self.state["spla_recycled_input_rank"] = 0
            self.state["spla_recycle_incompatible"] = True
            self.state["spla_recycle_quarantine_reason"] = "no_live_active_coordinates"
            return None
        if live.numel() < int(Z0.shape[1]):
            Z0 = Z0.index_select(1, live)
            metadata_by_col = [metadata_by_col[int(i)] for i in live.tolist()]
            sources_by_col = [sources_by_col[int(i)] for i in live.tolist()]
        if max_cols > 0 and int(Z0.shape[1]) > max_cols:
            Z0 = Z0[:, :max_cols].contiguous()
            metadata_by_col = metadata_by_col[:max_cols]
            sources_by_col = sources_by_col[:max_cols]
        if Z0.numel() == 0:
            self.state["spla_recycled_input_rank"] = 0
            return None
        screen_used = False
        if bool(getattr(self, "spla_projected_screen_enable", True)):
            try:
                B_metric, metric_source, _base_kind = self._spla_active_certification_metric(
                    b,
                    reason_key="spla_recycled_projected_screen_unavailable_reason",
                    allow_diagonal=True,
                )
                if B_metric is not None:
                    product_ctx = self._spla_streaming_product_context(
                        n=int(n),
                        dtype=b.dtype,
                        device=b.device,
                        enforce_row_cap=False,
                    )
                    screen = self._spla_projected_screen_with_cache(
                        source="recycled",
                        state_prefix="spla_recycled_projected",
                        product_ctx=product_ctx,
                        B_metric=B_metric,
                        Z0=Z0,
                        theta_low=float(getattr(self, "spla_projected_theta_low", 0.5) or 0.5),
                        theta_high=float(getattr(self, "spla_projected_theta_high", 2.0) or 2.0),
                        rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                        candidate_metadata=metadata_by_col,
                        rhs=b,
                        compute_release=bool(getattr(self, "spla_projected_release_enable", True)),
                    )
                    screen_used = True
                    sdiag = dict(screen.diagnostics)
                    self.state["spla_recycled_projected_screen_used"] = True
                    self.state["spla_recycled_projected_metric_source"] = str(metric_source)
                    self.state["spla_recycled_projected_rank_after_B"] = int(sdiag.get("rank_after_B", 0) or 0)
                    self.state["spla_recycled_projected_mode_rank"] = int(sdiag.get("projected_mode_rank", 0) or 0)
                    self.state["spla_recycled_projected_provisional_rank"] = int(sdiag.get("provisional_rank", 0) or 0)
                    self.state["spla_recycled_projected_r_tau_Z_lambda"] = int(sdiag.get("r_tau_Z_lambda", 0) or 0)
                    self.state["spla_recycled_projected_theta_min"] = sdiag.get("theta_min", None)
                    self.state["spla_recycled_projected_theta_max"] = sdiag.get("theta_max", None)
                    self.state["spla_recycled_projected_rejection_counts"] = dict(screen.rejection_counts)
                    if screen.provisional_rank <= 0:
                        self.state["spla_recycled_input_rank"] = 0
                        self.state["spla_recycle_quarantine_reason"] = "projected_screen_released_all_candidates"
                        return None
                    Z0 = screen.Z_provisional.contiguous()
                    metadata_by_col = [dict(md) for md in screen.provisional_metadata]
                    sources_by_col = [str(md.get("recycle_source", "recycled")) for md in metadata_by_col]
            except Exception as exc:
                self.state["spla_recycled_projected_screen_used"] = False
                self.state["spla_recycled_projected_screen_unavailable_reason"] = str(exc)
        if not screen_used:
            self.state["spla_recycled_projected_screen_used"] = False
        self.state["spla_recycle_used"] = True
        self.state["spla_recycled_input_rank"] = int(Z0.shape[1])
        self.state["spla_recycle_sources"] = tuple(dict.fromkeys(sources_by_col))
        col_md = tuple(dict(md) for md in metadata_by_col)
        return SPLACandidateSpace(
            Z=torch.nan_to_num(Z0, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            source="recycled_candidate",
            metadata={"candidate_sources": tuple(dict.fromkeys(sources_by_col)), "uncertified_recycled": True},
            column_metadata=col_md,
        )

    def _spla_B_orthonormalize(
        self,
        B_metric,
        Z: Tensor,
        *,
        rank_tol: Optional[float] = None,
        max_cols: Optional[int] = None,
    ) -> Optional[Tensor]:
        if not torch.is_tensor(Z) or Z.dim() != 2 or Z.numel() == 0:
            return None
        Z = torch.nan_to_num(Z.to(device=B_metric.device, dtype=B_metric.dtype), nan=0.0, posinf=0.0, neginf=0.0)
        norms = torch.linalg.vector_norm(Z, dim=0)
        finite = torch.isfinite(Z).all(dim=0)
        keep0 = torch.nonzero(finite & (norms > 10.0 * self.vtiny), as_tuple=False).flatten()
        if keep0.numel() == 0:
            return None
        Z = Z.index_select(1, keep0)
        BZ = B_metric.matvec(Z)
        G = 0.5 * (Z.mH @ BZ + BZ.mH @ Z)
        try:
            evals, V = torch.linalg.eigh(G)
        except RuntimeError:
            return None
        if evals.numel() == 0:
            return None
        emax = float(evals.real.max().clamp_min(0.0).item())
        tol = max(float(rank_tol if rank_tol is not None else getattr(self, "spla_collision_rank_tol", 1e-10)), 0.0) * emax
        keep = torch.nonzero(evals.real > max(tol, 100.0 * self.vtiny), as_tuple=False).flatten()
        if keep.numel() == 0:
            return None
        if max_cols is not None and int(keep.numel()) > int(max_cols):
            order = torch.argsort(evals.real.index_select(0, keep), descending=True)
            keep = keep.index_select(0, order[: int(max_cols)])
        evals_k = evals.index_select(0, keep).real
        V_k = V.index_select(1, keep)
        Q = Z @ (V_k * evals_k.rsqrt().to(dtype=Z.dtype).view(1, -1))
        return torch.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0).contiguous()

    def _spla_cg_solve_columns(
        self,
        A_mv,
        R: Tensor,
        *,
        M_inv,
        maxit: int,
        rtol: float,
    ) -> Optional[Tensor]:
        if not torch.is_tensor(R) or R.dim() != 2 or R.numel() == 0:
            return None
        cols = []
        for j in range(int(R.shape[1])):
            rhs = R[:, j].contiguous()
            x = torch.zeros_like(rhs)
            r = rhs - A_mv(x)
            z = M_inv(r)
            p = z.clone()
            rz = torch.vdot(r, z).real
            rhs_norm = torch.linalg.vector_norm(rhs).real.clamp_min(self.vtiny)
            if not torch.isfinite(rz) or float(rz.item()) <= 0.0:
                continue
            for _ in range(max(1, int(maxit))):
                Ap = A_mv(p)
                denom = torch.vdot(p, Ap).real
                if not torch.isfinite(denom) or float(denom.item()) <= 0.0:
                    break
                alpha = rz / denom
                x = x + alpha.to(dtype=x.dtype) * p
                r = r - alpha.to(dtype=r.dtype) * Ap
                if float((torch.linalg.vector_norm(r).real / rhs_norm).item()) <= float(rtol):
                    break
                z = M_inv(r)
                rz_new = torch.vdot(r, z).real
                if not torch.isfinite(rz_new) or float(rz_new.item()) <= 0.0:
                    break
                beta = rz_new / rz
                p = z + beta.to(dtype=p.dtype) * p
                rz = rz_new
            cols.append(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
        if not cols:
            return None
        return torch.stack(cols, dim=1).contiguous()

    def _spla_exact_metric_krylov_candidates(
        self,
        A_mv,
        B_metric,
        seeds: Tensor,
        *,
        max_dim: int,
        block_cols: int,
        max_sweeps: Optional[int] = None,
    ) -> Optional[Tensor]:
        Q = self._spla_B_orthonormalize(
            B_metric,
            seeds,
            rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
            max_cols=max(1, min(int(max_dim), int(block_cols))),
        )
        if Q is None:
            return None
        V = Q.contiguous()
        tail = Q
        sweeps_done = 0
        while int(V.shape[1]) < int(max_dim):
            if max_sweeps is not None and sweeps_done >= max(0, int(max_sweeps)):
                break
            tail = tail[:, -min(int(block_cols), int(tail.shape[1])):]
            Ctail = B_metric.solve(self._linop_matmat(A_mv, tail))
            sweeps_done += 1
            for _ in range(2):
                BC = B_metric.matvec(Ctail)
                Ctail = Ctail - V @ (V.mH @ BC)
            V_new = self._spla_B_orthonormalize(
                B_metric,
                Ctail,
                rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                max_cols=max(1, min(int(block_cols), int(max_dim) - int(V.shape[1]))),
            )
            if V_new is None or int(V_new.shape[1]) <= 0:
                break
            V = torch.cat([V, V_new], dim=1).contiguous()
            tail = V_new
        self.state["spla_ritz_fallback_krylov_sweeps"] = int(sweeps_done)
        return V.contiguous()

    def _spla_small_spd_cholesky(self, G: Tensor) -> Optional[Tensor]:
        if not torch.is_tensor(G) or G.dim() != 2 or G.shape[0] != G.shape[1] or G.numel() == 0:
            return None
        G = 0.5 * (G + G.mH)
        eye = torch.eye(int(G.shape[0]), dtype=G.dtype, device=G.device)
        eps = safe_finfo(G.dtype).eps
        try:
            scale = float(G.diag().real.abs().mean().clamp_min(self.tiny).item())
        except Exception:
            scale = 1.0
        for k in range(8):
            try:
                return torch.linalg.cholesky(G + ((10.0 ** k) * eps * scale) * eye)
            except RuntimeError:
                continue
        try:
            evals, Q = torch.linalg.eigh(G)
            floor = max(100.0 * eps * max(float(evals.real.max().abs().item()), scale, 1.0), self.tiny)
            G_lift = Q @ torch.diag(evals.real.clamp_min(floor)).to(dtype=G.dtype, device=G.device) @ Q.mH
            return torch.linalg.cholesky(0.5 * (G_lift + G_lift.mH))
        except Exception:
            return None

    def _spla_extract_exact_metric_ritz_modes(
        self,
        A_mv,
        B_metric,
        trial: Tensor,
        *,
        rank_cap: int,
        oversample: int,
        reason: str,
    ) -> tuple[Optional[Tensor], tuple[dict[str, object], ...]]:
        Q = self._spla_B_orthonormalize(
            B_metric,
            trial,
            rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
            max_cols=int(trial.shape[1]) if torch.is_tensor(trial) and trial.dim() == 2 else None,
        )
        if Q is None:
            self.state["spla_ritz_fallback_extraction_reason"] = "empty_trial_space"
            return None, ()
        AQ = self._linop_matmat(A_mv, Q)
        T = 0.5 * (Q.mH @ AQ + AQ.mH @ Q)
        try:
            theta, Y = torch.linalg.eigh(T)
        except RuntimeError as exc:
            self.state["spla_ritz_fallback_extraction_reason"] = f"standard_ritz:{exc}"
            return None, ()
        theta_r = theta.real
        per_tail = max(1, min(int(Q.shape[1]), int(rank_cap) + max(0, int(oversample))))
        cols: list[Tensor] = []
        metadata: list[dict[str, object]] = []

        def add_projected(order: Tensor, source_kind: str, values: Tensor, coeffs: Tensor, tail: str) -> None:
            if not torch.is_tensor(order) or order.numel() == 0:
                return
            take = order[:per_tail]
            if take.numel() == 0:
                return
            Z = Q @ coeffs.index_select(1, take)
            cols.append(Z.contiguous())
            for idx in take.tolist():
                metadata.append(
                    {
                        "source_kind": source_kind,
                        "source": source_kind,
                        "fallback_reason": str(reason),
                        "projected_theta": float(values[int(idx)].real.item()),
                        "projected_tail": tail,
                    }
                )

        order_low = torch.argsort(theta_r, descending=False)
        order_high = torch.argsort(theta_r, descending=True)
        add_projected(order_low, "ritz_standard_lower", theta_r, Y, "lower")
        add_projected(order_high, "ritz_standard_upper", theta_r, Y, "upper")

        harmonic_count = 0
        harmonic_theta_min = None
        harmonic_theta_max = None
        if bool(getattr(self, "spla_generic_ritz_harmonic_enable", True)):
            L = self._spla_small_spd_cholesky(T)
            if L is not None:
                try:
                    BinvAQ = B_metric.solve(AQ)
                    H = 0.5 * (AQ.mH @ BinvAQ + BinvAQ.mH @ AQ)
                    left = torch.linalg.solve_triangular(L, H, upper=False)
                    C = torch.linalg.solve_triangular(L, left.mH, upper=False).mH
                    C = 0.5 * (C + C.mH)
                    htheta, HY = torch.linalg.eigh(C)
                    htheta_r = htheta.real
                    harmonic_theta_min = float(htheta_r.min().item()) if htheta_r.numel() else None
                    harmonic_theta_max = float(htheta_r.max().item()) if htheta_r.numel() else None
                    Hcoeff = torch.linalg.solve_triangular(L.mH, HY, upper=True)
                    horder = torch.argsort(htheta_r, descending=False)
                    before = len(metadata)
                    add_projected(horder, "ritz_harmonic_lower", htheta_r, Hcoeff, "lower")
                    harmonic_count = len(metadata) - before
                except Exception as exc:
                    self.state["spla_ritz_fallback_harmonic_reason"] = str(exc)
            else:
                self.state["spla_ritz_fallback_harmonic_reason"] = "projected_A_not_spd"

        if not cols:
            self.state["spla_ritz_fallback_extraction_reason"] = "no_projected_modes"
            return None, ()
        Z = torch.cat(cols, dim=1).contiguous()
        self.state["spla_ritz_fallback_trial_rank"] = int(Q.shape[1])
        self.state["spla_ritz_fallback_extracted_rank"] = int(Z.shape[1])
        self.state["spla_ritz_fallback_standard_theta_min"] = float(theta_r.min().item()) if theta_r.numel() else None
        self.state["spla_ritz_fallback_standard_theta_max"] = float(theta_r.max().item()) if theta_r.numel() else None
        self.state["spla_ritz_fallback_harmonic_theta_min"] = harmonic_theta_min
        self.state["spla_ritz_fallback_harmonic_theta_max"] = harmonic_theta_max
        self.state["spla_ritz_fallback_harmonic_candidate_rank"] = int(harmonic_count)
        self.state["spla_ritz_fallback_extraction_reason"] = None
        return torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), tuple(metadata)

    def _spla_build_exact_metric_ritz_candidates(
        self,
        A_mv,
        b: Tensor,
        n: int,
        *,
        rank_cap: int,
        reason: str,
        seed_vectors: Optional[Tensor] = None,
    ) -> Optional[SPLACandidateSpace]:
        B_metric = self._spla_exact_block_metric(b, reason_key="spla_ritz_fallback_unavailable_reason")
        if B_metric is None:
            return None
        device, dtype = b.device, b.dtype
        pilot = max(1, int(getattr(self, "spla_generic_ritz_pilot_iters", rank_cap) or rank_cap or 1))
        oversample = max(
            0,
            int(getattr(self, "spla_generic_ritz_oversample", getattr(self, "spla_ritz_oversample", 8)) or 0),
        )
        random_cols = max(0, int(getattr(self, "spla_generic_ritz_random_cols", 0) or 0))
        if random_cols <= 0:
            random_cols = max(0, pilot + oversample)
        dense_nmax = max(0, int(getattr(self, "spla_generic_ritz_dense_nmax", 128) or 0))
        max_A_apps = max(0, int(getattr(self, "spla_generic_ritz_max_A_apps", 4096) or 0))
        setup_ms_budget = max(0.0, float(getattr(self, "spla_generic_ritz_setup_ms_budget", 0.0) or 0.0))
        setup_t0 = time.perf_counter()
        A_apps = 0
        budget_hit = False
        budget_reason: Optional[str] = None
        cols: list[Tensor] = []
        metadata: list[dict[str, object]] = []

        def A_counted(X: Tensor) -> Tensor:
            nonlocal A_apps, budget_hit, budget_reason
            if not torch.is_tensor(X):
                return A_mv(X)
            if X.dim() == 2 and int(X.shape[1]) > 1:
                try:
                    cols_equiv = int(X.shape[1])
                    if max_A_apps > 0 and A_apps + cols_equiv > max_A_apps:
                        budget_hit = True
                        budget_reason = "A_application_budget"
                        raise RuntimeError("spla_generic_ritz_A_application_budget_exhausted")
                    if setup_ms_budget > 0.0 and (time.perf_counter() - setup_t0) * 1000.0 > setup_ms_budget:
                        budget_hit = True
                        budget_reason = "setup_time_budget"
                        raise RuntimeError("spla_generic_ritz_setup_time_budget_exhausted")
                    Y = A_mv(X)
                    if torch.is_tensor(Y) and Y.shape == X.shape:
                        A_apps += cols_equiv
                        return Y
                except RuntimeError:
                    if budget_hit:
                        raise
                except Exception:
                    pass
                return torch.stack([A_counted(X[:, j]) for j in range(int(X.shape[1]))], dim=1)
            Xv = X.reshape(-1) if X.dim() == 2 else X
            cols_equiv = 1
            if max_A_apps > 0 and A_apps + cols_equiv > max_A_apps:
                budget_hit = True
                budget_reason = "A_application_budget"
                raise RuntimeError("spla_generic_ritz_A_application_budget_exhausted")
            if setup_ms_budget > 0.0 and (time.perf_counter() - setup_t0) * 1000.0 > setup_ms_budget:
                budget_hit = True
                budget_reason = "setup_time_budget"
                raise RuntimeError("spla_generic_ritz_setup_time_budget_exhausted")
            Y = A_mv(Xv)
            A_apps += cols_equiv
            if X.dim() == 2 and torch.is_tensor(Y) and Y.dim() == 1:
                return Y.reshape(-1, 1)
            if X.dim() == 1 and torch.is_tensor(Y) and Y.dim() == 2 and int(Y.shape[1]) == 1:
                return Y.reshape(-1)
            return Y

        def add_cols(Z: Optional[Tensor], source_kind: str) -> None:
            if not torch.is_tensor(Z) or Z.numel() == 0:
                return
            Z2 = Z.reshape(-1, 1) if Z.dim() == 1 else Z
            if int(Z2.shape[0]) != int(n):
                return
            Z2 = torch.nan_to_num(Z2.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
            if Z2.numel() == 0:
                return
            cols.append(Z2.contiguous())
            for j in range(int(Z2.shape[1])):
                metadata.append(
                    {
                        "source_kind": source_kind,
                        "source": source_kind,
                        "fallback_reason": str(reason),
                        "candidate_col": int(j),
                    }
                )

        seed_parts: list[Tensor] = [B_metric.solve(b).reshape(n, 1)]
        add_cols(seed_parts[0], "ritz_rhs_Bsolve")
        if torch.is_tensor(seed_vectors) and seed_vectors.numel() > 0:
            seeds2 = seed_vectors.reshape(-1, 1) if seed_vectors.dim() == 1 else seed_vectors
            if int(seeds2.shape[0]) == int(n):
                try:
                    failed_seed = B_metric.solve(
                        torch.nan_to_num(seeds2.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
                    )
                    seed_parts.append(failed_seed)
                    self.state["spla_ritz_fallback_failed_pcg_seed_rank"] = int(failed_seed.shape[1])
                except Exception:
                    self.state["spla_ritz_fallback_failed_pcg_seed_rank"] = 0
            else:
                self.state["spla_ritz_fallback_failed_pcg_seed_rank"] = 0
        else:
            self.state["spla_ritz_fallback_failed_pcg_seed_rank"] = 0
        try:
            recycled = self._spla_recycled_candidate_space(A_counted, b, n)
        except RuntimeError:
            recycled = None
        if isinstance(recycled, (CoarseSpace, SPLACandidateSpace)):
            add_cols(recycled.Z, "ritz_recycled")
            seed_parts.append(recycled.Z.to(device=device, dtype=dtype))

        full_basis = int(n) <= dense_nmax
        if full_basis:
            add_cols(torch.eye(n, dtype=dtype, device=device), "ritz_dense_basis")
        else:
            try:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(self.state.get("iter", 0) or 0) + 260622)
                R = torch.randn(n, max(1, random_cols), dtype=dtype, device=device, generator=gen)
            except Exception:
                R = torch.randn(n, max(1, random_cols), dtype=dtype, device=device)
            seed_parts.append(R)
            seed0 = torch.cat(seed_parts, dim=1).contiguous()
            max_dim = max(
                rank_cap,
                int(getattr(self, "spla_generic_ritz_krylov_dim", 0) or 0),
                pilot + oversample,
            )
            max_dim = max(1, min(int(n), int(max_dim)))
            block_cols = max(1, min(int(seed0.shape[1]), int(getattr(self, "spla_generic_ritz_block_cols", 16) or 16)))
            V_krylov = None
            try:
                V_krylov = self._spla_exact_metric_krylov_candidates(
                    A_counted,
                    B_metric,
                    seed0,
                    max_dim=max_dim,
                    block_cols=block_cols,
                    max_sweeps=max(0, int(getattr(self, "spla_generic_ritz_sweeps", 1) or 0)),
                )
            except RuntimeError:
                V_krylov = None
            if V_krylov is not None:
                try:
                    Z_ritz, md_ritz = self._spla_extract_exact_metric_ritz_modes(
                        A_counted,
                        B_metric,
                        V_krylov,
                        rank_cap=max(1, int(rank_cap)),
                        oversample=oversample,
                        reason=str(reason),
                    )
                except RuntimeError:
                    Z_ritz, md_ritz = None, ()
                if torch.is_tensor(Z_ritz) and Z_ritz.numel() > 0:
                    cols.append(Z_ritz.contiguous())
                    metadata.extend(dict(md) for md in md_ritz)
            inv_cols = max(0, int(getattr(self, "spla_generic_ritz_inverse_probe_cols", 0) or 0))
            if inv_cols > 0:
                Q_inv = self._spla_B_orthonormalize(
                    B_metric,
                    seed0,
                    rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                    max_cols=min(inv_cols, int(seed0.shape[1])),
                )
                if Q_inv is not None:
                    inverse_sweeps = max(1, int(getattr(self, "spla_generic_ritz_inverse_sweeps", 5) or 1))
                    Q_cur = Q_inv
                    for sweep in range(inverse_sweeps):
                        rhs_inv = B_metric.matvec(Q_cur)
                        try:
                            Y_inv = self._spla_cg_solve_columns(
                                A_counted,
                                rhs_inv,
                                M_inv=B_metric.solve,
                                maxit=int(getattr(self, "spla_generic_ritz_inverse_cg_maxit", 500) or 500),
                                rtol=float(getattr(self, "spla_generic_ritz_inverse_cg_rtol", 1e-8) or 1e-8),
                            )
                        except RuntimeError:
                            Y_inv = None
                        if Y_inv is None:
                            break
                        add_cols(Y_inv, f"ritz_harmonic_inverse_probe_{sweep}")
                        Q_next = self._spla_B_orthonormalize(
                            B_metric,
                            Y_inv,
                            rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                            max_cols=min(inv_cols, int(Y_inv.shape[1])),
                        )
                        if Q_next is None:
                            break
                        Q_cur = Q_next
            self.state["spla_ritz_fallback_krylov_dim"] = int(V_krylov.shape[1]) if V_krylov is not None else 0

        if not cols:
            self.state["spla_ritz_fallback_unavailable_reason"] = "empty_candidate_matrix"
            return None
        Z0 = torch.cat(cols, dim=1).contiguous()
        self.state["spla_ritz_fallback_candidate_rank_raw"] = int(Z0.shape[1])
        if bool(getattr(self, "spla_projected_screen_enable", True)):
            try:
                product_ctx = self._spla_streaming_product_context(
                    n=int(n),
                    dtype=dtype,
                    device=device,
                    enforce_row_cap=False,
                )
                screen = self._spla_projected_screen_with_cache(
                    source="ritz",
                    state_prefix="spla_ritz_projected",
                    product_ctx=product_ctx,
                    B_metric=B_metric,
                    Z0=Z0,
                    theta_low=float(getattr(self, "spla_projected_theta_low", 0.5) or 0.5),
                    theta_high=float(getattr(self, "spla_projected_theta_high", 2.0) or 2.0),
                    rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                    candidate_metadata=metadata,
                    rhs=b,
                    compute_release=bool(getattr(self, "spla_projected_release_enable", True)),
                )
                sdiag = dict(screen.diagnostics)
                self.state["spla_ritz_projected_screen_used"] = True
                self.state["spla_ritz_projected_screen_rank_after_B"] = int(sdiag.get("rank_after_B", 0) or 0)
                self.state["spla_ritz_projected_screen_mode_rank"] = int(sdiag.get("projected_mode_rank", 0) or 0)
                self.state["spla_ritz_projected_provisional_rank"] = int(sdiag.get("provisional_rank", 0) or 0)
                self.state["spla_ritz_projected_provisional_lower_rank"] = int(sdiag.get("provisional_lower_rank", 0) or 0)
                self.state["spla_ritz_projected_provisional_upper_rank"] = int(sdiag.get("provisional_upper_rank", 0) or 0)
                self.state["spla_ritz_projected_r_tau_Z_lambda"] = int(sdiag.get("r_tau_Z_lambda", 0) or 0)
                self.state["spla_ritz_projected_screen_rejection_counts"] = dict(screen.rejection_counts)
                self.state["spla_ritz_projected_screen_theta_min"] = sdiag.get("theta_min", None)
                self.state["spla_ritz_projected_screen_theta_max"] = sdiag.get("theta_max", None)
                if screen.provisional_rank <= 0:
                    self.state["spla_ritz_fallback_unavailable_reason"] = "projected_screen_released_all_candidates"
                    return None
                Z0 = screen.Z_provisional.contiguous()
                metadata = [dict(md) for md in screen.provisional_metadata]
            except Exception as exc:
                self.state["spla_ritz_projected_screen_used"] = False
                self.state["spla_ritz_projected_screen_unavailable_reason"] = str(exc)
        else:
            self.state["spla_ritz_projected_screen_used"] = False
        self.state["spla_ritz_fallback_metric_source"] = "exact_block_metric"
        self.state["spla_ritz_fallback_full_basis"] = bool(full_basis)
        self.state["spla_ritz_fallback_candidate_rank"] = int(Z0.shape[1])
        self.state["spla_ritz_fallback_A_apps"] = int(A_apps)
        self.state["spla_ritz_fallback_budget_hit"] = bool(budget_hit)
        self.state["spla_ritz_fallback_budget_reason"] = budget_reason
        self.state["spla_ritz_fallback_setup_ms_budget"] = float(setup_ms_budget)
        self.state["spla_ritz_fallback_max_A_apps"] = int(max_A_apps)
        if budget_hit:
            self.state["spla_ritz_fallback_unavailable_reason"] = str(budget_reason or "setup_budget")
            return None
        self.state["spla_ritz_fallback_unavailable_reason"] = None
        return SPLACandidateSpace(
            Z=torch.nan_to_num(Z0, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            source=f"ritz_fallback_candidate_{reason}",
            metadata={
                "fallback_reason": str(reason),
                "metric_source": "exact_block_metric",
                "full_basis": bool(full_basis),
            },
            column_metadata=tuple(dict(md) for md in metadata),
        )

    def _spla_build_certified_ritz_fallback(
        self,
        A_mv,
        b: Tensor,
        n: int,
        *,
        provs,
        caches,
        used_rank: int,
        reason: str,
    ) -> Optional[CoarseSpace]:
        if not bool(getattr(self, "spla_generic_ritz_fallback", True)):
            self.state["spla_ritz_fallback_reason"] = "disabled"
            return None
        cap = max(0, int(getattr(self, "spla_coarse_rank_cap", getattr(self, "spla_coarse_rank", 16)) or 0))
        remaining = max(0, cap - max(0, int(used_rank)))
        self.state["spla_ritz_fallback_remaining_rank"] = int(remaining)
        if remaining <= 0:
            self.state["spla_ritz_fallback_reason"] = "rank_budget_exhausted"
            return None
        self.state["spla_ritz_fallback_attempted"] = True
        self.state["spla_ritz_fallback_reason"] = str(reason)
        with self._spla_timed("spla_ritz_setup_ms"):
            candidate = self._spla_build_exact_metric_ritz_candidates(
                A_mv,
                b,
                int(n),
                rank_cap=remaining,
                reason=str(reason),
            )
        coarse = self._spla_joint_certify_coarse_candidates(
            A_mv,
            b,
            [candidate],
            rank_cap=remaining,
            source=f"certified_ritz_fallback_{reason}",
        )
        if coarse is None:
            self.state["spla_ritz_fallback_admitted_rank"] = 0
            return None
        self.state["spla_ritz_fallback_admitted_rank"] = int(coarse.Z.shape[1])
        return CoarseSpace(
            Z=coarse.Z,
            AZ=coarse.AZ,
            theta=coarse.theta,
            source="certified_ritz_fallback",
            metadata=dict(coarse.metadata or {}, fallback_reason=str(reason), remaining_rank=int(remaining)),
        )

    def _spla_retry_with_certified_ritz_if_stalled(
        self,
        A_mv,
        b: Tensor,
        *,
        result,
        n: int,
        rtol_true: float,
        atol: float,
        minit: int,
        maxit_eff: int,
        verbose: bool,
        base_M_inv,
        existing_spaces: list[Optional[object]],
        rank_cap: int,
        candidate_cap: int,
        reason: str,
        track: bool,
    ):
        x_pcg, _stats = result
        relres, _q = self._spla_candidate_metrics(A_mv, b, x_pcg)
        self.state["spla_final_relres_exact"] = float(relres)
        self.state["spla_ritz_retry_initial_relres"] = float(relres)
        fac = float(getattr(self, "spla_stall_relres_factor", 5.0) or 5.0)
        stalled = bool(
            math.isfinite(relres)
            and bool(getattr(self, "spla_retry_on_stall", True))
            and bool(getattr(self, "spla_generic_ritz_fallback", True))
            and relres > fac * float(rtol_true)
        )
        if not stalled:
            return result if track else x_pcg
        if int(rank_cap) <= 0:
            self.state["spla_ritz_retry_attempted"] = False
            self.state["spla_ritz_fallback_reason"] = "rank_budget_exhausted"
            return result if track else x_pcg

        self.state["spla_pcg_retry_reason"] = "certified_post_pcg_ritz"
        self.state["spla_ritz_retry_attempted"] = True
        try:
            residual_seed = b - self._linop_matvec(A_mv, x_pcg)
        except Exception:
            residual_seed = None
        if hasattr(self, "_spla_controller_record_decision"):
            self._spla_controller_record_decision(
                "post_stall_ritz",
                "attempt",
                reason=str(reason),
                relres=float(relres),
                rtol=float(rtol_true),
            )
        with self._spla_timed("spla_ritz_setup_ms"):
            ritz_candidates = self._spla_build_exact_metric_ritz_candidates(
                A_mv,
                b,
                int(n),
                rank_cap=max(1, int(candidate_cap or rank_cap or 1)),
                reason=str(reason),
                seed_vectors=residual_seed,
            )
        spaces = list(existing_spaces or []) + [ritz_candidates]
        combined = self._spla_joint_certify_coarse_candidates(
            A_mv,
            b,
            spaces,
            rank_cap=max(0, int(rank_cap)),
            source="collision_plus_certified_ritz",
        )
        if combined is None or ritz_candidates is None:
            if hasattr(self, "_spla_controller_record_decision"):
                self._spla_controller_record_decision(
                    "post_stall_ritz",
                    "skip_spla",
                    reason=str(self.state.get("spla_joint_certification_unavailable_reason", "no_ritz_modes_admitted")),
                )
            return result if track else x_pcg
        self._spla_record_coarse_space(combined)
        retry_precond = self._spla_make_balancing_precond(A_mv, base_M_inv, combined)
        if retry_precond is None:
            if hasattr(self, "_spla_controller_record_decision"):
                self._spla_controller_record_decision(
                    "post_stall_ritz",
                    "skip_spla",
                    reason=str(self.state.get("spla_balancing_fallback", "balancing_unavailable")),
                )
            return result if track else x_pcg
        self._spla_set_route_label("generic_ritz_balancing_retry", certified=True, reason=str(combined.source))
        if hasattr(self, "_spla_controller_record_decision"):
            self._spla_controller_record_decision(
                "post_stall_ritz",
                "build_spla",
                rank=int(combined.Z.shape[1]),
                source=str(combined.source),
            )
        x0_retry = self._spla_balancing_correct_x0(A_mv, b, x_pcg, retry_precond)
        retry = self._spla_pcg_with_retry(
            A_mv,
            b,
            retry_precond,
            n=n,
            x0=x0_retry,
            rtol_eff=float(rtol_true),
            atol=atol,
            minit=minit,
            maxit_eff=maxit_eff,
            eta_score=None,
            branch="certified_ritz_retry",
            track=True,
            verbose=verbose,
        )
        x_retry, _retry_stats = retry
        rel_retry, _ = self._spla_candidate_metrics(A_mv, b, x_retry)
        self.state["spla_ritz_retry_final_relres"] = float(rel_retry)
        return retry if track else retry[0]

    def _spla_controller_jsonable(self, value):
        if torch.is_tensor(value):
            if value.numel() == 1:
                try:
                    return self._spla_controller_jsonable(value.detach().cpu().item())
                except Exception:
                    return None
            return {"tensor_shape": tuple(int(s) for s in value.shape), "dtype": str(value.dtype)}
        if isinstance(value, float):
            return float(value) if math.isfinite(value) else None
        if isinstance(value, (str, int, bool)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(k): self._spla_controller_jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return tuple(self._spla_controller_jsonable(v) for v in value)
        return repr(value)

    def _spla_controller_record_decision(self, stage: str, decision: str, **details) -> None:
        entry = {
            "stage": str(stage),
            "decision": str(decision),
            **{str(k): self._spla_controller_jsonable(v) for k, v in details.items()},
        }
        prior = self.state.get("spla_controller_decisions", ()) if isinstance(getattr(self, "state", None), dict) else ()
        if not isinstance(prior, tuple):
            prior = tuple(prior) if isinstance(prior, list) else ()
        self.state["spla_controller_decisions"] = prior + (entry,)
        self.state["spla_controller_stage"] = str(stage)
        self.state["spla_controller_decision"] = str(decision)
        self.state["spla_controller_last_decision"] = entry
        if str(decision).startswith("skip"):
            self.state["spla_controller_skip_reason"] = str(details.get("reason", decision))
        self._spla_record_declined_route(str(stage), str(decision), **details)

    def _spla_controller_tau(self) -> float:
        raw = getattr(self, "spla_certified_base_tau", None)
        try:
            tau = float(raw)
        except Exception:
            tau = float("nan")
        if not math.isfinite(tau) or tau <= 0.0:
            lo = float(getattr(self, "spla_projected_theta_low", 0.5) or 0.5)
            hi = float(getattr(self, "spla_projected_theta_high", 2.0) or 2.0)
            tau = min(max(0.0, 1.0 - lo), max(0.0, hi - 1.0))
        return max(0.0, min(0.95, float(tau)))

    def _spla_certified_base_decision(self) -> tuple[bool, str, dict[str, object]]:
        tau = self._spla_controller_tau()
        details: dict[str, object] = {"tau": tau}
        if not bool(getattr(self, "spla_certified_base_enable", True)):
            return False, "disabled", details
        candidates: list[tuple[str, float]] = []
        if bool(self.state.get("spla_certificate_available", False)):
            rho = self.state.get("spla_rho_lev", None)
            try:
                rho_f = float(rho)
                if math.isfinite(rho_f):
                    candidates.append(("rho_lev", rho_f))
            except Exception:
                pass
        if bool(self.state.get("spla_certificate_aggregate_available", False)):
            rho = self.state.get("spla_certificate_aggregate_rho_lev", None)
            try:
                rho_f = float(rho)
                if math.isfinite(rho_f):
                    candidates.append(("aggregate_rho_lev", rho_f))
            except Exception:
                pass
        if not candidates:
            details["available"] = False
            return False, "certificate_unavailable", details
        key, best = min(candidates, key=lambda kv: kv[1])
        details["available"] = True
        details["rho_source"] = key
        details["rho_lev"] = float(best)
        if best <= tau:
            return True, key, details
        return False, "rho_above_tau", details

    def _spla_candidate_space_rank(self, space) -> int:
        if space is None:
            return 0
        Z = getattr(space, "Z", None)
        if torch.is_tensor(Z) and Z.dim() == 2:
            return int(Z.shape[1])
        return 0

    def _spla_total_candidate_rank(self, spaces) -> int:
        return int(sum(self._spla_candidate_space_rank(space) for space in spaces if space is not None))

    def _spla_controller_cost_decision(
        self,
        *,
        stage: str,
        candidate_rank: int,
        provisional_rank: Optional[int],
        admitted_rank: Optional[int],
        maxit_eff: int,
        eta_base_score: Optional[float],
    ) -> tuple[bool, dict[str, object]]:
        enabled = bool(getattr(self, "spla_cost_model_enable", True))
        force = bool(getattr(self, "spla_cost_force", False))
        candidate_rank = max(0, int(candidate_rank))
        rank_for_AZ = int(provisional_rank) if provisional_rank is not None else candidate_rank
        rank_for_AZ = max(0, rank_for_AZ)
        rank_for_coarse = int(admitted_rank) if admitted_rank is not None else rank_for_AZ
        rank_for_coarse = max(0, rank_for_coarse)
        base_kind = self._spla_record_active_base_kind()
        details: dict[str, object] = {
            "enabled": enabled,
            "force": force,
            "cost_stage": str(stage),
            "base_kind": str(base_kind),
            "candidate_rank": candidate_rank,
            "provisional_rank": rank_for_AZ,
            "admitted_rank": rank_for_coarse,
        }
        if force:
            details["reason"] = "forced"
            details["build"] = True
            return True, details
        if not enabled:
            details["reason"] = "disabled"
            details["build"] = True
            return True, details
        if candidate_rank <= 0 or rank_for_AZ <= 0:
            details["reason"] = "no_candidate_rank"
            details["build"] = False
            return False, details

        def cfg_float(name: str, default: float) -> float:
            try:
                value = float(getattr(self, name, default) or 0.0)
            except Exception:
                value = default
            return value if math.isfinite(value) and value >= 0.0 else default

        def timing_last(name: str) -> float:
            try:
                value = float(self.state.get(f"{name}_last", 0.0) or 0.0)
            except Exception:
                value = 0.0
            return value if math.isfinite(value) and value > 0.0 else 0.0

        C_A = cfg_float("spla_cost_CA_ms", 1.0)
        C_B = cfg_float("spla_cost_CB_ms", 0.2)
        C_Z_rank = cfg_float("spla_cost_CZ_ms_per_rank", 0.02)
        observed_pcg_ms = timing_last("spla_pcg_ms")
        observed_precond_apply_ms = timing_last("spla_precond_apply_ms")
        observed_base_precond_apply_ms = timing_last("spla_base_precond_apply_ms")
        observed_balancing_apply_ms = timing_last("spla_balancing_apply_ms")
        observed_base_setup_ms = timing_last("spla_base_precond_setup_ms")
        T_geom = timing_last("spla_collision_detection_ms") or cfg_float("spla_cost_Tgeom_ms", 0.0)
        T_JZ = timing_last("spla_jz0_product_ms") or cfg_float("spla_cost_TJZ_ms_per_col", 0.05) * candidate_rank
        full_AZ_spent = timing_last("spla_full_AZ_product_ms") if str(stage) != "pre_certification" else 0.0
        T_AZ = full_AZ_spent or cfg_float("spla_cost_TAZ_ms_per_col", 0.20) * rank_for_AZ
        T_coarse = timing_last("spla_coarse_factor_ms") or cfg_float("spla_cost_Tcoarse_ms_per_rank3", 5e-4) * (
            rank_for_coarse ** 3
        )
        T_pilot = timing_last("spla_pilot_pcg_ms") or cfg_float("spla_cost_pilot_pcg_ms", 0.0)

        base_override = int(getattr(self, "spla_cost_base_iters", 0) or 0)
        spla_override = int(getattr(self, "spla_cost_spla_iters", 0) or 0)
        if base_override > 0:
            base_iters = base_override
        else:
            hist = int(self._spla_last_base_pcg_iterations())
            base_iters = hist if hist > 0 else int(maxit_eff)
            base_iters = max(1, min(int(maxit_eff), int(base_iters)))
        if spla_override > 0:
            spla_iters = spla_override
        else:
            if eta_base_score is not None:
                try:
                    eta = float(eta_base_score)
                except Exception:
                    eta = float("nan")
            else:
                eta = float("nan")
            if math.isfinite(eta):
                frac = max(0.20, min(0.80, 0.25 + 0.50 * eta))
            else:
                frac = 0.45
            spla_iters = max(1, min(int(maxit_eff), int(math.ceil(base_iters * frac))))

        T_base_rem = float(base_iters) * (C_A + C_B)
        T_spla_rem = (
            T_geom
            + T_JZ
            + T_AZ
            + T_coarse
            + float(spla_iters) * (C_A + C_B + C_Z_rank * rank_for_coarse)
        )
        T_base_total = T_pilot + T_base_rem
        T_spla_total = T_pilot + T_spla_rem
        hysteresis = cfg_float("spla_cost_hysteresis", 0.20)
        min_savings = cfg_float("spla_cost_min_savings_ms", 0.0)
        build = bool(T_spla_rem * (1.0 + hysteresis) + min_savings <= T_base_rem)
        details.update(
            {
                "C_A_ms": C_A,
                "C_B_ms": C_B,
                "C_Z_ms_per_rank": C_Z_rank,
                "observed_pcg_ms": observed_pcg_ms,
                "observed_precond_apply_ms": observed_precond_apply_ms,
                "observed_base_precond_apply_ms": observed_base_precond_apply_ms,
                "observed_balancing_apply_ms": observed_balancing_apply_ms,
                "observed_base_setup_ms": observed_base_setup_ms,
                "T_geom_ms": T_geom,
                "T_JZ_ms": T_JZ,
                "T_AZ_ms": T_AZ,
                "T_coarse_ms": T_coarse,
                "T_pilot_ms": T_pilot,
                "base_iters": int(base_iters),
                "spla_iters": int(spla_iters),
                "T_base_ms": T_base_rem,
                "T_spla_ms": T_spla_rem,
                "T_base_total_ms": T_base_total,
                "T_spla_total_ms": T_spla_total,
                "hysteresis": hysteresis,
                "min_savings_ms": min_savings,
                "build": build,
                "reason": "predicted_speedup" if build else "predicted_setup_too_expensive",
            }
        )
        prefix = f"spla_cost_model_{stage}"
        self.state[f"{prefix}_T_base_ms"] = float(T_base_rem)
        self.state[f"{prefix}_T_spla_ms"] = float(T_spla_rem)
        self.state[f"{prefix}_T_pilot_ms"] = float(T_pilot)
        self.state[f"{prefix}_observed_precond_apply_ms"] = float(observed_precond_apply_ms)
        self.state[f"{prefix}_observed_base_precond_apply_ms"] = float(observed_base_precond_apply_ms)
        self.state[f"{prefix}_observed_balancing_apply_ms"] = float(observed_balancing_apply_ms)
        self.state[f"{prefix}_T_base_total_ms"] = float(T_base_total)
        self.state[f"{prefix}_T_spla_total_ms"] = float(T_spla_total)
        self.state[f"{prefix}_candidate_rank"] = int(candidate_rank)
        self.state[f"{prefix}_provisional_rank"] = int(rank_for_AZ)
        self.state[f"{prefix}_admitted_rank"] = int(rank_for_coarse)
        self.state[f"{prefix}_base_kind"] = str(base_kind)
        self.state[f"{prefix}_build"] = bool(build)
        self.state[f"{prefix}_reason"] = str(details["reason"])
        self.state["spla_cost_model_decision"] = "build" if build else "skip"
        self.state["spla_cost_model_stage"] = str(stage)
        self.state["spla_cost_model_base_kind"] = str(base_kind)
        self.state["spla_cost_model_T_base_ms"] = float(T_base_rem)
        self.state["spla_cost_model_T_spla_ms"] = float(T_spla_rem)
        self.state["spla_cost_model_T_pilot_ms"] = float(T_pilot)
        self.state["spla_cost_model_observed_precond_apply_ms"] = float(observed_precond_apply_ms)
        self.state["spla_cost_model_observed_base_precond_apply_ms"] = float(observed_base_precond_apply_ms)
        self.state["spla_cost_model_observed_balancing_apply_ms"] = float(observed_balancing_apply_ms)
        self.state["spla_cost_model_T_base_total_ms"] = float(T_base_total)
        self.state["spla_cost_model_T_spla_total_ms"] = float(T_spla_total)
        self.state["spla_cost_model_build"] = bool(build)
        self.state["spla_cost_model_reason"] = str(details["reason"])
        return build, details

    def _spla_certified_balancing_solve(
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
        verbose: bool,
        provs,
        caches,
        base_M_inv,
        eta_base_score: Optional[float],
        plain_M_inv=None,
        base_pilot: Optional[_HardSchurBasePilot] = None,
        plain_base_pilot: Optional[_HardSchurBasePilot] = None,
    ):
        self.state["spla_certified_controller_used"] = True
        self.state["spla_branch"] = "certified_setup"
        self._spla_set_route_label("certified_setup", certified=False)
        base_kind_initial = self._spla_record_active_base_kind()
        self.state["spla_controller_base_kind"] = str(base_kind_initial)
        self.state["spla_projected_salvage_attempted"] = False
        self.state["spla_projected_salvage_used"] = False
        self.state["spla_projected_salvage_rank"] = 0
        self.state["spla_projected_salvage_raw_rank"] = 0
        self.state["spla_projected_salvage_model_decrease"] = float("nan")
        self.state["spla_projected_salvage_residual_before"] = float("nan")
        self.state["spla_projected_salvage_residual_after"] = float("nan")
        self.state["spla_projected_salvage_rel_decrease"] = float("nan")
        self.state["spla_projected_salvage_residual_decrease"] = float("nan")
        self.state["spla_projected_salvage_residual_decrease_rel"] = float("nan")
        self.state["spla_projected_salvage_checkpoint_updated"] = False
        self.state["spla_projected_salvage_source"] = ""
        self.state["spla_projected_salvage_reason"] = "not_attempted"
        setup_t0 = time.perf_counter()
        direct_nmax = max(0, int(getattr(self, "spla_direct_nmax", 0) or 0))
        direct_eligible = bool(direct_nmax > 0 and int(n) <= direct_nmax)
        self.state["spla_controller_direct_dense_eligible"] = direct_eligible
        if direct_eligible:
            self._spla_controller_record_decision(
                "direct_dense",
                "delegate_to_linalg_dense_gate",
                n=int(n),
                spla_direct_nmax=int(direct_nmax),
            )
        cap = max(0, int(getattr(self, "spla_coarse_rank_cap", getattr(self, "spla_coarse_rank", 16)) or 0))
        candidate_cap = max(
            cap,
            int(getattr(self, "spla_global_candidate_rank_cap", max(4 * cap, cap + 16)) or 0),
        )
        candidate_cap = max(cap, min(int(n), candidate_cap)) if cap > 0 else 0
        self.state["spla_global_candidate_rank_cap_effective"] = int(candidate_cap)

        def _run_base(branch: str, route: str, *, certified: bool, reason: str):
            if (not bool(certified)) and plain_base_pilot is not None:
                return _run_plain(
                    "base_pilot_plain_pcg",
                    "base_pilot_plain_pcg",
                    reason=f"{route}:{reason}",
                )
            base_kind = self._spla_record_active_base_kind()
            self.state["spla_controller_base_kind"] = str(base_kind)
            self.state["spla_r_used"] = 0
            self._spla_record_coarse_space(None)
            self.state["spla_coarse_rank"] = 0
            self.state["spla_coarse_source"] = None
            self._spla_set_route_label(route, certified=certified, reason=reason)
            self._spla_timing_add("spla_total_setup_ms", 1e3 * (time.perf_counter() - setup_t0))
            if base_pilot is not None:
                return self._spla_return_from_base_route_pilot(
                    base_pilot,
                    A_mv,
                    b,
                    M_inv=base_M_inv,
                    n=int(n),
                    rtol=float(rtol_true),
                    atol=float(atol),
                    minit=int(minit),
                    maxit_eff=int(maxit_eff),
                    track=track,
                    verbose=verbose,
                    route=str(route),
                    reason=str(reason),
                    x0=x0,
                )
            base_result = self._spla_pcg_with_retry(
                A_mv,
                b,
                base_M_inv,
                n=n,
                x0=x0,
                rtol_eff=float(rtol_true),
                atol=atol,
                minit=minit,
                maxit_eff=maxit_eff,
                eta_score=eta_base_score,
                branch=branch,
                track=True,
                verbose=verbose,
            )
            return self._spla_retry_with_certified_ritz_if_stalled(
                A_mv,
                b,
                result=base_result,
                n=int(n),
                rtol_true=float(rtol_true),
                atol=atol,
                minit=minit,
                maxit_eff=maxit_eff,
                verbose=verbose,
                base_M_inv=base_M_inv,
                existing_spaces=[],
                rank_cap=cap,
                candidate_cap=candidate_cap,
                reason=str(reason),
                track=track,
            )

        def _run_plain(branch: str, route: str, *, reason: str):
            self.state["spla_branch"] = str(branch)
            self.state["spla_r_used"] = 0
            self._spla_record_coarse_space(None)
            self.state["spla_coarse_rank"] = 0
            self.state["spla_coarse_source"] = None
            self._spla_set_route_label(str(route), certified=False, reason=str(reason))
            self._spla_timing_add("spla_total_setup_ms", 1e3 * (time.perf_counter() - setup_t0))
            if plain_base_pilot is not None:
                return self._spla_return_from_base_route_pilot(
                    plain_base_pilot,
                    A_mv,
                    b,
                    M_inv=plain_M_inv,
                    n=int(n),
                    rtol=float(rtol_true),
                    atol=float(atol),
                    minit=int(minit),
                    maxit_eff=int(maxit_eff),
                    track=track,
                    verbose=verbose,
                    route=str(route),
                    reason=str(reason),
                    x0=x0,
                )
            with self._spla_off():
                return self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=plain_M_inv,
                    n=n,
                    x0=x0,
                    rtol=float(rtol_true),
                    atol=atol,
                    minit=minit,
                    maxit=maxit_eff,
                    track=track,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )

        def _maybe_try_hard(reason: str):
            if not bool(getattr(self, "spla_unified_controller_enable", True)):
                return None
            if not bool(getattr(self, "spla_hard_schur_enable", False)):
                return None
            break_hard_decline_cooldown = (
                int(self._spla_cooldown_break_base_iters()) > 0
                and int(self._spla_last_base_pcg_iterations()) >= int(self._spla_cooldown_break_base_iters())
            )
            if (not bool(break_hard_decline_cooldown)) and self._spla_consume_hard_schur_decline_cooldown(n=int(n)):
                self._spla_hard_schur_fail("cost_model_decline_cooldown")
                self._spla_controller_record_decision(
                    "hard_escalation",
                    "skip_cooldown",
                    reason=str(reason),
                    remaining=int(self.state.get("spla_hard_schur_decline_cooldown_remaining", 0) or 0),
                )
                return None
            if bool(break_hard_decline_cooldown):
                self._spla_clear_hard_schur_decline_cooldown()
                self.state["spla_hard_schur_cooldown_break_reason"] = "base_pcg_iterations"
            hard_x0 = base_pilot.x if base_pilot is not None else x0
            hard_maxit = int(maxit_eff)
            hard_minit = int(minit)
            if base_pilot is not None:
                hard_maxit = max(1, int(maxit_eff) - max(0, int(base_pilot.iterations)))
                hard_minit = 0
            self._spla_controller_record_decision(
                "hard_escalation",
                "consider",
                reason=str(reason),
                base_pilot_used=base_pilot is not None,
                base_estimated_iterations=(
                    int(base_pilot.estimated_total_iterations) if base_pilot is not None else int(self._spla_last_base_pcg_iterations())
                ),
            )
            out = self._spla_try_hard_schur_solve(
                A_mv,
                b,
                n=int(n),
                x0=hard_x0,
                rtol_true=float(rtol_true),
                atol=float(atol),
                minit=int(hard_minit),
                maxit_eff=int(hard_maxit),
                track=track,
                base_M_inv=base_M_inv,
                provs=provs,
                caches=caches,
            )
            if out is None:
                self._spla_controller_record_decision(
                    "hard_escalation",
                    "decline",
                    reason=str(self.state.get("spla_hard_schur_fallback_reason", "hard_unavailable")),
                )
            return out

        base_certified, base_cert_reason, base_cert_details = self._spla_certified_base_decision()
        self.state["spla_certified_base_available"] = bool(base_cert_details.get("available", False))
        self.state["spla_certified_base_tau"] = float(base_cert_details.get("tau", self._spla_controller_tau()) or 0.0)
        self.state["spla_certified_base_rho_lev"] = base_cert_details.get("rho_lev", None)
        self.state["spla_certified_base_reason"] = str(base_cert_reason)
        if base_certified:
            self._spla_controller_record_decision(
                "certified_base",
                "skip_spla",
                reason=base_cert_reason,
                **base_cert_details,
            )
            return _run_base(
                "certified_base",
                "certified_block_base",
                certified=True,
                reason=base_cert_reason,
            )
        self._spla_controller_record_decision(
            "certified_base",
            "continue",
            reason=base_cert_reason,
            **base_cert_details,
        )

        if (
            bool(getattr(self, "spla_unified_controller_enable", True))
            and bool(getattr(self, "spla_optimistic_cheap_first_line_enable", True))
            and not bool(self._spla_optimistic_bootstrap_active())
        ):
            try:
                actual_iter_slack = max(1.0, float(getattr(self, "spla_optimistic_actual_iter_slack", 1.5) or 1.5))
            except Exception:
                actual_iter_slack = 1.5
            try:
                actual_win_margin = max(0.0, float(getattr(self, "spla_optimistic_actual_win_margin", 0.20) or 0.0))
            except Exception:
                actual_win_margin = 0.20
            try:
                actual_base_hist = int(self._spla_last_base_pcg_iterations())
            except Exception:
                actual_base_hist = 0
            try:
                last_optimistic_hist = int(getattr(self, "_last_optimistic_pcg_its", 0) or 0)
            except Exception:
                last_optimistic_hist = 0
            try:
                last_optimistic_ms = float(getattr(self, "_last_optimistic_route_ms", 0.0) or 0.0)
            except Exception:
                last_optimistic_ms = 0.0
            try:
                last_base_ms = float(getattr(self, "_last_base_route_ms", 0.0) or 0.0)
            except Exception:
                last_base_ms = 0.0
            try:
                cooldown = int(getattr(self, "_spla_optimistic_off_cooldown_remaining", 0) or 0)
            except Exception:
                cooldown = 0
            try:
                lease = int(getattr(self, "_spla_optimistic_on_lease_remaining", 0) or 0)
            except Exception:
                lease = 0
            break_iters = max(0, int(getattr(self, "spla_optimistic_cooldown_break_base_iters", 128) or 0))
            base_est = max(
                int(actual_base_hist),
                int(base_pilot.estimated_total_iterations) if base_pilot is not None else 0,
                int(plain_base_pilot.estimated_total_iterations) if plain_base_pilot is not None else 0,
            )
            preproposal_reason = ""
            if (
                int(last_optimistic_hist) > 0
                and int(actual_base_hist) > 0
                and float(last_optimistic_hist) > float(actual_iter_slack) * float(actual_base_hist)
            ):
                preproposal_reason = "skip_last_actual_slower_than_base"
            elif (
                int(last_optimistic_hist) > 0
                and int(actual_base_hist) > 0
                and float(last_optimistic_hist) > (1.0 - float(actual_win_margin)) * float(actual_base_hist)
            ):
                preproposal_reason = "skip_last_actual_not_faster_than_base"
            elif (
                float(last_optimistic_ms) > 0.0
                and float(last_base_ms) > 0.0
                and float(last_optimistic_ms) > (1.0 - float(actual_win_margin)) * float(last_base_ms)
            ):
                preproposal_reason = "skip_last_actual_not_faster_than_base_wall"
            elif cooldown > 0 and lease <= 0 and not (break_iters > 0 and base_est >= break_iters):
                preproposal_reason = "skip_cooldown"
            if preproposal_reason:
                self.state["spla_optimistic_decision"] = str(preproposal_reason)
                self.state["spla_optimistic_preproposal_skip"] = True
                self._spla_controller_record_decision(
                    "optimistic_preproposal",
                    "skip_spla",
                    reason=str(preproposal_reason),
                    last_optimistic_iterations=int(last_optimistic_hist),
                    base_actual_history_iters=int(actual_base_hist),
                    last_optimistic_ms=float(last_optimistic_ms),
                    last_base_ms=float(last_base_ms),
                    cooldown_remaining=int(cooldown),
                )
                return _run_plain(
                    "optimistic_preproposal_plain_pcg",
                    "optimistic_preproposal_plain_pcg",
                    reason=str(preproposal_reason),
                )

        recycled_candidates = self._spla_recycled_candidate_space(A_mv, b, int(n))
        pilot_candidates = self._spla_current_pilot_candidate_space(
            b,
            int(n),
            x0=x0,
            base_pilot=base_pilot,
        )
        broad_ritz_candidates = self._spla_broad_ritz_candidate_space(
            A_mv,
            b,
            int(n),
            provs=provs,
            caches=caches,
            rank_cap=candidate_cap,
        )
        residual_candidates = None
        if self._spla_total_candidate_rank([broad_ritz_candidates, recycled_candidates, pilot_candidates]) > 0:
            residual_candidates = self._spla_preconditioned_residual_candidate_space(
                b,
                int(n),
                base_M_inv=base_M_inv,
            )
        else:
            self.state["spla_preconditioned_residual_candidate_rank"] = 0
            self.state["spla_preconditioned_residual_candidate_reason"] = "no_primary_proposal_source"
        cheap_proposal_spaces = [
            broad_ritz_candidates,
            recycled_candidates,
            pilot_candidates,
            residual_candidates,
        ]
        cheap_first_line_attempted = False
        cheap_candidate_rank = self._spla_total_candidate_rank(cheap_proposal_spaces)
        if (
            bool(getattr(self, "spla_unified_controller_enable", True))
            and bool(getattr(self, "spla_optimistic_cheap_first_line_enable", True))
            and (base_pilot is not None or plain_base_pilot is not None)
            and int(cheap_candidate_rank) > 0
        ):
            cheap_first_line_attempted = True
            trust_easy = bool(self.state.get("spla_base_pilot_trustworthy_easy", False))
            cheap_cap = cap if cap > 0 else max(1, min(int(candidate_cap), int(getattr(self, "spla_coarse_rank", 16) or 16)))
            broad_ritz_coarse = self.state.get("_spla_broad_ritz_last_coarse_space", None)
            if (
                isinstance(broad_ritz_coarse, CoarseSpace)
                and torch.is_tensor(broad_ritz_coarse.Z)
                and torch.is_tensor(broad_ritz_coarse.AZ)
                and broad_ritz_coarse.Z.dim() == 2
                and broad_ritz_coarse.AZ.shape == broad_ritz_coarse.Z.shape
                and int(broad_ritz_coarse.Z.shape[0]) == int(n)
                and broad_ritz_coarse.Z.numel() > 0
            ):
                heuristic_coarse = self._spla_truncate_coarse_space(broad_ritz_coarse, int(cheap_cap))
                heuristic_rank_direct = self._spla_candidate_space_rank(heuristic_coarse)
                self.state["spla_heuristic_proposal_reason"] = None if heuristic_rank_direct > 0 else "empty_broad_ritz_coarse"
                self.state["spla_heuristic_proposal_union_raw_rank"] = int(broad_ritz_coarse.Z.shape[1])
                self.state["spla_heuristic_proposal_retained_rank"] = int(heuristic_rank_direct)
                self.state["spla_heuristic_proposal_retained_rank_by_source"] = (
                    {"broad_ritz_recycle": int(heuristic_rank_direct)} if heuristic_rank_direct > 0 else {}
                )
                self.state["spla_heuristic_proposal_component_hygiene_cols_by_source"] = {
                    "ritz_curvature": int(broad_ritz_coarse.Z.shape[1])
                }
                self.state["spla_heuristic_proposal_source_hygiene_cols_by_source"] = {
                    "broad_ritz_recycle": int(broad_ritz_coarse.Z.shape[1])
                }
                self.state["spla_heuristic_proposal_hygiene_cols"] = int(broad_ritz_coarse.Z.shape[1])
                self.state["spla_heuristic_proposal_used_broad_ritz_coarse"] = True
            else:
                self.state["spla_heuristic_proposal_used_broad_ritz_coarse"] = False
                heuristic_coarse = self._spla_heuristic_proposal_coarse_space(
                    A_mv,
                    b,
                    cheap_proposal_spaces,
                    rank_cap=int(cheap_cap),
                    source="optimistic_cheap_first_line_heuristic",
                )
            heuristic_rank = self._spla_candidate_space_rank(heuristic_coarse)
            self._spla_controller_record_decision(
                "optimistic_cheap_first_line",
                "continue" if heuristic_rank > 0 else "skip_spla",
                rank=int(heuristic_rank),
                raw_rank=int(cheap_candidate_rank),
                reason=self.state.get("spla_heuristic_proposal_reason", None),
                source_counts=dict(self.state.get("spla_heuristic_proposal_retained_rank_by_source", {}) or {}),
                trustworthy_base_easy=bool(trust_easy),
            )
            if heuristic_rank > 0:
                checkpoint_pilot = base_pilot if base_pilot is not None else plain_base_pilot
                salvage = self._spla_try_projected_salvage(
                    A_mv,
                    b,
                    heuristic_coarse,
                    x_checkpoint=checkpoint_pilot.x if checkpoint_pilot is not None else x0,
                    rtol=float(rtol_true),
                    atol=float(atol),
                    max_rank=max(0, int(getattr(self, "spla_projected_salvage_rank_cap", 32) or 0)),
                    source=str(getattr(heuristic_coarse, "source", "optimistic_cheap_first_line_heuristic")),
                )
                if salvage is not None:
                    elapsed_base = float(checkpoint_pilot.elapsed_ms) if checkpoint_pilot is not None else 0.0
                    iterations = int(checkpoint_pilot.iterations) if checkpoint_pilot is not None else 0
                    estimated_total = (
                        int(checkpoint_pilot.estimated_total_iterations)
                        if checkpoint_pilot is not None
                        else int(iterations)
                    )
                    salvaged_pilot = _HardSchurBasePilot(
                        x=salvage.x,
                        iterations=int(iterations),
                        residual_norm=float(salvage.residual_norm),
                        initial_residual_norm=(
                            float(checkpoint_pilot.initial_residual_norm)
                            if checkpoint_pilot is not None
                            else float(salvage.initial_residual_norm)
                        ),
                        target_norm=float(salvage.target_norm),
                        estimated_total_iterations=int(estimated_total),
                        converged=bool(float(salvage.residual_norm) <= float(salvage.target_norm)),
                        elapsed_ms=float(elapsed_base) + float(salvage.elapsed_ms),
                    )
                    if base_pilot is not None:
                        base_pilot = replace(
                            base_pilot,
                            x=salvage.x,
                            residual_norm=float(salvage.residual_norm),
                            target_norm=float(salvage.target_norm),
                            converged=bool(float(salvage.residual_norm) <= float(salvage.target_norm)),
                            elapsed_ms=float(base_pilot.elapsed_ms) + float(salvage.elapsed_ms),
                        )
                    else:
                        base_pilot = salvaged_pilot
                    if plain_base_pilot is not None:
                        plain_base_pilot = replace(
                            plain_base_pilot,
                            x=salvage.x,
                            residual_norm=float(salvage.residual_norm),
                            target_norm=float(salvage.target_norm),
                            converged=bool(float(salvage.residual_norm) <= float(salvage.target_norm)),
                            elapsed_ms=float(plain_base_pilot.elapsed_ms) + float(salvage.elapsed_ms),
                        )
                    else:
                        plain_base_pilot = salvaged_pilot
                    x0 = salvage.x
                    self.state["spla_projected_salvage_checkpoint_updated"] = True
                    self._spla_controller_record_decision(
                        "projected_salvage",
                        "accepted_checkpoint",
                        rank=int(salvage.rank),
                        raw_rank=int(salvage.raw_rank),
                        residual_before=float(salvage.initial_residual_norm),
                        residual_after=float(salvage.residual_norm),
                        rel_decrease=float(salvage.rel_decrease),
                        source=str(salvage.source),
                    )
                heuristic_base_M_inv = base_M_inv
                if bool(self.state.get("spla_heuristic_proposal_used_broad_ritz_coarse", False)):
                    stored_ritz_base = self.state.get("_spla_broad_ritz_last_base_precond", None)
                    if callable(stored_ritz_base):
                        heuristic_base_M_inv = stored_ritz_base
                        self.state["spla_heuristic_proposal_base_precond_source"] = "ritz_diagonal_base"
                    else:
                        self.state["spla_heuristic_proposal_base_precond_source"] = "active_base"
                else:
                    self.state["spla_heuristic_proposal_base_precond_source"] = "active_base"
                heuristic_precond = self._spla_make_balancing_precond(A_mv, heuristic_base_M_inv, heuristic_coarse)
                if heuristic_precond is not None:
                    self._spla_record_coarse_space(heuristic_coarse)
                    self._spla_set_route_label(
                        "optimistic_ritz_recycle_balancing",
                        certified=False,
                        reason="optimistic_cheap_first_line_heuristic",
                    )
                    self._spla_timing_add("spla_total_setup_ms", 1e3 * (time.perf_counter() - setup_t0))
                    optimistic_result = self._spla_run_optimistic_route_selection(
                        A_mv,
                        b,
                        n=int(n),
                        x0=x0,
                        base_precond=base_M_inv,
                        optimistic_precond=heuristic_precond,
                        base_pilot=base_pilot if base_pilot is not None else plain_base_pilot,
                        rtol=float(rtol_true),
                        atol=float(atol),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        optimistic_route="optimistic_ritz_recycle_balancing",
                        optimistic_certified=False,
                        trustworthy_base_easy=bool(trust_easy),
                        eta_score=eta_base_score,
                    )
                    if optimistic_result is not None:
                        return optimistic_result
                    decision = str(self.state.get("spla_optimistic_decision", "") or "")
                    if decision in {
                        "declined_base_one_step_won",
                        "declined_base_race_won",
                        "declined_base_race_won_no_cooldown",
                        "declined_watchdog_base_faster",
                        "skip_last_actual_slower_than_base",
                        "skip_last_actual_not_faster_than_base",
                        "skip_last_actual_not_faster_than_base_wall",
                        "skip_cooldown",
                    }:
                        self._spla_controller_record_decision(
                            "optimistic_cheap_first_line",
                            "skip_expensive",
                            reason=decision,
                            raw_rank=int(cheap_candidate_rank),
                            rank=int(heuristic_rank),
                        )
                        return _run_plain(
                            "optimistic_declined_plain_pcg",
                            "optimistic_declined_plain_pcg",
                            reason=decision,
                        )
                else:
                    self._spla_controller_record_decision(
                        "optimistic_cheap_first_line",
                        "skip_spla",
                        reason=str(self.state.get("spla_balancing_fallback", "balancing_unavailable")),
                        rank=int(heuristic_rank),
                    )

        rank_zero_preflight = bool(self.state.get("spla_collision_preflight_rank_zero_base_requested", False))
        if rank_zero_preflight:
            collision_candidates = None
            self.state["spla_collision_unavailable_reason"] = str(
                self.state.get("spla_collision_preflight_reason", "no_collision_candidates")
                or "no_collision_candidates"
            )
        else:
            collision_override = self.__dict__.get("_spla_build_collision_coarse_space", None)
            if callable(collision_override):
                collision_candidates = collision_override(
                    A_mv,
                    b,
                    provs,
                    caches,
                    force=True,
                    rank_cap=candidate_cap,
                )
            else:
                collision_candidates = self._spla_build_collision_candidate_space(
                    A_mv,
                    b,
                    provs,
                    caches,
                    force=True,
                    rank_cap=candidate_cap,
                )
        if residual_candidates is None and self._spla_total_candidate_rank([collision_candidates]) > 0:
            residual_candidates = self._spla_preconditioned_residual_candidate_space(
                b,
                int(n),
                base_M_inv=base_M_inv,
            )
        proposal_spaces = [
            broad_ritz_candidates,
            recycled_candidates,
            pilot_candidates,
            residual_candidates,
            collision_candidates,
        ]
        candidate_rank = self._spla_total_candidate_rank(proposal_spaces)
        provisional_rank = max(
            int(candidate_rank),
            int(self.state.get("spla_projected_provisional_rank", 0) or 0),
            int(self.state.get("spla_recycled_projected_provisional_rank", 0) or 0),
            int(self.state.get("spla_ritz_projected_provisional_rank", 0) or 0),
        )
        proposal_source_counts, proposal_component_counts = self._spla_candidate_source_column_counts(proposal_spaces)
        self.state["spla_proposal_candidate_cols_by_source"] = dict(proposal_source_counts)
        self.state["spla_proposal_candidate_cols_by_component"] = dict(proposal_component_counts)
        self.state["spla_controller_candidate_rank"] = int(candidate_rank)
        self.state["spla_controller_provisional_rank"] = int(provisional_rank)
        if candidate_rank <= 0 or provisional_rank <= 0:
            reason = str(
                self.state.get(
                    "spla_collision_unavailable_reason",
                    "no_collision_or_recycled_candidates",
                )
            )
            self._spla_controller_record_decision(
                "candidate_screen",
                "skip_spla",
                reason=reason,
                candidate_rank=int(candidate_rank),
                provisional_rank=int(provisional_rank),
            )
            if (
                not bool(getattr(self, "spla_generic_ritz_fallback", True))
                and not bool(getattr(self, "spla_recycle_enable", False))
            ):
                hard_result = _maybe_try_hard(reason)
                if hard_result is not None:
                    return hard_result
                return _run_plain(
                    "no_candidate_plain_pcg",
                    "no_candidate_plain_pcg",
                    reason=reason,
                )
            active_base_kind = self._spla_record_active_base_kind()
            hard_result = _maybe_try_hard(reason)
            if hard_result is not None:
                return hard_result
            route = "certified_block_base" if base_certified else (
                "exact_block_base" if active_base_kind == "exact_segment_block" else "heuristic_block_base_fallback"
            )
            return _run_base(
                "certified_base_no_candidates" if base_certified else (
                    "exact_block_base_no_candidates"
                    if active_base_kind == "exact_segment_block"
                    else "certified_base_fallback"
                ),
                route,
                certified=base_certified,
                reason=reason,
            )
        self._spla_controller_record_decision(
            "candidate_screen",
            "continue",
            candidate_rank=int(candidate_rank),
            provisional_rank=int(provisional_rank),
            r_tau_Z_lambda=self.state.get("spla_projected_r_tau_Z_lambda", None),
        )

        if (
            bool(getattr(self, "spla_unified_controller_enable", True))
            and bool(getattr(self, "spla_optimistic_cheap_first_line_enable", True))
            and (base_pilot is not None or plain_base_pilot is not None)
            and not bool(cheap_first_line_attempted)
        ):
            trust_easy = bool(self.state.get("spla_base_pilot_trustworthy_easy", False))
            cheap_cap = cap if cap > 0 else max(1, min(int(candidate_cap), int(getattr(self, "spla_coarse_rank", 16) or 16)))
            heuristic_coarse = self._spla_heuristic_proposal_coarse_space(
                A_mv,
                b,
                proposal_spaces,
                rank_cap=int(cheap_cap),
                source="optimistic_first_line_heuristic",
            )
            heuristic_rank = self._spla_candidate_space_rank(heuristic_coarse)
            self._spla_controller_record_decision(
                "optimistic_first_line",
                "continue" if heuristic_rank > 0 else "skip_spla",
                rank=int(heuristic_rank),
                reason=self.state.get("spla_heuristic_proposal_reason", None),
                source_counts=dict(self.state.get("spla_heuristic_proposal_retained_rank_by_source", {}) or {}),
                trustworthy_base_easy=bool(trust_easy),
            )
            if heuristic_rank > 0:
                heuristic_precond = self._spla_make_balancing_precond(A_mv, base_M_inv, heuristic_coarse)
                if heuristic_precond is not None:
                    self._spla_record_coarse_space(heuristic_coarse)
                    self._spla_set_route_label(
                        "optimistic_ritz_recycle_balancing",
                        certified=False,
                        reason="optimistic_first_line_heuristic",
                    )
                    self._spla_timing_add("spla_total_setup_ms", 1e3 * (time.perf_counter() - setup_t0))
                    optimistic_result = self._spla_run_optimistic_route_selection(
                        A_mv,
                        b,
                        n=int(n),
                        x0=x0,
                        base_precond=base_M_inv,
                        optimistic_precond=heuristic_precond,
                        base_pilot=base_pilot if base_pilot is not None else plain_base_pilot,
                        rtol=float(rtol_true),
                        atol=float(atol),
                        maxit_eff=int(maxit_eff),
                        track=track,
                        verbose=verbose,
                        optimistic_route="optimistic_ritz_recycle_balancing",
                        optimistic_certified=False,
                        trustworthy_base_easy=bool(trust_easy),
                        eta_score=eta_base_score,
                    )
                    if optimistic_result is not None:
                        return optimistic_result
                else:
                    self._spla_controller_record_decision(
                        "optimistic_first_line",
                        "skip_spla",
                        reason=str(self.state.get("spla_balancing_fallback", "balancing_unavailable")),
                        rank=int(heuristic_rank),
                    )

        build_pre_cert, pre_cost = self._spla_controller_cost_decision(
            stage="pre_certification",
            candidate_rank=int(candidate_rank),
            provisional_rank=int(provisional_rank),
            admitted_rank=None,
            maxit_eff=int(maxit_eff),
            eta_base_score=eta_base_score,
        )
        self._spla_controller_record_decision(
            "cost_pre_certification",
            "continue" if build_pre_cert else "skip_spla",
            **pre_cost,
        )
        if not build_pre_cert:
            self._spla_arm_cost_skip_cooldown(
                n=int(n),
                reason=str(pre_cost.get("reason", "predicted_setup_too_expensive")),
            )
            hard_result = _maybe_try_hard(str(pre_cost.get("reason", "predicted_setup_too_expensive")))
            if hard_result is not None:
                return hard_result
            cost_reason = str(pre_cost.get("reason", "predicted_setup_too_expensive"))
            if base_certified:
                return _run_base(
                    "cost_skipped_base",
                    "cost_skipped_block_base",
                    certified=True,
                    reason=cost_reason,
                )
            return _run_plain(
                "cost_skipped_plain_pcg",
                "cost_skipped_plain_pcg",
                reason=cost_reason,
            )

        coarse = self._spla_joint_certify_coarse_candidates(
            A_mv,
            b,
            proposal_spaces,
            rank_cap=cap,
            source="unified_proposal_bank",
        )
        source_counts = dict(self.state.get("spla_joint_projected_selected_source_counts", {}) or {})
        active_recycle_sources = set(str(s) for s in (self.state.get("spla_recycle_sources", ()) or ()))
        self.state["spla_recycled_retained_rank"] = int(
            sum(
                int(v)
                for k, v in source_counts.items()
                if str(k) in {"accepted_coarse", "accepted_pcg", "accepted_step", "recycled"}
                or str(k) in active_recycle_sources
                or "recycled" in str(k)
            )
        )
        self._spla_record_coarse_space(coarse)
        admitted_rank = self._spla_candidate_space_rank(coarse)
        self._spla_controller_record_decision(
            "joint_certification",
            "continue" if admitted_rank > 0 else "skip_spla",
            admitted_rank=int(admitted_rank),
            rejection_counts=dict(self.state.get("spla_joint_projected_rejection_counts", {}) or {}),
            reason=self.state.get("spla_joint_certification_unavailable_reason", None),
        )
        if admitted_rank <= 0:
            heuristic_coarse = self._spla_heuristic_proposal_coarse_space(
                A_mv,
                b,
                proposal_spaces,
                rank_cap=cap,
            )
            heuristic_rank = self._spla_candidate_space_rank(heuristic_coarse)
            self._spla_controller_record_decision(
                "heuristic_proposal_balancing",
                "continue" if heuristic_rank > 0 else "skip_spla",
                rank=int(heuristic_rank),
                reason=self.state.get("spla_heuristic_proposal_reason", None),
                source_counts=dict(self.state.get("spla_heuristic_proposal_retained_rank_by_source", {}) or {}),
            )
            if heuristic_rank > 0:
                heuristic_precond = self._spla_make_balancing_precond(A_mv, base_M_inv, heuristic_coarse)
                if heuristic_precond is not None:
                    self._spla_record_coarse_space(heuristic_coarse)
                    self._spla_set_route_label(
                        "optimistic_ritz_recycle_balancing",
                        certified=False,
                        reason="heuristic_proposal_span",
                    )
                    if bool(getattr(self, "spla_unified_controller_enable", True)):
                        self._spla_timing_add("spla_total_setup_ms", 1e3 * (time.perf_counter() - setup_t0))
                        optimistic_result = self._spla_run_optimistic_route_selection(
                            A_mv,
                            b,
                            n=int(n),
                            x0=x0,
                            base_precond=base_M_inv,
                            optimistic_precond=heuristic_precond,
                            base_pilot=base_pilot,
                            rtol=float(rtol_true),
                            atol=float(atol),
                            maxit_eff=int(maxit_eff),
                            track=track,
                            verbose=verbose,
                            optimistic_route="optimistic_ritz_recycle_balancing",
                            optimistic_certified=False,
                            trustworthy_base_easy=bool(self.state.get("spla_base_pilot_trustworthy_easy", False)),
                            eta_score=eta_base_score,
                        )
                        if optimistic_result is not None:
                            return optimistic_result
                    else:
                        self._spla_controller_record_decision(
                            "heuristic_proposal_balancing",
                            "skip_spla",
                            reason="unified_controller_disabled",
                        )
                else:
                    self._spla_controller_record_decision(
                        "heuristic_proposal_balancing",
                        "skip_spla",
                        reason=str(self.state.get("spla_balancing_fallback", "balancing_unavailable")),
                    )
            active_base_kind = self._spla_record_active_base_kind()
            hard_result = _maybe_try_hard(
                str(self.state.get("spla_joint_certification_unavailable_reason", "no_projected_modes_admitted"))
            )
            if hard_result is not None:
                return hard_result
            return _run_base(
                "certified_base_no_admitted_modes" if base_certified else "certified_base_fallback",
                "certified_block_base" if base_certified else (
                    "exact_block_base" if active_base_kind == "exact_segment_block" else "heuristic_block_base_fallback"
                ),
                certified=base_certified,
                reason=str(self.state.get("spla_joint_certification_unavailable_reason", "no_projected_modes_admitted")),
            )

        build_post_cert, post_cost = self._spla_controller_cost_decision(
            stage="post_certification",
            candidate_rank=int(candidate_rank),
            provisional_rank=int(provisional_rank),
            admitted_rank=int(admitted_rank),
            maxit_eff=int(maxit_eff),
            eta_base_score=eta_base_score,
        )
        self._spla_controller_record_decision(
            "cost_post_certification",
            "continue" if build_post_cert else "skip_spla",
            **post_cost,
        )
        if not build_post_cert:
            self._spla_arm_cost_skip_cooldown(
                n=int(n),
                reason=str(post_cost.get("reason", "predicted_setup_too_expensive")),
            )
            hard_result = _maybe_try_hard(str(post_cost.get("reason", "predicted_setup_too_expensive")))
            if hard_result is not None:
                return hard_result
            cost_reason = str(post_cost.get("reason", "predicted_setup_too_expensive"))
            if base_certified:
                return _run_base(
                    "cost_skipped_base_after_certification",
                    "cost_skipped_block_base",
                    certified=True,
                    reason=cost_reason,
                )
            return _run_plain(
                "cost_skipped_plain_pcg_after_certification",
                "cost_skipped_plain_pcg",
                reason=cost_reason,
            )

        precond = self._spla_make_balancing_precond(A_mv, base_M_inv, coarse)
        self._spla_timing_add("spla_total_setup_ms", 1e3 * (time.perf_counter() - setup_t0))
        branch = "certified_balancing" if precond is not None else "certified_base"
        balancing_base_kind = self._spla_record_active_base_kind()
        self.state["spla_balancing_base_kind"] = str(balancing_base_kind)
        self.state["spla_controller_base_kind"] = str(balancing_base_kind)
        if precond is not None:
            coarse_source = str(coarse.source if isinstance(coarse, CoarseSpace) else "")
            selected_sources = tuple(str(k) for k in dict(source_counts).keys())
            component_sources = tuple(str(s) for s in (dict(coarse.metadata or {}).get("component_sources", ()) or ()))
            source_signal = "|".join((coarse_source,) + selected_sources + component_sources).lower()
            if "ritz" in source_signal:
                route = "generic_ritz_balancing"
            elif "collision" in source_signal:
                route = "analytic_collision_balancing"
            elif (
                "recycled" in source_signal
                or "accepted_" in source_signal
                or "pilot" in source_signal
                or "preconditioned_residual" in source_signal
            ):
                route = "analytic_collision_recycled_balancing"
            else:
                route = "analytic_collision_balancing"
            self._spla_set_route_label(route, certified=True, reason=coarse_source)
            self._spla_controller_record_decision(
                "balancing_setup",
                "build_spla",
                rank=int(admitted_rank),
                route=route,
                source=coarse_source,
                base_kind=self._spla_active_base_kind(),
            )
            if bool(getattr(self, "spla_unified_controller_enable", True)):
                optimistic_result = self._spla_run_optimistic_route_selection(
                    A_mv,
                    b,
                    n=int(n),
                    x0=x0,
                    base_precond=base_M_inv,
                    optimistic_precond=precond,
                    base_pilot=base_pilot,
                    rtol=float(rtol_true),
                    atol=float(atol),
                    maxit_eff=int(maxit_eff),
                    track=track,
                    verbose=verbose,
                    optimistic_route=str(route),
                    optimistic_certified=True,
                    trustworthy_base_easy=bool(self.state.get("spla_base_pilot_trustworthy_easy", False)),
                    eta_score=eta_base_score,
                )
                if optimistic_result is not None:
                    return optimistic_result
                hard_result = _maybe_try_hard("optimistic_declined")
                if hard_result is not None:
                    return hard_result
                return _run_base(
                    "optimistic_declined_base",
                    "optimistic_declined_block_base",
                    certified=False,
                    reason=str(self.state.get("spla_optimistic_decision", "optimistic_declined")),
                )
        else:
            fallback_reason = str(self.state.get("spla_balancing_fallback", "no_certified_coarse_space"))
            self._spla_controller_record_decision(
                "balancing_setup",
                "skip_spla",
                reason=fallback_reason,
                rank=int(admitted_rank),
            )
            self._spla_set_route_label(
                "heuristic_block_base_fallback",
                certified=False,
                reason=fallback_reason,
            )
            hard_result = _maybe_try_hard(fallback_reason)
            if hard_result is not None:
                return hard_result
        x0_run = self._spla_balancing_correct_x0(A_mv, b, x0, precond) if precond is not None else x0
        result = self._spla_pcg_with_retry(
            A_mv,
            b,
            precond if precond is not None else base_M_inv,
            n=n,
            x0=x0_run,
            rtol_eff=float(rtol_true),
            atol=atol,
            minit=minit,
            maxit_eff=maxit_eff,
            eta_score=None,
            branch=branch,
            track=True,
            verbose=verbose,
        )
        return self._spla_retry_with_certified_ritz_if_stalled(
            A_mv,
            b,
            result=result,
            n=int(n),
            rtol_true=float(rtol_true),
            atol=atol,
            minit=minit,
            maxit_eff=maxit_eff,
            verbose=verbose,
            base_M_inv=base_M_inv,
            existing_spaces=proposal_spaces,
            rank_cap=cap,
            candidate_cap=candidate_cap,
            reason="stall",
            track=track,
        )
