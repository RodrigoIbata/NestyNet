# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Timing, status, and directional diagnostics for the SPLA solver."""

from __future__ import annotations

import contextlib
import hashlib
import math
import time
import warnings
from typing import Mapping, Optional, Sequence

import torch

from nestynet.optimizer import registry
from nestynet.optimizer.predictive_lm.spla_overlap import _is_mixture_spla_cache
from nestynet.optimizer.predictive_lm.spla_spectral import (
    ProjectedCandidateCache,
    build_projected_candidate_cache,
    projected_candidate_screen_from_cache,
)

Tensor = torch.Tensor


class _SPLADiagnosticsMixin:
    """Private implementation mixin for SPLA diagnostics and projected screens."""

    _SPLA_TIMING_KEYS = (
        "spla_quality_rhs_ms",
        "spla_quality_probe_ms",
        "spla_ritz_setup_ms",
        "spla_base_precond_setup_ms",
        "spla_collision_detection_ms",
        "spla_jz0_product_ms",
        "spla_full_AZ_product_ms",
        "spla_projected_certification_ms",
        "spla_coarse_factor_ms",
        "spla_precond_setup_ms",
        "spla_precond_apply_ms",
        "spla_base_precond_apply_ms",
        "spla_balancing_apply_ms",
        "spla_pilot_pcg_ms",
        "spla_pcg_ms",
        "spla_total_setup_ms",
        "spla_direct_factorization_ms",
        "spla_optimistic_one_step_ms",
        "spla_optimistic_race_ms",
        "spla_optimistic_watchdog_ms",
        "spla_projected_salvage_ms",
        "spla_final_residual_ms",
        "spla_hard_schur_assembly_ms",
        "spla_hard_schur_undamped_assembly_ms",
        "spla_hard_schur_damping_refactor_ms",
        "spla_hard_schur_factor_ms",
        "spla_hard_block_pilot_ms",
        "spla_hard_block_pcg_ms",
        "spla_hard_schur_rhs_reduction_ms",
        "spla_hard_schur_ritz_setup_ms",
        "spla_hard_schur_complement_precond_setup_ms",
        "spla_hard_schur_matvec_ms",
        "spla_hard_schur_pcg_ms",
        "spla_hard_schur_reconstruction_ms",
        "spla_hard_schur_full_residual_ms",
    )

    def _spla_timing_reset_last(self) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        for key in self._SPLA_TIMING_KEYS:
            state[f"{key}_last"] = 0.0
            state.setdefault(f"{key}_total", 0.0)

    def _spla_timing_add(self, key: str, elapsed_ms: float) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        try:
            value = float(elapsed_ms)
        except Exception:
            return
        if not math.isfinite(value):
            return
        state[f"{key}_last"] = float(state.get(f"{key}_last", 0.0) or 0.0) + value
        state[f"{key}_total"] = float(state.get(f"{key}_total", 0.0) or 0.0) + value

    @contextlib.contextmanager
    def _spla_timed(self, key: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._spla_timing_add(key, 1e3 * (time.perf_counter() - t0))

    def _spla_timed_precond(self, precond):
        if precond is None:
            return None
        if bool(getattr(precond, "_spla_times_own_apply", False)):
            return precond
        outer = self

        class _TimedPrecond:
            def __init__(self, inner):
                self.inner = inner

            def __call__(self, X):
                with outer._spla_timed("spla_precond_apply_ms"):
                    with outer._spla_timed("spla_base_precond_apply_ms"):
                        return outer._precond_apply_raw(self.inner, X)

            def matvec(self, X):
                return self(X)

        return _TimedPrecond(precond)

    def _spla_status_for_route(
        self,
        route: str,
        *,
        certified: bool = False,
    ) -> tuple[str, str]:
        route_l = str(route or "").lower()
        if route_l == "hard_block_pcg" or "hard_block" in route_l:
            return "none", "hard_block"
        if route_l.startswith("hard_schur") or "hard_schur" in route_l:
            return "none", "hard_schur_exact_elimination"
        if route_l in {"direct_factorization", "direct_dense", "spla_direct_nmax"}:
            return "none", "direct"
        base_tokens = (
            "base",
            "plain_pcg",
            "block_base",
            "cost_skipped",
            "geometry_preflight",
            "exact_block_precheck",
            "no_candidate",
            "fallback",
        )
        optimistic_tokens = (
            "optimistic",
            "balancing",
            "collision",
            "ritz",
            "recycled",
            "coarse",
            "one_shot",
        )
        if bool(certified):
            if route_l in {"certified_block_base", "exact_block_base"}:
                return "leverage_envelope_certified", "base"
            if "collision" in route_l or "ritz" in route_l or "balancing" in route_l:
                return "represented_modes_certified", "optimistic_balancing"
        if any(tok in route_l for tok in optimistic_tokens) and not any(tok in route_l for tok in base_tokens):
            return "none", "optimistic_balancing"
        if any(tok in route_l for tok in base_tokens):
            return "none", "base"
        return "none", "base"

    @staticmethod
    def _spla_solve_status_for_linear_status(linear_status: str) -> str:
        status = str(linear_status or "none")
        if status == "residual_certified":
            return "final_residual_certified"
        if status in {"forcing_satisfied", "inexact_unenforced"}:
            return "inexact_lm_forcing_accepted"
        if status == "residual_failed":
            return "final_residual_failed"
        return "none"

    def _spla_set_linear_status(
        self,
        linear_status: str,
        *,
        solve_status: Optional[str] = None,
        failure_reason: Optional[str] = None,
    ) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        status = str(linear_status or "none")
        state["spla_linear_status"] = status
        state["spla_solve_status"] = str(
            solve_status if solve_status is not None else self._spla_solve_status_for_linear_status(status)
        )
        if failure_reason is None:
            state.pop("spla_final_residual_failure_reason", None)
        else:
            state["spla_final_residual_failure_reason"] = str(failure_reason)

    def _spla_set_step_status(self, step_status: str) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        state["spla_step_status"] = str(step_status or "not_evaluated")

    def _spla_set_route_label(self, route: str, *, certified: bool = False, reason: Optional[str] = None) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        route_s = str(route)
        if bool(state.get("spla_product_context_dense_oracle", False)) and not route_s.startswith("dense_oracle_"):
            route_s = f"dense_oracle_{route_s}"
        state["spla_route_label"] = route_s
        state["spla_selected_route"] = route_s
        state["spla_triage_selected_route"] = route_s
        state["spla_route_certified"] = bool(certified)
        spectral_status, route_status = self._spla_status_for_route(route_s, certified=bool(certified))
        state["spla_spectral_status"] = str(spectral_status)
        state["spla_route_status"] = str(route_status)
        if reason is not None:
            state["spla_route_reason"] = str(reason)

    def _spla_refresh_triage_lease_state(self) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        try:
            lease = int(state.get("spla_optimistic_on_lease_remaining", 0) or 0)
        except Exception:
            lease = 0
        try:
            cooldown = int(state.get("spla_optimistic_off_cooldown_remaining", 0) or 0)
        except Exception:
            cooldown = 0
        state["spla_lease_state"] = f"on:{lease}" if lease > 0 else "off:0"
        state["spla_cooldown_state"] = f"on:{cooldown}" if cooldown > 0 else "off:0"

    def _spla_triage_decline_reason(self, stage: str, decision: str, details: dict[str, object]) -> Optional[str]:
        stage_s = str(stage or "")
        decision_s = str(decision or "")
        reason_s = str(details.get("reason", "") or decision_s)
        if decision_s in {"use_optimistic", "use_hard_schur", "use_hard_block", "continue"}:
            return None
        if stage_s == "direct_factorization" and decision_s == "decline":
            return f"direct factorization declined:{reason_s}"
        if stage_s == "direct_dense" and decision_s.startswith("delegate"):
            return "direct dense competing branch considered"
        if stage_s in {"optimistic_lease", "optimistic_one_step", "optimistic_race"}:
            if "cooldown" in decision_s or "cooldown" in reason_s:
                return "optimistic cooldown active"
            if "decline" in decision_s or "base_" in reason_s:
                return "optimistic lost one-step/race probe"
            return f"optimistic declined:{reason_s}"
        if reason_s in {"no_candidates", "no_collision_candidates", "no_candidate_rank", "empty_candidate_union"}:
            return "no useful proposal span"
        if reason_s in {"missing_base_pcg_history", "insufficient_base_pcg_iterations"}:
            return "base PCG difficulty low"
        if stage_s == "hard_schur":
            if reason_s in {"low_localization", "empty_hard_or_complement"}:
                return "hard route skipped due to low localization"
            if "cache" in reason_s and "hit" in reason_s:
                return "cached hard route reused"
            if reason_s in {"predicted_base_cheaper", "predicted_setup_too_expensive"}:
                return "hard route skipped due to build cost"
        if "diffuse" in reason_s:
            return "diffuse broad spectrum, no accelerator selected"
        if decision_s.startswith("skip") or decision_s.startswith("decline") or decision_s == "decline":
            return reason_s
        return None

    def _spla_record_declined_route(self, stage: str, decision: str, **details) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        reason = self._spla_triage_decline_reason(stage, decision, details)
        if reason is None:
            return
        entry = f"{stage}:{reason}"
        prior = state.get("spla_declined_routes_and_reasons_tuple", ())
        if not isinstance(prior, tuple):
            prior = tuple(str(prior).split("|")) if str(prior or "") else ()
        if entry not in prior:
            prior = prior + (entry,)
        state["spla_declined_routes_and_reasons_tuple"] = prior
        state["spla_declined_routes_and_reasons"] = "|".join(str(v) for v in prior)
        state["spla_declined_route_count"] = int(len(prior))

    def _spla_route_for_branch(self, branch: str) -> tuple[str, bool]:
        branch_l = str(branch or "").lower()
        if "certified_ritz" in branch_l:
            return "generic_ritz_balancing", True
        if "certified_balancing" in branch_l:
            return "analytic_collision_balancing", True
        if "hard_block" in branch_l:
            return "hard_block_pcg", True
        if "hard_schur" in branch_l:
            return branch_l, True
        if "exact_block_base" in branch_l:
            return "exact_block_base", False
        if "certified_base" in branch_l:
            return "heuristic_block_base_fallback", False
        if "balancing" in branch_l:
            return "legacy_or_forced_balancing", False
        if "base" in branch_l:
            return "heuristic_block_base", False
        if "plain" in branch_l:
            return "plain_pcg", False
        if "overdamped" in branch_l:
            return "overdamped_base", False
        return branch_l or "unknown", False
    def _spla_directional_kappa_proxy(self, eta_dir: float) -> float:
        """Deprecated compatibility shim: return the measured defect itself."""
        try:
            eta_dir = float(eta_dir)
            if not math.isfinite(eta_dir):
                return float("inf")
            return float(max(0.0, eta_dir))
        except Exception:
            return float("inf")

    def _spla_eta_kappa_from_eta(self, eta: float) -> float:
        """Deprecated alias; no eta-to-condition transform is applied."""
        return self._spla_directional_kappa_proxy(eta)

    @torch.no_grad()
    def _spla_directional_defect_from_precond(self, A_mv, b: Tensor, precond, *, label: str = "rhs") -> Optional[float]:
        """
        RHS-local directional defect:

            eta_rhs(M) = ||b - A M^{-1}b||_{M^{-1}} / ||b||_{M^{-1}}.

        This is not a global spectral certificate. It is useful for solve-local
        acceptance and policy heuristics because it measures the current RHS.
        """
        with self._spla_timed("spla_quality_rhs_ms"):
            if not bool(getattr(self, "spla_quality_probe_enable", True)):
                return None
            try:
                x = self._precond_apply(precond, b)
                r = b - self._linop_matvec(A_mv, x)
                Mr = self._precond_apply(precond, r)
                qb = torch.vdot(b.reshape(-1), x.reshape(-1)).real
                qr = torch.vdot(r.reshape(-1), Mr.reshape(-1)).real
                denom = qb.clamp_min(float(getattr(self, "vtiny", 1e-30)))
                eta_t = torch.sqrt(qr.clamp_min(0.0) / denom)
                eta = float(torch.nan_to_num(eta_t, nan=float("inf"), posinf=float("inf")).item())
                prefix = f"spla_{label}" if label else "spla"
                self.state[f"{prefix}_relres_minv"] = eta
                self.state[f"{prefix}_eta_dir"] = eta
                self.state[f"{prefix}_directional_defect"] = eta
                self.state[f"{prefix}_kappa_proxy"] = None
                self.state[f"{prefix}_eta_eff"] = None
                self.state[f"{prefix}_kappa_bound"] = None
                return eta
            except Exception:
                return None

    @torch.no_grad()
    def _spla_directional_defect_value(self, A_mv, b: Tensor, precond) -> Optional[float]:
        """Compute eta_dir for one RHS without mutating observability state."""
        try:
            x = self._precond_apply(precond, b)
            r = b - self._linop_matvec(A_mv, x)
            Mr = self._precond_apply(precond, r)
            qb = torch.vdot(b.reshape(-1), x.reshape(-1)).real
            qr = torch.vdot(r.reshape(-1), Mr.reshape(-1)).real
            denom = qb.clamp_min(float(getattr(self, "vtiny", 1e-30)))
            eta_t = torch.sqrt(qr.clamp_min(0.0) / denom)
            return float(torch.nan_to_num(eta_t, nan=float("inf"), posinf=float("inf")).item())
        except Exception:
            return None

    @torch.no_grad()
    def _spla_directional_defect_values_from_precond(self, A_mv, B: Tensor, precond) -> Optional[Tensor]:
        """Vectorized eta_dir for matrix RHS ``B`` without mutating observability state."""
        try:
            if B.dim() != 2:
                B = B.reshape(-1, 1)
            X = self._precond_apply(precond, B)
            if not torch.is_tensor(X) or X.shape != B.shape:
                return None
            R = B - self._linop_matmat(A_mv, X)
            MR = self._precond_apply(precond, R)
            if not torch.is_tensor(MR) or MR.shape != R.shape:
                return None
            num = (torch.conj(R) * MR).sum(dim=0).real
            den = (torch.conj(B) * X).sum(dim=0).real
            tiny = float(getattr(self, "vtiny", 1e-30))
            eta = torch.sqrt(num.clamp_min(0.0) / den.clamp_min(tiny))
            return torch.nan_to_num(eta, nan=float("inf"), posinf=float("inf"))
        except Exception:
            return None

    def _spla_probe_matrix(self, *, n: int, samples: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        try:
            gen = torch.Generator(device=device)
            gen.manual_seed(
                int(getattr(self, "uq_seed", 0) or 0)
                + 2654435761 * int(self.state.get("iter", 0) or 0)
                + 97
            )
        except Exception:
            gen = None
        if gen is None:
            draws = torch.randn(samples, n, device=device, dtype=dtype)
        else:
            draws = torch.randn(samples, n, device=device, dtype=dtype, generator=gen)
        return draws.T.contiguous()

    def _spla_probe_quality_scalar_loop(self, A_mv, probes: Tensor, precond) -> list[float]:
        vals: list[float] = []
        for j in range(int(probes.shape[1])):
            try:
                eta = self._spla_directional_defect_value(A_mv, probes[:, j], precond)
                if eta is not None and math.isfinite(float(eta)):
                    vals.append(float(eta))
            except Exception:
                continue
        return vals

    def _spla_cfg_alias_value(self, canonical: str, legacy: str, default):
        """Return a config value while honoring deprecated aliases fail-softly."""
        new_value = getattr(self, canonical, default)
        old_value = getattr(self, legacy, default)
        if old_value != default and new_value == default:
            key = f"_spla_warned_alias_{legacy}_to_{canonical}"
            state = getattr(self, "state", None)
            already_warned = bool(isinstance(state, dict) and state.get(key, False))
            if isinstance(state, dict):
                state[key] = True
                state[f"{canonical}_source"] = legacy
            if not already_warned:
                warnings.warn(
                    f"{legacy} is deprecated; use {canonical}. "
                    f"Using {legacy} because {canonical} is still at its default.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            return old_value
        return new_value

    def _spla_provider_offset(self, pr, fallback_offsets: dict[int, int]) -> int:
        pid = id(pr)
        holder = getattr(self, "provider_offsets", None)
        if hasattr(holder, "get"):
            try:
                val = holder.get(pid, None)
                if val is not None:
                    return int(val)
            except Exception:
                pass
            child = getattr(pr, "provider", None)
            if child is not None:
                try:
                    val = holder.get(id(child), None)
                    if val is not None:
                        return int(val)
                except Exception:
                    pass
        try:
            return int(registry.provider_offset[pid])
        except Exception:
            child = getattr(pr, "provider", None)
            if child is not None:
                try:
                    return int(registry.provider_offset[id(child)])
                except Exception:
                    pass
            return int(fallback_offsets.get(pid, 0))

    def _spla_current_solve_amap(self, n: int, device) -> Optional[Tensor]:
        """Return local-solve-position -> global-parameter index map, if known."""
        n = int(n)
        total = int(getattr(self, "total_parameters", n))
        if n == total:
            return torch.arange(n, device=device, dtype=torch.long)
        try:
            blocks = getattr(self, "_blocks_current", None)
            if blocks:
                for (_A_loc, amap_union) in reversed(blocks):
                    if torch.is_tensor(amap_union) and int(amap_union.numel()) == int(n):
                        return amap_union.to(device=device, dtype=torch.long).reshape(-1)
        except Exception:
            pass
        resolver = getattr(self, "_resolve_union_amap", None)
        if callable(resolver):
            try:
                amap = resolver(n=n)
                if torch.is_tensor(amap) and int(amap.numel()) == n:
                    return amap.to(device=device, dtype=torch.long).reshape(-1)
            except Exception:
                pass
        amap = self.state.get("last_bucket_amap", None)
        if torch.is_tensor(amap) and int(amap.numel()) == n:
            return amap.to(device=device, dtype=torch.long).reshape(-1)
        return None

    def _spla_tensor_digest(self, value: object, *, exact: bool = True) -> object:
        if not torch.is_tensor(value):
            return None
        T = value.detach()
        info: list[object] = [tuple(int(v) for v in T.shape), str(T.dtype), str(T.device)]
        if not bool(exact):
            try:
                info.extend([int(T.data_ptr()), int(T._version)])
            except Exception:
                info.append(id(T))
            return tuple(info)
        try:
            Tc = T.to(device="cpu").contiguous()
            h = hashlib.blake2b(digest_size=16)
            h.update(repr(tuple(info)).encode("utf-8"))
            h.update(Tc.numpy().tobytes())
            return h.hexdigest()
        except Exception:
            try:
                Tr = T.real.to(device="cpu")
                finite = torch.nan_to_num(Tr)
                info.extend([
                    float(finite.sum().item()),
                    float((finite * finite).sum().item()),
                    float(finite.abs().max().item()) if finite.numel() else 0.0,
                ])
            except Exception:
                info.append(id(T))
            return tuple(info)

    def _spla_projected_block_signature(self, B_metric) -> tuple[object, ...]:
        items: list[object] = []
        for block in getattr(B_metric, "blocks", ()) or ():
            items.append(
                (
                    self._spla_tensor_digest(getattr(block, "indices", None), exact=True),
                    getattr(block, "identity", None),
                    int(getattr(block, "parameter_count", 0) or int(getattr(block, "indices", torch.empty(0)).numel())),
                )
            )
        return tuple(items)

    def _spla_projected_context_signature(self, product_ctx, B_metric, n: int) -> tuple[object, ...]:
        dense_rows = getattr(product_ctx, "dense_rows", None)
        prior = getattr(product_ctx, "prior_matrix", None)
        batches = tuple(getattr(product_ctx, "batches", ()) or ())
        batch_sig = tuple(
            (
                self._spla_tensor_digest(getattr(batch, "local_jacobian", None), exact=False),
                self._spla_tensor_digest(getattr(batch, "solve_cols", None), exact=True),
                self._spla_tensor_digest(getattr(batch, "col_scale", None), exact=True),
                int(getattr(batch, "row_count", 0) or 0),
            )
            for batch in batches
        )
        amap = self._spla_current_solve_amap(int(n), getattr(product_ctx, "device", None))
        return (
            int(n),
            str(getattr(product_ctx, "dtype", None)),
            str(getattr(product_ctx, "device", None)),
            int(getattr(self, "total_parameters", int(n)) or int(n)),
            int(getattr(self, "state", {}).get("naccept", 0) or 0),
            self._spla_tensor_digest(amap, exact=True),
            self._spla_tensor_digest(getattr(self, "_last_S_diag", None), exact=True),
            str(getattr(product_ctx, "source", "")),
            str(getattr(product_ctx, "weight_space", "")),
            bool(getattr(product_ctx, "rows_are_sqrt_weighted", True)),
            bool(getattr(product_ctx, "dense_oracle", False)),
            int(getattr(product_ctx, "row_count", 0) or 0),
            self._spla_tensor_digest(dense_rows, exact=False),
            self._spla_tensor_digest(prior, exact=False),
            self._spla_tensor_digest(getattr(product_ctx, "damping_diag", None), exact=True),
            batch_sig,
            self._spla_projected_block_signature(B_metric),
        )

    def _spla_projected_generation_signature(
        self,
        n: int,
        *,
        device,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[object, ...]:
        amap = self._spla_current_solve_amap(int(n), device)
        damping_diag = None
        try:
            rdtype = dtype
            if rdtype is not None and getattr(rdtype, "is_complex", False):
                rdtype = torch.float64 if rdtype == torch.complex128 else torch.float32
            damping_diag = self._spla_local_damping_diag(
                n=int(n),
                device=device,
                dtype=rdtype,
                fail_closed=False,
            )
        except Exception:
            damping_diag = None
        return (
            int(n),
            int(getattr(self, "total_parameters", int(n)) or int(n)),
            int(getattr(self, "state", {}).get("naccept", 0) or 0),
            self._spla_tensor_digest(amap, exact=True),
            self._spla_tensor_digest(getattr(self, "_last_S_diag", None), exact=True),
            self._spla_tensor_digest(damping_diag, exact=True),
        )

    def _spla_projected_generation_token_for(
        self,
        n: int,
        *,
        device,
        dtype: Optional[torch.dtype] = None,
    ) -> str:
        generation = self._spla_projected_generation_signature(int(n), device=device, dtype=dtype)
        return hashlib.blake2b(repr(generation).encode("utf-8"), digest_size=12).hexdigest()

    def _spla_prepare_projected_cache_generation(
        self,
        generation: tuple[object, ...],
        *,
        reason: str = "accepted_linearization_changed",
    ) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        previous = state.get("_spla_projected_cache_generation", None)
        if previous is None:
            state["_spla_projected_cache_generation"] = generation
            return
        if previous == generation:
            return
        cleared_any = False
        for key in ("_spla_projected_candidate_cache", "_spla_projected_product_cache"):
            if key in state:
                state.pop(key, None)
                cleared_any = True
        state["_spla_projected_cache_generation"] = generation
        state["spla_projected_cache_generation_changed"] = True
        state["spla_projected_cache_invalidation_reason"] = str(reason)
        if cleared_any:
            state["spla_projected_cache_invalidation_count"] = (
                int(state.get("spla_projected_cache_invalidation_count", 0) or 0) + 1
            )

    def _spla_projected_cache_key(
        self,
        *,
        source: str,
        product_ctx,
        B_metric,
        Z0: Tensor,
        candidate_metadata: Sequence[Mapping[str, object]] | None,
    ) -> tuple[object, ...]:
        metadata_sig = hashlib.blake2b(repr(tuple(candidate_metadata or ())).encode("utf-8"), digest_size=16).hexdigest()
        return (
            str(source),
            self._spla_projected_context_signature(product_ctx, B_metric, int(Z0.shape[0])),
            self._spla_tensor_digest(Z0, exact=True),
            metadata_sig,
        )

    def _spla_clear_projected_candidate_cache(self, reason: Optional[str] = None) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        if "_spla_projected_candidate_cache" in state:
            state.pop("_spla_projected_candidate_cache", None)
            state["spla_projected_cache_clear_count"] = int(state.get("spla_projected_cache_clear_count", 0) or 0) + 1
        if "_spla_projected_product_cache" in state:
            state.pop("_spla_projected_product_cache", None)
            state["spla_projected_product_cache_clear_count"] = (
                int(state.get("spla_projected_product_cache_clear_count", 0) or 0) + 1
            )
        if reason is not None:
            state["spla_projected_cache_clear_reason"] = str(reason)

    def _spla_current_lambda(self) -> Optional[float]:
        # Prefer the *effective* damping (base lam times the annealing
        # observation-temperature factor): it is what the live operator was
        # built with, so cached A_lambda products must be reassembled with it.
        state = getattr(self, "state", None)
        if isinstance(state, dict):
            for key in ("lambda_eff", "lam", "lambda"):
                val = state.get(key, None)
                try:
                    lam = float(val)
                except Exception:
                    continue
                if math.isfinite(lam):
                    return lam
        for key in ("lambda_eff", "lam", "lambda_"):
            val = getattr(self, key, None)
            try:
                lam = float(val)
            except Exception:
                continue
            if math.isfinite(lam):
                return lam
        return None

    def _spla_projected_product_cache_key(
        self,
        *,
        source: str,
        V: Tensor,
        damping_diag: Tensor,
    ) -> tuple[object, ...]:
        generation = self._spla_projected_generation_signature(
            int(V.shape[0]),
            device=V.device,
            dtype=V.dtype,
        )
        return (
            str(source),
            generation,
            self._spla_tensor_digest(V, exact=True),
            self._spla_tensor_digest(damping_diag, exact=True),
        )

    def _spla_A_lambda_matmat_cached(
        self,
        A_mv,
        V: Tensor,
        *,
        source: str,
        state_prefix: str,
    ) -> Tensor:
        state = getattr(self, "state", None)
        if torch.is_tensor(A_mv):
            with self._spla_timed("spla_full_AZ_product_ms"):
                return A_mv @ V
        if not torch.is_tensor(V) or V.dim() != 2 or V.numel() == 0:
            with self._spla_timed("spla_full_AZ_product_ms"):
                return self._linop_matmat(A_mv, V)
        lam = self._spla_current_lambda()
        if lam is None:
            if isinstance(state, dict):
                state[f"{state_prefix}_full_AZ_cache_enabled"] = False
                state[f"{state_prefix}_full_AZ_cache_reason"] = "missing_lambda"
            with self._spla_timed("spla_full_AZ_product_ms"):
                return self._linop_matmat(A_mv, V)
        try:
            rdtype = V.real.dtype
            damping_diag = self._spla_local_damping_diag(
                n=int(V.shape[0]),
                device=V.device,
                dtype=rdtype,
                fail_closed=True,
            )
        except Exception as exc:
            if isinstance(state, dict):
                state[f"{state_prefix}_full_AZ_cache_enabled"] = False
                state[f"{state_prefix}_full_AZ_cache_reason"] = f"damping_diag:{type(exc).__name__}"
            with self._spla_timed("spla_full_AZ_product_ms"):
                return self._linop_matmat(A_mv, V)
        generation = self._spla_projected_generation_signature(
            int(V.shape[0]),
            device=V.device,
            dtype=V.dtype,
        )
        self._spla_prepare_projected_cache_generation(generation)
        key = self._spla_projected_product_cache_key(
            source=str(source),
            V=V,
            damping_diag=damping_diag,
        )
        cache_hit = False
        entry = None
        if isinstance(state, dict):
            store = state.setdefault("_spla_projected_product_cache", {})
            if not isinstance(store, dict):
                store = {}
                state["_spla_projected_product_cache"] = store
            entry = store.get(key)
            if isinstance(entry, dict) and torch.is_tensor(entry.get("AZ0", None)) and torch.is_tensor(entry.get("DZ", None)):
                cache_hit = True
                state["spla_projected_product_cache_hits_total"] = (
                    int(state.get("spla_projected_product_cache_hits_total", 0) or 0) + 1
                )
            else:
                state["spla_projected_product_cache_misses_total"] = (
                    int(state.get("spla_projected_product_cache_misses_total", 0) or 0) + 1
                )
        if cache_hit and isinstance(entry, dict):
            AZ0 = entry["AZ0"].to(device=V.device, dtype=V.dtype)
            DZ = entry["DZ"].to(device=V.device, dtype=V.dtype)
        else:
            DZ = damping_diag.to(device=V.device, dtype=V.real.dtype).reshape(-1, 1).to(dtype=V.dtype) * V
            with self._spla_timed("spla_full_AZ_product_ms"):
                AZ_lam = self._linop_matmat(A_mv, V)
            AZ_lam = AZ_lam.to(device=V.device, dtype=V.dtype)
            AZ0 = AZ_lam - float(lam) * DZ
            if isinstance(state, dict):
                store = state.setdefault("_spla_projected_product_cache", {})
                if isinstance(store, dict):
                    while len(store) >= 8:
                        try:
                            store.pop(next(iter(store)))
                        except Exception:
                            break
                    store[key] = {
                        "AZ0": AZ0.detach().clone().contiguous(),
                        "DZ": DZ.detach().clone().contiguous(),
                        "A_Z0": (V.mH @ AZ0).detach().clone().contiguous(),
                        "D_Z": (V.mH @ DZ).detach().clone().contiguous(),
                        "rank": int(V.shape[1]),
                        "generation": generation,
                    }
        if isinstance(state, dict):
            state[f"{state_prefix}_full_AZ_cache_enabled"] = True
            state[f"{state_prefix}_full_AZ_cache_hit"] = bool(cache_hit)
            state[f"{state_prefix}_full_AZ_cache_rank"] = int(V.shape[1])
            state[f"{state_prefix}_full_AZ_cache_generation"] = hashlib.blake2b(
                repr(generation).encode("utf-8"),
                digest_size=12,
            ).hexdigest()
            state[f"{state_prefix}_full_AZ_cache_key"] = hashlib.blake2b(
                repr(key).encode("utf-8"),
                digest_size=12,
            ).hexdigest()
        return (AZ0 + float(lam) * DZ).contiguous()

    def _spla_projected_screen_with_cache(
        self,
        *,
        source: str,
        state_prefix: str,
        product_ctx,
        B_metric,
        Z0: Tensor,
        candidate_metadata: Sequence[Mapping[str, object]] | None,
        rhs: Tensor | None,
        theta_low: float,
        theta_high: float,
        rank_tol: float,
        abs_tol: float = 0.0,
        compute_release: bool = True,
    ):
        state = getattr(self, "state", None)
        cache_hit = False
        cache: ProjectedCandidateCache | None = None
        generation = self._spla_projected_generation_signature(
            int(Z0.shape[0]) if torch.is_tensor(Z0) and Z0.dim() == 2 else int(getattr(B_metric, "n", 0) or 0),
            device=getattr(product_ctx, "device", getattr(B_metric, "device", None)),
            dtype=getattr(product_ctx, "dtype", getattr(B_metric, "dtype", None)),
        )
        self._spla_prepare_projected_cache_generation(generation)
        key = self._spla_projected_cache_key(
            source=str(source),
            product_ctx=product_ctx,
            B_metric=B_metric,
            Z0=Z0,
            candidate_metadata=candidate_metadata,
        )
        if isinstance(state, dict):
            store = state.setdefault("_spla_projected_candidate_cache", {})
            if not isinstance(store, dict):
                store = {}
                state["_spla_projected_candidate_cache"] = store
            maybe = store.get(key)
            if isinstance(maybe, ProjectedCandidateCache):
                cache = maybe
                cache_hit = True
                state["spla_projected_cache_hits_total"] = int(state.get("spla_projected_cache_hits_total", 0) or 0) + 1
            else:
                state["spla_projected_cache_misses_total"] = int(state.get("spla_projected_cache_misses_total", 0) or 0) + 1
        if cache is None:
            with self._spla_timed("spla_jz0_product_ms"):
                cache = build_projected_candidate_cache(
                    product_ctx,
                    B_metric,
                    Z0,
                    candidate_metadata=candidate_metadata,
                )
            if isinstance(state, dict):
                store = state.setdefault("_spla_projected_candidate_cache", {})
                if isinstance(store, dict):
                    while len(store) >= 4:
                        try:
                            store.pop(next(iter(store)))
                        except Exception:
                            break
                    store[key] = cache
        screen = projected_candidate_screen_from_cache(
            cache,
            lam=float(getattr(product_ctx, "lam", 0.0) or 0.0),
            theta_low=float(theta_low),
            theta_high=float(theta_high),
            rank_tol=float(rank_tol),
            abs_tol=float(abs_tol),
            rhs=rhs,
            B_metric=B_metric,
            compute_release=bool(compute_release),
            cache_hit=bool(cache_hit),
        )
        if isinstance(state, dict):
            state[f"{state_prefix}_cache_hit"] = bool(cache_hit)
            state[f"{state_prefix}_cache_rank"] = int(cache.rank)
            state[f"{state_prefix}_cache_key"] = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=12).hexdigest()
            state[f"{state_prefix}_cache_generation"] = hashlib.blake2b(
                repr(generation).encode("utf-8"),
                digest_size=12,
            ).hexdigest()
        return screen

    def _spla_localize_global_indices(
        self,
        global_idx: Tensor,
        *,
        n: int,
        device,
        solve_amap: Optional[Tensor],
    ) -> Optional[Tensor]:
        global_idx = global_idx.to(device=device, dtype=torch.long).reshape(-1)
        if solve_amap is None:
            if bool(((global_idx < 0) | (global_idx >= int(n))).any().item()):
                return None
            return torch.sort(global_idx).values
        total = int(getattr(self, "total_parameters", int(solve_amap.max().item()) + 1 if solve_amap.numel() else n))
        if bool(((global_idx < 0) | (global_idx >= total)).any().item()):
            return None
        inv = torch.full((total,), -1, device=device, dtype=torch.long)
        inv.index_copy_(0, solve_amap.to(device=device, dtype=torch.long), torch.arange(int(n), device=device, dtype=torch.long))
        local = inv.index_select(0, global_idx)
        local = local[local >= 0]
        if int(local.numel()) == 0:
            return None
        return torch.sort(local).values

    def _spla_local_damping_diag(self, *, n: int, device, dtype=None, fail_closed: bool = True) -> Tensor:
        """Return LM damping diagonal in current solved coordinates."""
        n = int(n)
        rdtype = dtype
        Dlm = self.state.get("_diag_Dlm", None)
        if torch.is_tensor(Dlm):
            Dflat = Dlm.to(device=device).real.reshape(-1)
            if rdtype is not None:
                Dflat = Dflat.to(dtype=rdtype)
            if int(Dflat.numel()) == n:
                return Dflat
            total = int(getattr(self, "total_parameters", n))
            if int(Dflat.numel()) == total:
                solve_amap = self._spla_current_solve_amap(n, device)
                if solve_amap is not None and int(solve_amap.numel()) == n:
                    return Dflat.index_select(0, solve_amap.to(device=device, dtype=torch.long))
                if fail_closed:
                    raise RuntimeError("cannot localize global LM damping diagonal to current solve coordinates")
            elif fail_closed:
                raise RuntimeError("LM damping diagonal has incompatible dimension for current solve")
        if fail_closed and Dlm is not None:
            raise RuntimeError("LM damping diagonal is not a tensor")
        return torch.ones(n, device=device, dtype=rdtype or torch.float64)

    @torch.no_grad()
    def _spla_probe_directional_defect_from_precond(
        self,
        A_mv,
        precond,
        *,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
        label: str,
    ) -> Optional[float]:
        """
        Cheap multi-RHS directional-defect proxy.

        This is still sampled and RHS-local. Taking the max over a few
        deterministic probes catches some broad-spectrum defects that a single
        benign b can miss, but it is not a certificate.
        """
        with self._spla_timed("spla_quality_probe_ms"):
            samples = max(0, int(self._spla_cfg_alias_value("spla_directional_probe_samples", "spla_probe_samples", 2) or 0))
            if samples <= 0:
                return None
            probes = self._spla_probe_matrix(n=n, samples=samples, device=device, dtype=dtype)
            vals: list[float]
            batched = False
            etas = self._spla_directional_defect_values_from_precond(A_mv, probes, precond)
            if torch.is_tensor(etas):
                finite = torch.isfinite(etas)
                vals = [float(v) for v in etas[finite].detach().cpu().tolist()]
                batched = bool(vals)
            else:
                vals = []
            if not vals:
                vals = self._spla_probe_quality_scalar_loop(A_mv, probes, precond)
            if not vals:
                return None
            eta_probe = max(vals)
            try:
                self.state[f"spla_{label}_eta_dir_probe"] = float(eta_probe)
                self.state[f"spla_{label}_eta_probe"] = None
                self.state[f"spla_{label}_eta_dir_probe_samples"] = int(samples)
                self.state[f"spla_{label}_eta_dir_probe_batched"] = bool(batched)
            except Exception:
                pass
            return eta_probe

    def _spla_directional_score(self, *etas: Optional[float]) -> float:
        vals = []
        for eta in etas:
            try:
                eta_f = float(eta)
                if math.isfinite(eta_f):
                    vals.append(eta_f)
            except Exception:
                pass
        return max(vals) if vals else float("inf")

    def _spla_quality_from_precond(self, *args, **kwargs) -> Optional[float]:
        """Deprecated alias for _spla_directional_defect_from_precond."""
        return self._spla_directional_defect_from_precond(*args, **kwargs)

    def _spla_quality_value(self, *args, **kwargs) -> Optional[float]:
        """Deprecated alias for _spla_directional_defect_value."""
        return self._spla_directional_defect_value(*args, **kwargs)

    def _spla_probe_quality_from_precond(self, *args, **kwargs) -> Optional[float]:
        """Deprecated alias for _spla_probe_directional_defect_from_precond."""
        return self._spla_probe_directional_defect_from_precond(*args, **kwargs)

    def _spla_eta_score(self, *args, **kwargs) -> float:
        """Deprecated alias for _spla_directional_score."""
        return self._spla_directional_score(*args, **kwargs)

    def _spla_cache_uses_mixture(self, cache) -> bool:
        family = str(getattr(self, "spla_model_family", "auto") or "auto").lower()
        if family in {"hinge", "gates", "gate"}:
            return False
        if family in {"mixture", "pdf_mixture", "responsibility"}:
            return _is_mixture_spla_cache(cache)
        return _is_mixture_spla_cache(cache)

    def _spla_overlap_source_for_cache(self, cache) -> str:
        source = str(getattr(self, "spla_overlap_source", "auto") or "auto").lower()
        if source in {"responsibility", "mixture"} and self._spla_cache_uses_mixture(cache):
            return "responsibility"
        if source in {"hinge", "gate", "gates"}:
            return "hinge"
        return "responsibility" if self._spla_cache_uses_mixture(cache) else "hinge"

    def _spla_any_mixture_cache(self, caches) -> bool:
        return any(self._spla_cache_uses_mixture(cache) for cache in (caches or []))

    def _spla_mixture_scalar_output_guard(
        self,
        cache,
        *,
        context: str,
        row_weights: Optional[Tensor] = None,
        J: Optional[Tensor] = None,
    ) -> bool:
        """
        Guard mixture SPLA code paths that intentionally assume scalar PDF rows.

        Multivariate PDFs are fine here: each sample x can live in R^d. The
        assumption is only that each sample contributes one scalar density
        residual, so per-row weights can be treated as one scalar per row.
        """
        reasons: list[str] = []
        B: Optional[int] = None
        if isinstance(cache, dict):
            G = cache.get("G", None)
            if torch.is_tensor(G) and G.dim() >= 1:
                B = int(G.shape[0])
            f = cache.get("f", None)
            if torch.is_tensor(f) and B is not None and B > 0 and int(f.numel()) % B == 0:
                f_cols = int(f.reshape(B, -1).shape[1])
                if f_cols != 1:
                    reasons.append(f"cache f has {f_cols} output columns")
        if torch.is_tensor(row_weights):
            try:
                Bw = B if B is not None and B > 0 else int(row_weights.shape[0])
                if Bw > 0 and int(row_weights.numel()) % Bw == 0:
                    w_cols = int(row_weights.reshape(Bw, -1).shape[1])
                    if w_cols != 1:
                        reasons.append(f"row weights have {w_cols} output columns")
            except Exception:
                pass
        if torch.is_tensor(J) and J.dim() == 3:
            O = int(J.shape[1])
            if O != 1:
                reasons.append(f"jacobian has {O} output columns")
        if not reasons:
            return True

        msg = (
            "[SPLA] Mixture responsibility SPLA currently supports scalar-output "
            "PDF residuals only (one density value per sample; x may still be "
            f"multidimensional). Skipping {context} to avoid silently "
            f"mis-weighting multi-output rows: {', '.join(reasons)}."
        )
        state = getattr(self, "state", None)
        if isinstance(state, dict):
            state["spla_mixture_scalar_output_guard"] = msg
            state["spla_mixture_scalar_output_guard_context"] = str(context)
            state["spla_mixture_scalar_output_guard_reasons"] = tuple(reasons)
            if not state.get("_spla_mixture_scalar_output_guard_printed", False):
                print(msg)
                state["_spla_mixture_scalar_output_guard_printed"] = True
        else:
            print(msg)
        return False

    def _spla_canonical_mode(self) -> str:
        raw = str(getattr(self, "spla_mode", "certified") or "certified").lower()
        aliases = {
            "auto": "certified",
            "paper": "certified",
            "spla": "certified",
            "certified_balancing": "certified",
            "collision_balancing": "certified",
            "ritz_balancing": "balancing",
            "hybrid_balancing": "hybrid",
            "legacy": "hybrid",
            "hybrid_legacy": "hybrid",
            "deflated": "balancing",
            "deflated_always": "balancing_always",
            "balanced": "balancing",
            "two_level": "balancing",
            "twolevel": "balancing",
        }
        mode = aliases.get(raw, raw)
        if raw in {"deflated", "deflated_always"}:
            state = getattr(self, "state", None)
            if isinstance(state, dict) and not state.get("_spla_deflated_mode_warned", False):
                warnings.warn(
                    f"spla_mode='{raw}' is deprecated; use spla_mode='{mode}' for the fixed SPD balancing path. "
                    "Set spla_legacy_projected_deflation=True to opt into the old projected private route.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                state["_spla_deflated_mode_warned"] = True
        if mode not in {"base", "woodbury", "balancing", "balancing_always", "hybrid", "certified"}:
            mode = "certified"
        try:
            self.state["spla_mode_requested"] = raw
            self.state["spla_mode_effective"] = mode
        except Exception:
            pass
        return mode

    def _spla_rank_schedule(self, n: int) -> list[int]:
        """Ranks tried by the eta-driven controller, small to large."""
        r_nom = max(1, int(getattr(self, "spla_rank", 64) or 64))
        controller = bool(getattr(self, "spla_controller_enable", True))
        if not controller:
            ranks = [min(max(1, int(n)), r_nom)]
            self.state["spla_controller_rank_schedule"] = tuple(ranks)
            return ranks

        r0_cfg = int(getattr(self, "spla_rank_start", 0) or 0)
        r0 = r_nom if r0_cfg <= 0 else max(1, min(r0_cfg, r_nom))
        rmax_cfg = int(getattr(self, "spla_rank_max", 0) or 0)
        rmax = r_nom if rmax_cfg <= 0 else max(r0, rmax_cfg)
        if not bool(getattr(self, "spla_rank_grow_on_eta", True)):
            rmax = min(rmax, r0)
        dr = max(1, int(getattr(self, "spla_grow_delta", 32) or 32))

        ranks = []
        r = min(r0, rmax)
        while r < rmax:
            ranks.append(int(r))
            r += dr
        ranks.append(int(rmax))
        if r0 <= r_nom <= rmax:
            ranks.append(int(r_nom))
        n_cap = max(1, int(n))
        ranks = sorted({min(n_cap, max(1, int(r))) for r in ranks})
        self.state["spla_controller_rank_schedule"] = tuple(ranks)
        return ranks

    def _spla_pcg_maxit_from_eta(self, eta: Optional[float], maxit_eff: int, rtol_eff: float, minit: int) -> int:
        """Heuristic PCG budget from the measured directional defect."""
        try:
            eta_f = float(eta)
            if not math.isfinite(eta_f) or eta_f <= 0.0:
                return int(maxit_eff)
            safety = max(1.0, float(getattr(self, "spla_eta_maxit_safety", 6.0) or 6.0))
            severity = max(0.0, eta_f)
            est = safety * (1.0 + 8.0 * min(severity, 1.0)) * math.log(2.0 / max(float(rtol_eff), 1e-12))
            return max(int(minit), min(int(maxit_eff), int(math.ceil(est)) + int(minit)))
        except Exception:
            return int(maxit_eff)

    def _spla_record_ritz_info(self, info: dict) -> None:
        """Mirror Ritz-basis diagnostics into the existing state keys."""
        try:
            self.state["spla_base_scale"] = info.get("base_scale", None)
            self.state["spla_ritz_dim"] = info.get("ritz_dim", None)
            self.state["spla_ritz_pos_modes"] = info.get("ritz_pos_modes", None)
            self.state["spla_ritz_theta_max"] = info.get("ritz_theta_max", None)
            self.state["spla_ritz_theta_min"] = info.get("ritz_theta_min", None)
            self.state["spla_ritz_eta_subspace"] = info.get("ritz_eta_subspace", None)
            self.state["spla_ritz_condition_proxy_subspace"] = info.get("ritz_condition_proxy_subspace", None)
            self.state["spla_ritz_kappa_bound_subspace"] = None
            self.state["spla_coarse_rank"] = info.get("coarse_rank", None)
            self.state["spla_coarse_source"] = info.get("coarse_source", None)
            self.state["spla_coarse_theta_max"] = info.get("coarse_theta_max", None)
            self.state["spla_coarse_theta_min"] = info.get("coarse_theta_min", None)
        except Exception:
            pass
