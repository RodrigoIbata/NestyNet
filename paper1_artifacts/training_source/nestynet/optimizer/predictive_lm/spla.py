# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import contextlib
import inspect
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

# region imports
import torch

from nestynet.optimizer import registry
from nestynet.optimizer.predictive_lm.spla_coarse import _SPLACoarseMixin
from nestynet.optimizer.predictive_lm.spla_diagnostics import _SPLADiagnosticsMixin
from nestynet.optimizer.predictive_lm.spla_geometry import (
    build_collision_candidates,
    detect_collision_clusters,
)
from nestynet.optimizer.predictive_lm.spla_math import (
    SPLAParameterBlock,
    compute_overlap_diagnostics,
)
from nestynet.optimizer.predictive_lm.spla_overlap import (
    _is_mixture_spla_cache,
    _mixture_responsibilities_from_cache,
    _rho_gate_from_cache,
    _rho_gate_mixture_from_cache,
    _rho_hat_from_cache,
    _rho_hat_mixture_from_cache,
)
from nestynet.optimizer.predictive_lm.spla_policy import _SPLAPolicyMixin
from nestynet.optimizer.predictive_lm.spla_preconditioners import (
    _BalancingPrecond,
    _BlockDiagPrecond,
    _HardBlockPrecond,
    _UniformBlockDiagPrecond,
    _WoodburyPrecond,
)
from nestynet.optimizer.predictive_lm.spla_products import (
    SPLAProductContext,
    SPLAWeightedJacobianBatch,
    SPLAWeightedProductBatch,
)
from nestynet.optimizer.predictive_lm.spla_routing import _SPLARoutingMixin
from nestynet.optimizer.predictive_lm.spla_spectral import (
    certify_coarse_candidates,
    select_budgeted_modes,
)
from nestynet.optimizer.predictive_lm.spla_types import (
    CoarseSpace,
    SPLACandidateSpace,
    _HardSchurBasePilot,
    _HardSchurPrincipalCache,
    _SPLAOneStepProbe,
    _SPLAProjectedSalvage,
)
from nestynet.utils.dtype_utils import safe_finfo

Tensor = torch.Tensor
# endregion


# Preserve historical import and pickle paths while implementation details live
# in cohesive support modules.
_SPLA_COMPAT_SYMBOLS = (
    CoarseSpace,
    SPLACandidateSpace,
    _HardSchurPrincipalCache,
    _HardSchurBasePilot,
    _SPLAOneStepProbe,
    _SPLAProjectedSalvage,
    _WoodburyPrecond,
    _BlockDiagPrecond,
    _UniformBlockDiagPrecond,
    _HardBlockPrecond,
    _BalancingPrecond,
    _is_mixture_spla_cache,
    _mixture_responsibilities_from_cache,
    _rho_gate_mixture_from_cache,
    _rho_gate_from_cache,
    _rho_hat_mixture_from_cache,
    _rho_hat_from_cache,
)
for _spla_compat_symbol in _SPLA_COMPAT_SYMBOLS:
    _spla_compat_symbol.__module__ = __name__
del _spla_compat_symbol, _SPLA_COMPAT_SYMBOLS


# Keep inherited method introspection and pickle paths on the historical facade.
_SPLA_METHOD_MIXINS = (
    _SPLADiagnosticsMixin,
    _SPLARoutingMixin,
    _SPLACoarseMixin,
    _SPLAPolicyMixin,
)
for _spla_method_mixin in _SPLA_METHOD_MIXINS:
    for _spla_method_name, _spla_method_descriptor in _spla_method_mixin.__dict__.items():
        _spla_method = (
            _spla_method_descriptor.__func__
            if isinstance(_spla_method_descriptor, (classmethod, staticmethod))
            else _spla_method_descriptor
        )
        if not inspect.isfunction(_spla_method):
            continue
        _spla_method.__module__ = __name__
        _spla_method.__qualname__ = f"SPLAMixin.{_spla_method_name}"
del (
    _spla_method,
    _spla_method_descriptor,
    _spla_method_mixin,
    _spla_method_name,
    _SPLA_METHOD_MIXINS,
)


class SPLAMixin(
    _SPLADiagnosticsMixin,
    _SPLARoutingMixin,
    _SPLACoarseMixin,
    _SPLAPolicyMixin,
):
    """
    Segment-Native Preconditioning Linear Algebra (SPLA) preconditioning for damped LM.

    SPLA builds fixed preconditioners for ordinary PCG in the current solved
    coordinates: exact segment block-Jacobi bases when available, certified
    collision coarse spaces from atomic hinge geometry, generic Ritz fallback
    coarse spaces, and optional PSD Woodbury corrections for selected positive
    curvature modes.  Cheap gate-participation quantities are heuristic regime
    signals only; projected certification and optional leverage diagnostics are
    the spectral checks.
    """

    r"""
    Segment-Native Preconditioning Linear Algebra (SPLA):
    segment-aware preconditioning for the damped LM system

        A x = b,  A = J_tilde^H J_tilde + lambda D.

    Segment ownership supplies natural disjoint parameter blocks.  The base
    approximation is a block-diagonal inverse built from complete weighted
    residual parameter rows where available, with damping added once per block.
    Coincident and opposed atomic hinges provide analytic coarse candidates,
    but candidates are admitted only after B-orthonormal projected
    certification against the current full LM operator.  A cheap gate statistic
    can identify regimes, but it is only a heuristic signal.

    ------------------------------------------------------------------------------
    What this mixin does
    ------------------------------------------------------------------------------
    The mixin builds fixed preconditioners for ordinary PCG:

    • base block/Jacobi inverses from the current solved coordinates;
    • certified lower/upper collision coarse directions for balancing;
    • generic Ritz coarse directions as fallback for non-collision hard modes;
    • optional PSD Woodbury corrections B + U U^H for selected positive
      residual modes only;
    • optional Nabben-Vuik balancing coarse-space correction with fixed M and Z.

    Broad-spectrum or indefinite residual curvature can remain difficult.  PSD
    Woodbury updates are not a representation for lower-tail cancellation
    modes or arbitrary indefinite off-block residual curvature.

    ------------------------------------------------------------------------------
    High-level algorithm (PCG with SPLA)
    ------------------------------------------------------------------------------
    1) Overdamped short-circuit:
    If λ / median(diag(JᴴJ)) is very large, we keep a cheap Jacobi-type B^{-1}
    and solve with baseline PCG (no low-rank augmentation).

    2) Gate participation heuristic rho_gate:
    Using provider caches (segmented gates), compute a robust per-row participation
    ratio minus 1” across segments,
        ρ(b,o) = ((∑_s w_s)^2 / ∑_s w_s^2) - 1,
    with w_s(b,o) = || a[o,:,s] ⊙ G[b,o,:,s] ||_2 after trimming tiny segments per row.
    Aggregate by a high quantile (e.g. p95) over batches/outputs to obtain rho_gate.
    Small rho_gate suggests near-exclusive gates; large rho_gate suggests
    multi-segment participation.  No spectral bound follows from this statistic.

    3) Build the base inverse B^{-1}:
    Canonicalize the caller's preconditioner (callable, diagonal, or dense SPD),
    or build a Jacobi snapshot from the operator (matrix-free is supported).

    4) Assemble hinge columns U:
    From each segmented provider, lift hinge geometry to parameter space:
        u_(o,s) ≈ (a_{o,s} · g_{o,s}) ⊙ k_{o,s} (via VJP hooks exposed by the adaptor).
    Columns are concatenated across providers (with correct parameter offsets),
    optionally pruned by energy and orthonormalized. If parameter scaling S is in effect,
    columns are scaled to the solve coordinates (U ← S·U).

    5) Preconditioner:
    Wrap B^{-1} with a robust Woodbury inverse of (B + U U^T). Setup costs O(n r) and
    a tiny r×r Cholesky; applies cost O(n r).

    6) Optional balancing coarse space:
    In balancing/hybrid modes, or when the solver stalls in a high-rho_gate or
    high-directional-defect regime, build a coarse space Z from {U, recycled
    columns, gate-graph columns, residual-Krylov supplements}.  Ordinary PCG
    then uses the fixed SPD balancing inverse.

    7) PCG:
    Run PCG with λ-aware stopping budgets. Diagnostics (iterations, relres, ranks, rho_gate, etc.)
    are recorded in `self.state` for logging and policy decisions.

    ------------------------------------------------------------------------------
    The rho_gate heuristic (used for policy)
    ------------------------------------------------------------------------------
    • For each (batch b, output o), compute segment weights w_s from cached gates:
        w_s(b,o) = || a[o,:,s] ⊙ G[b,o,:,s] ||_2  (L2 over the “width” within a segment).
    After trimming segments smaller than a fraction of the row maximum, set
        ρ(b,o) = ((∑_s w_s)^2 / ∑_s w_s^2) - 1  ≥ 0.
    The mixin stores rho_gate = quantile_q{ρ(b,o)} (default q=0.95) and a scale proxy
    (≈ #active segments - 1) to form a normalized decision variable.
    • Intuition: rho_gate≈0 → almost one segment dominates each row. Larger
      rho_gate indicates multi-segment participation that may benefit from
      low-rank correction or balancing.

    ------------------------------------------------------------------------------
    Basis construction for low-rank and coarse spaces
    ------------------------------------------------------------------------------
    • Hinge columns U (per provider): columns derived from hinge geometry and residual
    weights; assembled into the global parameter space using provider offsets. Optional
    pruning by D_lm^{-1/2} energy.

    • Gate-graph basis (optional): build W = a ⊙ g over segments, take top eigenvectors of
    WᴴW, and map them through Jᴴ (via `_Jtr_multi`/`_Jtr`) to obtain additional columns.

    • Residual-Krylov supplement (optional): a tiny block subspace iteration that targets
    diagnostic outliers of (M^{-1}A - I) using repeated applications of the preconditioner.

    ------------------------------------------------------------------------------
    Modes and policy knobs
    ------------------------------------------------------------------------------
    • Modes: "certified", "base", "woodbury", "balancing", and "hybrid".
      Legacy "deflated" names are mapped to balancing with a deprecation warning.
    • Low-gate-participation path: if rho_gate is below absolute/relative thresholds,
      use B^{-1} only or a tiny rank (configurable).
    • High-participation / stall path: build Z from {U, gate-graph, Krylov, recycled}
      and use the fixed balancing preconditioner for ordinary PCG.
    • Budgets adapt to λ (looser when overdamped, tighter otherwise); see
    `spla_overdamped_cutoff`, `spla_rtol_base`, `spla_maxit`, `spla_rank`, etc.

    ------------------------------------------------------------------------------
    Requirements & assumptions
    ------------------------------------------------------------------------------
    • Either an explicit SPD `A` or a `matvec` closure must be provided.
    • Segmented providers (`SegmentedAdaptor`) must be able to build caches containing
    gate arrays (a,g[,h]) and implement `spla_hinge_columns`. Optional hooks
    `_Jtr_multi` / `_Jtr` enable the gate-graph basis.
    • Optional parameter scaling S: if `_last_S_diag` is present, all low-rank columns are
    scaled into the solve coordinates (U ← S·U) to keep the Woodbury/balancing consistent.
    • The tiny dense systems (r×r) are solved with Cholesky; robustness guards add jitter
    if needed to preserve SPD.

    ------------------------------------------------------------------------------
    Complexity (typical)
    ------------------------------------------------------------------------------
    • Setup: O(n r) to assemble U (often tens of columns) + O(r^3) for small Cholesky.
    • Apply: O(n r) per preconditioner call; PCG iteration count typically drops sharply
    once U captures the active hinge bands.

    The mixin records diagnostics in `self.state`, e.g.:
    "spla_rho_gate", "spla_rho_scale", "spla_r_used", "spla_balancing_used",
    "spla_diag_source", and recent PCG stats. These drive logging and policy decisions.
    """

    # -------------------------------------------------------------------------
    # region Provider cache collection & rho_gate computation
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def _spla_collect_provider_caches(self):
        # Lazy import to avoid circular dependency
        from nestynet.adaptors.adaptors import SegmentedAdaptor
        provs, caches, weights = [], [], []
        hook_reports = []
        maxB = int(getattr(self, "spla_batch_cap", 512))
        with registry.use_provider_offsets(self.provider_offsets):
            for rm in self.residual_modules:
                plist = getattr(rm, "providers", None) or ([getattr(rm, "adaptor", None)] if hasattr(rm,"adaptor") else [])
                for pr in plist:
                    if pr is None: continue
                    def _hook_report(_cache=None, _pr=pr):
                        sem_hook = getattr(_pr, "spla_cache_semantics", None)
                        if callable(sem_hook):
                            try:
                                sem = dict(sem_hook(_cache))
                                sem.setdefault("provider", type(_pr).__name__)
                                return sem
                            except Exception as exc:
                                return {
                                    "provider": type(_pr).__name__,
                                    "spla_cache_semantics_error": str(exc),
                                }
                        return {
                            "provider": type(_pr).__name__,
                            "hooks": {
                                "spla_atomic_hinges": callable(getattr(_pr, "spla_atomic_hinges", None)),
                                "spla_solver_blocks": callable(getattr(_pr, "spla_solver_blocks", None)),
                                "spla_parameter_blocks": callable(getattr(_pr, "spla_parameter_blocks", None)),
                                "spla_normal_matmat": callable(getattr(_pr, "spla_normal_matmat", None)),
                                "normal_matmat": callable(getattr(_pr, "normal_matmat", None)),
                                "spla_selected_normal": callable(getattr(_pr, "spla_selected_normal", None)),
                                "selected_normal": callable(getattr(_pr, "selected_normal", None)),
                                "spla_diag_jtj": callable(getattr(_pr, "spla_diag_jtj", None)),
                            },
                        }
                    hook = getattr(pr, "spla_atomic_hinges", None)
                    if not (isinstance(pr, SegmentedAdaptor) or callable(hook)):
                        self.state["spla_provider_geometry_skipped_reason"] = "missing_spla_atomic_hinges"
                        hook_reports.append({**_hook_report(None), "available": False, "reason": "missing_spla_atomic_hinges"})
                        continue
                    segs = pr._active_segments() if hasattr(pr,"_active_segments") else None
                    try: pr.pre_block(block=dict(segments=segs))
                    except Exception: pass
                    x,y,y_sigma = self._spla_pick_batch_for_provider(rm, pr, maxB=maxB)
                    try:
                        cache = pr.build_cache((x,y,y_sigma))
                    except Exception as exc:
                        self.state["spla_provider_geometry_skipped_reason"] = f"build_cache:{exc}"
                        hook_reports.append({**_hook_report(None), "available": False, "reason": f"build_cache:{exc}"})
                        continue
                    hook_reports.append({**_hook_report(cache), "available": True})
                    provs.append(pr)
                    caches.append(cache)
                    weights.append(float(getattr(rm, "weight", 1.0)))
        self.state["spla_provider_geometry_count"] = int(len(provs))
        self.state["spla_provider_hook_report"] = tuple(hook_reports)
        return provs, caches, weights

    @torch.no_grad()
    def _spla_pick_batch_for_provider(self, rm, pr, maxB=None):
        if getattr(rm, "dataloader", None) is not None:
            batch = next(iter(rm.dataloader))
            x,y,y_sigma = rm.get_data_batch(batch, self.device)
            if maxB is not None and x.size(0)>maxB:
                idx = torch.randint(0, x.size(0), (maxB,), device=self.device)
                x,y = x.index_select(0,idx), y.index_select(0,idx)
                y_sigma = None if y_sigma is None else y_sigma.index_select(0,idx)
            return x,y,y_sigma
        bm = getattr(pr, "base_model", None)
        Nx = int(getattr(bm, "Nx_size", 1)); O = int(getattr(bm, "Nout_size", 1))
        B = int(getattr(self, "spla_synth_batch", 64))
        x = torch.zeros(B, Nx, device=self.device, dtype=self.params[0].dtype)
        y = torch.zeros(B, O,  device=self.device, dtype=self.params[0].dtype)
        return x,y,None

    def _spla_compute_rho(self):
        """Collect segmented providers once and compute/store rho_gate and its scale."""
        provs, caches, weights = self._spla_collect_provider_caches()
        if not bool(getattr(self, "spla_gate_heuristic_enable", True)):
            self.state["spla_rho_gate"] = None
            self.state["spla_rho_gate_source"] = "disabled"
            self.state["spla_rho_scale"] = 0.0
            self._spla_record_overlap_certificate_status(rho_gate=None, block_count=0)
            return provs, caches, weights, None, 0.0
        if not provs:
            self.state["spla_rho_gate"] = 0.0
            self.state["spla_rho_gate_source"] = "none"
            self.state["spla_rho_scale"] = 0.0
            self._spla_record_overlap_certificate_status(rho_gate=0.0, block_count=0)
            return provs, caches, weights, 0.0, 0.0

        rho_vals, rho_scales = [], []
        q = float(getattr(self, "spla_gate_quantile", 0.95) or 0.95)
        row_tol = float(self._spla_cfg_alias_value("spla_gate_row_tol", "spla_rho_row_tol", 0.03))
        for pr, cache in zip(provs, caches):
            overlap_source = self._spla_overlap_source_for_cache(cache)
            if overlap_source == "responsibility":
                self.state["spla_overlap_source"] = "responsibility"
                self.state["spla_model_family"] = "mixture"
                if self._spla_mixture_scalar_output_guard(cache, context="responsibility overlap diagnostic"):
                    q95 = _rho_gate_mixture_from_cache(
                        cache,
                        trim=float(getattr(self, "spla_mixture_trim", 1e-4) or 0.0),
                        q=q,
                    )
                    self.state["spla_mixture_rho_gate"] = float(q95)
                else:
                    q95 = 0.0
                    self.state["spla_mixture_rho_gate"] = None
            else:
                use_h = bool(getattr(self, "spla_rho_use_h", False))
                q95 = _rho_gate_from_cache(pr, cache, use_h=use_h, row_tol=row_tol, q=q)
                self.state["spla_overlap_source"] = "hinge"
                if self.state.get("spla_model_family", "auto") == "auto":
                    self.state["spla_model_family"] = "hinge"
            rho_vals.append(q95)
            S = int(cache.get("S", getattr(pr.base_model, "num_segments", 1))) if isinstance(cache, dict) else int(getattr(pr.base_model, "num_segments", 1))
            rho_scales.append(max(0, S - 1))
        rho_gate = max(rho_vals) if rho_vals else 0.0
        rho_scale = max(rho_scales) if rho_scales else 0.0
        self.state["spla_rho_gate"] = float(rho_gate)
        self.state["spla_rho_gate_quantile"] = float(q)
        self.state["spla_rho_gate_row_tol"] = float(row_tol)
        self.state["spla_rho_gate_source"] = self.state.get("spla_overlap_source", None)
        self.state["spla_rho_scale"] = float(rho_scale)
        self._spla_record_overlap_certificate_status(rho_gate=rho_gate, block_count=len(provs))
        return provs, caches, weights, rho_gate, rho_scale

    def _spla_record_overlap_certificate_status(self, *, rho_gate, block_count: int) -> None:
        for key in ("spla_rho_lev", "spla_rho_gamma", "spla_rho_coherence", "spla_defect_exact"):
            self.state[key] = None
        self.state["spla_certificate_row_count"] = 0
        self.state["spla_certificate_graph_available"] = False
        self.state["spla_certificate_aggregate_available"] = False
        self.state["spla_certificate_aggregate_block_count"] = int(block_count)
        mode = str(getattr(self, "spla_certificate_mode", "off") or "off").lower()
        if mode in {"off", "none", "disabled"}:
            self.state["spla_certificate_available"] = False
            self.state["spla_certificate_kind"] = "none"
            self.state["spla_certificate_requested_kind"] = None
            self.state["spla_certificate_rho_gate"] = None if rho_gate is None else float(rho_gate)
            self.state["spla_certificate_block_count"] = int(block_count)
            self.state["spla_certificate_unavailable_reason"] = "certificate_mode_off"
            return
        if mode == "auto":
            mode = "damping_only"
        if mode not in {"full", "damping_only"}:
            self.state["spla_certificate_available"] = False
            self.state["spla_certificate_kind"] = "none"
            self.state["spla_certificate_requested_kind"] = mode
            self.state["spla_certificate_rho_gate"] = None if rho_gate is None else float(rho_gate)
            self.state["spla_certificate_block_count"] = int(block_count)
            self.state["spla_certificate_unavailable_reason"] = f"unsupported_certificate_kind:{mode}"
            return
        self.state["spla_certificate_available"] = False
        self.state["spla_certificate_kind"] = "none"
        self.state["spla_certificate_requested_kind"] = mode
        self.state["spla_certificate_rho_gate"] = None if rho_gate is None else float(rho_gate)
        self.state["spla_certificate_block_count"] = int(block_count)
        self.state["spla_certificate_unavailable_reason"] = (
            "exact weighted residual-row Jacobian has not been assembled for this solve"
        )

    def _spla_certificate_mode_requested(self, n: Optional[int] = None) -> tuple[str, Optional[str]]:
        mode = str(getattr(self, "spla_certificate_mode", "off") or "off").lower()
        if mode in {"off", "none", "disabled"}:
            diag_mode = str(getattr(self, "spla_leverage_diagnostic_mode", "off") or "off").lower()
            if diag_mode in {"off", "none", "disabled"}:
                return "none", None
            if diag_mode == "small_system":
                max_n = int(getattr(self, "spla_exact_diagnostics_max_n", 0) or 0)
                if max_n <= 0 or n is None or int(n) > max_n:
                    return "none", "leverage_small_system_skip"
                mode = "damping_only"
            elif diag_mode == "periodic":
                every = max(1, int(getattr(self, "spla_certificate_every", 10) or 10))
                it = int(self.state.get("iter", 0) or 0)
                if it % every != 0:
                    return "none", f"leverage_periodic_skip:{every}"
                mode = "damping_only"
            elif diag_mode in {"full", "always"}:
                mode = "damping_only"
            else:
                return "none", f"unsupported_leverage_diagnostic_mode:{diag_mode}"
        if mode == "auto":
            mode = "damping_only"
        if mode not in {"full", "damping_only"}:
            return "none", f"unsupported_certificate_kind:{mode}"
        every = int(getattr(self, "spla_certificate_every", 0) or 0)
        if every > 1:
            it = int(self.state.get("iter", 0) or 0)
            if it % every != 0:
                return "none", f"certificate_schedule_skip:{every}"
        return mode, None

    def _spla_certificate_unavailable(
        self,
        *,
        mode: str,
        reason: str,
        rho_gate=None,
        block_count: int = 0,
        row_count: int = 0,
    ) -> None:
        for key in ("spla_rho_lev", "spla_rho_gamma", "spla_rho_coherence", "spla_defect_exact"):
            self.state[key] = None
        self.state["spla_certificate_available"] = False
        self.state["spla_certificate_kind"] = "none"
        self.state["spla_certificate_requested_kind"] = None if mode == "none" else mode
        self.state["spla_certificate_rho_gate"] = None if rho_gate is None else float(rho_gate)
        self.state["spla_certificate_block_count"] = int(block_count)
        self.state["spla_certificate_row_count"] = int(row_count)
        self.state["spla_certificate_graph_available"] = False
        self.state["spla_certificate_aggregate_available"] = False
        self.state["spla_certificate_aggregate_block_count"] = int(block_count)
        self.state["spla_certificate_unavailable_reason"] = str(reason)

    def _spla_certificate_blocks(self, n: int, device) -> list[SPLAParameterBlock]:
        n = int(n)
        use_segment_blocks = self.state.get("spla_base", None) == "segment_block"
        raw_blocks = self.state.get("_spla_segment_parameter_blocks", ()) if use_segment_blocks else ()
        if use_segment_blocks and not raw_blocks:
            raise RuntimeError("segment_block certificate requires runtime parameter blocks")
        blocks: list[SPLAParameterBlock] = []
        seen = torch.zeros(n, device=device, dtype=torch.bool)
        for raw in raw_blocks or ():
            idx = raw.indices if isinstance(raw, SPLAParameterBlock) else torch.as_tensor(raw, device=device)
            idx = idx.to(device=device, dtype=torch.long).reshape(-1)
            if idx.numel() == 0:
                raise RuntimeError("certificate block has no parameters")
            if bool(((idx < 0) | (idx >= n)).any().item()):
                raise RuntimeError("certificate block index out of bounds")
            if int(torch.unique(idx).numel()) != int(idx.numel()):
                raise RuntimeError("certificate block contains duplicate parameter indices")
            if bool(seen.index_select(0, idx).any().item()):
                raise RuntimeError("certificate parameter blocks overlap")
            idx = torch.sort(idx).values
            seen.index_fill_(0, idx, True)
            if isinstance(raw, SPLAParameterBlock):
                meta = dict(raw.metadata)
                ident = raw.identity
            else:
                meta = {"kind": "runtime"}
                ident = ("runtime", int(idx[0].item()), int(idx[-1].item()) + 1)
            blocks.append(SPLAParameterBlock(indices=idx, identity=ident, metadata=meta))
        missing = torch.nonzero(~seen, as_tuple=False).flatten()
        if use_segment_blocks and missing.numel() > 0 and not bool(
            self.state.get("spla_segment_block_allows_diag_fallback", False)
        ):
            raise RuntimeError("segment_block certificate partition does not cover all solved coordinates")
        for j in missing.tolist():
            blocks.append(
                SPLAParameterBlock(
                    indices=torch.tensor([int(j)], device=device, dtype=torch.long),
                    identity=("diag", int(j)),
                    metadata={
                        "kind": "diag_fallback",
                        "source": "segment_block_uncovered" if use_segment_blocks else "jacobi",
                    },
                )
            )
        max_blocks = int(getattr(self, "spla_certificate_max_blocks", 0) or 0)
        if max_blocks > 0 and len(blocks) > max_blocks:
            raise RuntimeError(f"certificate block cap exceeded:{len(blocks)}>{max_blocks}")
        return blocks

    def _spla_provider_dense_jacobian(self, pr, data, cache, *, dtype, device) -> Tensor:
        dense = getattr(pr, "dense_jacobian", None)
        if not callable(dense):
            raise RuntimeError(f"provider {type(pr).__name__} does not expose dense_jacobian")
        attempts = (
            lambda: dense(data, dtype=dtype, device=device),
            lambda: dense(data),
            lambda: dense(cache),
            lambda: dense(cache=cache),
        )
        last_exc: Optional[Exception] = None
        for call in attempts:
            try:
                J = call()
                if J is not None:
                    return torch.as_tensor(J, device=device)
            except TypeError as exc:
                last_exc = exc
                continue
        raise RuntimeError(f"provider {type(pr).__name__} dense_jacobian failed: {last_exc}")

    def save_spla_linearization_snapshot(
        self,
        prefix,
        *,
        n: Optional[int] = None,
        dtype=None,
        device=None,
    ) -> tuple[str, str]:
        """
        Save the current SPLA weighted row linearization as JSON metadata plus tensors.

        ``prefix`` may be a path with or without a suffix. The method writes
        ``<prefix>.json`` and ``<prefix>.pt`` and returns both filenames.
        """
        device = device if device is not None else getattr(self, "device", torch.device("cpu"))
        if dtype is None:
            params = list(getattr(self, "params", []) or [])
            dtype = params[0].dtype if params else torch.float64
        n = int(n if n is not None else getattr(self, "total_parameters", 0))
        if n <= 0:
            raise RuntimeError("cannot save SPLA snapshot without a positive solve dimension")

        blocks = self._spla_certificate_blocks(n, device)
        product_ctx = self._spla_dense_product_context(n=n, dtype=dtype, device=device, enforce_row_cap=False)
        J = product_ctx.require_dense_rows()
        damping_diag = product_ctx.damping_diag

        path = Path(prefix)
        if path.suffix:
            path = path.with_suffix("")
        json_path = path.with_suffix(".json")
        tensor_path = path.with_suffix(".pt")
        json_path.parent.mkdir(parents=True, exist_ok=True)

        tensors = {
            "J_weighted": J.detach().cpu(),
            "damping_diag": damping_diag.detach().cpu(),
            "blocks": [block.indices.detach().cpu() for block in blocks],
        }
        torch.save(tensors, tensor_path)

        def _jsonable(value):
            if torch.is_tensor(value):
                if value.numel() == 1:
                    return _jsonable(value.detach().cpu().item())
                return {
                    "tensor_shape": list(value.shape),
                    "dtype": str(value.dtype),
                }
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            if isinstance(value, dict):
                return {str(k): _jsonable(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_jsonable(v) for v in value]
            return repr(value)

        instrumentation_keys = [
            "iter",
            "run_id",
            "spla_branch",
            "spla_base",
            "spla_diag_source",
            "spla_segment_block_source",
            "spla_segment_block_exact",
            "spla_segment_block_exact_unavailable_reason",
            "spla_segment_block_graph_aggregate_used",
            "spla_segment_block_graph_aggregate_reason",
            "spla_r_used",
            "spla_controller_rank_selected",
            "spla_controller_eta_selected",
            "spla_controller_eta_probe_selected",
            "spla_rhs_eta_dir",
            "spla_base_rhs_eta_dir",
            "spla_certificate_available",
            "spla_certificate_kind",
            "spla_certificate_unavailable_reason",
            "spla_rho_gate",
            "spla_rho_lev",
            "spla_rho_gamma",
            "spla_rho_coherence",
            "spla_defect_exact",
            "spla_certificate_aggregate_available",
            "spla_certificate_aggregate_rho_lev",
            "spla_certificate_aggregate_rho_gamma",
            "spla_balancing_used",
            "spla_balancing_source",
            "spla_balancing_regularized_coarse_solve",
            "spla_final_relres_exact",
            "pcg_its",
            "pcg_relres",
            "pcg_rtol_alg",
        ]
        timing_state = {
            k: v for k, v in self.state.items()
            if isinstance(k, str) and (k.startswith("spla_") or k.startswith("pcg_")) and (k.endswith("_ms_last") or k.endswith("_ms_total"))
        }
        meta = {
            "tensor_file": str(tensor_path),
            "n": int(n),
            "row_count": int(J.shape[0]),
            "block_count": int(len(blocks)),
            "lam": float(self.state.get("lam", 0.0) or 0.0),
            "spla_base": self.state.get("spla_base", None),
            "spla_segment_block_source": self.state.get("spla_segment_block_source", None),
            "instrumentation": {
                key: _jsonable(self.state.get(key, None))
                for key in instrumentation_keys
                if key in self.state
            },
            "timings": _jsonable(timing_state),
            "blocks": [
                {
                    "identity": repr(block.identity),
                    "size": int(block.indices.numel()),
                    "metadata": dict(block.metadata),
                }
                for block in blocks
            ],
        }
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return str(json_path), str(tensor_path)

    def _spla_weighted_jacobian_batches(
        self,
        *,
        n: int,
        dtype,
        device,
        enforce_row_cap: bool = True,
    ) -> tuple[SPLAWeightedJacobianBatch | SPLAWeightedProductBatch, ...]:
        from nestynet.optimizer.gauss_newton_ops import (
            _fetch_importance_weights,
            _fetch_target_sigma,
            _provider_build_cache_for_exact,
            _provider_residuals_for_exact,
            _provider_robust_kind,
            _provider_robust_scale_mode,
            _rho_and_weight,
        )

        n = int(n)
        total = int(getattr(self, "total_parameters", n))
        solve_amap = self._spla_current_solve_amap(n, device)
        if n != total and solve_amap is None:
            raise RuntimeError("certificate requires a global-to-local solve map for localized/block solves")
        full_n = total
        residual_modules = list(getattr(self, "residual_modules", []) or [])
        if not residual_modules:
            raise RuntimeError("no residual modules available for certificate rows")

        fallback_offsets: dict[int, int] = {}
        cur = 0
        for rm in residual_modules:
            for pr in getattr(rm, "providers", []) or []:
                if id(pr) not in fallback_offsets:
                    P = int(pr.num_parameters()) if callable(getattr(pr, "num_parameters", None)) else int(getattr(pr, "n_params"))
                    fallback_offsets[id(pr)] = cur
                    cur += P

        max_rows = int(getattr(self, "spla_certificate_max_rows", 0) or 0) if enforce_row_cap else 0
        robust_c = float(getattr(self, "robust_c", 1.345))
        eps_small = float(getattr(self, "vtiny", 1e-16))
        dense_oracle_enabled = bool(getattr(self, "spla_dense_oracle_enable", True))
        batches: list[SPLAWeightedJacobianBatch | SPLAWeightedProductBatch] = []
        row_count = 0
        max_batch_bytes = int(getattr(self, "spla_streaming_batch_max_bytes", 0) or 0)
        observed_batch_bytes = 0
        Sdiag = getattr(self, "_last_S_diag", None)
        global_Sdiag = None
        local_Sdiag = None
        if torch.is_tensor(Sdiag) and int(Sdiag.numel()) == full_n:
            global_Sdiag = Sdiag.to(device=device, dtype=dtype).reshape(-1)
        elif torch.is_tensor(Sdiag) and int(Sdiag.numel()) == n:
            local_Sdiag = Sdiag.to(device=device, dtype=dtype).reshape(-1)
        solve_inverse = None
        if solve_amap is not None and int(solve_amap.numel()) == n and n != full_n:
            solve_inverse = torch.full((full_n,), -1, dtype=torch.long, device=device)
            solve_inverse.index_copy_(
                0,
                solve_amap.to(device=device, dtype=torch.long).reshape(-1),
                torch.arange(n, device=device, dtype=torch.long),
            )

        holder = getattr(self, "provider_offsets", None)
        use_registry_context = holder is not None and not isinstance(holder, dict)
        ctx = registry.use_provider_offsets(holder) if use_registry_context else contextlib.nullcontext()
        with ctx:
            with torch.enable_grad():
                for rm in residual_modules:
                    for pr in getattr(rm, "providers", []) or []:
                        if dense_oracle_enabled:
                            dense = getattr(pr, "dense_jacobian", None)
                            if not callable(dense):
                                raise RuntimeError(f"provider {type(pr).__name__} does not expose dense_jacobian")
                        else:
                            if not callable(getattr(pr, "jvp", None)) or not callable(getattr(pr, "vjp", None)):
                                raise RuntimeError(
                                    f"provider {type(pr).__name__} does not expose jvp/vjp streaming products"
                                )
                        P = int(pr.num_parameters()) if callable(getattr(pr, "num_parameters", None)) else int(getattr(pr, "n_params"))
                        off = self._spla_provider_offset(pr, fallback_offsets)
                        if off < 0 or off + P > full_n:
                            raise RuntimeError(f"provider {type(pr).__name__} parameter offset outside solve coordinates")
                        uses_dl = (getattr(rm, "dataloader", None) is not None) and bool(getattr(pr, "uses_dataloader", True))
                        provider_scale = 1.0
                        if hasattr(self, "_distributed_provider_scale"):
                            try:
                                provider_scale = float(self._distributed_provider_scale(pr, uses_dataloader=uses_dl))
                            except Exception:
                                provider_scale = 1.0
                        if provider_scale <= 0.0 or not math.isfinite(provider_scale):
                            raise RuntimeError("certificate requires positive finite provider scale")
                        segs = pr._active_segments() if hasattr(pr, "_active_segments") else None
                        try:
                            pr.pre_block(block=dict(segments=segs))
                        except Exception:
                            pass

                        batch_rows: list[tuple[object, Tensor]] = []
                        nres_total = 0
                        for data in rm.batch_iter(device):
                            cache = _provider_build_cache_for_exact(pr, data, segments=segs)
                            r_rows = _provider_residuals_for_exact(pr, cache, data)
                            r_rows = torch.as_tensor(r_rows, device=device)
                            nres = int(r_rows.numel())
                            if nres <= 0:
                                continue
                            nres_total += nres
                            row_count += nres
                            if max_rows > 0 and row_count > max_rows:
                                raise RuntimeError(f"certificate row cap exceeded:{row_count}>{max_rows}")
                            robust_kind = _provider_robust_kind(rm, pr, self)
                            robust_scale_mode = _provider_robust_scale_mode(rm, pr, self)
                            target_sigma = _fetch_target_sigma(
                                cache,
                                r_rows,
                                opt=self,
                                robust_scale_mode=robust_scale_mode,
                            )
                            importance = _fetch_importance_weights(cache, r_rows)
                            t = r_rows / target_sigma
                            _rho, w_rb = _rho_and_weight(t, kind=robust_kind, c=robust_c, eps=eps_small)
                            row_weight = (
                                importance * w_rb / (target_sigma * target_sigma)
                            ).reshape(-1).real
                            if dense_oracle_enabled:
                                Jloc = self._spla_provider_dense_jacobian(
                                    pr, data, cache, dtype=dtype, device=device
                                ).to(device=device)
                                if Jloc.dim() != 2:
                                    Jloc = Jloc.reshape(nres, -1)
                                if int(Jloc.shape[0]) != nres:
                                    try:
                                        Jloc = Jloc.reshape(nres, -1)
                                    except RuntimeError as exc:
                                        raise RuntimeError("dense_jacobian row count does not match residual rows") from exc
                                if int(Jloc.shape[1]) != P:
                                    raise RuntimeError("dense_jacobian column count does not match provider parameter count")
                                batch_bytes = int(Jloc.numel()) * int(Jloc.element_size())
                                observed_batch_bytes = max(observed_batch_bytes, batch_bytes)
                                if max_batch_bytes > 0 and batch_bytes > max_batch_bytes:
                                    raise RuntimeError(
                                        f"streaming SPLA batch byte cap exceeded:{batch_bytes}>{max_batch_bytes}"
                                    )
                                batch_rows.append((Jloc, row_weight))
                            else:
                                batch_rows.append((cache, row_weight))
                        if nres_total <= 0 or not batch_rows:
                            continue
                        denom = float(rm._normalization_denominator(nres_total))
                        if denom <= 0.0 or not math.isfinite(denom):
                            raise RuntimeError("certificate requires positive finite residual normalization")
                        total_scale = (float(getattr(rm, "weight", 1.0)) * provider_scale) / denom
                        if total_scale <= 0.0 or not math.isfinite(total_scale):
                            raise RuntimeError("certificate requires positive finite residual-module weight")
                        scale = math.sqrt(total_scale)
                        for batch_payload, row_weight in batch_rows:
                            sqrt_w = torch.sqrt(row_weight.to(device=device).clamp_min(0.0)).to(dtype=dtype)
                            provider_globals = torch.arange(off, off + P, device=device, dtype=torch.long)
                            if solve_inverse is None:
                                local_cols = torch.arange(P, device=device, dtype=torch.long)
                                solve_cols = provider_globals
                                col_globals = provider_globals
                            else:
                                solve_pos = solve_inverse.index_select(0, provider_globals)
                                keep = solve_pos >= 0
                                local_cols = torch.nonzero(keep, as_tuple=False).flatten()
                                solve_cols = solve_pos.index_select(0, local_cols)
                                col_globals = provider_globals.index_select(0, local_cols)
                            col_scale = torch.ones(
                                int(local_cols.numel()),
                                dtype=torch.empty((), dtype=dtype, device=device).real.dtype,
                                device=device,
                            )
                            if global_Sdiag is not None and int(local_cols.numel()) > 0:
                                col_scale = col_scale * global_Sdiag.index_select(0, col_globals).real
                            if local_Sdiag is not None and int(local_cols.numel()) > 0:
                                col_scale = col_scale * local_Sdiag.index_select(0, solve_cols).real
                            metadata = {
                                "provider_id": id(pr),
                                "provider_offset": int(off),
                                "provider_parameters": int(P),
                                "residual_module_weight": float(getattr(rm, "weight", 1.0)),
                                "provider_scale": float(provider_scale),
                                "weight_space": "full_lm_operator",
                                "rows_are_sqrt_weighted": True,
                                "contains_geometry_weights": False,
                            }
                            if dense_oracle_enabled:
                                Jloc = torch.as_tensor(batch_payload, dtype=dtype, device=device)
                                Jw = (scale * sqrt_w.view(-1, 1)) * Jloc
                                batches.append(
                                    SPLAWeightedJacobianBatch(
                                        local_jacobian=Jw,
                                        local_cols=local_cols,
                                        solve_cols=solve_cols,
                                        col_scale=col_scale,
                                        metadata={**metadata, "product_source": "dense_jacobian"},
                                    )
                                )
                                continue

                            cache_product = batch_payload
                            nres_batch = int(row_weight.numel())
                            local_cols_c = local_cols.detach().clone()
                            solve_cols_c = solve_cols.detach().clone()
                            col_scale_c = col_scale.detach().clone()
                            sqrt_w_c = sqrt_w.detach().clone()
                            normal_row_weight_c = (float(total_scale) * row_weight).detach().clone()

                            def _apply_jz(
                                Zm,
                                *,
                                _pr=pr,
                                _cache=cache_product,
                                _P=P,
                                _nres=nres_batch,
                                _local_cols=local_cols_c,
                                _solve_cols=solve_cols_c,
                                _col_scale=col_scale_c,
                                _sqrt_w=sqrt_w_c,
                                _scale=scale,
                            ):
                                Zm = Zm.to(device=device, dtype=dtype)
                                k = int(Zm.shape[1])
                                if int(_local_cols.numel()) == 0:
                                    return Zm.new_zeros((_nres, k))
                                Vloc = Zm.new_zeros((_P, k))
                                active = Zm.index_select(0, _solve_cols.to(device=Zm.device))
                                active = active * _col_scale.to(device=Zm.device, dtype=Zm.real.dtype).to(dtype=Zm.dtype).view(-1, 1)
                                Vloc.index_copy_(0, _local_cols.to(device=Zm.device), active)
                                cols = []
                                for j in range(k):
                                    with torch.enable_grad():
                                        raw = _pr.jvp(_cache, Vloc[:, j])
                                    raw = torch.as_tensor(raw, device=Zm.device, dtype=Zm.dtype).reshape(-1)
                                    if int(raw.numel()) != _nres:
                                        raw = raw.reshape(_nres)
                                    cols.append((_scale * _sqrt_w.to(device=Zm.device, dtype=Zm.real.dtype).to(dtype=Zm.dtype)) * raw)
                                return torch.stack(cols, dim=1) if cols else Zm.new_zeros((_nres, 0))

                            def _apply_jt(
                                Ym,
                                *,
                                _pr=pr,
                                _cache=cache_product,
                                _P=P,
                                _n=n,
                                _nres=nres_batch,
                                _local_cols=local_cols_c,
                                _solve_cols=solve_cols_c,
                                _col_scale=col_scale_c,
                                _sqrt_w=sqrt_w_c,
                                _scale=scale,
                            ):
                                Ym = Ym.to(device=device, dtype=dtype)
                                k = int(Ym.shape[1])
                                out = Ym.new_zeros((_n, k))
                                if int(_local_cols.numel()) == 0:
                                    return out
                                weight = (_scale * _sqrt_w.to(device=Ym.device, dtype=Ym.real.dtype).to(dtype=Ym.dtype)).view(-1)
                                for j in range(k):
                                    cot = weight * Ym[:, j].reshape(_nres)
                                    with torch.enable_grad():
                                        raw = _pr.vjp(_cache, cot)
                                    raw = torch.as_tensor(raw, device=Ym.device, dtype=Ym.dtype).reshape(-1)
                                    if int(raw.numel()) != _P:
                                        raw = raw.reshape(_P)
                                    active = raw.index_select(0, _local_cols.to(device=Ym.device))
                                    active = active * _col_scale.to(device=Ym.device, dtype=Ym.real.dtype).to(dtype=Ym.dtype)
                                    out[:, j].index_add_(0, _solve_cols.to(device=Ym.device), active.reshape(-1))
                                return out

                            def _apply_normal(
                                Zm,
                                *,
                                _pr=pr,
                                _cache=cache_product,
                                _P=P,
                                _n=n,
                                _local_cols=local_cols_c,
                                _solve_cols=solve_cols_c,
                                _col_scale=col_scale_c,
                                _row_weight=normal_row_weight_c,
                            ):
                                normal = getattr(_pr, "spla_normal_matmat", None)
                                if not callable(normal):
                                    normal = getattr(_pr, "normal_matmat", None)
                                if not callable(normal):
                                    raise AttributeError("provider has no normal_matmat")
                                Zm = Zm.to(device=device, dtype=dtype)
                                k = int(Zm.shape[1])
                                out = Zm.new_zeros((_n, k))
                                if int(_local_cols.numel()) == 0:
                                    return out
                                Vloc = Zm.new_zeros((_P, k))
                                active = Zm.index_select(0, _solve_cols.to(device=Zm.device))
                                active = active * _col_scale.to(device=Zm.device, dtype=Zm.real.dtype).to(dtype=Zm.dtype).view(-1, 1)
                                Vloc.index_copy_(0, _local_cols.to(device=Zm.device), active)
                                with torch.enable_grad():
                                    raw = normal(
                                        _cache,
                                        Vloc,
                                        out_dim=None,
                                        row_weight=_row_weight.to(device=Zm.device, dtype=Zm.real.dtype),
                                    )
                                raw = torch.as_tensor(raw, device=Zm.device, dtype=Zm.dtype)
                                if raw.dim() == 1:
                                    raw = raw.reshape(-1, 1)
                                if int(raw.shape[0]) != _P:
                                    raw = raw.reshape(_P, k)
                                active_out = raw.index_select(0, _local_cols.to(device=Zm.device))
                                active_out = active_out * _col_scale.to(
                                    device=Zm.device,
                                    dtype=Zm.real.dtype,
                                ).to(dtype=Zm.dtype).view(-1, 1)
                                out.index_add_(0, _solve_cols.to(device=Zm.device), active_out)
                                return out

                            selected_normal_hook = getattr(pr, "spla_selected_normal", None)
                            if not callable(selected_normal_hook):
                                selected_normal_hook = getattr(pr, "selected_normal", None)

                            def _apply_selected_normal(
                                solve_indices,
                                *,
                                _pr=pr,
                                _cache=cache_product,
                                _solve_cols=solve_cols_c,
                                _local_cols=local_cols_c,
                                _col_scale=col_scale_c,
                                _row_weight=normal_row_weight_c,
                            ):
                                hook = getattr(_pr, "spla_selected_normal", None)
                                if not callable(hook):
                                    hook = getattr(_pr, "selected_normal", None)
                                if not callable(hook):
                                    raise AttributeError("provider has no selected-normal backend")
                                sel = torch.as_tensor(solve_indices, device=device, dtype=torch.long).reshape(-1)
                                if int(sel.numel()) <= 0:
                                    return torch.zeros(0, 0, dtype=dtype, device=device)
                                solve_cols_d = _solve_cols.to(device=device, dtype=torch.long)
                                eq = sel.reshape(-1, 1) == solve_cols_d.reshape(1, -1)
                                found = eq.any(dim=1)
                                if not bool(found.all().item()):
                                    raise RuntimeError("selected-normal solve index outside provider batch")
                                pos = torch.argmax(eq.to(torch.int64), dim=1).to(dtype=torch.long)
                                local_selected = _local_cols.to(device=device, dtype=torch.long).index_select(0, pos)
                                scales = _col_scale.to(device=device, dtype=torch.empty((), dtype=dtype, device=device).real.dtype).index_select(0, pos)
                                with torch.enable_grad():
                                    raw = hook(
                                        _cache,
                                        local_selected,
                                        out_dim=None,
                                        row_weight=_row_weight.to(device=device, dtype=scales.dtype),
                                        normalize=False,
                                    )
                                if raw is None:
                                    raise NotImplementedError("selected-normal backend unavailable for this cache")
                                H = torch.as_tensor(raw, device=device, dtype=dtype)
                                if H.dim() != 2 or int(H.shape[0]) != int(sel.numel()) or int(H.shape[1]) != int(sel.numel()):
                                    raise RuntimeError("selected-normal backend returned wrong shape")
                                scale_c = scales.to(dtype=dtype)
                                return scale_c.view(-1, 1) * H * scale_c.view(1, -1)

                            batches.append(
                                SPLAWeightedProductBatch(
                                    n=int(n),
                                    row_count=nres_batch,
                                    solve_cols=solve_cols,
                                    col_scale=col_scale,
                                    apply_jz=_apply_jz,
                                    apply_jt=_apply_jt,
                                    apply_normal=_apply_normal
                                    if (
                                        callable(getattr(pr, "spla_normal_matmat", None))
                                        or callable(getattr(pr, "normal_matmat", None))
                                    )
                                    else None,
                                    apply_selected_normal=_apply_selected_normal if callable(selected_normal_hook) else None,
                                    metadata={
                                        **metadata,
                                        "product_source": "provider_selected_normal"
                                        if callable(selected_normal_hook)
                                        else "provider_jvp_vjp",
                                    },
                                )
                            )

        if not batches:
            raise RuntimeError("no exact weighted residual rows assembled")
        self.state["spla_streaming_batch_max_observed_bytes"] = int(observed_batch_bytes)
        return tuple(batches)

    def _spla_assemble_certificate_rows(
        self,
        *,
        n: int,
        dtype,
        device,
        enforce_row_cap: bool = True,
    ) -> Tensor:
        if not bool(getattr(self, "spla_dense_oracle_enable", True)):
            raise RuntimeError("dense SPLA oracle disabled")
        max_n = int(getattr(self, "spla_dense_oracle_max_n", 4096) or 0)
        if max_n > 0 and int(n) > max_n:
            raise RuntimeError(f"dense SPLA oracle parameter cap exceeded:{int(n)}>{max_n}")
        batches = self._spla_weighted_jacobian_batches(
            n=int(n),
            dtype=dtype,
            device=device,
            enforce_row_cap=bool(enforce_row_cap),
        )
        max_rows = int(getattr(self, "spla_dense_oracle_max_rows", 0) or 0)
        row_count = int(sum(batch.row_count for batch in batches))
        if max_rows > 0 and row_count > max_rows:
            raise RuntimeError(f"dense SPLA oracle row cap exceeded:{row_count}>{max_rows}")
        dense_bytes = int(row_count) * int(n) * int(torch.empty((), dtype=dtype, device=device).element_size())
        self.state["spla_dense_oracle_estimated_bytes"] = int(dense_bytes)
        max_bytes = int(getattr(self, "spla_dense_oracle_max_bytes", 0) or 0)
        if max_bytes > 0 and dense_bytes > max_bytes:
            raise RuntimeError(f"dense SPLA oracle byte cap exceeded:{dense_bytes}>{max_bytes}")
        rows: list[Tensor] = []
        for batch in batches:
            Jsolve = torch.zeros(batch.row_count, int(n), dtype=dtype, device=device)
            if batch.active_col_count > 0:
                Jsolve.index_copy_(
                    1,
                    batch.solve_cols.to(device=device, dtype=torch.long),
                    batch.scaled_local_jacobian(dtype=dtype, device=device),
                )
            rows.append(Jsolve)
        return torch.cat(rows, dim=0)

    def _spla_dense_product_context(
        self,
        *,
        n: int,
        dtype,
        device,
        enforce_row_cap: bool = True,
    ) -> SPLAProductContext:
        try:
            J = self._spla_assemble_certificate_rows(
                n=int(n),
                dtype=dtype,
                device=device,
                enforce_row_cap=bool(enforce_row_cap),
            )
            damping_diag = self._spla_local_damping_diag(
                n=int(n),
                device=device,
                dtype=J.real.dtype,
                fail_closed=True,
            )
        except Exception as exc:
            self._spla_mark_product_context_unavailable(str(exc))
            raise
        ctx = SPLAProductContext(
            n=int(n),
            dtype=J.dtype,
            device=device,
            lam=float(self.state.get("lam", 0.0) or 0.0),
            damping_diag=damping_diag,
            dense_rows=J,
            weight_space="full_lm_operator",
            rows_are_sqrt_weighted=True,
            source="dense_weighted_residual_rows",
            dense_oracle=True,
        )
        self.state["spla_product_context_source"] = ctx.source
        self.state["spla_product_context_dense_oracle"] = bool(ctx.dense_oracle)
        self.state["spla_product_context_row_count"] = int(ctx.row_count)
        self.state["spla_product_context_batch_count"] = 0
        self.state["spla_product_context_selected_normal_batches"] = 0
        self.state["spla_product_context_normal_matmat_batches"] = 0
        self.state["spla_product_context_product_batches"] = 0
        self.state["spla_product_context_materialized_batches"] = 0
        self.state["spla_product_context_unavailable_reason"] = None
        return ctx

    def _spla_streaming_product_context(
        self,
        *,
        n: int,
        dtype,
        device,
        enforce_row_cap: bool = True,
    ) -> SPLAProductContext:
        try:
            batches = self._spla_weighted_jacobian_batches(
                n=int(n),
                dtype=dtype,
                device=device,
                enforce_row_cap=bool(enforce_row_cap),
            )
            real_dtype = torch.empty((), dtype=dtype, device=device).real.dtype
            damping_diag = self._spla_local_damping_diag(
                n=int(n),
                device=device,
                dtype=real_dtype,
                fail_closed=True,
            )
        except Exception as exc:
            self._spla_mark_product_context_unavailable(str(exc))
            raise
        ctx = SPLAProductContext(
            n=int(n),
            dtype=dtype,
            device=device,
            lam=float(self.state.get("lam", 0.0) or 0.0),
            damping_diag=damping_diag,
            batches=tuple(batch for batch in batches if isinstance(batch, SPLAWeightedJacobianBatch)),
            product_batches=tuple(batch for batch in batches if isinstance(batch, SPLAWeightedProductBatch)),
            weight_space="full_lm_operator",
            rows_are_sqrt_weighted=True,
            source="streamed_weighted_residual_products",
            dense_oracle=False,
        )
        self.state["spla_product_context_source"] = ctx.source
        self.state["spla_product_context_dense_oracle"] = bool(ctx.dense_oracle)
        self.state["spla_product_context_row_count"] = int(ctx.row_count)
        self.state["spla_product_context_batch_count"] = int(len(batches))
        self.state["spla_product_context_selected_normal_batches"] = int(
            sum(1 for batch in ctx.product_batches if getattr(batch, "apply_selected_normal", None) is not None)
        )
        self.state["spla_product_context_normal_matmat_batches"] = int(
            sum(1 for batch in ctx.product_batches if getattr(batch, "apply_normal", None) is not None)
        )
        self.state["spla_product_context_product_batches"] = int(len(ctx.product_batches))
        self.state["spla_product_context_materialized_batches"] = int(len(ctx.batches))
        self.state["spla_product_context_unavailable_reason"] = None
        return ctx

    def _spla_mark_product_context_unavailable(self, reason: str) -> None:
        self.state["spla_product_context_source"] = ""
        self.state["spla_product_context_dense_oracle"] = False
        self.state["spla_product_context_row_count"] = 0
        self.state["spla_product_context_batch_count"] = 0
        self.state["spla_product_context_selected_normal_batches"] = 0
        self.state["spla_product_context_normal_matmat_batches"] = 0
        self.state["spla_product_context_product_batches"] = 0
        self.state["spla_product_context_materialized_batches"] = 0
        self.state["spla_product_context_unavailable_reason"] = str(reason)

    def _spla_aggregate_certificate_blocks(
        self,
        blocks: list[SPLAParameterBlock],
        gamma_graph: Optional[Tensor],
    ) -> list[SPLAParameterBlock]:
        if not torch.is_tensor(gamma_graph) or gamma_graph.numel() == 0:
            return blocks
        S = len(blocks)
        if S <= 1 or int(gamma_graph.shape[0]) != S or int(gamma_graph.shape[1]) != S:
            return blocks
        threshold = max(0.0, float(getattr(self, "spla_certificate_graph_aggregate_threshold", 0.0) or 0.0))
        G = gamma_graph.detach().real
        parent = list(range(S))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        for i in range(S):
            for j in range(i + 1, S):
                if float(max(G[i, j].item(), G[j, i].item())) > threshold:
                    union(i, j)

        comps: dict[int, list[int]] = {}
        for i in range(S):
            comps.setdefault(find(i), []).append(i)
        if len(comps) == S:
            return blocks

        agg: list[SPLAParameterBlock] = []
        for members in sorted(comps.values(), key=lambda xs: min(xs)):
            if len(members) == 1:
                agg.append(blocks[members[0]])
                continue
            idx = torch.sort(torch.cat([blocks[k].indices.reshape(-1) for k in members], dim=0)).values
            agg.append(
                SPLAParameterBlock(
                    indices=idx,
                    identity=("gamma_component", tuple(int(k) for k in members)),
                    metadata={"kind": "gamma_aggregate", "members": tuple(int(k) for k in members)},
                )
            )
        return agg

    def _spla_maybe_compute_overlap_certificate(self, *, n: int, dtype, device) -> None:
        mode, reason = self._spla_certificate_mode_requested(int(n))
        rho_gate = self.state.get("spla_rho_gate", self.state.get("spla_rho_hat", None))
        if reason is not None:
            self._spla_certificate_unavailable(mode=mode, reason=reason, rho_gate=rho_gate)
            return
        if mode == "none":
            return
        if (
            self.state.get("spla_base", None) != "segment_block"
            or self.state.get("spla_segment_block_source", None)
            not in {"exact_weighted_residual_rows", "streamed_weighted_residual_products"}
        ):
            self._spla_certificate_unavailable(
                mode=mode,
                reason="active_base_is_not_exact_certificate_matrix",
                rho_gate=rho_gate,
                block_count=int(self.state.get("spla_segment_blocks", 0) or 0),
            )
            return
        try:
            blocks = self._spla_certificate_blocks(int(n), device)
            product_ctx = self._spla_dense_product_context(n=int(n), dtype=dtype, device=device)
            J = product_ctx.require_dense_rows()
            damping_diag = product_ctx.damping_diag
            lam = float(self.state.get("lam", 0.0) or 0.0)
            max_n = int(getattr(self, "spla_exact_diagnostics_max_n", 0) or 0)
            compute_exact = bool(mode == "full" and max_n > 0 and int(n) <= max_n)
            diag = compute_overlap_diagnostics(
                J,
                blocks,
                damping_diag=damping_diag,
                lam=lam,
                rho_gate=rho_gate,
                certificate_kind=mode,
                build_graph=bool(getattr(self, "spla_certificate_build_graph", True)),
                compute_coherence=bool(getattr(self, "spla_certificate_compute_coherence", False)),
                compute_exact=compute_exact,
                row_batch_size=int(getattr(self, "spla_certificate_row_batch_size", 256) or 256),
            )
        except Exception as exc:
            try:
                block_count = len(self._spla_certificate_blocks(int(n), device))
            except Exception:
                block_count = 0
            self._spla_certificate_unavailable(
                mode=mode,
                reason=str(exc),
                rho_gate=rho_gate,
                block_count=block_count,
            )
            return

        snapshot = diag.to_snapshot_dict()
        self.state["_spla_overlap_certificate"] = snapshot
        self.state["spla_certificate_available"] = bool(diag.certified)
        self.state["spla_certificate_kind"] = diag.certificate_kind if diag.certified else "none"
        self.state["spla_certificate_requested_kind"] = mode
        self.state["spla_certificate_rho_gate"] = None if rho_gate is None else float(rho_gate)
        self.state["spla_certificate_block_count"] = int(diag.block_count)
        self.state["spla_certificate_row_count"] = int(diag.row_count)
        self.state["spla_certificate_unavailable_reason"] = diag.unavailable_reason
        self.state["spla_rho_lev"] = diag.rho_lev
        self.state["spla_rho_gamma"] = diag.rho_gamma
        self.state["spla_rho_coherence"] = diag.rho_coherence
        self.state["spla_defect_exact"] = diag.defect_exact
        self.state["spla_eig_min_exact"] = diag.eig_min_exact
        self.state["spla_eig_max_exact"] = diag.eig_max_exact
        graph = diag.gamma_lev
        if torch.is_tensor(graph):
            self.state["spla_certificate_graph_available"] = True
            self.state["spla_certificate_graph_edges"] = int((graph > 0).sum().item())
            self.state["_spla_gamma_lev_graph"] = graph.detach().clone()
            agg_blocks = self._spla_aggregate_certificate_blocks(blocks, graph)
            self.state["spla_certificate_aggregate_block_count"] = int(len(agg_blocks))
            if len(agg_blocks) < len(blocks):
                agg_diag = compute_overlap_diagnostics(
                    J,
                    agg_blocks,
                    damping_diag=damping_diag,
                    lam=lam,
                    rho_gate=rho_gate,
                    certificate_kind=mode,
                    build_graph=bool(getattr(self, "spla_certificate_build_graph", True)),
                    compute_coherence=bool(getattr(self, "spla_certificate_compute_coherence", False)),
                    compute_exact=compute_exact,
                    row_batch_size=int(getattr(self, "spla_certificate_row_batch_size", 256) or 256),
                )
                self.state["_spla_overlap_certificate_aggregate"] = agg_diag.to_snapshot_dict()
                self.state["spla_certificate_aggregate_available"] = bool(agg_diag.certified)
                self.state["spla_certificate_aggregate_rho_lev"] = agg_diag.rho_lev
                self.state["spla_certificate_aggregate_rho_gamma"] = agg_diag.rho_gamma
                self.state["spla_certificate_aggregate_defect_exact"] = agg_diag.defect_exact
                self.state["spla_certificate_aggregate_unavailable_reason"] = agg_diag.unavailable_reason
            else:
                self.state["spla_certificate_aggregate_available"] = False
                self.state["spla_certificate_aggregate_rho_lev"] = None
                self.state["spla_certificate_aggregate_rho_gamma"] = None
                self.state["spla_certificate_aggregate_defect_exact"] = None
                self.state["spla_certificate_aggregate_unavailable_reason"] = "no_strong_gamma_components"
        else:
            self.state["spla_certificate_graph_available"] = False
            self.state["spla_certificate_graph_edges"] = 0
            self.state["spla_certificate_aggregate_available"] = False
            self.state["spla_certificate_aggregate_block_count"] = int(diag.block_count)
            self.state["spla_certificate_aggregate_unavailable_reason"] = "gamma_graph_unavailable"
    # endregion Provider cache collection & rho_gate computation

    # -------------------------------------------------------------------------
    # region Basis assembly: U columns (hinge), gate-graph, and Krylov
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def _spla_build_U(self, r_total: int, provs_caches=None):
        it = int(self.state.get("iter", -1))
        cache_state = self.state.get("_spla_cache", None)
        if cache_state and cache_state.get("iter", -2) == it and cache_state.get("r", -1) == r_total:
            U = cache_state.get("U", None)
            if U is not None: return U

        if provs_caches is None:
            provs, caches = self._spla_collect_provider_caches()[:2]
        else:
            provs, caches = provs_caches[:2]
        if not provs: return None

        # --- NEW: deterministic fallback offsets in local order ---
        fallback_offsets, cur = {}, 0
        for _pr in provs:
            if id(_pr) not in fallback_offsets:
                fallback_offsets[id(_pr)] = cur
                cur += int(_pr.num_parameters())

        n_total = int(self.total_parameters)
        rpp = int(getattr(self, "spla_per_provider_cap", 0)) or max(1, math.ceil(r_total/len(provs)))
        mode = str(getattr(self, "spla_gate_mode", "curv"))
        wres = bool(getattr(self, "spla_weight_residual", True))

        cols = []
        with registry.use_provider_offsets(self.provider_offsets):
            for pr, cache in zip(provs, caches):
                # Providers are admitted on spla_atomic_hinges alone; hinge
                # columns are a separate capability. Skip (rather than crash)
                # providers that lack it or whose builder fails — the caller
                # falls back to the generic Ritz path.
                hook = getattr(pr, "spla_hinge_columns", None)
                if not callable(hook):
                    self.state["spla_hinge_columns_skipped_reason"] = "missing_spla_hinge_columns"
                    continue
                try:
                    out = hook(cache, rpp, mode=mode, weight_residual=wres)
                except Exception as exc:
                    self.state["spla_hinge_columns_skipped_reason"] = f"{type(exc).__name__}: {exc}"
                    continue
                if out is None: continue
                Uloc = out[0] if isinstance(out, (tuple, list)) else out
                if Uloc is None or Uloc.numel() == 0: continue

                # Robust offset resolution (ParamPack first, fallback if unregistered)
                off = self._spla_provider_offset(pr, fallback_offsets)
                P   = int(pr.num_parameters())

                for j in range(Uloc.shape[1]):
                    col = Uloc[:, j]
                    if torch.linalg.vector_norm(col) < 1e-12:
                        continue
                    v = torch.zeros(n_total, dtype=col.dtype, device=col.device)
                    v[off:off+P] = col
                    cols.append(v)
                    if len(cols) >= r_total: break
                if len(cols) >= r_total: break

        if not cols: return None

        U = torch.stack(cols, dim=1).to(device=self.device, dtype=self.params[0].dtype)

        # optional energy-capture pruning
        eta = float(getattr(self, "spla_eta", 0.0) or 0.0)
        D = self.state.get("_spla_diag_base", None)
        if eta > 0.0 and U.shape[1] > 1:
            squared_magnitude = U.abs().square()
            s2 = (
                (squared_magnitude / D.real.unsqueeze(1)).sum(0)
                if torch.is_tensor(D) and D.numel() == U.shape[0]
                else squared_magnitude.sum(0)
            )
            idx = torch.argsort(s2, descending=True)
            c = torch.cumsum(s2.index_select(0, idx), 0)
            k = min(int(torch.searchsorted(c, eta*c[-1]).item()) + 1, U.shape[1])
            U = U[:, idx[:k]]

        self.state["_spla_cache"] = {"iter": it, "r": int(U.shape[1]), "U": U}
        self.state["spla_r_used"] = int(U.shape[1])
        self.state["spla_U_norm"] = float(U.norm().item())
        return U

    # ---------- Coarse basis (A): gate-graph PCA ----------
    @torch.no_grad()
    def _spla_build_responsibility_graph_basis(
        self,
        r_target: int,
        device,
        dtype,
        provs_caches=None,
    ) -> Optional[torch.Tensor]:
        """
        Coarse columns for PDF mixtures from the responsibility-overlap graph.

        For each mixture provider, build C_st = Σ_i γ_is γ_it, take top segment
        modes, then lift each mode to parameter space with a VJP using row
        weights γ @ mode. Returned columns are already in solve coordinates.
        """
        if int(r_target) <= 0:
            return None
        if provs_caches is None:
            provs, caches = self._spla_collect_provider_caches()[:2]
        else:
            provs, caches = provs_caches
        mix_pairs = [(pr, cache) for pr, cache in zip(provs, caches) if self._spla_cache_uses_mixture(cache)]
        if not mix_pairs:
            return None

        r_pp = max(1, int(math.ceil(int(r_target) / len(mix_pairs))))
        fallback_offsets, cur = {}, 0
        for pr, _cache in zip(provs, caches):
            if id(pr) not in fallback_offsets:
                fallback_offsets[id(pr)] = cur
                cur += int(pr.num_parameters())

        cols: list[Tensor] = []
        with registry.use_provider_offsets(self.provider_offsets):
            for pr, cache in mix_pairs:
                if not self._spla_mixture_scalar_output_guard(cache, context="responsibility graph basis"):
                    continue
                gamma = _mixture_responsibilities_from_cache(cache, eps=float(getattr(self, "vtiny", 1e-30)))
                if gamma is None or gamma.numel() == 0:
                    continue
                trim = max(0.0, float(getattr(self, "spla_mixture_trim", 1e-4) or 0.0))
                if trim > 0.0:
                    gamma = torch.where(gamma >= trim, gamma, torch.zeros_like(gamma))
                B, S = int(gamma.shape[0]), int(gamma.shape[1])
                if B <= 0 or S <= 0:
                    continue

                try:
                    w_rows = pr._row_weights_from_cache(cache)
                except Exception:
                    w_rows = None
                if torch.is_tensor(w_rows):
                    if not self._spla_mixture_scalar_output_guard(
                        cache,
                        context="responsibility graph basis",
                        row_weights=w_rows,
                    ):
                        continue
                    w = w_rows.reshape(B, -1)[:, 0].to(device=gamma.device, dtype=gamma.dtype).clamp_min(0.0)
                    Gm = gamma.T @ (w.view(-1, 1) * gamma)
                    denom = w.sum().clamp_min(float(getattr(self, "vtiny", 1e-30)))
                    Gm = Gm / denom
                else:
                    Gm = gamma.T @ gamma / float(max(1, B))
                Gm = 0.5 * (Gm + Gm.T)
                try:
                    vals, vecs = torch.linalg.eigh(Gm)
                except RuntimeError:
                    continue
                if vals.numel() == 0:
                    continue
                order = torch.argsort(vals.real, descending=True)
                r_keep = max(1, min(r_pp, S, int(order.numel())))
                modes = vecs.index_select(1, order[:r_keep])

                Pprov = int(pr.num_parameters())
                try:
                    off = self._spla_provider_offset(pr, fallback_offsets)
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))
                for j in range(int(modes.shape[1])):
                    row = gamma @ modes[:, j]
                    if torch.is_tensor(w_rows):
                        row = row * w.reshape(-1)
                    row = row / float(max(1, B))
                    try:
                        col_loc = pr.vjp(cache, row.to(device=device, dtype=dtype), out_dim=0).reshape(-1)
                    except Exception:
                        continue
                    if int(col_loc.numel()) != Pprov:
                        continue
                    if torch.linalg.vector_norm(col_loc) <= 10.0 * float(getattr(self, "vtiny", 1e-30)):
                        continue
                    vglob = torch.zeros(int(self.total_parameters), device=device, dtype=dtype)
                    vglob[off:off + Pprov] = col_loc.to(device=device, dtype=dtype)
                    cols.append(vglob)
                    if len(cols) >= int(r_target):
                        break
                if len(cols) >= int(r_target):
                    break

        if not cols:
            return None
        U = torch.stack(cols, dim=1).contiguous()
        U = self._spla_scale_U_to_solve_space(U)
        if int(U.shape[1]) > int(r_target):
            U = U[:, : int(r_target)].contiguous()
        self.state["spla_U_resp"] = U.detach().clone()
        self.state["spla_mixture_graph_cols"] = int(U.shape[1])
        return torch.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)

    def _spla_build_gate_graph_basis(self, r_target: int, device, dtype) -> Optional[torch.Tensor]:
        """
        Gate-graph coarse space without global _Jtr hooks.

        For each provider:
        1) Build W ∈ R^{O×S} with W[o,s] ≈ || a[o,:,s] ⊙ ḡ[o,:,s] ||_2
            (L2 over width; mean over batch).
        2) Take top-r_pp eigenvectors of W^T W (segment modes) → R_os = W @ Vtop ∈ R^{O×r_pp}.
        3) Precompute per-output VJPs J_o^T(v_o) with v_o = 1/(B·O) (or weighted if available).
            Linearly combine those blocks with R_os[:,j] to build columns u_j.
        Returns U ∈ R^{n×r_target}, already scaled to the solver's coordinate system.
        """
        provs, caches, _ = self._spla_collect_provider_caches()
        if not provs or int(r_target) <= 0:
            return None
        if self._spla_any_mixture_cache(caches):
            r_mix = int(getattr(self, "spla_mixture_graph_cols", r_target) or r_target)
            U_resp = self._spla_build_responsibility_graph_basis(
                r_mix, device, dtype, provs_caches=(provs, caches)
            )
            if U_resp is not None:
                return U_resp
        if hasattr(self, "_distributed_is_initialized"):
            try:
                dist_active = bool(self._distributed_is_initialized())
            except Exception:
                dist_active = False
        else:
            try:
                dist_active = bool(torch.distributed.is_available() and torch.distributed.is_initialized())
            except Exception:
                dist_active = False

        # Rank budget per provider (at least 1)
        r_pp = max(1, int(math.ceil(r_target / len(provs))))

        # Fallback offsets in case a provider isn’t registered
        fallback_offsets, cur = {}, 0
        for pr in provs:
            if id(pr) not in fallback_offsets:
                fallback_offsets[id(pr)] = cur
                cur += int(pr.num_parameters())

        cols_global: list[torch.Tensor] = []
        with registry.use_provider_offsets(self.provider_offsets):
            for pr, cache in zip(provs, caches):
                # -- Extract and unify shapes --
                try:
                    a, g, _ = pr._spla_extract_agh(cache)  # a: (O, W*S_flat), g: (B,O,WS)/(B,O,S)/(B,O,W,S)
                except Exception:
                    continue
                O  = int(getattr(pr.base_model, "Nout_size", a.shape[0]))
                AS = int(a.shape[1])
                S_guess = getattr(pr.base_model, "num_segments", AS)
                if torch.is_tensor(S_guess): S_guess = int(S_guess.item())
                S = max(1, min(int(S_guess), AS))
                Ww = max(1, AS // S)
                if Ww * S != AS:  # defensive fallback
                    S, Ww = AS, 1

                # g → (B,O,W,S)
                if g.ndim == 4:
                    G = g
                elif g.ndim == 3:
                    B, O2, K = g.shape; assert O2 == O
                    if K == S:
                        G = g.unsqueeze(2).expand(B, O, Ww, S)
                    elif K == AS:
                        G = g.view(B, O, Ww, S)
                    else:
                        # best-effort: assume flattened WS
                        G = g.view(B, O, Ww, S)
                else:
                    # Last-ditch: try to use cache['x'] to get B, otherwise assume B=1
                    if isinstance(cache, dict) and ("x" in cache) and torch.is_tensor(cache["x"]):
                        B = int(cache["x"].shape[0])
                    else:
                        B = 1
                    G = g.view(B, O, Ww, S)

                # -- W[o,s] ≈ || a[o,:,s] ⊙ mean_b g[b,o,:,s] ||_2 over width --
                A3 = a.view(O, Ww, S).abs()
                G3 = G.mean(dim=0)                        # (O,W,S)
                W  = torch.linalg.vector_norm(A3 * G3, dim=1)  # (O,S)

                # Optional row-wise trimming to suppress dust
                gate_trim = getattr(self, "spla_gate_trim", None)
                row_tol = (
                    float(gate_trim)
                    if gate_trim is not None
                    else float(self._spla_cfg_alias_value("spla_gate_row_tol", "spla_rho_row_tol", 0.03))
                )
                mx = W.max(dim=1, keepdim=True).values.clamp_min(self.tiny)
                W  = torch.where(W >= row_tol * mx, W, torch.zeros_like(W))

                # -- Small Gram and top-r_pp eigenspace over segments --
                Ggate = W.T @ W                              # (S,S), SPSD in exact arithmetic
                if dist_active:
                    torch.distributed.all_reduce(Ggate, op=torch.distributed.ReduceOp.SUM)
                Ggate = 0.5 * (Ggate + Ggate.T)             # re-symmetrize
                eps   = safe_finfo(Ggate.dtype).eps
                jitter= eps * float(Ggate.diag().mean().clamp_min(self.tiny))
                # eigh tolerates semi-definite, but a hair of jitter stabilizes in practice
                _, V  = torch.linalg.eigh(Ggate + jitter * torch.eye(S, device=Ggate.device, dtype=Ggate.dtype))
                r_p   = max(1, min(int(r_pp), S))
                Vtop  = V[:, -r_p:]                          # (S, r_p)
                R_os  = W @ Vtop                             # (O, r_p)

                # -- Precompute per-output base VJPs J_o^T(v_o) --
                w_rows = None
                if hasattr(pr, "_row_weights_from_cache"):
                    try:
                        w_rows = pr._row_weights_from_cache(cache)  # (B,O) or None
                    except Exception:
                        w_rows = None
                B = int(G.shape[0])  # take B from G for safety
                # normalize to mean over all scalar residuals in the batch
                Rnorm = float(max(1, B * O))

                base_by_o = []
                for o in range(O):
                    if w_rows is None:
                        vo = torch.ones(B, device=device, dtype=dtype) / Rnorm
                    else:
                        vo = w_rows[:, o] / Rnorm
                    # provider-local parameter block for output o
                    jred_o = pr.vjp(cache, vo, out_dim=o).reshape(-1)
                    base_by_o.append(jred_o)

                # -- Assemble columns as linear combos of per-output blocks --
                Pprov = int(pr.num_parameters())
                P_o   = Pprov // max(1, O)
                off = self._spla_provider_offset(pr, fallback_offsets)
                contiguous = (P_o * O == Pprov)

                for j in range(r_p):
                    alpha = R_os[:, j]  # (O,)
                    if contiguous:
                        col_loc = torch.zeros(Pprov, device=device, dtype=dtype)
                        for o, aj in enumerate(alpha):
                            ajf = float(aj)
                            if ajf == 0.0: continue
                            lo, hi = o * P_o, (o + 1) * P_o
                            col_loc[lo:hi] += ajf * base_by_o[o]
                        vglob = torch.zeros(int(self.total_parameters), device=device, dtype=dtype)
                        vglob[off:off + Pprov] = col_loc
                        cols_global.append(vglob)
                    else:
                        # Fallback: full-output VJP for this j (rare layouts)
                        if w_rows is None:
                            Vbo = (torch.ones(B, O, device=device, dtype=dtype) / Rnorm) * alpha.view(1, O)
                        else:
                            Vbo = (w_rows / Rnorm) * alpha.view(1, O)
                        full = pr.vjp(cache, Vbo).reshape(-1)
                        vglob = torch.zeros(int(self.total_parameters), device=device, dtype=dtype)
                        vglob[off:off + Pprov] = full
                        cols_global.append(vglob)

        if not cols_global:
            return None

        U = torch.stack(cols_global, dim=1).contiguous()
        # Scale to the solver’s coordinate system (parameter scaling)
        U = self._spla_scale_U_to_solve_space(U)

        # Prune globally to r_target by D_lm^{-1/2} energy if available
        r_keep = int(r_target)
        if U.shape[1] > r_keep:
            D = self.state.get("_diag_Dlm", None) or self.state.get("_spla_diag_base", None)
            if torch.is_tensor(D) and D.numel() == U.shape[0]:
                inv_D = D.real.clamp_min(self.tiny).reciprocal()
                w = (U.abs().square() * inv_D.unsqueeze(1)).sum(0)
                idx = torch.argsort(w, descending=True)[:r_keep]
                U = U[:, idx]
            else:
                U = U[:, :r_keep]

        self.state["spla_U_gate"] = U.detach().clone()
        return torch.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)

    def _spla_build_residual_krylov(self, Aop, precond, r_add, sweeps, inner_k, n, device, dtype):
        """
        Build V spanning leading outliers of (M^{-1}A - I) with a tiny block subspace iteration.
        No exact solves; just apply preconditioner a few times.
        """
        if r_add <= 0 or n <= 0: return None
        V = torch.randn(n, r_add, device=device, dtype=dtype)
        V, _ = torch.linalg.qr(V, mode="reduced")
        for _ in range(max(1, sweeps)):
            Y = self._linop_matmat(Aop, V)
            Z = Y
            for __ in range(max(1, inner_k)):
                Z = self._precond_apply(precond, Z)
            V = Z - V
            V, _ = torch.linalg.qr(V, mode="reduced")
        return torch.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)

    @torch.no_grad()
    def _spla_build_ritz_curvature_U(
        self,
        A_mv,
        b: Tensor,
        n: int,
        *,
        r_target: int,
        provs_caches=None,
        return_coarse: bool = False,
        coarse_rank_cap_override: Optional[int] = None,
    ):
        """
        Build a curvature-aligned Woodbury basis for the current damped system.

        The basis approximates positive Ritz modes of
            C_B = B^{-1/2} A B^{-1/2},  B = alpha * diag(A),
        and returns U such that B + U U^H matches the selected positive residual
        curvature modes in the Rayleigh-Ritz subspace.
        """
        n = int(n)
        r_target = max(1, int(r_target))
        device = b.device
        dtype = b.dtype
        info: dict[str, object] = {
            "source": "ritz_curvature",
            "base_scale": None,
            "ritz_dim": None,
            "ritz_pos_modes": None,
            "ritz_theta_max": None,
            "ritz_theta_min": None,
            "ritz_eta_subspace": None,
            "ritz_condition_proxy_subspace": None,
            "coarse_rank": None,
            "coarse_source": None,
            "coarse_theta_max": None,
            "coarse_theta_min": None,
            "seed_cols_by_source": {},
            "accepted_recycle_sources_enabled": False,
        }

        def _ret(U, base, info_out, coarse: Optional[CoarseSpace] = None):
            if return_coarse:
                return U, base, info_out, coarse
            return U, base, info_out

        diag_A = self.state.get("_spla_diag_base", None)
        if not (torch.is_tensor(diag_A) and int(diag_A.numel()) == n):
            # If the LM entry point did not cache diag(A), try the existing SPLA
            # Jacobi assembly as a fallback. It also refreshes _spla_diag_base.
            provs, caches = provs_caches if provs_caches is not None else ([], [])
            weights = [1.0 for _ in provs]
            try:
                self._spla_build_jacobi_precond(A_mv, n, dtype, device, provs, caches, weights)
                diag_A = self.state.get("_spla_diag_base", None)
            except Exception:
                diag_A = None
        if not (torch.is_tensor(diag_A) and int(diag_A.numel()) == n):
            return _ret(None, (lambda X: X), info)

        diag_A_real = diag_A.to(device=device).real.clamp_min(self.tiny)
        base_scale = max(1e-8, min(1.0, float(getattr(self, "spla_base_scale", 0.5) or 0.5)))
        base_diag = (base_scale * diag_A_real).clamp_min(self.tiny).contiguous()
        dinv = (1.0 / base_diag).to(dtype=dtype).contiguous()
        info["base_scale"] = float(base_scale)

        def base_M_inv(X, d=dinv):
            return d.view(-1, 1) * X if X.dim() == 2 else d * X

        sqrt_B = base_diag.sqrt().to(dtype=dtype)
        invsqrt_B = base_diag.rsqrt().to(dtype=dtype)

        def A_matmat(V: Tensor) -> Tensor:
            if V.dim() == 1:
                return A_mv(V)
            # Prefer a native block product (one batched jvp/vjp pass) over
            # one full product per column.
            return self._linop_matmat(A_mv, V)

        def C_matmat(Q: Tensor) -> Tensor:
            X = invsqrt_B.view(-1, 1) * Q
            Y = A_matmat(X)
            return invsqrt_B.view(-1, 1) * Y

        def orth(X: Optional[Tensor], *, max_cols: Optional[int] = None) -> Optional[Tensor]:
            if not torch.is_tensor(X) or X.numel() == 0:
                return None
            X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            norms = torch.linalg.vector_norm(X, dim=0)
            keep = torch.nonzero(norms > 10.0 * self.vtiny, as_tuple=False).flatten()
            if keep.numel() == 0:
                return None
            X = X.index_select(1, keep)
            try:
                Q, R = torch.linalg.qr(X, mode="reduced")
            except RuntimeError:
                return None
            diag = torch.diagonal(R).abs()
            if diag.numel() == 0:
                return None
            thresh = max(100.0 * self.vtiny, float(diag.max().item()) * 1e-10)
            keep = torch.nonzero(diag > thresh, as_tuple=False).flatten()
            if keep.numel() == 0:
                return None
            Q = Q.index_select(1, keep)
            if max_cols is not None and int(Q.shape[1]) > int(max_cols):
                Q = Q[:, : int(max_cols)].contiguous()
            return Q

        def ritz_compress(Q: Optional[Tensor], max_cols: int) -> Optional[Tensor]:
            Q = orth(Q)
            if Q is None or int(Q.shape[1]) <= int(max_cols):
                return Q
            CQ = C_matmat(Q)
            T = Q.mH @ CQ
            T = 0.5 * (T + T.mH)
            try:
                theta, S = torch.linalg.eigh(T)
            except RuntimeError:
                return Q[:, : int(max_cols)].contiguous()
            if return_coarse:
                theta_safe = theta.real.clamp_min(self.tiny)
                score = torch.abs(torch.log(theta_safe))
            else:
                score = (theta.real - 1.0).clamp_min(0.0)
            if float(score.max().item()) > 0.0:
                order = torch.argsort(score, descending=True)
            else:
                order = torch.argsort(torch.abs(theta.real - 1.0), descending=True)
            return orth(Q @ S.index_select(1, order[: int(max_cols)]))

        seeds: list[Tensor] = []
        recycle_sources: list[str] = []
        seed_cols_by_source: dict[str, int] = {}

        def record_seed(source: str, cols: int) -> None:
            cols_i = int(cols)
            if cols_i <= 0:
                return
            seed_cols_by_source[str(source)] = seed_cols_by_source.get(str(source), 0) + cols_i

        def add_solve_seed(V: object, source: str, *, max_cols_seed: Optional[int] = None) -> None:
            Y = self._spla_compatible_recycle_matrix(V, n, device, dtype)
            if Y is None:
                if V is not None:
                    self.state["spla_recycle_incompatible"] = True
                return
            Qv = orth(Y, max_cols=max_cols_seed)
            if Qv is None:
                return
            seeds.append(sqrt_B.view(-1, 1) * Qv)
            recycle_sources.append(str(source))
            record_seed(str(source), int(Qv.shape[1]))

        rhs_seed = invsqrt_B * b
        if torch.linalg.vector_norm(rhs_seed) > 10.0 * self.vtiny:
            seeds.append(rhs_seed.view(-1, 1))
            record_seed("rhs", 1)

        recycle = max(0, int(getattr(self, "spla_ritz_recycle", 8) or 0))
        prev_Q = self.state.get("_spla_ritz_Q", None)
        if recycle > 0 and torch.is_tensor(prev_Q) and int(prev_Q.shape[0]) == n:
            Q_prev = prev_Q[:, : min(recycle, int(prev_Q.shape[1]))].to(device=device, dtype=dtype)
            seeds.append(Q_prev)
            recycle_sources.append("ritz_Q")
            record_seed("ritz_Q", int(Q_prev.shape[1]))

        accepted_recycle = max(0, int(getattr(self, "spla_recycle_k", 0) or 0))
        accepted_recycle_enabled = bool(self._spla_optimistic_proposal_recycle_enabled())
        info["accepted_recycle_sources_enabled"] = bool(accepted_recycle_enabled)
        if accepted_recycle_enabled and accepted_recycle > 0:
            recycled = self.state.get("_spla_recycled_coarse_space", None)
            if isinstance(recycled, CoarseSpace):
                md = dict(recycled.metadata or {})
                coord_space = str(md.get("coordinate_space", "solve") or "solve")
                try:
                    Z_recycled = self._spla_localize_and_scale_Z(
                        recycled.Z.to(device=device, dtype=dtype),
                        n,
                        Z_in_solve_space=(coord_space == "solve"),
                    )
                except Exception:
                    Z_recycled = None
                add_solve_seed(Z_recycled, "accepted_coarse", max_cols_seed=accepted_recycle)
            z_prev = self.state.get("_spla_recycle_Z", None)
            z_space = str(self.state.get("_spla_recycle_Z_space", "solve") or "solve")
            try:
                Z_prev = self._spla_localize_and_scale_Z(
                    z_prev.to(device=device, dtype=dtype) if torch.is_tensor(z_prev) else z_prev,
                    n,
                    Z_in_solve_space=(z_space == "solve"),
                )
            except Exception:
                Z_prev = None
            if Z_prev is not None:
                add_solve_seed(Z_prev, "accepted_pcg", max_cols_seed=accepted_recycle)
            elif z_prev is not None:
                self.state["spla_recycle_incompatible"] = True
            h_prev = self.state.get("_spla_recycle_h_prev", None)
            h_space = str(self.state.get("_spla_recycle_h_prev_space", "parameter") or "parameter")
            try:
                H_prev = self._spla_localize_and_scale_Z(
                    h_prev.to(device=device, dtype=dtype).reshape(-1, 1) if torch.is_tensor(h_prev) else h_prev,
                    n,
                    Z_in_solve_space=(h_space == "solve"),
                )
            except Exception:
                H_prev = None
            if H_prev is not None:
                add_solve_seed(H_prev, "accepted_step", max_cols_seed=1)
            elif h_prev is not None:
                self.state["spla_recycle_incompatible"] = True
            gate_prev = self.state.get("spla_U_gate", None)
            add_solve_seed(gate_prev, "gate", max_cols_seed=min(accepted_recycle, max(1, int(getattr(self, "spla_ritz_hinge_cols", 0) or 0))))

        hinge_cols = max(0, int(getattr(self, "spla_ritz_hinge_cols", 0) or 0))
        if hinge_cols > 0 and provs_caches is not None:
            try:
                U_hinge = self._spla_build_U(hinge_cols, provs_caches=provs_caches)
                if torch.is_tensor(U_hinge) and U_hinge.numel() > 0:
                    # Localize to the current system if needed.
                    if U_hinge.shape[0] != n:
                        idx = None
                        blocks = getattr(self, "_blocks_current", None)
                        if blocks:
                            for (_A_loc, amap_union) in reversed(blocks):
                                if int(amap_union.numel()) == n:
                                    idx = amap_union
                                    break
                        if idx is not None:
                            U_hinge = U_hinge.index_select(0, idx)
                    U_hinge = self._spla_scale_U_to_solve_space(U_hinge)
                    if torch.is_tensor(U_hinge) and int(U_hinge.shape[0]) == n:
                        seeds.append(invsqrt_B.view(-1, 1) * U_hinge.to(device=device, dtype=dtype))
                        recycle_sources.append("hinge")
                        record_seed("hinge", int(U_hinge.shape[1]))
            except Exception:
                pass

        random_cols = max(0, int(getattr(self, "spla_ritz_random_cols", 4) or 0))
        if random_cols > 0:
            try:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(getattr(self, "uq_seed", 0) or 0) + 104729 * int(self.state.get("iter", 0) or 0) + 23)
                R = torch.randn(n, random_cols, device=device, dtype=dtype, generator=gen)
            except Exception:
                R = torch.randn(n, random_cols, device=device, dtype=dtype)
            seeds.append(R)
            record_seed("random", int(R.shape[1]))

        if not seeds:
            return _ret(None, base_M_inv, info)

        info["seed_cols_by_source"] = dict(seed_cols_by_source)
        self.state["spla_ritz_seed_cols_by_source"] = dict(seed_cols_by_source)
        self.state["spla_ritz_accepted_recycle_sources_enabled"] = bool(accepted_recycle_enabled)
        if recycle_sources:
            unique_sources = tuple(dict.fromkeys(recycle_sources))
            self.state["spla_recycle_used"] = any(src.startswith("accepted") for src in unique_sources)
            self.state["spla_recycle_sources"] = unique_sources
            self.state["spla_recycle_candidate_cols"] = int(sum(int(seed.shape[1]) for seed in seeds))

        oversample = max(0, int(getattr(self, "spla_ritz_oversample", 4) or 0))
        sweeps = max(0, int(getattr(self, "spla_ritz_sweeps", 1) or 0))
        max_dim = min(n, max(r_target, r_target + oversample))
        Q = ritz_compress(torch.cat(seeds, dim=1), max_dim)
        for _ in range(sweeps):
            if Q is None:
                return _ret(None, base_M_inv, info)
            Q = ritz_compress(torch.cat([Q, C_matmat(Q)], dim=1), max_dim)
        if Q is None:
            return _ret(None, base_M_inv, info)

        CQ = C_matmat(Q)
        T = Q.mH @ CQ
        T = 0.5 * (T + T.mH)
        try:
            theta, S = torch.linalg.eigh(T)
        except RuntimeError:
            return _ret(None, base_M_inv, info)

        theta_real = theta.real
        pos = theta_real - 1.0
        info["ritz_dim"] = int(Q.shape[1])
        info["ritz_theta_max"] = float(theta_real.max().item()) if theta.numel() else None
        info["ritz_theta_min"] = float(theta_real.min().item()) if theta.numel() else None

        coarse: Optional[CoarseSpace] = None
        coarse_cap = max(0, int(getattr(self, "spla_coarse_rank_cap", getattr(self, "spla_coarse_rank", 16)) or 0))
        if coarse_rank_cap_override is not None:
            coarse_cap = max(0, int(coarse_rank_cap_override))
        if return_coarse and coarse_cap > 0 and theta_real.numel() > 0:
            try:
                theta_safe = theta_real.clamp_min(self.tiny)
                tail_score = torch.abs(torch.log(theta_safe))
                order_coarse = torch.argsort(tail_score, descending=True)
                r_coarse = min(int(coarse_cap), int(order_coarse.numel()))
                if r_coarse > 0:
                    coarse_idx = order_coarse[:r_coarse]
                    S_coarse = S.index_select(1, coarse_idx)
                    Y_coarse = Q @ S_coarse
                    CY_coarse = CQ @ S_coarse
                    Z = invsqrt_B.view(-1, 1) * Y_coarse
                    AZ = sqrt_B.view(-1, 1) * CY_coarse
                    theta_coarse = theta_real.index_select(0, coarse_idx).contiguous()
                    coarse = CoarseSpace(
                        Z=torch.nan_to_num(Z.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
                        AZ=torch.nan_to_num(AZ.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
                        theta=theta_coarse.to(device=device, dtype=dtype),
                        source="ritz_curvature",
                        metadata={
                            "n": int(n),
                            "iter": int(self.state.get("iter", 0) or 0),
                            "base_scale": float(base_scale),
                            "recycle_sources": tuple(dict.fromkeys(recycle_sources)),
                        },
                    )
                    info["coarse_rank"] = int(r_coarse)
                    info["coarse_source"] = coarse.source
                    info["coarse_theta_max"] = float(theta_coarse.max().item())
                    info["coarse_theta_min"] = float(theta_coarse.min().item())
            except Exception:
                coarse = None

        if pos.numel() == 0:
            info["ritz_pos_modes"] = 0
            return _ret(None, base_M_inv, info, coarse)
        floor = max(float(getattr(self, "spla_ritz_eig_floor", 1e-10)), 0.0)
        scale = float(pos.max().clamp_min(1.0).item())
        keep = torch.nonzero(pos > floor * scale, as_tuple=False).flatten()
        info["ritz_pos_modes"] = int(keep.numel())
        if keep.numel() == 0:
            return _ret(None, base_M_inv, info, coarse)

        vals = pos.index_select(0, keep)
        vecs = S.index_select(1, keep)
        order_all = torch.argsort(vals, descending=True)
        r_keep = max(1, min(r_target, int(order_all.numel())))
        order = order_all[:r_keep]
        try:
            selected = torch.zeros_like(pos, dtype=torch.bool)
            selected.index_fill_(0, keep.index_select(0, order), True)
            low_tail = (1.0 - theta_real).clamp_min(0.0).max()
            high_tail = pos.masked_fill(selected, 0.0).clamp_min(0.0).max()
            eta_sub = float(torch.maximum(low_tail, high_tail).item())
            info["ritz_eta_subspace"] = eta_sub
            info["ritz_condition_proxy_subspace"] = None
        except Exception:
            pass
        vals = vals.index_select(0, order).clamp_min(0.0)
        Y = Q @ vecs.index_select(1, order)
        U = sqrt_B.view(-1, 1) * Y * vals.sqrt().to(device=device, dtype=dtype).view(1, -1)
        U = torch.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0)
        self.state["_spla_ritz_Q"] = Y.detach()
        return _ret(U.to(device=device, dtype=dtype), base_M_inv, info, coarse)

    def _spla_scale_U_to_solve_space(self, U):
        """Apply parameter scaling S to columns of U when solving in scaled coords."""
        Sdiag = getattr(self, "_last_S_diag", None)
        if Sdiag is not None and torch.is_tensor(Sdiag) and Sdiag.numel() == U.shape[0]:
            return Sdiag.view(-1, 1) * U
        return U
    # endregion Basis assembly: U columns (hinge), gate-graph, and Krylov

    # -------------------------------------------------------------------------
    # region Preconditioners: canonicalize B^{-1}, build Woodbury
    # -------------------------------------------------------------------------
    def _spla_make_block_diag_precond(self, diag_inv: Tensor, blocks):
        if not blocks:
            return None
        try:
            if not all(len(block) == 3 for block in blocks):
                return _BlockDiagPrecond(diag_inv, blocks)
            sizes = [int(end) - int(start) for start, end, _L in blocks]
            if sizes and all(s == sizes[0] for s in sizes):
                starts = torch.tensor([int(start) for start, _end, _L in blocks], device=diag_inv.device, dtype=torch.long)
                # The diagonal fallback is real even for complex normal
                # equations; preserve each block factor's complex dtype.
                L = torch.stack(
                    [L.to(device=diag_inv.device) for _start, _end, L in blocks],
                    dim=0,
                )
                return _UniformBlockDiagPrecond(diag_inv, starts, L)
        except Exception:
            pass
        return _BlockDiagPrecond(diag_inv, blocks)

    def _spla_cholesky_runtime_block(self, H: Tensor) -> Optional[tuple[Tensor, Tensor]]:
        H = 0.5 * (H + H.mH)
        state = getattr(self, "state", None)
        def record(reason: str, **details) -> None:
            if not isinstance(state, dict):
                return
            state["spla_runtime_block_stabilization_reason"] = str(reason)
            for key, value in details.items():
                state[f"spla_runtime_block_stabilization_{key}"] = value
        try:
            L, info = torch.linalg.cholesky_ex(H)
            if int(info.max().item()) == 0:
                record("none")
                return H, L
        except RuntimeError:
            pass
        eye = torch.eye(int(H.shape[0]), dtype=H.dtype, device=H.device)
        eps = safe_finfo(H.dtype).eps
        base = float(H.diag().abs().mean().clamp_min(self.tiny).item())
        for k in range(8):
            try:
                H_reg = H + ((10.0 ** k) * eps * base) * eye
                L = torch.linalg.cholesky(H_reg)
                record("jitter", jitter_power=int(k), jitter=float((10.0 ** k) * eps * base))
                return H_reg, L
            except RuntimeError:
                continue
        try:
            vals, vecs = torch.linalg.eigh(H)
            floor = max(eps * base, self.tiny)
            vals = vals.clamp_min(floor)
            H_reg = vecs @ torch.diag(vals).to(H) @ vecs.mH
            H_reg = 0.5 * (H_reg + H_reg.mH)
            L = torch.linalg.cholesky(H_reg)
            record("eigenvalue_floor", floor=float(floor))
            return H_reg, L
        except RuntimeError:
            record("failed")
            return None

    def _spla_segment_blocks_from_provider_layout(self, n: int, device, provs, caches=None) -> list[SPLAParameterBlock]:
        fallback_offsets: dict[int, int] = {}
        cur = 0
        for pr in provs:
            if id(pr) not in fallback_offsets:
                P = int(pr.num_parameters()) if callable(getattr(pr, "num_parameters", None)) else int(getattr(pr, "n_params"))
                fallback_offsets[id(pr)] = cur
                cur += P

        parameter_blocks: list[SPLAParameterBlock] = []
        seen = torch.zeros(int(n), device=device, dtype=torch.bool)
        span_seen: set[tuple[int, int]] = set()
        solve_amap = self._spla_current_solve_amap(int(n), device)
        total = int(getattr(self, "total_parameters", n))
        holder = getattr(self, "provider_offsets", None)
        use_registry_context = holder is not None and not isinstance(holder, dict)
        ctx = registry.use_provider_offsets(holder) if use_registry_context else contextlib.nullcontext()
        cache_list = list(caches or [None] * len(provs))

        def _append_global_block(global_idx: Tensor, identity, metadata: dict[str, object]) -> bool:
            idx = self._spla_localize_global_indices(
                global_idx.to(device=device, dtype=torch.long).reshape(-1),
                n=int(n),
                device=device,
                solve_amap=solve_amap,
            )
            if idx is None or int(idx.numel()) == 0:
                return False
            if bool(seen.index_select(0, idx).any().item()):
                raise RuntimeError("segment provider layouts overlap in solve coordinates")
            seen.index_fill_(0, idx, True)
            parameter_blocks.append(
                SPLAParameterBlock(
                    indices=idx,
                    identity=identity,
                    metadata=dict(metadata),
                )
            )
            return True

        with ctx:
            for pos, pr in enumerate(provs):
                Pprov = int(pr.num_parameters()) if callable(getattr(pr, "num_parameters", None)) else int(getattr(pr, "n_params"))
                try:
                    off = self._spla_provider_offset(pr, fallback_offsets)
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))
                hook = getattr(pr, "spla_parameter_blocks", None)
                if callable(hook):
                    try:
                        raw_blocks = hook(
                            cache_list[pos] if pos < len(cache_list) else None,
                            {
                                "provider_offset": int(off),
                                "total_parameters": int(total),
                                "solve_n": int(n),
                                "stage_key": ("provider", id(pr)),
                            },
                        )
                    except Exception as exc:
                        self.state["spla_segment_block_provider_hook_error"] = f"{type(pr).__name__}:{exc}"
                        raw_blocks = None
                    hook_added = 0
                    for raw in list(raw_blocks or []):
                        if isinstance(raw, SPLAParameterBlock):
                            global_idx = raw.indices
                            identity = raw.identity
                            metadata = dict(raw.metadata)
                        elif isinstance(raw, dict):
                            global_idx = raw.get("indices", None)
                            identity = raw.get("identity", ("provider_hook", int(off), hook_added))
                            metadata = dict(raw.get("metadata", {}) or {})
                        else:
                            global_idx = raw
                            identity = ("provider_hook", int(off), hook_added)
                            metadata = {}
                        if global_idx is None:
                            continue
                        metadata.setdefault("source", "provider_hook")
                        metadata.setdefault("provider_id", id(pr))
                        if _append_global_block(torch.as_tensor(global_idx, device=device, dtype=torch.long), identity, metadata):
                            hook_added += 1
                    if hook_added > 0:
                        continue

                base = getattr(pr, "base_model", None)
                O = int(getattr(base, "Nout_size", getattr(pr, "n_outputs", 1)) or 1)
                S_full = int(getattr(base, "num_segments", 0) or 0)
                if O <= 0 or S_full <= 0 or Pprov % O != 0:
                    continue
                P_o = Pprov // O
                if P_o % S_full != 0:
                    continue
                Pseg = P_o // S_full
                if Pseg <= 0:
                    continue
                if off < 0 or off + Pprov > total:
                    continue
                span = (int(off), int(off + Pprov))
                if span in span_seen:
                    continue
                span_seen.add(span)
                for o in range(O):
                    out_off = int(off) + o * P_o
                    for s in range(S_full):
                        glo = out_off + s * Pseg
                        ghi = glo + Pseg
                        global_idx = torch.arange(glo, ghi, device=device, dtype=torch.long)
                        _append_global_block(
                            global_idx,
                            ("segment", int(glo), int(ghi)),
                            {
                                "kind": "segment",
                                "provider_id": id(pr),
                                "provider_span": span,
                                "output": int(o),
                                "segment": int(s),
                                "Pseg": int(Pseg),
                                "source": "provider_layout",
                                "global_start": int(glo),
                                "global_stop": int(ghi),
                            },
                        )
        if not parameter_blocks:
            raise RuntimeError("no compatible segmented provider layout for exact segment blocks")
        return parameter_blocks

    def _spla_native_exact_products_skip_reason(self, provs) -> Optional[str]:
        if not bool(getattr(self, "spla_native_exact_products_enable", True)):
            return "native_exact_products_disabled"
        if bool(getattr(self, "spla_segment_block_graph_aggregate_enable", False)):
            return "graph_aggregation_requires_row_products"
        robust_kind = str(getattr(self, "robust_loss", None) or "none").lower()
        if robust_kind not in {"none", "off", "disabled", "linear", "l2"}:
            return f"robust_loss_requires_row_products:{robust_kind}"
        robust_scale = str(getattr(self, "robust_scale", "none") or "none").lower()
        if robust_scale not in {"none", "off", "disabled"}:
            return f"robust_scale_requires_row_products:{robust_scale}"
        residual_modules = list(getattr(self, "residual_modules", []) or [])
        if not residual_modules:
            return "no_residual_modules_for_native_products"
        provider_ids = {id(pr) for pr in provs}
        if not provider_ids:
            return "no_segmented_providers_for_native_products"
        for rm in residual_modules:
            plist = getattr(rm, "providers", None) or ([getattr(rm, "adaptor", None)] if hasattr(rm, "adaptor") else [])
            for pr in plist:
                if pr is None:
                    continue
                if id(pr) not in provider_ids:
                    return f"residual_provider_not_in_geometry_cache:{type(pr).__name__}"
                if not callable(getattr(pr, "segment_block_normal", None)):
                    return f"provider_lacks_segment_block_normal:{type(pr).__name__}"
        return None

    def _spla_streaming_products_skip_reason(self, *, n: int, provs) -> Optional[str]:
        if int(n) <= 0:
            return "nonpositive_solve_dimension"
        if not provs:
            return "no_segmented_providers_for_streaming_products"
        residual_modules = list(getattr(self, "residual_modules", []) or [])
        if not residual_modules:
            return "no_residual_modules_for_streaming_products"
        saw_provider = False
        for i, rm in enumerate(residual_modules):
            if not callable(getattr(rm, "batch_iter", None)):
                return f"residual_module_lacks_batch_iter:{type(rm).__name__}:{i}"
            if not callable(getattr(rm, "_normalization_denominator", None)):
                return f"residual_module_lacks_normalization:{type(rm).__name__}:{i}"
            providers = list(getattr(rm, "providers", []) or [])
            if not providers:
                return f"residual_module_lacks_providers:{type(rm).__name__}:{i}"
            for pr in providers:
                if pr is None:
                    continue
                saw_provider = True
                if not (callable(getattr(pr, "num_parameters", None)) or hasattr(pr, "n_params")):
                    return f"provider_parameter_count_unavailable:{type(pr).__name__}"
                if not callable(getattr(pr, "build_cache", None)):
                    return f"provider_lacks_build_cache:{type(pr).__name__}"
                if not callable(getattr(pr, "residuals", None)):
                    return f"provider_lacks_residuals:{type(pr).__name__}"
                if bool(getattr(self, "spla_dense_oracle_enable", True)):
                    if not callable(getattr(pr, "dense_jacobian", None)):
                        return f"provider_lacks_dense_jacobian:{type(pr).__name__}"
                elif not (callable(getattr(pr, "jvp", None)) and callable(getattr(pr, "vjp", None))):
                    return f"provider_lacks_jvp_vjp:{type(pr).__name__}"
        if not saw_provider:
            return "no_residual_providers_for_streaming_products"
        return None

    @torch.no_grad()
    def _spla_build_native_exact_segment_block_precond(self, n, dtype, device, provs):
        reason = self._spla_native_exact_products_skip_reason(provs)
        self.state["spla_native_exact_products_unavailable_reason"] = reason
        if reason is not None:
            return None

        from nestynet.optimizer.gauss_newton_ops import (
            _provider_build_cache_for_exact,
            _provider_residuals_for_exact,
        )

        n = int(n)
        total = int(getattr(self, "total_parameters", n))
        solve_amap = self._spla_current_solve_amap(n, device)
        if n != total and solve_amap is None:
            self.state["spla_native_exact_products_unavailable_reason"] = "missing_solve_amap"
            return None
        solve_inverse = None
        if solve_amap is not None and int(solve_amap.numel()) == n and n != total:
            solve_inverse = torch.full((total,), -1, dtype=torch.long, device=device)
            solve_inverse.index_copy_(
                0,
                solve_amap.to(device=device, dtype=torch.long).reshape(-1),
                torch.arange(n, device=device, dtype=torch.long),
            )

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

        Sdiag = getattr(self, "_last_S_diag", None)
        global_Sdiag = None
        local_Sdiag = None
        real_dtype = torch.empty((), dtype=dtype, device=device).real.dtype
        if torch.is_tensor(Sdiag) and int(Sdiag.numel()) == total:
            global_Sdiag = Sdiag.to(device=device, dtype=real_dtype).reshape(-1)
        elif torch.is_tensor(Sdiag) and int(Sdiag.numel()) == n:
            local_Sdiag = Sdiag.to(device=device, dtype=real_dtype).reshape(-1)

        block_accum: dict[tuple[int, ...], Tensor] = {}
        block_meta: dict[tuple[int, ...], dict[str, object]] = {}
        diag_jtj = torch.zeros(n, dtype=real_dtype, device=device)
        seen = torch.zeros(n, device=device, dtype=torch.bool)
        row_count = 0
        holder = getattr(self, "provider_offsets", None)
        use_registry_context = holder is not None and not isinstance(holder, dict)
        ctx = registry.use_provider_offsets(holder) if use_registry_context else contextlib.nullcontext()
        residual_modules = list(getattr(self, "residual_modules", []) or [])

        def _provider_scale(rm, pr, uses_dl: bool) -> float:
            if hasattr(self, "_distributed_provider_scale"):
                try:
                    val = float(self._distributed_provider_scale(pr, uses_dataloader=uses_dl))
                    if val > 0.0 and math.isfinite(val):
                        return val
                except Exception:
                    pass
            return 1.0

        with ctx:
            for rm in residual_modules:
                plist = getattr(rm, "providers", None) or ([getattr(rm, "adaptor", None)] if hasattr(rm, "adaptor") else [])
                for pr in plist:
                    if pr is None:
                        continue
                    builder = getattr(pr, "segment_block_normal", None)
                    if not callable(builder):
                        self.state["spla_native_exact_products_unavailable_reason"] = (
                            f"provider_lacks_segment_block_normal:{type(pr).__name__}"
                        )
                        return None
                    try:
                        Pprov = int(pr.num_parameters()) if callable(getattr(pr, "num_parameters", None)) else int(getattr(pr, "n_params"))
                    except Exception:
                        self.state["spla_native_exact_products_unavailable_reason"] = "provider_parameter_count_unavailable"
                        return None
                    try:
                        off = self._spla_provider_offset(pr, fallback_offsets)
                    except Exception:
                        off = int(fallback_offsets.get(id(pr), 0))
                    if off < 0 or off + Pprov > total:
                        self.state["spla_native_exact_products_unavailable_reason"] = "provider_offset_outside_parameter_space"
                        return None
                    uses_dl = (getattr(rm, "dataloader", None) is not None) and bool(getattr(pr, "uses_dataloader", True))
                    provider_scale = _provider_scale(rm, pr, uses_dl)
                    segs = pr._active_segments() if hasattr(pr, "_active_segments") else None
                    try:
                        pr.pre_block(block=dict(segments=segs))
                    except Exception:
                        pass

                    raw_blocks: list[tuple[Tensor, Tensor, int, int, int, int, int]] = []
                    nres_total = 0
                    for data in rm.batch_iter(device):
                        cache = _provider_build_cache_for_exact(pr, data, segments=segs)
                        r_rows = torch.as_tensor(_provider_residuals_for_exact(pr, cache, data), device=device)
                        nres = int(r_rows.numel())
                        if nres <= 0:
                            continue
                        nres_total += nres
                        row_count += nres
                        try:
                            out = builder(cache, normalize=False)
                        except Exception as exc:
                            self.state["spla_native_exact_products_unavailable_reason"] = (
                                f"segment_block_normal:{type(pr).__name__}:{exc}"
                            )
                            return None
                        if not isinstance(out, dict):
                            self.state["spla_native_exact_products_unavailable_reason"] = "segment_block_normal_returned_non_dict"
                            return None
                        Hblocks = out.get("blocks", None)
                        segments = out.get("segments", None)
                        if not torch.is_tensor(Hblocks) or Hblocks.dim() != 4 or not torch.is_tensor(segments):
                            self.state["spla_native_exact_products_unavailable_reason"] = "segment_block_normal_missing_blocks"
                            return None
                        if bool(out.get("normalized", False)):
                            self.state["spla_native_exact_products_unavailable_reason"] = "segment_block_normal_must_support_unnormalized"
                            return None
                        O, S, Pseg, Pseg2 = map(int, Hblocks.shape)
                        if O <= 0 or S <= 0 or Pseg <= 0 or Pseg2 != Pseg or int(segments.numel()) != S:
                            self.state["spla_native_exact_products_unavailable_reason"] = "segment_block_normal_shape_mismatch"
                            return None
                        if Pprov % max(1, O) != 0:
                            self.state["spla_native_exact_products_unavailable_reason"] = "provider_output_layout_mismatch"
                            return None
                        P_o = Pprov // max(1, O)
                        if P_o % Pseg != 0:
                            self.state["spla_native_exact_products_unavailable_reason"] = "provider_segment_layout_mismatch"
                            return None
                        S_full = P_o // Pseg
                        raw_blocks.append((
                            Hblocks.to(device=device, dtype=dtype),
                            segments.to(device=device, dtype=torch.long).reshape(-1),
                            int(O),
                            int(S),
                            int(Pseg),
                            int(P_o),
                            int(S_full),
                        ))
                    if nres_total <= 0 or not raw_blocks:
                        continue
                    denom = float(rm._normalization_denominator(nres_total))
                    if denom <= 0.0 or not math.isfinite(denom):
                        self.state["spla_native_exact_products_unavailable_reason"] = "nonpositive_residual_normalization"
                        return None
                    total_scale = (float(getattr(rm, "weight", 1.0)) * provider_scale) / denom
                    if total_scale <= 0.0 or not math.isfinite(total_scale):
                        self.state["spla_native_exact_products_unavailable_reason"] = "nonpositive_residual_weight"
                        return None
                    for Hblocks, seg_ids, O, S, Pseg, P_o, S_full in raw_blocks:
                        for o in range(O):
                            out_off = int(off) + int(o) * int(P_o)
                            for s_local in range(S):
                                s_global = int(seg_ids[s_local].item())
                                if s_global < 0 or s_global >= S_full:
                                    continue
                                glo = out_off + s_global * Pseg
                                ghi = glo + Pseg
                                if ghi > total:
                                    continue
                                global_idx = torch.arange(glo, ghi, device=device, dtype=torch.long)
                                if solve_inverse is None:
                                    local_idx = global_idx
                                    keep_pos = torch.arange(Pseg, device=device, dtype=torch.long)
                                else:
                                    solve_pos = solve_inverse.index_select(0, global_idx)
                                    active = solve_pos >= 0
                                    if not bool(active.any().item()):
                                        continue
                                    keep_pos = torch.nonzero(active, as_tuple=False).flatten()
                                    local_idx = solve_pos.index_select(0, keep_pos)
                                order = torch.argsort(local_idx)
                                local_idx = local_idx.index_select(0, order)
                                keep_pos = keep_pos.index_select(0, order)
                                Hs = (float(total_scale) * Hblocks[o, s_local]).index_select(0, keep_pos).index_select(1, keep_pos)
                                col_scale = torch.ones(int(local_idx.numel()), dtype=real_dtype, device=device)
                                if global_Sdiag is not None:
                                    col_scale = col_scale * global_Sdiag.index_select(0, global_idx.index_select(0, keep_pos)).real
                                if local_Sdiag is not None:
                                    col_scale = col_scale * local_Sdiag.index_select(0, local_idx).real
                                Hs = col_scale.to(dtype=dtype).view(-1, 1) * Hs * col_scale.to(dtype=dtype).view(1, -1)
                                key = tuple(int(v) for v in local_idx.detach().cpu().tolist())
                                if not key:
                                    continue
                                if key in block_accum:
                                    block_accum[key] = block_accum[key] + Hs
                                    meta = block_meta[key]
                                    meta["provider_count"] = int(meta.get("provider_count", 1)) + 1
                                else:
                                    block_accum[key] = Hs
                                    block_meta[key] = {
                                        "kind": "segment",
                                        "provider_id": id(pr),
                                        "output": int(o),
                                        "segment": int(s_global),
                                        "provider_count": 1,
                                        "source": "provider_native_segment_block_normal",
                                        "global_start": int(glo),
                                        "global_stop": int(ghi),
                                    }
                                seen.index_fill_(0, local_idx, True)
                                diag_jtj.index_add_(0, local_idx, Hs.diag().real)

        if not block_accum:
            self.state["spla_native_exact_products_unavailable_reason"] = "no_native_segment_blocks_accumulated"
            return None

        damping_diag = self._spla_local_damping_diag(
            n=n,
            device=device,
            dtype=real_dtype,
            fail_closed=True,
        )
        lam = float(self.state.get("lam", 0.0) or 0.0)
        A_diag = diag_jtj.clone()
        if lam != 0.0:
            A_diag = A_diag + lam * damping_diag
        missing = torch.nonzero(~seen, as_tuple=False).flatten()
        for j in missing.tolist():
            key = (int(j),)
            H = torch.zeros(1, 1, dtype=dtype, device=device)
            block_accum[key] = H
            block_meta[key] = {
                "kind": "diag_fallback",
                "source": "native_exact_uncovered",
            }

        blocks: list[tuple[int, int, Tensor]] = []
        stored_blocks: list[SPLAParameterBlock] = []
        block_activity: list[float] = []
        block_local_rank: list[int] = []
        block_condition: list[float] = []
        block_min_eig: list[float] = []
        block_max_eig: list[float] = []
        block_stabilization_max_abs: list[float] = []
        block_stabilized_count = 0
        eps_rank = safe_finfo(dtype).eps
        eye_cache: dict[int, Tensor] = {}
        for key, Hs0 in sorted(block_accum.items(), key=lambda kv: kv[0]):
            idx = torch.tensor(key, dtype=torch.long, device=device)
            Hs = Hs0.clone()
            if lam != 0.0:
                Hs = Hs + torch.diag((lam * damping_diag.index_select(0, idx)).to(dtype=dtype))
            else:
                Pblk = int(idx.numel())
                eye = eye_cache.get(Pblk)
                if eye is None:
                    eye = torch.eye(Pblk, dtype=dtype, device=device)
                    eye_cache[Pblk] = eye
                Hs = Hs + self.tiny * eye
                A_diag.index_add_(0, idx, torch.full((Pblk,), float(self.tiny), dtype=real_dtype, device=device))
            Hsym = 0.5 * (Hs + Hs.mH)
            try:
                eig = torch.linalg.eigvalsh(Hsym).real
                maxeig = float(eig.max().item()) if int(eig.numel()) else 0.0
                mineig = float(eig.min().item()) if int(eig.numel()) else 0.0
                scale_eig = max(abs(maxeig), abs(mineig), float(self.tiny))
                rank_tol = max(eps_rank * max(1, int(idx.numel())) * scale_eig, float(self.tiny))
                pos = eig[eig > rank_tol]
                local_rank = int(pos.numel())
                cond = float(maxeig / float(pos.min().item())) if int(pos.numel()) else float("inf")
            except RuntimeError:
                maxeig = float("nan")
                mineig = float("nan")
                local_rank = 0
                cond = float("inf")
            activity = float(torch.trace(Hsym).real.item()) if Hsym.numel() else 0.0
            stabilized = self._spla_cholesky_runtime_block(Hs)
            if stabilized is None:
                self.state["spla_native_exact_products_unavailable_reason"] = "native_segment_block_not_spd"
                return None
            H_reg, L = stabilized
            delta = (H_reg - Hsym).abs()
            delta_max = float(delta.max().real.item()) if delta.numel() else 0.0
            scale_H = max(float(Hsym.diag().abs().mean().item()) if Hsym.numel() else 0.0, float(self.tiny))
            if delta_max > max(float(self.tiny), 10.0 * eps_rank * scale_H):
                block_stabilized_count += 1
            block_activity.append(activity)
            block_local_rank.append(local_rank)
            block_condition.append(cond)
            block_min_eig.append(mineig)
            block_max_eig.append(maxeig)
            block_stabilization_max_abs.append(delta_max)
            start = int(idx[0].item())
            stop = int(idx[-1].item()) + 1
            expected = torch.arange(start, stop, device=device, dtype=torch.long)
            if torch.equal(idx, expected):
                blocks.append((start, stop, L.detach().contiguous()))
            else:
                blocks.append((idx.detach().clone(), L.detach().contiguous()))
            stored_blocks.append(
                SPLAParameterBlock(
                    indices=idx.detach().clone(),
                    identity=("segment", start, stop) if torch.equal(idx, expected) else ("segment_indexed", key),
                    metadata=dict(
                        block_meta.get(key, {}),
                        normal_source="provider_native_segment_block_normal",
                        activity=activity,
                        local_rank=local_rank,
                        condition=cond,
                        min_eig=mineig,
                        max_eig=maxeig,
                        stabilization_max_abs=delta_max,
                    ),
                    normal=H_reg.detach().contiguous(),
                    chol=L.detach().contiguous(),
                )
            )

        diag_inv = (1.0 / A_diag.clamp_min(self.tiny)).to(device=device, dtype=dtype).contiguous()
        self.state["_spla_diag_base"] = A_diag.detach().clone().to(device=device, dtype=dtype)
        self.state["spla_diag_source"] = "segment_block"
        self.state["spla_base"] = "segment_block"
        self.state["spla_segment_block_exact"] = True
        self.state["spla_segment_block_source"] = "provider_native_segment_block_normal"
        self.state["spla_segment_block_exact_unavailable_reason"] = None
        self.state["spla_segment_block_allows_diag_fallback"] = bool(missing.numel() > 0)
        self.state["spla_segment_blocks"] = int(len(blocks))
        self.state["spla_segment_block_size"] = int(stored_blocks[0].indices.numel()) if stored_blocks else 0
        self.state["spla_segment_block_indexed"] = any(len(block) == 2 for block in blocks)
        self.state["spla_segment_block_accumulated"] = int(len(blocks))
        self.state["spla_segment_block_diag_fallback_count"] = int(missing.numel())
        self.state["spla_segment_block_exact_row_count"] = int(row_count)
        self.state["spla_segment_block_activity"] = tuple(float(v) for v in block_activity)
        self.state["spla_segment_block_local_rank"] = tuple(int(v) for v in block_local_rank)
        self.state["spla_segment_block_condition"] = tuple(float(v) for v in block_condition)
        self.state["spla_segment_block_min_eig"] = tuple(float(v) for v in block_min_eig)
        self.state["spla_segment_block_max_eig"] = tuple(float(v) for v in block_max_eig)
        self.state["spla_segment_block_stabilized_count"] = int(block_stabilized_count)
        self.state["spla_segment_block_stabilization_max_abs"] = (
            float(max(block_stabilization_max_abs)) if block_stabilization_max_abs else 0.0
        )
        self.state["spla_product_context_source"] = "provider_native_segment_block_normal"
        self.state["spla_product_context_dense_oracle"] = False
        self.state["spla_product_context_row_count"] = int(row_count)
        self.state["spla_product_context_batch_count"] = 0
        self.state["_spla_segment_parameter_blocks"] = tuple(stored_blocks)
        self.state["spla_native_exact_products_unavailable_reason"] = None
        return self._spla_make_block_diag_precond(diag_inv, blocks)

    @torch.no_grad()
    def _spla_build_exact_segment_block_precond(self, A_mv, n, dtype, device, provs, caches=None):
        del A_mv
        if not bool(getattr(self, "spla_segment_block_exact_enable", True)):
            raise RuntimeError("exact segment-block base disabled")
        if not provs:
            raise RuntimeError("no segmented providers for exact segment-block base")

        native_precond = self._spla_build_native_exact_segment_block_precond(int(n), dtype, device, provs)
        if native_precond is not None:
            return native_precond

        product_ctx = self._spla_streaming_product_context(
            n=int(n),
            dtype=dtype,
            device=device,
            enforce_row_cap=False,
        )

        parameter_blocks = self._spla_segment_blocks_from_provider_layout(int(n), device, provs, caches=caches)
        seen = torch.zeros(int(n), device=device, dtype=torch.bool)
        for block in parameter_blocks:
            seen.index_fill_(0, block.indices.to(device=device, dtype=torch.long), True)
        missing = torch.nonzero(~seen, as_tuple=False).flatten()
        for j in missing.tolist():
            parameter_blocks.append(
                SPLAParameterBlock(
                    indices=torch.tensor([int(j)], device=device, dtype=torch.long),
                    identity=("diag", int(j)),
                    metadata={"kind": "diag_fallback", "source": "exact_segment_uncovered"},
                )
            )

        damping_diag = product_ctx.damping_diag
        lam = float(self.state.get("lam", 0.0) or 0.0)
        self.state["spla_segment_block_graph_aggregate_used"] = False
        self.state["spla_segment_block_graph_aggregate_reason"] = None
        if bool(getattr(self, "spla_segment_block_graph_aggregate_enable", False)) and len(parameter_blocks) > 1:
            try:
                graph_ctx = self._spla_dense_product_context(
                    n=int(n),
                    dtype=dtype,
                    device=device,
                    enforce_row_cap=True,
                )
                J_graph = graph_ctx.require_dense_rows()
                graph_diag = compute_overlap_diagnostics(
                    J_graph,
                    parameter_blocks,
                    damping_diag=damping_diag,
                    lam=lam,
                    rho_gate=self.state.get("spla_rho_gate", self.state.get("spla_rho_hat", None)),
                    certificate_kind="damping_only",
                    build_graph=True,
                    compute_coherence=False,
                    compute_exact=False,
                    row_batch_size=int(getattr(self, "spla_certificate_row_batch_size", 256) or 256),
                )
                agg_blocks = self._spla_aggregate_certificate_blocks(parameter_blocks, graph_diag.gamma_lev)
                cap = int(getattr(self, "spla_segment_block_graph_aggregate_max_params", 4096) or 0)
                max_params = max((int(b.indices.numel()) for b in agg_blocks), default=0)
                if len(agg_blocks) < len(parameter_blocks) and (cap <= 0 or max_params <= cap):
                    parameter_blocks = agg_blocks
                    self.state["spla_segment_block_graph_aggregate_used"] = True
                    self.state["spla_segment_block_graph_aggregate_reason"] = "gamma_lev_components"
                    self.state["spla_segment_block_graph_aggregate_initial_blocks"] = int(graph_diag.block_count)
                    self.state["spla_segment_block_graph_aggregate_rho_lev"] = graph_diag.rho_lev
                    self.state["spla_segment_block_graph_aggregate_rho_gamma"] = graph_diag.rho_gamma
                elif len(agg_blocks) < len(parameter_blocks):
                    self.state["spla_segment_block_graph_aggregate_reason"] = (
                        f"aggregate_block_cap_exceeded:{max_params}>{cap}"
                    )
                else:
                    self.state["spla_segment_block_graph_aggregate_reason"] = "no_strong_gamma_components"
            except Exception as exc:
                self.state["spla_segment_block_graph_aggregate_reason"] = str(exc)
            finally:
                self.state["spla_product_context_source"] = product_ctx.source
                self.state["spla_product_context_dense_oracle"] = bool(product_ctx.dense_oracle)
                self.state["spla_product_context_row_count"] = int(product_ctx.row_count)

        A_diag, block_normals = product_ctx.accumulate_block_normals(parameter_blocks, include_damping=True)
        diag_inv = (1.0 / A_diag.clamp_min(self.tiny)).to(device=device, dtype=dtype).contiguous()
        self.state["_spla_diag_base"] = A_diag.detach().clone().to(device=device, dtype=dtype)

        blocks: list[tuple[int, int, Tensor]] = []
        stored_blocks: list[SPLAParameterBlock] = []
        block_activity: list[float] = []
        block_local_rank: list[int] = []
        block_condition: list[float] = []
        block_min_eig: list[float] = []
        block_max_eig: list[float] = []
        block_stabilization_max_abs: list[float] = []
        block_stabilized_count = 0
        eps_rank = safe_finfo(dtype).eps
        for block, Hs in zip(parameter_blocks, block_normals):
            idx = block.indices.to(device=device, dtype=torch.long).reshape(-1)
            Hsym = 0.5 * (Hs + Hs.mH)
            try:
                eig = torch.linalg.eigvalsh(Hsym).real
                maxeig = float(eig.max().item()) if int(eig.numel()) else 0.0
                mineig = float(eig.min().item()) if int(eig.numel()) else 0.0
                scale_eig = max(abs(maxeig), abs(mineig), float(self.tiny))
                rank_tol = max(eps_rank * max(1, int(idx.numel())) * scale_eig, float(self.tiny))
                pos = eig[eig > rank_tol]
                local_rank = int(pos.numel())
                cond = float(maxeig / float(pos.min().item())) if int(pos.numel()) else float("inf")
            except RuntimeError:
                maxeig = float("nan")
                mineig = float("nan")
                local_rank = 0
                cond = float("inf")
            activity = float(torch.trace(Hsym).real.item()) if Hsym.numel() else 0.0
            stabilized = self._spla_cholesky_runtime_block(Hs)
            if stabilized is None:
                raise RuntimeError("exact segment-block principal block is not SPD")
            H_reg, L = stabilized
            delta = (H_reg - Hsym).abs()
            delta_max = float(delta.max().real.item()) if delta.numel() else 0.0
            scale_H = max(float(Hsym.diag().abs().mean().item()) if Hsym.numel() else 0.0, float(self.tiny))
            if delta_max > max(float(self.tiny), 10.0 * eps_rank * scale_H):
                block_stabilized_count += 1
            block_activity.append(activity)
            block_local_rank.append(local_rank)
            block_condition.append(cond)
            block_min_eig.append(mineig)
            block_max_eig.append(maxeig)
            block_stabilization_max_abs.append(delta_max)
            start = int(idx[0].item())
            stop = int(idx[-1].item()) + 1
            expected = torch.arange(start, stop, device=device, dtype=torch.long)
            if torch.equal(idx, expected):
                blocks.append((start, stop, L.detach().contiguous()))
            else:
                blocks.append((idx.detach().clone(), L.detach().contiguous()))
            stored_blocks.append(
                SPLAParameterBlock(
                    indices=idx.detach().clone(),
                    identity=block.identity,
                    metadata=dict(
                        block.metadata,
                        normal_source=product_ctx.source,
                        activity=activity,
                        local_rank=local_rank,
                        condition=cond,
                        min_eig=mineig,
                        max_eig=maxeig,
                        stabilization_max_abs=delta_max,
                    ),
                    normal=H_reg.detach().contiguous(),
                    chol=L.detach().contiguous(),
                )
            )

        self.state["spla_diag_source"] = "segment_block"
        self.state["spla_base"] = "segment_block"
        self.state["spla_segment_block_exact"] = True
        self.state["spla_segment_block_source"] = product_ctx.source
        self.state["spla_segment_block_exact_unavailable_reason"] = None
        self.state["spla_segment_block_allows_diag_fallback"] = bool(missing.numel() > 0)
        self.state["spla_segment_blocks"] = int(len(blocks))
        self.state["spla_segment_block_size"] = int(stored_blocks[0].indices.numel()) if stored_blocks else 0
        self.state["spla_segment_block_indexed"] = any(len(block) == 2 for block in blocks)
        self.state["spla_segment_block_accumulated"] = int(len(blocks))
        self.state["spla_segment_block_diag_fallback_count"] = int(missing.numel())
        self.state["spla_segment_block_exact_row_count"] = int(product_ctx.row_count)
        self.state["spla_segment_block_activity"] = tuple(float(v) for v in block_activity)
        self.state["spla_segment_block_local_rank"] = tuple(int(v) for v in block_local_rank)
        self.state["spla_segment_block_condition"] = tuple(float(v) for v in block_condition)
        self.state["spla_segment_block_min_eig"] = tuple(float(v) for v in block_min_eig)
        self.state["spla_segment_block_max_eig"] = tuple(float(v) for v in block_max_eig)
        self.state["spla_segment_block_stabilized_count"] = int(block_stabilized_count)
        self.state["spla_segment_block_stabilization_max_abs"] = (
            float(max(block_stabilization_max_abs)) if block_stabilization_max_abs else 0.0
        )
        self.state["_spla_segment_parameter_blocks"] = tuple(stored_blocks)
        return self._spla_make_block_diag_precond(diag_inv, blocks)

    @torch.no_grad()
    def _spla_build_segment_block_precond(self, A_mv, n, dtype, device, provs, caches, weights):
        """
        Build a per-segment block-Jacobi base inverse for segmented providers.

        The preferred runtime path forms exact principal blocks from the full
        weighted LM residual-row Jacobian.  If that row assembly is unavailable,
        the legacy sampled provider-cache path remains available and is marked
        explicitly in state.
        """
        if not provs:
            return None

        if bool(getattr(self, "spla_segment_block_exact_enable", True)):
            t_exact = time.perf_counter()
            try:
                pre = self._spla_build_exact_segment_block_precond(A_mv, n, dtype, device, provs, caches=caches)
                return pre
            except Exception as exc:
                self.state["spla_segment_block_exact"] = False
                self.state["spla_segment_block_exact_unavailable_reason"] = str(exc)
            finally:
                elapsed = 1e3 * (time.perf_counter() - t_exact)
                prev_total = float(self.state.get("spla_exact_block_setup_ms_observed_total", 0.0) or 0.0)
                prev_count = int(self.state.get("spla_exact_block_setup_observed_count", 0) or 0)
                self.state["spla_exact_block_setup_ms_observed_last"] = float(elapsed)
                self.state["spla_exact_block_setup_ms_observed_total"] = float(prev_total + elapsed)
                self.state["spla_exact_block_setup_observed_count"] = int(prev_count + 1)

        diag_A = self.state.get("_spla_diag_base", None)
        if not (torch.is_tensor(diag_A) and int(diag_A.numel()) == int(n)):
            try:
                self._spla_build_jacobi_precond(A_mv, n, dtype, device, provs, caches, weights)
                diag_A = self.state.get("_spla_diag_base", None)
            except Exception:
                diag_A = None
        if torch.is_tensor(diag_A) and int(diag_A.numel()) == int(n):
            diag_A = diag_A.to(device=device, dtype=dtype).real.clamp_min(self.tiny).contiguous()
        else:
            diag_A = torch.ones(int(n), device=device, dtype=dtype)

        Dlm = self.state.get("_diag_Dlm", None)
        if torch.is_tensor(Dlm) and int(Dlm.numel()) == int(n):
            Dlm = Dlm.to(device=device, dtype=dtype).real.clamp_min(self.tiny)
        else:
            Dlm = None
        lam = float(self.state.get("lam", 0.0) or 0.0)
        Sdiag = getattr(self, "_last_S_diag", None)
        if torch.is_tensor(Sdiag) and int(Sdiag.numel()) == int(n):
            Sdiag = Sdiag.to(device=device, dtype=dtype).reshape(-1)
        else:
            Sdiag = None

        fallback_offsets, cur = {}, 0
        for pr in provs:
            if id(pr) not in fallback_offsets:
                fallback_offsets[id(pr)] = cur
                cur += int(pr.num_parameters())

        block_accum: dict[tuple[int, int], Tensor] = {}
        block_meta: dict[tuple[int, int], dict[str, object]] = {}
        with registry.use_provider_offsets(self.provider_offsets):
            for pr, cache, w_provider in zip(provs, caches, weights):
                builder = getattr(pr, "segment_block_normal", None)
                if not callable(builder):
                    continue
                try:
                    out = builder(cache, normalize=True)
                except Exception:
                    continue
                if not isinstance(out, dict):
                    continue
                Hblocks = out.get("blocks", None)
                segments = out.get("segments", None)
                if not torch.is_tensor(Hblocks) or Hblocks.dim() != 4:
                    continue
                if not torch.is_tensor(segments):
                    continue
                O, S, Pseg, Pseg2 = map(int, Hblocks.shape)
                if O <= 0 or S <= 0 or Pseg <= 0 or Pseg2 != Pseg:
                    continue
                if int(segments.numel()) != S:
                    continue

                Pprov = int(pr.num_parameters())
                if Pprov % max(1, O) != 0:
                    continue
                P_o = Pprov // max(1, O)
                if P_o % Pseg != 0:
                    continue
                S_full = P_o // Pseg

                try:
                    off = self._spla_provider_offset(pr, fallback_offsets)
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))

                Hblocks = Hblocks.to(device=device, dtype=dtype)
                seg_ids = segments.to(device=device, dtype=torch.long).reshape(-1)
                for o in range(O):
                    out_off = off + o * P_o
                    for s_local in range(S):
                        s_global = int(seg_ids[s_local].item())
                        if s_global < 0 or s_global >= S_full:
                            continue
                        glo = out_off + s_global * Pseg
                        ghi = glo + Pseg
                        if ghi > int(n):
                            continue
                        Hs = float(w_provider) * Hblocks[o, s_local].clone()
                        if Sdiag is not None:
                            ss = Sdiag[glo:ghi]
                            Hs = ss.view(-1, 1) * Hs * ss.view(1, -1)
                        key = (int(glo), int(ghi))
                        if key in block_accum:
                            block_accum[key] = block_accum[key] + Hs
                            meta = block_meta[key]
                            meta["provider_count"] = int(meta.get("provider_count", 1)) + 1
                        else:
                            block_accum[key] = Hs
                            block_meta[key] = {
                                "kind": "segment",
                                "provider_id": id(pr),
                                "output": int(o),
                                "segment": int(s_global),
                                "provider_count": 1,
                            }

        if not block_accum:
            return None
        blocks: list[tuple[int, int, Tensor]] = []
        parameter_blocks: list[SPLAParameterBlock] = []
        eye_cache: dict[int, Tensor] = {}
        for (glo, ghi), Hs0 in sorted(block_accum.items()):
            Pseg = int(ghi) - int(glo)
            Hs = Hs0.clone()
            if Dlm is not None and lam > 0.0:
                idx = torch.arange(Pseg, device=device)
                Hs[idx, idx] = Hs[idx, idx] + lam * Dlm[glo:ghi]
            else:
                eye = eye_cache.get(Pseg)
                if eye is None:
                    eye = torch.eye(Pseg, dtype=dtype, device=device)
                    eye_cache[Pseg] = eye
                Hs = Hs + self.tiny * eye
            stabilized = self._spla_cholesky_runtime_block(Hs)
            if stabilized is None:
                continue
            H_reg, L = stabilized
            L = L.detach().contiguous()
            blocks.append((glo, ghi, L))
            parameter_blocks.append(
                SPLAParameterBlock(
                    indices=torch.arange(glo, ghi, device=device, dtype=torch.long),
                    identity=("segment", int(glo), int(ghi)),
                    metadata=dict(block_meta.get((glo, ghi), {})),
                    normal=H_reg.detach().contiguous(),
                    chol=L,
                )
            )
        if not blocks:
            return None
        diag_inv = (1.0 / diag_A.clamp_min(self.tiny)).contiguous()
        self.state["_spla_diag_base"] = diag_A.detach().clone().to(device=device, dtype=dtype)
        self.state["spla_diag_source"] = "segment_block"
        self.state["spla_base"] = "segment_block"
        self.state["spla_segment_block_exact"] = False
        self.state["spla_segment_block_source"] = "provider_cache_sampled"
        self.state["spla_segment_block_allows_diag_fallback"] = True
        self.state["spla_segment_blocks"] = int(len(blocks))
        self.state["spla_segment_block_size"] = int(blocks[0][1] - blocks[0][0])
        self.state["spla_segment_block_accumulated"] = int(len(block_accum))
        self.state["_spla_segment_parameter_blocks"] = tuple(parameter_blocks)
        return self._spla_make_block_diag_precond(diag_inv, blocks)

    @torch.no_grad()
    def _spla_build_mixture_component_block_precond(self, A_mv, n, dtype, device, provs, caches, weights):
        """
        Build a component-block base inverse for PDF mixtures.

        Each block is the per-component Gauss-Newton block in the current solve
        coordinates, plus the LM damping diagonal. Uncovered entries use the
        usual diagonal SPLA fallback.
        """
        if not self._spla_any_mixture_cache(caches):
            return None

        diag_A = self.state.get("_spla_diag_base", None)
        if not (torch.is_tensor(diag_A) and int(diag_A.numel()) == int(n)):
            try:
                self._spla_build_jacobi_precond(A_mv, n, dtype, device, provs, caches, weights)
                diag_A = self.state.get("_spla_diag_base", None)
            except Exception:
                diag_A = None
        if torch.is_tensor(diag_A) and int(diag_A.numel()) == int(n):
            diag_A = diag_A.to(device=device, dtype=dtype).real.clamp_min(self.tiny).contiguous()
        else:
            diag_A = torch.ones(int(n), device=device, dtype=dtype)

        Dlm = self.state.get("_diag_Dlm", None)
        if torch.is_tensor(Dlm) and int(Dlm.numel()) == int(n):
            Dlm = Dlm.to(device=device, dtype=dtype).real.clamp_min(self.tiny)
        else:
            Dlm = None
        lam = float(self.state.get("lam", 0.0) or 0.0)
        Sdiag = getattr(self, "_last_S_diag", None)
        if torch.is_tensor(Sdiag) and int(Sdiag.numel()) == int(n):
            Sdiag = Sdiag.to(device=device, dtype=dtype).reshape(-1)
        else:
            Sdiag = None

        fallback_offsets, cur = {}, 0
        for pr in provs:
            if id(pr) not in fallback_offsets:
                fallback_offsets[id(pr)] = cur
                cur += int(pr.num_parameters())

        def _chol_block(H: Tensor) -> Optional[Tensor]:
            H = 0.5 * (H + H.mH)
            eye = torch.eye(int(H.shape[0]), dtype=H.dtype, device=H.device)
            eps = safe_finfo(H.dtype).eps
            base = float(H.diag().abs().mean().clamp_min(self.tiny).item())
            for k in range(8):
                try:
                    return torch.linalg.cholesky(H + ((10.0 ** k) * eps * base) * eye)
                except RuntimeError:
                    continue
            try:
                vals, vecs = torch.linalg.eigh(H)
                floor = max(eps * base, self.tiny)
                vals = vals.clamp_min(floor)
                return torch.linalg.cholesky(vecs @ torch.diag(vals).to(H) @ vecs.mH)
            except RuntimeError:
                return None

        blocks: list[tuple[int, int, Tensor]] = []
        parameter_blocks: list[SPLAParameterBlock] = []
        with registry.use_provider_offsets(self.provider_offsets):
            for pr, cache, w_provider in zip(provs, caches, weights):
                if not self._spla_cache_uses_mixture(cache):
                    continue
                if not self._spla_mixture_scalar_output_guard(cache, context="component-block preconditioner"):
                    continue
                try:
                    J = pr.jacobian(cache, out_dim=None)
                except Exception:
                    continue
                if J.dim() == 2:
                    J = J.unsqueeze(1)
                if J.dim() != 3:
                    continue
                B, O, P_active = int(J.shape[0]), int(J.shape[1]), int(J.shape[2])
                S = int(cache.get("S", 0))
                Pseg = int(cache.get("Pseg", 0))
                Pprov = int(pr.num_parameters())
                if O != 1:
                    self._spla_mixture_scalar_output_guard(cache, context="component-block preconditioner", J=J)
                    continue
                if S <= 0 or Pseg <= 0 or P_active != S * Pseg or Pprov != P_active:
                    continue

                try:
                    w_rows = pr._row_weights_from_cache(cache)
                except Exception:
                    w_rows = None
                if torch.is_tensor(w_rows):
                    if not self._spla_mixture_scalar_output_guard(
                        cache,
                        context="component-block preconditioner",
                        row_weights=w_rows,
                    ):
                        continue
                    w_flat = w_rows.reshape(B, -1)[:, 0].to(device=J.device, dtype=J.dtype)
                else:
                    w_flat = torch.ones(B, device=J.device, dtype=J.dtype)
                row_scalar = cache.get("row_weight_scalar", None) if isinstance(cache, dict) else None
                if row_scalar is not None:
                    w_flat = w_flat * float(row_scalar)
                R = float(max(1, B * O))

                try:
                    off = self._spla_provider_offset(pr, fallback_offsets)
                except Exception:
                    off = int(fallback_offsets.get(id(pr), 0))
                for s in range(S):
                    lo = s * Pseg
                    hi = lo + Pseg
                    Js = J[:, 0, lo:hi].to(device=device, dtype=dtype)
                    Hs = torch.einsum(
                        "b,bi,bj->ij",
                        w_flat.to(device=device, dtype=dtype),
                        Js.conj(),
                        Js,
                    )
                    Hs = (float(w_provider) / R) * Hs
                    glo = off + lo
                    ghi = off + hi
                    if ghi > int(n):
                        continue
                    if Sdiag is not None:
                        ss = Sdiag[glo:ghi]
                        Hs = ss.view(-1, 1) * Hs * ss.view(1, -1)
                    if Dlm is not None and lam > 0.0:
                        Hs = Hs.clone()
                        idx = torch.arange(Pseg, device=device)
                        Hs[idx, idx] = Hs[idx, idx] + lam * Dlm[glo:ghi]
                    else:
                        Hs = Hs + self.tiny * torch.eye(Pseg, dtype=dtype, device=device)
                    L = _chol_block(Hs)
                    if L is None:
                        continue
                    blocks.append((glo, ghi, L.detach().contiguous()))
                    parameter_blocks.append(
                        SPLAParameterBlock(
                            indices=torch.arange(glo, ghi, device=device, dtype=torch.long),
                            identity=("component", int(glo), int(ghi)),
                            metadata={
                                "kind": "component",
                                "provider_id": id(pr),
                                "output": 0,
                                "component": int(s),
                                "normal_source": "mixture_component_block",
                            },
                            normal=(L @ L.mH).detach().contiguous(),
                            chol=L.detach().contiguous(),
                        )
                    )

        if not blocks:
            return None
        diag_inv = (1.0 / diag_A.clamp_min(self.tiny)).contiguous()
        self.state["_spla_diag_base"] = diag_A.detach().clone().to(device=device, dtype=dtype)
        self.state["spla_diag_source"] = "mixture_component_block"
        self.state["spla_base"] = "component_block"
        self.state["spla_mixture_blocks"] = int(len(blocks))
        self.state["spla_mixture_block_size"] = int(blocks[0][1] - blocks[0][0])
        self.state["_spla_component_parameter_blocks"] = tuple(parameter_blocks)
        return self._spla_make_block_diag_precond(diag_inv, blocks)

    def _spla_canonicalize_M_inv(self, M_inv, A_mv, n, b, provs, caches, weights):
        """Turn M_inv into a callable B^{-1}; if None, build Jacobi like before."""
        with self._spla_timed("spla_base_precond_setup_ms"):
            precond = self._spla_canonicalize_M_inv_impl(M_inv, A_mv, n, b, provs, caches, weights)
        self._spla_record_active_base_kind()
        return precond

    def _spla_canonicalize_M_inv_impl(self, M_inv, A_mv, n, b, provs, caches, weights):
        base_mode = str(getattr(self, "spla_base", "auto") or "auto").lower()
        caller_diag = torch.is_tensor(M_inv) and M_inv.dim() == 1
        if M_inv is None or caller_diag:
            if base_mode in {"auto", "segment_block", "segmented_block", "block_jacobi"}:
                block_pre = self._spla_build_segment_block_precond(
                    A_mv, n, b.dtype, b.device, provs, caches, weights
                )
                if block_pre is not None:
                    return block_pre
                if base_mode != "auto":
                    self.state["spla_segment_block_fallback"] = "caller" if caller_diag else "jacobi"
            if base_mode in {"auto", "component_block", "mixture_component", "mixture_block"}:
                block_pre = self._spla_build_mixture_component_block_precond(
                    A_mv, n, b.dtype, b.device, provs, caches, weights
                )
                if block_pre is not None:
                    return block_pre
                if base_mode != "auto":
                    self.state["spla_mixture_block_fallback"] = "caller" if caller_diag else "jacobi"
            if caller_diag:
                self.state["spla_diag_source"] = "caller"
                d = M_inv
                try:
                    self.state["_spla_diag_base"] = (
                        1.0 / d.to(device=b.device, dtype=b.dtype).real.clamp_min(self.tiny)
                    ).detach().clone()
                except Exception:
                    pass
                self.state["spla_base"] = "jacobi"
                self.state["spla_active_base_kind"] = "diagonal"
                return (lambda X, d=d: d.view(-1, 1) * X if X.dim() == 2 else d * X)
            return self._spla_build_jacobi_precond(A_mv, n, b.dtype, b.device, provs, caches, weights)
        self.state["spla_diag_source"] = "caller"
        if torch.is_tensor(M_inv):
            if M_inv.dim() == 1:
                d = M_inv
                try:
                    self.state["_spla_diag_base"] = (
                        1.0 / d.to(device=b.device, dtype=b.dtype).real.clamp_min(self.tiny)
                    ).detach().clone()
                except Exception:
                    pass
                self.state["spla_base"] = "jacobi"
                self.state["spla_active_base_kind"] = "diagonal"
                return (lambda X, d=d: d.view(-1, 1) * X if X.dim() == 2 else d * X)
            if M_inv.dim() == 2:
                B = 0.5 * (M_inv + M_inv.mH)
                self.state["spla_base"] = "caller"
                self.state["spla_active_base_kind"] = "caller"
                return (lambda X, B=B: B @ X)
            raise ValueError("Unsupported tensor shape for M_inv")
        if callable(M_inv):
            self.state["spla_base"] = "caller"
            self.state["spla_active_base_kind"] = "caller"
            return M_inv
        # best-effort identity
        self.state["spla_base"] = "caller"
        self.state["spla_active_base_kind"] = "caller"
        return (lambda X: X)

    def _spla_make_woodbury(self, Binv, U):
        with self._spla_timed("spla_precond_setup_ms"):
            return self._spla_make_woodbury_impl(Binv, U)

    def _spla_make_woodbury_impl(self, Binv, U):
        """
        Build a *robust* Woodbury preconditioner:
            M^{-1} = B^{-1} - B^{-1} U (I + U^H B^{-1} U)^{-1} U^H B^{-1}.
        We assemble G = I + (B^{-1/2}U)^H (B^{-1/2}U), which is SPD by construction.
        """
        assert U.dim() == 2, "SPLA basis U must be a 2-D matrix"
        n, r = U.shape

        def _chol_robust(G):
            # symmetrize against tiny asymmetry, then try Cholesky with adaptive jitter
            G = 0.5 * (G + G.mH)
            eye_r = torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
            eps = safe_finfo(G.dtype).eps
            for k in range(7):  # eps, 10*eps, ... 1e6*eps
                try:
                    return torch.linalg.cholesky(G)
                except RuntimeError:
                    G = G + (10.0 ** k) * eps * eye_r
            # last resort: eigenvalue lift
            w, Q = torch.linalg.eigh(G)
            shift = (-w.min()).clamp_min(0) + 10.0 * eps
            G_fixed = Q @ torch.diag(w + shift).to(dtype=G.dtype, device=G.device) @ Q.mH
            return torch.linalg.cholesky(0.5 * (G_fixed + G_fixed.mH))

        I_r = torch.eye(r, dtype=U.dtype, device=U.device)

        # Case A: diagonal Binv
        if torch.is_tensor(Binv) and Binv.dim() == 1:
            d = Binv.real.clamp_min(safe_finfo(Binv.dtype).tiny)
            Y = d.sqrt().to(dtype=U.dtype).view(-1, 1) * U   # Y = B^{-1/2} U
            G = I_r + Y.mH @ Y                               # G = I + Y^H Y
            L = _chol_robust(G)
            try:
                self.state["spla_G_chol"] = L.detach().clone()
            except Exception:
                pass
            return _WoodburyPrecond(Binv, U, L)

        # Case B: dense SPD Binv
        if torch.is_tensor(Binv) and Binv.dim() == 2:
            Binv = 0.5 * (Binv + Binv.mH)  # enforce Hermitian symmetry
            jitter = getattr(self, "spla_binv_jitter", 0.0)
            if jitter:
                Binv = Binv + jitter * torch.eye(n, dtype=Binv.dtype, device=Binv.device)
            Lb = torch.linalg.cholesky(Binv)  # Binv = Lb @ Lb^H
            Y  = Lb.mH @ U                    # Y = B^{-1/2} U
            G  = I_r + Y.mH @ Y
            L  = _chol_robust(G)
            try:
                self.state["spla_G_chol"] = L.detach().clone()
            except Exception:
                pass
            return _WoodburyPrecond(Binv, U, L)

        # Case C: operator Binv (callable)
        BU = Binv(U)                          # shape (n, r)
        G  = I_r + U.mH @ BU
        L  = _chol_robust(G)
        try:
            self.state["spla_G_chol"] = L.detach().clone()
        except Exception:
            pass
        return _WoodburyPrecond(Binv, U, L)

    def _spla_make_balancing_precond(self, A_mv, base_precond, coarse: Optional[CoarseSpace]):
        with self._spla_timed("spla_precond_setup_ms"):
            return self._spla_make_balancing_precond_impl(A_mv, base_precond, coarse)

    def _spla_make_balancing_precond_impl(self, A_mv, base_precond, coarse: Optional[CoarseSpace]):
        if not bool(getattr(self, "spla_balance_enable", True)):
            return None
        if coarse is None or not torch.is_tensor(coarse.Z) or not torch.is_tensor(coarse.AZ):
            return None
        Z = coarse.Z
        AZ = coarse.AZ
        if Z.dim() != 2 or AZ.dim() != 2 or Z.shape != AZ.shape or Z.numel() == 0:
            self.state["spla_balancing_fallback"] = "invalid_coarse_shape"
            return None

        dtype, device = Z.dtype, Z.device
        E = Z.mH @ AZ
        E = 0.5 * (E + E.mH)
        if E.numel() == 0:
            self.state["spla_balancing_fallback"] = "empty_coarse_gram"
            return None
        with self._spla_timed("spla_coarse_factor_ms"):
            try:
                evals = torch.linalg.eigvalsh(E)
                emax = float(evals.real.max().clamp_min(self.tiny).item())
                emin = float(evals.real.min().item())
                eps = safe_finfo(E.dtype).eps
                rank_tol = max(float(getattr(self, "tiny", 1e-12)), 1000.0 * eps * emax)
                if (not math.isfinite(emin)) or emin <= rank_tol:
                    self.state["spla_balancing_fallback"] = "rank_deficient_coarse"
                    self.state["spla_balancing_emin"] = float(emin) if math.isfinite(emin) else float("nan")
                    return None
                cond = float(emax / max(float(emin), self.tiny))
                cond_max = float(getattr(self, "spla_coarse_condition_max", float("inf")) or float("inf"))
                if math.isfinite(cond_max) and cond > cond_max:
                    self.state["spla_balancing_fallback"] = "coarse_condition_exceeded"
                    self.state["spla_balancing_condition"] = cond
                    self.state["spla_balancing_condition_max"] = cond_max
                    return None
            except Exception:
                emax = float("nan")
                emin = float("nan")
                eps = safe_finfo(E.dtype).eps

            eye = torch.eye(E.shape[0], dtype=dtype, device=device)
            base = float(E.diag().real.abs().mean().clamp_min(self.tiny).item())
            L, info = torch.linalg.cholesky_ex(E)
            regularized = bool(int(info.max().item()) != 0)
            if regularized:
                L = None
                for k in range(6):
                    try:
                        L = torch.linalg.cholesky(E + ((10.0 ** k) * eps * base) * eye)
                        break
                    except RuntimeError:
                        continue
            if L is None:
                self.state["spla_balancing_fallback"] = "cholesky_failed"
                return None

        try:
            self.state["spla_balancing_used"] = True
            self.state["spla_balancing_rank"] = int(Z.shape[1])
            self.state["spla_balancing_source"] = coarse.source
            self.state["spla_balancing_emin"] = float(emin)
            self.state["spla_balancing_emax"] = float(emax)
            self.state["spla_balancing_condition"] = float(emax / max(float(emin), self.tiny)) if math.isfinite(emin) else float("nan")
            self.state["spla_balancing_regularized_coarse_solve"] = bool(regularized)
            pre_tmp = _BalancingPrecond(base_precond, Z, AZ, L.detach().contiguous())
            exact = pre_tmp.matvec(AZ) - Z
            denom = torch.linalg.vector_norm(Z).clamp_min(self.vtiny)
            probe_cols = min(4, int(Z.shape[0]))
            try:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(self.state.get("iter", 0)) + 20260622)
                sym_probe = torch.randn(int(Z.shape[0]), probe_cols, dtype=dtype, device=device, generator=gen)
            except Exception:
                sym_probe = torch.randn(int(Z.shape[0]), probe_cols, dtype=dtype, device=device)
            P_probe = pre_tmp.matvec(sym_probe)
            lhs = sym_probe.mH @ P_probe
            self.state["spla_balancing_coarse_exactness_relerr"] = float((torch.linalg.vector_norm(exact) / denom).item())
            self.state["spla_balancing_symmetry_relerr"] = float(
                (torch.linalg.vector_norm(lhs - lhs.mH) / torch.linalg.vector_norm(lhs).clamp_min(self.vtiny)).item()
            )
        except Exception:
            pass
        precond = _BalancingPrecond(base_precond, Z, AZ, L.detach().contiguous())
        precond._timing_add = self._spla_timing_add
        return precond

    def _spla_balancing_correct_x0(self, A_mv, b: Tensor, x0, balancing_precond):
        if x0 is None or not isinstance(balancing_precond, _BalancingPrecond):
            return x0
        try:
            r0 = b - self._linop_matvec(A_mv, x0)
            R = r0.reshape(-1, 1)
            Z = balancing_precond.Z.to(device=R.device, dtype=R.dtype)
            corr = Z @ balancing_precond.solve_E(Z.mH @ R)
            x_corr = x0 + corr.reshape_as(x0)
            self.state["spla_balancing_x0_corrected"] = True
            return x_corr
        except Exception:
            self.state["spla_balancing_x0_corrected"] = False
            return x0

    def _spla_maybe_overdamped_precond(self, A_mv, M_inv, n, b):
        """Return a base preconditioner when in the overdamped regime, else None."""
        try:
            _lomj_raw = self.state.get("lam_over_medJ_alg", None)
            lomj = float(_lomj_raw) if _lomj_raw is not None and math.isfinite(float(_lomj_raw)) else float("inf")
            cutoff = float(getattr(self, "spla_overdamped_cutoff", 1e3))
            if lomj > cutoff:
                provs, caches, weights = self._spla_collect_provider_caches()
                if not provs and M_inv is not None:
                    return M_inv
                return (M_inv if (M_inv is not None)
                        else self._spla_build_jacobi_precond(A_mv, n, b.dtype, b.device, provs, caches, weights))
        except Exception:
            pass
        return None

    @torch.no_grad()
    def _spla_build_jacobi_precond(self, A_mv, n, dtype, device, provs, caches, weights):
        dA = self.state.get("_spla_diag_base", None)
        if torch.is_tensor(dA) and int(dA.numel()) == n:
            dinv = (1.0 / dA.to(device=device, dtype=dtype).clamp_min(self.tiny)).contiguous()
            self.state["spla_base"] = "jacobi"
            self.state["spla_active_base_kind"] = "diagonal"
            return (lambda X, dinv=dinv: dinv.view(-1,1)*X if X.dim()==2 else dinv*X)

        d = torch.zeros(n, device=device, dtype=dtype)

        # --- NEW: local deterministic fallbacks if a provider wasn't registered ---
        fallback_offsets, cur = {}, 0
        for _pr in provs:
            if id(_pr) not in fallback_offsets:
                fallback_offsets[id(_pr)] = cur
                cur += int(_pr.num_parameters())

        with registry.use_provider_offsets(self.provider_offsets):
            for pr, cache, w in zip(provs, caches, weights):
                loc = pr.spla_diag_jtj(cache)
                if loc is None:
                    continue
                off = self._spla_provider_offset(pr, fallback_offsets)
                P = int(pr.num_parameters())
                d[off:off+P] += float(w) * loc.to(device=device, dtype=dtype)

        Dlm = self.state.get("_diag_Dlm", None)
        lam = float(self.state.get("lam", 0.0))
        if torch.is_tensor(Dlm) and int(Dlm.numel()) == n and lam > 0.0:
            d = d + lam * Dlm.to(device=device, dtype=dtype)
        d = d.clamp_min(self.tiny).contiguous()
        self.state["_spla_diag_base"] = d.detach().clone()
        self.state["spla_diag_source"] = "assembled"
        self.state["spla_base"] = "jacobi"
        self.state["spla_active_base_kind"] = "diagonal"
        dinv = (1.0 / d).contiguous()
        return (lambda X, dinv=dinv: dinv.view(-1,1)*X if X.dim()==2 else dinv*X)
    # endregion Preconditioners: canonicalize B^{-1}, build Woodbury

    # -------------------------------------------------------------------------
    # region Balancing coarse-space and legacy projected-deflation paths
    # -------------------------------------------------------------------------
    def _spla_certify_existing_coarse_space(
        self,
        A_mv,
        b: Tensor,
        coarse: Optional[CoarseSpace],
        *,
        source: str,
        allow_diagonal_fallback: bool = True,
    ) -> Optional[CoarseSpace]:
        """Recertify a generic coarse candidate space with the active base metric."""
        if coarse is None or not torch.is_tensor(coarse.Z) or coarse.Z.numel() == 0:
            return None
        try:
            B_metric, metric_source, active_base_kind = self._spla_active_certification_metric(
                b,
                reason_key="spla_generic_certification_unavailable_reason",
                allow_diagonal=bool(allow_diagonal_fallback),
            )
            if B_metric is None:
                return None
            metric_exact = bool(getattr(B_metric, "B_is_exact_for_active_preconditioner", True))
            metadata = [
                {"source_kind": str(source), "source": str(source)}
                for _ in range(int(coarse.Z.shape[1]))
            ]
            certified = certify_coarse_candidates(
                A_mv,
                B_metric,
                coarse.Z.to(device=b.device, dtype=b.dtype),
                theta_low=float(getattr(self, "spla_projected_theta_low", 0.5) or 0.5),
                theta_high=float(getattr(self, "spla_projected_theta_high", 2.0) or 2.0),
                residual_tol=float(getattr(self, "spla_projected_residual_tol", 1e-6) or 1e-6),
                rank_tol=float(getattr(self, "spla_collision_rank_tol", 1e-10) or 1e-10),
                candidate_metadata=metadata,
            )
            selected = select_budgeted_modes(
                certified,
                rank_cap=max(0, int(getattr(self, "spla_coarse_rank_cap", getattr(self, "spla_coarse_rank", 16)) or 0)),
                strategy=str(getattr(self, "spla_coarse_selection", "predicted_time") or "predicted_time"),
            )
        except Exception as exc:
            self.state["spla_generic_certification_unavailable_reason"] = str(exc)
            return None
        self.state["spla_generic_certification_metric_source"] = metric_source
        self.state["spla_generic_certification_active_base_kind"] = str(active_base_kind)
        self.state["spla_generic_certification_metric_exact_for_active_preconditioner"] = bool(metric_exact)
        self.state["spla_generic_projected_rank"] = int(selected.diagnostics.get("rank_after_B", 0) or 0)
        self.state["spla_generic_projected_admitted_rank"] = int(selected.diagnostics.get("admitted_rank", 0) or 0)
        self.state["spla_generic_projected_rejection_counts"] = dict(selected.rejection_counts)
        self.state["spla_generic_projected_residual_hygiene_large_count"] = int(
            selected.diagnostics.get("residual_hygiene_large_count", 0) or 0
        )
        self.state["spla_generic_projected_admitted_residual_hygiene_large_count"] = int(
            selected.diagnostics.get("admitted_residual_hygiene_large_count", 0) or 0
        )
        if selected.selected_rank <= 0:
            self.state["spla_generic_certification_unavailable_reason"] = "no_projected_modes_admitted"
            return None
        Z = selected.selected_basis
        AZ = selected.selected_A_basis
        if Z is None or AZ is None:
            self.state["spla_generic_certification_unavailable_reason"] = "selected_basis_empty"
            return None
        theta = torch.tensor([m.theta for m in selected.selected_modes], dtype=b.dtype, device=b.device)
        self.state["spla_generic_certification_unavailable_reason"] = None
        return CoarseSpace(
            Z=torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            AZ=torch.nan_to_num(AZ, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            theta=theta,
            source=str(coarse.source),
            metadata={
                "input_source": coarse.source,
                "certified": True,
                "certification_source": str(source),
                "selected_rank": int(selected.selected_rank),
                "rejection_counts": dict(selected.rejection_counts),
            },
        )

    def _spla_build_collision_candidate_space(
        self,
        A_mv,
        b: Tensor,
        provs,
        caches,
        *,
        force: bool = False,
        rank_cap: Optional[int] = None,
    ) -> Optional[SPLACandidateSpace]:
        """Build screened analytic collision candidate modes before certification."""
        del A_mv
        if not bool(getattr(self, "spla_collision_enable", True)):
            self.state["spla_collision_unavailable_reason"] = "disabled"
            return None
        if (not force) and bool(getattr(self, "spla_gate_heuristic_enable", True)):
            rho_gate = self.state.get("spla_rho_gate", self.state.get("spla_rho_hat", None))
            thresh = float(getattr(self, "spla_collision_rho_gate_min", 0.0) or 0.0)
            if rho_gate is not None and math.isfinite(float(rho_gate)) and float(rho_gate) < thresh:
                self.state["spla_collision_unavailable_reason"] = "rho_gate_below_collision_trigger"
                return None
        try:
            candidate_rank_cap = max(0, int(rank_cap)) if rank_cap is not None else 0
        except Exception:
            candidate_rank_cap = 0
        n = int(b.numel())
        B_metric, metric_source, active_base_kind = self._spla_active_certification_metric(
            b,
            reason_key="spla_collision_unavailable_reason",
            allow_diagonal=True,
        )
        if B_metric is None:
            return None
        self.state["spla_collision_metric_source"] = str(metric_source)
        self.state["spla_collision_active_base_kind"] = str(active_base_kind)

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
                    self.state["spla_collision_unavailable_reason"] = f"provider_hook:{exc}"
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
            self.state["spla_collision_unavailable_reason"] = "no_atomic_hinges"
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
                    rank_cap=candidate_rank_cap if candidate_rank_cap > 0 else None,
                    dtype=b.dtype,
                    device=b.device,
                )
            except Exception as exc:
                self.state["spla_collision_unavailable_reason"] = f"collision_detection:{exc}"
                return None

        self.state["spla_collision_detection_diagnostics"] = dict(detection_diagnostics)
        self._spla_store_collision_distance_diagnostics(detection_diagnostics, prefix="spla_collision")
        self.state["spla_collision_activity_failure_counts"] = dict(detection_diagnostics.get("activity_failure_counts", {}) or {})
        self.state["spla_collision_usable_hinge_count"] = int(detection_diagnostics.get("usable_hinge_count", 0) or 0)
        self.state["spla_collision_threshold_rejected"] = int(detection_diagnostics.get("coincident_threshold_rejected", 0) or 0) + int(detection_diagnostics.get("opposed_threshold_rejected", 0) or 0)
        self.state["spla_collision_opposed_self_mirror_suppressed"] = int(detection_diagnostics.get("opposed_self_mirror_suppressed", 0) or 0)
        self.state["spla_collision_opposed_duplicate_pair_suppressed"] = int(detection_diagnostics.get("opposed_duplicate_pair_suppressed", 0) or 0)
        self.state["spla_collision_cluster_count"] = int(candidates.diagnostics.get("coincident_cluster_count", 0) or 0)
        self.state["spla_collision_coincident_count"] = int(candidates.diagnostics.get("coincident_cluster_count", 0) or 0)
        self.state["spla_collision_opposed_count"] = int(candidates.diagnostics.get("opposed_pair_count", 0) or 0)
        self.state["spla_collision_candidate_rank"] = int(candidates.Z.shape[1])
        self.state["spla_collision_candidate_rank_uncapped"] = int(
            candidates.diagnostics.get("candidate_rank_uncapped", candidates.Z.shape[1]) or 0
        )
        self.state["spla_collision_candidate_rank_cap"] = int(
            candidates.diagnostics.get("candidate_rank_cap", candidate_rank_cap) or 0
        )
        self.state["spla_collision_candidate_rank_cap_pruned"] = int(
            candidates.diagnostics.get("candidate_rank_cap_pruned", 0) or 0
        )
        self.state["spla_collision_lower_candidate_rank"] = int(candidates.diagnostics.get("lower_candidate_rank", 0) or 0)
        self.state["spla_collision_upper_candidate_rank"] = int(candidates.diagnostics.get("upper_candidate_rank", 0) or 0)
        self.state["spla_collision_lower_candidate_rank_uncapped"] = int(
            candidates.diagnostics.get("lower_candidate_rank_uncapped", self.state["spla_collision_lower_candidate_rank"]) or 0
        )
        self.state["spla_collision_upper_candidate_rank_uncapped"] = int(
            candidates.diagnostics.get("upper_candidate_rank_uncapped", self.state["spla_collision_upper_candidate_rank"]) or 0
        )
        self.state["spla_collision_same_block_suppressed"] = int(candidates.diagnostics.get("same_block_suppressed", 0) or 0)
        self.state["spla_collision_exact_duplicate_marked"] = int(candidates.diagnostics.get("exact_duplicate_marked", 0) or 0)
        self.state["spla_collision_exact_duplicate_pruned"] = int(candidates.diagnostics.get("exact_duplicate_pruned", 0) or 0)
        self.state["spla_collision_exact_opposed_marked"] = int(candidates.diagnostics.get("exact_opposed_marked", 0) or 0)
        self.state["spla_collision_exact_opposed_pruned"] = int(candidates.diagnostics.get("exact_opposed_pruned", 0) or 0)
        self.state["spla_collision_exact_gauge_pruned"] = int(candidates.diagnostics.get("exact_gauge_pruned", 0) or 0)
        self.state["spla_collision_exact_gauge_pruned_reason"] = candidates.diagnostics.get(
            "exact_gauge_pruned_reason",
            None,
        )
        if candidates.Z.numel() == 0:
            gauge_reason = candidates.diagnostics.get("exact_gauge_pruned_reason", None)
            self.state["spla_collision_unavailable_reason"] = (
                str(gauge_reason) if gauge_reason is not None else "no_collision_candidates"
            )
            return None
        Z0 = self._spla_localize_and_scale_Z(candidates.Z, n, Z_in_solve_space=False)
        if Z0 is None or Z0.numel() == 0:
            self.state["spla_collision_unavailable_reason"] = "candidate_localization_failed"
            return None
        metadata = [
            {
                "source_kind": col.source_kind,
                "tail": col.tail,
                "cluster_keys": col.cluster_keys,
                "radius": col.radius,
                "exact": col.exact,
                **dict(col.metadata),
            }
            for col in candidates.columns
        ]
        actual_suppressed = 0
        suppression_enabled = str(metric_source) == "exact_block_metric" and str(active_base_kind) == "exact_segment_block"
        self.state["spla_collision_actual_block_suppression_enabled"] = bool(suppression_enabled)
        self.state["spla_collision_actual_block_suppression_base_kind"] = str(active_base_kind)
        if suppression_enabled and Z0.dim() == 2 and Z0.shape[1] > 0:
            keep_cols: list[int] = []
            block_index_sets = [
                set(int(v) for v in block.indices.detach().cpu().reshape(-1).tolist())
                for block in getattr(B_metric, "blocks", ())
            ]
            for j in range(int(Z0.shape[1])):
                col = Z0[:, j]
                norm = torch.linalg.vector_norm(col).real
                tol = max(float(getattr(self, "tiny", 1e-30)), 1e-14 * float(norm.item() if torch.isfinite(norm) else 0.0))
                support = set(int(v) for v in torch.nonzero(col.abs().real > tol, as_tuple=False).flatten().detach().cpu().tolist())
                internal = bool(support) and any(support.issubset(block_set) for block_set in block_index_sets)
                if internal:
                    actual_suppressed += 1
                    continue
                keep_cols.append(j)
            if actual_suppressed:
                self.state["spla_collision_actual_block_suppressed"] = int(actual_suppressed)
                if keep_cols:
                    keep_t = torch.tensor(keep_cols, dtype=torch.long, device=Z0.device)
                    Z0 = Z0.index_select(1, keep_t)
                    metadata = [metadata[j] for j in keep_cols]
                else:
                    self.state["spla_collision_unavailable_reason"] = "all_candidates_internal_to_solver_blocks"
                    return None
            else:
                self.state["spla_collision_actual_block_suppressed"] = 0
        elif Z0.dim() == 2:
            self.state["spla_collision_actual_block_suppressed"] = 0
        Z_cert = Z0
        metadata_cert = metadata
        screen = None
        if bool(getattr(self, "spla_projected_screen_enable", True)):
            try:
                product_ctx = self._spla_streaming_product_context(
                    n=int(n),
                    dtype=b.dtype,
                    device=b.device,
                    enforce_row_cap=False,
                )
                screen = self._spla_projected_screen_with_cache(
                    source="collision",
                    state_prefix="spla_projected",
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
            except Exception as exc:
                self.state["spla_collision_unavailable_reason"] = f"projected_screen:{exc}"
                return None
            sdiag = dict(screen.diagnostics)
            self.state["spla_projected_screen_used"] = True
            self.state["spla_projected_screen_rank_after_B"] = int(sdiag.get("rank_after_B", 0) or 0)
            self.state["spla_projected_screen_mode_rank"] = int(sdiag.get("projected_mode_rank", 0) or 0)
            self.state["spla_projected_provisional_rank"] = int(sdiag.get("provisional_rank", 0) or 0)
            self.state["spla_projected_provisional_lower_rank"] = int(sdiag.get("provisional_lower_rank", 0) or 0)
            self.state["spla_projected_provisional_upper_rank"] = int(sdiag.get("provisional_upper_rank", 0) or 0)
            self.state["spla_projected_r_tau_Z_lambda"] = int(sdiag.get("r_tau_Z_lambda", 0) or 0)
            self.state["spla_projected_release_lower_crossings"] = tuple(sdiag.get("release_lower_crossings", ()) or ())
            self.state["spla_projected_release_upper_crossings"] = tuple(sdiag.get("release_upper_crossings", ()) or ())
            self.state["spla_projected_screen_rejection_counts"] = dict(screen.rejection_counts)
            self.state["spla_projected_screen_theta_min"] = sdiag.get("theta_min", None)
            self.state["spla_projected_screen_theta_max"] = sdiag.get("theta_max", None)
            self.state["spla_projected_screen_rhs_weights"] = tuple(sdiag.get("provisional_rhs_weights", ()) or ())
            if screen.provisional_rank <= 0:
                self.state["spla_collision_unavailable_reason"] = "projected_screen_released_all_candidates"
                return None
            Z_cert = screen.Z_provisional
            metadata_cert = [dict(md) for md in screen.provisional_metadata]
        else:
            self.state["spla_projected_screen_used"] = False
            self.state["spla_projected_provisional_rank"] = int(Z0.shape[1])

        self.state["spla_collision_unavailable_reason"] = None
        self.state["spla_collision_provisional_candidate_rank"] = int(Z_cert.shape[1])
        return SPLACandidateSpace(
            Z=torch.nan_to_num(Z_cert, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            source="collision_candidate",
            metadata={
                "candidate_rank": int(candidates.Z.shape[1]),
                "provisional_rank": int(Z_cert.shape[1]),
                "screened": bool(getattr(self, "spla_projected_screen_enable", True)),
            },
            column_metadata=tuple(dict(md) for md in metadata_cert),
        )

    def _spla_build_collision_coarse_space(
        self,
        A_mv,
        b: Tensor,
        provs,
        caches,
        *,
        force: bool = False,
        rank_cap: Optional[int] = None,
    ) -> Optional[CoarseSpace]:
        """Compatibility wrapper: build and certify analytic collision modes."""

        candidate = self._spla_build_collision_candidate_space(
            A_mv,
            b,
            provs,
            caches,
            force=force,
            rank_cap=rank_cap,
        )
        if candidate is None:
            return None
        coarse = self._spla_joint_certify_coarse_candidates(
            A_mv,
            b,
            [candidate],
            rank_cap=max(
                0,
                int(
                    rank_cap
                    if rank_cap is not None
                    else getattr(self, "spla_coarse_rank_cap", getattr(self, "spla_coarse_rank", 16))
                    or 0
                ),
            ),
            source="collision_balancing",
        )
        if coarse is None:
            self.state["spla_collision_unavailable_reason"] = str(
                self.state.get("spla_joint_certification_unavailable_reason", "no_projected_modes_admitted")
            )
            return None
        self.state["spla_projected_rank"] = int(self.state.get("spla_joint_projected_rank_after_B", 0) or 0)
        self.state["spla_projected_admitted_rank"] = int(self.state.get("spla_joint_projected_admitted_rank", 0) or 0)
        self.state["spla_projected_lower_rank"] = int(self.state.get("spla_joint_projected_lower_rank", 0) or 0)
        self.state["spla_projected_upper_rank"] = int(self.state.get("spla_joint_projected_upper_rank", 0) or 0)
        self.state["spla_projected_theta_min"] = self.state.get("spla_joint_projected_theta_min", None)
        self.state["spla_projected_theta_max"] = self.state.get("spla_joint_projected_theta_max", None)
        self.state["spla_projected_residual_max"] = self.state.get("spla_joint_projected_residual_max", None)
        self.state["spla_projected_B_orthogonality_error"] = self.state.get(
            "spla_joint_projected_B_orthogonality_error",
            None,
        )
        self.state["spla_collision_rejection_counts"] = dict(
            self.state.get("spla_joint_projected_rejection_counts", {}) or {}
        )
        self.state["spla_collision_unavailable_reason"] = None
        self.state["spla_coarse_rank"] = int(coarse.Z.shape[1])
        self.state["spla_coarse_source"] = coarse.source
        return coarse

    def _spla_deflated_from_U(self, A_mv, b, U, precond, n, x0, rtol_eff, maxit_eff, minit, track, verbose):
        """Legacy projected-deflation solve retained for explicit experimental opt-in."""
        Z = U
        Z_prev = self.state.get("_spla_recycle_Z", None)
        Z_prev_n = self.state.get("_spla_recycle_n", None)
        if torch.is_tensor(Z_prev) and Z_prev.numel() > 0 and Z_prev.shape[0] == U.shape[0] \
           and (Z_prev_n is None or int(Z_prev_n) == int(U.shape[0])):
            Zcat = torch.cat([U, Z_prev], dim=1)
            Z, _ = torch.linalg.qr(Zcat, mode="reduced")
            r_cap_cfg = int(getattr(self, "spla_rank_max", 0) or 0)
            r_cap = r_cap_cfg if r_cap_cfg > 0 else max(32, U.shape[1])
            if Z.shape[1] > r_cap:
                Z = Z[:, :r_cap].contiguous()
        rZ = Z.shape[1]
        if rZ == 0:
            return None

        # Small coarse operator (block product: one batched pass when the
        # operator exposes matmat instead of rZ separate jvp+vjp products)
        AZ = self._linop_matmat(A_mv, Z)
        E = Z.mH @ AZ
        E = 0.5 * (E + E.mH)
        try:
            L  = torch.linalg.cholesky(E); _ = 0.0
        except RuntimeError:
            ridge = float(getattr(self, "spla_deflate_ridge", 1e-10))
            L  = torch.linalg.cholesky(E + ridge * torch.eye(rZ, dtype=E.dtype, device=E.device))

        def _solve_E(rhs):  # rhs: (rZ,)
            return torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)

        def P_vec(v): return v - AZ @ _solve_E(Z.mH @ v)
        def Q_vec(v): return v - Z  @ _solve_E(Z.mH @ A_mv(v))

        b_def = P_vec(b)
        # Warm start
        if x0 is None:
            x0_prev = self.state.get("_pcg_last_x", None)
            n_prev  = self.state.get("_pcg_last_n", None)
            self.state.get("_pcg_last_its", None)
            if torch.is_tensor(x0_prev) and x0_prev.numel() == n and n_prev == n:
                x0 = x0_prev
        x0_def = None
        if x0 is not None:
            coarse = Z @ _solve_E(Z.mH @ b)
            x0_def = Q_vec(x0 - coarse)

        with self._spla_off(): # prevent recursion with the preconditioner
            with self._spla_timed("spla_pcg_ms"):
                sol = self._pcg_solve(
                    b_def, A=None, matvec=(lambda v: P_vec(A_mv(v))),
                    M_inv=self._spla_timed_precond(precond), n=n, x0=x0_def,
                    rtol=rtol_eff, atol=0.0, minit=minit, maxit=maxit_eff, track=True, verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False))
                )
        xhat, (its_def, res_def) = sol
        coarse = Z @ _solve_E(Z.mH @ b)
        x = Q_vec(xhat) + coarse
        if track:
            return x, (its_def, res_def)
        return x

    def _spla_build_high_rho_coarse_space(
        self,
        A_mv,
        b,
        precond,
        *,
        force: bool = False,
        extra_cols: Optional[Tensor] = None,
        reason: Optional[str] = None,
    ) -> Optional[CoarseSpace]:
        """Build a high-participation coarse space for the fixed balancing path."""
        if not force and not self._spla_is_high_rho():
            return None

        dev, dt = b.device, b.dtype
        rank_cap = max(0, int(getattr(self, "spla_coarse_rank_cap", getattr(self, "spla_coarse_rank", 16)) or 0))
        if rank_cap <= 0:
            self.state["spla_balancing_fallback"] = "high_rho_coarse_rank_cap_zero"
            return None
        cols = []
        if torch.is_tensor(extra_cols) and extra_cols.numel() > 0:
            cols.append(extra_cols)
        self.state["spla_coarse_reason"] = reason or ("forced" if force else "rho")

        # Gate-graph coarse space
        Ug = self._spla_build_gate_graph_basis(
            r_target=max(8, min(self.spla_rank, max(8, getattr(self, "spla_rmin", 24)//2))),
            device=dev, dtype=dt
        )
        if torch.is_tensor(Ug): cols.append(Ug)
        U_gate = self.state.get("spla_U_gate", None)

        # Residual-Krylov supplement (may return None)
        Uk = self._spla_build_residual_krylov(
            A_mv, precond,
            r_add=int(getattr(self, "spla_krylov_cols", 12)),
            sweeps=int(getattr(self, "spla_krylov_sweeps", 2)),
            inner_k=int(getattr(self, "spla_krylov_inner_cg", 3)),
            n=int(b.numel()), device=dev, dtype=dt
        )
        if torch.is_tensor(Uk): cols.append(Uk)

        # Any base columns saved in state
        U_base = self.state.get("spla_U_base", None)
        if torch.is_tensor(U_base): cols.append(U_base)

        # Reuse cached gate-graph basis if we didn’t just rebuild one
        if Ug is None:
            U_gate = self.state.get("spla_U_gate", None)
            if torch.is_tensor(U_gate): cols.append(U_gate)

        if not cols:
            return None

        def _current_solve_block(X: Tensor) -> Optional[Tensor]:
            if not torch.is_tensor(X) or X.numel() == 0 or X.dim() != 2:
                return None
            X = X.to(device=dev, dtype=dt)
            if int(X.shape[0]) == int(b.numel()):
                return X
            try:
                loc = getattr(self, "_localize_solve_space_matrix", None)
                if loc is not None:
                    Y = loc(X, n=int(b.numel()), amap_union=None)
                    if torch.is_tensor(Y) and int(Y.shape[0]) == int(b.numel()):
                        return Y.to(device=dev, dtype=dt)
            except Exception:
                pass
            try:
                blocks = getattr(self, "_blocks_current", None)
                if blocks:
                    for (_A_loc, amap_union) in reversed(blocks):
                        if int(amap_union.numel()) == int(b.numel()):
                            return X.index_select(0, amap_union.to(device=X.device, dtype=torch.long))
            except Exception:
                pass
            return None

        cols = [Y for Y in (_current_solve_block(C) for C in cols) if torch.is_tensor(Y)]
        if not cols:
            return None

        Z = torch.cat(cols, dim=1)
        # Columns above are already in the current solve coordinates. Re-scaling
        # here can double-count parameter scaling for gate/Krylov columns.
        # Optional pruning by D^{-1/2} energy
        if str(getattr(self, "spla_prune_metric", "Dinv")).lower().startswith("dinv"):
            try:
                D = self.state.get("_diag_Dlm", None)
                if torch.is_tensor(D) and D.numel() == Z.shape[0]:
                    inv_D = D.real.clamp_min(self.tiny).reciprocal()
                    w = (Z.abs().square() * inv_D.unsqueeze(1)).sum(0)
                    order = torch.argsort(w, descending=True)
                    r_keep = min(
                        int(rank_cap),
                        max(int(getattr(self, "spla_rmin", 24)), min(self.spla_rank, int(Z.shape[1]))),
                    )
                    Z = Z[:, order[:r_keep]]
            except Exception:
                pass

        Z = torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        input_cols = int(Z.shape[1])
        try:
            col_norm = torch.linalg.vector_norm(Z, dim=0)
            keep = torch.nonzero(col_norm > 10.0 * float(getattr(self, "vtiny", 1e-30)), as_tuple=False).flatten()
            if keep.numel() == 0:
                self.state["spla_balancing_fallback"] = "high_rho_coarse_zero_columns"
                return None
            Z = Z.index_select(1, keep)
        except Exception:
            pass

        rank_pruned = 0
        try:
            U_svd, svals, _Vh = torch.linalg.svd(Z, full_matrices=False)
            if int(svals.numel()) == 0:
                self.state["spla_balancing_fallback"] = "high_rho_coarse_empty_svd"
                return None
            smax = float(svals.real.max().item())
            rel = max(float(getattr(self, "spla_coarse_rank_tol", 0.0) or 0.0), 1e-10)
            tol = max(100.0 * float(getattr(self, "vtiny", 1e-30)), rel * smax)
            rank = int(torch.count_nonzero(svals.real > tol).item())
            if rank <= 0:
                self.state["spla_balancing_fallback"] = "high_rho_coarse_dependent_columns"
                return None
            rank_pruned = max(0, input_cols - rank)
            Z = U_svd[:, :rank].contiguous()
        except RuntimeError:
            try:
                Q, R = torch.linalg.qr(Z, mode="reduced")
                diag = torch.diagonal(R).abs().real
                dmax = float(diag.max().item()) if int(diag.numel()) else 0.0
                rel = max(float(getattr(self, "spla_coarse_rank_tol", 0.0) or 0.0), 1e-10)
                tol = max(100.0 * float(getattr(self, "vtiny", 1e-30)), rel * dmax)
                rank = int(torch.count_nonzero(diag > tol).item())
                if rank <= 0:
                    self.state["spla_balancing_fallback"] = "high_rho_coarse_dependent_columns"
                    return None
                rank_pruned = max(0, input_cols - rank)
                Z = Q[:, :rank].contiguous()
            except Exception:
                self.state["spla_balancing_fallback"] = "high_rho_coarse_rank_reveal_failed"
                return None

        self.state["spla_coarse_input_cols"] = int(input_cols)
        self.state["spla_coarse_input_rank"] = int(Z.shape[1])
        self.state["spla_coarse_dependent_pruned"] = int(rank_pruned)
        AZ = self._linop_matmat(A_mv, Z)
        E = 0.5 * (Z.mH @ AZ + AZ.mH @ Z)
        pruned = int(rank_pruned)
        theta = None
        try:
            evals, V = torch.linalg.eigh(E)
            emax = evals.real.max().clamp_min(self.tiny)
            tol = max(float(getattr(self, "spla_coarse_rank_tol", 0.0) or 0.0), 1000.0 * safe_finfo(E.dtype).eps) * float(emax.item())
            keep = torch.nonzero(evals.real > tol, as_tuple=False).flatten()
            pruned = int(pruned + int(evals.numel() - keep.numel()))
            if keep.numel() == 0:
                self.state["spla_balancing_fallback"] = "high_rho_coarse_rank_deficient"
                return None
            if pruned > 0:
                Vkeep = V.index_select(1, keep)
                Z = (Z @ Vkeep).contiguous()
                AZ = (AZ @ Vkeep).contiguous()
                theta = evals.real.index_select(0, keep).contiguous()
            else:
                theta = evals.real.contiguous()
        except Exception:
            theta = None
        if int(Z.shape[1]) > int(rank_cap):
            before_cap = int(Z.shape[1])
            if theta is not None and int(theta.numel()) == int(Z.shape[1]):
                score = torch.abs(torch.log(theta.real.clamp_min(self.tiny)))
                order = torch.argsort(score, descending=True)[: int(rank_cap)]
            else:
                col_norm = torch.linalg.vector_norm(Z, dim=0)
                order = torch.argsort(col_norm.real, descending=True)[: int(rank_cap)]
            Z = Z.index_select(1, order).contiguous()
            AZ = AZ.index_select(1, order).contiguous()
            if theta is not None and int(theta.numel()) >= int(order.numel()):
                theta = theta.index_select(0, order).contiguous()
            pruned += int(before_cap - int(rank_cap))

        source = f"high_participation_{reason or ('forced' if force else 'rho')}"
        coarse = CoarseSpace(
            Z=torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            AZ=torch.nan_to_num(AZ, nan=0.0, posinf=0.0, neginf=0.0).contiguous(),
            theta=theta,
            source=source,
            metadata={
                "reason": reason or ("forced" if force else "rho"),
                "pruned": int(pruned),
                "legacy_projected": False,
            },
        )
        self.state["spla_coarse_rank"] = int(coarse.Z.shape[1])
        self.state["spla_coarse_source"] = source
        self.state["spla_coarse_pruned"] = int(pruned)
        self.state["spla_deflated_used"] = False
        return coarse

    def _spla_maybe_high_rho_deflation(
        self,
        A_mv,
        b,
        precond,
        rtol,
        maxit,
        track,
        verbose,
        *,
        force: bool = False,
        extra_cols: Optional[Tensor] = None,
        reason: Optional[str] = None,
    ):
        """Legacy projected deflation route, disabled unless explicitly requested."""
        if not bool(getattr(self, "spla_legacy_projected_deflation", False)):
            return None
        coarse = self._spla_build_high_rho_coarse_space(
            A_mv,
            b,
            precond,
            force=force,
            extra_cols=extra_cols,
            reason=reason,
        )
        if coarse is None:
            return None
        self.state["spla_deflation_reason"] = reason or ("forced" if force else "rho")
        self.state["spla_projected_deflated_used"] = True
        self.state["spla_deflated_used"] = True
        return self._deflated_cg_solve(
            A_mv, b, coarse.Z, precond, rtol=rtol, maxit=maxit,
            flexible=bool(getattr(self, "spla_flexible", False)),
            track=track, verbose=verbose
        )

    # ---------- Legacy projected-deflation CG wrapper ----------
    def _deflated_cg_solve(
        self,
        Aop,
        b: Tensor,
        Z: Tensor,                 # n×r
        precond,                   # base preconditioner M^{-1}
        rtol: float,
        maxit: int,
        flexible: bool = False,
        track: bool = False,
        verbose: bool = False,
    ):
        """
        Solve P A x = Q b with P=I-AZ E^{-1}Zᴴ and Q=I-Z E^{-1}Zᴴ A,
        then correct x ← x + Z E^{-1}Zᴴ(b-Ax).
        """
        dev, dt = b.device, b.dtype
        n, r = int(b.numel()), int(Z.shape[1])
        # AZ and coarse Gram
        AZ  = self._linop_matmat(Aop, Z)                 # n×r
        Ec = Z.mH @ AZ                                    # r×r
        Ec = 0.5 * (Ec + Ec.mH)
        # Robust PD correction if needed
        try:
            L = torch.linalg.cholesky(Ec)
        except RuntimeError:
            jitter = 1e-8 * float(torch.diag(Ec).real.mean().clamp_min(self.tiny))
            L = torch.linalg.cholesky(Ec + jitter * torch.eye(r, device=dev, dtype=dt))
        def solve_E(v):  # r×k → r×k (triangular solves)
            v2 = v if v.ndim == 2 else v.unsqueeze(-1)        # -> (r,k)
            y2 = torch.cholesky_solve(v2, L, upper=False)     # (r,k)
            return y2 if v.ndim == 2 else y2.squeeze(-1)
        # Projectors (implicit)
        def P_apply(y: Tensor) -> Tensor:
            # y - AZ·E^{-1}·(Zᴴ y)
            Zy = Z.mH @ y
            t  = solve_E(Zy)
            return y - AZ @ t
        def Q_apply(y: Tensor) -> Tensor:
            # y - Z·E^{-1}·(Zᴴ A y)
            Ay = self._linop_matvec(Aop, y)
            ZAy = Z.mH @ Ay
            t   = solve_E(ZAy)
            return y - Z @ t
        # Deflated operator: x ↦ P·A·x
        class _PAop:
            def __init__(self, outer): self.outer = outer
            def matvec(self, x):
                Ax = self.outer._linop_matvec(Aop, x)
                return P_apply(Ax)
            # Only matvec is needed by PCG
        PA = _PAop(self)
        # RHS for P A x = P b. Q is the recovery-side projector; using Qb
        # here solves a different projected problem and breaks coarse correction.
        rhs = P_apply(b)
        # Solve PA x = rhs by PCG with the *base* preconditioner
        # (Flexible is fine; P doesn't change across iterations.)
        with self._spla_off(): # prevent recursion with the preconditioner
            with self._spla_timed("spla_pcg_ms"):
                x = self._pcg_solve(
                    rhs, A=None, matvec=PA.matvec, M_inv=self._spla_timed_precond(precond), n=n, x0=None,
                    rtol=rtol, atol=0.0, minit=3, maxit=maxit, track=track, verbose=verbose, flexible=flexible
                )
        if track:
            x_sol, (its, relres) = x
        else:
            x_sol = x; its = torch.tensor(-1); relres = torch.tensor(float("nan"))
        # Coarse correction: x ← x + Z·E^{-1}·Zᴴ(b-Ax)
        Ax   = self._linop_matvec(Aop, x_sol)
        corr = Z @ solve_E(Z.mH @ (b - Ax))
        x_sol = x_sol + corr
        return (x_sol, (its, relres)) if track else x_sol
    # endregion Two-level / deflation paths

    # -------------------------------------------------------------------------
    # region Linear-op and misc utilities
    # -------------------------------------------------------------------------
    def _spla_mk_matvec(self, A, matvec):
        if (A is None) and (matvec is None):
            raise ValueError("SPLA requires either explicit A or a matvec closure")
        return (lambda v: A.matmul(v[..., None]).squeeze(-1)) if (A is not None) else matvec

    def _precond_apply(self, M, v: Tensor) -> Tensor:
        if bool(getattr(M, "_spla_times_own_apply", False)):
            return self._precond_apply_raw(M, v)
        with self._spla_timed("spla_precond_apply_ms"):
            with self._spla_timed("spla_base_precond_apply_ms"):
                return self._precond_apply_raw(M, v)

    def _precond_apply_raw(self, M, v: Tensor) -> Tensor:
        if M is None:
            return v
        if hasattr(M, "matvec"):
            return M.matvec(v)
        if callable(M):
            return M(v)
        # Best-effort: identity
        return v

    def _linop_matvec(self, Aop, v: Tensor) -> Tensor:
        if hasattr(Aop, "matvec"):
            return Aop.matvec(v)
        # fallback: assume callable
        return Aop(v)

    def _linop_matmat(self, Aop, V: Tensor) -> Tensor:
        # Try matmat first
        if hasattr(Aop, "matmat"):
            return Aop.matmat(V)
        # Else column-wise matvec
        cols = []
        for j in range(V.shape[1]):
            cols.append(self._linop_matvec(Aop, V[:, j]))
        return torch.stack(cols, dim=1)
    # endregion Linear-op and misc utilities
