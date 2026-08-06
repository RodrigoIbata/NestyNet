# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import itertools
import math
import timeit
from typing import Optional, Tuple

# region imports
import torch

from nestynet.distributed.ops import DistributedJTJ
from nestynet.optimizer._protocols import materialize_dense
from nestynet.optimizer.gauss_newton_ops import (
    DampedJTJ,
    ScaledJTJ,
    SchurJTJ,
    SelectJTJ,
    ShiftedJTJ,
    SumJTJ,
    WeightedJTJ,
    _assemble_reduced_exact_correction_columns,
    _fetch_importance_weights,
    _fetch_target_sigma,
    _provider_robust_kind,
    _provider_robust_scale_mode,
    _provider_temperature_scale,
    _rho_and_weight,
)
from nestynet.utils.dtype_utils import safe_finfo
from nestynet.utils.timer import _Timer

from .types import MatVecFn, NestedOps, Precond, TrackedRT

Tensor = torch.Tensor

# Lazy C++ PCG solver resolution (avoid import-time compilation side effects).
_PCG_CPP_AVAILABLE: bool | None = None
_PCG_CPP = None


def _resolve_cpp_solver() -> tuple[bool, object | None]:
    global _PCG_CPP_AVAILABLE, _PCG_CPP
    if _PCG_CPP_AVAILABLE is not None:
        return _PCG_CPP_AVAILABLE, _PCG_CPP
    try:
        from .cpp_extensions import get_pcg_solver

        _PCG_CPP = get_pcg_solver()
        _PCG_CPP_AVAILABLE = _PCG_CPP is not None
    except Exception:
        _PCG_CPP_AVAILABLE = False
        _PCG_CPP = None
    return _PCG_CPP_AVAILABLE, _PCG_CPP


def _hermitian_inner(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Batched Hermitian inner products preserving complex cross terms."""
    return (left.conj() * right).sum(dim=-1, keepdim=True)


def _real_hermitian_inner(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Real scalar part of a Hermitian quadratic-form recurrence."""
    return _hermitian_inner(left, right).real
# endregion

class LinearAlgebraMixin:
    def _distributed_reduce_enabled(self) -> bool:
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

    def _linalg_checks_enabled(self) -> bool:
        if not bool(getattr(self, "linalg_invariant_checks_enable", True)):
            return False
        every = max(1, int(getattr(self, "linalg_invariant_check_every", 1)))
        it = int(getattr(self, "state", {}).get("iter", 0))
        return (it % every) == 0

    def _diag_invariants_ok(self, diag_A: torch.Tensor) -> bool:
        d = diag_A.detach()
        finite = bool(torch.isfinite(d).all().item())
        dmin = float(d.min().item()) if d.numel() else float("nan")
        dmed = float(d.median().item()) if d.numel() else float("nan")
        dmax = float(d.max().item()) if d.numel() else float("nan")
        floor = float(getattr(self, "linalg_diag_min_floor", 0.0))
        floor_ok = finite and math.isfinite(dmin) and (dmin >= floor)
        try:
            self.state["linalg_diag_min"] = dmin
            self.state["linalg_diag_med"] = dmed
            self.state["linalg_diag_max"] = dmax
            self.state["linalg_diag_nonfinite"] = int((~torch.isfinite(d)).sum().item()) if d.numel() else 0
            self.state["linalg_diag_floor_ok"] = bool(floor_ok)
            self.state["linalg_diag_floor"] = floor
        except Exception:
            pass
        return bool(floor_ok)

    def _symmetry_relerr_dense(self, A: torch.Tensor) -> float:
        if not self._linalg_checks_enabled():
            return float("nan")
        try:
            AH = A.mH if A.is_complex() else A.T
            num = torch.linalg.norm(A - AH)
            den = torch.linalg.norm(A).clamp_min(float(getattr(self, "tiny", 1e-12)))
            return float((num / den).item())
        except Exception:
            return float("nan")

    def _symmetry_relerr_matvec(self, matvec, *, n: int, device: torch.device, dtype: torch.dtype) -> float:
        if (not self._linalg_checks_enabled()) or (n <= 0) or (not callable(matvec)):
            return float("nan")
        # Each probe pair costs two full operator products, which in matfree
        # mode means two jvp+vjp passes over the batch — run the probes only
        # every N-th LM iteration unless strict invariants are requested.
        if not bool(getattr(self, "linalg_invariant_strict", False)):
            every_mv = max(1, int(getattr(self, "linalg_symmetry_matvec_check_every", 1)))
            it_now = int(getattr(self, "state", {}).get("iter", 0))
            if (it_now % every_mv) != 0:
                return float("nan")
        probes = max(1, int(getattr(self, "linalg_symmetry_probes", 2)))
        tiny = float(getattr(self, "tiny", 1e-12))
        errs: list[float] = []
        cuda_devices = []
        if hasattr(device, "type") and device.type == "cuda":
            idx = 0 if (getattr(device, "index", None) is None) else int(device.index)
            cuda_devices = [idx]
        try:
            with torch.random.fork_rng(devices=cuda_devices, enabled=True):
                seed = int(getattr(self, "state", {}).get("iter", 0)) + 1777
                torch.manual_seed(seed)
                if cuda_devices:
                    torch.cuda.manual_seed_all(seed)
                for _ in range(probes):
                    u = torch.randn(n, device=device, dtype=dtype)
                    v = torch.randn(n, device=device, dtype=dtype)
                    Au = matvec(u)
                    Av = matvec(v)
                    lhs = torch.vdot(u.reshape(-1), Av.reshape(-1))
                    rhs = torch.vdot(Au.reshape(-1), v.reshape(-1))
                    denom = float((lhs.abs() + rhs.abs()).clamp_min(tiny).item())
                    errs.append(float((lhs - rhs).abs().item()) / denom)
        except Exception:
            return float("nan")
        return max(errs) if errs else float("nan")

    def _strategy_quality_ok(self, *, relres: float, rtol: float, symmetry_relerr: float | None) -> bool:
        if not bool(getattr(self, "strategy_quality_gate_enable", True)):
            return True
        return self._strategy_quality_core_ok(relres=relres, rtol=rtol, symmetry_relerr=symmetry_relerr)

    def _strategy_quality_core_ok(self, *, relres: float, rtol: float, symmetry_relerr: float | None) -> bool:
        rel_gate = float(getattr(self, "strategy_quality_relres_factor", 10.0)) * max(float(rtol), 1e-12)
        rel_ok = math.isfinite(relres) and (relres <= rel_gate)
        sym_tol = float(getattr(self, "linalg_symmetry_rel_tol", 5e-3))
        if symmetry_relerr is None or not math.isfinite(float(symmetry_relerr)):
            sym_ok = True
        else:
            sym_ok = float(symmetry_relerr) <= sym_tol
        return bool(rel_ok and sym_ok)

    def _dense_direct_residual_ok(
        self,
        *,
        relres: float,
        A: torch.Tensor | None = None,
        rtol: float | None = None,
    ) -> bool:
        if not math.isfinite(relres):
            return False
        configured = getattr(self, "dense_direct_relres_tol", None)
        if configured is not None:
            gate = float(configured)
        elif A is not None:
            eps = float(safe_finfo(A.dtype).eps)
            gate = max(1000.0 * eps, 1e-12)
            if A.dtype in (torch.float32, torch.complex64):
                gate = max(gate, 1e-5)
        else:
            gate = 1e-8
        if rtol is not None:
            strategy_gate = float(getattr(self, "strategy_quality_relres_factor", 10.0)) * max(float(rtol), 1e-12)
            gate = min(gate, strategy_gate)
        return bool(relres <= gate)

    def _symmetry_relerr_dense_force(self, A: torch.Tensor) -> float:
        try:
            AH = A.mH if A.is_complex() else A.T
            num = torch.linalg.norm(A - AH)
            den = torch.linalg.norm(A).clamp_min(float(getattr(self, "tiny", 1e-12)))
            return float((num / den).item())
        except Exception:
            return float("nan")

    def _dense_damped_matrix(self, JTJ: torch.Tensor, lam: float, D_lm: torch.Tensor) -> torch.Tensor:
        A = JTJ.clone()
        A.diagonal().add_(lam * D_lm)
        return A

    def _dense_direct_relres(self, A: torch.Tensor, h: torch.Tensor, rhs: torch.Tensor) -> float:
        try:
            denom = rhs.norm().clamp_min(float(getattr(self, "tiny", 1e-12)))
            return float(((rhs - (A @ h)).norm() / denom).item())
        except Exception:
            return float("nan")

    def _dense_direct_prediction(
        self,
        JTJ: torch.Tensor,
        g_total: torch.Tensor,
        h: torch.Tensor,
    ) -> torch.Tensor | None:
        if not (
            getattr(self, "lambda_scheme", "marquardt") == "dennis_more"
            or bool(getattr(self, "use_rho_with_marquardt", False))
        ):
            return None
        JTJ_h = JTJ @ h
        return (
            -torch.vdot(g_total.reshape(-1), h.reshape(-1))
            - 0.5 * torch.vdot(h.reshape(-1), JTJ_h.reshape(-1))
        ).real

    def _record_dense_direct_meta(self, meta: dict) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        method = str(meta.get("method", "unknown"))
        cholesky_attempted = bool(meta.get("cholesky_attempted", False))
        cholesky_failed = bool(meta.get("cholesky_failed", False))
        cholesky_rejected = bool(meta.get("cholesky_rejected", False))
        state["lm_direct_method_last"] = method
        state["lm_direct_extra_ridge_last"] = float(meta.get("extra_ridge", 0.0) or 0.0)
        state["lm_direct_cholesky_relres_last"] = float(meta.get("cholesky_relres", float("nan")))
        state["lm_direct_fallback_relres_last"] = float(meta.get("fallback_relres", float("nan")))
        state["lm_direct_cholesky_rejected_last"] = bool(cholesky_rejected)

        if method == "direct_cholesky":
            state["direct_cholesky_success"] = int(state.get("direct_cholesky_success", 0)) + 1
        elif method == "ridge_cholesky":
            state["direct_cholesky_ridge_success"] = int(state.get("direct_cholesky_ridge_success", 0)) + 1
        elif method == "dense_solve" and cholesky_attempted:
            state["direct_cholesky_fallback_solve"] = int(state.get("direct_cholesky_fallback_solve", 0)) + 1

        if cholesky_failed or cholesky_rejected:
            state["direct_cholesky_fail"] = int(state.get("direct_cholesky_fail", 0)) + 1

    def _parameter_version_signature(self) -> tuple[int, ...]:
        try:
            return tuple(int(getattr(p, "_version", 0)) for p in self.params)
        except Exception:
            return ()

    def _evidence_damping_multiplier_full(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if not bool(getattr(self, "block_damping_enable", False)):
            return None

        ctrl = getattr(self, "gauge_controller", None)
        if ctrl is None:
            ctrl = getattr(self, "evidence_controller", None)
        if ctrl is None:
            return None

        total = int(getattr(self, "total_parameters", 0) or 0)
        if total <= 0:
            return None

        try:
            active_sig = tuple(ctrl.block_damping_cache_signature())
        except Exception:
            try:
                active_sig = ("prior", tuple(int(v) for v in ctrl._active_prior_segments()))
            except Exception:
                active_sig = ("prior", ())
        cache_key = (
            self._parameter_version_signature(),
            int(getattr(ctrl.state, "accepted_steps", 0)),
            active_sig,
        )

        cached_key = self.state.get("_block_damping_cache_key", None)
        cached_val = self.state.get("_block_damping_multiplier_full", None)
        if cached_key == cache_key and torch.is_tensor(cached_val) and int(cached_val.numel()) == total:
            return cached_val.to(device=device, dtype=dtype)

        target = ctrl.parameterwise_damping_multiplier(total, device=device, dtype=torch.float64)
        if target is None:
            return None
        target = target.to(device=device, dtype=torch.float64).flatten()

        beta = float(getattr(self, "block_damping_ema", 1.0) or 1.0)
        beta = min(max(beta, 0.0), 1.0)
        prev = self.state.get("_block_damping_multiplier_full", None)
        if torch.is_tensor(prev) and int(prev.numel()) == total and beta < 1.0:
            prev64 = prev.to(device=device, dtype=torch.float64).clamp_min(float(getattr(self, "tiny", 1e-12)))
            tgt64 = target.clamp_min(float(getattr(self, "tiny", 1e-12)))
            mult = torch.exp((1.0 - beta) * torch.log(prev64) + beta * torch.log(tgt64))
        else:
            mult = target

        self.state["_block_damping_cache_key"] = cache_key
        self.state["_block_damping_multiplier_full"] = mult.detach().clone()
        self.state["_block_damping_multiplier_target"] = target.detach().clone()
        if int(mult.numel()) > 0:
            self.state["block_damping_min_last"] = float(mult.min().item())
            self.state["block_damping_mean_last"] = float(mult.mean().item())
            self.state["block_damping_max_last"] = float(mult.max().item())
            self.state["block_damping_active_fraction_last"] = float((mult > 1.0 + 1e-12).to(dtype=torch.float64).mean().item())
        return mult.to(device=device, dtype=dtype)

    def _lm_apply_damping_multiplier(self, D_lm: torch.Tensor, damping_multiplier: torch.Tensor | None) -> torch.Tensor:
        if damping_multiplier is None:
            return D_lm
        mult = torch.as_tensor(damping_multiplier, device=D_lm.device, dtype=D_lm.dtype).flatten()
        if int(mult.numel()) != int(D_lm.numel()):
            raise ValueError(
                f"damping multiplier has {int(mult.numel())} entries, expected {int(D_lm.numel())}"
            )
        return D_lm * mult.clamp_min(float(getattr(self, "tiny", 1e-12)))

    # -------------------------------------------------------------------------
    # region Linear algebra back-ends (PCG / dense / direct Cholesky)
    # -------------------------------------------------------------------------
    def _lm_linear_step(
        self,
        operators_nested: NestedOps,
        g_total: torch.Tensor,
        n: int,
        lam: float,
        *,
        x_prev: torch.Tensor | None = None,
        damping_multiplier: torch.Tensor | None = None,
        tiny: float = 1e-8,
        verbose: bool = False,
        verbose_chosen: bool = True,
        amap_union: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, int, torch.Tensor | None, Optional[torch.Tensor]]:
        """
        Solve one LM substep: (JᴴJ + λD) h = -g, where g=Jᴴr.

        with PCG (matrix-free), PCG with an explicit JᴴJ matrix, or a direct solve.

        Parameters
        ----------
        operators_nested : nested sequence of JTJOperator,  list[list[JTJOperator]]
            Operators whose sum defines JᴴJ.
        g_total : torch.Tensor
            Gradient vector of length n.
        n : int
            Number of parameters.
        lam : float
            LM damping parameter λ.
        x_prev : torch.Tensor, optional
            Previous solution for warm-start.
        tiny : float, default=1e-8
            Minimum diagonal clamp for stability.
        verbose : bool, default=False
            Print per-iteration info.
        verbose_chosen : bool, default=True
            Print chosen strategy after auto-benchmark.

        Returns
        -------
        h_keep : torch.Tensor
            Update in the *solved* space (length equals len(g_total)).
        its : int
            Number of inner solver iterations used.
        pred_reduction : torch.Tensor | None
            Predicted reduction (in reduced geometry when Schur is used).
        h_full_local : torch.Tensor | None
            If a single SchurJTJ is present, the recovered full local update
            (keep+elim) suitable for scattering with the existing analytic_map;
            otherwise None.
        """

        """
        Solve one LM substep
            (JᴴJ + λ D_lm) h = -g      with g := Jᴴr,
        using either a direct solve, explicit-matrix PCG, or matrix-free PCG. Handles
        optional column scaling, dense direct solves, equality constraints (range-space),
        and predicted reductions in the *unscaled* geometry.

        Parameters
        ----------
        operators_nested : nested sequence of JTJOperator
            Arbitrarily nested (lists/tuples) of operators whose sum defines JᴴJ. Wrappers
            like ``ShiftedJTJ``, ``WeightedJTJ``, ``ScaledJTJ``, ``SelectJTJ`` are peeled
            to detect a single ``SchurJTJ`` for full-step recovery when present.
        g_total : torch.Tensor
            Gradient vector of length ``n`` in the current parameterization (Jᴴr).
        n : int
            Number of active parameters to solve for.
        lam : float
            LM damping parameter λ.
        x_prev : torch.Tensor, optional
            Warm start for PCG or direct solve (scaled/reshaped as needed).
        tiny : float, default=1e-8
            Minimum diagonal clamp for stability when forming D_lm and tolerances.
        verbose : bool, default=False
            Print per-iteration info for the chosen strategy.
        verbose_chosen : bool, default=True
            If auto-benchmarking (``LM_strategy is None``), print the chosen path and crossover.

        Returns
        -------
        h_keep : torch.Tensor
            Update in the solved space (length equals ``len(g_total)``); unscaled before return.
        its : int
            Number of inner iterations (0 for direct solve or overdamped gradient shortcut).
        pred_reduction : torch.Tensor | None
            Predicted reduction computed in the unscaled geometry; None if disabled.
        h_full_local : torch.Tensor | None
            If exactly one ``SchurJTJ`` is present, the recovered *full* local update (keep+elim);
            otherwise None.

        Solver details
        --------------
        • Parameter scaling:
            With ``self.parameter_scaling=True``, define a diagonal S via robust 1/√diag(JᴴJ),
            solve in scaled coords (H' = S (JᴴJ) S, g' = S g), then unscale h before return.

        • Damping diagonal D_lm:
            Ones if parameter scaling is enabled; else a median-floored diag(JᴴJ).

        • Overdamped shortcut:
            If λ dominates the Gauss-Newton diagonal (ratio test against medians), take
            h ≈ - g / (λ D_lm) in scaled coords, unscale, compute Δφ̂, and return.

        • Direct solve:
            If a dense explicit matrix is available and feasible, build A = JᴴJ + λ D_lm.
            Optionally factor A with Cholesky, fall back to a standard dense solve when the
            Cholesky path fails quality checks, and only accept extra-ridged Cholesky when its
            residual is good against the original un-ridged system.

        • PCG (explicit vs matrix-free):
            - Explicit: build A and call PCG with the same preconditioner policy.
            - Matrix-free: supply a matvec closure for v ↦ (JᴴJ)v + λ D_lm v.

        Preconditioner M⁻¹:
            By default uses the diagonal of A (or block preconditioner if enabled).
            When ``spla_enable=True``, the preconditioner may be replaced/enhanced by SPLA:
            Tier-A/B Woodbury: (B + U Uᴴ)⁻¹ using cached B⁻¹ applies;
            Tier-C flexible variants when B⁻¹ is itself iterative.
            PCG stopping is based on a (preconditioned) residual tolerance and iteration budget
            consistent with the current damping level.

        • Equality constraints:
            When global equality constraints exist and ``n == total_parameters``, divert to a
            range-space solver specialized for constrained LM and return the constrained step.

        Diagnostics
        -----------
        - Stores the unscaled gradient snapshot ``self.state["last_g"]``.
        - Caches the scaled diagonal used by parameter scaling (``self._last_S_diag``).
        - Records iteration counts and may switch strategies (auto-benchmark) if PCG iteration
        counts exceed the crossover.

        Notes
        -----
        The predicted reduction is always computed in the unscaled geometry with JᴴJ (not A),
        matching classic LM ρ-tests and Dennis-Moré updates. If a single Schur is present,
        the recovered full local step is preferred downstream for scattering.
        """

        pred_reduction: Optional[torch.Tensor] = None
        h_full_local: Optional[torch.Tensor] = None
        t_linalg0 = timeit.default_timer() if getattr(self, "timing_profile_enable", False) else None

        def _ret(hv, itsv, predv, hfullv):
            if t_linalg0 is not None:
                self._timing_record("lm_linear_step", (timeit.default_timer() - t_linalg0) * 1e3)
            return hv, itsv, predv, hfullv

        if n == 0:
            return _ret(torch.zeros_like(g_total), 0, pred_reduction, h_full_local)
        if x_prev is not None and x_prev.numel() != n:
            x_prev = None

        def _flatten_ops(nested):
            """Yield *only* JTJOperator instances from an arbitrarily nested list/tuple."""
            for item in nested:
                if isinstance(item, (list, tuple)):
                    yield from _flatten_ops(item)          # recurse
                else:
                    yield item                             # assume JTJOperator

        def _unwrap_base(op):
            """Peel common wrappers until the base operator."""
            from_types = (ShiftedJTJ, WeightedJTJ, ScaledJTJ, SelectJTJ)
            while isinstance(op, from_types):
                op = op.inner
            return op

        def _find_single_schur(ops):
            """Return the single SchurJTJ instance if present (else None)."""
            schurs = []
            for op in ops:
                base = _unwrap_base(op)
                if isinstance(base, SchurJTJ):
                    schurs.append(base)
            # Deduplicate by identity just in case
            uniq = []
            seen = set()
            for s in schurs:
                if id(s) not in seen:
                    uniq.append(s); seen.add(id(s))
            if len(uniq) == 1:
                return uniq[0]
            return None

        def _predicted_reduction(g, JTJ_h, h):
            """
            g        = Jᴴr
            JTJ_h    = (JᴴJ) h
            returns  m(0) - m(h)
            """
            return (
                -torch.vdot(g.reshape(-1), h.reshape(-1))
                - 0.5 * torch.vdot(h.reshape(-1), JTJ_h.reshape(-1))
            ).real

        # Flatten and fuse the operators into a single SumJTJ
        ops_flat = list(_flatten_ops(operators_nested))
        Aop_unscaled = SumJTJ(ops_flat)                        # Σ op_i   (Gauss-Newton)
        if self._distributed_reduce_enabled():
            Aop_unscaled = DistributedJTJ(Aop_unscaled)        # wrap for parallel runs
        schur_base = _find_single_schur(ops_flat)              # None or the unique SchurJTJ
        # Stash the *unscaled* operator(s) for ρ/prediction in accept/backtrack
        try:
            # NOTE:
            # Keep the unscaled operator snapshots in state only.
            # `_A_ops_global` is owned by block assembly (global geometry across unions)
            # and must not be overwritten by this local solve entry point.
            self.state["_A_ops_unscaled"] = ops_flat
            # New: also keep the fused SumJTJ so downstream code can do a single matvec
            self.state["_Aop_unscaled_sum"] = Aop_unscaled
        except Exception:
            pass

        # Cache baseline gradient in the *unscaled* parameterization.
        # This is done BEFORE any optional column scaling of g_total below.
        try:
            g_for_pred = g_total.detach().clone()
        except Exception:
            g_for_pred = g_total.clone()
        # Keep an unscaled copy of the gradient for downstream diagnostics and predictions.
        self.state["last_g"] = g_for_pred.clone()
        self.state["spla_direct_nmax_used"] = False

        # Define the scaling matrix S and create the scaled operator  H' = S * H * S
        if self.parameter_scaling:
            # Robust column-scaling S from the *unscaled* diag(H); clamp to avoid extremes.
            diag_JTJ_unscaled = Aop_unscaled.diag().clamp_min(tiny)
            self.state["diag_JTJ_unscaled"] = diag_JTJ_unscaled.detach().clone()
            S_nom  = diag_JTJ_unscaled.rsqrt()   # 1/sqrt(diag(H))
            q05, q95 = torch.quantile(
                S_nom,
                torch.tensor([0.05, 0.95], dtype=S_nom.dtype, device=S_nom.device)
            )
            S_diag = S_nom.clamp(q05, q95)
            Aop = ScaledJTJ(Aop_unscaled, S=S_diag)
            g_total = S_diag * g_total
            # stash primed quantities for accept/backtrack ---
            # Keep the gradient in the *solved* geometry (primed) for JTJ-free prediction:
            #     (H' + λ D') h' = -g',  pred = 0.5 * (λ h'^T D' h' - g'^T h')
            self.state["_last_g_scaled"] = g_total.detach().clone()
            self.state["_last_S_diag"]   = S_diag.detach().clone()
            if x_prev is not None:
                x_prev = x_prev / S_diag
        else:
            Aop = Aop_unscaled
            S_diag = None

        self._last_S_diag = S_diag if self.parameter_scaling else None

        diag_JTJ = Aop.diag() # i.e. diag(H) or diag(H') = S·H·S
        have_dense = Aop.has_dense

        if self.parameter_scaling:
            # In scaled coords (A' = S H S + λ D'):
            #  * Dennis-Moré: D' = S I S = S^2
            #  * Marquardt  : D' = S diag(H) S   (exact even if S is clipped)
            scheme = str(getattr(self, "lambda_scheme", "marquardt"))
            if scheme == "dennis_more":
                D_lm = S_diag.square()
            else:
                D_lm = S_diag.square() * diag_JTJ_unscaled
        else:
            scale_D = diag_JTJ.clamp_min(tiny).median()
            D_lm    = diag_JTJ.clamp_min(scale_D)

        D_lm = self._lm_apply_damping_multiplier(D_lm, damping_multiplier)

        diag_A  = diag_JTJ + lam * D_lm
        try:
            self.state["_spla_diag_base"] = diag_A.detach()
            # cache the actual damping diagonal *in the solved geometry*
            self.state["_diag_Dlm"] = D_lm.detach().clone()
            if damping_multiplier is not None:
                self.state["_diag_Dlm_structural"] = torch.as_tensor(
                    damping_multiplier,
                    device=D_lm.device,
                    dtype=D_lm.dtype,
                ).detach().clone()
            else:
                self.state.pop("_diag_Dlm_structural", None)
        except Exception:
            pass

        diag_ok = self._diag_invariants_ok(diag_A)
        if (not diag_ok) and bool(getattr(self, "linalg_invariant_strict", False)):
            dmin = float(self.state.get("linalg_diag_min", float("nan")))
            floor = float(self.state.get("linalg_diag_floor", float("nan")))
            raise RuntimeError(
                f"Linear-system invariant failed: diag(A) below floor (min={dmin:.3e}, floor={floor:.3e})."
            )
        rtol_quality = max(1e-6, min(0.1, lam / (lam + 1)))

        # Provide sane caches even if scaling is disabled ---
        # When parameter/column scaling was not used, primed==unprimed.
        if "_last_g_scaled" not in self.state:
            self.state["_last_g_scaled"] = g_total.detach().clone()
        if "_last_S_diag" not in self.state:
            self.state["_last_S_diag"] = torch.ones_like(g_total)
        if "_diag_Dlm" not in self.state and 'D_lm' in locals():
            self.state["_diag_Dlm"] = D_lm.detach().clone()

        # Equality constraints (global): divert to range-space solver
        if self.constraints.has_eq() and (n == int(self.total_parameters)):
            h, its_eq, pred_reduction = self._lm_linear_step_eq_range_space(
                Aop_unscaled=Aop_unscaled,
                Aop_scaled=Aop,                # may be ScaledJTJ(Aop_unscaled,S)
                g_scaled=g_total,              # scaled iff parameter_scaling
                lam=lam,
                D_lm=D_lm,
                S_diag=S_diag,                 # None if not scaling
                x_prev=x_prev,
                tiny=tiny,
                have_dense=have_dense,
            )
            self.state["lm_strategy_last"] = "range_space"
            self.state["lm_strategy_quality_ok"] = True
            self.state["lm_strategy_relres_last"] = float("nan")
            return _ret(h, its_eq, pred_reduction, None)

        # Estimate how dominant λ is relative to the Gauss-Newton diagonal and optionally switch to a cheap gradient step.
        try:
            med_J = float(diag_JTJ.median().clamp_min(self.tiny))
        except Exception:
            med_J = 0.0
        try:
            med_D = float(D_lm.median().clamp_min(self.tiny))
        except Exception:
            med_D = 0.0

        lam_over_medJ = None
        if med_J > 0.0 and math.isfinite(med_J):
            lam_over_medJ = (lam * med_D) / med_J if (med_D > 0.0 and math.isfinite(med_D)) else None
        try:
            self.state["lam_over_medJ_alg"] = lam_over_medJ
        except Exception:
            pass

        if (self.enable_overdamped_grad_step and
            lam_over_medJ is not None and lam_over_medJ > self.overdamped_grad_ratio):
            denom = (lam * D_lm).clamp_min(self.tiny)
            h_scaled = -g_total / denom
            h = h_scaled if S_diag is None else S_diag * h_scaled
            pred_reduction = _predicted_reduction(g_for_pred, Aop_unscaled.matvec(h), h)
            if torch.isfinite(pred_reduction).item():
                pred_reduction = pred_reduction.clamp_min(self.vtiny)
            else:
                pred_reduction = None
            hits = 1 + int(self.state.get('overdamped_grad_hits', 0))
            self.state['overdamped_grad_hits'] = hits
            self.state["lm_strategy_last"] = "overdamped_grad"
            self.state["lm_strategy_quality_ok"] = True
            self.state["lm_strategy_relres_last"] = float("nan")
            # Only print the first time to avoid spam
            if self.verbose and hits == 1:
                self.logger.info(f"[LM] λ/medJ≈{lam_over_medJ:.2e} - started using overdamped gradient shortcut.")
            # recover full local step if a single Schur is present
            if schur_base is not None:
                try:
                    h_full_local = schur_base.recover_full_step(h)  # uses bound RHS
                except Exception:
                    h_full_local = None
            return _ret(h, 0, pred_reduction, h_full_local)

        if self.LM_strategy == "direct_solve":
            if have_dense:
                # Build dense operators first. In direct mode this keeps subspace/predictor
                # probes off the matrix-free matvec path (which would trigger provider jvp/vjp).
                JTJ = materialize_dense(Aop)
                if JTJ is None:
                    raise RuntimeError("direct_solve expected dense JTJ, but Aop.dense() returned None.")
                JTJ_unscaled = JTJ if S_diag is None else materialize_dense(Aop_unscaled)

                class _DenseLinOp:
                    __slots__ = ("M",)
                    def __init__(self, M):
                        self.M = M
                    def matvec(self, v):
                        return self.M @ v
                    def matmat(self, V):
                        return self.M @ V

                Aop_scaled_dense = _DenseLinOp(JTJ)
                Aop_unscaled_probe = _DenseLinOp(JTJ_unscaled) if JTJ_unscaled is not None else Aop_unscaled

                # Try local-subspace solve first if enabled
                sub_try = self._try_local_subspace_solve(
                    Aop_unscaled=Aop_unscaled_probe, Aop_scaled=Aop_scaled_dense,
                    g_scaled=g_total, g_unscaled=g_for_pred,
                    S_diag=S_diag, D_lm=D_lm, lam=lam, schur_base=schur_base,
                    amap_union=amap_union,
                )
                if sub_try is not None:
                    return _ret(*sub_try)

                # Try direct-predictor solve if enabled
                pred_try = self._try_direct_predictor(
                    Aop_unscaled=Aop_unscaled_probe, Aop_scaled=Aop_scaled_dense,
                    g_scaled=g_total, g_unscaled=g_for_pred,
                    S_diag=S_diag, D_lm=D_lm, lam=lam,
                    diag_A=(diag_JTJ + lam*D_lm),
                    schur_base=schur_base,
                    amap_union=amap_union,
                )
                if pred_try is not None:
                    return _ret(*pred_try)  # pred_try is tuple (h, 0, pred, h_full_local)

                A = self._dense_damped_matrix(JTJ, lam, D_lm)
                sym_relerr = self._symmetry_relerr_dense(A)
                if bool(getattr(self, "linalg_invariant_strict", False)) and math.isfinite(sym_relerr):
                    if sym_relerr > float(getattr(self, "linalg_symmetry_rel_tol", 5e-3)):
                        raise RuntimeError(
                            f"Linear-system invariant failed: symmetry relerr={sym_relerr:.3e} "
                            f"> tol={float(getattr(self, 'linalg_symmetry_rel_tol', 5e-3)):.3e}."
                        )

                h, its, pred_reduction, direct_meta = self._dense_direct_solve(
                    JTJ,
                    g_total,
                    lam,
                    D_lm=D_lm,
                    A=A,
                    rtol=rtol_quality,
                    symmetry_relerr=sym_relerr,
                    allow_cholesky=bool(getattr(self, "direct_cholesky", True)),
                    tiny=tiny,
                )
                self._record_dense_direct_meta(direct_meta)
                relres_direct = float(direct_meta.get("relres", float("nan")))
                sym_relerr = float(direct_meta.get("symmetry_relerr", sym_relerr))
                quality_ok = self._strategy_quality_ok(
                    relres=relres_direct, rtol=rtol_quality, symmetry_relerr=sym_relerr
                )
                self.state["lm_symmetry_relerr_last"] = sym_relerr
                self.state["lm_strategy_last"] = "direct_solve"
                self.state["lm_strategy_quality_ok"] = bool(quality_ok)
                self.state["lm_strategy_relres_last"] = relres_direct
                if bool(getattr(self, "linalg_invariant_strict", False)):
                    strict_quality_ok = self._strategy_quality_core_ok(
                        relres=relres_direct, rtol=rtol_quality, symmetry_relerr=sym_relerr
                    )
                    finite_h = bool(torch.isfinite(h).all().item())
                    if (not strict_quality_ok) or (not finite_h):
                        raise RuntimeError(
                            f"Linear-system invariant failed: direct solve quality bad "
                            f"(relres={relres_direct:.3e}, symmetry relerr={sym_relerr:.3e}, "
                            f"finite_step={finite_h})."
                        )
                # Unscale h before computing prediction in unscaled geometry
                if S_diag is not None: h = S_diag * h
                if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                    JTJ_h = (JTJ_unscaled @ h) if JTJ_unscaled is not None else Aop_unscaled.matvec(h)
                    pred_reduction = _predicted_reduction(g_for_pred, JTJ_h, h)
                self._last_pcg_its = 0
                if schur_base is not None:
                    try:
                        h_full_local = schur_base.recover_full_step(h)
                    except Exception:
                        h_full_local = None
                return _ret(h, 0, pred_reduction, h_full_local)
            else:
                raise RuntimeError(
                    "Direct solve requires an explicit J^H J matrix. Set LM_strategy!='direct_solve' or ensure operators expose .dense().")

        # Prepare pre-conditioner and solve
        M_inv = 1.0 / diag_A
        rtol  = rtol_quality
        eps   = safe_finfo(g_total.dtype).eps
        atol  = eps*max(1.0, torch.linalg.norm(-g_total))
        maxit = 4*n

        if (self.enable_block_precond and self.precond_when!="never"
            and n==int(self.total_parameters) and not self.constraints.has_eq()):
            Minv_blk = self._try_block_precond(S_diag=S_diag, lam=lam, D_lm=D_lm, diag_A=diag_A, n=n)
            if Minv_blk is not None: M_inv = Minv_blk

        # region pick LM strategy once on first call
        if self.LM_strategy is None:
            def _can_build_explicit(n, dtype, device, mem_frac_free=0.25, n_hard_max=15000):
                self.logger.debug(f"[auto-LM] Testing explicit matrix build for n={n}...")
                if n > n_hard_max:
                    return False                              # don't even bother to try.
                if not have_dense:
                    self.logger.debug("[auto-LM] No explicit matrix available.")
                    return False                              # no Hessian matrix available
                itemsize = torch.empty((), dtype=dtype).element_size()
                bytes_needed = n * n * itemsize
                if device.type == 'cuda':
                    free, _ = torch.cuda.mem_get_info(device.index)
                else:                     # CPU
                    try:
                        import psutil
                        free = psutil.virtual_memory().available
                    except Exception:
                        # If psutil is unavailable, fall back conservatively.
                        return False
                return bytes_needed < mem_frac_free * free

            can_explicit = _can_build_explicit(n, g_total.dtype, g_total.device)
            self.logger.debug(f"[auto-LM] Explicit matrix build: {can_explicit} (n={n})")
            if not can_explicit:
                self.LM_strategy = "matfree"          # nothing to test
                self.logger.debug(f"[auto-LM] Explicit matrix too large, so using {self.LM_strategy.upper()} PCG")
                self.n_its_strategy_switch = None
            else:
                # -------- run a *single* benchmark CG solve each path -----
                atol = 0.0 ; rtol = 1e-6 # set small values for the test
                # direct solve
                direct_error = None
                direct_meta = {"method": "failed", "relres": float("inf"), "quality_ok": False}
                h_direct = torch.zeros_like(g_total)
                pred_reduction_direct = None
                its_direct = 0
                with _Timer(g_total.device) as t_direct:
                    try:
                        JTJ = materialize_dense(Aop)
                        A = self._dense_damped_matrix(JTJ, lam, D_lm)
                        h_direct, its_direct, pred_reduction_direct, direct_meta = self._dense_direct_solve(
                            JTJ,
                            g_total,
                            lam,
                            D_lm=D_lm,
                            A=A,
                            rtol=rtol,
                            symmetry_relerr=None,
                            allow_cholesky=bool(getattr(self, "direct_cholesky", True)),
                            tiny=tiny,
                        )
                    except RuntimeError as exc:
                        direct_error = str(exc)
                self._t_direct = t_direct.ms
                rhs = -g_total
                if direct_error is None:
                    relres_direct = self._dense_direct_relres(A, h_direct, rhs)
                    sym_direct = float(direct_meta.get("symmetry_relerr", self._symmetry_relerr_dense(A)))
                    quality_direct = self._strategy_quality_ok(
                        relres=relres_direct, rtol=rtol, symmetry_relerr=sym_direct
                    )
                    direct_meta["relres"] = relres_direct
                    direct_meta["quality_ok"] = bool(quality_direct)
                else:
                    relres_direct = float("inf")
                    sym_direct = float("nan")
                    quality_direct = False

                # explicit
                with _Timer(g_total.device) as t_build:
                    JTJ = materialize_dense(Aop)
                    A = self._dense_damped_matrix(JTJ, lam, D_lm)
                self._t_build_H = t_build.ms
                with _Timer(g_total.device) as t:
                    h_expl, (its_expl, _)   = self._pcg(-g_total, A=A,    matvec=None,   M_inv=M_inv, n=None, x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
                    pred_reduction_expl = None
                    if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                        pred_reduction_expl = _predicted_reduction(g_total, JTJ@h_expl, h_expl)
                its_expl_i = int(its_expl.item()) if hasattr(its_expl, "item") else int(its_expl)
                self._t_mv_explicit = t.ms/(its_expl_i+1e-9)
                relres_expl = float(((rhs - (A @ h_expl)).norm() / rhs.norm().clamp_min(self.tiny)).item())
                sym_expl = sym_direct if math.isfinite(float(sym_direct)) else self._symmetry_relerr_dense(A)
                quality_expl = self._strategy_quality_ok(
                    relres=relres_expl, rtol=rtol, symmetry_relerr=sym_expl
                )

                # matrix-free — benchmark the SAME path production will use:
                # if spla_enable=None would auto-enable SPLA once the
                # strategy resolves to "matfree", enable it for this leg too,
                # otherwise the chooser times bare-Jacobi PCG and is biased
                # against matfree.
                damped_bench = DampedJTJ(Aop, lam, D_lm)
                spla_was = getattr(self, "spla_enable", False)
                if spla_was is None:
                    self.spla_enable = True
                try:
                    with _Timer(g_total.device) as t:
                        h_mfree, (its_mfree, _) = self._pcg(-g_total, A=None, matvec=damped_bench, M_inv=M_inv, n=n,    x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
                        pred_reduction_mfree = None
                        if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                            JTJ_h = Aop.matvec(h_mfree)
                            pred_reduction_mfree = _predicted_reduction(g_total, JTJ_h, h_mfree)
                finally:
                    self.spla_enable = spla_was
                its_mfree_i = int(its_mfree.item()) if hasattr(its_mfree, "item") else int(its_mfree)
                # Per-product time from the actual products applied (SPLA setup
                # probes and one-shot candidates included), not just PCG its —
                # with SPLA the iteration count alone can be zero.
                n_products_bench = max(int(damped_bench.n_products), 1)
                self._t_mv_free = t.ms/(n_products_bench+1e-9)
                relres_mfree = float(((rhs - damped_bench(h_mfree)).norm() / rhs.norm().clamp_min(self.tiny)).item())
                sym_mfree = self._symmetry_relerr_matvec(
                    damped_bench, n=n, device=g_total.device, dtype=g_total.dtype
                )
                # If SPLA handled the leg it solved to its own looser, λ-aware
                # tolerance — judge it against that, as in the production
                # matfree branch, or the chooser disqualifies matfree.
                solver_mfree = str((self.state.get("pcg_info") or {}).get("solver", ""))
                rtol_mfree_gate = float(self.state.get("pcg_rtol_alg", rtol)) if solver_mfree == "spla" else rtol
                quality_mfree = self._strategy_quality_ok(
                    relres=relres_mfree, rtol=rtol_mfree_gate, symmetry_relerr=sym_mfree
                )

                n_its_typical = max(its_expl_i, its_mfree_i, 100) # assume 100 iterations to be typical

                # pick winner
                time_direct =                   self._t_direct
                time_mfree  =                   self._t_mv_free     * n_its_typical
                time_expl   = self._t_build_H + self._t_mv_explicit * n_its_typical
                times = {
                    "direct_solve": (time_direct if direct_error is None else float("inf")),
                    "explicit":     time_expl,
                    "matfree":      time_mfree
                }
                qualities = {
                    "direct_solve": bool(quality_direct),
                    "explicit": bool(quality_expl),
                    "matfree": bool(quality_mfree),
                }
                times_eligible = (
                    {k: v for k, v in times.items() if qualities.get(k, False)}
                    if bool(getattr(self, "strategy_quality_gate_enable", True))
                    else dict(times)
                )
                if not times_eligible:
                    # Deterministic fail-safe: direct solve is best quality anchor.
                    if direct_error is None:
                        times_eligible = {"direct_solve": time_direct}
                    else:
                        times_eligible = {k: v for k, v in times.items() if math.isfinite(float(v))}
                        if not times_eligible:
                            times_eligible = {"matfree": time_mfree}
                self.LM_strategy = min(times_eligible, key=times_eligible.get)

                if self.LM_strategy == "direct_solve":
                    h_chosen, its_chosen = h_direct, its_direct
                    relres_chosen = relres_direct
                    sym_chosen = sym_direct
                    self._record_dense_direct_meta(direct_meta)
                    self.n_its_strategy_switch = None
                elif self.LM_strategy == "explicit":
                    h_chosen, its_chosen = h_expl, its_expl_i
                    relres_chosen = relres_expl
                    sym_chosen = sym_expl
                    self.n_its_strategy_switch = (
                        int((time_direct - self._t_build_H) / self._t_mv_explicit) + 1
                        if direct_error is None and self._t_mv_explicit > 0 else None
                    )
                else:
                    h_chosen, its_chosen = h_mfree, its_mfree_i
                    relres_chosen = relres_mfree
                    sym_chosen = sym_mfree
                    self.n_its_strategy_switch = (
                        int(time_direct / self._t_mv_free) + 1
                        if direct_error is None and self._t_mv_free > 0 else None
                    )

                self.state["lm_strategy_quality_auto"] = {
                    "direct_solve": {
                        "relres": float(relres_direct),
                        "symmetry_relerr": float(sym_direct),
                        "ok": bool(quality_direct),
                        "method": str(direct_meta.get("method", "failed")),
                    },
                    "explicit": {"relres": float(relres_expl), "symmetry_relerr": float(sym_expl), "ok": bool(quality_expl)},
                    "matfree": {"relres": float(relres_mfree), "symmetry_relerr": float(sym_mfree), "ok": bool(quality_mfree)},
                }
                self.state["lm_symmetry_relerr_last"] = float(sym_chosen)
                self.state["lm_strategy_last"] = str(self.LM_strategy)
                self.state["lm_strategy_quality_ok"] = bool(qualities.get(self.LM_strategy, True))
                self.state["lm_strategy_relres_last"] = float(relres_chosen)
                if bool(getattr(self, "linalg_invariant_strict", False)):
                    chosen_quality = self._strategy_quality_core_ok(
                        relres=float(relres_chosen), rtol=rtol, symmetry_relerr=sym_chosen
                    )
                    finite_chosen = bool(torch.isfinite(h_chosen).all().item())
                    if (not chosen_quality) or (not finite_chosen):
                        raise RuntimeError(
                            f"Linear-system invariant failed in auto strategy: "
                            f"strategy={self.LM_strategy}, relres={float(relres_chosen):.3e}, "
                            f"symmetry relerr={float(sym_chosen):.3e}, finite_step={finite_chosen}."
                        )

                if verbose_chosen:
                    self.logger.debug(
                        f"[auto-LM] direct {time_direct:.1f} ms (rel={relres_direct:.2e}, sym={sym_direct:.2e}) | "
                        f"explicit {time_expl:.1f} ms {its_expl_i} (rel={relres_expl:.2e}, sym={sym_expl:.2e}) | "
                        f"mat-free {time_mfree:.1f} ms {its_mfree_i} (rel={relres_mfree:.2e}, sym={sym_mfree:.2e}); "
                        f"using {self.LM_strategy.upper()}"
                    )
                    if self.n_its_strategy_switch is not None:
                        self.logger.debug(f"[auto-LM] At {self.n_its_strategy_switch} iterations direct solve will be faster.")

                if S_diag is not None: h_chosen = S_diag * h_chosen
                pred_reduction = None
                if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                    pred_reduction = _predicted_reduction(g_for_pred, Aop_unscaled.matvec(h_chosen), h_chosen)
                self._last_pcg_its = int(its_chosen)
                h_full_local = None
                if schur_base is not None:
                    try:
                        h_full_local = schur_base.recover_full_step(h_chosen)
                    except Exception:
                        h_full_local = None
                return _ret(h_chosen, its_chosen, pred_reduction, h_full_local)   # first call done
        # endregion

        if self.LM_strategy == "explicit" and have_dense:
            JTJ = materialize_dense(Aop)
            A = self._dense_damped_matrix(JTJ, lam, D_lm)
            h, (its, res) = self._pcg(-g_total, A=A, matvec=None, M_inv=M_inv, n=None, x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
            relres_now = float((( -g_total - (A @ h)).norm() / g_total.norm().clamp_min(self.tiny)).item())
            sym_now = self._symmetry_relerr_dense(A)
            quality_now = self._strategy_quality_ok(relres=relres_now, rtol=rtol, symmetry_relerr=sym_now)
            self.state["lm_symmetry_relerr_last"] = float(sym_now)
            self.state["lm_strategy_last"] = "explicit"
            self.state["lm_strategy_relres_last"] = float(relres_now)
            self.state["lm_strategy_quality_ok"] = bool(quality_now)
            self.state["lm_strategy_rtol_gate_last"] = float(rtol)
            if bool(getattr(self, "linalg_invariant_strict", False)):
                strict_quality_now = self._strategy_quality_core_ok(
                    relres=relres_now, rtol=rtol, symmetry_relerr=sym_now
                )
                finite_h = bool(torch.isfinite(h).all().item())
                if (not strict_quality_now) or (not finite_h):
                    raise RuntimeError(
                        f"Linear-system invariant failed in explicit PCG: "
                        f"relres={relres_now:.3e}, symmetry relerr={sym_now:.3e}, finite_step={finite_h}."
                    )
            if S_diag is not None: h = S_diag * h
            if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                pred_reduction = _predicted_reduction(g_for_pred, Aop_unscaled.matvec(h), h)
            if verbose: self.logger.debug(f"[Info] Explicit Matrix PCG done: its={its}, final_res_norm={res:.2e}")
        else: # -------- matrix-free PCG -----------------------------------------
            spla_flag = getattr(self, "spla_enable", False)
            if spla_flag is None:
                spla_flag = (str(getattr(self, "LM_strategy", "") or "") == "matfree")
            spla_direct_nmax = max(0, int(getattr(self, "spla_direct_nmax", 0) or 0))
            if bool(spla_flag) and spla_direct_nmax > 0 and int(n) <= spla_direct_nmax and have_dense:
                JTJ = materialize_dense(Aop)
                if JTJ is not None:
                    A = self._dense_damped_matrix(JTJ, lam, D_lm)
                    sym_relerr = self._symmetry_relerr_dense(A)
                    h, its, pred_reduction, direct_meta = self._dense_direct_solve(
                        JTJ,
                        g_total,
                        lam,
                        D_lm=D_lm,
                        A=A,
                        rtol=rtol_quality,
                        symmetry_relerr=sym_relerr,
                        allow_cholesky=bool(getattr(self, "direct_cholesky", True)),
                        tiny=tiny,
                    )
                    self._record_dense_direct_meta(direct_meta)
                    relres_direct = float(direct_meta.get("relres", float("nan")))
                    sym_relerr = float(direct_meta.get("symmetry_relerr", sym_relerr))
                    quality_ok = self._strategy_quality_ok(
                        relres=relres_direct,
                        rtol=rtol_quality,
                        symmetry_relerr=sym_relerr,
                    )
                    self.state["spla_direct_nmax_used"] = True
                    self.state["spla_direct_nmax"] = int(spla_direct_nmax)
                    self.state["spla_branch"] = "direct_factorization"
                    self.state["spla_route_label"] = "direct_factorization"
                    self.state["spla_route_certified"] = bool(quality_ok)
                    self.state["spla_route_reason"] = "direct_nmax_gate"
                    self.state["spla_spectral_status"] = "none"
                    self.state["spla_route_status"] = "direct"
                    self.state["spla_solve_status"] = (
                        "final_residual_certified" if bool(quality_ok) else "final_residual_failed"
                    )
                    self.state["spla_linear_status"] = (
                        "residual_certified" if bool(quality_ok) else "residual_failed"
                    )
                    self.state["spla_step_status"] = "not_evaluated"
                    self.state["spla_direct_factorization_used"] = True
                    self.state["spla_direct_factorization_eligible"] = True
                    self.state["spla_direct_factorization_n"] = int(n)
                    self.state["spla_direct_factorization_reason"] = "direct_nmax_gate"
                    self.state["spla_final_relative_residual_norm"] = float(relres_direct)
                    self.state["spla_final_residual_certified"] = bool(quality_ok)
                    self.state["spla_final_residual_route"] = "direct_factorization"
                    self.state["spla_final_requested_rtol"] = float(rtol_quality)
                    self.state["spla_final_internal_rtol_eff"] = float(rtol_quality)
                    self.state["spla_final_pass_requested_tolerance"] = bool(quality_ok)
                    self.state["spla_final_pass_internal_tolerance"] = bool(quality_ok)
                    debt_fn = getattr(self, "_spla_residual_debt_value", None)
                    if callable(debt_fn):
                        self.state["spla_residual_debt_requested"] = float(debt_fn(relres_direct, rtol_quality))
                        self.state["spla_residual_debt_internal"] = float(debt_fn(relres_direct, rtol_quality))
                    else:
                        self.state["spla_residual_debt_requested"] = 0.0 if bool(quality_ok) else float("nan")
                        self.state["spla_residual_debt_internal"] = 0.0 if bool(quality_ok) else float("nan")
                    if bool(quality_ok):
                        self.state.pop("spla_final_residual_failure_reason", None)
                    else:
                        self.state["spla_final_residual_failure_reason"] = "residual_tolerance_not_met"
                    self.state["lm_symmetry_relerr_last"] = sym_relerr
                    self.state["lm_strategy_last"] = "spla_direct_nmax"
                    self.state["lm_strategy_quality_ok"] = bool(quality_ok)
                    self.state["lm_strategy_relres_last"] = relres_direct
                    self.state["lm_strategy_rtol_gate_last"] = float(rtol_quality)
                    if bool(getattr(self, "linalg_invariant_strict", False)):
                        strict_quality_ok = self._strategy_quality_core_ok(
                            relres=relres_direct,
                            rtol=rtol_quality,
                            symmetry_relerr=sym_relerr,
                        )
                        finite_h = bool(torch.isfinite(h).all().item())
                        if (not strict_quality_ok) or (not finite_h):
                            raise RuntimeError(
                                f"Linear-system invariant failed: SPLA direct_nmax quality bad "
                                f"(relres={relres_direct:.3e}, symmetry relerr={sym_relerr:.3e}, "
                                f"finite_step={finite_h})."
                            )
                    if S_diag is not None:
                        h = S_diag * h
                    if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                        JTJ_h = Aop_unscaled.matvec(h)
                        pred_reduction = _predicted_reduction(g_for_pred, JTJ_h, h)
                    self._last_pcg_its = 0
                    h_full_local = None
                    if schur_base is not None:
                        try:
                            h_full_local = schur_base.recover_full_step(h)
                        except Exception:
                            h_full_local = None
                    return _ret(h, its, pred_reduction, h_full_local)

            # The damped system as a first-class operator (matvec + matmat +
            # diag + product counter) instead of a closure, so SPLA/deflation
            # can batch products and we get HVP telemetry for free.
            # (previous closures:
            #   def matvec_noridge(v): return Aop.matvec(v)
            #   def matvec(v):         return matvec_noridge(v) + lam*D_lm*v )
            damped = DampedJTJ(Aop, lam, D_lm)
            h, (its, res) = self._pcg(-g_total, A=None, matvec=damped, M_inv=M_inv, n=n, x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
            # Reuse the relative residual already computed once inside _pcg
            # for this same solve instead of paying another full jvp+vjp
            # product.  (previously:
            #   relres_now = float(((-g_total - matvec(h)).norm() / ...).item()) )
            relres_now = float(getattr(self, "_last_pcg_relres", float("nan")))
            if not math.isfinite(relres_now):
                relres_now = float(((-g_total - damped(h)).norm() / g_total.norm().clamp_min(self.tiny)).item())
            sym_now = self._symmetry_relerr_matvec(damped, n=n, device=g_total.device, dtype=g_total.dtype)
            # When SPLA handled this solve it targeted its own (looser,
            # λ-aware) tolerance — judge solution quality against that, not
            # against the default rtol schedule, or late-stage matfree+SPLA
            # steps get flagged as poor and can trip the auto strategy switch.
            solver_used = str((self.state.get("pcg_info") or {}).get("solver", ""))
            rtol_gate = float(self.state.get("pcg_rtol_alg", rtol)) if solver_used == "spla" else rtol
            quality_now = self._strategy_quality_ok(relres=relres_now, rtol=rtol_gate, symmetry_relerr=sym_now)
            self.state["lm_symmetry_relerr_last"] = float(sym_now)
            self.state["lm_strategy_last"] = "matfree"
            self.state["lm_strategy_relres_last"] = float(relres_now)
            self.state["lm_strategy_quality_ok"] = bool(quality_now)
            self.state["lm_strategy_rtol_gate_last"] = float(rtol_gate)
            # Matfree HVP telemetry: total damped products this solve vs PCG
            # iterations; the difference is diagnostic/setup overhead.
            # `hvp_count` counts operator columns (algorithmic work); the
            # call counters expose how much of it ran in batched matmats.
            self.state["lm_matfree_hvp_count_last"] = int(damped.n_products)
            self.state["lm_matfree_operator_columns_last"] = int(damped.n_products)
            self.state["lm_matfree_matvec_calls_last"] = int(damped.n_matvec_calls)
            self.state["lm_matfree_matmat_calls_last"] = int(damped.n_matmat_calls)
            self.state["lm_matfree_matmat_columns_last"] = int(getattr(damped, "n_matmat_columns", 0))
            self.state["lm_matfree_matvec_ms_last"] = float(getattr(damped, "matvec_ms_total", 0.0))
            self.state["lm_matfree_matmat_ms_last"] = float(getattr(damped, "matmat_ms_total", 0.0))
            self.state["lm_matfree_operator_ms_last"] = (
                float(getattr(damped, "matvec_ms_total", 0.0))
                + float(getattr(damped, "matmat_ms_total", 0.0))
            )
            self.state["lm_matfree_matvec_ms_total"] = float(self.state.get("lm_matfree_matvec_ms_total", 0.0) or 0.0) + float(getattr(damped, "matvec_ms_total", 0.0))
            self.state["lm_matfree_matmat_ms_total"] = float(self.state.get("lm_matfree_matmat_ms_total", 0.0) or 0.0) + float(getattr(damped, "matmat_ms_total", 0.0))
            self.state["lm_matfree_operator_ms_total"] = float(self.state.get("lm_matfree_operator_ms_total", 0.0) or 0.0) + float(self.state["lm_matfree_operator_ms_last"])
            self.state["lm_matfree_pcg_iterations_last"] = int(its)
            self.state["lm_matfree_hvp_overhead_last"] = int(damped.n_products) - int(its)
            if bool(getattr(self, "linalg_invariant_strict", False)):
                strict_quality_now = self._strategy_quality_core_ok(
                    relres=relres_now, rtol=rtol_gate, symmetry_relerr=sym_now
                )
                finite_h = bool(torch.isfinite(h).all().item())
                if (not strict_quality_now) or (not finite_h):
                    raise RuntimeError(
                        f"Linear-system invariant failed in matfree PCG: "
                        f"relres={relres_now:.3e}, symmetry relerr={sym_now:.3e}, finite_step={finite_h}."
                    )
            if S_diag is not None: h = S_diag * h
            if self.lambda_scheme == "dennis_more" or self.use_rho_with_marquardt:
                pred_reduction = _predicted_reduction(g_for_pred, Aop_unscaled.matvec(h), h)
            if verbose: self.logger.debug(f"[Info] Matrix-Free     PCG done: its={its}, final_res_norm={res:.2e}")

        if self.n_its_strategy_switch is not None:
            relres_last = float(self.state.get("lm_strategy_relres_last", float("nan")))
            sym_last = float(self.state.get("lm_symmetry_relerr_last", float("nan")))
            rtol_gate_last = float(self.state.get("lm_strategy_rtol_gate_last", rtol))
            quality_ok = self._strategy_quality_ok(relres=relres_last, rtol=rtol_gate_last, symmetry_relerr=sym_last)
            if its > 2*self.n_its_strategy_switch and not quality_ok:
                self.logger.info(
                    f"[auto-LM] {self.LM_strategy.upper()} used {its} > 2*{self.n_its_strategy_switch} "
                    f"with poor quality (relres={relres_last:.2e}, sym={sym_last:.2e}); switching to DIRECT_SOLVE."
                )
                self.LM_strategy = "direct_solve"

        # if S_diag is not None: h = S_diag * h      # h already unscaled above
        self._last_pcg_its = int(its)
        if schur_base is not None:
            try:
                h_full_local = schur_base.recover_full_step(h)
            except Exception:
                h_full_local = None
        return _ret(h, its, pred_reduction, h_full_local)

    def _dense_damped_cholesky_solve(self, JTJ, g_total, lam, D_lm=None, *, A=None, tiny=1e-12):
        """Solve ``(JTJ + lam*diag(D_lm)) h = -g_total`` by factoring the damped matrix.

        This is the fast direct path that replaced the older whitening transform.
        It intentionally does not add ridge. Callers that need an emergency ridge
        fallback must gate that fallback by the residual against the original system.
        """
        if D_lm is None:
            D_lm = torch.ones_like(torch.diagonal(JTJ))
        if A is None:
            A = LinearAlgebraMixin._dense_damped_matrix(self, JTJ, lam, D_lm)

        try:
            L, info = torch.linalg.cholesky_ex(A)
        except RuntimeError as exc:
            raise RuntimeError("Damped Cholesky direct solve failed: factorization raised.") from exc
        if int(info.item()) != 0:
            raise RuntimeError(
                "Damped Cholesky direct solve failed: Cholesky factorization reported "
                f"info={int(info.item())}."
            )

        h = torch.cholesky_solve(-g_total.unsqueeze(-1), L).squeeze(-1)
        pred_reduction = LinearAlgebraMixin._dense_direct_prediction(self, JTJ, g_total, h)
        return h, 0, pred_reduction

    def _dense_extra_ridged_cholesky_fallback(
        self,
        A: torch.Tensor,
        rhs: torch.Tensor,
        *,
        rtol: float,
        symmetry_relerr: float | None,
        tiny: float | None = None,
        max_chol_tries: int = 8,
    ) -> tuple[torch.Tensor, float, float]:
        tiny_f = float(getattr(self, "tiny", 1e-12) if tiny is None else tiny)
        diag_A = torch.diagonal(A)
        diag_scale = 1.0
        try:
            diag_scale = float(diag_A.detach().abs().max().item()) if diag_A.numel() else 1.0
        except Exception:
            diag_scale = 1.0
        if not math.isfinite(diag_scale) or diag_scale <= 0.0:
            diag_scale = 1.0

        eps = float(safe_finfo(A.dtype).eps)
        ridge = max(tiny_f, eps * diag_scale)
        last_relres = float("nan")
        last_info = None
        for _ in range(max_chol_tries):
            A_ridge = A.clone()
            A_ridge.diagonal().add_(ridge)
            try:
                L, info = torch.linalg.cholesky_ex(A_ridge)
                info_i = int(info.item())
            except RuntimeError:
                L = None
                info_i = -1
            last_info = info_i
            if L is not None and info_i == 0:
                h = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
                last_relres = self._dense_direct_relres(A, h, rhs)
                if (
                    self._dense_direct_residual_ok(relres=last_relres, A=A, rtol=rtol)
                    and self._strategy_quality_ok(
                        relres=last_relres, rtol=rtol, symmetry_relerr=symmetry_relerr
                    )
                ):
                    return h, ridge, last_relres
            ridge *= 100.0

        raise RuntimeError(
            "Extra-ridged Cholesky fallback did not meet residual gate against the "
            f"original system (last_relres={last_relres:.3e}, last_info={last_info})."
        )

    def _dense_direct_solve(
        self,
        JTJ: torch.Tensor,
        g_total: torch.Tensor,
        lam: float,
        D_lm: torch.Tensor | None = None,
        *,
        A: torch.Tensor | None = None,
        rtol: float = 1e-6,
        symmetry_relerr: float | None = None,
        allow_cholesky: bool = True,
        tiny: float = 1e-12,
    ) -> tuple[torch.Tensor, int, torch.Tensor | None, dict]:
        if D_lm is None:
            D_lm = torch.ones_like(torch.diagonal(JTJ))
        if A is None:
            A = self._dense_damped_matrix(JTJ, lam, D_lm)

        rhs = -g_total
        meta = {
            "method": "unknown",
            "relres": float("nan"),
            "quality_ok": False,
            "extra_ridge": 0.0,
            "cholesky_attempted": bool(allow_cholesky),
            "cholesky_failed": False,
            "cholesky_rejected": False,
            "cholesky_relres": float("nan"),
            "fallback_relres": float("nan"),
            "symmetry_relerr": float("nan"),
        }

        if allow_cholesky:
            if symmetry_relerr is None or not math.isfinite(float(symmetry_relerr)):
                symmetry_relerr = self._symmetry_relerr_dense_force(A)
            meta["symmetry_relerr"] = float(symmetry_relerr)
            sym_tol = float(getattr(self, "linalg_symmetry_rel_tol", 5e-3))
            if math.isfinite(float(symmetry_relerr)) and float(symmetry_relerr) > sym_tol:
                meta["cholesky_rejected"] = True
                meta["cholesky_reject_reason"] = "symmetry"
                allow_cholesky = False

        if allow_cholesky:
            try:
                h_chol, its, pred_chol = self._dense_damped_cholesky_solve(
                    JTJ, g_total, lam, D_lm=D_lm, A=A, tiny=tiny
                )
                rel_chol = self._dense_direct_relres(A, h_chol, rhs)
                meta["cholesky_relres"] = rel_chol
                if (
                    self._dense_direct_residual_ok(relres=rel_chol, A=A, rtol=rtol)
                    and self._strategy_quality_ok(
                        relres=rel_chol, rtol=rtol, symmetry_relerr=symmetry_relerr
                    )
                ):
                    meta.update({"method": "direct_cholesky", "relres": rel_chol, "quality_ok": True})
                    return h_chol, its, pred_chol, meta
                meta["cholesky_rejected"] = True
            except RuntimeError as exc:
                meta["cholesky_failed"] = True
                meta["cholesky_error"] = str(exc)

        dense_candidate = None
        try:
            h_solve = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
            finite_h = bool(torch.isfinite(h_solve).all().item())
            if not finite_h:
                meta["dense_solve_nonfinite"] = True
                raise RuntimeError("Dense solve returned a non-finite step.")
            rel_solve = self._dense_direct_relres(A, h_solve, rhs)
            if not math.isfinite(float(rel_solve)):
                meta["dense_solve_nonfinite_relres"] = True
                raise RuntimeError("Dense solve returned a non-finite residual.")
            pred_solve = self._dense_direct_prediction(JTJ, g_total, h_solve)
            solve_quality = self._strategy_quality_ok(
                relres=rel_solve, rtol=rtol, symmetry_relerr=symmetry_relerr
            )
            dense_candidate = (h_solve, pred_solve, rel_solve, bool(solve_quality))
            meta["fallback_relres"] = rel_solve
            if solve_quality:
                meta.update({"method": "dense_solve", "relres": rel_solve, "quality_ok": True})
                return h_solve, 0, pred_solve, meta
        except RuntimeError as exc:
            meta["dense_solve_failed"] = True
            meta["dense_solve_error"] = str(exc)

        if allow_cholesky:
            try:
                h_ridge, extra_ridge, rel_ridge = self._dense_extra_ridged_cholesky_fallback(
                    A, rhs, rtol=rtol, symmetry_relerr=symmetry_relerr, tiny=tiny
                )
                pred_ridge = self._dense_direct_prediction(JTJ, g_total, h_ridge)
                meta.update({
                    "method": "ridge_cholesky",
                    "relres": rel_ridge,
                    "quality_ok": True,
                    "extra_ridge": extra_ridge,
                    "fallback_relres": rel_ridge,
                })
                return h_ridge, 0, pred_ridge, meta
            except RuntimeError as exc:
                meta["ridge_fallback_failed"] = True
                meta["ridge_fallback_error"] = str(exc)

        if dense_candidate is not None:
            h_solve, pred_solve, rel_solve, solve_quality = dense_candidate
            meta.update({"method": "dense_solve", "relres": rel_solve, "quality_ok": solve_quality})
            return h_solve, 0, pred_solve, meta

        raise RuntimeError(
            "Dense direct solve failed: Cholesky, dense solve, and residual-gated "
            "ridged Cholesky fallback all failed."
        )

    def _robust_chol(self, A):
        I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
        ridge = 0.0
        for _ in range(7):
            try:
                L = torch.linalg.cholesky(A + ridge*I); return L, ridge
            except RuntimeError:
                ridge = (1e-12 if ridge == 0.0 else ridge*10.0)
        L = torch.linalg.cholesky(A + ridge*I); return L, ridge

    def _try_block_precond(self, *, S_diag, lam, D_lm, diag_A, n):
        if (not self.enable_block_precond) or (self.precond_when=="never"): return None
        if self.constraints.has_eq(): return None
        blocks = getattr(self, "_blocks_current", None)
        if (not blocks) or (len(blocks) < self.precond_blocks_min): return None
        if self.precond_when=="auto":
            if (n < self.precond_n_min) and (self._last_pcg_its < 50): return None
        dev, dt = diag_A.device, diag_A.dtype
        item = torch.empty((), dtype=dt).element_size()
        use = []
        total_bytes = 0
        for A_loc, idx in blocks:
            P = int(idx.numel())
            if P==0 or P>self.precond_block_dense_cutoff: continue
            if not getattr(A_loc, "has_dense", False): continue
            total_bytes += P*P*item
            use.append((A_loc, idx, P))
        if not use: return None
        try:
            free = torch.cuda.mem_get_info(dev.index)[0] if dev.type=="cuda" else __import__("psutil").virtual_memory().available
        except Exception:
            free = 0
        if free and total_bytes > self.precond_mem_frac * free: return None
        factors = []
        covered = torch.zeros(n, dtype=torch.bool, device=dev)
        for A_loc, idx, P in use:
            try:
                if (S_diag is not None) and (S_diag.numel()==n):
                    S_i = S_diag.index_select(0, idx)
                    A_sc = ScaledJTJ(A_loc, S=S_i)
                    H = materialize_dense(A_sc)
                    D = D_lm.index_select(0, idx)
                else:
                    H = materialize_dense(A_loc)
                    D = D_lm.index_select(0, idx)
                H = H + lam * torch.diag(D)
                L, ridge = self._robust_chol(H)
                factors.append((idx, L))
                covered[idx] = True
            except Exception:
                pass
        if not factors: return None

        # Expose factors for coordinate charts: list[(idx, L)]
        try:
            self.state["precond_blkchol"] = [
                (idx.detach().clone(), L.detach().clone()) for (idx, L) in factors
            ]
        except Exception:
            pass

        diag_inv = 1.0/diag_A
        left_idx = (~covered).nonzero(as_tuple=False).view(-1)
        def M_inv(V):
            # Accept (n,) or (n,k) and apply per column.
            if V.dim() == 1:
                out = torch.zeros_like(V)
                for idx, L in factors:
                    vi = V.index_select(0, idx)                       # (P,)
                    y  = torch.linalg.solve_triangular(L, vi, upper=False)
                    zi = torch.linalg.solve_triangular(L.mH, y, upper=True)
                    out.index_copy_(0, idx, zi)
                if left_idx.numel() > 0:
                    out.index_copy_(0, left_idx, diag_inv.index_select(0, left_idx) * V.index_select(0, left_idx))
                return out
            elif V.dim() == 2:
                out = torch.zeros_like(V)                               # (n,k)
                for idx, L in factors:
                    Vi = V.index_select(0, idx)                         # (P,k)
                    Y  = torch.linalg.solve_triangular(L,  Vi, upper=False)  # solves L Y = Vi
                    Zi = torch.linalg.solve_triangular(L.mH, Y, upper=True)  # solves Lᴴ Zi = Y
                    out.index_copy_(0, idx, Zi)
                if left_idx.numel() > 0:
                    Dloc = diag_inv.index_select(0, left_idx).unsqueeze(1)    # (Pl,1)
                    out.index_copy_(0, left_idx, Dloc * V.index_select(0, left_idx))
                return out
            else:
                raise ValueError("M_inv expects (n,) or (n,k)")
        self.state["precond_blocks"] = len(factors)
        self.state["precond_leftover"] = int(left_idx.numel())
        return M_inv

    def _pcg(self, b, *, A=None, matvec=None, M_inv=None, n=None, x0=None, rtol=1e-10, atol=0.0, minit=3, maxit=None, maxiter=None, track=False, verbose=False):
        # Backward-compatible alias normalization: maxiter -> maxit.
        if maxiter is not None:
            if maxit is not None and int(maxit) != int(maxiter):
                raise ValueError(f"_pcg received conflicting maxit={maxit} and maxiter={maxiter}")
            maxit = int(maxiter)

        # Choose solver (SPLA or base).  spla_enable=None means auto: SPLA is
        # the designed preconditioner for the matfree strategy, so it engages
        # there by default; explicit True/False overrides.
        spla_flag = getattr(self, "spla_enable", False)
        if spla_flag is None:
            spla_flag = (str(getattr(self, "LM_strategy", "") or "") == "matfree")
        use_spla = bool(spla_flag) and (A is None or getattr(self, "spla_allow_explicit", False))
        solver = self._pcg_solve_SPLA if use_spla else self._pcg_solve

        # Adaptive shifted-Nystrom route -- the spectral level of automatic
        # SPLA.  nystrom_enable=None follows the resolved SPLA decision;
        # certificate-gated, falls through to the segment-native SPLA levels
        # or base solver when it declines or fails.
        result = None
        nystrom_used = False
        ny_flag = getattr(self, "nystrom_enable", None)
        if ny_flag is None:
            ny_flag = use_spla
        if bool(ny_flag) and A is None and matvec is not None and hasattr(self, "_nystrom_try_solve"):
            result = self._nystrom_try_solve(
                b, matvec=matvec, n=n, x0=x0, rtol=rtol, atol=atol,
                minit=minit, maxit=maxit, track=track, verbose=verbose,
            )
            nystrom_used = result is not None
        if result is None:
            result = solver(b, A=A, matvec=matvec, M_inv=M_inv, n=n, x0=x0, rtol=rtol, atol=atol, minit=minit, maxit=maxit,track=track, verbose=verbose)

        # Unpack and stash last solution & iteration count (mirror previous behavior)
        residual_norm = float("nan")
        if track:
            x, (its, res) = result
            its_i = int(its.item()) if hasattr(its, "item") else int(its)
            self.state["_pcg_last_its"] = its_i
            try:
                residual_norm = float(res.item()) if hasattr(res, "item") else float(res)
            except Exception:
                residual_norm = float("nan")
        else:
            x, res = result, None
            self.state["_pcg_last_its"] = None
            its_i = -1
        self._last_pcg_its = its_i
        if use_spla and not nystrom_used:
            route_for_history = str(self.state.get("spla_route_label", "") or "")
            hard_route = route_for_history.startswith("hard_schur")
            optimistic_history_route = (
                "optimistic_ritz_recycle_balancing" in route_for_history
                or route_for_history in {"generic_ritz_balancing", "analytic_collision_recycled_balancing"}
            )
            base_history_route = (
                "plain_pcg" in route_for_history
                or "block_base" in route_for_history
                or route_for_history
                in {
                    "certified_block_base",
                    "exact_block_base",
                    "heuristic_block_base_fallback",
                    "base_pilot_block_pcg",
                    "optimistic_watchdog_base_pcg",
                    "optimistic_declined_base",
                    "optimistic_declined_block_base",
                }
            )
            route_ms_keys = (
                "spla_pilot_pcg_ms",
                "spla_total_setup_ms",
                "spla_ritz_setup_ms",
                "spla_precond_setup_ms",
                "spla_optimistic_one_step_ms",
                "spla_optimistic_race_ms",
                "spla_optimistic_watchdog_ms",
                "spla_pcg_ms",
                "spla_hard_block_pcg_ms",
                "spla_hard_schur_pcg_ms",
                "spla_final_residual_ms",
            )
            route_ms = 0.0
            for key in route_ms_keys:
                try:
                    value = float(self.state.get(f"{key}_last", 0.0) or 0.0)
                except Exception:
                    value = 0.0
                if value == value and value > 0.0:
                    route_ms += value
            if hard_route and its_i >= 0:
                self._last_schur_pcg_its = int(its_i)
                self.state["spla_last_schur_pcg_iterations"] = int(its_i)
            elif optimistic_history_route and its_i >= 0:
                self._last_optimistic_pcg_its = int(its_i)
                self.state["spla_last_optimistic_pcg_iterations"] = int(its_i)
                self._last_optimistic_route_ms = float(route_ms)
                self.state["spla_last_optimistic_route_ms"] = float(route_ms)
            elif base_history_route and its_i >= 0:
                self._last_base_pcg_its = int(its_i)
                self.state["spla_last_base_pcg_iterations"] = int(its_i)
                self._last_base_route_ms = float(route_ms)
                self.state["spla_last_base_route_ms"] = float(route_ms)
        elif its_i >= 0:
            self._last_base_pcg_its = int(its_i)
            self.state["spla_last_base_pcg_iterations"] = int(its_i)
        self.state["_pcg_last_x"] = x.detach().clone()
        self.state["_pcg_last_n"] = n

        # --- compute & stash relative residual in one place ---
        # Explicit/dense systems recompute exactly (one cheap GEMV).  For the
        # matvec path each recompute is a full jvp+vjp product, so by default
        # we reuse the solver-reported recurrence residual norm; set
        # pcg_exact_residual_after_solve=True to force the exact recompute.
        relres = float("nan")
        try:
            with torch.no_grad():
                exact_matvec = bool(getattr(self, "pcg_exact_residual_after_solve", False))
                spla_rel = self.state.get("spla_final_relres_exact", None) if use_spla else None
                spla_route = str(self.state.get("spla_route_label", "") or "") if use_spla else ""
                spla_plain_route = spla_route in {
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
                Ax = None
                if spla_rel is not None and math.isfinite(float(spla_rel)):
                    # SPLA already validated the accepted candidate against the
                    # original damped system — its (its, res) stats may carry a
                    # projected sub-solve residual instead, so prefer the exact
                    # value it stashed.
                    relres = float(spla_rel)
                elif A is not None and hasattr(A, "matvec"):
                    Ax = A.matvec(x)
                elif torch.is_tensor(A):
                    Ax = A @ x
                elif callable(matvec) and (exact_matvec or res is None or (use_spla and not spla_plain_route)):
                    # use_spla without a stashed exact value: never trust the
                    # returned stats blindly, recompute once.
                    Ax = matvec(x)
                if Ax is not None:
                    r = b - Ax
                    bn = float(b.norm().clamp_min(1e-30))
                    relres = float((r.norm() / bn).item())
                elif res is not None and math.isnan(relres):
                    # Solver-reported residual norm is absolute: normalize it.
                    res_f = float(res.item()) if hasattr(res, "item") else float(res)
                    bn = float(b.norm().clamp_min(1e-30))
                    relres = res_f / bn
        except Exception:
            relres = float("nan")

        self._last_pcg_relres = relres
        self.state["pcg_relres"] = relres
        self.state["pcg_info"] = {
            "its": int(its_i),
            "residual_norm": float(residual_norm),
            "relres": float(relres),
            "rtol": float(rtol),
            "atol": float(atol),
            "maxit": None if maxit is None else int(maxit),
            "solver": "spla" if use_spla else "pcg",
        }
        return result

    def _pcg_solve(
        self,
        b: torch.Tensor,
        *,
        A: torch.Tensor | None = None,
        matvec: MatVecFn | None = None,
        M_inv: Precond | None = None,
        n: int | None = None,
        x0: torch.Tensor | None = None,
        rtol: float = 1e-10,
        atol: float = 0.0,
        minit: int = 3,
        maxit: int | None = None,
        track: bool = False,
        verbose: bool = False,
        flexible: bool = False,
    ) -> torch.Tensor | TrackedRT:
        """
        Preconditioned Conjugate-Gradient solver for (A or matvec) systems.

        Parameters
        ----------
        b : torch.Tensor
            Right-hand side vector of shape (..., n).
        A : torch.Tensor, optional
            Explicit SPD matrix (..., n, n). Mutually exclusive with `matvec`.
        matvec : callable, optional
            Function mapping vector to A @ vector.
        M_inv : torch.Tensor or callable, optional
            Diagonal preconditioner or function mapping residual -> preconditioned residual.
        n : int, optional
            System dimension; required if `matvec` is given.
        x0 : torch.Tensor, optional
            Initial guess vector.
        rtol : float, default=1e-10
            Relative residual tolerance.
        atol : float, default=0.
            Absolute residual tolerance.
        minit : int, optional
            Min iterations (defaults to 3).
        maxit : int, optional
            Max iterations (defaults to 4·n).
        track : bool, default=False
            If True, also return iteration count and final residual norm.
        verbose : bool, default=False
            If True, print per-iteration diagnostics.

        Returns
        -------
        torch.Tensor
            Solution vector x if `track=False`.
        tuple
            If `track=True`, returns (x, (n_iters, final_residual_norm)).

        Raises
        ------
        ValueError
            If neither or both of `A` and `matvec` are passed, or if matrix is not SPD.
        """
        # ========================================================================
        # Try C++ implementation if conditions are met
        # ========================================================================
        # C++ now supports:
        # - Explicit matrix and matrix-free modes
        # - Diagonal tensor preconditioners AND callable preconditioners
        complex_input = any(
            torch.is_tensor(value) and value.is_complex()
            for value in (b, A, M_inv, x0)
        )
        cpp_available, pcg_cpp = (
            (False, None) if complex_input else _resolve_cpp_solver()
        )
        use_cpp = (cpp_available and
                   (A is not None or matvec is not None) and  # Either A or matvec is fine
                   not complex_input and  # The extension supports real dtypes only.
                   not flexible and
                   getattr(self, 'use_cpp_pcg', True))  # Allow disabling via flag

        # Debug why C++ not used (once only)
        if not use_cpp and not hasattr(self, '_cpp_fallback_reported'):
            self._cpp_fallback_reported = True
            if getattr(self, 'verbose_cpp', False):
                reasons = []
                if not cpp_available and not complex_input: reasons.append("C++ not available")
                if A is None and matvec is None: reasons.append("neither A nor matvec provided")
                if complex_input: reasons.append("complex inputs require Hermitian Python PCG")
                if flexible: reasons.append("flexible PCG mode")
                if not getattr(self, 'use_cpp_pcg', True): reasons.append("use_cpp_pcg=False")
                self.logger.debug(f"[PCG] Using Python implementation: {', '.join(reasons)}")

        if use_cpp:
            try:
                # Call C++ implementation
                if maxit is None:
                    n_actual = A.shape[-1] if A is not None else n
                    maxit = 4 * n_actual

                # Debug output (first time only)
                if not hasattr(self, '_cpp_pcg_used_once'):
                    self._cpp_pcg_used_once = True
                    if verbose or getattr(self, 'verbose_cpp', False):
                        mode = "explicit matrix" if A is not None else "matrix-free"
                        n_actual = A.shape[0] if A is not None else n
                        precond_type = "callable" if callable(M_inv) else "diagonal" if torch.is_tensor(M_inv) else "none"
                        self.logger.debug(f"[PCG] Using C++ solver ({mode}, {precond_type} precond, n={n_actual}, dtype={b.dtype})")

                x_cpp, its_cpp, res_cpp = pcg_cpp.pcg_solve_cpp(
                    b=b,
                    A=A,
                    matvec=matvec,
                    M_inv=M_inv,  # Can be tensor or callable
                    x0=x0,
                    rtol=rtol,
                    atol=atol,
                    minit=minit,
                    maxit=maxit
                )

                if track:
                    return x_cpp, (torch.tensor(its_cpp, dtype=torch.long, device=b.device),
                                  torch.tensor(res_cpp, dtype=b.dtype, device=b.device))
                return x_cpp
            except Exception as e:
                # Fall back to Python if C++ fails
                if verbose:
                    self.logger.warning(f"[PCG] C++ solver failed ({e}), falling back to Python")

        # ========================================================================
        # Python implementation
        # ========================================================================
        with torch.no_grad():
            # Setup matrix-vector product
            if (A is None) == (matvec is None):
                raise ValueError("pass either A or matvec")

            if A is not None:
                def matvec(p):
                    return A.matmul(p[..., None]).squeeze(-1)
                n = A.shape[-1]
                # Compute diagonal preconditioner if none provided
                if M_inv is None:
                    diagonal = A.diagonal(dim1=-2, dim2=-1)
                    M_inv = 1. / (diagonal.real if diagonal.is_complex() else diagonal)
            elif n is None:
                raise ValueError("need n when using matvec")

            # Canonicalize M_inv into an operator that works on vectors and (n,k) blocks.
            def _opify_precond(M):
                if M is None:
                    return (lambda X: X)
                if callable(M):
                    return M
                if torch.is_tensor(M):
                    if M.dim() == 1:  # diagonal
                        d = M
                        return (lambda X, d=d: d.view(-1, 1) * X if X.dim() == 2 else d * X)
                    if M.dim() == 2:  # dense SPD inverse
                        B = 0.5 * (M + M.mH)  # enforce Hermitian symmetry
                        def _apply(X, B=B):
                            # supports (n,) and (n,k)
                            return (B @ X) if X.dim() == 2 else (B @ X)
                        return _apply
                # Fallback: identity
                return (lambda X: X)
            M_op = _opify_precond(M_inv)

            # Max iterations if not specified
            maxit = maxit or 4 * n

            # set up recycling collector
            recy_k = int(getattr(self, "spla_recycle_k", 0))
            # Only collect if SPLA recycling is enabled and SPLA itself was not
            # explicitly disabled for this solve.
            spla_enabled_cfg = getattr(self, "spla_enable", None)
            collect_recycling = (
                recy_k > 0
                and bool(getattr(self, "spla_recycle_enable", True))
                and (
                    spla_enabled_cfg is not False
                    or bool(getattr(self, "spla_legacy_optimistic_low_rank", False))
                )
            )
            Zcols = [] if collect_recycling else None

            # Initialize solution
            if x0 is None:
                x = torch.zeros_like(b)
                r = b.clone()  # Initial residual is just b
            else:
                x = x0.clone()
                r = b - matvec(x)

            # Compute tolerance parameters
            b_norm = torch.linalg.norm(b, dim=-1, keepdim=True)
            eps = safe_finfo(b.dtype).eps
            atol_eff = torch.where(rtol * b_norm > atol, rtol * b_norm, torch.full_like(b_norm, atol))
            eps_b = eps * torch.where(b_norm > 1, b_norm, torch.ones_like(b_norm))

            # Apply preconditioner to initial residual
            z = M_op(r)
            p = z.clone()

            # capture z_0
            if Zcols is not None:
                if len(Zcols) >= recy_k: Zcols.pop(0)
                Zcols.append(z.detach().clone())

            # Initial inner products
            rz_old = _real_hermitian_inner(r, z)
            res_norm = torch.linalg.norm(r, dim=-1, keepdim=True)

            # Early termination check (honouring minit)
            if minit <= 0 and (
                (res_norm < atol_eff).all() or (rz_old.abs() < eps_b).all()):
                return (x, (torch.zeros_like(res_norm.squeeze(-1), dtype=torch.long),
                        res_norm.squeeze(-1))) if track else x

            # Main iteration loop
            for it in range(maxit):
                # Compute A*p
                Ap = matvec(p)

                # Compute inner product <p, Ap>
                pAp = _real_hermitian_inner(p, Ap)

                # Check for indefinite matrix
                neg = (pAp < 0)
                if neg.any():
                    # discard p and restart with a pure SD step along z
                    z = M_op(r)
                    Az = matvec(z)
                    denom = _real_hermitian_inner(z, Az).clamp_min(1e-30)
                    alpha = _real_hermitian_inner(r, z) / denom
                    x.addcmul_(z, alpha)
                    r.addcmul_(Az, -alpha)
                    z = M_op(r)
                    p = z.clone()
                    rz_old = _real_hermitian_inner(r, z)
                    continue

                # Check for numerical issues
                p_norm = torch.linalg.norm(p, dim=-1, keepdim=True)
                Ap_norm = torch.linalg.norm(Ap, dim=-1, keepdim=True)
                tol_num = 10.0 * eps * p_norm * Ap_norm
                use_sd = pAp < tol_num

                if use_sd.any():
                    # True steepest-descent step along z for numerically
                    # difficult directions (parity with the C++ solver).
                    # The previous variant stepped along p with
                    # alpha = rz/(pAp + 1e-30), dividing by the vanishing
                    # curvature it had just detected -- a huge-step hazard.
                    z_sd = M_op(r)
                    Az_sd = matvec(z_sd)
                    denom_sd = _real_hermitian_inner(z_sd, Az_sd).clamp_min(1e-30)
                    alpha_num = _real_hermitian_inner(r, z_sd)
                    alpha_sd = torch.where(use_sd, alpha_num / denom_sd, torch.zeros_like(pAp))
                    # In-place operations to avoid allocations
                    x.addcmul_(z_sd, alpha_sd)
                    r.addcmul_(Az_sd, -alpha_sd)

                    # Apply preconditioner
                    z = M_op(r)
                    p = z.clone()
                    rz_old = _real_hermitian_inner(r, z)
                    # capture z_k in SD restart
                    if Zcols is not None:
                        if len(Zcols) >= recy_k: Zcols.pop(0)
                        Zcols.append(z.detach().clone())
                else:
                    # Standard conjugate gradient step
                    alpha = rz_old / pAp

                    # In-place operations
                    x.addcmul_(p, alpha)
                    r.addcmul_(Ap, -alpha)

                    # Apply preconditioner
                    z = M_op(r)
                    rz_new = _real_hermitian_inner(r, z)

                    # capture z_k in standard PCG
                    if Zcols is not None:
                        if len(Zcols) >= recy_k: Zcols.pop(0)
                        Zcols.append(z.detach().clone())

                    # Check for numerical issues requiring restart
                    safe_min = 10.0 * eps * rz_old.abs()
                    restart = rz_new.abs() < safe_min

                    # Compute beta (flexible vs standard) and update direction
                    if flexible:
                        # Enforce p_kᴴ A p_{k+1} = 0. The cross term is
                        # generally complex, so preserve its phase.
                        beta_num = -alpha * _hermitian_inner(Ap, z)
                        beta = torch.where(restart, torch.zeros_like(beta_num), beta_num / rz_old)
                    else:
                        # Standard PCG: beta = <r_{k+1}, z_{k+1}> / <r_k, z_k>
                        beta = torch.where(restart, torch.zeros_like(rz_new), rz_new / rz_old)

                    # Update search direction (p = z + beta * p)
                    p = torch.where(restart, z, z + beta * p)
                    rz_old = rz_new

                # Check convergence (only after it >= minit)
                res_norm = torch.linalg.norm(r, dim=-1, keepdim=True)
                if it + 1 >= minit and (res_norm < atol_eff).all():
                    break

            # Stage an orthonormal recycled basis.  LM acceptance publishes it;
            # rejected candidates must not poison the next linear system.
            if Zcols:
                Z = torch.stack(Zcols, dim=1)                  # (n, m<=recy_k)
                # drop tiny columns (protect QR) and orthonormalize
                norms = torch.linalg.norm(Z, dim=0)
                keep = (norms > 1e-12).nonzero(as_tuple=False).view(-1)
                if keep.numel() > 0:
                    Z = Z.index_select(1, keep)
                    Q, _ = torch.linalg.qr(Z, mode="reduced")
                    # optional cap
                    keep_cap = int(getattr(self, "spla_recycle_keep", Q.shape[1]))
                    if keep_cap > 0 and Q.shape[1] > keep_cap:
                        Q = Q[:, :keep_cap]
                    self.state["_spla_recycle_Z_pending"] = Q.contiguous()
                    self.state["_spla_recycle_n_pending"] = int(n if n is not None else A.shape[-1])
                else:
                    self.state.pop("_spla_recycle_Z_pending", None)
                    self.state.pop("_spla_recycle_n_pending", None)
            # ----------------------------------------------------------------------

            if track:
                return x, (torch.full_like(res_norm.squeeze(-1), it + 1, dtype=torch.long), res_norm.squeeze(-1))
            return x
    # endregion Linear algebra back-ends (PCG / dense / direct Cholesky)

    # -------------------------------------------------------------------------
    # region Direct-solve predictor and local manifold subspace
    # -------------------------------------------------------------------------
    def _try_direct_predictor(
        self, *,
        Aop_unscaled, Aop_scaled,
        g_scaled: torch.Tensor,        # g' in solved geometry
        g_unscaled: torch.Tensor,      # g in unscaled geometry (for prediction)
        S_diag: torch.Tensor | None,
        D_lm: torch.Tensor, lam: float,
        diag_A: torch.Tensor | None,
        schur_base,
        amap_union: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, int, float, torch.Tensor | None] | None:
        """
        λ-aware SPLA predictor for the direct-solve path (no factorization).

        Compute a cheap approximate step h̃ by applying a Woodbury preconditioner once:
            (B + U Uᴴ) h' ≈ -g'   in the solved geometry,
        unscale to h, then validate with a λ-aware linear-residual test and the usual
        predicted reduction. If validation passes, return the step and skip the dense
        solve; otherwise return None so the caller proceeds with the vanilla LM path.

        Parameters
        ----------
        Aop_unscaled : JTJOperator
            Unscaled Gauss-Newton operator H = JᴴJ used for prediction (matvec only).
        Aop_scaled : JTJOperator
            Scaled operator H' = S H S used in the solved geometry.
        g_scaled : torch.Tensor
            Scaled gradient g' = S g (shape (n,)), i.e. the RHS in solved coords.
        g_unscaled : torch.Tensor
            Unscaled gradient g = Jᴴr (shape (n,)); used in predicted reduction.
        S_diag : torch.Tensor or None
            Column-scaling diagonal S (length n) or None if no parameter scaling.
        D_lm : torch.Tensor
            Damping diagonal D' in the solved geometry (length n).
        lam : float
            Levenberg-Marquardt damping parameter λ.
        diag_A : torch.Tensor or None
            Optional cached diagonal of A' = H' + λ D' (length n). If None, it is formed.
        schur_base : SchurJTJ or None
            If a single Schur block is active, used to recover a full local step.

        Returns
        -------
        tuple | None
            (h, its, pred_reduction, h_full_local) on success, where:
            • h : torch.Tensor
                Accepted step in the unscaled parameterization (length n).
            • its : int
                Always 0 (no inner iterations are performed).
            • pred_reduction : torch.Tensor
                Predicted reduction Δφ̂ = -Re(gᴴh) - ½ hᴴ(JᴴJ)h in unscaled geometry.
            • h_full_local : torch.Tensor or None
                Full (keep+elim) local step if a single Schur block is present; else None.
            Returns None if the predictor is disabled, cannot be formed, or fails validation.

        Validation
        ----------
        Linear residual (solved geometry):
            relres_euclid = || -g' - (H' h' + λ D' h') ||₂ / || g' ||₂ .
        The directional residual diagnostic uses the same preconditioner:
            relres_minv = ||r||_{M^{-1}} / ||g'||_{M^{-1}} .
        The objective-facing predicted decrease is:
            Δ_GN = - g'ᴴ h' - ½ h'ᴴ H' h' .
        The damped LM model decrease is:
            Δ_LM = Δ_GN - ½ λ h'ᴴ D' h' .
        Accept iff Δ_LM > 0, Δ_GN > 0, and the configured residual gate passes.
        The legacy Euclidean threshold is
            τ(λ) = c · (λ/medJ) / (1 + λ/medJ),
        where medJ is the median of diag(JᴴJ) (implicitly via state), c∈(0,1] (default 0.75),
        and τ is clipped to [1e-4, 0.5].
        The M^{-1} threshold defaults to a direct directional-defect gate.

        Notes
        -----
        • B⁻¹ is taken as the Jacobi inverse of A' (or provided diagonal), optionally
        augmented with a small U via Woodbury; no CG is used.
        • h' is computed in solved coords and unscaled via S to form h.
        • On acceptance, state is annotated with:
            "direct_pred_used", "direct_pred_relres", "direct_pred_tau", "direct_pred_r".
        """

        if not getattr(self, "direct_predictor_enable", True): return None
        n = int(g_scaled.numel())
        if n < int(getattr(self, "direct_predictor_min_n", 256)): return None

        if self._gate_is_snoozed("direct_predictor"): return None

        # λ-aware residual gate τ(λ) = c * λ/(λ+medJ)
        lomj = self.state.get("lam_over_medJ_alg", None)
        lomj = float(lomj) if lomj is not None and math.isfinite(float(lomj)) else 0.0
        c = float(getattr(self, "direct_predictor_tau_c", 0.75))
        tau_legacy = max(1e-4, min(0.5, c * (lomj / (1.0 + lomj))))

        validation = str(getattr(self, "direct_predictor_validation", "both") or "both").lower()
        if validation not in {"euclidean", "minv", "both"}:
            validation = "both"
        tau_eff_cfg = getattr(self, "direct_predictor_tau_eff", None)
        if tau_eff_cfg is None:
            tau_eff = 0.5
        else:
            tau_eff = float(tau_eff_cfg)
        tau_eff = max(1e-6, min(0.95, tau_eff))

        H_dense_for_basis = getattr(Aop_scaled, "M", None)
        A_dense_for_basis = None

        # Base inverse B^{-1} in solved geometry (Jacobi on A' = H' + λD')
        if torch.is_tensor(diag_A) and int(diag_A.numel()) == n:
            diag_A_real = diag_A.real if diag_A.is_complex() else diag_A
        else:
            diag_scaled = Aop_scaled.diag()
            diag_scaled = diag_scaled.real if diag_scaled.is_complex() else diag_scaled
            D_lm_real = D_lm.real if D_lm.is_complex() else D_lm
            diag_A_real = diag_scaled.clamp_min(self.tiny) + lam * D_lm_real.clamp_min(self.tiny)

        def _build_A_dense_for_basis():
            # Lazily formed: only the dense-eigh basis path consumes it, and the
            # default (spla) u_source never gets there — avoid two n×n temporaries
            # plus a symmetrization on every step.
            nonlocal A_dense_for_basis
            if A_dense_for_basis is None and torch.is_tensor(H_dense_for_basis) and H_dense_for_basis.dim() == 2:
                D_dense = torch.diag((float(lam) * D_lm).to(dtype=H_dense_for_basis.dtype, device=H_dense_for_basis.device))
                A = H_dense_for_basis + D_dense
                A_dense_for_basis = 0.5 * (A + A.mH)
            return A_dense_for_basis

        dense_eigh_cache = None

        def _dense_normalized_eigh():
            nonlocal dense_eigh_cache
            if dense_eigh_cache is not None:
                return dense_eigh_cache
            if not torch.is_tensor(_build_A_dense_for_basis()):
                return None
            dref = diag_A_real.to(device=A_dense_for_basis.device).real.clamp_min(self.tiny)
            isqrt = dref.rsqrt().to(dtype=A_dense_for_basis.dtype)
            C = isqrt.view(-1, 1) * A_dense_for_basis * isqrt.view(1, -1)
            C = 0.5 * (C + C.mH)
            try:
                evals, evecs = torch.linalg.eigh(C)
            except RuntimeError:
                return None
            dense_eigh_cache = (evals.real, evecs, dref)
            return dense_eigh_cache

        u_source = str(getattr(self, "direct_predictor_u_source", "spla") or "spla").lower()
        dense_u_source = u_source in {"dense", "dense_curvature", "curvature_dense", "dense_residual"}
        ritz_u_source = u_source in {"ritz", "ritz_curvature", "curvature_ritz", "hybrid_ritz"}
        base_scale = float(getattr(self, "direct_predictor_base_scale", 1.0) or 1.0)
        if bool(getattr(self, "direct_predictor_base_scale_auto", False)):
            dense_eigh = _dense_normalized_eigh()
            if dense_eigh is not None:
                evals, _, _ = dense_eigh
                lam_min_norm = float(evals[0].item())
                if math.isfinite(lam_min_norm) and lam_min_norm > 0.0:
                    base_scale = 0.8 * lam_min_norm
                    self.state["direct_pred_base_scale_auto_min_norm_eig"] = lam_min_norm
        base_scale = max(1e-8, min(1.0, float(base_scale)))
        base_diag = (base_scale * diag_A_real).real.clamp_min(self.tiny)
        dinv = (1.0 / base_diag).contiguous()

        def base(X, d=dinv):
            return (d.view(-1,1)*X if X.dim()==2 else d*X)

        def _build_dense_curvature_U(r_pred: int) -> torch.Tensor | None:
            dense_eigh = _dense_normalized_eigh()
            if dense_eigh is None:
                return None
            evals, evecs, dref = dense_eigh
            pos = (evals - base_scale).real
            if pos.numel() == 0:
                return None
            floor = max(float(getattr(self, "direct_predictor_dense_eig_floor", 1e-10)), 0.0)
            scale = float(pos.max().clamp_min(1.0).item())
            keep = torch.nonzero(pos > floor * scale, as_tuple=False).flatten()
            if keep.numel() == 0:
                return None
            vals = pos.index_select(0, keep)
            vecs = evecs.index_select(1, keep)
            order = torch.argsort(vals, descending=True)
            r_keep = max(1, min(int(r_pred), int(order.numel())))
            order = order[:r_keep]
            vals = vals.index_select(0, order).clamp_min(0.0)
            vecs = vecs.index_select(1, order)
            sqrt_d = dref.sqrt().to(dtype=vecs.dtype, device=vecs.device).view(-1, 1)
            U_dense = sqrt_d * vecs * vals.sqrt().to(dtype=vecs.dtype, device=vecs.device).view(1, -1)
            U_dense = torch.nan_to_num(U_dense, nan=0.0, posinf=0.0, neginf=0.0)
            self.state["direct_pred_dense_pos_modes"] = int(keep.numel())
            return U_dense.to(device=g_scaled.device, dtype=g_scaled.dtype)

        def _matmat_A_scaled(X: torch.Tensor) -> torch.Tensor:
            if hasattr(Aop_scaled, "matmat"):
                Hx = Aop_scaled.matmat(X)
            else:
                cols = [Aop_scaled.matvec(X[:, j]) for j in range(int(X.shape[1]))]
                Hx = torch.stack(cols, dim=1)
            return Hx + float(lam) * D_lm.view(-1, 1) * X

        def _build_ritz_curvature_U(r_pred: int) -> torch.Tensor | None:
            r_pred = max(1, int(r_pred))
            device = g_scaled.device
            dtype = g_scaled.dtype
            sqrt_B = base_diag.to(device=device).sqrt().to(dtype=dtype)
            invsqrt_B = base_diag.to(device=device).rsqrt().to(dtype=dtype)

            def C_matmat(Q: torch.Tensor) -> torch.Tensor:
                X = invsqrt_B.view(-1, 1) * Q
                Y = _matmat_A_scaled(X)
                return invsqrt_B.view(-1, 1) * Y

            def orth(X: torch.Tensor, *, max_cols: int | None = None) -> torch.Tensor | None:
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

            def ritz_compress(Q: torch.Tensor | None, max_cols: int) -> torch.Tensor | None:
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
                score = (theta.real - 1.0).clamp_min(0.0)
                if float(score.max().item()) <= 0.0:
                    order = torch.argsort(theta.real, descending=True)
                else:
                    order = torch.argsort(score, descending=True)
                order = order[: int(max_cols)]
                return orth(Q @ S.index_select(1, order))

            seeds: list[torch.Tensor] = []

            # RHS-targeted seed. This keeps the basis useful for the current
            # directional diagnostic, not only for sampled spectral estimates.
            rhs_seed = invsqrt_B * g_scaled
            if torch.linalg.vector_norm(rhs_seed) > 10.0 * self.vtiny:
                seeds.append(rhs_seed.view(-1, 1))

            recycle = max(0, int(getattr(self, "direct_predictor_ritz_recycle", 8) or 0))
            prev_Q = self.state.get("_direct_predictor_ritz_Q", None)
            if recycle > 0 and torch.is_tensor(prev_Q) and prev_Q.shape[0] == n:
                seeds.append(prev_Q[:, : min(recycle, int(prev_Q.shape[1]))].to(device=device, dtype=dtype))

            hinge_cols = max(0, int(getattr(self, "direct_predictor_ritz_hinge_cols", 16) or 0))
            if hinge_cols > 0:
                try:
                    provs, caches, _ = self._spla_collect_provider_caches()
                    U_hinge = self._spla_build_U(hinge_cols, provs_caches=(provs, caches))
                    if torch.is_tensor(U_hinge) and U_hinge.numel() > 0:
                        U_hinge = self._spla_scale_U_to_solve_space(U_hinge)
                        U_hinge = self._localize_solve_space_matrix(
                            U_hinge,
                            n=int(g_scaled.numel()),
                            amap_union=amap_union,
                        )
                        if torch.is_tensor(U_hinge) and U_hinge.numel() > 0:
                            seeds.append(invsqrt_B.view(-1, 1) * U_hinge.to(device=device, dtype=dtype))
                except Exception:
                    pass

            random_cols = max(0, int(getattr(self, "direct_predictor_ritz_random_cols", 8) or 0))
            if random_cols > 0:
                try:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(int(getattr(self, "uq_seed", 0) or 0) + 7919 * int(self.state.get("iter", 0) or 0) + 17)
                    R = torch.randn(n, random_cols, device=device, dtype=dtype, generator=gen)
                except Exception:
                    R = torch.randn(n, random_cols, device=device, dtype=dtype)
                seeds.append(R)

            if not seeds:
                return None

            oversample = max(0, int(getattr(self, "direct_predictor_ritz_oversample", 8) or 0))
            sweeps = max(0, int(getattr(self, "direct_predictor_ritz_sweeps", 1) or 0))
            max_dim = max(r_pred, r_pred + oversample)
            Q = orth(torch.cat(seeds, dim=1))
            if Q is None:
                return None
            Q = ritz_compress(Q, max_dim)
            for _ in range(sweeps):
                if Q is None:
                    return None
                Q = ritz_compress(torch.cat([Q, C_matmat(Q)], dim=1), max_dim)
            if Q is None:
                return None

            CQ = C_matmat(Q)
            T = Q.mH @ CQ
            T = 0.5 * (T + T.mH)
            try:
                theta, S = torch.linalg.eigh(T)
            except RuntimeError:
                return None
            theta_real = theta.real
            pos = theta_real - 1.0
            self.state["direct_pred_ritz_theta_min"] = float(theta_real.min().item()) if theta_real.numel() else None
            if pos.numel() == 0:
                return None
            floor = max(float(getattr(self, "direct_predictor_dense_eig_floor", 1e-10)), 0.0)
            scale = float(pos.max().clamp_min(1.0).item())
            keep = torch.nonzero(pos > floor * scale, as_tuple=False).flatten()
            if keep.numel() == 0:
                self.state["direct_pred_ritz_dim"] = int(Q.shape[1])
                self.state["direct_pred_ritz_pos_modes"] = 0
                self.state["direct_pred_ritz_theta_max"] = float(theta_real.max().item())
                return None
            vals = pos.index_select(0, keep)
            vecs = S.index_select(1, keep)
            order_all = torch.argsort(vals, descending=True)
            r_keep = max(1, min(r_pred, int(order_all.numel())))
            order = order_all[:r_keep]
            try:
                selected = torch.zeros_like(pos, dtype=torch.bool)
                selected.index_fill_(0, keep.index_select(0, order), True)
                low_tail = (1.0 - theta_real).clamp_min(0.0).max()
                high_tail = pos.masked_fill(selected, 0.0).clamp_min(0.0).max()
                eta_sub = float(torch.maximum(low_tail, high_tail).item())
                self.state["direct_pred_ritz_eta_subspace"] = eta_sub
                self.state["direct_pred_ritz_condition_proxy_subspace"] = None
                self.state["direct_pred_ritz_kappa_bound_subspace"] = None
            except Exception:
                pass
            vals = vals.index_select(0, order).clamp_min(0.0)
            Y = Q @ vecs.index_select(1, order)
            U_ritz = sqrt_B.view(-1, 1) * Y * vals.sqrt().to(dtype=dtype, device=device).view(1, -1)
            U_ritz = torch.nan_to_num(U_ritz, nan=0.0, posinf=0.0, neginf=0.0)
            self.state["_direct_predictor_ritz_Q"] = Y.detach()
            self.state["direct_pred_ritz_dim"] = int(Q.shape[1])
            self.state["direct_pred_ritz_pos_modes"] = int(keep.numel())
            self.state["direct_pred_ritz_theta_max"] = float(theta_real.max().item())
            return U_ritz.to(device=device, dtype=dtype)

        # Optional tiny U (off by default)
        U = None
        rank_policy = str(getattr(self, "direct_predictor_rank_policy", "fixed") or "fixed").lower()
        use_rank_growth = rank_policy == "residual_grow"
        mode = str(getattr(self, "direct_predictor_use_U", "never")).lower()
        U_in_solve_space = False
        if mode != "never":
            if mode == "cached":
                cstate = self.state.get("_spla_cache", None)
                if cstate and cstate.get("iter", -2) == self.state.get("iter", -1):
                    U = cstate.get("U", None)
            else:  # "auto"
                try:
                    r_pred = int(getattr(self, "direct_predictor_rank", 12))
                    if use_rank_growth:
                        r_pred = max(r_pred, int(getattr(self, "direct_predictor_rank_max", r_pred)))
                    if dense_u_source:
                        U = _build_dense_curvature_U(r_pred)
                        U_in_solve_space = U is not None
                    elif ritz_u_source:
                        U = _build_ritz_curvature_U(r_pred)
                        U_in_solve_space = U is not None
                    else:
                        provs, caches, _ = self._spla_collect_provider_caches()
                        U = self._spla_build_U(r_pred, provs_caches=(provs, caches))
                except Exception:
                    U = None
            if torch.is_tensor(U) and U.numel() > 0:
                if not U_in_solve_space:
                    U = self._spla_scale_U_to_solve_space(U)
            else:
                U = None

        # Localize U to the current system (n) before building Woodbury
        if U is not None:
            U = self._localize_solve_space_matrix(U, n=int(g_scaled.numel()), amap_union=amap_union)

        def _real_vdot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.vdot(a.reshape(-1), b.reshape(-1)).real

        def _sort_U_by_base_energy(U_in: torch.Tensor | None) -> torch.Tensor | None:
            if not torch.is_tensor(U_in) or U_in.numel() == 0 or U_in.dim() != 2:
                return U_in
            try:
                BU = base(U_in)
                scores = torch.sum(U_in.conj() * BU, dim=0).real
                scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
                order = torch.argsort(scores, descending=True)
                return U_in.index_select(1, order)
            except Exception:
                return U_in

        if use_rank_growth and U is not None:
            U = _sort_U_by_base_energy(U)

        candidates: list[torch.Tensor | None]
        if use_rank_growth:
            candidates = [None]
            if U is not None:
                rank_max = max(1, int(getattr(self, "direct_predictor_rank_max", U.shape[1]) or U.shape[1]))
                rank_step = max(1, int(getattr(self, "direct_predictor_rank_step", 8) or 8))
                rank_max = min(rank_max, int(U.shape[1]))
                for r in range(rank_step, rank_max + 1, rank_step):
                    candidates.append(U[:, :r].contiguous())
                if candidates[-1] is None or int(candidates[-1].shape[1]) < rank_max:
                    candidates.append(U[:, :rank_max].contiguous())
        else:
            candidates = [U]

        def _evaluate_candidate(U_cand: torch.Tensor | None) -> dict[str, object] | None:
            pre = self._spla_make_woodbury(dinv, U_cand) if U_cand is not None else base
            h_s = pre(-g_scaled)
            h = (S_diag * h_s) if (S_diag is not None) else h_s

            Hs = Aop_scaled.matvec(h_s)
            Dhs = D_lm * h_s
            lin = _real_vdot(g_scaled, h_s)
            quad_H = _real_vdot(h_s, Hs)
            quad_D = _real_vdot(h_s, Dhs)
            pred_gn = -lin - 0.5 * quad_H
            pred_lm = pred_gn - 0.5 * float(lam) * quad_D

            # Linear residual in solved geometry: r = -g' - (H' h_s + λ D' h_s)
            r_lin_s = -g_scaled - (Hs + float(lam) * Dhs)
            relres_euclid = float(r_lin_s.norm() / g_scaled.norm().clamp_min(self.vtiny))

            qg = (-lin).clamp_min(self.vtiny)
            Mr = pre(r_lin_s)
            qr = _real_vdot(r_lin_s, Mr).clamp_min(0.0)
            relres_minv = float(torch.sqrt(qr / qg).item())

            ok_minv = bool(relres_minv <= tau_eff)
            ok_euclid = bool(relres_euclid <= tau_legacy)
            if validation == "minv":
                ok_resid = ok_minv
                active_relres = relres_minv
                active_tau = tau_eff
            elif validation == "euclidean":
                ok_resid = ok_euclid
                active_relres = relres_euclid
                active_tau = tau_legacy
            else:
                ok_resid = ok_minv and ok_euclid
                active_relres = relres_minv
                active_tau = tau_eff

            accept = (
                bool(torch.isfinite(pred_lm).item())
                and bool(torch.isfinite(pred_gn).item())
                and float(pred_lm) > 0.0
                and float(pred_gn) > 0.0
                and ok_resid
            )
            return {
                "pre": pre,
                "h": h,
                "h_s": h_s,
                "pred_gn": pred_gn,
                "pred_lm": pred_lm,
                "relres_euclid": relres_euclid,
                "relres_minv": relres_minv,
                "active_relres": active_relres,
                "active_tau": active_tau,
                "ok_minv": ok_minv,
                "ok_euclid": ok_euclid,
                "accept": accept,
                "rank": int(0 if U_cand is None else U_cand.shape[1]),
            }

        def _stash_candidate(cand: dict[str, object]) -> None:
            active_relres = float(cand["active_relres"])
            active_tau = float(cand["active_tau"])
            self.state["direct_pred_relres"] = active_relres
            self.state["direct_pred_tau"] = active_tau
            self.state["direct_pred_relres_euclid"] = float(cand["relres_euclid"])
            self.state["direct_pred_tau_legacy"] = float(tau_legacy)
            self.state["direct_pred_relres_minv"] = float(cand["relres_minv"])
            eta_dir = float(cand["relres_minv"])
            self.state["direct_pred_eta_dir"] = eta_dir
            self.state["direct_pred_directional_defect"] = eta_dir
            self.state["direct_pred_kappa_proxy"] = None
            self.state["direct_pred_eta_eff"] = None
            self.state["direct_pred_kappa_bound"] = None
            self.state["direct_pred_tau_eff"] = float(tau_eff)
            self.state["direct_pred_kappa_target"] = None
            self.state["direct_pred_gn_decrease"] = float(cand["pred_gn"])
            self.state["direct_pred_lm_decrease"] = float(cand["pred_lm"])
            self.state["direct_pred_validation"] = validation
            self.state["direct_pred_u_source"] = u_source
            self.state["direct_pred_base_scale"] = float(base_scale)
            self.state["direct_pred_r"] = int(cand["rank"])

        best_last = None
        for U_cand in candidates:
            cand = _evaluate_candidate(U_cand)
            if cand is None:
                continue
            best_last = cand
            _stash_candidate(cand)
            if not bool(cand["accept"]):
                continue
            self.state["direct_pred_used"]   = True
            self.state["lm_strategy_last"] = "direct_predictor"
            self.state["lm_strategy_quality_ok"] = True
            self.state["lm_strategy_relres_last"] = float(cand["active_relres"])
            h_full_local = None
            if schur_base is not None:
                try:
                    h_full_local = schur_base.recover_full_step(cand["h"])
                except Exception:
                    h_full_local = None
            self._gate_mark_success("direct_predictor")
            return cand["h"], 0, cand["pred_gn"], h_full_local

        # failure path
        nmf = float(getattr(self, "direct_predictor_near_miss_factor", 1.25))
        if best_last is None:
            return None
        near = (
            float(best_last["active_relres"]) <= nmf * float(best_last["active_tau"])
            and float(best_last["pred_lm"]) > 0.0
        )
        self._gate_mark_failure("direct_predictor", near_miss=near)

        return None

    def _current_union_amap_for_dim(self, n: int) -> torch.Tensor | None:
        blocks = getattr(self, "_blocks_current", None)
        if blocks:
            for (_A_loc, amap_union) in reversed(blocks):
                if int(amap_union.numel()) == int(n):
                    return amap_union
        amap = self.state.get("last_bucket_amap", None)
        if torch.is_tensor(amap) and int(amap.numel()) == int(n):
            return amap
        if int(n) == int(getattr(self, "total_parameters", n)):
            return torch.arange(int(n), device=self.device, dtype=torch.long)
        return None

    def _resolve_union_amap(self, *, n: int, amap_union: torch.Tensor | None = None) -> torch.Tensor | None:
        if torch.is_tensor(amap_union):
            amap = torch.as_tensor(amap_union, device=self.device, dtype=torch.long).flatten()
            if int(amap.numel()) == int(n):
                return amap
            return None
        return self._current_union_amap_for_dim(int(n))

    def _localize_solve_space_matrix(
        self,
        U: torch.Tensor | None,
        *,
        n: int,
        amap_union: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not torch.is_tensor(U) or U.numel() == 0:
            return None
        if int(U.shape[0]) == int(n):
            return U
        idx = self._resolve_union_amap(n=int(n), amap_union=amap_union)
        if idx is None:
            return None
        try:
            U_loc = U.index_select(0, idx.to(device=U.device, dtype=torch.long))
        except Exception:
            return None
        return U_loc if int(U_loc.shape[0]) == int(n) else None

    def _exact_curvature_probe_basis(
        self,
        *,
        n: int,
        r_probe: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        if int(n) <= 0 or int(r_probe) <= 0:
            return None
        gen = torch.Generator(device="cpu")
        seed_base = 65537 + int(self.state.get("iter", 0) or 0) + 104729 * int(getattr(self, "uq_seed", 0) or 0)
        gen.manual_seed(seed_base)
        Z_probe = torch.randn(int(n), int(r_probe), generator=gen, dtype=dtype).to(device=device)
        Z_probe, _ = torch.linalg.qr(Z_probe, mode="reduced")
        return Z_probe.contiguous()

    def _build_local_subspace_basis(
        self,
        *,
        g_scaled: torch.Tensor,
        S_diag: torch.Tensor | None,
        amap_union: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, dict[str, object]]:
        n = int(g_scaled.numel())
        union_amap = self._resolve_union_amap(n=n, amap_union=amap_union)
        cols = []

        secant_prev = self.state.get("_secant_diag_step_prev", None)
        secant_mismatch_prev = self.state.get("_secant_diag_mismatch_prev", None)
        top_segments = list(self.state.get("secant_top_segments_last", []) or [])
        seg_maps = self._observability_model_segment_maps() if top_segments else {}
        union_rev = None
        h_sec_local = None
        mismatch_local = None
        if torch.is_tensor(secant_prev) or torch.is_tensor(secant_mismatch_prev):
            def _to_local(vec):
                if not torch.is_tensor(vec):
                    return None
                vec = vec.to(device=g_scaled.device, dtype=g_scaled.dtype)
                if int(vec.numel()) == int(n) and (union_amap is None or int(n) == int(getattr(self, "total_parameters", n))):
                    return vec
                if union_amap is not None and int(union_amap.numel()) == int(n):
                    amap = union_amap.to(device=vec.device, dtype=torch.long)
                    if int(amap.numel()) and int(amap.max().item()) < int(vec.numel()):
                        return vec.index_select(0, amap)
                return None

            h_sec_local = _to_local(secant_prev)
            mismatch_local = _to_local(secant_mismatch_prev)
            if union_amap is not None and int(union_amap.numel()) == int(n) and torch.is_tensor(secant_prev):
                amap = union_amap.to(device=secant_prev.device, dtype=torch.long)
                if int(amap.numel()) and int(amap.max().item()) < int(secant_prev.numel()):
                    union_rev = torch.full(
                        (int(secant_prev.numel()),),
                        -1,
                        device=amap.device,
                        dtype=torch.long,
                    )
                    union_rev[amap] = torch.arange(int(n), device=amap.device, dtype=torch.long)

        use_secant_global = bool(getattr(self, "lm_subspace_use_secant_global", False))
        if use_secant_global and torch.is_tensor(mismatch_local):
            hm = (mismatch_local / S_diag) if (S_diag is not None) else mismatch_local
            hm_norm = hm.norm().clamp_min(self.vtiny)
            if float(hm_norm) > float(self.vtiny):
                cols.append(hm / hm_norm)

        ksec = int(getattr(self, "lm_subspace_use_secant_top", 0))
        if ksec > 0:
            if (torch.is_tensor(mismatch_local) or torch.is_tensor(h_sec_local)) and top_segments and seg_maps:
                secant_seed = mismatch_local if torch.is_tensor(mismatch_local) else h_sec_local
                hp_sec = (secant_seed / S_diag) if (S_diag is not None) else secant_seed
                mismatch_floor = float(getattr(self, "lm_subspace_secant_min_mismatch", 0.0) or 0.0)
                added_sec = 0
                for item in top_segments:
                    if added_sec >= ksec:
                        break
                    if not isinstance(item, dict):
                        continue
                    mismatch = item.get("mismatch", None)
                    mismatch_val = None
                    if mismatch is not None:
                        try:
                            mismatch_val = float(mismatch)
                        except Exception:
                            mismatch_val = None
                    if mismatch_val is None or (not math.isfinite(mismatch_val)) or mismatch_val < mismatch_floor:
                        continue
                    seg_key = str(item.get("segment", ""))
                    idx_global = seg_maps.get(seg_key, None)
                    if not torch.is_tensor(idx_global) or idx_global.numel() == 0:
                        continue
                    idx_global = idx_global.to(device=hp_sec.device, dtype=torch.long)
                    if union_rev is not None:
                        if int(idx_global.max().item()) >= int(union_rev.numel()):
                            continue
                        idx_local = union_rev.index_select(0, idx_global)
                        idx_local = idx_local[idx_local >= 0]
                    else:
                        idx_local = idx_global[(idx_global >= 0) & (idx_global < int(n))]
                    if idx_local.numel() == 0:
                        continue
                    idx_local = torch.unique(idx_local)
                    col = torch.zeros(int(n), device=hp_sec.device, dtype=hp_sec.dtype)
                    col.index_copy_(0, idx_local, hp_sec.index_select(0, idx_local))
                    cn = col.norm().clamp_min(self.vtiny)
                    if float(cn) <= float(self.vtiny):
                        continue
                    cols.append(col / cn)
                    added_sec += 1

        if getattr(self, "lm_subspace_include_grad", True):
            gn = g_scaled.norm().clamp_min(self.vtiny)
            cols.append(g_scaled / gn)

        U = None
        mode = str(getattr(self, "lm_subspace_use_U", "cached")).lower()
        if mode != "never":
            if mode == "cached":
                cstate = self.state.get("_spla_cache", None)
                if cstate and cstate.get("iter", -2) == self.state.get("iter", -1):
                    U = cstate.get("U", None)
            else:
                try:
                    provs, caches, _ = self._spla_collect_provider_caches()
                    rU = max(4, min(int(getattr(self, "lm_subspace_rank", 16)) - 1, 32))
                    U = self._spla_build_U(rU, provs_caches=(provs, caches))
                except Exception:
                    U = None
            if torch.is_tensor(U) and U.numel() > 0:
                U = self._spla_scale_U_to_solve_space(U)
                U = self._localize_solve_space_matrix(U, n=n, amap_union=union_amap)
                if U is not None and int(U.shape[0]) == int(n):
                    cols.append(U)
            else:
                U = None

        krand = int(getattr(self, "lm_subspace_random_cols", 0) or 0)
        if krand > 0:
            gen = torch.Generator(device="cpu")
            seed_base = int(self.state.get("iter", 0) or 0) + 104729 * int(getattr(self, "uq_seed", 0) or 0)
            gen.manual_seed(seed_base)
            for _ in range(krand):
                col = torch.randn(int(n), generator=gen, dtype=g_scaled.dtype).to(device=g_scaled.device)
                cn = col.norm().clamp_min(self.vtiny)
                if float(cn) > float(self.vtiny):
                    cols.append(col / cn)

        kprev = int(getattr(self, "lm_subspace_use_prev", 1))
        if kprev > 0:
            h_prev = self.state.get("h_prev", None)
            if torch.is_tensor(h_prev) and h_prev.numel() == n:
                hp = (h_prev / S_diag) if (S_diag is not None) else h_prev
                if hp.norm() > 0:
                    cols.append(hp / hp.norm().clamp_min(self.vtiny))

        if not cols:
            return None, {"amap_union": union_amap, "basis_source": "heuristic"}

        cols_f = []
        for c in cols:
            if c.dim() == 1 and int(c.numel()) == int(n):
                cols_f.append(c)
            elif c.dim() == 2 and int(c.shape[0]) == int(n):
                cols_f.append(c)
        cols = cols_f
        if not cols:
            return None, {"amap_union": union_amap, "basis_source": "heuristic"}

        Zraw = cols[0] if isinstance(cols[0], torch.Tensor) and cols[0].dim() == 1 else None
        if Zraw is None:
            Z = torch.cat([c if c.dim() == 2 else c.view(-1, 1) for c in cols], dim=1)
        else:
            others = [c if c.dim() == 2 else c.view(-1, 1) for c in cols[1:]]
            Z = torch.cat([Zraw.view(-1, 1)] + others, dim=1)
        Z, _ = torch.linalg.qr(Z, mode="reduced")

        r_total = max(1, int(getattr(self, "lm_subspace_rank", 16) or 16))
        probe_cols_cfg = int(getattr(self, "exact_curvature_probe_cols", 0) or 0)
        exact_sketch_ready = False
        response_budget = 0
        if probe_cols_cfg > 0 and r_total > 1:
            exact_sketch_ready = self._exact_curvature_ready_for_local_subspace(n=n, amap_union=union_amap)
            if exact_sketch_ready:
                response_budget = min(int(probe_cols_cfg), max(int(r_total) - 1, 0))
        r_heur_cap = max(1, int(r_total) - int(response_budget))
        if Z.shape[1] > r_heur_cap:
            Z = Z[:, :r_heur_cap].contiguous()
        if int(Z.shape[1]) == 0:
            return None, {"amap_union": union_amap, "basis_source": "heuristic"}

        basis_source = "heuristic"
        heuristic_rank = int(Z.shape[1])
        precomputed_exact_EZ = None
        precomputed_exact_info = None
        probe_basis = None
        probe_exact_EZ = None
        probe_exact_info = None
        beta_blind = None
        response_rank = 0
        if exact_sketch_ready and response_budget > 0:
            r_probe = max(1, min(int(probe_cols_cfg), int(r_total)))
            probe_basis = self._exact_curvature_probe_basis(
                n=n,
                r_probe=r_probe,
                dtype=g_scaled.dtype,
                device=g_scaled.device,
            )
            if torch.is_tensor(probe_basis):
                probe_exact_EZ, probe_exact_info = _assemble_reduced_exact_correction_columns(
                    self,
                    probe_basis,
                    union_amap=union_amap,
                    S_diag_local=S_diag,
                    max_batches=getattr(self, "exact_curvature_max_batches", 1),
                )
                if (
                    torch.is_tensor(probe_exact_EZ)
                    and int(probe_exact_EZ.numel())
                    and float(probe_exact_EZ.norm().item()) > float(self.vtiny)
                ):
                    Y_perp = probe_exact_EZ - (Z @ (Z.mH @ probe_exact_EZ))
                    denom = max(float(probe_exact_EZ.norm().item()), float(self.vtiny))
                    beta_blind = float(Y_perp.norm().item()) / denom
                    if float(Y_perp.norm().item()) > float(self.vtiny):
                        Q_resp, R_resp = torch.linalg.qr(Y_perp, mode="reduced")
                        if int(R_resp.numel()):
                            rdiag = torch.abs(torch.diagonal(R_resp))
                            dtype_real = probe_exact_EZ.real.dtype if probe_exact_EZ.is_complex() else probe_exact_EZ.dtype
                            rank_tol = max(
                                float(self.vtiny),
                                math.sqrt(float(safe_finfo(dtype_real).eps)) * denom,
                            )
                            response_rank = min(int(response_budget), int((rdiag > rank_tol).sum().item()))
                        if response_rank > 0:
                            Z = torch.cat([Z, Q_resp[:, :response_rank]], dim=1).contiguous()
                            Z, _ = torch.linalg.qr(Z, mode="reduced")
                            basis_source = "exact_augmented"
        try:
            self.state["exact_curvature_live_probe_basis"] = (
                None if not torch.is_tensor(probe_basis) else probe_basis.detach().clone()
            )
            self.state["exact_curvature_live_probe_EZ"] = (
                None if not torch.is_tensor(probe_exact_EZ) else probe_exact_EZ.detach().clone()
            )
            self.state["exact_curvature_live_probe_info"] = dict(probe_exact_info or {})
            self.state["exact_curvature_live_probe_amap_union"] = (
                None if union_amap is None else union_amap.detach().clone()
            )
            self.state["exact_curvature_live_probe_iter"] = int(self.state.get("iter", 0) or 0)
        except Exception:
            pass

        return Z, {
            "U": U,
            "kprev": int(kprev),
            "ksec": int(ksec),
            "krand": int(krand),
            "use_secant_global": bool(use_secant_global),
            "basis_source": basis_source,
            "precomputed_exact_EZ": precomputed_exact_EZ,
            "precomputed_exact_info": precomputed_exact_info,
            "heuristic_rank": int(heuristic_rank),
            "response_rank": int(response_rank),
            "probe_basis": probe_basis,
            "probe_exact_EZ": probe_exact_EZ,
            "probe_exact_info": probe_exact_info,
            "probe_cols": int(0 if probe_basis is None else probe_basis.shape[1]),
            "beta_blind": None if beta_blind is None else float(beta_blind),
            "amap_union": union_amap,
        }

    def _assemble_local_exact_for_basis(
        self,
        *,
        Z: torch.Tensor,
        S_diag: torch.Tensor | None,
        amap_union: torch.Tensor | None = None,
        basis_source: str = "heuristic",
        precomputed_exact_EZ: torch.Tensor | None = None,
        precomputed_exact_info: dict[str, object] | None = None,
        basis_meta_extra: dict[str, object] | None = None,
        update_state: bool = True,
    ) -> tuple[torch.Tensor | None, dict[str, object]]:
        n = int(Z.shape[0])
        union_amap = self._resolve_union_amap(n=n, amap_union=amap_union)
        apply_correction = bool(getattr(self, "exact_curvature_apply_correction", True))
        exact_EZ = None
        exact_info: dict[str, object] = {"used": False, "reason": "disabled"}
        if not apply_correction:
            exact_info = {"used": False, "reason": "correction_disabled"}
        elif torch.is_tensor(precomputed_exact_EZ):
            exact_EZ, exact_info = precomputed_exact_EZ, dict(precomputed_exact_info or {})
        elif self._exact_curvature_ready_for_local_subspace(n=n, amap_union=union_amap):
            exact_EZ, exact_info = _assemble_reduced_exact_correction_columns(
                self,
                Z,
                union_amap=union_amap,
                S_diag_local=S_diag,
                max_batches=getattr(self, "exact_curvature_max_batches", 1),
            )
        exact_info = dict(exact_info or {})
        exact_info.setdefault("used", False)
        exact_info["correction_enabled"] = bool(apply_correction)
        exact_info["basis_source"] = str(basis_source)
        if basis_meta_extra:
            exact_info.update(dict(basis_meta_extra))
        if update_state:
            self.state["exact_curvature_last_info"] = dict(exact_info)
        return exact_EZ, exact_info

    def _exact_curvature_secant_gate_ready(self) -> bool:
        state = self.state
        if not bool(getattr(self, "exact_curvature_secant_gate_enable", True)):
            state["exact_curvature_secant_gate_last_ready"] = None
            state["exact_curvature_secant_gate_last_reason"] = "disabled"
            state["exact_curvature_secant_pairs"] = 0
            state["exact_curvature_secant_median_mismatch"] = None
            state["exact_curvature_secant_median_cosine"] = None
            state["exact_curvature_secant_median_dir_curv_mismatch"] = None
            return True

        secant_summary = self._secant_diag_recent_summary()
        pair_count = int(secant_summary.get("pair_count", 0) or 0)
        med_mismatch = secant_summary.get("median_mismatch", None)
        med_cosine = secant_summary.get("median_cosine", None)
        med_curv_mismatch = secant_summary.get("median_dir_curv_mismatch", None)

        state["exact_curvature_secant_pairs"] = pair_count
        state["exact_curvature_secant_median_mismatch"] = med_mismatch
        state["exact_curvature_secant_median_cosine"] = med_cosine
        state["exact_curvature_secant_median_dir_curv_mismatch"] = med_curv_mismatch

        min_pairs = max(1, int(getattr(self, "exact_curvature_secant_min_pairs", 3) or 3))
        if pair_count < min_pairs:
            state["exact_curvature_secant_gate_last_ready"] = False
            state["exact_curvature_secant_gate_last_reason"] = "insufficient_history"
            return False

        mismatch_thresh = float(getattr(self, "exact_curvature_secant_mismatch_thresh", 0.25) or 0.25)
        if med_mismatch is None or med_mismatch < mismatch_thresh:
            state["exact_curvature_secant_gate_last_ready"] = False
            state["exact_curvature_secant_gate_last_reason"] = "mismatch_too_small"
            return False

        cosine_max = float(getattr(self, "exact_curvature_secant_cosine_max", 0.95) or 0.95)
        curv_thresh = float(getattr(self, "exact_curvature_secant_dir_curv_mismatch_thresh", 0.5) or 0.5)
        poor_alignment = False
        if med_cosine is not None and med_cosine <= cosine_max:
            poor_alignment = True
        if med_curv_mismatch is not None and med_curv_mismatch >= curv_thresh:
            poor_alignment = True
        if not poor_alignment:
            state["exact_curvature_secant_gate_last_ready"] = False
            state["exact_curvature_secant_gate_last_reason"] = "alignment_not_poor"
            return False

        state["exact_curvature_secant_gate_last_ready"] = True
        state["exact_curvature_secant_gate_last_reason"] = "ready"
        return True

    def _exact_curvature_ready_for_local_subspace(self, *, n: int, amap_union: torch.Tensor | None = None) -> bool:
        if not bool(getattr(self, "exact_curvature_enable", False)):
            self.state["exact_curvature_last_reason"] = "disabled"
            return False
        if str(getattr(self, "exact_curvature_mode", "reduced_subspace")).lower() != "reduced_subspace":
            self.state["exact_curvature_last_reason"] = "unsupported_mode"
            return False
        stable_accepts = int(self.state.get("secant_accept_count_since_reset", 0) or 0)
        min_stable = max(0, int(getattr(self, "exact_curvature_min_stable_accepts", 3) or 0))
        if stable_accepts < min_stable:
            self.state["exact_curvature_last_reason"] = "unstable_after_reset"
            return False
        lomj_raw = self.state.get("lam_over_medJ_alg", None)
        lomj = float(lomj_raw) if lomj_raw is not None and math.isfinite(float(lomj_raw)) else 0.0
        lomj_min = float(getattr(self, "exact_curvature_min_lomj", 0.0) or 0.0)
        lomj_max = float(getattr(self, "exact_curvature_max_lomj", float("inf")) or float("inf"))
        if lomj < lomj_min:
            self.state["exact_curvature_last_reason"] = "lomj_too_small"
            return False
        if lomj > lomj_max:
            self.state["exact_curvature_last_reason"] = "lomj_too_large"
            return False
        if not self._exact_curvature_secant_gate_ready():
            sec_reason = self.state.get("exact_curvature_secant_gate_last_reason", None)
            self.state["exact_curvature_last_reason"] = (
                f"secant_{sec_reason}" if sec_reason else "secant_gate_blocked"
            )
            return False
        amap = self._resolve_union_amap(n=int(n), amap_union=amap_union)
        if amap is None:
            self.state["exact_curvature_last_reason"] = "missing_union_map"
            return False
        self.state["exact_curvature_last_reason"] = "ready"
        return True

    def _try_local_subspace_solve(
        self, *, Aop_unscaled, Aop_scaled,
        g_scaled: torch.Tensor, g_unscaled: torch.Tensor,
        S_diag: torch.Tensor | None, D_lm: torch.Tensor, lam: float,
        schur_base,
        amap_union: torch.Tensor | None = None,
    ):
        """
        Local-manifold (subspace) LM solve for the direct path (no global factorization).

        Build a small tangent subspace Z (r << n) in the *solved* geometry from a few
        informative columns (e.g., scaled gradient g', SPLA hinge columns U, and the
        previous accepted step), solve the reduced LM system on that subspace, then
        lift back to the full space and validate. If the step passes strict λ-aware
        checks, return it and skip the dense factorization; otherwise return None so
        the caller proceeds with the standard direct solve.

        Parameters
        ----------
        Aop_unscaled : JTJOperator
            Unscaled Gauss-Newton operator H = JᴴJ (matvec only), used for prediction.
        Aop_scaled : JTJOperator
            Scaled operator H' = S H S in the solved geometry.
        g_scaled : torch.Tensor
            Scaled gradient g' = S g (shape (n,)); RHS in solved coords.
        g_unscaled : torch.Tensor
            Unscaled gradient g = Jᴴr (shape (n,)); used in predicted reduction.
        S_diag : torch.Tensor or None
            Column-scaling diagonal S (length n), or None if no parameter scaling.
        D_lm : torch.Tensor
            Damping diagonal D' in the solved geometry (length n).
        lam : float
            Levenberg-Marquardt damping parameter λ.
        schur_base : SchurJTJ or None
            If a single Schur block is active, used to recover a full local step.

        Returns
        -------
        tuple | None
            (h, its, pred_reduction, h_full_local) on success, where:
            • h : torch.Tensor
                Accepted step in the unscaled parameterization (length n).
            • its : int
                Always 0 (the reduced system is solved directly).
            • pred_reduction : torch.Tensor
                Predicted reduction Δφ̂ = -Re(gᴴh) - ½ hᴴ(JᴴJ)h in unscaled geometry.
            • h_full_local : torch.Tensor or None
                Full (keep+elim) local step if a single Schur block is present; else None.
            Returns None if the subspace cannot be formed or the step fails validation.

        Construction
        ------------
        Z is assembled in solved coordinates from a configurable mix of:
        • the normalized gradient column g'/‖g'‖,
        • a small set of SPLA hinge columns U (already scaled via S),
        • up to k previous accepted steps (mapped into solved coords),
        then QR-orthonormalized and optionally truncated to a target rank r.

        Reduced solve (solved geometry)
        -------------------------------
        Solve (Zᴴ (H' + λ D') Z) α = - Zᴴ g' by a tiny Cholesky (with a small ridge
        if needed), form h' = Z α, and unscale h = S h'.

        Validation
        ----------
        Linear residual (solved geometry):
            relres = || -g' - (H' h' + λ D' h') ||₂ / || g' ||₂ .
        Predicted reduction (unscaled geometry):
            Δφ̂ = - gᴴ h - ½ hᴴ (JᴴJ) h .
        Accept iff (Δφ̂ > 0) and (relres ≤ τ(λ)), with
            τ(λ) = c · (λ/medJ) / (1 + λ/medJ),
        where medJ is the median of diag(JᴴJ) (tracked in state), c∈(0,1] (config),
        and τ is clipped to a small range (e.g., [1e-4, 0.5]).

        Notes
        -----
        • Operates entirely in the same “solved” geometry as the direct path; unscaling
        is applied only to form h and to compute Δφ̂ consistently with acceptance ρ.
        • The approach is complementary to the SPLA predictor: the subspace solve tends
        to help when curvature matters (smaller λ), while the predictor shines when
        λ dominates. Both can be tried before the dense factorization.
        • State is annotated on acceptance with:
            "local_subspace_used", "local_subspace_dim",
            "local_subspace_relres", "local_subspace_tau",
            "local_subspace_components".*
        """
        # Gate
        if not getattr(self, "local_manifold_enable", True): return None
        it = int(self.state.get("iter", 0))
        warmup = max(0, int(getattr(self, "local_manifold_warmup_iters", 0)))
        if it < warmup: return None
        n = int(g_scaled.numel())
        if n < int(getattr(self, "lm_subspace_min_n", 128)): return None

        if self._gate_is_snoozed("lm_subspace"): return None

        # τ(λ) = c * (λ/medJ) / (1 + λ/medJ)
        lomj = self.state.get("lam_over_medJ_alg", None)
        lomj = float(lomj) if lomj is not None and math.isfinite(float(lomj)) else 0.0
        c = float(getattr(self, "lm_subspace_tau_c", 0.6))
        tau = max(1e-4, min(0.5, c * (lomj / (1.0 + lomj))))

        Z, basis_meta = self._build_local_subspace_basis(
            g_scaled=g_scaled,
            S_diag=S_diag,
            amap_union=amap_union,
        )
        if Z is None:
            return None
        rZ = int(Z.shape[1])
        if rZ == 0:
            return None
        union_amap = basis_meta.get("amap_union", None)
        basis_source = str(basis_meta.get("basis_source", "heuristic"))
        precomputed_exact_EZ = basis_meta.get("precomputed_exact_EZ", None)
        precomputed_exact_info = basis_meta.get("precomputed_exact_info", None)
        heuristic_rank = int(basis_meta.get("heuristic_rank", rZ) or rZ)
        response_rank = int(basis_meta.get("response_rank", 0) or 0)
        probe_basis = basis_meta.get("probe_basis", None)
        probe_exact_EZ = basis_meta.get("probe_exact_EZ", None)
        probe_cols = int(basis_meta.get("probe_cols", 0) or 0)
        beta_blind = basis_meta.get("beta_blind", None)
        U = basis_meta.get("U", None)
        krand = int(basis_meta.get("krand", 0) or 0)
        kprev = int(basis_meta.get("kprev", 0) or 0)
        ksec = int(basis_meta.get("ksec", 0) or 0)
        use_secant_global = bool(basis_meta.get("use_secant_global", False))

        # --- Reduced solve in solved geometry: (Zᴴ (H' + λD') Z) α = - Zᴴ g' ---
        A0Z = self._linop_matmat(Aop_scaled, Z)   # (n,r), GN/LM baseline without the exact correction
        AZ  = A0Z + lam * (D_lm.view(-1, 1) * Z)
        ZH = Z.mH
        Hc = ZH @ AZ                              # (r,r)
        rhs = -(ZH @ g_scaled)                    # (r,)
        Hc_sym = 0.5 * (Hc + Hc.mH)
        A0c = ZH @ A0Z
        A0c_sym = 0.5 * (A0c + A0c.mH)
        eta_omega = None
        if (
            torch.is_tensor(probe_basis)
            and torch.is_tensor(probe_exact_EZ)
            and probe_basis.ndim == 2
            and probe_exact_EZ.shape == probe_basis.shape
        ):
            A0Omega = self._linop_matmat(Aop_scaled, probe_basis)
            eta_omega = float(probe_exact_EZ.norm().item()) / max(float(A0Omega.norm().item()), float(self.vtiny))
        basis_meta_extra = {
            "heuristic_rank": int(min(max(heuristic_rank, 0), rZ)),
            "response_rank": int(min(max(response_rank, 0), rZ)),
            "probe_cols": int(probe_cols),
            "beta_blind": None if beta_blind is None else float(beta_blind),
            "eta_omega": None if eta_omega is None else float(eta_omega),
        }

        eye_r = torch.eye(rZ, dtype=Hc.dtype, device=Hc.device)
        alpha_gn = None
        for gn_ridge in (0.0, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7):
            try:
                Lc_gn = torch.linalg.cholesky(Hc_sym + gn_ridge * eye_r)
                alpha_gn = torch.cholesky_solve(rhs.unsqueeze(-1), Lc_gn).squeeze(-1)
                break
            except RuntimeError:
                continue
        if alpha_gn is None:
            return None  # reduced GN baseline solve failed; caller falls back

        exact_EZ, exact_info = self._assemble_local_exact_for_basis(
            Z=Z,
            S_diag=S_diag,
            amap_union=union_amap,
            basis_source=basis_source,
            precomputed_exact_EZ=precomputed_exact_EZ,
            precomputed_exact_info=precomputed_exact_info,
            basis_meta_extra=basis_meta_extra,
            update_state=True,
        )

        alpha = None
        eta_cross = None
        diag_med = float(torch.median(torch.diag(Hc_sym).abs()).item()) if rZ > 0 else float(self.tiny)
        diag_med = max(diag_med, float(self.tiny))
        shift_rel = float(getattr(self, "exact_curvature_shift_rel", 1e-8))
        floor_rel = float(getattr(self, "exact_curvature_eig_floor_rel", 1e-8))
        floor_abs = max(float(self.tiny), floor_rel * diag_med)
        shift_abs = max(0.0, shift_rel * diag_med)

        def _guarded_reduced_solve(Hsym: torch.Tensor):
            evals, Q = torch.linalg.eigh(Hsym)
            eig_min_loc = float(evals.min().item()) if int(evals.numel()) else float("nan")
            neg_count_loc = int((evals < 0).sum().item()) if int(evals.numel()) else 0
            lift_loc = max(0.0, floor_abs - eig_min_loc) + shift_abs
            evals_eff = (evals + lift_loc).clamp_min(floor_abs)
            alpha_loc = Q @ ((Q.mH @ rhs) / evals_eff)
            return alpha_loc, eig_min_loc, neg_count_loc, lift_loc

        alpha_gn_guard, eigmin_gn_guard, negcount_gn_guard, lift_gn_guard = _guarded_reduced_solve(Hc_sym)
        h_gn_s = Z @ alpha_gn
        h_gn = (S_diag * h_gn_s) if (S_diag is not None) else h_gn_s
        h_gn_guard_s = Z @ alpha_gn_guard
        h_gn_guard = (S_diag * h_gn_guard_s) if (S_diag is not None) else h_gn_guard_s
        eta_step_guard = float((h_gn_guard - h_gn).norm().item()) / max(float(h_gn.norm().item()), float(self.vtiny))

        apply_exact_correction = bool(getattr(self, "exact_curvature_apply_correction", True))
        guard_active = bool(getattr(self, "exact_curvature_enable", False)) and (
            torch.is_tensor(probe_basis) or torch.is_tensor(exact_EZ)
        )
        if apply_exact_correction and torch.is_tensor(exact_EZ) and exact_EZ.shape == AZ.shape:
            projected_exact = ZH @ exact_EZ
            Cc = 0.5 * (projected_exact + projected_exact.mH)
            Hc_exact = Hc_sym + Cc
            Hc_exact = 0.5 * (Hc_exact + Hc_exact.mH)
            alpha, eig_min, neg_count, lift = _guarded_reduced_solve(Hc_exact)
            h_exact_s = Z @ alpha
            h_exact = (S_diag * h_exact_s) if (S_diag is not None) else h_exact_s
            corr_norm = float(Cc.norm().item()) if Cc.numel() else 0.0
            base_norm = float(A0c_sym.norm().item()) if A0c_sym.numel() else 0.0
            eta_corr = corr_norm / max(base_norm, float(self.vtiny))
            eta_step_corr = float((h_exact - h_gn_guard).norm().item()) / max(
                float(h_gn_guard.norm().item()),
                float(self.vtiny),
            )
            r0 = int(min(max(heuristic_rank, 0), rZ))
            rq = int(min(max(response_rank, 0), max(rZ - r0, 0)))
            if r0 > 0 and rq > 0:
                cross_block = Z[:, :r0].mH @ exact_EZ[:, r0 : r0 + rq]
                eta_cross = float(cross_block.norm().item()) / max(float(A0c.norm().item()), float(self.vtiny))
            self.state["local_subspace_exact_correction_used"] = True
            self.state["local_subspace_exact_correction_rank"] = int(rZ)
            self.state["local_subspace_exact_correction_shift"] = float(lift)
            self.state["local_subspace_exact_correction_lift"] = float(lift)
            self.state["local_subspace_exact_correction_eigmin"] = float(eig_min)
            self.state["local_subspace_exact_correction_norm"] = float(exact_EZ.norm().item()) if exact_EZ.numel() else 0.0
            self.state["local_subspace_exact_correction_eta_corr"] = float(eta_corr)
            self.state["local_subspace_exact_correction_eta_step"] = float(eta_step_corr)
            self.state["local_subspace_exact_correction_eta_step_guard"] = float(eta_step_guard)
            self.state["local_subspace_exact_correction_eta_step_corr"] = float(eta_step_corr)
            self.state["local_subspace_exact_correction_eta_omega"] = (
                float(eta_omega) if eta_omega is not None else float("nan")
            )
            self.state["local_subspace_exact_correction_beta_blind"] = (
                float(beta_blind) if beta_blind is not None else float("nan")
            )
            self.state["local_subspace_exact_correction_eta_cross"] = (
                float(eta_cross) if eta_cross is not None else float("nan")
            )
            self.state["local_subspace_exact_response_rank"] = int(response_rank)
            self.state["local_subspace_exact_correction_negative_eig_count"] = int(neg_count)
        else:
            alpha = alpha_gn_guard if guard_active else alpha_gn
            self.state["local_subspace_exact_correction_used"] = False
            self.state["local_subspace_exact_correction_rank"] = 0
            self.state["local_subspace_exact_correction_shift"] = float(lift_gn_guard if guard_active else 0.0)
            self.state["local_subspace_exact_correction_lift"] = float(lift_gn_guard if guard_active else 0.0)
            self.state["local_subspace_exact_correction_eigmin"] = float(eigmin_gn_guard if guard_active else float("nan"))
            self.state["local_subspace_exact_correction_norm"] = 0.0
            self.state["local_subspace_exact_correction_eta_corr"] = float("nan")
            self.state["local_subspace_exact_correction_eta_step"] = float("nan")
            self.state["local_subspace_exact_correction_eta_step_guard"] = (
                float(eta_step_guard) if guard_active else float("nan")
            )
            self.state["local_subspace_exact_correction_eta_step_corr"] = float("nan")
            self.state["local_subspace_exact_correction_eta_omega"] = (
                float(eta_omega) if eta_omega is not None else float("nan")
            )
            self.state["local_subspace_exact_correction_beta_blind"] = (
                float(beta_blind) if beta_blind is not None else float("nan")
            )
            self.state["local_subspace_exact_correction_eta_cross"] = float("nan")
            self.state["local_subspace_exact_response_rank"] = int(response_rank)
            self.state["local_subspace_exact_correction_negative_eig_count"] = int(negcount_gn_guard if guard_active else 0)
        exact_info_state = dict(self.state.get("exact_curvature_last_info", {}) or {})
        exact_info_state.update(
            {
                "basis_source": str(basis_source),
                "heuristic_rank": int(min(max(heuristic_rank, 0), rZ)),
                "response_rank": int(min(max(response_rank, 0), rZ)),
                "probe_cols": int(probe_cols),
                "correction_enabled": bool(apply_exact_correction),
                "beta_blind": None if beta_blind is None else float(beta_blind),
                "eta_omega": None if eta_omega is None else float(eta_omega),
                "eta_cross": None if eta_cross is None else float(eta_cross),
            }
        )
        self.state["exact_curvature_last_info"] = exact_info_state

        h_s = Z @ alpha                            # solved coords
        h   = (S_diag * h_s) if (S_diag is not None) else h_s

        # --- Validate (same gates as predictor) ---
        JTJ_h = Aop_unscaled.matvec(h)
        Ehs = exact_EZ @ alpha if (torch.is_tensor(exact_EZ) and exact_EZ.shape == AZ.shape) else None
        pred = (
            -torch.vdot(g_unscaled.reshape(-1), h.reshape(-1))
            - 0.5 * torch.vdot(h.reshape(-1), JTJ_h.reshape(-1))
        ).real
        if torch.is_tensor(Ehs):
            pred = pred - 0.5 * torch.vdot(h_s.reshape(-1), Ehs.reshape(-1)).real

        corr_term = Ehs if torch.is_tensor(Ehs) else 0.0
        r_lin_s = -g_scaled - (Aop_scaled.matvec(h_s) + corr_term + lam * D_lm * h_s)
        relres  = float(r_lin_s.norm() / g_scaled.norm().clamp_min(self.vtiny))

        if torch.isfinite(pred) and (float(pred) > 0.0) and (relres <= tau):
            self.state["local_subspace_used"]   = True
            self.state["local_subspace_dim"]    = rZ
            self.state["local_subspace_relres"] = float(relres)
            self.state["local_subspace_tau"]    = float(tau)
            self.state["lm_strategy_last"] = "local_subspace"
            self.state["lm_strategy_quality_ok"] = True
            self.state["lm_strategy_relres_last"] = float(relres)
            comps = ["g'"] if getattr(self, "lm_subspace_include_grad", True) else []
            if U is not None: comps.append("U")
            if krand > 0: comps.append(f"rand{krand}")
            if kprev > 0 and torch.is_tensor(self.state.get("h_prev", None)): comps.append("h_prev")
            if use_secant_global and torch.is_tensor(self.state.get("_secant_diag_mismatch_prev", None)): comps.append("secant_mis")
            if ksec > 0 and bool(self.state.get("secant_top_segments_last", [])): comps.append("secant_seg")
            if basis_source == "exact_augmented": comps.append(f"esketch{max(1, response_rank)}")
            if bool(self.state.get("local_subspace_exact_correction_used", False)): comps.append("E")
            self.state["local_subspace_components"] = "+".join(comps)
            self.state["local_subspace_basis_source"] = basis_source
            h_full_local = None
            if schur_base is not None:
                try: h_full_local = schur_base.recover_full_step(h)
                except Exception: h_full_local = None
            self._gate_mark_success("lm_subspace")
            return h, 0, pred, h_full_local

        # failure path
        nmf = float(getattr(self, "lm_subspace_near_miss_factor", 1.25))
        near = (relres <= nmf * tau) and (pred > 0.0)
        self._gate_mark_failure("lm_subspace", near_miss=near)

        return None
    # endregion Direct-solve predictor and local manifold subspace

    # -------------------------------------------------------------------------
    # region Small helper routines
    # -------------------------------------------------------------------------
    def _gate_is_snoozed(self, key: str) -> bool:
        it = int(self.state.get("iter", 0))
        until = int(self.state.get(f"{key}_disabled_until", -1))
        if it < until: return True
        # Early re-enable on regime change (λ/medJ moved a lot)
        _lomj_raw = self.state.get("lam_over_medJ_alg", None)
        lomj = float(_lomj_raw) if _lomj_raw is not None and math.isfinite(float(_lomj_raw)) else 0.0
        _lomj0_raw = self.state.get(f"{key}_disabled_lomj", None)
        lomj0 = float(_lomj0_raw) if _lomj0_raw is not None and math.isfinite(float(_lomj0_raw)) else lomj
        if until >= 0 and (lomj0 > 0) and (max(lomj, lomj0)/max(1e-30, min(lomj, lomj0)) >= 4.0):
            self.state[f"{key}_disabled_until"] = -1
            return False
        # Periodic re-probe
        every = int(getattr(self, f"{key}_reprobe_every", 0))
        if until >= 0 and every > 0 and (it - until) >= every:
            self.state[f"{key}_disabled_until"] = -1
        return False

    def _gate_mark_success(self, key: str):
        self.state[f"{key}_consec_fail"] = 0
        self.state[f"{key}_attempts"] = 1 + int(self.state.get(f"{key}_attempts", 0))
        self.state[f"{key}_success"] = 1 + int(self.state.get(f"{key}_success", 0))
        self.state[f"{key}_attempts_iter"] = 1 + int(self.state.get(f"{key}_attempts_iter", 0))
        self.state[f"{key}_success_iter"] = 1 + int(self.state.get(f"{key}_success_iter", 0))

    def _gate_mark_failure(self, key: str, *, near_miss: bool = False):
        self.state[f"{key}_attempts"] = 1 + int(self.state.get(f"{key}_attempts", 0))
        self.state[f"{key}_attempts_iter"] = 1 + int(self.state.get(f"{key}_attempts_iter", 0))
        if near_miss:
            return
        c = 1 + int(self.state.get(f"{key}_consec_fail", 0))
        self.state[f"{key}_consec_fail"] = c
        cap = int(getattr(self, f"{key}_disable_after", 100))
        if c >= cap:
            cool = int(getattr(self, f"{key}_cooldown", 50))
            it = int(self.state.get("iter", 0))
            self.state[f"{key}_disabled_until"] = it + cool
            self.state[f"{key}_disabled_iter"] = it
            _dl_raw = self.state.get("lam_over_medJ_alg", None)
            self.state[f"{key}_disabled_lomj"] = float(_dl_raw) if _dl_raw is not None and math.isfinite(float(_dl_raw)) else 0.0
            self.state[f"{key}_consec_fail"] = 0  # reset after snooze
    # endregion Small helper routines



    # -------------------------------------------------------------------------
    # region Uncertainty quantification (covariance / std errors / confidence intervals)
    # -------------------------------------------------------------------------
    def _uq_get_jtj_operator(self, *, prefer_global: bool = True):
        """Return a (possibly distributed) Gauss–Newton JTJ operator and an index map.

        The returned operator is **unscaled** (no LM damping, no column scaling). It is
        assembled in the optimizer's *flat parameter* coordinates.

        Returns
        -------
        Aop : JTJOperator | None
            Operator with shape (n,n).
        amap : torch.LongTensor | None
            If the operator lives in a strict subset of parameters (e.g. last union solve),
            amap maps operator coordinates -> global flat-parameter indices.
            If the operator is global, amap is None.
        """
        Aop = None
        amap = None

        # Prefer the global operator list (full parameter space) when available.
        ops_global = getattr(self, "_A_ops_global", None)
        if prefer_global and ops_global:
            # ops_global is already a list of global-space JTJOperator blocks.
            Aop = SumJTJ(list(ops_global)) if len(ops_global) != 1 else ops_global[0]
            amap = None

        # Fall back to the last solve's unscaled operator (may be union-local).
        if Aop is None:
            Aop = self.state.get("_Aop_unscaled_sum", None)
            if Aop is None:
                ops = self.state.get("_A_ops_unscaled", None)
                if ops:
                    Aop = SumJTJ(list(ops)) if len(ops) != 1 else ops[0]
            amap = self.state.get("last_bucket_amap", None)

        if Aop is None:
            return None, None

        # Ensure distributed reduction semantics match the LM solves.
        if self._distributed_reduce_enabled():
            Aop = DistributedJTJ(Aop)

        return Aop, amap

    @torch.no_grad()
    def _uq_chisq_and_nobs(self, modules, p_vec: torch.Tensor, *, temperature: float = 0.0):
        """Compute χ² and the number of scalar residuals for (approximate) UQ.

        χ² is computed in the *normalized residual space* t = r/σ using the same robust
        weighting convention as the IRLS/GN assembly (w_rb = ψ(t)/t). For plain L2 this
        reduces to χ² = Σ |t|².

        Returns
        -------
        chisq : torch.Tensor
            Scalar χ² (summed over all providers/batches/modules).
        nobs : int
            Total number of scalar residual entries.
        """
        self._sync_eval_params(modules, p_vec)

        device = p_vec.device
        dtype = p_vec.real.dtype if p_vec.is_complex() else p_vec.dtype
        chisq = torch.zeros((), device=device, dtype=dtype)
        nobs = 0.0

        for rm in modules:
            rm_weight = float(getattr(rm, "weight", 1.0))
            providers = getattr(rm, "providers", [])
            dl = getattr(rm, "dataloader", None)
            for pr in providers:
                uses_dl = (dl is not None) and bool(getattr(pr, "uses_dataloader", True))
                try:
                    pr_scale = float(self._distributed_provider_scale(pr, uses_dataloader=uses_dl))
                except Exception:
                    pr_scale = 1.0
                batch_iter = dl if uses_dl else [None]
                for batch in batch_iter:
                    x, y, y_sigma = rm.get_data_batch(batch, device=device)
                    data_in = (x, y, y_sigma)

                    cache = pr.build_cache(data_in)
                    if cache is None:
                        continue

                    # Some providers expect x/y stored in cache.
                    if x is not None:
                        cache["x"] = x
                    if y is not None:
                        cache["y"] = y

                    r = pr.residuals(cache, (x, y), track_grad=False)
                    if r is None:
                        continue
                    if r.dim() == 1:
                        r = r.unsqueeze(-1)
                    elif r.dim() > 2:
                        r = r.reshape(-1, r.shape[-1])

                    sigma = _fetch_target_sigma(
                        cache,
                        r,
                        opt=self,
                        robust_scale_mode=_provider_robust_scale_mode(rm, pr, self),
                    )
                    importance = _fetch_importance_weights(cache, r)
                    t = r / sigma

                    kind = cache.get("robust_kind", _provider_robust_kind(rm, pr, self))
                    c = cache.get("robust_c", getattr(self, "robust_c", 1.0))
                    eps = float(getattr(self, "robust_eps", 1e-6))
                    _, w_rb = _rho_and_weight(t, kind=kind, c=c, eps=eps)

                    temp_scale = _provider_temperature_scale(rm, pr, float(temperature))
                    chisq = chisq + (rm_weight * pr_scale * temp_scale) * (
                        importance * w_rb * t.abs().square()
                    ).sum()
                    nobs += pr_scale * float(int(t.numel()))

        # Distributed aggregation
        if self._distributed_reduce_enabled():
            chisq_t = chisq.detach().clone()
            torch.distributed.all_reduce(chisq_t, op=torch.distributed.ReduceOp.SUM)
            chisq = chisq_t
            n_t = torch.tensor(float(nobs), device=device, dtype=dtype)
            torch.distributed.all_reduce(n_t, op=torch.distributed.ReduceOp.SUM)
            nobs = float(n_t.item())

        return chisq, int(round(float(nobs)))

    def _uq_batch_score_meat_diag(
        self,
        modules,
        p_vec: torch.Tensor,
        *,
        temperature: float = 0.0,
        max_batches: int | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Approximate sandwich "meat" diagonal from batch score outer products.

        This computes, for each provider-batch unit ``u``, a score vector
        ``s_u = ∂phi_u/∂theta`` via autograd and accumulates ``diag(B) ≈ Σ_u s_u^2``.
        The unit objective is the robust summed loss

            phi_u = w_module * w_temperature * Σ_i rho(t_i).

        Notes
        -----
        - This is a *batch-cluster* diagonal approximation (HC-style), not an
          exact per-observation sandwich estimator.
        - Returned diagonal lives in global flat-parameter coordinates.
        """
        from nestynet.optimizer.gauss_newton_ops import (
            _fetch_importance_weights,
            _fetch_target_sigma,
            _rho_and_weight,
        )

        self._sync_eval_params(modules, p_vec)

        device = p_vec.device
        rdtype = p_vec.real.dtype if p_vec.is_complex() else p_vec.dtype
        meat_diag = torch.zeros(int(p_vec.numel()), device=device, dtype=rdtype)
        n_units = 0.0

        robust_c_default = float(getattr(self, "robust_c", 1.345))
        eps_small = float(getattr(self, "robust_eps", getattr(self, "vtiny", 1e-16)))
        params_tuple = tuple(self.params)

        with torch.enable_grad():
            for p in params_tuple:
                if not p.requires_grad:
                    p.requires_grad_(True)

            for rm in modules:
                rm_weight = float(getattr(rm, "weight", 1.0))
                providers = getattr(rm, "providers", [])
                dl = getattr(rm, "dataloader", None)
                for pr in providers:
                    uses_dl = (dl is not None) and bool(getattr(pr, "uses_dataloader", True))
                    try:
                        pr_scale = float(self._distributed_provider_scale(pr, uses_dataloader=uses_dl))
                    except Exception:
                        pr_scale = 1.0
                    if uses_dl:
                        biter = dl if (max_batches is None) else itertools.islice(dl, int(max_batches))
                    else:
                        biter = [None]

                    for batch in biter:
                        x, y, y_sigma = rm.get_data_batch(batch, device=device)
                        data_in = (x, y, y_sigma)

                        cache = pr.build_cache(data_in)
                        if cache is None:
                            continue
                        if x is not None:
                            cache["x"] = x
                        if y is not None:
                            cache["y"] = y

                        r = pr.residuals(cache, (x, y), track_grad=True)
                        if r is None:
                            continue
                        if r.dim() == 1:
                            r = r.unsqueeze(-1)
                        elif r.dim() > 2:
                            r = r.reshape(-1, r.shape[-1])

                        sigma = _fetch_target_sigma(
                            cache,
                            r,
                            opt=self,
                            robust_scale_mode=_provider_robust_scale_mode(rm, pr, self),
                        )
                        importance = _fetch_importance_weights(cache, r)
                        t = r / sigma
                        kind = cache.get("robust_kind", _provider_robust_kind(rm, pr, self))
                        c = cache.get("robust_c", robust_c_default)
                        rho, _ = _rho_and_weight(t, kind=kind, c=c, eps=eps_small)

                        temp_scale = _provider_temperature_scale(rm, pr, float(temperature))
                        phi_u = (rm_weight * pr_scale * temp_scale) * (
                            importance * rho
                        ).sum()
                        if not bool(torch.isfinite(phi_u).item()):
                            continue

                        grads = torch.autograd.grad(
                            phi_u,
                            params_tuple,
                            retain_graph=False,
                            create_graph=False,
                            allow_unused=True,
                        )

                        g_parts = []
                        for par, g in zip(params_tuple, grads):
                            if g is None:
                                g_parts.append(torch.zeros(par.numel(), device=par.device, dtype=par.dtype))
                            else:
                                g_parts.append(g.reshape(-1))
                        g_flat = torch.cat(g_parts, dim=0).to(device=device)

                        if g_flat.is_complex():
                            meat_diag = meat_diag + (g_flat.conj() * g_flat).real.to(dtype=rdtype)
                        else:
                            meat_diag = meat_diag + (g_flat * g_flat).to(dtype=rdtype)
                        n_units += pr_scale

        if self._distributed_reduce_enabled():
            torch.distributed.all_reduce(meat_diag, op=torch.distributed.ReduceOp.SUM)
            n_t = torch.tensor(float(n_units), device=device, dtype=rdtype)
            torch.distributed.all_reduce(n_t, op=torch.distributed.ReduceOp.SUM)
            n_units = float(n_t.item())

        return meat_diag, int(round(float(n_units)))

    @torch.no_grad()
    def _uq_inverse_diag_lowrank(
        self,
        *,
        matvec,
        diag_pre: torch.Tensor,
        n: int,
        rank: int | None = None,
        oversample: int = 8,
        power_iter: int = 1,
        seed: int = 0,
    ) -> tuple[torch.Tensor, int]:
        """Low-rank + diagonal inverse-diagonal approximation for SPD systems."""
        if int(n) <= 0:
            return torch.zeros(0, device=diag_pre.device, dtype=diag_pre.dtype), 0

        device = diag_pre.device
        dtype = diag_pre.dtype
        rdtype = diag_pre.real.dtype if diag_pre.is_complex() else diag_pre.dtype
        tiny = float(getattr(self, "tiny", 1e-12))

        r_target = int(rank) if rank is not None else min(int(n), max(16, int(math.sqrt(max(int(n), 1)))))
        r_target = max(1, min(int(n), r_target))
        q = min(int(n), r_target + max(0, int(oversample)))
        if q <= 0:
            inv0 = (1.0 / diag_pre.clamp_min(tiny)).real
            return inv0.clamp_min(0.0), 0

        D = diag_pre.detach().to(device=device, dtype=dtype)
        if D.is_complex():
            D = D.real
        D = D.clamp_min(tiny)
        Dinv = 1.0 / D

        def _apply_cols(V: torch.Tensor) -> torch.Tensor:
            if V.dim() == 1:
                return matvec(V)
            cols = []
            for j in range(int(V.shape[1])):
                cols.append(matvec(V[:, j]))
            return torch.stack(cols, dim=1)

        cuda_devices = []
        if hasattr(device, "type") and device.type == "cuda":
            idx = 0 if (getattr(device, "index", None) is None) else int(device.index)
            cuda_devices = [idx]

        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            torch.manual_seed(int(seed))
            if cuda_devices:
                torch.cuda.manual_seed_all(int(seed))

            Omega = torch.randn(int(n), int(q), device=device, dtype=dtype)
            Y = _apply_cols(Omega) - D.unsqueeze(1) * Omega
            for _ in range(max(0, int(power_iter))):
                Y = _apply_cols(Y) - D.unsqueeze(1) * Y

        Yn = float(torch.linalg.norm(Y).item()) if Y.numel() else 0.0
        if (not math.isfinite(Yn)) or (Yn <= tiny):
            inv0 = Dinv.real
            return inv0.clamp_min(0.0), 0

        Q, _ = torch.linalg.qr(Y, mode="reduced")
        if int(Q.numel()) == 0:
            inv0 = Dinv.real
            return inv0.clamp_min(0.0), 0

        RQ = _apply_cols(Q) - D.unsqueeze(1) * Q
        QH = Q.mH if Q.is_complex() else Q.T
        B = QH @ RQ
        BH = B.mH if B.is_complex() else B.T
        B = 0.5 * (B + BH)

        evals, evecs = torch.linalg.eigh(B)
        order = torch.argsort(evals, descending=True)
        evals = evals.index_select(0, order)
        evecs = evecs.index_select(1, order)

        if int(evals.numel()) == 0:
            inv0 = Dinv.real
            return inv0.clamp_min(0.0), 0

        lam_max = float(evals.max().item())
        lam_floor = max(tiny, 1e-10 * lam_max if lam_max > 0.0 else tiny)
        keep = torch.nonzero(evals > lam_floor, as_tuple=True)[0]
        if int(keep.numel()) == 0:
            inv0 = Dinv.real
            return inv0.clamp_min(0.0), 0
        if int(keep.numel()) > r_target:
            keep = keep[:r_target]

        lam = evals.index_select(0, keep).real.clamp_min(tiny)
        U = evecs.index_select(1, keep).to(dtype=dtype)
        V = Q @ U

        DinvV = Dinv.unsqueeze(1) * V
        VH = V.mH if V.is_complex() else V.T
        C = torch.diag((1.0 / lam).to(dtype=dtype)) + (VH @ DinvV)
        CH = C.mH if C.is_complex() else C.T
        C = 0.5 * (C + CH)

        try:
            L = torch.linalg.cholesky(C)
            I = torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
            Cinv = torch.cholesky_solve(I, L)
        except Exception:
            Cinv = torch.linalg.pinv(C)

        tmp = DinvV @ Cinv
        red = (tmp.conj() * DinvV).sum(dim=1).real
        inv_diag = Dinv.real - red
        inv_diag = inv_diag.clamp_min(0.0).to(dtype=rdtype)
        return inv_diag, int(keep.numel())

    @torch.no_grad()
    def estimate_parameter_uncertainty(
        self,
        *,
        modules=None,
        p_vec: torch.Tensor | None = None,
        indices: torch.Tensor | list[int] | None = None,
        refresh_linearization: bool = False,
        lam_for_refresh: float = 0.0,
        method: str = "auto",
        covariance: str | None = None,
        return_cov: bool = False,
        n_probes: int = 64,
        pcg_rtol: float = 1e-6,
        pcg_maxit: int | None = None,
        sandwich_max_batches: int | None = None,
        lowrank_rank: int | None = None,
        lowrank_oversample: int | None = None,
        lowrank_power_iter: int | None = None,
        ridge: float | None = None,
        alpha: float = 0.05,
        sigma2: float | None = None,
        dof: int | None = None,
        temperature: float | None = None,
    ):
        """Estimate parameter covariance / standard errors / confidence intervals.

        This is a **Gauss–Newton / inverse-Hessian** uncertainty estimate:

            Cov(θ) ≈ σ̂² · (Jᴴ W J)⁻¹

        where J is the residual Jacobian, W includes heteroskedastic and/or robust (IRLS)
        weights, and σ̂² is either provided (sigma2) or estimated from χ² / dof.

        Notes on scaling
        ----------------
        Internally, NestyNet's LM assembly normalizes each provider contribution
        by the total number of scalar residuals seen for that contribution, so
        the cached JTJ corresponds to a dataset-wide mean objective. For classic
        least-squares uncertainty (based on a sum over all residuals), this
        routine multiplies the cached JTJ by an *effective* N (the total number
        of scalar residuals seen) so that the returned covariance is on the
        conventional scale independent of batching.

        Parameters
        ----------
        modules : sequence[ResidualsModule] | None
            Modules to evaluate χ² and, if `refresh_linearization=True`, to rebuild JTJ.
            Defaults to `self.residual_modules`.
        p_vec : torch.Tensor | None
            Flat parameter vector at which to report uncertainty. Defaults to current params.
        indices : LongTensor | list[int] | None
            Optional subset of parameter indices (in *global flat* coordinates) for which to
            compute uncertainty. Useful when P is huge.
        refresh_linearization : bool
            If True, performs one extra linearization pass at `p_vec` to refresh the cached
            JTJ operators (does *not* apply the resulting step).
        method : {"auto","dense","hutch","diag","lowrank_diag"}
            - "dense": form dense JTJ (if available) and invert.
            - "hutch"/"diag": Hutchinson estimator for diag((JTJ)⁻¹) using PCG solves.
            - "lowrank_diag": low-rank+diagonal Woodbury approximation of diag((JTJ)⁻¹).
            - "auto": choose dense if available and reasonably small.
        covariance : {"gn","sandwich_diag"} | None
            - "gn": classical Gauss-Newton covariance, ``sigma2 * diag((JTJ)^-1)``.
            - "sandwich_diag": HC-style diagonal sandwich estimate using batch score
              outer-products as the "meat" term.
            - None: use optimizer default ``uq_covariance_default``.
        return_cov : bool
            If True and method resolves to dense, include the full covariance matrix
            (for ``covariance="sandwich_diag"``, this uses a diagonal meat matrix).
        n_probes : int
            Number of Hutchinson probe vectors for diagonal estimation.
        pcg_rtol, pcg_maxit :
            PCG controls for Hutchinson solves.
        sandwich_max_batches : int | None
            Optional cap on batches per provider when building sandwich score units.
        lowrank_rank, lowrank_oversample, lowrank_power_iter :
            Controls for ``method="lowrank_diag"``. If omitted, optimizer defaults
            (``uq_lowrank_*``) are used.
        ridge : float | None
            Optional ridge added to JTJ for numerical stability. If None, a small adaptive
            ridge is chosen from the median diagonal.
        alpha : float
            Two-sided CI level uses (1-alpha). Default 0.05 -> 95% CI.
        sigma2 : float | None
            Noise variance scale σ̂². If None, estimated from χ²/dof.
        dof : int | None
            Degrees of freedom. If None, uses (nobs - nparams_selected).
        temperature : float | None
            If provided, used when computing χ² (mirrors acceptance loss temperature).

        Returns
        -------
        dict with keys:
            p, indices, nobs, dof, chisq, sigma2,
            cov (optional), cov_diag, stderr, ci_low, ci_high,
            method, ridge
        """
        modules = self.residual_modules if modules is None else modules
        p_vec = self._flat_params().detach() if p_vec is None else p_vec.detach()
        device, dtype = p_vec.device, p_vec.dtype
        if covariance is None:
            covariance = str(getattr(self, "uq_covariance_default", "gn"))
        if sandwich_max_batches is None:
            sandwich_max_batches = getattr(self, "uq_sandwich_max_batches", None)
        if lowrank_rank is None:
            lowrank_rank = getattr(self, "uq_lowrank_rank", None)
        if lowrank_oversample is None:
            lowrank_oversample = int(getattr(self, "uq_lowrank_oversample", 8))
        if lowrank_power_iter is None:
            lowrank_power_iter = int(getattr(self, "uq_lowrank_power_iter", 1))

        # Optionally refresh the cached JTJ at p_vec.
        if refresh_linearization:
            p_h = p_vec.clone()
            p_h_lin = p_vec.clone()
            # iteration=0 disables linear refinement side effects.
            self._blockwise_lm_update(
                p_h, p_h_lin, float(lam_for_refresh),
                h_prev=None, allow_gauss_seidel=True,
                iteration=0, lam_LM=float(lam_for_refresh), g_extra_full=None,
            )
            # keep live params consistent with requested p_vec
            self._copy_into_params(self.params, p_vec)

        # Grab an operator. Prefer global (full) operator when available.
        Aop, amap = self._uq_get_jtj_operator(prefer_global=True)
        if Aop is None:
            raise RuntimeError(
                "No cached JTJ operator is available. Run at least one LM step (or set refresh_linearization=True)."
            )

        # If the cached operator is local (union) but the user asked for global indices, map if possible.
        if (amap is not None) and (int(Aop.shape[0]) == int(amap.numel())):
            op_global_indices = amap.to(device=device, dtype=torch.long)
        else:
            op_global_indices = None

        # Optional subset selection (always in GLOBAL flat coordinates)
        sel = None
        sel_global = None
        if indices is not None:
            sel = indices
            if not torch.is_tensor(sel):
                sel = torch.tensor(list(sel), device=device, dtype=torch.long)
            else:
                sel = sel.to(device=device, dtype=torch.long)
            sel_global = sel

            if op_global_indices is not None:
                # operator is union-local: translate global -> local positions
                # build map {global_idx -> local_pos}
                mapping = {int(v): i for i, v in enumerate(op_global_indices.tolist())}
                local_pos = [mapping[int(v)] for v in sel.tolist() if int(v) in mapping]
                if len(local_pos) != int(sel.numel()):
                    missing = [int(v) for v in sel.tolist() if int(v) not in mapping]
                    raise RuntimeError(
                        f"Requested indices include parameters not present in the cached operator (missing {len(missing)}). "
                        "Use refresh_linearization=True with a global solve, or omit indices."
                    )
                sel_local = torch.tensor(local_pos, device=device, dtype=torch.long)
                A_use = SelectJTJ(Aop, sel_local)
                p_use = p_vec.index_select(0, sel)
            else:
                # operator is global: select directly
                A_use = SelectJTJ(Aop, sel)
                p_use = p_vec.index_select(0, sel)
        else:
            A_use = Aop
            if op_global_indices is not None:
                sel_global = op_global_indices
                p_use = p_vec.index_select(0, sel_global)
            else:
                p_use = p_vec

        n_params = int(A_use.shape[0])

        # χ², Nobs, dof, σ²
        if temperature is None:
            temperature = float(self.state.get("obs_temperature", 0.0)) if ("obs_temperature" in self.state) else 0.0
        chisq_t, nobs = self._uq_chisq_and_nobs(modules, p_vec, temperature=float(temperature))

        if dof is None:
            dof = max(int(nobs) - int(n_params), 1)
        if sigma2 is None:
            sigma2 = float((chisq_t / max(dof, 1)).item())

        # Convert cached (mean-scaled) JTJ into an SSE-scaled JTJ by multiplying by Nobs.
        # This is exact when each module uses a single full-dataset batch.
        jtj_scale = float(max(int(nobs), 1))

        # Adaptive ridge if none provided
        if ridge is None:
            try:
                d = A_use.diag().detach()
                if self._distributed_reduce_enabled():
                    # A_use.diag() already all_reduced when wrapped, but keep defensive
                    pass
                med = float(d.median().clamp_min(self.tiny).item())
                ridge = float(self.tiny * med * jtj_scale)
            except Exception:
                ridge = float(self.tiny)

        # Choose method
        have_dense = bool(getattr(A_use, "has_dense", False))
        n = n_params
        chosen = str(method).lower()
        if chosen == "lowrank":
            chosen = "lowrank_diag"
        if chosen == "auto":
            # Dense inversion becomes unreasonable quickly; keep a conservative threshold.
            chosen = "dense" if (have_dense and n <= int(getattr(self, "uq_dense_max", 2048))) else "hutch"
        if chosen == "diag":
            chosen = "hutch"
        if chosen not in {"dense", "hutch", "lowrank_diag"}:
            raise ValueError(f"Unknown uncertainty method '{method}'. Expected auto|dense|hutch|diag|lowrank_diag.")

        cov_mode = str(covariance).lower()
        if cov_mode in {"gn", "gauss_newton", "default"}:
            cov_mode = "gn"
        elif cov_mode in {"sandwich", "sandwich_diag", "robust"}:
            cov_mode = "sandwich_diag"
        else:
            raise ValueError(f"Unknown covariance mode '{covariance}'. Expected gn|sandwich_diag.")

        # Common diagonal preconditioner for PCG (on the SSE-scaled system)
        diag_pre = None
        try:
            dpre = A_use.diag().detach() * jtj_scale
            if dpre.is_complex():
                dpre = dpre.real
            diag_pre = (dpre + float(ridge)).clamp_min(self.tiny)
        except Exception:
            diag_pre = None

        # Helper matvec for the SSE-scaled regularized system
        def _mv(v: torch.Tensor) -> torch.Tensor:
            y = A_use.matvec(v) if hasattr(A_use, "matvec") else A_use.mv(v)
            y = y * jtj_scale
            if ridge and ridge != 0.0:
                y = y + ridge * v
            return y

        cov = None
        cov_diag = None
        H_inv = None
        inv_diag = None
        lowrank_rank_used = 0

        if chosen == "dense":
            H = materialize_dense(A_use)
            if H is None:
                # fall back
                chosen = "hutch"
            else:
                H = H * jtj_scale
                if ridge and ridge != 0.0:
                    H = H + ridge * torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
                try:
                    L = torch.linalg.cholesky(H)
                    H_inv = torch.cholesky_inverse(L)
                except Exception:
                    H_inv = torch.linalg.pinv(H)
                d = torch.diag(H_inv)
                inv_diag = d.real if d.is_complex() else d

        if chosen == "hutch":
            # Hutchinson diagonal estimator of (H)^{-1}, then scale by sigma2.
            if pcg_maxit is None:
                pcg_maxit = int(getattr(self, "uq_pcg_maxit", 500))

            # Preconditioner: inverse diagonal
            M_inv = None
            if diag_pre is not None:
                M_inv = (1.0 / diag_pre).to(device=device, dtype=dtype)

            # Rademacher probes
            seed = int(self.state.get("uq_seed", 0))
            devices = []
            if hasattr(device, 'type') and device.type == 'cuda':
                idx = 0 if (getattr(device, 'index', None) is None) else int(device.index)
                devices = [idx]

            acc = torch.zeros(n, device=device, dtype=dtype)
            with torch.random.fork_rng(devices=devices, enabled=True):
                torch.manual_seed(seed)
                if hasattr(device, 'type') and device.type == 'cuda':
                    try:
                        torch.cuda.manual_seed_all(seed)
                    except Exception:
                        pass

                for _ in range(int(n_probes)):
                    z = torch.empty(n, device=device, dtype=p_vec.real.dtype if p_vec.is_complex() else p_vec.dtype).bernoulli_(0.5)
                    z = z.mul_(2.0).add_(-1.0).to(dtype=dtype)  # {+1,-1}
                    x = self._pcg(
                        matvec=_mv,
                        b=z,
                        n=n,
                        x0=None,
                        M_inv=M_inv,
                        rtol=float(pcg_rtol),
                        maxit=int(pcg_maxit),
                        verbose=False,
                    )
                    acc.add_(z * x)

            inv_diag = (acc / max(int(n_probes), 1)).real
            inv_diag = inv_diag.clamp_min(0.0)  # numerical guard

        if chosen == "lowrank_diag":
            if diag_pre is None:
                raise RuntimeError("lowrank_diag requires operator.diag() to be available.")
            inv_diag, lowrank_rank_used = self._uq_inverse_diag_lowrank(
                matvec=_mv,
                diag_pre=diag_pre.to(device=device),
                n=int(n),
                rank=lowrank_rank,
                oversample=lowrank_oversample,
                power_iter=lowrank_power_iter,
                seed=int(self.state.get("uq_seed", 0)) + 913,
            )

        if inv_diag is None:
            raise RuntimeError("Failed to compute inverse diagonal for uncertainty estimation.")

        inv_diag = inv_diag.to(device=device, dtype=(p_vec.real.dtype if p_vec.is_complex() else p_vec.dtype)).clamp_min(0.0)
        effective_cov = cov_mode
        sandwich_units = 0
        meat_diag = None
        hc1_factor = float(max(int(nobs), 1) / max(int(dof), 1))

        if cov_mode == "sandwich_diag":
            try:
                meat_full, sandwich_units = self._uq_batch_score_meat_diag(
                    modules,
                    p_vec,
                    temperature=float(temperature),
                    max_batches=sandwich_max_batches,
                )
                if sel_global is not None:
                    meat_diag = meat_full.index_select(0, sel_global)
                else:
                    meat_diag = meat_full
                meat_diag = meat_diag.clamp_min(0.0) * hc1_factor

                if int(sandwich_units) <= 0:
                    raise RuntimeError("No score units available for sandwich estimator.")

                if H_inv is not None:
                    Hinv_sq = (H_inv.conj() * H_inv).real
                    cov_diag = Hinv_sq @ meat_diag
                    if return_cov:
                        Bd = torch.diag(meat_diag.to(dtype=H_inv.dtype, device=H_inv.device))
                        HinvH = H_inv.mH if H_inv.is_complex() else H_inv.T
                        cov = H_inv @ Bd @ HinvH
                else:
                    cov_diag = (inv_diag * inv_diag) * meat_diag
                    cov = None
            except Exception:
                effective_cov = "gn_fallback"
                cov_diag = inv_diag * float(sigma2)
                cov = (H_inv * float(sigma2)) if (H_inv is not None and return_cov) else None
                meat_diag = None
                sandwich_units = 0
        else:
            cov_diag = inv_diag * float(sigma2)
            cov = (H_inv * float(sigma2)) if (H_inv is not None and return_cov) else None

        cov_diag = cov_diag.real.clamp_min(0.0)

        # Standard errors + CIs
        stderr = torch.sqrt(cov_diag.clamp_min(0.0))
        try:
            from torch.distributions import Normal
            zcrit = float(Normal(0.0, 1.0).icdf(torch.tensor(1.0 - float(alpha) / 2.0)).item())
        except Exception:
            zcrit = 1.96

        ci_low = p_use - zcrit * stderr
        ci_high = p_use + zcrit * stderr

        out = {
            "p": p_use.detach().clone(),
            "indices": sel_global.detach().clone() if sel_global is not None else None,
            "nobs": int(nobs),
            "dof": int(dof),
            "chisq": float(chisq_t.item()),
            "sigma2": float(sigma2),
            "method": str(chosen),
            "covariance": str(effective_cov),
            "ridge": float(ridge),
            "cov_diag": cov_diag.detach().clone(),
            "stderr": stderr.detach().clone(),
            "ci_low": ci_low.detach().clone(),
            "ci_high": ci_high.detach().clone(),
            "lowrank_rank": int(lowrank_rank_used),
            "sandwich_units": int(sandwich_units),
            "sandwich_hc1_factor": float(hc1_factor),
            "meat_diag": None if meat_diag is None else meat_diag.detach().clone(),
        }
        if return_cov and (cov is not None):
            out["cov"] = cov.detach().clone()
        else:
            out["cov"] = None

        return out
    # endregion Uncertainty quantification
