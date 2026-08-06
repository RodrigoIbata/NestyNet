# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Recycling, route pilots, watchdogs, and PCG retry control for SPLA."""

from __future__ import annotations

import math
import time
from typing import Optional

import torch

from nestynet.optimizer.predictive_lm.spla_types import (
    CoarseSpace,
    _HardSchurBasePilot,
    _SPLAOneStepProbe,
)

Tensor = torch.Tensor


class _SPLARoutingMixin:
    """Private implementation mixin for SPLA route execution and recycling."""

    def _spla_record_coarse_space(self, coarse: Optional[CoarseSpace]) -> None:
        try:
            if coarse is None:
                self.state.pop("_spla_coarse_space", None)
                return
            self.state["_spla_coarse_space"] = coarse
            self._spla_stage_recycle_from_coarse(coarse)
            self.state["spla_coarse_rank"] = int(coarse.Z.shape[1])
            self.state["spla_coarse_source"] = coarse.source
            if torch.is_tensor(coarse.theta) and coarse.theta.numel() > 0:
                self.state["spla_coarse_theta_max"] = float(coarse.theta.real.max().item())
                self.state["spla_coarse_theta_min"] = float(coarse.theta.real.min().item())
        except Exception:
            pass

    def _spla_clear_pending_recycle(self) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        for key in (
            "_spla_pending_coarse_space",
            "_spla_pending_coarse_n",
            "_spla_recycle_Z_pending",
            "_spla_recycle_n_pending",
        ):
            state.pop(key, None)

    def _spla_clear_accepted_recycle(self, reason: Optional[str] = None) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        for key in (
            "_spla_recycled_coarse_space",
            "_spla_recycle_Z",
            "_spla_recycle_n",
            "_spla_recycle_total_parameters",
            "_spla_recycle_metadata",
            "_spla_recycle_h_prev",
            "_spla_recycle_h_prev_space",
            "_spla_recycle_Z_space",
        ):
            state.pop(key, None)
        state["spla_recycle_stored_rank"] = 0
        state["spla_recycle_last_publish"] = "cleared"
        if reason is not None:
            state["spla_recycle_clear_reason"] = str(reason)

    def _spla_recycle_storage_enabled(self) -> bool:
        """Whether accepted-step recycle storage should be maintained."""
        return bool(getattr(self, "spla_recycle_enable", True)) or bool(
            getattr(self, "spla_optimistic_proposal_recycle_enable", False)
        )

    def _spla_optimistic_proposal_recycle_enabled(self) -> bool:
        """Whether broad optimistic Ritz proposals may consume accepted recycle storage."""
        return bool(getattr(self, "spla_recycle_enable", True)) or bool(
            getattr(self, "spla_optimistic_proposal_recycle_enable", False)
        )

    def _spla_optimistic_bootstrap_active(self) -> bool:
        """Whether early easy-pilot skips should yield to cheap optimistic seeding."""
        try:
            steps = max(0, int(getattr(self, "spla_optimistic_bootstrap_steps", 0) or 0))
        except Exception:
            steps = 0
        if steps <= 0:
            return False
        try:
            iter_i = int(self.state.get("iter", 0) or 0)
        except Exception:
            iter_i = 0
        active = bool(
            iter_i < steps
            and bool(getattr(self, "spla_optimistic_enable", True))
            and bool(getattr(self, "spla_optimistic_cheap_first_line_enable", True))
            and bool(getattr(self, "spla_optimistic_proposal_recycle_enable", False))
        )
        if isinstance(getattr(self, "state", None), dict):
            self.state["spla_optimistic_bootstrap_steps"] = int(steps)
            self.state["spla_optimistic_bootstrap_active"] = bool(active)
        return active

    def _spla_stage_recycle_from_coarse(self, coarse: Optional[CoarseSpace]) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict) or not self._spla_recycle_storage_enabled():
            return
        if coarse is None or not torch.is_tensor(coarse.Z) or coarse.Z.dim() != 2 or coarse.Z.numel() == 0:
            return
        try:
            rank = int(coarse.Z.shape[1])
            cap = max(0, int(getattr(self, "spla_coarse_rank", rank) or rank))
            if cap > 0 and rank > cap:
                Z = coarse.Z[:, :cap].detach().clone().contiguous()
                theta = coarse.theta[:cap].detach().clone().contiguous() if torch.is_tensor(coarse.theta) else None
            else:
                Z = coarse.Z.detach().clone().contiguous()
                theta = coarse.theta.detach().clone().contiguous() if torch.is_tensor(coarse.theta) else None
            Z_parameter = self._spla_solve_to_parameter_Z(Z)
            if Z_parameter is None:
                Z_parameter = Z
                coord_space = "solve"
            else:
                coord_space = "parameter"
            metadata = dict(coarse.metadata or {})
            metadata["n"] = int(Z.shape[0])
            metadata["coordinate_space"] = coord_space
            metadata["solve_n"] = int(Z.shape[0])
            metadata["total_parameters"] = int(Z_parameter.shape[0])
            metadata["staged_iter"] = int(state.get("iter", 0) or 0)
            metadata["recycle_source"] = str(coarse.source)
            metadata["recycle_component_sources"] = tuple(metadata.get("component_sources", ()) or ())
            if torch.is_tensor(theta) and theta.numel() > 0:
                metadata["theta_min"] = float(theta.real.min().item())
                metadata["theta_max"] = float(theta.real.max().item())
            state["_spla_pending_coarse_space"] = CoarseSpace(
                Z=Z_parameter,
                AZ=torch.empty_like(Z_parameter),
                theta=theta,
                source=f"{coarse.source}+pending",
                metadata=metadata,
            )
            state["_spla_pending_coarse_n"] = int(Z.shape[0])
        except Exception:
            pass

    def _spla_publish_accepted_recycle(self, h_prev: Optional[Tensor] = None) -> None:
        state = getattr(self, "state", None)
        if not isinstance(state, dict) or not self._spla_recycle_storage_enabled():
            self._spla_clear_pending_recycle()
            return

        coarse = state.pop("_spla_pending_coarse_space", None)
        coarse_n = state.pop("_spla_pending_coarse_n", None)
        z_pending = state.pop("_spla_recycle_Z_pending", None)
        z_pending_n = state.pop("_spla_recycle_n_pending", None)
        cols: list[Tensor] = []
        records: list[dict[str, object]] = []
        n_ref: Optional[int] = None

        if isinstance(coarse, CoarseSpace) and torch.is_tensor(coarse.Z) and coarse.Z.dim() == 2 and coarse.Z.numel() > 0:
            md = dict(coarse.metadata or {})
            coord_space = str(md.get("coordinate_space", "solve") or "solve")
            solve_n = int(md.get("solve_n", coarse_n if coarse_n is not None else coarse.Z.shape[0]) or coarse.Z.shape[0])
            n_ref = solve_n
            if coarse_n is None or int(coarse_n) == solve_n:
                state["_spla_recycled_coarse_space"] = coarse
                if coord_space == "parameter":
                    cols.append(coarse.Z.detach())
                else:
                    Z_parameter = self._spla_solve_to_parameter_Z(coarse.Z)
                    cols.append((Z_parameter if Z_parameter is not None else coarse.Z).detach())
                records.append(
                    {
                        "source": "accepted_coarse",
                        "rank": int(coarse.Z.shape[1]),
                        "coarse_source": str(md.get("recycle_source", coarse.source)),
                        "component_sources": tuple(md.get("recycle_component_sources", ()) or ()),
                        "theta_min": md.get("theta_min", None),
                        "theta_max": md.get("theta_max", None),
                        "coordinate_space": "parameter",
                    }
                )

        if torch.is_tensor(z_pending) and z_pending.dim() == 2 and z_pending.numel() > 0:
            zn = int(z_pending.shape[0])
            if (n_ref is None or zn == n_ref) and (z_pending_n is None or int(z_pending_n) == zn):
                n_ref = zn if n_ref is None else n_ref
                Z_parameter = self._spla_solve_to_parameter_Z(z_pending)
                cols.append((Z_parameter if Z_parameter is not None else z_pending).detach())
                records.append(
                    {
                        "source": "accepted_pcg",
                        "rank": int(z_pending.shape[1]),
                        "coordinate_space": "parameter",
                    }
                )

        if torch.is_tensor(h_prev) and h_prev.dim() == 1 and h_prev.numel() > 0:
            hn = int(h_prev.numel())
            total = int(getattr(self, "total_parameters", hn) or hn)
            if n_ref is None or hn == n_ref or hn == total:
                n_ref = hn if n_ref is None else n_ref
                state["_spla_recycle_h_prev"] = h_prev.detach().clone().contiguous()
                state["_spla_recycle_h_prev_space"] = "parameter"

        if not cols:
            if n_ref is None:
                state["spla_recycle_last_publish"] = "empty"
            elif torch.is_tensor(h_prev):
                state["spla_recycle_last_publish"] = "accepted_step_only"
            return

        try:
            Z = torch.cat([c.to(device=cols[0].device, dtype=cols[0].dtype) for c in cols], dim=1)
            Z = torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
            norms = torch.linalg.vector_norm(Z, dim=0)
            keep = torch.nonzero(norms > 10.0 * self.vtiny, as_tuple=False).flatten()
            if keep.numel() == 0:
                state["spla_recycle_last_publish"] = "empty"
                return
            Z = Z.index_select(1, keep)
            Q, R = torch.linalg.qr(Z, mode="reduced")
            diag = torch.diagonal(R).abs()
            if diag.numel() > 0:
                thresh = max(100.0 * self.vtiny, float(diag.max().item()) * 1e-10)
                keep = torch.nonzero(diag > thresh, as_tuple=False).flatten()
                if keep.numel() > 0:
                    Q = Q.index_select(1, keep)
            cap = max(0, int(getattr(self, "spla_recycle_k", int(Q.shape[1])) or int(Q.shape[1])))
            if cap > 0 and int(Q.shape[1]) > cap:
                Q = Q[:, :cap].contiguous()
            state["_spla_recycle_Z"] = Q.detach().clone().contiguous()
            state["_spla_recycle_n"] = int(Q.shape[0])
            state["_spla_recycle_total_parameters"] = int(Q.shape[0])
            state["_spla_recycle_Z_space"] = "parameter"
            state["_spla_recycle_metadata"] = {
                "records": tuple(dict(r) for r in records),
                "published_iter": int(state.get("iter", 0) or 0),
                "coordinate_space": "parameter",
                "stored_rank": int(Q.shape[1]),
            }
            state["spla_recycle_stored_rank"] = int(Q.shape[1])
            state["spla_recycle_last_publish"] = "accepted"
        except Exception as exc:
            state["spla_recycle_last_publish"] = f"failed:{type(exc).__name__}"

    def _spla_compatible_recycle_matrix(self, X: object, n: int, device: torch.device, dtype: torch.dtype) -> Optional[Tensor]:
        if not torch.is_tensor(X) or X.dim() != 2 or X.numel() == 0:
            return None
        if int(X.shape[0]) != int(n):
            return None
        return X.to(device=device, dtype=dtype)

    def _spla_localize_and_scale_U(self, U: Tensor, n: int, *, U_in_solve_space: bool = False) -> Optional[Tensor]:
        """Map a global SPLA basis into the current linear-system coordinates."""
        if not torch.is_tensor(U) or U.numel() == 0:
            return None
        idx = None
        try:
            blocks = getattr(self, "_blocks_current", None)
            if blocks:
                for (_A_loc, amap_union) in reversed(blocks):
                    if int(amap_union.numel()) == int(n):
                        idx = amap_union.to(device=U.device, dtype=torch.long)
                        break
        except Exception:
            idx = None
        if (not U_in_solve_space) and idx is not None and U.shape[0] != int(n):
            U = U.index_select(0, idx)
        if not U_in_solve_space:
            U = self._spla_scale_U_to_solve_space(U)
        if U.shape[0] != int(n):
            return None
        return torch.nan_to_num(U, nan=0.0, posinf=0.0, neginf=0.0).contiguous()

    def _spla_localize_and_scale_Z(self, Z: Tensor, n: int, *, Z_in_solve_space: bool = False) -> Optional[Tensor]:
        """Map parameter-displacement coarse directions into solved coordinates."""
        if not torch.is_tensor(Z) or Z.numel() == 0:
            return None
        original_rows = int(Z.shape[0])
        idx = None
        try:
            blocks = getattr(self, "_blocks_current", None)
            if blocks:
                for (_A_loc, amap_union) in reversed(blocks):
                    if int(amap_union.numel()) == int(n):
                        idx = amap_union.to(device=Z.device, dtype=torch.long)
                        break
        except Exception:
            idx = None
        if idx is None:
            try:
                idx = self._spla_current_solve_amap(n, Z.device)
            except Exception:
                idx = None
        scale_diag = None
        if not Z_in_solve_space:
            Sdiag = getattr(self, "_last_S_diag", None)
            if torch.is_tensor(Sdiag):
                Sdiag = Sdiag.to(device=Z.device).real.reshape(-1)
                if int(Sdiag.numel()) == original_rows:
                    scale_diag = Sdiag
                elif int(Sdiag.numel()) == int(n):
                    scale_diag = Sdiag
        if (not Z_in_solve_space) and idx is not None and Z.shape[0] != int(n):
            if idx.numel() > 0 and int(idx.max().item()) >= int(Z.shape[0]):
                return None
            Z = Z.index_select(0, idx)
            if torch.is_tensor(scale_diag) and int(scale_diag.numel()) == original_rows:
                scale_diag = scale_diag.index_select(0, idx)
        if not Z_in_solve_space:
            if torch.is_tensor(scale_diag) and int(scale_diag.numel()) == int(Z.shape[0]):
                scale = scale_diag.reshape(-1, 1).clamp_min(self.tiny).to(dtype=Z.dtype)
                Z = Z / scale
        if Z.shape[0] != int(n):
            return None
        return torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).contiguous()

    def _spla_solve_to_parameter_Z(self, Z: Tensor) -> Optional[Tensor]:
        """Store solve-coordinate directions as global parameter displacements."""
        if not torch.is_tensor(Z) or Z.dim() != 2 or Z.numel() == 0:
            return None
        n = int(Z.shape[0])
        device = Z.device
        total = int(getattr(self, "total_parameters", n) or n)
        solve_amap = None
        try:
            solve_amap = self._spla_current_solve_amap(n, device)
        except Exception:
            solve_amap = None

        Sdiag = getattr(self, "_last_S_diag", None)
        scale_diag = None
        if torch.is_tensor(Sdiag):
            Sflat = Sdiag.to(device=device).real.reshape(-1)
            if int(Sflat.numel()) == n:
                scale_diag = Sflat
            elif solve_amap is not None and int(Sflat.numel()) > int(solve_amap.max().item() if solve_amap.numel() else -1):
                scale_diag = Sflat.index_select(0, solve_amap.to(device=device, dtype=torch.long))
                total = max(total, int(Sflat.numel()))
            else:
                total = max(total, int(Sflat.numel()))
        Z_param_local = Z
        if torch.is_tensor(scale_diag) and int(scale_diag.numel()) == n:
            Z_param_local = Z_param_local * scale_diag.reshape(-1, 1).clamp_min(self.tiny).to(dtype=Z.dtype)
        Z_param_local = torch.nan_to_num(Z_param_local, nan=0.0, posinf=0.0, neginf=0.0)

        if solve_amap is not None and int(solve_amap.numel()) == n:
            solve_amap = solve_amap.to(device=device, dtype=torch.long).reshape(-1)
            if solve_amap.numel() > 0:
                total = max(total, int(solve_amap.max().item()) + 1)
            if total != n or not bool(torch.equal(solve_amap, torch.arange(n, device=device, dtype=torch.long))):
                Z_full = torch.zeros(total, int(Z.shape[1]), dtype=Z.dtype, device=device)
                Z_full.index_copy_(0, solve_amap, Z_param_local)
                return Z_full.contiguous()
        if int(Z_param_local.shape[0]) == total:
            return Z_param_local.contiguous()
        if total == n:
            return Z_param_local.contiguous()
        return None

    def _spla_unwrap_candidate(self, candidate, *, track: bool):
        stats = None
        x_val = candidate
        if isinstance(candidate, (tuple, list)):
            x_val = candidate[0]
            stats = candidate[1] if len(candidate) > 1 else None
        if stats is None and track and torch.is_tensor(x_val):
            stats = (
                torch.tensor(-1, dtype=torch.long, device=x_val.device),
                torch.tensor(float("nan"), dtype=x_val.dtype, device=x_val.device),
            )
        return x_val, stats

    @torch.no_grad()
    def _spla_candidate_metrics(self, A_mv, b: Tensor, x: Tensor) -> tuple[float, float]:
        try:
            Ax = A_mv(x)
            relres = float(torch.linalg.vector_norm(b - Ax) / torch.linalg.vector_norm(b).clamp_min(float(getattr(self, "vtiny", 1e-30))))
            q = 0.5 * torch.vdot(x.reshape(-1), Ax.reshape(-1)).real - torch.vdot(x.reshape(-1), b.reshape(-1)).real
            return relres, float(q.item())
        except Exception:
            return float("inf"), float("inf")

    def _spla_candidate_is_acceptable(self, A_mv, b: Tensor, x: Tensor, rtol_eff: float) -> bool:
        if not torch.is_tensor(x) or not bool(torch.isfinite(x).all().item()):
            return False
        relres, q = self._spla_candidate_metrics(A_mv, b, x)
        ok = bool(math.isfinite(relres) and math.isfinite(q) and q < 0.0 and relres <= max(10.0 * float(rtol_eff), 1e-1))
        if ok:
            # Deflated/coarse-corrected candidates return the *projected*
            # PCG residual in their (its, res) stats, which is not the
            # residual of the original damped system.  Stash the exact
            # original-system value (just computed) so _pcg can report it
            # instead of mislabeling the projected one.
            self.state["spla_final_relres_exact"] = float(relres)
        return ok

    @staticmethod
    def _spla_residual_debt_value(relres: float, rtol: float) -> float:
        try:
            rel = float(relres)
            tol = float(rtol)
        except Exception:
            return float("nan")
        if not (math.isfinite(rel) and math.isfinite(tol)) or tol <= 0.0:
            return float("nan")
        return float(math.log10(max(1.0, rel / max(tol, 1.0e-300))))

    def _spla_record_inexact_model_decrease(
        self,
        b: Tensor,
        x: Tensor,
        residual: Tensor,
    ) -> None:
        """Record the corrected inexact LM model decrease for the returned step.

        The linear solve is A_lambda h = b with g = -b and residual
        r = b - A_lambda h.  The design-note identity

            Delta m(h) = 1/2 (lambda h^T D h - g^T h) - 1/2 h^T s

        has s = A_lambda h + g = -r, hence the reported corrected decrease is
        1/2 (lambda h^T D h + b^T h) + 1/2 h^T r.
        """

        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            return
        try:
            h = x.reshape(-1)
            rhs = b.reshape(-1).to(device=h.device, dtype=h.dtype)
            r = residual.reshape(-1).to(device=h.device, dtype=h.dtype)
            lam = float(state.get("lam", state.get("lambda", 0.0)) or 0.0)
            damping = self._spla_local_damping_diag(
                n=int(h.numel()),
                device=h.device,
                dtype=h.real.dtype,
                fail_closed=False,
            ).to(device=h.device, dtype=h.real.dtype)
            lambda_hDh = lam * float(
                torch.vdot(h.reshape(-1), (damping.reshape(-1).to(dtype=h.dtype) * h.reshape(-1))).real.item()
            )
            minus_g_dot_h = float(torch.vdot(h.reshape(-1), rhs.reshape(-1)).real.item())
            h_dot_residual = float(torch.vdot(h.reshape(-1), r.reshape(-1)).real.item())
            reference = 0.5 * (float(lambda_hDh) + float(minus_g_dot_h))
            corrected = float(reference) + 0.5 * float(h_dot_residual)
            state["spla_reference_decrease"] = float(reference)
            state["spla_model_decrease_inexact_corrected"] = float(corrected)
            state["spla_model_decrease_residual_correction"] = 0.5 * float(h_dot_residual)
            state["spla_model_decrease_lambda_hDh"] = float(lambda_hDh)
            state["spla_model_decrease_minus_g_dot_h"] = float(minus_g_dot_h)
        except Exception as exc:
            state["spla_reference_decrease"] = float("nan")
            state["spla_model_decrease_inexact_corrected"] = float("nan")
            state["spla_model_decrease_residual_correction"] = float("nan")
            state["spla_model_decrease_lambda_hDh"] = float("nan")
            state["spla_model_decrease_minus_g_dot_h"] = float("nan")
            state["spla_model_decrease_reason"] = f"failed:{type(exc).__name__}"

    def _spla_record_final_residual(
        self,
        A_mv,
        b: Tensor,
        x: Tensor,
        *,
        rtol: float,
        atol: float,
        route: str,
        requested_rtol: Optional[float] = None,
        internal_rtol_eff: Optional[float] = None,
        inexact_lm_forcing: bool = False,
    ) -> tuple[float, bool]:
        """Central full-system residual certificate for any route result."""

        state = getattr(self, "state", None)
        if not isinstance(state, dict):
            state = {}
        try:
            req_rtol = float(requested_rtol) if requested_rtol is not None else float(state.get("spla_requested_rtol", rtol))
        except Exception:
            req_rtol = float(rtol)
        try:
            int_rtol = (
                float(internal_rtol_eff)
                if internal_rtol_eff is not None
                else float(state.get("spla_internal_rtol_eff", rtol))
            )
        except Exception:
            int_rtol = float(rtol)
        t0 = time.perf_counter()
        try:
            r = b.reshape(-1) - self._linop_matvec(A_mv, x.reshape(-1))
            rnorm = float(torch.linalg.vector_norm(r).real.item())
            bnorm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            relres = rnorm / max(bnorm, float(getattr(self, "vtiny", 1e-30)))
            requested_tol_abs = max(float(atol), float(req_rtol) * bnorm)
            internal_tol_abs = max(float(atol), float(int_rtol) * bnorm)
            ok_requested = bool(math.isfinite(rnorm) and rnorm <= requested_tol_abs)
            ok_internal = bool(math.isfinite(rnorm) and rnorm <= internal_tol_abs)
        except Exception:
            relres = float("inf")
            rnorm = float("inf")
            bnorm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            requested_tol_abs = max(float(atol), float(req_rtol) * bnorm)
            internal_tol_abs = max(float(atol), float(int_rtol) * bnorm)
            ok_requested = False
            ok_internal = False
            r = torch.full_like(b.reshape(-1), float("nan"))
        finally:
            self._spla_timing_add("spla_final_residual_ms", 1e3 * (time.perf_counter() - t0))
        ok = bool(ok_requested)
        self.state["spla_final_relres_exact"] = float(relres)
        self.state["spla_final_residual_norm"] = float(rnorm)
        self.state["spla_final_residual_rhs_norm"] = float(bnorm)
        self.state["spla_final_relative_residual_norm"] = float(relres)
        self.state["spla_final_requested_rtol"] = float(req_rtol)
        self.state["spla_final_internal_rtol_eff"] = float(int_rtol)
        self.state["spla_final_requested_tol"] = float(requested_tol_abs)
        self.state["spla_final_internal_tol"] = float(internal_tol_abs)
        self.state["spla_final_residual_tol"] = float(requested_tol_abs)
        self.state["spla_final_pass_requested_tolerance"] = bool(ok_requested)
        self.state["spla_final_pass_internal_tolerance"] = bool(ok_internal)
        self.state["spla_final_residual_certified"] = bool(ok)
        self.state["spla_final_residual_route"] = str(route)
        self.state["spla_residual_debt_requested"] = self._spla_residual_debt_value(relres, req_rtol)
        self.state["spla_residual_debt_internal"] = self._spla_residual_debt_value(relres, int_rtol)
        self._spla_record_inexact_model_decrease(b, x, r)
        try:
            lam_value = float(self.state.get("lam", self.state.get("lambda", float("nan"))))
        except Exception:
            lam_value = float("nan")
        prior_status = str(
            self.state.get(
                "spla_final_operator_prior_status",
                self.state.get("spla_operator_prior_status", self.state.get("prior_status", "unknown")),
            )
        )
        self.state["spla_final_operator_lambda"] = float(lam_value)
        self.state["spla_final_operator_prior_status"] = str(prior_status)
        self.state["spla_final_operator_identity"] = (
            f"A_lambda:n={int(b.reshape(-1).numel())}:lambda={lam_value:.17g}:prior={prior_status}"
        )
        if ok_requested:
            self._spla_set_linear_status("residual_certified")
        elif bool(inexact_lm_forcing) and ok_internal:
            self._spla_set_linear_status(
                "forcing_satisfied",
                failure_reason="requested_tolerance_not_met_inexact_forcing_accepted",
            )
        elif bool(inexact_lm_forcing) and not bool(self.state.get("spla_optimistic_require_internal_residual", False)):
            self._spla_set_linear_status(
                "inexact_unenforced",
                solve_status="final_residual_failed",
                failure_reason="requested_tolerance_not_met_inexact_unenforced",
            )
        else:
            self._spla_set_linear_status(
                "residual_failed",
                failure_reason="residual_tolerance_not_met",
            )
        return float(relres), bool(ok)

    def _spla_try_direct_factorization_route(
        self,
        A_mv,
        b: Tensor,
        *,
        n: int,
        x0,
        rtol: float,
        atol: float,
        track: bool,
    ):
        if not bool(getattr(self, "spla_direct_factorization_enable", True)):
            return None
        nmax = max(0, int(getattr(self, "spla_direct_nmax", 0) or 0))
        if nmax <= 0 or int(n) > nmax:
            self.state["spla_direct_factorization_eligible"] = False
            return None
        self.state["spla_direct_factorization_eligible"] = True
        try:
            t0 = time.perf_counter()
            eye = torch.eye(int(n), dtype=b.dtype, device=b.device)
            A_dense = self._linop_matmat(A_mv, eye)
            A_dense = 0.5 * (A_dense + A_dense.mH)
            rhs = b.reshape(-1)
            base_x = None
            if x0 is not None:
                base_x = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
                if int(base_x.numel()) != int(n):
                    raise RuntimeError("initial_guess_shape_mismatch")
                rhs = rhs - self._linop_matvec(A_mv, base_x)
            L, info = torch.linalg.cholesky_ex(A_dense)
            if int(info.max().item()) != 0:
                raise RuntimeError("direct_factorization_cholesky_failed")
            dx = torch.cholesky_solve(rhs.reshape(-1, 1), L, upper=False).reshape(-1)
            x = dx if base_x is None else base_x + dx
            elapsed = 1e3 * (time.perf_counter() - t0)
            self._spla_timing_add("spla_direct_factorization_ms", elapsed)
            self.state["spla_direct_factorization_used"] = True
            self.state["spla_direct_factorization_n"] = int(n)
            self.state["spla_direct_factorization_ms"] = float(elapsed)
            relres, ok = self._spla_record_final_residual(
                A_mv,
                b,
                x,
                rtol=float(rtol),
                atol=float(atol),
                route="direct_factorization",
            )
            self.state["spla_branch"] = "direct_factorization"
            self.state["spla_r_used"] = 0
            self._spla_record_coarse_space(None)
            self._spla_set_route_label("direct_factorization", certified=bool(ok), reason="direct_nmax_gate")
            self._spla_controller_record_decision(
                "direct_factorization",
                "use_direct" if ok else "reject_direct",
                n=int(n),
                nmax=int(nmax),
                relres=float(relres),
            )
            if not ok:
                return None
            if track:
                return x, (
                    torch.zeros((), dtype=torch.long, device=b.device),
                    torch.tensor(float(relres), dtype=b.real.dtype, device=b.device),
                )
            return x
        except Exception as exc:
            self.state["spla_direct_factorization_used"] = False
            self.state["spla_direct_factorization_reason"] = str(exc)
            self._spla_controller_record_decision(
                "direct_factorization",
                "decline",
                reason=str(exc),
                n=int(n),
                nmax=int(nmax),
            )
            return None

    def _spla_route_generation_key(self) -> tuple[int, int]:
        state = getattr(self, "state", {}) if isinstance(getattr(self, "state", None), dict) else {}
        try:
            naccept = int(state.get("naccept", 0) or 0)
        except Exception:
            naccept = 0
        try:
            total = int(getattr(self, "total_parameters", 0) or 0)
        except Exception:
            total = 0
        return naccept, total

    def _spla_refresh_optimistic_lease_state(self) -> None:
        key = self._spla_route_generation_key()
        prev = getattr(self, "_spla_optimistic_generation_key", None)
        if prev is None:
            self._spla_optimistic_generation_key = key
        elif prev != key:
            self._spla_optimistic_generation_key = key
            self._spla_optimistic_on_lease_remaining = max(
                0, int(getattr(self, "_spla_optimistic_on_lease_remaining", 0) or 0) - 1
            )
            self._spla_optimistic_off_cooldown_remaining = max(
                0, int(getattr(self, "_spla_optimistic_off_cooldown_remaining", 0) or 0) - 1
            )
        self.state["spla_optimistic_generation_key"] = tuple(int(v) for v in key)
        self.state["spla_optimistic_on_lease_remaining"] = int(
            getattr(self, "_spla_optimistic_on_lease_remaining", 0) or 0
        )
        self.state["spla_optimistic_off_cooldown_remaining"] = int(
            getattr(self, "_spla_optimistic_off_cooldown_remaining", 0) or 0
        )
        self._spla_refresh_triage_lease_state()

    def _spla_mark_optimistic_success(self) -> None:
        lease = max(0, int(getattr(self, "spla_optimistic_on_lease", 10) or 0))
        self._spla_optimistic_on_lease_remaining = int(lease)
        self._spla_optimistic_off_cooldown_remaining = 0
        self._spla_optimistic_failure_streak = 0
        self._spla_refresh_optimistic_lease_state()

    def _spla_mark_optimistic_failure(self, reason: str) -> None:
        base = max(0, int(getattr(self, "spla_optimistic_off_cooldown", 5) or 0))
        cap = max(base, int(getattr(self, "spla_optimistic_off_cooldown_max", 20) or 0))
        streak = max(0, int(getattr(self, "_spla_optimistic_failure_streak", 0) or 0)) + 1
        self._spla_optimistic_failure_streak = int(streak)
        cooldown = min(cap, base * (2 ** max(0, streak - 1))) if base > 0 else 0
        self._spla_optimistic_off_cooldown_remaining = int(cooldown)
        self._spla_optimistic_on_lease_remaining = 0
        self.state["spla_optimistic_failure_reason"] = str(reason)
        self._spla_refresh_optimistic_lease_state()

    def _spla_base_pilot_iters(self, maxit_eff: int) -> int:
        if not bool(getattr(self, "spla_base_pilot_enable", True)):
            return 0
        try:
            configured = int(getattr(self, "spla_base_pilot_iters", 5) or 0)
        except Exception:
            configured = 5
        return max(0, min(max(1, int(maxit_eff)), configured))

    def _spla_run_base_route_pilot(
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
        prefix: str = "spla_base_pilot",
    ) -> Optional[_HardSchurBasePilot]:
        pilot_maxit = self._spla_base_pilot_iters(int(maxit_eff))
        if pilot_maxit <= 0:
            self.state[f"{prefix}_used"] = False
            return None
        try:
            b_norm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            if x0 is None:
                initial_residual_norm = b_norm
            else:
                x0_vec = x0.to(device=b.device, dtype=b.dtype).reshape(-1)
                if int(x0_vec.numel()) != int(n):
                    self.state[f"{prefix}_reason"] = "initial_guess_shape_mismatch"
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
            self._spla_timing_add("spla_pilot_pcg_ms", elapsed_ms)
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
            for pfx in {str(prefix), "spla_hard_schur_base_pilot"}:
                self.state[f"{pfx}_used"] = True
                self.state[f"{pfx}_converged"] = bool(converged)
                self.state[f"{pfx}_iterations"] = int(iterations)
                self.state[f"{pfx}_estimated_total_iterations"] = int(estimated_total)
                self.state[f"{pfx}_residual_norm"] = float(residual_norm)
                self.state[f"{pfx}_initial_residual_norm"] = float(initial_residual_norm)
                self.state[f"{pfx}_target_norm"] = float(target_norm)
                self.state[f"{pfx}_ms"] = float(elapsed_ms)
                self.state[f"{pfx}_seconds"] = float(elapsed_ms) / 1000.0
                if int(iterations) > 0 and initial_residual_norm > 0.0 and residual_norm > 0.0:
                    self.state[f"{pfx}_residual_slope"] = float(
                        math.log(max(float(residual_norm), self.vtiny) / max(float(initial_residual_norm), self.vtiny))
                        / float(iterations)
                    )
                else:
                    self.state[f"{pfx}_residual_slope"] = float("nan")
                self.state[f"{pfx}_reason"] = "converged" if converged else "estimated"
            self.state["spla_base_pilot_enable"] = bool(getattr(self, "spla_base_pilot_enable", True))
            self.state["spla_base_pilot_iters"] = int(pilot_maxit)
            self.state["spla_base_pilot_actual_iters"] = int(iterations)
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
            self.state[f"{prefix}_reason"] = f"pilot_failed:{exc}"
            return None

    def _spla_return_from_base_route_pilot(
        self,
        pilot: _HardSchurBasePilot,
        A_mv,
        b: Tensor,
        *,
        M_inv,
        n: int,
        rtol: float,
        atol: float,
        minit: int,
        maxit_eff: int,
        track: bool,
        verbose: bool,
        route: str,
        reason: str,
        x0: Optional[Tensor] = None,
    ):
        self.state["spla_branch"] = str(route)
        self.state["spla_r_used"] = 0
        self._spla_record_coarse_space(None)
        self._spla_set_route_label(str(route), certified=False, reason=str(reason))
        if bool(pilot.converged) or int(pilot.iterations) >= int(maxit_eff):
            x_out = pilot.x
            total_iterations = int(pilot.iterations)
            residual_norm = float(pilot.residual_norm)
        else:
            remaining = max(1, int(maxit_eff) - max(0, int(pilot.iterations)))
            with self._spla_off():
                with self._spla_timed("spla_pcg_ms"):
                    x_out, stats = self._pcg_solve(
                        b,
                        A=None,
                        matvec=A_mv,
                        M_inv=self._spla_timed_precond(M_inv),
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
            total_iterations = int(pilot.iterations) + int(continuation_iterations)
            try:
                residual_norm = float(torch.as_tensor(stats[1]).reshape(-1)[0].real.item())
            except Exception:
                residual_norm = float("nan")
            self.state["spla_base_pilot_continuation_used"] = True
            self.state["spla_base_pilot_continuation_iterations"] = int(continuation_iterations)
            self.state["spla_base_pilot_restart_used"] = False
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
        self._last_base_pcg_its = int(total_iterations)
        self.state["spla_last_base_pcg_iterations"] = int(total_iterations)
        self.state["pcg_its"] = int(total_iterations)
        self.state["pcg_relres"] = float(relres)
        if track:
            return x_out, (
                torch.tensor(int(total_iterations), device=b.device),
                torch.tensor(float(residual_norm), dtype=b.real.dtype, device=b.device),
            )
        return x_out

    def _spla_one_step_probe(
        self,
        A_mv,
        b: Tensor,
        *,
        checkpoint_x,
        residual: Tensor,
        residual_norm0: float,
        precond,
        label: str,
    ) -> _SPLAOneStepProbe:
        t0 = time.perf_counter()
        reason = "ok"
        try:
            z = self._precond_apply_raw(precond, residual.reshape(-1))
            Az = self._linop_matvec(A_mv, z.reshape(-1))
            rz = torch.vdot(residual.reshape(-1), z.reshape(-1)).real
            zAz = torch.vdot(z.reshape(-1), Az.reshape(-1)).real
            if float(zAz.item()) <= max(float(getattr(self, "tiny", 1e-30)), 0.0):
                raise RuntimeError("nonpositive_directional_curvature")
            alpha = rz / zAz
            base = torch.zeros_like(b.reshape(-1)) if checkpoint_x is None else checkpoint_x.to(device=b.device, dtype=b.dtype).reshape(-1)
            x1 = base + alpha.to(dtype=b.dtype) * z.reshape(-1)
            r1 = residual.reshape(-1) - alpha.to(dtype=b.dtype) * Az.reshape(-1)
            r1_norm = float(torch.linalg.vector_norm(r1).real.item())
            ratio = r1_norm / max(float(residual_norm0), float(getattr(self, "vtiny", 1e-30)))
            decrease = float((0.5 * rz * rz / zAz).item())
            ok = bool(math.isfinite(ratio) and ratio < 1.0 and math.isfinite(decrease) and decrease > 0.0)
        except Exception as exc:
            x1 = torch.zeros_like(b.reshape(-1)) if checkpoint_x is None else checkpoint_x.to(device=b.device, dtype=b.dtype).reshape(-1)
            r1_norm = float("inf")
            ratio = float("inf")
            decrease = 0.0
            ok = False
            reason = str(exc)
        elapsed = 1e3 * (time.perf_counter() - t0)
        self._spla_timing_add("spla_optimistic_one_step_ms", elapsed)
        prefix = f"spla_optimistic_one_step_{label}"
        self.state[f"{prefix}_residual_ratio"] = float(ratio)
        self.state[f"{prefix}_model_decrease"] = float(decrease)
        self.state[f"{prefix}_ms"] = float(elapsed)
        self.state[f"{prefix}_ok"] = bool(ok)
        self.state[f"{prefix}_reason"] = str(reason)
        return _SPLAOneStepProbe(
            label=str(label),
            x=x1.detach().clone().contiguous(),
            residual_norm=float(r1_norm),
            residual_ratio=float(ratio),
            model_decrease=float(decrease),
            elapsed_ms=float(elapsed),
            ok=bool(ok),
            reason=str(reason),
        )

    def _spla_continue_pcg_from_checkpoint(
        self,
        A_mv,
        b: Tensor,
        *,
        precond,
        n: int,
        x_start: Tensor,
        already_iterations: int,
        rtol: float,
        atol: float,
        maxit_eff: int,
        branch: str,
        route: str,
        certified: bool,
        reason: str,
        track: bool,
        verbose: bool,
        timing_key: str = "spla_pcg_ms",
        requested_rtol: Optional[float] = None,
        internal_rtol_eff: Optional[float] = None,
        inexact_lm_forcing: bool = False,
        require_internal_residual: bool = False,
        internal_residual_fallback_precond=None,
        internal_residual_fallback_maxit_eff: Optional[int] = None,
        internal_residual_fallback_branch: str = "optimistic_internal_residual_base_fallback",
        internal_residual_fallback_route: str = "optimistic_internal_residual_base_pcg",
        internal_residual_fallback_reason: str = "internal_residual_required",
    ):
        remaining = max(0, int(maxit_eff) - max(0, int(already_iterations)))
        if remaining <= 0:
            x_out = x_start
            continuation_iterations = 0
        else:
            self.state["spla_branch"] = str(branch)
            self._spla_set_route_label(str(route), certified=bool(certified), reason=str(reason))
            with self._spla_off():
                with self._spla_timed(timing_key):
                    x_out, stats = self._pcg_solve(
                        b,
                        A=None,
                        matvec=A_mv,
                        M_inv=self._spla_timed_precond(precond),
                        n=int(n),
                        x0=x_start,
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
        total_iterations = int(already_iterations) + int(continuation_iterations)
        relres, ok = self._spla_record_final_residual(
            A_mv,
            b,
            x_out,
            rtol=float(rtol),
            atol=float(atol),
            route=str(route),
            requested_rtol=requested_rtol,
            internal_rtol_eff=internal_rtol_eff,
            inexact_lm_forcing=bool(inexact_lm_forcing),
        )
        self.state["spla_optimistic_require_internal_residual"] = bool(require_internal_residual)
        self.state["spla_optimistic_internal_residual_fallback_used"] = False
        self.state["spla_optimistic_internal_residual_fallback_iterations"] = 0
        self.state["spla_optimistic_internal_residual_fallback_relres"] = float("nan")
        self.state["spla_optimistic_internal_residual_fallback_reason"] = ""
        if (
            bool(require_internal_residual)
            and bool(inexact_lm_forcing)
            and not bool(self.state.get("spla_final_pass_internal_tolerance", False))
        ):
            try:
                fallback_maxit_eff = int(internal_residual_fallback_maxit_eff)
            except Exception:
                fallback_maxit_eff = int(maxit_eff)
            fallback_remaining = max(0, int(fallback_maxit_eff) - int(total_iterations))
            if internal_residual_fallback_precond is not None and fallback_remaining > 0:
                self.state["spla_optimistic_internal_residual_fallback_used"] = True
                self.state["spla_optimistic_internal_residual_fallback_reason"] = str(
                    internal_residual_fallback_reason
                )
                self.state["spla_branch"] = str(internal_residual_fallback_branch)
                self._spla_set_route_label(
                    str(internal_residual_fallback_route),
                    certified=False,
                    reason=str(internal_residual_fallback_reason),
                )
                try:
                    fallback_rtol = float(internal_rtol_eff) if internal_rtol_eff is not None else float(rtol)
                except Exception:
                    fallback_rtol = float(rtol)
                with self._spla_off():
                    with self._spla_timed(timing_key):
                        x_out, fallback_stats = self._pcg_solve(
                            b,
                            A=None,
                            matvec=A_mv,
                            M_inv=self._spla_timed_precond(internal_residual_fallback_precond),
                            n=int(n),
                            x0=x_out,
                            rtol=float(fallback_rtol),
                            atol=float(atol),
                            minit=0,
                            maxit=int(fallback_remaining),
                            track=True,
                            verbose=verbose,
                            flexible=bool(getattr(self, "spla_flexible", False)),
                        )
                try:
                    fallback_iterations = int(torch.as_tensor(fallback_stats[0]).reshape(-1)[0].item())
                except Exception:
                    fallback_iterations = int(fallback_remaining)
                total_iterations += int(fallback_iterations)
                relres, ok = self._spla_record_final_residual(
                    A_mv,
                    b,
                    x_out,
                    rtol=float(rtol),
                    atol=float(atol),
                    route=str(internal_residual_fallback_route),
                    requested_rtol=requested_rtol,
                    internal_rtol_eff=internal_rtol_eff,
                    inexact_lm_forcing=bool(inexact_lm_forcing),
                )
                self.state["spla_branch"] = str(internal_residual_fallback_branch)
                self.state["spla_route_certified"] = False
                self.state["spla_optimistic_internal_residual_fallback_iterations"] = int(fallback_iterations)
                self.state["spla_optimistic_internal_residual_fallback_relres"] = float(relres)
                try:
                    self._last_base_pcg_its = int(total_iterations)
                    self.state["spla_last_base_pcg_iterations"] = int(total_iterations)
                except Exception:
                    pass
            else:
                self.state["spla_optimistic_internal_residual_fallback_reason"] = (
                    "no_fallback_budget" if fallback_remaining <= 0 else "no_fallback_preconditioner"
                )
        fallback_used = bool(self.state.get("spla_optimistic_internal_residual_fallback_used", False))
        if not fallback_used:
            self.state["spla_branch"] = str(branch)
        self.state["spla_route_certified"] = bool(certified and ok)
        self.state["pcg_its"] = int(total_iterations)
        self.state["pcg_relres"] = float(relres)
        if str(route).startswith("hard_block"):
            self.state["spla_hard_block_iterations"] = int(total_iterations)
            self.state["spla_hard_block_full_relres"] = float(relres)
            self.state["spla_hard_block_final_certified"] = bool(ok)
        if track:
            return x_out, (
                torch.tensor(int(total_iterations), device=b.device),
                torch.tensor(float(relres), dtype=b.real.dtype, device=b.device),
            )
        return x_out

    def _spla_pcg_race_probe(
        self,
        A_mv,
        b: Tensor,
        *,
        checkpoint_x,
        precond,
        n: int,
        rtol: float,
        atol: float,
        maxit: int,
        label: str,
        verbose: bool,
    ) -> Optional[_HardSchurBasePilot]:
        if int(maxit) <= 0:
            return None
        t0 = time.perf_counter()
        try:
            with self._spla_off():
                x_pilot, stats = self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=self._spla_timed_precond(precond),
                    n=int(n),
                    x0=checkpoint_x,
                    rtol=float(rtol),
                    atol=float(atol),
                    minit=0,
                    maxit=int(maxit),
                    track=True,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            self._spla_timing_add("spla_optimistic_race_ms", elapsed_ms)
            try:
                iterations = int(torch.as_tensor(stats[0]).reshape(-1)[0].item())
            except Exception:
                iterations = int(maxit)
            try:
                residual_norm = float(torch.as_tensor(stats[1]).reshape(-1)[0].real.item())
            except Exception:
                residual_norm = float("nan")
            if not math.isfinite(residual_norm):
                residual_norm = float(
                    torch.linalg.vector_norm((b.reshape(-1) - self._linop_matvec(A_mv, x_pilot.reshape(-1))).reshape(-1)).real.item()
                )
            b_norm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            target_norm = max(float(atol), float(rtol) * b_norm)
            initial_residual_norm = float(
                torch.linalg.vector_norm(
                    (b.reshape(-1) - (torch.zeros_like(b.reshape(-1)) if checkpoint_x is None else self._linop_matvec(A_mv, checkpoint_x.reshape(-1)))).reshape(-1)
                ).real.item()
            )
            estimated_total = self._spla_estimate_base_pcg_total_iterations(
                pilot_iterations=max(1, int(iterations)),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                maxit_eff=max(1, int(getattr(self, "spla_pcg_maxit_alg", maxit) or maxit)),
            )
            self.state[f"spla_optimistic_race_{label}_iterations"] = int(iterations)
            self.state[f"spla_optimistic_race_{label}_residual_norm"] = float(residual_norm)
            self.state[f"spla_optimistic_race_{label}_estimated_total_iterations"] = int(estimated_total)
            self.state[f"spla_optimistic_race_{label}_ms"] = float(elapsed_ms)
            return _HardSchurBasePilot(
                x=x_pilot.detach().clone().contiguous(),
                iterations=int(iterations),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                estimated_total_iterations=int(estimated_total),
                converged=bool(residual_norm <= target_norm),
                elapsed_ms=float(elapsed_ms),
            )
        except Exception as exc:
            self.state[f"spla_optimistic_race_{label}_reason"] = str(exc)
            return None

    def _spla_optimistic_watchdog_probe(
        self,
        A_mv,
        b: Tensor,
        *,
        checkpoint_x: Tensor,
        precond,
        n: int,
        rtol: float,
        atol: float,
        maxit: int,
        maxit_eff: int,
        verbose: bool,
    ) -> Optional[_HardSchurBasePilot]:
        if int(maxit) <= 0:
            return None
        t0 = time.perf_counter()
        try:
            x0_vec = checkpoint_x.to(device=b.device, dtype=b.dtype).reshape(-1)
            initial_residual = b.reshape(-1) - self._linop_matvec(A_mv, x0_vec)
            initial_residual_norm = float(torch.linalg.vector_norm(initial_residual).real.item())
            with self._spla_off():
                x_watch, stats = self._pcg_solve(
                    b,
                    A=None,
                    matvec=A_mv,
                    M_inv=self._spla_timed_precond(precond),
                    n=int(n),
                    x0=x0_vec,
                    rtol=float(rtol),
                    atol=float(atol),
                    minit=0,
                    maxit=int(maxit),
                    track=True,
                    verbose=verbose,
                    flexible=bool(getattr(self, "spla_flexible", False)),
                )
            elapsed_ms = 1e3 * (time.perf_counter() - t0)
            self._spla_timing_add("spla_optimistic_watchdog_ms", elapsed_ms)
            try:
                iterations = int(torch.as_tensor(stats[0]).reshape(-1)[0].item())
            except Exception:
                iterations = int(maxit)
            try:
                residual_norm = float(torch.as_tensor(stats[1]).reshape(-1)[0].real.item())
            except Exception:
                residual_norm = float("nan")
            if not math.isfinite(residual_norm):
                residual_norm = float(
                    torch.linalg.vector_norm((b.reshape(-1) - self._linop_matvec(A_mv, x_watch.reshape(-1))).reshape(-1)).real.item()
                )
            b_norm = float(torch.linalg.vector_norm(b.reshape(-1)).real.item())
            target_norm = max(float(atol), float(rtol) * b_norm)
            estimated_total = self._spla_estimate_base_pcg_total_iterations(
                pilot_iterations=max(1, int(iterations)),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                maxit_eff=max(1, int(maxit_eff)),
            )
            self.state["spla_optimistic_watchdog_used"] = True
            self.state["spla_optimistic_watchdog_iterations"] = int(iterations)
            self.state["spla_optimistic_watchdog_residual_norm"] = float(residual_norm)
            self.state["spla_optimistic_watchdog_initial_residual_norm"] = float(initial_residual_norm)
            self.state["spla_optimistic_watchdog_target_norm"] = float(target_norm)
            self.state["spla_optimistic_watchdog_estimated_total_iterations"] = int(estimated_total)
            self.state["spla_optimistic_watchdog_ms"] = float(elapsed_ms)
            self.state["spla_optimistic_watchdog_reason"] = "converged" if residual_norm <= target_norm else "estimated"
            return _HardSchurBasePilot(
                x=x_watch.detach().clone().contiguous(),
                iterations=int(iterations),
                residual_norm=float(residual_norm),
                initial_residual_norm=float(initial_residual_norm),
                target_norm=float(target_norm),
                estimated_total_iterations=int(estimated_total),
                converged=bool(residual_norm <= target_norm),
                elapsed_ms=float(elapsed_ms),
            )
        except Exception as exc:
            self.state["spla_optimistic_watchdog_used"] = True
            self.state["spla_optimistic_watchdog_reason"] = f"failed:{exc}"
            return None

    def _spla_continue_optimistic_with_watchdog(
        self,
        A_mv,
        b: Tensor,
        *,
        n: int,
        optimistic_precond,
        base_precond,
        base_pilot: Optional[_HardSchurBasePilot],
        base_probe: Optional[_SPLAOneStepProbe],
        x_start: Tensor,
        already_iterations: int,
        rtol: float,
        atol: float,
        maxit_eff: int,
        track: bool,
        verbose: bool,
        optimistic_route: str,
        optimistic_certified: bool,
        optimistic_branch: str,
        selected_reason: str,
        actual_base_hist: int,
        base_est: int,
        trustworthy_base_easy: bool,
        eta_score: Optional[float] = None,
    ):
        raw_maxit_eff = int(maxit_eff)
        effective_maxit_eff = int(raw_maxit_eff)
        budget_enabled = bool(getattr(self, "spla_optimistic_legacy_budget_enable", True)) and not bool(optimistic_certified)
        budget_cap = int(raw_maxit_eff)
        if budget_enabled:
            budget_cap = int(self._spla_pcg_maxit_from_eta(eta_score, int(raw_maxit_eff), float(rtol), 0))
            budget_cap = max(0, min(int(raw_maxit_eff), int(budget_cap)))
            effective_maxit_eff = max(0, min(int(raw_maxit_eff), int(budget_cap)))
        budget_truncated = bool(budget_enabled and int(effective_maxit_eff) < int(raw_maxit_eff))
        try:
            eta_f = float(eta_score) if eta_score is not None else float("nan")
        except Exception:
            eta_f = float("nan")
        try:
            inexact_rtol = max(float(rtol), float(getattr(self, "spla_optimistic_inexact_rtol", 1.0) or 1.0))
        except Exception:
            inexact_rtol = max(float(rtol), 1.0)
        inexact_forcing = bool(
            (not bool(optimistic_certified))
            and bool(getattr(self, "spla_optimistic_inexact_forcing_enable", True))
            and bool(budget_truncated)
        )
        self.state["spla_optimistic_legacy_budget_enable"] = bool(budget_enabled)
        self.state["spla_optimistic_budget_eta_score"] = float(eta_f)
        self.state["spla_optimistic_budget_raw_maxit"] = int(raw_maxit_eff)
        self.state["spla_optimistic_budget_cap"] = int(budget_cap)
        self.state["spla_optimistic_budget_effective_maxit"] = int(effective_maxit_eff)
        self.state["spla_optimistic_budget_already_iterations"] = int(already_iterations)
        self.state["spla_optimistic_budget_truncated"] = bool(budget_truncated)
        self.state["spla_optimistic_inexact_forcing_enable"] = bool(inexact_forcing)
        self.state["spla_optimistic_inexact_rtol"] = float(inexact_rtol)
        remaining = max(0, int(effective_maxit_eff) - max(0, int(already_iterations)))
        watchdog_enabled = bool(getattr(self, "spla_optimistic_watchdog_enable", True))
        watchdog_iters = max(0, int(getattr(self, "spla_optimistic_watchdog_iters", 16) or 0))
        bootstrap_active = bool(self._spla_optimistic_bootstrap_active())
        if (not watchdog_enabled) or watchdog_iters <= 0 or remaining <= 0:
            self.state["spla_optimistic_watchdog_decision"] = "disabled" if not watchdog_enabled else "skipped"
            self.state["spla_optimistic_decision"] = f"use_{selected_reason}"
            self._spla_mark_optimistic_success()
            return self._spla_continue_pcg_from_checkpoint(
                A_mv,
                b,
                precond=optimistic_precond,
                n=int(n),
                x_start=x_start,
                already_iterations=int(already_iterations),
                rtol=float(rtol),
                atol=float(atol),
                maxit_eff=int(effective_maxit_eff),
                branch=str(optimistic_branch),
                route=str(optimistic_route),
                certified=bool(optimistic_certified),
                reason=str(selected_reason),
                track=track,
                verbose=verbose,
                requested_rtol=float(rtol),
                internal_rtol_eff=float(inexact_rtol) if bool(inexact_forcing) else float(rtol),
                inexact_lm_forcing=bool(inexact_forcing),
                require_internal_residual=bool(getattr(self, "spla_optimistic_require_internal_residual", False)),
                internal_residual_fallback_precond=base_precond,
                internal_residual_fallback_maxit_eff=int(raw_maxit_eff),
                internal_residual_fallback_branch="optimistic_internal_residual_base_fallback",
                internal_residual_fallback_route="optimistic_internal_residual_base_pcg",
                internal_residual_fallback_reason="optimistic_internal_residual_required",
            )

        k = min(int(watchdog_iters), int(remaining))
        watchdog = self._spla_optimistic_watchdog_probe(
            A_mv,
            b,
            checkpoint_x=x_start,
            precond=optimistic_precond,
            n=int(n),
            rtol=float(rtol),
            atol=float(atol),
            maxit=int(k),
            maxit_eff=max(1, int(effective_maxit_eff) - max(0, int(already_iterations))),
            verbose=verbose,
        )
        if watchdog is None:
            self._spla_mark_optimistic_failure("watchdog_failed")
            self.state["spla_optimistic_decision"] = "declined_watchdog_failed"
            self._spla_controller_record_decision(
                "optimistic_watchdog",
                "decline_optimistic",
                reason=str(self.state.get("spla_optimistic_watchdog_reason", "watchdog_failed")),
            )
            return None

        total_after_watchdog = int(already_iterations) + int(watchdog.iterations)
        opt_ms_per_iter = float(watchdog.elapsed_ms) / max(1, int(watchdog.iterations))
        opt_pred_iters = int(already_iterations) + int(watchdog.estimated_total_iterations)
        opt_pred_ms = float(opt_pred_iters) * max(float(opt_ms_per_iter), 1e-9)
        base_reference_available = bool(int(actual_base_hist) > 0 or bool(trustworthy_base_easy))
        base_ref_iters = int(actual_base_hist) if int(actual_base_hist) > 0 else int(base_est)
        base_ms_per_iter = float("nan")
        base_pred_ms = float("nan")
        if base_pilot is not None and int(base_pilot.iterations) > 0:
            base_ms_per_iter = float(base_pilot.elapsed_ms) / max(1, int(base_pilot.iterations))
            base_pred_ms = float(max(1, int(base_ref_iters))) * max(float(base_ms_per_iter), 1e-9)
        try:
            slack = max(1.0, float(getattr(self, "spla_optimistic_watchdog_slack", 1.5) or 1.5))
        except Exception:
            slack = 1.5
        base_rate = float("nan")
        opt_rate = float("nan")
        if base_pilot is not None and float(base_pilot.elapsed_ms) > 0.0:
            base_rate = max(
                0.0,
                math.log(max(float(base_pilot.initial_residual_norm), self.vtiny) / max(float(base_pilot.residual_norm), self.vtiny)),
            ) / max(float(base_pilot.elapsed_ms), 1e-9)
        if float(watchdog.elapsed_ms) > 0.0:
            opt_rate = max(
                0.0,
                math.log(max(float(watchdog.initial_residual_norm), self.vtiny) / max(float(watchdog.residual_norm), self.vtiny)),
            ) / max(float(watchdog.elapsed_ms), 1e-9)
        predicted_slow = bool(
            base_reference_available
            and math.isfinite(float(base_pred_ms))
            and float(opt_pred_ms) > float(slack) * max(float(base_pred_ms), 1e-9)
        )
        rate_slow = bool(
            base_reference_available
            and math.isfinite(float(base_rate))
            and math.isfinite(float(opt_rate))
            and float(base_rate) > 0.0
            and float(opt_rate) * float(slack) < float(base_rate)
        )
        abort_optimistic = bool(
            (not bootstrap_active)
            and predicted_slow
            and (rate_slow or int(actual_base_hist) > 0 or bool(trustworthy_base_easy))
        )
        self.state["spla_optimistic_watchdog_base_reference_available"] = bool(base_reference_available)
        self.state["spla_optimistic_watchdog_actual_base_history_iters"] = int(actual_base_hist)
        self.state["spla_optimistic_watchdog_base_estimated_iters"] = int(base_est)
        self.state["spla_optimistic_watchdog_base_predicted_ms"] = float(base_pred_ms)
        self.state["spla_optimistic_watchdog_optimistic_predicted_ms"] = float(opt_pred_ms)
        self.state["spla_optimistic_watchdog_base_rate_per_ms"] = float(base_rate)
        self.state["spla_optimistic_watchdog_optimistic_rate_per_ms"] = float(opt_rate)
        self.state["spla_optimistic_watchdog_slack"] = float(slack)
        self.state["spla_optimistic_watchdog_abort"] = bool(abort_optimistic)
        self.state["spla_optimistic_watchdog_bootstrap_override"] = bool(bootstrap_active and predicted_slow)
        self.state["spla_optimistic_watchdog_decision"] = "abort_to_base" if abort_optimistic else "continue_optimistic"
        if abort_optimistic:
            self._spla_mark_optimistic_failure("watchdog_base_faster")
            self.state["spla_optimistic_decision"] = "declined_watchdog_base_faster"
            fallback_x = x_start
            fallback_iterations = int(already_iterations)
            fallback_residual = float(watchdog.initial_residual_norm)
            if (
                str(selected_reason) == "optimistic_one_step_won"
                and base_probe is not None
                and bool(base_probe.ok)
                and float(base_probe.residual_norm) < fallback_residual
            ):
                fallback_x = base_probe.x
                fallback_iterations = int(already_iterations)
                fallback_residual = float(base_probe.residual_norm)
            if float(watchdog.residual_norm) < fallback_residual:
                fallback_x = watchdog.x
                fallback_iterations = int(total_after_watchdog)
            self._spla_controller_record_decision(
                "optimistic_watchdog",
                "decline_optimistic",
                reason="watchdog_base_faster",
                base_predicted_ms=float(base_pred_ms),
                optimistic_predicted_ms=float(opt_pred_ms),
                base_rate_per_ms=float(base_rate),
                optimistic_rate_per_ms=float(opt_rate),
                actual_base_history_iters=int(actual_base_hist),
            )
            out = self._spla_continue_pcg_from_checkpoint(
                A_mv,
                b,
                precond=base_precond,
                n=int(n),
                x_start=fallback_x,
                already_iterations=int(fallback_iterations),
                rtol=float(rtol),
                atol=float(atol),
                maxit_eff=int(raw_maxit_eff),
                branch="optimistic_watchdog_base_fallback",
                route="optimistic_watchdog_base_pcg",
                certified=False,
                reason="watchdog_base_faster",
                track=track,
                verbose=verbose,
            )
            try:
                total = int(self.state.get("pcg_its", 0) or 0)
                self._last_base_pcg_its = int(total)
                self.state["spla_last_base_pcg_iterations"] = int(total)
            except Exception:
                pass
            return out

        self.state["spla_optimistic_decision"] = f"use_{selected_reason}"
        self._spla_mark_optimistic_success()
        self._spla_controller_record_decision(
            "optimistic_watchdog",
            "use_optimistic",
            reason="watchdog_passed",
            base_predicted_ms=float(base_pred_ms),
            optimistic_predicted_ms=float(opt_pred_ms),
            base_reference_available=bool(base_reference_available),
        )
        return self._spla_continue_pcg_from_checkpoint(
            A_mv,
            b,
            precond=optimistic_precond,
            n=int(n),
            x_start=watchdog.x,
            already_iterations=int(total_after_watchdog),
            rtol=float(rtol),
            atol=float(atol),
            maxit_eff=int(effective_maxit_eff),
            branch=str(optimistic_branch),
            route=str(optimistic_route),
            certified=bool(optimistic_certified),
            reason=f"{selected_reason}_watchdog_passed",
            track=track,
            verbose=verbose,
            requested_rtol=float(rtol),
            internal_rtol_eff=float(inexact_rtol) if bool(inexact_forcing) else float(rtol),
            inexact_lm_forcing=bool(inexact_forcing),
            require_internal_residual=bool(getattr(self, "spla_optimistic_require_internal_residual", False)),
            internal_residual_fallback_precond=base_precond,
            internal_residual_fallback_maxit_eff=int(raw_maxit_eff),
            internal_residual_fallback_branch="optimistic_internal_residual_base_fallback",
            internal_residual_fallback_route="optimistic_internal_residual_base_pcg",
            internal_residual_fallback_reason="optimistic_internal_residual_required",
        )

    def _spla_run_optimistic_route_selection(
        self,
        A_mv,
        b: Tensor,
        *,
        n: int,
        x0,
        base_precond,
        optimistic_precond,
        base_pilot: Optional[_HardSchurBasePilot],
        rtol: float,
        atol: float,
        maxit_eff: int,
        track: bool,
        verbose: bool,
        optimistic_route: str,
        optimistic_certified: bool = True,
        trustworthy_base_easy: bool = False,
        eta_score: Optional[float] = None,
    ):
        if not bool(getattr(self, "spla_optimistic_enable", True)):
            self.state["spla_optimistic_decision"] = "disabled"
            return None
        self._spla_refresh_optimistic_lease_state()
        bootstrap_active = bool(self._spla_optimistic_bootstrap_active())
        cooldown = int(getattr(self, "_spla_optimistic_off_cooldown_remaining", 0) or 0)
        lease = int(getattr(self, "_spla_optimistic_on_lease_remaining", 0) or 0)
        break_iters = max(0, int(getattr(self, "spla_optimistic_cooldown_break_base_iters", 128) or 0))
        actual_base_hist = int(self._spla_last_base_pcg_iterations())
        pilot_est = int(base_pilot.estimated_total_iterations) if base_pilot is not None else 0
        base_est = max(int(actual_base_hist), int(pilot_est))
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
        self.state["spla_optimistic_base_actual_history_iters"] = int(actual_base_hist)
        self.state["spla_optimistic_base_pilot_estimated_iters"] = int(pilot_est)
        self.state["spla_optimistic_trustworthy_base_easy"] = bool(trustworthy_base_easy)
        self.state["spla_optimistic_last_actual_iters"] = int(last_optimistic_hist)
        self.state["spla_optimistic_last_actual_ms"] = float(last_optimistic_ms)
        self.state["spla_optimistic_last_base_ms"] = float(last_base_ms)
        self.state["spla_optimistic_decision"] = "consider"
        self.state["spla_optimistic_one_step_decision"] = "not_run"
        self.state["spla_optimistic_race_base_iterations"] = 0
        self.state["spla_optimistic_race_optimistic_iterations"] = 0
        self.state["spla_optimistic_race_base_estimated_total_iterations"] = 0
        self.state["spla_optimistic_race_optimistic_estimated_total_iterations"] = 0
        self.state["spla_optimistic_race_base_predicted_ms"] = float("nan")
        self.state["spla_optimistic_race_optimistic_predicted_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_used"] = False
        self.state["spla_optimistic_watchdog_iterations"] = 0
        self.state["spla_optimistic_watchdog_estimated_total_iterations"] = 0
        self.state["spla_optimistic_watchdog_base_predicted_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_optimistic_predicted_ms"] = float("nan")
        self.state["spla_optimistic_watchdog_decision"] = "not_run"
        self.state["spla_optimistic_watchdog_abort"] = False
        try:
            actual_iter_slack = max(1.0, float(getattr(self, "spla_optimistic_actual_iter_slack", 1.5) or 1.5))
        except Exception:
            actual_iter_slack = 1.5
        try:
            actual_win_margin = max(0.0, float(getattr(self, "spla_optimistic_actual_win_margin", 0.20) or 0.0))
        except Exception:
            actual_win_margin = 0.20
        self.state["spla_optimistic_actual_iter_slack"] = float(actual_iter_slack)
        self.state["spla_optimistic_actual_win_margin"] = float(actual_win_margin)
        if (
            not bootstrap_active
            and int(last_optimistic_hist) > 0
            and int(actual_base_hist) > 0
            and float(last_optimistic_hist) > float(actual_iter_slack) * float(actual_base_hist)
        ):
            self._spla_mark_optimistic_failure("last_optimistic_slower_than_base_history")
            self.state["spla_optimistic_decision"] = "skip_last_actual_slower_than_base"
            self._spla_controller_record_decision(
                "optimistic_actual_history",
                "decline_optimistic",
                last_optimistic_iterations=int(last_optimistic_hist),
                base_actual_history_iters=int(actual_base_hist),
                actual_iter_slack=float(actual_iter_slack),
            )
            return None
        if (
            not bootstrap_active
            and int(last_optimistic_hist) > 0
            and int(actual_base_hist) > 0
            and float(last_optimistic_hist) > (1.0 - float(actual_win_margin)) * float(actual_base_hist)
        ):
            self._spla_mark_optimistic_failure("last_optimistic_not_faster_than_base_history")
            self.state["spla_optimistic_decision"] = "skip_last_actual_not_faster_than_base"
            self._spla_controller_record_decision(
                "optimistic_actual_history",
                "decline_optimistic",
                reason="last_optimistic_not_faster_than_base_history",
                last_optimistic_iterations=int(last_optimistic_hist),
                base_actual_history_iters=int(actual_base_hist),
                actual_win_margin=float(actual_win_margin),
            )
            return None
        if (
            not bootstrap_active
            and float(last_optimistic_ms) > 0.0
            and float(last_base_ms) > 0.0
            and float(last_optimistic_ms) > (1.0 - float(actual_win_margin)) * float(last_base_ms)
        ):
            self._spla_mark_optimistic_failure("last_optimistic_wall_time_not_faster_than_base")
            self.state["spla_optimistic_decision"] = "skip_last_actual_not_faster_than_base_wall"
            self._spla_controller_record_decision(
                "optimistic_actual_history",
                "decline_optimistic",
                reason="last_optimistic_wall_time_not_faster_than_base",
                last_optimistic_ms=float(last_optimistic_ms),
                last_base_ms=float(last_base_ms),
                actual_win_margin=float(actual_win_margin),
            )
            return None
        if (
            not bootstrap_active
            and cooldown > 0
            and lease <= 0
            and not (break_iters > 0 and base_est >= break_iters)
        ):
            self.state["spla_optimistic_decision"] = "skip_cooldown"
            self._spla_controller_record_decision(
                "optimistic_lease",
                "skip_cooldown",
                remaining=int(cooldown),
                base_estimated_iterations=int(base_est),
            )
            return None

        checkpoint = base_pilot.x if base_pilot is not None else x0
        if checkpoint is None:
            checkpoint_vec = torch.zeros_like(b.reshape(-1))
            residual = b.reshape(-1)
            already_base_iterations = 0
        else:
            checkpoint_vec = checkpoint.to(device=b.device, dtype=b.dtype).reshape(-1)
            residual = b.reshape(-1) - self._linop_matvec(A_mv, checkpoint_vec)
            already_base_iterations = int(base_pilot.iterations) if base_pilot is not None else 0
        residual_norm0 = float(torch.linalg.vector_norm(residual.reshape(-1)).real.item())
        self.state["spla_optimistic_checkpoint_residual_norm"] = float(residual_norm0)
        one_step_enabled = bool(getattr(self, "spla_optimistic_one_step_enable", True))
        chosen = None
        base_probe = None
        opt_probe = None
        if one_step_enabled:
            base_probe = self._spla_one_step_probe(
                A_mv,
                b,
                checkpoint_x=checkpoint_vec,
                residual=residual,
                residual_norm0=residual_norm0,
                precond=base_precond,
                label="base",
            )
            opt_probe = self._spla_one_step_probe(
                A_mv,
                b,
                checkpoint_x=checkpoint_vec,
                residual=residual,
                residual_norm0=residual_norm0,
                precond=optimistic_precond,
                label="optimistic",
            )
            hysteresis = max(0.0, float(getattr(self, "spla_optimistic_hysteresis", 0.20) or 0.0))
            base_score = (1.0 - base_probe.residual_ratio) / max(base_probe.elapsed_ms, 1e-9) if base_probe.ok else -float("inf")
            opt_score = (1.0 - opt_probe.residual_ratio) / max(opt_probe.elapsed_ms, 1e-9) if opt_probe.ok else -float("inf")
            self.state["spla_optimistic_one_step_base_score"] = float(base_score)
            self.state["spla_optimistic_one_step_optimistic_score"] = float(opt_score)
            self.state["spla_optimistic_probe_gain_per_sec"] = float(1000.0 * (opt_score - base_score))
            if opt_probe.ok and opt_score >= (1.0 + hysteresis) * max(base_score, 0.0):
                chosen = "optimistic_one_step"
            elif base_probe.ok and base_score >= (1.0 + hysteresis) * max(opt_score, 0.0):
                chosen = "base_one_step"
            self.state["spla_optimistic_one_step_decision"] = chosen or "inconclusive"

        if chosen == "optimistic_one_step" and opt_probe is not None:
            self._spla_controller_record_decision(
                "optimistic_one_step",
                "use_optimistic",
                base_ratio=None if base_probe is None else float(base_probe.residual_ratio),
                optimistic_ratio=float(opt_probe.residual_ratio),
                route=str(optimistic_route),
            )
            return self._spla_continue_optimistic_with_watchdog(
                A_mv,
                b,
                n=int(n),
                optimistic_precond=optimistic_precond,
                base_precond=base_precond,
                base_pilot=base_pilot,
                base_probe=base_probe,
                x_start=opt_probe.x,
                already_iterations=already_base_iterations + 1,
                rtol=float(rtol),
                atol=float(atol),
                maxit_eff=int(maxit_eff),
                optimistic_route=str(optimistic_route),
                optimistic_certified=bool(optimistic_certified),
                optimistic_branch=(
                    "certified_balancing_optimistic"
                    if bool(optimistic_certified)
                    else "optimistic_ritz_recycle_balancing"
                ),
                selected_reason="optimistic_one_step_won",
                actual_base_hist=int(actual_base_hist),
                base_est=int(base_est),
                trustworthy_base_easy=bool(trustworthy_base_easy),
                eta_score=eta_score,
                track=track,
                verbose=verbose,
            )
        if chosen == "base_one_step" and base_probe is not None and lease <= 0 and bool(trustworthy_base_easy):
            self._spla_mark_optimistic_failure("base_one_step_won")
            self.state["spla_optimistic_decision"] = "declined_base_one_step_won"
            self._spla_controller_record_decision(
                "optimistic_one_step",
                "decline_optimistic",
                base_ratio=float(base_probe.residual_ratio),
                optimistic_ratio=None if opt_probe is None else float(opt_probe.residual_ratio),
            )
            return None
        if chosen == "base_one_step" and base_probe is not None and lease <= 0:
            self.state["spla_optimistic_one_step_decision"] = "base_one_step_ignored_hard_history"
            self._spla_controller_record_decision(
                "optimistic_one_step",
                "continue",
                reason="base_one_step_not_decisive_without_easy_history",
                base_ratio=float(base_probe.residual_ratio),
                optimistic_ratio=None if opt_probe is None else float(opt_probe.residual_ratio),
                base_actual_history_iters=int(actual_base_hist),
                base_estimated_iterations=int(base_est),
            )

        if not bool(getattr(self, "spla_optimistic_race_enable", True)):
            self.state["spla_optimistic_decision"] = "declined_inconclusive_no_race"
            return None
        race_iters = max(0, int(getattr(self, "spla_optimistic_race_iters", 4) or 0))
        if race_iters <= 0:
            self.state["spla_optimistic_decision"] = "declined_zero_race_iters"
            return None
        base_race = self._spla_pcg_race_probe(
            A_mv,
            b,
            checkpoint_x=checkpoint_vec,
            precond=base_precond,
            n=int(n),
            rtol=float(rtol),
            atol=float(atol),
            maxit=int(race_iters),
            label="base",
            verbose=verbose,
        )
        opt_race = self._spla_pcg_race_probe(
            A_mv,
            b,
            checkpoint_x=checkpoint_vec,
            precond=optimistic_precond,
            n=int(n),
            rtol=float(rtol),
            atol=float(atol),
            maxit=int(race_iters),
            label="optimistic",
            verbose=verbose,
        )
        if base_race is None or opt_race is None:
            self.state["spla_optimistic_decision"] = "race_failed"
            return None
        base_ms_per_total = float(base_race.elapsed_ms) / max(1, int(base_race.iterations))
        opt_ms_per_total = float(opt_race.elapsed_ms) / max(1, int(opt_race.iterations))
        base_pred = float(base_race.estimated_total_iterations) * max(base_ms_per_total, 1e-9)
        opt_pred = float(opt_race.estimated_total_iterations) * max(opt_ms_per_total, 1e-9)
        hysteresis = max(0.0, float(getattr(self, "spla_optimistic_hysteresis", 0.20) or 0.0))
        self.state["spla_optimistic_race_base_predicted_ms"] = float(base_pred)
        self.state["spla_optimistic_race_optimistic_predicted_ms"] = float(opt_pred)
        self.state["spla_optimistic_probe_gain_per_sec"] = float(
            1000.0 * ((1.0 / max(opt_pred, 1e-9)) - (1.0 / max(base_pred, 1e-9)))
        )
        try:
            hard_slack = max(1.0, float(getattr(self, "spla_optimistic_hard_race_slack", 2.0) or 2.0))
        except Exception:
            hard_slack = 2.0
        hard_history = bool(base_est >= break_iters and break_iters > 0 and not bool(trustworthy_base_easy))
        optimistic_allowed_in_hard_history = bool(hard_history and opt_pred <= hard_slack * max(base_pred, 1e-9))
        if opt_pred * (1.0 + hysteresis) <= base_pred or lease > 0 or optimistic_allowed_in_hard_history:
            self._spla_controller_record_decision(
                "optimistic_race",
                "use_optimistic",
                base_predicted_ms=float(base_pred),
                optimistic_predicted_ms=float(opt_pred),
                lease_remaining=int(lease),
                hard_history=bool(hard_history),
                hard_race_slack=float(hard_slack),
            )
            selected_reason = (
                "optimistic_race_won"
                if lease <= 0 and not optimistic_allowed_in_hard_history
                else ("optimistic_hard_history_probe" if optimistic_allowed_in_hard_history else "optimistic_on_lease")
            )
            return self._spla_continue_optimistic_with_watchdog(
                A_mv,
                b,
                n=int(n),
                optimistic_precond=optimistic_precond,
                base_precond=base_precond,
                base_pilot=base_pilot,
                base_probe=base_probe,
                x_start=opt_race.x,
                already_iterations=already_base_iterations + int(opt_race.iterations),
                rtol=float(rtol),
                atol=float(atol),
                maxit_eff=int(maxit_eff),
                optimistic_branch=(
                    "certified_balancing_optimistic_race"
                    if bool(optimistic_certified)
                    else "optimistic_ritz_recycle_balancing_race"
                ),
                optimistic_route=str(optimistic_route),
                optimistic_certified=bool(optimistic_certified),
                selected_reason=str(selected_reason),
                actual_base_hist=int(actual_base_hist),
                base_est=int(base_est),
                trustworthy_base_easy=bool(trustworthy_base_easy),
                eta_score=eta_score,
                track=track,
                verbose=verbose,
            )
        if bool(trustworthy_base_easy):
            self._spla_mark_optimistic_failure("base_race_won")
            self.state["spla_optimistic_decision"] = "declined_base_race_won"
        else:
            self.state["spla_optimistic_decision"] = "declined_base_race_won_no_cooldown"
        self._spla_controller_record_decision(
            "optimistic_race",
            "decline_optimistic",
            base_predicted_ms=float(base_pred),
            optimistic_predicted_ms=float(opt_pred),
            trustworthy_base_easy=bool(trustworthy_base_easy),
            base_actual_history_iters=int(actual_base_hist),
        )
        return None

    def _spla_try_precond_predictor(
        self,
        A_mv,
        b: Tensor,
        precond,
        *,
        label: str,
        eta: Optional[float] = None,
        track: bool = False,
    ):
        """
        Matrix-free zero-PCG candidate: x=M^{-1}b, accepted only when the
        M^{-1} residual and a Euclidean sanity check are small.
        """
        if not bool(getattr(self, "spla_direct_predictor_enable", True)):
            return None
        try:
            tau_eta = max(0.0, min(0.95, float(getattr(self, "spla_direct_predictor_eta", 0.20) or 0.20)))
            tau_rel = max(0.0, float(getattr(self, "spla_direct_predictor_relres", 0.10) or 0.10))
            x = self._precond_apply(precond, b)
            Ax = A_mv(x)
            r = b - Ax
            if eta is None:
                eta = self._spla_directional_defect_value(A_mv, b, precond)
            eta_f = float("inf") if eta is None else float(eta)
            relres = float(torch.linalg.vector_norm(r) / torch.linalg.vector_norm(b).clamp_min(float(getattr(self, "vtiny", 1e-30))))
            q = 0.5 * torch.vdot(x.reshape(-1), Ax.reshape(-1)).real - torch.vdot(x.reshape(-1), b.reshape(-1)).real
            ok = (
                torch.isfinite(x).all()
                and math.isfinite(eta_f)
                and eta_f <= tau_eta
                and relres <= tau_rel
                and bool(torch.isfinite(q).item())
                and float(q.item()) < 0.0
            )
            self.state[f"spla_{label}_oneshot_eta_dir"] = eta_f
            self.state[f"spla_{label}_oneshot_eta_eff"] = None
            self.state[f"spla_{label}_oneshot_relres"] = relres
            self.state[f"spla_{label}_oneshot_q"] = float(q.item())
            self.state["spla_one_shot_candidate"] = label
            if not ok:
                return None
            self.state["spla_one_shot_used"] = True
            self.state["spla_one_shot_label"] = label
            self.state["spla_branch"] = f"one_shot_{label}"
            route = f"one_shot_{label}"
            self._spla_set_route_label(route, certified=False)
            self._spla_record_final_residual(
                A_mv,
                b,
                x,
                rtol=float(self.state.get("spla_internal_rtol_eff", tau_rel) or tau_rel),
                atol=0.0,
                route=str(route),
            )
            self.state["spla_final_relres_exact"] = float(relres)
            self.state["spla_rhs_eta_dir"] = eta_f
            self.state["spla_rhs_directional_defect"] = eta_f
            self.state["spla_rhs_kappa_proxy"] = None
            self.state["spla_rhs_eta_eff"] = None
            self.state["spla_rhs_kappa_bound"] = None
            self.state["spla_rhs_relres_minv"] = eta_f
            if track:
                return x, (torch.zeros((), dtype=torch.long, device=b.device), torch.linalg.vector_norm(r))
            return x
        except Exception:
            return None

    def _spla_pcg_with_retry(
        self,
        A_mv,
        b: Tensor,
        precond,
        *,
        n: int,
        x0,
        rtol_eff: float,
        atol: float,
        minit: int,
        maxit_eff: int,
        eta_score: Optional[float],
        branch: str,
        track: bool,
        verbose: bool,
    ):
        controller = bool(getattr(self, "spla_controller_enable", True))
        pcg_maxit = self._spla_pcg_maxit_from_eta(eta_score, maxit_eff, rtol_eff, minit) if controller else int(maxit_eff)
        self.state["spla_pcg_maxit_alg"] = int(pcg_maxit)
        self.state["spla_pcg_retry_warm_start"] = False
        self.state["spla_branch"] = branch
        if not str(self.state.get("spla_route_label", "") or ""):
            route, certified = self._spla_route_for_branch(branch)
            self._spla_set_route_label(route, certified=certified, reason=branch)

        def _run(maxit_run: int, x0_run):
            with self._spla_off():
                with self._spla_timed("spla_pcg_ms"):
                    return self._pcg_solve(
                        b, A=None, matvec=A_mv, M_inv=self._spla_timed_precond(precond), n=n, x0=x0_run,
                        rtol=rtol_eff, atol=atol, minit=minit, maxit=maxit_run,
                        track=True, verbose=verbose, flexible=bool(getattr(self, "spla_flexible", False)),
                    )

        result = _run(pcg_maxit, x0)
        x, (its, _res) = result
        route_now = str(self.state.get("spla_route_label", branch) or branch)
        relres, _ok = self._spla_record_final_residual(
            A_mv,
            b,
            x,
            rtol=float(rtol_eff),
            atol=float(atol),
            route=route_now,
        )
        its_i = int(its.item()) if hasattr(its, "item") else int(its)
        fac = float(getattr(self, "spla_stall_relres_factor", 5.0) or 5.0)
        stalled = bool(its_i >= int(pcg_maxit) and math.isfinite(relres) and relres > fac * float(rtol_eff))
        if (
            controller
            and stalled
            and bool(getattr(self, "spla_retry_on_stall", True))
            and bool(self._spla_cfg_alias_value("spla_rank_grow_on_stall", "spla_adapt_grow_on_stall", True))
            and int(pcg_maxit) < int(maxit_eff)
        ):
            factor = max(1.0, float(getattr(self, "spla_retry_maxit_factor", 4.0) or 4.0))
            retry_maxit = min(int(maxit_eff), max(int(pcg_maxit) + 1, int(math.ceil(float(pcg_maxit) * factor))))
            self.state["spla_pcg_retry_used"] = True
            self.state["spla_pcg_retry_reason"] = "eta_budget_stall"
            self.state["spla_pcg_maxit_retry"] = int(retry_maxit)
            self.state["spla_pcg_retry_warm_start"] = True
            result = _run(retry_maxit, x.detach().clone() if torch.is_tensor(x) else x)
            x_retry = result[0]
            retry_route = str(self.state.get("spla_route_label", f"{branch}_retry") or f"{branch}_retry")
            self._spla_record_final_residual(
                A_mv,
                b,
                x_retry,
                rtol=float(rtol_eff),
                atol=float(atol),
                route=retry_route,
            )
            self.state["spla_branch"] = f"{branch}_retry"
            route, certified = self._spla_route_for_branch(f"{branch}_retry")
            self._spla_set_route_label(route, certified=certified, reason=f"{branch}_retry")
        return result if track else result[0]
