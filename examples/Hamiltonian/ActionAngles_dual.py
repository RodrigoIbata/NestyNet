# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
import nestynet_extras
from nestynet.default_setup import dtype, initialize_environment, np_dtype

try:
    from ActionAngles_dual_operator_tube import (
        DualContractionTubeAdaptor,
        DualNewtonTeacherTubeAdaptor,
    )
except Exception:
    DualContractionTubeAdaptor = None
    DualNewtonTeacherTubeAdaptor = None


class ActionFinder(torch.nn.Module):
    """Type-2 generating-function action finder, with optional dual inverse seed.

    Primary generator S(theta_d, J):
        J_d   = J       + dS/dtheta_d
        theta = theta_d + dS/dJ

    Optional dual generator T(theta, J_d):
        theta_d = theta + dT/dJ_d
        J       = J_d   + dT/dtheta

    The legacy solver in ``forward_solver='legacy'`` performs the original
    Picard/W4 root solve.  The new ``forward_solver='dual_newton'`` first uses
    the dual fixed-point iteration

        theta_k = theta_d + S_J(theta_d, J_k)
        J_{k+1} = J_d + T_theta(theta_k, J_d)

    and then applies a small Newton projection onto the exact primary
    canonical relation.  This keeps the returned J tied to S, so functions of J
    and implicit derivatives remain meaningful.
    """

    def __init__(self, model_base_name: str, nphase: int, num_segments: int, gmodel_scale: float,
                 dtype: torch.dtype, device: torch.device, *, tJmodel_scale: float = 0.01,
                 dual_model_base_name: str | None = None, dual_tJmodel_scale: float | None = None,
                 forward_solver: str = "legacy", dual_iterations: int = 3,
                 newton_steps: int = 1, projection_tol: float = 1e-8,
                 fallback_to_legacy: bool = True, dual_relaxation: float = 1.0,
                 newton_backtracking: bool = True, verbose: bool = False):
        super().__init__()
        self.model_attr_name = model_base_name
        self.verbose = verbose
        self.tJmodel_scale = float(tJmodel_scale)
        self.dual_tJmodel_scale = float(tJmodel_scale if dual_tJmodel_scale is None else dual_tJmodel_scale)
        self.forward_solver = str(forward_solver)
        self.dual_iterations = int(dual_iterations)
        self.newton_steps = int(newton_steps)
        self.projection_tol = float(projection_tol)
        self.fallback_to_legacy = bool(fallback_to_legacy)
        self.dual_relaxation = float(dual_relaxation)
        self.newton_backtracking = bool(newton_backtracking)

        # NestyNet generating-function model: input is (theta, J), internally expanded to (cos, sin, J).
        nout = 1
        nx_internal = nphase + nphase // 2
        self.tJ_model = nestynet.nets.NestyNet_Model(
            model_base_name, nout, nx_internal, num_segments, gmodel_scale, dtype, device
        )

        # Keep a direct handle on the primary generator S. Existing implicit
        # adaptors use this attribute, so do not rename it.
        self.base_model = getattr(self.tJ_model, model_base_name)

        # Optional dual generator T(theta, J_d). It has the same input/output
        # structure as S, but represents the inverse mixed-coordinate type-2 GF.
        self.dual_model_attr_name = dual_model_base_name
        self.dual_tJ_model = None
        self.dual_base_model = None
        if dual_model_base_name is not None:
            self.dual_tJ_model = nestynet.nets.NestyNet_Model(
                dual_model_base_name, nout, nx_internal, num_segments, gmodel_scale, dtype, device
            )
            self.dual_base_model = getattr(self.dual_tJ_model, dual_model_base_name)

    @property
    def has_dual_generator(self) -> bool:
        return self.dual_base_model is not None

    def _primary_grad(self, theta_d: torch.Tensor, J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = torch.cat([theta_d, J], dim=-1)
        g = self.base_model.grad(u)[:, 0, :] * self.tJmodel_scale
        return u, g

    def _dual_grad(self, theta: torch.Tensor, J_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.dual_base_model is None:
            raise RuntimeError("dual generator requested, but ActionFinder was constructed without dual_model_base_name")
        u = torch.cat([theta, J_d], dim=-1)
        g = self.dual_base_model.grad(u)[:, 0, :] * self.dual_tJmodel_scale
        return u, g

    def AB(self, theta_d: torch.Tensor, J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Primary mixed map (theta_d, J) -> (theta, J_d)."""
        _, g = self._primary_grad(theta_d, J)
        theta = theta_d + g[..., 3:6]
        J_d = J + g[..., 0:3]
        return theta, J_d

    def BA(self, theta: torch.Tensor, J_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dual mixed map (theta, J_d) -> (theta_d, J)."""
        _, g = self._dual_grad(theta, J_d)
        theta_d = theta + g[..., 3:6]
        J = J_d + g[..., 0:3]
        return theta_d, J

    def _legacy_solve_flat(self, x: torch.Tensor) -> torch.Tensor:
        td_vals = x[:, 0:3]
        Jd_vals = x[:, 3:6]
        J_vals = Jd_vals.clone()

        # Solver settings. Keep tol fairly tight because downstream implicit
        # differentiation assumes we are close to the actual root.
        tol = 1e-8
        max_picard = 20
        max_w4 = 100
        scale = self.tJmodel_scale

        I = nestynet_extras.root_utils.construct_identity_matrix(J_vals)
        momentum = torch.zeros_like(J_vals)
        active = torch.ones(J_vals.shape[0], dtype=torch.bool, device=J_vals.device)

        # 1) Masked Picard / fixed-point iterations, gradient-only.
        for _ in range(max_picard):
            if not active.any():
                break
            idx = active.nonzero(as_tuple=True)[0]
            tdJ_vals = torch.cat([td_vals[idx], J_vals[idx]], dim=-1)
            grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
            func_root = Jd_vals[idx] - grad_GF[:, 0:3] - J_vals[idx]
            m = func_root.abs().amax(dim=-1) > tol
            if m.any():
                J_vals[idx[m]] = J_vals[idx[m]] + func_root[m]
            active[idx] = m

        # 2) Masked W4 fallback on remaining points.
        for _ in range(max_w4):
            if not active.any():
                break
            idx = active.nonzero(as_tuple=True)[0]
            tdJ_vals = torch.cat([td_vals[idx], J_vals[idx]], dim=-1)
            grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
            func_root = Jd_vals[idx] - grad_GF[:, 0:3] - J_vals[idx]
            m = func_root.abs().amax(dim=-1) > tol
            if not m.any():
                active[idx] = False
                break

            idxm = idx[m]
            tdJm = tdJ_vals[m]
            fm = func_root[m]
            H = self.base_model.grad_grad(tdJm)[:, 0, :, :] * scale
            dfunc_dJ = -H[:, 0:3, 3:6] - I[idxm]
            J_new, p_new, _, _, _ = nestynet_extras.root_utils.W4_iteration(
                J_vals[idxm], momentum[idxm], fm, dfunc_dJ, I[idxm]
            )
            J_vals[idxm] = J_new
            momentum[idxm] = p_new
            active[idx] = m

        if self.verbose and active.any():
            idx = active.nonzero(as_tuple=True)[0]
            tdJ_vals = torch.cat([td_vals[idx], J_vals[idx]], dim=-1)
            grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
            func_root = Jd_vals[idx] - grad_GF[:, 0:3] - J_vals[idx]
            mx = func_root.abs().amax().item() if func_root.numel() else 0.0
            print(f"[ActionFinder] warning: root solve not converged for {idx.numel()}/{J_vals.shape[0]} samples; max|F|={mx:.3e}")

        tdJ_vals = torch.cat([td_vals, J_vals], dim=-1)
        grad_GF = self.base_model.grad(tdJ_vals)[:, 0, :] * scale
        t_vals = td_vals + grad_GF[:, 3:6]
        return torch.cat([t_vals, J_vals], dim=-1)

    @staticmethod
    def _safe_solve_3x3(A: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        try:
            return torch.linalg.solve(A, rhs)
        except RuntimeError:
            eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype).expand_as(A)
            reg = 1e-10 if A.dtype == torch.float64 else 1e-6
            return torch.linalg.solve(A + reg * eye, rhs)

    def _dual_newton_solve_flat(self, x: torch.Tensor, *, return_info: bool = False):
        if not self.has_dual_generator:
            out = self._legacy_solve_flat(x)
            if return_info:
                return out, {"mode": "legacy_no_dual", "fallback_count": int(x.shape[0])}
            return out

        td_vals = x[:, 0:3]
        Jd_vals = x[:, 3:6]
        J_vals = Jd_vals.clone()
        info = {
            "mode": "dual_newton",
            "fixed_point_iterations": self.dual_iterations,
            "newton_steps": self.newton_steps,
            "fallback_count": 0,
        }

        # Dual fixed-point seed, gradient-only: S_J then T_theta.
        for _ in range(max(0, self.dual_iterations)):
            theta_vals, _ = self.AB(td_vals, J_vals)
            _, J_next = self.BA(theta_vals, Jd_vals)
            alpha = max(0.0, min(1.0, self.dual_relaxation))
            J_vals = J_next if alpha == 1.0 else J_vals + alpha * (J_next - J_vals)

        # Canonical Newton projection onto J + S_theta(theta_d,J) - J_d = 0.
        I = nestynet_extras.root_utils.construct_identity_matrix(J_vals)
        root_max_before = None
        root_max_after = None
        for k in range(max(0, self.newton_steps)):
            tdJ_vals, grad_GF = self._primary_grad(td_vals, J_vals)
            root = J_vals + grad_GF[:, 0:3] - Jd_vals
            if k == 0:
                root_max_before = root.abs().amax(dim=-1)
            H = self.base_model.grad_grad(tdJ_vals)[:, 0, :, :] * self.tJmodel_scale
            droot_dJ = I + H[:, 0:3, 3:6]
            delta = self._safe_solve_3x3(droot_dJ, root.unsqueeze(-1)).squeeze(-1)
            if self.newton_backtracking:
                best_J = J_vals
                best_norm = root.abs().amax(dim=-1)
                for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    cand_J = J_vals - alpha * delta
                    _, cand_grad = self._primary_grad(td_vals, cand_J)
                    cand_root = cand_J + cand_grad[:, 0:3] - Jd_vals
                    cand_norm = cand_root.abs().amax(dim=-1)
                    improve = torch.isfinite(cand_norm) & (cand_norm < best_norm)
                    if improve.any():
                        best_J = torch.where(improve[:, None], cand_J, best_J)
                        best_norm = torch.where(improve, cand_norm, best_norm)
                J_vals = best_J
            else:
                J_vals = J_vals - delta

        tdJ_vals, grad_GF = self._primary_grad(td_vals, J_vals)
        root = J_vals + grad_GF[:, 0:3] - Jd_vals
        root_max_after = root.abs().amax(dim=-1)

        # Optional robust escape hatch. The goal is to make the new path safe:
        # if the dual seed is bad for a subset, the old solver fixes only those samples.
        bad = ~torch.isfinite(root_max_after)
        if self.fallback_to_legacy:
            bad = bad | (root_max_after > self.projection_tol)
            if bad.any():
                current_bad_norm = root_max_after[bad]
                out_bad = self._legacy_solve_flat(x[bad])
                legacy_J = out_bad[:, 3:6]
                _, legacy_grad = self._primary_grad(td_vals[bad], legacy_J)
                legacy_root = legacy_J + legacy_grad[:, 0:3] - Jd_vals[bad]
                legacy_norm = legacy_root.abs().amax(dim=-1)
                improve = torch.isfinite(legacy_norm) & (legacy_norm < current_bad_norm)
                if improve.any():
                    bad_idx = bad.nonzero(as_tuple=True)[0]
                    J_vals[bad_idx[improve]] = legacy_J[improve]
                info["fallback_attempt_count"] = int(bad.sum().item())
                info["fallback_count"] = int(improve.sum().item())
                tdJ_vals, grad_GF = self._primary_grad(td_vals, J_vals)
                root = J_vals + grad_GF[:, 0:3] - Jd_vals
                root_max_after = root.abs().amax(dim=-1)

        theta_vals = td_vals + grad_GF[:, 3:6]
        out = torch.cat([theta_vals, J_vals], dim=-1)

        if return_info:
            info["root_max_before_newton"] = None if root_max_before is None else float(root_max_before.max().item())
            info["root_max_after_newton"] = float(root_max_after.max().item()) if root_max_after.numel() else 0.0
            info["root_median_after_newton"] = float(root_max_after.median().item()) if root_max_after.numel() else 0.0
            return out, info
        return out

    def forward(self, tJ_in: torch.Tensor) -> torch.Tensor:
        nphase = tJ_in.shape[-1]
        assert nphase == 6, f"Expected (...,6) input, got {tJ_in.shape}"
        shp = tJ_in.shape[:-1]
        x = tJ_in.reshape(-1, 6)
        with torch.no_grad():
            solver = self.forward_solver.lower().replace("-", "_")
            if solver in {"legacy", "implicit", "w4", "root", "root_find", "root_finding"}:
                out = self._legacy_solve_flat(x)
            elif solver in {"dual", "dual_newton", "dual_fixed_point", "fixed_point"}:
                newton_steps_old = self.newton_steps
                if solver in {"dual_fixed_point", "fixed_point"}:
                    self.newton_steps = 0
                try:
                    out = self._dual_newton_solve_flat(x)
                finally:
                    self.newton_steps = newton_steps_old
            else:
                raise ValueError(f"Unknown ActionFinder.forward_solver={self.forward_solver!r}")
        return out.reshape(shp + (6,))

    def forward_with_info(self, tJ_in: torch.Tensor):
        """Return ``(theta,J)`` and diagnostics for the dual/Newton path."""
        nphase = tJ_in.shape[-1]
        assert nphase == 6, f"Expected (...,6) input, got {tJ_in.shape}"
        shp = tJ_in.shape[:-1]
        x = tJ_in.reshape(-1, 6)
        with torch.no_grad():
            solver = self.forward_solver.lower().replace("-", "_")
            if solver in {"legacy", "implicit", "w4", "root", "root_find", "root_finding"}:
                out = self._legacy_solve_flat(x)
                info = {"mode": "legacy"}
            else:
                newton_steps_old = self.newton_steps
                if solver in {"dual_fixed_point", "fixed_point"}:
                    self.newton_steps = 0
                try:
                    out, info = self._dual_newton_solve_flat(x, return_info=True)
                finally:
                    self.newton_steps = newton_steps_old
        return out.reshape(shp + (6,)), info

    # Convenience wrappers used by the optimizer/adaptors
    def setup_parameter_blocks(self):
        ok = self.tJ_model.setup_parameter_blocks()
        if self.dual_tJ_model is not None:
            ok2 = self.dual_tJ_model.setup_parameter_blocks()
            return bool(ok) and bool(ok2)
        return ok

    def set_all_parameters_to_fit(self):
        out = self.tJ_model.set_all_parameters_to_fit()
        if self.dual_tJ_model is not None:
            self.dual_tJ_model.set_all_parameters_to_fit()
        return out


class DualGeneratingFunctionAdaptor(nestynet.adaptors.SegmentedAdaptor):
    """Root-free supervised residuals for one side of a dual type-2 pair.

    ``side='AB'`` trains S(theta_d,J):
        (theta_d,J) -> (theta_hat, J_d_hat)

    ``side='BA'`` trains T(theta,J_d):
        (theta,J_d) -> (theta_d_hat, J_hat)

    The dataloader is expected to provide x=(theta_d,J_d) and y=(theta,J).
    Full mode uses periodic angle residuals plus linear action residuals.
    """
    has_linear_params = False

    def __init__(self, action_finder: ActionFinder, *, side: str,
                 dataloader=None, device=None, fit_actions_only: bool = False,
                 angle_weight: float = 1.0, action_weight: float = 1.0, **kw):
        side = side.upper()
        if side not in {"AB", "BA"}:
            raise ValueError("side must be 'AB' or 'BA'")
        if side == "BA" and not action_finder.has_dual_generator:
            raise RuntimeError("BA adaptor requires ActionFinder(..., dual_model_base_name='tJ_Model')")

        base = action_finder.base_model if side == "AB" else action_finder.dual_base_model
        super().__init__(base, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.side = side
        self.dataloader = dataloader
        self.fit_actions_only = bool(fit_actions_only)
        self.angle_weight = float(angle_weight)
        self.action_weight = float(action_weight)
        self.Nout_r = 3 if self.fit_actions_only else 9
        self.uses_dataloader = True
        if device is not None:
            self.to(device)

    @property
    def n_outputs(self) -> int:
        return self.Nout_r

    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        for blk in super().blocks(block_size, shuffle=shuffle):
            blk = dict(blk)
            blk["dimension_map"] = torch.full_like(blk["dimension_map"], -1)
            blk["owner"] = id(self)
            yield blk

    def _scale(self) -> float:
        return self.action_finder.tJmodel_scale if self.side == "AB" else self.action_finder.dual_tJmodel_scale

    def _parts(self, x: torch.Tensor, y: torch.Tensor):
        theta_d, J_d = x[..., 0:3], x[..., 3:6]
        theta, J = y[..., 0:3], y[..., 3:6]

        if self.side == "AB":
            model_input = torch.cat([theta_d, J], dim=-1)
            grad_GF = self.base_model.grad(model_input)[:, 0, :] * self._scale()
            angle_target = theta
            action_target = J_d
            angle_hat = theta_d + grad_GF[..., 3:6]
            action_hat = J + grad_GF[..., 0:3]
            grad_angle_slice = slice(3, 6)
            grad_action_slice = slice(0, 3)
        else:
            model_input = torch.cat([theta, J_d], dim=-1)
            grad_GF = self.base_model.grad(model_input)[:, 0, :] * self._scale()
            angle_target = theta_d
            action_target = J
            angle_hat = theta + grad_GF[..., 3:6]
            action_hat = J_d + grad_GF[..., 0:3]
            grad_angle_slice = slice(3, 6)
            grad_action_slice = slice(0, 3)

        return {
            "model_input": model_input,
            "angle_target": angle_target,
            "action_target": action_target,
            "angle_hat": angle_hat,
            "action_hat": action_hat,
            "grad_angle_slice": grad_angle_slice,
            "grad_action_slice": grad_action_slice,
        }

    def _residual_from_parts(self, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        r_action = self.action_weight * (parts["action_target"] - parts["action_hat"])
        if self.fit_actions_only:
            return r_action
        r_cos = self.angle_weight * (torch.cos(parts["angle_target"]) - torch.cos(parts["angle_hat"]))
        r_sin = self.angle_weight * (torch.sin(parts["angle_target"]) - torch.sin(parts["angle_hat"]))
        return torch.cat([r_cos, r_sin, r_action], dim=-1)

    def build_cache(self, data, **kw):
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        segments = kw.get("segments", None)

        parts = self._parts(x, y)
        r = self._residual_from_parts(parts)
        f = torch.cat([parts["angle_hat"], parts["action_hat"]], dim=-1)
        cache = {
            "x": x,
            "y": y,
            "y_sigma": y_sigma,
            "parts": parts,
            "model_input": parts["model_input"],
            "r": r,
            "f": f,
            "y_hat": f,
            "O": self.Nout_r,
        }
        if segments is None:
            return cache

        scale = self._scale()
        A = self.base_model.grad_analytic_jacobian(parts["model_input"], segments=segments).squeeze(1) * scale
        A_angle = A[..., parts["grad_angle_slice"], :]
        A_action = A[..., parts["grad_action_slice"], :]

        if self.fit_actions_only:
            J_r = -self.action_weight * A_action
        else:
            s = torch.sin(parts["angle_hat"]).unsqueeze(-1)
            c = torch.cos(parts["angle_hat"]).unsqueeze(-1)
            J_r = torch.cat([
                self.angle_weight * s * A_angle,
                -self.angle_weight * c * A_angle,
                -self.action_weight * A_action,
            ], dim=1)

        seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        _, _, _, _, global_map, _ = self.base_model.block_indices_for_segments(
            int(seg_t.min().item()), int(seg_t.max().item()) + 1, segments=seg_t
        )
        cache.update({
            "segments": segments,
            "global_map": global_map.to(device=x.device, dtype=torch.long).contiguous(),
            "J_r": J_r.contiguous(),
            "S": 1,
            "Pseg": int(J_r.size(-1)),
            "SegmentedModel": False,
        })
        return cache

    def _local_v(self, cache, v):
        P_loc = int(cache["J_r"].size(-1))
        if int(v.shape[0]) == P_loc:
            return v
        g = cache.get("global_map", None)
        if torch.is_tensor(g) and int(v.shape[0]) == int(self.num_parameters()):
            return v.index_select(0, g.to(device=v.device, dtype=torch.long))
        raise RuntimeError(f"direction length {tuple(v.shape)} is incompatible with local P={P_loc}")

    def residuals(self, cache, data=None, *, track_grad: bool = False):
        r = cache["r"]
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad: bool = False):
        cache = self.build_cache(data)
        return self.residuals(cache, data, track_grad=track_grad)

    def jacobian(self, cache, out_dim=None):
        J = cache["J_r"]
        return J if out_dim is None else J[:, int(out_dim):int(out_dim) + 1, :]

    def jvp(self, cache, v, out_dim=None):
        J = self.jacobian(cache, out_dim)
        v = self._local_v(cache, v)
        if v.ndim == 1:
            out = torch.einsum('bop,p->bo', J, v)
            return out[:, 0] if out_dim is not None else out
        out = torch.einsum('bop,pc->boc', J, v)
        return out[:, 0, :] if out_dim is not None else out

    def vjp(self, cache, w, out_dim=None):
        J = self.jacobian(cache, out_dim)
        if out_dim is not None:
            return torch.einsum('b,bp->p', w.reshape(-1), J[:, 0, :])
        return torch.einsum('bo,bop->op', w, J)

    def dense(self, cache, out_dim=None):
        J = self.jacobian(cache, out_dim)
        w = cache.get("sample_weights", None)
        if w is None:
            return torch.einsum('bop,boq->pq', J, J)
        if out_dim is not None:
            ww = w if w.ndim == 1 else w[..., int(out_dim)]
            return torch.einsum('b,bp,bq->pq', ww, J[:, 0, :], J[:, 0, :])
        if w.ndim == 1:
            w = w[:, None].expand(J.shape[0], J.shape[1])
        return torch.einsum('bo,bop,boq->pq', w, J, J)

    def diag(self, cache, out_dim=None):
        J = self.jacobian(cache, out_dim)
        w = cache.get("sample_weights", None)
        if w is None:
            return (J * J).sum(dim=(0, 1))
        if out_dim is not None:
            ww = w if w.ndim == 1 else w[..., int(out_dim)]
            return (ww[:, None] * J[:, 0, :].square()).sum(dim=0)
        if w.ndim == 1:
            w = w[:, None].expand(J.shape[0], J.shape[1])
        return (w[..., None] * J.square()).sum(dim=(0, 1))


class DualFixedPointTubeAdaptor(nestynet.adaptors.SegmentedAdaptor):
    """Detached consistency loss on the actual dual fixed-point query tube.

    The fast inverse queries the dual generator at
    ``(theta_d + S_J(theta_d, J_k), J_d)`` rather than only on the supervised
    ``(theta, J_d)`` manifold. This adaptor trains T on those off-manifold
    query points while detaching S and the unroll between steps, keeping LM
    Jacobians local to the dual generator.
    """
    has_linear_params = False

    def __init__(self, action_finder: ActionFinder, *,
                 dataloader=None, device=None, fit_actions_only: bool = False,
                 angle_weight: float = 1.0, action_weight: float = 1.0,
                 steps: int = 2, seed_alpha: float = 1.0,
                 detach_primary: bool = True, detach_between_steps: bool = True,
                 **kw):
        if not action_finder.has_dual_generator:
            raise RuntimeError("DualFixedPointTubeAdaptor requires a dual generator")

        super().__init__(action_finder.dual_base_model, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.dataloader = dataloader
        self.fit_actions_only = bool(fit_actions_only)
        self.angle_weight = float(angle_weight)
        self.action_weight = float(action_weight)
        self.steps = max(1, int(steps))
        self.seed_alpha = float(seed_alpha)
        self.detach_primary = bool(detach_primary)
        self.detach_between_steps = bool(detach_between_steps)
        self.Nout_step = 3 if self.fit_actions_only else 9
        self.Nout_r = self.Nout_step * self.steps
        self.uses_dataloader = True
        # FD sanity rebuilds detached query points after perturbing T, so it
        # checks a different function than this stop-gradient LM linearization.
        self.skip_jac_sanity = True
        if device is not None:
            self.to(device)

    @property
    def n_outputs(self) -> int:
        return self.Nout_r

    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        for blk in super().blocks(block_size, shuffle=shuffle):
            blk = dict(blk)
            blk["dimension_map"] = torch.full_like(blk["dimension_map"], -1)
            blk["owner"] = id(self)
            yield blk

    def _scale(self) -> float:
        return self.action_finder.dual_tJmodel_scale

    def _seed_actions(self, J_true: torch.Tensor, J_d: torch.Tensor) -> torch.Tensor:
        alpha = self.seed_alpha
        if alpha <= 0.0:
            return J_true
        if alpha >= 1.0:
            return J_d
        return (1.0 - alpha) * J_true + alpha * J_d

    def _residual_from_parts(self, parts: dict[str, torch.Tensor]) -> torch.Tensor:
        r_action = self.action_weight * (parts["action_target"] - parts["action_hat"])
        if self.fit_actions_only:
            return r_action
        r_cos = self.angle_weight * (torch.cos(parts["angle_target"]) - torch.cos(parts["angle_hat"]))
        r_sin = self.angle_weight * (torch.sin(parts["angle_target"]) - torch.sin(parts["angle_hat"]))
        return torch.cat([r_cos, r_sin, r_action], dim=-1)

    def _step_parts(self, theta_d: torch.Tensor, J_d: torch.Tensor,
                    J_true: torch.Tensor, J_seed: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.detach_primary:
            with torch.no_grad():
                theta_query, _ = self.action_finder.AB(theta_d, J_seed)
        else:
            theta_query, _ = self.action_finder.AB(theta_d, J_seed)

        model_input = torch.cat([theta_query, J_d], dim=-1)
        grad_GF = self.base_model.grad(model_input)[:, 0, :] * self._scale()
        angle_hat = theta_query + grad_GF[..., 3:6]
        action_hat = J_d + grad_GF[..., 0:3]

        return {
            "model_input": model_input,
            "angle_target": theta_d,
            "action_target": J_true,
            "angle_hat": angle_hat,
            "action_hat": action_hat,
            "grad_angle_slice": slice(3, 6),
            "grad_action_slice": slice(0, 3),
        }

    def build_cache(self, data, **kw):
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")
        x, y = data[0], data[1]
        y_sigma = data[2] if len(data) >= 3 else None
        segments = kw.get("segments", None)

        theta_d, J_d = x[..., 0:3], x[..., 3:6]
        J_true = y[..., 3:6]

        parts_list = []
        residual_list = []
        J_query = self._seed_actions(J_true, J_d)
        last_angle_hat = None
        last_action_hat = None

        for _ in range(self.steps):
            parts = self._step_parts(theta_d, J_d, J_true, J_query)
            parts_list.append(parts)
            residual_list.append(self._residual_from_parts(parts))
            last_angle_hat = parts["angle_hat"]
            last_action_hat = parts["action_hat"]
            J_query = last_action_hat.detach() if self.detach_between_steps else last_action_hat

        r = torch.cat(residual_list, dim=-1)
        f = torch.cat([last_angle_hat, last_action_hat], dim=-1)
        cache = {
            "x": x,
            "y": y,
            "y_sigma": y_sigma,
            "parts_list": parts_list,
            "r": r,
            "f": f,
            "y_hat": f,
            "O": self.Nout_r,
            "S": 1,
        }
        if segments is None:
            return cache

        scale = self._scale()
        jac_list = []
        for parts in parts_list:
            A = self.base_model.grad_analytic_jacobian(parts["model_input"], segments=segments).squeeze(1) * scale
            A_angle = A[..., parts["grad_angle_slice"], :]
            A_action = A[..., parts["grad_action_slice"], :]
            if self.fit_actions_only:
                J_r_step = -self.action_weight * A_action
            else:
                s = torch.sin(parts["angle_hat"]).unsqueeze(-1)
                c = torch.cos(parts["angle_hat"]).unsqueeze(-1)
                J_r_step = torch.cat([
                    self.angle_weight * s * A_angle,
                    -self.angle_weight * c * A_angle,
                    -self.action_weight * A_action,
                ], dim=1)
            jac_list.append(J_r_step)

        J_r = torch.cat(jac_list, dim=1)
        seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        _, _, _, _, global_map, _ = self.base_model.block_indices_for_segments(
            int(seg_t.min().item()), int(seg_t.max().item()) + 1, segments=seg_t
        )
        cache.update({
            "segments": segments,
            "global_map": global_map.to(device=x.device, dtype=torch.long).contiguous(),
            "J_r": J_r.contiguous(),
            "Pseg": int(J_r.size(-1)),
            "SegmentedModel": False,
        })
        return cache

    def _local_v(self, cache, v):
        P_loc = int(cache["J_r"].size(-1))
        if int(v.shape[0]) == P_loc:
            return v
        g = cache.get("global_map", None)
        if torch.is_tensor(g) and int(v.shape[0]) == int(self.num_parameters()):
            return v.index_select(0, g.to(device=v.device, dtype=torch.long))
        raise RuntimeError(f"direction length {tuple(v.shape)} is incompatible with local P={P_loc}")

    def residuals(self, cache, data=None, *, track_grad: bool = False):
        r = cache["r"]
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad: bool = False):
        cache = self.build_cache(data)
        return self.residuals(cache, data, track_grad=track_grad)

    def jacobian(self, cache, out_dim=None):
        J = cache["J_r"]
        return J if out_dim is None else J[:, int(out_dim):int(out_dim) + 1, :]

    def jvp(self, cache, v, out_dim=None):
        J = self.jacobian(cache, out_dim)
        v = self._local_v(cache, v)
        if v.ndim == 1:
            out = torch.einsum('bop,p->bo', J, v)
            return out[:, 0] if out_dim is not None else out
        out = torch.einsum('bop,pc->boc', J, v)
        return out[:, 0, :] if out_dim is not None else out

    def vjp(self, cache, w, out_dim=None):
        J = self.jacobian(cache, out_dim)
        if out_dim is not None:
            return torch.einsum('b,bp->p', w.reshape(-1), J[:, 0, :])
        return torch.einsum('bo,bop->op', w, J)

    def dense(self, cache, out_dim=None):
        J = self.jacobian(cache, out_dim)
        w = cache.get("sample_weights", None)
        if w is None:
            return torch.einsum('bop,boq->pq', J, J)
        if out_dim is not None:
            ww = w if w.ndim == 1 else w[..., int(out_dim)]
            return torch.einsum('b,bp,bq->pq', ww, J[:, 0, :], J[:, 0, :])
        if w.ndim == 1:
            w = w[:, None].expand(J.shape[0], J.shape[1])
        return torch.einsum('bo,bop,boq->pq', w, J, J)

    def diag(self, cache, out_dim=None):
        J = self.jacobian(cache, out_dim)
        w = cache.get("sample_weights", None)
        if w is None:
            return (J * J).sum(dim=(0, 1))
        if out_dim is not None:
            ww = w if w.ndim == 1 else w[..., int(out_dim)]
            return (ww[:, None] * J[:, 0, :].square()).sum(dim=0)
        if w.ndim == 1:
            w = w[:, None].expand(J.shape[0], J.shape[1])
        return (w[..., None] * J.square()).sum(dim=(0, 1))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    return float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return bool(default)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_float_tuple(name: str, default) -> tuple[float, ...]:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return tuple(float(x) for x in default)
    vals = raw.replace(",", " ").split()
    if not vals:
        return tuple(float(x) for x in default)
    return tuple(float(x) for x in vals)


def _clone_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _primary_root_stats(model: ActionFinder, x: torch.Tensor, J: torch.Tensor,
                        *, include_condition: bool = False) -> dict[str, float]:
    x = x.reshape(-1, 6)
    J = J.reshape(-1, 3)
    if x.numel() == 0:
        return {"root_max": 0.0, "root_median": 0.0, "root_p95": 0.0, "root_p99": 0.0, "root_rms": 0.0}
    theta_d = x[:, 0:3]
    J_d = x[:, 3:6]
    tdJ, grad_GF = model._primary_grad(theta_d, J)
    root = J + grad_GF[:, 0:3] - J_d
    root_norm = root.abs().amax(dim=-1)
    root_p95 = torch.quantile(root_norm, 0.95) if root_norm.numel() else torch.tensor(0.0, device=x.device)
    root_p99 = torch.quantile(root_norm, 0.99) if root_norm.numel() else torch.tensor(0.0, device=x.device)
    stats = {
        "root_max": float(root_norm.max().item()),
        "root_median": float(root_norm.median().item()),
        "root_p95": float(root_p95.item()),
        "root_p99": float(root_p99.item()),
        "root_rms": float(root.square().mean().sqrt().item()),
    }
    if include_condition:
        H = model.base_model.grad_grad(tdJ)[:, 0, :, :] * model.tJmodel_scale
        eye = torch.eye(3, device=x.device, dtype=x.dtype)[None]
        cond = torch.linalg.cond(eye + H[:, 0:3, 3:6])
        stats["cond_median"] = float(cond.median().item())
        stats["cond_max"] = float(cond.max().item())
    return stats


def _dual_contraction_stats(model: ActionFinder, x: torch.Tensor, y: torch.Tensor,
                            *, steps: int = 2) -> list[dict[str, float]]:
    if not model.has_dual_generator:
        return []
    x = x.reshape(-1, 6)
    y = y.reshape(-1, 6)
    if x.numel() == 0:
        return []

    theta_d = x[:, 0:3]
    J_d = x[:, 3:6]
    J_true = y[:, 3:6]
    J_vals = J_d.clone()
    alpha = max(0.0, min(1.0, float(model.dual_relaxation)))
    out: list[dict[str, float]] = []
    eps = torch.as_tensor(1e-12, device=x.device, dtype=x.dtype)

    for _ in range(max(0, int(steps))):
        err0 = (J_vals - J_true).norm(dim=-1)
        theta_vals, _ = model.AB(theta_d, J_vals)
        _, J_next = model.BA(theta_vals, J_d)
        if alpha != 1.0:
            J_next = J_vals + alpha * (J_next - J_vals)
        err1 = (J_next - J_true).norm(dim=-1)
        ratio = err1 / torch.maximum(err0, eps)
        out.append({
            "median": float(ratio.median().item()),
            "p95": float(torch.quantile(ratio, 0.95).item()),
            "p99": float(torch.quantile(ratio, 0.99).item()),
            "mean": float(ratio.mean().item()),
        })
        J_vals = J_next
    return out


def _predict_with_settings(model: ActionFinder, x: torch.Tensor, **settings):
    old = {}
    for key, value in settings.items():
        if value is None:
            continue
        old[key] = getattr(model, key)
        setattr(model, key, value)
    t0 = time.perf_counter()
    try:
        pred, info = model.forward_with_info(x)
    finally:
        for key, value in old.items():
            setattr(model, key, value)
    return pred, info, time.perf_counter() - t0


def _action_error_summary(model: ActionFinder, x: torch.Tensor, y: torch.Tensor,
                          *, solver: str, include_condition: bool = False,
                          **settings) -> dict[str, float]:
    pred, info, elapsed = _predict_with_settings(model, x, forward_solver=solver, **settings)
    dJ = pred[:, 3:6] - y[:, 3:6]
    stats = _primary_root_stats(model, x, pred[:, 3:6], include_condition=include_condition)
    stats.update({
        "J_rmse": float(dJ.square().mean().sqrt().item()),
        "J_mad": float(dJ.abs().mean().item()),
        "J_max": float(dJ.abs().max().item()),
        "fallback": float(info.get("fallback_count", 0)),
        "fallback_attempt": float(info.get("fallback_attempt_count", info.get("fallback_count", 0))),
        "ms": 1.0e3 * elapsed,
    })
    return stats


def _format_mode_summary(name: str, stats: dict[str, float]) -> str:
    base = (
        f"{name}: J_RMSE={stats['J_rmse']:.3e}, <|dJ|>={stats['J_mad']:.3e}, "
        f"root_p95={stats['root_p95']:.3e}, root_p99={stats['root_p99']:.3e}, "
        f"root_max={stats['root_max']:.3e}, fallback={int(stats.get('fallback', 0))}"
        f"/{int(stats.get('fallback_attempt', stats.get('fallback', 0)))}, "
        f"time={stats['ms']:.1f}ms"
    )
    if "cond_median" in stats:
        base += f", cond_med={stats['cond_median']:.2e}, cond_max={stats['cond_max']:.2e}"
    return base


def main():
    prng_global = initialize_environment(seed=42)

    # ------------------------------------------------------------------
    # Problem / data settings
    # ------------------------------------------------------------------
    NPhase = 6
    NStars_per_stream = 10

    pos_scale = 20.0
    vel_scale = 200.0
    J_scale = pos_scale * vel_scale
    T_scale = vel_scale / pos_scale

    astro_constants = nestynet_extras.astro_utils.AstroConstants()
    astro_constants.scale_units(pos_scale, vel_scale)

    genname_root = 'generate_orbits0'
    fitsdata_name = os.path.join(os.path.dirname(__file__), 'data', f'{genname_root}.fits')

    # Dataset sizing / batching. The default is the same one-batch setup as
    # ActionAngles.py, but these env vars make short diagnostics easy:
    #   AA_DUAL_PROFILE=smoke AA_DUAL_EPOCH_SCALE=0.02 python ...
    batch_size = _env_int("AA_DUAL_BATCH_SIZE", 1000)
    ndata_select = batch_size * _env_int("AA_DUAL_NDATA_MULT", 1)
    ndata_select_val = batch_size * _env_int("AA_DUAL_NDATA_MULT_VAL", 1)

    # ------------------------------------------------------------------
    # Model / optimizer settings
    # ------------------------------------------------------------------
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_base_name = 'tJ_Model'
    num_segments = 10
    Gmodel_scale = 0.1
    profile = os.environ.get("AA_DUAL_PROFILE", "staged").strip().lower()
    epoch_scale = _env_float("AA_DUAL_EPOCH_SCALE", 1.0)
    use_tube = _env_bool("AA_DUAL_USE_TUBE", False)
    tube_mode = os.environ.get("AA_DUAL_TUBE_MODE", "fixed").strip().lower()
    use_operator_tube = (
        _env_bool("AA_DUAL_USE_OPERATOR_TUBE", False)
        or (use_tube and tube_mode in {"operator", "operator_tube", "newton_teacher", "teacher"})
    )
    use_fixed_tube = use_tube and not use_operator_tube
    tube_weight = _env_float("AA_DUAL_TUBE_WEIGHT", 0.5)
    tube_fit_actions_only = _env_bool("AA_DUAL_TUBE_ACTION_ONLY", False)

    model = ActionFinder(
        model_base_name, NPhase, num_segments, Gmodel_scale, dtype, device,
        dual_model_base_name=model_base_name,
        forward_solver='dual_newton',
        dual_iterations=_env_int("AA_DUAL_FIXED_POINT_ITERS", 4),
        newton_steps=_env_int("AA_DUAL_NEWTON_STEPS", 1),
        projection_tol=_env_float("AA_DUAL_PROJECTION_TOL", 1e-6),
        fallback_to_legacy=_env_bool("AA_DUAL_FALLBACK", False),
        dual_relaxation=_env_float("AA_DUAL_RELAXATION", 0.8),
        newton_backtracking=_env_bool("AA_DUAL_NEWTON_BACKTRACK", True),
    ).to(device).to(dtype)
    total_params = sum(p.numel() for p in model.parameters())
    total_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params} Trainable parameters: {total_params_trainable}")

    # ------------------------------------------------------------------
    # Dataloaders
    # ------------------------------------------------------------------
    if not os.path.exists(fitsdata_name):
        raise FileNotFoundError(
            f"Could not find orbit FITS file: {fitsdata_name}\n"
            "(expected under examples/Hamiltonian/data/)"
        )

    dataset_train = nestynet.dataloader.OrbitDataset(
        fitsdata_name,
        mode='train',
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        get_data_function=nestynet_extras.orbit_utils.get_orbit_data_as_pandas,
        astro_constants=astro_constants,
        prng_global=prng_global,
        NStars_per_stream=NStars_per_stream,
        NPhase=NPhase,
        np_dtype=np_dtype,
        GDF_NStars_per_stream=NStars_per_stream,
        GDF_astro_constants=astro_constants,
        pos_scale=pos_scale,
        vel_scale=vel_scale,
        J_scale=J_scale,
        T_scale=T_scale,
    )

    dataset_val = nestynet.dataloader.OrbitDataset(
        fitsdata_name,
        mode='validation',
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        get_data_function=nestynet_extras.orbit_utils.get_orbit_data_as_pandas,
        astro_constants=astro_constants,
        prng_global=prng_global,
        NStars_per_stream=NStars_per_stream,
        NPhase=NPhase,
        np_dtype=np_dtype,
        GDF_NStars_per_stream=NStars_per_stream,
        GDF_astro_constants=astro_constants,
        pos_scale=pos_scale,
        vel_scale=vel_scale,
        J_scale=J_scale,
        T_scale=T_scale,
    )

    datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
    datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print(f"device: {device}, dtype: {dtype}")
    print(f"Size of datasets: training={len(dataset_train)}, validation={len(dataset_val)}")

    # ------------------------------------------------------------------
    # Staged root-free training
    # ------------------------------------------------------------------
    def scaled_epochs(n: int) -> int:
        return max(0, int(round(float(n) * epoch_scale)))

    def operator_tube_cfg():
        return {
            "ba_angle_weight": _env_float("AA_DUAL_OP_TUBE_BA_ANGLE_WEIGHT", 0.1),
            "ba_action_weight": _env_float("AA_DUAL_OP_TUBE_BA_ACTION_WEIGHT", 1.0),
            "relax_alpha": _env_float("AA_DUAL_OP_TUBE_RELAX_ALPHA", model.dual_relaxation),
            "seed_betas": _env_float_tuple("AA_DUAL_OP_TUBE_SEED_BETAS", (1.0, 1.25, 1.5, 2.0)),
            "newton_teacher_weight": _env_float("AA_DUAL_OP_TUBE_TEACHER_WEIGHT", 0.5),
            "contraction_weight": _env_float("AA_DUAL_OP_TUBE_CONTRACTION_WEIGHT", 0.05),
            "hard_weight_scale": _env_float("AA_DUAL_OP_TUBE_HARD_WEIGHT_SCALE", 1.0),
            "hard_weight_exponent": _env_float("AA_DUAL_OP_TUBE_HARD_WEIGHT_EXPONENT", 1.0),
            "hard_weight_clip": _env_float("AA_DUAL_OP_TUBE_HARD_WEIGHT_CLIP", 8.0),
            "newton_backtrack_factors": _env_float_tuple(
                "AA_DUAL_OP_TUBE_BACKTRACK_FACTORS",
                (1.0, 0.5, 0.25, 0.125, 0.0),
            ),
            "fd_epsilon": _env_float("AA_DUAL_OP_TUBE_FD_EPS", 1e-5),
        }

    def stage_specs():
        if profile in {"old", "full", "monolithic"}:
            return [{
                "name": "full_dual_legacy_objective",
                "param_scope": "both",
                "epochs": scaled_epochs(_env_int("AA_DUAL_FULL_EPOCHS", 1000)),
                "patience": _env_int("AA_DUAL_PATIENCE", 1),
                "providers": [
                    {"side": "AB", "fit_actions_only": False, "angle_weight": 1.0, "action_weight": 1.0},
                    {"side": "BA", "fit_actions_only": False, "angle_weight": 1.0, "action_weight": 1.0},
                ],
            }]
        if profile in {"action", "action_only", "s_action"}:
            return [{
                "name": "S_action",
                "param_scope": "AB",
                "epochs": scaled_epochs(_env_int("AA_DUAL_S_ACTION_EPOCHS", 1000)),
                "patience": _env_int("AA_DUAL_PATIENCE", 80),
                "providers": [
                    {"side": "AB", "fit_actions_only": True, "angle_weight": 0.0, "action_weight": 1.0},
                ],
            }]
        if profile == "smoke":
            return [
                {
                    "name": "S_action",
                    "param_scope": "AB",
                    "epochs": max(1, scaled_epochs(_env_int("AA_DUAL_S_ACTION_EPOCHS", 4))),
                    "patience": 4,
                    "providers": [
                        {"side": "AB", "fit_actions_only": True, "angle_weight": 0.0, "action_weight": 1.0},
                    ],
                },
                {
                    "name": "T_action",
                    "param_scope": "BA",
                    "epochs": max(1, scaled_epochs(_env_int("AA_DUAL_T_ACTION_EPOCHS", 4))),
                    "patience": 4,
                    "providers": [] if use_operator_tube else [
                        {"side": "BA", "fit_actions_only": True, "angle_weight": 0.0, "action_weight": 1.0},
                    ],
                    "operator_tube": [] if not use_operator_tube else [operator_tube_cfg()],
                    "tube": [] if not use_fixed_tube else [{
                        "weight": tube_weight,
                        "fit_actions_only": tube_fit_actions_only,
                        "angle_weight": _env_float("AA_DUAL_TUBE_ANGLE_WEIGHT", 0.5),
                        "action_weight": _env_float("AA_DUAL_TUBE_ACTION_WEIGHT", 1.0),
                        "steps": _env_int("AA_DUAL_TUBE_STEPS", 2),
                        "seed_alpha": _env_float("AA_DUAL_TUBE_SEED_ALPHA", 1.0),
                    }],
                },
            ]
        return [
            {
                "name": "S_action",
                "param_scope": "AB",
                "epochs": scaled_epochs(_env_int("AA_DUAL_S_ACTION_EPOCHS", 450)),
                "patience": _env_int("AA_DUAL_PATIENCE_S", 80),
                "providers": [
                    {"side": "AB", "fit_actions_only": True, "angle_weight": 0.0, "action_weight": 1.0},
                ],
            },
            {
                "name": "S_angle_light",
                "param_scope": "AB",
                "epochs": scaled_epochs(_env_int("AA_DUAL_S_ANGLE_EPOCHS", 150)),
                "patience": _env_int("AA_DUAL_PATIENCE_S_ANGLE", 35),
                "providers": [
                    {"side": "AB", "fit_actions_only": False, "angle_weight": 0.03, "action_weight": 1.0},
                ],
            },
            {
                "name": "T_action",
                "param_scope": "BA",
                "epochs": scaled_epochs(_env_int("AA_DUAL_T_ACTION_EPOCHS", 350)),
                "patience": _env_int("AA_DUAL_PATIENCE_T", 60),
                "providers": [] if use_operator_tube else [
                    {"side": "BA", "fit_actions_only": True, "angle_weight": 0.0, "action_weight": 1.0},
                ],
                "operator_tube": [] if not use_operator_tube else [operator_tube_cfg()],
                "tube": [] if not use_fixed_tube else [{
                    "weight": tube_weight,
                    "fit_actions_only": tube_fit_actions_only,
                    "angle_weight": _env_float("AA_DUAL_TUBE_ANGLE_WEIGHT", 0.5),
                    "action_weight": _env_float("AA_DUAL_TUBE_ACTION_WEIGHT", 1.0),
                    "steps": _env_int("AA_DUAL_TUBE_STEPS", 2),
                    "seed_alpha": _env_float("AA_DUAL_TUBE_SEED_ALPHA", 1.0),
                }],
            },
            {
                "name": "dual_joint_polish",
                "param_scope": "both",
                "epochs": scaled_epochs(_env_int("AA_DUAL_POLISH_EPOCHS", 0)),
                "patience": _env_int("AA_DUAL_PATIENCE_POLISH", 25),
                "providers": [
                    {"side": "AB", "fit_actions_only": False, "angle_weight": 0.015, "action_weight": 1.0},
                    {"side": "BA", "fit_actions_only": False, "angle_weight": 0.015, "action_weight": 1.0},
                ],
            },
        ]

    def make_factory(dataloader, providers_cfg):
        def factory(opt):
            providers = [
                DualGeneratingFunctionAdaptor(
                    model,
                    side=cfg_["side"],
                    dataloader=dataloader,
                    device=device,
                    fit_actions_only=cfg_.get("fit_actions_only", False),
                    angle_weight=cfg_.get("angle_weight", 1.0),
                    action_weight=cfg_.get("action_weight", 1.0),
                )
                for cfg_ in providers_cfg
            ]
            return nestynet.optimizer.ResidualsModule(providers, dataloader=dataloader, device=device)
        return factory

    def make_tube_factory(dataloader, tube_cfg):
        def factory(opt):
            adaptor = DualFixedPointTubeAdaptor(
                model,
                dataloader=dataloader,
                device=device,
                fit_actions_only=tube_cfg.get("fit_actions_only", False),
                angle_weight=tube_cfg.get("angle_weight", 0.5),
                action_weight=tube_cfg.get("action_weight", 1.0),
                steps=tube_cfg.get("steps", 2),
                seed_alpha=tube_cfg.get("seed_alpha", 1.0),
                detach_primary=tube_cfg.get("detach_primary", True),
                detach_between_steps=tube_cfg.get("detach_between_steps", True),
            )
            return nestynet.optimizer.ResidualsModule(
                [adaptor],
                dataloader=dataloader,
                device=device,
                weight=tube_cfg.get("weight", 0.5),
            )
        return factory

    def make_operator_tube_factories(dataloader, tube_cfg):
        if DualNewtonTeacherTubeAdaptor is None or DualContractionTubeAdaptor is None:
            raise RuntimeError(
                "AA_DUAL_TUBE_MODE=operator requires examples/Hamiltonian/"
                "ActionAngles_dual_operator_tube.py with operator-tube adaptors"
            )

        factories = []
        ba_angle_weight = float(tube_cfg.get("ba_angle_weight", 0.1))
        ba_action_weight = float(tube_cfg.get("ba_action_weight", 1.0))
        teacher_weight = float(tube_cfg.get("newton_teacher_weight", 0.5))
        contraction_weight = float(tube_cfg.get("contraction_weight", 0.05))

        if ba_angle_weight != 0.0 or ba_action_weight != 0.0:
            def ba_factory(opt):
                ba = DualGeneratingFunctionAdaptor(
                    model,
                    side="BA",
                    dataloader=dataloader,
                    device=device,
                    fit_actions_only=False,
                    angle_weight=ba_angle_weight,
                    action_weight=ba_action_weight,
                )
                return nestynet.optimizer.ResidualsModule([ba], dataloader=dataloader, device=device)

            factories.append(ba_factory)

        common = {
            "relax_alpha": tube_cfg.get("relax_alpha", model.dual_relaxation),
            "seed_betas": tube_cfg.get("seed_betas", (1.0, 1.25, 1.5, 2.0)),
            "hard_weight_scale": tube_cfg.get("hard_weight_scale", 1.0),
            "hard_weight_exponent": tube_cfg.get("hard_weight_exponent", 1.0),
            "hard_weight_clip": tube_cfg.get("hard_weight_clip", 8.0),
            "newton_backtrack_factors": tube_cfg.get(
                "newton_backtrack_factors",
                (1.0, 0.5, 0.25, 0.125, 0.0),
            ),
            "fd_epsilon": tube_cfg.get("fd_epsilon", 1e-5),
        }

        if teacher_weight != 0.0:
            def teacher_factory(opt):
                teacher = DualNewtonTeacherTubeAdaptor(
                    model,
                    dataloader=dataloader,
                    device=device,
                    weight=teacher_weight,
                    **common,
                )
                return nestynet.optimizer.ResidualsModule([teacher], dataloader=dataloader, device=device)

            factories.append(teacher_factory)

        if contraction_weight != 0.0:
            def contraction_factory(opt):
                contraction = DualContractionTubeAdaptor(
                    model,
                    dataloader=dataloader,
                    device=device,
                    weight=contraction_weight,
                    **common,
                )
                return nestynet.optimizer.ResidualsModule([contraction], dataloader=dataloader, device=device)

            factories.append(contraction_factory)

        return factories

    def make_stage_factories(dataloader, stage):
        factories = []
        providers_cfg = stage.get("providers", ())
        if providers_cfg:
            factories.append(make_factory(dataloader, providers_cfg))
        for tube_cfg in stage.get("operator_tube", ()) or ():
            factories.extend(make_operator_tube_factories(dataloader, tube_cfg))
        for tube_cfg in stage.get("tube", ()) or ():
            factories.append(make_tube_factory(dataloader, tube_cfg))
        if not factories:
            raise RuntimeError(f"stage {stage.get('name')} has no residual providers")
        return factories

    def params_for_stage(stage: dict):
        scope = str(stage.get("param_scope", "both")).upper()
        if scope == "AB":
            return list(model.base_model.parameters())
        if scope == "BA":
            if model.dual_base_model is None:
                raise RuntimeError("BA stage requested but model has no dual generator")
            return list(model.dual_base_model.parameters())
        if scope in {"BOTH", "ALL"}:
            return list(model.parameters())
        raise ValueError(f"Unknown stage param_scope={stage.get('param_scope')!r}")

    diag_n = _env_int("AA_DUAL_DIAG_N", 512)
    select_n = _env_int("AA_DUAL_SELECT_N", 10000)
    select_every = max(1, _env_int("AA_DUAL_SELECT_EVERY", 5))
    with torch.no_grad():
        batch_select = next(iter(datagen_val))
        x_select, y_select = batch_select
        x_select = x_select.view(-1, x_select.size(-1)).to(device=device, dtype=dtype)
        y_select = y_select.view(-1, y_select.size(-1)).to(device=device, dtype=dtype)
        x_select = x_select[:min(select_n, x_select.shape[0])]
        y_select = y_select[:min(select_n, y_select.shape[0])]

    def stage_selection_metric(stage: dict) -> tuple[float, str]:
        providers_cfg = stage.get("providers", ())
        primary = _primary_root_stats(model, x_select, y_select[:, 3:6])
        has_ba = (
            any(str(p.get("side", "")).upper() == "BA" for p in providers_cfg)
            or bool(stage.get("operator_tube", ()))
        )
        if not has_ba:
            return primary["root_rms"], f"primary_root_rms={primary['root_rms']:.3e}"

        fixed = _action_error_summary(
            model, x_select, y_select,
            solver="dual_fixed_point",
            fallback_to_legacy=False,
            newton_steps=0,
            include_condition=False,
        )
        projected = _action_error_summary(
            model, x_select, y_select,
            solver="dual_newton",
            fallback_to_legacy=False,
            newton_steps=1,
            include_condition=False,
        )
        metric = (
            fixed["J_rmse"]
            + primary["root_rms"]
            + projected["root_rms"]
            + 0.05 * projected["root_max"]
        )
        return metric, (
            f"dual_fixed_J_RMSE={fixed['J_rmse']:.3e}, "
            f"primary_root_rms={primary['root_rms']:.3e}, "
            f"dual1N_root_rms={projected['root_rms']:.3e}, "
            f"dual1N_root_max={projected['root_max']:.3e}"
        )

    def make_reporter(stage_name: str):
        def reporter(opt, ctx):
            rm_list = ctx.get('residual_modules') or ()
            if not rm_list:
                return
            rm = rm_list[0]
            if rm.dataloader is None:
                return
            try:
                batch = next(iter(rm.dataloader))
            except StopIteration:
                return
            data = rm.get_data_batch(batch, ctx.get('device', device))
            x, y = data[0], data[1]
            r = rm.fun_residuals(None, ctx.get('model'), (x, y))
            x_diag = x[:min(diag_n, x.shape[0])]
            y_diag = y[:min(diag_n, y.shape[0])]
            true_root = _primary_root_stats(model, x_diag, y_diag[:, 3:6])
            dual_stats = _action_error_summary(
                model, x_diag, y_diag,
                solver="dual_newton",
                fallback_to_legacy=False,
                newton_steps=model.newton_steps,
            )
            print(
                f"[{stage_name}] Iter {ctx['it']}, f_sq={ctx['f_sq']:.6g}, "
                f"lam={ctx['lam']:.3e}, <|r_stage|>={r.abs().mean().item():.6e}, "
                f"trueJ_root_max={true_root['root_max']:.3e}, "
                f"dual J_RMSE={dual_stats['J_rmse']:.3e}, "
                f"dual root_max={dual_stats['root_max']:.3e}"
            )
        return reporter

    all_training_losses = []
    all_validation_losses = []
    specs = [s for s in stage_specs() if int(s.get("epochs", 0)) > 0]
    print(
        f"AA_DUAL_PROFILE={profile}, epoch_scale={epoch_scale}, "
        f"use_tube={use_tube}, tube_mode={tube_mode}, stages={[s['name'] for s in specs]}"
    )

    for stage in specs:
        stage_name = stage["name"]
        epochs = int(stage["epochs"])
        print(f"\n=== Stage: {stage_name} ({epochs} LM iterations) ===")

        cfg = nestynet.optimizer.LMConfig(
            LM_strategy='direct_solve',
            max_iter=epochs,
            chisq_tol=1e-10,
            iter_info=_env_int("AA_DUAL_ITER_INFO", 10),
            verbose_action_angles=False,
        )

        opt = nestynet.optimizer.Predictive_LM_Optimizer(
            params=params_for_stage(stage),
            residual_module_factories=make_stage_factories(datagen_train, stage),
            residual_module_factories_val=make_stage_factories(datagen_val, stage),
            cfg=cfg,
        )
        opt.add_reporter(make_reporter(stage_name))

        best_state = _clone_state(model)
        best_metric, best_metric_text = stage_selection_metric(stage)
        print(f"Stage {stage_name} initial selection metric: {best_metric_text}")
        stale = 0
        patience = int(stage.get("patience", 30))
        min_delta = float(stage.get("min_delta", 0.0))

        for epoch in range(epochs):
            loss, loss_val = opt.step()
            all_training_losses.append((stage_name, loss))
            all_validation_losses.append((stage_name, loss_val))
            halted = bool(opt.state.get('halt'))
            if (epoch + 1) % select_every == 0 or epoch + 1 >= epochs or halted:
                metric, metric_text = stage_selection_metric(stage)
                if metric < best_metric - min_delta:
                    best_metric = metric
                    best_metric_text = metric_text
                    best_state = _clone_state(model)
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        print(
                            f"Stage {stage_name} validation plateau at epoch {epoch + 1}; "
                            f"best selection metric: {best_metric_text}"
                        )
                        break
            if halted:
                print(f"Stage {stage_name} halted at epoch {epoch + 1}")
                break

        model.load_state_dict(best_state)

        with torch.no_grad():
            batch = next(iter(datagen_val))
            x, y = batch
            x = x.view(-1, x.size(-1)).to(device=device, dtype=dtype)
            y = y.view(-1, y.size(-1)).to(device=device, dtype=dtype)
            x_diag = x[:min(max(diag_n, 1), x.shape[0])]
            y_diag = y[:min(max(diag_n, 1), y.shape[0])]
            true_root = _primary_root_stats(model, x_diag, y_diag[:, 3:6])
            print(
                f"Stage {stage_name} checkpoint: true-J primary root "
                f"max={true_root['root_max']:.3e}, rms={true_root['root_rms']:.3e}"
            )

    # ------------------------------------------------------------------
    # Final evaluation on one flattened validation batch
    # ------------------------------------------------------------------
    with torch.no_grad():
        batch = next(iter(datagen_val))
        x, y = batch
        x = x.view(-1, x.size(-1)).to(device=device, dtype=dtype)
        y = y.view(-1, y.size(-1)).to(device=device, dtype=dtype)
        print("\nFinal validation diagnostics:")
        modes = [
            ("legacy", {"solver": "legacy", "include_condition": True}),
            ("dual_fixed", {
                "solver": "dual_fixed_point",
                "fallback_to_legacy": False,
                "newton_steps": 0,
                "include_condition": False,
            }),
            ("dual+1N nofb", {
                "solver": "dual_newton",
                "fallback_to_legacy": False,
                "newton_steps": 1,
                "include_condition": True,
            }),
            ("dual+2N nofb", {
                "solver": "dual_newton",
                "fallback_to_legacy": False,
                "newton_steps": 2,
                "include_condition": True,
            }),
            ("dual+1N safe", {
                "solver": "dual_newton",
                "fallback_to_legacy": True,
                "newton_steps": 1,
                "include_condition": True,
            }),
        ]
        for name, kwargs in modes:
            include_condition = bool(kwargs.pop("include_condition", False))
            stats = _action_error_summary(model, x, y, include_condition=include_condition, **kwargs)
            print(_format_mode_summary(name, stats))
        contractions = _dual_contraction_stats(model, x, y, steps=2)
        if contractions:
            pieces = [
                f"step{i + 1}: median={c['median']:.3e}, p95={c['p95']:.3e}, p99={c['p99']:.3e}"
                for i, c in enumerate(contractions)
            ]
            print("dual fixed-point contraction ratios: " + "; ".join(pieces))


if __name__ == '__main__':
    main()
