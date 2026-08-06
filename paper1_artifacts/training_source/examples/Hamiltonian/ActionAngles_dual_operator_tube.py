# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
import nestynet_extras
from nestynet.default_setup import dtype, initialize_environment, np_dtype

if __name__ == "__main__" and os.environ.get("AA_DUAL_OPERATOR_STANDALONE", "").strip().lower() not in {"1", "true", "yes", "on"}:
    os.environ.setdefault("AA_DUAL_USE_TUBE", "1")
    os.environ.setdefault("AA_DUAL_TUBE_MODE", "operator")
    os.environ.setdefault("AA_DUAL_RELAXATION", "0.5")
    os.environ.setdefault("AA_DUAL_OP_TUBE_RELAX_ALPHA", os.environ["AA_DUAL_RELAXATION"])
    from ActionAngles_dual import main as _live_main

    _live_main()
    raise SystemExit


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
                 fallback_to_legacy: bool = True, verbose: bool = False):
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
            _, J_vals = self.BA(theta_vals, Jd_vals)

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
                out_bad = self._legacy_solve_flat(x[bad])
                J_vals[bad] = out_bad[:, 3:6]
                info["fallback_count"] = int(bad.sum().item())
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
                out, info = self._dual_newton_solve_flat(x, return_info=True)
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


class _DualTubeAdaptorBase(nestynet.adaptors.SegmentedAdaptor):
    """Common machinery for detached fixed-point tube losses on the dual T-model.

    The tube lives on the actual fixed-J_d query slice used by inference:

        Q_0 = theta_d + S_J(theta_d, J_seed)
        J_BA = J_d + T_theta(Q_0, J_d)
        J_+  = (1-alpha) J_seed + alpha J_BA

    All S-side quantities are treated as constants for the LM Jacobian, so these
    adaptors train only the dual generator T while matching the real inference
    geometry.
    """
    has_linear_params = False

    def __init__(self, action_finder: ActionFinder, *, dataloader=None, device=None,
                 relax_alpha: float = 1.0,
                 seed_betas=(1.0, 1.25, 1.5, 2.0),
                 weight: float = 1.0,
                 hard_weight_scale: float = 1.0,
                 hard_weight_exponent: float = 1.0,
                 hard_weight_clip: float = 8.0,
                 newton_backtrack_factors=(1.0, 0.5, 0.25, 0.125, 0.0),
                 fd_epsilon: float = 1e-5,
                 **kw):
        if not action_finder.has_dual_generator:
            raise RuntimeError("Dual tube adaptors require ActionFinder(..., dual_model_base_name='tJ_Model')")
        super().__init__(action_finder.dual_base_model, **kw)
        object.__setattr__(self, "action_finder", action_finder)
        self.dataloader = dataloader
        self.relax_alpha = float(relax_alpha)
        self.seed_betas = tuple(float(b) for b in seed_betas)
        if len(self.seed_betas) == 0:
            raise ValueError("seed_betas must contain at least one value")
        self.weight = float(weight)
        self.hard_weight_scale = float(hard_weight_scale)
        self.hard_weight_exponent = float(hard_weight_exponent)
        self.hard_weight_clip = float(hard_weight_clip)
        self.newton_backtrack_factors = tuple(float(a) for a in newton_backtrack_factors)
        if len(self.newton_backtrack_factors) == 0:
            raise ValueError("newton_backtrack_factors must contain at least one value")
        self.fd_epsilon = float(fd_epsilon)
        self.uses_dataloader = True
        self.Nout_r = self._tube_output_dim()
        if device is not None:
            self.to(device)

    def _tube_output_dim(self) -> int:
        raise NotImplementedError

    @property
    def n_outputs(self) -> int:
        return self.Nout_r

    def _dual_scale(self) -> float:
        return self.action_finder.dual_tJmodel_scale

    def _primary_scale(self) -> float:
        return self.action_finder.tJmodel_scale

    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        for blk in super().blocks(block_size, shuffle=shuffle):
            blk = dict(blk)
            blk["dimension_map"] = torch.full_like(blk["dimension_map"], -1)
            blk["owner"] = id(self)
            yield blk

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

    def _expand_seed_batch(self, x: torch.Tensor, y: torch.Tensor):
        B = x.shape[0]
        betas = torch.as_tensor(self.seed_betas, device=x.device, dtype=x.dtype)
        K = int(betas.numel())
        beta = betas.view(1, K, 1)

        theta_d = x[:, 0:3].unsqueeze(1).expand(B, K, 3)
        J_d = x[:, 3:6].unsqueeze(1).expand(B, K, 3)
        J_true = y[:, 3:6].unsqueeze(1).expand(B, K, 3)
        J_seed = J_true + beta * (J_d - J_true)

        return {
            "theta_d": theta_d.reshape(B * K, 3),
            "J_d": J_d.reshape(B * K, 3),
            "J_true": J_true.reshape(B * K, 3),
            "J_seed": J_seed.reshape(B * K, 3),
            "beta": beta.expand(B, K, 1).reshape(B * K, 1),
            "n_beta": K,
        }

    def _sample_scale_from_root(self, root_norm: torch.Tensor, n_beta: int) -> torch.Tensor:
        eps = torch.finfo(root_norm.dtype).eps
        med = root_norm.median().clamp_min(eps)
        ratio = (root_norm / med).clamp_min(1.0)
        hard = 1.0 + self.hard_weight_scale * (ratio.pow(self.hard_weight_exponent) - 1.0)
        hard = hard.clamp(max=self.hard_weight_clip)
        base = self.weight / float(max(1, n_beta))
        return torch.sqrt(base * hard)

    def _choose_backtracked_newton_target(self, theta_d: torch.Tensor, J_d: torch.Tensor,
                                          J_seed: torch.Tensor, root0: torch.Tensor,
                                          droot_dJ: torch.Tensor):
        delta = self.action_finder._safe_solve_3x3(droot_dJ, root0.unsqueeze(-1)).squeeze(-1)
        facs = torch.as_tensor(self.newton_backtrack_factors, device=theta_d.device, dtype=theta_d.dtype)
        B, L = J_seed.shape[0], int(facs.numel())
        J_cand = J_seed[:, None, :] - facs[None, :, None] * delta[:, None, :]
        td_rep = theta_d[:, None, :].expand(B, L, 3).reshape(B * L, 3)
        Jd_rep = J_d[:, None, :].expand(B, L, 3).reshape(B * L, 3)
        Jf = J_cand.reshape(B * L, 3)
        _, g = self.action_finder._primary_grad(td_rep, Jf)
        root = Jf + g[:, 0:3] - Jd_rep
        root_norm = root.abs().amax(dim=-1).reshape(B, L)
        best = root_norm.argmin(dim=-1)
        row = torch.arange(B, device=theta_d.device)
        return J_cand[row, best], root_norm[row, best], delta

    def _dual_hessian_param_jacobian_tt(self, dual_input: torch.Tensor, segments):
        fn = getattr(self.base_model, "grad_grad_analytic_jacobian_from_cache", None)
        if callable(fn) and hasattr(self.base_model, "build_cache"):
            y_dummy = torch.zeros((dual_input.shape[0], 1), device=dual_input.device, dtype=dual_input.dtype)
            cache = self.base_model.build_cache((dual_input, y_dummy), segments)
            JH = fn(cache, out_dim=0) * self._dual_scale()
            return JH[:, 0:3, 0:3, :], cache

        eps_val = self.fd_epsilon if dual_input.dtype == torch.float64 else max(self.fd_epsilon, 1e-4)
        eps = dual_input.new_tensor(eps_val)
        cols = []
        for j in range(3):
            step = torch.zeros_like(dual_input)
            step[:, j] = eps
            A_p = self.base_model.grad_analytic_jacobian(dual_input + step, segments=segments).squeeze(1) * self._dual_scale()
            A_m = self.base_model.grad_analytic_jacobian(dual_input - step, segments=segments).squeeze(1) * self._dual_scale()
            cols.append(((A_p[:, 0:3, :] - A_m[:, 0:3, :]) / (2.0 * eps)).unsqueeze(2))
        return torch.cat(cols, dim=2), None

    def _tube_parts(self, x: torch.Tensor, y: torch.Tensor):
        seed = self._expand_seed_batch(x, y)
        theta_d = seed["theta_d"]
        J_d = seed["J_d"]
        J_true = seed["J_true"]
        J_seed = seed["J_seed"]

        with torch.no_grad():
            uS, gS = self.action_finder._primary_grad(theta_d, J_seed)
            HS = self.action_finder.base_model.grad_grad(uS)[:, 0, :, :] * self._primary_scale()
            Q0 = theta_d + gS[:, 3:6]
            root0 = J_seed + gS[:, 0:3] - J_d
            root0_norm = root0.abs().amax(dim=-1)
            droot_dJ = nestynet_extras.root_utils.construct_identity_matrix(J_seed) + HS[:, 0:3, 3:6]
            S_JJ = HS[:, 3:6, 3:6]
            J_teacher, root_teacher_norm, delta_newton = self._choose_backtracked_newton_target(
                theta_d, J_d, J_seed, root0, droot_dJ
            )
            sample_scale = self._sample_scale_from_root(root0_norm, seed["n_beta"])

        dual_input = torch.cat([Q0, J_d], dim=-1)
        gT = self.base_model.grad(dual_input)[:, 0, :] * self._dual_scale()
        J_BA = J_d + gT[:, 0:3]
        J_plus = (1.0 - self.relax_alpha) * J_seed + self.relax_alpha * J_BA

        return {
            "theta_d": theta_d,
            "J_d": J_d,
            "J_true": J_true,
            "J_seed": J_seed,
            "Q0": Q0,
            "dual_input": dual_input,
            "J_BA": J_BA,
            "J_plus": J_plus,
            "J_teacher": J_teacher,
            "root0": root0,
            "root0_norm": root0_norm,
            "root_teacher_norm": root_teacher_norm,
            "delta_newton": delta_newton,
            "S_JJ": S_JJ,
            "sample_scale": sample_scale,
            "n_beta": seed["n_beta"],
        }

    def _update_global_map(self, cache, x: torch.Tensor, segments, P_loc: int):
        seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        _, _, _, _, global_map, _ = self.base_model.block_indices_for_segments(
            int(seg_t.min().item()), int(seg_t.max().item()) + 1, segments=seg_t
        )
        cache.update({
            "segments": segments,
            "global_map": global_map.to(device=x.device, dtype=torch.long).contiguous(),
            "S": 1,
            "Pseg": int(P_loc),
            "SegmentedModel": False,
        })


class DualNewtonTeacherTubeAdaptor(_DualTubeAdaptorBase):
    """Train the relaxed dual update to imitate a detached one-step Newton teacher.

    For each detached seed J_seed on the fixed-J_d tube,

        Q_0      = theta_d + S_J(theta_d, J_seed)
        J_BA     = J_d + T_theta(Q_0, J_d)
        J_+      = (1-alpha) J_seed + alpha J_BA
        J_N      = J_seed - lambda_bt [I + S_{theta_d J}]^{-1} (J_seed + S_{theta_d} - J_d)

    The residual is the action-only update mismatch

        r = w^{1/2} (J_N - J_+).

    Since Q_0 and J_N are detached, the LM Jacobian is local to T:

        d r / d p_T = - w^{1/2} alpha d(T_theta)/d p_T.
    """

    def _tube_output_dim(self) -> int:
        return 3

    def build_cache(self, data, **kw):
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")
        x, y = data[0], data[1]
        segments = kw.get("segments", None)

        parts = self._tube_parts(x, y)
        scale = parts["sample_scale"].unsqueeze(-1)
        r = scale * (parts["J_teacher"] - parts["J_plus"])
        cache = {
            "x": x,
            "y": y,
            "parts": parts,
            "r": r,
            "f": parts["J_plus"],
            "y_hat": parts["J_plus"],
            "O": self.Nout_r,
            "tube_root0_median": float(parts["root0_norm"].median().item()) if parts["root0_norm"].numel() else 0.0,
            "tube_root0_max": float(parts["root0_norm"].max().item()) if parts["root0_norm"].numel() else 0.0,
            "tube_teacher_root_max": float(parts["root_teacher_norm"].max().item()) if parts["root_teacher_norm"].numel() else 0.0,
        }
        if segments is None:
            return cache

        A = self.base_model.grad_analytic_jacobian(parts["dual_input"], segments=segments).squeeze(1) * self._dual_scale()
        A_theta = A[:, 0:3, :]
        J_r = -scale[:, None, :] * self.relax_alpha * A_theta

        cache.update({
            "J_r": J_r.contiguous(),
        })
        self._update_global_map(cache, x, segments, J_r.size(-1))
        return cache


class DualContractionTubeAdaptor(_DualTubeAdaptorBase):
    """Penalize the actual relaxed fixed-point Jacobian on the detached tube.

    With

        U_alpha(J_seed) = (1-alpha) J_seed + alpha [J_d + T_theta(Q_0, J_d)],
        Q_0             = theta_d + S_J(theta_d, J_seed),

    and S detached, the seed-Jacobian is

        D U_alpha = (1-alpha) I + alpha T_{theta theta}(Q_0, J_d) S_{JJ}(theta_d, J_seed).

    This adaptor penalizes the entries of D U_alpha directly on hard tube seeds.
    The LM Jacobian is again local to T because S_{JJ} and Q_0 are constants:

        d(DU) / d p_T = alpha d(T_{theta theta})/d p_T  · S_{JJ}.
    """

    def _tube_output_dim(self) -> int:
        return 9


    def _sample_scale_from_root(self, root_norm: torch.Tensor, n_beta: int) -> torch.Tensor:
        eps = torch.finfo(root_norm.dtype).eps
        med = root_norm.median().clamp_min(eps)
        ratio = root_norm / med
        tail = (ratio - 1.0).clamp_min(0.0)
        hard = (self.hard_weight_scale * tail.pow(self.hard_weight_exponent)).clamp(max=self.hard_weight_clip)
        base = self.weight / float(max(1, n_beta))
        return torch.sqrt(base * hard)

    def build_cache(self, data, **kw):
        if not isinstance(data, (tuple, list)) or len(data) < 2:
            raise TypeError("data must be (x, y) or (x, y, y_sigma)")
        x, y = data[0], data[1]
        segments = kw.get("segments", None)

        parts = self._tube_parts(x, y)
        H_T = self.base_model.grad_grad(parts["dual_input"])[:, 0, :, :] * self._dual_scale()
        H_T_tt = H_T[:, 0:3, 0:3]
        I3 = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0).expand(H_T_tt.shape[0], -1, -1)
        DU = (1.0 - self.relax_alpha) * I3 + self.relax_alpha * torch.einsum('bij,bjk->bik', H_T_tt, parts["S_JJ"])
        scale = parts["sample_scale"].view(-1, 1, 1)
        r = (scale * DU).reshape(-1, 9)
        cache = {
            "x": x,
            "y": y,
            "parts": parts,
            "r": r,
            "f": DU.reshape(-1, 9),
            "y_hat": DU.reshape(-1, 9),
            "O": self.Nout_r,
            "tube_root0_median": float(parts["root0_norm"].median().item()) if parts["root0_norm"].numel() else 0.0,
            "tube_root0_max": float(parts["root0_norm"].max().item()) if parts["root0_norm"].numel() else 0.0,
            "tube_DU_fro_max": float(DU.square().sum(dim=(1, 2)).sqrt().max().item()) if DU.numel() else 0.0,
        }
        if segments is None:
            return cache

        JH_tt, dual_cache = self._dual_hessian_param_jacobian_tt(parts["dual_input"], segments)
        dDU = self.relax_alpha * torch.einsum('bijp,bjk->bikp', JH_tt, parts["S_JJ"])
        J_r = (scale.unsqueeze(-1) * dDU).reshape(-1, 9, dDU.size(-1))

        cache.update({
            "dual_cache": dual_cache,
            "J_r": J_r.contiguous(),
        })
        self._update_global_map(cache, x, segments, J_r.size(-1))
        return cache


def make_dual_T_tube_residual_module(model: ActionFinder, dataloader, device, *,
                                     ba_angle_weight: float = 0.1,
                                     ba_action_weight: float = 1.0,
                                     relax_alpha: float = 0.5,
                                     seed_betas=(1.0, 1.25, 1.5, 2.0),
                                     newton_teacher_weight: float = 0.5,
                                     contraction_weight: float = 0.05,
                                     hard_weight_scale: float = 1.0,
                                     hard_weight_exponent: float = 1.0,
                                     hard_weight_clip: float = 8.0,
                                     newton_backtrack_factors=(1.0, 0.5, 0.25, 0.125, 0.0),
                                     fd_epsilon: float = 1e-5):
    """Convenience factory for a T-only stage.

    This keeps the BA manifold supervision, but moves the off-manifold tube work
    to action-only update imitation plus contraction control on the actual
    relaxed operator used at inference time.
    """
    ba = DualGeneratingFunctionAdaptor(
        model, side='BA', dataloader=dataloader, device=device,
        fit_actions_only=False, angle_weight=ba_angle_weight, action_weight=ba_action_weight,
    )
    tube_newton = DualNewtonTeacherTubeAdaptor(
        model, dataloader=dataloader, device=device,
        relax_alpha=relax_alpha, seed_betas=seed_betas,
        weight=newton_teacher_weight,
        hard_weight_scale=hard_weight_scale,
        hard_weight_exponent=hard_weight_exponent,
        hard_weight_clip=hard_weight_clip,
        newton_backtrack_factors=newton_backtrack_factors,
        fd_epsilon=fd_epsilon,
    )
    tube_contract = DualContractionTubeAdaptor(
        model, dataloader=dataloader, device=device,
        relax_alpha=relax_alpha, seed_betas=seed_betas,
        weight=contraction_weight,
        hard_weight_scale=hard_weight_scale,
        hard_weight_exponent=hard_weight_exponent,
        hard_weight_clip=hard_weight_clip,
        newton_backtrack_factors=newton_backtrack_factors,
        fd_epsilon=fd_epsilon,
    )
    return nestynet.optimizer.ResidualsModule([ba, tube_newton, tube_contract], dataloader=dataloader, device=device)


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

    # Dataset sizing / batching
    batch_size = 1000
    ndata_select = batch_size * 1
    ndata_select_val = batch_size

    # ------------------------------------------------------------------
    # Model / optimizer settings
    # ------------------------------------------------------------------
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_base_name = 'tJ_Model'
    num_segments = 10
    Gmodel_scale = 0.1
    Epochs_LM = 1000

    model = ActionFinder(
        model_base_name, NPhase, num_segments, Gmodel_scale, dtype, device,
        dual_model_base_name=model_base_name,
        forward_solver='dual_newton',
        dual_iterations=3,
        newton_steps=1,
        projection_tol=1e-8,
        fallback_to_legacy=True,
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
    # Providers
    # ------------------------------------------------------------------
    def train_factory(opt):
        ab = DualGeneratingFunctionAdaptor(
            model, side='AB', dataloader=datagen_train, device=device,
            fit_actions_only=False, angle_weight=1.0, action_weight=1.0,
        )
        ba = DualGeneratingFunctionAdaptor(
            model, side='BA', dataloader=datagen_train, device=device,
            fit_actions_only=False, angle_weight=1.0, action_weight=1.0,
        )
        return nestynet.optimizer.ResidualsModule([ab, ba], dataloader=datagen_train, device=device)

    def val_factory(opt):
        ab = DualGeneratingFunctionAdaptor(
            model, side='AB', dataloader=datagen_val, device=device,
            fit_actions_only=False, angle_weight=1.0, action_weight=1.0,
        )
        ba = DualGeneratingFunctionAdaptor(
            model, side='BA', dataloader=datagen_val, device=device,
            fit_actions_only=False, angle_weight=1.0, action_weight=1.0,
        )
        return nestynet.optimizer.ResidualsModule([ab, ba], dataloader=datagen_val, device=device)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy='direct_solve',
        max_iter=Epochs_LM,
        chisq_tol=1e-10,
        iter_info=10,
        verbose_action_angles=False,
    )

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        params=model.parameters(),
        residual_module_factories=[train_factory],
        residual_module_factories_val=[val_factory],
        cfg=cfg,
    )

    # Light reporter: mean abs dual residual plus the projected J error.
    def reporter(opt, ctx):
        model_ = ctx.get('model')
        if model_ is None:
            return
        rm_list = ctx.get('residual_modules') or ()
        for rm in rm_list:
            if rm.dataloader is None:
                continue
            try:
                batch = next(iter(rm.dataloader))
            except StopIteration:
                continue
            data = rm.get_data_batch(batch, ctx['device'])
            x, y = data[0], data[1]
            r = rm.fun_residuals(None, model_, (x, y))
            pred, info = model_.forward_with_info(x)
            dJ = pred[:, 3:6] - y[:, 3:6]
            madR = r.abs().mean().item()
            rmseJ = dJ.pow(2).mean().sqrt().item()
            fb = info.get('fallback_count', 0)
            root_after = info.get('root_max_after_newton', float('nan'))
            print(
                f"Iter {ctx['it']}, f_sq={ctx['f_sq']:.6g}, lam={ctx['lam']:.3e}, "
                f"<|r_dual|>={madR:.6e}, J_RMSE={rmseJ:.6e}, "
                f"root_max={root_after:.3e}, fallback={fb}"
            )

    opt.add_reporter(reporter)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    training_losses = []
    validation_losses = []
    best_val_loss = float('inf')

    for epoch in range(Epochs_LM):
        loss, loss_val = opt.step()
        training_losses.append(loss)
        validation_losses.append(loss_val)
        if opt.state.get('halt'):
            print(f"Training halted at epoch {epoch+1}")
            break
        if loss_val is not None and loss_val < best_val_loss:
            best_val_loss = loss_val
        elif loss_val is not None and loss_val > best_val_loss:
            print(f"Validation chisq increased at epoch {epoch+1} "
                  f"({loss_val:.6e} > {best_val_loss:.6e}); stopping.")
            break

    # ------------------------------------------------------------------
    # Quick evaluation on one (flattened) batch
    # ------------------------------------------------------------------
    with torch.no_grad():
        batch = next(iter(datagen_val))
        x, y = batch
        x = x.view(-1, x.size(-1)).to(device=device, dtype=dtype)
        y = y.view(-1, y.size(-1)).to(device=device, dtype=dtype)
        pred, info = model.forward_with_info(x)
        dJ = pred[:, 3:6] - y[:, 3:6]
        rmse = dJ.pow(2).mean().sqrt().item()
        maxabs = dJ.abs().max().item()
        print(f"Validation batch: dual+Newton J RMSE={rmse:.6e}, max|dJ|={maxabs:.6e}")
        print(
            f"Dual projection diagnostics: mode={info.get('mode')}, "
            f"root_max_before={info.get('root_max_before_newton', float('nan')):.3e}, "
            f"root_max_after={info.get('root_max_after_newton', float('nan')):.3e}, "
            f"fallback={info.get('fallback_count', 0)}"
        )


if __name__ == '__main__':
    main()
