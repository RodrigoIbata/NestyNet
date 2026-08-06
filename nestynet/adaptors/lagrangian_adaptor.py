# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
LagrangianStepAdaptor
=====================

Learns a general Lagrangian L(q, q̇) from trajectory data using the
Euler–Lagrange equations to derive accelerations:

    M q̈ = ∂L/∂q − (∂²L/∂q̇∂q) q̇

where M = ∂²L/∂q̇² is the generalised mass matrix.

Integration uses symplectic Euler (semi-implicit, first-order symplectic):

    q̇_{n+1} = q̇_n + h · q̈_n
    q_{n+1}  = q_n  + h · q̇_{n+1}

The adaptor wraps a SegmentedAdaptor whose base model has Nx = 2d (input is
[q, q̇] concatenated) and Nout = 1 (scalar Lagrangian).
"""

import torch

from nestynet.adaptors.adaptors import LAProvider, SegmentedAdaptor


class LagrangianStepAdaptor(torch.nn.Module, LAProvider):
    """One-step symplectic Euler integrator driven by a learned Lagrangian."""

    def __init__(self, lagrangian: SegmentedAdaptor, h: float, *,
                 trainable: bool = True, reg_mass: float = 1e-8,
                 add_kinetic_energy: bool = True, reg_M: float = 0.0,
                 reg_Hvq: float = 0.0):
        super().__init__()
        self.lagrangian = lagrangian
        self.h = float(h)
        self.trainable = trainable
        self.reg_mass = reg_mass
        self.add_kinetic_energy = add_kinetic_energy
        self.reg_M = reg_M
        self.reg_Hvq = reg_Hvq
        # Alias so DynamicsSequentialAdaptor._find_segmented_provider can
        # walk through .pot to find the underlying SegmentedAdaptor.
        self.pot = lagrangian

    # ── parameter delegation ─────────────────────────────────────────────
    def num_parameters(self):
        return self.lagrangian.num_parameters() if self.trainable else 0

    def parameters(self, *a, **k):
        return self.lagrangian.parameters(*a, **k) if self.trainable else ()

    def named_parameters(self, *a, **k):
        for n, p in self.lagrangian.named_parameters(*a, **k):
            yield "lagrangian." + n, p

    def named_buffers(self, *a, **k):
        for n, b in self.lagrangian.named_buffers(*a, **k):
            yield "lagrangian." + n, b

    def blocks(self, *a, **k):
        if False:
            yield None
        if not self.trainable:
            return
        try:
            from nestynet.optimizer.registry import provider_offset
            provider_offset[id(self.lagrangian)] = provider_offset[id(self)]
        except Exception:
            pass
        yield from self.lagrangian.blocks(*a, **k)

    def _trainable_params(self):
        return [p for p in self.lagrangian.parameters() if p.requires_grad]

    def _provider_mapping_base_model(self):
        obj = self.lagrangian
        seen = set()
        while obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            base = getattr(obj, "base_model", None)
            if base is not None and base is not obj and hasattr(base, "build_global_map_for_all_segments"):
                return base
            pot = getattr(obj, "pot", None)
            if pot is not None and pot is not obj:
                obj = pot
                continue
            if base is not None and base is not obj:
                obj = base
                continue
            break
        return getattr(self.lagrangian, "base_model", None)

    def _provider_ostp_to_tsop(self, v_provider):
        vec = torch.as_tensor(v_provider)
        params = self._trainable_params()
        if vec.numel() == 0 or len(params) == 0:
            return vec
        if vec.ndim not in (1, 2):
            raise RuntimeError(
                f"LagrangianStepAdaptor expected 1D or 2D provider direction, got shape {tuple(vec.shape)}"
            )
        plen = int(vec.shape[0]) if vec.ndim == 2 else int(vec.numel())

        tsop_len = int(sum(p.numel() for p in params))
        if plen != int(self.num_parameters()):
            raise RuntimeError(
                f"LagrangianStepAdaptor expected provider vector of length {self.num_parameters()}, "
                f"got {plen}"
            )

        bm = self._provider_mapping_base_model()
        gm = getattr(bm, "all_global_map", None)
        if not (torch.is_tensor(gm) and int(gm.numel()) == plen == tsop_len):
            if bm is None or not hasattr(bm, "num_segments"):
                if plen == tsop_len:
                    return vec
                raise RuntimeError("LagrangianStepAdaptor could not find a segmented base model for OSTP->TSOP mapping")
            seg_all = torch.arange(int(bm.num_segments), device=vec.device, dtype=torch.long)
            try:
                bm.build_global_map_for_all_segments(seg_all, int(max(1, seg_all.numel())))
            except TypeError:
                bm.build_global_map_for_all_segments(seg_all)
            gm = getattr(bm, "all_global_map", None)

        if torch.is_tensor(gm) and int(gm.numel()) == plen == tsop_len:
            inv = torch.argsort(gm.to(device=vec.device, dtype=torch.long), stable=True)
            return vec.index_select(0, inv)

        if plen == tsop_len:
            return vec

        raise RuntimeError(
            f"LagrangianStepAdaptor cannot map provider direction to TSOP (provider={plen}, tsop={tsop_len})"
        )

    def _tsop_to_provider_ostp(self, v_tsop):
        vec = torch.as_tensor(v_tsop)
        params = self._trainable_params()
        if vec.numel() == 0 or len(params) == 0:
            return vec
        if vec.ndim not in (1, 2):
            raise RuntimeError(
                f"LagrangianStepAdaptor expected 1D or 2D TSOP direction, got shape {tuple(vec.shape)}"
            )

        tsop_len = int(sum(p.numel() for p in params))
        plen = int(vec.shape[0]) if vec.ndim == 2 else int(vec.numel())
        if plen != tsop_len:
            raise RuntimeError(
                f"LagrangianStepAdaptor expected TSOP vector of length {tsop_len}, got {plen}"
            )

        bm = self._provider_mapping_base_model()
        gm = getattr(bm, "all_global_map", None)
        if torch.is_tensor(gm) and int(gm.numel()) == tsop_len:
            return vec.index_select(0, gm.to(device=vec.device, dtype=torch.long))
        return vec

    # ── helpers ──────────────────────────────────────────────────────────
    def _split(self, z):
        """Split state z = [q, q̇] into position, velocity and DOF count."""
        I = z.size(-1)
        assert I % 2 == 0, f"State dimension {I} must be even"
        d = I // 2
        return z[..., :d], z[..., d:], d

    @staticmethod
    def _unpack_xy(data):
        """Accept (x, y) or (x, y, y_sigma) and return (x, y)."""
        if not isinstance(data, (tuple, list)):
            raise TypeError(
                "LagrangianStepAdaptor expects tuple/list data: (x, y) or (x, y, y_sigma)."
            )
        if len(data) < 2:
            raise ValueError(
                "LagrangianStepAdaptor requires at least (x, y) in data."
            )
        return data[0], data[1]

    def _lagrangian_derivs(self, lag_cache, d):
        """Extract Lagrangian derivative blocks from a SegmentedAdaptor cache.

        Returns
        -------
        grad_q : [B, d]   ∂L/∂q
        grad_v : [B, d]   ∂L/∂q̇
        M      : [B, d, d]  ∂²L/∂q̇²
        H_vq   : [B, d, d]  ∂²L/∂q̇∂q
        """
        g = self.lagrangian.grad(lag_cache)        # [B, 1, 2d]
        H = self.lagrangian.grad_grad(lag_cache)   # [B, 1, 2d, 2d]
        g = g.squeeze(1)                           # [B, 2d]
        H = H.squeeze(1)                           # [B, 2d, 2d]
        grad_q = g[..., :d]                        # [B, d]
        grad_v = g[..., d:]                        # [B, d]
        M = H[..., d:, d:]                         # [B, d, d]  ∂²L/∂q̇²
        H_vq = H[..., d:, :d]                      # [B, d, d]  ∂²L/∂q̇∂q
        if self.add_kinetic_energy:
            v = lag_cache['x'][..., d:]             # [B, d]
            grad_v = grad_v + v
            I_d = torch.eye(d, dtype=M.dtype, device=M.device).unsqueeze(0)
            M = M + I_d
        return grad_q, grad_v, M, H_vq

    def _acceleration(self, grad_q, grad_v, M, H_vq, v):
        """Compute q̈ from Euler–Lagrange: M q̈ = ∂L/∂q − (∂²L/∂q̇∂q) q̇."""
        rhs = grad_q - torch.einsum('bij,bj->bi', H_vq, v)  # [B, d]
        # Regularise M for numerical stability
        M_reg = M + self.reg_mass * torch.eye(
            M.size(-1), dtype=M.dtype, device=M.device
        ).unsqueeze(0)
        acc = torch.linalg.solve(M_reg, rhs.unsqueeze(-1)).squeeze(-1)  # [B, d]
        return acc, rhs

    def forward(self, z):
        """One symplectic Euler step: q̇' = q̇ + h·q̈,  q' = q + h·q̇'."""
        q, v, d = self._split(z)
        qv = z  # [B, 2d] — full input for Lagrangian
        g = self.lagrangian.grad(qv)        # [B, 1, 2d]
        H = self.lagrangian.grad_grad(qv)   # [B, 1, 2d, 2d]
        g = g.squeeze(1)
        H = H.squeeze(1)
        grad_q = g[..., :d]
        M = H[..., d:, d:]
        H_vq = H[..., d:, :d]
        if self.add_kinetic_energy:
            I_d = torch.eye(d, dtype=M.dtype, device=M.device).unsqueeze(0)
            M = M + I_d
        acc, _ = self._acceleration(grad_q, None, M, H_vq, v)
        v_n = v + self.h * acc
        q_n = q + self.h * v_n
        return torch.cat((q_n, v_n), -1)

    def _jac_param_acc(self, lag_cache, d, v, acc):
        """Compute ∂q̈/∂θ via implicit differentiation.

        From M q̈ = rhs, differentiating w.r.t. θ:
            ∂q̈/∂θ = M⁻¹ [ ∂rhs/∂θ − (∂M/∂θ) q̈ ]

        We have grad_analytic_jacobian → ∂(∂L/∂x_i)/∂θ  [B, 1, 2d, P].
        This gives ∂(∂L/∂q)/∂θ directly.

        For ∂(H_vq·v)/∂θ and ∂(M·acc)/∂θ we need ∂²(∂L/∂x)/∂x∂θ (third-order
        in inputs, first in parameters). We obtain this via a single directional
        finite difference on grad_analytic_jacobian w.r.t. inputs.
        """
        # ∂g/∂θ at current x: [B, 1, 2d, P] → [B, 2d, P]
        dg = self.lagrangian.grad_analytic_jacobian(
            lag_cache, getattr(self.lagrangian, "segments", None)
        )
        if dg.dim() == 4 and dg.size(1) == 1:
            dg = dg.squeeze(1)

        B, _, P = dg.shape
        d_gradq_dtheta = dg[:, :d, :]  # [B, d, P]

        # Directional FD of the v-rows of dg/dθ w.r.t. input x in direction u:
        #   Σ_j ∂(dg_{d+i}/dθ)/∂x_j · u_j
        # where u = [v, acc] gives us:
        #   Σ_{j<d} (∂H_{vi,qj}/∂θ)·v_j + Σ_{j≥d} (∂M_{vi,vj}/∂θ)·acc_j
        #   = (∂(H_vq·v)/∂θ)_i + (∂(M·acc)/∂θ)_i
        x = lag_cache['x']
        eps = 1e-6
        u = torch.cat((v, acc), dim=-1)  # [B, 2d]
        y0 = torch.zeros(B, 1, dtype=x.dtype, device=x.device)

        c_p = self.lagrangian.build_cache((x + eps * u, y0))
        c_m = self.lagrangian.build_cache((x - eps * u, y0))
        dg_p = self.lagrangian.grad_analytic_jacobian(
            c_p, getattr(self.lagrangian, "segments", None)
        )
        dg_m = self.lagrangian.grad_analytic_jacobian(
            c_m, getattr(self.lagrangian, "segments", None)
        )
        if dg_p.dim() == 4:
            dg_p = dg_p.squeeze(1)
            dg_m = dg_m.squeeze(1)

        # d2_vrows = (∂(H_vq·v)/∂θ + ∂(M·acc)/∂θ)  [B, d, P]
        d2_vrows = (dg_p[:, d:, :] - dg_m[:, d:, :]) / (2.0 * eps)

        # ∂rhs/∂θ − (∂M/∂θ)·acc = ∂(gradq)/∂θ − ∂(H_vq·v)/∂θ − (∂M/∂θ)·acc
        #                        = d_gradq_dtheta − d2_vrows
        numerator = d_gradq_dtheta - d2_vrows  # [B, d, P]

        _, _, M, _ = self._lagrangian_derivs(lag_cache, d)
        M_reg = M + self.reg_mass * torch.eye(
            d, dtype=M.dtype, device=M.device
        ).unsqueeze(0)
        jac_acc = torch.linalg.solve(M_reg, numerator)  # [B, d, P]
        return jac_acc

    def _jac_param_M_network(self, lag_cache, d):
        """Compute ∂M_network/∂θ via FD on grad_analytic_jacobian.

        For each velocity direction e_j, perturb x by ±ε·e_{d+j} and
        finite-difference the v-rows of grad_analytic_jacobian to get
        ∂M_{ij}/∂θ.

        Returns [B, d, d, P].
        """
        x = lag_cache['x']
        B = x.size(0)
        eps = 1e-6
        y0 = torch.zeros(B, 1, dtype=x.dtype, device=x.device)
        dim_full = 2 * d

        # Get P from grad_analytic_jacobian at current point
        dg0 = self.lagrangian.grad_analytic_jacobian(
            lag_cache, getattr(self.lagrangian, "segments", None)
        )
        if dg0.dim() == 4:
            dg0 = dg0.squeeze(1)
        P = dg0.size(-1)

        jac_M = x.new_zeros(B, d, d, P)

        for j in range(d):
            e_j = torch.zeros(dim_full, dtype=x.dtype, device=x.device)
            e_j[d + j] = eps

            c_p = self.lagrangian.build_cache((x + e_j, y0))
            c_m = self.lagrangian.build_cache((x - e_j, y0))
            dg_p = self.lagrangian.grad_analytic_jacobian(
                c_p, getattr(self.lagrangian, "segments", None)
            )
            dg_m = self.lagrangian.grad_analytic_jacobian(
                c_m, getattr(self.lagrangian, "segments", None)
            )
            if dg_p.dim() == 4:
                dg_p = dg_p.squeeze(1)
                dg_m = dg_m.squeeze(1)

            # v-rows (d:2d) give ∂(∂L/∂v_i)/∂(v_j)/∂θ = ∂M_{ij}/∂θ
            jac_M[:, :, j, :] = (dg_p[:, d:, :] - dg_m[:, d:, :]) / (2.0 * eps)

        return jac_M  # [B, d, d, P]

    def _jac_param_H_vq_network(self, lag_cache, d):
        """Compute ∂H_vq/∂θ via FD on grad_analytic_jacobian.

        For each position direction e_j, perturb x by ±ε·e_j and
        finite-difference the v-rows of grad_analytic_jacobian to get
        ∂H_{vq,ij}/∂θ.

        Returns [B, d, d, P].
        """
        x = lag_cache['x']
        B = x.size(0)
        eps = 1e-6
        y0 = torch.zeros(B, 1, dtype=x.dtype, device=x.device)
        dim_full = 2 * d

        dg0 = self.lagrangian.grad_analytic_jacobian(
            lag_cache, getattr(self.lagrangian, "segments", None)
        )
        if dg0.dim() == 4:
            dg0 = dg0.squeeze(1)
        P = dg0.size(-1)

        jac_Hvq = x.new_zeros(B, d, d, P)

        for j in range(d):
            e_j = torch.zeros(dim_full, dtype=x.dtype, device=x.device)
            e_j[j] = eps

            c_p = self.lagrangian.build_cache((x + e_j, y0))
            c_m = self.lagrangian.build_cache((x - e_j, y0))
            dg_p = self.lagrangian.grad_analytic_jacobian(
                c_p, getattr(self.lagrangian, "segments", None)
            )
            dg_m = self.lagrangian.grad_analytic_jacobian(
                c_m, getattr(self.lagrangian, "segments", None)
            )
            if dg_p.dim() == 4:
                dg_p = dg_p.squeeze(1)
                dg_m = dg_m.squeeze(1)

            # v-rows (d:2d) differentiated along q_j produce H_vq[:, :, j]
            jac_Hvq[:, :, j, :] = (dg_p[:, d:, :] - dg_m[:, d:, :]) / (2.0 * eps)

        return jac_Hvq  # [B, d, d, P]

    def build_cache(self, data, **kw):
        z, y = self._unpack_xy(data)
        q, v, d = self._split(z)
        B = q.size(0)
        y0 = torch.zeros(B, 1, dtype=q.dtype, device=q.device)

        # Build Lagrangian cache at current state
        lag_cache = self.lagrangian.build_cache((z, y0), **kw)
        if 'grad' not in lag_cache:
            lag_cache['grad'] = self.lagrangian.grad(lag_cache)
        if 'grad_grad' not in lag_cache:
            lag_cache['grad_grad'] = self.lagrangian.grad_grad(lag_cache)

        grad_q, grad_v, M, H_vq = self._lagrangian_derivs(lag_cache, d)
        acc, rhs = self._acceleration(grad_q, grad_v, M, H_vq, v)

        # Finite-value checks
        for nm, t in (('acc', acc), ('M', M)):
            if not torch.isfinite(t).all():
                raise FloatingPointError(
                    f"[LagrangianStepAdaptor] non-finite {nm}: "
                    f"min={t.nan_to_num().min().item():.3e}, "
                    f"max={t.nan_to_num().max().item():.3e}"
                )

        # Parameter Jacobian of acceleration
        if self.trainable:
            J_acc = self._jac_param_acc(lag_cache, d, v, acc)  # [B, d, P]
        else:
            J_acc = z.new_empty(B, d, 0)

        # Symplectic Euler step
        v_n = v + self.h * acc           # [B, d]
        q_n = q + self.h * v_n           # [B, d]
        f = torch.cat((q_n, v_n), -1)    # [B, 2d]
        r = y - f

        # Build parameter Jacobian of full state: ∂[q',v']/∂θ
        # q' = q + h·v' = q + h·(v + h·acc)  → ∂q'/∂θ = h²·∂acc/∂θ
        # v' = v + h·acc                       → ∂v'/∂θ = h·∂acc/∂θ
        if self.trainable:
            Jvel = self.h * J_acc                     # [B, d, P]
            Jpos = self.h * Jvel                      # [B, d, P]  = h²·J_acc
            Jpar = torch.cat((Jpos, Jvel), 1)         # [B, 2d, P]
        else:
            Jpar = z.new_empty(B, 2 * d, 0)

        # ---- gauge regularization ----
        # M_corr: suppress non-identifiable corrections to the fixed kinetic
        # term when add_kinetic_energy=True.
        reg_M_active = self.reg_M > 0 and self.add_kinetic_energy
        # H_vq: suppress total-derivative gauge freedom (e.g. q*v terms).
        reg_Hvq_active = self.reg_Hvq > 0
        out_dim = 2 * d
        if reg_M_active:
            I_d = torch.eye(d, dtype=M.dtype, device=M.device).unsqueeze(0)
            M_network = M - I_d                        # [B, d, d]
            sqrt_lam = self.reg_M ** 0.5
            # r_reg = 0 - sqrt(λ)·M_network  (target is zero)
            r_reg = -sqrt_lam * M_network.reshape(B, d * d)  # [B, d²]
            r = torch.cat((r, r_reg), dim=1)           # [B, 2d + d²]
            out_dim += d * d

            if self.trainable:
                J_M = self._jac_param_M_network(lag_cache, d)  # [B, d, d, P]
                J_reg = -sqrt_lam * J_M.reshape(B, d * d, J_M.size(-1))  # [B, d², P]
                Jpar = torch.cat((Jpar, J_reg), dim=1)  # [B, 2d+d², P]

        if reg_Hvq_active:
            sqrt_lam_hvq = self.reg_Hvq ** 0.5
            # r_reg_hvq = 0 - sqrt(λ)·vec(H_vq)
            r_reg_hvq = -sqrt_lam_hvq * H_vq.reshape(B, d * d)  # [B, d²]
            r = torch.cat((r, r_reg_hvq), dim=1)                # [B, 2d + ...]
            out_dim += d * d

            if self.trainable:
                J_Hvq = self._jac_param_H_vq_network(lag_cache, d)  # [B, d, d, P]
                J_reg_hvq = -sqrt_lam_hvq * J_Hvq.reshape(B, d * d, J_Hvq.size(-1))
                Jpar = torch.cat((Jpar, J_reg_hvq), dim=1)

        # ---- segmentation metadata ----
        meta = {}
        for k in ('SegmentedModel', 'segments', 'S', 'Pseg', 'OSTP', 'TSOP', 'segment_offsets'):
            if k in lag_cache:
                meta[k] = lag_cache[k]
        if 'SegmentedModel' not in meta:
            meta['SegmentedModel'] = isinstance(self.lagrangian, SegmentedAdaptor)
        if 'segments' not in meta:
            meta['segments'] = self.lagrangian.segments
        if 'S' not in meta:
            S = meta['segments']
            if S is None:
                ns = getattr(self.lagrangian.base_model, 'num_segments', None)
                meta['S'] = int(ns) if ns is not None else 1
            else:
                meta['S'] = int(S.numel()) if torch.is_tensor(S) else len(S)
        if 'Pseg' not in meta:
            Ptot = int(self.num_parameters())
            meta['Pseg'] = Ptot // max(1, int(meta['S']))

        return {
            'x': z, 'y': y, 'f': f, 'r': r,
            'q': q, 'v': v, 'd': d,
            'lag_cache': lag_cache,
            'grad_q': grad_q, 'grad_v': grad_v,
            'M': M, 'H_vq': H_vq, 'rhs': rhs, 'acc': acc,
            'jac': Jpar,
            'O': out_dim, 'S': meta['S'], 'Pseg': meta['Pseg'],
            'SegmentedModel': meta['SegmentedModel'],
            'segments': meta['segments'],
            'OSTP': meta.get('OSTP', None),
            'TSOP': meta.get('TSOP', None),
            'segment_offsets': meta.get('segment_offsets', None),
        }

    def _trace_output_dim(self, cache):
        return int(cache['f'].shape[-1])

    def _coerce_trace_projection(self, cache, Wb, *, out_dim=None):
        x = cache['x']
        B, I = int(x.shape[0]), int(x.shape[1])
        O_state = self._trace_output_dim(cache)
        O_cache = int(cache.get('O', O_state))

        if Wb is None:
            eye = torch.eye(I, device=x.device, dtype=x.dtype)
            return eye.view(1, I, I).expand(B, I, I)

        W = Wb.to(device=x.device, dtype=x.dtype) if torch.is_tensor(Wb) else torch.as_tensor(
            Wb, device=x.device, dtype=x.dtype
        )
        if W.ndim == 3:
            pass
        elif W.ndim == 4:
            if out_dim is None:
                if W.size(1) == 1:
                    W = W[:, 0]
                else:
                    raise RuntimeError(
                        f"LagrangianStepAdaptor expected a single projection per call; got {tuple(W.shape)}"
                    )
            else:
                if W.size(1) == 1:
                    W = W[:, 0]
                elif W.size(1) == O_state:
                    W = W[:, int(out_dim)]
                elif W.size(1) == O_cache and int(out_dim) < O_state:
                    W = W[:, int(out_dim)]
                else:
                    raise RuntimeError(
                        f"LagrangianStepAdaptor bad trace_projection output axis {tuple(W.shape)} "
                        f"for out_dim={out_dim}, O_state={O_state}, O_cache={O_cache}"
                    )
        else:
            raise RuntimeError(
                f"LagrangianStepAdaptor expected projection shape (B,I,I) or (B,O,I,I); got {tuple(W.shape)}"
            )

        if W.shape != (B, I, I):
            raise RuntimeError(
                f"LagrangianStepAdaptor projection shape {tuple(W.shape)} incompatible with x shape {tuple(x.shape)}"
            )
        return 0.5 * (W + W.transpose(-1, -2))

    def _coerce_trace_projection_batch(self, cache, Wb):
        x = cache['x']
        B, I = int(x.shape[0]), int(x.shape[1])
        O_state = self._trace_output_dim(cache)
        O_cache = int(cache.get('O', O_state))

        if Wb is None:
            eye = torch.eye(I, device=x.device, dtype=x.dtype)
            return eye.view(1, I, I).expand(B, I, I)

        W = Wb.to(device=x.device, dtype=x.dtype) if torch.is_tensor(Wb) else torch.as_tensor(
            Wb, device=x.device, dtype=x.dtype
        )
        if W.ndim == 3:
            if W.shape != (B, I, I):
                raise RuntimeError(
                    f"LagrangianStepAdaptor projection shape {tuple(W.shape)} incompatible with x shape {tuple(x.shape)}"
                )
            return 0.5 * (W + W.transpose(-1, -2))

        if W.ndim != 4:
            raise RuntimeError(
                f"LagrangianStepAdaptor expected projection shape (B,I,I) or (B,O,I,I); got {tuple(W.shape)}"
            )

        if W.size(0) != B or W.size(-1) != I or W.size(-2) != I:
            raise RuntimeError(
                f"LagrangianStepAdaptor projection shape {tuple(W.shape)} incompatible with x shape {tuple(x.shape)}"
            )

        if W.size(1) == 1:
            W = W[:, 0]
            return 0.5 * (W + W.transpose(-1, -2))
        if W.size(1) == O_state:
            return 0.5 * (W + W.transpose(-1, -2))
        if W.size(1) == O_cache:
            W = W[:, :O_state]
            return 0.5 * (W + W.transpose(-1, -2))
        raise RuntimeError(
            f"LagrangianStepAdaptor bad batched trace_projection shape {tuple(W.shape)} "
            f"for state output dimension {O_state}"
        )

    def _lagrangian_base_model(self):
        return getattr(self.lagrangian, "base_model", None)

    @staticmethod
    def _squeeze_single_output_vector(t):
        return t[:, 0] if torch.is_tensor(t) and t.ndim == 3 and t.size(1) == 1 else t

    @staticmethod
    def _squeeze_single_output_hessian(t):
        return t[:, 0] if torch.is_tensor(t) and t.ndim == 4 and t.size(1) == 1 else t

    @staticmethod
    def _selector_matrix(dim, i, j, *, device, dtype):
        Q = torch.zeros(dim, dim, device=device, dtype=dtype)
        if i == j:
            Q[i, j] = 1.0
        else:
            Q[i, j] = 0.5
            Q[j, i] = 0.5
        return Q

    def _has_exact_acceleration_jacobian(self):
        bm = self._lagrangian_base_model()
        return callable(getattr(bm, "hessian_directional_derivative_from_cache", None))

    def _has_exact_stage_trace(self):
        bm = self._lagrangian_base_model()
        return self._has_exact_acceleration_jacobian() and callable(
            getattr(bm, "weighted_trace_hessians_hessian_from_cache", None)
        )

    def _third_derivative_block_tensors(self, cache):
        key = "_third_derivative_blocks"
        if key in cache:
            return cache[key]
        if not self._has_exact_acceleration_jacobian():
            return None

        bm = self._lagrangian_base_model()
        lag_cache = cache["lag_cache"]
        z = cache["x"]
        d = int(cache["d"])
        B, I = int(z.shape[0]), int(z.shape[1])

        C1 = z.new_empty(B, I, d, d)
        M1 = z.new_empty(B, I, d, d)

        for i in range(d):
            for j in range(d):
                Q = self._selector_matrix(I, d + i, j, device=z.device, dtype=z.dtype)
                Q = Q.view(1, I, I).expand(B, I, I)
                T = bm.hessian_directional_derivative_from_cache(lag_cache, Q, out_dim=0)
                C1[:, :, i, j] = self._squeeze_single_output_vector(T)

        for i in range(d):
            for j in range(i, d):
                Q = self._selector_matrix(I, d + i, d + j, device=z.device, dtype=z.dtype)
                Q = Q.view(1, I, I).expand(B, I, I)
                T = self._squeeze_single_output_vector(
                    bm.hessian_directional_derivative_from_cache(lag_cache, Q, out_dim=0)
                )
                M1[:, :, i, j] = T
                if j != i:
                    M1[:, :, j, i] = T

        cache[key] = dict(C1=C1, M1=M1)
        return cache[key]

    def _finite_difference_acceleration_first_derivatives(self, cache):
        key = "_fd_acceleration_first_derivatives"
        if key in cache:
            return cache[key]

        d = int(cache["d"])
        z = cache["x"]
        B, I = int(z.shape[0]), int(z.shape[1])
        y0 = torch.zeros(B, 1, dtype=z.dtype, device=z.device)
        eps = 1e-6

        dacc_dz = z.new_zeros(B, d, I)
        for j in range(I):
            e_j = torch.zeros(I, dtype=z.dtype, device=z.device)
            e_j[j] = eps
            z_p = z + e_j
            z_m = z - e_j

            c_p = self.lagrangian.build_cache((z_p, y0))
            if 'grad' not in c_p:
                c_p['grad'] = self.lagrangian.grad(c_p)
            if 'grad_grad' not in c_p:
                c_p['grad_grad'] = self.lagrangian.grad_grad(c_p)
            gq_p, _, M_p, Hvq_p = self._lagrangian_derivs(c_p, d)
            acc_p, _ = self._acceleration(gq_p, None, M_p, Hvq_p, z_p[:, d:])

            c_m = self.lagrangian.build_cache((z_m, y0))
            if 'grad' not in c_m:
                c_m['grad'] = self.lagrangian.grad(c_m)
            if 'grad_grad' not in c_m:
                c_m['grad_grad'] = self.lagrangian.grad_grad(c_m)
            gq_m, _, M_m, Hvq_m = self._lagrangian_derivs(c_m, d)
            acc_m, _ = self._acceleration(gq_m, None, M_m, Hvq_m, z_m[:, d:])

            dacc_dz[:, :, j] = (acc_p - acc_m) / (2.0 * eps)

        out = dacc_dz.transpose(1, 2).contiguous()
        cache[key] = out
        return out

    def _acceleration_first_derivatives_from_cache(self, cache):
        key = "_acceleration_first_derivatives"
        if key in cache:
            return cache[key]

        if not self._has_exact_acceleration_jacobian():
            out = self._finite_difference_acceleration_first_derivatives(cache)
            cache[key] = out
            return out

        z = cache["x"]
        d = int(cache["d"])
        B, I = int(z.shape[0]), int(z.shape[1])
        H = cache["lag_cache"]["grad_grad"].squeeze(1)
        blocks = self._third_derivative_block_tensors(cache)
        C1, M1 = blocks["C1"], blocks["M1"]

        gq1 = H[:, :d, :].transpose(1, 2).contiguous()
        vel_basis = z.new_zeros(I, d)
        vel_basis[d:, :] = torch.eye(d, dtype=z.dtype, device=z.device)
        drhs = gq1 - torch.einsum("birk,bk->bir", C1, cache["v"]) - torch.einsum(
            "brk,ik->bir", cache["H_vq"], vel_basis
        )

        I_d = torch.eye(d, dtype=z.dtype, device=z.device).unsqueeze(0)
        M_reg = cache["M"] + self.reg_mass * I_d
        numer = drhs - torch.einsum("birk,bk->bir", M1, cache["acc"])
        out = torch.linalg.solve(
            M_reg[:, None, :, :].expand(B, I, d, d), numer.unsqueeze(-1)
        ).squeeze(-1)
        cache[key] = out
        return out

    def _acceleration_trace_from_cache(self, cache, W):
        if not self._has_exact_stage_trace():
            return None

        bm = self._lagrangian_base_model()
        lag_cache = cache["lag_cache"]
        z = cache["x"]
        d = int(cache["d"])
        B = int(z.shape[0])

        blocks = self._third_derivative_block_tensors(cache)
        C1, M1 = blocks["C1"], blocks["M1"]

        tau_g = self._squeeze_single_output_vector(
            bm.hessian_directional_derivative_from_cache(lag_cache, W, out_dim=0)
        )
        tau_H = self._squeeze_single_output_hessian(
            bm.weighted_trace_hessians_hessian_from_cache(lag_cache, W, out_dim=0)
        )
        tau_H = 0.5 * (tau_H + tau_H.transpose(-1, -2))

        batched = W.ndim == 4
        if batched:
            tau_gq = tau_g[..., :d]
            tau_C = tau_H[..., d:, :d]
            tau_M = tau_H[..., d:, d:]

            W_xv = W[..., :, d:]
            cross_Cv = 2.0 * torch.einsum("birj,bkij->bkr", C1, W_xv)
            tau_rhs = tau_gq - torch.einsum("bkrj,bj->bkr", tau_C, cache["v"]) - cross_Cv
        else:
            tau_gq = tau_g[:, :d]
            tau_C = tau_H[:, d:, :d]
            tau_M = tau_H[:, d:, d:]

            W_xv = W[:, :, d:]
            cross_Cv = 2.0 * torch.einsum("birj,bij->br", C1, W_xv)
            tau_rhs = tau_gq - torch.einsum("brj,bj->br", tau_C, cache["v"]) - cross_Cv

        dacc_dz = self._acceleration_first_derivatives_from_cache(cache)
        if batched:
            Wa = torch.einsum("bkij,bjd->bkid", W, dacc_dz)
            cross_Ma = 2.0 * torch.einsum("bmij,bkmj->bki", M1, Wa)
        else:
            Wa = torch.einsum("bij,bjd->bid", W, dacc_dz)
            cross_Ma = 2.0 * torch.einsum("bmij,bmj->bi", M1, Wa)

        I_d = torch.eye(d, dtype=z.dtype, device=z.device).unsqueeze(0)
        M_reg = cache["M"] + self.reg_mass * I_d
        if batched:
            numer = tau_rhs - torch.einsum("bkij,bj->bki", tau_M, cache["acc"]) - cross_Ma
            return torch.linalg.solve(
                M_reg[:, None, :, :].expand(B, numer.size(1), d, d), numer.unsqueeze(-1)
            ).squeeze(-1)
        numer = tau_rhs - torch.einsum("bij,bj->bi", tau_M, cache["acc"]) - cross_Ma
        return torch.linalg.solve(M_reg, numer.unsqueeze(-1)).squeeze(-1)

    def _state_output_hessians_from_cache(self, cache):
        key = "_trace_state_hessians_graph"
        if key in cache:
            return cache[key]

        with torch.enable_grad():
            z = cache['x']
            if not z.requires_grad:
                z = z.detach().clone().requires_grad_(True)

            f = self.forward(z)
            if f.ndim == 1:
                f = f.unsqueeze(-1)

            B, I = int(z.shape[0]), int(z.shape[1])
            eye = torch.eye(B * I, dtype=z.dtype, device=z.device)
            batch_idx = torch.arange(B, device=z.device)

            blocks = []
            for o in range(f.shape[1]):
                g = torch.autograd.grad(
                    f[:, o].sum(),
                    z,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if g is None:
                    g = torch.zeros_like(z)

                dG = torch.autograd.grad(
                    g.reshape(-1),
                    z,
                    grad_outputs=eye,
                    is_grads_batched=True,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if dG is None:
                    dG = z.new_zeros(B * I, B, I)

                H_o = dG.view(B, I, B, I)[batch_idx, :, batch_idx, :]
                blocks.append(H_o)

            H = torch.stack(blocks, dim=1)

        cache[key] = H
        return H

    def weighted_trace_hessians_from_cache(self, cache, Wb, out_dim=None):
        """Projected trace of the one-step state map Hessian wrt the input state.

        This intentionally follows the forward state map `f`, not the augmented
        residual rows used for gauge regularization. Dynamics wrappers compose
        state maps stage-by-stage, so returning the state output rows here keeps
        the chain rule exact for rollout traces.
        """
        O_state = self._trace_output_dim(cache)

        if out_dim is not None and not (0 <= int(out_dim) < O_state):
            raise RuntimeError(
                f"LagrangianStepAdaptor out_dim={out_dim} is invalid for state output dimension {O_state}"
            )

        if out_dim is None:
            W = self._coerce_trace_projection_batch(cache, Wb)
            tau_acc = self._acceleration_trace_from_cache(cache, W)
            if tau_acc is not None:
                if tau_acc.ndim == 2:
                    return torch.cat((self.h * self.h * tau_acc, self.h * tau_acc), dim=-1)

                tau_state = torch.cat((self.h * self.h * tau_acc, self.h * tau_acc), dim=-1)
                return torch.diagonal(tau_state, dim1=1, dim2=2)

            H = self._state_output_hessians_from_cache(cache)
            if W.ndim == 3:
                return (H * W[:, None]).sum(dim=(-1, -2))
            return (H * W).sum(dim=(-1, -2))

        outputs = range(O_state) if out_dim is None else [int(out_dim)]
        vals = []
        for o in outputs:
            W = self._coerce_trace_projection(cache, Wb, out_dim=o)
            tau_acc = self._acceleration_trace_from_cache(cache, W)
            if tau_acc is None:
                H = self._state_output_hessians_from_cache(cache)
                vals.append((H[:, o] * W).sum(dim=(-1, -2)))
                continue

            tau_state = torch.cat((self.h * self.h * tau_acc, self.h * tau_acc), dim=-1)
            vals.append(tau_state[:, o])

        if out_dim is None:
            return torch.stack(vals, dim=1)
        return vals[0]

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        return self.weighted_trace_hessians_from_cache(
            cache,
            cache.get('trace_projection', None),
            out_dim=out_dim,
        )

    def _state_jac(self, c):
        """Compute ∂z'/∂z for the symplectic Euler step.

        z' = [q + h·(v + h·acc),  v + h·acc]
        where acc = M⁻¹ rhs and rhs, M depend on (q,v).

        Returns [B, 2d, 2d].
        """
        h = self.h
        d = int(c['d'])
        B = int(c['x'].shape[0])
        I_d = torch.eye(d, dtype=c['x'].dtype, device=c['x'].device).unsqueeze(0).expand(B, -1, -1)

        dacc_dz = self._acceleration_first_derivatives_from_cache(c)   # [B, 2d, d]
        dacc_dq = dacc_dz[:, :d, :].transpose(1, 2).contiguous()       # [B, d, d]
        dacc_dv = dacc_dz[:, d:, :].transpose(1, 2).contiguous()       # [B, d, d]

        # Symplectic Euler: v' = v + h·acc,  q' = q + h·v'
        # ∂v'/∂q = h · ∂acc/∂q
        # ∂v'/∂v = I + h · ∂acc/∂v
        # ∂q'/∂q = I + h · ∂v'/∂q = I + h² · ∂acc/∂q
        # ∂q'/∂v = h · (I + h · ∂acc/∂v) = h · ∂v'/∂v
        dv_dq = h * dacc_dq
        dv_dv = I_d + h * dacc_dv
        dq_dq = I_d + h * dv_dq
        dq_dv = h * dv_dv

        top = torch.cat((dq_dq, dq_dv), -1)
        bot = torch.cat((dv_dq, dv_dv), -1)
        return torch.cat((top, bot), -2)  # [B, 2d, 2d]

    def grad(self, c, *, out_dim=None):
        J = self._state_jac(c)
        return J if out_dim is None else J[:, out_dim:out_dim + 1]

    def _jacobian(self, c, *, out_dim=None):
        B = c['x'].size(0)
        d = c['d']
        P = self.num_parameters()
        if P == 0:
            J = c['x'].new_zeros(B, 2 * d, 0)
        else:
            J = -c['jac']  # [B, 2d, P], negative because r = y - f
        return J if out_dim is None else J[:, out_dim:out_dim + 1]

    def residuals(self, cache, data, track_grad: bool = False):
        if 'r' in cache:
            return cache['r'] if track_grad else cache['r'].detach()
        x, y = self._unpack_xy(data)
        with torch.set_grad_enabled(track_grad):
            f = self.forward(x)
            r = y - f
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad: bool = False):
        x, y = self._unpack_xy(data)
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    def jvp(self, cache, v, *, out_dim=None):
        d = cache['d']
        I = 2 * d
        P = self.num_parameters()
        if v.ndim == 1 and P > 0 and v.numel() == P:
            Jtheta = self._jacobian(cache, out_dim=out_dim)
            return (Jtheta @ v).squeeze(-1)
        Jx = self.grad(cache, out_dim=out_dim)  # [B, 2d, 2d] — state-only
        # Input-space JVP: regularization rows have zero input Jacobian,
        # so we compute the 2d-row result from _state_jac and pad if needed.
        n_reg = cache['O'] - I  # number of regularization rows
        def _pad(result):
            if n_reg > 0:
                B = result.size(0)
                pad_shape = list(result.shape)
                pad_shape[-2 if result.ndim >= 3 else -1] = n_reg
                # For 2d result [B, O_state] → pad to [B, O_state + n_reg]
                if result.ndim == 2:
                    return torch.cat((result, result.new_zeros(B, n_reg)), dim=1)
                elif result.ndim == 3:
                    return torch.cat((result, result.new_zeros(B, n_reg, result.size(2))), dim=1)
            return result
        if v.ndim == 1 and v.numel() == I:
            return _pad(-torch.einsum('boi,i->bo', Jx, v))
        if v.ndim == 2 and v.size(1) == I:
            return _pad(-torch.einsum('boi,bi->bo', Jx, v))
        if v.ndim == 3 and v.size(1) == I:
            return _pad(-torch.einsum('boi,bik->bok', Jx, v))
        if v.ndim == 2 and v.size(0) == I:
            return _pad(-torch.einsum('boi,ik->bok', Jx, v))
        raise ValueError(f'jvp: unexpected v.shape {tuple(v.shape)}')

    def vjp(self, cache, w, *, out_dim=None):
        if w is None:
            w = cache.get('r', None)
        if w is None:
            raise RuntimeError('vjp: w is None and no residuals in cache')
        J = self._jacobian(cache, out_dim=out_dim)
        if out_dim is None:
            if w.ndim == 1 and w.numel() == J.size(1):
                return torch.einsum('o,bop->op', w, J)
            if w.ndim == 2:
                return torch.einsum('bo,bop->op', w, J)
            raise ValueError(f'vjp: unexpected w.shape {tuple(w.shape)}')
        if w.ndim == 1:
            w = w.unsqueeze(1)
        return torch.einsum('bo,bop->p', w, J).unsqueeze(0)

    def diag(self, c, out_dim=None):
        J = self._jacobian(c, out_dim=out_dim)
        if J.numel() == 0:
            return J.new_zeros(0)
        return (J.reshape(-1, J.size(-1)).square()).sum(0)

    def dense(self, cache, out_dim=None):
        P = self.num_parameters()
        if P == 0:
            t = cache['M']
            return t.new_zeros(0, 0)
        J = self._jacobian(cache, out_dim=out_dim)
        Jf = J.reshape(-1, P) if out_dim is None else J.squeeze(1)
        return Jf.T @ Jf

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        """Exact parameter-space action of Σ_i c_i ∇²r_i on a direction v.

        This keeps the provider contract in OSTP order while using autograd on
        the actual module parameters in TSOP order internally.
        """
        params = self._trainable_params()
        if len(params) == 0:
            return torch.zeros_like(torch.as_tensor(v))

        v_provider = torch.as_tensor(v, device=params[0].device, dtype=params[0].dtype)
        if v_provider.ndim == 1:
            v_cols = v_provider.view(-1, 1)
            squeeze_out = True
        elif v_provider.ndim == 2:
            v_cols = v_provider
            squeeze_out = False
        else:
            raise RuntimeError(
                f"LagrangianStepAdaptor expected 1D or 2D exact-curvature direction, got shape {tuple(v_provider.shape)}"
            )

        v_tsop = self._provider_ostp_to_tsop(v_provider)

        r = cache.get("r", None)
        if r is None:
            r = self.residuals(cache, None, track_grad=True)
        if out_dim is not None:
            r = r[:, int(out_dim):int(out_dim) + 1]
        if not torch.is_tensor(r):
            return None

        if correction_weights is None:
            c = torch.ones_like(r)
        else:
            c = torch.as_tensor(correction_weights, device=r.device, dtype=r.dtype)
            if out_dim is not None and c.ndim >= 2 and int(c.shape[1]) != 1:
                c = c[:, int(out_dim):int(out_dim) + 1]
            try:
                c = c.expand_as(r)
            except RuntimeError:
                c = c.reshape_as(r)

        scalar = (c * r).sum()
        if not bool(getattr(scalar, "requires_grad", False)):
            return torch.zeros_like(v_provider)

        first = torch.autograd.grad(
            scalar,
            params,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        hv_cols = []
        for j in range(int(v_cols.shape[1])):
            col = v_tsop[:, j] if v_tsop.ndim == 2 else v_tsop
            chunks = []
            off = 0
            for p in params:
                n = int(p.numel())
                chunks.append(col[off:off + n].reshape_as(p))
                off += n

            directional = None
            for g, dv in zip(first, chunks):
                if g is None:
                    continue
                term = (g * dv).sum()
                directional = term if directional is None else (directional + term)

            if directional is None or not bool(getattr(directional, "requires_grad", False)):
                hv_cols.append(torch.zeros_like(v_cols[:, j:j + 1]))
                continue

            second = torch.autograd.grad(
                directional,
                params,
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )
            hv_tsop = torch.cat(
                [
                    (h if h is not None else torch.zeros_like(p)).reshape(-1)
                    for p, h in zip(params, second)
                ],
                dim=0,
            )
            hv_cols.append(self._tsop_to_provider_ostp(hv_tsop).reshape(-1, 1))

        hv = torch.cat(hv_cols, dim=1) if hv_cols else torch.zeros_like(v_cols)
        return hv[:, 0] if squeeze_out else hv
