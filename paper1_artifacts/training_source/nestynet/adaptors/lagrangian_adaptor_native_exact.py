# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Native-analytic exact Jacobian variant of LagrangianStepAdaptor.

Unlike FD-based mixed derivatives, this class uses the segmented model's
analytic input-Hessian parameter JVP operator:
    grad_grad_analytic_jvp_from_cache
to construct exact mixed ∂H/∂θ terms for acceleration and gauge rows.
"""

import torch

from .lagrangian_adaptor import LagrangianStepAdaptor


class LagrangianStepAdaptorNativeExactJac(LagrangianStepAdaptor):
    """Lagrangian step adaptor using native analytic mixed derivatives."""

    def __init__(self, *args, native_exact_chunk: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        self.native_exact_chunk = int(max(1, native_exact_chunk))

    def _has_native_hess_jvp(self):
        return hasattr(self.lagrangian, "grad_grad_analytic_jvp_from_cache")

    def _jac_param_hessian(self, lag_cache, d):
        """Return dH/dθ with shape [B, 2d, 2d, P] in OSTP order."""
        key = "_jac_param_hessian_native_exact"
        if key in lag_cache:
            return lag_cache[key]

        if not self._has_native_hess_jvp():
            raise RuntimeError(
                "Lagrangian provider lacks grad_grad_analytic_jvp_from_cache; "
                "cannot use native exact Jacobian path."
            )

        x = lag_cache["x"]
        b = int(x.size(0))
        i = 2 * d
        p = int(self.num_parameters())
        if p == 0:
            j_h = x.new_empty(b, i, i, 0)
            lag_cache[key] = j_h
            return j_h

        j_h = x.new_zeros(b, i, i, p)
        chunk = int(self.native_exact_chunk)

        for p0 in range(0, p, chunk):
            p1 = min(p, p0 + chunk)
            for k in range(p0, p1):
                e_k = x.new_zeros(p)
                e_k[k] = 1.0
                # out_dim=0 because Lagrangian output is scalar
                dH_k = self.lagrangian.grad_grad_analytic_jvp_from_cache(
                    lag_cache, e_k, out_dim=0
                )  # [B, 2d, 2d]
                j_h[..., k] = dH_k

        lag_cache[key] = j_h
        return j_h

    def _jac_param_acc(self, lag_cache, d, v, acc):
        if not self._has_native_hess_jvp():
            return super()._jac_param_acc(lag_cache, d, v, acc)

        # Exact ∂(∂L/∂x)/∂θ at current x
        dg = self.lagrangian.grad_analytic_jacobian(
            lag_cache, getattr(self.lagrangian, "segments", None)
        )
        if dg.dim() == 4 and dg.size(1) == 1:
            dg = dg.squeeze(1)  # [B, 2d, P]
        d_gradq_dtheta = dg[:, :d, :]  # [B, d, P]

        # Exact mixed ∂H/∂θ, then contract with u=[v,acc]
        j_h = self._jac_param_hessian(lag_cache, d)  # [B, 2d, 2d, P]
        u = torch.cat((v, acc), dim=-1)              # [B, 2d]
        # d2_vrows[b,i,p] = Σ_j ∂H[d+i,j]/∂θ_p * u[b,j]
        d2_vrows = torch.einsum("bikp,bk->bip", j_h[:, d:, :, :], u)  # [B, d, P]

        numerator = d_gradq_dtheta - d2_vrows  # [B, d, P]

        _, _, M, _ = self._lagrangian_derivs(lag_cache, d)
        M_reg = M + self.reg_mass * torch.eye(
            d, dtype=M.dtype, device=M.device
        ).unsqueeze(0)
        jac_acc = torch.linalg.solve(M_reg, numerator)  # [B, d, P]
        return jac_acc

    def _jac_param_M_network(self, lag_cache, d):
        if not self._has_native_hess_jvp():
            return super()._jac_param_M_network(lag_cache, d)
        j_h = self._jac_param_hessian(lag_cache, d)     # [B,2d,2d,P]
        return j_h[:, d:, d:, :]                        # [B,d,d,P]

    def _jac_param_H_vq_network(self, lag_cache, d):
        if not self._has_native_hess_jvp():
            return super()._jac_param_H_vq_network(lag_cache, d)
        j_h = self._jac_param_hessian(lag_cache, d)     # [B,2d,2d,P]
        return j_h[:, d:, :d, :]                        # [B,d,d,P]
