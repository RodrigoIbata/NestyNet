# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Exact-autograd Jacobian variant of LagrangianStepAdaptor.

This adaptor leaves integration/residual logic unchanged and only replaces the
parameter-Jacobian blocks with exact autograd derivatives (chunked) instead of
finite-difference approximations.
"""

import torch

from .lagrangian_adaptor import LagrangianStepAdaptor


class LagrangianStepAdaptorExactJac(LagrangianStepAdaptor):
    """Lagrangian step adaptor with exact autograd Jacobians wrt parameters."""

    def __init__(self, *args, autograd_jac_chunk: int = 128, **kwargs):
        super().__init__(*args, **kwargs)
        self.autograd_jac_chunk = int(max(1, autograd_jac_chunk))

    def _trainable_params(self):
        return [p for p in self.lagrangian.parameters() if p.requires_grad]

    def _ensure_ostp_map(self, device):
        bm = self.lagrangian.base_model
        gm = getattr(bm, "all_global_map", None)
        if gm is None or gm.numel() == 0:
            seg = getattr(self.lagrangian, "segments", None)
            if seg is None:
                ns = getattr(bm, "num_segments", 1)
                seg = torch.arange(ns, device=device, dtype=torch.long)
            elif not torch.is_tensor(seg):
                seg = torch.as_tensor(seg, device=device, dtype=torch.long)
            else:
                seg = seg.to(device=device, dtype=torch.long)
            try:
                bm.build_global_map_for_all_segments(seg, int(seg.numel() or 1))
            except TypeError:
                bm.build_global_map_for_all_segments(seg)
            gm = getattr(bm, "all_global_map", None)
        return gm

    def _tsop_to_ostp_cols(self, j_tsop):
        p_expected = int(self.num_parameters())
        gm = self._ensure_ostp_map(j_tsop.device)
        if gm is not None:
            gm = gm.to(device=j_tsop.device, dtype=torch.long)
            if gm.numel() == p_expected and gm.numel() > 0:
                if int(gm.max().item()) >= j_tsop.size(1):
                    raise RuntimeError(
                        f"OSTP map index out of range: max={int(gm.max().item())}, "
                        f"tsop_width={j_tsop.size(1)}"
                    )
                return j_tsop.index_select(1, gm)
        if j_tsop.size(1) == p_expected:
            return j_tsop
        raise RuntimeError(
            f"Cannot map TSOP Jacobian to OSTP: tsop_width={j_tsop.size(1)}, "
            f"expected_ostp={p_expected}"
        )

    def _jacobian_outputs_wrt_params(self, outputs_2d):
        """Return d(outputs)/dtheta with shape [B, K, P_ostp]."""
        if outputs_2d.ndim != 2:
            raise ValueError(f"Expected rank-2 outputs, got shape {tuple(outputs_2d.shape)}")

        params = self._trainable_params()
        b, k = outputs_2d.shape
        if len(params) == 0:
            return outputs_2d.new_empty(b, k, 0)

        out_flat = outputs_2d.reshape(-1)
        n_rows = int(out_flat.numel())
        if not out_flat.requires_grad:
            return outputs_2d.new_zeros(b, k, int(self.num_parameters()))

        p_tsop = int(sum(p.numel() for p in params))
        j_tsop = outputs_2d.new_zeros(n_rows, p_tsop)

        col_spans = []
        off = 0
        for p in params:
            n = int(p.numel())
            col_spans.append((off, off + n))
            off += n

        chunk = int(self.autograd_jac_chunk)
        for start in range(0, n_rows, chunk):
            end = min(n_rows, start + chunk)
            blk = end - start
            grad_outputs = outputs_2d.new_zeros(blk, n_rows)
            row_idx = torch.arange(blk, device=outputs_2d.device, dtype=torch.long)
            src_idx = torch.arange(start, end, device=outputs_2d.device, dtype=torch.long)
            grad_outputs[row_idx, src_idx] = 1.0

            grads = torch.autograd.grad(
                out_flat,
                params,
                grad_outputs=grad_outputs,
                retain_graph=(end < n_rows),
                create_graph=False,
                allow_unused=True,
                is_grads_batched=True,
            )
            for (lo, hi), g in zip(col_spans, grads):
                if g is None:
                    continue
                j_tsop[start:end, lo:hi] = g.reshape(blk, -1)

        j_ostp = self._tsop_to_ostp_cols(j_tsop)
        return j_ostp.reshape(b, k, -1)

    def _jac_param_acc(self, lag_cache, d, v, acc):
        del lag_cache, d, v
        return self._jacobian_outputs_wrt_params(acc)

    def _jac_param_M_network(self, lag_cache, d):
        _, _, m, _ = self._lagrangian_derivs(lag_cache, d)
        if self.add_kinetic_energy:
            i_d = torch.eye(d, dtype=m.dtype, device=m.device).unsqueeze(0)
            m = m - i_d
        b = int(m.size(0))
        j = self._jacobian_outputs_wrt_params(m.reshape(b, d * d))
        return j.reshape(b, d, d, -1)

    def _jac_param_H_vq_network(self, lag_cache, d):
        _, _, _, h_vq = self._lagrangian_derivs(lag_cache, d)
        b = int(h_vq.size(0))
        j = self._jacobian_outputs_wrt_params(h_vq.reshape(b, d * d))
        return j.reshape(b, d, d, -1)
