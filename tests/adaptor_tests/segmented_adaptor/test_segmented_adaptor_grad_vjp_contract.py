# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_segmented_adaptor_grad_vjp_contract.py
import pytest
import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp


@pytest.mark.parametrize("num_segments", [1])
def test_seg_adaptor_grad_vjp_contract(num_segments):
    torch.manual_seed(0)
    Nx, O0 = 2, 2
    kw = dict(model_base_name='G_Model', model_scale=1.0, dtype=torch.float64, device='cpu', num_segments=num_segments)
    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))

    x = torch.randn(1, Nx, dtype=torch.float64)
    # adaptor cache for stage-0 alone
    c0 = s0.build_cache((x, s0(x).detach()))

    # IMPORTANT: adaptor.grad() is residual-signed; base-model sign is minus this
    J_base = - s0.grad(c0)                        # (B,O0,Nx) base-model sign
    if J_base.dim() == 2: J_base = J_base.unsqueeze(1)

    V = torch.randn_like(J_base).detach()

    # autograd reference: s = <V, J_base>
    x_req = x.clone().requires_grad_(True)
    h = s0.base_model(x_req)
    rows = [torch.autograd.grad(h[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]
            for i in range(h.shape[-1])]
    J_auto = torch.stack(rows, dim=1)             # (B,O0,Nx)
    s = (V * J_auto).sum()

    ps = list(s0.base_model.parameters())
    g_ref = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref_ostp = tsop_to_ostp(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                                         for p,g in zip(ps,g_ref)]),
                              s0.base_model).unsqueeze(0)

    # adaptor analytic VJP must match
    g_an = s0.grad_analytic_vjp_from_cache(c0, V, out_dim=None).reshape(1,-1)

    # print relative error
    rel_err = (g_an - g_ref_ostp).abs().max().item() / (g_ref_ostp.abs().max().item() + 1e-30)
    print(f"Relative error: {rel_err:.2e}")

    assert torch.allclose(g_an, g_ref_ostp, atol=1e-8, rtol=1e-8)
