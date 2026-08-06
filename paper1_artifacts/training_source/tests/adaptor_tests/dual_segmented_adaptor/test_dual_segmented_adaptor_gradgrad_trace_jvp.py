# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors.param_order import tsop_to_ostp

try:
    from torch.func import functional_call
except Exception:  # older PyTorch
    try:
        from torch.nn.utils.stateless import functional_call
    except Exception:
        from torch.nn.utils._stateless import functional_call

torch.set_default_dtype(torch.float64)

# If we ever fall back to the deprecated path, don’t spam the test log.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*torch\\.nn\\.utils\\.stateless\\.functional_call.*:FutureWarning"
)

# ---------- helpers ----------

def _mk_models(Nx, O0, num_segments, device="cpu"):
    from nestynet.adaptors.adaptors import SegmentedAdaptor
    from nestynet.adaptors.stacking_adaptors import DualSegmentedAdaptor
    kw = dict(model_base_name="G_Model", model_scale=1.0,
              dtype=torch.float64, device=device, num_segments=num_segments)
    m0 = nestynet.nets.NestyNet_Model(Nout_size=O0, Nx_size=Nx, **kw)
    m1 = nestynet.nets.NestyNet_Model(Nout_size=1,  Nx_size=O0, **kw)
    s0 = SegmentedAdaptor(m0, segments=torch.arange(m0.base_model.num_segments))
    s1 = SegmentedAdaptor(m1, segments=torch.arange(m1.base_model.num_segments))
    dual = DualSegmentedAdaptor(s0, s1)
    return s0, s1, dual

def _build_cache(dual, x):
    y = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
    return dual.build_cache((x, y))

def _trace_H_of_du_by_autograd(dual, x, v_tsop, W):
    # Compute S(x;v) = <W, ∇_x^2 (J_θ·v)>, per-sample, by autograd.
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        items = list(dual.named_parameters())
        names  = [n for n, _ in items]
        primals = [p for _, p in items]
        # split v_tsop into per-parameter tensors
        splits, c = [], 0
        for p in primals:
            n = p.numel()
            splits.append(v_tsop[c:c+n].view_as(p)); c += n
        assert c == v_tsop.numel()

        def f_params(*ps):
            pmap = {n: q for n, q in zip(names, ps)}
            return functional_call(dual, pmap, (x_req,))

        _, du = torch.autograd.functional.jvp(
            f_params, tuple(primals), tuple(splits), create_graph=True, strict=False
        )  # (B,1)

        g = torch.autograd.grad(du.sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)

        # contraction <W, ∇^2_x du> via divergence of W^T g
        if W.dim() == 4: W_use = W.squeeze(1)
        else:            W_use = W
        F = torch.einsum('bji,bj->bi', W_use, g)   # (B,Nx) uses W^T
        B, Nx = x.shape
        div_terms = []
        for i in range(Nx):
            dFi_dx = torch.autograd.grad(F[:, i].sum(), x_req,
                                         create_graph=True, retain_graph=True)[0]
            div_terms.append(dFi_dx[:, i])
        S = torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)  # (B,1)
        return S

# ---------- tests ----------

@pytest.mark.parametrize("num_segments", [1, 2])
@pytest.mark.parametrize("O0", [1, 2])
@pytest.mark.parametrize("Nx", [2, 3])
@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("W_mode", ["none", "3d", "4d"])  # no W, (B,Nx,Nx), (B,1,Nx,Nx)
def test_dual_trace_weighted_jvp_matches_autograd(num_segments, O0, Nx, B, W_mode):
    torch.manual_seed(321)
    _, _, dual = _mk_models(Nx, O0, num_segments)
    x = torch.randn(B, Nx)
    cache = _build_cache(dual, x)

    # Ensure composite order-mapping exists for TSOP↔OSTP conversions
    seg_all = torch.arange(dual.stage0.base_model.num_segments, device=x.device, dtype=torch.long)
    dual.base_model.build_global_map_for_all_segments(seg_all, seg_all.numel())

    # ----- projection W (optional) -----
    if W_mode == "none":
        W = torch.eye(Nx, dtype=x.dtype, device=x.device).expand(B, Nx, Nx).contiguous()
        # do NOT put W into cache → method should default to Laplacian
    elif W_mode == "3d":
        W = torch.randn(B, Nx, Nx, dtype=x.dtype, device=x.device)
        cache["W"] = W.clone()
    elif W_mode == "4d":
        W = torch.randn(B, 1, Nx, Nx, dtype=x.dtype, device=x.device)
        cache["W"] = W.clone()
    else:
        raise ValueError(W_mode)

    # ----- build a random direction v: TSOP for autograd, map to OSTP for analytic -----
    ps = list(dual.parameters())
    P = sum(p.numel() for p in ps)
    v_tsop = torch.randn(P, dtype=x.dtype, device=x.device)
    v_ostp = tsop_to_ostp(v_tsop, dual.base_model)

    # ----- analytic (expects OSTP) -----
    S_an = dual.grad_grad_trace_analytic_jvp_from_cache(cache, v_ostp, out_dim=None)  # (B,1)

    # ----- autograd reference -----
    W_ref = (torch.eye(Nx, dtype=x.dtype, device=x.device).expand(B, Nx, Nx).contiguous()
             if W_mode == "none" else cache["W"])
    S_ref = _trace_H_of_du_by_autograd(dual, x, v_tsop, W_ref)  # (B,1)

    # ----- compare -----
    assert S_an.shape == S_ref.shape == (B, 1)
    assert torch.allclose(S_an, S_ref, atol=1e-10, rtol=0.0), \
        f"Weighted trace JVP mismatch (W_mode={W_mode}): max|Δ|={float((S_an - S_ref).abs().max())}"
