# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_g_model_jvp_vjp_audit.py
#
import pytest
import torch

import nestynet
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp

torch.set_default_dtype(torch.float64)

def _mk_model(Nx,O,S,device="cpu"):
    kw=dict(model_base_name='G_Model',model_scale=1.0,dtype=torch.float64,device=device,num_segments=S)
    net=nestynet.nets.NestyNet_Model(Nout_size=O,Nx_size=Nx,**kw); bm=net.base_model
    seg=torch.arange(bm.num_segments); return net,bm,seg

def _build_bm_cache(bm,x,segments):
    with torch.no_grad(): f=bm(x)
    return bm.build_cache((x,f),segments)

def _flatten_tsop_to_ostp_row(ps,grads,bm):
    v_tsop=torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for p,g in zip(ps,grads)])
    return tsop_to_ostp(v_tsop,bm)

def _v_ostp_only_K(bm,Nx):
    ps=list(bm.parameters())
    grads=[torch.randn_like(p) if Nx in p.shape else torch.zeros_like(p) for p in ps]
    v_tsop=torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for p,g in zip(ps,grads)])
    return tsop_to_ostp(v_tsop,bm)

@pytest.mark.parametrize("num_segments",[1,2])
@pytest.mark.parametrize("O",[1,2])
@pytest.mark.parametrize("Nx",[2])
def test_jvp_autograd_contract(num_segments,O,Nx):
    torch.manual_seed(0); B=1
    _,bm,seg=_mk_model(Nx,O,num_segments)
    x=torch.randn(B,Nx); cache=_build_bm_cache(bm,x,seg)
    K=cache["K"]
    if K.dim()==4: Nx_c,W,S=K.shape[1],K.shape[2],K.shape[3]
    else: Nx_c,W,S=K.shape[1],K.shape[2],1
    assert Nx_c==Nx and S==num_segments
    Pseg,Ptot=W+W+W*Nx, O*S*(W+W+W*Nx)
    v_ostp_flat=torch.randn(Ptot,dtype=x.dtype)
    v_api=v_ostp_flat.view(S*Pseg) if O==1 else v_ostp_flat.view(O,S*Pseg)
    Jv=bm.analytic_jvp_from_cache(cache,v_api,out_dim=None)   # (B,O) or (B,)
    if Jv.dim()==1: Jv=Jv.unsqueeze(-1)
    A=torch.randn_like(Jv).detach()
    lhs=(A*Jv).sum()
    x_req=x.clone().requires_grad_(True)
    f=bm(x_req)
    if f.dim()==1: f=f.unsqueeze(-1)
    s=(A*f).sum()
    ps=list(bm.parameters())
    g_ref=torch.autograd.grad(s,ps,allow_unused=True)
    g_ref_ostp=_flatten_tsop_to_ostp_row(ps,g_ref,bm)
    rhs=(g_ref_ostp*v_ostp_flat).sum()
    assert torch.allclose(lhs,rhs,atol=1e-8,rtol=0.0), f"|lhs-rhs|={(lhs-rhs).abs().item()}"

@pytest.mark.parametrize("num_segments",[1,2])
@pytest.mark.parametrize("O",[1,2])
@pytest.mark.parametrize("Nx",[2])
def test_jvp_vjp_adjoint(num_segments,O,Nx):
    torch.manual_seed(1); B=1
    _,bm,seg=_mk_model(Nx,O,num_segments)
    x=torch.randn(B,Nx); cache=_build_bm_cache(bm,x,seg)
    K=cache["K"]
    if K.dim()==4: Nx_c,W,S=K.shape[1],K.shape[2],K.shape[3]
    else: Nx_c,W,S=K.shape[1],K.shape[2],1
    assert Nx_c==Nx and S==num_segments
    Pseg,Ptot=W+W+W*Nx, O*S*(W+W+W*Nx)
    v_ostp_flat=torch.randn(Ptot,dtype=x.dtype)
    v_api=v_ostp_flat.view(S*Pseg) if O==1 else v_ostp_flat.view(O,S*Pseg)
    Jv=bm.analytic_jvp_from_cache(cache,v_api,out_dim=None)
    if Jv.dim()==1: Jv=Jv.unsqueeze(-1)
    A=torch.randn_like(Jv).detach()
    g=bm.analytic_vjp_from_cache(cache,A,out_dim=None)        # (O,S*Pseg) or (S*Pseg)
    lhs=(A*Jv).sum()
    rhs=(g.reshape(-1)*v_ostp_flat).sum()
    assert torch.allclose(lhs,rhs,atol=1e-8,rtol=0.0), f"|lhs-rhs|={(lhs-rhs).abs().item()}"

@pytest.mark.parametrize("num_segments",[1,2])
@pytest.mark.parametrize("O",[2])
@pytest.mark.parametrize("Nx",[2])
def test_jvp_single_output_path(num_segments,O,Nx):
    torch.manual_seed(2); B=1
    _,bm,seg=_mk_model(Nx,O,num_segments)
    x=torch.randn(B,Nx); cache=_build_bm_cache(bm,x,seg)
    K=cache["K"]; W=K.shape[2]; S=K.shape[3] if K.dim()==4 else 1
    Pseg=W+W+W*Nx
    o=0
    v_o=torch.randn(S*Pseg,dtype=x.dtype)
    Jv_o=bm.analytic_jvp_from_cache(cache,v_o,out_dim=o)      # (B,)
    A=torch.randn_like(Jv_o).detach()
    lhs=(A*Jv_o).sum()
    A_full=torch.zeros((x.shape[0],O),dtype=x.dtype); A_full[:,o]=A
    g_all=bm.analytic_vjp_from_cache(cache,A_full,out_dim=None)  # (O,S*Pseg)
    rhs=(g_all[o]*v_o).sum()
    assert torch.allclose(lhs,rhs,atol=1e-8,rtol=0.0)

@pytest.mark.parametrize("num_segments",[1])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2])
def test_jvp_diagnostic_ordering(num_segments,O,Nx, capfd):
    """Diagnostic print to compare lhs vs rhs_ostp vs rhs_tsop."""
    torch.manual_seed(123); B=1
    _,bm,seg=_mk_model(Nx,O,num_segments)
    x=torch.randn(B,Nx); cache=_build_bm_cache(bm,x,seg)

    # geometry
    K=cache["K"]
    if K.dim()==4: _,W,S=K.shape[1],K.shape[2],K.shape[3]
    else: _,W,S=K.shape[1],K.shape[2],1
    Pseg,Ptot=W+W+W*Nx, O*S*(W+W+W*Nx)

    v_ostp=torch.randn(Ptot,dtype=x.dtype)
    v_api=v_ostp.view(S*Pseg) if O==1 else v_ostp.view(O,S*Pseg)

    # Build random x, cache, and random A and v_ostp (flattened in OSTP)
    Jv = bm.analytic_jvp_from_cache(cache, v_api, out_dim=None)
    if Jv.dim()==1: Jv=Jv.unsqueeze(-1)
    A  = torch.randn_like(Jv).detach()
    lhs = (A * Jv).sum()

    # 1) Compare with VJP (assumed OSTP)
    g_ostp = bm.analytic_vjp_from_cache(cache, A, out_dim=None).reshape(-1)
    rhs_ostp = (g_ostp * v_ostp).sum()

    # 2) Now convert both sides through a TSOP↔OSTP map
    v_tsop  = ostp_to_tsop(v_ostp, bm)
    g_tsop  = ostp_to_tsop(g_ostp, bm)
    rhs_tsop = (g_tsop * v_tsop).sum()

    print(f"diagnostic: {float(lhs)}, {float(rhs_ostp)}, {float(rhs_tsop)}")
    # We don't assert here — it's for manual inspection.

    captured = capfd.readouterr()
    print(captured.out, end='')  # This will show during test run with -s
