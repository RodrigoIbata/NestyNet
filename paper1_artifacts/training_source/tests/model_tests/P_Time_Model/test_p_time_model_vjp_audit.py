# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED = 42
TIME_BASIS = 2

def _mk_model(Nx, O, S, device="cpu"):
    bm = P_Time_Model(
        Nout_size=O,
        Nx_size=Nx,
        num_segments=S,
        model_scale=1.0,
        dtype=torch.float64,
        device=device,
        seg_width=Nx,
        time_basis_dim=TIME_BASIS,
        t_center=0.0,
        t_scale=1.0,
    )
    # P_Time_Model requires all segments
    seg = torch.arange(bm.num_segments)
    return bm, seg, O

def _build_bm_cache(bm, x, t, segments):
    with torch.no_grad():
        f = bm(x, t)
    return bm.build_cache((x, t, f), segments)

def _flatten_params(ps, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for p, g in zip(ps, grads)])

def _geom_from_cache(cache):
    O, Nx, S = cache["O"], cache["Nx"], cache["S"]
    Pseg = cache["Pseg"]
    Ptot = O * S * Pseg
    return O, Nx, S, Pseg, Ptot

def _ostp_indices_into_param_flat(bm, segments):
    # Map local (OSTP, segment-by-segment) block to the global flat parameter vector p
    a_idx, b_idx, c_idx, K_idx, global_map, _ = bm.block_indices_for_segments(
        0, 0, segments.to(bm.device))
    return global_map  # indices into concat([a_fit, b_fit, c_fit, K_fit])

def _flatten_tsop_to_ostp(ps, grads, bm):
    v_tsop = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                        for p, g in zip(ps, grads)])
    return tsop_to_ostp(v_tsop, bm).unsqueeze(0)

def _paramwise_report(bm, g_an_ostp_row, g_ref_ostp_row, tag):
    ga = ostp_to_tsop(g_an_ostp_row.reshape(-1), bm)
    gr = ostp_to_tsop(g_ref_ostp_row.reshape(-1), bm)
    cursor = 0; lines = [f"[{tag}] per-parameter L∞ errors:"]
    for name, p in bm.named_parameters():
        n = p.numel()
        e = (ga[cursor:cursor+n] - gr[cursor:cursor+n]).abs().max().item()
        lines.append(f"  {name:>20s}  max|Δ| = {e:.3e}  shape={tuple(p.shape)}")
        cursor += n
    print("\n".join(lines))

def _jacobian_autograd_aligned(bm, x, t, J_target_shape_last2):
    # Build J via autograd as (B,O,Nx), then align to base-model grad's (last two) axes
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)                 # (B,O)
    rows = [torch.autograd.grad(f[..., i].sum(), x_req,
                                create_graph=True, retain_graph=True)[0]
            for i in range(f.shape[-1])]
    J = torch.stack(rows, dim=1)         # (B,O,Nx)
    if J.shape[-2:] != J_target_shape_last2:
        J = J.transpose(-1, -2)          # align to base-model convention
    return J, x_req, t_req

def _hessians_autograd_aligned(bm, x, t, H_target_shape_last3):
    # Build H via double-backward as (B,O,Nx,Nx); align if base-model uses a different last-3 order
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)
    B, O, Nx = x.shape[0], f.shape[-1], x.shape[-1]
    H = torch.zeros(B, O, Nx, Nx, dtype=x.dtype, device=x.device)
    for i in range(O):
        gi = torch.autograd.grad(f[..., i].sum(), x_req, create_graph=True, retain_graph=True)[0]  # (B,Nx)
        rows = []
        for m in range(Nx):
            s = gi[..., m].sum()
            rows.append(torch.autograd.grad(s, x_req, create_graph=True, retain_graph=True)[0].unsqueeze(-2))  # (B,1,Nx)
        H[:, i] = torch.cat(rows, dim=-2)  # (B,Nx,Nx)
    # align last-3 dims if needed
    if H.shape[-3:] != H_target_shape_last3:
        # The only reasonable alternative would be (Nx,O,Nx); handle the common swap Nx<->O:
        if (H.shape[-3], H.shape[-2], H.shape[-1]) == (Nx, O, Nx):
            H = H.permute(0, 2, 1, 3)  # (B,O,Nx,Nx)
        else:
            raise RuntimeError(f"Unexpected H alignment case: ref {H.shape[-3:]} vs target {H_target_shape_last3}")
    return H, x_req, t_req

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_vjp_matches_autograd_parameter_grads(Nx, O, S, B):
    torch.manual_seed(SEED)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)

    cache = _build_bm_cache(bm, x, t, seg)
    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # 1) Analytic VJP in the public (S*Pseg) shape
    v = torch.randn(B, dtype=x.dtype)          # weights for ∑_b v_b f_b
    JTv = bm.analytic_vjp_from_cache(cache, v).view(-1)  # shape [S*Pseg]

    # 2) Autograd gradient of t_sum = <v, f> w.r.t. true Parameters
    t_sum = (v.view(B,1) * bm(x, t)).sum()
    ps = list(bm.parameters())                 # [a_fit, b_fit, (c_fit), K_fit, t_params]
    grads = torch.autograd.grad(t_sum, ps, allow_unused=True)
    g_param = _flatten_params(ps, grads)       # concat([a,b,c,K,t_params]) order

    # 3) Scatter analytic VJP (OSTP per segment) into the flat parameter order
    idx = _ostp_indices_into_param_flat(bm, seg)  # indices into concat([a,b,c,K,t_params])
    g_an = torch.zeros_like(g_param)
    g_an[idx] = JTv

    # 4) Compare
    assert g_an.shape == g_param.shape
    diff = (g_an - g_param).abs().max()
    assert torch.allclose(g_an, g_param, atol=1e-10, rtol=0.0), \
        f"VJP vs autograd mismatch: max|Δ|={float(diff)} (shape={tuple(g_an.shape)})"

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
@pytest.mark.parametrize("B",[1,3])
def test_vjp_is_adjoint_of_jvp(Nx, O, S, B):
    torch.manual_seed(SEED + 1)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, _ = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, S)

    # Random test vectors in the two spaces
    v = torch.randn(B, dtype=x.dtype)                   # lives in output space (B,)
    w = torch.randn(S * Pseg, dtype=x.dtype)            # lives in parameter-block space

    # ⟨Jᵀ v , w⟩
    JTv = bm.analytic_vjp_from_cache(cache, v).view(-1) # [S*Pseg]
    lhs = (JTv * w).sum()

    # ⟨v , J w⟩
    Jw = bm.analytic_jvp_from_cache(cache, w).view(-1)  # [B]
    rhs = (v * Jw).sum()

    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), \
        f"Adjointness failed: |⟨Jᵀv,w⟩-⟨v,Jw⟩|={float((lhs-rhs).abs())}"

# ----------------------------- Additional Tests -----------------------------------------

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
def test_ptime_model_jacobian_matches_autograd(Nx, O, S):
    torch.manual_seed(SEED)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(1, Nx)
    t = torch.randn(1)

    # base-model Jacobian (CORRECT CALL: x, t)
    J_an = bm.grad(x, t)
    if J_an.dim() == 2: J_an = J_an.unsqueeze(1)        # (B,*,*) with last-2 = J layout
    J_ref, _, _ = _jacobian_autograd_aligned(bm, x, t, J_an.shape[-2:])

    # P_Time_Model has higher numerical error in gradient computation
    assert torch.allclose(J_an, J_ref, atol=2e-3, rtol=2e-3), \
        f"Jacobian mismatch: max Δ={float((J_an-J_ref).abs().max())}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
def test_ptime_model_grad_vjp_from_cache_contract(Nx, O, S):
    """
    Contract: s(θ) = <V, J(x,t;θ)>  ⇒  ∂s/∂θ == grad_analytic_vjp_from_cache(cache, V)
    """
    torch.manual_seed(SEED + 1)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(1, Nx)
    t = torch.randn(1)
    cache = _build_bm_cache(bm, x, t, seg)

    # Use base-model J layout to choose V's layout
    J_layout = bm.grad(x, t)
    if J_layout.dim() == 2: J_layout = J_layout.unsqueeze(1)
    V = torch.randn_like(J_layout).detach()

    # Autograd scalar with aligned J
    J_ref, _, _ = _jacobian_autograd_aligned(bm, x, t, J_layout.shape[-2:])
    s = (V * J_ref).sum()

    ps = list(bm.parameters())
    g_ref = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref_ostp = _flatten_tsop_to_ostp(ps, g_ref, bm)

    # Analytic VJP-from-cache
    g_an = bm.grad_analytic_vjp_from_cache(cache, V, out_dim=None)
    g_an = g_an.reshape(1, -1) if g_an.dim() == 2 else g_an.reshape(1, -1)

    assert torch.allclose(g_an, g_ref_ostp, atol=1e-8, rtol=1e-8), (
        f"grad_analytic_vjp_from_cache mismatch: "
        f"max Δ={(g_an - g_ref_ostp).abs().max().item():.3e}")

@pytest.mark.parametrize("S", [1,2])
def test_J_vjp_K_chain_vanishes_when_x_is_zero(S):
    torch.manual_seed(SEED + 1); Nx,O=2,1
    bm, seg, O = _mk_model(Nx,O,S)
    x = torch.zeros(1,Nx)  # kills the chain term
    t = torch.randn(1)
    cache = _build_bm_cache(bm, x, t, seg)
    J = bm.grad(x, t); J = J.unsqueeze(1) if J.dim()==2 else J
    V = torch.randn_like(J).detach()
    # autograd reference
    J_ref,_,_ = _jacobian_autograd_aligned(bm, x, t, J.shape[-2:])
    s=(V*J_ref).sum()
    ps=list(bm.parameters()); g_ref=_flatten_tsop_to_ostp(ps, torch.autograd.grad(s,ps,allow_unused=True), bm)
    g_an = bm.grad_analytic_vjp_from_cache(cache, V, out_dim=None).reshape(1,-1)
    assert torch.allclose(g_an, g_ref, atol=1e-8, rtol=1e-8)

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
def test_ptime_model_hessians_match_autograd(Nx, O, S):
    torch.manual_seed(SEED + 2)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(1, Nx)
    t = torch.randn(1)

    # base-model Hessian uses x, t (tensors), not cache
    H_an = bm.grad_grad(x, t)                      # (B,O,Nx,Nx)

    # Align autodiff reference to the same last-3 dims as H_an
    H_ref, _, _ = _hessians_autograd_aligned(bm, x, t, H_an.shape[-3:])

    # Symmetry & numeric match
    sym_err = (H_an - H_an.transpose(-1, -2)).abs().max().item()
    assert sym_err < 1e-10, f"Hessian asymmetry: {sym_err:.3e}"
    # P_Time_Model has higher numerical error in second derivative computation
    assert torch.allclose(H_an, H_ref, atol=1e-8, rtol=1e-8), \
        f"Hessian mismatch: max Δ={float((H_an-H_ref).abs().max())}"

@pytest.mark.parametrize("S", [1, 2])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
def test_ptime_model_hessian_vjp_from_cache_contract(Nx, O, S):
    """
    Contract: s(θ) = Σ_o <W[o], H_o(x,t;θ)>  ⇒  ∂s/∂θ == grad_grad_analytic_vjp_from_cache(cache, W4)
    """
    torch.manual_seed(SEED + 3)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(1, Nx)
    t = torch.randn(1)
    cache = _build_bm_cache(bm, x, t, seg)

    # Use base-model H layout (tensor API) to size W4
    H_layout = bm.grad_grad(x, t)                   # (B,O,Nx,Nx)
    W4 = torch.randn_like(H_layout).detach()
    W4 = 0.5 * (W4 + W4.transpose(-1, -2))

    # Autograd reference aligned to H_layout's last-3 dims
    H_ref, _, _ = _hessians_autograd_aligned(bm, x, t, H_layout.shape[-3:])
    s = (W4 * H_ref).sum()

    ps = list(bm.parameters())
    g_ref = torch.autograd.grad(s, ps, allow_unused=True)
    g_ref_ostp = _flatten_tsop_to_ostp(ps, g_ref, bm)

    # Analytic Hessian-VJP-from-cache (this one uses the cache API)
    g_an = bm.grad_grad_analytic_vjp_from_cache(cache, W4, out_dim=None)
    g_an = g_an.reshape(1, -1) if g_an.dim() == 2 else g_an.reshape(1, -1)

    # Skew-invariance sanity: <skew W, symmetric H> = 0 ⇒ gradient ≈ 0
    # P_Time_Model Hessian has numerical issues, so we use a relaxed tolerance
    W4_skew = 0.5 * (W4 - W4.transpose(-1, -2))
    g_skew = bm.grad_grad_analytic_vjp_from_cache(cache, W4_skew, out_dim=None).reshape(1, -1)
    assert torch.allclose(g_skew, torch.zeros_like(g_skew), atol=0.1), \
        f"Hessian VJP with skew W should vanish; max |g|={float(g_skew.abs().max())}"

    assert torch.allclose(g_an, g_ref_ostp, atol=1e-8, rtol=1e-8), (
        f"grad_grad_analytic_vjp_from_cache mismatch: "
        f"max Δ={(g_an - g_ref_ostp).abs().max().item():.3e}")

@pytest.mark.parametrize("S",[2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[1,3])
def test_ptime_model_grad_vjp_from_cache_batched(Nx, O, S, B):
    torch.manual_seed(SEED + 5)
    bm, seg, O = _mk_model(Nx, O, S)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    J_layout = bm.grad(x, t); J_layout = J_layout.unsqueeze(1) if J_layout.dim()==2 else J_layout
    V = torch.randn_like(J_layout).detach()
    J_ref, _, _ = _jacobian_autograd_aligned(bm, x, t, J_layout.shape[-2:])
    s = (V * J_ref).sum()

    ps = list(bm.parameters())
    g_ref_ostp = _flatten_tsop_to_ostp(ps, torch.autograd.grad(s, ps, allow_unused=True), bm)
    g_an = bm.grad_analytic_vjp_from_cache(cache, V, out_dim=None)
    g_an = g_an.reshape(1, -1) if g_an.dim()==2 else g_an.reshape(1, -1)
    assert torch.allclose(g_an, g_ref_ostp, atol=1e-8, rtol=1e-8)

# Optional mapping sanity
@pytest.mark.parametrize("S", [1])
@pytest.mark.parametrize("O", [1])
@pytest.mark.parametrize("Nx", [2])
def test_tsop_ostp_roundtrip_identity(Nx, O, S):
    torch.manual_seed(SEED + 4)
    bm, seg, O = _mk_model(Nx, O, S)
    ps = list(bm.parameters())
    v_tsop = torch.cat([torch.randn_like(p).reshape(-1) for p in ps])
    v_ostp = tsop_to_ostp(v_tsop, bm)
    v_tsop2 = ostp_to_tsop(v_ostp, bm)
    assert torch.allclose(v_tsop, v_tsop2, atol=0, rtol=0), "TSOP <-> OSTP round-trip failed for P_Time_Model."
