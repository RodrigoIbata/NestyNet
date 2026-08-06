# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_p_time_model_jvp_vjp_audit.py
#
# Analytic JVP/VJP audits for P_Time_Model
#
import pytest
import torch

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
    return bm, seg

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
    # Map local OSTP segment-tiling used by the public API into the flat param vector
    # returned by list(bm.parameters()) i.e. concat([a_fit, b_fit, c_fit, K_fit, t_params]).
    a_idx, b_idx, c_idx, K_idx, global_map, _ = bm.block_indices_for_segments(
        0, 0, segments.to(bm.device))
    return global_map

# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_segments",[1,2])
@pytest.mark.parametrize("O",[1])           # P_Time_Model is single-output
@pytest.mark.parametrize("Nx",[2,3])
def test_jvp_autograd_contract(num_segments, O, Nx):
    torch.manual_seed(SEED); B = 1
    bm, seg = _mk_model(Nx, O, num_segments)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, num_segments)

    # random direction in the public JVP API layout (OSTP, segments-first)
    v_ostp_flat = torch.randn(Ptot, dtype=x.dtype)
    v_api = v_ostp_flat.view(S_c * Pseg)     # O == 1

    # Analytic JVP
    Jv = bm.analytic_jvp_from_cache(cache, v_api, out_dim=None)   # (B,1) or (B,)
    if Jv.dim() == 1: Jv = Jv.unsqueeze(-1)

    A = torch.randn_like(Jv).detach()
    lhs = (A * Jv).sum()

    # Autograd reference row r = ∂(A·f)/∂θ in flat Parameter order
    x_req = x.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    f = bm(x_req, t_req)
    if f.dim() == 1: f = f.unsqueeze(-1)
    s = (A * f).sum()
    ps = list(bm.parameters())
    g_ref = torch.autograd.grad(s, ps, allow_unused=True)
    g_param = _flatten_params(ps, g_ref)

    # Reindex to the public OSTP order
    idx = _ostp_indices_into_param_flat(bm, seg)
    g_ref_ostp = g_param[idx]

    rhs = (g_ref_ostp * v_ostp_flat).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), f"|lhs-rhs|={(lhs-rhs).abs().item()}"

# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_segments",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
def test_jvp_vjp_adjoint(num_segments, O, Nx):
    torch.manual_seed(SEED + 1); B = 1
    bm, seg = _mk_model(Nx, O, num_segments)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    assert (O_c, Nx_c, S_c) == (O, Nx, num_segments)

    v_ostp_flat = torch.randn(Ptot, dtype=x.dtype)
    v_api = v_ostp_flat.view(S_c * Pseg)     # O == 1

    Jv = bm.analytic_jvp_from_cache(cache, v_api, out_dim=None)   # (B,1)/(B,)
    if Jv.dim() == 1: Jv = Jv.unsqueeze(-1)
    A = torch.randn_like(Jv).detach()

    g = bm.analytic_vjp_from_cache(cache, A, out_dim=None)        # (1, S*Pseg) for O==1
    lhs = (A * Jv).sum()
    rhs = (g.reshape(-1) * v_ostp_flat).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), f"|lhs-rhs|={(lhs-rhs).abs().item()}"

# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_segments",[1,2])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2,3])
def test_jvp_single_output_path(num_segments, O, Nx):
    # Mirrors the 'single output' path test: out_dim argument exists but P_Time_Model is O==1.
    torch.manual_seed(SEED + 2); B = 1
    bm, seg = _mk_model(Nx, O, num_segments)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    _, _, S, Pseg, _ = _geom_from_cache(cache)

    v_o = torch.randn(S * Pseg, dtype=x.dtype)
    Jv_o = bm.analytic_jvp_from_cache(cache, v_o, out_dim=0)      # (B,) for O==1
    if Jv_o.dim() == 0: Jv_o = Jv_o.unsqueeze(0)
    A = torch.randn_like(Jv_o).detach()

    lhs = (A * Jv_o).sum()
    A_full = A.view(-1, 1)                                        # (B,1)
    g_all = bm.analytic_vjp_from_cache(cache, A_full, out_dim=None)  # (1, S*Pseg)
    rhs = (g_all[0] * v_o).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0)

# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_segments",[1])
@pytest.mark.parametrize("O",[1])
@pytest.mark.parametrize("Nx",[2])
def test_jvp_diagnostic_ordering(num_segments, O, Nx, capfd):
    """Diagnostic print: compare ⟨A, J v⟩ vs two equivalent contractions built via
       (i) analytic VJP in OSTP layout and (ii) autograd gradients in param layout
       after reindexing through bm.block_indices_for_segments()."""
    torch.manual_seed(SEED + 123); B = 1
    bm, seg = _mk_model(Nx, O, num_segments)
    x = torch.randn(B, Nx)
    t = torch.randn(B)
    cache = _build_bm_cache(bm, x, t, seg)

    O_c, Nx_c, S_c, Pseg, Ptot = _geom_from_cache(cache)
    v_ostp = torch.randn(Ptot, dtype=x.dtype)
    v_api = v_ostp.view(S_c * Pseg)                               # O==1

    Jv = bm.analytic_jvp_from_cache(cache, v_api, out_dim=None)
    if Jv.dim() == 1: Jv = Jv.unsqueeze(-1)
    A = torch.randn_like(Jv).detach()
    lhs = (A * Jv).sum()

    # 1) Pure analytic VJP in OSTP
    g_ostp = bm.analytic_vjp_from_cache(cache, A, out_dim=None).reshape(-1)
    rhs_ostp = (g_ostp * v_ostp).sum()

    # 2) Autograd in param layout, but contract with v mapped into param order
    ps = list(bm.parameters())
    t_sum = (A * bm(x, t)).sum()
    grads = torch.autograd.grad(t_sum, ps, allow_unused=True)
    g_param = _flatten_params(ps, grads)
    idx = _ostp_indices_into_param_flat(bm, seg)
    v_param = torch.zeros_like(g_param); v_param[idx] = v_ostp
    rhs_param = (g_param * v_param).sum()

    print(f"diagnostic: {float(lhs)}, {float(rhs_ostp)}, {float(rhs_param)}")
    captured = capfd.readouterr()
    print(captured.out, end='')   # visible with -s; no assertion here
