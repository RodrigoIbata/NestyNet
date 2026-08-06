# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# Small, time-focused derivative tests for P_Time_Model:
#  - tgrad (∂f/∂t) vs autograd and finite differences
#  - basic cached calls for the time-derivative JVP/VJP (shape/finite/not-all-zero)

import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED        = 1234
DTYPE       = torch.float64
DEVICE      = torch.device("cpu")
TIME_BASIS  = 2
TOL_AG      = 1e-6      # autograd vs analytic tolerance
TOL_FD      = 1e-5      # finite-difference tolerance

def _mk_model(Nx=2, O=1, S=2):
    bm = P_Time_Model(
        Nout_size=O,
        Nx_size=Nx,
        num_segments=S,
        model_scale=0.5,
        dtype=DTYPE,
        device=DEVICE,
        seg_width=Nx,              # square triangular K
        time_basis_dim=TIME_BASIS,
        t_center=0.0,
        t_scale=1.0,
    )
    seg = torch.arange(bm.num_segments)
    return bm, seg

def _build_cache(bm, x, t, segments):
    with torch.no_grad():
        y = bm(x, t)                    # dummy y to satisfy build_cache signature
    return bm.build_cache((x, t, y), segments)

def _autograd_dfdt(bm, x, t, *, create_graph=False):
    f = bm(x, t)                         # (B,1)
    dfdt, = torch.autograd.grad(
        f.sum(), t, create_graph=create_graph, retain_graph=True
    )
    return dfdt.view(-1, 1)              # (B,1)

@pytest.mark.parametrize("S",[1,2])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[1,3])
def test_tgrad_matches_autograd_small(Nx, S, B):
    torch.manual_seed(SEED)
    bm, seg = _mk_model(Nx=Nx, O=1, S=S)
    x = torch.randn(B, Nx, dtype=DTYPE, device=DEVICE)
    t = torch.randn(B, dtype=DTYPE, device=DEVICE, requires_grad=True)

    tg_an = bm.tgrad(x, t)               # (B,1)
    tg_ag = _autograd_dfdt(bm, x, t)     # (B,1)

    assert tg_an.shape == tg_ag.shape
    assert torch.isfinite(tg_an).all() and torch.isfinite(tg_ag).all()
    err = (tg_an - tg_ag).abs().max().item()
    assert torch.allclose(tg_an, tg_ag, atol=TOL_AG), f"tgrad max|Δ|={err:.2e}"

@pytest.mark.parametrize("S",[2])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[3])
def test_tgrad_finite_difference_sanity(Nx, S, B):
    torch.manual_seed(SEED + 1)
    bm, seg = _mk_model(Nx=Nx, O=1, S=S)
    x = torch.randn(B, Nx, dtype=DTYPE, device=DEVICE)
    t = torch.randn(B, dtype=DTYPE, device=DEVICE)

    eps = 1e-6
    f_p = bm(x, t + eps)    # (B,1)
    f_m = bm(x, t - eps)    # (B,1)
    tg_fd = (f_p - f_m) / (2.0 * eps)     # (B,1)

    tg_an = bm.tgrad(x, t)                 # (B,1)

    assert torch.isfinite(tg_fd).all() and torch.isfinite(tg_an).all()
    err = (tg_an - tg_fd).abs().max().item()
    assert torch.allclose(tg_an, tg_fd, atol=TOL_FD), f"FD max|Δ|={err:.2e}"

@pytest.mark.parametrize("S",[2])
@pytest.mark.parametrize("Nx",[2])
@pytest.mark.parametrize("B",[3])
def test_tgrad_cached_ops_shapes_and_finiteness(Nx, S, B):
    torch.manual_seed(SEED + 2)
    bm, seg = _mk_model(Nx=Nx, O=1, S=S)
    x = torch.randn(B, Nx, dtype=DTYPE, device=DEVICE)
    t = torch.randn(B, dtype=DTYPE, device=DEVICE)
    cache = _build_cache(bm, x, t, seg)

    # JVP: v in parameter-space → (B,1)
    S_cache, Pseg = cache["S"], cache["Pseg"]
    v = torch.randn(S_cache * Pseg, dtype=DTYPE, device=DEVICE)
    Jv = bm.tgrad_analytic_jvp_from_cache(cache, v)
    assert Jv.shape == (B, 1)
    assert torch.isfinite(Jv).all()
    assert not torch.allclose(Jv, torch.zeros_like(Jv))

    # VJP: w in output-space → (1, S*Pseg)
    w = torch.randn(B, dtype=DTYPE, device=DEVICE)
    JTw = bm.tgrad_analytic_vjp_from_cache(cache, w)
    assert JTw.shape == (1, S_cache * Pseg)
    assert torch.isfinite(JTw).all()
    assert not torch.allclose(JTw, torch.zeros_like(JTw))

