# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Errors-in-variables (x-uncertainty) adaptor.

The adaptor reweights the residual by the effective covariance
    Sigma_eff = Sigma_y + J_x Sigma_x J_x^T ,
which is *exactly* the Schur elimination of the per-point latent input error
delta_x.  These tests verify (i) the effective-sigma formula, (ii) machine-precision
equivalence to the dense [h; delta_x] block system, (iii) delta_x recovery, and
(iv) end-to-end integration through the LM optimizer.
"""
import torch

import nestynet
from nestynet.adaptors import ErrorsInVariablesAdaptor, SegmentedAdaptor
from nestynet.default_setup import initialize_environment

torch.set_default_dtype(torch.float64)
RT = torch.float64
DEV = torch.device("cpu")


def _setup(seed=0, B=7, Nx=2, seg=5, perturb=True):
    initialize_environment(seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, Nx, generator=g, dtype=RT)
    y = torch.randn(B, 1, generator=g, dtype=RT)
    m = nestynet.nets.NestyNet_Model("G_Model", 1, Nx, seg, 0.1, RT, DEV).to(DEV).to(RT)
    if perturb:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.2 * torch.randn_like(p))
    base = SegmentedAdaptor(m, segments=torch.arange(seg))
    sy = 0.05 + 0.2 * torch.rand(B, 1, generator=g, dtype=RT)
    sx = 0.1 + 0.3 * torch.rand(Nx, generator=g, dtype=RT)
    return m, base, x, y, sy, sx


def test_effective_sigma_formula():
    """seff^2 == sigma_y^2 + J_x Sigma_x J_x^T for scalar/per-dim/per-point/full."""
    m, base, x, y, sy, sx = _setup()
    B, Nx = x.shape
    Jx = base.grad(base.build_cache((x, y, sy))).squeeze(1)          # [B, Nx]

    # per-dim sigma_x
    c = ErrorsInVariablesAdaptor(base, sigma_x=sx).build_cache((x, y, sy))
    q = (Jx ** 2 * sx ** 2).sum(1, keepdim=True)
    assert torch.allclose(c["eiv_seff"] ** 2, sy ** 2 + q, atol=1e-12)

    # scalar sigma_x
    c = ErrorsInVariablesAdaptor(base, sigma_x=0.2).build_cache((x, y, sy))
    q = (Jx ** 2 * 0.2 ** 2).sum(1, keepdim=True)
    assert torch.allclose(c["eiv_seff"] ** 2, sy ** 2 + q, atol=1e-12)

    # per-point [B, Nx] sigma_x
    g = torch.Generator().manual_seed(1)
    sxp = 0.1 + 0.3 * torch.rand(B, Nx, generator=g, dtype=RT)
    c = ErrorsInVariablesAdaptor(base, sigma_x=sxp).build_cache((x, y, sy))
    q = (Jx ** 2 * sxp ** 2).sum(1, keepdim=True)
    assert torch.allclose(c["eiv_seff"] ** 2, sy ** 2 + q, atol=1e-12)

    # full per-point covariance [B, Nx, Nx]
    L = 0.2 * torch.randn(B, Nx, Nx, generator=g, dtype=RT)
    Sx = L @ L.transpose(1, 2) + 0.05 * torch.eye(Nx)
    c = ErrorsInVariablesAdaptor(base, x_cov=Sx).build_cache((x, y, sy))
    q = torch.einsum("bi,bij,bj->b", Jx, Sx, Jx).reshape(-1, 1)
    assert torch.allclose(c["eiv_seff"] ** 2, sy ** 2 + q, atol=1e-12)


def test_schur_equivalence_machine_precision():
    """Adaptor weight == dense [h; delta_x] block system with delta_x eliminated."""
    m, base, x, y, sy, sx = _setup(seed=3)
    B, Nx = x.shape
    P = sum(p.numel() for p in m.parameters())
    cache = base.build_cache((x, y, sy))
    r0 = (y - cache["f"]).reshape(B)
    Jth = (-base.jacobian(cache)).reshape(B, P)         # df/dtheta
    Jx = base.grad(cache).reshape(B, Nx)               # df/dx
    syv, Sx = sy.reshape(B), sx ** 2

    # effective-covariance system implied by the adaptor's weight
    W_ad = ErrorsInVariablesAdaptor(base, sigma_x=sx).build_cache((x, y, sy))["sample_weights"].reshape(B)
    A_ad = torch.einsum("bp,b,bq->pq", Jth, W_ad, Jth)
    b_ad = torch.einsum("bp,b,b->p", Jth, W_ad, r0)

    # dense [h; delta_x_1..delta_x_B] normal system, Schur-eliminate delta_x
    n_dx = B * Nx
    A = torch.zeros(P + n_dx, P + n_dx, dtype=RT)
    b = torch.zeros(P + n_dx, dtype=RT)
    for i in range(B):
        wy = 1.0 / (syv[i] ** 2)
        di = slice(P + i * Nx, P + (i + 1) * Nx)
        A[:P, :P] += wy * torch.outer(Jth[i], Jth[i])
        A[:P, di] += wy * torch.outer(Jth[i], Jx[i])
        A[di, :P] += wy * torch.outer(Jx[i], Jth[i])
        A[di, di] += wy * torch.outer(Jx[i], Jx[i]) + torch.diag(1.0 / Sx)
        b[:P] += wy * Jth[i] * r0[i]
        b[di] += wy * Jx[i] * r0[i]
    Add_inv = torch.linalg.inv(A[P:, P:])
    A_schur = A[:P, :P] - A[:P, P:] @ Add_inv @ A[P:, :P]
    b_schur = b[:P] - A[:P, P:] @ Add_inv @ b[P:]

    assert torch.allclose(A_ad, A_schur, rtol=1e-9, atol=1e-9)
    assert torch.allclose(b_ad, b_schur, rtol=1e-9, atol=1e-9)


def test_recover_delta_x():
    """recover_delta_x(cache, h*) matches the joint block-system delta_x*."""
    m, base, x, y, sy, sx = _setup(seed=5)
    B, Nx = x.shape
    P = sum(p.numel() for p in m.parameters())
    eiv = ErrorsInVariablesAdaptor(base, sigma_x=sx)
    cache = eiv.build_cache((x, y, sy))
    r0 = (y - cache["f"]).reshape(B)
    Jth = (-base.jacobian(cache)).reshape(B, P)
    Jx = base.grad(cache).reshape(B, Nx)
    syv, Sx = sy.reshape(B), sx ** 2

    n_dx = B * Nx
    A = torch.zeros(P + n_dx, P + n_dx, dtype=RT)
    b = torch.zeros(P + n_dx, dtype=RT)
    for i in range(B):
        wy = 1.0 / (syv[i] ** 2)
        di = slice(P + i * Nx, P + (i + 1) * Nx)
        A[:P, :P] += wy * torch.outer(Jth[i], Jth[i])
        A[:P, di] += wy * torch.outer(Jth[i], Jx[i])
        A[di, :P] += wy * torch.outer(Jx[i], Jth[i])
        A[di, di] += wy * torch.outer(Jx[i], Jx[i]) + torch.diag(1.0 / Sx)
        b[:P] += wy * Jth[i] * r0[i]
        b[di] += wy * Jx[i] * r0[i]
    z = torch.linalg.solve(A, b)
    h_star = z[:P]
    dx_star = z[P:].reshape(B, Nx)

    dx_rec = eiv.recover_delta_x(cache, h_star)
    assert torch.allclose(dx_rec, dx_star, rtol=1e-8, atol=1e-8)


def _fit(provider, model, batch, epochs=40):
    rm = lambda _: nestynet.optimizer.ResidualsModule(providers=[provider],
                                                      dataloader=[batch], device=DEV)
    cfg = nestynet.optimizer.LMConfig(verbose=False, iter_info=10 ** 9, chisq_tol=1e-14,
                                      LM_strategy="direct_solve", spla_enable=False)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(list(model.parameters()), [rm], cfg=cfg)
    val = None
    for _ in range(epochs):
        val, _ = opt.step()
        if opt.state.get("halt"):
            break
    return val


def test_reduces_to_base_when_sigma_x_zero():
    """EiV with sigma_x=0 must fit identically to the plain y-only base provider."""
    def make():
        initialize_environment(11)
        g = torch.Generator().manual_seed(11)
        x = torch.randn(200, 2, generator=g, dtype=RT)
        y = torch.sin(x[:, :1]) + 0.3 * x[:, 1:2]
        sy = torch.full((200, 1), 0.1, dtype=RT)
        m = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 8, 0.1, RT, DEV).to(DEV).to(RT)
        return m, SegmentedAdaptor(m, segments=torch.arange(8)), (x, y, sy)

    m1, base1, batch = make()
    v_base = _fit(base1, m1, batch)
    m2, base2, batch = make()
    v_eiv0 = _fit(ErrorsInVariablesAdaptor(base2, sigma_x=0.0), m2, batch)
    p1 = torch.cat([p.reshape(-1) for p in m1.parameters()])
    p2 = torch.cat([p.reshape(-1) for p in m2.parameters()])
    assert torch.allclose(p1, p2, rtol=1e-10, atol=1e-10)
    assert abs(v_base - v_eiv0) < 1e-10 * (abs(v_base) + 1e-30) + 1e-14


def test_end_to_end_runs_and_reweights():
    """EiV with sigma_x>0 integrates through the optimizer and inflates the weight."""
    initialize_environment(12)
    g = torch.Generator().manual_seed(12)
    x = torch.randn(200, 1, generator=g, dtype=RT)
    y = torch.tanh(2 * x)
    sy = torch.full((200, 1), 0.05, dtype=RT)
    m = nestynet.nets.NestyNet_Model("G_Model", 1, 1, 8, 0.1, RT, DEV).to(DEV).to(RT)
    base = SegmentedAdaptor(m, segments=torch.arange(8))
    eiv = ErrorsInVariablesAdaptor(base, sigma_x=0.2)
    val = _fit(eiv, m, (x, y, sy), epochs=60)
    assert torch.isfinite(torch.as_tensor(val))
    # effective sigma is strictly inflated where the slope is nonzero
    cache = eiv.build_cache((x, y, sy))
    assert (cache["eiv_seff"] >= sy - 1e-12).all()
    assert (cache["eiv_seff"] > sy + 1e-9).any()
