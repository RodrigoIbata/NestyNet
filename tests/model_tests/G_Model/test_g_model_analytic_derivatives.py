# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_g_model_analytic_derivatives.py
#
# Pytest port of the "analytic_model_derivatives_test.py" harness,
# specialized to G_Model and faithful to the harness's checks:
#  - grad / grad_grad vs autograd (input derivatives)
#  - cached operator calls: shape, finiteness, and "not all zeros"
#  - out_dim variants where supported
#
from typing import List

import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

# -------------------------- Config (matches harness defaults) -------------------
SEED        = 42
DTYPE       = torch.float64
DEVICE      = torch.device("cpu")
SEGMENTS    = 8
BATCH_SIZE  = 32
NX          = 3
NOUT        = 2
TOL         = 1e-6

# ------------------------------- Fixtures --------------------------------------

@pytest.fixture(scope="session", autouse=True)
def _seed_and_dtype():
    torch.manual_seed(SEED)
    torch.set_default_dtype(DTYPE)

@pytest.fixture(scope="function")
def model_and_data():
    net = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=NOUT,
        Nx_size=NX,
        num_segments=SEGMENTS,
        model_scale=0.1,
        dtype=DTYPE,
        device=DEVICE,
    )
    bm = net.base_model
    x = torch.randn(BATCH_SIZE, NX, dtype=DTYPE, device=DEVICE, requires_grad=True)
    y = torch.randn(BATCH_SIZE, NOUT, dtype=DTYPE, device=DEVICE)
    return bm, x, y

# ------------------------------- Helpers ---------------------------------------

def _autograd_grad(outputs: torch.Tensor, inputs: torch.Tensor, create_graph=False) -> torch.Tensor:
    if outputs.dim() == 1:
        outputs = outputs.unsqueeze(-1)
    B, O = outputs.shape
    grads = []
    for o in range(O):
        g, = torch.autograd.grad(outputs[:, o].sum(), inputs,
                                 create_graph=create_graph, retain_graph=True)
        grads.append(g)
    return torch.stack(grads, dim=1)  # [B, O, Nx]

def _autograd_hessian(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    if outputs.dim() == 1:
        outputs = outputs.unsqueeze(-1)
    B, O = outputs.shape
    Nx = inputs.shape[1]
    G = _autograd_grad(outputs, inputs, create_graph=True)
    H = torch.empty(B, O, Nx, Nx, dtype=inputs.dtype, device=inputs.device)
    for o in range(O):
        for i in range(Nx):
            gi, = torch.autograd.grad(G[:, o, i].sum(), inputs, retain_graph=True, allow_unused=True)
            if gi is None: gi = torch.zeros_like(inputs)
            H[:, o, i] = gi
    H = 0.5 * (H + H.transpose(-1, -2))
    return H

def _call_cached_method(bm, method, method_name, cache, out_dim):
    # This mirrors the harness' branching logic.
    if 'jvp' in method_name:
        S    = cache['S']
        Pseg = cache['Pseg']
        O    = cache['O']
        if out_dim is not None:
            v = torch.randn(S * Pseg, dtype=DTYPE, device=DEVICE)
        else:
            v = torch.randn(O, S * Pseg, dtype=DTYPE, device=DEVICE)
        return method(cache, v, out_dim=out_dim)

    elif 'vjp' in method_name:
        B = cache['x'].shape[0]
        O = cache['O']
        Nx   = cache['x'].shape[1]
        if 'trace' in method_name:
            v = torch.randn(B, dtype=DTYPE, device=DEVICE) if out_dim is not None \
                else torch.randn(B, O, dtype=DTYPE, device=DEVICE)
        elif 'grad_grad' in method_name:
            v = torch.randn(B, Nx, Nx, dtype=DTYPE, device=DEVICE) if out_dim is not None \
                else torch.randn(B, O, Nx, Nx, dtype=DTYPE, device=DEVICE)
        elif 'grad_' in method_name:
            v = torch.randn(B, Nx, dtype=DTYPE, device=DEVICE) if out_dim is not None \
                else torch.randn(B, O, Nx, dtype=DTYPE, device=DEVICE)
        else:
            v = torch.randn(B, dtype=DTYPE, device=DEVICE) if out_dim is not None \
                else torch.randn(B, O, dtype=DTYPE, device=DEVICE)
        return method(cache, v, out_dim=out_dim)

    else:
        return method(cache, out_dim=out_dim)

def _validate_out_dim_shape(result: torch.Tensor, method_name: str, cache: dict, out_dim) -> bool:
    O    = cache['O']
    S    = cache['S']
    Pseg = cache['Pseg']
    B    = cache['x'].shape[0]
    Nx   = cache['x'].shape[1]

    if out_dim is not None:
        if 'jvp' in method_name:
            if 'trace' in method_name: exp = (B,)
            elif 'grad_grad' in method_name: exp = (B, Nx, Nx)
            elif 'grad_' in method_name: exp = (B, Nx)
            else: exp = (B,)
        elif 'vjp' in method_name:
            exp = (1, S * Pseg)
        elif 'Hessian' in method_name:
            exp = (1, S * Pseg) if 'diag' in method_name else (1, S * Pseg, S * Pseg)
        elif 'trace' in method_name:
            exp = (B,)
        else:
            return True
    else:
        if 'jvp' in method_name:
            if 'trace' in method_name: exp = (B, O)
            elif 'grad_grad' in method_name: exp = (B, O, Nx, Nx)
            elif 'grad_' in method_name: exp = (B, O, Nx)
            else: exp = (B, O)
        elif 'vjp' in method_name:
            exp = (O, S * Pseg)
        elif 'Hessian' in method_name:
            exp = (O, S * Pseg) if 'diag' in method_name else (O, S * Pseg, S * Pseg)
        elif 'trace' in method_name:
            exp = (B, O)
        else:
            return True

    return result.shape == exp

def _test_cached_method_with_out_dim(bm, method_name: str, cache: dict):
    method = getattr(bm, method_name)
    out_dims = [None, 1] if cache['O'] > 1 else [None]
    for out_dim in out_dims:
        res = _call_cached_method(bm, method, method_name, cache, out_dim)
        assert res is not None, f"{method_name} returned None"
        assert torch.isfinite(res).all(), f"{method_name} produced NaN/inf"
        # Avoid trivial all-zero returns
        assert not torch.allclose(res, torch.zeros_like(res)), f"{method_name} returned all zeros"
        assert _validate_out_dim_shape(res, method_name, cache, out_dim), \
            f"{method_name} unexpected shape {tuple(res.shape)} for out_dim={out_dim}"

# ------------------------------- Tests -----------------------------------------

def test_basic_derivatives_grad_and_hessian(model_and_data):
    bm, x, _ = model_and_data
    out = bm(x)                                 # [B,O] or [B]
    g_an = bm.grad(x)                           # [B,O,Nx]
    g_ag = _autograd_grad(out, x, create_graph=False)
    assert g_an.shape == g_ag.shape
    assert torch.allclose(g_an, g_ag, atol=TOL), f"grad max|Δ|={(g_an-g_ag).abs().max().item():.2e}"

    H_an = bm.grad_grad(x)                      # [B,O,Nx,Nx]
    H_ag = _autograd_hessian(out, x)
    assert H_an.shape == H_ag.shape
    # A tad looser than TOL for 2nd order — matches harness
    assert torch.allclose(H_an, H_ag, atol=TOL), f"hessian max|Δ|={(H_an-H_ag).abs().max().item():.2e}"

def test_parameter_jacobians_and_cached_calls(model_and_data):
    bm, x, y = model_and_data

    # Use a subset of segments (like the harness) for cached tests
    segments = torch.arange(min(4, SEGMENTS))
    cache = None
    assert hasattr(bm, "build_cache"), "build_cache not implemented"
    cache = bm.build_cache((x, y), segments)

    # 1) cached jacobian (API shape) – existence/shape/finite
    if hasattr(bm, "analytic_jacobian_from_cache"):
        Jc = bm.analytic_jacobian_from_cache(cache)
        assert torch.isfinite(Jc).all()
        assert Jc.shape[-1] == cache["S"] * cache["Pseg"]

    # 2) explicit jacobians – existence/shape/finite
    if hasattr(bm, "analytic_jacobian"):
        Je = bm.analytic_jacobian(x, segments)
        assert torch.isfinite(Je).all()
        assert Je.shape[0] == x.shape[0] and Je.shape[1] == NOUT

        # Optional cross-check: for G_Model these two are designed to agree
        if 'Jc' in locals():
            assert Je.shape == Jc.shape
            assert torch.allclose(Je, Jc, atol=1e-10)

    if hasattr(bm, "grad_analytic_jacobian"):
        GJ = bm.grad_analytic_jacobian(x, segments)
        assert torch.isfinite(GJ).all()
        assert GJ.shape[0] == x.shape[0] and GJ.shape[1] == NOUT and GJ.shape[2] == NX

def test_cached_operator_family(model_and_data):
    bm, x, y = model_and_data
    segments = torch.arange(min(4, SEGMENTS))

    cache = bm.build_cache((x, y), segments)

    # The same set as the harness (method presence varies by model)
    cached_methods: List[str] = [
        # Basic derivatives and jacobians
        'analytic_jvp_from_cache',
        'analytic_vjp_from_cache',
        'analytic_Hessian_from_cache',
        'analytic_Hessian_diag_from_cache',

        # First-order parameter derivatives
        'grad_analytic_jvp_from_cache',
        'grad_analytic_vjp_from_cache',
        'grad_analytic_Hessian_from_cache',
        'grad_analytic_Hessian_diag_from_cache',

        # Second-order input derivatives
        'grad_grad_analytic_jvp_from_cache',
        'grad_grad_analytic_vjp_from_cache',
        'grad_grad_analytic_Hessian_from_cache',
        'grad_grad_analytic_Hessian_diag_from_cache',

        # Trace operations
        'grad_grad_trace_from_cache',
        'grad_grad_trace_analytic_jvp_from_cache',
        'grad_grad_trace_analytic_vjp_from_cache',
        'grad_grad_trace_analytic_Hessian_from_cache',
        'grad_grad_trace_analytic_Hessian_diag_from_cache',
    ]

    for name in cached_methods:
        if hasattr(bm, name):
            _test_cached_method_with_out_dim(bm, name, cache)
        else:
            pytest.skip(f"{name} not implemented for G_Model")

def test_trace_cached_shapes_and_outdim_variants(model_and_data):
    bm, x, y = model_and_data
    if not hasattr(bm, "grad_grad_trace_from_cache"):
        pytest.skip("grad_grad_trace_from_cache not implemented")

    segments = torch.arange(min(4, SEGMENTS))
    cache = bm.build_cache((x, y), segments)

    # out_dim=None → shape (B,O)
    tr_all = bm.grad_grad_trace_from_cache(cache)
    if tr_all.dim() == 1: tr_all = tr_all.unsqueeze(-1)
    assert torch.isfinite(tr_all).all()
    assert tr_all.shape == (x.shape[0], NOUT)

    # out_dim=1 path (only if O>1) → shape (B,)
    if cache["O"] > 1:
        tr_one = bm.grad_grad_trace_from_cache(cache, out_dim=1)
        assert torch.isfinite(tr_one).all()
        assert tr_one.shape == (x.shape[0],)
