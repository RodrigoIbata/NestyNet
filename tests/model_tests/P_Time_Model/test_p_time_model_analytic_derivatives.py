# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/test_p_time_model_analytic_derivatives.py
#
# Pytest port of the analytic derivatives test harness,
# specialized to P_Time_Model (single-output time-dependent PDF). It performs:
#  - grad / grad_grad vs autograd (input derivatives)
#  - cached operator calls: shape, finiteness, and "not all zeros"
#  - out_dim variants where supported (O==1 → only out_dim=None)
#  - extensive testing of all cached derivative operators
#
from typing import List

import pytest
import torch

torch.set_default_dtype(torch.float64)

# -------------------------- Config (matches harness defaults) -------------------
SEED        = 42
DTYPE       = torch.float64
DEVICE      = torch.device("cpu")
SEGMENTS    = 8
BATCH_SIZE  = 32
NX          = 3
NOUT        = 1           # P_Time_Model is scalar-output
TIME_BASIS  = 2           # Time basis dimension
TOL         = 1e-6

# ------------------------------- Fixtures --------------------------------------

@pytest.fixture(scope="session", autouse=True)
def _seed_and_dtype():
    torch.manual_seed(SEED)
    torch.set_default_dtype(DTYPE)

@pytest.fixture(scope="function")
def model_and_data():
    # Instantiate P_Time_Model directly with its specific parameters
    from nestynet.nets.p_time_model import P_Time_Model
    bm = P_Time_Model(
        Nout_size=NOUT,
        Nx_size=NX,
        num_segments=SEGMENTS,
        model_scale=0.1,
        dtype=DTYPE,
        device=DEVICE,
        seg_width=NX,
        time_basis_dim=TIME_BASIS,
        t_center=0.0,
        t_scale=1.0,
    )
    x = torch.randn(BATCH_SIZE, NX, dtype=DTYPE, device=DEVICE, requires_grad=True)
    t = torch.randn(BATCH_SIZE, dtype=DTYPE, device=DEVICE, requires_grad=True)
    y = torch.randn(BATCH_SIZE, NOUT, dtype=DTYPE, device=DEVICE)
    return bm, x, t, y

# ------------------------------- Helpers ---------------------------------------

def _autograd_grad(outputs: torch.Tensor, inputs: torch.Tensor, create_graph=False) -> torch.Tensor:
    """Compute gradient of outputs w.r.t. inputs using autograd."""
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
    """Compute Hessian of outputs w.r.t. inputs using autograd."""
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
    """Call cached method with appropriate random vectors based on method signature."""
    if 'jvp' in method_name:
        S    = cache['S']
        Pseg = cache['Pseg']
        O    = cache['O']
        if out_dim is not None:
            v = torch.randn(S * Pseg, dtype=DTYPE, device=DEVICE)
        else:
            v = torch.randn(O, S * Pseg, dtype=DTYPE, device=DEVICE)  # O==1 → (1, S*Pseg)
        return method(cache, v, out_dim=out_dim)

    elif 'vjp' in method_name:
        B = cache['x'].shape[0]
        O = cache['O']
        Nx = cache['x'].shape[1]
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
    """Validate the shape of cached method outputs."""
    O    = cache['O']  # = 1
    S    = cache['S']
    Pseg = cache['Pseg']
    B    = cache['x'].shape[0]
    Nx   = cache['x'].shape[1]

    if out_dim is not None:
        # Not expected for O==1, but keep logic for completeness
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
    """Test a cached method with proper shape validation and sanity checks."""
    method = getattr(bm, method_name)
    # For P_Time_Model (O==1) we only exercise out_dim=None
    for out_dim in [None]:
        res = _call_cached_method(bm, method, method_name, cache, out_dim)
        assert res is not None, f"{method_name} returned None"
        assert torch.isfinite(res).all(), f"{method_name} produced NaN/inf"
        assert not torch.allclose(res, torch.zeros_like(res)), f"{method_name} returned all zeros"
        assert _validate_out_dim_shape(res, method_name, cache, out_dim), \
            f"{method_name} unexpected shape {tuple(res.shape)} for out_dim={out_dim}"

# ------------------------------- Tests -----------------------------------------

def test_basic_derivatives_grad_and_hessian(model_and_data):
    """Test basic spatial derivatives (grad, grad_grad) against autograd."""
    bm, x, t, _ = model_and_data
    out = bm(x, t)                              # [B,1] or [B]
    g_an = bm.grad(x, t).squeeze(1)             # [B,Nx]   (P_Time_Model returns [B,1,Nx])
    g_ag = _autograd_grad(out, x, create_graph=False).squeeze(1)  # [B,Nx]
    assert g_an.shape == g_ag.shape
    assert torch.allclose(g_an, g_ag, atol=TOL), f"grad max|Δ|={(g_an-g_ag).abs().max().item():.2e}"

    H_an = bm.grad_grad(x, t).squeeze(1)        # [B,Nx,Nx]
    H_ag = _autograd_hessian(out, x).squeeze(1) # [B,Nx,Nx]
    assert H_an.shape == H_ag.shape
    assert torch.allclose(H_an, H_ag, atol=TOL), f"hessian max|Δ|={(H_an-H_ag).abs().max().item():.2e}"

def test_time_gradient(model_and_data):
    """Test time derivative (tgrad) against autograd."""
    bm, x, t, _ = model_and_data
    out = bm(x, t)                              # [B,1] or [B]

    if hasattr(bm, 'tgrad'):
        tg_an = bm.tgrad(x, t).squeeze(1)       # [B]
        tg_ag = _autograd_grad(out, t, create_graph=False).squeeze(1)  # [B]
        assert tg_an.shape == tg_ag.shape
        assert torch.allclose(tg_an, tg_ag, atol=TOL), f"tgrad max|Δ|={(tg_an-tg_ag).abs().max().item():.2e}"

def test_parameter_jacobians_and_cached_calls(model_and_data):
    """Test parameter Jacobians and basic cached calls."""
    bm, x, t, y = model_and_data

    # P_Time_Model requires all segments active for proper normalization
    segments = torch.arange(SEGMENTS)
    assert hasattr(bm, "build_cache"), "build_cache not implemented for P_Time_Model"
    cache = bm.build_cache((x, t, y), segments)

    # Cached Jacobian (if implemented); for O==1 → [B, 1, S*Pseg]
    if hasattr(bm, "analytic_jacobian_from_cache"):
        Jc = bm.analytic_jacobian_from_cache(cache)
        assert torch.isfinite(Jc).all()
        assert Jc.shape == (x.shape[0], 1, cache["S"] * cache["Pseg"])

    # Explicit Jacobian: P_Time_Model.analytic_jacobian asserts O==1
    if hasattr(bm, "analytic_jacobian"):
        Je = bm.analytic_jacobian(x, t, segments)
        assert torch.isfinite(Je).all()
        assert Je.shape == (x.shape[0], 1, cache["S"] * cache["Pseg"])
        if 'Jc' in locals():
            assert torch.allclose(Je, Jc, atol=1e-10)

    # Gradient Jacobian: expected [B, 1, Nx, S*Pseg]
    if hasattr(bm, "grad_analytic_jacobian"):
        GJ = bm.grad_analytic_jacobian(x, t, segments)
        assert torch.isfinite(GJ).all()
        assert GJ.shape == (x.shape[0], 1, x.shape[1], cache["S"] * cache["Pseg"])

def test_cached_operator_family(model_and_data):
    """Test the full family of cached derivative operators."""
    bm, x, t, y = model_and_data
    # P_Time_Model requires all segments active for proper normalization
    segments = torch.arange(SEGMENTS)
    cache = bm.build_cache((x, t, y), segments)

    # P_Time_Model implements extensive cached methods
    cached_methods: List[str] = [
        # Basic parameter derivatives
        'analytic_jvp_from_cache',
        'analytic_vjp_from_cache',
        'analytic_Hessian_from_cache',
        'analytic_Hessian_diag_from_cache',
        # Spatial gradient parameter derivatives
        'grad_analytic_jvp_from_cache',
        'grad_analytic_vjp_from_cache',
        'grad_analytic_Hessian_from_cache',
        'grad_analytic_Hessian_diag_from_cache',
        # Spatial Hessian parameter derivatives
        'grad_grad_analytic_jvp_from_cache',
        'grad_grad_analytic_vjp_from_cache',
        'grad_grad_analytic_Hessian_from_cache',
        'grad_grad_analytic_Hessian_diag_from_cache',
        # Laplacian (trace of Hessian) and its parameter derivatives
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
            pytest.skip(f"{name} not implemented for P_Time_Model")

def test_build_cache_structure(model_and_data):
    """Test that build_cache returns expected structure."""
    bm, x, t, y = model_and_data
    # P_Time_Model requires all segments active for proper normalization
    segments = torch.arange(SEGMENTS)
    cache = bm.build_cache((x, t, y), segments)

    # Check essential cache entries
    assert 'x' in cache
    assert 'phi' in cache  # Time features, not raw 't'
    assert 'time_conditioned' in cache
    assert 'S' in cache
    assert 'Pseg' in cache
    assert 'O' in cache

    # Verify shapes
    assert cache['x'].shape[0] == BATCH_SIZE
    assert cache['x'].shape[1] == NX
    assert cache['phi'].shape[0] == BATCH_SIZE
    assert cache['phi'].shape[1] == TIME_BASIS
    assert cache['S'] == segments.shape[0]
    assert cache['O'] == NOUT
    assert cache['time_conditioned']
