# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# tests/adaptor_tests/PDE_adaptors/test_fokker_planck_1d_adjoint.py
#
# Adjointness test for the PDE adaptor:
#   < J v , w > == < v , J^T w >
#
# - Covers "pure-vector" row weights: w has length n_pde + n_bc + n_ic
# - Covers "matrix-block" row operator: flat vector encodes M (n_pde×n_pde)
#   and optional BC/IC tails; the adaptor constructs w_pde = M @ r_pde internally.
#
# Requirements:
#   - nestynet available on PYTHONPATH
#   - FokkerPlanck1D_SegmentedAdaptor is registered under nestynet.adaptors
#
import pytest
import torch

import nestynet
from nestynet.adaptors import FokkerPlanck1D_SegmentedAdaptor

torch.set_default_dtype(torch.float64)

SEED   = 1234
DEVICE = torch.device("cpu")  # keep the test deterministic & light

# ------------- helpers ---------------------------------------------------------


def _make_model():
    """Small time-conditioned scalar-PDF base model."""
    model = nestynet.nets.NestyNet_Model(
        "P_Time_Model",
        Nout_size=1,
        Nx_size=1,
        num_segments=8,
        model_scale=0.1,
        dtype=torch.float64,
        device=DEVICE,
        time_basis_dim=2,
        t_center=0.5,
        t_scale=1.0,
        init_slope_scale=0.05,
        diag_softplus_eps=1e-9,
    ).to(DEVICE)

    # Slightly soften early gating (optional, harmless)
    if hasattr(model, "base_model") and hasattr(model.base_model, "_softmax_temp"):
        model.base_model._softmax_temp = 2.0
    return model


def _rand_sampler(n, Nx, device, dtype):
    """Collocation sampler for [x,t] pairs."""
    x = torch.rand(n, device=device, dtype=dtype) * 6.0 - 3.0
    t = torch.rand(n, device=device, dtype=dtype) * 1.0
    return torch.stack([x, t], dim=1)


def _make_provider(model, *, mode: str, include_bc: bool, include_ic: bool):
    """Build FP adaptor + cache with chosen tails and mode."""
    kern = nestynet.adaptors.SegmentedAdaptor(model).to(DEVICE)

    # Boundary points (only if BCs enabled)
    if include_bc:
        X_MIN, X_MAX = -3.0, 3.0
        T_VALS = [0.0, 0.5, 1.0]
        bc_points = [[X_MIN, tv] for tv in T_VALS] + [[X_MAX, tv] for tv in T_VALS]  # 6 + 6 = 12
        n_bc = len(bc_points)
    else:
        bc_points, n_bc = None, 0

    # Initial condition (only if IC enabled)
    ic_weight = 5.0 if include_ic else 0.0
    n_ic      = 16  if include_ic else 0

    fp = FokkerPlanck1D_SegmentedAdaptor(
        kern,
        mu=-0.5, D=0.2, mode=mode,
        # IC domain helpers
        x_bounds=(-3.0, 3.0), t_ic=0.0, ic_params=(1.5, 0.3),
        # Collocation / BC / IC sampling
        n_collocation=64,
        n_bc=n_bc,
        bc_points=bc_points,
        ic_weight=ic_weight,
        n_ic=n_ic,
        sampler=_rand_sampler,
        # Weights
        pde_weight=1.0, bc_weight=2.0,
        dtype=torch.float64,
    ).to(DEVICE)

    # Ensure the IC cloud is prepared when requested
    fp.prepare_epoch(0, device=DEVICE)

    # Build PDE residual cache (segments=None -> all segments active)
    cache = fp.build_cache(segments=None)
    return fp, cache, kern


def _param_count(model) -> int:
    """Total trainable parameter count (TSOP/OSTP have identical sizes)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------- the test --------------------------------------------------------


@pytest.mark.parametrize("mode", ["advection", "ou"])
@pytest.mark.parametrize("include_bc,include_ic", [
    (False, False),
    (True,  False),
    (False, True),
    (True,  True),
])
@pytest.mark.parametrize("use_matrix_block", [False, True])
def test_fp_adaptor_jvp_vjp_are_adjoint(mode, include_bc, include_ic, use_matrix_block):
    """
    Verify ⟨J v, w_eff⟩ == ⟨v, Jᵀ w_input⟩ for the adaptor, across:
      - FP modes: advection / OU
      - with/without BC and IC tails
      - pure-vector vs matrix-block inputs
    """
    torch.manual_seed(SEED)

    # Build base + adaptor + cache
    model = _make_model()
    fp, cache, _kern = _make_provider(model, mode=mode, include_bc=include_bc, include_ic=include_ic)

    # Row counts
    Bp, Op, n_pde, Bb, Ob, n_bc = fp._pde_bc_counts(cache)  # internal helper provided by the adaptor stack
    n_ic = int(cache.get("n_ic", 0))
    total_rows = n_pde + n_bc + n_ic
    assert n_pde > 0, "Need some PDE rows for this test (n_collocation > 0)."

    # Build the "input" on row side:
    #
    #   • pure-vector case: w_input is the row-weights directly
    #   • matrix-block case: w_input encodes M (n_pde×n_pde) and optional BC/IC tails
    #
    # For the LHS we must use the *effective* row-weights:
    #   w_eff = w_input            (pure-vector)
    #   w_eff = [ (M @ r_pde) | tails... ]   (matrix-block)
    #
    if use_matrix_block:
        # Random operator M (n_pde×n_pde), then optional tails
        M = torch.randn(n_pde, n_pde, device=DEVICE, dtype=torch.float64)

        tails = []
        if n_bc > 0:
            tails.append(torch.randn(n_bc, device=DEVICE, dtype=torch.float64))
        if n_ic > 0:
            tails.append(torch.randn(n_ic, device=DEVICE, dtype=torch.float64))

        w_input = M.reshape(-1) if not tails else torch.cat([M.reshape(-1), *tails], dim=0)

        # Effective w used in the inner product with Jv:
        r_full = cache["r"].reshape(-1)      # Note: these are the residual rows as used by the adaptor
        r_pde  = r_full[:n_pde]
        w_pde_eff = M @ r_pde

        w_eff_parts = [w_pde_eff]
        off = n_pde * n_pde
        if n_bc > 0:
            w_eff_parts.append(w_input[off:off + n_bc]); off += n_bc
        if n_ic > 0:
            w_eff_parts.append(w_input[off:off + n_ic])
        w_eff = torch.cat(w_eff_parts, dim=0)

    else:
        # Pure-vector path: pass row-weights directly, and use same for LHS
        w_eff   = torch.randn(total_rows, device=DEVICE, dtype=torch.float64)
        w_input = w_eff.clone()

    # Parameter-side random vector (OSTP/TSOP sizes are equal)
    P = _param_count(model)
    v = torch.randn(P, device=DEVICE, dtype=torch.float64)

    # Run JVP and VJP from the adaptor
    Jv  = fp.jvp(cache, v, out_dim=None).reshape(-1)     # (total_rows,)
    JTw = fp.vjp(cache, w_input, out_dim=None).reshape(-1)  # (P,)

    # Quick shape sanity
    assert Jv.numel()  == total_rows
    assert JTw.numel() == P

    # Adjointness check
    lhs = (Jv * w_eff).sum()
    rhs = (v  * JTw).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10, rtol=0.0), \
        f"Adjointness failed (mode={mode}, BC={include_bc}, IC={include_ic}, matrix={use_matrix_block}). " \
        f"|lhs-rhs|={(lhs-rhs).abs().item():.3e}"
