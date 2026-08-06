# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import FokkerPlanck2D_SegmentedAdaptor

torch.set_default_dtype(torch.float64)

SEED = 1234
DEVICE = torch.device("cpu")


def _make_model():
    model = nestynet.nets.NestyNet_Model(
        "P_Time_Model",
        Nout_size=1,
        Nx_size=2,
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
    if hasattr(model, "base_model") and hasattr(model.base_model, "_softmax_temp"):
        model.base_model._softmax_temp = 2.0
    return model


def _rand_sampler(n, Nx, device, dtype):
    x = torch.rand(n, device=device, dtype=dtype) * 5.0 - 2.5
    q = torch.rand(n, device=device, dtype=dtype) * 4.0 - 2.0
    t = torch.rand(n, device=device, dtype=dtype)
    return torch.stack([x, q, t], dim=1)


def _make_provider(model, *, include_bc: bool, include_ic: bool):
    kern = nestynet.adaptors.SegmentedAdaptor(model).to(DEVICE)

    if include_bc:
        x_vals = [-2.5, 0.0, 2.5]
        q_vals = [-2.0, 0.0, 2.0]
        t_vals = [0.0, 0.5, 1.0]
        bc_points = []
        for q in q_vals:
            for t in t_vals:
                bc_points.append([-2.5, q, t])
                bc_points.append([2.5, q, t])
        for x in x_vals:
            for t in t_vals:
                bc_points.append([x, -2.0, t])
                bc_points.append([x, 2.0, t])
        n_bc = len(bc_points)
    else:
        bc_points, n_bc = None, 0

    ic_weight = 4.0 if include_ic else 0.0
    n_ic = 16 if include_ic else 0

    fp = FokkerPlanck2D_SegmentedAdaptor(
        kern,
        mode="ou",
        mu_x=-0.5,
        mu_q=-0.3,
        sigma_x=0.45,
        sigma_q=0.35,
        rho=0.6,
        x_bounds=(-2.5, 2.5),
        q_bounds=(-2.0, 2.0),
        t_ic=0.0,
        ic_params=(1.0, 0.5, 0.25, 0.20, 0.0),
        n_collocation=48,
        n_bc=n_bc,
        bc_points=bc_points,
        n_ic=n_ic,
        ic_weight=ic_weight,
        sampler=_rand_sampler,
        pde_weight=1.0,
        bc_weight=1.5,
        dtype=torch.float64,
    ).to(DEVICE)

    fp.prepare_epoch(0, device=DEVICE)
    cache = fp.build_cache(segments=None)
    return fp, cache


def _param_count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("include_bc,include_ic", [
    (False, False),
    (True, False),
    (False, True),
    (True, True),
])
@pytest.mark.parametrize("use_matrix_block", [False, True])
def test_fp2d_adaptor_jvp_vjp_are_adjoint(include_bc, include_ic, use_matrix_block):
    torch.manual_seed(SEED)

    model = _make_model()
    fp, cache = _make_provider(model, include_bc=include_bc, include_ic=include_ic)

    Bp, Op, n_pde, Bb, Ob, n_bc = fp._pde_bc_counts(cache)
    n_ic = int(cache.get("n_ic", 0))
    total_rows = n_pde + n_bc + n_ic
    assert n_pde > 0, "Need PDE rows (n_collocation > 0)."

    if use_matrix_block:
        M = torch.randn(n_pde, n_pde, device=DEVICE, dtype=torch.float64)

        tails = []
        if n_bc > 0:
            tails.append(torch.randn(n_bc, device=DEVICE, dtype=torch.float64))
        if n_ic > 0:
            tails.append(torch.randn(n_ic, device=DEVICE, dtype=torch.float64))

        w_input = M.reshape(-1) if not tails else torch.cat([M.reshape(-1), *tails], dim=0)

        r_full = cache["r"].reshape(-1)
        r_pde = r_full[:n_pde]
        w_pde_eff = M @ r_pde

        w_eff_parts = [w_pde_eff]
        off = n_pde * n_pde
        if n_bc > 0:
            w_eff_parts.append(w_input[off : off + n_bc])
            off += n_bc
        if n_ic > 0:
            w_eff_parts.append(w_input[off : off + n_ic])
        w_eff = torch.cat(w_eff_parts, dim=0)
    else:
        w_eff = torch.randn(total_rows, device=DEVICE, dtype=torch.float64)
        w_input = w_eff.clone()

    P = _param_count(model)
    v = torch.randn(P, device=DEVICE, dtype=torch.float64)

    Jv = fp.jvp(cache, v, out_dim=None).reshape(-1)
    JTw = fp.vjp(cache, w_input, out_dim=None).reshape(-1)

    assert Jv.numel() == total_rows
    assert JTw.numel() == P

    lhs = (Jv * w_eff).sum()
    rhs = (v * JTw).sum()
    assert torch.allclose(lhs, rhs, atol=5e-10, rtol=0.0), (
        f"Adjointness failed (BC={include_bc}, IC={include_ic}, matrix={use_matrix_block}). "
        f"|lhs-rhs|={(lhs-rhs).abs().item():.3e}"
    )
