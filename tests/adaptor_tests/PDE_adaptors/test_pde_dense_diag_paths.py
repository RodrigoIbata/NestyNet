# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    EulerLagrangePDESegmentedAdaptor,
    FokkerPlanck1D_SegmentedAdaptor,
    FokkerPlanck2D_SegmentedAdaptor,
)

torch.set_default_dtype(torch.float64)

DEVICE = torch.device("cpu")
DIAG_ATOL = 1e-6
DIAG_RTOL = 1e-12
DENSE_ATOL = 1e-8


def _jtj_from_basis_jvp(provider, cache, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    p_total = int(provider.num_parameters())
    eye = torch.eye(p_total, device=device, dtype=dtype)
    cols = []
    for p_idx in range(p_total):
        cols.append(provider.jvp(cache, eye[p_idx], out_dim=None).reshape(-1))
    j = torch.stack(cols, dim=1)
    return j.t().matmul(j)


def _block_jvp_fallbacks(provider):
    def _boom(*_args, **_kwargs):
        raise AssertionError("parameter-basis fallback should not be used in this test")

    provider._diag_by_jvp = _boom
    provider._dense_by_jvp = _boom


def _block_row_vjp_fallbacks(provider):
    def _boom(*_args, **_kwargs):
        raise AssertionError("row-VJP fallback should not be used in this test")

    provider._diag_by_rows_vjp = _boom
    provider._dense_by_rows_vjp = _boom


def _make_el_provider(*, structure: str):
    torch.manual_seed(20260402)
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=5,
        model_scale=0.1,
        dtype=torch.float64,
        device=DEVICE,
    ).to(DEVICE)
    kern = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(5, device=DEVICE)).to(DEVICE)

    def sampler(n, _nx, device, dtype):
        return torch.rand(n, 2, device=device, dtype=dtype)

    if structure == "dirichlet":
        def lagrangian_density(_x, _u, g):
            return 0.5 * (g * g).sum(dim=(-1, -2))
    else:
        eps = 0.2

        def lagrangian_density(_x, u, g):
            grad_term = 0.5 * (eps ** 2) * (g * g).sum(dim=(-1, -2))
            pot_term = 0.25 * ((u * u - 1.0) ** 2).sum(dim=-1)
            return grad_term + pot_term

    provider = EulerLagrangePDESegmentedAdaptor(
        kern,
        lagrangian_density,
        n_collocation=7,
        n_bc=0,
        pde_weight=1.0,
        bc_weight=0.0,
        sampler=sampler,
        dtype=torch.float64,
        structure=structure,
    ).to(DEVICE)
    provider.prepare_epoch(0, device=DEVICE)
    cache = provider.build_cache(segments=None)
    return provider, cache


def _make_fp1d_provider():
    torch.manual_seed(20260403)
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
    if hasattr(model, "base_model") and hasattr(model.base_model, "_softmax_temp"):
        model.base_model._softmax_temp = 2.0

    def sampler(n, _nx, device, dtype):
        x = torch.rand(n, device=device, dtype=dtype) * 4.0 - 2.0
        t = torch.rand(n, device=device, dtype=dtype)
        return torch.stack([x, t], dim=1)

    kern = nestynet.adaptors.SegmentedAdaptor(model).to(DEVICE)
    provider = FokkerPlanck1D_SegmentedAdaptor(
        kern,
        mu=-0.4,
        D=0.2,
        mode="ou",
        x_bounds=(-2.0, 2.0),
        t_ic=0.0,
        ic_params=(0.5, 0.4),
        n_collocation=6,
        n_bc=4,
        bc_points=[[-2.0, 0.0], [-2.0, 1.0], [2.0, 0.0], [2.0, 1.0]],
        ic_weight=3.0,
        n_ic=4,
        sampler=sampler,
        pde_weight=1.0,
        bc_weight=1.5,
        dtype=torch.float64,
    ).to(DEVICE)
    provider.prepare_epoch(0, device=DEVICE)
    cache = provider.build_cache(segments=None)
    return provider, cache


def _make_fp2d_provider():
    torch.manual_seed(20260404)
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

    def sampler(n, _nx, device, dtype):
        x = torch.rand(n, device=device, dtype=dtype) * 4.0 - 2.0
        q = torch.rand(n, device=device, dtype=dtype) * 3.0 - 1.5
        t = torch.rand(n, device=device, dtype=dtype)
        return torch.stack([x, q, t], dim=1)

    kern = nestynet.adaptors.SegmentedAdaptor(model).to(DEVICE)
    provider = FokkerPlanck2D_SegmentedAdaptor(
        kern,
        mode="ou",
        mu_x=-0.5,
        mu_q=-0.3,
        sigma_x=0.45,
        sigma_q=0.35,
        rho=0.5,
        x_bounds=(-2.0, 2.0),
        q_bounds=(-1.5, 1.5),
        t_ic=0.0,
        ic_params=(0.5, -0.2, 0.3, 0.25, 0.0),
        n_collocation=5,
        n_bc=8,
        bc_points=[
            [-2.0, -1.5, 0.0], [-2.0, 1.5, 1.0],
            [2.0, -1.5, 0.0], [2.0, 1.5, 1.0],
            [-2.0, 0.0, 0.5], [2.0, 0.0, 0.5],
            [0.0, -1.5, 0.5], [0.0, 1.5, 0.5],
        ],
        n_ic=4,
        ic_weight=2.5,
        sampler=sampler,
        pde_weight=1.0,
        bc_weight=1.25,
        dtype=torch.float64,
    ).to(DEVICE)
    provider.prepare_epoch(0, device=DEVICE)
    cache = provider.build_cache(segments=None)
    return provider, cache


@pytest.mark.parametrize("structure", ["dirichlet", "general"])
def test_euler_lagrange_dense_diag_match_basis_jvp(structure):
    provider, cache = _make_el_provider(structure=structure)
    h_ref = _jtj_from_basis_jvp(provider, cache, device=DEVICE, dtype=torch.float64)
    d_ref = torch.diag(h_ref)

    _block_jvp_fallbacks(provider)
    _block_row_vjp_fallbacks(provider)

    h_an = provider.dense(cache, out_dim=None)
    d_an = provider.diag(cache, out_dim=None)

    assert torch.allclose(d_an, d_ref, atol=DIAG_ATOL, rtol=DIAG_RTOL)
    assert torch.allclose(h_an, h_ref, atol=DENSE_ATOL, rtol=0.0)


def test_fokker_planck_1d_dense_diag_match_basis_jvp():
    provider, cache = _make_fp1d_provider()
    h_ref = _jtj_from_basis_jvp(provider, cache, device=DEVICE, dtype=torch.float64)
    d_ref = torch.diag(h_ref)

    _block_jvp_fallbacks(provider)

    h_an = provider.dense(cache, out_dim=None)
    d_an = provider.diag(cache, out_dim=None)

    assert torch.allclose(d_an, d_ref, atol=DIAG_ATOL, rtol=DIAG_RTOL)
    assert torch.allclose(h_an, h_ref, atol=DENSE_ATOL, rtol=0.0)


def test_fokker_planck_2d_dense_diag_match_basis_jvp():
    provider, cache = _make_fp2d_provider()
    h_ref = _jtj_from_basis_jvp(provider, cache, device=DEVICE, dtype=torch.float64)
    d_ref = torch.diag(h_ref)

    _block_jvp_fallbacks(provider)

    h_an = provider.dense(cache, out_dim=None)
    d_an = provider.diag(cache, out_dim=None)

    assert torch.allclose(d_an, d_ref, atol=DIAG_ATOL, rtol=DIAG_RTOL)
    assert torch.allclose(h_an, h_ref, atol=DENSE_ATOL, rtol=0.0)
