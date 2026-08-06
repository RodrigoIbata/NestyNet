# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.nets.nestynet import NestyNet_Model
from nestynet.nets.p_model import P_Model
from nestynet.nets.radial_mixture_base import (
    EllipsoidalBump_Model,
    FlatTopBumpRadialKernel,
    RadialGaussianP_Model,
)


def _models(dtype=torch.float64, nx=2, ns=3):
    torch.manual_seed(123)
    p = P_Model(1, nx, ns, 1.0, dtype, torch.device("cpu"), seg_width=1)
    r = RadialGaussianP_Model(1, nx, ns, 1.0, dtype, torch.device("cpu"), seg_width=1)
    r.load_state_dict(p.state_dict(), strict=False)
    return p, r


def _segment_ordered_param_grads(model, grads):
    grad_a, grad_b, grad_k = grads
    nx = model.Nx_size
    ns = model.num_segments
    lt = nx * (nx + 1) // 2
    parts = []
    for s in range(ns):
        parts.extend(
            [
                grad_a[s : s + 1],
                grad_b[s * nx : (s + 1) * nx],
                grad_k[s * lt : (s + 1) * lt],
            ]
        )
    return torch.cat(parts)


def test_radial_gaussian_matches_p_model_value_and_core_derivatives():
    p, r = _models()
    x = torch.randn(6, 2, dtype=torch.float64)
    y = torch.randn(6, 1, dtype=torch.float64)
    seg = torch.arange(3)

    assert torch.allclose(r(x), p(x), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.grad(x), p.grad(x), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.grad_grad(x), p.grad_grad(x), atol=1e-12, rtol=1e-12)

    pc = p.build_cache((x, y), seg)
    rc = r.build_cache((x, y), seg)
    assert torch.allclose(r.analytic_jacobian_from_cache(rc), p.analytic_jacobian_from_cache(pc), atol=1e-12, rtol=1e-12)

    v = torch.randn(1, rc["S"] * rc["Pseg"], dtype=torch.float64)
    w = torch.randn(x.shape[0], 1, dtype=torch.float64)
    assert torch.allclose(r.analytic_jvp_from_cache(rc, v), p.analytic_jvp_from_cache(pc, v), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.analytic_vjp_from_cache(rc, w), p.analytic_vjp_from_cache(pc, w), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.analytic_Hessian_from_cache(rc), p.analytic_Hessian_from_cache(pc), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.analytic_Hessian_diag_from_cache(rc), p.analytic_Hessian_diag_from_cache(pc), atol=1e-12, rtol=1e-12)


def test_radial_gaussian_matches_p_model_gradient_observable_derivatives():
    p, r = _models()
    x = torch.randn(5, 2, dtype=torch.float64)
    y = torch.randn(5, 1, dtype=torch.float64)
    seg = torch.arange(3)
    pc = p.build_cache((x, y), seg)
    rc = r.build_cache((x, y), seg)

    assert torch.allclose(r.grad_analytic_jacobian(x, seg), p.grad_analytic_jacobian(x, seg), atol=1e-12, rtol=1e-12)

    v = torch.randn(1, rc["S"] * rc["Pseg"], dtype=torch.float64)
    w = torch.randn(x.shape[0], 1, x.shape[1], dtype=torch.float64)
    assert torch.allclose(r.grad_analytic_jvp_from_cache(rc, v), p.grad_analytic_jvp_from_cache(pc, v), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.grad_analytic_vjp_from_cache(rc, w), p.grad_analytic_vjp_from_cache(pc, w), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.grad_analytic_Hessian_from_cache(rc), p.grad_analytic_Hessian_from_cache(pc), atol=1e-12, rtol=1e-12)
    assert torch.allclose(r.grad_analytic_Hessian_diag_from_cache(rc), p.grad_analytic_Hessian_diag_from_cache(pc), atol=1e-12, rtol=1e-12)


def test_flat_top_bump_kernel_shape_and_compact_support():
    k = FlatTopBumpRadialKernel(inner_radius=0.5, outer_radius=2.0)
    t = torch.tensor([0.0, 0.25, 1.0, 4.0, 5.0], dtype=torch.float64)
    eta, eta1, eta2 = k.value_d1_d2(t)
    assert torch.allclose(eta[:2], torch.ones(2, dtype=torch.float64))
    assert eta[2] > 0.0
    assert eta[3].item() == 0.0
    assert eta[4].item() == 0.0
    assert eta1[0].item() == 0.0
    assert eta1[3].item() == 0.0
    assert eta2[3].item() == 0.0


def test_flat_top_bump_normalisation_is_finite_in_1d_and_6d():
    k = FlatTopBumpRadialKernel(inner_radius=0.25, outer_radius=2.0, quadrature_nodes=257)
    for dim in (1, 6):
        c = k.normalisation_constant(dim, torch.float64, torch.device("cpu"))
        assert torch.isfinite(c)
        assert c.item() > 0.0


def test_ellipsoidal_bump_is_positive_and_has_correct_input_gradient():
    torch.manual_seed(321)
    model = EllipsoidalBump_Model(1, 2, 4, 1.0, torch.float64, torch.device("cpu"), seg_width=1, inner_radius=0.25, outer_radius=2.5)
    x = (0.5 * torch.randn(7, 2, dtype=torch.float64)).requires_grad_(True)
    f = model(x)
    assert torch.all(f >= 0.0)

    rows = []
    for i in range(f.shape[0]):
        rows.append(torch.autograd.grad(f[i, 0], x, retain_graph=True)[0][i])
    g_auto = torch.stack(rows)
    g_analytic = model.grad(x.detach())[:, 0, :]
    assert torch.allclose(g_analytic, g_auto, atol=1e-10, rtol=1e-10)


def test_ellipsoidal_bump_parameter_jacobians_match_autograd():
    torch.manual_seed(456)
    model = EllipsoidalBump_Model(
        1,
        2,
        2,
        1.0,
        torch.float64,
        torch.device("cpu"),
        seg_width=1,
        inner_radius=0.1,
        outer_radius=5.0,
        quadrature_nodes=257,
    )
    x = 0.25 * torch.randn(3, 2, dtype=torch.float64)
    y = torch.zeros(3, 1, dtype=torch.float64)
    seg = torch.arange(2)
    params = [model.a_fit, model.b_fit, model.K_fit]

    cache = model.build_cache((x, y), seg)
    j_analytic = model.analytic_jacobian_from_cache(cache)[:, 0, :]
    rows = []
    f = model(x)
    for i in range(x.shape[0]):
        grads = torch.autograd.grad(f[i, 0], params, retain_graph=True)
        rows.append(_segment_ordered_param_grads(model, grads))
    assert torch.allclose(j_analytic, torch.stack(rows), atol=1e-10, rtol=1e-10)

    x_req = x.clone().requires_grad_(True)
    f_req = model(x_req)
    g_rows = []
    for i in range(x_req.shape[0]):
        grad_x = torch.autograd.grad(f_req[i, 0], x_req, retain_graph=True, create_graph=True)[0][i]
        dim_rows = []
        for d in range(x_req.shape[1]):
            grads = torch.autograd.grad(grad_x[d], params, retain_graph=True)
            dim_rows.append(_segment_ordered_param_grads(model, grads))
        g_rows.append(torch.stack(dim_rows))

    g_analytic = model.grad_analytic_jacobian(x, seg)[:, 0, :, :]
    assert torch.allclose(g_analytic, torch.stack(g_rows), atol=1e-9, rtol=1e-9)


def test_radial_mixture_reports_structural_component_masses():
    torch.manual_seed(789)
    model = EllipsoidalBump_Model(
        1,
        3,
        5,
        1.0,
        torch.float64,
        torch.device("cpu"),
        seg_width=1,
        outer_radius=2.0,
    )
    masses = model.component_masses()
    assert masses.shape == (5,)
    assert torch.all(masses >= 0.0)
    assert torch.allclose(model.integrated_mass(), torch.ones((), dtype=torch.float64))

    subset = torch.tensor([1, 3], dtype=torch.long)
    assert torch.allclose(model.component_masses(subset), masses.index_select(0, subset))
    assert torch.allclose(model.integrated_mass(subset), masses[subset].sum())


def test_ellipsoidal_bump_can_be_built_through_nestynet_model():
    model = NestyNet_Model(
        "EllipsoidalBump_Model",
        1,
        2,
        3,
        1.0,
        torch.float64,
        torch.device("cpu"),
        inner_radius=0.2,
        outer_radius=1.8,
        quadrature_nodes=257,
    )
    leaf = model.EllipsoidalBump_Model
    assert leaf.radial_kernel.inner_radius == 0.2
    assert leaf.radial_kernel.outer_radius == 1.8
    assert leaf.radial_kernel.quadrature_nodes == 257

    x = torch.randn(4, 2, dtype=torch.float64)
    assert torch.all(model(x) >= 0.0)
