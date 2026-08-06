# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.nets.nestynet import NestyNet_Model
from nestynet.nets.spherical_df_model import Spherical_DF_Model


def _rotation(dtype=torch.float64):
    mat = torch.tensor(
        [[0.4, -0.7, 0.2], [0.3, 0.5, -0.8], [0.9, 0.1, 0.4]],
        dtype=dtype,
    )
    q, r = torch.linalg.qr(mat)
    signs = torch.sign(torch.diagonal(r))
    signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
    q = q * signs.reshape(1, -1)
    if torch.linalg.det(q) < 0.0:
        q[:, 0].mul_(-1.0)
    return q


def _model(kernel="gaussian", segments=4, cross_term=False):
    torch.manual_seed(123)
    return NestyNet_Model(
        "Spherical_DF_Model",
        1,
        6,
        segments,
        0.1,
        torch.float64,
        torch.device("cpu"),
        kernel=kernel,
        cross_term=cross_term,
        outer_radius=4.0,
        quadrature_nodes=257,
    )


def test_spherical_df_model_registers_and_normalizes_all_kernels():
    for kernel in ("gaussian", "student-t", "bump"):
        model = _model(kernel=kernel)
        leaf = model.base_model
        x = torch.randn(9, 6, dtype=torch.float64)
        y = model(x)
        cache = leaf.build_cache((x, torch.zeros(9, 1, dtype=torch.float64)), torch.arange(leaf.num_segments))
        assert y.shape == (9, 1)
        assert torch.all(torch.isfinite(y))
        assert torch.all(y >= 0.0)
        assert torch.allclose(leaf.integrated_mass(), torch.ones((), dtype=torch.float64), atol=1.0e-12)
        assert cache["G"].shape == (9, leaf.num_segments)


def test_spherical_df_model_is_rotation_invariant():
    q = _rotation()
    x = torch.randn(17, 6, dtype=torch.float64)
    xr = torch.cat((x[:, :3] @ q.T, x[:, 3:] @ q.T), dim=1)
    for kernel in ("gaussian", "student-t", "bump"):
        model = _model(kernel=kernel)
        assert torch.allclose(model(x), model(xr), atol=1.0e-12, rtol=1.0e-12)


def test_spherical_gaussian_export_matches_full_p_model():
    model = _model(kernel="gaussian", segments=5)
    leaf = model.base_model
    for s in range(leaf.num_segments):
        leaf.set_segment_parameters(
            s,
            a=torch.tensor([0.2 * s], dtype=torch.float64),
            K=torch.tensor([-0.5 + 0.2 * s, 0.4 - 0.1 * s], dtype=torch.float64),
            refresh=False,
        )
    leaf._refresh_parameters_from_fixed()
    exported = leaf.to_p_model()
    x = torch.randn(31, 6, dtype=torch.float64)
    assert torch.allclose(model(x), exported(x), atol=1.0e-15, rtol=1.0e-12)


def test_spherical_df_jacobian_matches_autograd_for_all_kernels():
    for kernel in ("gaussian", "student-t", "bump"):
        model = _model(kernel=kernel, segments=3)
        leaf = model.base_model
        x = torch.randn(6, 6, dtype=torch.float64)
        cache = leaf.build_cache((x, torch.zeros(6, 1, dtype=torch.float64)), torch.arange(leaf.num_segments))
        analytic = leaf.analytic_jacobian_from_cache(cache)[:, 0]
        f = model(x)
        params = [leaf.a_fit]
        if leaf.c_size:
            params.append(leaf.c_fit)
        params.append(leaf.K_fit)

        rows = []
        for i in range(x.shape[0]):
            grads = torch.autograd.grad(f[i, 0], params, retain_graph=True)
            pieces = []
            for s in range(leaf.num_segments):
                pieces.append(grads[0][s : s + 1])
                grad_index = 1
                if leaf.c_size:
                    pieces.append(grads[grad_index][s : s + 1])
                    grad_index += 1
                k0 = s * leaf.K_size
                pieces.append(grads[grad_index][k0 : k0 + leaf.K_size])
            rows.append(torch.cat(pieces))
        autograd = torch.stack(rows)
        assert torch.allclose(analytic, autograd, atol=1.0e-10, rtol=1.0e-10)


def test_spherical_df_direct_class_constructor():
    model = Spherical_DF_Model(
        1,
        6,
        2,
        0.1,
        torch.float64,
        torch.device("cpu"),
        kernel="gaussian",
    )
    assert model.Psm == 3
    assert model.seg_size == 3


def test_spherical_df_cross_term_jacobian_matches_autograd():
    model = _model(kernel="gaussian", segments=3, cross_term=True)
    leaf = model.base_model
    x = torch.randn(5, 6, dtype=torch.float64)
    cache = leaf.build_cache((x, torch.zeros(5, 1, dtype=torch.float64)), torch.arange(leaf.num_segments))
    analytic = leaf.analytic_jacobian_from_cache(cache)[:, 0]
    f = model(x)
    rows = []
    for i in range(x.shape[0]):
        grads = torch.autograd.grad(f[i, 0], [leaf.a_fit, leaf.K_fit], retain_graph=True)
        pieces = []
        for s in range(leaf.num_segments):
            pieces.append(grads[0][s : s + 1])
            k0 = s * leaf.K_size
            pieces.append(grads[1][k0 : k0 + leaf.K_size])
        rows.append(torch.cat(pieces))
    assert torch.allclose(analytic, torch.stack(rows), atol=1.0e-10, rtol=1.0e-10)
