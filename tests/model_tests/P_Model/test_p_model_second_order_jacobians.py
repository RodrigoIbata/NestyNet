# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet

torch.set_default_dtype(torch.float64)


def _make_cache():
    torch.manual_seed(2026)
    net = nestynet.nets.NestyNet_Model(
        model_base_name="P_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    bm = net.base_model
    x = torch.randn(3, 2, dtype=torch.float64)
    y = torch.randn(3, 1, dtype=torch.float64)
    segments = torch.arange(3)
    return bm, x, segments, bm.build_cache((x, y), segments)


def _assert_close(actual, expected, *, atol=1e-10, rtol=0.0):
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol), (
        f"max|delta|={float((actual - expected).abs().max())}"
    )


def test_grad_analytic_jacobian_from_cache_matches_public_api_and_jvp():
    bm, x, segments, cache = _make_cache()
    P = cache["S"] * cache["Pseg"]
    v = torch.randn(P, dtype=torch.float64)

    J = bm.grad_analytic_jacobian_from_cache(cache, out_dim=None)
    J_public = bm.grad_analytic_jacobian(x, segments)
    _assert_close(J, J_public)
    _assert_close(bm.grad_analytic_jacobian_from_cache(cache, out_dim=0), J[:, 0])

    Jv_ref = torch.einsum("bonp,p->bon", J, v)
    _assert_close(bm.grad_param_jvp_from_cache(cache, v, out_dim=None), Jv_ref)
    _assert_close(bm.grad_param_jvp_from_cache(cache, v, out_dim=0), Jv_ref[:, 0])


def test_grad_grad_jacobian_from_cache_matches_jvp_and_trace_jacobian():
    bm, _x, _segments, cache = _make_cache()
    P = cache["S"] * cache["Pseg"]
    v = torch.randn(P, dtype=torch.float64)

    J = bm.grad_grad_analytic_jacobian_from_cache(cache, out_dim=None)
    Jv_ref = torch.einsum("bonmp,p->bonm", J, v)
    _assert_close(bm.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=None), Jv_ref)
    _assert_close(bm.grad_grad_analytic_jacobian_from_cache(cache, out_dim=0), J[:, 0])

    J_trace = bm.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=None)
    _assert_close(J_trace, torch.einsum("boiip->bop", J))
    _assert_close(bm.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=0), J_trace[:, 0])

    trace_jvp_ref = torch.einsum("bop,p->bo", J_trace, v)
    _assert_close(bm.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None), trace_jvp_ref)
    _assert_close(bm.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=0), trace_jvp_ref[:, 0])
