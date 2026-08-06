# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet

torch.set_default_dtype(torch.float64)


def _make_cache():
    torch.manual_seed(2028)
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
    x = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    y = torch.zeros(2, 1, dtype=torch.float64)
    segments = torch.arange(3)
    return bm, x, bm.build_cache((x, y), segments)


def _assert_close(actual, expected, *, atol=1e-10, rtol=0.0):
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol), (
        f"max|delta|={float((actual - expected).abs().max())}"
    )


def _autograd_hessian_with_graph(outputs, x):
    y = outputs.reshape(x.shape[0], -1)
    grad_x = torch.autograd.grad(y[:, 0].sum(), x, create_graph=True, retain_graph=True)[0]
    rows = []
    for i in range(x.shape[1]):
        row = torch.autograd.grad(
            grad_x[:, i].sum(), x, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        rows.append(torch.zeros_like(x) if row is None else row)
    return torch.stack(rows, dim=1)


def _per_sample_grad_and_hessian(values, x):
    grads = []
    for b in range(x.shape[0]):
        grad_b = torch.autograd.grad(values[b], x, create_graph=True, retain_graph=True, allow_unused=True)[0]
        grads.append((torch.zeros_like(x) if grad_b is None else grad_b)[b])
    grad = torch.stack(grads, dim=0)

    hessians = []
    for b in range(x.shape[0]):
        rows = []
        for i in range(x.shape[1]):
            row = torch.autograd.grad(grad[b, i], x, retain_graph=True, allow_unused=True)[0]
            rows.append((torch.zeros_like(x) if row is None else row)[b])
        hessians.append(torch.stack(rows, dim=0))
    return grad, torch.stack(hessians, dim=0)


def test_weighted_trace_hessian_helpers_match_autograd():
    bm, x, cache = _make_cache()
    W = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=torch.float64)
    W = 0.5 * (W + W.transpose(-1, -2))

    H = _autograd_hessian_with_graph(bm(x), x)
    weighted_trace = (W * H).sum(dim=(-2, -1))
    grad_ref, hess_ref = _per_sample_grad_and_hessian(weighted_trace, x)

    val = bm.weighted_trace_hessians_from_cache(cache, W, out_dim=None)
    grad = bm.hessian_directional_derivative_from_cache(cache, W, out_dim=None)
    hess = bm.weighted_trace_hessians_hessian_from_cache(cache, W, out_dim=None)

    _assert_close(val[:, 0], weighted_trace)
    _assert_close(grad[:, 0], grad_ref)
    _assert_close(hess[:, 0], hess_ref)
    _assert_close(bm.weighted_trace_hessians_from_cache(cache, W[:, None], out_dim=0), val[:, 0])
    _assert_close(bm.hessian_directional_derivative_from_cache(cache, W[:, None], out_dim=0), grad[:, 0])
    _assert_close(bm.weighted_trace_hessians_hessian_from_cache(cache, W[:, None], out_dim=0), hess[:, 0])

    _assert_close(bm.weighted_trace_hessians_from_cache(cache, None), bm.grad_grad_trace_from_cache(cache))


def test_weighted_trace_hessian_param_jvp_matches_hessian_jvp_contraction():
    bm, x, cache = _make_cache()
    P = cache["S"] * cache["Pseg"]
    v = torch.randn(P, dtype=torch.float64)
    W = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=torch.float64)

    hess_jvp = bm.grad_grad_analytic_jvp_from_cache(cache, v, out_dim=None)
    ref = (W * hess_jvp[:, 0]).sum(dim=(-2, -1))

    got = bm.weighted_trace_hessians_param_jvp_from_cache(cache, v, W, out_dim=None)
    _assert_close(got[:, 0], ref)
    _assert_close(bm.weighted_trace_hessians_param_jvp_from_cache(cache, v, W[:, None], out_dim=0), ref)

    eye = torch.eye(x.shape[1], dtype=torch.float64)
    trace_ref = bm.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None)
    _assert_close(bm.weighted_trace_hessians_param_jvp_from_cache(cache, v, eye, out_dim=None), trace_ref)
