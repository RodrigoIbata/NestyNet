# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import ExpLink, InputTransformAdaptor, OutputLinkAdaptor, SegmentedAdaptor
from nestynet.adaptors.data_transforms import IdentityTransform, LogTransform
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _flatten_tsop(params, grads):
    return torch.cat(
        [(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)],
        dim=0,
    )


def _mk_segmented_output_link(*, Nx=2, O=2, num_segments=4):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=O,
        Nx_size=Nx,
    )
    with torch.no_grad():
        for p in model.base_model.parameters():
            p.mul_(0.05)
    segmented = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    return OutputLinkAdaptor(segmented, ExpLink())


def _mk_time_output_link(*, Nx=2, O=1, num_segments=2):
    model = nestynet.nets.NestyNet_Model(
        "P_Time_Model",
        Nout_size=O,
        Nx_size=Nx,
        num_segments=num_segments,
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        time_basis_dim=2,
        t_center=0.0,
        t_scale=1.0,
    )
    with torch.no_grad():
        for p in model.base_model.parameters():
            p.mul_(0.05)
    segmented = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    return OutputLinkAdaptor(segmented, ExpLink())


def test_output_link_composes_with_input_transform_cache():
    torch.manual_seed(2040)
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.05,
        dtype=torch.float64,
        device="cpu",
        num_segments=4,
        Nout_size=1,
        Nx_size=2,
    )
    segmented = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    transformed = InputTransformAdaptor(
        segmented,
        feature_transforms=[LogTransform(eps=1.0e-10), IdentityTransform()],
    )
    wrapper = OutputLinkAdaptor(transformed, ExpLink())

    x = torch.tensor(
        [[0.25, -0.4], [0.8, 0.2], [2.5, 0.7]],
        dtype=torch.float64,
    )
    y = torch.ones(x.shape[0], 1, dtype=x.dtype)
    cache = wrapper.build_cache((x, y))
    P = int(wrapper.num_parameters())

    jacobian = wrapper.analytic_jacobian_from_cache(cache, out_dim=None)
    assert jacobian.shape == (x.shape[0], 1, P)

    params = list(model.parameters())
    rows = []
    prediction = wrapper(x)
    for batch_index in range(x.shape[0]):
        grads = torch.autograd.grad(
            prediction[batch_index, 0],
            params,
            retain_graph=True,
            allow_unused=True,
        )
        rows.append(tsop_to_ostp(_flatten_tsop(params, grads), model.base_model))
    expected = torch.stack(rows).unsqueeze(1)

    torch.testing.assert_close(jacobian, expected, rtol=0.0, atol=1.0e-10)


def _value_jacobian_ostp_from_autograd(wrapper, x, out_dim, P_out):
    params = list(wrapper.provider.base_model.parameters())
    f = wrapper(x)
    rows = []
    start = out_dim * P_out
    stop = start + P_out

    for b in range(f.shape[0]):
        grads = torch.autograd.grad(f[b, out_dim], params, retain_graph=True, allow_unused=True)
        g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model)
        rows.append(g_ostp[start:stop])

    return torch.stack(rows, dim=0)


def _grad_jacobian_ostp_from_autograd(wrapper, x, out_dim, P_out):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = wrapper(x_req)[:, out_dim : out_dim + 1]
        g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]

        params = list(wrapper.provider.base_model.parameters())
        rows = []
        start = out_dim * P_out
        stop = start + P_out

        for b in range(x.shape[0]):
            row = []
            for n in range(x.shape[1]):
                grads = torch.autograd.grad(g[b, n], params, retain_graph=True, allow_unused=True)
                g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model)
                row.append(g_ostp[start:stop])
            rows.append(torch.stack(row, dim=0))

        return torch.stack(rows, dim=0)


def _projected_trace_with_graph(wrapper, x, Q, out_dim):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = wrapper(x_req)[:, out_dim : out_dim + 1]
        g = torch.autograd.grad(f.sum(), x_req, create_graph=True, retain_graph=True)[0]

        Q_use = Q[:, out_dim] if Q.dim() == 4 and Q.size(1) != 1 else Q.squeeze(1) if Q.dim() == 4 else Q
        F = torch.einsum("bji,bj->bi", Q_use, g)

        div_terms = []
        for i in range(x.shape[1]):
            dFi_dx = torch.autograd.grad(
                F[:, i].sum(), x_req, create_graph=True, retain_graph=True
            )[0]
            div_terms.append(dFi_dx[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _projected_trace_jacobian_ostp_from_autograd(wrapper, x, Q, out_dim, P_out):
    S = _projected_trace_with_graph(wrapper, x, Q, out_dim)
    params = list(wrapper.provider.base_model.parameters())
    rows = []
    start = out_dim * P_out
    stop = start + P_out

    for b in range(S.shape[0]):
        grads = torch.autograd.grad(S[b, 0], params, retain_graph=True, allow_unused=True)
        g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model)
        rows.append(g_ostp[start:stop])

    return torch.stack(rows, dim=0)


def _tgrad_jacobian_ostp_from_autograd(wrapper, x, t):
    with torch.enable_grad():
        t_req = t.detach().requires_grad_(True)
        f = wrapper(x, t_req)
        dt = torch.autograd.grad(f[:, 0].sum(), t_req, create_graph=True, retain_graph=True)[0]

        params = list(wrapper.provider.base_model.parameters())
        rows = []
        for b in range(x.shape[0]):
            grads = torch.autograd.grad(dt[b], params, retain_graph=True, allow_unused=True)
            g_ostp = tsop_to_ostp(_flatten_tsop(params, grads), wrapper.provider.base_model)
            rows.append(g_ostp)

        return torch.stack(rows, dim=0)


def test_output_link_value_and_grad_ops_match_autograd():
    torch.manual_seed(2041)

    wrapper = _mk_segmented_output_link(Nx=2, O=2, num_segments=4)
    x = 0.2 * torch.randn(2, 2)
    y = torch.zeros(2, 2, dtype=x.dtype, device=x.device)
    cache = wrapper.build_cache((x, y))
    cache["sample_weights"] = torch.rand(x.shape[0], 2, dtype=x.dtype, device=x.device)

    P_out = int(cache["S"] * cache["Pseg"])
    v = torch.randn(2, P_out, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], 2, dtype=x.dtype, device=x.device)

    J_an = wrapper.analytic_jacobian_from_cache(cache, out_dim=None)
    Jv_an = wrapper.analytic_jvp_from_cache(cache, v, out_dim=None)
    JTw_an = wrapper.analytic_vjp_from_cache(cache, w, out_dim=None)
    H_an = wrapper.analytic_Hessian_from_cache(cache, out_dim=None)
    d_an = wrapper.analytic_Hessian_diag_from_cache(cache, out_dim=None)

    for out_dim in range(2):
        J_ref = _value_jacobian_ostp_from_autograd(wrapper, x, out_dim, P_out)
        G_ref = _grad_jacobian_ostp_from_autograd(wrapper, x, out_dim, P_out)
        w_out = cache["sample_weights"][:, out_dim]
        probe = torch.randn_like(x)

        assert torch.allclose(J_an[:, out_dim], J_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(Jv_an[:, out_dim], J_ref.matmul(v[out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(JTw_an[out_dim], J_ref.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(H_an[out_dim], torch.einsum("b,bi,bj->ij", w_out, J_ref, J_ref), atol=1e-10, rtol=0.0)
        assert torch.allclose(d_an[out_dim], torch.einsum("b,bi->i", w_out, J_ref * J_ref), atol=1e-10, rtol=0.0)

        gJv_an = wrapper.grad_analytic_jvp_from_cache(cache, v[out_dim], out_dim=out_dim)
        gJTw_an = wrapper.grad_analytic_vjp_from_cache(cache, probe, out_dim=out_dim)

        assert torch.allclose(gJv_an, torch.einsum("bnp,p->bn", G_ref, v[out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(gJTw_an.reshape(-1), torch.einsum("bnp,bn->p", G_ref, probe).reshape(-1), atol=1e-10, rtol=0.0)


def test_output_link_projected_trace_matches_autograd():
    torch.manual_seed(2042)

    wrapper = _mk_segmented_output_link(Nx=2, O=2, num_segments=4)
    x = 0.2 * torch.randn(2, 2)
    y = torch.zeros(2, 2, dtype=x.dtype, device=x.device)
    cache = wrapper.build_cache((x, y))

    Q = 0.2 * torch.randn(x.shape[0], 2, x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    cache["trace_projection"] = Q.clone()
    cache["sample_weights"] = torch.rand(x.shape[0], 2, dtype=x.dtype, device=x.device)

    P_out = int(cache["S"] * cache["Pseg"])
    v = torch.randn(2, P_out, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], 2, dtype=x.dtype, device=x.device)

    val_all = wrapper.grad_grad_trace_from_cache(cache, out_dim=None)
    jvp_all = wrapper.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None)
    vjp_all = wrapper.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim=None)
    H_all = wrapper.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
    d_all = wrapper.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)

    for out_dim in range(2):
        S_ref = _projected_trace_with_graph(wrapper, x, Q, out_dim).reshape(-1)
        J_ref = _projected_trace_jacobian_ostp_from_autograd(wrapper, x, Q, out_dim, P_out)
        w_out = cache["sample_weights"][:, out_dim]

        assert torch.allclose(val_all[:, out_dim], S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_all[:, out_dim], J_ref.matmul(v[out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_all[out_dim], J_ref.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(H_all[out_dim], torch.einsum("b,bi,bj->ij", w_out, J_ref, J_ref), atol=1e-10, rtol=0.0)
        assert torch.allclose(d_all[out_dim], torch.einsum("b,bi->i", w_out, J_ref * J_ref), atol=1e-10, rtol=0.0)


def test_output_link_time_conditioned_tgrad_ops_match_autograd():
    torch.manual_seed(2043)

    wrapper = _mk_time_output_link(Nx=2, O=1, num_segments=2)
    x = 0.2 * torch.randn(2, 2)
    t = 0.2 * torch.randn(2, dtype=x.dtype, device=x.device)
    y = torch.zeros(2, 1, dtype=x.dtype, device=x.device)
    cache = wrapper.build_cache((x, t, y))

    P_out = int(cache["S"] * cache["Pseg"])
    v = torch.randn(P_out, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], dtype=x.dtype, device=x.device)

    J_ref = _tgrad_jacobian_ostp_from_autograd(wrapper, x, t)

    tgrad_an = wrapper.tgrad(cache).reshape(-1)
    jvp_an = wrapper.tgrad_analytic_jvp_from_cache(cache, v, out_dim=None).reshape(-1)
    vjp_an = wrapper.tgrad_analytic_vjp_from_cache(cache, w, out_dim=None).reshape(-1)

    with torch.enable_grad():
        t_req = t.detach().requires_grad_(True)
        f = wrapper(x, t_req)
        tgrad_ref = torch.autograd.grad(f[:, 0].sum(), t_req, create_graph=False)[0]

    assert torch.allclose(tgrad_an, tgrad_ref.reshape(-1), atol=1e-10, rtol=0.0)
    assert torch.allclose(jvp_an, J_ref.matmul(v), atol=1e-10, rtol=0.0)
    assert torch.allclose(vjp_an, J_ref.t().matmul(w), atol=1e-10, rtol=0.0)
