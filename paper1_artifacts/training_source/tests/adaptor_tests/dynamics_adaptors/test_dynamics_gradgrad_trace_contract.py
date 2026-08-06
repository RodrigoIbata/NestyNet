# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    DynamicsMultipleShootingAdaptor,
    DynamicsSequentialAdaptor,
    DynamicsStageSequentialAdaptor,
    LagrangianStepAdaptor,
    SegmentedAdaptor,
)
from nestynet.adaptors.integration_adaptors import LeapfrogStepAdaptor
from nestynet.adaptors.param_order import tsop_to_ostp

torch.set_default_dtype(torch.float64)


def _mk_potential(*, d=1, num_segments=3):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=1.0,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=d,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_lagrangian(*, d=1, num_segments=3):
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.1,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=2 * d,
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _mk_steps(*, kind="leapfrog", d=1, num_segments=3, num_stages=2, h=1e-2):
    if kind == "leapfrog":
        pot = _mk_potential(d=d, num_segments=num_segments)
        stages = [LeapfrogStepAdaptor(pot, h, trainable=True)]
        stage_factory = lambda trainable: LeapfrogStepAdaptor(pot, h, trainable=trainable)
    elif kind == "lagrangian":
        lag = _mk_lagrangian(d=d, num_segments=num_segments)
        stages = [LagrangianStepAdaptor(lag, h, trainable=True)]
        stage_factory = lambda trainable: LagrangianStepAdaptor(lag, h, trainable=trainable)
    else:
        raise ValueError(f"Unknown step kind {kind}")

    for _ in range(1, num_stages):
        stages.append(stage_factory(False))
    return stages


def _flatten_tsop(params, grads):
    return torch.cat(
        [(torch.zeros_like(p) if g is None else g).reshape(-1) for p, g in zip(params, grads)],
        dim=0,
    )


def _projected_trace_with_graph(model, x, Q, out_dim):
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        f = model(x_req)[:, out_dim : out_dim + 1]
        f_sum = f.sum()
        if not f_sum.requires_grad:
            return torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)

        g = torch.autograd.grad(
            f_sum, x_req, create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        if g is None:
            g = torch.zeros_like(x_req)

        if Q.dim() == 4:
            Q_use = Q[:, out_dim] if Q.size(1) != 1 else Q[:, 0]
        else:
            Q_use = Q

        F = torch.einsum("bji,bj->bi", Q_use, g)

        div_terms = []
        for i in range(x.shape[1]):
            Fi_sum = F[:, i].sum()
            if not Fi_sum.requires_grad:
                div_terms.append(torch.zeros(x.shape[0], dtype=x.dtype, device=x.device))
                continue
            dFi_dx = torch.autograd.grad(
                Fi_sum, x_req, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            if dFi_dx is None:
                dFi_dx = torch.zeros_like(x_req)
            div_terms.append(dFi_dx[:, i])

        return torch.stack(div_terms, dim=-1).sum(-1, keepdim=True)


def _wrapper_param_grad_vector(model, scalar):
    if not scalar.requires_grad:
        return scalar.new_zeros(model.num_parameters())
    params_model = list(model._bm0.parameters())

    if isinstance(model, DynamicsMultipleShootingAdaptor):
        grads = torch.autograd.grad(
            scalar,
            params_model + [model.shot_delta],
            retain_graph=True,
            allow_unused=True,
        )
        g_model_tsop = _flatten_tsop(params_model, grads[:len(params_model)])
        g_model = tsop_to_ostp(g_model_tsop, model._bm0) if g_model_tsop.numel() else scalar.new_zeros(model._P_model_ostp)
        g_shot = (torch.zeros_like(model.shot_delta) if grads[-1] is None else grads[-1]).reshape(-1)
        return torch.cat((g_model, g_shot), dim=0)

    grads = torch.autograd.grad(scalar, params_model, retain_graph=True, allow_unused=True)
    g_model_tsop = _flatten_tsop(params_model, grads)
    return tsop_to_ostp(g_model_tsop, model._bm0)


def _trace_jacobian_from_autograd(model, x, Q, out_dim):
    S = _projected_trace_with_graph(model, x, Q, out_dim)
    rows = []
    for b in range(S.shape[0]):
        rows.append(_wrapper_param_grad_vector(model, S[b, 0]))
    return torch.stack(rows, dim=0)


def _weighted_gram(J, w):
    return torch.einsum("b,bi,bj->ij", w, J, J), torch.einsum("b,bi->i", w, J * J)


def _assert_trace_matches_autograd(model, cache, x, Q):
    P = model.num_parameters()
    O = int(cache["O"])
    v = torch.randn(P, dtype=x.dtype, device=x.device)
    w = torch.randn(x.shape[0], O, dtype=x.dtype, device=x.device)

    val_all = model.grad_grad_trace_from_cache(cache, out_dim=None)
    jvp_all = model.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=None)
    vjp_all = model.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim=None)
    H_all = model.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=None)
    d_all = model.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=None)

    assert val_all.shape == (x.shape[0], O)
    assert jvp_all.shape == (x.shape[0], O)
    assert vjp_all.shape == (O, P)
    assert H_all.shape == (O, P, P)
    assert d_all.shape == (O, P)

    sample_weights = cache["sample_weights"]
    for out_dim in range(O):
        S_ref = _projected_trace_with_graph(model, x, Q, out_dim).reshape(-1)
        J_ref = _trace_jacobian_from_autograd(model, x, Q, out_dim)
        H_ref, d_ref = _weighted_gram(J_ref, sample_weights[:, out_dim])

        val_one = model.grad_grad_trace_from_cache(cache, out_dim=out_dim).reshape(-1)
        jvp_one = model.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim=out_dim).reshape(-1)
        vjp_one = model.grad_grad_trace_analytic_vjp_from_cache(cache, w[:, out_dim], out_dim=out_dim).reshape(-1)
        H_one = model.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim=out_dim).squeeze(0)
        d_one = model.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim=out_dim).reshape(-1)

        assert torch.allclose(val_all[:, out_dim], S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(val_one, S_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_all[:, out_dim], J_ref.matmul(v), atol=1e-10, rtol=0.0)
        assert torch.allclose(jvp_one, J_ref.matmul(v), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_all[out_dim], J_ref.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(vjp_one, J_ref.t().matmul(w[:, out_dim]), atol=1e-10, rtol=0.0)
        assert torch.allclose(d_all[out_dim], d_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(d_one, d_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_all[out_dim], H_ref, atol=1e-10, rtol=0.0)
        assert torch.allclose(H_one, H_ref, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("step_kind", ["leapfrog", "lagrangian"])
@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_dynamics_sequential_projected_trace_matches_autograd(step_kind, projection_mode):
    torch.manual_seed(1701)

    model = DynamicsSequentialAdaptor(*_mk_steps(kind=step_kind, num_stages=2))
    x = torch.randn(2, 2)
    y = torch.zeros_like(x)
    cache = model.build_cache((x, y))

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        Q = torch.randn(x.shape[0], cache["O"], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    cache["trace_projection"] = Q.clone()
    cache["sample_weights"] = torch.rand(x.shape[0], cache["O"], dtype=x.dtype, device=x.device)
    _assert_trace_matches_autograd(model, cache, x, Q)


@pytest.mark.parametrize("step_kind", ["leapfrog", "lagrangian"])
@pytest.mark.parametrize("loss_mode", ["terminal", "prefix"])
@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_dynamics_stage_sequential_projected_trace_matches_autograd(step_kind, loss_mode, projection_mode):
    torch.manual_seed(2718)

    model = DynamicsStageSequentialAdaptor(*_mk_steps(kind=step_kind, num_stages=2), loss_mode=loss_mode)
    x = torch.randn(2, 2)
    y = torch.zeros(2, 2, dtype=x.dtype, device=x.device)
    if loss_mode == "prefix":
        y = torch.zeros(2, 2, 2, dtype=x.dtype, device=x.device)
    cache = model.build_cache((x, y))

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        Q = torch.randn(x.shape[0], cache["O"], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    cache["trace_projection"] = Q.clone()
    cache["sample_weights"] = torch.rand(x.shape[0], cache["O"], dtype=x.dtype, device=x.device)
    _assert_trace_matches_autograd(model, cache, x, Q)


@pytest.mark.parametrize("step_kind", ["leapfrog", "lagrangian"])
@pytest.mark.parametrize("projection_mode", ["3d", "4d"])
def test_dynamics_multiple_shooting_projected_trace_matches_autograd(step_kind, projection_mode):
    torch.manual_seed(3141)

    model = DynamicsMultipleShootingAdaptor(
        *_mk_steps(kind=step_kind, num_stages=2),
        boundaries=[0, 1, 2],
        state_dim=2,
        loss_mode="prefix",
        shot_batch_size=1,
        continuity_weight=1.0,
        shot_prior_weight=0.25,
    )
    x = torch.randn(1, 2)
    y = torch.zeros(1, 2, 2, dtype=x.dtype, device=x.device)
    cache = model.build_cache((x, y))

    if projection_mode == "3d":
        Q = torch.randn(x.shape[0], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)
    else:
        Q = torch.randn(x.shape[0], cache["O"], x.shape[1], x.shape[1], dtype=x.dtype, device=x.device)

    cache["trace_projection"] = Q.clone()
    cache["sample_weights"] = torch.rand(x.shape[0], cache["O"], dtype=x.dtype, device=x.device)
    _assert_trace_matches_autograd(model, cache, x, Q)
