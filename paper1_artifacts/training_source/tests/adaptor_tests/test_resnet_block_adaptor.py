# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from types import SimpleNamespace

import pytest
import torch

import nestynet
from nestynet.adaptors import DualSegmentedAdaptor, ResNetBlockAdaptor, SegmentedAdaptor
from nestynet.default_setup import initialize_environment
from nestynet.training_utils.canonical_init import canonical_initialize_model

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def _make_segmented(*, nx: int = 2, segments: int = 3, seg_width: int | None = None):
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        nx,
        nx,
        segments,
        0.1,
        DTYPE,
        DEVICE,
        seg_width=seg_width,
    ).to(DEVICE).to(DTYPE)
    active = torch.arange(segments, device=DEVICE, dtype=torch.long)
    return SegmentedAdaptor(model, segments=active, block_size_target=None, shuffle_parameters=False)


def _make_dual(*, nx: int = 2, segments: int = 4, nout_mid: int | None = None):
    nmid = int(nout_mid) if nout_mid is not None else (nx + 2)
    model1 = nestynet.nets.NestyNet_Model(
        "G_Model",
        nmid,
        nx,
        segments,
        0.1,
        DTYPE,
        DEVICE,
        seg_width=1,
    ).to(DEVICE).to(DTYPE)
    model2 = nestynet.nets.NestyNet_Model(
        "G_Model",
        nx,
        nmid,
        segments,
        0.1,
        DTYPE,
        DEVICE,
    ).to(DEVICE).to(DTYPE)
    active = torch.arange(segments, device=DEVICE, dtype=torch.long)
    return DualSegmentedAdaptor(
        SegmentedAdaptor(model1, segments=active, block_size_target=None, shuffle_parameters=False),
        SegmentedAdaptor(model2, segments=active, block_size_target=None, shuffle_parameters=False),
    )


def _flat_params(module) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(list(module.parameters())).detach().clone()


def test_resnet_block_matches_inner_parameter_ops_and_adds_identity_to_grad():
    initialize_environment(seed=7)

    inner = _make_segmented(nx=2, segments=3)
    block = ResNetBlockAdaptor(inner)

    x = torch.tensor(
        [[-1.2, 0.4], [-0.7, 1.1], [0.3, -0.5], [1.4, 0.9]],
        device=DEVICE,
        dtype=DTYPE,
    )
    y = torch.tensor(
        [[0.2, -0.6], [0.7, 0.1], [-0.4, 0.3], [1.1, 0.5]],
        device=DEVICE,
        dtype=DTYPE,
    )

    cache_inner = inner.build_cache((x, y))
    cache_block = block.build_cache((x, y))

    f_inner = inner(x)
    f_block = block(x)
    assert torch.allclose(f_block, f_inner + x, atol=1e-12, rtol=1e-12)
    assert torch.allclose(cache_block["f"], cache_inner["f"] + x, atol=1e-12, rtol=1e-12)

    r_block = block.residuals(cache_block, (x, y), track_grad=False)
    assert torch.allclose(r_block, y - f_block, atol=1e-12, rtol=1e-12)

    v = torch.linspace(-0.5, 0.5, inner.num_parameters(), device=DEVICE, dtype=DTYPE)
    w = torch.tensor([[0.2, -0.1], [0.0, 0.3], [0.5, -0.4], [0.1, 0.2]], device=DEVICE, dtype=DTYPE)

    assert torch.allclose(block.jvp(cache_block, v), inner.jvp(cache_inner, v), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.vjp(cache_block, w), inner.vjp(cache_inner, w), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.jacobian(cache_block), inner.jacobian(cache_inner), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.diag(cache_block), inner.diag(cache_inner), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.dense(cache_block), inner.dense(cache_inner), atol=1e-12, rtol=1e-12)

    grad_inner = inner.grad(cache_inner)
    grad_block = block.grad(cache_block)
    eye = torch.eye(x.shape[1], device=DEVICE, dtype=DTYPE).expand(x.shape[0], x.shape[1], x.shape[1])
    assert torch.allclose(grad_block, grad_inner + eye, atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.grad_grad(cache_block), inner.grad_grad(cache_inner), atol=1e-12, rtol=1e-12)


def test_resnet_block_matches_dual_inner_ops_and_adds_identity_to_grad():
    initialize_environment(seed=31)

    inner = _make_dual(nx=2, segments=3, nout_mid=4)
    block = ResNetBlockAdaptor(inner)

    x = torch.tensor(
        [[-1.3, 0.2], [-0.6, 1.0], [0.4, -0.7], [1.2, 0.8]],
        device=DEVICE,
        dtype=DTYPE,
    )
    y = torch.tensor(
        [[0.1, -0.4], [0.8, 0.3], [-0.5, 0.6], [1.0, 0.2]],
        device=DEVICE,
        dtype=DTYPE,
    )

    cache_inner = inner.build_cache((x, y))
    cache_block = block.build_cache((x, y))

    f_inner = inner(x)
    f_block = block(x)
    assert torch.allclose(f_block, f_inner + x, atol=1e-12, rtol=1e-12)
    assert torch.allclose(cache_block["f"], cache_inner["f"] + x, atol=1e-12, rtol=1e-12)

    r_block = block.residuals(cache_block, (x, y), track_grad=False)
    assert torch.allclose(r_block, y - f_block, atol=1e-12, rtol=1e-12)

    v = torch.linspace(-0.7, 0.5, inner.num_parameters(), device=DEVICE, dtype=DTYPE)
    w = torch.tensor([[0.3, -0.2], [0.1, 0.4], [-0.6, 0.5], [0.2, -0.1]], device=DEVICE, dtype=DTYPE)
    W4 = torch.zeros(x.shape[0], y.shape[1], x.shape[1], x.shape[1], device=DEVICE, dtype=DTYPE)
    W4[:, 0, 0, 0] = 1.0
    W4[:, 0, 0, 1] = -0.2
    W4[:, 0, 1, 0] = -0.2
    W4[:, 0, 1, 1] = 0.7
    W4[:, 1, 0, 0] = 0.4
    W4[:, 1, 0, 1] = 0.1
    W4[:, 1, 1, 0] = 0.1
    W4[:, 1, 1, 1] = 0.9

    assert torch.allclose(block.jvp(cache_block, v), inner.jvp(cache_inner, v), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.vjp(cache_block, w), inner.vjp(cache_inner, w), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.jacobian(cache_block), inner.jacobian(cache_inner), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.diag(cache_block), inner.diag(cache_inner), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.dense(cache_block), inner.dense(cache_inner), atol=1e-12, rtol=1e-12)
    assert torch.allclose(
        block.grad_analytic_jacobian(x),
        inner.grad_analytic_jacobian(x),
        atol=1e-12,
        rtol=1e-12,
    )
    assert torch.allclose(
        block.residual_hessian_jvp_from_cache(cache_block, v),
        inner.residual_hessian_jvp_from_cache(cache_inner, v),
        atol=1e-12,
        rtol=1e-12,
    )
    for out_dim in range(y.shape[1]):
        assert torch.allclose(
            block.jvp(cache_block, v, out_dim=out_dim),
            inner.jvp(cache_inner, v, out_dim=out_dim),
            atol=1e-12,
            rtol=1e-12,
        )
        assert torch.allclose(
            block.vjp(cache_block, w[:, out_dim], out_dim=out_dim),
            inner.vjp(cache_inner, w[:, out_dim], out_dim=out_dim),
            atol=1e-12,
            rtol=1e-12,
        )
        assert torch.allclose(
            block.jacobian(cache_block, out_dim=out_dim),
            inner.jacobian(cache_inner, out_dim=out_dim),
            atol=1e-12,
            rtol=1e-12,
        )
        assert torch.allclose(
            block.diag(cache_block, out_dim=out_dim),
            inner.diag(cache_inner, out_dim=out_dim),
            atol=1e-12,
            rtol=1e-12,
        )
        assert torch.allclose(
            block.dense(cache_block, out_dim=out_dim),
            inner.dense(cache_inner, out_dim=out_dim),
            atol=1e-12,
            rtol=1e-12,
        )
        assert torch.allclose(
            block.grad(cache_block, out_dim=out_dim),
            inner.grad(cache_inner, out_dim=out_dim)
            + torch.eye(x.shape[1], device=DEVICE, dtype=DTYPE)[out_dim].expand(x.shape[0], x.shape[1]),
            atol=1e-12,
            rtol=1e-12,
        )
        assert torch.allclose(
            block.grad_grad(cache_block, out_dim=out_dim),
            inner.grad_grad(cache_inner, out_dim=out_dim),
            atol=1e-12,
            rtol=1e-12,
        )
    grad_inner = inner.grad(cache_inner)
    grad_block = block.grad(cache_block)
    eye = torch.eye(x.shape[1], device=DEVICE, dtype=DTYPE).expand(x.shape[0], x.shape[1], x.shape[1])
    assert torch.allclose(grad_block, grad_inner + eye, atol=1e-12, rtol=1e-12)
    assert torch.allclose(block.grad_grad(cache_block), inner.grad_grad(cache_inner), atol=1e-12, rtol=1e-12)

    with pytest.raises(RuntimeError, match="shape"):
        inner.grad_grad_analytic_vjp_from_cache(cache_inner, W4[:, :1], out_dim=0)
    with pytest.raises(RuntimeError, match="shape"):
        block.grad_grad_analytic_vjp_from_cache(cache_block, W4[:, :1], out_dim=0)


def test_resnet_block_canonical_init_matches_shifted_single_target():
    initialize_environment(seed=19)

    x = torch.tensor(
        [[-1.1, 0.3], [-0.4, 1.2], [0.6, -0.8], [1.5, 0.9], [0.2, 0.4]],
        device=DEVICE,
        dtype=DTYPE,
    )
    y = torch.tensor(
        [[-0.8, 0.6], [-0.1, 1.4], [1.0, -0.2], [2.0, 1.1], [0.4, 1.0]],
        device=DEVICE,
        dtype=DTYPE,
    )
    segments = [0, 1, 2]

    inner_a = _make_segmented(nx=2, segments=3)
    block = ResNetBlockAdaptor(inner_a)
    opt_a = SimpleNamespace(params=list(block.parameters()), state={})
    canonical_initialize_model(
        block,
        opt_a,
        data=(x, y, None),
        device=DEVICE,
        segments=segments,
        config={"canonical_init_affine_first": True, "canonical_init_ridge": 1.0e-6},
    )

    initialize_environment(seed=19)
    inner_b = _make_segmented(nx=2, segments=3)
    opt_b = SimpleNamespace(params=list(inner_b.parameters()), state={})
    y_shift = y - x
    canonical_initialize_model(
        inner_b,
        opt_b,
        data=(x, y_shift, None),
        device=DEVICE,
        segments=segments,
        config={"canonical_init_affine_first": True, "canonical_init_ridge": 1.0e-6},
    )

    assert torch.allclose(_flat_params(block), _flat_params(inner_b), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block(x), inner_b(x) + x, atol=1e-12, rtol=1e-12)


def test_resnet_block_canonical_init_matches_shifted_dual_target():
    initialize_environment(seed=123)

    x = torch.tensor(
        [
            [-1.4, -0.7],
            [-1.0, 0.3],
            [-0.6, 1.1],
            [-0.2, -1.2],
            [0.1, 0.5],
            [0.4, -0.9],
            [0.8, 1.3],
            [1.2, -0.4],
            [1.5, 0.9],
            [1.8, -1.1],
        ],
        device=DEVICE,
        dtype=DTYPE,
    )
    y = torch.stack(
        [
            torch.sin(1.3 * x[:, 0]) + 0.2 * x[:, 1].square(),
            -0.4 * x[:, 0] + torch.cos(0.7 * x[:, 1]) + 0.1 * x[:, 0] * x[:, 1],
        ],
        dim=1,
    )
    segments = list(range(4))
    config = {
        "canonical_init_affine_first": True,
        "canonical_init_ridge": 1.0e-6,
        "canonical_init_bias_mode": "quantile",
        "canonical_dual_stage0_prior_alpha_scale": 0.1,
        "canonical_dual_stage0_prior_enable_after_accepted": 25,
    }

    inner_a = _make_dual(nx=2, segments=4)
    block = ResNetBlockAdaptor(inner_a)
    opt_a = SimpleNamespace(params=list(block.parameters()), state={})
    canonical_initialize_model(
        block,
        opt_a,
        data=(x, y, None),
        device=DEVICE,
        segments=segments,
        config=config,
    )

    initialize_environment(seed=123)
    inner_b = _make_dual(nx=2, segments=4)
    opt_b = SimpleNamespace(params=list(inner_b.parameters()), state={})
    canonical_initialize_model(
        inner_b,
        opt_b,
        data=(x, y - x, None),
        device=DEVICE,
        segments=segments,
        config=config,
    )

    assert torch.allclose(_flat_params(block), _flat_params(inner_b), atol=1e-12, rtol=1e-12)
    assert torch.allclose(block(x), inner_b(x) + x, atol=1e-12, rtol=1e-12)


def test_resnet_block_preserves_dual_higher_order_parameter_ops():
    initialize_environment(seed=211)

    inner = _make_dual(nx=1, segments=2)
    block = ResNetBlockAdaptor(inner)

    x = torch.tensor(
        [[-1.0], [-0.3], [0.7]],
        device=DEVICE,
        dtype=DTYPE,
    )
    y = torch.zeros_like(x)

    cache_inner = inner.build_cache((x, y))
    cache_block = block.build_cache((x, y))
    v = torch.linspace(-0.4, 0.6, inner.num_parameters(), device=DEVICE, dtype=DTYPE)
    w = torch.tensor([[0.3], [0.2], [-0.5]], device=DEVICE, dtype=DTYPE)

    assert torch.allclose(
        block.grad_grad_analytic_jvp_from_cache(cache_block, v),
        inner.grad_grad_analytic_jvp_from_cache(cache_inner, v),
        atol=1e-12,
        rtol=1e-12,
    )
    assert torch.allclose(
        block.grad_grad_trace_from_cache(cache_block),
        inner.grad_grad_trace_from_cache(cache_inner),
        atol=1e-12,
        rtol=1e-12,
    )
    assert torch.allclose(
        block.grad_grad_trace_analytic_vjp_from_cache(cache_block, w),
        inner.grad_grad_trace_analytic_vjp_from_cache(cache_inner, w),
        atol=1e-12,
        rtol=1e-12,
    )
