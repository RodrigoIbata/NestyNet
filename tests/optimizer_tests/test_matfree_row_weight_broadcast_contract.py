# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Contracts for tensor row metrics in the matrix-free normal operator."""

import pytest
import torch

from nestynet.optimizer.gauss_newton_ops import MatFreeJTJ

DTYPE = torch.float64


class _MatrixResidualProvider(torch.nn.Module):
    """Small analytic provider whose residual products retain a row matrix."""

    def __init__(self, jacobian: torch.Tensor):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(jacobian.shape[-1], dtype=DTYPE))
        self.register_buffer("jacobian", jacobian)
        self.last_cotangent = None

    def jvp(self, _cache, direction, out_dim=None):
        product = torch.einsum("brp,p->br", self.jacobian, direction)
        return product if out_dim is None else product[..., out_dim]

    def vjp(self, _cache, cotangent, out_dim=None):
        self.last_cotangent = cotangent.detach().clone()
        if out_dim is None:
            return torch.einsum("brp,br->p", self.jacobian, cotangent)
        return torch.einsum("bp,b->p", self.jacobian[:, out_dim], cotangent)


class _AutogradMatrixResidualProvider(torch.nn.Module):
    def __init__(self, parameter_count: int):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(parameter_count, dtype=DTYPE))

    def forward(self, jacobian):
        return torch.einsum("brp,p->br", jacobian, self.theta)


def _residual_fn(_parameters, model_fn, data, track_grad=False):
    del track_grad
    jacobian, target, *_ = data
    return model_fn(jacobian) - target


def _weight_case(weight_shape):
    exact_weight = torch.tensor(
        [[0.5, 1.1], [1.7, 0.8], [1.3, 2.2], [0.6, 1.9]],
        dtype=DTYPE,
    )
    if weight_shape == "flat":
        return exact_weight.reshape(-1), exact_weight
    if weight_shape == "rows":
        row_weight = torch.tensor([0.5, 1.7, 1.3, 0.6], dtype=DTYPE)
        return row_weight, row_weight[:, None].expand_as(exact_weight)
    return exact_weight, exact_weight


@pytest.mark.parametrize("weight_shape", ["flat", "rows", "exact"])
def test_matfree_tensor_row_weights_broadcast_once(weight_shape):
    batch_size, residual_width, parameter_count = 4, 2, 3
    jacobian = torch.arange(
        1,
        batch_size * residual_width * parameter_count + 1,
        dtype=DTYPE,
    ).reshape(batch_size, residual_width, parameter_count) / 10.0
    provider = _MatrixResidualProvider(jacobian)
    row_weight, expanded_weight = _weight_case(weight_shape)

    cache = {
        "SegmentedModel": False,
        "S": 1,
        "Pseg": parameter_count,
        "x": torch.zeros(batch_size, 1, dtype=DTYPE),
        "y": torch.zeros(batch_size, residual_width, dtype=DTYPE),
        "row_weight": row_weight,
        # A tensor row metric owns the weighting; this scalar must not be
        # multiplied as well.
        "row_weight_scalar": 13.0,
    }
    operator = MatFreeJTJ(cache, provider, residual_fn=None, out_dim=None, dtype=DTYPE)
    direction = torch.tensor([0.3, -0.7, 1.2], dtype=DTYPE)

    unweighted_product = torch.einsum("brp,p->br", jacobian, direction)
    expected_cotangent = expanded_weight * unweighted_product
    expected = torch.einsum("brp,br->p", jacobian, expected_cotangent)
    expected_diag = torch.einsum(
        "brp,br,brp->p", jacobian, expanded_weight, jacobian
    )

    actual = operator.matvec(direction)

    torch.testing.assert_close(provider.last_cotangent, expected_cotangent)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(operator.diag(), expected_diag)


@pytest.mark.parametrize("weight_shape", ["flat", "rows", "exact"])
def test_matfree_autograd_row_weights_broadcast_once(weight_shape):
    batch_size, residual_width, parameter_count = 4, 2, 3
    jacobian = torch.arange(
        1,
        batch_size * residual_width * parameter_count + 1,
        dtype=DTYPE,
    ).reshape(batch_size, residual_width, parameter_count) / 10.0
    provider = _AutogradMatrixResidualProvider(parameter_count)
    row_weight, expanded_weight = _weight_case(weight_shape)
    cache = {
        "SegmentedModel": False,
        "S": 1,
        "Pseg": parameter_count,
        "x": jacobian,
        "y": torch.zeros(batch_size, residual_width, dtype=DTYPE),
        "row_weight": row_weight,
        "row_weight_scalar": 13.0,
    }
    operator = MatFreeJTJ(
        cache,
        provider,
        residual_fn=_residual_fn,
        out_dim=None,
        dtype=DTYPE,
    )
    direction = torch.tensor([0.3, -0.7, 1.2], dtype=DTYPE)
    expected_normal = torch.einsum(
        "brp,br,brq->pq", jacobian, expanded_weight, jacobian
    )

    torch.testing.assert_close(operator.matvec(direction), expected_normal @ direction)
    torch.testing.assert_close(operator.diag(), expected_normal.diagonal())


@pytest.mark.parametrize("product_path", ["analytic", "autograd"])
@pytest.mark.parametrize("weight_shape", ["flat", "rows"])
def test_matfree_selected_output_disambiguates_flat_and_row_weights(
    product_path,
    weight_shape,
):
    batch_size, residual_width, parameter_count = 4, 2, 3
    jacobian = torch.arange(
        1,
        batch_size * residual_width * parameter_count + 1,
        dtype=DTYPE,
    ).reshape(batch_size, residual_width, parameter_count) / 10.0
    row_weight, expanded_weight = _weight_case(weight_shape)
    selected_output = 1
    if product_path == "analytic":
        provider = _MatrixResidualProvider(jacobian)
        residual_fn = None
        x = torch.zeros(batch_size, 1, dtype=DTYPE)
    else:
        provider = _AutogradMatrixResidualProvider(parameter_count)
        residual_fn = _residual_fn
        x = jacobian
    cache = {
        "SegmentedModel": False,
        "S": 1,
        "Pseg": parameter_count,
        "x": x,
        "y": torch.zeros(batch_size, residual_width, dtype=DTYPE),
        "row_weight": row_weight,
        "row_weight_scalar": 13.0,
    }
    operator = MatFreeJTJ(
        cache,
        provider,
        residual_fn=residual_fn,
        out_dim=selected_output,
        dtype=DTYPE,
    )
    selected_jacobian = jacobian[:, selected_output]
    expected_normal = selected_jacobian.mT @ (
        expanded_weight[:, selected_output, None] * selected_jacobian
    )
    direction = torch.tensor([0.3, -0.7, 1.2], dtype=DTYPE)

    torch.testing.assert_close(operator.matvec(direction), expected_normal @ direction)
    torch.testing.assert_close(operator.diag(), expected_normal.diagonal())
