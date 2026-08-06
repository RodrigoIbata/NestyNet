# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors.adaptors import SegmentedAdaptor

torch.set_default_dtype(torch.float64)


def _mk_segmented():
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        Nout_size=2,
        Nx_size=3,
        num_segments=7,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    return SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))


def _build_cache(segmented):
    torch.manual_seed(2027)
    x = torch.randn(3, 3, dtype=torch.float64)
    y = torch.zeros(x.shape[0], segmented.base_model.Nout_size, dtype=x.dtype)
    return segmented.build_cache((x, y))


def test_segmented_adaptor_exposes_second_order_jacobian_builders():
    segmented = _mk_segmented()
    cache = _build_cache(segmented)

    J_base = segmented.base_model.grad_grad_analytic_jacobian_from_cache(cache, out_dim=None)
    J_seg = segmented.grad_grad_analytic_jacobian_from_cache(cache, out_dim=None)
    assert torch.allclose(J_seg, J_base, atol=0.0, rtol=0.0)

    J_base_one = segmented.base_model.grad_grad_analytic_jacobian_from_cache(cache, out_dim=1)
    J_seg_one = segmented.grad_grad_analytic_jacobian_from_cache(cache, out_dim=1)
    assert torch.allclose(J_seg_one, J_base_one, atol=0.0, rtol=0.0)

    T_base = segmented.base_model.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=None)
    T_seg = segmented.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=None)
    assert torch.allclose(T_seg, T_base, atol=0.0, rtol=0.0)

    T_base_one = segmented.base_model.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=1)
    T_seg_one = segmented.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=1)
    assert torch.allclose(T_seg_one, T_base_one, atol=0.0, rtol=0.0)
