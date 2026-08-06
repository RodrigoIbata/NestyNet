# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.default_setup import dtype, initialize_environment


def _linear_refinement_result(model_name):
    initialize_environment(seed=21)
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(model_name, 1, 6, 4, 0.1, dtype, device)
    x = torch.randn(20, 6, dtype=dtype, device=device)
    y = torch.exp(-0.5 * (x * x).sum(dim=1, keepdim=True))
    loader = DataLoader(TensorDataset(x, y), batch_size=x.shape[0], shuffle=False)
    provider = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(model.base_model.num_segments, device=device),
        block_size_target=None,
    )
    residuals = nestynet.optimizer.ResidualsModule([provider], loader, device)
    idx, vals = provider.linear_refinement([residuals], device=device, lam_LM=1.0e-3, ridge_val=1.0e-10)
    return model.base_model, x, y, idx, vals


def test_t_model_linear_refinement_uses_actual_a_width_not_seg_width():
    base, _, _, idx, vals = _linear_refinement_result("T_Model")
    expected = base.Nout_size * base.Na * base.num_segments
    assert expected == base.num_segments
    assert idx.shape == (expected,)
    assert vals.shape == (expected,)


def test_p_model_linear_refinement_uses_actual_a_width_not_seg_width():
    base, _, _, idx, vals = _linear_refinement_result("P_Model")
    expected = base.Nout_size * base.Na * base.num_segments
    assert expected == base.num_segments
    assert idx.shape == (expected,)
    assert vals.shape == (expected,)


def test_t_model_linear_refinement_returns_simplex_optimum_logits():
    base, x, y, _, vals = _linear_refinement_result("T_Model")
    G = base._canonical_pdf_evaluate_components(x, torch.arange(base.num_segments))
    expected_alpha = base._canonical_pdf_simplex_weight_refit(G, y, torch.ones_like(y), ridge=1.0e-10)
    actual_alpha = torch.softmax(vals, dim=0)
    assert torch.allclose(actual_alpha, expected_alpha, atol=1.0e-10, rtol=1.0e-10)
    assert torch.allclose(vals.mean(), torch.zeros((), dtype=vals.dtype), atol=1.0e-12)


def test_p_model_linear_refinement_returns_simplex_optimum_logits():
    base, x, y, _, vals = _linear_refinement_result("P_Model")
    G = base._canonical_pdf_evaluate_components(x, torch.arange(base.num_segments))
    expected_alpha = base._canonical_pdf_simplex_weight_refit(G, y, torch.ones_like(y), ridge=1.0e-10)
    actual_alpha = torch.softmax(vals, dim=0)
    assert torch.allclose(actual_alpha, expected_alpha, atol=1.0e-10, rtol=1.0e-10)
    assert torch.allclose(vals.mean(), torch.zeros((), dtype=vals.dtype), atol=1.0e-12)
