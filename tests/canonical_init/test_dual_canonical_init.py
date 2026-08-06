# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from types import SimpleNamespace

import pytest
import torch

import nestynet
from nestynet.adaptors import DualSegmentedAdaptor, SegmentedAdaptor
from nestynet.default_setup import initialize_environment
from nestynet.training_utils.canonical_init import (
    _extract_hidden_residual_features,
    canonical_initialize_model,
)

DTYPE = torch.float64
DEVICE = torch.device("cpu")


class _FakeGradModel:
    def __init__(self, jacobian: torch.Tensor) -> None:
        self._jacobian = torch.as_tensor(jacobian, device=DEVICE, dtype=DTYPE)

    def grad(self, _h) -> torch.Tensor:
        return self._jacobian


def _cosine_abs(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
    lhs_v = torch.as_tensor(lhs, device=DEVICE, dtype=DTYPE).reshape(-1)
    rhs_v = torch.as_tensor(rhs, device=DEVICE, dtype=DTYPE).reshape(-1)
    denom = torch.linalg.vector_norm(lhs_v) * torch.linalg.vector_norm(rhs_v)
    if float(denom.item()) <= 0.0:
        return 0.0
    return float(torch.abs(torch.dot(lhs_v, rhs_v) / denom).item())


def test_extract_hidden_residual_features_can_residualize_before_svd():
    x = torch.linspace(-1.5, 1.5, 17, device=DEVICE, dtype=DTYPE).unsqueeze(-1)
    x_lin = x[:, 0]
    x_quad = x_lin.square() - x_lin.square().mean()

    hidden_signal = torch.stack([12.0 * x_lin, x_quad], dim=1)
    h = hidden_signal.clone()
    jacobian = hidden_signal.unsqueeze(1)
    output_residual = torch.ones(x.shape[0], 1, device=DEVICE, dtype=DTYPE)

    out = _extract_hidden_residual_features(
        x,
        h,
        output_residual,
        sigma=None,
        model2=_FakeGradModel(jacobian),
        n_extra=1,
        ridge=1.0e-6,
        dtype=DTYPE,
        residualize_before_svd=True,
    )

    feature = out[:, 0]
    assert float(torch.linalg.vector_norm(feature).item()) > 1.0
    assert _cosine_abs(feature, x_lin) < 1.0e-3
    assert _cosine_abs(feature, x_quad) > 0.99


def test_dual_canonical_init_emits_segment_metadata_for_lift_and_enrichment():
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
    y = (
        torch.sin(1.3 * x[:, :1])
        + 0.35 * x[:, 1:2].square()
        + 0.15 * x[:, :1] * x[:, 1:2]
    )

    num_segments = 4
    nout_mid = int(x.shape[1]) + 2
    model1 = nestynet.nets.NestyNet_Model(
        "G_Model",
        nout_mid,
        int(x.shape[1]),
        num_segments,
        0.1,
        DTYPE,
        DEVICE,
        seg_width=1,
    ).to(DEVICE).to(DTYPE)
    model2 = nestynet.nets.NestyNet_Model(
        "G_Model",
        1,
        nout_mid,
        num_segments,
        0.1,
        DTYPE,
        DEVICE,
    ).to(DEVICE).to(DTYPE)
    adapt = DualSegmentedAdaptor(
        SegmentedAdaptor(model1, segments=torch.arange(num_segments), block_size_target=None, shuffle_parameters=False),
        SegmentedAdaptor(model2, segments=torch.arange(num_segments), block_size_target=None, shuffle_parameters=False),
    )
    optimizer = SimpleNamespace(params=list(adapt.parameters()), state={})

    info = canonical_initialize_model(
        adapt,
        optimizer,
        data=(x, y, None),
        device=DEVICE,
        segments=list(range(num_segments)),
        config={
            "canonical_init_affine_first": True,
            "canonical_init_ridge": 1.0e-6,
            "canonical_init_bias_mode": "quantile",
            "canonical_dual_stage0_prior_alpha_scale": 0.1,
            "canonical_dual_stage0_prior_enable_after_accepted": 25,
        },
    )

    reserved = info["stage0_hidden_enrichment"]["reserved_segments"]
    enriched = [int(row["segment"]) for row in info["stage0_hidden_enrichment"]["segments"]]
    alpha_scale = info["evidence_prior_alpha_scale_by_segment"]
    enable_after = info["evidence_prior_enable_after_step_by_segment"]
    family_group = info["evidence_prior_family_group"]
    recapture = set(int(v) for v in info["evidence_prior_recapture_on_enable"])

    assert reserved == [0, 1]
    assert enriched
    assert recapture == set(enriched)

    for seg in reserved:
        assert alpha_scale[int(seg)] == pytest.approx(0.1)
        assert enable_after[int(seg)] == 0
        assert family_group[int(seg)] == "stage0_lift"

    for seg in enriched:
        assert alpha_scale[int(seg)] == pytest.approx(0.1)
        assert enable_after[int(seg)] == 25
        assert family_group[int(seg)] == "stage0_enriched"

    for seg in range(num_segments):
        stage1_seg = num_segments + seg
        assert alpha_scale[int(stage1_seg)] == pytest.approx(1.0)
        assert enable_after[int(stage1_seg)] == 0
        assert family_group[int(stage1_seg)] == "stage1"

    metrics = info["_canonical_metrics"]
    assert metrics["stage0_hidden_signal_residualize_before_svd"] is False
