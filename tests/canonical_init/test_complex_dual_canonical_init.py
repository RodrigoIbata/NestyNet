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
from nestynet.nets.complex_g_model import complex_softplus_branch_distance
from nestynet.optimizer.gauge import GaugeController
from nestynet.training_utils.canonical_init import (
    _hidden_residual_pullback,
    canonical_initialize_model,
)


def _complex_dual(*, dtype=torch.complex128, segments=4, nmid=2, stage1_width=1):
    device = torch.device("cpu")
    model0 = nestynet.nets.NestyNet_Model(
        "Complex_G_Model", nmid, 1, segments, 0.1, dtype, device, seg_width=1
    ).to(dtype)
    model1 = nestynet.nets.NestyNet_Model(
        "Complex_G_Model", 1, nmid, segments, 0.1, dtype, device, seg_width=stage1_width
    ).to(dtype)
    return DualSegmentedAdaptor(
        SegmentedAdaptor(model0, segments=torch.arange(segments), shuffle_parameters=False),
        SegmentedAdaptor(model1, segments=torch.arange(segments), shuffle_parameters=False),
    )


def test_complex_affine_canonical_embedding_is_hermitian_and_branch_safe():
    torch.manual_seed(4)
    dtype = torch.complex128
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "Complex_G_Model", 1, 2, 4, 0.1, dtype, device, seg_width=1
    ).to(dtype)
    base = model.base_model
    base._zero_segments(torch.arange(base.num_segments))
    base.commit_fixed_parameters_to_fit_()

    xr = torch.randn(384, 2, dtype=torch.float64)
    xi = 0.25 * torch.randn(384, 2, dtype=torch.float64)
    x = torch.complex(xr, xi)
    beta = torch.tensor([[1.2 - 0.7j], [-0.4 + 0.9j]], dtype=dtype)
    intercept = torch.tensor([[0.3 + 0.2j]], dtype=dtype)
    y = x @ beta + intercept

    base.canonical_init_affine_ls(
        x,
        y,
        segments=[0, 1, 2],
        ridge=1.0e-12,
        complex_branch_fraction=0.5,
    )

    assert torch.max(torch.abs(model(x) - y)).item() < 1.0e-9
    cache = base.build_cache((x, y), list(range(base.num_segments)))
    assert float(cache["complex_softplus_branch_min"].item()) >= 0.5 * torch.pi - 1.0e-10


def test_hidden_residual_pullback_uses_hermitian_adjoint():
    jacobian = torch.tensor(
        [
            [[1.0 + 2.0j, -0.5 + 0.3j], [0.2 - 0.7j, 1.1 + 0.4j]],
            [[-0.4 + 0.9j, 0.8 - 0.1j], [1.3 + 0.2j, -0.6 + 0.5j]],
        ],
        dtype=torch.complex128,
    )
    residual = torch.tensor(
        [[0.7 - 0.2j, -0.3 + 0.8j], [1.1 + 0.4j, -0.5 - 0.9j]],
        dtype=torch.complex128,
    )
    expected = torch.einsum("boi,bo->bi", jacobian.conj(), residual)
    actual = _hidden_residual_pullback(jacobian, residual)
    assert torch.allclose(actual, expected, rtol=1.0e-13, atol=1.0e-13)


def test_complex_dual_canonical_init_is_finite_branch_safe_and_gauge_balanced():
    torch.manual_seed(42)
    dtype = torch.complex64
    segments = 8
    adapt = _complex_dual(dtype=dtype, segments=segments, nmid=3, stage1_width=3)
    adapt.configure_complex_branch_guard(enabled=True, margin=5.0e-2)
    adapt.configure_hidden_scaling_gauge(enabled=True, target_rms=1.0)

    x = torch.linspace(0.0, 2.0 * torch.pi, 512, dtype=torch.float32).unsqueeze(1).to(dtype)
    y = torch.exp(1j * x) + 0.25j * torch.sin(2.0 * x)
    optimizer = SimpleNamespace(params=list(adapt.parameters()), state={})
    objective_pre = torch.abs(adapt(x) - y).square().sum().item()

    info = canonical_initialize_model(
        adapt,
        optimizer,
        data=(x, y, None),
        segments=list(range(segments)),
        config={
            "canonical_init_affine_first": True,
            "canonical_init_ridge": 1.0e-6,
            "canonical_complex_branch_fraction": 0.5,
        },
    )

    objective_post = torch.abs(adapt(x) - y).square().sum().item()
    cache = adapt.build_cache((x, y))
    assert info["hidden_scaling_gauge_retracted"] is True
    assert objective_post < 0.01 * objective_pre
    assert torch.isfinite(adapt(x).real).all()
    assert torch.isfinite(adapt(x).imag).all()
    assert cache["complex_branch_guard"]["safe"] is True
    assert cache["complex_branch_guard"]["minimum_margin"] >= 0.5 * torch.pi - 2.0e-5

    base0 = adapt.stage0.base_model
    for hidden_idx in range(3):
        amplitudes = torch.cat(
            [piece.view(3, 1)[hidden_idx].reshape(-1) for piece in base0.a_pieces_fixed]
        )
        assert amplitudes.abs().square().mean().sqrt().item() == pytest.approx(1.0, rel=2.0e-6)
        anchor = amplitudes[amplitudes.abs().argmax()]
        assert abs(float(anchor.imag.item())) < 2.0e-6
        assert float(anchor.real.item()) > 0.0


def test_hidden_scaling_gauge_retraction_preserves_composite_function():
    torch.manual_seed(9)
    adapt = _complex_dual(dtype=torch.complex128, segments=4, nmid=2, stage1_width=2)
    adapt.configure_hidden_scaling_gauge(enabled=True, target_rms=1.0, tolerance=1.0e-12)
    x = torch.linspace(-0.2, 0.2, 97, dtype=torch.float64).unsqueeze(1).to(torch.complex128)
    before = adapt(x).detach().clone()

    assert adapt.retract_hidden_scaling_gauge_() is True
    after = adapt(x).detach()
    assert torch.allclose(after, before, rtol=2.0e-12, atol=2.0e-12)
    assert adapt.retract_hidden_scaling_gauge_() is False


def test_complex_softplus_branch_distance_and_dual_guard():
    z = torch.tensor(
        [0.0 + 0.0j, 0.2 + 1j * torch.pi, -3.0 + 1j * torch.pi, 1.0 + 0.0j],
        dtype=torch.complex128,
    )
    distance = complex_softplus_branch_distance(z)
    expected = torch.tensor([torch.pi, 0.0, 3.0, torch.pi], dtype=torch.float64)
    assert torch.allclose(distance, expected, rtol=0.0, atol=1.0e-12)

    adapt = _complex_dual(dtype=torch.complex128, segments=2, nmid=1, stage1_width=1)
    adapt.configure_complex_branch_guard(enabled=True, margin=0.1)
    base0 = adapt.stage0.base_model
    base1 = adapt.stage1.base_model
    base0._zero_segments(torch.arange(base0.num_segments))
    base0.commit_fixed_parameters_to_fit_()
    base1._zero_segments(torch.arange(base1.num_segments))
    base1.set_segment_parameters(
        0,
        a=torch.tensor([1.0 + 0.0j], dtype=torch.complex128),
        b=torch.tensor([0.2 + 1j * torch.pi], dtype=torch.complex128),
        K=torch.tensor([0.0 + 0.0j], dtype=torch.complex128),
    )
    x = torch.zeros(8, 1, dtype=torch.complex128)
    y = torch.zeros(8, 1, dtype=torch.complex128)
    cache = adapt.build_cache((x, y))
    assert cache["complex_branch_guard"]["safe"] is False
    with pytest.raises(FloatingPointError, match="branch guard rejected"):
        adapt.residuals(cache, (x, y))


def test_dual_track_grad_rebuilds_graph_from_nograd_cache():
    torch.manual_seed(17)
    adapt = _complex_dual(dtype=torch.complex128, segments=3, nmid=2, stage1_width=2)
    x = torch.linspace(-0.5, 0.5, 31, dtype=torch.float64).unsqueeze(1).to(torch.complex128)
    y = torch.exp(0.4j * x)

    with torch.no_grad():
        cache = adapt.build_cache((x, y))
    assert cache["f"].requires_grad is False

    residual = adapt.residuals(cache, (x, y), track_grad=True)
    assert residual.requires_grad is True
    assert torch.allclose(residual.detach(), y - cache["f"], rtol=1.0e-14, atol=1.0e-14)
    loss = residual.abs().square().sum()
    gradients = torch.autograd.grad(loss, tuple(adapt.parameters()), allow_unused=True)
    live_gradients = [gradient for gradient in gradients if gradient is not None]
    assert live_gradients
    assert all(torch.isfinite(gradient.real).all() for gradient in live_gradients)
    assert all(torch.isfinite(gradient.imag).all() for gradient in live_gradients)


def test_gauge_controller_runs_provider_post_accept_retractions_once():
    class Provider:
        def __init__(self):
            self.calls = 0

        def after_accepted_step_(self):
            self.calls += 1
            return True

    provider = Provider()
    optimizer = SimpleNamespace(
        residual_modules=[SimpleNamespace(providers=[provider])],
        state={},
        spla_enable=False,
        LM_strategy="direct_solve",
        spla_gauge_refresh_each_accept=True,
    )
    controller = GaugeController(optimizer)
    assert controller.after_step(accepted=False) is False
    assert provider.calls == 0
    assert controller.after_step(accepted=True) is True
    assert provider.calls == 1
    assert optimizer.state["provider_post_accept_changed"] is True
