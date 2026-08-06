# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import inspect
import math

import pytest
import torch

import nestynet
from nestynet.adaptors import (
    LinearJetCoefficients,
    LinearJetPDESegmentedAdaptor,
    PDESegmentedAdaptor,
    assert_residual_linearization,
    audit_residual_linearization,
)
from nestynet.adaptors.linearization_audit import _normal_metric
from nestynet.optimizer.gauss_newton_ops import MatFreeJTJ

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def _segmented(nx: int, *, segments: int = 2):
    torch.manual_seed(771)
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, nx, segments, 0.12, DTYPE, DEVICE
    ).to(DEVICE).to(DTYPE)
    adaptor = nestynet.adaptors.SegmentedAdaptor(
        model, segments=torch.arange(segments, device=DEVICE)
    )
    return model, adaptor


def _fixed_cache_factory(provider, x: torch.Tensor, xbc: torch.Tensor | None = None):
    provider._x = x
    provider._xbc = xbc
    return lambda: provider.build_cache(data=None)


def _variable_coefficients(x: torch.Tensor) -> LinearJetCoefficients:
    a0 = 0.25 + x[:, :1].square()
    a1 = torch.stack((0.3 + x[:, 1], -0.2 + 0.5 * x[:, 0]), dim=-1)
    A2 = x.new_zeros(x.size(0), 2, 2)
    A2[:, 0, 0] = 1.1 + 0.2 * x[:, 0]
    A2[:, 1, 1] = -0.7 + 0.1 * x[:, 1]
    A2[:, 0, 1] = 0.35
    A2[:, 1, 0] = 0.35
    forcing = torch.sin(x[:, :1]) - 0.4 * x[:, 1:2]
    return LinearJetCoefficients(a0=a0, a1=a1, A2=A2, forcing=forcing)


def test_linear_jet_residual_and_full_linearization_contract():
    model, segmented = _segmented(2, segments=2)
    x = torch.tensor(
        [[-0.7, -0.2], [-0.3, 0.6], [0.0, -0.4], [0.35, 0.1], [0.8, 0.55]],
        dtype=DTYPE,
    )
    xbc = torch.tensor([[-1.0, -0.5], [1.0, 0.25], [0.2, -1.0]], dtype=DTYPE)
    provider = LinearJetPDESegmentedAdaptor(
        segmented,
        coefficient_fn=_variable_coefficients,
        n_collocation=x.size(0),
        n_bc=xbc.size(0),
        bc_points=xbc,
        pde_weight=1.7,
        bc_weight=0.6,
        dtype=DTYPE,
    )
    cache_factory = _fixed_cache_factory(provider, x, xbc)
    cache = cache_factory()

    coeffs = _variable_coefficients(x)
    with torch.no_grad():
        u = model(x)
        grad = segmented.grad(x)
        hessian = segmented.grad_grad(x)
        pde = (
            coeffs.a0 * u
            + (coeffs.a1.unsqueeze(1) * grad).sum(dim=-1)
            + (coeffs.A2.unsqueeze(1) * hessian).sum(dim=(-1, -2))
            - coeffs.forcing
        )
        expected = torch.cat(
            [1.7 * pde.reshape(-1), -0.6 * model(xbc).reshape(-1)]
        )
    assert torch.allclose(cache["r"], expected, atol=2e-12, rtol=2e-12)

    report = assert_residual_linearization(
        provider,
        cache_factory=cache_factory,
        cache=cache,
        trials=2,
        seed=19,
        full_normal_max_params=256,
        fd_rtol=2e-5,
        fd_atol=2e-7,
        adjoint_rtol=2e-11,
        normal_rtol=2e-11,
    )
    assert report.state_restored
    assert set(report.fd_by_group) == {"pde", "bc"}


class _WrongAnisotropicProvider(PDESegmentedAdaptor):
    def pde_residual(self, x, model_cache):
        hessian = self.base_model.grad_grad(x)
        return hessian[:, :, 0, 0] + 2.0 * hessian[:, :, 1, 1]


def test_residual_audit_catches_override_with_inherited_laplacian_jacobian():
    _model, segmented = _segmented(2, segments=2)
    x = torch.tensor(
        [[-0.8, -0.1], [-0.2, 0.55], [0.15, -0.45], [0.65, 0.3]], dtype=DTYPE
    )
    provider = _WrongAnisotropicProvider(
        segmented, n_collocation=x.size(0), n_bc=0, pde_weight=1.0, dtype=DTYPE
    )
    cache_factory = _fixed_cache_factory(provider, x)
    report = audit_residual_linearization(
        provider,
        cache_factory=cache_factory,
        trials=1,
        seed=23,
        full_normal_max_params=0,
    )
    assert report.fd_by_group["pde"].relative > 1e-3
    assert report.state_restored
    with pytest.raises(AssertionError, match="pde FD/JVP"):
        assert_residual_linearization(
            provider,
            cache_factory=cache_factory,
            trials=1,
            seed=23,
            full_normal_max_params=0,
        )


class _LegacyPoissonProvider(PDESegmentedAdaptor):
    def __init__(self, kernel, source, **kwargs):
        super().__init__(kernel, **kwargs)
        self.source = source

    def pde_residual(self, x, model_cache):
        return self.Kern.tr_val(model_cache) - self.source(x)


def test_five_dimensional_poisson_regression_matches_legacy_laplacian_path():
    _model, segmented = _segmented(5, segments=2)
    x = torch.linspace(-0.9, 0.9, 30, dtype=DTYPE).reshape(6, 5)
    xbc = torch.stack((torch.zeros(5, dtype=DTYPE), torch.ones(5, dtype=DTYPE)))

    def source(points):
        return -0.25 * math.pi**2 * torch.sin(0.5 * math.pi * points).sum(dim=1, keepdim=True)

    common = dict(
        n_collocation=x.size(0),
        n_bc=xbc.size(0),
        bc_points=xbc,
        pde_weight=0.8,
        bc_weight=1.3,
        dtype=DTYPE,
    )
    legacy = _LegacyPoissonProvider(segmented, source, **common)
    linear = LinearJetPDESegmentedAdaptor(
        segmented,
        coefficient_fn=lambda points: LinearJetCoefficients(A2=1.0, forcing=source(points)),
        **common,
    )
    legacy_factory = _fixed_cache_factory(legacy, x, xbc)
    linear_factory = _fixed_cache_factory(linear, x, xbc)
    legacy_cache = legacy_factory()
    linear_cache = linear_factory()
    assert torch.allclose(linear_cache["r"], legacy_cache["r"], atol=1e-12, rtol=1e-12)

    P = linear.num_parameters()
    generator = torch.Generator().manual_seed(91)
    direction = torch.randn(P, generator=generator, dtype=DTYPE)
    cotangent = torch.randn(linear_cache["r"].numel(), generator=generator, dtype=DTYPE)
    assert torch.allclose(
        linear.jvp(linear_cache, direction), legacy.jvp(legacy_cache, direction), atol=2e-11, rtol=2e-11
    )
    assert torch.allclose(
        linear.vjp(linear_cache, cotangent), legacy.vjp(legacy_cache, cotangent), atol=2e-11, rtol=2e-11
    )
    assert torch.allclose(
        linear.dense(linear_cache), legacy.dense(legacy_cache), atol=2e-11, rtol=2e-11
    )
    assert torch.allclose(
        linear.diag(linear_cache), legacy.diag(legacy_cache), atol=2e-11, rtol=2e-11
    )


def test_matrix_free_operator_uses_pde_jvp_vjp_not_value_fastpath():
    _model, segmented = _segmented(2, segments=2)
    x = torch.tensor(
        [[-0.6, -0.3], [-0.1, 0.4], [0.25, -0.5], [0.7, 0.2]], dtype=DTYPE
    )
    provider = LinearJetPDESegmentedAdaptor(
        segmented,
        coefficient_fn=_variable_coefficients,
        n_collocation=x.size(0),
        n_bc=0,
        pde_weight=1.0,
        dtype=DTYPE,
    )
    cache = _fixed_cache_factory(provider, x)()
    operator = MatFreeJTJ(
        cache,
        provider,
        residual_fn=None,
        out_dim=0,
        dtype=DTYPE,
        dimension_map=None,
        global_map=None,
    )
    dense = provider.dense(cache)
    P = int(cache["S"] * cache["Pseg"])
    generator = torch.Generator().manual_seed(111)
    direction = torch.randn(P, generator=generator, dtype=DTYPE)
    directions = torch.randn(P, 3, generator=generator, dtype=DTYPE)
    assert torch.allclose(operator.matvec(direction), dense @ direction, atol=2e-10, rtol=2e-10)
    assert torch.allclose(operator.matmat(directions), dense @ directions, atol=2e-10, rtol=2e-10)


def test_dense_and_diagonal_apply_each_row_weight_once():
    _model, segmented = _segmented(2)
    points = torch.tensor(
        [[-0.4, -0.2], [0.0, 0.3], [0.45, -0.1]], dtype=DTYPE
    )
    boundary = torch.tensor([[-0.8, 0.1], [0.9, -0.3]], dtype=DTYPE)
    provider = LinearJetPDESegmentedAdaptor(
        segmented,
        coefficient_fn=_variable_coefficients,
        n_collocation=points.size(0),
        n_bc=boundary.size(0),
        bc_points=boundary,
        pde_weight=0.7,
        bc_weight=1.2,
        dtype=DTYPE,
    )
    weights = torch.tensor([0.2, 1.0, 1.7, 0.6, 2.1], dtype=DTYPE)

    def weighted_cache():
        cache = _fixed_cache_factory(provider, points, boundary)()
        cache["sample_weights"] = weights
        return cache

    cache = weighted_cache()
    jacobian = provider.jacobian(cache)
    expected = jacobian.mH @ (weights[:, None] * jacobian)
    torch.testing.assert_close(provider.dense(cache), expected, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        provider.diag(cache), expected.diagonal(), atol=2e-12, rtol=2e-12
    )
    assert_residual_linearization(
        provider,
        cache=cache,
        cache_factory=weighted_cache,
        trials=1,
        seed=19,
    )

    def importance_cache():
        cache = _fixed_cache_factory(provider, points, boundary)()
        cache["importance_weights"] = weights
        return cache

    assert_residual_linearization(
        provider,
        cache=importance_cache(),
        cache_factory=importance_cache,
        trials=1,
        seed=20,
    )


def test_audit_normal_metric_matches_optimizer_precedence_and_composition():
    residual = torch.zeros(2, 1, dtype=DTYPE)
    sample = torch.tensor([2.0, 3.0], dtype=DTYPE)
    importance = torch.tensor([5.0, 7.0], dtype=DTYPE)

    combined, combined_cache = _normal_metric(
        {"sample_weights": sample, "importance_weights": importance}, residual
    )
    torch.testing.assert_close(combined, sample * importance)
    torch.testing.assert_close(
        combined_cache["sample_weights"].reshape(-1), sample * importance
    )

    tensor_override, _ = _normal_metric(
        {
            "sample_weights": sample,
            "importance_weights": importance,
            "row_weight": torch.tensor([11.0, 13.0], dtype=DTYPE),
        },
        residual,
    )
    torch.testing.assert_close(
        tensor_override, torch.tensor([11.0, 13.0], dtype=DTYPE)
    )

    scalar_override, _ = _normal_metric(
        {
            "sample_weights": sample,
            "importance_weights": importance,
            "row_weight_scalar": 17.0,
        },
        residual,
    )
    torch.testing.assert_close(scalar_override, torch.full((2,), 17.0, dtype=DTYPE))


def test_complex_value_coefficient_obeys_the_hermitian_adjoint_contract():
    torch.manual_seed(772)
    model = nestynet.nets.NestyNet_Model(
        "Complex_G_Model", 1, 1, 1, 0.15, torch.complex128, DEVICE
    )
    segmented = nestynet.adaptors.SegmentedAdaptor(
        model, segments=torch.arange(1, device=DEVICE)
    )
    points = torch.tensor([[-0.4], [0.1], [0.65]], dtype=torch.complex128)
    boundary = torch.tensor([[-0.8], [0.9]], dtype=torch.complex128)
    provider = LinearJetPDESegmentedAdaptor(
        segmented,
        coefficient_fn=lambda _x: LinearJetCoefficients(a0=1.0 + 0.2j),
        n_collocation=points.size(0),
        n_bc=boundary.size(0),
        bc_points=boundary,
        pde_weight=0.7,
        bc_weight=1.1,
        dtype=torch.complex128,
    )
    cache = _fixed_cache_factory(provider, points, boundary)()
    generator = torch.Generator().manual_seed(773)
    direction = torch.randn(
        provider.num_parameters(), generator=generator, dtype=torch.complex128
    )
    cotangent = torch.randn(
        cache["r"].numel(), generator=generator, dtype=torch.complex128
    )

    jvp = provider.jvp(cache, v=direction).reshape(-1)
    vjp = provider.vjp(cache, v=cotangent).reshape(-1)
    torch.testing.assert_close(
        torch.vdot(jvp, cotangent),
        torch.vdot(direction, vjp),
        atol=2e-11,
        rtol=2e-11,
    )
    torch.testing.assert_close(
        provider.vjp(cache, v=jvp).reshape(-1),
        provider.dense(cache) @ direction,
        atol=2e-11,
        rtol=2e-11,
    )


def test_composite_linear_jet_curvature_falls_back_to_residual_vjps():
    def stage(inputs, outputs):
        model = nestynet.nets.NestyNet_Model(
            "G_Model", outputs, inputs, 1, 0.12, DTYPE, DEVICE
        )
        return nestynet.adaptors.SegmentedAdaptor(
            model, segments=torch.arange(1, device=DEVICE)
        )

    dual = nestynet.adaptors.DualSegmentedAdaptor(stage(2, 2), stage(2, 1))
    points = torch.tensor(
        [[-0.4, 0.2], [0.1, -0.3], [0.65, 0.45]], dtype=DTYPE
    )
    provider = LinearJetPDESegmentedAdaptor(
        dual,
        coefficient_fn=lambda _x: LinearJetCoefficients(a0=0.4, A2=0.7),
        n_collocation=points.size(0),
        n_bc=0,
        dtype=DTYPE,
    )
    cache = _fixed_cache_factory(provider, points)()
    weights = torch.tensor([0.3, 1.1, 1.8], dtype=DTYPE)
    cache["sample_weights"] = weights
    eye = torch.eye(provider.num_parameters(), dtype=DTYPE)
    jacobian = torch.stack(
        [provider.jvp(cache, v=column).reshape(-1) for column in eye], dim=1
    )
    expected = jacobian.mH @ (weights[:, None] * jacobian)

    torch.testing.assert_close(provider.jacobian(cache), jacobian)
    torch.testing.assert_close(provider.dense(cache), expected)
    torch.testing.assert_close(provider.diag(cache), expected.diagonal())

    gradient_provider = LinearJetPDESegmentedAdaptor(
        dual,
        coefficient_fn=lambda x: LinearJetCoefficients(
            a1=x.new_tensor([0.2, -0.3])
        ),
        n_collocation=points.size(0),
        n_bc=0,
        dtype=DTYPE,
    )
    gradient_cache = _fixed_cache_factory(gradient_provider, points)()
    with pytest.raises(NotImplementedError, match="composite kernels"):
        gradient_provider.jvp(
            gradient_cache,
            v=torch.zeros(gradient_provider.num_parameters(), dtype=DTYPE),
        )


def test_audit_restores_parameters_when_cache_rebuild_raises():
    _model, segmented = _segmented(2)
    points = torch.tensor([[-0.4, 0.2], [0.35, -0.1]], dtype=DTYPE)
    provider = LinearJetPDESegmentedAdaptor(
        segmented,
        coefficient_fn=_variable_coefficients,
        n_collocation=points.size(0),
        n_bc=0,
        dtype=DTYPE,
    )
    cache = _fixed_cache_factory(provider, points)()
    before = torch.nn.utils.parameters_to_vector(provider.parameters()).detach().clone()

    def fail_rebuild():
        raise RuntimeError("deliberate rebuild failure")

    with pytest.raises(RuntimeError, match="deliberate rebuild failure"):
        audit_residual_linearization(
            provider,
            cache=cache,
            cache_factory=fail_rebuild,
            trials=1,
            full_normal_max_params=0,
        )
    after = torch.nn.utils.parameters_to_vector(provider.parameters()).detach()
    assert torch.equal(after, before)


def test_trace_row_jacobian_has_identity_fallback(monkeypatch):
    _model, segmented = _segmented(2)
    points = torch.tensor([[-0.5, 0.2], [0.4, -0.3]], dtype=DTYPE)
    cache = segmented.build_cache((points, torch.zeros(points.size(0), 1, dtype=DTYPE)))
    cache.pop("trace_projection", None)
    trace_provider = segmented._trace_provider()
    full = trace_provider.grad_grad_analytic_jacobian_from_cache(cache, out_dim=0)
    monkeypatch.setattr(
        trace_provider, "grad_grad_trace_analytic_jacobian_from_cache", None
    )
    monkeypatch.setattr(trace_provider, "_projected_trace_row_jacobian_from_cache", None)

    actual = segmented.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=0)
    expected = torch.einsum(
        "ij,bijp->bp", torch.eye(2, dtype=DTYPE), full
    )
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


def test_legacy_pde_module_import_path_is_preserved():
    import nestynet.adaptors.PDE_adaptors as legacy_pde

    assert legacy_pde.LinearJetCoefficients is LinearJetCoefficients
    assert legacy_pde.LinearJetPDESegmentedAdaptor is LinearJetPDESegmentedAdaptor
    assert "v" in inspect.signature(LinearJetPDESegmentedAdaptor.jvp).parameters
    assert "v" in inspect.signature(LinearJetPDESegmentedAdaptor.vjp).parameters
    assert "_p" in inspect.signature(
        LinearJetPDESegmentedAdaptor.residuals_lm
    ).parameters
