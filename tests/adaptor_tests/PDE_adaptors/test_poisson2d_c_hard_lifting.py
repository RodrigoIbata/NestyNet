# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import pytest
import torch

from nestynet.adaptors import assert_residual_linearization

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[3]
POISSON_PATH = REPO_ROOT / "examples" / "PINNacle" / "poisson2d_c.py"


def _load_poisson_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(POISSON_PATH.parent))
    env = {
        "PINNACLE_POISSON2D_C_PLOTS": "0",
        "PINNACLE_POISSON2D_C_HARD_BC": "1",
        "PINNACLE_POISSON2D_C_STATIC_POINTS": "1",
        "PINNACLE_POISSON2D_C_NUM_SEGMENTS": "2",
        "PINNACLE_POISSON2D_C_MODEL_SCALE": "0.1",
        "PINNACLE_POISSON2D_C_COLL": "8",
        "PINNACLE_POISSON2D_C_N_BC": "32",
        "PINNACLE_POISSON2D_C_N_OUTER_EDGE": "8",
        "PINNACLE_POISSON2D_C_N_PER_CIRCLE": "8",
        "PINNACLE_POISSON2D_C_N_VAL": "64",
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_SEED": "913",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    module_name = f"poisson2d_c_hard_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, POISSON_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _input_laplacian(field: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    gradient = torch.autograd.grad(field.sum(), xy, create_graph=True, retain_graph=True)[0]
    laplacian = torch.zeros(xy.size(0), 1, device=xy.device, dtype=xy.dtype)
    for axis in range(xy.size(1)):
        laplacian = laplacian + torch.autograd.grad(
            gradient[:, axis].sum(), xy, retain_graph=True
        )[0][:, axis:axis + 1]
    return laplacian


def test_hard_lifting_satisfies_every_boundary_and_preserves_d4_symmetry(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    corners = torch.tensor(
        [[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]], dtype=mod.dtype
    )
    boundary = torch.cat([mod.BC_POINTS.to(mod.dtype), corners], dim=0)
    raw = torch.linspace(-3.0, 2.0, boundary.size(0), dtype=mod.dtype).unsqueeze(1)
    values = mod.hard_bc_lifting_values(boundary)
    transformed = mod.transformed_solution(boundary, raw)
    target = mod.boundary_target(boundary)
    assert torch.allclose(values["phi"], torch.zeros_like(values["phi"]), atol=2e-14, rtol=0.0)
    assert torch.allclose(transformed, target, atol=2e-13, rtol=0.0)

    xy = torch.tensor(
        [[0.02, 0.11], [0.17, -0.08], [-0.09, -0.19], [0.42, 0.03]], dtype=mod.dtype
    )
    base = mod.hard_bc_lifting_values(xy)
    transforms = (
        torch.stack((-xy[:, 0], xy[:, 1]), dim=1),
        torch.stack((xy[:, 0], -xy[:, 1]), dim=1),
        xy[:, [1, 0]],
    )
    for transformed_xy in transforms:
        other = mod.hard_bc_lifting_values(transformed_xy)
        assert torch.allclose(other["g"], base["g"], atol=2e-14, rtol=0.0)
        assert torch.allclose(other["phi"], base["phi"], atol=2e-14, rtol=0.0)


def test_hard_geometry_derivatives_and_product_rule(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    xy = torch.tensor(
        [[0.01, 0.04], [0.16, -0.05], [-0.11, -0.17], [0.44, 0.02]], dtype=mod.dtype
    )
    geometry = mod.hard_bc_geometry_coeffs(xy)

    xg = xy.detach().clone().requires_grad_(True)
    values = mod.hard_bc_lifting_values(xg)
    grad_g = torch.autograd.grad(values["g"].sum(), xg, create_graph=True, retain_graph=True)[0]
    grad_phi = torch.autograd.grad(values["phi"].sum(), xg, create_graph=True, retain_graph=True)[0]
    lap_g = _input_laplacian(values["g"], xg)
    lap_phi = _input_laplacian(values["phi"], xg)
    assert torch.allclose(geometry["grad_g"][:, 0], grad_g, atol=2e-11, rtol=2e-11)
    assert torch.allclose(geometry["grad_phi"][:, 0], grad_phi, atol=2e-11, rtol=2e-11)
    assert torch.allclose(geometry["lap_g"], lap_g, atol=2e-10, rtol=2e-10)
    assert torch.allclose(geometry["lap_phi"], lap_phi, atol=2e-10, rtol=2e-10)

    # Check against a derivative path independent of the coordinate-autograd
    # implementation used to build the hard-lift coefficients.
    grad_step = 1e-6
    lap_step = 2e-4
    for name, grad_name, lap_name in (
        ("g", "grad_g", "lap_g"),
        ("phi", "grad_phi", "lap_phi"),
    ):
        finite_difference_gradient = torch.zeros_like(xy)
        finite_difference_laplacian = torch.zeros_like(geometry[lap_name])
        center = mod.hard_bc_lifting_values(xy)[name]
        for axis in range(xy.size(1)):
            grad_offset = torch.zeros_like(xy)
            grad_offset[:, axis] = grad_step
            plus = mod.hard_bc_lifting_values(xy + grad_offset)[name]
            minus = mod.hard_bc_lifting_values(xy - grad_offset)[name]
            finite_difference_gradient[:, axis:axis + 1] = (plus - minus) / (2.0 * grad_step)

            lap_offset = torch.zeros_like(xy)
            lap_offset[:, axis] = lap_step
            plus = mod.hard_bc_lifting_values(xy + lap_offset)[name]
            minus = mod.hard_bc_lifting_values(xy - lap_offset)[name]
            finite_difference_laplacian += (plus - 2.0 * center + minus) / lap_step**2

        assert torch.allclose(
            geometry[grad_name][:, 0],
            finite_difference_gradient,
            atol=3e-8,
            rtol=3e-8,
        )
        assert torch.allclose(
            geometry[lap_name],
            finite_difference_laplacian,
            atol=2e-4,
            rtol=3e-5,
        )

    raw = xg[:, :1].square() + xg[:, :1] * xg[:, 1:2] + 2.0 * xg[:, 1:2].square()
    grad_raw = torch.cat((2.0 * xg[:, :1] + xg[:, 1:2], xg[:, :1] + 4.0 * xg[:, 1:2]), dim=1)
    lap_raw = torch.full_like(raw, 6.0)
    physical = values["g"] + values["phi"] * raw
    direct_laplacian = _input_laplacian(physical, xg)
    product_laplacian = (
        geometry["lap_g"]
        + geometry["phi"] * lap_raw
        + 2.0 * (geometry["grad_phi"][:, 0] * grad_raw).sum(dim=1, keepdim=True)
        + geometry["lap_phi"] * raw.detach()
    )
    assert torch.allclose(product_laplacian, direct_laplacian, atol=3e-9, rtol=3e-10)


def test_hard_provider_has_only_pde_rows_and_passes_full_linearization_audit(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    provider = mod.poisson_factory(None).providers[0]
    provider.prepare_epoch(0, device=mod.device)
    cache_factory = lambda: provider.build_cache(data=None)
    cache = cache_factory()
    assert cache["n_pde"] == provider.n_collocation
    assert cache["n_bc"] == 0
    assert cache["model_cache_bc"] is None

    mc = cache["model_cache_pde"]
    geometry = provider._hard_geometry_for(cache["x"])
    raw = mc["f"]
    grad_raw = mod.seg_adapt.grad(mc)
    lap_raw = mod.seg_adapt.base_model.grad_grad_trace_from_cache(mc)
    manual = (
        geometry["lap_g"]
        + geometry["phi"] * lap_raw
        + 2.0 * (geometry["grad_phi"] * grad_raw).sum(dim=-1)
        + geometry["lap_phi"] * raw
    )
    assert torch.allclose(cache["r"], provider.pde_weight * manual.reshape(-1), atol=2e-11, rtol=2e-11)

    report = assert_residual_linearization(
        provider,
        cache_factory=cache_factory,
        cache=cache,
        trials=2,
        seed=37,
        full_normal_max_params=256,
        fd_rtol=3e-5,
        fd_atol=3e-7,
        adjoint_rtol=3e-11,
        normal_rtol=3e-11,
    )
    assert set(report.fd_by_group) == {"pde"}


def test_geometry_only_lift_is_a_strong_official_reference_baseline(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    try:
        xy, reference = mod.load_reference_cloud(device=mod.device, dtype=mod.dtype)
    except FileNotFoundError as exc:
        pytest.skip(f"official PINNacle reference unavailable: {exc}")
    lift = mod.hard_bc_lifting_values(xy)["g"]
    raw = mod.seg_adapt.forward(xy)
    assert torch.count_nonzero(mod.seg_adapt.base_model.a_fit) == 0
    assert torch.allclose(raw, torch.zeros_like(raw), atol=0.0, rtol=0.0)
    assert torch.allclose(mod.transformed_solution(xy, raw), lift, atol=0.0, rtol=0.0)
    assert mod.relative_l2_error(lift, reference) < 0.11


def test_dirichlet_energy_providers_match_the_physical_gradient(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(24, stream=71)
    residual_module = mod.dirichlet_energy_factory(None, collocation_points=points)
    jet = mod.hard_solution_jet(points)

    assert len(residual_module.providers) == 2
    for axis, provider in enumerate(residual_module.providers):
        assert provider.prepare_epoch(0, device=mod.device) is True
        cache_factory = lambda provider=provider: provider.build_cache(data=None)
        cache = cache_factory()
        assert torch.allclose(
            cache["r"], jet["gradient"][:, 0, axis], atol=2e-11, rtol=2e-11
        )
        report = assert_residual_linearization(
            provider,
            cache_factory=cache_factory,
            cache=cache,
            trials=1,
            seed=79 + axis,
            full_normal_max_params=256,
            fd_rtol=3e-5,
            fd_atol=3e-7,
            adjoint_rtol=3e-11,
            normal_rtol=3e-11,
        )
        assert set(report.fd_by_group) == {"pde"}


def test_cone_regional_mask_is_d4_invariant_exhaustive_and_balanced(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(256, stream=812)
    near = mod.near_hole_mask(points)
    split = mod.split_strong_objective_cloud(points)

    assert near.dtype is torch.bool
    assert 64 < int(near.sum()) < 192
    assert split["near_points"].size(0) + split["bulk_points"].size(0) == points.size(0)
    assert split["near_fraction"] + split["bulk_fraction"] == pytest.approx(1.0)

    transforms = (
        torch.stack((-points[:, 0], points[:, 1]), dim=1),
        torch.stack((points[:, 0], -points[:, 1]), dim=1),
        points[:, [1, 0]],
    )
    for transformed in transforms:
        assert torch.equal(mod.near_hole_mask(transformed), near)


def test_physics_monitor_rejects_a_cloud_missing_one_region(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    all_near = torch.tensor(
        [[0.3 + 0.11, 0.3], [0.3 - 0.11, 0.3]], dtype=mod.dtype
    )
    with pytest.raises(ValueError, match="both near-hole and bulk"):
        mod.FixedPhysicsMonitor(all_near, batch_size=2)


def test_split_strong_objective_exactly_preserves_weighted_mean_gradient_and_normal(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(96, stream=913)
    importance = torch.linspace(0.25, 1.75, points.size(0), dtype=mod.dtype)
    split = mod.split_strong_objective_cloud(points, importance)

    full_provider = mod.poisson_factory(
        None,
        collocation_points=points,
        collocation_weights=importance,
    ).providers[0]
    near_provider = mod.poisson_factory(
        None,
        collocation_points=split["near_points"],
        collocation_weights=split["near_weights"],
    ).providers[0]
    bulk_provider = mod.poisson_factory(
        None,
        collocation_points=split["bulk_points"],
        collocation_weights=split["bulk_weights"],
    ).providers[0]
    for provider in (full_provider, near_provider, bulk_provider):
        provider.prepare_epoch(0, device=mod.device)

    def rows_and_residual(provider):
        cache = provider.build_cache(data=None)
        residual = provider.residuals(cache, None).reshape(-1)
        rows = provider.residual_row_jacobian(cache).reshape(residual.numel(), -1)
        weights = torch.as_tensor(
            cache["importance_weights"], device=residual.device, dtype=residual.dtype
        ).reshape(-1)
        return residual, rows, weights

    residual, rows, weights = rows_and_residual(full_provider)
    r_near, j_near, w_near = rows_and_residual(near_provider)
    r_bulk, j_bulk, w_bulk = rows_and_residual(bulk_provider)
    n_total = float(points.size(0))

    full_loss = (weights * residual.square()).sum() / n_total
    split_loss = (
        (w_near * r_near.square()).sum() + (w_bulk * r_bulk.square()).sum()
    ) / n_total
    full_gradient = rows.mT @ (weights * residual) / n_total
    split_gradient = (
        j_near.mT @ (w_near * r_near) + j_bulk.mT @ (w_bulk * r_bulk)
    ) / n_total
    full_normal = rows.mT @ (weights[:, None] * rows) / n_total
    split_normal = (
        j_near.mT @ (w_near[:, None] * j_near)
        + j_bulk.mT @ (w_bulk[:, None] * j_bulk)
    ) / n_total

    assert torch.allclose(split_loss, full_loss, atol=2e-13, rtol=2e-13)
    assert torch.allclose(split_gradient, full_gradient, atol=2e-12, rtol=2e-12)
    assert torch.allclose(split_normal, full_normal, atol=2e-11, rtol=2e-11)
