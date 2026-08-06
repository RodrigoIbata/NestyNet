# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata

from __future__ import annotations

import sys
from pathlib import Path

import torch

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "PINNacle"
sys.path.insert(0, str(EXAMPLE_DIR))

import oracle_reachability_registry as registry  # noqa: E402
from run_oracle_reachability import error_metrics  # noqa: E402


def _autograd_jet(case, x: torch.Tensor):
    x = x.detach().clone().requires_grad_(True)
    value = registry.oracle_value(case, x)
    output_gradients = []
    output_diagonals = []
    for output in range(case.output_dim):
        gradient = torch.autograd.grad(
            value[:, output].sum(), x, create_graph=True, retain_graph=True
        )[0]
        diagonal = []
        for axis in range(case.input_dim):
            diagonal.append(
                torch.autograd.grad(
                    gradient[:, axis].sum(),
                    x,
                    retain_graph=True,
                )[0][:, axis : axis + 1]
            )
        output_gradients.append(gradient)
        output_diagonals.append(torch.cat(diagonal, dim=1))
    if case.output_dim == 1:
        return (
            value.detach(),
            output_gradients[0].detach(),
            output_diagonals[0].detach(),
        )
    return (
        value.detach(),
        torch.stack(output_gradients, dim=1).detach(),
        torch.stack(output_diagonals, dim=1).detach(),
    )


def test_analytic_oracle_jets_match_autograd():
    device = torch.device("cpu")
    for index, name in enumerate(registry.CASES):
        case = registry.get_case(name)
        x = registry.sample_points(
            case,
            17,
            seed=7,
            stream=100 + index,
            device=device,
            dtype=torch.float64,
        )
        value, gradient, diagonal = _autograd_jet(case, x)
        assert torch.allclose(registry.oracle_value(case, x), value, atol=2e-12, rtol=2e-12)
        assert torch.allclose(
            registry.oracle_gradient(case, x), gradient, atol=2e-11, rtol=2e-11
        )
        assert torch.allclose(
            registry.oracle_hessian_diag(case, x), diagonal, atol=3e-10, rtol=3e-11
        )


def test_oracle_jets_satisfy_strong_form():
    device = torch.device("cpu")
    for index, name in enumerate(registry.CASES):
        case = registry.get_case(name)
        x = registry.sample_points(
            case,
            31,
            seed=19,
            stream=200 + index,
            device=device,
            dtype=torch.float64,
        )
        residual = registry.pde_residual_from_jet(
            case,
            x,
            registry.oracle_gradient(case, x),
            registry.oracle_hessian_diag(case, x),
        )
        if name == "Wave2d-MS":
            # The official reference uses sinh modes and satisfies
            # u_tt + u_xx + 2 u_yy = 0, while the official PDE code uses a
            # minus sign.  Preserve and test that benchmark inconsistency.
            expected = -2.0 * torch.pi**2 * registry.oracle_value(case, x)
            assert torch.allclose(residual, expected, atol=2e-10, rtol=2e-12)
        elif name == "PInv":
            xx = x[:, 0:1]
            yy = x[:, 1:2]
            coefficient = registry.oracle_value(case, x)[:, 1:2]
            expected = 4.0 * torch.pi * coefficient.square() * (
                torch.cos(torch.pi * xx) * torch.sin(torch.pi * yy)
                + torch.sin(torch.pi * xx) * torch.cos(torch.pi * yy)
            )
            assert torch.allclose(residual, expected, atol=2e-12, rtol=2e-12)
        elif name == "Burgers1d":
            assert float(residual.abs().max()) < 2e-9
        else:
            assert float(residual.abs().max()) < 2e-12


def test_sampling_is_deterministic_disjoint_and_inside_domains():
    device = torch.device("cpu")
    for name in registry.CASES:
        case = registry.get_case(name)
        left = registry.sample_points(
            case, 64, seed=42, stream=10, device=device, dtype=torch.float64
        )
        repeat = registry.sample_points(
            case, 64, seed=42, stream=10, device=device, dtype=torch.float64
        )
        right = registry.sample_points(
            case, 64, seed=42, stream=20, device=device, dtype=torch.float64
        )
        assert torch.equal(left, repeat)
        assert not torch.equal(left, right)
        assert not ({tuple(row) for row in left.tolist()} & {tuple(row) for row in right.tolist()})
        if name == "HNd":
            assert bool((left[:, :5].norm(dim=1) <= 1.0 + 1e-13).all())
            assert bool(((left[:, 5] >= 0.0) & (left[:, 5] <= 1.0)).all())
        elif name in {"Heat2d-MS", "Wave2d-MS"}:
            assert bool(((left[:, :2] >= 0.0) & (left[:, :2] <= 1.0)).all())
            time_max = 5.0 if name == "Heat2d-MS" else 100.0
            assert bool(((left[:, 2] >= 0.0) & (left[:, 2] <= time_max)).all())
        elif name == "Burgers1d":
            assert bool(((left[:, 0] >= -1.0) & (left[:, 0] <= 1.0)).all())
            assert bool(((left[:, 1] >= 0.0) & (left[:, 1] <= 1.0)).all())
        elif name == "HInv":
            assert bool(((left[:, :2] >= -1.0) & (left[:, :2] <= 1.0)).all())
            assert bool(((left[:, 2] >= 0.0) & (left[:, 2] <= 1.0)).all())
        else:
            assert bool(((left >= 0.0) & (left <= 1.0)).all())


def test_boundary_sets_obey_analytic_conditions():
    device = torch.device("cpu")
    pnd = registry.get_case("PNd")
    pnd_boundary = registry.boundary_sets(
        pnd, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )["boundary"]
    assert bool(((pnd_boundary == 0.0) | (pnd_boundary == 1.0)).any(dim=1).all())

    hnd = registry.get_case("HNd")
    hnd_sets = registry.boundary_sets(
        hnd, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )
    assert torch.allclose(
        hnd_sets["flux"][:, :5].norm(dim=1),
        torch.ones(64, dtype=torch.float64),
        atol=2e-15,
        rtol=2e-15,
    )
    assert bool((hnd_sets["initial"][:, 5] == 0.0).all())

    wave = registry.get_case("Wave1d-C")
    wave_sets = registry.boundary_sets(
        wave, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )
    assert float(registry.oracle_value(wave, wave_sets["boundary"]).abs().max()) < 1e-15
    assert float(registry.oracle_gradient(wave, wave_sets["initial"])[:, 1].abs().max()) < 1e-15

    heat = registry.get_case("Heat2d-MS")
    heat_sets = registry.boundary_sets(
        heat, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )
    assert float(registry.oracle_value(heat, heat_sets["boundary"]).abs().max()) < 1e-13
    assert bool((heat_sets["initial"][:, 2] == 0.0).all())

    wave2d = registry.get_case("Wave2d-MS")
    wave2d_sets = registry.boundary_sets(
        wave2d, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )
    assert bool(
        ((wave2d_sets["boundary"][:, :2] == 0.0)
         | (wave2d_sets["boundary"][:, :2] == 1.0)).any(dim=1).all()
    )
    assert bool((wave2d_sets["initial"][:, 2] == 0.0).all())

    pinv = registry.get_case("PInv")
    pinv_boundary = registry.boundary_sets(
        pinv, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )["boundary"]
    assert bool(
        ((pinv_boundary == 0.0) | (pinv_boundary == 1.0)).any(dim=1).all()
    )

    burgers = registry.get_case("Burgers1d")
    burgers_sets = registry.boundary_sets(
        burgers, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )
    assert bool((burgers_sets["boundary"][:, 0].abs() == 1.0).all())
    assert bool((burgers_sets["initial"][:, 1] == 0.0).all())
    expected_initial = -torch.sin(torch.pi * burgers_sets["initial"][:, 0:1])
    assert torch.allclose(
        registry.oracle_value(burgers, burgers_sets["initial"]),
        expected_initial,
        atol=2e-14,
        rtol=2e-14,
    )

    hinv = registry.get_case("HInv")
    hinv_boundary = registry.boundary_sets(
        hinv, 64, seed=3, stream=40, device=device, dtype=torch.float64
    )["boundary"]
    assert bool((hinv_boundary[:, :2].abs() == 1.0).any(dim=1).all())


def test_zero_target_reports_absolute_not_fake_relative_error():
    prediction = torch.tensor([[0.1], [-0.2]], dtype=torch.float64)
    target = torch.zeros_like(prediction)
    metrics = error_metrics(prediction, target)
    assert metrics["l2re"] is None
    assert metrics["rmse"] is not None and metrics["rmse"] > 0.0
    assert metrics["max_abs"] == 0.2
