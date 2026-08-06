# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
"""Analytic PINNacle oracles for supervised reachability experiments.

The functions in this module are deliberately independent of the physics
training scripts.  They define only domains, exact solution jets, comparison
targets, and boundary/initial-condition diagnostics.  This keeps an
oracle-supervised capacity result distinct from a PINN benchmark run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class OracleCase:
    name: str
    input_dim: int
    target_l2re: float
    target_label: str
    target_source: str
    output_dim: int = 1
    physics_l2re: float | None = None


CASES: dict[str, OracleCase] = {
    "PNd": OracleCase(
        name="PNd",
        input_dim=5,
        target_l2re=4.58e-4,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3",
        physics_l2re=4.0e-7,
    ),
    "HNd": OracleCase(
        name="HNd",
        input_dim=6,
        target_l2re=1.19e-4,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3",
        physics_l2re=1.08e-4,
    ),
    "Wave1d-C": OracleCase(
        name="Wave1d-C",
        input_dim=2,
        target_l2re=6.55e-2,
        target_label="HARMONIC five-seed mesh-free PINN result",
        target_source="Bu, Byun & Lee, ICLR 2026, Table 2",
        physics_l2re=None,
    ),
    "Heat2d-MS": OracleCase(
        name="Heat2d-MS",
        input_dim=3,
        target_l2re=1.73e-2,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3 (L-BFGS)",
        physics_l2re=None,
    ),
    "Wave2d-MS": OracleCase(
        name="Wave2d-MS",
        input_dim=3,
        target_l2re=9.82e-1,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3 (vPINN)",
        physics_l2re=None,
    ),
    "PInv": OracleCase(
        name="PInv",
        input_dim=2,
        output_dim=2,
        target_l2re=2.45e-2,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3 (vPINN)",
        physics_l2re=None,
    ),
    "Burgers1d": OracleCase(
        name="Burgers1d",
        input_dim=2,
        target_l2re=1.33e-2,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3 (L-BFGS)",
        physics_l2re=None,
    ),
    "HInv": OracleCase(
        name="HInv",
        input_dim=3,
        output_dim=2,
        target_l2re=5.09e-2,
        target_label="best result reported in original PINNacle Table 3",
        target_source="Hao et al., NeurIPS 2024, Table 3 (LRA)",
        physics_l2re=None,
    ),
}


def get_case(name: str) -> OracleCase:
    try:
        return CASES[str(name)]
    except KeyError as exc:
        raise KeyError(f"unknown oracle case {name!r}; choose from {sorted(CASES)}") from exc


def _seed(seed: int, stream: int) -> int:
    return int((int(seed) * 1_000_003 + int(stream) * 97_409 + 17) % (2**31 - 1))


def _generator(seed: int, stream: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_seed(seed, stream))
    return generator


def _sobol(n: int, dim: int, seed: int, stream: int) -> torch.Tensor:
    engine = torch.quasirandom.SobolEngine(
        dimension=int(dim),
        scramble=True,
        seed=_seed(seed, stream),
    )
    return engine.draw(int(n)).to(torch.float64)


def _unit_ball(n: int, dim: int, seed: int, stream: int) -> torch.Tensor:
    generator = _generator(seed, stream)
    direction = torch.randn(int(n), int(dim), generator=generator, dtype=torch.float64)
    direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1.0e-15)
    radius = torch.rand(int(n), 1, generator=generator, dtype=torch.float64).pow(1.0 / float(dim))
    return direction * radius


def _unit_sphere(n: int, dim: int, seed: int, stream: int) -> torch.Tensor:
    generator = _generator(seed, stream)
    direction = torch.randn(int(n), int(dim), generator=generator, dtype=torch.float64)
    return direction / direction.norm(dim=1, keepdim=True).clamp_min(1.0e-15)


def sample_points(
    case: OracleCase,
    n: int,
    *,
    seed: int,
    stream: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Draw a deterministic interior population sample for one case."""
    if int(n) <= 0:
        raise ValueError("sample size must be positive")
    if case.name in {"PNd", "Wave1d-C", "PInv"}:
        points = _sobol(n, case.input_dim, seed, stream)
    elif case.name == "Burgers1d":
        points = _sobol(n, case.input_dim, seed, stream)
        points[:, 0] = 2.0 * points[:, 0] - 1.0
    elif case.name == "HInv":
        points = _sobol(n, case.input_dim, seed, stream)
        points[:, :2] = 2.0 * points[:, :2] - 1.0
    elif case.name in {"Heat2d-MS", "Wave2d-MS"}:
        points = _sobol(n, case.input_dim, seed, stream)
        points[:, 2] *= 5.0 if case.name == "Heat2d-MS" else 100.0
    elif case.name == "HNd":
        spatial = _unit_ball(n, 5, seed, 2 * stream)
        generator = _generator(seed, 2 * stream + 1)
        time = torch.rand(int(n), 1, generator=generator, dtype=torch.float64)
        points = torch.cat([spatial, time], dim=1)
    else:  # pragma: no cover - guarded by get_case
        raise KeyError(case.name)
    return points.to(device=device, dtype=dtype)


def oracle_value(case: OracleCase, x: torch.Tensor) -> torch.Tensor:
    if case.name == "PNd":
        return torch.sin(0.5 * math.pi * x).sum(dim=1, keepdim=True)
    if case.name == "HNd":
        return torch.exp(0.5 * x[:, :5].square().sum(dim=1, keepdim=True) + x[:, 5:6])
    if case.name == "Wave1d-C":
        xx = x[:, 0:1]
        tt = x[:, 1:2]
        return (
            torch.sin(math.pi * xx) * torch.cos(2.0 * math.pi * tt)
            + 0.5 * torch.sin(4.0 * math.pi * xx) * torch.cos(8.0 * math.pi * tt)
        )
    if case.name == "Heat2d-MS":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        decay = 1.0 + 400.0 / 250000.0
        return (
            torch.exp(-decay * tt)
            * torch.sin(20.0 * math.pi * xx)
            * torch.sin(math.pi * yy)
        )
    if case.name == "Wave2d-MS":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        return torch.cos(math.pi * tt) * (
            torch.sin(math.pi * xx) * torch.sinh(math.pi * yy)
            + torch.sinh(3.0 * math.pi * xx) * torch.sin(2.0 * math.pi * yy)
        )
    if case.name == "PInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        state = torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
        denominator = (
            1.0
            + xx.square()
            + yy.square()
            + (xx - 1.0).square()
            + (yy - 1.0).square()
        )
        coefficient = denominator.reciprocal()
        return torch.cat([state, coefficient], dim=1)
    if case.name == "Burgers1d":
        return _burgers1d_value(x)
    if case.name == "HInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        spatial = torch.sin(math.pi * xx) * torch.sin(math.pi * yy)
        return torch.cat([torch.exp(-tt) * spatial, 2.0 + spatial], dim=1)
    raise KeyError(case.name)


def oracle_gradient(case: OracleCase, x: torch.Tensor) -> torch.Tensor:
    if case.name == "PNd":
        return 0.5 * math.pi * torch.cos(0.5 * math.pi * x)
    if case.name == "HNd":
        value = oracle_value(case, x)
        return torch.cat([x[:, :5] * value, value], dim=1)
    if case.name == "Wave1d-C":
        xx = x[:, 0:1]
        tt = x[:, 1:2]
        ux = (
            math.pi * torch.cos(math.pi * xx) * torch.cos(2.0 * math.pi * tt)
            + 2.0 * math.pi * torch.cos(4.0 * math.pi * xx) * torch.cos(8.0 * math.pi * tt)
        )
        ut = (
            -2.0 * math.pi * torch.sin(math.pi * xx) * torch.sin(2.0 * math.pi * tt)
            - 4.0 * math.pi * torch.sin(4.0 * math.pi * xx) * torch.sin(8.0 * math.pi * tt)
        )
        return torch.cat([ux, ut], dim=1)
    if case.name == "Heat2d-MS":
        value = oracle_value(case, x)
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        decay = 1.0 + 400.0 / 250000.0
        envelope = torch.exp(-decay * tt)
        ux = 20.0 * math.pi * envelope * torch.cos(20.0 * math.pi * xx) * torch.sin(math.pi * yy)
        uy = math.pi * envelope * torch.sin(20.0 * math.pi * xx) * torch.cos(math.pi * yy)
        ut = -decay * value
        return torch.cat([ux, uy, ut], dim=1)
    if case.name == "Wave2d-MS":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        cos_t = torch.cos(math.pi * tt)
        sin_t = torch.sin(math.pi * tt)
        spatial = (
            torch.sin(math.pi * xx) * torch.sinh(math.pi * yy)
            + torch.sinh(3.0 * math.pi * xx) * torch.sin(2.0 * math.pi * yy)
        )
        ux = math.pi * cos_t * (
            torch.cos(math.pi * xx) * torch.sinh(math.pi * yy)
            + 3.0 * torch.cosh(3.0 * math.pi * xx) * torch.sin(2.0 * math.pi * yy)
        )
        uy = math.pi * cos_t * (
            torch.sin(math.pi * xx) * torch.cosh(math.pi * yy)
            + 2.0 * torch.sinh(3.0 * math.pi * xx) * torch.cos(2.0 * math.pi * yy)
        )
        ut = -math.pi * sin_t * spatial
        return torch.cat([ux, uy, ut], dim=1)
    if case.name == "PInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        values = oracle_value(case, x)
        coefficient = values[:, 1:2]
        state_gradient = math.pi * torch.cat(
            [
                torch.cos(math.pi * xx) * torch.sin(math.pi * yy),
                torch.sin(math.pi * xx) * torch.cos(math.pi * yy),
            ],
            dim=1,
        )
        coefficient_gradient = torch.cat(
            [2.0 - 4.0 * xx, 2.0 - 4.0 * yy], dim=1
        ) * coefficient.square()
        return torch.stack([state_gradient, coefficient_gradient], dim=1)
    if case.name == "Burgers1d":
        with torch.enable_grad():
            points = x.detach().clone().requires_grad_(True)
            value = _burgers1d_value(points)
            return torch.autograd.grad(value.sum(), points)[0].detach()
    if case.name == "HInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        envelope = torch.exp(-tt)
        sx, sy = torch.sin(math.pi * xx), torch.sin(math.pi * yy)
        cx, cy = torch.cos(math.pi * xx), torch.cos(math.pi * yy)
        state = envelope * sx * sy
        state_gradient = torch.cat(
            [math.pi * envelope * cx * sy, math.pi * envelope * sx * cy, -state],
            dim=1,
        )
        coefficient_gradient = torch.cat(
            [math.pi * cx * sy, math.pi * sx * cy, torch.zeros_like(xx)], dim=1
        )
        return torch.stack([state_gradient, coefficient_gradient], dim=1)
    raise KeyError(case.name)


def oracle_hessian_diag(case: OracleCase, x: torch.Tensor) -> torch.Tensor:
    if case.name == "PNd":
        return -0.25 * math.pi**2 * torch.sin(0.5 * math.pi * x)
    if case.name == "HNd":
        value = oracle_value(case, x)
        return torch.cat([(1.0 + x[:, :5].square()) * value, value], dim=1)
    if case.name == "Wave1d-C":
        xx = x[:, 0:1]
        tt = x[:, 1:2]
        mode1 = torch.sin(math.pi * xx) * torch.cos(2.0 * math.pi * tt)
        mode4 = 0.5 * torch.sin(4.0 * math.pi * xx) * torch.cos(8.0 * math.pi * tt)
        uxx = -(math.pi**2) * mode1 - (4.0 * math.pi) ** 2 * mode4
        utt = -(2.0 * math.pi) ** 2 * mode1 - (8.0 * math.pi) ** 2 * mode4
        return torch.cat([uxx, utt], dim=1)
    if case.name == "Heat2d-MS":
        value = oracle_value(case, x)
        decay = 1.0 + 400.0 / 250000.0
        return torch.cat(
            [
                -(20.0 * math.pi) ** 2 * value,
                -(math.pi**2) * value,
                decay**2 * value,
            ],
            dim=1,
        )
    if case.name == "Wave2d-MS":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        cos_t = torch.cos(math.pi * tt)
        mode1 = (
            torch.sin(math.pi * xx)
            * torch.sinh(math.pi * yy)
            * cos_t
        )
        mode2 = (
            torch.sinh(3.0 * math.pi * xx)
            * torch.sin(2.0 * math.pi * yy)
            * cos_t
        )
        return (math.pi**2) * torch.cat(
            [-mode1 + 9.0 * mode2, mode1 - 4.0 * mode2, -mode1 - mode2],
            dim=1,
        )
    if case.name == "PInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        values = oracle_value(case, x)
        state = values[:, 0:1]
        coefficient = values[:, 1:2]
        state_diagonal = -(math.pi**2) * torch.cat([state, state], dim=1)
        dx = 4.0 * xx - 2.0
        dy = 4.0 * yy - 2.0
        coefficient_diagonal = torch.cat(
            [
                2.0 * dx.square() * coefficient.pow(3) - 4.0 * coefficient.square(),
                2.0 * dy.square() * coefficient.pow(3) - 4.0 * coefficient.square(),
            ],
            dim=1,
        )
        return torch.stack([state_diagonal, coefficient_diagonal], dim=1)
    if case.name == "Burgers1d":
        with torch.enable_grad():
            points = x.detach().clone().requires_grad_(True)
            value = _burgers1d_value(points)
            gradient = torch.autograd.grad(value.sum(), points, create_graph=True)[0]
            diagonal = []
            for axis in range(2):
                second = torch.autograd.grad(
                    gradient[:, axis].sum(), points, retain_graph=True
                )[0][:, axis : axis + 1]
                diagonal.append(second)
            return torch.cat(diagonal, dim=1).detach()
    if case.name == "HInv":
        values = oracle_value(case, x)
        state = values[:, 0:1]
        coefficient_spatial = values[:, 1:2] - 2.0
        return torch.stack(
            [
                torch.cat(
                    [-(math.pi**2) * state, -(math.pi**2) * state, state],
                    dim=1,
                ),
                torch.cat(
                    [
                        -(math.pi**2) * coefficient_spatial,
                        -(math.pi**2) * coefficient_spatial,
                        torch.zeros_like(coefficient_spatial),
                    ],
                    dim=1,
                ),
            ],
            dim=1,
        )
    raise KeyError(case.name)


def pde_residual_from_jet(
    case: OracleCase,
    x: torch.Tensor,
    gradient: torch.Tensor,
    hessian_diag: torch.Tensor,
    value: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the benchmark strong-form residual from a predicted input jet."""
    if case.name == "PNd":
        source = oracle_hessian_diag(case, x).sum(dim=1, keepdim=True)
        return hessian_diag.sum(dim=1, keepdim=True) - source
    if case.name == "HNd":
        value = oracle_value(case, x)
        rhs = x[:, :5].square().sum(dim=1, keepdim=True) * value / 5.0
        return hessian_diag[:, :5].sum(dim=1, keepdim=True) / 5.0 - gradient[:, 5:6] - rhs
    if case.name == "Wave1d-C":
        return hessian_diag[:, 1:2] - 4.0 * hessian_diag[:, 0:1]
    if case.name == "Heat2d-MS":
        alpha_x = 1.0 / ((500.0 * math.pi) ** 2)
        alpha_y = 1.0 / (math.pi**2)
        return (
            gradient[:, 2:3]
            - alpha_x * hessian_diag[:, 0:1]
            - alpha_y * hessian_diag[:, 1:2]
        )
    if case.name == "Wave2d-MS":
        return (
            hessian_diag[:, 2:3]
            - hessian_diag[:, 0:1]
            - 2.0 * hessian_diag[:, 1:2]
        )
    if case.name == "PInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        values = oracle_value(case, x) if value is None else value
        state = values[:, 0:1]
        coefficient = values[:, 1:2]
        state_gradient = gradient[:, 0]
        coefficient_gradient = gradient[:, 1]
        state_laplacian = hessian_diag[:, 0].sum(dim=1, keepdim=True)
        official_source = (
            2.0 * math.pi**2 * state * coefficient
            + 2.0
            * math.pi
            * (
                (2.0 * xx + 1.0)
                * torch.cos(math.pi * xx)
                * torch.sin(math.pi * yy)
                + (2.0 * yy + 1.0)
                * torch.sin(math.pi * xx)
                * torch.cos(math.pi * yy)
            )
            * coefficient.square()
        )
        return (
            coefficient * state_laplacian
            + (coefficient_gradient * state_gradient).sum(dim=1, keepdim=True)
            + official_source
        )
    if case.name == "Burgers1d":
        value = oracle_value(case, x) if value is None else value
        viscosity = 0.01 / math.pi
        return gradient[:, 1:2] + value * gradient[:, 0:1] - viscosity * hessian_diag[:, 0:1]
    if case.name == "HInv":
        xx = x[:, 0:1]
        yy = x[:, 1:2]
        tt = x[:, 2:3]
        values = oracle_value(case, x) if value is None else value
        state, coefficient = values[:, 0:1], values[:, 1:2]
        state_gradient = gradient[:, 0]
        coefficient_gradient = gradient[:, 1]
        state_laplacian = hessian_diag[:, 0, :2].sum(dim=1, keepdim=True)
        sx, sy = torch.sin(math.pi * xx), torch.sin(math.pi * yy)
        cx, cy = torch.cos(math.pi * xx), torch.cos(math.pi * yy)
        source = torch.exp(-tt) * (
            (4.0 * math.pi**2 - 1.0) * sx * sy
            + math.pi**2
            * (2.0 * sx.square() * sy.square() - cx.square() * sy.square() - sx.square() * cy.square())
        )
        return (
            state_gradient[:, 2:3]
            - coefficient * state_laplacian
            - (coefficient_gradient[:, :2] * state_gradient[:, :2]).sum(
                dim=1, keepdim=True
            )
            - source
        )
    raise KeyError(case.name)


def boundary_sets(
    case: OracleCase,
    n: int,
    *,
    seed: int,
    stream: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Return deterministic points needed for BC/IC diagnostics."""
    if case.name == "PNd":
        points = _sobol(n, 5, seed, stream)
        generator = _generator(seed, stream + 1)
        axis = torch.randint(0, 5, (int(n),), generator=generator)
        side = torch.randint(0, 2, (int(n),), generator=generator, dtype=torch.int64)
        points[torch.arange(int(n)), axis] = side.to(torch.float64)
        return {"boundary": points.to(device=device, dtype=dtype)}
    if case.name == "HNd":
        sphere = _unit_sphere(n, 5, seed, 2 * stream)
        generator = _generator(seed, 2 * stream + 1)
        time = torch.rand(int(n), 1, generator=generator, dtype=torch.float64)
        flux = torch.cat([sphere, time], dim=1)
        initial = torch.cat(
            [_unit_ball(n, 5, seed, 2 * stream + 2), torch.zeros(int(n), 1, dtype=torch.float64)],
            dim=1,
        )
        return {
            "flux": flux.to(device=device, dtype=dtype),
            "initial": initial.to(device=device, dtype=dtype),
        }
    if case.name == "Wave1d-C":
        base = _sobol(n, 2, seed, stream)
        base[:, 0] = (torch.arange(int(n)) % 2).to(torch.float64)
        initial = _sobol(n, 2, seed, stream + 1)
        initial[:, 1] = 0.0
        return {
            "boundary": base.to(device=device, dtype=dtype),
            "initial": initial.to(device=device, dtype=dtype),
        }
    if case.name == "Heat2d-MS":
        boundary = _sobol(n, 3, seed, stream)
        generator = _generator(seed, stream + 1)
        axis = torch.randint(0, 2, (int(n),), generator=generator)
        side = torch.randint(0, 2, (int(n),), generator=generator)
        boundary[torch.arange(int(n)), axis] = side.to(torch.float64)
        boundary[:, 2] *= 5.0
        initial = _sobol(n, 3, seed, stream + 2)
        initial[:, 2] = 0.0
        return {
            "boundary": boundary.to(device=device, dtype=dtype),
            "initial": initial.to(device=device, dtype=dtype),
        }
    if case.name == "Wave2d-MS":
        boundary = _sobol(n, 3, seed, stream)
        generator = _generator(seed, stream + 1)
        axis = torch.randint(0, 2, (int(n),), generator=generator)
        side = torch.randint(0, 2, (int(n),), generator=generator)
        boundary[torch.arange(int(n)), axis] = side.to(torch.float64)
        boundary[:, 2] *= 100.0
        initial = _sobol(n, 3, seed, stream + 2)
        initial[:, 2] = 0.0
        return {
            "boundary": boundary.to(device=device, dtype=dtype),
            "initial": initial.to(device=device, dtype=dtype),
        }
    if case.name == "PInv":
        points = _sobol(n, 2, seed, stream)
        generator = _generator(seed, stream + 1)
        axis = torch.randint(0, 2, (int(n),), generator=generator)
        side = torch.randint(0, 2, (int(n),), generator=generator)
        points[torch.arange(int(n)), axis] = side.to(torch.float64)
        return {"boundary": points.to(device=device, dtype=dtype)}
    if case.name == "Burgers1d":
        boundary = _sobol(n, 2, seed, stream)
        boundary[:, 0] = 2.0 * (torch.arange(int(n)) % 2).to(torch.float64) - 1.0
        initial = _sobol(n, 2, seed, stream + 1)
        initial[:, 0] = 2.0 * initial[:, 0] - 1.0
        initial[:, 1] = 0.0
        return {
            "boundary": boundary.to(device=device, dtype=dtype),
            "initial": initial.to(device=device, dtype=dtype),
        }
    if case.name == "HInv":
        points = _sobol(n, 3, seed, stream)
        points[:, :2] = 2.0 * points[:, :2] - 1.0
        generator = _generator(seed, stream + 1)
        axis = torch.randint(0, 2, (int(n),), generator=generator)
        side = 2.0 * torch.randint(0, 2, (int(n),), generator=generator).to(torch.float64) - 1.0
        points[torch.arange(int(n)), axis] = side
        return {"boundary": points.to(device=device, dtype=dtype)}
    raise KeyError(case.name)


@lru_cache(maxsize=1)
def _hermgauss80() -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    nodes, weights = np.polynomial.hermite.hermgauss(80)
    return (
        torch.as_tensor(nodes, dtype=torch.float64),
        torch.as_tensor(weights, dtype=torch.float64),
    )


def _burgers1d_value(x: torch.Tensor) -> torch.Tensor:
    """Stable Cole--Hopf/Gauss--Hermite oracle for official Burgers1d."""
    nodes_cpu, weights_cpu = _hermgauss80()
    nodes = nodes_cpu.to(device=x.device, dtype=x.dtype)
    log_weights = weights_cpu.to(device=x.device, dtype=x.dtype).log()
    xx = x[:, 0:1]
    tt = x[:, 1:2].clamp_min(0.0)
    viscosity = 0.01 / math.pi
    shifted = xx + torch.sqrt(4.0 * viscosity * tt) * nodes.reshape(1, -1)
    log_terms = log_weights.reshape(1, -1) - 50.0 * torch.cos(math.pi * shifted)
    normalized = torch.softmax(log_terms, dim=1)
    return -(normalized * torch.sin(math.pi * shifted)).sum(dim=1, keepdim=True)
