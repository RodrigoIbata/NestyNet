# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Residual-level derivative audits for optimizer providers.

The audit deliberately works on the residual returned to LM, rather than on a
model derivative in isolation.  This catches missing coefficient contractions,
weight/sign mistakes, and providers that override a residual without overriding
its optimizer-facing linearization.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LinearizationError:
    absolute: float
    relative: float
    max_absolute: float


@dataclass(frozen=True)
class ResidualLinearizationReport:
    parameter_count: int
    residual_count: int
    parameter_mapping: str
    fd_by_group: dict[str, LinearizationError]
    adjoint_by_group: dict[str, LinearizationError]
    dense: LinearizationError | None
    diagonal: LinearizationError | None
    normal_action: LinearizationError | None
    state_restored: bool


def _error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> LinearizationError:
    actual = torch.as_tensor(actual).reshape(-1)
    expected = torch.as_tensor(expected, device=actual.device, dtype=actual.dtype).reshape(-1)
    if actual.numel() != expected.numel():
        raise RuntimeError(
            f"Linearization comparison has incompatible sizes {actual.numel()} and {expected.numel()}."
        )
    delta = actual - expected
    absolute = float(torch.linalg.vector_norm(delta).item())
    denom = max(
        float(torch.linalg.vector_norm(actual).item()),
        float(torch.linalg.vector_norm(expected).item()),
        torch.finfo(actual.real.dtype).tiny,
    )
    max_absolute = float(delta.abs().max().item()) if delta.numel() else 0.0
    return LinearizationError(absolute=absolute, relative=absolute / denom, max_absolute=max_absolute)


def _worse(left: LinearizationError | None, right: LinearizationError) -> LinearizationError:
    if left is None:
        return right
    return LinearizationError(
        absolute=max(left.absolute, right.absolute),
        relative=max(left.relative, right.relative),
        max_absolute=max(left.max_absolute, right.max_absolute),
    )


def _standard_row_groups(cache: Mapping[str, object], residual_count: int) -> dict[str, slice]:
    groups: dict[str, slice] = {}
    offset = 0
    for name, key in (("pde", "n_pde"), ("bc", "n_bc"), ("ic", "n_ic"), ("iv", "n_iv")):
        count = int(cache.get(key, 0) or 0)
        if count > 0:
            groups[name] = slice(offset, offset + count)
            offset += count
    if offset < residual_count:
        groups["other"] = slice(offset, residual_count)
        offset = residual_count
    if offset != residual_count:
        raise RuntimeError(
            f"Standard row counts sum to {offset}, but the provider returned {residual_count} residuals."
        )
    return groups or {"all": slice(0, residual_count)}


def _collapse_dense(value: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(value)
    if value.ndim == 3:
        return value.sum(dim=0)
    if value.ndim != 2:
        raise RuntimeError(f"Expected dense normal matrix with rank 2 or 3; got {tuple(value.shape)}")
    return value


def _collapse_diagonal(value: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(value)
    if value.ndim == 2:
        return value.sum(dim=0)
    if value.ndim != 1:
        raise RuntimeError(f"Expected normal diagonal with rank 1 or 2; got {tuple(value.shape)}")
    return value


def _normal_metric(
    cache: Mapping[str, object], residual: torch.Tensor
) -> tuple[torch.Tensor, dict]:
    """Return the effective row metric and a matching provider cache.

    Residual JVP/VJP contracts are raw, while curvature providers consume
    ``sample_weights``.  Mirror the optimizer's ownership and precedence rules
    so dense, diagonal, and normal-action references audit the same operator.
    """

    def broadcast(raw, name: str) -> torch.Tensor:
        weights = torch.as_tensor(
            raw, device=residual.device, dtype=residual.real.dtype
        ).detach()
        if weights.numel() == residual.numel():
            return weights.reshape_as(residual)
        while weights.ndim > residual.ndim and weights.shape[-1] == 1:
            weights = weights.squeeze(-1)
        while weights.ndim < residual.ndim:
            weights = weights.unsqueeze(-1)
        try:
            return weights.expand_as(residual)
        except RuntimeError as error:
            raise ValueError(
                f"{name} shape {tuple(torch.as_tensor(raw).shape)} does not "
                f"broadcast to residual shape {tuple(residual.shape)}"
            ) from error

    row_weight = cache.get("row_weight")
    row_scalar = cache.get("row_weight_scalar")
    if row_weight is not None:
        components = ((row_weight, "row_weight"),)
    elif row_scalar is not None:
        components = ((row_scalar, "row_weight_scalar"),)
    else:
        components = tuple(
            (cache[key], key)
            for key in ("sample_weights", "importance_weights")
            if cache.get(key) is not None
        )
    if not components:
        return torch.ones_like(
            residual, dtype=residual.real.dtype
        ).reshape(-1), dict(cache)

    weights = torch.ones_like(residual, dtype=residual.real.dtype)
    for raw, name in components:
        weights = weights * broadcast(raw, name)
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("Normal row metric must contain only finite values")
    if bool((weights < 0).any()):
        raise ValueError("Normal row metric must be nonnegative")

    weights = weights.contiguous()
    normal_cache = dict(cache)
    normal_cache.pop("row_weight", None)
    normal_cache.pop("row_weight_scalar", None)
    normal_cache.pop("importance_weights", None)
    normal_cache["sample_weights"] = weights
    return weights.reshape(-1), normal_cache


def audit_residual_linearization(
    provider,
    *,
    cache_factory: Callable[[], dict],
    cache: dict | None = None,
    residual_from_cache: Callable[[dict], torch.Tensor] | None = None,
    direction_to_storage: Callable[[torch.Tensor], torch.Tensor] | None = None,
    row_groups: Mapping[str, slice] | None = None,
    trials: int = 2,
    seed: int = 0,
    fd_eps: Sequence[float] = (3e-6, 1e-6, 3e-7),
    full_normal_max_params: int = 256,
) -> ResidualLinearizationReport:
    """Audit a provider's residual JVP, VJP, dense and diagonal contracts.

    ``cache_factory`` must rebuild the cache on the same residual rows and must
    not call ``prepare_epoch``.  Parameter storage is restored even when a
    provider method raises.
    """

    if trials < 1:
        raise ValueError("trials must be positive")
    eps_values = tuple(float(eps) for eps in fd_eps if float(eps) > 0.0)
    if not eps_values:
        raise ValueError("fd_eps must contain at least one positive step")

    cache = cache_factory() if cache is None else cache
    residual_fn = residual_from_cache or (lambda current: current["r"])
    residual_value = torch.as_tensor(residual_fn(cache)).detach()
    residual0 = residual_value.reshape(-1)
    residual_count = int(residual0.numel())
    groups = dict(row_groups) if row_groups is not None else _standard_row_groups(cache, residual_count)

    params = [parameter for parameter in provider.parameters() if parameter.requires_grad]
    if not params:
        raise ValueError("Provider has no trainable parameters to audit.")
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()
    parameter_count = int(provider.num_parameters())
    if theta0.numel() != parameter_count:
        raise ValueError(
            "Residual audit currently requires the full provider parameter vector: "
            f"storage has {theta0.numel()} entries, provider reports {parameter_count}."
        )

    if direction_to_storage is None:
        mapper = getattr(provider, "_provider_ostp_to_tsop", None)
        if callable(mapper):
            direction_to_storage = mapper
            mapping_name = "provider_ostp_to_tsop"
        else:
            direction_to_storage = lambda direction: direction
            mapping_name = "identity"
    else:
        mapping_name = getattr(direction_to_storage, "__name__", "custom")

    generator = torch.Generator(device=theta0.device)
    generator.manual_seed(int(seed))
    fd_by_group: dict[str, LinearizationError] = {}
    adjoint_by_group: dict[str, LinearizationError] = {}
    trial_directions: list[torch.Tensor] = []
    trial_jvps: list[torch.Tensor] = []

    try:
        for _ in range(int(trials)):
            direction = torch.randn(
                parameter_count,
                generator=generator,
                device=theta0.device,
                dtype=theta0.dtype,
            )
            direction = direction / direction.norm().clamp_min(torch.finfo(direction.real.dtype).tiny)
            storage_direction = torch.as_tensor(
                direction_to_storage(direction), device=theta0.device, dtype=theta0.dtype
            ).reshape(-1)
            if storage_direction.numel() != theta0.numel():
                raise RuntimeError(
                    f"Direction mapper returned {storage_direction.numel()} storage entries; expected {theta0.numel()}."
                )

            jvp = torch.as_tensor(provider.jvp(cache, direction)).reshape(-1).detach()
            if jvp.numel() != residual_count:
                raise RuntimeError(
                    f"Provider JVP returned {jvp.numel()} rows for {residual_count} residuals."
                )
            trial_directions.append(direction)
            trial_jvps.append(jvp)

            fd_candidates: list[torch.Tensor] = []
            for eps in eps_values:
                torch.nn.utils.vector_to_parameters(theta0 + eps * storage_direction, params)
                plus = torch.as_tensor(residual_fn(cache_factory())).reshape(-1).detach()
                torch.nn.utils.vector_to_parameters(theta0 - eps * storage_direction, params)
                minus = torch.as_tensor(residual_fn(cache_factory())).reshape(-1).detach()
                if plus.numel() != residual_count or minus.numel() != residual_count:
                    raise RuntimeError("cache_factory changed the number of residual rows during finite differences.")
                fd_candidates.append((plus - minus) / (2.0 * eps))
                torch.nn.utils.vector_to_parameters(theta0, params)

            for name, row_slice in groups.items():
                candidates = [_error_metrics(jvp[row_slice], candidate[row_slice]) for candidate in fd_candidates]
                best = min(candidates, key=lambda item: (item.relative, item.max_absolute))
                fd_by_group[name] = _worse(fd_by_group.get(name), best)

                cotangent = torch.zeros_like(jvp)
                width = int(jvp[row_slice].numel())
                local = torch.randn(width, generator=generator, device=jvp.device, dtype=jvp.dtype)
                local = local / local.norm().clamp_min(torch.finfo(local.real.dtype).tiny)
                cotangent[row_slice] = local
                lhs = torch.dot(jvp.conj(), cotangent)
                vjp = torch.as_tensor(provider.vjp(cache, cotangent)).reshape(-1)
                rhs = torch.dot(direction.conj(), vjp)
                metric = _error_metrics(lhs.reshape(1), rhs.reshape(1))
                adjoint_by_group[name] = _worse(adjoint_by_group.get(name), metric)
    finally:
        torch.nn.utils.vector_to_parameters(theta0, params)

    state_restored = bool(
        torch.equal(torch.nn.utils.parameters_to_vector(params).detach(), theta0)
    )

    dense_error = diagonal_error = normal_error = None
    if parameter_count <= int(full_normal_max_params):
        row_metric, normal_cache = _normal_metric(cache, residual_value)
        basis_columns = []
        eye = torch.eye(parameter_count, device=theta0.device, dtype=theta0.dtype)
        for column in range(parameter_count):
            basis_columns.append(torch.as_tensor(provider.jvp(cache, eye[column])).reshape(-1))
        jacobian = torch.stack(basis_columns, dim=1)
        weighted_jacobian = row_metric.sqrt().to(jacobian.dtype).unsqueeze(1) * jacobian
        dense_reference = weighted_jacobian.mH.matmul(weighted_jacobian)
        diagonal_reference = weighted_jacobian.abs().square().sum(dim=0)
        dense_actual = _collapse_dense(provider.dense(normal_cache))
        diagonal_actual = _collapse_diagonal(provider.diag(normal_cache))
        dense_error = _error_metrics(dense_actual, dense_reference)
        diagonal_error = _error_metrics(diagonal_actual, diagonal_reference)

        direction = trial_directions[0]
        jvp = trial_jvps[0]
        normal_actual = torch.as_tensor(
            provider.vjp(
                normal_cache,
                row_metric.to(jvp.dtype) * jvp,
            )
        ).reshape(-1)
        normal_expected = dense_reference.matmul(direction)
        normal_error = _error_metrics(normal_actual, normal_expected)

    return ResidualLinearizationReport(
        parameter_count=parameter_count,
        residual_count=residual_count,
        parameter_mapping=mapping_name,
        fd_by_group=fd_by_group,
        adjoint_by_group=adjoint_by_group,
        dense=dense_error,
        diagonal=diagonal_error,
        normal_action=normal_error,
        state_restored=state_restored,
    )


def assert_residual_linearization(
    provider,
    *,
    fd_rtol: float = 5e-4,
    fd_atol: float = 5e-7,
    adjoint_rtol: float = 1e-9,
    adjoint_atol: float = 1e-10,
    normal_rtol: float = 1e-9,
    normal_atol: float = 1e-10,
    **audit_kwargs,
) -> ResidualLinearizationReport:
    """Run :func:`audit_residual_linearization` and raise on any failed contract."""

    report = audit_residual_linearization(provider, **audit_kwargs)
    failures: list[str] = []
    for name, metric in report.fd_by_group.items():
        if metric.relative > fd_rtol and metric.max_absolute > fd_atol:
            failures.append(
                f"{name} FD/JVP rel={metric.relative:.3e}, max_abs={metric.max_absolute:.3e}"
            )
    for name, metric in report.adjoint_by_group.items():
        if metric.relative > adjoint_rtol and metric.max_absolute > adjoint_atol:
            failures.append(
                f"{name} adjoint rel={metric.relative:.3e}, max_abs={metric.max_absolute:.3e}"
            )
    for name, metric in (
        ("dense", report.dense),
        ("diagonal", report.diagonal),
        ("normal_action", report.normal_action),
    ):
        if metric is not None and metric.relative > normal_rtol and metric.max_absolute > normal_atol:
            failures.append(
                f"{name} rel={metric.relative:.3e}, max_abs={metric.max_absolute:.3e}"
            )
    if not report.state_restored:
        failures.append("parameter state was not restored")
    if failures:
        raise AssertionError("Residual linearization audit failed: " + "; ".join(failures))
    return report


__all__ = [
    "LinearizationError",
    "ResidualLinearizationReport",
    "audit_residual_linearization",
    "assert_residual_linearization",
]
