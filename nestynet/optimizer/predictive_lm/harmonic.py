# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Small-objective HARMONIC cone geometry for Predictive LM.

The optimizer stores one row per objective in ``G``.  If ``g_i`` is row ``i``,
the primal gradient cone is ``{G.T @ lambda : lambda >= 0}``, while its dual
contains directions having non-negative inner product with every ``g_i``.  In
coefficient coordinates their intersection is therefore

    lambda >= 0,    (G G^H).real @ lambda >= 0.

The public helpers below deliberately contain no optimizer state.  This keeps
the numerically delicate, tiny-dimensional polyhedral calculation easy to test
independently from NestyNet's parameter maps and Gauss--Newton assembly.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


def real_inner(x: Tensor, y: Tensor) -> Tensor:
    """Return the real Euclidean/Hermitian inner product of two vectors."""
    if x.is_complex() or y.is_complex():
        return torch.vdot(x.reshape(-1), y.reshape(-1)).real
    return torch.dot(x.reshape(-1), y.reshape(-1))


def row_real_inner(rows: Tensor, vector: Tensor) -> Tensor:
    """Return ``Re(<rows[i], vector>)`` for every row."""
    if rows.is_complex() or vector.is_complex():
        return (rows.conj() @ vector.reshape(-1)).real
    return rows @ vector.reshape(-1)


def real_gram(rows: Tensor) -> Tensor:
    """Return the real symmetric Gram matrix of a row matrix."""
    if rows.is_complex():
        gram = (rows.conj() @ rows.transpose(0, 1)).real
    else:
        gram = rows @ rows.transpose(0, 1)
    # Remove the tiny asymmetry that can otherwise change an SVD rank decision.
    return 0.5 * (gram + gram.transpose(0, 1))


@dataclass(frozen=True)
class HarmonicConeResult:
    """Result of constructing a HARMONIC direction from objective gradients."""

    valid: bool
    reason: str
    direction: Tensor
    coefficients: Tensor
    extreme_rays: Tensor
    gram: Tensor
    cosine_gram: Tensor
    gradient_norms: Tensor
    active_mask: Tensor
    projections: Tensor


@dataclass(frozen=True)
class HarmonicStepResult:
    """One-dimensional damped-GN minimizer along a HARMONIC direction."""

    valid: bool
    reason: str
    step: Tensor
    alpha: float
    numerator: float
    gn_denominator: float
    damping_denominator: float
    predicted_reduction: Tensor | None


@dataclass(frozen=True)
class PrimalConeMembershipResult:
    """Numerical certificate for membership in the objective-gradient cone."""

    feasible: bool
    reason: str
    coefficients: Tensor
    reconstruction: Tensor
    residual_norm: float
    residual_tolerance: float
    active_mask: Tensor


def primal_cone_membership(
    gradients: Tensor,
    direction: Tensor,
    *,
    feasibility_tol: float = 1.0e-10,
    active_mask: Tensor | None = None,
) -> PrimalConeMembershipResult:
    """Test whether ``direction`` is a nonnegative combination of gradient rows.

    HARMONIC's primal cone is ``{G.T @ lambda : lambda >= 0}``.  An arbitrary
    second-order step need not lie in ``span(G.T)``, so checking only the signs
    of pseudo-inverse coefficients is insufficient.  Objective counts are
    deliberately tiny (at most eight in the guarded optimizer path); enumerating
    active coefficient supports gives a deterministic nonnegative least-squares
    certificate without adding a solver dependency.
    """
    if gradients.ndim != 2:
        raise ValueError("gradients must have shape [objectives, parameters]")
    if direction.ndim != 1 or int(direction.numel()) != int(gradients.shape[1]):
        raise ValueError("direction must be a parameter-length vector")
    m, p = int(gradients.shape[0]), int(gradients.shape[1])
    rdtype = gradients.real.dtype
    device = gradients.device
    coefficients = torch.zeros(m, dtype=rdtype, device=device)
    reconstruction = torch.zeros(p, dtype=gradients.dtype, device=device)
    if active_mask is None:
        norms = torch.linalg.vector_norm(gradients, dim=1)
        max_norm = float(norms.max().item()) if norms.numel() else 0.0
        floor = max(float(feasibility_tol), 16.0 * torch.finfo(rdtype).eps) * max(
            max_norm,
            torch.finfo(rdtype).tiny,
        )
        active_mask = norms > floor
    else:
        active_mask = active_mask.to(device=device, dtype=torch.bool).reshape(-1)
        if int(active_mask.numel()) != m:
            raise ValueError("active_mask must contain one entry per objective")

    direction_norm = float(torch.linalg.vector_norm(direction).item())
    eps = torch.finfo(rdtype).eps
    tol = max(float(feasibility_tol), 16.0 * eps)
    gradient_scale = float(torch.linalg.vector_norm(gradients).item())
    residual_tolerance = tol * max(
        direction_norm,
        eps * max(gradient_scale, 1.0),
        torch.finfo(rdtype).tiny,
    )
    if not bool(torch.isfinite(gradients).all()) or not bool(torch.isfinite(direction).all()):
        return PrimalConeMembershipResult(
            False,
            "nonfinite_input",
            coefficients,
            reconstruction,
            float("inf"),
            residual_tolerance,
            active_mask,
        )
    if direction_norm <= residual_tolerance:
        return PrimalConeMembershipResult(
            True,
            "zero_direction",
            coefficients,
            reconstruction,
            direction_norm,
            residual_tolerance,
            active_mask,
        )

    active_idx = torch.nonzero(active_mask, as_tuple=True)[0]
    if int(active_idx.numel()) == 0:
        return PrimalConeMembershipResult(
            False,
            "no_active_objectives",
            coefficients,
            reconstruction,
            direction_norm,
            residual_tolerance,
            active_mask,
        )

    active_gradients = gradients.index_select(0, active_idx)
    best = None
    best_residual = float("inf")
    ma = int(active_idx.numel())
    for support_size in range(1, ma + 1):
        for support_tuple in itertools.combinations(range(ma), support_size):
            support = torch.as_tensor(support_tuple, device=device, dtype=torch.long)
            basis = active_gradients.index_select(0, support).transpose(0, 1)
            rhs = direction
            if basis.is_complex() or rhs.is_complex():
                basis = torch.cat((basis.real, basis.imag), dim=0)
                rhs = torch.cat((rhs.real, rhs.imag), dim=0)
            try:
                candidate = torch.linalg.lstsq(
                    basis,
                    rhs.unsqueeze(1),
                    rcond=tol,
                ).solution[:, 0]
            except RuntimeError:
                continue
            coefficient_scale = max(
                float(candidate.abs().max().item()) if candidate.numel() else 0.0,
                1.0,
            )
            if float(candidate.min().item()) < -tol * coefficient_scale:
                continue
            candidate = torch.where(
                candidate.abs() <= tol * coefficient_scale,
                torch.zeros_like(candidate),
                candidate,
            ).clamp_min(0.0)
            reconstructed = candidate.to(dtype=gradients.dtype) @ active_gradients.index_select(
                0, support
            )
            residual_norm = float(
                torch.linalg.vector_norm(reconstructed - direction).item()
            )
            if residual_norm < best_residual:
                best_residual = residual_norm
                best = (support, candidate, reconstructed)

    if best is None:
        return PrimalConeMembershipResult(
            False,
            "no_nonnegative_coefficient_support",
            coefficients,
            reconstruction,
            direction_norm,
            residual_tolerance,
            active_mask,
        )
    support, candidate, reconstruction = best
    coefficients_active = torch.zeros(ma, dtype=rdtype, device=device)
    coefficients_active.index_copy_(0, support, candidate)
    coefficients.index_copy_(0, active_idx, coefficients_active)
    feasible = bool(best_residual <= residual_tolerance)
    return PrimalConeMembershipResult(
        feasible,
        "ok" if feasible else "outside_gradient_span",
        coefficients,
        reconstruction,
        best_residual,
        residual_tolerance,
        active_mask,
    )


def _empty_cone_result(
    gradients: Tensor,
    *,
    reason: str,
    gram: Tensor | None = None,
    cosine_gram: Tensor | None = None,
    gradient_norms: Tensor | None = None,
    active_mask: Tensor | None = None,
) -> HarmonicConeResult:
    m, p = int(gradients.shape[0]), int(gradients.shape[1])
    rdtype = gradients.real.dtype
    device = gradients.device
    if gram is None:
        gram = torch.zeros(m, m, dtype=rdtype, device=device)
    if cosine_gram is None:
        cosine_gram = torch.zeros_like(gram)
    if gradient_norms is None:
        gradient_norms = torch.zeros(m, dtype=rdtype, device=device)
    if active_mask is None:
        active_mask = torch.zeros(m, dtype=torch.bool, device=device)
    return HarmonicConeResult(
        valid=False,
        reason=str(reason),
        direction=torch.zeros(p, dtype=gradients.dtype, device=device),
        coefficients=torch.zeros(m, dtype=rdtype, device=device),
        extreme_rays=torch.empty(0, m, dtype=rdtype, device=device),
        gram=gram,
        cosine_gram=cosine_gram,
        gradient_norms=gradient_norms,
        active_mask=active_mask,
        projections=torch.zeros(m, dtype=rdtype, device=device),
    )


def enumerate_cone_extreme_rays(
    constraints: Tensor,
    *,
    feasibility_tol: float,
) -> Tensor:
    """Enumerate extreme rays of ``{x: constraints @ x >= 0}`` for small ``x``.

    A pointed full-dimensional cone in ``m`` dimensions has each extreme ray at
    the intersection of at least ``m-1`` independent active facets.  HARMONIC is
    intended for a handful of objectives (three in the Poisson pilot), so
    enumerating those combinations is both simpler and more reliable than
    introducing a general polyhedral dependency.
    """
    if constraints.ndim != 2:
        raise ValueError("constraints must be a rank-2 tensor")
    m = int(constraints.shape[1])
    if m <= 0:
        return constraints.new_empty((0, 0))
    if m == 1:
        one = constraints.new_ones(1)
        if bool((constraints @ one >= -float(feasibility_tol)).all()):
            return one.view(1, 1)
        return constraints.new_empty((0, 1))

    tol = max(float(feasibility_tol), 16.0 * torch.finfo(constraints.dtype).eps)

    # Positive row scaling leaves a homogeneous half-space unchanged and makes
    # feasibility/rank tolerances dimensionless even though I and Gram rows have
    # different physical units.
    row_norms = torch.linalg.vector_norm(constraints, dim=1)
    nonzero = row_norms > (torch.finfo(constraints.dtype).eps * max(1, m))
    A = constraints[nonzero]
    if int(A.shape[0]) < m - 1:
        return constraints.new_empty((0, m))
    A = A / row_norms[nonzero, None]

    rays: list[Tensor] = []
    for active_rows in itertools.combinations(range(int(A.shape[0])), m - 1):
        B = A[list(active_rows)]
        try:
            _u, singular_values, vh = torch.linalg.svd(B, full_matrices=True)
        except RuntimeError:
            continue
        if singular_values.numel() != m - 1:
            continue
        smax = float(singular_values.max().item()) if singular_values.numel() else 0.0
        rank_tol = tol * max(1.0, smax)
        if int((singular_values > rank_tol).sum().item()) != m - 1:
            continue

        ray = vh[-1]
        score = A @ ray
        if float(score.min().item()) < -tol:
            ray = -ray
            score = -score
        if float(score.min().item()) < -tol:
            continue

        ray = torch.where(ray.abs() <= 4.0 * tol, torch.zeros_like(ray), ray)
        if float(ray.min().item()) < -4.0 * tol:
            # The identity rows in HARMONIC's constraint matrix make this an
            # inexpensive explicit guard against a numerically mis-oriented ray.
            continue
        ray = ray.clamp_min(0.0)
        l1 = float(ray.sum().item())
        if not (l1 > tol):
            continue
        ray = ray / l1
        if float((A @ ray).min().item()) < -8.0 * tol:
            continue

        duplicate = False
        nr = torch.linalg.vector_norm(ray)
        for old in rays:
            cosine = real_inner(ray, old) / (
                nr * torch.linalg.vector_norm(old)
            ).clamp_min(torch.finfo(ray.dtype).tiny)
            if float(cosine.item()) >= 1.0 - 32.0 * tol:
                duplicate = True
                break
        if not duplicate:
            rays.append(ray)

    if not rays:
        return constraints.new_empty((0, m))
    return torch.stack(rays, dim=0)


def minimum_norm_feasible_simplex_point(
    constraints: Tensor,
    *,
    feasibility_tol: float,
) -> Tensor | None:
    """Return a deterministic feasible ``x`` with ``sum(x)=1``, if found.

    This is a numerical fallback, not the primary extreme-ray construction.
    The minimum-norm point of a polytope is the projection of the origin onto
    the affine hull of its active face.  For the tiny objective counts used by
    HARMONIC, enumerating possible active faces and retaining the feasible
    projection with smallest norm is inexpensive and avoids an iterative QP.
    """
    if constraints.ndim != 2:
        raise ValueError("constraints must be a rank-2 tensor")
    m = int(constraints.shape[1])
    if m <= 0:
        return None
    tol = max(float(feasibility_tol), 16.0 * torch.finfo(constraints.dtype).eps)
    row_norms = torch.linalg.vector_norm(constraints, dim=1)
    nonzero = row_norms > (torch.finfo(constraints.dtype).eps * max(1, m))
    A = constraints[nonzero]
    if int(A.shape[0]):
        A = A / row_norms[nonzero, None]

    one = torch.ones(1, m, dtype=A.dtype, device=A.device)
    rhs_one = torch.ones(1, dtype=A.dtype, device=A.device)
    best = None
    best_norm = float("inf")
    max_active = min(m - 1, int(A.shape[0]))
    for active_count in range(max_active + 1):
        for active_rows in itertools.combinations(range(int(A.shape[0])), active_count):
            C = one if not active_rows else torch.cat((one, A[list(active_rows)]), dim=0)
            rhs = torch.cat(
                (rhs_one, torch.zeros(active_count, dtype=A.dtype, device=A.device))
            )
            gram_c = C @ C.transpose(0, 1)
            try:
                if int(torch.linalg.matrix_rank(gram_c, tol=tol).item()) != int(C.shape[0]):
                    continue
                candidate = C.transpose(0, 1) @ torch.linalg.solve(gram_c, rhs)
            except RuntimeError:
                continue
            if abs(float(candidate.sum().item()) - 1.0) > 16.0 * tol:
                continue
            if int(A.shape[0]) and float((A @ candidate).min().item()) < -8.0 * tol:
                continue
            candidate = torch.where(
                candidate.abs() <= 4.0 * tol,
                torch.zeros_like(candidate),
                candidate,
            )
            if float(candidate.min().item()) < -8.0 * tol:
                continue
            candidate = candidate.clamp_min(0.0)
            candidate = candidate / candidate.sum().clamp_min(torch.finfo(candidate.dtype).tiny)
            candidate_norm = float(torch.linalg.vector_norm(candidate).item())
            if candidate_norm < best_norm - tol:
                best = candidate
                best_norm = candidate_norm
    return best


def harmonic_direction(
    gradients: Tensor,
    *,
    feasibility_tol: float = 1.0e-10,
) -> HarmonicConeResult:
    """Construct the HARMONIC common-gradient direction for row gradients.

    The returned direction points *with* the objective gradients.  A safe
    parameter update consequently has the form ``-alpha * result.direction``.
    Module weights and residual normalizations must already be present in the
    supplied rows; the optimizer survey path guarantees that convention.
    """
    if gradients.ndim != 2:
        raise ValueError("gradients must have shape [objectives, parameters]")
    m, p = int(gradients.shape[0]), int(gradients.shape[1])
    if m == 0 or p == 0:
        return _empty_cone_result(gradients, reason="empty_gradient_matrix")
    if not bool(torch.isfinite(gradients).all()):
        return _empty_cone_result(gradients, reason="nonfinite_gradients")

    tol = max(float(feasibility_tol), 16.0 * torch.finfo(gradients.real.dtype).eps)
    gram = real_gram(gradients)
    norms = gram.diagonal().clamp_min(0.0).sqrt()
    max_norm = float(norms.max().item()) if norms.numel() else 0.0
    active_floor = tol * max(max_norm, torch.finfo(norms.dtype).tiny)
    active_mask = norms > active_floor

    norm_outer = norms[:, None] * norms[None, :]
    cosine = torch.zeros_like(gram)
    nz = norm_outer > 0
    cosine[nz] = gram[nz] / norm_outer[nz]
    cosine = cosine.clamp(-1.0, 1.0)

    active_idx = torch.nonzero(active_mask, as_tuple=True)[0]
    if int(active_idx.numel()) < 2:
        return _empty_cone_result(
            gradients,
            reason="fewer_than_two_active_objectives",
            gram=gram,
            cosine_gram=cosine,
            gradient_norms=norms,
            active_mask=active_mask,
        )

    G = gradients.index_select(0, active_idx)
    Q = gram.index_select(0, active_idx).index_select(1, active_idx)
    ma = int(active_idx.numel())
    constraints = torch.cat(
        (torch.eye(ma, dtype=Q.dtype, device=Q.device), Q), dim=0
    )
    used_simplex_fallback = False
    rays_active = enumerate_cone_extreme_rays(
        constraints,
        feasibility_tol=tol,
    )
    if int(rays_active.shape[0]) == 0:
        fallback = minimum_norm_feasible_simplex_point(
            constraints,
            feasibility_tol=tol,
        )
        if fallback is None:
            return _empty_cone_result(
                gradients,
                reason="harmonized_cone_has_no_enumerated_ray",
                gram=gram,
                cosine_gram=cosine,
                gradient_norms=norms,
                active_mask=active_mask,
            )
        rays_active = fallback.unsqueeze(0)
        used_simplex_fallback = True

    mapped = rays_active.to(dtype=G.dtype) @ G
    mapped_norms = torch.linalg.vector_norm(mapped, dim=1)
    # Compare with the objective-gradient scale, not with the largest mapped
    # ray: in a degenerate cone every mapped ray can be roundoff-sized.
    mapped_floor = tol * max(max_norm, torch.finfo(norms.dtype).tiny)
    keep = mapped_norms > mapped_floor
    rays_active = rays_active[keep]
    mapped = mapped[keep]
    mapped_norms = mapped_norms[keep]
    if int(mapped.shape[0]) == 0:
        return _empty_cone_result(
            gradients,
            reason="harmonized_cone_maps_only_to_zero",
            gram=gram,
            cosine_gram=cosine,
            gradient_norms=norms,
            active_mask=active_mask,
        )

    # Deduplicate *parameter-space* rays as well.  Rank-deficient G can map two
    # genuinely different coefficient rays to the same physical direction.
    # Average all coefficient preimages in a duplicate group; keeping the first
    # one would make reported coefficients depend on objective enumeration order.
    unit_mapped = mapped / mapped_norms[:, None]
    ray_groups: list[list[int]] = []
    for j in range(int(unit_mapped.shape[0])):
        matched = False
        for group in ray_groups:
            if float(real_inner(unit_mapped[j], unit_mapped[group[0]]).item()) >= 1.0 - 32.0 * tol:
                group.append(j)
                matched = True
                break
        if not matched:
            ray_groups.append([j])
    rays_active = torch.stack(
        [rays_active[group].mean(dim=0) for group in ray_groups],
        dim=0,
    )
    mapped = rays_active.to(dtype=G.dtype) @ G
    mapped_norms = torch.linalg.vector_norm(mapped, dim=1)

    # Sum normalized extreme rays without materializing R x P again.  This also
    # exposes the equivalent non-negative coefficient vector for diagnostics.
    alpha_coeff = (rays_active / mapped_norms[:, None]).sum(dim=0)
    unified = alpha_coeff.to(dtype=G.dtype) @ G
    unified_norm = torch.linalg.vector_norm(unified)
    if not bool(torch.isfinite(unified_norm)) or float(unified_norm.item()) <= mapped_floor:
        return _empty_cone_result(
            gradients,
            reason="normalized_extreme_rays_cancelled",
            gram=gram,
            cosine_gram=cosine,
            gradient_norms=norms,
            active_mask=active_mask,
        )

    unit_direction = unified / unified_norm
    active_projection = row_real_inner(G, unit_direction)
    projection_floor = tol * norms.index_select(0, active_idx)
    if bool((active_projection < -projection_floor).any()):
        return _empty_cone_result(
            gradients,
            reason="numerical_dual_feasibility_failure",
            gram=gram,
            cosine_gram=cosine,
            gradient_norms=norms,
            active_mask=active_mask,
        )

    scale = active_projection.sum()
    if not bool(torch.isfinite(scale)) or float(scale.item()) <= active_floor:
        return _empty_cone_result(
            gradients,
            reason="zero_harmonic_scale",
            gram=gram,
            cosine_gram=cosine,
            gradient_norms=norms,
            active_mask=active_mask,
        )

    direction = scale.to(dtype=unit_direction.dtype) * unit_direction
    coeff_active = alpha_coeff * (scale / unified_norm)
    coefficients = torch.zeros(m, dtype=gram.dtype, device=gram.device)
    coefficients.index_copy_(0, active_idx, coeff_active)
    projections = row_real_inner(gradients, direction)

    rays_full = torch.zeros(
        int(rays_active.shape[0]), m, dtype=gram.dtype, device=gram.device
    )
    rays_full[:, active_idx] = rays_active
    return HarmonicConeResult(
        valid=True,
        reason="ok_simplex_fallback" if used_simplex_fallback else "ok",
        direction=direction,
        coefficients=coefficients,
        extreme_rays=rays_full,
        gram=gram,
        cosine_gram=cosine,
        gradient_norms=norms,
        active_mask=active_mask,
        projections=projections,
    )


def conflict_mask(
    gradients: Tensor,
    step: Tensor,
    *,
    feasibility_tol: float,
    active_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return objective projections, tolerances, and ascent/conflict mask."""
    projections = row_real_inner(gradients, step)
    grad_norms = torch.linalg.vector_norm(gradients, dim=1)
    step_norm = torch.linalg.vector_norm(step)
    eps = torch.finfo(projections.dtype).eps
    tol = max(float(feasibility_tol), 16.0 * eps)
    thresholds = tol * (grad_norms * step_norm).clamp_min(torch.finfo(projections.dtype).tiny)
    mask = projections > thresholds
    if active_mask is not None:
        mask = mask & active_mask.to(device=mask.device, dtype=torch.bool)
    return projections, thresholds, mask


def harmonic_damped_gn_step(
    direction: Tensor,
    total_gradient: Tensor,
    hessian_direction: Tensor,
    damping_diagonal: Tensor,
    *,
    damping: float,
    feasibility_tol: float,
) -> HarmonicStepResult:
    """Minimize the current damped GN quadratic along ``-direction``."""
    zero = torch.zeros_like(direction)
    numerator_t = real_inner(total_gradient, direction)
    gn_den_t = real_inner(direction, hessian_direction)
    damp_den_t = (damping_diagonal.to(direction.real.dtype) * direction.abs().square()).sum()
    numerator = float(numerator_t.item())
    gn_denominator = float(gn_den_t.item())
    damping_denominator = float(damp_den_t.item())
    denominator = gn_denominator + float(damping) * damping_denominator
    scale = max(
        abs(numerator), abs(gn_denominator),
        abs(float(damping) * damping_denominator), 1.0,
    )
    tol = max(float(feasibility_tol), 16.0 * torch.finfo(direction.real.dtype).eps)
    if not (torch.isfinite(torch.as_tensor(numerator)).item() and torch.isfinite(torch.as_tensor(denominator)).item()):
        return HarmonicStepResult(False, "nonfinite_line_model", zero, 0.0, numerator, gn_denominator, damping_denominator, None)
    if numerator <= tol * scale:
        return HarmonicStepResult(False, "not_descent_for_total_objective", zero, 0.0, numerator, gn_denominator, damping_denominator, None)
    if denominator <= tol * scale:
        return HarmonicStepResult(False, "nonpositive_damped_curvature", zero, 0.0, numerator, gn_denominator, damping_denominator, None)

    alpha = numerator / denominator
    step = -alpha * direction
    # Spell out Hh from H d to avoid a second operator product.
    hessian_step = -alpha * hessian_direction
    predicted = -real_inner(total_gradient, step) - 0.5 * real_inner(step, hessian_step)
    if not bool(torch.isfinite(step).all()) or not bool(torch.isfinite(predicted)):
        return HarmonicStepResult(False, "nonfinite_safe_step", zero, 0.0, numerator, gn_denominator, damping_denominator, None)
    return HarmonicStepResult(
        True,
        "ok",
        step,
        float(alpha),
        numerator,
        gn_denominator,
        damping_denominator,
        predicted,
    )
