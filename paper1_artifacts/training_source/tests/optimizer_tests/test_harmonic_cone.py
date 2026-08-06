# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import json

import pytest
import torch

import nestynet
from nestynet.optimizer.predictive_lm.blocks import BlockwiseMixin
from nestynet.optimizer.predictive_lm.harmonic import (
    conflict_mask,
    harmonic_damped_gn_step,
    harmonic_direction,
    primal_cone_membership,
)

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def test_cone_json_scalar_accepts_real_valued_complex_diagnostics():
    assert BlockwiseMixin._cone_json_float(torch.tensor(2.5 + 0.0j)) == 2.5
    assert BlockwiseMixin._cone_json_float(torch.tensor(2.5 + 1.0j)) is None


def test_harmonic_direction_is_in_primal_and_dual_cones():
    gradients = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=DTYPE,
    )
    result = harmonic_direction(gradients, feasibility_tol=1.0e-12)

    assert result.valid, result.reason
    assert result.extreme_rays.shape == (3, 3)
    assert bool((result.coefficients >= -1.0e-12).all())
    torch.testing.assert_close(
        result.direction,
        result.coefficients.to(gradients.dtype) @ gradients,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert bool((result.gram @ result.coefficients >= -1.0e-11).all())
    assert bool((result.projections >= -1.0e-11).all())


def test_harmonic_direction_reports_zero_physical_cone():
    gradients = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=DTYPE)
    result = harmonic_direction(gradients, feasibility_tol=1.0e-12)

    assert not result.valid
    assert result.reason == "harmonized_cone_maps_only_to_zero"
    assert torch.equal(result.direction, torch.zeros_like(result.direction))


def test_primal_cone_membership_checks_span_and_nonnegative_coefficients():
    gradients = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=DTYPE,
    )
    inside = primal_cone_membership(
        gradients,
        torch.tensor([2.0, 3.0, 0.0], dtype=DTYPE),
        feasibility_tol=1.0e-12,
    )
    outside_span = primal_cone_membership(
        gradients,
        torch.tensor([2.0, 3.0, 1.0], dtype=DTYPE),
        feasibility_tol=1.0e-12,
    )
    negative_coefficient = primal_cone_membership(
        gradients,
        torch.tensor([-1.0, 2.0, 0.0], dtype=DTYPE),
        feasibility_tol=1.0e-12,
    )

    assert inside.feasible and inside.reason == "ok"
    torch.testing.assert_close(
        inside.coefficients,
        torch.tensor([2.0, 3.0], dtype=DTYPE),
    )
    assert not outside_span.feasible
    assert outside_span.reason == "outside_gradient_span"
    assert outside_span.residual_norm > outside_span.residual_tolerance
    assert not negative_coefficient.feasible


def test_duplicate_gradient_merge_is_permutation_symmetric():
    gradients = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        dtype=DTYPE,
    )
    permutation = torch.tensor([2, 1, 0])
    result = harmonic_direction(gradients, feasibility_tol=1.0e-12)
    permuted = harmonic_direction(
        gradients.index_select(0, permutation),
        feasibility_tol=1.0e-12,
    )

    assert result.valid and permuted.valid
    torch.testing.assert_close(result.direction, permuted.direction, rtol=1.0e-12, atol=1.0e-12)
    torch.testing.assert_close(
        result.coefficients,
        permuted.coefficients.index_select(0, torch.argsort(permutation)),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert result.coefficients[0] == pytest.approx(result.coefficients[1])
    torch.testing.assert_close(
        result.direction,
        result.coefficients @ gradients,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_safe_line_step_replaces_a_conflicting_direction():
    gradients = torch.tensor(
        [[-2.0, -2.0], [-2.0, -1.0], [-0.5, 1.0]],
        dtype=DTYPE,
    )
    cone = harmonic_direction(gradients, feasibility_tol=1.0e-12)
    assert cone.valid, cone.reason

    hessian = gradients.T @ gradients
    total_gradient = gradients.sum(dim=0)
    damping_diag = hessian.diagonal().clamp_min(hessian.diagonal().median())
    ordinary_step = torch.linalg.solve(
        hessian + 100.0 * torch.diag(damping_diag),
        -total_gradient,
    )
    _ordinary_projection, _ordinary_tol, ordinary_conflicts = conflict_mask(
        gradients,
        ordinary_step,
        feasibility_tol=1.0e-12,
        active_mask=cone.active_mask,
    )
    assert bool(ordinary_conflicts.any())

    safe = harmonic_damped_gn_step(
        cone.direction,
        total_gradient,
        hessian @ cone.direction,
        damping_diag,
        damping=100.0,
        feasibility_tol=1.0e-12,
    )
    assert safe.valid, safe.reason
    safe_projection, _safe_tol, safe_conflicts = conflict_mask(
        gradients,
        safe.step,
        feasibility_tol=1.0e-12,
        active_mask=cone.active_mask,
    )
    assert not bool(safe_conflicts.any())
    assert bool((safe_projection < 0.0).all())
    assert safe.predicted_reduction is not None
    assert float(safe.predicted_reduction) > 0.0


def _cone_problem(mode: str, rows: torch.Tensor | None = None):
    if rows is None:
        rows = torch.tensor(
            [[-2.0, -2.0], [-2.0, -1.0], [-0.5, 1.0]],
            dtype=DTYPE,
            device=DEVICE,
        )
    model = torch.nn.Linear(
        int(rows.shape[1]), 1, bias=False, dtype=DTYPE, device=DEVICE
    )
    with torch.no_grad():
        model.weight.zero_()

    factories = []
    for index, row in enumerate(rows):
        x = row.reshape(1, -1).clone()
        y = -torch.ones(1, 1, dtype=DTYPE, device=DEVICE)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y),
            batch_size=1,
            shuffle=False,
        )

        def factory(_opt, loader=loader, index=index):
            adaptor = nestynet.adaptors.AutogradAdaptor(model)
            module = nestynet.optimizer.ResidualsModule(
                [adaptor],
                dataloader=loader,
                device=DEVICE,
            )
            module.cone_objective = True
            module.cone_label = f"objective_{index}"
            return module

        factories.append(factory)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        force_simultaneous_solution=True,
        cone_aware_mode=mode,
        cone_feasibility_tol=1.0e-12,
        cone_diagnostic_every=1,
        lam0=100.0,
        max_iter=1,
        iter_info=10**9,
        chisq_tol=1.0e-30,
        spla_enable=False,
        enable_parameter_scaling=False,
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        factories,
        cfg=cfg,
    )
    return model, optimizer, rows


def test_diagnose_mode_is_trajectory_identical_to_off():
    model_off, optimizer_off, _ = _cone_problem("none")
    model_diag, optimizer_diag, _ = _cone_problem("diagnose")

    loss_off, _ = optimizer_off.step()
    loss_diag, _ = optimizer_diag.step()

    assert loss_diag == loss_off
    assert torch.equal(model_diag.weight, model_off.weight)
    assert optimizer_off.state["cone_history"] == []
    assert len(optimizer_diag.state["cone_history"]) == 1
    assert optimizer_diag.state["cone_interventions_total"] == 0


def test_direct_lm_intervention_rechecks_realized_safe_step_and_logs_json():
    model, optimizer, gradients = _cone_problem("harmonic_on_conflict")

    optimizer.step()

    assert optimizer.state["cone_conflicts_total"] == 1
    assert optimizer.state["cone_interventions_total"] == 1
    assert len(optimizer.state["cone_history"]) == 1
    entry = optimizer.state["cone_history"][0]
    assert entry["conflict"] is True
    assert entry["intervention_applied"] is True
    assert entry["intervention_reason"] == "harmonic_safe_line_step"
    assert entry["final_conflict_indices"] == []
    assert all(value <= 0.0 for value in entry["final_directional_derivatives"])
    json.dumps(optimizer.state["cone_history"], allow_nan=False)

    realized_step = model.weight.detach().reshape(-1)
    assert bool((gradients @ realized_step < 0.0).all())


def test_intervention_recovers_counters_missing_from_legacy_state():
    _model, optimizer, _gradients = _cone_problem("harmonic_on_conflict")
    counter_keys = (
        "cone_conflicts_total",
        "cone_infeasibilities_total",
        "cone_violations_total",
        "cone_interventions_total",
    )
    for key in counter_keys:
        optimizer.state.pop(key)

    optimizer.step()

    assert all(isinstance(optimizer.state[key], int) for key in counter_keys)
    assert optimizer.state["cone_interventions_total"] == 1


def test_diagnosis_recovers_all_legacy_counters_without_an_intervention():
    _model, optimizer, _gradients = _cone_problem("diagnose")
    counter_keys = (
        "cone_conflicts_total",
        "cone_infeasibilities_total",
        "cone_violations_total",
        "cone_interventions_total",
    )
    for key in counter_keys:
        optimizer.state.pop(key)

    optimizer.step()

    assert all(isinstance(optimizer.state[key], int) for key in counter_keys)
    assert optimizer.state["cone_interventions_total"] == 0


def test_full_violation_mode_intervenes_on_a_nonconflicting_infeasible_lm_step():
    gradients = torch.tensor(
        [
            [0.6614, 0.2669, 0.0617, 0.6213],
            [-0.4519, -0.1661, -1.5228, 0.3817],
            [-1.0276, -0.5631, -0.8923, -0.0583],
        ],
        dtype=DTYPE,
        device=DEVICE,
    )
    _model, optimizer, _ = _cone_problem("harmonic_on_violation", gradients)

    optimizer.step()

    entry = optimizer.state["cone_history"][0]
    assert entry["conflict"] is False
    assert entry["primal_feasible"] is False
    assert entry["violation"] is True
    assert entry["intervention_applied"] is True
    assert entry["final_conflict_indices"] == []
    assert entry["final_primal_feasible"] is True
    assert optimizer.state["cone_conflicts_total"] == 0
    assert optimizer.state["cone_infeasibilities_total"] == 1
    assert optimizer.state["cone_violations_total"] == 1


def test_intervention_mode_requires_guarded_direct_configuration():
    with pytest.raises(ValueError, match="direct-LM pilot"):
        nestynet.optimizer.Predictive_LM_Optimizer(
            list(torch.nn.Linear(1, 1, dtype=DTYPE).parameters()),
            [],
            cfg=nestynet.optimizer.LMConfig(
                cone_aware_mode="harmonic_on_conflict",
            ),
        )


def test_intervention_mode_rejects_schur_reduction():
    config = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        force_simultaneous_solution=True,
        use_schur=True,
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
        cone_aware_mode="harmonic_on_conflict",
    )
    with pytest.raises(ValueError, match="use_schur=False"):
        nestynet.optimizer.Predictive_LM_Optimizer(
            list(torch.nn.Linear(1, 1, dtype=DTYPE).parameters()),
            [],
            cfg=config,
        )


def test_intervention_runtime_guard_rejects_late_schur_enablement():
    _model, optimizer, _gradients = _cone_problem("harmonic_on_conflict")
    optimizer.use_schur = True

    with pytest.raises(RuntimeError, match="use_schur=False"):
        optimizer.step()


def test_diagnose_mode_rejects_more_than_eight_tagged_objectives():
    gradients = torch.arange(18, dtype=DTYPE, device=DEVICE).reshape(9, 2) + 1.0
    with pytest.raises(ValueError, match="at most eight"):
        _cone_problem("diagnose", gradients)
