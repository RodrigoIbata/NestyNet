# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import hashlib
import importlib.util
import json
import types
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

import nestynet

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[3]
POISSON_PATH = REPO_ROOT / "examples" / "PINNacle" / "poisson2d_c.py"
RUNNER_PATH = REPO_ROOT / "examples" / "PINNacle" / "run_poisson2d_c_soft_cone_screen.py"


def _load_soft_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(POISSON_PATH.parent))
    env = {
        "PINNACLE_POISSON2D_C_PLOTS": "0",
        "PINNACLE_POISSON2D_C_HARD_BC": "0",
        "PINNACLE_POISSON2D_C_STATIC_POINTS": "1",
        "PINNACLE_POISSON2D_C_NUM_SEGMENTS": "2",
        "PINNACLE_POISSON2D_C_MODEL_SCALE": "0.1",
        "PINNACLE_POISSON2D_C_COLL": "32",
        "PINNACLE_POISSON2D_C_N_BC": "32",
        "PINNACLE_POISSON2D_C_N_OUTER_EDGE": "8",
        "PINNACLE_POISSON2D_C_N_PER_CIRCLE": "8",
        "PINNACLE_POISSON2D_C_N_VAL": "64",
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_PINNED_SAMPLER": "random",
        "PINNACLE_POISSON2D_C_RAR_SCORE_BATCH_SIZE": "16",
        "PINNACLE_POISSON2D_C_CONE_MODE": "diagnose",
        "PINNACLE_POISSON2D_C_CONE_DIAGNOSTIC_EVERY": "1",
        "PINNACLE_POISSON2D_C_SEED": "42",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    module_name = f"poisson2d_c_soft_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, POISSON_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _clouds(mod):
    return mod.paper_csg_training_clouds(domain_count=32, boundary_count=32)


def _optimizer(mod, clouds, mode="diagnose"):
    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        force_simultaneous_solution=True,
        cone_aware_mode=mode,
        cone_diagnostic_every=1,
        max_iter=2,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        chisq_tol=0.0,
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(mod.model.parameters()),
        mod.soft_three_objective_factories(clouds),
        cfg=cfg,
    )
    for residual_module in optimizer.residual_modules:
        residual_module.providers[0].prepare_epoch(0, device=mod.device)
    return optimizer


def _quantized_point_hash(value: torch.Tensor) -> str:
    """Hash geometry at microunit precision, independent of platform libm ULPs."""
    array = value.detach().cpu().numpy()
    quantized = np.rint(array * 1_000_000.0).astype("<i8")
    return hashlib.sha256(np.ascontiguousarray(quantized).tobytes()).hexdigest()[:16]


def test_paper_csg_seed42_matches_released_cloud_geometry_and_is_rng_isolated(monkeypatch):
    mod = _load_soft_module(monkeypatch)
    torch_state = torch.random.get_rng_state().clone()
    numpy_state = np.random.get_state()
    clouds = mod.paper_csg_training_clouds()
    metadata = clouds["metadata"]

    assert torch.equal(torch.random.get_rng_state(), torch_state)
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_state[0]
    assert np.array_equal(after_numpy[1], numpy_state[1])
    assert after_numpy[2:] == numpy_state[2:]
    assert metadata["domain_raw_float32_hash"] == "ea5d8e9f937e0b0c"
    assert _quantized_point_hash(clouds["boundary_points"]) == "d8af188010ecfece"
    assert _quantized_point_hash(clouds["pde_points"]) == "12ebfee977ccae66"
    assert _quantized_point_hash(clouds["outer_points"]) == "9dfe2cefe76d5f10"
    assert _quantized_point_hash(clouds["inner_points"]) == "8d873404fb3fbe48"
    assert metadata["outer_count"] == 111
    assert metadata["inner_count"] == 1937
    assert metadata["per_circle_counts"] == [122, 243, 520, 1052]
    assert clouds["pde_points"].shape == (10_240, 2)
    assert torch.equal(
        clouds["pde_points"][: 2_048],
        clouds["boundary_points"],
    )


def test_grouped_soft_provider_is_one_shared_exact_three_way_partition(monkeypatch):
    mod = _load_soft_module(monkeypatch)
    clouds = _clouds(mod)
    owner = types.SimpleNamespace()
    modules = [factory(owner) for factory in mod.soft_three_objective_factories(clouds)]
    providers = [module.providers[0] for module in modules]
    shared = owner._poisson_soft_group_provider_state["shared_provider"]
    assert all(provider.base_provider is shared for provider in providers)

    calls = 0
    original_prepare = shared.prepare_epoch

    def recording_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(shared, "prepare_epoch", recording_prepare)
    for provider in providers:
        provider.prepare_epoch(0, device=mod.device)
    assert calls == 1

    group_caches = [provider.build_cache(None) for provider in providers]
    base_cache = shared.build_cache(None)
    grouped_residual = torch.cat(
        [provider.residuals(cache, None) for provider, cache in zip(providers, group_caches)]
    )
    grouped_rows = torch.cat(
        [provider.residual_row_jacobian(cache) for provider, cache in zip(providers, group_caches)]
    )
    base_rows = shared.residual_row_jacobian(base_cache)
    assert torch.equal(grouped_residual, base_cache["r"])
    assert torch.equal(grouped_rows, base_rows)

    direction = torch.linspace(-0.3, 0.4, grouped_rows.size(1), dtype=mod.dtype)
    for provider, cache in zip(providers, group_caches):
        rows = provider.residual_row_jacobian(cache)
        jvp = provider.jvp(cache, direction).reshape(-1)
        cotangent = torch.linspace(0.2, 0.8, rows.size(0), dtype=mod.dtype)
        assert torch.allclose(jvp, rows @ direction, atol=2e-11, rtol=2e-11)
        assert torch.allclose(
            provider.vjp(cache, cotangent).reshape(-1),
            rows.mT @ cotangent,
            atol=2e-11,
            rtol=2e-11,
        )
        assert torch.allclose(provider.dense(cache), rows.mT @ rows, atol=2e-10, rtol=2e-10)
        assert torch.allclose(
            provider.diag(cache),
            (rows * rows).sum(dim=0),
            atol=2e-10,
            rtol=2e-10,
        )


def test_soft_objective_and_canonical_start_are_exact_and_reference_free(monkeypatch):
    mod = _load_soft_module(monkeypatch)
    monkeypatch.setattr(
        mod,
        "load_reference_cloud",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("soft canonical initialization must not load FEM")
        ),
    )
    optimizer = _optimizer(mod, _clouds(mod))
    components_before = mod.soft_objective_components(optimizer)
    objective = optimizer.accum_f_sq(
        optimizer.residual_modules,
        optimizer.parameter_vector(),
    )
    assert float(objective) == pytest.approx(
        components_before["soft_task_sum"], rel=2e-13, abs=2e-13
    )

    vector_before = optimizer.parameter_vector()
    report = mod.soft_physics_canonical_initialize(optimizer)
    vector_after = optimizer.parameter_vector()
    amplitude_count = int(mod.seg_adapt.base_model.a_fit.numel())
    assert report["accepted"] is True
    assert report["candidate_components"]["soft_task_sum"] < components_before["soft_task_sum"]
    assert torch.equal(vector_after[amplitude_count:], vector_before[amplitude_count:])
    assert report["nonamplitude_update_norm"] == 0.0


def test_soft_monitor_matches_manual_tasks_without_reference(monkeypatch):
    mod = _load_soft_module(monkeypatch)
    monkeypatch.setattr(
        mod,
        "load_reference_cloud",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("soft monitor must not load FEM")
        ),
    )
    domain = mod.seeded_d4_domain_points(16, stream=91, sampler="sobol")
    outer, inner = mod.phase_shifted_boundary_components(
        outer_count=16,
        inner_count=16,
        phase=0.5,
    )
    monitor = mod.FixedSoftPhysicsMonitor(domain, outer, inner, batch_size=7)
    score = monitor.evaluate()
    target = torch.zeros(domain.size(0), 1, dtype=mod.dtype, device=mod.device)
    cache = mod.seg_adapt.build_cache(
        (domain, target),
        segments=torch.arange(mod.NUM_SEGMENTS, device=mod.device),
    )
    laplacian = mod.seg_adapt.base_model.grad_grad_trace_from_cache(cache)
    assert score.pde_mse == pytest.approx(float(laplacian.square().mean()), rel=2e-13)
    assert score.outer_boundary_mse == pytest.approx(
        float((mod.seg_adapt.forward(outer) - 1.0).square().mean()), rel=2e-13
    )
    assert score.inner_boundary_mse == pytest.approx(
        float(mod.seg_adapt.forward(inner).square().mean()), rel=2e-13
    )
    assert score.soft_task_sum == pytest.approx(
        score.pde_mse + score.outer_boundary_mse + score.inner_boundary_mse
    )


def test_paired_soft_runs_share_canonical_objective_and_expose_full_cone(monkeypatch):
    mod = _load_soft_module(monkeypatch)
    monkeypatch.setattr(
        mod,
        "load_reference_cloud",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("paired soft screen must remain reference-free")
        ),
    )
    clouds = _clouds(mod)
    domain = mod.seeded_d4_domain_points(16, stream=93, sampler="sobol")
    outer, inner = mod.phase_shifted_boundary_components(
        outer_count=16,
        inner_count=16,
        phase=0.5,
    )
    monitor = mod.FixedSoftPhysicsMonitor(domain, outer, inner, batch_size=8)

    control = mod.run_soft_three_objective_lm(
        list(mod.model.parameters()),
        clouds=clouds,
        monitor=monitor,
        total_epochs=2,
        checkpoint_every=1,
        cone_mode="diagnose",
        canonical_init=True,
        log_prefix="soft-control-test",
    )

    # The production pair runs in separate processes.  Reloading is important:
    # a NestyNet segmented model changes lazy parameter shapes on its first solve.
    active_mod = _load_soft_module(monkeypatch)
    monkeypatch.setattr(
        active_mod,
        "load_reference_cloud",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("paired soft screen must remain reference-free")
        ),
    )
    active_clouds = _clouds(active_mod)
    active_domain = active_mod.seeded_d4_domain_points(16, stream=93, sampler="sobol")
    active_outer, active_inner = active_mod.phase_shifted_boundary_components(
        outer_count=16,
        inner_count=16,
        phase=0.5,
    )
    active_monitor = active_mod.FixedSoftPhysicsMonitor(
        active_domain,
        active_outer,
        active_inner,
        batch_size=8,
    )
    active = active_mod.run_soft_three_objective_lm(
        list(active_mod.model.parameters()),
        clouds=active_clouds,
        monitor=active_monitor,
        total_epochs=2,
        checkpoint_every=1,
        cone_mode="harmonic_on_violation",
        canonical_init=True,
        log_prefix="soft-active-test",
    )

    assert control["initial_parameter_hash"] == active["initial_parameter_hash"]
    control_canonical = control["canonical_init"]
    active_canonical = active["canonical_init"]
    assert control_canonical["accepted"] is True
    assert active_canonical["accepted"] is True
    assert control_canonical["nonamplitude_update_norm"] == 0.0
    assert active_canonical["nonamplitude_update_norm"] == 0.0
    assert control["objective_components_start"]["soft_task_sum"] == pytest.approx(
        active["objective_components_start"]["soft_task_sum"],
        rel=5e-3,
        abs=5e-12,
    )
    assert active["cone"]["interventions_total"] >= 1
    assert active["cone"]["infeasibilities_total"] >= 1
    assert active["cone"]["history"]
    assert active["cone"]["history"][0]["labels"] == [
        "pde",
        "outer_boundary",
        "inner_boundary",
    ]
    assert all(
        entry["final_primal_feasible"]
        for entry in active["cone"]["history"]
        if entry["intervention_applied"]
    )
    json.dumps(active["cone"], allow_nan=False)


def test_soft_runner_gate_requires_a_matched_two_percent_physics_win(monkeypatch):
    module_name = f"poisson_soft_runner_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, RUNNER_PATH)
    runner = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(runner)

    base_metrics = {
        "soft_task_sum": 10.0,
        "pde_mse": 4.0,
        "outer_boundary_mse": 3.0,
        "inner_boundary_mse": 3.0,
    }
    active_metrics = {
        "soft_task_sum": 9.7,
        "pde_mse": 3.9,
        "outer_boundary_mse": 2.9,
        "inner_boundary_mse": 2.9,
    }
    config = {
        "cone_mode": "diagnose",
        "sampling_mode": "paper_csg",
        "cone_feasibility_tol": 1.0e-10,
    }
    provenance = {
        key: "same"
        for key in (
            "initial_parameter_hash",
            "post_canonical_parameter_hash",
            "training_cloud_hash_bundle",
            "primary_monitor_hash_bundle",
            "confirmation_monitor_hash_bundle",
        )
    }
    control = {
        "seed": 42,
        "official_reference_loaded": False,
        "config": config,
        "provenance": provenance,
        "selection": {"primary": base_metrics, "confirmation": base_metrics},
        "optimizer": {"completed_iterations": 800, "requested_iterations": 800},
        "cone": {"feasibility_tol": 1.0e-10},
    }
    active = {
        "seed": 42,
        "official_reference_loaded": False,
        "config": {**config, "cone_mode": "harmonic_on_violation"},
        "provenance": provenance,
        "selection": {"primary": active_metrics, "confirmation": active_metrics},
        "optimizer": {"completed_iterations": 800, "requested_iterations": 800},
        "cone": {"interventions_total": 1, "feasibility_tol": 1.0e-10},
        "gate": {"control_output": "/tmp/control.json"},
    }
    gate = runner.evaluate_gate(active, control)
    assert gate["passed"] is True
    control["optimizer"]["completed_iterations"] = 799
    assert runner.evaluate_gate(active, control)["passed"] is False
    control["optimizer"]["completed_iterations"] = 800
    active["cone"]["feasibility_tol"] = 1.0e-9
    with pytest.raises(ValueError, match="tolerances differ"):
        runner.evaluate_gate(active, control)
    active["cone"]["feasibility_tol"] = 1.0e-10
    active["selection"]["confirmation"] = dict(base_metrics)
    assert runner.evaluate_gate(active, control)["passed"] is False
    active["provenance"] = {**provenance, "training_cloud_hash_bundle": "different"}
    with pytest.raises(ValueError, match="hashes differ"):
        runner.evaluate_gate(active, control)
