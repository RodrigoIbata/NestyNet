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

import nestynet
from nestynet.optimizer.gauss_newton_ops import MatFreeJTJ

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
        "PINNACLE_POISSON2D_C_COLL": "16",
        "PINNACLE_POISSON2D_C_N_BC": "32",
        "PINNACLE_POISSON2D_C_N_OUTER_EDGE": "8",
        "PINNACLE_POISSON2D_C_N_PER_CIRCLE": "8",
        "PINNACLE_POISSON2D_C_N_VAL": "64",
        "PINNACLE_POISSON2D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_POISSON2D_C_PINNED_SAMPLER": "random",
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_POINTS": "32",
        "PINNACLE_POISSON2D_C_PHYSICS_CHECKPOINT_EVERY": "1",
        "PINNACLE_POISSON2D_C_RAR_SCORE_BATCH_SIZE": "16",
        "PINNACLE_POISSON2D_C_SEED": "913",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    module_name = f"poisson2d_c_adaptive_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, POISSON_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _optimizer_for_points(
    mod,
    points,
    weights=None,
    *,
    strategy="direct_solve",
    spla_enable=False,
):
    def factory(_optimizer):
        return mod.poisson_factory(
            _optimizer,
            collocation_points=points,
            collocation_weights=weights,
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy=strategy,
        max_iter=2,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        spla_enable=spla_enable,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(mod.model.parameters()), [factory], cfg=cfg
    )
    provider = optimizer.residual_modules[0].providers[0]
    provider.prepare_epoch(0, device=mod.device)
    return optimizer, provider


def _optimizer_for_strong_energy(
    mod,
    strong_points,
    energy_points,
    *,
    energy_weight,
    strategy="direct_solve",
):
    def strong_factory(_optimizer):
        return mod.poisson_factory(
            _optimizer,
            collocation_points=strong_points,
        )

    def energy_factory(_optimizer):
        return mod.dirichlet_energy_factory(
            _optimizer,
            collocation_points=energy_points,
            module_weight=energy_weight,
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy=strategy,
        max_iter=2,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        spla_enable=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(mod.model.parameters()),
        [strong_factory, energy_factory],
        cfg=cfg,
    )
    for residual_module in optimizer.residual_modules:
        for provider in residual_module.providers:
            provider.prepare_epoch(0, device=mod.device)
    return optimizer


def test_seeded_cloud_is_deterministic_valid_and_rng_isolated(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    torch.manual_seed(112233)
    state = torch.random.get_rng_state().clone()
    first = mod.seeded_domain_points(64, stream=17)
    assert torch.equal(torch.random.get_rng_state(), state)
    second = mod.seeded_domain_points(64, stream=17)

    assert torch.equal(first, second)
    assert bool(mod.outside_circles_mask(first, mod.CIRCLES).all())
    assert bool((first[:, 0] >= mod.BOUNDS[0]).all())
    assert bool((first[:, 0] <= mod.BOUNDS[1]).all())
    assert bool((first[:, 1] >= mod.BOUNDS[2]).all())
    assert bool((first[:, 1] <= mod.BOUNDS[3]).all())


def test_d4_cloud_contains_complete_contiguous_orbits(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_d4_domain_points(24, stream=23)
    seeds = points.reshape(-1, 8, 2)[:, 0]
    assert torch.equal(points, mod.d4_orbit(seeds))
    assert bool(mod.outside_circles_mask(points, mod.CIRCLES).all())
    with pytest.raises(ValueError, match="multiple of 8"):
        mod.seeded_d4_domain_points(10, stream=23)


def test_explicit_provider_installs_an_immutable_cloud_without_rng_draws(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(24, stream=31)
    provider = mod.poisson_factory(None, collocation_points=points).providers[0]
    torch.manual_seed(778899)
    state = torch.random.get_rng_state().clone()

    assert provider.prepare_epoch(0, device=mod.device) is True
    assert torch.equal(torch.random.get_rng_state(), state)
    assert provider.prepare_epoch(1, device=mod.device) is False
    assert torch.equal(provider._x, points)
    assert provider.n_collocation == points.size(0)
    assert torch.equal(provider.build_cache(data=None)["x"], points)


def test_physics_monitor_and_checkpoint_are_reference_free_and_restorable(monkeypatch):
    mod = _load_poisson_module(monkeypatch)

    def forbidden_reference(*_args, **_kwargs):
        raise AssertionError("official reference must not participate in physics selection")

    monkeypatch.setattr(mod, "load_reference_cloud", forbidden_reference)
    points = mod.seeded_d4_domain_points(32, stream=41)
    monitor = mod.FixedPhysicsMonitor(points, batch_size=7)
    score = monitor.evaluate()
    jet = mod.hard_solution_jet(points)
    expected_energy = 0.5 * jet["gradient"].square().sum(dim=-1).mean()
    assert score.dirichlet_energy == pytest.approx(float(expected_energy), rel=1e-13)

    optimizer, _provider = _optimizer_for_points(mod, points)
    tracker = mod.PhysicsCheckpointTracker("dirichlet_energy")
    saved = optimizer.parameter_vector()
    assert tracker.consider(
        optimizer, score, iteration=0, block=0, label="initial"
    )
    assert not tracker.consider(
        optimizer, score, iteration=1, block=0, label="tie"
    )
    optimizer.load_parameter_vector(saved + 0.02)
    assert not torch.equal(optimizer.parameter_vector(), saved)
    tracker.restore(optimizer)
    assert torch.equal(optimizer.parameter_vector(), saved)


def test_physics_checkpoint_residual_cap_rejects_low_energy_infeasible_state(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(16, stream=43, sampler="random")
    optimizer, _provider = _optimizer_for_points(mod, points)
    tracker = mod.PhysicsCheckpointTracker(
        "dirichlet_energy",
        max_residual_mse=10.0,
    )
    infeasible = mod.PhysicsValidationScore(
        dirichlet_energy=1.0,
        residual_mse=10.1,
        residual_mean_abs=1.0,
        residual_p95_abs=2.0,
        residual_max_abs=3.0,
    )
    feasible = mod.PhysicsValidationScore(
        dirichlet_energy=2.0,
        residual_mse=9.9,
        residual_mean_abs=1.0,
        residual_p95_abs=2.0,
        residual_max_abs=3.0,
    )
    assert tracker.consider(
        optimizer,
        infeasible,
        iteration=0,
        block=0,
        label="infeasible",
    ) is False
    assert tracker.consider(
        optimizer,
        feasible,
        iteration=1,
        block=0,
        label="feasible",
    ) is True
    assert tracker.best_iteration == 1
    assert tracker.history[0]["eligible"] is False
    assert tracker.history[1]["eligible"] is True


def test_two_axis_objective_is_exactly_twice_discrete_dirichlet_energy(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(32, stream=47)

    def factory(_optimizer):
        return mod.dirichlet_energy_factory(
            _optimizer, collocation_points=points
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=2,
        iter_info=0,
        verbose=False,
        log_to_console=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(mod.model.parameters()), [factory], cfg=cfg
    )
    providers = optimizer.residual_modules[0].providers
    for provider in providers:
        assert provider.prepare_epoch(0, device=mod.device) is True
    objective = optimizer.accum_f_sq(
        optimizer.residual_modules, optimizer.parameter_vector()
    )
    energy = mod.FixedPhysicsMonitor(points, batch_size=11).evaluate().dirichlet_energy

    assert len(providers) == 2
    assert torch.equal(providers[0]._x, providers[1]._x)
    assert optimizer.parameter_vector().numel() == sum(
        parameter.numel() for parameter in mod.model.parameters()
    )
    assert float(objective) == pytest.approx(2.0 * energy, rel=2e-13, abs=2e-13)


def test_simultaneous_objective_has_exact_physical_energy_coefficient(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    strong_points = mod.seeded_domain_points(24, stream=48, sampler="random")
    energy_points = mod.seeded_d4_domain_points(32, stream=49, sampler="random")
    energy_weight = 0.037
    optimizer = _optimizer_for_strong_energy(
        mod,
        strong_points,
        energy_points,
        energy_weight=energy_weight,
    )

    strong_provider = optimizer.residual_modules[0].providers[0]
    energy_providers = optimizer.residual_modules[1].providers
    strong_mse = strong_provider.build_cache(data=None)["r"].square().mean()
    axis_mse = [provider.build_cache(data=None)["r"].square().mean() for provider in energy_providers]
    physical_energy = 0.5 * sum(axis_mse)
    f_sq = optimizer.accum_f_sq(
        optimizer.residual_modules,
        optimizer.parameter_vector(),
    )

    assert torch.equal(energy_providers[0]._x, energy_providers[1]._x)
    assert torch.equal(energy_providers[0]._x, energy_points)
    assert optimizer.parameter_vector().numel() == sum(
        parameter.numel() for parameter in mod.model.parameters()
    )
    assert float(0.5 * f_sq) == pytest.approx(
        float(0.5 * strong_mse + energy_weight * physical_energy),
        rel=3e-13,
        abs=3e-13,
    )


def test_simultaneous_strong_energy_step_agrees_across_lm_strategies(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    strong_points = mod.seeded_domain_points(20, stream=50, sampler="random")
    energy_points = mod.seeded_d4_domain_points(24, stream=52, sampler="random")
    reset = _optimizer_for_strong_energy(
        mod,
        strong_points,
        energy_points,
        energy_weight=0.03,
    )
    initial = reset.parameter_vector()
    results = {}

    for strategy in ("direct_solve", "explicit", "matfree"):
        reset.load_parameter_vector(initial)
        optimizer = _optimizer_for_strong_energy(
            mod,
            strong_points,
            energy_points,
            energy_weight=0.03,
            strategy=strategy,
        )
        before = float(
            optimizer.accum_f_sq(
                optimizer.residual_modules,
                optimizer.parameter_vector(),
            )
        )
        after, _ = optimizer.step()
        results[strategy] = (before, float(after), optimizer.parameter_vector())

    direct_before, direct_after, direct_vector = results["direct_solve"]
    for strategy in ("explicit", "matfree"):
        before, after, vector = results[strategy]
        assert before == pytest.approx(direct_before, rel=2e-13, abs=2e-13)
        assert after == pytest.approx(direct_after, rel=2e-12, abs=2e-12)
        assert torch.allclose(vector, direct_vector, rtol=3e-11, atol=3e-12)


def test_physics_canonical_start_never_increases_training_residual(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(
        mod,
        "load_reference_cloud",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("canonical initialization must not load the official reference")
        ),
    )
    points = mod.seeded_domain_points(48, stream=51)
    optimizer, provider = _optimizer_for_points(mod, points)
    before = float(provider.build_cache(data=None)["r"].square().mean())
    report = mod.physics_canonical_initialize(optimizer, provider)
    after = float(provider.build_cache(data=None)["r"].square().mean())

    assert report["enabled"] is True
    assert report["initial_residual_mse"] == pytest.approx(before, rel=1e-13)
    assert after <= before + 1e-12
    assert report["accepted"] is (after < before)
    if report["accepted"]:
        assert report["candidate_residual_mse"] == pytest.approx(after, rel=1e-13)


def test_lm_selection_path_never_loads_the_official_reference(monkeypatch):
    mod = _load_poisson_module(monkeypatch)

    def forbidden_reference(*_args, **_kwargs):
        raise AssertionError("training and checkpoint selection must be reference-free")

    monkeypatch.setattr(mod, "load_reference_cloud", forbidden_reference)
    run = mod.run_lm_blocks(
        list(mod.model.parameters()),
        total_epochs=1,
        adaptive=False,
        checkpoint=True,
        log_prefix="test",
    )

    assert run["global_iterations"] == 1
    assert run["canonical_init"] is not None
    assert run["tracker"].best_vector is not None
    assert len(run["tracker"].history) >= 2
    assert run["terminal_physics"] is not None


def test_additive_rar_is_deterministic_and_preserves_existing_points(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(mod, "RAR_MODE", "add")
    monkeypatch.setattr(mod, "RAR_POOL_SIZE", 64)
    monkeypatch.setattr(mod, "RAR_ADD_POINTS", 8)
    monkeypatch.setattr(mod, "RAR_SCORE_BATCH_SIZE", 16)
    monkeypatch.setattr(mod, "RAR_D4_ORBITS", False)
    current = mod.seeded_domain_points(32, stream=61)
    anchors = current[:8]
    torch.manual_seed(445566)
    state = torch.random.get_rng_state().clone()

    first, diagnostics = mod.residual_adaptive_refine(
        current, anchor_points=anchors, round_index=0
    )
    second, _ = mod.residual_adaptive_refine(
        current, anchor_points=anchors, round_index=0
    )

    assert torch.equal(torch.random.get_rng_state(), state)
    assert torch.equal(first, second)
    assert torch.equal(first[: current.size(0)], current)
    assert first.size(0) == current.size(0) + 8
    assert bool(mod.outside_circles_mask(first, mod.CIRCLES).all())
    assert diagnostics["mode"] == "add"
    assert diagnostics["added_points"] == 8


def test_importance_proposal_is_deterministic_weighted_and_rng_isolated(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    torch.manual_seed(987654)
    rng_state = torch.random.get_rng_state().clone()
    first_points, first_weights, first_diag = mod.importance_adaptive_resample(
        round_index=0,
        sample_count=256,
        pool_size=1024,
        adaptive_fraction=0.25,
        score_power=1.0,
        score_quantile=0.99,
        likelihood_ratio_cap=16.0,
        d4_orbits=False,
        candidate_sampler="random",
    )
    second_points, second_weights, second_diag = mod.importance_adaptive_resample(
        round_index=0,
        sample_count=256,
        pool_size=1024,
        adaptive_fraction=0.25,
        score_power=1.0,
        score_quantile=0.99,
        likelihood_ratio_cap=16.0,
        d4_orbits=False,
        candidate_sampler="random",
    )

    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert torch.equal(first_points, second_points)
    assert torch.equal(first_weights, second_weights)
    assert first_diag == second_diag
    assert bool(mod.outside_circles_mask(first_points, mod.CIRCLES).all())
    assert bool(torch.isfinite(first_weights).all())
    assert bool((first_weights > 0).all())
    assert first_weights.max() <= 1.0 / 0.75 + 1e-12
    assert first_diag["self_normalized"] is False
    assert first_diag["with_replacement"] is True
    assert first_diag["point_weight_hash"] == mod._tensor_bundle_hash(
        first_points, first_weights
    )
    assert first_diag["draw_weight_ess_fraction"] > 0.6
    assert first_diag["duplicate_fraction"] < 0.35

    other_points, other_weights, other_diag = mod.importance_adaptive_resample(
        round_index=1,
        sample_count=256,
        pool_size=1024,
        adaptive_fraction=0.25,
        d4_orbits=False,
        candidate_sampler="random",
    )
    assert other_diag["candidate_pool_hash"] != first_diag["candidate_pool_hash"]
    assert not torch.equal(other_points, first_points)
    assert not torch.equal(other_weights, first_weights)


def test_uniform_refresh_uses_the_same_isolated_sampler_with_unit_weights(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points, weights, diagnostics = mod.importance_adaptive_resample(
        round_index=0,
        sample_count=128,
        pool_size=512,
        adaptive_fraction=0.0,
        d4_orbits=False,
        candidate_sampler="random",
    )
    assert points.shape == (128, 2)
    assert torch.equal(weights, torch.ones_like(weights))
    assert diagnostics["mode"] == "uniform_refresh"
    assert diagnostics["uniform_draws"] == 128
    assert diagnostics["adaptive_draws"] == 0
    assert diagnostics["draw_weight_ess_fraction"] == pytest.approx(1.0)


def test_deterministic_mixture_balance_estimator_is_conditionally_unbiased(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    category_count = 97
    uniform = torch.full((category_count,), 1.0 / category_count, dtype=torch.float64)
    signal = torch.linspace(0.2, 4.0, category_count, dtype=torch.float64).square()
    adaptive = mod._capped_probability(signal, likelihood_ratio_cap=12.0)
    values = 0.3 + torch.linspace(-1.0, 2.0, category_count, dtype=torch.float64).pow(2)
    target = (uniform * values).sum()
    draw_count = 512
    requested_fraction = 0.25

    indices, weights, mixture, uniform_draws, adaptive_draws = (
        mod._deterministic_mixture_draws(
            adaptive,
            draw_count,
            adaptive_fraction=requested_fraction,
            stream=72_000,
        )
    )
    effective_fraction = adaptive_draws / draw_count
    balance = uniform / mixture
    exact_expectation = (
        (uniform_draws / draw_count) * (uniform * balance * values).sum()
        + effective_fraction * (adaptive * balance * values).sum()
    )
    assert exact_expectation == pytest.approx(float(target), rel=3e-14, abs=3e-14)
    assert torch.equal(weights, balance[indices])

    estimates = []
    unweighted_estimates = []
    for stream in range(72_100, 72_164):
        draw_indices, draw_weights, _mixture, _uniform_count, _adaptive_count = (
            mod._deterministic_mixture_draws(
                adaptive,
                draw_count,
                adaptive_fraction=requested_fraction,
                stream=stream,
            )
        )
        estimates.append((draw_weights * values[draw_indices]).mean())
        unweighted_estimates.append(values[draw_indices].mean())
    estimates = torch.stack(estimates)
    unweighted_estimates = torch.stack(unweighted_estimates)
    standard_error = estimates.std(unbiased=True) / estimates.numel() ** 0.5
    assert abs(float(estimates.mean() - target)) <= max(4.5 * float(standard_error), 0.006)
    assert abs(float(unweighted_estimates.mean() - target)) > 0.03


def test_d4_importance_proposal_keeps_orbits_and_weights_together(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points, weights, diagnostics = mod.importance_adaptive_resample(
        round_index=2,
        sample_count=64,
        pool_size=512,
        adaptive_fraction=0.25,
        d4_orbits=True,
        candidate_sampler="random",
    )
    seeds = points.reshape(-1, 8, 2)[:, 0]
    assert torch.equal(points, mod.d4_orbit(seeds))
    assert torch.equal(weights.reshape(-1, 8), weights.reshape(-1, 8)[:, :1].expand(-1, 8))
    assert diagnostics["group_size"] == 8
    with pytest.raises(ValueError, match="complete groups"):
        mod.importance_adaptive_resample(
            round_index=2,
            sample_count=66,
            pool_size=512,
            d4_orbits=True,
        )


def test_weighted_provider_objective_gradient_and_normal_use_one_weight(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(24, stream=67, sampler="random")
    weights = torch.linspace(0.25, 1.75, points.size(0), dtype=mod.dtype)
    optimizer, provider = _optimizer_for_points(mod, points, weights)
    cache = provider.build_cache(data=None)
    residual = cache["r"].detach().clone()
    rows = provider.residual_row_jacobian(cache).detach().clone()
    expected_objective = (weights * residual.square()).mean()
    expected_dense = rows.mT @ (weights[:, None] * rows)

    objective = optimizer.accum_f_sq(
        optimizer.residual_modules,
        optimizer.parameter_vector(),
    )
    assert float(objective) == pytest.approx(float(expected_objective), rel=2e-13, abs=2e-13)
    optimizer.robust_loss = "huber"
    optimizer.robust_c = 5.0
    abs_residual = residual.abs()
    huber = torch.where(
        abs_residual <= 5.0,
        0.5 * abs_residual.square(),
        5.0 * (abs_residual - 2.5),
    )
    robust_objective = optimizer.accum_f_sq(
        optimizer.residual_modules,
        optimizer.parameter_vector(),
    )
    assert float(robust_objective) == pytest.approx(
        float(2.0 * (weights * huber).mean()), rel=2e-13, abs=2e-13
    )
    optimizer.robust_loss = None
    weighted_cache = dict(cache)
    weighted_cache["sample_weights"] = weights
    assert torch.allclose(provider.jacobian(cache), rows, atol=0.0, rtol=0.0)
    assert torch.allclose(provider.dense(weighted_cache), expected_dense, atol=2e-10, rtol=2e-10)
    assert torch.allclose(
        provider.diag(weighted_cache), expected_dense.diagonal(), atol=2e-10, rtol=2e-10
    )
    gradient, dense, diagonal = provider.normal_equations(
        weighted_cache,
        weights * residual,
    )
    assert torch.allclose(
        gradient.reshape(-1), rows.mT @ (weights * residual), atol=2e-10, rtol=2e-10
    )
    assert torch.allclose(dense, expected_dense, atol=2e-10, rtol=2e-10)
    assert torch.allclose(diagonal, expected_dense.diagonal(), atol=2e-10, rtol=2e-10)
    operator_cache = dict(cache)
    operator_cache["row_weight"] = weights
    operator = MatFreeJTJ(
        operator_cache,
        provider,
        residual_fn=None,
        out_dim=0,
        dtype=mod.dtype,
        dimension_map=None,
        global_map=None,
    )
    direction = torch.linspace(-0.4, 0.7, rows.size(1), dtype=mod.dtype)
    assert torch.allclose(
        operator.matvec(direction),
        expected_dense @ direction,
        atol=5e-10,
        rtol=5e-10,
    )

    captured_vjp = []
    captured_dense = []
    original_vjp = provider.vjp
    original_dense = provider.dense

    def recording_vjp(cache_arg, cotangent, out_dim=None):
        captured_vjp.append(torch.as_tensor(cotangent).detach().clone())
        return original_vjp(cache_arg, cotangent, out_dim=out_dim)

    def recording_dense(cache_arg, out_dim=None, **kwargs):
        captured_dense.append(cache_arg.get("sample_weights", None).detach().clone())
        return original_dense(cache_arg, out_dim=out_dim, **kwargs)

    monkeypatch.setattr(provider, "vjp", recording_vjp)
    monkeypatch.setattr(provider, "dense", recording_dense)
    optimizer.step()
    assert any(torch.allclose(value.reshape(-1), weights * residual) for value in captured_vjp)
    assert any(torch.equal(value.reshape(-1), weights) for value in captured_dense)
    assert optimizer.state["_f_sq_pre_step"] == pytest.approx(
        float(expected_objective), rel=2e-13, abs=2e-13
    )


def test_all_one_importance_weights_preserve_the_direct_lm_step(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(24, stream=69, sampler="random")
    unweighted, _provider = _optimizer_for_points(mod, points)
    initial = unweighted.parameter_vector()
    unweighted_loss, _ = unweighted.step()
    unweighted_vector = unweighted.parameter_vector()

    unweighted.load_parameter_vector(initial)
    weighted, _weighted_provider = _optimizer_for_points(
        mod,
        points,
        torch.ones(points.size(0), dtype=mod.dtype),
    )
    weighted_loss, _ = weighted.step()
    weighted_vector = weighted.parameter_vector()

    assert weighted_loss == pytest.approx(unweighted_loss, rel=0.0, abs=0.0)
    assert torch.equal(weighted_vector, unweighted_vector)


def test_nonuniform_importance_huber_step_agrees_across_lm_strategies(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    points = mod.seeded_domain_points(24, stream=71, sampler="random")
    weights = torch.linspace(0.25, 1.75, points.size(0), dtype=mod.dtype)

    # Constructing the first optimizer establishes the provider's complete
    # optimizer vector (including any lazily discovered segmented parameters).
    reset_optimizer, _provider = _optimizer_for_points(mod, points, weights)
    initial = reset_optimizer.parameter_vector()
    results = {}

    for strategy in ("direct_solve", "explicit", "matfree"):
        reset_optimizer.load_parameter_vector(initial)
        optimizer, provider = _optimizer_for_points(
            mod,
            points,
            weights,
            strategy=strategy,
            spla_enable=False,
        )
        optimizer.robust_loss = "huber"
        optimizer.robust_c = 0.5
        residual = provider.build_cache(data=None)["r"]
        assert bool((residual.abs() > optimizer.robust_c).any())

        before = optimizer.accum_f_sq(
            optimizer.residual_modules,
            optimizer.parameter_vector(),
        )
        after, _ = optimizer.step()
        results[strategy] = (
            float(before),
            float(after),
            optimizer.parameter_vector(),
        )

    direct_before, direct_after, direct_vector = results["direct_solve"]
    for strategy in ("explicit", "matfree"):
        before, after, vector = results[strategy]
        assert before == pytest.approx(direct_before, rel=2e-13, abs=2e-13)
        assert after == pytest.approx(direct_after, rel=2e-13, abs=2e-13)
        assert torch.allclose(vector, direct_vector, rtol=2e-11, atol=2e-12)


def test_importance_block_path_is_reference_free_and_preserves_weight_provenance(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(mod, "IMPORTANCE_WARMUP_EPOCHS", 1)
    monkeypatch.setattr(mod, "IMPORTANCE_ROUNDS", 1)
    monkeypatch.setattr(mod, "IMPORTANCE_SAMPLE_COUNT", 16)
    monkeypatch.setattr(mod, "IMPORTANCE_POOL_SIZE", 64)
    monkeypatch.setattr(mod, "IMPORTANCE_ADAPTIVE_FRACTION", 0.25)
    monkeypatch.setattr(mod, "IMPORTANCE_D4_ORBITS", False)
    monkeypatch.setattr(mod, "IMPORTANCE_CANDIDATE_SAMPLER", "random")

    def forbidden_reference(*_args, **_kwargs):
        raise AssertionError("importance-adaptive training must be reference-free")

    monkeypatch.setattr(mod, "load_reference_cloud", forbidden_reference)
    run = mod.run_lm_blocks(
        list(mod.model.parameters()),
        total_epochs=2,
        adaptive=False,
        importance_adaptive=True,
        checkpoint=True,
        log_prefix="importance-test",
    )
    assert run["global_iterations"] == 2
    assert len(run["blocks"]) == 2
    assert run["blocks"][0]["importance_weighted"] is False
    assert run["blocks"][1]["importance_weighted"] is True
    assert run["blocks"][1]["point_weight_hash"] is not None
    assert run["refinements"][0]["mode"] == "importance"
    assert run["refinements"][0]["self_normalized"] is False
    assert torch.equal(
        run["final_collocation_weights"],
        run["optimizer"].residual_modules[0].providers[0]._explicit_collocation_weights,
    )


def test_uniform_refresh_block_path_uses_unit_weights(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(mod, "IMPORTANCE_WARMUP_EPOCHS", 1)
    monkeypatch.setattr(mod, "IMPORTANCE_ROUNDS", 1)
    monkeypatch.setattr(mod, "IMPORTANCE_SAMPLE_COUNT", 16)
    monkeypatch.setattr(mod, "IMPORTANCE_POOL_SIZE", 64)
    monkeypatch.setattr(mod, "IMPORTANCE_D4_ORBITS", False)
    monkeypatch.setattr(mod, "IMPORTANCE_CANDIDATE_SAMPLER", "random")
    run = mod.run_lm_blocks(
        list(mod.model.parameters()),
        total_epochs=2,
        adaptive=False,
        importance_adaptive=False,
        uniform_refresh=True,
        checkpoint=True,
        log_prefix="uniform-refresh-test",
    )
    assert run["global_iterations"] == 2
    assert run["refinements"][0]["mode"] == "uniform_refresh"
    assert run["blocks"][1]["explicit_collocation_weights"] is True
    assert run["blocks"][1]["importance_weighted"] is False
    assert torch.equal(
        run["final_collocation_weights"],
        torch.ones_like(run["final_collocation_weights"]),
    )
    labels = {entry["label"] for entry in run["tracker"].history}
    assert "uniform_refresh_lm" in labels


def test_simultaneous_regularizer_block_path_is_fixed_and_reference_free(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(mod, "IMPORTANCE_WARMUP_EPOCHS", 1)
    monkeypatch.setattr(mod, "IMPORTANCE_ROUNDS", 1)
    monkeypatch.setattr(mod, "IMPORTANCE_SAMPLE_COUNT", 16)
    monkeypatch.setattr(mod, "IMPORTANCE_POOL_SIZE", 64)
    monkeypatch.setattr(mod, "IMPORTANCE_D4_ORBITS", False)
    monkeypatch.setattr(mod, "IMPORTANCE_CANDIDATE_SAMPLER", "random")
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_WEIGHT", 0.01)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_POINTS", 32)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_D4", True)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_SAMPLER", "random")

    def forbidden_reference(*_args, **_kwargs):
        raise AssertionError("simultaneous physics training must be reference-free")

    monkeypatch.setattr(mod, "load_reference_cloud", forbidden_reference)
    run = mod.run_lm_blocks(
        list(mod.model.parameters()),
        total_epochs=2,
        adaptive=False,
        importance_adaptive=False,
        uniform_refresh=True,
        dirichlet_regularization=True,
        checkpoint=True,
        log_prefix="strong-energy-test",
    )

    metadata = run["dirichlet_regularization"]
    assert metadata["enabled"] is True
    assert metadata["point_count"] == 32
    assert metadata["point_set_hash"] is not None
    assert len(run["optimizer"].residual_modules) == 2
    energy_providers = run["optimizer"].residual_modules[1].providers
    assert torch.equal(energy_providers[0]._x, energy_providers[1]._x)
    for block in run["blocks"]:
        start = block["objective_components_start"]
        final = block["objective_components_final"]
        assert start["weighted_energy_f_sq"] > 0.0
        assert final["weighted_energy_f_sq"] > 0.0
        assert start["training_dirichlet_energy"] > 0.0
        assert final["total_f_sq"] == pytest.approx(
            final["strong_f_sq"] + final["weighted_energy_f_sq"],
            rel=2e-13,
        )
    labels = {entry["label"] for entry in run["tracker"].history}
    assert "uniform_refresh_energy_lm" in labels


def test_cone_intervention_path_is_reference_free_and_keeps_rejected_steps_alive(
    monkeypatch,
):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(mod, "CONE_AWARE_MODE", "harmonic_on_conflict")
    monkeypatch.setattr(mod, "CONE_DIAGNOSTIC_EVERY", 1)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_WEIGHT", 0.03)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_POINTS", 32)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_D4", True)
    monkeypatch.setattr(mod, "DIRICHLET_REGULARIZATION_SAMPLER", "sobol")

    def forbidden_reference(*_args, **_kwargs):
        raise AssertionError("cone-aware training and selection must be reference-free")

    monkeypatch.setattr(mod, "load_reference_cloud", forbidden_reference)
    run = mod.run_lm_blocks(
        list(mod.model.parameters()),
        total_epochs=2,
        adaptive=False,
        uniform_refresh=False,
        dirichlet_regularization=True,
        checkpoint=True,
        log_prefix="cone-test",
    )

    assert run["global_iterations"] == 2
    assert run["tracker"].best_vector is not None
    assert run["cone_aware"]["mode"] == "harmonic_on_conflict"
    assert len(run["blocks"][0]["cone_history"]) == 2
    assert run["blocks"][0]["cone_conflicts_total"] >= 1


def test_lm_block_schedule_preserves_total_budget(monkeypatch):
    mod = _load_poisson_module(monkeypatch)
    monkeypatch.setattr(mod, "RAR_WARMUP_EPOCHS", 5)
    monkeypatch.setattr(mod, "RAR_ROUNDS", 2)
    assert mod.lm_block_lengths(11, adaptive=False) == [11]
    assert mod.lm_block_lengths(11, adaptive=True) == [5, 3, 3]
    assert sum(mod.lm_block_lengths(6, adaptive=True)) == 6
    assert mod.lm_block_lengths(0, adaptive=True) == []
    monkeypatch.setattr(mod, "IMPORTANCE_WARMUP_EPOCHS", 5)
    monkeypatch.setattr(mod, "IMPORTANCE_ROUNDS", 2)
    assert mod.importance_block_lengths(11, adaptive=True) == [5, 3, 3]
    monkeypatch.setattr(mod, "IMPORTANCE_ROUNDS", 12)
    tiny_blocks = mod.importance_block_lengths(3, adaptive=True)
    assert tiny_blocks == [3]
    capped_blocks = mod.importance_block_lengths(10, adaptive=True)
    assert sum(capped_blocks) == 10
    assert all(length > 0 for length in capped_blocks)
