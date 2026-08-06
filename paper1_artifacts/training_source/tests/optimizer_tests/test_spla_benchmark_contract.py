# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import csv
from pathlib import Path

from examples.fitting import benchmark_direct_vs_matfree as bench


def test_certified_spla_label_contract_requires_route_evidence():
    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "analytic_collision_balancing",
            "spla_route_certified": True,
            "spla_joint_projected_interval_certified_rank": 1,
        },
        spla_enabled=True,
    )
    assert ok is True
    assert reason == "certified_coarse_interval_rank"

    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "certified_block_base",
            "spla_route_certified": True,
            "spla_certificate_available": True,
            "spla_certificate_kind": "damping_only",
        },
        spla_enabled=True,
    )
    assert ok is True
    assert reason == "certified_block_base:damping_only"

    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "geometry_preflight_plain_pcg",
            "spla_route_certified": False,
            "spla_route_reason": "no_collision_candidates",
        },
        spla_enabled=True,
    )
    assert ok is False
    assert reason == "fallback_route:geometry_preflight_plain_pcg:no_collision_candidates"

    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "dense_oracle_analytic_collision_balancing",
            "spla_route_certified": True,
            "spla_joint_projected_interval_certified_rank": 1,
        },
        spla_enabled=True,
    )
    assert ok is False
    assert reason == "dense_oracle_validation:dense_oracle_analytic_collision_balancing"


def test_certified_spla_label_contract_uses_status_fields():
    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "analytic_collision_balancing",
            "spla_route_certified": True,
            "spla_spectral_status": "represented_modes_certified",
            "spla_route_status": "optimistic_balancing",
        },
        spla_enabled=True,
    )
    assert ok is True
    assert reason == "certified_coarse_represented_modes"

    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "hard_schur",
            "spla_route_certified": True,
            "spla_spectral_status": "none",
            "spla_route_status": "hard_schur_exact_elimination",
            "spla_solve_status": "final_residual_certified",
            "spla_linear_status": "residual_certified",
            "spla_hard_schur_used": True,
            "spla_hard_schur_full_relres": 1.0e-12,
        },
        spla_enabled=True,
    )
    assert ok is True
    assert reason == "certified_hard_schur_full_residual"

    ok, reason = bench.certified_spla_label_contract(
        {
            "spla_route_label": "legacy_optimistic_low_rank_balancing",
            "spla_route_certified": False,
            "spla_spectral_status": "none",
            "spla_route_status": "optimistic_balancing",
            "spla_solve_status": "final_residual_certified",
            "spla_linear_status": "residual_certified",
        },
        spla_enabled=True,
    )
    assert ok is False
    assert reason.startswith("fallback_route:legacy_optimistic_low_rank_balancing")


def test_benchmark_write_csv_deduplicates_fieldnames(tmp_path):
    out = tmp_path / "rows.csv"
    bench.write_csv(out, [{"a": 1, "b": 2}], fieldnames=["a", "a", "b", "b"])

    with out.open(newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["a", "b"]
        assert next(reader) == {"a": "1", "b": "2"}


def test_read_summary_csv_preserves_extended_spla_telemetry(tmp_path):
    out = tmp_path / "summary.csv"
    row = {
        "num_segments": 64,
        "parameter_count": 2240,
        "strategy": bench.CASE_MATFREE_SPLA_ON,
        "label": "Matfree (automatic SPLA)",
        "mean_time_to_target_ms": 10.0,
        "std_time_to_target_ms": 0.0,
        "median_time_to_target_ms": 10.0,
        "min_time_to_target_ms": 10.0,
        "max_time_to_target_ms": 10.0,
        "n_samples": 1,
        "n_reached": 1,
        "success_rate": 1.0,
        "mean_elapsed_ms": 10.0,
        "mean_steps_done": 2.0,
        "mean_target_loss": 1.0e-3,
        "mean_final_loss": 9.0e-4,
        "mean_pcg_iterations": 12.0,
        "mean_matfree_hvp_count": 13.0,
        "spla_route_counts": "optimistic_ritz_recycle_balancing:2|cost_skipped_plain_pcg:1",
        "mean_spla_heuristic_proposal_retained_rank": 16.0,
        "last_spla_heuristic_proposal_retained_rank_by_source": "broad_ritz_recycle:16",
    }
    bench.write_csv(out, [row], fieldnames=list(row))

    parsed = bench.read_summary_csv(out)

    assert parsed[0]["spla_route_counts"] == row["spla_route_counts"]
    assert parsed[0]["mean_spla_heuristic_proposal_retained_rank"] == 16.0
    assert parsed[0]["last_spla_heuristic_proposal_retained_rank_by_source"] == "broad_ritz_recycle:16"


def test_default_benchmark_uses_automatic_spla_case():
    specs = bench.strategy_specs()

    assert [spec.case for spec in specs] == [
        bench.STRATEGY_DIRECT,
        bench.CASE_MATFREE_SPLA_ON,
        bench.CASE_MATFREE_SPLA_OFF,
    ]
    labels = {spec.case: spec.label for spec in specs}
    assert labels[bench.CASE_MATFREE_SPLA_ON] == "Matfree (automatic SPLA)"
    assert bench._is_spla_on_case(bench.CASE_MATFREE_SPLA_ON)


def test_diagnostic_split_keeps_strict_and_optimistic_spla_cases():
    specs = bench.strategy_specs(diagnostic_split=True)

    assert [spec.case for spec in specs] == [
        bench.STRATEGY_DIRECT,
        bench.CASE_MATFREE_SPLA_STRICT,
        bench.CASE_MATFREE_OPTIMISTIC_INEXACT,
        bench.CASE_MATFREE_SPLA_OFF,
    ]
    labels = {spec.case: spec.label for spec in specs}
    assert labels[bench.CASE_MATFREE_SPLA_STRICT] == "Matfree (certified SPLA strict)"
    assert labels[bench.CASE_MATFREE_OPTIMISTIC_INEXACT] == "Matfree (optimistic inexact SPLA)"
    assert bench._is_spla_on_case(bench.CASE_MATFREE_SPLA_STRICT)
    assert bench._is_spla_on_case(bench.CASE_MATFREE_OPTIMISTIC_INEXACT)


def test_objective_verified_status_labels_inexact_optimistic_step():
    state = {
        "spla_route_label": "optimistic_ritz_recycle_balancing",
        "spla_solve_status": "final_residual_failed",
        "spla_final_pass_requested_tolerance": False,
        "spla_final_pass_internal_tolerance": False,
        "spla_optimistic_require_internal_residual": False,
        "spla_final_relative_residual_norm": 10.0,
        "spla_final_requested_rtol": 1.0e-3,
        "spla_final_internal_rtol_eff": 0.1,
    }

    telemetry = bench._objective_verified_status_telemetry(
        state,
        spla_enabled=True,
        accepted_step=True,
    )

    assert telemetry["spla_linear_status"] == "inexact_unenforced"
    assert telemetry["spla_step_status"] == "nonlinear_decrease_accepted"
    assert telemetry["spla_objective_verified_inexact_step"] is True
    assert telemetry["spla_residual_debt_requested"] == 4.0
    assert telemetry["spla_residual_debt_internal"] == 2.0


def test_benchmark_base_setup_delta_counts_exact_block_observed_timer():
    before = {
        "spla_base_precond_setup_ms_total": 0.0,
        "spla_exact_block_setup_ms_observed_total": 10.0,
        "spla_exact_block_setup_observed_count": 2.0,
    }
    after = {
        "spla_base_precond_setup_ms_total": 0.0,
        "spla_exact_block_setup_ms_observed_total": 17.5,
        "spla_exact_block_setup_observed_count": 3.0,
    }

    base_ms, exact_ms = bench._spla_base_setup_delta(after, before)
    assert base_ms == 7.5
    assert exact_ms == 7.5

    after["spla_base_precond_setup_ms_total"] = 8.0
    base_ms, exact_ms = bench._spla_base_setup_delta(after, before)
    assert base_ms == 8.0
    assert exact_ms == 7.5

    after["spla_exact_block_setup_ms_observed_total"] = 10.0
    base_ms, exact_ms = bench._spla_base_setup_delta(
        after,
        before,
        {"spla_exact_block_setup_ms_observed_last": 6.25},
    )
    assert base_ms == 8.0
    assert exact_ms == 6.25

    after["spla_exact_block_setup_observed_count"] = 2.0
    base_ms, exact_ms = bench._spla_base_setup_delta(
        after,
        before,
        {
            "spla_segment_block_exact": True,
            "spla_diag_source": "segment_block",
            "spla_exact_block_setup_ms_observed_last": 5.0,
        },
    )
    assert base_ms == 8.0
    assert exact_ms == 5.0


def _valid_frozen_summary():
    rows = []
    for fixture in bench.FROZEN_LM_FIXTURE_NAMES:
        if fixture in {"exact_coincident", "near_coincident", "opposed_mirror"}:
            route = "analytic_collision_balancing"
            off_it, on_it = 20.0, 10.0
            off_rel, on_rel = 1e-11, 1e-11
            admitted = 1.0
        elif fixture == "broad_ritz":
            route = "generic_ritz_balancing_retry"
            off_it, on_it = 1.0, 1.0
            off_rel, on_rel = 1.0, 1e-12
            admitted = 2.0
        elif fixture == "high_damping_release":
            route = "certified_block_base"
            off_it, on_it = 6.0, 6.0
            off_rel, on_rel = 1e-12, 1e-12
            admitted = 0.0
        elif fixture == "thin_global":
            route = "analytic_collision_balancing"
            off_it, on_it = 20.0, 8.0
            off_rel, on_rel = 1e-12, 1e-12
            admitted = 2.0
        elif fixture == "diffuse_broad":
            route = "heuristic_block_base_fallback"
            off_it, on_it = 32.0, 32.0
            off_rel, on_rel = 1e-12, 1e-12
            admitted = 0.0
        else:
            route = "certified_block_base"
            off_it, on_it = 6.0, 6.0
            off_rel, on_rel = 1e-12, 1e-12
            admitted = 0.0
        rows.append(
            {
                "fixture": fixture,
                "fixture_expected": "",
                "n": 32,
                "mean_spla_off_iterations": off_it,
                "mean_spla_on_iterations": on_it,
                "iteration_speedup_off_over_on": off_it / max(on_it, 1.0),
                "mean_spla_off_total_ms": 1.0,
                "mean_spla_on_total_ms": 1.0,
                "time_speedup_off_over_on": 1.0,
                "mean_spla_on_setup_ms": 0.0,
                "mean_spla_on_pcg_ms": 0.0,
                "mean_spla_on_A_app_equiv": 0.0,
                "mean_spla_off_A_app_equiv": 0.0,
                "mean_spla_on_relres": on_rel,
                "mean_spla_off_relres": off_rel,
                "last_spla_on_route": route,
                "mean_spla_on_certified_label_ok": 1.0,
                "last_spla_on_certified_label_reason": "certified",
                "mean_spla_on_admitted_rank": admitted,
                "mean_spla_on_interval_certified_rank": admitted,
                "mean_spla_on_ritz_admitted_rank": admitted if fixture == "broad_ritz" else 0.0,
                "last_hard_forced_route": "hard_schur" if fixture == "localized_hard" else "",
                "last_direct_factorization_route": "direct_factorization" if fixture == "small_direct" else "",
            }
        )
    return rows


def test_frozen_lm_csv_contract_includes_pr9_and_pr10_fields():
    for field in (
        "selected_route",
        "declined_routes_and_reasons",
        "lease_state",
        "cooldown_state",
        "proposal_raw_cols_by_source",
        "proposal_joint_rank",
        "proposal_retained_rank_by_source",
        "thinness_score",
        "localization_score",
        "optimistic_probe_gain_per_sec",
        "hard_route_predicted_build_cost",
        "hard_route_predicted_remaining_cost",
    ):
        assert field in bench.FROZEN_LM_FIELDNAMES

    assert {"thin_global", "localized_hard", "diffuse_broad", "benign_block", "small_direct"}.issubset(
        set(bench.FROZEN_LM_FIXTURE_NAMES)
    )
    assert {"legacy_optimistic", "hard_forced", "mode_certified_only", "direct_factorization"}.issubset(
        set(bench.FROZEN_LM_VARIANT_NAMES)
    )


def test_frozen_lm_validator_rejects_uncertified_spla_on_route():
    summary = _valid_frozen_summary()
    rows = [
        {
            "fixture": row["fixture"],
            "variant": "spla_on",
            "certified_label_ok": True,
            "route_label": row["last_spla_on_route"],
            "certified_label_reason": "certified",
        }
        for row in summary
    ]
    assert bench.validate_frozen_lm_results(rows, summary, rtol=1e-10) == []

    summary[0]["mean_spla_on_certified_label_ok"] = 0.0
    summary[0]["last_spla_on_certified_label_reason"] = "fallback_route:geometry_preflight_plain_pcg"
    rows[0]["certified_label_ok"] = False
    rows[0]["route_label"] = "geometry_preflight_plain_pcg"
    rows[0]["certified_label_reason"] = "fallback_route:geometry_preflight_plain_pcg"

    failures = bench.validate_frozen_lm_results(rows, summary, rtol=1e-10)
    assert any("not certified" in msg for msg in failures)
    assert any("uncertified SPLA-on raw row" in msg for msg in failures)


def test_summary_records_first_spla_step_hard_schur_telemetry():
    records = [
        {
            "num_segments": 8,
            "parameter_count": 80,
            "strategy": bench.CASE_MATFREE_SPLA_ON,
            "label": "Matfree (certified SPLA)",
            "reached_target": True,
            "time_to_target_ms": 4.0,
            "elapsed_ms": 4.0,
            "steps_done": 1,
            "canonical_init": True,
            "first_spla_step_time_ms": 3.5,
            "first_spla_total_setup_ms": 1.25,
            "first_spla_hard_schur_hard_parameters": 40,
            "first_spla_hard_schur_sidecar_rank": 2,
            "first_spla_hard_schur_cache_hits": 0,
            "first_spla_hard_schur_cache_misses": 1,
            "first_spla_hard_schur_full_A_apps": 9,
            "first_spla_hard_schur_schur_matvecs": 4,
            "first_spla_hard_schur_full_relres": 1.0e-10,
            "first_spla_hard_schur_cost_model_reason": "predicted_win",
            "first_spla_hard_schur_cache_status": "miss_initial",
        }
    ]

    summary = bench.summarize_records(records)
    assert len(summary) == 1
    row = summary[0]
    assert row["mean_first_spla_step_time_ms"] == 3.5
    assert row["mean_first_spla_total_setup_ms"] == 1.25
    assert row["mean_first_spla_hard_schur_hard_parameters"] == 40.0
    assert row["mean_first_spla_hard_schur_sidecar_rank"] == 2.0
    assert row["mean_first_spla_hard_schur_full_A_apps"] == 9.0
    assert row["last_first_spla_hard_schur_cost_model_reason"] == "predicted_win"
    assert row["last_first_spla_hard_schur_cache_status"] == "miss_initial"


def test_speedup_table_carries_optimistic_proposal_telemetry():
    summary = [
        {
            "num_segments": 64,
            "parameter_count": 2240,
            "strategy": bench.STRATEGY_DIRECT,
            "label": "Direct solve",
            "mean_time_to_target_ms": 20.0,
        },
        {
            "num_segments": 64,
            "parameter_count": 2240,
            "strategy": bench.CASE_MATFREE_SPLA_ON,
            "label": "Matfree (automatic SPLA)",
            "mean_time_to_target_ms": 10.0,
            "last_spla_route_status": "optimistic_balancing",
            "last_spla_linear_status": "inexact_unenforced",
            "last_spla_step_status": "nonlinear_decrease_accepted",
            "last_spla_route_label": "optimistic_ritz_recycle_balancing",
            "spla_route_counts": "optimistic_ritz_recycle_balancing:4|cost_skipped_plain_pcg:1",
            "mean_spla_heuristic_proposal_union_raw_rank": 46.0,
            "mean_spla_heuristic_proposal_retained_rank": 12.0,
            "last_spla_heuristic_proposal_retained_rank_by_source": "recycle:10|broad_ritz:2",
            "last_spla_optimistic_decision": "accepted_by_race",
            "last_spla_optimistic_one_step_decision": "probe_won",
            "mean_spla_certified_label_ok": 0.0,
            "mean_spla_residual_debt_requested": 2.5,
            "mean_spla_residual_debt_internal": 0.5,
            "mean_spla_objective_verified_inexact_step": 1.0,
            "mean_spla_controller_candidate_rank": 0.0,
            "mean_spla_joint_projected_admitted_rank": 0.0,
            "last_spla_hard_route_backend_kind": "provider_selected_normal",
            "last_spla_hard_schur_principal_assembly_source": "provider_selected_normal",
            "mean_spla_hard_route_backend_selected_normal_batches": 3.0,
        },
        {
            "num_segments": 64,
            "parameter_count": 2240,
            "strategy": bench.CASE_MATFREE_SPLA_OFF,
            "label": "Matfree (SPLA off)",
            "mean_time_to_target_ms": 40.0,
        },
    ]

    speedups = bench.compute_speedup_table(summary)

    assert len(speedups) == 2
    row = next(r for r in speedups if r["strategy"] == bench.CASE_MATFREE_SPLA_ON)
    assert row["time_to_target_speedup_vs_direct"] == 2.0
    assert row["time_to_target_speedup_vs_spla_off"] == 4.0
    assert row["spla_off_mean_time_to_target_ms"] == 40.0
    assert row["matfree_last_spla_route_status"] == "optimistic_balancing"
    assert row["matfree_last_spla_linear_status"] == "inexact_unenforced"
    assert row["matfree_last_spla_step_status"] == "nonlinear_decrease_accepted"
    assert row["matfree_mean_spla_residual_debt_requested"] == 2.5
    assert row["matfree_mean_spla_objective_verified_inexact_step"] == 1.0
    assert row["matfree_last_spla_hard_schur_principal_assembly_source"] == "provider_selected_normal"
    assert row["matfree_mean_spla_heuristic_proposal_union_raw_rank"] == 46.0
    assert row["matfree_mean_spla_heuristic_proposal_retained_rank"] == 12.0
    assert row["matfree_last_spla_heuristic_proposal_retained_rank_by_source"] == "recycle:10|broad_ritz:2"

    suffix = bench._optimistic_telemetry_suffix(row, prefix="matfree_")
    assert "opt_rank=12.0" in suffix
    assert "opt_raw=46.0" in suffix
    assert "opt_src=recycle:10|broad_ritz:2" in suffix
    assert "opt_dec=accepted_by_race" in suffix

    report = bench.render_campaign_report(
        command="python examples/fitting/benchmark_direct_vs_matfree.py",
        output_path=Path("examples/fitting/direct_vs_matfree_speedup.pdf"),
        data_summary=summary,
        speedups=speedups,
    )
    assert "Opt rank" in report
    assert "Automatic Canary Acceptance" in report
    assert "Speedup vs SPLA-off" in report
    assert "Route status" in report
    assert "Linear" in report
    assert "Step" in report
    assert "Debt req/int" in report
    assert "Obj verified" in report
    assert "Hard backend" in report
    assert "`provider_selected_normal" in report
    assert "12.0" in report
    assert "`recycle:10\\|broad_ritz:2`" in report


def _hard_schur_summary_rows(*, on_ms=8.0, off_ms=10.0, used=True, declined=False):
    direct = {
        "num_segments": 16,
        "parameter_count": 160,
        "strategy": bench.STRATEGY_DIRECT,
        "label": "Direct solve",
        "mean_time_to_target_ms": 12.0,
    }
    off = {
        "num_segments": 16,
        "parameter_count": 160,
        "strategy": bench.CASE_MATFREE_SPLA_OFF,
        "label": "Matfree (SPLA off)",
        "mean_time_to_target_ms": off_ms,
    }
    on = {
        "num_segments": 16,
        "parameter_count": 160,
        "strategy": bench.CASE_MATFREE_SPLA_ON,
        "label": "Matfree (certified SPLA)",
        "mean_time_to_target_ms": on_ms,
        "last_spla_route_label": "hard_schur" if used else "certified_block_base",
        "mean_spla_certified_label_ok": 1.0 if used else 0.0,
        "mean_spla_hard_schur_used": 1.0 if used else 0.0,
        "mean_spla_hard_schur_cost_model_enabled": 1.0,
        "mean_spla_hard_schur_cost_model_build": 1.0 if used else 0.0,
        "mean_spla_hard_schur_principal_assembly_count": 1.0 if used else 0.0,
        "mean_spla_hard_schur_undamped_assembly_ms": 0.5 if used else 0.0,
        "mean_first_spla_step_time_ms": 7.0,
        "mean_first_spla_total_setup_ms": 1.0 if used else 0.0,
        "mean_first_spla_hard_schur_hard_parameters": 64.0 if used else 0.0,
        "mean_first_spla_hard_schur_sidecar_rank": 3.0 if used else 0.0,
        "mean_first_spla_hard_schur_cache_hits": 0.0,
        "mean_first_spla_hard_schur_cache_misses": 1.0 if used else 0.0,
        "mean_first_spla_hard_schur_full_A_apps": 11.0 if used else 0.0,
        "mean_first_spla_hard_schur_schur_matvecs": 5.0 if used else 0.0,
        "mean_first_spla_hard_schur_full_relres": 1.0e-11 if used else float("nan"),
        "mean_first_spla_hard_schur_cost_model_build": 1.0 if used else 0.0,
        "mean_first_spla_hard_schur_principal_assembly_count": 1.0 if used else 0.0,
        "mean_first_spla_hard_schur_undamped_assembly_ms": 0.5 if used else 0.0,
        "last_first_spla_route_label": "hard_schur" if used else "certified_block_base",
        "last_first_spla_hard_schur_cost_model_reason": "predicted_win" if used else "predicted_no_win",
        "last_first_spla_hard_schur_cache_status": "miss_initial" if used else "",
    }
    if declined:
        on.update(
            {
                "last_spla_route_label": "certified_block_base",
                "mean_spla_certified_label_ok": 1.0,
                "mean_spla_hard_schur_used": 0.0,
                "mean_spla_hard_schur_cost_model_build": 0.0,
                "mean_spla_hard_schur_principal_assembly_count": 0.0,
                "mean_spla_hard_schur_undamped_assembly_ms": 0.0,
                "mean_first_spla_hard_schur_cost_model_build": 0.0,
                "mean_first_spla_hard_schur_principal_assembly_count": 0.0,
                "mean_first_spla_hard_schur_undamped_assembly_ms": 0.0,
                "last_first_spla_route_label": "certified_block_base",
                "last_first_spla_hard_schur_cost_model_reason": "predicted_no_win",
            }
        )
    return [direct, on, off]


def test_hard_schur_launch_gate_accepts_speedup_or_prebuild_decline():
    assert bench.validate_hard_schur_launch_gate(_hard_schur_summary_rows()) == []
    assert bench.validate_hard_schur_launch_gate(_hard_schur_summary_rows(used=False, declined=True)) == []

    failures = bench.validate_hard_schur_launch_gate(_hard_schur_summary_rows(on_ms=12.0, off_ms=10.0))
    assert any("did not beat SPLA-off wall time" in msg for msg in failures)

    missing = _hard_schur_summary_rows()
    missing[1]["mean_first_spla_hard_schur_full_A_apps"] = float("nan")
    failures = bench.validate_hard_schur_launch_gate(missing)
    assert any("missing hard-route launch telemetry" in msg for msg in failures)


def test_hard_schur_launch_gate_ignores_configured_but_disabled_cost_model():
    rows = _hard_schur_summary_rows(used=False, declined=False)
    rows[1].update(
        {
            "last_spla_route_label": "geometry_preflight_plain_pcg",
            "mean_spla_hard_block_used": 0.0,
            "mean_spla_hard_block_pilot_used": 0.0,
            "mean_spla_hard_schur_used": 0.0,
            "mean_spla_hard_schur_cost_model_enabled": 1.0,
            "mean_spla_hard_schur_cost_model_build": float("nan"),
            "mean_spla_hard_schur_principal_assembly_count": 0.0,
            "mean_first_spla_hard_schur_cost_model_build": float("nan"),
            "mean_first_spla_hard_schur_principal_assembly_count": 0.0,
            "last_spla_hard_schur_cost_model_reason": "",
            "last_first_spla_hard_schur_cost_model_reason": "",
        }
    )

    assert bench.validate_hard_schur_launch_gate(rows) == []


def test_campaign_report_records_claim_boundaries():
    text = bench.render_campaign_report(
        command="python examples/fitting/benchmark_direct_vs_matfree.py --frozen-lm-only",
        output_path=Path("examples/fitting/direct_vs_matfree_speedup.pdf"),
        frozen_summary=_valid_frozen_summary(),
        data_summary=[
            {
                "num_segments": 16,
                "strategy": bench.CASE_MATFREE_SPLA_ON,
                "label": "Matfree (certified SPLA)",
                "mean_time_to_target_ms": 12.0,
                "mean_steps_done": 3.0,
                "mean_pcg_iterations": 4.0,
                "last_spla_route_label": "analytic_collision_balancing",
                "mean_spla_certified_label_ok": 1.0,
            }
        ],
        speedups=[
            {
                "num_segments": 16,
                "strategy": bench.CASE_MATFREE_SPLA_ON,
                "label": "Matfree (certified SPLA)",
                "time_to_target_speedup_vs_direct": 2.0,
                "matfree_last_spla_route_label": "analytic_collision_balancing",
                "matfree_mean_spla_certified_label_ok": 1.0,
            }
        ],
    )

    assert "Theorem-backed SPLA" in text
    assert "Dense-oracle validation" in text
    assert "Heuristic or fallback" in text
    assert "Automatic optimistic-centered SPLA" in text
    assert "Optimistic inexact SPLA" in text
    assert "Unsupported" in text
    assert "theorem-backed SPLA speed claim" in text
    assert "optimistic-inexact SPLA performance claim" in text
    assert "`analytic_collision_balancing`" in text


def test_campaign_report_records_hard_schur_launch_gate():
    text = bench.render_campaign_report(
        command="python examples/fitting/benchmark_direct_vs_matfree.py --spla-hard-schur",
        output_path=Path("examples/fitting/direct_vs_matfree_speedup.pdf"),
        data_summary=_hard_schur_summary_rows(),
    )

    assert "Hard-Schur Launch Gate" in text
    assert "launch-ready" in text
    assert "used and faster" in text
    assert "Cache hit/miss" in text
    assert "64" in text
