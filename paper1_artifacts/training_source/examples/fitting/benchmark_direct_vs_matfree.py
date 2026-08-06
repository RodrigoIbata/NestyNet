# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Time-to-target benchmark for direct solve vs matrix-free LM with the automatic
optimistic-centered SPLA controller:
  - direct_solve runs until it reaches --target-loss, capped by --max-direct-steps.
  - matfree with automatic SPLA enabled runs until it reaches the same --target-loss.
  - matfree with SPLA disabled runs until it reaches the same --target-loss.
  - models use canonical initialization by default; pass --no-canonical-init
    to recover seeded random initialization.

Reference target expression for the default historical pb029 case:
    x0 * sin(x2*x1/2)^2 / sin(x1/2)^2

The default segment sweep crosses the 5k-parameter regime. For the default
single-stage setup with seg_width=Nxvars, the model has
ny * num_segments * (2 + 2 * seg_width) trainable parameters.

The automatic SPLA case exercises the production optimistic-centered controller:
direct and base PCG are competing shortcuts/fallbacks, optimistic low-rank
balancing is the central proposal path, and hard-block/Schur routes remain
evidence-driven escalations. Strict-certified and forced-optimistic rows are
still available as diagnostics via --spla-diagnostic-split.

Outputs:
  - plot with time-to-target curves and matfree speedups
  - run-level CSV summary, run-level raw records, per-step telemetry, speedups,
    and optional failure data
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import resource
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import psutil
except Exception:  # pragma: no cover - optional runtime telemetry dependency
    psutil = None


def _configure_thread_env_before_import(argv: Sequence[str]) -> Tuple[int, int]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--interop-threads", type=int, default=1)
    ns, _unknown = parser.parse_known_args(argv)
    intra = max(1, int(ns.num_threads))
    interop = max(1, int(ns.interop_threads))
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(intra)
    return intra, interop


_PREIMPORT_THREADS = _configure_thread_env_before_import(sys.argv[1:])

import numpy as np
import torch

# Keep matplotlib caches in the example folder to avoid permission issues.
MPL_CACHE_DIR = Path(__file__).resolve().parent / ".mpl-cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype
from nestynet.optimizer import registry
from nestynet.optimizer.gauss_newton_ops import DampedJTJ, MatFreeJTJ
from nestynet.optimizer.predictive_lm.hard_schur import solve_hard_schur_system
from nestynet.optimizer.predictive_lm.linalg import LinearAlgebraMixin
from nestynet.optimizer.predictive_lm.spla import SPLACandidateSpace, SPLAMixin
from nestynet.optimizer.predictive_lm.spla_math import SPLAParameterBlock
from nestynet.training_utils.canonical_init import canonical_initialize_model

PB029_FORMULA = "x0*sin(x2*x1/2)^2 / sin(x1/2)^2"
STRATEGY_DIRECT = "direct_solve"
STRATEGY_MATFREE = "matfree"
CASE_MATFREE_SPLA_ON = "matfree_spla_on"
CASE_MATFREE_SPLA_STRICT = "matfree_spla_strict"
CASE_MATFREE_OPTIMISTIC_INEXACT = "matfree_optimistic_inexact"
CASE_MATFREE_SPLA_OFF = "matfree_spla_off"
CASE_ORDER = [
    STRATEGY_DIRECT,
    CASE_MATFREE_SPLA_STRICT,
    CASE_MATFREE_OPTIMISTIC_INEXACT,
    CASE_MATFREE_SPLA_ON,
    CASE_MATFREE_SPLA_OFF,
]
DEFAULT_NUM_SEGMENTS = [16, 32, 64, 128, 192, 256,]
NEW_SPLA_POLICY = "certified_segment_block_exact_lambda_gated"
AUTOMATIC_SPLA_POLICY = "automatic_optimistic_centered_controller"
STRICT_SPLA_POLICY = "certified_strict_segment_block_exact_lambda_gated"
OPTIMISTIC_INEXACT_SPLA_POLICY = "optimistic_inexact_low_rank_balancing"
FROZEN_LM_FIXTURE_NAMES = [
    "exact_coincident",
    "near_coincident",
    "opposed_mirror",
    "broad_ritz",
    "high_damping_release",
    "thin_global",
    "localized_hard",
    "diffuse_broad",
    "benign_block",
    "small_direct",
]
FROZEN_LM_LEGACY_CERT_FIXTURES = {
    "exact_coincident",
    "near_coincident",
    "opposed_mirror",
    "broad_ritz",
    "high_damping_release",
}
FROZEN_LM_VARIANT_NAMES = [
    "spla_off",
    "spla_on",
    "legacy_optimistic",
    "hard_forced",
    "mode_certified_only",
    "direct_factorization",
]
FROZEN_LM_DEFAULT_VARIANTS = ["spla_off", "spla_on"]
CERTIFIED_COARSE_ROUTE_LABELS = {
    "analytic_collision_balancing",
    "analytic_collision_recycled_balancing",
    "generic_ritz_balancing",
    "generic_ritz_balancing_retry",
}
CERTIFIED_BASE_ROUTE_LABELS = {"certified_block_base"}
CANONICAL_INIT_CONFIG = {
    "canonical_init_affine_first": True,
    "canonical_init_ridge": 1.0e-6,
    "canonical_init_bias_mode": "quantile",
    "canonical_init_orthogonalize": True,
}


@dataclass(frozen=True)
class StrategySpec:
    case: str
    lm_strategy: str
    spla_enable: Optional[bool]
    spla_policy: str
    label: str
    # None = follow the SPLA decision (spectral level rides with automatic
    # SPLA); explicit False pins it off (plain-PCG and diagnostic lanes).
    nystrom_enable: object = None


def _is_strict_spla_case(case: object) -> bool:
    return str(case) == CASE_MATFREE_SPLA_STRICT


def _is_automatic_spla_case(case: object) -> bool:
    return str(case) == CASE_MATFREE_SPLA_ON


def _is_optimistic_inexact_spla_case(case: object) -> bool:
    return str(case) == CASE_MATFREE_OPTIMISTIC_INEXACT


def _is_spla_on_case(case: object) -> bool:
    return _is_strict_spla_case(case) or _is_optimistic_inexact_spla_case(case) or _is_automatic_spla_case(case)


def _ordered_spla_on_cases() -> List[str]:
    return [CASE_MATFREE_SPLA_ON, CASE_MATFREE_SPLA_STRICT, CASE_MATFREE_OPTIMISTIC_INEXACT]


EXTRA_STEP_MEAN_FIELDS = [
    "spla_rho_lev",
    "spla_rho_gamma",
    "spla_certificate_aggregate_rho_lev",
    "spla_certified_base_rho_lev",
    "spla_projected_screen_rank_after_B",
    "spla_projected_screen_mode_rank",
    "spla_projected_provisional_rank",
    "spla_projected_provisional_lower_rank",
    "spla_projected_provisional_upper_rank",
    "spla_projected_r_tau_Z_lambda",
    "spla_collision_usable_hinge_count",
    "spla_collision_threshold_rejected",
    "spla_collision_neighbor_candidate_checks",
    "spla_collision_neighbor_edge_count",
    "spla_collision_opposed_neighbor_candidate_checks",
    "spla_collision_opposed_neighbor_edge_count",
    "spla_collision_proposal_topk",
    "spla_collision_proposal_budget",
    "spla_collision_proposal_pair_count_uncapped",
    "spla_collision_proposal_budget_pruned",
    "spla_collision_proposal_filter_pruned",
    "spla_collision_proposal_radius_guard_pruned",
    "spla_collision_radius_guard_rejected",
    "spla_collision_opposed_proposal_pair_count_uncapped",
    "spla_collision_opposed_proposal_budget_pruned",
    "spla_collision_opposed_proposal_filter_pruned",
    "spla_collision_opposed_proposal_radius_guard_pruned",
    "spla_collision_candidate_rank_uncapped",
    "spla_collision_candidate_rank_cap",
    "spla_collision_candidate_rank_cap_pruned",
    "spla_collision_lower_candidate_rank",
    "spla_collision_upper_candidate_rank",
    "spla_collision_same_block_suppressed",
    "spla_collision_exact_duplicate_pruned",
    "spla_collision_exact_opposed_pruned",
    "spla_collision_preflight_candidate_rank",
    "spla_collision_preflight_cluster_count",
    "spla_collision_preflight_opposed_count",
    "spla_collision_preflight_internal_suppressed",
    "spla_collision_preflight_neighbor_candidate_checks",
    "spla_collision_preflight_neighbor_edge_count",
    "spla_collision_preflight_opposed_neighbor_candidate_checks",
    "spla_collision_preflight_opposed_neighbor_edge_count",
    "spla_collision_preflight_proposal_pair_count_uncapped",
    "spla_collision_preflight_proposal_budget_pruned",
    "spla_collision_preflight_proposal_filter_pruned",
    "spla_collision_preflight_proposal_radius_guard_pruned",
    "spla_collision_preflight_radius_guard_rejected",
    "spla_collision_preflight_cooldown_used",
    "spla_collision_preflight_no_candidate_cooldown_remaining",
    "spla_exact_block_precheck_used",
    "spla_exact_block_precheck_n",
    "spla_exact_block_precheck_parameter_cap",
    "spla_exact_block_precheck_setup_ms_budget",
    "spla_exact_block_precheck_observed_setup_ms",
    "spla_exact_block_setup_ms_observed_last",
    "spla_collision_min_distance",
    "spla_collision_min_cross_block_distance",
    "spla_collision_cross_block_pair_count",
    "spla_collision_cross_block_pairs_within_radius",
    "spla_collision_cross_block_pairs_within_10x_radius",
    "spla_collision_cross_block_pairs_within_100x_radius",
    "spla_collision_cross_block_pairs_within_1000x_radius",
    "spla_collision_preflight_min_distance",
    "spla_collision_preflight_min_cross_block_distance",
    "spla_collision_preflight_cross_block_pair_count",
    "spla_collision_preflight_cross_block_pairs_within_radius",
    "spla_collision_preflight_cross_block_pairs_within_10x_radius",
    "spla_collision_preflight_cross_block_pairs_within_100x_radius",
    "spla_collision_preflight_cross_block_pairs_within_1000x_radius",
    "spla_collision_provisional_candidate_rank",
    "spla_global_candidate_rank_cap_effective",
    "spla_controller_candidate_rank",
    "spla_controller_provisional_rank",
    "spla_cost_model_T_base_ms",
    "spla_cost_model_T_spla_ms",
    "spla_cost_model_T_pilot_ms",
    "spla_cost_model_T_base_total_ms",
    "spla_cost_model_T_spla_total_ms",
    "spla_cost_model_observed_precond_apply_ms",
    "spla_cost_model_observed_base_precond_apply_ms",
    "spla_cost_model_observed_balancing_apply_ms",
    "spla_cost_model_pre_certification_candidate_rank",
    "spla_cost_model_pre_certification_provisional_rank",
    "spla_cost_model_pre_certification_T_pilot_ms",
    "spla_cost_model_pre_certification_T_base_total_ms",
    "spla_cost_model_pre_certification_T_spla_total_ms",
    "spla_cost_model_post_certification_admitted_rank",
    "spla_cost_model_post_certification_T_pilot_ms",
    "spla_cost_model_post_certification_T_base_total_ms",
    "spla_cost_model_post_certification_T_spla_total_ms",
    "spla_cost_skip_cooldown_remaining",
    "spla_joint_projected_candidate_rank",
    "spla_joint_projected_rank_after_B",
    "spla_joint_projected_admitted_rank",
    "spla_joint_projected_interval_certified_rank",
    "spla_joint_projected_residual_hygiene_large_count",
    "spla_joint_projected_admitted_residual_hygiene_large_count",
    "spla_joint_projected_metric_exact_for_active_preconditioner",
    "spla_joint_projected_lower_rank",
    "spla_joint_projected_upper_rank",
    "spla_joint_projected_theta_min",
    "spla_joint_projected_theta_max",
    "spla_joint_projected_B_orthogonality_error",
    "spla_ritz_fallback_trial_rank",
    "spla_ritz_fallback_candidate_rank",
    "spla_ritz_fallback_harmonic_candidate_rank",
    "spla_ritz_fallback_failed_pcg_seed_rank",
    "spla_recycled_projected_provisional_rank",
    "spla_recycled_projected_r_tau_Z_lambda",
    "spla_recycled_retained_rank",
    "spla_broad_ritz_candidate_rank",
    "spla_heuristic_proposal_hygiene_cols",
    "spla_heuristic_proposal_union_raw_rank",
    "spla_heuristic_proposal_retained_rank",
    "spla_heuristic_proposal_used_broad_ritz_coarse",
    "spla_projected_salvage_attempted",
    "spla_projected_salvage_used",
    "spla_projected_salvage_rank",
    "spla_projected_salvage_raw_rank",
    "spla_projected_salvage_model_decrease",
    "spla_projected_salvage_residual_before",
    "spla_projected_salvage_residual_after",
    "spla_projected_salvage_rel_decrease",
    "spla_projected_salvage_ms",
    "spla_collision_actual_block_suppressed",
    "spla_unified_controller_enabled",
    "spla_direct_factorization_enable",
    "spla_direct_factorization_eligible",
    "spla_direct_factorization_used",
    "spla_direct_factorization_n",
    "spla_direct_factorization_ms",
    "spla_base_pilot_enable",
    "spla_base_pilot_iters",
    "spla_base_pilot_actual_iters",
    "spla_base_pilot_used",
    "spla_base_pilot_converged",
    "spla_base_pilot_iterations",
    "spla_base_pilot_estimated_total_iterations",
    "spla_base_pilot_residual_norm",
    "spla_base_pilot_initial_residual_norm",
    "spla_base_pilot_target_norm",
    "spla_base_pilot_ms",
    "spla_base_pilot_seconds",
    "spla_base_pilot_residual_slope",
    "spla_base_pilot_continuation_used",
    "spla_base_pilot_continuation_iterations",
    "spla_base_pilot_predicts_easy",
    "spla_base_pilot_trustworthy_easy",
    "spla_last_base_pcg_pilot_estimate",
    "spla_optimistic_base_actual_history_iters",
    "spla_optimistic_base_pilot_estimated_iters",
    "spla_optimistic_trustworthy_base_easy",
    "spla_optimistic_preproposal_skip",
    "spla_optimistic_last_actual_iters",
    "spla_optimistic_last_actual_ms",
    "spla_optimistic_last_base_ms",
    "spla_optimistic_proposal_recycle_enable",
    "spla_optimistic_bootstrap_steps",
    "spla_optimistic_bootstrap_active",
    "spla_optimistic_actual_iter_slack",
    "spla_optimistic_actual_win_margin",
    "spla_optimistic_on_lease_remaining",
    "spla_optimistic_off_cooldown_remaining",
    "spla_optimistic_checkpoint_residual_norm",
    "spla_optimistic_one_step_ms",
    "spla_optimistic_one_step_base_residual_ratio",
    "spla_optimistic_one_step_optimistic_residual_ratio",
    "spla_optimistic_one_step_base_model_decrease",
    "spla_optimistic_one_step_optimistic_model_decrease",
    "spla_optimistic_one_step_base_score",
    "spla_optimistic_one_step_optimistic_score",
    "spla_optimistic_race_ms",
    "spla_optimistic_race_base_iterations",
    "spla_optimistic_race_optimistic_iterations",
    "spla_optimistic_race_base_estimated_total_iterations",
    "spla_optimistic_race_optimistic_estimated_total_iterations",
    "spla_optimistic_race_base_predicted_ms",
    "spla_optimistic_race_optimistic_predicted_ms",
    "spla_optimistic_watchdog_used",
    "spla_optimistic_watchdog_iterations",
    "spla_optimistic_watchdog_residual_norm",
    "spla_optimistic_watchdog_initial_residual_norm",
    "spla_optimistic_watchdog_target_norm",
    "spla_optimistic_watchdog_estimated_total_iterations",
    "spla_optimistic_watchdog_ms",
    "spla_optimistic_watchdog_base_predicted_ms",
    "spla_optimistic_watchdog_optimistic_predicted_ms",
    "spla_optimistic_watchdog_base_rate_per_ms",
    "spla_optimistic_watchdog_optimistic_rate_per_ms",
    "spla_optimistic_watchdog_slack",
    "spla_optimistic_watchdog_abort",
    "spla_optimistic_watchdog_bootstrap_override",
    "spla_optimistic_probe_gain_per_sec",
    "spla_optimistic_legacy_budget_enable",
    "spla_optimistic_budget_eta_score",
    "spla_optimistic_budget_raw_maxit",
    "spla_optimistic_budget_cap",
    "spla_optimistic_budget_effective_maxit",
    "spla_optimistic_budget_already_iterations",
    "spla_optimistic_budget_truncated",
    "spla_optimistic_inexact_forcing_enable",
    "spla_optimistic_inexact_rtol",
    "spla_optimistic_require_internal_residual",
    "spla_optimistic_internal_residual_fallback_used",
    "spla_optimistic_internal_residual_fallback_iterations",
    "spla_optimistic_internal_residual_fallback_relres",
    "spla_ritz_accepted_recycle_sources_enabled",
    "spla_broad_ritz_accepted_recycle_sources_enabled",
    "spla_declined_route_count",
    "spla_proposal_joint_rank",
    "spla_num_interval_certified_low",
    "spla_num_interval_certified_high",
    "spla_thinness_score",
    "spla_localization_score",
    "spla_hard_route_predicted_build_cost",
    "spla_hard_route_predicted_remaining_cost",
    "spla_hard_block_enable",
    "spla_hard_block_used",
    "spla_hard_block_pilot_used",
    "spla_hard_block_pilot_iterations",
    "spla_hard_block_pilot_estimated_total_iterations",
    "spla_hard_block_pilot_residual_norm",
    "spla_hard_block_pilot_ms",
    "spla_hard_block_iterations",
    "spla_hard_block_full_relres",
    "spla_hard_block_predicted_ms",
    "spla_hard_block_schur_predicted_ms",
    "spla_hard_block_final_certified",
    "spla_hard_block_pcg_ms",
    "spla_final_residual_ms",
    "spla_final_residual_norm",
    "spla_final_residual_rhs_norm",
    "spla_final_relative_residual_norm",
    "spla_final_requested_rtol",
    "spla_final_internal_rtol_eff",
    "spla_final_requested_tol",
    "spla_final_internal_tol",
    "spla_final_residual_tol",
    "spla_final_pass_requested_tolerance",
    "spla_final_pass_internal_tolerance",
    "spla_final_residual_certified",
    "spla_residual_debt_requested",
    "spla_residual_debt_internal",
    "spla_objective_verified_inexact_step",
    "spla_reference_decrease",
    "spla_model_decrease_inexact_corrected",
    "spla_model_decrease_residual_correction",
    "spla_model_decrease_lambda_hDh",
    "spla_model_decrease_minus_g_dot_h",
    "spla_line_search_cuts",
    "spla_final_operator_lambda",
    "spla_hard_schur_used",
    "spla_hard_schur_requested_budget",
    "spla_hard_schur_effective_budget",
    "spla_hard_schur_max_hard_fraction",
    "spla_hard_schur_min_complement_parameters",
    "spla_hard_schur_hard_parameters",
    "spla_hard_schur_hard_blocks",
    "spla_hard_schur_complement_parameters",
    "spla_hard_schur_product_chunk_cols",
    "spla_hard_route_allow_generic_products",
    "spla_hard_route_allow_dense_oracle",
    "spla_hard_route_backend_available",
    "spla_hard_route_backend_allowed",
    "spla_hard_route_backend_production",
    "spla_hard_route_backend_validation",
    "spla_hard_route_backend_product_batches",
    "spla_hard_route_backend_materialized_batches",
    "spla_hard_route_backend_selected_normal_batches",
    "spla_hard_route_backend_normal_matmat_batches",
    "spla_hard_route_backend_jvp_vjp_batches",
    "spla_hard_route_backend_row_count",
    "spla_hard_schur_principal_assembly_columns",
    "spla_hard_schur_principal_assembly_batches",
    "spla_hard_schur_principal_column_equivalent_products",
    "spla_hard_schur_selected_normal_ms_per_column",
    "spla_hard_schur_selected_normal_ms_per_column_ema",
    "spla_hard_schur_base_pilot_enable",
    "spla_hard_schur_base_pilot_iters",
    "spla_hard_schur_base_pilot_used",
    "spla_hard_schur_base_pilot_converged",
    "spla_hard_schur_base_pilot_iterations",
    "spla_hard_schur_base_pilot_estimated_total_iterations",
    "spla_hard_schur_base_pilot_residual_norm",
    "spla_hard_schur_base_pilot_initial_residual_norm",
    "spla_hard_schur_base_pilot_target_norm",
    "spla_hard_schur_base_pilot_ms",
    "spla_hard_schur_pilot_continuation_used",
    "spla_hard_schur_pilot_continuation_iterations",
    "spla_hard_schur_reduced_maxit",
    "spla_hard_schur_solve_iter_slack",
    "spla_hard_schur_schur_matvecs",
    "spla_hard_schur_schur_matvec_columns",
    "spla_hard_schur_full_A_apps",
    "spla_hard_schur_iterations",
    "spla_hard_schur_principal_probe_relerr",
    "spla_hard_schur_condition",
    "spla_hard_schur_recursive_relres",
    "spla_hard_schur_true_schur_relres",
    "spla_hard_schur_full_relres",
    "spla_hard_schur_hard_relres",
    "spla_hard_schur_sidecar_rank",
    "spla_hard_schur_ritz_rank",
    "spla_hard_schur_ritz_candidate_rank",
    "spla_hard_schur_ritz_rank_after_B",
    "spla_hard_schur_ritz_admitted_rank",
    "spla_hard_schur_ritz_theta_min",
    "spla_hard_schur_ritz_theta_max",
    "spla_hard_schur_ritz_residual_max",
    "spla_hard_schur_ritz_schur_matvecs",
    "spla_hard_schur_ritz_schur_matvec_columns",
    "spla_hard_schur_ritz_full_A_apps",
    "spla_hard_schur_collision_neighbor_candidate_checks",
    "spla_hard_schur_collision_neighbor_edge_count",
    "spla_hard_schur_collision_opposed_neighbor_candidate_checks",
    "spla_hard_schur_collision_opposed_neighbor_edge_count",
    "spla_hard_schur_collision_proposal_pair_count_uncapped",
    "spla_hard_schur_collision_proposal_budget_pruned",
    "spla_hard_schur_collision_proposal_filter_pruned",
    "spla_hard_schur_collision_proposal_radius_guard_pruned",
    "spla_hard_schur_collision_radius_guard_rejected",
    "spla_hard_schur_collision_candidate_rank_raw",
    "spla_hard_schur_collision_candidate_rank_reduced",
    "spla_hard_schur_collision_rank_after_B",
    "spla_hard_schur_collision_admitted_rank",
    "spla_hard_schur_collision_selected_rank",
    "spla_hard_schur_collision_dropped_inside_hard",
    "spla_hard_schur_collision_projected_from_mixed",
    "spla_hard_schur_collision_same_block_suppressed",
    "spla_hard_schur_collision_theta_min",
    "spla_hard_schur_collision_theta_max",
    "spla_hard_schur_collision_residual_max",
    "spla_hard_schur_collision_lifted_rank",
    "spla_hard_schur_selection_rhs_norm",
    "spla_hard_schur_selection_rhs_A_apps",
    "spla_hard_schur_decline_cooldown_remaining",
    "spla_hard_schur_cooldown_break_base_iters",
    "spla_hard_schur_cooldown_break_last_base_iters",
    "spla_hard_schur_cooldown_broken",
    "spla_hard_schur_cache_selection_hit",
    "spla_hard_schur_cache_principal_hit",
    "spla_hard_schur_cache_hits",
    "spla_hard_schur_cache_misses",
    "spla_hard_schur_cache_invalidations",
    "spla_hard_schur_cache_hits_total",
    "spla_hard_schur_cache_misses_total",
    "spla_hard_schur_cache_invalidations_total",
    "spla_hard_schur_principal_assembly_count",
    "spla_hard_schur_principal_reuse_count",
    "spla_hard_schur_damping_refactor_count",
    "spla_hard_schur_cost_model_enabled",
    "spla_hard_schur_cost_model_force",
    "spla_hard_schur_cost_model_build",
    "spla_hard_schur_cost_model_T_base_ms",
    "spla_hard_schur_cost_model_T_hard_schur_ms",
    "spla_hard_schur_cost_model_T_hard_schur_build_ms",
    "spla_hard_schur_cost_model_T_base_total_ms",
    "spla_hard_schur_cost_model_T_hard_schur_total_ms",
    "spla_hard_schur_cost_model_sunk_base_setup_ms",
    "spla_hard_schur_cost_model_base_iters",
    "spla_hard_schur_cost_model_base_history_iters",
    "spla_hard_schur_cost_model_base_pilot_used",
    "spla_hard_schur_cost_model_base_pilot_iterations",
    "spla_hard_schur_cost_model_base_pilot_estimated_total_iterations",
    "spla_hard_schur_cost_model_min_base_iters",
    "spla_hard_schur_cost_model_schur_iters",
    "spla_hard_schur_cost_model_schur_history_iters",
    "spla_hard_schur_cost_model_schur_iter_forecast_conservative",
    "spla_hard_schur_cost_model_hysteresis",
    "spla_hard_schur_cost_model_min_savings_ms",
    "spla_hard_schur_cost_model_assembly_ms",
    "spla_hard_schur_cost_model_assembly_floor_ms",
    "spla_hard_schur_cost_model_assembly_floor_used",
    "spla_hard_schur_cost_model_damping_refactor_ms",
    "spla_hard_schur_cost_model_factor_ms",
    "spla_hard_schur_cost_model_complement_precond_ms",
    "spla_hard_schur_cost_model_complement_apply_ms",
    "spla_hard_schur_cost_model_rhs_reduction_ms",
    "spla_hard_schur_cost_model_ritz_setup_ms",
    "spla_hard_schur_cost_model_ritz_setup_raw_ms",
    "spla_hard_schur_cost_model_ritz_cols_est",
    "spla_hard_schur_ritz_cost_gate_enable",
    "spla_hard_schur_ritz_cost_gate_build",
    "spla_hard_schur_ritz_min_predicted_schur_iters",
    "spla_hard_schur_ritz_max_setup_fraction",
    "spla_hard_schur_cost_model_schur_matvec_ms",
    "spla_hard_schur_cost_model_hard_solve_ms",
    "spla_hard_schur_cost_model_reconstruction_ms",
    "spla_hard_schur_cost_model_full_residual_ms",
    "spla_hard_schur_cost_model_validation_ms",
    "spla_hard_schur_cost_model_used_history",
    "spla_active_metric_exact_for_active_preconditioner",
]
EXTRA_STEP_LAST_FIELDS = [
    "spla_certificate_available",
    "spla_certificate_kind",
    "spla_certificate_unavailable_reason",
    "spla_certificate_aggregate_available",
    "spla_certificate_aggregate_unavailable_reason",
    "spla_certified_base_reason",
    "spla_controller_stage",
    "spla_controller_decision",
    "spla_controller_skip_reason",
    "spla_selected_route",
    "spla_triage_selected_route",
    "spla_declined_routes_and_reasons",
    "spla_lease_state",
    "spla_cooldown_state",
    "spla_proposal_raw_cols_by_source",
    "spla_proposal_retained_rank_by_source",
    "spla_proposal_dropped_rank_by_source",
    "spla_ritz_seed_cols_by_source",
    "spla_broad_ritz_seed_cols_by_source",
    "spla_broad_ritz_recycle_sources",
    "spla_broad_ritz_base_precond_source",
    "spla_heuristic_proposal_retained_rank_by_source",
    "spla_heuristic_proposal_reason",
    "spla_heuristic_proposal_base_precond_source",
    "spla_projected_salvage_source",
    "spla_projected_salvage_reason",
    "spla_cost_model_stage",
    "spla_cost_model_build",
    "spla_cost_model_reason",
    "spla_projected_screen_used",
    "spla_collision_unavailable_reason",
    "spla_collision_neighbor_search_method",
    "spla_collision_opposed_neighbor_search_method",
    "spla_collision_proposal_enable",
    "spla_collision_proposal_pair_policy",
    "spla_collision_preflight_reason",
    "spla_collision_preflight_neighbor_search_method",
    "spla_collision_preflight_proposal_pair_policy",
    "spla_exact_block_precheck_reason",
    "spla_exact_block_precheck_native_unavailable_reason",
    "spla_native_exact_products_unavailable_reason",
    "spla_product_context_unavailable_reason",
    "spla_active_metric_source",
    "spla_joint_projected_metric_source",
    "spla_joint_projected_metric_B_source",
    "spla_segment_block_exact_unavailable_reason",
    "spla_joint_certification_unavailable_reason",
    "spla_ritz_fallback_full_basis",
    "spla_ritz_fallback_budget_reason",
    "spla_ritz_fallback_unavailable_reason",
    "spla_recycled_projected_screen_used",
    "spla_recycled_projected_screen_unavailable_reason",
    "spla_recycle_quarantine_reason",
    "spla_legacy_optimistic_low_rank",
    "spla_direct_factorization_reason",
    "spla_optimistic_generation_key",
    "spla_optimistic_decision",
    "spla_optimistic_one_step_decision",
    "spla_base_pilot_trust_reason",
    "spla_optimistic_watchdog_decision",
    "spla_optimistic_watchdog_reason",
    "spla_optimistic_failure_reason",
    "spla_optimistic_internal_residual_fallback_reason",
    "spla_hard_block_decision",
    "spla_hard_block_reason",
    "spla_spectral_status",
    "spla_route_status",
    "spla_solve_status",
    "spla_linear_status",
    "spla_step_status",
    "spla_final_residual_route",
    "spla_final_residual_failure_reason",
    "spla_final_operator_identity",
    "spla_final_operator_prior_status",
    "spla_generic_certification_metric_source",
    "spla_generic_certification_active_base_kind",
    "spla_generic_certification_metric_exact_for_active_preconditioner",
    "spla_hard_schur_selector",
    "spla_hard_schur_selected_block_ids",
    "spla_hard_schur_selected_block_scores",
    "spla_hard_schur_selected_block_sizes",
    "spla_hard_route_backend_kind",
    "spla_hard_route_backend_reason",
    "spla_hard_schur_product_source",
    "spla_hard_schur_principal_assembly_source",
    "spla_hard_schur_fallback_reason",
    "spla_hard_schur_ritz_enable",
    "spla_hard_schur_ritz_reason",
    "spla_hard_schur_ritz_cost_gate_reason",
    "spla_hard_schur_collision_reason",
    "spla_hard_schur_collision_neighbor_search_method",
    "spla_hard_schur_collision_opposed_neighbor_search_method",
    "spla_hard_schur_collision_proposal_pair_policy",
    "spla_hard_schur_selection_rhs_source",
    "spla_hard_schur_cache_reuse_enabled",
    "spla_hard_schur_cache_key",
    "spla_hard_schur_cache_previous_key",
    "spla_hard_schur_cache_status",
    "spla_hard_schur_cache_invalidated",
    "spla_hard_schur_cache_invalidation_reason",
    "spla_hard_schur_cooldown_break_reason",
    "spla_hard_schur_cache_linearization_token",
    "spla_hard_schur_undamped_principal_cached",
    "spla_hard_schur_undamped_principal_shape",
    "spla_hard_schur_cost_model_reason",
    "spla_hard_schur_cost_model_assembly_source",
    "spla_hard_schur_cost_model_base_kind",
]
EXTRA_RUN_FIELDNAMES = [f"mean_{name}" for name in EXTRA_STEP_MEAN_FIELDS] + [
    f"last_{name}" for name in EXTRA_STEP_LAST_FIELDS
]
FIRST_SPLA_RUN_NUMERIC_FIELDS = [
    "first_spla_step_index",
    "first_spla_step_time_ms",
    "first_spla_total_setup_ms",
    "first_spla_hard_schur_used",
    "first_spla_hard_schur_hard_parameters",
    "first_spla_hard_schur_sidecar_rank",
    "first_spla_hard_schur_ritz_rank",
    "first_spla_hard_schur_collision_admitted_rank",
    "first_spla_hard_schur_cache_hits",
    "first_spla_hard_schur_cache_misses",
    "first_spla_hard_schur_principal_assembly_count",
    "first_spla_hard_schur_principal_reuse_count",
    "first_spla_hard_schur_damping_refactor_count",
    "first_spla_hard_schur_full_A_apps",
    "first_spla_hard_schur_schur_matvecs",
    "first_spla_hard_schur_iterations",
    "first_spla_hard_schur_full_relres",
    "first_spla_hard_schur_assembly_ms",
    "first_spla_hard_schur_undamped_assembly_ms",
    "first_spla_hard_schur_damping_refactor_ms",
    "first_spla_hard_schur_factor_ms",
    "first_spla_hard_schur_pcg_ms",
    "first_spla_hard_schur_full_residual_ms",
    "first_spla_hard_schur_cost_model_build",
]
FIRST_SPLA_RUN_TEXT_FIELDS = [
    "first_spla_route_label",
    "first_spla_route_reason",
    "first_spla_controller_skip_reason",
    "first_spla_hard_schur_fallback_reason",
    "first_spla_hard_schur_cost_model_reason",
    "first_spla_hard_schur_cache_status",
]
FIRST_SPLA_SUMMARY_FIELDNAMES = [f"mean_{name}" for name in FIRST_SPLA_RUN_NUMERIC_FIELDS] + [
    f"last_{name}" for name in FIRST_SPLA_RUN_TEXT_FIELDS
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time-to-target benchmark for direct_solve vs matfree LM on AI Feynman pb029."
    )
    parser.add_argument(
        "--filepath",
        type=str,
        # default="data/pb029_I_30_3_data.csv",
        default="data/pb011_I_12_11_data.csv",
        help="CSV filepath for pb029 data.",
    )
    parser.add_argument(
        "--num-segments",
        type=int,
        nargs="+",
        default=DEFAULT_NUM_SEGMENTS,
        help="Segment counts to sweep. Default crosses roughly 5k parameters.",
    )
    parser.add_argument(
        "--seg-width",
        type=int,
        default=0,
        help="Segment width for the G_Model setup. Use 0 to match Nxvars.",
    )
    parser.add_argument("--train-size", type=int, default=2000, help="Number of training samples.")
    parser.add_argument("--val-size", type=int, default=2000, help="Number of validation samples.")
    parser.add_argument("--batch-size", type=int, default=2000, help="Requested batch size; full batch is enforced.")
    parser.add_argument("--model-scale", type=float, default=0.1, help="Initial model parameter scale.")
    parser.add_argument(
        "--canonical-init",
        dest="canonical_init",
        action="store_true",
        default=True,
        help="Run canonical greedy initialization before timing each model (default).",
    )
    parser.add_argument(
        "--no-canonical-init",
        dest="canonical_init",
        action="store_false",
        help="Use the seeded random model initialization instead of canonical initialization.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Independent repeats per setup.")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1,
        help="Warmup optimizer steps before timing each case.",
    )
    parser.add_argument(
        "--target-loss",
        type=float,
        default=1.0e-3,
        help="Absolute training loss threshold used as the time-to-target stopping criterion (default: 1e-3).",
    )
    parser.add_argument(
        "--timed-steps",
        "--max-direct-steps",
        dest="timed_steps",
        type=int,
        default=1000,
        help=(
            "Safety cap for direct_solve target-loss timing. "
            "The --timed-steps spelling is retained for compatibility."
        ),
    )
    parser.add_argument(
        "--max-matfree-steps",
        type=int,
        default=0,
        help="Safety cap for matfree target-loss runs. 0 uses 10 * --max-direct-steps.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Retry a benchmark run this many times if optimizer raises.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--enable-linalg-checks",
        action="store_true",
        help="Enable linear-system invariant probes. Off by default so matfree timing is not dominated by probes.",
    )
    parser.add_argument(
        "--allow-inexact-spla-blocks",
        action="store_true",
        help=(
            "Allow the SPLA-on case to continue if exact segment-block assembly is unavailable. "
            "By default this benchmark requires state['spla_segment_block_exact'] is True."
        ),
    )
    parser.add_argument(
        "--disable-spla-unified-controller",
        action="store_true",
        help="Disable the automatic optimistic-centered SPLA controller.",
    )
    parser.add_argument(
        "--spla-legacy-optimistic-low-rank",
        action="store_true",
        help=(
            "Temporary diagnostic mode: force the SPLA-on case through the older broad Ritz/recycle "
            "low-rank balancing path used by the original direct_vs_matfree benchmark."
        ),
    )
    parser.add_argument(
        "--spla-diagnostic-split",
        action="store_true",
        help=(
            "Run strict-certified and forced optimistic SPLA rows separately. "
            "By default the benchmark runs one automatic SPLA row that reconsiders the route each LM solve."
        ),
    )
    parser.add_argument(
        "--disable-spla-direct-factorization",
        action="store_true",
        help="Disable the dense direct competing branch inside the SPLA-on matfree controller.",
    )
    parser.add_argument(
        "--spla-direct-nmax",
        type=int,
        default=0,
        help=(
            "Maximum solve dimension for the dense direct competing branch inside the automatic "
            "SPLA row; 0 disables this branch by size."
        ),
    )
    parser.add_argument(
        "--disable-spla-base-pilot",
        action="store_true",
        help="Disable the reusable base-PCG checkpoint pilot used by the automatic controller.",
    )
    parser.add_argument(
        "--spla-base-pilot-iters",
        type=int,
        default=5,
        help="Maximum ordinary PCG iterations for the reusable unified-controller base pilot.",
    )
    parser.add_argument(
        "--disable-spla-optimistic",
        action="store_true",
        help="Disable the optimistic low-rank balancing route in the unified controller.",
    )
    parser.add_argument(
        "--disable-spla-optimistic-proposal-recycle",
        action="store_true",
        help=(
            "Disable accepted-direction recycle seeds for the cheap optimistic broad-Ritz proposal bank. "
            "This does not change certified recycled-candidate admission."
        ),
    )
    parser.add_argument(
        "--spla-optimistic-bootstrap-steps",
        type=int,
        default=4,
        help=(
            "Early LM solves in which an easy base pilot may not starve the cheap optimistic proposal bank; "
            "0 disables this bootstrap exception."
        ),
    )
    parser.add_argument(
        "--disable-spla-optimistic-one-step",
        action="store_true",
        help="Disable the cheap one-step optimistic low-rank balancing probe.",
    )
    parser.add_argument(
        "--disable-spla-optimistic-race",
        action="store_true",
        help="Disable the short common-checkpoint PCG race between base and optimistic balancing.",
    )
    parser.add_argument(
        "--spla-optimistic-race-iters",
        type=int,
        default=4,
        help="PCG iterations per route in the common-checkpoint base-vs-optimistic race.",
    )
    parser.add_argument(
        "--spla-optimistic-hysteresis",
        type=float,
        default=0.20,
        help="Fractional margin required before optimistic balancing beats the base route.",
    )
    parser.add_argument(
        "--spla-optimistic-on-lease",
        type=int,
        default=10,
        help="Accepted solves for which an optimistic route stays warm before re-probing.",
    )
    parser.add_argument(
        "--spla-optimistic-off-cooldown",
        type=int,
        default=5,
        help="Initial solves to skip optimistic balancing after a measured miss.",
    )
    parser.add_argument(
        "--spla-optimistic-off-cooldown-max",
        type=int,
        default=20,
        help="Maximum exponential cooldown length after repeated optimistic misses.",
    )
    parser.add_argument(
        "--spla-optimistic-cooldown-break-base-iters",
        type=int,
        default=128,
        help="Break optimistic cooldown early once recent base PCG reaches this many iterations; 0 disables.",
    )
    parser.add_argument(
        "--disable-spla-optimistic-watchdog",
        action="store_true",
        help="Disable the bounded optimistic-PCG watchdog after an optimistic route is selected.",
    )
    parser.add_argument(
        "--spla-optimistic-watchdog-iters",
        type=int,
        default=16,
        help="Optimistic PCG iterations to run before comparing against recent base history.",
    )
    parser.add_argument(
        "--spla-optimistic-watchdog-slack",
        type=float,
        default=1.5,
        help="Abort optimistic if watchdog-predicted wall time exceeds this multiple of base.",
    )
    parser.add_argument(
        "--spla-optimistic-actual-iter-slack",
        type=float,
        default=1.5,
        help="Cool down optimistic after a completed optimistic solve exceeds recent base PCG iterations by this factor.",
    )
    parser.add_argument(
        "--disable-spla-optimistic-legacy-budget",
        action="store_true",
        help="Disable the legacy eta-derived PCG cap for heuristic optimistic continuation.",
    )
    parser.add_argument(
        "--disable-spla-optimistic-inexact-forcing",
        action="store_true",
        help="Require budget-capped heuristic optimistic solves to meet the requested linear residual tolerance.",
    )
    parser.add_argument(
        "--spla-optimistic-inexact-rtol",
        type=float,
        default=1.0,
        help="Non-certifying full-residual threshold for accepting a budget-capped heuristic optimistic LM step.",
    )
    parser.add_argument(
        "--spla-optimistic-require-internal-residual",
        action="store_true",
        help=(
            "Experimental: if optimistic inexact PCG misses --spla-optimistic-inexact-rtol, "
            "resume from that checkpoint with the base preconditioner up to the original PCG budget."
        ),
    )
    parser.add_argument(
        "--disable-spla-projected-salvage",
        action="store_true",
        help="Disable the verified Galerkin checkpoint correction from reusable SPLA probe directions.",
    )
    parser.add_argument(
        "--spla-projected-salvage-rank-cap",
        type=int,
        default=32,
        help="Maximum rank used by the route-neutral projected salvage correction.",
    )
    parser.add_argument(
        "--spla-projected-salvage-min-rel-decrease",
        type=float,
        default=1.0e-6,
        help="Minimum fresh residual relative decrease required to accept projected salvage.",
    )
    parser.add_argument(
        "--spla-generic-ritz-fallback",
        action="store_true",
        help="Enable the certified exact-B generic Ritz fallback. Default off for the first collision-only campaign.",
    )
    parser.add_argument(
        "--spla-recycle-enable",
        action="store_true",
        help="Enable SPLA recycling. Default off so the first campaign uses fixed solve coordinates only.",
    )
    parser.add_argument(
        "--spla-enable-below-lambda",
        type=float,
        default=1.0e-6,
        help=(
            "For the SPLA-on case, enable certified SPLA only when the current LM lambda is at or below this value. "
            "Use inf to recover always-on SPLA behavior."
        ),
    )
    parser.add_argument(
        "--spla-collision-radius",
        type=float,
        default=1.0e-6,
        help="Whitened hinge-geometry radius used to form analytic collision clusters.",
    )
    parser.add_argument(
        "--disable-spla-collision-proposals",
        action="store_true",
        help="Disable budgeted nearest-neighbour collision proposals and use exact radius scans.",
    )
    parser.add_argument(
        "--spla-collision-proposal-topk",
        type=int,
        default=8,
        help="Per-hinge nearest-neighbour proposal count for collision geometry.",
    )
    parser.add_argument(
        "--spla-collision-proposal-budget",
        type=int,
        default=4096,
        help="Global retained hinge-pair proposal budget per collision detection call; 0 disables this cap.",
    )
    parser.add_argument(
        "--spla-collision-proposal-exact-nmax",
        type=int,
        default=256,
        help="Use exact all-pairs top-k collision proposals up to this hinge count.",
    )
    parser.add_argument(
        "--spla-collision-proposal-projection-count",
        type=int,
        default=4,
        help="Projection-sort passes for large budgeted collision proposal searches.",
    )
    parser.add_argument(
        "--spla-collision-proposal-projection-window",
        type=int,
        default=16,
        help="Sorted-neighbour window per projection pass for large collision proposal searches.",
    )
    parser.add_argument(
        "--spla-collision-proposal-radius-guard",
        type=float,
        default=0.0,
        help="Optional broad absolute distance guard for collision proposals; 0 disables.",
    )
    parser.add_argument(
        "--spla-no-candidate-cooldown",
        type=int,
        default=16,
        help=(
            "After a certified geometry preflight finds no collision candidates, "
            "skip this many subsequent SPLA preflights and use ordinary PCG. "
            "Use 0 to rescan every SPLA-enabled solve."
        ),
    )
    parser.add_argument("--spla-coarse-rank-cap", type=int, default=16, help="Hard certified SPLA coarse-rank cap.")
    parser.add_argument(
        "--spla-exact-block-max-parameters",
        type=int,
        default=0,
        help="Skip certified SPLA exact-block setup above this solve size; 0 disables.",
    )
    parser.add_argument(
        "--spla-exact-block-setup-ms-budget",
        type=float,
        default=0.0,
        help="Skip certified SPLA after a prior exact-block setup exceeds this many ms; 0 disables.",
    )
    parser.add_argument(
        "--disable-spla-native-exact-products",
        action="store_true",
        help="Disable provider-native exact segment-block products and use the row-Jacobian oracle path.",
    )
    parser.add_argument(
        "--spla-dense-oracle",
        action="store_true",
        help=(
            "Enable dense weighted residual-row oracle products for small-system validation. "
            "Default off so benchmark routes exercise production streaming/native products."
        ),
    )
    parser.add_argument(
        "--spla-global-candidate-rank-cap",
        type=int,
        default=64,
        help="Raw collision/recycle/Ritz candidate cap before joint certification.",
    )
    parser.add_argument(
        "--spla-hard-schur",
        action="store_true",
        help="Enable the production hard-coordinate Schur route for the SPLA-on matfree case.",
    )
    parser.add_argument(
        "--spla-hard-schur-budget",
        type=int,
        default=2048,
        help="Hard-coordinate Schur budget h, independent of thin coarse rank r.",
    )
    parser.add_argument(
        "--spla-hard-schur-min-parameters",
        type=int,
        default=0,
        help="Minimum solve dimension before attempting hard-coordinate Schur.",
    )
    parser.add_argument(
        "--spla-hard-schur-selector",
        choices=["hybrid_trace_rhs", "hybrid", "trace", "structural_trace", "rhs"],
        default="hybrid_trace_rhs",
        help="Whole-block selector for production hard-coordinate Schur.",
    )
    parser.add_argument(
        "--spla-hard-schur-true-residual-every",
        type=int,
        default=25,
        help="True Schur residual recompute cadence inside hard-Schur PCG.",
    )
    parser.add_argument(
        "--spla-hard-schur-validation-probes",
        type=int,
        default=2,
        help="Deterministic A_HH validation probes before hard-Schur Cholesky.",
    )
    parser.add_argument(
        "--spla-hard-schur-product-chunk-cols",
        type=int,
        default=16,
        help="Selected-column chunk size for exact hard-principal assembly.",
    )
    parser.add_argument(
        "--spla-hard-route-allow-generic-products",
        action="store_true",
        help="Validation opt-in: allow hard routes to assemble A_HH from generic normal/JVP products when selected-normal is unavailable.",
    )
    parser.add_argument(
        "--spla-hard-route-allow-dense-oracle",
        action="store_true",
        help="Validation opt-in: allow hard routes to use the dense weighted-row oracle backend.",
    )
    parser.add_argument(
        "--disable-spla-hard-block",
        action="store_true",
        help="Disable the full-space agglomerated hard-block sibling tried after A_HH is factored.",
    )
    parser.add_argument(
        "--spla-hard-block-pilot-iters",
        type=int,
        default=4,
        help="PCG iterations for the hard-block sibling pilot after hard-principal factorization.",
    )
    parser.add_argument(
        "--spla-hard-block-hysteresis",
        type=float,
        default=0.15,
        help="Fractional margin required before hard-block PCG beats hard-Schur after A_HH is available.",
    )
    parser.add_argument(
        "--disable-spla-hard-schur-base-pilot",
        action="store_true",
        help="Disable the reusable base-PCG pilot used by the hard-Schur breakeven gate.",
    )
    parser.add_argument(
        "--spla-hard-schur-base-pilot-iters",
        type=int,
        default=32,
        help="Maximum ordinary PCG iterations used for the reusable hard-Schur base pilot.",
    )
    parser.add_argument(
        "--spla-hard-schur-solve-iter-slack",
        type=float,
        default=1.5,
        help="Reduced Schur PCG cap as slack times the breakeven model's predicted Schur iterations.",
    )
    parser.add_argument(
        "--spla-hard-schur-residual-safety-factor",
        type=float,
        default=1.0,
        help="Final full-residual acceptance factor for hard-Schur certification; 1.0 means requested tolerance.",
    )
    parser.add_argument(
        "--spla-hard-schur-condition-diagnostics",
        action="store_true",
        help="Compute full eigvalsh(A_HH) condition diagnostics after Cholesky; off by default.",
    )
    parser.add_argument(
        "--spla-hard-schur-min-base-pcg-iters",
        type=int,
        default=64,
        help="Require this many recent full-space base-PCG iterations before hard-Schur may build; 0 disables.",
    )
    parser.add_argument(
        "--spla-hard-schur-cooldown-break-base-iters",
        type=int,
        default=512,
        help="Break hard-Schur skip cooldown early once recent base PCG reaches this many iterations; 0 disables.",
    )
    parser.add_argument(
        "--spla-hard-schur-max-hard-fraction",
        type=float,
        default=0.75,
        help="Maximum hard-coordinate fraction h/n; 0 disables this guard.",
    )
    parser.add_argument(
        "--spla-hard-schur-min-complement-parameters",
        type=int,
        default=256,
        help="Minimum complement size for large systems after hard-block selection; 0 disables.",
    )
    parser.add_argument(
        "--disable-spla-hard-schur-cost-model",
        action="store_true",
        help="Disable the hard-Schur breakeven gate; useful for algebra-only canaries.",
    )
    parser.add_argument(
        "--spla-hard-schur-cost-force",
        action="store_true",
        help="Force hard-Schur even when the hard-Schur breakeven gate predicts no speedup.",
    )
    parser.add_argument(
        "--spla-hard-schur-cost-base-iters",
        type=int,
        default=0,
        help="Override exact-block base PCG iterations in the hard-Schur breakeven model; 0 estimates from history/maxit.",
    )
    parser.add_argument(
        "--spla-hard-schur-cost-schur-iters",
        type=int,
        default=0,
        help="Override reduced Schur PCG iterations in the hard-Schur breakeven model; 0 uses the configured fraction.",
    )
    parser.add_argument(
        "--spla-hard-schur-cost-assembly-ms",
        type=float,
        default=0.0,
        help="Fallback hard-Schur undamped principal assembly estimate before timing history is available.",
    )
    parser.add_argument(
        "--spla-hard-schur-cost-hysteresis",
        type=float,
        default=0.20,
        help="Fractional savings margin required by the hard-Schur breakeven gate.",
    )
    parser.add_argument(
        "--spla-hard-schur-ritz",
        action="store_true",
        help="Enable the thin reduced-Schur Ritz/balancing sidecar inside the hard-Schur route.",
    )
    parser.add_argument(
        "--spla-hard-schur-ritz-rank-cap",
        type=int,
        default=32,
        help="Maximum reduced Ritz sidecar rank r for hard-Schur; independent of hard budget h.",
    )
    parser.add_argument(
        "--disable-spla-hard-schur-ritz-cost-gate",
        action="store_true",
        help="Disable the separate reduced-Ritz setup breakeven gate.",
    )
    parser.add_argument(
        "--spla-hard-schur-ritz-min-predicted-schur-iters",
        type=int,
        default=128,
        help="Minimum predicted reduced Schur PCG iterations before building the Ritz sidecar.",
    )
    parser.add_argument(
        "--spla-hard-schur-ritz-max-setup-fraction",
        type=float,
        default=0.25,
        help="Maximum predicted Ritz setup cost as a fraction of predicted reduced Schur work; 0 disables this guard.",
    )
    parser.add_argument(
        "--spla-generic-ritz-max-a-apps",
        type=int,
        default=4096,
        help="Column-equivalent A-application setup budget for the generic Ritz fallback; 0 disables.",
    )
    parser.add_argument(
        "--spla-generic-ritz-setup-ms-budget",
        type=float,
        default=0.0,
        help="Wall-clock setup budget in ms for generic Ritz fallback; 0 disables.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).with_name("direct_vs_matfree_speedup.pdf")),
        help="Output figure path.",
    )
    parser.add_argument(
        "--campaign-report",
        type=str,
        default="",
        help=(
            "Optional Markdown campaign report path. Use 'auto' to write "
            "<output-stem>_campaign.md beside the benchmark outputs."
        ),
    )
    parser.add_argument("--dpi", type=int, default=180, help="Figure DPI.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip benchmarking; re-plot from existing summary CSV.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=1,
        help="Intra-op CPU threads for PyTorch/BLAS (default: 1 for reproducible timing).",
    )
    parser.add_argument(
        "--interop-threads",
        type=int,
        default=1,
        help="PyTorch inter-op threads. Keep this at 1 when sweeping intra-op BLAS parallelism.",
    )
    parser.add_argument(
        "--microbenchmark-products",
        action="store_true",
        help="Run a product microbenchmark for scalar matvec, rank-k matmat, and one SPLA step.",
    )
    parser.add_argument(
        "--microbenchmark-only",
        action="store_true",
        help="Run only the product microbenchmark and skip the time-to-target benchmark.",
    )
    parser.add_argument(
        "--frozen-lm-fixtures",
        nargs="+",
        default=[],
        choices=FROZEN_LM_FIXTURE_NAMES + ["all"],
        help=(
            "Run fast synthetic frozen-LM SPLA fixtures and write "
            "direct_vs_matfree_speedup_frozen_lm*.csv. Use 'all' for the full fixture set."
        ),
    )
    parser.add_argument(
        "--frozen-lm-only",
        action="store_true",
        help="Run only the synthetic frozen-LM fixtures and skip the data benchmark.",
    )
    parser.add_argument(
        "--frozen-lm-variants",
        nargs="+",
        default=[],
        choices=FROZEN_LM_VARIANT_NAMES + ["all"],
        help=(
            "Synthetic frozen-LM route variants. Default is spla_off spla_on; "
            "use 'all' for unified default, legacy optimistic, hard-forced, "
            "mode-certified-only, direct-factorization, and SPLA-off."
        ),
    )
    parser.add_argument("--frozen-lm-n", type=int, default=96, help="Dimension for synthetic frozen-LM fixtures.")
    parser.add_argument(
        "--frozen-lm-repeats",
        type=int,
        default=1,
        help="Independent repeats for synthetic frozen-LM fixtures.",
    )
    parser.add_argument(
        "--frozen-lm-rtol",
        type=float,
        default=1.0e-10,
        help="True relative residual tolerance for synthetic frozen-LM fixtures.",
    )
    parser.add_argument(
        "--frozen-lm-base-maxit",
        type=int,
        default=96,
        help="Base PCG iteration cap for synthetic frozen-LM fixtures.",
    )
    parser.add_argument(
        "--frozen-lm-assertions",
        choices=["strict", "warn", "off"],
        default="strict",
        help=(
            "Check frozen-LM route contracts and algorithmic expectations. "
            "'strict' raises on failures; 'warn' prints failures; 'off' only writes telemetry."
        ),
    )
    parser.add_argument(
        "--microbenchmark-ranks",
        type=int,
        nargs="+",
        default=[4, 8, 16],
        help="Matmat ranks to test in the product microbenchmark.",
    )
    parser.add_argument(
        "--microbenchmark-repeats",
        type=int,
        default=3,
        help="Repeated timings per product in the product microbenchmark.",
    )
    parser.add_argument(
        "--thread-sweep",
        type=int,
        nargs="+",
        default=[],
        help="Run --microbenchmark-only in a fresh subprocess for each listed intra-op thread count.",
    )
    return parser.parse_args()


def sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)


def _clean_segment_list(values: Sequence[int], *, name: str) -> List[int]:
    out: List[int] = []
    seen = set()
    for raw in values:
        n = int(raw)
        if n <= 0:
            raise ValueError(f"{name} must contain only positive integers, got {n}.")
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
    if not out:
        raise ValueError(f"{name} must contain at least one segment count.")
    return out


def resolve_data_path(filepath: str) -> Path:
    candidates = [
        Path(filepath),
        Path(__file__).resolve().parent / filepath,
        Path(__file__).resolve().parents[2] / filepath,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find data file. Checked: {checked}")


def make_pb029_dataloaders(
    *,
    filepath: Path,
    train_size: int,
    val_size: int,
    requested_batch_size: int,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, int, int, int, int]:
    _x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(str(filepath))
    nyvars = int(y_data.shape[1])

    dataset_train = nestynet.dataloader.PhysDataset(
        str(filepath),
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=train_size,
        ndata_select_val=val_size,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        str(filepath),
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=train_size,
        ndata_select_val=val_size,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )

    if requested_batch_size < int(len(dataset_train)):
        print(
            f"Requested batch_size={requested_batch_size}, "
            f"but using full-batch train={int(len(dataset_train))} for LM timing."
        )
    batch_size_train = int(len(dataset_train))
    batch_size_val = int(len(dataset_val))

    dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size_train, shuffle=False, drop_last=False)
    dl_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size_val, shuffle=False, drop_last=False)
    return dl_train, dl_val, int(nxvars), nyvars, len(dataset_train), len(dataset_val)


def build_segmented_model(
    *,
    num_segments: int,
    nx: int,
    ny: int,
    seg_width: int,
    model_scale: float,
    device: torch.device,
) -> torch.nn.Module:
    return (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            ny,
            nx,
            num_segments,
            model_scale,
            dtype,
            device,
            seg_width=seg_width,
        )
        .to(device)
        .to(dtype)
    )


def build_optimizer(
    *,
    strategy: str,
    nystrom: object = None,
    spla: Optional[bool],
    canonical_init: bool,
    enable_linalg_checks: bool,
    spla_generic_ritz_fallback: bool,
    spla_recycle_enable: bool,
    spla_coarse_rank_cap: int,
    spla_global_candidate_rank_cap: int,
    spla_collision_radius: float,
    spla_collision_proposal_enable: bool,
    spla_collision_proposal_topk: int,
    spla_collision_proposal_budget: int,
    spla_collision_proposal_exact_nmax: int,
    spla_collision_proposal_projection_count: int,
    spla_collision_proposal_projection_window: int,
    spla_collision_proposal_radius_guard: float,
    spla_no_candidate_cooldown: int,
    spla_exact_block_max_parameters: int,
    spla_exact_block_setup_ms_budget: float,
    spla_native_exact_products_enable: bool,
    spla_dense_oracle_enable: bool,
    spla_unified_controller_enable: bool,
    spla_direct_factorization_enable: bool,
    spla_direct_nmax: int,
    spla_base_pilot_enable: bool,
    spla_base_pilot_iters: int,
    spla_optimistic_enable: bool,
    spla_optimistic_proposal_recycle_enable: bool,
    spla_optimistic_bootstrap_steps: int,
    spla_optimistic_one_step_enable: bool,
    spla_optimistic_race_enable: bool,
    spla_optimistic_race_iters: int,
    spla_optimistic_hysteresis: float,
    spla_optimistic_on_lease: int,
    spla_optimistic_off_cooldown: int,
    spla_optimistic_off_cooldown_max: int,
    spla_optimistic_cooldown_break_base_iters: int,
    spla_optimistic_watchdog_enable: bool,
    spla_optimistic_watchdog_iters: int,
    spla_optimistic_watchdog_slack: float,
    spla_optimistic_actual_iter_slack: float,
    spla_optimistic_legacy_budget_enable: bool,
    spla_optimistic_inexact_forcing_enable: bool,
    spla_optimistic_inexact_rtol: float,
    spla_optimistic_require_internal_residual: bool,
    spla_projected_salvage_enable: bool,
    spla_projected_salvage_rank_cap: int,
    spla_projected_salvage_min_rel_decrease: float,
    spla_generic_ritz_max_a_apps: int,
    spla_generic_ritz_setup_ms_budget: float,
    num_segments: int,
    nx: int,
    ny: int,
    seg_width: int,
    model_scale: float,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    spla_hard_schur_enable: bool = False,
    spla_hard_schur_budget: int = 2048,
    spla_hard_schur_min_parameters: int = 0,
    spla_hard_schur_selector: str = "hybrid_trace_rhs",
    spla_hard_schur_true_residual_every: int = 25,
    spla_hard_schur_validation_probes: int = 2,
    spla_hard_schur_product_chunk_cols: int = 16,
    spla_hard_route_allow_generic_products: bool = False,
    spla_hard_route_allow_dense_oracle: bool = False,
    spla_hard_block_enable: bool = True,
    spla_hard_block_pilot_iters: int = 4,
    spla_hard_block_hysteresis: float = 0.15,
    spla_hard_schur_base_pilot_enable: bool = True,
    spla_hard_schur_base_pilot_iters: int = 32,
    spla_hard_schur_solve_iter_slack: float = 1.5,
    spla_hard_schur_residual_safety_factor: float = 1.0,
    spla_hard_schur_condition_diagnostics_enable: bool = False,
    spla_hard_schur_min_base_pcg_iters: int = 64,
    spla_hard_schur_cooldown_break_base_iters: int = 512,
    spla_hard_schur_max_hard_fraction: float = 0.75,
    spla_hard_schur_min_complement_parameters: int = 256,
    spla_hard_schur_cost_model_enable: bool = True,
    spla_hard_schur_cost_force: bool = False,
    spla_hard_schur_cost_base_iters: int = 0,
    spla_hard_schur_cost_schur_iters: int = 0,
    spla_hard_schur_cost_assembly_ms: float = 0.0,
    spla_hard_schur_cost_hysteresis: float = 0.20,
    spla_hard_schur_ritz_enable: bool = False,
    spla_hard_schur_ritz_rank_cap: int = 32,
    spla_hard_schur_ritz_cost_gate_enable: bool = True,
    spla_hard_schur_ritz_min_predicted_schur_iters: int = 128,
    spla_hard_schur_ritz_max_setup_fraction: float = 0.25,
    spla_legacy_optimistic_low_rank: bool = False,
) -> nestynet.optimizer.Predictive_LM_Optimizer:
    model = build_segmented_model(
        num_segments=num_segments,
        nx=nx,
        ny=ny,
        seg_width=seg_width,
        model_scale=model_scale,
        device=device,
    )
    provider = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(num_segments),
        block_size_target=None,
    )
    params = list(model.parameters())

    def make_residual_factory(dataloader: torch.utils.data.DataLoader):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[provider],
                dataloader=dataloader,
                device=device,
            )

        return factory

    legacy_optimistic = bool(spla and spla_legacy_optimistic_low_rank)
    cfg = nestynet.optimizer.LMConfig(
        verbose=False,
        log_to_console=False,
        max_iter=100000,
        chisq_tol=1e-16,
        LM_strategy=strategy,
        spla_enable=spla,
        nystrom_enable=None if nystrom is None else bool(nystrom),
        block_topology_cache_enable=False,
        timing_profile_enable=True,
        linalg_invariant_checks_enable=bool(enable_linalg_checks),
        use_quadratic_extrapolation=True,
        auto_enable_linear_refinement=True,
        linear_refinement=True,
        spla_controller_enable=True,
        spla_mode="balancing" if legacy_optimistic else "certified",
        spla_unified_controller_enable=False if legacy_optimistic else bool(spla_unified_controller_enable),
        spla_direct_factorization_enable=False if legacy_optimistic else bool(spla_direct_factorization_enable),
        spla_direct_nmax=max(0, int(spla_direct_nmax)),
        spla_base_pilot_enable=bool(spla_base_pilot_enable),
        spla_base_pilot_iters=max(0, int(spla_base_pilot_iters)),
        spla_optimistic_enable=bool(spla_optimistic_enable),
        spla_optimistic_proposal_recycle_enable=bool(spla_optimistic_proposal_recycle_enable),
        spla_optimistic_bootstrap_steps=max(0, int(spla_optimistic_bootstrap_steps)),
        spla_optimistic_one_step_enable=bool(spla_optimistic_one_step_enable),
        spla_optimistic_race_enable=bool(spla_optimistic_race_enable),
        spla_optimistic_race_iters=max(0, int(spla_optimistic_race_iters)),
        spla_optimistic_hysteresis=max(0.0, float(spla_optimistic_hysteresis)),
        spla_optimistic_on_lease=max(0, int(spla_optimistic_on_lease)),
        spla_optimistic_off_cooldown=max(0, int(spla_optimistic_off_cooldown)),
        spla_optimistic_off_cooldown_max=max(0, int(spla_optimistic_off_cooldown_max)),
        spla_optimistic_cooldown_break_base_iters=max(0, int(spla_optimistic_cooldown_break_base_iters)),
        spla_optimistic_watchdog_enable=bool(spla_optimistic_watchdog_enable),
        spla_optimistic_watchdog_iters=max(0, int(spla_optimistic_watchdog_iters)),
        spla_optimistic_watchdog_slack=max(1.0, float(spla_optimistic_watchdog_slack)),
        spla_optimistic_actual_iter_slack=max(1.0, float(spla_optimistic_actual_iter_slack)),
        spla_optimistic_legacy_budget_enable=bool(spla_optimistic_legacy_budget_enable),
        spla_optimistic_inexact_forcing_enable=bool(spla_optimistic_inexact_forcing_enable),
        spla_optimistic_inexact_rtol=max(0.0, float(spla_optimistic_inexact_rtol)),
        spla_optimistic_require_internal_residual=bool(spla_optimistic_require_internal_residual),
        spla_projected_salvage_enable=bool(spla_projected_salvage_enable),
        spla_projected_salvage_rank_cap=max(0, int(spla_projected_salvage_rank_cap)),
        spla_projected_salvage_min_rel_decrease=max(0.0, float(spla_projected_salvage_min_rel_decrease)),
        spla_base="segment_block",
        spla_coarse_rank_cap=max(0, int(spla_coarse_rank_cap)),
        spla_coarse_rank=max(0, int(spla_coarse_rank_cap)),
        spla_coarse_selection="predicted_time",
        spla_global_candidate_rank_cap=max(0, int(spla_global_candidate_rank_cap)),
        spla_certified_base_enable=True,
        spla_cost_model_enable=True,
        spla_collision_preflight_enable=True,
        spla_collision_preflight_no_candidate_cooldown=max(0, int(spla_no_candidate_cooldown)),
        spla_collision_radius=max(0.0, float(spla_collision_radius)),
        spla_collision_proposal_enable=bool(spla_collision_proposal_enable),
        spla_collision_proposal_topk=max(0, int(spla_collision_proposal_topk)),
        spla_collision_proposal_budget=max(0, int(spla_collision_proposal_budget)),
        spla_collision_proposal_exact_nmax=max(0, int(spla_collision_proposal_exact_nmax)),
        spla_collision_proposal_projection_count=max(0, int(spla_collision_proposal_projection_count)),
        spla_collision_proposal_projection_window=max(0, int(spla_collision_proposal_projection_window)),
        spla_collision_proposal_radius_guard=max(0.0, float(spla_collision_proposal_radius_guard)),
        spla_projected_screen_enable=True,
        spla_projected_release_enable=True,
        spla_legacy_projected_deflation=False,
        spla_segment_block_exact_enable=False if legacy_optimistic else True,
        spla_native_exact_products_enable=False if legacy_optimistic else bool(spla_native_exact_products_enable),
        spla_exact_block_max_parameters=max(0, int(spla_exact_block_max_parameters)),
        spla_exact_block_setup_ms_budget=max(0.0, float(spla_exact_block_setup_ms_budget)),
        spla_segment_block_graph_aggregate_enable=False,
        spla_dense_oracle_enable=bool(spla_dense_oracle_enable),
        spla_hard_schur_enable=False if legacy_optimistic else bool(spla_hard_schur_enable),
        spla_hard_schur_budget=max(0, int(spla_hard_schur_budget)),
        spla_hard_schur_min_parameters=max(0, int(spla_hard_schur_min_parameters)),
        spla_hard_schur_selector=str(spla_hard_schur_selector or "hybrid_trace_rhs"),
        spla_hard_schur_true_residual_every=max(0, int(spla_hard_schur_true_residual_every)),
        spla_hard_schur_validation_probes=max(0, int(spla_hard_schur_validation_probes)),
        spla_hard_schur_product_chunk_cols=max(1, int(spla_hard_schur_product_chunk_cols)),
        spla_hard_route_allow_generic_products=bool(spla_hard_route_allow_generic_products),
        spla_hard_route_allow_dense_oracle=bool(spla_hard_route_allow_dense_oracle),
        spla_hard_block_enable=False if legacy_optimistic else bool(spla_hard_block_enable),
        spla_hard_block_pilot_iters=max(0, int(spla_hard_block_pilot_iters)),
        spla_hard_block_hysteresis=max(0.0, float(spla_hard_block_hysteresis)),
        spla_hard_schur_base_pilot_enable=bool(spla_hard_schur_base_pilot_enable),
        spla_hard_schur_base_pilot_iters=max(0, int(spla_hard_schur_base_pilot_iters)),
        spla_hard_schur_solve_iter_slack=max(1.0, float(spla_hard_schur_solve_iter_slack)),
        spla_hard_schur_residual_safety_factor=max(1.0, float(spla_hard_schur_residual_safety_factor)),
        spla_hard_schur_condition_diagnostics_enable=bool(spla_hard_schur_condition_diagnostics_enable),
        spla_hard_schur_min_base_pcg_iters=max(0, int(spla_hard_schur_min_base_pcg_iters)),
        spla_hard_schur_cooldown_break_base_iters=max(0, int(spla_hard_schur_cooldown_break_base_iters)),
        spla_hard_schur_max_hard_fraction=max(0.0, float(spla_hard_schur_max_hard_fraction)),
        spla_hard_schur_min_complement_parameters=max(0, int(spla_hard_schur_min_complement_parameters)),
        spla_hard_schur_cost_model_enable=bool(spla_hard_schur_cost_model_enable),
        spla_hard_schur_cost_force=bool(spla_hard_schur_cost_force),
        spla_hard_schur_cost_base_iters=max(0, int(spla_hard_schur_cost_base_iters)),
        spla_hard_schur_cost_schur_iters=max(0, int(spla_hard_schur_cost_schur_iters)),
        spla_hard_schur_cost_assembly_ms=max(0.0, float(spla_hard_schur_cost_assembly_ms)),
        spla_hard_schur_cost_hysteresis=max(0.0, float(spla_hard_schur_cost_hysteresis)),
        spla_hard_schur_ritz_enable=bool(spla_hard_schur_ritz_enable),
        spla_hard_schur_ritz_rank_cap=max(0, int(spla_hard_schur_ritz_rank_cap)),
        spla_hard_schur_ritz_cost_gate_enable=bool(spla_hard_schur_ritz_cost_gate_enable),
        spla_hard_schur_ritz_min_predicted_schur_iters=max(
            0, int(spla_hard_schur_ritz_min_predicted_schur_iters)
        ),
        spla_hard_schur_ritz_max_setup_fraction=max(0.0, float(spla_hard_schur_ritz_max_setup_fraction)),
        spla_generic_ritz_fallback=bool(spla_generic_ritz_fallback),
        spla_generic_ritz_harmonic_enable=True,
        spla_generic_ritz_inverse_probe_cols=0,
        spla_generic_ritz_max_A_apps=max(0, int(spla_generic_ritz_max_a_apps)),
        spla_generic_ritz_setup_ms_budget=max(0.0, float(spla_generic_ritz_setup_ms_budget)),
        spla_recycle_enable=True if legacy_optimistic else bool(spla_recycle_enable),
        spla_u_source="ritz_curvature" if legacy_optimistic else "auto",
        spla_leverage_diagnostic_mode="off",
    )

    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [make_residual_factory(train_loader)],
        residual_module_factories_val=[make_residual_factory(val_loader)],
        cfg=cfg,
    )
    optimizer.spla_legacy_optimistic_low_rank = bool(legacy_optimistic)
    optimizer.state["spla_legacy_optimistic_low_rank"] = bool(legacy_optimistic)
    optimizer.state["benchmark_canonical_init"] = bool(canonical_init)
    optimizer.state["benchmark_canonical_init_ms"] = 0.0
    if bool(canonical_init):
        t0 = time.perf_counter()
        info = canonical_initialize_model(
            model,
            optimizer,
            dataloader=train_loader,
            device=device,
            segments=list(range(int(num_segments))),
            config=CANONICAL_INIT_CONFIG,
        )
        optimizer.state["benchmark_canonical_init_ms"] = 1000.0 * (time.perf_counter() - t0)
        metrics = info.get("_canonical_metrics", {}) if isinstance(info, dict) else {}
        if isinstance(metrics, dict):
            optimizer.state["benchmark_canonical_init_objective_post"] = float(
                metrics.get("objective_post", float("nan"))
            )
            optimizer.state["benchmark_canonical_init_delta_total"] = float(
                metrics.get("delta_total", float("nan"))
            )
    return optimizer


def strict_certified_spla_spec() -> StrategySpec:
    return StrategySpec(
        CASE_MATFREE_SPLA_STRICT,
        STRATEGY_MATFREE,
        True,
        STRICT_SPLA_POLICY,
        "Matfree (certified SPLA strict)",
        nystrom_enable=False,  # diagnostic lane: expose the strict routes
    )


def optimistic_inexact_spla_spec() -> StrategySpec:
    return StrategySpec(
        CASE_MATFREE_OPTIMISTIC_INEXACT,
        STRATEGY_MATFREE,
        True,
        OPTIMISTIC_INEXACT_SPLA_POLICY,
        "Matfree (optimistic inexact SPLA)",
        nystrom_enable=False,  # diagnostic lane: expose the optimistic routes
    )


def automatic_spla_spec() -> StrategySpec:
    return StrategySpec(
        CASE_MATFREE_SPLA_ON,
        STRATEGY_MATFREE,
        True,
        AUTOMATIC_SPLA_POLICY,
        "Matfree (automatic SPLA)",
        # The spectral (Nystrom) level is one of automatic SPLA's recipes
        # and pays off at every lambda, so it is not subject to the
        # lambda-gate that throttles the segment-native machinery.
        nystrom_enable=True,
    )


def certified_spla_spec(*, legacy_optimistic_low_rank: bool = False) -> StrategySpec:
    if bool(legacy_optimistic_low_rank):
        return StrategySpec(
            CASE_MATFREE_SPLA_ON,
            STRATEGY_MATFREE,
            True,
            "legacy_optimistic_low_rank",
            "Matfree (legacy optimistic LR)",
            nystrom_enable=False,  # diagnostic lane: expose the legacy routes
        )
    return automatic_spla_spec()


def strategy_specs(
    *,
    legacy_optimistic_low_rank: bool = False,
    diagnostic_split: bool = False,
) -> List[StrategySpec]:
    specs = [
        StrategySpec(STRATEGY_DIRECT, STRATEGY_DIRECT, False, "n/a", "Direct solve"),
    ]
    if bool(legacy_optimistic_low_rank):
        specs.append(certified_spla_spec(legacy_optimistic_low_rank=True))
    elif bool(diagnostic_split):
        specs.extend([strict_certified_spla_spec(), optimistic_inexact_spla_spec()])
    else:
        specs.append(automatic_spla_spec())
    specs.append(StrategySpec(CASE_MATFREE_SPLA_OFF, STRATEGY_MATFREE, False, "off",
                              "Matfree (Jacobi PCG)", nystrom_enable=False))
    return specs


def _state_float(state: Dict[str, object], key: str) -> float:
    value = state.get(key, float("nan"))
    try:
        return float(value)
    except Exception:
        return float("nan")


def _state_int_or_none(state: Dict[str, object], key: str) -> Optional[int]:
    value = state.get(key, None)
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _state_bool(state: Mapping[str, object], key: str) -> bool:
    value = state.get(key, False)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    try:
        return bool(value)
    except Exception:
        return False


def _positive_state_rank(state: Mapping[str, object], *keys: str) -> float:
    for key in keys:
        value = _finite_or_none(state.get(key, None))
        if value is not None and value > 0.0:
            return float(value)
    return 0.0


def certified_spla_label_contract(
    state: Mapping[str, object],
    *,
    spla_enabled: bool,
    route_label: str | None = None,
    route_certified: bool | None = None,
) -> Tuple[bool, str]:
    """Return whether a row may honestly claim theorem-backed certified SPLA."""

    if not bool(spla_enabled):
        return False, "not_spla_enabled"
    route = str(route_label if route_label is not None else state.get("spla_route_label", "") or "")
    if not route:
        return False, "missing_route_label"
    if route.startswith("dense_oracle_"):
        return False, f"dense_oracle_validation:{route}"
    certified = _state_bool(state, "spla_route_certified") if route_certified is None else bool(route_certified)
    if not certified:
        reason = str(state.get("spla_route_reason", state.get("spla_controller_skip_reason", "")) or "")
        return False, f"fallback_route:{route}" + (f":{reason}" if reason else "")
    spectral_status = str(state.get("spla_spectral_status", "") or "")
    route_status = str(state.get("spla_route_status", "") or "")
    solve_status = str(state.get("spla_solve_status", "") or "")
    linear_status = str(state.get("spla_linear_status", "") or "")
    final_certified = (
        _state_bool(state, "spla_final_residual_certified")
        or solve_status == "final_residual_certified"
        or linear_status == "residual_certified"
    )

    if route == "direct_factorization":
        if _state_bool(state, "spla_direct_factorization_used") and final_certified:
            return True, "certified_direct_full_residual"
        return False, "direct_factorization_without_full_residual_certificate"

    if route == "hard_block_pcg":
        full_relres = _finite_or_none(state.get("spla_hard_block_full_relres", None))
        if (
            _state_bool(state, "spla_hard_block_used")
            and _state_bool(state, "spla_hard_block_final_certified")
            and full_relres is not None
            and (not route_status or route_status in {"hard_block", "exact_hard_block"})
        ):
            return True, "certified_hard_block_full_residual"
        return False, "hard_block_route_without_full_residual"

    if route == "hard_schur_block_pcg" or route.startswith("hard_schur"):
        full_relres = _finite_or_none(state.get("spla_hard_schur_full_relres", None))
        if (
            _state_bool(state, "spla_hard_schur_used")
            and (full_relres is not None or final_certified)
            and (not route_status or route_status in {"hard_schur_exact_elimination", "exact_hard_schur_elimination"})
        ):
            return True, "certified_hard_schur_full_residual"
        return False, "hard_schur_route_without_full_residual"

    if route in CERTIFIED_BASE_ROUTE_LABELS:
        rho = _finite_or_none(state.get("spla_rho_lev", state.get("spla_certified_base_rho_lev", None)))
        if (
            spectral_status == "leverage_envelope_certified"
            or _state_bool(state, "spla_certificate_available")
            or _state_bool(state, "spla_certificate_aggregate_available")
            or rho is not None
        ):
            kind = str(state.get("spla_certificate_kind", "rho_lev") or "rho_lev")
            return True, f"certified_block_base:{kind}"
        return False, "certified_block_base_without_global_certificate"

    if route in CERTIFIED_COARSE_ROUTE_LABELS:
        interval_rank = _positive_state_rank(
            state,
            "spla_joint_projected_interval_certified_rank",
            "spla_projected_interval_certified_rank",
        )
        if interval_rank > 0.0:
            return True, "certified_coarse_interval_rank"
        if spectral_status == "represented_modes_certified":
            return True, "certified_coarse_represented_modes"
        admitted_rank = _positive_state_rank(
            state,
            "spla_joint_projected_admitted_rank",
            "spla_projected_admitted_rank",
            "admitted_rank",
        )
        if admitted_rank > 0.0:
            return True, "certified_coarse_admitted_rank"
        return False, "certified_coarse_route_without_admitted_modes"

    return False, f"unknown_certified_route:{route}"


def _finite_or_none(value: object) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


_PSUTIL_PROCESS = None


def _max_finite(values: Sequence[object]) -> float:
    finite = [v for value in values if (v := _finite_or_none(value)) is not None]
    return float(max(finite)) if finite else float("nan")


def _current_rss_mb() -> float:
    if psutil is None:
        return float("nan")
    global _PSUTIL_PROCESS
    try:
        if _PSUTIL_PROCESS is None:
            _PSUTIL_PROCESS = psutil.Process(os.getpid())
        return float(_PSUTIL_PROCESS.memory_info().rss) / (1024.0 ** 2)
    except Exception:
        return float("nan")


def _process_peak_rss_mb() -> float:
    try:
        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return float("nan")
    if sys.platform == "darwin":
        return raw / (1024.0 ** 2)
    return raw / 1024.0


def _sample_memory_mb() -> Tuple[float, float]:
    rss = _current_rss_mb()
    peak = _process_peak_rss_mb()
    if not math.isfinite(peak) and math.isfinite(rss):
        peak = rss
    return float(rss), float(peak)


def _format_rss_gib(value: object) -> str:
    mb = _finite_or_none(value)
    if mb is None:
        return "n/a"
    return f"{mb / 1024.0:.2f} GiB"


def _rank_for_display(row: Mapping[str, object], *keys: str, default: float = float("nan")) -> float:
    for key in keys:
        value = _finite_or_none(row.get(key, None))
        if value is not None:
            return float(value)
    return float(default)


def _text_for_display(row: Mapping[str, object], *keys: str, max_len: int = 96) -> str:
    for key in keys:
        value = row.get(key, "")
        if value is None:
            continue
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            continue
        if max_len > 0 and len(text) > max_len:
            return text[: max(0, max_len - 3)] + "..."
        return text
    return ""


def _markdown_cell(value: object) -> str:
    return str(value).replace("\n", " ").replace("|", r"\|")


def _markdown_code_cell(value: object) -> str:
    text = _markdown_cell(value)
    return f"`{text}`" if text else ""


def _optimistic_telemetry_suffix(row: Mapping[str, object], *, prefix: str = "") -> str:
    route_key = f"{prefix}last_spla_route_label"
    counts_key = f"{prefix}spla_route_counts"
    evidence = " ".join(
        text
        for text in (
            _text_for_display(row, route_key, max_len=256),
            _text_for_display(row, counts_key, max_len=512),
            _text_for_display(row, f"{prefix}last_spla_optimistic_decision", max_len=128),
            _text_for_display(row, f"{prefix}last_spla_optimistic_one_step_decision", max_len=128),
            _text_for_display(row, f"{prefix}last_spla_optimistic_watchdog_decision", max_len=128),
        )
        if text
    )
    opt_rank = _rank_for_display(
        row,
        f"{prefix}mean_spla_heuristic_proposal_retained_rank",
        f"{prefix}mean_spla_balancing_rank",
        f"{prefix}mean_spla_recycled_retained_rank",
    )
    opt_raw = _rank_for_display(
        row,
        f"{prefix}mean_spla_heuristic_proposal_union_raw_rank",
        f"{prefix}mean_spla_heuristic_proposal_hygiene_cols",
        f"{prefix}mean_spla_broad_ritz_candidate_rank",
        f"{prefix}mean_spla_recycle_candidate_cols",
    )
    opt_src = _text_for_display(
        row,
        f"{prefix}last_spla_heuristic_proposal_retained_rank_by_source",
        f"{prefix}last_spla_proposal_retained_rank_by_source",
        f"{prefix}last_spla_proposal_raw_cols_by_source",
        f"{prefix}last_spla_proposal_dropped_rank_by_source",
        max_len=96,
    )
    opt_dec = _text_for_display(row, f"{prefix}last_spla_optimistic_decision", max_len=48)
    opt_probe = _text_for_display(
        row,
        f"{prefix}last_spla_optimistic_one_step_decision",
        f"{prefix}last_spla_optimistic_watchdog_decision",
        max_len=48,
    )

    route_has_optimistic = "optimistic" in evidence.lower()
    has_optimistic_evidence = (
        route_has_optimistic
        or (math.isfinite(opt_rank) and opt_rank > 0.0)
        or (math.isfinite(opt_raw) and opt_raw > 0.0)
        or bool(opt_src)
        or bool(opt_dec)
        or bool(opt_probe)
    )
    if not has_optimistic_evidence:
        return ""

    parts: List[str] = []
    if math.isfinite(opt_rank) and (route_has_optimistic or opt_rank > 0.0):
        parts.append(f"opt_rank={opt_rank:.1f}")
    if math.isfinite(opt_raw) and (route_has_optimistic or opt_raw > 0.0):
        parts.append(f"opt_raw={opt_raw:.1f}")
    if opt_src:
        parts.append(f"opt_src={opt_src}")
    if opt_dec:
        parts.append(f"opt_dec={opt_dec}")
    if opt_probe and opt_probe != opt_dec:
        parts.append(f"opt_probe={opt_probe}")
    return " | " + " | ".join(parts) if parts else ""


def _timing_snapshot(state: Dict[str, object]) -> Dict[str, float]:
    keys = [
        "timing_accum_f_sq_ms_total",
        "timing_block_assembly_ms_total",
        "timing_lm_linear_step_ms_total",
        "lm_matfree_matvec_ms_total",
        "lm_matfree_matmat_ms_total",
        "lm_matfree_operator_ms_total",
        "spla_quality_rhs_ms_total",
        "spla_quality_probe_ms_total",
        "timing_spla_gauge_refresh_ms_total",
        "spla_ritz_setup_ms_total",
        "spla_base_precond_setup_ms_total",
        "spla_exact_block_setup_ms_observed_total",
        "spla_exact_block_setup_observed_count",
        "spla_collision_detection_ms_total",
        "spla_jz0_product_ms_total",
        "spla_full_AZ_product_ms_total",
        "spla_projected_certification_ms_total",
        "spla_coarse_factor_ms_total",
        "spla_precond_setup_ms_total",
        "spla_precond_apply_ms_total",
        "spla_base_precond_apply_ms_total",
        "spla_balancing_apply_ms_total",
        "spla_pilot_pcg_ms_total",
        "spla_pcg_ms_total",
        "spla_total_setup_ms_total",
        "spla_direct_factorization_ms_total",
        "spla_optimistic_one_step_ms_total",
        "spla_optimistic_race_ms_total",
        "spla_projected_salvage_ms_total",
        "spla_final_residual_ms_total",
        "spla_hard_schur_assembly_ms_total",
        "spla_hard_schur_undamped_assembly_ms_total",
        "spla_hard_schur_damping_refactor_ms_total",
        "spla_hard_schur_factor_ms_total",
        "spla_hard_block_pilot_ms_total",
        "spla_hard_block_pcg_ms_total",
        "spla_hard_schur_rhs_reduction_ms_total",
        "spla_hard_schur_ritz_setup_ms_total",
        "spla_hard_schur_complement_precond_setup_ms_total",
        "spla_hard_schur_matvec_ms_total",
        "spla_hard_schur_pcg_ms_total",
        "spla_hard_schur_reconstruction_ms_total",
        "spla_hard_schur_full_residual_ms_total",
    ]
    return {key: _state_float(state, key) for key in keys}


def _timing_delta(after: Dict[str, float], before: Dict[str, float], key: str) -> float:
    av = after.get(key, float("nan"))
    bv = before.get(key, float("nan"))
    if math.isfinite(av) and math.isfinite(bv):
        return av - bv
    return float("nan")


def _spla_base_setup_delta(
    after: Dict[str, float],
    before: Dict[str, float],
    state_after: Optional[Mapping[str, object]] = None,
) -> Tuple[float, float]:
    base_ms = _timing_delta(after, before, "spla_base_precond_setup_ms_total")
    exact_ms = _timing_delta(after, before, "spla_exact_block_setup_ms_observed_total")
    exact_count_delta = _timing_delta(after, before, "spla_exact_block_setup_observed_count")
    if state_after is not None and (not math.isfinite(exact_ms) or exact_ms <= 0.0):
        exact_path_reported = (
            math.isfinite(exact_count_delta)
            and exact_count_delta > 0.0
        ) or (
            _state_bool(state_after, "spla_segment_block_exact")
            and str(state_after.get("spla_diag_source", "") or "") == "segment_block"
        )
        if exact_path_reported:
            last_exact_ms = _state_float(state_after, "spla_exact_block_setup_ms_observed_last")
            if math.isfinite(last_exact_ms) and last_exact_ms >= 0.0:
                exact_ms = float(last_exact_ms)
    if math.isfinite(base_ms) and math.isfinite(exact_ms):
        return max(base_ms, exact_ms), exact_ms
    if math.isfinite(base_ms):
        return base_ms, exact_ms
    return exact_ms, exact_ms


def _csv_scalar(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return "|".join(f"{k}:{v}" for k, v in sorted(value.items(), key=lambda kv: str(kv[0])))
    if isinstance(value, (tuple, list)):
        return "|".join(str(v) for v in value)
    try:
        if torch.is_tensor(value):
            if value.numel() == 1:
                return float(value.detach().cpu().reshape(-1)[0])
            return "|".join(str(float(v)) for v in value.detach().cpu().reshape(-1).tolist())
    except Exception:
        pass
    return str(value)


def _spla_extra_step_telemetry(state: Dict[str, object]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for key in EXTRA_STEP_MEAN_FIELDS:
        out[key] = _state_float(state, key)
    for key in EXTRA_STEP_LAST_FIELDS:
        out[key] = _csv_scalar(state.get(key, ""))
    return out


def _residual_debt(relres: object, rtol: object) -> float:
    rel = _finite_or_none(relres)
    tol = _finite_or_none(rtol)
    if rel is None or tol is None or tol <= 0.0:
        return float("nan")
    return float(math.log10(max(1.0, float(rel) / max(float(tol), 1.0e-300))))


def _objective_verified_status_telemetry(
    state: Mapping[str, object],
    *,
    spla_enabled: bool,
    accepted_step: bool,
) -> Dict[str, object]:
    if not bool(spla_enabled):
        return {
            "spla_linear_status": "",
            "spla_step_status": "",
            "spla_residual_debt_requested": float("nan"),
            "spla_residual_debt_internal": float("nan"),
            "spla_objective_verified_inexact_step": False,
        }

    route = str(state.get("spla_route_label", "") or "")
    route_status = str(state.get("spla_route_status", "") or "")
    solve_status = str(state.get("spla_solve_status", "") or "")
    existing_linear_status = str(state.get("spla_linear_status", "") or "")
    existing_step_status = str(state.get("spla_step_status", "") or "")
    pass_requested = _state_bool(state, "spla_final_pass_requested_tolerance")
    pass_internal = _state_bool(state, "spla_final_pass_internal_tolerance")
    optimistic_route = bool(
        route.startswith("optimistic")
        or "optimistic" in route
        or "balancing" in route
        or route_status == "optimistic_balancing"
    )
    objective_verified_inexact = bool(
        optimistic_route
        and bool(accepted_step)
        and not bool(pass_requested)
        and not _state_bool(state, "spla_optimistic_require_internal_residual")
    )
    if pass_requested:
        linear_status = "residual_certified"
    elif existing_linear_status in {"forcing_satisfied", "inexact_unenforced", "residual_failed"}:
        linear_status = existing_linear_status
    elif objective_verified_inexact:
        linear_status = "inexact_unenforced"
    elif solve_status == "inexact_lm_forcing_accepted" and optimistic_route:
        linear_status = "forcing_satisfied" if pass_internal else "inexact_unenforced"
    elif pass_internal:
        linear_status = "forcing_satisfied"
    else:
        linear_status = "residual_failed"

    if existing_step_status in {
        "nonlinear_decrease_accepted",
        "sufficient_decrease_accepted",
        "line_search_accepted",
        "rejected",
    }:
        step_status = existing_step_status
    elif bool(accepted_step):
        step_status = "nonlinear_decrease_accepted"
    else:
        step_status = "rejected"

    return {
        "spla_linear_status": str(linear_status),
        "spla_step_status": str(step_status),
        "spla_residual_debt_requested": _residual_debt(
            state.get("spla_final_relative_residual_norm", float("nan")),
            state.get("spla_final_requested_rtol", float("nan")),
        ),
        "spla_residual_debt_internal": _residual_debt(
            state.get("spla_final_relative_residual_norm", float("nan")),
            state.get("spla_final_internal_rtol_eff", float("nan")),
        ),
        "spla_objective_verified_inexact_step": bool(objective_verified_inexact),
    }


def _case_sort_key(case: str) -> Tuple[int, str]:
    try:
        return CASE_ORDER.index(case), case
    except ValueError:
        return len(CASE_ORDER), case


def _loss_pair(step_result: object) -> Tuple[float, float]:
    if isinstance(step_result, (tuple, list)) and len(step_result) >= 1:
        loss = float(step_result[0])
        loss_val = float(step_result[1]) if len(step_result) > 1 and step_result[1] is not None else float("nan")
        return loss, loss_val
    return float(step_result), float("nan")


def _reached_target(loss: float, target_loss: Optional[float]) -> bool:
    return target_loss is not None and math.isfinite(loss) and loss <= float(target_loss)


def _apply_spla_lambda_gate(
    optimizer: nestynet.optimizer.Predictive_LM_Optimizer,
    spec: StrategySpec,
    lam_before: float,
    threshold: float,
) -> Tuple[bool, str]:
    if not _is_spla_on_case(spec.case):
        return bool(spec.spla_enable), "not_spla_on_case"
    if not bool(spec.spla_enable):
        optimizer.spla_enable = False
        return False, "case_disabled"
    if math.isinf(float(threshold)) and float(threshold) > 0.0:
        optimizer.spla_enable = True
        return True, "threshold_inf"
    if not math.isfinite(float(lam_before)):
        optimizer.spla_enable = False
        return False, "lambda_not_finite"
    enabled = bool(float(lam_before) <= float(threshold))
    optimizer.spla_enable = enabled
    return enabled, ("lambda_below_threshold" if enabled else "lambda_above_threshold")


def _run_optimizer_step(
    *,
    optimizer: nestynet.optimizer.Predictive_LM_Optimizer,
    device: torch.device,
    spec: StrategySpec,
    require_exact_spla_blocks: bool,
    spla_enable_below_lambda: float,
) -> Tuple[float, float, float, Dict[str, object]]:
    lam_before = _state_float(optimizer.state, "lam")
    spla_enable_effective, spla_lambda_gate_reason = _apply_spla_lambda_gate(
        optimizer,
        spec,
        lam_before,
        float(spla_enable_below_lambda),
    )
    naccept_before = _state_int_or_none(optimizer.state, "naccept")
    timing_before = _timing_snapshot(optimizer.state)
    rss_before_mb, rss_process_peak_before_mb = _sample_memory_mb()
    sync_if_needed(device)
    t0 = time.perf_counter()
    step_result = optimizer.step()
    sync_if_needed(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rss_after_mb, rss_process_peak_after_mb = _sample_memory_mb()
    timing_after = _timing_snapshot(optimizer.state)
    loss, loss_val = _loss_pair(step_result)
    state = optimizer.state
    spla_base_setup_ms, spla_exact_block_setup_ms = _spla_base_setup_delta(timing_after, timing_before, state)
    lam_after = _state_float(state, "lam")
    naccept_after = _state_int_or_none(state, "naccept")
    lam_change_factor = (
        float(lam_after / lam_before)
        if math.isfinite(lam_after) and math.isfinite(lam_before) and abs(lam_before) > 0.0
        else float("nan")
    )
    route_label_after = str(state.get("spla_route_label", ""))
    route_certified_after = bool(state.get("spla_route_certified", False))
    accepted_step = (
        bool(naccept_after is not None and naccept_before is not None and int(naccept_after) > int(naccept_before))
        if naccept_after is not None and naccept_before is not None
        else False
    )
    certified_label_ok, certified_label_reason = certified_spla_label_contract(
        state,
        spla_enabled=bool(_is_spla_on_case(spec.case) and spla_enable_effective),
        route_label=route_label_after,
        route_certified=route_certified_after,
    )
    direct_route_after = str(route_label_after) == "direct_factorization" or str(
        state.get("spla_branch", "") or ""
    ) in {"direct_factorization", "direct_nmax"}
    exact_products_required_this_step = bool(
        (route_certified_after and not bool(direct_route_after))
        or bool(state.get("spla_hard_schur_used", False))
        or bool(state.get("spla_hard_block_used", False))
        or (
            (
                str(state.get("spla_branch", "") or "").startswith("hard_schur")
                or str(state.get("spla_branch", "") or "").startswith("hard_block")
            )
            and "plain_pcg" not in str(state.get("spla_branch", "") or "")
        )
    )
    if (
        _is_spla_on_case(spec.case)
        and bool(spla_enable_effective)
        and bool(require_exact_spla_blocks)
        and bool(exact_products_required_this_step)
        and bool(state.get("spla_segment_block_exact", False)) is not True
    ):
        reason = state.get("spla_segment_block_inexact_reason", None)
        if reason is None:
            reason = state.get("spla_segment_block_unavailable_reason", "unknown")
        raise RuntimeError(f"certified SPLA exact segment-block assembly unavailable: {reason}")
    status_telemetry = _objective_verified_status_telemetry(
        state,
        spla_enabled=bool(_is_spla_on_case(spec.case) and spla_enable_effective),
        accepted_step=bool(accepted_step),
    )
    telemetry = {
        "lm_strategy_last": str(state.get("lm_strategy_last", "")),
        "lm_strategy_quality_ok": bool(state.get("lm_strategy_quality_ok", False)),
        "lm_strategy_relres": _state_float(state, "lm_strategy_relres_last"),
        "lambda_before": float(lam_before),
        "lambda_after": float(lam_after),
        "lambda_change_factor": float(lam_change_factor),
        "lambda_scheme": str(state.get("lambda_scheme", "")),
        "lam_over_medJ": _state_float(state, "lam_over_medJ"),
        "lam_over_medJ_src": str(state.get("lam_over_medJ_src", "")),
        "medJ_op": _state_float(state, "medJ_op"),
        "rss_before_mb": float(rss_before_mb),
        "rss_after_mb": float(rss_after_mb),
        "rss_delta_mb": (
            float(rss_after_mb - rss_before_mb)
            if math.isfinite(rss_after_mb) and math.isfinite(rss_before_mb)
            else float("nan")
        ),
        "rss_peak_sampled_mb": _max_finite((rss_before_mb, rss_after_mb)),
        "rss_process_peak_before_mb": float(rss_process_peak_before_mb),
        "rss_process_peak_after_mb": float(rss_process_peak_after_mb),
        "rss_process_peak_delta_mb": (
            max(0.0, float(rss_process_peak_after_mb - rss_process_peak_before_mb))
            if math.isfinite(rss_process_peak_after_mb) and math.isfinite(rss_process_peak_before_mb)
            else float("nan")
        ),
        "spla_enable_effective": bool(spla_enable_effective) if spec.lm_strategy == STRATEGY_MATFREE else False,
        "spla_lambda_gate_threshold": float(spla_enable_below_lambda) if _is_spla_on_case(spec.case) else float("nan"),
        "spla_lambda_gate_reason": spla_lambda_gate_reason if _is_spla_on_case(spec.case) else "",
        "accepted_step": bool(accepted_step),
        "pcg_iterations": _state_int_or_none(state, "lm_matfree_pcg_iterations_last")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "pcg_relres": _state_float(state, "pcg_relres"),
        "pcg_solver": str((state.get("pcg_info") or {}).get("solver", "")),
        "matfree_hvp_count": _state_int_or_none(state, "lm_matfree_hvp_count_last")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "matfree_matvec_calls": _state_int_or_none(state, "lm_matfree_matvec_calls_last")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "matfree_matmat_calls": _state_int_or_none(state, "lm_matfree_matmat_calls_last")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "matfree_matmat_columns": _state_int_or_none(state, "lm_matfree_matmat_columns_last")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "matfree_matvec_ms": _timing_delta(timing_after, timing_before, "lm_matfree_matvec_ms_total")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0.0,
        "matfree_matmat_ms": _timing_delta(timing_after, timing_before, "lm_matfree_matmat_ms_total")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0.0,
        "matfree_operator_ms": _timing_delta(timing_after, timing_before, "lm_matfree_operator_ms_total")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0.0,
        "spla_quality_rhs_ms": _timing_delta(timing_after, timing_before, "spla_quality_rhs_ms_total"),
        "spla_quality_probe_ms": _timing_delta(timing_after, timing_before, "spla_quality_probe_ms_total"),
        "spla_gauge_refresh_ms": _timing_delta(timing_after, timing_before, "timing_spla_gauge_refresh_ms_total"),
        "spla_gauge_refresh_skipped": bool(state.get("spla_gauge_refresh_last_skipped", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_gauge_refresh_skip_reason": str(state.get("spla_gauge_refresh_last_skip_reason", ""))
        if spec.lm_strategy == STRATEGY_MATFREE
        else "",
        "spla_ritz_setup_ms": _timing_delta(timing_after, timing_before, "spla_ritz_setup_ms_total"),
        "spla_base_precond_setup_ms": float(spla_base_setup_ms),
        "spla_exact_block_setup_ms": float(spla_exact_block_setup_ms),
        "spla_collision_detection_ms": _timing_delta(timing_after, timing_before, "spla_collision_detection_ms_total"),
        "spla_jz0_product_ms": _timing_delta(timing_after, timing_before, "spla_jz0_product_ms_total"),
        "spla_full_AZ_product_ms": _timing_delta(timing_after, timing_before, "spla_full_AZ_product_ms_total"),
        "spla_projected_certification_ms": _timing_delta(timing_after, timing_before, "spla_projected_certification_ms_total"),
        "spla_coarse_factor_ms": _timing_delta(timing_after, timing_before, "spla_coarse_factor_ms_total"),
        "spla_precond_setup_ms": _timing_delta(timing_after, timing_before, "spla_precond_setup_ms_total"),
        "spla_precond_apply_ms": _timing_delta(timing_after, timing_before, "spla_precond_apply_ms_total"),
        "spla_base_precond_apply_ms": _timing_delta(timing_after, timing_before, "spla_base_precond_apply_ms_total"),
        "spla_balancing_apply_ms": _timing_delta(timing_after, timing_before, "spla_balancing_apply_ms_total"),
        "spla_pilot_pcg_ms": _timing_delta(timing_after, timing_before, "spla_pilot_pcg_ms_total"),
        "spla_pcg_ms": _timing_delta(timing_after, timing_before, "spla_pcg_ms_total"),
        "spla_total_setup_ms": _timing_delta(timing_after, timing_before, "spla_total_setup_ms_total"),
        "spla_direct_factorization_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_direct_factorization_ms_total",
        ),
        "spla_optimistic_one_step_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_optimistic_one_step_ms_total",
        ),
        "spla_optimistic_race_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_optimistic_race_ms_total",
        ),
        "spla_optimistic_watchdog_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_optimistic_watchdog_ms_total",
        ),
        "spla_projected_salvage_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_projected_salvage_ms_total",
        ),
        "spla_final_residual_ms": _timing_delta(timing_after, timing_before, "spla_final_residual_ms_total"),
        "spla_hard_schur_assembly_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_assembly_ms_total"),
        "spla_hard_schur_undamped_assembly_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_undamped_assembly_ms_total"),
        "spla_hard_schur_damping_refactor_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_damping_refactor_ms_total"),
        "spla_hard_schur_factor_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_factor_ms_total"),
        "spla_hard_block_pilot_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_hard_block_pilot_ms_total",
        ),
        "spla_hard_block_pcg_ms": _timing_delta(
            timing_after,
            timing_before,
            "spla_hard_block_pcg_ms_total",
        ),
        "spla_hard_schur_rhs_reduction_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_rhs_reduction_ms_total"),
        "spla_hard_schur_ritz_setup_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_ritz_setup_ms_total"),
        "spla_hard_schur_complement_precond_setup_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_complement_precond_setup_ms_total"),
        "spla_hard_schur_matvec_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_matvec_ms_total"),
        "spla_hard_schur_pcg_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_pcg_ms_total"),
        "spla_hard_schur_reconstruction_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_reconstruction_ms_total"),
        "spla_hard_schur_full_residual_ms": _timing_delta(timing_after, timing_before, "spla_hard_schur_full_residual_ms_total"),
        "spla_final_relres_exact": _state_float(state, "spla_final_relres_exact"),
        "spla_mode_effective": str(state.get("spla_mode_effective", "")) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_branch": str(state.get("spla_branch", "")) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_route_label": str(state.get("spla_route_label", "")) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_route_certified": bool(state.get("spla_route_certified", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_route_reason": str(state.get("spla_route_reason", "")) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_certified_label_ok": bool(certified_label_ok) if spec.lm_strategy == STRATEGY_MATFREE else False,
        "spla_certified_label_reason": str(certified_label_reason) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_product_context_source": str(state.get("spla_product_context_source", ""))
        if spec.lm_strategy == STRATEGY_MATFREE
        else "",
        "spla_product_context_dense_oracle": bool(state.get("spla_product_context_dense_oracle", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_product_context_row_count": _state_int_or_none(state, "spla_product_context_row_count")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_certified_controller_used": bool(state.get("spla_certified_controller_used", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_segment_block_exact": bool(state.get("spla_segment_block_exact", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_segment_block_inexact_reason": (
            "" if state.get("spla_segment_block_inexact_reason", None) is None
            else str(state.get("spla_segment_block_inexact_reason", ""))
        ) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_base": str(state.get("spla_base", "")) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_diag_source": str(state.get("spla_diag_source", "")) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_segment_blocks": _state_int_or_none(state, "spla_segment_blocks")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_segment_block_size": _state_int_or_none(state, "spla_segment_block_size")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_balancing_used": bool(state.get("spla_balancing_used", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_balancing_rank": _state_int_or_none(state, "spla_balancing_rank")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_balancing_condition": _state_float(state, "spla_balancing_condition")
        if spec.lm_strategy == STRATEGY_MATFREE
        else float("nan"),
        "spla_balancing_fallback": (
            "" if state.get("spla_balancing_fallback", None) is None
            else str(state.get("spla_balancing_fallback", ""))
        ) if spec.lm_strategy == STRATEGY_MATFREE else "",
        "spla_collision_candidate_rank": _state_int_or_none(state, "spla_collision_candidate_rank")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_collision_cluster_count": _state_int_or_none(state, "spla_collision_cluster_count")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_collision_opposed_count": _state_int_or_none(state, "spla_collision_opposed_count")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_projected_admitted_rank": _state_int_or_none(state, "spla_projected_admitted_rank")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_projected_residual_max": _state_float(state, "spla_projected_residual_max")
        if spec.lm_strategy == STRATEGY_MATFREE
        else float("nan"),
        "spla_joint_projected_selected_rank": _state_int_or_none(state, "spla_joint_projected_selected_rank")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_joint_projected_residual_max": _state_float(state, "spla_joint_projected_residual_max")
        if spec.lm_strategy == STRATEGY_MATFREE
        else float("nan"),
        "spla_ritz_fallback_attempted": bool(state.get("spla_ritz_fallback_attempted", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_ritz_fallback_admitted_rank": _state_int_or_none(state, "spla_ritz_fallback_admitted_rank")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_ritz_fallback_A_apps": _state_int_or_none(state, "spla_ritz_fallback_A_apps")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_ritz_fallback_budget_hit": bool(state.get("spla_ritz_fallback_budget_hit", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_recycle_used": bool(state.get("spla_recycle_used", False))
        if spec.lm_strategy == STRATEGY_MATFREE
        else False,
        "spla_recycle_candidate_cols": _state_int_or_none(state, "spla_recycle_candidate_cols")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_recycle_stored_rank": _state_int_or_none(state, "spla_recycle_stored_rank")
        if spec.lm_strategy == STRATEGY_MATFREE
        else 0,
        "spla_recycle_sources": "|".join(str(x) for x in state.get("spla_recycle_sources", ()) or ())
        if spec.lm_strategy == STRATEGY_MATFREE
        else "",
        "direct_method": str(state.get("lm_direct_method_last", "")),
        "timing_accum_f_sq_ms": _timing_delta(timing_after, timing_before, "timing_accum_f_sq_ms_total"),
        "timing_block_assembly_ms": _timing_delta(timing_after, timing_before, "timing_block_assembly_ms_total"),
        "timing_lm_linear_step_ms": _timing_delta(timing_after, timing_before, "timing_lm_linear_step_ms_total"),
    }
    if spec.lm_strategy == STRATEGY_MATFREE:
        telemetry.update(_spla_extra_step_telemetry(state))
        telemetry.update(status_telemetry)
    return loss, loss_val, dt_ms, telemetry


def _mean_finite(rows: Sequence[Dict[str, object]], key: str) -> float:
    vals = [v for row in rows if (v := _finite_or_none(row.get(key, None))) is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _format_value_counts(rows: Sequence[Mapping[str, object]], key: str) -> str:
    counts: Dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, "") or "")
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    return "|".join(f"{name}:{counts[name]}" for name in sorted(counts))


def _merge_count_strings(values: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    for raw in values:
        for item in str(raw or "").split("|"):
            if not item:
                continue
            name, sep, value = item.rpartition(":")
            if not sep or not name:
                continue
            try:
                counts[name] = counts.get(name, 0) + int(value)
            except Exception:
                continue
    return "|".join(f"{name}:{counts[name]}" for name in sorted(counts))


def _first_spla_step_row(step_rows: Sequence[Dict[str, object]], *, spla_case: bool) -> Optional[Dict[str, object]]:
    if not bool(spla_case):
        return None
    for row in step_rows:
        if bool(row.get("spla_enable_effective", False)):
            return dict(row)
    return None


def _first_step_num(row: Optional[Mapping[str, object]], key: str) -> float:
    if row is None:
        return float("nan")
    value = _finite_or_none(row.get(key, None))
    return float(value) if value is not None else float("nan")


def _first_step_text(row: Optional[Mapping[str, object]], key: str) -> str:
    if row is None:
        return ""
    return str(_csv_scalar(row.get(key, "")) or "")


def _add_first_spla_run_telemetry(
    run_row: Dict[str, object],
    step_rows: Sequence[Dict[str, object]],
    *,
    spla_case: bool,
) -> None:
    first = _first_spla_step_row(step_rows, spla_case=bool(spla_case))
    run_row.update(
        {
            "first_spla_step_index": _first_step_num(first, "step_index"),
            "first_spla_step_time_ms": _first_step_num(first, "step_time_ms"),
            "first_spla_total_setup_ms": _first_step_num(first, "spla_total_setup_ms"),
            "first_spla_hard_schur_used": _first_step_num(first, "spla_hard_schur_used"),
            "first_spla_hard_schur_hard_parameters": _first_step_num(first, "spla_hard_schur_hard_parameters"),
            "first_spla_hard_schur_sidecar_rank": _first_step_num(first, "spla_hard_schur_sidecar_rank"),
            "first_spla_hard_schur_ritz_rank": _first_step_num(first, "spla_hard_schur_ritz_rank"),
            "first_spla_hard_schur_collision_admitted_rank": _first_step_num(
                first,
                "spla_hard_schur_collision_admitted_rank",
            ),
            "first_spla_hard_schur_cache_hits": _first_step_num(first, "spla_hard_schur_cache_hits"),
            "first_spla_hard_schur_cache_misses": _first_step_num(first, "spla_hard_schur_cache_misses"),
            "first_spla_hard_schur_principal_assembly_count": _first_step_num(
                first,
                "spla_hard_schur_principal_assembly_count",
            ),
            "first_spla_hard_schur_principal_reuse_count": _first_step_num(
                first,
                "spla_hard_schur_principal_reuse_count",
            ),
            "first_spla_hard_schur_damping_refactor_count": _first_step_num(
                first,
                "spla_hard_schur_damping_refactor_count",
            ),
            "first_spla_hard_schur_full_A_apps": _first_step_num(first, "spla_hard_schur_full_A_apps"),
            "first_spla_hard_schur_schur_matvecs": _first_step_num(first, "spla_hard_schur_schur_matvecs"),
            "first_spla_hard_schur_iterations": _first_step_num(first, "spla_hard_schur_iterations"),
            "first_spla_hard_schur_full_relres": _first_step_num(first, "spla_hard_schur_full_relres"),
            "first_spla_hard_schur_assembly_ms": _first_step_num(first, "spla_hard_schur_assembly_ms"),
            "first_spla_hard_schur_undamped_assembly_ms": _first_step_num(
                first,
                "spla_hard_schur_undamped_assembly_ms",
            ),
            "first_spla_hard_schur_damping_refactor_ms": _first_step_num(
                first,
                "spla_hard_schur_damping_refactor_ms",
            ),
            "first_spla_hard_schur_factor_ms": _first_step_num(first, "spla_hard_schur_factor_ms"),
            "first_spla_hard_schur_pcg_ms": _first_step_num(first, "spla_hard_schur_pcg_ms"),
            "first_spla_hard_schur_full_residual_ms": _first_step_num(
                first,
                "spla_hard_schur_full_residual_ms",
            ),
            "first_spla_hard_schur_cost_model_build": _first_step_num(
                first,
                "spla_hard_schur_cost_model_build",
            ),
            "first_spla_route_label": _first_step_text(first, "spla_route_label"),
            "first_spla_route_reason": _first_step_text(first, "spla_route_reason"),
            "first_spla_controller_skip_reason": _first_step_text(first, "spla_controller_skip_reason"),
            "first_spla_hard_schur_fallback_reason": _first_step_text(first, "spla_hard_schur_fallback_reason"),
            "first_spla_hard_schur_cost_model_reason": _first_step_text(
                first,
                "spla_hard_schur_cost_model_reason",
            ),
            "first_spla_hard_schur_cache_status": _first_step_text(first, "spla_hard_schur_cache_status"),
        }
    )


def _run_case_once(
    *,
    spec: StrategySpec,
    target_loss: Optional[float],
    fixed_steps: Optional[int],
    max_steps: int,
    warmup_steps: int,
    num_segments: int,
    repeat: int,
    run_seed: int,
    nx: int,
    ny: int,
    seg_width: int,
    model_scale: float,
    canonical_init: bool,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    enable_linalg_checks: bool,
    require_exact_spla_blocks: bool,
    spla_enable_below_lambda: float,
    spla_generic_ritz_fallback: bool,
    spla_recycle_enable: bool,
    spla_coarse_rank_cap: int,
    spla_global_candidate_rank_cap: int,
    spla_collision_radius: float,
    spla_collision_proposal_enable: bool,
    spla_collision_proposal_topk: int,
    spla_collision_proposal_budget: int,
    spla_collision_proposal_exact_nmax: int,
    spla_collision_proposal_projection_count: int,
    spla_collision_proposal_projection_window: int,
    spla_collision_proposal_radius_guard: float,
    spla_no_candidate_cooldown: int,
    spla_exact_block_max_parameters: int,
    spla_exact_block_setup_ms_budget: float,
    spla_native_exact_products_enable: bool,
    spla_dense_oracle_enable: bool,
    spla_unified_controller_enable: bool,
    spla_direct_factorization_enable: bool,
    spla_direct_nmax: int,
    spla_base_pilot_enable: bool,
    spla_base_pilot_iters: int,
    spla_optimistic_enable: bool,
    spla_optimistic_proposal_recycle_enable: bool,
    spla_optimistic_bootstrap_steps: int,
    spla_optimistic_one_step_enable: bool,
    spla_optimistic_race_enable: bool,
    spla_optimistic_race_iters: int,
    spla_optimistic_hysteresis: float,
    spla_optimistic_on_lease: int,
    spla_optimistic_off_cooldown: int,
    spla_optimistic_off_cooldown_max: int,
    spla_optimistic_cooldown_break_base_iters: int,
    spla_optimistic_watchdog_enable: bool,
    spla_optimistic_watchdog_iters: int,
    spla_optimistic_watchdog_slack: float,
    spla_optimistic_actual_iter_slack: float,
    spla_optimistic_legacy_budget_enable: bool,
    spla_optimistic_inexact_forcing_enable: bool,
    spla_optimistic_inexact_rtol: float,
    spla_optimistic_require_internal_residual: bool,
    spla_projected_salvage_enable: bool,
    spla_projected_salvage_rank_cap: int,
    spla_projected_salvage_min_rel_decrease: float,
    spla_generic_ritz_max_a_apps: int,
    spla_generic_ritz_setup_ms_budget: float,
    spla_hard_schur_enable: bool,
    spla_hard_schur_budget: int,
    spla_hard_schur_min_parameters: int,
    spla_hard_schur_selector: str,
    spla_hard_schur_true_residual_every: int,
    spla_hard_schur_validation_probes: int,
    spla_hard_schur_product_chunk_cols: int,
    spla_hard_route_allow_generic_products: bool,
    spla_hard_route_allow_dense_oracle: bool,
    spla_hard_block_enable: bool,
    spla_hard_block_pilot_iters: int,
    spla_hard_block_hysteresis: float,
    spla_hard_schur_base_pilot_enable: bool,
    spla_hard_schur_base_pilot_iters: int,
    spla_hard_schur_solve_iter_slack: float,
    spla_hard_schur_residual_safety_factor: float,
    spla_hard_schur_condition_diagnostics_enable: bool,
    spla_hard_schur_min_base_pcg_iters: int,
    spla_hard_schur_cooldown_break_base_iters: int,
    spla_hard_schur_max_hard_fraction: float,
    spla_hard_schur_min_complement_parameters: int,
    spla_hard_schur_cost_model_enable: bool,
    spla_hard_schur_cost_force: bool,
    spla_hard_schur_cost_base_iters: int,
    spla_hard_schur_cost_schur_iters: int,
    spla_hard_schur_cost_assembly_ms: float,
    spla_hard_schur_cost_hysteresis: float,
    spla_hard_schur_ritz_enable: bool,
    spla_hard_schur_ritz_rank_cap: int,
    spla_hard_schur_ritz_cost_gate_enable: bool,
    spla_hard_schur_ritz_min_predicted_schur_iters: int,
    spla_hard_schur_ritz_max_setup_fraction: float,
    spla_legacy_optimistic_low_rank: bool,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    torch.manual_seed(run_seed)
    np.random.seed(run_seed % (2**32 - 1))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(run_seed)

    spla_on_case = _is_spla_on_case(spec.case)
    strict_spla_case = _is_strict_spla_case(spec.case)
    automatic_spla_case = _is_automatic_spla_case(spec.case)
    optimistic_inexact_case = _is_optimistic_inexact_spla_case(spec.case)
    strict_route_enabled = bool(strict_spla_case or automatic_spla_case)
    optimistic_route_enabled = bool(optimistic_inexact_case or automatic_spla_case)
    hard_route_enabled = bool(strict_spla_case or automatic_spla_case)
    rss_run_start_mb, rss_process_peak_run_start_mb = _sample_memory_mb()

    optimizer = build_optimizer(
        strategy=spec.lm_strategy,
        spla=spec.spla_enable,
        nystrom=getattr(spec, "nystrom_enable", None),
        canonical_init=canonical_init,
        enable_linalg_checks=enable_linalg_checks,
        num_segments=int(num_segments),
        nx=nx,
        ny=ny,
        seg_width=seg_width,
        model_scale=model_scale,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        spla_generic_ritz_fallback=bool(spla_generic_ritz_fallback and strict_route_enabled),
        spla_recycle_enable=bool(spla_recycle_enable and strict_route_enabled),
        spla_coarse_rank_cap=int(spla_coarse_rank_cap),
        spla_global_candidate_rank_cap=int(spla_global_candidate_rank_cap),
        spla_collision_radius=float(spla_collision_radius),
        spla_collision_proposal_enable=bool(spla_collision_proposal_enable),
        spla_collision_proposal_topk=int(spla_collision_proposal_topk),
        spla_collision_proposal_budget=int(spla_collision_proposal_budget),
        spla_collision_proposal_exact_nmax=int(spla_collision_proposal_exact_nmax),
        spla_collision_proposal_projection_count=int(spla_collision_proposal_projection_count),
        spla_collision_proposal_projection_window=int(spla_collision_proposal_projection_window),
        spla_collision_proposal_radius_guard=float(spla_collision_proposal_radius_guard),
        spla_no_candidate_cooldown=int(spla_no_candidate_cooldown),
        spla_exact_block_max_parameters=int(spla_exact_block_max_parameters),
        spla_exact_block_setup_ms_budget=float(spla_exact_block_setup_ms_budget),
        spla_native_exact_products_enable=bool(spla_native_exact_products_enable),
        spla_dense_oracle_enable=bool(spla_dense_oracle_enable),
        spla_unified_controller_enable=bool(spla_unified_controller_enable),
        spla_direct_factorization_enable=bool(spla_direct_factorization_enable and strict_route_enabled),
        spla_direct_nmax=int(spla_direct_nmax),
        spla_base_pilot_enable=bool(spla_base_pilot_enable and spla_on_case),
        spla_base_pilot_iters=int(spla_base_pilot_iters),
        spla_optimistic_enable=bool(spla_optimistic_enable and optimistic_route_enabled),
        spla_optimistic_proposal_recycle_enable=bool(
            spla_optimistic_proposal_recycle_enable and optimistic_route_enabled
        ),
        spla_optimistic_bootstrap_steps=int(spla_optimistic_bootstrap_steps),
        spla_optimistic_one_step_enable=bool(spla_optimistic_one_step_enable and optimistic_route_enabled),
        spla_optimistic_race_enable=bool(spla_optimistic_race_enable and optimistic_route_enabled),
        spla_optimistic_race_iters=int(spla_optimistic_race_iters),
        spla_optimistic_hysteresis=float(spla_optimistic_hysteresis),
        spla_optimistic_on_lease=int(spla_optimistic_on_lease),
        spla_optimistic_off_cooldown=int(spla_optimistic_off_cooldown),
        spla_optimistic_off_cooldown_max=int(spla_optimistic_off_cooldown_max),
        spla_optimistic_cooldown_break_base_iters=int(spla_optimistic_cooldown_break_base_iters),
        spla_optimistic_watchdog_enable=bool(spla_optimistic_watchdog_enable and optimistic_route_enabled),
        spla_optimistic_watchdog_iters=int(spla_optimistic_watchdog_iters),
        spla_optimistic_watchdog_slack=float(spla_optimistic_watchdog_slack),
        spla_optimistic_actual_iter_slack=float(spla_optimistic_actual_iter_slack),
        spla_optimistic_legacy_budget_enable=bool(spla_optimistic_legacy_budget_enable and optimistic_route_enabled),
        spla_optimistic_inexact_forcing_enable=bool(
            spla_optimistic_inexact_forcing_enable and optimistic_route_enabled
        ),
        spla_optimistic_inexact_rtol=float(spla_optimistic_inexact_rtol),
        spla_optimistic_require_internal_residual=bool(
            spla_optimistic_require_internal_residual and optimistic_route_enabled
        ),
        spla_projected_salvage_enable=bool(spla_projected_salvage_enable and optimistic_route_enabled),
        spla_projected_salvage_rank_cap=int(spla_projected_salvage_rank_cap),
        spla_projected_salvage_min_rel_decrease=float(spla_projected_salvage_min_rel_decrease),
        spla_generic_ritz_max_a_apps=int(spla_generic_ritz_max_a_apps),
        spla_generic_ritz_setup_ms_budget=float(spla_generic_ritz_setup_ms_budget),
        spla_hard_schur_enable=bool(spla_hard_schur_enable and hard_route_enabled),
        spla_hard_schur_budget=int(spla_hard_schur_budget),
        spla_hard_schur_min_parameters=int(spla_hard_schur_min_parameters),
        spla_hard_schur_selector=str(spla_hard_schur_selector),
        spla_hard_schur_true_residual_every=int(spla_hard_schur_true_residual_every),
        spla_hard_schur_validation_probes=int(spla_hard_schur_validation_probes),
        spla_hard_schur_product_chunk_cols=int(spla_hard_schur_product_chunk_cols),
        spla_hard_route_allow_generic_products=bool(spla_hard_route_allow_generic_products),
        spla_hard_route_allow_dense_oracle=bool(spla_hard_route_allow_dense_oracle),
        spla_hard_block_enable=bool(spla_hard_block_enable and hard_route_enabled),
        spla_hard_block_pilot_iters=int(spla_hard_block_pilot_iters),
        spla_hard_block_hysteresis=float(spla_hard_block_hysteresis),
        spla_hard_schur_base_pilot_enable=bool(spla_hard_schur_base_pilot_enable),
        spla_hard_schur_base_pilot_iters=int(spla_hard_schur_base_pilot_iters),
        spla_hard_schur_solve_iter_slack=float(spla_hard_schur_solve_iter_slack),
        spla_hard_schur_residual_safety_factor=float(spla_hard_schur_residual_safety_factor),
        spla_hard_schur_condition_diagnostics_enable=bool(spla_hard_schur_condition_diagnostics_enable),
        spla_hard_schur_min_base_pcg_iters=int(spla_hard_schur_min_base_pcg_iters),
        spla_hard_schur_cooldown_break_base_iters=int(spla_hard_schur_cooldown_break_base_iters),
        spla_hard_schur_max_hard_fraction=float(spla_hard_schur_max_hard_fraction),
        spla_hard_schur_min_complement_parameters=int(spla_hard_schur_min_complement_parameters),
        spla_hard_schur_cost_model_enable=bool(spla_hard_schur_cost_model_enable),
        spla_hard_schur_cost_force=bool(spla_hard_schur_cost_force),
        spla_hard_schur_cost_base_iters=int(spla_hard_schur_cost_base_iters),
        spla_hard_schur_cost_schur_iters=int(spla_hard_schur_cost_schur_iters),
        spla_hard_schur_cost_assembly_ms=float(spla_hard_schur_cost_assembly_ms),
        spla_hard_schur_cost_hysteresis=float(spla_hard_schur_cost_hysteresis),
        spla_hard_schur_ritz_enable=bool(spla_hard_schur_ritz_enable and hard_route_enabled),
        spla_hard_schur_ritz_rank_cap=int(spla_hard_schur_ritz_rank_cap),
        spla_hard_schur_ritz_cost_gate_enable=bool(spla_hard_schur_ritz_cost_gate_enable),
        spla_hard_schur_ritz_min_predicted_schur_iters=int(spla_hard_schur_ritz_min_predicted_schur_iters),
        spla_hard_schur_ritz_max_setup_fraction=float(spla_hard_schur_ritz_max_setup_fraction),
        spla_legacy_optimistic_low_rank=bool(
            spla_legacy_optimistic_low_rank and str(spec.case) == CASE_MATFREE_SPLA_ON
        ),
    )

    parameter_count = int(getattr(optimizer, "total_parameters", -1))
    canonical_init_ms = float(optimizer.state.get("benchmark_canonical_init_ms", 0.0) or 0.0)
    canonical_init_objective_post = float(
        optimizer.state.get("benchmark_canonical_init_objective_post", float("nan"))
    )
    canonical_init_delta_total = float(
        optimizer.state.get("benchmark_canonical_init_delta_total", float("nan"))
    )
    rss_after_setup_mb, rss_process_peak_after_setup_mb = _sample_memory_mb()
    warmup_loss = float("nan")
    warmup_loss_val = float("nan")
    try:
        for _ in range(max(0, int(warmup_steps))):
            warmup_loss, warmup_loss_val, _dt_ms, _telemetry = _run_optimizer_step(
                optimizer=optimizer,
                device=device,
                spec=spec,
                require_exact_spla_blocks=bool(require_exact_spla_blocks),
                spla_enable_below_lambda=float(spla_enable_below_lambda),
            )
            if optimizer.state.get("halt", False):
                break

        target_reached_by_warmup = fixed_steps is None and _reached_target(warmup_loss, target_loss)
        step_rows: List[Dict[str, object]] = []
        elapsed_ms = 0.0
        final_loss = warmup_loss
        final_loss_val = warmup_loss_val
        reached_target = bool(target_reached_by_warmup)
        steps_done = 0

        if fixed_steps is not None:
            step_budget = max(1, int(fixed_steps))
        elif reached_target:
            step_budget = 0
        else:
            step_budget = max(1, int(max_steps))

        for step_idx in range(step_budget):
            loss, loss_val, dt_ms, telemetry = _run_optimizer_step(
                optimizer=optimizer,
                device=device,
                spec=spec,
                require_exact_spla_blocks=bool(require_exact_spla_blocks),
                spla_enable_below_lambda=float(spla_enable_below_lambda),
            )
            elapsed_ms += float(dt_ms)
            steps_done += 1
            final_loss = float(loss)
            final_loss_val = float(loss_val)
            reached_now = _reached_target(final_loss, target_loss)
            reached_target = reached_target or reached_now

            step_row = {
                "num_segments": int(num_segments),
                "parameter_count": int(parameter_count),
                "repeat": int(repeat),
                "strategy": spec.case,
                "lm_strategy": spec.lm_strategy,
                "label": spec.label,
                "spla_policy": spec.spla_policy,
                "canonical_init": bool(canonical_init),
                "canonical_init_ms": float(canonical_init_ms),
                "step_index": int(step_idx + 1),
                "elapsed_ms": float(elapsed_ms),
                "step_time_ms": float(dt_ms),
                "loss": float(final_loss),
                "loss_val": float(final_loss_val),
                "target_loss": "" if target_loss is None else float(target_loss),
                "reached_target": bool(reached_target),
            }
            step_row.update(telemetry)
            step_rows.append(step_row)

            if optimizer.state.get("halt", False):
                break
            if fixed_steps is None and reached_target:
                break

        if fixed_steps is not None:
            reached_target = True
            target_loss_out = float(final_loss)
            time_to_target_ms = float(elapsed_ms)
        else:
            target_loss_out = float(target_loss) if target_loss is not None else float("nan")
            time_to_target_ms = 0.0 if target_reached_by_warmup else (float(elapsed_ms) if reached_target else float("nan"))

        spla_enabled_step_rows = [row for row in step_rows if bool(row.get("spla_enable_effective", False))]
        spla_gated_off_step_rows = [
            row
            for row in step_rows
            if _is_spla_on_case(spec.case) and not bool(row.get("spla_enable_effective", False))
        ]
        rss_run_end_mb, rss_process_peak_run_end_mb = _sample_memory_mb()
        run_rss_values = [
            rss_run_start_mb,
            rss_after_setup_mb,
            rss_run_end_mb,
            *(row.get("rss_before_mb", float("nan")) for row in step_rows),
            *(row.get("rss_after_mb", float("nan")) for row in step_rows),
            *(row.get("rss_peak_sampled_mb", float("nan")) for row in step_rows),
        ]
        rss_peak_sampled_mb = _max_finite(run_rss_values)
        rss_peak_delta_mb = (
            float(rss_peak_sampled_mb - rss_run_start_mb)
            if math.isfinite(rss_peak_sampled_mb) and math.isfinite(rss_run_start_mb)
            else float("nan")
        )
        process_peak_rss_mb = _max_finite(
            [
                rss_process_peak_run_start_mb,
                rss_process_peak_after_setup_mb,
                rss_process_peak_run_end_mb,
                *(row.get("rss_process_peak_after_mb", float("nan")) for row in step_rows),
            ]
        )
        process_peak_delta_mb = (
            max(0.0, float(process_peak_rss_mb - rss_process_peak_run_start_mb))
            if math.isfinite(process_peak_rss_mb) and math.isfinite(rss_process_peak_run_start_mb)
            else float("nan")
        )
        run_row = {
            "num_segments": int(num_segments),
            "parameter_count": int(parameter_count),
            "repeat": int(repeat),
            "strategy": spec.case,
            "lm_strategy": spec.lm_strategy,
            "label": spec.label,
            "spla_policy": spec.spla_policy,
            "canonical_init": bool(canonical_init),
            "canonical_init_ms": float(canonical_init_ms),
            "canonical_init_objective_post": float(canonical_init_objective_post),
            "canonical_init_delta_total": float(canonical_init_delta_total),
            "reached_target": bool(reached_target),
            "target_loss": float(target_loss_out),
            "final_loss": float(final_loss),
            "final_loss_val": float(final_loss_val),
            "warmup_loss": float(warmup_loss),
            "time_to_target_ms": float(time_to_target_ms),
            "elapsed_ms": float(elapsed_ms),
            "steps_done": int(steps_done),
            "step_budget": int(step_budget),
            "target_reached_by_warmup": bool(target_reached_by_warmup),
            "mean_step_ms": float(elapsed_ms / steps_done) if steps_done > 0 else 0.0,
            "rss_start_mb": float(rss_run_start_mb),
            "rss_after_setup_mb": float(rss_after_setup_mb),
            "rss_end_mb": float(rss_run_end_mb),
            "rss_peak_sampled_mb": float(rss_peak_sampled_mb),
            "rss_peak_delta_mb": float(rss_peak_delta_mb),
            "rss_process_peak_start_mb": float(rss_process_peak_run_start_mb),
            "rss_process_peak_after_setup_mb": float(rss_process_peak_after_setup_mb),
            "rss_process_peak_end_mb": float(rss_process_peak_run_end_mb),
            "rss_process_peak_mb": float(process_peak_rss_mb),
            "rss_process_peak_delta_mb": float(process_peak_delta_mb),
            "mean_step_rss_delta_mb": _mean_finite(step_rows, "rss_delta_mb"),
            "max_step_rss_peak_sampled_mb": _max_finite(row.get("rss_peak_sampled_mb", float("nan")) for row in step_rows),
            "lambda_initial": (
                float(step_rows[0].get("lambda_before", float("nan"))) if step_rows else _state_float(optimizer.state, "lam")
            ),
            "lambda_final": (
                float(step_rows[-1].get("lambda_after", float("nan"))) if step_rows else _state_float(optimizer.state, "lam")
            ),
            "lambda_min": min(
                [v for row in step_rows for key in ("lambda_before", "lambda_after") if (v := _finite_or_none(row.get(key, None))) is not None],
                default=float("nan"),
            ),
            "lambda_max": max(
                [v for row in step_rows for key in ("lambda_before", "lambda_after") if (v := _finite_or_none(row.get(key, None))) is not None],
                default=float("nan"),
            ),
            "mean_lambda_after": _mean_finite(step_rows, "lambda_after"),
            "mean_lam_over_medJ": _mean_finite(step_rows, "lam_over_medJ"),
            "last_lam_over_medJ": float(step_rows[-1].get("lam_over_medJ", float("nan"))) if step_rows else float("nan"),
            "last_lam_over_medJ_src": str(step_rows[-1].get("lam_over_medJ_src", "")) if step_rows else "",
            "last_lambda_scheme": str(step_rows[-1].get("lambda_scheme", "")) if step_rows else str(optimizer.state.get("lambda_scheme", "")),
            "accepted_steps": int(sum(1 for row in step_rows if bool(row.get("accepted_step", False)))),
            "spla_lambda_gate_threshold": float(spla_enable_below_lambda) if _is_spla_on_case(spec.case) else float("nan"),
            "spla_enabled_steps": int(sum(1 for row in step_rows if bool(row.get("spla_enable_effective", False)))),
            "spla_gated_off_steps": int(
                sum(
                    1
                    for row in step_rows
                    if _is_spla_on_case(spec.case) and not bool(row.get("spla_enable_effective", False))
                )
            ),
            "spla_enabled_elapsed_ms": float(
                sum(
                    v
                    for row in spla_enabled_step_rows
                    if (v := _finite_or_none(row.get("step_time_ms", None))) is not None
                )
            ),
            "spla_gated_off_elapsed_ms": float(
                sum(
                    v
                    for row in spla_gated_off_step_rows
                    if (v := _finite_or_none(row.get("step_time_ms", None))) is not None
                )
            ),
            "mean_step_ms_spla_enabled": _mean_finite(spla_enabled_step_rows, "step_time_ms"),
            "mean_step_ms_spla_gated_off": _mean_finite(spla_gated_off_step_rows, "step_time_ms"),
            "spla_route_counts": _format_value_counts(step_rows, "spla_route_label")
            if _is_spla_on_case(spec.case)
            else "",
            "last_spla_lambda_gate_reason": str(step_rows[-1].get("spla_lambda_gate_reason", "")) if step_rows else "",
            "mean_pcg_iterations": _mean_finite(step_rows, "pcg_iterations"),
            "mean_matfree_hvp_count": _mean_finite(step_rows, "matfree_hvp_count"),
            "mean_matfree_operator_ms": _mean_finite(step_rows, "matfree_operator_ms"),
            "mean_spla_quality_rhs_ms": _mean_finite(step_rows, "spla_quality_rhs_ms"),
            "mean_spla_quality_probe_ms": _mean_finite(step_rows, "spla_quality_probe_ms"),
            "mean_spla_gauge_refresh_ms": _mean_finite(step_rows, "spla_gauge_refresh_ms"),
            "last_spla_gauge_refresh_skip_reason": str(step_rows[-1].get("spla_gauge_refresh_skip_reason", "")) if step_rows else "",
            "mean_spla_ritz_setup_ms": _mean_finite(step_rows, "spla_ritz_setup_ms"),
            "mean_spla_base_precond_setup_ms": _mean_finite(step_rows, "spla_base_precond_setup_ms"),
            "mean_spla_exact_block_setup_ms": _mean_finite(step_rows, "spla_exact_block_setup_ms"),
            "mean_spla_collision_detection_ms": _mean_finite(step_rows, "spla_collision_detection_ms"),
            "mean_spla_jz0_product_ms": _mean_finite(step_rows, "spla_jz0_product_ms"),
            "mean_spla_full_AZ_product_ms": _mean_finite(step_rows, "spla_full_AZ_product_ms"),
            "mean_spla_projected_certification_ms": _mean_finite(step_rows, "spla_projected_certification_ms"),
            "mean_spla_coarse_factor_ms": _mean_finite(step_rows, "spla_coarse_factor_ms"),
            "mean_spla_precond_setup_ms": _mean_finite(step_rows, "spla_precond_setup_ms"),
            "mean_spla_precond_apply_ms": _mean_finite(step_rows, "spla_precond_apply_ms"),
            "mean_spla_base_precond_apply_ms": _mean_finite(step_rows, "spla_base_precond_apply_ms"),
            "mean_spla_balancing_apply_ms": _mean_finite(step_rows, "spla_balancing_apply_ms"),
            "mean_spla_pilot_pcg_ms": _mean_finite(step_rows, "spla_pilot_pcg_ms"),
            "mean_spla_pcg_ms": _mean_finite(step_rows, "spla_pcg_ms"),
            "mean_spla_total_setup_ms": _mean_finite(step_rows, "spla_total_setup_ms"),
            "mean_spla_projected_salvage_ms": _mean_finite(step_rows, "spla_projected_salvage_ms"),
            "mean_spla_hard_schur_assembly_ms": _mean_finite(step_rows, "spla_hard_schur_assembly_ms"),
            "mean_spla_hard_schur_undamped_assembly_ms": _mean_finite(step_rows, "spla_hard_schur_undamped_assembly_ms"),
            "mean_spla_hard_schur_damping_refactor_ms": _mean_finite(step_rows, "spla_hard_schur_damping_refactor_ms"),
            "mean_spla_hard_schur_factor_ms": _mean_finite(step_rows, "spla_hard_schur_factor_ms"),
            "mean_spla_hard_schur_rhs_reduction_ms": _mean_finite(step_rows, "spla_hard_schur_rhs_reduction_ms"),
            "mean_spla_hard_schur_ritz_setup_ms": _mean_finite(step_rows, "spla_hard_schur_ritz_setup_ms"),
            "mean_spla_hard_schur_complement_precond_setup_ms": _mean_finite(step_rows, "spla_hard_schur_complement_precond_setup_ms"),
            "mean_spla_hard_schur_matvec_ms": _mean_finite(step_rows, "spla_hard_schur_matvec_ms"),
            "mean_spla_hard_schur_pcg_ms": _mean_finite(step_rows, "spla_hard_schur_pcg_ms"),
            "mean_spla_hard_schur_reconstruction_ms": _mean_finite(step_rows, "spla_hard_schur_reconstruction_ms"),
            "mean_spla_hard_schur_full_residual_ms": _mean_finite(step_rows, "spla_hard_schur_full_residual_ms"),
            "last_spla_base": str(step_rows[-1].get("spla_base", "")) if step_rows else "",
            "last_spla_diag_source": str(step_rows[-1].get("spla_diag_source", "")) if step_rows else "",
            "mean_spla_segment_blocks": _mean_finite(step_rows, "spla_segment_blocks"),
            "mean_spla_segment_block_size": _mean_finite(step_rows, "spla_segment_block_size"),
            "mean_spla_balancing_used": _mean_finite(step_rows, "spla_balancing_used"),
            "mean_spla_balancing_rank": _mean_finite(step_rows, "spla_balancing_rank"),
            "mean_spla_balancing_condition": _mean_finite(step_rows, "spla_balancing_condition"),
            "last_spla_balancing_fallback": str(step_rows[-1].get("spla_balancing_fallback", "")) if step_rows else "",
            "last_spla_mode_effective": str(step_rows[-1].get("spla_mode_effective", "")) if step_rows else "",
            "last_spla_branch": str(step_rows[-1].get("spla_branch", "")) if step_rows else "",
            "last_spla_route_label": str(step_rows[-1].get("spla_route_label", "")) if step_rows else "",
            "mean_spla_route_certified": _mean_finite(step_rows, "spla_route_certified"),
            "last_spla_route_reason": str(step_rows[-1].get("spla_route_reason", "")) if step_rows else "",
            "mean_spla_certified_label_ok": _mean_finite(step_rows, "spla_certified_label_ok"),
            "last_spla_certified_label_reason": str(step_rows[-1].get("spla_certified_label_reason", "")) if step_rows else "",
            "last_spla_product_context_source": str(step_rows[-1].get("spla_product_context_source", "")) if step_rows else "",
            "mean_spla_product_context_dense_oracle": _mean_finite(step_rows, "spla_product_context_dense_oracle"),
            "mean_spla_product_context_row_count": _mean_finite(step_rows, "spla_product_context_row_count"),
            "mean_spla_certified_controller_used": _mean_finite(step_rows, "spla_certified_controller_used"),
            "mean_spla_segment_block_exact": _mean_finite(step_rows, "spla_segment_block_exact"),
            "last_spla_segment_block_inexact_reason": str(step_rows[-1].get("spla_segment_block_inexact_reason", "")) if step_rows else "",
            "mean_spla_collision_candidate_rank": _mean_finite(step_rows, "spla_collision_candidate_rank"),
            "mean_spla_collision_cluster_count": _mean_finite(step_rows, "spla_collision_cluster_count"),
            "mean_spla_collision_opposed_count": _mean_finite(step_rows, "spla_collision_opposed_count"),
            "mean_spla_projected_admitted_rank": _mean_finite(step_rows, "spla_projected_admitted_rank"),
            "mean_spla_projected_residual_max": _mean_finite(step_rows, "spla_projected_residual_max"),
            "mean_spla_joint_projected_selected_rank": _mean_finite(step_rows, "spla_joint_projected_selected_rank"),
            "mean_spla_joint_projected_residual_max": _mean_finite(step_rows, "spla_joint_projected_residual_max"),
            "mean_spla_ritz_fallback_attempted": _mean_finite(step_rows, "spla_ritz_fallback_attempted"),
            "mean_spla_ritz_fallback_admitted_rank": _mean_finite(step_rows, "spla_ritz_fallback_admitted_rank"),
            "mean_spla_ritz_fallback_A_apps": _mean_finite(step_rows, "spla_ritz_fallback_A_apps"),
            "mean_spla_ritz_fallback_budget_hit": _mean_finite(step_rows, "spla_ritz_fallback_budget_hit"),
            "mean_spla_recycle_used": _mean_finite(step_rows, "spla_recycle_used"),
            "mean_spla_recycle_candidate_cols": _mean_finite(step_rows, "spla_recycle_candidate_cols"),
            "mean_spla_recycle_stored_rank": _mean_finite(step_rows, "spla_recycle_stored_rank"),
            "last_spla_recycle_sources": str(step_rows[-1].get("spla_recycle_sources", "")) if step_rows else "",
        }
        for key in EXTRA_STEP_MEAN_FIELDS:
            run_row[f"mean_{key}"] = _mean_finite(step_rows, key)
        for key in EXTRA_STEP_LAST_FIELDS:
            run_row[f"last_{key}"] = _csv_scalar(step_rows[-1].get(key, "")) if step_rows else ""
        _add_first_spla_run_telemetry(
            run_row,
            step_rows,
            spla_case=_is_spla_on_case(spec.case),
        )
        return run_row, step_rows
    finally:
        del optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _run_case_with_retries(
    *,
    spec: StrategySpec,
    max_retries: int,
    **kwargs,
) -> Tuple[Optional[Dict[str, object]], List[Dict[str, object]], Optional[Exception]]:
    final_exc: Optional[Exception] = None
    for attempt in range(max(0, int(max_retries)) + 1):
        try:
            run_row, step_rows = _run_case_once(spec=spec, **kwargs)
            return run_row, step_rows, None
        except Exception as exc:
            final_exc = exc
            if attempt < max_retries:
                print(
                    f"     retrying ({attempt + 1}/{max_retries}) after "
                    f"{exc.__class__.__name__}: {exc}"
                )
    return None, [], final_exc


def summarize_records(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, int, str, str], List[Dict[str, object]]] = {}
    for row in records:
        key = (
            int(row["num_segments"]),
            int(row["parameter_count"]),
            str(row["strategy"]),
            str(row["label"]),
        )
        grouped.setdefault(key, []).append(dict(row))

    summary: List[Dict[str, object]] = []
    for (num_segments, parameter_count, strategy, label), rows in sorted(
        grouped.items(), key=lambda x: (x[0][0], _case_sort_key(x[0][2]))
    ):
        reached_rows = [row for row in rows if bool(row.get("reached_target", False))]
        target_times = [
            v for row in reached_rows if (v := _finite_or_none(row.get("time_to_target_ms", None))) is not None
        ]
        elapsed_vals = [v for row in rows if (v := _finite_or_none(row.get("elapsed_ms", None))) is not None]
        steps_vals = [v for row in rows if (v := _finite_or_none(row.get("steps_done", None))) is not None]
        canonical_vals = sorted({str(bool(row.get("canonical_init", False))) for row in rows})
        canonical_init_ms_vals = [v for row in rows if (v := _finite_or_none(row.get("canonical_init_ms", None))) is not None]
        canonical_objective_vals = [
            v for row in rows if (v := _finite_or_none(row.get("canonical_init_objective_post", None))) is not None
        ]
        canonical_delta_vals = [
            v for row in rows if (v := _finite_or_none(row.get("canonical_init_delta_total", None))) is not None
        ]
        target_losses = [v for row in rows if (v := _finite_or_none(row.get("target_loss", None))) is not None]
        final_losses = [v for row in rows if (v := _finite_or_none(row.get("final_loss", None))) is not None]
        lambda_initial_vals = [v for row in rows if (v := _finite_or_none(row.get("lambda_initial", None))) is not None]
        lambda_final_vals = [v for row in rows if (v := _finite_or_none(row.get("lambda_final", None))) is not None]
        lambda_min_vals = [v for row in rows if (v := _finite_or_none(row.get("lambda_min", None))) is not None]
        lambda_max_vals = [v for row in rows if (v := _finite_or_none(row.get("lambda_max", None))) is not None]
        lambda_after_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_lambda_after", None))) is not None]
        lam_over_medJ_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_lam_over_medJ", None))) is not None]
        last_lam_over_medJ_vals = [v for row in rows if (v := _finite_or_none(row.get("last_lam_over_medJ", None))) is not None]
        lam_over_medJ_src_vals = sorted({str(row.get("last_lam_over_medJ_src", "")) for row in rows if str(row.get("last_lam_over_medJ_src", ""))})
        lambda_scheme_vals = sorted({str(row.get("last_lambda_scheme", "")) for row in rows if str(row.get("last_lambda_scheme", ""))})
        accepted_step_vals = [v for row in rows if (v := _finite_or_none(row.get("accepted_steps", None))) is not None]
        spla_gate_threshold_vals = [v for row in rows if (v := _finite_or_none(row.get("spla_lambda_gate_threshold", None))) is not None]
        spla_enabled_step_vals = [v for row in rows if (v := _finite_or_none(row.get("spla_enabled_steps", None))) is not None]
        spla_gated_off_step_vals = [v for row in rows if (v := _finite_or_none(row.get("spla_gated_off_steps", None))) is not None]
        spla_enabled_elapsed_vals = [v for row in rows if (v := _finite_or_none(row.get("spla_enabled_elapsed_ms", None))) is not None]
        spla_gated_off_elapsed_vals = [v for row in rows if (v := _finite_or_none(row.get("spla_gated_off_elapsed_ms", None))) is not None]
        spla_enabled_mean_step_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_step_ms_spla_enabled", None))) is not None]
        spla_gated_off_mean_step_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_step_ms_spla_gated_off", None))) is not None]
        spla_gate_reason_vals = sorted({str(row.get("last_spla_lambda_gate_reason", "")) for row in rows if str(row.get("last_spla_lambda_gate_reason", ""))})
        pcg_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_pcg_iterations", None))) is not None]
        hvp_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_matfree_hvp_count", None))) is not None]
        matfree_operator_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_matfree_operator_ms", None))) is not None]
        spla_quality_rhs_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_quality_rhs_ms", None))) is not None]
        spla_quality_probe_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_quality_probe_ms", None))) is not None]
        spla_gauge_refresh_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_gauge_refresh_ms", None))) is not None]
        spla_gauge_refresh_reason_vals = sorted({str(row.get("last_spla_gauge_refresh_skip_reason", "")) for row in rows if str(row.get("last_spla_gauge_refresh_skip_reason", ""))})
        spla_ritz_setup_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_ritz_setup_ms", None))) is not None]
        spla_base_setup_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_base_precond_setup_ms", None))) is not None]
        spla_exact_block_setup_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_exact_block_setup_ms", None))) is not None]
        spla_collision_detection_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_collision_detection_ms", None))) is not None]
        spla_jz0_product_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_jz0_product_ms", None))) is not None]
        spla_full_AZ_product_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_full_AZ_product_ms", None))) is not None]
        spla_projected_certification_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_projected_certification_ms", None))) is not None]
        spla_coarse_factor_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_coarse_factor_ms", None))) is not None]
        spla_precond_setup_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_precond_setup_ms", None))) is not None]
        spla_precond_apply_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_precond_apply_ms", None))) is not None]
        spla_base_precond_apply_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_base_precond_apply_ms", None))) is not None]
        spla_balancing_apply_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_balancing_apply_ms", None))) is not None]
        spla_pilot_pcg_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_pilot_pcg_ms", None))) is not None]
        spla_pcg_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_pcg_ms", None))) is not None]
        spla_total_setup_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_total_setup_ms", None))) is not None]
        spla_projected_salvage_vals = [
            v for row in rows if (v := _finite_or_none(row.get("mean_spla_projected_salvage_ms", None))) is not None
        ]
        spla_base_vals = sorted({str(row.get("last_spla_base", "")) for row in rows if str(row.get("last_spla_base", ""))})
        spla_diag_vals = sorted({str(row.get("last_spla_diag_source", "")) for row in rows if str(row.get("last_spla_diag_source", ""))})
        spla_segment_blocks_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_segment_blocks", None))) is not None]
        spla_segment_block_size_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_segment_block_size", None))) is not None]
        spla_balancing_used_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_balancing_used", None))) is not None]
        spla_balancing_rank_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_balancing_rank", None))) is not None]
        spla_balancing_condition_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_balancing_condition", None))) is not None]
        spla_balancing_fallback_vals = sorted({
            str(row.get("last_spla_balancing_fallback", ""))
            for row in rows
            if str(row.get("last_spla_balancing_fallback", ""))
        })
        spla_mode_vals = sorted({str(row.get("last_spla_mode_effective", "")) for row in rows if str(row.get("last_spla_mode_effective", ""))})
        spla_branch_vals = sorted({str(row.get("last_spla_branch", "")) for row in rows if str(row.get("last_spla_branch", ""))})
        spla_route_vals = sorted({str(row.get("last_spla_route_label", "")) for row in rows if str(row.get("last_spla_route_label", ""))})
        spla_route_count_vals = [str(row.get("spla_route_counts", "") or "") for row in rows if str(row.get("spla_route_counts", "") or "")]
        spla_route_certified_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_route_certified", None))) is not None]
        spla_route_reason_vals = sorted({str(row.get("last_spla_route_reason", "")) for row in rows if str(row.get("last_spla_route_reason", ""))})
        spla_certified_label_ok_vals = [
            v for row in rows if (v := _finite_or_none(row.get("mean_spla_certified_label_ok", None))) is not None
        ]
        spla_certified_label_reason_vals = sorted({
            str(row.get("last_spla_certified_label_reason", ""))
            for row in rows
            if str(row.get("last_spla_certified_label_reason", ""))
        })
        spla_product_context_source_vals = sorted({
            str(row.get("last_spla_product_context_source", ""))
            for row in rows
            if str(row.get("last_spla_product_context_source", ""))
        })
        spla_product_context_dense_oracle_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_product_context_dense_oracle", None))) is not None]
        spla_product_context_row_count_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_product_context_row_count", None))) is not None]
        spla_certified_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_certified_controller_used", None))) is not None]
        spla_exact_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_segment_block_exact", None))) is not None]
        spla_inexact_reason_vals = sorted({
            str(row.get("last_spla_segment_block_inexact_reason", ""))
            for row in rows
            if str(row.get("last_spla_segment_block_inexact_reason", ""))
        })
        spla_collision_candidate_rank_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_collision_candidate_rank", None))) is not None]
        spla_collision_cluster_count_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_collision_cluster_count", None))) is not None]
        spla_collision_opposed_count_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_collision_opposed_count", None))) is not None]
        spla_projected_admitted_rank_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_projected_admitted_rank", None))) is not None]
        spla_projected_residual_max_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_projected_residual_max", None))) is not None]
        spla_joint_selected_rank_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_joint_projected_selected_rank", None))) is not None]
        spla_joint_residual_max_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_joint_projected_residual_max", None))) is not None]
        spla_ritz_attempted_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_ritz_fallback_attempted", None))) is not None]
        spla_ritz_admitted_rank_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_ritz_fallback_admitted_rank", None))) is not None]
        spla_ritz_A_apps_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_ritz_fallback_A_apps", None))) is not None]
        spla_ritz_budget_hit_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_ritz_fallback_budget_hit", None))) is not None]
        spla_recycle_used_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_recycle_used", None))) is not None]
        spla_recycle_candidate_cols_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_recycle_candidate_cols", None))) is not None]
        spla_recycle_stored_rank_vals = [v for row in rows if (v := _finite_or_none(row.get("mean_spla_recycle_stored_rank", None))) is not None]
        spla_recycle_source_vals = sorted({
            str(row.get("last_spla_recycle_sources", ""))
            for row in rows
            if str(row.get("last_spla_recycle_sources", ""))
        })
        rss_start_vals = [v for row in rows if (v := _finite_or_none(row.get("rss_start_mb", None))) is not None]
        rss_after_setup_vals = [
            v for row in rows if (v := _finite_or_none(row.get("rss_after_setup_mb", None))) is not None
        ]
        rss_end_vals = [v for row in rows if (v := _finite_or_none(row.get("rss_end_mb", None))) is not None]
        rss_peak_vals = [
            v for row in rows if (v := _finite_or_none(row.get("rss_peak_sampled_mb", None))) is not None
        ]
        rss_peak_delta_vals = [
            v for row in rows if (v := _finite_or_none(row.get("rss_peak_delta_mb", None))) is not None
        ]
        rss_process_peak_vals = [
            v for row in rows if (v := _finite_or_none(row.get("rss_process_peak_mb", None))) is not None
        ]
        rss_process_peak_delta_vals = [
            v for row in rows if (v := _finite_or_none(row.get("rss_process_peak_delta_mb", None))) is not None
        ]
        step_rss_delta_vals = [
            v for row in rows if (v := _finite_or_none(row.get("mean_step_rss_delta_mb", None))) is not None
        ]

        arr = np.asarray(target_times, dtype=np.float64)
        summary.append(
            {
                "num_segments": int(num_segments),
                "parameter_count": int(parameter_count),
                "strategy": strategy,
                "label": label,
                "mean_time_to_target_ms": float(np.mean(arr)) if arr.size else float("nan"),
                "std_time_to_target_ms": float(np.std(arr)) if arr.size else float("nan"),
                "median_time_to_target_ms": float(np.median(arr)) if arr.size else float("nan"),
                "min_time_to_target_ms": float(np.min(arr)) if arr.size else float("nan"),
                "max_time_to_target_ms": float(np.max(arr)) if arr.size else float("nan"),
                "n_samples": int(len(rows)),
                "n_reached": int(len(target_times)),
                "success_rate": float(len(target_times) / max(1, len(rows))),
                "canonical_init": ";".join(canonical_vals),
                "mean_canonical_init_ms": float(np.mean(canonical_init_ms_vals)) if canonical_init_ms_vals else float("nan"),
                "mean_canonical_init_objective_post": float(np.mean(canonical_objective_vals)) if canonical_objective_vals else float("nan"),
                "mean_canonical_init_delta_total": float(np.mean(canonical_delta_vals)) if canonical_delta_vals else float("nan"),
                "mean_elapsed_ms": float(np.mean(elapsed_vals)) if elapsed_vals else float("nan"),
                "mean_steps_done": float(np.mean(steps_vals)) if steps_vals else float("nan"),
                "mean_rss_start_mb": float(np.mean(rss_start_vals)) if rss_start_vals else float("nan"),
                "mean_rss_after_setup_mb": float(np.mean(rss_after_setup_vals)) if rss_after_setup_vals else float("nan"),
                "mean_rss_end_mb": float(np.mean(rss_end_vals)) if rss_end_vals else float("nan"),
                "mean_rss_peak_sampled_mb": float(np.mean(rss_peak_vals)) if rss_peak_vals else float("nan"),
                "max_rss_peak_sampled_mb": float(np.max(rss_peak_vals)) if rss_peak_vals else float("nan"),
                "mean_rss_peak_delta_mb": float(np.mean(rss_peak_delta_vals)) if rss_peak_delta_vals else float("nan"),
                "max_rss_peak_delta_mb": float(np.max(rss_peak_delta_vals)) if rss_peak_delta_vals else float("nan"),
                "max_rss_process_peak_mb": float(np.max(rss_process_peak_vals)) if rss_process_peak_vals else float("nan"),
                "max_rss_process_peak_delta_mb": float(np.max(rss_process_peak_delta_vals))
                if rss_process_peak_delta_vals
                else float("nan"),
                "mean_step_rss_delta_mb": float(np.mean(step_rss_delta_vals)) if step_rss_delta_vals else float("nan"),
                "mean_target_loss": float(np.mean(target_losses)) if target_losses else float("nan"),
                "mean_final_loss": float(np.mean(final_losses)) if final_losses else float("nan"),
                "mean_lambda_initial": float(np.mean(lambda_initial_vals)) if lambda_initial_vals else float("nan"),
                "mean_lambda_final": float(np.mean(lambda_final_vals)) if lambda_final_vals else float("nan"),
                "min_lambda": float(np.min(lambda_min_vals)) if lambda_min_vals else float("nan"),
                "max_lambda": float(np.max(lambda_max_vals)) if lambda_max_vals else float("nan"),
                "mean_lambda_after": float(np.mean(lambda_after_vals)) if lambda_after_vals else float("nan"),
                "mean_lam_over_medJ": float(np.mean(lam_over_medJ_vals)) if lam_over_medJ_vals else float("nan"),
                "mean_last_lam_over_medJ": float(np.mean(last_lam_over_medJ_vals)) if last_lam_over_medJ_vals else float("nan"),
                "last_lam_over_medJ_src": ";".join(lam_over_medJ_src_vals),
                "last_lambda_scheme": ";".join(lambda_scheme_vals),
                "mean_accepted_steps": float(np.mean(accepted_step_vals)) if accepted_step_vals else float("nan"),
                "mean_spla_lambda_gate_threshold": float(np.mean(spla_gate_threshold_vals)) if spla_gate_threshold_vals else float("nan"),
                "mean_spla_enabled_steps": float(np.mean(spla_enabled_step_vals)) if spla_enabled_step_vals else float("nan"),
                "mean_spla_gated_off_steps": float(np.mean(spla_gated_off_step_vals)) if spla_gated_off_step_vals else float("nan"),
                "mean_spla_enabled_elapsed_ms": float(np.mean(spla_enabled_elapsed_vals)) if spla_enabled_elapsed_vals else float("nan"),
                "mean_spla_gated_off_elapsed_ms": float(np.mean(spla_gated_off_elapsed_vals)) if spla_gated_off_elapsed_vals else float("nan"),
                "mean_step_ms_spla_enabled": float(np.mean(spla_enabled_mean_step_vals)) if spla_enabled_mean_step_vals else float("nan"),
                "mean_step_ms_spla_gated_off": float(np.mean(spla_gated_off_mean_step_vals)) if spla_gated_off_mean_step_vals else float("nan"),
                "last_spla_lambda_gate_reason": ";".join(spla_gate_reason_vals),
                "mean_pcg_iterations": float(np.mean(pcg_vals)) if pcg_vals else float("nan"),
                "mean_matfree_hvp_count": float(np.mean(hvp_vals)) if hvp_vals else float("nan"),
                "mean_matfree_operator_ms": float(np.mean(matfree_operator_vals)) if matfree_operator_vals else float("nan"),
                "mean_spla_quality_rhs_ms": float(np.mean(spla_quality_rhs_vals)) if spla_quality_rhs_vals else float("nan"),
                "mean_spla_quality_probe_ms": float(np.mean(spla_quality_probe_vals)) if spla_quality_probe_vals else float("nan"),
                "mean_spla_gauge_refresh_ms": float(np.mean(spla_gauge_refresh_vals)) if spla_gauge_refresh_vals else float("nan"),
                "last_spla_gauge_refresh_skip_reason": ";".join(spla_gauge_refresh_reason_vals),
                "mean_spla_ritz_setup_ms": float(np.mean(spla_ritz_setup_vals)) if spla_ritz_setup_vals else float("nan"),
                "mean_spla_base_precond_setup_ms": float(np.mean(spla_base_setup_vals)) if spla_base_setup_vals else float("nan"),
                "mean_spla_exact_block_setup_ms": float(np.mean(spla_exact_block_setup_vals)) if spla_exact_block_setup_vals else float("nan"),
                "mean_spla_collision_detection_ms": float(np.mean(spla_collision_detection_vals)) if spla_collision_detection_vals else float("nan"),
                "mean_spla_jz0_product_ms": float(np.mean(spla_jz0_product_vals)) if spla_jz0_product_vals else float("nan"),
                "mean_spla_full_AZ_product_ms": float(np.mean(spla_full_AZ_product_vals)) if spla_full_AZ_product_vals else float("nan"),
                "mean_spla_projected_certification_ms": float(np.mean(spla_projected_certification_vals)) if spla_projected_certification_vals else float("nan"),
                "mean_spla_coarse_factor_ms": float(np.mean(spla_coarse_factor_vals)) if spla_coarse_factor_vals else float("nan"),
                "mean_spla_precond_setup_ms": float(np.mean(spla_precond_setup_vals)) if spla_precond_setup_vals else float("nan"),
                "mean_spla_precond_apply_ms": float(np.mean(spla_precond_apply_vals)) if spla_precond_apply_vals else float("nan"),
                "mean_spla_base_precond_apply_ms": float(np.mean(spla_base_precond_apply_vals)) if spla_base_precond_apply_vals else float("nan"),
                "mean_spla_balancing_apply_ms": float(np.mean(spla_balancing_apply_vals)) if spla_balancing_apply_vals else float("nan"),
                "mean_spla_pilot_pcg_ms": float(np.mean(spla_pilot_pcg_vals)) if spla_pilot_pcg_vals else float("nan"),
                "mean_spla_pcg_ms": float(np.mean(spla_pcg_vals)) if spla_pcg_vals else float("nan"),
                "mean_spla_total_setup_ms": float(np.mean(spla_total_setup_vals)) if spla_total_setup_vals else float("nan"),
                "mean_spla_projected_salvage_ms": float(np.mean(spla_projected_salvage_vals))
                if spla_projected_salvage_vals
                else float("nan"),
                "last_spla_base": ";".join(spla_base_vals),
                "last_spla_diag_source": ";".join(spla_diag_vals),
                "mean_spla_segment_blocks": float(np.mean(spla_segment_blocks_vals)) if spla_segment_blocks_vals else float("nan"),
                "mean_spla_segment_block_size": float(np.mean(spla_segment_block_size_vals)) if spla_segment_block_size_vals else float("nan"),
                "mean_spla_balancing_used": float(np.mean(spla_balancing_used_vals)) if spla_balancing_used_vals else float("nan"),
                "mean_spla_balancing_rank": float(np.mean(spla_balancing_rank_vals)) if spla_balancing_rank_vals else float("nan"),
                "mean_spla_balancing_condition": float(np.mean(spla_balancing_condition_vals)) if spla_balancing_condition_vals else float("nan"),
                "last_spla_balancing_fallback": ";".join(spla_balancing_fallback_vals),
                "last_spla_mode_effective": ";".join(spla_mode_vals),
                "last_spla_branch": ";".join(spla_branch_vals),
                "last_spla_route_label": ";".join(spla_route_vals),
                "spla_route_counts": _merge_count_strings(spla_route_count_vals),
                "mean_spla_route_certified": float(np.mean(spla_route_certified_vals)) if spla_route_certified_vals else float("nan"),
                "last_spla_route_reason": ";".join(spla_route_reason_vals),
                "mean_spla_certified_label_ok": float(np.mean(spla_certified_label_ok_vals)) if spla_certified_label_ok_vals else float("nan"),
                "last_spla_certified_label_reason": ";".join(spla_certified_label_reason_vals),
                "last_spla_product_context_source": ";".join(spla_product_context_source_vals),
                "mean_spla_product_context_dense_oracle": float(np.mean(spla_product_context_dense_oracle_vals)) if spla_product_context_dense_oracle_vals else float("nan"),
                "mean_spla_product_context_row_count": float(np.mean(spla_product_context_row_count_vals)) if spla_product_context_row_count_vals else float("nan"),
                "mean_spla_certified_controller_used": float(np.mean(spla_certified_vals)) if spla_certified_vals else float("nan"),
                "mean_spla_segment_block_exact": float(np.mean(spla_exact_vals)) if spla_exact_vals else float("nan"),
                "last_spla_segment_block_inexact_reason": ";".join(spla_inexact_reason_vals),
                "mean_spla_collision_candidate_rank": float(np.mean(spla_collision_candidate_rank_vals)) if spla_collision_candidate_rank_vals else float("nan"),
                "mean_spla_collision_cluster_count": float(np.mean(spla_collision_cluster_count_vals)) if spla_collision_cluster_count_vals else float("nan"),
                "mean_spla_collision_opposed_count": float(np.mean(spla_collision_opposed_count_vals)) if spla_collision_opposed_count_vals else float("nan"),
                "mean_spla_projected_admitted_rank": float(np.mean(spla_projected_admitted_rank_vals)) if spla_projected_admitted_rank_vals else float("nan"),
                "mean_spla_projected_residual_max": float(np.mean(spla_projected_residual_max_vals)) if spla_projected_residual_max_vals else float("nan"),
                "mean_spla_joint_projected_selected_rank": float(np.mean(spla_joint_selected_rank_vals)) if spla_joint_selected_rank_vals else float("nan"),
                "mean_spla_joint_projected_residual_max": float(np.mean(spla_joint_residual_max_vals)) if spla_joint_residual_max_vals else float("nan"),
                "mean_spla_ritz_fallback_attempted": float(np.mean(spla_ritz_attempted_vals)) if spla_ritz_attempted_vals else float("nan"),
                "mean_spla_ritz_fallback_admitted_rank": float(np.mean(spla_ritz_admitted_rank_vals)) if spla_ritz_admitted_rank_vals else float("nan"),
                "mean_spla_ritz_fallback_A_apps": float(np.mean(spla_ritz_A_apps_vals)) if spla_ritz_A_apps_vals else float("nan"),
                "mean_spla_ritz_fallback_budget_hit": float(np.mean(spla_ritz_budget_hit_vals)) if spla_ritz_budget_hit_vals else float("nan"),
                "mean_spla_recycle_used": float(np.mean(spla_recycle_used_vals)) if spla_recycle_used_vals else float("nan"),
                "mean_spla_recycle_candidate_cols": float(np.mean(spla_recycle_candidate_cols_vals)) if spla_recycle_candidate_cols_vals else float("nan"),
                "mean_spla_recycle_stored_rank": float(np.mean(spla_recycle_stored_rank_vals)) if spla_recycle_stored_rank_vals else float("nan"),
                "last_spla_recycle_sources": ";".join(spla_recycle_source_vals),
            }
        )
        summary_row = summary[-1]
        for key in EXTRA_STEP_MEAN_FIELDS:
            out_key = f"mean_{key}"
            vals = [
                v for row in rows
                if (v := _finite_or_none(row.get(out_key, None))) is not None
            ]
            summary_row[out_key] = float(np.mean(vals)) if vals else float("nan")
        for key in EXTRA_STEP_LAST_FIELDS:
            out_key = f"last_{key}"
            vals = sorted({str(row.get(out_key, "")) for row in rows if str(row.get(out_key, ""))})
            summary_row[out_key] = ";".join(vals)
        for key in FIRST_SPLA_RUN_NUMERIC_FIELDS:
            vals = [
                v for row in rows
                if (v := _finite_or_none(row.get(key, None))) is not None
            ]
            summary_row[f"mean_{key}"] = float(np.mean(vals)) if vals else float("nan")
        for key in FIRST_SPLA_RUN_TEXT_FIELDS:
            vals = sorted({str(row.get(key, "")) for row in rows if str(row.get(key, ""))})
            summary_row[f"last_{key}"] = ";".join(vals)
    return summary


def compute_speedup_table(summary: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_case: Dict[Tuple[int, int], Dict[str, Dict[str, object]]] = {}
    for row in summary:
        key = (int(row["num_segments"]), int(row["parameter_count"]))
        by_case.setdefault(key, {})[str(row["strategy"])] = dict(row)

    speedups: List[Dict[str, object]] = []
    for (num_segments, parameter_count), rows in sorted(by_case.items(), key=lambda x: x[0][0]):
        direct = rows.get(STRATEGY_DIRECT)
        if direct is None:
            continue
        direct_ms = float(direct["mean_time_to_target_ms"])
        if not (math.isfinite(direct_ms) and direct_ms > 0.0):
            continue
        spla_off = rows.get(CASE_MATFREE_SPLA_OFF)
        spla_off_ms = float("nan")
        if spla_off is not None:
            try:
                spla_off_ms = float(spla_off.get("mean_time_to_target_ms", float("nan")))
            except Exception:
                spla_off_ms = float("nan")
        for case in [*CASE_ORDER, STRATEGY_MATFREE]:
            if case == STRATEGY_DIRECT:
                continue
            matfree = rows.get(case)
            if matfree is None:
                continue
            matfree_ms = float(matfree["mean_time_to_target_ms"])
            if not (math.isfinite(matfree_ms) and matfree_ms >= 0.0):
                continue
            speedups.append(
                {
                    "num_segments": int(num_segments),
                    "parameter_count": int(parameter_count),
                    "strategy": case,
                    "label": str(matfree["label"]),
                    "direct_mean_time_to_target_ms": direct_ms,
                    "spla_off_mean_time_to_target_ms": spla_off_ms,
                    "matfree_mean_time_to_target_ms": matfree_ms,
                    "direct_max_rss_peak_sampled_mb": float(direct.get("max_rss_peak_sampled_mb", float("nan"))),
                    "spla_off_max_rss_peak_sampled_mb": float(
                        spla_off.get("max_rss_peak_sampled_mb", float("nan")) if spla_off is not None else float("nan")
                    ),
                    "matfree_max_rss_peak_sampled_mb": float(matfree.get("max_rss_peak_sampled_mb", float("nan"))),
                    "matfree_max_rss_peak_delta_mb": float(matfree.get("max_rss_peak_delta_mb", float("nan"))),
                    "time_to_target_speedup_vs_direct": float("inf") if matfree_ms == 0.0 else direct_ms / matfree_ms,
                    "time_to_target_speedup_vs_spla_off": (
                        (float("inf") if matfree_ms == 0.0 else spla_off_ms / matfree_ms)
                        if math.isfinite(spla_off_ms) and spla_off_ms >= 0.0
                        else float("nan")
                    ),
                    "direct_mean_lambda_final": float(direct.get("mean_lambda_final", float("nan"))),
                    "matfree_mean_lambda_final": float(matfree.get("mean_lambda_final", float("nan"))),
                    "matfree_mean_lam_over_medJ": float(matfree.get("mean_last_lam_over_medJ", float("nan"))),
                    "matfree_mean_spla_enabled_steps": float(matfree.get("mean_spla_enabled_steps", float("nan"))),
                    "matfree_mean_spla_gated_off_steps": float(matfree.get("mean_spla_gated_off_steps", float("nan"))),
                    "matfree_mean_step_ms_spla_enabled": float(matfree.get("mean_step_ms_spla_enabled", float("nan"))),
                    "matfree_mean_step_ms_spla_gated_off": float(matfree.get("mean_step_ms_spla_gated_off", float("nan"))),
                    "matfree_last_spla_route_label": str(matfree.get("last_spla_route_label", "")),
                    "matfree_last_spla_route_status": str(matfree.get("last_spla_route_status", "")),
                    "matfree_last_spla_linear_status": str(matfree.get("last_spla_linear_status", "")),
                    "matfree_last_spla_step_status": str(matfree.get("last_spla_step_status", "")),
                    "matfree_spla_route_counts": str(matfree.get("spla_route_counts", "")),
                    "matfree_mean_spla_certified_label_ok": float(
                        matfree.get("mean_spla_certified_label_ok", float("nan"))
                    ),
                    "matfree_mean_spla_residual_debt_requested": float(
                        matfree.get("mean_spla_residual_debt_requested", float("nan"))
                    ),
                    "matfree_mean_spla_residual_debt_internal": float(
                        matfree.get("mean_spla_residual_debt_internal", float("nan"))
                    ),
                    "matfree_mean_spla_objective_verified_inexact_step": float(
                        matfree.get("mean_spla_objective_verified_inexact_step", float("nan"))
                    ),
                    "matfree_last_spla_certified_label_reason": str(
                        matfree.get("last_spla_certified_label_reason", "")
                    ),
                    "matfree_last_spla_controller_skip_reason": str(
                        matfree.get("last_spla_controller_skip_reason", "")
                    ),
                    "matfree_mean_spla_controller_candidate_rank": float(
                        matfree.get("mean_spla_controller_candidate_rank", float("nan"))
                    ),
                    "matfree_mean_spla_collision_preflight_candidate_rank": float(
                        matfree.get("mean_spla_collision_preflight_candidate_rank", float("nan"))
                    ),
                    "matfree_mean_spla_joint_projected_admitted_rank": float(
                        matfree.get("mean_spla_joint_projected_admitted_rank", float("nan"))
                    ),
                    "matfree_mean_spla_balancing_rank": float(
                        matfree.get("mean_spla_balancing_rank", float("nan"))
                    ),
                    "matfree_mean_spla_recycled_retained_rank": float(
                        matfree.get("mean_spla_recycled_retained_rank", float("nan"))
                    ),
                    "matfree_mean_spla_broad_ritz_candidate_rank": float(
                        matfree.get("mean_spla_broad_ritz_candidate_rank", float("nan"))
                    ),
                    "matfree_mean_spla_heuristic_proposal_hygiene_cols": float(
                        matfree.get("mean_spla_heuristic_proposal_hygiene_cols", float("nan"))
                    ),
                    "matfree_mean_spla_heuristic_proposal_union_raw_rank": float(
                        matfree.get("mean_spla_heuristic_proposal_union_raw_rank", float("nan"))
                    ),
                    "matfree_mean_spla_heuristic_proposal_retained_rank": float(
                        matfree.get("mean_spla_heuristic_proposal_retained_rank", float("nan"))
                    ),
                    "matfree_mean_spla_heuristic_proposal_used_broad_ritz_coarse": float(
                        matfree.get("mean_spla_heuristic_proposal_used_broad_ritz_coarse", float("nan"))
                    ),
                    "matfree_last_spla_proposal_raw_cols_by_source": str(
                        matfree.get("last_spla_proposal_raw_cols_by_source", "")
                    ),
                    "matfree_last_spla_proposal_retained_rank_by_source": str(
                        matfree.get("last_spla_proposal_retained_rank_by_source", "")
                    ),
                    "matfree_last_spla_proposal_dropped_rank_by_source": str(
                        matfree.get("last_spla_proposal_dropped_rank_by_source", "")
                    ),
                    "matfree_last_spla_heuristic_proposal_retained_rank_by_source": str(
                        matfree.get("last_spla_heuristic_proposal_retained_rank_by_source", "")
                    ),
                    "matfree_last_spla_heuristic_proposal_reason": str(
                        matfree.get("last_spla_heuristic_proposal_reason", "")
                    ),
                    "matfree_last_spla_heuristic_proposal_base_precond_source": str(
                        matfree.get("last_spla_heuristic_proposal_base_precond_source", "")
                    ),
                    "matfree_last_spla_optimistic_decision": str(
                        matfree.get("last_spla_optimistic_decision", "")
                    ),
                    "matfree_last_spla_optimistic_one_step_decision": str(
                        matfree.get("last_spla_optimistic_one_step_decision", "")
                    ),
                    "matfree_last_spla_optimistic_watchdog_decision": str(
                        matfree.get("last_spla_optimistic_watchdog_decision", "")
                    ),
                    "matfree_last_spla_hard_route_backend_kind": str(
                        matfree.get("last_spla_hard_route_backend_kind", "")
                    ),
                    "matfree_last_spla_hard_schur_principal_assembly_source": str(
                        matfree.get("last_spla_hard_schur_principal_assembly_source", "")
                    ),
                    "matfree_mean_spla_hard_route_backend_selected_normal_batches": float(
                        matfree.get("mean_spla_hard_route_backend_selected_normal_batches", float("nan"))
                    ),
                    "matfree_mean_spla_hard_route_backend_production": float(
                        matfree.get("mean_spla_hard_route_backend_production", float("nan"))
                    ),
                    "matfree_mean_first_spla_step_time_ms": float(
                        matfree.get("mean_first_spla_step_time_ms", float("nan"))
                    ),
                    "matfree_mean_first_spla_total_setup_ms": float(
                        matfree.get("mean_first_spla_total_setup_ms", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_hard_parameters": float(
                        matfree.get("mean_first_spla_hard_schur_hard_parameters", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_sidecar_rank": float(
                        matfree.get("mean_first_spla_hard_schur_sidecar_rank", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_cache_hits": float(
                        matfree.get("mean_first_spla_hard_schur_cache_hits", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_cache_misses": float(
                        matfree.get("mean_first_spla_hard_schur_cache_misses", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_full_A_apps": float(
                        matfree.get("mean_first_spla_hard_schur_full_A_apps", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_schur_matvecs": float(
                        matfree.get("mean_first_spla_hard_schur_schur_matvecs", float("nan"))
                    ),
                    "matfree_mean_first_spla_hard_schur_full_relres": float(
                        matfree.get("mean_first_spla_hard_schur_full_relres", float("nan"))
                    ),
                    "matfree_last_first_spla_hard_schur_cost_model_reason": str(
                        matfree.get("last_first_spla_hard_schur_cost_model_reason", "")
                    ),
                    "matfree_last_first_spla_hard_schur_cache_status": str(
                        matfree.get("last_first_spla_hard_schur_cache_status", "")
                    ),
                    "matfree_success_rate": float(matfree.get("success_rate", float("nan"))),
                    "mean_steps_done": float(matfree.get("mean_steps_done", float("nan"))),
                    "mean_pcg_iterations": float(matfree.get("mean_pcg_iterations", float("nan"))),
                    "mean_matfree_hvp_count": float(matfree.get("mean_matfree_hvp_count", float("nan"))),
                }
            )
    return speedups


def _hard_schur_attempted_summary_row(row: Mapping[str, object]) -> bool:
    if not _is_spla_on_case(row.get("strategy", "")):
        return False
    if str(row.get("spla_policy", "") or "") == "legacy_optimistic_low_rank":
        return False
    legacy_flag = str(row.get("last_spla_legacy_optimistic_low_rank", "") or "").strip().lower()
    if legacy_flag in {"1", "1.0", "true", "yes"}:
        return False
    route = str(row.get("last_spla_route_label", "") or "")
    if route == "hard_block_pcg" or route.startswith("hard_schur"):
        return True
    numeric_keys = (
        "mean_spla_hard_block_used",
        "mean_spla_hard_block_pilot_used",
        "mean_spla_hard_schur_used",
        "mean_spla_hard_schur_cost_model_build",
        "mean_spla_hard_schur_principal_assembly_count",
        "mean_spla_hard_schur_hard_parameters",
        "mean_first_spla_hard_schur_used",
        "mean_first_spla_hard_schur_cost_model_build",
    )
    if any((v := _finite_or_none(row.get(key, None))) is not None and v > 0.0 for key in numeric_keys):
        return True
    text_keys = (
        "last_spla_hard_schur_fallback_reason",
        "last_spla_hard_schur_cost_model_reason",
        "last_first_spla_hard_schur_fallback_reason",
        "last_first_spla_hard_schur_cost_model_reason",
    )
    return any(str(row.get(key, "") or "") for key in text_keys)


def _hard_schur_used_summary_row(row: Mapping[str, object]) -> bool:
    used = _finite_or_none(row.get("mean_spla_hard_schur_used", None))
    first_used = _finite_or_none(row.get("mean_first_spla_hard_schur_used", None))
    hard_block_used = _finite_or_none(row.get("mean_spla_hard_block_used", None))
    route = str(row.get("last_spla_route_label", "") or "")
    return (
        route == "hard_block_pcg"
        or route.startswith("hard_schur")
        or (hard_block_used is not None and hard_block_used > 0.0)
        or (used is not None and used > 0.0)
        or (first_used is not None and first_used > 0.0)
    )


def _hard_schur_declined_prebuild(row: Mapping[str, object]) -> bool:
    if _hard_schur_used_summary_row(row):
        return False
    build = _finite_or_none(row.get("mean_spla_hard_schur_cost_model_build", None))
    first_build = _finite_or_none(row.get("mean_first_spla_hard_schur_cost_model_build", None))
    build_declined = (
        (build is not None and build <= 0.0)
        or (first_build is not None and first_build <= 0.0)
        or bool(str(row.get("last_spla_hard_schur_cost_model_reason", "") or ""))
        or bool(str(row.get("last_first_spla_hard_schur_cost_model_reason", "") or ""))
    )
    assembly_count = _finite_or_none(row.get("mean_spla_hard_schur_principal_assembly_count", None))
    first_assembly_count = _finite_or_none(row.get("mean_first_spla_hard_schur_principal_assembly_count", None))
    assembly_ms = _finite_or_none(row.get("mean_spla_hard_schur_undamped_assembly_ms", None))
    first_assembly_ms = _finite_or_none(row.get("mean_first_spla_hard_schur_undamped_assembly_ms", None))
    assembly_count_ok = (
        (assembly_count is None or assembly_count <= 0.0)
        and (first_assembly_count is None or first_assembly_count <= 0.0)
    )
    assembly_time_ok = (
        (assembly_ms is None or assembly_ms <= 1.0e-9)
        and (first_assembly_ms is None or first_assembly_ms <= 1.0e-9)
    )
    return bool(build_declined and assembly_count_ok and assembly_time_ok)


def _hard_schur_launch_key(row: Mapping[str, object]) -> Tuple[int, int]:
    return int(row.get("num_segments", 0)), int(row.get("parameter_count", 0))


def validate_hard_schur_launch_gate(summary: Sequence[Dict[str, object]]) -> List[str]:
    """Return benchmark-level hard-Schur launch-gate failures.

    A hard-Schur-enabled benchmark row is launch-ready only if it either declines
    before selected-principal assembly or beats the SPLA-off matfree baseline for
    the same problem while reporting the required first-step telemetry.
    """

    by_key: Dict[Tuple[int, int], Dict[str, Dict[str, object]]] = {}
    for raw in summary:
        row = dict(raw)
        by_key.setdefault(_hard_schur_launch_key(row), {})[str(row.get("strategy", ""))] = row

    failures: List[str] = []
    required_used_numeric = (
        "mean_first_spla_step_time_ms",
        "mean_first_spla_total_setup_ms",
        "mean_first_spla_hard_schur_hard_parameters",
        "mean_first_spla_hard_schur_sidecar_rank",
        "mean_first_spla_hard_schur_cache_hits",
        "mean_first_spla_hard_schur_cache_misses",
        "mean_first_spla_hard_schur_full_A_apps",
    )

    for key, rows in sorted(by_key.items()):
        off = rows.get(CASE_MATFREE_SPLA_OFF)
        hard_candidate_rows = [
            row for row in rows.values() if _hard_schur_attempted_summary_row(row)
        ]
        for row in hard_candidate_rows:
            label = f"segments={key[0]} P={key[1]} {str(row.get('label', row.get('strategy', '')))}"
            if _hard_schur_declined_prebuild(row):
                continue
            if not _hard_schur_used_summary_row(row):
                failures.append(f"{label}: hard-Schur neither ran nor declined before principal assembly")
                continue

            first_route = str(row.get("last_first_spla_route_label", "") or "")
            first_relres = _finite_or_none(row.get("mean_first_spla_hard_schur_full_relres", None))
            hard_block_relres = _finite_or_none(row.get("mean_spla_hard_block_full_relres", None))
            hard_route_certified = (
                (first_route.startswith("hard_schur") and first_relres is not None and first_relres >= 0.0)
                or (first_route == "hard_block_pcg" and hard_block_relres is not None and hard_block_relres >= 0.0)
            )
            if not hard_route_certified:
                failures.append(f"{label}: hard route ran without certified route evidence")

            for field in required_used_numeric:
                value = _finite_or_none(row.get(field, None))
                if value is None:
                    failures.append(f"{label}: missing hard-route launch telemetry {field}")
            if first_route.startswith("hard_schur"):
                for field in ("mean_first_spla_hard_schur_schur_matvecs", "mean_first_spla_hard_schur_full_relres"):
                    value = _finite_or_none(row.get(field, None))
                    if value is None:
                        failures.append(f"{label}: missing hard-Schur launch telemetry {field}")
            elif first_route == "hard_block_pcg":
                for field in ("mean_spla_hard_block_pilot_used", "mean_spla_hard_block_full_relres"):
                    value = _finite_or_none(row.get(field, None))
                    if value is None:
                        failures.append(f"{label}: missing hard-block launch telemetry {field}")
            hard_n = _finite_or_none(row.get("mean_first_spla_hard_schur_hard_parameters", None))
            if hard_n is None or hard_n <= 0.0:
                failures.append(f"{label}: hard-Schur ran with no reported hard coordinates")
            full_relres = _finite_or_none(row.get("mean_first_spla_hard_schur_full_relres", None))
            if full_relres is None:
                full_relres = _finite_or_none(row.get("mean_spla_hard_block_full_relres", None))
            if full_relres is None or full_relres < 0.0:
                failures.append(f"{label}: hard route true full residual is unavailable")

            on_ms = _finite_or_none(row.get("mean_time_to_target_ms", None))
            off_ms = _finite_or_none(off.get("mean_time_to_target_ms", None)) if off is not None else None
            if off_ms is None:
                failures.append(f"{label}: missing SPLA-off baseline for hard-Schur launch gate")
            elif on_ms is None or not (on_ms < off_ms):
                failures.append(f"{label}: hard-Schur did not beat SPLA-off wall time ({on_ms} vs {off_ms} ms)")
    return failures


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(str(name) for name in fieldnames))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class _FrozenSPLAOptimizer(SPLAMixin, LinearAlgebraMixin):
    pass


class _AOpCounter:
    def __init__(self, A: torch.Tensor):
        self.A = A
        self.matvec_calls = 0
        self.matmat_calls = 0
        self.matmat_columns = 0

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        if X.dim() == 2:
            self.matmat_calls += 1
            self.matmat_columns += int(X.shape[1])
        else:
            self.matvec_calls += 1
        return self.A @ X

    @property
    def a_app_equiv(self) -> int:
        return int(self.matvec_calls + self.matmat_columns)


def _identity_block_metric_state(n: int, *, dtype: torch.dtype, device: torch.device) -> Dict[str, object]:
    blocks: List[SPLAParameterBlock] = []
    for i in range(int(n)):
        H = torch.ones(1, 1, dtype=dtype, device=device)
        blocks.append(
            SPLAParameterBlock(
                indices=torch.tensor([i], dtype=torch.long, device=device),
                identity=("frozen_lm_identity", i),
                normal=H,
                chol=torch.linalg.cholesky(H),
            )
        )
    return {
        "spla_segment_block_exact": True,
        "spla_segment_blocks": int(n),
        "spla_segment_block_size": 1,
        "_spla_segment_parameter_blocks": blocks,
        "_spla_diag_base": torch.ones(int(n), dtype=dtype, device=device),
        "spla_product_context_source": "synthetic_frozen_lm",
        "spla_product_context_dense_oracle": False,
        "spla_product_context_row_count": int(n),
    }


def _rank1_basis_with_first(z: torch.Tensor) -> torch.Tensor:
    n = int(z.numel())
    M = torch.eye(n, dtype=z.dtype, device=z.device)
    M[:, 0] = z / torch.linalg.vector_norm(z).clamp_min(torch.finfo(z.dtype).tiny)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q


def _make_frozen_lm_problem(name: str, *, n: int, repeat: int, device: torch.device) -> Dict[str, object]:
    n = max(8, int(n))
    if name == "small_direct":
        n = min(n, 24)
    d = dtype
    lam = 1.0e-8
    medJ = 1.0
    source = "synthetic_collision_candidate"
    r_tau = 0
    rho_lev = None
    enable_ritz = False
    candidate_Z: Optional[torch.Tensor] = None
    rank_cap = 4
    default_maxit = n
    expected = "spla_reduces_pcg_iterations"

    if name == "exact_coincident":
        eigs = torch.linspace(0.75, 1.35, n, dtype=d, device=device)
        eigs[0] = 1.0e-3
        A = torch.diag(eigs)
        b = torch.ones(n, dtype=d, device=device)
        candidate_Z = torch.eye(n, 1, dtype=d, device=device)
        r_tau = 1
        rank_cap = 2
    elif name == "near_coincident":
        z = torch.zeros(n, dtype=d, device=device)
        z[0] = 0.999
        z[1] = math.sqrt(max(0.0, 1.0 - 0.999**2))
        Q = _rank1_basis_with_first(z)
        eigs = torch.linspace(0.65, 1.45, n, dtype=d, device=device)
        eigs[0] = 2.0e-3
        A = Q @ torch.diag(eigs) @ Q.T
        b = Q @ torch.ones(n, dtype=d, device=device)
        candidate_Z = z.reshape(-1, 1)
        r_tau = 1
        rank_cap = 2
    elif name == "opposed_mirror":
        eigs = torch.linspace(0.75, 1.50, n, dtype=d, device=device)
        eigs[0] = 1.0e-3
        eigs[-1] = 90.0
        A = torch.diag(eigs)
        b = torch.ones(n, dtype=d, device=device)
        candidate_Z = torch.stack(
            [torch.eye(n, dtype=d, device=device)[:, 0], torch.eye(n, dtype=d, device=device)[:, -1]],
            dim=1,
        )
        source = "synthetic_opposed_mirror_candidate"
        r_tau = 2
        rank_cap = 4
    elif name == "broad_ritz":
        eigs = torch.ones(n, dtype=d, device=device)
        eigs[0] = 1.0e-4
        eigs[-1] = 100.0
        A = torch.diag(eigs)
        b = torch.zeros(n, dtype=d, device=device)
        b[0] = 1.0
        b[-1] = 1.0
        lam = 1.0e-7
        medJ = float(torch.median(eigs).item())
        source = "synthetic_generic_ritz"
        enable_ritz = True
        rank_cap = 2
        default_maxit = 1
        expected = "generic_ritz_reduces_stalled_base_pcg"
    elif name == "high_damping_release":
        eigs = torch.linspace(0.98, 1.02, n, dtype=d, device=device)
        A = torch.diag(eigs)
        b = torch.ones(n, dtype=d, device=device)
        lam = 1.0e2
        medJ = 1.0
        rho_lev = 0.02
        source = "synthetic_high_damping_certificate"
        expected = "certified_base_skip"
        default_maxit = min(8, n)
    elif name == "thin_global":
        eigs = torch.linspace(0.90, 1.10, n, dtype=d, device=device)
        eigs[0] = 2.0e-4
        eigs[-1] = 75.0
        A = torch.diag(eigs)
        b = torch.zeros(n, dtype=d, device=device)
        b[0] = 1.0
        b[-1] = -1.0
        candidate_Z = torch.stack(
            [torch.eye(n, dtype=d, device=device)[:, 0], torch.eye(n, dtype=d, device=device)[:, -1]],
            dim=1,
        )
        source = "synthetic_broad_ritz_recycle_candidate"
        r_tau = 2
        rank_cap = 4
        expected = "thin_global_low_rank_balancing"
    elif name == "localized_hard":
        hard_n = max(2, min(8, n // 4))
        eigs = torch.ones(n, dtype=d, device=device)
        eigs[:hard_n] = torch.logspace(-5, -3, hard_n, dtype=d, device=device)
        eigs[hard_n:] = torch.linspace(0.8, 1.2, n - hard_n, dtype=d, device=device)
        A = torch.diag(eigs)
        b = torch.zeros(n, dtype=d, device=device)
        b[:hard_n] = torch.linspace(1.0, 0.5, hard_n, dtype=d, device=device)
        source = "synthetic_localized_hard_coordinates"
        rank_cap = 0
        default_maxit = n
        expected = "hard_route_should_win_when_forced"
    elif name == "diffuse_broad":
        eigs = torch.linspace(0.65, 1.85, n, dtype=d, device=device)
        A = torch.diag(eigs)
        idx = torch.arange(n, dtype=d, device=device)
        b = torch.cos(0.37 * idx + float(repeat)) + 0.25 * torch.sin(0.11 * idx)
        source = "synthetic_diffuse_broad_spectrum"
        rank_cap = 0
        default_maxit = 4 * n
        expected = "diffuse_declines_accelerators"
    elif name == "benign_block":
        eigs = torch.linspace(0.97, 1.03, n, dtype=d, device=device)
        A = torch.diag(eigs)
        b = torch.ones(n, dtype=d, device=device)
        rho_lev = 0.01
        source = "synthetic_benign_block"
        rank_cap = 0
        default_maxit = min(8, n)
        expected = "base_pcg_selected"
    elif name == "small_direct":
        eigs = torch.linspace(0.7, 1.6, n, dtype=d, device=device)
        A = torch.diag(eigs)
        b = torch.linspace(1.0, -0.5, n, dtype=d, device=device)
        source = "synthetic_small_direct"
        rank_cap = 0
        default_maxit = n
        expected = "direct_factorization_competitive"
    else:
        raise ValueError(f"unknown frozen-LM fixture {name!r}")

    return {
        "fixture": name,
        "A": 0.5 * (A + A.T),
        "b": b,
        "candidate_Z": candidate_Z,
        "lambda": float(lam),
        "lambda_over_medJ": float(lam / max(float(medJ), 1.0e-300)),
        "candidate_source": source,
        "r_tau": int(r_tau),
        "rho_lev": rho_lev,
        "enable_ritz": bool(enable_ritz),
        "rank_cap": int(rank_cap),
        "default_maxit": int(default_maxit),
        "expected": expected,
        "hard_budget": int(max(1, min(8, n // 4))) if name == "localized_hard" else 0,
        "hard_selector": "rhs" if name == "localized_hard" else "hybrid_trace_rhs",
    }


def _configure_frozen_spla_opt(
    problem: Dict[str, object],
    *,
    rank_cap: int,
    candidate_cap: int,
    ritz_max_a_apps: int,
    ritz_setup_ms_budget: float,
    variant: str = "spla_on",
) -> _FrozenSPLAOptimizer:
    A = problem["A"]
    assert torch.is_tensor(A)
    n = int(A.shape[0])
    device = A.device
    opt = _FrozenSPLAOptimizer()
    opt.provider_offsets = registry.OptimRegistry()
    opt.residual_modules = []
    opt.device = device
    opt.params = [torch.zeros(1, dtype=A.dtype, device=device)]
    opt.total_parameters = int(n)
    opt.state = {
        "iter": 0,
        "lam": float(problem["lambda"]),
        "lam_over_medJ_alg": float(problem["lambda_over_medJ"]),
        "spla_selected_route": "",
        "spla_triage_selected_route": "",
        "spla_declined_routes_and_reasons": "",
        "spla_declined_routes_and_reasons_tuple": (),
        "spla_declined_route_count": 0,
        "spla_proposal_raw_cols_by_source": {},
        "spla_proposal_joint_rank": 0,
        "spla_proposal_retained_rank_by_source": {},
        "spla_proposal_dropped_rank_by_source": {},
        "spla_num_interval_certified_low": 0,
        "spla_num_interval_certified_high": 0,
        "spla_thinness_score": 0.0,
        "spla_localization_score": float("nan"),
        "spla_optimistic_probe_gain_per_sec": float("nan"),
        "spla_hard_route_predicted_build_cost": float("nan"),
        "spla_hard_route_predicted_remaining_cost": float("nan"),
        "spla_lease_state": "off:0",
        "spla_cooldown_state": "off:0",
        **_identity_block_metric_state(n, dtype=A.dtype, device=device),
    }
    rho_lev = problem.get("rho_lev", None)
    if rho_lev is not None:
        opt.state.update(
            {
                "spla_certificate_available": True,
                "spla_certificate_kind": "synthetic_damping_release",
                "spla_rho_lev": float(rho_lev),
            }
        )
    opt.tiny = 1e-30
    opt.vtiny = 1e-30
    opt.use_cpp_pcg = False
    opt.spla_controller_enable = True
    opt.spla_mode = "balancing" if variant == "legacy_optimistic" else "certified"
    opt.spla_unified_controller_enable = variant in {"legacy_optimistic", "hard_forced", "direct_factorization"}
    opt.spla_balance_enable = True
    opt.spla_flexible = False
    opt.spla_legacy_optimistic_low_rank = variant == "legacy_optimistic"
    opt.spla_recycle_enable = variant == "legacy_optimistic"
    opt.spla_recycle_k = 8 if variant == "legacy_optimistic" else 0
    opt.spla_certified_base_enable = True
    opt.spla_certified_base_tau = 0.10
    opt.spla_direct_predictor_enable = False
    opt.spla_direct_factorization_enable = variant == "direct_factorization"
    opt.spla_direct_nmax = int(n) if variant == "direct_factorization" else 0
    opt.spla_cost_model_enable = True
    opt.spla_cost_force = variant in {"spla_on", "legacy_optimistic", "mode_certified_only"}
    opt.spla_coarse_rank_cap = max(0, int(rank_cap))
    opt.spla_coarse_rank = max(0, int(rank_cap))
    opt.spla_global_candidate_rank_cap = max(0, int(candidate_cap))
    opt.spla_rank = max(1, min(int(n), max(1, int(rank_cap) or int(candidate_cap) or 4)))
    opt.spla_u_source = "ritz_curvature" if variant == "legacy_optimistic" else "auto"
    opt.spla_coarse_selection = "predicted_time"
    opt.spla_projected_theta_low = 0.5
    opt.spla_projected_theta_high = 2.0
    opt.spla_projected_residual_tol = 1e-7
    opt.spla_collision_rank_tol = 1e-12
    opt.spla_coarse_condition_max = 1e12
    opt.spla_projected_screen_enable = False
    opt.spla_projected_release_enable = True
    opt.spla_retry_on_stall = bool(problem.get("enable_ritz", False))
    opt.spla_generic_ritz_fallback = bool(problem.get("enable_ritz", False))
    opt.spla_optimistic_enable = variant not in {"mode_certified_only"}
    opt.spla_optimistic_one_step_enable = True
    opt.spla_optimistic_race_enable = True
    opt.spla_optimistic_race_iters = 3
    opt.spla_optimistic_hysteresis = 0.0
    opt.spla_base_pilot_enable = variant in {"legacy_optimistic", "hard_forced", "direct_factorization"}
    opt.spla_base_pilot_iters = 3
    opt.spla_hard_schur_enable = variant == "hard_forced"
    opt.spla_hard_schur_budget = int(problem.get("hard_budget", 0) or max(1, min(8, n // 4)))
    opt.spla_hard_schur_selector = str(problem.get("hard_selector", "hybrid_trace_rhs") or "hybrid_trace_rhs")
    opt.spla_hard_schur_min_parameters = 0
    opt.spla_hard_schur_min_complement_parameters = 1
    opt.spla_hard_schur_max_hard_fraction = 0.90
    opt.spla_hard_schur_cost_model_enable = True
    opt.spla_hard_schur_cost_force = variant == "hard_forced"
    opt.spla_hard_schur_min_base_pcg_iters = 0
    opt.spla_hard_schur_base_pilot_enable = variant == "hard_forced"
    opt.spla_hard_schur_base_pilot_iters = 4
    opt.spla_hard_schur_validation_probes = 0
    opt.spla_hard_schur_true_residual_every = 1
    opt.spla_hard_block_enable = variant == "hard_forced"
    opt.spla_hard_block_pilot_iters = 2
    opt.spla_hard_schur_ritz_enable = False
    opt.spla_generic_ritz_dense_nmax = 0
    opt.spla_generic_ritz_krylov_dim = 24
    opt.spla_generic_ritz_block_cols = 6
    opt.spla_generic_ritz_sweeps = 5
    opt.spla_generic_ritz_random_cols = 0
    opt.spla_generic_ritz_oversample = 8
    opt.spla_generic_ritz_harmonic_enable = True
    opt.spla_generic_ritz_inverse_probe_cols = 0
    opt.spla_generic_ritz_inverse_sweeps = 0
    opt.spla_generic_ritz_max_A_apps = max(0, int(ritz_max_a_apps))
    opt.spla_generic_ritz_setup_ms_budget = max(0.0, float(ritz_setup_ms_budget))

    candidate_Z = problem.get("candidate_Z", None)
    if torch.is_tensor(candidate_Z) and candidate_Z.numel() > 0 and variant in {"spla_on", "mode_certified_only"}:
        Z = candidate_Z.to(device=device, dtype=A.dtype).contiguous()
        metadata = tuple(
            {"source_kind": str(problem["candidate_source"]), "fixture": str(problem["fixture"])}
            for _ in range(int(Z.shape[1]))
        )
        candidate = SPLACandidateSpace(Z=Z, source=str(problem["candidate_source"]), column_metadata=metadata)

        def _candidate_builder(*_args, **_kwargs):
            opt.state["spla_collision_candidate_rank"] = int(Z.shape[1])
            opt.state["spla_collision_provisional_candidate_rank"] = int(Z.shape[1])
            opt.state["spla_projected_provisional_rank"] = int(Z.shape[1])
            opt.state["spla_projected_r_tau_Z_lambda"] = int(problem.get("r_tau", Z.shape[1]) or 0)
            opt.state["spla_projected_screen_used"] = False
            return candidate

        opt._spla_build_collision_coarse_space = _candidate_builder
    else:
        opt._spla_build_collision_coarse_space = lambda *_args, **_kwargs: None
    return opt


def _tensor_int(value: object) -> int:
    try:
        if torch.is_tensor(value):
            return int(value.detach().cpu().reshape(-1)[0].item())
        return int(value)
    except Exception:
        return 0


def _run_frozen_lm_variant(
    problem: Dict[str, object],
    *,
    variant: str,
    repeat: int,
    rtol: float,
    maxit: int,
    coarse_rank_cap: int,
    global_candidate_rank_cap: int,
    ritz_max_a_apps: int,
    ritz_setup_ms_budget: float,
) -> Dict[str, object]:
    A = problem["A"]
    b = problem["b"]
    assert torch.is_tensor(A) and torch.is_tensor(b)
    n = int(A.shape[0])
    counter = _AOpCounter(A)
    t0 = time.perf_counter()
    if variant == "spla_off":
        opt = _FrozenSPLAOptimizer()
        opt.state = {}
        opt.tiny = 1e-30
        opt.vtiny = 1e-30
        opt.use_cpp_pcg = False
        x, stats = opt._pcg_solve(
            b,
            matvec=counter,
            M_inv=lambda X: X,
            n=n,
            x0=None,
            rtol=float(rtol),
            atol=0.0,
            minit=1,
            maxit=max(1, int(maxit)),
            track=True,
            verbose=False,
        )
        state = opt.state
        route = "block_base_pcg"
        route_certified = False
    else:
        opt = _configure_frozen_spla_opt(
            problem,
            rank_cap=coarse_rank_cap,
            candidate_cap=global_candidate_rank_cap,
            ritz_max_a_apps=ritz_max_a_apps,
            ritz_setup_ms_budget=ritz_setup_ms_budget,
            variant=str(variant),
        )
        opt._spla_timing_reset_last()
        if variant == "hard_forced":
            hard_n = max(1, min(int(problem.get("hard_budget", 0) or 1), int(n) - 1))
            hard_idx = torch.arange(hard_n, dtype=torch.long, device=A.device)
            comp_idx = torch.arange(hard_n, int(n), dtype=torch.long, device=A.device)
            AHH = A.index_select(0, hard_idx).index_select(1, hard_idx)
            t_factor = time.perf_counter()
            hard_chol = torch.linalg.cholesky(AHH)
            factor_ms = 1000.0 * (time.perf_counter() - t_factor)
            result = solve_hard_schur_system(
                counter,
                b,
                hard_indices=hard_idx,
                complement_indices=comp_idx,
                hard_cholesky=hard_chol,
                rtol=float(rtol),
                atol=0.0,
                minit=0,
                maxit=max(1, int(maxit)),
                true_residual_every=1,
            )
            x = result.x
            stats = (
                torch.tensor(int(result.iterations), device=A.device),
                torch.tensor(float(result.full_relres), dtype=A.real.dtype, device=A.device),
            )
            opt.state.update(
                {
                    "spla_route_label": "hard_schur_forced",
                    "spla_selected_route": "hard_schur_forced",
                    "spla_triage_selected_route": "hard_schur_forced",
                    "spla_route_certified": True,
                    "spla_route_reason": "synthetic_forced_hard_schur",
                    "spla_spectral_status": "none",
                    "spla_route_status": "hard_schur_exact_elimination",
                    "spla_solve_status": "final_residual_certified",
                    "spla_linear_status": "residual_certified",
                    "spla_step_status": "not_evaluated",
                    "spla_hard_schur_used": True,
                    "spla_hard_schur_hard_parameters": int(hard_n),
                    "spla_hard_schur_complement_parameters": int(comp_idx.numel()),
                    "spla_hard_schur_iterations": int(result.iterations),
                    "spla_hard_schur_schur_matvecs": int(result.schur_matvecs),
                    "spla_hard_schur_full_A_apps": int(result.full_A_apps),
                    "spla_hard_schur_full_relres": float(result.full_relres),
                    "spla_hard_schur_true_schur_relres": float(result.true_schur_relres),
                    "spla_hard_schur_factor_ms_last": float(factor_ms),
                    "spla_localization_score": float(1.0 - hard_n / max(1, int(n))),
                }
            )
        elif variant in {"legacy_optimistic", "direct_factorization"}:
            x, stats = opt._pcg_solve_SPLA(
                b,
                matvec=counter,
                M_inv=lambda X: X,
                n=n,
                x0=None,
                rtol=float(rtol),
                atol=0.0,
                minit=1,
                maxit=max(1, int(maxit)),
                track=True,
                verbose=False,
            )
        else:
            x, stats = opt._spla_certified_balancing_solve(
                counter,
                b,
                n=n,
                x0=None,
                rtol_true=float(rtol),
                atol=0.0,
                minit=1,
                maxit_eff=max(1, int(maxit)),
                track=True,
                verbose=False,
                provs=[],
                caches=[],
                base_M_inv=lambda X: X,
                eta_base_score=None,
            )
        state = opt.state
        route = str(state.get("spla_route_label", ""))
        route_certified = bool(state.get("spla_route_certified", False))
    certified_label_ok, certified_label_reason = certified_spla_label_contract(
        state,
        spla_enabled=(variant != "spla_off"),
        route_label=route,
        route_certified=route_certified,
    )
    total_ms = 1000.0 * (time.perf_counter() - t0)
    its, _res = stats
    final_relres = float(torch.linalg.vector_norm(A @ x - b) / torch.linalg.vector_norm(b).clamp_min(torch.finfo(b.dtype).tiny))
    return {
        "fixture": str(problem["fixture"]),
        "variant": str(variant),
        "repeat": int(repeat),
        "n": int(n),
        "lambda": float(problem["lambda"]),
        "lambda_over_medJ": float(problem["lambda_over_medJ"]),
        "fixture_expected": str(problem["expected"]),
        "fixture_candidate_source": str(problem["candidate_source"]),
        "spla_enabled": variant != "spla_off",
        "route_label": route,
        "route_certified": bool(route_certified),
        "route_reason": _csv_scalar(state.get("spla_route_reason", "")),
        "spla_spectral_status": _csv_scalar(state.get("spla_spectral_status", "")),
        "spla_route_status": _csv_scalar(state.get("spla_route_status", "")),
        "spla_solve_status": _csv_scalar(state.get("spla_solve_status", "")),
        "spla_linear_status": _csv_scalar(state.get("spla_linear_status", "")),
        "spla_step_status": _csv_scalar(state.get("spla_step_status", "")),
        "certified_label_ok": bool(certified_label_ok),
        "certified_label_reason": str(certified_label_reason),
        "certificate_available": bool(state.get("spla_certificate_available", False)),
        "certificate_kind": _csv_scalar(state.get("spla_certificate_kind", "")),
        "rho_lev": _state_float(state, "spla_rho_lev"),
        "r_tau_Z": _state_float(state, "spla_projected_r_tau_Z_lambda"),
        "candidate_rank": _state_float(state, "spla_controller_candidate_rank"),
        "provisional_rank": _state_float(state, "spla_controller_provisional_rank"),
        "interval_certified_rank": _state_float(state, "spla_joint_projected_interval_certified_rank"),
        "admitted_rank": _state_float(state, "spla_joint_projected_admitted_rank"),
        "balancing_rank": _state_float(state, "spla_balancing_rank"),
        "setup_ms": _state_float(state, "spla_total_setup_ms_last"),
        "pcg_ms": _state_float(state, "spla_pcg_ms_last"),
        "total_ms": float(total_ms),
        "pcg_iterations": _tensor_int(its),
        "matvec_calls": int(counter.matvec_calls),
        "matmat_calls": int(counter.matmat_calls),
        "matmat_columns": int(counter.matmat_columns),
        "A_app_equiv": int(counter.a_app_equiv),
        "final_true_relres": float(final_relres),
        "ritz_attempted": bool(state.get("spla_ritz_fallback_attempted", False)),
        "ritz_admitted_rank": _state_float(state, "spla_ritz_fallback_admitted_rank"),
        "ritz_A_apps": _state_float(state, "spla_ritz_fallback_A_apps"),
        "ritz_budget_hit": bool(state.get("spla_ritz_fallback_budget_hit", False)),
        "controller_stage": _csv_scalar(state.get("spla_controller_stage", "")),
        "controller_decision": _csv_scalar(state.get("spla_controller_decision", "")),
        "controller_skip_reason": _csv_scalar(state.get("spla_controller_skip_reason", "")),
        "selected_route": _csv_scalar(state.get("spla_selected_route", route)),
        "declined_routes_and_reasons": _csv_scalar(state.get("spla_declined_routes_and_reasons", "")),
        "lease_state": _csv_scalar(state.get("spla_lease_state", "")),
        "cooldown_state": _csv_scalar(state.get("spla_cooldown_state", "")),
        "base_pilot_iters": _state_float(state, "spla_base_pilot_actual_iters"),
        "base_pilot_residual_slope": _state_float(state, "spla_base_pilot_residual_slope"),
        "base_pilot_seconds": _state_float(state, "spla_base_pilot_seconds"),
        "proposal_raw_cols_by_source": _csv_scalar(state.get("spla_proposal_raw_cols_by_source", "")),
        "proposal_joint_rank": _state_float(state, "spla_proposal_joint_rank"),
        "proposal_retained_rank_by_source": _csv_scalar(state.get("spla_proposal_retained_rank_by_source", "")),
        "proposal_dropped_rank_by_source": _csv_scalar(state.get("spla_proposal_dropped_rank_by_source", "")),
        "num_interval_certified_low": _state_float(state, "spla_num_interval_certified_low"),
        "num_interval_certified_high": _state_float(state, "spla_num_interval_certified_high"),
        "thinness_score": _state_float(state, "spla_thinness_score"),
        "localization_score": _state_float(state, "spla_localization_score"),
        "optimistic_probe_gain_per_sec": _state_float(state, "spla_optimistic_probe_gain_per_sec"),
        "hard_route_predicted_build_cost": _state_float(state, "spla_hard_route_predicted_build_cost"),
        "hard_route_predicted_remaining_cost": _state_float(state, "spla_hard_route_predicted_remaining_cost"),
        "cost_model_build": _csv_scalar(state.get("spla_cost_model_build", "")),
        "cost_model_reason": _csv_scalar(state.get("spla_cost_model_reason", "")),
        "coarse_rank_cap": int(coarse_rank_cap),
        "global_candidate_rank_cap": int(global_candidate_rank_cap),
        "generic_ritz_fallback": bool(problem.get("enable_ritz", False)),
    }


FROZEN_LM_FIELDNAMES = [
    "fixture",
    "variant",
    "repeat",
    "n",
    "lambda",
    "lambda_over_medJ",
    "fixture_expected",
    "fixture_candidate_source",
    "spla_enabled",
    "route_label",
    "route_certified",
    "route_reason",
    "spla_spectral_status",
    "spla_route_status",
    "spla_solve_status",
    "spla_linear_status",
    "spla_step_status",
    "certified_label_ok",
    "certified_label_reason",
    "certificate_available",
    "certificate_kind",
    "rho_lev",
    "r_tau_Z",
    "candidate_rank",
    "provisional_rank",
    "interval_certified_rank",
    "admitted_rank",
    "balancing_rank",
    "setup_ms",
    "pcg_ms",
    "total_ms",
    "pcg_iterations",
    "matvec_calls",
    "matmat_calls",
    "matmat_columns",
    "A_app_equiv",
    "final_true_relres",
    "ritz_attempted",
    "ritz_admitted_rank",
    "ritz_A_apps",
    "ritz_budget_hit",
    "controller_stage",
    "controller_decision",
    "controller_skip_reason",
    "selected_route",
    "declined_routes_and_reasons",
    "lease_state",
    "cooldown_state",
    "base_pilot_iters",
    "base_pilot_residual_slope",
    "base_pilot_seconds",
    "proposal_raw_cols_by_source",
    "proposal_joint_rank",
    "proposal_retained_rank_by_source",
    "proposal_dropped_rank_by_source",
    "num_interval_certified_low",
    "num_interval_certified_high",
    "thinness_score",
    "localization_score",
    "optimistic_probe_gain_per_sec",
    "hard_route_predicted_build_cost",
    "hard_route_predicted_remaining_cost",
    "cost_model_build",
    "cost_model_reason",
    "coarse_rank_cap",
    "global_candidate_rank_cap",
    "generic_ritz_fallback",
]


def _summarize_frozen_lm_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for row in rows:
        grouped.setdefault(str(row["fixture"]), {}).setdefault(str(row["variant"]), []).append(dict(row))
    out: List[Dict[str, object]] = []
    for fixture, variants in sorted(grouped.items(), key=lambda kv: FROZEN_LM_FIXTURE_NAMES.index(kv[0])):
        off = variants.get("spla_off", [])
        on = variants.get("spla_on", [])
        off_it = _mean_finite(off, "pcg_iterations")
        on_it = _mean_finite(on, "pcg_iterations")
        off_ms = _mean_finite(off, "total_ms")
        on_ms = _mean_finite(on, "total_ms")
        legacy = variants.get("legacy_optimistic", [])
        hard = variants.get("hard_forced", [])
        mode_cert = variants.get("mode_certified_only", [])
        direct = variants.get("direct_factorization", [])
        variant_routes = "|".join(
            f"{name}:{rows[-1].get('route_label', '')}"
            for name, rows in sorted(variants.items())
            if rows
        )
        expected = str((on or off)[0].get("fixture_expected", "")) if (on or off) else ""
        out.append(
            {
                "fixture": fixture,
                "fixture_expected": expected,
                "n": int((on or off)[0].get("n", 0)) if (on or off) else 0,
                "mean_spla_off_iterations": off_it,
                "mean_spla_on_iterations": on_it,
                "iteration_speedup_off_over_on": (off_it / on_it) if math.isfinite(off_it) and math.isfinite(on_it) and on_it > 0 else float("nan"),
                "mean_spla_off_total_ms": off_ms,
                "mean_spla_on_total_ms": on_ms,
                "time_speedup_off_over_on": (off_ms / on_ms) if math.isfinite(off_ms) and math.isfinite(on_ms) and on_ms > 0 else float("nan"),
                "mean_spla_on_setup_ms": _mean_finite(on, "setup_ms"),
                "mean_spla_on_pcg_ms": _mean_finite(on, "pcg_ms"),
                "mean_spla_on_A_app_equiv": _mean_finite(on, "A_app_equiv"),
                "mean_spla_off_A_app_equiv": _mean_finite(off, "A_app_equiv"),
                "mean_spla_on_relres": _mean_finite(on, "final_true_relres"),
                "mean_spla_off_relres": _mean_finite(off, "final_true_relres"),
                "last_spla_on_route": str(on[-1].get("route_label", "")) if on else "",
                "mean_spla_on_certified_label_ok": _mean_finite(on, "certified_label_ok"),
                "last_spla_on_certified_label_reason": str(on[-1].get("certified_label_reason", "")) if on else "",
                "mean_spla_on_admitted_rank": _mean_finite(on, "admitted_rank"),
                "mean_spla_on_interval_certified_rank": _mean_finite(on, "interval_certified_rank"),
                "mean_spla_on_ritz_admitted_rank": _mean_finite(on, "ritz_admitted_rank"),
                "variants": ",".join(sorted(variants)),
                "variant_route_counts": variant_routes,
                "mean_legacy_optimistic_iterations": _mean_finite(legacy, "pcg_iterations"),
                "mean_legacy_optimistic_total_ms": _mean_finite(legacy, "total_ms"),
                "last_legacy_optimistic_route": str(legacy[-1].get("route_label", "")) if legacy else "",
                "mean_hard_forced_iterations": _mean_finite(hard, "pcg_iterations"),
                "mean_hard_forced_total_ms": _mean_finite(hard, "total_ms"),
                "last_hard_forced_route": str(hard[-1].get("route_label", "")) if hard else "",
                "mean_mode_certified_only_iterations": _mean_finite(mode_cert, "pcg_iterations"),
                "last_mode_certified_only_route": str(mode_cert[-1].get("route_label", "")) if mode_cert else "",
                "mean_direct_factorization_total_ms": _mean_finite(direct, "total_ms"),
                "last_direct_factorization_route": str(direct[-1].get("route_label", "")) if direct else "",
            }
        )
    return out


def _frozen_summary_by_fixture(summary: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row.get("fixture", "")): dict(row) for row in summary}


def validate_frozen_lm_results(
    rows: Sequence[Dict[str, object]],
    summary: Sequence[Dict[str, object]],
    *,
    rtol: float,
) -> List[str]:
    failures: List[str] = []
    by_fixture = _frozen_summary_by_fixture(summary)
    requested_fixtures = {
        str(row.get("fixture", ""))
        for row in rows
        if str(row.get("fixture", ""))
    }
    fixture_order = [name for name in FROZEN_LM_FIXTURE_NAMES if name in requested_fixtures]
    relres_tol = max(1.0e-8, 100.0 * float(rtol))

    for fixture in fixture_order:
        row = by_fixture.get(fixture)
        if row is None:
            failures.append(f"{fixture}: missing summary row")
            continue
        route = str(row.get("last_spla_on_route", ""))
        cert_ok = _finite_or_none(row.get("mean_spla_on_certified_label_ok", None))
        on_rel = _finite_or_none(row.get("mean_spla_on_relres", None))
        off_rel = _finite_or_none(row.get("mean_spla_off_relres", None))
        on_it = _finite_or_none(row.get("mean_spla_on_iterations", None))
        off_it = _finite_or_none(row.get("mean_spla_off_iterations", None))
        admitted = _finite_or_none(row.get("mean_spla_on_admitted_rank", None))
        interval_rank = _finite_or_none(row.get("mean_spla_on_interval_certified_rank", None))

        if fixture in FROZEN_LM_LEGACY_CERT_FIXTURES and (cert_ok is None or cert_ok < 1.0):
            failures.append(
                f"{fixture}: SPLA-on route is not certified "
                f"({row.get('last_spla_on_certified_label_reason', '')})"
            )
        if on_rel is None or not math.isfinite(on_rel) or on_rel > relres_tol:
            failures.append(f"{fixture}: SPLA-on final true relres {on_rel} exceeds {relres_tol}")

        if fixture in {"exact_coincident", "near_coincident", "opposed_mirror"}:
            if route not in {"analytic_collision_balancing", "generic_ritz_balancing"}:
                failures.append(f"{fixture}: expected low-rank balancing route, got {route!r}")
            if admitted is None or admitted <= 0.0:
                failures.append(f"{fixture}: expected at least one admitted collision mode")
            if interval_rank is not None and math.isfinite(interval_rank) and interval_rank <= 0.0:
                failures.append(f"{fixture}: expected interval-certified collision modes")
            if on_it is None or off_it is None or not (on_it < off_it):
                failures.append(f"{fixture}: expected fewer SPLA-on PCG iterations than SPLA-off")
        elif fixture == "broad_ritz":
            if route not in {"generic_ritz_balancing_retry", "generic_ritz_balancing"}:
                failures.append(f"{fixture}: expected generic Ritz balancing route, got {route!r}")
            if admitted is None or admitted <= 0.0:
                failures.append(f"{fixture}: expected admitted generic Ritz modes")
            if off_rel is None or off_rel <= 1.0e-2:
                failures.append(f"{fixture}: expected stalled SPLA-off residual, got {off_rel}")
            if on_rel is None or on_rel >= max(relres_tol, 1.0e-8):
                failures.append(f"{fixture}: expected generic Ritz residual recovery, got {on_rel}")
        elif fixture == "high_damping_release":
            if route != "certified_block_base":
                failures.append(f"{fixture}: expected certified_block_base, got {route!r}")
            if admitted is not None and math.isfinite(admitted) and admitted > 0.0:
                failures.append(f"{fixture}: expected no coarse modes for certified base skip, got {admitted}")
        elif fixture == "thin_global":
            if admitted is None or admitted <= 0.0:
                failures.append(f"{fixture}: expected thin-global low-rank admission")
            if route not in {"analytic_collision_balancing", "generic_ritz_balancing", "generic_ritz_balancing_retry"}:
                failures.append(f"{fixture}: expected low-rank balancing route, got {route!r}")
        elif fixture == "localized_hard":
            hard_route = str(row.get("last_hard_forced_route", ""))
            if hard_route and not (hard_route.startswith("hard_schur") or hard_route == "hard_block_pcg"):
                failures.append(f"{fixture}: hard_forced expected hard route, got {hard_route!r}")
        elif fixture == "diffuse_broad":
            if admitted is not None and math.isfinite(admitted) and admitted > 0.0:
                failures.append(f"{fixture}: expected no admitted low-rank accelerator, got {admitted}")
            if "hard" in route:
                failures.append(f"{fixture}: unified default should not select hard route, got {route!r}")
        elif fixture == "benign_block":
            if route not in {"certified_block_base", "heuristic_block_base_fallback", "exact_block_base", "plain_pcg"}:
                failures.append(f"{fixture}: expected base route, got {route!r}")
        elif fixture == "small_direct":
            direct_route = str(row.get("last_direct_factorization_route", ""))
            if direct_route and direct_route != "direct_factorization":
                failures.append(f"{fixture}: direct_factorization expected direct route, got {direct_route!r}")

    on_rows = [row for row in rows if str(row.get("variant", "")) == "spla_on"]
    for row in on_rows:
        if str(row.get("fixture", "")) not in FROZEN_LM_LEGACY_CERT_FIXTURES:
            continue
        if not bool(row.get("certified_label_ok", False)):
            failures.append(
                f"{row.get('fixture', '<unknown>')}: uncertified SPLA-on raw row "
                f"route={row.get('route_label', '')!r} reason={row.get('certified_label_reason', '')!r}"
            )
    return failures


def _resolve_campaign_report_path(value: str, output_path: Path) -> Optional[Path]:
    text = str(value or "").strip()
    if not text:
        return None
    if text.lower() == "auto":
        return output_path.with_name(output_path.stem + "_campaign.md")
    return Path(text)


def _campaign_float(value: object, *, digits: int = 3) -> str:
    val = _finite_or_none(value)
    if val is None:
        return "n/a"
    if abs(val) >= 1.0e4 or (abs(val) > 0.0 and abs(val) < 1.0e-3):
        return f"{val:.{digits}e}"
    return f"{val:.{digits}f}"


def _campaign_gib(value: object, *, digits: int = 2) -> str:
    val = _finite_or_none(value)
    if val is None:
        return "n/a"
    return f"{val / 1024.0:.{digits}f}"


def render_campaign_report(
    *,
    command: str,
    output_path: Path,
    frozen_summary: Sequence[Dict[str, object]] = (),
    data_summary: Sequence[Dict[str, object]] = (),
    speedups: Sequence[Dict[str, object]] = (),
    frozen_assertion_mode: str = "strict",
) -> str:
    """Render route evidence and benchmark claim boundaries for review."""

    lines: List[str] = [
        "# SPLA Benchmark Campaign Report",
        "",
        "This report is produced by `examples/fitting/benchmark_direct_vs_matfree.py`.",
        "",
        "## Command",
        "",
        "```bash",
        command,
        "```",
        "",
        f"Output prefix: `{output_path.with_suffix('')}`",
        "",
        "## Claim Categories",
        "",
        "- Theorem-backed SPLA: `certified_block_base` with a valid base certificate, or "
        "`analytic_collision_balancing`, `analytic_collision_recycled_balancing`, "
        "`generic_ritz_balancing`, or `generic_ritz_balancing_retry` with current "
        "interval-certified coarse modes.",
        "- Dense-oracle validation: small-system evidence whose exact products come from "
        "dense row assembly. It can validate algebra and routes, but is not a scalable "
        "wall-clock claim.",
        "- Exact-B baseline: `exact_block_base`; this is the rank-zero segment-block "
        "preconditioner and is useful for ablations, but is not a certified coarse-space "
        "speedup by itself.",
        "- Heuristic or fallback: routes such as `heuristic_block_base_fallback`, "
        "`cost_skipped_block_base`, `cost_skipped_plain_pcg`, `no_candidate_plain_pcg`, or "
        "`geometry_preflight_plain_pcg`; these rows must "
        "not be summarized as certified SPLA speedups.",
        "- Automatic optimistic-centered SPLA: the `Matfree (automatic SPLA)` row "
        "reconsiders direct factorization, base PCG, optimistic low-rank balancing, "
        "certified mode admission, hard-block, and hard-Schur on each LM solve. "
        "Optimistic balancing is the central proposal path; the others are competing "
        "shortcuts, fallbacks, or evidence-driven escalations.",
        "- Optimistic inexact SPLA: optimistic low-rank subroutes are objective-verified "
        "LM proposals. They are valid performance evidence when accepted by the nonlinear "
        "objective controller, but they are not theorem-backed coarse-space certificates.",
        "- Unsupported: providers or residual transforms that report unavailable product, "
        "geometry, or certification reasons.",
        "",
    ]

    if frozen_summary:
        lines.extend(
            [
                "## Frozen-LM Fixtures",
                "",
                f"Frozen-LM assertions: `{str(frozen_assertion_mode)}`",
                "",
                "| Fixture | Route | Iterations off->on | Time off->on ms | Certified | Relres |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in frozen_summary:
            lines.append(
                "| {fixture} | `{route}` | {off_it}->{on_it} | {off_ms}->{on_ms} | {cert} | {relres} |".format(
                    fixture=str(row.get("fixture", "")),
                    route=str(row.get("last_spla_on_route", "")),
                    off_it=_campaign_float(row.get("mean_spla_off_iterations"), digits=1),
                    on_it=_campaign_float(row.get("mean_spla_on_iterations"), digits=1),
                    off_ms=_campaign_float(row.get("mean_spla_off_total_ms"), digits=2),
                    on_ms=_campaign_float(row.get("mean_spla_on_total_ms"), digits=2),
                    cert=_campaign_float(row.get("mean_spla_on_certified_label_ok"), digits=1),
                    relres=_campaign_float(row.get("mean_spla_on_relres"), digits=2),
                )
            )
        lines.extend(
            [
                "",
                "Frozen-LM fixtures are route, residual, and PCG-iteration checks. Their "
                "small dense kernels can be dominated by setup and Python overhead, so mixed "
                "wall-clock fixture timings are diagnostic rather than a production speedup claim.",
                "",
            ]
        )

    if data_summary:
        lines.extend(
            [
                "## Data Benchmark",
                "",
                "| Segments | Strategy | Time ms | Peak RSS GiB | Steps | PCG iters | Route status | Linear | Step | Route counts | Opt rank | Opt raw | Opt source | Cert rank | Debt req/int | Obj verified | Hard backend | Certified label |",
                "| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for row in data_summary:
            route_counts = str(row.get("spla_route_counts", "")) if _is_spla_on_case(row.get("strategy", "")) else ""
            cert = row.get("mean_spla_certified_label_ok", "")
            opt_rank = _rank_for_display(
                row,
                "mean_spla_heuristic_proposal_retained_rank",
                "mean_spla_balancing_rank",
                "mean_spla_recycled_retained_rank",
            )
            opt_raw = _rank_for_display(
                row,
                "mean_spla_heuristic_proposal_union_raw_rank",
                "mean_spla_heuristic_proposal_hygiene_cols",
                "mean_spla_broad_ritz_candidate_rank",
                "mean_spla_recycle_candidate_cols",
            )
            opt_src = _text_for_display(
                row,
                "last_spla_heuristic_proposal_retained_rank_by_source",
                "last_spla_proposal_retained_rank_by_source",
                "last_spla_proposal_raw_cols_by_source",
                "last_spla_proposal_dropped_rank_by_source",
                max_len=120,
            )
            cert_rank = _rank_for_display(
                row,
                "mean_spla_joint_projected_admitted_rank",
                "mean_spla_projected_admitted_rank",
                "mean_spla_hard_schur_sidecar_rank",
                default=0.0,
            )
            debt_req = _finite_or_none(row.get("mean_spla_residual_debt_requested", None))
            debt_int = _finite_or_none(row.get("mean_spla_residual_debt_internal", None))
            debt_txt = ""
            if debt_req is not None or debt_int is not None:
                debt_txt = f"{_campaign_float(debt_req, digits=2)}/{_campaign_float(debt_int, digits=2)}"
            backend = _text_for_display(
                row,
                "last_spla_hard_schur_principal_assembly_source",
                "last_spla_hard_route_backend_kind",
                max_len=64,
            )
            lines.append(
                "| {segments} | {label} | {time_ms} | {rss} | {steps} | {iters} | {route_status} | {linear_status} | {step_status} | {route_counts} | {opt_rank} | {opt_raw} | {opt_src} | {cert_rank} | {debt} | {objective} | {backend} | {cert} |".format(
                    segments=str(row.get("num_segments", "")),
                    label=_markdown_cell(row.get("label", row.get("strategy", ""))),
                    time_ms=_campaign_float(row.get("mean_time_to_target_ms"), digits=2),
                    rss=_campaign_gib(row.get("max_rss_peak_sampled_mb"), digits=2),
                    steps=_campaign_float(row.get("mean_steps_done"), digits=1),
                    iters=_campaign_float(row.get("mean_pcg_iterations"), digits=1),
                    route_status=_markdown_code_cell(row.get("last_spla_route_status", "")),
                    linear_status=_markdown_code_cell(row.get("last_spla_linear_status", "")),
                    step_status=_markdown_code_cell(row.get("last_spla_step_status", "")),
                    route_counts=_markdown_code_cell(route_counts),
                    opt_rank=_campaign_float(opt_rank, digits=1) if math.isfinite(opt_rank) else "",
                    opt_raw=_campaign_float(opt_raw, digits=1) if math.isfinite(opt_raw) else "",
                    opt_src=_markdown_code_cell(opt_src),
                    cert_rank=_campaign_float(cert_rank, digits=1) if math.isfinite(cert_rank) else "",
                    debt=_markdown_cell(debt_txt),
                    objective=_campaign_float(row.get("mean_spla_objective_verified_inexact_step"), digits=2),
                    backend=_markdown_code_cell(backend),
                    cert=_campaign_float(cert, digits=2) if cert != "" else "",
                )
            )
        lines.append("")

    automatic_rows = [
        dict(row)
        for row in data_summary
        if str(row.get("strategy", "")) == CASE_MATFREE_SPLA_ON
    ]
    if automatic_rows:
        lines.extend(
            [
                "## Automatic Canary Acceptance",
                "",
                "For pb011/pb029-style data canaries, this table is the first pass/fail audit: "
                "it shows whether the automatic controller used direct, optimistic balancing, "
                "base, hard-block, or Schur; whether the final linear residual was certified, "
                "forcing-satisfied, or objective-verified inexact; and whether production "
                "selected-normal products were available for hard routes.",
                "",
                "| Segments | Route status | Linear status | Step status | Route counts | Opt rank/source | Residual debt req/int | Objective verified | Selected-normal backend |",
                "| ---: | --- | --- | --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for row in automatic_rows:
            opt_rank = _rank_for_display(
                row,
                "mean_spla_heuristic_proposal_retained_rank",
                "mean_spla_balancing_rank",
                "mean_spla_recycled_retained_rank",
            )
            opt_src = _text_for_display(
                row,
                "last_spla_heuristic_proposal_retained_rank_by_source",
                "last_spla_proposal_retained_rank_by_source",
                "last_spla_proposal_raw_cols_by_source",
                "last_spla_proposal_dropped_rank_by_source",
                max_len=120,
            )
            debt_req = _finite_or_none(row.get("mean_spla_residual_debt_requested", None))
            debt_int = _finite_or_none(row.get("mean_spla_residual_debt_internal", None))
            debt_txt = ""
            if debt_req is not None or debt_int is not None:
                debt_txt = f"{_campaign_float(debt_req, digits=2)}/{_campaign_float(debt_int, digits=2)}"
            selected_backend = _text_for_display(
                row,
                "last_spla_hard_schur_principal_assembly_source",
                "last_spla_hard_route_backend_kind",
                max_len=96,
            )
            selected_batches = _finite_or_none(row.get("mean_spla_hard_route_backend_selected_normal_batches", None))
            if selected_batches is not None:
                selected_backend = f"{selected_backend or 'backend'}; selected_batches={_campaign_float(selected_batches, digits=0)}"
            lines.append(
                "| {segments} | {route_status} | {linear_status} | {step_status} | {route_counts} | {opt_rank} {opt_src} | {debt} | {objective} | {backend} |".format(
                    segments=str(row.get("num_segments", "")),
                    route_status=_markdown_code_cell(row.get("last_spla_route_status", "")),
                    linear_status=_markdown_code_cell(row.get("last_spla_linear_status", "")),
                    step_status=_markdown_code_cell(row.get("last_spla_step_status", "")),
                    route_counts=_markdown_code_cell(row.get("spla_route_counts", "")),
                    opt_rank=_campaign_float(opt_rank, digits=1) if math.isfinite(opt_rank) else "",
                    opt_src=_markdown_code_cell(opt_src),
                    debt=_markdown_cell(debt_txt),
                    objective=_campaign_float(row.get("mean_spla_objective_verified_inexact_step"), digits=2),
                    backend=_markdown_code_cell(selected_backend),
                )
            )
        lines.append("")

    hard_rows = [
        dict(row)
        for row in data_summary
        if _hard_schur_attempted_summary_row(row)
    ]
    if hard_rows:
        off_rows = {
            _hard_schur_launch_key(row): dict(row)
            for row in data_summary
            if str(row.get("strategy", "")) == CASE_MATFREE_SPLA_OFF
        }
        hard_failures = validate_hard_schur_launch_gate(data_summary)
        verdict = "launch-ready" if not hard_failures else "not launch-ready"
        lines.extend(
            [
                "## Hard-Schur Launch Gate",
                "",
                f"Verdict: `{verdict}`",
                "",
                "| Segments | Decision | Time on/off ms | First setup ms | Hard h | Sidecar r | Cache hit/miss | A apps | Schur mv | Full relres |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in hard_rows:
            key = _hard_schur_launch_key(row)
            off = off_rows.get(key, {})
            on_ms = _finite_or_none(row.get("mean_time_to_target_ms", None))
            off_ms = _finite_or_none(off.get("mean_time_to_target_ms", None)) if off else None
            if _hard_schur_declined_prebuild(row):
                decision = "declined before setup"
            elif _hard_schur_used_summary_row(row) and on_ms is not None and off_ms is not None and on_ms < off_ms:
                decision = "used and faster"
            elif _hard_schur_used_summary_row(row):
                decision = "used, not faster"
            else:
                decision = "inconclusive"
            lines.append(
                "| {segments} | {decision} | {on_ms}/{off_ms} | {setup} | {hard} | {sidecar} | {hits}/{misses} | {apps} | {schur} | {relres} |".format(
                    segments=str(row.get("num_segments", "")),
                    decision=decision,
                    on_ms=_campaign_float(on_ms, digits=2),
                    off_ms=_campaign_float(off_ms, digits=2),
                    setup=_campaign_float(row.get("mean_first_spla_total_setup_ms"), digits=2),
                    hard=_campaign_float(row.get("mean_first_spla_hard_schur_hard_parameters"), digits=0),
                    sidecar=_campaign_float(row.get("mean_first_spla_hard_schur_sidecar_rank"), digits=0),
                    hits=_campaign_float(row.get("mean_first_spla_hard_schur_cache_hits"), digits=0),
                    misses=_campaign_float(row.get("mean_first_spla_hard_schur_cache_misses"), digits=0),
                    apps=_campaign_float(row.get("mean_first_spla_hard_schur_full_A_apps"), digits=0),
                    schur=_campaign_float(row.get("mean_first_spla_hard_schur_schur_matvecs"), digits=0),
                    relres=_campaign_float(row.get("mean_first_spla_hard_schur_full_relres"), digits=2),
                )
            )
        if hard_failures:
            lines.extend(["", "Launch-gate failures:"])
            lines.extend(f"- {msg}" for msg in hard_failures)
        lines.append("")

    if speedups:
        lines.extend(
            [
                "## Speedup Table",
                "",
                "| Segments | Strategy | Speedup vs direct | Speedup vs SPLA-off | SPLA route | Route status | Linear | Step | Opt rank | Opt raw | Opt source | Debt req/int | SPLA certified |",
                "| ---: | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in speedups:
            route = str(row.get("matfree_last_spla_route_label", ""))
            opt_rank = _rank_for_display(
                row,
                "matfree_mean_spla_heuristic_proposal_retained_rank",
                "matfree_mean_spla_balancing_rank",
                "matfree_mean_spla_recycled_retained_rank",
            )
            opt_raw = _rank_for_display(
                row,
                "matfree_mean_spla_heuristic_proposal_union_raw_rank",
                "matfree_mean_spla_heuristic_proposal_hygiene_cols",
                "matfree_mean_spla_broad_ritz_candidate_rank",
                "matfree_mean_spla_recycle_candidate_cols",
            )
            opt_src = _text_for_display(
                row,
                "matfree_last_spla_heuristic_proposal_retained_rank_by_source",
                "matfree_last_spla_proposal_retained_rank_by_source",
                "matfree_last_spla_proposal_raw_cols_by_source",
                "matfree_last_spla_proposal_dropped_rank_by_source",
                max_len=120,
            )
            debt_req = _finite_or_none(row.get("matfree_mean_spla_residual_debt_requested", None))
            debt_int = _finite_or_none(row.get("matfree_mean_spla_residual_debt_internal", None))
            debt_txt = ""
            if debt_req is not None or debt_int is not None:
                debt_txt = f"{_campaign_float(debt_req, digits=2)}/{_campaign_float(debt_int, digits=2)}"
            lines.append(
                "| {segments} | {label} | {speed} | {off_speed} | {route} | {route_status} | {linear_status} | {step_status} | {opt_rank} | {opt_raw} | {opt_src} | {debt} | {cert} |".format(
                    segments=str(row.get("num_segments", "")),
                    label=_markdown_cell(row.get("label", row.get("strategy", ""))),
                    speed=_campaign_float(row.get("time_to_target_speedup_vs_direct"), digits=2),
                    off_speed=_campaign_float(row.get("time_to_target_speedup_vs_spla_off"), digits=2),
                    route=_markdown_code_cell(route),
                    route_status=_markdown_code_cell(row.get("matfree_last_spla_route_status", "")),
                    linear_status=_markdown_code_cell(row.get("matfree_last_spla_linear_status", "")),
                    step_status=_markdown_code_cell(row.get("matfree_last_spla_step_status", "")),
                    opt_rank=_campaign_float(opt_rank, digits=1) if math.isfinite(opt_rank) else "",
                    opt_raw=_campaign_float(opt_raw, digits=1) if math.isfinite(opt_raw) else "",
                    opt_src=_markdown_code_cell(opt_src),
                    debt=_markdown_cell(debt_txt),
                    cert=_campaign_float(row.get("matfree_mean_spla_certified_label_ok"), digits=2),
                )
            )
        lines.append("")

    lines.extend(
        [
            "## Promotion Rule",
            "",
            "A theorem-backed SPLA speed claim requires certified route evidence, reduced "
            "PCG iterations against SPLA-off on the same problem, and lower time-to-target "
            "under the same pinned thread settings. An optimistic-inexact SPLA performance "
            "claim instead requires objective-verified accepted LM steps, honest non-certified "
            "residual status labels, and lower time-to-target against the relevant direct and "
            "SPLA-off baselines. Otherwise the result remains a route/algebra diagnostic or "
            "fallback baseline.",
            "",
        ]
    )
    return "\n".join(lines)


def write_campaign_report(
    path: Path,
    *,
    command: str,
    output_path: Path,
    frozen_summary: Sequence[Dict[str, object]] = (),
    data_summary: Sequence[Dict[str, object]] = (),
    speedups: Sequence[Dict[str, object]] = (),
    frozen_assertion_mode: str = "strict",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = render_campaign_report(
        command=command,
        output_path=output_path,
        frozen_summary=frozen_summary,
        data_summary=data_summary,
        speedups=speedups,
        frozen_assertion_mode=frozen_assertion_mode,
    )
    path.write_text(text, encoding="utf-8")


def _resolve_frozen_lm_fixtures(args: argparse.Namespace) -> List[str]:
    names = list(getattr(args, "frozen_lm_fixtures", []) or [])
    if bool(getattr(args, "frozen_lm_only", False)) and not names:
        names = ["all"]
    if "all" in names:
        return list(FROZEN_LM_FIXTURE_NAMES)
    seen = set()
    out = []
    for name in names:
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def _resolve_frozen_lm_variants(args: argparse.Namespace) -> List[str]:
    names = list(getattr(args, "frozen_lm_variants", []) or [])
    if not names:
        names = list(FROZEN_LM_DEFAULT_VARIANTS)
    if "all" in names:
        return list(FROZEN_LM_VARIANT_NAMES)
    seen = set()
    out: List[str] = []
    for name in names:
        if name not in seen:
            out.append(str(name))
            seen.add(str(name))
    return out


def run_frozen_lm_fixtures(
    *,
    fixture_names: Sequence[str],
    variants: Sequence[str],
    repeats: int,
    n: int,
    rtol: float,
    base_maxit: int,
    coarse_rank_cap: int,
    global_candidate_rank_cap: int,
    ritz_max_a_apps: int,
    ritz_setup_ms_budget: float,
    assertion_mode: str,
    output_path: Path,
    device: torch.device,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    repeats = max(1, int(repeats))
    n = max(8, int(n))
    print("\nFrozen-LM SPLA fixtures:")
    print(f"  fixtures: {', '.join(fixture_names)}")
    print(f"  variants: {', '.join(variants)}")
    print(f"  n={n}, repeats={repeats}, rtol={float(rtol):.1e}")
    print(f"  assertions={str(assertion_mode)}")
    for name in fixture_names:
        for rep in range(repeats):
            problem = _make_frozen_lm_problem(name, n=n, repeat=rep, device=device)
            maxit = min(max(1, int(base_maxit)), int(problem["default_maxit"]))
            for variant in variants:
                rows.append(
                    _run_frozen_lm_variant(
                        problem,
                        variant=variant,
                        repeat=rep,
                        rtol=float(rtol),
                        maxit=maxit,
                        coarse_rank_cap=int(problem.get("rank_cap", coarse_rank_cap) or coarse_rank_cap),
                        global_candidate_rank_cap=max(
                            int(problem.get("rank_cap", coarse_rank_cap) or coarse_rank_cap),
                            int(global_candidate_rank_cap),
                        ),
                        ritz_max_a_apps=int(ritz_max_a_apps),
                        ritz_setup_ms_budget=float(ritz_setup_ms_budget),
                    )
                )
    summary = _summarize_frozen_lm_rows(rows)
    failures = validate_frozen_lm_results(rows, summary, rtol=float(rtol))
    if failures and str(assertion_mode) != "off":
        msg = "Frozen-LM SPLA fixture assertion failures:\n  " + "\n  ".join(failures)
        if str(assertion_mode) == "strict":
            raise RuntimeError(msg)
        print(msg)
    raw_csv = output_path.with_name(output_path.stem + "_frozen_lm.csv")
    summary_csv = output_path.with_name(output_path.stem + "_frozen_lm_summary.csv")
    write_csv(raw_csv, rows, fieldnames=FROZEN_LM_FIELDNAMES)
    write_csv(
        summary_csv,
        summary,
        fieldnames=[
            "fixture",
            "fixture_expected",
            "n",
            "mean_spla_off_iterations",
            "mean_spla_on_iterations",
            "iteration_speedup_off_over_on",
            "mean_spla_off_total_ms",
            "mean_spla_on_total_ms",
            "time_speedup_off_over_on",
            "mean_spla_on_setup_ms",
            "mean_spla_on_pcg_ms",
            "mean_spla_on_A_app_equiv",
            "mean_spla_off_A_app_equiv",
            "mean_spla_on_relres",
            "mean_spla_off_relres",
            "last_spla_on_route",
            "mean_spla_on_certified_label_ok",
            "last_spla_on_certified_label_reason",
            "mean_spla_on_admitted_rank",
            "mean_spla_on_interval_certified_rank",
            "mean_spla_on_ritz_admitted_rank",
            "variants",
            "variant_route_counts",
            "mean_legacy_optimistic_iterations",
            "mean_legacy_optimistic_total_ms",
            "last_legacy_optimistic_route",
            "mean_hard_forced_iterations",
            "mean_hard_forced_total_ms",
            "last_hard_forced_route",
            "mean_mode_certified_only_iterations",
            "last_mode_certified_only_route",
            "mean_direct_factorization_total_ms",
            "last_direct_factorization_route",
        ],
    )
    for row in summary:
        print(
            f"  {row['fixture']:<22} route={row['last_spla_on_route']:<32} "
            f"iters {float(row['mean_spla_off_iterations']):.1f}->{float(row['mean_spla_on_iterations']):.1f} "
            f"({float(row['iteration_speedup_off_over_on']):.2f}x), "
            f"time {float(row['mean_spla_off_total_ms']):.2f}->{float(row['mean_spla_on_total_ms']):.2f} ms "
            f"({float(row['time_speedup_off_over_on']):.2f}x), "
            f"relres={float(row['mean_spla_on_relres']):.2e}"
        )
    print(f"Frozen-LM CSV:         {raw_csv}")
    print(f"Frozen-LM summary CSV: {summary_csv}")
    return rows, summary


def plot_results(
    *,
    summary: Sequence[Dict[str, object]],
    speedups: Sequence[Dict[str, object]],
    output_path: Path,
    title_suffix: str,
    dpi: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "font.size": 11,
        }
    )

    palette = {
        STRATEGY_DIRECT: "#C74B36",
        CASE_MATFREE_SPLA_STRICT: "#136F63",
        CASE_MATFREE_OPTIMISTIC_INEXACT: "#7A4CC2",
        CASE_MATFREE_SPLA_ON: "#7A4CC2",
        CASE_MATFREE_SPLA_OFF: "#2E86AB",
        STRATEGY_MATFREE: "#136F63",
    }
    marker = {
        STRATEGY_DIRECT: "o",
        CASE_MATFREE_SPLA_STRICT: "s",
        CASE_MATFREE_OPTIMISTIC_INEXACT: "D",
        CASE_MATFREE_SPLA_ON: "D",
        CASE_MATFREE_SPLA_OFF: "^",
        STRATEGY_MATFREE: "s",
    }

    fig = plt.figure(figsize=(7.0, 7.4))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.28)
    ax_time = fig.add_subplot(grid[0])
    ax_speed = fig.add_subplot(grid[1])

    strategy_rows: Dict[str, List[Dict[str, object]]] = {}
    all_params = set()
    for row in summary:
        strategy = str(row["strategy"])
        strategy_rows.setdefault(strategy, []).append(dict(row))
        all_params.add(int(row["parameter_count"]))

    ordered_strategies = [case for case in CASE_ORDER if case in strategy_rows]
    ordered_strategies.extend(sorted(set(strategy_rows) - set(ordered_strategies)))

    for strategy in ordered_strategies:
        rows = sorted(strategy_rows.get(strategy, []), key=lambda r: int(r["parameter_count"]))
        rows = [row for row in rows if math.isfinite(float(row["mean_time_to_target_ms"]))]
        if not rows:
            continue
        x = np.asarray([int(r["parameter_count"]) for r in rows], dtype=np.float64)
        y = np.asarray([float(r["mean_time_to_target_ms"]) for r in rows], dtype=np.float64)
        s = np.asarray([float(r["std_time_to_target_ms"]) for r in rows], dtype=np.float64)
        y_plot = np.clip(y, a_min=1e-6, a_max=None)
        label = str(rows[0]["label"])

        ax_time.plot(
            x,
            y_plot,
            marker=marker.get(strategy, "o"),
            markersize=6,
            linewidth=2.1,
            label=label,
            color=palette.get(strategy, "#555555"),
        )
        lower = np.clip(y_plot - np.nan_to_num(s, nan=0.0), a_min=1e-6, a_max=None)
        upper = np.clip(y_plot + np.nan_to_num(s, nan=0.0), a_min=1e-6, a_max=None)
        ax_time.fill_between(x, lower, upper, color=palette.get(strategy, "#555555"), alpha=0.12)

    ax_time.set_yscale("log")
    ax_time.set_title("Time to chosen target loss")
    ax_time.set_ylabel("Time to target loss (ms)")
    if all_params:
        ax_time.set_xticks(sorted(all_params))
    ax_time.legend(frameon=True, framealpha=0.95, fontsize=9, loc="upper left")
    ax_time.grid(True, which="both", alpha=0.25)

    speed_rows: Dict[str, List[Dict[str, object]]] = {}
    for row in speedups:
        speed_rows.setdefault(str(row["strategy"]), []).append(dict(row))

    if speed_rows:
        ordered_speed = [case for case in CASE_ORDER if case in speed_rows]
        ordered_speed.extend(sorted(set(speed_rows) - set(ordered_speed)))
        finite_speed_values: List[float] = []
        plotted_speed = False
        for strategy in ordered_speed:
            rows = sorted(speed_rows[strategy], key=lambda r: int(r["parameter_count"]))
            rows = [row for row in rows if math.isfinite(float(row["time_to_target_speedup_vs_direct"]))]
            if not rows:
                continue
            x = np.asarray([int(r["parameter_count"]) for r in rows], dtype=np.float64)
            y = np.asarray([float(r["time_to_target_speedup_vs_direct"]) for r in rows], dtype=np.float64)
            finite_speed_values.extend(float(v) for v in y if math.isfinite(float(v)))
            label = str(rows[0]["label"])
            ax_speed.plot(
                x,
                y,
                marker=marker.get(strategy, "D"),
                markersize=6,
                linewidth=2.3,
                label=f"{label} speedup",
                color=palette.get(strategy, "#555555"),
            )
            plotted_speed = True
            for xi, yi in zip(x, y):
                ax_speed.text(xi, yi + 0.03, f"{yi:.2f}x", ha="center", va="bottom", fontsize=8, color="#1F1F1F")
        if finite_speed_values:
            max_speed = max([1.1] + finite_speed_values)
            ax_speed.set_ylim(0.0, max(1.25, max_speed * 1.20))
        if plotted_speed:
            ax_speed.legend(frameon=True, framealpha=0.95, fontsize=9, loc="upper left")

    ax_speed.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0)
    ax_speed.set_title("Matfree time-to-target vs direct")
    ax_speed.set_ylabel("Time-to-target speedup")
    ax_speed.set_xlabel("Trainable parameters")
    if all_params:
        ax_speed.set_xticks(sorted(all_params))
    ax_speed.grid(True, axis="y", alpha=0.25)

    del title_suffix
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def read_summary_csv(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parsed: Dict[str, object] = {
                "num_segments": int(row["num_segments"]),
                "parameter_count": int(row["parameter_count"]),
                "strategy": row["strategy"],
                "label": row["label"],
                "mean_time_to_target_ms": float(row["mean_time_to_target_ms"]),
                "std_time_to_target_ms": float(row["std_time_to_target_ms"]),
                "median_time_to_target_ms": float(row["median_time_to_target_ms"]),
                "min_time_to_target_ms": float(row["min_time_to_target_ms"]),
                "max_time_to_target_ms": float(row["max_time_to_target_ms"]),
                "n_samples": int(row["n_samples"]),
                "n_reached": int(row["n_reached"]),
                "success_rate": float(row["success_rate"]),
                "mean_elapsed_ms": float(row["mean_elapsed_ms"]),
                "mean_steps_done": float(row["mean_steps_done"]),
                "mean_target_loss": float(row["mean_target_loss"]),
                "mean_final_loss": float(row["mean_final_loss"]),
                "mean_pcg_iterations": float(row["mean_pcg_iterations"]),
                "mean_matfree_hvp_count": float(row["mean_matfree_hvp_count"]),
            }
            for key, value in row.items():
                if key in parsed:
                    continue
                text = "" if value is None else str(value)
                if text == "":
                    parsed[key] = ""
                    continue
                try:
                    parsed[key] = float(text)
                except ValueError:
                    parsed[key] = text
            rows.append(parsed)
    return rows


def _batch_to_device(batch, device: torch.device):
    if torch.is_tensor(batch):
        return batch.to(device=device, dtype=dtype)
    if isinstance(batch, (tuple, list)):
        return tuple(_batch_to_device(x, device) for x in batch)
    return batch


def _collect_loader_data_for_canonical(dataloader: torch.utils.data.DataLoader, device: torch.device):
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    sigmas: List[torch.Tensor] = []
    saw_sigma = False
    for batch in dataloader:
        batch = _batch_to_device(batch, device)
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError("canonical initialization expects dataloader batches shaped (x, y[, sigma])")
        xs.append(batch[0])
        ys.append(batch[1])
        if len(batch) >= 3 and batch[2] is not None:
            saw_sigma = True
            sigmas.append(batch[2])
    if not xs:
        raise ValueError("canonical initialization received an empty dataloader")
    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    y_sigma = torch.cat(sigmas, dim=0) if saw_sigma and len(sigmas) == len(xs) else None
    return x, y, y_sigma


def _apply_canonical_init_to_standalone_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    *,
    device: torch.device,
    num_segments: int,
) -> None:
    target = getattr(model, "base_model", model)
    if not hasattr(target, "canonical_init_greedy"):
        raise AttributeError(f"{type(target).__name__} does not support canonical_init_greedy")
    x, y, y_sigma = _collect_loader_data_for_canonical(dataloader, device)
    target.canonical_init_greedy(
        x,
        y,
        y_sigma,
        segments=list(range(int(num_segments))),
        affine_first=bool(CANONICAL_INIT_CONFIG["canonical_init_affine_first"]),
        ridge=float(CANONICAL_INIT_CONFIG["canonical_init_ridge"]),
        bias_mode=str(CANONICAL_INIT_CONFIG["canonical_init_bias_mode"]),
        orthogonalize=bool(CANONICAL_INIT_CONFIG["canonical_init_orthogonalize"]),
        update_seed=False,
        collect_metrics=False,
    )


def _time_repeated(device: torch.device, fn, repeats: int) -> float:
    repeats = max(1, int(repeats))
    sync_if_needed(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync_if_needed(device)
    return 1000.0 * (time.perf_counter() - t0) / repeats


def run_product_microbenchmark(
    *,
    num_segments: Sequence[int],
    ranks: Sequence[int],
    repeats: int,
    nx: int,
    ny: int,
    seg_width: int,
    model_scale: float,
    canonical_init: bool,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    enable_linalg_checks: bool,
    spla_enable_below_lambda: float,
    spla_generic_ritz_fallback: bool,
    spla_recycle_enable: bool,
    spla_coarse_rank_cap: int,
    spla_global_candidate_rank_cap: int,
    spla_collision_radius: float,
    spla_collision_proposal_enable: bool,
    spla_collision_proposal_topk: int,
    spla_collision_proposal_budget: int,
    spla_collision_proposal_exact_nmax: int,
    spla_collision_proposal_projection_count: int,
    spla_collision_proposal_projection_window: int,
    spla_collision_proposal_radius_guard: float,
    spla_no_candidate_cooldown: int,
    spla_exact_block_max_parameters: int,
    spla_exact_block_setup_ms_budget: float,
    spla_native_exact_products_enable: bool,
    spla_dense_oracle_enable: bool,
    spla_unified_controller_enable: bool,
    spla_direct_factorization_enable: bool,
    spla_direct_nmax: int,
    spla_base_pilot_enable: bool,
    spla_base_pilot_iters: int,
    spla_optimistic_enable: bool,
    spla_optimistic_proposal_recycle_enable: bool,
    spla_optimistic_bootstrap_steps: int,
    spla_optimistic_one_step_enable: bool,
    spla_optimistic_race_enable: bool,
    spla_optimistic_race_iters: int,
    spla_optimistic_hysteresis: float,
    spla_optimistic_on_lease: int,
    spla_optimistic_off_cooldown: int,
    spla_optimistic_off_cooldown_max: int,
    spla_optimistic_cooldown_break_base_iters: int,
    spla_optimistic_watchdog_enable: bool,
    spla_optimistic_watchdog_iters: int,
    spla_optimistic_watchdog_slack: float,
    spla_optimistic_actual_iter_slack: float,
    spla_optimistic_legacy_budget_enable: bool,
    spla_optimistic_inexact_forcing_enable: bool,
    spla_optimistic_inexact_rtol: float,
    spla_optimistic_require_internal_residual: bool,
    spla_projected_salvage_enable: bool,
    spla_projected_salvage_rank_cap: int,
    spla_projected_salvage_min_rel_decrease: float,
    spla_generic_ritz_max_a_apps: int,
    spla_generic_ritz_setup_ms_budget: float,
    output_path: Path,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    ranks_clean = _clean_segment_list(ranks, name="--microbenchmark-ranks")
    repeats = max(1, int(repeats))
    spla_spec = certified_spla_spec()

    print("\nProduct microbenchmark:")
    print(f"  repeats per product: {repeats}")
    print(f"  matmat ranks: {ranks_clean}")

    for nseg in num_segments:
        torch.manual_seed(100000 + int(nseg))
        np.random.seed((100000 + int(nseg)) % (2**32 - 1))
        model = build_segmented_model(
            num_segments=int(nseg),
            nx=nx,
            ny=ny,
            seg_width=seg_width,
            model_scale=model_scale,
            device=device,
        )
        if bool(canonical_init):
            _apply_canonical_init_to_standalone_model(
                model,
                train_loader,
                device=device,
                num_segments=int(nseg),
            )
        provider = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(int(nseg)),
            block_size_target=None,
        )
        batch = _batch_to_device(next(iter(train_loader)), device)
        cache = provider.build_cache(batch)
        matfree = MatFreeJTJ(
            cache,
            provider,
            residual_fn=None,
            out_dim=0,
            dtype=dtype,
            dimension_map=getattr(model, "all_dimension_map", None),
            global_map=getattr(model, "all_global_map", None),
        )
        P = int(matfree.shape[0])
        D = torch.ones(P, device=device, dtype=dtype)
        Aop = DampedJTJ(matfree, 1e-3, D)
        v = torch.randn(P, device=device, dtype=dtype)
        _ = Aop.matvec(v)
        scalar_ms = _time_repeated(device, lambda: Aop.matvec(v), repeats)
        rows.append(
            {
                "num_segments": int(nseg),
                "parameter_count": P,
                "kind": "matvec",
                "num_threads": int(torch.get_num_threads()),
                "interop_threads": int(torch.get_num_interop_threads()),
                "canonical_init": bool(canonical_init),
                "rank": 1,
                "repeats": repeats,
                "mean_ms": scalar_ms,
                "speedup_vs_scalar_loop": 1.0,
                "pcg_iterations": "",
                "hvp_count": "",
                "matvec_calls": "",
                "matmat_calls": "",
                "spla_pcg_ms": "",
                "spla_quality_probe_ms": "",
                "spla_enable_effective": "",
                "spla_lambda_gate_threshold": "",
                "spla_lambda_gate_reason": "",
                "lambda_before": "",
                "lambda_after": "",
            }
        )

        rank_lines: List[str] = []
        for rank in ranks_clean:
            V = torch.randn(P, int(rank), device=device, dtype=dtype)
            _ = Aop.matmat(V)
            mm_ms = _time_repeated(device, lambda V=V: Aop.matmat(V), repeats)
            speedup = (float(rank) * scalar_ms / mm_ms) if mm_ms > 0.0 else float("inf")
            rows.append(
                {
                    "num_segments": int(nseg),
                    "parameter_count": P,
                    "kind": "matmat",
                    "num_threads": int(torch.get_num_threads()),
                    "interop_threads": int(torch.get_num_interop_threads()),
                    "canonical_init": bool(canonical_init),
                    "rank": int(rank),
                    "repeats": repeats,
                    "mean_ms": mm_ms,
                    "speedup_vs_scalar_loop": speedup,
                    "pcg_iterations": "",
                    "hvp_count": "",
                    "matvec_calls": "",
                    "matmat_calls": "",
                    "spla_pcg_ms": "",
                    "spla_quality_probe_ms": "",
                    "spla_enable_effective": "",
                    "spla_lambda_gate_threshold": "",
                    "spla_lambda_gate_reason": "",
                    "lambda_before": "",
                    "lambda_after": "",
                }
            )
            rank_lines.append(f"rank{int(rank)}={mm_ms:.3f} ms ({speedup:.2f}x)")

        spla_times: List[float] = []
        spla_iters: List[float] = []
        spla_hvps: List[float] = []
        spla_matvec_calls: List[float] = []
        spla_matmat_calls: List[float] = []
        spla_pcg_ms: List[float] = []
        spla_probe_ms: List[float] = []
        spla_effective: List[float] = []
        spla_lam_before: List[float] = []
        spla_lam_after: List[float] = []
        spla_gate_reasons: List[str] = []
        for rep in range(repeats):
            torch.manual_seed(200000 + 1000 * rep + int(nseg))
            np.random.seed((200000 + 1000 * rep + int(nseg)) % (2**32 - 1))
            opt = build_optimizer(
                strategy=STRATEGY_MATFREE,
                spla=True,
                canonical_init=canonical_init,
                enable_linalg_checks=enable_linalg_checks,
                num_segments=int(nseg),
                nx=nx,
                ny=ny,
                seg_width=seg_width,
                model_scale=model_scale,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                spla_generic_ritz_fallback=bool(spla_generic_ritz_fallback),
                spla_recycle_enable=bool(spla_recycle_enable),
                spla_coarse_rank_cap=int(spla_coarse_rank_cap),
                spla_global_candidate_rank_cap=int(spla_global_candidate_rank_cap),
                spla_collision_radius=float(spla_collision_radius),
                spla_collision_proposal_enable=bool(spla_collision_proposal_enable),
                spla_collision_proposal_topk=int(spla_collision_proposal_topk),
                spla_collision_proposal_budget=int(spla_collision_proposal_budget),
                spla_collision_proposal_exact_nmax=int(spla_collision_proposal_exact_nmax),
                spla_collision_proposal_projection_count=int(spla_collision_proposal_projection_count),
                spla_collision_proposal_projection_window=int(spla_collision_proposal_projection_window),
                spla_collision_proposal_radius_guard=float(spla_collision_proposal_radius_guard),
                spla_no_candidate_cooldown=int(spla_no_candidate_cooldown),
                spla_exact_block_max_parameters=int(spla_exact_block_max_parameters),
                spla_exact_block_setup_ms_budget=float(spla_exact_block_setup_ms_budget),
                spla_native_exact_products_enable=bool(spla_native_exact_products_enable),
                spla_dense_oracle_enable=bool(spla_dense_oracle_enable),
                spla_unified_controller_enable=bool(spla_unified_controller_enable),
                spla_direct_factorization_enable=bool(spla_direct_factorization_enable),
                spla_direct_nmax=int(spla_direct_nmax),
                spla_base_pilot_enable=bool(spla_base_pilot_enable),
                spla_base_pilot_iters=int(spla_base_pilot_iters),
                spla_optimistic_enable=bool(spla_optimistic_enable),
                spla_optimistic_proposal_recycle_enable=bool(spla_optimistic_proposal_recycle_enable),
                spla_optimistic_bootstrap_steps=int(spla_optimistic_bootstrap_steps),
                spla_optimistic_one_step_enable=bool(spla_optimistic_one_step_enable),
                spla_optimistic_race_enable=bool(spla_optimistic_race_enable),
                spla_optimistic_race_iters=int(spla_optimistic_race_iters),
                spla_optimistic_hysteresis=float(spla_optimistic_hysteresis),
                spla_optimistic_on_lease=int(spla_optimistic_on_lease),
                spla_optimistic_off_cooldown=int(spla_optimistic_off_cooldown),
                spla_optimistic_off_cooldown_max=int(spla_optimistic_off_cooldown_max),
                spla_optimistic_cooldown_break_base_iters=int(spla_optimistic_cooldown_break_base_iters),
                spla_optimistic_watchdog_enable=bool(spla_optimistic_watchdog_enable),
                spla_optimistic_watchdog_iters=int(spla_optimistic_watchdog_iters),
                spla_optimistic_watchdog_slack=float(spla_optimistic_watchdog_slack),
                spla_optimistic_actual_iter_slack=float(spla_optimistic_actual_iter_slack),
                spla_optimistic_legacy_budget_enable=bool(spla_optimistic_legacy_budget_enable),
                spla_optimistic_inexact_forcing_enable=bool(spla_optimistic_inexact_forcing_enable),
                spla_optimistic_inexact_rtol=float(spla_optimistic_inexact_rtol),
                spla_optimistic_require_internal_residual=bool(spla_optimistic_require_internal_residual),
                spla_projected_salvage_enable=bool(spla_projected_salvage_enable),
                spla_projected_salvage_rank_cap=int(spla_projected_salvage_rank_cap),
                spla_projected_salvage_min_rel_decrease=float(spla_projected_salvage_min_rel_decrease),
                spla_generic_ritz_max_a_apps=int(spla_generic_ritz_max_a_apps),
                spla_generic_ritz_setup_ms_budget=float(spla_generic_ritz_setup_ms_budget),
                spla_hard_schur_enable=False,
                spla_hard_block_enable=False,
            )
            lam_before = _state_float(opt.state, "lam")
            spla_enabled, gate_reason = _apply_spla_lambda_gate(
                opt,
                spla_spec,
                lam_before,
                float(spla_enable_below_lambda),
            )
            sync_if_needed(device)
            t0 = time.perf_counter()
            opt.step()
            sync_if_needed(device)
            spla_times.append(1000.0 * (time.perf_counter() - t0))
            state = opt.state
            spla_effective.append(1.0 if bool(spla_enabled) else 0.0)
            spla_lam_before.append(float(lam_before))
            spla_lam_after.append(_state_float(state, "lam"))
            spla_gate_reasons.append(str(gate_reason))
            spla_iters.append(float(state.get("lm_matfree_pcg_iterations_last", float("nan"))))
            spla_hvps.append(float(state.get("lm_matfree_hvp_count_last", float("nan"))))
            spla_matvec_calls.append(float(state.get("lm_matfree_matvec_calls_last", float("nan"))))
            spla_matmat_calls.append(float(state.get("lm_matfree_matmat_calls_last", float("nan"))))
            spla_pcg_ms.append(float(state.get("spla_pcg_ms_last", float("nan"))))
            spla_probe_ms.append(float(state.get("spla_quality_probe_ms_last", float("nan"))))
            del opt

        rows.append(
            {
                "num_segments": int(nseg),
                "parameter_count": P,
                "kind": "spla_step",
                "num_threads": int(torch.get_num_threads()),
                "interop_threads": int(torch.get_num_interop_threads()),
                "canonical_init": bool(canonical_init),
                "rank": "",
                "repeats": repeats,
                "mean_ms": float(np.nanmean(spla_times)) if spla_times else float("nan"),
                "speedup_vs_scalar_loop": "",
                "pcg_iterations": float(np.nanmean(spla_iters)) if spla_iters else float("nan"),
                "hvp_count": float(np.nanmean(spla_hvps)) if spla_hvps else float("nan"),
                "matvec_calls": float(np.nanmean(spla_matvec_calls)) if spla_matvec_calls else float("nan"),
                "matmat_calls": float(np.nanmean(spla_matmat_calls)) if spla_matmat_calls else float("nan"),
                "spla_pcg_ms": float(np.nanmean(spla_pcg_ms)) if spla_pcg_ms else float("nan"),
                "spla_quality_probe_ms": float(np.nanmean(spla_probe_ms)) if spla_probe_ms else float("nan"),
                "spla_enable_effective": float(np.nanmean(spla_effective)) if spla_effective else float("nan"),
                "spla_lambda_gate_threshold": float(spla_enable_below_lambda),
                "spla_lambda_gate_reason": ";".join(sorted(set(spla_gate_reasons))),
                "lambda_before": float(np.nanmean(spla_lam_before)) if spla_lam_before else float("nan"),
                "lambda_after": float(np.nanmean(spla_lam_after)) if spla_lam_after else float("nan"),
            }
        )

        spla_enabled_reps = int(np.nansum(spla_effective)) if spla_effective else 0
        print(
            f"  segments={int(nseg):>4} | P={P:>6} | "
            f"matvec={scalar_ms:.3f} ms | {', '.join(rank_lines)} | "
            f"SPLA step={float(np.nanmean(spla_times)):.3f} ms "
            f"(enabled {spla_enabled_reps}/{repeats})"
        )

    micro_csv = output_path.with_name(output_path.stem + "_microbench.csv")
    write_csv(
        micro_csv,
        rows,
        fieldnames=[
            "num_segments",
            "parameter_count",
            "kind",
            "num_threads",
            "interop_threads",
            "canonical_init",
            "rank",
            "repeats",
            "mean_ms",
            "speedup_vs_scalar_loop",
            "pcg_iterations",
            "hvp_count",
            "matvec_calls",
            "matmat_calls",
            "spla_pcg_ms",
            "spla_quality_probe_ms",
            "spla_enable_effective",
            "spla_lambda_gate_threshold",
            "spla_lambda_gate_reason",
            "lambda_before",
            "lambda_after",
        ],
    )
    print(f"Microbenchmark CSV: {micro_csv}")
    return rows


def run_thread_sweep(args: argparse.Namespace, output_path: Path) -> None:
    script = Path(__file__).resolve()
    combined_rows: List[Dict[str, object]] = []
    fieldnames = [
        "num_segments",
        "parameter_count",
        "kind",
        "num_threads",
        "interop_threads",
        "canonical_init",
        "rank",
        "repeats",
        "mean_ms",
        "speedup_vs_scalar_loop",
        "pcg_iterations",
        "hvp_count",
        "matvec_calls",
        "matmat_calls",
        "spla_pcg_ms",
        "spla_quality_probe_ms",
        "spla_enable_effective",
        "spla_lambda_gate_threshold",
        "spla_lambda_gate_reason",
        "lambda_before",
        "lambda_after",
    ]

    for n in _clean_segment_list(args.thread_sweep, name="--thread-sweep"):
        child_output = output_path.with_name(f"{output_path.stem}_threads{int(n)}{output_path.suffix}")
        cmd = [
            sys.executable,
            str(script),
            "--filepath",
            str(args.filepath),
            "--num-segments",
            *[str(v) for v in args.num_segments],
            "--seg-width",
            str(args.seg_width),
            "--train-size",
            str(args.train_size),
            "--val-size",
            str(args.val_size),
            "--batch-size",
            str(args.batch_size),
            "--model-scale",
            str(args.model_scale),
            "--seed",
            str(args.seed),
            "--output",
            str(child_output),
            "--num-threads",
            str(int(n)),
            "--interop-threads",
            str(args.interop_threads),
            "--microbenchmark-only",
            "--microbenchmark-repeats",
            str(args.microbenchmark_repeats),
            "--microbenchmark-ranks",
            *[str(v) for v in args.microbenchmark_ranks],
            "--spla-coarse-rank-cap",
            str(args.spla_coarse_rank_cap),
            "--spla-global-candidate-rank-cap",
            str(args.spla_global_candidate_rank_cap),
            "--spla-enable-below-lambda",
            str(args.spla_enable_below_lambda),
        "--spla-collision-radius",
        str(args.spla_collision_radius),
        "--spla-exact-block-max-parameters",
        str(args.spla_exact_block_max_parameters),
        "--spla-exact-block-setup-ms-budget",
        str(args.spla_exact_block_setup_ms_budget),
        "--spla-generic-ritz-max-a-apps",
        str(args.spla_generic_ritz_max_a_apps),
            "--spla-generic-ritz-setup-ms-budget",
            str(args.spla_generic_ritz_setup_ms_budget),
        ]
        if not bool(args.canonical_init):
            cmd.append("--no-canonical-init")
        if bool(args.enable_linalg_checks):
            cmd.append("--enable-linalg-checks")
        if bool(args.allow_inexact_spla_blocks):
            cmd.append("--allow-inexact-spla-blocks")
        if bool(args.spla_generic_ritz_fallback):
            cmd.append("--spla-generic-ritz-fallback")
        if bool(args.spla_recycle_enable):
            cmd.append("--spla-recycle-enable")
        if bool(args.spla_legacy_optimistic_low_rank):
            cmd.append("--spla-legacy-optimistic-low-rank")
        if bool(args.disable_spla_native_exact_products):
            cmd.append("--disable-spla-native-exact-products")
        if bool(args.spla_dense_oracle):
            cmd.append("--spla-dense-oracle")
        print(f"\nThread sweep subprocess: intra={int(n)}, interop={int(args.interop_threads)}")
        subprocess.run(cmd, cwd=str(Path.cwd()), check=True)

        child_csv = child_output.with_name(child_output.stem + "_microbench.csv")
        with child_csv.open(newline="") as fh:
            combined_rows.extend(dict(row) for row in csv.DictReader(fh))

    sweep_csv = output_path.with_name(output_path.stem + "_thread_sweep.csv")
    write_csv(sweep_csv, combined_rows, fieldnames=fieldnames)
    print(f"\nThread sweep CSV: {sweep_csv}")


def _pin_threads(intra: int, interop: int) -> None:
    intra = max(1, int(intra))
    interop = max(1, int(interop))
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(intra)
    torch.set_num_threads(intra)
    try:
        torch.set_num_interop_threads(interop)
    except RuntimeError as exc:
        print(f"Warning: could not set torch inter-op threads to {interop}: {exc}")
    print(
        "Pinned CPU threads: "
        f"intra={intra} (torch.get_num_threads()={torch.get_num_threads()}), "
        f"interop={interop} (torch.get_num_interop_threads()={torch.get_num_interop_threads()}); "
        f"pre-import env intra={_PREIMPORT_THREADS[0]}, interop={_PREIMPORT_THREADS[1]}"
    )


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    campaign_report_path = _resolve_campaign_report_path(str(args.campaign_report), output_path)
    campaign_command = "python " + " ".join(shlex.quote(arg) for arg in sys.argv)

    if args.thread_sweep:
        run_thread_sweep(args, output_path)
        return

    if not args.plot_only or args.microbenchmark_only:
        _pin_threads(args.num_threads, args.interop_threads)

    if args.plot_only and not args.microbenchmark_only:
        summary_csv = output_path.with_suffix(".csv")
        if not summary_csv.exists():
            raise FileNotFoundError(f"--plot-only requires existing summary CSV: {summary_csv}")
        print(f"Reading existing summary from {summary_csv}")
        summary = read_summary_csv(summary_csv)
        speedups = compute_speedup_table(summary)
        plot_results(
            summary=summary,
            speedups=speedups,
            output_path=output_path,
            title_suffix=f"{PB029_FORMULA} | plot-only",
            dpi=args.dpi,
        )
        if campaign_report_path is not None:
            write_campaign_report(
                campaign_report_path,
                command=campaign_command,
                output_path=output_path,
                data_summary=summary,
                speedups=speedups,
                frozen_assertion_mode=str(args.frozen_lm_assertions),
            )
            print(f"Campaign report: {campaign_report_path}")
        print(f"Figure saved: {output_path}")
        return

    num_segments = _clean_segment_list(args.num_segments, name="--num-segments")
    target_loss_threshold = float(args.target_loss)
    if not math.isfinite(target_loss_threshold) or target_loss_threshold < 0.0:
        raise ValueError(f"--target-loss must be a finite non-negative value, got {args.target_loss!r}.")

    direct_max_steps = max(1, int(args.timed_steps))
    max_matfree_steps = int(args.max_matfree_steps)
    if max_matfree_steps <= 0:
        max_matfree_steps = max(1, 10 * direct_max_steps)

    initialize_environment(seed=args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")
    frozen_rows: List[Dict[str, object]] = []
    frozen_summary: List[Dict[str, object]] = []
    frozen_fixtures = _resolve_frozen_lm_fixtures(args)
    frozen_variants = _resolve_frozen_lm_variants(args)
    if frozen_fixtures:
        frozen_rows, frozen_summary = run_frozen_lm_fixtures(
            fixture_names=frozen_fixtures,
            variants=frozen_variants,
            repeats=int(args.frozen_lm_repeats),
            n=int(args.frozen_lm_n),
            rtol=float(args.frozen_lm_rtol),
            base_maxit=int(args.frozen_lm_base_maxit),
            coarse_rank_cap=int(args.spla_coarse_rank_cap),
            global_candidate_rank_cap=int(args.spla_global_candidate_rank_cap),
            ritz_max_a_apps=int(args.spla_generic_ritz_max_a_apps),
            ritz_setup_ms_budget=float(args.spla_generic_ritz_setup_ms_budget),
            assertion_mode=str(args.frozen_lm_assertions),
            output_path=output_path,
            device=device,
        )
        if bool(args.frozen_lm_only):
            if campaign_report_path is not None:
                write_campaign_report(
                    campaign_report_path,
                    command=campaign_command,
                    output_path=output_path,
                    frozen_summary=frozen_summary,
                    frozen_assertion_mode=str(args.frozen_lm_assertions),
                )
                print(f"Campaign report: {campaign_report_path}")
            return

    data_path = resolve_data_path(args.filepath)
    print(f"Data: {data_path}")
    print(f"Target: {PB029_FORMULA}")
    legacy_optimistic = bool(args.spla_legacy_optimistic_low_rank)
    diagnostic_split = bool(args.spla_diagnostic_split)
    specs = strategy_specs(
        legacy_optimistic_low_rank=legacy_optimistic,
        diagnostic_split=diagnostic_split,
    )
    direct_spec = specs[0]
    matfree_specs = specs[1:]
    print(f"Cases: {', '.join(spec.label for spec in specs)}")
    print(f"Segment sweep: {num_segments}")
    print(f"Stopping target loss: {target_loss_threshold:.6e}")
    print(f"Direct max steps: {direct_max_steps}")
    print(f"Matfree max steps: {max_matfree_steps}")
    print(f"Linear-system invariant checks: {bool(args.enable_linalg_checks)}")
    print(f"Canonical initialization: {bool(args.canonical_init)}")
    if legacy_optimistic:
        spla_banner = "Legacy optimistic low-rank diagnostic"
    elif diagnostic_split:
        spla_banner = "SPLA diagnostic split routes"
    else:
        spla_banner = "Automatic optimistic-centered SPLA"
    spla_exact_required = False if legacy_optimistic else not bool(args.allow_inexact_spla_blocks)
    spla_recycle_effective = True if legacy_optimistic else bool(args.spla_recycle_enable)
    spla_unified_effective = False if legacy_optimistic else not bool(args.disable_spla_unified_controller)
    spla_direct_effective = False if legacy_optimistic else not bool(args.disable_spla_direct_factorization)
    spla_direct_size_enabled = bool(spla_direct_effective and int(args.spla_direct_nmax) > 0)
    spla_native_exact_effective = False if legacy_optimistic else not bool(args.disable_spla_native_exact_products)
    spla_hard_schur_effective = False if legacy_optimistic else bool(args.spla_hard_schur)
    spla_hard_block_effective = False if legacy_optimistic else not bool(args.disable_spla_hard_block)
    print(
        f"{spla_banner}: "
        f"exact_blocks_required={spla_exact_required}, "
        f"diagnostic_split={diagnostic_split}, "
        f"generic_ritz_fallback={bool(args.spla_generic_ritz_fallback)}, "
        f"recycle={spla_recycle_effective}, "
        f"enable_below_lambda={float(args.spla_enable_below_lambda):.3e}, "
        f"legacy_optimistic_low_rank={legacy_optimistic}, "
        f"unified_controller={spla_unified_effective}, "
        f"direct_factorization={spla_direct_size_enabled}, "
        f"direct_nmax={int(args.spla_direct_nmax)}, "
        f"base_pilot={not bool(args.disable_spla_base_pilot)}, "
        f"base_pilot_iters={int(args.spla_base_pilot_iters)}, "
        f"optimistic={not bool(args.disable_spla_optimistic)}, "
        f"optimistic_proposal_recycle={not bool(args.disable_spla_optimistic_proposal_recycle)}, "
        f"optimistic_bootstrap_steps={int(args.spla_optimistic_bootstrap_steps)}, "
        f"optimistic_one_step={not bool(args.disable_spla_optimistic_one_step)}, "
        f"optimistic_race={not bool(args.disable_spla_optimistic_race)}, "
        f"optimistic_race_iters={int(args.spla_optimistic_race_iters)}, "
        f"optimistic_hysteresis={float(args.spla_optimistic_hysteresis):.3f}, "
        f"optimistic_on_lease={int(args.spla_optimistic_on_lease)}, "
        f"optimistic_off_cooldown={int(args.spla_optimistic_off_cooldown)}, "
        f"optimistic_off_cooldown_max={int(args.spla_optimistic_off_cooldown_max)}, "
        f"optimistic_cooldown_break_base_iters={int(args.spla_optimistic_cooldown_break_base_iters)}, "
        f"optimistic_watchdog={not bool(args.disable_spla_optimistic_watchdog)}, "
        f"optimistic_watchdog_iters={int(args.spla_optimistic_watchdog_iters)}, "
        f"optimistic_watchdog_slack={float(args.spla_optimistic_watchdog_slack):.3f}, "
        f"optimistic_actual_iter_slack={float(args.spla_optimistic_actual_iter_slack):.3f}, "
        f"optimistic_legacy_budget={not bool(args.disable_spla_optimistic_legacy_budget)}, "
        f"optimistic_inexact_forcing={not bool(args.disable_spla_optimistic_inexact_forcing)}, "
        f"optimistic_inexact_rtol={float(args.spla_optimistic_inexact_rtol):.3f}, "
        f"optimistic_require_internal_residual={bool(args.spla_optimistic_require_internal_residual)}, "
        f"projected_salvage={not bool(args.disable_spla_projected_salvage)}, "
        f"projected_salvage_rank_cap={int(args.spla_projected_salvage_rank_cap)}, "
        f"projected_salvage_min_rel_decrease={float(args.spla_projected_salvage_min_rel_decrease):.1e}, "
        f"collision_radius={float(args.spla_collision_radius):.3e}, "
        f"collision_proposals={not bool(args.disable_spla_collision_proposals)}, "
        f"proposal_topk={int(args.spla_collision_proposal_topk)}, "
        f"proposal_budget={int(args.spla_collision_proposal_budget)}, "
        f"proposal_exact_nmax={int(args.spla_collision_proposal_exact_nmax)}, "
        f"no_candidate_cooldown={int(args.spla_no_candidate_cooldown)}, "
        f"native_exact_products={spla_native_exact_effective}, "
        f"dense_oracle={bool(args.spla_dense_oracle)}, "
        f"hard_schur={spla_hard_schur_effective}, "
        f"hard_schur_budget={int(args.spla_hard_schur_budget)}, "
        f"hard_schur_selector={str(args.spla_hard_schur_selector)}, "
        f"hard_schur_product_chunk_cols={int(args.spla_hard_schur_product_chunk_cols)}, "
        f"hard_route_allow_generic_products={bool(args.spla_hard_route_allow_generic_products)}, "
        f"hard_route_allow_dense_oracle={bool(args.spla_hard_route_allow_dense_oracle)}, "
        f"hard_block={spla_hard_block_effective}, "
        f"hard_block_pilot_iters={int(args.spla_hard_block_pilot_iters)}, "
        f"hard_block_hysteresis={float(args.spla_hard_block_hysteresis):.3f}, "
        f"hard_schur_base_pilot={not bool(args.disable_spla_hard_schur_base_pilot)}, "
        f"hard_schur_base_pilot_iters={int(args.spla_hard_schur_base_pilot_iters)}, "
        f"hard_schur_solve_iter_slack={float(args.spla_hard_schur_solve_iter_slack):.3f}, "
        f"hard_schur_residual_safety_factor={float(args.spla_hard_schur_residual_safety_factor):.3f}, "
        f"hard_schur_condition_diagnostics={bool(args.spla_hard_schur_condition_diagnostics)}, "
        f"hard_schur_min_base_pcg_iters={int(args.spla_hard_schur_min_base_pcg_iters)}, "
        f"hard_schur_cooldown_break_base_iters={int(args.spla_hard_schur_cooldown_break_base_iters)}, "
        f"hard_schur_max_hard_fraction={float(args.spla_hard_schur_max_hard_fraction):.3f}, "
        f"hard_schur_min_complement_parameters={int(args.spla_hard_schur_min_complement_parameters)}, "
        f"hard_schur_cost_model={not bool(args.disable_spla_hard_schur_cost_model)}, "
        f"hard_schur_cost_force={bool(args.spla_hard_schur_cost_force)}, "
        f"hard_schur_cost_base_iters={int(args.spla_hard_schur_cost_base_iters)}, "
        f"hard_schur_cost_schur_iters={int(args.spla_hard_schur_cost_schur_iters)}, "
        f"hard_schur_cost_assembly_ms={float(args.spla_hard_schur_cost_assembly_ms):.3f}, "
        f"hard_schur_ritz={bool(args.spla_hard_schur_ritz)}, "
        f"hard_schur_ritz_rank_cap={int(args.spla_hard_schur_ritz_rank_cap)}, "
        f"hard_schur_ritz_cost_gate={not bool(args.disable_spla_hard_schur_ritz_cost_gate)}, "
        f"hard_schur_ritz_min_predicted_schur_iters={int(args.spla_hard_schur_ritz_min_predicted_schur_iters)}, "
        f"hard_schur_ritz_max_setup_fraction={float(args.spla_hard_schur_ritz_max_setup_fraction):.3f}, "
        f"exact_block_max_parameters={int(args.spla_exact_block_max_parameters)}, "
        f"exact_block_setup_ms_budget={float(args.spla_exact_block_setup_ms_budget):.3f}, "
        f"coarse_rank_cap={int(args.spla_coarse_rank_cap)}, "
        f"global_candidate_rank_cap={int(args.spla_global_candidate_rank_cap)}"
    )
    if legacy_optimistic:
        print(
            "Legacy optimistic low-rank overrides: spla_mode=balancing, "
            "u_source=ritz_curvature, recycle=True, segment_block_exact=False, "
            "native_exact_products=False, unified/direct/hard-block/hard-Schur routes disabled for SPLA-on."
        )

    dl_train, dl_val, nxvars, nyvars, ntrain, nval = make_pb029_dataloaders(
        filepath=data_path,
        train_size=args.train_size,
        val_size=args.val_size,
        requested_batch_size=args.batch_size,
    )
    seg_width = nxvars if int(args.seg_width) <= 0 else int(args.seg_width)
    print(f"Nxvars={nxvars}, Nyvars={nyvars}, seg_width={seg_width}, ntrain={ntrain}, nval={nval}")

    if bool(args.microbenchmark_products) or bool(args.microbenchmark_only):
        run_product_microbenchmark(
            num_segments=num_segments,
            ranks=args.microbenchmark_ranks,
            repeats=int(args.microbenchmark_repeats),
            nx=nxvars,
            ny=nyvars,
            seg_width=seg_width,
            model_scale=args.model_scale,
            canonical_init=bool(args.canonical_init),
            train_loader=dl_train,
            val_loader=dl_val,
            device=device,
            enable_linalg_checks=bool(args.enable_linalg_checks),
            spla_enable_below_lambda=float(args.spla_enable_below_lambda),
            spla_generic_ritz_fallback=bool(args.spla_generic_ritz_fallback),
            spla_recycle_enable=bool(args.spla_recycle_enable),
            spla_coarse_rank_cap=int(args.spla_coarse_rank_cap),
            spla_global_candidate_rank_cap=int(args.spla_global_candidate_rank_cap),
            spla_collision_radius=float(args.spla_collision_radius),
            spla_collision_proposal_enable=not bool(args.disable_spla_collision_proposals),
            spla_collision_proposal_topk=int(args.spla_collision_proposal_topk),
            spla_collision_proposal_budget=int(args.spla_collision_proposal_budget),
            spla_collision_proposal_exact_nmax=int(args.spla_collision_proposal_exact_nmax),
            spla_collision_proposal_projection_count=int(args.spla_collision_proposal_projection_count),
            spla_collision_proposal_projection_window=int(args.spla_collision_proposal_projection_window),
            spla_collision_proposal_radius_guard=float(args.spla_collision_proposal_radius_guard),
            spla_no_candidate_cooldown=int(args.spla_no_candidate_cooldown),
            spla_exact_block_max_parameters=int(args.spla_exact_block_max_parameters),
            spla_exact_block_setup_ms_budget=float(args.spla_exact_block_setup_ms_budget),
            spla_native_exact_products_enable=not bool(args.disable_spla_native_exact_products),
            spla_dense_oracle_enable=bool(args.spla_dense_oracle),
            spla_unified_controller_enable=not bool(args.disable_spla_unified_controller),
            spla_direct_factorization_enable=not bool(args.disable_spla_direct_factorization),
            spla_direct_nmax=int(args.spla_direct_nmax),
            spla_base_pilot_enable=not bool(args.disable_spla_base_pilot),
            spla_base_pilot_iters=int(args.spla_base_pilot_iters),
            spla_optimistic_enable=not bool(args.disable_spla_optimistic),
            spla_optimistic_proposal_recycle_enable=not bool(args.disable_spla_optimistic_proposal_recycle),
            spla_optimistic_bootstrap_steps=int(args.spla_optimistic_bootstrap_steps),
            spla_optimistic_one_step_enable=not bool(args.disable_spla_optimistic_one_step),
            spla_optimistic_race_enable=not bool(args.disable_spla_optimistic_race),
            spla_optimistic_race_iters=int(args.spla_optimistic_race_iters),
            spla_optimistic_hysteresis=float(args.spla_optimistic_hysteresis),
            spla_optimistic_on_lease=int(args.spla_optimistic_on_lease),
            spla_optimistic_off_cooldown=int(args.spla_optimistic_off_cooldown),
            spla_optimistic_off_cooldown_max=int(args.spla_optimistic_off_cooldown_max),
            spla_optimistic_cooldown_break_base_iters=int(args.spla_optimistic_cooldown_break_base_iters),
            spla_optimistic_watchdog_enable=not bool(args.disable_spla_optimistic_watchdog),
            spla_optimistic_watchdog_iters=int(args.spla_optimistic_watchdog_iters),
            spla_optimistic_watchdog_slack=float(args.spla_optimistic_watchdog_slack),
            spla_optimistic_actual_iter_slack=float(args.spla_optimistic_actual_iter_slack),
            spla_optimistic_legacy_budget_enable=not bool(args.disable_spla_optimistic_legacy_budget),
            spla_optimistic_inexact_forcing_enable=not bool(args.disable_spla_optimistic_inexact_forcing),
            spla_optimistic_inexact_rtol=float(args.spla_optimistic_inexact_rtol),
            spla_optimistic_require_internal_residual=bool(args.spla_optimistic_require_internal_residual),
            spla_projected_salvage_enable=not bool(args.disable_spla_projected_salvage),
            spla_projected_salvage_rank_cap=int(args.spla_projected_salvage_rank_cap),
            spla_projected_salvage_min_rel_decrease=float(args.spla_projected_salvage_min_rel_decrease),
            spla_generic_ritz_max_a_apps=int(args.spla_generic_ritz_max_a_apps),
            spla_generic_ritz_setup_ms_budget=float(args.spla_generic_ritz_setup_ms_budget),
            output_path=output_path,
        )
        if bool(args.microbenchmark_only):
            return

    records: List[Dict[str, object]] = []
    step_records: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []

    for nseg in num_segments:
        print(f"\nBenchmarking num_segments={nseg}")
        for repeat in range(args.repeats):
            run_seed = int(args.seed + 1000 * repeat)
            common_kwargs = {
                "warmup_steps": int(args.warmup_steps),
                "num_segments": int(nseg),
                "repeat": int(repeat),
                "run_seed": int(run_seed),
                "nx": nxvars,
                "ny": nyvars,
                "seg_width": seg_width,
                "model_scale": args.model_scale,
                "canonical_init": bool(args.canonical_init),
                "train_loader": dl_train,
                "val_loader": dl_val,
                "device": device,
                "enable_linalg_checks": bool(args.enable_linalg_checks),
                "require_exact_spla_blocks": not bool(args.allow_inexact_spla_blocks),
                "spla_enable_below_lambda": float(args.spla_enable_below_lambda),
                "spla_generic_ritz_fallback": bool(args.spla_generic_ritz_fallback),
                "spla_recycle_enable": bool(args.spla_recycle_enable),
                "spla_coarse_rank_cap": int(args.spla_coarse_rank_cap),
                "spla_global_candidate_rank_cap": int(args.spla_global_candidate_rank_cap),
                "spla_collision_radius": float(args.spla_collision_radius),
                "spla_collision_proposal_enable": not bool(args.disable_spla_collision_proposals),
                "spla_collision_proposal_topk": int(args.spla_collision_proposal_topk),
                "spla_collision_proposal_budget": int(args.spla_collision_proposal_budget),
                "spla_collision_proposal_exact_nmax": int(args.spla_collision_proposal_exact_nmax),
                "spla_collision_proposal_projection_count": int(args.spla_collision_proposal_projection_count),
                "spla_collision_proposal_projection_window": int(args.spla_collision_proposal_projection_window),
                "spla_collision_proposal_radius_guard": float(args.spla_collision_proposal_radius_guard),
                "spla_no_candidate_cooldown": int(args.spla_no_candidate_cooldown),
                "spla_exact_block_max_parameters": int(args.spla_exact_block_max_parameters),
                "spla_exact_block_setup_ms_budget": float(args.spla_exact_block_setup_ms_budget),
                "spla_native_exact_products_enable": not bool(args.disable_spla_native_exact_products),
                "spla_dense_oracle_enable": bool(args.spla_dense_oracle),
                "spla_unified_controller_enable": not bool(args.disable_spla_unified_controller),
                "spla_direct_factorization_enable": not bool(args.disable_spla_direct_factorization),
                "spla_direct_nmax": int(args.spla_direct_nmax),
                "spla_base_pilot_enable": not bool(args.disable_spla_base_pilot),
                "spla_base_pilot_iters": int(args.spla_base_pilot_iters),
                "spla_optimistic_enable": not bool(args.disable_spla_optimistic),
                "spla_optimistic_proposal_recycle_enable": not bool(args.disable_spla_optimistic_proposal_recycle),
                "spla_optimistic_bootstrap_steps": int(args.spla_optimistic_bootstrap_steps),
                "spla_optimistic_one_step_enable": not bool(args.disable_spla_optimistic_one_step),
                "spla_optimistic_race_enable": not bool(args.disable_spla_optimistic_race),
                "spla_optimistic_race_iters": int(args.spla_optimistic_race_iters),
                "spla_optimistic_hysteresis": float(args.spla_optimistic_hysteresis),
                "spla_optimistic_on_lease": int(args.spla_optimistic_on_lease),
                "spla_optimistic_off_cooldown": int(args.spla_optimistic_off_cooldown),
                "spla_optimistic_off_cooldown_max": int(args.spla_optimistic_off_cooldown_max),
                "spla_optimistic_cooldown_break_base_iters": int(args.spla_optimistic_cooldown_break_base_iters),
                "spla_optimistic_watchdog_enable": not bool(args.disable_spla_optimistic_watchdog),
                "spla_optimistic_watchdog_iters": int(args.spla_optimistic_watchdog_iters),
                "spla_optimistic_watchdog_slack": float(args.spla_optimistic_watchdog_slack),
                "spla_optimistic_actual_iter_slack": float(args.spla_optimistic_actual_iter_slack),
                "spla_optimistic_legacy_budget_enable": not bool(args.disable_spla_optimistic_legacy_budget),
                "spla_optimistic_inexact_forcing_enable": not bool(args.disable_spla_optimistic_inexact_forcing),
                "spla_optimistic_inexact_rtol": float(args.spla_optimistic_inexact_rtol),
                "spla_optimistic_require_internal_residual": bool(args.spla_optimistic_require_internal_residual),
                "spla_projected_salvage_enable": not bool(args.disable_spla_projected_salvage),
                "spla_projected_salvage_rank_cap": int(args.spla_projected_salvage_rank_cap),
                "spla_projected_salvage_min_rel_decrease": float(args.spla_projected_salvage_min_rel_decrease),
                "spla_generic_ritz_max_a_apps": int(args.spla_generic_ritz_max_a_apps),
                "spla_generic_ritz_setup_ms_budget": float(args.spla_generic_ritz_setup_ms_budget),
                "spla_hard_schur_enable": bool(args.spla_hard_schur),
                "spla_hard_schur_budget": int(args.spla_hard_schur_budget),
                "spla_hard_schur_min_parameters": int(args.spla_hard_schur_min_parameters),
                "spla_hard_schur_selector": str(args.spla_hard_schur_selector),
                "spla_hard_schur_true_residual_every": int(args.spla_hard_schur_true_residual_every),
                "spla_hard_schur_validation_probes": int(args.spla_hard_schur_validation_probes),
                "spla_hard_schur_product_chunk_cols": int(args.spla_hard_schur_product_chunk_cols),
                "spla_hard_route_allow_generic_products": bool(args.spla_hard_route_allow_generic_products),
                "spla_hard_route_allow_dense_oracle": bool(args.spla_hard_route_allow_dense_oracle),
                "spla_hard_block_enable": not bool(args.disable_spla_hard_block),
                "spla_hard_block_pilot_iters": int(args.spla_hard_block_pilot_iters),
                "spla_hard_block_hysteresis": float(args.spla_hard_block_hysteresis),
                "spla_hard_schur_base_pilot_enable": not bool(args.disable_spla_hard_schur_base_pilot),
                "spla_hard_schur_base_pilot_iters": int(args.spla_hard_schur_base_pilot_iters),
                "spla_hard_schur_solve_iter_slack": float(args.spla_hard_schur_solve_iter_slack),
                "spla_hard_schur_residual_safety_factor": float(args.spla_hard_schur_residual_safety_factor),
                "spla_hard_schur_condition_diagnostics_enable": bool(args.spla_hard_schur_condition_diagnostics),
                "spla_hard_schur_min_base_pcg_iters": int(args.spla_hard_schur_min_base_pcg_iters),
                "spla_hard_schur_cooldown_break_base_iters": int(args.spla_hard_schur_cooldown_break_base_iters),
                "spla_hard_schur_max_hard_fraction": float(args.spla_hard_schur_max_hard_fraction),
                "spla_hard_schur_min_complement_parameters": int(args.spla_hard_schur_min_complement_parameters),
                "spla_hard_schur_cost_model_enable": not bool(args.disable_spla_hard_schur_cost_model),
                "spla_hard_schur_cost_force": bool(args.spla_hard_schur_cost_force),
                "spla_hard_schur_cost_base_iters": int(args.spla_hard_schur_cost_base_iters),
                "spla_hard_schur_cost_schur_iters": int(args.spla_hard_schur_cost_schur_iters),
                "spla_hard_schur_cost_assembly_ms": float(args.spla_hard_schur_cost_assembly_ms),
                "spla_hard_schur_cost_hysteresis": float(args.spla_hard_schur_cost_hysteresis),
                "spla_hard_schur_ritz_enable": bool(args.spla_hard_schur_ritz),
                "spla_hard_schur_ritz_rank_cap": int(args.spla_hard_schur_ritz_rank_cap),
                "spla_hard_schur_ritz_cost_gate_enable": not bool(args.disable_spla_hard_schur_ritz_cost_gate),
                "spla_hard_schur_ritz_min_predicted_schur_iters": int(
                    args.spla_hard_schur_ritz_min_predicted_schur_iters
                ),
                "spla_hard_schur_ritz_max_setup_fraction": float(
                    args.spla_hard_schur_ritz_max_setup_fraction
                ),
                "spla_legacy_optimistic_low_rank": bool(args.spla_legacy_optimistic_low_rank),
            }

            print(f"  -> {direct_spec.label:20s} repeat={repeat} target L<={target_loss_threshold:.6e}")
            direct_row, direct_steps, direct_exc = _run_case_with_retries(
                spec=direct_spec,
                max_retries=int(args.max_retries),
                target_loss=target_loss_threshold,
                fixed_steps=None,
                max_steps=direct_max_steps,
                **common_kwargs,
            )
            if direct_row is None:
                failure = {
                    "num_segments": int(nseg),
                    "parameter_count": "",
                    "repeat": int(repeat),
                    "strategy": direct_spec.case,
                    "label": direct_spec.label,
                    "error_type": type(direct_exc).__name__ if direct_exc else "RuntimeError",
                    "error": str(direct_exc) if direct_exc else "no direct baseline collected",
                }
                failures.append(failure)
                print(f"     failed: {failure['error_type']}: {failure['error']}")
                continue

            records.append(direct_row)
            step_records.extend(direct_steps)
            direct_status = "hit" if bool(direct_row["reached_target"]) else "miss"
            direct_time_ms = float(direct_row["time_to_target_ms"])
            direct_ttxt = f"{direct_time_ms:9.2f} ms" if bool(direct_row["reached_target"]) else "not reached"
            print(
                f"  {direct_spec.label:20s} repeat={repeat}: "
                f"{direct_status}, "
                f"P={int(direct_row['parameter_count']):>6d}, "
                f"steps={int(direct_row['steps_done']):>4d}, time={direct_ttxt}, "
                f"final L={float(direct_row['final_loss']):.6e}, "
                f"lambda={float(direct_row['lambda_final']):.3e}"
            )

            for spec in matfree_specs:
                print(f"  -> {spec.label:20s} repeat={repeat} target L<={target_loss_threshold:.6e}")
                row, steps, exc = _run_case_with_retries(
                    spec=spec,
                    max_retries=int(args.max_retries),
                    target_loss=target_loss_threshold,
                    fixed_steps=None,
                    max_steps=max_matfree_steps,
                    **common_kwargs,
                )
                if row is None:
                    failure = {
                        "num_segments": int(nseg),
                        "parameter_count": int(direct_row["parameter_count"]),
                        "repeat": int(repeat),
                        "strategy": spec.case,
                        "label": spec.label,
                        "error_type": type(exc).__name__ if exc else "RuntimeError",
                        "error": str(exc) if exc else "no matfree run collected",
                    }
                    failures.append(failure)
                    print(f"     failed: {failure['error_type']}: {failure['error']}")
                    continue

                records.append(row)
                step_records.extend(steps)
                status = "hit" if bool(row["reached_target"]) else "miss"
                ttxt = f"{float(row['time_to_target_ms']):9.2f} ms" if bool(row["reached_target"]) else "not reached"
                spla_gate_txt = ""
                if _is_spla_on_case(spec.case):
                    spla_gate_txt = (
                        f", spla_steps={int(row.get('spla_enabled_steps', 0))}/"
                        f"{int(row.get('steps_done', 0))}, "
                        f"spla_on_step={float(row.get('mean_step_ms_spla_enabled', float('nan'))):.1f} ms"
                    )
                print(
                    f"  {spec.label:20s} repeat={repeat}: {status}, "
                    f"steps={int(row['steps_done']):>4d}, time={ttxt}, "
                    f"final L={float(row['final_loss']):.6e}, "
                    f"lambda={float(row['lambda_final']):.3e}, "
                    f"lambda/medJ={float(row['last_lam_over_medJ']):.3e}"
                    f"{spla_gate_txt}"
                )

    if failures:
        print("\nSome runs failed and were skipped:")
        for item in failures:
            print(
                f"  - segments={item['num_segments']}, P={item['parameter_count']}, "
                f"strategy={item['strategy']}: {item['error_type']}: {item['error']}"
            )

    if not records:
        raise RuntimeError("No successful benchmark runs were collected.")

    summary = summarize_records(records)
    speedups = compute_speedup_table(summary)
    hard_launch_failures = validate_hard_schur_launch_gate(summary)
    if hard_launch_failures:
        print("\nHard-Schur launch-gate warnings:")
        for msg in hard_launch_failures:
            print(f"  - {msg}")

    summary_csv = output_path.with_suffix(".csv")
    raw_csv = output_path.with_name(output_path.stem + "_raw.csv")
    steps_csv = output_path.with_name(output_path.stem + "_steps.csv")
    speedup_csv = output_path.with_name(output_path.stem + "_speedups.csv")
    failure_csv = output_path.with_name(output_path.stem + "_failures.csv")

    write_csv(
        summary_csv,
        summary,
        fieldnames=[
            "num_segments",
            "parameter_count",
            "strategy",
            "label",
            "mean_time_to_target_ms",
            "std_time_to_target_ms",
            "median_time_to_target_ms",
            "min_time_to_target_ms",
            "max_time_to_target_ms",
            "n_samples",
            "n_reached",
            "success_rate",
            "canonical_init",
            "mean_canonical_init_ms",
            "mean_canonical_init_objective_post",
            "mean_canonical_init_delta_total",
            "mean_elapsed_ms",
            "mean_steps_done",
            "mean_rss_start_mb",
            "mean_rss_after_setup_mb",
            "mean_rss_end_mb",
            "mean_rss_peak_sampled_mb",
            "max_rss_peak_sampled_mb",
            "mean_rss_peak_delta_mb",
            "max_rss_peak_delta_mb",
            "max_rss_process_peak_mb",
            "max_rss_process_peak_delta_mb",
            "mean_step_rss_delta_mb",
            "mean_target_loss",
            "mean_final_loss",
            "mean_lambda_initial",
            "mean_lambda_final",
            "min_lambda",
            "max_lambda",
            "mean_lambda_after",
            "mean_lam_over_medJ",
            "mean_last_lam_over_medJ",
            "last_lam_over_medJ_src",
            "last_lambda_scheme",
            "mean_accepted_steps",
            "mean_spla_lambda_gate_threshold",
            "mean_spla_enabled_steps",
            "mean_spla_gated_off_steps",
            "mean_spla_enabled_elapsed_ms",
            "mean_spla_gated_off_elapsed_ms",
            "mean_step_ms_spla_enabled",
            "mean_step_ms_spla_gated_off",
            "last_spla_lambda_gate_reason",
            "mean_pcg_iterations",
            "mean_matfree_hvp_count",
            "mean_matfree_operator_ms",
            "mean_spla_quality_rhs_ms",
            "mean_spla_quality_probe_ms",
            "mean_spla_gauge_refresh_ms",
            "last_spla_gauge_refresh_skip_reason",
            "mean_spla_ritz_setup_ms",
            "mean_spla_base_precond_setup_ms",
            "mean_spla_exact_block_setup_ms",
            "mean_spla_collision_detection_ms",
            "mean_spla_jz0_product_ms",
            "mean_spla_full_AZ_product_ms",
            "mean_spla_projected_certification_ms",
            "mean_spla_coarse_factor_ms",
            "mean_spla_precond_setup_ms",
            "mean_spla_precond_apply_ms",
            "mean_spla_base_precond_apply_ms",
            "mean_spla_balancing_apply_ms",
            "mean_spla_pilot_pcg_ms",
            "mean_spla_pcg_ms",
            "mean_spla_total_setup_ms",
            "mean_spla_projected_salvage_ms",
            "mean_spla_hard_schur_assembly_ms",
            "mean_spla_hard_schur_undamped_assembly_ms",
            "mean_spla_hard_schur_damping_refactor_ms",
            "mean_spla_hard_schur_factor_ms",
            "mean_spla_hard_schur_rhs_reduction_ms",
            "mean_spla_hard_schur_ritz_setup_ms",
            "mean_spla_hard_schur_complement_precond_setup_ms",
            "mean_spla_hard_schur_matvec_ms",
            "mean_spla_hard_schur_pcg_ms",
            "mean_spla_hard_schur_reconstruction_ms",
            "mean_spla_hard_schur_full_residual_ms",
            "last_spla_base",
            "last_spla_diag_source",
            "mean_spla_segment_blocks",
            "mean_spla_segment_block_size",
            "mean_spla_balancing_used",
            "mean_spla_balancing_rank",
            "mean_spla_balancing_condition",
            "last_spla_balancing_fallback",
            "last_spla_mode_effective",
            "last_spla_branch",
            "last_spla_route_label",
            "spla_route_counts",
            "mean_spla_route_certified",
            "last_spla_route_reason",
            "mean_spla_certified_label_ok",
            "last_spla_certified_label_reason",
            "last_spla_product_context_source",
            "mean_spla_product_context_dense_oracle",
            "mean_spla_product_context_row_count",
            "mean_spla_certified_controller_used",
            "mean_spla_segment_block_exact",
            "last_spla_segment_block_inexact_reason",
            "mean_spla_collision_candidate_rank",
            "mean_spla_collision_cluster_count",
            "mean_spla_collision_opposed_count",
            "mean_spla_projected_admitted_rank",
            "mean_spla_projected_residual_max",
            "mean_spla_joint_projected_selected_rank",
            "mean_spla_joint_projected_residual_max",
            "mean_spla_ritz_fallback_attempted",
            "mean_spla_ritz_fallback_admitted_rank",
            "mean_spla_ritz_fallback_A_apps",
            "mean_spla_ritz_fallback_budget_hit",
            "mean_spla_recycle_used",
            "mean_spla_recycle_candidate_cols",
            "mean_spla_recycle_stored_rank",
            "last_spla_recycle_sources",
            *EXTRA_RUN_FIELDNAMES,
            *FIRST_SPLA_SUMMARY_FIELDNAMES,
        ],
    )
    write_csv(
        raw_csv,
        records,
        fieldnames=[
            "num_segments",
            "parameter_count",
            "repeat",
            "strategy",
            "lm_strategy",
            "label",
            "spla_policy",
            "canonical_init",
            "canonical_init_ms",
            "canonical_init_objective_post",
            "canonical_init_delta_total",
            "reached_target",
            "target_loss",
            "final_loss",
            "final_loss_val",
            "warmup_loss",
            "time_to_target_ms",
            "elapsed_ms",
            "steps_done",
            "step_budget",
            "target_reached_by_warmup",
            "mean_step_ms",
            "rss_start_mb",
            "rss_after_setup_mb",
            "rss_end_mb",
            "rss_peak_sampled_mb",
            "rss_peak_delta_mb",
            "rss_process_peak_start_mb",
            "rss_process_peak_after_setup_mb",
            "rss_process_peak_end_mb",
            "rss_process_peak_mb",
            "rss_process_peak_delta_mb",
            "mean_step_rss_delta_mb",
            "max_step_rss_peak_sampled_mb",
            "lambda_initial",
            "lambda_final",
            "lambda_min",
            "lambda_max",
            "mean_lambda_after",
            "mean_lam_over_medJ",
            "last_lam_over_medJ",
            "last_lam_over_medJ_src",
            "last_lambda_scheme",
            "accepted_steps",
            "spla_lambda_gate_threshold",
            "spla_enabled_steps",
            "spla_gated_off_steps",
            "spla_enabled_elapsed_ms",
            "spla_gated_off_elapsed_ms",
            "mean_step_ms_spla_enabled",
            "mean_step_ms_spla_gated_off",
            "last_spla_lambda_gate_reason",
            "mean_pcg_iterations",
            "mean_matfree_hvp_count",
            "mean_matfree_operator_ms",
            "mean_spla_quality_rhs_ms",
            "mean_spla_quality_probe_ms",
            "mean_spla_gauge_refresh_ms",
            "last_spla_gauge_refresh_skip_reason",
            "mean_spla_ritz_setup_ms",
            "mean_spla_base_precond_setup_ms",
            "mean_spla_exact_block_setup_ms",
            "mean_spla_collision_detection_ms",
            "mean_spla_jz0_product_ms",
            "mean_spla_full_AZ_product_ms",
            "mean_spla_projected_certification_ms",
            "mean_spla_coarse_factor_ms",
            "mean_spla_precond_setup_ms",
            "mean_spla_precond_apply_ms",
            "mean_spla_base_precond_apply_ms",
            "mean_spla_balancing_apply_ms",
            "mean_spla_pilot_pcg_ms",
            "mean_spla_pcg_ms",
            "mean_spla_total_setup_ms",
            "mean_spla_projected_salvage_ms",
            "mean_spla_hard_schur_assembly_ms",
            "mean_spla_hard_schur_undamped_assembly_ms",
            "mean_spla_hard_schur_damping_refactor_ms",
            "mean_spla_hard_schur_factor_ms",
            "mean_spla_hard_schur_rhs_reduction_ms",
            "mean_spla_hard_schur_ritz_setup_ms",
            "mean_spla_hard_schur_complement_precond_setup_ms",
            "mean_spla_hard_schur_matvec_ms",
            "mean_spla_hard_schur_pcg_ms",
            "mean_spla_hard_schur_reconstruction_ms",
            "mean_spla_hard_schur_full_residual_ms",
            "last_spla_base",
            "last_spla_diag_source",
            "mean_spla_segment_blocks",
            "mean_spla_segment_block_size",
            "mean_spla_balancing_used",
            "mean_spla_balancing_rank",
            "mean_spla_balancing_condition",
            "last_spla_balancing_fallback",
            "last_spla_mode_effective",
            "last_spla_branch",
            "last_spla_route_label",
            "spla_route_counts",
            "mean_spla_route_certified",
            "last_spla_route_reason",
            "mean_spla_certified_label_ok",
            "last_spla_certified_label_reason",
            "last_spla_product_context_source",
            "mean_spla_product_context_dense_oracle",
            "mean_spla_product_context_row_count",
            "mean_spla_certified_controller_used",
            "mean_spla_segment_block_exact",
            "last_spla_segment_block_inexact_reason",
            "mean_spla_collision_candidate_rank",
            "mean_spla_collision_cluster_count",
            "mean_spla_collision_opposed_count",
            "mean_spla_projected_admitted_rank",
            "mean_spla_projected_residual_max",
            "mean_spla_joint_projected_selected_rank",
            "mean_spla_joint_projected_residual_max",
            "mean_spla_ritz_fallback_attempted",
            "mean_spla_ritz_fallback_admitted_rank",
            "mean_spla_ritz_fallback_A_apps",
            "mean_spla_ritz_fallback_budget_hit",
            "mean_spla_recycle_used",
            "mean_spla_recycle_candidate_cols",
            "mean_spla_recycle_stored_rank",
            "last_spla_recycle_sources",
            *EXTRA_RUN_FIELDNAMES,
            *FIRST_SPLA_RUN_NUMERIC_FIELDS,
            *FIRST_SPLA_RUN_TEXT_FIELDS,
        ],
    )
    write_csv(
        steps_csv,
        step_records,
        fieldnames=[
            "num_segments",
            "parameter_count",
            "repeat",
            "strategy",
            "lm_strategy",
            "label",
            "spla_policy",
            "canonical_init",
            "canonical_init_ms",
            "step_index",
            "elapsed_ms",
            "step_time_ms",
            "rss_before_mb",
            "rss_after_mb",
            "rss_delta_mb",
            "rss_peak_sampled_mb",
            "rss_process_peak_before_mb",
            "rss_process_peak_after_mb",
            "rss_process_peak_delta_mb",
            "loss",
            "loss_val",
            "target_loss",
            "reached_target",
            "lm_strategy_last",
            "lm_strategy_quality_ok",
            "lm_strategy_relres",
            "lambda_before",
            "lambda_after",
            "lambda_change_factor",
            "lambda_scheme",
            "lam_over_medJ",
            "lam_over_medJ_src",
            "medJ_op",
            "spla_enable_effective",
            "spla_lambda_gate_threshold",
            "spla_lambda_gate_reason",
            "accepted_step",
            "pcg_iterations",
            "pcg_relres",
            "pcg_solver",
            "matfree_hvp_count",
            "matfree_matvec_calls",
            "matfree_matmat_calls",
            "matfree_matmat_columns",
            "matfree_matvec_ms",
            "matfree_matmat_ms",
            "matfree_operator_ms",
            "spla_quality_rhs_ms",
            "spla_quality_probe_ms",
            "spla_gauge_refresh_ms",
            "spla_gauge_refresh_skipped",
            "spla_gauge_refresh_skip_reason",
            "spla_ritz_setup_ms",
            "spla_base_precond_setup_ms",
            "spla_exact_block_setup_ms",
            "spla_collision_detection_ms",
            "spla_jz0_product_ms",
            "spla_full_AZ_product_ms",
            "spla_projected_certification_ms",
            "spla_coarse_factor_ms",
            "spla_precond_setup_ms",
            "spla_precond_apply_ms",
            "spla_base_precond_apply_ms",
            "spla_balancing_apply_ms",
            "spla_pilot_pcg_ms",
            "spla_pcg_ms",
            "spla_total_setup_ms",
            "spla_projected_salvage_ms",
            "spla_hard_schur_assembly_ms",
            "spla_hard_schur_undamped_assembly_ms",
            "spla_hard_schur_damping_refactor_ms",
            "spla_hard_schur_factor_ms",
            "spla_hard_schur_rhs_reduction_ms",
            "spla_hard_schur_ritz_setup_ms",
            "spla_hard_schur_complement_precond_setup_ms",
            "spla_hard_schur_matvec_ms",
            "spla_hard_schur_pcg_ms",
            "spla_hard_schur_reconstruction_ms",
            "spla_hard_schur_full_residual_ms",
            "spla_final_relres_exact",
            "spla_mode_effective",
            "spla_branch",
            "spla_route_label",
            "spla_route_certified",
            "spla_route_reason",
            "spla_certified_label_ok",
            "spla_certified_label_reason",
            "spla_product_context_source",
            "spla_product_context_dense_oracle",
            "spla_product_context_row_count",
            "spla_certified_controller_used",
            "spla_segment_block_exact",
            "spla_segment_block_inexact_reason",
            "spla_base",
            "spla_diag_source",
            "spla_segment_blocks",
            "spla_segment_block_size",
            "spla_balancing_used",
            "spla_balancing_rank",
            "spla_balancing_condition",
            "spla_balancing_fallback",
            "spla_collision_candidate_rank",
            "spla_collision_cluster_count",
            "spla_collision_opposed_count",
            "spla_projected_admitted_rank",
            "spla_projected_residual_max",
            "spla_joint_projected_selected_rank",
            "spla_joint_projected_residual_max",
            "spla_ritz_fallback_attempted",
            "spla_ritz_fallback_admitted_rank",
            "spla_ritz_fallback_A_apps",
            "spla_ritz_fallback_budget_hit",
            "spla_recycle_used",
            "spla_recycle_candidate_cols",
            "spla_recycle_stored_rank",
            "spla_recycle_sources",
            *EXTRA_STEP_MEAN_FIELDS,
            *EXTRA_STEP_LAST_FIELDS,
            "direct_method",
            "timing_accum_f_sq_ms",
            "timing_block_assembly_ms",
            "timing_lm_linear_step_ms",
        ],
    )
    write_csv(
        speedup_csv,
        speedups,
        fieldnames=[
            "num_segments",
            "parameter_count",
            "strategy",
            "label",
            "direct_mean_time_to_target_ms",
            "spla_off_mean_time_to_target_ms",
            "matfree_mean_time_to_target_ms",
            "direct_max_rss_peak_sampled_mb",
            "spla_off_max_rss_peak_sampled_mb",
            "matfree_max_rss_peak_sampled_mb",
            "matfree_max_rss_peak_delta_mb",
            "time_to_target_speedup_vs_direct",
            "time_to_target_speedup_vs_spla_off",
            "direct_mean_lambda_final",
            "matfree_mean_lambda_final",
            "matfree_mean_lam_over_medJ",
            "matfree_mean_spla_enabled_steps",
            "matfree_mean_spla_gated_off_steps",
            "matfree_mean_step_ms_spla_enabled",
            "matfree_mean_step_ms_spla_gated_off",
            "matfree_last_spla_route_label",
            "matfree_last_spla_route_status",
            "matfree_last_spla_linear_status",
            "matfree_last_spla_step_status",
            "matfree_spla_route_counts",
            "matfree_mean_spla_certified_label_ok",
            "matfree_mean_spla_residual_debt_requested",
            "matfree_mean_spla_residual_debt_internal",
            "matfree_mean_spla_objective_verified_inexact_step",
            "matfree_last_spla_certified_label_reason",
            "matfree_last_spla_controller_skip_reason",
            "matfree_mean_spla_controller_candidate_rank",
            "matfree_mean_spla_collision_preflight_candidate_rank",
            "matfree_mean_spla_joint_projected_admitted_rank",
            "matfree_mean_spla_balancing_rank",
            "matfree_mean_spla_recycled_retained_rank",
            "matfree_mean_spla_broad_ritz_candidate_rank",
            "matfree_mean_spla_heuristic_proposal_hygiene_cols",
            "matfree_mean_spla_heuristic_proposal_union_raw_rank",
            "matfree_mean_spla_heuristic_proposal_retained_rank",
            "matfree_mean_spla_heuristic_proposal_used_broad_ritz_coarse",
            "matfree_last_spla_proposal_raw_cols_by_source",
            "matfree_last_spla_proposal_retained_rank_by_source",
            "matfree_last_spla_proposal_dropped_rank_by_source",
            "matfree_last_spla_heuristic_proposal_retained_rank_by_source",
            "matfree_last_spla_heuristic_proposal_reason",
            "matfree_last_spla_heuristic_proposal_base_precond_source",
            "matfree_last_spla_optimistic_decision",
            "matfree_last_spla_optimistic_one_step_decision",
            "matfree_last_spla_optimistic_watchdog_decision",
            "matfree_last_spla_hard_route_backend_kind",
            "matfree_last_spla_hard_schur_principal_assembly_source",
            "matfree_mean_spla_hard_route_backend_selected_normal_batches",
            "matfree_mean_spla_hard_route_backend_production",
            "matfree_mean_first_spla_step_time_ms",
            "matfree_mean_first_spla_total_setup_ms",
            "matfree_mean_first_spla_hard_schur_hard_parameters",
            "matfree_mean_first_spla_hard_schur_sidecar_rank",
            "matfree_mean_first_spla_hard_schur_cache_hits",
            "matfree_mean_first_spla_hard_schur_cache_misses",
            "matfree_mean_first_spla_hard_schur_full_A_apps",
            "matfree_mean_first_spla_hard_schur_schur_matvecs",
            "matfree_mean_first_spla_hard_schur_full_relres",
            "matfree_last_first_spla_hard_schur_cost_model_reason",
            "matfree_last_first_spla_hard_schur_cache_status",
            "matfree_success_rate",
            "mean_steps_done",
            "mean_pcg_iterations",
            "mean_matfree_hvp_count",
        ],
    )
    if failures:
        write_csv(
            failure_csv,
            failures,
            fieldnames=["num_segments", "parameter_count", "repeat", "strategy", "label", "error_type", "error"],
        )

    subtitle = (
        f"{PB029_FORMULA} | Device={device} | segments={num_segments} | train={ntrain}, val={nval} | "
        f"canonical_init={bool(args.canonical_init)} | "
        f"target_loss={target_loss_threshold:.3e}, repeats={args.repeats}, "
        f"direct_max_steps={direct_max_steps}, max_matfree_steps={max_matfree_steps}, "
        f"spla_lambda_gate={float(args.spla_enable_below_lambda):.3e}, "
        f"spla_collision_radius={float(args.spla_collision_radius):.3e}, "
        f"spla_native_exact={not bool(args.disable_spla_native_exact_products)}, "
        f"spla_exact_block_cap={int(args.spla_exact_block_max_parameters)}, "
        f"hard_schur={bool(args.spla_hard_schur)}, h={int(args.spla_hard_schur_budget)}"
    )
    plot_results(
        summary=summary,
        speedups=speedups,
        output_path=output_path,
        title_suffix=subtitle,
        dpi=args.dpi,
    )
    if campaign_report_path is not None:
        write_campaign_report(
            campaign_report_path,
            command=campaign_command,
            output_path=output_path,
            frozen_summary=frozen_summary,
            data_summary=summary,
            speedups=speedups,
            frozen_assertion_mode=str(args.frozen_lm_assertions),
        )

    print("\nSummary (time to target):")
    for row in summary:
        mean_t = float(row["mean_time_to_target_ms"])
        ttxt = f"{mean_t:9.2f} ms" if math.isfinite(mean_t) else "not reached"
        spla_gate_txt = ""
        if _is_spla_on_case(row.get("strategy", "")):
            route = str(row.get("last_spla_route_label", "")) or "none"
            route_counts = str(row.get("spla_route_counts", "")) or route
            skip = str(row.get("last_spla_controller_skip_reason", ""))
            cand_rank = _rank_for_display(
                row,
                "mean_spla_controller_candidate_rank",
                "mean_spla_collision_preflight_candidate_rank",
                "mean_spla_collision_candidate_rank",
            )
            adm_rank = _rank_for_display(
                row,
                "mean_spla_joint_projected_admitted_rank",
                "mean_spla_projected_admitted_rank",
                default=0.0 if cand_rank == 0.0 else float("nan"),
            )
            spla_gate_txt = (
                f" | spla_steps={float(row.get('mean_spla_enabled_steps', float('nan'))):.1f}/"
                f"{float(row.get('mean_steps_done', float('nan'))):.1f}"
                f" | spla_on_step={float(row.get('mean_step_ms_spla_enabled', float('nan'))):.1f} ms"
                f" | routes={route_counts}"
                f"{_optimistic_telemetry_suffix(row)}"
                f" | cert_cand={cand_rank:.1f}"
                f" | cert_adm={adm_rank:.1f}"
            )
            if skip:
                spla_gate_txt += f" | skip={skip}"
        print(
            f"  segments={row['num_segments']:>4} | P={row['parameter_count']:>6} | "
            f"{row['label']:<24} {ttxt} | reached={row['n_reached']}/{row['n_samples']} | "
            f"peakRSS={_format_rss_gib(row.get('max_rss_peak_sampled_mb', float('nan')))} | "
            f"lambda={float(row.get('mean_lambda_final', float('nan'))):.3e} | "
            f"lambda/medJ={float(row.get('mean_last_lam_over_medJ', float('nan'))):.3e}"
            f"{spla_gate_txt}"
        )

    if speedups:
        print("\nMatfree time-to-target speedups:")
        for row in speedups:
            speed = float(row["time_to_target_speedup_vs_direct"])
            stxt = "inf" if math.isinf(speed) else f"{speed:6.2f}x"
            off_speed = float(row.get("time_to_target_speedup_vs_spla_off", float("nan")))
            off_txt = "n/a"
            if math.isfinite(off_speed):
                off_txt = "inf" if math.isinf(off_speed) else f"{off_speed:6.2f}x"
            spla_gate_txt = ""
            if _is_spla_on_case(row.get("strategy", "")):
                route = str(row.get("matfree_last_spla_route_label", "")) or "none"
                route_counts = str(row.get("matfree_spla_route_counts", "")) or route
                skip = str(row.get("matfree_last_spla_controller_skip_reason", ""))
                cand_rank = _rank_for_display(
                    row,
                    "matfree_mean_spla_controller_candidate_rank",
                    "matfree_mean_spla_collision_preflight_candidate_rank",
                )
                adm_rank = _rank_for_display(
                    row,
                    "matfree_mean_spla_joint_projected_admitted_rank",
                    default=0.0 if cand_rank == 0.0 else float("nan"),
                )
                spla_gate_txt = (
                    f" | spla_steps={float(row.get('matfree_mean_spla_enabled_steps', float('nan'))):.1f}/"
                    f"{float(row.get('mean_steps_done', float('nan'))):.1f}"
                    f" | spla_on_step={float(row.get('matfree_mean_step_ms_spla_enabled', float('nan'))):.1f} ms"
                    f" | routes={route_counts}"
                    f"{_optimistic_telemetry_suffix(row, prefix='matfree_')}"
                    f" | cert_cand={cand_rank:.1f}"
                    f" | cert_adm={adm_rank:.1f}"
                )
                if skip:
                    spla_gate_txt += f" | skip={skip}"
            print(
                f"  segments={row['num_segments']:>4} | P={row['parameter_count']:>6} | "
                f"{row['label']:<24} vs direct={stxt} | vs SPLA-off={off_txt} | "
                f"peakRSS={_format_rss_gib(row.get('matfree_max_rss_peak_sampled_mb', float('nan')))} | "
                f"lambda={float(row.get('matfree_mean_lambda_final', float('nan'))):.3e} | "
                f"lambda/medJ={float(row.get('matfree_mean_lam_over_medJ', float('nan'))):.3e}"
                f"{spla_gate_txt}"
            )

    print(f"\nFigure saved:  {output_path}")
    print(f"Summary CSV:   {summary_csv}")
    print(f"Raw CSV:       {raw_csv}")
    print(f"Steps CSV:     {steps_csv}")
    print(f"Speedup CSV:   {speedup_csv}")
    if campaign_report_path is not None:
        print(f"Campaign report: {campaign_report_path}")
    if failures:
        print(f"Failure CSV:   {failure_csv}")


if __name__ == "__main__":
    main()
