# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# region TODO:
#       use analytic_Hessian_diag_from_cache()
#       test Schur reduction
#       test dogleg
#       local manifold?
#       fit a time series with Popper trainer.
#       is there a better registry solution for sequential adaptors?
#       code in residual weighting directly into some segmented models. This is a super-power of the segmented models! Make this available to the JTJOperator operators.
# endregion

# region Useful information
#
# =============================================================================
#  Cheat-sheet: parameter ORDERS, adaptor conventions, bookkeeping MAPS
# =============================================================================
#
# 1. AXIS CODES (read left->right, slow->fast)
# -----------------------------------------------------------------------------
#   O   output index                     (model output dimension)
#   S   segment index                    (physical segment, in canonical order)
#   T   parameter-type block             (a / b / c / K / ...)
#   P   scalar inside a T-block          (fastest axis)
#
#   Tag examples
#   ------------
#   TSOP   Type-Seg-Out-Par   : native PyTorch order inside our nets
#   OSTP   Out-Seg-Type-Par   : output-major “NestyNet order”
#
#
# 2. WHICH ADAPTOR USES WHICH ORDER?
# -----------------------------------------------------------------------------
#
#  Within each provider, the optimizer-facing flat vector uses:
#
#   AutogradAdaptor                   TSOP   (native PyTorch order unless wrapped)
#   SegmentedAdaptor                  OSTP   (Out-Seg-Type-Par, per provider)
#   DualSequentialAdaptor             OSTP   (concatenation of stage OSTP blocks)
#   SequentialSegmentedAdaptor        OSTP   (concatenation of stage OSTP blocks)
#   SequentialAdaptor        mix OSTP/TSOP   (concatenation of blocks)
#
#   * SequentialAdaptor and SequentialSegmentedAdaptor *relocate* every stage's
#     parameters onto themselves, convert them once TSOP->OSTP, and register them
#     as new nn.Parameters.
#     For those adaptors the flag st._params_relocated_to_owner = True **must**
#     be set for the parameters to be updated correctly.
#
#
# 3. OPTIMIZER-GLOBAL LAYOUT (multiple providers)
# -----------------------------------------------------------------------------
# Provider-major OSTP (PM-OSTP):
#   global_p = [ OSTP(provider_0) | OSTP(provider_1) | OSTP(provider_2) | ... ]
# “O” is the output index of each provider, not the whole chain.
#
#
# 4. BOOKKEEPING MAPS
# -----------------------------------------------------------------------------
#   analytic_map   global indices that a provider's gradient rows refer to
#                  (one-to-one with that provider's parameter slice).
#
#   global_map     same indices, but carried unchanged through the optimiser
#                  (used for bucket formation and merges).
#
#   dimension_map  per-parameter tag:
#                      -1  -> parameter influences *all* outputs
#                       d  -> parameter influences output column d
#                  lets LM decide whether a block is separable.
# =============================================================================
# endregion

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, fields, replace
from typing import Any, Callable, Iterable, Optional, Sequence

# region imports
import torch
from torch.optim import Optimizer

from nestynet.adaptors._protocols import LAProvider

# from nestynet.optimizer.registry import use_provider_offsets, new_offsets, bump_version, register_provider TODO - remove all of the old registry stuff
from nestynet.optimizer import registry  # OptimRegistry, use_active_registry, provider_offset proxy
from nestynet.optimizer.config import LMConfig
from nestynet.optimizer.evidence import (
    EvidenceConfig,
    EvidenceController,
    evidence_objective_normalization_mode,
)
from nestynet.optimizer.gauge import GaugeController
from nestynet.optimizer.gauss_newton_ops import SumJTJ
from nestynet.optimizer.logging_utils import setup_from_config
from nestynet.utils.dtype_utils import get_real_dtype

from .blocks import BlockwiseMixin
from .constraints import ConstraintsMixin, _Constraints
from .core import LMCoreMixin
from .diagnostics import DiagnosticsMixin
from .init_utils import InitUtilsMixin
from .lbfgs_escape import LBFGSEscapeMixin
from .linalg import LinearAlgebraMixin
from .nystrom import NystromMixin
from .params import ParamsMixin
from .sparsity import incidence_to_groups, probe_jacobian_sparsity
from .spla import SPLAMixin
from .types import LMStrategy, ResidualsFactory

# endregion imports

_LM_CONFIG_FIELD_NAMES = tuple(field.name for field in fields(LMConfig))


def _resolve_lm_config(
    cfg: LMConfig,
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], LMConfig]:
    """Merge constructor overrides into the effective typed configuration."""
    opts = asdict(cfg)
    opts.update(overrides)
    known_overrides = {
        name: overrides[name]
        for name in _LM_CONFIG_FIELD_NAMES
        if name in overrides
    }
    effective_cfg = replace(cfg, **known_overrides) if known_overrides else cfg
    return opts, effective_cfg

# Keep external API stable: same class name, same base Optimizer
class Predictive_LM_Optimizer(InitUtilsMixin,
                              DiagnosticsMixin,
                              NystromMixin,
                              SPLAMixin,
                              LinearAlgebraMixin,
                              ConstraintsMixin,
                              LBFGSEscapeMixin,
                              BlockwiseMixin,
                              ParamsMixin,
                              LMCoreMixin,
                              Optimizer):
    """
    Predictive Levenberg-Marquardt optimizer with configurable hyperparameters via ``LMConfig``.

    This optimizer implements a variant of the Levenberg-Marquardt algorithm enhanced by:
      - Quadratic extrapolation for accelerated convergence.
      - Optional matrix-free or explicit preconditioned conjugate gradient (PCG) solves.
      - Automatic strategy selection among direct solve, explicit, and matrix-free PCG paths.
      - Optional SPLA (Segment-Native Preconditioning Linear Algebra) preconditioning for segmented softplus models.

    This optimizer, though general, was designed to work best with models that have a specific structure,
    composed of segments and possessing analytic Jacobians. With these "NestyNet" models,
    the optimizer can be extremely efficient and handle hundreds of thousands of parameters.
    Those segments are intended to be turned on and off during training, which is what the
    IncrementalTrainer does automatically.

    -------------------------------------------------------------------------------
    SPLA at a glance (segment blocks, heuristics, and balancing)
    -------------------------------------------------------------------------------
    When ``spla_enable=True``, the inner linear system
        (JᵀJ + λ D_lm) h = - Jᵀ r
    is solved with a fixed preconditioner in the current solved coordinates.  Segment
    ownership gives natural disjoint parameter blocks, and the base approximation is
    the block diagonal of complete segment parameter features plus damping.

      • Base / Woodbury:
        Start from a diagonal or block-Jacobi base B ≈ (JᵀJ + λD_lm).
        Form low-rank columns U from positive residual-curvature modes or heuristic
        hinge/gate columns, and apply the PSD Woodbury inverse
            (B + U Uᵀ)⁻¹ = B⁻¹ - B⁻¹ U (I + Uᵀ B⁻¹ U)⁻¹ Uᵀ B⁻¹ .
        A PSD update cannot represent arbitrary indefinite off-block curvature.

      • Balancing coarse correction:
        Build a coarse space Z, compute Ac = Zᵀ A Z, and use the fixed SPD
        Nabben-Vuik balancing inverse inside ordinary PCG.  Legacy
        ``deflated`` mode names map to this balancing path.

    Diagnostics:
      - A cheap gate-participation heuristic is tracked. Let
            M_{os} := || (a_{osw} g_{osw})_w ||₂   (L2 over width),
        then
            rho_gate := quantile [ ( (Σ_s M_{os})² / Σ_s M_{os}² ) - 1 ] .
        This is a policy heuristic, not a spectral bound.
      - Optional leverage diagnostics compute rigorous conservative block-overlap
        certificates only from complete weighted residual parameter rows. Sampled
        provider caches are reported as unavailable, not certified.
      - The RHS M^{-1} residual is recorded as eta_dir. It is directional and
        never converted into a global condition-number certificate.

    Args
    ----
    params : Iterable[torch.Tensor]
        Sequence or iterator of model parameter tensors to optimize.
    residual_module_factories : Sequence[Callable[[Predictive_LM_Optimizer], ResidualsModule]]
        Factories that produce ``ResidualsModule`` instances for training-data residuals & Jacobians.
    residual_module_factories_val : Optional[Sequence[Callable[[Predictive_LM_Optimizer], ResidualsModule]]]
        Optional validation factories.
    cfg : LMConfig
        Dataclass grouping all LM hyperparameters:
          * Damping: ``lam0``, ``lam_decrease_factor``, ``lam_increase_factor``, ``lam_min``, ``lam_max``
          * Iteration control: ``max_iter``, ``iter_check``, ``iter_info``
          * Tolerances: ``tiny``, ``chisq_tol``, ``refine_tol``
          * PCG/block/SPLA: ``LM_strategy``, ``enable_block_precond``, ``precond_when``, ``spla_enable`` (and other ``spla_*`` knobs)
          * Quadratic extrapolation: ``use_quadratic_extrapolation``, ``quadratic_buffer_size``,
            ``initial_quadratic_jump``, ``quad_window``, ``quad_min``, ``quad_max``
          * Book-keeping/misc: ``Time_max``, ``verbose``, ``val_dataset_check``, ``verbose_action_angles``
    **kw
        Keyword overrides for any ``LMConfig`` fields (e.g., ``lr``, ``lam0``, ``max_iter``);
        these take precedence over values in ``cfg``.

    Key methods
    -----------
    step()
        Perform one full LM iteration; returns ``(loss, loss_val)``.
    _lm_linear_step(...)
        Solve one LM linear subproblem, choosing direct or PCG-based path; handles scaling,
        equality constraints, and predicted reduction.
    _pcg(...)
        Preconditioned CG for (JᵀJ + λD)h = -g with diagonal/block/SPLA preconditioners.
    _blockwise_lm_update(...)
        Group providers by parameter “union”, solve per-group or globally, and apply the assembled step.
    accum_f_sq(...), compute_cross_entropy_val_accuracy(...)
        Utilities for squared residuals and (optional) classification validation.

    Map semantics (single source of truth):
    ---------------------------------------
    * Providers/adaptors emit LOCAL maps per block:
        - global_map    : LOCAL per-model indexing (OSTP), identity for full SegmentedAdaptor blocks
        - analytic_map  : LOCAL OSTP→TSOP gather (per base model)
        - dimension_map : LOCAL per-param output id (-1 for cross-output)
        - param_idx     : LOCAL indices used for masks (usually == global_map)
    * The optimiser lifts LOCAL -> UNIVERSAL once via provider_offset[id(provider)]:
        analytic_map_univ = off + analytic_map_local
        global_map_univ   = off + global_map_local
    * Deduplication by base model is handled in the registry; providers should never write offsets.


    Notes
    -----
    * Residual sign convention (optimizer consumes **residual-oriented** operators):
        r(x,θ)=y-f(x,θ),  J_r=∂r/∂θ=-J_f .
        We minimize φ(θ)=½‖r‖², so with J:=J_r:
            g = Jᵀ r ,   H_GN = JᵀJ ,   (JᵀJ + λD) h = - Jᵀ r ,
            Δφ̂(h) = - g·h - ½ hᵀ (JᵀJ) h .
        Since JᵀJ is sign-invariant, dense/diag GN blocks, PCG operators, and conditioning diagnostics
        are unchanged by the sign choice; only first-order operators (JVP/VJP/grad) carry the minus.

      What adaptors/models must return:
        • Segmented models expose forward-semantics helpers named ``analytic_*`` (they differentiate f).
        • ``SegmentedAdaptor`` exposes residual-semantics to the optimizer:
              jvp(cache,v)=-J_f v = J_r v,  vjp(cache,w)=-J_fᵀ w = J_rᵀ w,
              jacobian(cache)=-J_f (=J_r), and dense/diag built from JᵀJ (sign-invariant).
        Downstream adaptors should apply exactly one leading minus at their outward boundary.

      Input-space derivatives (for PDE/geometry terms) are reported by models in forward semantics and
      should be negated only if residual semantics are required downstream.

    SUMMARY
    -------
    The optimizer solves parameter-space LM subproblems using residual-semantics operators,
    optionally accelerates inner solves with SPLA Woodbury and balancing preconditioning,
    and orchestrates blockwise/global updates across segmented providers with analytic derivatives.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        residual_module_factories: Sequence[ResidualsFactory],
        *,
        residual_module_factories_val: Sequence[ResidualsFactory] | None = None,
        aux_loss_factories: Sequence[ResidualsFactory] | None = None,
        cfg: LMConfig = LMConfig(),
        evidence_cfg: EvidenceConfig | None = None,
        **kw: Any,
    ) -> None:
        # ------------------- unpack config -------------------------------
        opts, effective_cfg = _resolve_lm_config(cfg, kw)
        if "whiten_cholesky" in opts:
            raise TypeError("whiten_cholesky has been removed; use direct_cholesky instead.")

        # base Optimizer still needs a defaults dict (at least an lr)
        defaults = dict(lr=opts.get("lr", 1e-3))
        params   = list(params)              # consume iterator once
        if (
            params
            and any(parameter.is_complex() for parameter in params)
            and evidence_cfg is not None
            and bool(getattr(evidence_cfg, "enabled", True))
        ):
            raise TypeError(
                "Evidence mode currently requires real-valued parameters; "
                "its Gaussian-prior and effective-dimension algebra is real-only."
            )
        super().__init__(params, defaults)

        # keep a reference to the residual-module factories
        self._factories     = residual_module_factories
        self._factories_val = residual_module_factories_val
        self._aux_factories = aux_loss_factories
        # lightweight copy of ctor kwargs so we can rebuild later
        self.init_kwargs    = dict(cfg=effective_cfg, evidence_cfg=evidence_cfg, aux_loss_factories=aux_loss_factories)
        # keep the full config object for helpers that reference self.cfg
        self.cfg = effective_cfg
        self.evidence_cfg = evidence_cfg
        self.evidence_controller: EvidenceController | None = None

        # Logging must see the same effective overrides as the live optimizer.
        self.logger = setup_from_config(effective_cfg)

        # One ParamPack registry per optimizer instance
        self.provider_offsets = registry.OptimRegistry()

        # ------------------- stash frequently used opts ------------------
        for name in (
            "distributed_mode", "dist_backend", "scale_stateless_providers",
            "lam_decrease_factor", "lam_increase_factor", "lam_min", "lam_max", "max_lam_at_cap_rejects", "use_rho_with_marquardt", "max_iter",
            "overdamped_ratio", "lam_mid_decrease_factor",
            "anneal_max_step_norm", "anneal_allow_rise", "anneal_backtrack_shrink", "anneal_backtrack_max_tries", "ext_rhs_budget_ratio",
            "use_backtracking", "backtrack_max_tries", "backtrack_shrink", "backtrack_c1", "backtrack_quad_clip",
            "tiny", "vtiny", "chisq_tol", "refine_tol", "timing_profile_enable",
            "local_cached_parallel_direct_enable", "local_cached_parallel_direct_workers",
            "local_cached_parallel_direct_min_batches",
            "robust_loss", "robust_scale", "robust_c", "robust_eps", "row_weight_uniform_tol",
            "adaptive_group_weights", "adaptive_group_alpha",
            "cone_aware_mode", "cone_feasibility_tol", "cone_diagnostic_every",
            "iter_check", "iter_info",
            "use_quadratic_extrapolation", "linear_refinement", "auto_enable_linear_refinement", "linref_lam_over_medJ_thresh",
            "Time_max", "verbose", "val_dataset_check",
            "verbose_action_angles", "force_provider_sync",
            "observability_enable", "observability_every", "observability_history_max", "observability_jsonl",
            "rho_hi", "rho_lo",
            "enable_parameter_scaling", "parameter_scaling_iter_min",
            "scaling_lam_over_medJ_thresh", "scaling_min_accepted_steps",
            "scaling_freeze_iters",
            "colinearity_warning_enable", "colinearity_warning_tau", "colinearity_warning_group_tau",
            "colinearity_warning_cross_frac", "colinearity_warning_min_offenders",
            "enable_reseeding", "max_reseeds", "reseed_iter_cutoff",
            "lbfgs_escape_enable", "lbfgs_escape_gate", "lbfgs_escape_max_iter", "lbfgs_escape_memory", "lbfgs_escape_max_attempts",
            "lbfgs_escape_lambda_increases_per_attempt",
            "lbfgs_warm_enable", "lbfgs_warm_memory", "lbfgs_warm_curvature_eps", "lbfgs_warm_full_gate",
            "lbfgs_warm_secant_gate_enable", "lbfgs_warm_secant_window", "lbfgs_warm_secant_min_pairs",
            "lbfgs_warm_secant_min_stable_accepts", "lbfgs_warm_secant_mismatch_thresh",
            "lbfgs_warm_secant_cosine_max", "lbfgs_warm_secant_dir_curv_mismatch_thresh",
            "lbfgs_warm_secant_reject_gate", "lbfgs_warm_secant_rho_max",
            "direct_cholesky", "use_geodesic_acceleration", "ga_alpha", "ga_max_ratio", "ga_lam_min",
            "enable_overdamped_grad_step", "overdamped_grad_ratio",
            "block_damping_enable", "block_damping_alpha_weight", "block_damping_gamma_weight",
            "block_damping_prior_quad_weight", "block_damping_prior_quad_mode",
            "block_damping_overlap_weight", "block_damping_alpha_ref",
            "block_damping_min", "block_damping_max", "block_damping_ema", "block_damping_scatter",
            "block_damping_dual_pairwise", "block_damping_center_mode",
            "force_simultaneous_solution", "coupled_bucket_strategy", "coupled_bucket_order",
            "segment_cluster_enable", "segment_cluster_rebuild_every", "segment_cluster_sweeps",
            "segment_cluster_core_size", "segment_cluster_halo_hops", "segment_cluster_halo_topk",
            "segment_cluster_graph_batches", "segment_cluster_row_topk", "segment_cluster_row_tol",
            "segment_cluster_edge_topk", "segment_cluster_edge_tol", "segment_cluster_use_h",
            "segment_cluster_baseline_mode",
            "segment_cluster_penalty_enable", "segment_cluster_penalty_mu0", "segment_cluster_penalty_mu_decay",
            "segment_cluster_penalty_mu_min", "segment_cluster_penalty_curv_diag", "segment_cluster_log",
            "segment_cluster_batch_solve",
            "use_dogleg_hybrid", "dogleg_when", "dogleg_radius_policy", "dogleg_variant", "dogleg_max_cg_iters", "dogleg_rtol",
            "enable_block_precond","precond_when","precond_block_dense_cutoff","precond_blocks_min",
            "precond_n_min","precond_mem_frac","precond_rebuild_every","gs_relaxation",
            "block_topology_cache_enable","block_topology_cache_max_entries",
            "linalg_invariant_checks_enable", "linalg_invariant_check_every", "linalg_invariant_strict",
            "linalg_symmetry_rel_tol", "linalg_symmetry_probes", "linalg_symmetry_matvec_check_every",
            "linalg_diag_min_floor",
            "strategy_quality_gate_enable", "strategy_quality_relres_factor", "dense_direct_relres_tol",
            "pcg_exact_residual_after_solve",
            "uq_dense_max", "uq_pcg_maxit", "uq_seed", "uq_covariance_default",
            "uq_sandwich_max_batches", "uq_lowrank_rank", "uq_lowrank_oversample", "uq_lowrank_power_iter",
            "use_schur","schur_prefer_dense","schur_inner_tol","schur_inner_maxiter",
            "nystrom_enable", "nystrom_rank_init", "nystrom_rank_max", "nystrom_tail_factor",
            "nystrom_direct_enable", "nystrom_direct_tail_factor",
            "nystrom_refine_max", "nystrom_refresh_block", "nystrom_pcg_budget", "nystrom_stale_enable",
            "spla_enable", "spla_mode", "spla_unified_controller_enable",
            "spla_direct_nmax", "spla_direct_factorization_enable",
            "spla_coarse_rank_cap", "spla_rank", "spla_eta", "spla_flexible",
            "spla_allow_explicit", "spla_batch_cap", "spla_synth_batch", "spla_per_provider_cap",
            "spla_gate_heuristic_enable", "spla_gate_quantile", "spla_gate_row_tol",
            "spla_rho_thresh", "spla_rho_thresh_rel", "spla_quality_probe_enable", "spla_gate_mode", "spla_weight_residual",
            "spla_recycle_enable", "spla_recycle_k", "spla_adapt_grow_on_stall", "spla_grow_delta",
            "spla_controller_enable", "spla_rank_start", "spla_rank_max",
            "spla_certified_base_enable", "spla_certified_base_tau",
            "spla_cost_model_enable", "spla_cost_hysteresis", "spla_cost_min_savings_ms",
            "spla_cost_force", "spla_cost_base_iters", "spla_cost_spla_iters",
            "spla_cost_CA_ms", "spla_cost_CB_ms", "spla_cost_CZ_ms_per_rank",
            "spla_cost_Tgeom_ms", "spla_cost_TJZ_ms_per_col", "spla_cost_TAZ_ms_per_col",
            "spla_cost_Tcoarse_ms_per_rank3", "spla_cost_pilot_pcg_ms",
            "spla_base_pilot_enable", "spla_base_pilot_iters", "spla_base_pilot_escalate_min_iters",
            "spla_base_pilot_trust_actual_history", "spla_base_pilot_trust_residual_to_target_max",
            "spla_optimistic_enable", "spla_optimistic_cheap_first_line_enable",
            "spla_preconditioned_residual_proposal_enable",
            "spla_optimistic_proposal_recycle_enable",
            "spla_optimistic_bootstrap_steps",
            "spla_optimistic_one_step_enable",
            "spla_optimistic_race_enable", "spla_optimistic_race_iters",
            "spla_optimistic_hysteresis", "spla_optimistic_on_lease",
            "spla_optimistic_off_cooldown", "spla_optimistic_off_cooldown_max",
            "spla_optimistic_cooldown_break_base_iters", "spla_optimistic_periodic_reprobe",
            "spla_optimistic_hard_race_slack",
            "spla_optimistic_watchdog_enable", "spla_optimistic_watchdog_iters",
            "spla_optimistic_watchdog_slack", "spla_optimistic_actual_iter_slack",
            "spla_optimistic_actual_win_margin",
            "spla_optimistic_legacy_budget_enable",
            "spla_optimistic_inexact_forcing_enable", "spla_optimistic_inexact_rtol",
            "spla_optimistic_require_internal_residual",
            "spla_projected_salvage_enable", "spla_projected_salvage_rank_cap",
            "spla_projected_salvage_min_rel_decrease",
            "spla_rank_grow_on_eta", "spla_rank_grow_on_stall",
            "spla_eta_target", "spla_eta_pcg_ok", "spla_eta_base_ok", "spla_eta_deflate",
            "spla_eta_maxit_safety", "spla_probe_samples", "spla_directional_probe_samples", "spla_retry_on_stall",
            "spla_retry_maxit_factor", "spla_deflate_on_eta",
            "spla_direct_predictor_enable", "spla_direct_predictor_eta", "spla_direct_predictor_relres",
            "spla_model_family", "spla_overlap_source", "spla_base",
            "spla_mixture_trim", "spla_mixture_graph_cols",
            "spla_high_rho_mode", "spla_rho_high_thresh", "spla_rmin", "spla_prune_metric", "spla_krylov_cols",
            "spla_krylov_sweeps", "spla_krylov_inner_cg", "spla_stall_relres_factor", "spla_row_whiten",
            "spla_lambda_floor_rel", "spla_rho_row_tol", "spla_rho_use_h", "spla_overdamped_cutoff",
            "spla_use_highrho_preU", "spla_use_highrho_postU",
            "spla_u_source", "spla_base_scale", "spla_ritz_oversample", "spla_ritz_sweeps",
            "spla_ritz_random_cols", "spla_ritz_hinge_cols", "spla_ritz_recycle", "spla_ritz_eig_floor",
            "spla_coarse_rank", "spla_coarse_rank_tol",
            "spla_collision_enable", "spla_collision_lower_enable", "spla_collision_upper_enable",
            "spla_collision_opposed_enable", "spla_collision_radius", "spla_collision_activity_floor",
            "spla_collision_amplitude_floor", "spla_collision_theta_target",
            "spla_collision_gate_saturation_tol", "spla_collision_exact_duplicate_policy",
            "spla_collision_rank_tol",
            "spla_gauge_policy_enable", "spla_gauge_policy", "spla_gauge_exact_tol",
            "spla_gauge_min_amplitude", "spla_gauge_constraint_rank_tol", "spla_gauge_refresh_each_accept",
            "spla_gauge_refresh_plain_pcg",
            "spla_collision_rho_gate_min", "spla_collision_preflight_enable",
            "spla_collision_preflight_no_candidate_cooldown",
            "spla_collision_neighbor_chunk_size", "spla_collision_neighbor_max_grid_dim",
            "spla_collision_neighbor_max_grid_cells",
            "spla_collision_proposal_enable", "spla_collision_proposal_topk",
            "spla_collision_proposal_budget", "spla_collision_proposal_exact_nmax",
            "spla_collision_proposal_projection_count", "spla_collision_proposal_projection_window",
            "spla_collision_proposal_radius_guard", "spla_collision_diagnostic_pair_cap",
            "spla_projected_theta_low", "spla_projected_theta_high", "spla_projected_screen_enable",
            "spla_projected_release_enable", "spla_projected_residual_tol",
            "spla_coarse_selection", "spla_coarse_condition_max", "spla_generic_ritz_fallback",
            "spla_generic_ritz_pilot_iters", "spla_generic_ritz_dense_nmax",
            "spla_generic_ritz_oversample", "spla_generic_ritz_random_cols",
            "spla_generic_ritz_sweeps", "spla_generic_ritz_krylov_dim",
            "spla_generic_ritz_block_cols", "spla_generic_ritz_harmonic_enable",
            "spla_generic_ritz_inverse_probe_cols",
            "spla_generic_ritz_inverse_sweeps", "spla_generic_ritz_inverse_cg_maxit",
            "spla_generic_ritz_inverse_cg_rtol", "spla_generic_ritz_max_A_apps",
            "spla_generic_ritz_setup_ms_budget", "spla_global_candidate_rank_cap",
            "spla_leverage_diagnostic_mode",
            "spla_balance_enable", "spla_legacy_projected_deflation",
            "spla_segment_block_exact_enable", "spla_segment_block_graph_aggregate_enable",
            "spla_native_exact_products_enable", "spla_exact_block_setup_ms_budget",
            "spla_exact_block_max_parameters",
            "spla_segment_block_graph_aggregate_max_params",
            "spla_dense_oracle_enable", "spla_dense_oracle_max_n", "spla_dense_oracle_max_rows",
            "spla_dense_oracle_max_bytes", "spla_streaming_batch_max_bytes",
            "spla_hard_schur_enable", "spla_hard_schur_budget",
            "spla_hard_schur_min_parameters", "spla_hard_schur_selector",
            "spla_hard_schur_true_residual_every", "spla_hard_schur_validation_probes",
            "spla_hard_schur_validation_tol", "spla_hard_schur_residual_safety_factor",
            "spla_hard_schur_condition_diagnostics_enable", "spla_hard_schur_product_chunk_cols",
            "spla_hard_route_allow_generic_products", "spla_hard_route_allow_dense_oracle",
            "spla_hard_schur_base_pilot_enable", "spla_hard_schur_base_pilot_iters",
            "spla_hard_block_enable", "spla_hard_block_pilot_iters", "spla_hard_block_hysteresis",
            "spla_hard_schur_solve_iter_slack",
            "spla_hard_schur_min_base_pcg_iters", "spla_hard_schur_cooldown_break_base_iters",
            "spla_hard_schur_max_hard_fraction", "spla_hard_schur_min_complement_parameters",
            "spla_hard_schur_cost_model_enable", "spla_hard_schur_cost_force",
            "spla_hard_schur_cost_hysteresis", "spla_hard_schur_cost_min_savings_ms",
            "spla_hard_schur_cost_base_iters", "spla_hard_schur_cost_schur_iters",
            "spla_hard_schur_cost_schur_iter_fraction",
            "spla_hard_schur_cost_assembly_ms", "spla_hard_schur_cost_damping_refactor_ms",
            "spla_hard_schur_cost_factor_ms", "spla_hard_schur_cost_complement_precond_ms",
            "spla_hard_schur_cost_complement_apply_ms",
            "spla_hard_schur_cost_rhs_reduction_ms", "spla_hard_schur_cost_ritz_setup_ms",
            "spla_hard_schur_cost_schur_matvec_ms",
            "spla_hard_schur_cost_hard_solve_ms", "spla_hard_schur_cost_reconstruction_ms",
            "spla_hard_schur_cost_full_residual_ms", "spla_hard_schur_cost_history_weight",
            "spla_hard_schur_ritz_enable", "spla_hard_schur_ritz_rank_cap",
            "spla_hard_schur_ritz_cost_gate_enable",
            "spla_hard_schur_ritz_min_predicted_schur_iters",
            "spla_hard_schur_ritz_max_setup_fraction",
            "spla_certificate_mode", "spla_certificate_every", "spla_certificate_max_rows",
            "spla_certificate_max_blocks", "spla_certificate_build_graph", "spla_certificate_compute_coherence",
            "spla_certificate_row_batch_size", "spla_certificate_graph_aggregate_threshold",
            "spla_exact_diagnostics_max_n",
            "direct_predictor_enable", "direct_predictor_min_n", "direct_predictor_tau_c",
            "direct_predictor_validation", "direct_predictor_kappa_target", "direct_predictor_tau_eff",
            "direct_predictor_use_U", "direct_predictor_u_source",
            "direct_predictor_base_scale", "direct_predictor_base_scale_auto",
            "direct_predictor_ritz_oversample", "direct_predictor_ritz_sweeps",
            "direct_predictor_ritz_random_cols", "direct_predictor_ritz_hinge_cols",
            "direct_predictor_ritz_recycle", "direct_predictor_rank",
            "direct_predictor_rank_policy", "direct_predictor_rank_step", "direct_predictor_rank_max",
            "direct_predictor_disable_after", "direct_predictor_cooldown", "direct_predictor_reprobe_every", "direct_predictor_near_miss_factor",
            "local_manifold_enable", "local_manifold_warmup_iters", "lm_subspace_min_n", "lm_subspace_rank", "lm_subspace_include_grad", "lm_subspace_use_U", "lm_subspace_random_cols", "lm_subspace_use_prev", "lm_subspace_use_secant_global", "lm_subspace_use_secant_top", "lm_subspace_secant_min_mismatch", "lm_subspace_tau_c",
            "exact_curvature_enable", "exact_curvature_mode", "exact_curvature_apply_correction", "exact_curvature_probe_cols", "exact_curvature_max_batches",
            "exact_curvature_min_stable_accepts", "exact_curvature_min_lomj", "exact_curvature_max_lomj",
            "exact_curvature_secant_gate_enable", "exact_curvature_secant_min_pairs",
            "exact_curvature_secant_mismatch_thresh", "exact_curvature_secant_cosine_max",
            "exact_curvature_secant_dir_curv_mismatch_thresh",
            "exact_curvature_eig_floor_rel", "exact_curvature_shift_rel",
            "lm_subspace_disable_after", "lm_subspace_cooldown", "lm_subspace_reprobe_every", "lm_subspace_near_miss_factor",
            "acceptance_eval_mode", "acceptance_probe_batches", "acceptance_confirm_batches",
            "acceptance_stage_rel_band", "acceptance_full_on_accept",
            "acceptance_loss_cache_enable", "acceptance_loss_cache_max_entries",
            "acceptance_early_stop_enable", "acceptance_eval_reorder_enable",
            "acceptance_eval_reorder_decay",
            "acceptance_adaptive_batches_enable", "acceptance_probe_batches_min",
                "acceptance_probe_batches_max", "acceptance_confirm_batches_max",
                "acceptance_adaptive_margin_lo", "acceptance_adaptive_margin_hi",
                ):
            setattr(self, name, opts[name])

        # Bind every declared field.  The hand-curated list above is retained
        # for source compatibility, but must not silently omit newly added
        # configuration fields.
        for name in _LM_CONFIG_FIELD_NAMES:
            setattr(self, name, opts[name])

        # Normalize and validate distributed-mode contract.
        self.distributed_mode = str(self.distributed_mode or "none").lower()
        if self.distributed_mode not in ("none", "data"):
            raise ValueError(
                f"Invalid distributed_mode={self.distributed_mode!r}; expected 'none' or 'data'."
            )
        self.dist_backend = str(self.dist_backend or "nccl").lower()
        self.scale_stateless_providers = bool(self.scale_stateless_providers)

        self.cone_aware_mode = str(self.cone_aware_mode or "none").strip().lower()
        if self.cone_aware_mode not in {
            "none",
            "diagnose",
            "harmonic_on_conflict",
            "harmonic_on_violation",
        }:
            raise ValueError(
                "Invalid cone_aware_mode={!r}; expected 'none', 'diagnose', "
                "'harmonic_on_conflict', or 'harmonic_on_violation'.".format(
                    self.cone_aware_mode
                )
            )
        self.cone_feasibility_tol = float(self.cone_feasibility_tol)
        if not math.isfinite(self.cone_feasibility_tol) or self.cone_feasibility_tol <= 0.0:
            raise ValueError("cone_feasibility_tol must be finite and strictly positive")
        self.cone_diagnostic_every = int(self.cone_diagnostic_every)
        if self.cone_diagnostic_every <= 0:
            raise ValueError("cone_diagnostic_every must be a positive integer")

        if self.cone_aware_mode in {
            "harmonic_on_conflict",
            "harmonic_on_violation",
        }:
            strategy_raw = opts.get("LM_strategy", None)
            strategy_name = (
                strategy_raw.value
                if isinstance(strategy_raw, LMStrategy)
                else str(strategy_raw or "").strip().lower()
            )
            incompatible = []
            if strategy_name != "direct_solve":
                incompatible.append("LM_strategy='direct_solve'")
            if not bool(opts.get("force_simultaneous_solution", False)):
                incompatible.append("force_simultaneous_solution=True")
            if self.distributed_mode != "none":
                incompatible.append("distributed_mode='none'")
            if bool(opts.get("segment_cluster_enable", False)):
                incompatible.append("segment_cluster_enable=False")
            if bool(opts.get("use_quadratic_extrapolation", False)):
                incompatible.append("use_quadratic_extrapolation=False")
            if bool(opts.get("linear_refinement", False)):
                incompatible.append("linear_refinement=False")
            if bool(opts.get("auto_enable_linear_refinement", False)):
                incompatible.append("auto_enable_linear_refinement=False")
            if bool(opts.get("use_geodesic_acceleration", False)):
                incompatible.append("use_geodesic_acceleration=False")
            if bool(opts.get("use_dogleg_hybrid", False)):
                incompatible.append("use_dogleg_hybrid=False")
            if bool(opts.get("use_schur", False)):
                incompatible.append("use_schur=False")
            if bool(opts.get("lbfgs_escape_enable", False)):
                incompatible.append("lbfgs_escape_enable=False")
            if bool(opts.get("enable_reseeding", False)):
                incompatible.append("enable_reseeding=False")
            if evidence_cfg is not None and bool(getattr(evidence_cfg, "enabled", True)):
                incompatible.append("evidence mode disabled")
            if incompatible:
                raise ValueError(
                    f"cone_aware_mode={self.cone_aware_mode!r} is an experimental global "
                    "direct-LM pilot and requires: " + ", ".join(incompatible)
                )

        if evidence_cfg is not None and bool(getattr(evidence_cfg, "enabled", True)):
            robust_kind = str(opts.get("robust_loss", None) or "none").lower()
            if robust_kind not in {"none", "", "l2"}:
                raise ValueError(
                    "Evidence mode requires Gaussian data residuals. "
                    f"Disable robust_loss before enabling evidence mode (got {robust_kind!r})."
                )
            robust_scale_mode = str(opts.get("robust_scale", None) or "none").lower()
            if robust_scale_mode not in {"none", ""}:
                raise ValueError(
                    "Evidence mode requires fixed Gaussian data scaling. "
                    f"Disable robust_scale before enabling evidence mode (got {robust_scale_mode!r})."
                )
            # Keep evidence mode off heuristics that are not generally aligned
            # with the augmented objective. Prior-only experiments can opt into
            # linear refinement; candidate acceptance is still evaluated on the
            # full augmented objective.
            disabled_heuristics = []
            if not bool(getattr(evidence_cfg, "allow_linear_refinement", False)):
                self.linear_refinement = False
                self.auto_enable_linear_refinement = False
                disabled_heuristics.append("linear refinement")
            if not bool(getattr(evidence_cfg, "allow_geodesic_acceleration", False)):
                self.use_geodesic_acceleration = False
                disabled_heuristics.append("geodesic acceleration")
            self._evidence_safety_heuristics_disabled = bool(disabled_heuristics)
            if disabled_heuristics:
                try:
                    self.logger.info(
                        "[LM] Evidence mode safety clamp: disabled "
                        + ", ".join(disabled_heuristics)
                        + "."
                    )
                except Exception:
                    pass

        # quadratic-fit controls
        self.quadratic_buffer_size = opts["quadratic_buffer_size"]
        self.quad_min              = opts["quad_min"]
        self.quad_max              = (
            self.quadratic_buffer_size - 1 if opts["quad_max"] is None
            else opts["quad_max"]
        )
        self.quad_window           = opts["quad_window"]

        # ------------------- data / residual modules ---------------------
        self.params = params
        self.device = params[0].device

        self.gauge_controller = GaugeController(self, evidence_controller=None)

        # Build residual modules while an active registry is set,
        # so any factory/adaptor that consults provider_offset can resolve packs.
        with registry.use_active_registry(self.provider_offsets):
            self.residual_modules = [fac(self) for fac in residual_module_factories]
            for rm in self.residual_modules:
                for pr in getattr(rm, "providers", ()):
                    if not isinstance(pr, LAProvider):
                        raise TypeError("factory must return ResidualsModule built from LAProvider adaptors.")
                rm._parent = self
            self.base_residual_modules = list(self.residual_modules)
            if evidence_cfg is not None and bool(getattr(evidence_cfg, "enabled", True)):
                target_idx = int(getattr(evidence_cfg, "target_module_index", 0))
                if target_idx < 0 or target_idx >= len(self.base_residual_modules):
                    raise IndexError(f"Evidence target_module_index={target_idx} is out of range")
                evidence_obj_mode = evidence_objective_normalization_mode(evidence_cfg)
                self.base_residual_modules[target_idx].normalization = (
                    "sum" if evidence_obj_mode == "data_sum" else "mean"
                )
                self.evidence_controller = EvidenceController(self, evidence_cfg, self.base_residual_modules)
                self.gauge_controller = GaugeController(self, evidence_controller=self.evidence_controller)
                self.residual_modules = self.gauge_controller.augmented_modules(self.base_residual_modules)
                self.state["_evidence_train_nres"] = int(
                    getattr(self.evidence_controller, "objective_n_residuals", self.evidence_controller.full_data[1].numel())
                )
                self.state["_evidence_objective_normalization"] = str(evidence_obj_mode)
                for rm in self.residual_modules:
                    rm._parent = self
            self.aux_residual_modules = []
            if aux_loss_factories is not None:
                self.aux_residual_modules = [fac(self) for fac in aux_loss_factories]
                for rm in self.aux_residual_modules:
                    for pr in getattr(rm, "providers", ()):
                        if not isinstance(pr, LAProvider):
                            raise TypeError("aux_loss_factories must return ResidualsModule built from LAProvider adaptors.")
                    rm._parent = self
                self.residual_modules = list(self.residual_modules) + list(self.aux_residual_modules)

            cone_indices = [
                idx
                for idx, rm in enumerate(self.residual_modules)
                if bool(getattr(rm, "cone_objective", False))
            ]
            cone_labels = [
                str(getattr(self.residual_modules[idx], "cone_label", f"objective_{idx}"))
                for idx in cone_indices
            ]
            self._cone_objective_indices = tuple(cone_indices)
            self._cone_objective_labels = tuple(cone_labels)
            if self.cone_aware_mode != "none" and len(cone_indices) > 8:
                raise ValueError(
                    f"{self.cone_aware_mode} currently supports at most eight "
                    "tagged objectives"
                )
            if self.cone_aware_mode in {
                "harmonic_on_conflict",
                "harmonic_on_violation",
            }:
                if len(cone_indices) < 2:
                    raise ValueError(
                        f"{self.cone_aware_mode} requires at least two ResidualsModule "
                        "instances tagged with cone_objective=True"
                    )
                bad_weights = []
                for idx, label in zip(cone_indices, cone_labels):
                    weight = float(getattr(self.residual_modules[idx], "weight", 1.0))
                    if not math.isfinite(weight) or weight <= 0.0:
                        bad_weights.append(f"{label}={weight!r}")
                if bad_weights:
                    raise ValueError(
                        "cone objectives require finite positive module weights; got "
                        + ", ".join(bad_weights)
                    )
            self.datagen_train = self.base_residual_modules[0].dataloader

            if residual_module_factories_val is not None:
                self.residual_modules_val = [fac(self) for fac in residual_module_factories_val]
                for rm in self.residual_modules_val: rm._parent = self
                if evidence_cfg is not None and bool(getattr(evidence_cfg, "enabled", True)):
                    if target_idx < len(self.residual_modules_val):
                        evidence_obj_mode = evidence_objective_normalization_mode(evidence_cfg)
                        self.residual_modules_val[target_idx].normalization = (
                            "sum" if evidence_obj_mode == "data_sum" else "mean"
                        )
                        nres_val = 0
                        for _xv, yv, _sv in self.residual_modules_val[target_idx].prepared_batches(self.device, force_cache=True):
                            if yv is not None:
                                nres_val += int(yv.numel())
                        self.state["_evidence_val_nres"] = int(nres_val)
                self.datagen_val = self.residual_modules_val[0].dataloader
            else:
                self.residual_modules_val = None
                self.datagen_val = None

        self._warn_large_batch_sizes()      # one-off sanity-check on batch sizes
        self._warn_segment_colinearity()    # one-off conditioning warning for crowded segmented K directions
        if self.val_dataset_check: self._assert_train_val_disjoint()

        # ------------------- initial solver state ------------------------
        self.lam0 = opts["lam0"]
        self.state["init"]  = True
        self.state["halt"]  = False
        self.state["iter"]  = 0
        self.state['iter_old'] = 0
        self.state["lam"]   = self.lam0
        self.state['chisq'] = None
        # Convergence baseline. None (not a magic 1e30 sentinel) until a real prior
        # objective has been recorded: the convergence check must not fire before a
        # genuine baseline exists, and None makes any accidental arithmetic use raise
        # loudly instead of silently inverting when the objective exceeds a sentinel.
        self.state["chisq_old"] = None
        # Squared-residual objective is real-valued even when parameters are complex.
        self.state["f_sq"]      = torch.full((), 1e30, dtype=get_real_dtype(params[0].dtype), device=self.device)
        # Val-objective placeholder (decoupled from chisq_old; not a convergence baseline).
        self.state["fval_sq"]   = 1e30
        self.state['h_prev'] = None
        self.state['its_prev'] = 0
        self.state['iaccept'] = 0
        self.state['iaccept_Quad'] = 0
        self.state['naccept'] = 0
        self.state['naccept_Quad'] = 0
        self.state['naccept_lin'] = 0
        self.state['last_lin'] = 0
        self.state['start_time'] = None
        # quadratic extrapolation bookkeeping
        self.state['quad_jump']       = float(opts['initial_quadratic_jump'])
        self.state['quad_attempts']   = 0
        self.state['quad_skipped']    = 0
        self.state['quad_prev_metric']= 0.0
        self.state['total_skipped_Quad'] = 0
        self.state['lambda_scheme'] = opts["lambda_scheme"]
        self.state['n_reseeds'] = 0
        self.state['naccept_lbfgs'] = 0
        self.state['lbfgs_consecutive_rejects'] = 0
        self.state['lbfgs_escape_attempts'] = 0
        self.state['lbfgs_lambda_increase_count'] = 0
        self.state['direct_cholesky_fail'] = 0
        self.state['direct_cholesky_success'] = 0
        self.state['direct_cholesky_ridge_success'] = 0
        self.state['direct_cholesky_fallback_solve'] = 0
        self.state['lm_direct_method_last'] = None
        self.state['lm_direct_extra_ridge_last'] = 0.0
        self.state['scaling_enabled_iter'] = -1
        # Track whether LR was disabled specifically due to large damping so we can re-enable later.
        self.state['lin_ref_disabled_by_lam'] = False
        # lightweight timing telemetry accumulators
        self.state['timing_accum_f_sq_ms_total'] = 0.0
        self.state['timing_block_assembly_ms_total'] = 0.0
        self.state['timing_lm_linear_step_ms_total'] = 0.0
        self.state['timing_accum_f_sq_calls_total'] = 0
        self.state['timing_block_assembly_calls_total'] = 0
        self.state['timing_lm_linear_step_calls_total'] = 0
        self.state['timing_accum_f_sq_ms_report_prev'] = 0.0
        self.state['timing_block_assembly_ms_report_prev'] = 0.0
        self.state['timing_lm_linear_step_ms_report_prev'] = 0.0
        self.state['lm_matfree_matvec_ms_total'] = 0.0
        self.state['lm_matfree_matmat_ms_total'] = 0.0
        self.state['lm_matfree_operator_ms_total'] = 0.0
        self.state['lm_matfree_matvec_ms_last'] = 0.0
        self.state['lm_matfree_matmat_ms_last'] = 0.0
        self.state['lm_matfree_operator_ms_last'] = 0.0
        self.state['lm_matfree_matmat_columns_last'] = 0
        for _spla_timing_key in getattr(self, "_SPLA_TIMING_KEYS", (
            'spla_quality_rhs_ms',
            'spla_quality_probe_ms',
            'spla_ritz_setup_ms',
            'spla_base_precond_setup_ms',
            'spla_precond_setup_ms',
            'spla_precond_apply_ms',
            'spla_base_precond_apply_ms',
            'spla_pcg_ms',
        )):
            self.state[f'{_spla_timing_key}_last'] = 0.0
            self.state[f'{_spla_timing_key}_total'] = 0.0
        self.state['local_cached_parallel_direct_used_total'] = 0
        self.state['local_cached_parallel_direct_fallback_total'] = 0
        self.state['local_cached_parallel_direct_last_mode'] = "disabled"
        self.state['local_cached_parallel_direct_last_reason'] = ""
        self.state['local_cached_parallel_direct_last_batches'] = 0
        self.state['local_cached_parallel_direct_last_workers'] = 0
        self.state['block_topology_cache_hits_total'] = 0
        self.state['block_topology_cache_miss_total'] = 0
        self.state['acceptance_loss_cache_hits_total'] = 0
        self.state['acceptance_loss_cache_miss_total'] = 0
        self.state['acceptance_early_stop_hits_total'] = 0
        self.state['acceptance_early_stop_disabled_distributed_noted'] = False
        self.state['acceptance_eval_reorder_changed_total'] = 0
        self.state['acceptance_adaptive_updates_total'] = 0
        self.state['observability_history'] = []
        self.state['observability_last'] = None
        self.state['observability_jsonl'] = self.observability_jsonl
        self.state['cone_history'] = []
        self.state['cone_interventions_total'] = 0
        self.state['cone_conflicts_total'] = 0
        self.state['cone_infeasibilities_total'] = 0
        self.state['cone_violations_total'] = 0
        self.state['cone_last'] = None
        self.state['secant_metrics_last'] = None
        self.state['secant_segment_metrics_last'] = {}
        self.state['secant_top_segments_last'] = []
        self.state['_secant_diag_mismatch_prev'] = None
        self.state['secant_mismatch_window'] = []
        self.state['secant_cosine_window'] = []
        self.state['secant_dir_curv_mismatch_window'] = []
        self.state['secant_accept_count_since_reset'] = 0
        self.state['lbfgs_warm_secant_gate_last_ready'] = None
        self.state['lbfgs_warm_secant_gate_last_reason'] = None
        self.state['lbfgs_warm_secant_median_mismatch'] = None
        self.state['lbfgs_warm_secant_median_cosine'] = None
        self.state['lbfgs_warm_secant_median_dir_curv_mismatch'] = None
        self.state['exact_curvature_secant_gate_last_ready'] = None
        self.state['exact_curvature_secant_gate_last_reason'] = None
        self.state['exact_curvature_secant_pairs'] = 0
        self.state['exact_curvature_secant_median_mismatch'] = None
        self.state['exact_curvature_secant_median_cosine'] = None
        self.state['exact_curvature_secant_median_dir_curv_mismatch'] = None
        self.state['local_subspace_exact_correction_eta_step_guard'] = None
        self.state['local_subspace_exact_correction_eta_step_corr'] = None
        self.state['local_subspace_exact_correction_eta_omega'] = None
        self.state['local_subspace_exact_correction_beta_blind'] = None
        self.state['local_subspace_exact_correction_eta_cross'] = None
        self.state['local_subspace_exact_response_rank'] = 0
        self.state['exact_curvature_live_probe_basis'] = None
        self.state['exact_curvature_live_probe_EZ'] = None
        self.state['exact_curvature_live_probe_info'] = None
        self.state['exact_curvature_live_probe_amap_union'] = None
        self.state['exact_curvature_live_probe_iter'] = None
        self.state['trainer_phase'] = 0
        self.state['trainer_epoch_global'] = 0
        self.state['trainer_incremental'] = False
        self.state['trainer_active_segment_count'] = 0
        self.state['trainer_ever_active_segment_count'] = 0
        self.state['uq_seed'] = int(opts.get("uq_seed", 0))
        probe0 = int(opts.get("acceptance_probe_batches", 0) or 0)
        confirm0 = int(opts.get("acceptance_confirm_batches", 0) or 0)
        if probe0 > 0:
            self.state['acceptance_probe_batches_dyn'] = probe0
        if confirm0 > 0:
            self.state['acceptance_confirm_batches_dyn'] = max(confirm0, probe0 if probe0 > 0 else 1)

        self.lambda_scheme = self.state['lambda_scheme']

        # linear refinement parameters
        self.lin_ridge_floor = 1e-5     # start with this ridge floor
        self.lin_ridge_halflife = 100   # halve ridge every this number of iterations, if no linear refinement was accepted

        # parameter scaling (clean policy)
        self.parameter_scaling = False
        self.state['parameter_scaling_ever_enabled'] = False
        self.state['scaling_enabled_iter'] = -1
        self.state.setdefault("scaling_freeze_until", -1)

        self.subsample_batches = None if (opts.get("subsample_batches") is None or
                opts["subsample_batches"] <= 0) else int(opts["subsample_batches"])

        # block-diagonal preconditioner
        self._precond_iter_built = -1
        self._last_pcg_its = 0
        self._blocks_current = None    # list of (A_local_union, idx_union)

        # ---- Anneal / trainer hooks (no-ops by default) -----------------------
        self._ext_rhs_callback: Optional[Callable[[dict], Optional[torch.Tensor]]] = None
        self.state["obs_temperature"] = 0.0

        # ---- JVP helper: keep a reference model for functional_call -----------
        self._functional_model = next((pr.model
                                       for rm in self.residual_modules
                                       for pr in getattr(rm, "providers", [])
                                       if hasattr(pr, "model")), None)
        self._model_named = list(self._functional_model.named_parameters()) if self._functional_model is not None else []
        # map id(Parameter) -> (start, length) in the flat vector order
        self._flat_slices: dict[int, tuple[int,int]] = {}
        _ptr = 0
        for p in self.params:
            self._flat_slices[id(p)] = (_ptr, p.numel())
            _ptr += p.numel()
        # indices of model parameters in the optimizer flat vector (by identity)
        self._model_slices: list[tuple[str, int, int]] = []
        for name, mp in self._model_named:
            sl = self._flat_slices.get(id(mp), None)
            if sl is not None:
                start, n = sl
                self._model_slices.append((name, start, n))
        # global JTJ (list of SumJTJ over disjoint global blocks), refreshed each step
        self._A_ops_global: list[SumJTJ] | None = None
        # phase-2 reusable caches (topology persists; loss cache is reset each outer iteration)
        self._bucket_topology_cache: dict[tuple[int, ...], tuple[tuple[int, ...], tuple[int, ...], int]] = {}
        self._acceptance_loss_cache: dict[tuple, torch.Tensor] = {}
        self._acceptance_unit_score_ema: dict[tuple[int, int], float] = {}

        # ------------------- auxiliary buffers ---------------------------
        self.quadratic_p_buffer = deque(maxlen=self.quadratic_buffer_size)
        self.last_shuffled_all_segments = None
        # Keep LM_strategy internally as a plain string for consistent comparisons
        if opts.get("LM_strategy") is None:
            self.LM_strategy: str | None = None
        else:
            self.LM_strategy = (
                opts["LM_strategy"].value if isinstance(opts["LM_strategy"], LMStrategy)
                else str(opts["LM_strategy"]).lower()
            )
        self.n_its_strategy_switch = None # iteration count at which we fall back to direct solve

        # Keep the anneal epoch count around for debugging/inspection
        self.epochs_anneal = int(opts.get("epochs_anneal", opts.get("epochs_subphase_C", 0) or 0))

        # Register every provider graph, then bind packs to the optimizer's
        # explicit tensor ledger.  Discovery order must never define theta.
        with registry.use_active_registry(self.provider_offsets):
            for rm in (self.residual_modules + (self.residual_modules_val or [])):
                for pr in getattr(rm, "providers", [getattr(rm, "adaptor", None)]):
                    for node in registry.iter_provider_graph(pr):
                        self.provider_offsets.register_provider(node)
            self.provider_offsets.finalize(self.params)
            if self.cfg.verbose:
                print(self.provider_offsets.dump_debug())

                for rm in self.residual_modules + (self.residual_modules_val or []):
                    for pr in getattr(rm, "providers", ()):
                        off0 = registry.provider_offset.get(id(pr), -1)
                        bm   = getattr(pr, "base_model", None)
                        if bm is not None:
                            off1, ln, *_ = self.provider_offsets.param_registry.slice_for(bm)
                            assert off0 == off1, f"provider {pr} offset mismatch {off0}!={off1}"
        param_registry = self.provider_offsets.param_registry
        self.total_parameters = param_registry.total_params()
        self.state["theta"] = param_registry.theta_flat().detach().clone()

        # keep interval for later
        self._reprobe_separable_every = opts["reprobe_separable_every"]

        if self.enforce_separable:
            # Ensure any provider logic that looks at provider_offset sees our holder
            with registry.use_active_registry(self.provider_offsets):
                Sep = probe_jacobian_sparsity(
                        self.residual_modules,
                        batches_per_rm=2,
                        device=self.device,
                        rel_tol=opts["separability_rel_tol"])
                self._separable_groups, self._dimension_map_full = incidence_to_groups(Sep)
                self._print_separability_summary(Sep)
        else:
            self._separable_groups, self._dimension_map_full = None, None

        self.constraints = _Constraints(
            tol=float(opts.get("constraint_tol", 1e-8)),
            penalty_rho=float(opts.get("constraint_penalty", 1e3)),
            method=str(opts.get("constraints_method", "range_space")).lower(),
            max_active_set_iters=int(opts.get("max_active_set_iters", 3)),
        )

        # A hook for an external reporter function
        self._reporters = []

    def capture_evidence_anchors(self, indices=None, **kwargs):
        ctrl = getattr(self, "gauge_controller", None)
        enabled = bool(ctrl is not None and getattr(ctrl, "enabled", False))
        if not enabled:
            raise RuntimeError("capture_evidence_anchors requires evidence mode to be enabled")
        ctrl.capture_prior_anchors(indices, **kwargs)

    # `step` lives in LMCoreMixin; we keep a tiny dispatcher for clarity
    def step(self, *args, **kwargs):
        return super().step(*args, **kwargs)
