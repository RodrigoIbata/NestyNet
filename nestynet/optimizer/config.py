# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class LMConfig:
    # Predictive_LM_Optimizer default configuration
    # ------------------------------------------------------------------

    # distributed training
    distributed_mode: Literal["none","data"] = "none"
    dist_backend: str = "nccl"
    scale_stateless_providers: bool = True     # if distributed SUM-reduce is active, divide non-dataloader provider terms by world_size


    # damping
    lambda_scheme: str = "marquardt"          # "marquardt" | "dennis_more" The Marquardt scheme is *much* better in all the cases we tested.
    use_rho_with_marquardt: bool = False      # whether to use ρ thresholds even with the Marquardt scheme
    lam0: float = 1e2
    lam_decrease_factor: float = 3.0          # used with lambda_scheme="marquardt"
    lam_increase_factor: float = 5.0          # used with lambda_scheme="marquardt"
    lam_min: float = 1e-10
    lam_max: float = 1e12


    # Over-damping guard (helps relax λ when λ >> median(diag(JᵀJ)))
    overdamped_ratio: float = 1e6             # trigger when λ/medJ > this
    lam_mid_decrease_factor: float = 1.2      # gentle shrink on accepted steps in over-damped regime
    enable_overdamped_grad_step: bool = True  # allow λ-dominated shortcut h ≈ -(λD)^{-1} g when damping overwhelms
    overdamped_grad_ratio: float = 1e3        # baseline trigger for the shortcut: λ·median(D) / median(diag(JᵀJ))
    max_lam_at_cap_rejects: int = 20          # max number of consecutive rejects at lam_max before halting
    rho_hi: float = 0.75                      # Dennis-Moré accept thresholds
    rho_lo: float = 0.25

    # Evidence-coupled anisotropic damping (Stage 2)
    block_damping_enable: bool = False        # shape the LM damping diagonal using evidence-derived block multipliers
    block_damping_alpha_weight: float = 0.25  # contribution from log(1 + alpha/alpha_ref)
    block_damping_gamma_weight: float = 0.5   # contribution from 1 - gamma/d
    block_damping_prior_quad_weight: float = 0.1  # contribution from normalized prior excursion q_b
    block_damping_prior_quad_mode: str = "auto"  # "auto" | "raw" | "log1p" | "alpha_gated_log1p" | "none"
    block_damping_overlap_weight: float = 0.0     # contribution from overlap diagnostics when available
    block_damping_alpha_ref: float = 1.0      # reference alpha used inside the log term
    block_damping_min: float = 1.0            # clip lower bound for the structural damping multiplier
    block_damping_max: float = 1e3            # clip upper bound for the structural damping multiplier
    block_damping_ema: float = 0.25           # log-EMA update factor for the multiplier field
    block_damping_scatter: str = "mean"      # "mean" | "max" when multiple prior blocks touch one parameter
    block_damping_dual_pairwise: bool = True  # for stacked dual models, compute one shared multiplier per model segment and mirror it to both stages
    block_damping_center_mode: str = "auto"  # "auto" | "none" | "median_positive" | "median_signed"


    # iteration control
    max_iter: int = 1_000_000
    iter_check: int = 100
    iter_info: Optional[int] = None


    # tolerances
    tiny: float = 1e-6
    vtiny: float = 1e-16
    chisq_tol: float = 1e-8
    refine_tol: float = 1e-3

    # robust-loss controls (used by residual accumulation / UQ)
    robust_loss: Optional[str] = None          # None|"l2"|"huber"|"cauchy"|"tukey"
    robust_c: float = 1.345                    # tuning constant (Huber default)
    robust_eps: float = 1e-16                  # epsilon guard inside robust weights
    row_weight_uniform_tol: float = 1e-10      # tolerance for collapsing row-weight tensors to a scalar
    adaptive_group_weights: str = "none"       # none|"ntk"|"lra"; updates tagged ResidualsModule weights between LM outer iterations
    adaptive_group_alpha: float = 0.1          # EMA factor for LRA-style module reweighting

    # lightweight timing telemetry
    timing_profile_enable: bool = False      # collect per-component timing and report percentages

    # local cached-parallel dense accumulation (direct_solve only)
    local_cached_parallel_direct_enable: bool = False
    local_cached_parallel_direct_workers: int = 0   # 0 -> auto
    local_cached_parallel_direct_min_batches: int = 2


    # PCG / block options
    LM_strategy: Optional[str] = None         # None|"explicit"|"matfree"|"direct_solve"

    # Linear-system contract checks (symmetry/SPD diagnostics + strategy quality gating)
    linalg_invariant_checks_enable: bool = True
    linalg_invariant_check_every: int = 1
    linalg_invariant_strict: bool = False
    linalg_symmetry_rel_tol: float = 5e-3
    linalg_symmetry_probes: int = 2
    # Matvec symmetry probes cost 2*probes full jvp+vjp products in matfree
    # mode — run them only every N-th LM iteration (strict mode probes every
    # iteration regardless).
    linalg_symmetry_matvec_check_every: int = 10
    linalg_diag_min_floor: float = 0.0
    strategy_quality_gate_enable: bool = True
    strategy_quality_relres_factor: float = 10.0
    dense_direct_relres_tol: Optional[float] = None
    # Recompute b-A·x with a fresh product after PCG for the *matvec* path.
    # Explicit/dense systems always recompute (cheap); matfree solves reuse
    # the solver-reported recurrence residual unless this is True.
    pcg_exact_residual_after_solve: bool = False

    # Uncertainty-quantification defaults
    uq_dense_max: int = 2048
    uq_pcg_maxit: int = 500
    uq_seed: int = 0
    uq_covariance_default: str = "gn"       # "gn" | "sandwich_diag"
    uq_sandwich_max_batches: Optional[int] = None
    uq_lowrank_rank: Optional[int] = None
    uq_lowrank_oversample: int = 8
    uq_lowrank_power_iter: int = 1

    # Block preconditioner
    enable_block_precond: bool = False        #
    precond_when: str = "auto"                # "auto" | "always" | "never"
    precond_block_dense_cutoff: int = 1024    # max block size to densify for Cholesky
    precond_blocks_min: int = 2               # need at least this many blocks
    precond_n_min: int = 4096                 # only consider when n >= this
    precond_mem_frac: float = 0.15            # ≤ this fraction of free mem for block densification
    precond_rebuild_every: int = 1            # rebuild cadence in outer its (1 = every iter)

    # (used by sequential Gauss–Seidel channel sweep
    gs_relaxation: float = 1.0                # SOR factor (1.0 == pure GS)
    block_topology_cache_enable: bool = True  # cache bucket amap->union/reindex topology across iterations
    block_topology_cache_max_entries: int = 8192


    # Adaptive shifted-Nystrom solver: the spectral level of the SPLA
    # hierarchy.  Sketches the undamped Gauss-Newton operator in the
    # damping-whitened metric with demand-driven rank; certificate-gated
    # with fall-through to the segment-native SPLA levels / base PCG.
    # None = follow the SPLA decision (the spectral level is part of
    # automatic SPLA, so it engages whenever SPLA does -- matfree by
    # default); explicit True/False overrides.
    nystrom_enable: Optional[bool] = None
    nystrom_rank_init: int = 64
    nystrom_rank_max: int = 512
    nystrom_tail_factor: float = 1.0
    # Direct tier: when the sketch tail is below nystrom_direct_tail_factor
    # * lambda, apply M^{-1} directly with certified iterative refinement
    # (0-3 matvecs) instead of running PCG; stale sketches from the previous
    # linearization are reused optimistically and refreshed by one
    # subspace-iteration matmat (seeded with the previous basis plus
    # nystrom_refresh_block fresh columns) only when refinement fails.
    nystrom_direct_enable: bool = True
    nystrom_direct_tail_factor: float = 0.05
    nystrom_refine_max: int = 8
    nystrom_refresh_block: int = 16
    nystrom_pcg_budget: int = 30
    nystrom_stale_enable: bool = True

    # SPLA PCG solver knobs: (SPLA = Segment-Native Preconditioning Linear Algebra)
    # None = auto: SPLA engages when LM_strategy resolves to "matfree" (its
    # designed consumer — without it matfree PCG runs bare Jacobi).  Set an
    # explicit True/False to override.
    spla_enable: Optional[bool] = None
    spla_mode: str             = "certified"  # "certified" | "base" | "woodbury" | "balancing" | "hybrid"; legacy "deflated" maps to balancing
    spla_unified_controller_enable: bool = True # Use the gated direct/base/optimistic/hard-block/hard-Schur route ladder
    spla_direct_nmax: int      = 0            # independent direct-solve size gate for future SPLA policy; 0 uses existing direct path
    spla_direct_factorization_enable: bool = True # Let SPLA route small matrix-free systems through a dense Cholesky solve
    spla_coarse_rank_cap: int  = 16           # hard cap for certified balancing coarse modes
    spla_rank: int             = 64           # legacy Woodbury/Ritz rank budget
    spla_eta: float            = 0.90         # energy capture target for auto-rank
    spla_flexible: bool        = False        # True to enable inner solves for M0^{-1}
    spla_allow_explicit: bool  = False        # allow SPLA when an explicit A was passed
    spla_batch_cap: int        = 512          # max B per provider when sampling data
    spla_synth_batch: int      = 64           # synthetic B if provider has no data
    spla_per_provider_cap: int = 0            # 0 → auto r/num_providers
    spla_gate_heuristic_enable: bool = True   # compute cheap gate-participation heuristic rho_gate
    spla_gate_quantile: float = 0.95          # quantile over residual rows for rho_gate
    spla_gate_row_tol: float = 0.03           # trim gate weights below this row-relative threshold
    spla_rho_thresh: float     = 0.2          # legacy name: min rho_gate to try SPLA
    spla_rho_thresh_rel: float = 0.25         # legacy name: min rho_gate / max(1, rho_scale) to try SPLA
    spla_quality_probe_enable: bool = True    # legacy name: record directional M^{-1} residual probes
    spla_gate_mode: str        = "curv"       # "curv" | "diag" | "grad" | "seg"
    spla_weight_residual: bool = True         # apply residual weights inside provider hinge
    # Recycling and adaptive growth
    spla_recycle_enable: bool = True          # Publish compatible SPLA coarse/PCG bases only after accepted LM steps
    spla_recycle_k: int = 16                  # Recycle this many vectors from previous SPLA basis
    spla_adapt_grow_on_stall: bool = True     # Back-compat alias for spla_rank_grow_on_stall
    spla_grow_delta: int = 32
    spla_controller_enable: bool = True       # Use directional eta_dir diagnostics to steer rank/branch/PCG heuristically
    spla_rank_start: int = 32                 # Initial rank for eta-driven growth; 0 -> start at spla_rank
    spla_rank_max: int = 128                  # Maximum eta/stall growth rank; 0 -> spla_rank
    spla_certified_base_enable: bool = True   # Let a rigorous overlap certificate choose block-base PCG without coarse SPLA
    spla_certified_base_tau: float = 0.25     # Accept block-base-only when certified rho_lev(lambda) is below this
    spla_cost_model_enable: bool = True       # Compare expected setup+PCG cost before full SPLA certification/balancing
    spla_cost_hysteresis: float = 0.20        # Require this fractional margin before paying SPLA setup costs
    spla_cost_min_savings_ms: float = 0.0     # Optional absolute setup-cost margin
    spla_cost_force: bool = False             # Build SPLA even when the cost model predicts no speedup
    spla_cost_base_iters: int = 0             # 0 = estimate from maxit/history; override base-PCG iteration count
    spla_cost_spla_iters: int = 0             # 0 = estimate; override SPLA-PCG iteration count
    spla_cost_CA_ms: float = 1.0              # Cost model: one A application
    spla_cost_CB_ms: float = 0.2              # Cost model: one base-preconditioner application
    spla_cost_CZ_ms_per_rank: float = 0.02    # Cost model: extra balancing apply cost per coarse rank per PCG iteration
    spla_cost_Tgeom_ms: float = 0.0           # Cost model: fixed geometry-detection setup cost
    spla_cost_TJZ_ms_per_col: float = 0.05    # Cost model: projected JZ0 screen per raw candidate column
    spla_cost_TAZ_ms_per_col: float = 0.20    # Cost model: full AZ certification per provisional column
    spla_cost_Tcoarse_ms_per_rank3: float = 5e-4 # Cost model: dense coarse factorization coefficient
    spla_cost_pilot_pcg_ms: float = 0.0       # Cost model diagnostic: pilot cost is sunk and cancels in build decisions
    spla_base_pilot_enable: bool = True       # Shared base block-PCG pilot for route economics
    spla_base_pilot_iters: int = 5            # Short base pilot; hard-Schur can request its own larger legacy pilot
    spla_base_pilot_escalate_min_iters: int = 128 # Skip expensive SPLA proposal setup while base pilot predicts an easy solve
    spla_base_pilot_trust_actual_history: bool = True # Pilot estimates may skip setup only when recent completed base PCG agrees
    spla_base_pilot_trust_residual_to_target_max: float = 16.0 # Pilot residual must be close to tolerance before easy-skip trust
    spla_optimistic_enable: bool = True       # Consider certified low-rank balancing after measured route probes
    spla_optimistic_cheap_first_line_enable: bool = True # Try capped heuristic low-rank balancing before expensive certification
    spla_preconditioned_residual_proposal_enable: bool = True # Add one cheap B^{-1}r proposal to the unified candidate bank
    spla_optimistic_proposal_recycle_enable: bool = True # Let the cheap optimistic proposal bank reuse accepted directions without forcing certified recycling
    spla_optimistic_bootstrap_steps: int = 4  # Let cheap optimistic proposals seed recycle before easy-pilot skips can starve them
    spla_optimistic_one_step_enable: bool = True
    spla_optimistic_race_enable: bool = True
    spla_optimistic_race_iters: int = 4
    spla_optimistic_hysteresis: float = 0.20
    spla_optimistic_on_lease: int = 10
    spla_optimistic_off_cooldown: int = 5
    spla_optimistic_off_cooldown_max: int = 20
    spla_optimistic_cooldown_break_base_iters: int = 128
    spla_optimistic_periodic_reprobe: int = 8 # Force occasional cheap optimistic reprobe even after easy history; 0 disables
    spla_optimistic_hard_race_slack: float = 2.0 # In hard-history regimes, allow optimistic unless race is this much slower
    spla_optimistic_watchdog_enable: bool = True # Bound the downside after accepting an optimistic low-rank route
    spla_optimistic_watchdog_iters: int = 16     # Short optimistic continuation before comparing against actual base history
    spla_optimistic_watchdog_slack: float = 1.5  # Abort optimistic if predicted wall time exceeds this multiple of base
    spla_optimistic_actual_iter_slack: float = 1.5 # Cool down optimistic after completed solves exceed base history by this factor
    spla_optimistic_actual_win_margin: float = 0.20 # Require this iteration-count win before reusing optimistic history
    spla_optimistic_legacy_budget_enable: bool = True # Use the legacy eta-derived PCG cap for heuristic optimistic continuation
    spla_optimistic_inexact_forcing_enable: bool = True # Mark budget-capped heuristic optimistic solves as inexact LM forcing when needed
    spla_optimistic_inexact_rtol: float = 1.0 # Residual threshold for inexact LM forcing acceptance, never used as a certificate
    spla_optimistic_require_internal_residual: bool = False # Experimental: resume with base PCG if optimistic inexact residual misses internal tolerance
    spla_projected_salvage_enable: bool = True  # Apply verified Galerkin correction from reusable SPLA probe directions
    spla_projected_salvage_rank_cap: int = 32   # Maximum route-neutral probe columns stitched into a checkpoint
    spla_projected_salvage_min_rel_decrease: float = 1e-6 # Fresh residual decrease needed to accept salvage
    spla_rank_grow_on_eta: bool = True        # Grow rank before PCG while the measured defect is high
    spla_rank_grow_on_stall: bool = True      # Retry larger/conservative solves after PCG stalls
    spla_eta_target: float = 0.35             # legacy name: preferred combined eta_dir target before PCG
    spla_eta_pcg_ok: float = 0.65             # legacy name: eta_dir below this is acceptable for ordinary PCG
    spla_eta_base_ok: float = 0.75            # legacy name: allow low-rho base PCG only if eta_dir is no worse than this
    spla_eta_deflate: float = 0.80            # legacy name: trigger balancing when eta_dir remains this large
    spla_eta_maxit_safety: float = 6.0        # Safety factor for the measured eta_dir PCG budget heuristic
    spla_probe_samples: int = 2               # legacy name: random RHS probes for eta_dir, 0 disables
    spla_directional_probe_samples: int = 2   # canonical random RHS probes for eta_dir, 0 disables
    spla_retry_on_stall: bool = True          # Retry with conservative budget/balancing when eta-budget PCG stalls
    spla_retry_maxit_factor: float = 4.0      # Conservative retry budget relative to eta-derived maxit
    spla_deflate_on_eta: bool = True          # legacy name: let high eta_dir force balancing even if rho_gate is low
    spla_direct_predictor_enable: bool = True # Allow zero-PCG step x=M^{-1}b when directional safeguards are small
    spla_direct_predictor_eta: float = 0.20   # One-shot directional-defect gate
    spla_direct_predictor_relres: float = 0.10 # Extra Euclidean residual sanity gate for one-shot predictor
    spla_model_family: str = "auto"           # "auto" | "hinge" | "mixture"
    spla_overlap_source: str = "auto"         # "auto" | "hinge" | "responsibility"
    spla_base: str = "auto"                   # "auto" | "jacobi" | "segment_block" | "component_block"
    spla_mixture_trim: float = 1e-4           # Trim tiny responsibilities before participation-ratio overlap
    spla_mixture_graph_cols: int = 16         # Responsibility graph columns for augmented deflation

    # SPLA: high gate-participation handling / balancing
    spla_high_rho_mode: bool    = True        # legacy name: high-rho_gate pipeline (gate graph + residual Krylov + balancing)
    spla_rho_high_thresh: float = 8.0         # legacy name: threshold on rho_gate to trigger the high-participation path
    spla_rmin: int = 24                       # Ensure the coarse space never collapses below this rank in high-ρ mode
    spla_prune_metric: str = "Dinv"           # Pruning metric for columns: "Dinv" (recommended) or "Euclid"
    spla_krylov_cols: int = 12                # Residual-Krylov supplement parameters
    spla_krylov_sweeps: int = 2
    spla_krylov_inner_cg: int = 3
    spla_stall_relres_factor: float = 5.0
    spla_row_whiten: bool = False             # Optional row-whitening of residuals in the JTJ builds
    spla_lambda_floor_rel: float = 1e-10      # Gentle λ floor relative to geometry (protects from pathological near-singular phases)
    spla_rho_row_tol: float = 0.03            # deprecated alias for spla_gate_row_tol
    spla_rho_use_h: bool = False              # legacy gate statistic option; default uses g in parameter-LM
    spla_overdamped_cutoff: float = 1e99      # Cutoff for overdamped modes in the SPLA basis (relative to max diag)
    spla_use_highrho_preU: bool = False       # Try high-ρ deflation before calculating U (if high-ρ)
    spla_use_highrho_postU: bool = True       # Try high-ρ/eta deflation after calculating U
    spla_u_source: str = "auto"               # "auto" | "spla" | "ritz_curvature"; auto uses Ritz under the controller
    spla_base_scale: float = 0.5              # Ritz source: B = base_scale * diag(A)
    spla_ritz_oversample: int = 4
    spla_ritz_sweeps: int = 1
    spla_ritz_random_cols: int = 4
    spla_ritz_hinge_cols: int = 0
    spla_ritz_recycle: int = 8
    spla_ritz_eig_floor: float = 1e-10
    spla_coarse_rank: int = 16                # Ritz coarse-space cap; 0 disables coarse extraction
    spla_coarse_rank_tol: float = 0.0         # relative prune tolerance for balancing coarse directions
    spla_collision_enable: bool = True
    spla_collision_lower_enable: bool = True
    spla_collision_upper_enable: bool = True
    spla_collision_opposed_enable: bool = True
    spla_collision_radius: float = 1e-6
    spla_collision_activity_floor: float = 0.0
    spla_collision_amplitude_floor: float = 1e-12
    spla_collision_theta_target: float = 0.5
    spla_collision_gate_saturation_tol: float = 1e-8
    spla_collision_exact_duplicate_policy: str = "prune"  # "mark" | "prune"; exact duplicates should not feed coarse inverses by default
    spla_collision_rank_tol: float = 1e-10
    spla_gauge_policy_enable: bool = True     # Install exact structural softplus-gauge constraints after accepted updates
    spla_gauge_policy: str = "fixed_constraints"  # "fixed_constraints" | "off"; PR H conservative model-level policy
    spla_gauge_exact_tol: float = 1e-12       # Exact affine duplicate/opposed tolerance for structural gauges
    spla_gauge_min_amplitude: float = 1e-12   # Skip opposed gauge fixing when both amplitudes are effectively inactive
    spla_gauge_constraint_rank_tol: float = 1e-12
    spla_gauge_refresh_each_accept: bool = True
    spla_gauge_refresh_plain_pcg: bool = False # If False, no-candidate/plain-PCG SPLA routes skip exact-gauge refresh
    spla_collision_rho_gate_min: float = 0.0
    spla_collision_preflight_enable: bool = False  # Cheap geometry-only no-candidate skip before exact block assembly
    spla_collision_preflight_no_candidate_cooldown: int = 0  # Plain-PCG solves to skip after a no-candidate preflight
    spla_collision_neighbor_chunk_size: int = 1024  # Chunk size for exact radius searches when grid lookup is unsuitable
    spla_collision_neighbor_max_grid_dim: int = 8   # Use grid radius lookup only up to this whitened geometry dimension
    spla_collision_neighbor_max_grid_cells: int = 6561  # Maximum 3^d neighbor cells considered by grid lookup
    spla_collision_proposal_enable: bool = True     # Use budgeted nearest-neighbour proposals instead of broad radius scanning
    spla_collision_proposal_topk: int = 8           # Per-hinge nearest neighbours retained before the global proposal cap
    spla_collision_proposal_budget: int = 4096      # Global retained pair budget per collision detection call; 0 means uncapped
    spla_collision_proposal_exact_nmax: int = 256   # Use exact all-pairs top-k below this hinge count
    spla_collision_proposal_projection_count: int = 4  # Projection-sort passes for large budgeted neighbour proposals
    spla_collision_proposal_projection_window: int = 16 # Sorted-neighbour window per projection pass
    spla_collision_proposal_radius_guard: float = 0.0   # Optional broad absolute-distance guard; 0 disables
    spla_collision_diagnostic_pair_cap: int = 200_000  # Sample cap for distance diagnostics; detection remains exact
    spla_projected_theta_low: float = 0.5
    spla_projected_theta_high: float = 2.0
    spla_projected_screen_enable: bool = True
    spla_projected_release_enable: bool = True
    spla_projected_residual_tol: float = 1e-6
    spla_coarse_selection: str = "predicted_time"
    spla_coarse_condition_max: float = 1e12
    spla_generic_ritz_fallback: bool = True
    spla_generic_ritz_pilot_iters: int = 16
    spla_generic_ritz_dense_nmax: int = 128  # exact-B fallback may use a full basis for small frozen-LM systems
    spla_generic_ritz_oversample: int = 8
    spla_generic_ritz_random_cols: int = 0   # 0 derives a probe count from pilot_iters + generic oversample
    spla_generic_ritz_sweeps: int = 8
    spla_generic_ritz_krylov_dim: int = 64
    spla_generic_ritz_block_cols: int = 8
    spla_generic_ritz_harmonic_enable: bool = True
    spla_generic_ritz_inverse_probe_cols: int = 0  # explicit opt-in; harmonic Ritz is the default lower-tail path
    spla_generic_ritz_inverse_sweeps: int = 0
    spla_generic_ritz_inverse_cg_maxit: int = 120
    spla_generic_ritz_inverse_cg_rtol: float = 1e-8
    spla_generic_ritz_max_A_apps: int = 4096  # 0 disables the column-equivalent A-application setup budget
    spla_generic_ritz_setup_ms_budget: float = 0.0  # 0 disables wall-clock setup budget
    spla_global_candidate_rank_cap: int = 64  # over-collect certified candidates, then apply spla_coarse_rank_cap globally
    spla_leverage_diagnostic_mode: str = "off"  # "off" | "small_system" | "periodic" | "full"
    spla_balance_enable: bool = True          # Wrap selected SPLA preconditioner in the two-level balancing inverse
    spla_legacy_projected_deflation: bool = False  # experimental opt-in for the old projected private deflation path
    spla_segment_block_exact_enable: bool = True  # Build segment blocks from the full weighted LM residual rows when possible
    spla_native_exact_products_enable: bool = True # Use provider-native exact segment-block products when available
    spla_exact_block_setup_ms_budget: float = 0.0  # 0 disables; skip certified SPLA if prior exact-block setup exceeded this
    spla_exact_block_max_parameters: int = 0   # 0 disables; skip exact segment-block setup above this solve size
    spla_segment_block_graph_aggregate_enable: bool = False  # Opt-in merge of strongly coupled exact segment blocks before factoring
    spla_segment_block_graph_aggregate_max_params: int = 4096
    spla_dense_oracle_enable: bool = True     # Allow explicit dense weighted-row oracle for small-system diagnostics/snapshots
    spla_dense_oracle_max_n: int = 4096       # 0 disables parameter cap for the dense oracle
    spla_dense_oracle_max_rows: int = 0       # 0 disables row cap; spla_certificate_max_rows still applies to certificates
    spla_dense_oracle_max_bytes: int = 0      # 0 disables dense R_total x n byte cap
    spla_streaming_batch_max_bytes: int = 0   # 0 disables per-provider weighted-Jacobian batch byte cap
    spla_hard_schur_enable: bool = False      # Exact hard-coordinate Schur route for matrix-free SPLA/LM
    spla_hard_schur_budget: int = 2048        # Maximum selected hard coordinates h, independent of thin coarse rank r
    spla_hard_schur_min_parameters: int = 0   # Minimum solve size before trying hard Schur
    spla_hard_schur_selector: str = "hybrid_trace_rhs"  # "hybrid_trace_rhs" | "trace" | "rhs"
    spla_hard_schur_true_residual_every: int = 25  # True Schur residual recompute cadence inside reduced PCG
    spla_hard_schur_validation_probes: int = 2     # Deterministic A_HH-vs-full-A probes before Cholesky
    spla_hard_schur_validation_tol: float = 0.0    # 0 -> dtype-aware default
    spla_hard_schur_residual_safety_factor: float = 1.0 # Final full residual acceptance factor; 1.0 means certify at requested tolerance
    spla_hard_schur_condition_diagnostics_enable: bool = False # Optional full eigvalsh(A_HH) condition diagnostic
    spla_hard_schur_product_chunk_cols: int = 16   # Selected-column product chunk for exact A_HH assembly
    spla_hard_route_allow_generic_products: bool = False # Validation opt-in: allow normal/JVP products when selected-normal is unavailable
    spla_hard_route_allow_dense_oracle: bool = False # Validation opt-in: allow dense weighted-row oracle for hard routes
    spla_hard_schur_base_pilot_enable: bool = True # Run a short reusable base-PCG pilot before hard-Schur economics
    spla_hard_schur_base_pilot_iters: int = 32
    spla_hard_block_enable: bool = True       # After A_HH is factored, try full-space hard-block PCG before Schur
    spla_hard_block_pilot_iters: int = 4
    spla_hard_block_hysteresis: float = 0.15
    spla_hard_schur_solve_iter_slack: float = 1.5 # Cap reduced PCG to slack * predicted reduced iterations
    spla_hard_schur_min_base_pcg_iters: int = 64   # Require recent full-space base-PCG evidence before hard-Schur launch
    spla_hard_schur_cooldown_break_base_iters: int = 512  # Reconsider hard-Schur early when base PCG becomes expensive
    spla_hard_schur_max_hard_fraction: float = 0.75 # Keep a meaningful Schur complement; 0 disables this guard
    spla_hard_schur_min_complement_parameters: int = 256 # Minimum complement size after hard-block selection; 0 disables
    spla_hard_schur_cost_model_enable: bool = True # Decline before hard-block assembly when base PCG is predicted cheaper
    spla_hard_schur_cost_force: bool = False       # Force hard-Schur even when the hard-Schur cost model predicts no speedup
    spla_hard_schur_cost_hysteresis: float = 0.20
    spla_hard_schur_cost_min_savings_ms: float = 0.0
    spla_hard_schur_cost_base_iters: int = 0       # 0 -> maxit/history estimate for exact-block base PCG
    spla_hard_schur_cost_schur_iters: int = 0      # 0 -> fraction of estimated base iterations
    spla_hard_schur_cost_schur_iter_fraction: float = 0.30
    spla_hard_schur_cost_assembly_ms: float = 0.0  # Fallback fixed estimates, superseded by observed hard-Schur timings
    spla_hard_schur_cost_damping_refactor_ms: float = 0.0
    spla_hard_schur_cost_factor_ms: float = 0.0
    spla_hard_schur_cost_complement_precond_ms: float = 0.0
    spla_hard_schur_cost_complement_apply_ms: float = 0.0
    spla_hard_schur_cost_rhs_reduction_ms: float = 0.0
    spla_hard_schur_cost_ritz_setup_ms: float = 0.0
    spla_hard_schur_cost_schur_matvec_ms: float = 0.0
    spla_hard_schur_cost_hard_solve_ms: float = 0.0
    spla_hard_schur_cost_reconstruction_ms: float = 0.0
    spla_hard_schur_cost_full_residual_ms: float = 0.0
    spla_hard_schur_cost_history_weight: float = 0.35
    spla_hard_schur_ritz_enable: bool = False      # Optional thin Ritz correction on the reduced Schur operator
    spla_hard_schur_ritz_rank_cap: int = 32
    spla_hard_schur_ritz_cost_gate_enable: bool = True # Gate reduced Ritz setup against predicted remaining Schur work
    spla_hard_schur_ritz_min_predicted_schur_iters: int = 128
    spla_hard_schur_ritz_max_setup_fraction: float = 0.25
    spla_certificate_mode: str = "off"        # "off" | "damping_only" | "full" | "auto"; rigorous overlap diagnostics
    spla_certificate_every: int = 0
    spla_certificate_max_rows: int = 0
    spla_certificate_max_blocks: int = 0
    spla_certificate_build_graph: bool = True
    spla_certificate_compute_coherence: bool = False
    spla_certificate_row_batch_size: int = 256
    spla_certificate_graph_aggregate_threshold: float = 0.0
    spla_exact_diagnostics_max_n: int = 0     # 0 disables dense eig diagnostics; set a positive n cap to enable


    # direct-solve SPLA predictor (cheap, no CG)
    direct_predictor_enable: bool = True
    direct_predictor_min_n: int = 256         # try predictor only if n>=this
    direct_predictor_tau_c: float = 0.75      # relres gate: tau(λ)=c*λ/(λ+medJ)
    direct_predictor_validation: str = "both" # "euclidean" | "minv" | "both"; "both" preserves rollout behavior
    direct_predictor_kappa_target: float = 3.0  # legacy/no-op; use direct_predictor_tau_eff
    direct_predictor_tau_eff: Optional[float] = None  # explicit directional M^{-1} residual threshold; default 0.5
    direct_predictor_use_U: str = "never"     # "never" | "cached" | "auto"
    direct_predictor_u_source: str = "spla"   # "spla" | "ritz_curvature" | "dense_curvature"; dense is an oracle/lab path
    direct_predictor_base_scale: float = 1.0  # B = base_scale * diag(A); <1 helps PSD Woodbury updates under-approximate A
    direct_predictor_base_scale_auto: bool = False  # dense_curvature: choose 0.8*lambda_min(D^-1/2 A D^-1/2)
    direct_predictor_ritz_oversample: int = 8
    direct_predictor_ritz_sweeps: int = 1
    direct_predictor_ritz_random_cols: int = 8
    direct_predictor_ritz_hinge_cols: int = 16
    direct_predictor_ritz_recycle: int = 8
    direct_predictor_rank: int = 12           # only if use_U != "never"
    direct_predictor_rank_policy: str = "fixed"  # "fixed" | "residual_grow"
    direct_predictor_rank_step: int = 8       # rank increment for residual_grow
    direct_predictor_rank_max: int = 32       # max rank for residual_grow
    # Direct predictor auto-disable
    direct_predictor_disable_after: int = 100
    direct_predictor_cooldown: int = 50
    direct_predictor_reprobe_every: int = 50
    direct_predictor_near_miss_factor: float = 1.25


    # Local-manifold subspace LM (direct path)
    local_manifold_enable: bool = True
    local_manifold_warmup_iters: int = 100    # do not attempt local-manifold solve before this outer iteration
    lm_subspace_min_n: int = 128              # try only if n >= this
    lm_subspace_rank: int = 16                # target r (after QR)
    lm_subspace_include_grad: bool = True     # include g' column
    lm_subspace_use_U: str = "cached"         # "never"|"cached"|"auto"
    lm_subspace_random_cols: int = 0          # append up to k deterministic random probe directions
    lm_subspace_use_prev: int = 1             # take up to k previous steps
    lm_subspace_use_secant_global: bool = False  # append the previous accepted GN-vs-secant mismatch vector when available
    lm_subspace_use_secant_top: int = 0       # append up to k previous-step columns localized to top secant-mismatch segments
    lm_subspace_secant_min_mismatch: float = 0.0  # require at least this per-segment secant mismatch before adding a localized column
    lm_subspace_tau_c: float = 0.6            # relres gate: τ(λ)=c·λ/(λ+medJ)
    exact_curvature_enable: bool = False      # experimental exact-curvature v1: add signed residual-Hessian correction only in the reduced local-subspace solve
    exact_curvature_mode: str = "reduced_subspace"  # currently only "reduced_subspace" is supported
    exact_curvature_apply_correction: bool = True  # if False, keep the exact-aware response sketch / guarded reduced solve but do not inject the signed reduced correction
    exact_curvature_probe_cols: int = 0       # if >0, use this many deterministic probe columns for an exact-aware response sketch that augments the heuristic local basis
    exact_curvature_max_batches: int = 1      # per residual module batch budget for the exact correction assembly (0/None => full module iterator)
    exact_curvature_min_stable_accepts: int = 3  # require this many accepted LM steps since the last reset before firing the exact lane
    exact_curvature_min_lomj: float = 1e-4    # skip when λ/medJ is below this (near-pure Newton / low-damping regime)
    exact_curvature_max_lomj: float = 1e3     # skip when λ/medJ is above this (damping-dominated regime)
    exact_curvature_secant_gate_enable: bool = True   # when enough recent secant history exists, require persistent GN-vs-secant mismatch before firing the exact lane
    exact_curvature_secant_min_pairs: int = 3         # minimum completed accepted-step secant pairs before the secant gate becomes active
    exact_curvature_secant_mismatch_thresh: float = 0.25  # median GN-vs-secant mismatch threshold for Exact Curvature
    exact_curvature_secant_cosine_max: float = 0.95       # require poor median secant alignment (cos <= threshold) or large curvature mismatch
    exact_curvature_secant_dir_curv_mismatch_thresh: float = 0.5  # median directional-curvature mismatch threshold
    exact_curvature_eig_floor_rel: float = 1e-8  # floor reduced eigenvalues relative to the GN reduced median diagonal
    exact_curvature_shift_rel: float = 1e-8   # extra trust shift relative to the GN reduced median diagonal
    # Local subspace auto-disable
    lm_subspace_disable_after: int = 100
    lm_subspace_cooldown: int = 50
    lm_subspace_reprobe_every: int = 50
    lm_subspace_near_miss_factor: float = 1.25


    # annealing controls (for IncrementalTrainer)
    anneal_max_step_norm: float | None = 1.0
    anneal_allow_rise: float          = 1.0   # allow up to 100% rise per anneal step
    anneal_backtrack_shrink: float    = 0.5
    anneal_backtrack_max_tries: float = 6
    ext_rhs_budget_ratio: float | None = 0.5  # ≤ 1.0, scale external gradient to this fraction of data gradient norm

    # backtracking line search (generally recommended)
    use_backtracking: bool = True
    backtrack_max_tries: int = 5
    backtrack_shrink: float  = 0.5
    backtrack_c1: float      = 1e-4
    backtrack_quad_clip: tuple[float, float] = (0.1, 0.5)

    # acceptance objective evaluation policy
    acceptance_eval_mode: str = "full"       # "full" (legacy) | "staged"
    acceptance_probe_batches: int = 1        # first-stage batch budget when acceptance_eval_mode="staged"
    acceptance_confirm_batches: int = 4      # second-stage batch budget (<=0 disables stage-2)
    acceptance_stage_rel_band: float = 0.02  # reject early only if candidate is worse by more than this relative band
    acceptance_full_on_accept: bool = True   # run full-dataset objective before final accept
    acceptance_loss_cache_enable: bool = True      # cache repeated acceptance objective evaluations within one LM iteration
    acceptance_loss_cache_max_entries: int = 256   # cache is cleared once this cap is reached
    acceptance_early_stop_enable: bool = True      # short-circuit objective evaluation when candidate already exceeds reject threshold (auto-disabled under distributed mode)
    acceptance_eval_reorder_enable: bool = True    # reorder provider evaluations (EMA-guided) to trigger early-stop sooner (only active when early-stop is active)
    acceptance_eval_reorder_decay: float = 0.85    # EMA decay for per-provider contribution scores (higher=slower adaptation)
    acceptance_adaptive_batches_enable: bool = True  # adapt staged probe/confirm batch budgets from recent acceptance outcomes
    acceptance_probe_batches_min: int = 1            # lower bound for adaptive probe batches
    acceptance_probe_batches_max: int = 0            # 0 => auto cap from base probe budget
    acceptance_confirm_batches_max: int = 0          # 0 => auto cap from base confirm budget
    acceptance_adaptive_margin_lo: float = 0.15      # near-threshold band fraction -> increase budgets
    acceptance_adaptive_margin_hi: float = 0.50      # decisive-margin fraction -> decrease budgets

    # dogleg hybrid (optional, opt-in)
    use_dogleg_hybrid: bool = False
    dogleg_when: str = "on_reject"            # "on_reject" | "always" (always = also consider when LM improves)
    dogleg_radius_policy: str = "lm_norm"     # "lm_norm" (Δ = ||h_LM|| in chosen norm)
    dogleg_variant: str = "steihaug"          # "steihaug" | "powell"
    dogleg_max_cg_iters: int = 30
    dogleg_rtol: float = 3e-3

    # quadratic extrapolation (generally recommended)
    use_quadratic_extrapolation: bool = True
    quadratic_buffer_size: int = 10
    initial_quadratic_jump: float = 5.0
    quad_window: int = 100
    quad_min: int = 1
    quad_max: Optional[int] = None

    # linear refinement solution after the LM update for any linear parameters in the final model stage (highly recommended)
    auto_enable_linear_refinement: bool = True     # This needs to be False to completely disable "linear refinement"
    linear_refinement: bool = True                 # Start with this setting; may be turned off and on dynamically.
    linref_lam_over_medJ_thresh: float = 1e3       # threshold used by the auto-enable heuristic

    # --- Coupled-bucket control ---------------------------------------------------
    # (1) Solve *all* parameters in one global LM system, ignoring separability?
    force_simultaneous_solution: bool = False
    # (3) Policy for partially-coupled buckets that share parameters across outputs.
    #     "simultaneous": sum all per-output contributions into one unioned system and solve once (default; mathematically exact for linearized LM).
    #     "sequential_channels": (placeholder) would sweep outputs; currently falls back to "simultaneous".
    coupled_bucket_strategy: str = "simultaneous"  # "simultaneous" | "sequential_channels"
    # Ordering for a potential sequential sweep across outputs.
    coupled_bucket_order: str = "by_output"        # "by_output" | "by_gradnorm"

    # ------------------------------------------------------------------
    # Segment-cluster (RAS) LM for segmented providers
    # ------------------------------------------------------------------
    # When enabled, segmented providers can be optimized using a
    # restricted-additive-Schwarz style sweep over segment clusters.
    # This can dramatically reduce the size of any individual normal-
    # equations solve, while still propagating cross-segment coupling via
    # overlap-aware halos.
    segment_cluster_enable: bool = False
    segment_cluster_rebuild_every: int = 20         # rebuild overlap graph / clustering cadence (outer its)
    segment_cluster_sweeps: int = 1                 # number of RAS sweeps per LM iteration
    segment_cluster_core_size: int = 8              # target number of segments per core cluster
    segment_cluster_halo_hops: int = 1              # halo expansion hops (1 == immediate neighbors)
    segment_cluster_halo_topk: int = 12             # per-core-seg neighbor cap added to halo

    # overlap-graph construction
    segment_cluster_graph_batches: int = 1          # how many data batches to use when estimating w_{bos}
    segment_cluster_row_topk: int = 8               # per-row sparsification for MᵀM accumulation
    segment_cluster_row_tol: float = 0.03           # keep entries >= tol * row_max
    segment_cluster_edge_topk: int = 24             # max neighbors kept per segment
    segment_cluster_edge_tol: float = 0.02          # drop edges below this normalized overlap
    segment_cluster_use_h: bool = False             # use h=σ(1-σ) instead of σ when building w_{bos}

    # Baseline handling for frozen-segment residuals:
    #  - "incremental": compute f_total once, then per color evaluate f_core_old + f_core_new (≈3x full-seg cost/sweep)
    #  - "incremental_cached_contrib": compute baseline as sum of per-color core contributions and cache them
    #       (avoids f_core_old eval; ≈2x full-seg cost/sweep under additivity)
    #  - "full_per_color": recompute f_total from all segments at each color (slowest, most robust)
    segment_cluster_baseline_mode: str = "incremental"

    # overlap penalty (optional, gently encourages orthogonality)
    segment_cluster_penalty_enable: bool = True
    segment_cluster_penalty_mu0: float = 0.0        # 0 disables; set small (e.g. 1e-4..1e-2) for experiments
    segment_cluster_penalty_mu_decay: float = 0.95  # anneal per outer iteration
    segment_cluster_penalty_mu_min: float = 0.0
    segment_cluster_penalty_curv_diag: bool = True  # inject diagonal curvature approximation into JTJ

    # batched cluster solves (direct_solve only): collect all same-color
    # cluster systems, pad to common size, solve in one torch.linalg.solve call.
    segment_cluster_batch_solve: bool = True

    # lightweight diagnostics/logging
    segment_cluster_log: bool = True

    # Schur-complement reduction (for models with some linear substructure)
    use_schur: bool           = False         # global enable
    schur_prefer_dense: bool  = False         # use dense S_λ when A.has_dense and fits
    schur_inner_tol: float    = 1e-6          # CG tol in eliminated subspace
    schur_inner_maxiter: int  = 100           # CG iters in eliminated subspace

    # Separability parameters:
    # This is generally not needed for the "segmented" models, as they automatically have separated parameter blocks.
    # However, it may be useful in some cases. The additional probing is expensive, so it is off by default.
    enforce_separable: bool = False # whether to enforce separable parameter blocks in the model
    separability_rel_tol: float = 1e-8  # cutoff for |∂r/∂p| relative to max grad (for Jacobian sparsity detection)
    reprobe_separable_every: Optional[int] = 500       # epochs, None => never

    # Parameter scaling (geometry-only)
    # Enable column scaling once the LM step is curvature-dominated:
    # gate:  λ / median(diag(JᵀJ)) ≤ τ, with τ defaulting to sqrt(machine_eps(dtype)).
    enable_parameter_scaling: bool = True               # Do we *try* to turn on parameter scaling on?
    parameter_scaling_iter_min: int = 0                 # optional backstop; 0 = no wait
    scaling_lam_over_medJ_thresh: float = 1e-13         #
    scaling_min_accepted_steps: int = 50                # optional warmup in accepted steps
    scaling_freeze_iters: int = 75                      # keep S fixed for this many iterations after enabling

    # Dense direct Cholesky solve. Can only be used if LM_strategy="direct_solve".
    direct_cholesky: bool = True

    # Colinearity warning (for segmented models)
    colinearity_warning_enable: bool = True   # one-time startup warning for severe K-direction crowding / overlap
    colinearity_warning_tau: float = 0.95     # channel-level K-vector threshold |cos| > tau
    colinearity_warning_group_tau: float = 0.95  # grouped whole-segment K threshold |cos| > tau
    colinearity_warning_cross_frac: float = 0.10  # warn when this fraction of cross-segment channel pairs exceed tau
    colinearity_warning_min_offenders: int = 8    # and at least this many channel-level offenders are present

    # Collinear reseeding (for segmented models)
    enable_reseeding: bool = False            # whether to allow reseeding of segments that are colinear with others
    max_reseeds: int = 50                     # maximum number of reseeds allowed in one run
    reseed_iter_cutoff: int = 1000            # reseed segments only if iteration count is below this threshold

    # L-BFGS escape hatch (when LM stalls on consecutive rejections)
    lbfgs_escape_enable: bool = True         # enable the L-BFGS escape mechanism
    lbfgs_escape_gate: int = 5               # consecutive rejections before triggering L-BFGS
    lbfgs_escape_max_iter: int = 20          # max L-BFGS iterations per escape attempt
    lbfgs_escape_memory: int = 10            # L-BFGS history size (number of curvature pairs)
    lbfgs_escape_max_attempts: int = 10      # max escape attempts per optimizer run
    lbfgs_escape_lambda_increases_per_attempt: int = 1  # if >1, only trigger on every Nth lambda-increase event

    # Warm one-shot L-BFGS probe (fires on each lambda increase before full interlude)
    lbfgs_warm_enable: bool = True           # master toggle
    lbfgs_warm_memory: int = 10              # ring buffer capacity
    lbfgs_warm_curvature_eps: float = 1e-8   # s^T y >= eps * ||s|| * ||y|| guard
    lbfgs_warm_full_gate: int = 5            # consecutive warm failures before full interlude
    lbfgs_warm_secant_gate_enable: bool = True      # gate the warm one-shot probe on persistent GN-vs-secant mismatch
    lbfgs_warm_secant_window: int = 5               # rolling window length for global secant mismatch statistics
    lbfgs_warm_secant_min_pairs: int = 3            # minimum completed accepted-step secant pairs before gating can fire
    lbfgs_warm_secant_min_stable_accepts: int = 3   # require this many accepted LM steps since the last soft reset / discontinuity
    lbfgs_warm_secant_mismatch_thresh: float = 0.25 # median GN-vs-secant mismatch threshold for the warm rescue gate
    lbfgs_warm_secant_cosine_max: float = 0.95      # require poor median secant alignment (cos <= threshold) or large curvature mismatch
    lbfgs_warm_secant_dir_curv_mismatch_thresh: float = 0.5  # median directional-curvature mismatch threshold
    lbfgs_warm_secant_reject_gate: int = 2          # also require repeated rejects or weak rho before firing warm rescue
    lbfgs_warm_secant_rho_max: float = 0.25         # weak-rho threshold used by the warm rescue gate

    # Stochastic LM
    subsample_batches: int | None = None      # Implement "Stochastic LM"? (solution on mini-batches, update check on full dataset). Disabled if None or <= 0

    # Geodesic acceleration (occasionally useful)
    use_geodesic_acceleration: bool = False   # Geodesic acceleration switch.
    ga_alpha: float = 0.1                     # coefficient in p + h + alpha a
    ga_max_ratio: float = 0.8                 # ||a|| <= ga_max_ratio  ||h||
    ga_lam_min: float = 1e-6                  # minimum λ for geodesic acceleration to be used. Do not expect GA to be useful when lambda is small.

    # constraints
    constraints_method: str = "range_space"   # 'range_space' | 'penalty'
    constraint_penalty: float = 1e3
    constraint_tol: float = 1e-8
    max_active_set_iters: int = 3

    # bookkeeping / misc
    Time_max: Optional[float] = None          # seconds
    verbose: bool = True
    val_dataset_check: bool = True
    verbose_action_angles: bool = False
    force_provider_sync: bool = False

    # logging configuration (optional, improves over simple print statements)
    log_level: Optional[int] = None           # logging.DEBUG, logging.INFO, etc. If None, inferred from verbose
    log_file: Optional[str] = None            # if provided, logs will also be written to this file
    log_format: Optional[str] = None          # custom log format string
    log_to_console: bool = True               # if False, only logs to file (requires log_file to be set)
    observability_enable: bool = False        # collect structured per-iteration optimizer telemetry
    observability_every: int = 1              # emit one structured record every N LM iterations when observability is enabled
    observability_history_max: int = 512      # in-memory ring-buffer length for structured telemetry snapshots
    observability_jsonl: Optional[str] = None # optional JSONL sink for structured telemetry snapshots

    # ------------------------------------------------------------------
    # Anneal configuration (consumed primarily by the trainer)
    # ------------------------------------------------------------------
    # Canonical key (new):
    epochs_anneal: int = 0                    # 0 disables Anneal subphase
    anneal_strategy: str = "fs_diversity"     # 'fs_diversity' | 'd_opt' | 'a_opt' | 'mixed' | 'none'
    anneal_batch_size: int = 1024
    anneal_temperature0: float = 0.25         # observation 'temperature' at start of C; cools to 0
    anneal_beta0: float = 0.05                # initial weight for fs-diversity external gradient
    anneal_decay: float = 0.1                 # multiplicative end factor for beta (beta_end = beta0 * anneal_decay)
    cond_restrict_to: str = "new"             # 'new' or 'all' segments during anneal (fs-diversity respects this)
    null_kicks_per_epoch: int = 0             # disabled by default
    anneal_mu0: float = 0.02                  # initial weight for D/A-opt gradient
    cond_variant: str = "D"                   # 'D' or 'A'
    cond_k: int = 4                           # number of low-rank probes

    # Compatibility-appended fields: do not shift legacy positional arguments.
    robust_scale: str = "none"                # "none"|"mad" residual scale estimation

    # Experimental multi-objective cone diagnostics / direct-LM intervention.
    # Objective modules opt in with ``rm.cone_objective = True`` and may expose
    # a human-readable ``rm.cone_label``. ``diagnose`` never changes a step.
    cone_aware_mode: str = "none"              # none|diagnose|harmonic_on_conflict|harmonic_on_violation
    cone_feasibility_tol: float = 1e-10        # relative feasibility/conflict tolerance
    cone_diagnostic_every: int = 1             # diagnose cadence; intervention runs every iteration
