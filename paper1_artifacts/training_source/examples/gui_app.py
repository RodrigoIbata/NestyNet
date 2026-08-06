# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"streamlit run examples/gui_app.py"

import ast
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import altair as alt
import pandas as pd
import streamlit as st
import torch

from nestynet.default_setup import initialize_environment
from nestynet.mcp import RunStore, to_jsonable
from nestynet.optimizer.config import LMConfig

# Initialize environment
initialize_environment(seed=42)

st.set_page_config(page_title="NestyNet Fitter", layout="wide")

st.title("NestyNet Fitting GUI")

EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
FITTING_DIR = os.path.join(EXAMPLES_DIR, "fitting")
DEFAULT_SCRIPT_NAME = "fit_simple.py"
# Manual aliases for legacy names that are not a plain "drop NestyNet_" rename.
LEGACY_SCRIPT_ALIASES = {
    "NestyNet_fit_simple.py": "fit_simple.py",
    "NestyNet_fit_complex_DualSeg.py": "fit_complex_dual.py",
    "NestyNet_fit_constrained_decay.py": "fit_constrained.py",
    "NestyNet_fit_RAS.py": "fit_ras_clustering.py",
    "phase6_benchmark_fit_simple.py": "fit_simple.py",
    "phase6_benchmark_fit_ras.py": "fit_ras_clustering.py",
    "benchmark_fit_simple.py": "fit_simple.py",
    "benchmark_fit_ras.py": "fit_ras_clustering.py",
}


def _script_has_setup(script_path: str) -> bool:
    try:
        with open(script_path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=script_path)
    except Exception:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "setup":
            return True
    return False


def _discover_fitting_scripts(script_dir: str):
    if not os.path.isdir(script_dir):
        return [], []
    all_scripts = sorted(
        [
            f
            for f in os.listdir(script_dir)
            if f.endswith(".py") and os.path.isfile(os.path.join(script_dir, f))
        ]
    )
    runnable_scripts = [f for f in all_scripts if _script_has_setup(os.path.join(script_dir, f))]
    return runnable_scripts, all_scripts


def _resolve_script_path(script_dir: str, script_path: str) -> str:
    script_name = os.path.basename(script_path) if script_path else DEFAULT_SCRIPT_NAME
    all_scripts = (
        [
            f
            for f in os.listdir(script_dir)
            if f.endswith(".py") and os.path.isfile(os.path.join(script_dir, f))
        ]
        if os.path.isdir(script_dir)
        else []
    )
    dynamic_aliases = {f"NestyNet_{name}": name for name in all_scripts}
    # Manual aliases take precedence over generic strip-prefix aliases.
    aliases = dict(dynamic_aliases)
    aliases.update(LEGACY_SCRIPT_ALIASES)

    script_name = aliases.get(script_name, script_name)
    if script_name.startswith("NestyNet_"):
        stripped = script_name[len("NestyNet_") :]
        if stripped in all_scripts:
            script_name = stripped

    candidate = os.path.join(script_dir, script_name)
    if os.path.isfile(candidate):
        return candidate
    fallback = os.path.join(script_dir, DEFAULT_SCRIPT_NAME)
    if os.path.isfile(fallback):
        return fallback
    return candidate


# Initialize session state for file paths
if 'data_filepath' not in st.session_state:
    st.session_state.data_filepath = 'data/pb011_I_12_11_data.csv'
if 'script_filepath' not in st.session_state:
    default_script_path = os.path.join(FITTING_DIR, DEFAULT_SCRIPT_NAME)
    st.session_state.script_filepath = default_script_path
else:
    st.session_state.script_filepath = _resolve_script_path(
        FITTING_DIR, st.session_state.script_filepath
    )

def open_file_dialog(title, file_extensions=None, initialdir=None):
    """Open native macOS file dialog using AppleScript and return selected path."""
    # Build the AppleScript command that returns POSIX path directly
    script_parts = ['choose file']
    script_parts.append(f'with prompt "{title}"')

    # Add initial directory if specified
    if initialdir and os.path.exists(initialdir):
        script_parts.append(f'default location POSIX file "{initialdir}"')

    # Build full script to get POSIX path
    choose_cmd = ' '.join(script_parts)
    script = f'POSIX path of ({choose_cmd})'

    try:
        # Run AppleScript using osascript
        result = subprocess.run(
            ['osascript', '-e', script],
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )

        if result.returncode == 0:
            filepath = result.stdout.strip()
            # Filter by extension if specified (since AppleScript filtering is complex)
            if file_extensions and filepath:
                file_ext = os.path.splitext(filepath)[1].lstrip('.')
                if file_ext not in file_extensions:
                    st.warning(f"Selected file doesn't have expected extension: {', '.join(file_extensions)}")
            return filepath if filepath else None
        else:
            # User cancelled (returncode 1) or error occurred
            return None
    except Exception as e:
        st.error(f"Error opening file dialog: {e}")
        return None

# --- Sidebar Configuration ---
st.sidebar.header("General Settings")

# Data file selection
st.sidebar.subheader("Data File")
if st.sidebar.button("Choose Data File"):
    initialdir = None
    if os.path.exists(st.session_state.data_filepath):
        initialdir = os.path.dirname(os.path.abspath(st.session_state.data_filepath))

    selected_path = open_file_dialog(
        title="Select Data File",
        file_extensions=["csv"],  # macOS file type identifiers
        initialdir=initialdir
    )
    if selected_path:
        st.session_state.data_filepath = selected_path

st.sidebar.text_input("Selected data file:", value=st.session_state.data_filepath, disabled=True, key="data_display")
filepath = st.session_state.data_filepath

# Script selection
st.sidebar.subheader("Fitting Script")

# Find GUI-compatible scripts in the fitting directory
runnable_scripts, all_scripts = _discover_fitting_scripts(FITTING_DIR)
available_scripts = runnable_scripts if runnable_scripts else all_scripts

if available_scripts:
    # Get current script name for default index
    current_script_name = os.path.basename(
        _resolve_script_path(FITTING_DIR, st.session_state.script_filepath)
    )
    if current_script_name not in available_scripts:
        current_script_name = available_scripts[0]
    default_index = available_scripts.index(current_script_name)

    selected_script = st.sidebar.selectbox(
        "Choose script:",
        available_scripts,
        index=default_index,
        key="script_selector"
    )

    # Update session state when selection changes
    new_script_path = os.path.join(FITTING_DIR, selected_script)
    if new_script_path != st.session_state.script_filepath:
        st.session_state.script_filepath = new_script_path

    script_path = st.session_state.script_filepath
    if runnable_scripts and len(runnable_scripts) < len(all_scripts):
        hidden = [s for s in all_scripts if s not in runnable_scripts]
        preview = ", ".join(hidden[:4])
        suffix = " ..." if len(hidden) > 4 else ""
        st.sidebar.caption(
            f"Showing {len(runnable_scripts)} GUI-compatible scripts (have `setup(...)`). "
            f"Hidden: {preview}{suffix}"
        )
    elif (not runnable_scripts) and all_scripts:
        st.sidebar.warning("No scripts with `setup(...)` found; showing all `.py` files.")
else:
    st.sidebar.warning("No fitting scripts found in examples/fitting/")
    script_path = st.session_state.script_filepath

st.sidebar.markdown("---")

# Training parameters
epochs_lm = st.sidebar.number_input("Epochs", min_value=1, value=1000)
batch_size = st.sidebar.number_input("Batch Size", min_value=1, value=2000)
model_base_name = st.sidebar.selectbox("Model Base Name", ["G_Model"], index=0)
gmodel_scale = st.sidebar.number_input("GModel Scale", value=0.1)
num_segments = st.sidebar.number_input("Num Segments", min_value=1, value=20)

st.sidebar.markdown("---")
st.sidebar.header("MCP Run Export")
mcp_export_enable = st.sidebar.checkbox("Export run artifacts for MCP", value=True)
default_mcp_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "mcp_runs"))
mcp_runs_root = st.sidebar.text_input("MCP runs directory", value=default_mcp_root)

st.sidebar.markdown("---")
st.sidebar.header("Optimizer Configuration (LMConfig)")

GROUP_HELP = {
    "Distributed Training": "Device / process layout for the LM optimiser (single-process vs data-parallel).",
    "Damping": "Core Levenberg–Marquardt damping λ and how it is adapted after accepted/rejected steps.",
    "Over-damping Guard": "Protects against extremely large λ; can switch to gradient steps when LM becomes over-damped.",
    "Iteration Control": "Iteration limits and how often to perform expensive checks and logging.",
    "Tolerances": "Small numerical epsilons and convergence thresholds used for LM convergence and refinement.",
    "PCG / Block Options": "Choice of Hessian representation and block-diagonal preconditioner used inside PCG.",
    "SPLA PCG Solver": "Segment-Native Preconditioning Linear Algebra (SPLA) preconditioner for PCG when enabled.",
    "SPLA Recycling & Growth": "How SPLA reuses and grows its low-rank subspace over iterations.",
    "SPLA High-Overlap / Deflation": "Handling of high-curvature directions and deflation strategies in SPLA.",
    "Direct-Solve SPLA Predictor": "Cheap dense predictor step that guesses the LM step before running PCG.",
    "Local-Manifold Subspace LM": "Local subspace LM updates restricted to an approximate low-dimensional manifold.",
    "Annealing Controls": "Outer trainer / annealing controls: batch size, temperature schedule, null kicks, etc.",
    "Backtracking Line Search": "Scalar line-search on top of LM steps when a full step increases χ².",
    "Dogleg Hybrid": "Blend of LM with a dogleg trust-region step in difficult curvature regimes.",
    "Quadratic Extrapolation": "Quadratic extrapolation on θ to accelerate convergence near the minimum.",
    "Linear Refinement": "Final linear least-squares refinement once LM has essentially converged.",
    "Coupled-Bucket Control": "Controls how multi-bucket residual terms are solved jointly vs sequentially.",
    "Schur-Complement Reduction": "Options for eliminating linear subsets via Schur complements before LM.",
    "Separability Parameters": "Heuristics to probe and exploit parameter separability to reduce coupling.",
    "Parameter Scaling": "Automatic parameter scaling derived from JᵀJ curvature to improve conditioning.",
    "Collinear Reseeding": "Reseeds nearly collinear segments in segmented models to avoid degeneracy.",
    "Stochastic LM": "Subsampling options for stochastic / mini-batch LM.",
    "Geodesic Acceleration": "Second-order geodesic correction on top of LM for faster convergence.",
    "Constraints": "Hyperparameters for parameter-space constraints (active set / penalties).",
    "Bookkeeping / Misc": "Wall-clock limits, verbosity and validation checks.",
}

FIELD_HELP = {
    "distributed_mode": '"none" for single-process LM; "data" for simple data-parallel LM across workers.',
    "dist_backend": "Torch distributed backend string (e.g. 'nccl', 'gloo').",
    "scale_stateless_providers": "If True, normalises contributions from providers that do not own parameters.",
    "lambda_scheme": "Damping update rule: 'marquardt' vs 'dennis_more'.",
    "use_rho_with_marquardt": "Use the model/actual reduction ratio ρ̂ to gate Marquardt λ updates.",
    "lam0": "Initial damping λ at iteration 0.",
    "lam_decrease_factor": "Factor by which λ is divided after a successful step.",
    "lam_increase_factor": "Factor by which λ is multiplied after a rejected step.",
    "lam_min": "Lower bound on λ (avoids pure Gauss–Newton in poorly conditioned problems).",
    "lam_max": "Upper bound on λ to avoid total regularisation.",
    "overdamped_ratio": "Threshold for declaring LM over-damped (λ compared to median curvature).",
    "enable_overdamped_grad_step": "Allow a switch to gradient-descent-like steps when λ is huge.",
    "max_iter": "Maximum number of LM outer iterations.",
    "iter_check": "How often (in iterations) to run expensive checks and diagnostics.",
    "iter_info": "If True, print per-iteration diagnostics to stdout.",
    "tiny": "Small epsilon to avoid division by zero in internal ratios.",
    "vtiny": "Stricter epsilon used only in rare edge cases.",
    "chisq_tol": "Relative χ² improvement threshold for convergence.",
    "refine_tol": "Tolerance for final linear refinement stage.",
    "LM_strategy": "Hessian handling: None→auto, 'explicit' builds JᵀJ, 'matfree' uses JVP/VJP, 'direct_solve' builds dense systems.",
    "enable_block_precond": "Turn on block-diagonal preconditioner built from LM blocks.",
    "precond_when": '"auto" lets the optimiser decide when to build a preconditioner; "always"/"never" override this.',
    "precond_block_dense_cutoff": "Maximum block size to densify for Cholesky in the preconditioner.",
    "precond_mem_frac": "Maximum fraction of free memory to spend on dense block preconditioning.",
    "spla_enable": "Enable SPLA low-rank preconditioner inside PCG.",
    "spla_mode": "SPLA mode: 'woodbury', 'deflated', or 'hybrid'.",
    "spla_rank": "Target rank for SPLA low-rank factor.",
    "spla_eta": "Energy-capture target for auto-rank selection in SPLA.",
    "direct_predictor_validation": "Direct predictor residual gate: legacy Euclidean, theorem-aligned M^-1, or both.",
    "direct_predictor_kappa_target": "Effective condition-number target used to derive the M^-1 residual threshold.",
    "direct_predictor_tau_eff": "Explicit M^-1 residual threshold for the direct predictor; overrides kappa target when set.",
    "direct_predictor_rank_policy": "Direct predictor Woodbury rank policy: fixed rank or residual-driven growth.",
    "direct_predictor_rank_step": "Rank increment for residual-driven direct predictor growth.",
    "direct_predictor_rank_max": "Maximum Woodbury rank for residual-driven direct predictor growth.",
    "use_backtracking": "Enable backtracking line search when a full LM step is rejected.",
    "backtrack_max_tries": "Maximum number of backtracking shrink attempts per iteration.",
    "backtrack_shrink": "Multiplicative factor applied to step length during backtracking.",
    "use_dogleg_hybrid": "Enable hybrid dogleg/LM trust-region updates.",
    "dogleg_max_cg_iters": "Maximum CG iterations when solving dogleg subproblems.",
    "use_quadratic_extrapolation": "Enable quadratic extrapolation on θ between successful LM steps.",
    "quadratic_buffer_size": "Number of past iterates stored for quadratic extrapolation.",
    "auto_enable_linear_refinement": "Automatically drop into linear refinement near convergence.",
    "force_simultaneous_solution": "Force all coupled buckets to be solved in one joint system.",
    "use_schur": "Enable Schur-complement reduction for eliminable subsets.",
    "enforce_separable": "Enforce separability structure discovered by sparsity probing.",
    "enable_parameter_scaling": "Enable automatic parameter scaling from curvature.",
    "parameter_scaling_iter_min": "Do not build scaling before this iteration index.",
    "enable_reseeding": "Enable reseeding of nearly collinear segments in segmented models.",
    "max_reseeds": "Maximum number of reseeds allowed in one run.",
    "subsample_batches": "Use mini-batches (stochastic LM) instead of full-batch updates if >0.",
    "use_geodesic_acceleration": "Add geodesic second-order correction on top of LM steps.",
    "ga_alpha": "Step-size factor for geodesic acceleration.",
    "ga_max_ratio": "Maximum allowed ratio of geodesic step to LM step norm.",
    "constraints_method": "Constraint handling: e.g. 'none', 'active_set', 'penalty'.",
    "constraint_penalty": "Quadratic penalty weight used for soft constraints.",
    "constraint_tol": "Tolerance for constraint satisfaction / activeness.",
    "max_active_set_iters": "Maximum iterations in the active-set constraint solver.",
    "Time_max": "Optional wall-clock limit in seconds for the optimiser.",
    "verbose": "Global verbosity of LM diagnostics.",
    "val_dataset_check": "If True, sanity-check the validation dataset periodically.",
}

def create_lm_config_widgets():
    kwargs = {}
    defaults = LMConfig()

    groups = {
        "Distributed Training": ["distributed_mode", "dist_backend", "scale_stateless_providers"],
        "Damping": ["lambda_scheme", "use_rho_with_marquardt", "lam0", "lam_decrease_factor", "lam_increase_factor", "lam_min", "lam_max"],
        "Over-damping Guard": ["overdamped_ratio", "lam_mid_decrease_factor", "enable_overdamped_grad_step", "overdamped_grad_ratio", "max_lam_at_cap_rejects", "rho_hi", "rho_lo"],
        "Iteration Control": ["max_iter", "iter_check", "iter_info"],
        "Tolerances": ["tiny", "vtiny", "chisq_tol", "refine_tol"],
        "PCG / Block Options": ["LM_strategy", "enable_block_precond", "precond_when", "precond_block_dense_cutoff", "precond_blocks_min", "precond_n_min", "precond_mem_frac", "precond_rebuild_every", "gs_relaxation"],
        "SPLA PCG Solver": ["spla_enable", "spla_mode", "spla_rank", "spla_eta", "spla_flexible", "spla_allow_explicit", "spla_batch_cap", "spla_synth_batch", "spla_per_provider_cap", "spla_rho_thresh", "spla_rho_thresh_rel", "spla_gate_mode", "spla_weight_residual"],
        "SPLA Recycling & Growth": ["spla_recycle_k", "spla_adapt_grow_on_stall", "spla_grow_delta"],
        "SPLA High-Overlap / Deflation": ["spla_high_rho_mode", "spla_rho_high_thresh", "spla_rmin", "spla_prune_metric", "spla_krylov_cols", "spla_krylov_sweeps", "spla_krylov_inner_cg", "spla_stall_relres_factor", "spla_row_whiten", "spla_lambda_floor_rel", "spla_rho_row_tol", "spla_rho_use_h", "spla_overdamped_cutoff", "spla_use_highrho_preU", "spla_use_highrho_postU"],
        "Direct-Solve SPLA Predictor": ["direct_predictor_enable", "direct_predictor_min_n", "direct_predictor_tau_c", "direct_predictor_validation", "direct_predictor_kappa_target", "direct_predictor_tau_eff", "direct_predictor_use_U", "direct_predictor_rank", "direct_predictor_rank_policy", "direct_predictor_rank_step", "direct_predictor_rank_max", "direct_predictor_disable_after", "direct_predictor_cooldown", "direct_predictor_reprobe_every", "direct_predictor_near_miss_factor"],
        "Local-Manifold Subspace LM": ["local_manifold_enable", "lm_subspace_min_n", "lm_subspace_rank", "lm_subspace_include_grad", "lm_subspace_use_U", "lm_subspace_use_prev", "lm_subspace_tau_c", "lm_subspace_disable_after", "lm_subspace_cooldown", "lm_subspace_reprobe_every", "lm_subspace_near_miss_factor"],
        "Annealing Controls": ["anneal_max_step_norm", "anneal_allow_rise", "anneal_backtrack_shrink", "anneal_backtrack_max_tries", "ext_rhs_budget_ratio", "epochs_anneal", "anneal_strategy", "anneal_batch_size", "anneal_temperature0", "anneal_beta0", "anneal_decay", "cond_restrict_to", "null_kicks_per_epoch", "anneal_mu0", "cond_variant", "cond_k"],
        "Backtracking Line Search": ["use_backtracking", "backtrack_max_tries", "backtrack_shrink", "backtrack_c1", "backtrack_quad_clip"],
        "Dogleg Hybrid": ["use_dogleg_hybrid", "dogleg_when", "dogleg_radius_policy", "dogleg_variant", "dogleg_max_cg_iters", "dogleg_rtol"],
        "Quadratic Extrapolation": ["use_quadratic_extrapolation", "quadratic_buffer_size", "initial_quadratic_jump", "quad_window", "quad_min", "quad_max"],
        "Linear Refinement": ["auto_enable_linear_refinement", "linear_refinement", "linref_lam_over_medJ_thresh"],
        "Coupled-Bucket Control": ["force_simultaneous_solution", "coupled_bucket_strategy", "coupled_bucket_order"],
        "Schur-Complement Reduction": ["use_schur", "schur_prefer_dense", "schur_inner_tol", "schur_inner_maxiter"],
        "Separability Parameters": ["enforce_separable", "separability_rel_tol", "reprobe_separable_every"],
        "Parameter Scaling": ["enable_parameter_scaling", "parameter_scaling_iter_min", "scaling_lam_over_medJ_thresh", "scaling_min_accepted_steps", "scaling_freeze_iters"],
        "Collinear Reseeding": ["enable_reseeding", "max_reseeds", "reseed_iter_cutoff"],
        "Stochastic LM": ["subsample_batches"],
        "Geodesic Acceleration": ["use_geodesic_acceleration", "ga_alpha", "ga_max_ratio", "ga_lam_min"],
        "Constraints": ["constraints_method", "constraint_penalty", "constraint_tol", "max_active_set_iters"],
        "Bookkeeping / Misc": ["Time_max", "verbose", "val_dataset_check", "verbose_action_angles", "force_provider_sync"],
    }

    hidden_fields = {"direct_cholesky"}
    handled_fields = set(f for fields in groups.values() for f in fields) | hidden_fields

    def create_widget(name, default, container):
        label = name
        help_text = FIELD_HELP.get(name, None)

        if name == "LM_strategy":
            options = [None, "explicit", "matfree", "direct_solve"]
            idx = options.index(default) if default in options else 0
            return container.selectbox(label, options, index=idx, help=help_text)

        if name == "lambda_scheme":
            options = ["marquardt", "dennis_more"]
            idx = options.index(default) if default in options else 0
            return container.selectbox(label, options, index=idx, help=help_text)

        if isinstance(default, bool):
            return container.checkbox(label, value=default, help=help_text)
        if isinstance(default, int):
            return container.number_input(label, value=default, help=help_text)
        if isinstance(default, float):
            return container.number_input(label, value=float(default), format="%.4e", help=help_text)
        if isinstance(default, str):
            return container.text_input(label, value=default, help=help_text)
        if default is None:
            val = container.text_input(label, value="None", help=help_text)
            if val.lower() == "none":
                return None
            try:
                return int(val)
            except ValueError:
                try:
                    return float(val)
                except ValueError:
                    return val
        if isinstance(default, tuple):
            val = container.text_input(label, value=str(default), help=help_text)
            try:
                parsed = ast.literal_eval(val)
            except (SyntaxError, ValueError):
                return val
            return parsed if isinstance(parsed, tuple) else val
        return default

    for group_name, fields in groups.items():
        with st.sidebar.expander(group_name, expanded=False):
            group_help = GROUP_HELP.get(group_name)
            if group_help: st.caption(group_help)
            for name in fields:
                if hasattr(defaults, name):
                    default = getattr(defaults, name)
                    kwargs[name] = create_widget(name, default, st)

    remaining_fields = [f.name for f in dataclasses.fields(LMConfig) if f.name not in handled_fields]
    if remaining_fields:
        with st.sidebar.expander("Other Settings", expanded=False):
            for name in remaining_fields:
                default = getattr(defaults, name)
                kwargs[name] = create_widget(name, default, st)

    return LMConfig(**kwargs)

cfg = create_lm_config_widgets()


def _factory_df_from_optimizer(lm_optimizer):
    def to_int(x):
        try:
            return int(x)
        except Exception:
            return None

    def infer_n_params(pr):
        # 1) Direct LAProvider-style attributes
        for attr in ("n_params", "P"):
            v = getattr(pr, attr, None)
            if v is not None:
                iv = to_int(v)
                if iv is not None and iv >= 0:
                    return iv

        # 2) Torch-style num_parameters() if present
        num_parameters = getattr(pr, "num_parameters", None)
        if callable(num_parameters):
            try:
                iv = to_int(num_parameters())
                if iv is not None and iv >= 0:
                    return iv
            except Exception:
                pass

        # 3) Sum underlying module parameters
        params_iter = getattr(pr, "parameters", None)
        if callable(params_iter):
            try:
                total = sum(int(p.numel()) for p in params_iter())
                if total > 0:
                    return total
            except Exception:
                pass

        # 4) Fall back to base_model/model if they exist
        for attr in ("base_model", "model"):
            base = getattr(pr, attr, None)
            if base is None:
                continue
            params_iter = getattr(base, "parameters", None)
            if callable(params_iter):
                try:
                    total = sum(int(p.numel()) for p in params_iter())
                    if total > 0:
                        return total
                except Exception:
                    pass

        # Last resort
        return 0

    def infer_n_outputs(pr):
        # LAProvider-style n_outputs
        v = getattr(pr, "n_outputs", None)
        iv = to_int(v)
        if iv is not None and iv > 0:
            return iv

        # DualSegmentedAdaptor-style O
        v = getattr(pr, "O", None)
        iv = to_int(v)
        if iv is not None and iv > 0:
            return iv

        # Base model Nout_size if present
        base = getattr(pr, "base_model", None) or getattr(pr, "model", None)
        if base is not None:
            v = getattr(base, "Nout_size", None)
            iv = to_int(v)
            if iv is not None and iv > 0:
                return iv

        return None

    res_modules = getattr(lm_optimizer, "residual_modules", [])
    rows = []
    total_params = 0

    for m_idx, rm in enumerate(res_modules):
        providers = getattr(rm, "providers", [])
        for p_idx, pr in enumerate(providers):
            n_params = infer_n_params(pr)
            total_params += n_params

            base = getattr(pr, "base_model", None) or getattr(pr, "model", None)
            model_name = type(base).__name__ if base is not None else ""
            num_segments = to_int(getattr(base, "num_segments", None)) if base is not None else None
            seg_size = to_int(getattr(base, "seg_size", None)) if base is not None else None

            rows.append(
                dict(
                    residual_index=m_idx,
                    residual_label=f"R{m_idx}",
                    provider_index=p_idx,
                    provider_label=f"P{p_idx}: {type(pr).__name__}",
                    provider_type=type(pr).__name__,
                    params=n_params,
                    n_outputs=infer_n_outputs(pr),
                    model=model_name,
                    num_segments=num_segments,
                    seg_size=seg_size,
                )
            )

    df = pd.DataFrame(rows)
    return df, total_params


def render_factory_layout(lm_optimizer, container=None):
    if container is None: container = st
    df, total_params = _factory_df_from_optimizer(lm_optimizer)
    if df.empty:
        container.info("Factory has no residual modules/providers to visualise.")
        return

    container.subheader("Factory structure")
    container.caption(f"Total parameters in training factory: {total_params:,}")

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("residual_label:N", title="Residual module"),
            y=alt.Y("params:Q", title="Parameters", stack="zero"),
            color=alt.Color("provider_type:N", title="Provider type"),
            tooltip=[
                "residual_label",
                "provider_label",
                "params",
                "n_outputs",
                "model",
                "num_segments",
                "seg_size",
            ],
        )
        .properties(height=220, title="Parameters per residual / provider")
    )
    container.altair_chart(chart, width="stretch")

    # Per-provider-type summary (across all residual modules)
    if not df.empty:
        summary = (
            df.groupby("provider_type", dropna=False)["params"]
              .agg(total_params="sum", n_providers="count")
              .reset_index()
        )
        if total_params > 0:
            summary["param_fraction"] = summary["total_params"] / float(total_params)
        else:
            summary["param_fraction"] = 0.0

        container.markdown("**Provider-type summary**")
        container.dataframe(summary)

    # Detailed per-provider table
    table_cols = ["residual_label", "provider_label", "params", "n_outputs", "model", "num_segments", "seg_size"]
    container.dataframe(df[table_cols])


# --- Main Execution ---

def _safe_float(v):
    try:
        return float(v)
    except Exception:
        return None


def _extract_canonical_metrics(lm_optimizer):
    state = getattr(lm_optimizer, "state", {}) or {}
    payload = state.get("canonical_metrics", None)
    if isinstance(payload, dict):
        return to_jsonable(payload)

    cpath = state.get("canonical_metrics_path", None)
    if cpath:
        try:
            with open(os.path.abspath(os.path.expanduser(str(cpath))), "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return to_jsonable(data)
        except Exception:
            pass
    return None


def _build_run_summary(run_id, filepath, script_path, cfg, training_losses, validation_losses, halted, canonical_metrics=None):
    epochs_done = max(0, len(training_losses) - 1)
    final_loss = _safe_float(training_losses[-1]) if training_losses else None
    final_val = _safe_float(validation_losses[-1]) if validation_losses else None
    state_text = "halted early" if halted else "completed"
    lines = [
        f"# NestyNet Run {run_id}",
        "",
        f"- state: `{state_text}`",
        f"- data file: `{os.path.abspath(filepath)}`",
        f"- script: `{os.path.abspath(script_path)}`",
        f"- epochs completed: `{epochs_done}`",
        f"- final train loss: `{final_loss}`",
        f"- final val loss: `{final_val}`",
        "",
        "## LMConfig",
        "```json",
        json.dumps(to_jsonable(dataclasses.asdict(cfg)), indent=2, sort_keys=True),
        "```",
    ]
    if isinstance(canonical_metrics, dict):
        summary = canonical_metrics.get("summary", {}) or {}
        lines.extend([
            "",
            "## Canonical Init Metrics",
            f"- events: `{summary.get('event_count')}`",
            f"- segments logged: `{summary.get('segment_count')}`",
            f"- total Δ_s: `{summary.get('delta_total')}`",
            f"- total E_s: `{summary.get('E_total')}`",
        ])
    return "\n".join(lines) + "\n"


if st.button("Start Fitting"):
    st.write("Initializing...")

    factory_container = st.container()
    loss_chart = st.empty()
    status_text = st.empty()
    run_store = None
    run_id = None
    training_losses = []
    validation_losses = []
    halted_early = False

    try:
        if mcp_export_enable:
            run_store = RunStore(mcp_runs_root)
            run_meta = {
                "data_file": os.path.abspath(filepath),
                "script_path": os.path.abspath(script_path),
                "epochs_requested": int(epochs_lm),
                "batch_size": int(batch_size),
                "model_base_name": str(model_base_name),
                "gmodel_scale": float(gmodel_scale),
                "num_segments": int(num_segments),
                "started_at": time.time(),
            }
            run_id = run_store.create_run(meta=run_meta)
            run_store.write_json(run_id, "config.json", dataclasses.asdict(cfg))
            run_store.update_status(
                run_id,
                stage="setup",
                message="Loading fitting script",
                progress=0.0,
            )
            st.info(f"MCP run id: `{run_id}`")

        # Dynamic Script Loading
        # Remove any previously cached module to ensure fresh load
        module_name = "fitting_script"
        if module_name in sys.modules:
            del sys.modules[module_name]

        spec = importlib.util.spec_from_file_location(module_name, script_path)
        if spec is None or spec.loader is None:
            st.error(f"Could not load script: {os.path.abspath(script_path)}")
            st.stop()
        fitting_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = fitting_module
        spec.loader.exec_module(fitting_module)

        if not hasattr(fitting_module, "setup"):
            st.error(f"The script {os.path.basename(script_path)} does not have a 'setup(cfg, filepath)' function.")
            st.stop()

        # Run setup
        if run_store is not None and run_id is not None:
            run_store.update_status(
                run_id,
                stage="setup",
                message="Creating optimizer",
                progress=0.01,
            )
        lm_optimizer = fitting_module.setup(cfg=cfg, filepath=filepath)

        render_factory_layout(lm_optimizer, container=factory_container)

        if run_store is not None and run_id is not None:
            df_factory, total_params = _factory_df_from_optimizer(lm_optimizer)
            run_store.write_json(
                run_id,
                "factory_layout.json",
                {
                    "total_params": total_params,
                    "providers": df_factory.to_dict(orient="records"),
                },
            )
            run_store.update_status(
                run_id,
                stage="training",
                message="Training started",
                progress=0.02,
            )

        progress_bar = st.progress(0)

        for epoch in range(epochs_lm + 1):
            loss, loss_val = lm_optimizer.step()

            training_losses.append(loss)
            validation_losses.append(loss_val)

            # Update chart
            df = pd.DataFrame({
                "Epoch": range(len(training_losses)),
                "Train": training_losses,
                "Validation": validation_losses
            })

            # Melt for Altair
            df_melted = df.melt('Epoch', var_name='Type', value_name='Loss')

            chart = alt.Chart(df_melted).mark_line().encode(
                x='Epoch',
                y=alt.Y('Loss', scale=alt.Scale(type='log')),
                color='Type'
            ).properties(
                title="Training Progress (Log Scale)"
            )

            loss_chart.altair_chart(chart, width="stretch")

            status_text.text(f"Epoch {epoch}/{epochs_lm} - Loss: {loss:.6f} - Val Loss: {loss_val:.6f}")
            progress_bar.progress(min(epoch / epochs_lm, 1.0))

            if run_store is not None and run_id is not None:
                run_store.write_json(
                    run_id,
                    "metrics.json",
                    {
                        "epoch": int(epoch),
                        "epochs_requested": int(epochs_lm),
                        "loss": _safe_float(loss),
                        "val_loss": _safe_float(loss_val),
                        "best_loss": _safe_float(min(training_losses)) if training_losses else None,
                        "best_val_loss": _safe_float(min(validation_losses)) if validation_losses else None,
                        "halted": bool(lm_optimizer.state.get("halt", False)),
                        "updated_at": time.time(),
                    },
                )
                if (epoch % 5 == 0) or bool(lm_optimizer.state.get("halt", False)) or (epoch == epochs_lm):
                    run_store.update_status(
                        run_id,
                        stage="training",
                        message=f"Epoch {epoch}/{epochs_lm}",
                        progress=float((epoch + 1) / max(1, epochs_lm + 1)),
                        epoch=int(epoch),
                        loss=_safe_float(loss),
                        val_loss=_safe_float(loss_val),
                    )

            if lm_optimizer.state['halt']:
                st.warning(f"Training halted at epoch {epoch+1}")
                halted_early = True
                break

        if run_store is not None and run_id is not None:
            history_df = pd.DataFrame(
                {
                    "epoch": list(range(len(training_losses))),
                    "train_loss": training_losses,
                    "val_loss": validation_losses,
                }
            )
            history_df.to_csv(run_store.artifact_path(run_id, "loss_history.csv"), index=False)

            try:
                torch.save(lm_optimizer.state_dict(), run_store.artifact_path(run_id, "model.pt"))
            except Exception as save_exc:
                run_store.update_status(
                    run_id,
                    stage="training",
                    message=f"Model checkpoint write failed: {save_exc}",
                )

            canonical_payload = _extract_canonical_metrics(lm_optimizer)
            if canonical_payload:
                run_store.write_json(run_id, "canonical_metrics.json", canonical_payload)

            summary_md = _build_run_summary(
                run_id=run_id,
                filepath=filepath,
                script_path=script_path,
                cfg=cfg,
                training_losses=training_losses,
                validation_losses=validation_losses,
                halted=halted_early,
                canonical_metrics=canonical_payload,
            )
            run_store.write_text(run_id, "summary.md", summary_md)
            run_store.finish_run(
                run_id,
                success=True,
                message="Fitting complete",
                halted=bool(halted_early),
                final_loss=_safe_float(training_losses[-1]) if training_losses else None,
                final_val_loss=_safe_float(validation_losses[-1]) if validation_losses else None,
                epochs_completed=max(0, len(training_losses) - 1),
            )
            st.caption(f"MCP artifacts written to: `{run_store.run_dir(run_id)}`")

        st.success("Fitting Complete!")

    except Exception as e:
        if run_store is not None and run_id is not None:
            run_store.write_text(run_id, "summary.md", f"# Run Failed\n\n`{type(e).__name__}`: {e}\n")
            run_store.finish_run(
                run_id,
                success=False,
                message=f"{type(e).__name__}: {e}",
            )
        st.error(f"An error occurred: {e}")
        # raise e # Uncomment for debugging
