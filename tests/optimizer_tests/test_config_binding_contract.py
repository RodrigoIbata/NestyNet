# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import logging
from dataclasses import fields

import pytest
import torch

import nestynet
import nestynet.optimizer.predictive_lm.main as lm_main
from nestynet.optimizer.gauss_newton_ops import ResidualsModule
from nestynet.optimizer.predictive_lm.types import LMStrategy

DTYPE = torch.float64
DEVICE = torch.device("cpu")

_FORMERLY_UNBOUND_FIELDS = {
    "LM_strategy",
    "anneal_batch_size",
    "anneal_beta0",
    "anneal_decay",
    "anneal_mu0",
    "anneal_strategy",
    "anneal_temperature0",
    "cond_k",
    "cond_restrict_to",
    "cond_variant",
    "constraint_penalty",
    "constraint_tol",
    "constraints_method",
    "enforce_separable",
    "epochs_anneal",
    "initial_quadratic_jump",
    "lam0",
    "lambda_scheme",
    "log_file",
    "log_format",
    "log_level",
    "log_to_console",
    "max_active_set_iters",
    "null_kicks_per_epoch",
    "quad_max",
    "quad_min",
    "quad_window",
    "quadratic_buffer_size",
    "reprobe_separable_every",
    "separability_rel_tol",
    "subsample_batches",
}

_PREVIOUSLY_OMITTED_LIVE_VALUES = {
    "backtrack_c1": 0.0123,
    "backtrack_quad_clip": (0.23, 0.41),
    "backtrack_shrink": 0.37,
    "ext_rhs_budget_ratio": 0.29,
    "lam_mid_decrease_factor": 1.07,
    "overdamped_ratio": 1234.0,
    "segment_cluster_batch_solve": False,
}


def _config(**overrides):
    values = {
        "LM_strategy": "direct_solve",
        "spla_enable": False,
        "verbose": False,
        "log_to_console": False,
        "colinearity_warning_enable": False,
    }
    values.update(overrides)
    return nestynet.optimizer.LMConfig(**values)


def _optimizer(*, cfg=None, **overrides):
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        1,
        1,
        2,
        1.0,
        DTYPE,
        DEVICE,
        seg_width=1,
    )
    provider = nestynet.adaptors.SegmentedAdaptor(model)
    x = torch.tensor([[0.1], [0.3]], dtype=DTYPE)
    y = torch.zeros(2, 1, dtype=DTYPE)

    def factory(_optimizer):
        return ResidualsModule([provider], [(x, y)], DEVICE)

    return nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory],
        cfg=cfg or _config(),
        **overrides,
    )


def test_every_lmconfig_field_is_bound_to_the_optimizer():
    optimizer = _optimizer()
    config_fields = {field.name for field in fields(nestynet.optimizer.LMConfig)}

    assert config_fields <= vars(optimizer).keys()
    assert _FORMERLY_UNBOUND_FIELDS <= vars(optimizer).keys()
    assert "robust_scale" in config_fields
    assert optimizer.robust_scale == "none"


def test_appended_fields_do_not_shift_legacy_positional_config_fields():
    names = [field.name for field in fields(nestynet.optimizer.LMConfig)]

    assert names.index("robust_scale") > names.index("cond_k")
    assert names.index("cone_aware_mode") > names.index("cond_k")
    assert names.index("cone_feasibility_tol") > names.index("cond_k")
    assert names.index("cone_diagnostic_every") > names.index("cond_k")


def test_keyword_overrides_win_and_reach_effective_config_and_logging(monkeypatch):
    seen_configs = []
    logger = logging.getLogger("nestynet.config-binding-test")
    monkeypatch.setattr(
        lm_main,
        "setup_from_config",
        lambda effective_cfg: seen_configs.append(effective_cfg) or logger,
    )
    cfg = _config(
        log_level=logging.INFO,
        robust_scale="none",
        **_PREVIOUSLY_OMITTED_LIVE_VALUES,
    )
    kw_values = {
        **{name: value * 2 if isinstance(value, float) else value for name, value in _PREVIOUSLY_OMITTED_LIVE_VALUES.items()},
        "backtrack_quad_clip": (0.31, 0.47),
        "segment_cluster_batch_solve": True,
        "log_level": logging.ERROR,
        "robust_scale": "mad",
    }

    optimizer = _optimizer(
        cfg=cfg,
        unknown_config_probe="accepted-but-not-bound",
        **kw_values,
    )

    assert seen_configs == [optimizer.cfg]
    assert optimizer.init_kwargs["cfg"] is optimizer.cfg
    assert optimizer.cfg.log_level == logging.ERROR
    assert optimizer.log_level == logging.ERROR
    assert optimizer.cfg.robust_scale == "mad"
    assert optimizer.robust_scale == "mad"
    assert cfg.log_level == logging.INFO
    assert cfg.robust_scale == "none"
    assert not hasattr(optimizer, "unknown_config_probe")
    for name, expected in kw_values.items():
        assert getattr(optimizer, name) == expected
        assert getattr(optimizer.cfg, name) == expected


def test_special_config_values_keep_their_runtime_normalization():
    cfg = _config(
        distributed_mode="DATA",
        dist_backend="GLOO",
        scale_stateless_providers=False,
        LM_strategy=LMStrategy.EXPLICIT,
        quadratic_buffer_size=7,
        quad_max=None,
        subsample_batches=0,
        epochs_anneal="4",
        lam0=17.0,
        lambda_scheme="dennis_more",
        constraint_tol=2e-7,
        constraint_penalty=321.0,
        constraints_method="penalty",
        max_active_set_iters=9,
    )

    optimizer = _optimizer(cfg=cfg)

    assert optimizer.distributed_mode == "data"
    assert optimizer.dist_backend == "gloo"
    assert optimizer.scale_stateless_providers is False
    assert optimizer.LM_strategy == "explicit"
    assert optimizer.quad_max == 6
    assert optimizer.subsample_batches is None
    assert optimizer.epochs_anneal == 4
    assert optimizer.state["lam"] == 17.0
    assert optimizer.state["lambda_scheme"] == "dennis_more"
    assert optimizer.constraints.tol == 2e-7
    assert optimizer.constraints.penalty_rho == 321.0
    assert optimizer.constraints.method == "penalty"
    assert optimizer.constraints.max_active_set_iters == 9


def test_initial_runtime_state_matches_the_pre_refactor_contract():
    optimizer = _optimizer(
        cfg=_config(
            initial_quadratic_jump=3.25,
            lam0=17.0,
            lambda_scheme="dennis_more",
            observability_jsonl="trace.jsonl",
            uq_seed=41,
            acceptance_probe_batches=2,
            acceptance_confirm_batches=1,
        )
    )
    actual = dict(optimizer.state)
    theta = actual.pop("theta")
    f_sq = actual.pop("f_sq")

    expected = {
        "init": True,
        "lam": 17.0,
        # Convergence baseline starts as None (no genuine prior objective yet); the
        # 1e30 magic sentinel was retired so the convergence check cannot fire before
        # a real baseline exists and accidental arithmetic use raises loudly.
        "chisq_old": None,
        "fval_sq": 1e30,
        "quad_jump": 3.25,
        "lambda_scheme": "dennis_more",
        "local_cached_parallel_direct_last_mode": "disabled",
        "local_cached_parallel_direct_last_reason": "",
        "observability_jsonl": "trace.jsonl",
        "observability_history": [],
        "secant_segment_metrics_last": {},
        "secant_top_segments_last": [],
        "secant_mismatch_window": [],
        "secant_cosine_window": [],
        "secant_dir_curv_mismatch_window": [],
        "uq_seed": 41,
        "scaling_enabled_iter": -1,
        "scaling_freeze_until": -1,
        "cone_history": [],
        "cone_interventions_total": 0,
        "cone_conflicts_total": 0,
        "cone_infeasibilities_total": 0,
        "cone_violations_total": 0,
        "cone_last": None,
        "acceptance_probe_batches_dyn": 2,
        "acceptance_confirm_batches_dyn": 2,
    }
    expected.update(
        dict.fromkeys(
            (
                "iter",
                "iter_old",
                "its_prev",
                "iaccept",
                "iaccept_Quad",
                "naccept",
                "naccept_Quad",
                "naccept_lin",
                "last_lin",
                "quad_attempts",
                "quad_skipped",
                "total_skipped_Quad",
                "n_reseeds",
                "naccept_lbfgs",
                "lbfgs_consecutive_rejects",
                "lbfgs_escape_attempts",
                "lbfgs_lambda_increase_count",
                "direct_cholesky_fail",
                "direct_cholesky_success",
                "direct_cholesky_ridge_success",
                "direct_cholesky_fallback_solve",
                "lm_matfree_matmat_columns_last",
                "local_cached_parallel_direct_used_total",
                "local_cached_parallel_direct_fallback_total",
                "local_cached_parallel_direct_last_batches",
                "local_cached_parallel_direct_last_workers",
                "block_topology_cache_hits_total",
                "block_topology_cache_miss_total",
                "acceptance_loss_cache_hits_total",
                "acceptance_loss_cache_miss_total",
                "acceptance_early_stop_hits_total",
                "acceptance_eval_reorder_changed_total",
                "acceptance_adaptive_updates_total",
                "secant_accept_count_since_reset",
                "exact_curvature_secant_pairs",
                "local_subspace_exact_response_rank",
                "trainer_phase",
                "trainer_epoch_global",
                "trainer_active_segment_count",
                "trainer_ever_active_segment_count",
            ),
            0,
        )
    )
    expected.update(
        dict.fromkeys(
            (
                "quad_prev_metric",
                "lm_direct_extra_ridge_last",
                "lm_matfree_matvec_ms_total",
                "lm_matfree_matmat_ms_total",
                "lm_matfree_operator_ms_total",
                "lm_matfree_matvec_ms_last",
                "lm_matfree_matmat_ms_last",
                "lm_matfree_operator_ms_last",
                "obs_temperature",
            ),
            0.0,
        )
    )
    expected.update(
        dict.fromkeys(
            (
                "halt",
                "lin_ref_disabled_by_lam",
                "acceptance_early_stop_disabled_distributed_noted",
                "trainer_incremental",
                "parameter_scaling_ever_enabled",
            ),
            False,
        )
    )
    expected.update(
        dict.fromkeys(
            (
                "chisq",
                "h_prev",
                "start_time",
                "lm_direct_method_last",
                "observability_last",
                "secant_metrics_last",
                "_secant_diag_mismatch_prev",
                "lbfgs_warm_secant_gate_last_ready",
                "lbfgs_warm_secant_gate_last_reason",
                "lbfgs_warm_secant_median_mismatch",
                "lbfgs_warm_secant_median_cosine",
                "lbfgs_warm_secant_median_dir_curv_mismatch",
                "exact_curvature_secant_gate_last_ready",
                "exact_curvature_secant_gate_last_reason",
                "exact_curvature_secant_median_mismatch",
                "exact_curvature_secant_median_cosine",
                "exact_curvature_secant_median_dir_curv_mismatch",
                "local_subspace_exact_correction_eta_step_guard",
                "local_subspace_exact_correction_eta_step_corr",
                "local_subspace_exact_correction_eta_omega",
                "local_subspace_exact_correction_beta_blind",
                "local_subspace_exact_correction_eta_cross",
                "exact_curvature_live_probe_basis",
                "exact_curvature_live_probe_EZ",
                "exact_curvature_live_probe_info",
                "exact_curvature_live_probe_amap_union",
                "exact_curvature_live_probe_iter",
            ),
            None,
        )
    )
    for component in ("accum_f_sq", "block_assembly", "lm_linear_step"):
        expected[f"timing_{component}_ms_total"] = 0.0
        expected[f"timing_{component}_calls_total"] = 0
        expected[f"timing_{component}_ms_report_prev"] = 0.0
    for key in optimizer._SPLA_TIMING_KEYS:
        expected[f"{key}_last"] = 0.0
        expected[f"{key}_total"] = 0.0

    assert actual == expected
    assert all(type(actual[key]) is type(value) for key, value in expected.items())
    assert theta.shape == (optimizer.total_parameters,)
    assert f_sq.shape == ()
    assert f_sq.dtype == DTYPE
    assert f_sq.item() == 1e30


def test_removed_and_unknown_keywords_keep_their_compatibility_contract():
    with pytest.raises(TypeError, match="whiten_cholesky has been removed"):
        nestynet.optimizer.Predictive_LM_Optimizer(
            [],
            [],
            cfg=_config(),
            whiten_cholesky=False,
        )

    optimizer = _optimizer(unknown_future_option=123)
    assert not hasattr(optimizer, "unknown_future_option")
