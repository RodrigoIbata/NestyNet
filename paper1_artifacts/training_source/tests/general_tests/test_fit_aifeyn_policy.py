import math

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from examples.derivatives.fit_aifeyn import (
    _asinh_probe_is_promising,
    _auto_should_fit_asinh,
    _build_dual_model,
    _effective_asinh_probe_epoch,
    _evaluate_fit_mse,
    _make_fit_adaptor,
    _make_stagea_evidence_config,
    _select_auto_branch,
    _target_median_mad,
    infer_fit_link_candidate,
)
from examples.derivatives.fit_aifeyn import (
    build_parser as build_fit_parser,
)
from examples.derivatives.run_aifeyn_suite import (
    DEFAULT_DERIVATIVE_CHISQ_TOL,
    _print_result,
    build_parser,
)


def test_suite_uses_tight_derivative_reference_tolerance(monkeypatch):
    monkeypatch.delenv("CHISQ_TOL", raising=False)
    monkeypatch.delenv("LOSS_TARGET_STOP", raising=False)
    monkeypatch.delenv("NDATA_TRAIN", raising=False)
    monkeypatch.delenv("NDATA_VAL", raising=False)
    monkeypatch.delenv("ASINH_LOSS_CONCENTRATION_FRACTION", raising=False)
    monkeypatch.delenv("ASINH_LOSS_CONCENTRATION_THRESHOLD", raising=False)
    monkeypatch.delenv("ASINH_PROBE_EPOCHS", raising=False)

    args = build_parser().parse_args([])
    fit_args = build_fit_parser().parse_args(["--data", "unused.csv"])

    assert args.chisq_tol == DEFAULT_DERIVATIVE_CHISQ_TOL == 1.0e-14
    assert args.loss_target_stop is False
    assert args.ndata_train == 15000
    assert args.ndata_val == 5000
    assert args.asinh_loss_concentration_fraction == 0.01
    assert args.asinh_loss_concentration_threshold == 0.50
    assert args.asinh_probe_epochs == 300
    assert fit_args.ndata_train == 15000
    assert fit_args.ndata_val == 5000


def test_suite_can_explicitly_restore_stagea_loss_target_stop(monkeypatch):
    args = build_parser().parse_args(["--loss-target-stop"])

    assert args.loss_target_stop is True

    monkeypatch.setenv("LOSS_TARGET_STOP", "1")
    assert build_parser().parse_args([]).loss_target_stop is True


def test_suite_result_line_reports_best_and_stopping_epochs(capsys):
    _print_result(
        1,
        1,
        {
            "equation": "pb088_III_8_54",
            "success": True,
            "skipped": False,
            "best_val_loss": 7.440075702625844e-06,
            "best_epoch": 1400,
            "final_epoch": 2500,
            "halt_reason": "lm_halt",
            "fit_y_link": None,
        },
    )

    assert capsys.readouterr().out == (
        "[1/1] ✓ pb088_III_8_54 | best val 7.440076e-06 at epoch 1400 "
        "| stopped at epoch 2500 (lm_halt) | link identity\n"
    )


def test_reference_fit_uses_the_native_nestynet_optimizer_view():
    _, _, native_dual, _ = _build_dual_model(
        nxvars=2,
        nyvars=1,
        num_segments=2,
        model_scale=0.1,
        device=torch.device("cpu"),
    )
    fit_provider = _make_fit_adaptor(
        native_dual,
        nyvars=1,
        fit_y_link="asinh",
        fit_y_link_scale=3.0,
    )

    assert type(fit_provider).__name__ == "AsinhTransformAdaptor"
    assert fit_provider.provider is native_dual
    assert fit_provider.transform.tau == 3.0
    assert fit_provider.fit_y_link == "asinh"
    assert fit_provider.fit_y_link_scale == 3.0


def test_fit_link_candidate_ignores_extreme_span_without_loss_concentration():
    y = np.ones((1000, 1), dtype=np.float64)
    y[0] = 0.0
    y[1] = 1.0e-12
    decision = infer_fit_link_candidate(y)

    assert decision["dynamic_range_candidate"] is True
    assert decision["asinh_candidate"] is False
    assert decision["asinh_scale"] == 1.0
    assert decision["asinh_scale_source"] == "training_split_median_abs_y"
    assert decision["log_dynamic_range"] == 12.0
    assert decision["top_squared_y_fraction"] < 0.02


def test_fit_link_candidate_detects_identity_mse_loss_concentration():
    y = np.ones((1000, 1), dtype=np.float64)
    y[-10:] = 100.0

    decision = infer_fit_link_candidate(y)

    assert decision["asinh_candidate"] is True
    assert decision["asinh_candidate_reason"] == "identity_mse_loss_concentrated"
    assert decision["loss_concentration_top_count"] == 10
    assert decision["top_squared_y_fraction"] > 0.99


def test_asinh_probe_continues_only_after_beating_identity_in_common_coordinate():
    assert _asinh_probe_is_promising(
        probe_best_val_loss=0.9,
        identity_asinh_val_loss=1.0,
    )
    assert not _asinh_probe_is_promising(
        probe_best_val_loss=1.0,
        identity_asinh_val_loss=1.0,
    )
    assert not _asinh_probe_is_promising(
        probe_best_val_loss=math.inf,
        identity_asinh_val_loss=1.0,
    )


def test_asinh_probe_cannot_reject_before_the_branch_minimum():
    assert _effective_asinh_probe_epoch(
        configured_probe_epochs=300,
        epochs_min=1000,
        evidence=False,
        evidence_decay_end=900,
    ) == 1000
    assert _effective_asinh_probe_epoch(
        configured_probe_epochs=1200,
        epochs_min=1000,
        evidence=False,
        evidence_decay_end=900,
    ) == 1200
    assert _effective_asinh_probe_epoch(
        configured_probe_epochs=300,
        epochs_min=1000,
        evidence=True,
        evidence_decay_end=1400,
    ) == 1400


def test_loss_mad_is_measured_in_selected_fit_coordinate():
    x = torch.zeros(5, 1, dtype=torch.float64)
    y = torch.tensor([[-8.0], [-1.0], [0.0], [1.0], [8.0]], dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    median, mad = _target_median_mad(
        loader,
        fit_y_link="asinh",
        fit_y_link_scale=1.0,
    )
    transformed = torch.asinh(y.reshape(-1))
    expected_median = torch.median(transformed)
    expected_mad = torch.median(torch.abs(transformed - expected_median))

    assert median == float(expected_median)
    assert mad == float(expected_mad)


def test_common_asinh_validation_metric_transforms_prediction_and_target():
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(2.0)
    x = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    y = torch.tensor([[1.5], [3.5]], dtype=torch.float64)
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    actual = _evaluate_fit_mse(
        model,
        loader,
        device=torch.device("cpu"),
        fit_y_link="asinh",
        fit_y_link_scale=2.0,
    )
    expected = torch.mean(
        (
            torch.asinh(model(x) / 2.0)
            - torch.asinh(y / 2.0)
        )
        ** 2
    )

    assert actual == float(expected)


def test_low_identity_training_loss_does_not_override_poor_validation_loss():
    x = torch.zeros(5, 1, dtype=torch.float64)
    y = torch.ones(5, 1, dtype=torch.float64)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    identity = {
        "name": "identity",
        "best_train_loss": 1.0e-4,
        "best_val_loss": 0.5,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "raw_val_y_mse": 0.5,
        "comparison_asinh_val_mse": 0.4,
    }
    asinh = {
        "name": "asinh",
        "best_train_loss": 1.0e-5,
        "best_val_loss": 1.0e-4,
        "fit_y_link_scale": 1.0,
        "raw_val_y_mse": 1.0,
        "comparison_asinh_val_mse": 1.0e-4,
    }

    selected, reason, audit = _select_auto_branch(identity, asinh, val_loader=val_loader)

    assert selected is asinh
    assert reason == "asinh_rescued_rejected_identity"
    assert audit["identity_target_good"] is False


def test_auto_selection_rejects_asinh_when_yspace_audit_fails():
    x = torch.zeros(5, 1, dtype=torch.float64)
    y = torch.ones(5, 1, dtype=torch.float64)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    identity = {
        "best_val_loss": 10.0,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "raw_val_y_mse": 1.0,
        "comparison_asinh_val_mse": 1.0,
    }
    asinh = {
        "best_val_loss": 1.0e-4,
        "fit_y_link_scale": 1.0,
        "raw_val_y_mse": 1.0e12,
        "comparison_asinh_val_mse": 1.0e-4,
    }

    selected, reason, audit = _select_auto_branch(identity, asinh, val_loader=val_loader)

    assert selected is identity
    assert reason == "asinh_failed_yspace_sanity"
    assert audit["asinh_yspace_sane"] is False


def test_auto_selection_can_replace_an_acceptable_but_not_target_good_identity():
    x = torch.zeros(5, 1, dtype=torch.float64)
    y = torch.ones(5, 1, dtype=torch.float64)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    identity = {
        "best_val_loss": 5.0e-3,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "raw_val_y_mse": 5.0e-3,
        "comparison_asinh_val_mse": 5.0e-2,
    }
    asinh = {
        "best_val_loss": 1.0e-6,
        "fit_y_link_scale": 1.0,
        "raw_val_y_mse": 1.0e-6,
        "comparison_asinh_val_mse": 1.0e-6,
    }

    selected, reason, audit = _select_auto_branch(identity, asinh, val_loader=val_loader)

    assert selected is asinh
    assert reason == "asinh_improved_acceptable_identity"
    assert audit["identity_acceptable"] is True


def test_auto_selection_keeps_identity_that_reaches_stringent_target():
    x = torch.zeros(5, 1, dtype=torch.float64)
    y = torch.ones(5, 1, dtype=torch.float64)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    identity = {
        "best_val_loss": 5.0e-4,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "raw_val_y_mse": 5.0e-4,
        "comparison_asinh_val_mse": 5.0e-4,
    }
    asinh = {
        "best_val_loss": 1.0e-6,
        "fit_y_link_scale": 1.0,
        "raw_val_y_mse": 1.0e-6,
        "comparison_asinh_val_mse": 1.0e-6,
    }

    selected, reason, audit = _select_auto_branch(identity, asinh, val_loader=val_loader)

    assert selected is identity
    assert reason == "identity_target_good"
    assert audit["identity_target_good"] is True


def test_auto_asinh_trial_uses_target_not_loose_acceptance_gate():
    acceptable_identity = {
        "best_val_loss": 5.0e-3,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "halt_reason": "epoch_budget",
    }
    target_good_identity = {
        **acceptable_identity,
        "best_val_loss": 5.0e-4,
    }

    assert _auto_should_fit_asinh(acceptable_identity, asinh_candidate=True) is True
    assert _auto_should_fit_asinh(target_good_identity, asinh_candidate=True) is False
    assert _auto_should_fit_asinh(acceptable_identity, asinh_candidate=False) is False


def test_awful_identity_always_triggers_high_range_asinh_trial():
    identity = {
        "best_val_loss": 5.0e-4,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "halt_reason": "awful_fit",
    }

    assert _auto_should_fit_asinh(identity, asinh_candidate=True) is True


def test_awful_identity_cannot_reclaim_target_good_selection_priority():
    x = torch.zeros(5, 1, dtype=torch.float64)
    y = torch.ones(5, 1, dtype=torch.float64)
    val_loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)
    identity = {
        "best_val_loss": 5.0e-4,
        "loss_target": 1.0e-3,
        "loss_acceptable": 1.0e-2,
        "halt_reason": "awful_fit",
        "raw_val_y_mse": 5.0e-4,
        "comparison_asinh_val_mse": 5.0e-4,
    }
    asinh = {
        "best_val_loss": 1.0e-6,
        "fit_y_link_scale": 1.0,
        "raw_val_y_mse": 1.0e-6,
        "comparison_asinh_val_mse": 1.0e-6,
    }

    selected, reason, audit = _select_auto_branch(identity, asinh, val_loader=val_loader)

    assert selected is asinh
    assert reason == "asinh_improved_acceptable_identity"
    assert audit["identity_reached_target"] is True
    assert audit["identity_awful_fit"] is True
    assert audit["identity_target_good"] is False


def test_stagea_evidence_config_matches_current_reference_schedule():
    cfg = _make_stagea_evidence_config(enabled=True)

    assert cfg.objective_normalization == "data_mean"
    assert cfg.segment_alpha_init == 1.0
    assert cfg.prior_anchor_mode == "canonical"
    assert cfg.prior_decay_start_iter == 800
    assert cfg.prior_decay_end_iter == 900
    assert cfg.prior_decay_final_scale == 0.0
    assert cfg.sr_suppress_pre_decay_convergence_halt is True
