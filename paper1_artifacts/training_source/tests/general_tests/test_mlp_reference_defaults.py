import argparse
import inspect

import numpy as np
import pandas as pd
import pytest
import torch

from examples.derivatives.run_aifeyn_suite import build_parser as build_lm_parser
from examples.derivatives.run_mlp_suite import train_mlp_for_equation
from examples.derivatives.train_mlp import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_NDATA_TRAIN,
    DEFAULT_NDATA_VAL,
    DEFAULT_SEED,
    DEFAULT_VAL_PATIENCE,
    DEFAULT_VALIDATION_INTERVAL,
    split_train_val,
    train_mlp,
)
from examples.derivatives.train_mlp_lbfgs import (
    _parallel_worker_args,
    train_lbfgs_from_checkpoint,
)


def test_mlp_defaults_match_derivative_lm_run_policy():
    lm = build_lm_parser().parse_args([])

    assert lm.ndata_train == DEFAULT_NDATA_TRAIN
    assert lm.ndata_val == DEFAULT_NDATA_VAL
    assert lm.batch_size == DEFAULT_BATCH_SIZE
    assert lm.epochs == DEFAULT_EPOCHS
    assert lm.val_patience == DEFAULT_VAL_PATIENCE
    assert lm.seed == DEFAULT_SEED

    assert DEFAULT_NDATA_TRAIN == 15000
    assert DEFAULT_NDATA_VAL == 5000
    assert DEFAULT_BATCH_SIZE == 5000
    assert DEFAULT_EPOCHS == 10000
    assert DEFAULT_VALIDATION_INTERVAL == 100
    assert DEFAULT_VAL_PATIENCE == 1000
    assert DEFAULT_SEED == 1234

    adam = inspect.signature(train_mlp).parameters
    suite = inspect.signature(train_mlp_for_equation).parameters
    lbfgs = inspect.signature(train_lbfgs_from_checkpoint).parameters

    assert adam["num_epochs"].default == suite["epochs"].default == DEFAULT_EPOCHS
    assert (
        adam["ndata_train"].default
        == suite["ndata_train"].default
        == lbfgs["ndata_train"].default
        == DEFAULT_NDATA_TRAIN
    )
    assert (
        adam["ndata_val"].default
        == suite["ndata_val"].default
        == lbfgs["ndata_val"].default
        == DEFAULT_NDATA_VAL
    )
    assert adam["batch_size"].default == suite["batch_size"].default == DEFAULT_BATCH_SIZE
    assert (
        adam["validation_interval"].default
        == suite["validation_interval"].default
        == lbfgs["validation_interval"].default
        == DEFAULT_VALIDATION_INTERVAL
    )
    assert (
        adam["val_patience"].default
        == suite["val_patience"].default
        == lbfgs["patience"].default
        == DEFAULT_VAL_PATIENCE
    )
    assert adam["seed"].default == suite["seed"].default == lbfgs["seed"].default == DEFAULT_SEED


def test_lbfgs_parallel_worker_receives_the_declared_split():
    args = argparse.Namespace(
        epochs=10000,
        patience=1000,
        validation_interval=100,
        max_eval_multiplier=20,
        lr=1.0,
        history_size=100,
        tolerance_grad=1.0e-10,
        tolerance_change=1.0e-12,
        min_delta=0.0,
        seed=1234,
        line_search_fn="strong_wolfe",
        force=False,
        ndata_train=15000,
        ndata_val=5000,
    )

    worker_args = _parallel_worker_args(args)

    assert worker_args["ndata_train"] == 15000
    assert worker_args["ndata_val"] == 5000
    assert worker_args["quiet"] is True


def test_default_split_is_contiguous_15000_plus_5000():
    x = np.arange(22000, dtype=np.float64).reshape(-1, 1)
    y = -x[:, 0]

    x_train, x_val, y_train, y_val, n_train, n_val = split_train_val(x, y)

    assert (n_train, n_val) == (15000, 5000)
    np.testing.assert_array_equal(x_train[:, 0], np.arange(15000))
    np.testing.assert_array_equal(x_val[:, 0], np.arange(15000, 20000))
    np.testing.assert_array_equal(y_train, -np.arange(15000))
    np.testing.assert_array_equal(y_val, -np.arange(15000, 20000))


def test_adam_suite_refuses_existing_checkpoint_from_old_split(tmp_path):
    x = np.linspace(-1.0, 1.0, 20000)
    data_path = tmp_path / "pb996_stale_data.csv"
    pd.DataFrame({"y": x, "x0": x}).to_csv(data_path, index=False)
    output_dir = tmp_path / "models"
    output_dir.mkdir()
    torch.save(
        {
            "split_policy": "contiguous",
            "ndata_train": 5000,
            "ndata_val": 5000,
            "target_transform": {"name": "identity"},
        },
        output_dir / "pb996_stale_adam.pt",
    )

    result = train_mlp_for_equation(
        data_path,
        str(output_dir),
        emit_output=False,
    )

    assert result["success"] is False
    assert "incompatible data split" in result["error"]
    assert "Re-run with --force" in result["error"]


def test_small_adam_and_lbfgs_smoke_record_effective_policy(tmp_path):
    x = np.linspace(-1.0, 1.0, 40)
    data_path = tmp_path / "pb999_smoke_data.csv"
    pd.DataFrame({"y": x**2 + 0.2 * x, "x0": x}).to_csv(data_path, index=False)
    adam_path = tmp_path / "pb999_smoke_adam.pt"

    _, history, *_ = train_mlp(
        data_path,
        hidden_dim=4,
        num_epochs=5,
        batch_size=40,
        validation_interval=2,
        val_patience=0,
        save_path=adam_path,
        verbose=False,
    )
    adam_checkpoint = torch.load(adam_path, map_location="cpu", weights_only=False)

    assert history["epochs"] == [0, 2, 4]
    assert adam_checkpoint["batch_size"] == 40
    assert adam_checkpoint["batch_size_effective_train"] == 32
    assert adam_checkpoint["batch_size_effective_val"] == 8
    assert adam_checkpoint["validation_interval"] == 2
    assert adam_checkpoint["val_patience"] == 0
    assert adam_checkpoint["seed"] == DEFAULT_SEED
    assert adam_checkpoint["split_policy"] == "contiguous"
    assert adam_checkpoint["shuffle_train"] is False

    lbfgs_path = tmp_path / "pb999_smoke_adam_lbfgs.pt"
    _, lbfgs_checkpoint = train_lbfgs_from_checkpoint(
        data_path,
        adam_path,
        lbfgs_path,
        max_epochs=4,
        validation_interval=2,
        patience=4,
        line_search_fn=None,
        verbose=False,
    )

    assert lbfgs_checkpoint["epochs_requested"] == 4
    assert lbfgs_checkpoint["validation_interval"] == 2
    assert lbfgs_checkpoint["patience"] == 4
    assert lbfgs_checkpoint["batch_size"] == 32
    assert lbfgs_checkpoint["full_batch"] is True
    assert lbfgs_checkpoint["shuffle_train"] is False
    assert lbfgs_checkpoint["seed"] == DEFAULT_SEED
    assert lbfgs_checkpoint["split_policy"] == "contiguous"
    assert lbfgs_checkpoint["halt_reason"] in {
        "epoch_budget",
        "lbfgs_converged",
        "validation_patience",
    }


def test_lbfgs_refuses_adam_checkpoint_from_another_split(tmp_path):
    x = np.linspace(-1.0, 1.0, 40)
    data_path = tmp_path / "pb995_stale_source_data.csv"
    pd.DataFrame({"y": x**2, "x0": x}).to_csv(data_path, index=False)
    adam_path = tmp_path / "pb995_stale_source_adam.pt"
    train_mlp(
        data_path,
        hidden_dim=2,
        num_epochs=1,
        validation_interval=1,
        val_patience=0,
        save_path=adam_path,
        verbose=False,
    )
    checkpoint = torch.load(adam_path, map_location="cpu", weights_only=False)
    checkpoint["ndata_train"] = 20
    checkpoint["ndata_val"] = 20
    torch.save(checkpoint, adam_path)

    with pytest.raises(ValueError, match="Regenerate the Adam checkpoint"):
        train_lbfgs_from_checkpoint(
            data_path,
            adam_path,
            None,
            max_epochs=1,
            validation_interval=1,
            verbose=False,
        )


def test_adam_validation_patience_counts_training_steps(tmp_path):
    x = np.linspace(-1.0, 1.0, 20)
    data_path = tmp_path / "pb998_patience_data.csv"
    pd.DataFrame({"y": x, "x0": x}).to_csv(data_path, index=False)

    _, history, *_ = train_mlp(
        data_path,
        hidden_dim=2,
        learning_rate=0.0,
        num_epochs=20,
        batch_size=20,
        validation_interval=2,
        val_patience=4,
        verbose=False,
    )

    assert history["epochs"] == [0, 2, 4]
    assert history["best_epoch"] == 0
    assert history["final_epoch"] == 4
    assert history["steps_without_val_improvement"] == 4
    assert history["halt_reason"] == "validation_patience"


def test_forced_final_validation_uses_actual_step_delta(tmp_path):
    x = np.linspace(-1.0, 1.0, 20)
    data_path = tmp_path / "pb997_final_validation_data.csv"
    pd.DataFrame({"y": x, "x0": x}).to_csv(data_path, index=False)

    _, history, *_ = train_mlp(
        data_path,
        hidden_dim=2,
        learning_rate=0.0,
        num_epochs=5,
        batch_size=20,
        validation_interval=3,
        val_patience=5,
        verbose=False,
    )

    assert history["epochs"] == [0, 3, 4]
    assert history["best_epoch"] == 0
    assert history["final_epoch"] == 4
    assert history["steps_without_val_improvement"] == 4
    assert history["halt_reason"] == "epoch_budget"
