# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Continue Adam-trained MLP checkpoints with full-batch L-BFGS.

The data split intentionally matches the NestyNet derivative-reference fits:
15000 leading training points and the next 5000 validation points for standard
AI Feynman CSVs.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    from .target_transforms import target_transform_from_checkpoint, transform_targets_np
    from .train_mlp import (
        DEFAULT_EPOCHS,
        DEFAULT_NDATA_TRAIN,
        DEFAULT_NDATA_VAL,
        DEFAULT_SEED,
        DEFAULT_VAL_PATIENCE,
        DEFAULT_VALIDATION_INTERVAL,
        MLP,
        _clone_state_dict,
        load_data,
        split_train_val,
        validate_checkpoint_split,
    )
except ImportError:
    from target_transforms import target_transform_from_checkpoint, transform_targets_np
    from train_mlp import (
        DEFAULT_EPOCHS,
        DEFAULT_NDATA_TRAIN,
        DEFAULT_NDATA_VAL,
        DEFAULT_SEED,
        DEFAULT_VAL_PATIENCE,
        DEFAULT_VALIDATION_INTERVAL,
        MLP,
        _clone_state_dict,
        load_data,
        split_train_val,
        validate_checkpoint_split,
    )


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_ADAM_DIR = SCRIPT_DIR / "results" / "mlp_models"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results" / "mlp_models_lbfgs"


def default_jobs() -> int:
    """Read worker count from JOBS, defaulting to serial execution."""
    raw = os.environ.get("JOBS", "1").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(f"JOBS must be a positive integer, got {raw!r}") from exc


def extract_equation_stem(data_file: Path) -> str:
    """Extract equation stem from a data CSV path."""
    return data_file.stem.replace("_data", "")


def find_data_files(data_dir: Path, pattern: str = "pb*_data.csv") -> List[Path]:
    """Find AI Feynman data files."""
    if not data_dir.exists():
        return []
    return sorted(data_dir.glob(pattern))


def _select_checkpoint_state(checkpoint: Dict) -> Tuple[Dict[str, torch.Tensor], str]:
    """Prefer validation-best Adam weights, falling back to legacy checkpoints."""
    for key in ("best_model_state_dict", "model_state_dict", "final_model_state_dict"):
        state_dict = checkpoint.get(key)
        if state_dict is not None:
            return state_dict, key
    raise KeyError(
        "Checkpoint does not contain best_model_state_dict, "
        "model_state_dict, or final_model_state_dict"
    )


def _evaluate_mse(
    model: MLP,
    criterion: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
) -> Tuple[float, float]:
    model.eval()
    with torch.no_grad():
        train_loss = criterion(model(X_train), y_train).item()
        val_loss = criterion(model(X_val), y_val).item()
    model.train()
    return float(train_loss), float(val_loss)


def _first_loss(history: Dict, key: str) -> Optional[float]:
    values = history.get(key)
    if not values:
        return None
    return float(values[0])


def _enrich_result_from_checkpoint(result: Dict, checkpoint: Dict) -> None:
    history = checkpoint.get("train_history", {})
    result["train_loss"] = checkpoint.get("train_loss")
    result["val_loss"] = checkpoint.get("test_loss")
    result["best_train_loss"] = checkpoint.get("best_train_loss")
    result["best_val_loss"] = checkpoint.get("best_test_loss")
    result["best_epoch"] = checkpoint.get("best_epoch")
    result["final_epoch"] = checkpoint.get("final_epoch", history.get("final_epoch"))
    result["best_iteration"] = checkpoint.get("best_iteration", result["best_epoch"])
    result["final_iteration"] = checkpoint.get("final_iteration", result["final_epoch"])
    result["halt_reason"] = checkpoint.get("halt_reason", history.get("halt_reason"))
    result["initial_train_loss"] = _first_loss(history, "train_loss")
    result["initial_val_loss"] = _first_loss(history, "test_loss")
    result["source_state_key"] = checkpoint.get("source_state_key", history.get("source_state_key"))
    result["target_transform"] = checkpoint.get("target_transform")


def _lbfgs_counters(optimizer: torch.optim.Optimizer) -> Tuple[int, int]:
    params = optimizer.param_groups[0]["params"]
    if not params:
        return 0, 0
    state = optimizer.state.get(params[0], {})
    return int(state.get("n_iter", 0)), int(state.get("func_evals", 0))


def train_lbfgs_from_checkpoint(
    data_path: Path,
    checkpoint_path: Path,
    save_path: Optional[Path],
    *,
    max_epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_VAL_PATIENCE,
    validation_interval: Optional[int] = DEFAULT_VALIDATION_INTERVAL,
    max_eval_multiplier: int = 20,
    learning_rate: float = 1.0,
    history_size: int = 100,
    tolerance_grad: float = 1e-10,
    tolerance_change: float = 1e-12,
    min_delta: float = 0.0,
    seed: int = DEFAULT_SEED,
    line_search_fn: Optional[str] = "strong_wolfe",
    verbose: bool = True,
    ndata_train: int = DEFAULT_NDATA_TRAIN,
    ndata_val: int = DEFAULT_NDATA_VAL,
) -> Tuple[MLP, Dict]:
    """Run full-batch L-BFGS from an Adam checkpoint and save best validation state."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    source_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    input_dim = int(source_checkpoint["input_dim"])
    hidden_dim = int(source_checkpoint["hidden_dim"])
    var_names = list(source_checkpoint.get("var_names", []))

    state_dict, source_state_key = _select_checkpoint_state(source_checkpoint)
    model = MLP(input_dim, hidden_dim).double()
    model.load_state_dict(state_dict)
    model.train()

    X_data, y_data, loaded_var_names = load_data(data_path)
    if var_names and list(loaded_var_names) != var_names:
        raise ValueError(
            f"Checkpoint variables {var_names} do not match data variables {loaded_var_names}"
        )
    if X_data.shape[1] != input_dim:
        raise ValueError(
            f"Checkpoint input_dim={input_dim} does not match data dimension {X_data.shape[1]}"
        )

    X_train, X_val, y_train, y_val, ndata_train, ndata_val = split_train_val(
        X_data,
        y_data,
        ndata_train=ndata_train,
        ndata_val=ndata_val,
    )
    try:
        validate_checkpoint_split(
            source_checkpoint,
            ndata_train=ndata_train,
            ndata_val=ndata_val,
            label=f"Source Adam checkpoint {checkpoint_path}",
        )
    except ValueError as exc:
        raise ValueError(
            f"{exc}. Regenerate the Adam checkpoint with the same split before "
            "running L-BFGS."
        ) from exc
    target_transform_metadata = target_transform_from_checkpoint(source_checkpoint)
    y_train_fit = transform_targets_np(y_train, target_transform_metadata)
    y_val_fit = transform_targets_np(y_val, target_transform_metadata)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float64)
    y_train_tensor = torch.tensor(y_train_fit, dtype=torch.float64)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float64)
    y_val_tensor = torch.tensor(y_val_fit, dtype=torch.float64)

    criterion = nn.MSELoss()
    if max_epochs < 1:
        raise ValueError(f"Need at least 1 L-BFGS iteration, got {max_epochs}")
    if validation_interval is None:
        validation_interval = max_epochs
    validation_interval = max(1, min(int(validation_interval), int(max_epochs)))
    max_eval_multiplier = max(1, int(max_eval_multiplier))

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=learning_rate,
        max_iter=validation_interval,
        max_eval=validation_interval * max_eval_multiplier,
        history_size=history_size,
        tolerance_grad=tolerance_grad,
        tolerance_change=tolerance_change,
        line_search_fn=line_search_fn,
    )

    history = {
        "train_loss": [],
        "test_loss": [],
        "epochs": [],
        "iterations": [],
        "func_evals": [],
        "source_checkpoint": str(checkpoint_path),
        "source_state_key": source_state_key,
        "loss_coordinate": target_transform_metadata.get("name", "identity"),
    }

    train_loss, val_loss = _evaluate_mse(
        model, criterion, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor
    )
    history["train_loss"].append(train_loss)
    history["test_loss"].append(val_loss)
    history["epochs"].append(0)
    history["iterations"].append(0)
    history["func_evals"].append(0)

    best_train_loss = train_loss
    best_test_loss = val_loss
    best_epoch = 0
    best_iteration = 0
    best_model_state_dict = _clone_state_dict(model)
    final_epoch = 0
    final_iteration = 0
    final_func_evals = 0
    halt_reason = "epoch_budget"

    if verbose:
        print(f"Training samples: {ndata_train}, Validation samples: {ndata_val}")
        print(f"Loaded {checkpoint_path} ({source_state_key})")
        if target_transform_metadata.get("name") != "identity":
            print(
                "Target transform: "
                f"{target_transform_metadata['name']} "
                f"(y0={float(target_transform_metadata['y0']):.6g}, "
                f"scale={float(target_transform_metadata['scale']):.6g})"
            )
        print(f"Iteration {0:5d} | Train Loss: {train_loss:.6e} | Val Loss: {val_loss:.6e}")

    while final_iteration < max_epochs:
        step_iterations = min(validation_interval, max_epochs - final_iteration)
        for group in optimizer.param_groups:
            group["max_iter"] = step_iterations
            group["max_eval"] = max(1, step_iterations * max_eval_multiplier)

        def closure():
            optimizer.zero_grad(set_to_none=True)
            y_pred = model(X_train_tensor)
            loss = criterion(y_pred, y_train_tensor)
            loss.backward()
            return loss

        start_iteration, _ = _lbfgs_counters(optimizer)
        optimizer.step(closure)
        end_iteration, final_func_evals = _lbfgs_counters(optimizer)
        step_actual_iterations = end_iteration - start_iteration
        if step_actual_iterations <= 0:
            halt_reason = "lbfgs_converged"
            break

        final_iteration = min(end_iteration, max_epochs)
        final_epoch = final_iteration

        train_loss, val_loss = _evaluate_mse(
            model, criterion, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor
        )
        history["train_loss"].append(train_loss)
        history["test_loss"].append(val_loss)
        history["epochs"].append(final_iteration)
        history["iterations"].append(final_iteration)
        history["func_evals"].append(final_func_evals)

        if verbose:
            print(
                f"Iteration {final_iteration:5d} | "
                f"Train Loss: {train_loss:.6e} | Val Loss: {val_loss:.6e}"
            )

        if val_loss < best_test_loss - min_delta:
            best_train_loss = train_loss
            best_test_loss = val_loss
            best_epoch = final_iteration
            best_iteration = final_iteration
            best_model_state_dict = _clone_state_dict(model)

        if final_iteration < max_epochs and final_iteration - best_iteration >= patience:
            halt_reason = "validation_patience"
            if verbose:
                print(
                    f"Early stopping at iteration {final_iteration} "
                    f"(validation patience)"
                )
            break

        if step_actual_iterations < step_iterations:
            halt_reason = "lbfgs_converged"
            if verbose:
                print(f"L-BFGS converged after {final_iteration} iterations")
            break

    final_train_loss, final_test_loss = _evaluate_mse(
        model, criterion, X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor
    )
    final_model_state_dict = _clone_state_dict(model)

    history["final_train_loss"] = final_train_loss
    history["final_test_loss"] = final_test_loss
    history["best_train_loss"] = best_train_loss
    history["best_test_loss"] = best_test_loss
    history["best_epoch"] = best_epoch
    history["final_epoch"] = final_epoch
    history["best_iteration"] = best_iteration
    history["final_iteration"] = final_iteration
    history["final_func_evals"] = final_func_evals
    history["halt_reason"] = halt_reason

    checkpoint = {
        # Backward-compatible default: load the validation-best L-BFGS model.
        "model_state_dict": best_model_state_dict,
        "final_model_state_dict": final_model_state_dict,
        "best_model_state_dict": best_model_state_dict,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "var_names": var_names or list(loaded_var_names),
        "train_loss": final_train_loss,
        "test_loss": final_test_loss,
        "best_train_loss": best_train_loss,
        "best_test_loss": best_test_loss,
        "best_epoch": best_epoch,
        "final_epoch": final_epoch,
        "best_iteration": best_iteration,
        "final_iteration": final_iteration,
        "final_func_evals": final_func_evals,
        "halt_reason": halt_reason,
        "epochs_requested": int(max_epochs),
        "patience": int(patience),
        "validation_interval": validation_interval,
        "max_eval_multiplier": max_eval_multiplier,
        "batch_size": int(ndata_train),
        "full_batch": True,
        "shuffle_train": False,
        "learning_rate": float(learning_rate),
        "history_size": int(history_size),
        "tolerance_grad": float(tolerance_grad),
        "tolerance_change": float(tolerance_change),
        "min_delta": float(min_delta),
        "seed": int(seed),
        "line_search_fn": line_search_fn,
        "split_policy": "contiguous",
        "ndata_train": ndata_train,
        "ndata_val": ndata_val,
        "data_path": str(data_path),
        "target_transform": target_transform_metadata,
        "loss_coordinate": target_transform_metadata.get("name", "identity"),
        "source_checkpoint": str(checkpoint_path),
        "source_optimizer_type": source_checkpoint.get("optimizer_type", "Adam"),
        "source_state_key": source_state_key,
        "train_history": history,
        "optimizer_type": "Adam_LBFGS",
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, save_path)
        if verbose:
            print(f"Model saved to {save_path}")

    if verbose:
        print(f"Final Train Loss: {final_train_loss:.6e}")
        print(f"Final Val Loss:   {final_test_loss:.6e}")
        print(f"Best Val Loss:    {best_test_loss:.6e} (iteration {best_iteration})")

    return model, checkpoint


def _infer_data_path(checkpoint_path: Path, data_dir: Path) -> Optional[Path]:
    stem = checkpoint_path.name
    if stem.endswith("_adam.pt"):
        equation = stem[:-len("_adam.pt")]
    elif stem.endswith("_adam_lbfgs.pt"):
        equation = stem[:-len("_adam_lbfgs.pt")]
    else:
        equation = checkpoint_path.stem
    data_path = data_dir / f"{equation}_data.csv"
    if data_path.exists():
        return data_path
    return None


def _parallel_worker_args(args: argparse.Namespace) -> Dict:
    """Copy every CLI setting needed by a spawned L-BFGS worker."""
    return {
        "epochs": args.epochs,
        "patience": args.patience,
        "validation_interval": args.validation_interval,
        "max_eval_multiplier": args.max_eval_multiplier,
        "lr": args.lr,
        "history_size": args.history_size,
        "tolerance_grad": args.tolerance_grad,
        "tolerance_change": args.tolerance_change,
        "min_delta": args.min_delta,
        "seed": args.seed,
        "line_search_fn": args.line_search_fn,
        "force": args.force,
        "quiet": True,
        "ndata_train": args.ndata_train,
        "ndata_val": args.ndata_val,
    }


def process_one(
    data_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    args: argparse.Namespace,
    *,
    emit_output: bool = True,
) -> Dict:
    result = {
        "equation": extract_equation_stem(data_path),
        "data_path": str(data_path),
        "checkpoint_path": str(checkpoint_path),
        "output_path": str(output_path),
        "success": False,
        "train_loss": None,
        "val_loss": None,
        "best_train_loss": None,
        "best_val_loss": None,
        "best_epoch": None,
        "final_epoch": None,
        "best_iteration": None,
        "final_iteration": None,
        "halt_reason": None,
        "initial_train_loss": None,
        "initial_val_loss": None,
        "source_state_key": None,
        "target_transform": None,
        "walltime_seconds": None,
        "error": None,
    }

    if output_path.exists() and not args.force:
        try:
            existing_checkpoint = torch.load(output_path, map_location="cpu", weights_only=False)
            X_data, y_data, _ = load_data(data_path)
            *_, expected_train, expected_val = split_train_val(
                X_data,
                y_data,
                ndata_train=args.ndata_train,
                ndata_val=args.ndata_val,
            )
            validate_checkpoint_split(
                existing_checkpoint,
                ndata_train=expected_train,
                ndata_val=expected_val,
                label=f"Existing L-BFGS checkpoint {output_path}",
            )
            _enrich_result_from_checkpoint(result, existing_checkpoint)
        except Exception as exc:
            result["error"] = f"{exc}. Re-run with --force to replace it."
            if emit_output:
                print(f"{result['equation']} failed: {result['error']}")
            return result
        if emit_output:
            print(f"{result['equation']} - L-BFGS model already exists, skipping")
        result["success"] = True
        result["skipped"] = True
        return result

    start_time = time.time()
    try:
        _, checkpoint = train_lbfgs_from_checkpoint(
            data_path,
            checkpoint_path,
            output_path,
            max_epochs=args.epochs,
            patience=args.patience,
            validation_interval=args.validation_interval,
            max_eval_multiplier=args.max_eval_multiplier,
            learning_rate=args.lr,
            history_size=args.history_size,
            tolerance_grad=args.tolerance_grad,
            tolerance_change=args.tolerance_change,
            min_delta=args.min_delta,
            seed=args.seed,
            line_search_fn=args.line_search_fn,
            verbose=(not args.quiet) and emit_output,
            ndata_train=args.ndata_train,
            ndata_val=args.ndata_val,
        )
        elapsed = time.time() - start_time
        result["success"] = True
        result["walltime_seconds"] = elapsed
        _enrich_result_from_checkpoint(result, checkpoint)
        if emit_output:
            print(f"{result['equation']} completed in {elapsed/60:.2f} minutes")
            print(f"  {_format_val_progress(result, prefix='')}")
    except Exception as exc:
        elapsed = time.time() - start_time
        result["walltime_seconds"] = elapsed
        result["error"] = str(exc)
        if emit_output:
            print(f"{result['equation']} failed after {elapsed/60:.2f} minutes")
            print(f"  Error: {exc}")

    return result


def _process_one_worker(payload: Dict) -> Dict:
    """Process-pool entrypoint for one L-BFGS continuation."""
    args = argparse.Namespace(**payload["args"])
    return process_one(
        Path(payload["data_path"]),
        Path(payload["checkpoint_path"]),
        Path(payload["output_path"]),
        args,
        emit_output=False,
    )


def _print_compact_result(done: int, total: int, result: Dict) -> None:
    equation = result.get("equation", "<unknown>")
    if result.get("success"):
        suffix = _format_val_progress(result)
        if result.get("skipped", False):
            print(f"[{done}/{total}] OK {equation} skipped{suffix}")
        else:
            print(f"[{done}/{total}] OK {equation}{suffix}")
    else:
        print(f"[{done}/{total}] FAIL {equation}: {result.get('error')}")


def _format_val_progress(result: Dict, *, prefix: str = " | ") -> str:
    initial = result.get("initial_val_loss")
    best = result.get("best_val_loss", result.get("val_loss"))
    best_iteration = result.get("best_iteration", result.get("best_epoch"))
    final_iteration = result.get("final_iteration", result.get("final_epoch"))

    if isinstance(initial, (float, int)) and isinstance(best, (float, int)):
        text = f"{prefix}val {initial:.3e} -> best {best:.3e}"
    elif isinstance(best, (float, int)):
        text = f"{prefix}best val {best:.3e}"
    else:
        return ""

    if isinstance(best_iteration, int) and isinstance(final_iteration, int):
        text += f" @ iter {best_iteration}/{final_iteration}"
    elif isinstance(final_iteration, int):
        text += f" after {final_iteration} iterations"
    return text


def write_summary(
    results: List[Dict],
    output_path: Path,
    configuration: Optional[Dict] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    successful = sum(1 for item in results if item["success"])
    skipped = sum(1 for item in results if item.get("skipped", False))
    failed = total - successful
    total_time = sum(item["walltime_seconds"] or 0.0 for item in results)
    summary = {
        "total_equations": total,
        "successful": successful,
        "failed": failed,
        "skipped": skipped,
        "total_walltime_hours": total_time / 3600.0,
        "configuration": configuration or {},
        "results": results,
    }
    with open(output_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Summary saved to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Continue Adam MLP checkpoints with full-batch L-BFGS."
    )
    parser.add_argument("--data", type=Path, default=None, help="Single CSV data file.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Single Adam checkpoint.")
    parser.add_argument("--save", type=Path, default=None, help="Single output checkpoint path.")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--adam_dir", type=Path, default=DEFAULT_ADAM_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pattern", type=str, default="pb*_data.csv")
    parser.add_argument(
        "--ndata_train",
        type=int,
        default=DEFAULT_NDATA_TRAIN,
        help="Leading training rows (default: 15000).",
    )
    parser.add_argument(
        "--ndata_val",
        type=int,
        default=DEFAULT_NDATA_VAL,
        help="Following validation rows (default: 5000).",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_VAL_PATIENCE)
    parser.add_argument(
        "--validation_interval",
        type=int,
        default=DEFAULT_VALIDATION_INTERVAL,
        help=(
            "Number of L-BFGS iterations between validation checks. "
            "Defaults to 100, matching the LM reference validation cadence."
        ),
    )
    parser.add_argument(
        "--max_eval_multiplier",
        type=int,
        default=20,
        help="Allow this many closure evaluations per requested L-BFGS iteration.",
    )
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--history_size", type=int, default=100)
    parser.add_argument("--tolerance_grad", type=float, default=1e-10)
    parser.add_argument("--tolerance_change", type=float, default=1e-12)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--line_search_fn",
        choices=("strong_wolfe", "none"),
        default="strong_wolfe",
        help="PyTorch L-BFGS line search option.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start_from", type=int, default=0)
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated equation stems, e.g. pb000_I_6_2a,pb001_I_6_2.",
    )
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Overwrite existing L-BFGS outputs.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch output.")
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Number of equations to continue in parallel (default: JOBS env var or 1)",
    )
    args = parser.parse_args()

    if args.line_search_fn == "none":
        args.line_search_fn = None

    print(
        "LM-matched run policy: "
        f"train={args.ndata_train}, validation={args.ndata_val}, "
        f"iterations={args.epochs}, seed={args.seed}, "
        f"validation interval={args.validation_interval}, "
        f"validation patience={args.patience}"
    )

    if args.checkpoint is not None:
        if args.data is None:
            args.data = _infer_data_path(args.checkpoint, args.data_dir)
        if args.data is None:
            raise SystemExit("--data is required when it cannot be inferred from --checkpoint")
        save_path = args.save
        if save_path is None:
            save_path = args.output_dir / f"{extract_equation_stem(args.data)}_adam_lbfgs.pt"
        result = process_one(args.data, args.checkpoint, save_path, args)
        return 0 if result["success"] else 1

    data_files = find_data_files(args.data_dir, args.pattern)
    if args.only is not None:
        only = {item.strip() for item in args.only.split(",") if item.strip()}
        data_files = [path for path in data_files if extract_equation_stem(path) in only]
    if args.start_from > 0:
        data_files = data_files[args.start_from:]
    if args.limit is not None:
        data_files = data_files[:args.limit]

    if not data_files:
        print(f"No data files selected in {args.data_dir}")
        return 1

    jobs = args.jobs if args.jobs is not None else default_jobs()
    jobs = max(1, int(jobs))
    results = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if jobs > 1 and len(data_files) > 1:
        print(f"Running with {jobs} parallel jobs")
        results = [None] * len(data_files)
        payloads = []
        immediate_results = []
        worker_args = _parallel_worker_args(args)
        for index, data_file in enumerate(data_files):
            equation = extract_equation_stem(data_file)
            checkpoint_path = args.adam_dir / f"{equation}_adam.pt"
            output_path = args.output_dir / f"{equation}_adam_lbfgs.pt"
            if not checkpoint_path.exists():
                result = {
                    "equation": equation,
                    "data_path": str(data_file),
                    "checkpoint_path": str(checkpoint_path),
                    "output_path": str(output_path),
                    "success": False,
                    "error": f"Adam checkpoint not found: {checkpoint_path}",
                    "walltime_seconds": 0.0,
                }
                results[index] = result
                immediate_results.append(result)
            else:
                payloads.append({
                    "index": index,
                    "data_path": str(data_file),
                    "checkpoint_path": str(checkpoint_path),
                    "output_path": str(output_path),
                    "args": worker_args,
                })

        completed = 0
        for result in immediate_results:
            completed += 1
            _print_compact_result(completed, len(data_files), result)

        with ProcessPoolExecutor(max_workers=jobs) as executor:
            future_to_index = {
                executor.submit(_process_one_worker, payload): payload["index"]
                for payload in payloads
            }
            for future in as_completed(future_to_index):
                completed += 1
                index = future_to_index[future]
                try:
                    result = future.result()
                except Exception as exc:
                    data_file = data_files[index]
                    equation = extract_equation_stem(data_file)
                    checkpoint_path = args.adam_dir / f"{equation}_adam.pt"
                    output_path = args.output_dir / f"{equation}_adam_lbfgs.pt"
                    result = {
                        "equation": equation,
                        "data_path": str(data_file),
                        "checkpoint_path": str(checkpoint_path),
                        "output_path": str(output_path),
                        "success": False,
                        "walltime_seconds": None,
                        "error": str(exc),
                    }
                results[index] = result
                _print_compact_result(completed, len(data_files), result)
        results = [result for result in results if result is not None]
    else:
        for index, data_file in enumerate(data_files, 1):
            equation = extract_equation_stem(data_file)
            checkpoint_path = args.adam_dir / f"{equation}_adam.pt"
            output_path = args.output_dir / f"{equation}_adam_lbfgs.pt"
            print(f"\n[{index}/{len(data_files)}] Equation: {equation}")
            if not checkpoint_path.exists():
                result = {
                    "equation": equation,
                    "data_path": str(data_file),
                    "checkpoint_path": str(checkpoint_path),
                    "output_path": str(output_path),
                    "success": False,
                    "error": f"Adam checkpoint not found: {checkpoint_path}",
                    "walltime_seconds": 0.0,
                }
                print(result["error"])
            else:
                result = process_one(data_file, checkpoint_path, output_path, args)
            results.append(result)

    summary_path = args.summary
    if summary_path is None:
        summary_path = args.output_dir / "mlp_lbfgs_summary.json"
    write_summary(
        results,
        summary_path,
        configuration={
            "epochs": int(args.epochs),
            "ndata_train": int(args.ndata_train),
            "ndata_val": int(args.ndata_val),
            "seed": int(args.seed),
            "validation_interval": int(args.validation_interval),
            "patience": int(args.patience),
            "learning_rate": float(args.lr),
            "history_size": int(args.history_size),
            "tolerance_grad": float(args.tolerance_grad),
            "tolerance_change": float(args.tolerance_change),
            "min_delta": float(args.min_delta),
            "line_search_fn": args.line_search_fn,
            "batch_policy": "full_train_set",
            "shuffle_train": False,
            "split_policy": "contiguous",
        },
    )

    failed = sum(1 for item in results if not item["success"] and not item.get("skipped", False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
