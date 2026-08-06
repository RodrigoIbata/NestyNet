# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Standalone MLP training suite - mirrors run_stageA_suite.py for fair comparison.

This script trains baseline MLP models on AI Feynman equations using the same
data that Stage A uses. MLPs are trained with Adam optimizer and saved for
later derivative evaluation.

Usage:
    # Train MLPs on all available equations
    python run_mlp_suite.py

    # Quick test on first 5 equations
    python run_mlp_suite.py --limit 5

    # Train with custom architecture
    python run_mlp_suite.py --hidden_dim 128 --epochs 10000

    # Resume from specific equation
    python run_mlp_suite.py --start_from 10
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import torch

# Add parent directory for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
sys.path.insert(0, project_root)

try:
    from .train_mlp import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_EPOCHS,
        DEFAULT_NDATA_TRAIN,
        DEFAULT_NDATA_VAL,
        DEFAULT_SEED,
        DEFAULT_VAL_PATIENCE,
        DEFAULT_VALIDATION_INTERVAL,
        load_data,
        split_train_val,
        train_mlp,
        validate_checkpoint_split,
    )
except ImportError:
    from train_mlp import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_EPOCHS,
        DEFAULT_NDATA_TRAIN,
        DEFAULT_NDATA_VAL,
        DEFAULT_SEED,
        DEFAULT_VAL_PATIENCE,
        DEFAULT_VALIDATION_INTERVAL,
        load_data,
        split_train_val,
        train_mlp,
        validate_checkpoint_split,
    )

DEFAULT_DATA_DIR = str((Path(script_dir) / ".." / ".." / "data").resolve())
DEFAULT_OUTPUT_DIR = str((Path(script_dir) / "results" / "mlp_models").resolve())


def default_jobs() -> int:
    """Read worker count from JOBS, defaulting to serial execution."""
    raw = os.environ.get("JOBS", "1").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(f"JOBS must be a positive integer, got {raw!r}") from exc


def find_data_files(data_dir: str, pattern: str = "pb*_data.csv") -> List[Path]:
    """
    Find AI Feynman pb* data files in the data directory.

    Args:
        data_dir: Directory containing CSV data files
        pattern: Glob pattern for data files (default: pb*_data.csv for AI Feynman problems)

    Returns:
        List of Path objects for data files
    """
    data_path = Path(data_dir).resolve()

    if not data_path.exists():
        print(f"Error: Data directory not found: {data_dir}")
        return []

    # Find all matching CSV files (only pb* by default to match AI Feynman benchmark)
    data_files = sorted(data_path.glob(pattern))

    return data_files


def extract_equation_stem(data_file: Path) -> str:
    """Extract equation stem from data file path."""
    return data_file.stem.replace('_data', '')


def _checkpoint_target_transform_name(checkpoint: Dict) -> str:
    metadata = checkpoint.get("target_transform", {})
    if isinstance(metadata, dict):
        return str(metadata.get("name", "identity"))
    return str(metadata or "identity")


def train_mlp_for_equation(
    data_path: Path,
    output_dir: str,
    hidden_dim: int = 64,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = DEFAULT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    validation_interval: int = DEFAULT_VALIDATION_INTERVAL,
    val_patience: int = DEFAULT_VAL_PATIENCE,
    learning_rate: float = 1e-3,
    target_transform: str = "identity",
    force: bool = False,
    verbose: bool = False,
    emit_output: bool = True,
    ndata_train: int = DEFAULT_NDATA_TRAIN,
    ndata_val: int = DEFAULT_NDATA_VAL,
) -> Dict:
    """
    Train MLP for a single equation.

    Args:
        data_path: Path to CSV data file
        output_dir: Directory to save trained models
        hidden_dim: Hidden layer size
        epochs: Number of training epochs
        seed: Random seed
        batch_size: Training and validation batch size
        validation_interval: Steps between validation checks
        val_patience: Steps without validation improvement before stopping
        learning_rate: Adam learning rate
        target_transform: Target coordinate for optimization
        force: Overwrite existing checkpoint
        verbose: Print training progress
        emit_output: Print per-equation status messages
        ndata_train: Leading training rows for standard AI Feynman CSVs
        ndata_val: Following validation rows for standard AI Feynman CSVs

    Returns:
        result: Dictionary with training results
    """
    result = {
        "equation": extract_equation_stem(data_path),
        "data_path": str(data_path),
        "success": False,
        "train_loss": None,
        "val_loss": None,
        "best_train_loss": None,
        "best_val_loss": None,
        "best_epoch": None,
        "final_epoch": None,
        "halt_reason": None,
        "walltime_seconds": None,
        "error": None,
    }

    # Check if data file exists
    if not data_path.exists():
        result["error"] = f"Data file not found: {data_path}"
        return result

    # Construct output path
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_save_path = output_path / f"{result['equation']}_adam.pt"

    # Skip only checkpoints with the requested data membership and target
    # coordinate. This prevents a 5000+5000 baseline from silently entering a
    # 15000+5000 Paper I comparison.
    if model_save_path.exists() and not force:
        try:
            X_data, y_data, _ = load_data(data_path)
            *_, expected_train, expected_val = split_train_val(
                X_data,
                y_data,
                ndata_train=ndata_train,
                ndata_val=ndata_val,
            )
            checkpoint = torch.load(
                model_save_path,
                map_location="cpu",
                weights_only=False,
            )
            validate_checkpoint_split(
                checkpoint,
                ndata_train=expected_train,
                ndata_val=expected_val,
                label=f"Existing Adam checkpoint {model_save_path}",
            )
            actual_transform = _checkpoint_target_transform_name(checkpoint)
            if actual_transform != target_transform:
                raise ValueError(
                    f"Existing Adam checkpoint {model_save_path} uses "
                    f"target_transform={actual_transform!r} "
                    f"(expected {target_transform!r})"
                )
        except Exception as exc:
            result["error"] = f"{exc}. Re-run with --force to replace it."
            if emit_output:
                print(f"✗ {result['equation']} - {result['error']}")
            return result
        else:
            if emit_output:
                print(f"✓ {result['equation']} - Model already exists, skipping")
            result["success"] = True
            result["skipped"] = True
        return result

    if emit_output:
        print(f"\n{'='*60}")
        print(f"Training MLP for {result['equation']}")
        print(f"Data: {data_path}")
        print(f"Output: {model_save_path}")
        print(f"{'='*60}\n")

    start_time = time.time()

    try:
        # Train MLP
        model, history, X_train, X_test, y_train, y_test, var_names = train_mlp(
            data_path=str(data_path),
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            num_epochs=epochs,
            seed=seed,
            save_path=str(model_save_path),
            verbose=verbose,
            target_transform=target_transform,
            batch_size=batch_size,
            validation_interval=validation_interval,
            val_patience=val_patience,
            ndata_train=ndata_train,
            ndata_val=ndata_val,
        )

        elapsed = time.time() - start_time

        # Extract final and validation-best losses.
        final_train_loss = history.get('final_train_loss')
        final_val_loss = history.get('final_test_loss')
        if final_train_loss is None:
            final_train_loss = history['train_loss'][-1] if history['train_loss'] else None
        if final_val_loss is None:
            final_val_loss = history['test_loss'][-1] if history['test_loss'] else None
        best_train_loss = history.get('best_train_loss')
        best_val_loss = history.get('best_test_loss')
        best_epoch = history.get('best_epoch')
        final_epoch = history.get('final_epoch')
        halt_reason = history.get('halt_reason')

        result["success"] = True
        result["train_loss"] = final_train_loss
        result["val_loss"] = final_val_loss
        result["best_train_loss"] = best_train_loss
        result["best_val_loss"] = best_val_loss
        result["best_epoch"] = best_epoch
        result["final_epoch"] = final_epoch
        result["halt_reason"] = halt_reason
        result["walltime_seconds"] = elapsed

        if emit_output:
            print(f"✓ {result['equation']} completed in {elapsed/60:.2f} minutes")
            print(f"  Final train loss: {final_train_loss:.6e}")
            print(f"  Final val loss: {final_val_loss:.6e}")
            print(f"  Best val loss: {best_val_loss:.6e} (epoch {best_epoch})")

    except Exception as e:
        elapsed = time.time() - start_time
        result["walltime_seconds"] = elapsed
        result["error"] = str(e)

        if emit_output:
            print(f"✗ {result['equation']} failed after {elapsed/60:.2f} minutes")
            print(f"  Error: {e}")

    return result


def _train_mlp_worker(payload: Dict) -> Dict:
    """Process-pool entrypoint for one equation."""
    return train_mlp_for_equation(
        data_path=Path(payload["data_path"]),
        output_dir=payload["output_dir"],
        hidden_dim=payload["hidden_dim"],
        epochs=payload["epochs"],
        seed=payload["seed"],
        batch_size=payload["batch_size"],
        validation_interval=payload["validation_interval"],
        val_patience=payload["val_patience"],
        learning_rate=payload["learning_rate"],
        target_transform=payload["target_transform"],
        force=payload["force"],
        verbose=payload["verbose"],
        emit_output=False,
        ndata_train=payload["ndata_train"],
        ndata_val=payload["ndata_val"],
    )


def _print_compact_result(done: int, total: int, result: Dict) -> None:
    equation = result.get("equation", "<unknown>")
    if result.get("success"):
        if result.get("skipped", False):
            print(f"[{done}/{total}] ✓ {equation} skipped")
        else:
            val = result.get("best_val_loss", result.get("val_loss"))
            suffix = f" | best val {val:.6e}" if isinstance(val, (float, int)) else ""
            print(f"[{done}/{total}] ✓ {equation}{suffix}")
    else:
        print(f"[{done}/{total}] ✗ {equation}: {result.get('error')}")


def write_summary_report(
    results: List[Dict],
    output_path: str = "results/mlp_suite_summary.json",
    configuration: Optional[Dict] = None,
):
    """Write summary report of MLP training run."""
    total = len(results)
    successful = sum(1 for r in results if r["success"])
    failed = total - successful
    skipped = sum(1 for r in results if r.get("skipped", False))
    success_pct = (100 * successful / total) if total > 0 else 0.0
    failed_pct = (100 * failed / total) if total > 0 else 0.0

    total_time = sum(r["walltime_seconds"] or 0 for r in results)

    summary = {
        "total_equations": total,
        "successful": successful,
        "failed": failed,
        "skipped": skipped,
        "total_walltime_hours": total_time / 3600,
        "configuration": configuration or {},
        "results": results,
    }

    # Save JSON
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print("MLP TRAINING SUITE SUMMARY")
    print(f"{'='*60}")
    print(f"Total equations:    {total:4d}")
    print(f"Successful:         {successful:4d} ({success_pct:.1f}%)")
    print(f"Failed:             {failed:4d} ({failed_pct:.1f}%)")
    print(f"Skipped (existing): {skipped:4d}")
    print(f"Total walltime:     {total_time/3600:.2f} hours")
    if successful > 0:
        avg_time = (total_time / successful) / 60
        print(f"Avg time/equation:  {avg_time:.2f} minutes")
    print(f"\nSummary saved to: {output_path}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train MLP baselines on AI Feynman equations",
        epilog="Example: python run_mlp_suite.py --limit 5 --hidden_dim 64"
    )

    # Data options
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help=f"Directory containing CSV data files (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="pb*_data.csv",
        help="Glob pattern for data files (default: pb*_data.csv for AI Feynman)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save trained models (default: {DEFAULT_OUTPUT_DIR})",
    )

    # Model architecture
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=64,
        help="Hidden layer size (default: 64)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Training epochs (default: 10000, matching the LM reference budget)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed (default: 1234)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Training and validation batch size (default: 5000)",
    )
    parser.add_argument(
        "--ndata_train",
        type=int,
        default=DEFAULT_NDATA_TRAIN,
        help="Leading training rows (default: 15000)",
    )
    parser.add_argument(
        "--ndata_val",
        type=int,
        default=DEFAULT_NDATA_VAL,
        help="Following validation rows (default: 5000)",
    )
    parser.add_argument(
        "--validation_interval",
        type=int,
        default=DEFAULT_VALIDATION_INTERVAL,
        help="Steps between validation checks (default: 100)",
    )
    parser.add_argument(
        "--val_patience",
        type=int,
        default=DEFAULT_VAL_PATIENCE,
        help="Steps without validation improvement before stopping (default: 1000)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--target_transform",
        type=str,
        default="identity",
        choices=("identity", "centered_asinh"),
        help="Target coordinate for optimization (default: identity)",
    )

    # Execution control
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of equations to process",
    )
    parser.add_argument(
        "--start_from",
        type=int,
        default=0,
        help="Start from equation n (skip equations 0 to n-1)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Train only specific equations (comma-separated stems, e.g., 'pb000,pb001')",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed training output",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Adam checkpoints",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Number of equations to train in parallel (default: JOBS env var or 1)",
    )

    # Summary output
    parser.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Path to save summary JSON (default: results/mlp_suite_summary.json)",
    )

    args = parser.parse_args()

    print("="*60)
    print("MLP TRAINING SUITE")
    print("="*60)
    print()

    # Find data files
    print(f"Scanning for data files in {args.data_dir} (pattern: {args.pattern})...")
    data_files = find_data_files(args.data_dir, pattern=args.pattern)

    if not data_files:
        print(f"Error: No data files found in {args.data_dir}")
        return 1

    print(f"Found {len(data_files)} data files")
    print(
        "LM-matched run policy: "
        f"train={args.ndata_train}, validation={args.ndata_val}, "
        f"epochs={args.epochs}, batch={args.batch_size}, seed={args.seed}, "
        f"validation interval={args.validation_interval}, "
        f"validation patience={args.val_patience}"
    )

    # Filter by --only if specified
    if args.only is not None:
        only_stems = [s.strip() for s in args.only.split(',')]
        data_files = [
            f for f in data_files
            if extract_equation_stem(f) in only_stems
        ]
        print(f"Filtered to {len(data_files)} equations (--only: {', '.join(only_stems)})")

    # Apply start_from
    if args.start_from > 0:
        if args.start_from >= len(data_files):
            print(f"Error: start_from ({args.start_from}) >= total files ({len(data_files)})")
            return 1
        data_files = data_files[args.start_from:]
        print(f"Starting from equation {args.start_from} (skipping first {args.start_from})")

    # Apply limit
    if args.limit is not None:
        data_files = data_files[:args.limit]
        print(f"Limited to first {args.limit} equations")

    if not data_files:
        print("Error: No equations selected after applying filters.")
        return 1

    print(f"\nProcessing {len(data_files)} equations...")
    print()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models will be saved to: {output_dir}")
    print()

    # Train MLPs
    results = []
    total_start = time.time()
    jobs = args.jobs if args.jobs is not None else default_jobs()
    jobs = max(1, int(jobs))

    if jobs > 1 and len(data_files) > 1:
        print(f"Running with {jobs} parallel jobs")
        if args.verbose:
            print("Per-epoch verbose output is disabled in parallel mode.")
        results = [None] * len(data_files)
        payloads = []
        for i, data_file in enumerate(data_files):
            payloads.append({
                "data_path": str(data_file),
                "output_dir": args.output_dir,
                "hidden_dim": args.hidden_dim,
                "epochs": args.epochs,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "ndata_train": args.ndata_train,
                "ndata_val": args.ndata_val,
                "validation_interval": args.validation_interval,
                "val_patience": args.val_patience,
                "learning_rate": args.lr,
                "target_transform": args.target_transform,
                "force": args.force,
                "verbose": False,
            })

        with ProcessPoolExecutor(max_workers=jobs) as executor:
            future_to_index = {
                executor.submit(_train_mlp_worker, payload): i
                for i, payload in enumerate(payloads)
            }
            for done, future in enumerate(as_completed(future_to_index), 1):
                index = future_to_index[future]
                try:
                    result = future.result()
                except Exception as exc:
                    data_file = data_files[index]
                    result = {
                        "equation": extract_equation_stem(data_file),
                        "data_path": str(data_file),
                        "success": False,
                        "walltime_seconds": None,
                        "error": str(exc),
                    }
                results[index] = result
                _print_compact_result(done, len(data_files), result)
        results = [result for result in results if result is not None]
    else:
        for i, data_file in enumerate(data_files, 1):
            equation_stem = extract_equation_stem(data_file)

            print(f"\n[{i}/{len(data_files)}] Equation: {equation_stem}")

            result = train_mlp_for_equation(
                data_path=data_file,
                output_dir=args.output_dir,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                seed=args.seed,
                batch_size=args.batch_size,
                validation_interval=args.validation_interval,
                val_patience=args.val_patience,
                learning_rate=args.lr,
                target_transform=args.target_transform,
                force=args.force,
                verbose=args.verbose,
                ndata_train=args.ndata_train,
                ndata_val=args.ndata_val,
            )

            results.append(result)

    total_elapsed = time.time() - total_start

    # Write summary
    summary_path = args.summary
    if summary_path is None:
        summary_path = str(output_dir / "mlp_suite_summary.json")

    write_summary_report(
        results,
        summary_path,
        configuration={
            "epochs": int(args.epochs),
            "ndata_train": int(args.ndata_train),
            "ndata_val": int(args.ndata_val),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
            "validation_interval": int(args.validation_interval),
            "val_patience": int(args.val_patience),
            "learning_rate": float(args.lr),
            "target_transform": str(args.target_transform),
            "split_policy": "contiguous",
        },
    )

    print(f"\nTotal suite runtime: {total_elapsed/3600:.2f} hours")

    # Return exit code
    failed = sum(1 for r in results if not r["success"] and not r.get("skipped", False))
    if failed > 0:
        print(f"\n{failed} equations failed")
        return 1
    else:
        print("\n✓ All equations completed successfully!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
