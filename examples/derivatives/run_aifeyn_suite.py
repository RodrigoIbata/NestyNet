# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Run validation-best dual-layer NestyNet fits over the AI Feynman suite.

The launcher is resumable (existing checkpoints are skipped), records one log
per equation, and accepts the same environment-variable style as the
SRBench ``run_allstages_all.sh`` launcher.  For example::

    JOBS=8 NDATA_TRAIN=15000 NDATA_VAL=5000 BATCH_SIZE=5000 \
        python examples/derivatives/run_aifeyn_suite.py
"""

from __future__ import annotations

import argparse
import contextlib
import filecmp
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paper1_source_identity import build_training_source_identity  # noqa: E402

DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results" / "nestynet_models"
DEFAULT_SPLIT_POLICY = "contiguous"
DEFAULT_DERIVATIVE_CHISQ_TOL = 1.0e-14
DEFAULT_NUM_SEGMENTS = 20
DEFAULT_NDATA_TRAIN = 15000
DEFAULT_NDATA_VAL = 5000
DEFAULT_ASINH_LOSS_CONCENTRATION_FRACTION = 0.01
DEFAULT_ASINH_LOSS_CONCENTRATION_THRESHOLD = 0.50
DEFAULT_ASINH_PROBE_EPOCHS = 300


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


def _env_float(name: str, default: Optional[float]) -> Optional[float]:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _problem_id(path_or_name: Path | str) -> Optional[int]:
    match = re.search(r"(?:^|/)pb(\d+)", str(path_or_name))
    return int(match.group(1)) if match else None


def _tokens(raw: Optional[str]) -> List[str]:
    if raw is None:
        return []
    return [token for token in re.split(r"[\s,]+", raw.strip()) if token]


def _selector_matches(path: Path, selector: str) -> bool:
    selector = Path(selector).stem.removesuffix("_data")
    equation = path.stem.removesuffix("_data")
    if selector.isdigit():
        selector = f"pb{int(selector):03d}"
    if re.fullmatch(r"pb\d+", selector):
        return equation.startswith(f"{selector}_") or equation == selector
    return equation == selector


def _ignored_ids(path: Optional[Path]) -> Set[int]:
    if path is None or not path.exists():
        return set()
    ignored: Set[int] = set()
    for raw_line in path.read_text().splitlines():
        token = raw_line.split("#", 1)[0].strip()
        if not token:
            continue
        problem_id = _problem_id(token)
        if problem_id is None and token.isdigit():
            problem_id = int(token)
        if problem_id is None:
            raise ValueError(f"Invalid problem ID in {path}: {raw_line!r}")
        ignored.add(problem_id)
    return ignored


def _metadata_path(data_path: Path) -> Path:
    suffix = "_data.csv"
    if data_path.name.endswith(suffix):
        return data_path.with_name(data_path.name[: -len(suffix)] + "_metadata.txt")
    return data_path.with_suffix(".txt")


def _equivalent_problem_files(first: Path, second: Path) -> bool:
    """Return True when duplicate-ID inputs contain the same data and metadata."""
    if not filecmp.cmp(first, second, shallow=False):
        return False
    first_metadata = _metadata_path(first)
    second_metadata = _metadata_path(second)
    if first_metadata.exists() and second_metadata.exists():
        return filecmp.cmp(first_metadata, second_metadata, shallow=False)
    return True


def _deduplicate_problem_ids(files: Iterable[Path]) -> List[Path]:
    """Keep one canonical filename per pbNNN, rejecting conflicting duplicates."""
    selected_by_id: Dict[int, Path] = {}
    for path in files:
        problem_id = _problem_id(path.name)
        if problem_id is None:
            continue
        previous = selected_by_id.get(problem_id)
        if previous is None:
            selected_by_id[problem_id] = path
            continue
        if not _equivalent_problem_files(previous, path):
            raise ValueError(
                f"Problem pb{problem_id:03d} has multiple non-identical inputs: "
                f"{previous.name!r} and {path.name!r}"
            )
        # Paths arrive sorted, so the first spelling is deterministic. For
        # pb116 this preserves the historical apostrophe-bearing stem.
    return list(selected_by_id.values())


def select_data_files(
    data_dir: Path,
    *,
    pattern: str,
    start_id: int,
    end_id: int,
    only: Iterable[str],
    skip_ids: Set[int],
    limit: Optional[int],
) -> List[Path]:
    files = sorted(data_dir.glob(pattern))
    selectors = list(only)
    selected: List[Path] = []
    for path in files:
        problem_id = _problem_id(path.name)
        if problem_id is None:
            continue
        if problem_id < start_id or problem_id > end_id or problem_id in skip_ids:
            continue
        if selectors and not any(_selector_matches(path, selector) for selector in selectors):
            continue
        selected.append(path)
    selected = _deduplicate_problem_ids(selected)
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    return selected


def _worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    threads = max(1, int(payload["threads"]))
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = str(threads)

    log_path = Path(payload["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        with log_path.open("w") as log_handle:
            with contextlib.redirect_stdout(log_handle), contextlib.redirect_stderr(log_handle):
                from fit_aifeyn import fit_aifeyn

                return fit_aifeyn(
                    payload["data_path"],
                    payload["output_path"],
                    epochs=payload["epochs"],
                    epochs_min=payload["epochs_min"],
                    epochs_awful_check=payload["epochs_awful_check"],
                    awful_threshold=payload["awful_threshold"],
                    ndata_train=payload["ndata_train"],
                    ndata_val=payload["ndata_val"],
                    batch_size=payload["batch_size"],
                    num_segments=payload["num_segments"],
                    model_scale=payload["model_scale"],
                    seed=payload["seed"],
                    split_policy=payload["split_policy"],
                    device_name=payload["device"],
                    lm_strategy=payload["lm_strategy"],
                    chisq_tol=payload["chisq_tol"],
                    iter_info=payload["iter_info"],
                    val_patience=payload["val_patience"],
                    canonical_init=payload["canonical_init"],
                    evidence=payload["evidence"],
                    evidence_decay_start=payload["evidence_decay_start"],
                    evidence_decay_end=payload["evidence_decay_end"],
                    loss_target_stop=payload["loss_target_stop"],
                    fit_link_mode=payload["fit_link_mode"],
                    dynamic_range_threshold=payload["dynamic_range_threshold"],
                    asinh_loss_concentration_fraction=payload[
                        "asinh_loss_concentration_fraction"
                    ],
                    asinh_loss_concentration_threshold=payload[
                        "asinh_loss_concentration_threshold"
                    ],
                    asinh_probe_epochs=payload["asinh_probe_epochs"],
                    time_max=payload["time_max"],
                    threads=threads,
                    force=payload["force"],
                    verbose=True,
                    training_source_identity=payload["training_source_identity"],
                )
    except Exception as exc:
        with log_path.open("a") as log_handle:
            traceback.print_exc(file=log_handle)
        return {
            "equation": Path(payload["data_path"]).stem.removesuffix("_data"),
            "data_path": str(payload["data_path"]),
            "checkpoint_path": str(payload["output_path"]),
            "success": False,
            "skipped": False,
            "error": str(exc),
            "walltime_seconds": time.monotonic() - start,
            "training_source_identity": payload["training_source_identity"],
        }


def _print_result(done: int, total: int, result: Dict[str, Any]) -> None:
    equation = result.get("equation", "<unknown>")
    if result.get("success") and result.get("skipped"):
        print(f"[{done}/{total}] ✓ {equation} skipped (checkpoint exists)")
    elif result.get("success"):
        loss = result.get("best_val_loss")
        loss_text = f" | best val {loss:.6e}" if isinstance(loss, (int, float)) else ""
        best_epoch = result.get("best_epoch")
        best_epoch_text = (
            f" at epoch {best_epoch}" if isinstance(best_epoch, int) else ""
        )
        final_epoch = result.get("final_epoch")
        halt_reason = result.get("halt_reason")
        halt_reason_text = f" ({halt_reason})" if isinstance(halt_reason, str) else ""
        final_epoch_text = (
            f" | stopped at epoch {final_epoch}{halt_reason_text}"
            if isinstance(final_epoch, int)
            else ""
        )
        link = result.get("fit_y_link") or "identity"
        print(
            f"[{done}/{total}] ✓ {equation}{loss_text}{best_epoch_text}"
            f"{final_epoch_text} | link {link}"
        )
    else:
        print(f"[{done}/{total}] ✗ {equation}: {result.get('error')}")


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit dual-layer NestyNet models over the AI Feynman suite."
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        dest="data_dir",
        type=Path,
        default=Path(os.environ.get("DATA_DIR", DEFAULT_DATA_DIR)),
    )
    parser.add_argument("--pattern", default="pb*_data.csv")
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=Path,
        default=Path(os.environ.get("RESULTS_DIR", DEFAULT_OUTPUT_DIR)),
    )
    parser.add_argument("--jobs", type=int, default=_env_int("JOBS", 1))
    parser.add_argument("--threads-per-fit", type=int, default=_env_int("THREADS_PER_JOB", 1))
    parser.add_argument("--start-id", type=int, default=_env_int("START_ID", 0))
    parser.add_argument("--end-id", type=int, default=_env_int("END_ID", 119))
    parser.add_argument(
        "--only",
        default=os.environ.get("IDS", None),
        help="Comma/space-separated IDs or full equation stems.",
    )
    parser.add_argument("--skip-ids", default=os.environ.get("SKIP_IDS", ""))
    parser.add_argument(
        "--problems-ignore",
        type=Path,
        default=Path(os.environ["PROBLEMS_IGNORE"]) if os.environ.get("PROBLEMS_IGNORE") else None,
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=_env_int("EPOCHS", 10000))
    parser.add_argument("--epochs-min", type=int, default=_env_int("EPOCHS_MIN", 1000))
    parser.add_argument(
        "--epochs-awful-check",
        type=int,
        default=_env_int("EPOCHS_AWFUL_CHECK", 300),
    )
    parser.add_argument(
        "--awful-threshold",
        type=float,
        default=_env_float("AWFUL_THRESHOLD", 10.0),
    )
    parser.add_argument(
        "--ndata-train",
        "--ndata_train",
        dest="ndata_train",
        type=int,
        default=_env_int("NDATA_TRAIN", DEFAULT_NDATA_TRAIN),
    )
    parser.add_argument(
        "--ndata-val",
        "--ndata_val",
        dest="ndata_val",
        type=int,
        default=_env_int("NDATA_VAL", DEFAULT_NDATA_VAL),
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=_env_int("BATCH_SIZE", 5000),
    )
    parser.add_argument(
        "--num-segments",
        "--num_segments",
        dest="num_segments",
        type=int,
        default=_env_int("NUM_SEGMENTS", DEFAULT_NUM_SEGMENTS),
    )
    parser.add_argument("--model-scale", type=float, default=_env_float("MODEL_SCALE", 0.1))
    parser.add_argument("--seed", type=int, default=_env_int("SEED", 1234))
    parser.add_argument(
        "--split-policy",
        choices=("random", "contiguous"),
        default=os.environ.get("SPLIT_POLICY", DEFAULT_SPLIT_POLICY),
        help="Train/validation split policy (default: contiguous, matching Stage A).",
    )
    parser.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    parser.add_argument("--lm-strategy", default=os.environ.get("LM_STRATEGY", "direct_solve"))
    parser.add_argument(
        "--chisq-tol",
        type=float,
        default=_env_float("CHISQ_TOL", DEFAULT_DERIVATIVE_CHISQ_TOL),
        help="Absolute LM improvement tolerance (default: 1e-14 for derivative references).",
    )
    parser.add_argument("--iter-info", type=int, default=_env_int("ITER_INFO", 10))
    parser.add_argument(
        "--val-patience",
        type=int,
        default=_env_int("VAL_PATIENCE", 1000),
        help="Stop a fit after this many steps without validation improvement; 0 disables.",
    )
    parser.add_argument(
        "--canonical-init",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("CANONICAL_INIT", True),
        help="Use the canonical pure-NN initialization used by Stage A.",
    )
    parser.add_argument(
        "--evidence",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("EVIDENCE", False),
        help="Use the archived Stage-A segment-prior LM guidance.",
    )
    parser.add_argument(
        "--evidence-decay-start",
        type=int,
        default=_env_int("EVIDENCE_DECAY_START", 800),
    )
    parser.add_argument(
        "--evidence-decay-end",
        type=int,
        default=_env_int("EVIDENCE_DECAY_END", 900),
    )
    parser.add_argument(
        "--loss-target-stop",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("LOSS_TARGET_STOP", False),
        help=(
            "Stop after the Stage-A normalized training-loss target is reached "
            "(default: disabled for derivative-reference fits)."
        ),
    )
    parser.add_argument(
        "--fit-link",
        choices=("auto", "identity", "asinh"),
        default=os.environ.get("FIT_LINK", "auto"),
        help="Fit-only output-link policy (default: auto Stage-A decision).",
    )
    parser.add_argument(
        "--dynamic-range-threshold",
        type=float,
        default=_env_float("DYNAMIC_RANGE_THRESHOLD", 4.0),
        help="Legacy max/min span threshold retained as a checkpoint diagnostic.",
    )
    parser.add_argument(
        "--asinh-loss-concentration-fraction",
        type=float,
        default=_env_float(
            "ASINH_LOSS_CONCENTRATION_FRACTION",
            DEFAULT_ASINH_LOSS_CONCENTRATION_FRACTION,
        ),
        help="Largest training-target fraction used to measure identity-MSE concentration.",
    )
    parser.add_argument(
        "--asinh-loss-concentration-threshold",
        type=float,
        default=_env_float(
            "ASINH_LOSS_CONCENTRATION_THRESHOLD",
            DEFAULT_ASINH_LOSS_CONCENTRATION_THRESHOLD,
        ),
        help="Minimum squared-y energy share required to probe asinh in auto mode.",
    )
    parser.add_argument(
        "--asinh-probe-epochs",
        type=int,
        default=_env_int("ASINH_PROBE_EPOCHS", DEFAULT_ASINH_PROBE_EPOCHS),
        help="Stop an auto-asinh branch here unless it already beats identity in asinh space.",
    )
    parser.add_argument("--time-max", type=float, default=_env_float("TIME_MAX", None))
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--force", action="store_true", default=_env_bool("FORCE", False))
    parser.add_argument(
        "--allow-failures", action="store_true", default=_env_bool("ALLOW_FAILURES", False)
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}", file=sys.stderr)
        return 2
    if args.jobs <= 0 or args.threads_per_fit <= 0:
        print("--jobs and --threads-per-fit must be positive", file=sys.stderr)
        return 2
    if args.val_patience < 0:
        print("--val-patience must be non-negative", file=sys.stderr)
        return 2
    if not 0.0 < float(args.asinh_loss_concentration_fraction) <= 1.0:
        print("--asinh-loss-concentration-fraction must be in (0, 1]", file=sys.stderr)
        return 2
    if not 0.0 <= float(args.asinh_loss_concentration_threshold) <= 1.0:
        print("--asinh-loss-concentration-threshold must be in [0, 1]", file=sys.stderr)
        return 2
    if int(args.asinh_probe_epochs) < 0:
        print("--asinh-probe-epochs must be non-negative", file=sys.stderr)
        return 2
    if args.start_id > args.end_id:
        print("--start-id cannot exceed --end-id", file=sys.stderr)
        return 2

    skip_ids = set()
    for token in _tokens(args.skip_ids):
        problem_id = _problem_id(token)
        if problem_id is None and token.isdigit():
            problem_id = int(token)
        if problem_id is None:
            print(f"Invalid --skip-ids entry: {token}", file=sys.stderr)
            return 2
        skip_ids.add(problem_id)
    try:
        skip_ids.update(_ignored_ids(args.problems_ignore))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        files = select_data_files(
            data_dir,
            pattern=args.pattern,
            start_id=int(args.start_id),
            end_id=int(args.end_id),
            only=_tokens(args.only),
            skip_ids=skip_ids,
            limit=args.limit,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not files:
        print("No AI Feynman data files matched the requested selection.", file=sys.stderr)
        return 1

    print(
        f"Selected {len(files)} equation(s); jobs={args.jobs}, threads/fit={args.threads_per_fit}"
    )
    training_source_identity = build_training_source_identity(PROJECT_ROOT)
    print(
        "Paper I training-source identity: "
        f"{training_source_identity['sha256']} "
        f"({training_source_identity['file_count']} files)"
    )
    print(
        f"Fit: {args.ndata_train} train + {args.ndata_val} validation points, "
        f"batch={args.batch_size}, segments={args.num_segments}, epochs={args.epochs}, "
        f"validation patience={args.val_patience}, chisq-tol={args.chisq_tol:.1e}, "
        f"loss-target-stop={args.loss_target_stop}, fit-link={args.fit_link}, "
        "asinh-gate="
        f"top-{100.0 * args.asinh_loss_concentration_fraction:.3g}%/"
        f"{100.0 * args.asinh_loss_concentration_threshold:.3g}%, "
        f"probe={args.asinh_probe_epochs}"
    )
    print(
        f"Stage-A reference policy: split={args.split_policy}, seed={args.seed}, "
        f"canonical-init={args.canonical_init}, evidence={args.evidence}, "
        f"prior-decay={args.evidence_decay_start}->{args.evidence_decay_end}"
    )
    print(f"Output: {output_dir}")
    if args.dry_run:
        for path in files:
            print(path.name)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    payloads: List[Dict[str, Any]] = []
    for path in files:
        payloads.append(
            {
                "data_path": str(path.resolve()),
                "output_path": str((output_dir / f"{path.stem}.pth").resolve()),
                "log_path": str((logs_dir / f"{path.stem}.log").resolve()),
                "epochs": int(args.epochs),
                "epochs_min": int(args.epochs_min),
                "epochs_awful_check": int(args.epochs_awful_check),
                "awful_threshold": float(args.awful_threshold),
                "ndata_train": int(args.ndata_train),
                "ndata_val": int(args.ndata_val),
                "batch_size": int(args.batch_size),
                "num_segments": int(args.num_segments),
                "model_scale": float(args.model_scale),
                "seed": int(args.seed),
                "split_policy": str(args.split_policy),
                "device": str(args.device),
                "lm_strategy": str(args.lm_strategy),
                "chisq_tol": float(args.chisq_tol),
                "iter_info": int(args.iter_info),
                "val_patience": int(args.val_patience),
                "canonical_init": bool(args.canonical_init),
                "evidence": bool(args.evidence),
                "evidence_decay_start": int(args.evidence_decay_start),
                "evidence_decay_end": int(args.evidence_decay_end),
                "loss_target_stop": bool(args.loss_target_stop),
                "fit_link_mode": str(args.fit_link),
                "dynamic_range_threshold": float(args.dynamic_range_threshold),
                "asinh_loss_concentration_fraction": float(
                    args.asinh_loss_concentration_fraction
                ),
                "asinh_loss_concentration_threshold": float(
                    args.asinh_loss_concentration_threshold
                ),
                "asinh_probe_epochs": int(args.asinh_probe_epochs),
                "time_max": args.time_max,
                "threads": int(args.threads_per_fit),
                "force": bool(args.force),
                "training_source_identity": training_source_identity,
            }
        )

    start = time.monotonic()
    ordered_results: List[Optional[Dict[str, Any]]] = [None] * len(payloads)
    if int(args.jobs) == 1:
        for index, payload in enumerate(payloads):
            result = _worker(payload)
            ordered_results[index] = result
            _print_result(index + 1, len(payloads), result)
    else:
        with ProcessPoolExecutor(max_workers=int(args.jobs)) as executor:
            future_to_index = {
                executor.submit(_worker, payload): index for index, payload in enumerate(payloads)
            }
            for done, future in enumerate(as_completed(future_to_index), 1):
                index = future_to_index[future]
                try:
                    result = future.result()
                except Exception as exc:
                    payload = payloads[index]
                    result = {
                        "equation": Path(payload["data_path"]).stem.removesuffix("_data"),
                        "data_path": payload["data_path"],
                        "checkpoint_path": payload["output_path"],
                        "success": False,
                        "skipped": False,
                        "error": str(exc),
                        "training_source_identity": training_source_identity,
                    }
                ordered_results[index] = result
                _print_result(done, len(payloads), result)

    results = [result for result in ordered_results if result is not None]
    elapsed = time.monotonic() - start
    succeeded = sum(bool(result.get("success")) for result in results)
    skipped = sum(bool(result.get("skipped")) for result in results)
    failed = len(results) - succeeded
    completion_training_source_identity = build_training_source_identity(PROJECT_ROOT)
    training_source_identity_verified = (
        completion_training_source_identity == training_source_identity
    )
    summary = {
        "format_version": 2,
        "total_equations": len(results),
        "successful": succeeded,
        "failed": failed,
        "skipped": skipped,
        "suite_walltime_seconds": elapsed,
        "training_source_identity": training_source_identity,
        "training_source_identity_verified_at_completion": (
            training_source_identity_verified
        ),
        "configuration": {
            "jobs": int(args.jobs),
            "threads_per_fit": int(args.threads_per_fit),
            "epochs": int(args.epochs),
            "epochs_min": int(args.epochs_min),
            "epochs_awful_check": int(args.epochs_awful_check),
            "awful_threshold": float(args.awful_threshold),
            "val_patience": int(args.val_patience),
            "ndata_train": int(args.ndata_train),
            "ndata_val": int(args.ndata_val),
            "batch_size": int(args.batch_size),
            "num_segments": int(args.num_segments),
            "model_scale": float(args.model_scale),
            "seed": int(args.seed),
            "split_policy": str(args.split_policy),
            "canonical_init": bool(args.canonical_init),
            "evidence": bool(args.evidence),
            "evidence_decay_start": int(args.evidence_decay_start),
            "evidence_decay_end": int(args.evidence_decay_end),
            "loss_target_stop": bool(args.loss_target_stop),
            "device": str(args.device),
            "lm_strategy": str(args.lm_strategy),
            "chisq_tol": float(args.chisq_tol),
            "fit_link_mode": str(args.fit_link),
            "dynamic_range_threshold": float(args.dynamic_range_threshold),
            "asinh_loss_concentration_fraction": float(
                args.asinh_loss_concentration_fraction
            ),
            "asinh_loss_concentration_threshold": float(
                args.asinh_loss_concentration_threshold
            ),
            "asinh_probe_epochs": int(args.asinh_probe_epochs),
        },
        "results": results,
    }
    summary_path = (
        args.summary.resolve()
        if args.summary is not None
        else output_dir / "aifeyn_suite_summary.json"
    )
    _write_json_atomic(summary_path, summary)
    print(
        f"Completed: {succeeded}/{len(results)} successful "
        f"({skipped} skipped), {failed} failed in {elapsed / 60.0:.2f} min"
    )
    print(f"Summary: {summary_path}")
    if not training_source_identity_verified:
        print(
            "Executable Paper I training source changed while the suite was running; "
            "the resulting suite is not releasable.",
            file=sys.stderr,
        )
        return 2
    if failed and not args.allow_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
