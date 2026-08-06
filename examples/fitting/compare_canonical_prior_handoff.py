# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Compare canonical fits with and without an evidence-to-plain handoff.

This script evaluates three canonicalized runs with the same underlying model:

1. canonical init, no priors
2. canonical init, priors on throughout
3. canonical init, priors on until a chosen handoff iteration, then continued
   with a fresh no-prior optimizer starting from the live parameter vector

The comparison metric is the validation data mean loss returned by
``latest_loss_metrics()['val_data_mean_loss']`` so evidence runs remain directly
comparable to plain runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


import nestynet
from examples.fitting import fit_canonical_priors, fit_dual_canonical_priors
from nestynet.default_setup import initialize_environment


@dataclass(frozen=True)
class ArchSpec:
    name: str
    module: Any
    default_segments: int


ARCH_SPECS: dict[str, ArchSpec] = {
    "single": ArchSpec("single", fit_canonical_priors, 20),
    "dual": ArchSpec("dual", fit_dual_canonical_priors, 16),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture",
        choices=sorted(ARCH_SPECS),
        default="dual",
        help="Model family to test.",
    )
    parser.add_argument(
        "--filepath",
        type=str,
        default=None,
        help="Dataset CSV path. Defaults to the chosen example module's default filepath.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=1000,
        help="Maximum LM iteration index to run through.",
    )
    parser.add_argument(
        "--switch-iters",
        nargs="+",
        type=int,
        default=[300],
        help="Iteration indices at which to hand off from evidence mode to plain canonical mode.",
    )
    parser.add_argument(
        "--skip-handoff",
        action="store_true",
        help="Skip the hard handoff arms and only run the plain/prior/optional decay comparisons.",
    )
    parser.add_argument(
        "--num-segments",
        type=int,
        default=None,
        help="Override the architecture's default segment count.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed reset before every arm.",
    )
    parser.add_argument(
        "--inherit-lambda",
        action="store_true",
        help="Carry the current LM lambda across the handoff instead of resetting to lam0.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional JSON path for the full structured results.",
    )
    parser.add_argument(
        "--decay-start",
        type=int,
        default=None,
        help="Optional iteration at which to begin smoothly decaying the prior multiplier.",
    )
    parser.add_argument(
        "--decay-end",
        type=int,
        default=None,
        help="Optional iteration at which the prior multiplier reaches zero.",
    )
    parser.add_argument(
        "--decay-shape",
        choices=("cosine", "smoothstep", "linear"),
        default="cosine",
        help="Shape of the optional global prior decay schedule.",
    )
    return parser.parse_args()


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _make_cfg(spec: ArchSpec, max_iters: int) -> nestynet.optimizer.LMConfig:
    if spec.name == "single":
        return nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            spla_enable=False,
            max_iter=int(max_iters),
        )
    if spec.name == "dual":
        return nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            chisq_tol=1e-10,
            max_iter=int(max_iters),
        )
    raise ValueError(f"Unknown architecture: {spec.name}")


def _make_evidence_cfg(spec: ArchSpec, enabled: bool) -> nestynet.optimizer.EvidenceConfig:
    cfg = spec.module._make_prior_only_evidence_config()
    cfg.enabled = bool(enabled)
    return cfg


def _build_optimizer(
    spec: ArchSpec,
    *,
    filepath: str,
    max_iters: int,
    num_segments: int,
    prior_enabled: bool,
    run_canonical_init: bool = True,
    initial_flat_params=None,
    initial_lambda=None,
):
    return spec.module.setup(
        cfg=_make_cfg(spec, max_iters),
        filepath=str(filepath),
        evidence_cfg=_make_evidence_cfg(spec, prior_enabled),
        num_segments_override=int(num_segments),
        run_canonical_init=bool(run_canonical_init),
        initial_flat_params=initial_flat_params,
        initial_lambda=initial_lambda,
    )


def _iter_metrics(opt) -> dict[str, Any]:
    metrics = opt.latest_loss_metrics()
    return {
        "val_data_mean_loss": _safe_float(metrics.get("val_data_mean_loss")),
        "val_data_sum_loss": _safe_float(metrics.get("val_data_sum_loss")),
        "train_data_mean_loss": _safe_float(metrics.get("train_data_mean_loss")),
        "objective_is_augmented": bool(metrics.get("objective_is_augmented", False)),
    }


def _run_optimizer(opt, *, iter_start: int, iter_end: int, before_step=None) -> dict[str, Any]:
    best_val = None
    best_iter = None
    best_metrics = None
    last_metrics = None
    final_iter = iter_start - 1

    for it in range(int(iter_start), int(iter_end) + 1):
        if before_step is not None:
            before_step(opt, int(it))
        opt.step()
        metrics = _iter_metrics(opt)
        last_metrics = metrics
        final_iter = int(it)
        val_data_mean = metrics["val_data_mean_loss"]
        if val_data_mean is not None and (best_val is None or val_data_mean < best_val):
            best_val = float(val_data_mean)
            best_iter = int(it)
            best_metrics = dict(metrics)
        if bool(opt.state.get("halt", False)):
            break

    return {
        "best_val_data_mean_loss": best_val,
        "best_iter": best_iter,
        "best_metrics": best_metrics,
        "final_iter": int(final_iter),
        "final_metrics": last_metrics,
        "halted": bool(opt.state.get("halt", False)),
        "lambda_final": _safe_float(opt.state.get("lam")),
        "accepted_steps": int(opt.state.get("naccept", opt.state.get("iaccept", 0)) or 0),
    }


def _decay_multiplier(it: int, *, start: int, end: int, shape: str) -> float:
    it_i = int(it)
    start_i = int(start)
    end_i = int(end)
    if end_i < start_i:
        raise ValueError("decay end must be >= decay start")
    if it_i <= start_i:
        return 1.0
    if it_i >= end_i:
        return 0.0
    width = max(1, end_i - start_i)
    t = float(it_i - start_i) / float(width)
    t = min(max(t, 0.0), 1.0)
    shape_l = str(shape).strip().lower()
    if shape_l == "linear":
        return 1.0 - t
    if shape_l == "smoothstep":
        s = t * t * (3.0 - 2.0 * t)
        return 1.0 - s
    if shape_l == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * t))
    raise ValueError(f"Unknown decay shape: {shape!r}")


def _run_plain_arm(spec: ArchSpec, *, filepath: str, max_iters: int, num_segments: int, seed: int) -> dict[str, Any]:
    initialize_environment(seed=int(seed))
    opt = _build_optimizer(
        spec,
        filepath=filepath,
        max_iters=max_iters,
        num_segments=num_segments,
        prior_enabled=False,
    )
    t0 = time.perf_counter()
    stats = _run_optimizer(opt, iter_start=0, iter_end=max_iters)
    elapsed = time.perf_counter() - t0
    return {
        "method": "canonical_plain",
        "runtime_sec": float(elapsed),
        **stats,
    }


def _run_prior_arm(spec: ArchSpec, *, filepath: str, max_iters: int, num_segments: int, seed: int) -> dict[str, Any]:
    initialize_environment(seed=int(seed))
    opt = _build_optimizer(
        spec,
        filepath=filepath,
        max_iters=max_iters,
        num_segments=num_segments,
        prior_enabled=True,
    )
    t0 = time.perf_counter()
    stats = _run_optimizer(opt, iter_start=0, iter_end=max_iters)
    elapsed = time.perf_counter() - t0
    return {
        "method": "canonical_prior",
        "runtime_sec": float(elapsed),
        **stats,
    }


def _run_prior_decay_arm(
    spec: ArchSpec,
    *,
    filepath: str,
    max_iters: int,
    num_segments: int,
    seed: int,
    decay_start: int,
    decay_end: int,
    decay_shape: str,
) -> dict[str, Any]:
    initialize_environment(seed=int(seed))
    opt = _build_optimizer(
        spec,
        filepath=filepath,
        max_iters=max_iters,
        num_segments=num_segments,
        prior_enabled=True,
    )
    ctrl = getattr(opt, "evidence_controller", None)
    if ctrl is None or not hasattr(ctrl, "set_global_prior_alpha_scale"):
        raise RuntimeError("prior decay arm requires an evidence-enabled optimizer with global prior scaling support")

    def before_step(_opt, it: int) -> None:
        scale = _decay_multiplier(it, start=decay_start, end=decay_end, shape=decay_shape)
        ctrl.set_global_prior_alpha_scale(scale, sync=False)

    t0 = time.perf_counter()
    stats = _run_optimizer(opt, iter_start=0, iter_end=max_iters, before_step=before_step)
    elapsed = time.perf_counter() - t0
    return {
        "method": f"canonical_prior_decay@{int(decay_start)}:{int(decay_end)}[{str(decay_shape)}]",
        "decay_start": int(decay_start),
        "decay_end": int(decay_end),
        "decay_shape": str(decay_shape),
        "runtime_sec": float(elapsed),
        **stats,
    }


def _run_handoff_arm(
    spec: ArchSpec,
    *,
    filepath: str,
    max_iters: int,
    num_segments: int,
    seed: int,
    switch_iter: int,
    inherit_lambda: bool,
) -> dict[str, Any]:
    initialize_environment(seed=int(seed))
    prior_opt = _build_optimizer(
        spec,
        filepath=filepath,
        max_iters=max_iters,
        num_segments=num_segments,
        prior_enabled=True,
    )

    t0 = time.perf_counter()
    phase1 = _run_optimizer(prior_opt, iter_start=0, iter_end=int(switch_iter))
    handoff_iter = int(phase1["final_iter"])
    handoff_flat = prior_opt._flat_params().detach().clone()
    handoff_lambda = prior_opt.state.get("lam", None) if inherit_lambda else None

    if handoff_iter >= int(max_iters):
        elapsed = time.perf_counter() - t0
        return {
            "method": f"canonical_prior_then_plain@{int(switch_iter)}",
            "requested_switch_iter": int(switch_iter),
            "actual_switch_iter": int(handoff_iter),
            "runtime_sec": float(elapsed),
            "phase1": phase1,
            "phase2": None,
            **phase1,
        }

    plain_opt = _build_optimizer(
        spec,
        filepath=filepath,
        max_iters=max_iters,
        num_segments=num_segments,
        prior_enabled=False,
        run_canonical_init=False,
        initial_flat_params=handoff_flat,
        initial_lambda=handoff_lambda,
    )
    phase2 = _run_optimizer(plain_opt, iter_start=handoff_iter + 1, iter_end=max_iters)
    elapsed = time.perf_counter() - t0

    best_val = phase1["best_val_data_mean_loss"]
    best_iter = phase1["best_iter"]
    best_metrics = phase1["best_metrics"]
    phase2_best = phase2["best_val_data_mean_loss"]
    if phase2_best is not None and (best_val is None or phase2_best < best_val):
        best_val = float(phase2_best)
        best_iter = int(phase2["best_iter"])
        best_metrics = phase2["best_metrics"]

    return {
        "method": f"canonical_prior_then_plain@{int(switch_iter)}",
        "requested_switch_iter": int(switch_iter),
        "actual_switch_iter": int(handoff_iter),
        "runtime_sec": float(elapsed),
        "phase1": phase1,
        "phase2": phase2,
        "best_val_data_mean_loss": best_val,
        "best_iter": best_iter,
        "best_metrics": best_metrics,
        "final_iter": int(phase2["final_iter"]),
        "final_metrics": phase2["final_metrics"],
        "halted": bool(phase2["halted"]),
        "lambda_final": phase2["lambda_final"],
        "accepted_steps": int((phase1.get("accepted_steps") or 0) + (phase2.get("accepted_steps") or 0)),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _print_table(rows: list[dict[str, Any]]) -> None:
    headers = [
        "method",
        "switch",
        "best_val_data_mean",
        "best_iter",
        "final_val_data_mean",
        "final_iter",
        "runtime_sec",
    ]
    table_rows = []
    for row in rows:
        final_metrics = row.get("final_metrics") or {}
        table_rows.append(
            [
                str(row.get("method", "")),
                "" if "requested_switch_iter" not in row else str(row.get("requested_switch_iter")),
                _fmt(row.get("best_val_data_mean_loss")),
                _fmt(row.get("best_iter")),
                _fmt(final_metrics.get("val_data_mean_loss")),
                _fmt(row.get("final_iter")),
                _fmt(row.get("runtime_sec")),
            ]
        )

    widths = [len(h) for h in headers]
    for cells in table_rows:
        for idx, cell in enumerate(cells):
            widths[idx] = max(widths[idx], len(cell))

    def render(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(cells))

    print(render(headers))
    print("-+-".join("-" * w for w in widths))
    for cells in table_rows:
        print(render(cells))


def main() -> int:
    args = parse_args()
    spec = ARCH_SPECS[str(args.architecture)]
    filepath = str(args.filepath or spec.module.default_filepath)
    num_segments = int(spec.default_segments if args.num_segments is None else args.num_segments)
    switch_iters = sorted({int(v) for v in args.switch_iters})
    if (not bool(args.skip_handoff)) and any(v < 0 or v > int(args.max_iters) for v in switch_iters):
        raise ValueError("--switch-iters must lie in [0, max-iters]")

    print(f"[config] architecture={spec.name} filepath={filepath} num_segments={num_segments} max_iters={int(args.max_iters)}")
    print(
        f"[config] switch_iters={switch_iters} seed={int(args.seed)} "
        f"inherit_lambda={bool(args.inherit_lambda)} skip_handoff={bool(args.skip_handoff)}"
    )
    if args.decay_start is not None or args.decay_end is not None:
        if args.decay_start is None or args.decay_end is None:
            raise ValueError("Both --decay-start and --decay-end must be provided together")
        if int(args.decay_start) < 0 or int(args.decay_end) < int(args.decay_start) or int(args.decay_end) > int(args.max_iters):
            raise ValueError("Require 0 <= decay-start <= decay-end <= max-iters")
        print(
            f"[config] decay_window=({int(args.decay_start)}, {int(args.decay_end)}) "
            f"shape={str(args.decay_shape)}"
        )

    rows: list[dict[str, Any]] = []

    print("[run] canonical_plain")
    rows.append(
        _run_plain_arm(
            spec,
            filepath=filepath,
            max_iters=int(args.max_iters),
            num_segments=num_segments,
            seed=int(args.seed),
        )
    )

    print("[run] canonical_prior")
    rows.append(
        _run_prior_arm(
            spec,
            filepath=filepath,
            max_iters=int(args.max_iters),
            num_segments=num_segments,
            seed=int(args.seed),
        )
    )

    if args.decay_start is not None and args.decay_end is not None:
        print(f"[run] canonical_prior_decay@{int(args.decay_start)}:{int(args.decay_end)}[{str(args.decay_shape)}]")
        rows.append(
            _run_prior_decay_arm(
                spec,
                filepath=filepath,
                max_iters=int(args.max_iters),
                num_segments=num_segments,
                seed=int(args.seed),
                decay_start=int(args.decay_start),
                decay_end=int(args.decay_end),
                decay_shape=str(args.decay_shape),
            )
        )

    if not bool(args.skip_handoff):
        for switch_iter in switch_iters:
            print(f"[run] canonical_prior_then_plain@{int(switch_iter)}")
            rows.append(
                _run_handoff_arm(
                    spec,
                    filepath=filepath,
                    max_iters=int(args.max_iters),
                    num_segments=num_segments,
                    seed=int(args.seed),
                    switch_iter=int(switch_iter),
                    inherit_lambda=bool(args.inherit_lambda),
                )
            )

    _print_table(rows)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "architecture": spec.name,
            "filepath": filepath,
            "num_segments": num_segments,
            "max_iters": int(args.max_iters),
            "seed": int(args.seed),
            "inherit_lambda": bool(args.inherit_lambda),
            "rows": rows,
        }
        args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(f"[wrote] {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
