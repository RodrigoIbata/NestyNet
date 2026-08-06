# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Ablation study for baseline vs canonical priors vs block-damped canonical priors.

This script compares three arms on the existing CSV-driven fitting examples:

1. `baseline`
   The original fit script (`fit_simple.py` or `fit_dual.py`).
2. `canonical_prior`
   The canonical-reference prior script with evidence enabled and block damping
   explicitly disabled.
3. `canonical_prior_block_damping`
   The same canonical-reference prior script with evidence-coupled block
   damping enabled.

The primary comparison metric is the validation data mean loss, because the
CSV-driven examples do not provide a clean held-out target analogous to the
synthetic comparison scripts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from examples.fitting import (
    fit_canonical_priors,
    fit_dual,
    fit_dual_canonical_priors,
    fit_simple,
)
from nestynet.default_setup import initialize_environment


@dataclass(frozen=True)
class ProblemSpec:
    name: str
    baseline_module: Any
    canonical_module: Any


PROBLEMS: dict[str, ProblemSpec] = {
    "simple": ProblemSpec(
        name="simple",
        baseline_module=fit_simple,
        canonical_module=fit_canonical_priors,
    ),
    "dual": ProblemSpec(
        name="dual",
        baseline_module=fit_dual,
        canonical_module=fit_dual_canonical_priors,
    ),
}

METHODS = (
    "baseline",
    "canonical_prior",
    "canonical_prior_block_damping",
)

PAIRED_COMPARISONS = (
    ("baseline", "canonical_prior"),
    ("canonical_prior", "canonical_prior_block_damping"),
    ("baseline", "canonical_prior_block_damping"),
)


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


def _summary_stats(values: list[float], prefix: str) -> dict[str, float]:
    if not values:
        return {}
    if len(values) == 1:
        std = 0.0
    else:
        std = float(statistics.pstdev(values))
    return {
        f"mean_{prefix}": float(statistics.fmean(values)),
        f"median_{prefix}": float(statistics.median(values)),
        f"std_{prefix}": std,
        f"min_{prefix}": float(min(values)),
        f"max_{prefix}": float(max(values)),
    }


def _problem_filepath(args, problem: str) -> str | None:
    return getattr(args, f"{problem}_filepath")


def _problem_num_segments(args, problem: str, spec: ProblemSpec) -> int:
    override = getattr(args, f"{problem}_num_segments")
    if override is not None:
        return int(override)
    return int(spec.baseline_module.num_segments)


def _configure_module(mod, *, filepath: str | None, batch_size: int | None, n_train: int | None, n_val: int | None, num_segments: int, model_scale: float | None) -> None:
    if filepath is not None:
        mod.default_filepath = str(filepath)
    if batch_size is not None:
        mod.batch_size = int(batch_size)
    if n_train is not None:
        mod.ndata_select = int(n_train)
    if n_val is not None:
        mod.ndata_select_val = int(n_val)
    mod.num_segments = int(num_segments)
    if model_scale is not None:
        mod.Gmodel_scale = float(model_scale)
    if hasattr(mod, "block_size_target"):
        mod.block_size_target = None


def _make_block_damping_kwargs(args, *, enable: bool) -> dict[str, Any]:
    if not enable:
        return {"block_damping_enable": False}
    return {
        "block_damping_enable": True,
        "block_damping_alpha_weight": float(args.block_damping_alpha_weight),
        "block_damping_gamma_weight": float(args.block_damping_gamma_weight),
        "block_damping_prior_quad_weight": float(args.block_damping_prior_quad_weight),
        "block_damping_prior_quad_mode": str(args.block_damping_prior_quad_mode),
        "block_damping_overlap_weight": float(args.block_damping_overlap_weight),
        "block_damping_alpha_ref": float(args.block_damping_alpha_ref),
        "block_damping_min": float(args.block_damping_min),
        "block_damping_max": float(args.block_damping_max),
        "block_damping_ema": float(args.block_damping_ema),
        "block_damping_scatter": str(args.block_damping_scatter),
    }


def _make_observability_kwargs(args, *, run_tag: str) -> dict[str, Any]:
    if not bool(getattr(args, "observability", False)):
        return {}
    kwargs: dict[str, Any] = {
        "observability_enable": True,
        "observability_every": int(args.observability_every),
        "observability_history_max": int(args.observability_history_max),
    }
    jsonl_dir = getattr(args, "observability_jsonl_dir", None)
    if jsonl_dir:
        os.makedirs(jsonl_dir, exist_ok=True)
        kwargs["observability_jsonl"] = os.path.join(str(jsonl_dir), f"{run_tag}.jsonl")
    return kwargs


def _make_cfg(problem: str, *, args, max_iter: int, log_file: str, block_damping_enable: bool | None = None):
    kwargs: dict[str, Any] = {
        "LM_strategy": "direct_solve",
        "log_file": str(log_file),
        "max_iter": int(max_iter),
    }
    if problem == "simple":
        kwargs["spla_enable"] = False
    elif problem == "dual":
        kwargs["iter_info"] = 10
        kwargs["chisq_tol"] = 1.0e-10
    else:
        raise ValueError(f"Unknown problem={problem!r}")

    if block_damping_enable is not None:
        kwargs.update(_make_block_damping_kwargs(args, enable=bool(block_damping_enable)))

    kwargs.update(_make_observability_kwargs(args, run_tag=os.path.splitext(os.path.basename(str(log_file)))[0]))

    return nestynet.optimizer.LMConfig(**kwargs)


def _nres_from_optimizer(opt, *, which: str) -> int | None:
    state_key = "_evidence_train_nres" if which == "train" else "_evidence_val_nres"
    if state_key in opt.state:
        return int(opt.state[state_key])
    modules = opt.base_residual_modules if which == "train" else opt.residual_modules_val
    if not modules:
        return None
    rm = modules[0]
    nres = 0
    for _x, y, _sigma in rm.prepared_batches(opt.device, force_cache=True):
        if y is not None:
            nres += int(y.numel())
    return int(nres)


def _val_mean_from_raw(opt, raw_val, *, val_nres: int | None) -> float | None:
    if raw_val is None:
        return None
    val = _safe_float(raw_val)
    if val is None:
        return None
    ctrl = getattr(opt, "evidence_controller", None)
    if ctrl is None:
        return val
    denom = float(max(1, int(val_nres or 1)))
    return val / denom


def _run_optimizer(opt, max_iter: int, *, target_val_loss: float | None = None) -> dict[str, Any]:
    last_loss = None
    last_val = None
    best_val_mean = None
    best_val_iter = None
    iter_to_target = None
    val_nres = _nres_from_optimizer(opt, which="val")
    steps_run = 0

    for it in range(int(max_iter) + 1):
        last_loss, last_val = opt.step()
        steps_run = it + 1
        val_mean = _val_mean_from_raw(opt, last_val, val_nres=val_nres)
        if val_mean is not None:
            if best_val_mean is None or val_mean < best_val_mean:
                best_val_mean = float(val_mean)
                best_val_iter = int(it)
            if target_val_loss is not None and iter_to_target is None and val_mean <= float(target_val_loss):
                iter_to_target = int(it)
        if opt.state.get("halt", False):
            break

    return {
        "last_loss": last_loss,
        "last_val": last_val,
        "steps_run": int(steps_run),
        "best_val_data_mean_loss": None if best_val_mean is None else float(best_val_mean),
        "best_val_iter": None if best_val_iter is None else int(best_val_iter),
        "iter_to_target_val_loss": None if iter_to_target is None else int(iter_to_target),
    }


def _extract_metrics(
    opt,
    *,
    problem: str,
    method: str,
    seed: int,
    elapsed: float,
    run_stats: dict[str, Any],
    block_damping_enable: bool,
) -> dict[str, Any]:
    ctrl = getattr(opt, "evidence_controller", None)
    last_loss = run_stats["last_loss"]
    last_val = run_stats["last_val"]
    train_nres = _nres_from_optimizer(opt, which="train")
    val_nres = _nres_from_optimizer(opt, which="val")
    obs_last = opt.state.get("observability_last", None)
    obs_solve = obs_last.get("solve", {}) if isinstance(obs_last, dict) else {}
    obs_evidence = obs_last.get("evidence", {}) if isinstance(obs_last, dict) else {}
    obs_predictor = obs_last.get("predictor", {}) if isinstance(obs_last, dict) else {}
    obs_exact = obs_last.get("exact_curvature", {}) if isinstance(obs_last, dict) else {}
    obs_secant = obs_last.get("secant", {}) if isinstance(obs_last, dict) else {}
    if not isinstance(obs_secant, dict):
        obs_secant = {}
    exact_info = opt.state.get("exact_curvature_last_info", {}) or {}

    row: dict[str, Any] = {
        "summary_kind": "trial",
        "problem": str(problem),
        "seed": int(seed),
        "method": str(method),
        "block_damping_enable": bool(block_damping_enable),
        "elapsed_sec": float(elapsed),
        "steps_run": int(run_stats["steps_run"]),
        "final_iter": int(opt.state.get("iter", max(0, int(run_stats["steps_run"]) - 1))),
        "halt": bool(opt.state.get("halt", False)),
        "raw_train_loss": None if last_loss is None else float(last_loss),
        "raw_val_loss": None if last_val is None else float(last_val),
        "train_nres": None if train_nres is None else int(train_nres),
        "val_nres": None if val_nres is None else int(val_nres),
        "best_val_data_mean_loss": run_stats["best_val_data_mean_loss"],
        "best_val_iter": run_stats["best_val_iter"],
        "iter_to_target_val_loss": run_stats["iter_to_target_val_loss"],
        "nacc": int(opt.state.get("naccept", opt.state.get("iaccept", 0)) or 0),
        "nacc_lin": int(opt.state.get("naccept_lin", 0) or 0),
        "skipped_Quad": int(opt.state.get("total_skipped_Quad", opt.state.get("skipped_Quad", 0)) or 0),
        "lambda": float(opt.state.get("lam", float("nan"))),
        "last_rho": _safe_float(opt.state.get("last_rho", None)),
        "linear_refinement": bool(getattr(opt, "linear_refinement", False)),
        "auto_enable_linear_refinement": bool(getattr(opt, "auto_enable_linear_refinement", False)),
        "block_damping_min_last": _safe_float(opt.state.get("block_damping_min_last", None)),
        "block_damping_mean_last": _safe_float(opt.state.get("block_damping_mean_last", None)),
        "block_damping_max_last": _safe_float(opt.state.get("block_damping_max_last", None)),
        "block_damping_active_fraction_last": _safe_float(opt.state.get("block_damping_active_fraction_last", None)),
        "exact_curvature_enabled": bool(getattr(opt, "exact_curvature_enable", False)),
        "exact_curvature_mode": getattr(opt, "exact_curvature_mode", None),
        "exact_curvature_last_reason": opt.state.get("exact_curvature_last_reason", None),
        "exact_curvature_assembled": (None if not isinstance(exact_info, dict) or not exact_info else bool(exact_info.get("used", False))),
        "exact_curvature_provider_hits": (None if not isinstance(exact_info, dict) or not exact_info else int(exact_info.get("provider_hits", 0) or 0)),
        "exact_curvature_local_norm": (None if not isinstance(exact_info, dict) or not exact_info else _safe_float(exact_info.get("local_norm", None))),
        "exact_curvature_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_curvature_correction_rank": int(opt.state.get("local_subspace_exact_correction_rank", 0) or 0),
        "exact_curvature_correction_norm": _safe_float(opt.state.get("local_subspace_exact_correction_norm", None)),
        "exact_curvature_correction_eigmin": _safe_float(opt.state.get("local_subspace_exact_correction_eigmin", None)),
        "exact_curvature_correction_shift": _safe_float(opt.state.get("local_subspace_exact_correction_shift", None)),
        "observability_enabled": bool(getattr(opt, "observability_enable", False)),
        "observability_history_len": int(len(opt.state.get("observability_history", []) or [])),
        "observability_jsonl": opt.state.get("observability_jsonl", None),
        "obs_lm_strategy_last": obs_solve.get("lm_strategy", None),
        "obs_union_count_last": obs_solve.get("union_count", None),
        "obs_rho_hat_last": _safe_float(obs_solve.get("rho_hat", None)),
        "obs_active_prior_blocks_last": obs_evidence.get("active_prior_blocks", None),
        "obs_alpha_mean_last": _safe_float(obs_evidence.get("alpha_mean", None)),
        "obs_gamma_mean_last": _safe_float(obs_evidence.get("gamma_mean", None)),
        "obs_exact_gate_reason_last": (obs_exact.get("gate_reason", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_assembled_last": (obs_exact.get("assembled", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_used_last": (obs_exact.get("used", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_provider_hits_last": (obs_exact.get("provider_hits", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_local_norm_last": (_safe_float(obs_exact.get("local_norm", None)) if isinstance(obs_exact, dict) else None),
        "obs_exact_correction_rank_last": (obs_exact.get("correction_rank", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_correction_norm_last": (_safe_float(obs_exact.get("correction_norm", None)) if isinstance(obs_exact, dict) else None),
        "obs_secant_mismatch_last": _safe_float(obs_secant.get("global_mismatch", None)),
        "obs_secant_cosine_last": _safe_float(obs_secant.get("global_cosine", None)),
        "obs_secant_segment_count_last": obs_secant.get("segment_count", None),
        "obs_direct_success_iter": obs_predictor.get("direct_success_iter", None),
        "obs_local_success_iter": obs_predictor.get("local_success_iter", None),
    }
    top_sec = obs_secant.get("top_segments", [])
    if top_sec and isinstance(top_sec[0], dict):
        row["obs_secant_top_segment_last"] = top_sec[0].get("segment", None)
        row["obs_secant_top_mismatch_last"] = _safe_float(top_sec[0].get("mismatch", None))

    if ctrl is None:
        row["train_data_mean_loss"] = None if last_loss is None else float(last_loss)
        row["val_data_mean_loss"] = _val_mean_from_raw(opt, last_val, val_nres=val_nres)
        if train_nres and row["train_data_mean_loss"] is not None:
            row["train_data_sum_loss"] = row["train_data_mean_loss"] * float(train_nres)
        if val_nres and row["val_data_mean_loss"] is not None:
            row["val_data_sum_loss"] = row["val_data_mean_loss"] * float(val_nres)
        return row

    terms = ctrl.objective_terms()
    row.update(
        {
            "train_data_sum_loss": float(terms["chisq_data"]),
            "train_data_mean_loss": float(terms["chisq_data_mean"]),
            "train_patch_energy": float(terms["patch_energy_total"]),
            "train_prior_quad": float(terms["prior_quad"]),
            "train_aug_objective_sum": float(terms["objective_sum"]),
            "log_evidence": None,
            "evidence_accepted_steps": int(getattr(ctrl.state, "accepted_steps", 0)),
        }
    )
    evidence_metrics = opt.state.get("evidence_metrics", None)
    if isinstance(evidence_metrics, dict) and evidence_metrics.get("log_evidence", None) is not None:
        row["log_evidence"] = float(evidence_metrics["log_evidence"])
    if last_val is not None:
        row["val_data_sum_loss"] = float(last_val)
        row["val_data_mean_loss"] = float(last_val) / float(max(1, val_nres or 1))
    canonical_info = opt.state.get("canonical_init_info", None)
    metrics = canonical_info.get("_canonical_metrics", {}) if isinstance(canonical_info, dict) else {}
    if isinstance(metrics, dict):
        row["canonical_delta_total"] = float(metrics.get("delta_total", 0.0) or 0.0)
        row["canonical_objective_post"] = float(metrics.get("objective_post", 0.0) or 0.0)
    return row


def _configure_problem_modules(spec: ProblemSpec, args, problem: str) -> str | None:
    filepath = _problem_filepath(args, problem)
    num_segments = _problem_num_segments(args, problem, spec)
    common_kwargs = {
        "filepath": filepath,
        "batch_size": args.batch_size,
        "n_train": args.n_train,
        "n_val": args.n_val,
        "num_segments": num_segments,
        "model_scale": args.model_scale,
    }
    _configure_module(spec.baseline_module, **common_kwargs)
    _configure_module(spec.canonical_module, **common_kwargs)
    return filepath


def _run_trial(problem: str, method: str, seed: int, args) -> dict[str, Any]:
    spec = PROBLEMS[str(problem)]
    filepath = _configure_problem_modules(spec, args, problem)
    initialize_environment(seed=int(seed))

    if method == "baseline":
        mod = spec.baseline_module
        cfg = _make_cfg(
            problem,
            args=args,
            max_iter=args.max_iter,
            log_file=f"optimizer.{problem}.{method}.seed{seed}.log",
            block_damping_enable=None,
        )
        t0 = time.time()
        opt = mod.setup(cfg=cfg, filepath=filepath)
        run_stats = _run_optimizer(opt, args.max_iter, target_val_loss=args.target_val_loss)
        elapsed = time.time() - t0
        return _extract_metrics(
            opt,
            problem=problem,
            method=method,
            seed=seed,
            elapsed=elapsed,
            run_stats=run_stats,
            block_damping_enable=False,
        )

    if method not in {"canonical_prior", "canonical_prior_block_damping"}:
        raise ValueError(f"Unsupported method={method!r}")

    mod = spec.canonical_module
    enable_block_damping = method == "canonical_prior_block_damping"
    cfg = _make_cfg(
        problem,
        args=args,
        max_iter=args.max_iter,
        log_file=f"optimizer.{problem}.{method}.seed{seed}.log",
        block_damping_enable=enable_block_damping,
    )
    evidence_cfg = mod._make_prior_only_evidence_config()
    evidence_cfg.allow_linear_refinement = bool(args.canonical_linear_refinement)

    t0 = time.time()
    opt = mod.setup(cfg=cfg, filepath=filepath, evidence_cfg=evidence_cfg)
    run_stats = _run_optimizer(opt, args.max_iter, target_val_loss=args.target_val_loss)
    elapsed = time.time() - t0
    return _extract_metrics(
        opt,
        problem=problem,
        method=method,
        seed=seed,
        elapsed=elapsed,
        run_stats=run_stats,
        block_damping_enable=enable_block_damping,
    )


def _build_method_summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["problem"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)

    for (problem, method), group in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "summary_kind": "method",
            "problem": problem,
            "method": method,
            "n": len(group),
        }
        for field in (
            "elapsed_sec",
            "train_data_mean_loss",
            "val_data_mean_loss",
            "best_val_data_mean_loss",
            "nacc",
            "nacc_lin",
            "skipped_Quad",
            "train_prior_quad",
            "train_patch_energy",
            "train_aug_objective_sum",
            "block_damping_mean_last",
            "block_damping_max_last",
            "block_damping_active_fraction_last",
            "iter_to_target_val_loss",
        ):
            values = [_safe_float(row.get(field)) for row in group]
            summary.update(_summary_stats([v for v in values if v is not None], field))
        out.append(summary)
    return out


def _winner(lhs_method: str, rhs_method: str, lhs_value: float | None, rhs_value: float | None) -> str:
    if lhs_value is None and rhs_value is None:
        return "unresolved"
    if lhs_value is None:
        return rhs_method
    if rhs_value is None:
        return lhs_method
    if rhs_value < lhs_value:
        return rhs_method
    if lhs_value < rhs_value:
        return lhs_method
    return "tie"


def _paired_outputs(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pair_rows: list[dict[str, Any]] = []
    paired_summaries: list[dict[str, Any]] = []

    by_problem_seed_method: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["problem"]), int(row["seed"]), str(row["method"]))
        by_problem_seed_method[key] = row

    for problem in sorted({str(row["problem"]) for row in rows}):
        for lhs_method, rhs_method in PAIRED_COMPARISONS:
            current_pair_rows: list[dict[str, Any]] = []
            for seed in sorted({int(row["seed"]) for row in rows if str(row["problem"]) == problem}):
                lhs = by_problem_seed_method.get((problem, seed, lhs_method))
                rhs = by_problem_seed_method.get((problem, seed, rhs_method))
                if lhs is None or rhs is None:
                    continue

                lhs_val = _safe_float(lhs.get("val_data_mean_loss"))
                rhs_val = _safe_float(rhs.get("val_data_mean_loss"))
                lhs_best = _safe_float(lhs.get("best_val_data_mean_loss"))
                rhs_best = _safe_float(rhs.get("best_val_data_mean_loss"))
                lhs_time = _safe_float(lhs.get("elapsed_sec"))
                rhs_time = _safe_float(rhs.get("elapsed_sec"))
                lhs_nacc = _safe_float(lhs.get("nacc"))
                rhs_nacc = _safe_float(rhs.get("nacc"))

                pair_row = {
                    "summary_kind": "pair",
                    "problem": problem,
                    "seed": int(seed),
                    "lhs_method": lhs_method,
                    "rhs_method": rhs_method,
                    "lhs_val_data_mean_loss": lhs_val,
                    "rhs_val_data_mean_loss": rhs_val,
                    "delta_val_data_mean_loss": None if lhs_val is None or rhs_val is None else rhs_val - lhs_val,
                    "ratio_val_data_mean_loss": None if lhs_val is None or rhs_val is None or lhs_val <= 0.0 else rhs_val / lhs_val,
                    "lhs_best_val_data_mean_loss": lhs_best,
                    "rhs_best_val_data_mean_loss": rhs_best,
                    "delta_best_val_data_mean_loss": None if lhs_best is None or rhs_best is None else rhs_best - lhs_best,
                    "ratio_best_val_data_mean_loss": None if lhs_best is None or rhs_best is None or lhs_best <= 0.0 else rhs_best / lhs_best,
                    "rhs_over_lhs_time_ratio": None if lhs_time is None or rhs_time is None or lhs_time <= 0.0 else rhs_time / lhs_time,
                    "delta_nacc": None if lhs_nacc is None or rhs_nacc is None else rhs_nacc - lhs_nacc,
                    "winner": _winner(lhs_method, rhs_method, lhs_val, rhs_val),
                }
                pair_rows.append(pair_row)
                current_pair_rows.append(pair_row)

            if not current_pair_rows:
                continue

            winners = [row["winner"] for row in current_pair_rows]
            summary = {
                "summary_kind": "paired",
                "problem": problem,
                "lhs_method": lhs_method,
                "rhs_method": rhs_method,
                "n_pairs": len(current_pair_rows),
                "lhs_wins": int(sum(1 for w in winners if w == lhs_method)),
                "rhs_wins": int(sum(1 for w in winners if w == rhs_method)),
                "ties": int(sum(1 for w in winners if w == "tie")),
                "unresolved": int(sum(1 for w in winners if w == "unresolved")),
            }
            for field in (
                "delta_val_data_mean_loss",
                "ratio_val_data_mean_loss",
                "delta_best_val_data_mean_loss",
                "ratio_best_val_data_mean_loss",
                "rhs_over_lhs_time_ratio",
                "delta_nacc",
            ):
                values = [_safe_float(row.get(field)) for row in current_pair_rows]
                summary.update(_summary_stats([v for v in values if v is not None], field))
            paired_summaries.append(summary)

    return paired_summaries, pair_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=tuple(PROBLEMS.keys()), default=["simple"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--model-scale", type=float, default=None)
    parser.add_argument("--simple-filepath", type=str, default=None)
    parser.add_argument("--dual-filepath", type=str, default=None)
    parser.add_argument("--simple-num-segments", type=int, default=None)
    parser.add_argument("--dual-num-segments", type=int, default=None)
    parser.add_argument("--target-val-loss", type=float, default=None)
    parser.add_argument(
        "--no-canonical-linear-refinement",
        dest="canonical_linear_refinement",
        action="store_false",
        help="Disable the opt-in linear refinement in the canonical-prior arms.",
    )
    parser.set_defaults(canonical_linear_refinement=True)

    parser.add_argument("--block-damping-alpha-weight", type=float, default=0.25)
    parser.add_argument("--block-damping-gamma-weight", type=float, default=0.5)
    parser.add_argument("--block-damping-prior-quad-weight", type=float, default=0.1)
    parser.add_argument(
        "--block-damping-prior-quad-mode",
        type=str,
        choices=("raw", "log1p", "alpha_gated_log1p"),
        default="alpha_gated_log1p",
    )
    parser.add_argument("--block-damping-overlap-weight", type=float, default=0.0)
    parser.add_argument("--block-damping-alpha-ref", type=float, default=1.0)
    parser.add_argument("--block-damping-min", type=float, default=1.0)
    parser.add_argument("--block-damping-max", type=float, default=100.0)
    parser.add_argument("--block-damping-ema", type=float, default=0.25)
    parser.add_argument("--block-damping-scatter", type=str, choices=("mean", "max"), default="mean")
    parser.add_argument(
        "--observability",
        action="store_true",
        help="Enable structured optimizer observability in each ablation arm.",
    )
    parser.add_argument("--observability-every", type=int, default=1)
    parser.add_argument("--observability-history-max", type=int, default=512)
    parser.add_argument(
        "--observability-jsonl-dir",
        type=str,
        default=None,
        help="Optional directory for per-run JSONL telemetry files.",
    )

    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for problem in args.models:
        for seed in args.seeds:
            for method in METHODS:
                row = _run_trial(problem, method, seed, args)
                rows.append(row)
                print(json.dumps(row, sort_keys=True))

    method_summaries = _build_method_summaries(rows)
    paired_summaries, pair_rows = _paired_outputs(rows)

    print("\nSUMMARY_METHOD")
    for row in method_summaries:
        print(json.dumps(row, sort_keys=True))

    print("\nSUMMARY_PAIRED")
    for row in paired_summaries:
        print(json.dumps(row, sort_keys=True))

    print("\nPAIRWISE")
    for row in pair_rows:
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
