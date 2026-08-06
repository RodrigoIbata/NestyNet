# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Quantitative comparison for fit_simple.py vs fit_canonical_priors.py."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from examples.fitting import fit_canonical_priors, fit_simple
from nestynet.default_setup import initialize_environment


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


def _configure_module(mod, args) -> None:
    if args.filepath is not None:
        mod.default_filepath = str(args.filepath)
    mod.batch_size = int(args.batch_size)
    mod.ndata_select = int(args.n_train)
    mod.ndata_select_val = int(args.n_val)
    mod.num_segments = int(args.num_segments)
    mod.Gmodel_scale = float(args.model_scale)
    mod.block_size_target = None


def _make_cfg(max_iter: int, log_file: str):
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        log_file=str(log_file),
        max_iter=int(max_iter),
    )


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


def _extract_metrics(opt, last_loss, last_val, *, method: str, elapsed: float) -> dict[str, Any]:
    ctrl = getattr(opt, "evidence_controller", None)
    train_nres = _nres_from_optimizer(opt, which="train")
    val_nres = _nres_from_optimizer(opt, which="val")
    obs_last = opt.state.get("observability_last", None)
    obs_solve = obs_last.get("solve", {}) if isinstance(obs_last, dict) else {}
    obs_evidence = obs_last.get("evidence", {}) if isinstance(obs_last, dict) else {}
    obs_secant = obs_last.get("secant", {}) if isinstance(obs_last, dict) else {}
    obs_exact = obs_last.get("exact_curvature", {}) if isinstance(obs_last, dict) else {}
    exact_info = opt.state.get("exact_curvature_last_info", {}) or {}

    row: dict[str, Any] = {
        "method": str(method),
        "elapsed_sec": float(elapsed),
        "raw_train_loss": None if last_loss is None else float(last_loss),
        "raw_val_loss": None if last_val is None else float(last_val),
        "train_nres": None if train_nres is None else int(train_nres),
        "val_nres": None if val_nres is None else int(val_nres),
        "nacc": int(opt.state.get("naccept", opt.state.get("iaccept", 0)) or 0),
        "nacc_lin": int(opt.state.get("naccept_lin", 0) or 0),
        "skipped_Quad": int(opt.state.get("total_skipped_Quad", opt.state.get("skipped_Quad", 0)) or 0),
        "lambda": float(opt.state.get("lam", float("nan"))),
        "linear_refinement": bool(getattr(opt, "linear_refinement", False)),
        "auto_enable_linear_refinement": bool(getattr(opt, "auto_enable_linear_refinement", False)),
        "exact_curvature_enabled": bool(getattr(opt, "exact_curvature_enable", False)),
        "exact_curvature_mode": getattr(opt, "exact_curvature_mode", None),
        "exact_curvature_last_reason": opt.state.get("exact_curvature_last_reason", None),
        "exact_curvature_assembled": (None if not isinstance(exact_info, dict) or not exact_info else bool(exact_info.get("used", False))),
        "exact_curvature_provider_hits": (None if not isinstance(exact_info, dict) or not exact_info else int(exact_info.get("provider_hits", 0) or 0)),
        "exact_curvature_local_norm": (None if not isinstance(exact_info, dict) or not exact_info else _safe_float(exact_info.get("local_norm", None))),
        "exact_curvature_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_curvature_correction_rank": int(opt.state.get("local_subspace_exact_correction_rank", 0) or 0),
        "exact_curvature_correction_norm": _safe_float(opt.state.get("local_subspace_exact_correction_norm", None)),
        "observability_enabled": bool(getattr(opt, "observability_enable", False)),
        "observability_history_len": int(len(opt.state.get("observability_history", []) or [])),
        "observability_jsonl": opt.state.get("observability_jsonl", None),
        "obs_lm_strategy_last": obs_solve.get("lm_strategy", None),
        "obs_union_count_last": obs_solve.get("union_count", None),
        "obs_rho_hat_last": obs_solve.get("rho_hat", None),
        "obs_active_prior_blocks_last": obs_evidence.get("active_prior_blocks", None),
        "obs_exact_gate_reason_last": (obs_exact.get("gate_reason", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_assembled_last": (obs_exact.get("assembled", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_used_last": (obs_exact.get("used", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_provider_hits_last": (obs_exact.get("provider_hits", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_local_norm_last": (_safe_float(obs_exact.get("local_norm", None)) if isinstance(obs_exact, dict) else None),
        "obs_exact_correction_rank_last": (obs_exact.get("correction_rank", None) if isinstance(obs_exact, dict) else None),
        "obs_exact_correction_norm_last": (_safe_float(obs_exact.get("correction_norm", None)) if isinstance(obs_exact, dict) else None),
        "obs_secant_mismatch_last": obs_secant.get("global_mismatch", None),
        "obs_secant_cosine_last": obs_secant.get("global_cosine", None),
        "obs_secant_segment_count_last": obs_secant.get("segment_count", None),
    }
    top_sec = obs_secant.get("top_segments", []) if isinstance(obs_secant.get("top_segments", []), list) else []
    if top_sec and isinstance(top_sec[0], dict):
        row["obs_secant_top_segment_last"] = top_sec[0].get("segment", None)
        row["obs_secant_top_mismatch_last"] = top_sec[0].get("mismatch", None)

    if ctrl is None:
        row["train_data_mean_loss"] = None if last_loss is None else float(last_loss)
        row["val_data_mean_loss"] = None if last_val is None else float(last_val)
        if train_nres:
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


def _run_optimizer(opt, max_iter: int) -> tuple[Any, Any]:
    last = (None, None)
    for _epoch in range(int(max_iter) + 1):
        last = opt.step()
        if opt.state["halt"]:
            break
    return last


def run_baseline(args) -> dict[str, Any]:
    initialize_environment(seed=int(args.seed))
    _configure_module(fit_simple, args)
    cfg = _make_cfg(args.max_iter, "optimizer.fit_simple.log")
    for key, value in _make_observability_kwargs(args, run_tag="fit_simple").items():
        setattr(cfg, key, value)
    t0 = time.time()
    opt = fit_simple.setup(cfg=cfg, filepath=args.filepath)
    last_loss, last_val = _run_optimizer(opt, args.max_iter)
    elapsed = time.time() - t0
    return _extract_metrics(opt, last_loss, last_val, method="fit_simple", elapsed=elapsed)


def run_canonical_priors(args) -> dict[str, Any]:
    initialize_environment(seed=int(args.seed))
    _configure_module(fit_canonical_priors, args)
    cfg = _make_cfg(args.max_iter, "optimizer.fit_canonical_priors.log")
    for key, value in _make_observability_kwargs(args, run_tag="fit_canonical_priors").items():
        setattr(cfg, key, value)
    evidence_cfg = fit_canonical_priors._make_prior_only_evidence_config()
    evidence_cfg.allow_linear_refinement = bool(args.canonical_linear_refinement)
    t0 = time.time()
    opt = fit_canonical_priors.setup(cfg=cfg, filepath=args.filepath, evidence_cfg=evidence_cfg)
    last_loss, last_val = _run_optimizer(opt, args.max_iter)
    elapsed = time.time() - t0
    return _extract_metrics(opt, last_loss, last_val, method="fit_canonical_priors", elapsed=elapsed)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_method = {row["method"]: row for row in rows}
    base = by_method.get("fit_simple")
    cand = by_method.get("fit_canonical_priors")
    out: dict[str, Any] = {"summary_kind": "comparison"}
    if base is None or cand is None:
        return out

    for key in ("train_data_mean_loss", "val_data_mean_loss"):
        b = float(base[key])
        c = float(cand[key])
        out[f"delta_{key}"] = c - b
        out[f"ratio_{key}"] = c / b if b > 0.0 else float("inf")
    out["runtime_ratio"] = float(cand["elapsed_sec"]) / float(base["elapsed_sec"]) if float(base["elapsed_sec"]) > 0.0 else float("inf")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filepath", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--num-segments", type=int, default=20)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument(
        "--no-canonical-linear-refinement",
        dest="canonical_linear_refinement",
        action="store_false",
        help="Disable the opt-in linear refinement in the canonical-prior arm.",
    )
    parser.add_argument(
        "--observability",
        action="store_true",
        help="Enable structured optimizer observability for both comparison arms.",
    )
    parser.add_argument("--observability-every", type=int, default=1)
    parser.add_argument("--observability-history-max", type=int, default=512)
    parser.add_argument(
        "--observability-jsonl-dir",
        type=str,
        default=None,
        help="Optional directory for per-arm JSONL telemetry files.",
    )
    parser.set_defaults(canonical_linear_refinement=True)
    args = parser.parse_args()

    rows = [run_baseline(args), run_canonical_priors(args)]
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    print("SUMMARY")
    print(json.dumps(_summary(rows), sort_keys=True))


if __name__ == "__main__":
    main()
