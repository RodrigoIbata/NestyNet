# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from Duffing_wrong_model import run_duffing_wrong_model_experiment


def _canonical_method(method):
    token = str(method or "").strip().lower()
    if token == "exact":
        token = "full_exact"
    if token not in {"baseline", "sketch_only", "full_exact"}:
        raise ValueError(f"Unsupported method {method!r}")
    return token


def _canonical_material_source(source):
    token = str(source or "").strip().lower()
    if token == "accepted":
        token = "proposal_selected"
    if token not in {"assembled", "proposal_selected", "outer_accepted"}:
        raise ValueError(f"Unsupported exact material source {source!r}")
    return token


def _safe_float(value):
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _safe_int(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _metric_summary(rows, field):
    vals = [float(row[field]) for row in rows]
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        f"mean_{field}": float(mean),
        f"median_{field}": float(statistics.median(vals)),
        f"std_{field}": float(std),
        f"min_{field}": float(min(vals)),
        f"max_{field}": float(max(vals)),
    }


def _optional_metric_summary(rows, field):
    vals = [_safe_float(row.get(field, None)) for row in rows]
    vals = [v for v in vals if v is not None]
    if not vals:
        return {}
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        f"mean_{field}": float(mean),
        f"median_{field}": float(statistics.median(vals)),
        f"std_{field}": float(std),
        f"min_{field}": float(min(vals)),
        f"max_{field}": float(max(vals)),
    }


def _optional_hit_summary(rows, field, *, prefix):
    vals = [_safe_float(row.get(field, None)) for row in rows]
    hit_vals = [v for v in vals if v is not None]
    out = {
        f"{prefix}_hits": int(len(hit_vals)),
        f"{prefix}_hit_fraction": float(len(hit_vals) / max(1, len(rows))),
    }
    if hit_vals:
        out.update(
            {
                f"mean_{field}_hit": float(statistics.fmean(hit_vals)),
                f"median_{field}_hit": float(statistics.median(hit_vals)),
                f"min_{field}_hit": float(min(hit_vals)),
                f"max_{field}_hit": float(max(hit_vals)),
            }
        )
    return out


def _material_filter_active(args):
    return bool(
        float(args.exact_material_eta_corr_min) > 0.0
        or float(args.exact_material_eta_step_min) > 0.0
        or int(args.exact_material_negative_eigs_min) > 0
        or float(args.exact_material_applied_lift_min) > 0.0
    )


def _exact_material_metrics(row, args):
    source = _canonical_material_source(args.exact_material_source)
    eta_step_corr = _safe_float(row.get(f"exact_eta_step_corr_max_{source}", None))
    if eta_step_corr is None:
        eta_step_corr = _safe_float(row.get(f"exact_eta_step_max_{source}", None))
    return {
        "eta_corr": _safe_float(row.get(f"exact_eta_corr_max_{source}", None)),
        "eta_step": eta_step_corr,
        "eta_step_guard": _safe_float(row.get(f"exact_eta_step_guard_max_{source}", None)),
        "eta_step_corr": eta_step_corr,
        "negative_eig_count": _safe_int(row.get(f"exact_negative_eig_count_max_{source}", None)),
        "applied_lift": _safe_float(row.get(f"exact_applied_lift_max_{source}", None)),
    }


def _exact_material_pass(row, args):
    if not bool(row.get("exact_curvature_apply_correction", False)):
        return None
    if not _material_filter_active(args):
        return None
    metrics = _exact_material_metrics(row, args)
    checks = []
    if float(args.exact_material_eta_corr_min) > 0.0:
        checks.append(metrics["eta_corr"] is not None and metrics["eta_corr"] >= float(args.exact_material_eta_corr_min))
    if float(args.exact_material_eta_step_min) > 0.0:
        checks.append(metrics["eta_step"] is not None and metrics["eta_step"] >= float(args.exact_material_eta_step_min))
    if int(args.exact_material_negative_eigs_min) > 0:
        checks.append(
            metrics["negative_eig_count"] is not None
            and metrics["negative_eig_count"] >= int(args.exact_material_negative_eigs_min)
        )
    if float(args.exact_material_applied_lift_min) > 0.0:
        checks.append(
            metrics["applied_lift"] is not None
            and metrics["applied_lift"] >= float(args.exact_material_applied_lift_min)
        )
    return any(checks) if checks else None


def _annotate_material_fields(row, args):
    metrics = _exact_material_metrics(row, args)
    row["summary_kind"] = "run"
    row["exact_material_source"] = _canonical_material_source(args.exact_material_source)
    row["exact_material_eta_corr"] = metrics["eta_corr"]
    row["exact_material_eta_step"] = metrics["eta_step"]
    row["exact_material_eta_step_guard"] = metrics["eta_step_guard"]
    row["exact_material_eta_step_corr"] = metrics["eta_step_corr"]
    row["exact_material_negative_eig_count"] = metrics["negative_eig_count"]
    row["exact_material_applied_lift"] = metrics["applied_lift"]
    row["exact_material_pass"] = _exact_material_pass(row, args)
    return row


def _serialize_csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def _write_csv(rows, out_path):
    if not rows:
        return
    fieldnames = sorted({str(key) for row in rows for key in row.keys()})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _serialize_csv_value(row.get(key, None)) for key in fieldnames})


def _paired_summary(pair_rows, *, primary_metric, summary_kind, args, comparison, method_a, method_b):
    if not pair_rows:
        return None
    deltas = [float(row["delta_primary_metric"]) for row in pair_rows]
    ratios = [float(row["ratio_primary_metric"]) for row in pair_rows]
    time_ratios = [float(row["method_b_over_method_a_time_ratio"]) for row in pair_rows]
    method_b_wins = sum(1 for row in pair_rows if row.get("winner") == str(method_b))
    method_a_wins = sum(1 for row in pair_rows if row.get("winner") == str(method_a))
    ties = sum(1 for row in pair_rows if row.get("winner") == "tie")
    threshold_method_b_wins = sum(1 for row in pair_rows if row.get("threshold_winner") == str(method_b))
    threshold_method_a_wins = sum(1 for row in pair_rows if row.get("threshold_winner") == str(method_a))
    threshold_ties = sum(1 for row in pair_rows if row.get("threshold_winner") == "tie")
    threshold_misses = sum(1 for row in pair_rows if row.get("threshold_winner") == "miss")
    out = {
        "summary_kind": summary_kind,
        "comparison": str(comparison),
        "method_a": str(method_a),
        "method_b": str(method_b),
        "primary_metric": primary_metric,
        "n_pairs": int(len(pair_rows)),
        "method_b_wins": int(method_b_wins),
        "method_a_wins": int(method_a_wins),
        "ties": int(ties),
        "mean_delta_primary_metric": float(statistics.fmean(deltas)),
        "median_delta_primary_metric": float(statistics.median(deltas)),
        "mean_ratio_primary_metric": float(statistics.fmean(ratios)),
        "median_ratio_primary_metric": float(statistics.median(ratios)),
        "mean_method_b_over_method_a_time_ratio": float(statistics.fmean(time_ratios)),
        "threshold_method_b_wins": int(threshold_method_b_wins),
        "threshold_method_a_wins": int(threshold_method_a_wins),
        "threshold_ties": int(threshold_ties),
        "threshold_misses": int(threshold_misses),
    }
    if summary_kind == "paired_material":
        out.update(
            {
                "exact_material_source": _canonical_material_source(args.exact_material_source),
                "exact_material_eta_corr_min": float(args.exact_material_eta_corr_min),
                "exact_material_eta_step_min": float(args.exact_material_eta_step_min),
                "exact_material_negative_eigs_min": int(args.exact_material_negative_eigs_min),
                "exact_material_applied_lift_min": float(args.exact_material_applied_lift_min),
            }
        )
    return out


def _run_trial(*, method, model_seed, data_seed, args):
    method = _canonical_method(method)
    exact = method in {"sketch_only", "full_exact"}
    apply_correction = method == "full_exact"
    row = run_duffing_wrong_model_experiment(
        k_true=args.k_true,
        beta_true=args.beta_true,
        damping_true=args.damping_true,
        dt=args.dt,
        train_rollout_steps=args.train_rollout_steps,
        holdout_rollout_steps=args.holdout_rollout_steps,
        rollout_threshold_rel_mse=args.rollout_threshold_rel_mse,
        train_amplitudes=args.train_amplitudes,
        train_phases=args.train_phases,
        holdout_amplitudes=args.holdout_amplitudes,
        holdout_phases=args.holdout_phases,
        amplitude_min=args.amplitude_min,
        amplitude_max=args.amplitude_max,
        grid_jitter_frac=args.grid_jitter_frac,
        num_segments=args.num_segments,
        max_iter=args.max_iter,
        model_scale_V=args.model_scale_V,
        q_grid_max=args.q_grid_max,
        use_zero_anchor=(not args.disable_zero_anchor),
        show_plot=False,
        exact_curvature_enable=exact,
        exact_curvature_probe_cols=args.exact_probe_cols,
        local_manifold_enable=True,
        local_manifold_warmup_iters=args.local_manifold_warmup_iters,
        lm_subspace_min_n=args.lm_subspace_min_n,
        lm_subspace_rank=args.lm_subspace_rank,
        lm_subspace_random_cols=args.lm_subspace_random_cols,
        lm_subspace_use_secant_global=(not args.disable_secant_global),
        lm_subspace_use_secant_top=args.lm_subspace_secant_top_k,
        lm_subspace_secant_min_mismatch=args.lm_subspace_secant_min_mismatch,
        exact_curvature_max_batches=args.exact_max_batches,
        exact_curvature_min_stable_accepts=args.exact_min_stable_accepts,
        exact_curvature_min_lomj=args.exact_min_lomj,
        exact_curvature_max_lomj=args.exact_max_lomj,
        exact_curvature_eig_floor_rel=args.exact_eig_floor_rel,
        exact_curvature_shift_rel=args.exact_shift_rel,
        direct_predictor_enable=bool(args.enable_direct_predictor),
        model_seed=int(model_seed),
        data_seed=int(data_seed),
        lm_verbose=False,
        iter_info=args.iter_info,
        save_plot=False,
        exact_curvature_apply_correction=apply_correction,
    )
    row = dict(row)
    row["method"] = str(method)
    row["model_seed"] = int(model_seed)
    row["data_seed"] = int(data_seed)
    return _annotate_material_fields(row, args)


def _summarize(results, primary_metric, args):
    methods = {}
    for row in results:
        methods.setdefault(str(row["method"]), []).append(row)

    out = []
    for method, rows in sorted(methods.items()):
        summary = {
            "summary_kind": "method",
            "method": method,
            "n": int(len(rows)),
            "mean_elapsed_sec": float(statistics.fmean(float(r["elapsed_sec"]) for r in rows)),
            "mean_accepted_fraction": float(statistics.fmean(float(r["accepted_fraction"]) for r in rows)),
            "mean_exact_assembled_hits": float(statistics.fmean(float(r["exact_assembled_hits"]) for r in rows)),
            "mean_exact_proposal_selected_hits": float(
                statistics.fmean(float(r.get("exact_proposal_selected_hits", 0.0)) for r in rows)
            ),
            "mean_exact_outer_accepted_hits": float(
                statistics.fmean(float(r.get("exact_outer_accepted_hits", 0.0)) for r in rows)
            ),
            "mean_lm_subspace_success_rate": float(
                statistics.fmean(
                    (float(r["lm_subspace_success"]) / float(r["lm_subspace_attempts"]))
                    if int(r["lm_subspace_attempts"]) > 0
                    else 0.0
                    for r in rows
                )
            ),
        }
        for field in (
            "train_step1_mse",
            "train_prefix_mse",
            "holdout_step1_mse",
            "holdout_prefix_mse",
            "holdout_rollout_mse",
            "holdout_rollout_rel_mse",
            "best_holdout_rollout_rel_mse",
            "holdout_energy_rms",
            "accepted_fraction",
            "V_mse_centered",
            "V_mse_absolute",
        ):
            summary.update(_metric_summary(rows, field))
        summary.update(_optional_hit_summary(rows, "time_to_rollout_threshold_sec", prefix="rollout_threshold"))
        summary.update(_optional_hit_summary(rows, "iter_to_rollout_threshold", prefix="rollout_threshold_iter"))
        for field in (
            "exact_eta_corr_max_assembled",
            "exact_eta_corr_max_proposal_selected",
            "exact_eta_corr_max_outer_accepted",
            "exact_eta_omega_max_assembled",
            "exact_eta_omega_max_proposal_selected",
            "exact_eta_omega_max_outer_accepted",
            "exact_beta_blind_max_assembled",
            "exact_beta_blind_max_proposal_selected",
            "exact_beta_blind_max_outer_accepted",
            "exact_eta_cross_max_assembled",
            "exact_eta_cross_max_proposal_selected",
            "exact_eta_cross_max_outer_accepted",
            "exact_eta_step_guard_max_assembled",
            "exact_eta_step_guard_max_proposal_selected",
            "exact_eta_step_guard_max_outer_accepted",
            "exact_eta_step_corr_max_assembled",
            "exact_eta_step_corr_max_proposal_selected",
            "exact_eta_step_corr_max_outer_accepted",
            "exact_eta_step_max_assembled",
            "exact_eta_step_max_proposal_selected",
            "exact_eta_step_max_outer_accepted",
            "exact_negative_eig_count_max_assembled",
            "exact_negative_eig_count_max_proposal_selected",
            "exact_negative_eig_count_max_outer_accepted",
            "exact_applied_lift_max_assembled",
            "exact_applied_lift_max_proposal_selected",
            "exact_applied_lift_max_outer_accepted",
        ):
            summary.update(_optional_metric_summary(rows, field))
        material_flags = [row.get("exact_material_pass") for row in rows if row.get("exact_material_pass") is not None]
        if material_flags:
            summary["exact_material_source"] = str(args.exact_material_source)
            summary["exact_material_count"] = int(sum(1 for flag in material_flags if flag))
            summary["exact_material_fraction"] = float(summary["exact_material_count"] / max(1, len(material_flags)))
        out.append(summary)

    paired = {}
    for row in results:
        paired.setdefault((int(row["model_seed"]), int(row["data_seed"])), {})
        paired[(int(row["model_seed"]), int(row["data_seed"]))][str(row["method"])] = row

    method_order = ["baseline", "sketch_only", "full_exact"]
    comparison_specs = []
    for idx, method_a in enumerate(method_order):
        for method_b in method_order[idx + 1 :]:
            comparison_specs.append((method_a, method_b))

    pair_rows = []
    material_pair_rows = []
    for method_a, method_b in comparison_specs:
        comparison = f"{method_a}_vs_{method_b}"
        rows_for_comparison = []
        for (model_seed, data_seed), pair in sorted(paired.items()):
            row_a = pair.get(method_a)
            row_b = pair.get(method_b)
            if row_a is None or row_b is None:
                continue
            metric_a = float(row_a[primary_metric])
            metric_b = float(row_b[primary_metric])
            delta = metric_b - metric_a
            ratio = metric_b / metric_a if metric_a > 0.0 else float("inf")
            time_ratio = float(row_b["elapsed_sec"]) / float(row_a["elapsed_sec"]) if float(row_a["elapsed_sec"]) > 0.0 else float("inf")
            if delta < 0.0:
                winner = str(method_b)
            elif delta > 0.0:
                winner = str(method_a)
            else:
                winner = "tie"

            thr_a = _safe_float(row_a.get("time_to_rollout_threshold_sec"))
            thr_b = _safe_float(row_b.get("time_to_rollout_threshold_sec"))
            if thr_a is None and thr_b is None:
                threshold_winner = "miss"
            elif thr_a is None:
                threshold_winner = str(method_b)
            elif thr_b is None:
                threshold_winner = str(method_a)
            elif thr_b < thr_a:
                threshold_winner = str(method_b)
            elif thr_b > thr_a:
                threshold_winner = str(method_a)
            else:
                threshold_winner = "tie"

            material_row = row_b if bool(row_b.get("exact_curvature_apply_correction", False)) else (
                row_a if bool(row_a.get("exact_curvature_apply_correction", False)) else None
            )
            material_metrics = _exact_material_metrics(material_row, args) if material_row is not None else {
                "eta_corr": None,
                "eta_step": None,
                "eta_step_guard": None,
                "eta_step_corr": None,
                "negative_eig_count": None,
                "applied_lift": None,
            }
            pair_row = {
                "summary_kind": "pair",
                "comparison": comparison,
                "method_a": str(method_a),
                "method_b": str(method_b),
                "model_seed": int(model_seed),
                "data_seed": int(data_seed),
                "primary_metric": primary_metric,
                "method_a_primary_metric": metric_a,
                "method_b_primary_metric": metric_b,
                "delta_primary_metric": float(delta),
                "ratio_primary_metric": float(ratio),
                "method_b_over_method_a_time_ratio": float(time_ratio),
                "method_a_best_holdout_rollout_rel_mse": float(row_a["best_holdout_rollout_rel_mse"]),
                "method_b_best_holdout_rollout_rel_mse": float(row_b["best_holdout_rollout_rel_mse"]),
                "method_a_holdout_rollout_rel_mse": float(row_a["holdout_rollout_rel_mse"]),
                "method_b_holdout_rollout_rel_mse": float(row_b["holdout_rollout_rel_mse"]),
                "method_a_holdout_energy_rms": float(row_a["holdout_energy_rms"]),
                "method_b_holdout_energy_rms": float(row_b["holdout_energy_rms"]),
                "method_a_accepted_fraction": float(row_a["accepted_fraction"]),
                "method_b_accepted_fraction": float(row_b["accepted_fraction"]),
                "delta_accepted_fraction": float(row_b["accepted_fraction"]) - float(row_a["accepted_fraction"]),
                "method_a_time_to_rollout_threshold_sec": thr_a,
                "method_b_time_to_rollout_threshold_sec": thr_b,
                "method_a_iter_to_rollout_threshold": _safe_int(row_a.get("iter_to_rollout_threshold", None)),
                "method_b_iter_to_rollout_threshold": _safe_int(row_b.get("iter_to_rollout_threshold", None)),
                "threshold_winner": threshold_winner,
                "exact_material_source": _canonical_material_source(args.exact_material_source),
                "exact_material_method": None if material_row is None else str(material_row.get("method", "")),
                "exact_material_pass": None if material_row is None else material_row.get("exact_material_pass", None),
                "exact_material_eta_corr": material_metrics["eta_corr"],
                "exact_material_eta_step": material_metrics["eta_step"],
                "exact_material_eta_step_guard": material_metrics["eta_step_guard"],
                "exact_material_eta_step_corr": material_metrics["eta_step_corr"],
                "exact_material_negative_eig_count": material_metrics["negative_eig_count"],
                "exact_material_applied_lift": material_metrics["applied_lift"],
                "winner": winner,
            }
            rows_for_comparison.append(pair_row)
            pair_rows.append(pair_row)
            if pair_row.get("exact_material_pass") is True:
                material_pair_rows.append(pair_row)

        paired_summary = _paired_summary(
            rows_for_comparison,
            primary_metric=primary_metric,
            summary_kind="paired",
            args=args,
            comparison=comparison,
            method_a=method_a,
            method_b=method_b,
        )
        if paired_summary is not None:
            out.append(paired_summary)
        if _material_filter_active(args):
            material_rows_for_comparison = [row for row in rows_for_comparison if row.get("exact_material_pass") is True]
            material_summary = _paired_summary(
                material_rows_for_comparison,
                primary_metric=primary_metric,
                summary_kind="paired_material",
                args=args,
                comparison=comparison,
                method_a=method_a,
                method_b=method_b,
            )
            if material_summary is None:
                material_summary = {
                    "summary_kind": "paired_material",
                    "comparison": comparison,
                    "method_a": str(method_a),
                    "method_b": str(method_b),
                    "primary_metric": primary_metric,
                    "n_pairs": 0,
                    "method_b_wins": 0,
                    "method_a_wins": 0,
                    "ties": 0,
                    "threshold_method_b_wins": 0,
                    "threshold_method_a_wins": 0,
                    "threshold_ties": 0,
                    "threshold_misses": 0,
                    "exact_material_source": _canonical_material_source(args.exact_material_source),
                    "exact_material_eta_corr_min": float(args.exact_material_eta_corr_min),
                    "exact_material_eta_step_min": float(args.exact_material_eta_step_min),
                    "exact_material_negative_eigs_min": int(args.exact_material_negative_eigs_min),
                    "exact_material_applied_lift_min": float(args.exact_material_applied_lift_min),
                }
            out.append(material_summary)
    return out, pair_rows, material_pair_rows


def build_argparser():
    p = argparse.ArgumentParser(
        description="Compare baseline vs Exact Curvature on the damped-Duffing wrong-model benchmark."
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["baseline", "sketch_only", "full_exact", "exact"],
        default=["baseline", "sketch_only", "full_exact"],
        help="Benchmark methods to run. 'exact' is accepted as a legacy alias for 'full_exact'.",
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[2, 3, 4, 5, 6, 7])
    p.add_argument("--data-seed-offset", type=int, default=40)
    p.add_argument(
        "--primary-metric",
        choices=[
            "best_holdout_rollout_rel_mse",
            "holdout_rollout_rel_mse",
            "holdout_rollout_mse",
            "holdout_energy_rms",
            "train_prefix_mse",
            "holdout_prefix_mse",
            "train_step1_mse",
            "holdout_step1_mse",
        ],
        default="best_holdout_rollout_rel_mse",
    )
    p.add_argument("--k-true", type=float, default=1.0)
    p.add_argument("--beta-true", type=float, default=20.0)
    p.add_argument("--damping-true", type=float, default=0.18)
    p.add_argument("--dt", type=float, default=0.03)
    p.add_argument("--train-rollout-steps", type=int, default=8)
    p.add_argument("--holdout-rollout-steps", type=int, default=80)
    p.add_argument("--rollout-threshold-rel-mse", type=float, default=0.25)
    p.add_argument("--train-amplitudes", type=int, default=8)
    p.add_argument("--train-phases", type=int, default=12)
    p.add_argument("--holdout-amplitudes", type=int, default=6)
    p.add_argument("--holdout-phases", type=int, default=12)
    p.add_argument("--amplitude-min", type=float, default=0.35)
    p.add_argument("--amplitude-max", type=float, default=1.6)
    p.add_argument("--grid-jitter-frac", type=float, default=0.1)
    p.add_argument("--num-segments", type=int, default=20)
    p.add_argument("--max-iter", type=int, default=24)
    p.add_argument("--model-scale-V", type=float, default=0.12)
    p.add_argument("--q-grid-max", type=float, default=2.2)
    p.add_argument("--disable-zero-anchor", action="store_true")
    p.add_argument("--local-manifold-warmup-iters", type=int, default=0)
    p.add_argument("--lm-subspace-min-n", type=int, default=1)
    p.add_argument("--lm-subspace-rank", type=int, default=8)
    p.add_argument("--lm-subspace-random-cols", type=int, default=0)
    p.add_argument("--disable-secant-global", action="store_true")
    p.add_argument("--lm-subspace-secant-top-k", type=int, default=2)
    p.add_argument("--lm-subspace-secant-min-mismatch", type=float, default=0.0)
    p.add_argument("--enable-direct-predictor", action="store_true")
    p.add_argument("--iter-info", type=int, default=1000000)
    p.add_argument("--exact-max-batches", type=int, default=1)
    p.add_argument(
        "--exact-probe-cols",
        type=int,
        default=0,
        help="Deterministic exact-aware response-sketch probe columns; 0 disables the augmentation.",
    )
    p.add_argument("--exact-min-stable-accepts", type=int, default=0)
    p.add_argument("--exact-min-lomj", type=float, default=1.0e-12)
    p.add_argument("--exact-max-lomj", type=float, default=1.0e12)
    p.add_argument("--exact-eig-floor-rel", type=float, default=1.0e-8)
    p.add_argument("--exact-shift-rel", type=float, default=1.0e-8)
    p.add_argument("--json-out", type=str, default="", help="Optional path to write a structured benchmark JSON payload.")
    p.add_argument("--csv-out", type=str, default="", help="Optional path to write a flat benchmark CSV table.")
    p.add_argument(
        "--exact-material-source",
        choices=["assembled", "proposal_selected", "outer_accepted", "accepted"],
        default="outer_accepted",
        help="Use assembled, proposal-selected, or outer-accepted exact-curvature peaks for materiality filtering. 'accepted' is a legacy alias for 'proposal_selected'.",
    )
    p.add_argument(
        "--exact-material-eta-corr-min",
        type=float,
        default=0.0,
        help="Materiality threshold on max eta_corr for the selected source; 0 disables this criterion.",
    )
    p.add_argument(
        "--exact-material-eta-step-min",
        type=float,
        default=0.0,
        help="Materiality threshold on max eta_step for the selected source; 0 disables this criterion.",
    )
    p.add_argument(
        "--exact-material-negative-eigs-min",
        type=int,
        default=0,
        help="Materiality threshold on max negative reduced eigenvalue count for the selected source; 0 disables this criterion.",
    )
    p.add_argument(
        "--exact-material-applied-lift-min",
        type=float,
        default=0.0,
        help="Materiality threshold on max applied lift for the selected source; 0 disables this criterion.",
    )
    return p


def main():
    args = build_argparser().parse_args()
    methods = []
    seen_methods = set()
    for token in args.methods:
        method = _canonical_method(token)
        if method in seen_methods:
            continue
        seen_methods.add(method)
        methods.append(method)
    results = []
    for seed in args.seeds:
        model_seed = int(seed)
        data_seed = int(args.data_seed_offset) + int(seed)
        for method in methods:
            row = _run_trial(
                method=method,
                model_seed=model_seed,
                data_seed=data_seed,
                args=args,
            )
            results.append(row)
            print(json.dumps(row, sort_keys=True))

    summary, pair_rows, material_pair_rows = _summarize(results, args.primary_metric, args)
    print("\nSUMMARY_METHOD")
    for row in summary:
        if row["summary_kind"] == "method":
            print(json.dumps(row, sort_keys=True))
    print("\nSUMMARY_PAIRED")
    for row in summary:
        if row["summary_kind"] == "paired":
            print(json.dumps(row, sort_keys=True))
    if _material_filter_active(args):
        print("\nSUMMARY_PAIRED_MATERIAL")
        for row in summary:
            if row["summary_kind"] == "paired_material":
                print(json.dumps(row, sort_keys=True))
    print("\nPAIRWISE")
    for row in pair_rows:
        print(json.dumps(row, sort_keys=True))
    if _material_filter_active(args):
        print("\nPAIRWISE_MATERIAL")
        for row in pair_rows:
            if row.get("exact_material_pass") is True:
                print(json.dumps(row, sort_keys=True))

    payload = {
        "config": vars(args),
        "results": results,
        "summary": summary,
        "pair_rows": pair_rows,
        "material_pair_rows": material_pair_rows,
    }
    artifact_rows = list(results) + list(summary) + list(pair_rows)
    if args.json_out:
        out_path = Path(args.json_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE_JSON {out_path}")
    if args.csv_out:
        out_path = Path(args.csv_out).resolve()
        _write_csv(artifact_rows, out_path)
        print(f"WROTE_CSV {out_path}")


if __name__ == "__main__":
    main()
