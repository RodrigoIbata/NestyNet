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

from Duffing_lagrangian import run_duffing_lagrangian_experiment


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


def _safe_int(value):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _material_filter_active(args):
    return bool(
        float(args.exact_material_eta_corr_min) > 0.0
        or float(args.exact_material_eta_step_min) > 0.0
        or int(args.exact_material_negative_eigs_min) > 0
        or float(args.exact_material_applied_lift_min) > 0.0
    )


def _exact_material_metrics(row, args):
    source = str(args.exact_material_source)
    return {
        "eta_corr": _safe_float(row.get(f"exact_eta_corr_max_{source}", None)),
        "eta_step": _safe_float(row.get(f"exact_eta_step_max_{source}", None)),
        "negative_eig_count": _safe_int(row.get(f"exact_negative_eig_count_max_{source}", None)),
        "applied_lift": _safe_float(row.get(f"exact_applied_lift_max_{source}", None)),
    }


def _exact_material_pass(row, args):
    if str(row.get("method", "")) != "exact":
        return None
    if not _material_filter_active(args):
        return None
    metrics = _exact_material_metrics(row, args)
    checks = []
    eta_corr_min = float(args.exact_material_eta_corr_min)
    eta_step_min = float(args.exact_material_eta_step_min)
    neg_min = int(args.exact_material_negative_eigs_min)
    lift_min = float(args.exact_material_applied_lift_min)
    if eta_corr_min > 0.0:
        checks.append(metrics["eta_corr"] is not None and metrics["eta_corr"] >= eta_corr_min)
    if eta_step_min > 0.0:
        checks.append(metrics["eta_step"] is not None and metrics["eta_step"] >= eta_step_min)
    if neg_min > 0:
        checks.append(metrics["negative_eig_count"] is not None and metrics["negative_eig_count"] >= neg_min)
    if lift_min > 0.0:
        checks.append(metrics["applied_lift"] is not None and metrics["applied_lift"] >= lift_min)
    return any(checks) if checks else None


def _annotate_material_fields(row, args):
    metrics = _exact_material_metrics(row, args)
    row["summary_kind"] = "run"
    row["exact_material_source"] = str(args.exact_material_source)
    row["exact_material_eta_corr"] = metrics["eta_corr"]
    row["exact_material_eta_step"] = metrics["eta_step"]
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


def _paired_summary(pair_rows, *, primary_metric, summary_kind, args):
    if not pair_rows:
        return None
    deltas = [float(row["delta_primary_metric"]) for row in pair_rows]
    ratios = [float(row["ratio_primary_metric"]) for row in pair_rows]
    time_ratios = [float(row["exact_over_baseline_time_ratio"]) for row in pair_rows]
    exact_wins = sum(1 for row in pair_rows if row.get("winner") == "exact")
    baseline_wins = sum(1 for row in pair_rows if row.get("winner") == "baseline")
    ties = sum(1 for row in pair_rows if row.get("winner") == "tie")
    out = {
        "summary_kind": summary_kind,
        "primary_metric": primary_metric,
        "n_pairs": int(len(pair_rows)),
        "exact_wins": int(exact_wins),
        "baseline_wins": int(baseline_wins),
        "ties": int(ties),
        "mean_delta_primary_metric": float(statistics.fmean(deltas)),
        "median_delta_primary_metric": float(statistics.median(deltas)),
        "mean_ratio_primary_metric": float(statistics.fmean(ratios)),
        "median_ratio_primary_metric": float(statistics.median(ratios)),
        "mean_exact_over_baseline_time_ratio": float(statistics.fmean(time_ratios)),
    }
    if summary_kind == "paired_material":
        out.update(
            {
                "exact_material_source": str(args.exact_material_source),
                "exact_material_eta_corr_min": float(args.exact_material_eta_corr_min),
                "exact_material_eta_step_min": float(args.exact_material_eta_step_min),
                "exact_material_negative_eigs_min": int(args.exact_material_negative_eigs_min),
                "exact_material_applied_lift_min": float(args.exact_material_applied_lift_min),
            }
        )
    return out


def _run_trial(*, method, model_seed, data_seed, args):
    exact = str(method) == "exact"
    row = run_duffing_lagrangian_experiment(
        k_true=args.k_true,
        beta_true=args.beta_true,
        dt=args.dt,
        N_steps_val=args.val_steps,
        plot_steps=args.plot_steps,
        num_segments=args.num_segments,
        max_iter=args.max_iter,
        N_samples=args.n_samples,
        model_scale_V=args.model_scale_V,
        q_init_scale=args.q_init_scale,
        v_init_scale=args.v_init_scale,
        q_grid_max=args.q_grid_max,
        use_zero_anchor=(not args.disable_zero_anchor),
        show_plot=False,
        exact_curvature_enable=exact,
        local_manifold_enable=True,
        local_manifold_warmup_iters=args.local_manifold_warmup_iters,
        lm_subspace_min_n=args.lm_subspace_min_n,
        lm_subspace_rank=args.lm_subspace_rank,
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
            "mean_exact_assembled_hits": float(statistics.fmean(float(r["exact_assembled_hits"]) for r in rows)),
            "mean_exact_accepted_hits": float(statistics.fmean(float(r["exact_accepted_hits"]) for r in rows)),
            "mean_lm_subspace_success_rate": float(
                statistics.fmean(
                    (float(r["lm_subspace_success"]) / float(r["lm_subspace_attempts"]))
                    if int(r["lm_subspace_attempts"]) > 0
                    else 0.0
                    for r in rows
                )
            ),
        }
        for field in ("step1_mse", "multi_step_mse", "V_mse_centered", "V_mse_absolute", "energy_drift_rms"):
            summary.update(_metric_summary(rows, field))
        for field in (
            "exact_eta_corr_max_assembled",
            "exact_eta_corr_max_accepted",
            "exact_eta_step_max_assembled",
            "exact_eta_step_max_accepted",
            "exact_negative_eig_count_max_assembled",
            "exact_negative_eig_count_max_accepted",
            "exact_applied_lift_max_assembled",
            "exact_applied_lift_max_accepted",
        ):
            summary.update(_optional_metric_summary(rows, field))
        material_flags = [row.get("exact_material_pass") for row in rows if row.get("exact_material_pass") is not None]
        if material_flags:
            summary["exact_material_source"] = str(args.exact_material_source)
            summary["exact_material_count"] = int(sum(1 for flag in material_flags if flag))
            summary["exact_material_fraction"] = float(
                summary["exact_material_count"] / max(1, len(material_flags))
            )
        out.append(summary)

    paired = {}
    for row in results:
        paired.setdefault((int(row["model_seed"]), int(row["data_seed"])), {})
        paired[(int(row["model_seed"]), int(row["data_seed"]))][str(row["method"])] = row

    pair_rows = []
    for (model_seed, data_seed), pair in sorted(paired.items()):
        base = pair.get("baseline")
        exact = pair.get("exact")
        if base is None or exact is None:
            continue
        base_metric = float(base[primary_metric])
        exact_metric = float(exact[primary_metric])
        delta = exact_metric - base_metric
        ratio = exact_metric / base_metric if base_metric > 0.0 else float("inf")
        time_ratio = float(exact["elapsed_sec"]) / float(base["elapsed_sec"]) if float(base["elapsed_sec"]) > 0.0 else float("inf")
        if delta < 0.0:
            winner = "exact"
        elif delta > 0.0:
            winner = "baseline"
        else:
            winner = "tie"
        exact_metrics = _exact_material_metrics(exact, args)
        pair_rows.append(
            {
                "summary_kind": "pair",
                "model_seed": int(model_seed),
                "data_seed": int(data_seed),
                "primary_metric": primary_metric,
                "baseline_primary_metric": base_metric,
                "exact_primary_metric": exact_metric,
                "delta_primary_metric": float(delta),
                "ratio_primary_metric": float(ratio),
                "exact_over_baseline_time_ratio": float(time_ratio),
                "baseline_step1_mse": float(base["step1_mse"]),
                "exact_step1_mse": float(exact["step1_mse"]),
                "baseline_multi_step_mse": float(base["multi_step_mse"]),
                "exact_multi_step_mse": float(exact["multi_step_mse"]),
                "baseline_V_mse_centered": float(base["V_mse_centered"]),
                "exact_V_mse_centered": float(exact["V_mse_centered"]),
                "baseline_energy_drift_rms": float(base["energy_drift_rms"]),
                "exact_energy_drift_rms": float(exact["energy_drift_rms"]),
                "exact_material_source": str(args.exact_material_source),
                "exact_material_pass": exact.get("exact_material_pass", None),
                "exact_material_eta_corr": exact_metrics["eta_corr"],
                "exact_material_eta_step": exact_metrics["eta_step"],
                "exact_material_negative_eig_count": exact_metrics["negative_eig_count"],
                "exact_material_applied_lift": exact_metrics["applied_lift"],
                "winner": winner,
            }
        )

    paired_summary = _paired_summary(pair_rows, primary_metric=primary_metric, summary_kind="paired", args=args)
    if paired_summary is not None:
        out.append(paired_summary)
    if _material_filter_active(args):
        material_pair_rows = [row for row in pair_rows if row.get("exact_material_pass") is True]
        material_summary = _paired_summary(
            material_pair_rows,
            primary_metric=primary_metric,
            summary_kind="paired_material",
            args=args,
        )
        if material_summary is None:
            material_summary = {
                "summary_kind": "paired_material",
                "primary_metric": primary_metric,
                "n_pairs": 0,
                "exact_wins": 0,
                "baseline_wins": 0,
                "ties": 0,
                "exact_material_source": str(args.exact_material_source),
                "exact_material_eta_corr_min": float(args.exact_material_eta_corr_min),
                "exact_material_eta_step_min": float(args.exact_material_eta_step_min),
                "exact_material_negative_eigs_min": int(args.exact_material_negative_eigs_min),
                "exact_material_applied_lift_min": float(args.exact_material_applied_lift_min),
            }
        out.append(material_summary)
    return out, pair_rows


def build_argparser():
    p = argparse.ArgumentParser(
        description="Compare baseline vs Exact Curvature on the Duffing Lagrangian benchmark."
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[2, 3, 4, 5, 6, 7])
    p.add_argument("--data-seed-offset", type=int, default=40)
    p.add_argument("--primary-metric", choices=["step1_mse", "multi_step_mse", "V_mse_centered", "energy_drift_rms"], default="multi_step_mse")
    p.add_argument("--k-true", type=float, default=1.0)
    p.add_argument("--beta-true", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.03)
    p.add_argument("--val-steps", type=int, default=50)
    p.add_argument("--plot-steps", type=int, default=300)
    p.add_argument("--num-segments", type=int, default=20)
    p.add_argument("--max-iter", type=int, default=24)
    p.add_argument("--n-samples", type=int, default=96)
    p.add_argument("--model-scale-V", type=float, default=0.12)
    p.add_argument("--q-init-scale", type=float, default=1.5)
    p.add_argument("--v-init-scale", type=float, default=1.0)
    p.add_argument("--q-grid-max", type=float, default=2.2)
    p.add_argument("--disable-zero-anchor", action="store_true")
    p.add_argument("--local-manifold-warmup-iters", type=int, default=0)
    p.add_argument("--lm-subspace-min-n", type=int, default=1)
    p.add_argument("--lm-subspace-rank", type=int, default=8)
    p.add_argument("--enable-direct-predictor", action="store_true")
    p.add_argument("--iter-info", type=int, default=1000000)
    p.add_argument("--exact-max-batches", type=int, default=1)
    p.add_argument("--exact-min-stable-accepts", type=int, default=0)
    p.add_argument("--exact-min-lomj", type=float, default=1.0e-12)
    p.add_argument("--exact-max-lomj", type=float, default=1.0e12)
    p.add_argument("--exact-eig-floor-rel", type=float, default=1.0e-8)
    p.add_argument("--exact-shift-rel", type=float, default=1.0e-8)
    p.add_argument("--json-out", type=str, default="", help="Optional path to write a structured benchmark JSON payload.")
    p.add_argument("--csv-out", type=str, default="", help="Optional path to write a flat benchmark CSV table.")
    p.add_argument(
        "--exact-material-source",
        choices=["accepted", "assembled"],
        default="accepted",
        help="Use accepted-step or assembled-step exact-curvature peaks for materiality filtering.",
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
    results = []
    for seed in args.seeds:
        model_seed = int(seed)
        data_seed = int(args.data_seed_offset) + int(seed)
        for method in ("baseline", "exact"):
            row = _run_trial(
                method=method,
                model_seed=model_seed,
                data_seed=data_seed,
                args=args,
            )
            results.append(row)
            print(json.dumps(row, sort_keys=True))

    summary, pair_rows = _summarize(results, args.primary_metric, args)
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
        "material_pair_rows": [row for row in pair_rows if row.get("exact_material_pass") is True],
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
