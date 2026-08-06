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
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from ablation_registry import STUDIES, resolve_studies, resolve_variants
from benchmark_registry import EXAMPLE_DIR, REPO_ROOT, resolve_cases
from common import write_summary

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT_ROOT = EXAMPLE_DIR / "runs" / "ablations"


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def isoformat_z(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def timestamp_slug(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def relpath_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "Run PINNacle ablation studies.")
    parser.add_argument(
        "studies",
        nargs="*",
        help="Ablation study IDs or 'all' (default: all runnable studies).",
    )
    parser.add_argument(
        "--variant",
        dest="variants",
        action="append",
        default=[],
        help="Variant ID to run within each selected study. Repeatable; default is all variants in the study.",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Override the study's default case list with explicit case names.",
    )
    parser.add_argument(
        "--profile",
        choices=("smoke", "dev", "full"),
        default="dev",
        help="Benchmark budget preset passed through to run_benchmark.py.",
    )
    parser.add_argument(
        "--seed",
        dest="seeds",
        action="append",
        type=int,
        help="Seed to run. Repeat the flag for multiple seeds. Default: 42.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for child benchmark runs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write per-variant benchmark bundles and ablation aggregates.",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Enable plot generation in child benchmark runs.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse an existing per-variant benchmark bundle if benchmark_results.json already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned ablation runs and exit without executing them.",
    )
    parser.add_argument(
        "--list-studies",
        action="store_true",
        help="List available ablation studies and variants, then exit.",
    )
    parser.add_argument(
        "--include-blocked",
        action="store_true",
        help="Include blocked studies in listing and JSON metadata.",
    )
    parser.add_argument(
        "--env",
        dest="extra_env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment override to pass through to every nested benchmark run.",
    )
    return parser.parse_args()


def parse_extra_env(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --env override {item!r}; expected KEY=VALUE.")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --env override {item!r}; missing key.")
        out[key] = value
    return out


def list_studies(include_blocked: bool) -> int:
    for study in STUDIES:
        if not include_blocked and not study.runnable:
            continue
        state = "blocked" if not study.runnable else "runnable"
        print(f"{study.study_id:14s}  {state:8s}  {study.label}")
        for variant in study.variants:
            print(f"  - {variant.variant_id:16s}  {variant.label}")
        if study.blocked_reason:
            print(f"    reason: {study.blocked_reason}")
    return 0


def variant_env_args(case_specs, suffix_env_overrides: dict[str, str], global_env: dict[str, str]) -> list[str]:
    args: list[str] = []
    for spec in case_specs:
        for suffix, value in suffix_env_overrides.items():
            args.extend(["--env", f"{spec.env_prefix}_{suffix}={value}"])
    for key, value in global_env.items():
        args.extend(["--env", f"{key}={value}"])
    return args


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def geometric_mean(values: list[float]) -> float | None:
    if not values:
        return None
    logs = [math.log(max(v, 1e-30)) for v in values]
    return float(math.exp(sum(logs) / len(logs)))


def run_index(bundle: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for run in bundle.get("runs", []):
        out[(str(run["case_name"]), int(run["seed"]))] = run
    return out


def metric_from_run(run: dict[str, Any]) -> float | None:
    metric = run.get("primary_metric", {})
    value = metric.get("value")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def summarize_study(
    study_id: str,
    study_label: str,
    study_description: str,
    selected_cases: list[str],
    variant_records: list[dict[str, Any]],
) -> dict[str, Any]:
    bundles = {record["variant_id"]: record.get("bundle") for record in variant_records if record.get("bundle") is not None}
    baseline = bundles.get("baseline")
    if baseline is None:
        return {
            "study_id": study_id,
            "label": study_label,
            "description": study_description,
            "selected_cases": selected_cases,
            "status": "missing_baseline",
            "variant_rows": [],
            "case_rows": [],
        }

    baseline_idx = run_index(baseline)
    variant_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []

    for record in variant_records:
        variant_id = record["variant_id"]
        if variant_id == "baseline" or record.get("bundle") is None:
            continue
        variant = record["bundle"]
        variant_idx = run_index(variant)
        pair_ratios: list[float] = []
        better = 0
        worse = 0
        equal = 0
        for key, base_run in baseline_idx.items():
            var_run = variant_idx.get(key)
            if var_run is None:
                continue
            base_metric = metric_from_run(base_run)
            var_metric = metric_from_run(var_run)
            if base_run.get("status") != "ok" or var_run.get("status") != "ok":
                continue
            if base_metric is None or var_metric is None or base_metric <= 0.0:
                continue
            ratio = var_metric / base_metric
            pair_ratios.append(ratio)
            if ratio < 1.0:
                better += 1
            elif ratio > 1.0:
                worse += 1
            else:
                equal += 1
        variant_rows.append(
            {
                "variant_id": variant_id,
                "variant_label": record["label"],
                "matched_pair_count": len(pair_ratios),
                "geometric_mean_ratio_vs_baseline": geometric_mean(pair_ratios),
                "mean_ratio_vs_baseline": None if not pair_ratios else float(sum(pair_ratios) / len(pair_ratios)),
                "better_count": better,
                "worse_count": worse,
                "equal_count": equal,
            }
        )

        by_case: dict[str, list[tuple[float, float]]] = {}
        for key, base_run in baseline_idx.items():
            var_run = variant_idx.get(key)
            if var_run is None:
                continue
            base_metric = metric_from_run(base_run)
            var_metric = metric_from_run(var_run)
            if base_run.get("status") != "ok" or var_run.get("status") != "ok":
                continue
            if base_metric is None or var_metric is None or base_metric <= 0.0:
                continue
            by_case.setdefault(str(key[0]), []).append((base_metric, var_metric))

        for case_name in sorted(by_case):
            pairs = by_case[case_name]
            ratios = [var / base for base, var in pairs if base > 0.0]
            case_rows.append(
                {
                    "case_name": case_name,
                    "variant_id": variant_id,
                    "variant_label": record["label"],
                    "primary_metric_name": baseline_idx[(case_name, next(k[1] for k in baseline_idx if k[0] == case_name))]["primary_metric"]["name"],
                    "baseline_mean": float(sum(base for base, _ in pairs) / len(pairs)),
                    "variant_mean": float(sum(var for _, var in pairs) / len(pairs)),
                    "matched_pair_count": len(pairs),
                    "geometric_mean_ratio_vs_baseline": geometric_mean(ratios),
                    "mean_ratio_vs_baseline": None if not ratios else float(sum(ratios) / len(ratios)),
                    "better_count": sum((var / base) < 1.0 for base, var in pairs if base > 0.0),
                    "worse_count": sum((var / base) > 1.0 for base, var in pairs if base > 0.0),
                    "equal_count": sum((var / base) == 1.0 for base, var in pairs if base > 0.0),
                }
            )

    return {
        "study_id": study_id,
        "label": study_label,
        "description": study_description,
        "selected_cases": selected_cases,
        "status": "ok",
        "variant_rows": variant_rows,
        "case_rows": case_rows,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# PINNacle Ablation Results")
    lines.append("")
    lines.append(f"- Schema version: `{payload['schema_version']}`")
    lines.append(f"- Generated at: `{payload['generated_at_utc']}`")
    lines.append(f"- Profile: `{payload['profile']}`")
    lines.append(f"- Seeds: `{', '.join(str(seed) for seed in payload['seeds'])}`")
    lines.append("")
    for study in payload["studies"]:
        lines.append(f"## {study['label']}")
        lines.append("")
        lines.append(study["description"])
        lines.append("")
        lines.append(f"- Study ID: `{study['study_id']}`")
        lines.append(f"- Selected cases: `{', '.join(study['selected_cases'])}`")
        lines.append(f"- Status: `{study['status']}`")
        if study.get("blocked_reason"):
            lines.append(f"- Blocked reason: {study['blocked_reason']}")
            lines.append("")
            continue
        if not study["variant_rows"]:
            lines.append("- No completed variant comparisons yet.")
            lines.append("")
            continue
        lines.append("")
        lines.append("| Variant | Matched pairs | Geomean ratio vs baseline | Better | Worse |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in study["variant_rows"]:
            geo = row["geometric_mean_ratio_vs_baseline"]
            lines.append(
                f"| `{row['variant_id']}` | {row['matched_pair_count']} | "
                f"{'n/a' if geo is None else f'{geo:.4f}'} | {row['better_count']} | {row['worse_count']} |"
            )
        lines.append("")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    if args.list_studies:
        return list_studies(include_blocked=args.include_blocked)

    seeds = args.seeds or [42]
    selected_studies = resolve_studies(args.studies or ["all"], include_blocked=args.include_blocked)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_ROOT / timestamp_slug(now_utc())
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    global_env = parse_extra_env(args.extra_env)
    selected_case_names = None if args.cases is None else [spec.case_name for spec in resolve_cases(args.cases)]

    if args.dry_run:
        for study in selected_studies:
            variants = resolve_variants(study, args.variants or None)
            cases = selected_case_names or list(study.default_cases)
            print(f"{study.study_id}: cases={cases}")
            for variant in variants:
                print(f"  - {variant.variant_id}: {variant.suffix_env_overrides}")
        return 0

    studies_payload: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    started = now_utc()
    for study in selected_studies:
        cases = selected_case_names or list(study.default_cases)
        variants = resolve_variants(study, args.variants or None)
        if not study.runnable:
            studies_payload.append(
                {
                    "study_id": study.study_id,
                    "label": study.label,
                    "description": study.description,
                    "selected_cases": cases,
                    "status": "blocked",
                    "blocked_reason": study.blocked_reason,
                    "variants": [{"variant_id": variant.variant_id, "label": variant.label} for variant in variants],
                    "variant_rows": [],
                    "case_rows": [],
                }
            )
            continue

        case_specs = resolve_cases(cases)
        variant_records: list[dict[str, Any]] = []
        for variant in variants:
            variant_dir = output_dir / "variants" / study.study_id / variant.variant_id
            bundle_path = variant_dir / "benchmark_results.json"
            record = {
                "variant_id": variant.variant_id,
                "label": variant.label,
                "description": variant.description,
                "output_dir": relpath_str(variant_dir),
                "bundle_path": relpath_str(bundle_path),
                "status": "planned",
                "bundle": None,
            }
            variant_records.append(record)

            if args.skip_existing and bundle_path.exists():
                record["bundle"] = load_json(bundle_path)
                record["status"] = "reused"
                print(f"[run_ablations] reused {study.study_id}/{variant.variant_id}")
                continue

            cmd = [
                args.python,
                str((EXAMPLE_DIR / "run_benchmark.py").resolve()),
                "--profile",
                args.profile,
                "--output-dir",
                str(variant_dir),
            ]
            for seed in seeds:
                cmd.extend(["--seed", str(seed)])
            if args.plots:
                cmd.append("--plots")
            cmd.extend(variant_env_args(case_specs, variant.suffix_env_overrides, global_env))
            cmd.extend(spec.case_name for spec in case_specs)

            print(f"[run_ablations] study={study.study_id} variant={variant.variant_id} profile={args.profile}")
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            variant_dir.mkdir(parents=True, exist_ok=True)
            (variant_dir / "ablation_driver.log").write_text(proc.stdout, encoding="utf-8")
            if proc.returncode != 0:
                record["status"] = "failed"
                record["error"] = f"run_benchmark.py exited with code {proc.returncode}"
                print(f"[run_ablations] failed {study.study_id}/{variant.variant_id}")
                continue
            if not bundle_path.exists():
                record["status"] = "missing_bundle"
                record["error"] = f"Missing benchmark bundle at {bundle_path}"
                print(f"[run_ablations] missing bundle for {study.study_id}/{variant.variant_id}")
                continue
            record["bundle"] = load_json(bundle_path)
            record["status"] = "ok"
            print(f"[run_ablations] completed {study.study_id}/{variant.variant_id}")

        summary = summarize_study(study.study_id, study.label, study.description, cases, variant_records)
        studies_payload.append(
            {
                **summary,
                "variants": [
                    {
                        "variant_id": record["variant_id"],
                        "label": record["label"],
                        "description": record["description"],
                        "output_dir": record["output_dir"],
                        "bundle_path": record["bundle_path"],
                        "status": record["status"],
                        "error": record.get("error"),
                    }
                    for record in variant_records
                ],
            }
        )
        for row in summary["variant_rows"]:
            flat_rows.append({"row_kind": "overall", "study_id": study.study_id, **row})
        for row in summary["case_rows"]:
            flat_rows.append({"row_kind": "case", "study_id": study.study_id, **row})

    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": isoformat_z(now_utc()),
        "started_at_utc": isoformat_z(started),
        "profile": args.profile,
        "seeds": seeds,
        "studies": studies_payload,
    }

    write_summary(output_dir / "ablation_results.json", payload)
    write_csv(
        output_dir / "ablation_results.csv",
        flat_rows,
        fieldnames=[
            "row_kind",
            "study_id",
            "variant_id",
            "variant_label",
            "matched_pair_count",
            "geometric_mean_ratio_vs_baseline",
            "mean_ratio_vs_baseline",
            "better_count",
            "worse_count",
            "equal_count",
            "case_name",
            "primary_metric_name",
            "baseline_mean",
            "variant_mean",
        ],
    )
    (output_dir / "ablation_results.md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"[run_ablations] wrote {output_dir / 'ablation_results.json'}")
    print(f"[run_ablations] wrote {output_dir / 'ablation_results.csv'}")
    print(f"[run_ablations] wrote {output_dir / 'ablation_results.md'}")
    had_errors = False
    for study in studies_payload:
        if study["status"] not in {"ok", "blocked"}:
            had_errors = True
            break
        for variant in study.get("variants", []):
            if variant.get("status") not in {"ok", "reused", "blocked"}:
                had_errors = True
                break
        if had_errors:
            break
    return 1 if had_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
