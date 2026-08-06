# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from benchmark_registry import CASE_SPECS, EXAMPLE_DIR, REPO_ROOT, profile_env, resolve_cases
from common import write_summary
from fidelity_audit import build_payload as build_fidelity_payload

SCHEMA_VERSION = "1.0"
DEFAULT_RUNS_DIR = EXAMPLE_DIR / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "Run the PINNacle benchmark harness.")
    parser.add_argument(
        "cases",
        nargs="*",
        help="Case names, script stems, or 'all' (default).",
    )
    parser.add_argument(
        "--profile",
        choices=("smoke", "dev", "full"),
        default="smoke",
        help="Budget preset. 'smoke' is the default verification profile.",
    )
    parser.add_argument(
        "--seed",
        dest="seeds",
        action="append",
        type=int,
        help="Seed to run. Repeat the flag for multiple seeds. Default: 42.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write logs, copied summaries, and aggregate outputs.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for child benchmark runs.",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Enable per-case plot generation. Disabled by default for benchmark runs.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first failed case.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned runs and exit without executing them.",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List known cases and exit.",
    )
    parser.add_argument(
        "--env",
        dest="extra_env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment override to apply to every child run.",
    )
    return parser.parse_args()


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


def load_fidelity_tiers() -> dict[str, str]:
    payload = build_fidelity_payload()
    return {str(record["case_name"]): str(record["fidelity_tier"]) for record in payload["cases"]}


def metric_value(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def headline_metrics(metrics: dict[str, Any], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key in keys:
        value = metric_value(metrics, key)
        if value is None:
            continue
        out.append({"name": key, "value": value, "objective": "min"})
    return out


def read_log_tail(path: Path, *, n_lines: int = 20) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n_lines:])


def run_case(
    spec,
    *,
    seed: int,
    profile: str,
    plots: bool,
    output_dir: Path,
    python_exe: str,
    extra_env: dict[str, str],
    fidelity_tiers: dict[str, str],
) -> dict[str, Any]:
    logs_dir = output_dir / "logs"
    summaries_dir = output_dir / "summaries"
    logs_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    started_at = now_utc()
    started_epoch = time.time()
    started_mono = time.perf_counter()

    log_path = logs_dir / f"{spec.slug}_seed{seed}.log"
    copied_summary_path = summaries_dir / f"{spec.slug}_seed{seed}.json"
    cmd = [python_exe, str(spec.script_path)]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env[f"{spec.env_prefix}_SEED"] = str(seed)
    env["PINNACLE_SUMMARY_PATH"] = str(copied_summary_path)
    env.update(profile_env(spec.env_prefix, profile, plots=plots))
    env.update(extra_env)

    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# case={spec.case_name}\n")
        handle.write(f"# seed={seed}\n")
        handle.write(f"# profile={profile}\n")
        handle.write(f"# command={' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )

    finished_at = now_utc()
    process_wall_s = time.perf_counter() - started_mono

    summary_payload: dict[str, Any] | None = None
    summary_error: str | None = None
    summary_available = False
    if proc.returncode == 0 and copied_summary_path.exists():
        summary_mtime = copied_summary_path.stat().st_mtime
        if summary_mtime >= started_epoch - 1.0:
            summary_available = True

    if summary_available:
        try:
            summary_payload = json.loads(copied_summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            summary_error = f"Failed to parse summary JSON: {exc}"
    elif proc.returncode == 0:
        summary_error = f"Run exited 0 but did not produce a fresh summary at {copied_summary_path}"

    metrics = {}
    if summary_payload is not None:
        metrics = summary_payload.get("metrics", {})

    primary_metric = {
        "name": spec.primary_metric,
        "value": metric_value(metrics, spec.primary_metric),
        "objective": "min",
    }

    status = "ok"
    error = None
    if proc.returncode != 0:
        status = "failed"
        error = f"Child process exited with return code {proc.returncode}."
    elif summary_error is not None:
        status = "missing_summary"
        error = summary_error

    result = {
        "case_name": spec.case_name,
        "case_slug": spec.slug,
        "script": relpath_str(spec.script_path),
        "env_prefix": spec.env_prefix,
        "seed": seed,
        "profile": profile,
        "status": status,
        "returncode": int(proc.returncode),
        "started_at_utc": isoformat_z(started_at),
        "finished_at_utc": isoformat_z(finished_at),
        "process_wall_s": float(process_wall_s),
        "log_path": relpath_str(log_path),
        "summary_source_path": relpath_str(copied_summary_path),
        "copied_summary_path": None if summary_payload is None else relpath_str(copied_summary_path),
        "fidelity_tier": fidelity_tiers.get(spec.case_name),
        "fidelity": None if summary_payload is None else summary_payload.get("fidelity"),
        "device": None if summary_payload is None else summary_payload.get("device"),
        "parameter_count": None if summary_payload is None else summary_payload.get("parameter_count"),
        "reported_wall_s": None if summary_payload is None else summary_payload.get("wall_s"),
        "final_loss": metric_value(metrics, "final_loss"),
        "primary_metric": primary_metric,
        "headline_metrics": headline_metrics(metrics, spec.headline_metrics),
        "error": error,
        "log_tail": read_log_tail(log_path),
        "raw_summary": summary_payload,
    }
    return result


def aggregate_case_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[str(run["case_name"])].append(run)

    rows: list[dict[str, Any]] = []
    for case_name in sorted(grouped):
        case_runs = grouped[case_name]
        primary_name = str(case_runs[0]["primary_metric"]["name"])
        ok_values = [
            float(run["primary_metric"]["value"])
            for run in case_runs
            if run["status"] == "ok" and run["primary_metric"]["value"] is not None
        ]
        rows.append(
            {
                "case_name": case_name,
                "case_slug": case_runs[0]["case_slug"],
                "fidelity_tier": case_runs[0]["fidelity_tier"],
                "run_count": len(case_runs),
                "ok_count": sum(run["status"] == "ok" for run in case_runs),
                "failed_count": sum(run["status"] != "ok" for run in case_runs),
                "primary_metric_name": primary_name,
                "primary_metric_mean": None if not ok_values else sum(ok_values) / len(ok_values),
                "primary_metric_min": None if not ok_values else min(ok_values),
                "primary_metric_max": None if not ok_values else max(ok_values),
                "mean_process_wall_s": sum(float(run["process_wall_s"]) for run in case_runs) / len(case_runs),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_markdown(bundle: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# PINNacle Benchmark Results")
    lines.append("")
    lines.append(f"- Schema version: `{bundle['schema_version']}`")
    lines.append(f"- Generated at: `{bundle['generated_at_utc']}`")
    lines.append(f"- Profile: `{bundle['profile']}`")
    lines.append(f"- Seeds: `{', '.join(str(seed) for seed in bundle['seeds'])}`")
    lines.append(f"- Requested cases: `{', '.join(bundle['requested_cases'])}`")
    lines.append(f"- Successful runs: `{bundle['aggregate']['status_counts'].get('ok', 0)}/{bundle['aggregate']['run_count']}`")
    lines.append("")
    lines.append("## Per-Case Summary")
    lines.append("")
    lines.append("| Case | Tier | OK/Total | Primary metric | Mean | Min | Mean wall s |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in bundle["aggregate"]["case_rows"]:
        mean_val = row["primary_metric_mean"]
        min_val = row["primary_metric_min"]
        lines.append(
            f"| {row['case_name']} | `{row['fidelity_tier']}` | "
            f"{row['ok_count']}/{row['run_count']} | `{row['primary_metric_name']}` | "
            f"{'n/a' if mean_val is None else f'{mean_val:.6e}'} | "
            f"{'n/a' if min_val is None else f'{min_val:.6e}'} | "
            f"{row['mean_process_wall_s']:.2f} |"
        )
    failed = [run for run in bundle["runs"] if run["status"] != "ok"]
    if failed:
        lines.append("")
        lines.append("## Failures")
        lines.append("")
        for run in failed:
            lines.append(f"- `{run['case_name']}` seed `{run['seed']}`: {run['error']}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if args.list_cases:
        for spec in CASE_SPECS:
            print(f"{spec.case_name:12s}  {spec.script_name:24s}  {spec.primary_metric}")
        return 0

    cases = resolve_cases(args.cases or ["all"])
    seeds = args.seeds or [42]
    extra_env = parse_extra_env(args.extra_env)

    if args.dry_run:
        for spec in cases:
            for seed in seeds:
                print(f"{spec.case_name}  seed={seed}  profile={args.profile}  script={spec.script_name}")
        return 0

    started = now_utc()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = DEFAULT_RUNS_DIR / timestamp_slug(started)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    fidelity_tiers = load_fidelity_tiers()

    runs: list[dict[str, Any]] = []
    for spec in cases:
        for seed in seeds:
            print(f"[run_benchmark] case={spec.case_name} seed={seed} profile={args.profile}")
            result = run_case(
                spec,
                seed=seed,
                profile=args.profile,
                plots=args.plots,
                output_dir=output_dir,
                python_exe=args.python,
                extra_env=extra_env,
                fidelity_tiers=fidelity_tiers,
            )
            runs.append(result)
            primary_value = result["primary_metric"]["value"]
            if primary_value is None:
                metric_txt = "n/a"
            else:
                metric_txt = f"{primary_value:.6e}"
            print(
                f"[run_benchmark] status={result['status']} "
                f"metric={result['primary_metric']['name']}:{metric_txt} "
                f"log={result['log_path']}"
            )
            if args.fail_fast and result["status"] != "ok":
                break
        if args.fail_fast and runs and runs[-1]["status"] != "ok":
            break

    finished = now_utc()
    status_counts = Counter(str(run["status"]) for run in runs)
    case_rows = aggregate_case_rows(runs)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": isoformat_z(finished),
        "started_at_utc": isoformat_z(started),
        "profile": args.profile,
        "seeds": seeds,
        "requested_cases": [spec.case_name for spec in cases],
        "runner": {
            "script": relpath_str(Path(__file__).resolve()),
            "python": args.python,
            "repo_root": relpath_str(REPO_ROOT),
            "output_dir": relpath_str(output_dir),
        },
        "aggregate": {
            "run_count": len(runs),
            "case_count": len({run["case_name"] for run in runs}),
            "status_counts": dict(status_counts),
            "case_rows": case_rows,
        },
        "runs": runs,
    }

    write_summary(output_dir / "benchmark_results.json", bundle)
    write_csv(
        output_dir / "benchmark_results.csv",
        [
            {
                "case_name": run["case_name"],
                "case_slug": run["case_slug"],
                "seed": run["seed"],
                "profile": run["profile"],
                "status": run["status"],
                "fidelity_tier": run["fidelity_tier"],
                "fidelity": run["fidelity"],
                "primary_metric_name": run["primary_metric"]["name"],
                "primary_metric_value": run["primary_metric"]["value"],
                "final_loss": run["final_loss"],
                "process_wall_s": run["process_wall_s"],
                "reported_wall_s": run["reported_wall_s"],
                "parameter_count": run["parameter_count"],
                "device": run["device"],
                "returncode": run["returncode"],
                "log_path": run["log_path"],
                "copied_summary_path": run["copied_summary_path"],
            }
            for run in runs
        ],
        fieldnames=[
            "case_name",
            "case_slug",
            "seed",
            "profile",
            "status",
            "fidelity_tier",
            "fidelity",
            "primary_metric_name",
            "primary_metric_value",
            "final_loss",
            "process_wall_s",
            "reported_wall_s",
            "parameter_count",
            "device",
            "returncode",
            "log_path",
            "copied_summary_path",
        ],
    )
    (output_dir / "benchmark_results.md").write_text(render_markdown(bundle), encoding="utf-8")

    print(f"[run_benchmark] wrote {output_dir / 'benchmark_results.json'}")
    print(f"[run_benchmark] wrote {output_dir / 'benchmark_results.csv'}")
    print(f"[run_benchmark] wrote {output_dir / 'benchmark_results.md'}")
    return 0 if status_counts.get("failed", 0) == 0 and status_counts.get("missing_summary", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
