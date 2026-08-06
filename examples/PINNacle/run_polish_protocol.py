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

from benchmark_registry import EXAMPLE_DIR, REPO_ROOT, profile_env
from common import write_summary
from fidelity_audit import build_payload as build_fidelity_payload
from polish_registry import POLISH_SPECS, resolve_polish_specs

SCHEMA_VERSION = "1.0"
DEFAULT_OUTPUT_ROOT = EXAMPLE_DIR / "runs" / "polish_protocol"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "Run the PINNacle Adam-continue vs Adam->LM polish protocol.")
    parser.add_argument("cases", nargs="*", help="Protocol-capable case names or 'all' (default).")
    parser.add_argument("--profile", choices=("smoke", "dev", "full"), default="dev")
    parser.add_argument("--seed", dest="seeds", action="append", type=int, help="Seed to run. Repeatable; default: 42.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--prefix-epochs", type=int, default=None, help="Override Adam prefix epochs for every case.")
    parser.add_argument("--continue-epochs", type=int, default=None, help="Override Adam-continue epochs for every case.")
    parser.add_argument("--lm-epochs", type=int, default=None, help="Override LM polish epochs for every case.")
    parser.add_argument("--env", dest="extra_env", action="append", default=[], metavar="KEY=VALUE")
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


def metric_value(mapping: dict[str, Any] | None, key: str) -> float | None:
    if mapping is None:
        return None
    value = mapping.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def list_cases() -> int:
    for spec in POLISH_SPECS:
        print(
            f"{spec.case_name:12s}  "
            f"adam_prefix={spec.adam_prefix_epochs:4d}  "
            f"adam_continue={spec.adam_continue_epochs:4d}  "
            f"lm_polish={spec.lm_polish_epochs:4d}"
        )
    return 0


def run_case(
    case_spec,
    protocol_spec,
    *,
    seed: int,
    profile: str,
    plots: bool,
    output_dir: Path,
    python_exe: str,
    prefix_epochs: int | None,
    continue_epochs: int | None,
    lm_epochs: int | None,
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

    log_path = logs_dir / f"{case_spec.slug}_seed{seed}.log"
    summary_path = summaries_dir / f"{case_spec.slug}_seed{seed}.json"
    cmd = [python_exe, str(case_spec.script_path)]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PINNACLE_SUMMARY_PATH"] = str(summary_path)
    env[f"{case_spec.env_prefix}_SEED"] = str(seed)
    env.update(profile_env(case_spec.env_prefix, profile, plots=plots))
    env[f"{case_spec.env_prefix}_OPT_SCHEDULE"] = "adam_compare"
    env[f"{case_spec.env_prefix}_ADAM_EPOCHS"] = str(
        protocol_spec.adam_prefix_epochs if prefix_epochs is None else prefix_epochs
    )
    env[f"{case_spec.env_prefix}_ADAM_COMPARE_EPOCHS"] = str(
        protocol_spec.adam_continue_epochs if continue_epochs is None else continue_epochs
    )
    env[f"{case_spec.env_prefix}_LM_EPOCHS"] = str(
        protocol_spec.lm_polish_epochs if lm_epochs is None else lm_epochs
    )
    if protocol_spec.env_overrides:
        env.update(protocol_spec.env_overrides)
    env.update(extra_env)

    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# case={case_spec.case_name}\n")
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
    if proc.returncode == 0 and summary_path.exists() and summary_path.stat().st_mtime >= started_epoch - 1.0:
        try:
            summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            summary_error = f"Failed to parse summary JSON: {exc}"
    elif proc.returncode == 0:
        summary_error = f"Run exited 0 but did not produce a fresh summary at {summary_path}"

    protocol = None if summary_payload is None else summary_payload.get("protocol")
    status = "ok"
    error = None
    if proc.returncode != 0:
        status = "failed"
        error = f"Child process exited with return code {proc.returncode}."
    elif summary_error is not None:
        status = "missing_summary"
        error = summary_error
    elif not isinstance(protocol, dict):
        status = "missing_protocol"
        error = "Summary did not contain a protocol section."

    primary_metric_name = str(case_spec.primary_metric)
    if isinstance(protocol, dict):
        primary_metric_name = str(protocol.get("primary_metric_name") or primary_metric_name)

    def branch_metrics(branch: str) -> dict[str, Any] | None:
        if not isinstance(protocol, dict):
            return None
        payload = protocol.get(branch)
        if not isinstance(payload, dict):
            return None
        metrics = payload.get("metrics")
        return metrics if isinstance(metrics, dict) else None

    adam_prefix_metrics = branch_metrics("adam_prefix")
    adam_continue_metrics = branch_metrics("adam_continue")
    adam_lm_metrics = branch_metrics("adam_lm")
    adam_continue_primary = metric_value(adam_continue_metrics, primary_metric_name)
    adam_lm_primary = metric_value(adam_lm_metrics, primary_metric_name)
    ratio = None
    if adam_continue_primary is not None and adam_continue_primary > 0.0 and adam_lm_primary is not None:
        ratio = adam_lm_primary / adam_continue_primary

    return {
        "case_name": case_spec.case_name,
        "case_slug": case_spec.slug,
        "seed": seed,
        "profile": profile,
        "status": status,
        "error": error,
        "returncode": int(proc.returncode),
        "started_at_utc": isoformat_z(started_at),
        "finished_at_utc": isoformat_z(finished_at),
        "process_wall_s": float(process_wall_s),
        "log_path": relpath_str(log_path),
        "summary_path": None if summary_payload is None else relpath_str(summary_path),
        "fidelity_tier": fidelity_tiers.get(case_spec.case_name),
        "primary_metric_name": primary_metric_name,
        "adam_prefix_primary": metric_value(adam_prefix_metrics, primary_metric_name),
        "adam_continue_primary": adam_continue_primary,
        "adam_lm_primary": adam_lm_primary,
        "adam_lm_vs_continue_ratio": ratio,
        "adam_prefix_wall_s": None if not isinstance(protocol, dict) else protocol.get("adam_prefix", {}).get("wall_s"),
        "adam_continue_wall_s": None if not isinstance(protocol, dict) else protocol.get("adam_continue", {}).get("wall_s"),
        "adam_lm_wall_s": None if not isinstance(protocol, dict) else protocol.get("adam_lm", {}).get("wall_s"),
        "raw_summary": summary_payload,
    }


def aggregate_case_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[str(run["case_name"])].append(run)

    rows: list[dict[str, Any]] = []
    for case_name in sorted(grouped):
        case_runs = grouped[case_name]
        ok_runs = [run for run in case_runs if run["status"] == "ok"]

        def mean_of(key: str) -> float | None:
            values = [float(run[key]) for run in ok_runs if isinstance(run.get(key), (int, float))]
            return None if not values else sum(values) / len(values)

        better = sum(
            (
                isinstance(run.get("adam_lm_vs_continue_ratio"), (int, float))
                and float(run["adam_lm_vs_continue_ratio"]) < 1.0
            )
            for run in ok_runs
        )
        rows.append(
            {
                "case_name": case_name,
                "case_slug": case_runs[0]["case_slug"],
                "fidelity_tier": case_runs[0]["fidelity_tier"],
                "primary_metric_name": case_runs[0]["primary_metric_name"],
                "run_count": len(case_runs),
                "ok_count": len(ok_runs),
                "adam_prefix_mean": mean_of("adam_prefix_primary"),
                "adam_continue_mean": mean_of("adam_continue_primary"),
                "adam_lm_mean": mean_of("adam_lm_primary"),
                "adam_lm_vs_continue_mean_ratio": mean_of("adam_lm_vs_continue_ratio"),
                "lm_better_count": better,
                "mean_process_wall_s": mean_of("process_wall_s"),
            }
        )
    return rows


def render_markdown(bundle: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# PINNacle Polish Protocol Results")
    lines.append("")
    lines.append(f"- Schema version: `{bundle['schema_version']}`")
    lines.append(f"- Generated at: `{bundle['generated_at_utc']}`")
    lines.append(f"- Profile: `{bundle['profile']}`")
    lines.append(f"- Seeds: `{', '.join(str(seed) for seed in bundle['seeds'])}`")
    lines.append("- Protocol: `same Adam prefix checkpoint, then Adam-continue vs Adam->LM polish`")
    lines.append(f"- Requested cases: `{', '.join(bundle['requested_cases'])}`")
    lines.append("")
    lines.append("## Per-Case Summary")
    lines.append("")
    lines.append("| Case | Tier | OK/Total | Metric | Adam prefix | Adam continue | Adam->LM | LM/Continue | LM better seeds |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in bundle["aggregate"]["case_rows"]:
        def fmt(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.6e}"

        lines.append(
            f"| {row['case_name']} | `{row['fidelity_tier']}` | {row['ok_count']}/{row['run_count']} | "
            f"`{row['primary_metric_name']}` | {fmt(row['adam_prefix_mean'])} | {fmt(row['adam_continue_mean'])} | "
            f"{fmt(row['adam_lm_mean'])} | {fmt(row['adam_lm_vs_continue_mean_ratio'])} | "
            f"{row['lm_better_count']}/{row['ok_count']} |"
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


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    if args.list_cases:
        return list_cases()

    cases = resolve_polish_specs(args.cases or ["all"])
    seeds = args.seeds or [42]
    extra_env = parse_extra_env(args.extra_env)

    if args.dry_run:
        for case_spec, polish_spec in cases:
            prefix = polish_spec.adam_prefix_epochs if args.prefix_epochs is None else args.prefix_epochs
            cont = polish_spec.adam_continue_epochs if args.continue_epochs is None else args.continue_epochs
            lm = polish_spec.lm_polish_epochs if args.lm_epochs is None else args.lm_epochs
            for seed in seeds:
                print(f"{case_spec.case_name} seed={seed} prefix={prefix} continue={cont} lm={lm}")
        return 0

    started = now_utc()
    output_dir = (args.output_dir or (DEFAULT_OUTPUT_ROOT / timestamp_slug(started))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fidelity_tiers = load_fidelity_tiers()

    runs: list[dict[str, Any]] = []
    for case_spec, polish_spec in cases:
        for seed in seeds:
            print(f"[run_polish_protocol] case={case_spec.case_name} seed={seed} profile={args.profile}")
            result = run_case(
                case_spec,
                polish_spec,
                seed=seed,
                profile=args.profile,
                plots=args.plots,
                output_dir=output_dir,
                python_exe=args.python,
                prefix_epochs=args.prefix_epochs,
                continue_epochs=args.continue_epochs,
                lm_epochs=args.lm_epochs,
                extra_env=extra_env,
                fidelity_tiers=fidelity_tiers,
            )
            runs.append(result)
            ratio = result["adam_lm_vs_continue_ratio"]
            ratio_txt = "n/a" if ratio is None else f"{ratio:.6e}"
            print(
                f"[run_polish_protocol] status={result['status']} "
                f"{result['primary_metric_name']} ratio_lm_vs_continue={ratio_txt} "
                f"log={result['log_path']}"
            )

    finished = now_utc()
    status_counts = Counter(str(run["status"]) for run in runs)
    case_rows = aggregate_case_rows(runs)
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": isoformat_z(finished),
        "started_at_utc": isoformat_z(started),
        "profile": args.profile,
        "seeds": seeds,
        "requested_cases": [case_spec.case_name for case_spec, _ in cases],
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

    write_summary(output_dir / "polish_protocol_results.json", bundle)
    write_csv(
        output_dir / "polish_protocol_results.csv",
        [
            {
                "case_name": run["case_name"],
                "case_slug": run["case_slug"],
                "seed": run["seed"],
                "profile": run["profile"],
                "status": run["status"],
                "fidelity_tier": run["fidelity_tier"],
                "primary_metric_name": run["primary_metric_name"],
                "adam_prefix_primary": run["adam_prefix_primary"],
                "adam_continue_primary": run["adam_continue_primary"],
                "adam_lm_primary": run["adam_lm_primary"],
                "adam_lm_vs_continue_ratio": run["adam_lm_vs_continue_ratio"],
                "process_wall_s": run["process_wall_s"],
                "adam_prefix_wall_s": run["adam_prefix_wall_s"],
                "adam_continue_wall_s": run["adam_continue_wall_s"],
                "adam_lm_wall_s": run["adam_lm_wall_s"],
                "log_path": run["log_path"],
                "summary_path": run["summary_path"],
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
            "primary_metric_name",
            "adam_prefix_primary",
            "adam_continue_primary",
            "adam_lm_primary",
            "adam_lm_vs_continue_ratio",
            "process_wall_s",
            "adam_prefix_wall_s",
            "adam_continue_wall_s",
            "adam_lm_wall_s",
            "log_path",
            "summary_path",
        ],
    )
    (output_dir / "polish_protocol_results.md").write_text(render_markdown(bundle), encoding="utf-8")
    print(f"[run_polish_protocol] wrote {output_dir / 'polish_protocol_results.json'}")
    print(f"[run_polish_protocol] wrote {output_dir / 'polish_protocol_results.csv'}")
    print(f"[run_polish_protocol] wrote {output_dir / 'polish_protocol_results.md'}")
    return 0 if status_counts.get("failed", 0) == 0 and status_counts.get("missing_summary", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
