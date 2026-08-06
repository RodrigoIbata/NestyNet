# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from fidelity_audit import build_payload as build_fidelity_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__ or "Build a draft PINNacle writeup from benchmark bundles.")
    parser.add_argument(
        "--benchmark-bundle",
        type=Path,
        required=True,
        help="Path to benchmark_results.json from run_benchmark.py.",
    )
    parser.add_argument(
        "--ablation-bundle",
        type=Path,
        required=False,
        help="Optional path to ablation_results.json from run_ablations.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "WRITEUP_DRAFT.md",
        help="Markdown output path.",
    )
    return parser.parse_args()


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_benchmark_section(bundle: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    agg = bundle["aggregate"]
    lines.append("## Main Benchmark Results")
    lines.append("")
    lines.append(
        f"The current benchmark bundle used here is profile `{bundle['profile']}` with seeds "
        f"`{', '.join(str(seed) for seed in bundle['seeds'])}` across "
        f"`{agg['case_count']}` cases and `{agg['run_count']}` child runs."
    )
    lines.append("")
    lines.append("| Case | Tier | Primary metric | Mean | Min |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in agg["case_rows"]:
        mean_val = row["primary_metric_mean"]
        min_val = row["primary_metric_min"]
        lines.append(
            f"| {row['case_name']} | `{row['fidelity_tier']}` | `{row['primary_metric_name']}` | "
            f"{'n/a' if mean_val is None else f'{mean_val:.6e}'} | "
            f"{'n/a' if min_val is None else f'{min_val:.6e}'} |"
        )
    lines.append("")
    return lines


def render_ablation_section(bundle: dict[str, Any] | None) -> list[str]:
    lines: list[str] = []
    lines.append("## Ablations")
    lines.append("")
    if bundle is None:
        lines.append("No ablation bundle was provided to the draft generator.")
        lines.append("")
        return lines
    for study in bundle["studies"]:
        lines.append(f"### {study['label']}")
        lines.append("")
        lines.append(study["description"])
        lines.append("")
        if study["status"] == "blocked":
            lines.append(f"Blocked: {study['blocked_reason']}")
            lines.append("")
            continue
        if not study["variant_rows"]:
            lines.append("No completed comparisons were available for this study.")
            lines.append("")
            continue
        baseline_best = True
        best_row = None
        for row in study["variant_rows"]:
            geo = row["geometric_mean_ratio_vs_baseline"]
            if geo is not None and (best_row is None or geo < best_row["geometric_mean_ratio_vs_baseline"]):
                best_row = row
            if geo is not None and geo < 1.0:
                baseline_best = False
        if best_row is not None:
            if baseline_best:
                lines.append(
                    f"Baseline remained strongest in this study; no non-baseline variant achieved a "
                    f"geometric-mean ratio below `1.0`. The closest challenger was "
                    f"`{best_row['variant_id']}` at "
                    f"`{best_row['geometric_mean_ratio_vs_baseline']:.4f}`."
                )
            else:
                lines.append(
                    f"The strongest non-baseline variant was `{best_row['variant_id']}`, with "
                    f"geometric-mean ratio `{best_row['geometric_mean_ratio_vs_baseline']:.4f}` "
                    f"against the baseline primary metric."
                )
            lines.append("")
        lines.append("| Variant | Geomean ratio vs baseline | Better | Worse |")
        lines.append("| --- | --- | --- | --- |")
        for row in study["variant_rows"]:
            geo = row["geometric_mean_ratio_vs_baseline"]
            lines.append(
                f"| `{row['variant_id']}` | {'n/a' if geo is None else f'{geo:.4f}'} | "
                f"{row['better_count']} | {row['worse_count']} |"
            )
        lines.append("")
    return lines


def render_limitations_section(fidelity_payload: dict[str, Any], benchmark_bundle: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    counts = fidelity_payload["summary"]["fidelity_tiers"]
    failed = benchmark_bundle["aggregate"]["status_counts"].get("failed", 0)
    missing = benchmark_bundle["aggregate"]["status_counts"].get("missing_summary", 0)
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        f"The current fidelity audit still reports `{counts.get('exact', 0)}` exact cases, "
        f"`{counts.get('near_exact', 0)}` near-exact cases, and "
        f"`{counts.get('surrogate', 0)}` surrogate cases."
    )
    lines.append(
        "Any benchmark claim should therefore distinguish clearly between full benchmark coverage "
        "and exact official-definition fidelity."
    )
    if failed or missing:
        lines.append(
            f"The benchmark bundle also contains `{failed}` failed runs and `{missing}` runs with missing summaries; "
            "those must be resolved before using the bundle as the final headline result table."
        )
    lines.append(
        "A paired analytic-vs-autograd ablation for coupled-system cases is still blocked by missing within-case "
        "dual implementations."
    )
    lines.append("")
    return lines


def main() -> int:
    args = parse_args()
    benchmark_bundle = load_json(args.benchmark_bundle)
    if benchmark_bundle is None:
        raise FileNotFoundError(args.benchmark_bundle)
    ablation_bundle = load_json(args.ablation_bundle)
    fidelity_payload = build_fidelity_payload()

    lines: list[str] = []
    lines.append("# PINNacle Writeup Draft")
    lines.append("")
    lines.append("This draft is generated from local benchmark artifacts. Tighten the prose and replace any placeholder wording before using it in a submission.")
    lines.append("")
    lines.append("## Status")
    lines.append("")
    lines.append(
        f"The benchmark bundle was generated from profile `{benchmark_bundle['profile']}` with seeds "
        f"`{', '.join(str(seed) for seed in benchmark_bundle['seeds'])}`."
    )
    lines.append(
        f"The current fidelity sweep classifies `{fidelity_payload['summary']['fidelity_tiers'].get('exact', 0)}` cases as exact, "
        f"`{fidelity_payload['summary']['fidelity_tiers'].get('near_exact', 0)}` as near-exact, and "
        f"`{fidelity_payload['summary']['fidelity_tiers'].get('surrogate', 0)}` as surrogate."
    )
    lines.append("")
    lines.extend(render_benchmark_section(benchmark_bundle))
    lines.extend(render_ablation_section(ablation_bundle))
    lines.extend(render_limitations_section(fidelity_payload, benchmark_bundle))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"[build_writeup_draft] wrote {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
