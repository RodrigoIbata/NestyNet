# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Merge per-dataset noisy benchmark worker outputs into one combined result set."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.canonical_prior_errors.benchmark_aifeynman import (
    DEFAULT_VARIANTS,
    write_manifest,
    write_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=REPO_ROOT / "examples" / "canonical_prior_errors" / "results_0.01" / "workers",
        help="Directory containing per-dataset worker output directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "examples" / "canonical_prior_errors" / "results_0.01",
        help="Directory where the merged manifest/rows/summary should be written.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="aifeynman_canonical_prior_errors_benchmark",
        help="Prefix for merged output files.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=list(DEFAULT_VARIANTS),
        choices=list(DEFAULT_VARIANTS),
        help="Variant columns to include in the merged summary.",
    )
    return parser.parse_args()


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _parse_int(value: Any) -> int:
    if value in ("", None):
        return 0
    return int(value)


def _parse_float(value: Any) -> float:
    if value in ("", None):
        return 0.0
    return float(value)


def load_manifest_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append(
                {
                    "pb_id": raw["pb_id"],
                    "pb_num": _parse_int(raw["pb_num"]),
                    "dataset_stem": raw["dataset_stem"],
                    "filepath": Path(raw["filepath"]).resolve(),
                    "num_x_vars": _parse_int(raw.get("num_x_vars", 0)),
                    "num_y_vars": _parse_int(raw.get("num_y_vars", 0)),
                    "y_log_dynamic_range_decades": _parse_float(raw["y_log_dynamic_range_decades"]),
                    "excluded_high_dynamic_range": _parse_bool(raw["excluded_high_dynamic_range"]),
                    "skip_reason": raw.get("skip_reason", ""),
                }
            )
    return rows


def merge_manifest_rows(paths: list[Path]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for path in sorted(paths):
        for row in load_manifest_rows(path):
            merged[row["dataset_stem"]] = row
    return sorted(merged.values(), key=lambda row: (int(row["pb_num"]), str(row["dataset_stem"])))


def load_rows_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def merge_result_rows(paths: list[Path]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(paths):
        for row in load_rows_jsonl(path):
            key = (str(row.get("dataset_stem")), str(row.get("variant")))
            merged[key] = row
    return sorted(
        merged.values(),
        key=lambda row: (int(row.get("pb_num", 0)), str(row.get("dataset_stem", "")), str(row.get("variant", ""))),
    )


def write_rows_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_paths = sorted(args.input_root.glob(f"*/{args.output_stem}.manifest.csv"))
    rows_paths = sorted(args.input_root.glob(f"*/{args.output_stem}.rows.jsonl"))
    if not manifest_paths:
        raise FileNotFoundError(f"No worker manifest files found under {args.input_root}")
    if not rows_paths:
        raise FileNotFoundError(f"No worker rows files found under {args.input_root}")

    manifest = merge_manifest_rows(manifest_paths)
    rows = merge_result_rows(rows_paths)

    manifest_path = args.output_dir / f"{args.output_stem}.manifest.csv"
    rows_path = args.output_dir / f"{args.output_stem}.rows.jsonl"
    summary_path = args.output_dir / f"{args.output_stem}.summary.csv"

    write_manifest(manifest_path, manifest)
    write_rows_jsonl(rows_path, rows)
    write_summary(summary_path, manifest, rows, list(args.variants))

    print(f"[done] manifest: {manifest_path}")
    print(f"[done] rows: {rows_path}")
    print(f"[done] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
