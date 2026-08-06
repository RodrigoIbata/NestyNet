# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Benchmark matrix for examples/fitting/fit_ras_clustering.py."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PATH = ROOT / "examples" / "fitting" / "fit_ras_clustering.py"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("PYTHONNOUSERSITE", "1")

import nestynet  # noqa: E402
from nestynet.utils.lm_benchmark import (  # noqa: E402
    BenchmarkCase as Case,
)
from nestynet.utils.lm_benchmark import (
    assert_local_nestynet,
    build_lm_config_from_variant,
    compute_baseline_upgraded_summary,
    default_baseline_upgraded_variants,
    emit_payload,
    emit_rows,
    load_python_module,
    patch_large_case,
    run_benchmark_cell,
)


def _assert_local_nestynet() -> None:
    assert_local_nestynet(nestynet, ROOT)


def _load_example_module():
    return load_python_module(EXAMPLE_PATH, "benchmark_fit_ras")


def _variant_matrix() -> list[dict[str, Any]]:
    return default_baseline_upgraded_variants(
        overrides_by_name={
            "baseline_full": {"segment_cluster_enable": False, "segment_cluster_log": False},
            "baseline_staged": {"segment_cluster_enable": False, "segment_cluster_log": False},
            "upgraded_full": {"segment_cluster_enable": True, "segment_cluster_log": False},
            "upgraded_staged": {"segment_cluster_enable": True, "segment_cluster_log": False},
        }
    )


def _build_cfg(variant: dict[str, Any]):
    return build_lm_config_from_variant(
        nestynet,
        variant,
        base_cfg_kwargs={
            "LM_strategy": "direct_solve",
            "spla_enable": False,
            "log_file": None,
            "log_to_console": False,
            "verbose": False,
            "iter_check": 10_000,
            "use_quadratic_extrapolation": True,
            "acceptance_probe_batches": 1,
            "acceptance_confirm_batches": 4,
            "acceptance_stage_rel_band": 0.02,
            "acceptance_full_on_accept": True,
            "acceptance_loss_cache_max_entries": 512,
        },
    )


def _run_one(example_mod, case: Case, variant: dict[str, Any]) -> dict[str, Any]:
    return run_benchmark_cell(
        setup_fn=example_mod.setup,
        case=case,
        variant=variant,
        cfg_builder=_build_cfg,
        set_case_context=lambda c: setattr(example_mod, "num_segments", int(c.num_segments)),
    )


def _compute_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return compute_baseline_upgraded_summary(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a shorter step budget for fast turnaround.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to write the final BENCH_ALL JSON payload.",
    )
    parser.add_argument(
        "--large-segments",
        type=int,
        default=0,
        help="Override the large-case segment count (0 keeps default).",
    )
    parser.add_argument(
        "--large-steps",
        type=int,
        default=0,
        help="Override the large-case step count (0 keeps default).",
    )
    args = parser.parse_args()

    _assert_local_nestynet()
    example_mod = _load_example_module()

    if args.quick:
        cases = [
            Case("small", num_segments=20, steps=8, seed=101),
            Case("medium", num_segments=80, steps=5, seed=202),
            Case("large", num_segments=120, steps=3, seed=303),
        ]
    else:
        cases = [
            Case("small", num_segments=20, steps=16, seed=101),
            Case("medium", num_segments=80, steps=10, seed=202),
            Case("large", num_segments=120, steps=6, seed=303),
        ]

    cases = patch_large_case(
        cases,
        large_segments=int(args.large_segments),
        large_steps=int(args.large_steps),
        case_name="large",
    )

    variants = _variant_matrix()
    rows: list[dict[str, Any]] = []

    print(f"LOCAL_NESTYNET {Path(nestynet.__file__).resolve()}")
    print(f"LOCAL_EXAMPLE  {EXAMPLE_PATH.resolve()}")

    for case in cases:
        for variant in variants:
            row = _run_one(example_mod, case, variant)
            rows.append(row)
            emit_rows([row])

    summary = _compute_summary(rows)
    payload = {"rows": rows, "summary": summary}
    emit_payload(payload)

    if args.json_out:
        out_path = Path(args.json_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE_JSON {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
