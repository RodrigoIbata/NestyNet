#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GateThresholds:
    min_speedup_full: float = 0.85
    min_speedup_staged: float = 0.75
    max_loss_regress_rel: float = 0.10
    max_loss_regress_abs: float = 1e-6
    max_val_loss_regress_rel: float = 0.10
    max_val_loss_regress_abs: float = 1e-6
    baseline_floor: float = 1e-12
    required_cases_min: int = 1
    required_case_names: tuple[str, ...] = ()


def _coerce_thresholds(raw: dict[str, Any] | None = None) -> GateThresholds:
    raw = dict(raw or {})
    req_names = raw.get("required_case_names", ())
    if isinstance(req_names, str):
        req_names = [req_names]
    return GateThresholds(
        min_speedup_full=float(raw.get("min_speedup_full", 0.85)),
        min_speedup_staged=float(raw.get("min_speedup_staged", 0.75)),
        max_loss_regress_rel=float(raw.get("max_loss_regress_rel", 0.10)),
        max_loss_regress_abs=float(raw.get("max_loss_regress_abs", 1e-6)),
        max_val_loss_regress_rel=float(raw.get("max_val_loss_regress_rel", 0.10)),
        max_val_loss_regress_abs=float(raw.get("max_val_loss_regress_abs", 1e-6)),
        baseline_floor=float(raw.get("baseline_floor", 1e-12)),
        required_cases_min=int(raw.get("required_cases_min", 1)),
        required_case_names=tuple(str(x) for x in req_names),
    )


def _loss_regress_ok(
    *,
    baseline: float,
    upgraded: float,
    max_rel: float,
    max_abs: float,
    baseline_floor: float,
) -> tuple[bool, float, float, float]:
    delta = float(upgraded) - float(baseline)
    denom = max(float(abs(baseline)), float(baseline_floor))
    rel = delta / denom
    allowed = float(max_abs) + float(max_rel) * denom
    ok = bool(delta <= allowed)
    return ok, delta, rel, allowed


def evaluate_payload(payload: dict[str, Any], thresholds: GateThresholds) -> tuple[list[str], list[str]]:
    rows = payload.get("rows", [])
    if not isinstance(rows, list):
        return [], ["Payload key 'rows' must be a list"]

    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        case = str(row.get("case", ""))
        variant = str(row.get("variant", ""))
        if not case or not variant:
            continue
        by_case.setdefault(case, {})[variant] = row

    errors: list[str] = []
    reports: list[str] = []

    if len(by_case) < int(thresholds.required_cases_min):
        errors.append(
            f"Found {len(by_case)} benchmark case(s), expected at least {int(thresholds.required_cases_min)}."
        )
    for case_name in thresholds.required_case_names:
        if case_name not in by_case:
            errors.append(f"Missing required benchmark case '{case_name}'.")

    for case, table in sorted(by_case.items()):
        missing = [
            v
            for v in ("baseline_full", "upgraded_full", "baseline_staged", "upgraded_staged")
            if v not in table
        ]
        if missing:
            errors.append(f"[{case}] Missing required variant rows: {', '.join(missing)}")
            continue

        bf = table["baseline_full"]
        uf = table["upgraded_full"]
        bs = table["baseline_staged"]
        us = table["upgraded_staged"]

        try:
            spd_full = float(bf["sec_per_step"]) / max(1e-12, float(uf["sec_per_step"]))
            spd_staged = float(bs["sec_per_step"]) / max(1e-12, float(us["sec_per_step"]))
            lf_ok, lf_delta, lf_rel, lf_allow = _loss_regress_ok(
                baseline=float(bf["final_loss"]),
                upgraded=float(uf["final_loss"]),
                max_rel=float(thresholds.max_loss_regress_rel),
                max_abs=float(thresholds.max_loss_regress_abs),
                baseline_floor=float(thresholds.baseline_floor),
            )
            ls_ok, ls_delta, ls_rel, ls_allow = _loss_regress_ok(
                baseline=float(bs["final_loss"]),
                upgraded=float(us["final_loss"]),
                max_rel=float(thresholds.max_loss_regress_rel),
                max_abs=float(thresholds.max_loss_regress_abs),
                baseline_floor=float(thresholds.baseline_floor),
            )
            vf_ok, vf_delta, vf_rel, vf_allow = _loss_regress_ok(
                baseline=float(bf["final_val_loss"]),
                upgraded=float(uf["final_val_loss"]),
                max_rel=float(thresholds.max_val_loss_regress_rel),
                max_abs=float(thresholds.max_val_loss_regress_abs),
                baseline_floor=float(thresholds.baseline_floor),
            )
            vs_ok, vs_delta, vs_rel, vs_allow = _loss_regress_ok(
                baseline=float(bs["final_val_loss"]),
                upgraded=float(us["final_val_loss"]),
                max_rel=float(thresholds.max_val_loss_regress_rel),
                max_abs=float(thresholds.max_val_loss_regress_abs),
                baseline_floor=float(thresholds.baseline_floor),
            )
        except Exception as exc:
            errors.append(f"[{case}] Failed to parse numeric benchmark fields: {exc}")
            continue

        if not math.isfinite(spd_full) or not math.isfinite(spd_staged):
            errors.append(f"[{case}] Non-finite speedup metric(s): full={spd_full}, staged={spd_staged}")
            continue

        reports.append(
            f"[{case}] speedup_full={spd_full:.4f}, speedup_staged={spd_staged:.4f}, "
            f"loss_delta_full={lf_delta:.6g} (rel={lf_rel:.4f}), "
            f"loss_delta_staged={ls_delta:.6g} (rel={ls_rel:.4f}), "
            f"val_loss_delta_full={vf_delta:.6g} (rel={vf_rel:.4f}), "
            f"val_loss_delta_staged={vs_delta:.6g} (rel={vs_rel:.4f})"
        )

        if spd_full < float(thresholds.min_speedup_full):
            errors.append(
                f"[{case}] speedup_full={spd_full:.4f} < min_speedup_full={float(thresholds.min_speedup_full):.4f}"
            )
        if spd_staged < float(thresholds.min_speedup_staged):
            errors.append(
                f"[{case}] speedup_staged={spd_staged:.4f} < min_speedup_staged={float(thresholds.min_speedup_staged):.4f}"
            )
        if not lf_ok:
            errors.append(
                f"[{case}] full-train loss regression too large: delta={lf_delta:.6g}, "
                f"allowed<={lf_allow:.6g} (rel_tol={float(thresholds.max_loss_regress_rel):.4f}, "
                f"abs_tol={float(thresholds.max_loss_regress_abs):.4g})"
            )
        if not ls_ok:
            errors.append(
                f"[{case}] staged-train loss regression too large: delta={ls_delta:.6g}, "
                f"allowed<={ls_allow:.6g} (rel_tol={float(thresholds.max_loss_regress_rel):.4f}, "
                f"abs_tol={float(thresholds.max_loss_regress_abs):.4g})"
            )
        if not vf_ok:
            errors.append(
                f"[{case}] full-val loss regression too large: delta={vf_delta:.6g}, "
                f"allowed<={vf_allow:.6g} (rel_tol={float(thresholds.max_val_loss_regress_rel):.4f}, "
                f"abs_tol={float(thresholds.max_val_loss_regress_abs):.4g})"
            )
        if not vs_ok:
            errors.append(
                f"[{case}] staged-val loss regression too large: delta={vs_delta:.6g}, "
                f"allowed<={vs_allow:.6g} (rel_tol={float(thresholds.max_val_loss_regress_rel):.4f}, "
                f"abs_tol={float(thresholds.max_val_loss_regress_abs):.4g})"
            )

    return reports, errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=str, required=True, help="Path to BENCH_ALL JSON payload.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON file with threshold values.")
    parser.add_argument("--label", type=str, default="benchmark", help="Label printed in logs.")
    parser.add_argument("--min-speedup-full", type=float, default=None)
    parser.add_argument("--min-speedup-staged", type=float, default=None)
    parser.add_argument("--max-loss-regress-rel", type=float, default=None)
    parser.add_argument("--max-loss-regress-abs", type=float, default=None)
    parser.add_argument("--max-val-loss-regress-rel", type=float, default=None)
    parser.add_argument("--max-val-loss-regress-abs", type=float, default=None)
    parser.add_argument("--baseline-floor", type=float, default=None)
    parser.add_argument("--required-cases-min", type=int, default=None)
    parser.add_argument(
        "--required-case",
        action="append",
        default=None,
        help="Case name that must be present. Can be passed multiple times.",
    )
    return parser.parse_args()


def _main() -> int:
    args = _parse_args()
    payload_path = Path(args.json).resolve()
    payload = json.loads(payload_path.read_text(encoding="utf-8"))

    cfg_raw: dict[str, Any] = {}
    if args.config:
        cfg_raw.update(json.loads(Path(args.config).resolve().read_text(encoding="utf-8")))

    # CLI overrides
    for key, val in (
        ("min_speedup_full", args.min_speedup_full),
        ("min_speedup_staged", args.min_speedup_staged),
        ("max_loss_regress_rel", args.max_loss_regress_rel),
        ("max_loss_regress_abs", args.max_loss_regress_abs),
        ("max_val_loss_regress_rel", args.max_val_loss_regress_rel),
        ("max_val_loss_regress_abs", args.max_val_loss_regress_abs),
        ("baseline_floor", args.baseline_floor),
        ("required_cases_min", args.required_cases_min),
    ):
        if val is not None:
            cfg_raw[key] = val
    if args.required_case is not None:
        cfg_raw["required_case_names"] = [str(x) for x in args.required_case]

    thresholds = _coerce_thresholds(cfg_raw)
    reports, errors = evaluate_payload(payload, thresholds)

    print(f"[gate] {args.label}: payload={payload_path}")
    print(f"[gate] thresholds={thresholds}")
    for line in reports:
        print(f"[gate] {line}")
    if errors:
        for line in errors:
            print(f"[gate][FAIL] {line}")
        return 1
    print("[gate][PASS] All benchmark gates satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
