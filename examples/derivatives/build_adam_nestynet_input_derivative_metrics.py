# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Build derivative-focused paper metrics for Adam-family MLPs vs NestyNet reference models.

This script is intentionally separate from build_adam_nestynet_paper_metrics.py so
that the existing 4-panel paper figure workflow remains untouched.

Metrics produced:
  - first derivatives df/dx_i
  - second derivatives d2f/dx_i2 (diagonal Hessian entries)
  - Laplacian Δf = sum_i d2f/dx_i2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from build_adam_nestynet_paper_metrics import (
        PROJECT_ROOT as _SHARED_PROJECT_ROOT,
    )
    from build_adam_nestynet_paper_metrics import (
        SCRIPT_DIR as _SHARED_SCRIPT_DIR,
    )
    from build_adam_nestynet_paper_metrics import (
        _error_metrics,
        compute_reference_stagea_acceptance,
        compute_truth_derivatives,
        discover_equations,
        load_trained_model,
        make_torch_formula,
        parse_formula_sympy,
        predict_with_derivatives,
    )
    from evaluate_derivatives import load_reference_model
except ImportError:
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        PROJECT_ROOT as _SHARED_PROJECT_ROOT,
    )
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        SCRIPT_DIR as _SHARED_SCRIPT_DIR,
    )
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        _error_metrics,
        compute_reference_stagea_acceptance,
        compute_truth_derivatives,
        discover_equations,
        load_trained_model,
        make_torch_formula,
        parse_formula_sympy,
        predict_with_derivatives,
    )
    from examples.derivatives.evaluate_derivatives import load_reference_model


SCRIPT_DIR = _SHARED_SCRIPT_DIR
PROJECT_ROOT = _SHARED_PROJECT_ROOT


def evaluate_equation(
    item: Dict[str, Path],
    *,
    max_samples: Optional[int],
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
    fractional_eps: float,
    ref_loss_acceptable_base: float,
    ref_train_points: int,
    ref_val_points: int,
    ref_asinh_sanity_factor: float,
    ref_asinh_sanity_quantile: float,
) -> List[Dict[str, object]]:
    """Compute derivative-only metrics for one equation and both model types."""
    df = pd.read_csv(item["data_path"])
    var_names = [c for c in df.columns if c.startswith("x")]
    x_all = df[var_names].to_numpy(dtype=np.float64)
    y_all = df["y"].to_numpy(dtype=np.float64)
    n_all = x_all.shape[0]

    if max_samples is not None and n_all > max_samples:
        rng = np.random.default_rng(seed + int(item["eq_num"]))
        idx = rng.choice(n_all, size=max_samples, replace=False)
        x = x_all[idx]
    else:
        x = x_all

    formula = parse_formula_sympy(item["metadata_path"])
    f_truth = make_torch_formula(formula, var_names)
    _, g_true, h_true = compute_truth_derivatives(f_truth, x, dtype=dtype, device=device)
    lap_true = h_true.sum(axis=1)

    rows: List[Dict[str, object]] = []

    adam_model, _ = load_trained_model(item["adam_path"])
    lbfgs_model = None
    if item.get("lbfgs_path") is not None:
        lbfgs_model, _ = load_trained_model(item["lbfgs_path"])
    ref = load_reference_model(str(item["reference_mod_path"]), device=device, dtype=dtype)
    nestynet_model = ref["model"]
    transform_forward = ref.get("transform_forward", None)

    ref_accept = compute_reference_stagea_acceptance(
        ref,
        x_all,
        y_all,
        ref_loss_acceptable_base=ref_loss_acceptable_base,
        ref_train_points=ref_train_points,
        ref_val_points=ref_val_points,
        ref_asinh_sanity_factor=ref_asinh_sanity_factor,
        ref_asinh_sanity_quantile=ref_asinh_sanity_quantile,
        dtype=dtype,
        device=device,
    )

    model_specs = [
        ("adam", adam_model, None),
    ]
    if lbfgs_model is not None:
        model_specs.append(("adam_lbfgs", lbfgs_model, None))
    model_specs.append(("nestynet", nestynet_model, transform_forward))

    for model_type, model, tfwd in model_specs:
        _, g_pred, h_pred = predict_with_derivatives(
            model,
            x,
            transform_forward=tfwd,
            dtype=dtype,
            device=device,
        )
        lap_pred = h_pred.sum(axis=1)

        for i, vn in enumerate(var_names):
            m1 = _error_metrics(g_pred[:, i], g_true[:, i], fractional_eps=fractional_eps)
            rows.append(
                {
                    "equation": item["equation"],
                    "data_stem": item["data_stem"],
                    "eq_num": item["eq_num"],
                    "model_type": model_type,
                    "metric_kind": "derivative1",
                    "derivative_order": 1,
                    "variable": vn,
                    **ref_accept,
                    **m1,
                }
            )

            m2 = _error_metrics(h_pred[:, i], h_true[:, i], fractional_eps=fractional_eps)
            rows.append(
                {
                    "equation": item["equation"],
                    "data_stem": item["data_stem"],
                    "eq_num": item["eq_num"],
                    "model_type": model_type,
                    "metric_kind": "derivative2",
                    "derivative_order": 2,
                    "variable": vn,
                    **ref_accept,
                    **m2,
                }
            )

        m_lap = _error_metrics(lap_pred, lap_true, fractional_eps=fractional_eps)
        rows.append(
            {
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "model_type": model_type,
                "metric_kind": "laplacian",
                "derivative_order": 2,
                "variable": "laplacian",
                **ref_accept,
                **m_lap,
            }
        )

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Adam vs NestyNet input-derivative metrics (f', f'', Laplacian)."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str((PROJECT_ROOT / "data").resolve()),
        help="Directory containing AI Feynman data/metadata files.",
    )
    parser.add_argument(
        "--adam_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models").resolve()),
        help="Directory containing Adam MLP checkpoints (*_adam.pt).",
    )
    parser.add_argument(
        "--lbfgs_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models_lbfgs").resolve()),
        help="Directory containing Adam+L-BFGS MLP checkpoints (*_adam_lbfgs.pt).",
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "nestynet_models").resolve()),
        help="Directory containing the native Paper I NestyNet .pth checkpoints.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str((SCRIPT_DIR / "results" / "adam_vs_nestynet_input_derivative_metrics.csv").resolve()),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--max_equations",
        type=int,
        default=None,
        help="Optional limit on number of equations.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=20000,
        help="Max samples per equation (None to use full dataset).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fractional_eps",
        type=float,
        default=1e-12,
        help="Denominator floor for fractional error: |pred-true|/max(|true|, eps).",
    )
    parser.add_argument(
        "--ref_loss_acceptable_base",
        type=float,
        default=1e-3,
        help="Base loss_acceptable used to reconstruct Stage-A acceptance from reference model metadata.",
    )
    parser.add_argument(
        "--ref_train_points",
        type=int,
        default=2000,
        help="Number of leading samples used for reconstructed Stage-A train MAD scaling.",
    )
    parser.add_argument(
        "--ref_val_points",
        type=int,
        default=2000,
        help="Number of trailing samples used for reconstructed Stage-A validation checks.",
    )
    parser.add_argument(
        "--ref_asinh_sanity_factor",
        type=float,
        default=20.0,
        help="Alpha in asinh y-space sanity gate: y_mse <= alpha * asinh_loss * D_ref.",
    )
    parser.add_argument(
        "--ref_asinh_sanity_quantile",
        type=float,
        default=0.90,
        help="Quantile used for D_ref = quantile(s^2 + y^2) in asinh y-space sanity gate.",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    adam_dir = Path(args.adam_dir).resolve()
    lbfgs_dir = Path(args.lbfgs_dir).resolve() if args.lbfgs_dir else None
    reference_dir = Path(args.reference_dir).resolve()
    output_csv = Path(args.output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")
    if not adam_dir.exists():
        raise FileNotFoundError(f"adam_dir not found: {adam_dir}")
    if lbfgs_dir is not None and not lbfgs_dir.exists():
        print(f"L-BFGS checkpoint directory not found; continuing without it: {lbfgs_dir}")
        lbfgs_dir = None
    if not reference_dir.exists():
        raise FileNotFoundError(f"reference_dir not found: {reference_dir}")

    items = discover_equations(reference_dir, adam_dir, data_dir, lbfgs_dir=lbfgs_dir)
    if args.max_equations is not None:
        items = items[: args.max_equations]

    if not items:
        print("No equations found with both Adam and reference NestyNet models.")
        return 1

    n_lbfgs = sum(1 for item in items if item.get("lbfgs_path") is not None)
    print(
        f"Found {len(items)} equations with Adam and NestyNet models; "
        f"{n_lbfgs} also have Adam+L-BFGS checkpoints."
    )
    device = torch.device("cpu")
    dtype = torch.float64

    all_rows: List[Dict[str, object]] = []
    failures = 0
    for k, item in enumerate(items, 1):
        stem = item["data_stem"]
        print(f"[{k}/{len(items)}] {stem}")
        try:
            rows = evaluate_equation(
                item,
                max_samples=args.max_samples,
                seed=args.seed,
                dtype=dtype,
                device=device,
                fractional_eps=float(args.fractional_eps),
                ref_loss_acceptable_base=float(args.ref_loss_acceptable_base),
                ref_train_points=int(args.ref_train_points),
                ref_val_points=int(args.ref_val_points),
                ref_asinh_sanity_factor=float(args.ref_asinh_sanity_factor),
                ref_asinh_sanity_quantile=float(args.ref_asinh_sanity_quantile),
            )
            all_rows.extend(rows)
        except Exception as e:
            failures += 1
            print(f"  Failed: {e}")

    if not all_rows:
        print("No metrics produced.")
        return 1

    out_df = pd.DataFrame(all_rows)
    if "ref_stagea_accept" in out_df.columns:
        n_eq = int(out_df["equation"].nunique())
        n_eq_accept = int(out_df.loc[out_df["ref_stagea_accept"] == True, "equation"].nunique())  # noqa: E712
        print(f"Reference Stage-A acceptance (reconstructed): {n_eq_accept}/{n_eq} equations pass")
    out_df.to_csv(output_csv, index=False)
    print(f"\nSaved metrics: {output_csv}")
    print(f"Rows: {len(out_df)} | Equations: {out_df['equation'].nunique()} | Failures: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
