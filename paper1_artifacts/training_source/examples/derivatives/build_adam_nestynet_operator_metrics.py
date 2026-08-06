# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Build operator-focused paper metrics for Adam-family MLPs vs NestyNet reference models.

This is separate from the original 4-panel workflow and from the derivative-only
builder so that the article can include an operator-centric 2x2 figure without
changing any existing figure code.

Metrics produced:
  - directional derivative      v · ∇f
  - mixed partials              ∂²f / ∂x_i ∂x_j, i < j
  - directional curvature       vᵀ H v
  - Laplacian                   Δf = tr(H)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from build_adam_nestynet_paper_metrics import (
        DEFAULT_PAPER1_TRAIN_POINTS,
        DEFAULT_PAPER1_VAL_POINTS,
        _error_metrics,
        _transform_derivs_1d,
        compute_reference_stagea_acceptance,
        discover_equations,
        load_baseline_model_specs,
        make_torch_formula,
        paper1_validation_slice,
        parse_formula_sympy,
        validate_reference_model_split,
    )
    from build_adam_nestynet_paper_metrics import (
        PROJECT_ROOT as _SHARED_PROJECT_ROOT,
    )
    from build_adam_nestynet_paper_metrics import (
        SCRIPT_DIR as _SHARED_SCRIPT_DIR,
    )
    from evaluate_derivatives import load_reference_model
except ImportError:
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        DEFAULT_PAPER1_TRAIN_POINTS,
        DEFAULT_PAPER1_VAL_POINTS,
        _error_metrics,
        _transform_derivs_1d,
        compute_reference_stagea_acceptance,
        discover_equations,
        load_baseline_model_specs,
        make_torch_formula,
        paper1_validation_slice,
        parse_formula_sympy,
        validate_reference_model_split,
    )
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        PROJECT_ROOT as _SHARED_PROJECT_ROOT,
    )
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        SCRIPT_DIR as _SHARED_SCRIPT_DIR,
    )
    from examples.derivatives.evaluate_derivatives import load_reference_model


SCRIPT_DIR = _SHARED_SCRIPT_DIR
PROJECT_ROOT = _SHARED_PROJECT_ROOT


def compute_truth_grad_hessian(
    formula_fn,
    x_np: np.ndarray,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute gradient and full Hessian from the ground-truth formula.

    Returns:
      grads_true: (N, Nx)
      hess_true:  (N, Nx, Nx)
    """
    n, nx = x_np.shape
    x_t = torch.tensor(x_np, dtype=dtype, device=device, requires_grad=True)
    cols = [x_t[:, i] for i in range(nx)]
    y_t = formula_fn(*cols)
    if not torch.is_tensor(y_t):
        y_t = torch.tensor(y_t, dtype=dtype, device=device)
    y_t = y_t.reshape(-1)
    if y_t.shape[0] != n:
        raise ValueError(f"Formula output length mismatch: expected {n}, got {y_t.shape[0]}")

    grads = torch.autograd.grad(
        y_t,
        x_t,
        grad_outputs=torch.ones_like(y_t),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grads is None:
        grads = torch.zeros((n, nx), dtype=dtype, device=device)

    h_rows = []
    for i in range(nx):
        g_i = grads[:, i]
        if not g_i.requires_grad:
            h_i = torch.zeros((n, nx), dtype=dtype, device=device)
        else:
            h_i = torch.autograd.grad(
                g_i,
                x_t,
                grad_outputs=torch.ones_like(g_i),
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if h_i is None:
                h_i = torch.zeros((n, nx), dtype=dtype, device=device)
        h_rows.append(h_i)

    hess = torch.stack(h_rows, dim=1)
    return grads.detach().cpu().numpy(), hess.detach().cpu().numpy()


def predict_with_grad_hessian(
    model,
    x_np: np.ndarray,
    *,
    transform_forward=None,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predict gradient and full Hessian for either an analytic model or an autograd baseline.

    Supports:
      - analytic derivative models exposing grad/grad_grad
      - plain nn.Module fallback via autograd
    """
    n, nx = x_np.shape
    x_t = torch.tensor(x_np, dtype=dtype, device=device)
    model.eval()

    if hasattr(model, "grad") and hasattr(model, "grad_grad"):
        with torch.no_grad():
            t_raw = model(x_t)
            if t_raw.ndim == 2 and t_raw.shape[1] == 1:
                t_raw = t_raw[:, 0]
            g_t = model.grad(x_t)
            h_t = model.grad_grad(x_t)

        if g_t.ndim == 3:
            g_t = g_t[:, 0, :]
        if h_t.ndim == 4:
            h_t = h_t[:, 0, :, :]

        if transform_forward is not None:
            g1, g2 = _transform_derivs_1d(transform_forward, t_raw)
            outer = torch.einsum("bi,bj->bij", g_t, g_t)
            g_t = g1.unsqueeze(1) * g_t
            h_t = g2.unsqueeze(1).unsqueeze(2) * outer + g1.unsqueeze(1).unsqueeze(2) * h_t

        return g_t.detach().cpu().numpy(), h_t.detach().cpu().numpy()

    x_req = x_t.detach().clone().requires_grad_(True)
    y_raw = model(x_req)
    if not torch.is_tensor(y_raw):
        y_raw = torch.tensor(y_raw, dtype=dtype, device=device)
    y_raw = y_raw.reshape(-1)

    grads = torch.autograd.grad(
        y_raw,
        x_req,
        grad_outputs=torch.ones_like(y_raw),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grads is None:
        grads = torch.zeros((n, nx), dtype=dtype, device=device)

    h_rows = []
    for i in range(nx):
        g_i = grads[:, i]
        if not g_i.requires_grad:
            h_i = torch.zeros((n, nx), dtype=dtype, device=device)
        else:
            h_i = torch.autograd.grad(
                g_i,
                x_req,
                grad_outputs=torch.ones_like(g_i),
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if h_i is None:
                h_i = torch.zeros((n, nx), dtype=dtype, device=device)
        h_rows.append(h_i)
    hess = torch.stack(h_rows, dim=1)

    if transform_forward is not None:
        g1, g2 = _transform_derivs_1d(transform_forward, y_raw)
        outer = torch.einsum("bi,bj->bij", grads, grads)
        grads = g1.unsqueeze(1) * grads
        hess = g2.unsqueeze(1).unsqueeze(2) * outer + g1.unsqueeze(1).unsqueeze(2) * hess

    return grads.detach().cpu().numpy(), hess.detach().cpu().numpy()


def _random_unit_directions(
    n: int,
    nx: int,
    *,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, nx))
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-30)
    return (v / norms).astype(np.float64, copy=False)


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
    """Compute operator-focused metrics for one equation and both model types."""
    df = pd.read_csv(item["data_path"])
    var_names = [c for c in df.columns if c.startswith("x")]
    x_all = df[var_names].to_numpy(dtype=np.float64)
    y_all = df["y"].to_numpy(dtype=np.float64)
    _, nx = x_all.shape
    validation_slice = paper1_validation_slice(
        x_all.shape[0],
        train_points=ref_train_points,
        val_points=ref_val_points,
        max_samples=max_samples,
    )
    x = x_all[validation_slice]
    evaluation_info = {
        "evaluation_split_policy": "contiguous_validation",
        "evaluation_start_index": int(validation_slice.start),
        "evaluation_points": int(x.shape[0]),
    }

    formula = parse_formula_sympy(item["metadata_path"])
    f_truth = make_torch_formula(formula, var_names)
    g_true, h_true = compute_truth_grad_hessian(f_truth, x, dtype=dtype, device=device)
    lap_true = np.trace(h_true, axis1=1, axis2=2)
    directions = _random_unit_directions(x.shape[0], nx, seed=seed + 1009 * int(item["eq_num"]) + 17)
    dir1_true = np.einsum("bi,bi->b", g_true, directions)
    dir2_true = np.einsum("bi,bij,bj->b", directions, h_true, directions)

    rows: List[Dict[str, object]] = []

    ref = load_reference_model(str(item["reference_mod_path"]), device=device, dtype=dtype)
    validate_reference_model_split(
        ref,
        ndata_train=ref_train_points,
        ndata_val=ref_val_points,
        path=item["reference_mod_path"],
    )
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
    if item.get("reference_mod_source") == "reference_override_dir":
        ref_accept["ref_comparison_accept"] = True
        ref_accept["ref_comparison_accept_policy"] = "reference_override"

    model_specs = load_baseline_model_specs(item, ref)
    model_specs.append(
        {
            "model_type": "nestynet",
            "model": nestynet_model,
            "transform_forward": transform_forward,
            "checkpoint_path": item["reference_mod_path"],
            "target_transform": ref.get("y_op_name") or "identity",
            "baseline_coordinate": "nestynet_reference",
        }
    )

    mixed_pairs = [(i, j) for i in range(nx) for j in range(i + 1, nx)]

    for spec in model_specs:
        model_type = str(spec["model_type"])
        model = spec["model"]
        tfwd = spec["transform_forward"]
        g_pred, h_pred = predict_with_grad_hessian(
            model,
            x,
            transform_forward=tfwd,
            dtype=dtype,
            device=device,
        )
        lap_pred = np.trace(h_pred, axis1=1, axis2=2)
        dir1_pred = np.einsum("bi,bi->b", g_pred, directions)
        dir2_pred = np.einsum("bi,bij,bj->b", directions, h_pred, directions)

        m_dir1 = _error_metrics(dir1_pred, dir1_true, fractional_eps=fractional_eps)
        rows.append(
            {
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "ndim": int(nx),
                "model_type": model_type,
                "checkpoint_path": str(spec["checkpoint_path"]),
                "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                "model_target_transform": spec["target_transform"],
                "baseline_coordinate": spec["baseline_coordinate"],
                "metric_kind": "directional_derivative",
                "derivative_order": 1,
                "variable": "v_dot_grad",
                **evaluation_info,
                **ref_accept,
                **m_dir1,
            }
        )

        for i, j in mixed_pairs:
            m_mix = _error_metrics(h_pred[:, i, j], h_true[:, i, j], fractional_eps=fractional_eps)
            rows.append(
                {
                    "equation": item["equation"],
                    "data_stem": item["data_stem"],
                    "eq_num": item["eq_num"],
                    "ndim": int(nx),
                    "model_type": model_type,
                    "checkpoint_path": str(spec["checkpoint_path"]),
                    "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                    "model_target_transform": spec["target_transform"],
                    "baseline_coordinate": spec["baseline_coordinate"],
                    "metric_kind": "mixed_partial",
                    "derivative_order": 2,
                    "variable": f"{var_names[i]}:{var_names[j]}",
                    **evaluation_info,
                    **ref_accept,
                    **m_mix,
                }
            )

        m_dir2 = _error_metrics(dir2_pred, dir2_true, fractional_eps=fractional_eps)
        rows.append(
            {
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "ndim": int(nx),
                "model_type": model_type,
                "checkpoint_path": str(spec["checkpoint_path"]),
                "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                "model_target_transform": spec["target_transform"],
                "baseline_coordinate": spec["baseline_coordinate"],
                "metric_kind": "directional_curvature",
                "derivative_order": 2,
                "variable": "v_h_v",
                **evaluation_info,
                **ref_accept,
                **m_dir2,
            }
        )

        m_lap = _error_metrics(lap_pred, lap_true, fractional_eps=fractional_eps)
        rows.append(
            {
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "ndim": int(nx),
                "model_type": model_type,
                "checkpoint_path": str(spec["checkpoint_path"]),
                "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                "model_target_transform": spec["target_transform"],
                "baseline_coordinate": spec["baseline_coordinate"],
                "metric_kind": "laplacian",
                "derivative_order": 2,
                "variable": "laplacian",
                **evaluation_info,
                **ref_accept,
                **m_lap,
            }
        )

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Adam vs NestyNet operator-focused metrics (v·∇f, mixed partials, v^T H v, Laplacian)."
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
        "--asinh_adam_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models_asinh").resolve()),
        help="Optional directory containing centered-asinh Adam checkpoints.",
    )
    parser.add_argument(
        "--asinh_lbfgs_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models_lbfgs_asinh").resolve()),
        help="Optional directory containing centered-asinh L-BFGS checkpoints.",
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "nestynet_models").resolve()),
        help="Directory containing the native Paper I NestyNet .pth checkpoints.",
    )
    parser.add_argument(
        "--reference_override_dir",
        type=str,
        nargs="*",
        default=[],
        help="Optional directories containing same-stem reference models that override reference_dir entries.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str((SCRIPT_DIR / "results" / "adam_vs_nestynet_operator_metrics.csv").resolve()),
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
        default=5000,
        help="Maximum points from the contiguous validation slice (default: all 5000).",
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
        default=DEFAULT_PAPER1_TRAIN_POINTS,
        help="Number of leading training rows before the contiguous validation slice.",
    )
    parser.add_argument(
        "--ref_val_points",
        type=int,
        default=DEFAULT_PAPER1_VAL_POINTS,
        help="Number of rows in the contiguous validation slice.",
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
    asinh_adam_dir = Path(args.asinh_adam_dir).resolve() if args.asinh_adam_dir else None
    asinh_lbfgs_dir = Path(args.asinh_lbfgs_dir).resolve() if args.asinh_lbfgs_dir else None
    reference_dir = Path(args.reference_dir).resolve()
    reference_override_dirs = [
        Path(path).resolve()
        for path in (args.reference_override_dir or [])
        if str(path).strip()
    ]
    output_csv = Path(args.output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")
    if not adam_dir.exists():
        raise FileNotFoundError(f"adam_dir not found: {adam_dir}")
    if lbfgs_dir is not None and not lbfgs_dir.exists():
        print(f"L-BFGS checkpoint directory not found; continuing without it: {lbfgs_dir}")
        lbfgs_dir = None
    if asinh_adam_dir is not None and not asinh_adam_dir.exists():
        print(f"Centered-asinh Adam directory not found; continuing without it: {asinh_adam_dir}")
        asinh_adam_dir = None
    if asinh_lbfgs_dir is not None and not asinh_lbfgs_dir.exists():
        print(f"Centered-asinh L-BFGS directory not found; continuing without it: {asinh_lbfgs_dir}")
        asinh_lbfgs_dir = None
    if not reference_dir.exists():
        raise FileNotFoundError(f"reference_dir not found: {reference_dir}")
    existing_reference_override_dirs = []
    for reference_override_dir in reference_override_dirs:
        if reference_override_dir.exists():
            existing_reference_override_dirs.append(reference_override_dir)
        else:
            print(f"Reference override directory not found; continuing without it: {reference_override_dir}")
    reference_override_dirs = existing_reference_override_dirs

    items = discover_equations(
        reference_dir,
        adam_dir,
        data_dir,
        lbfgs_dir=lbfgs_dir,
        asinh_adam_dir=asinh_adam_dir,
        asinh_lbfgs_dir=asinh_lbfgs_dir,
        reference_override_dirs=reference_override_dirs,
    )
    if args.max_equations is not None:
        items = items[: args.max_equations]

    if not items:
        print("No equations found with both Adam and reference NestyNet models.")
        return 1

    n_lbfgs = sum(1 for item in items if item.get("lbfgs_path") is not None)
    n_asinh_adam = sum(1 for item in items if item.get("asinh_adam_path") is not None)
    n_asinh_lbfgs = sum(1 for item in items if item.get("asinh_lbfgs_path") is not None)
    n_reference_overrides = sum(
        1 for item in items if item.get("reference_mod_source") == "reference_override_dir"
    )
    print(
        f"Found {len(items)} equations with Adam and NestyNet models; "
        f"{n_lbfgs} also have Adam+L-BFGS checkpoints; "
        f"{n_asinh_adam}/{n_asinh_lbfgs} have centered-asinh Adam/L-BFGS checkpoints; "
        f"{n_reference_overrides} use reference overrides."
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
