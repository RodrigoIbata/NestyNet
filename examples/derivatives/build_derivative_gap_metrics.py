# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Build Sobolev error norms for the derivative-gap collapse figure.

For each equation and model (NestyNet reference, Adam MLP, Adam+L-BFGS MLP)
this computes Monte-Carlo L2 norms of the fit error e = f_model - f_true over
the probe sample:

  value_err_rms   sqrt(mean e^2)
  grad_err_rms    sqrt(mean |grad e|^2)        (full gradient vector)
  hess_err_rms    sqrt(mean ||H(e)||_F^2)      (full Hessian, Frobenius)

together with the corresponding norms of the true function and of each model
(curvature-budget diagnostics), and the probe-domain geometry (axis spans) for
the lower-order term of interpolation inequalities.

The Gagliardo--Nirenberg interpolation ansatz to be tested downstream is

  grad_err_rms  <~  C * sqrt(value_err_rms * hess_err_rms)   [+ lower order]

The output CSV has one row per (equation, model_type) and is consumed by
`plot_derivative_gap_collapse.py`.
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
        DEFAULT_PAPER1_TRAIN_POINTS,
        DEFAULT_PAPER1_VAL_POINTS,
        _transform_derivs_1d,
        compute_reference_stagea_acceptance,
        discover_equations,
        load_baseline_model_specs,
        make_torch_formula,
        paper1_validation_slice,
        parse_formula_sympy,
        validate_reference_model_split,
    )
    from evaluate_derivatives import load_reference_model
except ImportError:
    from examples.derivatives.build_adam_nestynet_paper_metrics import (
        DEFAULT_PAPER1_TRAIN_POINTS,
        DEFAULT_PAPER1_VAL_POINTS,
        _transform_derivs_1d,
        compute_reference_stagea_acceptance,
        discover_equations,
        load_baseline_model_specs,
        make_torch_formula,
        paper1_validation_slice,
        parse_formula_sympy,
        validate_reference_model_split,
    )
    from examples.derivatives.evaluate_derivatives import load_reference_model


def _autograd_grad_and_full_hessian(
    y_t: torch.Tensor,
    x_req: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradient (N, Nx) and full Hessian (N, Nx, Nx) of y w.r.t. x via autograd."""
    n, nx = x_req.shape
    g_full = torch.autograd.grad(
        y_t,
        x_req,
        grad_outputs=torch.ones_like(y_t),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if g_full is None:
        g_full = torch.zeros((n, nx), dtype=x_req.dtype, device=x_req.device)

    rows: List[torch.Tensor] = []
    for i in range(nx):
        g_i = g_full[:, i]
        if not g_i.requires_grad:
            rows.append(torch.zeros((n, nx), dtype=x_req.dtype, device=x_req.device))
            continue
        h_row = torch.autograd.grad(
            g_i,
            x_req,
            grad_outputs=torch.ones_like(g_i),
            create_graph=False,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if h_row is None:
            h_row = torch.zeros((n, nx), dtype=x_req.dtype, device=x_req.device)
        rows.append(h_row)
    hess = torch.stack(rows, dim=1)
    return g_full.detach(), hess.detach()


def _apply_transform_chain(
    t_raw: torch.Tensor,
    grad_t: torch.Tensor,
    hess_t: torch.Tensor,
    transform_forward,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Push value/gradient/Hessian of t(x) through a scalar output transform y=g(t)."""
    if transform_forward is None:
        return t_raw, grad_t, hess_t
    g1, g2 = _transform_derivs_1d(transform_forward, t_raw)
    with torch.no_grad():
        y = transform_forward(t_raw.detach())
    grad_y = g1.unsqueeze(1) * grad_t
    hess_y = (
        g2.unsqueeze(1).unsqueeze(2) * grad_t.unsqueeze(2) * grad_t.unsqueeze(1)
        + g1.unsqueeze(1).unsqueeze(2) * hess_t
    )
    return y, grad_y, hess_y


def predict_full_derivatives(
    model,
    x_np: np.ndarray,
    *,
    transform_forward=None,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict y (N,), grad (N, Nx), and full Hessian (N, Nx, Nx) for a model.

    Uses analytic grad/grad_grad when available (NestyNet reference), autograd
    otherwise (MLP baselines). Unlike `predict_with_derivatives` in the paper
    metrics builder, this keeps the full Hessian rather than its diagonal.
    """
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
    else:
        x_req = x_t.detach().clone().requires_grad_(True)
        t_out = model(x_req)
        if not torch.is_tensor(t_out):
            t_out = torch.tensor(t_out, dtype=dtype, device=device)
        t_out = t_out.reshape(-1)
        g_t, h_t = _autograd_grad_and_full_hessian(t_out, x_req)
        t_raw = t_out.detach()

    y, g, h = _apply_transform_chain(t_raw, g_t, h_t, transform_forward)
    return (
        y.detach().cpu().numpy(),
        g.detach().cpu().numpy(),
        h.detach().cpu().numpy(),
    )


def compute_truth_full_derivatives(
    formula_fn,
    x_np: np.ndarray,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground-truth y, gradient, and full Hessian from the sympy formula."""
    n, nx = x_np.shape
    x_t = torch.tensor(x_np, dtype=dtype, device=device, requires_grad=True)
    cols = [x_t[:, i] for i in range(nx)]
    y_t = formula_fn(*cols)
    if not torch.is_tensor(y_t):
        y_t = torch.full((n,), float(y_t), dtype=dtype, device=device, requires_grad=True)
    y_t = y_t.reshape(-1)
    if y_t.shape[0] != n:
        raise ValueError(f"Formula output length mismatch: expected {n}, got {y_t.shape[0]}")
    if y_t.grad_fn is None:
        g = torch.zeros((n, nx), dtype=dtype, device=device)
        h = torch.zeros((n, nx, nx), dtype=dtype, device=device)
        return y_t.detach().cpu().numpy(), g.cpu().numpy(), h.cpu().numpy()
    g_t, h_t = _autograd_grad_and_full_hessian(y_t, x_t)
    return (
        y_t.detach().cpu().numpy(),
        g_t.cpu().numpy(),
        h_t.cpu().numpy(),
    )


def _rms(v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(v)))


def sobolev_norm_metrics(
    y_pred: np.ndarray,
    g_pred: np.ndarray,
    h_pred: np.ndarray,
    y_true: np.ndarray,
    g_true: np.ndarray,
    h_true: np.ndarray,
) -> Dict[str, float]:
    """RMS Sobolev norms of the error, truth, and prediction on jointly finite points."""
    finite = (
        np.isfinite(y_pred)
        & np.isfinite(y_true)
        & np.all(np.isfinite(g_pred), axis=1)
        & np.all(np.isfinite(g_true), axis=1)
        & np.all(np.isfinite(h_pred), axis=(1, 2))
        & np.all(np.isfinite(h_true), axis=(1, 2))
    )
    total = int(y_pred.size)
    valid = int(finite.sum())
    if valid < 10:
        keys = [
            "value_err_rms", "grad_err_rms", "hess_err_rms",
            "value_true_rms", "grad_true_rms", "hess_true_rms",
            "hess_pred_rms", "grad_pred_rms",
        ]
        out = {k: np.nan for k in keys}
        out.update({"valid_points": valid, "total_points": total})
        return out

    yp, yt = y_pred[finite], y_true[finite]
    gp, gt = g_pred[finite], g_true[finite]
    hp, ht = h_pred[finite], h_true[finite]

    return {
        "value_err_rms": _rms((yp - yt) ** 2),
        "grad_err_rms": _rms(np.sum((gp - gt) ** 2, axis=1)),
        "hess_err_rms": _rms(np.sum((hp - ht) ** 2, axis=(1, 2))),
        "value_true_rms": _rms(yt ** 2),
        "grad_true_rms": _rms(np.sum(gt ** 2, axis=1)),
        "hess_true_rms": _rms(np.sum(ht ** 2, axis=(1, 2))),
        "hess_pred_rms": _rms(np.sum(hp ** 2, axis=(1, 2))),
        "grad_pred_rms": _rms(np.sum(gp ** 2, axis=1)),
        "valid_points": valid,
        "total_points": total,
    }


def evaluate_equation_norms(
    item: Dict[str, Path],
    *,
    max_samples: Optional[int],
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
    ref_loss_acceptable_base: float,
    ref_train_points: int,
    ref_val_points: int,
    ref_asinh_sanity_factor: float,
    ref_asinh_sanity_quantile: float,
) -> List[Dict[str, object]]:
    """Compute Sobolev norm rows for one equation and all model types."""
    df = pd.read_csv(item["data_path"])
    var_names = [c for c in df.columns if c.startswith("x")]
    x_all = df[var_names].to_numpy(dtype=np.float64)
    y_all = df["y"].to_numpy(dtype=np.float64)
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
    y_true, g_true, h_true = compute_truth_full_derivatives(f_truth, x, dtype=dtype, device=device)

    spans = x.max(axis=0) - x.min(axis=0)
    domain_diameter = float(np.sqrt(np.sum(spans ** 2)))

    ref = load_reference_model(str(item["reference_mod_path"]), device=device, dtype=dtype)
    validate_reference_model_split(
        ref,
        ndata_train=ref_train_points,
        ndata_val=ref_val_points,
        path=item["reference_mod_path"],
    )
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
            "model": ref["model"],
            "transform_forward": ref.get("transform_forward", None),
            "checkpoint_path": item["reference_mod_path"],
            "target_transform": ref.get("y_op_name") or "identity",
            "baseline_coordinate": "nestynet_reference",
        }
    )

    rows: List[Dict[str, object]] = []
    for spec in model_specs:
        y_pred, g_pred, h_pred = predict_full_derivatives(
            spec["model"],
            x,
            transform_forward=spec["transform_forward"],
            dtype=dtype,
            device=device,
        )
        norms = sobolev_norm_metrics(y_pred, g_pred, h_pred, y_true, g_true, h_true)
        rows.append({
            "equation": item["equation"],
            "data_stem": item["data_stem"],
            "eq_num": item["eq_num"],
            "model_type": str(spec["model_type"]),
            "checkpoint_path": str(spec["checkpoint_path"]),
            "model_target_transform": spec["target_transform"],
            "ndim": len(var_names),
            "domain_diameter": domain_diameter,
            **evaluation_info,
            "ref_comparison_accept": bool(ref_accept["ref_comparison_accept"]),
            "ref_stagea_accept": bool(ref_accept["ref_stagea_accept"]),
            **norms,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Sobolev error norms for the derivative-gap collapse figure."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str((PROJECT_ROOT / "data").resolve()),
    )
    parser.add_argument(
        "--adam_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models").resolve()),
    )
    parser.add_argument(
        "--lbfgs_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models_lbfgs").resolve()),
    )
    parser.add_argument(
        "--asinh_adam_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models_asinh").resolve()),
    )
    parser.add_argument(
        "--asinh_lbfgs_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "mlp_models_lbfgs_asinh").resolve()),
    )
    parser.add_argument(
        "--reference_dir",
        type=str,
        default=str((SCRIPT_DIR / "results" / "nestynet_models").resolve()),
    )
    parser.add_argument(
        "--reference_override_dir",
        type=str,
        nargs="*",
        default=[],
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str((SCRIPT_DIR / "results" / "derivative_gap_metrics.csv").resolve()),
    )
    parser.add_argument("--max_equations", type=int, default=None)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=5000,
        help="Maximum points from the contiguous validation slice (default: all 5000).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ref_loss_acceptable_base", type=float, default=1e-3)
    parser.add_argument(
        "--ref_train_points",
        type=int,
        default=DEFAULT_PAPER1_TRAIN_POINTS,
    )
    parser.add_argument(
        "--ref_val_points",
        type=int,
        default=DEFAULT_PAPER1_VAL_POINTS,
    )
    parser.add_argument("--ref_asinh_sanity_factor", type=float, default=20.0)
    parser.add_argument("--ref_asinh_sanity_quantile", type=float, default=0.90)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    adam_dir = Path(args.adam_dir).resolve()
    lbfgs_dir = Path(args.lbfgs_dir).resolve() if args.lbfgs_dir else None
    asinh_adam_dir = Path(args.asinh_adam_dir).resolve() if args.asinh_adam_dir else None
    asinh_lbfgs_dir = Path(args.asinh_lbfgs_dir).resolve() if args.asinh_lbfgs_dir else None
    reference_dir = Path(args.reference_dir).resolve()
    reference_override_dirs = [
        Path(p).resolve() for p in (args.reference_override_dir or []) if str(p).strip()
    ]
    output_csv = Path(args.output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not reference_dir.exists():
        raise FileNotFoundError(f"reference_dir not found: {reference_dir}")
    if lbfgs_dir is not None and not lbfgs_dir.exists():
        lbfgs_dir = None
    if asinh_adam_dir is not None and not asinh_adam_dir.exists():
        asinh_adam_dir = None
    if asinh_lbfgs_dir is not None and not asinh_lbfgs_dir.exists():
        asinh_lbfgs_dir = None
    reference_override_dirs = [p for p in reference_override_dirs if p.exists()]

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

    print(f"Found {len(items)} equations.")
    device = torch.device("cpu")
    dtype = torch.float64

    all_rows: List[Dict[str, object]] = []
    failures = 0
    for k, item in enumerate(items, 1):
        print(f"[{k}/{len(items)}] {item['data_stem']}")
        try:
            all_rows.extend(
                evaluate_equation_norms(
                    item,
                    max_samples=args.max_samples,
                    seed=args.seed,
                    dtype=dtype,
                    device=device,
                    ref_loss_acceptable_base=float(args.ref_loss_acceptable_base),
                    ref_train_points=int(args.ref_train_points),
                    ref_val_points=int(args.ref_val_points),
                    ref_asinh_sanity_factor=float(args.ref_asinh_sanity_factor),
                    ref_asinh_sanity_quantile=float(args.ref_asinh_sanity_quantile),
                )
            )
        except Exception as e:
            failures += 1
            print(f"  Failed: {e}")

    if not all_rows:
        print("No metrics produced.")
        return 1

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(output_csv, index=False)
    print(f"\nSaved metrics: {output_csv}")
    print(f"Rows: {len(out_df)} | Equations: {out_df['equation'].nunique()} | Failures: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
