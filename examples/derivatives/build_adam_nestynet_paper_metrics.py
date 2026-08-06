# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Build paper metrics for Adam-family MLPs vs NestyNet reference models.

This script computes per-equation/per-variable error metrics for:
  - function value f(x)
  - first derivatives df/dx_i
  - second derivatives d2f/dx_i2 (diagonal Hessian)
  - integral profiles along each axis (cumulative trapezoid on sorted x_i)

The output CSV is intended for plotting with `plot_adam_nestynet_scatter_2x2.py`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from evaluate_derivatives import load_reference_model
    from target_transforms import checkpoint_transform_forward, target_transform_from_checkpoint
    from train_mlp import load_trained_model, validate_checkpoint_split
except ImportError:
    from examples.derivatives.evaluate_derivatives import load_reference_model
    from examples.derivatives.target_transforms import (
        checkpoint_transform_forward,
        target_transform_from_checkpoint,
    )
    from examples.derivatives.train_mlp import (
        load_trained_model,
        validate_checkpoint_split,
    )


DEFAULT_PAPER1_TRAIN_POINTS = 15000
DEFAULT_PAPER1_VAL_POINTS = 5000


def paper1_validation_slice(
    n_total: int,
    *,
    train_points: int = DEFAULT_PAPER1_TRAIN_POINTS,
    val_points: int = DEFAULT_PAPER1_VAL_POINTS,
    max_samples: Optional[int] = None,
) -> slice:
    """Return the declared contiguous Paper I validation slice.

    The benchmark CSVs are already shuffled. Paper I therefore uses the first
    ``train_points`` rows for fitting and the immediately following
    ``val_points`` rows for validation, without drawing another random probe.
    ``max_samples`` may shorten that validation slice for smoke tests.
    """
    n_total = int(n_total)
    train_points = int(train_points)
    val_points = int(val_points)
    if train_points < 1 or val_points < 1:
        raise ValueError("Paper I train_points and val_points must be positive")
    validation_stop = train_points + val_points
    if validation_stop > n_total:
        raise ValueError(
            "Declared Paper I train/validation slices exceed the available data: "
            f"{train_points} + {val_points} > {n_total}"
        )
    selected_points = val_points
    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples < 1:
            raise ValueError("max_samples must be positive when provided")
        selected_points = min(selected_points, max_samples)
    return slice(train_points, train_points + selected_points)


def parse_formula_sympy(metadata_path: Path) -> str:
    """Extract formula_sympy from AI Feynman metadata text file."""
    txt = metadata_path.read_text()
    m = re.search(r"formula_sympy:\n(.+)", txt)
    if not m:
        raise ValueError(f"Could not parse formula_sympy in {metadata_path}")
    return m.group(1).strip()


def make_torch_formula(formula_str: str, var_names: List[str]):
    """Create torch-evaluable callable from sympy expression string."""
    import sympy as sp

    expr = sp.sympify(formula_str)
    symbols = [sp.Symbol(v) for v in var_names]

    def _safe_sqrt(x):
        if isinstance(x, (int, float)):
            return np.sqrt(x)
        return torch.sqrt(x)

    modules = [{
        "sin": torch.sin,
        "cos": torch.cos,
        "tan": torch.tan,
        "arcsin": torch.asin,
        "arccos": torch.acos,
        "arctan": torch.atan,
        "asin": torch.asin,
        "acos": torch.acos,
        "atan": torch.atan,
        "asinh": torch.asinh,
        "acosh": torch.acosh,
        "atanh": torch.atanh,
        "arcsinh": torch.asinh,
        "arccosh": torch.acosh,
        "arctanh": torch.atanh,
        "sinh": torch.sinh,
        "cosh": torch.cosh,
        "tanh": torch.tanh,
        "exp": torch.exp,
        "log": torch.log,
        "ln": torch.log,
        "sqrt": _safe_sqrt,
        "abs": torch.abs,
        "sign": torch.sign,
        "pi": np.pi,
    }, "torch", "numpy"]
    return sp.lambdify(symbols, expr, modules=modules)


def compute_truth_derivatives(
    formula_fn,
    x_np: np.ndarray,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute y, first derivatives, and diagonal Hessian from ground-truth formula.

    Returns:
      y_true:        (N,)
      grads_true:    (N, Nx)
      hdiag_true:    (N, Nx)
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

    grads_true = []
    hdiag_true = []
    for i in range(nx):
        g_full = torch.autograd.grad(
            y_t,
            x_t,
            grad_outputs=torch.ones_like(y_t),
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if g_full is None:
            g_i = torch.zeros(n, dtype=dtype, device=device)
        else:
            g_i = g_full[:, i]
        grads_true.append(g_i)

        if not g_i.requires_grad:
            h_i = torch.zeros(n, dtype=dtype, device=device)
        else:
            h_full = torch.autograd.grad(
                g_i,
                x_t,
                grad_outputs=torch.ones_like(g_i),
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if h_full is None:
                h_i = torch.zeros(n, dtype=dtype, device=device)
            else:
                h_i = h_full[:, i]
        hdiag_true.append(h_i)

    grads_np = torch.stack(grads_true, dim=1).detach().cpu().numpy()
    hdiag_np = torch.stack(hdiag_true, dim=1).detach().cpu().numpy()
    return y_t.detach().cpu().numpy(), grads_np, hdiag_np


def _error_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    *,
    fractional_eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute robust scalar error metrics."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    mask = np.isfinite(pred) & np.isfinite(true)
    total = pred.size
    valid = int(mask.sum())

    if valid < 10:
        return {
            "relative_l2": np.nan,
            "mae": np.nan,
            "max_error": np.nan,
            "correlation": np.nan,
            "fractional_mae": np.nan,
            "fractional_median": np.nan,
            "fractional_p90": np.nan,
            "fractional_max": np.nan,
            "valid_points": valid,
            "total_points": total,
        }

    p = pred[mask]
    t = true[mask]
    l2_err = np.linalg.norm(p - t)
    l2_true = np.linalg.norm(t)
    rel_l2 = l2_err / (l2_true + 1e-12)
    mae = float(np.mean(np.abs(p - t)))
    mx = float(np.max(np.abs(p - t)))
    abs_err = np.abs(p - t)
    frac_denom = np.maximum(np.abs(t), float(fractional_eps))
    frac_err = abs_err / frac_denom

    corr = np.nan
    if np.unique(p).size > 1 and np.unique(t).size > 1:
        corr = float(np.corrcoef(p, t)[0, 1])

    return {
        "relative_l2": float(rel_l2),
        "mae": mae,
        "max_error": mx,
        "correlation": corr,
        "fractional_mae": float(np.mean(frac_err)),
        "fractional_median": float(np.median(frac_err)),
        "fractional_p90": float(np.percentile(frac_err, 90.0)),
        "fractional_max": float(np.max(frac_err)),
        "valid_points": valid,
        "total_points": total,
    }


def _cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative integral with trapezoid rule; integral starts at zero."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    out = np.zeros_like(y)
    if y.size < 2:
        return out
    dx = np.diff(x)
    step = 0.5 * (y[1:] + y[:-1]) * dx
    out[1:] = np.cumsum(step)
    return out


def _integral_profile_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    x_axis: np.ndarray,
    *,
    fractional_eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Compare cumulative integral profiles along a single axis.

    The profile is built by sorting samples by x_axis and integrating y(x_axis)
    with trapezoid rule.
    """
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    x_axis = np.asarray(x_axis, dtype=np.float64).reshape(-1)

    mask = np.isfinite(y_pred) & np.isfinite(y_true) & np.isfinite(x_axis)
    if mask.sum() < 10:
        return _error_metrics(np.array([]), np.array([]), fractional_eps=fractional_eps)

    idx = np.argsort(x_axis[mask], kind="mergesort")
    xs = x_axis[mask][idx]
    yp = y_pred[mask][idx]
    yt = y_true[mask][idx]

    integ_pred = _cumulative_trapezoid(yp, xs)
    integ_true = _cumulative_trapezoid(yt, xs)
    return _error_metrics(integ_pred, integ_true, fractional_eps=fractional_eps)


def _apply_transform_forward(y_raw: torch.Tensor, transform_forward) -> torch.Tensor:
    if transform_forward is None:
        return y_raw
    return transform_forward(y_raw)


def _transform_derivs_1d(transform_forward, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return g'(t), g''(t) for scalar-output transform y=g(t), element-wise.
    """
    if transform_forward is None:
        one = torch.ones_like(t)
        zero = torch.zeros_like(t)
        return one, zero

    tg = t.detach().clone().requires_grad_(True)
    yg = transform_forward(tg)
    g1 = torch.autograd.grad(
        yg,
        tg,
        grad_outputs=torch.ones_like(yg),
        create_graph=True,
        retain_graph=True,
    )[0]
    if g1.grad_fn is None:
        g2 = torch.zeros_like(g1)
    else:
        g2 = torch.autograd.grad(
            g1,
            tg,
            grad_outputs=torch.ones_like(g1),
            create_graph=False,
            retain_graph=False,
        )[0]
    return g1.detach(), g2.detach()


def predict_with_derivatives(
    model,
    x_np: np.ndarray,
    *,
    transform_forward=None,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict y, dy/dx_i, d2y/dx_i2 for a model.

    Supports:
      - analytic derivative models exposing grad/grad_grad (NestyNet reference)
      - plain nn.Module fallback via autograd (Adam MLP)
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
        hdiag_t = torch.diagonal(h_t, offset=0, dim1=-2, dim2=-1)

        if transform_forward is not None:
            g1, g2 = _transform_derivs_1d(transform_forward, t_raw)
            y_t = _apply_transform_forward(t_raw, transform_forward)
            dt_dx = g_t
            d2t_dx2 = hdiag_t
            g_np = (g1.unsqueeze(1) * dt_dx).detach().cpu().numpy()
            h_np = (g2.unsqueeze(1) * (dt_dx ** 2) + g1.unsqueeze(1) * d2t_dx2).detach().cpu().numpy()
            return y_t.detach().cpu().numpy(), g_np, h_np

        return (
            t_raw.detach().cpu().numpy(),
            g_t.detach().cpu().numpy(),
            hdiag_t.detach().cpu().numpy(),
        )

    # Autograd fallback (MLP baseline)
    x_req = x_t.detach().clone().requires_grad_(True)
    y_raw = model(x_req)
    if not torch.is_tensor(y_raw):
        y_raw = torch.tensor(y_raw, dtype=dtype, device=device)
    y_raw = y_raw.reshape(-1)
    y_pred = _apply_transform_forward(y_raw, transform_forward).detach().cpu().numpy()

    g_full = torch.autograd.grad(
        y_raw,
        x_req,
        grad_outputs=torch.ones_like(y_raw),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if g_full is None:
        g_full = torch.zeros((n, nx), dtype=dtype, device=device)

    hdiag = []
    for i in range(nx):
        g_i = g_full[:, i]

        if not g_i.requires_grad:
            h_i = torch.zeros(n, dtype=dtype, device=device)
        else:
            h_full = torch.autograd.grad(
                g_i,
                x_req,
                grad_outputs=torch.ones_like(g_i),
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if h_full is None:
                h_i = torch.zeros(n, dtype=dtype, device=device)
            else:
                h_i = h_full[:, i]
        hdiag.append(h_i)

    grads_t = g_full
    hdiag_t = torch.stack(hdiag, dim=1)

    if transform_forward is not None:
        g1, g2 = _transform_derivs_1d(transform_forward, y_raw)
        dt_dx = grads_t
        d2t_dx2 = hdiag_t
        grads_t = g1.unsqueeze(1) * dt_dx
        hdiag_t = g2.unsqueeze(1) * (dt_dx ** 2) + g1.unsqueeze(1) * d2t_dx2

    return y_pred, grads_t.detach().cpu().numpy(), hdiag_t.detach().cpu().numpy()


def _eq_num(stem: str) -> int:
    m = re.match(r"pb(\d+)_", stem)
    if not m:
        return -1
    return int(m.group(1))


def _canonical_fit_link_name(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    n = str(name).strip().lower()
    if n in {"", "none", "identity", "id"}:
        return None
    if n in {"asinh", "arcsinh"}:
        return "asinh"
    raise ValueError(f"Unknown fit_y_link '{name}'. Supported: none, asinh")


def _apply_fit_link_numpy(y: np.ndarray, fit_y_link: Optional[str], fit_y_link_scale: float) -> np.ndarray:
    name = _canonical_fit_link_name(fit_y_link)
    y = np.asarray(y, dtype=np.float64)
    if name is None:
        return y
    if name == "asinh":
        s = float(fit_y_link_scale)
        if abs(s) < 1e-30:
            s = 1.0
        return np.arcsinh(y / s)
    raise ValueError(f"Unhandled fit_y_link '{fit_y_link}'")


def _predict_reference_y(
    model: torch.nn.Module,
    x_np: np.ndarray,
    *,
    transform_forward,
    dtype: torch.dtype,
    device: torch.device,
) -> np.ndarray:
    x_t = torch.as_tensor(x_np, dtype=dtype, device=device)
    with torch.no_grad():
        y_t = model(x_t)
        if transform_forward is not None:
            y_t = transform_forward(y_t)
        if not torch.is_tensor(y_t):
            y_t = torch.as_tensor(y_t, dtype=dtype, device=device)
        y_t = y_t.reshape(y_t.shape[0], -1)
    return y_t[:, 0].detach().cpu().numpy()


def compute_reference_stagea_acceptance(
    ref: Dict[str, Any],
    x_all: np.ndarray,
    y_all: np.ndarray,
    *,
    ref_loss_acceptable_base: float,
    ref_train_points: int,
    ref_val_points: int,
    ref_asinh_sanity_factor: float,
    ref_asinh_sanity_quantile: float,
    dtype: torch.dtype,
    device: torch.device,
) -> Dict[str, object]:
    """
    Reconstruct Stage-A acceptance diagnostics from saved reference model metadata.

    We reproduce the core thresholding used in Stage A:
      acceptable_raw = loss_acceptable_base * MAD(phi(y_train))^2
    and (for asinh fit-link) the y-space sanity gate:
      y_mse <= alpha * asinh_loss * quantile_q(s^2 + y_val^2)
    """
    y_all = np.asarray(y_all, dtype=np.float64).reshape(-1)
    x_all = np.asarray(x_all, dtype=np.float64)
    n_total = int(y_all.shape[0])
    validation_slice = paper1_validation_slice(
        n_total,
        train_points=ref_train_points,
        val_points=ref_val_points,
    )
    n_train = int(ref_train_points)
    n_val = int(validation_slice.stop - validation_slice.start)

    fit_y_link = _canonical_fit_link_name(ref.get("fit_y_link", None))
    fit_y_link_scale = float(ref.get("fit_y_link_scale", 1.0))
    val_loss = float(ref.get("val_loss", np.nan))

    y_train = y_all[:n_train]
    y_train_fit = _apply_fit_link_numpy(y_train, fit_y_link, fit_y_link_scale)
    y_med = float(np.median(y_train_fit))
    y_mad = float(np.median(np.abs(y_train_fit - y_med)))
    loss_scale = float(y_mad * y_mad) if (np.isfinite(y_mad) and y_mad > 0.0) else 1.0
    acceptable_raw = float(ref_loss_acceptable_base * loss_scale)
    loss_pass = bool(np.isfinite(val_loss) and (val_loss < acceptable_raw))

    asinh_yspace_ok = True
    asinh_y_mse = float("nan")
    asinh_y_mse_allowed = float("nan")
    asinh_D_ref = float("nan")
    if fit_y_link == "asinh":
        x_val = x_all[validation_slice]
        y_val = y_all[validation_slice]
        y_pred = _predict_reference_y(
            ref["model"],
            x_val,
            transform_forward=ref.get("transform_forward", None),
            dtype=dtype,
            device=device,
        )
        asinh_y_mse = float(np.mean((y_pred - y_val) ** 2))
        asinh_D_ref = float(np.quantile((fit_y_link_scale ** 2) + (y_val ** 2), float(ref_asinh_sanity_quantile)))
        asinh_y_mse_allowed = float(
            float(ref_asinh_sanity_factor) * max(float(val_loss), 1e-30) * max(float(asinh_D_ref), 1e-30)
        )
        asinh_yspace_ok = bool(
            np.isfinite(asinh_y_mse) and np.isfinite(asinh_y_mse_allowed) and (asinh_y_mse <= asinh_y_mse_allowed)
        )

    comparison_accept = bool(loss_pass if fit_y_link == "asinh" else (loss_pass and asinh_yspace_ok))

    return {
        "ref_stagea_accept": bool(loss_pass and asinh_yspace_ok),
        "ref_comparison_accept": comparison_accept,
        "ref_comparison_accept_policy": "fit_link_loss" if fit_y_link == "asinh" else "stagea_y_space",
        "ref_stagea_loss_pass": bool(loss_pass),
        "ref_stagea_asinh_yspace_ok": bool(asinh_yspace_ok),
        "ref_stagea_val_loss": float(val_loss),
        "ref_stagea_acceptable_raw": float(acceptable_raw),
        "ref_stagea_loss_scale": float(loss_scale),
        "ref_stagea_fit_y_link": fit_y_link,
        "ref_stagea_fit_y_link_scale": float(fit_y_link_scale),
        "ref_stagea_y_mse": float(asinh_y_mse),
        "ref_stagea_y_mse_allowed": float(asinh_y_mse_allowed),
        "ref_stagea_D_ref": float(asinh_D_ref),
        "ref_stagea_train_points": int(n_train),
        "ref_stagea_val_points": int(n_val),
    }


def _candidate_adam_paths(data_stem: str, adam_dir: Path) -> List[Path]:
    cands = []
    if data_stem.endswith("_data"):
        base = data_stem[:-len("_data")]
        cands.append(adam_dir / f"{base}_adam.pt")
    cands.append(adam_dir / f"{data_stem}_adam.pt")
    return cands


def _candidate_lbfgs_paths(data_stem: str, lbfgs_dir: Path) -> List[Path]:
    cands = []
    if data_stem.endswith("_data"):
        base = data_stem[:-len("_data")]
        cands.append(lbfgs_dir / f"{base}_adam_lbfgs.pt")
    cands.append(lbfgs_dir / f"{data_stem}_adam_lbfgs.pt")
    return cands


def _first_existing(candidates: List[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _reference_models_in(directory: Path) -> List[Path]:
    """Return one reference model per stem, preserving legacy .mod priority."""
    by_stem: Dict[str, Path] = {}
    for suffix in (".mod", ".pth", ".pt"):
        for path in sorted(directory.glob(f"*{suffix}")):
            by_stem.setdefault(path.stem, path)
    return [by_stem[stem] for stem in sorted(by_stem)]


def _same_stem_reference(directory: Path, stem: str) -> Optional[Path]:
    for suffix in (".mod", ".pth", ".pt"):
        path = directory / f"{stem}{suffix}"
        if path.exists():
            return path
    return None


def discover_equations(
    reference_dir: Path,
    adam_dir: Path,
    data_dir: Path,
    lbfgs_dir: Optional[Path] = None,
    asinh_adam_dir: Optional[Path] = None,
    asinh_lbfgs_dir: Optional[Path] = None,
    reference_override_dir: Optional[Path] = None,
    reference_override_dirs: Optional[List[Path]] = None,
) -> List[Dict[str, Path]]:
    """
    Find equations with all required artifacts:
      data csv, metadata txt, Adam model pt, and a NestyNet reference model.
    If lbfgs_dir is provided, matching Adam+L-BFGS checkpoints are included
    when present.
    If asinh checkpoint dirs are provided, matching transformed checkpoints are
    recorded and later preferred for references with fit_y_link=asinh. If a
    reference override directories are provided, same-stem .mod/.pth/.pt files
    there replace the primary reference path.
    """
    override_dirs: List[Path] = []
    if reference_override_dir is not None:
        override_dirs.append(reference_override_dir)
    if reference_override_dirs:
        override_dirs.extend(reference_override_dirs)

    rows = []
    for model_path in _reference_models_in(reference_dir):
        data_stem = model_path.stem
        data_path = data_dir / f"{data_stem}.csv"
        if not data_path.exists():
            continue

        base = data_stem[:-len("_data")] if data_stem.endswith("_data") else data_stem
        meta_path = data_dir / f"{base}_metadata.txt"
        if not meta_path.exists():
            continue

        adam_path = _first_existing(_candidate_adam_paths(data_stem, adam_dir))
        if adam_path is None:
            continue

        reference_mod_path = model_path
        reference_mod_source = "reference_dir"
        for reference_override_dir in override_dirs:
            override_path = _same_stem_reference(reference_override_dir, data_stem)
            if override_path is not None:
                reference_mod_path = override_path
                reference_mod_source = "reference_override_dir"
                break

        lbfgs_path = None
        if lbfgs_dir is not None:
            lbfgs_path = _first_existing(_candidate_lbfgs_paths(data_stem, lbfgs_dir))

        asinh_adam_path = None
        if asinh_adam_dir is not None:
            asinh_adam_path = _first_existing(_candidate_adam_paths(data_stem, asinh_adam_dir))

        asinh_lbfgs_path = None
        if asinh_lbfgs_dir is not None:
            asinh_lbfgs_path = _first_existing(_candidate_lbfgs_paths(data_stem, asinh_lbfgs_dir))

        row = {
            "equation": base,
            "data_stem": data_stem,
            "eq_num": _eq_num(data_stem),
            "data_path": data_path,
            "metadata_path": meta_path,
            "adam_path": adam_path,
            "reference_mod_path": reference_mod_path,
            "reference_mod_source": reference_mod_source,
        }
        if lbfgs_path is not None:
            row["lbfgs_path"] = lbfgs_path
        if asinh_adam_path is not None:
            row["asinh_adam_path"] = asinh_adam_path
        if asinh_lbfgs_path is not None:
            row["asinh_lbfgs_path"] = asinh_lbfgs_path
        rows.append(row)
    return rows


def load_baseline_model_specs(item: Dict[str, Path], ref: Dict[str, Any]) -> List[Dict[str, object]]:
    """Load Adam-family baselines, preferring transformed checkpoints for asinh refs."""
    fit_y_link = _canonical_fit_link_name(ref.get("fit_y_link", None))
    use_asinh_baseline = bool(fit_y_link == "asinh" and item.get("asinh_adam_path") is not None)

    adam_path = item["asinh_adam_path"] if use_asinh_baseline else item["adam_path"]
    lbfgs_path = item.get("asinh_lbfgs_path") if use_asinh_baseline else item.get("lbfgs_path")
    baseline_coordinate = "centered_asinh" if use_asinh_baseline else "raw_y"
    reference_checkpoint = ref.get("checkpoint")

    def validate_against_reference(checkpoint: Dict, path: Path) -> None:
        if not isinstance(reference_checkpoint, dict):
            return
        expected_train = reference_checkpoint.get("ndata_train")
        expected_val = reference_checkpoint.get("ndata_val")
        if expected_train is None or expected_val is None:
            return
        validate_checkpoint_split(
            checkpoint,
            ndata_train=int(expected_train),
            ndata_val=int(expected_val),
            label=f"Baseline checkpoint {path}",
        )

    adam_model, adam_checkpoint = load_trained_model(adam_path)
    validate_against_reference(adam_checkpoint, adam_path)
    adam_transform_meta = target_transform_from_checkpoint(adam_checkpoint)
    specs = [
        {
            "model_type": "adam",
            "model": adam_model,
            "transform_forward": checkpoint_transform_forward(adam_checkpoint),
            "checkpoint_path": adam_path,
            "target_transform": adam_transform_meta.get("name", "identity"),
            "baseline_coordinate": baseline_coordinate,
        }
    ]

    if lbfgs_path is not None:
        lbfgs_model, lbfgs_checkpoint = load_trained_model(lbfgs_path)
        validate_against_reference(lbfgs_checkpoint, lbfgs_path)
        lbfgs_transform_meta = target_transform_from_checkpoint(lbfgs_checkpoint)
        specs.append(
            {
                "model_type": "adam_lbfgs",
                "model": lbfgs_model,
                "transform_forward": checkpoint_transform_forward(lbfgs_checkpoint),
                "checkpoint_path": lbfgs_path,
                "target_transform": lbfgs_transform_meta.get("name", "identity"),
                "baseline_coordinate": baseline_coordinate,
            }
        )
    return specs


def validate_reference_model_split(
    ref: Dict[str, Any],
    *,
    ndata_train: int,
    ndata_val: int,
    path: Path,
) -> None:
    """Check native reference metadata against the requested figure split."""
    checkpoint = ref.get("checkpoint")
    if not isinstance(checkpoint, dict):
        return
    validate_checkpoint_split(
        checkpoint,
        ndata_train=ndata_train,
        ndata_val=ndata_val,
        label=f"NestyNet reference checkpoint {path}",
    )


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
    """Compute all metrics for one equation and both model types."""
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
    y = y_all[validation_slice]
    evaluation_info = {
        "evaluation_split_policy": "contiguous_validation",
        "evaluation_start_index": int(validation_slice.start),
        "evaluation_points": int(x.shape[0]),
    }

    formula = parse_formula_sympy(item["metadata_path"])
    f_truth = make_torch_formula(formula, var_names)
    _, g_true, h_true = compute_truth_derivatives(f_truth, x, dtype=dtype, device=device)

    rows: List[Dict[str, object]] = []

    # Load models
    ref = load_reference_model(str(item["reference_mod_path"]), device=device, dtype=dtype)
    validate_reference_model_split(
        ref,
        ndata_train=ref_train_points,
        ndata_val=ref_val_points,
        path=item["reference_mod_path"],
    )
    nestynet_model = ref["model"]
    transform_forward = ref.get("transform_forward", None)

    # Reconstruct Stage-A acceptance diagnostics for the saved reference model.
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

    for spec in model_specs:
        model_type = str(spec["model_type"])
        model = spec["model"]
        tfwd = spec["transform_forward"]
        y_pred, g_pred, h_pred = predict_with_derivatives(
            model,
            x,
            transform_forward=tfwd,
            dtype=dtype,
            device=device,
        )

        # Function metric (single scalar target y)
        m0 = _error_metrics(y_pred, y, fractional_eps=fractional_eps)
        rows.append({
            "equation": item["equation"],
            "data_stem": item["data_stem"],
            "eq_num": item["eq_num"],
            "model_type": model_type,
            "checkpoint_path": str(spec["checkpoint_path"]),
            "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
            "model_target_transform": spec["target_transform"],
            "baseline_coordinate": spec["baseline_coordinate"],
            "metric_kind": "function",
            "derivative_order": 0,
            "variable": "y",
            **evaluation_info,
            **ref_accept,
            **m0,
        })

        # Integral profile metric per axis
        for i, vn in enumerate(var_names):
            mi = _integral_profile_metrics(y_pred, y, x[:, i], fractional_eps=fractional_eps)
            rows.append({
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "model_type": model_type,
                "checkpoint_path": str(spec["checkpoint_path"]),
                "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                "model_target_transform": spec["target_transform"],
                "baseline_coordinate": spec["baseline_coordinate"],
                "metric_kind": "integral",
                "derivative_order": -1,
                "variable": vn,
                **evaluation_info,
                **ref_accept,
                **mi,
            })

        # First and second derivatives per axis
        for i, vn in enumerate(var_names):
            m1 = _error_metrics(g_pred[:, i], g_true[:, i], fractional_eps=fractional_eps)
            rows.append({
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "model_type": model_type,
                "checkpoint_path": str(spec["checkpoint_path"]),
                "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                "model_target_transform": spec["target_transform"],
                "baseline_coordinate": spec["baseline_coordinate"],
                "metric_kind": "derivative1",
                "derivative_order": 1,
                "variable": vn,
                **evaluation_info,
                **ref_accept,
                **m1,
            })

            m2 = _error_metrics(h_pred[:, i], h_true[:, i], fractional_eps=fractional_eps)
            rows.append({
                "equation": item["equation"],
                "data_stem": item["data_stem"],
                "eq_num": item["eq_num"],
                "model_type": model_type,
                "checkpoint_path": str(spec["checkpoint_path"]),
                "reference_mod_source": item.get("reference_mod_source", "reference_dir"),
                "model_target_transform": spec["target_transform"],
                "baseline_coordinate": spec["baseline_coordinate"],
                "metric_kind": "derivative2",
                "derivative_order": 2,
                "variable": vn,
                **evaluation_info,
                **ref_accept,
                **m2,
            })

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Adam vs NestyNet paper metrics (f, f', f'', integral)"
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
        default=str((SCRIPT_DIR / "results" / "adam_vs_nestynet_paper_metrics.csv").resolve()),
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
        default=DEFAULT_PAPER1_VAL_POINTS,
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
