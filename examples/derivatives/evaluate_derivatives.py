# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Evaluate derivatives (f, f', f'') from trained NestyNet models.

This module provides:
- Analytic derivative computation using NestyNet's built-in methods
- Comparison with numerical derivatives (finite differences)
- Comparison with true derivatives when equation is known
- Visualization utilities

The DualSegmentedAdaptor computes derivatives via chain rule:
    f(x) = g(h(x)) where h = model2(model1(x))
    f'(x) = g'(h) * h'(x) = g'(h) * model2'(model1) * model1'(x)
"""

import os
import pathlib
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch

import nestynet
from nestynet.default_setup import dtype, np_dtype


def _canonical_fit_link_name(name: Optional[str]) -> Optional[str]:
    """Canonicalize fit-link names used during SR training."""
    if name is None:
        return None
    n = str(name).strip().lower()
    if n in {"", "none", "identity", "id"}:
        return None
    if n in {"asinh", "arcsinh"}:
        return "asinh"
    raise ValueError(f"Unknown fit_y_link '{name}'. Supported: none, asinh")


def _apply_fit_link_torch(
    y: torch.Tensor,
    name: Optional[str],
    scale: float = 1.0,
) -> torch.Tensor:
    """Apply fit-link transform used for residual/loss conditioning."""
    n = _canonical_fit_link_name(name)
    if n is None:
        return y
    if n == "asinh":
        s = float(scale)
        if abs(s) < 1e-30:
            s = 1.0
        return torch.asinh(y / s)
    raise ValueError(f"Unhandled fit_y_link '{name}'")


def _normalize_transform_forward(transform) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """Accept either a transform object with apply_forward or a direct callable."""
    if transform is None:
        return None
    if hasattr(transform, "apply_forward"):
        return transform.apply_forward
    if callable(transform):
        return transform
    raise TypeError(f"Unsupported transform type: {type(transform)}")


def _iter_models(model_spec: Union[Tuple[Any, Any], Any]):
    """Yield model modules from either tuple-model or single-model specification."""
    if isinstance(model_spec, tuple):
        for m in model_spec:
            yield m
    else:
        yield model_spec


def _set_eval_mode(model_spec: Union[Tuple[Any, Any], Any], is_eval: bool) -> None:
    """Switch model(s) between train/eval mode."""
    for m in _iter_models(model_spec):
        if is_eval:
            m.eval()
        else:
            m.train()


def _forward_untransformed(model_spec: Union[Tuple[Any, Any], Any], x: torch.Tensor) -> torch.Tensor:
    """Forward pass in model output-space (before optional output transform)."""
    if isinstance(model_spec, tuple):
        model1, model2 = model_spec
        return model2(model1(x))
    return model_spec(x)


def _compute_transform_derivatives(
    transform_forward: Callable,
    t: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute g(t), g'(t), g''(t) for an outer transformation using autograd.

    Args:
        transform_forward: The forward transform y = g(t)
        t: NN output tensor of shape (N, Nyvars)

    Returns:
        g_t: g(t) of shape (N, Nyvars)
        g_prime: g'(t) of shape (N, Nyvars)
        g_double_prime: g''(t) of shape (N, Nyvars)
    """
    t_grad = t.detach().clone().requires_grad_(True)

    # Compute g(t)
    g_t = transform_forward(t_grad)

    # Check if this is effectively an identity transform (g(t) = t)
    # by checking if g_t shares the same data as t_grad
    if g_t.data_ptr() == t_grad.data_ptr():
        # Identity transform: g'(t) = 1, g''(t) = 0
        g_prime = torch.ones_like(t)
        g_double_prime = torch.zeros_like(t)
        return g_t.detach(), g_prime, g_double_prime

    # Compute g'(t) via autograd
    # We need element-wise derivatives, so sum and take grad
    g_prime_list = []
    g_double_prime_list = []

    for j in range(t.shape[1]):  # For each output dimension
        # First derivative
        grad_outputs = torch.zeros_like(g_t)
        grad_outputs[:, j] = 1.0
        g_prime_j = torch.autograd.grad(
            g_t, t_grad, grad_outputs=grad_outputs,
            create_graph=True, retain_graph=True
        )[0][:, j]  # (N,)
        g_prime_list.append(g_prime_j)

        # Second derivative - handle case where g' is constant (no grad_fn)
        if g_prime_j.grad_fn is None:
            # g'(t) is constant, so g''(t) = 0
            g_double_prime_j = torch.zeros_like(g_prime_j)
        else:
            grad_outputs2 = torch.ones_like(g_prime_j)
            g_double_prime_j = torch.autograd.grad(
                g_prime_j, t_grad, grad_outputs=grad_outputs2,
                create_graph=False, retain_graph=True
            )[0][:, j]  # (N,)
        g_double_prime_list.append(g_double_prime_j)

    g_prime = torch.stack(g_prime_list, dim=1)  # (N, Nyvars)
    g_double_prime = torch.stack(g_double_prime_list, dim=1)  # (N, Nyvars)

    return g_t.detach(), g_prime.detach(), g_double_prime.detach()


def _compute_dual_model_derivatives(
    model1,
    model2,
    x: torch.Tensor,
    transform_forward: Optional[Callable] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute f, f', f'' from DualSegmentedAdaptor models.

    The model computes: t = model2(model1(x))
    If transform_forward is provided: y = g(t) where g is the forward transform

    For derivatives with outer transform, we use the full chain rule:
        dy/dx = g'(t) * dt/dx
        d²y/dx² = g''(t) * (dt/dx)² + g'(t) * d²t/dx²

    Args:
        model1: First stage model (NestyNet_Model wrapping x -> hidden)
        model2: Second stage model (NestyNet_Model wrapping hidden -> output)
        x: Input tensor of shape (N, Nxvars)
        transform_forward: Optional outer transform y = g(t)

    Returns:
        Dict with 'f', 'df' (Jacobian), 'ddf' (Hessian diagonal/trace)
    """
    model1.eval()
    model2.eval()

    # Access base models for analytic derivatives
    base1 = model1.base_model
    base2 = model2.base_model

    with torch.no_grad():
        # Forward pass through model1
        h1 = model1(x)  # (N, Nout_mid)

        # Forward pass through model2
        t = model2(h1)  # (N, Nyvars)

        # Compute first derivatives using analytic gradients
        # dt/dx = (dt/dh1) @ (dh1/dx) via chain rule

        # Get model1 gradients: dh1/dx, shape (N, Nout_mid, Nxvars)
        dh1_dx = base1.grad(x)

        # Get model2 gradients at h1: dt/dh1, shape (N, Nyvars, Nout_mid)
        dt_dh1 = base2.grad(h1)

        # Chain rule: dt/dx = dt/dh1 @ dh1/dx
        # (N, Nyvars, Nout_mid) @ (N, Nout_mid, Nxvars) -> (N, Nyvars, Nxvars)
        dt_dx = torch.bmm(dt_dh1, dh1_dx)

        # Get model1 Hessians: d2h1/dx2
        d2h1_dx2 = base1.grad_grad(x)  # (N, Nout_mid, Nxvars, Nxvars)

        # Get model2 Hessians at h1
        d2t_dh12 = base2.grad_grad(h1)  # (N, Nyvars, Nout_mid, Nout_mid)

        N, Nyvars = t.shape
        Nxvars = x.shape[1]

        # Compute Laplacian of t (before outer transform)
        # d²t/dx² = sum_i [sum_k,l d2t/dh1_k dh1_l * dh1_k/dx_i * dh1_l/dx_i
        #                  + sum_k dt/dh1_k * d2h1_k/dx_i²]
        laplacian_t = torch.zeros(N, Nyvars, device=x.device, dtype=x.dtype)

        # Also compute sum of squared gradients: sum_i (dt/dx_i)²
        # Needed for outer transform chain rule
        dt_dx_squared_sum = torch.zeros(N, Nyvars, device=x.device, dtype=x.dtype)

        for i in range(Nxvars):
            # dh1/dx_i: (N, Nout_mid)
            dh1_dxi = dh1_dx[:, :, i]  # (N, Nout_mid)

            # dt/dx_i: (N, Nyvars)
            dt_dxi = dt_dx[:, :, i]  # (N, Nyvars)
            dt_dx_squared_sum += dt_dxi ** 2

            for out_idx in range(Nyvars):
                # Term 1: sum_k,l d2t/dh1_k dh1_l * dh1_k/dx_i * dh1_l/dx_i
                hess = d2t_dh12[:, out_idx, :, :]  # (N, Nout_mid, Nout_mid)
                term1 = torch.bmm(
                    torch.bmm(dh1_dxi.unsqueeze(1), hess),
                    dh1_dxi.unsqueeze(2)
                ).squeeze(-1).squeeze(-1)

                # Term 2: sum_k dt/dh1_k * d2h1_k/dx_i²
                d2h1_dxi2 = d2h1_dx2[:, :, i, i]  # (N, Nout_mid)
                dt_dh1_out = dt_dh1[:, out_idx, :]  # (N, Nout_mid)
                term2 = (dt_dh1_out * d2h1_dxi2).sum(dim=1)  # (N,)

                laplacian_t[:, out_idx] += term1 + term2

    # Apply outer transform chain rule if needed
    if transform_forward is not None:
        # Compute g(t), g'(t), g''(t) using autograd
        f, g_prime, g_double_prime = _compute_transform_derivatives(transform_forward, t)

        # dy/dx = g'(t) * dt/dx
        # g_prime is (N, Nyvars), dt_dx is (N, Nyvars, Nxvars)
        df_dx = g_prime.unsqueeze(2) * dt_dx  # (N, Nyvars, Nxvars)

        # d²y/dx² (Laplacian) = g''(t) * sum_i(dt/dx_i)² + g'(t) * Laplacian(t)
        laplacian_f = g_double_prime * dt_dx_squared_sum + g_prime * laplacian_t
    else:
        f = t
        df_dx = dt_dx
        laplacian_f = laplacian_t

    model1.train()
    model2.train()

    return {
        'f': f,
        'df': df_dx,  # Jacobian (N, Nyvars, Nxvars)
        'ddf': laplacian_f,  # Laplacian (N, Nyvars)
        't': t,  # Untransformed output
        'dt_dx': dt_dx,  # NN output gradient (before transform)
    }


def _compute_generic_model_derivatives(
    model,
    x: torch.Tensor,
    transform_forward: Optional[Callable] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute f, f', f'' from a single analytic-derivative-capable NestyNet adaptor.

    Expected model API:
      - forward(x) -> (N, Nyvars)
      - grad(x) -> (N, Nyvars, Nxvars)
      - grad_grad(x) -> (N, Nyvars, Nxvars, Nxvars)
    """
    model.eval()

    if not hasattr(model, "grad") or not hasattr(model, "grad_grad"):
        raise AttributeError(
            "Model must expose analytic derivatives via .grad and .grad_grad methods."
        )

    with torch.no_grad():
        t = model(x)
        dt_dx = model.grad(x)
        d2t_dx2 = model.grad_grad(x)

        # Normalize shapes for single-output implementations that may omit Nyvars dim.
        if dt_dx.dim() == 2:  # (N, Nxvars) -> (N, 1, Nxvars)
            dt_dx = dt_dx.unsqueeze(1)
        if d2t_dx2.dim() == 3:  # (N, Nxvars, Nxvars) -> (N, 1, Nxvars, Nxvars)
            d2t_dx2 = d2t_dx2.unsqueeze(1)

        # Laplacian(t) = trace(Hessian_t) over input dimensions.
        laplacian_t = d2t_dx2.diagonal(offset=0, dim1=2, dim2=3).sum(dim=2)
        dt_dx_squared_sum = (dt_dx ** 2).sum(dim=2)

    if transform_forward is not None:
        f, g_prime, g_double_prime = _compute_transform_derivatives(transform_forward, t)
        df_dx = g_prime.unsqueeze(2) * dt_dx
        laplacian_f = g_double_prime * dt_dx_squared_sum + g_prime * laplacian_t
    else:
        f = t
        df_dx = dt_dx
        laplacian_f = laplacian_t

    model.train()

    return {
        'f': f,
        'df': df_dx,
        'ddf': laplacian_f,
        't': t,
        'dt_dx': dt_dx,
    }


def compute_model_derivatives(
    model: Union[Tuple[Any, Any], Any],
    x: torch.Tensor,
    transform_forward: Optional[Callable] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute derivatives for either:
      - tuple model: (model1, model2) DualSegmentedAdaptor chain
      - single model: analytic AST/Composite adaptor exposing grad/grad_grad
    """
    if isinstance(model, tuple):
        if len(model) != 2:
            raise ValueError("Tuple model must contain exactly (model1, model2).")
        model1, model2 = model
        return _compute_dual_model_derivatives(model1, model2, x, transform_forward=transform_forward)

    return _compute_generic_model_derivatives(model, x, transform_forward=transform_forward)


def numerical_derivatives(
    f_fn: Callable,
    x: torch.Tensor,
    eps: float = 1e-5,
) -> Dict[str, torch.Tensor]:
    """
    Compute numerical derivatives using finite differences.

    Args:
        f_fn: Function to differentiate, takes (N, Nxvars) -> (N, Nyvars)
        x: Input tensor of shape (N, Nxvars)
        eps: Finite difference step size

    Returns:
        Dict with 'f', 'df' (Jacobian), 'ddf' (Hessian diagonal)
    """
    N, Nxvars = x.shape

    with torch.no_grad():
        f0 = f_fn(x)  # (N, Nyvars)
        Nyvars = f0.shape[1]

        # First derivatives: df/dx_i = (f(x+eps*e_i) - f(x-eps*e_i)) / (2*eps)
        df = torch.zeros(N, Nyvars, Nxvars, device=x.device, dtype=x.dtype)

        for i in range(Nxvars):
            x_plus = x.clone()
            x_minus = x.clone()
            x_plus[:, i] += eps
            x_minus[:, i] -= eps

            f_plus = f_fn(x_plus)
            f_minus = f_fn(x_minus)

            df[:, :, i] = (f_plus - f_minus) / (2 * eps)

        # Second derivatives (diagonal): d2f/dx_i^2 = (f+ - 2*f0 + f-) / eps^2
        ddf = torch.zeros(N, Nyvars, Nxvars, device=x.device, dtype=x.dtype)

        for i in range(Nxvars):
            x_plus = x.clone()
            x_minus = x.clone()
            x_plus[:, i] += eps
            x_minus[:, i] -= eps

            f_plus = f_fn(x_plus)
            f_minus = f_fn(x_minus)

            ddf[:, :, i] = (f_plus - 2 * f0 + f_minus) / (eps ** 2)

        # Laplacian = sum of diagonal
        laplacian = ddf.sum(dim=2)  # (N, Nyvars)

    return {
        'f': f0,
        'df': df,
        'ddf': ddf,
        'laplacian': laplacian,
    }


def evaluate_model_derivatives(
    model: Union[Tuple[Any, Any], Any],
    filepath: str,
    transform,
    device: torch.device,
    dtype: torch.dtype,
    np_dtype: np.dtype,
    fit_y_link: Optional[str] = None,
    fit_y_link_scale: float = 1.0,
    n_samples: int = 1000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate model derivatives against numerical derivatives.

    Args:
        model: Tuple of (model1, model2), or a single analytic adaptor model
        filepath: Path to data CSV file
        transform: Transformation object with apply_forward, or direct callable
        device: PyTorch device
        dtype: PyTorch dtype
        np_dtype: NumPy dtype
        fit_y_link: Optional fit-link used for training residuals (e.g., 'asinh')
        fit_y_link_scale: Scale for fit-link transform
        n_samples: Number of samples for evaluation
        verbose: Print detailed output

    Returns:
        Dict with derivative metrics
    """
    transform_forward = _normalize_transform_forward(transform)
    fit_link_name = _canonical_fit_link_name(fit_y_link)

    # Load validation data
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)

    # Select subset for evaluation
    n_eval = min(n_samples, len(x_data))
    indices = np.random.choice(len(x_data), n_eval, replace=False)

    x_tensor = torch.tensor(x_data.values[indices], dtype=dtype, device=device)
    y_tensor = torch.tensor(y_data.values[indices], dtype=dtype, device=device)

    # Compute model derivatives (analytic)
    model_derivs = compute_model_derivatives(
        model,
        x_tensor,
        transform_forward=transform_forward,
    )

    # Create forward function for numerical derivatives
    def f_fn(x):
        _set_eval_mode(model, True)
        with torch.no_grad():
            t = _forward_untransformed(model, x)
            if transform_forward is not None:
                return transform_forward(t)
            return t

    # Compute numerical derivatives
    num_derivs = numerical_derivatives(f_fn, x_tensor, eps=1e-5)

    # Compare
    f_pred = model_derivs['f']
    df_pred = model_derivs['df']
    df_num = num_derivs['df']
    laplacian_pred = model_derivs['ddf']
    laplacian_num = num_derivs['laplacian']

    # MSE metrics
    f_mse = torch.mean((f_pred - y_tensor) ** 2).item()
    df_mse = torch.mean((df_pred - df_num) ** 2).item()
    ddf_mse = torch.mean((laplacian_pred - laplacian_num) ** 2).item()

    # Relative errors
    f_rel = (torch.abs(f_pred - y_tensor) / (torch.abs(y_tensor) + 1e-10)).mean().item()
    df_rel = (torch.abs(df_pred - df_num) / (torch.abs(df_num) + 1e-10)).mean().item()
    ddf_rel = (torch.abs(laplacian_pred - laplacian_num) / (torch.abs(laplacian_num) + 1e-10)).mean().item()

    # Optional fit-link-space function MSE (matches how SR fit residuals were measured)
    f_mse_fit_link = None
    if fit_link_name is not None:
        y_link = _apply_fit_link_torch(y_tensor, fit_link_name, fit_y_link_scale)
        f_link = _apply_fit_link_torch(f_pred, fit_link_name, fit_y_link_scale)
        f_mse_fit_link = torch.mean((f_link - y_link) ** 2).item()

    if verbose:
        print(f"\nDerivative Evaluation (n={n_eval} samples):")
        print(f"  f  MSE: {f_mse:.6e}, Rel: {f_rel:.6e}")
        print(f"  f' MSE: {df_mse:.6e}, Rel: {df_rel:.6e}")
        print(f"  f'' MSE (Laplacian): {ddf_mse:.6e}, Rel: {ddf_rel:.6e}")
        if f_mse_fit_link is not None:
            print(
                f"  f  MSE ({fit_link_name}, scale={float(fit_y_link_scale):.6g}): "
                f"{f_mse_fit_link:.6e}"
            )

    return {
        'n_samples': n_eval,
        'f_mse': f_mse,
        'f_rel': f_rel,
        'df_mse': df_mse,
        'df_rel': df_rel,
        'ddf_mse': ddf_mse,
        'ddf_rel': ddf_rel,
        'fit_y_link': fit_link_name,
        'fit_y_link_scale': float(fit_y_link_scale),
        'f_mse_fit_link': f_mse_fit_link,
    }


def _callable_name(fn: Optional[Callable]) -> str:
    """Best-effort name for transform callables/modules."""
    if fn is None:
        return "identity"
    if hasattr(fn, "__name__"):
        return str(fn.__name__)
    return fn.__class__.__name__


def find_reference_model_for_data(data_filepath: str, reference_dir: str) -> Optional[str]:
    """Resolve a same-stem native or SR reference model for a CSV filepath."""
    if reference_dir is None:
        return None
    stem = pathlib.Path(data_filepath).stem
    for suffix in (".mod", ".pth", ".pt"):
        candidate = os.path.join(reference_dir, f"{stem}{suffix}")
        if os.path.exists(candidate):
            return candidate
    return None


def load_sr_reference_model(
    reference_model_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """
    Load a NestyNet_SR reference model (.mod) saved by run_SR.py.

    Returns:
        Dict containing:
          - model
          - transform_forward
          - fit_y_link / fit_y_link_scale
          - metadata (Nxvars, val_loss, y_op_name, source, checkpoint_path)
    """
    try:
        from nestynet_sr.sr_core.bridges import sync_ast_num_segments_from_state_dict
        from nestynet_sr.sr_search.config import ModelHyperparams
        from nestynet_sr.sr_search.model_builders import LeafBuilder, build_composite_ast
    except Exception as e:
        raise ImportError(
            "Could not import nestynet_sr modules required to load .mod reference models."
        ) from e

    saved = torch.load(reference_model_path, map_location=device, weights_only=False)
    ast_mod = saved.get("ast", None)
    state_dict = saved.get("model_state_dict", None)
    if ast_mod is None or state_dict is None:
        raise ValueError(
            f"Reference model '{reference_model_path}' is missing required keys "
            "'ast' or 'model_state_dict'."
        )

    sync_ast_num_segments_from_state_dict(ast_mod, state_dict)

    model_hp = ModelHyperparams()
    leaf_builder = LeafBuilder(model_hp, device=device, dtype=dtype)
    model, _, _ = build_composite_ast(
        ast_mod,
        num_segments=None,  # preserve per-atom settings from AST
        dual_layer=None,  # preserve per-atom settings from AST
        leaf_builder=leaf_builder,
        device=device,
        dtype=dtype,
    )
    model.load_state_dict(state_dict)

    # Preserve x-transform metadata if available (for downstream reporting/debug).
    try:
        setattr(model, "_x_transform", saved.get("x_transform", {}))
    except Exception:
        pass

    fit_y_link = saved.get("fit_y_link", None)
    fit_y_link_scale = float(saved.get("fit_y_link_scale", 1.0))
    val_loss = saved.get("val_loss", None)
    y_op_name = None
    transform_forward = saved.get("y_op_inv", None)

    # Read optional companion state metadata.
    state_path = str(pathlib.Path(reference_model_path).with_suffix(".state.pkl"))
    if os.path.exists(state_path):
        try:
            with open(state_path, "rb") as f:
                state_meta = pickle.load(f)
            y_op_name = state_meta.get("y_op_name", y_op_name)
            if fit_y_link is None:
                fit_y_link = state_meta.get("fit_y_link", None)
            if (
                abs(fit_y_link_scale - 1.0) < 1e-15
                and state_meta.get("fit_y_link_scale", None) is not None
            ):
                fit_y_link_scale = float(state_meta.get("fit_y_link_scale"))
            if val_loss is None:
                val_loss = state_meta.get("val_loss", None)
        except Exception:
            # Keep loading robust if companion metadata is absent/corrupted.
            pass

    return {
        "model": model,
        "transform_forward": transform_forward,
        "fit_y_link": fit_y_link,
        "fit_y_link_scale": fit_y_link_scale,
        "Nxvars": saved.get("Nxvars", None),
        "val_loss": val_loss,
        "y_op_name": y_op_name,
        "source": "sr_reference_mod",
        "checkpoint_path": reference_model_path,
    }


def load_native_dual_reference_model(
    reference_model_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Load a native NestyNet dual-layer checkpoint saved by ``fit_aifeyn.py``."""
    saved = torch.load(reference_model_path, map_location=device, weights_only=False)

    required = (
        "Nxvars",
        "Nyvars",
        "Nout_mid",
        "num_segments",
        "model1_state_dict",
        "model2_state_dict",
    )
    missing = [key for key in required if key not in saved]
    if missing:
        raise ValueError(
            f"Native reference model '{reference_model_path}' is missing required keys: "
            + ", ".join(missing)
        )

    nxvars = int(saved["Nxvars"])
    nyvars = int(saved["Nyvars"])
    nout_mid = int(saved["Nout_mid"])
    num_segments = int(saved["num_segments"])
    model_base_name = str(saved.get("model_base_name", "G_Model"))
    model_scale = float(saved.get("model_scale", saved.get("Gmodel_scale", 0.1)))
    model1_seg_width = saved.get("model1_seg_width", 1)
    model2_seg_width = saved.get("model2_seg_width", None)

    model1_kwargs = {}
    if model1_seg_width is not None:
        model1_kwargs["seg_width"] = int(model1_seg_width)
    model2_kwargs = {}
    if model2_seg_width is not None:
        model2_kwargs["seg_width"] = int(model2_seg_width)

    model1 = nestynet.nets.NestyNet_Model(
        model_base_name,
        nout_mid,
        nxvars,
        num_segments,
        model_scale,
        dtype,
        device,
        **model1_kwargs,
    ).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(
        model_base_name,
        nyvars,
        nout_mid,
        num_segments,
        model_scale,
        dtype,
        device,
        **model2_kwargs,
    ).to(device).to(dtype)
    # LM checkpoints can contain zero-sized ``c_fit`` compatibility aliases
    # that are absent until a model enters the corresponding fit block.
    model1.load_state_dict(saved["model1_state_dict"], strict=False)
    model2.load_state_dict(saved["model2_state_dict"], strict=False)

    segments = torch.arange(num_segments, device=device)
    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=segments,
        block_size_target=saved.get("model1_block_size_target", None),
        shuffle_parameters=False,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=segments,
        block_size_target=saved.get("model2_block_size_target", None),
        shuffle_parameters=False,
    )
    model = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    model.eval()

    transform_name = str(saved.get("transform_name", "identity"))
    transform_forward = None
    if transform_name not in {"", "identity", "none"}:
        try:
            from fit_utils import TRANSFORMATIONS
        except ImportError:
            from examples.derivatives.fit_utils import TRANSFORMATIONS
        if transform_name not in TRANSFORMATIONS:
            raise ValueError(
                f"Unknown native checkpoint transform_name '{transform_name}'"
            )
        transform_forward = TRANSFORMATIONS[transform_name]().apply_forward

    return {
        "model": model,
        "transform_forward": transform_forward,
        "fit_y_link": saved.get("fit_y_link", None),
        "fit_y_link_scale": float(saved.get("fit_y_link_scale", 1.0)),
        "Nxvars": nxvars,
        "val_loss": saved.get("best_val_loss", saved.get("val_loss", None)),
        "y_op_name": saved.get("y_op_name", transform_name),
        "source": saved.get("source", "native_dual_checkpoint"),
        "checkpoint_path": reference_model_path,
        "checkpoint": saved,
    }


def load_reference_model(
    reference_model_path: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Load either an SR ``.mod`` reference or a native dual ``.pt/.pth`` one."""
    suffix = pathlib.Path(reference_model_path).suffix.lower()
    if suffix == ".mod":
        return load_sr_reference_model(reference_model_path, device=device, dtype=dtype)
    if suffix in {".pt", ".pth"}:
        return load_native_dual_reference_model(
            reference_model_path,
            device=device,
            dtype=dtype,
        )
    raise ValueError(
        f"Unsupported reference-model suffix '{suffix}' for {reference_model_path}; "
        "expected .mod, .pt, or .pth"
    )


def load_model_and_evaluate(
    checkpoint_path: str,
    data_filepath: str,
    device: torch.device,
    dtype: torch.dtype,
    np_dtype: np.dtype,
    n_samples: int = 1000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load a saved model checkpoint (.pt, .pth, or .mod) and evaluate derivatives.

    - `.pt/.pth`: local DualSegmentedAdaptor checkpoint from fit_aifeyn.py
    - `.mod`  : reference model from SRBench_0.000/results_ref
    - `.state.pkl`: companion state file (auto-resolved to matching `.mod`)
    """
    ckpt_path = checkpoint_path
    if ckpt_path.endswith(".state.pkl"):
        mod_candidate = ckpt_path[:-len(".state.pkl")] + ".mod"
        if os.path.exists(mod_candidate):
            ckpt_path = mod_candidate

    ref = load_reference_model(ckpt_path, device=device, dtype=dtype)
    if verbose:
        print(f"Loaded reference model from {ckpt_path}")
        if ref.get("Nxvars", None) is not None:
            print(f"  Nxvars: {ref['Nxvars']}")
        print(
            "  Output transform: "
            f"{ref.get('y_op_name') or _callable_name(ref.get('transform_forward'))}"
        )
        fit_name = _canonical_fit_link_name(ref.get("fit_y_link"))
        if fit_name is not None:
            print(
                f"  fit_y_link: {fit_name} "
                f"(scale={float(ref.get('fit_y_link_scale', 1.0)):.6g})"
            )
        val_loss = ref.get("val_loss", None)
        if val_loss is not None:
            print(f"  Validation loss (fit coordinate): {float(val_loss):.6e}")

    return evaluate_model_derivatives(
        model=ref["model"],
        filepath=data_filepath,
        transform=ref.get("transform_forward", None),
        device=device,
        dtype=dtype,
        np_dtype=np_dtype,
        fit_y_link=ref.get("fit_y_link"),
        fit_y_link_scale=float(ref.get("fit_y_link_scale", 1.0)),
        n_samples=n_samples,
        verbose=verbose,
    )


if __name__ == "__main__":
    """Command-line interface for derivative evaluation."""
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate NestyNet model derivatives')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pth, .mod, or .state.pkl)')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data CSV file')
    parser.add_argument('--n_samples', type=int, default=1000,
                        help='Number of samples for evaluation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    # Initialize
    from nestynet.default_setup import initialize_environment
    initialize_environment(seed=args.seed)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Evaluate
    metrics = load_model_and_evaluate(
        checkpoint_path=args.checkpoint,
        data_filepath=args.data,
        device=device,
        dtype=dtype,
        np_dtype=np_dtype,
        n_samples=args.n_samples,
        verbose=True,
    )

    print("\nFinal Metrics:")
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.6e}")
        else:
            print(f"  {key}: {val}")
