# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Fitting utilities for NestyNet models with outer transformation support.

This module provides:
- Transformation class and 23 transformation factories
- Prescan selection for optimal outer transformation
- Model creation and training with DualSegmentedAdaptor
- Helper functions for AI Feynman equations

The code is adapted from nestynet_sr/sr_search/outer_selection.py to ensure
consistency and ease of maintenance.
"""

import copy
import glob as glob_module
import math
import os
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import nestynet

# ============================================================================
# Transformation Class
# ============================================================================

class Transformation:
    """A y-transform pair with validity and units checking.

    Each transformation defines:
    - inverse_fn: applied to y-values to create training targets t = g^(-1)(y)
    - forward_fn: applied to NN output to get predictions y = g(t)
    - check_fn: validates if transformation is valid for given data (domain check)
    - requires_dimless: True if transform requires dimensionless y (units check)
    """

    def __init__(
        self,
        name: str,
        inverse_fn: Callable[[torch.Tensor], torch.Tensor],
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        check_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        requires_dimless: bool = False,
    ):
        self.name = name
        self.inverse_fn = inverse_fn
        self.forward_fn = forward_fn
        self.check_fn = check_fn if check_fn is not None else lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)
        self.requires_dimless = requires_dimless

    def apply_inverse(self, y: torch.Tensor) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Apply inverse transformation to y-values (creates training targets)."""
        mask = self.check_fn(y)
        if not mask.all():
            return None, mask
        return self.inverse_fn(y), mask

    def apply_forward(self, t: torch.Tensor) -> torch.Tensor:
        """Apply forward transformation to NN output (creates predictions)."""
        return self.forward_fn(t)

    def is_valid(self, y: torch.Tensor) -> bool:
        """Check if transformation is valid for given y-values (domain check)."""
        mask = self.check_fn(y)
        return mask.all().item()

    def is_valid_for_units(self, y_dim: Optional[List[float]]) -> bool:
        """Check if transformation is physically valid given units.

        Returns True if:
        - No units provided (units checking disabled)
        - Transform doesn't require dimensionless y
        - Transform requires dimensionless y AND y is dimensionless
        """
        if y_dim is None:
            return True

        if not self.requires_dimless:
            return True

        # Check if y is dimensionless (all exponents are zero)
        return all(abs(d) < 1e-10 for d in y_dim)


# ============================================================================
# Transformation Factories (23 total)
# ============================================================================

def make_identity():
    return Transformation(
        name='identity',
        inverse_fn=lambda y: y,
        forward_fn=lambda t: t,
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=False,
    )


def make_sqrt():
    """sqrt transform: t = sqrt(|y|) (inverse), y = t^2 (forward)"""
    return Transformation(
        name='sqrt',
        inverse_fn=lambda y: torch.sqrt(torch.abs(y)),
        forward_fn=lambda t: t ** 2,
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=False,  # Power-law transform
    )


def make_square():
    """square transform: t = y^2 (inverse), y = sqrt(t) (forward)"""
    return Transformation(
        name='square',
        inverse_fn=lambda y: y ** 2,
        forward_fn=lambda t: torch.sqrt(torch.clamp(t, min=0.0)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=False,  # Power-law transform
    )


def make_log():
    """log transform: t = log(y) (inverse), y = exp(t) (forward)"""
    return Transformation(
        name='log',
        inverse_fn=lambda y: torch.log(y),
        forward_fn=lambda t: torch.exp(t),
        check_fn=lambda y: y > 0,
        requires_dimless=True,  # log requires dimensionless argument
    )


def make_exp():
    """exp transform: t = exp(y) (inverse), y = log(t) (forward)"""
    return Transformation(
        name='exp',
        inverse_fn=lambda y: torch.exp(y),
        forward_fn=lambda t: torch.log(torch.clamp(t, min=1e-10)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=True,  # exp requires dimensionless argument
    )


def make_cube():
    """cube transform: t = y^3 (inverse), y = cbrt(t) (forward)"""
    return Transformation(
        name='cube',
        inverse_fn=lambda y: y ** 3,
        forward_fn=lambda t: torch.sign(t) * torch.abs(t) ** (1/3),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=False,  # Power-law transform
    )


def make_cbrt():
    """cbrt transform: t = cbrt(y) (inverse), y = t^3 (forward)"""
    return Transformation(
        name='cbrt',
        inverse_fn=lambda y: torch.sign(y) * torch.abs(y) ** (1/3),
        forward_fn=lambda t: t ** 3,
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=False,  # Power-law transform
    )


def make_inv():
    """inv transform: t = 1/y (inverse), y = 1/t (forward)"""
    return Transformation(
        name='inv',
        inverse_fn=lambda y: 1.0 / y,
        forward_fn=lambda t: 1.0 / t,
        check_fn=lambda y: torch.abs(y) > 1e-10,
        requires_dimless=False,  # Inverts dimensions: m → 1/m
    )


def make_softplus():
    """softplus transform: t = softplus_inv(y) (inverse), y = softplus(t) (forward)"""
    def softplus_inv(y):
        return torch.log(torch.exp(y) - 1.0)

    return Transformation(
        name='softplus',
        inverse_fn=softplus_inv,
        forward_fn=lambda t: torch.nn.functional.softplus(t),
        check_fn=lambda y: y > 1e-6,
        requires_dimless=True,  # Has "+1" operation
    )


def make_tanh():
    """tanh transform: t = arctanh(y) (inverse), y = tanh(t) (forward)"""
    return Transformation(
        name='tanh',
        inverse_fn=lambda y: torch.atanh(y),
        forward_fn=lambda t: torch.tanh(t),
        check_fn=lambda y: torch.abs(y) < 0.9999,
        requires_dimless=True,  # tanh/arctanh require dimensionless
    )


def make_invsqrt():
    """invsqrt transform: t = 1/(y^2) (inverse), y = 1/sqrt(t) (forward)"""
    eps = 1e-12
    return Transformation(
        name='invsqrt',
        inverse_fn=lambda y: 1.0 / (y**2 + eps),
        forward_fn=lambda t: 1.0 / torch.sqrt(torch.clamp(t, min=eps)),
        check_fn=lambda y: y > 0,
        requires_dimless=False,  # Power-law transform
    )


def make_sqrt1p():
    """sqrt1p transform: t = y^2 - 1 (inverse), y = sqrt(1 + t) (forward)"""
    eps = 1e-12
    return Transformation(
        name='sqrt1p',
        inverse_fn=lambda y: y**2 - 1.0,
        forward_fn=lambda t: torch.sqrt(torch.clamp(1.0 + t, min=eps)),
        check_fn=lambda y: y >= 0,
        requires_dimless=True,  # Has "1 +" operation
    )


def make_invsqrt1p():
    """invsqrt1p transform: t = 1/y^2 - 1 (inverse), y = 1/sqrt(1 + t) (forward)"""
    eps = 1e-12
    return Transformation(
        name='invsqrt1p',
        inverse_fn=lambda y: 1.0 / (y**2 + eps) - 1.0,
        forward_fn=lambda t: 1.0 / torch.sqrt(torch.clamp(1.0 + t, min=eps)),
        check_fn=lambda y: y > eps,
        requires_dimless=True,  # Has "1 +" operation
    )


def make_arcsin():
    """arcsin transform: t = arcsin(y) (inverse), y = sin(t) (forward)"""
    eps = 1e-6
    return Transformation(
        name='arcsin',
        inverse_fn=lambda y: torch.asin(torch.clamp(y, -1.0 + eps, 1.0 - eps)),
        forward_fn=lambda t: torch.sin(t),
        check_fn=lambda y: torch.abs(y) <= (1.0 + 1e-6),
        requires_dimless=True,  # Trig functions require dimensionless
    )


def make_arccos():
    """arccos transform: t = arccos(y) (inverse), y = cos(t) (forward)"""
    eps = 1e-6
    return Transformation(
        name='arccos',
        inverse_fn=lambda y: torch.acos(torch.clamp(y, -1.0 + eps, 1.0 - eps)),
        forward_fn=lambda t: torch.cos(t),
        check_fn=lambda y: torch.abs(y) <= (1.0 + 1e-6),
        requires_dimless=True,  # Trig functions require dimensionless
    )


def make_arctan():
    """arctan transform: t = arctan(y) (inverse), y = tan(t) (forward)"""
    lim = (math.pi/2) - 1e-6
    return Transformation(
        name='arctan',
        inverse_fn=lambda y: torch.atan(y),
        forward_fn=lambda t: torch.tan(torch.clamp(t, -lim, lim)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=True,  # Trig functions require dimensionless
    )


def make_sin():
    """sin transform: t = sin(y) (inverse), y = arcsin(t) (forward)"""
    eps = 1e-6
    lim = (math.pi/2) - 1e-6
    return Transformation(
        name='sin',
        inverse_fn=lambda y: torch.sin(y),
        forward_fn=lambda t: torch.asin(torch.clamp(t, -1.0 + eps, 1.0 - eps)),
        check_fn=lambda y: (y >= -lim) & (y <= lim),
        requires_dimless=True,  # Trig functions require dimensionless
    )


def make_cos():
    """cos transform: t = cos(y) (inverse), y = arccos(t) (forward)"""
    eps = 1e-6
    return Transformation(
        name='cos',
        inverse_fn=lambda y: torch.cos(y),
        forward_fn=lambda t: torch.acos(torch.clamp(t, -1.0 + eps, 1.0 - eps)),
        check_fn=lambda y: (y >= -1e-6) & (y <= (math.pi + 1e-6)),
        requires_dimless=True,  # Trig functions require dimensionless
    )


def make_tan():
    """tan transform: t = tan(y) (inverse), y = arctan(t) (forward)"""
    lim = (math.pi/2) - 1e-6
    return Transformation(
        name='tan',
        inverse_fn=lambda y: torch.tan(y),
        forward_fn=lambda t: torch.atan(t),
        check_fn=lambda y: (y > -lim) & (y < lim),
        requires_dimless=True,  # Trig functions require dimensionless
    )


def make_sinh():
    """sinh transform: t = asinh(y) (inverse), y = sinh(t) (forward)"""
    return Transformation(
        name='sinh',
        inverse_fn=lambda y: torch.asinh(y),
        forward_fn=lambda t: torch.sinh(t),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=True,  # Hyperbolic functions require dimensionless
    )


def make_expm1():
    """expm1 transform: t = expm1(y) (inverse), y = log1p(t) (forward)"""
    return Transformation(
        name='expm1',
        inverse_fn=lambda y: torch.expm1(torch.clamp(y, -50.0, 50.0)),
        forward_fn=lambda t: torch.log1p(torch.clamp(t, min=-1.0 + 1e-6)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device),
        requires_dimless=True,  # Has "- 1" operation
    )


def make_log1p():
    """log1p transform: t = log1p(y) (inverse), y = expm1(t) (forward)"""
    return Transformation(
        name='log1p',
        inverse_fn=lambda y: torch.log1p(y),
        forward_fn=lambda t: torch.expm1(torch.clamp(t, -50.0, 50.0)),
        check_fn=lambda y: y > (-1.0 + 1e-6),
        requires_dimless=True,  # Has "1 +" operation
    )


def make_invexpm1():
    """invexpm1 transform: y = 1/(exp(t)-1), t = log1p(1/y)"""
    eps = 1e-12
    return Transformation(
        name='invexpm1',
        inverse_fn=lambda y: torch.log1p(1.0 / torch.clamp(y, min=eps)),
        forward_fn=lambda t: 1.0 / torch.clamp(torch.expm1(torch.clamp(t, -50.0, 50.0)), min=eps),
        check_fn=lambda y: y > eps,
        requires_dimless=True,  # Has "1 +" and "- 1" operations
    )


# Registry of all 23 transformations
TRANSFORMATIONS = {
    'identity': make_identity,
    'sqrt': make_sqrt,
    'invsqrt': make_invsqrt,
    'sqrt1p': make_sqrt1p,
    'invsqrt1p': make_invsqrt1p,
    'square': make_square,
    'log': make_log,
    'exp': make_exp,
    'expm1': make_expm1,
    'log1p': make_log1p,
    'invexpm1': make_invexpm1,
    'cube': make_cube,
    'cbrt': make_cbrt,
    'inv': make_inv,
    'softplus': make_softplus,
    'tanh': make_tanh,
    'sinh': make_sinh,
    'arcsin': make_arcsin,
    'arccos': make_arccos,
    'arctan': make_arctan,
    'sin': make_sin,
    'cos': make_cos,
    'tan': make_tan,
}


# ============================================================================
# Data Loading Utilities
# ============================================================================

# Cache to ensure all transformations see identical train/val splits
_CSV_CACHE = {}


def _cached_csv_loader(fp):
    """Cache CSV loads to avoid repeated I/O and ensure consistent data."""
    v = _CSV_CACHE.get(fp, None)
    if v is None:
        v = nestynet.dataloader.get_csv_data_as_pandas(fp)
        _CSV_CACHE[fp] = v
    return v


def clear_csv_cache():
    """Clear the CSV cache (useful between equations)."""
    global _CSV_CACHE
    _CSV_CACHE = {}


# ============================================================================
# Model Creation and Training
# ============================================================================

def choose_segments_dual_adaptor(Nxvars: int, Nyvars: int, Nout_mid: int, target: int, mode: str = 'leq') -> int:
    """Choose number of segments for DualSegmentedAdaptor to target param count."""
    per_seg = Nout_mid * Nxvars * (Nxvars + 2) + Nyvars * Nout_mid * (Nout_mid + 2)
    s_floor = max(1, target // per_seg)
    s_ceil = s_floor if s_floor * per_seg == target else s_floor + 1
    if mode == 'nearest':
        s = s_floor if abs(s_floor * per_seg - target) <= abs(s_ceil * per_seg - target) else s_ceil
    elif mode == 'leq':
        s = s_floor
    elif mode == 'geq':
        s = s_ceil
    else:
        raise ValueError("mode must be 'nearest'|'leq'|'geq'")
    return int(s)


def create_model_with_transformation(
    filepath: str,
    transformation: Transformation,
    nseg: int,
    device: torch.device,
    dtype: torch.dtype,
    np_dtype: np.dtype,
    batch_size: int,
    ndata_select: int,
    ndata_select_val: int,
    Gmodel_scale: float = 0.1,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any], Dict[str, Any]]:
    """Create DualSegmentedAdaptor with specified transformation.

    Returns:
        lm_optimizer, adaptor, model1, model2, validity_info
        Returns None, None, None, None, validity_info if transformation is invalid.
    """
    # Load data (using cache for consistency)
    x_data, y_data, Nxvars = _cached_csv_loader(filepath)
    Nyvars = y_data.shape[1]

    # Convert to tensors for transformation
    y_tensor = torch.tensor(y_data.values, dtype=dtype, device=device)

    # Check if transformation is valid for this data (domain check)
    if not transformation.is_valid(y_tensor):
        mask = transformation.check_fn(y_tensor)
        valid_frac = mask.float().mean().item()
        return None, None, None, None, {'valid': False, 'valid_frac': valid_frac}

    # Apply inverse transformation to create training targets
    t_tensor, mask = transformation.apply_inverse(y_tensor)

    if t_tensor is None:
        valid_frac = mask.float().mean().item() if mask is not None else 0.0
        return None, None, None, None, {'valid': False, 'valid_frac': valid_frac}

    # Convert back to numpy for dataset creation
    t_data = t_tensor.cpu().numpy()

    # Save transformed data temporarily
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        df = pd.DataFrame(x_data)
        for i in range(Nyvars):
            df[f'y{i}'] = t_data[:, i]
        df.to_csv(f.name, index=False)
        transformed_filepath = f.name

    # Create models
    Nout_mid = Nxvars + 2
    model1 = nestynet.nets.NestyNet_Model(
        'G_Model', Nout_mid, Nxvars, nseg,
        Gmodel_scale, dtype, device, seg_width=1
    ).to(device).to(dtype)

    model2 = nestynet.nets.NestyNet_Model(
        'G_Model', Nyvars, Nout_mid, nseg,
        Gmodel_scale, dtype, device
    ).to(device).to(dtype)

    # Create datasets with transformed targets
    dataset_train = nestynet.dataloader.PhysDataset(
        transformed_filepath, mode='train',
        data_loader=_cached_csv_loader,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val,
        Nxvars=Nxvars, np_dtype=np_dtype
    )
    datagen_train_noshuffle = torch.utils.data.DataLoader(
        dataset_train, batch_size=batch_size, shuffle=False, drop_last=True
    )

    dataset_val = nestynet.dataloader.PhysDataset(
        transformed_filepath, mode='validation',
        data_loader=_cached_csv_loader,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val,
        Nxvars=Nxvars, np_dtype=np_dtype
    )
    datagen_val_noshuffle = torch.utils.data.DataLoader(
        dataset_val, batch_size=batch_size, shuffle=False, drop_last=True
    )

    # Create adaptors
    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1, segments=torch.arange(nseg),
        block_size_target=None, shuffle_parameters=False
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2, segments=torch.arange(nseg),
        block_size_target=None, shuffle_parameters=False
    )

    # Create DualSegmentedAdaptor
    adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)

    params = list(adapt.parameters())

    def factory(dataloader):
        def _factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[adapt],
                dataloader=dataloader,
                device=device,
            )
        return _factory

    residual_module_factories = [factory(datagen_train_noshuffle)]
    residual_module_factories_val = [factory(datagen_val_noshuffle)]

    # Clean up temporary file
    os.unlink(transformed_filepath)

    return (
        (residual_module_factories, residual_module_factories_val, params),
        adapt,
        model1,
        model2,
        {'valid': True, 'valid_frac': 1.0, 'Nxvars': Nxvars, 'Nyvars': Nyvars}
    )


def compute_loss_in_y_space(
    adaptor,
    transformation: Transformation,
    filepath: str,
    device: torch.device,
    dtype: torch.dtype,
    np_dtype: np.dtype,
    ndata_select: int,
    ndata_select_val: int,
) -> float:
    """Compute validation loss in original y-space."""
    x_data, y_data, Nxvars = _cached_csv_loader(filepath)

    dataset_val = nestynet.dataloader.PhysDataset(
        filepath, mode='validation',
        data_loader=_cached_csv_loader,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val,
        Nxvars=Nxvars, np_dtype=np_dtype
    )

    x_val_list = []
    y_val_list = []
    for i in range(len(dataset_val)):
        x_i, y_i = dataset_val[i]
        x_val_list.append(torch.tensor(x_i, dtype=dtype))
        y_val_list.append(torch.tensor(y_i, dtype=dtype))

    x_val_tensor = torch.stack(x_val_list).to(device)
    y_val_tensor = torch.stack(y_val_list).to(device)

    adaptor.eval()

    with torch.no_grad():
        t_pred = adaptor(x_val_tensor)
        y_pred = transformation.apply_forward(t_pred)
        mse = torch.mean((y_pred - y_val_tensor) ** 2)

    adaptor.train()
    return mse.item()


# ============================================================================
# Prescan Selection
# ============================================================================

def run_prescan_selection(
    filepath: str,
    Nxvars: int,
    device: torch.device,
    dtype: torch.dtype,
    np_dtype: np.dtype,
    trial_epochs: int = 500,
    num_segments: int = 4,
    batch_size: int = 500,
    ndata_select: Optional[int] = None,
    ndata_select_val: Optional[int] = None,
    margin_ratio: float = 5.0,
    y_dim: Optional[List[float]] = None,
    verbose: bool = True,
) -> Tuple[Optional[str], Optional[Transformation], Optional[Dict]]:
    """Run prescan: automatic outer function selection.

    Tests all 23 transformations (filtered by units if applicable) and selects
    the best one based on validation loss in original y-space. Winner must beat
    2nd place by margin_ratio.

    Args:
        filepath: Path to CSV data file
        Nxvars: Number of input variables
        device: PyTorch device
        dtype: PyTorch dtype
        np_dtype: NumPy dtype
        trial_epochs: Number of epochs for each trial
        num_segments: Number of segments for DualSegmentedAdaptor
        batch_size: Batch size for training
        ndata_select: Training data size (default: batch_size * 1)
        ndata_select_val: Validation data size (default: batch_size * 1)
        margin_ratio: Required ratio of 2nd_best_loss / winner_loss for winner
        y_dim: Optional list of unit exponents for y (for dimensional filtering)
        verbose: Print progress information

    Returns:
        best_transform_name: Name of winning transformation, or None if no clear winner
        best_transformation: Winning Transformation object, or None
        results: Dict with all trial results
    """
    if ndata_select is None:
        ndata_select = batch_size * 1
    if ndata_select_val is None:
        ndata_select_val = batch_size * 1

    # Check if y is dimensionless
    y_is_dimless = y_dim is None or all(abs(d) < 1e-10 for d in y_dim)

    if verbose:
        print("\n" + "="*80)
        print("PRESCAN: Outer Function Auto-Selection")
        print("="*80)
        print(f"Testing transformations with {trial_epochs} epochs each")
        print(f"Using DualSegmentedAdaptor with {num_segments} segments")

        # Report units filtering if applicable
        if y_dim is not None:
            if y_is_dimless:
                print("Units: y is dimensionless (all transforms allowed)")
            else:
                print(f"Units: y has dimension {y_dim}")
                print("       Filtering out transforms requiring dimensionless y")
        print()

    # Filter transformations based on units (if provided)
    active_transforms = {}
    skipped_by_units = []

    for name, factory in TRANSFORMATIONS.items():
        transform = factory()
        if transform.is_valid_for_units(y_dim):
            active_transforms[name] = factory
        else:
            skipped_by_units.append(name)

    if verbose and skipped_by_units:
        print(f"Skipped by units: {', '.join(skipped_by_units)}")
        print()

    results = {}

    for transform_name, transform_factory in active_transforms.items():
        transformation = transform_factory()

        if verbose:
            print(f"  Trying: {transform_name:<15}", end=" ", flush=True)

        # Create model
        result = create_model_with_transformation(
            filepath, transformation, num_segments, device, dtype, np_dtype,
            batch_size, ndata_select, ndata_select_val,
        )

        if result[0] is None:
            if verbose:
                validity_info = result[4]
                valid_pct = 100 * validity_info['valid_frac']
                print(f"SKIP ({valid_pct:.1f}% valid)")
            continue

        (factories, factories_val, params), adaptor, model1, model2, validity_info = result

        # Create optimizer with no early stopping for prescan
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy='direct_solve', iter_info=100, chisq_tol=0.0
        )

        lm_opt = nestynet.optimizer.Predictive_LM_Optimizer(
            params, factories,
            residual_module_factories_val=factories_val,
            cfg=cfg
        )

        # Train
        best_val_loss_t = float('inf')
        best_epoch = 0
        best_state_dict = None

        for epoch in range(trial_epochs + 1):
            loss_t, loss_val_t = lm_opt.step()

            if loss_val_t < best_val_loss_t:
                best_val_loss_t = loss_val_t
                best_epoch = epoch
                best_state_dict = copy.deepcopy(adaptor.state_dict())

            if lm_opt.state.get('halt'):
                break

        # Restore best checkpoint
        if best_state_dict is not None:
            adaptor.load_state_dict(best_state_dict)

        # Evaluate in y-space
        best_val_loss_y = compute_loss_in_y_space(
            adaptor, transformation, filepath, device, dtype, np_dtype,
            ndata_select, ndata_select_val
        )

        if verbose:
            print(f"y-loss: {best_val_loss_y:.6e} (epoch {best_epoch})")

        results[transform_name] = {
            'train_loss_t': best_val_loss_t,
            'val_loss_y': best_val_loss_y,
            'transformation': transformation
        }

        # Clear cache between transforms to avoid memory buildup
        clear_csv_cache()

    if not results:
        print("ERROR: No valid transformations found!")
        return None, None, None

    # Select best
    sorted_results = sorted(results.items(), key=lambda x: x[1]['val_loss_y'])
    best_transform_name = sorted_results[0][0]
    best_transformation = results[best_transform_name]['transformation']
    best_loss = sorted_results[0][1]['val_loss_y']

    # Check margin
    clear_winner = False
    actual_ratio = None
    if len(sorted_results) >= 2:
        second_best_loss = sorted_results[1][1]['val_loss_y']
        if best_loss > 0:
            actual_ratio = second_best_loss / best_loss
            clear_winner = actual_ratio >= margin_ratio
        else:
            clear_winner = True
            actual_ratio = float('inf')
    else:
        clear_winner = True

    if verbose:
        print("\n" + "-"*55)
        print(f"Best: {best_transform_name} (loss: {best_loss:.6e})")
        if len(sorted_results) >= 2:
            print(f"2nd:  {sorted_results[1][0]} (loss: {sorted_results[1][1]['val_loss_y']:.6e})")
            print(f"Margin: {actual_ratio:.2f}x (required: {margin_ratio:.1f}x)")
        if clear_winner:
            print(f"WINNER: {best_transform_name}")
        else:
            print("NO CLEAR WINNER")
        print("="*80)

    if clear_winner:
        return best_transform_name, best_transformation, results
    else:
        return None, None, results


# ============================================================================
# Full Training
# ============================================================================

def create_and_train_model(
    filepath: str,
    transform_name: str,
    transform: Transformation,
    device: torch.device,
    dtype: torch.dtype,
    np_dtype: np.dtype,
    epochs: int = 5000,
    epochs_min: int = 500,
    nval_patience: int = 500,
    loss_target: float = 1e-10,
    nparam_max: int = 4000,
    num_segments: Optional[int] = None,
    batch_size: int = 10000,
    verbose: bool = True,
) -> Tuple[Optional[Tuple], Dict, Dict]:
    """Create and train a DualSegmentedAdaptor model.

    Returns:
        model: Tuple of (model1, model2, adaptor) or None if failed
        train_history: Dict with training/validation losses
        best_info: Dict with best model info
    """
    clear_csv_cache()

    # Load data
    x_data, y_data, Nxvars = _cached_csv_loader(filepath)
    Nyvars = y_data.shape[1]
    Nout_mid = Nxvars + 2

    # Determine number of segments
    if num_segments is None:
        num_segments = choose_segments_dual_adaptor(Nxvars, Nyvars, Nout_mid, nparam_max, mode='nearest')
        num_segments = max(4, min(num_segments, 32))  # Clamp to reasonable range

    ndata_select = batch_size
    ndata_select_val = batch_size

    # Create model
    result = create_model_with_transformation(
        filepath, transform, num_segments, device, dtype, np_dtype,
        batch_size, ndata_select, ndata_select_val,
    )

    if result[0] is None:
        print(f"ERROR: Transform '{transform_name}' is not valid for this data")
        return None, {}, {}

    (factories, factories_val, params), adaptor, model1, model2, validity_info = result

    total_params = sum(p.numel() for p in params)
    if verbose:
        print(f"Model: {num_segments} segments, {total_params} parameters")

    # Create optimizer
    cfg = nestynet.optimizer.LMConfig(
        LM_strategy='direct_solve',
        iter_info=50,
        chisq_tol=1e-12,
    )

    lm_opt = nestynet.optimizer.Predictive_LM_Optimizer(
        params, factories,
        residual_module_factories_val=factories_val,
        cfg=cfg
    )

    # Training
    training_losses = []
    validation_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    nval_worse = 0

    for epoch in range(epochs + 1):
        loss, loss_val = lm_opt.step()
        training_losses.append(float(loss))
        validation_losses.append(float(loss_val))

        # Track best
        if loss_val < best_val_loss:
            best_val_loss = loss_val
            nval_worse = 0
            best_model_state = {
                'model1_state_dict': copy.deepcopy(model1.state_dict()),
                'model2_state_dict': copy.deepcopy(model2.state_dict()),
                'epoch': epoch,
                'train_loss': float(loss),
                'val_loss': float(loss_val),
            }
        else:
            nval_worse += 1

        # Early stopping
        if lm_opt.state.get('halt'):
            if verbose:
                print(f"LM converged at epoch {epoch}")
            break

        if epoch > epochs_min and loss < loss_target:
            if verbose:
                print(f"Target loss reached at epoch {epoch}")
            break

        if epoch > epochs_min and nval_worse >= nval_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (patience)")
            break

    # Restore best
    if best_model_state is not None:
        model1.load_state_dict(best_model_state['model1_state_dict'])
        model2.load_state_dict(best_model_state['model2_state_dict'])

    train_history = {
        'train_loss': training_losses,
        'val_loss': validation_losses,
    }

    best_info = {
        'train_loss': best_model_state['train_loss'] if best_model_state else training_losses[-1],
        'val_loss': best_model_state['val_loss'] if best_model_state else validation_losses[-1],
        'best_epoch': best_model_state['epoch'] if best_model_state else len(training_losses) - 1,
        'num_segments': num_segments,
        'total_params': total_params,
    }

    return (model1, model2, adaptor), train_history, best_info


# ============================================================================
# Equation Parsing Utilities
# ============================================================================

def parse_equations_file(equations_txt: str) -> Dict[str, Dict[str, Any]]:
    """Parse equations.txt to get metadata for each equation.

    Returns:
        Dict mapping eq_id -> {vars, xmin, xmax, eqn, y_units, x_units}
    """
    equations = {}

    with open(equations_txt, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            # Parse line: id vars xmin xmax eqn y_units x_units
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue

            eq_id = parts[0]
            equations[eq_id] = {'raw': line}

    return equations


def get_equation_filepath(eq_id: str, data_dir: str) -> Optional[str]:
    """Find CSV file for a given equation ID.

    Args:
        eq_id: Equation ID (e.g., "003" or "3")
        data_dir: Directory containing CSV files

    Returns:
        Path to CSV file or None if not found
    """
    # Normalize eq_id to 3-digit format
    eq_id_padded = eq_id.zfill(3)

    # Search for matching file
    pattern = os.path.join(data_dir, f"pb{eq_id_padded}_*.csv")
    matches = glob_module.glob(pattern)

    if matches:
        return matches[0]

    # Try without padding
    pattern = os.path.join(data_dir, f"pb{eq_id}_*.csv")
    matches = glob_module.glob(pattern)

    if matches:
        return matches[0]

    return None


def list_all_equations(data_dir: str) -> List[str]:
    """List all available equation CSV files in data directory."""
    pattern = os.path.join(data_dir, "pb*_data.csv")
    files = glob_module.glob(pattern)
    return sorted(files)


def _extract_last_bracketed(s: str) -> Tuple[str, str]:
    """Extract last bracketed expression from string.

    Returns (bracketed_content, remaining_string).
    """
    s = s.rstrip()
    if not s.endswith(']'):
        return '', s

    # Find matching opening bracket
    depth = 0
    for i in range(len(s) - 1, -1, -1):
        c = s[i]
        if c == ']':
            depth += 1
        elif c == '[':
            depth -= 1
            if depth == 0:
                return s[i:], s[:i].rstrip()
    return '', s


def _parse_py_literal(s: str) -> Any:
    """Parse a Python/JSON literal (list, dict, etc)."""
    import ast
    import json

    s = s.strip()
    if not s:
        return None

    # Try JSON first
    try:
        return json.loads(s)
    except Exception:
        pass

    # Try Python literal
    try:
        return ast.literal_eval(s)
    except Exception:
        pass

    return None


def load_units_from_equations(equations_txt: str, eq_id: str) -> Tuple[Optional[List[float]], Optional[List[List[float]]]]:
    """Load (y_units, x_units) for a given equation id from equations.txt.

    Tries to match eq_id directly, or extracts equation number from patterns
    like 'pb003_I_8_14_data' -> '003'.

    Args:
        equations_txt: Path to equations.txt file
        eq_id: Equation ID (e.g., "003" or "pb003_I_8_14_data")

    Returns:
        (y_units, x_units) where:
            y_units: List of unit exponents for y, or None if not found
            x_units: List of lists of unit exponents for x variables, or None
    """
    eq_id = str(eq_id).strip()

    # Extract numeric ID if eq_id looks like a filename stem
    numeric_id = eq_id
    if eq_id.startswith('pb') and '_' in eq_id:
        # pb003_I_8_14_data -> 003
        numeric_id = eq_id[2:].split('_')[0]
    elif eq_id.isdigit():
        # Pad to 3 digits
        numeric_id = eq_id.zfill(3)

    with open(equations_txt, 'r') as f:
        for line in f:
            line = line.strip()
            if (not line) or line.startswith('#'):
                continue

            tok = line.split(None, 1)[0]
            # Try matching both the raw eq_id and the extracted numeric_id
            if tok == eq_id or tok == numeric_id:
                # Last two columns are y_units and x_units (as bracket expressions)
                x_s, rem = _extract_last_bracketed(line)
                y_s, _ = _extract_last_bracketed(rem)

                y_units = _parse_py_literal(y_s)
                x_units = _parse_py_literal(x_s)

                return y_units, x_units

    return None, None


def is_dimless(y_dim: Optional[List[float]]) -> bool:
    """Check if a dimension vector represents dimensionless quantity."""
    if y_dim is None:
        return True
    return all(abs(d) < 1e-10 for d in y_dim)
