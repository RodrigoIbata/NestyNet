# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Automatic outer function selection for DualSegmentedAdaptor

This script:
1. Tries multiple fixed outer functions (sqrt, log, exp, etc.) for N_trial epochs
2. Selects the best performing outer function based on validation loss
3. Performs full training with the selected outer function using DualSeg recipe

The outer functions are non-differentiable transformations applied to model output.
We're not optimizing their parameters - just selecting which transformation works best.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import argparse
import math

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

# Initialize environment
prng_global = initialize_environment(seed=42)

# Configuration (can be overridden by command line args)
N_trial = 500              # Quick trial epochs for outer function selection
Epochs_LM = 5000           # Full training epochs after selection
batch_size = 2000
ndata_select = batch_size * 1
ndata_select_val = batch_size * 1
batch_size_trial = batch_size // 4
ndata_select_trial = batch_size_trial * 1
ndata_select_val_trial = batch_size_trial * 1
num_segments = 16
num_segments_trial = num_segments // 4
Gmodel_scale = 0.1

# Data file
default_filepath = 'data/pb003_I_8_14_data.csv'


# Cache to ensure all transformations see identical train/val splits
_CSV_CACHE = {}
def _cached_csv_loader(fp):
    """Cache CSV loads to avoid repeated I/O and ensure consistent data."""
    v = _CSV_CACHE.get(fp, None)
    if v is None:
        v = nestynet.dataloader.get_csv_data_as_pandas(fp)
        _CSV_CACHE[fp] = v
    return v


# Define transformation pairs (inverse for y-values, forward for NN output)
# Each transformation has:
#   - inverse: applied to y-values to create training targets
#   - forward: applied to NN output to get predictions
#   - check: function to validate if transformation is valid (returns mask)

class Transformation:
    """A transformation pair with validity checking."""

    def __init__(self, name, inverse_fn, forward_fn, check_fn=None):
        self.name = name
        self.inverse_fn = inverse_fn
        self.forward_fn = forward_fn
        self.check_fn = check_fn if check_fn is not None else lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)

    def apply_inverse(self, y):
        """Apply inverse transformation to y-values (creates training targets)."""
        mask = self.check_fn(y)
        if not mask.all():
            return None, mask
        return self.inverse_fn(y), mask

    def apply_forward(self, t):
        """Apply forward transformation to NN output (creates predictions)."""
        return self.forward_fn(t)

    def is_valid(self, y):
        """Check if transformation is valid for given y-values."""
        mask = self.check_fn(y)
        return mask.all().item()


# Define transformations
def make_identity():
    return Transformation(
        name='identity',
        inverse_fn=lambda y: y,
        forward_fn=lambda t: t,
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)
    )

def make_sqrt():
    """sqrt transform: t = sqrt(|y|) (inverse), y = t^2 (forward)
    Named 'sqrt' because we take sqrt of y to get training space."""
    return Transformation(
        name='sqrt',
        inverse_fn=lambda y: torch.sqrt(torch.abs(y)),
        forward_fn=lambda t: t ** 2,
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)  # Always valid
    )

def make_square():
    """square transform: t = y^2 (inverse), y = sqrt(t) (forward)
    Named 'square' because we square y to get training space."""
    return Transformation(
        name='square',
        inverse_fn=lambda y: y ** 2,
        forward_fn=lambda t: torch.sqrt(torch.clamp(t, min=0.0)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)  # Always valid
    )

def make_log():
    """log transform: t = log(y) (inverse), y = exp(t) (forward)
    Named 'log' because we take log of y to get training space."""
    return Transformation(
        name='log',
        inverse_fn=lambda y: torch.log(y),
        forward_fn=lambda t: torch.exp(t),
        check_fn=lambda y: y > 0  # Need positive values for log
    )

def make_exp():
    """exp transform: t = exp(y) (inverse), y = log(t) (forward)
    Named 'exp' because we exponentiate y to get training space."""
    return Transformation(
        name='exp',
        inverse_fn=lambda y: torch.exp(y),
        forward_fn=lambda t: torch.log(torch.clamp(t, min=1e-10)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)  # exp always valid
    )

def make_cube():
    """cube transform: t = y^3 (inverse), y = cbrt(t) (forward)
    Named 'cube' because we cube y to get training space."""
    return Transformation(
        name='cube',
        inverse_fn=lambda y: y ** 3,
        forward_fn=lambda t: torch.sign(t) * torch.abs(t) ** (1/3),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)  # Always valid
    )

def make_cbrt():
    """cbrt transform: t = cbrt(y) (inverse), y = t^3 (forward)
    Named 'cbrt' because we take cube root of y to get training space."""
    return Transformation(
        name='cbrt',
        inverse_fn=lambda y: torch.sign(y) * torch.abs(y) ** (1/3),
        forward_fn=lambda t: t ** 3,
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)  # Always valid
    )

def make_inv():
    """inv transform: t = 1/y (inverse), y = 1/t (forward)"""
    return Transformation(
        name='inv',
        inverse_fn=lambda y: 1.0 / y,
        forward_fn=lambda t: 1.0 / t,
        check_fn=lambda y: torch.abs(y) > 1e-10  # Need non-zero values
    )

def make_softplus():
    """softplus transform: t = softplus_inv(y) (inverse), y = softplus(t) (forward)"""
    def softplus_inv(y):
        # inverse of softplus: log(exp(y) - 1)
        return torch.log(torch.exp(y) - 1.0)

    return Transformation(
        name='softplus',
        inverse_fn=softplus_inv,
        forward_fn=lambda t: torch.nn.functional.softplus(t),
        check_fn=lambda y: y > 1e-6  # softplus_inv needs y > 0
    )

def make_tanh():
    """tanh transform: t = arctanh(y) (inverse), y = tanh(t) (forward)"""
    return Transformation(
        name='tanh',
        inverse_fn=lambda y: torch.atanh(y),
        forward_fn=lambda t: torch.tanh(t),
        check_fn=lambda y: torch.abs(y) < 0.9999  # arctanh needs |y| < 1
    )

def make_invsqrt():
    """invsqrt transform: t = 1/(y^2) (inverse), y = 1/sqrt(t) (forward)"""
    eps = 1e-12
    return Transformation(
        name='invsqrt',
        inverse_fn=lambda y: 1.0 / (y**2 + eps),
        forward_fn=lambda t: 1.0 / torch.sqrt(torch.clamp(t, min=eps)),
        check_fn=lambda y: y > 0  # 1/sqrt(·) is nonnegative
    )

def make_sqrt1p():
    """sqrt1p transform: t = y^2 - 1 (inverse), y = sqrt(1 + t) (forward)."""
    eps = 1e-12
    return Transformation(
        name='sqrt1p',
        inverse_fn=lambda y: y**2 - 1.0,
        forward_fn=lambda t: torch.sqrt(torch.clamp(1.0 + t, min=eps)),
        check_fn=lambda y: y >= 0  # sqrt(·) outputs nonnegative
    )

def make_invsqrt1p():
    """invsqrt1p transform: t = 1/y^2 - 1 (inverse), y = 1/sqrt(1 + t) (forward)."""
    eps = 1e-12
    return Transformation(
        name='invsqrt1p',
        inverse_fn=lambda y: 1.0 / (y**2 + eps) - 1.0,
        forward_fn=lambda t: 1.0 / torch.sqrt(torch.clamp(1.0 + t, min=eps)),
        check_fn=lambda y: y > eps
    )

def make_arcsin():
    """arcsin transform: t = arcsin(y) (inverse), y = sin(t) (forward).
    Named 'arcsin' because we take arcsin of y to get training space."""
    eps = 1e-6
    return Transformation(
        name='arcsin',
        inverse_fn=lambda y: torch.asin(torch.clamp(y, -1.0 + eps, 1.0 - eps)),
        forward_fn=lambda t: torch.sin(t),
        check_fn=lambda y: torch.abs(y) <= (1.0 + 1e-6)
    )

def make_arccos():
    """arccos transform: t = arccos(y) (inverse), y = cos(t) (forward).
    Named 'arccos' because we take arccos of y to get training space."""
    eps = 1e-6
    return Transformation(
        name='arccos',
        inverse_fn=lambda y: torch.acos(torch.clamp(y, -1.0 + eps, 1.0 - eps)),
        forward_fn=lambda t: torch.cos(t),
        check_fn=lambda y: torch.abs(y) <= (1.0 + 1e-6)
    )

def make_arctan():
    """arctan transform: t = arctan(y) (inverse), y = tan(t) (forward).
    Named 'arctan' because we take arctan of y to get training space."""
    lim = (math.pi/2) - 1e-6
    return Transformation(
        name='arctan',
        inverse_fn=lambda y: torch.atan(y),
        forward_fn=lambda t: torch.tan(torch.clamp(t, -lim, lim)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)
    )

def make_sin():
    """sin transform: t = sin(y) (inverse), y = arcsin(t) (forward).
    Named 'sin' because we take sin of y to get training space."""
    eps = 1e-6
    lim = (math.pi/2) - 1e-6
    return Transformation(
        name='sin',
        inverse_fn=lambda y: torch.sin(y),
        forward_fn=lambda t: torch.asin(torch.clamp(t, -1.0 + eps, 1.0 - eps)),
        check_fn=lambda y: (y >= -lim) & (y <= lim)  # asin outputs in [-pi/2, pi/2]
    )

def make_cos():
    """cos transform: t = cos(y) (inverse), y = arccos(t) (forward).
    Named 'cos' because we take cos of y to get training space."""
    eps = 1e-6
    return Transformation(
        name='cos',
        inverse_fn=lambda y: torch.cos(y),
        forward_fn=lambda t: torch.acos(torch.clamp(t, -1.0 + eps, 1.0 - eps)),
        check_fn=lambda y: (y >= -1e-6) & (y <= (math.pi + 1e-6))  # acos outputs in [0, pi]
    )

def make_tan():
    """tan transform: t = tan(y) (inverse), y = arctan(t) (forward).
    Named 'tan' because we take tan of y to get training space."""
    lim = (math.pi/2) - 1e-6
    return Transformation(
        name='tan',
        inverse_fn=lambda y: torch.tan(y),
        forward_fn=lambda t: torch.atan(t),
        check_fn=lambda y: (y > -lim) & (y < lim)  # keep tan(y) finite
    )

def make_sinh():
    """sinh transform: t = asinh(y) (inverse), y = sinh(t) (forward)."""
    return Transformation(
        name='sinh',
        inverse_fn=lambda y: torch.asinh(y),
        forward_fn=lambda t: torch.sinh(t),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)
    )

def make_expm1():
    """expm1 transform: t = expm1(y) (inverse), y = log1p(t) (forward).
    Named 'expm1' because we compute exp(y)-1 to get training space."""
    return Transformation(
        name='expm1',
        inverse_fn=lambda y: torch.expm1(torch.clamp(y, -50.0, 50.0)),
        forward_fn=lambda t: torch.log1p(torch.clamp(t, min=-1.0 + 1e-6)),
        check_fn=lambda y: torch.ones(y.shape[0], dtype=torch.bool, device=y.device)
    )

def make_log1p():
    """log1p transform: t = log1p(y) (inverse), y = expm1(t) (forward).
    Named 'log1p' because we compute log(1+y) to get training space."""
    return Transformation(
        name='log1p',
        inverse_fn=lambda y: torch.log1p(y),
        forward_fn=lambda t: torch.expm1(torch.clamp(t, -50.0, 50.0)),
        check_fn=lambda y: y > (-1.0 + 1e-6)  # log1p needs y > -1
    )

def make_invexpm1():
    """invexpm1 transform: y = 1/(exp(t)-1),  t = log1p(1/y)."""
    eps = 1e-12
    return Transformation(
        name='invexpm1',
        inverse_fn=lambda y: torch.log1p(1.0 / torch.clamp(y, min=eps)),
        forward_fn=lambda t: 1.0 / torch.clamp(torch.expm1(torch.clamp(t, -50.0, 50.0)), min=eps),
        check_fn=lambda y: y > eps
    )


# Registry of transformations to try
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


class DualSegmentedAdaptorWithTransformation(nestynet.adaptors.DualSegmentedAdaptor):
    """
    DualSegmentedAdaptor that applies forward transformation to output.

    The NN is trained on transformed targets t = g^(-1)(y).
    At inference, we apply forward transform: y_pred = g(NN_output).
    """
    def __init__(self, seg_adapt1, seg_adapt2, transformation):
        super().__init__(seg_adapt1, seg_adapt2)
        self.transformation = transformation

    def forward(self, x):
        """
        Apply forward transformation to base model output.
        Base model predicts t, we return y = g(t).
        """
        t = super().forward(x)
        return self.transformation.apply_forward(t)

    def forward_untransformed(self, x):
        """Get raw NN output without transformation (for training)."""
        return super().forward(x)

    def __repr__(self):
        return f"DualSegmentedAdaptorWithTransformation({self.transformation.name})"


def create_model_with_transformation(
    filepath, transformation, nseg, device,
    batch_size=batch_size,
    ndata_select=ndata_select,
    ndata_select_val=ndata_select_val,
):
    """
    Create DualSegmentedAdaptor with specified transformation.

    Args:
        filepath: Data file path
        transformation: Transformation object
        nseg: Number of segments
        device: torch device
        batch_size: Batch size for dataloaders
        ndata_select: Training data selection size
        ndata_select_val: Validation data selection size

    Returns:
        lm_optimizer, adaptor, dataloaders, validity_info
    """
    # Load data (using cache for consistency)
    x_data, y_data, Nxvars = _cached_csv_loader(filepath)
    Nyvars = y_data.shape[1]

    # Convert to tensors for transformation
    y_tensor = torch.tensor(y_data.values, dtype=dtype, device=device)

    # Check if transformation is valid for this data
    if not transformation.is_valid(y_tensor):
        # Get mask to see what fraction is invalid
        mask = transformation.check_fn(y_tensor)
        valid_frac = mask.float().mean().item()
        print(f"  WARNING: Transformation '{transformation.name}' invalid for {100*(1-valid_frac):.1f}% of data")
        return None, None, None, None, {'valid': False, 'valid_frac': valid_frac}

    # Apply inverse transformation to create training targets
    t_tensor, mask = transformation.apply_inverse(y_tensor)

    if t_tensor is None:
        return None, None, None, None, {'valid': False, 'valid_frac': 0.0}

    # Convert back to numpy for dataset creation
    t_data = t_tensor.cpu().numpy()

    # Save transformed data temporarily
    import tempfile

    import pandas as pd

    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        # Create dataframe with x and transformed y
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

    # Create datasets with transformed targets (using cached loader for consistency)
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

    # Create standard DualSegmentedAdaptor (trains on transformed targets)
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

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy='direct_solve', iter_info=50, chisq_tol=1e-10
    )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params, residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg
    )

    # Clean up temporary file
    import os
    os.unlink(transformed_filepath)

    return lm_optimizer, adapt, datagen_train_noshuffle, datagen_val_noshuffle, {'valid': True, 'valid_frac': 1.0}


def compute_loss_in_y_space(
    adaptor, transformation, filepath, device,
    ndata_select=ndata_select,
    ndata_select_val=ndata_select_val,
):
    """
    Compute validation loss in original y-space.

    This evaluates: ||y - g(NN(x))||^2 where g is the forward transformation.

    Args:
        adaptor: Trained NN adaptor (predicts t)
        transformation: Transformation object
        filepath: Data file path for original y values
        device: torch device
        ndata_select: Training data selection size
        ndata_select_val: Validation data selection size

    Returns:
        loss_y_space: MSE loss in original y-space
    """
    # Load original (untransformed) validation data (using cache for consistency)
    x_data, y_data, Nxvars = _cached_csv_loader(filepath)

    # Get validation split using the SAME dataset creation logic
    # This ensures we get the exact same validation indices
    dataset_val = nestynet.dataloader.PhysDataset(
        filepath, mode='validation',
        data_loader=_cached_csv_loader,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val,
        Nxvars=Nxvars, np_dtype=np_dtype
    )

    # Collect all validation data by iterating through the dataset
    x_val_list = []
    y_val_list = []
    for i in range(len(dataset_val)):
        x_i, y_i = dataset_val[i]
        # Convert numpy arrays to tensors
        x_val_list.append(torch.tensor(x_i, dtype=dtype))
        y_val_list.append(torch.tensor(y_i, dtype=dtype))

    # Stack into tensors and move to device
    x_val_tensor = torch.stack(x_val_list).to(device)
    y_val_tensor = torch.stack(y_val_list).to(device)

    # Evaluate on full validation set at once
    adaptor.eval()

    with torch.no_grad():
        # Get NN predictions in t-space
        t_pred = adaptor(x_val_tensor)

        # Apply forward transformation to get y-space predictions
        y_pred = transformation.apply_forward(t_pred)

        # Compute MSE in y-space
        mse = torch.mean((y_pred - y_val_tensor) ** 2)

    adaptor.train()
    return mse.item()


def trial_transformation(filepath, transformation_name, transformation, max_epochs, nseg, device):
    """
    Trial run with specified transformation.

    Args:
        filepath: Data file path
        transformation_name: Name of transformation
        transformation: Transformation object
        max_epochs: Maximum epochs for trial
        nseg: Number of segments to use
        device: torch device

    Returns:
        best_train_loss_t, best_val_loss_y, valid

    Note: Returns loss at BEST validation checkpoint (t-space), evaluated in y-space
    """
    print(f"\nTrying transformation: {transformation_name}")
    print("-" * 60)

    result = create_model_with_transformation(
        filepath, transformation, nseg, device,
        batch_size=batch_size_trial,
        ndata_select=ndata_select_trial,
        ndata_select_val=ndata_select_val_trial,
    )

    if result[0] is None:
        # Transformation invalid for this data
        print("  Skipped (invalid transformation)")
        return None, None, False

    lm_opt, adaptor, train_loader, val_loader, validity_info = result

    training_losses_t = []
    validation_losses_t = []

    # Track best model state
    best_val_loss_t = float('inf')
    best_epoch = 0
    best_state_dict = None

    for epoch in range(max_epochs + 1):
        loss_t, loss_val_t = lm_opt.step()
        training_losses_t.append(loss_t)
        validation_losses_t.append(loss_val_t)

        # Save best checkpoint based on t-space validation loss
        if loss_val_t < best_val_loss_t:
            best_val_loss_t = loss_val_t
            best_epoch = epoch
            # Deep copy the model state
            import copy
            best_state_dict = copy.deepcopy(adaptor.state_dict())

        if lm_opt.state.get('halt'):
            print(f"  Converged at epoch {epoch}")
            break

    # Restore best checkpoint
    if best_state_dict is not None:
        adaptor.load_state_dict(best_state_dict)
        best_train_loss_t = training_losses_t[best_epoch]
    else:
        # Fallback to final epoch if something went wrong
        best_train_loss_t = training_losses_t[-1]
        best_epoch = len(training_losses_t) - 1

    # CRITICAL: Evaluate in original y-space using BEST checkpoint
    best_val_loss_y = compute_loss_in_y_space(
        adaptor, transformation, filepath, device,
        ndata_select=ndata_select_trial, ndata_select_val=ndata_select_val_trial
    )

    print(f"  Best epoch: {best_epoch}")
    print(f"  Best train loss (t-space): {best_train_loss_t:.6e}")
    print(f"  Best val loss (t-space):   {best_val_loss_t:.6e}")
    print(f"  Best val loss (y-space):   {best_val_loss_y:.6e}  <-- USED FOR SELECTION")

    return best_train_loss_t, best_val_loss_y, True


def select_best_transformation(filepath, nseg_trial, device):
    """
    Try all transformations and select the best one.

    Selection is based on validation loss in ORIGINAL Y-SPACE.

    Args:
        filepath: Data file path
        nseg_trial: Number of segments to use for trials
        device: torch device

    Returns:
        best_transformation_name, best_transformation, results_dict
    """
    print("=" * 80)
    print("PHASE 1: Transformation Selection (Y-Space Validation)")
    print("=" * 80)
    print(f"Testing {len(TRANSFORMATIONS)} transformations for {N_trial} epochs each")
    print(f"Using {nseg_trial} segments for quick trials")
    print("Selection metric: Best checkpoint validation loss in ORIGINAL y-space")
    print()

    results = {}

    for transform_name, transform_factory in TRANSFORMATIONS.items():
        transformation = transform_factory()
        train_loss_t, val_loss_y, valid = trial_transformation(
            filepath, transform_name, transformation, N_trial, nseg_trial, device
        )

        if valid:
            results[transform_name] = {
                'train_loss_t': train_loss_t,
                'val_loss_y': val_loss_y,  # This is in y-space!
                'transformation': transformation
            }

    if not results:
        print("ERROR: No valid transformations found!")
        return None, None, None

    # Select best based on validation loss IN Y-SPACE
    best_transform_name = min(results.keys(), key=lambda k: results[k]['val_loss_y'])
    best_transformation = results[best_transform_name]['transformation']

    print("\n" + "=" * 80)
    print("TRANSFORMATION SELECTION RESULTS (Y-SPACE VALIDATION)")
    print("=" * 80)
    print(f"{'Transformation':<15} {'Train (t-space)':>17} {'Val (y-space)':>17}")
    print("-" * 55)

    # Sort by validation loss in y-space
    sorted_results = sorted(results.items(), key=lambda x: x[1]['val_loss_y'])
    for transform_name, info in sorted_results:
        marker = " <-- BEST" if transform_name == best_transform_name else ""
        print(f"{transform_name:<15} {info['train_loss_t']:>17.6e} {info['val_loss_y']:>17.6e}{marker}")

    print("-" * 55)
    print(f"\nSelected transformation: {best_transform_name}")
    print(f"Best validation loss (y-space): {results[best_transform_name]['val_loss_y']:.6e}")

    return best_transform_name, best_transformation, results


def full_training_with_selected_transformation(filepath, transform_name, transformation, nseg_full, device):
    """
    Full training run with selected transformation (following DualSeg recipe).

    Args:
        filepath: Data file path
        transform_name: Name of selected transformation
        transformation: Selected Transformation object
        nseg_full: Number of segments to use for full training
        device: torch device
    """
    print("\n" + "=" * 80)
    print("PHASE 2: Full Training with Selected Transformation")
    print("=" * 80)
    print(f"Transformation: {transform_name}")
    print(f"Max epochs: {Epochs_LM}")
    print(f"Using {nseg_full} segments for full training")
    print()

    result = create_model_with_transformation(
        filepath, transformation, nseg_full, device
    )

    if result[0] is None:
        print("ERROR: Selected transformation is invalid!")
        return None, None, None, None

    lm_opt, adaptor, train_loader, val_loader, validity_info = result

    training_losses = []
    validation_losses = []

    for epoch in range(Epochs_LM + 1):
        loss, loss_val = lm_opt.step()
        training_losses.append(loss)
        validation_losses.append(loss_val)

        if lm_opt.state.get('halt'):
            print(f"\nTraining halted at epoch {epoch}")
            break

    final_train_loss = training_losses[-1]
    final_val_loss = validation_losses[-1]

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Selected transformation: {transform_name}")
    print(f"Final train loss: {final_train_loss:.6e}")
    print(f"Final val loss:   {final_val_loss:.6e}")
    print("=" * 80)

    return lm_opt, adaptor, training_losses, validation_losses


def parse_args():
    parser = argparse.ArgumentParser(
        description='Automatic transformation selection for DualSegmentedAdaptor'
    )
    parser.add_argument('--trial-epochs', type=int, default=500,
                        help='Number of epochs for trial phase (default: 500)')
    parser.add_argument('--full-epochs', type=int, default=5000,
                        help='Number of epochs for full training (default: 5000)')
    parser.add_argument('--test-transforms', type=str, nargs='+',
                        default=None,
                        help='List of transformations to test (default: all). '
                             'Options: identity, sqrt, invsqrt, sqrt1p, invsqrt1p, square, log, exp, expm1, log1p, invexpm1, '
                             'cube, cbrt, inv, softplus, tanh, sinh, arcsin, arccos, arctan, sin, cos, tan')
    parser.add_argument('--skip-full-training', action='store_true',
                        help='Skip full training phase, only do selection')
    return parser.parse_args()


def main():
    global N_trial, Epochs_LM, TRANSFORMATIONS

    # Parse command line arguments
    args = parse_args()
    N_trial = args.trial_epochs
    Epochs_LM = args.full_epochs

    # Filter transformations if specified
    if args.test_transforms:
        available_transforms = {k: v for k, v in TRANSFORMATIONS.items() if k in args.test_transforms}
        if not available_transforms:
            print("Error: None of the specified transformations are valid.")
            print(f"Available: {', '.join(TRANSFORMATIONS.keys())}")
            sys.exit(1)
        TRANSFORMATIONS = available_transforms

    # Setup device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Data type: {dtype}")
    print(f"Trial epochs: {N_trial}")
    print(f"Full training epochs: {Epochs_LM}")
    print(f"Trial segments: {num_segments_trial}")
    print(f"Full training segments: {num_segments}")
    print()

    # Get filepath
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '../..'))
    filepath = os.path.join(project_root, default_filepath)

    print(f"Data file: {filepath}")
    print()

    # Phase 1: Select best transformation
    best_transform_name, best_transformation, trial_results = select_best_transformation(
        filepath, num_segments_trial, device
    )

    if best_transformation is None:
        print("\nERROR: No valid transformations found!")
        return

    # Phase 2: Full training with selected transformation (optional)
    if not args.skip_full_training:
        lm_opt, adaptor, train_losses, val_losses = full_training_with_selected_transformation(
            filepath, best_transform_name, best_transformation, num_segments, device
        )
        print("\nTraining complete!")
    else:
        print("\nSkipping full training phase (--skip-full-training specified)")


if __name__ == "__main__":
    main()
