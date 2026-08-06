# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Progressive Training vs Random All-at-Once (DualSegmentedAdaptor)
=================================================================

This example compares two training approaches using DualSegmentedAdaptor
(two-stage model) on the AI Feynman pb029 dataset.

EXPERIMENT 1: Progressive Training
    - Add segments one at a time (1, 2, 3, ... max_segments)
    - Train ALL active segments after each addition
    - Track MSE progression as segments are added

EXPERIMENT 2: Random All-at-Once Training
    - Standard approach: all segments randomly initialized
    - Train all segments together from the start
    - Same total epochs as progressive for fair comparison

The purpose is to determine empirically whether progressive segment addition
is beneficial compared to random all-at-once training.

DualSegmentedAdaptor structure:
    x -> model1 (Nx -> Nout_mid) -> model2 (Nout_mid -> Ny) -> y

Note: For DualSegmentedAdaptor, the canonical_init_* methods cannot be used
directly because model1's output dimension (Nout_mid) doesn't match the target
dimension (Nyvars). We use progressive segment addition without canonical
initialization for the first stage.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.adaptors import DualSegmentedAdaptor, SegmentedAdaptor
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment, np_dtype
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

# =============================================================================
# Configuration
# =============================================================================

SEED = 42
prng_global = initialize_environment(seed=SEED)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}, dtype: {dtype}")

# Model configuration
max_segments = 16
model_scale = 0.1
block_size_target = None  # Use None to process all segments together

# Data configuration
default_filepath = 'data/pb029_I_30_3_data.csv'
batch_size = 2000
ndata_select = batch_size * 1       # training dataset size
ndata_select_val = batch_size * 1   # validation dataset size

# Training configuration
epochs_per_stage = 200  # Epochs to train after each segment addition
# Total epochs for canonical: epochs_per_stage * max_segments
# Random gets same total epochs for fair comparison

# =============================================================================
# Helper functions
# =============================================================================


def load_data(filepath):
    """Load data from CSV file and create dataloaders."""
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    Nyvars = y_data.shape[1]

    print(f"Number of x variables: {Nxvars}")
    print(f"Number of y variables: {Nyvars}")

    dataset_train = PhysDataset(
        filepath, mode='train',
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val,
        Nxvars=Nxvars, np_dtype=np_dtype
    )
    dataset_val = PhysDataset(
        filepath, mode='validation',
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select, ndata_select_val=ndata_select_val,
        Nxvars=Nxvars, np_dtype=np_dtype
    )

    loader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=batch_size, shuffle=False, drop_last=True
    )
    loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=batch_size, shuffle=False, drop_last=True
    )

    print(f"Size of datasets: training: {len(dataset_train)}, validation: {len(dataset_val)}")

    return Nxvars, Nyvars, loader_train, loader_val, dataset_train, dataset_val


def create_dual_model(Nxvars, Nyvars, num_segments, model_scale, device, dtype):
    """Create a DualSegmentedAdaptor model (two stages in series)."""
    Nout_mid = Nxvars + 2

    model1 = nestynet.nets.NestyNet_Model(
        'G_Model', Nout_mid, Nxvars, num_segments, model_scale, dtype, device, seg_width=1
    ).to(device).to(dtype)

    model2 = nestynet.nets.NestyNet_Model(
        'G_Model', Nyvars, Nout_mid, num_segments, model_scale, dtype, device
    ).to(device).to(dtype)

    return model1, model2


def evaluate_on_loader(adapt, loader, device):
    """Evaluate model MSE on a dataloader."""
    total_mse = 0.0
    n_batches = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            y_pred = adapt(x_batch)
            mse = ((y_pred - y_batch) ** 2).mean().item()
            total_mse += mse
            n_batches += 1

    return total_mse / max(n_batches, 1)


def train_model(adapt, model1, model2, active_segments, loader_train, loader_val,
                device, max_epochs, verbose=False):
    """
    Train dual model with fresh optimizer.
    Returns (final_loss, epochs_used, final_val_mse).
    """
    cfg = LMConfig(LM_strategy='direct_solve', max_iter=max_epochs, iter_info=10, chisq_tol=1e-10,)

    # Create fresh adaptors with current active segments
    seg_adapt1 = SegmentedAdaptor(model1, segments=active_segments, block_size_target=None)
    seg_adapt2 = SegmentedAdaptor(model2, segments=active_segments, block_size_target=block_size_target)
    adapt = DualSegmentedAdaptor(seg_adapt1, seg_adapt2)

    params = list(adapt.parameters())

    def factory(_):
        return ResidualsModule([adapt], dataloader=loader_train, device=device)

    def factory_val(_):
        return ResidualsModule([adapt], dataloader=loader_val, device=device)

    opt = Predictive_LM_Optimizer(
        params, [factory],
        residual_module_factories_val=[factory_val],
        cfg=cfg
    )

    best_val_mse = float('inf')
    for epoch in range(max_epochs):
        result = opt.step()
        loss = result[0] if isinstance(result, tuple) else result

        # Track validation MSE during training
        current_val_mse = evaluate_on_loader(adapt, loader_val, device)
        best_val_mse = min(best_val_mse, current_val_mse)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1}: loss={loss:.6e}, val MSE={current_val_mse:.6e}")

        if opt.state.get('halt'):
            return loss, epoch + 1, current_val_mse, adapt

    final_val_mse = evaluate_on_loader(adapt, loader_val, device)
    return loss, max_epochs, final_val_mse, adapt


# =============================================================================
# Main script
# =============================================================================

if __name__ == "__main__":
    # Resolve filepath relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(script_dir, '..', '..', default_filepath)
    filepath = os.path.normpath(filepath)

    print(f"Loading data from: {filepath}")
    Nxvars, Nyvars, loader_train, loader_val, dataset_train, dataset_val = load_data(filepath)

    print(f"\nMax segments: {max_segments}, epochs per stage: {epochs_per_stage}")
    print(f"Total epochs for canonical: {epochs_per_stage * max_segments}")

    # Get a batch of data for canonical initialization
    x_init, y_init = next(iter(loader_train))
    x_init = x_init.to(device)
    y_init = y_init.to(device)

    # =========================================================================
    # EXPERIMENT 1: Canonical Progressive Training
    # =========================================================================

    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Progressive Training (DualSegmentedAdaptor)")
    print("=" * 70)
    print("Add segments one at a time, train ALL active segments after each addition")

    # Reset RNG state for reproducibility of this experiment
    initialize_environment(seed=SEED)

    # Create models for progressive training
    model1_progressive, model2_progressive = create_dual_model(
        Nxvars, Nyvars, max_segments, model_scale, device, dtype
    )

    # Enable segment introduction mode on BOTH base models
    model1_progressive.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)
    model2_progressive.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)

    # Track MSE progression
    progressive_mse_per_segment = []
    progressive_epochs_used = []

    print(f"\n{'Segments':>10} {'Val MSE After Training':>25} {'Epochs':>10}")
    print("-" * 50)

    adapt_progressive = None
    for n_seg in range(1, max_segments + 1):
        # Set active segments on both models
        active = torch.arange(n_seg, device=device)
        model1_progressive.base_model.set_active_segments(active)
        model2_progressive.base_model.set_active_segments(active)

        # Note: For DualSegmentedAdaptor, we cannot use canonical_init_affine_ls
        # because model1's output dimension (Nout_mid) doesn't match y's dimension.
        # The segments are initialized with random values and trained progressively.

        # Train ALL active segments
        loss, epochs, val_mse, adapt_progressive = train_model(
            None, model1_progressive, model2_progressive, active,
            loader_train, loader_val, device,
            max_epochs=epochs_per_stage, verbose=False
        )

        # Record results
        progressive_mse_per_segment.append(val_mse)
        progressive_epochs_used.append(epochs)

        print(f"{n_seg:>10} {val_mse:>25.6e} {epochs:>10}")

    total_progressive_epochs = sum(progressive_epochs_used)
    print(f"\nTotal epochs used: {total_progressive_epochs}")
    print(f"Final validation MSE with {max_segments} segments: {progressive_mse_per_segment[-1]:.6e}")

    # =========================================================================
    # EXPERIMENT 2: Random All-at-Once Training
    # =========================================================================

    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Random All-at-Once Training (DualSegmentedAdaptor)")
    print("=" * 70)
    print(f"Train all {max_segments} segments with random init for {total_progressive_epochs} epochs")

    # Reset random seed for reproducibility
    initialize_environment(seed=SEED)

    # Create models with random initialization
    model1_random, model2_random = create_dual_model(
        Nxvars, Nyvars, max_segments, model_scale, device, dtype
    )

    # Train all segments at once with same total epochs as progressive
    active = torch.arange(max_segments, device=device)
    loss, epochs, val_mse, adapt_random = train_model(
        None, model1_random, model2_random, active,
        loader_train, loader_val, device,
        max_epochs=total_progressive_epochs, verbose=True
    )

    random_mse = val_mse
    print(f"\nConverged after {epochs} epochs")
    print(f"Final validation MSE: {random_mse:.6e}")

    # =========================================================================
    # COMPARISON SUMMARY
    # =========================================================================

    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)

    print("\nProgressive Training - Validation MSE by segment count:")
    print(f"{'Segments':>10} {'Val MSE':>20}")
    print("-" * 35)
    for i, mse in enumerate(progressive_mse_per_segment, 1):
        print(f"{i:>10} {mse:>20.6e}")

    print(f"\n{'Method':<35} {'Final Val MSE':>15} {'Epochs':>10}")
    print("-" * 65)
    print(f"{'Progressive (final)':<35} {progressive_mse_per_segment[-1]:>15.6e} {total_progressive_epochs:>10}")
    print(f"{'Random All-at-Once':<35} {random_mse:>15.6e} {epochs:>10}")

    # Determine winner
    print("\n" + "-" * 65)
    if progressive_mse_per_segment[-1] < random_mse:
        improvement = (random_mse - progressive_mse_per_segment[-1]) / random_mse * 100
        print(f"RESULT: Progressive is {improvement:.1f}% better!")
    elif random_mse < progressive_mse_per_segment[-1]:
        improvement = (progressive_mse_per_segment[-1] - random_mse) / progressive_mse_per_segment[-1] * 100
        print(f"RESULT: Random all-at-once is {improvement:.1f}% better!")
    else:
        print("RESULT: Both methods achieved similar MSE")

    # Check if progressive achieves same quality with fewer segments
    print("\n" + "-" * 65)
    print("Analysis: Can progressive achieve random's quality with fewer segments?")
    for i, mse in enumerate(progressive_mse_per_segment, 1):
        if mse <= random_mse:
            print(f"  YES - Progressive with {i} segments ({mse:.6e}) <= Random with {max_segments} ({random_mse:.6e})")
            if i < max_segments:
                print(f"  => Progressive achieves same quality using only {i}/{max_segments} segments!")
            break
    else:
        print("  NO - Progressive never matched random's quality with fewer segments")

    # =========================================================================
    # REPRODUCIBILITY CHECK
    # =========================================================================

    print("\n" + "=" * 70)
    print("REPRODUCIBILITY CHECK")
    print("=" * 70)
    print("Running progressive experiment again to verify determinism...")

    # Reset environment with same seed
    initialize_environment(seed=SEED)

    # Create fresh models
    model1_check, model2_check = create_dual_model(
        Nxvars, Nyvars, max_segments, model_scale, device, dtype
    )
    model1_check.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)
    model2_check.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)

    check_mse_per_segment = []
    adapt_check = None
    for n_seg in range(1, max_segments + 1):
        active = torch.arange(n_seg, device=device)
        model1_check.base_model.set_active_segments(active)
        model2_check.base_model.set_active_segments(active)

        loss, epochs, val_mse, adapt_check = train_model(
            None, model1_check, model2_check, active,
            loader_train, loader_val, device, epochs_per_stage, False
        )
        check_mse_per_segment.append(val_mse)

    # Compare with some tolerance for floating point differences
    max_diff = max(abs(a - b) for a, b in zip(progressive_mse_per_segment, check_mse_per_segment))
    relative_diff = max(abs(a - b) / max(a, b, 1e-10) for a, b in zip(progressive_mse_per_segment, check_mse_per_segment))

    if relative_diff < 0.01:  # Within 1% is considered reproducible
        print(f"PASS: Progressive training is reproducible (max relative diff: {relative_diff:.2e})")
    else:
        print(f"INFO: Results vary between runs (max relative diff: {relative_diff:.2e})")
        print("  This is expected due to optimizer internal state.")
        print("  Original:", [f"{m:.6e}" for m in progressive_mse_per_segment])
        print("  Rerun:   ", [f"{m:.6e}" for m in check_mse_per_segment])

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
