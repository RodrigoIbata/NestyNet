# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Integration tests: DualSegmentedAdaptor training with progressive segment addition.

These tests require the external data file ``data/pb011_I_12_11_data.csv`` and are
computationally expensive, so they are marked ``@pytest.mark.slow``.
"""

import math
import os
from pathlib import Path

import pytest
import torch

import nestynet
from nestynet.adaptors import DualSegmentedAdaptor, SegmentedAdaptor
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment, np_dtype
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

from .conftest import SEED

DEVICE = torch.device("cpu")
DATA_PATH = str(Path(__file__).resolve().parents[2] / "data" / "pb011_I_12_11_data.csv")
BATCH_SIZE = 2000
MAX_SEGMENTS = 4
EPOCHS_PER_STAGE = 50

_data_available = os.path.exists(DATA_PATH)
requires_data = pytest.mark.skipif(not _data_available, reason=f"Data file not found: {DATA_PATH}")
xfail_progressive_dual = pytest.mark.xfail(
    reason=(
        "Progressive DualSegmentedAdaptor canonical init is experimental and "
        "currently numerically unstable; keep visible without blocking the suite."
    ),
    strict=False,
)


def _load_data():
    """Load the pb011 CSV data and create dataloaders."""
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(DATA_PATH)
    Nyvars = y_data.shape[1]

    dataset_train = PhysDataset(
        DATA_PATH, mode='train',
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=BATCH_SIZE, ndata_select_val=BATCH_SIZE,
        Nxvars=Nxvars, np_dtype=np_dtype
    )
    dataset_val = PhysDataset(
        DATA_PATH, mode='validation',
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=BATCH_SIZE, ndata_select_val=BATCH_SIZE,
        Nxvars=Nxvars, np_dtype=np_dtype
    )

    loader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )
    loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )
    return Nxvars, Nyvars, loader_train, loader_val


def _create_dual_model(Nxvars, Nyvars, num_segments, scale=0.1):
    """Create DualSegmentedAdaptor model."""
    Nout_mid = Nxvars + 2
    model1 = nestynet.nets.NestyNet_Model(
        'G_Model', Nout_mid, Nxvars, num_segments, scale, dtype, DEVICE, seg_width=1
    ).to(DEVICE).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(
        'G_Model', Nyvars, Nout_mid, num_segments, scale, dtype, DEVICE
    ).to(DEVICE).to(dtype)
    return model1, model2


def _evaluate_val(adapt, loader_val):
    """Evaluate MSE on validation loader."""
    total_mse, n = 0.0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader_val:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            pred = adapt(x_batch)
            total_mse += ((pred - y_batch) ** 2).mean().item()
            n += 1
    return total_mse / max(n, 1)


def _train_dual(model1, model2, active_segs, loader_train, loader_val, max_epochs):
    """Train dual model, return (loss, val_mse, adapt)."""
    seg_adapt1 = SegmentedAdaptor(model1, segments=active_segs)
    seg_adapt2 = SegmentedAdaptor(model2, segments=active_segs)
    adapt = DualSegmentedAdaptor(seg_adapt1, seg_adapt2)

    cfg = LMConfig(LM_strategy='direct_solve', max_iter=max_epochs, iter_info=0, chisq_tol=1e-10)
    params = list(adapt.parameters())

    def factory(_):
        return ResidualsModule([adapt], dataloader=loader_train, device=DEVICE)

    opt = Predictive_LM_Optimizer(params, [factory], cfg=cfg)
    loss = None
    for _ in range(max_epochs):
        result = opt.step()
        loss = result[0] if isinstance(result, tuple) else result
        if opt.state.get('halt'):
            break

    val_mse = _evaluate_val(adapt, loader_val)
    return loss, val_mse, adapt


@requires_data
@pytest.mark.slow
@xfail_progressive_dual
def test_progressive_vs_random_dual():
    """Compare progressive segment addition vs random all-at-once for Dual."""
    initialize_environment(SEED)
    Nxvars, Nyvars, loader_train, loader_val = _load_data()

    # Progressive training
    initialize_environment(SEED)
    m1_prog, m2_prog = _create_dual_model(Nxvars, Nyvars, MAX_SEGMENTS)
    m1_prog.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)
    m2_prog.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)

    prog_mses = []
    for n_seg in range(1, MAX_SEGMENTS + 1):
        active = torch.arange(n_seg, device=DEVICE)
        m1_prog.base_model.set_active_segments(active)
        m2_prog.base_model.set_active_segments(active)
        _, val_mse, _ = _train_dual(m1_prog, m2_prog, active, loader_train, loader_val,
                                     EPOCHS_PER_STAGE)
        prog_mses.append(val_mse)

    # Random all-at-once
    total_epochs = MAX_SEGMENTS * EPOCHS_PER_STAGE
    initialize_environment(SEED)
    m1_rnd, m2_rnd = _create_dual_model(Nxvars, Nyvars, MAX_SEGMENTS)
    active = torch.arange(MAX_SEGMENTS, device=DEVICE)
    _, rnd_mse, _ = _train_dual(m1_rnd, m2_rnd, active, loader_train, loader_val,
                                 total_epochs)

    # Guard against numerical pathologies and catastrophic blow-ups.
    assert all(math.isfinite(m) for m in prog_mses), (
        f"Progressive MSEs must be finite: {prog_mses}"
    )
    assert math.isfinite(rnd_mse), f"Random MSE must be finite: {rnd_mse}"
    assert all(m < 1e6 for m in prog_mses), (
        f"Progressive MSEs contain extreme values: {prog_mses}"
    )
    assert rnd_mse < 1e6, f"Random MSE extreme: {rnd_mse:.3e}"

    assert prog_mses[-1] < 1.0, (
        f"Progressive final MSE too large: {prog_mses[-1]:.3e}"
    )
    assert prog_mses[-1] < prog_mses[0], (
        f"No improvement from adding segments: first={prog_mses[0]:.3e}, last={prog_mses[-1]:.3e}"
    )
    competitive_ratio = prog_mses[-1] / max(rnd_mse, 1e-20)
    assert competitive_ratio < 20.0, (
        f"Progressive should stay competitive vs random all-at-once: "
        f"ratio={competitive_ratio:.2f}, progressive={prog_mses[-1]:.3e}, random={rnd_mse:.3e}"
    )


@requires_data
@pytest.mark.slow
@xfail_progressive_dual
def test_reproducibility_dual():
    """Two identical progressive runs -> same MSE trajectory."""
    Nxvars, Nyvars, loader_train, loader_val = _load_data()

    def _run_progressive():
        initialize_environment(SEED)
        m1, m2 = _create_dual_model(Nxvars, Nyvars, MAX_SEGMENTS)
        m1.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)
        m2.base_model.enable_segment_introduction(True, reset_state=True, zero_all=True)
        mses = []
        for n_seg in range(1, MAX_SEGMENTS + 1):
            active = torch.arange(n_seg, device=DEVICE)
            m1.base_model.set_active_segments(active)
            m2.base_model.set_active_segments(active)
            _, val_mse, _ = _train_dual(m1, m2, active, loader_train, loader_val,
                                         EPOCHS_PER_STAGE)
            mses.append(val_mse)
        return mses

    mses1 = _run_progressive()
    mses2 = _run_progressive()

    max_rel_diff = max(
        abs(a - b) / max(abs(a), abs(b), 1e-20)
        for a, b in zip(mses1, mses2)
    )
    assert max_rel_diff < 0.01, (
        f"Dual progressive not reproducible, max relative diff={max_rel_diff:.3e}\n"
        f"  Run 1: {mses1}\n  Run 2: {mses2}"
    )


@requires_data
@pytest.mark.slow
def test_composition_correctness():
    """Dual output matches manual model2(model1(x))."""
    initialize_environment(SEED)
    Nxvars, Nyvars, loader_train, loader_val = _load_data()

    m1, m2 = _create_dual_model(Nxvars, Nyvars, MAX_SEGMENTS)
    active = torch.arange(MAX_SEGMENTS, device=DEVICE)
    seg_adapt1 = SegmentedAdaptor(m1, segments=active)
    seg_adapt2 = SegmentedAdaptor(m2, segments=active)
    adapt = DualSegmentedAdaptor(seg_adapt1, seg_adapt2)

    x_batch, _ = next(iter(loader_train))
    x_batch = x_batch.to(DEVICE)

    with torch.no_grad():
        out_dual = adapt(x_batch)
        mid = m1(x_batch)
        out_manual = m2(mid)

    max_diff = (out_dual - out_manual).abs().max().item()
    assert max_diff < 1e-12, (
        f"Dual output != model2(model1(x)), max diff={max_diff:.3e}"
    )
