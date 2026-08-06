# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Compare matfree LM: default Jacobi vs block preconditioner (per-step PCG its)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype


def build_optimizer(block_precond: bool, num_segments=57, batch_size=2000):
    initialize_environment(seed=42)
    filepath = str(ROOT / "data" / "pb011_I_12_11_data.csv")
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    Nout = y_data.shape[1]
    device = torch.device("cpu")
    model = nestynet.nets.NestyNet_Model(
        "G_Model", Nout, Nxvars, num_segments, 0.1, dtype, device
    ).to(device).to(dtype)

    ds = nestynet.dataloader.PhysDataset(
        filepath, mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=batch_size, ndata_select_val=batch_size,
        Nxvars=Nxvars, np_dtype=np_dtype,
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=True)

    def factory(_optim):
        seg = nestynet.adaptors.SegmentedAdaptor(
            model, segments=torch.arange(num_segments), block_size_target=None
        )
        return nestynet.optimizer.ResidualsModule(providers=[seg], dataloader=dl, device=device)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="matfree",
        spla_enable=False,
        enable_block_precond=block_precond,
        log_file=None, log_to_console=False, verbose=False,
        iter_check=10_000,
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()), [factory], cfg=cfg
    )
    return opt


def run(label, block_precond, steps=15):
    opt = build_optimizer(block_precond)
    t0 = time.perf_counter()
    rows = []
    for i in range(steps):
        t1 = time.perf_counter()
        loss, _ = opt.step()
        dt = time.perf_counter() - t1
        its = opt.state.get("_pcg_last_its")
        rows.append((i + 1, dt * 1000, its, float(loss)))
        if opt.state.get("halt"):
            break
    total = time.perf_counter() - t0
    print(f"\n=== {label}: total={total:.2f}s ===")
    print("step    ms    pcg_its   loss")
    for i, ms, its, loss in rows:
        print(f"{i:4d} {ms:8.0f} {str(its):>8} {loss:.4e}")
    return total


t_jac = run("Jacobi (default)", block_precond=False)
t_blk = run("Block preconditioner", block_precond=True)
print(f"\nJacobi {t_jac:.2f}s  vs block {t_blk:.2f}s  -> x{t_jac/max(t_blk,1e-9):.2f}")
