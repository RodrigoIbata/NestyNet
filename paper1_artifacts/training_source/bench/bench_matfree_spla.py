# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Matfree LM with and without SPLA: wall time, PCG its, branch telemetry."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype


def build_optimizer(spla: bool, num_segments=57, batch_size=2000):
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
        LM_strategy="matfree", spla_enable=spla,
        log_file=None, log_to_console=False, verbose=False, iter_check=10_000,
    )
    return nestynet.optimizer.Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)


def run(label, spla, steps=25):
    opt = build_optimizer(spla)
    t0 = time.perf_counter()
    rows = []
    for i in range(steps):
        loss, _ = opt.step()
        rows.append((
            i + 1, time.perf_counter() - t0,
            opt.state.get("_pcg_last_its"),
            opt.state.get("spla_branch", "-"),
            opt.state.get("spla_r_used", "-"),
            bool(opt.state.get("spla_one_shot_used", False)),
            float(loss),
        ))
        if opt.state.get("halt"):
            break
    total = time.perf_counter() - t0
    print(f"\n=== {label}: total={total:.2f}s, final loss={rows[-1][6]:.4e} ===")
    print("step  cum_s  pcg_its              branch  r_used 1shot  loss")
    for i, cum, its, br, r, oneshot, loss in rows:
        print(f"{i:4d} {cum:6.1f} {str(its):>8} {str(br):>19} {str(r):>6} {str(oneshot):>5} {loss:.4e}")
    return total, rows[-1][6]


t0_, l0 = run("matfree, SPLA off", spla=False)
t1_, l1 = run("matfree, SPLA on (defaults)", spla=True)
print(f"\nSPLA off: {t0_:.1f}s -> loss {l0:.3e}")
print(f"SPLA on : {t1_:.1f}s -> loss {l1:.3e}   speedup x{t0_/t1_:.2f}")
