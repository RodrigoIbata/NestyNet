# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Marquardt-compatible adaptive PCG tolerance for matfree LM.

Acceptance under lambda_scheme='marquardt' compares actual losses only, so the
linear solve accuracy is free to float: keep PCG loose while steps are being
accepted, tighten only after a rejection. This script compares that rule
against the default rtol = max(1e-6, lam/(lam+1)) schedule at equal step
counts.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype


def build_optimizer(num_segments=57, batch_size=2000):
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
        LM_strategy="matfree", spla_enable=False,
        log_file=None, log_to_console=False, verbose=False, iter_check=10_000,
    )
    return nestynet.optimizer.Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)


FLOOR_MAX = 3e-2   # loose tolerance while steps keep being accepted
FLOOR_MIN = 1e-6   # never tighter than the current default floor
TIGHTEN = 0.1      # on rejection
RELAX = 2.0        # on acceptance


def run(label, adaptive=False, steps=25):
    opt = build_optimizer()
    floor = FLOOR_MAX if adaptive else None
    if adaptive:
        orig = opt._pcg
        def clamped(b, **kw):
            kw["rtol"] = max(float(kw.get("rtol", 1e-10)), floor_box[0])
            return orig(b, **kw)
        floor_box = [floor]
        opt._pcg = clamped

    t0 = time.perf_counter()
    rows = []
    prev_loss = None
    for i in range(steps):
        loss, _ = opt.step()
        loss = float(loss)
        if adaptive and prev_loss is not None:
            if loss < prev_loss * (1 - 1e-12):     # accepted: stay loose
                floor_box[0] = min(floor_box[0] * RELAX, FLOOR_MAX)
            else:                                   # rejected/stalled: tighten
                floor_box[0] = max(floor_box[0] * TIGHTEN, FLOOR_MIN)
        prev_loss = loss
        rows.append((i + 1, time.perf_counter() - t0,
                     opt.state.get("_pcg_last_its"),
                     floor_box[0] if adaptive else float("nan"), loss))
        if opt.state.get("halt"):
            break
    total = time.perf_counter() - t0
    print(f"\n=== {label}: total={total:.2f}s, final loss={rows[-1][4]:.4e} ===")
    print("step  cum_s  pcg_its    floor     loss")
    for i, cum, its, fl, loss in rows:
        print(f"{i:4d} {cum:6.1f} {str(its):>8} {fl:9.1e} {loss:.4e}")
    return total, rows[-1][4]


t0_, l0 = run("default schedule")
t1_, l1 = run("adaptive accept/reject floor", adaptive=True)
print(f"\ndefault : {t0_:.1f}s -> loss {l0:.3e}")
print(f"adaptive: {t1_:.1f}s -> loss {l1:.3e}   speedup x{t0_/t1_:.2f}")
