# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Profile a small (~2000 parameter) direct_solve LM fit.

Usage:
    python bench/profile_direct_small.py [--steps N] [--segments S] [--profile] [--device cpu]
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import nestynet  # noqa: E402
from nestynet.default_setup import dtype, initialize_environment, np_dtype  # noqa: E402


def build_optimizer(num_segments: int, device_str: str, batch_size: int = 2000):
    initialize_environment(seed=42)
    filepath = str(ROOT / "data" / "pb011_I_12_11_data.csv")

    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    Nout = y_data.shape[1]

    device = torch.device(device_str)
    model = nestynet.nets.NestyNet_Model(
        "G_Model", Nout, Nxvars, num_segments, 0.1, dtype, device
    ).to(device).to(dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"segments={num_segments} n_params={n_params} device={device}")

    ds = nestynet.dataloader.PhysDataset(
        filepath, mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=batch_size, ndata_select_val=batch_size,
        Nxvars=Nxvars, np_dtype=np_dtype,
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=True)
    ds_val = nestynet.dataloader.PhysDataset(
        filepath, mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=batch_size, ndata_select_val=batch_size,
        Nxvars=Nxvars, np_dtype=np_dtype,
    )
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=batch_size, shuffle=False, drop_last=True)

    def seg_factory(dataloader):
        def factory(_optim):
            seg = nestynet.adaptors.SegmentedAdaptor(
                model, segments=torch.arange(num_segments), block_size_target=None
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg], dataloader=dataloader, device=device
            )
        return factory

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        log_file=None,
        log_to_console=False,
        verbose=False,
        iter_check=10_000,
        use_quadratic_extrapolation=True,
        acceptance_probe_batches=1,
        acceptance_confirm_batches=4,
        acceptance_stage_rel_band=0.02,
        acceptance_full_on_accept=True,
        acceptance_loss_cache_max_entries=512,
    )
    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(dl)],
        residual_module_factories_val=[seg_factory(dl_val)],
        cfg=cfg,
    )
    return opt


def run_steps(opt, steps: int):
    losses = []
    t0 = time.perf_counter()
    per_step = []
    for i in range(steps):
        t1 = time.perf_counter()
        loss, loss_val = opt.step()
        per_step.append(time.perf_counter() - t1)
        losses.append(float(loss))
        print(f"step {i+1}: {per_step[-1]*1000:.0f}ms loss={losses[-1]:.6e}", flush=True)
        if opt.state.get("halt"):
            print(f"halted at step {i+1}")
            break
    total = time.perf_counter() - t0
    return total, per_step, losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--segments", type=int, default=57)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    opt = build_optimizer(args.segments, args.device)

    # warmup (first steps include one-time setup costs)
    if args.warmup:
        run_steps(opt, args.warmup)

    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
        total, per_step, losses = run_steps(opt, args.steps)
        pr.disable()
        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
        ps.print_stats(60)
        print(s.getvalue())
        pr.dump_stats(str(ROOT / "bench" / "profile_direct_small.prof"))
    else:
        total, per_step, losses = run_steps(opt, args.steps)

    print(f"steps={len(per_step)} total={total:.3f}s mean={total/len(per_step)*1000:.1f}ms/step")
    print("per-step ms:", " ".join(f"{t*1000:.0f}" for t in per_step))
    print(f"first_loss={losses[0]:.6e} last_loss={losses[-1]:.6e}")


if __name__ == "__main__":
    main()
