# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Cached local-parallel direct-solve benchmark based on examples/fitting/fit_simple.py."""

import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

_EXAMPLE_DIR = Path(__file__).resolve().parent
_CACHE_DIR = Path(tempfile.gettempdir()) / "nestynet_fit_simple_cached_parallel"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
(_CACHE_DIR / "mpl").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR / "mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

DEFAULT_FILEPATH = "data/pb011_I_12_11_data.csv"
BATCH_SIZE = 2000
NUM_SEGMENTS = 20
GMODEL_SCALE = 0.1
MODEL_BASE_NAME = "G_Model"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_cfg(*, local_parallel: bool, workers: int) -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        verbose=False,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        enable_parameter_scaling=False,
        auto_enable_linear_refinement=False,
        linear_refinement=False,
        enable_reseeding=False,
        timing_profile_enable=True,
        local_cached_parallel_direct_enable=local_parallel,
        local_cached_parallel_direct_workers=workers,
        local_cached_parallel_direct_min_batches=1,
        log_file=None,
    )


def setup(
    *,
    train_size: int,
    val_size: int,
    filepath: str = DEFAULT_FILEPATH,
    cache_all_batches: bool = False,
    cfg: nestynet.optimizer.LMConfig | None = None,
):
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    Nyvars = y_data.shape[1]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        Nyvars,
        Nxvars,
        NUM_SEGMENTS,
        GMODEL_SCALE,
        dtype,
        device,
    ).to(device).to(dtype)

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=train_size,
        ndata_select_val=val_size,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=train_size,
        ndata_select_val=val_size,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )

    datagen_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=True,
    )
    datagen_val = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=True,
    )

    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(NUM_SEGMENTS),
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
                cache_all_batches=cache_all_batches,
            )
        return factory

    if cfg is None:
        cfg = build_cfg(local_parallel=cache_all_batches, workers=0)

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(datagen_train)],
        residual_module_factories_val=[seg_factory(datagen_val)],
        cfg=cfg,
    )
    return opt, device


def benchmark_case(
    *,
    dataset_size: int,
    local_parallel: bool,
    workers: int,
    warmup_steps: int,
    timed_steps: int,
    filepath: str,
):
    initialize_environment(seed=42)
    opt, device = setup(
        train_size=dataset_size,
        val_size=dataset_size,
        filepath=filepath,
        cache_all_batches=local_parallel,
        cfg=build_cfg(local_parallel=local_parallel, workers=workers),
    )

    for _ in range(int(warmup_steps)):
        _sync_device(device)
        opt.step()
        _sync_device(device)
        if opt.state.get("halt", False):
            break

    times_ms = []
    block_ms = []
    for _ in range(int(timed_steps)):
        _sync_device(device)
        t0 = time.perf_counter()
        opt.step()
        _sync_device(device)
        times_ms.append(1e3 * (time.perf_counter() - t0))
        block_ms.append(float(opt.state.get("timing_iter_block_assembly_ms", 0.0)))
        if opt.state.get("halt", False):
            break

    mode = "cached_parallel" if local_parallel else "serial"
    row = {
        "mode": mode,
        "dataset_size": int(dataset_size),
        "batch_size": int(BATCH_SIZE),
        "num_batches": int(dataset_size // BATCH_SIZE),
        "mean_step_ms": float(sum(times_ms) / max(1, len(times_ms))),
        "mean_block_assembly_ms": float(sum(block_ms) / max(1, len(block_ms))),
        "local_cached_parallel_last_mode": str(opt.state.get("local_cached_parallel_direct_last_mode", "")),
        "local_cached_parallel_last_reason": str(opt.state.get("local_cached_parallel_direct_last_reason", "")),
        "local_cached_parallel_last_workers": int(opt.state.get("local_cached_parallel_direct_last_workers", 0)),
    }
    print(
        f"{mode:16s} size={dataset_size:5d} batches={row['num_batches']:2d} "
        f"step={row['mean_step_ms']:8.2f} ms block={row['mean_block_assembly_ms']:8.2f} ms "
        f"path={row['local_cached_parallel_last_mode']}"
    )
    return row


def write_csv(rows, path: Path) -> None:
    fieldnames = [
        "mode",
        "dataset_size",
        "batch_size",
        "num_batches",
        "mean_step_ms",
        "mean_block_assembly_ms",
        "local_cached_parallel_last_mode",
        "local_cached_parallel_last_reason",
        "local_cached_parallel_last_workers",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_plot(rows, path: Path) -> None:
    by_mode = {}
    for row in rows:
        by_mode.setdefault(row["mode"], []).append(row)
    for vals in by_mode.values():
        vals.sort(key=lambda r: r["dataset_size"])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(
        [r["dataset_size"] for r in by_mode["serial"]],
        [r["mean_step_ms"] for r in by_mode["serial"]],
        marker="o",
        linewidth=2.0,
        label="Serial direct_solve",
    )
    ax.plot(
        [r["dataset_size"] for r in by_mode["cached_parallel"]],
        [r["mean_step_ms"] for r in by_mode["cached_parallel"]],
        marker="o",
        linewidth=2.0,
        label="Cached local-parallel direct_solve",
    )
    ax.set_title("LM Step Time vs Dataset Size")
    ax.set_xlabel("Training size = validation size")
    ax.set_ylabel("Mean LM step time [ms]")
    ax.set_ylim(bottom=0.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filepath", default=DEFAULT_FILEPATH, help="CSV dataset path.")
    parser.add_argument("--max-size", type=int, default=20000, help="Largest train/val size to benchmark.")
    parser.add_argument("--step-size", type=int, default=2000, help="Sweep increment for train/val size.")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Unmeasured warm-up LM steps.")
    parser.add_argument("--timed-steps", type=int, default=100, help="Measured LM steps per dataset size.")
    parser.add_argument("--workers", type=int, default=0, help="Cached-parallel worker count (0 -> auto).")
    parser.add_argument(
        "--plot-out",
        default=str(Path(__file__).with_name("fit_simple_compare_cached_parallel_timing.png")),
        help="Path to save the timing plot.",
    )
    parser.add_argument(
        "--csv-out",
        default=str(Path(__file__).with_name("fit_simple_compare_cached_parallel_timing.csv")),
        help="Path to save raw timing rows.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sizes = list(range(BATCH_SIZE, int(args.max_size) + 1, int(args.step_size)))
    rows = []
    for size in sizes:
        rows.append(
            benchmark_case(
                dataset_size=size,
                local_parallel=False,
                workers=int(args.workers),
                warmup_steps=int(args.warmup_steps),
                timed_steps=int(args.timed_steps),
                filepath=args.filepath,
            )
        )
        rows.append(
            benchmark_case(
                dataset_size=size,
                local_parallel=True,
                workers=int(args.workers),
                warmup_steps=int(args.warmup_steps),
                timed_steps=int(args.timed_steps),
                filepath=args.filepath,
            )
        )

    csv_out = Path(args.csv_out).resolve()
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, csv_out)

    plot_out = Path(args.plot_out).resolve()
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    make_plot(rows, plot_out)

    print(f"WROTE_CSV  {csv_out}")
    print(f"WROTE_PLOT {plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
