# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Visual speed benchmark on AI Feynman pb029:
  - Single-stage: SegmentedAdaptor vs AutogradAdaptor
  - Dual-stage:   DualSegmentedAdaptor vs AutogradAdaptor (two-layer model)

Target expression (stiff):
    x0 * sin(x2*x1/2)^2 / sin(x1/2)^2

This benchmark uses CSV data from:
    data/pb029_I_30_3_data.csv

Outputs:
  - publication-style plot with LM step runtimes and speedups
  - CSV files with summary and raw timing data
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# Keep matplotlib caches in the example folder to avoid permission issues.
MPL_CACHE_DIR = Path(__file__).resolve().parent / ".mpl-cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

PB029_FORMULA = "x0*sin(x2*x1/2)^2 / sin(x1/2)^2"
FAMILY_SINGLE = "single"
FAMILY_DUAL = "dual"

DEFAULT_SEGMENTED_NUM_SEGMENTS = [8, 16, 32, 48]
DEFAULT_DUAL_NUM_SEGMENTS = [4, 8, 16, 24]


@dataclass(frozen=True)
class MethodSpec:
    method_kind: str
    label: str
    family: str
    block_size: Optional[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark single and dual segmented LM speedup on AI Feynman pb029."
    )
    parser.add_argument(
        "--filepath",
        type=str,
        default="data/pb029_I_30_3_data.csv",
        help="CSV filepath for pb029 data.",
    )
    parser.add_argument(
        "--segmented-num-segments",
        type=int,
        nargs="+",
        default=DEFAULT_SEGMENTED_NUM_SEGMENTS,
        help="Segment counts for 1-layer Segmented/Autograd benchmark.",
    )
    parser.add_argument(
        "--dual-num-segments",
        type=int,
        nargs="+",
        default=DEFAULT_DUAL_NUM_SEGMENTS,
        help="Segment counts for 2-layer DualSegmented/Autograd benchmark.",
    )
    parser.add_argument("--train-size", type=int, default=2000, help="Number of training samples.")
    parser.add_argument("--val-size", type=int, default=2000, help="Number of validation samples.")
    parser.add_argument("--batch-size", type=int, default=2000, help="Requested batch size (full batch is enforced).")
    parser.add_argument("--model-scale", type=float, default=0.1, help="Initial model parameter scale.")
    parser.add_argument("--repeats", type=int, default=5, help="Independent repeats per setup.")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Warmup optimizer steps.")
    parser.add_argument("--timed-steps", type=int, default=200, help="Timed optimizer steps.")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Retry a benchmark run this many times if optimizer raises.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).with_name("segmented_dual_vs_autograd_speedup.pdf")),
        help="Output figure path.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="Figure DPI.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip benchmarking; re-plot from existing summary/raw CSV files.",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=1,
        help="Number of CPU threads for PyTorch/BLAS (default: 1 for reproducible timing).",
    )
    return parser.parse_args()


def sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)


def _clean_segment_list(values: Sequence[int], *, name: str) -> List[int]:
    out: List[int] = []
    seen = set()
    for raw in values:
        n = int(raw)
        if n <= 0:
            raise ValueError(f"{name} must contain only positive integers, got {n}.")
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
    if not out:
        raise ValueError(f"{name} must contain at least one segment count.")
    return out


def resolve_data_path(filepath: str) -> Path:
    candidates = [
        Path(filepath),
        Path(__file__).resolve().parent / filepath,
        Path(__file__).resolve().parents[2] / filepath,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find data file. Checked: {checked}")


def make_pb029_dataloaders(
    *,
    filepath: Path,
    train_size: int,
    val_size: int,
    requested_batch_size: int,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, int, int, int, int]:
    _x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(str(filepath))
    nyvars = int(y_data.shape[1])

    dataset_train = nestynet.dataloader.PhysDataset(
        str(filepath),
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=train_size,
        ndata_select_val=val_size,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        str(filepath),
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=train_size,
        ndata_select_val=val_size,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )

    # LM timing is most stable in full-batch mode; partial batches can trigger
    # adaptor-specific path differences that blur pure Jacobian-cost comparisons.
    if requested_batch_size < int(len(dataset_train)):
        print(
            f"Requested batch_size={requested_batch_size}, "
            f"but using full-batch train={int(len(dataset_train))} for LM timing."
        )
    batch_size_train = int(len(dataset_train))
    batch_size_val = int(len(dataset_val))

    dl_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size_train, shuffle=False, drop_last=False)
    dl_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size_val, shuffle=False, drop_last=False)
    return dl_train, dl_val, int(nxvars), nyvars, len(dataset_train), len(dataset_val)


def _build_single_stage_model(
    *,
    num_segments: int,
    nx: int,
    ny: int,
    seg_width: int,
    model_scale: float,
    device: torch.device,
) -> torch.nn.Module:
    return (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            ny,
            nx,
            num_segments,
            model_scale,
            dtype,
            device,
            seg_width=seg_width,
        )
        .to(device)
        .to(dtype)
    )


def _build_dual_stage_models(
    *,
    num_segments: int,
    nx: int,
    ny: int,
    model_scale: float,
    device: torch.device,
) -> Tuple[torch.nn.Module, torch.nn.Module]:
    nmid = nx + 2
    stage0 = (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            nmid,
            nx,
            num_segments,
            model_scale,
            dtype,
            device,
            seg_width=1,  # match the fit_dual.py setup
        )
        .to(device)
        .to(dtype)
    )
    stage1 = (
        nestynet.nets.NestyNet_Model(
            "G_Model",
            ny,
            nmid,
            num_segments,
            model_scale,
            dtype,
            device,
        )
        .to(device)
        .to(dtype)
    )
    return stage0, stage1


def build_optimizer(
    *,
    method_kind: str,
    block_size: Optional[int],
    num_segments: int,
    nx: int,
    ny: int,
    seg_width: int,
    model_scale: float,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> nestynet.optimizer.Predictive_LM_Optimizer:
    if method_kind == "autograd_single":
        model = _build_single_stage_model(
            num_segments=num_segments, nx=nx, ny=ny, seg_width=seg_width, model_scale=model_scale, device=device
        )
        # Vectorized functorch Jacobian (jacfwd for P<=R): the honest best-practice
        # autograd baseline. Bit-identical to the per-column jvp loop but 3-5x
        # faster, so the comparison cannot be dismissed as a strawman. (torch.compile
        # is NOT used: it silently zeros the forward-mode Jacobian, and its only
        # correct mode -- reverse -- is slower than eager jacfwd.)
        provider: torch.nn.Module = nestynet.adaptors.VectorizedAutogradAdaptor(model)
        params = list(model.parameters())

    elif method_kind == "segmented_single":
        model = _build_single_stage_model(
            num_segments=num_segments, nx=nx, ny=ny, seg_width=seg_width, model_scale=model_scale, device=device
        )
        provider = nestynet.adaptors.SegmentedAdaptor(
            model,
            segments=torch.arange(num_segments),
            block_size_target=block_size,
        )
        params = list(model.parameters())

    elif method_kind == "autograd_dual":
        stage0, stage1 = _build_dual_stage_models(
            num_segments=num_segments, nx=nx, ny=ny, model_scale=model_scale, device=device
        )
        model = torch.nn.Sequential(stage0, stage1)
        # Same vectorized functorch Jacobian baseline as the single-layer case
        # (jacfwd for P<=R): the honest best-practice autograd baseline, bit-identical
        # to the per-column jvp loop but 3-5x faster, so the two-layer comparison is
        # likewise not a strawman.
        provider = nestynet.adaptors.VectorizedAutogradAdaptor(model)
        params = list(model.parameters())

    elif method_kind == "dual_segmented":
        stage0, stage1 = _build_dual_stage_models(
            num_segments=num_segments, nx=nx, ny=ny, model_scale=model_scale, device=device
        )
        seg0 = nestynet.adaptors.SegmentedAdaptor(
            stage0,
            segments=torch.arange(num_segments),
            block_size_target=None,
        )
        seg1 = nestynet.adaptors.SegmentedAdaptor(
            stage1,
            segments=torch.arange(num_segments),
            block_size_target=block_size,
        )
        provider = nestynet.adaptors.DualSegmentedAdaptor(seg0, seg1)
        params = list(provider.parameters())

    else:
        raise ValueError(f"Unsupported method_kind={method_kind!r}")

    def make_residual_factory(dataloader: torch.utils.data.DataLoader):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[provider],
                dataloader=dataloader,
                device=device,
            )

        return factory

    cfg = nestynet.optimizer.LMConfig(
        verbose=False,
        max_iter=100000,
        chisq_tol=1e-16,
        LM_strategy="direct_solve",
        spla_enable=False,
        block_topology_cache_enable=False,
    )

    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [make_residual_factory(train_loader)],
        residual_module_factories_val=[make_residual_factory(val_loader)],
        cfg=cfg,
    )
    return optimizer


def method_specs_by_family() -> Dict[str, List[MethodSpec]]:
    return {
        FAMILY_SINGLE: [
            MethodSpec("autograd_single", "Autograd (1-layer)", FAMILY_SINGLE, None),
            MethodSpec("segmented_single", "Segmented (1-layer, block=None)", FAMILY_SINGLE, None),
        ],
        FAMILY_DUAL: [
            MethodSpec("autograd_dual", "Autograd (2-layer)", FAMILY_DUAL, None),
            MethodSpec("dual_segmented", "DualSegmented (2-layer, block=None)", FAMILY_DUAL, None),
        ],
    }


def summarize_records(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, int, str], List[float]] = {}
    for row in records:
        key = (str(row["family"]), int(row["num_segments"]), str(row["method"]))
        grouped.setdefault(key, []).append(float(row["time_ms"]))

    summary: List[Dict[str, object]] = []
    for (family, num_segments, method), values in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        arr = np.asarray(values, dtype=np.float64)
        summary.append(
            {
                "family": family,
                "num_segments": num_segments,
                "method": method,
                "mean_ms": float(np.mean(arr)),
                "std_ms": float(np.std(arr)),
                "median_ms": float(np.median(arr)),
                "min_ms": float(np.min(arr)),
                "max_ms": float(np.max(arr)),
                "n_samples": int(arr.size),
            }
        )
    return summary


def compute_speedup_table(summary: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    baseline_by_family = {
        FAMILY_SINGLE: "Autograd (1-layer)",
        FAMILY_DUAL: "Autograd (2-layer)",
    }

    by_case: Dict[Tuple[str, int], Dict[str, Dict[str, object]]] = {}
    for row in summary:
        key = (str(row["family"]), int(row["num_segments"]))
        by_case.setdefault(key, {})[str(row["method"])] = dict(row)

    speedups: List[Dict[str, object]] = []
    for (family, nseg) in sorted(by_case.keys(), key=lambda x: (x[0], x[1])):
        rows = by_case[(family, nseg)]
        baseline_label = baseline_by_family.get(family)
        if baseline_label is None or baseline_label not in rows:
            continue
        baseline_ms = float(rows[baseline_label]["mean_ms"])
        for method, row in rows.items():
            if method == baseline_label:
                continue
            speedups.append(
                {
                    "family": family,
                    "num_segments": nseg,
                    "method": method,
                    "baseline_method": baseline_label,
                    "speedup_vs_autograd": baseline_ms / float(row["mean_ms"]),
                }
            )
    return speedups


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _display_label(method: str) -> str:
    """Legend text: mark the autograd baseline as the vectorized functorch
    Jacobian so the figure is self-documenting (palette stays keyed on the raw
    method name)."""
    return method.replace("Autograd (", "Autograd (vectorized, ").replace(", block=None", "")


def plot_results(
    *,
    summary: Sequence[Dict[str, object]],
    speedups: Sequence[Dict[str, object]],
    output_path: Path,
    title_suffix: str,
    dpi: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "font.size": 11,
        }
    )

    palette = {
        "Autograd (1-layer)": "#C74B36",
        "Segmented (1-layer, block=None)": "#136F63",
        "Autograd (2-layer)": "#E07A2F",
        "DualSegmented (2-layer, block=None)": "#2E86AB",
    }
    family_linestyle = {FAMILY_SINGLE: "-", FAMILY_DUAL: "--"}
    family_marker = {FAMILY_SINGLE: "o", FAMILY_DUAL: "s"}

    fig = plt.figure(figsize=(7.0, 7.4))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.28)
    ax_time = fig.add_subplot(grid[0])
    ax_speed = fig.add_subplot(grid[1])

    # -------- runtime panel --------
    method_rows: Dict[str, List[Dict[str, object]]] = {}
    method_family: Dict[str, str] = {}
    all_segments = set()
    for row in summary:
        method = str(row["method"])
        fam = str(row["family"])
        method_rows.setdefault(method, []).append(dict(row))
        method_family[method] = fam
        all_segments.add(int(row["num_segments"]))

    methods = sorted(method_rows.keys(), key=lambda m: (not m.startswith("Autograd"), method_family[m], m))

    ag_handles: List = []
    ag_labels: List[str] = []
    seg_handles: List = []
    seg_labels: List[str] = []
    for method in methods:
        rows = sorted(method_rows[method], key=lambda r: int(r["num_segments"]))
        fam = method_family[method]
        x = np.asarray([int(r["num_segments"]) for r in rows], dtype=np.float64)
        y = np.asarray([float(r["mean_ms"]) for r in rows], dtype=np.float64)
        s = np.asarray([float(r["std_ms"]) for r in rows], dtype=np.float64)

        (line,) = ax_time.plot(
            x,
            y,
            marker=family_marker.get(fam, "o"),
            markersize=6,
            linewidth=2.1,
            linestyle=family_linestyle.get(fam, "-"),
            label=_display_label(method),
            color=palette.get(method, "#555555"),
        )
        lower = np.clip(y - s, a_min=1e-6, a_max=None)
        upper = y + s
        ax_time.fill_between(x, lower, upper, color=palette.get(method, "#555555"), alpha=0.12)
        if method.startswith("Autograd"):
            ag_handles.append(line); ag_labels.append(_display_label(method))
        else:
            seg_handles.append(line); seg_labels.append(_display_label(method))

    ax_time.set_yscale("log")
    ax_time.set_ylabel("LM step time (ms)")
    ax_time.set_title("Runtime by segment count")
    ax_time.set_xticks(sorted(all_segments))
    # Two legends: autograd (top right), segmented (bottom right).
    leg_ag = ax_time.legend(ag_handles, ag_labels, frameon=True, framealpha=0.95,
                            fontsize=9, loc="upper right")
    ax_time.add_artist(leg_ag)
    ax_time.legend(seg_handles, seg_labels, frameon=True, framealpha=0.95,
                   fontsize=9, loc="lower right")
    ax_time.grid(True, which="both", alpha=0.25)

    # -------- speedup panel --------
    speed_rows: Dict[str, List[Dict[str, object]]] = {}
    for row in speedups:
        speed_rows.setdefault(str(row["method"]), []).append(dict(row))

    for method in sorted(speed_rows.keys()):
        rows = sorted(speed_rows[method], key=lambda r: int(r["num_segments"]))
        fam = str(rows[0]["family"]) if rows else FAMILY_SINGLE
        x = np.asarray([int(r["num_segments"]) for r in rows], dtype=np.float64)
        y = np.asarray([float(r["speedup_vs_autograd"]) for r in rows], dtype=np.float64)

        ax_speed.plot(
            x,
            y,
            marker=family_marker.get(fam, "o"),
            markersize=6,
            linewidth=2.3,
            linestyle=family_linestyle.get(fam, "-"),
            label=_display_label(method),
            color=palette.get(method, "#555555"),
        )
        up = fam == FAMILY_SINGLE
        for xi, yi in zip(x, y):
            ax_speed.text(xi, yi * (1.11 if up else 0.90), f"{yi:.0f}x", ha="center",
                          va=("bottom" if up else "top"), fontsize=8,
                          color=palette.get(method, "#1F1F1F"))

    ax_speed.set_yscale("log")
    if speedups:
        max_speed = max(float(v["speedup_vs_autograd"]) for v in speedups)
        ax_speed.set_ylim(4.0, max_speed * 1.8)
    ax_speed.set_yticks([5, 10, 20, 50, 100]); ax_speed.set_yticklabels(["5", "10", "20", "50", "100"])
    ax_speed.set_ylabel("Speedup vs autograd")
    ax_speed.set_xlabel("Number of segments")
    ax_speed.set_xticks(sorted(all_segments))
    ax_speed.set_title("Speedup grows with model size")
    ax_speed.legend(frameon=True, framealpha=0.95, fontsize=9, loc="upper right")
    ax_speed.grid(True, which="both", alpha=0.25)

    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def read_summary_csv(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(
                {
                    "family": row["family"],
                    "num_segments": int(row["num_segments"]),
                    "method": row["method"],
                    "mean_ms": float(row["mean_ms"]),
                    "std_ms": float(row["std_ms"]),
                    "median_ms": float(row["median_ms"]),
                    "min_ms": float(row["min_ms"]),
                    "max_ms": float(row["max_ms"]),
                    "n_samples": int(row["n_samples"]),
                }
            )
    return rows


def _pin_threads(n: int) -> None:
    """Restrict PyTorch and BLAS backends to *n* CPU threads."""
    torch.set_num_threads(n)
    torch.set_num_interop_threads(n)
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n)  # Apple Accelerate
    print(f"Pinned to {n} CPU thread(s)  (torch.get_num_threads()={torch.get_num_threads()})")


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)

    if not args.plot_only:
        _pin_threads(args.num_threads)

    if args.plot_only:
        summary_csv = output_path.with_suffix(".csv")
        if not summary_csv.exists():
            raise FileNotFoundError(
                f"--plot-only requires existing summary CSV: {summary_csv}"
            )
        print(f"Reading existing summary from {summary_csv}")
        summary = read_summary_csv(summary_csv)
        speedups = compute_speedup_table(summary)

        plot_results(
            summary=summary,
            speedups=speedups,
            output_path=output_path,
            title_suffix=PB029_FORMULA,
            dpi=args.dpi,
        )

        print("\nSummary (mean ms/step):")
        for row in summary:
            print(
                f"  family={row['family']:<6} | segments={row['num_segments']:>3} | "
                f"{row['method']:<36} {row['mean_ms']:9.2f} ms"
            )
        print(f"\nFigure saved:  {output_path}")
        return

    segmented_segments = _clean_segment_list(args.segmented_num_segments, name="--segmented-num-segments")
    dual_segments = _clean_segment_list(args.dual_num_segments, name="--dual-num-segments")

    initialize_environment(seed=args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")
    data_path = resolve_data_path(args.filepath)
    print(f"Data: {data_path}")
    print(f"Target: {PB029_FORMULA}")

    methods_by_family = method_specs_by_family()
    print("Methods:")
    print("  single:", ", ".join(spec.label for spec in methods_by_family[FAMILY_SINGLE]))
    print("  dual:  ", ", ".join(spec.label for spec in methods_by_family[FAMILY_DUAL]))
    print(f"Segment sweep (single): {segmented_segments}")
    print(f"Segment sweep (dual):   {dual_segments}")

    dl_train, dl_val, nxvars, nyvars, ntrain, nval = make_pb029_dataloaders(
        filepath=data_path,
        train_size=args.train_size,
        val_size=args.val_size,
        requested_batch_size=args.batch_size,
    )
    seg_width = nxvars  # Requested for the single-stage setup.
    print(f"Nxvars={nxvars}, Nyvars={nyvars}, seg_width(single)={seg_width}, ntrain={ntrain}, nval={nval}")

    records: List[Dict[str, object]] = []
    failures: List[str] = []
    family_sweeps = [(FAMILY_SINGLE, segmented_segments), (FAMILY_DUAL, dual_segments)]

    for family, nseg_list in family_sweeps:
        family_methods = methods_by_family[family]
        print(f"\n=== Benchmark family={family} ===")
        for nseg in nseg_list:
            print(f"\nBenchmarking family={family}, num_segments={nseg}")
            for repeat in range(args.repeats):
                family_seed_offset = 0 if family == FAMILY_SINGLE else 100_000
                run_seed = int(args.seed + family_seed_offset + 1000 * repeat + 17 * nseg)

                for spec in family_methods:
                    print(f"  -> {spec.label:32s} repeat={repeat}")
                    timed_this_run = 0
                    run_rows: List[Dict[str, object]] = []
                    final_exc: Optional[Exception] = None

                    for attempt in range(args.max_retries + 1):
                        torch.manual_seed(run_seed)
                        np.random.seed(run_seed % (2**32 - 1))
                        if device.type == "cuda":
                            torch.cuda.manual_seed_all(run_seed)

                        optimizer = build_optimizer(
                            method_kind=spec.method_kind,
                            block_size=spec.block_size,
                            num_segments=int(nseg),
                            nx=nxvars,
                            ny=nyvars,
                            seg_width=seg_width,
                            model_scale=args.model_scale,
                            train_loader=dl_train,
                            val_loader=dl_val,
                            device=device,
                        )

                        attempt_rows: List[Dict[str, object]] = []
                        timed_this_run = 0
                        try:
                            for _ in range(max(0, args.warmup_steps)):
                                optimizer.step()
                                if optimizer.state.get("halt", False):
                                    break

                            for _ in range(max(1, args.timed_steps)):
                                sync_if_needed(device)
                                t0 = time.perf_counter()
                                loss, loss_val = optimizer.step()
                                sync_if_needed(device)
                                dt_ms = (time.perf_counter() - t0) * 1000.0
                                timed_this_run += 1

                                attempt_rows.append(
                                    {
                                        "family": family,
                                        "num_segments": int(nseg),
                                        "repeat": int(repeat),
                                        "method": spec.label,
                                        "method_kind": spec.method_kind,
                                        "block_size": -1 if spec.block_size is None else int(spec.block_size),
                                        "time_ms": float(dt_ms),
                                        "loss": float(loss),
                                        "loss_val": float(loss_val) if loss_val is not None else np.nan,
                                    }
                                )

                                if optimizer.state.get("halt", False):
                                    break

                            run_rows = attempt_rows
                            final_exc = None
                            break
                        except Exception as exc:
                            final_exc = exc
                            timed_this_run = 0
                            run_rows = []
                            if attempt < args.max_retries:
                                print(
                                    f"     retrying ({attempt + 1}/{args.max_retries}) after "
                                    f"{exc.__class__.__name__}: {exc}"
                                )
                        finally:
                            del optimizer
                            if device.type == "cuda":
                                torch.cuda.empty_cache()

                    if final_exc is not None or timed_this_run == 0:
                        msg = (
                            f"family={family}, segments={nseg}, repeat={repeat}, method={spec.label}: "
                            f"{type(final_exc).__name__ if final_exc else 'RuntimeError'}: "
                            f"{final_exc if final_exc else 'no timed steps collected'}"
                        )
                        failures.append(msg)
                        print(f"     failed: {msg}")
                        print(f"  {spec.label:32s} repeat={repeat}: no timed steps collected")
                    else:
                        records.extend(run_rows)
                        mean_ms = float(np.mean([float(r["time_ms"]) for r in run_rows]))
                        print(f"  {spec.label:32s} repeat={repeat}: {mean_ms:8.2f} ms/step")

    if failures:
        print("\nSome runs failed and were skipped:")
        for item in failures:
            print(f"  - {item}")

    if not records:
        raise RuntimeError("No successful benchmark runs were collected.")

    summary = summarize_records(records)
    speedups = compute_speedup_table(summary)

    summary_csv = output_path.with_suffix(".csv")
    raw_csv = output_path.with_name(output_path.stem + "_raw.csv")

    write_csv(
        summary_csv,
        summary,
        fieldnames=["family", "num_segments", "method", "mean_ms", "std_ms", "median_ms", "min_ms", "max_ms", "n_samples"],
    )
    write_csv(
        raw_csv,
        records,
        fieldnames=["family", "num_segments", "repeat", "method", "method_kind", "block_size", "time_ms", "loss", "loss_val"],
    )

    subtitle = (
        f"{PB029_FORMULA} | Device={device} | single_segments={segmented_segments} | dual_segments={dual_segments} | "
        f"train={ntrain}, val={nval} | repeats={args.repeats}, timed_steps={args.timed_steps}"
    )
    plot_results(
        summary=summary,
        speedups=speedups,
        output_path=output_path,
        title_suffix=subtitle,
        dpi=args.dpi,
    )

    print("\nSummary (mean ms/step):")
    for row in summary:
        print(
            f"  family={row['family']:<6} | segments={row['num_segments']:>3} | "
            f"{row['method']:<36} {row['mean_ms']:9.2f} ms"
        )

    print(f"\nFigure saved:  {output_path}")
    print(f"Summary CSV:   {summary_csv}")
    print(f"Raw CSV:       {raw_csv}")


if __name__ == "__main__":
    main()
