# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
PINN Laplacian timing: analytic (cached) versus autograd, scaling with input
dimension Nx.

Physics-informed networks re-evaluate input-space derivatives (gradients,
Hessians, the Laplacian) at collocation points on every training step.  The
segmented models compute the Laplacian from a derivative-enabled cache (built
once per collocation batch) via a closed-form trace,
``grad_grad_trace_from_cache``, that never forms the dense Nx x Nx Hessian.
Reverse-mode autograd instead needs one backward pass per input dimension:
O(Nx) passes versus O(1).  This script sweeps Nx and shows the analytic
advantage growing with dimension.

The reported cost is the *marginal* Laplacian --- the extra work to obtain the
Laplacian once the forward pass is done (the operative quantity in a PINN
residual, which needs f anyway) --- measured as (full autograd Laplacian minus
forward) against the analytic cached trace.

Outputs (written next to this script):
  - pinn_laplacian_scaling.pdf / .png : two-panel figure (times; speedup)
  - pinn_laplacian_scaling.csv        : raw timing data

Reproduces Fig.~\\ref{fig:pinn_laplacian_scaling} of NestyNet Paper I.  The
two-layer curve relies on the composite ``grad_grad_trace_from_cache`` route
in ``nestynet/adaptors/stacking_adaptors.py``.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

MPL_CACHE = Path(__file__).resolve().parent / ".mpl-cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import nestynet  # noqa: E402
from nestynet.default_setup import initialize_environment  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PINN Laplacian analytic-vs-autograd scaling with Nx.")
    p.add_argument("--nx", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64], help="Input dimensions to sweep.")
    p.add_argument("--batch", type=int, default=4000, help="Full-batch collocation count.")
    p.add_argument("--segments", type=int, default=32, help="Segments (one-layer model).")
    p.add_argument("--dual-segments", type=int, default=20, help="Segments per stage (two-layer model).")
    p.add_argument("--nmid", type=int, default=8, help="Intermediate width of the two-layer model.")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--num-threads", type=int, default=1)
    p.add_argument("--output", type=str, default=str(Path(__file__).with_name("pinn_laplacian_scaling.pdf")))
    p.add_argument("--dpi", type=int, default=180)
    return p.parse_args()


def med_ms(fn, warmup: int, repeats: int, target_ms: float = 5.0) -> float:
    """Median ms/call, auto-batching fast ops so each sample clears the timer floor."""
    for _ in range(3):
        fn()
    t0 = time.perf_counter(); fn(); single = max((time.perf_counter() - t0) * 1e3, 1e-3)
    k = max(1, int(target_ms / single))
    for _ in range(warmup):
        for _ in range(k):
            fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        ts.append((time.perf_counter() - t0) * 1e3 / k)
    return statistics.median(ts)


def relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.reshape(-1), b.reshape(-1)
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30)


def laplacian_from_cache(ana, cache):
    """Cached Laplacian trace, with graceful fallbacks."""
    for obj in (ana, getattr(ana, "base_model", None)):
        fn = getattr(obj, "grad_grad_trace_from_cache", None)
        if callable(fn):
            return fn(cache)
    return ana.grad_grad(cache).diagonal(dim1=-2, dim2=-1).sum(dim=-1)


def autograd_laplacian(model, xg, nx):
    f = model(xg)
    g = torch.autograd.grad(f.sum(), xg, create_graph=True)[0]
    lap = xg.new_zeros(xg.shape[0])
    for i in range(nx):
        gi = torch.autograd.grad(g[:, i].sum(), xg, retain_graph=True)[0]
        lap = lap + gi[:, i]
    return lap


def measure(ana, model, x, nx, warmup, repeats):
    xg = x.detach().clone().requires_grad_(True)
    cache = ana.build_cache((x, torch.zeros(x.shape[0], 1)))
    an = med_ms(lambda: laplacian_from_cache(ana, cache), warmup, repeats)
    full = med_ms(lambda: autograd_laplacian(model, xg, nx), warmup, repeats)
    fwd = med_ms(lambda: model(xg), warmup, repeats)
    ag = max(full - fwd, 1e-9)
    err = relerr(laplacian_from_cache(ana, cache).squeeze(), autograd_laplacian(model, xg, nx))
    return an, ag, err


def run(args) -> list:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.num_threads)
    dev = torch.device("cpu")
    rows = []
    print(f"CPU {args.num_threads}-thread float64  B={args.batch}   marginal Laplacian, analytic(cached) vs autograd")
    print(f"{'Nx':>3} | {'1L an':>8} {'1L ag':>8} {'1L sp':>6} | {'2L an':>8} {'2L ag':>8} {'2L sp':>6}")
    for nx in args.nx:
        x = 0.5 * torch.randn(args.batch, nx)
        initialize_environment(0)
        ms = nestynet.nets.NestyNet_Model("G_Model", 1, nx, args.segments, 0.1, torch.float64, dev, seg_width=1)
        s_an, s_ag, s_err = measure(nestynet.adaptors.SegmentedAdaptor(ms), ms, x, nx, args.warmup, args.repeats)
        initialize_environment(0)
        s0 = nestynet.nets.NestyNet_Model("G_Model", args.nmid, nx, args.dual_segments, 0.1, torch.float64, dev, seg_width=1)
        s1 = nestynet.nets.NestyNet_Model("G_Model", 1, args.nmid, args.dual_segments, 0.1, torch.float64, dev, seg_width=1)
        md = torch.nn.Sequential(s0, s1)
        an_d = nestynet.adaptors.DualSegmentedAdaptor(
            nestynet.adaptors.SegmentedAdaptor(s0), nestynet.adaptors.SegmentedAdaptor(s1))
        d_an, d_ag, d_err = measure(an_d, md, x, nx, args.warmup, args.repeats)
        rows.append(dict(Nx=nx, s_an=s_an, s_ag=s_ag, s_sp=s_ag / s_an, s_err=s_err,
                         d_an=d_an, d_ag=d_ag, d_sp=d_ag / d_an, d_err=d_err))
        print(f"{nx:>3} | {s_an:>8.3f} {s_ag:>8.2f} {s_ag/s_an:>5.0f}x | {d_an:>8.3f} {d_ag:>8.2f} {d_ag/d_an:>5.0f}x")
    return rows


def plot(rows, output: Path, dpi: int) -> None:
    nx = np.array([r["Nx"] for r in rows], float)
    C = {"s_an": "#136F63", "s_ag": "#C74B36", "d_an": "#2E86AB", "d_ag": "#E07A2F"}
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"axes.facecolor": "#FFFFFF", "figure.facecolor": "#FFFFFF",
                         "axes.edgecolor": "#333333", "font.size": 11})
    fig = plt.figure(figsize=(7.0, 7.4))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.28)
    ax0, ax1 = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    for key, lbl, mk, ls in [("s_ag", "Autograd (1-layer)", "o", "-"),
                             ("s_an", "Analytic (1-layer)", "o", "-"),
                             ("d_ag", "Autograd (2-layer)", "s", "--"),
                             ("d_an", "Analytic (2-layer)", "s", "--")]:
        ax0.plot(nx, [r[key] for r in rows], marker=mk, ms=6, lw=2.1, ls=ls, color=C[key], label=lbl)
    ax0.plot(nx, rows[0]["s_ag"] * nx / nx[0], ls=":", lw=1.2, color="#888888",
             label=r"$\propto N_x$ (one backward/dim)")
    ax0.set_xscale("log", base=2); ax0.set_yscale("log")
    ax0.set_xticks(nx); ax0.set_xticklabels([int(v) for v in nx])
    ax0.set_ylabel("Marginal Laplacian time (ms)")
    ax0.set_title("Cost of one Laplacian, given the forward pass")
    ax0.legend(frameon=True, framealpha=0.95, fontsize=9, ncol=2)
    ax0.grid(True, which="both", alpha=0.25)
    ax1.plot(nx, [r["s_sp"] for r in rows], marker="o", ms=6, lw=2.3, ls="-", color=C["s_an"], label="1-layer")
    ax1.plot(nx, [r["d_sp"] for r in rows], marker="s", ms=6, lw=2.3, ls="--", color=C["d_an"], label="2-layer (dual)")
    for r in rows:
        ax1.text(r["Nx"], r["s_sp"] * 1.14, f"{r['s_sp']:.0f}x", ha="center", va="bottom", fontsize=8, color=C["s_an"])
        ax1.text(r["Nx"], r["d_sp"] * 0.74, f"{r['d_sp']:.0f}x", ha="center", va="top", fontsize=8, color=C["d_an"])
    ax1.set_xscale("log", base=2); ax1.set_yscale("log")
    ax1.set_xticks(nx); ax1.set_xticklabels([int(v) for v in nx])
    ax1.set_yticks([10, 30, 100, 300]); ax1.set_yticklabels(["10", "30", "100", "300"])
    ax1.set_ylim(8, 900)
    ax1.set_xlabel(r"Input dimension $N_x$")
    ax1.set_ylabel(r"Speedup (autograd $/$ analytic)")
    ax1.set_title("Analytic advantage grows with PDE dimension")
    ax1.legend(frameon=True, framealpha=0.95, fontsize=9, loc="upper left")
    ax1.grid(True, which="both", alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(output.with_suffix("." + ext), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = run(args)
    out = Path(args.output)
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    plot(rows, out, args.dpi)
    print(f"\nFigure saved: {out}")
    print(f"Data saved:   {csv_path}")


if __name__ == "__main__":
    main()
