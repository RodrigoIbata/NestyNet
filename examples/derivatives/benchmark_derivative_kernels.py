# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Isolated derivative-kernel timings: analytic (segmented) versus autograd, on
the two fitted models of the speed figure --- one-layer 48 segments (P=720)
and two-layer dual 24 segments (P=1440), on AI Feynman pb029 (Nx=3).

Table A --- Gauss-Newton (parameter-space) kernels, the matrix-free building
blocks of the LM/matfree solver:
    J.v     (jvp)    residual-space
    J^T.w   (vjp)    parameter-space
    J^T J.v (GN matvec = vjp o jvp)
Analytic (SegmentedAdaptor / DualSegmentedAdaptor) vs autograd
(VectorizedAutogradAdaptor, eager torch.func).  The adaptors expose parameters
in OSTP order and the autograd path in the model's native TSOP order, so
correctness is checked ORDERING-INVARIANTLY (J.ones is permutation-invariant;
parameter-space outputs are compared as sorted multisets).

Table B --- input-space (PINN) Laplacian, with NestyNet caching:
    marginal : grad_grad_trace_from_cache given a prebuilt cache
    per-step : build_cache + trace, from scratch
against the standard PINN autograd Laplacian (nested torch.autograd.grad,
one backward pass per input dimension).

Reproduces Table~\\ref{tab:pinn_laplacian} of NestyNet Paper I (and the
matrix-free kernel discussion).  Single CPU thread, double precision,
full-batch.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet  # noqa: E402
from nestynet.default_setup import initialize_environment  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analytic-vs-autograd derivative-kernel timings on pb029.")
    default_data = os.path.join(os.path.dirname(__file__), "../../data/pb029_I_30_3_data.csv")
    p.add_argument("--filepath", type=str, default=default_data, help="pb029 CSV path.")
    p.add_argument("--batch", type=int, default=2000)
    p.add_argument("--segments", type=int, default=48, help="Segments (one-layer model).")
    p.add_argument("--dual-segments", type=int, default=24, help="Segments per stage (two-layer model).")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--num-threads", type=int, default=1)
    return p.parse_args()


def med_ms(fn, warmup: int, repeats: int, target_ms: float = 5.0) -> float:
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


def resolve_data(fp: str) -> str:
    here = os.path.dirname(__file__)
    for c in (fp, os.path.join(here, fp),
              os.path.join(here, "../../data", os.path.basename(fp)),
              os.path.join(here, "../fitting/data", os.path.basename(fp))):
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"pb029 CSV not found (looked near {fp}).")


def load_x_y(fp, batch, dev):
    x_np, y_np, nx = nestynet.dataloader.get_csv_data_as_pandas(resolve_data(fp))
    x_np = np.asarray(getattr(x_np, "values", x_np), dtype=np.float64)
    y_np = np.asarray(getattr(y_np, "values", y_np), dtype=np.float64)
    x = torch.as_tensor(x_np[:batch], dtype=torch.float64, device=dev)
    y = torch.as_tensor(y_np[:batch], dtype=torch.float64, device=dev).reshape(batch, -1)
    return x, y, int(nx)


def build_models(nx, args, dev):
    initialize_environment(0)
    m = nestynet.nets.NestyNet_Model("G_Model", 1, nx, args.segments, 0.1, torch.float64, dev, seg_width=nx)
    single = ("one-layer", nestynet.adaptors.SegmentedAdaptor(m),
              nestynet.adaptors.VectorizedAutogradAdaptor(m), m)
    initialize_environment(0)
    nmid = nx + 2
    s0 = nestynet.nets.NestyNet_Model("G_Model", nmid, nx, args.dual_segments, 0.1, torch.float64, dev, seg_width=1)
    s1 = nestynet.nets.NestyNet_Model("G_Model", 1, nmid, args.dual_segments, 0.1, torch.float64, dev)
    md = torch.nn.Sequential(s0, s1)
    dual = ("two-layer", nestynet.adaptors.DualSegmentedAdaptor(
        nestynet.adaptors.SegmentedAdaptor(s0), nestynet.adaptors.SegmentedAdaptor(s1)),
        nestynet.adaptors.VectorizedAutogradAdaptor(md), md)
    return [single, dual]


def table_a_gauss_newton(models, x, y, args):
    print("\n== Table A: Gauss-Newton kernels (parameter-space)  [times ms; speedup = autograd/analytic] ==")
    print(f"{'model':>10} {'P':>5} {'op':>7} | {'analytic':>9} {'autograd':>9} {'speedup':>8}  relerr")
    for name, ana, auto, _ in models:
        P = ana.num_parameters()
        ca, cg = ana.build_cache((x, y)), auto.build_cache((x, y))
        ones, w = torch.ones(P), torch.randn(x.shape[0], 1)

        def cmp_direct(a, b):
            return relerr(a, b)

        def cmp_sorted(a, b):
            return relerr(torch.sort(a.reshape(-1)).values, torch.sort(b.reshape(-1)).values)

        ops = {
            "J.v":   (lambda: ana.jvp(ca, ones), lambda: auto.jvp(cg, ones), cmp_direct),
            "JT.w":  (lambda: ana.vjp(ca, w), lambda: auto.vjp(cg, w), cmp_sorted),
            "JTJ.v": (lambda: ana.vjp(ca, ana.jvp(ca, ones)),
                      lambda: auto.vjp(cg, auto.jvp(cg, ones)), cmp_sorted),
        }
        for op, (fa, fg, cmp) in ops.items():
            err = cmp(fa(), fg())
            ta = med_ms(fa, args.warmup, args.repeats)
            tg = med_ms(fg, args.warmup, args.repeats)
            print(f"{name:>10} {P:>5} {op:>7} | {ta:>9.3f} {tg:>9.3f} {tg/ta:>7.1f}x  {err:.1e}")


def laplacian_from_cache(ana, cache):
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


def table_b_pinn_laplacian(models, x, nx, args):
    print("\n== Table B: PINN Laplacian (input-space), analytic cached vs autograd ==")
    print(f"{'model':>10} | {'marginal':>9} {'per-step':>9} {'autograd':>9} | "
          f"{'sp(marg)':>8} {'sp(step)':>8}  relerr")
    y0 = torch.zeros(x.shape[0], 1)
    for name, ana, _, model in models:
        xg = x.detach().clone().requires_grad_(True)
        cache = ana.build_cache((x, y0))
        t_marg = med_ms(lambda: laplacian_from_cache(ana, cache), args.warmup, args.repeats)
        t_step = med_ms(lambda: laplacian_from_cache(ana, ana.build_cache((x, y0))), args.warmup, args.repeats)
        t_full = med_ms(lambda: autograd_laplacian(model, xg, nx), args.warmup, args.repeats)
        t_fwd = med_ms(lambda: model(xg), args.warmup, args.repeats)
        t_step_ag = t_full
        t_marg_ag = max(t_full - t_fwd, 1e-9)
        err = relerr(laplacian_from_cache(ana, cache).squeeze(), autograd_laplacian(model, xg, nx))
        print(f"{name:>10} | {t_marg:>9.3f} {t_step:>9.3f} {t_step_ag:>9.3f} | "
              f"{t_marg_ag/t_marg:>7.1f}x {t_step_ag/t_step:>7.1f}x  {err:.1e}")


def main() -> None:
    torch.set_default_dtype(torch.float64)
    args = parse_args()
    torch.set_num_threads(args.num_threads)
    dev = torch.device("cpu")
    x, y, nx = load_x_y(args.filepath, args.batch, dev)
    print(f"CPU {args.num_threads}-thread float64  B={x.shape[0]} Nx={nx}  "
          f"(one-layer {args.segments} seg, two-layer {args.dual_segments} seg/stage)")
    models = build_models(nx, args, dev)
    table_a_gauss_newton(models, x, y, args)
    table_b_pinn_laplacian(models, x, nx, args)


if __name__ == "__main__":
    main()
