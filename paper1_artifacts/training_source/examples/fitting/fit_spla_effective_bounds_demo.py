# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from nestynet.optimizer.predictive_lm.spla import _WoodburyPrecond


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def kappa_from_eta(eta: float) -> float:
    return float("inf") if eta >= 1.0 else (1.0 + max(0.0, eta)) / (1.0 - max(0.0, eta))


@dataclass
class Result:
    name: str
    ms: float
    its: int | str
    relres2: float
    eta_eff: float | None
    kappa_bound: float | None
    step_err: float


def pcg(A_mv, b, M_inv, *, rtol: float, maxit: int) -> tuple[torch.Tensor, int, float, float]:
    t0 = time.perf_counter()
    x = torch.zeros_like(b)
    r = b.clone()
    z = M_inv(r)
    p = z.clone()
    rz = torch.dot(r, z).clamp_min(torch.finfo(b.dtype).tiny)
    bnorm = torch.linalg.vector_norm(b).clamp_min(torch.finfo(b.dtype).tiny)
    rel = float(torch.linalg.vector_norm(r) / bnorm)
    it = 0
    for it in range(1, int(maxit) + 1):
        Ap = A_mv(p)
        alpha = rz / torch.dot(p, Ap).clamp_min(torch.finfo(b.dtype).tiny)
        x = x + alpha * p
        r = r - alpha * Ap
        rel = float(torch.linalg.vector_norm(r) / bnorm)
        if rel <= rtol:
            break
        z = M_inv(r)
        rz_new = torch.dot(r, z).clamp_min(torch.finfo(b.dtype).tiny)
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x, int(it), rel, 1e3 * (time.perf_counter() - t0)


def minv_certificate(A_mv, b, M_inv) -> tuple[float, float]:
    x = M_inv(b)
    r = b - A_mv(x)
    Mr = M_inv(r)
    denom = torch.dot(b, x).clamp_min(torch.finfo(b.dtype).tiny)
    eta = float(torch.sqrt(torch.dot(r, Mr).clamp_min(0.0) / denom))
    return eta, kappa_from_eta(eta)


def main() -> None:
    dtype = torch.float64
    device = torch.device(os.environ.get("SPLA_DEMO_DEVICE", "cpu"))
    threads = env_int("SPLA_DEMO_THREADS", 0)
    if threads > 0:
        torch.set_num_threads(threads)

    n = env_int("SPLA_DEMO_N", 1800)
    r_hi = env_int("SPLA_DEMO_R_HIGH", 28)
    r_tail = env_int("SPLA_DEMO_R_TAIL", 12)
    seed = env_int("SPLA_DEMO_SEED", 7)
    direct_max = env_int("SPLA_DEMO_DIRECT_MAX", 2200)
    rtol = env_float("SPLA_DEMO_RTOL", 1e-8)
    maxit = env_int("SPLA_DEMO_MAXIT", 300)
    tail_max = env_float("SPLA_DEMO_TAIL_MAX", 0.055)
    tail_min = env_float("SPLA_DEMO_TAIL_MIN", 0.015)
    hi_min = env_float("SPLA_DEMO_HIGH_MIN", 4.0)
    hi_max = env_float("SPLA_DEMO_HIGH_MAX", 2.0e4)

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    d = torch.exp(torch.linspace(-2.0, 2.0, n, device=device, dtype=dtype))
    dinv = 1.0 / d
    q, _ = torch.linalg.qr(torch.randn(n, r_hi + r_tail, generator=g, device=device, dtype=dtype), mode="reduced")
    q_hi = q[:, :r_hi]
    q_tail = q[:, r_hi:]
    delta_hi = torch.logspace(torch.log10(torch.tensor(hi_min, dtype=dtype)), torch.log10(torch.tensor(hi_max, dtype=dtype)), r_hi, device=device, dtype=dtype)
    delta_tail = torch.linspace(tail_min, tail_max, r_tail, device=device, dtype=dtype)
    sqrt_d = torch.sqrt(d).view(-1, 1)
    U_hi = sqrt_d * q_hi * torch.sqrt(delta_hi).view(1, -1)
    U_tail = sqrt_d * q_tail * torch.sqrt(delta_tail).view(1, -1)
    U_all = torch.cat([U_hi, U_tail], dim=1).contiguous()

    def A_mv(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            return d * x + U_all @ (U_all.T @ x)
        return d.view(-1, 1) * x + U_all @ (U_all.T @ x)

    def B_inv(x: torch.Tensor) -> torch.Tensor:
        return dinv.view(-1, 1) * x if x.dim() == 2 else dinv * x

    G = torch.eye(r_hi, device=device, dtype=dtype) + U_hi.T @ B_inv(U_hi)
    L = torch.linalg.cholesky(0.5 * (G + G.T))
    Mwood = _WoodburyPrecond(dinv, U_hi, L)

    x_true = torch.randn(n, generator=g, device=device, dtype=dtype)
    b = A_mv(x_true)
    ref_norm = torch.linalg.vector_norm(x_true).clamp_min(torch.finfo(dtype).tiny)

    eta_base_exact = float(delta_hi.max())
    eta_wood_exact = float(delta_tail.max())
    print("SPLA effective-bound demo: A = B + U_high U_high^T + U_tail U_tail^T")
    print(f"n={n}  r_high={r_hi}  r_tail={r_tail}  dtype={dtype}  device={device}")
    print(f"spectral η before Woodbury ≈ {eta_base_exact:.3g}  |  after high-mode Woodbury ≈ {eta_wood_exact:.3g}  |  κ_bound≈{kappa_from_eta(eta_wood_exact):.3g}")

    rows: list[Result] = []

    eta_base, kap_base = minv_certificate(A_mv, b, B_inv)
    x_b, it_b, rel_b, ms_b = pcg(A_mv, b, B_inv, rtol=rtol, maxit=maxit)
    rows.append(Result("Jacobi/base PCG", ms_b, it_b, rel_b, eta_base, kap_base, float(torch.linalg.vector_norm(x_b - x_true) / ref_norm)))

    t0 = time.perf_counter()
    x_pred = Mwood(b)
    ms_pred = 1e3 * (time.perf_counter() - t0)
    rel_pred = float(torch.linalg.vector_norm(b - A_mv(x_pred)) / torch.linalg.vector_norm(b).clamp_min(torch.finfo(dtype).tiny))
    eta_pred, kap_pred = minv_certificate(A_mv, b, Mwood)
    rows.append(Result("Woodbury one-shot", ms_pred, 0, rel_pred, eta_pred, kap_pred, float(torch.linalg.vector_norm(x_pred - x_true) / ref_norm)))

    x_w, it_w, rel_w, ms_w = pcg(A_mv, b, Mwood, rtol=rtol, maxit=maxit)
    rows.append(Result("Woodbury PCG", ms_w, it_w, rel_w, eta_pred, kap_pred, float(torch.linalg.vector_norm(x_w - x_true) / ref_norm)))

    if n <= direct_max:
        t0 = time.perf_counter()
        A_dense = torch.diag(d) + U_all @ U_all.T
        x_dir = torch.linalg.solve(A_dense, b)
        ms_d = 1e3 * (time.perf_counter() - t0)
        rel_d = float(torch.linalg.vector_norm(b - A_mv(x_dir)) / torch.linalg.vector_norm(b).clamp_min(torch.finfo(dtype).tiny))
        rows.append(Result("Dense direct solve", ms_d, "-", rel_d, None, None, float(torch.linalg.vector_norm(x_dir - x_true) / ref_norm)))
    else:
        print(f"dense direct solve skipped because n>{direct_max}; set SPLA_DEMO_DIRECT_MAX to include it")

    print()
    print(f"{'method':<22} {'ms':>10} {'its':>6} {'relres2':>11} {'η_eff':>11} {'κ_bound':>11} {'step_err':>11}")
    print("-" * 88)
    for r in rows:
        eta = "-" if r.eta_eff is None else f"{r.eta_eff:.3e}"
        kap = "-" if r.kappa_bound is None else f"{r.kappa_bound:.3g}"
        print(f"{r.name:<22} {r.ms:10.2f} {str(r.its):>6} {r.relres2:11.3e} {eta:>11} {kap:>11} {r.step_err:11.3e}")

    print("\nThe one-shot row is the paper theorem in miniature: after the high modes are folded into M, η_eff is about the uncaptured tail, so the bound predicts a tame PCG spectrum.")


if __name__ == "__main__":
    main()
