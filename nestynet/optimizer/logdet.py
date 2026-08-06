# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from typing import Callable

import torch


def operator_to_dense(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    n: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    eye = torch.eye(int(n), device=device, dtype=dtype)
    cols = [matvec(eye[:, i]).reshape(-1) for i in range(int(n))]
    return torch.stack(cols, dim=1)


def dense_logdet_spd(A: torch.Tensor, *, jitter: float = 0.0) -> torch.Tensor:
    if jitter > 0.0:
        A = A + float(jitter) * torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    evals = torch.linalg.eigvalsh(A)
    eps = torch.finfo(evals.dtype).eps
    return torch.log(evals.clamp_min(eps)).sum()


def _lanczos_tridiag(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    q0: torch.Tensor,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    real_dtype = q0.real.dtype if q0.is_complex() else q0.dtype
    eps = torch.finfo(real_dtype).eps
    q = q0 / q0.norm().clamp_min(eps)
    q_prev = torch.zeros_like(q)
    beta_prev = torch.zeros((), device=q.device, dtype=real_dtype)
    basis = []
    alphas = []
    betas = []

    for _ in range(int(max(1, iters))):
        z = matvec(q)
        if basis:
            z = z - beta_prev * q_prev
        alpha = torch.vdot(q.reshape(-1), z.reshape(-1)).real
        z = z - alpha * q
        for qi in basis:
            z = z - torch.vdot(qi.reshape(-1), z.reshape(-1)) * qi
        beta = z.norm()
        basis.append(q)
        alphas.append(alpha)
        if float(beta.item()) <= eps:
            break
        betas.append(beta)
        q_prev = q
        q = z / beta
        beta_prev = beta

    empty = torch.zeros(0, device=q0.device, dtype=real_dtype)
    return torch.stack(alphas), torch.stack(betas) if betas else empty


def slq_logdet_spd(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    n: int,
    *,
    num_probes: int = 16,
    num_iters: int = 32,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> torch.Tensor:
    n = int(n)
    real_dtype = torch.empty((), dtype=dtype).real.dtype
    if n <= 0:
        return torch.zeros((), device=device, dtype=real_dtype)
    probes = max(1, int(num_probes))
    iters = max(2, min(int(num_iters), n))
    estimates = []
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" and device.index is not None else [], enabled=True):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        for _ in range(probes):
            z = torch.randint(0, 2, (n,), device=device, dtype=torch.int64).to(dtype=dtype)
            z = 2.0 * z - 1.0
            weight = torch.vdot(z, z).real
            alpha, beta = _lanczos_tridiag(matvec, z, iters)
            T = torch.diag(alpha)
            if beta.numel():
                beta = beta[: max(0, int(alpha.numel()) - 1)]
                T = T + torch.diag(beta, diagonal=1) + torch.diag(beta, diagonal=-1)
            evals, evecs = torch.linalg.eigh(T)
            eps = torch.finfo(evals.dtype).eps
            e1 = evecs[0, :].square()
            estimates.append(weight * torch.sum(e1 * torch.log(evals.clamp_min(eps))))
    return torch.stack(estimates).mean()


def logdet_spd_operator(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    n: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
    dense_max: int = 2048,
    num_probes: int = 16,
    num_iters: int = 32,
    seed: int = 0,
) -> tuple[torch.Tensor, str]:
    n = int(n)
    if n <= max(1, int(dense_max)):
        A = operator_to_dense(matvec, n, device=device, dtype=dtype)
        return dense_logdet_spd(A), "dense"
    return (
        slq_logdet_spd(
            matvec,
            n,
            num_probes=num_probes,
            num_iters=num_iters,
            device=device,
            dtype=dtype,
            seed=seed,
        ),
        "slq",
    )
