# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Frozen linear-system sweep for large hard-coordinate Cholesky blocks.

This is a companion lab for ``benchmark_direct_vs_matfree.py``.  It freezes a
real segmented-model LM system, forms a weighted dense residual Jacobian once,
and compares:

* ordinary segment-block Jacobi PCG;
* segment-block Jacobi with one selected hard-coordinate dense Cholesky block;
* hard-coordinate Schur elimination using the production Schur algebra on the
  frozen dense-J oracle matvec;
* a stable non-subtractive residual-dual direct solve, labelled lab-only.

The goal is to test the "put roughly 512--2048 hard parameters into Cholesky"
idea directly while keeping dense-J and residual-dual paths clearly lab-only.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Sequence


def _configure_thread_env_before_import(argv: Sequence[str]) -> tuple[int, int]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--interop-threads", type=int, default=1)
    ns, _unknown = parser.parse_known_args(argv)
    intra = max(1, int(ns.num_threads))
    interop = max(1, int(ns.interop_threads))
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(intra)
    return intra, interop


_PREIMPORT_THREADS = _configure_thread_env_before_import(sys.argv[1:])

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from benchmark_direct_vs_matfree import (  # noqa: E402
    build_optimizer,
    make_pb029_dataloaders,
    resolve_data_path,
)

from nestynet.default_setup import dtype, initialize_environment  # noqa: E402
from nestynet.optimizer.predictive_lm.hard_schur import solve_hard_schur_system  # noqa: E402

DEFAULT_SEGMENTS = [128, 256]
DEFAULT_HARD_BUDGETS = [0, 512, 1024, 1536, 2048]


@dataclass(frozen=True)
class FrozenSystem:
    num_segments: int
    freeze_steps: int
    lambda_value: float
    loss: float
    loss_val: float
    J: torch.Tensor
    residual: torch.Tensor
    rhs: torch.Tensor
    damping_diag: torch.Tensor
    blocks: List[torch.Tensor]
    block_scores: torch.Tensor
    assembly_ms: float
    n_params: int
    n_rows: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen LM hard-coordinate Cholesky sweep for the segmented pb011 benchmark."
    )
    parser.add_argument("--filepath", type=str, default="data/pb011_I_12_11_data.csv")
    parser.add_argument("--num-segments", type=int, nargs="+", default=DEFAULT_SEGMENTS)
    parser.add_argument("--hard-budgets", type=int, nargs="+", default=DEFAULT_HARD_BUDGETS)
    parser.add_argument("--freeze-steps", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--lambda-values",
        type=float,
        nargs="+",
        default=[],
        help=(
            "Optional damping values to sweep on each frozen J. "
            "When omitted, uses the optimizer's current lambda."
        ),
    )
    parser.add_argument(
        "--include-current-lambda",
        action="store_true",
        help="When --lambda-values is set, also include the optimizer's current lambda.",
    )
    parser.add_argument("--seg-width", type=int, default=0)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--maxit", type=int, default=0, help="PCG cap. 0 uses min(4*n, 20000).")
    parser.add_argument("--jvp-chunk", type=int, default=2048, help="Provider dense_jacobian column chunk.")
    parser.add_argument("--jitter", type=float, default=1.0e-10, help="Relative Cholesky jitter.")
    selector_choices = ["trace", "rhs", "hybrid", "random", "leverage", "logdet", "residual"]
    parser.add_argument(
        "--selection",
        choices=selector_choices,
        default="hybrid",
        help="How to score whole segment blocks for the large hard block.",
    )
    parser.add_argument(
        "--selections",
        nargs="+",
        choices=selector_choices,
        default=[],
        help="Run several hard-block selectors in one sweep. Overrides --selection when non-empty.",
    )
    parser.add_argument(
        "--schur-precond",
        choices=["block", "schur_block"],
        default="block",
        help=(
            "Complement preconditioner for Schur PCG. 'block' matches the production route; "
            "'schur_block' is a dense cross-block lab oracle."
        ),
    )
    parser.add_argument(
        "--exact-check-every",
        type=int,
        default=50,
        help="Recompute exact residual every N PCG iterations; 0 only checks at termination.",
    )
    parser.add_argument(
        "--dual-refine-steps",
        type=int,
        default=2,
        help="Dual-system iterative refinement steps for the stable dual solve.",
    )
    parser.add_argument(
        "--include-legacy-dual",
        action="store_true",
        help="Also run the subtractive Woodbury form for comparison.",
    )
    parser.add_argument(
        "--skip-dual",
        action="store_true",
        help="Skip the exact residual-dual Woodbury solve comparator.",
    )
    parser.add_argument(
        "--skip-schur",
        action="store_true",
        help="Skip exact Schur-complement PCG for nonzero hard-coordinate budgets.",
    )
    parser.add_argument(
        "--no-canonical-init",
        dest="canonical_init",
        action="store_false",
        default=True,
        help="Use seeded random initialization instead of canonical initialization.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).with_name("direct_vs_matfree_hard_block_sweep.csv")),
    )
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--interop-threads", type=int, default=1)
    return parser.parse_args()


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)


def _set_torch_threads(intra: int, interop: int) -> None:
    torch.set_num_threads(max(1, int(intra)))
    try:
        torch.set_num_interop_threads(max(1, int(interop)))
    except RuntimeError:
        pass


def _tensor_scalar(value: object, default: float = float("nan")) -> float:
    try:
        if torch.is_tensor(value):
            return float(value.detach().reshape(-1)[0].item())
        return float(value)
    except Exception:
        return float(default)


def _provider_from_optimizer(optimizer) -> object:
    modules = list(getattr(optimizer, "base_residual_modules", None) or getattr(optimizer, "residual_modules", []))
    if len(modules) != 1:
        raise RuntimeError(f"expected one residual module, got {len(modules)}")
    providers = list(getattr(modules[0], "providers", []) or [])
    if len(providers) != 1:
        raise RuntimeError(f"expected one provider, got {len(providers)}")
    return providers[0]


def _provider_dense_jacobian_fast(
    provider: object,
    data: object,
    cache: dict,
    *,
    n_rows: int,
    device: torch.device,
    chunk: int,
) -> torch.Tensor:
    jac = getattr(provider, "jacobian", None)
    if callable(jac):
        try:
            Jraw = jac(cache, out_dim=None)
            J = torch.as_tensor(Jraw, dtype=dtype, device=device)
            if J.dim() == 3:
                J = J.reshape(-1, int(J.shape[-1]))
            elif J.dim() != 2:
                J = J.reshape(int(n_rows), -1)
            if int(J.shape[0]) == int(n_rows):
                return J.contiguous()
        except Exception:
            pass

    dense = getattr(provider, "dense_jacobian", None)
    if not callable(dense):
        raise RuntimeError(f"provider {type(provider).__name__} exposes neither jacobian nor dense_jacobian")
    J = dense(data, dtype=dtype, device=device, chunk=max(1, int(chunk)))
    return torch.as_tensor(J, dtype=dtype, device=device).reshape(int(n_rows), -1).contiguous()


def _weighted_dense_system(
    optimizer,
    *,
    jvp_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
    """Return weighted J, weighted residual, RHS, assembly milliseconds, and row count."""

    modules = list(getattr(optimizer, "base_residual_modules", None) or getattr(optimizer, "residual_modules", []))
    if len(modules) != 1:
        raise RuntimeError(f"expected one residual module, got {len(modules)}")
    rm = modules[0]
    provider = _provider_from_optimizer(optimizer)

    batches = rm.prepared_batches(optimizer.device, force_cache=True)
    nres_total = 0
    raw_parts: list[tuple[torch.Tensor, torch.Tensor]] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for data in batches:
            cache = provider.build_cache(data)
            residual = provider.residuals(cache, data, track_grad=False).reshape(-1).detach()
            J = _provider_dense_jacobian_fast(
                provider,
                data,
                cache,
                n_rows=int(residual.numel()),
                device=optimizer.device,
                chunk=max(1, int(jvp_chunk)),
            ).detach()
            raw_parts.append((J, residual.to(device=optimizer.device, dtype=dtype)))
            nres_total += int(residual.numel())

        if not raw_parts:
            raise RuntimeError("no residual batches were available for frozen-system assembly")

        scale = math.sqrt(float(getattr(rm, "weight", 1.0)) / float(rm._normalization_denominator(nres_total)))
        Jw = torch.cat([J * scale for J, _r in raw_parts], dim=0).contiguous()
        rw = torch.cat([r * scale for _J, r in raw_parts], dim=0).contiguous()
        # Optimizer convention: (J^T J + lambda D) h = -J^T r.
        rhs = -(Jw.T @ rw).contiguous()
    _sync_if_needed(optimizer.device)
    assembly_ms = 1000.0 * (time.perf_counter() - t0)
    return Jw, rw, rhs, assembly_ms, nres_total


def _make_blocks(n_params: int, *, num_segments: int, ny: int = 1) -> list[torch.Tensor]:
    if int(n_params) % max(1, int(num_segments) * int(ny)) != 0:
        raise RuntimeError(
            f"cannot infer uniform segment blocks: n_params={n_params}, num_segments={num_segments}, ny={ny}"
        )
    pseg = int(n_params) // (int(num_segments) * int(ny))
    blocks = []
    for out in range(int(ny)):
        base = out * int(num_segments) * pseg
        for seg in range(int(num_segments)):
            lo = base + seg * pseg
            blocks.append(torch.arange(lo, lo + pseg, dtype=torch.long))
    return blocks


def _block_scores(
    J: torch.Tensor,
    rhs: torch.Tensor,
    blocks: Sequence[torch.Tensor],
    *,
    selection: str,
) -> torch.Tensor:
    scores = []
    rhs_abs = rhs.detach().abs()
    for idx_cpu in blocks:
        idx = idx_cpu.to(device=J.device)
        trace_score = float((J.index_select(1, idx) ** 2).sum().item())
        rhs_score = float((rhs_abs.index_select(0, idx) ** 2).sum().item())
        if selection == "trace":
            score = trace_score
        elif selection == "rhs":
            score = rhs_score
        else:
            score = trace_score * max(rhs_score, 1.0e-300)
        scores.append(score)
    return torch.tensor(scores, dtype=torch.float64)


def _damping_diag_from_state(optimizer, J: torch.Tensor, lam: float) -> torch.Tensor:
    state = getattr(optimizer, "state", {})
    raw = state.get("_diag_Dlm", None)
    if torch.is_tensor(raw) and int(raw.numel()) == int(J.shape[1]):
        return raw.to(device=J.device, dtype=J.dtype).reshape(-1).clamp_min(float(getattr(optimizer, "tiny", 1.0e-30)))
    diag = (J * J).sum(dim=0).real
    med = diag[diag > 0].median() if bool((diag > 0).any().item()) else torch.tensor(1.0, dtype=J.dtype, device=J.device)
    # Marquardt-style fallback used only before the optimizer has populated _diag_Dlm.
    return diag.clamp_min(med).clamp_min(float(getattr(optimizer, "tiny", 1.0e-30)))


def build_frozen_system(
    *,
    num_segments: int,
    freeze_steps: int,
    args: argparse.Namespace,
    nx: int,
    ny: int,
    seg_width: int,
    train_loader,
    val_loader,
    device: torch.device,
) -> FrozenSystem:
    initialize_environment(int(args.seed) + 1009 * int(num_segments) + 97 * int(freeze_steps))
    optimizer = build_optimizer(
        strategy="matfree",
        spla=False,
        canonical_init=bool(args.canonical_init),
        enable_linalg_checks=False,
        spla_generic_ritz_fallback=False,
        spla_recycle_enable=False,
        spla_coarse_rank_cap=0,
        spla_global_candidate_rank_cap=0,
        spla_collision_radius=1.0e-6,
        spla_collision_proposal_enable=True,
        spla_collision_proposal_topk=8,
        spla_collision_proposal_budget=4096,
        spla_collision_proposal_exact_nmax=256,
        spla_collision_proposal_projection_count=4,
        spla_collision_proposal_projection_window=16,
        spla_collision_proposal_radius_guard=0.0,
        spla_no_candidate_cooldown=0,
        spla_exact_block_max_parameters=0,
        spla_exact_block_setup_ms_budget=0.0,
        spla_native_exact_products_enable=True,
        spla_dense_oracle_enable=False,
        spla_unified_controller_enable=True,
        spla_direct_factorization_enable=True,
        spla_direct_nmax=0,
        spla_base_pilot_enable=True,
        spla_base_pilot_iters=5,
        spla_optimistic_enable=True,
        spla_optimistic_proposal_recycle_enable=True,
        spla_optimistic_bootstrap_steps=4,
        spla_optimistic_one_step_enable=True,
        spla_optimistic_race_enable=True,
        spla_optimistic_race_iters=4,
        spla_optimistic_hysteresis=0.20,
        spla_optimistic_on_lease=10,
        spla_optimistic_off_cooldown=5,
        spla_optimistic_off_cooldown_max=20,
        spla_optimistic_cooldown_break_base_iters=128,
        spla_optimistic_watchdog_enable=True,
        spla_optimistic_watchdog_iters=16,
        spla_optimistic_watchdog_slack=1.5,
        spla_optimistic_actual_iter_slack=1.5,
        spla_optimistic_legacy_budget_enable=True,
        spla_optimistic_inexact_forcing_enable=True,
        spla_optimistic_inexact_rtol=1.0,
        spla_optimistic_require_internal_residual=False,
        spla_projected_salvage_enable=True,
        spla_projected_salvage_rank_cap=32,
        spla_projected_salvage_min_rel_decrease=1.0e-6,
        spla_generic_ritz_max_a_apps=0,
        spla_generic_ritz_setup_ms_budget=0.0,
        num_segments=int(num_segments),
        nx=int(nx),
        ny=int(ny),
        seg_width=int(seg_width),
        model_scale=float(args.model_scale),
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )
    for step_idx in range(max(0, int(freeze_steps))):
        loss_step, loss_val_step = optimizer.step()
        print(
            f"    freeze step {step_idx + 1}/{freeze_steps}: "
            f"loss={float(loss_step):.6e}, lambda={float(optimizer.state.get('lam', float('nan'))):.3e}"
        )

    p_vec = optimizer._flat_params().detach()
    loss = _tensor_scalar(optimizer.accum_f_sq(optimizer.residual_modules, p_vec))
    if getattr(optimizer, "residual_modules_val", None) is not None:
        loss_val = _tensor_scalar(optimizer.accum_f_sq(optimizer.residual_modules_val, p_vec))
    else:
        loss_val = float("nan")

    J, residual, rhs, assembly_ms, n_rows = _weighted_dense_system(optimizer, jvp_chunk=int(args.jvp_chunk))
    lam = float(optimizer.state.get("lam", getattr(optimizer, "lam0", 0.0)) or 0.0)
    damping_diag = _damping_diag_from_state(optimizer, J, lam)
    blocks = _make_blocks(int(J.shape[1]), num_segments=int(num_segments), ny=int(ny))
    scores = _block_scores(J, rhs, blocks, selection=str(args.selection))
    return FrozenSystem(
        num_segments=int(num_segments),
        freeze_steps=int(freeze_steps),
        lambda_value=lam,
        loss=loss,
        loss_val=loss_val,
        J=J,
        residual=residual,
        rhs=rhs,
        damping_diag=damping_diag,
        blocks=blocks,
        block_scores=scores,
        assembly_ms=assembly_ms,
        n_params=int(J.shape[1]),
        n_rows=int(n_rows),
    )


def _factor_spd(H: torch.Tensor, *, rel_jitter: float) -> tuple[torch.Tensor, float, str]:
    base = float(H.diagonal().real.mean().clamp_min(1.0).item()) if H.numel() else 1.0
    jitter = max(0.0, float(rel_jitter)) * base
    eye = torch.eye(int(H.shape[0]), dtype=H.dtype, device=H.device)
    attempts = [0.0, jitter, 10.0 * jitter, 100.0 * jitter, 1000.0 * jitter]
    last_err = ""
    for add in attempts:
        try:
            L = torch.linalg.cholesky(H + add * eye)
            return L, float(add), "ok"
        except RuntimeError as exc:
            last_err = str(exc).splitlines()[0]
    floor = max(jitter, 1.0e-12 * base, 1.0e-30)
    evals, vecs = torch.linalg.eigh(0.5 * (H + H.T))
    H_floor = (vecs * evals.clamp_min(floor).unsqueeze(0)) @ vecs.T
    L = torch.linalg.cholesky(0.5 * (H_floor + H_floor.T))
    return L, float(floor), f"eig_floor_after:{last_err}"


def _block_score_for_selector(
    system: FrozenSystem,
    block_id: int,
    *,
    selection: str,
    rel_jitter: float,
) -> float:
    idx = system.blocks[int(block_id)].to(device=system.J.device)
    Jq = system.J.index_select(1, idx)
    rhs_q = system.rhs.index_select(0, idx)
    selection = str(selection)
    if selection == "trace":
        return float((Jq * Jq).sum().item())
    if selection == "rhs":
        return float((rhs_q * rhs_q).sum().item())
    if selection == "hybrid":
        trace_score = float((Jq * Jq).sum().item())
        rhs_score = float((rhs_q * rhs_q).sum().item())
        return trace_score * max(rhs_score, 1.0e-300)
    if selection in {"leverage", "logdet"}:
        rdiag = (float(system.lambda_value) * system.damping_diag.index_select(0, idx)).clamp_min(1.0e-300)
        Cq = Jq * torch.rsqrt(rdiag).view(1, -1)
        if selection == "leverage":
            return float((Cq * Cq).sum().item())
        G = Cq.T @ Cq
        eye = torch.eye(int(G.shape[0]), dtype=G.dtype, device=G.device)
        sign, logabsdet = torch.linalg.slogdet(eye + 0.5 * (G + G.T))
        if float(sign.item()) <= 0.0:
            return float("-inf")
        return float(logabsdet.item())
    if selection == "residual":
        H = Jq.T @ Jq
        H.diagonal().add_(float(system.lambda_value) * system.damping_diag.index_select(0, idx))
        H = 0.5 * (H + H.T)
        L, _jitter, _reason = _factor_spd(H, rel_jitter=rel_jitter)
        step_q = torch.cholesky_solve(rhs_q.unsqueeze(1), L).squeeze(1)
        return float(torch.dot(rhs_q, step_q).item())
    raise ValueError(f"unknown hard-block selector {selection!r}")


def _select_hard_indices(
    system: FrozenSystem,
    budget: int,
    *,
    selection: str,
    seed: int,
    rel_jitter: float,
) -> tuple[torch.Tensor, list[int]]:
    if int(budget) <= 0:
        return torch.empty(0, dtype=torch.long, device=system.J.device), []
    selection = str(selection)
    if selection == "random":
        order = list(range(len(system.blocks)))
        rng = random.Random(int(seed))
        rng.shuffle(order)
    else:
        scored = [
            (
                _block_score_for_selector(
                    system,
                    block_id,
                    selection=selection,
                    rel_jitter=rel_jitter,
                ),
                -int(block_id),
                int(block_id),
            )
            for block_id in range(len(system.blocks))
        ]
        scored.sort(reverse=True)
        order = [block_id for _score, _neg_block_id, block_id in scored]
    selected_blocks: list[int] = []
    selected_parts: list[torch.Tensor] = []
    used = 0
    for block_id in order:
        idx_cpu = system.blocks[int(block_id)]
        if used + int(idx_cpu.numel()) > int(budget) and selected_blocks:
            continue
        selected_blocks.append(int(block_id))
        selected_parts.append(idx_cpu)
        used += int(idx_cpu.numel())
        if used >= int(budget):
            break
    if not selected_parts:
        return torch.empty(0, dtype=torch.long, device=system.J.device), []
    idx = torch.cat(selected_parts).to(device=system.J.device)
    idx, _ = torch.sort(idx)
    return idx, selected_blocks


def _make_block_preconditioner(
    system: FrozenSystem,
    *,
    hard_idx: torch.Tensor,
    rel_jitter: float,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], Dict[str, object]]:
    J = system.J
    lam = float(system.lambda_value)
    damp = system.damping_diag
    n = system.n_params
    device = J.device
    hard_mask = torch.zeros(n, dtype=torch.bool, device=device)
    if int(hard_idx.numel()):
        hard_mask.index_fill_(0, hard_idx, True)

    factors: list[tuple[torch.Tensor, torch.Tensor]] = []
    factor_ms = 0.0
    jitter_max = 0.0
    fallback_reasons: list[str] = []
    hard_dim = int(hard_idx.numel())

    def _factor_indices(idx: torch.Tensor) -> None:
        nonlocal factor_ms, jitter_max
        t0 = time.perf_counter()
        Ji = J.index_select(1, idx)
        H = Ji.T @ Ji
        H.diagonal().add_(lam * damp.index_select(0, idx))
        H = 0.5 * (H + H.T)
        L, jitter_used, reason = _factor_spd(H, rel_jitter=rel_jitter)
        _sync_if_needed(device)
        factor_ms += 1000.0 * (time.perf_counter() - t0)
        jitter_max = max(jitter_max, float(jitter_used))
        if reason != "ok":
            fallback_reasons.append(reason)
        factors.append((idx.contiguous(), L))

    if hard_dim:
        _factor_indices(hard_idx)

    for idx_cpu in system.blocks:
        idx = idx_cpu.to(device=device)
        if bool(hard_mask.index_select(0, idx).any().item()):
            continue
        _factor_indices(idx)

    def apply(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            y = torch.zeros_like(x)
            for idx, L in factors:
                rhs = x.index_select(0, idx)
                y.index_copy_(0, idx, torch.cholesky_solve(rhs, L))
            return y
        y = torch.zeros_like(x)
        for idx, L in factors:
            rhs = x.index_select(0, idx).unsqueeze(1)
            yi = torch.cholesky_solve(rhs, L).squeeze(1)
            y.index_copy_(0, idx, yi)
        return y

    info: Dict[str, object] = {
        "factor_ms": factor_ms,
        "factor_count": len(factors),
        "hard_dim": hard_dim,
        "jitter_max": jitter_max,
        "factor_fallback": ";".join(fallback_reasons),
    }
    return apply, info


def _make_matvec(system: FrozenSystem) -> Callable[[torch.Tensor], torch.Tensor]:
    J = system.J
    damp = system.damping_diag
    lam = float(system.lambda_value)

    def matvec(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return J.T @ (J @ x) + (lam * damp).view(-1, 1) * x
        return J.T @ (J @ x) + (lam * damp) * x

    return matvec


def _run_pcg(
    *,
    b: torch.Tensor,
    matvec: Callable[[torch.Tensor], torch.Tensor],
    preconditioner: Callable[[torch.Tensor], torch.Tensor],
    rtol: float,
    atol: float,
    maxit: int,
    sync_device: torch.device,
    residual_denom_norm: float | None = None,
    exact_check_every: int = 50,
) -> dict[str, object]:
    x = torch.zeros_like(b)
    r = b.clone()
    z = preconditioner(r)
    p = z.clone()
    rz_old = torch.dot(r, z)
    b_norm = float(torch.linalg.vector_norm(b).clamp_min(1.0e-300).item())
    denom_norm = float(residual_denom_norm) if residual_denom_norm is not None else b_norm
    denom_norm = max(denom_norm, 1.0e-300)
    tol = max(float(atol), float(rtol) * denom_norm)
    res_norm = float(torch.linalg.vector_norm(r).item())
    matvecs = 0
    converged = res_norm <= tol
    t0 = time.perf_counter()
    first_hit_iteration = 0 if converged else -1
    first_hit_ms = 0.0 if converged else float("nan")
    eps = torch.finfo(b.dtype).eps
    it_done = 0
    tiny_tensor = torch.tensor(1.0e-300, dtype=b.dtype, device=b.device)
    for it in range(max(0, int(maxit))):
        if converged:
            break
        Ap = matvec(p)
        matvecs += 1
        denom = torch.dot(p, Ap)
        if (not torch.isfinite(denom)) or float(denom.item()) <= max(float(eps) * float(torch.dot(p, p).abs().item()), 1.0e-300):
            z = preconditioner(r)
            p = z.clone()
            rz_old = torch.dot(r, z)
            Ap = matvec(p)
            matvecs += 1
            denom = torch.dot(p, Ap).clamp_min(tiny_tensor)
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        res_norm = float(torch.linalg.vector_norm(r).item())
        it_done = it + 1
        if res_norm <= tol:
            if int(exact_check_every) <= 0 or (it_done % int(exact_check_every) == 0):
                exact_now = b - matvec(x)
                matvecs += 1
                res_norm = float(torch.linalg.vector_norm(exact_now).item())
                r = exact_now
            if res_norm <= tol:
                converged = True
                first_hit_iteration = int(it_done)
                first_hit_ms = 1000.0 * (time.perf_counter() - t0)
                break
        z = preconditioner(r)
        rz_new = torch.dot(r, z)
        beta = rz_new / rz_old.clamp_min(tiny_tensor)
        p = z + beta * p
        rz_old = rz_new
        if int(exact_check_every) > 0 and it_done > 0 and (it_done % int(exact_check_every) == 0):
            exact_now = b - matvec(x)
            matvecs += 1
            r = exact_now
            res_norm = float(torch.linalg.vector_norm(r).item())
            if res_norm <= tol:
                converged = True
                first_hit_iteration = int(it_done)
                first_hit_ms = 1000.0 * (time.perf_counter() - t0)
                break
            z = preconditioner(r)
            p = z.clone()
            rz_old = torch.dot(r, z)
    _sync_if_needed(sync_device)
    solve_ms = 1000.0 * (time.perf_counter() - t0)
    exact_res = b - matvec(x)
    exact_relres = float(torch.linalg.vector_norm(exact_res).item() / denom_norm)
    if first_hit_iteration < 0 and exact_relres <= max(float(atol) / denom_norm, float(rtol)):
        first_hit_iteration = int(it_done)
        first_hit_ms = float(solve_ms)
    return {
        "solution": x,
        "solve_ms": solve_ms,
        "iterations": int(it_done),
        "matvecs": int(matvecs),
        "relres": exact_relres,
        "converged": bool(exact_relres <= max(float(atol) / denom_norm, float(rtol))),
        "first_hit_iteration": "" if first_hit_iteration < 0 else int(first_hit_iteration),
        "first_hit_ms": "" if first_hit_iteration < 0 else float(first_hit_ms),
        "residual_denom_norm": denom_norm,
    }


def _pcg_solve(
    system: FrozenSystem,
    *,
    preconditioner: Callable[[torch.Tensor], torch.Tensor],
    rtol: float,
    atol: float,
    maxit: int,
    exact_check_every: int = 50,
) -> dict[str, object]:
    return _run_pcg(
        b=system.rhs,
        matvec=_make_matvec(system),
        preconditioner=preconditioner,
        rtol=rtol,
        atol=atol,
        maxit=maxit,
        sync_device=system.J.device,
        residual_denom_norm=float(torch.linalg.vector_norm(system.rhs).clamp_min(1.0e-300).item()),
        exact_check_every=int(exact_check_every),
    )


def _selection_seed(system: FrozenSystem, *, selection: str, args: argparse.Namespace) -> int:
    lam_tag = int(round(-math.log10(max(float(system.lambda_value), 1.0e-300)) * 1000.0))
    return (
        int(args.seed)
        + 1000003 * int(system.num_segments)
        + 9176 * int(system.freeze_steps)
        + 37 * lam_tag
        + sum(ord(ch) for ch in str(selection))
    )


def run_pcg_method(
    system: FrozenSystem,
    *,
    budget: int,
    selection: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    hard_idx, hard_blocks = _select_hard_indices(
        system,
        int(budget),
        selection=str(selection),
        seed=_selection_seed(system, selection=str(selection), args=args),
        rel_jitter=float(args.jitter),
    )
    precond, pinfo = _make_block_preconditioner(system, hard_idx=hard_idx, rel_jitter=float(args.jitter))
    maxit = int(args.maxit) if int(args.maxit) > 0 else min(4 * int(system.n_params), 20000)
    result = _pcg_solve(
        system,
        preconditioner=precond,
        rtol=float(args.rtol),
        atol=float(args.atol),
        maxit=maxit,
        exact_check_every=int(args.exact_check_every),
    )
    method = "segment_block_pcg" if int(hard_idx.numel()) == 0 else "hard_block_pcg"
    return {
        "method": method,
        "hard_budget": int(budget),
        "hard_dim": int(hard_idx.numel()),
        "hard_block_count": len(hard_blocks),
        "hard_blocks": "|".join(str(i) for i in hard_blocks),
        "setup_ms": float(pinfo["factor_ms"]),
        "solve_ms": float(result["solve_ms"]),
        "total_ms": float(pinfo["factor_ms"]) + float(result["solve_ms"]),
        "iterations": int(result["iterations"]),
        "matvecs": int(result["matvecs"]),
        "relres": float(result["relres"]),
        "converged": bool(result["converged"]),
        "factor_count": int(pinfo["factor_count"]),
        "jitter_max": float(pinfo["jitter_max"]),
        "factor_fallback": pinfo["factor_fallback"],
        "schur_precond": "",
        "relres_full": float(result["relres"]),
        "relres_schur": "",
        "first_hit_iteration": result.get("first_hit_iteration", ""),
        "first_hit_ms": result.get("first_hit_ms", ""),
        "dual_refine_steps": "",
        "dual_dual_relres": "",
    }


def _make_complement_block_preconditioner(
    system: FrozenSystem,
    *,
    hard_mask: torch.Tensor,
    comp_idx: torch.Tensor,
    JH: torch.Tensor | None = None,
    LHH: torch.Tensor | None = None,
    schur_precond: str = "schur_block",
    rel_jitter: float,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], Dict[str, object]]:
    J = system.J
    lam = float(system.lambda_value)
    damp = system.damping_diag
    n = system.n_params
    device = J.device
    global_to_comp = torch.full((n,), -1, dtype=torch.long, device=device)
    global_to_comp.index_copy_(0, comp_idx, torch.arange(int(comp_idx.numel()), dtype=torch.long, device=device))
    factors: list[tuple[torch.Tensor, torch.Tensor]] = []
    factor_ms = 0.0
    jitter_max = 0.0
    fallback_reasons: list[str] = []

    for idx_cpu in system.blocks:
        idx_global = idx_cpu.to(device=device)
        if bool(hard_mask.index_select(0, idx_global).any().item()):
            continue
        idx_local = global_to_comp.index_select(0, idx_global)
        if bool((idx_local < 0).any().item()):
            continue
        t0 = time.perf_counter()
        Ji = J.index_select(1, idx_global)
        H = Ji.T @ Ji
        H.diagonal().add_(lam * damp.index_select(0, idx_global))
        if str(schur_precond) == "schur_block" and JH is not None and LHH is not None:
            AHq = JH.T @ Ji
            AHH_inv_AHq = torch.cholesky_solve(AHq, LHH)
            H = H - AHq.T @ AHH_inv_AHq
        H = 0.5 * (H + H.T)
        L, jitter_used, reason = _factor_spd(H, rel_jitter=rel_jitter)
        _sync_if_needed(device)
        factor_ms += 1000.0 * (time.perf_counter() - t0)
        jitter_max = max(jitter_max, float(jitter_used))
        if reason != "ok":
            fallback_reasons.append(reason)
        factors.append((idx_local.contiguous(), L))

    def apply(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            y = torch.zeros_like(x)
            for idx_local, L in factors:
                rhs = x.index_select(0, idx_local)
                y.index_copy_(0, idx_local, torch.cholesky_solve(rhs, L))
            return y
        y = torch.zeros_like(x)
        for idx_local, L in factors:
            rhs = x.index_select(0, idx_local).unsqueeze(1)
            yi = torch.cholesky_solve(rhs, L).squeeze(1)
            y.index_copy_(0, idx_local, yi)
        return y

    return apply, {
        "factor_ms": factor_ms,
        "factor_count": len(factors),
        "jitter_max": jitter_max,
        "factor_fallback": ";".join(fallback_reasons),
    }


def run_schur_method(
    system: FrozenSystem,
    *,
    budget: int,
    selection: str,
    args: argparse.Namespace,
) -> dict[str, object] | None:
    hard_idx, hard_blocks = _select_hard_indices(
        system,
        int(budget),
        selection=str(selection),
        seed=_selection_seed(system, selection=str(selection), args=args),
        rel_jitter=float(args.jitter),
    )
    hard_dim = int(hard_idx.numel())
    if hard_dim <= 0 or hard_dim >= int(system.n_params):
        return None

    J = system.J
    lam = float(system.lambda_value)
    damp = system.damping_diag
    device = J.device
    n = int(system.n_params)
    hard_mask = torch.zeros(n, dtype=torch.bool, device=device)
    hard_mask.index_fill_(0, hard_idx, True)
    comp_idx = torch.nonzero(~hard_mask, as_tuple=True)[0]

    t0 = time.perf_counter()
    JH = J.index_select(1, hard_idx)
    AHH = JH.T @ JH
    AHH.diagonal().add_(lam * damp.index_select(0, hard_idx))
    AHH = 0.5 * (AHH + AHH.T)
    LHH, jitter_used, factor_reason = _factor_spd(AHH, rel_jitter=float(args.jitter))
    precond, pinfo = _make_complement_block_preconditioner(
        system,
        hard_mask=hard_mask,
        comp_idx=comp_idx,
        JH=JH,
        LHH=LHH,
        schur_precond=str(args.schur_precond),
        rel_jitter=float(args.jitter),
    )
    _sync_if_needed(device)
    setup_ms = 1000.0 * (time.perf_counter() - t0)

    maxit = int(args.maxit) if int(args.maxit) > 0 else min(4 * int(comp_idx.numel()), 20000)
    matvec_full = _make_matvec(system)
    result = solve_hard_schur_system(
        matvec_full,
        system.rhs,
        hard_indices=hard_idx,
        complement_indices=comp_idx,
        hard_cholesky=LHH,
        complement_precond=precond,
        rtol=float(args.rtol),
        atol=float(args.atol),
        minit=0,
        maxit=maxit,
        true_residual_every=int(args.exact_check_every),
        tiny=1.0e-300,
    )
    b_norm = float(torch.linalg.vector_norm(system.rhs).clamp_min(1.0e-300).item())
    relres = float(result.full_relres)
    relres_schur = float(result.true_schur_relres)
    converged = relres <= max(float(args.rtol), float(args.atol) / b_norm)
    reasons = []
    if factor_reason != "ok":
        reasons.append(factor_reason)
    if pinfo["factor_fallback"]:
        reasons.append(str(pinfo["factor_fallback"]))
    return {
        "method": "hard_schur_pcg_production_core",
        "hard_budget": int(budget),
        "hard_dim": hard_dim,
        "hard_block_count": len(hard_blocks),
        "hard_blocks": "|".join(str(i) for i in hard_blocks),
        "setup_ms": setup_ms,
        "solve_ms": float(result.pcg_ms + result.rhs_reduction_ms + result.reconstruction_ms + result.full_residual_ms),
        "total_ms": setup_ms + float(result.pcg_ms + result.rhs_reduction_ms + result.reconstruction_ms + result.full_residual_ms),
        "iterations": int(result.iterations),
        "matvecs": int(result.full_A_apps),
        "relres": relres,
        "converged": bool(converged),
        "factor_count": int(pinfo["factor_count"]) + 1,
        "jitter_max": max(float(jitter_used), float(pinfo["jitter_max"])),
        "factor_fallback": ";".join(reasons),
        "schur_precond": str(args.schur_precond),
        "relres_full": relres,
        "relres_schur": relres_schur,
        "first_hit_iteration": "",
        "first_hit_ms": "",
        "dual_refine_steps": "",
        "dual_dual_relres": "",
    }


def _solve_equilibrated_cholesky(
    K: torch.Tensor,
    rhs: torch.Tensor,
    *,
    rel_jitter: float,
    refine_steps: int = 0,
) -> tuple[torch.Tensor, float, str, int, float]:
    scale = torch.sqrt(K.diagonal().real.clamp_min(1.0e-300))
    Keq = K / (scale.view(-1, 1) * scale.view(1, -1))
    rhs_eq = rhs / scale
    L, jitter_used, reason = _factor_spd(0.5 * (Keq + Keq.T), rel_jitter=rel_jitter)
    z = torch.cholesky_solve(rhs_eq.unsqueeze(1), L).squeeze(1)
    y = z / scale
    steps_done = 0
    rhs_norm = float(torch.linalg.vector_norm(rhs).clamp_min(1.0e-300).item())
    relres = float(torch.linalg.vector_norm(rhs - K @ y).item() / rhs_norm)
    for _ in range(max(0, int(refine_steps))):
        r = rhs - K @ y
        if float(torch.linalg.vector_norm(r).item()) <= 1.0e-14 * rhs_norm:
            break
        dz = torch.cholesky_solve((r / scale).unsqueeze(1), L).squeeze(1)
        y = y + dz / scale
        steps_done += 1
        relres = float(torch.linalg.vector_norm(rhs - K @ y).item() / rhs_norm)
    return y, float(jitter_used), reason, int(steps_done), float(relres)


def run_dual_stable(system: FrozenSystem, *, rel_jitter: float, rtol: float, atol: float, refine_steps: int) -> dict[str, object]:
    J = system.J
    b = system.rhs
    lam = max(float(system.lambda_value), 1.0e-300)
    d = system.damping_diag.clamp_min(1.0e-300)
    dinv = 1.0 / d
    c = -system.residual
    t0 = time.perf_counter()
    JDinv = J * dinv.view(1, -1)
    K = JDinv @ J.T
    K.diagonal().add_(lam)
    K = 0.5 * (K + K.T)
    y, jitter_used, reason, dual_refine_steps, dual_relres = _solve_equilibrated_cholesky(
        K,
        c,
        rel_jitter=rel_jitter,
        refine_steps=int(refine_steps),
    )
    _sync_if_needed(J.device)
    setup_ms = 1000.0 * (time.perf_counter() - t0)

    t1 = time.perf_counter()
    x = dinv * (J.T @ y)
    _sync_if_needed(J.device)
    solve_ms = 1000.0 * (time.perf_counter() - t1)
    matvec = _make_matvec(system)
    b_norm = float(torch.linalg.vector_norm(b).clamp_min(1.0e-300).item())
    relres = float(torch.linalg.vector_norm(b - matvec(x)).item() / b_norm)
    converged = relres <= max(float(rtol), float(atol) / b_norm)
    return {
        "method": "lab_dual_stable_direct",
        "hard_budget": "",
        "hard_dim": "",
        "hard_block_count": "",
        "hard_blocks": "",
        "setup_ms": setup_ms,
        "solve_ms": solve_ms,
        "total_ms": setup_ms + solve_ms,
        "iterations": 0,
        "matvecs": 0,
        "relres": relres,
        "converged": bool(converged),
        "factor_count": 1,
        "jitter_max": float(jitter_used),
        "factor_fallback": "" if reason == "ok" else reason,
        "schur_precond": "",
        "relres_full": relres,
        "relres_schur": "",
        "first_hit_iteration": 0 if converged else "",
        "first_hit_ms": setup_ms + solve_ms if converged else "",
        "dual_refine_steps": int(dual_refine_steps),
        "dual_dual_relres": float(dual_relres),
    }


def run_dual_woodbury_legacy(system: FrozenSystem, *, rel_jitter: float, rtol: float, atol: float) -> dict[str, object]:
    J = system.J
    b = system.rhs
    lam = max(float(system.lambda_value), 1.0e-300)
    rdiag = (lam * system.damping_diag).clamp_min(1.0e-300)
    t0 = time.perf_counter()
    Rinv_b = b / rdiag
    JRinv = J * (1.0 / rdiag).view(1, -1)
    K = torch.eye(int(J.shape[0]), dtype=J.dtype, device=J.device) + JRinv @ J.T
    K = 0.5 * (K + K.T)
    L, jitter_used, reason = _factor_spd(K, rel_jitter=rel_jitter)
    _sync_if_needed(J.device)
    setup_ms = 1000.0 * (time.perf_counter() - t0)

    t1 = time.perf_counter()
    y = torch.cholesky_solve((J @ Rinv_b).unsqueeze(1), L).squeeze(1)
    x = Rinv_b - (1.0 / rdiag) * (J.T @ y)
    _sync_if_needed(J.device)
    solve_ms = 1000.0 * (time.perf_counter() - t1)
    matvec = _make_matvec(system)
    b_norm = float(torch.linalg.vector_norm(b).clamp_min(1.0e-300).item())
    relres = float(torch.linalg.vector_norm(b - matvec(x)).item() / b_norm)
    converged = relres <= max(float(rtol), float(atol) / b_norm)
    return {
        "method": "lab_dual_woodbury_subtractive",
        "hard_budget": "",
        "hard_dim": "",
        "hard_block_count": "",
        "hard_blocks": "",
        "setup_ms": setup_ms,
        "solve_ms": solve_ms,
        "total_ms": setup_ms + solve_ms,
        "iterations": 0,
        "matvecs": 0,
        "relres": relres,
        "converged": bool(converged),
        "factor_count": 1,
        "jitter_max": float(jitter_used),
        "factor_fallback": "" if reason == "ok" else reason,
        "schur_precond": "",
        "relres_full": relres,
        "relres_schur": "",
        "first_hit_iteration": 0 if converged else "",
        "first_hit_ms": setup_ms + solve_ms if converged else "",
        "dual_refine_steps": "",
        "dual_dual_relres": "",
    }


def _csv_fieldnames() -> list[str]:
    return [
        "num_segments",
        "freeze_steps",
        "lambda",
        "loss",
        "loss_val",
        "n_rows",
        "n_params",
        "assembly_ms",
        "selection",
        "method",
        "hard_budget",
        "hard_dim",
        "hard_block_count",
        "hard_blocks",
        "setup_ms",
        "solve_ms",
        "total_ms",
        "iterations",
        "matvecs",
        "relres",
        "converged",
        "factor_count",
        "jitter_max",
        "factor_fallback",
        "schur_precond",
        "relres_full",
        "relres_schur",
        "first_hit_iteration",
        "first_hit_ms",
        "dual_refine_steps",
        "dual_dual_relres",
    ]


def _write_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_csv_fieldnames())
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in _csv_fieldnames()})


def main() -> None:
    args = parse_args()
    _set_torch_threads(int(_PREIMPORT_THREADS[0]), int(_PREIMPORT_THREADS[1]))
    initialize_environment(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = resolve_data_path(args.filepath)
    train_loader, val_loader, nx, ny, ntrain, nval = make_pb029_dataloaders(
        filepath=data_path,
        train_size=int(args.train_size),
        val_size=int(args.val_size),
        requested_batch_size=int(args.batch_size),
    )
    seg_width = int(args.seg_width) if int(args.seg_width) > 0 else int(nx)
    output_path = Path(args.output).resolve()
    rows: list[dict[str, object]] = []

    print(
        f"Pinned CPU threads: intra={torch.get_num_threads()}, interop={torch.get_num_interop_threads()}; "
        f"pre-import env intra={_PREIMPORT_THREADS[0]}, interop={_PREIMPORT_THREADS[1]}"
    )
    print(f"Device: {device}, dtype: {dtype}")
    print(f"Data: {data_path}")
    print(f"Nxvars={nx}, Nyvars={ny}, seg_width={seg_width}, ntrain={ntrain}, nval={nval}")
    print(f"Segments: {list(map(int, args.num_segments))}")
    print(f"Freeze steps: {list(map(int, args.freeze_steps))}")
    print(f"Hard budgets: {list(map(int, args.hard_budgets))}")
    selectors = [str(v) for v in (args.selections if args.selections else [args.selection])]
    print(f"Selectors: {selectors}")
    if args.lambda_values:
        print(
            "Lambda sweep: "
            + ", ".join(f"{float(v):.3e}" for v in args.lambda_values)
            + (" plus current" if bool(args.include_current_lambda) else "")
        )
    else:
        print("Lambda sweep: current optimizer lambda")
    print(
        f"Schur preconditioner: {args.schur_precond}, "
        f"rtol={float(args.rtol):.1e}, maxit={int(args.maxit) if int(args.maxit) > 0 else 'auto'}"
    )

    for num_segments in [int(v) for v in args.num_segments]:
        for freeze_steps in [int(v) for v in args.freeze_steps]:
            print(f"\nFreezing system: segments={num_segments}, freeze_steps={freeze_steps}")
            system = build_frozen_system(
                num_segments=num_segments,
                freeze_steps=freeze_steps,
                args=args,
                nx=int(nx),
                ny=int(ny),
                seg_width=int(seg_width),
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
            )
            print(
                f"  assembled J=({system.n_rows},{system.n_params}) in {system.assembly_ms:.1f} ms; "
                f"loss={system.loss:.6e}, lambda={system.lambda_value:.3e}"
            )

            lambda_values = [float(v) for v in args.lambda_values]
            if not lambda_values or bool(args.include_current_lambda):
                lambda_values = [float(system.lambda_value)] + lambda_values
            deduped_lambdas: list[float] = []
            for lam in lambda_values:
                if not math.isfinite(float(lam)) or float(lam) <= 0.0:
                    continue
                if any(abs(float(lam) - prev) <= 1.0e-15 * max(1.0, abs(prev)) for prev in deduped_lambdas):
                    continue
                deduped_lambdas.append(float(lam))

            for lam_value in deduped_lambdas:
                system_lam = replace(system, lambda_value=float(lam_value))
                print(f"  lambda={float(lam_value):.3e}")
                common_prefix = {
                    "num_segments": system_lam.num_segments,
                    "freeze_steps": system_lam.freeze_steps,
                    "lambda": system_lam.lambda_value,
                    "loss": system_lam.loss,
                    "loss_val": system_lam.loss_val,
                    "n_rows": system_lam.n_rows,
                    "n_params": system_lam.n_params,
                    "assembly_ms": system_lam.assembly_ms,
                }

                for selector in selectors:
                    prefix = dict(common_prefix)
                    prefix["selection"] = str(selector)
                    print(f"    selector={selector}")
                    for budget in [int(v) for v in args.hard_budgets]:
                        result = run_pcg_method(system_lam, budget=budget, selection=str(selector), args=args)
                        row = dict(prefix)
                        row.update(result)
                        rows.append(row)
                        print(
                            f"      {row['method']:18s} budget={str(row['hard_budget']):>4s} "
                            f"hard={str(row['hard_dim']):>4s} setup={float(row['setup_ms']):8.1f} ms "
                            f"solve={float(row['solve_ms']):8.1f} ms its={int(row['iterations']):5d} "
                            f"relres={float(row['relres']):.2e}"
                        )
                        if budget > 0 and not bool(args.skip_schur):
                            schur = run_schur_method(system_lam, budget=budget, selection=str(selector), args=args)
                            if schur is not None:
                                row = dict(prefix)
                                row.update(schur)
                                rows.append(row)
                                print(
                                    f"      {row['method']:18s} budget={str(row['hard_budget']):>4s} "
                                    f"hard={str(row['hard_dim']):>4s} setup={float(row['setup_ms']):8.1f} ms "
                                    f"solve={float(row['solve_ms']):8.1f} ms its={int(row['iterations']):5d} "
                                    f"relres={float(row['relres']):.2e}"
                                )

                if not bool(args.skip_dual):
                    dual_prefix = dict(common_prefix)
                    dual_prefix["selection"] = "n/a"
                    result = run_dual_stable(
                        system_lam,
                        rel_jitter=float(args.jitter),
                        rtol=float(args.rtol),
                        atol=float(args.atol),
                        refine_steps=int(args.dual_refine_steps),
                    )
                    row = dict(dual_prefix)
                    row.update(result)
                    rows.append(row)
                    print(
                        f"    {row['method']:18s} setup={float(row['setup_ms']):8.1f} ms "
                        f"solve={float(row['solve_ms']):8.1f} ms relres={float(row['relres']):.2e}"
                    )
                    if bool(args.include_legacy_dual):
                        legacy = run_dual_woodbury_legacy(
                            system_lam,
                            rel_jitter=float(args.jitter),
                            rtol=float(args.rtol),
                            atol=float(args.atol),
                        )
                        row = dict(dual_prefix)
                        row.update(legacy)
                        rows.append(row)
                        print(
                            f"    {row['method']:18s} setup={float(row['setup_ms']):8.1f} ms "
                            f"solve={float(row['solve_ms']):8.1f} ms relres={float(row['relres']):.2e}"
                        )

            _write_rows(output_path, rows)
            print(f"  wrote partial results: {output_path}")

    _write_rows(output_path, rows)
    print(f"\nWrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
