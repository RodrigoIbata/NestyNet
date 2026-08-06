# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

try:
    import psutil
except Exception:  # pragma: no cover - profiling remains optional if psutil is unavailable
    psutil = None

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype
from nestynet.optimizer import registry

prng_global = initialize_environment(seed=42)


EXAMPLE_DIR = Path(__file__).resolve().parent
ROOT = EXAMPLE_DIR.parents[1]


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None else int(default)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None else float(default)


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


# Run configuration
EPOCHS_LM = env_int("WAVE1D_DUAL_HYBRID_EPOCHS", 2000)
DEFAULT_FILEPATH = str(ROOT / "data" / "wave1d_c_supervised.csv")
BATCH_SIZE = env_int("WAVE1D_DUAL_HYBRID_BATCH", 4096)
NDATA_SELECT = BATCH_SIZE
NDATA_SELECT_VAL = BATCH_SIZE
MODEL_BASE_NAME = "G_Model"
BLOCK_SIZE_TARGET = None
SHUFFLE_PARAMETERS = False
GMODEL_SCALE = 0.1
NUM_SEGMENTS = 16*2
MID_DIM = 4
N_COLLOCATION = env_int("WAVE1D_DUAL_HYBRID_COLL", 8192)
PDE_WEIGHT = env_float("WAVE1D_DUAL_HYBRID_PDE_WEIGHT", 1.0)
PRINT_EVERY = env_int("WAVE1D_DUAL_HYBRID_PRINT_EVERY", 10)
GRID_NX = 257
GRID_NT = 257
EVAL_BATCH_SIZE = 8192
TARGET_VAL_MSE = 1.0e-6
SUMMARY_PATH = EXAMPLE_DIR / "fit_wave1d_c_dual_hybrid_summary.json"
PDE_PROFILE_ENABLE = env_flag("WAVE1D_DUAL_HYBRID_PDE_PROFILE", False)
PDE_PROFILE_EVERY = env_int("WAVE1D_DUAL_HYBRID_PDE_PROFILE_EVERY", 10)
LBFGS_GRAD_PROBE_ENABLE = env_flag("WAVE1D_DUAL_HYBRID_LBFGS_GRAD_PROBE", False)
BLOCK_AUDIT_ENABLE = env_flag("WAVE1D_DUAL_HYBRID_BLOCK_AUDIT", False)
BLOCK_AUDIT_EVERY = env_int("WAVE1D_DUAL_HYBRID_BLOCK_AUDIT_EVERY", 25)
COLIN_AUDIT_ENABLE = env_flag("WAVE1D_DUAL_HYBRID_COLIN_AUDIT", BLOCK_AUDIT_ENABLE)
COLIN_AUDIT_EVERY = env_int("WAVE1D_DUAL_HYBRID_COLIN_AUDIT_EVERY", BLOCK_AUDIT_EVERY)
COLIN_AUDIT_TAU = env_float("WAVE1D_DUAL_HYBRID_COLIN_AUDIT_TAU", 0.99)
COLIN_AUDIT_TOPK = env_int("WAVE1D_DUAL_HYBRID_COLIN_AUDIT_TOPK", 3)
PDE_RESIDUAL_MODE = os.environ.get("WAVE1D_DUAL_HYBRID_PDE_MODE", "wave").strip().lower()
if PDE_RESIDUAL_MODE not in {"wave", "value"}:
    raise ValueError(
        "Unsupported WAVE1D_DUAL_HYBRID_PDE_MODE="
        f"{PDE_RESIDUAL_MODE!r}; expected 'wave' or 'value'."
    )

# Exact case parameters match examples/PINNacle/wave1d_c.py
WAVE_SPEED = 2.0
MODE_A = 4


def exact_solution(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    return (
        torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        + 0.5 * torch.sin(float(MODE_A) * math.pi * x) * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )


def exact_grad(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    ux = (
        math.pi * torch.cos(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        + 0.5
        * float(MODE_A)
        * math.pi
        * torch.cos(float(MODE_A) * math.pi * x)
        * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    ut = (
        -math.pi * WAVE_SPEED * torch.sin(math.pi * x) * torch.sin(math.pi * WAVE_SPEED * t)
        - 0.5
        * float(MODE_A)
        * math.pi
        * WAVE_SPEED
        * torch.sin(float(MODE_A) * math.pi * x)
        * torch.sin(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    return torch.cat([ux, ut], dim=1)


def exact_hessian_diag(xt: torch.Tensor) -> torch.Tensor:
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    u_xx = (
        -(math.pi ** 2) * torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        - 0.5
        * (float(MODE_A) * math.pi) ** 2
        * torch.sin(float(MODE_A) * math.pi * x)
        * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    u_tt = (
        -(math.pi * WAVE_SPEED) ** 2 * torch.sin(math.pi * x) * torch.cos(math.pi * WAVE_SPEED * t)
        - 0.5
        * (float(MODE_A) * math.pi * WAVE_SPEED) ** 2
        * torch.sin(float(MODE_A) * math.pi * x)
        * torch.cos(float(MODE_A) * math.pi * WAVE_SPEED * t)
    )
    h = torch.zeros(xt.shape[0], 1, 2, 2, device=xt.device, dtype=xt.dtype)
    h[:, 0, 0, 0] = u_xx[:, 0]
    h[:, 0, 1, 1] = u_tt[:, 0]
    return h


def mean_loader_mse(model: torch.nn.Module, loader, device: torch.device) -> float:
    total_sq = 0.0
    total_n = 0
    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device=device, dtype=dtype)
            y_batch = y_batch.to(device=device, dtype=dtype)
            pred = model(x_batch)
            err = pred - y_batch
            total_sq += float(err.square().sum().item())
            total_n += int(err.numel())
    return total_sq / max(total_n, 1)


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    denom = float(target.square().sum().sqrt().item())
    if denom <= 0.0:
        return 0.0
    return float((pred - target).square().sum().sqrt().item() / denom)


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float((pred - target).square().mean().sqrt().item())


def format_bytes(nbytes: int | float | None) -> str:
    if nbytes is None:
        return "n/a"
    value = float(nbytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


def _collect_loader_tensors(loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for x_batch, y_batch in loader:
        xs.append(x_batch.to(device=device, dtype=dtype))
        ys.append(y_batch.to(device=device, dtype=dtype))
    if not xs or not ys:
        raise RuntimeError("Block audit expected a non-empty loader.")
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def _diag_summary(diag: torch.Tensor) -> dict[str, float]:
    diag = diag.reshape(-1).detach()
    pos = diag[diag > 0]
    tiny = torch.finfo(diag.dtype).tiny
    if pos.numel() == 0:
        return {
            "med": 0.0,
            "min": 0.0,
            "max": float(diag.abs().max().item()) if diag.numel() else 0.0,
            "kappa": float("inf"),
        }
    dmin = float(pos.min().item())
    dmax = float(pos.max().item())
    return {
        "med": float(pos.median().item()),
        "min": dmin,
        "max": dmax,
        "kappa": float(dmax / max(dmin, float(tiny))),
    }


def _format_scale(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.2e}"


def _block_stat_from_residual_and_diag(name: str, residual: torch.Tensor, diag: torch.Tensor, lam: float | None) -> dict[str, float | int | str]:
    r = residual.reshape(-1).detach()
    rows = int(r.numel())
    chisq = float(r.square().sum().item())
    rms = float(r.square().mean().sqrt().item()) if rows > 0 else 0.0
    dsum = _diag_summary(diag)
    med = float(dsum["med"])
    lam_over_med = None if lam is None or med <= 0.0 else float(lam / med)
    return {
        "name": name,
        "rows": rows,
        "chisq": chisq,
        "rms": rms,
        "med_jdiag": med,
        "min_jdiag": float(dsum["min"]),
        "max_jdiag": float(dsum["max"]),
        "kappa_diag": float(dsum["kappa"]),
        "lam_over_med_jdiag": lam_over_med,
    }


def audit_dual_hybrid_blocks(
    *,
    model: torch.nn.Module,
    loader,
    pde_provider,
    device: torch.device,
    lam: float | None,
) -> dict[str, object]:
    x_data, y_data = _collect_loader_tensors(loader, device)

    data_cache = model.build_cache((x_data, y_data))
    data_residual = model.residuals(data_cache, (x_data, y_data))
    data_diag = model.diag(data_cache, out_dim=None)
    data_stat = _block_stat_from_residual_and_diag("data", data_residual, data_diag, lam)

    profile_enabled = bool(getattr(pde_provider.profile, "enabled", False))
    pde_provider.profile.enabled = False
    try:
        pde_cache = pde_provider.build_cache()
        pde_residual = pde_provider.residuals(pde_cache)
        pde_diag = pde_provider.diag(pde_cache, out_dim=None)
    finally:
        pde_provider.profile.enabled = profile_enabled
    pde_stat = _block_stat_from_residual_and_diag("pde", pde_residual, pde_diag, lam)

    total_chisq = float(data_stat["chisq"]) + float(pde_stat["chisq"])
    if total_chisq > 0.0:
        data_stat["chisq_frac"] = float(data_stat["chisq"]) / total_chisq
        pde_stat["chisq_frac"] = float(pde_stat["chisq"]) / total_chisq
    else:
        data_stat["chisq_frac"] = 0.0
        pde_stat["chisq_frac"] = 0.0

    return {
        "lambda": None if lam is None else float(lam),
        "data": data_stat,
        "pde": pde_stat,
    }


def print_dual_hybrid_block_audit(epoch: int, audit: dict[str, object]) -> None:
    lam = audit.get("lambda")
    print(
        f"[Wave1d-C dual hybrid][block-audit] epoch={epoch:4d} "
        f"lambda={_format_scale(None if lam is None else float(lam))}"
    )
    for key in ("data", "pde"):
        stat = audit[key]
        print(
            f"  {stat['name']:4s} rows={int(stat['rows']):5d} "
            f"chi2={float(stat['chisq']):.6e} frac={100.0 * float(stat['chisq_frac']):5.1f}% "
            f"rms={float(stat['rms']):.6e} medJdiag={_format_scale(float(stat['med_jdiag']))} "
            f"maxJdiag={_format_scale(float(stat['max_jdiag']))} κdiag≈{_format_scale(float(stat['kappa_diag']))} "
            f"λ/medJ≈{_format_scale(stat['lam_over_med_jdiag'])}"
        )


def _normalize_colin_pair(pair: dict[str, object]) -> dict[str, object]:
    cos = float(pair["cos"])
    return {
        "seg_i": int(pair["seg_i"]),
        "out_i": int(pair["out_i"]),
        "seg_j": int(pair["seg_j"]),
        "out_j": int(pair["out_j"]),
        "cos": cos,
        "abs_cos": abs(cos),
        "same_segment": bool(int(pair["seg_i"]) == int(pair["seg_j"])),
    }


def _normalize_segment_colin_pair(pair: dict[str, object]) -> dict[str, object]:
    cos = float(pair["cos"])
    return {
        "seg_i": int(pair["seg_i"]),
        "seg_j": int(pair["seg_j"]),
        "cos": cos,
        "abs_cos": abs(cos),
    }


def _colin_bucket_summary(
    pairs: list[dict[str, object]],
    *,
    tau: float,
    top_k: int,
) -> dict[str, object]:
    pairs_norm = [_normalize_colin_pair(pair) for pair in pairs]
    pairs_sorted = sorted(pairs_norm, key=lambda item: (-float(item["abs_cos"]), int(item["seg_i"]), int(item["out_i"]), int(item["seg_j"]), int(item["out_j"])))
    offenders = [pair for pair in pairs_sorted if float(pair["abs_cos"]) > float(tau)]
    top_pairs = offenders[: max(0, int(top_k))]
    worst_pair = None if not pairs_sorted else pairs_sorted[0]
    return {
        "pair_count": int(len(pairs_sorted)),
        "offender_count": int(len(offenders)),
        "max_abs_cos": 0.0 if worst_pair is None else float(worst_pair["abs_cos"]),
        "worst_pair": worst_pair,
        "top_pairs": top_pairs,
    }


def _segment_colin_bucket_summary(
    pairs: list[dict[str, object]],
    *,
    tau: float,
    top_k: int,
) -> dict[str, object]:
    pairs_norm = [_normalize_segment_colin_pair(pair) for pair in pairs]
    pairs_sorted = sorted(
        pairs_norm,
        key=lambda item: (-float(item["abs_cos"]), int(item["seg_i"]), int(item["seg_j"])),
    )
    offenders = [pair for pair in pairs_sorted if float(pair["abs_cos"]) > float(tau)]
    top_pairs = offenders[: max(0, int(top_k))]
    worst_pair = None if not pairs_sorted else pairs_sorted[0]
    return {
        "pair_count": int(len(pairs_sorted)),
        "offender_count": int(len(offenders)),
        "max_abs_cos": 0.0 if worst_pair is None else float(worst_pair["abs_cos"]),
        "worst_pair": worst_pair,
        "top_pairs": top_pairs,
    }


def _segment_group_colin_pairs(stage_model) -> list[dict[str, object]]:
    _, _, _, K_pieces = stage_model.get_parameters()
    if not K_pieces:
        return []

    seg_vecs: list[torch.Tensor] = []
    for K_seg in K_pieces:
        if K_seg.ndim == 1:
            vec = K_seg.reshape(-1)
        else:
            vec = K_seg.reshape(-1)
        seg_vecs.append(vec.detach())

    offenders: list[dict[str, object]] = []
    eps = 1.0e-12
    for s_i, vec_i in enumerate(seg_vecs):
        norm_i = float(vec_i.norm().item()) + eps
        for s_j in range(s_i + 1, len(seg_vecs)):
            vec_j = seg_vecs[s_j]
            norm_j = float(vec_j.norm().item()) + eps
            cos_ij = float(torch.dot(vec_i, vec_j).item() / (norm_i * norm_j))
            offenders.append(
                {
                    "seg_i": int(s_i),
                    "seg_j": int(s_j),
                    "cos": cos_ij,
                }
            )
    return offenders


def audit_dual_hybrid_colinearity(
    *,
    model: torch.nn.Module,
    tau: float,
    top_k: int,
) -> dict[str, object]:
    if not hasattr(model, "_stage0") or not hasattr(model, "_stage1"):
        raise TypeError("Colinearity audit expects a DualSegmentedAdaptor-like model with _stage0/_stage1.")

    def _stage_summary(stage_name: str, stage_model) -> dict[str, object]:
        all_pairs = stage_model.report_K_colinearity(tau=-1.0, top_k=None, silent=True)
        cross_pairs = [pair for pair in all_pairs if int(pair["seg_i"]) != int(pair["seg_j"])]
        within_pairs = [pair for pair in all_pairs if int(pair["seg_i"]) == int(pair["seg_j"])]
        grouped_pairs = _segment_group_colin_pairs(stage_model)
        return {
            "stage_name": stage_name,
            "all_pairs": _colin_bucket_summary(all_pairs, tau=tau, top_k=top_k),
            "cross_segment_pairs": _colin_bucket_summary(cross_pairs, tau=tau, top_k=top_k),
            "within_segment_pairs": _colin_bucket_summary(within_pairs, tau=tau, top_k=top_k),
            "grouped_segment_pairs": _segment_colin_bucket_summary(grouped_pairs, tau=tau, top_k=top_k),
        }

    return {
        "tau": float(tau),
        "top_k": int(top_k),
        "stage0": _stage_summary("stage0", model._stage0.base_model),
        "stage1": _stage_summary("stage1", model._stage1.base_model),
    }


def _format_colin_pair(pair: dict[str, object] | None) -> str:
    if not pair:
        return "n/a"
    sign = "+" if float(pair["cos"]) >= 0.0 else "-"
    return (
        f"seg {int(pair['seg_i'])}/out {int(pair['out_i'])} ↔ "
        f"seg {int(pair['seg_j'])}/out {int(pair['out_j'])} "
        f"|cos|={float(pair['abs_cos']):.4f} {sign}"
    )


def _format_segment_colin_pair(pair: dict[str, object] | None) -> str:
    if not pair:
        return "n/a"
    sign = "+" if float(pair["cos"]) >= 0.0 else "-"
    return (
        f"seg {int(pair['seg_i'])} ↔ seg {int(pair['seg_j'])} "
        f"|cos|={float(pair['abs_cos']):.4f} {sign}"
    )


def print_dual_hybrid_colinearity_audit(epoch: int, audit: dict[str, object]) -> None:
    tau = float(audit["tau"])
    top_k = int(audit["top_k"])
    print(
        f"[Wave1d-C dual hybrid][colin] epoch={epoch:4d} "
        f"tau={tau:.4f} top_k={top_k}"
    )
    for stage_key in ("stage0", "stage1"):
        stage = audit[stage_key]
        cross = stage["cross_segment_pairs"]
        within = stage["within_segment_pairs"]
        grouped = stage["grouped_segment_pairs"]
        print(
            f"  {stage['stage_name']:6s} cross offenders={int(cross['offender_count']):3d} "
            f"max|cos|={float(cross['max_abs_cos']):.4f} "
            f"worst={_format_colin_pair(cross['worst_pair'])}"
        )
        if int(within["pair_count"]) > 0:
            print(
                f"         within max|cos|={float(within['max_abs_cos']):.4f} "
                f"worst={_format_colin_pair(within['worst_pair'])}"
            )
        for idx, pair in enumerate(cross["top_pairs"], start=1):
            print(f"         #{idx}: {_format_colin_pair(pair)}")
        print(
            f"         grouped offenders={int(grouped['offender_count']):3d} "
            f"max|cos|={float(grouped['max_abs_cos']):.4f} "
            f"worst={_format_segment_colin_pair(grouped['worst_pair'])}"
        )
        for idx, pair in enumerate(grouped["top_pairs"], start=1):
            print(f"         g#{idx}: {_format_segment_colin_pair(pair)}")


class PDEProfileRecorder:
    def __init__(self, *, enabled: bool, print_every: int):
        self.enabled = bool(enabled)
        self.print_every = max(0, int(print_every))
        self.sections = defaultdict(
            lambda: {
                "calls": 0,
                "errors": 0,
                "total_s": 0.0,
                "max_s": 0.0,
                "max_rss_after": 0,
                "max_swap_after": 0,
                "max_rss_delta": 0,
                "max_swap_delta": 0,
            }
        )
        self.current_epoch = None
        self.collocation_shape = None
        self.collocation_bytes = 0
        self._proc = psutil.Process(os.getpid()) if (self.enabled and psutil is not None) else None

    def _snapshot(self) -> tuple[int | None, int | None]:
        if self._proc is None or psutil is None:
            return None, None
        try:
            rss = int(self._proc.memory_info().rss)
        except Exception:
            rss = None
        try:
            swap = int(psutil.swap_memory().used)
        except Exception:
            swap = None
        return rss, swap

    def note_epoch(self, epoch: int, x: torch.Tensor | None) -> None:
        self.current_epoch = int(epoch)
        if torch.is_tensor(x):
            self.collocation_shape = list(x.shape)
            self.collocation_bytes = int(x.numel() * x.element_size())

    def reset(self) -> None:
        self.sections.clear()
        self.current_epoch = None
        self.collocation_shape = None
        self.collocation_bytes = 0

    @contextmanager
    def track(self, name: str):
        if not self.enabled:
            yield
            return

        rss0, swap0 = self._snapshot()
        t0 = time.perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            dt = time.perf_counter() - t0
            rss1, swap1 = self._snapshot()
            stat = self.sections[name]
            stat["calls"] += 1
            stat["total_s"] += float(dt)
            stat["max_s"] = max(float(stat["max_s"]), float(dt))
            if not ok:
                stat["errors"] += 1
            if rss1 is not None:
                stat["max_rss_after"] = max(int(stat["max_rss_after"]), int(rss1))
            if swap1 is not None:
                stat["max_swap_after"] = max(int(stat["max_swap_after"]), int(swap1))
            if rss0 is not None and rss1 is not None:
                stat["max_rss_delta"] = max(int(stat["max_rss_delta"]), int(rss1 - rss0))
            if swap0 is not None and swap1 is not None:
                stat["max_swap_delta"] = max(int(stat["max_swap_delta"]), int(swap1 - swap0))
            if name == "build_cache" and self.print_every > 0 and stat["calls"] % self.print_every == 0:
                self.print_report(prefix=f"[Wave1d-C dual hybrid] PDE profile after {stat['calls']} build_cache calls")

    def summary(self) -> dict[str, object]:
        if not self.enabled:
            return {"enabled": False}
        out_sections: dict[str, dict[str, object]] = {}
        for name, stat in sorted(self.sections.items()):
            calls = int(stat["calls"])
            avg_s = float(stat["total_s"]) / max(calls, 1)
            out_sections[name] = {
                "calls": calls,
                "errors": int(stat["errors"]),
                "total_s": float(stat["total_s"]),
                "avg_s": float(avg_s),
                "max_s": float(stat["max_s"]),
                "max_rss_after_bytes": int(stat["max_rss_after"]),
                "max_swap_after_bytes": int(stat["max_swap_after"]),
                "max_rss_delta_bytes": int(stat["max_rss_delta"]),
                "max_swap_delta_bytes": int(stat["max_swap_delta"]),
            }
        return {
            "enabled": True,
            "epoch": self.current_epoch,
            "collocation_shape": self.collocation_shape,
            "collocation_bytes": int(self.collocation_bytes),
            "sections": out_sections,
        }

    def print_report(self, prefix: str = "[Wave1d-C dual hybrid] PDE profile") -> None:
        summary = self.summary()
        if not bool(summary.get("enabled", False)):
            return
        print(
            f"{prefix}: epoch={summary.get('epoch')} "
            f"collocation_shape={summary.get('collocation_shape')} "
            f"collocation_mem={format_bytes(summary.get('collocation_bytes'))}"
        )
        sections = summary.get("sections", {})
        for name in ("build_cache", "pde_residual", "dense", "diag", "vjp", "jvp"):
            stat = sections.get(name)
            if not stat:
                continue
            print(
                f"  {name:12s} calls={int(stat['calls']):5d} "
                f"total={float(stat['total_s']):8.3f}s "
                f"avg={float(stat['avg_s']):7.4f}s "
                f"max={float(stat['max_s']):7.4f}s "
                f"rss_after<={format_bytes(stat['max_rss_after_bytes'])} "
                f"rss_d+<={format_bytes(stat['max_rss_delta_bytes'])} "
                f"swap_after<={format_bytes(stat['max_swap_after_bytes'])} "
                f"swap_d+<={format_bytes(stat['max_swap_delta_bytes'])}"
            )


def build_grid(device: torch.device) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, GRID_NX, device=device, dtype=dtype)
    t = torch.linspace(0.0, 1.0, GRID_NT, device=device, dtype=dtype)
    x_mesh, t_mesh = torch.meshgrid(x, t, indexing="ij")
    return torch.stack([x_mesh.reshape(-1), t_mesh.reshape(-1)], dim=1)


def _batched_cat(x: torch.Tensor, fn):
    parts = []
    for start in range(0, x.shape[0], EVAL_BATCH_SIZE):
        stop = min(start + EVAL_BATCH_SIZE, x.shape[0])
        parts.append(fn(x[start:stop]))
    return torch.cat(parts, dim=0)


def evaluate_derivative_metrics(model: torch.nn.Module, grid: torch.Tensor) -> dict[str, float]:
    pred = _batched_cat(grid, lambda xb: model.forward(xb))
    grad_grid = _batched_cat(grid, lambda xb: model.grad(xb))
    hess_grid = _batched_cat(grid, lambda xb: model.grad_grad(xb))
    target = exact_solution(grid)
    grad_target = exact_grad(grid)
    hess_target = exact_hessian_diag(grid)

    u_x = grad_grid[:, 0, 0:1]
    u_t = grad_grid[:, 0, 1:2]
    u_xx = hess_grid[:, 0, 0, 0:1]
    u_tt = hess_grid[:, 0, 1, 1:2]
    pde_residual = u_tt - (WAVE_SPEED ** 2) * u_xx

    return {
        "grid_rel_l2": relative_l2(pred, target),
        "grid_rmse": rmse(pred, target),
        "grid_max_abs": float(torch.max(torch.abs(pred - target)).item()),
        "grid_du_dx_rmse": rmse(u_x, grad_target[:, 0:1]),
        "grid_du_dt_rmse": rmse(u_t, grad_target[:, 1:2]),
        "grid_du_dxx_rmse": rmse(u_xx, hess_target[:, 0, 0, 0:1]),
        "grid_du_dtt_rmse": rmse(u_tt, hess_target[:, 0, 1, 1:2]),
        "pde_rmse": rmse(pde_residual, torch.zeros_like(pde_residual)),
        "pde_max_abs": float(torch.max(torch.abs(pde_residual)).item()),
    }


def run_lbfgs_gradient_probe(lm_optimizer, pde_provider) -> dict[str, object] | None:
    if not LBFGS_GRAD_PROBE_ENABLE:
        return None

    lm_optimizer._prepare_epoch(-1)
    p = lm_optimizer._flat_params().detach().clone()
    t0 = time.perf_counter()
    with registry.use_active_registry(lm_optimizer.provider_offsets):
        g = lm_optimizer._lbfgs_eval_gradient(p, max_batches=None)
    wall_s = time.perf_counter() - t0

    report = {
        "enabled": True,
        "wall_s": float(wall_s),
        "grad_norm": float(torch.linalg.vector_norm(g).item()),
        "numel": int(g.numel()),
    }
    if PDE_PROFILE_ENABLE:
        report["pde_profile"] = pde_provider.profile.summary()

    print(
        f"[Wave1d-C dual hybrid] LBFGS gradient probe "
        f"(gradient-only accumulate / need_ops=False): "
        f"wall={wall_s:.3f}s grad_norm={report['grad_norm']:.6e} dim={report['numel']}"
    )
    if PDE_PROFILE_ENABLE:
        pde_provider.profile.print_report(
            prefix="[Wave1d-C dual hybrid] PDE profile during LBFGS gradient probe"
        )
        pde_provider.profile.reset()

    return report


class Wave1DPDEProvider(nestynet.adaptors.PDESegmentedAdaptor):
    def __init__(self, model: torch.nn.Module, *, mode: str = "wave"):
        super().__init__(
            model,
            n_collocation=N_COLLOCATION,
            n_bc=0,
            pde_weight=PDE_WEIGHT,
            bc_weight=0.0,
            dtype=dtype,
        )
        self.c = float(WAVE_SPEED)
        self.input_dim = 2
        self.mode = str(mode).strip().lower()
        if self.mode not in {"wave", "value"}:
            raise ValueError(f"Unsupported Wave1DPDEProvider mode {self.mode!r}.")
        self.skip_jac_sanity = True
        self.profile = PDEProfileRecorder(
            enabled=PDE_PROFILE_ENABLE,
            print_every=PDE_PROFILE_EVERY,
        )

    def prepare_epoch(self, epoch: int, *, device):
        super().prepare_epoch(epoch, device=device)
        self.profile.note_epoch(epoch, getattr(self, "_x", None))

    def build_cache(self, data=None, segments=None, **kw):
        with self.profile.track("build_cache"):
            cache = super().build_cache(data=data, segments=segments, **kw)
            if self.mode == "wave":
                self._set_wave_projection(cache["model_cache_pde"])
            return cache

    def pde_residual(self, x, model_cache):
        with self.profile.track("pde_residual"):
            del model_cache
            if self.mode == "value":
                return exact_solution(x) - self.Kern.forward(x)
            hess = self.Kern.grad_grad(x)
            u_xx = hess[:, :, 0, 0]
            u_tt = hess[:, :, 1, 1]
            return u_tt - (self.c ** 2) * u_xx

    def _pde_vjp(self, mc, w, out_dim=None):
        fn = self.Kern._get("grad_grad_analytic_vjp_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1DPDEProvider requires grad_grad_analytic_vjp_from_cache.")
        W = torch.zeros(
            w.size(0),
            w.size(1),
            self.input_dim,
            self.input_dim,
            device=w.device,
            dtype=w.dtype,
        )
        W[..., 0, 0] = -(self.c ** 2) * w
        W[..., 1, 1] = W[..., 1, 1] + w
        return fn(mc, W, out_dim=out_dim)

    def _pde_jvp(self, mc, v, out_dim=None):
        fn = self.Kern._get("grad_grad_analytic_jvp_from_cache")
        if not callable(fn):
            raise RuntimeError("Wave1DPDEProvider requires grad_grad_analytic_jvp_from_cache.")
        H = fn(mc, v, out_dim)
        if H.ndim == 4:
            return H[:, :, 1, 1] - (self.c ** 2) * H[:, :, 0, 0]
        if H.ndim == 3:
            return (H[:, 1, 1] - (self.c ** 2) * H[:, 0, 0]).unsqueeze(-1)
        if H.ndim == 2:
            return H
        raise RuntimeError(f"Unexpected Wave1D PDE JVP Hessian shape {tuple(H.shape)}")

    def _set_wave_projection(self, mc):
        x = mc["x"]
        w = torch.zeros(
            x.size(0),
            1,
            self.input_dim,
            self.input_dim,
            device=x.device,
            dtype=x.dtype,
        )
        w[..., 0, 0] = -(self.c ** 2)
        w[..., 1, 1] = 1.0
        mc["trace_projection"] = w

    def vjp(self, cache, v, out_dim=None):
        with self.profile.track("vjp"):
            if self.mode == "wave":
                return super().vjp(cache, v, out_dim=out_dim)
            if v is None:
                P = int(self.num_parameters())
                return torch.zeros(1, P, device=cache["x"].device, dtype=cache["x"].dtype)
            mc_pde = cache["model_cache_pde"]
            f_pde = mc_pde["f"]
            if f_pde.dim() == 1:
                Bp, Op = int(f_pde.shape[0]), 1
            elif f_pde.dim() == 2:
                Bp, Op = int(f_pde.shape[0]), int(f_pde.shape[1])
            else:
                raise RuntimeError(f"PDE 'f' bad shape {tuple(f_pde.shape)}")
            w_pde = v.reshape(-1).view(Bp, Op)
            if self.mode == "value":
                fn = self.Kern._get("analytic_vjp_from_cache")
                if not callable(fn):
                    raise RuntimeError("Wave1DPDEProvider value mode requires analytic_vjp_from_cache.")
                return -self.pde_weight * fn(mc_pde, w_pde, out_dim)
            return self.pde_weight * self._pde_vjp(mc_pde, w_pde, out_dim)

    def jvp(self, cache, v, out_dim=None):
        with self.profile.track("jvp"):
            if self.mode == "wave":
                return super().jvp(cache, v, out_dim=out_dim)
            if self.mode == "value":
                fn = self.Kern._get("analytic_jvp_from_cache")
                if not callable(fn):
                    raise RuntimeError("Wave1DPDEProvider value mode requires analytic_jvp_from_cache.")
                j_val = fn(cache["model_cache_pde"], v, out_dim)
                if j_val.ndim == 1:
                    return (-self.pde_weight * j_val).unsqueeze(-1)
                return -self.pde_weight * j_val
            j_pde = self._pde_jvp(cache["model_cache_pde"], v, out_dim)
            if j_pde.ndim == 1:
                return (self.pde_weight * j_pde).unsqueeze(-1)
            return self.pde_weight * j_pde

    def diag(self, cache, out_dim=None, **kw):
        with self.profile.track("diag"):
            if self.mode == "wave":
                return super().diag(cache, out_dim=out_dim, **kw)
            return self._diag_by_jvp(cache, out_dim)

    def dense(self, cache, out_dim=None, **kw):
        with self.profile.track("dense"):
            if self.mode == "wave":
                return super().dense(cache, out_dim=out_dim, **kw)
            return self._dense_by_jvp(cache, out_dim)


def setup(cfg=None, filepath: str | None = None):
    if filepath is None:
        filepath = DEFAULT_FILEPATH

    x_data, y_data, nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    nyvars = y_data.shape[1]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")
    print(f"Dataset: {filepath}")
    print(f"Inputs: {nxvars}, outputs: {nyvars}")
    print(f"PDE residual mode: {PDE_RESIDUAL_MODE}")
    if PDE_PROFILE_ENABLE:
        print(
            f"PDE profiling: enabled (every {PDE_PROFILE_EVERY} build_cache calls, "
            f"psutil={'yes' if psutil is not None else 'no'})"
        )
    if LBFGS_GRAD_PROBE_ENABLE:
        print("LBFGS gradient probe: enabled (exercises gradient-only accumulate / need_ops=False)")
    if BLOCK_AUDIT_ENABLE:
        print(f"Block audit: enabled (every {BLOCK_AUDIT_EVERY} epochs)")

    model1 = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        MID_DIM,
        nxvars,
        NUM_SEGMENTS,
        GMODEL_SCALE,
        dtype,
        device,
        seg_width=2,
    ).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(
        MODEL_BASE_NAME,
        nyvars,
        MID_DIM,
        NUM_SEGMENTS,
        GMODEL_SCALE,
        dtype,
        device,
    ).to(device).to(dtype)

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=NDATA_SELECT,
        ndata_select_val=NDATA_SELECT_VAL,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )
    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=NDATA_SELECT,
        ndata_select_val=NDATA_SELECT_VAL,
        Nxvars=nxvars,
        np_dtype=np_dtype,
    )

    datagen_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )
    datagen_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=BATCH_SIZE, shuffle=False, drop_last=True
    )

    print("Size of datasets: training:", len(dataset_train), "validation:", len(dataset_val))

    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
        model1,
        segments=torch.arange(NUM_SEGMENTS),
        block_size_target=None,
        shuffle_parameters=SHUFFLE_PARAMETERS,
    )
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(
        model2,
        segments=torch.arange(NUM_SEGMENTS),
        block_size_target=BLOCK_SIZE_TARGET,
        shuffle_parameters=SHUFFLE_PARAMETERS,
    )
    model = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    model.skip_jac_sanity = True
    params = list(model.parameters())
    pde_provider = Wave1DPDEProvider(model, mode=PDE_RESIDUAL_MODE)

    def data_factory(dataloader):
        adaptor = [model]

        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=adaptor,
                dataloader=dataloader,
                device=device,
            )

        return factory

    def pde_factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[pde_provider],
            dataloader=None,
            device=device,
        )

    residual_module_factories = [data_factory(datagen_train), pde_factory]
    residual_module_factories_val = [data_factory(datagen_val)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            max_iter=EPOCHS_LM,
            iter_info=10,
            chisq_tol=1.0e-14,
        )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg,
    )
    return lm_optimizer, model, datagen_train, datagen_val, device, pde_provider


def main() -> int:
    t0 = time.perf_counter()
    lm_optimizer, model, train_loader, val_loader, device, pde_provider = setup()
    lbfgs_gradient_probe = run_lbfgs_gradient_probe(lm_optimizer, pde_provider)

    training_losses = []
    validation_losses = []
    best_val_mse = float("inf")
    best_epoch = -1
    block_audit_history: list[dict[str, object]] = []
    colin_audit_history: list[dict[str, object]] = []

    for epoch in range(EPOCHS_LM + 1):
        loss, loss_val = lm_optimizer.step()
        loss_f = float(loss)
        loss_val_f = None if loss_val is None else float(loss_val)
        training_losses.append(loss_f)
        validation_losses.append(loss_val_f)

        train_mse = mean_loader_mse(model, train_loader, device)
        val_mse = mean_loader_mse(model, val_loader, device)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch

        if epoch % max(1, PRINT_EVERY) == 0:
            print(
                f"[Wave1d-C dual hybrid] epoch={epoch:4d} "
                f"chi2={loss_f:.6e} train_mse={train_mse:.6e} val_mse={val_mse:.6e}"
            )

        if BLOCK_AUDIT_ENABLE and (epoch % max(1, BLOCK_AUDIT_EVERY) == 0 or lm_optimizer.state["halt"]):
            audit = audit_dual_hybrid_blocks(
                model=model,
                loader=train_loader,
                pde_provider=pde_provider,
                device=device,
                lam=lm_optimizer.state.get("lam"),
            )
            audit["epoch"] = int(epoch)
            block_audit_history.append(audit)
            print_dual_hybrid_block_audit(epoch, audit)

        if COLIN_AUDIT_ENABLE and (epoch % max(1, COLIN_AUDIT_EVERY) == 0 or lm_optimizer.state["halt"]):
            colin = audit_dual_hybrid_colinearity(
                model=model,
                tau=COLIN_AUDIT_TAU,
                top_k=COLIN_AUDIT_TOPK,
            )
            colin["epoch"] = int(epoch)
            colin_audit_history.append(colin)
            print_dual_hybrid_colinearity_audit(epoch, colin)

        if lm_optimizer.state["halt"]:
            print(f"Training halted at epoch {epoch}")
            break

    grid = build_grid(device)
    derivative_metrics = evaluate_derivative_metrics(model, grid)
    final_train_mse = mean_loader_mse(model, train_loader, device)
    final_val_mse = mean_loader_mse(model, val_loader, device)
    wall_s = time.perf_counter() - t0
    pde_profile_summary = pde_provider.profile.summary()

    summary = {
        "case_name": "Wave1d-C-dual-hybrid",
        "dataset": DEFAULT_FILEPATH,
        "device": str(device),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "config": {
            "epochs_lm": EPOCHS_LM,
            "batch_size": BATCH_SIZE,
            "ndata_select": NDATA_SELECT,
            "ndata_select_val": NDATA_SELECT_VAL,
            "n_collocation": N_COLLOCATION,
            "pde_weight": PDE_WEIGHT,
            "pde_mode": PDE_RESIDUAL_MODE,
            "print_every": PRINT_EVERY,
            "model_base_name": MODEL_BASE_NAME,
            "num_segments": NUM_SEGMENTS,
            "mid_dim": MID_DIM,
            "gmodel_scale": GMODEL_SCALE,
            "target_val_mse": TARGET_VAL_MSE,
            "pde_profile_enable": PDE_PROFILE_ENABLE,
            "pde_profile_every": PDE_PROFILE_EVERY,
            "lbfgs_grad_probe_enable": LBFGS_GRAD_PROBE_ENABLE,
            "block_audit_enable": BLOCK_AUDIT_ENABLE,
            "block_audit_every": BLOCK_AUDIT_EVERY,
            "colin_audit_enable": COLIN_AUDIT_ENABLE,
            "colin_audit_every": COLIN_AUDIT_EVERY,
            "colin_audit_tau": COLIN_AUDIT_TAU,
            "colin_audit_top_k": COLIN_AUDIT_TOPK,
        },
        "metrics": {
            "final_train_mse": final_train_mse,
            "final_val_mse": final_val_mse,
            "best_val_mse": best_val_mse,
            "best_val_epoch": best_epoch,
            **derivative_metrics,
            "passes_target": bool(best_val_mse <= TARGET_VAL_MSE),
            "wall_s": wall_s,
        },
        "pde_profile": pde_profile_summary,
        "lbfgs_gradient_probe": lbfgs_gradient_probe,
        "block_audit_history": block_audit_history,
        "colin_audit_history": colin_audit_history,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    if PDE_PROFILE_ENABLE:
        pde_provider.profile.print_report()

    print(f"[Wave1d-C dual hybrid] final train MSE = {final_train_mse:.6e}")
    print(f"[Wave1d-C dual hybrid] final val   MSE = {final_val_mse:.6e}")
    print(f"[Wave1d-C dual hybrid] best  val   MSE = {best_val_mse:.6e} at epoch {best_epoch}")
    print(f"[Wave1d-C dual hybrid] grid rel L2 = {derivative_metrics['grid_rel_l2']:.6e}")
    print(f"[Wave1d-C dual hybrid] grid RMSE   = {derivative_metrics['grid_rmse']:.6e}")
    print(f"[Wave1d-C dual hybrid] du/dx RMSE  = {derivative_metrics['grid_du_dx_rmse']:.6e}")
    print(f"[Wave1d-C dual hybrid] du/dt RMSE  = {derivative_metrics['grid_du_dt_rmse']:.6e}")
    print(f"[Wave1d-C dual hybrid] dxx  RMSE   = {derivative_metrics['grid_du_dxx_rmse']:.6e}")
    print(f"[Wave1d-C dual hybrid] dtt  RMSE   = {derivative_metrics['grid_du_dtt_rmse']:.6e}")
    print(f"[Wave1d-C dual hybrid] PDE  RMSE   = {derivative_metrics['pde_rmse']:.6e}")
    print(f"[Wave1d-C dual hybrid] target met  = {best_val_mse <= TARGET_VAL_MSE}")
    print(f"[Wave1d-C dual hybrid] summary     = {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
