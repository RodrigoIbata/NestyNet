# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import gc
import importlib.util
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    num_segments: int
    steps: int
    seed: int


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def assert_local_nestynet(nestynet_module, root: Path) -> None:
    src = Path(nestynet_module.__file__).resolve()
    if not str(src).startswith(str(root)):
        raise RuntimeError(
            f"Refusing to run benchmarks with non-local nestynet import: {src} "
            f"(expected under {root})"
        )


def load_python_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def default_baseline_upgraded_variants(
    *,
    overrides_by_name: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = [
        {
            "name": "baseline_full",
            "acceptance_eval_mode": "full",
            "block_topology_cache_enable": False,
            "acceptance_loss_cache_enable": False,
            "acceptance_early_stop_enable": False,
            "acceptance_eval_reorder_enable": False,
            "acceptance_adaptive_batches_enable": False,
        },
        {
            "name": "upgraded_full",
            "acceptance_eval_mode": "full",
            "block_topology_cache_enable": True,
            "acceptance_loss_cache_enable": True,
            "acceptance_early_stop_enable": True,
            "acceptance_eval_reorder_enable": True,
            "acceptance_adaptive_batches_enable": False,
        },
        {
            "name": "baseline_staged",
            "acceptance_eval_mode": "staged",
            "block_topology_cache_enable": False,
            "acceptance_loss_cache_enable": False,
            "acceptance_early_stop_enable": False,
            "acceptance_eval_reorder_enable": False,
            "acceptance_adaptive_batches_enable": False,
        },
        {
            "name": "upgraded_staged",
            "acceptance_eval_mode": "staged",
            "block_topology_cache_enable": True,
            "acceptance_loss_cache_enable": True,
            "acceptance_early_stop_enable": True,
            "acceptance_eval_reorder_enable": True,
            "acceptance_adaptive_batches_enable": True,
        },
    ]
    if overrides_by_name:
        for variant in variants:
            extra = overrides_by_name.get(str(variant["name"]))
            if isinstance(extra, dict) and extra:
                variant.update(extra)
    return variants


def build_lm_config_from_variant(
    nestynet_module,
    variant: dict[str, Any],
    *,
    base_cfg_kwargs: dict[str, Any] | None = None,
):
    cfg_kwargs = dict(base_cfg_kwargs or {})
    for key, val in variant.items():
        if key in ("name", "label", "description"):
            continue
        cfg_kwargs[str(key)] = val
    return nestynet_module.optimizer.LMConfig(**cfg_kwargs)


def run_benchmark_cell(
    *,
    setup_fn: Callable[..., Any],
    case: BenchmarkCase,
    variant: dict[str, Any],
    cfg_builder: Callable[[dict[str, Any]], Any],
    set_case_context: Callable[[BenchmarkCase], None] | None = None,
    setup_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    set_seed(case.seed)
    if set_case_context is not None:
        set_case_context(case)

    cfg = cfg_builder(variant)
    opt = setup_fn(cfg=cfg, **dict(setup_kwargs or {}))
    start = time.perf_counter()
    loss = float("nan")
    loss_val = float("nan")
    steps_done = 0

    for _ in range(int(case.steps)):
        out = opt.step()
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            loss = float(out[0])
            loss_val = float(out[1])
        elif out is not None:
            loss = float(out)
        steps_done += 1
        if bool(getattr(opt, "state", {}).get("halt", False)):
            break

    elapsed = max(1e-12, time.perf_counter() - start)
    state = getattr(opt, "state", {})

    h_acc = int(state.get("acceptance_loss_cache_hits_total", 0))
    m_acc = int(state.get("acceptance_loss_cache_miss_total", 0))
    n_acc = h_acc + m_acc
    cache_hit_rate = (float(h_acc) / float(n_acc)) if n_acc > 0 else None

    row = {
        "case": case.name,
        "segments": int(case.num_segments),
        "steps_target": int(case.steps),
        "steps_done": int(steps_done),
        "variant": str(variant["name"]),
        "elapsed_s": float(elapsed),
        "sec_per_step": float(elapsed / max(1, steps_done)),
        "final_loss": float(loss),
        "final_val_loss": float(loss_val),
        "halted": bool(state.get("halt", False)),
        "iter": int(state.get("iter", 0)),
        "naccept": int(state.get("naccept", 0)),
        "naccept_lin": int(state.get("naccept_lin", 0)),
        "accept_stage_last": str(state.get("accept_stage_last", "")),
        "cache_hits_total": h_acc,
        "cache_miss_total": m_acc,
        "cache_hit_rate": cache_hit_rate,
        "early_stop_hits_total": int(state.get("acceptance_early_stop_hits_total", 0)),
        "reorder_changed_total": int(state.get("acceptance_eval_reorder_changed_total", 0)),
        "adaptive_updates_total": int(state.get("acceptance_adaptive_updates_total", 0)),
        "probe_batches_dyn_end": int(state.get("acceptance_probe_batches_dyn", 0)),
        "confirm_batches_dyn_end": int(state.get("acceptance_confirm_batches_dyn", 0)),
    }

    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def compute_baseline_upgraded_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case"]), {})[str(row["variant"])] = row

    out: list[dict[str, Any]] = []
    for case, table in by_case.items():
        bf = table.get("baseline_full")
        uf = table.get("upgraded_full")
        bs = table.get("baseline_staged")
        us = table.get("upgraded_staged")
        if bf is None or uf is None or bs is None or us is None:
            continue
        out.append(
            {
                "case": case,
                "speedup_full": float(bf["sec_per_step"]) / max(1e-12, float(uf["sec_per_step"])),
                "speedup_staged": float(bs["sec_per_step"]) / max(1e-12, float(us["sec_per_step"])),
                "loss_delta_full": float(uf["final_loss"]) - float(bf["final_loss"]),
                "loss_delta_staged": float(us["final_loss"]) - float(bs["final_loss"]),
                "val_loss_delta_full": float(uf["final_val_loss"]) - float(bf["final_val_loss"]),
                "val_loss_delta_staged": float(us["final_val_loss"]) - float(bs["final_val_loss"]),
            }
        )
    return out


def patch_large_case(
    cases: Sequence[BenchmarkCase],
    *,
    large_segments: int = 0,
    large_steps: int = 0,
    case_name: str = "large",
) -> list[BenchmarkCase]:
    if large_segments <= 0 and large_steps <= 0:
        return list(cases)

    patched: list[BenchmarkCase] = []
    for case in cases:
        if case.name != case_name:
            patched.append(case)
            continue
        seg = int(large_segments) if large_segments > 0 else int(case.num_segments)
        stp = int(large_steps) if large_steps > 0 else int(case.steps)
        patched.append(BenchmarkCase(case_name, num_segments=seg, steps=stp, seed=int(case.seed)))
    return patched


def emit_rows(
    rows: Sequence[dict[str, Any]],
    *,
    stream=None,
    prefix: str = "BENCH_ROW",
) -> None:
    out_stream = stream or sys.stdout
    for row in rows:
        out_stream.write(prefix + " " + json.dumps(row, sort_keys=True) + "\n")
        out_stream.flush()


def emit_payload(
    payload: dict[str, Any],
    *,
    stream=None,
    prefix: str = "BENCH_ALL",
) -> None:
    out_stream = stream or sys.stdout
    out_stream.write(prefix + " " + json.dumps(payload, sort_keys=True) + "\n")
    out_stream.flush()
