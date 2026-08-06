# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Benchmark the generic exact projected-trace path for LagrangianStepAdaptor.

This script intentionally uses a plain scalar G_Model-backed SegmentedAdaptor as
the learned Lagrangian, so it exercises the real exact fast path rather than a
custom wrapper fallback.

It reports:
- stage-level projected trace timings
- multi-stage dynamics projected trace timings
- warm-cache and cold end-to-end timings
- reference agreement against an external autograd construction

Environment knobs:
- LPTB_DEVICE=auto|cpu|cuda
- LPTB_DIMS=1,2
- LPTB_STAGE_BATCH=128
- LPTB_DYN_BATCH=16
- LPTB_NUM_SEGMENTS=16
- LPTB_DYN_STEPS=8
- LPTB_DT=1e-2
- LPTB_MODEL_SCALE=0.1
- LPTB_WARM_REPEATS=3
- LPTB_WARMUP=1
- LPTB_REF_REPEATS=1
- LPTB_JSON_PATH=/tmp/lagrangian_projected_trace_benchmark.json
"""

import json
import os
import time
import warnings

import torch

import nestynet
from nestynet.adaptors import DynamicsSequentialAdaptor, LagrangianStepAdaptor, SegmentedAdaptor

torch.set_default_dtype(torch.float64)
warnings.filterwarnings("ignore", message=".*projected-trace fast path unavailable.*")


def _env_int(name, default):
    return int(os.environ.get(name, str(default)))


def _env_float(name, default):
    return float(os.environ.get(name, str(default)))


def _env_int_list(name, default):
    raw = os.environ.get(name, default)
    return [int(tok.strip()) for tok in raw.split(",") if tok.strip()]


def _select_device():
    raw = os.environ.get("LPTB_DEVICE", "auto").strip().lower()
    if raw == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if raw == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("LPTB_DEVICE=cuda requested, but CUDA is unavailable")
    return torch.device(raw)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_call(fn, repeats, *, warmup, device):
    out = None
    for _ in range(max(0, warmup)):
        out = fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(max(1, repeats)):
        out = fn()
    _sync(device)
    return out, (time.perf_counter() - t0) / max(1, repeats)


def _symmetrize(W):
    return 0.5 * (W + W.transpose(-1, -2))


def _error_metrics(approx, ref):
    diff = approx - ref
    abs_max = diff.abs().max().item()
    abs_mean = diff.abs().mean().item()
    ref_abs_max = ref.abs().max().clamp_min(1e-300)
    ref_abs_mean = ref.abs().mean().clamp_min(1e-300)
    rel_max = (diff.abs().max() / ref_abs_max).item()
    rel_mean = (diff.abs().mean() / ref_abs_mean).item()
    return {
        "abs_max": abs_max,
        "abs_mean": abs_mean,
        "rel_max": rel_max,
        "rel_mean": rel_mean,
    }


def _true_step(z, k, dt):
    d = z.shape[1] // 2
    q, v = z[:, :d], z[:, d:]
    acc = -q * k.view(1, d)
    v_n = v + dt * acc
    q_n = q + dt * v_n
    return torch.cat((q_n, v_n), dim=1)


def _probe_states(batch_size, d, dt, *, device):
    torch.manual_seed(1234 + d + batch_size)
    z = 1.2 * torch.randn(batch_size, 2 * d, dtype=torch.float64, device=device)
    k = torch.linspace(1.0, 1.0 + 0.5 * (d - 1), d, dtype=torch.float64, device=device)
    states = [z]
    for _ in range(3):
        z = _true_step(z, k, dt)
        states.append(z)
    return torch.cat(states, dim=0)


def _projected_trace_graph(model, z, Q):
    with torch.enable_grad():
        z_req = z.detach().requires_grad_(True)
        f = model(z_req)
        rows = []
        for out_dim in range(f.shape[1]):
            g = torch.autograd.grad(
                f[:, out_dim].sum(),
                z_req,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if g is None:
                g = torch.zeros_like(z_req)
            F = torch.einsum("bji,bj->bi", Q[:, out_dim], g)
            div_terms = []
            for i in range(z.shape[1]):
                dFi = torch.autograd.grad(
                    F[:, i].sum(),
                    z_req,
                    create_graph=False,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if dFi is None:
                    dFi = torch.zeros_like(z_req)
                div_terms.append(dFi[:, i])
            rows.append(torch.stack(div_terms, dim=-1).sum(-1))
        return torch.stack(rows, dim=1)


def _make_stage(d, *, num_segments, model_scale, dt, device):
    torch.manual_seed(9000 + d)
    net = nestynet.nets.NestyNet_Model(
        "G_Model",
        Nout_size=1,
        Nx_size=2 * d,
        num_segments=num_segments,
        model_scale=model_scale,
        dtype=torch.float64,
        device=device,
    ).to(device)
    lag = SegmentedAdaptor(net, segments=torch.arange(num_segments, device=device))
    return LagrangianStepAdaptor(
        lag,
        h=dt,
        trainable=True,
        add_kinetic_energy=False,
        reg_M=0.0,
        reg_Hvq=0.0,
    )


def _make_dynamics_from_lagrangian(lag, *, dt, n_steps, disable_stage_fastpath):
    stages = []
    for i in range(n_steps):
        st = LagrangianStepAdaptor(
            lag,
            h=dt,
            trainable=(i == 0),
            add_kinetic_energy=False,
            reg_M=0.0,
            reg_Hvq=0.0,
        )
        if disable_stage_fastpath:
            st.weighted_trace_hessians_from_cache = None
            st.grad_grad_trace_from_cache = None
        stages.append(st)
    return DynamicsSequentialAdaptor(*stages)


def _stage_fallback_from_cache(step, cache, W):
    H = step._state_output_hessians_from_cache(cache)
    return (H * W).sum(dim=(-1, -2))


def _stage_exact_cold(step, z, y0, W):
    cache = step.build_cache((z, y0))
    cache["trace_projection"] = W
    return step.grad_grad_trace_from_cache(cache, out_dim=None)


def _stage_fallback_cold(step, z, y0, W):
    cache = step.build_cache((z, y0))
    cache["trace_projection"] = W
    return _stage_fallback_from_cache(step, cache, W)


def _dyn_exact_cold(dyn, z, y0, W):
    cache = dyn.build_cache((z, y0))
    cache["trace_projection"] = W
    return dyn.grad_grad_trace_from_cache(cache, out_dim=None)


def _dyn_fallback_cold(dyn, z, y0, W):
    cache = dyn.build_cache((z, y0))
    cache["trace_projection"] = W
    return dyn.grad_grad_trace_from_cache(cache, out_dim=None)


def _benchmark_stage(d, cfg):
    step = _make_stage(
        d,
        num_segments=cfg["num_segments"],
        model_scale=cfg["model_scale"],
        dt=cfg["dt"],
        device=cfg["device"],
    )
    z = _probe_states(cfg["stage_batch"], d, cfg["dt"], device=cfg["device"])
    y0 = torch.zeros_like(z)
    torch.manual_seed(2000 + d)
    W = _symmetrize(
        torch.randn(z.shape[0], z.shape[1], z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)
    )

    cache_exact = step.build_cache((z, y0))
    cache_exact["trace_projection"] = W
    cache_fallback = step.build_cache((z, y0))
    cache_fallback["trace_projection"] = W

    ref, t_ref = _time_call(
        lambda: _projected_trace_graph(step, z, W),
        cfg["ref_repeats"],
        warmup=0,
        device=cfg["device"],
    )
    exact_warm, t_exact_warm = _time_call(
        lambda: step.grad_grad_trace_from_cache(cache_exact, out_dim=None),
        cfg["warm_repeats"],
        warmup=cfg["warmup"],
        device=cfg["device"],
    )
    fallback_warm, t_fallback_warm = _time_call(
        lambda: _stage_fallback_from_cache(step, cache_fallback, W),
        cfg["warm_repeats"],
        warmup=cfg["warmup"],
        device=cfg["device"],
    )
    exact_cold, t_exact_cold = _time_call(
        lambda: _stage_exact_cold(step, z, y0, W),
        1,
        warmup=0,
        device=cfg["device"],
    )
    fallback_cold, t_fallback_cold = _time_call(
        lambda: _stage_fallback_cold(step, z, y0, W),
        1,
        warmup=0,
        device=cfg["device"],
    )
    exact_err = _error_metrics(exact_warm, ref)
    fallback_err = _error_metrics(fallback_warm, ref)

    return {
        "kind": "stage",
        "d": d,
        "batch": cfg["stage_batch"],
        "outputs": int(z.shape[1]),
        "exact_active": bool(step._has_exact_stage_trace()),
        "exact_warm_ms": 1e3 * t_exact_warm,
        "exact_cold_ms": 1e3 * t_exact_cold,
        "fallback_warm_ms": 1e3 * t_fallback_warm,
        "fallback_cold_ms": 1e3 * t_fallback_cold,
        "autograd_ms": 1e3 * t_ref,
        "exact_warm_speedup_vs_autograd": t_ref / max(t_exact_warm, 1e-16),
        "exact_cold_speedup_vs_autograd": t_ref / max(t_exact_cold, 1e-16),
        "fallback_warm_speedup_vs_autograd": t_ref / max(t_fallback_warm, 1e-16),
        "fallback_cold_speedup_vs_autograd": t_ref / max(t_fallback_cold, 1e-16),
        "exact_abs_max_err": exact_err["abs_max"],
        "exact_abs_mean_err": exact_err["abs_mean"],
        "exact_rel_max_err": exact_err["rel_max"],
        "exact_rel_mean_err": exact_err["rel_mean"],
        "fallback_abs_max_err": fallback_err["abs_max"],
        "fallback_abs_mean_err": fallback_err["abs_mean"],
        "fallback_rel_max_err": fallback_err["rel_max"],
        "fallback_rel_mean_err": fallback_err["rel_mean"],
    }


def _benchmark_dynamics(d, cfg):
    step = _make_stage(
        d,
        num_segments=cfg["num_segments"],
        model_scale=cfg["model_scale"],
        dt=cfg["dt"],
        device=cfg["device"],
    )
    lag = step.lagrangian
    dyn = _make_dynamics_from_lagrangian(
        lag, dt=cfg["dt"], n_steps=cfg["dyn_steps"], disable_stage_fastpath=False
    ).to(cfg["device"])
    dyn_fallback = _make_dynamics_from_lagrangian(
        lag, dt=cfg["dt"], n_steps=cfg["dyn_steps"], disable_stage_fastpath=True
    ).to(cfg["device"])

    z = _probe_states(cfg["dyn_batch"], d, cfg["dt"], device=cfg["device"])
    torch.manual_seed(4000 + d)
    W = _symmetrize(
        torch.randn(z.shape[0], z.shape[1], z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)
    )
    y0 = torch.zeros_like(dyn(z))

    cache_exact = dyn.build_cache((z, y0))
    cache_exact["trace_projection"] = W
    cache_fallback = dyn_fallback.build_cache((z, y0))
    cache_fallback["trace_projection"] = W

    ref, t_ref = _time_call(
        lambda: _projected_trace_graph(dyn, z, W),
        cfg["ref_repeats"],
        warmup=0,
        device=cfg["device"],
    )
    exact_warm, t_exact_warm = _time_call(
        lambda: dyn.grad_grad_trace_from_cache(cache_exact, out_dim=None),
        max(1, cfg["warm_repeats"] - 1),
        warmup=cfg["warmup"],
        device=cfg["device"],
    )
    fallback_warm, t_fallback_warm = _time_call(
        lambda: dyn_fallback.grad_grad_trace_from_cache(cache_fallback, out_dim=None),
        1,
        warmup=0,
        device=cfg["device"],
    )
    exact_cold, t_exact_cold = _time_call(
        lambda: _dyn_exact_cold(dyn, z, y0, W),
        1,
        warmup=0,
        device=cfg["device"],
    )
    fallback_cold, t_fallback_cold = _time_call(
        lambda: _dyn_fallback_cold(dyn_fallback, z, y0, W),
        1,
        warmup=0,
        device=cfg["device"],
    )
    exact_err = _error_metrics(exact_warm, ref)
    fallback_err = _error_metrics(fallback_warm, ref)

    return {
        "kind": "dyn",
        "d": d,
        "batch": cfg["dyn_batch"],
        "steps": cfg["dyn_steps"],
        "outputs": int(z.shape[1]),
        "exact_warm_ms": 1e3 * t_exact_warm,
        "exact_cold_ms": 1e3 * t_exact_cold,
        "fallback_warm_ms": 1e3 * t_fallback_warm,
        "fallback_cold_ms": 1e3 * t_fallback_cold,
        "autograd_ms": 1e3 * t_ref,
        "exact_warm_speedup_vs_autograd": t_ref / max(t_exact_warm, 1e-16),
        "exact_cold_speedup_vs_autograd": t_ref / max(t_exact_cold, 1e-16),
        "fallback_warm_speedup_vs_autograd": t_ref / max(t_fallback_warm, 1e-16),
        "fallback_cold_speedup_vs_autograd": t_ref / max(t_fallback_cold, 1e-16),
        "exact_abs_max_err": exact_err["abs_max"],
        "exact_abs_mean_err": exact_err["abs_mean"],
        "exact_rel_max_err": exact_err["rel_max"],
        "exact_rel_mean_err": exact_err["rel_mean"],
        "fallback_abs_max_err": fallback_err["abs_max"],
        "fallback_abs_mean_err": fallback_err["abs_mean"],
        "fallback_rel_max_err": fallback_err["rel_max"],
        "fallback_rel_mean_err": fallback_err["rel_mean"],
    }


def _print_section(title, rows):
    print(title)
    print("-" * len(title))
    for row in rows:
        print(
            f"d={row['d']:>2}  B={row['batch']:>4}  O={row['outputs']:>2}"
            + (f"  steps={row['steps']:>2}" if "steps" in row else "")
        )
        print(
            f"  exact:    warm={row['exact_warm_ms']:.2f} ms  cold={row['exact_cold_ms']:.2f} ms  "
            f"speedup(warm)={row['exact_warm_speedup_vs_autograd']:.2f}x"
        )
        print(
            f"  fallback: warm={row['fallback_warm_ms']:.2f} ms  cold={row['fallback_cold_ms']:.2f} ms  "
            f"speedup(warm)={row['fallback_warm_speedup_vs_autograd']:.2f}x"
        )
        print(
            f"  autograd: {row['autograd_ms']:.2f} ms  "
            f"|err_exact|max={row['exact_abs_max_err']:.3e}  "
            f"rel={row['exact_rel_max_err']:.3e}"
        )
        print(
            f"  error mean: exact={row['exact_abs_mean_err']:.3e} (rel={row['exact_rel_mean_err']:.3e})  "
            f"fallback={row['fallback_abs_mean_err']:.3e} (rel={row['fallback_rel_mean_err']:.3e})"
        )


def main():
    cfg = {
        "device": _select_device(),
        "dims": _env_int_list("LPTB_DIMS", "1,2"),
        "stage_batch": _env_int("LPTB_STAGE_BATCH", 128),
        "dyn_batch": _env_int("LPTB_DYN_BATCH", 16),
        "num_segments": _env_int("LPTB_NUM_SEGMENTS", 16),
        "dyn_steps": _env_int("LPTB_DYN_STEPS", 8),
        "dt": _env_float("LPTB_DT", 1e-2),
        "model_scale": _env_float("LPTB_MODEL_SCALE", 0.1),
        "warm_repeats": _env_int("LPTB_WARM_REPEATS", 3),
        "warmup": _env_int("LPTB_WARMUP", 1),
        "ref_repeats": _env_int("LPTB_REF_REPEATS", 1),
        "json_path": os.environ.get("LPTB_JSON_PATH", "").strip(),
    }

    print(f"device = {cfg['device']}")
    print(f"dims = {cfg['dims']}")
    print(f"num_segments = {cfg['num_segments']}")
    print(f"dt = {cfg['dt']}")
    print(f"stage_batch = {cfg['stage_batch']}")
    print(f"dyn_batch = {cfg['dyn_batch']}")
    print(f"dyn_steps = {cfg['dyn_steps']}")
    print("")
    print("Notes:")
    print("- exact = current optimized projected-trace path")
    print("- fallback(stage) = full state-Hessian contraction diagnostic")
    print("- fallback(dynamics) = stage fast path disabled, wrapper falls back to autograd")
    print("- cold = build_cache plus projected-trace evaluation")
    print("- warm = reuse a built cache")
    print("")

    stage_rows = [_benchmark_stage(d, cfg) for d in cfg["dims"]]
    dyn_rows = [_benchmark_dynamics(d, cfg) for d in cfg["dims"]]

    _print_section("Stage Benchmark", stage_rows)
    print("")
    _print_section("Dynamics Benchmark", dyn_rows)

    if cfg["json_path"]:
        payload = {"config": {k: v for k, v in cfg.items() if k != "device"}, "device": str(cfg["device"]),
                   "stage": stage_rows, "dynamics": dyn_rows}
        out_dir = os.path.dirname(cfg["json_path"])
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(cfg["json_path"], "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print("")
        print(f"Saved JSON summary: {cfg['json_path']}")


if __name__ == "__main__":
    main()
