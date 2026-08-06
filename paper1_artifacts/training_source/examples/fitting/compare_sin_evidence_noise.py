# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer.evidence import EvidenceConfig


def _safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def sin1d_function(x: torch.Tensor) -> torch.Tensor:
    x1 = torch.as_tensor(x, dtype=dtype)
    if x1.ndim == 1:
        x1 = x1.unsqueeze(-1)
    return torch.sin(x1[:, :1])


def build_sin_noisy_split(
    *,
    seed: int,
    n_train: int,
    n_val: int,
    n_test: int,
    noise_std: float,
    batch_size: int,
):
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    def sample(n: int):
        x = 10.0 * torch.rand((int(n), 1), generator=g, dtype=dtype)
        y = sin1d_function(x)
        return x, y

    x_train, y_train_clean = sample(n_train)
    x_val, y_val_clean = sample(n_val)
    x_test, y_test_clean = sample(n_test)

    y_train_noisy = y_train_clean + float(noise_std) * torch.randn(y_train_clean.shape, generator=g, dtype=dtype)
    y_val_noisy = y_val_clean + float(noise_std) * torch.randn(y_val_clean.shape, generator=g, dtype=dtype)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train_noisy),
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_val, y_val_noisy),
        batch_size=int(batch_size),
        shuffle=False,
        drop_last=True,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "x_test": x_test,
        "y_test_clean": y_test_clean,
    }


def _collect_loader_data(loader, device: torch.device):
    xs, ys, sigmas = [], [], []
    any_sigma = False
    for batch in loader:
        if len(batch) == 2:
            x_b, y_b = batch
            sigma_b = None
        else:
            x_b, y_b, sigma_b = batch
        xs.append(torch.as_tensor(x_b, device=device, dtype=dtype))
        ys.append(torch.as_tensor(y_b, device=device, dtype=dtype))
        if sigma_b is None:
            sigmas.append(None)
        else:
            any_sigma = True
            sigmas.append(torch.as_tensor(sigma_b, device=device, dtype=dtype))
    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    sigma = None
    if any_sigma:
        sigma = torch.cat([torch.as_tensor(s, device=device, dtype=dtype) for s in sigmas if s is not None], dim=0)
    return x, y, sigma


def apply_canonical_init(
    *,
    model,
    opt,
    train_loader,
    device: torch.device,
    num_segments: int,
):
    target_model = getattr(model, "base_model", model)
    if not hasattr(target_model, "canonical_init_greedy"):
        raise AttributeError(f"{type(target_model).__name__} does not support canonical_init_greedy")
    x_train, y_train, y_sigma = _collect_loader_data(train_loader, device)
    active = list(range(int(num_segments)))
    canonical_info = target_model.canonical_init_greedy(
        x_train,
        y_train,
        y_sigma,
        segments=active,
        affine_first=True,
        ridge=1.0e-6,
        bias_mode="quantile",
        orthogonalize=True,
        update_seed=False,
        collect_metrics=True,
    )
    ctrl = getattr(opt, "evidence_controller", None)
    if ctrl is not None:
        ctrl.on_segments_initialized(active, canonical_info=canonical_info)
    if hasattr(opt, "soft_reset"):
        opt.soft_reset()
    opt.state["canonical_init_info"] = canonical_info
    return canonical_info


def build_optimizer(
    *,
    model,
    train_loader,
    val_loader,
    device: torch.device,
    num_segments: int,
    max_iter: int,
    lam0: float,
    method: str,
    observability_kwargs: dict[str, object] | None = None,
):
    params = list(model.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(int(num_segments)),
                block_size_target=None,
            )
            return nestynet.optimizer.ResidualsModule(
                [seg_adapt],
                dataloader=dataloader,
                device=device,
            )

        return factory

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=int(max_iter),
        lam0=float(lam0),
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        log_file="optimizer.log",
        **(observability_kwargs or {}),
    )

    opt_kwargs = {}
    method_name = str(method)
    if method_name != "baseline":
        evidence_cfg = EvidenceConfig(
            enabled=True,
            lambda_mean=1.0e-4,
            lambda_slope=1.0e-4,
            lambda_quad=0.0,
            segment_alpha_init=1.0e-6,
            prior_rel_scale=1.0,
            prior_abs_scale=1.0e-3,
            prior_anchor_mode="canonical",
            dense_logdet_max=2048,
            log_every_accepted=20,
            update_alpha_every_accepted=20,
            prune_enabled=False,
            activation_ranking_enabled=False,
        )
        if method_name == "evidence_prior_only":
            evidence_cfg.lambda_mean = 0.0
            evidence_cfg.lambda_slope = 0.0
            evidence_cfg.lambda_quad = 0.0
        elif method_name == "evidence_patch_only":
            evidence_cfg.segment_alpha_init = 1.0e-12
            evidence_cfg.alpha_min = 1.0e-12
            evidence_cfg.update_alpha_every_accepted = 0
            evidence_cfg.prior_abs_scale = 1.0e6
        elif method_name != "evidence_full":
            raise ValueError(f"Unsupported method={method_name!r}")
        opt_kwargs["evidence_cfg"] = evidence_cfg

    return nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        [seg_factory(train_loader)],
        residual_module_factories_val=[seg_factory(val_loader)],
        cfg=cfg,
        **opt_kwargs,
    )


def run_trial(
    *,
    method: str,
    init_seed: int,
    data_seed: int,
    noise_std: float,
    n_train: int,
    n_val: int,
    n_test: int,
    batch_size: int,
    num_segments: int,
    model_scale: float,
    max_iter: int,
    lam0: float,
    observability_kwargs: dict[str, object] | None = None,
):
    initialize_environment(seed=int(init_seed))
    device = torch.device("cpu")

    split = build_sin_noisy_split(
        seed=int(data_seed),
        n_train=int(n_train),
        n_val=int(n_val),
        n_test=int(n_test),
        noise_std=float(noise_std),
        batch_size=int(batch_size),
    )

    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        1,
        1,
        int(num_segments),
        float(model_scale),
        dtype,
        device,
    ).to(device).to(dtype)

    opt = build_optimizer(
        model=model,
        train_loader=split["train_loader"],
        val_loader=split["val_loader"],
        device=device,
        num_segments=int(num_segments),
        max_iter=int(max_iter),
        lam0=float(lam0),
        method=str(method),
        observability_kwargs=observability_kwargs,
    )
    canonical_info = apply_canonical_init(
        model=model,
        opt=opt,
        train_loader=split["train_loader"],
        device=device,
        num_segments=int(num_segments),
    )

    last = (None, None)
    t0 = time.time()
    while not opt.state["halt"]:
        last = opt.step()
    elapsed = time.time() - t0

    x_test = split["x_test"].to(device)
    y_test_clean = split["y_test_clean"].to(device)
    with torch.no_grad():
        pred_test = model(x_test)
        clean_test_mse = float(torch.mean((pred_test - y_test_clean) ** 2).item())

    evidence_metrics = opt.state.get("evidence_metrics", None)
    log_evidence = None if not isinstance(evidence_metrics, dict) else evidence_metrics.get("log_evidence", None)
    n_train_used = (len(split["train_loader"].dataset) // int(batch_size)) * int(batch_size)
    n_val_used = (len(split["val_loader"].dataset) // int(batch_size)) * int(batch_size)

    row = {
        "method": str(method),
        "init_seed": int(init_seed),
        "data_seed": int(data_seed),
        "noise_std": float(noise_std),
        "train_loss": None if last[0] is None else float(last[0]),
        "val_loss": None if last[1] is None else float(last[1]),
        "clean_test_mse": clean_test_mse,
        "elapsed_sec": float(elapsed),
        "log_evidence": None if log_evidence is None else float(log_evidence),
        "used_canonical_init": True,
        "exact_curvature_enabled": bool(getattr(opt, "exact_curvature_enable", False)),
        "exact_curvature_mode": getattr(opt, "exact_curvature_mode", None),
        "exact_curvature_last_reason": opt.state.get("exact_curvature_last_reason", None),
        "exact_curvature_assembled": None,
        "exact_curvature_provider_hits": None,
        "exact_curvature_local_norm": None,
        "exact_curvature_used": bool(opt.state.get("local_subspace_exact_correction_used", False)),
        "exact_curvature_correction_rank": int(opt.state.get("local_subspace_exact_correction_rank", 0) or 0),
        "exact_curvature_correction_norm": None,
        "observability_enabled": bool(getattr(opt, "observability_enable", False)),
        "observability_history_len": int(len(opt.state.get("observability_history", []) or [])),
        "observability_jsonl": opt.state.get("observability_jsonl", None),
    }
    exact_info = opt.state.get("exact_curvature_last_info", {}) or {}
    if isinstance(exact_info, dict) and exact_info:
        row["exact_curvature_assembled"] = bool(exact_info.get("used", False))
        row["exact_curvature_provider_hits"] = int(exact_info.get("provider_hits", 0) or 0)
        row["exact_curvature_local_norm"] = _safe_float(exact_info.get("local_norm", None))
    row["exact_curvature_correction_norm"] = _safe_float(opt.state.get("local_subspace_exact_correction_norm", None))
    obs_last = opt.state.get("observability_last", None)
    if isinstance(obs_last, dict):
        solve = obs_last.get("solve", {}) if isinstance(obs_last.get("solve"), dict) else {}
        evidence = obs_last.get("evidence", {}) if isinstance(obs_last.get("evidence"), dict) else {}
        exact = obs_last.get("exact_curvature", {}) if isinstance(obs_last.get("exact_curvature"), dict) else {}
        secant = obs_last.get("secant", {}) if isinstance(obs_last.get("secant"), dict) else {}
        row["obs_lm_strategy_last"] = solve.get("lm_strategy", None)
        row["obs_union_count_last"] = solve.get("union_count", None)
        row["obs_rho_hat_last"] = solve.get("rho_hat", None)
        row["obs_active_prior_blocks_last"] = evidence.get("active_prior_blocks", None)
        row["obs_exact_gate_reason_last"] = exact.get("gate_reason", None)
        row["obs_exact_assembled_last"] = exact.get("assembled", None)
        row["obs_exact_used_last"] = exact.get("used", None)
        row["obs_exact_provider_hits_last"] = exact.get("provider_hits", None)
        row["obs_exact_local_norm_last"] = _safe_float(exact.get("local_norm", None))
        row["obs_exact_correction_rank_last"] = exact.get("correction_rank", None)
        row["obs_exact_correction_norm_last"] = _safe_float(exact.get("correction_norm", None))
        row["obs_secant_mismatch_last"] = secant.get("global_mismatch", None)
        row["obs_secant_cosine_last"] = secant.get("global_cosine", None)
        row["obs_secant_segment_count_last"] = secant.get("segment_count", None)
        top_sec = secant.get("top_segments", []) if isinstance(secant.get("top_segments", []), list) else []
        if top_sec and isinstance(top_sec[0], dict):
            row["obs_secant_top_segment_last"] = top_sec[0].get("segment", None)
            row["obs_secant_top_mismatch_last"] = top_sec[0].get("mismatch", None)
    metrics = canonical_info.get("_canonical_metrics", {}) if isinstance(canonical_info, dict) else {}
    if isinstance(metrics, dict):
        row["canonical_delta_total"] = float(metrics.get("delta_total", 0.0) or 0.0)

    if method == "baseline":
        if last[0] is not None:
            row["train_data_mean_loss"] = float(last[0])
            row["train_data_sum_loss"] = float(last[0]) * float(max(1, n_train_used))
        if last[1] is not None:
            row["val_data_mean_loss"] = float(last[1])
            row["val_data_sum_loss"] = float(last[1]) * float(max(1, n_val_used))
    else:
        ctrl = getattr(opt, "evidence_controller", None)
        if ctrl is not None:
            try:
                terms = ctrl.objective_terms()
                row["train_data_sum_loss"] = float(terms["chisq_data"])
                row["train_data_mean_loss"] = float(terms["chisq_data_mean"])
                row["train_patch_energy"] = float(terms["patch_energy_total"])
                row["train_prior_quad"] = float(terms["prior_quad"])
                row["train_aug_objective_sum"] = float(terms["objective_sum"])
            except Exception:
                pass
        if last[1] is not None:
            row["val_data_sum_loss"] = float(last[1])
            row["val_data_mean_loss"] = float(last[1]) / float(max(1, n_val_used))

    return row


def summarize(results: list[dict]) -> list[dict]:
    def _median(vals: list[float]) -> float:
        xs = sorted(float(v) for v in vals)
        n = len(xs)
        if n == 0:
            return float("nan")
        mid = n // 2
        if n % 2:
            return float(xs[mid])
        return float(0.5 * (xs[mid - 1] + xs[mid]))

    buckets: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for row in results:
        buckets[(float(row["noise_std"]), str(row["method"]))].append(row)

    summary = []
    method_summary: dict[tuple[float, str], dict[str, float]] = {}
    for (noise_std, method), rows in sorted(buckets.items()):
        vals = [float(row["clean_test_mse"]) for row in rows]
        times = [float(row["elapsed_sec"]) for row in rows]
        mean = sum(vals) / len(vals)
        mean_time = sum(times) / len(times)
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)
        method_summary[(float(noise_std), str(method))] = {
            "mean_clean_test_mse": float(mean),
            "mean_elapsed_sec": float(mean_time),
        }
        summary.append(
            {
                "summary_kind": "method",
                "noise_std": float(noise_std),
                "method": str(method),
                "n": int(len(vals)),
                "mean_clean_test_mse": float(mean),
                "median_clean_test_mse": float(_median(vals)),
                "std_clean_test_mse": float(var ** 0.5),
                "min_clean_test_mse": float(min(vals)),
                "max_clean_test_mse": float(max(vals)),
                "mean_elapsed_sec": float(mean_time),
            }
        )

    paired: dict[tuple[float, int, int], dict[str, dict]] = defaultdict(dict)
    for row in results:
        key = (float(row["noise_std"]), int(row["init_seed"]), int(row["data_seed"]))
        paired[key][str(row["method"])] = row

    pair_groups = _pairwise_rows(paired)
    for (noise_std, method), rows in sorted(pair_groups.items()):
        deltas = [float(row["delta_clean_test_mse"]) for row in rows]
        ratios = [float(row["ratio_clean_test_mse"]) for row in rows if math.isfinite(float(row["ratio_clean_test_mse"]))]
        speed = [float(row["candidate_over_baseline_time_ratio"]) for row in rows if math.isfinite(float(row["candidate_over_baseline_time_ratio"]))]
        wins_candidate = sum(1 for row in rows if row["winner"] == method)
        wins_baseline = sum(1 for row in rows if row["winner"] == "baseline")
        ties = sum(1 for row in rows if row["winner"] == "tie")
        base_summary = method_summary.get((float(noise_std), "baseline"), {})
        cand_summary = method_summary.get((float(noise_std), str(method)), {})
        base_mean_mse = float(base_summary.get("mean_clean_test_mse", float("nan")))
        cand_mean_mse = float(cand_summary.get("mean_clean_test_mse", float("nan")))
        base_mean_time = float(base_summary.get("mean_elapsed_sec", float("nan")))
        cand_mean_time = float(cand_summary.get("mean_elapsed_sec", float("nan")))
        ratio_of_mean_mse = float(cand_mean_mse / base_mean_mse) if base_mean_mse > 0.0 and math.isfinite(base_mean_mse) else float("nan")
        ratio_of_mean_time = float(cand_mean_time / base_mean_time) if base_mean_time > 0.0 and math.isfinite(base_mean_time) else float("nan")
        mean_pairwise_ratio = float(sum(ratios) / len(ratios)) if ratios else float("nan")
        median_pairwise_ratio = float(_median(ratios)) if ratios else float("nan")
        mean_pairwise_time_ratio = float(sum(speed) / len(speed)) if speed else float("nan")
        summary.append(
            {
                "summary_kind": "paired",
                "noise_std": float(noise_std),
                "method": str(method),
                "n_pairs": int(len(rows)),
                "candidate_wins": int(wins_candidate),
                "baseline_wins": int(wins_baseline),
                "ties": int(ties),
                "mean_delta_clean_test_mse": float(sum(deltas) / len(deltas)),
                "median_delta_clean_test_mse": float(_median(deltas)),
                "ratio_of_mean_clean_test_mse": ratio_of_mean_mse,
                "mean_pairwise_ratio_clean_test_mse": mean_pairwise_ratio,
                "median_pairwise_ratio_clean_test_mse": median_pairwise_ratio,
                "mean_ratio_clean_test_mse": mean_pairwise_ratio,
                "median_ratio_clean_test_mse": median_pairwise_ratio,
                "ratio_of_mean_elapsed_sec": ratio_of_mean_time,
                "mean_candidate_over_baseline_time_ratio": mean_pairwise_time_ratio,
            }
        )
    return summary


def _pairwise_rows(paired: dict[tuple[float, int, int], dict[str, dict]]) -> dict[tuple[float, str], list[dict]]:
    out: dict[tuple[float, str], list[dict]] = defaultdict(list)
    for (noise_std, init_seed, data_seed), pair in sorted(paired.items()):
        base = pair.get("baseline", None)
        if base is None:
            continue
        base_mse = float(base["clean_test_mse"])
        for method, cand in sorted(pair.items()):
            if method == "baseline":
                continue
            cand_mse = float(cand["clean_test_mse"])
            delta = cand_mse - base_mse
            ratio = float(cand_mse / base_mse) if base_mse > 0.0 else float("inf")
            speed_ratio = float(cand["elapsed_sec"] / base["elapsed_sec"]) if float(base["elapsed_sec"]) > 0.0 else float("inf")
            winner = "tie"
            if delta < 0.0:
                winner = str(method)
            elif delta > 0.0:
                winner = "baseline"
            out[(float(noise_std), str(method))].append(
                {
                    "summary_kind": "pair",
                    "noise_std": float(noise_std),
                    "method": str(method),
                    "init_seed": int(init_seed),
                    "data_seed": int(data_seed),
                    "baseline_clean_test_mse": base_mse,
                    "candidate_clean_test_mse": cand_mse,
                    "delta_clean_test_mse": float(delta),
                    "ratio_clean_test_mse": ratio,
                    "candidate_over_baseline_time_ratio": speed_ratio,
                    "winner": winner,
                }
            )
    return out


def pairwise_rows(results: list[dict]) -> list[dict]:
    paired: dict[tuple[float, int, int], dict[str, dict]] = defaultdict(dict)
    for row in results:
        key = (float(row["noise_std"]), int(row["init_seed"]), int(row["data_seed"]))
        paired[key][str(row["method"])] = row

    out: list[dict] = []
    for rows in _pairwise_rows(paired).values():
        out.extend(rows)
    return out


def main():
    parser = argparse.ArgumentParser(description="Compare baseline LM vs evidence whitening on noisy 1D sin(x) data.")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=[0.1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["baseline", "evidence_full"],
        choices=["baseline", "evidence_full", "evidence_prior_only", "evidence_patch_only"],
    )
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--num-segments", type=int, default=20)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--lam0", type=float, default=1.0e2)
    parser.add_argument(
        "--observability",
        action="store_true",
        help="Enable structured optimizer observability for each trial.",
    )
    parser.add_argument("--observability-every", type=int, default=1)
    parser.add_argument("--observability-history-max", type=int, default=512)
    parser.add_argument(
        "--observability-jsonl-dir",
        type=str,
        default=None,
        help="Optional directory for per-trial JSONL telemetry files.",
    )
    args = parser.parse_args()

    results: list[dict] = []
    for noise_std in args.noise_levels:
        for seed in args.seeds:
            for method in args.methods:
                observability_kwargs: dict[str, object] | None = None
                if args.observability:
                    observability_kwargs = {
                        "observability_enable": True,
                        "observability_every": int(args.observability_every),
                        "observability_history_max": int(args.observability_history_max),
                    }
                    if args.observability_jsonl_dir:
                        os.makedirs(args.observability_jsonl_dir, exist_ok=True)
                        observability_kwargs["observability_jsonl"] = os.path.join(
                            str(args.observability_jsonl_dir),
                            f"sin1d_{method}_noise{float(noise_std):.6g}_seed{int(seed)}.jsonl",
                        )
                row = run_trial(
                    method=str(method),
                    init_seed=int(seed),
                    data_seed=1000 + int(seed),
                    noise_std=float(noise_std),
                    n_train=int(args.n_train),
                    n_val=int(args.n_val),
                    n_test=int(args.n_test),
                    batch_size=int(args.batch_size),
                    num_segments=int(args.num_segments),
                    model_scale=float(args.model_scale),
                    max_iter=int(args.max_iter),
                    lam0=float(args.lam0),
                    observability_kwargs=observability_kwargs,
                )
                results.append(row)
                print(json.dumps(row, sort_keys=True))

    summary_rows = summarize(results)
    print("\nSUMMARY_METHOD")
    for row in summary_rows:
        if row.get("summary_kind") == "method":
            print(json.dumps(row, sort_keys=True))

    print("\nSUMMARY_PAIRED")
    for row in summary_rows:
        if row.get("summary_kind") == "paired":
            print(json.dumps(row, sort_keys=True))

    print("\nPAIRWISE")
    for row in pairwise_rows(results):
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
