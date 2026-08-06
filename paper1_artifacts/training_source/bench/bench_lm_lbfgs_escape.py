# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nestynet.adaptors.adaptors import AutogradAdaptor
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


class RosenbrockResiduals(nn.Module):
    """Classic Rosenbrock residual system: r=[10(y-x^2), 1-x]."""

    def __init__(self, init: torch.Tensor):
        super().__init__()
        self.p = nn.Parameter(init.clone())

    def forward(self, x_dummy: torch.Tensor) -> torch.Tensor:
        x, y = self.p[0], self.p[1]
        r = torch.stack((10.0 * (y - x * x), 1.0 - x))
        return r.unsqueeze(0).expand(x_dummy.shape[0], -1)


class PowellSingularResiduals(nn.Module):
    """Powell singular function as a residual vector in R^4."""

    def __init__(self, init: torch.Tensor):
        super().__init__()
        self.p = nn.Parameter(init.clone())

    def forward(self, x_dummy: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4 = self.p
        r1 = x1 + 10.0 * x2
        r2 = math.sqrt(5.0) * (x3 - x4)
        r3 = (x2 - 2.0 * x3) ** 2
        r4 = math.sqrt(10.0) * (x1 - x4) ** 2
        r = torch.stack((r1, r2, r3, r4))
        return r.unsqueeze(0).expand(x_dummy.shape[0], -1)


class BrownAlmostLinearResiduals(nn.Module):
    """Brown almost-linear function (n vars, n+1 residuals)."""

    def __init__(self, init: torch.Tensor):
        super().__init__()
        self.p = nn.Parameter(init.clone())

    def forward(self, x_dummy: torch.Tensor) -> torch.Tensor:
        n = self.p.numel()
        s = torch.sum(self.p)
        r_head = self.p + s - (n + 1.0)
        r_tail = torch.prod(self.p) - 1.0
        r = torch.cat((r_head, r_tail.unsqueeze(0)))
        return r.unsqueeze(0).expand(x_dummy.shape[0], -1)


class HelicalValleyResiduals(nn.Module):
    """Helical valley function as residuals in R^3."""

    def __init__(self, init: torch.Tensor):
        super().__init__()
        self.p = nn.Parameter(init.clone())

    def forward(self, x_dummy: torch.Tensor) -> torch.Tensor:
        x1, x2, x3 = self.p
        theta = torch.atan2(x2, x1) / (2.0 * math.pi)
        theta = torch.where(theta < 0.0, theta + 1.0, theta)
        r1 = 10.0 * (x3 - 10.0 * theta)
        r2 = 10.0 * (torch.sqrt(x1 * x1 + x2 * x2) - 1.0)
        r3 = x3
        r = torch.stack((r1, r2, r3))
        return r.unsqueeze(0).expand(x_dummy.shape[0], -1)


@dataclass(frozen=True)
class ProblemSpec:
    name: str
    short_name: str
    n_residuals: int
    tol_f_sq: float
    sample_init: Callable[[torch.Generator, torch.dtype], torch.Tensor]
    build_model: Callable[[torch.Tensor], nn.Module]


@dataclass
class RunOutcome:
    success: bool
    outer_iters: int
    final_loss: float
    rejects: int
    naccept: int
    naccept_lbfgs: int
    lbfgs_escape_attempts: int
    wall_s: float


def _make_loader(*, batch_size: int, outdim: int, dtype: torch.dtype, device: str) -> DataLoader:
    x = torch.zeros((batch_size, 1), dtype=dtype, device=device)
    y = torch.zeros((batch_size, outdim), dtype=dtype, device=device)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def _make_opt(model: nn.Module, dl: DataLoader, cfg: LMConfig) -> Predictive_LM_Optimizer:
    def rm_factory(opt):
        pr = AutogradAdaptor(model)
        return ResidualsModule([pr], dl, device=opt.device, can_cache=True)

    return Predictive_LM_Optimizer(model.parameters(), [rm_factory], cfg=cfg)


def _true_loss(opt: Predictive_LM_Optimizer) -> float:
    p = opt._flat_params().detach()
    return float(opt.accum_f_sq(opt.residual_modules, p).item())


def _sample_uniform(
    gen: torch.Generator, dtype: torch.dtype, lo: float, hi: float, shape: tuple[int, ...]
) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=gen, dtype=dtype)


def _build_problem_specs(brown_n: int) -> list[ProblemSpec]:
    def sample_rosen(g: torch.Generator, dt: torch.dtype) -> torch.Tensor:
        return torch.stack(
            (
                _sample_uniform(g, dt, -3.0, 3.0, (1,)).squeeze(0),
                _sample_uniform(g, dt, -2.0, 4.0, (1,)).squeeze(0),
            )
        )

    def sample_powell(g: torch.Generator, dt: torch.dtype) -> torch.Tensor:
        return _sample_uniform(g, dt, -4.0, 4.0, (4,))

    def sample_brown(g: torch.Generator, dt: torch.dtype) -> torch.Tensor:
        return _sample_uniform(g, dt, -2.0, 2.0, (brown_n,))

    def sample_helical(g: torch.Generator, dt: torch.dtype) -> torch.Tensor:
        for _ in range(32):
            p = torch.stack(
                (
                    _sample_uniform(g, dt, -2.0, 2.0, (1,)).squeeze(0),
                    _sample_uniform(g, dt, -2.0, 2.0, (1,)).squeeze(0),
                    _sample_uniform(g, dt, -1.0, 1.0, (1,)).squeeze(0),
                )
            )
            if float(torch.linalg.norm(p[:2])) > 0.1:
                return p
        return torch.tensor([1.0, 0.1, 0.0], dtype=dt)

    return [
        ProblemSpec(
            name="Rosenbrock (2D residual form)",
            short_name="Rosenbrock",
            n_residuals=2,
            tol_f_sq=1e-8,
            sample_init=sample_rosen,
            build_model=RosenbrockResiduals,
        ),
        ProblemSpec(
            name="Powell singular (4D)",
            short_name="Powell",
            n_residuals=4,
            tol_f_sq=1e-6,
            sample_init=sample_powell,
            build_model=PowellSingularResiduals,
        ),
        ProblemSpec(
            name=f"Brown almost-linear ({brown_n}D)",
            short_name="Brown",
            n_residuals=brown_n + 1,
            tol_f_sq=1e-15,
            sample_init=sample_brown,
            build_model=BrownAlmostLinearResiduals,
        ),
        ProblemSpec(
            name="Helical valley (3D)",
            short_name="Helical",
            n_residuals=3,
            tol_f_sq=1e-8,
            sample_init=sample_helical,
            build_model=HelicalValleyResiduals,
        ),
    ]


def _build_cfgs() -> tuple[LMConfig, LMConfig]:
    # Use optimizer defaults for all tests.
    # Only the LM-only baseline disables L-BFGS to provide a clean ablation.
    cfg_lm = LMConfig(lbfgs_escape_enable=False, lbfgs_warm_enable=False)
    cfg_hybrid = LMConfig()
    return cfg_lm, cfg_hybrid


def _run_once(
    problem: ProblemSpec,
    init: torch.Tensor,
    cfg: LMConfig,
    *,
    max_steps: int,
    batch_size: int,
    dtype: torch.dtype,
    device: str,
) -> RunOutcome:
    model = problem.build_model(init)
    dl = _make_loader(batch_size=batch_size, outdim=problem.n_residuals, dtype=dtype, device=device)
    opt = _make_opt(model, dl, cfg)

    success = False
    outer_iters = 0
    final_loss = _true_loss(opt)
    t0 = time.perf_counter()
    for k in range(1, max_steps + 1):
        opt.step()
        outer_iters = k
        final_loss = _true_loss(opt)
        if final_loss <= problem.tol_f_sq:
            success = True
            break
        if bool(opt.state.get("halt", False)):
            break
    wall_s = time.perf_counter() - t0

    naccept = int(opt.state.get("naccept", 0))
    return RunOutcome(
        success=success,
        outer_iters=outer_iters,
        final_loss=final_loss,
        rejects=max(0, outer_iters - naccept),
        naccept=naccept,
        naccept_lbfgs=int(opt.state.get("naccept_lbfgs", 0)),
        lbfgs_escape_attempts=int(opt.state.get("lbfgs_escape_attempts", 0)),
        wall_s=wall_s,
    )


def _median(values: list[float]) -> float | None:
    return float(median(values)) if values else None


def _fmt_float(x: float | None, fmt: str = ".2f") -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return format(x, fmt)


def _stats(rows: list[RunOutcome]) -> dict[str, float | None]:
    n = len(rows)
    success = [r for r in rows if r.success]
    rej_rate_pct = [
        100.0 * float(r.rejects) / float(max(1, r.outer_iters))
        for r in rows
    ]
    return {
        "n_runs": float(n),
        "success_rate_pct": 100.0 * (len(success) / max(1, n)),
        "median_iters_success": _median([float(r.outer_iters) for r in success]),
        "median_iters_all": _median([float(r.outer_iters) for r in rows]),
        "median_rejects": _median([float(r.rejects) for r in rows]),
        "median_reject_rate_pct": _median(rej_rate_pct),
        "median_loss": _median([r.final_loss for r in rows]),
        "median_time_ms": 1e3 * _median([r.wall_s for r in rows]),
    }


def _summarize(label: str, rows: list[RunOutcome]) -> str:
    s = _stats(rows)
    return (
        f"{label:<11} success={s['success_rate_pct']:5.1f}%"
        f"  med_iters(success)={_fmt_float(s['median_iters_success'], '.1f'):>5}"
        f"  med_iters(all)={_fmt_float(s['median_iters_all'], '.1f'):>5}"
        f"  med_rejects={_fmt_float(s['median_rejects'], '.1f'):>5}"
        f"  med_loss={float(s['median_loss']):.3e}"
        f"  med_time={_fmt_float(s['median_time_ms'], '.1f')}ms"
    )


def _plot_report(report: dict, out_path: str) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    problems = report["problems"]
    labels = [p["short_name"] for p in problems]
    x = np.arange(len(labels))
    width = 0.38

    succ_lm = np.array([p["lm"]["success_rate_pct"] for p in problems], dtype=float)
    succ_hy = np.array([p["hybrid"]["success_rate_pct"] for p in problems], dtype=float)
    iter_lm = np.array([p["lm"]["median_iters_all"] for p in problems], dtype=float)
    iter_hy = np.array([p["hybrid"]["median_iters_all"] for p in problems], dtype=float)
    rej_lm = np.array([p["lm"]["median_reject_rate_pct"] for p in problems], dtype=float)
    rej_hy = np.array([p["hybrid"]["median_reject_rate_pct"] for p in problems], dtype=float)
    fired = np.array([p["hybrid"]["lbfgs_fired_rate_pct"] for p in problems], dtype=float)
    rej_delta = np.array([p["comparison"]["rejects_avoided_net"] for p in problems], dtype=float)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    a = ax[0, 0]
    a.bar(x - width / 2, succ_lm, width, label="LM only", color="#4C78A8")
    a.bar(x + width / 2, succ_hy, width, label="LM+L-BFGS", color="#F58518")
    a.set_title("Success Rate (%)")
    a.set_ylim(0, 105)
    a.set_ylabel("Success rate (%)")
    a.set_xticks(x, labels)
    a.legend(loc="lower left")

    b = ax[0, 1]
    b.bar(x - width / 2, iter_lm, width, label="LM only", color="#4C78A8")
    b.bar(x + width / 2, iter_hy, width, label="LM+L-BFGS", color="#F58518")
    b.set_title("Median Outer Iterations (all runs)")
    b.set_ylabel("Outer iterations")
    b.set_xticks(x, labels)

    c = ax[1, 0]
    c.bar(x - width / 2, rej_lm, width, label="LM only", color="#4C78A8")
    c.bar(x + width / 2, rej_hy, width, label="LM+L-BFGS", color="#F58518")
    c.set_title("Median Rejection Rate (%)")
    c.set_xticks(x, labels)
    c.set_ylim(0, 105)
    c.set_ylabel("Rejection rate (%)")

    d = ax[1, 1]
    d.bar(x, fired, width=0.5, color="#54A24B", label="L-BFGS fired rate (%)")
    d.set_ylim(0, 105)
    d.set_title("L-BFGS Activation and Net Rejections Avoided")
    d.set_xticks(x, labels)
    d.set_ylabel("Fired rate (%)")
    d2 = d.twinx()
    d2.plot(x, rej_delta, color="#E45756", marker="o", linewidth=2.0, label="Net rejects avoided")
    d2.axhline(0.0, color="#777777", linewidth=1.0, linestyle="--")
    d2.set_ylabel("Net rejects avoided")
    h1, l1 = d.get_legend_handles_labels()
    h2, l2 = d2.get_legend_handles_labels()
    d.legend(h1 + h2, l1 + l2, loc="lower right")

    # meta = report["meta"]
    # fig.suptitle(
    #     "LM vs LM+L-BFGS Mini-Suite"
    #     f" | n_inits={meta['n_inits']} | max_steps={meta['max_steps']} | seed={meta['seed']} | cfg=optimizer-defaults",
    #     fontsize=12,
    # )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_suite(args: argparse.Namespace) -> dict:
    os.environ.setdefault("NESTYNET_JAC_SANITY", "0")

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    cfg_lm, cfg_hybrid = _build_cfgs()
    problems = _build_problem_specs(brown_n=args.brown_n)

    all_lm: list[RunOutcome] = []
    all_hybrid: list[RunOutcome] = []
    all_reject_deltas: list[int] = []

    print(
        "LM vs LM+L-BFGS mini-suite"
        f" | n_inits={args.n_inits}"
        f" | max_steps={args.max_steps}"
        f" | dtype={args.dtype}"
        f" | device={args.device}"
        f" | cfg=optimizer-defaults"
    )

    report: dict = {
        "meta": {
            "n_inits": args.n_inits,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "dtype": args.dtype,
            "device": args.device,
            "batch_size": args.batch_size,
            "brown_n": args.brown_n,
            "config_mode": "optimizer_defaults",
            "lm_only_overrides": {
                "lbfgs_escape_enable": False,
                "lbfgs_warm_enable": False,
            },
        },
        "problems": [],
    }

    for pidx, problem in enumerate(problems):
        lm_rows: list[RunOutcome] = []
        hy_rows: list[RunOutcome] = []
        reject_deltas: list[int] = []

        print(f"\n== {problem.name} ==")
        print(f"target: f_sq <= {problem.tol_f_sq:.1e}")

        for tidx in range(args.n_inits):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(args.seed + 100_003 * pidx + tidx)
            init = problem.sample_init(gen, dtype)

            out_lm = _run_once(
                problem,
                init,
                cfg_lm,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                dtype=dtype,
                device=args.device,
            )
            out_h = _run_once(
                problem,
                init,
                cfg_hybrid,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                dtype=dtype,
                device=args.device,
            )

            lm_rows.append(out_lm)
            hy_rows.append(out_h)
            d_rej = out_lm.rejects - out_h.rejects
            reject_deltas.append(d_rej)

            if args.print_trials:
                print(
                    f"trial={tidx:02d}  init={init.detach().cpu().numpy()}  "
                    f"lm: suc={int(out_lm.success)} iter={out_lm.outer_iters:2d} rej={out_lm.rejects:2d} "
                    f"loss={out_lm.final_loss:.2e}  "
                    f"hy: suc={int(out_h.success)} iter={out_h.outer_iters:2d} rej={out_h.rejects:2d} "
                    f"loss={out_h.final_loss:.2e} lbfgs_accept={out_h.naccept_lbfgs}"
                )

        print(_summarize("LM only", lm_rows))
        print(_summarize("LM+L-BFGS", hy_rows))

        lbfgs_fired_runs = sum(1 for r in hy_rows if r.naccept_lbfgs > 0)
        lbfgs_accept_total = sum(r.naccept_lbfgs for r in hy_rows)
        lbfgs_attempt_total = sum(r.lbfgs_escape_attempts for r in hy_rows)
        rejects_avoided_total = sum(max(0, d) for d in reject_deltas)
        rejects_avoided_net = sum(reject_deltas)
        rejects_avoided_runs = sum(1 for d in reject_deltas if d > 0)
        med_reject_delta = _median([float(d) for d in reject_deltas])

        print(
            f"L-BFGS fired in {lbfgs_fired_runs}/{args.n_inits} runs"
            f" ({100.0 * lbfgs_fired_runs / max(1, args.n_inits):.1f}%), "
            f"accepted LBFGS steps={lbfgs_accept_total}, escape_attempts={lbfgs_attempt_total}"
        )
        print(
            "Rejections avoided vs LM-only:"
            f" positive_total={rejects_avoided_total},"
            f" net={rejects_avoided_net},"
            f" runs_better={rejects_avoided_runs}/{args.n_inits},"
            f" median_delta={_fmt_float(med_reject_delta, '.1f')}"
        )

        report["problems"].append(
            {
                "name": problem.name,
                "short_name": problem.short_name,
                "tol_f_sq": problem.tol_f_sq,
                "lm": _stats(lm_rows),
                "hybrid": {
                    **_stats(hy_rows),
                    "lbfgs_fired_rate_pct": 100.0 * lbfgs_fired_runs / max(1, args.n_inits),
                    "lbfgs_fired_runs": lbfgs_fired_runs,
                    "lbfgs_accept_total": lbfgs_accept_total,
                    "lbfgs_escape_attempt_total": lbfgs_attempt_total,
                },
                "comparison": {
                    "rejects_avoided_positive_total": rejects_avoided_total,
                    "rejects_avoided_net": rejects_avoided_net,
                    "rejects_avoided_runs": rejects_avoided_runs,
                    "rejects_avoided_median_delta": med_reject_delta,
                },
            }
        )

        all_lm.extend(lm_rows)
        all_hybrid.extend(hy_rows)
        all_reject_deltas.extend(reject_deltas)

    print("\n== Aggregate (all problems) ==")
    print(_summarize("LM only", all_lm))
    print(_summarize("LM+L-BFGS", all_hybrid))
    fired_all = sum(1 for r in all_hybrid if r.naccept_lbfgs > 0)
    total_trials = len(all_hybrid)
    print(
        f"L-BFGS fired in {fired_all}/{total_trials} runs"
        f" ({100.0 * fired_all / max(1, total_trials):.1f}%),"
        f" rejections_avoided_positive_total={sum(max(0, d) for d in all_reject_deltas)},"
        f" rejections_avoided_net={sum(all_reject_deltas)}"
    )

    report["aggregate"] = {
        "lm": _stats(all_lm),
        "hybrid": {
            **_stats(all_hybrid),
            "lbfgs_fired_runs": fired_all,
            "lbfgs_fired_rate_pct": 100.0 * fired_all / max(1, total_trials),
        },
        "comparison": {
            "rejects_avoided_positive_total": sum(max(0, d) for d in all_reject_deltas),
            "rejects_avoided_net": sum(all_reject_deltas),
        },
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nWrote JSON summary: {out_path}")

    if args.plot_out:
        out_plot = Path(args.plot_out)
        out_plot.parent.mkdir(parents=True, exist_ok=True)
        _plot_report(report, str(out_plot))
        print(f"Wrote figure: {out_plot}")

    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Mini-suite benchmark for LM vs LM+L-BFGS on classic NLLS residual problems."
    )
    p.add_argument("--n-inits", type=int, default=12, help="random initializations per problem")
    p.add_argument("--max-steps", type=int, default=250, help="max outer LM iterations per run")
    p.add_argument("--seed", type=int, default=0, help="base RNG seed for init sampling")
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--batch-size", type=int, default=1, help="dummy batch size for residual evaluation")
    p.add_argument("--brown-n", type=int, default=8, help="Brown almost-linear parameter dimension")
    p.add_argument("--print-trials", action="store_true", help="print per-trial raw outcomes")
    p.add_argument("--json-out", type=str, default=None, help="optional path to save benchmark summary JSON")
    p.add_argument("--plot-out", type=str, default="bench/lm_lbfgs_mini_suite_results.pdf", help="optional path to save benchmark summary figure")
    p.add_argument("--plot-only", action="store_true", help="skip benchmarking; re-plot from existing JSON (requires --json-out or default JSON path)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.plot_only:
        json_path = Path(args.json_out) if args.json_out else Path("bench/lm_lbfgs_mini_suite_results.json")
        if not json_path.exists():
            raise FileNotFoundError(f"--plot-only requires existing JSON: {json_path}")
        report = json.loads(json_path.read_text(encoding="utf-8"))
        out_plot = Path(args.plot_out)
        out_plot.parent.mkdir(parents=True, exist_ok=True)
        _plot_report(report, str(out_plot))
        print(f"Wrote figure: {out_plot}")
    else:
        run_suite(args)
