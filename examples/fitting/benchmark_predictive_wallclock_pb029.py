"""Wall-clock speedup of the predictive LM mechanisms (linear refinement + quadratic
path extrapolation), measured as *time to reach a target validation accuracy* on the
Fig. 1 case (AI Feynman pb029, dual 20-segment model, 5000 points).

This backs the "~30% wall-clock speedup" claim in nestynet_paper1.tex (Sec. V):
we hold everything fixed and toggle the two mechanisms, so the ONLY difference between
runs is whether linear refinement and/or quadratic extrapolation are enabled. The
direct predictor and local-manifold solve are held OFF in every run so the comparison
isolates linear refinement + quadratic extrapolation from a plain-LM baseline.

Model / data / init are the same as examples/fitting/LM_Adam_LBFGS_compared.py (Fig. 1):
seed 42, dual G_Model with 20 segments per stage (nout_mid = nx + 2), Gmodel_scale 0.1,
5000 train + 5000 validation points, full-batch, direct-solve LM. All four configs start
from one shared initial state so the only variable is the mechanism toggle.

Target metric = forward validation MSE (same quantity Fig. 1 reports), default 1e-5.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

# --- Fig. 1 constants (match LM_Adam_LBFGS_compared.py exactly) ---
SEED = 42
NDATA = 5000            # ndata_select and ndata_select_val
NUM_SEGMENTS = 20
GMODEL_SCALE = 0.1
MODEL_BASE = "G_Model"
DEFAULT_FILEPATH = "data/pb029_I_30_3_data.csv"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class Case:
    name: str
    linear_refinement: bool
    quadratic: bool


# "both on, then turn them off in turn", plus plain LM as the speedup reference.
CASES = (
    Case("both_on", True, True),      # linear refinement + quadratic extrapolation
    Case("quad_off", True, False),    # turn quadratic OFF (linear refinement only)
    Case("linear_off", False, True),  # turn linear refinement OFF (quadratic only)
    Case("both_off", False, False),   # plain LM (reference)
)


def make_dataloaders(filepath: str):
    _x, y, nx = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    ny = int(y.shape[1])
    ds_tr = nestynet.dataloader.PhysDataset(
        filepath, mode="train", data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=NDATA, ndata_select_val=NDATA, Nxvars=nx, np_dtype=np_dtype,
    )
    ds_va = nestynet.dataloader.PhysDataset(
        filepath, mode="validation", data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=NDATA, ndata_select_val=NDATA, Nxvars=nx, np_dtype=np_dtype,
    )
    if len(ds_tr) == 0 or len(ds_va) == 0:
        raise RuntimeError("train and validation datasets must both be non-empty")
    tr = torch.utils.data.DataLoader(ds_tr, batch_size=len(ds_tr), shuffle=False, drop_last=False)
    va = torch.utils.data.DataLoader(ds_va, batch_size=len(ds_va), shuffle=False, drop_last=False)
    return nx, ny, tr, va, len(ds_tr), len(ds_va)


def create_dual_adaptor(nx: int, ny: int):
    """Identical to create_dual_adaptor() in LM_Adam_LBFGS_compared.py."""
    nout_mid = nx + 2
    m1 = nestynet.nets.NestyNet_Model(
        MODEL_BASE, nout_mid, nx, NUM_SEGMENTS, GMODEL_SCALE, dtype, device, seg_width=1,
    ).to(device).to(dtype)
    m2 = nestynet.nets.NestyNet_Model(
        MODEL_BASE, ny, nout_mid, NUM_SEGMENTS, GMODEL_SCALE, dtype, device,
    ).to(device).to(dtype)
    a1 = nestynet.adaptors.SegmentedAdaptor(
        m1, segments=torch.arange(NUM_SEGMENTS), block_size_target=None, shuffle_parameters=False,
    )
    a2 = nestynet.adaptors.SegmentedAdaptor(
        m2, segments=torch.arange(NUM_SEGMENTS), block_size_target=None, shuffle_parameters=False,
    )
    adapt = nestynet.adaptors.DualSegmentedAdaptor(a1, a2).to(device)
    adapt.to(dtype)
    return adapt


def forward_val_mse(adapt, loader) -> float:
    """Forward validation MSE = mean squared error over the val set (Fig. 1's metric)."""
    tot_sq = None
    tot_n = 0
    for batch in loader:
        x_batch, y_batch, *_ = batch
        y_pred = adapt(x_batch.to(device))
        se = (y_pred - y_batch.to(device)).abs().pow(2).sum()
        tot_sq = se if tot_sq is None else tot_sq + se
        tot_n += int(y_batch.numel())
    return float(tot_sq.detach().cpu().item() / max(tot_n, 1))


def make_cfg(case: Case, max_epochs: int) -> "nestynet.optimizer.LMConfig":
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        max_iter=int(max_epochs) + 1,
        iter_info=None,
        Time_max=None,
        verbose=False,
        log_file=None,
        log_to_console=False,
        val_dataset_check=True,
        chisq_tol=1e-20,  # disable the chisq convergence halt so target stopping governs (match Fig. 1)
        # the two mechanisms under test:
        auto_enable_linear_refinement=case.linear_refinement,
        linear_refinement=case.linear_refinement,
        use_quadratic_extrapolation=case.quadratic,
        # held OFF in every run to isolate linear refinement + quadratic extrapolation:
        direct_predictor_enable=False,
        local_manifold_enable=False,
        lbfgs_escape_enable=False,
        lbfgs_warm_enable=False,
        use_geodesic_acceleration=False,
    )


def state_int(state, key: str) -> int:
    try:
        return int(state.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0


def run_case(case, nx, ny, tr, va, initial_state, target, max_epochs, time_budget_s):
    initialize_environment(seed=SEED)  # identical RNG for every config's setup/init
    adapt = create_dual_adaptor(nx, ny)
    adapt.load_state_dict(initial_state)  # identical starting point across configs

    def tf(_o):
        return nestynet.optimizer.ResidualsModule(providers=[adapt], dataloader=tr, device=device)

    def vf(_o):
        return nestynet.optimizer.ResidualsModule(providers=[adapt], dataloader=va, device=device)

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(adapt.parameters()), [tf], residual_module_factories_val=[vf], cfg=make_cfg(case, max_epochs),
    )

    val0 = forward_val_mse(adapt, va)
    val_curve = [val0]
    time_curve = [0.0]
    reached = val0 <= target
    t_target = 0.0 if reached else None
    stop_reason = "target" if reached else None

    t0 = time.perf_counter()
    for _epoch in range(1, int(max_epochs) + 1):
        opt.step()
        elapsed = time.perf_counter() - t0
        val = forward_val_mse(adapt, va)
        val_curve.append(val)
        time_curve.append(elapsed)
        if not reached and val <= target:
            reached = True
            t_target = elapsed
            stop_reason = "target"
            break
        if opt.state.get("halt", False):
            stop_reason = "halt"
            break
        if elapsed > time_budget_s:
            stop_reason = "time_budget"
            break
    total = time.perf_counter() - t0

    st = opt.state
    return {
        "case": case.name,
        "linear_refinement": case.linear_refinement,
        "quadratic": case.quadratic,
        "reached_target": bool(reached),
        "time_to_target_s": t_target,
        "total_wall_s": float(total),
        "steps_run": len(val_curve) - 1,
        "stop_reason": stop_reason,
        "initial_val_mse": val0,
        "best_val_mse": min(val_curve),
        "final_val_mse": val_curve[-1],
        "accepted_lm_steps": state_int(st, "naccept"),
        "accepted_linear_refinements": state_int(st, "naccept_lin"),
        "quadratic_accepts": state_int(st, "naccept_Quad"),
        "val_curve": val_curve,
        "time_curve": time_curve,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--filepath", default=DEFAULT_FILEPATH)
    ap.add_argument("--target", type=float, default=1e-5, help="target validation MSE")
    ap.add_argument("--max-epochs", type=int, default=3000)
    ap.add_argument("--time-budget-s", type=float, default=900.0, help="per-case wall-clock safety cap")
    ap.add_argument("--num-threads", type=int, default=1, help="pin threads for reproducible timing")
    ap.add_argument("--output-json", default="results/fit_ablation/pb029_dual_predictive_wallclock.json")
    args = ap.parse_args()

    torch.set_num_threads(max(1, int(args.num_threads)))
    initialize_environment(seed=SEED)
    nx, ny, tr, va, ntr, nva = make_dataloaders(args.filepath)

    # one shared initial state so the only variable across configs is the mechanism toggle
    initialize_environment(seed=SEED)
    ref = create_dual_adaptor(nx, ny)
    initial_state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    n_params = int(sum(p.numel() for p in ref.parameters()))

    print(f"pb029 dual model | params={n_params} | train={ntr} val={nva} | "
          f"target(val MSE)={args.target:g} | max_epochs={args.max_epochs} | thread-pinned={args.num_threads}")

    results = []
    for case in CASES:
        r = run_case(case, nx, ny, tr, va, initial_state, args.target, args.max_epochs, args.time_budget_s)
        results.append(r)
        if r["reached_target"]:
            tt = f"{r['time_to_target_s']:8.2f}s"
        else:
            tt = f"NOT REACHED ({r['stop_reason']}, best {r['best_val_mse']:.2e})"
        print(f"  {case.name:11s} linref={str(case.linear_refinement):5s} quad={str(case.quadratic):5s} | "
              f"time->{args.target:g} = {tt} | steps={r['steps_run']:4d} | "
              f"linref_acc={r['accepted_linear_refinements']:4d} quad_acc={r['quadratic_accepts']:4d}")

    by = {r["case"]: r for r in results}

    def speedup(slow_name, fast_name):
        s, f = by[slow_name], by[fast_name]
        if s["reached_target"] and f["reached_target"] and f["time_to_target_s"]:
            return s["time_to_target_s"] / f["time_to_target_s"]
        return None

    summary = {
        "problem": "pb029_I_30_3",
        "model": f"dual G_Model, {NUM_SEGMENTS} segments/stage",
        "params": n_params,
        "train_points": ntr,
        "val_points": nva,
        "target_val_mse": args.target,
        "seed": SEED,
        "speedup_bothon_vs_bothoff": speedup("both_off", "both_on"),
        "speedup_from_quad_given_linear": speedup("quad_off", "both_on"),
        "speedup_from_linear_given_quad": speedup("linear_off", "both_on"),
        "results": results,
    }
    outp = Path(args.output_json)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {outp}")

    s = summary["speedup_bothon_vs_bothoff"]
    if s:
        print(f"\nBoth-on vs both-off (plain LM) to val {args.target:g}: "
              f"{s:.2f}x faster  =>  {100.0 * (1.0 - 1.0 / s):.0f}% wall-clock reduction")
    else:
        bo = by["both_off"]
        print(f"\nPlain LM (both_off) did NOT reach val {args.target:g} "
              f"(stop={bo['stop_reason']}, best {bo['best_val_mse']:.2e}); "
              f"the mechanisms enable reaching the target the plain solver could not.")


if __name__ == "__main__":
    main()
