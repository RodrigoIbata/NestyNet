# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from common import (
    clone_module_state,
    clone_rng_state,
    configure_runtime_caches,
    count_parameters,
    env_bool,
    env_float,
    env_int,
    restore_rng_state,
    run_adam_phase,
    select_device,
    validate_opt_schedule,
    write_summary,
)
from geometry import sample_hypercube, sample_hypercube_boundary
from metrics import relative_l2_error, residual_summary, rmse

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

CASE_NAME = "PNd"
EXAMPLE_DIR = Path(__file__).resolve().parent


configure_runtime_caches(EXAMPLE_DIR)

prng_global = initialize_environment(seed=env_int("PINNACLE_POISSON_ND_SEED", 42))
device = select_device()
torch.set_default_dtype(dtype)


DIM = env_int("PINNACLE_POISSON_ND_DIM", 5)
NUM_SEGMENTS = env_int("PINNACLE_POISSON_ND_NUM_SEGMENTS", 32)
MODEL_SCALE = env_float("PINNACLE_POISSON_ND_MODEL_SCALE", 0.1)
N_COLLOCATION = env_int("PINNACLE_POISSON_ND_COLL", 4096)
N_BC = env_int("PINNACLE_POISSON_ND_N_BC", 1024)
PDE_WEIGHT = env_float("PINNACLE_POISSON_ND_PDE_WEIGHT", 1.0)
BC_WEIGHT = env_float("PINNACLE_POISSON_ND_BC_WEIGHT", 20.0)
OPT_SCHEDULE = os.environ.get("PINNACLE_POISSON_ND_OPT_SCHEDULE", "lm").strip().lower()
LM_EPOCHS = env_int("PINNACLE_POISSON_ND_LM_EPOCHS", env_int("PINNACLE_POISSON_ND_EPOCHS", 300))
ADAM_EPOCHS = env_int("PINNACLE_POISSON_ND_ADAM_EPOCHS", 0)
ADAM_COMPARE_EPOCHS = env_int("PINNACLE_POISSON_ND_ADAM_COMPARE_EPOCHS", LM_EPOCHS)
ADAM_LR = env_float("PINNACLE_POISSON_ND_ADAM_LR", 1e-3)
ADAM_WEIGHT_DECAY = env_float("PINNACLE_POISSON_ND_ADAM_WEIGHT_DECAY", 0.0)
ADAM_PRINT_EVERY = env_int("PINNACLE_POISSON_ND_ADAM_PRINT_EVERY", 100)
PRINT_EVERY = env_int("PINNACLE_POISSON_ND_PRINT_EVERY", 25)
N_VAL = env_int("PINNACLE_POISSON_ND_N_VAL", 4096)
STATIC_POINTS = env_bool("PINNACLE_POISSON_ND_STATIC_POINTS", False)
SUMMARY_PATH = EXAMPLE_DIR / "poisson_nd_summary.json"


OPT_SCHEDULE = validate_opt_schedule(
    "PINNACLE_POISSON_ND_OPT_SCHEDULE",
    OPT_SCHEDULE,
    {"lm", "adam", "adam_lm", "adam_compare"},
)


def exact_solution(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(0.5 * math.pi * x).sum(dim=1, keepdim=True)


def source_term(x: torch.Tensor) -> torch.Tensor:
    return -0.25 * (math.pi ** 2) * torch.sin(0.5 * math.pi * x).sum(dim=1, keepdim=True)


model = nestynet.nets.NestyNet_Model(
    "G_Model",
    1,
    DIM,
    NUM_SEGMENTS,
    MODEL_SCALE,
    dtype,
    device,
).to(device).to(dtype)
seg_adapt = nestynet.adaptors.SegmentedAdaptor(
    model,
    segments=torch.arange(NUM_SEGMENTS, device=device),
)


class PoissonNDProvider(nestynet.adaptors.LinearJetPDESegmentedAdaptor):
    def __init__(self, kernel, **kw):
        super().__init__(kernel, **kw)
        self.static_points = bool(STATIC_POINTS)
        self._static_points_ready = False

    def prepare_epoch(self, epoch: int, *, device):
        if self.static_points and self._static_points_ready:
            return False
        self._ensure_global_map()
        self._x = sample_hypercube(
            self.n_collocation,
            dim=DIM,
            device=device,
            dtype=self.dtype,
        )
        self._xbc = sample_hypercube_boundary(
            self.n_bc,
            dim=DIM,
            device=device,
            dtype=self.dtype,
        ) if self.bc_weight > 0.0 and self.n_bc > 0 else None
        if self.static_points:
            self._static_points_ready = True
        return True

    def linear_jet_coefficients(self, x):
        return nestynet.adaptors.LinearJetCoefficients(A2=1.0, forcing=source_term(x))

    def bc_target(self, x_bc):
        return exact_solution(x_bc)


def poisson_factory(_optim):
    provider = PoissonNDProvider(
        seg_adapt,
        n_collocation=N_COLLOCATION,
        n_bc=N_BC,
        pde_weight=PDE_WEIGHT,
        bc_weight=BC_WEIGHT,
        dtype=dtype,
    ).to(device)
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)


def evaluate_metrics(*, x_val: torch.Tensor, x_bc: torch.Tensor) -> dict[str, float | dict[str, float]]:
    with torch.no_grad():
        u_pred = seg_adapt.forward(x_val)
        u_true = exact_solution(x_val)
        val_l2re = relative_l2_error(u_pred, u_true)
        val_rmse = rmse(u_pred, u_true)

        y_zero = torch.zeros(x_val.size(0), 1, device=device, dtype=dtype)
        mc_val = seg_adapt.build_cache((x_val, y_zero))
        try:
            lap_val = seg_adapt.base_model.grad_grad_trace_from_cache(mc_val)
        except Exception:
            lap_val = seg_adapt.base_model.grad_grad(x_val).diagonal(0, -2, -1).sum(-1)
        res_stats = residual_summary(lap_val - source_term(x_val))

        bc_rmse = rmse(seg_adapt.forward(x_bc), exact_solution(x_bc))

    return {
        "validation_l2re": val_l2re,
        "validation_rmse": val_rmse,
        "boundary_rmse": bc_rmse,
        "residual": res_stats,
    }


def main() -> int:
    params = list(model.parameters())
    t0 = time.perf_counter()
    residual_module = poisson_factory(None)
    x_val_eval = sample_hypercube(
        N_VAL,
        dim=DIM,
        device=device,
        dtype=dtype,
    )
    x_bc_eval = sample_hypercube_boundary(
        max(256, N_BC),
        dim=DIM,
        device=device,
        dtype=dtype,
    )

    adam_final_loss = None
    adam_stage_metrics = None
    adam_continue_metrics = None
    adam_continue_loss = None
    adam_continue_wall_s = None
    adam_prefix_optimizer_state = None
    protocol = None
    if OPT_SCHEDULE in {"adam", "adam_lm", "adam_compare"}:
        adam_run = run_adam_phase(
            residual_module,
            params,
            device=device,
            dtype=dtype,
            epochs=ADAM_EPOCHS,
            lr=ADAM_LR,
            weight_decay=ADAM_WEIGHT_DECAY,
            print_every=ADAM_PRINT_EVERY,
            log_prefix=f"{CASE_NAME} Adam",
            return_optimizer_state=(OPT_SCHEDULE == "adam_compare"),
        )
        if OPT_SCHEDULE == "adam_compare":
            adam_final_loss, adam_wall_s, adam_prefix_optimizer_state = adam_run
        else:
            adam_final_loss, adam_wall_s = adam_run
        adam_stage_metrics = evaluate_metrics(x_val=x_val_eval, x_bc=x_bc_eval)
    else:
        adam_wall_s = 0.0

    lm_final_loss = None
    lm_wall_s = 0.0
    if OPT_SCHEDULE in {"lm", "adam_lm"} and LM_EPOCHS > 0:
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy="direct_solve",
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            lm_final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME}] {epoch:5d}  chi2 = {lm_final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0
    elif OPT_SCHEDULE == "adam_compare":
        fork_state = clone_module_state(model)
        fork_rng_state = clone_rng_state()
        adam_continue_loss, adam_continue_wall_s = run_adam_phase(
            residual_module,
            params,
            device=device,
            dtype=dtype,
            epochs=ADAM_COMPARE_EPOCHS,
            lr=ADAM_LR,
            weight_decay=ADAM_WEIGHT_DECAY,
            print_every=ADAM_PRINT_EVERY,
            log_prefix=f"{CASE_NAME} Adam-Continue",
            optimizer_state=adam_prefix_optimizer_state,
            epoch_offset=ADAM_EPOCHS,
        )
        adam_continue_metrics = evaluate_metrics(x_val=x_val_eval, x_bc=x_bc_eval)

        model.load_state_dict(fork_state)
        restore_rng_state(fork_rng_state)
        cfg = LMConfig(
            verbose=False,
            iter_info=PRINT_EVERY,
            LM_strategy="direct_solve",
            max_iter=LM_EPOCHS,
            chisq_tol=1e-12,
        )
        lm_t0 = time.perf_counter()
        optim = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)
        for epoch in range(LM_EPOCHS):
            lm_final_loss, _ = optim.step()
            if epoch % PRINT_EVERY == 0:
                print(f"[{CASE_NAME} Adam->LM] {epoch:5d}  chi2 = {lm_final_loss:.3e}")
            if optim.state["halt"]:
                break
        lm_wall_s = time.perf_counter() - lm_t0

    wall_s = time.perf_counter() - t0
    final_metrics = evaluate_metrics(x_val=x_val_eval, x_bc=x_bc_eval)
    if OPT_SCHEDULE == "adam_compare":
        protocol = {
            "kind": "adam_continue_vs_adam_lm",
            "primary_metric_name": "validation_l2re",
            "adam_prefix": {
                "epochs": ADAM_EPOCHS,
                "wall_s": adam_wall_s,
                "final_loss": adam_final_loss,
                "metrics": adam_stage_metrics,
            },
            "adam_continue": {
                "epochs": ADAM_COMPARE_EPOCHS,
                "wall_s": adam_continue_wall_s,
                "final_loss": adam_continue_loss,
                "metrics": adam_continue_metrics,
            },
            "adam_lm": {
                "lm_epochs": LM_EPOCHS,
                "wall_s": lm_wall_s,
                "lm_final_loss": None if lm_final_loss is None else float(lm_final_loss),
                "metrics": final_metrics,
            },
        }

    payload = {
        "case_name": CASE_NAME,
        "fidelity": "official_poisson_nd",
        "device": str(device),
        "seed": env_int("PINNACLE_POISSON_ND_SEED", 42),
        "wall_s": wall_s,
        "parameter_count": count_parameters(model),
        "config": {
            "dimension": DIM,
            "num_segments": NUM_SEGMENTS,
            "model_scale": MODEL_SCALE,
            "optimizer_schedule": OPT_SCHEDULE,
            "n_collocation": N_COLLOCATION,
            "n_bc": N_BC,
            "static_points": STATIC_POINTS,
            "pde_weight": PDE_WEIGHT,
            "bc_weight": BC_WEIGHT,
            "adam_epochs": ADAM_EPOCHS,
            "adam_compare_epochs": ADAM_COMPARE_EPOCHS,
            "adam_lr": ADAM_LR,
            "adam_weight_decay": ADAM_WEIGHT_DECAY,
            "lm_epochs": LM_EPOCHS,
        },
        "metrics": {
            **final_metrics,
            "adam_final_loss": adam_final_loss,
            "adam_continue_final_loss": adam_continue_loss,
            "lm_final_loss": None if lm_final_loss is None else float(lm_final_loss),
            "final_loss": (
                float(lm_final_loss)
                if lm_final_loss is not None
                else (None if adam_final_loss is None else float(adam_final_loss))
            ),
        },
    }
    if protocol is not None:
        payload["protocol"] = protocol
    if adam_stage_metrics is not None:
        payload["metrics"]["adam_stage_validation_l2re"] = adam_stage_metrics["validation_l2re"]
        payload["metrics"]["adam_stage_validation_rmse"] = adam_stage_metrics["validation_rmse"]
        payload["metrics"]["adam_stage_boundary_rmse"] = adam_stage_metrics["boundary_rmse"]
        payload["metrics"]["adam_stage_residual"] = adam_stage_metrics["residual"]
    if adam_continue_metrics is not None:
        payload["metrics"]["adam_continue_validation_l2re"] = adam_continue_metrics["validation_l2re"]
        payload["metrics"]["adam_continue_validation_rmse"] = adam_continue_metrics["validation_rmse"]
        payload["metrics"]["adam_continue_boundary_rmse"] = adam_continue_metrics["boundary_rmse"]
        payload["metrics"]["adam_continue_residual"] = adam_continue_metrics["residual"]

    summary_path = write_summary(SUMMARY_PATH, payload)
    if adam_stage_metrics is not None:
        print(f"[{CASE_NAME}] Adam-stage validation L2RE = {adam_stage_metrics['validation_l2re']:.3e}")
    if adam_continue_metrics is not None:
        print(f"[{CASE_NAME}] Adam-continue validation L2RE = {adam_continue_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] validation L2RE = {final_metrics['validation_l2re']:.3e}")
    print(f"[{CASE_NAME}] boundary RMSE = {final_metrics['boundary_rmse']:.3e}")
    print(f"[{CASE_NAME}] residual mean|r| = {final_metrics['residual']['mean_abs']:.3e}")
    print(f"[{CASE_NAME}] summary = {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
