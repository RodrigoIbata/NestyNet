# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with LM optimization: Woodbury direct-predictor playground.
#
# This is intentionally close to fit_simple.py, but enables the direct predictor's
# SPLA Woodbury path and prints the new certificate diagnostics.
#
# Useful runs:
#   python examples/fitting/fit_simple_Woodbury.py
#   FIT_SIMPLE_WOODBURY_COMPARE=1 FIT_SIMPLE_WOODBURY_EPOCHS=20 python examples/fitting/fit_simple_Woodbury.py
#   FIT_SIMPLE_WOODBURY_U_SOURCE=dense_curvature python examples/fitting/fit_simple_Woodbury.py
#   FIT_SIMPLE_WOODBURY_U_SOURCE=spla FIT_SIMPLE_WOODBURY_VALIDATION=both python examples/fitting/fit_simple_Woodbury.py

# region imports
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
# endregion


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, None)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float_or_none(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, None)
    if raw is None:
        return default
    raw = str(raw).strip().lower()
    if raw in {"", "none", "null"}:
        return None
    return float(raw)


# region Set up the choices for this run:
Epochs_LM = _env_int("FIT_SIMPLE_WOODBURY_EPOCHS", 1000)
Time_max_LM = _env_float_or_none("FIT_SIMPLE_WOODBURY_TIME_MAX", None)

# Data choices:
default_filepath = os.environ.get("FIT_SIMPLE_WOODBURY_FILEPATH", "data/pb011_I_12_11_data.csv")
batch_size = _env_int("FIT_SIMPLE_WOODBURY_BATCH", 2000)
ndata_select = _env_int("FIT_SIMPLE_WOODBURY_NDATA", 2000)
ndata_select_val = _env_int("FIT_SIMPLE_WOODBURY_NDATA_VAL", 2000)

# Model and parameter choices:
model_base_name = os.environ.get("FIT_SIMPLE_WOODBURY_MODEL", "G_Model")
block_size_target = None
Gmodel_scale = float(os.environ.get("FIT_SIMPLE_WOODBURY_MODEL_SCALE", "0.1"))
num_segments = _env_int("FIT_SIMPLE_WOODBURY_SEGMENTS", 20)

# LM options:
lm_strategy = os.environ.get("FIT_SIMPLE_WOODBURY_LM_STRATEGY", "direct_solve")
use_quadratic_extrapolation = _env_bool("FIT_SIMPLE_WOODBURY_QUAD", True)

# Direct-predictor / Woodbury controls:
direct_predictor_validation = os.environ.get("FIT_SIMPLE_WOODBURY_VALIDATION", "minv")
direct_predictor_kappa_target = float(os.environ.get("FIT_SIMPLE_WOODBURY_KAPPA_TARGET", "20.0"))
direct_predictor_tau_eff = _env_float_or_none("FIT_SIMPLE_WOODBURY_TAU_EFF", None)
direct_predictor_rank = _env_int("FIT_SIMPLE_WOODBURY_RANK", 12)
direct_predictor_rank_policy = os.environ.get("FIT_SIMPLE_WOODBURY_RANK_POLICY", "residual_grow")
direct_predictor_rank_step = _env_int("FIT_SIMPLE_WOODBURY_RANK_STEP", 4)
direct_predictor_rank_max = _env_int("FIT_SIMPLE_WOODBURY_RANK_MAX", 32)
direct_predictor_use_U = os.environ.get("FIT_SIMPLE_WOODBURY_USE_U", "auto")
direct_predictor_u_source = os.environ.get("FIT_SIMPLE_WOODBURY_U_SOURCE", "ritz_curvature")
direct_predictor_base_scale = float(os.environ.get("FIT_SIMPLE_WOODBURY_BASE_SCALE", "0.5"))
direct_predictor_base_scale_auto = _env_bool("FIT_SIMPLE_WOODBURY_BASE_SCALE_AUTO", False)
direct_predictor_ritz_oversample = _env_int("FIT_SIMPLE_WOODBURY_RITZ_OVERSAMPLE", 4)
direct_predictor_ritz_sweeps = _env_int("FIT_SIMPLE_WOODBURY_RITZ_SWEEPS", 1)
direct_predictor_ritz_random_cols = _env_int("FIT_SIMPLE_WOODBURY_RITZ_RANDOM_COLS", 4)
direct_predictor_ritz_hinge_cols = _env_int("FIT_SIMPLE_WOODBURY_RITZ_HINGE_COLS", 0)
direct_predictor_ritz_recycle = _env_int("FIT_SIMPLE_WOODBURY_RITZ_RECYCLE", 8)

# Matfree SPLA/Woodbury preconditioner controls:
spla_enable = _env_bool("FIT_SIMPLE_WOODBURY_SPLA_ENABLE", lm_strategy.lower() == "matfree")
spla_u_source = os.environ.get("FIT_SIMPLE_WOODBURY_SPLA_U_SOURCE", direct_predictor_u_source)
spla_rank = _env_int("FIT_SIMPLE_WOODBURY_SPLA_RANK", direct_predictor_rank_max)
spla_base_scale = float(os.environ.get("FIT_SIMPLE_WOODBURY_SPLA_BASE_SCALE", str(direct_predictor_base_scale)))
spla_ritz_oversample = _env_int("FIT_SIMPLE_WOODBURY_SPLA_RITZ_OVERSAMPLE", direct_predictor_ritz_oversample)
spla_ritz_sweeps = _env_int("FIT_SIMPLE_WOODBURY_SPLA_RITZ_SWEEPS", direct_predictor_ritz_sweeps)
spla_ritz_random_cols = _env_int("FIT_SIMPLE_WOODBURY_SPLA_RITZ_RANDOM_COLS", direct_predictor_ritz_random_cols)
spla_ritz_hinge_cols = _env_int("FIT_SIMPLE_WOODBURY_SPLA_RITZ_HINGE_COLS", direct_predictor_ritz_hinge_cols)
spla_ritz_recycle = _env_int("FIT_SIMPLE_WOODBURY_SPLA_RITZ_RECYCLE", direct_predictor_ritz_recycle)

# Disable the local-manifold shortcut here so the run isolates the direct predictor.
local_manifold_enable = _env_bool("FIT_SIMPLE_WOODBURY_LOCAL_MANIFOLD", False)

# Compare mode runs a baseline direct solve and then a Woodbury run from the same seed.
compare_baseline = _env_bool("FIT_SIMPLE_WOODBURY_COMPARE", False)
report_every = _env_int("FIT_SIMPLE_WOODBURY_REPORT_EVERY", 100)
# endregion


def make_cfg(*, woodbury: bool = True) -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy=lm_strategy,
        spla_enable=bool(spla_enable and woodbury),
        spla_u_source=spla_u_source,
        spla_rank=spla_rank,
        spla_base_scale=spla_base_scale,
        spla_ritz_oversample=spla_ritz_oversample,
        spla_ritz_sweeps=spla_ritz_sweeps,
        spla_ritz_random_cols=spla_ritz_random_cols,
        spla_ritz_hinge_cols=spla_ritz_hinge_cols,
        spla_ritz_recycle=spla_ritz_recycle,
        log_file="optimizer_woodbury.log" if woodbury else "optimizer_direct_baseline.log",
        use_quadratic_extrapolation=use_quadratic_extrapolation,
        Time_max=Time_max_LM,
        local_manifold_enable=local_manifold_enable,
        direct_predictor_enable=True,
        direct_predictor_use_U=direct_predictor_use_U if woodbury else "never",
        direct_predictor_u_source=direct_predictor_u_source,
        direct_predictor_base_scale=direct_predictor_base_scale,
        direct_predictor_base_scale_auto=direct_predictor_base_scale_auto if woodbury else False,
        direct_predictor_ritz_oversample=direct_predictor_ritz_oversample,
        direct_predictor_ritz_sweeps=direct_predictor_ritz_sweeps,
        direct_predictor_ritz_random_cols=direct_predictor_ritz_random_cols,
        direct_predictor_ritz_hinge_cols=direct_predictor_ritz_hinge_cols,
        direct_predictor_ritz_recycle=direct_predictor_ritz_recycle,
        direct_predictor_rank=direct_predictor_rank,
        direct_predictor_validation=direct_predictor_validation,
        direct_predictor_kappa_target=direct_predictor_kappa_target,
        direct_predictor_tau_eff=direct_predictor_tau_eff,
        direct_predictor_rank_policy=direct_predictor_rank_policy if woodbury else "fixed",
        direct_predictor_rank_step=direct_predictor_rank_step,
        direct_predictor_rank_max=direct_predictor_rank_max,
        observability_enable=True,
        observability_every=max(1, report_every),
        verbose=False,
    )


def setup(cfg=None, filepath=None, num_segments_override=None, *, seed: int = 42):
    initialize_environment(seed=seed)
    if filepath is None:
        filepath = default_filepath
    n_segments = int(num_segments if num_segments_override is None else num_segments_override)

    # region Load data:
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    print("Number of x variables: ", Nxvars)
    Nyvars = y_data.shape[1]
    print("Number of y variables: ", Nyvars)
    Nout_size = Nyvars
    print("Number of variables output by non-linear function: ", Nout_size)

    dataset_check = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )

    for _ in range(0, 1):
        net_input, y_ref = dataset_check[0]
    # endregion

    # region Define the model and optimizer
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")

    model = nestynet.nets.NestyNet_Model(
        model_base_name,
        Nout_size,
        Nxvars,
        n_segments,
        Gmodel_scale,
        dtype,
        device,
    ).to(device).to(dtype)

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_train_noshuffle = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    dataset_val = nestynet.dataloader.PhysDataset(
        filepath,
        mode="validation",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=ndata_select,
        ndata_select_val=ndata_select_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    datagen_val_noshuffle = torch.utils.data.DataLoader(
        dataset_val,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )

    print("Size of datasets: training: ", len(dataset_train), " validation: ", len(dataset_val))

    params = list(model.parameters())

    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(n_segments),
                block_size_target=block_size_target,
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory

    residual_module_factories = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = make_cfg(woodbury=True)

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg,
    )

    return lm_optimizer


def _fmt_float(value, precision: int = 3) -> str:
    try:
        val = float(value)
    except Exception:
        return "None"
    if not torch.isfinite(torch.tensor(val)):
        return "nan"
    return f"{val:.{precision}e}"


def report_step(label: str, opt, epoch: int, loss, loss_val, dt: float) -> None:
    st = opt.state
    if report_every <= 0 or (epoch % report_every) != 0:
        return
    pcg_its = st.get("_pcg_last_its", st.get("_last_pcg_its", -1))
    pcg_its = -1 if pcg_its is None else int(pcg_its)
    print(
        f"[{label}] "
        f"epoch={epoch:04d} "
        f"dt={dt:.3f}s "
        f"loss={_fmt_float(loss)} "
        f"val={_fmt_float(loss_val)} "
        f"mode={st.get('lm_strategy_last', None)} "
        f"pcg={pcg_its} "
        f"spla={st.get('spla_branch', None)}:{st.get('spla_u_source', None)} "
        f"splaR={int(st.get('spla_r_used', 0) or 0)} "
        f"sbase={_fmt_float(st.get('spla_base_scale', None))} "
        f"sritz={st.get('spla_ritz_dim', None)}/"
        f"{st.get('spla_ritz_pos_modes', None)} "
        f"eta={_fmt_float(st.get('spla_rhs_eta_eff', None))} "
        f"baseEta={_fmt_float(st.get('spla_base_rhs_eta_eff', None))} "
        f"used={int(bool(st.get('direct_pred_used', False)))} "
        f"r={int(st.get('direct_pred_r', 0) or 0)} "
        f"relM={_fmt_float(st.get('direct_pred_relres_minv', None))}/"
        f"{_fmt_float(st.get('direct_pred_tau_eff', None))} "
        f"rel2={_fmt_float(st.get('direct_pred_relres_euclid', None))}/"
        f"{_fmt_float(st.get('direct_pred_tau_legacy', None))} "
        f"dGN={_fmt_float(st.get('direct_pred_gn_decrease', None))} "
        f"dLM={_fmt_float(st.get('direct_pred_lm_decrease', None))} "
        f"base={_fmt_float(st.get('direct_pred_base_scale', None))} "
        f"src={st.get('direct_pred_u_source', None)} "
        f"ritz={st.get('direct_pred_ritz_dim', None)}/"
        f"{st.get('direct_pred_ritz_pos_modes', None)} "
        f"validation={st.get('direct_pred_validation', None)}"
    )


def run_experiment(label: str, *, woodbury: bool, seed: int = 42):
    print("=" * 80)
    print(f"Starting {label}")
    print(
        f"woodbury={woodbury} LM_strategy={lm_strategy} spla_enable={bool(spla_enable and woodbury)} "
        f"spla_u_source={spla_u_source} spla_rank={spla_rank} use_U={direct_predictor_use_U if woodbury else 'never'} "
        f"u_source={direct_predictor_u_source} base_scale={direct_predictor_base_scale} "
        f"base_scale_auto={direct_predictor_base_scale_auto if woodbury else False} "
        f"validation={direct_predictor_validation} rank={direct_predictor_rank} "
        f"rank_policy={direct_predictor_rank_policy if woodbury else 'fixed'} "
        f"rank_step={direct_predictor_rank_step} rank_max={direct_predictor_rank_max} "
        f"ritz_dim={direct_predictor_rank_max + direct_predictor_ritz_oversample} "
        f"ritz_sweeps={direct_predictor_ritz_sweeps} "
        f"kappa_target={direct_predictor_kappa_target} tau_eff={direct_predictor_tau_eff}"
    )
    opt = setup(cfg=make_cfg(woodbury=woodbury), seed=seed)

    training_losses = []
    validation_losses = []
    step_times = []
    t0 = time.perf_counter()

    for epoch in range(Epochs_LM + 1):
        ts = time.perf_counter()
        loss, loss_val = opt.step()
        dt = time.perf_counter() - ts
        step_times.append(dt)
        training_losses.append(loss)
        validation_losses.append(loss_val)
        report_step(label, opt, epoch, loss, loss_val, dt)

        if opt.state["halt"]:
            print(f"Training halted at epoch {epoch + 1}")
            break

    total_time = time.perf_counter() - t0
    direct_attempts = int(opt.state.get("direct_predictor_attempts", 0) or 0)
    direct_success = int(opt.state.get("direct_predictor_success", 0) or 0)
    avg_step = sum(step_times) / max(1, len(step_times))
    final_loss = training_losses[-1] if training_losses else None
    final_val = validation_losses[-1] if validation_losses else None
    print(
        f"[summary:{label}] steps={len(step_times)} total_time={total_time:.3f}s "
        f"avg_step={avg_step:.3f}s direct_success={direct_success}/{direct_attempts} "
        f"final_loss={_fmt_float(final_loss)} final_val={_fmt_float(final_val)}"
    )
    return {
        "label": label,
        "optimizer": opt,
        "training_losses": training_losses,
        "validation_losses": validation_losses,
        "step_times": step_times,
        "total_time": total_time,
    }


if __name__ == "__main__":
    if compare_baseline:
        baseline = run_experiment("direct-baseline", woodbury=False, seed=42)
        woodbury = run_experiment("woodbury", woodbury=True, seed=42)
        b_loss = baseline["training_losses"][-1] if baseline["training_losses"] else None
        w_loss = woodbury["training_losses"][-1] if woodbury["training_losses"] else None
        speedup = baseline["total_time"] / max(woodbury["total_time"], 1e-12)
        print("=" * 80)
        print(
            f"[compare] speedup={speedup:.3f}x "
            f"baseline_final={_fmt_float(b_loss)} woodbury_final={_fmt_float(w_loss)}"
        )
    else:
        run_experiment("woodbury", woodbury=True, seed=42)
