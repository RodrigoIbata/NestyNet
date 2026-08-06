# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
#endregion

def env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    return int(raw)

def env_bool(name, default=False):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return bool(default)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


# region Set up the choices for this run:
Epochs_LM = env_int("NESTYNET_FIT_SIMPLE_EPOCHS", 1000)  # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
default_filepath = 'data/pb011_I_12_11_data.csv'
batch_size = env_int("NESTYNET_FIT_SIMPLE_BATCH_SIZE", 5000)
num_data_batches = env_int("NESTYNET_FIT_SIMPLE_NUM_BATCHES", 16)
num_val_batches = env_int("NESTYNET_FIT_SIMPLE_VAL_BATCHES", 4)
ndata_select = batch_size * num_data_batches          # training   dataset size
ndata_select_val = batch_size * num_val_batches       # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the NestyNet model
num_segments = 20                      # The NestyNet model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadratic_extrapolation = env_bool("NESTYNET_FIT_SIMPLE_QUAD", False)
parallel_workers = env_int("NESTYNET_FIT_SIMPLE_WORKERS", min(4, max(1, num_data_batches)))
timing_profile_enable = env_bool("NESTYNET_FIT_SIMPLE_TIMING", False)
#endregion

def setup(cfg=None, filepath=None):
    if filepath is None:
        filepath = default_filepath

    # region Load data:
    x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    print("Number of x variables: ", Nxvars)
    Nyvars = y_data.shape[1]
    print("Number of y variables: ", Nyvars)
    Nout_size = Nyvars
    print("Number of variables output by non-linear function: ", Nout_size)

    dataset_check  = nestynet.dataloader.PhysDataset(filepath, mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)

    for i in range(0,1):
        net_input, y_ref = dataset_check[0]

    # net_input.shape, y_ref.shape
    #endregion

    # region Define the model and optimizer
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}, data type: {dtype}")

    model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

    dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
    datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

    dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
    datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))
    print(
        "Cached local-parallel setup: "
        f"batch_size={batch_size}, train_batches={len(datagen_train_noshuffle)}, "
        f"val_batches={len(datagen_val_noshuffle)}, workers={parallel_workers}"
    )

    params = list(model.parameters())


    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments), block_size_target=block_size_target)
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
                cache_all_batches=True,
            )
        return factory


    residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            spla_enable=False,
            log_file="optimizer.log",
            verbose=True,
            use_backtracking=False,
            use_quadratic_extrapolation=use_quadratic_extrapolation,
            enable_parameter_scaling=False,
            auto_enable_linear_refinement=False,
            linear_refinement=False,
            enable_reseeding=False,
            timing_profile_enable=timing_profile_enable,
            local_cached_parallel_direct_enable=True,
            local_cached_parallel_direct_workers=parallel_workers,
            local_cached_parallel_direct_min_batches=1,
        )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg
    )

    # Better diagnostics to verify that scaling/SPLA are actually active
    def diag_report(opt, ctx):
        if ctx.get("event") == "scaling_enabled":
            print(f"[diag] scaling ENABLED at it={ctx['it']} λ/medJ≈{ctx['lomj']:.3g} ≤ τ={ctx['tau']:.3g}")
            return
        st = opt.state
        lomj = st.get("lam_over_medJ_info", st.get("lam_over_medJ_alg", float("nan")))
        print(
            f"[diag] it={ctx['it']} λ={ctx['lam']:.2e} pcg_its={getattr(opt,'_last_pcg_its',-1)} "
            f"ρ̂={st.get('spla_rho_hat', None)} r_used={st.get('spla_r_used', 0)} "
            f"scaled={opt.parameter_scaling} λ/medJ≈{lomj:.2e}"
        )

    # lm_optimizer.add_reporter(diag_report)

    return lm_optimizer

if __name__ == "__main__":
    lm_optimizer = setup()

    # region Train the model
    training_losses_LM = []
    validation_losses_LM = []

    t0 = time.perf_counter()
    for epoch in range(Epochs_LM+1):
        loss, loss_val = lm_optimizer.step() # chisq
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        if lm_optimizer.state['halt']:
            print(f"Training halted at epoch {epoch+1}")
            break
    #endregion
    elapsed = time.perf_counter() - t0
    state = lm_optimizer.state
    print(
        "Cached local-parallel diagnostics: "
        f"mode={state.get('local_cached_parallel_direct_last_mode')}, "
        f"reason={state.get('local_cached_parallel_direct_last_reason')}, "
        f"batches={state.get('local_cached_parallel_direct_last_batches')}, "
        f"workers={state.get('local_cached_parallel_direct_last_workers')}, "
        f"used_total={state.get('local_cached_parallel_direct_used_total')}"
    )
    if training_losses_LM:
        print(
            f"Final losses after {len(training_losses_LM)} steps: "
            f"train={training_losses_LM[-1]}, validation={validation_losses_LM[-1]}, "
            f"elapsed={elapsed:.3f}s"
        )
