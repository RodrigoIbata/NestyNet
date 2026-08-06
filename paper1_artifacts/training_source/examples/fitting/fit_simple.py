# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
#endregion


# region Set up the choices for this run:
Epochs_LM = 500                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
# default_filepath = 'data/pb011_I_12_11_data.csv'
# default_filepath = 'data/pb029_I_30_3_data.csv'
default_filepath = 'data/pb088_III_8_54_data.csv'
# default_filepath = 'data/pb093_III_14_14_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size
split_policy = 'contiguous'            # preserve source row order when forming the train/validation split

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the NestyNet model
num_segments = 20                      # The NestyNet model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters
canonical_init = True                  # initialize the model deterministically from the training data before LM

# LM options:
use_quadratic_extrapolation = True    # use a quadratic fit to extrapolate along the parameter path? (recommended)
#endregion

def setup(cfg=None, filepath=None, num_segments_override=None):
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

    dataset_check  = nestynet.dataloader.PhysDataset(filepath, mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, split_policy=split_policy)

    for i in range(0,1):
        net_input, y_ref = dataset_check[0]

    # net_input.shape, y_ref.shape
    #endregion

    # region Define the model and optimizer
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}, data type: {dtype}")

    model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, n_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

    dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, split_policy=split_policy)
    datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

    dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, split_policy=split_policy)
    datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

    seg_adapt = nestynet.adaptors.SegmentedAdaptor(
        model,
        segments=torch.arange(n_segments),
        block_size_target=block_size_target,
    )
    params = list(model.parameters())


    def seg_factory(dataloader):
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory


    residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve", spla_enable=False, log_file="optimizer.log")

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg
    )

    if canonical_init:
        print("Applying canonical initialization before LM.")
        nestynet.training_utils.canonical_initialize_model(
            seg_adapt,
            lm_optimizer,
            dataloader=datagen_train_noshuffle,
            device=device,
            config={
                "canonical_init_affine_first": True,
                "canonical_init_ridge": 1.0e-6,
                "canonical_init_bias_mode": "quantile",
                "canonical_init_orthogonalize": True,
            },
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
    # region CLI: solver strategy switch
    # Default behavior (no arguments) is unchanged: dense direct solve.
    # --strategy matfree engages the matrix-free branch, with the adaptive
    # Nystrom solver enabled by default (the fast path); use --no-nystrom to
    # run matfree with the SPLA/base PCG machinery instead.
    import argparse
    import time as _time

    parser = argparse.ArgumentParser(description="NestyNet LM function-fit example")
    parser.add_argument("--strategy", choices=["direct_solve", "matfree", "explicit"],
                        default="direct_solve", help="Inner linear-solver strategy.")
    parser.add_argument("--nystrom", dest="nystrom", action="store_true", default=None,
                        help="Enable the adaptive Nystrom solve route (default for matfree).")
    parser.add_argument("--no-nystrom", dest="nystrom", action="store_false",
                        help="Disable the Nystrom route (matfree then uses SPLA/base PCG).")
    parser.add_argument("--segments", type=int, default=None,
                        help=f"Override the segment count (default {num_segments}).")
    parser.add_argument("--epochs", type=int, default=Epochs_LM,
                        help=f"Number of LM epochs (default {Epochs_LM}).")
    args = parser.parse_args()

    # nystrom_enable=None follows the SPLA decision: the spectral level is
    # part of automatic SPLA, so plain "--strategy matfree" gets it.
    cfg = nestynet.optimizer.LMConfig(
        LM_strategy=args.strategy,
        spla_enable=False if args.strategy == "direct_solve" else None,
        nystrom_enable=args.nystrom,
        log_file="optimizer.log",
    )
    use_nystrom = args.nystrom if args.nystrom is not None else (args.strategy == "matfree")
    print(f"Strategy: {args.strategy}"
          + (" (automatic SPLA incl. spectral Nystrom)" if use_nystrom else "")
          + (f", segments={args.segments}" if args.segments is not None else ""))
    #endregion

    lm_optimizer = setup(cfg=cfg, num_segments_override=args.segments)

    # region Train the model
    training_losses_LM = []
    validation_losses_LM = []

    t_start = _time.time()
    for epoch in range(args.epochs+1):
        loss, loss_val = lm_optimizer.step() # chisq
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        if lm_optimizer.state['halt']:
            print(f"Training halted at epoch {epoch+1}")
            break

    st = lm_optimizer.state
    summary = (f"Done: {len(training_losses_LM)} epochs in {_time.time()-t_start:.2f}s | "
               f"final chisq {float(training_losses_LM[-1]):.3e} val {float(validation_losses_LM[-1]):.3e}")
    if use_nystrom and st.get("nystrom_route_ms_total"):
        summary += (f" | nystrom: solver {st['nystrom_route_ms_total']/1e3:.2f}s, "
                    f"rank {st.get('nystrom_rank')}, setup matvecs {st.get('nystrom_setup_matvecs_global')}")
    print(summary)
    #endregion
