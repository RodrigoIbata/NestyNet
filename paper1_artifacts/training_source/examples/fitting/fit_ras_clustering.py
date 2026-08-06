# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (RAS segment-cluster example)

# region imports
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
#endregion


# region Set up the choices for this run:
Epochs_LM = 1000                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices (CSV mode):
# filepath = 'data/pb029_I_30_3_data.csv'
default_filepath = 'data/pb011_I_12_11_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size

# Data source switch:
# True  -> generate synthetic PB011 data in-code (no CSV needed)
# False -> load default_filepath CSV like fit_simple.py
use_synthetic_pb011_data = True
synthetic_seed = 42

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the NestyNet model
num_segments = 20                      # The NestyNet model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadratic_extrapolation = True    # use a quadratic fit to extrapolate along the parameter path? (recommended)

# Master switch for segment-cluster (RAS) logic:
# True  -> enable RAS segment-cluster path
# False -> use baseline bucket/union path with config matching fit_simple.py
enable_segment_cluster = True

# RAS segment-cluster options:
segment_cluster_core_size = 8
segment_cluster_halo_hops = 1
segment_cluster_halo_topk = 12
segment_cluster_sweeps = 1
segment_cluster_rebuild_every = 10

# overlap-graph construction:
segment_cluster_graph_batches = 1
segment_cluster_row_topk = 8
segment_cluster_row_tol = 0.03
segment_cluster_edge_topk = 24
segment_cluster_edge_tol = 0.02
segment_cluster_use_h = False

# overlap penalty:
segment_cluster_penalty_enable = True
segment_cluster_penalty_mu0 = 1e-3
segment_cluster_penalty_mu_decay = 0.98
segment_cluster_penalty_mu_min = 0.0
segment_cluster_penalty_curv_diag = True
segment_cluster_log = True
#endregion


def pb011_function(x):
    """PB011 target: y = x0 * (x1 + x2*x3*sin(x4)), with x in [1,5]^5."""
    return x[:, 0:1] * (x[:, 1:2] + x[:, 2:3] * x[:, 3:4] * torch.sin(x[:, 4:5]))


def build_synthetic_pb011_data_loaders(*, batch_size, n_train, n_val, dtype, seed):
    """Create train/val dataloaders for synthetic PB011 data."""
    x_min = 1.0
    x_max = 5.0
    Nxvars = 5
    Nyvars = 1

    g = torch.Generator(device='cpu')
    g.manual_seed(int(seed))

    def _sample(n):
        x = x_min + (x_max - x_min) * torch.rand((n, Nxvars), generator=g, dtype=dtype)
        y = pb011_function(x)
        return x, y

    x_train, y_train = _sample(int(n_train))
    x_val, y_val = _sample(int(n_val))

    dataset_train = torch.utils.data.TensorDataset(x_train, y_train)
    dataset_val = torch.utils.data.TensorDataset(x_val, y_val)

    datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
    datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)
    datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
    datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    return Nxvars, Nyvars, dataset_train, dataset_val, datagen_train, datagen_train_noshuffle, datagen_val, datagen_val_noshuffle


def setup(cfg=None, filepath=None):
    # region Load data:
    if use_synthetic_pb011_data:
        print("Using synthetic PB011 data: y = x0*(x1 + x2*x3*sin(x4)), x_i in [1,5].")
        Nxvars, Nyvars, dataset_train, dataset_val, datagen_train, datagen_train_noshuffle, datagen_val, datagen_val_noshuffle = \
            build_synthetic_pb011_data_loaders(
                batch_size=batch_size,
                n_train=ndata_select,
                n_val=ndata_select_val,
                dtype=dtype,
                seed=synthetic_seed,
            )
    else:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        if filepath is None:
            filepath = default_filepath
        if not os.path.isabs(filepath):
            filepath = os.path.join(repo_root, filepath)
            filepath = os.path.normpath(filepath)
        print("Loading data from:", filepath)
        x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
        Nyvars = y_data.shape[1]

        dataset_check = nestynet.dataloader.PhysDataset(
            filepath,
            mode='train',
            data_loader=nestynet.dataloader.get_csv_data_as_pandas,
            ndata_select=ndata_select,
            ndata_select_val=ndata_select_val,
            Nxvars=Nxvars,
            np_dtype=np_dtype,
        )
        for _ in range(0, 1):
            _net_input, _y_ref = dataset_check[0]

        dataset_train = nestynet.dataloader.PhysDataset(
            filepath,
            mode='train',
            data_loader=nestynet.dataloader.get_csv_data_as_pandas,
            ndata_select=ndata_select,
            ndata_select_val=ndata_select_val,
            Nxvars=Nxvars,
            np_dtype=np_dtype,
        )
        datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

        dataset_val = nestynet.dataloader.PhysDataset(
            filepath,
            mode='validation',
            data_loader=nestynet.dataloader.get_csv_data_as_pandas,
            ndata_select=ndata_select,
            ndata_select_val=ndata_select_val,
            Nxvars=Nxvars,
            np_dtype=np_dtype,
        )
        datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print("Number of x variables: ", Nxvars)
    print("Number of y variables: ", Nyvars)
    Nout_size = Nyvars
    print("Number of variables output by non-linear function: ", Nout_size)
    #endregion

    # region Define the model and optimizer
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}, data type: {dtype}")

    model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)

    print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

    params = list(model.parameters())


    def seg_factory(dataloader):
        def factory(_optim):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(num_segments), block_size_target=block_size_target)
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory


    residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        if enable_segment_cluster:
            cfg = nestynet.optimizer.LMConfig(
                LM_strategy="direct_solve",
                spla_enable=False,
                log_file="optimizer_ras.log",
                iter_info=10,
                segment_cluster_enable=True,
                segment_cluster_rebuild_every=segment_cluster_rebuild_every,
                segment_cluster_sweeps=segment_cluster_sweeps,
                segment_cluster_core_size=segment_cluster_core_size,
                segment_cluster_halo_hops=segment_cluster_halo_hops,
                segment_cluster_halo_topk=segment_cluster_halo_topk,
                segment_cluster_graph_batches=segment_cluster_graph_batches,
                segment_cluster_row_topk=segment_cluster_row_topk,
                segment_cluster_row_tol=segment_cluster_row_tol,
                segment_cluster_edge_topk=segment_cluster_edge_topk,
                segment_cluster_edge_tol=segment_cluster_edge_tol,
                segment_cluster_use_h=segment_cluster_use_h,
                segment_cluster_penalty_enable=segment_cluster_penalty_enable,
                segment_cluster_penalty_mu0=segment_cluster_penalty_mu0,
                segment_cluster_penalty_mu_decay=segment_cluster_penalty_mu_decay,
                segment_cluster_penalty_mu_min=segment_cluster_penalty_mu_min,
                segment_cluster_penalty_curv_diag=segment_cluster_penalty_curv_diag,
                segment_cluster_log=segment_cluster_log,
            )
        else:
            # Match fit_simple.py baseline settings.
            cfg = nestynet.optimizer.LMConfig(
                LM_strategy="direct_solve",
                spla_enable=False,
                log_file="optimizer.log",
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
        lomj = st.get("lam_over_medJ_info", st.get("lam_over_medJ_alg", None))
        lomj_str = f"{lomj:.2e}" if (lomj is not None and math.isfinite(lomj)) else "n/a"
        mu = st.get("segment_cluster_mu", None)
        overlap_diag = st.get("segment_overlap_diag", None)
        overlap_w = st.get("segment_overlap_edge_weight", None)
        n_seg = int(overlap_diag.numel()) if torch.is_tensor(overlap_diag) else 0
        n_edge = int(overlap_w.numel()) if torch.is_tensor(overlap_w) else 0
        print(
            f"[diag] it={ctx['it']} λ={ctx['lam']:.2e} pcg_its={getattr(opt,'_last_pcg_its',-1)} "
            f"ρ̂={st.get('spla_rho_hat', None)} r_used={st.get('spla_r_used', 0)} "
            f"scaled={opt.parameter_scaling} λ/medJ≈{lomj_str} "
            f"segμ={mu} segS={n_seg} segE={n_edge}"
        )

    if enable_segment_cluster:
        lm_optimizer.add_reporter(diag_report)

    return lm_optimizer

if __name__ == "__main__":
    lm_optimizer = setup()

    # region Train the model
    training_losses_LM = []
    validation_losses_LM = []

    for epoch in range(Epochs_LM+1):
        loss, loss_val = lm_optimizer.step() # chisq
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        if epoch%10==0: print(epoch, loss, loss_val)
        if lm_optimizer.state['halt']:
            print(f"Training halted at epoch {epoch+1}")
            break
    #endregion
