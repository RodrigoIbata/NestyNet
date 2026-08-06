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
Epochs_LM = 10000                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
# filepath = 'data/pb029_I_30_3_data_2D.csv'
# default_filepath = 'data/pb029_I_30_3_data.csv'
# default_filepath = 'data/pb003_I_8_14_data.csv'
# default_filepath = 'data/pb011_I_12_11_data.csv'
default_filepath = 'data/pb088_III_8_54_data.csv'
# default_filepath = 'data/pb093_III_14_14_data.csv'
batch_size=5000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size
split_policy = 'contiguous'            # preserve source row order when forming the train/validation split

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = 1                  # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)
shuffle_parameters = False             # shuffle the parameters

Gmodel_scale = 0.1                     # The scale of the initial random weights for the NestyNet model
num_segments = 20                      # The NestyNet model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters
canonical_init = True                  # initialize the dual model deterministically from the training data before LM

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

    Nout_mid = Nxvars + 2
    model1 = nestynet.nets.NestyNet_Model(model_base_name, Nout_mid,  Nxvars,   n_segments, Gmodel_scale, dtype, device, seg_width=1).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model(model_base_name, Nyvars,    Nout_mid, n_segments, Gmodel_scale, dtype, device).to(device).to(dtype)


    dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, split_policy=split_policy)
    datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

    dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype, split_policy=split_policy)
    datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

    print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

    # seg_adapt0 = nestynet.adaptors.SegmentedAdaptor(model0, segments=torch.arange(num_segments), block_size_target=None, shuffle_parameters=shuffle_parameters)
    seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(model1, segments=torch.arange(n_segments), block_size_target=None, shuffle_parameters=shuffle_parameters)
    # We only support parameter batching in the final stage sub-model (as each parameter of the final stage is potentially dependent on every parameter of the previous stages).
    seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(model2, segments=torch.arange(n_segments), block_size_target=block_size_target, shuffle_parameters=shuffle_parameters)

    adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
    params = list(adapt.parameters())

    def seg_factory(dataloader):
        adaptor = [adapt]
        def factory(_optim):
            return nestynet.optimizer.ResidualsModule(
                providers=adaptor,
                dataloader=dataloader,
                device=device,
            )
        return factory


    residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve', iter_info=10, chisq_tol=1e-10,)

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params,
            residual_module_factories,
            residual_module_factories_val=residual_module_factories_val,
            cfg=cfg)

    if canonical_init:
        print("Applying canonical initialization before LM.")
        nestynet.training_utils.canonical_initialize_model(
            adapt,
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
    # endregion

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

        if lm_optimizer.state['halt']:
            print(f"Training halted at epoch {epoch+1}")
            break
    #endregion
