# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization using MaskedProviderAdaptor
# This example demonstrates how to freeze certain parameters during training.

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.adaptors import freeze_segments
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
#endregion


# region Set up the choices for this run:
Epochs_LM = 200                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
default_filepath = 'data/pb011_I_12_11_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching
block_size_target = None               # number of segments to process in a block

Gmodel_scale = 0.1                     # The scale of the initial random weights
num_segments = 20                      # The NestyNet model segments

# Masking choices:
# Choose which segments to freeze (train only the remaining segments)
frozen_segments = list(range(0, 10))   # Freeze segments 0-9, train segments 10-19

# LM options:
use_quadratic_extrapolation = True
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

    params = list(model.parameters())


    def seg_factory_masked(dataloader):
        """Factory that creates a masked adaptor with frozen segments."""
        def factory(_optim):
            # Create the base segmented adaptor
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model,
                segments=torch.arange(num_segments),
                block_size_target=block_size_target
            )

            # Wrap with MaskedProviderAdaptor to freeze specified segments
            # freeze_segments() freezes all parameters belonging to the given segment IDs
            masked_adapt = freeze_segments(seg_adapt, frozen_segments)

            print(f"Total parameters: {masked_adapt.num_parameters()}")
            print(f"Free parameters:  {masked_adapt.n_free}")
            print(f"Frozen segments:  {frozen_segments}")

            return nestynet.optimizer.ResidualsModule(
                providers=[masked_adapt],
                dataloader=dataloader,
                device=device,
            )
        return factory


    residual_module_factories     = [seg_factory_masked(datagen_train_noshuffle)]
    residual_module_factories_val = [seg_factory_masked(datagen_val_noshuffle)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve", spla_enable=False, log_file="optimizer_mask.log")

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        residual_module_factories_val=residual_module_factories_val,
        cfg=cfg
    )

    return lm_optimizer, model

if __name__ == "__main__":
    lm_optimizer, model = setup()

    # Get the masked adaptor from the residual module to access frozen indices
    # The adaptor stores theta_fixed in OSTP order, matching free_idx/fixed_idx
    rm = lm_optimizer.residual_modules[0]
    masked_adaptor = rm.providers[0]

    # Store initial values of frozen segment parameters (in OSTP order)
    initial_frozen = masked_adaptor.theta_fixed[masked_adaptor.fixed_idx].clone()

    print(f"\nFrozen parameters: {len(masked_adaptor.fixed_idx)}")
    print(f"Free parameters: {len(masked_adaptor.free_idx)}")
    print(f"Initial frozen sum: {initial_frozen.sum().item():.6f}")

    # region Train the model
    training_losses_LM = []
    validation_losses_LM = []

    print("\nStarting training with frozen segments...")
    for epoch in range(Epochs_LM+1):
        loss, loss_val = lm_optimizer.step()
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        if lm_optimizer.state['halt']:
            print(f"Training halted at epoch {epoch+1}")
            break
    #endregion

    # Verify frozen parameters didn't change
    # theta_fixed and fixed_idx are both in TSOP order (after friend's patch)
    final_params_tsop = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    final_frozen = final_params_tsop[masked_adaptor.fixed_idx]

    max_diff = (initial_frozen - final_frozen).abs().max().item()
    print(f"\nMax change in frozen parameters: {max_diff:.2e}")
    if max_diff < 1e-10:
        print("SUCCESS: Frozen parameters remained unchanged!")
    else:
        print("WARNING: Frozen parameters changed during training!")
