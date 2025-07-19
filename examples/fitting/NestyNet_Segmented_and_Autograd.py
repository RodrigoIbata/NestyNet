# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch
import matplotlib.pyplot as plt
import pandas as pd
import timeit

import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 5000                       # Number of epochs to run LM for
Time_max_LM = None                     # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/pb029_I_30_3_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 10                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadractic_extrapolation = True    # use a quadractic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = True              # shuffle the parameters                             (only relevant when adopting parameter batching)
#endregion

# region Load data and check visually to make sure all is OK:

x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
print("Number of x variables: ", Nxvars)
Nyvars = y_data.shape[1]
print("Number of y variables: ", Nyvars)
Nout_size = Nyvars
print("Number of variables output by non-linear function: ", Nout_size)

dataset_check  = nestynet.dataloader.PhysDataset(filepath, mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)

for i in range(0,1):
    net_input, y_ref = dataset_check[0]

net_input.shape, y_ref.shape
#endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)

N_mid = Nout_size + 1

seg_net = nestynet.nets.NestyNet_Model(model_base_name, N_mid, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device)
seg_net.to(dtype)
seg_net.setup_parameter_blocks()
seg_net.set_all_parameters_to_fit()

seg_params = list(seg_net.parameters())

tiny_net  = torch.nn.Sequential(torch.nn.Linear(N_mid,64), torch.nn.Tanh(), torch.nn.Linear(64,Nout_size))
tiny_net.to(dtype)

tiny_params = list(tiny_net.parameters())


dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))


seg_adapt = nestynet.adaptors.SegmentedAdaptor(seg_net, segments=torch.arange(num_segments))
tiny_adapt= nestynet.adaptors.AutogradAdaptor(tiny_net)
model  = nestynet.adaptors.SequentialAdaptor(*[seg_adapt, tiny_adapt])



# residual-module factories ---------------------------------------
def factory(loader):
    def fac(_):
        return nestynet.optimizer.ResidualsModule([model], loader, device)
    return fac

res_train = [factory(datagen_train_noshuffle)]
res_val   = [factory(datagen_val_noshuffle)]



cfg    = nestynet.optimizer.LMConfig(iter_info=25,
                                    #  LM_strategy='direct_solve',     # dense JTJ could be large
                                    #  LM_strategy='matfree',     # dense JTJ could be large
                                    #  LM_strategy='explicit',     # dense JTJ could be large
                                     )
params = list(model.parameters())
lm_optimizer    = nestynet.optimizer.Predictive_LM_Optimizer(
            params, res_train, cfg=cfg,
            residual_module_factories_val=res_val)

training_losses_LM = []
validation_losses_LM = []
param_history = []
save_frequency = 100

for epoch in range(Epochs_LM):
    loss, loss_val = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break

