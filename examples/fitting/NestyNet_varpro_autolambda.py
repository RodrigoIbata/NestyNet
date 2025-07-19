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
# filepath = 'data/pb029_I_30_3_data_2D.csv' # same as pb029_I_30_3_data.csv but with y copied twice to simulate a vector function
filepath = 'data/pb029_I_30_3_data.csv'
batch_size=2000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 20                      # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadractic_extrapolation = True    # use a quadractic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = True              # shuffle the parameters                             (only relevant when adopting parameter batching)

double_precision = True                # use double precision for all computations
repeatable_runs = True                 # make runs repeatable (if True, set seed below)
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

model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device, seg_width=None).to(device)
model.to(dtype)
model.setup_parameter_blocks()
model.set_all_parameters_to_fit()

can_implement_blocks = model.setup_parameter_blocks()


dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))


params = list(model.parameters())

# Golub-Hansen rule:  λ = √ε · max diag(H_raw)
auto_lam = lambda H: torch.sqrt(H.new_tensor(torch.finfo(H.dtype).eps)) * torch.diag(H).max()

seg_adapt = nestynet.adaptors.SegmentedAdaptor(model)      # analytic
vp_adapt  = nestynet.adaptors.VarProAdaptor(seg_adapt, bias=False, lambda_reg=auto_lam)

def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[vp_adapt],
            dataloader=dataloader,
            device=device,
        )
    return factory

residual_module_factories     = [seg_factory(datagen_train_noshuffle)]
residual_module_factories_val = [seg_factory(datagen_val_noshuffle)]


cfg = nestynet.optimizer.LMConfig(verbose=False, LM_strategy='direct_solve', iter_info=25)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        residual_module_factories_val=residual_module_factories_val, 
        cfg=cfg)

# region Run the Levenberg-Marquardt optimizer

training_losses_LM = []
validation_losses_LM = []


for epoch in range(Epochs_LM):

    loss, loss_val = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break


# region Plot the learning curve
plt.figure(figsize=(10, 5))
plt.plot(range(1, epoch + 2), training_losses_LM, label='Training Loss')
plt.plot(range(1, epoch + 2), validation_losses_LM, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.yscale('log')
plt.title('Learning Curve')
plt.legend()
plt.show()
# endregion
