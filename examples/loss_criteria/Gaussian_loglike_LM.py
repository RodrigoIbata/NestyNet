# NestyNet with Levenberg-Marquardt optimization (loglike example)

# region imports
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np, torch
import pandas as pd

import nestynet
import matplotlib.pyplot as plt

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 1000                       # Number of epochs to run LM for
Time_max_LM = 600                      # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/Gaussian_data.csv'
batch_size=10000
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1          # validation dataset size

# Model and parameter choices
model_base_name = 'P_Model'            # mixture model of Gaussians
block_size_target = None               # number of parameters to process in a block (use None to set this dynamically to the number of parameters in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the GradNET model
num_segments = 5                       # The GradNET model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadractic_extrapolation = True    # use a quadractic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = True              # shuffle the parameters                             (only relevant when adopting parameter batching)

double_precision = True                # use double precision for all computations
repeatable_runs = True                 # make runs repeatable (if True, set seed below)
#endregion

# region Generate synthetic dataset
torch.manual_seed(42)  # for reproducibility
batch_size = ndata_select
true_mean, true_std = 3.0, 2.0
x = torch.normal(true_mean, true_std, size=(batch_size, 1))

# Save to CSV
df = pd.DataFrame({
    'x0': x.numpy().flatten(),
    'y': np.ones(batch_size)
})
df.to_csv(filepath, index=False)
#endregion

# region Load data and check visually to make sure all is OK:

x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
print("Number of x variables: ", Nxvars)
Nyvars = y_data.shape[1]
print("Number of y variables: ", Nyvars)
Nout_size = Nyvars
print("Number of variables output by non-linear function: ", Nout_size)
#endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)

model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device)
model.to(dtype)
can_implement_blocks = model.setup_parameter_blocks()

dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

# Define optimizer parameters
lr = 1.0e-3
wd = 0.0

params = list(model.parameters())


def phi_least_squares(f,y):          # fall-back
    return y - f

def phi_likelihood(f,y):
    return torch.sign(1-f) * torch.sqrt(2*(f - torch.log(f) - 1))

def dphi_df_likelihood(f,y):
    return -torch.sign(1-f) * (1 - 1/f) / torch.sqrt(2*(f - torch.log(f) - 1))

likel_adaptor = nestynet.adaptors.LossAdaptor(
        base = nestynet.adaptors.SegmentedAdaptor(model),
        phi  = phi_likelihood,
        dphi_df = dphi_df_likelihood)

def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[likel_adaptor],
            dataloader=dataloader,
            device=device,
        )
    return factory


residual_module_factories     = [seg_factory(datagen_train_noshuffle)]


cfg = nestynet.optimizer.LMConfig(verbose=False)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, 
        residual_module_factories, 
        cfg=cfg)



# endregion

# region Run Levenberg-Marquardt optimization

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
