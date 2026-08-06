# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (loglike example)

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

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

Gmodel_scale = 0.1                     # The scale of the initial random weights for the NestyNet model
num_segments = 5                       # The NestyNet model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadratic_extrapolation = True    # use a quadratic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = True              # shuffle the parameters                             (only relevant when adopting parameter batching)

double_precision = True                # use double precision for all computations
repeatable_runs = True                 # make runs repeatable (if True, set seed below)
#endregion

# region Generate synthetic dataset
torch.manual_seed(42)  # for reproducibility
n_samples = ndata_select + ndata_select_val
true_mean, true_std = 3.0, 2.0
x = torch.normal(true_mean, true_std, size=(n_samples, 1))

# Save to CSV
df = pd.DataFrame({
    'x0': x.numpy().flatten(),
    'y': np.ones(n_samples)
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

# Deviance residual: r = sign(1-f)*sqrt(2*(f - log f - 1))
# Minimised when f=1 at every data point (Poisson MLE).
# P_Model guarantees f>0, so log(f) is always finite in float64.
# Near f=1 the 0/0 form has a well-defined limit handled via Taylor expansion.

def phi_likelihood(f, y):
    inner = f - torch.log(f) - 1               # ≥0, with equality at f=1
    return torch.sign(1 - f) * torch.sqrt(2 * inner)

def dphi_df_likelihood(f, y):
    # dphi/df = sign(1-f)*(1-1/f) / sqrt(2*(f-log f-1))
    # At f=1 this is 0/0 with limit -1.  Use a 2nd-order Taylor branch
    # when |f-1| is small enough that the direct formula loses precision.
    u     = f - 1
    small = u.abs() < 1e-3                       # Taylor branch mask
    # --- direct branch (safe everywhere f is not ~1) ---
    inner = (f - torch.log(f) - 1).clamp(min=1e-300)
    direct = torch.sign(-u) * (1 - 1/f) / torch.sqrt(2 * inner)
    # --- Taylor branch: dphi/df ≈ -1 + u/3 - u²/36 + … ---
    taylor = -1 + u/3 - u*u/36
    return torch.where(small, taylor, direct)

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


cfg = nestynet.optimizer.LMConfig(
    verbose=True,
    iter_info=10,
    LM_strategy='direct_solve',  # Better for small problems
)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params,
        residual_module_factories,
        cfg=cfg)



# endregion

# region Run Levenberg-Marquardt optimization

# Diagnostic: check initial model output
with torch.no_grad():
    x_sample = torch.tensor(x_data[:100].values, dtype=dtype, device=device)
    f_init = model(x_sample)
    print(f"Initial f: min={f_init.min().item():.6f}, max={f_init.max().item():.6f}, mean={f_init.mean().item():.6f}")
    r_init = phi_likelihood(f_init, torch.ones_like(f_init))
    print(f"Initial residual: min={r_init.min().item():.6f}, max={r_init.max().item():.6f}")
    print(f"Initial chisq estimate: {(r_init**2).sum().item():.2f}")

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
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(range(1, epoch + 2), training_losses_LM, label='Training Loss')
axes[0].plot(range(1, epoch + 2), validation_losses_LM, label='Validation Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_yscale('log')
axes[0].set_title('Learning Curve')
axes[0].legend()

# Compare fitted density to truth
from scipy.stats import norm

x_grid = torch.linspace(-5, 11, 500, dtype=dtype, device=device).unsqueeze(1)
with torch.no_grad():
    f_pred = model(x_grid).squeeze().cpu().numpy()
x_np = x_grid.squeeze().cpu().numpy()
f_true = norm.pdf(x_np, loc=true_mean, scale=true_std)

axes[1].plot(x_np, f_true, 'k-', lw=2, label=f'True N({true_mean},{true_std}²)')
axes[1].plot(x_np, f_pred, 'r--', lw=2, label='Fitted (P_Model)')
axes[1].hist(x.numpy(), bins=60, density=True, alpha=0.3, color='grey', label='Data histogram')
axes[1].set_xlabel('x')
axes[1].set_ylabel('Density')
axes[1].set_title('Fitted vs True Density')
axes[1].legend()

plt.tight_layout()
plt.show()
# endregion
