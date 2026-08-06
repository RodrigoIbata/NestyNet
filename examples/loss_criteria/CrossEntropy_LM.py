# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (binary cross-entropy classification)
#
# Binary classification via a single logit (Nout=1) + sigmoid.
# The deviance residual r = sign(y-p)*sqrt(2*BCE) is diagonal in (f,y),
# so it is compatible with LossAdaptor's diagonal dphi_df assumption.

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 1000                       # Number of epochs to run LM for

# Data choices:
filepath = 'data/CrossEntropy.csv'
batch_size = 5000
ndata_select = batch_size * 1          # training   dataset size
ndata_select_val = batch_size * 1      # validation dataset size

# Model and parameter choices
model_base_name = 'G_Model'
Gmodel_scale = 0.1                     # The scale of the initial random weights
num_segments = 10                      # Number of segments
#endregion

# region Generate synthetic dataset
torch.manual_seed(42)
np.random.seed(42)

centers = [(0, 0), (2, 2)]
X = []
y = []

n_samples_per_class = 50000

for class_idx, (mx, my) in enumerate(centers):
    x_coord = np.random.normal(mx, 0.5, n_samples_per_class)
    y_coord = np.random.normal(my, 0.5, n_samples_per_class)
    X.extend(list(zip(x_coord, y_coord)))
    y.extend([class_idx] * n_samples_per_class)

# Convert to DataFrame and save
df = pd.DataFrame(X, columns=['x0', 'x1'])
df['y'] = y
df = df.sample(frac=1, random_state=42)
df.to_csv(filepath, index=False)
#endregion

# region Load data and check visually to make sure all is OK:

x_data, y_data, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
print("Number of x variables: ", Nxvars)
Nout_size = 1                          # single logit for binary classification
print("Number of variables output by non-linear function: ", Nout_size)
#endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)

model = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device)
model.to(dtype)
can_implement_blocks = model.setup_parameter_blocks()

dataset_train = nestynet.dataloader.PhysDataset(filepath, mode='train', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val = nestynet.dataloader.PhysDataset(filepath, mode='validation', data_loader=nestynet.dataloader.get_csv_data_as_pandas, ndata_select=ndata_select, ndata_select_val=ndata_select_val, Nxvars=Nxvars, np_dtype=np_dtype)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train), " validation: ", len(dataset_val))

params = list(model.parameters())


# --- Binary cross-entropy deviance residual ---
# r = sign(y - p) * sqrt(2 * BCE)   where p = sigmoid(f)
# dr/df = -|p - y| / sqrt(2 * BCE)  (always non-positive)

def phi_bce(f, y):
    p = torch.sigmoid(f)
    bce = F.binary_cross_entropy_with_logits(f, y, reduction='none')
    return torch.sign(y - p) * torch.sqrt(2.0 * bce)

def dphi_df_bce(f, y):
    p = torch.sigmoid(f)
    bce = F.binary_cross_entropy_with_logits(f, y, reduction='none')
    return -(p - y).abs() / torch.sqrt(2.0 * bce.clamp(min=1e-300))


bce_adaptor = nestynet.adaptors.LossAdaptor(
        base=nestynet.adaptors.SegmentedAdaptor(model),
        phi=phi_bce,
        dphi_df=dphi_df_bce)

def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[bce_adaptor],
            dataloader=dataloader,
            device=device,
        )
    return factory


residual_module_factories = [seg_factory(datagen_train_noshuffle)]
val_factories = [seg_factory(datagen_val_noshuffle)]

cfg = nestynet.optimizer.LMConfig(
    verbose=True,
    iter_info=10,
    LM_strategy='direct_solve',
)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params,
        residual_module_factories,
        val_residual_module_factories=val_factories,
        cfg=cfg)

# endregion

# region Run Levenberg-Marquardt optimization

# Diagnostic: check initial model output
with torch.no_grad():
    x_sample = torch.tensor(x_data[:100].values, dtype=dtype, device=device)
    y_sample = torch.tensor(y_data[:100].values, dtype=dtype, device=device)
    f_init = model(x_sample)
    print(f"Initial f: min={f_init.min().item():.6f}, max={f_init.max().item():.6f}, mean={f_init.mean().item():.6f}")
    r_init = phi_bce(f_init, y_sample)
    print(f"Initial residual: min={r_init.min().item():.6f}, max={r_init.max().item():.6f}")
    print(f"Initial chisq estimate: {(r_init**2).sum().item():.2f}")

training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM):
    loss, loss_val = lm_optimizer.step()
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break

# endregion

# region Evaluate accuracy
with torch.no_grad():
    x_val = torch.tensor(dataset_val.x_arr, dtype=dtype, device=device)
    y_val = torch.tensor(dataset_val.y_ref_arr, dtype=dtype, device=device).squeeze()
    f_val = model(x_val).squeeze()
    pred_val = (torch.sigmoid(f_val) > 0.5).to(dtype)
    accuracy = (pred_val == y_val).float().mean().item()
    print(f"\nValidation accuracy: {accuracy*100:.1f}%")
# endregion

# region Plot: learning curve + decision boundary
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Learning curve
axes[0].plot(range(1, len(training_losses_LM)+1), training_losses_LM, label='Training Loss')
if any(v is not None for v in validation_losses_LM):
    axes[0].plot(range(1, len(validation_losses_LM)+1), validation_losses_LM, label='Validation Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_yscale('log')
axes[0].set_title('Learning Curve')
axes[0].legend()

# Decision boundary
xx = np.linspace(-2, 4, 200)
yy = np.linspace(-2, 4, 200)
XX, YY = np.meshgrid(xx, yy)
grid = torch.tensor(np.column_stack([XX.ravel(), YY.ravel()]), dtype=dtype, device=device)

with torch.no_grad():
    ZZ = torch.sigmoid(model(grid)).cpu().numpy().reshape(XX.shape)

# Plot a subset of training data
x_np = dataset_train.x_arr
y_np = dataset_train.y_ref_arr.squeeze()
idx0 = y_np == 0
idx1 = y_np == 1
axes[1].scatter(x_np[idx0, 0][:500], x_np[idx0, 1][:500], c='blue', alpha=0.3, s=10, label='Class 0')
axes[1].scatter(x_np[idx1, 0][:500], x_np[idx1, 1][:500], c='red', alpha=0.3, s=10, label='Class 1')
axes[1].contour(XX, YY, ZZ, levels=[0.5], colors='k', linewidths=2)
axes[1].contourf(XX, YY, ZZ, levels=[0, 0.5, 1], colors=['blue', 'red'], alpha=0.1)
axes[1].set_xlabel('x0')
axes[1].set_ylabel('x1')
axes[1].set_title(f'Decision Boundary (accuracy={accuracy*100:.1f}%)')
axes[1].legend()
axes[1].set_xlim(-2, 4)
axes[1].set_ylim(-2, 4)

plt.tight_layout()
plt.show()
# endregion
