# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (image fit example,
# matrix-free with automatic SPLA).  Identical to fit_image.py except that
# the inner solve runs LM_strategy='matfree': spla_enable/nystrom_enable are
# left at their tri-state defaults, so the automatic SPLA recipes (including
# the spectral Nystrom level) engage on the mixture-density model, and a
# route-telemetry summary is printed at the end of the run.

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import astropy.io.fits as fits
import matplotlib.pyplot as plt
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment, np_dtype

prng_global = initialize_environment(seed=42)
#endregion

# region Set up the choices for this run:

Epochs_LM = 200                        # Number of epochs to run LM for
Time_max_LM = 600                      # Maximum time allowed for LM to run (in seconds). Use None for no time limit

# Data choices:
filepath = 'data/artificial_sky_with_stars.fits'
batch_size=100*100
ndata_select=batch_size*1              # training   dataset size
ndata_select_val=batch_size*1         # validation dataset size

# Model and parameter choices
model_base_name = 'P_Model'            # This model supports parameter batching, as it has methods that allow parameters to be switched on and off dynamically
block_size_target = None               # number of segments to process in a block (use None to set this dynamically to the number of segments in the model)

Gmodel_scale = 0.1                     # The scale of the initial random weights for the NestyNet model
num_segments = 100                      # The NestyNet model has Nx_size*(Nx_size*num_segments + 2*num_segments) parameters

# LM options:
use_quadratic_extrapolation = True    # use a quadratic fit to extrapolate along the parameter path? (recommended)
shuffle_parameters = False             # shuffle the parameters                             (only relevant when adopting parameter batching)

double_precision = True                # use double precision for all computations
repeatable_runs = True                 # make runs repeatable (if True, set seed below)
#endregion

# region Make an image

# Image dimensions
img_size = 100
num_stars = num_segments

brightness_scale = 0.1  # Scale for the exponential distribution

# Generate blank sky with uniform noise
sky = torch.randn(img_size, img_size) * 20.0  # Adjust noise level as needed
sky = torch.randn(img_size, img_size) * 20.0  # Adjust noise level as needed
sky = torch.randn(img_size, img_size) * 20.0  # Adjust noise level as needed

# Parameters for stars
sigma = 2.0

star_positions = []
noise_std = 1.0  # Standard deviation of the noise
star_positions_noisy = []

# Generate stars with random positions and brightness
for _ in range(num_stars):
    # Random brightness for the star using an exponential distribution
    brightness = torch.distributions.Exponential(brightness_scale).sample().item()

    # Ensure brightness is within a specific range if needed
    brightness = brightness*10.0
    # print("brightness",brightness)

    # Random brightness for the star
    # brightness = torch.rand(1).item() * 100.0 + 5.0 # Range of brightness

    x0 = 10 + torch.rand(1).item() * (img_size - 20)
    y0 = 10 + torch.rand(1).item() * (img_size - 20)

    # Add normally distributed noise to the position
    x0_noisy = x0 + torch.normal(mean=0.0, std=noise_std, size=(1,)).item()
    y0_noisy = y0 + torch.normal(mean=0.0, std=noise_std, size=(1,)).item()

    star_positions.append((x0, y0))
    star_positions_noisy.append((x0_noisy, y0_noisy))

    # Create a meshgrid of coordinates
    y, x = torch.meshgrid(torch.arange(img_size), torch.arange(img_size), indexing='ij')

    # Calculate the 2D Gaussian for the star
    gauss_star = brightness * torch.exp(-(((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2)))

    # Add the star to the sky
    sky += gauss_star*1

# Normalize the sky to create a probability map
total_counts = torch.sum(sky)
probability_map = sky / total_counts

# Convert to numpy for saving
probability_map_np = probability_map.numpy()

# Save the image as a FITS file
filepath = 'data/artificial_sky_with_stars_probability_map.fits'
hdu = fits.PrimaryHDU(probability_map_np)
hdu.writeto(filepath, overwrite=True)

# Sort star_positions_noisy based on the second entry (y0_noisy)
sorted_indices = sorted(range(len(star_positions_noisy)), key=lambda i: star_positions_noisy[i][1])
star_positions_noisy_sorted = [star_positions_noisy[i] for i in sorted_indices]
star_positions_sorted = [star_positions[i] for i in sorted_indices]

# Update the original lists with the sorted ones
star_positions_noisy = star_positions_noisy_sorted
star_positions = star_positions_sorted

# Display the image

plt.figure(figsize=(10, 6))
plt.imshow(probability_map_np[10:-10, 10:-10], cmap='viridis', origin='lower')
# plt.colorbar()
plt.axis('off')  # Hide the axis ticks and labels
plt.show()
#endregion

# region Load data and check visually to make sure all is OK:

x_data, y_data, Nxvars = nestynet.dataloader.get_fits_image_data_as_pandas(filepath)
print("Number of x variables: ", Nxvars)
Nyvars = y_data.shape[1]

dataset_kwargs = dict(
    data_loader=nestynet.dataloader.get_fits_image_data_as_pandas,
    ndata_select=ndata_select,
    ndata_select_val=ndata_select_val,
    allow_overlap=True,  # This example intentionally fits and validates on the full image.
    Nxvars=Nxvars,
    np_dtype=np_dtype,
)

dataset_check  = nestynet.dataloader.PhysDataset(filepath, mode='train', **dataset_kwargs)

for i in range(0,1):
    net_input, y_ref = dataset_check[0]

net_input.shape, y_ref.shape
#endregion

# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

model = nestynet.nets.NestyNet_Model(model_base_name, Nyvars, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device)
model.to(dtype)

# Re-initialize self.b_fixed using star_positions
for b_fixed, pos in zip(getattr(model, model_base_name).b_pieces_fixed, star_positions_noisy):
    pos_tensor = torch.tensor(pos, dtype=dtype, device=b_fixed.data.device)   # Convert position to tensor with correct dtype and device
    pos_tensor = pos_tensor.view_as(b_fixed.data)                             # Ensure the tensor has the correct shape
    b_fixed.data.copy_(pos_tensor)                                            # Update the parameter data

can_implement_blocks = model.setup_parameter_blocks()


dataset_train  = nestynet.dataloader.PhysDataset(filepath,mode='train', **dataset_kwargs)
datagen_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_train_noshuffle = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

dataset_val  = nestynet.dataloader.PhysDataset(filepath,mode='validation', **dataset_kwargs)
datagen_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, drop_last=True)
datagen_val_noshuffle = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=False, drop_last=True)

print("Size of datasets: training: ", len(dataset_train)," validation: ", len(dataset_val))

# Define optimizer parameters
lr = 1.0e-3
wd = 0.0

params = list(model.parameters())

sgd_optimizer  = torch.optim.Adam(params, lr=lr, weight_decay=wd)

lbfgs_optimizer = torch.optim.LBFGS(params, lr=lr, max_iter=20, history_size=10, line_search_fn="strong_wolfe")


seg_adapt = nestynet.adaptors.SegmentedAdaptor(model)      # analytic

def seg_factory(dataloader):
    def factory(_optim):
        return nestynet.optimizer.ResidualsModule(
            providers=[seg_adapt],
            dataloader=dataloader,
            device=device,
        )
    return factory

residual_module_factories     = [seg_factory(datagen_train_noshuffle)]

# Matrix-free strategy; spla_enable / nystrom_enable stay at their tri-state
# defaults (None), which resolves to automatic SPLA with the spectral level.
cfg = nestynet.optimizer.LMConfig(verbose=True, LM_strategy='matfree', chisq_tol=1e-16,
                                  Time_max=Time_max_LM,)
lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(params, residual_module_factories, cfg=cfg)

# endregion

# region Run Levenberg-Marquardt optimization

training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM+1):
    loss, loss_val = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break

# SPLA / Nystrom route telemetry for the run
st = lm_optimizer.state
print(
    f"[fit_image_SPLA] final chisq {training_losses_LM[-1]:.6e} after {epoch+1} epochs | "
    f"route={st.get('spla_route_label')} | solve={st.get('spla_solve_status')} | "
    f"step={st.get('spla_step_status')} | nystrom_rank={st.get('nystrom_rank')} | "
    f"nystrom_solver_ms={st.get('nystrom_route_ms_total')}"
)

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

model_parameters = torch.cat([p.view(-1) for p in lm_optimizer.params])
#endregion

# region Store data and plot
x_list = []
y_list = []
y_diff_list = []

# Iterate over batches
for batch_data in datagen_train_noshuffle:
    mod = lm_optimizer.residual_modules[0]
    x, y, *_ = mod.get_data_batch(batch_data, device)
    y_pred = mod.eval_batch(model_parameters, x, y, return_residuals=False)

    y_diff = y.flatten() - y_pred.flatten()

    # Append data to lists
    x_list.append(x.cpu())
    y_list.append(y.cpu())
    y_diff_list.append(y_diff.cpu())

# Concatenate lists into tensors
x_all = torch.cat(x_list, dim=0)
y_all = torch.cat(y_list, dim=0)
y_diff_all = torch.cat(y_diff_list, dim=0)

# Here we assume x_all[:, 0] and x_all[:, 1] are the coordinates
x_coords = x_all[:, 0].detach().numpy()
y_coords = x_all[:, 1].detach().numpy()
y_diff_np = y_diff_all[:].detach().numpy()

# Create a 2D grid for plotting
grid_size = int(torch.sqrt(torch.tensor(x_all.shape[0])).item())
y_diff_grid = y_diff_np.reshape(grid_size, grid_size)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Display the first image
axes[0].imshow(probability_map_np[10:-10, 10:-10], cmap='viridis', origin='lower')
axes[0].axis('off')  # Hide the axis ticks and labels
axes[0].set_title('Data map')

# Display the second image
axes[1].imshow(y_diff_grid[10:-10, 10:-10], cmap='viridis', origin='lower')
axes[1].axis('off')  # Hide the axis ticks and labels
axes[1].set_title('Difference between data and model')

# Show the plots
plt.show()


# Save the image as a FITS file
fitsdata_name = 'data/artificial_sky_residuals_SPLA.fits'
hdu = fits.PrimaryHDU(y_diff_grid)
hdu.writeto(fitsdata_name, overwrite=True)
#endregion
