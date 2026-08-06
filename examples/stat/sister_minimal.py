# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""From a noisy spectral line to scientific uncertainties in a few calls.

Fit a small synthetic emission-line spectrum, turn the converged fit into its
generative sister with one line, and obtain a coherent profile band plus
posterior intervals for the line centroid and integrated flux.  The example
keeps the known truth visible so every reported uncertainty can be checked.
"""

import numpy as np
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.stat import SisterModel, interval

SEED = 19
CONTINUUM = 0.18
LINE_CENTER = 0.35
LINE_WIDTH = 0.62
LINE_AMPLITUDE = 1.25
N_DRAWS = 2000

initialize_environment(seed=SEED)


def true_spectrum(wavelength):
    """A calibrated continuum plus one Gaussian emission line."""
    z = (wavelength - LINE_CENTER) / LINE_WIDTH
    return CONTINUUM + LINE_AMPLITUDE * np.exp(-0.5 * z**2)


# ---- noisy observations -----------------------------------------------------
rng = np.random.default_rng(SEED)
wavelength = np.linspace(-2.5, 3.0, 72)
sigma = np.full_like(wavelength, 0.035)
observed = true_spectrum(wavelength) + sigma * rng.standard_normal(wavelength.size)

X = torch.tensor(wavelength, dtype=dtype).unsqueeze(1)
Y = torch.tensor(observed, dtype=dtype).unsqueeze(1)
S = torch.tensor(sigma, dtype=dtype).unsqueeze(1)

# ---- an ordinary NestyNet fit -----------------------------------------------
n_segments = 6
model = nestynet.nets.NestyNet_Model("G_Model", 1, 1, n_segments, 0.15, dtype, "cpu")
dataloader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X, Y, S), batch_size=wavelength.size, shuffle=False
)


def residual_factory(_optimizer):
    adaptor = nestynet.adaptors.SegmentedAdaptor(
        model, segments=torch.arange(n_segments)
    )
    return nestynet.optimizer.ResidualsModule(
        [adaptor], dataloader=dataloader, device="cpu"
    )


config = nestynet.optimizer.LMConfig(
    LM_strategy="direct_solve",
    spla_enable=False,
    max_iter=1200,
    iter_check=100,
    chisq_tol=1e-4,
    verbose=False,
    # In one input dimension every nonzero K direction is colinear by
    # construction, so the general high-dimensional warning is not useful.
    colinearity_warning_enable=False,
)
optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
    list(model.parameters()), [residual_factory], cfg=config
)
for _ in range(config.max_iter):
    optimizer.step()
    if optimizer.state.get("halt"):
        break

with torch.no_grad():
    chi2 = float((((model(X) - Y) / S) ** 2).sum())
n_params = sum(parameter.numel() for parameter in model.parameters())
dof = wavelength.size - n_params
print(
    f"fit quality: reduced chi^2 = {chi2 / dof:.3f} "
    f"({chi2:.1f} for {dof} dof; values near one are noise-level fits)"
)

# ---- the whole Paper II construction ----------------------------------------
sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior")

with torch.no_grad():
    standardized_residual = ((Y - model(X)) / S).reshape(-1)
stationarity = sister.curvature.stationarity(standardized_residual)
print(
    f"sister: retained curvature rank {sister.curvature.rank}/{n_params}; "
    f"stationary = {stationarity.stationary} "
    f"(correction {stationarity.standardized_data_correction_rms:.2e} sigma RMS)"
)

# 1) A pointwise 68% band from coherent whole-profile draws.
grid = torch.linspace(-2.5, 3.0, 300, dtype=dtype).unsqueeze(1)
profile_draws = sister.function_draws(
    grid,
    n=N_DRAWS,
    generator=torch.Generator().manual_seed(SEED + 1),
)
lo, hi = np.percentile(profile_draws.numpy(), [16, 84], axis=0)
truth_on_grid = true_spectrum(grid[:, 0].numpy())
coverage = np.mean((truth_on_grid >= lo) & (truth_on_grid <= hi))
print(
    f"profile band: mean 68% half-width {np.mean(0.5 * (hi - lo)):.4f}; "
    f"truth inside over {100.0 * coverage:.0f}% of the wavelength grid"
)

# 2) A one-curvature-solve uncertainty for the intensity at line center.
center = torch.tensor([[LINE_CENTER]], dtype=dtype)
center_gradient = sister.prediction_jacobian(center).reshape(-1)
center_sigma = sister.scalar_std_from_gradient(center_gradient)
with torch.no_grad():
    center_fit = float(model(center).reshape(-1)[0])
center_truth = float(true_spectrum(LINE_CENTER))
print(
    f"line-center intensity: {center_fit:.4f} +/- {center_sigma:.4f} (one solve); "
    f"truth {center_truth:.4f}"
)

# 3) Push the same posterior through nonlinear scientific summaries.  Every
# draw supplies one coherent profile, so its centroid and flux stay correlated.
grid_1d = grid[:, 0]


def line_summary(predict):
    excess = predict(grid).reshape(-1) - CONTINUUM
    flux = torch.trapezoid(excess, x=grid_1d)
    centroid = torch.trapezoid(grid_1d * excess, x=grid_1d) / flux
    return torch.stack((centroid, flux))


summaries = sister.push(
    line_summary,
    n=N_DRAWS,
    generator=torch.Generator().manual_seed(SEED + 2),
)
true_excess = torch.tensor(truth_on_grid - CONTINUUM, dtype=dtype)
true_flux = float(torch.trapezoid(true_excess, x=grid_1d))
true_centroid = float(torch.trapezoid(grid_1d * true_excess, x=grid_1d) / true_flux)

for name, samples, truth in (
    ("line centroid", summaries[:, 0], true_centroid),
    ("integrated flux", summaries[:, 1], true_flux),
):
    median, lower, upper = interval(samples)
    print(
        f"{name:15s}: {median:.4f}  CI68 [{lower:.4f}, {upper:.4f}]; "
        f"truth {truth:.4f}; covered = {'yes' if lower <= truth <= upper else 'NO'}"
    )
