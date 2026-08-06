# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""One coherent posterior, several correlated scientific deliverables.

Fit the emission line from ``sister_minimal.py`` with a compact model, certify
stationarity and tangent adequacy, then propagate one shared draw set into the
line centroid, integrated flux, RMS width, and integrated line power.  The
example also audits the numerical-rank cutoff before quoting intervals.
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
N_DRAWS = 4000
RCOND = 1e-8
AUDIT_RCOND = 1e-10

initialize_environment(seed=SEED)


def true_spectrum(wavelength):
    z = (wavelength - LINE_CENTER) / LINE_WIDTH
    return CONTINUUM + LINE_AMPLITUDE * np.exp(-0.5 * z**2)


# ---- deterministic mock spectrum and stationary fit -------------------------
rng = np.random.default_rng(SEED)
wavelength = np.linspace(-2.5, 3.0, 72)
sigma = np.full_like(wavelength, 0.035)
observed = true_spectrum(wavelength) + sigma * rng.standard_normal(wavelength.size)
X = torch.tensor(wavelength, dtype=dtype).unsqueeze(1)
Y = torch.tensor(observed, dtype=dtype).unsqueeze(1)
S = torch.tensor(sigma, dtype=dtype).unsqueeze(1)

n_segments = 4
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
    max_iter=800,
    iter_check=100,
    chisq_tol=1e-4,
    verbose=False,
    colinearity_warning_enable=False,
)
optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
    list(model.parameters()), [residual_factory], cfg=config
)
for _ in range(config.max_iter):
    optimizer.step()
    if optimizer.state.get("halt"):
        break

n_params = sum(parameter.numel() for parameter in model.parameters())
with torch.no_grad():
    standardized_residual = ((Y - model(X)) / S).reshape(-1)
    chi2 = float((standardized_residual**2).sum())
print(
    f"fit quality: reduced chi^2 = {chi2 / (wavelength.size - n_params):.3f} "
    f"({chi2:.1f} for {wavelength.size - n_params} dof)"
)

# The declared cutoff removes only numerically weak parameter directions.  We
# certify the retained function-space tangent below and compare all reported
# widths against the more permissive cutoff before trusting the result.
sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior", rcond=RCOND)
stationarity = sister.curvature.stationarity(standardized_residual)
if not stationarity.stationary:
    raise RuntimeError(
        "fit is not stationary enough for uncertainty transport: "
        f"correction={stationarity.standardized_data_correction_rms:.3e} sigma RMS"
    )

grid = torch.linspace(-2.5, 3.0, 300, dtype=dtype).unsqueeze(1)
adequacy = sister.tangent_adequacy(grid, chi_min=1.0, effect_atol=1e-6)
n_flagged = int(adequacy["flagged"].sum())
if n_flagged:
    raise RuntimeError(f"retained posterior has {n_flagged} tangent-inadequate directions")
print(
    f"certification: stationary; retained rank {sister.curvature.rank}/{n_params}; "
    "0 tangent-inadequate directions"
)

# ---- one draw set -> four deliverables, with their full correlation ----------
grid_1d = grid[:, 0]


def deliverable_samples(current_sister, *, seed):
    draws = current_sister.param_draws(
        N_DRAWS, generator=torch.Generator().manual_seed(seed)
    )

    profile_gradient = current_sister.prediction_jacobian(grid)
    with torch.no_grad():
        profile_hat = model(grid).reshape(-1)

    profile = profile_hat.unsqueeze(0) + draws @ profile_gradient.T
    excess = profile - CONTINUUM
    flux = torch.trapezoid(excess, x=grid_1d, dim=1)
    centroid = torch.trapezoid(excess * grid_1d.unsqueeze(0), x=grid_1d, dim=1) / flux
    variance = torch.trapezoid(
        excess * (grid_1d.unsqueeze(0) - centroid.unsqueeze(1)) ** 2,
        x=grid_1d,
        dim=1,
    ) / flux
    width = torch.sqrt(variance.clamp_min(0.0))
    power = torch.trapezoid(excess**2, x=grid_1d, dim=1)
    return torch.column_stack((centroid, flux, width, power)).numpy()


samples = deliverable_samples(sister, seed=SEED + 1)
truth_on_grid = torch.tensor(true_spectrum(grid_1d.numpy()) - CONTINUUM, dtype=dtype)
true_flux = float(torch.trapezoid(truth_on_grid, x=grid_1d))
true_centroid = float(
    torch.trapezoid(grid_1d * truth_on_grid, x=grid_1d) / true_flux
)
true_variance = float(
    torch.trapezoid((grid_1d - true_centroid) ** 2 * truth_on_grid, x=grid_1d)
    / true_flux
)
true_width = float(np.sqrt(true_variance))
true_power = float(torch.trapezoid(truth_on_grid**2, x=grid_1d))
truths = (true_centroid, true_flux, true_width, true_power)
names = ("line centroid", "integrated flux", "RMS line width", "line power")

print(f"deliverables from one shared set of {N_DRAWS} coherent draws:")
for name, values, truth in zip(names, samples.T, truths):
    median, lower, upper = interval(values, level=0.95)
    print(
        f"  {name:15s} = {median:+.4f}  CrI95 [{lower:+.4f}, {upper:+.4f}]  "
        f"truth {truth:+.4f}  covers: {'yes' if lower <= truth <= upper else 'NO'}"
    )

print("joint correlation matrix (shared draws preserve the dependencies):")
print(np.array2string(np.corrcoef(samples, rowvar=False), precision=2))

# ---- declared rank-cutoff audit ---------------------------------------------
audit_sister = SisterModel.from_fit(
    model, X, Y, S, flavor="posterior", rcond=AUDIT_RCOND
)
audit_samples = deliverable_samples(audit_sister, seed=SEED + 1)
widths = samples.std(axis=0, ddof=1)
audit_widths = audit_samples.std(axis=0, ddof=1)
maximum_width_change = float(np.max(np.abs(widths / audit_widths - 1.0)))
if maximum_width_change > 0.05:
    raise RuntimeError(
        "reported deliverables are sensitive to the numerical-rank cutoff: "
        f"maximum width change={100.0 * maximum_width_change:.1f}%"
    )
print(
    f"cutoff audit: rcond {AUDIT_RCOND:g} -> {RCOND:g} changes every reported "
    f"posterior width by at most {100.0 * maximum_width_change:.1f}%"
)
