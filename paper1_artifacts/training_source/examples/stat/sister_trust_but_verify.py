# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""The sister checks tangent adequacy before an interval is trusted.

Two stationary fits see the same kind of noisy emission line.  The first has
modest capacity; the second has more parameters than observations and nearly
interpolates the noise.  The tangent diagnostic then counts directions whose
quadratic response is already larger than their linear response at one
posterior sigma.  Those directions call for a prior, cutoff audit, or refits;
they are reported rather than silently removed.
"""

import numpy as np
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.stat import SisterModel

SEED = 19
CONTINUUM = 0.18
LINE_CENTER = 0.35
LINE_WIDTH = 0.62
LINE_AMPLITUDE = 1.25


def true_spectrum(wavelength):
    z = (wavelength - LINE_CENTER) / LINE_WIDTH
    return CONTINUUM + LINE_AMPLITUDE * np.exp(-0.5 * z**2)


def fit(n_segments, n_points, max_iter):
    initialize_environment(seed=SEED)
    rng = np.random.default_rng(SEED)
    wavelength = np.linspace(-2.5, 3.0, n_points)
    sigma = np.full_like(wavelength, 0.035)
    observed = true_spectrum(wavelength) + sigma * rng.standard_normal(n_points)
    X = torch.tensor(wavelength, dtype=dtype).unsqueeze(1)
    Y = torch.tensor(observed, dtype=dtype).unsqueeze(1)
    S = torch.tensor(sigma, dtype=dtype).unsqueeze(1)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, n_segments, 0.15, dtype, "cpu"
    )
    dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, Y, S), batch_size=n_points, shuffle=False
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
        max_iter=max_iter,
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
    return model, X, Y, S


def report(label, n_segments, n_points, max_iter):
    model, X, Y, S = fit(n_segments, n_points, max_iter)
    sister = SisterModel.from_fit(model, X, Y, S, flavor="posterior")
    n_params = sum(parameter.numel() for parameter in model.parameters())
    with torch.no_grad():
        standardized_residual = ((Y - model(X)) / S).reshape(-1)
        chi2 = float((standardized_residual**2).sum())

    stationarity = sister.curvature.stationarity(standardized_residual)
    if not stationarity.stationary:
        raise RuntimeError(
            f"{label} fit is not stationary: correction="
            f"{stationarity.standardized_data_correction_rms:.3e} sigma RMS"
        )

    grid = torch.linspace(-2.5, 3.0, 200, dtype=dtype).unsqueeze(1)
    adequacy = sister.tangent_adequacy(grid, chi_min=1.0, effect_atol=1e-6)
    chi = adequacy["chi"].numpy()
    flagged = adequacy["flagged"].numpy()

    if n_points > n_params:
        quality = (
            f"chi2/dof={chi2:.1f}/{n_points - n_params}="
            f"{chi2 / (n_points - n_params):.3f}"
        )
    else:
        quality = (
            f"chi2/N={chi2:.1f}/{n_points}={chi2 / n_points:.3f}; "
            "P>N interpolation regime"
        )

    print(
        f"{label}: P={n_params}, N={n_points}, {quality}; "
        f"retained rank={chi.size}"
    )
    print(
        f"  stationary (correction "
        f"{stationarity.standardized_data_correction_rms:.2e} sigma RMS); "
        f"flagged tangent directions={int(flagged.sum())}"
    )
    if flagged.any():
        print(
            "  smallest flagged chi values: "
            f"{np.array2string(np.sort(chi[flagged])[:6], precision=3)}"
        )
    print()
    return int(flagged.sum())


print("tangent-adequacy self-check (chi = linear / quadratic response):\n")
n_modest = report("modest fit         ", 4, 72, 800)
n_over = report("over-parameterized", 18, 48, 2500)
if n_over <= n_modest:
    raise RuntimeError(
        "the over-parameterized example did not increase tangent-inadequate directions"
    )
print(
    f"over-parameterization increases flagged directions from {n_modest} to {n_over}.\n"
    "The diagnostic exposes the danger before an interval is quoted; use an\n"
    "explicit prior, a cutoff audit, or perturbed-data refits before proceeding."
)
