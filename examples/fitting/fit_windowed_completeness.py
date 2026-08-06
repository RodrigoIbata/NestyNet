# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet: Forward-modelling a selection function (observation-model layer)
# =========================================================================
# A latent intensity field lambda(x) is observed only through a survey window:
# the sky is tiled into cells, each cell's expected count is the completeness-
# weighted integral of lambda over the cell, and a slice of the domain is
# masked out entirely (completeness = 0).  We observe Poisson counts in the
# surviving cells and recover the *latent* field -- not the windowed one --
# together with an honest ambiguity band that widens across the mask, where
# the data constrain nothing and the answer is set by the prior.
#
# The chain is:
#     theta -> u(x)  (segmented model)
#           -> lambda = exp(u)                 (ExpLink: positive intensity)
#           -> mu = A lambda                    (binning + completeness operator)
#           -> Poisson deviance residual        (the exact count likelihood)
# built entirely from the analytic-derivative path -- the operator adjoint
# rides along for free, and predictive LM optimizes the true likelihood while
# staying a least-squares method.
#
# The same observation-model layer also provides binomial injection--recovery
# calibration (BinomialFamily + SigmoidLink), censored data / upper limits
# (CensoredGaussianFamily), correlated Gaussian noise, PSF/LSF convolution
# (convolution_response / FFTConvolutionResponse), an exact observed-space
# variable projection (WindowedVarProProvider), and the identifiability
# diagnostics used below (ambiguity_modes / ambiguity_report).  See
# nestynet/adaptors/{response_operators,likelihoods,observation_model,
# observation_ambiguity}.py and tests/adaptor_tests/test_observation_*.py.

# region Imports
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import (
    ExpLink,
    GaussianFamily,
    IdentityResponse,
    ObservationModelProvider,
    OutputLinkAdaptor,
    PoissonFamily,
    SegmentedAdaptor,
    ambiguity_modes,
    binning_response,
)
from nestynet.default_setup import dtype, initialize_environment

initialize_environment(seed=42)
device = torch.device("cpu")
# endregion

# region Configuration
q_nodes = 200          # latent quadrature nodes across the domain x in [0, 1]
n_cells = 25           # observed survey cells
exposure = 300.0       # sets the count level (peak expected counts per cell)
mask = (0.45, 0.65)    # completeness = 0 in this masked slice of the domain
num_segments = 10      # segmented-model capacity
# endregion


# region 1. Mock latent field and the survey window
# -----------------------------------------------------------------------------
def latent_log_intensity(x):
    # a smooth but structured log-intensity: a broad rise with a bump
    return 0.6 + 1.4 * torch.sin(np.pi * x) - 1.2 * (x - 0.3) ** 2


nodes = ((torch.arange(q_nodes) + 0.5) / q_nodes).to(dtype).unsqueeze(-1)
cell_of_node = torch.div(nodes[:, 0] * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)

# quadrature weight of each node (cell width / nodes-per-cell) and the
# completeness evaluated there -- a hard mask, but any C(x) in [0, 1] works
node_weight = torch.full((q_nodes,), float(n_cells) / q_nodes, dtype=dtype)
completeness = torch.ones(q_nodes, dtype=dtype)
completeness[(nodes[:, 0] >= mask[0]) & (nodes[:, 0] < mask[1])] = 0.0

# A maps the Q latent nodes to the M surviving cells; cells fully inside the
# mask receive no support and are dropped (kept_cells maps rows back to cells)
op, kept_cells = binning_response(
    cell_of_node, n_cells, node_weights=node_weight, completeness=completeness, drop_empty=True
)
op = op.scaled(exposure)
n_obs = op.num_rows
print(f"Latent nodes: {q_nodes}   observed cells: {n_obs} of {n_cells} "
      f"({n_cells - n_obs} dropped inside the mask)")

# draw the data: expected counts mu = A exp(u_true), then Poisson noise
lam_true = torch.exp(latent_log_intensity(nodes))
mu_true = op.matvec(lam_true)
counts = torch.poisson(mu_true)
# endregion


# region 2. Build the observation-model chain and warm-start the latent
# -----------------------------------------------------------------------------
model = nestynet.nets.NestyNet_Model(
    "G_Model", Nout_size=1, Nx_size=1, num_segments=num_segments,
    model_scale=0.3, dtype=dtype, device=device,
)
seg = SegmentedAdaptor(model, segments=torch.arange(num_segments))


def run_lm(provider, *, max_iter):
    def factory(_):
        return nestynet.optimizer.ResidualsModule([provider], dataloader=None, device=device)

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=max_iter)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
    for _ in range(max_iter):
        opt.step()
        if opt.state.get("halt"):
            break


# A count fit from a random surface starts with mu at the domain floor against
# large counts -- a stiff regime.  Warm-start the latent with a cheap Gaussian
# fit to a crude per-node log-intensity (identity window, no likelihood
# subtlety), then hand off to the true Poisson chain.  For a covered cell the
# expected count is mu ~ exposure * mean(lambda), so ln lambda ~ ln(count/exposure).
cell_to_row = torch.full((n_cells,), -1, dtype=torch.long)
cell_to_row[kept_cells] = torch.arange(n_obs)
node_row = cell_to_row[cell_of_node]
counts_at_node = torch.where(node_row >= 0, counts.reshape(-1)[node_row.clamp_min(0)],
                             counts.mean())            # neutral target under the mask
crude_log = torch.log((counts_at_node + 0.5) / exposure).unsqueeze(-1)
warm = ObservationModelProvider(
    seg, operator=IdentityResponse(q_nodes), family=GaussianFamily(), y=crude_log, x_latent=nodes,
)
run_lm(warm, max_iter=30)

# the real objective: Poisson counts observed through the window
prov = ObservationModelProvider(
    OutputLinkAdaptor(seg, ExpLink()),
    operator=op,
    family=PoissonFamily(),
    y=counts,
    x_latent=nodes,
)
run_lm(prov, max_iter=150)
# endregion


# region 3. Report the fit and the ambiguity band
# -----------------------------------------------------------------------------
dev_dof = float(prov.deviance()) / n_obs
with torch.no_grad():
    u_hat = model(nodes).reshape(-1)
covered = completeness > 0
rel = float(
    torch.linalg.vector_norm(u_hat[covered] - latent_log_intensity(nodes).reshape(-1)[covered])
    / torch.linalg.vector_norm(latent_log_intensity(nodes).reshape(-1)[covered])
)
print(f"Poisson deviance / d.o.f. : {dev_dof:.3f}  (~1 means the noise floor is reached)")
print(f"latent log-intensity recovery on the covered region : {100 * rel:.2f}% relative L2")

# The identifiability structure: which parameter combinations did the data
# constrain?  ambiguity_modes returns the generalized eigenmodes of the
# observed information relative to a prior precision, and d_obs (MacKay's
# effective dimension) counts the data-determined ones.
prior_precision = 1e-2
modes = ambiguity_modes(prov, prior_precision=prior_precision)
print(f"effective # of data-determined parameters (d_obs) : {modes['d_obs']:.2f} "
      f"of {modes['n_params']}")


# Turn the least-constrained modes into a band on the *log-intensity* field
# u = ln lambda (the model's native output): step along each ambiguity mode as
# far as an observed-deviance budget allows (capped in prior units) and record
# how far u can move.  We sweep u rather than lambda = exp(u) so a genuinely
# unconstrained direction stays bounded by the cap rather than sending the
# intensity past float range.  The band is deliberately modest even across the
# mask: a sum of softplus atoms is real-analytic, so the inductive bias
# interpolates the gap coherently -- the formal cost of the window shows up in
# d_obs above, not in a runaway envelope.
@torch.no_grad()
def log_intensity_band(n_modes=6, deviance_budget=4.0, max_scale=8.0):
    params = [p for p in model.parameters() if p.requires_grad]
    theta0 = torch.nn.utils.parameters_to_vector(params).detach().clone()
    u0 = model(nodes).reshape(-1)
    dev0 = float(prov.deviance())
    band = torch.zeros_like(u0)
    for i in range(n_modes):
        lam = float(modes["eigenvalues"][i])          # ascending: most ambiguous first
        v = modes["modes"][:, i]
        dtheta = prov._provider_ostp_to_tsop(v)        # mode -> parameter storage order
        t = max_scale if lam <= 0.0 else min((deviance_budget / lam) ** 0.5, max_scale)
        for _ in range(50):                            # backtrack to honor the budget
            worst = 0.0
            for sgn in (1.0, -1.0):
                torch.nn.utils.vector_to_parameters(theta0 + sgn * t * dtheta, params)
                d = float(prov.deviance()) - dev0
                worst = max(worst, d if np.isfinite(d) else float("inf"))
            if worst <= 1.05 * deviance_budget:
                break
            t *= 0.7
        for sgn in (1.0, -1.0):
            torch.nn.utils.vector_to_parameters(theta0 + sgn * t * dtheta, params)
            band = torch.maximum(band, (model(nodes).reshape(-1) - u0).abs())
    torch.nn.utils.vector_to_parameters(theta0, params)
    return band


band = log_intensity_band()
print(f"log-intensity band half-width : {float(band[covered].mean()):.3f} (covered) "
      f"vs {float(band[~covered].mean()):.3f} (masked)")
# endregion


# region 4. Visualization
# -----------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt
except ImportError:
    print("(matplotlib not available -- skipping the plot)")
else:
    x = nodes[:, 0].cpu().numpy()
    u_true = latent_log_intensity(nodes).reshape(-1).cpu().numpy()
    u_fit = u_hat.cpu().numpy()
    band_np = band.cpu().numpy()
    in_gap = ((nodes[:, 0] >= mask[0]) & (nodes[:, 0] < mask[1])).cpu().numpy()
    # split the recovered curve so the masked span reads as extrapolation
    u_obs = np.where(in_gap, np.nan, u_fit)
    u_ext = np.where(in_gap, u_fit, np.nan)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    ax0.axvspan(mask[0], mask[1], color="0.85", label="masked (completeness = 0)")
    ax0.plot(x, u_true, "k--", lw=2, label="true latent $\\ln\\lambda$")
    ax0.plot(x, u_obs, color="crimson", lw=2, label="recovered (data-constrained)")
    ax0.plot(x, u_ext, color="crimson", lw=2, ls=":", label="recovered (extrapolated)")
    ax0.fill_between(x, u_fit - band_np, u_fit + band_np, color="crimson", alpha=0.25,
                     label="ambiguity band")
    ax0.set_ylabel("$\\ln\\lambda(x)$")
    ax0.set_title("Latent field recovered through a survey window\n"
                  f"(Poisson counts in {n_obs} cells; the analytic model bridges the mask, "
                  f"$d_{{\\rm obs}}={modes['d_obs']:.1f}/{modes['n_params']}$)")
    ax0.legend(loc="lower center", fontsize=9)
    ax0.grid(True, alpha=0.3)

    # observed counts vs the fitted expected counts, in cell space
    cell_centers = (kept_cells.cpu().numpy() + 0.5) / n_cells
    mu_hat = prov.forward().reshape(-1).detach().cpu().numpy()
    ax1.plot(cell_centers, counts.reshape(-1).cpu().numpy(), "o", ms=4, color="0.3",
             label="observed counts")
    ax1.plot(cell_centers, mu_hat, "-", color="crimson", label="fitted expected counts")
    ax1.axvspan(mask[0], mask[1], color="0.85")
    ax1.set_xlabel("x")
    ax1.set_ylabel("counts / cell")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "windowed_completeness_fit.png")
    fig.savefig(out, dpi=120)
    print(f"Plot saved to {out}")
# endregion
