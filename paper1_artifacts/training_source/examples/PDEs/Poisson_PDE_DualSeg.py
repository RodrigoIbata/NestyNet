# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer

prng_global = initialize_environment(seed=42)

def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

# headless plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device  = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(dtype)

model_base_name = 'G_Model'
Nout_size   = 1
num_segments= 20
Gmodel_scale= 0.1
Nxvars      = 1

model1 = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, seg_width=1, dtype=dtype, device=device).to(device).to(dtype)
model2 = nestynet.nets.NestyNet_Model(model_base_name, Nout_size, Nxvars, num_segments, Gmodel_scale, dtype, device).to(device).to(dtype)
seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(model1, segments=torch.arange(num_segments, device=device))
seg_adapt2 = nestynet.adaptors.SegmentedAdaptor(model2, segments=torch.arange(num_segments, device=device))

adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt1, seg_adapt2)
# adapt = nestynet.adaptors.SequentialSegmentedAdaptor(*[seg_adapt1, seg_adapt2])

class Poisson1D_SegmentedAdaptor(nestynet.adaptors.PDESegmentedAdaptor):
    def pde_residual(self, x, mc):
        if hasattr(self.base_model, 'grad_grad_trace_from_cache'):
            lap = self.base_model.grad_grad_trace_from_cache(mc)          # [B,O]
        else:
            H = self.base_model.grad_grad(x); lap = H.diagonal(0,2,3).sum(-1)
        return lap + torch.sin(math.pi * x[...,0]).unsqueeze(1)

def poisson_factory(_optim):
    provider = Poisson1D_SegmentedAdaptor(
        adapt, n_collocation=4096, n_bc=64, bc_points=None,  # default 0 and 1 in 1D
        pde_weight=1.0, bc_weight=10.0, dtype=dtype
    ).to(device)
    provider.skip_jac_sanity = True
    return nestynet.optimizer.ResidualsModule(providers=[provider], dataloader=None, device=device)

params = list(adapt.parameters())
cfg    = LMConfig(verbose=False, iter_info=5, LM_strategy="direct_solve")
optim  = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)

for epoch in range(200):
    loss, _ = optim.step()
    if optim.state['halt']: break

# ---------- evaluate vs. analytic solution ---------------------------------
with torch.no_grad():
    x_plot = torch.linspace(0.0, 1.0, 400, device=device, dtype=dtype).unsqueeze(1)  # [B,1]
    u_pred = adapt.forward(x_plot)                    # [B,1]
    u_true = torch.sin(math.pi*x_plot) / (math.pi**2)

    l2 = torch.sqrt(torch.mean((u_pred - u_true)**2)).item()
    linf = torch.max(torch.abs(u_pred - u_true)).item()
    print(f"L2(u - u*) = {l2:.3e},  Linf(u - u*) = {linf:.3e}")

# ---------- figure 1: solution overlay -------------------------------------
fig, ax = plt.subplots(figsize=(6,4))
ax.plot(x_plot.squeeze(1).cpu().numpy(),
        u_true.squeeze(1).cpu().numpy(), label='analytic  sin(πx)/π²', linewidth=2)
ax.plot(x_plot.squeeze(1).cpu().numpy(),
        u_pred.squeeze(1).cpu().numpy(), '--', label='model', linewidth=2)
# BC collocation dots if used
try:
    provider = optim.residual_modules[0].providers[0]
    if getattr(provider, "_xbc", None) is not None:
        xbc = provider._xbc[:,0].detach().cpu().numpy()
        ax.scatter(xbc, [0.0]*len(xbc), s=12, alpha=0.7, label='BC pts')
except Exception:
    pass
ax.set_xlabel("x"); ax.set_ylabel("u(x)")
ax.legend(); ax.grid(True, alpha=0.3)
out1 = os.path.join(os.path.dirname(__file__), "poisson_solution.png")
fig.tight_layout(); fig.savefig(out1, dpi=150)
print(f"Saved: {out1}")

# ---------- figure 2: PDE residual on a dense grid --------------------------
with torch.no_grad():
    bm = getattr(adapt, "base_model", adapt)  # segmented base
    y_zero = torch.zeros(x_plot.size(0), Nout_size, device=device, dtype=dtype)
    try:
        mc = bm.build_cache((x_plot, y_zero),
                                    segments=torch.arange(num_segments, device=device))
    except TypeError:
        mc = bm.build_cache((x_plot, y_zero))
    if hasattr(bm, 'grad_grad_trace_from_cache'):
        lap = bm.grad_grad_trace_from_cache(mc)              # [B,1]
        r_dense = lap + torch.sin(math.pi * x_plot[...,0]).unsqueeze(1)
    else:
        # slow fallback via autograd if needed
        x_plot_req = x_plot.clone().requires_grad_(True)
        u = adapt.forward(x_plot_req)
        du = torch.autograd.grad(u, x_plot_req, torch.ones_like(u), create_graph=True)[0]
        d2u = torch.autograd.grad(du, x_plot_req, torch.ones_like(du), create_graph=True)[0]
        r_dense = d2u + torch.sin(math.pi * x_plot_req)

fig2, ax2 = plt.subplots(figsize=(6,3))
ax2.plot(x_plot.squeeze(1).cpu().numpy(),
         r_dense.squeeze(1).cpu().numpy())
ax2.set_xlabel("x"); ax2.set_ylabel("PDE residual")
ax2.axhline(0.0, color='k', linewidth=1)
ax2.grid(True, alpha=0.3)
out2 = os.path.join(os.path.dirname(__file__), "poisson_residual.png")
fig2.tight_layout(); fig2.savefig(out2, dpi=150)
print(f"Saved: {out2}")
