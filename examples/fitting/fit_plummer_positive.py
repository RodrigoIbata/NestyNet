# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# Plummer density fit with a positivity-constrained model: f(x;θ) = exp(G(x;θ))
#
# A Plummer density is strictly positive and spans several decades of dynamic
# range. A bare G_Model has no sign constraint and can dip negative where the
# target is small. Wrapping the segmented model in an OutputLinkAdaptor with an
# ExpLink gives  f = exp(u),  which is positive by construction. All Jacobian /
# JVP / VJP paths inherit the chain rule g'(u) = exp(u), so LM converges in
# essentially the same number of iterations as the plain G_Model fit.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import math

import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.default_setup import dtype, initialize_environment

prng_global = initialize_environment(seed=42)
torch.set_default_dtype(torch.float64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# --- Plummer density (3D, M = a = 1) --------------------------------
#   rho(r) = (3 M / 4 pi a^3) * (1 + r^2 / a^2)^(-5/2)
def plummer_density(xyz, M=1.0, a=1.0):
    r2 = (xyz * xyz).sum(dim=-1)
    return (3.0 * M / (4.0 * math.pi * a**3)) * (1.0 + r2 / (a * a)).pow(-2.5)


# --- synthetic data --------------------------------------------------
Ntrain, Nval = 4000, 1000
RMAX = 4.0  # in units of the Plummer scale length

def sample(N):
    return torch.empty(N, 3, dtype=dtype).uniform_(-RMAX, RMAX)

x_train = sample(Ntrain).to(device)
x_val   = sample(Nval).to(device)
y_train = plummer_density(x_train).unsqueeze(-1)
y_val   = plummer_density(x_val).unsqueeze(-1)

# Multiplicative noise keeps positivity roughly intact
rel_sigma = 0.01
y_train = y_train * (1.0 + rel_sigma * torch.randn_like(y_train))
y_val   = y_val   * (1.0 + rel_sigma * torch.randn_like(y_val))


# --- dataloaders -----------------------------------------------------
batch = Ntrain
dl_train = DataLoader(TensorDataset(x_train, y_train),
                      batch_size=batch, shuffle=True,  drop_last=True)
dl_val   = DataLoader(TensorDataset(x_val,   y_val),
                      batch_size=batch, shuffle=False, drop_last=False)


def setup(cfg=None, filepath=None):
    """Build the LM optimizer for the positive-density Plummer fit.

    Args:
        cfg: LMConfig from GUI (optional)
        filepath: ignored — this example uses synthetic Plummer data.
    """
    Nx, Nout, seg = 3, 1, 20

    model = nestynet.nets.NestyNet_Model(
        'G_Model', Nout, Nx, seg,
        model_scale=0.1, dtype=dtype, device=device).to(device)

    # G_Model with default init produces G(x) ~ O(10-100) which would make
    # exp(G) overflow before the first LM step. Zero the amplitude (`a`)
    # parameters so initial u = 0 and f = exp(0) = 1; the optimizer will
    # bring the model to log(y) scale within a handful of iterations.
    inner = getattr(model, model.model_attr_name)
    inner.set_active_segments(torch.arange(seg))
    with torch.no_grad():
        if inner.a_fit is not None:
            inner.a_fit.zero_()
        for p in inner.a_pieces_fixed:
            p.zero_()

    def positive_factory(dataloader):
        def fac(_):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model, segments=torch.arange(seg), block_size_target=None)
            # Wrap the residual-fitting provider so f = exp(u) is positive by construction.
            # Swap ExpLink() for SoftplusLink(beta=1.0) if you want to avoid exp() overflow at large positive u.
            pos_adapt = nestynet.adaptors.OutputLinkAdaptor(
                seg_adapt, link=nestynet.adaptors.ExpLink())
            return nestynet.optimizer.ResidualsModule(
                [pos_adapt], dataloader, device)
        return fac

    res_train = [positive_factory(dl_train)]
    res_val   = [positive_factory(dl_val)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy='direct_solve', max_iter=500, verbose=False,
            log_file='optimizer.log')

    return nestynet.optimizer.Predictive_LM_Optimizer(
        model.parameters(), res_train, cfg=cfg,
        residual_module_factories_val=res_val,
    )


if __name__ == '__main__':
    lm_opt = setup()
    for epoch in range(1001):
        loss, loss_val = lm_opt.step()
        if lm_opt.state['halt']:
            print(f"halted at epoch {epoch}  loss={loss:.4e}  val={loss_val:.4e}")
            break
