# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.default_setup import dtype, initialize_environment

prng_global = initialize_environment(seed=42)

torch.set_default_dtype(torch.float64)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- synthetic data -------------------------------------------------
G=M=a=b=1.
def phi(R,z): return -(G*M)/torch.sqrt(R**2 + (a + torch.sqrt(z**2 + b**2))**2)

Ntrain = Nval = 2_000
def sample(N):
    R = torch.empty(N, dtype=dtype).uniform_(0.,2.)           # cylindrical radius
    z = torch.empty(N, dtype=dtype).uniform_(-1.,1.)
    return torch.stack((R,z),1)
x_train,x_val = sample(Ntrain), sample(Nval)
y_train,y_val = phi(x_train[:,0],x_train[:,1]).unsqueeze(1), phi(x_val[:,0],x_val[:,1]).unsqueeze(1)

batch=Ntrain
dl_train=DataLoader(TensorDataset(x_train,y_train),batch_size=batch,shuffle=True,drop_last=True)
dl_val  =DataLoader(TensorDataset(x_val,y_val),    batch_size=batch,shuffle=False,drop_last=False)

def setup(cfg=None, filepath=None):
    """Setup function for GUI app compatibility.

    Args:
        cfg: LMConfig object from GUI (optional)
        filepath: Data file path (unused - this example uses synthetic data)

    Returns:
        lm_optimizer: Configured Predictive_LM_Optimizer instance
    """
    # Note: filepath is ignored as this example generates synthetic Miyamoto-Nagai disk data

    # --- NestyNet model --------------------------------------------------
    Nx=2; Nout=1; seg=20
    model=nestynet.nets.NestyNet_Model('G_Model',Nout,Nx,seg,model_scale=0.1, dtype=torch.float64,device=device).to(device)

    # --- residual-module factories --------------------------------------
    def seg_factory(dataloader):
        def fac(_):
            seg_adapt=nestynet.adaptors.SegmentedAdaptor(model,
                        segments=torch.arange(seg),
                        block_size_target=None)
            return nestynet.optimizer.ResidualsModule([seg_adapt],dataloader,device)
        return fac

    res_train=[seg_factory(dl_train)]
    res_val  =[seg_factory(dl_val)]

    # --- LM optimiser ----------------------------------------------------
    if cfg is None:
        cfg=nestynet.optimizer.LMConfig(max_iter=2_000,verbose=False)

    lm_opt=nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), res_train, cfg=cfg,
                                                      residual_module_factories_val=res_val)

    return lm_opt

if __name__ == "__main__":
    # --- training loop ---------------------------------------------------
    lm_opt = setup()
    for epoch in range(10_000):
        loss,loss_val=lm_opt.step()
        if lm_opt.state['halt']: break
