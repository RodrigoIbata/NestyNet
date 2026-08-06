# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with Levenberg-Marquardt optimization (function fit example)

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import matplotlib.pyplot as plt
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

prng_global = initialize_environment(seed=42)
#endregion


# region Define the model and optimizer
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print("Device: ", device)
print("Data type: ", dtype)


# 1) generate data
def make_double_exp(N=100, p_true=(1.5,0.3), A_true=(2.0,-1.0), noise=0.0):
    t = torch.linspace(0,5,N, dtype=torch.float64).unsqueeze(-1)
    y = A_true[0]*torch.exp(-p_true[0]*t) + A_true[1]*torch.exp(-p_true[1]*t)
    y += noise*torch.randn_like(y)
    return t, y

# 2) model:
class DoubleExp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p1 = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.p2 = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
    def forward(self, t):
        t = t.squeeze(-1)
        # Φ has shape [N,2]
        return torch.stack((torch.exp(-self.p1*t),
                            torch.exp(-self.p2*t)), dim=1)

t, y = make_double_exp()
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(t,y), batch_size=len(t))

# 3) wrap in VarPro
model = DoubleExp().to(device).to(dtype)
model.device = device
adapt = nestynet.adaptors.AutogradAdaptor(model)
adapt.device = device
vp    = nestynet.adaptors.VarProAdaptor(adapt, bias=False, lambda_reg=1e-3)
vp.device = device

lm = nestynet.optimizer.Predictive_LM_Optimizer(
        params=list(model.parameters()),
        model=model,
        residual_module_factories=[lambda _: nestynet.optimizer.ResidualsModule(
                                      providers=[vp], dataloader=dl, device=device)],
        chisq_tol=1e-14, max_iter=20, analytic_Hessian=False)

# 4) run & inspect
train_loss = []
for _ in range(100):
    chi2,_ = lm.step()
    train_loss.append(chi2)
print("p1_est:", model.p1.item())
print("p2_est:", model.p2.item())



# 1) full model: p1,p2 and A1,A2 are all torch.Parameters
class DoubleExpFull(torch.nn.Module):
    def __init__(self, device, dtype):
        super().__init__()
        self.p1 = torch.nn.Parameter(torch.tensor(1.0, dtype=dtype, device=device))
        self.p2 = torch.nn.Parameter(torch.tensor(0.5, dtype=dtype, device=device))
        self.A1 = torch.nn.Parameter(torch.tensor(2.5, dtype=dtype, device=device))
        self.A2 = torch.nn.Parameter(torch.tensor(-0.5, dtype=dtype, device=device))
    def forward(self, t):
        t = t.squeeze(-1)
        yhat = (self.A1*torch.exp(-self.p1*t)
                + self.A2*torch.exp(-self.p2*t)).unsqueeze(-1)
        return yhat

# 2) reuse the same data loader
t, y = make_double_exp(N=100, p_true=(1.5,0.3), A_true=(2.0,-1.0), noise=0.01)
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(t,y),
                                 batch_size=len(t), shuffle=False)

# 3) wrap with AutogradAdaptor only
full_mod = DoubleExpFull(device, dtype).to(device).to(dtype)
full_mod.device = device
adapt_full = nestynet.adaptors.AutogradAdaptor(full_mod)
adapt_full.device = device

lm_full = nestynet.optimizer.Predictive_LM_Optimizer(
    params=list(full_mod.parameters()),
    model=full_mod,
    residual_module_factories=[
        lambda _: nestynet.optimizer.ResidualsModule(
            providers=[adapt_full],
            dataloader=dl,
            device=device
        )
    ],
    chisq_tol=1e-12,
    max_iter=1000,
)

# 4) run pure-LM and collect losses
pure_loss = []
for it in range(100):
    chi2, _ = lm_full.step()
    pure_loss.append(chi2)
    if lm_full.state['halt']:
        break

# 5) report fitted parameters
print(f"Pure LM converged in {it+1} iters")
print(" p1,p2 =", full_mod.p1.item(), full_mod.p2.item())
print(" A1,A2 =", full_mod.A1.item(), full_mod.A2.item())

# 6) compare VarPro vs Pure-LM loss curves
plt.semilogy(train_loss,  label='VarPro LM')
plt.semilogy(pure_loss,   label='Pure LM')
plt.xlabel('iteration'); plt.ylabel('χ²')
plt.legend(); plt.title('VarPro vs Pure-LM'); plt.show()
