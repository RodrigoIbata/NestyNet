# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
import sys

for rel in ('.','..','../..'):
    p=os.path.abspath(os.path.join(os.path.dirname(__file__),rel))
    if os.path.isdir(os.path.join(p,'nestynet')):
        sys.path.insert(0,p)
        break
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment


def run_once(seed=0,N=200,a_true=2.0,b_true=-1.0,sigma=0.1,epochs=50):
    initialize_environment(seed=seed)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    x=torch.linspace(-1,1,N,device=device,dtype=dtype).unsqueeze(1)
    y=a_true*x+b_true+sigma*torch.randn(N,1,device=device,dtype=dtype)
    dl=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=N,shuffle=False,drop_last=False)
    class LinearAB(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a=torch.nn.Parameter(torch.tensor([0.0],device=device,dtype=dtype))
            self.b=torch.nn.Parameter(torch.tensor([0.0],device=device,dtype=dtype))
        def forward(self,x):
            return x*self.a+self.b
    model=LinearAB().to(device)
    params=list(model.parameters())
    def rm_factory(dataloader):
        def factory(_optim):
            pr=nestynet.adaptors.AutogradAdaptor(model)
            return nestynet.optimizer.ResidualsModule([pr],dataloader,device,can_cache=True)
        return factory
    cfg=nestynet.optimizer.LMConfig(verbose=False,lam0=1e-3,use_backtracking=False,use_quadratic_extrapolation=False,iter_check=50,chisq_tol=1e-14)
    lm=nestynet.optimizer.Predictive_LM_Optimizer(params,[rm_factory(dl)],cfg=cfg)
    for _ in range(int(epochs)):
        lm.step()
        if lm.state.get('halt',False):
            break
    p=lm._flat_params().detach().clone()
    uq_known=lm.estimate_parameter_uncertainty(refresh_linearization=True,sigma2=float(sigma**2),method='dense',return_cov=True)
    uq_est=lm.estimate_parameter_uncertainty(refresh_linearization=False,sigma2=None,method='dense',return_cov=True)
    X=torch.cat([x,torch.ones_like(x)],dim=1)
    XtX=X.T@X
    cov_known=float(sigma**2)*torch.linalg.inv(XtX)
    yhat=model(x).detach()
    r=(y-yhat).detach()
    s2=float((r*r).sum().item()/max(N-2,1))
    cov_est=s2*torch.linalg.inv(XtX)
    return dict(a_true=float(a_true),b_true=float(b_true),sigma=float(sigma),a_hat=float(p[0].item()),b_hat=float(p[1].item()),uq_known=uq_known,uq_est=uq_est,cov_known=cov_known,cov_est=cov_est,stderr_known=torch.sqrt(torch.diag(cov_known)),stderr_est=torch.sqrt(torch.diag(cov_est)))

if __name__=='__main__':
    o=run_once()
    print(f"true:  a={o['a_true']:.6g}, b={o['b_true']:.6g}, sigma={o['sigma']:.6g}")
    print(f"fit:   a={o['a_hat']:.6g}, b={o['b_hat']:.6g}")
    print('stderr (LM, sigma known):', o['uq_known']['stderr'].cpu().numpy())
    print('stderr (analytic, sigma known):', o['stderr_known'].cpu().numpy())
    print('stderr (LM, sigma estimated):', o['uq_est']['stderr'].cpu().numpy())
    print('stderr (analytic, sigma estimated):', o['stderr_est'].cpu().numpy())
    print('cov (LM, sigma known):\n', o['uq_known']['cov'].cpu().numpy())
    print('cov (analytic, sigma known):\n', o['cov_known'].cpu().numpy())
