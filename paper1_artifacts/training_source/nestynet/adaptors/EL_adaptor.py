# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from typing import Callable, Optional

import torch

from .PDE_adaptors import PDEAutogradAdaptor


class EulerLagrangeAutogradAdaptor(PDEAutogradAdaptor):
    def __init__(self, model, *, L_fn: Callable[[torch.Tensor,torch.Tensor,torch.Tensor],torch.Tensor],
                 n_collocation: int=2048, pde_weight: float=1.0, bc_points: Optional[torch.Tensor]=None,
                 bc_weight: float=0.0, bc_type: str='dirichlet',
                 bc_target: Optional[Callable[[torch.Tensor],torch.Tensor]]=None,
                 bc_normal: Optional[torch.Tensor]=None, sampler=None, dtype=torch.float64):
        super().__init__(model, n_collocation=n_collocation, sampler=sampler, dtype=dtype)
        self.L_fn=L_fn; self.pde_weight=float(pde_weight)
        self.bc_points=bc_points; self.bc_weight=float(bc_weight)
        self.bc_type=bc_type.lower(); self.bc_target=bc_target; self.bc_normal=bc_normal
        self._xbc=None

    def prepare_epoch(self, epoch:int, *, device):
        super().prepare_epoch(epoch, device=device)
        if self.bc_points is not None:
            xbc=torch.as_tensor(self.bc_points, device=device, dtype=self.dtype)
            if xbc.ndim==1: xbc=xbc[None,:]
            self._xbc=xbc
        else:
            self._xbc=None

    def _grad_u(self, model, x):
        x=x.detach().clone().requires_grad_(True)
        u=model(x); B,O=u.shape; G=[]
        for k in range(O):
            gk=torch.autograd.grad(u[...,k].sum(), x, create_graph=True)[0]
            G.append(gk)
        G=torch.stack(G,1)
        return u,G,x

    def _divergence(self, v, x):
        B,O,Nx=v.shape; out=0.0
        for i in range(Nx):
            gi=torch.autograd.grad(v[...,i].sum(), x, create_graph=True, retain_graph=True)[0][...,i]
            out=out+gi
        return out

    def _bc_residual(self, model, xbc):
        if self.bc_weight==0.0 or xbc is None or xbc.numel()==0: return None
        xbc=xbc.detach().clone().requires_grad_(True)
        u=model(xbc)
        tgt=torch.zeros_like(u) if self.bc_target is None else self.bc_target(xbc).to(u)
        if self.bc_type=='dirichlet': return u-tgt
        if self.bc_type=='neumann':
            if self.bc_normal is None: raise ValueError("Neumann BC needs bc_normal.")
            n=torch.as_tensor(self.bc_normal, device=xbc.device, dtype=xbc.dtype)
            if n.ndim==1: n=n[None,:].expand(xbc.size(0),-1)
            vals=[]
            for k in range(u.shape[1]):
                gk=torch.autograd.grad(u[...,k].sum(), xbc, create_graph=True)[0]
                vals.append((gk*n).sum(-1))
            dudn=torch.stack(vals,1)
            return dudn-tgt
        raise ValueError(f"Unknown bc_type={self.bc_type!r}")

    def pde_residual(self, model, x):
        u,G,xr=self._grad_u(model,x)
        L=self.L_fn(xr,u,G)
        dL_du=torch.autograd.grad(L.sum(), u, create_graph=True, retain_graph=True)[0]
        dL_dG=torch.autograd.grad(L.sum(), G, create_graph=True)[0]
        r_pde=self._divergence(dL_dG, xr)-dL_du
        r_bc=self._bc_residual(model, self._xbc)
        if r_bc is None: return self.pde_weight*r_pde.reshape(-1)
        return torch.cat([self.pde_weight*r_pde.reshape(-1), self.bc_weight*r_bc.reshape(-1)],0)
