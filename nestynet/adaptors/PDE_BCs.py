# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.adaptors.PDE_adaptors import PDESegmentedAdaptor


class PDESegmentedAdaptorBC(PDESegmentedAdaptor):
    def __init__(self, kernel, *, bc=None, n_bc=0, bc_weight=0.0, bc_where='left', **kw):
        super().__init__(kernel, n_bc=n_bc, bc_weight=bc_weight, **kw)
        self.bc = bc; self.bc_where = bc_where

    def prepare_epoch(self, epoch:int, *, device):
        # If a custom BC is provided, skip the base class's Dirichlet BC stub.
        if getattr(self, 'bc', None) is None:
            super().prepare_epoch(epoch, device=device)
            return
        # Just prepare collocation points; BC points are handled by the BC callback
        self._ensure_global_map()
        self._x = self._sample_x(self.n_collocation, device)
        self._xbc = None
        self._bc_cache_inputs = None

    def build_cache(self, data=None, segments=None, **kw):
        x = self._x
        mc_pde = self._get_model_cache(x, segments=segments); r_pde = self.pde_residual(x, mc_pde)
        Bp, Op = x.size(0), mc_pde['O']
        y_pde = torch.zeros(Bp, Op, device=x.device, dtype=x.dtype)

        r_terms = [self.pde_weight*r_pde.reshape(-1)]
        n_bc = 0; bc_cache = None
        if self.bc is not None and self.bc_weight>0.0 and self.n_bc>0:
            if hasattr(self.bc, 'build_cache') and isinstance(self.bc, PeriodicBC):
                bc_cache = self.bc.build_cache(self, segments, self.n_bc, x.device, x.dtype)
                r_terms.append(self.bc_weight*bc_cache['r'].reshape(-1)); n_bc = bc_cache['r'].numel()
            else:
                bc_cache = self.bc.build_cache(self, segments, self.n_bc, x.device, x.dtype, self.bc_where)
                r_terms.append(self.bc_weight*self.bc.residual(self, bc_cache).reshape(-1)); n_bc = r_terms[-1].numel()

        r = torch.cat(r_terms)
        return {'x': x, 'y': y_pde, 'model_cache_pde': mc_pde,
                'r': r, 'S': mc_pde['S'], 'Pseg': mc_pde['Pseg'], 'O': mc_pde['O'],
                'n_pde': r_pde.numel(), 'n_bc': n_bc, 'SegmentedModel': True, 'bc_cache': bc_cache}

    def vjp(self, cache, w, out_dim=None, **kw):
        w=w.reshape(-1); n_pde=cache['n_pde']
        mc_pde=cache['model_cache_pde']; Bp=cache['x'].size(0); Op=mc_pde['O']
        w_pde=w[:n_pde].view(Bp,Op)
        if self.Kern.has_trace():
            g = self.pde_weight * self.Kern.tr_vjp(mc_pde, w_pde, out_dim)
        else:
            W4 = self._laplacian_projection(mc_pde, w_pde)
            g  = self.pde_weight * self.Kern.gg_vjp(mc_pde, W4, out_dim)
        if cache['n_bc']>0 and self.bc is not None and self.bc_weight!=0.0:
            w_bc = w[n_pde:]
            g = g + self.bc_weight * self.bc.vjp(self, cache['bc_cache'], w_bc, out_dim)
        return g

    def jvp(self, cache, v, out_dim=None, **kw):
        mc_pde=cache['model_cache_pde']
        if self.Kern.has_trace():
            j = self.pde_weight * self.Kern.tr_jvp(mc_pde, v, out_dim)
        else:
            j_full = self.Kern.gg_jvp(mc_pde, v, out_dim); j = j_full.diagonal(0,-2,-1).sum(-1)
        if cache['n_bc']>0 and self.bc is not None and self.bc_weight!=0.0:
            j_bc = self.bc_weight * self.bc.jvp(self, cache['bc_cache'], v, out_dim)
            return torch.cat([j.reshape(-1), j_bc.reshape(-1)]).view(1,-1)
        return j.reshape(1,-1)

    def diag(self, cache, out_dim=None, **kw):
        mc_pde=cache['model_cache_pde']
        d = (self.pde_weight**2) * (self.Kern.tr_Hdiag(mc_pde, out_dim) if self.Kern.has_trace() else self.Kern.gg_Hdiag(mc_pde, out_dim))
        if cache['n_bc']>0 and self.bc is not None and self.bc_weight!=0.0:
            d_bc = self.bc.Hdiag(self, cache['bc_cache'], out_dim)
            if d_bc is not None: d = d + (self.bc_weight**2)*d_bc
        return d

    def dense(self, cache, out_dim=None, **kw):
        mc_pde=cache['model_cache_pde']
        H = (self.pde_weight**2) * (self.Kern.tr_H(mc_pde, out_dim) if self.Kern.has_trace() else self.Kern.gg_H(mc_pde, out_dim))
        if cache['n_bc']>0 and self.bc is not None and self.bc_weight!=0.0:
            H_bc = self.bc.H(self, cache['bc_cache'], out_dim)
            if H_bc is not None: H = H + (self.bc_weight**2)*H_bc
        return H

class PeriodicBC:
    def __init__(self, axis=0, lo=0.0, hi=1.0):
        self.axis, self.lo, self.hi = int(axis), float(lo), float(hi)

    def sample_pairs(self, provider, n_pairs, device, dtype):
        # Sample all coords randomly, then pin the periodic axis to lo/hi
        xL = provider._sample_x(n_pairs, device).to(dtype)
        xR = xL.clone()
        xL[..., self.axis] = self.lo
        xR[..., self.axis] = self.hi
        return xL, xR

    def build_cache(self, provider, segments, n_pairs, device, dtype):
        xL, xR = self.sample_pairs(provider, n_pairs, device, dtype)
        yL = torch.zeros(xL.size(0), provider._nout(), device=device, dtype=dtype)
        yR = torch.zeros_like(yL)
        mcL = provider._get_model_cache(xL, segments=segments, y=yL)
        mcR = provider._get_model_cache(xR, segments=segments, y=yR)
        uL = provider.Kern.forward(xL)
        uR = provider.Kern.forward(xR)
        r  = uL - uR
        return {'xbc_L': xL, 'xbc_R': xR, 'mc_L': mcL, 'mc_R': mcR, 'r': r, 'O': mcL['O']}

    def residual(self, provider, bc_cache): return bc_cache['r']

    def vjp(self, provider, bc_cache, w_bc, out_dim=None):
        w_bc = w_bc.view(-1, bc_cache['O'])
        vjp = provider.Kern._get('analytic_vjp_from_cache')
        gL  = vjp(bc_cache['mc_L'],  w_bc, out_dim)
        gR  = vjp(bc_cache['mc_R'],  w_bc, out_dim)
        return gL - gR  # TSOP

    def jvp(self, provider, bc_cache, v, out_dim=None):
        jvp = provider.Kern._get('analytic_jvp_from_cache')
        jL  = jvp(bc_cache['mc_L'], v, out_dim)
        jR  = jvp(bc_cache['mc_R'], v, out_dim)
        return (jL - jR).reshape(1, -1)

    def Hdiag(self, provider, bc_cache, out_dim=None):
        # usable preconditioner (ignores cross terms)
        Hdiag = provider.Kern._get('analytic_Hessian_diag_from_cache')
        dL = Hdiag(bc_cache['mc_L'], out_dim)
        dR = Hdiag(bc_cache['mc_R'], out_dim)
        return dL + dR

    def H(self, provider, bc_cache, out_dim=None): return None  # let optimizer build explicitly via jvp

class NeumannBC:
    def __init__(self, axis=0, sign=+1.0, target_fn=None, fallback_autograd=True):
        self.axis, self.sign = int(axis), float(sign)
        self.target_fn = (lambda x: torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)) if target_fn is None else target_fn
        self.fallback_autograd = bool(fallback_autograd)

    def sample(self, provider, n, device, dtype, where='left'):
        # Sample all coords randomly, then pin the boundary axis to 0/1
        x = provider._sample_x(n, device).to(dtype)
        x[..., self.axis] = 0.0 if where=='left' else 1.0
        return x

    def build_cache(self, provider, segments, n, device, dtype, where='left'):
        x  = self.sample(provider, n, device, dtype, where)
        y  = torch.zeros(x.size(0), provider._nout(), device=device, dtype=dtype)
        mc = provider._get_model_cache(x, segments=segments, y=y)
        return {'xbc': x, 'mc': mc, 'O': mc['O']}

    def residual(self, provider, bc_cache):
        grad = provider.base_model.grad_from_cache(bc_cache['mc'])   # [B,O,Nx]
        flux = grad[..., self.axis]*self.sign                        # [B,O]
        tgt  = self.target_fn(bc_cache['xbc']).to(flux)
        return flux - tgt

    def vjp(self, provider, bc_cache, w_bc, out_dim=None):
        B,O = w_bc.numel()//bc_cache['O'], bc_cache['O']
        w_bc = w_bc.view(-1,O)
        try:
            gv = provider.Kern._get('analytic_grad_vjp_from_cache')     # expects [B,O,Nx] weights
            W  = torch.zeros(B,O,provider._Nx(), device=w_bc.device, dtype=w_bc.dtype)
            W[..., self.axis] = self.sign*w_bc
            return gv(bc_cache['mc'], W, out_dim)
        except KeyError:
            if not self.fallback_autograd: raise
            return self._vjp_autograd(provider, bc_cache, w_bc)

    def _vjp_autograd(self, provider, bc_cache, w_bc):
        x = bc_cache['xbc'].detach().clone().requires_grad_(True)
        tgt = getattr(provider.Kern, 'target', getattr(provider, 'base_model', None)) or provider.base_model
        u = tgt.forward(x)                                           # [B,O]
        s = torch.autograd.grad(u, x, grad_outputs=w_bc, create_graph=True)[0]  # [B,Nx]
        s = (s[..., self.axis]*self.sign).sum()                      # scalar
        params = [p for p in provider.base_model.parameters() if p.requires_grad]
        grads  = torch.autograd.grad(s, params, allow_unused=True)
        flat = []
        for g in grads: flat.append(torch.zeros(0, device=x.device, dtype=x.dtype) if g is None else g.reshape(-1))
        return torch.cat(flat) if flat else torch.zeros(1, device=x.device, dtype=x.dtype)

    def jvp(self, provider, bc_cache, v, out_dim=None):
        try:
            gj = provider.Kern._get('analytic_grad_jvp_from_cache')     # returns [B,O,Nx]; dot with n
            G  = gj(bc_cache['mc'], v, out_dim)                      # [B,O,Nx]
            Jn = G[..., self.axis]*self.sign                         # [B,O]
            return Jn.reshape(1,-1)
        except KeyError:
            # cheap finite-diff fallback on inputs; still analytic wrt params
            eps = 1e-6
            x = bc_cache['xbc']; e = torch.zeros_like(x); e[..., self.axis]=eps
            y0 = torch.zeros(x.size(0), provider._nout(), device=x.device, dtype=x.dtype)
            mc1 = provider._get_model_cache(x+e, segments=None, y=y0); mc0 = bc_cache['mc']
            jvp = provider.Kern._get('analytic_jvp_from_cache')
            j1  = jvp(mc1, v, out_dim); j0 = jvp(mc0, v, out_dim)    # [B,O]
            return ((j1-j0)/eps*self.sign).reshape(1,-1)

    def Hdiag(self, provider, bc_cache, out_dim=None):
        try:
            Hd = provider.Kern._get('analytic_grad_Hessian_diag_from_cache')  # [P] in TSOP
            # weight along axis just scales rows; diag(J^T J) scales by sign^2=1
            return Hd(bc_cache['mc'], out_dim)
        except KeyError:
            return None

    def H(self, provider, bc_cache, out_dim=None):
        try:
            H = provider.Kern._get('analytic_grad_Hessian_from_cache')
            return H(bc_cache['mc'], out_dim)
        except KeyError:
            return None
