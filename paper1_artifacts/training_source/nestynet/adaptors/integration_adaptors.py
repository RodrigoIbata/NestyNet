# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

from nestynet.adaptors.adaptors import LAProvider, SegmentedAdaptor


class LeapfrogStepAdaptor(torch.nn.Module, LAProvider):
    def __init__(self, pot: SegmentedAdaptor, h: float, *, trainable=True):
        super().__init__()
        self.pot, self.h, self.trainable = pot, float(h), trainable

    def num_parameters(self): return self.pot.num_parameters() if self.trainable else 0
    def parameters(self,*a,**k): return self.pot.parameters(*a,**k) if self.trainable else ()
    def named_parameters(self,*a,**k):
        for n,p in self.pot.named_parameters(*a,**k): yield "pot."+n,p
    def named_buffers(self,*a,**k):
        for n,b in self.pot.named_buffers(*a,**k): yield "pot."+n,b

    def blocks(self,*a,**k):
        if False: yield None
        if not self.trainable: return
        try:
            from nestynet.optimizer.registry import provider_offset
            provider_offset[id(self.pot)] = provider_offset[id(self)]
        except Exception: pass
        yield from self.pot.blocks(*a,**k)

    def _split(self, z):
        I = z.size(-1); assert I%2==0, I
        d = I//2; return z[...,:d], z[...,d:], d

    def _acc(self, cache_or_x): return -self.pot.grad(cache_or_x).squeeze(1)

    def forward(self, z):
        x,v,d = self._split(z)
        a0 = self._acc(x)
        v_h = v + 0.5*self.h*a0
        x_n = x + self.h*v_h
        a1 = self._acc(x_n)
        v_n = v_h + 0.5*self.h*a1
        return torch.cat((x_n,v_n),-1)

    def _jac_param_acc(self, pot_cache):
        x = pot_cache['x']
        dgrad = self.pot.grad_analytic_jacobian(x, getattr(self.pot, "segments", None))
        # Allow scalar or multi-output potentials
        if dgrad.dim() == 4 and dgrad.size(1) == 1:
            dgrad = dgrad.squeeze(1)  # [B, d, P] for O==1
        elif dgrad.dim() == 4:
            # If O>1 and you truly model vector u, choose how to combine outputs.
            # For mechanics u is scalar, so this branch won’t trigger in your SHO.
            pass
        return -dgrad

    def build_cache(self, data, **kw):
        z,y = data
        x,v,d = self._split(z)
        B = x.size(0)
        y0 = torch.zeros(B,1,dtype=x.dtype,device=x.device)

        c0 = self.pot.build_cache((x,y0),**kw)
        if 'grad' not in c0: c0['grad'] = self.pot.grad(c0)
        if 'grad_grad' not in c0: c0['grad_grad'] = self.pot.grad_grad(c0)
        a0 = -c0['grad'].squeeze(1)        # [B,2]
        A0 = -c0['grad_grad'].squeeze(1)   # [B,2,2]
        q0 = z[..., :2]                    # positions used for this step
        for nm, t in (('a0', a0), ('A0', A0)):
            finite_mask = torch.isfinite(t)
            if not finite_mask.all():
                bad_mask = ~finite_mask.view(t.shape[0], -1).all(dim=1)
                n_bad   = int(bad_mask.sum().item())
                samples = q0[bad_mask][:5] if n_bad > 0 else torch.empty(0,2, device=q0.device, dtype=q0.dtype)
                tmin = t.nan_to_num().min().item() if t.numel() else float('nan')
                tmax = t.nan_to_num().max().item() if t.numel() else float('nan')
                raise FloatingPointError(
                    f"[LeapfrogStepAdaptor] non-finite {nm} at t=0: bad={n_bad}/{t.shape[0]}, "
                    f"min={tmin:.3e}, max={tmax:.3e}, q_bad[:5]={samples.detach().cpu().tolist()}"
                )
        if self.trainable: J0 = self._jac_param_acc(c0)

        v_h = v + 0.5*self.h*a0
        x_n = x + self.h*v_h

        c1 = self.pot.build_cache((x_n,y0),**kw)
        if 'grad' not in c1: c1['grad'] = self.pot.grad(c1)
        if 'grad_grad' not in c1: c1['grad_grad'] = self.pot.grad_grad(c1)
        a1 = -c1['grad'].squeeze(1)
        A1 = -c1['grad_grad'].squeeze(1)
        for nm, t in (('a1', a1), ('A1', A1)):
            finite_mask = torch.isfinite(t)
            if not finite_mask.all():
                bad_mask = ~finite_mask.view(t.shape[0], -1).all(dim=1)
                n_bad   = int(bad_mask.sum().item())
                samples = q0[bad_mask][:5] if n_bad > 0 else torch.empty(0,2, device=q0.device, dtype=q0.dtype)
                tmin = t.nan_to_num().min().item() if t.numel() else float('nan')
                tmax = t.nan_to_num().max().item() if t.numel() else float('nan')
                raise FloatingPointError(
                    f"[LeapfrogStepAdaptor] non-finite {nm} at t=1: bad={n_bad}/{t.shape[0]}, "
                    f"min={tmin:.3e}, max={tmax:.3e}, q_bad[:5]={samples.detach().cpu().tolist()}"
                )
        if self.trainable: J1 = self._jac_param_acc(c1)
        h2 = 0.5*self.h
        if self.trainable:
            Jpos = (self.h*h2)*J0
            J1t  = J1 + torch.einsum('bij,bjp->bip', A1, Jpos)
            Jvel = h2*(J0 + J1t)
            Jpar = torch.cat((Jpos,Jvel),1)
        else:
            Jpar = z.new_empty(B,2*d,0)

        f = torch.cat((x_n, v_h + 0.5*self.h*a1), -1)
        r = y - f

        # ---- segmentation metadata expected by MatFreeJTJ / registry ----
        meta = {}
        # copy through anything the potential already computed
        for k in ('SegmentedModel','segments','S','Pseg','OSTP','TSOP','segment_offsets'):
            if k in c0: meta[k] = c0[k]
        # robust fallbacks if pot didn’t provide some keys
        if 'SegmentedModel' not in meta:
            from nestynet.adaptors.adaptors import SegmentedAdaptor as _Seg
            meta['SegmentedModel'] = isinstance(self.pot, _Seg)
        if 'segments' not in meta:
            meta['segments'] = self.pot.segments
        if 'S' not in meta:
            S = meta['segments']
            if S is None:
                # use base model’s segment count if available, else default to 1
                ns = getattr(self.pot.base_model,'num_segments',None)
                meta['S'] = int(ns) if ns is not None else 1
            else:
                meta['S'] = int(S.numel()) if torch.is_tensor(S) else len(S)
        if 'Pseg' not in meta:
            Ptot = int(self.num_parameters())
            meta['Pseg'] = Ptot // max(1, int(meta['S']))

        return {
            'x': z, 'y': y, 'f': f, 'r': r, 'v_half': v_h,
            'pot0': c0, 'pot1': c1,
            'O': 2*d, 'S': meta['S'], 'Pseg': meta['Pseg'],
            'jac': Jpar, 'J0': J0 if self.trainable else None, 'J1': J1 if self.trainable else None,
            'H0': A0, 'H1': A1,
            'SegmentedModel': meta['SegmentedModel'],
            'segments': meta['segments'],
            'OSTP': meta.get('OSTP', None),
            'TSOP': meta.get('TSOP', None),
            'segment_offsets': meta.get('segment_offsets', None),
        }

    def _coerce_trace_projection(self, cache, Wb, *, out_dim=None):
        x = cache["x"]
        B, I = int(x.shape[0]), int(x.shape[1])
        O = int(cache["O"])

        if Wb is None:
            eye = torch.eye(I, device=x.device, dtype=x.dtype)
            return eye.view(1, I, I).expand(B, I, I)

        W = Wb.to(device=x.device, dtype=x.dtype) if torch.is_tensor(Wb) else torch.as_tensor(Wb, device=x.device, dtype=x.dtype)
        if W.ndim == 3:
            pass
        elif W.ndim == 4:
            if out_dim is None:
                if W.size(1) == 1:
                    W = W[:, 0]
                else:
                    raise RuntimeError(
                        f"LeapfrogStepAdaptor expected a single projection per call; got {tuple(W.shape)}"
                    )
            else:
                if W.size(1) == 1:
                    W = W[:, 0]
                elif W.size(1) == O:
                    W = W[:, int(out_dim)]
                else:
                    raise RuntimeError(
                        f"LeapfrogStepAdaptor bad trace_projection output axis {tuple(W.shape)} for O={O}"
                    )
        else:
            raise RuntimeError(
                f"LeapfrogStepAdaptor expected projection shape (B,I,I) or (B,O,I,I); got {tuple(W.shape)}"
            )

        if W.shape != (B, I, I):
            raise RuntimeError(
                f"LeapfrogStepAdaptor projection shape {tuple(W.shape)} incompatible with x shape {tuple(x.shape)}"
            )
        return 0.5 * (W + W.transpose(-1, -2))

    def weighted_trace_hessians_from_cache(self, cache, Wb, out_dim=None):
        z = cache["x"]
        I = int(z.shape[1])
        d = I // 2
        O = int(cache["O"])

        if out_dim is None and torch.is_tensor(Wb) and Wb.ndim == 4 and Wb.size(1) == O:
            rows = [self.weighted_trace_hessians_from_cache(cache, Wb, out_dim=o) for o in range(O)]
            return torch.stack(rows, dim=1)

        W = self._coerce_trace_projection(cache, Wb, out_dim=out_dim)

        Wqq = W[:, :d, :d]
        T0 = -self.pot.base_model.hessian_directional_derivative_from_cache(cache["pot0"], Wqq, out_dim=None)
        if T0.ndim == 3:
            T0 = T0[:, 0]

        c = 0.5 * self.h * self.h
        tau_q = c * T0

        J_state = self._state_jac(cache)
        J_q = J_state[:, :d, :]
        S1 = torch.einsum("bin,bnm,bjm->bij", J_q, W, J_q)
        S1 = 0.5 * (S1 + S1.transpose(-1, -2))

        T1 = -self.pot.base_model.hessian_directional_derivative_from_cache(cache["pot1"], S1, out_dim=None)
        if T1.ndim == 3:
            T1 = T1[:, 0]

        tau_a1 = torch.einsum("bij,bj->bi", cache["H1"], tau_q) + T1
        tau_v = 0.5 * self.h * (T0 + tau_a1)
        tau = torch.cat((tau_q, tau_v), dim=-1)

        if out_dim is not None:
            return tau[:, int(out_dim)]
        return tau

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        return self.weighted_trace_hessians_from_cache(
            cache,
            cache.get("trace_projection", None),
            out_dim=out_dim,
        )

    def _state_jac(self, c):
        h,A0,A1 = self.h, c['H0'], c['H1']
        B,d,_ = A0.shape
        I = torch.eye(d, dtype=A0.dtype, device=A0.device).expand(B,d,d)
        dx_dx = I + 0.5*h*h*A0
        dx_dv = h*I
        dv_dx = 0.5*h*(A0 + torch.einsum('bij,bjk->bik', A1, dx_dx))
        dv_dv = I + 0.5*h*h*A1
        top = torch.cat((dx_dx,dx_dv),-1)
        bot = torch.cat((dv_dx,dv_dv),-1)
        return torch.cat((top,bot),-2)

    def grad(self, c, *, out_dim=None):
        J = self._state_jac(c)
        return J if out_dim is None else J[:,out_dim:out_dim+1]

    def _jacobian(self, c, *, out_dim=None):
        B = c['x'].size(0); d = c['H0'].size(1); P = self.num_parameters()
        if P==0:
            J = c['x'].new_zeros(B,2*d,0)
        elif c.get('jac', None) is not None:
            J = -c['jac']
        else:
            h2 = 0.5*self.h; J0,J1,A1 = c['J0'],c['J1'],c['H1']
            Jpos = (self.h*h2)*J0
            J1t  = J1 + torch.einsum('bij,bjp->bip', A1, Jpos)
            Jvel = h2*(J0 + J1t)
            J    = -torch.cat((Jpos,Jvel),1)
        return J if out_dim is None else J[:,out_dim:out_dim+1]

    def residuals(self, cache, data, track_grad: bool=False):
        if 'r' in cache: return cache['r'] if track_grad else cache['r'].detach()
        x,y = data
        with torch.set_grad_enabled(track_grad):
            f = self.forward(x); r = y - f
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad: bool=False):
        x,y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x); r = y - f
        return r if track_grad else r.detach()

    def jvp(self, cache, v, *, out_dim=None):
        H0 = cache['H0']; d = H0.size(1); I = 2*d; P = self.num_parameters()
        if v.ndim==1 and P>0 and v.numel()==P:
            Jθ = self._jacobian(cache, out_dim=out_dim); return (Jθ @ v).squeeze(-1)
        Jx = self.grad(cache, out_dim=out_dim)
        if v.ndim==1 and v.numel()==I: return -torch.einsum('boi,i->bo', Jx, v)
        if v.ndim==2 and v.size(1)==I:  return -torch.einsum('boi,bi->bo', Jx, v)
        if v.ndim==3 and v.size(1)==I:  return -torch.einsum('boi,bik->bok', Jx, v)
        if v.ndim==2 and v.size(0)==I:  return -torch.einsum('boi,ik->bok', Jx, v)
        raise ValueError(f'jvp: unexpected v.shape {tuple(v.shape)}')

    def vjp(self, cache, w, *, out_dim=None):
        if w is None: w = cache.get('r', None)
        if w is None: raise RuntimeError('vjp: w is None and no residuals in cache')
        J = self._jacobian(cache, out_dim=out_dim)
        if out_dim is None:
            if w.ndim==1 and w.numel()==J.size(1): return torch.einsum('o,bop->op', w, J)
            if w.ndim==2: return torch.einsum('bo,bop->op', w, J)
            raise ValueError(f'vjp: unexpected w.shape {tuple(w.shape)}')
        if w.ndim==1: w = w.unsqueeze(1)
        return torch.einsum('bo,bop->p', w, J).unsqueeze(0)

    def diag(self, c, out_dim=None):
        J = self._jacobian(c, out_dim=out_dim)
        if J.numel()==0: return J.new_zeros(0)
        return (J.reshape(-1, J.size(-1)).square()).sum(0)   # shape (P,)

    def dense(self, cache, out_dim=None):
        P = self.num_parameters()
        if P==0:
            t = cache['H0']; return t.new_zeros(0,0)
        J = self._jacobian(cache, out_dim=out_dim)
        Jf = J.reshape(-1,P) if out_dim is None else J.squeeze(1)
        return Jf.T @ Jf
