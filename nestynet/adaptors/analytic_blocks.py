# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch
from torch import nn


def _cat(xs):
    if not xs: return torch.tensor([], device='cpu')
    dev=xs[0].device; dt=xs[0].dtype
    return torch.cat([x.reshape(-1).to(dev=dev,dtype=dt) for x in xs],0)

def _split(v, sizes):
    out=[]; i=0
    for s in sizes:
        out.append(v.narrow(0,i,s) if s>0 else torch.tensor([],device=v.device,dtype=v.dtype)); i+=s
    return out

class AnalyticBlock(nn.Module):
    def param_dim(self): return 0
    def build_cache(self,x): raise NotImplementedError
    def val(self,c): raise NotImplementedError
    def jvp(self,c,v): return torch.zeros_like(self.val(c))
    def vjp(self,c,w): return torch.tensor([],device=w.device,dtype=w.dtype)
    def Hdiag(self,c): return None
    def grad(self,c): raise NotImplementedError
    def tr_H(self,c): raise NotImplementedError
    def grad_jvp(self,c,v): return torch.zeros_like(self.grad(c))
    def grad_vjp(self,c,w): return torch.tensor([],device=w.device,dtype=w.dtype)
    def tr_jvp(self,c,v): return torch.zeros_like(self.tr_H(c))
    def tr_vjp(self,c,w): return torch.tensor([],device=w.device,dtype=w.dtype)

class Add(AnalyticBlock):
    def __init__(self,*children): super().__init__(); self.children=nn.ModuleList(children)
    def param_dim(self): return sum(ch.param_dim() for ch in self.children)
    def build_cache(self,x): return tuple(ch.build_cache(x) for ch in self.children)
    def val(self,c): return torch.stack([ch.val(ci) for ch,ci in zip(self.children,c)]).sum(0)
    def jvp(self,c,v):
        sizes=[ch.param_dim() for ch in self.children]; parts=_split(v,sizes)
        out=0
        for ch,ci,vv,s in zip(self.children,c,parts,sizes):
            out=out+(ch.jvp(ci,vv) if s>0 else torch.zeros_like(ch.val(ci)))
        return out
    def vjp(self,c,w):
        gs=[]
        for ch,ci in zip(self.children,c):
            s=ch.param_dim(); gs.append(ch.vjp(ci,w) if s>0 else torch.tensor([],device=w.device,dtype=w.dtype))
        return _cat(gs)
    def Hdiag(self,c):
        ds=[ch.Hdiag(ci) for ch,ci in zip(self.children,c)]; ds=[d for d in ds if d is not None]
        return sum(ds) if ds else None
    def grad(self,c): return torch.stack([ch.grad(ci) for ch,ci in zip(self.children,c)]).sum(0)
    def tr_H(self,c): return torch.stack([ch.tr_H(ci) for ch,ci in zip(self.children,c)]).sum(0)
    def grad_jvp(self,c,v):
        sizes=[ch.param_dim() for ch in self.children]; parts=_split(v,sizes); out=0
        for ch,ci,vv,s in zip(self.children,c,parts,sizes):
            out=out+(ch.grad_jvp(ci,vv) if s>0 else torch.zeros_like(ch.grad(ci)))
        return out
    def grad_vjp(self,c,w):
        gs=[]
        for ch,ci in zip(self.children,c):
            s=ch.param_dim(); gs.append(ch.grad_vjp(ci,w) if s>0 else torch.tensor([],device=w.device,dtype=w.dtype))
        return _cat(gs)
    def tr_jvp(self,c,v):
        sizes=[ch.param_dim() for ch in self.children]; parts=_split(v,sizes); out=0
        for ch,ci,vv,s in zip(self.children,c,parts,sizes):
            out=out+(ch.tr_jvp(ci,vv) if s>0 else torch.zeros_like(ch.tr_H(ci)))
        return out
    def tr_vjp(self,c,w):
        gs=[]
        for ch,ci in zip(self.children,c):
            s=ch.param_dim(); gs.append(ch.tr_vjp(ci,w) if s>0 else torch.tensor([],device=w.device,dtype=w.dtype))
        return _cat(gs)

class Mul(AnalyticBlock):
    def __init__(self,a,b): super().__init__(); self.a=a; self.b=b
    def param_dim(self): return self.a.param_dim()+self.b.param_dim()
    def build_cache(self,x): return (self.a.build_cache(x),self.b.build_cache(x))
    def val(self,c): ca,cb=c; return self.a.val(ca)*self.b.val(cb)
    def jvp(self,c,v):
        ca,cb=c; da=self.a.param_dim(); vb=self.b.val(cb); va=self.a.val(ca)
        ya=self.a.jvp(ca,v[:da]) if da>0 else torch.zeros_like(va)
        yb=self.b.jvp(cb,v[da:]) if self.b.param_dim()>0 else torch.zeros_like(vb)
        return ya*vb + yb*va
    def vjp(self,c,w):
        ca,cb=c; da=self.a.param_dim(); va=self.a.val(ca); vb=self.b.val(cb)
        ga=self.a.vjp(ca,w*vb) if da>0 else torch.tensor([],device=w.device,dtype=w.dtype)
        gb=self.b.vjp(cb,w*va) if self.b.param_dim()>0 else torch.tensor([],device=w.device,dtype=w.dtype)
        return torch.cat([ga,gb],0)
    def Hdiag(self,c):
        ca,cb=c; da=self.a.Hdiag(ca); db=self.b.Hdiag(cb)
        va=self.a.val(ca); vb=self.b.val(cb)
        A=da*(vb**2) if da is not None else None; B=db*(va**2) if db is not None else None
        return B if A is None else A if B is None else A+B

class Stack(AnalyticBlock):
    def __init__(self,*children): super().__init__(); self.children=nn.ModuleList(children)
    def param_dim(self): return sum(ch.param_dim() for ch in self.children)
    def build_cache(self,x): return tuple(ch.build_cache(x) for ch in self.children)
    def val(self,c): return torch.cat([ch.val(ci) for ch,ci in zip(self.children,c)],-1)
    def jvp(self,c,v):
        sizes=[ch.param_dim() for ch in self.children]; parts=_split(v,sizes)
        return torch.cat([ch.jvp(ci,vv) if s>0 else torch.zeros_like(ch.val(ci)) for ch,ci,vv,s in zip(self.children,c,parts,sizes)],-1)
    def vjp(self,c,w):
        splits=w.split([ch.val(ci).shape[-1] for ch,ci in zip(self.children,c)],-1)
        gs=[]
        for ch,ci,wi in zip(self.children,c,splits):
            s=ch.param_dim(); gs.append(ch.vjp(ci,wi) if s>0 else torch.tensor([],device=w.device,dtype=w.dtype))
        return _cat(gs)
    def Hdiag(self,c):
        ds=[ch.Hdiag(ci) for ch,ci in zip(self.children,c)]; ds=[d for d in ds if d is not None]
        return sum(ds) if ds else None

class UnaryOp(AnalyticBlock):
    def __init__(self,child): super().__init__(); self.child=child
    def param_dim(self): return self.child.param_dim()
    def build_cache(self,x): return self.child.build_cache(x)
    def kernel(self,v): raise NotImplementedError
    def val(self,c): u=self.child.val(c); f,df=self.kernel(u); return f
    def jvp(self,c,v): u=self.child.val(c); _,df=self.kernel(u); du=self.child.jvp(c,v) if self.child.param_dim()>0 else torch.zeros_like(u); return df*du
    def vjp(self,c,w): u=self.child.val(c); _,df=self.kernel(u); return self.child.vjp(c,w*df) if self.child.param_dim()>0 else torch.tensor([],device=w.device,dtype=w.dtype)
    def Hdiag(self,c):
        d=self.child.Hdiag(c)
        if d is None: return None
        u=self.child.val(c); _,df=self.kernel(u); return d*(df**2)

class Sin(UnaryOp):
    def kernel(self,v): return (torch.sin(v),torch.cos(v))
class Cos(UnaryOp):
    def kernel(self,v): return (torch.cos(v),-torch.sin(v))
class Exp(UnaryOp):
    def kernel(self,v): return (torch.exp(v),torch.exp(v))
class Log(UnaryOp):
    def kernel(self,v): return (torch.log(v),1./v)

class Power(UnaryOp):
    def __init__(self,child,k): super().__init__(child); self.k=k
    def kernel(self,v): return (v.pow(self.k), self.k*v.pow(self.k-1))
